"""Qwen3.5 decision prompt/readout helpers (CPU side, no checkpoint)."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from freetoken.models.qwen3_5_moe.decision_server import (
    LETTERS,
    DecisionEngine,
    Peer,
    build_text_ids,
    make_handler,
    render_question,
    render_state,
)


class _CharTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [ord(c) for c in text]


def test_render_choice_keeps_option_order_and_descriptions():
    r = render_question(
        {
            "type": "choice",
            "instructions": "Pick one",
            "criteria": {"supported": "The images show it", "contradicted": "The opposite", "not_visible": None},
        }
    )
    assert r["type"] == "choice"
    assert r["names"] == ["supported", "contradicted", "not_visible"]
    assert r["options"] == ["supported: The images show it", "contradicted: The opposite", "not_visible"]


def test_render_noul_and_score():
    noul = render_question({"type": "noul", "instructions": "Is it true?", "criteria": {"true": "yes", "false": "no"}})
    assert noul["names"] == [False, True]
    assert noul["options"] == ["no: no", "yes: yes"]
    score = render_question({"type": "score", "instructions": "How much?", "criteria": ["low", "high"]})
    assert score["names"] == [0, 1]
    assert score["options"] == ["0: low", "1: high"]


def test_render_question_rejects_too_many_options():
    with pytest.raises(ValueError, match="2..10"):
        render_question({"type": "choice", "instructions": "x", "criteria": {str(i): None for i in range(len(LETTERS) + 1)}})


def test_build_text_ids_puts_answer_cue_after_each_question():
    tok = _CharTokenizer()
    rendered = [
        render_question({"type": "choice", "instructions": "Q1", "criteria": {"a": None, "b": None}}),
        render_question({"type": "choice", "instructions": "Q2", "criteria": {"x": None, "y": None, "z": None}}),
    ]
    ids, slots = build_text_ids(tok, "hello", rendered)
    text = "".join(chr(i) for i in ids)
    assert text.startswith("Context:\nhello\n\nQuestion 1: Q1\nOptions:\n(A) a\n(B) b\nAnswer 1: (")
    assert "\n\nQuestion 2: Q2\nOptions:\n(A) x\n(B) y\n(C) z\nAnswer 2: (" in text
    assert len(slots) == 2
    assert [chr(ids[s]) for s in slots] == ["(", "("]


def test_render_state_keeps_strings_and_serialises_objects():
    assert render_state("plain") == "plain"
    assert render_state({"a": 1}) == '{"a": 1}'
    assert render_state(None) == ""


def _engine(infer, max_batch=4, batch_tokens=100):
    engine = DecisionEngine.__new__(DecisionEngine)  # no checkpoint: the batching alone
    engine.max_batch, engine.batch_tokens = max_batch, batch_tokens
    engine._queue, engine._held, engine.batches = queue.SimpleQueue(), None, 0
    engine._infer, engine._prepare = infer, dict  # a payload prepared: a job of its own
    return engine


def _job(name, tokens):
    return {"name": name, "payload": {"name": name}, "input_tokens": tokens, "reply": queue.SimpleQueue()}


def test_waiting_requests_are_read_together_in_order_within_the_limits():
    engine = _engine(None)
    for name, tokens in [("a", 40), ("b", 40), ("c", 40), ("d", 500), ("e", 1), ("f", 1), ("g", 1), ("h", 1), ("i", 1)]:
        engine._queue.put(_job(name, tokens))
    batches = ["".join(job["name"] for job in engine._take()) for _ in range(5)]
    # c passes the token limit and opens the next batch; d is longer than a batch and goes alone; e-h fill max_batch
    assert batches == ["ab", "c", "d", "efgh", "i"]


def test_a_failing_request_does_not_fail_those_read_with_it():
    def infer(jobs):
        assert not any(job.pop("used", None) for job in jobs), "a failed batch has consumed its jobs' images"
        for job in jobs:
            job["used"] = True
        if any(job["name"] == "bad" for job in jobs):
            raise RuntimeError("out of memory")
        return [{"answers": job["name"]} for job in jobs]

    engine = _engine(infer)
    jobs = [_job("a", 1), _job("bad", 1), _job("b", 1)]
    for job in jobs:
        engine._queue.put(job)
    threading.Thread(target=engine._serve, daemon=True).start()
    a, bad, b = (job["reply"].get(timeout=10) for job in jobs)
    assert a == {"answers": "a"} and b == {"answers": "b"}
    assert isinstance(bad, RuntimeError)


def test_the_counts_a_monitor_reads():
    def infer(jobs):
        assert engine.stats()["active"] == 1
        time.sleep(0.02)
        if jobs[0]["name"] == "bad":
            raise RuntimeError("out of memory")
        return [{"answers": {}}]

    def prepare(payload):
        if payload["name"] == "refused":
            raise ValueError("no questions")
        return {**_job(payload["name"], 1), "image_bytes": [b""] * payload["images"]}

    engine = _engine(infer)
    engine._prepare, engine._tally = prepare, threading.Lock()
    engine.engine, engine.peer = SimpleNamespace(encoder_cache=SimpleNamespace(reused=4)), None
    engine.requests = engine.images = engine.failed = engine.active = 0
    engine.seconds = 0.0
    threading.Thread(target=engine._serve, daemon=True).start()
    engine.run({"name": "a", "images": 3})
    engine.run({"name": "b", "images": 0})
    with pytest.raises(RuntimeError):
        engine.run({"name": "bad", "images": 5})
    with pytest.raises(ValueError):
        engine.run({"name": "refused", "images": 5})
    stats = engine.stats()
    assert stats.pop("seconds") > 0
    assert stats == {"requests": 3, "batches": 3, "images": 3, "failed": 1, "active": 0, "reused": 4, "sent": 0}


class _Card:
    """A decision server whose requests wait for ``go``."""

    def __init__(self, name, peer=None):
        self.name, self.peer, self.active, self.ran, self.requests = name, peer, 0, [], 0
        self.go = threading.Event()
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self, name))
        self.url = "http://127.0.0.1:%d" % self.http.server_address[1]
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def stats(self):
        return {"active": self.active}

    def run(self, payload):
        self.active += 1
        self.ran.append(payload["n"])
        self.go.wait(20)
        self.active -= 1
        if payload["n"] == "refused":
            raise ValueError("no questions")
        return {"answers": payload["n"]}

    def ask(self, n):
        req = urllib.request.Request(self.url + "/v1/systemone", json.dumps({"n": n}).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as exc:
            return exc.code, json.load(exc)


def _until(true):
    end = time.monotonic() + 10
    while not true() and time.monotonic() < end:
        time.sleep(0.01)
    assert true()


def test_a_request_goes_to_the_card_with_the_fewest():
    fast = _Card("fast")
    slow = _Card("slow", Peer(fast.url))
    fast.peer = Peer(slow.url)
    with ThreadPoolExecutor(8) as pool:
        asked = []
        for n in range(6):  # all to one server
            asked.append(pool.submit(slow.ask, n))
            _until(lambda: len(slow.ran) + len(fast.ran) == n + 1)
        assert slow.ran == [0, 1, 4] and fast.ran == [2, 3, 5]  # two before it looks, then the shorter queue
        slow.go.set(), fast.go.set()
        assert [f.result() for f in asked] == [(200, {"answers": n, "model": "fast" if n in (2, 3, 5) else "slow"}) for n in range(6)]
    assert slow.peer.sent == 3 and fast.peer.sent == 0
    # a peer that stopped: the request is answered here, and the peer left alone for a while
    fast.http.shutdown(), fast.http.server_close()
    slow.active = 5
    assert slow.ask(7)[0] == 200 and slow.ran[-1] == 7 and slow.peer._asleep > time.monotonic()


def test_a_refusal_comes_back_from_the_peer_as_it_is():
    fast = _Card("fast")
    slow = _Card("slow", Peer(fast.url))
    slow.active = 3
    fast.go.set()
    assert slow.ask("refused") == (400, {"error": "no questions"}) and fast.ran == ["refused"]


HEAPS = """
import os, random, re, sys, threading
from freetoken.models.qwen3_5_moe.decision_server import _bound_heap
if sys.argv[1] == "bound":
    _bound_heap()
gate = threading.Barrier(40)
def connection(seed):
    gate.wait()  # all alive at once, each with a heap of its own when nothing bounds them
    draw = random.Random(seed)
    for _ in range(50):
        kept = [bytearray(draw.randint(1000, 100_000)) for _ in range(20)]
threads = [threading.Thread(target=connection, args=(i,)) for i in range(40)]
[t.start() for t in threads]; [t.join() for t in threads]
spans = re.findall(r"^([0-9a-f]+)-([0-9a-f]+) \\S+ \\S+ \\S+ 0 *$", open("/proc/self/maps").read(), re.M)
print(sum(int(a, 16) % (1 << 26) == 0 and int(b, 16) - int(a, 16) < 1 << 26 for a, b in spans))
"""


def test_connections_share_a_few_heaps():
    env = {k: v for k, v in os.environ.items() if not k.startswith("MALLOC_")}
    free, bound = (int(subprocess.run([sys.executable, "-c", HEAPS, mode], env=env, capture_output=True, text=True, check=True).stdout.split()[-1])
                   for mode in ("free", "bound"))
    assert bound <= 6 < 20 < free
