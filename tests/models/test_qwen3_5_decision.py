"""Qwen3.5 decision prompt/readout helpers (CPU side, no checkpoint)."""

from __future__ import annotations

import queue
import threading

import pytest

from freetoken.models.qwen3_5_moe.decision_server import (
    LETTERS,
    DecisionEngine,
    build_text_ids,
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
