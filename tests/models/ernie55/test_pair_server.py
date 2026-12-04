"""ERNIE 5.5 Flash (``ernie5_5``): the pair server's failure path (no GPU, no checkpoint).

A half that dies -- an OOM in a prefill does it, measured on a 4,096-token chunk that wanted 246 MiB with 0 free --
leaves the parent's reply queue silent. Without a failure path every client waits forever with no error, which is what
happened: the request hung until its container was removed. ``fail_sessions`` is that path: every session gets the
error, the slots come back, and the handlers waiting on a session's condition are woken.
"""

from __future__ import annotations

import threading
import time

from freetoken.models.ernie55.pair import resume_chunks
from freetoken.models.ernie55.pair_server import (MIN_RESUME, Drafter, PrefillFeed, Session, choose_slot, fail_sessions,
                                                  plan_resume, plan_snapshots, thin)
from freetoken.models.ernie55 import pair_server


class _Session:
    def __init__(self, slot: int) -> None:
        self.slot = slot
        self.error: BaseException | None = None
        self.done = False
        self.cond = threading.Condition()


def test_a_dead_half_fails_every_session_and_returns_its_slots():
    active = {0: _Session(0), 1: _Session(1)}
    pending = [_Session(-1)]
    sessions = list(active.values()) + pending
    woke = []

    def wait(session: _Session) -> None:
        with session.cond:
            while not session.done and session.error is None:
                session.cond.wait(timeout=3)
            woke.append(session.slot)

    threads = [threading.Thread(target=wait, args=(s,)) for s in sessions]
    for thread in threads:
        thread.start()
    time.sleep(0.05)

    slots = fail_sessions(active, pending, RuntimeError("a pair half died"))

    for thread in threads:
        thread.join(timeout=5)
    assert slots == [0, 1], "the slots the active sessions held must come back"
    assert active == {} and pending == [], "nothing may be left to schedule against a dead half"
    assert all(s.error is not None and s.done for s in sessions), "every session must see the error"
    assert sorted(woke) == [-1, 0, 1], f"a handler blocked on its session must be woken, not left to wait: {woke}"


def test_the_port_answers_loading_while_the_model_builds():
    """A launcher reads /health: nothing on the port is a dead server to it, and it would restart over the load."""
    import json
    import socket
    import urllib.error
    import urllib.request

    from freetoken.models.ernie55.pair_server import serve_loading

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server, thread = serve_loading("127.0.0.1", port, "m")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as reply:
            assert reply.status == 200 and json.loads(reply.read()) == {"status": "loading", "model": "m"}
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=b'{"messages": []}')
        try:
            urllib.request.urlopen(request, timeout=5)
            raise AssertionError("a request during the load must be refused")
        except urllib.error.HTTPError as error:
            assert error.code == 503
        # the real handler takes the same socket over: the port never goes silent between the two
        from http.server import BaseHTTPRequestHandler

        class Ready(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                body = b'{"status": "ok"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server.RequestHandlerClass = Ready
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as reply:
            assert json.loads(reply.read()) == {"status": "ok"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_the_request_log_pages_forward_from_a_cursor():
    """The engine's /v1/requests contract: records from a cursor on, and the cursor to ask with next (a monitor follows
    it to the latest entries); the cursor counts every request ever logged, so it survives the ring's eviction."""
    from freetoken.models.ernie55.pair_server import RequestLog

    log = RequestLog(capacity=4)
    for n in range(6):
        log.add({"duration_ms": 100 * (n + 1), "ttft_ms": 10 * n if n else None, "prompt_tokens": 5, "completion_tokens": n})
    entries, cursor = log.since(0, 256)
    assert [e["completion_tokens"] for e in entries] == [2, 3, 4, 5] and cursor == 6, "the ring kept the last four"
    entries, cursor = log.since(2, 2)
    assert [e["completion_tokens"] for e in entries] == [2, 3] and cursor == 4, "cut by the limit: the next one to read"
    assert log.since(cursor, 2) == ([{"duration_ms": 500, "ttft_ms": 40, "prompt_tokens": 5, "completion_tokens": 4},
                                     {"duration_ms": 600, "ttft_ms": 50, "prompt_tokens": 5, "completion_tokens": 5}], 6)
    assert log.since(6, 10) == ([], 6)
    summary = log.summary()
    assert summary["completed"] == 6 and summary["completion_tokens_total"] == 15 and summary["p95_ms"] == 600
    assert summary["ttft_mean_ms"] == 35


def test_the_log_lines_are_the_ones_a_monitor_reads(capsys):
    """A launcher's monitor reads the engine's two log lines off ``docker logs`` with these expressions (its own):
    what is decoding and how fast, and what a prefill read. The pair server writes the same lines."""
    import re
    import types

    from freetoken.models.ernie55.pair_server import Engine

    decode = re.compile(r"Decode batch, #running-req: (\d+), #token: (\d+).*gen throughput \(token/s\): ([\d.]+), "
                        r"#queue-req: (\d+)")
    prefill = re.compile(r"rank=0\].*Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)")
    busy = types.SimpleNamespace(phase="step", done=False, ids=[0] * 1000, tokens=[0] * 24, cached=0)
    loading = types.SimpleNamespace(phase="prefill", done=False, ids=[0] * 5000, tokens=[], cached=1200)
    engine = types.SimpleNamespace(_reported=(time.monotonic() - 2.5, 10), decoded=60, decode_tps=0.0,
                                   lock=threading.Lock(), active={0: busy, 1: loading}, pending=[object()])
    Engine._report(engine)
    lines = capsys.readouterr().out.splitlines()
    found = decode.search(lines[0])
    assert found and "rank=0" in lines[0], lines
    assert (int(found.group(1)), int(found.group(2)), int(found.group(4))) == (1, 1024, 1) and 15 < float(found.group(3)) < 25
    found = prefill.search(lines[1])
    assert found and found.groups() == ("0", "3800", "1200"), "a prefill in progress: not the line that is matched to a request"
    Engine._report(engine)
    assert capsys.readouterr().out == "", "not before two seconds have passed"


def test_a_request_that_does_not_fit_the_caches_is_refused():
    """The caches hold ``ctx`` rows: a prompt past them is an out-of-bounds scatter on the card (it took a GPU down),
    so it is refused with the number that would fit."""
    import pytest

    from freetoken.models.ernie55.pair_server import check_fits

    check_fits(3_905, 16, 32_768)  # the served case: fine
    check_fits(32_768, 0, 32_768)  # exactly full: fine
    with pytest.raises(ValueError) as exc:
        check_fits(34_052, 8, 32_768)
    assert "--ctx 34060" in str(exc), str(exc)


def test_a_stream_nobody_reads_ends_at_its_next_token():
    """The handler marks the session when its client is gone; it must not decode on to max_tokens in its slot."""

    class _Engine:
        stats = False

    session = Session(_Engine(), [1, 2, 3], max_tokens=200, temperature=0.0, top_p=1.0, top_k=0, seed=None, slot=0)
    session._deliver(1000)
    assert not session.done
    session.abandoned = True
    session._deliver(1001)
    assert session.done and session.tokens == [1000, 1001] and session.finish_reason() == "length"


# ---- the prefix cache: where a request resumes on a slot that holds a conversation
PROMPT = list(range(1000, 1000 + 2 * MIN_RESUME))
ANSWER = list(range(5000, 5040))


def test_a_prompt_that_continues_everything_held_resumes_at_its_end():
    kept = PROMPT + ANSWER
    assert plan_resume(kept, len(PROMPT), kept + [7, 8, 9]) == (len(kept), False)


def test_an_answer_sent_back_differently_resumes_at_the_snapshot():
    kept = PROMPT + ANSWER
    retold = PROMPT + ANSWER[:10] + [1, 2, 3] + [7, 8, 9]  # the client's tokens diverge inside the answer
    assert plan_resume(kept, len(PROMPT), retold) == (len(PROMPT), len(PROMPT))


def test_a_prompt_that_shares_less_than_the_snapshot_starts_over():
    kept = PROMPT + ANSWER
    assert plan_resume(kept, len(PROMPT), PROMPT[:-5] + [1, 2, 3, 4, 5, 6]) == (0, False)
    assert plan_resume([], 0, PROMPT) == (0, False)


def test_a_token_is_always_left_to_run():
    """The first sampled token comes from the last prompt token's row, so a prompt that ends exactly at a resume point
    starts one token before it (the same prompt again; a prompt that is everything the slot holds)."""
    kept = PROMPT + ANSWER
    assert plan_resume(kept, len(PROMPT), list(kept)) == (len(kept) - 1, False)
    assert plan_resume(kept, len(PROMPT), list(PROMPT)) == (len(PROMPT) - 1, len(PROMPT))


def test_a_slot_a_speculative_step_ran_past_does_not_resume_one_token_back():
    """The last request ended with a guessed step in flight: card 0 wrote the row after the last held token over its
    ring's oldest row. Continuing past the end rewrites that row; the same tokens again would read the lost one."""
    kept = PROMPT + ANSWER
    assert plan_resume(kept, len(PROMPT), kept + [7], spoiled=True) == (len(kept), False), "past the end: fine"
    assert plan_resume(kept, len(PROMPT), list(kept), spoiled=True) == (len(PROMPT), len(PROMPT)), "the snapshot instead"
    assert plan_resume(kept, 0, list(kept), spoiled=True) == (0, False), "and from the start without one"
    state = dict(kept={0: kept}, snap_at={0: len(PROMPT)}, used_at={0: 1.0})
    assert choose_slot([0], list(kept), **state, spoiled={0: True}) == (0, len(PROMPT), len(PROMPT))
    assert choose_slot([0], list(kept), **state, spoiled={0: False}) == (0, len(kept) - 1, False)


def test_an_edited_last_message_resumes_at_the_last_snapshot_before_the_change():
    """Several snapshots a slot: a prompt that departs from what is held before the previous prompt's end goes back to
    the nearest one it still shares (one snapshot at the prompt's end sent it back to position 0)."""
    kept = PROMPT + ANSWER
    snaps = [MIN_RESUME, MIN_RESUME + 100, len(PROMPT)]
    edited = PROMPT[:-5] + [1, 2, 3, 4, 5, 6]
    assert plan_resume(kept, snaps, edited) == (MIN_RESUME + 100, MIN_RESUME + 100)
    assert plan_resume(kept, snaps, PROMPT[: MIN_RESUME + 50] + [1, 2, 3]) == (MIN_RESUME, MIN_RESUME)
    assert plan_resume(kept, snaps, PROMPT[: MIN_RESUME - 1] + [1, 2, 3]) == (0, False)
    assert plan_resume(kept, snaps, kept + [7]) == (len(kept), False), "everything held: no restore"
    assert plan_resume(kept, [MIN_RESUME - 1], edited) == (0, False), "a snapshot too short to be worth it"
    state = dict(kept={0: kept}, snap_at={0: snaps}, used_at={0: 1.0})
    assert choose_slot([0], edited, **state) == (0, MIN_RESUME + 100, MIN_RESUME + 100)


def test_the_snapshots_kept_are_the_end_and_wider_and_wider_gaps_before_it():
    ends = list(range(4096, 262144 + 1, 4096))
    kept = thin(ends, 6)
    assert len(kept) == 6 and kept[-1] == 262144 and kept[-2] == 262144 - 4096, kept
    gaps = [b - a for a, b in zip(kept, kept[1:])]
    assert gaps == sorted(gaps, reverse=True), f"the gaps shrink towards the end: {kept}"
    assert kept == [196608, 229376, 245760, 253952, 258048, 262144], "each gap twice the next one"
    for change in range(300, 262144, 777):  # what a prompt changed there reads again: at most 3x what follows the change
        resume = max((p for p in kept if p <= change), default=0)
        assert 262144 - resume <= max(2 * 4096, 4 * (262144 - change)), (change, resume)
    assert thin(ends, 1) == [262144] and thin([5, 3, 3], 6) == [3, 5] and thin([], 6) == []


def test_a_prefill_plans_its_snapshots_chunk_by_chunk():
    """What the halves hold after each chunk: the slot's snapshots the prompt still shares, then the chunks' ends,
    never more than the budget, and the prompt's end always."""
    chunks = resume_chunks(5000, 30000, 4096)
    plan = plan_snapshots([1000, 5000], chunks, keep=4)
    assert list(plan) == [hi for _, hi in chunks]
    assert all(len(held) <= 4 and held[-1] == hi for hi, held in plan.items())
    assert plan[chunks[0][1]] == (1000, 5000, chunks[0][1])
    assert plan[30000][-2:] == (chunks[-2][1], 30000)
    for (_, before), (_, after) in zip(chunks, chunks[1:]):
        assert set(plan[after]) <= set(plan[before]) | {after}, "a snapshot dropped does not come back"
    assert plan_snapshots([], [(0, 300)], keep=1) == {300: (300,)}


def test_a_short_shared_prefix_is_not_worth_a_resume():
    kept = PROMPT[: MIN_RESUME - 1]
    assert plan_resume(kept, 0, kept + [1, 2, 3]) == (0, False)


def test_what_is_left_goes_in_one_chunk_when_it_fits_and_a_longer_rest_gets_back_on_blocks():
    assert resume_chunks(0, 300, 256) == [(0, 256), (256, 300)]
    assert resume_chunks(1000, 5000, 4096) == [(1000, 5000)], "one pass over the experts, not two"
    assert resume_chunks(1000, 1010, 4096) == [(1000, 1010)]
    assert resume_chunks(1024, 9300, 4096) == [(1024, 5120), (5120, 9216), (9216, 9300)]
    chunks = resume_chunks(777, 20000, 4096)
    assert chunks[0] == (777, 4864) and all(lo % 128 == 0 for lo, _ in chunks[1:])
    assert all(hi - lo <= 4096 for lo, hi in chunks) and chunks[-1][1] == 20000


# ---- a conversation that loses its slot waits in host RAM (FREETOKEN_ERNIE_PARK_TOKENS)
class _Ring:
    def __init__(self) -> None:
        self.calls = []

    def park(self, slot, key, tokens):
        self.calls.append(("park", slot, key, tokens))

    def unpark(self, slot, key, keep=False):
        self.calls.append(("unpark", slot, key) + ((True,) if keep else ()))


def _engine(kept, used_at, free=None):
    engine = pair_server.Engine.__new__(pair_server.Engine)
    engine.ring, engine.kept, engine.used_at = _Ring(), kept, used_at
    engine.snap_at = {slot: [] for slot in kept}
    engine.spoiled = {slot: False for slot in kept}
    engine.free = list(kept) if free is None else free
    engine.parked, engine.park_id, engine.unparked = {}, 0, 0
    return engine


BIG = list(range(30000, 30000 + 3 * pair_server.PARK_MIN))
BIGGER = list(range(60000, 60000 + 5 * pair_server.PARK_MIN))


def test_a_conversation_that_loses_its_slot_is_parked_and_comes_back(monkeypatch):
    monkeypatch.setattr(pair_server, "PARK_TOKENS", 8 * pair_server.PARK_MIN)
    engine = _engine({0: BIG, 1: BIGGER}, {0: 1.0, 1: 2.0})
    engine.snap_at[0] = [8192, len(BIG) - 40]
    # a side request takes the slot used the longest ago: what it held goes to RAM first
    slot, start, restore = choose_slot(engine.free, SIDE, engine.kept, engine.snap_at, engine.used_at)
    assert engine._swap_parked(SIDE, slot, start, restore) == (0, 0, False)
    assert engine.ring.calls == [("park", 0, 1, len(BIG))] and list(engine.parked) == [1]
    engine.kept[0], engine.snap_at[0], engine.used_at[0] = SIDE + [1], [len(SIDE)], 3.0
    # the conversation's next turn: it comes back into the least recently used slot, whose own conversation is parked
    turn = BIG + [7, 8, 9]
    slot, start, restore = choose_slot(engine.free, turn, engine.kept, engine.snap_at, engine.used_at)
    assert start == 0, "no slot holds it any more"
    engine.ring.calls.clear()
    assert engine._swap_parked(turn, slot, start, restore) == (1, len(BIG), False)
    assert engine.ring.calls == [("park", 1, 2, len(BIGGER)), ("unpark", 1, 1)], "the slot's own first, then the copy back"
    assert engine.kept[1] == BIG and engine.snap_at[1] == [8192, len(BIG) - 40] and list(engine.parked) == [2]
    # an edited last message on a parked conversation resumes at its snapshot
    engine.kept[1], engine.used_at[1] = SIDE + [2], 4.0
    engine.ring.calls.clear()
    edited = BIGGER[:-10] + [1, 2, 3]
    engine.parked[2]["snaps"] = [len(BIGGER) - 100]
    assert engine._swap_parked(edited, 0, 0, False) == (0, len(BIGGER) - 100, len(BIGGER) - 100)
    assert engine.ring.calls == [("unpark", 0, 2, True)], "a short side request is not worth parking"
    assert list(engine.parked) == [2], "the prompt does not continue all of it: the copy stays for the one that will"


def test_the_parked_tokens_are_bounded_and_the_oldest_go_first(monkeypatch):
    monkeypatch.setattr(pair_server, "PARK_TOKENS", 6 * pair_server.PARK_MIN)
    engine = _engine({0: BIG, 1: BIGGER}, {0: 1.0, 1: 2.0})
    assert engine._swap_parked(SIDE, 0, 0, False) == (0, 0, False) and list(engine.parked) == [1]
    engine.kept[0] = SIDE
    engine.ring.calls.clear()
    assert engine._swap_parked(SIDE + [5], 1, 0, False) == (1, 0, False)
    assert engine.ring.calls == [("unpark", None, 1), ("park", 1, 2, len(BIGGER))], "3 + 5 chunks do not fit in 6"
    assert list(engine.parked) == [2]
    engine.kept[1] = list(range(7 * pair_server.PARK_MIN))
    engine.ring.calls.clear()
    assert engine._swap_parked(SIDE, 1, 0, False) == (1, 0, False)
    assert engine.ring.calls == [] and list(engine.parked) == [2], "longer than the budget: not parked, nothing lost"


def test_a_prompt_a_free_slot_already_holds_leaves_the_parked_ones_alone(monkeypatch):
    monkeypatch.setattr(pair_server, "PARK_TOKENS", 8 * pair_server.PARK_MIN)
    engine = _engine({0: BIG, 1: SIDE}, {0: 1.0, 1: 2.0})
    engine.parked[9] = {"kept": BIG[:5000], "snaps": [], "spoiled": False, "used_at": 0.5}
    assert engine._swap_parked(BIG + [1], 0, len(BIG), False) == (0, len(BIG), False)
    assert engine.ring.calls == [] and list(engine.parked) == [9]


# ---- which slot a prompt takes when no slot holds it
LONG = list(range(20000, 20000 + 6 * MIN_RESUME))
SIDE = list(range(90000, 90000 + MIN_RESUME + 5))


def _state(kept, used_at):
    return dict(kept=kept, snap_at={s: 0 for s in kept}, used_at=used_at)


def test_the_slot_that_holds_the_prompt_wins():
    state = _state({0: LONG, 1: PROMPT + ANSWER}, {0: 10.0, 1: 1.0})
    assert choose_slot([0, 1], LONG + [1, 2], **state) == (0, len(LONG), False)
    assert choose_slot([0, 1], PROMPT + ANSWER + [3], **state) == (1, len(PROMPT + ANSWER), False)


def test_a_prompt_no_slot_holds_takes_the_one_used_the_longest_ago():
    """Whatever the lengths: a long request nobody continues must not outlive a live conversation's slot."""
    assert choose_slot([0, 1], SIDE, **_state({0: LONG, 1: PROMPT + ANSWER}, {0: 1.0, 1: 8.0}))[0] == 0
    assert choose_slot([0, 1], SIDE, **_state({0: LONG, 1: PROMPT + ANSWER}, {0: 7.0, 1: 2.0}))[0] == 1
    assert choose_slot([0], SIDE, **_state({0: LONG, 1: PROMPT + ANSWER}, {0: 7.0, 1: 2.0}))[0] == 0, "free slots only"


def test_one_conversation_keeps_its_slot_through_side_requests():
    """The common shape: a conversation and side requests around it. Each side request takes the other slot."""
    kept, used = {0: LONG, 1: []}, {0: 5.0, 1: 0.0}
    clock = 5.0
    for turn in range(4):
        slot, start, _ = choose_slot([0, 1], SIDE + [turn], **_state(kept, used))
        assert slot == 1 and start == 0, "the side request never takes the conversation's slot"
        clock += 1.0
        kept[1], used[1] = SIDE + [turn], clock
        slot, start, _ = choose_slot([0, 1], kept[0] + [turn], **_state(kept, used))
        assert slot == 0 and start == len(kept[0]), "and the conversation resumes"
        clock += 1.0
        kept[0], used[0] = kept[0] + [turn], clock


# ---- the lookup that guesses the next token for a speculative step
def test_the_drafter_names_what_followed_the_longest_suffix_last_time():
    drafter = Drafter([1, 2, 3, 9, 1, 2, 3])
    assert drafter.guess() == 9, "the suffix 1 2 3 was followed by 9"
    drafter.extend([7, 5, 2, 3])
    assert drafter.guess() == 7, "2 3 was last followed by 7 (after 1 2 3), not by 9 any more"
    drafter.extend([4])
    assert drafter.guess() is None, "4 was never seen before: no guess"


def test_a_longer_suffix_wins_over_a_more_recent_shorter_one():
    drafter = Drafter([5, 6, 7, 8, 100, 9, 7, 8, 200, 5, 6, 7, 8])
    assert drafter.guess() == 100, "5 6 7 8 -> 100, although 7 8 was last followed by 200"


def test_the_drafter_only_knows_what_it_was_fed():
    drafter = Drafter()
    assert drafter.guess() is None
    drafter.extend([3])
    assert drafter.guess() is None, "the suffix that ends the context has no follower yet"
    drafter.extend([3])
    assert drafter.guess() == 3
    long = Drafter(list(range(10)) * 20000)  # a long prompt: only its last window is indexed, and quickly
    assert len(long.ctx) == Drafter.WINDOW and long.guess() == 0


def _drain(feed, now, decoding):
    sent = []
    while True:
        chunk = feed.next(now, decoding)
        if chunk is None:
            return sent
        sent.append(chunk[2:4])


def test_a_prefill_is_fed_a_few_chunks_ahead_when_nothing_decodes():
    feed = PrefillFeed(4096, depth=3, share=0.25)
    ids = list(range(20000))
    feed.add(0, ids)
    assert _drain(feed, 0.0, False) == [(0, 4096), (4096, 8192), (8192, 12288)], "three in flight, no more"
    feed.ack()
    assert _drain(feed, 1.0, False) == [(12288, 16384)]
    feed.ack(), feed.ack(), feed.ack()
    assert _drain(feed, 2.0, False) == [(16384, 20000)]
    feed.ack()
    assert _drain(feed, 3.0, False) == [] and not feed.jobs and feed.sent == feed.acked == 5


def test_a_prefill_leaves_the_cards_to_a_decoding_request_between_bursts():
    feed = PrefillFeed(4096, depth=3, share=0.25)
    feed.add(1, list(range(40000)))
    assert len(_drain(feed, 0.0, True)) == PrefillFeed.BURST
    assert _drain(feed, 5.0, True) == [], "the burst is not through the cards yet"
    feed.ack(), feed.ack()
    assert _drain(feed, 30.0, True) == [], "the decode's turn: 30 s of prefill at a quarter share is 10 s"
    assert _drain(feed, 39.0, True) == []
    assert len(_drain(feed, 40.5, True)) == PrefillFeed.BURST, "the next burst"
    feed.ack(), feed.ack()
    assert len(_drain(feed, 41.0, False)) == 3, "the decode ended: back to a full pipeline at once"


def test_the_decode_turn_is_bounded():
    feed = PrefillFeed(4096, share=0.25)
    feed.add(0, list(range(40000)))
    _drain(feed, 0.0, True)
    feed.ack(), feed.ack()
    assert _drain(feed, 0.3, True) == [] and _drain(feed, 1.2, True) == [] and feed.mode == "decode"
    assert len(_drain(feed, 1.4, True)) == 2, "at least 1 s"
    feed.ack(), feed.ack()
    assert _drain(feed, 601.4, True) == [] and _drain(feed, 621.3, True) == []
    assert len(_drain(feed, 621.5, True)) == 2, "at most 20 s"


def test_prompts_are_fed_one_after_the_other_and_a_resume_restores_before_its_first_chunk():
    feed = PrefillFeed(4096, depth=8, share=0.25)
    feed.add(0, list(range(5000)))
    feed.add(2, list(range(9000)), start=4096, restore=True)
    sent = []
    while (chunk := feed.next(0.0, False)) is not None:
        sent.append((chunk[0], chunk[2], chunk[3], chunk[4]))
    assert sent == [(0, 0, 4096, False), (0, 4096, 5000, False), (2, 4096, 8192, True), (2, 8192, 9000, False)]


def test_a_short_turn_goes_before_what_is_left_of_a_long_prompt():
    feed = PrefillFeed(4096, depth=1, share=0.25)
    feed.add(0, list(range(40000)))
    assert feed.next(0.0, False)[:4:3] == (0, 4096)
    feed.add(1, list(range(90000, 92000)), start=0)  # a 2k-token turn arrives while the long prompt is read
    feed.ack()
    assert feed.next(1.0, False)[0] == 1, "the turn's only chunk first"
    feed.ack()
    chunk = feed.next(2.0, False)
    assert (chunk[0], chunk[2], chunk[3]) == (0, 4096, 8192), "then the long prompt, where it stopped"


def test_a_one_chunk_turn_does_not_wait_for_the_decode_pause():
    """A long prompt is read in bursts while a request decodes; a turn of one chunk that arrives during the pause
    (or while the burst drains) is queued at once -- it waited up to 20 s for the pause's end before."""
    feed = PrefillFeed(4096, depth=3, share=0.25)
    feed.add(0, list(range(40000)))
    assert len(_drain(feed, 0.0, True)) == PrefillFeed.BURST
    feed.add(1, list(range(9000)), start=7000, restore=7000)  # the turn, while the burst is in the cards
    chunk = feed.next(1.0, True)
    assert (chunk[0], chunk[2], chunk[3], chunk[4]) == (1, 7000, 9000, 7000) and feed.next(1.0, True) is None
    feed.ack(), feed.ack(), feed.ack()
    assert _drain(feed, 30.0, True) == [] and feed.mode == "decode", "the long prompt still waits for its pause"
    feed.add(2, list(range(3000)))
    assert feed.next(31.0, True)[0] == 2, "another short one, during the pause"
    assert feed.next(31.0, True) is None
    feed.add(1, list(range(20000)))  # a prompt of several chunks waits like the long one
    assert feed.next(32.0, True) is None
    feed.ack()
    assert len(_drain(feed, 45.0, True)) == PrefillFeed.BURST


def test_a_zero_share_queues_the_prompt_whole():
    feed = PrefillFeed(4096, depth=3, share=0.0)
    feed.add(0, list(range(40000)))
    assert len(_drain(feed, 0.0, True)) == 10


def test_a_dead_half_empties_the_feed():
    feed = PrefillFeed(4096)
    feed.add(0, list(range(40000)))
    _drain(feed, 0.0, False)
    feed.clear()
    assert _drain(feed, 1.0, False) == [] and feed.sent == feed.acked == 0


def test_lane_step_is_a_plain_step_off_a_block_end():
    from freetoken.models.ernie55.pair import lane_step

    assert lane_step(("step", 0, 5, 1, 7), 2, 128)
    assert not lane_step(("step", 0, 5, 1, 7), 1, 128)  # one lane: the serial path
    assert not lane_step(("step", 0, 127, 1, 7), 2, 128)  # a block's end runs eagerly, with the main pool
    assert not lane_step(("spec", 0, 5, 1, 7, 3), 2, 128)
    assert not lane_step(("prefill", 0, 0, 4, [1, 2, 3, 4]), 2, 128)


class _LaneQueue:
    """A half's queue for `run_lanes`: commands in order, the first ``hold`` polls finding it empty."""

    def __init__(self, commands, hold=0):
        self.commands, self.hold = list(commands), hold

    def get_nowait(self):
        import queue

        if self.hold > 0 or not self.commands:
            self.hold -= 1
            raise queue.Empty
        return self.commands.pop(0)

    def get(self):
        return self.commands.pop(0)

    def empty(self):
        return not self.commands


def _lane_half(monkeypatch, log):
    """Two lanes without a card: streams and events that are through at once, capture sets that write what they do."""
    import contextlib

    import torch

    class Stream:
        def wait_stream(self, other):
            pass

    class Event:
        def record(self):
            pass

        def query(self):
            return True

    class Step:
        def __init__(self, request):
            self.request = request

        def collect(self):
            log.append(("collect", self.request))

        def settle(self):
            log.append(("settle", self.request))

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", Event)
    return {"lanes": 2, "lane_streams": [Stream(), Stream()], "ratio": 128, "device": None,
            "captured": [Step(r) for r in range(3)]}


def test_run_lanes_overlaps_three_requests_and_hands_back_what_is_not_a_step(monkeypatch):
    import torch

    from freetoken.models.ernie55 import pair

    log: list = []
    half = _lane_half(monkeypatch, log)
    now = time.perf_counter()
    seen = {0: now, 1: now, 2: now}
    q = _LaneQueue([("step", 1, 9, 1, 4), ("step", 2, 3, 1, 5), ("stats",), ("step", 0, 6, 1, 7)])
    pending, clock, groups = [], [0, 0.0, 0.0], {}
    out = pair.run_lanes(("step", 0, 5, 1, 7), q, {"until": 0.0, "tick": torch.zeros(1)}, half,
                         lambda command: log.append(("launch", command[1])) or command[1],
                         lambda command, flown: log.append(("sent", command[1], flown)), pending, clock, groups, seen)
    # the command that is not a step comes back once the three steps before it are sent and accounted; the step
    # behind it stays in the queue
    assert out == ("stats",) and q.commands == [("step", 0, 6, 1, 7)]
    assert [entry[1] for entry in log if entry[0] == "sent"] == [0, 1, 2]
    assert clock[0] == 3 and pending == []
    assert {entry[1] for entry in log if entry[0] == "settle"} == {0, 1, 2}
    # a step is read off the card (collect) before its request is accounted, and request 1 flew beside another one
    assert log.index(("collect", 0)) < log.index(("settle", 0))
    assert groups.get(2, 0) >= 1


def test_run_lanes_hands_a_step_back_when_two_requests_decode(monkeypatch):
    import torch

    from freetoken.models.ernie55 import pair

    log: list = []
    half = _lane_half(monkeypatch, log)
    q = _LaneQueue([("step", 1, 9, 1, 4)], hold=3)  # the other request's step arrives after this one is through
    pending: list = []
    out = pair.run_lanes(("step", 0, 5, 1, 7), q, {"until": 0.0, "tick": torch.zeros(1)}, half,
                         lambda command: command[1], lambda command, flown: log.append(("sent", command[1])),
                         pending, [0, 0.0, 0.0], {}, {})
    assert out == ("step", 1, 9, 1, 4)  # too few requests to share the card: the caller runs it as it always did
    assert [entry for entry in log if entry[0] == "sent"] == [("sent", 0)] and pending == []


def test_crowded_counts_the_requests_that_decoded_lately():
    from freetoken.models.ernie55.pair import crowded

    now = time.perf_counter()
    assert not crowded({0: now, 1: now})
    assert crowded({0: now, 1: now}, 2)
    assert not crowded({0: now, 1: now - 5.0}, 2)  # request 1 stopped decoding
