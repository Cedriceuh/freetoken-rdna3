"""What the scheduler does with the VRAM guard's answer: the chunk it schedules, the prompts it refuses when no
card can read one, the wait of a prompt already read in part.

Drives the real (unbound) Scheduler methods against a stub, like test_abort_inflight_prefill.
"""
from __future__ import annotations

from types import SimpleNamespace

from freetoken.message import AbortBackendMsg, ErrorReplyMsg
from freetoken.scheduler import scheduler as sched
from freetoken.scheduler.scheduler import Scheduler


class FakeGuard:
    def __init__(self, answers):
        self.answers, self.asked, self.clock = list(answers), 0, 100.0

    def budget(self, max_tokens):
        self.asked += 1
        self.clock += 1.0
        return min(self.answers.pop(0) if len(self.answers) > 1 else self.answers[0], max_tokens)

    def starved_reason(self):
        return "not enough free VRAM to read a prompt"


def _stub(guard, pending, decoding=False):
    sent, aborted = [], []
    stub = SimpleNamespace(
        _vram_guard=guard, _vram_budget=None, _vram_budget_age=0, _vram_starved=0, _vram_waiting={}, prefill_budget=16384,
        prefill_manager=SimpleNamespace(pending_list=list(pending)),
        decode_manager=SimpleNamespace(runnable=decoding),
        send_result=sent.extend, _pending_abort_acks=set(),
    )

    def process(msg):
        assert isinstance(msg, AbortBackendMsg)
        aborted.append(msg.uid)
        stub.prefill_manager.pending_list = [p for p in stub.prefill_manager.pending_list if p.uid != msg.uid]
        stub._pending_abort_acks.add(msg.uid)

    stub._process_one_msg = process
    stub._refuse_prefills = lambda *a, **k: Scheduler._refuse_prefills(stub, *a, **k)
    stub._wait_for_vram = lambda g: Scheduler._wait_for_vram(stub, g)
    return stub, sent, aborted


def _req(uid, started=False):
    return SimpleNamespace(uid=uid, chunked_req=object() if started else None)


def test_no_guard_or_nothing_pending_gives_the_configured_chunk():
    stub, _, _ = _stub(None, [_req(1)])
    assert Scheduler._prefill_budget_now(stub) == 16384
    guard = FakeGuard([4096])
    stub, _, _ = _stub(guard, [])
    assert Scheduler._prefill_budget_now(stub) == 16384 and guard.asked == 0


def test_the_answer_is_kept_32_passes_then_asked_again():
    guard = FakeGuard([4096, 8192])
    stub, _, _ = _stub(guard, [_req(1)])
    assert [Scheduler._prefill_budget_now(stub) for _ in range(32)] == [4096] * 32
    assert guard.asked == 1
    assert Scheduler._prefill_budget_now(stub) == 8192 and guard.asked == 2


def test_a_prefill_or_an_empty_queue_asks_again():
    guard = FakeGuard([0, 16384])
    stub, sent, _ = _stub(guard, [_req(1)])
    assert Scheduler._prefill_budget_now(stub) == 0  # refused: the queue is empty now
    assert [m.uid for m in sent] == [1]
    # the scheduler then blocks on its queue: the next prompt is the next pass, and it asks the cards again
    stub.prefill_manager.pending_list = [_req(2)]
    assert Scheduler._prefill_budget_now(stub) == 16384 and guard.asked == 2 and len(sent) == 1


def test_starved_refuses_the_prompts_not_started_with_a_503_class_error(monkeypatch):
    monkeypatch.setattr(sched.time, "sleep", lambda _s: None)
    stub, sent, aborted = _stub(FakeGuard([0]), [_req(1, started=True), _req(2), _req(3)])
    assert Scheduler._prefill_budget_now(stub) == 0
    assert [(m.uid, m.code) for m in sent] == [(2, "insufficient_vram"), (3, "insufficient_vram")]
    assert all(isinstance(m, ErrorReplyMsg) for m in sent)
    assert [p.uid for p in stub.prefill_manager.pending_list] == [1] and not aborted  # the started one waits


def test_a_started_prompt_gets_the_error_after_the_wait(monkeypatch):
    monkeypatch.setattr(sched.time, "sleep", lambda _s: None)
    stub, sent, aborted = _stub(FakeGuard([0]), [_req(1, started=True)])
    for _ in range(sched._VRAM_STARVED_PASSES - 1):
        assert Scheduler._prefill_budget_now(stub) == 0
    assert not sent and not aborted
    Scheduler._prefill_budget_now(stub)
    assert aborted == [1] and [(m.uid, m.code) for m in sent] == [(1, "insufficient_vram")]
    assert not stub._pending_abort_acks  # the error is the terminal reply, not a second "request aborted"
    assert not stub.prefill_manager.pending_list


def test_the_wait_ends_when_the_vram_comes_back(monkeypatch):
    monkeypatch.setattr(sched.time, "sleep", lambda _s: None)
    guard = FakeGuard([0, 4096])
    stub, sent, _ = _stub(guard, [_req(1, started=True)])
    assert Scheduler._prefill_budget_now(stub) == 0 and stub._vram_starved == 1
    assert Scheduler._prefill_budget_now(stub) == 4096 and stub._vram_starved == 0 and not sent


def _passes(stub, n):
    return [Scheduler._prefill_budget_now(stub) for _ in range(n)]


def test_with_a_wait_every_prompt_keeps_its_place_until_the_vram_is_back(monkeypatch):
    monkeypatch.setattr(sched.time, "sleep", lambda _s: None)
    monkeypatch.setattr(sched, "_VRAM_WAIT", 10.0)
    guard = FakeGuard([0, 0, 0, 4096])
    stub, sent, aborted = _stub(guard, [_req(1, started=True), _req(2)])
    ask = sched._VRAM_WAIT_ASK
    assert _passes(stub, 3 * ask) == [0] * (3 * ask) and guard.asked == 3  # not a collective at every decode step
    assert _passes(stub, 1) == [4096]
    assert not sent and not aborted and not stub._vram_waiting
    assert [p.uid for p in stub.prefill_manager.pending_list] == [1, 2]


def test_each_prompt_is_refused_after_its_own_wait(monkeypatch):
    monkeypatch.setattr(sched.time, "sleep", lambda _s: None)
    monkeypatch.setattr(sched, "_VRAM_WAIT", 3.0)
    stub, sent, aborted = _stub(FakeGuard([0]), [_req(1, started=True)])
    ask = sched._VRAM_WAIT_ASK
    _passes(stub, 2 * ask)  # asked twice: one second of the fake clock
    stub.prefill_manager.pending_list.append(_req(2))
    _passes(stub, ask)
    assert aborted == [] and not sent  # 1 has waited two seconds, 2 none
    _passes(stub, ask)
    assert aborted == [1] and [(m.uid, m.code) for m in sent] == [(1, "insufficient_vram")]
    assert [p.uid for p in stub.prefill_manager.pending_list] == [2]
    _passes(stub, 3 * ask)
    assert [m.uid for m in sent] == [1, 2] and not stub.prefill_manager.pending_list and not stub._vram_waiting
