"""The thinking budget (server/generation.py): a thought still open after the budget is cut, and the same answer is
resumed after it by a second generation whose prompt carries the thought."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from freetoken.core import SamplingParams
from freetoken.message import TokenizeMsg, UserReply
from freetoken.server import generation
from freetoken.server.generation import (
    THINK_BUDGET_NOTE,
    THINK_LOOP_NOTE,
    GenSpec,
    ReasoningDelta,
    generate_events,
    generate_full,
)
from freetoken.tokenizer.qwen4_chat import segments


class State:
    """Canned replies per generation; records what the server sent and aborted."""

    def __init__(self, replies: dict[int, list[UserReply]], *, qwen4: bool = True) -> None:
        self.config = SimpleNamespace(
            mm=SimpleNamespace(text_model_only=False, disabled_encoders=frozenset()), model_path="/m",
            served_model_name="unit-model", tool_call_parser="llama3", reasoning_parser="qwen3",
        )
        self.replies, self.sent, self.aborted, self.next_uid = replies, [], [], 1
        self._manager = SimpleNamespace(_qwen4=object() if qwen4 else None)

    def frontend_tokenizer(self):
        return self._manager

    def new_user(self) -> int:
        self.next_uid += 1
        return self.next_uid

    async def send_one(self, msg) -> None:
        self.sent.append(msg)

    async def abort_user(self, uid: int) -> None:
        self.aborted.append(uid)

    async def wait_for_ack(self, uid: int):
        for reply in self.replies[uid]:
            yield reply


def _ack(uid: int, out: str, completion: int, *, prompt: int = 0, finished: bool = False) -> UserReply:
    return UserReply(uid=uid, incremental_output=out, finished=finished, prompt_tokens_delta=prompt,
                     completion_tokens_delta=completion, finish_reason="stop" if finished else None)


def _spec(**ctk) -> GenSpec:
    return GenSpec(messages=[{"role": "user", "content": "hi"}], sampling_params=SamplingParams(max_tokens=100),
                   chat_template_kwargs=ctk)


LONG = [_ack(1, "aa", 2, prompt=10), _ack(1, "bb", 2), _ack(1, "cc", 2), _ack(1, "</think>late", 2, finished=True)]


def test_a_thought_over_budget_is_cut_and_the_answer_resumed_after_it():
    st = State({1: LONG, 2: [_ack(2, "the ", 1, prompt=30), _ack(2, "answer", 1, finished=True)]})
    result = asyncio.run(generate_full(1, _spec(thinking_budget=4), st))
    assert st.aborted == [1]
    (msg,) = st.sent
    assert isinstance(msg, TokenizeMsg) and msg.uid == 2
    assert msg.chat_template_kwargs["thought_so_far"] == "aabb" + THINK_BUDGET_NOTE
    assert msg.sampling_params.max_tokens == 96
    assert result.reasoning == ("aabb" + THINK_BUDGET_NOTE).strip()
    assert result.content == "the answer"
    assert (result.prompt_tokens, result.completion_tokens, result.finish_reason) == (10, 6, "stop")


def test_a_thought_that_closes_within_the_budget_is_left_alone():
    st = State({1: [_ack(1, "aa", 2, prompt=10), _ack(1, "</think>", 1), _ack(1, "x" * 9, 9, finished=True)]})
    result = asyncio.run(generate_full(1, _spec(thinking_budget=4), st))
    assert (st.aborted, st.sent) == ([], [])
    assert (result.reasoning, result.content, result.completion_tokens) == ("aa", "x" * 9, 12)


@pytest.mark.parametrize("ctk, qwen4", [({}, True), ({"thinking_budget": 4, "enable_thinking": False}, True),
                                        ({"thinking_budget": 4}, False), ({"thinking_budget": True}, True)])
def test_no_budget_without_one_asked_thinking_on_and_a_prompt_that_can_carry_the_thought(ctk, qwen4):
    st = State({1: LONG}, qwen4=qwen4)
    result = asyncio.run(generate_full(1, _spec(**ctk), st))
    assert (st.aborted, st.sent) == ([], [])
    assert result.completion_tokens == 8


def test_the_server_wide_budget_applies_to_a_request_that_names_none(monkeypatch):
    monkeypatch.setattr(generation, "THINK_BUDGET", 2)
    st = State({1: LONG, 2: [_ack(2, "ok", 1, prompt=30, finished=True)]})
    result = asyncio.run(generate_full(1, _spec(), st))
    assert st.aborted == [1] and st.sent[0].chat_template_kwargs["thought_so_far"] == "aa" + THINK_BUDGET_NOTE
    assert result.content == "ok"


def test_the_stream_carries_the_note_and_a_reader_gone_aborts_the_second_generation():
    st = State({1: LONG, 2: [_ack(2, "the ", 1, prompt=30), _ack(2, "answer", 1, finished=True)]})

    async def run() -> str:
        thought = ""
        events = generate_events(1, _spec(thinking_budget=4), st)
        async for ev in events:
            if isinstance(ev, ReasoningDelta):
                thought += ev.text
            else:
                break  # the first content event: the client goes away
        await events.aclose()
        await asyncio.sleep(0)
        return thought

    assert asyncio.run(run()).strip() == ("aabb" + THINK_BUDGET_NOTE).strip()
    assert st.aborted == [1, 2]


LINE = "Hmm, I am not finding a clear bug. Let me look at the tests.\n"
LOOP = [_ack(1, "start\n", 2, prompt=10), *[_ack(1, LINE, 5) for _ in range(6)], _ack(1, "</think>late", 2, finished=True)]


def test_a_thought_that_repeats_a_line_is_cut_at_the_limit_and_resumed_with_its_own_note():
    st = State({1: LOOP, 2: [_ack(2, "answer", 3, prompt=40, finished=True)]})
    result = asyncio.run(generate_full(1, _spec(thinking_loop=4), st))
    assert st.aborted == [1]  # cut at the fourth copy of the line, not at the sixth
    thought = "start\n" + LINE * 4
    (msg,) = st.sent
    assert msg.chat_template_kwargs["thought_so_far"] == thought + THINK_LOOP_NOTE
    assert msg.sampling_params.max_tokens == 100 - 22
    assert result.reasoning == (thought + THINK_LOOP_NOTE).strip() and result.content == "answer"


def test_short_lines_and_a_few_copies_do_not_cut_a_thought():
    short = [_ack(1, "OK.\n", 1, prompt=10) for _ in range(9)] + [_ack(1, "</think>done", 2, finished=True)]
    st = State({1: short})
    assert asyncio.run(generate_full(1, _spec(thinking_loop=4), st)).content == "done" and not st.aborted
    st = State({1: LOOP})
    assert asyncio.run(generate_full(1, _spec(thinking_loop=7), st)).content == "late" and not st.aborted


def test_a_line_streamed_in_pieces_is_counted_once_it_ends():
    pieces = [_ack(1, "x\n", 1, prompt=10)]
    for _ in range(3):
        pieces += [_ack(1, LINE[:20], 2), _ack(1, LINE[20:], 3)]
    st = State({1: pieces + [_ack(1, "</think>late", 2, finished=True)], 2: [_ack(2, "answer", 3, finished=True)]})
    assert asyncio.run(generate_full(1, _spec(thinking_loop=3), st)).content == "answer" and st.aborted == [1]


def test_the_prompt_ends_with_the_thought_so_far_closed():
    text = "".join(s for s, _ in segments([{"role": "user", "content": "hi"}], thought_so_far=" so far\n"))
    assert text.endswith("<|im_start|>assistant\n<think>so far</think>")
    off = "".join(s for s, _ in segments([{"role": "user", "content": "hi"}], enable_thinking=False, thought_so_far="x"))
    assert off.endswith("<|im_start|>assistant\n<think></think>")


def test_the_cut_line_reaches_the_server_log():
    """A thought's cut is logged at INFO: the module's logger must be one the server's log shows at that level."""
    import logging

    from freetoken.server import generation

    assert generation.logger.handlers and generation.logger.isEnabledFor(logging.INFO)
