"""Mistral 5 v15 parsers: [THINK]/[/THINK] reasoning and [TOOL_CALLS]name[ARGS]{json} tools."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from freetoken.message import UserReply
from freetoken.models.register import _MODEL_REGISTRY
from freetoken.server.args import parse_args
from freetoken.server.function_call_parser import FunctionCallParser
from freetoken.server.generation import (
    ContentDelta,
    GenSpec,
    ReasoningDelta,
    ToolCallArgsDelta,
    ToolCallStart,
    ToolCallsDelta,
    _make_reasoning_parser,
    generate_events,
    generate_full,
)
from freetoken.server.reasoning_parser import ReasoningParser, build_reasoning_parser

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Return weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {"type": "object", "properties": {"filePath": {"type": "string"}}},
        },
    },
]


def _feed(parser, chunks):
    texts, calls = [], []
    for chunk in chunks:
        normal, chunk_calls = parser.parse_stream_chunk(chunk)
        texts.append(normal)
        calls.extend(chunk_calls)
    return texts, calls


def _random_chunks(text, seed, max_step=7):
    import random

    rng = random.Random(seed)
    out, i = [], 0
    while i < len(text):
        step = rng.randint(1, max_step)
        out.append(text[i : i + step])
        i += step
    return out


# --------------------------------------------------------------------------- #
# Reasoning parser
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 1000])
@pytest.mark.parametrize(
    ("text", "expected_reasoning", "expected_content"),
    [
        ("[THINK]weigh options[/THINK]final answer", "weigh options", "final answer"),
        ("plain answer only", "", "plain answer only"),
        ("[THINK]truncated thought", "truncated thought", ""),
        ("[THINK]need a tool[TOOL_CALLS]get_weather[ARGS]{}", "need a tool",
         "[TOOL_CALLS]get_weather[ARGS]{}"),
        ("[TOOL_CALLS]get_weather[ARGS]{}", "", "[TOOL_CALLS]get_weather[ARGS]{}"),
        ("[THINK]done[/THINK][TOOL_CALLS]get_weather[ARGS]{}", "done",
         "[TOOL_CALLS]get_weather[ARGS]{}"),
    ],
)
def test_mistral_reasoning_stream_matches_non_stream(text, expected_reasoning, expected_content, chunk_size):
    non_stream = ReasoningParser("mistral", force_reasoning=False)
    assert non_stream.parse_non_stream(text) == (
        expected_reasoning.strip(),
        expected_content.strip(),
    )
    stream = ReasoningParser("mistral", force_reasoning=False)
    chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    reasoning, content = "", ""
    for chunk in chunks:
        r, c = stream.parse_stream_chunk(chunk)
        reasoning += r
        content += c
    fr, fc = stream.flush()
    reasoning += fr
    content += fc
    assert reasoning.strip() == expected_reasoning.strip()
    assert content.strip() == expected_content.strip()


def test_mistral_reasoning_defaults_and_parser_registration():
    # The v15 template does not pre-open [THINK]; ReasoningParser("mistral") must not force it.
    parser = ReasoningParser("mistral")
    assert parser.detector.force_reasoning is False
    assert parser.parse_non_stream("direct answer") == ("", "direct answer")
    built = build_reasoning_parser(SimpleNamespace(reasoning_parser="mistral"), True)
    assert built is not None and built.detector.force_reasoning is False
    spec = GenSpec(messages=[], sampling_params=None, chat_template_kwargs={"enable_thinking": True},
                   template_tools=TOOLS)
    state = SimpleNamespace(config=SimpleNamespace(reasoning_parser="mistral"))
    parser = _make_reasoning_parser(spec, state)
    assert parser is not None and parser.detector.force_reasoning is False


def test_mistral_reasoning_tool_marker_not_delayed_when_chunk_split():
    parser = ReasoningParser("mistral", force_reasoning=False)
    text = "[THINK]thinking..." + "[TOOL_CALLS]get_weather[ARGS]{}"
    chunks = [text[i : i + 4] for i in range(0, len(text), 4)]
    reasoning, content = "", ""
    saw_tool_early = False
    for chunk in chunks:
        r, c = parser.parse_stream_chunk(chunk)
        reasoning += r
        content += c
        if "[TOOL_CALLS]" in content:
            saw_tool_early = True
    fr, fc = parser.flush()
    reasoning += fr
    content += fc
    assert saw_tool_early
    assert reasoning.strip() == "thinking..."
    assert content == "[TOOL_CALLS]get_weather[ARGS]{}"


# --------------------------------------------------------------------------- #
# Tool-call parser
# --------------------------------------------------------------------------- #


def test_mistral_v15_non_stream_forms_and_namespaced_unknown():
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral")
    result = parser.parse_non_stream('[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}')
    assert result.normal_text == ""
    assert len(result.calls) == 1 and result.calls[0].name == "get_weather"
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}

    result = parser.parse_non_stream(
        'Let me check. [TOOL_CALLS]read[ARGS]{"filePath": "/a"}'
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Rome"} final text.'
    )
    assert len(result.calls) == 2
    assert [c.name for c in result.calls] == ["read", "get_weather"]
    assert result.normal_text == "Let me check. final text."
    assert json.loads(result.calls[1].parameters) == {"city": "Rome"}

    # v13/v15 JSON arguments can be non-object values; { fallback is accepted.
    result = parser.parse_non_stream('[TOOL_CALLS]f[ARGS]"blabla"')
    assert len(result.calls) == 1 and result.calls[0].parameters == '"blabla"'
    result = parser.parse_non_stream('[TOOL_CALLS]read{"filePath": "/b"}')
    assert len(result.calls) == 1 and json.loads(result.calls[0].parameters) == {"filePath": "/b"}
    result = parser.parse_non_stream('[TOOL_CALLS]f[ARGS]{"x": "é"}')
    assert result.calls[0].parameters == '{"x": "é"}'

    # legacy pre-v11 JSON-array format still parses through the same "mistral" name
    result = parser.parse_non_stream(
        '[TOOL_CALLS] [{"name":"get_weather","arguments":{"city":"Paris"}}]'
    )
    assert result.normal_text == "" and len(result.calls) == 1
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_mistral_v15_stream_matches_non_stream(seed):
    text = (
        "Let me check. [TOOL_CALLS]read[ARGS]{\"filePath\": \"/tmp/a\"}"
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"note\": \"é\"} Done."
    )
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral")
    assert parser.supports_streaming() and parser.args_fragments_prefix_stable()
    texts, calls = _feed(parser, _random_chunks(text, seed))
    tail = parser.finish_stream()
    assert " ".join(("".join(texts) + tail).split()) == "Let me check. Done."
    names = [c for c in calls if c.name is not None]
    assert [c.name for c in names] == ["read", "get_weather"]
    assert [c.tool_index for c in names] == [0, 1]
    assert all(c.parameters == "" for c in names)
    # Arguments stream as prefix-stable fragments per call and close to valid JSON.
    per_call = {0: "", 1: ""}
    for c in calls:
        if c.name is None:
            per_call[c.tool_index] += c.parameters
    assert json.loads(per_call[0]) == {"filePath": "/tmp/a"}
    assert json.loads(per_call[1]) == {"city": "Paris", "note": "é"}
    # non-stream agrees
    full = FunctionCallParser(TOOLS, tool_call_parser="mistral").parse_non_stream(text)
    assert [c.name for c in full.calls] == ["read", "get_weather"]
    assert full.normal_text == "Let me check. Done."


def test_mistral_v15_long_value_streams_many_fragments():
    long_value = "line one...\n" * 40
    args = json.dumps({"filePath": long_value})
    text = "[TOOL_CALLS]read[ARGS]" + args
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral")
    texts, calls = _feed(parser, _random_chunks(text, 23, max_step=6))
    names = [c for c in calls if c.name]
    frags = [c for c in calls if c.name is None]
    assert [c.name for c in names] == ["read"]
    assert len(frags) >= 10
    assert json.loads("".join(c.parameters for c in frags)) == {"filePath": long_value}
    assert "".join(texts) + parser.finish_stream() == ""


def test_mistral_v15_unknown_tool_forwarded_and_disallowed_filtered(monkeypatch):
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral")
    result = parser.parse_non_stream('[TOOL_CALLS]not_declared[ARGS]{"city": "Paris"}')
    assert len(result.calls) == 1 and result.calls[0].name == "not_declared"
    assert result.calls[0].tool_index == -1
    assert json.loads(result.calls[0].parameters) == {"city": "Paris"}

    import freetoken.server.function_call_parser as fcp

    monkeypatch.setattr(fcp, "FORWARD_UNKNOWN_TOOLS", False)
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral")
    result = parser.parse_non_stream('[TOOL_CALLS]not_declared[ARGS]{"city": "Paris"}')
    assert result.calls == []


def test_mistral_v15_truncated_arguments_partial_string_recovered_as_prefix_stable():
    text = '[TOOL_CALLS]read[ARGS]{"filePath": "/a'
    parser = FunctionCallParser(TOOLS, tool_call_parser="mistral")
    texts, calls = _feed(parser, _random_chunks(text, 3, max_step=4))
    assert "".join(texts) == ""
    args = "".join(c.parameters for c in calls if c.name is None)
    assert args == '{"filePath": "/a'
    assert args.startswith('{"filePath": "/a')


# --------------------------------------------------------------------------- #
# Generation-level reasoning + tool pipeline
# --------------------------------------------------------------------------- #


class _FakeState:
    def __init__(self, chunks):
        self.config = SimpleNamespace(tool_call_parser="mistral", reasoning_parser="mistral")
        self._chunks = chunks

    async def wait_for_ack(self, uid):
        last = len(self._chunks) - 1
        for i, chunk in enumerate(self._chunks):
            yield UserReply(
                uid=uid,
                incremental_output=chunk,
                finished=(i == last),
                prompt_tokens_delta=1 if i == 0 else 0,
                completion_tokens_delta=1,
            )


def _spec():
    return GenSpec(messages=[], sampling_params=None, parser_tools=TOOLS, template_tools=TOOLS)


def test_mistral_generation_reasoning_then_tool_stream_and_non_stream():
    text = (
        "[THINK]I should read the file first.[/THINK]Reading it now. "
        '[TOOL_CALLS]read[ARGS]{"filePath": "/tmp/a"}'
    )
    chunks = _random_chunks(text, 11, max_step=5)
    state = _FakeState(chunks)

    async def run():
        return [ev async for ev in generate_events(42, _spec(), state)]

    events = asyncio.run(run())
    reasoning = "".join(ev.text for ev in events if isinstance(ev, ReasoningDelta))
    content = "".join(ev.text for ev in events if isinstance(ev, ContentDelta))
    starts = [ev for ev in events if isinstance(ev, ToolCallStart)]
    closes = [c for ev in events if isinstance(ev, ToolCallsDelta) for c in ev.calls]
    args = "".join(ev.fragment for ev in events if isinstance(ev, ToolCallArgsDelta))
    assert reasoning.strip() == "I should read the file first."
    assert content.strip() == "Reading it now."
    assert [s.name for s in starts] == ["read"]
    assert len(closes) == 1 and json.loads(args) == {"filePath": "/tmp/a"}
    assert events[-1].finish_reason == "tool_calls"

    full = asyncio.run(generate_full(42, _spec(), _FakeState([text])))
    assert full.reasoning.strip() == "I should read the file first."
    assert full.content.strip() == "Reading it now."
    assert [c.name for c in full.tool_calls] == ["read"]
    assert json.loads(full.tool_calls[0].parameters) == {"filePath": "/tmp/a"}


# --------------------------------------------------------------------------- #
# Auto-inference and CLI choices
# --------------------------------------------------------------------------- #


def test_mistral_large5_auto_selects_mistral_parsers(monkeypatch):
    class _Config:
        def to_dict(self):
            return {"architectures": ["MistralLarge5ForCausalLM"], "model_type": "mistral_large5"}

    monkeypatch.setattr("freetoken.utils.cached_load_hf_config", lambda _path: _Config())
    args, _ = parse_args(["--model", "/models/anon"])
    assert (args.tool_call_parser, args.reasoning_parser) == ("mistral", "mistral")
    assert "MistralLarge5ForCausalLM" in _MODEL_REGISTRY

    args, _ = parse_args(["--model", "/models/anon", "--tool-call-parser", "mistral",
                          "--reasoning-parser", "mistral"])
    assert (args.tool_call_parser, args.reasoning_parser) == ("mistral", "mistral")
