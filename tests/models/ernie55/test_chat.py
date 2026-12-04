"""ERNIE 5.5 Flash (``ernie5_5``): the chat surface's text work (no GPU, no checkpoint).

A chat client (an agent) sends messages with parts, tool definitions and its earlier tool calls as JSON strings, and
reads ``tool_calls`` back. The model reads and writes the release's own form. These tests pin the two directions.
"""

from __future__ import annotations

import json

from freetoken.models.ernie55.chat import ContentStream, IncrementalText, normalise_messages, parse_tool_calls
from freetoken.models.ernie55.tokenizer import render_chat

TOOLS = [{"type": "function", "function": {"name": "bash", "description": "Run a command", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"},
                                     "env": {"type": "object"}}, "required": ["command"]}}}]
ANSWER = ('I will look.<ernie:tool_call>\n<invoke name="bash"><parameter name="command">ls -la</parameter>'
          '<parameter name="timeout">30</parameter></invoke>\n</ernie:tool_call>')


def test_a_generated_call_becomes_the_apis_tool_call():
    content, calls = parse_tool_calls(ANSWER, TOOLS)
    assert content == "I will look."
    assert len(calls) == 1 and calls[0]["type"] == "function" and calls[0]["id"].startswith("call_")
    assert calls[0]["function"]["name"] == "bash"
    assert json.loads(calls[0]["function"]["arguments"]) == {"command": "ls -la", "timeout": 30}


def test_a_string_parameter_stays_text_even_when_it_reads_as_json():
    text = '<ernie:tool_call>\n<invoke name="bash"><parameter name="command">123</parameter></invoke>\n</ernie:tool_call>'
    _, calls = parse_tool_calls(text, TOOLS)
    assert json.loads(calls[0]["function"]["arguments"]) == {"command": "123"}, "the schema says string"
    _, calls = parse_tool_calls(text.replace("command", "timeout"), TOOLS)
    assert json.loads(calls[0]["function"]["arguments"]) == {"timeout": 123}


def test_several_calls_and_a_call_cut_before_its_closing_tag():
    two = ('<ernie:tool_call>\n<invoke name="bash"><parameter name="command">a</parameter></invoke>\n'
           '<invoke name="bash"><parameter name="command">b\nc</parameter></invoke>\n')  # max_tokens hit: no closing tag
    content, calls = parse_tool_calls(two, TOOLS)
    assert content == "" and [json.loads(c["function"]["arguments"])["command"] for c in calls] == ["a", "b\nc"]


def test_text_without_a_well_formed_call_is_content():
    assert parse_tool_calls("plain answer", TOOLS) == ("plain answer", [])
    broken = "see <ernie:tool_call>\n<invoke name="
    assert parse_tool_calls(broken, TOOLS) == (broken, [])


def test_the_clients_messages_reach_the_template_in_the_models_own_form():
    messages = normalise_messages([
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": [{"type": "text", "text": "List "}, {"type": "text", "text": "files."}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls", "timeout": 5}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "a.txt"},
    ])
    assert messages[1]["content"] == "List files." and messages[2]["content"] == ""
    prompt = render_chat(messages, tools=TOOLS)
    assert ('<ernie:tool_call>\n<invoke name="bash"><parameter name="command">ls</parameter>'
            '<parameter name="timeout">5</parameter></invoke>\n</ernie:tool_call>') in prompt, prompt
    assert "<ernie:tool_output>a.txt</ernie:tool_output>" in prompt and "<ernie:tool_list>" in prompt
    assert '"arguments"' not in prompt.split("</ernie:tool_list>")[1], "the JSON string must not be pasted as it is"


def test_a_call_the_model_wrote_is_read_back_as_it_was_written():
    """What the server parsed out of an answer, sent back by the client, renders to the answer's own text: the next
    turn's prompt then continues the tokens the caches hold."""
    content, calls = parse_tool_calls(ANSWER, TOOLS)
    prompt = render_chat(normalise_messages([{"role": "user", "content": "go"},
                                             {"role": "assistant", "content": content, "tool_calls": calls}]), tools=TOOLS)
    assert ANSWER in prompt, prompt


def test_the_stream_holds_back_a_tool_call_and_what_could_begin_one():
    stream = ContentStream()
    assert stream.feed("Hello <") == "Hello ", "a '<' could begin the tag"
    assert stream.feed("Hello <b>") == "<b>", "it did not"
    assert stream.feed("Hello <b> x<ernie:tool_call>\n<invoke") == " x"
    assert stream.feed("Hello <b> x<ernie:tool_call>\n<invoke name=", final=True) == ""
    tail = ContentStream()
    assert tail.feed("a <ernie:tool") == "a " and tail.feed("a <ernie:tool", final=True) == "<ernie:tool"


def test_text_grows_a_token_at_a_time_and_waits_for_a_whole_character():
    pieces = {1: "Hel", 2: "lo", 3: b"\xc3".decode("utf-8", "replace"), 4: ""}

    def decode(tokens):
        raw = b"".join({1: b"Hel", 2: b"lo ", 3: b"\xc3", 4: b"\xa9"}[t] for t in tokens)
        return raw.decode("utf-8", "replace")

    text = IncrementalText(decode)
    assert text.push([1]) == "Hel" and text.push([1, 2]) == "Hello "
    assert text.push([1, 2, 3]) == "Hello ", "half a character: wait"
    assert text.push([1, 2, 3, 4]) == "Hello " + b"\xc3\xa9".decode() and pieces
