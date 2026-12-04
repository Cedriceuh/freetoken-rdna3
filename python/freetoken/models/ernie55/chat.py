"""ERNIE 5.5 Flash: the OpenAI chat surface around the release's template -- messages in, tool calls out.

Pure text work (no GPU, no checkpoint): what a chat client sends is brought to what the template reads, and what the
model writes -- ``<ernie:tool_call>`` blocks of ``<invoke name="..."><parameter name="...">value</parameter></invoke>``
-- is turned back into the API's ``tool_calls``.
"""

from __future__ import annotations

import json
import re
import uuid

TOOL_OPEN, TOOL_CLOSE = "<ernie:tool_call>", "</ernie:tool_call>"
_INVOKE = re.compile(r'<invoke name="([^"]*)">(.*?)</invoke>', re.S)
_PARAM = re.compile(r'<parameter name="([^"]*)">(.*?)</parameter>', re.S)
_BROKEN = "\N{REPLACEMENT CHARACTER}"  # what a decoder writes for a character whose bytes are not all there yet


def text_of(content) -> str:
    """A message's content as the template's string: a list of parts keeps its text parts, in order."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type", "text") == "text":
                parts.append(str(part.get("text", "")))
        return "".join(parts)
    return str(content)


def normalise_messages(messages: list) -> list:
    """The client's messages as the template reads them: string contents, ``developer`` as ``system``, and an
    assistant's earlier tool calls with their arguments as a mapping (the API carries them as a JSON string, which the
    template would paste as it is instead of writing the model's own ``<parameter>`` form)."""
    out = []
    for message in messages:
        message = dict(message)
        if message.get("role") == "developer":
            message["role"] = "system"
        message["content"] = text_of(message.get("content"))
        calls = message.get("tool_calls")
        if calls:
            fixed = []
            for call in calls:
                function = dict(call.get("function") or call)
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        parsed = json.loads(arguments) if arguments.strip() else {}
                    except ValueError:
                        parsed = None
                    if isinstance(parsed, dict):
                        function["arguments"] = parsed
                fixed.append({"function": function})
            message["tool_calls"] = fixed
        out.append(message)
    return out


def _properties(tools) -> dict:
    """``{tool name: {parameter name: its JSON schema}}`` from the request's tools."""
    out = {}
    for tool in tools or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        function = function if isinstance(function, dict) else tool
        if isinstance(function, dict) and function.get("name"):
            out[function["name"]] = ((function.get("parameters") or {}).get("properties") or {})
    return out


def _value(raw: str, schema: dict | None):
    """A parameter's text as its JSON value: a string parameter stays as written, anything else is read as JSON when it
    parses (the template writes non-strings as JSON) and kept as text when it does not."""
    kind = (schema or {}).get("type")
    if kind == "string" or (isinstance(kind, list) and "string" in kind and not raw.strip().startswith(("{", "["))):
        return raw
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def parse_tool_calls(text: str, tools=None) -> tuple[str, list]:
    """``(content, tool_calls)`` of a generated answer. Without a well-formed call the text is the content, whole."""
    start = text.find(TOOL_OPEN)
    if start < 0:
        return text, []
    body = text[start + len(TOOL_OPEN):]
    end = body.find(TOOL_CLOSE)
    body = body if end < 0 else body[:end]
    properties = _properties(tools)
    calls = []
    for name, inner in _INVOKE.findall(body):
        schemas = properties.get(name, {})
        arguments = {key: _value(raw, schemas.get(key)) for key, raw in _PARAM.findall(inner)}
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}})
    if not calls:
        return text, []
    return text[:start].rstrip(), calls


class IncrementalText:
    """The text of a growing token list, a token at a time, without decoding the whole list at every token: the tail
    since the last settled point is decoded with one token of context, and a tail that ends inside a character
    (the replacement mark) waits for the tokens that complete it."""

    def __init__(self, decode) -> None:
        self.decode = decode
        self.prefix = self.read = 0
        self.text = ""

    def push(self, tokens: list[int]) -> str:
        if len(tokens) > self.read:
            before = self.decode(tokens[self.prefix:self.read])
            now = self.decode(tokens[self.prefix:])
            if not now.endswith(_BROKEN):
                self.text += now[len(before):]
                self.prefix, self.read = self.read, len(tokens)
        return self.text


class ContentStream:
    """What of the text so far may be streamed as content: everything before a tool call, less a tail that could be
    the beginning of its tag."""

    def __init__(self) -> None:
        self.sent = 0

    def feed(self, text: str, final: bool = False) -> str:
        cut = text.find(TOOL_OPEN)
        if cut < 0:
            cut = len(text)
            if not final:
                for size in range(min(len(TOOL_OPEN) - 1, cut), 0, -1):
                    if text.endswith(TOOL_OPEN[:size]):
                        cut -= size
                        break
        piece = text[self.sent:cut] if cut > self.sent else ""
        self.sent = max(self.sent, cut)
        return piece


__all__ = ["ContentStream", "IncrementalText", "TOOL_CLOSE", "TOOL_OPEN", "normalise_messages", "parse_tool_calls",
           "text_of"]
