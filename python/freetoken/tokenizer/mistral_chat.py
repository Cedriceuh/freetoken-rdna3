"""Mistral Tekken v15 chat template renderer (no mistral-common dependency).

Produces the v15 wire layout of ``InstructTokenizerV15`` / the generated chat
template::

    <s> [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]*
    [AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]? [MODEL_SETTINGS]{...}[/MODEL_SETTINGS]?
    [INST]user[/INST]
    [THINK]...[/THINK]? content? ([TOOL_CALLS]name[ARGS]{json})+ </s>?
    ([TOOL_RESULTS]content[/TOOL_RESULTS])*
    ...

Tools and model settings attach to the first user message (v13+); settings
default ``reasoning_effort`` to the tokenizer's builder default and sort the
top-level keys alphabetically.  Special markers are literal strings here: the
Tekken tokenizer registers them as added tokens, so encoding the rendered text
with ``add_special_tokens=False`` maps them to their real ids.

An image of a user message or of a tool result is one ``[IMG]``, which the image processor
expands (mm/processors/mistral5_nano.py). The same letters in a text are kept apart from it by
``LITERAL_MARK``, on which the tokenizer cuts the prompt: they would count as one more image.
"""

from __future__ import annotations

import itertools
import json
import re
from typing import Any

# a Unicode noncharacter, never in a text; ahead of "]", where the pre-tokenizer cuts anyway: the tokens of plain text
LITERAL_MARK = chr(0xFDD0)
_IMAGE_LITERAL = re.compile(r"(\[IMG(?:_BREAK|_END)?)\]")


class _Image:
    """An image's place among the strings of a content."""


_IMAGE = _Image()

_JSON_SCHEMA_TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}
_JSON_OBJECT_OR_ARRAY_SCHEMA = {"anyOf": [{"type": "object"}, {"type": "array"}]}


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _validate_json_schema(schema: Any) -> None:
    """Minimal Draft-7 shape check matching the builder's rejection of bad schemas."""
    if not isinstance(schema, dict):
        raise ValueError("json_schema is not a valid JSON schema (must be an object)")
    schema_type = schema.get("type")
    if schema_type is not None:
        types = schema_type if isinstance(schema_type, list) else [schema_type]
        if not types or any(t not in _JSON_SCHEMA_TYPES for t in types):
            raise ValueError("json_schema is not a valid JSON schema")
    properties = schema.get("properties")
    if properties is not None:
        if not isinstance(properties, dict):
            raise ValueError("json_schema is not a valid JSON schema")
        for sub in properties.values():
            _validate_json_schema(sub)
    items = schema.get("items")
    if isinstance(items, dict):
        _validate_json_schema(items)
    if "anyOf" in schema or "oneOf" in schema or "allOf" in schema:
        branch = schema.get("anyOf") or schema.get("oneOf") or schema.get("allOf")
        if not isinstance(branch, list):
            raise ValueError("json_schema is not a valid JSON schema")
        for sub in branch:
            _validate_json_schema(sub)


def _content(content: Any, *, role: str, images: bool = False) -> list[str | _Image]:
    """The texts and (``images``) images of a message's content."""
    if content is None:
        return []
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        out: list[str | _Image] = []
        for block in content:
            if isinstance(block, str):
                out.append(block)
                continue
            if not isinstance(block, dict):
                raise ValueError(f"Unsupported content block in {role} message")
            btype = block.get("type")
            if btype == "text":
                out.append(block.get("text") or "")
            elif btype in ("thinking", "think"):
                raise ValueError("ThinkChunk in this message is not supported for this model")
            elif images and btype in ("image", "image_url"):
                out.append(_IMAGE)
            elif btype in ("image", "image_url", "input_audio", "audio_url", "audio"):
                raise ValueError(f"{role} image/audio content is not supported by Mistral 5 Nano")
            else:
                raise ValueError(f"Unsupported content block type {btype!r} in {role} message")
        return out
    raise ValueError(f"Unsupported content type in {role} message: {type(content).__name__}")


def _joined(contents: list[list[str | _Image]]) -> list[str | _Image]:
    """The contents of messages in a row as v15 joins them: texts of one message as they are, those of two with a blank
    line between, and a text followed by an image alone after that image."""
    out: list[str | _Image] = []
    for content in contents:
        join = "\n\n"
        for part in content:
            if part is _IMAGE:
                out.append(part)
            elif part:
                if out and out[-1] is not _IMAGE:
                    out[-1] += join + part
                else:
                    out.append(part)
                join = ""
    if len(out) == 2 and out[1] is _IMAGE and out[0] is not _IMAGE:
        out.reverse()
    return out


def order_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages with each run of tool results in the order of the calls it answers, unknown ids last (v15's normalizer)."""
    out: list[dict[str, Any]] = []
    order: dict[str, int] = {}
    for role, group in itertools.groupby(messages, key=lambda m: m.get("role")):
        run = list(group)
        if role == "assistant":
            ids = [call.get("id") for m in run for call in m.get("tool_calls") or [] if isinstance(call, dict)]
            order = {cid: i for i, cid in enumerate(filter(None, ids))}
        elif role == "tool":
            run.sort(key=lambda m: order.get(m.get("tool_call_id") or m.get("id") or "", float("inf")))
            order = {}
        out.extend(run)
    return out


def _parse_arguments(arguments: Any) -> Any:
    if arguments is None:
        return {}
    if isinstance(arguments, str):
        try:
            return json.loads(arguments)
        except (json.JSONDecodeError, ValueError, RecursionError):
            return arguments
    return arguments


def _assistant_content_parts(message: dict[str, Any]) -> list[tuple[str, str, bool]]:
    content = message.get("content")
    parts: list[tuple[str, str, bool]] = []
    if isinstance(content, str):
        if content:
            parts.append(("text", content, True))
    elif content is None:
        pass
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                if block:
                    parts.append(("text", block, True))
                continue
            if not isinstance(block, dict):
                raise ValueError("Unsupported content block in assistant message")
            btype = block.get("type")
            if btype == "text":
                text = block.get("text") or ""
                if text:
                    parts.append(("text", text, True))
            elif btype in ("thinking", "think"):
                text = block.get("thinking")
                if text is None:
                    text = block.get("text") or ""
                closed = block.get("closed", True)
                parts.append(("thinking", text, bool(closed)))
            elif btype in ("image", "image_url", "input_audio", "audio_url", "audio"):
                raise ValueError("assistant image/audio content is not supported by Mistral 5 Nano")
            else:
                raise ValueError(f"Unsupported content block type {btype!r} in assistant message")
    else:
        raise ValueError(f"Unsupported assistant content type: {type(content).__name__}")

    reasoning_content = message.get("reasoning_content")
    reasoning = message.get("reasoning")
    if reasoning_content is not None and reasoning is not None and reasoning_content != reasoning:
        raise ValueError("`reasoning_content` and `reasoning` should be equal.")
    thinking = reasoning_content if reasoning_content is not None else reasoning
    if thinking:
        has_thinking_chunk = any(kind == "thinking" for kind, _, _ in parts)
        if has_thinking_chunk:
            raise ValueError(
                "Message cannot have both thinking chunks in `content` and a top-level "
                "`reasoning` or `reasoning_content` field."
            )
        parts.insert(0, ("thinking", str(thinking), True))
    return parts


def _normalize_tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    raw_calls = message.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise ValueError(f"tool_calls must be a list, got {type(raw_calls).__name__}")
    calls: list[dict[str, Any]] = []
    for raw in raw_calls:
        if not isinstance(raw, dict):
            raise ValueError("tool_calls entries must be objects")
        fn = raw.get("function") or {}
        if not isinstance(fn, dict):
            raise ValueError("tool_calls function must be an object")
        calls.append(
            {
                "id": raw.get("id"),
                "name": fn.get("name") or "",
                "arguments": _parse_arguments(fn.get("arguments")),
            }
        )
    return calls


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate/aggregate messages like InstructRequestNormalizerV15."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("Conversation must have at least one message")
    first_role = messages[0].get("role")
    if first_role == "developer":
        first_role = "system"
    if len(messages) == 1 and first_role not in ("user", "system"):
        raise ValueError("Conversation must start with a user message or system message")

    if not all(isinstance(raw, dict) for raw in messages):
        raise ValueError("messages entries must be objects")
    prepared: list[dict[str, Any]] = []
    for raw in order_tool_results(messages):
        role = raw.get("role")
        if role == "developer":
            role = "system"
        if role == "system":
            # Reject ThinkChunk blocks in system content like v15's encoder.
            content = raw.get("content")
            if isinstance(content, list) and any(
                isinstance(b, dict) and b.get("type") in ("thinking", "think") for b in content
            ):
                raise ValueError("ThinkChunk in system message is not supported for this model")
            prepared.append({"role": "system", "content": _joined([_content(content, role="system")])})
        elif role == "user":
            prepared.append({"role": "user", "content": _content(raw.get("content"), role="user", images=True)})
        elif role == "assistant":
            parts = _assistant_content_parts(raw)
            calls = _normalize_tool_calls(raw)
            prefix = bool(raw.get("prefix", False))
            has_text = any(kind == "text" and text for kind, text, _ in parts)
            has_thinking = any(kind == "thinking" and text for kind, text, _ in parts)
            if not has_text and not calls and not has_thinking:
                raise ValueError("Invalid assistant message: must have non-empty content or tool_calls.")
            prepared.append(
                {"role": "assistant", "parts": parts, "tool_calls": calls, "prefix": prefix}
            )
        elif role == "tool":
            prepared.append(
                {"role": "tool", "content": _joined([_content(raw.get("content"), role="tool", images=True)])}
            )
        else:
            raise ValueError(f"Unsupported message role: {role!r}")

    merged: list[dict[str, Any]] = []
    i = 0
    while i < len(prepared):
        role = prepared[i]["role"]
        group: list[dict[str, Any]] = []
        while i < len(prepared) and prepared[i]["role"] == role:
            group.append(prepared[i])
            i += 1
        if role in ("system", "tool"):
            merged.extend(group)
        elif role == "user":
            merged.append({"role": "user", "content": _joined([m["content"] for m in group])})
        elif role == "assistant":
            parts: list[tuple[str, str, bool]] = []
            calls: list[dict[str, Any]] = []
            prefix = False
            for gi, m in enumerate(group):
                for pi, (kind, text, closed) in enumerate(m["parts"]):
                    # Between messages v15 joins adjacent text with "\n\n"; inside one
                    # message text chunks are already concatenated by the renderer.
                    if (
                        gi > 0
                        and pi == 0
                        and kind == "text"
                        and text
                        and parts
                        and parts[-1][0] == "text"
                        and parts[-1][1]
                    ):
                        parts[-1] = ("text", parts[-1][1] + "\n\n" + text, True)
                    else:
                        parts.append((kind, text, closed))
                calls.extend(m["tool_calls"])
                prefix = prefix or m["prefix"]
            merged.append({"role": "assistant", "parts": parts, "tool_calls": calls, "prefix": prefix})

    if merged and merged[0]["role"] == "assistant":
        merged.insert(0, {"role": "user", "content": []})
    return merged


def _normalize_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            raise ValueError("tools entries must be objects")
        fn = tool.get("function")
        if not isinstance(fn, dict):
            raise ValueError("tools entries must carry a function object")
        description = fn.get("description")
        parameters = fn.get("parameters")
        normalized.append(
            {
                "type": tool.get("type", "function"),
                "function": {
                    "name": fn.get("name"),
                    "description": "" if description is None else description,
                    "parameters": {} if parameters is None else parameters,
                },
            }
        )
    return normalized


def _render_model_settings(
    builder: dict[str, Any] | None,
    reasoning_effort: Any,
    response_format: Any,
) -> str:
    if not builder:
        if reasoning_effort is not None:
            # No settings builder: behave like a pre-v15 template that ignores the knob.
            pass
        return ""
    effort_builder = builder.get("reasoning_effort")
    schema_builder = builder.get("json_schema")
    settings: dict[str, Any] = {}

    if schema_builder is not None:
        json_schema: dict[str, Any] | None = None
        if response_format is not None:
            if not isinstance(response_format, dict):
                raise ValueError("response_format must be an object")
            rf_type = response_format.get("type", "text")
            if rf_type not in ("text", "json_object", "json_schema"):
                raise ValueError(
                    "Response format type must be one of text, json_object or json_schema, "
                    f"got {rf_type}."
                )
            if rf_type == "json_schema":
                rf_schema = response_format.get("json_schema")
                if not isinstance(rf_schema, dict) or rf_schema.get("schema") is None:
                    raise ValueError("Response format `json_schema` must define the schema")
                json_schema = rf_schema["schema"]
            elif rf_type == "json_object":
                json_schema = _JSON_OBJECT_OR_ARRAY_SCHEMA
        if json_schema is not None:
            _validate_json_schema(json_schema)
            settings["json_schema"] = json_schema

    if effort_builder is not None:
        values = [str(v) for v in effort_builder.get("values", [])]
        default = effort_builder.get("default")
        if reasoning_effort is None:
            effort = default
        else:
            effort = reasoning_effort
        if not isinstance(effort, str) or effort not in values:
            if len(values) == 2:
                allowed = f'either "{values[0]}" or "{values[1]}"'
            else:
                allowed = "one of " + ", ".join(f'"{v}"' for v in values)
            raise ValueError(f"reasoning_effort must be {allowed}")
        settings["reasoning_effort"] = effort

    if not settings:
        return ""
    ordered = {key: settings[key] for key in sorted(settings)}
    return "[MODEL_SETTINGS]" + _json_dumps(ordered) + "[/MODEL_SETTINGS]"


def render_mistral5_chat(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
    model_settings_builder: dict[str, Any] | None = None,
    **kwargs: Any,
) -> str:
    """Render an OpenAI-shaped conversation to the Mistral Tekken v15 text layout."""
    if add_generation_prompt and continue_final_message:
        raise ValueError("Cannot set both `add_generation_prompt` and `continue_final_message` to True.")
    merged = _normalize_messages(messages)
    if add_generation_prompt and merged and merged[-1]["role"] == "assistant":
        raise ValueError(
            "Cannot set `add_generation_prompt` to True when the last message is from the assistant. "
            "Consider using `continue_final_message` instead."
        )
    if continue_final_message and (not merged or merged[-1]["role"] != "assistant"):
        raise ValueError(
            "Cannot set `continue_final_message` to True when the last message is not an assistant."
        )

    tools_block = ""
    normalized_tools = _normalize_tools(tools)
    if normalized_tools:
        tools_block = "[AVAILABLE_TOOLS]" + _json_dumps(normalized_tools) + "[/AVAILABLE_TOOLS]"
    settings_block = _render_model_settings(
        model_settings_builder,
        kwargs.get("reasoning_effort"),
        kwargs.get("response_format"),
    )
    tools_and_settings = tools_block + settings_block

    out: list[str | _Image] = ["<s>"]
    tools_emitted = False
    last_idx = len(merged) - 1
    for idx, message in enumerate(merged):
        role = message["role"]
        if role == "system":
            out += ["[SYSTEM_PROMPT]", *message["content"], "[/SYSTEM_PROMPT]"]
        elif role == "user":
            if not tools_emitted:
                out.append(tools_and_settings)
                tools_emitted = True
            out += ["[INST]", *message["content"], "[/INST]"]
        elif role == "assistant":
            prefix = message["prefix"] or (continue_final_message and idx == last_idx)
            parts = list(message["parts"])
            if prefix:
                # A prefix string's trailing spaces are stripped (v7+ rule); chunk
                # content keeps its spaces (the normalizer already flattened strings).
                while parts and parts[-1][0] == "text" and parts[-1][1].endswith(" "):
                    parts[-1] = ("text", parts[-1][1].rstrip(" "), True)
                    if not parts[-1][1]:
                        parts.pop()
            for kind, text, closed in parts:
                if kind == "thinking":
                    out.append("[THINK]" + text + ("[/THINK]" if closed else ""))
                else:
                    out.append(text)
            for call in message["tool_calls"]:
                out.append("[TOOL_CALLS]")
                out.append(call["name"])
                out.append("[ARGS]")
                out.append(_json_dumps(call["arguments"]))
            if not prefix:
                out.append("</s>")
        elif role == "tool":
            out += ["[TOOL_RESULTS]", *message["content"], "[/TOOL_RESULTS]"]
    text = []
    for image, run in itertools.groupby(out, key=lambda part: part is _IMAGE):
        text.append("[IMG]" * len(list(run)) if image else _IMAGE_LITERAL.sub(rf"\1{LITERAL_MARK}]", "".join(run)))
    return "".join(text)
