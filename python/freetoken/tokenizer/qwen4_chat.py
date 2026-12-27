"""Qwen4's chat protocol, with message text kept apart from the protocol's control tokens.

A Qwen4 release ships its own encoder (encoding_qwen4.py at the checkpoint's root): it renders a conversation as
segments, scaffolding where the control tokens (<|im_start|>, <think>, <tool_call>...) are recognized and data (message
text, reasoning, tool schemas and call bodies) where they never are, each segment encoded on its own. The Jinja
template of tokenizer-compat/ renders the same text as one string, and encoding that string turns a </think> or an
<|im_end|> written in a message, a file an agent read or a tool result into the control token: the model then reads a
conversation cut where the text had one.

segments() builds the release's segments from the messages the server renders; SegmentEncoder encodes them, reusing the
tokens of the leading segments a recent prompt shares. OutputGuard does the reverse on the answer: a control string the
model spelled with ordinary tokens (an argument that greps for </think>) gets MARK before its ">", so the reasoning and
tool-call parsers, which read text, take the control tokens only; the server strips the mark from what it sends
(unmark()).

FREETOKEN_QWEN4_SEGMENTS=0: the renderer's own copy of the release's encoder (renderers/qwen4.py), without the reuse of a
prompt's leading tokens, and unguarded output. --tokenizer-mode hf: the template's flat string.
"""

from __future__ import annotations

import copy
import json
import os
import re
import threading
from collections import OrderedDict
from typing import Any, List, Tuple

import torch
from jinja2 import TemplateError

ENABLED = os.environ.get("FREETOKEN_QWEN4_SEGMENTS", "1") != "0"
_ENTRIES = int(os.environ.get("FREETOKEN_TOKENIZE_PREFIX_CACHE", "32"))
_MIN_CHARS = 16384  # shorter prompts are encoded whole and not kept
# a noncharacter: no text holds it, and JSON leaves it as it is
MARK = chr(0xFDD0)

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
THINK_O, THINK_C = "<think>", "</think>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
_GUARDED = (THINK_O, THINK_C, TOOL_CALL_O, TOOL_CALL_C)
_EFFORTS = ("xhigh", "high", "low", "off")
_IMAGE, _VIDEO = "<|vision_start|><|image_pad|><|vision_end|>", "<|vision_start|><|video_pad|><|vision_end|>"
_AUDIO = "<|audio_start|><|audio_pad|><|audio_end|>"
_MEDIA = {"image": _IMAGE, "image_url": _IMAGE, "video": _VIDEO, "video_url": _VIDEO, "audio": _AUDIO, "audio_url": _AUDIO}
_TOOLS_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
_TOOLS_TAIL = "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
_TOOLS_EXAMPLE = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"

Segment = Tuple[str, bool]  # (text, is_data)


def is_qwen4_protocol(tokenizer) -> bool:
    """A fast tokenizer whose chat template is the Qwen4 compatibility one."""
    return (ENABLED and bool(getattr(tokenizer, "is_fast", False))
            and "Qwen4 Jinja chat template" in str(getattr(tokenizer, "chat_template", None) or ""))


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _effort(enable_thinking: Any, reasoning_effort: Any) -> str:
    if enable_thinking is not None and not isinstance(enable_thinking, bool):
        raise TemplateError(f"Unexpected enable_thinking {enable_thinking}. Expected true, false or none.")
    if reasoning_effort is not None and reasoning_effort not in _EFFORTS:
        raise TemplateError(f"Unexpected reasoning effort {reasoning_effort}. Supported efforts are xhigh, high, low and off.")
    if enable_thinking is False:
        if reasoning_effort not in (None, "off"):
            raise TemplateError(f"Conflicting thinking settings: enable_thinking=false with reasoning_effort={reasoning_effort}.")
        return "off"
    if enable_thinking and reasoning_effort == "off":
        raise TemplateError("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.")
    return reasoning_effort or "high"


def _content(out: List[Segment], content: Any) -> None:
    if content is None:
        return
    if isinstance(content, str):
        out.append((content, True))
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                out.append((part, True))
            elif part.get("type") == "text":
                out.append((part.get("text") or "", True))
            elif part.get("type") in _MEDIA:
                out.append((_MEDIA[part["type"]], False))
            else:
                raise TemplateError(f"Unexpected content part type {part.get('type')}. Supported types are text, image, "
                                    "image_url, video, video_url, audio and audio_url.")
    else:
        out.append((_text(content), True))


def _reasoning(message: dict) -> str:
    value = message.get("reasoning_content", message.get("reasoning"))
    if value is None or isinstance(value, str):
        return value or ""
    if isinstance(value, list):
        return "".join(p if isinstance(p, str)
                       else (p.get("text") or "") if isinstance(p, dict) and p.get("type") in (None, "text")
                       else _text(p) for p in value)
    return _text(value)


def _call(out: List[Segment], call: dict) -> None:
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    name, arguments = fn.get("name", ""), fn.get("arguments")
    if isinstance(arguments, str):
        arguments = json.loads(arguments) if arguments.strip() else None
    if arguments is not None and not isinstance(arguments, dict):
        raise TemplateError("Unexpected argument types. Expected dict.")
    # the whole body is one data segment: its tokens are those of the text encoded in one go
    body = ["<function=", name, ">\n"]
    for key, value in (arguments or {}).items():
        body += ["<parameter=", _text(key), ">\n", _text(value), "\n</parameter>\n"]
    body.append("</function>\n")
    out += [(TOOL_CALL_O + "\n", False), ("".join(body), True), (TOOL_CALL_C, False)]


def _tools(out: List[Segment], tools: list) -> None:
    out.append((_TOOLS_HEAD, False))
    for tool in tools:
        if not isinstance(tool, dict):
            raise TemplateError(f"Unexpected tool spec {tool}. Expected a function schema dict.")
        if not (tool.get("type") == "function" and "function" in tool):
            tool = {"type": "function", "function": tool["function"] if "function" in tool else tool}
        out += [(json.dumps(tool, ensure_ascii=False), True), ("\n", False)]
    out += [(_TOOLS_TAIL, False), (TOOL_CALL_O + "\n", False), (_TOOLS_EXAMPLE, True), (TOOL_CALL_C, False)]


def _text_only(content: Any) -> bool:
    if content is None or isinstance(content, str):
        return True
    return isinstance(content, list) and all(isinstance(p, str) or (isinstance(p, dict) and p.get("type") == "text")
                                             for p in content)


def _ordered(messages: list) -> list:
    """A run of tool results in the order of the calls it answers, when each is text and names its call (the
    template's rule: the image processor has already collected media in input order)."""
    out, ids, run = [], [], []

    def flush() -> None:
        if all(pos is not None for pos, _ in run):
            run.sort(key=lambda item: item[0])
        out.extend(m for _, m in run)
        run.clear()

    for m in messages:
        if m.get("role") == "tool":
            cid = m.get("tool_call_id")
            known = cid is not None and str(cid) in ids and _text_only(m.get("content"))
            run.append((ids.index(str(cid)) if known else None, m))
            continue
        flush()
        if m.get("role") == "assistant":
            ids = [str(c["id"]) for c in m.get("tool_calls") or [] if isinstance(c, dict) and c.get("id") is not None]
        out.append(m)
    flush()
    return out


def _trim(block: List[Segment]) -> List[Segment]:
    """The content's outer whitespace goes, up to the first media part (a kept answer re-encodes to the same tokens)."""
    for left in (True, False):
        for i in (range(len(block)) if left else range(len(block) - 1, -1, -1)):
            text, data = block[i]
            if not text:
                continue
            if not data:
                break
            block[i] = (text.lstrip() if left else text.rstrip(), True)
            if block[i][0]:
                break
    return block


def segments(messages: list, tools: list | None = None, *, enable_thinking: Any = None, reasoning_effort: Any = None,
             preserve_thinking: Any = True, add_generation_prompt: bool = True, thought_so_far: str | None = None,
             **_ignored: Any) -> List[Segment]:
    """The conversation as the release's encoder segments it; the joined texts are what the template renders.
    ``thought_so_far`` closes the answer's thought with that text (a thinking budget's cut: the server resumes the
    answer after it), written as a kept thought of the history is, so the next request finds it cached."""
    effort = _effort(enable_thinking, reasoning_effort)
    if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
        raise TemplateError(f"Unexpected preserve_thinking {preserve_thinking}. Expected true, false or none.")
    preserve = True if preserve_thinking is None else preserve_thinking
    messages = _ordered(messages)
    last_user = -1 if preserve else max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    out: List[Segment] = [(IM_START + "system\n", False), (f"Reasoning effort is set to {effort}.", True)]
    if tools:
        out.append(("\n\n", False))
        _tools(out, tools)
    out.append((IM_END + "\n", False))
    for i, m in enumerate(messages):
        role = "system" if m.get("role") == "developer" else m.get("role")
        if role in ("system", "user"):
            out.append((f"{IM_START}{role}\n", False))
            _content(out, m.get("content"))
            out.append((IM_END + "\n", False))
        elif role == "assistant":
            block: List[Segment] = []
            _content(block, m.get("content"))
            out += [(IM_START + "assistant\n", False), (THINK_O, False),
                    ("" if i < last_user else _reasoning(m).strip(), True), (THINK_C, False)]
            out += _trim(block)
            for call in m.get("tool_calls") or []:
                _call(out, call)
            out += [(IM_END, False), ("\n", False)]
        elif role == "tool":
            out.append((IM_START + "tool\n", False))
            _content(out, m.get("content"))
            out.append(("\n" + IM_END + "\n", False))
        else:
            raise TemplateError(f"Unexpected message role {m.get('role')}. Supported roles are system, developer, user, "
                                "assistant and tool.")
    if add_generation_prompt:
        out += [(IM_START + "assistant\n", False), (THINK_O, False)]
        if effort == "off":
            out.append((THINK_C, False))
        elif thought_so_far is not None:
            out += [(thought_so_far.strip(), True), (THINK_C, False)]
    return [s for s in out if s[0]]


class _Entry:
    __slots__ = ("segments", "ends", "ids")

    def __init__(self, segs: List[Segment], ends: List[int], ids: torch.Tensor) -> None:
        self.segments, self.ends, self.ids = segs, ends, ids


class SegmentEncoder:
    """Encodes segments one by one: scaffolding with the control tokens, data with none. A segment's tokens depend on
    that segment only, so a prompt takes the tokens of the leading segments it shares with one of the last prompts."""

    def __init__(self, tokenizer, entries: int = _ENTRIES) -> None:
        self.tokenizer = tokenizer
        # its own copy: the flag a call sets on the shared Rust tokenizer would race with the other encodes
        self._data = copy.deepcopy(tokenizer)
        self.entries = entries
        self._cache: OrderedDict[int, _Entry] = OrderedDict()
        self._next = 0
        self._lock = threading.Lock()
        self.reused = 0  # tokens the last encode took from a cached prompt

    def encode_one(self, text: str, data: bool) -> List[int]:
        if data:
            return self._data.encode(text, add_special_tokens=False, split_special_tokens=True)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def encode(self, segs: List[Segment]) -> torch.Tensor:
        with self._lock:
            return self._encode(segs)

    def _encode(self, segs: List[Segment]) -> torch.Tensor:
        best, best_key, shared = None, None, 0
        for key, e in self._cache.items():
            n, limit = 0, min(len(segs), len(e.segments))
            while n < limit and segs[n] == e.segments[n]:
                n += 1
            if n > shared:
                best, best_key, shared = e, key, n
        ids: List[int] = []
        ends: List[int] = []
        self.reused = 0
        if best is not None:
            self.reused = best.ends[shared - 1]
            ends = best.ends[:shared]
        for text, data in segs[shared:]:
            ids += self.encode_one(text, data)
            ends.append(self.reused + len(ids))
        tail = torch.tensor(ids, dtype=torch.int32)
        out = torch.cat([best.ids[: self.reused], tail]) if self.reused else tail
        if self.entries > 0 and sum(len(t) for t, _ in segs) >= _MIN_CHARS:
            if best is not None and shared == len(best.segments):
                del self._cache[best_key]  # the new prompt holds the old one whole
            self._cache[self._next] = _Entry(segs, ends, out)
            self._next += 1
            while len(self._cache) > self.entries:
                self._cache.popitem(last=False)
        return out


class OutputGuard:
    """Decodes an answer's tokens with MARK in the control strings its ordinary tokens spell."""

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.controls = {}
        for text in _GUARDED:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1:
                self.controls[ids[0]] = text
        self._spelled = re.compile("|".join(re.escape(t[:-1]) + "(?=>)" for t in _GUARDED))

    @classmethod
    def build(cls, tokenizer) -> "OutputGuard | None":
        if not is_qwen4_protocol(tokenizer):
            return None
        guard = cls(tokenizer)
        return guard if len(guard.controls) == len(_GUARDED) else None

    def _plain(self, ids: List[int]) -> str:
        if not ids:
            return ""
        return self._spelled.sub(lambda m: m.group(0) + MARK, self.tokenizer.decode(ids))

    def decode(self, ids: List[int]) -> str:
        # the mark sits before the closing ">": a string cut before it is a prefix of the string with it
        out, start = [], 0
        for i, token in enumerate(ids):
            if token in self.controls:
                out += [self._plain(ids[start:i]), self.controls[token]]
                start = i + 1
        out.append(self._plain(ids[start:]))
        return "".join(out)

    def window(self, ids: List[int], start: int, end: int | None = None, context: int = 16) -> str:
        """The text of ids[start:end], read with the tokens before it: a control string may have begun there. start
        is a character boundary (the detokenizer only moves its offsets there)."""
        first = max(0, start - context)
        return self.decode(ids[first:end])[len(self.decode(ids[first:start])):]


def unmark(text):
    return text.replace(MARK, "") if isinstance(text, str) and MARK in text else text


__all__ = ["ENABLED", "MARK", "OutputGuard", "SegmentEncoder", "is_qwen4_protocol", "segments", "unmark"]
