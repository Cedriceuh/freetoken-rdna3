"""Mistral Tekken v15 chat renderer tests (synthetic tokenizer, no mistral_common)."""

from __future__ import annotations

import base64
import json

import pytest

from freetoken.tokenizer.tekken import load_tekken_tokenizer

PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

NAMES = {
    0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]",
    5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]", 7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]",
    9: "[TOOL_CALLS]", 10: "[IMG]", 11: "<pad>", 12: "[IMG_BREAK]", 13: "[IMG_END]",
    14: "[PREFIX]", 15: "[MIDDLE]", 16: "[SUFFIX]", 17: "[SYSTEM_PROMPT]", 18: "[/SYSTEM_PROMPT]",
    19: "[TOOL_CONTENT]", 24: "[AUDIO]", 25: "[BEGIN_AUDIO]", 32: "[ARGS]", 33: "[CALL_ID]",
    34: "[THINK]", 35: "[/THINK]", 36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]",
}
EXTRA_BYTES = [b"he", b"hel", b"hell", b"hello", b"wo", b"wor", b"worl", b"world", b" world", b"  "]

SETTINGS_BUILDER = {
    "reasoning_effort": {
        "type": "enum", "accepts_none": True, "default": "high", "values": ["low", "high", "max"],
    },
    "json_schema": {"type": "json_schema", "accepts_none": False, "default": None},
}


def _write_tekken(path, *, builder=SETTINGS_BUILDER):
    vocab = [
        {"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode(), "token_str": None}
        for i in range(256)
    ]
    for j, token in enumerate(EXTRA_BYTES):
        vocab.append(
            {
                "rank": 256 + j,
                "token_bytes": base64.b64encode(token).decode(),
                "token_str": token.decode(),
            }
        )
    n_special = 40
    specials = []
    for i in range(n_special):
        name = NAMES.get(i, f"<SPECIAL_{i}>")
        specials.append({"rank": i, "token_str": name, "is_control": name not in ("[THINK]", "[/THINK]")})
    data = {
        "config": {
            "pattern": PATTERN,
            "num_vocab_tokens": len(vocab) + n_special,
            "default_vocab_size": len(vocab) + n_special,
            "default_num_special_tokens": n_special,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": specials,
        "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2},
    }
    if builder is not None:
        data["model_settings_builder"] = builder
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture()
def tok(tmp_path):
    root = tmp_path / "ckpt"
    root.mkdir()
    _write_tekken(root / "tekken.json")
    return load_tekken_tokenizer(root / "tekken.json")


def _render(tok, messages, **kwargs):
    return tok.apply_chat_template(messages, tokenize=False, **kwargs)


def test_simple_user_system_and_multiturn_layout(tok):
    assert tok.chat_template
    assert _render(tok, [{"role": "user", "content": "a"}]) == (
        '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST]'
    )
    assert _render(tok, [{"role": "system", "content": "s"}, {"role": "user", "content": "a"}]) == (
        '<s>[SYSTEM_PROMPT]s[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}'
        "[/MODEL_SETTINGS][INST]a[/INST]"
    )
    assert _render(
        tok,
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ],
    ) == (
        '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
        "[INST]a[/INST]b</s>[INST]c[/INST]"
    )
    # developer is read as system
    assert "[SYSTEM_PROMPT]dev[/SYSTEM_PROMPT]" in _render(
        tok, [{"role": "developer", "content": "dev"}, {"role": "user", "content": "a"}]
    )
    # v15 generation prompt ends at the last user [/INST] with no trailing marker
    rendered = _render(tok, [{"role": "user", "content": "a"}], add_generation_prompt=True)
    assert rendered.endswith("[INST]a[/INST]")


def test_tools_and_settings_ordering_and_defaults(tok):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "tool1",
                "description": "1",
                "parameters": {"type": "object"},
                "strict": True,
                "extra": "drop",
            },
        },
        {"type": "function", "function": {"name": "tool2", "description": None, "parameters": None}},
    ]
    out = _render(
        tok,
        [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "a"}],
        tools=tools,
    )
    expected_tools = (
        '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "tool1", "description": "1", '
        '"parameters": {"type": "object"}}}, {"type": "function", "function": {"name": "tool2", '
        '"description": "", "parameters": {}}}][/AVAILABLE_TOOLS]'
    )
    expected = (
        "<s>[SYSTEM_PROMPT]SYSTEM[/SYSTEM_PROMPT]"
        + expected_tools
        + '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST]'
    )
    assert out == expected
    assert out.index("[SYSTEM_PROMPT]") < out.index("[AVAILABLE_TOOLS]") < out.index("[MODEL_SETTINGS]")
    assert out.index("[MODEL_SETTINGS]") < out.index("[INST]")
    # tools/settings attach to the FIRST user message only
    multi = _render(
        tok,
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}],
        tools=[{"type": "function", "function": {"name": "f"}}],
    )
    assert multi.count("[AVAILABLE_TOOLS]") == 1 and multi.count("[INST]a[/INST]") == 1
    assert multi.index("[/AVAILABLE_TOOLS]") < multi.index("[INST]a[/INST]")


@pytest.mark.parametrize("effort", ["low", "high", "max"])
def test_reasoning_effort_values_and_json_schema_settings(tok, effort):
    out = _render(tok, [{"role": "user", "content": "hi"}], reasoning_effort=effort)
    assert f'[MODEL_SETTINGS]{{"reasoning_effort": "{effort}"}}[/MODEL_SETTINGS]' in out
    schema = {"type": "object", "properties": {"zeta": {"type": "string"}, "alpha": {"type": "number"}},
              "description": "réponse"}
    out = _render(
        tok,
        [{"role": "user", "content": "hi"}],
        reasoning_effort=effort,
        response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": schema}},
    )
    expected_schema = json.dumps(schema, ensure_ascii=False)
    assert f'[MODEL_SETTINGS]{{"json_schema": {expected_schema}, "reasoning_effort": "{effort}"}}[/MODEL_SETTINGS]' in out
    assert "\\u00e9" not in out


def test_settings_json_object_text_and_validation(tok):
    out = _render(tok, [{"role": "user", "content": "hi"}], response_format={"type": "json_object"})
    assert (
        '[MODEL_SETTINGS]{"json_schema": {"anyOf": [{"type": "object"}, {"type": "array"}]}, '
        '"reasoning_effort": "high"}[/MODEL_SETTINGS]' in out
    )
    out = _render(tok, [{"role": "user", "content": "hi"}], response_format={"type": "text"})
    assert '"json_schema"' not in out
    with pytest.raises(ValueError, match='reasoning_effort must be one of "low", "high", "max"'):
        _render(tok, [{"role": "user", "content": "hi"}], reasoning_effort="medium")
    with pytest.raises(ValueError, match="reasoning_effort must be"):
        _render(tok, [{"role": "user", "content": "hi"}], reasoning_effort="bogus")
    with pytest.raises(ValueError, match="reasoning_effort must be"):
        _render(tok, [{"role": "user", "content": "hi"}], reasoning_effort=1)
    with pytest.raises(ValueError, match="Response format type must be one of"):
        _render(tok, [{"role": "user", "content": "hi"}], response_format={"type": "xml"})
    with pytest.raises(ValueError, match="must define the schema"):
        _render(
            tok,
            [{"role": "user", "content": "hi"}],
            response_format={"type": "json_schema", "json_schema": {"name": "x"}},
        )
    with pytest.raises(ValueError, match="json_schema is not a valid JSON schema"):
        _render(
            tok,
            [{"role": "user", "content": "hi"}],
            response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": 123}}},
        )


def test_assistant_thinking_content_tool_calls_and_tool_results(tok):
    out = _render(
        tok,
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "reasoning_content": "why", "content": "ans"},
        ],
        add_generation_prompt=False,
    )
    assert out.endswith("[INST]a[/INST][THINK]why[/THINK]ans</s>")
    out = _render(
        tok,
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b1b2", "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "t1", "arguments": {}}},
                {"id": "2", "type": "function", "function": {"name": "t2", "arguments": "{}"}},
            ]},
        ],
        add_generation_prompt=False,
    )
    assert out.endswith("[INST]a[/INST]b1b2[TOOL_CALLS]t1[ARGS]{}[TOOL_CALLS]t2[ARGS]{}</s>")
    out = _render(
        tok,
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "reasoning_content": "r", "tool_calls": [
                {"id": "x", "type": "function", "function": {"name": "f", "arguments": '{"x": "é"}'}},
            ]},
            {"role": "tool", "tool_call_id": "x", "content": "R"},
        ],
    )
    assert out.endswith('[INST]a[/INST][THINK]r[/THINK][TOOL_CALLS]f[ARGS]{"x": "é"}</s>'
                        "[TOOL_RESULTS]R[/TOOL_RESULTS]")
    # string arguments keep JSON string form
    out = _render(
        tok,
        [{"role": "user", "content": "a"}, {"role": "assistant", "tool_calls": [
            {"type": "function", "function": {"name": "f", "arguments": '"blabla"'}},
        ]}],
        add_generation_prompt=False,
    )
    assert out.endswith('[TOOL_CALLS]f[ARGS]"blabla"</s>')


def test_tool_results_follow_assistant_call_order_and_aggregation(tok):
    out = _render(
        tok,
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "t1", "arguments": {}}},
                {"id": "b", "type": "function", "function": {"name": "t2", "arguments": {}}},
            ]},
            {"role": "tool", "tool_call_id": "b", "content": "r2"},
            {"role": "tool", "tool_call_id": "a", "content": "r1"},
            {"role": "user", "content": "next"},
        ],
    )
    assert "[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS][INST]next[/INST]" in out
    assert "r2" in out and out.index("[TOOL_RESULTS]r1[/TOOL_RESULTS]") < out.index("[TOOL_RESULTS]r2[/TOOL_RESULTS]")
    # consecutive users join with a blank line; consecutive systems stay separate blocks
    out = _render(
        tok,
        [
            {"role": "system", "content": "s1"},
            {"role": "system", "content": "s2"},
            {"role": "user", "content": "u1"},
            {"role": "user", "content": "u2"},
        ],
        reasoning_effort="low",
    )
    assert out == (
        "<s>[SYSTEM_PROMPT]s1[/SYSTEM_PROMPT][SYSTEM_PROMPT]s2[/SYSTEM_PROMPT]"
        '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
        "[INST]u1\n\nu2[/INST]"
    )
    # a conversation starting with an assistant (multi-message) gets an empty leading user turn
    out = _render(
        tok,
        [{"role": "assistant", "content": "hi"}, {"role": "user", "content": "q"}],
        add_generation_prompt=False,
    )
    assert out.startswith("<s>[MODEL_SETTINGS]") and "[INST][/INST]hi</s>[INST]q[/INST]" in out
    with pytest.raises(ValueError, match="Conversation must start with a user message or system message"):
        _render(tok, [{"role": "assistant", "content": "hi"}], add_generation_prompt=False)


def test_prefix_continue_final_message_and_errors(tok):
    out = _render(
        tok,
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b  "}],
        add_generation_prompt=False,
        continue_final_message=True,
    )
    assert out.endswith("[INST]a[/INST]b")
    assert "</s>" not in out
    with pytest.raises(ValueError, match="Cannot set `add_generation_prompt` to True"):
        _render(tok, [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    with pytest.raises(ValueError, match="Cannot set `continue_final_message` to True"):
        _render(tok, [{"role": "user", "content": "a"}], add_generation_prompt=False, continue_final_message=True)
    with pytest.raises(ValueError, match="at least one message"):
        _render(tok, [])
    with pytest.raises(ValueError, match="Invalid assistant message"):
        _render(tok, [{"role": "user", "content": "a"}, {"role": "assistant", "content": ""}],
                add_generation_prompt=False)
    with pytest.raises(ValueError, match="Unsupported message role"):
        _render(tok, [{"role": "user", "content": "a"}, {"role": "bogus", "content": "b"}])
    with pytest.raises(ValueError, match="ThinkChunk in system message"):
        _render(tok, [{"role": "system", "content": [{"type": "thinking", "thinking": "x"}]},
                      {"role": "user", "content": "a"}])
    for role, kind in (("user", "input_audio"), ("system", "image_url")):
        with pytest.raises(ValueError, match="image/audio content is not supported"):
            _render(tok, [{"role": role, "content": [{"type": kind}]}, {"role": "user", "content": "a"}])


def _parts(*parts):
    return [{"type": "image"} if p is None else {"type": "text", "text": p} for p in parts]


@pytest.mark.parametrize("contents,body", [
    ([_parts("what is it?", None)], "[IMG]what is it?"),  # a text and its image: the image first
    ([_parts(None, "what is it?")], "[IMG]what is it?"),
    ([_parts("a", "b", None, "c", None)], "ab[IMG]c[IMG]"),
    ([_parts("compare", None, None)], "compare[IMG][IMG]"),
    (["first", _parts("second", None), _parts("third", "!")], "first\n\nsecond[IMG]third!"),
    (["first", _parts(None)], "[IMG]first"),
    (["first", "", "second"], "first\n\nsecond"),
])
def test_images_of_user_messages(tok, contents, body):
    out = _render(tok, [{"role": "user", "content": c} for c in contents])
    assert out.endswith(f"[INST]{body}[/INST]"), out


def test_images_of_tool_results_follow_the_calls(tok):
    from freetoken.tokenizer.renderers import select_renderer_class

    calls = [{"id": i, "type": "function", "function": {"name": "shot", "arguments": "{}"}} for i in ("one", "two")]
    late = {"type": "image", "tag": "late"}
    messages = [
        {"role": "user", "content": [{"type": "image", "tag": "user"}]},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "two", "content": [{"type": "text", "text": "second"}, late]},
        {"role": "tool", "tool_call_id": "one", "content": [{"type": "image", "tag": "early"}, {"type": "text", "text": "first"}]},
    ]
    out = _render(tok, messages)
    assert out.endswith("[TOOL_RESULTS][IMG]first[/TOOL_RESULTS][TOOL_RESULTS][IMG]second[/TOOL_RESULTS]")
    # the server collects the pictures from the messages prepare_request returns: in the order of the prompt
    prepared, _ = select_renderer_class("mistral5").prepare_request(messages, None)
    assert [p["tag"] for m in prepared for p in m.get("content") or [] if "tag" in p] == ["user", "early", "late"]
    assert _render(tok, prepared) == out


@pytest.mark.parametrize("text", ["[IMG]", "the [IMG] token, [IMG_BREAK] and [IMG_END]...", "x[IMG][IMG]\n", "[IMG"])
def test_image_markers_written_in_a_text_stay_text(tok, text):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    ids = tok.apply_chat_template(messages, tokenize=True)
    images = [tok.get_special_token_id(n) for n in ("[IMG]", "[IMG_BREAK]", "[IMG_END]")]
    assert [i for i in ids if i in images] == images[:1]
    start = ids.index(images[0]) + 1
    end = ids.index(tok.get_special_token_id("[/INST]"))
    assert tok.decode(ids[start:end], skip_special_tokens=False) == text


def test_apply_chat_template_tokenize_returns_ids_with_special_tokens(tok):
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "hello"},
    ]
    tools = [{"type": "function", "function": {"name": "f"}}]
    text = tok.apply_chat_template(messages, tools=tools, tokenize=False)
    ids = tok.apply_chat_template(messages, tools=tools, tokenize=True)
    assert ids == tok.encode(text, add_special_tokens=False)
    assert ids[0] == tok.get_special_token_id("<s>")
    assert tok.get_special_token_id("[AVAILABLE_TOOLS]") in ids
    assert tok.get_special_token_id("[MODEL_SETTINGS]") in ids
    assert tok.decode(ids, skip_special_tokens=False) == text


def test_think_gear_probes_from_template(tok):
    from freetoken.tokenizer.effort import probe_effort_profile, probe_thinking_profile, effective_efforts

    def render(kwargs, tools):
        return tok.apply_chat_template(
            [{"role": "user", "content": "ping"}], tokenize=False,
            tools=tools, **kwargs,
        )

    efforts = probe_effort_profile(render)
    assert effective_efforts(efforts) == frozenset({"low", "high", "max"})
    assert efforts.default == "high"
    thinking = probe_thinking_profile(render, efforts)
    assert thinking.toggleable is False
