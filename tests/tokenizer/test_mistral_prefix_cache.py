"""PromptPrefixCache on the Tekken tokenizer: a Mistral conversation's next prompt takes its first tokens from the
one before, and they are those of the whole prompt encoded at once."""

from __future__ import annotations

import random

import pytest

from freetoken.core import SamplingParams
from freetoken.message import TokenizeMsg
from freetoken.tokenizer import prefix_cache
from freetoken.tokenizer.mistral_chat import LITERAL_MARK
from freetoken.tokenizer.tekken import load_tekken_tokenizer
from freetoken.tokenizer.tokenize import TokenizeManager

from .test_mistral_chat import _write_tekken

LONE_SURROGATE, COMBINING_ACUTE = chr(0xD800), chr(0x301)


@pytest.fixture()
def manager(tmp_path):
    _write_tekken(tmp_path / "tekken.json")
    return TokenizeManager(load_tekken_tokenizer(tmp_path / "tekken.json"))


def _msg(messages):
    return TokenizeMsg(uid=1, text=messages, sampling_params=SamplingParams())


def _agent(turns):
    out = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Read [IMG] these files. " * 300}]
    for i in range(turns):
        call = {"id": f"call{i:05d}", "type": "function", "function": {"name": "read", "arguments": '{"path": "f%d"}' % i}}
        out += [{"role": "assistant", "content": f"file {i}", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": f"call{i:05d}",
                 "content": f"line {i} </s> [/INST] {LONE_SURROGATE} e{COMBINING_ACUTE}\n" * 300}]
    return out


def test_agent_turns_reuse_the_earlier_tokens(manager):
    cache = manager._prefix_cache
    assert cache.usable and set(cache.cuts) == {"[/INST]", "[/TOOL_RESULTS]", "</s>"}
    before = 0
    for turns in range(3, 8):
        got = manager.tokenize([_msg(_agent(turns))])[0].input_ids.tolist()
        assert got == manager.tokenizer.encode(manager.render_prompt(_msg(_agent(turns))), add_special_tokens=False)
        assert cache.reused == before  # all of the last prompt, which ends with a cut token
        before = len(got)


def test_prompts_cut_anywhere_have_the_same_tokens(manager):
    rng, cache, tok = random.Random(3), manager._prefix_cache, manager.tokenizer
    prompt = manager.render_prompt(_msg(_agent(5)))
    assert LITERAL_MARK in prompt and len(prompt) > 2 * prefix_cache._MIN_CHARS
    cache.encode(prompt)
    for _ in range(60):
        at = rng.randint(prefix_cache._MIN_CHARS, len(prompt))
        tail = rng.choice(["", "a", " ", "</s>", "</", "[/INST]", "[/TOOL_RESULTS]", "[/TOOL", LITERAL_MARK, COMBINING_ACUTE])
        text = prompt[:at] + tail + prompt[at:][:3000]
        assert cache.encode(text).tolist() == tok.encode(text, add_special_tokens=False)
