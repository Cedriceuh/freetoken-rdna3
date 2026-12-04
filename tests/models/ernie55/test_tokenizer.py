"""ERNIE 5.5 Flash (``ernie5_5``): the tokenizer built from the GGUF's own metadata (E0.4).

A GGUF carries the vocabulary, the merges and each token's type, but no pre-tokenizer -- only its name. The release's
pre-tokenizer, decoder and post-processor are therefore constants in ``models/ernie55/tokenizer.py``, and these tests pin
the assembly on a synthetic metadata (no checkpoint, no GPU): the vocabulary and merges come from the file, the added
tokens are the control/user-defined ones with the file's flags, and the chat template writes the BOS the served path
expects (``sampling.BOS_ID``). The real checkpoint's ids are pinned by the served gate (W7a) and were checked against the
release's ``tokenizer.json`` when this module replaced the side file.
"""

from __future__ import annotations

import json
from pathlib import Path

from freetoken.models.ernie55.sampling import BOS_ID
from freetoken.models.ernie55.tokenizer import (
    CHAT_TEMPLATE,
    TYPE_CONTROL,
    TYPE_NORMAL,
    TYPE_USER_DEFINED,
    build_tokenizer,
    first_shard,
    render_chat,
    tokenizer_json,
)

# a vocabulary a ByteLevel BPE can actually use: the 256 byte-level glyphs, plus two added tokens and one merge
BYTES = [chr(b) for b in range(256)]
TOKENS = BYTES + ["<|ERNIE_MASK|>", "<|ernie:im_end|>", "ab"]
TYPES = [TYPE_NORMAL] * 256 + [TYPE_CONTROL, TYPE_USER_DEFINED, TYPE_NORMAL]


def metadata() -> dict:
    return {
        "tokenizer.ggml.tokens": TOKENS,
        "tokenizer.ggml.token_type": TYPES,
        "tokenizer.ggml.merges": ["a b"],
        "tokenizer.ggml.bos_token_id": BOS_ID,
        "tokenizer.ggml.eos_token_id": 8,
    }


def test_the_vocabulary_and_merges_come_from_the_file():
    built = tokenizer_json(metadata())
    assert built["model"]["vocab"] == {token: index for index, token in enumerate(TOKENS)}
    assert built["model"]["merges"] == [["a", "b"]], "a GGUF merge is one string; the BPE wants the pair"
    assert built["model"]["type"] == "BPE" and built["model"]["unk_token"] is None
    assert built["pre_tokenizer"]["pretokenizers"][-1]["type"] == "ByteLevel", "the release's pre-tokenizer, not the GGUF's name"


def test_added_tokens_are_the_control_and_user_defined_ones():
    added = tokenizer_json(metadata())["added_tokens"]
    assert [(row["content"], row["id"], row["special"]) for row in added] == [
        ("<|ERNIE_MASK|>", 256, True), ("<|ernie:im_end|>", 257, False)], \
        "control is special, user-defined is not (llama.cpp's token types), and a normal token is not added at all"


def test_a_duplicate_token_string_is_refused():
    bad = metadata()
    bad["tokenizer.ggml.tokens"] = TOKENS[:-1] + ["<|ERNIE_MASK|>"]
    try:
        tokenizer_json(bad)
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("a vocabulary with a repeated token must be refused, not silently collapse its ids")


def test_the_built_tokenizer_round_trips_text():
    tokenizer = build_tokenizer(metadata())
    ids = tokenizer.encode("abab", add_special_tokens=False).ids
    assert tokenizer.decode(ids) == "abab", "the merge 'a b' must produce one token for 'ab'"
    assert len(ids) == 2, ids  # 'ab' twice, not four bytes


def test_the_chat_template_writes_the_served_bos():
    prompt = render_chat([{"role": "system", "content": "Be terse."}, {"role": "user", "content": "hi"}])
    assert prompt.startswith("<|ERNIE_MASK|>"), "the bos-explicit template: the server tokenizes without adding one"
    assert "<|ernie:im_start|>assistant" in prompt and prompt.endswith("<ernie:think></ernie:think>"), prompt[-60:]
    assert CHAT_TEMPLATE.is_file(), "the template ships with the package, not with a work directory"


def test_first_shard_resolves_a_directory_and_passes_a_file_through(tmp_path: Path):
    first = tmp_path / "model-00001-of-00002.gguf"
    first.write_bytes(b"")
    (tmp_path / "model-00002-of-00002.gguf").write_bytes(b"")
    assert first_shard(tmp_path) == first
    assert first_shard(first) == first
    empty = tmp_path / "empty"
    empty.mkdir()
    try:
        first_shard(empty)
    except FileNotFoundError as exc:
        assert "no .gguf" in str(exc)
    else:
        raise AssertionError("a directory with no GGUF must be refused")


def test_the_constants_are_the_release_shapes():
    """The three carried fragments: one ByteLevel decoder, a TemplateProcessing that adds the mask, and 7 pre-tokenizers."""
    built = tokenizer_json(metadata())
    assert built["decoder"]["type"] == "ByteLevel" and built["decoder"]["use_regex"] is False
    assert built["post_processor"]["type"] == "TemplateProcessing"
    assert built["post_processor"]["special_tokens"]["<|ERNIE_MASK|>"]["ids"] == [BOS_ID]
    kinds = [step["type"] for step in built["pre_tokenizer"]["pretokenizers"]]
    assert kinds == ["Digits", "Split", "Split", "Split", "Split", "Split", "ByteLevel"], kinds
    assert json.dumps(built["pre_tokenizer"]).count("\\p{Nd}") >= 3, "the digit grouping rules are the release's"
