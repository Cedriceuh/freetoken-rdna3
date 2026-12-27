"""A checkpoint whose root tokenizer is a custom class (remote code) and whose conventional tokenizer sits in
tokenizer-compat/ (Qwen4-35B-A3B) loads that copy; a tokenizer.json at the root wins."""

import dataclasses
import json
import os

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from freetoken.models.register import _MODEL_REGISTRY
from freetoken.utils.hf import load_tokenizer, tokenizer_file


def _write_tokenizer(path, vocab: dict, template: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>", "chat_template": template})
    )


def test_the_compat_tokenizer_is_used_when_the_root_has_none(tmp_path):
    root = tmp_path / "ckpt"
    root.mkdir()
    # what the release keeps at the root: a tokenizer class only its own code can build
    (root / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen4Tokenizer"}))
    _write_tokenizer(root / "tokenizer-compat", {"<unk>": 0, "hello": 1, "world": 2}, "compat-template")

    assert tokenizer_file(str(root), "tokenizer.json") == os.path.join(str(root), "tokenizer-compat", "tokenizer.json")
    tok = load_tokenizer(str(root))
    assert tok.encode("hello world", add_special_tokens=False) == [1, 2]
    assert tok.chat_template == "compat-template"


def test_a_root_tokenizer_wins_over_the_compat_copy(tmp_path):
    root = tmp_path / "ckpt"
    _write_tokenizer(root, {"<unk>": 0, "world": 1, "hello": 2}, "root-template")
    _write_tokenizer(root / "tokenizer-compat", {"<unk>": 0, "hello": 1, "world": 2}, "compat-template")

    assert tokenizer_file(str(root), "tokenizer.json") == os.path.join(str(root), "tokenizer.json")
    tok = load_tokenizer(str(root))
    assert tok.encode("hello world", add_special_tokens=False) == [2, 1]
    assert tok.chat_template == "root-template"


def test_a_qwen4_repack_with_only_a_root_tokenizer_loads_it(tmp_path):
    root = tmp_path / "ckpt"
    _write_tokenizer(root, {"<unk>": 0, "world": 1, "hello": 2}, "root-template")
    (root / "config.json").write_text(json.dumps({"model_type": "qwen3", "architectures": ["Qwen4MoeForConditionalGeneration"]}))

    assert load_tokenizer(str(root)).encode("hello world", add_special_tokens=False) == [2, 1]


def test_qwen4_moe_is_served_by_the_qwen4_exp_model():
    spec, ref = _MODEL_REGISTRY["Qwen4MoeForConditionalGeneration"], _MODEL_REGISTRY["Qwen4ExpForConditionalGeneration"]
    # the release adds where its conventional tokenizer lives; everything else is the same family
    assert spec == dataclasses.replace(ref, tokenizer_subfolder="tokenizer-compat")
