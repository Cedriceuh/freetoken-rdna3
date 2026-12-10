"""A GGUF whose pre-tokenizer is "qwen4" is split as the release's tokenizer.json splits (models/gguf/tokenizer.py):
transformers knows no such name and would fall back to GPT-2's split, which gives other tokens for the same text."""

from __future__ import annotations

import os

import pytest


def _loaded(monkeypatch, pre: str):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers.integrations import gguf as hf_gguf

    from freetoken.models.gguf import tokenizer as gguf_tokenizer

    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {c: i for i, c in enumerate(sorted(alphabet))}
    for piece in ("ĊĊ", "'s", "it", "it's"):
        vocab[piece] = len(vocab)
    fast = Tokenizer(models.BPE(vocab=vocab, merges=[("Ċ", "Ċ"), ("'", "s"), ("i", "t"), ("it", "'s")]))
    fast.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)  # what transformers builds
    fast.decoder = decoders.ByteLevel()
    meta = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": pre, "tokenizer.ggml.tokens": list(vocab)}
    monkeypatch.setattr(hf_gguf, "get_gguf_tokenizer", lambda path: ("qwen4exp", {}, {}))
    monkeypatch.setattr(hf_gguf, "convert_gguf_tokenizer", lambda arch, tok: (fast, {}))
    monkeypatch.setattr(gguf_tokenizer, "load_gguf_metadata", lambda path: meta)
    return gguf_tokenizer.load_gguf_tokenizer("unit.gguf").backend_tokenizer


def test_qwen4_gguf_takes_the_releases_split_and_whole_vocabulary_words(monkeypatch):
    fast = _loaded(monkeypatch, "qwen4")
    assert fast.model.ignore_merges
    assert fast.encode("a\n\nb", add_special_tokens=False).tokens == ["a", "ĊĊ", "b"]  # GPT-2's split: Ċ, Ċ
    assert fast.encode("a\n\n\nb", add_special_tokens=False).tokens == ["a", "ĊĊ", "Ċ", "b"]
    assert fast.encode("12", add_special_tokens=False).tokens == ["1", "2"]  # a digit a piece
    assert fast.encode("it's", add_special_tokens=False).tokens == ["it", "'s"]  # the contraction is its own piece


def test_another_pre_tokenizer_keeps_what_transformers_built(monkeypatch):
    fast = _loaded(monkeypatch, "default")
    assert not fast.model.ignore_merges
    assert fast.encode("a\n\nb", add_special_tokens=False).tokens == ["a", "Ċ", "Ċ", "b"]


@pytest.mark.needs_weights
def test_qwen4_gguf_encodes_like_the_releases_tokenizer():
    from tokenizers import Tokenizer

    from freetoken.models.gguf.tokenizer import load_gguf_tokenizer

    gguf_path, hf_json = os.environ.get("FREETOKEN_QWEN4_GGUF"), os.environ.get("FREETOKEN_QWEN4_TOKENIZER_JSON")
    if not gguf_path or not hf_json:
        pytest.skip("set FREETOKEN_QWEN4_GGUF and FREETOKEN_QWEN4_TOKENIZER_JSON")
    gg, hf = load_gguf_tokenizer(gguf_path).backend_tokenizer, Tokenizer.from_file(hf_json)
    texts = ["a\n\nb", "def f(x):\n\treturn {'value': x + 1}\n\n\n# EOF   ", "It's 2026-12-10, l'hôtel été  x", "漢字かな 中文 café 👩‍💻"]
    root = os.path.join(os.path.dirname(__file__), "..", "..")
    for name in ("README.md", "python/freetoken/kvcache/radix_cache.py", "rdna3/serve.sh"):
        with open(os.path.join(root, name), encoding="utf-8") as f:
            texts.append(f.read())
    for text in texts:
        assert gg.encode(text, add_special_tokens=False).ids == hf.encode(text, add_special_tokens=False).ids, text[:60]
