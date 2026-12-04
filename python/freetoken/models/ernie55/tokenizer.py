"""The ERNIE 5.5 Flash tokenizer, built from the GGUF's own metadata (E0.4).

A GGUF carries the vocabulary, the merges and each token's type, but **no pre-tokenizer** -- only its name
(``tokenizer.ggml.pre`` = ``ernie5``). The release's pre-tokenizer, decoder and post-processor are therefore carried here
as constants (1.4 KB of JSON, Apache-2.0, from ``baidu/ERNIE-5.5-Flash-Preview``'s ``tokenizer.json``), and the
vocabulary is read from the checkpoint, so a served profile needs **nothing beside the GGUF** -- no side file, no
download. The bundle this reproduces was validated against the release (identical vocabulary, merges and added tokens,
six round-trips, `work/ernie55/TOKENIZER.md`) and is what every reference token in ``work/ernie55/references`` was
produced with; ``test_tokenizer.py`` pins the assembly, and the served gate pins the ids.

Two of the model's scalars are **not** the release's, and that is deliberate: the validated bundle sets
``unk_token: None`` and ``byte_fallback: False`` (the builder's choice, and the tokenizer every measured number used), so
this keeps them. Nothing else differs.

Ids: ``<|ERNIE_PAD|>`` 0, ``<|ERNIE_BEGIN|>`` 1, ``<|ERNIE_MASK|>`` 2 (the BOS the template writes), ``<|ernie:im_end|>``
8. ``sampling.BOS_ID`` is 2 and the stop set ``{2, 8}`` -- see ``models/ernie55/sampling.py``.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tokenizers import Tokenizer

CHAT_TEMPLATE = Path(__file__).with_name("chat_template.jinja")

# from baidu/ERNIE-5.5-Flash-Preview's tokenizer.json (a GGUF cannot carry these three)
VERSION = "1.0"
PRE_TOKENIZER = {
    "type": "Sequence",
    "pretokenizers": [
        {"type": "Digits", "individual_digits": False},
        {"type": "Split",
         "pattern": {"Regex": "\\p{Nd}{1,510}(?=(?>\\p{Nd}{510})*(?:\\P{Nd}|$))|\\G\\p{Nd}{510}"},
         "behavior": "Isolated", "invert": False},
        {"type": "Split", "pattern": {"Regex": "\\A\\p{Nd}{1,2}(?=\\p{Nd}{3}+\\z)"}, "behavior": "Isolated",
         "invert": False},
        {"type": "Split", "pattern": {"Regex": "\\A\\p{Nd}{3}|\\G\\p{Nd}{3}"}, "behavior": "Isolated", "invert": False},
        {"type": "Split", "pattern": {"Regex": "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"}, "behavior": "Isolated",
         "invert": False},
        {"type": "Split",
         "pattern": {"Regex": "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}"
                              "\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},
         "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    ],
}
POST_PROCESSOR = {
    "type": "TemplateProcessing",
    "single": [{"SpecialToken": {"id": "<|ERNIE_MASK|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
    "pair": [{"SpecialToken": {"id": "<|ERNIE_MASK|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
             {"SpecialToken": {"id": "<|ERNIE_MASK|>", "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}}],
    "special_tokens": {"<|ERNIE_MASK|>": {"id": "<|ERNIE_MASK|>", "ids": [2], "tokens": ["<|ERNIE_MASK|>"]}},
}
DECODER = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}

# llama.cpp's token type values (a GGUF's ``tokenizer.ggml.token_type``)
TYPE_NORMAL, TYPE_UNKNOWN, TYPE_CONTROL, TYPE_USER_DEFINED = 1, 2, 3, 4


def tokenizer_json(metadata: dict) -> dict:
    """The ``tokenizer.json`` of a checkpoint's GGUF metadata (vocabulary from the file, the rest from the constants)."""
    tokens = metadata["tokenizer.ggml.tokens"]
    types = metadata["tokenizer.ggml.token_type"]
    merges = metadata["tokenizer.ggml.merges"]
    vocab = {token: index for index, token in enumerate(tokens)}
    if len(vocab) != len(tokens):
        raise ValueError("the GGUF vocabulary has duplicate token strings")
    added = [
        {"id": index, "content": token, "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": kind == TYPE_CONTROL}
        for index, (token, kind) in enumerate(zip(tokens, types))
        if kind in (TYPE_CONTROL, TYPE_USER_DEFINED)
    ]
    return {
        "version": VERSION,
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": PRE_TOKENIZER,
        "post_processor": POST_PROCESSOR,
        "decoder": DECODER,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,          # the validated bundle's, not the release's (see the module docstring)
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [m.split(" ") if isinstance(m, str) else list(m) for m in merges],
        },
    }


def build_tokenizer(metadata: dict) -> Tokenizer:
    """A ``tokenizers.Tokenizer`` from a checkpoint's GGUF metadata."""
    from tokenizers import Tokenizer

    return Tokenizer.from_str(json.dumps(tokenizer_json(metadata), ensure_ascii=False))


@lru_cache(maxsize=4)
def load_tokenizer(model_path: str) -> Tokenizer:
    """The tokenizer of a checkpoint: a shard file, or a directory holding its first shard."""
    from freetoken.models.gguf.reader import load_gguf_metadata

    return build_tokenizer(load_gguf_metadata(str(first_shard(model_path))))


def first_shard(model_path: str | Path) -> Path:
    """The file a checkpoint path names: itself, or a directory's first shard (``-00001-of-NNNNN``)."""
    path = Path(model_path)
    if not path.is_dir():
        return path
    shards = sorted(path.glob("*.gguf"))
    if not shards:
        raise FileNotFoundError(f"no .gguf file in {path}")
    firsts = [shard for shard in shards if "-00001-of-" in shard.name]
    return firsts[0] if firsts else shards[0]


_TEMPLATE = None


def _chat_template():
    """The template compiled as the reference runtime compiles chat templates: ``tojson`` is plain ``json.dumps``
    (keys in the caller's order, no HTML escapes, non-ASCII kept). jinja's own filter sorts the keys, writes a ``<``
    as a unicode escape and returns markup -- and markup added to a string escapes the string, so a tool call's
    integer argument came out as ``&lt;parameter name=...``: text the model never saw."""
    global _TEMPLATE
    if _TEMPLATE is None:
        import json

        from jinja2.sandbox import ImmutableSandboxedEnvironment

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda value, ensure_ascii=False, indent=None: json.dumps(
            value, ensure_ascii=ensure_ascii, indent=indent)
        _TEMPLATE = env.from_string(CHAT_TEMPLATE.read_text())
    return _TEMPLATE


def render_chat(messages, *, enable_thinking: bool = False, tools=None, reasoning_effort: str | None = None) -> str:
    """The release's chat template (BOS explicit), as a prompt a server can tokenize with ``add_special_tokens=False``."""
    return _chat_template().render(
        messages=messages, add_generation_prompt=True, enable_thinking=enable_thinking, tools=tools,
        reasoning_effort=reasoning_effort,
    )


__all__ = ["CHAT_TEMPLATE", "build_tokenizer", "first_shard", "load_tokenizer", "render_chat", "tokenizer_json"]
