"""Minimal Tekken v15 tokenizer loader (no tiktoken / mistral-common dependency).

A Tekken file is a byte-level BPE vocabulary whose rank order *is* the merge
priority, a tiktoken pre-tokenization regex and a fixed table of special token
ids (0..num_special_tokens-1; regular ids are rank + num_special_tokens).  The
tokenizers Rust BPE model needs an explicit merge list, so each vocabulary
token's canonical tiktoken split (the last merge produced by simulating the
byte-pair merge on that token's bytes) is derived once at load time and added
in rank order, which reproduces tiktoken's lowest-rank-first rule.

Special tokens are registered as added tokens so a rendered chat template
(markers such as ``<s>``, ``[INST]``, ``[THINK]``, ``[TOOL_CALLS]``) maps to
their real ids.  ``encode_ordinary`` bypasses added-token matching and returns
the pure tiktoken encoding of the text (literal markers stay ordinary bytes),
which is what the reference ``Tekkenizer.encode`` does on raw text.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from array import array
from pathlib import Path
from typing import Any

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from .mistral_chat import LITERAL_MARK

# vLLM's Mistral tokenizer keeps these visible when decoding with
# skip_special_tokens=True; the other special ids are control tokens.
KEEP_SPECIAL_TOKENS = ("[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]")

_SPECIAL_FILLER = "<SPECIAL_{id}>"


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte -> unicode mapping used by the byte-level BPE alphabet."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _canonical_split(token: bytes, ranks: dict[bytes, int]) -> tuple[bytes, bytes]:
    """The two parts tiktoken merges last when encoding ``token``'s bytes alone."""
    parts = [(i, i + 1) for i in range(len(token))]
    last: tuple[bytes, bytes] | None = None
    while len(parts) > 1:
        best = -1
        best_rank: int | None = None
        for j in range(len(parts) - 1):
            rank = ranks.get(token[parts[j][0] : parts[j + 1][1]])
            if rank is not None and (best_rank is None or rank < best_rank):
                best, best_rank = j, rank
        if best < 0:
            raise ValueError(f"tekken vocab token {token!r} has no pair of lower-rank parts")
        last = (token[parts[best][0] : parts[best][1]], token[parts[best + 1][0] : parts[best + 1][1]])
        parts[best] = (parts[best][0], parts[best + 1][1])
        del parts[best + 1]
    if last is None:
        raise ValueError("cannot derive a merge for a single-byte token")
    return last


def _split_positions(token_bytes: list[bytes], ranks: dict[bytes, int]) -> list[int]:
    """Where ``_canonical_split`` cuts each token from rank 256 on. Five seconds for a vocabulary of 261,000 tokens, in
    every process that loads the tokenizer: kept in the cache directory, under the digest of the vocabulary."""
    digest = hashlib.sha256()
    for token in token_bytes:
        digest.update(len(token).to_bytes(4, "little") + token)
    folder = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "freetoken" / "tekken"
    path = folder / f"{digest.hexdigest()[:32]}.splits"
    wanted = len(token_bytes) - 256
    try:
        kept = array("H", path.read_bytes())
        if len(kept) == wanted and all(0 < at < len(token) for at, token in zip(kept, token_bytes[256:])):
            return list(kept)
    except (OSError, ValueError):
        pass
    splits = [len(_canonical_split(token, ranks)[0]) for token in token_bytes[256:]]
    try:
        folder.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}")
        part.write_bytes(array("H", splits).tobytes())
        os.replace(part, path)
    except (OSError, OverflowError):  # a read-only home, a token past 65,535 bytes: derived again next time
        pass
    return splits


def _sanitize_surrogates(text: str) -> str:
    """Replace unpaired surrogates with U+FFFD; the Rust tokenizer rejects them."""
    if not any(0xD800 <= ord(ch) <= 0xDFFF for ch in text):
        return text
    return text.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="replace")


class TekkenTokenizer(PreTrainedTokenizerFast):
    """Byte-level BPE tokenizer built from a Tekken JSON file."""

    def __init__(
        self,
        *,
        backend: Tokenizer,
        special_tokens: list[dict[str, Any]],
        pattern: str,
        version: str,
        image: dict[str, Any] | None,
        model_settings_builder: dict[str, Any] | None,
        name_or_path: str,
    ) -> None:
        self._special_token_rows = special_tokens
        self._special_ids_all = [row["rank"] for row in special_tokens]
        self._special_token_by_id = {row["rank"]: row["token_str"] for row in special_tokens}
        self._special_id_by_token = {row["token_str"]: row["rank"] for row in special_tokens}
        keep = set(KEEP_SPECIAL_TOKENS)
        self._skip_special_ids = frozenset(i for i in self._special_ids_all if self._special_token_by_id[i] not in keep)
        added = {
            row["rank"]: AddedToken(
                row["token_str"],
                single_word=False,
                normalized=False,
                special=row["token_str"] not in keep,
                lstrip=False,
                rstrip=False,
            )
            for row in special_tokens
        }
        super().__init__(
            tokenizer_object=backend,
            added_tokens_decoder=added,
            bos_token="<s>",
            eos_token="</s>",
            pad_token="<pad>",
            unk_token="<unk>",
            clean_up_tokenization_spaces=False,
            name_or_path=name_or_path,
        )
        self.tekken_pattern = pattern
        self.tekken_version = version
        self.image_config = image
        self.model_settings_builder = model_settings_builder
        # Non-empty sentinel so TokenizeManager uses the template path (and maps
        # developer -> system); apply_chat_template below is the real renderer.
        self.chat_template = "mistral-tekken-v15"

    def apply_chat_template(
        self,
        conversation: Any = None,
        tools: Any = None,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
        **kwargs: Any,
    ) -> Any:
        from freetoken.tokenizer.mistral_chat import render_mistral5_chat

        if conversation is None:
            conversation = kwargs.pop("messages", None)
        if conversation is None:
            raise ValueError("apply_chat_template requires a conversation")
        text = render_mistral5_chat(
            conversation,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=continue_final_message,
            model_settings_builder=self.model_settings_builder,
            **kwargs,
        )
        if not tokenize:
            return text
        return self.encode(text, add_special_tokens=False)

    @property
    def all_special_ids(self) -> list[int]:
        ids = getattr(self, "_special_ids_all", None)
        if ids is None:
            return super().all_special_ids
        return list(ids)

    @property
    def all_special_tokens(self) -> list[str]:
        by_id = getattr(self, "_special_token_by_id", None)
        if by_id is None:
            return super().all_special_tokens
        ids = self._special_ids_all
        return [by_id[i] for i in ids]

    def get_special_token_id(self, token: str) -> int:
        try:
            return self._special_id_by_token[token]
        except KeyError:
            raise ValueError(f"unknown tekken special token {token!r}") from None

    def encode(self, text: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(text, str):
            text = _sanitize_surrogates(text)
            if LITERAL_MARK in text:  # an image marker spelled by the conversation's text (mistral_chat.py)
                return [i for part in text.split(LITERAL_MARK) for i in super(TekkenTokenizer, self).encode(part, *args, **kwargs)]
        return super().encode(text, *args, **kwargs)

    def convert_ids_to_tokens(self, ids: Any, skip_special_tokens: bool = False) -> Any:
        if isinstance(ids, int):
            return self.backend_tokenizer.id_to_token(ids)
        out = []
        for token_id in ids:
            index = int(token_id)
            if skip_special_tokens and index in self._skip_special_ids:
                continue
            out.append(self.backend_tokenizer.id_to_token(index))
        return out

    def encode_ordinary(self, text: str) -> list[int]:
        """Tiktoken-equivalent BPE encoding of raw text (regular ids only, markers kept as bytes)."""
        text = _sanitize_surrogates(text)
        backend = self.backend_tokenizer
        out: list[int] = []
        for piece, _ in backend.pre_tokenizer.pre_tokenize_str(text):
            out.extend(tok.id for tok in backend.model.tokenize(piece))
        return out


def is_tekken_file(path: str | Path) -> bool:
    path = Path(path)
    return path.is_file() and "tekken" in path.name and path.suffix == ".json"


def load_tekken_tokenizer(path: str | Path) -> TekkenTokenizer:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"tekken tokenizer file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    cfg = data["config"]
    version = str(cfg.get("version", ""))
    if not version.startswith("v"):
        raise ValueError(f"{path}: missing/invalid tekken version {version!r}")
    n_special = int(cfg["default_num_special_tokens"])
    vocab_size = int(cfg["default_vocab_size"])
    if n_special <= 0 or vocab_size <= n_special:
        raise ValueError(f"{path}: invalid tekken sizes vocab_size={vocab_size} num_special={n_special}")
    inner = vocab_size - n_special

    raw_vocab = data["vocab"]
    if len(raw_vocab) < inner:
        raise ValueError(f"{path}: tekken vocab has {len(raw_vocab)} tokens, expected at least {inner}")
    token_bytes: list[bytes] = []
    ranks: dict[bytes, int] = {}
    for entry in raw_vocab[:inner]:
        rank = int(entry["rank"])
        if rank != len(token_bytes):
            raise ValueError(f"{path}: tekken vocab ranks are not contiguous at rank {rank}")
        token = base64.b64decode(entry["token_bytes"])
        if rank < 256 and token != bytes([rank]):
            raise ValueError(f"{path}: byte token invariant broken at rank {rank}")
        if token in ranks:
            raise ValueError(f"{path}: duplicate tekken token bytes at rank {rank}")
        ranks[token] = rank
        token_bytes.append(token)

    special_rows: list[dict[str, Any] | None] = [None] * n_special
    for row in data.get("special_tokens") or []:
        rank = int(row["rank"])
        if not 0 <= rank < n_special:
            raise ValueError(f"{path}: special token rank {rank} out of range")
        if special_rows[rank] is not None:
            raise ValueError(f"{path}: duplicate special token rank {rank}")
        special_rows[rank] = {
            "rank": rank,
            "token_str": str(row["token_str"]),
            "is_control": bool(row.get("is_control", True)),
        }
    if any(row is None for row in special_rows):
        if version != "v15" or data.get("special_tokens") is None:
            missing = next(i for i, row in enumerate(special_rows) if row is None)
            raise ValueError(f"{path}: missing special token {missing} in tekken file")
        special_rows = [
            row if row is not None else {"rank": i, "token_str": _SPECIAL_FILLER.format(id=i), "is_control": True}
            for i, row in enumerate(special_rows)
        ]
    specials = [row for row in special_rows if row is not None]
    special_strings = [row["token_str"] for row in specials]
    if len(set(special_strings)) != len(specials):
        raise ValueError(f"{path}: duplicate special token strings")

    alphabet = bytes_to_unicode()
    spell = lambda bs: "".join(alphabet[b] for b in bs)
    vocab: dict[str, int] = {}
    for row in specials:
        if row["token_str"].encode("utf-8") in ranks:
            raise ValueError(f"{path}: special token {row['token_str']!r} collides with a regular token")
        vocab[row["token_str"]] = row["rank"]
    for rank, token in enumerate(token_bytes):
        spelled = spell(token)
        if spelled in vocab:
            raise ValueError(f"{path}: regular token rank {rank} collides with a special token string")
        vocab[spelled] = n_special + rank
    merges = [
        (spell(token[:at]), spell(token[at:]))
        for token, at in zip(token_bytes[256:], _split_positions(token_bytes, ranks))
    ]
    backend = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token=None))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(cfg["pattern"]), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    backend.post_processor = processors.TemplateProcessing(
        single="<s> $A",
        special_tokens=[("<s>", 1)],
    )
    return TekkenTokenizer(
        backend=backend,
        special_tokens=specials,
        pattern=str(cfg["pattern"]),
        version=version,
        image=data.get("image"),
        model_settings_builder=data.get("model_settings_builder"),
        name_or_path=str(path.parent),
    )


__all__ = ["KEEP_SPECIAL_TOKENS", "TekkenTokenizer", "is_tekken_file", "load_tekken_tokenizer"]
