"""Minimal Tekken v15 tokenizer loader tests (synthetic file, no mistral_common/tiktoken)."""

from __future__ import annotations

import base64
import json

import regex
import torch

from freetoken.tokenizer.tekken import (
    KEEP_SPECIAL_TOKENS,
    TekkenTokenizer,
    is_tekken_file,
    load_tekken_tokenizer,
)
from freetoken.utils.hf import load_tokenizer

PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

SPECIALS = [
    ("<unk>", True),
    ("<s>", True),
    ("</s>", True),
    ("[INST]", True),
    ("[/INST]", True),
    ("[TOOL_CALLS]", True),
    ("[ARGS]", True),
    ("[SYSTEM_PROMPT]", True),
    ("[/SYSTEM_PROMPT]", True),
    ("[THINK]", False),
    ("[/THINK]", False),
    ("<pad>", True),
] + [(f"<SPECIAL_{i}>", True) for i in range(12, 20)]

EXTRA_BYTES = [
    b"he",
    b"hel",
    b"hell",
    b"hello",
    b"wo",
    b"wor",
    b"worl",
    b"world",
    b" world",
    b"aa",
    b"aaa",
    b"aaaa",
    b"  ",
    b"   ",
]


def _write_tekken(path, *, extra_bytes=EXTRA_BYTES, specials=SPECIALS, num_special=20, version="v15"):
    vocab = []
    for i in range(256):
        vocab.append(
            {"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode(), "token_str": None}
        )
    for j, token in enumerate(extra_bytes):
        rank = 256 + j
        vocab.append(
            {
                "rank": rank,
                "token_bytes": base64.b64encode(token).decode(),
                "token_str": token.decode("utf-8", errors="replace"),
            }
        )
    data = {
        "config": {
            "pattern": PATTERN,
            "num_vocab_tokens": len(vocab) + num_special,
            "default_vocab_size": len(vocab) + num_special,
            "default_num_special_tokens": num_special,
            "version": version,
        },
        "vocab": vocab,
        "special_tokens": [
            {"rank": i, "token_str": text, "is_control": control}
            for i, (text, control) in enumerate(specials)
        ],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def _ranks_from_data(data, n_special, num_special):
    inner = data["config"]["default_vocab_size"] - num_special
    return {
        base64.b64decode(entry["token_bytes"]): entry["rank"]
        for entry in data["vocab"][:inner]
    }


def _ref_bpe_piece(piece: bytes, ranks: dict[bytes, int]) -> list[int]:
    parts = [(i, i + 1) for i in range(len(piece))]
    while len(parts) > 1:
        best = None
        best_rank = None
        for j in range(len(parts) - 1):
            rank = ranks.get(piece[parts[j][0] : parts[j + 1][1]])
            if rank is not None and (best_rank is None or rank < best_rank):
                best, best_rank = j, rank
        if best is None:
            break
        parts[best] = (parts[best][0], parts[best + 1][1])
        del parts[best + 1]
    return [ranks[piece[start:end]] for start, end in parts]


def _ref_encode(text: str, data, num_special: int, n_special: int) -> list[int]:
    ranks = _ranks_from_data(data, n_special, num_special)
    out: list[int] = []
    for match in regex.finditer(data["config"]["pattern"], text):
        out.extend(r + num_special for r in _ref_bpe_piece(match.group(0).encode("utf-8"), ranks))
    return out


def _fixture(tmp_path):
    root = tmp_path / "ckpt"
    root.mkdir()
    data = _write_tekken(root / "tekken.json")
    tok = load_tekken_tokenizer(root / "tekken.json")
    return root, data, tok


def test_loads_via_load_tokenizer_and_exposes_sizes_and_special_ids(tmp_path):
    root, data, tok = _fixture(tmp_path)
    assert isinstance(tok, TekkenTokenizer)
    assert is_tekken_file(root / "tekken.json")
    assert tok.vocab_size == len(tok) == data["config"]["default_vocab_size"] == 256 + len(EXTRA_BYTES) + 20
    assert tok.bos_token_id == 1 and tok.eos_token_id == 2
    assert tok.pad_token_id == 11 and tok.unk_token_id == 0
    assert tok.get_special_token_id("[INST]") == 3
    assert tok.get_special_token_id("[TOOL_CALLS]") == 5
    assert tok.get_special_token_id("[ARGS]") == 6
    assert tok.get_special_token_id("[THINK]") == 9
    assert tok.get_special_token_id("[/THINK]") == 10
    assert tok.all_special_ids == list(range(20))
    assert tok.all_special_tokens[1] == "<s>"
    added = tok.get_added_vocab()
    assert added["<s>"] == 1 and added["[THINK]"] == 9 and added["<SPECIAL_19>"] == 19
    assert tok.tekken_version == "v15" and tok.tekken_pattern == PATTERN
    assert tok.model_settings_builder is None and tok.image_config is None

    loaded = load_tokenizer(str(root))
    assert isinstance(loaded, TekkenTokenizer)
    assert loaded.encode("hello", add_special_tokens=False) == tok.encode("hello", add_special_tokens=False)


def test_ordinary_bpe_matches_reference_merge_priority_and_regs(tmp_path):
    _, data, tok = _fixture(tmp_path)
    samples = [
        "",
        "hello world",
        "hellohello",
        "aaa",
        "aaaa",
        "aaaaa",
        "a" * 9,
        "  hello   world!",
        "café 🦊 日本語",
        "12 123 12345 1234567",
        "line\n\nnext\r\n/x/",
        "abc" * 20 + " " * 40,
    ]
    for text in samples:
        ref = _ref_encode(text, data, 20, 12)
        assert tok.encode_ordinary(text) == ref, text
        if not any(marker in text for marker in tok.all_special_tokens):
            assert tok.encode(text, add_special_tokens=False) == ref, text
        assert tok.decode(tok.encode_ordinary(text)) == text, text
    # Pattern keeps the leading space with the word: "hello" + " world".
    assert tok.encode_ordinary("hello world") == [20 + 259, 20 + 264]


def test_special_markers_in_template_and_literal_text(tmp_path):
    _, data, tok = _fixture(tmp_path)
    template = "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][INST]hello[/INST]"
    got = tok.encode(template, add_special_tokens=False)
    structural = [1, 7] + tok.encode_ordinary("S") + [8, 3] + tok.encode_ordinary("hello") + [4]
    assert got == structural
    assert got[:4] == [1, 7, 20 + ord("S"), 8]
    assert tok.decode(got, skip_special_tokens=False) == template
    assert tok.decode(got, skip_special_tokens=True) == "Shello"

    # Ordinary text encoding keeps literal markers as bytes (tiktoken behavior).
    raw = "<s>[INST]hello[/INST]</s><pad>"
    ordinary = tok.encode_ordinary(raw)
    assert len(ordinary) > 10 and all(i >= 20 for i in ordinary)
    assert _ref_encode(raw, data, 20, 12) == ordinary
    assert tok.decode(ordinary) == raw


def test_keep_specials_decode_and_convert_ids_to_tokens(tmp_path):
    _, _, tok = _fixture(tmp_path)
    keep_ids = [tok.get_special_token_id(t) for t in KEEP_SPECIAL_TOKENS if t in tok._special_id_by_token]
    assert keep_ids == [5, 6, 9, 10]
    normal = tok.encode("hello", add_special_tokens=False)
    ids = [3, normal[0], *keep_ids, 1, 2]
    decoded_skip = tok.decode(ids, skip_special_tokens=True)
    assert decoded_skip == "hello[TOOL_CALLS][ARGS][THINK][/THINK]"
    tokens_skip = tok.convert_ids_to_tokens(ids, skip_special_tokens=True)
    assert tokens_skip == ["hello", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]"]
    assert tok.convert_ids_to_tokens(ids[:2], skip_special_tokens=False)[0] == "[INST]"
    assert tok.decode(ids, skip_special_tokens=False) == (
        "[INST]hello[TOOL_CALLS][ARGS][THINK][/THINK]<s></s>"
    )


def test_encode_bos_option_and_tensor_output(tmp_path):
    _, _, tok = _fixture(tmp_path)
    plain = tok.encode("hello", add_special_tokens=False)
    assert tok.encode("hello", add_special_tokens=True) == [1, *plain]
    tensor = tok.encode("hello", return_tensors="pt", add_special_tokens=True)
    assert isinstance(tensor, torch.Tensor) and tensor.tolist() == [[1, *plain]]
    assert tok.batch_decode([tok.encode("hello", add_special_tokens=False), plain]) == ["hello", "hello"]


def test_surrogates_are_replaced_not_rejected(tmp_path):
    _, _, tok = _fixture(tmp_path)
    ids = tok.encode("lone \ud800 and pair \ud83d\ude00", add_special_tokens=False)
    assert ids and all(isinstance(i, int) for i in ids)
    text = tok.decode(ids)
    assert text.startswith("lone ") and "and pair " in text and "\ud800" not in text


def test_v15_fills_missing_special_tokens_with_fillers(tmp_path):
    root = tmp_path / "ckpt"
    root.mkdir()
    data = _write_tekken(
        root / "tekken.json",
        extra_bytes=EXTRA_BYTES,
        specials=SPECIALS[:12],
        num_special=20,
        version="v15",
    )
    assert len(SPECIALS[:12]) == 12 and data["config"]["default_num_special_tokens"] == 20
    tok = load_tekken_tokenizer(root / "tekken.json")
    assert tok.get_special_token_id("<SPECIAL_12>") == 12
    assert tok.get_special_token_id("<SPECIAL_19>") == 19
    assert tok.all_special_ids == list(range(20))


def test_splits_are_kept_between_loads(tmp_path, monkeypatch):
    from freetoken.tokenizer import tekken

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    _write_tekken(tmp_path / "tekken.json")
    first = load_tekken_tokenizer(tmp_path / "tekken.json").encode("hello world")
    kept, = (tmp_path / "cache" / "freetoken" / "tekken").iterdir()
    derive = tekken._canonical_split
    monkeypatch.setattr(tekken, "_canonical_split", lambda *a: pytest.fail("derived again"))
    assert load_tekken_tokenizer(tmp_path / "tekken.json").encode("hello world") == first
    # a damaged file is derived again, a cache that cannot be written is done without
    monkeypatch.setattr(tekken, "_canonical_split", derive)
    kept.write_bytes(b"\x00\x00")
    assert load_tekken_tokenizer(tmp_path / "tekken.json").encode("hello world") == first
    monkeypatch.setenv("XDG_CACHE_HOME", "/proc/none")
    assert load_tekken_tokenizer(tmp_path / "tekken.json").encode("hello world") == first
