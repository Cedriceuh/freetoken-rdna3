"""N2.9 real-checkpoint Tekken v15 tokenizer validation (no mistral_common/tiktoken).

Runs `load_tokenizer` on the real NemoChonk checkpoint, checks its ids/config/specials,
round trips unicode and literal markers, verifies the v15 chat-marker layout against
structural ids, and compares the Rust BPE tokenizer against a direct Python tiktoken
algorithm (regex pre-tokenization + rank-priority byte-pair merges) on a corpus.

    python /src/rdna3/tests/tokenizer_check.py
"""

from __future__ import annotations

import os
import random
import sys
import time

import regex

sys.path.insert(0, "/src")
MODEL = os.environ.get("MISTRAL5_MODEL", "/models/m")

PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

SPECIAL_IDS = {
    "<unk>": 0, "<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4,
    "[AVAILABLE_TOOLS]": 5, "[/AVAILABLE_TOOLS]": 6,
    "[TOOL_RESULTS]": 7, "[/TOOL_RESULTS]": 8, "[TOOL_CALLS]": 9, "[IMG]": 10,
    "<pad>": 11, "[IMG_BREAK]": 12, "[IMG_END]": 13, "[PREFIX]": 14, "[MIDDLE]": 15,
    "[SUFFIX]": 16, "[SYSTEM_PROMPT]": 17, "[/SYSTEM_PROMPT]": 18, "[TOOL_CONTENT]": 19,
    "[AUDIO]": 24, "[BEGIN_AUDIO]": 25, "[ARGS]": 32, "[CALL_ID]": 33,
    "[THINK]": 34, "[/THINK]": 35, "[MODEL_SETTINGS]": 36, "[/MODEL_SETTINGS]": 37,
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


def _ref_encode(text: str, ranks: dict[bytes, int], n_special: int) -> list[int]:
    out: list[int] = []
    for match in regex.finditer(PATTERN, text):
        out.extend(r + n_special for r in _ref_bpe_piece(match.group(0).encode("utf-8"), ranks))
    return out


def main() -> int:
    from freetoken.tokenizer.tekken import TekkenTokenizer
    from freetoken.utils import load_eos_token_ids, load_tokenizer

    t0 = time.perf_counter()
    tok = load_tokenizer(MODEL)
    load_s = time.perf_counter() - t0
    assert isinstance(tok, TekkenTokenizer), type(tok)
    assert tok.vocab_size == len(tok) == 262144
    assert (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id, tok.unk_token_id) == (1, 2, 11, 0)
    assert len(tok.get_added_vocab()) == 1000 and len(tok.all_special_ids) == 1000
    assert load_eos_token_ids(MODEL, tok) == frozenset({2})
    for name, want in SPECIAL_IDS.items():
        assert tok.get_special_token_id(name) == want, (name, tok.get_special_token_id(name), want)
    assert tok.model_settings_builder["reasoning_effort"] == {
        "type": "enum", "accepts_none": True, "default": "high", "values": ["low", "high", "max"],
    }
    assert tok.image_config == {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2}
    print(f"loaded {type(tok).__name__} in {load_s:.2f}s: 262144 vocab, 1000 specials, ids ok", flush=True)

    # Known ids pinned by the model checks: "The capital of France is".
    prompt = "The capital of France is"
    prompt_ids = [2599, 9056, 1398, 10188, 1460]
    assert tok.encode(prompt, add_special_tokens=False) == prompt_ids
    assert tok.decode(prompt_ids) == prompt
    assert tok.encode(prompt, add_special_tokens=True) == [1, *prompt_ids]
    print("known prompt ids round trip:", prompt_ids, flush=True)

    # v15 chat marker layout from the reference test: special markers map to their ids,
    # text pieces use ordinary BPE.
    template = (
        '<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT]'
        '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST]'
    )
    got = tok.encode(template, add_special_tokens=False)
    structural = (
        [1, 17] + tok.encode_ordinary("S1") + [18, 36]
        + tok.encode_ordinary('{"reasoning_effort": "high"}') + [37, 3]
        + tok.encode_ordinary("a") + [4]
    )
    assert got == structural
    assert tok.decode(got, skip_special_tokens=False) == template
    assert tok.decode(got, skip_special_tokens=True) == 'S1{"reasoning_effort": "high"}a'
    print("v15 template structural ids ok:", got[:8], "...", len(got), "tokens", flush=True)

    marker_ids = [tok.get_special_token_id(t) for t in ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]")]
    ids = [3, *tok.encode_ordinary("hi"), *marker_ids, 1, 2]
    assert tok.decode(ids, skip_special_tokens=True) == "hi[THINK][/THINK][TOOL_CALLS][ARGS]"
    assert tok.convert_ids_to_tokens(ids, skip_special_tokens=True) == [
        "hi", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]",
    ]
    print("kept markers decode ok:", marker_ids, flush=True)

    # N2.10 chat renderer on the real tokenizer: tools/settings/tool-call layout and
    # special-id mapping of the template markers.
    chat_tools = [{
        "type": "function",
        "function": {"name": "get_weather", "description": "Get weather",
                     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
    }]
    chat_messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "reasoning_content": "Need weather.", "tool_calls": [
            {"id": "abc123456", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
        ]},
        {"role": "tool", "tool_call_id": "abc123456", "content": '{"temp": 20}'},
        {"role": "user", "content": "Thanks"},
    ]
    chat_text = tok.apply_chat_template(chat_messages, tools=chat_tools, tokenize=False)
    expected_chat = (
        "<s>[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT]"
        '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Get weather", '
        '"parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]'
        '[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
        "[INST]Weather in Paris?[/INST][THINK]Need weather.[/THINK]"
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>'
        '[TOOL_RESULTS]{"temp": 20}[/TOOL_RESULTS][INST]Thanks[/INST]'
    )
    assert chat_text == expected_chat, chat_text
    chat_ids = tok.apply_chat_template(chat_messages, tools=chat_tools, tokenize=True)
    assert chat_ids == tok.encode(chat_text, add_special_tokens=False)
    assert chat_ids[0] == 1
    for special_id in (17, 5, 36, 3, 34, 35, 9, 32, 7):
        assert special_id in chat_ids, special_id
    assert tok.decode(chat_ids, skip_special_tokens=False) == chat_text
    assert tok.decode(chat_ids, skip_special_tokens=True) == (
        'You are helpful.[{"type": "function", "function": {"name": "get_weather", "description": "Get weather", '
        '"parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]'
        '{"reasoning_effort": "high"}Weather in Paris?[THINK]Need weather.[/THINK]'
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}{"temp": 20}Thanks'
    )
    effort_text = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False,
                                          reasoning_effort="low")
    assert effort_text == (
        '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]hi[/INST]'
    )
    print("N2.10 chat template on real tokenizer ok:", len(chat_ids), "tokens", flush=True)

    # Round trips and literal markers staying ordinary bytes.
    for text in (
        "", "hello world", "café 🦊 日本語", "  leading\tand\n\ntrailing  ",
        "«guillemets» — em-dash…", "中文测试，标点！", "'s", "0" * 100,
    ):
        enc = tok.encode(text, add_special_tokens=False)
        assert tok.decode(enc) == text, repr(text)
        assert enc == tok.encode_ordinary(text), repr(text)
    raw = "<s>[INST]hello[/INST]</s><pad><unk><SPECIAL_10>"
    ordinary = tok.encode_ordinary(raw)
    assert ordinary and all(i >= 1000 for i in ordinary)
    assert tok.decode(ordinary) == raw
    assert tok.encode(raw, add_special_tokens=False)[:2] == [1, 3]
    print("round trips and literal markers ok", flush=True)

    # Direct tiktoken-algorithm comparison on a deterministic mixed corpus.
    import base64
    import json

    with open(os.path.join(MODEL, "tekken.json"), encoding="utf-8") as fh:
        data = json.load(fh)
    n_special = data["config"]["default_num_special_tokens"]
    inner = data["config"]["default_vocab_size"] - n_special
    ranks = {
        base64.b64decode(entry["token_bytes"]): entry["rank"]
        for entry in data["vocab"][:inner]
    }
    rng = random.Random(0)
    pool = (
        "abcXYZ019 \t\n\r.,;:!?/-_'\"()[]{}<>@#$%^&*+=~`|\\"
        "éÉàÀçÇüÜöÖñÑßæøåÆŒ日本語中文한국어العربية"
        "🦊👩‍👩‍👧‍👦😀🇫🇷٠١٢٣٤٥٦٧٨٩\u0301\u0308"
    )
    cases = [
        "", "hello world", "<s>[INST]hello[/INST]</s><pad><unk><SPECIAL_10>",
        "café 🦊 日本語", " " * 300 + "hello", "a" + "\u0301" * 3, "9" * 100,
        "The capital of France is Paris. Paris is a city in the",
        "def f(x):\n    return x ** 2\n",
    ]
    cases += ["".join(rng.choice(pool) for _ in range(rng.randint(0, 60))) for _ in range(120)]
    for text in cases:
        try:
            ref = _ref_encode(text, ranks, n_special)
        except UnicodeEncodeError:
            continue  # lone surrogate case below
        got = tok.encode_ordinary(text)
        assert got == ref, (repr(text), len(got), len(ref))
    print(f"reference tiktoken comparison ok on {len(cases)} texts", flush=True)

    # Long whitespace and lone surrogates: no crash, sane decode.
    spaces = " " * 10_000 + "hello"
    sp_ids = tok.encode(spaces, add_special_tokens=False)
    assert tok.decode(sp_ids) == spaces
    sur = tok.encode("lone \ud800 and pair \ud83d\ude00", add_special_tokens=False)
    sur_text = tok.decode(sur)
    assert sur_text.startswith("lone ") and "and pair " in sur_text and "\ud800" not in sur_text
    print(f"long whitespace {sp_ids[:3]}..{sp_ids[-1]} ({len(sp_ids)} tokens), surrogate enc ok", flush=True)

    long_text = "The quick brown fox jumps over the lazy dog. " * 4000
    t1 = time.perf_counter()
    long_ids = tok.encode(long_text, add_special_tokens=False)
    dt = time.perf_counter() - t1
    assert tok.decode(long_ids) == long_text
    assert tok.batch_decode([prompt_ids, long_ids[:4]]) == [prompt, tok.decode(long_ids[:4])]
    print(f"long encode: {len(long_text)} chars -> {len(long_ids)} tokens in {dt:.3f}s "
          f"({len(long_text) / max(dt, 1e-9) / 1e6:.2f} MB/s)", flush=True)
    print("PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
