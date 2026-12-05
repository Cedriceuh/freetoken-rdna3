"""FREETOKEN_DRAFT_VOCAB from a GGUF: the vocabulary and the added tokens come from the file's metadata."""

from freetoken.layers import draft_vocab


def test_latin_and_added_ids_from_gguf_metadata(monkeypatch):
    # ids: 0 Latin, 1 Greek (the two bytes of alpha, byte-level), 2 a control token, 3 a user-defined token,
    # 4 an unused one whose text is Latin
    tokens = ["hello", "Î±", "<|im_end|>", "<tool_call>", "[unused]"]
    monkeypatch.setattr(draft_vocab, "_gguf_tokens", lambda path: (tokens, [1, 1, 3, 4, 5]))
    assert draft_vocab.added_token_ids("m.gguf") == [2, 3]
    latin = draft_vocab.latin_token_ids("m.gguf")
    assert 0 in latin and 1 not in latin and 4 not in latin and 2 not in latin
