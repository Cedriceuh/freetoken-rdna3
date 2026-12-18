"""Qwen3.5 decision prompt/readout helpers (CPU side, no checkpoint)."""

from __future__ import annotations

import pytest

from freetoken.models.qwen3_5_moe.decision_server import (
    LETTERS,
    build_text_ids,
    render_question,
    render_state,
)


class _CharTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [ord(c) for c in text]


def test_render_choice_keeps_option_order_and_descriptions():
    r = render_question(
        {
            "type": "choice",
            "instructions": "Pick one",
            "criteria": {"supported": "The images show it", "contradicted": "The opposite", "not_visible": None},
        }
    )
    assert r["type"] == "choice"
    assert r["names"] == ["supported", "contradicted", "not_visible"]
    assert r["options"] == ["supported: The images show it", "contradicted: The opposite", "not_visible"]


def test_render_noul_and_score():
    noul = render_question({"type": "noul", "instructions": "Is it true?", "criteria": {"true": "yes", "false": "no"}})
    assert noul["names"] == [False, True]
    assert noul["options"] == ["no: no", "yes: yes"]
    score = render_question({"type": "score", "instructions": "How much?", "criteria": ["low", "high"]})
    assert score["names"] == [0, 1]
    assert score["options"] == ["0: low", "1: high"]


def test_render_question_rejects_too_many_options():
    with pytest.raises(ValueError, match="2..10"):
        render_question({"type": "choice", "instructions": "x", "criteria": {str(i): None for i in range(len(LETTERS) + 1)}})


def test_build_text_ids_puts_answer_cue_after_each_question():
    tok = _CharTokenizer()
    rendered = [
        render_question({"type": "choice", "instructions": "Q1", "criteria": {"a": None, "b": None}}),
        render_question({"type": "choice", "instructions": "Q2", "criteria": {"x": None, "y": None, "z": None}}),
    ]
    ids, slots = build_text_ids(tok, "hello", rendered)
    text = "".join(chr(i) for i in ids)
    assert text.startswith("Context:\nhello\n\nQuestion 1: Q1\nOptions:\n(A) a\n(B) b\nAnswer 1: (")
    assert "\n\nQuestion 2: Q2\nOptions:\n(A) x\n(B) y\n(C) z\nAnswer 2: (" in text
    assert len(slots) == 2
    assert [chr(ids[s]) for s in slots] == ["(", "("]


def test_render_state_keeps_strings_and_serialises_objects():
    assert render_state("plain") == "plain"
    assert render_state({"a": 1}) == '{"a": 1}'
    assert render_state(None) == ""
