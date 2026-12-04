"""Serving hooks for ``ernie5_5``: the engine model, which is the one piece the family still lacks.

The loader, the eager block, a full served model and the KV path all work -- ``served_model.ServedModel`` answers 8
greedy tokens identical to the CPU reference's and decodes them from its caches -- but the engine's
``BaseLLMModel``/``Transformer`` port is W8, and nothing of it exists yet.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig


# ===================================================================================== the engine model
_REFUSAL = (
    "ERNIE 5.5 Flash has no engine model yet. The loader, the eager block, a full served model and the KV caches all "
    "work (freetoken.models.ernie55.served_model.ServedModel answers 8 greedy tokens identical to the CPU reference's "
    "and decodes from a prefill's cache; work/ernie55/NOTES-w7a-served-model.md, NOTES-w7b-cached-forward.md), but "
    "nothing wires them into the engine: the BaseLLMModel/Transformer port (W8) is missing. "
    "work/ernie55/README.md indexes what exists and what does not."
)


class Ernie55ForCausalLM:
    """The engine model of an ``ernie5_5`` GGUF; refuses to exist until the serving path does."""

    def __init__(self, model_config: ModelConfig):
        raise NotImplementedError(_REFUSAL)


__all__ = ["Ernie55ForCausalLM"]
