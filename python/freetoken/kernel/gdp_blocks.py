"""The GDP recurrence of a Mistral 5 Nano prompt chunk, four tokens at a time (csrc/jit/gdp_blocks.cuh; RDNA3)."""
from __future__ import annotations

from functools import lru_cache

import torch

from .utils import load_jit

CONSTANTS = 320  # fp32 numbers a block of four tokens, for a head
HEAD = (64, 128)  # values, keys
MIN_TOKENS = 4


@lru_cache(maxsize=None)
def _module():
    return load_jit("gdp_blocks", "v10", cuda_files=["gdp_blocks.cuh"], cuda_wrappers=[("run", "&GdpBlocks::run")])


def gdp_blocks(x: torch.Tensor, log_decay: torch.Tensor, beta: torch.Tensor, states: torch.Tensor, slot: torch.Tensor,
               out: torch.Tensor, scale: float) -> None:
    """One sequence of T >= 4 tokens: ``x`` [T, q | k | v] bf16 (128 H, 3 x 128 H, 3 x 64 H), ``log_decay`` [T, H] and
    ``beta`` [T, 3 H] fp32; ``states[slot]`` [H, 64, 128] fp32 is updated in place; ``out`` [T, H, 64] bf16."""
    t, h = log_decay.shape
    consts = torch.empty(((t + 3) // 4) * h * CONSTANTS, dtype=torch.float32, device=x.device)
    _module().run(x, log_decay, beta, states, slot, out, consts, float(scale))


__all__ = ["HEAD", "MIN_TOKENS", "gdp_blocks"]
