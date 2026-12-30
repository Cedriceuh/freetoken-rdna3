"""FREETOKEN_NVFP4_PROMPT: a projection of the routed NVFP4 experts over a prompt read's rows on gfx11's matrix cores
(csrc/jit/nvfp4_prompt.cuh): the sums of kernel/nvfp4_moe.py's prefill_gemm in another order, without scratch memory."""
from __future__ import annotations

import os
from functools import lru_cache

import torch

from freetoken.utils.arch import get_rocm_gfx_arch

from .utils import load_jit

ENABLED = os.environ.get("FREETOKEN_NVFP4_PROMPT", "0") == "1"
BLOCK = 64  # routes a block: what the sorted routes of an expert are padded to
# up to this many routes (~1,500 tokens of 8 experts each) most experts have one part-filled block, and the wide projection waits
# for their weights: two blocks a program, 1,100 tokens 0.93 -> 0.78 ms XTX, 0.90 -> 0.85 XT; from 2,048 tokens on, no gain
PAIR_ROUTES = 12288
# On the rows per expert of a Qwen4-35B-A3B (256 experts, hidden 2048, intermediate 288 / 224) recorded in the server, both
# projections, ms a layer on a 7900 XTX / XT, Triton's tiles -> this kernel: 468 tokens 1.06 -> 0.86 / 0.95 -> 0.82, 1,079
# 1.38 -> 1.03 / 1.23 -> 0.97, 2,406 1.95 -> 1.44 / 1.73 -> 1.32, 4,674 2.63 -> 2.57 / 2.41 -> 2.18; no scratch memory (the
# tiles spill 184-232 bytes a lane)


@lru_cache(maxsize=None)
def _program(n: int, k: int) -> tuple[int, int]:
    """(sixteens of weight rows a wave, waves a program) for a bank of n rows of k columns: the waves of a program share
    its activations, read once, which counts most for long activation rows."""
    if k <= 512 and n % 256 == 0:
        return 4, 4
    for waves in (8, 7, 6, 5, 4, 3, 2):
        if n % (32 * waves) == 0:
            return 2, waves
    return 2, 1


@lru_cache(maxsize=None)
def available() -> bool:
    return (get_rocm_gfx_arch() or "").startswith("gfx11")


@lru_cache(maxsize=None)
def _module():
    return load_jit("nvfp4_prompt", "v10", cuda_files=["nvfp4_prompt.cuh"], cuda_wrappers=[("run", "&Nvfp4Prompt::run")])


def supports(a: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor) -> bool:
    k = packed.shape[2] * 2
    return (available() and a.dtype == torch.bfloat16 and packed.shape[1] % 32 == 0 and k % 32 == 0
            and a.stride(0) % 8 == 0 and a.stride(1) == 1 and a.data_ptr() % 16 == 0 and packed.data_ptr() % 16 == 0
            and packed.stride(1) % 16 == 0 and scale.stride(1) % 2 == 0)


def gemm(a: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, glob: torch.Tensor, out: torch.Tensor,
         topk_weights_flat: torch.Tensor, sorted_ids: torch.Tensor, slots: torch.Tensor, padded: torch.Tensor,
         routes: int, row_div: int, routed: bool, cfg: dict | None = None, nb: int | None = None, waves: int = 1, block: int = BLOCK) -> None:
    """prefill_gemm's arguments; ``sorted_ids`` padded to BLOCK routes an expert. ``block``: the routes a program takes, 128 for
    two blocks."""
    if nb is None:
        nb, waves = _program(packed.shape[1], packed.shape[2] * 2)
        if routes <= PAIR_ROUTES and nb == 2 and waves >= 4:
            block = 2 * BLOCK
    _module().run(a, packed, scale, glob, out.view(routes, -1), topk_weights_flat, sorted_ids, slots, padded, routes,
                  row_div, int(routed), block, nb, waves)
