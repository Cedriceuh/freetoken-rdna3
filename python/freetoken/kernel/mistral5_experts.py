"""A prompt chunk's routed MXFP4 experts of Mistral 5 Nano (csrc/jit/mistral5_experts.cuh)."""
from __future__ import annotations

from functools import lru_cache

import torch

from .utils import load_jit

ROWS = 32  # the routes of a program: moe_align_block_size's block


@lru_cache(maxsize=None)
def _module():
    return load_jit("mistral5_experts", "v9", cuda_files=["mistral5_experts.cuh"],
                    cuda_wrappers=[("run", "&ExpertGemm::run"), ("combine", "&ExpertGemm::combine")])


def expert_gemm(a: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, out: torch.Tensor, sorted_ids: torch.Tensor,
                block_rows: torch.Tensor, padded: torch.Tensor, clamp: float = 16.0, placed: int = 0, start: int = 0) -> None:
    """``a`` fp16 @ the route's expert, ``packed`` [S, N, K / 2] E2M1 with e8m0 ``scale`` [S, N, K / 32]. ``a`` [routes / 10, K]:
    the first projection, ``out`` [routes, N] fp16 is its clamped squared relu after the MXFP8 round trip. ``a`` [routes, K]:
    the second one, ``out`` [routes, N] bf16. The other three: moe_align_block_size's at ``ROWS``.
    ``placed``, the chunk's routes: the first projection's ``out`` and the second one's ``a`` have a row for each sorted id of
    the blocks from ``start`` on, and only those are computed."""
    _module().run(a, packed, scale, out, sorted_ids, block_rows, padded, float(clamp), int(placed), int(start))


def expert_combine(y: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """[tokens, 10, N] bf16 routes and their fp32 weights -> the sum, [tokens, N] bf16."""
    out = torch.empty((y.shape[0], y.shape[2]), dtype=torch.bfloat16, device=y.device)
    _module().combine(y, weights, out)
    return out
