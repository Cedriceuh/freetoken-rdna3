"""FREETOKEN_VIT_WMMA: a vision tower's block on gfx11's matrix cores, its rows packed from one product to the next
(csrc/jit/vit_packed.cuh, csrc/jit/packed_gemm.cuh)."""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import torch

from .packed_gemm import tiled
from .utils import load_jit


@lru_cache(maxsize=None)
def _module():
    return load_jit("vit_packed", "v3", cuda_files=["vit_packed.cuh"], cuda_wrappers=[("attention", "&VitPacked::attention")])


def output_order(heads: int, dim: int) -> torch.Tensor:
    """The qkv projection's outputs as ``attention`` takes them: in each 8 of a q or k head the 4 pairs (d, d + dim / 2) that turn
    together, side by side; v's in order."""
    turned = torch.arange(dim).view(2, -1, 4).transpose(0, 1).flatten()
    return torch.cat([(torch.arange(2 * heads)[:, None] * dim + turned).flatten(), torch.arange(2 * heads * dim, 3 * heads * dim)])


@lru_cache(maxsize=64)
def query_blocks(lengths: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """[(first row, its image's first row, its end)] of every 16 queries, images of ``lengths`` rows one after the other."""
    out, start = [], 0
    for n in lengths:
        out += [(row, start, start + n) for row in range(start, start + n, 16)]
        start += n
    return torch.tensor(out, dtype=torch.int32).to(device)


def attention(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, rope: torch.Tensor, lengths: Sequence[int]) -> torch.Tensor:
    """Attention of each image over itself from its packed normalized rows to the packed rows of the output projection: x packed
    [rows, heads * dim], w and bias the qkv projection's in ``output_order``, w packed, rope [rows, dim] fp32: the cosines, then the
    sines of the pairs (d, d + dim / 2)."""
    rows, width = rope.shape[0], x.shape[1]
    turned = torch.empty((2 * rows + tiled(rows)) * width, dtype=x.dtype, device=x.device)
    out = torch.empty_like(x)
    _module().attention(x, w, bias, rope, query_blocks(tuple(lengths), x.device), turned, out)
    return out
