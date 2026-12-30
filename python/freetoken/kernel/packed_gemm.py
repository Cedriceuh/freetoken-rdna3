"""Matrix products on gfx11's matrix cores that finish their results in the registers (csrc/jit/packed_gemm.cuh): an MLP's
activation costs no trip to memory. Operands lie packed, [tiles of 16 rows, K / 16, 16, 16], under the shape of the rows padded
to whole tiles."""
from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn.functional as F

from freetoken.utils.arch import get_rocm_gfx_arch

from .utils import load_jit

LAYER_NORM_WIDTHS = 1024, 1152  # fold's kernel is compiled for a width


@lru_cache(maxsize=None)
def _module():
    return load_jit("packed_gemm", "v4", cuda_files=["packed_gemm.cuh"],
                    cuda_wrappers=[("fold", "&PackedGemm::fold"), ("product", "&PackedGemm::product")])


def available() -> bool:
    return torch.cuda.is_available() and (get_rocm_gfx_arch() or "").startswith("gfx11")


def tiled(rows: int) -> int:
    return -(-rows // 16) * 16


def pack(x: torch.Tensor) -> torch.Tensor:
    """[rows, K] packed, zeros after the last row."""
    rows, k = x.shape
    return F.pad(x, (0, 0, 0, tiled(rows) - rows)).view(-1, 16, k // 16, 16).transpose(1, 2).reshape(-1, k)


def unpack(x: torch.Tensor) -> torch.Tensor:
    """What ``pack`` was given, padded to whole tiles."""
    k = x.shape[1]
    return x.view(-1, k // 16, 16, 16).transpose(1, 2).reshape(-1, k)


def fold(x: torch.Tensor | None, residual: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    """``residual += x`` in place, then its layer norm, packed."""
    out = torch.empty((tiled(residual.shape[0]), residual.shape[1]), dtype=residual.dtype, device=residual.device)
    _module().fold(x, residual, weight, bias, out, eps)
    return out


def product(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, rows: int, *, gelu: bool = False) -> torch.Tensor:
    """x w^T + bias for the first ``rows`` rows of a packed x, by rows; with ``gelu`` its GELU (tanh form)."""
    out = torch.empty((rows, w.shape[0]), dtype=x.dtype, device=x.device)
    _module().product(x, w, bias, out, gelu)
    return out
