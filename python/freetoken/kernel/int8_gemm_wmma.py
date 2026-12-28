"""FREETOKEN_INT8_WMMA: the int8 weight-only projections of a decode step on gfx11's matrix cores
(csrc/jit/int8_gemm_wmma.cuh): the int8 weight read in place, once per 16 or 32 rows, instead of a GEMV a row or a
dequantization to bf16 for one GEMM.

The products are exact and add up in fp32, the row's scale is applied once: closer to the fp32 result than the
dequantized GEMM, whose weight is rounded to bf16 first. The waves over K are the same at every row count, so a row's
result depends neither on the other rows nor on how many there are."""
from __future__ import annotations

import os
from functools import lru_cache

import torch

from freetoken.utils.arch import get_rocm_gfx_arch

from .utils import load_jit

# FREETOKEN_INT8_WMMA=R (default 0: never): the projections of R rows and more; the hyper-connections' up projection
# mixed into the streams (hc_mix_int8_wmma) at every row count where no other fused kernel takes its shape.
# us a call in a graph, 7900 XTX, at 4 / 8 / 24 rows, against what ran before: 272 x 8192 11 / 8 / 8 (12 / 10 / 28),
# 6948 x 2048 25 / 26 / 28 (21 / 31 / 54), 2048 x 2304 10 / 10 / 12 (12 / 18 / 26), 84480 x 2048 207 / 214 / 230
# (201 / 323 / 1148), the mix 7 / 7 / 9 (15 / 17 / 19)
MIN_ROWS = int(os.environ.get("FREETOKEN_INT8_WMMA", "0"))
# the most rows: past them a prefill's dequantized GEMM
MAX_ROWS = int(os.environ.get("FREETOKEN_INT8_WMMA_MAX", "64"))


@lru_cache(maxsize=None)
def available() -> bool:
    return MIN_ROWS > 0 and (get_rocm_gfx_arch() or "").startswith("gfx11")


@lru_cache(maxsize=None)
def _module():
    return load_jit("int8_gemm_wmma", "v4", cuda_files=["int8_gemm_wmma.cuh"],
                    cuda_wrappers=[("run", "&Int8GemmWmma::run"), ("run_hc_mix", "&Int8HcMixWmma::run")])


def _operands(x: torch.Tensor, qweight: torch.Tensor) -> bool:
    """The kernels' 16-byte loads: unit inner strides, rows and bases 16-byte aligned, K in whole steps."""
    return (x.dim() == 2 and x.dtype is torch.bfloat16 and x.is_cuda and x.stride(1) == 1 and x.stride(0) % 8 == 0
            and x.data_ptr() % 16 == 0 and qweight.stride(1) == 1 and qweight.stride(0) % 16 == 0
            and qweight.data_ptr() % 16 == 0 and qweight.shape[1] % 16 == 0)


def takes(x: torch.Tensor, qweight: torch.Tensor) -> bool:
    return available() and MIN_ROWS <= x.shape[0] <= MAX_ROWS and _operands(x, qweight)


def tiles(N: int, K: int, M: int) -> tuple[int, int, int, int]:
    """(16-row weight tiles a wave, waves over K, 16-row activation tiles a wave, 16-column steps loaded at a time).
    The waves over K set the order of the sums, so they depend on the weight's shape alone."""
    mt = 1 if M <= 16 else 2
    if K <= 512:
        return 1, 4, mt, 4
    if K >= 4096 or N < 1024:
        return 1, 16, mt, 4 if mt == 1 else 2
    return 2 if mt == 2 and N >= 16384 else 1, 8, mt, 4


def gemm_int8_wmma(x: torch.Tensor, qweight: torch.Tensor, scale: torch.Tensor,
                   shape: tuple[int, int, int, int] | None = None, *, silu_hc: int = 0,
                   silu_cols: int = 0) -> torch.Tensor:
    """x [M, K] bf16 @ (qweight [N, K] int8 * scale [N])^T as bf16. ``silu_hc`` > 0: the columns below ``silu_cols``
    stored through hc_silu (kernel/triton/hc.py)."""
    out = torch.empty((x.shape[0], qweight.shape[0]), dtype=torch.bfloat16, device=x.device)
    _module().run(x, qweight, scale, out, silu_hc, silu_cols, *(shape or tiles(*qweight.shape, x.shape[0])))
    return out


def hc_mix_takes(x: torch.Tensor, qweight: torch.Tensor, rn: torch.Tensor, hc: int) -> bool:
    return (available() and hc == 4 and x.shape[0] <= MAX_ROWS and _operands(x, qweight) and rn.stride(1) == 1
            and qweight.shape[1] % 128 == 0 and qweight.shape[0] == rn.shape[1])


def hc_mix_int8_wmma(x: torch.Tensor, qweight: torch.Tensor, scale: torch.Tensor, rn: torch.Tensor,
                     shape: tuple[int, int, int] | None = None) -> torch.Tensor:
    """hc_gate_mix(rn, x @ (qweight * scale)^T) for 4 residual streams, in one launch. ``shape``: (waves over K, 16-row
    activation tiles a wave, 16-column steps loaded at a time)."""
    out = torch.empty((x.shape[0], qweight.shape[0] // 4), dtype=torch.bfloat16, device=x.device)
    if shape is None:
        shape = (8, 1, 2 if qweight.shape[1] % 256 == 0 else 1)
    _module().run_hc_mix(x, qweight, scale, rn, out, *shape)
    return out
