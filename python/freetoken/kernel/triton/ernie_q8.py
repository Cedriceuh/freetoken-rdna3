"""ERNIE's one-row projections as memory-bound GEMVs: the file's Q8_0 weights read at their own size.

A decode step is one row through ~12 projections a layer, and at one row a projection costs the bytes it reads. The
file stores them in Q8_0 (1.0625 bytes a weight); held as bf16 they are 2 bytes and go through a GEMM that is not
built for one row. Here a Q8_0 tensor is re-laid as ``q`` int8 ``[N, K]`` and ``d`` fp16 ``[N, K / 32]`` -- the
file's values, aligned -- and ``q8_gemv`` reads it with float activations and an fp32 accumulation, one launch.
``gemv`` is the same for a float matrix (the router's fp32 table, the mHC mixer with its rms factor).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _q8_gemv_kernel(
    x_ptr, q_ptr, d_ptr, out_ptr, g_ptr, add_ptr,
    K, N, GROUPS, RPX,
    R: tl.constexpr, BK: tl.constexpr, NB: tl.constexpr,
    XROUND: tl.constexpr = False, GATED: tl.constexpr = False, ADD: tl.constexpr = False,
):
    """``out[t, n] = sum_k x[t, n // RPX, k] * d[n, k // 32] * q[n, k]`` for R rows a program, fp32 inside."""
    p = tl.program_id(0)
    t = tl.program_id(1)
    rows = p * R + tl.arange(0, R)
    rmask = rows < N
    x_row = x_ptr + (t * GROUPS + (p * R) // RPX) * K
    acc = tl.zeros((R,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs = k0 + tl.arange(0, BK)
        x = tl.load(x_row + offs)
        if XROUND:  # an fp32 row standing for its bf16 rounding (the cast the caller no longer launches)
            x = x.to(tl.bfloat16)
        x = x.to(tl.float32)
        if GATED:  # x * sigmoid(g), each rounded to bf16 as the torch forms round them
            gate = tl.sigmoid(tl.load(g_ptr + t * K + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            x = (x * gate).to(tl.bfloat16).to(tl.float32)
        q = tl.load(q_ptr + rows[:, None] * K + offs[None, :], mask=rmask[:, None], other=0).to(tl.float32)
        part = tl.sum(tl.reshape(q * x[None, :], (R, NB, 32)), axis=2)
        blocks = k0 // 32 + tl.arange(0, NB)
        d = tl.load(d_ptr + rows[:, None] * (K // 32) + blocks[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(part * d, axis=1)
    if ADD:  # the rounded product plus another row, in the output's dtype
        acc = acc.to(out_ptr.dtype.element_ty).to(tl.float32) + \
            tl.load(add_ptr + t * N + rows, mask=rmask, other=0.0).to(tl.float32)
    tl.store(out_ptr + t * N + rows, acc.to(out_ptr.dtype.element_ty), mask=rmask)


def q8_split(packed: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A Q8_0 tensor's packed rows ``[N, k / 32 * 34]`` (uint8) as ``(q int8 [N, k], d fp16 [N, k / 32])``."""
    rows = packed.shape[0]
    blocks = packed.reshape(rows, k // 32, 34)
    q = blocks[..., 2:].contiguous().view(torch.int8).view(rows, k)
    d = blocks[..., :2].contiguous().view(torch.float16).view(rows, k // 32)
    return q, d


def _tile(k: int) -> tuple[int, int]:
    """(rows a program, the reduction's tile): two rows of 2,048 where the row is that long, eight of 1,024 below."""
    if k % 2048 == 0:
        return 2, 2048
    if k % 1024 == 0:
        return 8, 1024
    raise ValueError(f"a {k}-wide Q8_0 row: the GEMV's tiles are 1,024 or 2,048 wide")


def q8_gemv(x: torch.Tensor, q: torch.Tensor, d: torch.Tensor, *, rows_per_x: int | None = None,
            out_dtype: torch.dtype = torch.bfloat16, xround: bool = False, gate: torch.Tensor | None = None,
            add: torch.Tensor | None = None) -> torch.Tensor:
    """``x @ W.T`` for the split Q8_0 ``W = d * q``: ``x`` is ``[T, K]``, or ``[T, G, K]`` with ``rows_per_x`` (group
    ``g`` of the output rows reads ``x[:, g]`` -- HCA's grouped ``wo_a``). Returns ``[T, N]``. ``xround`` reads an fp32
    ``x`` as its bf16 rounding, ``gate`` ``[T, K]`` multiplies ``x`` by its sigmoid and ``add`` ``[T, N]`` is added to
    the result: the launches a one-row caller would otherwise make around this one."""
    n, k = q.shape
    tokens = x.shape[0]
    groups = 1 if rows_per_x is None else n // rows_per_x
    x = x if x.is_contiguous() else x.contiguous()
    r, bk = _tile(k)
    assert x.numel() == tokens * groups * k and (rows_per_x is None or rows_per_x % r == 0), (x.shape, q.shape)
    out = torch.empty((tokens, n), dtype=out_dtype, device=x.device)
    assert gate is None or (groups == 1 and gate.numel() == tokens * k and gate.is_contiguous())
    assert add is None or (add.numel() == tokens * n and add.is_contiguous())
    _q8_gemv_kernel[(triton.cdiv(n, r), tokens)](
        x, q, d, out, gate if gate is not None else x, add if add is not None else out,
        k, n, groups, n if rows_per_x is None else rows_per_x,
        R=r, BK=bk, NB=bk // 32, XROUND=xround, GATED=gate is not None, ADD=add is not None, num_warps=4,
    )
    return out


@triton.jit
def _q8_dequant_kernel(q_ptr, d_ptr, out_ptr, K, R: tl.constexpr, BK: tl.constexpr, NB: tl.constexpr):
    """``out[n, k] = d[n, k // 32] * q[n, k]`` in fp32, stored in the output's dtype."""
    rows = tl.program_id(0) * R + tl.arange(0, R)
    k0 = tl.program_id(1) * BK
    offs = k0 + tl.arange(0, BK)
    q = tl.load(q_ptr + rows[:, None] * K + offs[None, :]).to(tl.float32)
    d = tl.load(d_ptr + rows[:, None] * (K // 32) + (k0 // 32 + tl.arange(0, NB))[None, :]).to(tl.float32)
    w = tl.reshape(q, (R, NB, 32)) * d[:, :, None]
    tl.store(out_ptr + rows[:, None] * K + offs[None, :], tl.reshape(w, (R, BK)).to(out_ptr.dtype.element_ty))


def q8_dense(q: torch.Tensor, d: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """The dense matrix ``[N, K]`` of a split Q8_0 tensor: the fp32 product, rounded once to ``dtype``."""
    n, k = q.shape
    r = 4
    assert n % r == 0 and k % 256 == 0, (n, k)
    out = torch.empty((n, k), dtype=dtype, device=q.device)
    _q8_dequant_kernel[(n // r, k // 256)](q, d, out, k, R=r, BK=256, NB=8, num_warps=4)
    return out


@triton.jit
def _gemv_kernel(
    x_ptr, w_ptr, out_ptr,
    K, N, stride_w, inv_k, eps,
    R: tl.constexpr, BK: tl.constexpr, RMS: tl.constexpr, XROUND: tl.constexpr = False,
):
    """``out[t, n] = sum_k x[t, k] * w[n, k]`` with fp32 accumulation; ``RMS`` scales by ``1 / (rms(x[t]) + eps)``."""
    p = tl.program_id(0)
    t = tl.program_id(1)
    rows = p * R + tl.arange(0, R)
    rmask = rows < N
    acc = tl.zeros((R,), dtype=tl.float32)
    sumsq = 0.0
    for k0 in range(0, K, BK):
        offs = k0 + tl.arange(0, BK)
        x = tl.load(x_ptr + t * K + offs)
        if XROUND:  # an fp32 row standing for its bf16 rounding
            x = x.to(tl.bfloat16)
        x = x.to(tl.float32)
        if RMS:
            sumsq += tl.sum(x * x)
        w = tl.load(w_ptr + rows[:, None] * stride_w + offs[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
    if RMS:
        acc = acc * (1.0 / (tl.sqrt(sumsq * inv_k) + eps))
    tl.store(out_ptr + t * N + rows, acc.to(out_ptr.dtype.element_ty), mask=rmask)


def gemv(x: torch.Tensor, w: torch.Tensor, *, out_dtype: torch.dtype | None = None, rms_eps: float | None = None,
         rows: int = 2, tile: int = 2048, xround: bool = False) -> torch.Tensor:
    """``x [T, K] @ w [N, K].T`` for a float matrix, fp32 accumulation, one launch. ``rms_eps`` multiplies each row
    of the result by ``1 / (sqrt(mean(x[t]^2)) + rms_eps)`` (the mHC mixer's factor, from the same pass)."""
    n, k = w.shape
    tokens = x.shape[0]
    x = x if x.is_contiguous() else x.contiguous()
    assert x.numel() == tokens * k and k % tile == 0, (x.shape, w.shape)
    out = torch.empty((tokens, n), dtype=out_dtype or x.dtype, device=x.device)
    _gemv_kernel[(triton.cdiv(n, rows), tokens)](
        x, w, out, k, n, w.stride(0), 1.0 / k, 0.0 if rms_eps is None else rms_eps,
        R=rows, BK=tile, RMS=rms_eps is not None, XROUND=xround, num_warps=4,
    )
    return out


__all__ = ["gemv", "q8_dense", "q8_gemv", "q8_split"]
