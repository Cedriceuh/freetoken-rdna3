"""Mistral 5 Nano prefill kernels (FREETOKEN_MISTRAL_FUSED=1): the GDP recurrence with its inputs read one token
ahead, and a BF16 GEMM with fp32 sums and output that does not widen the stored weight."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from freetoken.kernel.gdp_blocks import HEAD, MIN_TOKENS, gdp_blocks

from .mistral5_fused import _epilogue

# the recurrence four tokens at a time (kernel/gdp_blocks.py): 2.0 ms where the kernel below takes 4.9 (13 heads,
# 8192 tokens, a 7900 XTX), the same error against fp64
_BLOCKS = os.environ.get("FREETOKEN_GDP_BLOCKS", "1") == "1"


@triton.jit(do_not_specialize=["t_base", "T"])
def _gdp_seq_kernel(x_ptr, g_ptr, b_ptr, o_ptr, state, slot_idx, t_base, T, stride_x,
                    stride_s_slot, stride_s_h, stride_s_v, stride_s_k,
                    H: tl.constexpr, NHH: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr,
                    SCALE: tl.constexpr):
    # NHH == 3, unrolled: a token's inputs are read together, one token ahead, so the steps never wait on memory
    o_v = tl.program_id(0) * BV + tl.arange(0, BV)
    h = tl.program_id(1)
    o_k = tl.arange(0, K)
    p_s = (state + tl.load(slot_idx).to(tl.int64) * stride_s_slot + h * stride_s_h
           + o_k[:, None] * stride_s_k + o_v[None, :] * stride_s_v)
    s = tl.load(p_s)
    x = x_ptr + t_base.to(tl.int64) * stride_x
    p_q = x + h * K + o_k
    p_k = x + H * K + h * NHH * K + o_k
    p_v = x + H * K * (1 + NHH) + h * NHH * V + o_v
    p_g = g_ptr + t_base.to(tl.int64) * H + h
    p_b = b_ptr + t_base.to(tl.int64) * (H * NHH) + h * NHH
    p_o = o_ptr + (t_base.to(tl.int64) * H + h) * V + o_v
    q = tl.load(p_q)
    k0 = tl.load(p_k)
    k1 = tl.load(p_k + K)
    k2 = tl.load(p_k + 2 * K)
    v0 = tl.load(p_v)
    v1 = tl.load(p_v + V)
    v2 = tl.load(p_v + 2 * V)
    g = tl.load(p_g)
    b0 = tl.load(p_b)
    b1 = tl.load(p_b + 1)
    b2 = tl.load(p_b + 2)
    for t in range(0, T):
        p_q += stride_x
        p_k += stride_x
        p_v += stride_x
        p_g += H
        p_b += H * NHH
        more = t + 1 < T
        nq = tl.load(p_q, mask=more, other=0.0)
        nk0 = tl.load(p_k, mask=more, other=0.0)
        nk1 = tl.load(p_k + K, mask=more, other=0.0)
        nk2 = tl.load(p_k + 2 * K, mask=more, other=0.0)
        nv0 = tl.load(p_v, mask=more, other=0.0)
        nv1 = tl.load(p_v + V, mask=more, other=0.0)
        nv2 = tl.load(p_v + 2 * V, mask=more, other=0.0)
        ng = tl.load(p_g, mask=more, other=0.0)
        nb0 = tl.load(p_b, mask=more, other=0.0)
        nb1 = tl.load(p_b + 1, mask=more, other=0.0)
        nb2 = tl.load(p_b + 2, mask=more, other=0.0)
        s = s * tl.exp(g)
        k = k0.to(tl.float32)
        k = k * tl.rsqrt(tl.sum(k * k) + 1e-6)
        s = s + k[:, None] * (b0 * (v0.to(tl.float32) - tl.sum(s * k[:, None], 0)))[None, :]
        k = k1.to(tl.float32)
        k = k * tl.rsqrt(tl.sum(k * k) + 1e-6)
        s = s + k[:, None] * (b1 * (v1.to(tl.float32) - tl.sum(s * k[:, None], 0)))[None, :]
        k = k2.to(tl.float32)
        k = k * tl.rsqrt(tl.sum(k * k) + 1e-6)
        s = s + k[:, None] * (b2 * (v2.to(tl.float32) - tl.sum(s * k[:, None], 0)))[None, :]
        r = q.to(tl.float32)
        r = r * (tl.rsqrt(tl.sum(r * r) + 1e-6) * SCALE)
        tl.store(p_o, tl.sum(s * r[:, None], 0).to(tl.bfloat16))
        p_o += H * V
        q, k0, k1, k2, v0, v1, v2, g, b0, b1, b2 = nq, nk0, nk1, nk2, nv0, nv1, nv2, ng, nb0, nb1, nb2
    tl.store(p_s, s)


def gdp_prefill(mixed: torch.Tensor, log_decay: torch.Tensor, beta: torch.Tensor, state: torch.Tensor,
                indices: torch.Tensor, bounds: list, *, scale: float, snaps=(), snap_state: torch.Tensor | None = None,
                snap_dst: torch.Tensor | None = None) -> torch.Tensor:
    """``gdp_chunk_prefill`` (three Householder steps a token) from the conv output ``mixed`` [total, q | k | v] BF16;
    ``log_decay`` [total, H] and ``beta`` [total, H * 3] fp32. ``bounds``: each sequence's [start, end) token rows
    (host). ``state`` [slots, H, V, K] fp32 is updated in place at ``indices``. ``snaps``: (sequence, tokens) pairs;
    the state of that sequence after that many tokens is copied to ``snap_state[snap_dst[pair]]``: the sequence runs
    as two launches, where a test in the token loop made every token slower. Returns [total, H, V] BF16."""
    _, h, v, k = state.shape
    total = mixed.shape[0]
    assert mixed.shape[1] == h * (4 * k + 3 * v) and mixed.stride(1) == 1 and state.dtype is torch.float32
    assert log_decay.is_contiguous() and beta.is_contiguous() and beta.shape == (total, 3 * h)
    out = torch.empty((total, h, v), dtype=torch.bfloat16, device=mixed.device)
    blocks = _BLOCKS and (v, k) == HEAD and state.is_contiguous()
    bv = 4  # 208 programs a 13-head layer: 5.2 ms for 8192 tokens on a 7900 XTX, 6.8 at 8

    def run(i: int, lo: int, hi: int) -> None:
        if blocks and hi - lo >= MIN_TOKENS:
            gdp_blocks(mixed[lo:hi], log_decay[lo:hi], beta[lo:hi], state, indices[i:i + 1], out[lo:hi], scale)
        elif hi > lo:
            _gdp_seq_kernel[(triton.cdiv(v, bv), h)](
                mixed, log_decay, beta, out, state, indices[i:i + 1], lo, hi - lo, mixed.stride(0),
                state.stride(0), state.stride(1), state.stride(2), state.stride(3),
                H=h, NHH=3, K=k, V=v, BV=bv, SCALE=scale, num_warps=1)

    cuts = {seq: (n, row) for row, (seq, n) in enumerate(snaps)}
    for i, (lo, hi) in enumerate(bounds):
        if i in cuts:
            n, row = cuts[i]
            run(i, lo, lo + n)
            snap_state.index_copy_(0, snap_dst[row:row + 1].long(),
                                   state.index_select(0, indices[i:i + 1].long()).to(snap_state.dtype))
            lo += n
        run(i, lo, hi)
    return out


@triton.jit
def _relu2_kernel(x_ptr, NUMEL, clamp, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < NUMEL
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(x_ptr + offs, _epilogue(x.to(tl.float32), clamp, True).to(x.dtype), mask=mask)


def relu2_(x: torch.Tensor, clamp: float) -> torch.Tensor:
    """The dense clamped relu2 (models/mistral5_nano/ops.py clamped_relu2) in place, in one pass over ``x``."""
    assert x.is_contiguous()
    n, block = x.numel(), 4096
    _relu2_kernel[(triton.cdiv(n, block),)](x, n, float(clamp), BLOCK=block, num_warps=4)
    return x


@triton.jit(do_not_specialize=["M"])
def _gemm_kernel(a_ptr, w_ptr, o_ptr, M, N, K, stride_a, stride_w, stride_o,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    o_m = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    o_n = tl.program_id(1) * BN + tl.arange(0, BN)
    m_ok = o_m < M
    n_ok = o_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        o_k = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + o_m[:, None] * stride_a + o_k[None, :], mask=m_ok[:, None] & (o_k < K)[None, :], other=0.0)
        w = tl.load(w_ptr + o_n[:, None] * stride_w + o_k[None, :], mask=n_ok[:, None] & (o_k < K)[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(w), out_dtype=tl.float32)
    tl.store(o_ptr + o_m[:, None] * stride_o + o_n[None, :], acc.to(o_ptr.dtype.element_ty),
             mask=m_ok[:, None] & n_ok[None, :])


def gemm(x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """BF16 ``x`` [M, K] @ BF16 ``weight`` [N, K]^T with fp32 sums."""
    n, k = weight.shape
    out = torch.empty((x.shape[0], n), dtype=out_dtype, device=x.device)
    _gemm_kernel[(triton.cdiv(x.shape[0], 128), triton.cdiv(n, 128))](
        x, weight, out, x.shape[0], n, k, x.stride(0), weight.stride(0), n, BM=128, BN=128, BK=64, num_warps=8,
        num_stages=1)
    return out


__all__ = ["gdp_prefill", "gemm", "relu2_"]
