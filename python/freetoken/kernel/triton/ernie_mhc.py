"""ERNIE's mHC in Triton (K3, K13): the two stream-width passes and the 4-wide bookkeeping, one launch each.

What B6 measured as 10-50 ms a layer is the *stream-width* work: ``x_in = sum_j pre_j * streams_j`` over a
[T, 4, 4096] tensor, and the post-mix ``streams'[j] = post_j * y + sum_k mix[k, j] * streams[k]``, both of which the
eager path does with materialized intermediates. ``collapse`` and ``mix_streams`` do one pass over the streams each,
with fp32 accumulation and the release's bf16 re-round on the collapsed vector (SPEC §2.2: ``q_in`` is re-rounded
before anything reads it). ``bookkeeping`` (K13) is the 4-wide part: the sigmoid/bias mixes and the 20-step Sinkhorn
on the 4x4 combination, which torch does in ~120 launches (W6 measured 1.09-1.15 ms a half-layer) and one program a
token does in one.

``mhc_head`` uses the same collapse kernel with the head's own weights -- it is the *other* denominator
(``rsqrt(mean + eps)``, §3-7) and that difference lives in the caller's weights, not in this pass.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _collapse_kernel(
    streams_ptr, weights_ptr, out_ptr,
    H,
    stride_st, stride_sj, stride_sh,
    stride_ot, stride_oh,
    ROUND_BF16: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """``out[t] = sum_j weights[t, j] * streams[t, j, :]``, fp32 accumulation, optionally bf16-rounded."""
    t = tl.program_id(0)
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for j in tl.static_range(4):
            weight = tl.load(weights_ptr + t * 4 + j).to(tl.float32)
            value = tl.load(streams_ptr + t * stride_st + j * stride_sj + offs * stride_sh, mask=mask, other=0.0)
            acc += weight * value.to(tl.float32)
        if ROUND_BF16:
            acc = acc.to(tl.bfloat16).to(tl.float32)
        tl.store(out_ptr + t * stride_ot + offs * stride_oh, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _mix_kernel(
    streams_ptr, y_ptr, post_ptr, mix_ptr, out_ptr,
    H,
    stride_st, stride_sj, stride_sh,
    stride_ot, stride_oj, stride_oh,
    BLOCK_H: tl.constexpr,
):
    """``out[t, j] = post[t, j] * y[t] + sum_k mix[t, k, j] * streams[t, k, :]`` (the combination is [in, out])."""
    t = tl.program_id(0)
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        y = tl.load(y_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
        for j in tl.static_range(4):
            acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for k in tl.static_range(4):
                weight = tl.load(mix_ptr + (t * 4 + k) * 4 + j).to(tl.float32)
                value = tl.load(streams_ptr + t * stride_st + k * stride_sj + offs * stride_sh, mask=mask, other=0.0)
                acc += weight * value.to(tl.float32)
            post = tl.load(post_ptr + t * 4 + j).to(tl.float32)
            out = post * y + acc
            tl.store(out_ptr + t * stride_ot + j * stride_oj + offs * stride_oh, out.to(out_ptr.dtype.element_ty), mask=mask)


def collapse(streams: torch.Tensor, weights: torch.Tensor, *, round_bf16: bool = True,
             out_dtype: torch.dtype = torch.float32, block_h: int = 1024) -> torch.Tensor:
    """``sum_j weights[t, j] * streams[t, j, :]`` -- the mHC pre-collapse and the head's reduce, one pass over the streams."""
    t, streams_4, hidden = streams.shape
    assert streams_4 == 4 and weights.shape == (t, 4), (streams.shape, weights.shape)
    out = torch.empty((t, hidden), dtype=out_dtype, device=streams.device)
    _collapse_kernel[(t,)](
        streams, weights.contiguous().to(streams.device).float(), out, hidden,
        streams.stride(0), streams.stride(1), streams.stride(2),
        out.stride(0), out.stride(1),
        ROUND_BF16=round_bf16, BLOCK_H=block_h, num_warps=4,
    )
    return out


def mix_streams(streams: torch.Tensor, y: torch.Tensor, post: torch.Tensor, mix: torch.Tensor,
                *, block_h: int = 1024) -> torch.Tensor:
    """The mHC post-mix: ``post_j * y + sum_k mix[k, j] * streams[k]`` into all four streams."""
    t, streams_4, hidden = streams.shape
    assert streams_4 == 4 and y.shape == (t, hidden) and post.shape == (t, 4) and mix.shape == (t, 4, 4)
    out = torch.empty_like(streams)
    _mix_kernel[(t,)](
        streams, y.contiguous(), post.contiguous().to(streams.device).float(), mix.contiguous().to(streams.device).float(),
        out, hidden,
        streams.stride(0), streams.stride(1), streams.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        BLOCK_H=block_h, num_warps=4,
    )
    return out


@triton.jit
def _bookkeeping_kernel(
    mixes_ptr, base_ptr, scale_ptr, pre_ptr, post_ptr, mix_ptr,
    EPS: tl.constexpr,
    ITERS: tl.constexpr,
):
    """One token's 4-wide bookkeeping: the sigmoid/bias mixes and the 20-step Sinkhorn on the 4x4 combination.

    ``mixes`` is the mixer's 24 outputs, already scaled by the rms factor (``mhc.mhc_mix_inputs``); the arithmetic
    after it is `mhc.mhc_mixes_from_inputs` step for step -- in torch it is ~120 launches, here one program a token.
    """
    t = tl.program_id(0)
    row = mixes_ptr + t * 24
    offs = tl.arange(0, 4)
    comb_offs = tl.arange(0, 16)
    s0 = tl.load(scale_ptr)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)
    pre = tl.sigmoid(tl.load(row + offs) * s0 + tl.load(base_ptr + offs)) + EPS
    post = tl.sigmoid(tl.load(row + 4 + offs) * s1 + tl.load(base_ptr + 4 + offs)) * 2.0
    combination = tl.reshape(tl.load(row + 8 + comb_offs) * s2 + tl.load(base_ptr + 8 + comb_offs), (4, 4))
    # softmax over the output stream, then 19 column/row pairs, eps in every division (mhc_mixes_from_inputs)
    e = tl.exp(combination - tl.max(combination, axis=1)[:, None])
    mix = e / tl.sum(e, axis=1)[:, None] + EPS
    mix = mix / (tl.sum(mix, axis=0)[None, :] + EPS)
    for _ in tl.static_range(ITERS - 1):
        mix = mix / (tl.sum(mix, axis=1)[:, None] + EPS)
        mix = mix / (tl.sum(mix, axis=0)[None, :] + EPS)
    tl.store(pre_ptr + t * 4 + offs, pre)
    tl.store(post_ptr + t * 4 + offs, post)
    tl.store(mix_ptr + t * 16 + comb_offs, tl.reshape(mix, (16,)))


def bookkeeping(mixes: torch.Tensor, base: torch.Tensor, scale: torch.Tensor, *,
                eps: float, iters: int = 20) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(pre, post, mix)`` from the mixer's 24 outputs, one launch: the eager twin is ``mhc.mhc_mixes_from_inputs``."""
    t = mixes.shape[0]
    assert mixes.shape == (t, 24), mixes.shape
    device = mixes.device
    pre = torch.empty((t, 4), dtype=torch.float32, device=device)
    post = torch.empty((t, 4), dtype=torch.float32, device=device)
    mix = torch.empty((t, 4, 4), dtype=torch.float32, device=device)
    _bookkeeping_kernel[(t,)](
        mixes.contiguous(), base.contiguous().to(device), scale.contiguous().to(device),
        pre, post, mix,
        EPS=eps, ITERS=iters, num_warps=1,
    )
    return pre, post, mix


@triton.jit
def _mixer_kernel(
    streams_ptr, fn_ptr, out_ptr,
    H,
    stride_st, stride_sj, stride_sh, stride_ot,
    FOUR_H: tl.constexpr,
    EPS: tl.constexpr,
    MIXES: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """One token's 24 mixer dot products over the 4 streams, with the rms factor of the same pass.

    ``mixes[m] = sum_k flat[k] * fn[m, k]`` then ``* 1/(sqrt(mean(flat^2)) + eps)`` -- `mhc.mhc_mix_inputs` in one
    program a token, where rocBLAS wants 0.49 ms at 200 rows and 0.56 at one for the same 24-wide GEMV.
    """
    t = tl.program_id(0)
    m_offs = tl.arange(0, 32)
    acc = tl.zeros((32,), dtype=tl.float32)
    sumsq = 0.0
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        for j in tl.static_range(4):
            x = tl.load(streams_ptr + t * stride_st + j * stride_sj + offs * stride_sh,
                        mask=mask, other=0.0).to(tl.float32)
            sumsq += tl.sum(x * x)
            w = tl.load(fn_ptr + m_offs[:, None] * FOUR_H + (j * H + offs)[None, :],
                        mask=(m_offs[:, None] < MIXES) & mask[None, :], other=0.0)
            acc += tl.sum(w * x[None, :], axis=1)
    factor = 1.0 / (tl.sqrt(sumsq / FOUR_H) + EPS)
    tl.store(out_ptr + t * MIXES + m_offs, acc * factor, mask=m_offs < MIXES)


def mixer(streams: torch.Tensor, fn: torch.Tensor, *, eps: float, block_h: int = 256) -> torch.Tensor:
    """``(flat @ fn.T) * 1/(sqrt(mean(flat^2)) + eps)``, one launch: the eager twin is ``mhc.mhc_mix_inputs``."""
    t, streams_4, hidden = streams.shape
    assert streams_4 == 4 and fn.shape == (24, 4 * hidden), (streams.shape, fn.shape)
    out = torch.empty((t, 24), dtype=torch.float32, device=streams.device)
    _mixer_kernel[(t,)](
        streams, fn.contiguous().to(streams.device).float(), out, hidden,
        streams.stride(0), streams.stride(1), streams.stride(2), out.stride(0),
        FOUR_H=4 * hidden, EPS=eps, MIXES=24, BLOCK_H=block_h, num_warps=4,
    )
    return out


__all__ = ["bookkeeping", "collapse", "mix_streams", "mixer"]
