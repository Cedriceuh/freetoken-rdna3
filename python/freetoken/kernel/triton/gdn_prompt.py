"""The front of a prompt's GatedDeltaNet layer in two launches instead of ~15 (FREETOKEN_GDN_PROMPT).

``conv_qkv``: the causal conv (silu) of the projection's q | k | v columns with the l2 norm of q and k, each heads x 128
wide; the taps are summed in fp32 (causal_conv1d_varlen_rows rounds each product to bf16 first).
``gates``: the write gate beta and the log decay, already summed over its 64-token chunk as the delta rule reads it.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

CHUNK = 64


@triton.jit(do_not_specialize=["total", "stride_x"])
def _conv_qkv_kernel(x_ptr, w_ptr, state_ptr, slots_ptr, warm_ptr, starts_ptr, o_ptr, total, stride_x, stride_w,
                     stride_s_slot, stride_s_dim, HK: tl.constexpr, HV: tl.constexpr, D: tl.constexpr,
                     TAPS: tl.constexpr, BM: tl.constexpr):
    seq, chunk, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start = tl.load(starts_ptr + seq).to(tl.int64)
    n = (tl.load(starts_ptr + seq + 1) - start).to(tl.int32)
    first = chunk * BM
    if first >= n:
        return
    state = state_ptr + tl.load(slots_ptr + seq).to(tl.int64) * stride_s_slot
    warm = tl.load(warm_ptr + seq).to(tl.int1)
    d = tl.arange(0, D)
    col = head * D + d
    t = first + tl.arange(0, BM)
    x = x_ptr + start * stride_x
    acc = tl.zeros((BM, D), dtype=tl.float32)
    for j in tl.static_range(TAPS):
        src = t - (TAPS - 1) + j
        w = tl.load(w_ptr + col * stride_w + j).to(tl.float32)
        seen = tl.load(x + src.to(tl.int64)[:, None] * stride_x + col[None, :], mask=((src >= 0) & (src < n))[:, None], other=0.0)
        acc += w[None, :] * seen.to(tl.float32)
        if warm:
            held = tl.load(state + col[None, :] * stride_s_dim + (TAPS - 1 + src)[:, None], mask=(src < 0)[:, None], other=0.0)
            acc += w[None, :] * held.to(tl.float32)
    y = (acc / (1.0 + tl.exp2(-acc * 1.4426950408889634))).to(tl.bfloat16)
    keep = (t < n)[:, None]
    row = (start + t.to(tl.int64))[:, None]
    if head < 2 * HK:
        f = y.to(tl.float32)
        y = (f / tl.sqrt(tl.sum(f * f, axis=1) + 1e-6)[:, None]).to(tl.bfloat16)
        part = head // HK
        tl.store(o_ptr + total.to(tl.int64) * part * HK * D + row * HK * D + ((head - part * HK) * D + d)[None, :], y, mask=keep)
    else:
        tl.store(o_ptr + total.to(tl.int64) * 2 * HK * D + row * HV * D + ((head - 2 * HK) * D + d)[None, :], y, mask=keep)
    if chunk == 0:  # after the read of the old state above
        for j in tl.static_range(TAPS - 1):
            last = n - (TAPS - 1) + j
            if last >= 0:
                tl.store(state + col * stride_s_dim + j, tl.load(x + last.to(tl.int64) * stride_x + col).to(state_ptr.dtype.element_ty))
            elif warm:  # fewer tokens than taps: the older columns move left (j + n > j)
                tl.store(state + col * stride_s_dim + j, tl.load(state + col * stride_s_dim + j + n))
            else:
                tl.store(state + col * stride_s_dim + j, tl.zeros((D,), dtype=state_ptr.dtype.element_ty))


def conv_qkv(x: torch.Tensor, weight: torch.Tensor, conv_states: torch.Tensor, starts: torch.Tensor, slots: torch.Tensor,
             warm: torch.Tensor, longest: int, heads_k: int, heads_v: int, dim: int):
    """``x`` [total, (2 heads_k + heads_v) * dim] bf16 (rows strided), ``conv_states`` [slots, width, taps - 1] refreshed in
    place, ``starts`` [requests + 1]: (q, k) l2-normalized [1, total, heads_k, dim] and v [1, total, heads_v, dim]."""
    total, width = x.shape
    taps = weight.shape[1]
    assert width == (2 * heads_k + heads_v) * dim and dim == triton.next_power_of_2(dim) and x.stride(1) == 1
    assert weight.stride(1) == 1 and conv_states.stride(2) == 1
    out = torch.empty(total * width, dtype=torch.bfloat16, device=x.device)
    bm = 16
    _conv_qkv_kernel[(starts.numel() - 1, triton.cdiv(longest, bm), 2 * heads_k + heads_v)](
        x, weight, conv_states, slots, warm, starts, out, total, x.stride(0), weight.stride(0), conv_states.stride(0),
        conv_states.stride(1), HK=heads_k, HV=heads_v, D=dim, TAPS=taps, BM=bm, num_warps=4)
    qk = total * heads_k * dim
    return (out[:qk].view(1, total, heads_k, dim), out[qk:2 * qk].view(1, total, heads_k, dim),
            out[2 * qk:].view(1, total, heads_v, dim))


@triton.jit(do_not_specialize=["stride_ab"])
def _gates_kernel(a_ptr, b_ptr, rate_ptr, bias_ptr, chunks_ptr, starts_ptr, g_ptr, beta_ptr, stride_ab, H: tl.constexpr,
                  PAD: tl.constexpr, CHUNK: tl.constexpr):
    at = tl.program_id(0)
    seq = tl.load(chunks_ptr + 2 * at)
    start = tl.load(starts_ptr + seq).to(tl.int64)
    t = tl.load(chunks_ptr + 2 * at + 1).to(tl.int64) * CHUNK + tl.arange(0, CHUNK)
    h = tl.arange(0, PAD)
    keep = (t < tl.load(starts_ptr + seq + 1).to(tl.int64) - start)[:, None] & (h < H)[None, :]
    row = (start + t)[:, None]
    x = tl.load(a_ptr + row * stride_ab + h[None, :], mask=keep, other=0.0).to(tl.float32) \
        + tl.load(bias_ptr + h, mask=h < H, other=0.0)[None, :]
    soft = tl.where(x <= 20.0, libdevice.log1p(tl.exp(tl.minimum(x, 20.0))), x)
    g = -tl.exp(tl.load(rate_ptr + h, mask=h < H, other=0.0))[None, :] * soft
    tl.store(g_ptr + row * H + h[None, :], tl.cumsum(tl.where(keep, g, 0.0), axis=0), mask=keep)
    beta = tl.sigmoid(tl.load(b_ptr + row * stride_ab + h[None, :], mask=keep, other=0.0).to(tl.float32))
    tl.store(beta_ptr + row * H + h[None, :], beta.to(tl.bfloat16).to(tl.float32), mask=keep)


def gates(a: torch.Tensor, b: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor, starts: torch.Tensor,
          chunks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``a``, ``b`` [total, heads] bf16 logits of one projection, ``chunks`` [n, 2] (request, chunk of it): the log decay summed
    from its chunk's first token on and beta, both [1, total, heads] fp32."""
    total, heads = a.shape
    assert a.stride() == b.stride() and a.stride(1) == 1 and a_log.dtype is dt_bias.dtype is torch.float32
    g, beta = torch.empty((2, 1, total, heads), dtype=torch.float32, device=a.device)
    _gates_kernel[(chunks.shape[0],)](a, b, a_log, dt_bias, chunks, starts, g, beta, a.stride(0), H=heads,
                                      PAD=triton.next_power_of_2(heads), CHUNK=CHUNK, num_warps=4)
    return g, beta
