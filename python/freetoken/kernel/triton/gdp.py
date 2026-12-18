"""Mistral 5 Nano GDP (Gated DeltaProduct) kernels.

One Triton launch runs all ``NHH`` Householder delta steps of each token against the
FP32 ``[slots, H, V, K]`` state pool slot: ``gdp_recurrent`` for one decode row per
request, and ``gdp_chunk_prefill`` for varlen prefill sequences (tokens looped in
order inside the launch). The FLA chunked kernel was tried with xNHH expansion and
rejected for now: short prompts triggered illegal memory accesses on ROCm and its
bf16 intra-chunk matmuls lost precision against the fp32 reference.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["scale"])
def gdp_recurrent_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    state,
    indices,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_k_hh,
    stride_v_t,
    stride_v_h,
    stride_v_hh,
    stride_g_t,
    stride_b_t,
    stride_b_h,
    stride_b_hh,
    stride_s_slot,
    stride_s_h,
    stride_s_v,
    stride_s_k,
    H: tl.constexpr,
    NHH: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    scale,
):
    i_v = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_n = i_bh // H
    i_h = i_bh % H

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    idx = tl.load(indices + i_n).to(tl.int64)
    p_s = (
        state
        + idx * stride_s_slot
        + i_h * stride_s_h
        + o_v[None, :] * stride_s_v
        + o_k[:, None] * stride_s_k
    )
    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if idx >= 0:
        b_h = tl.load(p_s, mask=mask_h, other=0.0).to(tl.float32)

    p_q = q + i_n * stride_q_t + i_h * stride_q_h + o_k
    b_q = tl.load(p_q, mask=mask_k, other=0.0).to(tl.float32)
    b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
    b_q = b_q * scale

    b_g = tl.load(g + i_n * stride_g_t + i_h).to(tl.float32)
    b_h = b_h * tl.exp(b_g)

    p_k = k + i_n * stride_k_t + i_h * stride_k_h + o_k
    p_v = v + i_n * stride_v_t + i_h * stride_v_h + o_v
    p_b = beta + i_n * stride_b_t + i_h * stride_b_h
    for _ in range(0, NHH):
        b_k = tl.load(p_k, mask=mask_k, other=0.0).to(tl.float32)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_v = tl.load(p_v, mask=mask_v, other=0.0).to(tl.float32)
        b_beta = tl.load(p_b).to(tl.float32)
        b_pred = tl.sum(b_h * b_k[:, None], 0)
        b_delta = b_beta * (b_v - b_pred)
        b_h = b_h + b_k[:, None] * b_delta[None, :]
        p_k += stride_k_hh
        p_v += stride_v_hh
        p_b += stride_b_hh

    b_o = tl.sum(b_h * b_q[:, None], 0)
    p_o = o + (i_n * H + i_h) * V + o_v
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

    if idx >= 0:
        tl.store(p_s, b_h.to(p_s.dtype.element_ty), mask=mask_h)


@triton.jit(do_not_specialize=["scale"])
def gdp_prefill_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    state,
    indices,
    cu_seqlens,
    snap_state,
    snap_dst,
    snap_pos,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_k_hh,
    stride_v_t,
    stride_v_h,
    stride_v_hh,
    stride_g_t,
    stride_b_t,
    stride_b_h,
    stride_b_hh,
    stride_s_slot,
    stride_s_h,
    stride_s_v,
    stride_s_k,
    H: tl.constexpr,
    NHH: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    scale,
):
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    i_n = i_nh // H
    i_h = i_nh % H

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = (eos - bos).to(tl.int32)

    idx = tl.load(indices + i_n).to(tl.int64)
    p_s = (
        state
        + idx * stride_s_slot
        + i_h * stride_s_h
        + o_v[None, :] * stride_s_v
        + o_k[:, None] * stride_s_k
    )
    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if idx >= 0:
        b_h = tl.load(p_s, mask=mask_h, other=0.0).to(tl.float32)

    snap_i = tl.load(snap_dst + i_n).to(tl.int64)
    snap_t = tl.load(snap_pos + i_n).to(tl.int32)
    p_snap = (
        snap_state
        + snap_i * stride_s_slot
        + i_h * stride_s_h
        + o_v[None, :] * stride_s_v
        + o_k[:, None] * stride_s_k
    )

    p_q = q + bos * stride_q_t + i_h * stride_q_h + o_k
    p_k_base = k + bos * stride_k_t + i_h * stride_k_h + o_k
    p_v_base = v + bos * stride_v_t + i_h * stride_v_h + o_v
    p_g = g + bos * stride_g_t + i_h
    p_b_base = beta + bos * stride_b_t + i_h * stride_b_h
    p_o = o + (bos * H + i_h) * V + o_v

    for t in range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0.0).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_q = b_q * scale
        b_g = tl.load(p_g).to(tl.float32)
        b_h = b_h * tl.exp(b_g)

        p_k = p_k_base
        p_v = p_v_base
        p_b = p_b_base
        for _ in range(0, NHH):
            b_k = tl.load(p_k, mask=mask_k, other=0.0).to(tl.float32)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_v = tl.load(p_v, mask=mask_v, other=0.0).to(tl.float32)
            b_beta = tl.load(p_b).to(tl.float32)
            b_pred = tl.sum(b_h * b_k[:, None], 0)
            b_delta = b_beta * (b_v - b_pred)
            b_h = b_h + b_k[:, None] * b_delta[None, :]
            p_k += stride_k_hh
            p_v += stride_v_hh
            p_b += stride_b_hh

        if HAS_TRACK:
            if snap_i >= 0 and (t + 1) == snap_t:
                tl.store(p_snap, b_h.to(p_snap.dtype.element_ty), mask=mask_h)

        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        p_q += stride_q_t
        p_k_base += stride_k_t
        p_v_base += stride_v_t
        p_g += stride_g_t
        p_b_base += stride_b_t
        p_o += H * V

    if idx >= 0:
        tl.store(p_s, b_h.to(p_s.dtype.element_ty), mask=mask_h)


def gdp_recurrent(
    q: torch.Tensor,       # [B, H, K] bf16
    k: torch.Tensor,       # [B, H, NHH, K] bf16
    v: torch.Tensor,       # [B, H, NHH, V] bf16
    g: torch.Tensor,       # [B, H] fp32 log decay
    beta: torch.Tensor,    # [B, H, NHH] fp32 update strength
    state_source: torch.Tensor,  # [slots, H, V, K] fp32, updated in place
    indices: torch.Tensor,       # [B] int32 slot id per row (<0 skips)
    *,
    scale: float,
    bv: int | None = None,       # V tile per program (default 32: 48 programs per layer at 24 heads)
    num_warps: int | None = None,  # default 1
) -> torch.Tensor:
    """One decode token per row: decay once, NHH Householder delta steps, q read last.

    Returns the core output ``[B, H, V]`` in ``q``'s dtype (bf16), matching the
    reference's bf16 round-trip before the gated RMSNorm.
    """
    B, H, K = q.shape
    NHH = k.shape[2]
    V = v.shape[-1]
    assert k.shape == (B, H, NHH, K) and v.shape == (B, H, NHH, V)
    assert g.shape == (B, H) and beta.shape == (B, H, NHH)
    assert state_source.shape[1:] == (H, V, K)
    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), 32) if bv is None else int(bv)
    assert BV > 0 and BV & (BV - 1) == 0, f"BV must be a power of two, got {BV}"
    warps = 1 if num_warps is None else int(num_warps)
    assert triton.cdiv(K, BK) == 1, "gdp_recurrent supports K <= 256"
    indices = indices.contiguous()
    o = torch.empty((B, H, V), dtype=q.dtype, device=q.device)
    grid = (triton.cdiv(V, BV), B * H)
    gdp_recurrent_kernel[grid](
        q, k, v, g, beta, o, state_source, indices,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        g.stride(0),
        beta.stride(0), beta.stride(1), beta.stride(2),
        state_source.stride(0), state_source.stride(1),
        state_source.stride(2), state_source.stride(3),
        H=H, NHH=NHH, K=K, V=V, BK=BK, BV=BV, scale=scale,
        num_warps=warps,
    )
    return o


def gdp_chunk_prefill(
    q: torch.Tensor,       # [total, H, K] bf16
    k: torch.Tensor,       # [total, H, NHH, K] bf16
    v: torch.Tensor,       # [total, H, NHH, V] bf16
    g: torch.Tensor,       # [total, H] fp32 log decay
    beta: torch.Tensor,    # [total, H, NHH] fp32 update strength
    state_source: torch.Tensor,  # [slots, H, V, K] fp32, updated in place
    indices: torch.Tensor,       # [num_seqs] int32 slot id per sequence
    cu_seqlens: torch.Tensor,    # [num_seqs + 1] int32/int64 token offsets
    *,
    scale: float,
    snap_state: torch.Tensor | None = None,  # [rows, H, V, K] fp32 snapshot target
    snap_dst: torch.Tensor | None = None,    # [num_seqs] int32 row (<0 = none)
    snap_pos: torch.Tensor | None = None,    # [num_seqs] int32 local token count to snapshot at
    bv: int | None = None,                    # V tile per program (default 32: 48 programs per layer)
    num_warps: int | None = None,             # default 1
) -> torch.Tensor:
    """Varlen exact recurrent prefill: one launch, each sequence's tokens in order.

    With ``snap_state``/``snap_dst``/``snap_pos`` the kernel also copies a sequence's
    state after ``snap_pos[i]`` tokens into ``snap_state[snap_dst[i]]`` (hybrid-radix
    prefix snapshot at a 64-token boundary), on the same launch.
    """
    total, H, K = q.shape
    NHH = k.shape[2]
    V = v.shape[-1]
    assert k.shape == (total, H, NHH, K) and v.shape == (total, H, NHH, V)
    assert g.shape == (total, H) and beta.shape == (total, H, NHH)
    assert state_source.shape[1:] == (H, V, K)
    BK = triton.next_power_of_2(K)
    # 8 V columns a program: 8*24 = 192 programs a 24-head layer on 96 CUs instead of 48 at BV 32;
    # 1.4-1.9x faster on a 7900 XTX at an 8192-token chunk, the same outputs and states bit-for-bit.
    BV = min(triton.next_power_of_2(V), 8) if bv is None else int(bv)
    assert BV > 0 and BV & (BV - 1) == 0, f"BV must be a power of two, got {BV}"
    warps = 1 if num_warps is None else int(num_warps)
    assert triton.cdiv(K, BK) == 1, "gdp_chunk_prefill supports K <= 256"
    indices = indices.contiguous()
    cu_seqlens = cu_seqlens.contiguous()
    num_seqs = indices.numel()
    has_track = snap_state is not None and snap_dst is not None and snap_pos is not None
    if has_track:
        assert snap_state.shape[1:] == (H, V, K), snap_state.shape
        assert snap_dst.shape == (num_seqs,) and snap_pos.shape == (num_seqs,)
        assert snap_state.stride()[1:] == state_source.stride()[1:], (
            snap_state.stride(), state_source.stride()
        )
        snap_dst = snap_dst.contiguous()
        snap_pos = snap_pos.contiguous()
    else:
        snap_state = state_source
        snap_dst = indices
        snap_pos = indices
    o = torch.empty((total, H, V), dtype=q.dtype, device=q.device)
    grid = (triton.cdiv(V, BV), num_seqs * H)
    gdp_prefill_kernel[grid](
        q, k, v, g, beta, o, state_source, indices, cu_seqlens,
        snap_state, snap_dst, snap_pos,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        g.stride(0),
        beta.stride(0), beta.stride(1), beta.stride(2),
        state_source.stride(0), state_source.stride(1),
        state_source.stride(2), state_source.stride(3),
        H=H, NHH=NHH, K=K, V=V, BK=BK, BV=BV, HAS_TRACK=has_track,
        scale=scale,
        num_warps=warps,
    )
    return o




@triton.jit(do_not_specialize=["scale"])
def gdp_verify_kernel(
    q, k, v, g, beta, o, state, indices,
    stash_k, stash_v, stash_g, stash_beta,
    stride_q_t, stride_q_h,
    stride_k_t, stride_k_h, stride_k_hh,
    stride_v_t, stride_v_h, stride_v_hh,
    stride_g_t, stride_b_t, stride_b_h, stride_b_hh,
    stride_s_slot, stride_s_h, stride_s_v, stride_s_k,
    stride_sk_b, stride_sk_t, stride_sk_h, stride_sk_hh,
    stride_sv_b, stride_sv_t, stride_sv_h, stride_sv_hh,
    stride_sg_b, stride_sg_t, stride_sg_h,
    stride_sb_b, stride_sb_t, stride_sb_h, stride_sb_hh,
    H: tl.constexpr, NHH: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr, ROWS: tl.constexpr, scale,
):
    """Verify rows (ROWS per request, request-major): read the live state, write all rows' outputs and stash
    each row's raw k/v/g/beta for commit; the live state is left untouched (gdp_state_replay writes it)."""
    i_v = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_n = i_bh // H
    i_h = i_bh % H

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    idx = tl.load(indices + i_n).to(tl.int64)
    p_s = (
        state
        + idx * stride_s_slot
        + i_h * stride_s_h
        + o_v[None, :] * stride_s_v
        + o_k[:, None] * stride_s_k
    )
    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if idx >= 0:
        b_h = tl.load(p_s, mask=mask_h, other=0.0).to(tl.float32)

    p_g = stash_g + i_n * stride_sg_b + i_h * stride_sg_h
    p_b = stash_beta + i_n * stride_sb_b + i_h * stride_sb_h
    p_sk = stash_k + i_n * stride_sk_b + i_h * stride_sk_h + o_k
    p_sv = stash_v + i_n * stride_sv_b + i_h * stride_sv_h + o_v
    row = i_n * ROWS
    for t in range(0, ROWS):
        r = row + t
        b_q = tl.load(q + r * stride_q_t + i_h * stride_q_h + o_k, mask=mask_k, other=0.0).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_q = b_q * scale
        b_g = tl.load(g + r * stride_g_t + i_h).to(tl.float32)
        tl.store(p_g, b_g)
        b_h = b_h * tl.exp(b_g)

        p_k = k + r * stride_k_t + i_h * stride_k_h + o_k
        p_v = v + r * stride_v_t + i_h * stride_v_h + o_v
        p_beta = beta + r * stride_b_t + i_h * stride_b_h
        for hh in range(0, NHH):
            raw_k = tl.load(p_k, mask=mask_k, other=0.0)
            tl.store(p_sk + hh * stride_sk_hh, raw_k, mask=mask_k)
            b_k = raw_k.to(tl.float32)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            raw_v = tl.load(p_v, mask=mask_v, other=0.0)
            tl.store(p_sv + hh * stride_sv_hh, raw_v, mask=mask_v)
            b_v = raw_v.to(tl.float32)
            b_beta = tl.load(p_beta).to(tl.float32)
            tl.store(p_b + hh * stride_sb_hh, b_beta)
            b_pred = tl.sum(b_h * b_k[:, None], 0)
            b_delta = b_beta * (b_v - b_pred)
            b_h = b_h + b_k[:, None] * b_delta[None, :]
            p_k += stride_k_hh
            p_v += stride_v_hh
            p_beta += stride_b_hh

        b_o = tl.sum(b_h * b_q[:, None], 0)
        p_o = o + (r * H + i_h) * V + o_v
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
        p_sk += stride_sk_t
        p_sv += stride_sv_t
        p_g += stride_sg_t
        p_b += stride_sb_t


def gdp_verify(
    q: torch.Tensor,       # [bs * rows_per_req, H, K] bf16 (request-major)
    k: torch.Tensor,       # [total, H, NHH, K] bf16
    v: torch.Tensor,       # [total, H, NHH, V] bf16
    g: torch.Tensor,       # [total, H] fp32 log decay
    beta: torch.Tensor,    # [total, H, NHH] fp32 update strength
    state_source: torch.Tensor,  # [slots, H, V, K] fp32, read only
    indices: torch.Tensor,       # [bs] int32 slot id per request (<0 skips)
    stash: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],  # k [max_bs, steps, ...], ...
    *,
    scale: float,
    rows_per_req: int,
    bv: int | None = None,
    num_warps: int | None = None,
) -> torch.Tensor:
    """Speculative-verify GDP forward: ``rows_per_req`` tokens a request from the live state, outputs and
    raw k/v/g/beta stashed for ``gdp_state_replay``; the live state is not written."""
    total, H, K = q.shape
    NHH = k.shape[2]
    V = v.shape[-1]
    bs, rpr = total // rows_per_req, int(rows_per_req)
    assert bs * rpr == total and rpr > 0
    assert k.shape == (total, H, NHH, K) and v.shape == (total, H, NHH, V)
    assert g.shape == (total, H) and beta.shape == (total, H, NHH)
    assert state_source.shape[1:] == (H, V, K)
    stash_k, stash_v, stash_g, stash_beta = stash
    assert stash_k.shape[0] >= bs and stash_k.shape[1] == rpr
    assert stash_k.shape[2:] == (H, NHH, K) and stash_v.shape[2:] == (H, NHH, V)
    assert stash_g.shape[2:] == (H,) and stash_beta.shape[2:] == (H, NHH)
    assert stash_k.dtype == stash_v.dtype == q.dtype
    assert indices.numel() == bs and indices.is_contiguous()
    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), 32) if bv is None else int(bv)
    assert BV > 0 and BV & (BV - 1) == 0
    warps = 1 if num_warps is None else int(num_warps)
    assert triton.cdiv(K, BK) == 1, "gdp_verify supports K <= 256"
    o = torch.empty((total, H, V), dtype=q.dtype, device=q.device)
    grid = (triton.cdiv(V, BV), bs * H)
    gdp_verify_kernel[grid](
        q, k, v, g, beta, o, state_source, indices,
        stash_k, stash_v, stash_g, stash_beta,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        g.stride(0), beta.stride(0), beta.stride(1), beta.stride(2),
        state_source.stride(0), state_source.stride(1), state_source.stride(2), state_source.stride(3),
        stash_k.stride(0), stash_k.stride(1), stash_k.stride(2), stash_k.stride(3),
        stash_v.stride(0), stash_v.stride(1), stash_v.stride(2), stash_v.stride(3),
        stash_g.stride(0), stash_g.stride(1), stash_g.stride(2),
        stash_beta.stride(0), stash_beta.stride(1), stash_beta.stride(2), stash_beta.stride(3),
        H=H, NHH=NHH, K=K, V=V, BK=BK, BV=BV, ROWS=rpr, scale=scale,
        num_warps=warps,
    )
    return o


@triton.jit(do_not_specialize=["scale"])
def gdp_state_replay_kernel(
    state, stash_k, stash_v, stash_g, stash_beta, meta, R,
    stride_s_l, stride_s_slot, stride_s_h, stride_s_v, stride_s_k,
    stride_sk_l, stride_sk_b, stride_sk_t, stride_sk_h, stride_sk_hh,
    stride_sv_l, stride_sv_b, stride_sv_t, stride_sv_h, stride_sv_hh,
    stride_sg_l, stride_sg_b, stride_sg_t, stride_sg_h,
    stride_sb_l, stride_sb_b, stride_sb_t, stride_sb_h, stride_sb_hh,
    L: tl.constexpr, H: tl.constexpr, NHH: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr, STEPS: tl.constexpr, scale,
):
    """Advance live GDP states over each committed request's first n stashed verify rows, all layers in one
    launch; the update is gdp_verify's op for op (same tile and warp count)."""
    i_v = tl.program_id(0)
    i_r = tl.program_id(1)
    i_x = tl.program_id(2)
    i_l = i_x // H
    i_h = i_x % H

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    row = tl.load(meta + i_r).to(tl.int64)
    slot = tl.load(meta + R + i_r).to(tl.int64)
    n = tl.load(meta + 2 * R + i_r)
    p_s = (
        state
        + i_l * stride_s_l
        + slot * stride_s_slot
        + i_h * stride_s_h
        + o_v[None, :] * stride_s_v
        + o_k[:, None] * stride_s_k
    )
    if slot >= 0 and n > 0:
        b_h = tl.load(p_s, mask=mask_h, other=0.0).to(tl.float32)
        p_k = stash_k + i_l * stride_sk_l + row * stride_sk_b + i_h * stride_sk_h + o_k
        p_v = stash_v + i_l * stride_sv_l + row * stride_sv_b + i_h * stride_sv_h + o_v
        p_g = stash_g + i_l * stride_sg_l + row * stride_sg_b + i_h * stride_sg_h
        p_beta = stash_beta + i_l * stride_sb_l + row * stride_sb_b + i_h * stride_sb_h
        for t in range(0, n):
            b_g = tl.load(p_g).to(tl.float32)
            b_h = b_h * tl.exp(b_g)
            for hh in range(0, NHH):
                b_k = tl.load(p_k + hh * stride_sk_hh, mask=mask_k, other=0.0).to(tl.float32)
                b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
                b_v = tl.load(p_v + hh * stride_sv_hh, mask=mask_v, other=0.0).to(tl.float32)
                b_beta = tl.load(p_beta + hh * stride_sb_hh).to(tl.float32)
                b_pred = tl.sum(b_h * b_k[:, None], 0)
                b_delta = b_beta * (b_v - b_pred)
                b_h = b_h + b_k[:, None] * b_delta[None, :]
            p_k += stride_sk_t
            p_v += stride_sv_t
            p_g += stride_sg_t
            p_beta += stride_sb_t
        tl.store(p_s, b_h.to(p_s.dtype.element_ty), mask=mask_h)


def gdp_state_replay(
    state: torch.Tensor,  # [L, slots, H, V, K] fp32, updated in place
    stash: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    meta: torch.Tensor,   # [3, R] int32: verify-batch row, live slot (-1 skips), accepted count
    *,
    scale: float,
    bv: int | None = None,
    num_warps: int | None = None,
) -> None:
    """Replay each committed request's accepted verify rows into the live GDP state (all layers, one launch)."""
    stash_k, stash_v, stash_g, stash_beta = stash
    L, slots, H, V, K = state.shape
    _, max_bs, steps = stash_k.shape[:3]
    R = meta.shape[1]
    assert state.is_contiguous() and meta.dtype == torch.int32 and meta.is_contiguous()
    NHH = stash_k.shape[4]
    assert stash_k.shape[:3] == (L, max_bs, steps) and stash_k.shape[3:] == (H, NHH, K)
    assert stash_v.shape[:3] == (L, max_bs, steps) and stash_v.shape[3:] == (H, NHH, V)
    assert stash_g.shape[:3] == (L, max_bs, steps) and stash_g.shape[3:] == (H,)
    assert stash_beta.shape[:3] == (L, max_bs, steps) and stash_beta.shape[3:] == (H, NHH)
    if R == 0:
        return
    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), 32) if bv is None else int(bv)
    warps = 1 if num_warps is None else int(num_warps)
    gdp_state_replay_kernel[(triton.cdiv(V, BV), R, L * H)](
        state, stash_k, stash_v, stash_g, stash_beta, meta, R,
        state.stride(0), state.stride(1), state.stride(2), state.stride(3), state.stride(4),
        stash_k.stride(0), stash_k.stride(1), stash_k.stride(2), stash_k.stride(3), stash_k.stride(4),
        stash_v.stride(0), stash_v.stride(1), stash_v.stride(2), stash_v.stride(3), stash_v.stride(4),
        stash_g.stride(0), stash_g.stride(1), stash_g.stride(2), stash_g.stride(3),
        stash_beta.stride(0), stash_beta.stride(1), stash_beta.stride(2), stash_beta.stride(3), stash_beta.stride(4),
        L=L, H=H, NHH=NHH, K=K, V=V, BK=BK, BV=BV, STEPS=steps, scale=scale,
        num_warps=warps,
    )


__all__ = ["gdp_recurrent", "gdp_chunk_prefill", "gdp_verify", "gdp_state_replay"]
