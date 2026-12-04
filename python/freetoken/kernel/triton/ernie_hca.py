"""ERNIE 5.5 Flash HCA attention in Triton (K1): the 128-token window plus the compressed rows, one launch.

The eager path walks the queries in Python and builds each query's key set with ``torch.cat`` (B6 measured 101-111 ms
per 128-token chunk). This kernel does the same arithmetic per (query, head block): an online-softmax (flash) pass over
the two key sets that query can see -- the compressed rows of its completed 128-token blocks, then the contiguous window
slice -- with the sink folded into the denominator only (SPEC §2.3, §3-3/§4f):

    m = max_j (q.k_j * scale)            # the sink is NOT in the max
    l = sum_j exp(m_j - m) + exp(sink - m)
    o = sum_j exp(m_j - m) k_j / l

Keys are the KV row itself (K == V), bf16, and the row is ``nope | rope`` (512 + 64 at the release's geometry), so the
dots are split the way the DSV4 kernel splits them: a 512-wide tile plus a 64-wide rope tile that continues the same
accumulation. The compressor, the rope, VHA and the grouped ``wo_a`` stay where they are for now -- this closes the part
that the Python loop made expensive.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _hca_attention_kernel(
    q_ptr, keys_ptr, cmp_ptr, o_ptr, sink_ptr, vis_ptr, wstart_ptr, wlen_ptr,
    H,
    scale,
    stride_qh, stride_qd,
    stride_oh, stride_od,
    stride_kd,
    stride_cd,
    D: tl.constexpr,
    ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_WLEN: tl.constexpr,
    RING: tl.constexpr = 0,
):
    pid_m = tl.program_id(0)  # the query (one per program: a query's key set depends on its position)
    pid_h = tl.program_id(1)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H
    NOPE: tl.constexpr = D - ROPE
    offs_d = tl.arange(0, D)
    offs_r = tl.arange(0, ROPE)

    # the full-width tile has the rope channels zeroed (`load_rope_split`'s convention in the DSV4 kernel) so the
    # rope is dotted once, in its own tile that continues this dot's k loop
    q_base = q_ptr + pid_m * H * stride_qh + offs_h[:, None] * stride_qh
    q = tl.load(q_base + offs_d[None, :] * stride_qd, mask=h_mask[:, None] & (offs_d < NOPE)[None, :], other=0.0)
    q_r = tl.load(q_base + (NOPE + offs_r)[None, :] * stride_qd, mask=h_mask[:, None], other=0.0)

    m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, D), dtype=tl.float32)
    acc_r = tl.zeros((BLOCK_H, ROPE), dtype=tl.float32)

    # ---- the compressed rows of the blocks this query's position completes
    n_cmp = tl.load(vis_ptr + pid_m)
    for b in range(0, tl.cdiv(n_cmp, BLOCK_T)):
        rows = b * BLOCK_T + tl.arange(0, BLOCK_T)
        valid = rows < n_cmp
        kv = tl.load(cmp_ptr + rows[:, None] * stride_cd + offs_d[None, :],
                     mask=valid[:, None] & (offs_d < NOPE)[None, :], other=0.0)
        kv_r = tl.load(cmp_ptr + rows[:, None] * stride_cd + (NOPE + offs_r)[None, :], mask=valid[:, None], other=0.0)
        scores = tl.dot(q, tl.trans(kv)) + tl.dot(q_r, tl.trans(kv_r))
        scores = tl.where(valid[None, :], scores * scale, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.where(m_new == -float("inf"), 1.0, tl.exp(m_i - m_new))
        p = tl.where(valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
        acc_r = acc_r * alpha[:, None] + tl.dot(p.to(kv_r.dtype), kv_r)
        m_i = m_new

    # ---- the window slice, `window_start .. window_start + n_win - 1` (a ring in serving: the caller passes the
    # rows oldest-first and its own count; the whole-prefix path's count is `pid_m + 1 - start`)
    start = tl.load(wstart_ptr + pid_m)
    if HAS_WLEN:
        n_win = tl.load(wlen_ptr + pid_m)
    else:
        n_win = pid_m + 1 - start
    for b in range(0, tl.cdiv(n_win, BLOCK_T)):
        rows = start + b * BLOCK_T + tl.arange(0, BLOCK_T)
        valid = rows < start + n_win
        if RING > 0:  # the keys are the cache's ring itself: the same rows in the same order, read where they live
            rows = rows % RING
        kv = tl.load(keys_ptr + rows[:, None] * stride_kd + offs_d[None, :],
                     mask=valid[:, None] & (offs_d < NOPE)[None, :], other=0.0)
        kv_r = tl.load(keys_ptr + rows[:, None] * stride_kd + (NOPE + offs_r)[None, :], mask=valid[:, None], other=0.0)
        scores = tl.dot(q, tl.trans(kv)) + tl.dot(q_r, tl.trans(kv_r))
        scores = tl.where(valid[None, :], scores * scale, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.where(m_new == -float("inf"), 1.0, tl.exp(m_i - m_new))
        p = tl.where(valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
        acc_r = acc_r * alpha[:, None] + tl.dot(p.to(kv_r.dtype), kv_r)
        m_i = m_new

    # the sink is a virtual key of value 0: it grows the denominator, never the max (SPEC §4e-1)
    sink = tl.load(sink_ptr + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    l_i = l_i + tl.exp(sink - m_i)
    o = acc / l_i[:, None]
    o_r = acc_r / l_i[:, None]

    o_base = o_ptr + pid_m * H * stride_oh + offs_h[:, None] * stride_oh
    tl.store(o_base + offs_d[None, :] * stride_od, o.to(o_ptr.dtype.element_ty),
             mask=h_mask[:, None] & (offs_d < NOPE)[None, :])
    tl.store(o_base + (NOPE + offs_r)[None, :] * stride_od, o_r.to(o_ptr.dtype.element_ty), mask=h_mask[:, None])


def hca_attention(
    q: torch.Tensor,
    keys: torch.Tensor,
    compressed: torch.Tensor,
    visible: torch.Tensor,
    window_start: torch.Tensor,
    sink: torch.Tensor,
    *,
    rope: int = 64,
    block_h: int = 16,
    block_t: int = 32,
    out_dtype: torch.dtype = torch.float32,
    window_len: torch.Tensor | None = None,
) -> torch.Tensor:
    """``o[t, h] = attention over compressed[:visible[t]] ++ keys[window_start[t]:window_start[t]+window_len[t]]``.

    ``q`` is ``[T, H, D]``, ``keys`` ``[T', D]`` (the per-token KV rows: the whole prefix, or a cached step's window
    rows), ``compressed`` ``[C, D]`` (the pooled rows), ``visible[t]`` the number of completed blocks at ``t`` and
    ``window_start[t]`` the first window row of ``t``; ``sink`` is ``[H]`` fp32 and the scale is the caller's
    (``D**-0.5`` at the release's geometry). ``window_len`` is the count of window rows (default ``t + 1 - start``,
    which is the whole-prefix layout); a cached decode passes its ring's row count. The output is ``[T, H, D]`` in
    ``out_dtype``; the accumulator is fp32 whatever the dtype.
    """
    t, h, d = q.shape
    assert q.dtype == keys.dtype == compressed.dtype and q.dtype in (torch.bfloat16, torch.float16), q.dtype
    assert d == keys.shape[1] == compressed.shape[1]
    assert rope > 0 and d > rope and (d & (d - 1)) == 0 and (rope & (rope - 1)) == 0, (d, rope)
    device = q.device
    visible, window_start = visible.to(device=device, dtype=torch.int32).contiguous(), \
        window_start.to(device=device, dtype=torch.int32).contiguous()
    sink = sink.to(device=device, dtype=torch.float32).contiguous()
    has_wlen = window_len is not None
    wlen = (window_len.to(device=device, dtype=torch.int32).contiguous() if has_wlen
            else torch.empty(0, dtype=torch.int32, device=device))
    out = torch.empty((t, h, d), dtype=out_dtype, device=device)
    grid = (t, triton.cdiv(h, block_h))
    _hca_attention_kernel[grid](
        q.contiguous(), keys.contiguous(), compressed.contiguous(), out, sink,
        visible, window_start, wlen,
        h,
        float(d**-0.5),
        q.stride(1), q.stride(2),
        out.stride(1), out.stride(2),
        keys.stride(0),
        compressed.stride(0),
        D=d,
        ROPE=rope,
        BLOCK_H=block_h,
        BLOCK_T=block_t,
        HAS_WLEN=has_wlen,
        num_warps=8,
        num_stages=2,
    )
    return out


@triton.jit
def _hca_store_kernel(
    kv_ptr, skv_ptr, gate_ptr, ape_ptr, rows_ptr, state_ptr, p_ptr,
    D, stride_rows, stride_state, stride_ape,
    BLOCK: tl.constexpr,
):
    """One decode row into the ring and the compressor's state: ``rows[slot] = kv``, ``state[slot] = kv_c | gate + ape``."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < D
    slot = tl.load(p_ptr + 4)
    ape_slot = tl.load(p_ptr + 5)
    kv = tl.load(kv_ptr + offs, mask=mask, other=0.0)
    tl.store(rows_ptr + slot * stride_rows + offs, kv.to(rows_ptr.dtype.element_ty), mask=mask)
    skv = tl.load(skv_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(state_ptr + slot * stride_state + offs, skv, mask=mask)
    gate = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ape = tl.load(ape_ptr + ape_slot * stride_ape + offs, mask=mask, other=0.0).to(tl.float32)
    # the sum is the activation dtype's (the torch form adds two bf16 rows), then widened into the fp32 state
    score = (gate + ape).to(gate_ptr.dtype.element_ty).to(tl.float32)
    tl.store(state_ptr + slot * stride_state + D + offs, score, mask=mask)


# ``params`` below is a decode step's position integers, int32, written once a step by the host
# (models/ernie55/hca.step_params): [pos, completed blocks, the window's first ring slot, its row count, the row's
# ring slot, its APE slot].


def hca_store(kv_row: torch.Tensor, state_kv: torch.Tensor, gate: torch.Tensor, ape: torch.Tensor,
              rows: torch.Tensor, state: torch.Tensor, params: torch.Tensor) -> None:
    """The decode row's cache write in one launch (``HcaKVCache.append(pool=False)`` and the APE add before it)."""
    d = int(rows.shape[1])
    assert kv_row.numel() == d and state_kv.numel() == d and gate.numel() == d and state.shape[1] == 2 * d
    assert state.dtype == torch.float32 and params.dtype == torch.int32 and ape.shape[1] == d
    block = 512
    _hca_store_kernel[(triton.cdiv(d, block),)](
        kv_row, state_kv, gate, ape, rows, state, params, d, rows.stride(0), state.stride(0), ape.stride(0),
        BLOCK=block, num_warps=4,
    )


def hca_attention_ring(q: torch.Tensor, rows: torch.Tensor, compressed: torch.Tensor, params: torch.Tensor,
                       sink: torch.Tensor, *, rope: int = 64, block_h: int = 16, block_t: int = 16,
                       out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """``hca_attention`` for one decode row, reading the cache's ring in place: the window is the ``params``' slot
    range of ``rows`` (modulo the ring), so no row is gathered or concatenated first. Same keys, same order.

    The tiles are a launch's cost here, not a throughput choice: with 32-row key tiles (8 warps, 2 stages) this
    kernel pays ~140 us a launch before reading a key (measured with empty key sets: 152 us of wall for 13 us of
    kernel), 240 us for a 128 + 128 row step; with 16-row tiles, 4 warps and 1 stage the same step is 58 us."""
    t, h, d = q.shape
    assert t == 1 and q.dtype == rows.dtype == compressed.dtype and params.dtype == torch.int32
    assert q.is_contiguous() and rows.is_contiguous() and compressed.is_contiguous()
    out = torch.empty((1, h, d), dtype=out_dtype, device=q.device)
    _hca_attention_kernel[(1, triton.cdiv(h, block_h))](
        q, rows, compressed, out, sink, params[1:], params[2:], params[3:],
        h, float(d**-0.5), q.stride(1), q.stride(2), out.stride(1), out.stride(2), rows.stride(0),
        compressed.stride(0),
        D=d, ROPE=rope, BLOCK_H=block_h, BLOCK_T=block_t, HAS_WLEN=True, RING=int(rows.shape[0]),
        num_warps=4, num_stages=1,
    )
    return out


# ---- one decode row over many keys, in parallel: partial softmaxes a key chunk, then one merge
#
# The kernels above walk a query's keys tile after tile in one program a head block, so a step's cost follows the
# key count: 58 us at 256 rows, ~450 us at the 2,176 rows a 262k-token context (or a DSA layer's selection) reads.
# Here each key chunk is its own program -- it leaves its running maximum, its sum and its weighted value sum -- and a
# merge kernel combines the chunks' partials exactly as the online softmax combines tiles (a rescale by the
# difference of the maxima). Same arithmetic regrouped: the result moves at the fp32 rounding of the sums.
@triton.jit
def _hca_part_kernel(
    q_ptr, keys_ptr, p_ptr, m_ptr, l_ptr, acc_ptr,
    H, scale, stride_qh, stride_kd, N_OFF, START_OFF, P0,
    D: tl.constexpr, ROPE: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_T: tl.constexpr, TILES: tl.constexpr,
    RING: tl.constexpr, ACC: tl.constexpr = 2,
):
    pid_h = tl.program_id(0)
    chunk = tl.program_id(1)
    n = tl.load(p_ptr + N_OFF)
    base = chunk * (TILES * BLOCK_T)
    if base < n:
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = offs_h < H
        NOPE: tl.constexpr = D - ROPE
        offs_d = tl.arange(0, D)
        offs_r = tl.arange(0, ROPE)
        q_base = q_ptr + offs_h[:, None] * stride_qh
        q = tl.load(q_base + offs_d[None, :], mask=h_mask[:, None] & (offs_d < NOPE)[None, :], other=0.0)
        q_r = tl.load(q_base + (NOPE + offs_r)[None, :], mask=h_mask[:, None], other=0.0)
        m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, D), dtype=tl.float32)
        acc_r = tl.zeros((BLOCK_H, ROPE), dtype=tl.float32)
        start = 0
        if RING > 0:
            start = tl.load(p_ptr + START_OFF)
        for b in range(0, tl.cdiv(tl.minimum(n - base, TILES * BLOCK_T), BLOCK_T)):
            idx = base + b * BLOCK_T + tl.arange(0, BLOCK_T)
            valid = idx < n
            rows = idx
            if RING > 0:
                rows = (start + idx) % RING
            kv = tl.load(keys_ptr + rows[:, None] * stride_kd + offs_d[None, :],
                         mask=valid[:, None] & (offs_d < NOPE)[None, :], other=0.0)
            kv_r = tl.load(keys_ptr + rows[:, None] * stride_kd + (NOPE + offs_r)[None, :], mask=valid[:, None], other=0.0)
            scores = tl.dot(q, tl.trans(kv)) + tl.dot(q_r, tl.trans(kv_r))
            scores = tl.where(valid[None, :], scores * scale, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            alpha = tl.where(m_new == -float("inf"), 1.0, tl.exp(m_i - m_new))
            p = tl.where(valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            # the weights stay fp32 here: rounding them to the keys' bf16 (as the sequential kernels do, for a
            # half-precision dot) is that kernel's whole error against exact arithmetic, ~1.5e-3 of the output
            # (ACC 0). ACC 2 keeps the half-precision dot and adds the weights' rounding remainder as a second one.
            if ACC == 1:
                acc = acc * alpha[:, None] + tl.dot(p, kv.to(tl.float32))
                acc_r = acc_r * alpha[:, None] + tl.dot(p, kv_r.to(tl.float32))
            else:
                hi = p.to(kv.dtype)
                acc = acc * alpha[:, None] + tl.dot(hi, kv)
                acc_r = acc_r * alpha[:, None] + tl.dot(hi, kv_r)
                if ACC == 2:
                    lo = (p - hi.to(tl.float32)).to(kv.dtype)
                    acc += tl.dot(lo, kv)
                    acc_r += tl.dot(lo, kv_r)
            m_i = m_new
        part = (P0 + chunk) * H + offs_h
        tl.store(m_ptr + part, m_i, mask=h_mask)
        tl.store(l_ptr + part, l_i, mask=h_mask)
        tl.store(acc_ptr + part[:, None] * D + offs_d[None, :], acc, mask=h_mask[:, None] & (offs_d < NOPE)[None, :])
        tl.store(acc_ptr + part[:, None] * D + (NOPE + offs_r)[None, :], acc_r, mask=h_mask[:, None])


@triton.jit
def _attn_merge_kernel(
    m_ptr, l_ptr, acc_ptr, sink_ptr, p_ptr, o_ptr,
    H, NA_OFF, NB_OFF, PB,
    W: tl.constexpr, BLOCK_H: tl.constexpr, BW: tl.constexpr, CHUNK: tl.constexpr,
):
    """``o[h] = sum_p acc[p, h] e^(m[p, h] - M) / (sum_p l[p, h] e^(m[p, h] - M) + e^(sink[h] - M))`` over the chunks that
    hold rows: the first ``cdiv(nA, CHUNK)`` partials and the ``cdiv(nB, CHUNK)`` from ``PB`` on."""
    offs_h = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H
    offs_w = tl.program_id(1) * BW + tl.arange(0, BW)
    na = tl.cdiv(tl.load(p_ptr + NA_OFF), CHUNK)
    nb = tl.cdiv(tl.load(p_ptr + NB_OFF), CHUNK)
    m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, BW), dtype=tl.float32)
    for i in range(0, na + nb):
        part = tl.where(i < na, i, PB + i - na) * H + offs_h
        m = tl.load(m_ptr + part, mask=h_mask, other=-float("inf"))
        m_new = tl.maximum(m_i, m)
        alpha = tl.where(m_new == -float("inf"), 1.0, tl.exp(m_i - m_new))
        beta = tl.where(m_new == -float("inf"), 0.0, tl.exp(m - m_new))
        l_i = l_i * alpha + tl.load(l_ptr + part, mask=h_mask, other=0.0) * beta
        acc = acc * alpha[:, None] + tl.load(acc_ptr + part[:, None] * W + offs_w[None, :], mask=h_mask[:, None],
                                             other=0.0) * beta[:, None]
        m_i = m_new
    sink = tl.load(sink_ptr + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    l_i = l_i + tl.exp(sink - m_i)
    tl.store(o_ptr + offs_h[:, None] * W + offs_w[None, :], (acc / l_i[:, None]).to(o_ptr.dtype.element_ty),
             mask=h_mask[:, None])


def hca_attention_split(q: torch.Tensor, rows: torch.Tensor, compressed: torch.Tensor, params: torch.Tensor,
                        sink: torch.Tensor, *, rope: int = 64, block_h: int = 16, block_t: int = 16, tiles: int = 8,
                        out_dtype: torch.dtype = torch.float32, acc_mode: int = 2, warps: int = 4) -> torch.Tensor:
    """``hca_attention_ring`` with the keys spread over programs: a launch over the compressed rows' chunks, one over
    the window's, one merge. Its cost no longer follows the context's length (the compressed rows are one a block)."""
    t, h, d = q.shape
    assert t == 1 and q.dtype == rows.dtype == compressed.dtype and params.dtype == torch.int32
    assert q.is_contiguous() and rows.is_contiguous() and compressed.is_contiguous()
    chunk = block_t * tiles
    pc, pw = triton.cdiv(int(compressed.shape[0]), chunk), triton.cdiv(int(rows.shape[0]), chunk)
    device = q.device
    m = torch.empty((pc + pw, h), dtype=torch.float32, device=device)
    l = torch.empty((pc + pw, h), dtype=torch.float32, device=device)
    acc = torch.empty((pc + pw, h, d), dtype=torch.float32, device=device)
    out = torch.empty((1, h, d), dtype=out_dtype, device=device)
    heads = triton.cdiv(h, block_h)
    common = dict(D=d, ROPE=rope, BLOCK_H=block_h, BLOCK_T=block_t, TILES=tiles, ACC=acc_mode, num_warps=warps,
                  num_stages=1)
    scale = float(d**-0.5)
    _hca_part_kernel[(heads, pc)](q, compressed, params, m, l, acc, h, scale, q.stride(1), compressed.stride(0),
                                  1, 2, 0, RING=0, **common)
    _hca_part_kernel[(heads, pw)](q, rows, params, m, l, acc, h, scale, q.stride(1), rows.stride(0),
                                  3, 2, pc, RING=int(rows.shape[0]), **common)
    _attn_merge_kernel[(heads, d // 128)](m, l, acc, sink, params, out, h, 1, 3, pc,
                                          W=d, BLOCK_H=block_h, BW=128, CHUNK=chunk, num_warps=4)
    return out


__all__ = ["hca_attention", "hca_attention_ring", "hca_attention_split", "hca_store"]
