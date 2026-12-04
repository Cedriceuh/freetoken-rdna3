"""ERNIE's MLA-DSA attention core in Triton (K4): the indexer's scores and the absorbed window+selected attention.

Two launches replace the layer's 2 s Python loop (B6: 2,009 ms of a 128-token DSA chunk):

* ``indexer_scores`` -- the lightning indexer's ranking input, ``scores[t, s] = sum_h w[t, h] * relu(q_i[t, h] . k_i[s])``
  over the rows older than the window (SPEC §3-14). The ``relu`` sits between the head's dot and its weight, so it is
  not a single matmul.
* ``dsa_attention`` -- the absorbed MLA: the query is ``cat([absorbed, q_pe])`` (512 absorbed channels plus 64 rope
  ones) and every key is the latent row ``kv_c | k_pe`` (512 + 64), so the two halves are dotted as separate
  power-of-two tiles and the sink stays in the denominator only. The value is the row's ``kv_c`` half, so the kernel
  returns the pooled ``[T, H, 512]``; ``v_b``, VHA and the gate follow in torch (0.02 ms in the census).

The rows a query keeps are its selected ones (the indexer's top-k, passed in) followed by its window; the kernel walks
the selection table and then the contiguous window slice, exactly the order the eager loop concatenates them.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _indexer_scores_kernel(
    q_ptr, k_ptr, w_ptr, out_ptr,
    H,
    stride_qt, stride_qh,
    S,
    stride_kt,
    stride_ot,
    BLOCK_S: tl.constexpr,
    D: tl.constexpr,
):
    """``out[t, s] = sum_h w[t, h] * relu(dot(q[t, h], k[s]))`` for every ``s``; the caller masks the window."""
    t = tl.program_id(0)
    s0 = tl.program_id(1) * BLOCK_S
    offs_s = s0 + tl.arange(0, BLOCK_S)
    mask = offs_s < S
    offs_d = tl.arange(0, D)
    k = tl.load(k_ptr + offs_s[:, None] * stride_kt + offs_d[None, :], mask=mask[:, None], other=0.0)  # [BLOCK_S, D]
    scores = tl.zeros((BLOCK_S,), dtype=tl.float32)
    for h in range(0, H):
        q = tl.load(q_ptr + t * stride_qt + h * stride_qh + offs_d)  # [D]
        weight = tl.load(w_ptr + t * H + h).to(tl.float32)
        dot = tl.sum(k.to(tl.float32) * q.to(tl.float32)[None, :], axis=1)
        scores += weight * tl.maximum(dot, 0.0)
    tl.store(out_ptr + t * stride_ot + offs_s, scores.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _dsa_attention_kernel(
    q_ptr, lat_ptr, sel_ptr, cnt_ptr, o_ptr, sink_ptr, wstart_ptr, wlen_ptr,
    H,
    scale,
    stride_qh,
    stride_oh,
    stride_lt,
    stride_selt,
    KV: tl.constexpr,
    ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_WLEN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H
    offs_v = tl.arange(0, KV)
    offs_r = tl.arange(0, ROPE)

    q_base = q_ptr + pid_m * H * stride_qh + offs_h[:, None] * stride_qh
    q_c = tl.load(q_base + offs_v[None, :])  # [BLOCK_H, KV] absorbed nope
    q_r = tl.load(q_base + (KV + offs_r)[None, :])  # [BLOCK_H, ROPE]

    m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, KV), dtype=tl.float32)

    # the selected rows (the indexer's top-k; -1 is masked out)
    n_sel = tl.load(cnt_ptr + pid_m)
    for b in range(0, tl.cdiv(n_sel, BLOCK_T)):
        cols = b * BLOCK_T + tl.arange(0, BLOCK_T)
        rows = tl.load(sel_ptr + pid_m * stride_selt + cols, mask=cols < n_sel, other=-1)
        valid = (cols < n_sel) & (rows >= 0)
        kv = tl.load(lat_ptr + rows[:, None] * stride_lt + offs_v[None, :], mask=valid[:, None], other=0.0)
        kv_r = tl.load(lat_ptr + rows[:, None] * stride_lt + (KV + offs_r)[None, :], mask=valid[:, None], other=0.0)
        scores = tl.where(valid[None, :], (tl.dot(q_c, tl.trans(kv)) + tl.dot(q_r, tl.trans(kv_r))) * scale,
                          -float("inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.where(m_new == -float("inf"), 1.0, tl.exp(m_i - m_new))
        p = tl.where(valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
        m_i = m_new

    # then the window slice (`window_start .. window_start + n_win - 1`; a cached decode passes its own count)
    start = tl.load(wstart_ptr + pid_m)
    if HAS_WLEN:
        n_win = tl.load(wlen_ptr + pid_m)
    else:
        n_win = pid_m + 1 - start
    for b in range(0, tl.cdiv(n_win, BLOCK_T)):
        rows = start + b * BLOCK_T + tl.arange(0, BLOCK_T)
        valid = rows < start + n_win
        kv = tl.load(lat_ptr + rows[:, None] * stride_lt + offs_v[None, :], mask=valid[:, None], other=0.0)
        kv_r = tl.load(lat_ptr + rows[:, None] * stride_lt + (KV + offs_r)[None, :], mask=valid[:, None], other=0.0)
        scores = tl.where(valid[None, :], (tl.dot(q_c, tl.trans(kv)) + tl.dot(q_r, tl.trans(kv_r))) * scale,
                          -float("inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.where(m_new == -float("inf"), 1.0, tl.exp(m_i - m_new))
        p = tl.where(valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(kv.dtype), kv)
        m_i = m_new

    # the sink: a logit in the denominator only (SPEC §4e-1)
    sink = tl.load(sink_ptr + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    l_i = l_i + tl.exp(sink - m_i)
    out = acc / l_i[:, None]
    o_base = o_ptr + pid_m * H * stride_oh + offs_h[:, None] * stride_oh
    tl.store(o_base + offs_v[None, :], out.to(o_ptr.dtype.element_ty), mask=h_mask[:, None])


def indexer_scores(q_i: torch.Tensor, k_i: torch.Tensor, w: torch.Tensor, *, block_s: int = 64) -> torch.Tensor:
    """``scores[t, s]``: the indexer's ranking input for every ``s`` (mask the window out in the caller)."""
    t, heads, dim = q_i.shape
    s = k_i.shape[0]
    out = torch.empty((t, s), dtype=torch.float32, device=q_i.device)
    grid = (t, triton.cdiv(s, block_s))
    _indexer_scores_kernel[grid](
        q_i.contiguous(), k_i.contiguous(), w.contiguous(), out,
        heads, q_i.stride(0), q_i.stride(1), s, k_i.stride(0), out.stride(0),
        BLOCK_S=block_s, D=dim, num_warps=4,
    )
    return out


def dsa_attention(
    query: torch.Tensor,
    latent: torch.Tensor,
    selected: torch.Tensor,
    n_selected: torch.Tensor,
    window_start: torch.Tensor,
    sink: torch.Tensor,
    *,
    scale: float,
    rope: int = 64,
    block_h: int = 16,
    block_t: int = 32,
    out_dtype: torch.dtype = torch.float32,
    window_len: torch.Tensor | None = None,
    launch: tuple[int, int] = (8, 2),
) -> torch.Tensor:
    """The pooled attention output ``[T, H, kv_c]`` over ``selected[t] ++ latent[window(t)]``; ``scale`` is the model's.

    ``window_len`` is the count of window rows (default ``t + 1 - start``, the whole-prefix layout); a cached decode
    passes its ring's row count, and ``window_start`` is then the first absolute row of the window. ``launch`` is
    ``(num_warps, num_stages)``: a one-row step takes 16-row tiles with ``(4, 1)`` -- the 32-row tiles' launch costs
    ~140 us before a key is read (839 -> 450 us for 2,048 selected rows + the window).
    """
    t, h, d = query.shape
    kv = d - rope
    assert kv > 0 and rope > 0 and (kv & (kv - 1)) == 0 and (rope & (rope - 1)) == 0, (kv, rope)
    assert latent.shape[1] == d, (latent.shape, d)
    device = query.device
    selected = selected.to(device=device, dtype=torch.int32).contiguous()
    n_selected = n_selected.to(device=device, dtype=torch.int32).contiguous()
    window_start = window_start.to(device=device, dtype=torch.int32).contiguous()
    sink = sink.to(device=device, dtype=torch.float32).contiguous()
    has_wlen = window_len is not None
    wlen = (window_len.to(device=device, dtype=torch.int32).contiguous() if has_wlen
            else torch.empty(0, dtype=torch.int32, device=device))
    out = torch.empty((t, h, kv), dtype=out_dtype, device=device)
    grid = (t, triton.cdiv(h, block_h))
    _dsa_attention_kernel[grid](
        query.contiguous(), latent.contiguous(), selected, n_selected, out, sink, window_start, wlen,
        h, float(scale),
        query.stride(1), out.stride(1), latent.stride(0), selected.stride(0),
        KV=kv, ROPE=rope, BLOCK_H=block_h, BLOCK_T=block_t, HAS_WLEN=has_wlen,
        num_warps=launch[0], num_stages=launch[1],
    )
    return out


@triton.jit
def _dsa_part_kernel(
    q_ptr, lat_ptr, sel_ptr, p_ptr, m_ptr, l_ptr, acc_ptr,
    H, scale, stride_qh, stride_lt, N_OFF, START_OFF, P0,
    KV: tl.constexpr, ROPE: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_T: tl.constexpr, TILES: tl.constexpr,
    SEL: tl.constexpr, ACC: tl.constexpr = 2,
):
    """One key chunk's partial softmax for a decode row (``ernie_hca._hca_part_kernel``'s twin): the chunk's rows are
    the selection table's (``SEL``) or a contiguous slice of the slab from the window's first row."""
    pid_h = tl.program_id(0)
    chunk = tl.program_id(1)
    n = tl.load(p_ptr + N_OFF)
    base = chunk * (TILES * BLOCK_T)
    if base < n:
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = offs_h < H
        offs_v = tl.arange(0, KV)
        offs_r = tl.arange(0, ROPE)
        q_base = q_ptr + offs_h[:, None] * stride_qh
        q_c = tl.load(q_base + offs_v[None, :], mask=h_mask[:, None], other=0.0)
        q_r = tl.load(q_base + (KV + offs_r)[None, :], mask=h_mask[:, None], other=0.0)
        m_i = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, KV), dtype=tl.float32)
        start = 0
        if not SEL:
            start = tl.load(p_ptr + START_OFF)
        for b in range(0, tl.cdiv(tl.minimum(n - base, TILES * BLOCK_T), BLOCK_T)):
            idx = base + b * BLOCK_T + tl.arange(0, BLOCK_T)
            valid = idx < n
            rows = start + idx
            if SEL:
                rows = tl.load(sel_ptr + idx, mask=valid, other=-1)
                valid = valid & (rows >= 0)
            kv = tl.load(lat_ptr + rows[:, None] * stride_lt + offs_v[None, :], mask=valid[:, None], other=0.0)
            kv_r = tl.load(lat_ptr + rows[:, None] * stride_lt + (KV + offs_r)[None, :], mask=valid[:, None], other=0.0)
            scores = tl.where(valid[None, :], (tl.dot(q_c, tl.trans(kv)) + tl.dot(q_r, tl.trans(kv_r))) * scale,
                              -float("inf"))
            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            alpha = tl.where(m_new == -float("inf"), 1.0, tl.exp(m_i - m_new))
            p = tl.where(valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            if ACC == 1:  # the weights' precision: see ernie_hca._hca_part_kernel
                acc = acc * alpha[:, None] + tl.dot(p, kv.to(tl.float32))
            else:
                hi = p.to(kv.dtype)
                acc = acc * alpha[:, None] + tl.dot(hi, kv)
                if ACC == 2:
                    acc += tl.dot((p - hi.to(tl.float32)).to(kv.dtype), kv)
            m_i = m_new
        part = (P0 + chunk) * H + offs_h
        tl.store(m_ptr + part, m_i, mask=h_mask)
        tl.store(l_ptr + part, l_i, mask=h_mask)
        tl.store(acc_ptr + part[:, None] * KV + offs_v[None, :], acc, mask=h_mask[:, None])


def dsa_attention_split(query: torch.Tensor, latent: torch.Tensor, selected: torch.Tensor, params: torch.Tensor,
                        sink: torch.Tensor, *, scale: float, rope: int = 64, block_h: int = 16, block_t: int = 16,
                        tiles: int = 8, out_dtype: torch.dtype = torch.float32, acc_mode: int = 2,
                        warps: int = 4, window: int = 128) -> torch.Tensor:
    """``dsa_attention`` for one decode row with the keys spread over programs: a launch over the selection's chunks,
    one over the window, one merge (``ernie_hca._attn_merge_kernel``). ``params`` is ``hca.dsa_step_params``' row:
    the selected count, the window's first row and its length (at most ``window`` rows)."""
    from freetoken.kernel.triton.ernie_hca import _attn_merge_kernel

    t, h, d = query.shape
    kv = d - rope
    assert t == 1 and latent.shape[1] == d and selected.dtype == torch.int32 and params.dtype == torch.int32
    assert query.is_contiguous() and latent.is_contiguous() and selected.is_contiguous() and selected.shape[0] == 1
    chunk = block_t * tiles
    # the window's partials come after the selection's: as many chunks as the longest window needs
    ps, pw = triton.cdiv(int(selected.shape[1]), chunk), triton.cdiv(window, chunk)
    device = query.device
    m = torch.empty((ps + pw, h), dtype=torch.float32, device=device)
    l = torch.empty((ps + pw, h), dtype=torch.float32, device=device)
    acc = torch.empty((ps + pw, h, kv), dtype=torch.float32, device=device)
    out = torch.empty((1, h, kv), dtype=out_dtype, device=device)
    heads = triton.cdiv(h, block_h)
    common = dict(KV=kv, ROPE=rope, BLOCK_H=block_h, BLOCK_T=block_t, TILES=tiles, ACC=acc_mode, num_warps=warps,
                  num_stages=1)
    _dsa_part_kernel[(heads, ps)](query, latent, selected, params, m, l, acc, h, float(scale), query.stride(1),
                                  latent.stride(0), 1, 2, 0, SEL=True, **common)
    _dsa_part_kernel[(heads, pw)](query, latent, selected, params, m, l, acc, h, float(scale), query.stride(1),
                                  latent.stride(0), 3, 2, ps, SEL=False, **common)
    _attn_merge_kernel[(heads, kv // 128)](m, l, acc, sink, params, out, h, 1, 3, ps,
                                           W=kv, BLOCK_H=block_h, BW=128, CHUNK=chunk, num_warps=4)
    return out


# ---- the captured decode row's glue, one launch a stage (models/ernie55/served.ServedDsaAttention._forward_step)
@triton.jit
def _dsa_kv_store_kernel(
    kv_ptr, w_ptr, pos_ptr, inv_ptr, lat_ptr,
    stride_lat, inv_kv, eps,
    KV: tl.constexpr, ROPE: tl.constexpr,
):
    """The row's latent ``kv_c | k_pe`` written at its position: the weighted RMS norm of the first ``KV`` channels and
    the GPT-J rotation of the ``ROPE`` tail (``attention.dsa_kv_parts`` and the slab's two scatters)."""
    offs = tl.arange(0, KV)
    x = tl.load(kv_ptr + offs).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, axis=0) * inv_kv + eps) * tl.load(w_ptr + offs).to(tl.float32)
    pos = tl.load(pos_ptr)
    row = lat_ptr + pos * stride_lat
    tl.store(row + offs, y.to(lat_ptr.dtype.element_ty))
    r = tl.arange(0, ROPE)
    t = tl.load(kv_ptr + KV + r).to(tl.float32)
    tp = tl.load(kv_ptr + KV + (r ^ 1)).to(tl.float32)
    angle = pos.to(tl.float32) * tl.load(inv_ptr + r // 2).to(tl.float32)
    cos = tl.cos(angle)
    sin = tl.sin(angle)
    rotated = tl.where((r & 1) == 0, t * cos - tp * sin, tp * sin + t * cos)
    tl.store(row + KV + r, rotated.to(lat_ptr.dtype.element_ty))


def dsa_kv_store(kv_a: torch.Tensor, kv_norm: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor,
                 latent: torch.Tensor, *, eps: float) -> None:
    """One decode row ``kv_a [1, kv + rope]`` into the latent slab at ``pos`` (a one-element int64 device tensor)."""
    kv = int(kv_norm.numel())
    rope = int(kv_a.shape[1]) - kv
    assert kv_a.shape[0] == 1 and latent.shape[1] == kv + rope and pos.dtype == torch.int64 and inv.numel() * 2 == rope
    assert (kv & (kv - 1)) == 0 and (rope & (rope - 1)) == 0
    _dsa_kv_store_kernel[(1,)](kv_a, kv_norm, pos, inv, latent, latent.stride(0), 1.0 / kv, eps, KV=kv, ROPE=rope,
                               num_warps=4)


@triton.jit
def _dsa_query_kernel(
    q_ptr, kb_ptr, pos_ptr, inv_ptr, out_ptr,
    NOPE,
    KV: tl.constexpr, ROPE: tl.constexpr, BL: tl.constexpr, BD: tl.constexpr,
):
    """``out[h] = (k_b[h] @ q[h, :NOPE]) | rope(q[h, NOPE:])``: the absorbed query and its rotated tail, a head a
    program row (``einsum("hd,hld->hl")``, then the cat)."""
    h = tl.program_id(0)
    l = tl.program_id(1) * BL + tl.arange(0, BL)
    d = tl.arange(0, BD)
    dm = d < NOPE
    q = tl.load(q_ptr + h * (NOPE + ROPE) + d, mask=dm, other=0.0).to(tl.float32)
    kb = tl.load(kb_ptr + (h * KV + l)[:, None] * NOPE + d[None, :], mask=dm[None, :], other=0.0).to(tl.float32)
    tl.store(out_ptr + h * (KV + ROPE) + l, tl.sum(kb * q[None, :], axis=1).to(out_ptr.dtype.element_ty))
    if tl.program_id(1) == 0:
        r = tl.arange(0, ROPE)
        base = q_ptr + h * (NOPE + ROPE) + NOPE
        t = tl.load(base + r).to(tl.float32)
        tp = tl.load(base + (r ^ 1)).to(tl.float32)
        angle = tl.load(pos_ptr).to(tl.float32) * tl.load(inv_ptr + r // 2).to(tl.float32)
        cos = tl.cos(angle)
        sin = tl.sin(angle)
        rotated = tl.where((r & 1) == 0, t * cos - tp * sin, tp * sin + t * cos)
        tl.store(out_ptr + h * (KV + ROPE) + KV + r, rotated.to(out_ptr.dtype.element_ty))


def dsa_query(q: torch.Tensor, k_b: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, *, block_l: int = 64
              ) -> torch.Tensor:
    """The absorbed query ``[1, H, kv + rope]`` of one decode row from ``q [1, H, nope + rope]`` and ``k_b [H, kv, nope]``."""
    heads, kv, nope = k_b.shape
    rope = int(q.shape[-1]) - nope
    assert q.shape[0] == 1 and q.shape[1] == heads and q.is_contiguous() and k_b.is_contiguous() and kv % block_l == 0
    out = torch.empty((1, heads, kv + rope), dtype=q.dtype, device=q.device)
    _dsa_query_kernel[(heads, kv // block_l)](q, k_b, pos, inv, out, nope, KV=kv, ROPE=rope, BL=block_l,
                                              BD=triton.next_power_of_2(nope), num_warps=4)
    return out


@triton.jit
def _dsa_value_kernel(p_ptr, vb_ptr, out_ptr, V, KV: tl.constexpr, BV: tl.constexpr):
    """``out[h, v] = sum_l pooled[h, l] * v_b[h, v, l]`` (``einsum("hl,hvl->hv")``)."""
    h = tl.program_id(0)
    v = tl.program_id(1) * BV + tl.arange(0, BV)
    l = tl.arange(0, KV)
    p = tl.load(p_ptr + h * KV + l).to(tl.float32)
    vb = tl.load(vb_ptr + (h * V + v)[:, None] * KV + l[None, :]).to(tl.float32)
    tl.store(out_ptr + h * V + v, tl.sum(vb * p[None, :], axis=1).to(out_ptr.dtype.element_ty))


def dsa_value(pooled: torch.Tensor, v_b: torch.Tensor, *, block_v: int = 32) -> torch.Tensor:
    """The pooled latent through ``v_b [H, v, kv]``: ``[1, H, v]`` in ``v_b``'s dtype, one launch."""
    heads, v, kv = v_b.shape
    assert pooled.shape == (1, heads, kv) and pooled.is_contiguous() and v_b.is_contiguous() and v % block_v == 0
    out = torch.empty((1, heads, v), dtype=v_b.dtype, device=v_b.device)
    _dsa_value_kernel[(heads, v // block_v)](pooled, v_b, out, v, KV=kv, BV=block_v, num_warps=4)
    return out


@triton.jit
def _indexer_finish_kernel(
    kw_ptr, qi_ptr, nw_ptr, nb_ptr, pos_ptr, inv_ptr, keys_ptr, qo_ptr, wo_ptr,
    stride_keys, scale, eps,
    H: tl.constexpr, DIM: tl.constexpr, ROPE: tl.constexpr,
):
    """The indexer's rows for one decode token. Every program: its head's query with the NeoX rotation of the first
    ``ROPE`` dims (fp32, as the torch cat leaves it). Program 0 also: the key's affine LayerNorm (rounded to the
    activation dtype), its rotation, the store into the index slab at ``pos``; and the head weights times ``scale``."""
    h = tl.program_id(0)
    d = tl.arange(0, DIM)
    half = ROPE // 2
    rot = d < ROPE
    first = d < half
    partner = tl.where(first, d + half, d - half)
    pos = tl.load(pos_ptr)
    angle = pos.to(tl.float32) * tl.load(inv_ptr + d % half, mask=rot, other=0.0).to(tl.float32)
    cos = tl.cos(angle)
    sin = tl.sin(angle)
    x = tl.load(qi_ptr + h * DIM + d).to(tl.float32)
    xp = tl.load(qi_ptr + h * DIM + partner, mask=rot, other=0.0).to(tl.float32)
    # first half: first cos - second sin; second half: second cos + first sin
    tl.store(qo_ptr + h * DIM + d, tl.where(rot, tl.where(first, x * cos - xp * sin, x * cos + xp * sin), x))
    if h == 0:
        k = tl.load(kw_ptr + d).to(tl.float32)
        mean = tl.sum(k, axis=0) / DIM
        centered = k - mean
        inv_std = tl.rsqrt(tl.sum(centered * centered, axis=0) / DIM + eps)
        kn = centered * inv_std * tl.load(nw_ptr + d).to(tl.float32) + tl.load(nb_ptr + d).to(tl.float32)
        kn = kn.to(keys_ptr.dtype.element_ty).to(tl.float32)
        kp = (tl.load(kw_ptr + partner, mask=rot, other=0.0).to(tl.float32) - mean) * inv_std * \
            tl.load(nw_ptr + partner, mask=rot, other=0.0).to(tl.float32) + \
            tl.load(nb_ptr + partner, mask=rot, other=0.0).to(tl.float32)
        kp = kp.to(keys_ptr.dtype.element_ty).to(tl.float32)
        rotated = tl.where(first, kn * cos - kp * sin, kn * cos + kp * sin)
        tl.store(keys_ptr + pos * stride_keys + d, tl.where(rot, rotated, kn).to(keys_ptr.dtype.element_ty))
        hh = tl.arange(0, H)
        w = (tl.load(kw_ptr + DIM + hh).to(tl.float32) * scale).to(kw_ptr.dtype.element_ty).to(tl.float32)
        tl.store(wo_ptr + hh, w)


def indexer_finish(kw: torch.Tensor, q_raw: torch.Tensor, k_norm_w: torch.Tensor, k_norm_b: torch.Tensor,
                   pos: torch.Tensor, inv_index: torch.Tensor, index_keys: torch.Tensor, *, heads: int, dim: int,
                   rope: int, scale: float, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q_i [1, heads, dim] fp32, logit_w [1, heads] fp32)`` for one decode row, the key row stored at ``pos``.
    ``kw`` is ``[1, dim + heads]``: the key's raw projection then the head weights' (one GEMV made both)."""
    assert kw.numel() == dim + heads and q_raw.numel() == heads * dim and index_keys.shape[1] == dim
    assert inv_index.numel() * 2 == rope and pos.dtype == torch.int64
    q_out = torch.empty((1, heads, dim), dtype=torch.float32, device=kw.device)
    w_out = torch.empty((1, heads), dtype=torch.float32, device=kw.device)
    _indexer_finish_kernel[(heads,)](kw, q_raw, k_norm_w, k_norm_b, pos, inv_index, index_keys, q_out, w_out,
                                     index_keys.stride(0), scale, eps, H=heads, DIM=dim, ROPE=rope, num_warps=4)
    return q_out, w_out


__all__ = ["dsa_attention", "dsa_attention_split", "dsa_kv_store", "dsa_query", "dsa_value", "indexer_finish",
           "indexer_scores"]
