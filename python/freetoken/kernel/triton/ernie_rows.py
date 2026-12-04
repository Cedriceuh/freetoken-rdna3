"""ERNIE's small per-row stages in one launch each: the RMS norm (+ the RoPE rotation), SiTU-GLU, and the router's top-k.

A one-row decoder layer was ~184 GPU kernels, about a hundred of them torch elementwise/reduce launches of a few
microseconds each (six RMS norms at ~7 launches, three rotations at ~10, two SiTU-GLUs at ~8, the router's ranking at
~14). A captured graph removes their Python, not their dispatch, so each still costs its gap and its minimum run. These
kernels do each stage in one program a row, with fp32 arithmetic inside (the torch forms took their means in the
activation dtype), and write the caller's dtype.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _norm_rotate_kernel(
    x_ptr, w_ptr, pos_ptr, inv_ptr, out_ptr,
    D, NOPE, ROWS_PER_POS, inv_d, eps,
    stride_x, stride_o,
    NORM: tl.constexpr, WEIGHT: tl.constexpr, ROPE: tl.constexpr, INVERSE: tl.constexpr, BLOCK: tl.constexpr,
    add_ptr=None, ADD: tl.constexpr = False,
):
    """``out[r] = rope(weight * x[r] * rsqrt(mean(x[r]^2) + eps))``, each stage optional; GPT-J pairs past ``NOPE``.
    ``ADD``: ``x[r] + add[r]`` (rounded to x's dtype, as the torch add rounds it) stands for ``x[r]``; no rope then."""
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    x = tl.load(x_ptr + r * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    if ADD:
        x = (x + tl.load(add_ptr + r * D + offs, mask=mask, other=0.0).to(tl.float32)).to(x_ptr.dtype.element_ty)
        x = x.to(tl.float32)
    scale = 1.0
    if NORM:
        scale = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
        x = x * scale
    if WEIGHT:
        x = x * tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if ROPE:
        rel = offs - NOPE
        rot = mask & (rel >= 0)
        partner = NOPE + (rel ^ 1)
        xp = tl.load(x_ptr + r * stride_x + partner, mask=rot, other=0.0).to(tl.float32) * scale
        if WEIGHT:
            xp = xp * tl.load(w_ptr + partner, mask=rot, other=0.0).to(tl.float32)
        pos = tl.load(pos_ptr + r // ROWS_PER_POS).to(tl.float32)
        angle = pos * tl.load(inv_ptr + rel // 2, mask=rot, other=0.0).to(tl.float32)
        cos = tl.cos(angle)
        sin = tl.sin(angle)
        if INVERSE:
            sin = -sin
        # even element: e cos - o sin; odd element: e sin + o cos (x is the element, xp its partner)
        rotated = tl.where((rel & 1) == 0, x * cos - xp * sin, xp * sin + x * cos)
        x = tl.where(rot, rotated, x)
    tl.store(out_ptr + r * stride_o + offs, x.to(out_ptr.dtype.element_ty), mask=mask)


def norm_rotate(x: torch.Tensor, weight: torch.Tensor | None = None, *, eps: float = 0.0, norm: bool = True,
                pos: torch.Tensor | None = None, inv: torch.Tensor | None = None, nope: int = 0,
                inverse: bool = False, out_dtype: torch.dtype | None = None,
                add: torch.Tensor | None = None) -> torch.Tensor:
    """The RMS norm over the last dim (``norm``, with an optional ``weight``), then the GPT-J rotation of the dims
    past ``nope`` at ``pos`` (when ``inv`` is given), in one launch. ``x`` is ``[T, ..., D]`` and ``pos`` ``[T]``."""
    shape = x.shape
    d = int(shape[-1])
    flat = x.reshape(-1, d)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    rows = flat.shape[0]
    out = torch.empty((rows, d), dtype=out_dtype or x.dtype, device=x.device)
    rope = inv is not None
    assert add is None or (not rope and add.is_contiguous() and add.numel() == flat.numel()), "add: a plain norm's"
    _norm_rotate_kernel[(rows,)](
        flat, weight if weight is not None else flat, pos if rope else flat, inv if rope else flat, out,
        d, nope, max(1, rows // int(shape[0])), 1.0 / d, eps,
        flat.stride(0), out.stride(0),
        NORM=norm, WEIGHT=weight is not None, ROPE=rope, INVERSE=inverse,
        BLOCK=triton.next_power_of_2(d), add_ptr=add if add is not None else flat, ADD=add is not None, num_warps=4,
    )
    return out.view(shape)


@triton.jit
def _vha_rotate_kernel(
    o_ptr, vha_ptr, pos_ptr, inv_ptr, out_ptr,
    NOPE,
    G: tl.constexpr, D: tl.constexpr, BH: tl.constexpr,
):
    """``out[h] = inverse_rope(sum_g vha[h, g] * o[g])`` for a block of heads: the head mix and the rotation at the
    query's own position, the mix rounded to the activation dtype in between as the two torch stages round it."""
    h = tl.program_id(0) * BH + tl.arange(0, BH)
    g = tl.arange(0, G)
    d = tl.arange(0, D)
    rel = d - NOPE
    rot = rel >= 0
    partner = NOPE + (rel ^ 1)
    w = tl.load(vha_ptr + h[:, None] * G + g[None, :])
    o = tl.load(o_ptr + g[:, None] * D + d[None, :])
    op = tl.load(o_ptr + g[:, None] * D + partner[None, :], mask=rot[None, :], other=0.0)
    v = tl.dot(w, o).to(w.dtype).to(tl.float32)
    vp = tl.dot(w, op).to(w.dtype).to(tl.float32)
    pos = tl.load(pos_ptr).to(tl.float32)
    angle = pos * tl.load(inv_ptr + rel // 2, mask=rot, other=0.0).to(tl.float32)
    cos = tl.cos(angle)
    sin = -tl.sin(angle)
    rotated = tl.where(((rel & 1) == 0)[None, :], v * cos[None, :] - vp * sin[None, :], vp * sin[None, :] + v * cos[None, :])
    out = tl.where(rot[None, :], rotated, v)
    tl.store(out_ptr + h[:, None] * D + d[None, :], out.to(out_ptr.dtype.element_ty))


def vha_rotate(o: torch.Tensor, vha: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, *, nope: int,
               block_h: int = 16) -> torch.Tensor:
    """One decode row's ``einsum("hg,gd->hd", vha, o)`` and its inverse rotation past ``nope``, one launch.
    ``o`` is ``[1, G, D]`` and ``vha`` ``[H, G]``, both in the activation dtype; returns ``[1, H, D]`` in it."""
    _, groups, d = o.shape
    heads = int(vha.shape[0])
    assert o.shape[0] == 1 and o.dtype == vha.dtype and o.is_contiguous() and vha.is_contiguous(), (o.shape, o.dtype)
    assert heads % block_h == 0 and vha.shape[1] == groups and groups >= 16 and (groups & (groups - 1)) == 0
    out = torch.empty((1, heads, d), dtype=o.dtype, device=o.device)
    _vha_rotate_kernel[(heads // block_h,)](o, vha, pos, inv, out, nope, G=groups, D=d, BH=block_h, num_warps=8)
    return out


@triton.jit
def _situ_kernel(
    g_ptr, u_ptr, out_ptr,
    N, U_OFF, beta, linear_beta,
    stride_g, stride_u, stride_o,
    BLOCK: tl.constexpr,
):
    """``[beta tanh(g/beta) sigmoid(g)] * [linear_beta tanh(u/linear_beta)]`` (tanh as ``1 - 2/(exp(2z)+1)``)."""
    r = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    g = tl.load(g_ptr + r * stride_g + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + r * stride_u + U_OFF + offs, mask=mask, other=0.0).to(tl.float32)
    tanh_g = 1.0 - 2.0 / (tl.exp(2.0 * g / beta) + 1.0)
    tanh_u = 1.0 - 2.0 / (tl.exp(2.0 * u / linear_beta) + 1.0)
    out = beta * tanh_g * tl.sigmoid(g) * (linear_beta * tanh_u)
    tl.store(out_ptr + r * stride_o + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def situ_glu(gate: torch.Tensor, up: torch.Tensor | None, beta: float, linear_beta: float, *,
             out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """SiTU-GLU in one launch. ``up=None`` reads both halves from ``gate`` ``[..., 2N]`` (gate rows then up rows)."""
    fused = up is None
    n = int(gate.shape[-1]) // (2 if fused else 1)
    g = gate.reshape(-1, gate.shape[-1])
    g = g if g.is_contiguous() else g.contiguous()
    u = g if fused else up.reshape(-1, n)
    u = u if u.is_contiguous() else u.contiguous()
    rows = g.shape[0]
    out = torch.empty((rows, n), dtype=out_dtype, device=gate.device)
    block = 1024
    _situ_kernel[(rows, triton.cdiv(n, block))](
        g, u, out, n, n if fused else 0, beta, linear_beta,
        g.stride(0), u.stride(0), out.stride(0), BLOCK=block, num_warps=4,
    )
    return out.view(*gate.shape[:-1], n)


@triton.jit
def _route_kernel(
    logits_ptr, bias_ptr, scale_ptr, ids_ptr, w_ptr, lut_ptr, slots_ptr, cpu_ptr,
    ZERO,
    E: tl.constexpr, K: tl.constexpr, KP: tl.constexpr, LUT: tl.constexpr = False,
):
    """One row's routing: ``sigmoid(l[:E]) + sigmoid(l[E:])``, ranked with the bias (a tie keeps the lower expert id),
    the top-K scores renormalised and scaled per expert."""
    t = tl.program_id(0)
    offs = tl.arange(0, E)
    row = logits_ptr + t * 2 * E
    score = tl.sigmoid(tl.load(row + offs).to(tl.float32)) + tl.sigmoid(tl.load(row + E + offs).to(tl.float32))
    ranked = score + tl.load(bias_ptr + offs).to(tl.float32)
    koffs = tl.arange(0, KP)
    kmask = koffs < K
    ids = tl.zeros((KP,), dtype=tl.int32)
    weights = tl.zeros((KP,), dtype=tl.float32)
    for j in tl.static_range(K):
        best = tl.max(ranked, axis=0)
        index = tl.minimum(tl.min(tl.where(ranked == best, offs, E - 1), axis=0), E - 1)
        chosen = offs == index
        value = tl.sum(tl.where(chosen, score, 0.0), axis=0)
        ids = tl.where(koffs == j, index, ids)
        weights = tl.where(koffs == j, value, weights)
        ranked = tl.where(chosen, float("-inf"), ranked)
    total = tl.sum(weights, axis=0)
    scale = tl.load(scale_ptr + ids, mask=kmask, other=0.0).to(tl.float32)
    tl.store(ids_ptr + t * K + koffs, ids, mask=kmask)
    tl.store(w_ptr + t * K + koffs, weights / tl.maximum(total, 1e-20) * scale, mask=kmask)
    if LUT:  # the expert tier's remap on the card: an expert's slot, or the zero slot and its id for the CPU pool
        slot = tl.load(lut_ptr + ids, mask=kmask, other=0)
        miss = slot < 0
        tl.store(slots_ptr + t * K + koffs, tl.where(miss, ZERO, slot), mask=kmask)
        tl.store(cpu_ptr + t * K + koffs, tl.where(miss, ids, -1), mask=kmask)


def route(logits: torch.Tensor, bias: torch.Tensor, scale: torch.Tensor, k: int, *, lut: torch.Tensor | None = None,
          zero_slot: int = 0, ids_out: torch.Tensor | None = None) -> tuple:
    """``(ids int32 [T, k], weights fp32 [T, k])`` from the two routers' fp32 logits ``[T, 2E]``, one launch.

    With ``lut`` (int32 ``[E]``: an expert's slot in the tier's pool, -1 when it is not on the card) the same launch
    also returns ``(slots, cpu_ids)``: a resident route's slot and -1, or ``zero_slot`` and the expert's id for the CPU
    pool. ``ids_out`` is where the ids land (a row of a table the host reads once a step)."""
    rows, width = logits.shape
    experts = width // 2
    assert experts == triton.next_power_of_2(experts), f"{experts} experts: the ranking block must be a power of two"
    logits = logits if logits.is_contiguous() else logits.contiguous()
    ids = torch.empty((rows, k), dtype=torch.int32, device=logits.device) if ids_out is None else ids_out
    weights = torch.empty((rows, k), dtype=torch.float32, device=logits.device)
    assert ids.shape == (rows, k) and ids.dtype == torch.int32 and ids.is_contiguous()
    if lut is None:
        _route_kernel[(rows,)](logits, bias, scale, ids, weights, ids, ids, ids, 0,
                               E=experts, K=k, KP=triton.next_power_of_2(k), num_warps=4)
        return ids, weights
    assert lut.dtype == torch.int32 and lut.numel() == experts and lut.is_contiguous()
    slots = torch.empty((rows, k), dtype=torch.int32, device=logits.device)
    cpu_ids = torch.empty((rows, k), dtype=torch.int32, device=logits.device)
    _route_kernel[(rows,)](logits, bias, scale, ids, weights, lut, slots, cpu_ids, zero_slot,
                           E=experts, K=k, KP=triton.next_power_of_2(k), LUT=True, num_warps=4)
    return ids, weights, slots, cpu_ids


@triton.jit
def _indexer_scores_kernel(
    q_ptr, k_ptr, w_ptr, pos_ptr, out_ptr,
    WINDOW, stride_k,
    HEADS: tl.constexpr, DIM: tl.constexpr, BLOCK: tl.constexpr,
):
    """One query's indexer scores over a block of the slab: ``sum_h w[h] relu(q[h] . k[s])`` for the rows older than
    the window, ``-inf`` for the rest -- and a block wholly past the candidates writes its ``-inf`` without reading a
    key, so the cost follows the prefix, not the slab's capacity."""
    s = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(pos_ptr) + 1 - WINDOW
    if tl.program_id(0) * BLOCK >= count:
        tl.store(out_ptr + s, tl.full((BLOCK,), float("-inf"), dtype=tl.float32))
    else:
        d = tl.arange(0, DIM)
        h = tl.arange(0, HEADS)
        keys = tl.load(k_ptr + s[:, None] * stride_k + d[None, :]).to(tl.float32)  # [BLOCK, DIM]
        query = tl.load(q_ptr + h[None, :] * DIM + d[:, None]).to(tl.float32)  # [DIM, HEADS]
        dots = tl.dot(keys, query)  # [BLOCK, HEADS]
        weights = tl.load(w_ptr + h).to(tl.float32)
        scores = tl.sum(tl.maximum(dots, 0.0) * weights[None, :], axis=1)
        tl.store(out_ptr + s, tl.where(s < count, scores, float("-inf")))


def indexer_scores(q_i: torch.Tensor, keys: torch.Tensor, w: torch.Tensor, pos: torch.Tensor, *, window: int,
                   block: int = 64) -> torch.Tensor:
    """The decode step's indexer scores ``[1, capacity]`` fp32 from one query ``q_i [1, heads, dim]``, the slab's index
    keys ``[capacity, dim]`` and the head weights ``w [1, heads]``; ``pos`` is the query's position, a device value.

    The torch form (two einsums over the whole slab) costs the slab's *capacity* every step: +14 ms a step for a
    262,144-row slab holding a 3.8k prefix. Here a block past the prefix costs a store."""
    capacity, dim = keys.shape
    heads = int(q_i.shape[1])
    assert q_i.shape[0] == 1 and capacity % block == 0, (q_i.shape, capacity)
    q = q_i.contiguous()
    out = torch.empty((1, capacity), dtype=torch.float32, device=keys.device)
    _indexer_scores_kernel[(capacity // block,)](
        q, keys, w.contiguous(), pos, out, window, keys.stride(0),
        HEADS=heads, DIM=int(dim), BLOCK=block, num_warps=8,  # 4 warps: +200 us a launch (scratch), 343 -> 119 us
    )
    return out


@triton.jit
def _relu_head_sum_kernel(
    dots_ptr, w_ptr, out_ptr,
    n_keys, stride_d, stride_out,
    HEADS: tl.constexpr, HB: tl.constexpr, BLOCK: tl.constexpr,
):
    """``out[t, s] = sum_h w[t, h] relu(dots[t * HEADS + h, s])`` for a block of keys of one query: the heads are read
    HB at a time, each head's row of the product once, and summed in head order."""
    s = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    t = tl.program_id(1)
    smask = s < n_keys
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for h0 in tl.static_range(0, HEADS, HB):
        h = h0 + tl.arange(0, HB)
        tile = tl.load(dots_ptr + (t * HEADS + h)[:, None] * stride_d + s[None, :], mask=smask[None, :], other=0.0)
        weights = tl.load(w_ptr + t * HEADS + h)
        acc += tl.sum(tl.maximum(tile, 0.0) * weights[:, None], axis=0)
    tl.store(out_ptr + t * stride_out + s, acc, mask=smask)


def relu_head_sum(dots: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None, *, block: int = 512,
                  heads_at_once: int = 8, warps: int = 4) -> torch.Tensor:
    """A prefill tile's indexer scores ``[T, S]`` fp32 from the queries' products with the keys, ``dots [T * heads, S]``
    fp32, and the head weights ``w [T, heads]`` fp32: ``sum_h w[t, h] relu(dots[t, h, s])`` in one pass over the
    product, where ``relu_`` then ``bmm`` read it twice and wrote it once. The heads are summed in order, which is
    not the batched product's order: the scores differ from the torch form's in their last bits."""
    t, heads = w.shape
    s = int(dots.shape[1])
    assert dots.shape[0] == t * heads and dots.dtype == torch.float32 and w.dtype == torch.float32, (dots.shape, w.shape)
    assert heads % heads_at_once == 0 and dots.stride(1) == 1, (heads, heads_at_once, dots.stride())
    if out is None:
        out = torch.empty((t, s), dtype=torch.float32, device=dots.device)
    assert out.shape == (t, s) and out.stride(1) == 1, (out.shape, out.stride())
    _relu_head_sum_kernel[(triton.cdiv(s, block), t)](
        dots, w.contiguous(), out, s, dots.stride(0), out.stride(0),
        HEADS=int(heads), HB=heads_at_once, BLOCK=block, num_warps=warps,
    )
    return out


__all__ = ["indexer_scores", "norm_rotate", "relu_head_sum", "route", "situ_glu", "vha_rotate"]
