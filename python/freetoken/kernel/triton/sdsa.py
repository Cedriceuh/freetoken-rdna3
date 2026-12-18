"""Mistral 5 Nano SDSA helpers: indexer FP8 row quantization, scoring, top-k and
sparse paged MQA attention.

The FP8/E4M3 pow2-scale quantization and scoring run as torch ops on the compute
device (bit-exact against the CPU reference quantization; torch's E4M3 cast is
emulated on ROCm) -- the N2.3 fallback path. Sparse attention reuses the existing
gather-in-kernel paged kernel from ``kernel/triton/qsa/attend.py`` (MQA is the
GROUP_SIZE == NUM_QUERY_HEADS case of its grouped paged attention; no [T, topk, 256]
workspace is materialized). Top-k uses the QSA radix-select kernel on CUDA and a
stable torch fallback on CPU.
"""

from __future__ import annotations

import os

import torch

INDEXER_ROW_BYTES = 132
INDEXER_HEAD_DIM = 128
FP8_MAX = 448.0


def _pow2_scale(amax: torch.Tensor, floor: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """``ceil_pow2(max(amax, floor) / 448)`` and its zero-safe reciprocal (fp32)."""
    a = torch.maximum(amax.float(), torch.full_like(amax.float(), float(floor)))
    raw = a / FP8_MAX
    bits = raw.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    scale_bits = (bits + 0x7FFFFF) & 0x7F800000
    scale = scale_bits.to(torch.int32).view(torch.float32)
    inv = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
    return scale, inv


def _e4m3_codes(x: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """Quantize the last dimension with ``inv`` to E4M3 codes (float8_e4m3fn)."""
    return (x.float() * inv.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)


def quantize_indexer_q(q: torch.Tensor, *, amax_floor: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-(token, head) FP8 quant of indexer queries ``[T, H, 128]``.

    Returns ``(q_fp8_float [T, H, 128] fp32, q_scale [T, H] fp32)``; the values are
    the exact E4M3 codes as floats (the scoring dot runs on those) and the scale is
    the pow2 ``ceil_pow2(amax / 448)``.
    """
    t_len, heads, dim = q.shape
    assert dim == INDEXER_HEAD_DIM, dim
    xf = q.reshape(-1, dim).float()
    scale, inv = _pow2_scale(xf.abs().amax(dim=-1), amax_floor)
    codes = _e4m3_codes(xf, inv).float()
    return codes.view(t_len, heads, dim), scale.view(t_len, heads)


def write_indexer_k_rows(k_normed: torch.Tensor, *, amax_floor: float = 0.0) -> torch.Tensor:
    """Quantize LayerNorm'd indexer keys ``[T, 128]`` to 132-byte uint8 rows.

    Matches ``reference.write_indexer_k_rows``: cast to bf16 before quantization,
    clamp to +-448, one pow2 fp32 scale per row appended as the last 4 bytes.
    """
    assert k_normed.ndim == 2 and k_normed.shape[-1] == INDEXER_HEAD_DIM, k_normed.shape
    t_len = k_normed.shape[0]
    xf = k_normed.to(torch.bfloat16).float()
    scale, inv = _pow2_scale(xf.abs().amax(dim=-1), amax_floor)
    codes = _e4m3_codes(xf, inv)
    rows = torch.zeros(t_len, INDEXER_ROW_BYTES, dtype=torch.uint8, device=k_normed.device)
    if t_len:
        rows[:, :128] = codes.view(torch.uint8)
        rows[:, 128:132] = scale.contiguous().view(torch.uint8).view(t_len, 4)
    return rows


def read_indexer_k_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Read 132-byte rows -> (E4M3 codes as fp32 [T, 128], scale fp32 [T])."""
    assert rows.dtype == torch.uint8 and rows.shape[-1] == INDEXER_ROW_BYTES, (rows.shape, rows.dtype)
    codes = rows[:, :128].contiguous().view(torch.float8_e4m3fn).float()
    scale = rows[:, 128:132].contiguous().view(torch.float32).reshape(rows.shape[0])
    return codes, scale


def sdsa_indexer_scores(
    q_fp8: torch.Tensor,       # [Q, H, 128] fp32 (exact E4M3 code values)
    weights_out: torch.Tensor, # [Q, H] fp32 (w * q_scale * weights_scale)
    k_codes: torch.Tensor,     # [S, 128] fp32
    k_scale: torch.Tensor,     # [S] fp32
) -> torch.Tensor:
    """Head-reduced indexer logits ``[Q, S]``: ``sum_h w_h * relu(dot(q_h, k_s) * k_scale_s)``.

    Loops over the four heads so only one ``[Q, S]`` fp32 tile is live at a time; the
    caller chunks Q to bound that transient on long sequences.
    """
    q_len, heads, dim = q_fp8.shape
    seq = k_codes.shape[0]
    assert dim == INDEXER_HEAD_DIM and k_codes.shape == (seq, dim) and k_scale.shape == (seq,)
    logits = torch.zeros((q_len, seq), dtype=torch.float32, device=q_fp8.device)
    if q_len == 0 or seq == 0:
        return logits
    k_t = k_codes.float().transpose(0, 1).contiguous()  # [128, S]
    for h in range(heads):
        dot = q_fp8[:, h].float() @ k_t  # [Q, S] fp32
        dot = dot * k_scale.float().unsqueeze(0)
        logits += dot.relu() * weights_out[:, h].float().unsqueeze(1)
    return logits


def _torch_topk_rows(logits: torch.Tensor, visible: torch.Tensor, topk: int) -> torch.Tensor:
    rows, columns = logits.shape
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=logits.device)
    for i in range(rows):
        limit = int(visible[i].item())
        limit = max(0, min(limit, columns))
        if limit == 0:
            continue
        row = logits[i, :limit]
        pos = torch.nonzero(torch.isfinite(row), as_tuple=False).flatten()
        if pos.numel() == 0:
            continue
        # Stable descending sort: ties keep the lower column first (reference rule).
        order = torch.argsort(-row[pos], stable=True)
        keep = pos[order[: min(topk, pos.numel())]]
        out[i, : keep.numel()] = keep.to(torch.int32)
    return out


def sdsa_topk_rows(logits: torch.Tensor, visible: torch.Tensor, topk: int) -> torch.Tensor:
    """Per-row causal top-``topk`` positions, -1 padded.

    ``visible[i]`` bounds the live columns ``[0, visible[i])``. On CUDA this uses the
    exact QSA radix-select kernel (winners emitted in ascending column order; ties
    keep the lower column, matching the reference selection set). On CPU it uses the
    same stable-descending argsort as ``reference.sdsa_topk``.
    """
    rows, columns = logits.shape
    assert visible.shape == (rows,)
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=logits.device)
    if rows == 0 or columns == 0 or topk == 0:
        return out
    k_eff = min(topk, columns)
    if not logits.is_cuda or os.environ.get("FREETOKEN_SDSA_TORCH_TOPK") == "1":
        full = _torch_topk_rows(logits, visible, k_eff)
        out[:, :k_eff] = full
        return out
    from freetoken.kernel.triton.qsa import qsa_block_topk, qsa_block_topk_scratch_width

    if not logits.is_contiguous():
        logits = logits.contiguous()
    visible_i32 = visible.to(torch.int32).contiguous()
    eff = torch.empty((rows, k_eff), dtype=torch.int32, device=logits.device)
    width = qsa_block_topk_scratch_width(columns, k_eff)
    scratch = (
        torch.empty((rows, width), dtype=torch.int32, device=logits.device) if width else None
    )
    qsa_block_topk(logits, visible_i32, eff, scratch)
    out[:, :k_eff] = eff
    return out


def sdsa_sparse_paged_attention(
    q: torch.Tensor,              # [T, H, 256] bf16
    k_cache: torch.Tensor,        # [pages, page_size, kv_heads=1, 256] bf16
    v_cache: torch.Tensor,        # [pages, page_size, kv_heads=1, 256] bf16
    indices: torch.Tensor,        # [T, topk] int32 logical positions, -1 pad
    block_table: torch.Tensor,    # [num_req, pages] int32 physical page ids
    token_to_req: torch.Tensor,   # [T] int32 request row per query
    row_limit: torch.Tensor | None = None,  # [T] exclusive logical key bound per query
    *,
    kv_format=None,               # KVFormat: NONE (bf16) or fp8_ds_mla with k_scale/v_scale
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    decode: bool = False,
) -> torch.Tensor:
    """Sparse MQA attention over paged K/V with ``-1`` / out-of-range masking.

    Uses the gather-in-kernel QSA paged attention kernel; the fixed softmax scale
    is 1/sqrt(256) = 1/16, matching SDSA. Empty rows output zero.
    """
    from freetoken.kernel.triton.qsa import qsa_sparse_paged_attention
    from freetoken.kvcache.format import NONE

    indices = indices.to(torch.int32)
    if row_limit is not None:
        limit = row_limit.to(device=indices.device, dtype=torch.int64).unsqueeze(1)
        indices = torch.where(
            (indices >= 0) & (indices.to(torch.int64) < limit),
            indices,
            torch.full_like(indices, -1),
        ).to(torch.int32)
    if not indices.is_contiguous():
        indices = indices.contiguous()
    return qsa_sparse_paged_attention(
        q, k_cache, v_cache, indices, block_table.contiguous(), token_to_req.contiguous(),
        kv_format=NONE if kv_format is None else kv_format, k_scale=k_scale, v_scale=v_scale, decode=decode,
    )


__all__ = [
    "INDEXER_ROW_BYTES",
    "INDEXER_HEAD_DIM",
    "quantize_indexer_q",
    "write_indexer_k_rows",
    "read_indexer_k_rows",
    "sdsa_indexer_scores",
    "sdsa_topk_rows",
    "sdsa_sparse_paged_attention",
]
