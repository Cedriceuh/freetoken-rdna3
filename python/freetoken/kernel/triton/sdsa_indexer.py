"""Paged Triton indexer scoring over Mistral 5 Nano's 132-byte SDSA indexer slab.

The eager N2.3 path gathered the selected pages into fp32 K rows with torch ops and
scored them with a per-request Python loop. This kernel reads the E4M3 codes and the
fp32 power-of-two scale straight from the ``[slots, 132]`` slab through the request's
page table, with a device-side ``min(position + 1, seq_len)`` bound so a decode CUDA
graph has fixed shapes and no host sync. World-visible columns of a row are exactly
``visible[row]``; the radix top-k still applies that bound per row.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.sdsa import INDEXER_HEAD_DIM, INDEXER_ROW_BYTES


def _e4m3_lut(device: torch.device) -> torch.Tensor:
    key = str(device)
    cached = _e4m3_lut.cache.get(key)
    if cached is None:
        codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        codes = torch.nan_to_num(codes, nan=0.0, posinf=0.0, neginf=0.0)
        cached = codes.to(device)
        _e4m3_lut.cache[key] = cached
    return cached


_e4m3_lut.cache = {}


@triton.jit
def _sdsa_indexer_score_paged_kernel(
    q_ptr,
    w_ptr,
    rows_ptr,
    scales_ptr,
    lut_ptr,
    bt_ptr,
    stride_bt,
    pos_ptr,
    seq_ptr,
    t2r_ptr,
    logits_ptr,
    stride_logits,
    visible_ptr,
    columns,
    NUM_PROGS: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    SCALE_COL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    pid = tl.program_id(1)
    req = tl.load(t2r_ptr + row)
    sl = tl.load(seq_ptr + req)
    pos = tl.load(pos_ptr + row)
    visible = tl.minimum(tl.minimum(pos + 1, sl), columns)
    visible = tl.maximum(visible, 0)
    if pid == 0:
        tl.store(visible_ptr + row, visible)

    offs_s = tl.arange(0, PAGE)
    offs_d = tl.arange(0, HEAD_DIM)
    q_base = q_ptr + row * NUM_HEADS * HEAD_DIM
    # Mistral 5 Nano has 4 indexer heads; load the queries and head weights once.
    q0 = tl.load(q_base + 0 * HEAD_DIM + offs_d)
    q1 = tl.load(q_base + 1 * HEAD_DIM + offs_d)
    q2 = tl.load(q_base + 2 * HEAD_DIM + offs_d)
    q3 = tl.load(q_base + 3 * HEAD_DIM + offs_d)
    w_base = w_ptr + row * NUM_HEADS
    w0 = tl.load(w_base + 0)
    w1 = tl.load(w_base + 1)
    w2 = tl.load(w_base + 2)
    w3 = tl.load(w_base + 3)

    logits_row = logits_ptr + row * stride_logits
    pages = tl.cdiv(visible, PAGE)
    for page in range(pid, pages, NUM_PROGS):
        page_id = tl.load(bt_ptr + req * stride_bt + page)
        rows_idx = page_id * PAGE + offs_s
        mask_s = (page * PAGE + offs_s) < visible
        codes = tl.load(
            rows_ptr + rows_idx[:, None] * ROW_BYTES + offs_d[None, :],
            mask=mask_s[:, None], other=0,
        ).to(tl.int32)
        k = tl.load(lut_ptr + codes, mask=mask_s[:, None], other=0.0)
        scale = tl.load(
            scales_ptr + rows_idx * SCALE_COL + (ROW_BYTES // 4 - 1),
            mask=mask_s, other=0,
        ).to(tl.float32, bitcast=True)

        out = tl.zeros((PAGE,), tl.float32)
        d0 = tl.sum(k * q0[None, :], axis=1) * scale
        out += tl.where(d0 > 0.0, d0, 0.0) * w0
        d1 = tl.sum(k * q1[None, :], axis=1) * scale
        out += tl.where(d1 > 0.0, d1, 0.0) * w1
        d2 = tl.sum(k * q2[None, :], axis=1) * scale
        out += tl.where(d2 > 0.0, d2, 0.0) * w2
        d3 = tl.sum(k * q3[None, :], axis=1) * scale
        out += tl.where(d3 > 0.0, d3, 0.0) * w3
        tl.store(
            logits_row + page * PAGE + offs_s, out, mask=mask_s,
        )


@triton.jit(do_not_specialize=["num_rows", "num_pages"])
def _sdsa_indexer_score_paged_rows_kernel(
    q_ptr,
    w_ptr,
    rows_ptr,
    steps_ptr,
    lut_ptr,
    bt_ptr,
    vis_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_w_row,
    stride_logits_row,
    num_rows,
    num_pages,
    ROW_BYTES: tl.constexpr,
    ROW_INTS: tl.constexpr,
    PAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
):
    # ROWS query rows of one request, 16 at a time, scored over the paged 132-byte indexer slab
    # with tensor-core bf16 dots (E4M3 values are exact in bf16) and fp32 accumulation.
    r0 = tl.program_id(0) * ROWS
    rows = r0 + tl.arange(0, ROWS)
    row_ok = rows < num_rows
    vis = tl.load(vis_ptr + rows, mask=row_ok, other=0)
    most = tl.max(vis, axis=0)
    tile_start = tl.program_id(1) * TILES_PER_PROG
    if tile_start * BLOCK_N >= most:
        return
    tile_end = tl.minimum(tile_start + TILES_PER_PROG, tl.cdiv(most, BLOCK_N))

    dims = tl.arange(0, HEAD_DIM)
    row_head = tl.arange(0, ROWS * 4)
    q_rows = r0 + row_head // 4
    q_head = row_head % 4
    q = tl.load(
        q_ptr
        + q_rows[None, :] * stride_q_row
        + q_head[None, :] * stride_q_head
        + dims[:, None],
        mask=q_rows[None, :] < num_rows,
        other=0.0,
    ).to(tl.bfloat16)
    w0 = tl.load(w_ptr + rows * stride_w_row + 0, mask=row_ok, other=0.0)
    w1 = tl.load(w_ptr + rows * stride_w_row + 1, mask=row_ok, other=0.0)
    w2 = tl.load(w_ptr + rows * stride_w_row + 2, mask=row_ok, other=0.0)
    w3 = tl.load(w_ptr + rows * stride_w_row + 3, mask=row_ok, other=0.0)

    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < most
        logical_page = columns // PAGE
        page_offset = columns % PAGE
        page_id = tl.load(bt_ptr + logical_page, mask=live, other=-1)
        page_valid = live & (page_id >= 0) & (page_id < num_pages)
        slot = tl.maximum(page_id, 0).to(tl.int64) * PAGE + page_offset
        codes = tl.load(
            rows_ptr + slot[:, None] * ROW_BYTES + dims[None, :],
            mask=page_valid[:, None], other=0,
        ).to(tl.int32)
        k = tl.load(lut_ptr + codes, mask=page_valid[:, None], other=0.0).to(tl.bfloat16)
        scale = tl.load(
            steps_ptr + slot * ROW_INTS + (ROW_INTS - 1),
            mask=page_valid, other=0,
        ).to(tl.float32, bitcast=True)
        scores = tl.dot(k, q, out_dtype=tl.float32)  # [BLOCK_N, ROWS * 4]
        scores = tl.maximum(scores * scale[:, None], 0.0)
        even, odd = tl.split(tl.reshape(scores, (BLOCK_N, ROWS, 2, 2)))
        h0, h2 = tl.split(even)
        h1, h3 = tl.split(odd)
        out = ((h0 * w0[None, :] + h1 * w1[None, :]) + h2 * w2[None, :]) + h3 * w3[None, :]
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            out,
            mask=page_valid[:, None] & (columns[:, None] < vis[None, :]),
        )


def sdsa_indexer_scores_paged_prefill(
    q_fp8: torch.Tensor,          # [Q, 4, 128] fp32 exact E4M3 code values
    weights_out: torch.Tensor,    # [Q, 4] fp32
    index_rows: torch.Tensor,     # [slots, 132] uint8 slab
    page_table_row: torch.Tensor, # [pages] int32 physical page ids of one request
    visible: torch.Tensor,        # [Q] int32 bound per query row
    logits: torch.Tensor,         # [Q, columns] fp32 output (columns == request kv_len)
    *,
    rows: int = 16,
    tiles_per_prog: int = 4,
    num_warps: int = 8,
) -> None:
    """Prefill scoring over the paged slab for one request's query chunk: writes
    ``logits[row, :visible[row]]`` (columns past visible stay unwritten and are masked by top-k)."""
    q_len, n_heads, dim = q_fp8.shape
    assert dim == INDEXER_HEAD_DIM and n_heads == 4, (n_heads, dim)
    assert q_fp8.dtype == torch.float32 and q_fp8.stride(2) == 1
    assert weights_out.shape == (q_len, 4) and weights_out.dtype == torch.float32
    assert index_rows.dtype == torch.uint8 and index_rows.shape[1] == INDEXER_ROW_BYTES
    assert index_rows.is_contiguous()
    assert page_table_row.dtype == torch.int32 and page_table_row.ndim == 1
    assert page_table_row.stride(0) == 1
    assert visible.shape == (q_len,) and visible.dtype == torch.int32
    columns = logits.shape[1]
    assert logits.shape == (q_len, columns) and logits.dtype == torch.float32 and logits.is_contiguous()
    if q_len == 0 or columns == 0:
        return
    steps = index_rows.view(torch.int32)
    lut = _e4m3_lut(q_fp8.device)
    row_tiles = max(1, int(rows))
    tiles = max(1, int(tiles_per_prog))
    assert row_tiles in (4, 8, 16, 32) and tiles < 64
    grid = (triton.cdiv(q_len, row_tiles), triton.cdiv(columns, 64 * tiles))
    _sdsa_indexer_score_paged_rows_kernel[grid](
        q_fp8, weights_out, index_rows, steps, lut,
        page_table_row, visible, logits,
        q_fp8.stride(0), q_fp8.stride(1), weights_out.stride(0), logits.stride(0),
        q_len, index_rows.shape[0] // 64,
        ROW_BYTES=INDEXER_ROW_BYTES, ROW_INTS=INDEXER_ROW_BYTES // 4, PAGE=64,
        HEAD_DIM=INDEXER_HEAD_DIM, ROWS=row_tiles, BLOCK_N=64,
        TILES_PER_PROG=tiles, STAGES=1,
        num_warps=num_warps, num_stages=1,
    )


def sdsa_indexer_scores_paged(
    q_fp8: torch.Tensor,          # [T, 4, 128] fp32 exact E4M3 code values
    weights_out: torch.Tensor,    # [T, 4] fp32
    index_rows: torch.Tensor,     # [slots, 132] uint8 slab
    block_table: torch.Tensor,    # [bs, pages] int32 physical page ids
    token_to_req: torch.Tensor,   # [T] int32
    positions: torch.Tensor,      # [T] int32
    seq_lens: torch.Tensor,       # [bs] int32
    logits: torch.Tensor,         # [T, columns] fp32 output
    visible: torch.Tensor,        # [T] int32 output
    *,
    num_progs: int = 64,
) -> None:
    """Write ``logits[row, :visible[row]]`` for every row; graph-capturable (fixed shapes)."""
    t_len, n_heads, dim = q_fp8.shape
    assert dim == INDEXER_HEAD_DIM and n_heads == 4, (n_heads, dim)
    assert index_rows.dtype == torch.uint8 and index_rows.shape[1] == INDEXER_ROW_BYTES
    assert index_rows.stride(1) == 1
    assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
    steps = index_rows.view(torch.int32)
    stride_bt = block_table.stride(0)
    columns = block_table.shape[1] * 64
    assert logits.shape == (t_len, columns) and logits.dtype == torch.float32
    assert visible.shape == (t_len,) and visible.dtype == torch.int32
    lut = _e4m3_lut(q_fp8.device)
    _sdsa_indexer_score_paged_kernel[(t_len, num_progs)](
        q_fp8, weights_out, index_rows, steps, lut,
        block_table, stride_bt,
        positions, seq_lens, token_to_req,
        logits, logits.stride(0), visible, columns,
        NUM_PROGS=num_progs, NUM_HEADS=4, PAGE=64,
        ROW_BYTES=INDEXER_ROW_BYTES, SCALE_COL=INDEXER_ROW_BYTES // 4,
        HEAD_DIM=INDEXER_HEAD_DIM,
        num_warps=4, num_stages=1,
    )


__all__ = ["sdsa_indexer_scores_paged", "sdsa_indexer_scores_paged_prefill"]
