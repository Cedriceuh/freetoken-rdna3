"""Mistral 5 Nano SDSA sparse MQA attention backend (N2.3).

Serves ``AttnType.SDSA`` over ``kvcache/sdsa_pool.py``: paged BF16 MQA K/V (one KV
head replicated at TP=2, page 64) plus a 132-byte-per-token indexer key slab.

One SDSA layer's forward, all ragged over ``[T, ...]`` metadata:

1. store K/V at ``batch.out_loc`` and the indexer keys (E4M3 128 + fp32 pow2 scale)
   at the same flat slots;
2. quantize the indexer queries per (token, head) to E4M3 with a pow2 scale and fold
   the scale into the per-head weights (``weights_scale = 1/sqrt(128 * 4)``);
3. score every request's causal prefix ``sum_h w_h * relu(q_h . k_s)`` with the FP8
   K scale applied after the dot, chunked over query rows to bound memory;
4. causal top-``index_topk`` (2048) per query, -1 padded, lower column wins ties (the
   set is exact against the CPU reference; the GPU radix kernel emits winners in
   ascending position order, which softmax attention does not depend on);
5. gather-in-kernel sparse MQA attention (16 q heads x 256, NoPE, scale 1/16) over
   the paged K/V with -1/out-of-range masking and zero output on empty selections.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
from freetoken.core import Batch, get_global_ctx
from freetoken.kernel.sdsa_attend import MAX_HEADS, sdsa_attend
from freetoken.kvcache.format import FP8_DS_MLA, NONE
from freetoken.spec_decode import SPEC_MS, rows_of

from .base import AttentionSpec, BaseAttnBackend, BaseAttnMetadata

if TYPE_CHECKING:
    from freetoken.models import ModelConfig

# Query-row chunking budget for one fp32 [chunk, width] indexer logits tile.
_INDEXER_SCORE_BYTES = 128 << 20
# FREETOKEN_SDSA_PREFILL_TRITON=1: prefill indexer scoring reads the paged 132-byte slab in a Triton
# kernel with bf16 tensor-core dots and fp32 accumulation instead of gathering fp32 K rows in torch.
_SDSA_PREFILL_TRITON = os.environ.get("FREETOKEN_SDSA_PREFILL_TRITON") == "1"
# With FREETOKEN_MISTRAL_FUSED=1, unless the line above is set: HIP kernels for a prompt chunk's scores and top-k
# (kernel/sdsa_score.py, sdsa_topk.py).
_PREFILL_SELECT = (getattr(torch.version, "hip", None) is not None and os.environ.get("FREETOKEN_MISTRAL_FUSED") == "1"
                   and "FREETOKEN_SDSA_PREFILL_TRITON" not in os.environ)
_SELECT_SCORE_BYTES = 64 << 20
# FREETOKEN_SDSA_ATTEND_HIP (default 1 with FREETOKEN_MISTRAL_FUSED=1, else 0), with --kv-cache-dtype fp8_ds_mla: a prompt
# chunk's attention over the selected rows in kernel/sdsa_attend.py
_ATTEND_HIP = (getattr(torch.version, "hip", None) is not None
               and os.environ.get("FREETOKEN_SDSA_ATTEND_HIP", os.environ.get("FREETOKEN_MISTRAL_FUSED", "0")) == "1")
# FREETOKEN_SDSA_SPLIT_SELECT (default 1; two ranks with FREETOKEN_HOST_ALLREDUCE_MID_MB): each rank selects the keys of
# half the chunk's rows and hands them to the other, instead of both doing all of them
_SPLIT_SELECT = os.environ.get("FREETOKEN_SDSA_SPLIT_SELECT", "1") != "0"
_SPLIT_MIN_ROWS, _SPLIT_MIN_KEYS = 1024, 16384


def score_width(columns: int) -> int:
    """The indexer logits' width for a request of ``columns`` keys. The top-k kernels are compiled per number of
    8192-column splits, ~4 s of a read at every depth no server had seen: only 2^n and 3 x 2^n splits are used. The
    columns past a row's visible keys are never read."""
    if columns <= 2 * 8192:
        return next(w for w in (4096, 8192, 12288, 16384) if columns <= w)
    splits, step = -(-columns // 8192), 2
    while 2 * step < splits:
        step *= 2
    return 8192 * (step * 3 // 2 if splits <= step * 3 // 2 else 2 * step)


def _cpu_pinned(dtype=torch.int32):
    pin = torch.cuda.is_available()
    return {"dtype": dtype, "pin_memory": pin} if pin else {"dtype": dtype}


@dataclass
class SDSASparseMetadata(BaseAttnMetadata):
    is_decode: bool
    last_indices: torch.Tensor
    qo_indptr_cpu: torch.Tensor  # [bs+1] int32
    kv_len_cpu: torch.Tensor    # [bs] int32
    token_to_req: torch.Tensor | None = None  # [T] int32
    cu_seqlens: torch.Tensor | None = None    # [bs+1] int32
    seq_lens: torch.Tensor | None = None      # [bs] int32
    block_table: torch.Tensor | None = None   # [bs, pages] int32 physical page ids
    positions: torch.Tensor | None = None     # [T] int32 absolute positions
    stage_pages: torch.Tensor | None = None   # host-KV prefill: physical pages in use (VRAM staging)
    graph_decode: bool = False                # decode metadata points at static graph buffers

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.last_indices[:bs]


class SDSASparseAttnBackend(BaseAttnBackend):
    def __init__(self, config: ModelConfig) -> None:
        from freetoken.kvcache.sdsa_pool import SDSAKVCache
        from freetoken.kvcache.sdsa_pool import SDSA_PAGE_SIZE
        from freetoken.models.config import SDSAAttentionGroupConfig

        self.config = config
        self.kvcache = get_global_ctx().kv_cache
        assert isinstance(self.kvcache, SDSAKVCache), (
            f"sdsa_sparse backend needs an SDSA pool, got {type(self.kvcache).__name__}"
        )
        groups = [g for g in config.attention_groups if isinstance(g, SDSAAttentionGroupConfig)]
        assert len(groups) == 1, f"expected one SDSA attention group, got {len(groups)}"
        group = groups[0]
        self.device = self.kvcache.device
        self.dtype = self.kvcache.dtype
        self.page_size = get_global_ctx().page_size
        assert self.page_size == SDSA_PAGE_SIZE, self.page_size
        self.head_dim = group.head_dim
        self.index_n_heads = group.index_n_heads
        self.index_head_dim = group.index_head_dim
        self.index_topk = group.index_topk
        self.weights_scale = (self.index_head_dim * self.index_n_heads) ** -0.5
        self.q_amax_floor = float(group.fp8_indexer_q_amax_floor)
        self.k_amax_floor = float(group.fp8_indexer_k_amax_floor)
        self._idx_slot = {lid: i for i, lid in enumerate(group.layer_ids)}
        self.capture_bs: List[int] = []
        self._capture_rows_per_req = 1
        self._graph: dict[str, torch.Tensor] = {}

    def _model_layer_ids(self) -> List[int]:
        return list(self._idx_slot)

    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs if hasattr(batch, "padded_reqs") else batch.reqs
        seqlens_q = [int(r.extend_len) for r in reqs]
        seqlens_k = [int(r.device_len) for r in reqs]
        is_decode = getattr(batch, "phase", None) in ("decode", "verify")
        qo_indptr = torch.tensor([0] + seqlens_q, **_cpu_pinned()).cumsum_(0).to(torch.int32)
        kv_len = torch.tensor(seqlens_k, **_cpu_pinned()).to(torch.int32)
        md = SDSASparseMetadata(
            is_decode=is_decode,
            last_indices=(qo_indptr[1:] - 1).to(self.device),
            qo_indptr_cpu=qo_indptr,
            kv_len_cpu=kv_len,
        )
        batch.attn_metadata = md

    def _ensure_addressing(self, md: SDSASparseMetadata, batch: Batch) -> None:
        """Materialize the per-forward request/position addressing (eager path)."""
        reqs = batch.padded_reqs if hasattr(batch, "padded_reqs") else batch.reqs
        table_idx = torch.tensor([int(r.table_idx) for r in reqs], dtype=torch.int64)
        page_table = get_global_ctx().page_table
        self.page_table = page_table
        rows = page_table.index_select(0, table_idx.to(page_table.device))
        # A token slot at a page's first column is page_id * page_size; QSA/dsa convention.
        md.block_table = (rows[:, :: self.page_size] // self.page_size).to(torch.int32).contiguous()
        md.seq_lens = md.kv_len_cpu.to(self.device)
        md.cu_seqlens = md.qo_indptr_cpu.to(self.device)
        lens_q = md.qo_indptr_cpu[1:] - md.qo_indptr_cpu[:-1]
        md.token_to_req = torch.repeat_interleave(
            torch.arange(len(reqs), dtype=torch.int32), lens_q
        ).to(self.device)
        positions = getattr(batch, "positions", None)
        if positions is None:
            positions = md.seq_lens[md.token_to_req.to(torch.int64)] - 1
        md.positions = positions.to(self.device, dtype=torch.int32)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
        attn_spec: AttentionSpec | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError("sdsa_sparse serves SDSA layers through sdsa_forward")

    def sdsa_forward(
        self,
        q: torch.Tensor,       # [T, local_q_heads, 256] bf16
        k: torch.Tensor,       # [T, local_kv_heads * 256] bf16 (kv head replicated)
        v: torch.Tensor,       # [T, local_kv_heads * 256] bf16
        index,                 # SDSAIndexerInputs: .q [T,4,128], .k [T,128] bf16, .w [T,4] fp32
        layer_id: int,
        batch: Batch,
        kv_only: bool = False,
    ) -> torch.Tensor | None:
        from freetoken.kernel.triton.sdsa import (
            quantize_indexer_q,
            read_indexer_k_rows,
            sdsa_indexer_scores,
            sdsa_sparse_paged_attention,
            sdsa_topk_rows,
            write_indexer_k_rows,
        )

        md = batch.attn_metadata
        assert isinstance(md, SDSASparseMetadata), type(md)
        assert layer_id in self._idx_slot, layer_id
        if md.token_to_req is None:
            self._ensure_addressing(md, batch)
        t_len = k.shape[0]

        # Store this layer's K/V and indexer keys at the batch's flat token slots.
        self.kvcache.store_kv(k.reshape(t_len, -1), v.reshape(t_len, -1), batch.out_loc, layer_id)
        k_rows = write_indexer_k_rows(index.k, amax_floor=self.k_amax_floor)
        self.kvcache.store_index_rows(k_rows, batch.out_loc, layer_id)
        if kv_only:
            return None

        q_fp8, q_scale = quantize_indexer_q(index.q, amax_floor=self.q_amax_floor)
        weights_out = index.w.float() * q_scale * self.weights_scale

        index_rows = self.kvcache.index_k_rows(layer_id)
        if md.graph_decode:
            from freetoken.kernel.triton.qsa import qsa_block_topk
            from freetoken.kernel.triton.sdsa_indexer import sdsa_indexer_scores_paged

            rows = t_len
            logits = self._graph["logits"][:rows]
            visible = self._graph["visible"][:rows]
            indices = self._graph["indices"][:rows]
            positions = batch.positions
            assert positions is not None, "a graph decode batch carries its static positions"
            sdsa_indexer_scores_paged(
                q_fp8, weights_out, index_rows, md.block_table, md.token_to_req,
                positions, md.seq_lens, logits, visible,
            )
            scratch = self._graph.get("topk_scratch")
            qsa_block_topk(
                logits, visible, indices,
                scratch[:rows] if scratch is not None else None,
            )
            row_limit = md.seq_lens.index_select(0, md.token_to_req.to(torch.int64))
            return sdsa_sparse_paged_attention(
                q,
                self.kvcache.k_cache(layer_id),
                self.kvcache.v_cache(layer_id),
                indices,
                md.block_table,
                md.token_to_req,
                row_limit=row_limit,
                kv_format=self.kvcache.kv_format,
                k_scale=self.kvcache.k_scale(layer_id),
                v_scale=self.kvcache.v_scale(layer_id),
                decode=True,
            )
        if md.is_decode:
            # eager decode/verify (graphs off): the same paged Triton score + radix top-k as the graph path,
            # without the static buffers; exact selection order/tie as the torch path on the kernel tests
            from freetoken.kernel.triton.sdsa_indexer import sdsa_indexer_scores_paged

            columns = md.block_table.shape[1] * self.page_size
            logits = torch.empty((t_len, columns), dtype=torch.float32, device=self.device)
            visible = torch.empty((t_len,), dtype=torch.int32, device=self.device)
            sdsa_indexer_scores_paged(
                q_fp8, weights_out, index_rows, md.block_table, md.token_to_req,
                md.positions, md.seq_lens, logits, visible,
            )
            indices = sdsa_topk_rows(logits, visible, self.index_topk)
            row_limit = md.seq_lens.index_select(0, md.token_to_req.to(torch.int64))
            return sdsa_sparse_paged_attention(
                q,
                self.kvcache.k_cache(layer_id),
                self.kvcache.v_cache(layer_id),
                indices,
                md.block_table,
                md.token_to_req,
                row_limit=row_limit,
                kv_format=self.kvcache.kv_format,
                k_scale=self.kvcache.k_scale(layer_id),
                v_scale=self.kvcache.v_scale(layer_id),
                decode=True,
            )
        if _PREFILL_SELECT and self.index_topk == 2048:
            return self._prefill_attention(q, self._select_keys(q_fp8.half(), weights_out, index_rows, md), md, layer_id)
        indices = torch.full(
            (t_len, self.index_topk), -1, dtype=torch.int32, device=self.device
        )
        qo = md.qo_indptr_cpu.tolist()
        block_table = md.block_table
        page_size = self.page_size
        offsets = torch.arange(page_size, device=self.device)
        for i in range(len(qo) - 1):
            qs, qe = int(qo[i]), int(qo[i + 1])
            if qe <= qs:
                continue
            kv_len = int(md.kv_len_cpu[i].item())
            if kv_len <= 0:
                continue
            positions = md.positions[qs:qe]
            visible = torch.clamp(positions + 1, max=kv_len)
            # The newest query in a request sits at kv_len - 1, so its visibility is
            # kv_len: use the host-side length instead of a per-layer GPU .item() sync
            # (the top-k still masks each row with visible; extra columns are ignored).
            width = kv_len
            if width <= 0:
                continue
            if _SDSA_PREFILL_TRITON:
                width = score_width(kv_len)
            chunk = max(1, min(64, _INDEXER_SCORE_BYTES // max(width * 4, 1)))
            if _SDSA_PREFILL_TRITON and not md.is_decode:
                from freetoken.kernel.triton.sdsa_indexer import sdsa_indexer_scores_paged_prefill

                page_row = block_table[i]
                if page_row.stride(0) != 1:
                    page_row = page_row.contiguous()
                visible_i32 = visible.to(torch.int32).contiguous()
                for s0 in range(qs, qe, chunk):
                    s1 = min(s0 + chunk, qe)
                    local = slice(s0 - qs, s1 - qs)
                    logits = torch.empty(
                        (s1 - s0, width), dtype=torch.float32, device=self.device
                    )
                    sdsa_indexer_scores_paged_prefill(
                        q_fp8[s0:s1], weights_out[s0:s1], index_rows, page_row,
                        visible_i32[local], logits,
                    )
                    indices[s0:s1] = sdsa_topk_rows(logits, visible_i32[local], self.index_topk)
            else:
                pages = torch.arange((kv_len + page_size - 1) // page_size, device=self.device)
                page_ids = block_table[i, pages].to(torch.int64)
                slots = (page_ids[:, None] * page_size + offsets[None, :]).reshape(-1)[:kv_len]
                k_codes, k_scale = read_indexer_k_rows(index_rows.index_select(0, slots))
                k_codes_w = k_codes[:width]
                k_scale_w = k_scale[:width]
                for s0 in range(qs, qe, chunk):
                    s1 = min(s0 + chunk, qe)
                    local = slice(s0 - qs, s1 - qs)
                    logits = sdsa_indexer_scores(
                        q_fp8[s0:s1], weights_out[s0:s1], k_codes_w, k_scale_w
                    )
                    vis = torch.clamp(visible[local], max=width)
                    indices[s0:s1] = sdsa_topk_rows(logits, vis, self.index_topk)
        return self._prefill_attention(q, indices, md, layer_id)

    def _select_keys(self, q: torch.Tensor, weights: torch.Tensor, index_rows: torch.Tensor,
                     md: SDSASparseMetadata) -> torch.Tensor:
        """[T, 2048] int32: the keys each of a prompt chunk's rows attends to, ascending, -1 padded."""
        from freetoken.distributed import DistributedCommunicator, get_tp_info
        from freetoken.kernel.sdsa_score import sdsa_scores_chunk
        from freetoken.kernel.sdsa_topk import SCRATCH_WIDTH, sdsa_topk

        t_len = q.shape[0]
        indices = torch.empty((t_len, self.index_topk), dtype=torch.int32, device=self.device)
        qo, kv_lens = md.qo_indptr_cpu.tolist(), md.kv_len_cpu.tolist()
        comm = DistributedCommunicator()
        lo, hi, half = 0, t_len, t_len // 2
        split = _SPLIT_SELECT and comm.can_exchange() and t_len >= _SPLIT_MIN_ROWS and max(kv_lens) >= _SPLIT_MIN_KEYS
        first = get_tp_info().rank == 0
        if split:
            lo, hi = (0, half) if first else (half, t_len)
        for i, kv_len in enumerate(kv_lens):
            qs, qe = max(int(qo[i]), lo), min(int(qo[i + 1]), hi)
            if qe <= qs:
                continue
            if kv_len <= 0:
                indices[qs:qe] = -1
                continue
            visible = torch.clamp(md.positions[qs:qe] + 1, max=kv_len).to(torch.int32)
            width = -(-kv_len // self.page_size) * self.page_size
            step = min(256, max(16, _SELECT_SCORE_BYTES // (width * 4) // 16 * 16), qe - qs)
            logits = torch.empty((step, width), dtype=torch.float32, device=self.device)
            scratch = torch.empty((step, SCRATCH_WIDTH), dtype=torch.int32, device=self.device)
            page_row = md.block_table[i].contiguous()
            for s0 in range(qs, qe, step):
                n = min(step, qe - s0)
                vis = visible[s0 - qs:s0 - qs + n]
                sdsa_scores_chunk(q[s0:s0 + n], weights[s0:s0 + n], index_rows, page_row, vis, logits[:n], group=16)
                sdsa_topk(logits[:n], vis, indices[s0:s0 + n], scratch[:n])
        if split:
            mine, other = indices[:half], indices[half:]
            comm.exchange(*((mine, other) if first else (other, mine)))
        return indices

    def _prefill_attention(self, q: torch.Tensor, indices: torch.Tensor, md: SDSASparseMetadata,
                           layer_id: int) -> torch.Tensor:
        from freetoken.kernel.triton.sdsa import sdsa_sparse_paged_attention

        k_cache, v_cache = self.kvcache.k_cache(layer_id), self.kvcache.v_cache(layer_id)
        if not md.is_decode and getattr(self.kvcache, "has_staging", False):
            # host K/V: stage only the rows this prefill's attention selects, once into VRAM at the same
            # physical page ids (whole selected rows copied; the same bits as reading them across PCIe)
            if md.stage_pages is None:
                pages = ((md.kv_len_cpu + self.page_size - 1) // self.page_size).tolist()
                md.stage_pages = torch.cat([
                    md.block_table[i, :c] for i, c in enumerate(pages)
                ]) if pages else torch.empty(0, dtype=torch.int32, device=self.device)
            k_cache, v_cache = self.kvcache.staged_kv(
                layer_id, md.stage_pages, indices, md.token_to_req, md.block_table
            )
        if (_ATTEND_HIP and not md.is_decode and q.shape[0] >= 64 * -(-q.shape[1] // MAX_HEADS)
                and self.kvcache.kv_format.name == FP8_DS_MLA.name and indices.shape[1] % 64 == 0):
            return sdsa_attend(q, k_cache, v_cache, self.kvcache.k_scale(layer_id), self.kvcache.v_scale(layer_id),
                               indices.contiguous(), md.block_table.contiguous(), md.token_to_req.contiguous(),
                               md.seq_lens.to(torch.int32).contiguous())
        row_limit = md.seq_lens.index_select(0, md.token_to_req.to(torch.int64))
        out = sdsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            indices,
            md.block_table,
            md.token_to_req,
            row_limit=row_limit,
            kv_format=self.kvcache.kv_format,
            k_scale=self.kvcache.k_scale(layer_id),
            v_scale=self.kvcache.v_scale(layer_id),
            decode=md.is_decode,
        )
        return out

    def fused_decode_ok(self, batch: Batch) -> bool:
        md = getattr(batch, "attn_metadata", None)
        return (isinstance(md, SDSASparseMetadata) and (md.is_decode or md.graph_decode)
                and self.kvcache.kv_format.name in (NONE.name, FP8_DS_MLA.name))

    def fused_prefill_ok(self, batch: Batch) -> bool:
        md = getattr(batch, "attn_metadata", None)
        return (_PREFILL_SELECT and self.index_topk == 2048 and isinstance(md, SDSASparseMetadata)
                and not (md.is_decode or md.graph_decode) and self.kvcache.kv_format.name in (NONE.name, FP8_DS_MLA.name))

    def _prep_fused(self, merged: torch.Tensor, qb: torch.Tensor, local_q: int, k_norm, layer_id: int, batch: Batch):
        """Stores the rows' K/V and indexer keys, returns their quantized indexer queries and head weights."""
        from freetoken.kernel.triton.mistral5_fused import sdsa_prep

        cache = self.kvcache
        return sdsa_prep(
            merged, qb, local_q, cache.k_cache(layer_id), cache.v_cache(layer_id), cache.index_k_rows(layer_id),
            batch.out_loc, k_norm.weight, k_norm.bias, eps=k_norm.eps, k_floor=self.k_amax_floor,
            q_floor=self.q_amax_floor, weights_scale=self.weights_scale, q_dtype=torch.float16,
            k_scale=cache.k_scale(layer_id), v_scale=cache.v_scale(layer_id))

    def sdsa_prefill_fused(self, merged: torch.Tensor, qb: torch.Tensor, local_q: int, k_norm, layer_id: int,
                           batch: Batch) -> torch.Tensor:
        """``sdsa_forward`` for a prompt chunk from the raw merged projections."""
        md = batch.attn_metadata
        if md.token_to_req is None:
            self._ensure_addressing(md, batch)
        q_fp8, weights = self._prep_fused(merged, qb, local_q, k_norm, layer_id, batch)
        indices = self._select_keys(q_fp8, weights, self.kvcache.index_k_rows(layer_id), md)
        q = merged[:, :local_q].contiguous().view(merged.shape[0], -1, self.head_dim)
        return self._prefill_attention(q, indices, md, layer_id)

    def sdsa_decode_fused(self, merged: torch.Tensor, qb: torch.Tensor, local_q: int, k_norm, layer_id: int,
                          batch: Batch) -> torch.Tensor:
        """FREETOKEN_MISTRAL_FUSED: ``sdsa_forward`` for decode rows from the raw merged projections: one launch
        stores K/V and the indexer key and quantizes the queries. The selection is below ``visible`` <= seq_len
        by construction, so no row-limit filter runs."""
        from freetoken.kernel.triton.qsa import qsa_block_topk, qsa_sparse_paged_attention
        from freetoken.kernel.triton.sdsa import sdsa_topk_rows
        from freetoken.kernel.sdsa_score import GROUPS, sdsa_scores

        md = batch.attn_metadata
        if md.token_to_req is None:
            self._ensure_addressing(md, batch)
        rows = merged.shape[0]
        index_rows = self.kvcache.index_k_rows(layer_id)
        k_cache, v_cache = self.kvcache.k_cache(layer_id), self.kvcache.v_cache(layer_id)
        q_fp8, weights = self._prep_fused(merged, qb, local_q, k_norm, layer_id, batch)
        if md.graph_decode:
            logits, visible = self._graph["logits"][:rows], self._graph["visible"][:rows]
            positions = batch.positions
        else:
            logits = torch.empty((rows, md.block_table.shape[1] * self.page_size), dtype=torch.float32, device=self.device)
            visible = torch.empty((rows,), dtype=torch.int32, device=self.device)
            positions = md.positions
        group = int(getattr(batch, "rows_per_req", 1) or 1)  # a verify step's rows of one request share its keys' reads
        sdsa_scores(q_fp8, weights, index_rows, md.block_table, md.token_to_req, positions, md.seq_lens, logits, visible,
                    group=group if group in GROUPS and rows % group == 0 else 1)
        if md.graph_decode:
            indices = self._graph["indices"][:rows]
            scratch = self._graph.get("topk_scratch")
            qsa_block_topk(logits, visible, indices, scratch[:rows] if scratch is not None else None)
        else:
            indices = sdsa_topk_rows(logits, visible, self.index_topk)
        q = merged[:, :local_q].view(rows, -1, self.head_dim)
        return qsa_sparse_paged_attention(
            q, k_cache, v_cache, indices, md.block_table, md.token_to_req, decode=True, kv_format=self.kvcache.kv_format,
            k_scale=self.kvcache.k_scale(layer_id), v_scale=self.kvcache.v_scale(layer_id))

    # ----- CUDA graph hooks (decode) --------------------------------------------------------
    def _block_base_view(self) -> torch.Tensor:
        return get_global_ctx().page_table[:, :: self.page_size]

    def _stage_decode(self, md: SDSASparseMetadata, bs: int, table_idx: torch.Tensor, m: int = 1) -> None:
        """Copy this step's addressing into the static graph buffers and point the metadata at them."""
        pages = self._block_base_view().index_select(0, table_idx.to(torch.int64))
        self._graph["block_table"][:bs].copy_((pages // self.page_size).to(torch.int32))
        self._graph["kvlen"][:bs].copy_(md.kv_len_cpu.to(self.device, non_blocking=True))
        md.block_table = self._graph["block_table"][:bs]
        md.seq_lens = self._graph["kvlen"][:bs]
        md.token_to_req = self._graph[f"token_to_req{m}"][: bs * m]
        md.graph_decode = True

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int], rows_per_req: int = 1) -> None:
        from freetoken.kernel.triton.qsa import qsa_block_topk_scratch_width

        self.capture_bs = sorted(bs_list)
        self._capture_rows_per_req = rows_per_req
        max_reqs = max(bs_list)
        row_counts = sorted(set(SPEC_MS) | {1, rows_per_req})
        rows = max_reqs * max(row_counts)
        width = get_global_ctx().page_table.shape[1]
        pages = -(-width // self.page_size)
        columns = pages * self.page_size
        topk_scratch = qsa_block_topk_scratch_width(columns, self.index_topk)

        def empty(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, device=self.device)

        self._graph = {
            "block_table": torch.zeros((max_reqs, pages), dtype=torch.int32, device=self.device),
            "kvlen": torch.zeros(max_reqs, dtype=torch.int32, device=self.device),
            **{f"token_to_req{m}": torch.arange(max_reqs, dtype=torch.int32, device=self.device).repeat_interleave(m)
               for m in row_counts},
            "logits": empty(rows, columns, dtype=torch.float32),
            "visible": empty(rows, dtype=torch.int32),
            "indices": empty(rows, self.index_topk, dtype=torch.int32),
        }
        if topk_scratch:
            self._graph["topk_scratch"] = empty(rows, topk_scratch, dtype=torch.int32)

    def prepare_for_capture(self, batch: Batch) -> None:
        self.prepare_metadata(batch)
        md = batch.attn_metadata
        assert isinstance(md, SDSASparseMetadata)
        bs = batch.size
        dummy = torch.full(
            (bs,), batch.padded_reqs[0].table_idx, dtype=torch.int64, device=self.device
        )
        self._stage_decode(md, bs, dummy, rows_of(batch))

    def prepare_for_replay(self, batch: Batch) -> None:
        md = batch.attn_metadata
        assert isinstance(md, SDSASparseMetadata)
        assert batch.active_table_idx is not None, "graph batch is missing its page-table rows"
        self._stage_decode(md, batch.padded_size, batch.active_table_idx, rows_of(batch))

    def reset_capture(self) -> None:
        super().reset_capture()
        self._graph = {}


__all__ = ["SDSASparseAttnBackend", "SDSASparseMetadata"]
