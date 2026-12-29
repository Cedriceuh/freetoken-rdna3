"""Qwen3.8-Flash-Next QSA compressed-block sparse attention backend.

Serves ``AttnType.QSA`` over ``kvcache/qsa_pool.py``: paged GQA K/V for the 12 full-attention
layers, a compressed index-key slab holding one key per ``index_ratio`` tokens, and a
per-request pending ring for the group a forward leaves open. The 36 GDN layers never reach
this backend, and the model has no dense attention layer, so :meth:`forward` is not served --
the only entry point is :meth:`qsa_forward` (``models/qwen4_exp/attention.py``).

One QSA layer's forward, all ragged over ``[T, ...]`` metadata:

1. store K/V at ``batch.out_loc``;
2. pool each row's closing group (members at positions >= ``cached_len`` come from this
   forward's raw index keys, the older ones from the pending ring), zero-centered rmsnorm it
   and rope it at the group's first position, then scatter it into the slab row
   ``out_loc // index_ratio`` (rows whose group does not close land on the request's scratch
   row and are never read);
3. store this forward's last ``ring_capacity`` raw index keys per request into the ring;
4. norm+rope the indexer queries at their own positions;
5. score every COMPLETE visible block (``sum_h relu(<q_h, k_bar_b>) / sqrt(index_head_dim)``,
   clamped to ``kvlen // index_ratio`` -- slab rows are never cleared, so stale rows must stay
   unreachable), take the top ``index_budget // index_ratio`` blocks, expand them to token
   indices plus the causal tail of the open group;
6. attend to exactly those tokens.

Addressing: the engine pins ``page_size == 64`` (this backend's ``page_sizes``), so a group of
``index_ratio`` tokens never straddles a page and ``block_table[req, p] = page_table[req, p *
64] // 64`` names both the K/V page and, viewed as ``page_size // index_ratio`` compressed
rows, the block's slab page. Decode stages that table plus the live lengths and table_idx into
static buffers (``prepare_for_replay``) so the whole path is CUDA-graph capturable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, List

import torch
from freetoken.core import Batch, get_global_ctx
from freetoken.utils import init_logger

from freetoken.spec_decode import SPEC_MS, rows_of

from .base import AttentionSpec, BaseAttnBackend, BaseAttnMetadata

logger = init_logger(__name__)

if TYPE_CHECKING:
    from freetoken.models import ModelConfig

_CPU_PINNED = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}
# Block-score transient budget (vLLM's number): the fp32 [rows, n_blocks] logits tile is
# 256 KB per row at a 1M-token context, so a long prefill must be scored in row chunks.
_LOGITS_WORKSPACE_BYTES = 128 << 20


TORCH_TOPK_ENV = "FREETOKEN_QSA_TORCH_TOPK"


# FREETOKEN_QSA_PLAN_KERNEL=0: the per-forward index-write plan as torch ops (the kernel computes the same values)
_PLAN_KERNEL = os.environ.get("FREETOKEN_QSA_PLAN_KERNEL", "1") != "0"
# FREETOKEN_QSA_FUSED_WRITES (default 1): after the group compression, the index keys' norm+rope, the indexer queries'
# norm+rope and the pending-ring store in one launch (qsa_index_writes) instead of three: the same code on the same
# tiles, the same bits; two launches fewer per QSA layer
_FUSED_WRITES = os.environ.get("FREETOKEN_QSA_FUSED_WRITES", "1") != "0"
# FREETOKEN_QSA_FUSED_POOL (default 1, with FREETOKEN_QSA_FUSED_WRITES): on decode that launch also compresses the groups
# (qsa_compress_groups' code on the same rows, the same bits): one launch fewer per QSA layer
_FUSED_POOL = os.environ.get("FREETOKEN_QSA_FUSED_POOL", "1") != "0"
# FREETOKEN_QSA_SELECT_LIVE (default 1): a prefill scores and selects over logits as wide as its longest request's blocks
# (1,024, 4,096 or 16,384 columns), not as the whole context: the same blocks, without the top-k's empty splits and with
# more rows a launch; 0: always the whole context
_SELECT_LIVE = os.environ.get("FREETOKEN_QSA_SELECT_LIVE", "1") != "0"
_SELECT_WIDTHS = (1024, 4096, 16384)
# FREETOKEN_QSA_DECODE_CACHE (default 1; host K/V only, FREETOKEN_QSA_KV_HOST): each layer keeps in VRAM slots the K/V
# rows its decode calls selected lately; a call first copies from the host the rows no slot holds (each token once a
# request), then the attention reads them from their slots: the same values, the same bits. The slots live in the
# prefill staging buffer; every prefill clears their tags
_DECODE_CACHE = os.environ.get("FREETOKEN_QSA_DECODE_CACHE", "1") != "0"
_DECODE_CACHE_SLOTS = int(os.environ.get("FREETOKEN_QSA_DECODE_CACHE_SLOTS", "65536"))


def _resolve_block_topk() -> Callable | None:
    """The in-repo Triton block top-k, or None to fall back on torch.topk."""
    if os.getenv(TORCH_TOPK_ENV, "0") == "1":
        logger.info(f"qsa_sparse block top-k: torch.topk ({TORCH_TOPK_ENV}=1)")
        return None
    try:
        from freetoken.kernel.triton.qsa import qsa_block_topk
    except Exception as exc:
        logger.info(f"qsa_sparse block top-k: torch.topk (triton unavailable: {exc})")
        return None
    logger.info("qsa_sparse block top-k: triton qsa_block_topk")
    return qsa_block_topk


@dataclass
class QSASparseMetadata(BaseAttnMetadata):
    # fmt: off
    is_decode:        bool
    last_indices:     torch.Tensor  # gpu
    qo_indptr_cpu:    torch.Tensor  # cpu pinned int32 [bs+1]
    kv_len_cpu:       torch.Tensor  # cpu pinned int32 [bs]
    # Ragged per-token / per-request addressing. Decode defers these to the static graph
    # buffers (prepare_for_replay) or to a lazy eager snapshot at the first QSA layer.
    token_to_req:     torch.Tensor | None = None  # [T] int32
    cu_seqlens:       torch.Tensor | None = None  # [bs+1] int32
    seq_lens:         torch.Tensor | None = None  # [bs] int32, device_len
    ring_slots:       torch.Tensor | None = None  # [bs] int32, Req.table_idx
    block_table:      torch.Tensor | None = None  # [bs, W//page_size] int32, physical page ids
    live_blocks:      int | None = None           # prefill: complete blocks of the longest request (FREETOKEN_QSA_SELECT_LIVE)
    # Per-forward scatter plans, built once by the first QSA layer and reused by the rest.
    # positions is bound here (not in prepare_metadata) because a capture batch has none yet.
    cmp_rows:         torch.Tensor | None = None  # [T] int32, compressed slab destination
    stage_pages:      torch.Tensor | None = None  # host K/V prefill: the batch's physical pages, staged per layer
    ring_rows:        torch.Tensor | None = None  # [T] int32, flat ring row or -1
    positions:        torch.Tensor | None = None  # [T] int32, logical query positions
    # mrope only, built once per forward: row r of the caches is token r's [cos | sin] (queries) or its group start's (keys)
    rope_rows:        torch.Tensor | None = None  # [T] int32 arange
    q_rope_cache:     torch.Tensor | None = None  # [T, rotary_dim] float32
    k_rope_cache:     torch.Tensor | None = None  # [T, rotary_dim] float32
    # fmt: on

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.last_indices[:bs]


class QSASparseAttnBackend(BaseAttnBackend):
    takes_gate = True  # qsa_forward(gate=...) returns the gated output (FREETOKEN_QSA_FUSED_GATE)
    takes_kv_stored = True  # qsa_forward(kv_stored=True): the caller stored this layer's K/V (FREETOKEN_QK_STORE_KV)

    def __init__(self, config: ModelConfig) -> None:
        from freetoken.kvcache.qsa_pool import QSAKVCache

        args = config.qwen4_args
        assert args is not None, "qsa_sparse backend needs ModelConfig.qwen4_args"
        self.head_dim = config.head_dim
        self.index_heads = args.index_n_heads
        self.token_topk = args.index_budget
        self.kvcache = get_global_ctx().kv_cache
        assert isinstance(self.kvcache, QSAKVCache), (
            f"qsa_sparse backend needs a QSA pool, got {type(self.kvcache).__name__}"
        )
        self.device = self.kvcache.device
        self.dtype = self.kvcache.dtype
        self.index_head_dim = self.kvcache.index_head_dim
        self.ratio = self.kvcache.index_ratio
        self.ring_capacity = self.kvcache.ring_capacity
        self.page_size = get_global_ctx().page_size
        assert self.page_size % self.ratio == 0, (
            f"QSA needs page_size ({self.page_size}) divisible by index_ratio ({self.ratio})"
        )
        self.cmp_page_size = self.page_size // self.ratio
        self.block_topk = self.token_topk // self.ratio
        self.select_width = self.token_topk + self.ratio - 1
        assert self.token_topk % self.ratio == 0, "QSA budget must be a whole number of blocks"
        # The sparse attend kernel bakes 1/sqrt(head_dim) into its exp2 scale.
        assert config.attn_sm_scale in (None, self.head_dim**-0.5), (
            "qsa_sparse serves the default 1/sqrt(head_dim) attention scale only"
        )
        # QSA layer -> index slab slot, in sparse-layer order (the pool's own convention).
        group = self._qsa_group(config)
        self._idx_slot = {lid: i for i, lid in enumerate(group.layer_ids)}
        self.rotary_config = group.rotary_config
        self._index_cos_sin: torch.Tensor | None = None
        self._section_table: torch.Tensor | None = None
        if group.rotary_config.mrope_section is not None:
            from freetoken.layers.rotary import build_section_table

            self._section_table = build_section_table(
                tuple(group.rotary_config.mrope_section), group.rotary_config.mrope_layout
            ).to(self.device)

        self._block_topk_kernel = _resolve_block_topk()
        # decode staging (static buffers under CUDA graphs; eager decode snapshots per step)
        self._graph: dict[str, torch.Tensor] = {}
        self.capture_bs: List[int] = []
        self._capture_rows_per_req = 1
        self._dcache = None
        self._dcache_layers = group.layer_ids
        self._dcache_wanted = _DECODE_CACHE and getattr(self.kvcache, "kv_on_host", False)
        self._dcache_carve = self._dcache_wanted
        self._carve_decode_cache()

    def _carve_decode_cache(self) -> None:
        """FREETOKEN_QSA_DECODE_CACHE's slots and maps, out of the pool's current staging buffer (again after a
        runtime rebuild of the pool, which replaces that buffer and may widen the page table)."""
        from freetoken.kernel.triton.qsa.attend import _DC_MARGIN
        from freetoken.spec_decode import SPEC_M

        carve, self._dcache_carve = self._dcache_carve, False
        if not carve:
            return
        if SPEC_M >= _DC_MARGIN:  # a step's own rows (verify, rejected drafts) must stay out of the cache
            logger.info_rank0(f"QSA decode cache: off ({SPEC_M} verify rows reach its {_DC_MARGIN}-token margin)")
            return
        tokens = self._block_base_view().shape[1] * self.page_size
        self._dcache = self.kvcache.decode_cache(self._dcache_layers, tokens, _DECODE_CACHE_SLOTS,
                                                 SPEC_M * self.select_width)
        logger.info_rank0("QSA decode cache: " + ("off (the staging buffer is too small)" if self._dcache is None
                          else f"{next(iter(self._dcache.values()))[0].shape[0]} tokens a layer"))

    @staticmethod
    def _qsa_group(config: ModelConfig):
        from freetoken.models.config import FullAttentionGroupConfig

        groups = [
            g
            for g in config.attention_groups
            if isinstance(g, FullAttentionGroupConfig) and g.index_ratio > 1
        ]
        assert len(groups) == 1, f"expected one QSA attention group, got {len(groups)}"
        return groups[0]

    # ----- slab views ---------------------------------------------------------------------
    def _cmp_pages(self, slot: int) -> torch.Tensor:
        """The compressed slab as ``[pages, page_size // ratio, 1, dim]``, the score kernel's
        paged layout. The scratch rows past ``cmp_scratch_base`` stay out of the view."""
        rows = self.kvcache.cmp_k_cache(slot)[: self.kvcache.cmp_scratch_base]
        return rows.view(-1, self.cmp_page_size, 1, self.index_head_dim)

    def _index_rope_cache(self) -> torch.Tensor:
        """cos/sin table of the indexer rope: same rotary_dim and frequencies as the main
        attention with ``head_size`` 128 instead of 256, so the attention's own table.

        The table itself (not RotaryEmbedding.forward) because the indexer's norm+rope is one
        fused kernel and the compressed keys rope at their group's position, not the query's."""
        if self._index_cos_sin is None:
            from freetoken.layers.rotary import rope_cos_sin_table

            rotary = self.rotary_config
            with torch.device(self.device):
                self._index_cos_sin = rope_cos_sin_table(
                    self.index_head_dim,
                    rotary.rotary_dim,
                    rotary.max_position,
                    rotary.base,
                    tuple(rotary.scaling.items()) if rotary.scaling else None,
                )
        return self._index_cos_sin

    def _index_rope_rows(self, positions: torch.Tensor) -> torch.Tensor:
        """Per-token indexer cos/sin rows for [3, n] mrope positions."""
        from freetoken.layers.rotary import mrope_cos_sin_rows

        return mrope_cos_sin_rows(self._index_rope_cache(), positions, self._section_table)

    # ----- metadata -----------------------------------------------------------------------
    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs if hasattr(batch, "padded_reqs") else batch.reqs
        seqlens_q = [r.extend_len for r in reqs]
        seqlens_k = [r.device_len for r in reqs]
        is_decode = getattr(batch, "phase", None) == "decode"
        qo_indptr = torch.tensor([0] + seqlens_q, **_CPU_PINNED).cumsum_(0).to(torch.int32)
        kv_len = torch.tensor(seqlens_k, **_CPU_PINNED)
        last = (qo_indptr[1:].to(torch.int32) - 1).to(self.device, non_blocking=True)
        md = QSASparseMetadata(
            is_decode=is_decode,
            last_indices=last,
            qo_indptr_cpu=qo_indptr,
            kv_len_cpu=kv_len,
        )
        batch.attn_metadata = md
        if _SELECT_LIVE and getattr(batch, "phase", None) == "prefill":
            md.live_blocks = max(seqlens_k) // self.ratio
        if not is_decode:
            table_idx = torch.tensor([r.table_idx for r in reqs], **_CPU_PINNED)
            md.cu_seqlens = qo_indptr.to(self.device, non_blocking=True)
            # on device: a CPU repeat_interleave over 2+ requests starts the OpenMP pool on every verify step
            md.token_to_req = torch.repeat_interleave(
                torch.arange(len(reqs), dtype=torch.int32, device=self.device),
                md.cu_seqlens.diff(),
                output_size=sum(seqlens_q),
            )
            md.seq_lens = kv_len.to(self.device, non_blocking=True)
            md.ring_slots = table_idx.to(self.device, non_blocking=True)
            md.block_table = self._block_table(md.ring_slots.to(torch.int64))
        # Decode addressing is DEFERRED: a graph-bound step stages it into the static
        # buffers (prepare_for_replay), an eager step snapshots at the first QSA layer.

    def _block_base_view(self) -> torch.Tensor:
        """Every-``page_size``-th column of the page table: the per-page base slots. A strided
        VIEW, so gathering rows through it materializes only [bs, W/page_size]."""
        return get_global_ctx().page_table[:, :: self.page_size]

    def _block_table(self, table_idx: torch.Tensor) -> torch.Tensor:
        return (self._block_base_view().index_select(0, table_idx) // self.page_size).to(
            torch.int32
        )

    def _stage_decode(self, md: QSASparseMetadata, bs: int, table_idx: torch.Tensor, m: int = 1) -> None:
        """Copy this step's addressing into the static graph buffers and point the metadata
        at them (restage-per-replay, m3/dsa precedent)."""
        self._graph["block_table"][:bs].copy_(
            self._block_base_view().index_select(0, table_idx) // self.page_size
        )
        self._graph["kvlen"][:bs].copy_(md.kv_len_cpu.to(self.device, non_blocking=True))
        self._graph["table_idx"][:bs].copy_(table_idx)
        self.stage_static(md, bs, m)

    def stage_static(self, md: QSASparseMetadata, bs: int, m: int = 1) -> None:
        """Point the decode metadata at the static graph buffers (filled by ``_stage_decode``, or by the step-inputs
        kernel of engine/step_inputs.py from ``static_targets``)."""
        md.block_table = self._graph["block_table"][:bs]
        md.seq_lens = self._graph["kvlen"][:bs]
        md.ring_slots = self._graph["table_idx"][:bs]
        md.token_to_req = self._graph[f"token_to_req{m}"][: bs * m]
        md.cu_seqlens = self._graph[f"cu_seqlens{m}"][: bs + 1]

    def static_targets(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """(block table, K/V lengths, ring slots, page size): the buffers ``_stage_decode`` fills."""
        return self._graph["block_table"], self._graph["kvlen"], self._graph["table_idx"], self.page_size

    def _snapshot_decode(self, md: QSASparseMetadata, batch: Batch) -> None:
        """Eager decode (not graph-staged): this step's rows, once per forward. The live
        page-table row may mutate for the next batch while this one runs, so gather now."""
        reqs = batch.padded_reqs if hasattr(batch, "padded_reqs") else batch.reqs
        bs = len(reqs)
        table_idx = torch.tensor([r.table_idx for r in reqs], **_CPU_PINNED)
        md.ring_slots = table_idx.to(self.device, non_blocking=True)
        md.block_table = self._block_table(md.ring_slots.to(torch.int64))
        md.seq_lens = md.kv_len_cpu.to(self.device, non_blocking=True)
        rows = torch.arange(bs, dtype=torch.int32, device=self.device)
        m = rows_of(batch)
        md.token_to_req = rows.repeat_interleave(m) if m > 1 else rows
        md.cu_seqlens = torch.arange(bs + 1, dtype=torch.int32, device=self.device) * m

    # ----- dense layers -------------------------------------------------------------------
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
        attn_spec: AttentionSpec | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "qsa_sparse serves QSA layers only (Qwen3.8-Flash-Next has no dense attention "
            "layer); the QSA layer calls qsa_forward"
        )

    # ----- QSA layers ---------------------------------------------------------------------
    def qsa_forward(
        self,
        q: torch.Tensor,  # [T, HQ, D]
        k: torch.Tensor,  # [T, KVH * D]
        v: torch.Tensor,  # [T, KVH * D]
        index,  # models.qwen4_exp.attention.QSAIndexerInputs
        layer_id: int,
        batch: Batch,
        kv_only: bool = False,
        gate: torch.Tensor | None = None,
        kv_stored: bool = False,
    ) -> torch.Tensor | None:
        from freetoken.kernel.triton.qsa import qsa_sparse_paged_attention

        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        slot = self._idx_slot[layer_id]
        if not kv_stored:
            self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
        if md.block_table is None:
            self._snapshot_decode(md, batch)
        if slot == 0 or md.cmp_rows is None:
            # Rebuilt at the first QSA layer of every forward, not cached on the metadata: a
            # capture batch runs its warmup and its capture through ONE metadata object, and a
            # cached plan would bake the warmup's addresses into the graph.
            self._plan_index_writes(md, batch)

        q_index = self._update_index_cache(index, md, slot, queries=not kv_only)
        if kv_only:  # the K/V and the index keys are written: nothing reads this pass's output
            return None
        int8 = self.kvcache.kv_int8
        k_cache, v_cache = self.kvcache.k_cache(layer_id), self.kvcache.v_cache(layer_id)
        indices = self._select(index, md, slot, q_index)
        if self._dcache_carve:
            self._carve_decode_cache()
        if not md.is_decode and self._dcache is not None and (slot == 0 or md.stage_pages is None):
            self.kvcache.decode_cache_invalidate()
        if not md.is_decode and getattr(self.kvcache, "kv_on_host", False):
            # host K/V (FREETOKEN_QSA_KV_HOST): a prefill's rows select most of the history, so the layer's pages in
            # use come to VRAM once (whole 32 KB pages at PCIe speed) instead of every row reading across PCIe
            if slot == 0 or md.stage_pages is None:
                n = ((md.kv_len_cpu + self.page_size - 1) // self.page_size).tolist()
                md.stage_pages = torch.cat([md.block_table[i, :c] for i, c in enumerate(n)])
            k_cache, v_cache = self.kvcache.staged_kv(layer_id, md.stage_pages, indices, md.token_to_req,
                                                      md.block_table)
        return qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            indices,
            md.block_table,
            md.token_to_req,
            torch.empty_like(q),
            k_scale=self.kvcache.k_scale(layer_id) if int8 else None,
            v_scale=self.kvcache.v_scale(layer_id) if int8 else None,
            decode=md.is_decode,
            kv_host=md.is_decode and getattr(self.kvcache, "kv_on_host", False),
            gate=gate,
            dcache=self._decode_cache(layer_id, md) if md.is_decode and self._dcache is not None else None,
        )

    def _decode_cache(self, layer_id: int, md: QSASparseMetadata):
        from freetoken.kernel.triton.qsa.attend import DecodeCache

        k, v, tag, stamp, slot, hand, cnt, ctl = self._dcache[layer_id]
        return DecodeCache(k=k, v=v, tag=tag, stamp=stamp, slot=slot, hand=hand, cnt=cnt, ctl=ctl,
                           seq_lens=md.seq_lens, ring=md.ring_slots)

    def _plan_index_writes(self, md: QSASparseMetadata, batch: Batch) -> None:
        """Per-token slab row and ring row for this forward; the other QSA layers reuse it
        (it is layer-invariant). Pure device arithmetic: no host sync, graph-capturable."""
        md.positions = batch.positions
        if _PLAN_KERNEL:
            from freetoken.kernel.triton.qsa.plan import qsa_plan_index_writes

            rope = None
            if self._section_table is not None:
                rope = batch.get_attn_positions()
            md.cmp_rows, md.ring_rows, rope_rows, q_rope, k_rope = qsa_plan_index_writes(
                batch.out_loc, batch.positions, md.token_to_req, md.ring_slots, md.cu_seqlens, self.ratio,
                self.ring_capacity, self.kvcache.cmp_scratch_base, rope,
                self.kvcache.rope_positions if rope is not None else None, self._section_table,
                self._index_rope_cache() if rope is not None else None)
            if rope is not None:
                md.rope_rows, md.q_rope_cache, md.k_rope_cache = rope_rows, q_rope, k_rope
            return
        out_loc = batch.out_loc.to(torch.int64)
        positions = batch.positions.to(torch.int64)
        if self._section_table is not None:
            rope_positions = batch.get_attn_positions()
            if rope_positions.dim() == 1:
                rope_positions = rope_positions.unsqueeze(0).expand(3, -1)
            rope_positions = rope_positions.to(torch.int32)
            self.kvcache.rope_positions.index_copy_(0, out_loc, rope_positions.t().contiguous())
            # groups are ratio-aligned within a page, so the group start is the slot rounded down
            first_pos = self.kvcache.rope_positions.index_select(0, out_loc - out_loc % self.ratio).t()
            md.rope_rows = torch.arange(out_loc.numel(), dtype=torch.int32, device=self.device)
            md.q_rope_cache = self._index_rope_rows(rope_positions)
            md.k_rope_cache = self._index_rope_rows(first_pos)
        rows = torch.arange(out_loc.numel(), device=self.device)
        req = md.token_to_req.to(torch.int64)
        slots = md.ring_slots.to(torch.int64).index_select(0, req)
        # out_loc % page_size == position % page_size and index_ratio divides page_size, so a
        # group closes exactly on out_loc % index_ratio == index_ratio - 1.
        closing = out_loc % self.ratio == self.ratio - 1
        scratch = self.kvcache.cmp_scratch_base + slots
        md.cmp_rows = torch.where(closing, out_loc // self.ratio, scratch).to(torch.int32)
        # Only the last ring_capacity rows of a request survive to the next forward; the rest
        # are masked off instead of dumped somewhere (vLLM rule).
        ends = md.cu_seqlens.to(torch.int64).index_select(0, req + 1)
        keep = rows >= ends - self.ring_capacity
        ring_row = slots * self.ring_capacity + positions % self.ring_capacity
        md.ring_rows = torch.where(keep, ring_row, torch.full_like(ring_row, -1)).to(
            torch.int32
        )

    def _update_index_cache(self, index, md: QSASparseMetadata, slot: int, queries: bool = True) -> torch.Tensor | None:
        """Compress each closing group into the slab, then refresh the pending ring. FREETOKEN_QSA_FUSED_WRITES (and
        ``queries``): the indexer queries' norm+rope in the same launch, returned for ``_select``."""
        from freetoken.kernel.triton.qsa import (
            qsa_compress_groups,
            qsa_index_norm_rope,
            qsa_index_writes,
            qsa_store_rows,
        )

        rows = index.k.shape[0]
        ring = self.kvcache.pending_ring(slot)
        pooled = self._scratch("pooled", rows, self.index_head_dim, dtype=self.dtype)
        first = self._scratch("first_pos", rows, dtype=torch.int32)
        # a decode step has the same rows for each request; few enough, no group reads a ring row this step writes
        pool = None
        if (_FUSED_POOL and _FUSED_WRITES and queries and md.is_decode
                and rows <= (self.ring_capacity - self.ratio + 1) * md.ring_slots.shape[0]):
            pool = (md.ring_slots, md.token_to_req, md.cu_seqlens, md.positions, self.ratio, first)
        else:
            qsa_compress_groups(
                index.k,
                ring,
                md.ring_slots,
                md.token_to_req,
                md.cu_seqlens,
                md.positions,
                self.ratio,
                pooled,
                first,
            )
        if md.k_rope_cache is None:
            rope_positions, rope_cache = first, self._index_rope_cache()
        else:
            rope_positions, rope_cache = md.rope_rows, md.k_rope_cache
        if _FUSED_WRITES and queries:
            q, q_index, q_positions, q_rope = self._index_queries(index, md)
            # the ring store after the compression read, as below: the launch's parts touch disjoint memory
            qsa_index_writes(pooled, rope_positions, rope_cache, index.k_norm_weight, self.kvcache.cmp_k_cache(slot),
                             md.cmp_rows, q, q_positions, q_rope, index.q_norm_weight, q_index.view(-1, self.index_head_dim),
                             self.index_heads, ring, md.ring_rows, index.k, index.eps, pool=pool)
            return q_index
        qsa_index_norm_rope(
            pooled,
            rope_positions,
            rope_cache,
            index.k_norm_weight,
            index.eps,
            self.kvcache.cmp_k_cache(slot),
            dest_rows=md.cmp_rows,
        )
        # After the compression read: the ring rows this forward overwrites are exactly the
        # ones a straddling group just consumed.
        qsa_store_rows(ring, md.ring_rows, index.k)
        return None

    def _index_queries(self, index, md: QSASparseMetadata):
        """The indexer queries' norm+rope operands: (input, output scratch, rope rows, rope cache)."""
        q_index = self._scratch(
            "q_index", index.q.shape[0], self.index_heads, self.index_head_dim, dtype=self.dtype
        )
        if md.q_rope_cache is None:
            rope_positions, rope_cache = md.positions, self._index_rope_cache()
        else:
            rope_positions, rope_cache = md.rope_rows, md.q_rope_cache
        q = index.q if not index.q.is_contiguous() else index.q.view(-1, self.index_head_dim)
        return q, q_index, rope_positions, rope_cache

    def _select(self, index, md: QSASparseMetadata, slot: int, q_index: torch.Tensor | None = None) -> torch.Tensor:
        """Score complete visible blocks, take the top-k, expand them to token indices. ``q_index``: the queries
        already normed and roped (FREETOKEN_QSA_FUSED_WRITES)."""
        from freetoken.kernel.triton.qsa import (
            expand_qsa_block_indices,
            qsa_index_norm_rope,
            qsa_mqa_paged,
        )

        rows = index.q.shape[0]
        positions = md.positions
        if q_index is None:
            q, q_index, rope_positions, rope_cache = self._index_queries(index, md)
            qsa_index_norm_rope(
                q,
                rope_positions,
                rope_cache,
                index.q_norm_weight,
                index.eps,
                q_index.view(-1, self.index_head_dim),
                heads=self.index_heads,
            )
        cmp_pages = self._cmp_pages(slot)
        columns = md.block_table.shape[1] * self.cmp_page_size
        if md.live_blocks is not None:
            columns = min([columns, *(w for w in _SELECT_WIDTHS if w >= md.live_blocks)])
        indices = self._scratch("indices", rows, self.select_width, dtype=torch.int32)
        rows_per_chunk = max(1, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1))
        for start in range(0, rows, rows_per_chunk):
            end = min(start + rows_per_chunk, rows)
            chunk = slice(start, end)
            logits = self._scratch("logits", end - start, columns, dtype=torch.float32)
            visible = self._scratch("visible", end - start, dtype=torch.int32)
            qsa_mqa_paged(
                q_index[chunk],
                cmp_pages,
                md.block_table,
                md.token_to_req[chunk],
                positions[chunk],
                md.seq_lens,
                self.ratio,
                logits,
                visible,
                one_request=md.block_table.shape[0] == 1,
            )
            blocks = self._scratch("blocks", end - start, self.block_topk, dtype=torch.int32)
            expand = (positions[chunk], md.seq_lens, md.token_to_req[chunk], self.ratio, self.token_topk,
                      indices[chunk])
            if not self._top_blocks(logits, visible, blocks, expand):
                expand_qsa_block_indices(blocks, *expand)
        return indices

    def _top_blocks(
        self,
        logits: torch.Tensor,
        visible: torch.Tensor,
        blocks: torch.Tensor,
        expand: tuple | None = None,
    ) -> bool:
        """Top ``block_topk`` complete blocks per row, row-relative, -1 padded; whether the kernel also expanded them
        (``expand``: expand_qsa_block_indices' other arguments, FREETOKEN_QSA_TOPK_EXPAND)."""
        assert blocks.shape == (logits.shape[0], self.block_topk), (
            f"qsa block top-k output must be [rows, {self.block_topk}], got {tuple(blocks.shape)}"
        )
        if self._block_topk_kernel is not None:
            scratch_width = self._topk_scratch_width(logits.shape[1])
            scratch = (
                self._scratch("topk_scratch", logits.shape[0], scratch_width, dtype=torch.int32)
                if scratch_width
                else None
            )
            return bool(self._block_topk_kernel(logits, visible, blocks, scratch, expand))
        # The score kernel only writes columns below visible_blocks; mask the rest so a
        # stale row cannot win a slot. Real block scores are relu sums, never -inf.
        columns = logits.shape[1]
        column = torch.arange(columns, dtype=torch.int32, device=logits.device)
        logits.masked_fill_(column.unsqueeze(0) >= visible.unsqueeze(1), -float("inf"))
        width = min(self.block_topk, columns)
        values, chosen = torch.topk(logits, width, dim=-1)
        blocks[:, :width] = torch.where(values > -float("inf"), chosen.to(torch.int32), -1)
        if width < self.block_topk:
            blocks[:, width:] = -1
        return False

    def _topk_scratch_width(self, columns: int) -> int:
        """int32 columns per row the block top-k wants as scratch, 0 when it wants none."""
        if self._block_topk_kernel is None:
            return 0
        from freetoken.kernel.triton.qsa import qsa_block_topk_scratch_width

        return qsa_block_topk_scratch_width(columns, self.block_topk)

    # ----- scratch ------------------------------------------------------------------------
    def _scratch(self, name: str, rows: int, *shape: int, dtype: torch.dtype) -> torch.Tensor:
        """A per-forward transient: the static decode buffer when it is wide enough (so a
        captured graph keeps one address), otherwise a fresh allocation."""
        buffer = self._graph.get(name)
        if buffer is not None and rows <= buffer.shape[0] and buffer.shape[1:] == shape:
            return buffer[:rows]
        return torch.empty((rows, *shape), dtype=dtype, device=self.device)

    # ----- CUDA graph (decode) --------------------------------------------------------------
    def init_capture_graph(self, max_seq_len: int, bs_list: List[int], rows_per_req: int = 1) -> None:
        self.capture_bs = sorted(bs_list)
        self._capture_rows_per_req = rows_per_req
        max_reqs = max(bs_list)
        # query rows per request: spec_decode's row counts (SPEC_MS), a verify family's rows_per_req, 1 always
        row_counts = sorted(set(SPEC_MS) | {1, rows_per_req})
        rows = max_reqs * max(row_counts)
        width = get_global_ctx().page_table.shape[1]
        pages = -(-width // self.page_size)
        columns = pages * self.cmp_page_size
        chunk = max(1, min(rows, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1)))
        topk_scratch = self._topk_scratch_width(columns)

        def empty(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, device=self.device)

        self._graph = {
            "block_table": torch.zeros((max_reqs, pages), dtype=torch.int32, device=self.device),
            "kvlen": torch.zeros(max_reqs, dtype=torch.int32, device=self.device),
            "table_idx": torch.zeros(max_reqs, dtype=torch.int32, device=self.device),
            # one set per row count a step may run (1 always: a batch without spec rows runs one)
            **{f"token_to_req{m}": torch.arange(max_reqs, dtype=torch.int32, device=self.device).repeat_interleave(m)
               for m in row_counts},
            **{f"cu_seqlens{m}": torch.arange(max_reqs + 1, dtype=torch.int32, device=self.device) * m
               for m in row_counts},
            "logits": empty(chunk, columns, dtype=torch.float32),
            "visible": empty(rows, dtype=torch.int32),
            "blocks": empty(rows, self.block_topk, dtype=torch.int32),
            "indices": empty(rows, self.select_width, dtype=torch.int32),
            "pooled": empty(rows, self.index_head_dim, dtype=self.dtype),
            "first_pos": empty(rows, dtype=torch.int32),
            "q_index": empty(rows, self.index_heads, self.index_head_dim, dtype=self.dtype),
        }
        if topk_scratch:
            self._graph["topk_scratch"] = empty(chunk, topk_scratch, dtype=torch.int32)

    def prepare_for_capture(self, batch: Batch) -> None:
        self.prepare_metadata(batch)
        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        bs = batch.size
        dummy = torch.full(
            (bs,), batch.padded_reqs[0].table_idx, dtype=torch.int64, device=self.device
        )
        self._stage_decode(md, bs, dummy, rows_of(batch))

    def prepare_for_replay(self, batch: Batch) -> None:
        md = batch.attn_metadata
        assert isinstance(md, QSASparseMetadata)
        assert batch.active_table_idx is not None, "graph batch is missing its page-table rows"
        self._stage_decode(md, batch.padded_size, batch.active_table_idx.to(torch.int64), rows_of(batch))

    def reset_capture(self) -> None:
        super().reset_capture()
        self._graph = {}
        if self._dcache_wanted:  # a runtime rebuild follows: carve the decode cache anew from the new pool
            self._dcache, self._dcache_carve = None, True


__all__ = ["QSASparseAttnBackend", "QSASparseMetadata"]
