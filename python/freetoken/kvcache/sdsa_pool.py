"""Mistral 5 Nano SDSA KV pool: paged MQA K/V + a 132-byte indexer key slab.

The K/V rows are BF16 (N2.3 bring-up; the reference fp8_ds_mla KV format is P4), one KV
head replicated on every TP rank by ``MHAKVCache``'s ``allow_replicate=True`` head rule,
page size 64. Each SDSA layer also owns a per-token indexer key slab of 132-byte rows:
128 E4M3 codes followed by one fp32 power-of-two scale (``reference.py:
write_indexer_k_rows``). The slab is addressed by the same flat token slots as the K/V
pool (``out_loc``), so page sharing and eviction cover it for free.
"""

from __future__ import annotations

import os
from typing import ClassVar, Sequence

import torch

from .format import FP8_DS_MLA, NONE, KVFormat
from .mha_pool import MHAKVCache

INDEXER_ROW_BYTES = 132
SDSA_PAGE_SIZE = 64
SDSA_KV_HOST_ENV = "FREETOKEN_SDSA_KV_HOST"
# FREETOKEN_SDSA_STAGE_SELECTED=1: with the host K/V, a prefill stages only the K/V rows its
# attention selects into a one-layer VRAM staging buffer (whole pages at the same physical ids)
# instead of reading every selected row across PCIe; the same rows, the same bits (off until
# measured on the 1M profile).
SDSA_STAGE_ENV = "FREETOKEN_SDSA_STAGE_SELECTED"
_SDSA_STAGE_SELECTED = os.environ.get(SDSA_STAGE_ENV, "0") == "1"


def sdsa_kv_host_enabled() -> bool:
    return os.environ.get(SDSA_KV_HOST_ENV) == "1"


class SDSAKVCache(MHAKVCache):
    """Paged BF16 or fp8 MQA K/V + uint8 132-byte indexer key rows per SDSA layer."""

    host_tier_supported = False
    kv_formats: ClassVar[frozenset[str]] = frozenset({NONE.name, FP8_DS_MLA.name})
    supports_quantized_kv_tp = True

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        index_head_dim: int,
        num_index_layers: int,
        layer_ids: Sequence[int] | None = None,
        kv_format: KVFormat = NONE,
    ) -> None:
        if page_size != SDSA_PAGE_SIZE:
            raise ValueError(f"SDSAKVCache needs page_size={SDSA_PAGE_SIZE}, got {page_size}")
        if index_head_dim != 128:
            raise ValueError(f"SDSAKVCache indexer rows need index_head_dim=128, got {index_head_dim}")
        if layer_ids is not None and num_index_layers != len(layer_ids):
            raise ValueError(
                f"SDSAKVCache num_index_layers={num_index_layers} != len(layer_ids)={len(layer_ids)}"
            )
        self._index_head_dim = index_head_dim
        self._num_index_layers = num_index_layers
        self._index_k_buffer: torch.Tensor | None = None
        self._staging: torch.Tensor | None = None
        self._stage_mark: torch.Tensor | None = None
        self._stage_stamp = 0
        super().__init__(
            num_kv_heads=num_kv_heads,
            num_layers=num_layers,
            head_dim=head_dim,
            num_pages=num_pages,
            page_size=page_size,
            dtype=dtype,
            device=device,
            layer_ids=layer_ids,
            kv_format=kv_format,
        )

    @classmethod
    def kv_cost(cls, config):
        # FREETOKEN_SDSA_KV_HOST=1: the K/V slab lives in pinned device-mapped host memory (zero-copy over PCIe), while
        # the small FP8 indexer slab and an fp8 slab's scales (16 bytes a token and layer) stay in VRAM.
        # Price only the VRAM half so the planner keeps the expert cache and the index slab.
        if not sdsa_kv_host_enabled():
            return super().kv_cost(config)
        from freetoken.attention import AttnType
        from .base import _local_kv_heads, spec_kv_bytes_per_token

        fmt = getattr(config, "kv_format", NONE)
        per_token = 0
        for spec in config.model_config.kv_cache_group_specs():
            if spec.is_swa:
                continue
            per_token += spec_kv_bytes_per_token(spec, config, fmt)
            if spec.attn_type is AttnType.SDSA:
                heads = _local_kv_heads(spec, config)
                kv_bytes = 2 * heads * fmt.elem_dim(spec.head_dim) * fmt.elem_tensor_dtype(config.dtype).itemsize
                per_token -= kv_bytes * spec.num_layers
                if _SDSA_STAGE_SELECTED:
                    # one layer's K + V staged in VRAM (reused across the SDSA layers), at the same physical pages
                    per_token += kv_bytes
        return per_token * config.page_size, 0, config.page_size, 0

    def _new_kv_buffer(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        if sdsa_kv_host_enabled():
            from freetoken.kernel.host_mapped import host_mapped_empty

            return host_mapped_empty(shape, dtype, device)
        return super()._new_kv_buffer(shape, dtype, device)

    @property
    def kv_on_host(self) -> bool:
        return sdsa_kv_host_enabled()

    @property
    def has_staging(self) -> bool:
        return self._staging is not None

    def staged_kv(self, layer_id: int, pages: torch.Tensor, indices: torch.Tensor | None = None,
                  token_to_req: torch.Tensor | None = None, block_table: torch.Tensor | None = None):
        """Copy the pages (or only the rows ``indices`` select) of this layer's host K/V into the
        VRAM staging buffer and return its K and V views, indexed by the same physical page ids."""
        from freetoken.kernel.triton.qsa.stage import stage_pages, stage_selected_pages

        if self._staging is None:
            return self.k_cache(layer_id), self.v_cache(layer_id)
        dense = self._dense(layer_id)
        src_k, src_v, (dst_k, dst_v) = self._k_buffer[dense], self._v_buffer[dense], self._staging
        if self.kv_format.quantized:  # fp8 codes, copied by words
            src_k, src_v, dst_k, dst_v = (t.view(torch.int32) for t in (src_k, src_v, dst_k, dst_v))
        if indices is not None:
            if self._stage_mark is None:
                self._stage_mark = torch.zeros(self._staging.shape[1] * self._staging.shape[2],
                                               dtype=torch.int32, device=self._device)
            self._stage_stamp += 1
            if self._stage_stamp >= 1 << 30:
                self._stage_mark.zero_()
                self._stage_stamp = 1
            stage_selected_pages(src_k, dst_k, src_v, dst_v, pages, indices,
                                 token_to_req, block_table, self._stage_mark, self._stage_stamp)
        else:
            stage_pages(src_k, dst_k, pages)
            stage_pages(src_v, dst_v, pages)
        return self._staging[0], self._staging[1]

    def _alloc(self, num_storage_layers: int, num_pages: int, page_size: int, local_kv_heads: int) -> None:
        super()._alloc(num_storage_layers, num_pages, page_size, local_kv_heads)
        self._index_k_buffer = torch.zeros(
            (self._num_index_layers, num_pages * page_size, INDEXER_ROW_BYTES),
            dtype=torch.uint8,
            device=self._device,
        )
        self._staging = None
        self._stage_mark = None
        self._stage_stamp = 0
        if _SDSA_STAGE_SELECTED and sdsa_kv_host_enabled():
            _, _, pages, page_size, heads, head_dim = self._kv_buffer.shape
            self._staging = torch.empty((2, pages, page_size, heads, head_dim),
                                        dtype=self._kv_buffer.dtype, device=self._device)

    def rebuild(self, num_pages: int) -> None:
        # Release the index slab and staging too before the base rebuild reallocates both tiers.
        self._index_k_buffer = None
        self._staging = None
        self._stage_mark = None
        super().rebuild(num_pages)

    def index_k_rows(self, layer_id: int) -> torch.Tensor:
        """One SDSA layer's indexer rows ``[num_pages * page_size, 132]`` uint8."""
        assert self._index_k_buffer is not None
        return self._index_k_buffer[self._dense(layer_id)]

    def store_index_rows(self, rows: torch.Tensor, out_loc: torch.Tensor, layer_id: int) -> None:
        """Scatter ``rows`` [T, 132] uint8 into this layer's slab at flat token slots ``out_loc``."""
        assert rows.dtype == torch.uint8 and rows.shape[-1] == INDEXER_ROW_BYTES, (rows.shape, rows.dtype)
        if rows.numel() == 0:
            return
        self.index_k_rows(layer_id).index_copy_(0, out_loc.to(torch.int64), rows)

    def unit_bytes(self) -> tuple[int, int]:
        kv, swa = super().unit_bytes()
        tokens = int(self._kv_buffer.shape[2]) * int(self._kv_buffer.shape[3])
        if self._index_k_buffer is not None and tokens:
            kv += int(self._index_k_buffer.numel() * self._index_k_buffer.element_size()) // tokens
        return kv, swa


__all__ = ["SDSAKVCache", "INDEXER_ROW_BYTES", "SDSA_PAGE_SIZE", "SDSA_KV_HOST_ENV", "SDSA_STAGE_ENV"]
