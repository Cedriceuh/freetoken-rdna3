"""QSA full-attention layer for Qwen3.8-Flash-Next (12 of 48 layers).

Gated GQA (24 q heads / 2 kv heads / head_dim 256, per-head zero-centered q/k norms, partial NeoX
rope over 64 dims, ``q_proj`` twice as wide for the output gate) plus the weights of the QSA
indexer (``index_qk_proj`` [640, 2560] = 4 index q heads x 128 then 1 index k head x 128, and the
two per-head index norms).

Model/backend split, same shape as MiniMax-M3's ``bsa_forward``: the layer owns the weights and
hands the backend the RAW index projections; the backend owns everything stateful (compressed key
slab, pending ring, scoring, top-k, expansion, sparse attend). The index k norm runs AFTER the
fp32 mean over each group of ``index_ratio`` raw keys, so it cannot be applied here -- both index
norm weights travel with the call (:class:`QSAIndexerInputs`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch
from freetoken.core import get_global_ctx
from freetoken.distributed import DistributedCommunicator, get_tp_info
from freetoken.distributed.split import attn_local_heads, attn_owner
from freetoken.layers import BaseOP, GemmaPlusOneRMSNorm, LinearColParallelMerged, LinearOProj, LinearReplicated
from freetoken.layers.rotary import get_rope
from freetoken.kernel.triton.attn_gate import sigmoid_gate_mul
from freetoken.kernel.triton.qk_norm_rope import qk_norm_rope
from freetoken.moe import prefill_hooks
from freetoken.utils import nvtx_annotate

if TYPE_CHECKING:
    from freetoken.core import Batch
    from freetoken.models.config import ModelConfig


# FREETOKEN_FEWER_COPIES (default 1 on ROCm, 0 elsewhere): q / k normalized where the projection wrote them, the output
# gate applied in one kernel (layers/linear_attn/gdn.py: the gated norm reads z in place); the same bits, fewer launches.
# Off elsewhere: flashinfer's gemma_rmsnorm takes 2D inputs only, and the bits were checked on ROCm's Triton only
_FEWER_COPIES = os.environ.get("FREETOKEN_FEWER_COPIES", "1" if torch.version.hip is not None else "0") == "1"
# FREETOKEN_QSA_FUSED_GATE (default 1, with FREETOKEN_FEWER_COPIES): the output gate applied by the QSA backend, in the
# attention's split merge when it has one (decode), instead of a launch of its own; the same ops, the same bits
_FUSED_GATE = os.environ.get("FREETOKEN_QSA_FUSED_GATE", "1") != "0"
# FREETOKEN_QK_NORM_ROPE: the q and k norms and the rope in one launch (kernel/triton/qk_norm_rope.py), the same bits
_QK_NORM_ROPE = os.environ.get("FREETOKEN_QK_NORM_ROPE", "1") == "1"
# FREETOKEN_QK_STORE_KV (default 1): the k heads' programs of the fused norms + rope also store their k row and v into
# the K/V cache (the store kernel's copy: the same values), and the backend skips its store: one launch fewer a QSA layer
_QK_STORE_KV = os.environ.get("FREETOKEN_QK_STORE_KV", "1") == "1"


@dataclass(frozen=True)
class QSAIndexerInputs:
    """Everything the QSA backend needs from the indexer for one layer's forward.

    Frozen contract. ``q``/``k`` are the raw ``index_qk_proj`` slices: no norm, no rope. The
    backend applies, per HF ``Qwen4ExpTextQSAIndexer`` (modeling_qwen4_exp.py:611)::

        q_h    = rope64(rmsnorm(q_h) * (1 + q_norm_weight), pos = query position)
        kbar_b = rope64(rmsnorm(mean_fp32(k[4b:4b+4])) * (1 + k_norm_weight), pos = 4b)
        s_b    = sum_h relu(<q_h, kbar_b>) / sqrt(index_head_dim)

    and the pending ring stores ``k`` PRE-norm and PRE-rope, because a group's mean is only final
    once all ``index_ratio`` members exist. rope64 is ``get_rope(index_head_dim,
    config.rotary_config.rotary_dim, ...)`` -- the same frequencies as the main attention, a
    different ``head_size``, so the backend builds its own (cached) instance.
    """

    q: torch.Tensor  # [T, index_n_heads, index_head_dim]
    k: torch.Tensor  # [T, index_head_dim]
    q_norm_weight: torch.Tensor  # [index_head_dim], zero-centered: scale is (1 + w), fp32
    k_norm_weight: torch.Tensor  # [index_head_dim], zero-centered
    eps: float


class QSAAttentionBackend(Protocol):
    """The hook ``Qwen4ExpAttention`` calls; ``attention/qsa_sparse.py`` implements it.

    ``q`` is [T, num_qo_heads, head_dim] and ``k``/``v`` are [T, num_kv_heads*head_dim], all post
    norm+rope and in the model dtype; the return is [T, num_qo_heads, head_dim] (the layer applies
    the output gate and ``o_proj``). ``layer_id`` is the decoder layer id; the backend maps it to
    its own sparse-layer slot. Everything else -- KV store, per-request lengths, page rows -- comes
    from ``batch`` exactly as for ``BaseAttnBackend.forward``. ``kv_only``: store the K/V (and the
    index keys) and return None.
    """

    def qsa_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index: QSAIndexerInputs,
        layer_id: int,
        batch: Batch,
        kv_only: bool = False,
    ) -> torch.Tensor | None: ...


class Qwen4ExpIndexer(BaseOP):
    """QSA indexer weights (checkpoint prefix ``self_attn.indexer``); the scoring lives in the backend."""

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = "") -> None:
        args = config.qwen4_args
        self.layer_id = layer_id
        self.num_heads = args.index_n_heads
        self.num_kv_heads = args.index_kv_heads
        self.head_dim = args.index_head_dim
        self.eps = config.rms_norm_eps
        self._split = [self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim]
        self.index_qk_proj = LinearReplicated(
            args.hidden_size, sum(self._split), has_bias=False, output_sizes=self._split,
            quant_config=config.quant, prefix=f"{prefix}.index_qk_proj",
        )
        self.q_layernorm = GemmaPlusOneRMSNorm(self.head_dim, eps=self.eps)
        self.k_layernorm = GemmaPlusOneRMSNorm(self.head_dim, eps=self.eps)

    def forward(self, x: torch.Tensor) -> QSAIndexerInputs:
        return self.inputs(self.index_qk_proj.forward(x))

    def inputs(self, qk: torch.Tensor) -> QSAIndexerInputs:
        """``index_qk_proj``'s output as the backend takes it."""
        q, k = qk.split(self._split, dim=-1)
        if _FEWER_COPIES:  # the indexer kernels read both where the projection wrote them (row / head strides)
            return QSAIndexerInputs(
                q=q.reshape(-1, self.num_heads, self.head_dim), k=k.reshape(-1, self.head_dim),
                q_norm_weight=self.q_layernorm.weight, k_norm_weight=self.k_layernorm.weight, eps=self.eps,
            )
        return QSAIndexerInputs(
            q=q.reshape(-1, self.num_heads, self.head_dim).contiguous(),
            k=k.reshape(-1, self.head_dim).contiguous(),
            q_norm_weight=self.q_layernorm.weight,
            k_norm_weight=self.k_layernorm.weight,
            eps=self.eps,
        )


class Qwen4ExpAttention(BaseOP):
    """Gated GQA with a QSA indexer::

        q, gate = chunk(q_proj(x).view(-1, num_q, 2*head_dim), 2, -1)
        q, k    = rope(q_norm(q), k_norm(k_proj(x)))          # first rotary_dim dims
        o       = backend.qsa_forward(q, k, v_proj(x), indexer(x), layer_id, batch)
        out     = o_proj(o * sigmoid(gate))

    q/k/v are one merged GEMM (``qkv_proj``, split ``[num_q*head_dim*2, kv, kv]``); the checkpoint
    ships ``q_proj``/``k_proj``/``v_proj`` separately, so the loader concatenates along dim 0.
    Other keys keep the checkpoint names: ``o_proj.weight``, ``q_norm.weight``, ``k_norm.weight``
    (both zero-centered, loaded RAW), ``indexer.*``.
    """

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = "") -> None:
        self.layer_id = layer_id
        tp_size = get_tp_info().size
        # Head counts and every width derived from them are RANK-LOCAL: `qkv_proj` shards its declared
        # outputs, so the split applied to the GEMM result must be the local one. The KV pool divides
        # the same way (`attn_local_heads`: the even share, or all / none under FREETOKEN_ATTN_RANK).
        self.num_q = attn_local_heads(config.num_qo_heads)
        self.num_kv = attn_local_heads(config.num_kv_heads, allow_replicate=True)
        self.head_dim = config.head_dim
        self._absent = self.num_q == 0
        if self._absent:
            # FREETOKEN_ATTN_RANK names another rank: no weights, no K/V here; this rank adds zeros to the all-reduce
            # of the output so that every rank still runs the same collectives
            self._comm = DistributedCommunicator()
            self._hidden = config.hidden_size
            return
        owned = attn_owner() is not None
        self.qo_attn_dim = self.num_q * self.head_dim
        self.kv_attn_dim = self.num_kv * self.head_dim
        self._qkv_split = [self.qo_attn_dim * 2, self.kv_attn_dim, self.kv_attn_dim]
        full_qo_attn_dim = config.num_qo_heads * self.head_dim
        full_kv_attn_dim = config.num_kv_heads * self.head_dim
        self.qkv_proj = LinearColParallelMerged(
            config.hidden_size, [full_qo_attn_dim * 2, full_kv_attn_dim, full_kv_attn_dim], has_bias=False,
            local_output_sizes=self._qkv_split if owned else None,
            quant_config=config.quant, prefix=f"{prefix}.qkv_proj",
        )
        assert sum(self._qkv_split) == self.qkv_proj.local_output_size, (
            f"declared split {self._qkv_split} does not tile the local GEMM width "
            f"{self.qkv_proj.local_output_size} at tp_size={tp_size}"
        )
        # Each rank attends over its own heads and holds a partial sum of the output projection:
        # row-parallel, all-reduced at TP>1 (a plain replicated linear at TP=1).
        self.o_proj = LinearOProj(
            full_qo_attn_dim, config.hidden_size, has_bias=False,
            local_input_size=self.qo_attn_dim if owned else None,
            quant_config=config.quant, prefix=f"{prefix}.o_proj",
        )
        self.q_norm = GemmaPlusOneRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaPlusOneRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        rotary = config.rotary_config
        self.rotary = get_rope(
            head_dim=self.head_dim,
            rotary_dim=rotary.rotary_dim,
            max_position=rotary.max_position,
            base=rotary.base,
            rope_scaling=tuple(rotary.scaling.items()) if rotary.scaling else None,
            mrope_section=tuple(rotary.mrope_section) if rotary.mrope_section is not None else None,
            mrope_layout=rotary.mrope_layout,
        )
        self.indexer = Qwen4ExpIndexer(config, layer_id, prefix=f"{prefix}.indexer")
        # the fused norms + rope reproduce the Triton gemma norm and the Triton rope kernels (3 axes, or the plain NeoX one)
        self._mrope = hasattr(self.rotary, "section_table")
        rope_ok = getattr(self.rotary, "_kernel", None) is not None if self._mrope else self.rotary.is_neox
        self._norm_rope_ok = rope_ok and self.q_norm.eps == self.k_norm.eps and self.q_norm.triton
        self._joint = self._joint_of = None

    def int8_joined(self) -> tuple:
        """The projections of one input that a decode step reads in one launch (FREETOKEN_INT8_JOIN)."""
        return () if self._absent else (self.qkv_proj, self.indexer.index_qk_proj)

    def _project(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``qkv_proj``'s output, and ``index_qk_proj``'s when the same launch computed it."""
        from freetoken.layers.quantization.int8_weight_only import joined_takes, joined_weight

        weight = getattr(self.qkv_proj, "weight", None)
        if self._joint_of is not weight:  # each load replaces the tensors
            self._joint_of, self._joint = weight, joined_weight(*self.int8_joined())
        if not _FEWER_COPIES or not joined_takes(self._joint, x):
            return prefill_hooks.read_rows(self.qkv_proj, x), None
        prefill_hooks.arrived()
        both = self.qkv_proj.quant_method.apply(self._joint, x)
        return both.split([self.qkv_proj.local_output_size, self.indexer.index_qk_proj.local_output_size], dim=-1)

    def _kv_store(self, backend, v: torch.Tensor, batch: Batch) -> tuple | None:
        """FREETOKEN_QK_STORE_KV: qk_norm_rope's ``kv_store`` (this layer's K/V caches as rows, the slots, v) when the
        backend can skip its own store and that store is a plain row copy; else None."""
        pool = getattr(backend, "kvcache", None)
        if not getattr(backend, "takes_kv_stored", False) or pool is None or not _plain_store(pool):
            return None
        kc, vc = pool.k_cache(self.layer_id), pool.v_cache(self.layer_id)
        width = self.num_kv * self.head_dim
        if kc.dtype != v.dtype or kc.shape[-2:] != (self.num_kv, self.head_dim) or not (kc.is_contiguous()
                                                                                         and vc.is_contiguous()):
            return None
        return kc.view(-1, width), vc.view(-1, width), batch.out_loc, v.view(-1, self.num_kv, self.head_dim)

    @nvtx_annotate("QSA")
    def forward(self, x: torch.Tensor, batch: Batch, kv_only: bool = False) -> torch.Tensor | None:
        """``kv_only``: write this layer's K/V and index keys, attend to nothing, return None (the MTP head's pass
        while several requests decode: later drafts read its KV, nothing reads its output)."""
        if self._absent:
            prefill_hooks.arrived()
            return None if kv_only else self._comm.all_reduce(x.new_zeros((x.shape[0], self._hidden)))
        qkv, index_qk = self._project(x)
        qg, k, v = qkv.split(self._qkv_split, dim=-1)
        qg = qg.view(-1, self.num_q, self.head_dim * 2)
        backend = get_global_ctx().attn_backend
        fused = kv_store = None
        if _FEWER_COPIES and _QK_NORM_ROPE and self._norm_rope_ok:
            kv_store = self._kv_store(backend, v, batch) if _QK_STORE_KV else None
            fused = qk_norm_rope(qg[..., : self.head_dim], k.view(-1, self.num_kv, self.head_dim), self.q_norm.weight,
                                 self.k_norm.weight, self.q_norm.eps, True, batch.get_attn_positions(),
                                 self.rotary._cos_sin_cache,
                                 self.rotary.section_table(qg.device) if self._mrope else None, kv_store=kv_store)
        stored = {"kv_stored": True} if fused is not None and kv_store is not None else {}
        if fused is not None:
            q, k = fused
            q, k = q.view(-1, self.qo_attn_dim), k.view(-1, self.kv_attn_dim)
            gate = qg[..., self.head_dim :]
        elif _FEWER_COPIES:
            # the norms read q and k where the projection wrote them and write them contiguous (same rows, same
            # warps: the bits of the copy-then-normalize-in-place form, two launches fewer); the K/V store reads v
            # there too (its own row stride)
            q = self.q_norm.forward_strided(qg[..., : self.head_dim])
            k = self.k_norm.forward_strided(k.view(-1, self.num_kv, self.head_dim))
            gate = qg[..., self.head_dim :]
        else:
            q = qg[..., : self.head_dim].contiguous()
            gate = qg[..., self.head_dim :].reshape(-1, self.qo_attn_dim)
            k = k.contiguous().view(-1, self.num_kv, self.head_dim)
            self.q_norm.forward_inplace(q)
            self.k_norm.forward_inplace(k)
            v = v.contiguous()
        if fused is None:
            q, k = self.rotary.forward(
                batch.get_attn_positions(), q.view(-1, self.qo_attn_dim), k.view(-1, self.kv_attn_dim)
            )
        index = self.indexer.forward(x) if index_qk is None else self.indexer.inputs(index_qk)
        if _FEWER_COPIES and _FUSED_GATE and getattr(backend, "takes_gate", False):
            # FREETOKEN_QSA_FUSED_GATE: the backend applies the gate (in its split merge: a launch fewer)
            gated = backend.qsa_forward(q.view(-1, self.num_q, self.head_dim), k, v, index, self.layer_id, batch,
                                        kv_only=kv_only, gate=gate, **stored)
            return None if kv_only else prefill_hooks.project(self.o_proj, gated)
        o = backend.qsa_forward(
            q.view(-1, self.num_q, self.head_dim), k, v, index, self.layer_id, batch, kv_only=kv_only, **stored
        )
        if kv_only:
            return None
        if _FEWER_COPIES:
            gated = sigmoid_gate_mul(o.view(-1, self.num_q, self.head_dim), gate)
        else:
            gated = o.reshape(-1, self.qo_attn_dim) * torch.sigmoid(gate)
        return prefill_hooks.project(self.o_proj, gated)


def _plain_store(pool) -> bool:
    """The pool's store_kv is store_cache's row copy (bf16 K/V, no int8 codes)."""
    from freetoken.kvcache.mha_pool import MHAKVCache
    from freetoken.kvcache.qsa_pool import QSAKVCache

    store = type(pool).store_kv
    return (store is MHAKVCache.store_kv or (store is QSAKVCache.store_kv and not pool.kv_int8))


class TorchDenseQSAReference:
    """Dense oracle for :class:`QSAAttentionBackend` (fp32 math): attend to every visible token.

    QSA is exactly dense while a request sees at most ``index_budget + index_ratio - 1`` tokens
    (every complete block is selected), so this doubles as the equivalence oracle for the sparse backend. It
    keeps its own ``[slot, position]`` KV instead of a paged pool, so it needs no engine wiring;
    it is a test/reference object and is never registered as an attention backend.
    """

    def __init__(
        self,
        config: ModelConfig,
        num_slots: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.num_kv = config.num_kv_heads
        self.head_dim = config.head_dim
        self.sm_scale = config.attn_sm_scale or self.head_dim**-0.5
        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._shape = (num_slots, max_len, self.num_kv, self.head_dim)
        self._device = device
        self._dtype = dtype

    def _layer_cache(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_id not in self._cache:
            self._cache[layer_id] = tuple(
                torch.zeros(self._shape, device=self._device, dtype=self._dtype) for _ in range(2)
            )
        return self._cache[layer_id]

    def qsa_forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index: QSAIndexerInputs,
        layer_id: int,
        batch: Batch,
        kv_only: bool = False,
    ) -> torch.Tensor | None:
        del index
        k_cache, v_cache = self._layer_cache(layer_id)
        k = k.view(-1, self.num_kv, self.head_dim)
        v = v.view(-1, self.num_kv, self.head_dim)
        out = torch.empty_like(q)
        offset = 0
        for r in batch.padded_reqs:
            n, slot, prefix = r.extend_len, r.table_idx, r.cached_len
            rows = slice(offset, offset + n)
            k_cache[slot, prefix : prefix + n] = k[rows]
            v_cache[slot, prefix : prefix + n] = v[rows]
            if kv_only:
                offset += n
                continue
            out[rows] = self._attend(
                q[rows], k_cache[slot, : prefix + n], v_cache[slot, : prefix + n], prefix
            )
            offset += n
        return None if kv_only else out

    def _attend(
        self, q: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, prefix: int
    ) -> torch.Tensor:
        n, num_q, _ = q.shape
        total = keys.shape[0]
        rep = num_q // self.num_kv
        keys = keys.repeat_interleave(rep, dim=1).float()
        values = values.repeat_interleave(rep, dim=1).float()
        scores = torch.einsum("qhd,khd->hqk", q.float(), keys) * self.sm_scale
        visible = torch.arange(total, device=q.device) <= (
            prefix + torch.arange(n, device=q.device)
        ).unsqueeze(-1)
        scores = scores.masked_fill(~visible, float("-inf"))
        return torch.einsum("hqk,khd->qhd", scores.softmax(-1), values).to(q.dtype)


__all__ = [
    "QSAAttentionBackend",
    "QSAIndexerInputs",
    "Qwen4ExpAttention",
    "Qwen4ExpIndexer",
    "TorchDenseQSAReference",
]
