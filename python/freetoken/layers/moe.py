import os
from typing import TYPE_CHECKING, Iterator, Tuple

import torch
from freetoken.core import get_global_ctx
from freetoken.distributed import (
    SINGLE_GROUP,
    ParallelGroup,
    TorchDistributedImpl,
    get_tp_info,
    try_get_parallel,
)
from freetoken.moe import is_offload_moe_strategy
from freetoken.moe.fused import fused_topk
from freetoken.moe import split_check
from freetoken.moe.offload_cache import OffloadMoeCache

from .base import BaseOP
from .quantization import ExpertView, LayerKind, QuantConfig, quant_method_for

if TYPE_CHECKING:
    from freetoken.layers.quantization.moe.shard import Interval
    from freetoken.models.config import ModelConfig

# Router decision (topk_weights[float32], topk_ids[int32]) for models whose router
# is computed outside the MoE layer. Such models call ``routed_forward`` with a
# precomputed routing instead of going through the generic softmax+top-k path.
TopK = Tuple[torch.Tensor, torch.Tensor]

# Hybrid decode overlaps the CPU overflow GEMV behind the GPU PCIe fetch + GEMM by
# default. Set FREETOKEN_HYBRID_OVERLAP=0 to force the serial path (CPU sync before the
# GPU work) -- a measurement-only escape hatch to A/B the overlap benefit.
_HYBRID_OVERLAP = os.getenv("FREETOKEN_HYBRID_OVERLAP", "1") != "0"
# FREETOKEN_HYBRID_MIN_REQS=n: under --moe-strategy hybrid, decode steps of fewer requests fetch every miss (the
# offload path): on two cards one request's few misses cost less than the CPU round trip of each layer. Graphs are
# captured per batch size, so each size takes one path.
_HYBRID_MIN_REQS = int(os.getenv("FREETOKEN_HYBRID_MIN_REQS", "1"))
# FREETOKEN_PREFILL_CACHED_MAX=n: a prefill chunk of at most n tokens reads its routed experts from the slot cache
# (only the routed misses cross PCIe, the next layer's predicted ones copied while this one computes) instead of
# streaming every expert the cache lacks; 0 = off. Unset: PREFILL_CACHED_DEFAULT for the layers whose model predicts
# the next layer's experts (``prefill_cached_default``), off for the others.
_PREFILL_CACHED_ENV = os.getenv("FREETOKEN_PREFILL_CACHED_MAX")
_PREFILL_CACHED_SET = int(_PREFILL_CACHED_ENV) if _PREFILL_CACHED_ENV is not None else None  # a bad value fails here
PREFILL_CACHED_DEFAULT = 1280
# FREETOKEN_PREFILL_HITS_IN_PLACE (default 1 with FREETOKEN_MISTRAL_FUSED=1, else 0), with --moe-prefill-hit-d2d: a long
# prefill chunk reads the experts the cache already holds from their slots (a slot map) instead of gathering them into the
# layer's staging buffer first. The same bytes, the same bits.
_HITS_IN_PLACE = os.getenv("FREETOKEN_PREFILL_HITS_IN_PLACE", os.getenv("FREETOKEN_MISTRAL_FUSED", "0")) == "1"


def voted_experts(predicted: torch.Tensor, num_experts: int, min_votes: int) -> torch.Tensor:
    """The expert ids at least ``min_votes`` rows of ``predicted`` (int64) name, as one id a row (the most named one in
    the places of the others, so the shape stays fixed and nothing syncs)."""
    flat = predicted.reshape(-1)
    # index_add_, not bincount: CUDA's bincount reads the min and max back to the host
    votes = torch.zeros(num_experts, dtype=torch.int64, device=flat.device).index_add_(0, flat, torch.ones_like(flat))
    ids = torch.arange(num_experts, device=votes.device)
    return torch.where(votes >= min_votes, ids, votes.argmax()).view(-1, 1)


def prefill_cached_limit(experts) -> int:
    """The longest prefill chunk ``experts`` (a MoE layer) may read through the slot cache: FREETOKEN_PREFILL_CACHED_MAX
    when set; else, for the layers whose model predicts the next layer's experts, the expert kernel's own
    ``prefill_cached_max`` or PREFILL_CACHED_DEFAULT; else 0. The same on every rank (the setting and the kernel)."""
    if _PREFILL_CACHED_SET is not None:
        return _PREFILL_CACHED_SET
    if not getattr(experts, "prefill_cached_default", False):
        return 0
    own = getattr(getattr(getattr(experts, "quant_method", None), "kernel", None), "prefill_cached_max", None)
    return PREFILL_CACHED_DEFAULT if own is None else own


class MoELayer(BaseOP):
    """Resident routed experts.

    The expert format comes from ``quant_method`` (declared by ``create_weights``, run by
    ``apply``); without a ``quant_config`` the experts are plain bf16. The gated activation is
    ``act(clamp(g, limit) * alpha) * (clamp(u) + beta)`` with ``interleaved`` gate|up rows
    for gpt-oss."""

    quant_layer_kind = LayerKind.MOE

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        allocate_experts: bool = True,
        *,
        alpha: float = 1.0,
        beta: float = 0.0,
        limit: float | None = None,
        interleaved: bool = False,
        has_bias: bool = False,
        layer_id: int | None = None,
        strategy: str = "resident",
        decode_target: str = "gpu",
        expert_shard: "Interval | tuple[int, int] | None" = None,
        group: "ParallelGroup | None" = None,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()

        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        state = try_get_parallel()
        if group is None:
            if state is not None:
                group = state.tp
            else:
                # Legacy fallback for standalone tests that monkeypatch layers.moe.get_tp_info directly.
                tp_info = get_tp_info()
                group = SINGLE_GROUP if tp_info.size == 1 else ParallelGroup(tp_info.rank, tp_info.size, impl=TorchDistributedImpl())
        self._group = group
        if expert_shard is None and state is not None:
            expert_shard = state.expert_shard
        # expert tensor parallelism: this rank computes expert_shard of every expert and the group sums them; the shard
        # is the kernels' whole local geometry, so they see a TP 1 layer of that width
        self.expert_shard: tuple[int, int] | None = None
        if expert_shard is not None:
            start, stop = expert_shard if isinstance(expert_shard, tuple) else (expert_shard.start, expert_shard.stop)
            if not 0 <= start < stop <= intermediate_size:
                raise ValueError(f"expert shard [{start}, {stop}) is outside [0, {intermediate_size})")
            self.expert_shard = (start, stop)
            self.tp_rank, self.tp_size = 0, 1
        else:
            self.tp_rank, self.tp_size = group.rank, group.size
        # a parent that sums this layer's partial output with another partial (e.g. a shared expert) sets
        # this and all-reduces the sum once instead
        self.defer_all_reduce = False
        self.renormalize = renormalize
        self.activation = activation
        self.apply_router_weight_on_input = apply_router_weight_on_input
        self.alpha = alpha
        self.beta = beta
        self.limit = limit
        self.interleaved = interleaved
        self.has_bias = has_bias
        self.layer_id = layer_id
        self.strategy = strategy
        self.decode_target = decode_target
        self.prefix = prefix
        self.quant_method = quant_method_for(quant_config, self, prefix)
        if allocate_experts:
            self.quant_method.create_weights(self)

    def finalize(self) -> None:
        self.quant_method.finalize(self)

    def _check_routes(self, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> None:
        """FREETOKEN_CHECK_SPLIT_EXPERTS: ranks that split the experts must route alike (moe/split_check.py). Called where
        the routes enter the layer, so a subclass's own data path is covered too."""
        if self.expert_shard is not None:
            split_check.check_routes(self.layer_id, topk_ids, topk_weights)

    def _maybe_all_reduce(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.defer_all_reduce:
            return hidden_states
        return self._group.all_reduce(hidden_states)

    def _resident_gemm(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.quant_method.apply(
            hidden_states, topk_weights, topk_ids, self.quant_method.resident_view(self),
            layer=self, is_prefill=get_global_ctx().batch.is_prefill,
        )

    def routed_forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        reduce: bool = True,
    ) -> torch.Tensor:
        """Expert compute for an externally computed routing decision (``TopK``).

        Same name and shape as ``OffloadMoELayer.routed_forward`` so a model with
        its own router calls ``experts.routed_forward(...)`` without knowing whether
        the experts are resident or offloaded. The shared contract is the offload
        one: ``topk_ids`` must be safe to mutate in place (the offload decode
        rewrites expert ids into cache slot ids); pass a fresh tensor or a clone.
        The resident path does not mutate it today, but callers must not rely on
        that.

        ``hidden_states`` may also be overwritten by the expert kernel. Compute
        shared branches that need the original input before calling this method.
        ``reduce=False`` returns this rank's partial sum, as on ``OffloadMoELayer``.
        """
        self._check_routes(topk_ids, topk_weights)
        out = self._resident_gemm(hidden_states, topk_weights, topk_ids)
        return self._maybe_all_reduce(out) if reduce else out

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        self._check_routes(topk_ids, topk_weights)
        return self._maybe_all_reduce(self._resident_gemm(hidden_states, topk_weights, topk_ids))


class OffloadMoELayer(MoELayer):
    admitted = False  # set by front_admission: the ids of the next decode call are slots already

    def __init__(
        self,
        layer_id: int,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        renormalize: bool = True,
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        *,
        alpha: float = 1.0,
        beta: float = 0.0,
        limit: float | None = None,
        interleaved: bool = False,
        has_bias: bool = False,
        strategy: str = "offload",
        decode_target: str = "gpu",
        expert_shard: "Interval | tuple[int, int] | None" = None,
        group: "ParallelGroup | None" = None,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ):
        super().__init__(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            renormalize=renormalize,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            allocate_experts=False,
            alpha=alpha,
            beta=beta,
            limit=limit,
            interleaved=interleaved,
            has_bias=has_bias,
            layer_id=layer_id,
            strategy=strategy,
            decode_target=decode_target,
            expert_shard=expert_shard,
            group=group,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.offload_cache: OffloadMoeCache | None = None
        # (layer id, expert ids) the model's MoE block may set before a prefill forward: the experts the next layer is
        # predicted to route to, prefetched by the slot-cache prefill path (FREETOKEN_PREFILL_CACHED_MAX)
        self.next_layer_prediction: tuple[int, torch.Tensor] | None = None
        # set by models that predict the next layer's experts in prefill (the slot-cache path is on for them by default)
        self.prefill_cached_default = False

    @property
    def skips_inactive_slots(self) -> bool:
        return self.quant_method.kernel.supports_inactive_slots

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        return self.routed_forward(hidden_states, topk_weights, topk_ids)

    def routed_forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        reduce: bool = True,
    ) -> torch.Tensor:
        """Expert compute for an externally computed routing decision (``TopK``).

        The entry point for models whose router does not fit ``fused_topk`` (sigmoid
        scores, selection bias, group-limited top-k, ...); identical to ``forward``
        past the router. ``topk_ids`` must be safe to mutate in place (decode
        rewrites expert ids into cache slot ids); pass a fresh tensor or a clone.

        ``hidden_states`` may also be overwritten by the expert kernel. Compute
        shared branches that need the original input before calling this method.
        ``reduce=False`` returns this rank's partial sum, for a caller that adds a shared
        expert's partial before one all-reduce.
        """
        self._check_routes(topk_ids, topk_weights)
        ctx = get_global_ctx()
        if ctx.batch.is_prefill:
            out = self._prefill_routed(hidden_states, topk_weights, topk_ids)
        else:
            out = self._decode_routed(hidden_states, topk_weights, topk_ids)
        return self._maybe_all_reduce(out) if reduce else out

    def decode_forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        self._check_routes(topk_ids, topk_weights)
        return self._decode_routed(hidden_states, topk_weights, topk_ids)

    def prefill_forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor | None = None,
    ):
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        self._check_routes(topk_ids, topk_weights)
        return self._prefill_routed(hidden_states, topk_weights, topk_ids)

    def prefill_cached(self, num_tokens: int) -> bool:
        """Whether this forward's prefill reads its routed experts from the slot cache. Decided at the first MoE layer
        from the chunk length (``num_tokens``) and kept for every later layer of the forward, the MTP head's included:
        its MoE sees one row a request, and after a full-layer chunk the last layer has already queued its experts
        into a double buffer the head must wait for. Off unless every layer can take it (a CPU or unpinned layer would
        break the double-buffer choreography the others follow)."""
        cache = self.offload_cache
        if cache is None:
            return False
        if self.layer_id == 0:
            limit = prefill_cached_limit(self)
            if limit > 0 and _PREFILL_CACHED_SET is None and cache.prefill_needs_no_copy():
                limit = num_tokens
            cache.prefill_chunk_cached = (0 < num_tokens <= limit and self.quant_method is not None
                                          and self.quant_method.kernel.supports_prefill_slot_map
                                          and cache.prefill_cached_all_ok())
            cache.begin_cached_chunk(cache.prefill_chunk_cached)
        return cache.prefill_chunk_cached

    def can_overlap_copy(self) -> bool:
        """Decode on the GPU with the fused miss copy: ``decode_select`` / ``decode_finish`` may split the call."""
        cache = self.offload_cache
        return cache is not None and cache.can_copy_async(self.layer_id)

    def prefill_select(self, hidden_states: torch.Tensor, router_logits: torch.Tensor):
        """First half of a short prefill that reads its experts from the slot cache (FREETOKEN_PREFILL_COPY_OVERLAP):
        route, plan the slots, copy the missing experts on the prefill copy stream; work issued before
        ``prefill_finish`` (the shared expert) overlaps the copy. The same plan, copies and GEMMs as ``forward``."""
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        cache = self.offload_cache
        if self.layer_id == 0:
            cache.drain_prefill_prefetch()
        slot_map = cache.ensure_prefill_routed(self.layer_id, topk_ids, self.next_layer_prediction, async_copy=True)
        self.next_layer_prediction = None
        return topk_weights, topk_ids, slot_map

    def prefill_finish(self, hidden_states: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor,
                       slot_map: torch.Tensor):
        """Second half: wait for the copy, then the expert GEMMs and the demotion, as ``_prefill_routed``."""
        cache = self.offload_cache
        cache.wait_prefill_fix()
        out = self._expert_gemm(
            cache,
            hidden_states,
            topk_weights,
            topk_ids,
            views=cache.pool_bank_views(self.layer_id),
            n=self.num_experts,
            alphas=None,
            is_prefill=True,
            slot_map=slot_map,
        )
        cache.demote_prefill_slots()
        return self._maybe_all_reduce(out)

    def decode_select(self, hidden_states: torch.Tensor, router_logits: torch.Tensor):
        """First half of a decode call (FREETOKEN_MOE_COPY_OVERLAP): route, map to cache slots and start copying
        the missing experts on a side stream. Work issued before ``decode_finish`` overlaps the copy."""
        topk_weights, topk_ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
        )
        cache = self.offload_cache
        cache.ensure_experts(self.layer_id, topk_ids)
        cache.copy_missing_async()
        return topk_weights, topk_ids

    def decode_finish(self, hidden_states: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor):
        """Second half: wait for the copy, then the expert GEMM (same kernels and inputs as ``forward``)."""
        cache = self.offload_cache
        cache.wait_copy()
        out = self._expert_gemm(
            cache,
            hidden_states,
            topk_weights,
            topk_ids,
            views=cache.pool_bank_views(self.layer_id),
            n=None,
            alphas=cache.alphas_for_slots(self.layer_id),
            is_prefill=False,
        )
        return self._maybe_all_reduce(out)

    # ------------------------------------------------------------------
    # Data movement -- one decision tree for every quant format (the banks
    # registry makes the cache machinery bank-count agnostic). Decode loads
    # on demand; a short prefill chunk loads its routed experts into the slot
    # cache, a longer one streams whole layers, double-buffered when overlap
    # is enabled. The kernels only ever see bank views plus row indices;
    # which kernel runs is decided afterwards, in ``_expert_gemm``.
    # ------------------------------------------------------------------

    def front_admission(self, x: torch.Tensor) -> tuple | None:
        """For the router's launch to give the decode rows ``x``'s experts their slots itself (kernel/moe_front.py), where
        this layer's kernel then reads every bank of the missing ones: what it needs from the cache, else None."""
        from freetoken.moe.legacy_format import canonical_role

        cache, routes = self.offload_cache, x.shape[0] * self.top_k
        reads = getattr(getattr(self.quant_method, "kernel", None), "reads_every_miss", None)
        if (cache is None or reads is None or cache.is_cpu_layer(self.layer_id) or cache.can_decode_by_map()
                or cache.pool_slots(self.layer_id) < 2 * routes
                or not reads(self, x, routes, dict(zip(map(canonical_role, cache.bank_schema), cache.pool_bank_views(self.layer_id))))):
            return None
        plan = cache.front_admission(self.layer_id)
        self.admitted = plan is not None
        return plan

    def _decode_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """On-demand load: ``ensure_experts`` rewrites ``topk_ids`` into cache slot
        ids in place (loading missing experts), then the GEMM reads the full slot
        cache. All device-side with fixed shapes, so the decode call is CUDA-graph
        capturable.

        For ``decode_target == "cpu"`` the experts are instead computed on the CPU
        (high RAM bandwidth) straight from the host banks: ship hidden/routing to
        pinned host memory, run the GEMV on the worker pool via host nodes, ship the
        result back. The GPU slot cache is untouched (topk_ids keep their raw expert
        ids), so no ``ensure_experts``/``copy_missing`` here."""
        cache = self.offload_cache
        assert cache is not None
        if cache.is_cpu_layer(self.layer_id):
            executor = cache.cpu_executor
            if executor is None:
                # a rank sharing another rank's CPU pool: the pool owner adds this layer's whole slice
                assert cache.shares_cpu_pool, "CPU MoE executor was not initialized"
                return torch.zeros_like(hidden_states)
            return executor.decode(self.layer_id, hidden_states, topk_weights, topk_ids)
        if cache.decode_target == "hybrid" and (
            _HYBRID_MIN_REQS <= 1 or len(get_global_ctx().batch.reqs) >= _HYBRID_MIN_REQS
        ):
            return self._decode_hybrid(cache, hidden_states, topk_weights, topk_ids)
        by_map = getattr(getattr(self.quant_method, "kernel", None), "decodes_by_slot_map", None)
        if by_map is not None and cache.can_decode_by_map():
            from freetoken.moe.legacy_format import canonical_role

            views = cache.pool_bank_views(self.layer_id)
            if by_map(self, hidden_states, topk_ids, dict(zip(map(canonical_role, cache.bank_schema), views))):
                # every expert holds a slot (the engine calls cache.before_decode): the kernels look it up themselves
                return self._expert_gemm(
                    cache, hidden_states, topk_weights, topk_ids, views=views, n=None, alphas=None, is_prefill=False,
                    slot_map=cache.slot_for_id[self.layer_id],
                )
        if self.admitted:  # the router's launch gave the experts their slots (kernel/moe_front.py)
            self.admitted = False
            return self._expert_gemm(
                cache, hidden_states, topk_weights, topk_ids, views=cache.pool_bank_views(self.layer_id), n=None, alphas=None,
                is_prefill=False, misses=cache.miss_reads(self.layer_id, tuple(cache.bank_schema)),
            )
        # a kernel that reads the slots being filled from host memory itself: the cache copies only the other banks
        reads = getattr(getattr(self.quant_method, "kernel", None), "decode_reads_misses", ())
        misses = cache.miss_reads(self.layer_id, reads) if reads else None
        if misses is not None:
            cache.ensure_experts_copy_except(self.layer_id, topk_ids, tuple(k for k, _ in misses[1].values()))
        else:
            cache.ensure_experts(self.layer_id, topk_ids)
            cache.copy_missing()
        return self._expert_gemm(
            cache,
            hidden_states,
            topk_weights,
            topk_ids,
            views=cache.pool_bank_views(self.layer_id),
            n=None,
            alphas=cache.alphas_for_slots(self.layer_id),
            is_prefill=False,
            misses=misses,
        )

    def _decode_hybrid(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Hybrid decode: GPU computes cache hits + <=K freshly-fetched experts, the CPU
        computes the overflow misses, overlapped, then the partials merge.

        The CPU pool is kicked off (``decode_submit``) before the GPU PCIe fetch + GEMM so
        the CPU overflow GEMV runs concurrently with the GPU work. Capture-safe: the
        routing split runs inside the hybrid ensure kernel and the CPU submit/sync are in-kernel flags
        (``executor.can_publish``) or host nodes.
        Each route is computed exactly once -- CPU-assigned routes reach the GPU as slot -1 with
        weight 0 (a kernel with ``supports_inactive_slots`` skips them without a read; any other reads
        slot 0, whose storage is a payload or the bank's zero fill) and the CPU ids are -1 for
        GPU-assigned routes (the C++ kernel skips id<0).
        """
        executor = cache.cpu_executor
        assert executor is not None or cache.shares_cpu_pool, "CPU MoE executor was not initialized"
        # the kernel reads every route's slot: give the inactive ones slot 0, which holds a
        # complete payload or the bank's zero fill (never uninitialized storage), times weight 0
        # with several quants this holds only because the cache zeroes its staging area after prefill
        clamp = not self.skips_inactive_slots
        gpu_slots, gpu_w, cpu_ids = cache.ensure_experts_hybrid(self.layer_id, topk_ids, topk_weights, clamp=clamp)
        if self.expert_shard is not None:
            split_check.check_split(self.layer_id, cpu_ids)
        if executor is None:
            # the routes split the same way on every rank; another rank's pool computes the CPU share for this one
            cache.copy_missing()
            return self._expert_gemm(
                cache, hidden_states, gpu_w, gpu_slots, views=cache.pool_bank_views(self.layer_id), n=None,
                alphas=cache.alphas_for_slots(self.layer_id), is_prefill=False,
            )
        if _HYBRID_OVERLAP and executor.can_publish(hidden_states):
            # the CPU's inputs and its partial cross through the pinned rows in place and the handshake rides the two
            # kernels (kernel/triton/hybrid_split.py), instead of copies around stream memops or host nodes
            pending = executor.decode_publish(self.layer_id, hidden_states, cpu_ids, topk_weights)
            cache.copy_missing()
            gpu_routed = self._expert_gemm(
                cache,
                hidden_states,
                gpu_w,
                gpu_slots,
                views=cache.pool_bank_views(self.layer_id),
                n=None,
                alphas=cache.alphas_for_slots(self.layer_id),
                is_prefill=False,
            )
            return executor.decode_merge(pending, gpu_routed)
        pending = executor.decode_submit(self.layer_id, hidden_states, topk_weights, cpu_ids)

        # Measurement knob: FREETOKEN_HYBRID_OVERLAP=0 syncs the CPU pool *before* the
        # PCIe fetch + GPU GEMM, serializing the two so an A/B isolates the overlap win.
        cpu_routed_early = (
            executor.decode_sync(pending) if not _HYBRID_OVERLAP else None
        )

        cache.copy_missing()
        gpu_routed = self._expert_gemm(
            cache,
            hidden_states,
            gpu_w,
            gpu_slots,
            views=cache.pool_bank_views(self.layer_id),
            n=None,
            alphas=cache.alphas_for_slots(self.layer_id),
            is_prefill=False,
        )
        if not _HYBRID_OVERLAP:
            return gpu_routed + cpu_routed_early
        return executor.decode_sync(pending, add_to=gpu_routed)

    def _prefill_routed(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill movement: a short chunk (``prefill_cached``) reads its routed experts from
        their cache slots (``slot_map``); otherwise stream whole layers -- double-buffered
        behind the previous layer's GEMMs when ``prefill_overlap`` is on, else a synchronous
        ``materialize_layer``. In those two, position == expert id, so the routing ids
        pass through unmapped."""
        cache = self.offload_cache
        assert cache is not None
        if self.prefill_cached(hidden_states.shape[0]):
            # decided at layer 0 from the chunk length, the same on every rank: every layer takes this path together
            if self.layer_id == 0:
                cache.drain_prefill_prefetch()
            # the next layer's experts as its router sees this layer's input: copied while these GEMMs run
            slot_map = cache.ensure_prefill_routed(self.layer_id, topk_ids, self.next_layer_prediction)
            self.next_layer_prediction = None
            out = self._expert_gemm(
                cache,
                hidden_states,
                topk_weights,
                topk_ids,
                views=cache.pool_bank_views(self.layer_id),
                n=self.num_experts,
                alphas=None,
                is_prefill=True,
                slot_map=slot_map,
            )
            cache.demote_prefill_slots()
            return out
        step = cache.prefill_step(self.layer_id)
        if cache.prefill_overlap:
            alphas = cache.alphas_for_layer(self.layer_id)
            cache.prefill_hits_in_place = (_HITS_IN_PLACE and alphas is None
                                           and self.quant_method.kernel.supports_prefill_slot_map)
            views = self._wait_prefill_overlap(cache, step)
            rows = cache.prefill_rows(self.layer_id, step)
            out = self._expert_gemm(
                cache,
                hidden_states,
                topk_weights,
                topk_ids,
                views=views if rows is None else cache.pool_bank_views(self.layer_id),
                n=self.num_experts,
                alphas=alphas,
                is_prefill=True,
                slot_map=rows,
            )
            cache.release_prefill_layer(self.layer_id, step)
            return out
        cache.materialize_layer(self.layer_id)
        cache.copy_missing()
        out = self._expert_gemm(
            cache,
            hidden_states,
            topk_weights,
            topk_ids,
            views=cache.stage_views(self.layer_id, 0),
            n=self.num_experts,
            alphas=cache.alphas_for_layer(self.layer_id),
            is_prefill=True,
        )
        cache.release_prefill_layer(self.layer_id, step)
        return out

    def _wait_prefill_overlap(self, cache: OffloadMoeCache, step: int) -> tuple[torch.Tensor, ...]:
        """Double-buffer choreography for this layer's overlap prefill: kick off the
        next layer's full-layer H2D copy, then return this layer's bank views (in
        bank registration order; buffer position == expert id, so routing ids pass
        through unmapped). The caller runs ``release_prefill_layer`` after its GEMMs.
        """
        cache.prefetch_prefill_layer(self.layer_id, step)
        cache.prefetch_prefill_layer(cache.next_prefill_layer(step), step + 1)
        return cache.wait_prefill_layer(self.layer_id, step)

    # ------------------------------------------------------------------
    # Kernel dispatch: ``views`` are the bank tensors the movement step produced (in bank registration order) and ``topk_ids`` already index their rows.
    # ------------------------------------------------------------------

    def _expert_gemm(
        self,
        cache: OffloadMoeCache,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        views: tuple[torch.Tensor, ...],
        n: int | None,
        alphas: tuple[torch.Tensor, torch.Tensor] | None,
        is_prefill: bool,
        slot_map: torch.Tensor | None = None,
        misses: tuple | None = None,
    ) -> torch.Tensor:
        from freetoken.moe.legacy_format import canonical_role  # legacy_format imports this package

        view = ExpertView(
            {canonical_role(name): t for name, t in zip(cache.bank_schema, views)},
            slots=None if n is not None else topk_ids, n=n, alphas=alphas, slot_map=slot_map, misses=misses,
        )
        return self.quant_method.apply(
            hidden_states, topk_weights, topk_ids, view, layer=self, is_prefill=is_prefill
        )


def iter_moe_layers(model) -> Iterator[MoELayer]:
    if isinstance(model, MoELayer):
        yield model
    if not isinstance(model, BaseOP):
        return
    for value in model.__dict__.values():
        if isinstance(value, BaseOP):
            yield from iter_moe_layers(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from iter_moe_layers(item)


def make_moe_layer(
    config: "ModelConfig",
    *,
    layer_id: int | None = None,
    activation: str = "silu",
    renormalize: bool | None = None,
    apply_router_weight_on_input: bool = False,
    num_experts: int | None = None,
    top_k: int | None = None,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
    resident_cls: type[MoELayer] | None = None,
    offload_cls: "type[OffloadMoELayer] | None" = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    limit: float | None = None,
    interleaved: bool = False,
    has_bias: bool = False,
    quant_config: QuantConfig | None = None,
    prefix: str = "",
    expert_shard: "Interval | tuple[int, int] | None" = None,
    group: "ParallelGroup | None" = None,
) -> MoELayer:
    """Build the experts layer for ``config.moe_strategy`` -- the one construction
    seam between a model and the MoE strategy. ``expert_shard`` overrides
    ``get_parallel().expert_shard`` when given (None reads the active parallel state).

    Picks ``OffloadMoELayer`` for the offload family (offload/cpu/hybrid) and
    ``MoELayer`` otherwise. Geometry defaults come from ``config``; pass overrides
    for models whose fields deviate. ``resident_cls``/``offload_cls`` keep model-specific
    subclasses constructible through the same seam.
    """
    offload = is_offload_moe_strategy(config.moe_strategy)
    layer_cls = (offload_cls or OffloadMoELayer) if offload else (resident_cls or MoELayer)
    kwargs = dict(
        num_experts=num_experts if num_experts is not None else config.num_experts,
        top_k=top_k if top_k is not None else config.num_experts_per_tok,
        hidden_size=hidden_size if hidden_size is not None else config.hidden_size,
        intermediate_size=(
            intermediate_size if intermediate_size is not None else config.moe_intermediate_size
        ),
        renormalize=renormalize if renormalize is not None else config.norm_topk_prob,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        alpha=alpha,
        beta=beta,
        limit=limit,
        interleaved=interleaved,
        has_bias=has_bias,
        quant_config=quant_config,
        prefix=prefix,
        layer_id=layer_id,
    )
    if offload:
        assert layer_id is not None, "offload MoE backends need the layer_id"
        kwargs["strategy"] = config.moe_strategy
        kwargs["decode_target"] = config.decode_target
    if expert_shard is not None:
        kwargs["expert_shard"] = expert_shard
    if group is not None:
        kwargs["group"] = group
    return layer_cls(**kwargs)
