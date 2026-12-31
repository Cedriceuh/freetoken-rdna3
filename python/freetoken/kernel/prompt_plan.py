"""FREETOKEN_PROMPT_PLAN: what a prompt layer decides about its routed experts, in one launch each on gfx11
(csrc/jit/prompt_plan.cuh): the slots and copies of moe/offload_kernels.py's prefill_routed_plan with the demotion of the
layer before, and moe_align_block_size with the blocks' slots."""
from __future__ import annotations

import os
from functools import lru_cache

import torch

from freetoken.utils.arch import get_rocm_gfx_arch

from .utils import load_jit

# FREETOKEN_PROMPT_PLAN=1 (default 0): experts of up to 256 a layer, slot caches of up to MAX_SLOTS; `align` takes up to MAX_ROUTES
ENABLED = os.environ.get("FREETOKEN_PROMPT_PLAN", "0") == "1"
EXPERTS, MAX_SLOTS, MAX_ROUTES = 256, 12288, 16384


@lru_cache(maxsize=None)
def available() -> bool:
    return ENABLED and (get_rocm_gfx_arch() or "").startswith("gfx11")


@lru_cache(maxsize=None)
def _module():
    return load_jit("prompt_plan", "v3", cuda_files=["prompt_plan.cuh"],
                    cuda_wrappers=[("plan", "&PromptPlan::plan"), ("align", "&PromptPlan::align")])


def _flat(ids: torch.Tensor, multiple: int) -> bool:
    return ids.is_contiguous() and ids.numel() % multiple == 0 and ids.data_ptr() % 16 == 0


def takes_plan(cache, topk_ids: torch.Tensor, predicted: torch.Tensor | None) -> bool:
    return (available() and cache.num_experts == EXPERTS and 2 * EXPERTS <= cache.cache_size <= MAX_SLOTS
            and topk_ids.dtype is torch.int32 and _flat(topk_ids, 4)
            and (predicted is None or (predicted.dtype is torch.int64 and _flat(predicted, 2))))


def plan(cache, layer_id: int, topk_ids: torch.Tensor, next_layer: int, predicted: torch.Tensor | None,
         slot_of_fix: torch.Tensor, slot_of_pf: torch.Tensor, demote: list, host: torch.Tensor | None) -> None:
    """prefill_routed_plan's arguments; ``demote``: up to two [E] slot arrays whose slots become the next victims first
    (prefill_demote); ``host``: pinned [1 + 2 E] int32, the number of copies ahead, their slots, their experts."""
    ids = topk_ids.view(-1)
    old = [t.data_ptr() for t in demote] + [0, 0]
    _module().plan(ids, ids.new_empty(0, dtype=torch.int64) if predicted is None else predicted.view(-1), cache.slot_for_id.view(-1),
                   cache.id_of_slot, cache.usage, cache.step.view(1), cache.evict_slots, cache.src_indices, cache.num_indices,
                   cache._prefill_pf_idx, cache._prefill_pf_num, slot_of_fix, slot_of_pf, old[0], old[1],
                   0 if host is None else host.data_ptr(), layer_id * EXPERTS, max(next_layer, 0) * EXPERTS, next_layer >= 0)


def takes_align(topk_ids: torch.Tensor, num_experts: int) -> bool:
    return (available() and num_experts == EXPERTS and topk_ids.dtype is torch.int32 and 4 <= topk_ids.numel() <= MAX_ROUTES
            and _flat(topk_ids, 4))


def align(topk_ids: torch.Tensor, block: int, slot_map: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """moe_align_block_size's three tensors for 256 experts, the blocks' experts already mapped to their slots."""
    n, dev = topk_ids.numel(), topk_ids.device
    size = n * block if n < EXPERTS + 1 else n + (EXPERTS + 1) * (block - 1)
    out = [torch.empty(k, dtype=torch.int32, device=dev) for k in (size, -(-size // block), 1)]
    _module().align(topk_ids.view(-1), 0 if slot_map is None else slot_map.data_ptr(), *out, block)
    return tuple(out)


__all__ = ["align", "available", "plan", "takes_align", "takes_plan"]
