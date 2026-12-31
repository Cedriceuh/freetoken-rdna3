"""Mistral 5 Nano routed MXFP4 experts (non-gated clamped-relu2, W4A8, TP=2).

Reuses the DSV4 inline-dequant FP4 GEMV (``_grouped_decode``) and grouped prefill
GEMM (``_prefill_dsfp4_moe_kernel``) with the Mistral expert layout:

- ``w1``: latent 768 -> intermediate 4096 (single non-gated projection)
- ``clamped_relu2`` with tanh clamp 16 (MoE rounding variant) followed by the
  dynamic MXFP8 block-32 activation round-trip
- ``w2``: intermediate 4096 -> latent 768

Decode runs two per-route GEMMs over the slot banks; each route output is BF16 and
the top-k weights are applied in an FP32 combine before the final BF16 cast (the
reference ``routed_moe_forward`` order). Prefill uses the grouped GEMM. With TP>1,
each rank holds its 2048-wide intermediate slice (w1 rows, w2 packed K bytes and
e8m0 scale blocks; 32-aligned) and the caller all-reduces the partial latent
result (``comm``).
"""

from __future__ import annotations

import os

import torch
import triton

from freetoken.kernel.triton.dsv4.fused_moe import _compute_type, _prefill_dsfp4_moe_kernel
from freetoken.kernel.triton.mistral_mxfp4 import (
    clamped_relu2_mxfp8_roundtrip,
    mxfp8_roundtrip,
)
from freetoken.moe import prefill_hooks
from freetoken.moe.fused import blocks_to_slots, moe_align_block_size
from freetoken.moe.fused_ds_fp4 import _grouped_decode

_HIP_EXPERTS = os.getenv("FREETOKEN_MISTRAL_HIP_EXPERTS", "1") != "0"
# the routes between the two projections, MiB at a time whatever the chunk; 0: all of them
_PART_MIB = float(os.getenv("FREETOKEN_MISTRAL_EXPERT_PART_MIB", "320"))

# Bank role names for the unified offload cache (Mistral's iter_expert_pieces roles).
MISTRAL_MXFP4_BANK_SCHEMA = ("w1", "w1_scale", "w2", "w2_scale")


def _grouped_prefill_project(
    a: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    c: torch.Tensor,
    tw_flat: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_valid: int,
    kernel_top_k: int,
    cfg: dict,
) -> None:
    N = packed.shape[1]
    K = packed.shape[2] * 2
    EM = sorted_ids.shape[0]
    scale_u8 = scale.view(torch.uint8)
    grid = lambda META: (  # noqa: E731
        triton.cdiv(EM, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )
    _prefill_dsfp4_moe_kernel[grid](
        a, packed, scale_u8, c, tw_flat,
        sorted_ids, expert_ids, num_tokens_post_padded,
        N, K, EM, num_valid,
        a.stride(0), a.stride(1),
        packed.stride(0), packed.stride(1), packed.stride(2),
        scale_u8.stride(0), scale_u8.stride(1), scale_u8.stride(2),
        c.stride(-2), c.stride(-1),
        BLOCK_SIZE_M=cfg["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=cfg["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=cfg["BLOCK_SIZE_K"],
        GROUP_SIZE_M=cfg["GROUP_SIZE_M"],
        MUL_ROUTED_WEIGHT=False,
        top_k=kernel_top_k,
        compute_type=_compute_type(a.dtype),
        num_warps=cfg.get("num_warps", 4),
        num_stages=cfg.get("num_stages", 3),
    )


def _combine_routes(y: torch.Tensor, topk_weights: torch.Tensor, comm) -> torch.Tensor:
    """FP32 weighted sum over the routes, BF16 output, optional row-parallel all-reduce."""
    from freetoken.kernel.triton.mistral5_fused import combine_routes, fused_enabled

    if y.is_cuda and fused_enabled():
        combined = combine_routes(y, topk_weights.float())
    else:
        combined = (y.float() * topk_weights.float().unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
    if comm is not None:
        combined = comm.all_reduce(combined)
    return combined


def _decode_block_size(packed_k_bytes: int) -> int:
    """Largest power-of-two K-byte tile (a multiple of the 16-byte e8m0 scale block)
    dividing ``packed_k_bytes``; uneven TP slices may need 64, 32 or 16."""
    for kb in (128, 64, 32, 16):
        if packed_k_bytes % kb == 0:
            return kb
    raise ValueError(f"Mistral MXFP4 decode K bytes {packed_k_bytes} is not a multiple of 16")


def _miss_kwargs(misses, roles: tuple[str, str], routes: int,
                 packed: torch.Tensor, scale: torch.Tensor) -> dict | None:
    """Kernel kwargs for a decode GEMV reading the slots being filled from host memory
    (OffloadMoeCache.miss_reads): ``roles`` are the packed and scale bank names. The fill copies
    whole contiguous rows, so the pool and host bank must share that layout."""
    if misses is None or routes <= 0:
        return None
    plan, bank = misses
    for t, role in ((packed, roles[0]), (scale, roles[1])):
        assert t.stride(2) == 1 and t.stride(1) == t.shape[2] and t.dtype == torch.uint8, (role, t.stride())
        assert t[0].numel() * t.element_size() == bank[role][1] == t.stride(0) * t.element_size(), (role, bank)
    return dict(MISS=True, ev_ptr=plan[0], src_ptr=plan[1], num_ptr=plan[2], hostp_ptr=plan[3],
                BANK_P=bank[roles[0]][0], BANK_S=bank[roles[1]][0], MP=triton.next_power_of_2(routes))


def routed_experts_mistral_fp4(
    x: torch.Tensor,             # [T, latent=768] bf16
    slots: torch.Tensor,         # [T, top_k] int32 expert/slot ids (-1 = inactive)
    topk_weights: torch.Tensor,  # [T, top_k] fp32
    w1_packed: torch.Tensor,     # [S, I_local, 768//2] uint8
    w1_scale: torch.Tensor,      # [S, I_local, 768//32] uint8 e8m0
    w2_packed: torch.Tensor,     # [S, 768, I_local//2] uint8
    w2_scale: torch.Tensor,      # [S, 768, I_local//32] uint8 e8m0
    *,
    clamp_scale: float = 16.0,
    act_block: int = 32,
    comm=None,
    misses=None,
) -> torch.Tensor:
    """Decode path: one route per GEMV slot, latent [T, 768] BF16 output.

    ``misses`` (OffloadMoeCache.miss_reads): the cache's copy plan of the slots this step fills,
    whose w1/w2 rows the two GEMVs copy from host memory into the slot while computing."""
    T, top_k = slots.shape
    latent = x.shape[1]
    from freetoken.kernel.triton.mistral5_fused import expert_project, fused_enabled

    if x.is_cuda and act_block == 32 and fused_enabled():
        act = expert_project(
            x, w1_packed, w1_scale, slots, w1=True, clamp_scale=clamp_scale,
            miss_kwargs=_miss_kwargs(misses, ("w1", "w1_scale"), T * top_k, w1_packed, w1_scale))
        y = expert_project(
            act.view(T * top_k, -1), w2_packed, w2_scale, slots, w1=False,
            miss_kwargs=_miss_kwargs(misses, ("w2", "w2_scale"), T * top_k, w2_packed, w2_scale))
        return _combine_routes(y, topk_weights, comm)
    xq = mxfp8_roundtrip(x, act_block)
    h = _grouped_decode(
        xq, w1_packed, w1_scale, slots, None,
        a_row_is_route=False, mul_routed_weight=False,
        block_size_kb=_decode_block_size(w1_packed.shape[2]),
        miss_kwargs=_miss_kwargs(misses, ("w1", "w1_scale"), T * top_k, w1_packed, w1_scale),
    )  # [T, top_k, I_local] bf16
    i_local = h.shape[-1]
    act = clamped_relu2_mxfp8_roundtrip(h, clamp_scale, act_block).reshape(T * top_k, i_local)
    y = _grouped_decode(
        act, w2_packed, w2_scale, slots, None,
        a_row_is_route=True, mul_routed_weight=False,
        block_size_kb=_decode_block_size(w2_packed.shape[2]),
        miss_kwargs=_miss_kwargs(misses, ("w2", "w2_scale"), T * top_k, w2_packed, w2_scale),
    )  # [T, top_k, latent] bf16
    assert y.shape == (T, top_k, latent)
    return _combine_routes(y, topk_weights, comm)


def _hip_prefill(x: torch.Tensor, top_k: int, i_local: int, latent: int, act_block: int) -> bool:
    """Whether the prompt's experts take the HIP kernels (kernel/mistral5_experts.py), whose tiles fix these sizes."""
    from freetoken.kernel.triton.mistral5_fused import fused_enabled

    return (_HIP_EXPERTS and torch.version.hip is not None and x.is_cuda and fused_enabled() and top_k == 10
            and act_block == 32 and i_local % 64 == 0 and latent % 64 == 0)


def routed_experts_mistral_fp4_prefill(
    x: torch.Tensor,
    slots: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_packed: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    clamp_scale: float = 16.0,
    act_block: int = 32,
    num_rows: int | None = None,
    slot_map: torch.Tensor | None = None,
    comm=None,
) -> torch.Tensor:
    """Prefill path: one aligned grouped GEMM per expert projection.

    ``slot_map`` (expert id -> slot of the offload cache) keeps ``slots`` as expert ids, so the
    expert grouping, tiles and padding are the full-layer prefill's; only the bank row each block
    reads is mapped to its slot.
    """
    T, top_k = slots.shape
    routes = T * top_k
    latent = x.shape[1]
    i_local = w1_packed.shape[1]
    if routes == 0:
        out = torch.zeros((T, latent), dtype=torch.bfloat16, device=x.device)
        return comm.all_reduce(out) if comm is not None else out
    # num_rows is the expert-id range of moe_align_block_size, not the bank's row count: a slot-cache
    # pool or scattered buffer can be larger than the experts.
    default_rows = slot_map.numel() if slot_map is not None else w1_packed.shape[0]
    num_rows = int(num_rows if num_rows is not None else default_rows)
    # two pipeline stages (the next K tile is read while this one multiplies): 2.1-2.4x faster than 8 warps and one
    # stage on a 7900 XTX and XT at 8192 tokens, the same tiles and so the same sums
    cfg = dict(
        BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64, GROUP_SIZE_M=1,
        num_warps=4, num_stages=2,
    )
    hip = _hip_prefill(x, top_k, i_local, latent, act_block)
    if hip:
        from freetoken.kernel.mistral5_experts import ROWS, expert_combine, expert_gemm

        cfg["BLOCK_SIZE_M"] = ROWS
    bm = cfg["BLOCK_SIZE_M"]
    sorted_ids, expert_ids, ntpp = moe_align_block_size(slots.contiguous(), bm, num_rows)
    if slot_map is not None:
        expert_ids = blocks_to_slots(expert_ids, slot_map)
    tw = topk_weights.reshape(-1).contiguous()
    xq = mxfp8_roundtrip(x, act_block, dtype=torch.float16 if hip else None)
    between, prefill_hooks.BETWEEN[0] = prefill_hooks.BETWEEN[0], None
    if hip and _PART_MIB > 0:
        size = max(1, int(_PART_MIB * 2**20) // (bm * i_local * 2))
        y = torch.empty((routes, latent), dtype=torch.bfloat16, device=x.device)
        blocks = sorted_ids.numel() // bm
        # the caller's work (an all-reduce of the other branch) goes after a third of the blocks
        cut = max(1, routes * 13 // (40 * bm)) if between is not None else 0
        bounds = [*range(0, cut, size), *range(cut, blocks, size), blocks]
        h = torch.empty((min(size, blocks) * bm, i_local), dtype=xq.dtype, device=x.device)
        part = sorted_ids, expert_ids, ntpp
        for at, to in zip(bounds, bounds[1:]):
            if between is not None and at == cut:
                between()
            acts = h[:(to - at) * bm]
            expert_gemm(xq, w1_packed, w1_scale.view(torch.uint8), acts, *part, clamp_scale, placed=routes, start=at)
            expert_gemm(acts, w2_packed, w2_scale.view(torch.uint8), y, *part, placed=routes, start=at)
        combined = expert_combine(y.view(T, top_k, latent), topk_weights.float().contiguous())
        return comm.all_reduce(combined) if comm is not None else combined
    h = torch.empty((T, top_k, i_local), dtype=xq.dtype, device=x.device)
    blocks = [(sorted_ids, expert_ids, ntpp)]
    if between is not None:
        # two thirds of the blocks, the caller's work, the others: its all-reduce ends before the second projection
        cut = routes * 13 // (20 * bm)
        blocks = [(sorted_ids[:cut * bm], expert_ids[:cut], ntpp), (sorted_ids[cut * bm:], expert_ids[cut:], ntpp - cut * bm)]
    for part in blocks:
        if hip:
            expert_gemm(xq, w1_packed, w1_scale.view(torch.uint8), h.view(routes, i_local), *part, clamp_scale)
        else:
            _grouped_prefill_project(xq, w1_packed, w1_scale, h, tw, *part, routes, top_k, cfg)
        if between is not None:
            between()
            between = None
    y = torch.empty((T, top_k, latent), dtype=torch.bfloat16, device=x.device)
    if hip:  # the first projection's launch has applied the activation
        expert_gemm(h.view(routes, i_local), w2_packed, w2_scale.view(torch.uint8), y.view(routes, latent), sorted_ids, expert_ids, ntpp)
        combined = expert_combine(y, topk_weights.float().contiguous())
        return comm.all_reduce(combined) if comm is not None else combined
    act = clamped_relu2_mxfp8_roundtrip(h, clamp_scale, act_block).reshape(routes, i_local)
    _grouped_prefill_project(
        act, w2_packed, w2_scale, y, tw,
        sorted_ids, expert_ids, ntpp, routes, 1, cfg,
    )
    return _combine_routes(y, topk_weights, comm)


def slice_mistral_expert_banks_tp(
    w1_packed: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    rank: int,
    world_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice full expert banks along the intermediate axis for one TP rank.

    w1 rows ``[off:off+local]``, w2 packed K bytes ``[off/2 : (off+local)/2]`` and
    w2 e8m0 scale blocks ``[off/32 : (off+local)/32]``. Local size and offset must
    be 32-aligned (e8m0 block alignment).
    """
    i_full = w1_packed.shape[1]
    if i_full % world_size:
        raise ValueError(f"intermediate {i_full} is not divisible by tp_size {world_size}")
    local = i_full // world_size
    off = rank * local
    if off % 32 or local % 32:
        raise ValueError(f"TP intermediate slice [{off}, {off + local}) is not 32-aligned")
    w1_p = w1_packed[:, off:off + local, :].contiguous()
    w1_s = w1_scale[:, off:off + local, :].contiguous()
    w2_p = w2_packed[:, :, off // 2:(off + local) // 2].contiguous()
    w2_s = w2_scale[:, :, off // 32:(off + local) // 32].contiguous()
    return w1_p, w1_s, w2_p, w2_s


__all__ = [
    "MISTRAL_MXFP4_BANK_SCHEMA",
    "routed_experts_mistral_fp4",
    "routed_experts_mistral_fp4_prefill",
    "slice_mistral_expert_banks_tp",
]
