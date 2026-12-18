"""Mistral MXFP4 bank schema, byte accounting and TP intermediate slicing (CPU)."""

from __future__ import annotations

import pytest
import torch

from freetoken.moe.fused_mistral_fp4 import (
    MISTRAL_MXFP4_BANK_SCHEMA,
    slice_mistral_expert_banks_tp,
)
from freetoken.moe.offload_cache import _BANK_BYTES_PER_EXPERT, _BANK_SCHEMAS


def test_bank_schema_and_bytes():
    assert MISTRAL_MXFP4_BANK_SCHEMA == ("w1", "w1_scale", "w2", "w2_scale")
    assert _BANK_SCHEMAS["mistral_fp4"] == MISTRAL_MXFP4_BANK_SCHEMA
    # 29 layers x 512 experts, 3,342,336 B/expert (N0.3 / headers.json)
    assert _BANK_BYTES_PER_EXPERT["mistral_fp4"](768, 4096) == 3_342_336
    assert 29 * 512 * 3_342_336 == 49_627_004_928


def test_tp2_slicing_shapes_and_e8m0_alignment():
    w1p = torch.zeros(2, 4096, 384, dtype=torch.uint8)
    w1s = torch.zeros(2, 4096, 24, dtype=torch.uint8)
    w2p = torch.zeros(2, 768, 2048, dtype=torch.uint8)
    w2s = torch.zeros(2, 768, 128, dtype=torch.uint8)
    for rank in (0, 1):
        p, s, dp, ds = slice_mistral_expert_banks_tp(
            w1p, w1s, w2p, w2s, rank=rank, world_size=2
        )
        assert p.shape == (2, 2048, 384)
        assert s.shape == (2, 2048, 24)
        assert dp.shape == (2, 768, 1024)
        assert ds.shape == (2, 768, 64)
        # Rank slices reassemble the full banks byte-exact.
    p0, s0, dp0, ds0 = slice_mistral_expert_banks_tp(w1p, w1s, w2p, w2s, rank=0, world_size=2)
    p1, s1, dp1, ds1 = slice_mistral_expert_banks_tp(w1p, w1s, w2p, w2s, rank=1, world_size=2)
    assert torch.equal(torch.cat([p0, p1], dim=1), w1p)
    assert torch.equal(torch.cat([s0, s1], dim=1), w1s)
    assert torch.equal(torch.cat([dp0, dp1], dim=2), w2p)
    assert torch.equal(torch.cat([ds0, ds1], dim=2), w2s)


def test_tp_slicing_requires_e8m0_block_alignment():
    w1p = torch.zeros(1, 40, 384, dtype=torch.uint8)
    w1s = torch.zeros(1, 40, 24, dtype=torch.uint8)
    w2p = torch.zeros(1, 768, 20, dtype=torch.uint8)
    w2s = torch.zeros(1, 768, 2, dtype=torch.uint8)
    with pytest.raises(ValueError, match="32-aligned"):
        slice_mistral_expert_banks_tp(w1p, w1s, w2p, w2s, rank=0, world_size=2)


def test_prefill_slot_map_maps_blocks_and_clamps_padding():
    from freetoken.moe.fused import blocks_to_slots

    # expert id -> slot in a pool larger than the expert set, shuffled
    slot_map = torch.tensor([5, 2, 9, 0], dtype=torch.int32)
    expert_ids = torch.tensor([0, 2, 1, 3], dtype=torch.int32)
    assert torch.equal(blocks_to_slots(expert_ids, slot_map), torch.tensor([5, 9, 2, 0], dtype=torch.int32))
    # padded blocks past num_tokens_post_padded hold -1 (or unset garbage): clamped into the pool
    padded = torch.tensor([-1, 0, 7, -2147483648], dtype=torch.int32)
    mapped = blocks_to_slots(padded, slot_map)
    assert torch.equal(mapped, torch.tensor([5, 5, 0, 5], dtype=torch.int32))
    assert int(mapped.min()) >= 0 and int(mapped.max()) < 10


def test_mistral_kernel_declares_prefill_slot_map():
    from freetoken.layers.quantization.moe.mxfp4 import TritonMistralMxfp4MoEKernel

    assert TritonMistralMxfp4MoEKernel.supports_prefill_slot_map is True
    # enabled at runtime through FREETOKEN_PREFILL_CACHED_MAX until measured
    assert TritonMistralMxfp4MoEKernel.prefill_cached_max is None


def test_mistral_kernel_declares_decode_reads_misses_and_layout():
    from freetoken.layers.quantization.moe.mxfp4 import TritonMistralMxfp4MoEKernel
    from freetoken.moe.fused_mistral_fp4 import _miss_kwargs

    assert TritonMistralMxfp4MoEKernel.decode_reads_misses == ("w1", "w1_scale", "w2", "w2_scale")
    w1p = torch.zeros(3, 2240, 384, dtype=torch.uint8)
    w1s = torch.zeros(3, 2240, 24, dtype=torch.uint8)
    plan = (torch.zeros(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int64), torch.zeros(4, dtype=torch.int64))
    bank = {"w1": (0, 2240 * 384), "w1_scale": (1, 2240 * 24)}
    kw = _miss_kwargs((plan, bank), ("w1", "w1_scale"), 10, w1p, w1s)
    assert kw["MISS"] is True and kw["BANK_P"] == 0 and kw["BANK_S"] == 1 and kw["MP"] == 16
    assert _miss_kwargs((plan, bank), ("w1", "w1_scale"), 0, w1p, w1s) is None
    with pytest.raises(AssertionError):
        _miss_kwargs((plan, bank), ("w1", "w1_scale"), 10, w1p.transpose(0, 1), w1s)
