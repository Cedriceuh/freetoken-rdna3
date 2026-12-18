"""Mistral 5 Nano MXFP4 grouped prefill through the slot cache: expert ids stay raw so the tiles, padding and
order match the full-layer prefill, and only the bank row each block reads is mapped to its pool slot; the
bf16 output must then be bit-identical."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

LATENT, INNER, CLAMP = 768, 4096, 16.0
EXPERTS, POOL = 4, 10  # the pool buffer is larger than the expert set

# full intermediate, TP=2 even rank slice, and the two TP=2 0.55 (2240 / 1856) slices (32-aligned e8m0 blocks)
SLICES = [
    pytest.param(0, INNER, id="full"),
    pytest.param(0, INNER // 2, id="tp_even"),
    pytest.param(0, 2240, id="tp_055_r0"),
    pytest.param(2240, 1856, id="tp_055_r1"),
]

CASES = [
    pytest.param(2, [[0, 1], [2, 0]], id="small"),
    pytest.param(5, [[0, 1], [2, 3], [0, 2], [1, 3], [3, 0]], id="all_experts"),
]


def _banks(device):
    g = torch.Generator(device="cpu").manual_seed(17)

    def u8(*shape, low=0, high=256):
        return torch.randint(low, high, shape, dtype=torch.uint8, generator=g).to(device)

    return (
        u8(EXPERTS, INNER, LATENT // 2),
        u8(EXPERTS, INNER, LATENT // 32, low=118, high=130),
        u8(EXPERTS, LATENT, INNER // 2),
        u8(EXPERTS, LATENT, INNER // 32, low=118, high=130),
    )


def _slice_banks(banks, offset, size):
    """The rank's intermediate slice, cut like TritonMistralMxfp4MoEKernel.pack."""
    w1, w1s, w2, w2s = banks
    return (
        w1[:, offset:offset + size, :].contiguous(),
        w1s[:, offset:offset + size, :].contiguous(),
        w2[:, :, offset // 2:(offset + size) // 2].contiguous(),
        w2s[:, :, offset // 32:(offset + size) // 32].contiguous(),
    )


def _scatter(bank, perm, device):
    """A POOL-row bank holding expert e at slot perm[e], with every other row poisoned."""
    out = torch.empty((POOL, *bank.shape[1:]), dtype=bank.dtype, device=device)
    out.fill_(0xFF)
    out[perm.long()] = bank
    return out


@pytest.mark.parametrize("offset,size", SLICES)
@pytest.mark.parametrize("T,slot_rows", CASES)
def test_mapped_prefill_is_bit_identical(T, slot_rows, offset, size):
    from freetoken.moe.fused_mistral_fp4 import routed_experts_mistral_fp4_prefill

    dev = torch.device("cuda")
    banks = _slice_banks(_banks(dev), offset, size)
    g = torch.Generator(device="cpu").manual_seed(1000 + offset + size)
    perm = torch.randperm(POOL, generator=g)[:EXPERTS].to(dev, torch.int32)
    assert POOL > EXPERTS and int(perm.max()) < POOL
    pool = tuple(_scatter(b, perm, dev) for b in banks)
    x = (torch.randn(T, LATENT, generator=g) * 0.5).to(dev, torch.bfloat16)
    slots = torch.tensor(slot_rows, dtype=torch.int32, device=dev).contiguous()
    top_k = slots.shape[1]
    w = (torch.rand(T, top_k, generator=g) * 1.5).to(dev, torch.float32).contiguous()

    ref = routed_experts_mistral_fp4_prefill(x, slots, w, *banks, clamp_scale=CLAMP, num_rows=EXPERTS)
    # num_rows omitted: a slot_map sets the expert-id range from its own length, not the pool's rows
    out = routed_experts_mistral_fp4_prefill(x, slots, w, *pool, clamp_scale=CLAMP, slot_map=perm)
    torch.cuda.synchronize()
    assert torch.equal(out, ref)
