"""Mistral 5 Nano non-gated MXFP4 expert kernels vs a torch dequant reference."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

LATENT, INNER, CLAMP = 768, 4096, 16.0
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def _banks(experts=4, seed=0, device="cuda"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    def u8(*shape, low=0, high=256):
        return torch.randint(low, high, shape, dtype=torch.uint8, generator=g).to(device)
    return (
        u8(experts, INNER, LATENT // 2),
        u8(experts, INNER, LATENT // 32, low=118, high=130),
        u8(experts, LATENT, INNER // 2),
        u8(experts, LATENT, INNER // 32, low=118, high=130),
    )


def _dequant(packed, scale, lut):
    lo, hi = lut[(packed & 0xF).long()], lut[(packed >> 4).long()]
    vals = torch.stack([lo, hi], dim=-1).flatten(-2)
    s = torch.exp2(scale.view(torch.uint8).float() - 127.0).repeat_interleave(32, dim=-1)
    return vals * s


def _reference(x, slots, weights, banks):
    from freetoken.models.mistral5_nano import reference as ref

    w1p, w1s, w2p, w2s = (t.cpu() for t in banks)
    lut = E2M1
    W1 = _dequant(w1p, w1s, lut)  # [E, INNER, LATENT]
    W2 = _dequant(w2p, w2s, lut)  # [E, LATENT, INNER]
    x_cpu = x.cpu()
    slots_c = slots.cpu()
    w_c = weights.cpu()
    T, topk = slots.shape
    out = torch.zeros(T, LATENT, dtype=torch.float32)
    for t in range(T):
        for r in range(topk):
            e = int(slots_c[t, r])
            y = ref._moe_expert_from_dequant(x_cpu[t:t + 1], W1[e], W2[e], clamp_scale=CLAMP, act_quant=True)
            out[t] += w_c[t, r].float() * y[0].float()
    return out.to(torch.bfloat16)


def _inputs(T, topk, experts=4, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(T, LATENT, generator=g) * 0.5).to("cuda", torch.bfloat16)
    slots = torch.stack([torch.randperm(experts, generator=g)[:topk] for _ in range(T)])
    slots = slots.to("cuda", dtype=torch.int32).contiguous()
    w = torch.rand(T, topk, generator=g) * 1.5
    return x, slots, w.to("cuda", dtype=torch.float32).contiguous()


def test_activation_roundtrip_and_clamped_relu2_match_reference():
    from freetoken.kernel.triton.mistral_mxfp4 import (
        clamped_relu2_mxfp8_roundtrip,
        mxfp8_roundtrip,
    )
    from freetoken.models.mistral5_nano import reference as ref

    torch.manual_seed(0)
    x = (torch.randn(7, LATENT, device="cuda", dtype=torch.bfloat16) * 0.3)
    got = mxfp8_roundtrip(x, 32)
    # reference: float -> mxfp8 roundtrip -> bf16 (exact on bf16 grid)
    q, e = ref.quantize_activation_mxfp8(x.float(), 32)
    want = ref.dequantize_activation_mxfp8(q, e, 32).to(torch.bfloat16)
    assert torch.equal(got.cpu(), want.cpu())

    h = (torch.randn(9, INNER, device="cuda", dtype=torch.bfloat16) * 0.5)
    got_act = clamped_relu2_mxfp8_roundtrip(h, CLAMP, 32)
    h_act = ref.clamped_relu2(h.cpu(), CLAMP, round_before_square=True)
    qa, ea = ref.quantize_activation_mxfp8(h_act.float(), 32)
    want_act = ref.dequantize_activation_mxfp8(qa, ea, 32).to(torch.bfloat16)
    assert torch.equal(got_act.cpu(), want_act.cpu())


def test_decode_and_prefill_match_dequant_reference():
    from freetoken.moe.fused_mistral_fp4 import (
        routed_experts_mistral_fp4,
        routed_experts_mistral_fp4_prefill,
    )

    banks = _banks()
    x, slots, w = _inputs(T=4, topk=2)
    want = _reference(x, slots, w, banks).float()
    got = routed_experts_mistral_fp4(x, slots, w, *banks, clamp_scale=CLAMP).cpu().float()
    torch.cuda.synchronize()
    diff = (got - want).abs()
    rel = diff.pow(2).mean().sqrt() / (want.pow(2).mean().sqrt() + 1e-8)
    assert rel < 2e-2, (rel.item(), diff.max().item())
    assert diff.max().item() < 2e-2 * want.abs().max().item() + 2e-2

    got_pre = routed_experts_mistral_fp4_prefill(x, slots, w, *banks, clamp_scale=CLAMP, num_rows=4).cpu().float()
    torch.cuda.synchronize()
    diff_p = (got_pre - want).abs()
    rel_p = diff_p.pow(2).mean().sqrt() / (want.pow(2).mean().sqrt() + 1e-8)
    assert rel_p < 2e-2, (rel_p.item(), diff_p.max().item())
    assert diff_p.max().item() < 2e-2 * want.abs().max().item() + 2e-2
    # deterministic repeat + decode/prefill closeness
    assert torch.equal(routed_experts_mistral_fp4(x, slots, w, *banks, clamp_scale=CLAMP).cpu(), got.to(torch.bfloat16))
    bit_same = (got_pre.to(torch.bfloat16) == got.to(torch.bfloat16)).float().mean().item()
    assert bit_same > 0.98, bit_same


def test_tp2_intermediate_slicing_reassembles_and_aligns():
    from freetoken.moe.fused_mistral_fp4 import (
        routed_experts_mistral_fp4,
        routed_experts_mistral_fp4_prefill,
        slice_mistral_expert_banks_tp,
    )

    banks = _banks()
    x, slots, w = _inputs(T=3, topk=2)
    full = routed_experts_mistral_fp4(x, slots, w, *banks, clamp_scale=CLAMP)
    s0 = slice_mistral_expert_banks_tp(*banks, rank=0, world_size=2)
    s1 = slice_mistral_expert_banks_tp(*banks, rank=1, world_size=2)
    assert s0[0].shape == (4, INNER // 2, LATENT // 2)
    assert s0[1].shape == (4, INNER // 2, LATENT // 32)
    assert s0[2].shape == (4, LATENT, INNER // 4)
    assert s0[3].shape == (4, LATENT, INNER // 64)
    p0 = routed_experts_mistral_fp4(x, slots, w, *s0, clamp_scale=CLAMP)
    p1 = routed_experts_mistral_fp4(x, slots, w, *s1, clamp_scale=CLAMP)
    got = (p0.float() + p1.float()).to(torch.bfloat16)
    diff = (got.float() - full.float()).abs()
    rel = diff.pow(2).mean().sqrt() / (full.float().pow(2).mean().sqrt() + 1e-8)
    assert rel < 2e-2, (rel.item(), diff.max().item())
    q0 = routed_experts_mistral_fp4_prefill(x, slots, w, *s0, clamp_scale=CLAMP, num_rows=4)
    q1 = routed_experts_mistral_fp4_prefill(x, slots, w, *s1, clamp_scale=CLAMP, num_rows=4)
    gotp = (q0.float() + q1.float()).to(torch.bfloat16)
    diffp = (gotp.float() - full.float()).abs()
    relp = diffp.pow(2).mean().sqrt() / (full.float().pow(2).mean().sqrt() + 1e-8)
    assert relp < 2e-2, (relp.item(), diffp.max().item())


def test_inactive_slot_is_zero_no_read():
    from freetoken.moe.fused_mistral_fp4 import routed_experts_mistral_fp4

    clean = _banks()
    x, slots, w = _inputs(T=2, topk=2)
    slots = slots.clone()
    slots[0, 1] = -1
    w = w.clone()
    w[0, 1] = 0.0
    used = set(int(v) for v in slots[slots >= 0].tolist())
    poisoned = [t.clone() for t in clean]
    for t in poisoned:
        for e in range(t.shape[0]):
            if e not in used:
                t[e] = 0xFF
    got = routed_experts_mistral_fp4(x, slots, w, *poisoned, clamp_scale=CLAMP)
    got_clean = routed_experts_mistral_fp4(x, slots, w, *clean, clamp_scale=CLAMP)
    assert torch.isfinite(got).all()
    assert torch.equal(got, got_clean)


@pytest.mark.parametrize("fused", ["0", "1"])
def test_decode_miss_reads_fill_slots_bit_exact(fused, monkeypatch):
    """FREETOKEN_MOE_MISS_READS: a decode GEMV program whose slot is in the cache's copy plan
    copies its rows from the host bank into the slot and computes the prefilled slots' bits."""
    from freetoken.moe.fused_mistral_fp4 import routed_experts_mistral_fp4

    monkeypatch.setenv("FREETOKEN_MISTRAL_FUSED", fused)

    host = _banks(experts=4, seed=7, device="cuda")
    x, _, w = _inputs(T=2, topk=2, experts=4, seed=3)
    # slots point into a 4-slot pool; host expert 1 fills slot 0 and host expert 3 fills slot 2
    slots = torch.tensor([[0, 1], [2, 1]], dtype=torch.int32, device="cuda")
    pref = [torch.randint(0, 256, b.shape, dtype=torch.uint8, device="cuda") for b in host]
    for k in range(4):
        pref[k][0].copy_(host[k][1])
        pref[k][1].copy_(host[k][0])
        pref[k][2].copy_(host[k][3])
    want = routed_experts_mistral_fp4(x, slots, w, *pref, clamp_scale=CLAMP)

    pool = [b.clone() for b in pref]
    for b in pool:  # poison the slots the plan fills
        b[0].fill_(0xA5)
        b[2].fill_(0x5A)
    ev = torch.tensor([0, 2, -1, -1], dtype=torch.int32, device="cuda")
    src = torch.tensor([1, 3, 0, 0], dtype=torch.int32, device="cuda")
    num = torch.tensor([2], dtype=torch.int64, device="cuda")
    hostp = torch.tensor([b.data_ptr() for b in host], dtype=torch.int64, device="cuda")
    bank = {
        "w1": (0, host[0][0].numel()), "w1_scale": (1, host[1][0].numel()),
        "w2": (2, host[2][0].numel()), "w2_scale": (3, host[3][0].numel()),
    }
    got = routed_experts_mistral_fp4(x, slots, w, *pool, clamp_scale=CLAMP, misses=((ev, src, num, hostp), bank))
    torch.cuda.synchronize()
    assert torch.equal(got.cpu(), want.cpu())
    for k in range(4):
        assert torch.equal(pool[k][0].cpu(), pref[k][0].cpu()), k
        assert torch.equal(pool[k][2].cpu(), pref[k][2].cpu()), k
