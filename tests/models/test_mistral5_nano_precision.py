"""Mistral 5 Nano N2.8 precision pins: rounding points, fp32 router/head, fp8/MXFP8 quant."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from freetoken.models.mistral5_nano import reference as ref


def _differing_value() -> torch.Tensor:
    """A BF16 value whose fp32-square and bf16-before-square clamped_relu2 differ."""
    grid = torch.linspace(0.01, 2.0, 8192).to(torch.bfloat16)
    a = ref.clamped_relu2(grid, 16.0, round_before_square=False)
    b = ref.clamped_relu2(grid, 16.0, round_before_square=True)
    idx = (a != b).nonzero()
    assert idx.numel() > 0
    return grid[idx[0, 0]].reshape(1, 1)


def test_clamped_relu2_dense_and_moe_rounding_points_are_pinned():
    v = _differing_value()
    c = 16.0 * torch.tanh(v.float() / 16.0)
    want_fp32 = torch.relu(c).square().to(torch.bfloat16)
    want_bf16 = torch.relu(c.to(torch.bfloat16)).square().to(torch.bfloat16)
    assert not torch.equal(want_fp32, want_bf16)
    got_fp32 = ref.clamped_relu2(v, 16.0, round_before_square=False)
    got_bf16 = ref.clamped_relu2(v, 16.0, round_before_square=True)
    assert torch.equal(got_fp32, want_fp32)
    assert torch.equal(got_bf16, want_bf16)

    # Dense/shared MLP kernel path squares in fp32.
    x = torch.zeros(1, 32, dtype=torch.bfloat16)
    x[0, 0] = v
    w1 = torch.zeros(32, 32, dtype=torch.bfloat16)
    w2 = torch.zeros(32, 32, dtype=torch.bfloat16)
    w1[0, 0] = 1.0
    w2[0, 0] = 1.0
    out_dense = ref.dense_mlp(x, w1, w2, mxfp8=False, round_before_square=False)
    assert torch.equal(out_dense[0, 0], want_fp32[0, 0])
    assert not torch.equal(out_dense[0, 0], want_bf16[0, 0])

    # Routed MoE expert fallback path casts to BF16 before relu/square.
    w1f = w1.float()
    w2f = w2.float()
    out_moe = ref._moe_expert_from_dequant(x, w1f, w2f, clamp_scale=16.0, act_quant=False)
    assert torch.equal(out_moe[0, 0], want_bf16[0, 0])
    assert not torch.equal(out_moe[0, 0], want_fp32[0, 0])


def test_router_and_lm_head_fp32_pins():
    from freetoken.models.mistral5_nano import ops

    torch.manual_seed(0)
    hidden, stream_n, n_experts = 32, 3, 8
    cfg = SimpleNamespace(
        mistral5_args=SimpleNamespace(
            hidden_size=hidden, num_experts=n_experts, num_experts_per_tok=2,
            routed_scaling_factor=3.16, router_bias_space="score",
            activation_tanh_clamp_scale=16.0, num_residual_streams=stream_n,
            wide_residual_max_forget=0.1,
        ),
        rms_norm_eps=1e-5, quant=None,
    )
    router = ops.Mistral5Router(cfg)
    router.gate.weight = torch.randn(n_experts, hidden).to(torch.bfloat16)
    router.router_biases = torch.zeros(n_experts, dtype=torch.float32)
    x = torch.randn(3, hidden).to(torch.bfloat16)
    logits = router.logits(x)
    manual = F.linear(x.float(), router.gate.weight.float())
    assert logits.dtype == torch.float32
    assert torch.equal(logits, manual)
    # bf16-rounded logits are a different precision choice (pinned off).
    bf16_logits = F.linear(x, router.gate.weight).float()
    assert not torch.equal(logits, bf16_logits)

    head = ops.Mistral5FP32Head(vocab_size=11, hidden_size=hidden)
    head.weight = torch.randn(11, hidden).to(torch.bfloat16)
    out = head.forward(x)
    want = F.linear(x.float(), head.weight.float())
    assert out.dtype == torch.float32 and torch.equal(out, want)


def test_fp8_scales_kv_rows_and_indexer_rows_pinned():
    amax = torch.tensor([1.0, 0.0, 448.0], dtype=torch.float32)
    scale, inv = ref.fp8_pow2_scale(amax, amax_floor=0.0)
    assert torch.equal(scale, torch.tensor([2.0 ** -8, 0.0, 1.0]))
    assert torch.equal(inv, torch.tensor([256.0, 0.0, 1.0]))
    assert scale[0].item() == 2.0 ** -8 and inv[0].item() == 256.0

    ones = torch.ones(1, 256, dtype=torch.bfloat16)
    rows = ref.write_fp8_ds_mla_rows(ones, ones, scale_floor=0.0)
    assert rows.shape == (1, 528) and rows.dtype == torch.uint8
    # e4m3(256) = 0x78; each 128-group scale is 2^-8 = 0x3b800000 little-endian.
    assert rows[0, :256].eq(0x78).all() and rows[0, 256:512].eq(0x78).all()
    expected_scale = torch.tensor([2.0 ** -8], dtype=torch.float32).view(torch.uint8).tolist()
    assert rows[0, 512:516].tolist() == expected_scale
    assert rows[0, 516:520].tolist() == expected_scale
    kd, vd, _ = ref.read_fp8_ds_mla_rows(rows)
    assert torch.equal(kd, torch.ones(1, 256)) and torch.equal(vd, torch.ones(1, 256))
    zeros = ref.write_fp8_ds_mla_rows(torch.zeros(1, 256, dtype=torch.bfloat16),
                                      torch.zeros(1, 256, dtype=torch.bfloat16))
    assert zeros.eq(0).all()

    k_norm = torch.ones(1, 128, dtype=torch.bfloat16)
    irows = ref.write_indexer_k_rows(k_norm, amax_floor=0.0)
    assert irows.shape == (1, 132)
    assert irows[0, :128].eq(0x78).all()
    assert irows[0, 128:132].tolist() == expected_scale
    codes, kscale = ref.read_indexer_k_rows(irows)
    assert torch.equal(codes, torch.full((1, 128), 256.0))
    assert kscale[0].item() == 2.0 ** -8


def test_mxfp8_activation_quant_rounding_pinned():
    x = torch.zeros(2, 32, dtype=torch.bfloat16)
    x[0] = 1.0
    q, e8m0 = ref.quantize_activation_mxfp8(x.float(), block=32)
    assert e8m0.tolist() == [[119], [0]]
    assert q[0].view(torch.uint8).eq(0x78).all()
    assert q[1].view(torch.uint8).eq(0).all()
    deq = ref.dequantize_activation_mxfp8(q, e8m0, block=32)
    assert torch.equal(deq[0], torch.ones(32))
    assert torch.equal(deq[1], torch.zeros(32))
    # round-trip through the kernel helper used by the routed experts is bit-exact
    from freetoken.models.mistral5_nano.reference import mxfp8_roundtrip

    rt = mxfp8_roundtrip(x.float(), 32)
    assert torch.equal(rt[0], torch.ones(32)) and torch.equal(rt[1], torch.zeros(32))
