"""Mistral 5 Nano torch-first block ops vs the N0.7 CPU reference (wide residual,
clamped_relu2, router, dense/shared MLP, latent MoE, shortcut ordering, fp32 head).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from freetoken.models.mistral5_nano import reference as ref
from freetoken.models.mistral5_nano import ops

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(autouse=True)
def _single_rank_tp():
    from freetoken.distributed import set_tp_info, try_get_tp_info

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


def _tiny_config(
    *, hidden=16, streams=3, latent=8, shared_inter=24, dense_inter=32,
    experts=8, topk=2, bias_space="score",
):
    args = SimpleNamespace(
        hidden_size=hidden,
        intermediate_size=dense_inter,
        moe_latent_size=latent,
        moe_intermediate_size=shared_inter,
        num_experts=experts,
        num_experts_per_tok=topk,
        routed_scaling_factor=3.16,
        router_bias_space=bias_space,
        activation_tanh_clamp_scale=16.0,
        num_residual_streams=streams,
        wide_residual_max_forget=0.1,
    )
    return SimpleNamespace(mistral5_args=args, rms_norm_eps=1e-5, quant=None)


def _vals(seed, *shape, device="cpu", dtype=torch.bfloat16, scale=0.3):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = (torch.randn(*shape, generator=g) * scale)
    return t.to(device=device, dtype=dtype)


def _assert_close(ours, want, tag, atol=2e-2, rtol=2e-2):
    ours, want = ours.float().cpu(), want.float().cpu()
    err = (ours - want).abs().max().item()
    assert torch.allclose(ours, want, atol=atol, rtol=rtol), f"{tag}: max_abs {err:.5f}"
    return err


@pytest.mark.parametrize("device", DEVICES)
def test_wide_residual_read_write_readout_and_norm(device):
    from freetoken.utils.torch_utils import torch_dtype

    torch.manual_seed(0)
    streams = _vals(1, 5, 3 * 16, device=device)
    read_logit = _vals(2, 3, device=device, dtype=torch.float32, scale=0.8)
    write_logit = _vals(3, 3, device=device, dtype=torch.float32, scale=0.8)
    retention_logit = _vals(4, 3, device=device, dtype=torch.float32, scale=0.8)
    norm_w = _vals(5, 16, device=device, scale=0.2) + 1.0
    update = _vals(6, 5, 16, device=device)
    with torch_dtype(torch.bfloat16):
        conn = ops.WideResidualConnection(3)
        readout = ops.WideResidualReadout(3)
        norm = ops.Mistral5RMSNorm(16, eps=1e-5)
    conn.read_logit = read_logit
    conn.write_logit = write_logit
    conn.retention_logit = retention_logit
    readout.read_logit = read_logit
    norm.weight = norm_w

    got_read = conn.read(streams, norm_w, 1e-5)
    want_read = ref.wide_residual_read(streams.cpu(), read_logit.cpu(), norm_w.cpu(), 1e-5)
    _assert_close(got_read, want_read, "wide read")
    got_write = conn.write(streams, update)
    want_write = ref.wide_residual_write(
        streams.cpu(), update.cpu(), write_logit.cpu(), retention_logit.cpu(), 0.1
    )
    _assert_close(got_write, want_write, "wide write")
    got_out = readout.read_normed(streams, norm_w, 1e-5)
    want_out = ref.wide_residual_readout(streams.cpu(), read_logit.cpu(), norm_w.cpu(), 1e-5)
    _assert_close(got_out, want_out, "wide readout")
    _assert_close(norm.forward(update), ref.rms_norm(update.cpu(), norm_w.cpu(), 1e-5), "rms norm")
    # state keys / fp32 connection logits
    sd = conn.state_dict()
    assert set(sd) == {"read_logit", "write_logit", "retention_logit"}
    assert conn.read_logit.dtype == torch.float32


@pytest.mark.parametrize("device", DEVICES)
def test_clamped_relu2_variants_match_reference(device):
    x = _vals(7, 6, 32, device=device, scale=1.5)
    for rbs in (False, True):
        got = ops.clamped_relu2(x, 16.0, round_before_square=rbs)
        want = ref.clamped_relu2(x.cpu(), 16.0, round_before_square=rbs)
        assert got.dtype == torch.bfloat16 and got.device.type == device
        _assert_close(got, want, f"clamped_relu2 rbs={rbs}", atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_router_matches_reference_and_tie_rule(device):
    from freetoken.utils.torch_utils import torch_dtype

    cfg = _tiny_config()
    with torch_dtype(torch.bfloat16):
        router = ops.Mistral5Router(cfg)
    # gate is stored BF16, router_biases F32
    router.gate.weight = _vals(8, 8, 16, device=device, scale=0.2)
    router.router_biases = _vals(9, 8, device=device, dtype=torch.float32, scale=0.05)
    x = _vals(10, 5, 16, device=device)
    got_logits, got_w, got_ids = router.route(x)
    want_logits = F.linear(x.cpu().float(), router.gate.weight.cpu().float())
    want_w, want_ids = ref.router_topk(
        want_logits, router.router_biases.cpu(), topk=2, routed_scale=3.16, bias_space="score"
    )
    assert torch.equal(got_ids.cpu(), want_ids), (got_ids, want_ids)
    _assert_close(got_logits, want_logits, "router logits", atol=2e-3, rtol=2e-3)
    _assert_close(got_w, want_w, "router weights", atol=2e-3, rtol=2e-3)

    # Deterministic tie rule: equal scores pick lower expert ids.
    logits = torch.zeros(2, 8, device=device, dtype=torch.float32)
    router.router_biases = torch.zeros(8, device=device, dtype=torch.float32)
    _, w_tie, ids_tie = router.route_from_logits(logits)
    assert ids_tie[0].cpu().tolist() == [0, 1]
    assert torch.allclose(w_tie.cpu(), torch.full((2, 2), 3.16 / 2))
    # Equal top scores at ids 3 and 6: lower id wins first.
    logits2 = torch.tensor([[0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0]], device=device)
    _, _, ids2 = router.route_from_logits(logits2)
    assert ids2[0, 0].item() == 3 and ids2[0, 1].item() == 6


@pytest.mark.parametrize("device", DEVICES)
def test_dense_mlp_and_fp32_head_match_reference(device):
    from freetoken.utils.torch_utils import torch_dtype

    cfg = _tiny_config()
    with torch_dtype(torch.bfloat16):
        mlp = ops.Mistral5DenseMLP(cfg, intermediate_size=32)
        head = ops.Mistral5FP32Head(vocab_size=11, hidden_size=16)
    mlp.w1.weight = _vals(11, 32, 16, device=device, scale=0.2)
    mlp.w2.weight = _vals(12, 16, 32, device=device, scale=0.2)
    head.weight = _vals(13, 11, 16, device=device, scale=0.2)
    x = _vals(14, 4, 16, device=device)
    got = mlp.forward(x)
    want = ref.dense_mlp(
        x.cpu(), mlp.w1.weight.cpu(), mlp.w2.weight.cpu(),
        mxfp8=False, clamp_scale=16.0, round_before_square=False,
    )
    _assert_close(got, want, "dense mlp")
    logits = head.forward(x)
    want_logits = ref.lm_head_logits_fp32(x.cpu(), head.weight.cpu())
    assert logits.dtype == torch.float32
    _assert_close(logits, want_logits, "fp32 head", atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_moe_and_shortcut_ordering_match_reference(device):
    from freetoken.utils.torch_utils import torch_dtype

    cfg = _tiny_config(hidden=16, streams=3, latent=8, shared_inter=24, experts=8, topk=2)
    with torch_dtype(torch.bfloat16):
        moe = ops.Mistral5MoE(cfg, layer_id=3)
        attn_conn = ops.WideResidualConnection(3)
        ffn_conn = ops.WideResidualConnection(3)
    moe.gate.weight = _vals(20, 8, 16, device=device, scale=0.2)
    moe.router_biases = _vals(21, 8, device=device, dtype=torch.float32, scale=0.05)
    moe.shortcut_wide_residual.read_logit = _vals(22, 3, device=device, dtype=torch.float32, scale=0.8)
    moe.shortcut_norm.weight = _vals(23, 16, device=device, scale=0.2) + 1.0
    moe.routed_expert_down_proj.weight = _vals(24, 8, 16, device=device, scale=0.2)
    moe.routed_expert_norm.weight = _vals(25, 8, device=device, scale=0.2) + 1.0
    moe.routed_expert_up_proj.weight = _vals(26, 16, 8, device=device, scale=0.2)
    moe.shared_experts.w1.weight = _vals(27, 24, 16, device=device, scale=0.2)
    moe.shared_experts.w2.weight = _vals(28, 16, 24, device=device, scale=0.2)
    attn_conn.read_logit = _vals(29, 3, device=device, dtype=torch.float32, scale=0.5)
    attn_conn.write_logit = _vals(30, 3, device=device, dtype=torch.float32, scale=0.8)
    attn_conn.retention_logit = _vals(31, 3, device=device, dtype=torch.float32, scale=0.8)
    ffn_conn.read_logit = _vals(32, 3, device=device, dtype=torch.float32, scale=0.8)
    ffn_conn.write_logit = _vals(33, 3, device=device, dtype=torch.float32, scale=0.8)
    ffn_conn.retention_logit = _vals(34, 3, device=device, dtype=torch.float32, scale=0.8)
    ffn_norm_w = _vals(35, 16, device=device, scale=0.2) + 1.0

    streams = _vals(40, 4, 48, device=device)
    mixer_update = _vals(41, 4, 16, device=device)

    def experts_fn(latent, ids, weights):
        out = torch.zeros_like(latent, dtype=torch.float32)
        for t in range(latent.shape[0]):
            for j in range(ids.shape[1]):
                out[t] += weights[t, j] * latent[t].float() * (1.0 + 0.1 * ids[t, j].float())
        return out.to(torch.bfloat16)

    out, res = ops.shortcut_moe_block(
        streams, mixer_update,
        attention_wide_residual=attn_conn, ffn_wide_residual=ffn_conn,
        ffn_norm_weight=ffn_norm_w, moe=moe, eps=1e-5, experts_fn=experts_fn,
    )

    # Independent CPU reference composition in the exact reference order.
    streams_c = streams.cpu()
    mixer_c = mixer_update.cpu()
    routed_normed = ref.wide_residual_read(
        streams_c, moe.shortcut_wide_residual.read_logit.cpu(), moe.shortcut_norm.weight.cpu(), 1e-5
    )
    streams_mid = ref.wide_residual_write(
        streams_c, mixer_c, attn_conn.write_logit.cpu(), attn_conn.retention_logit.cpu(), 0.1
    )
    ffn_input = ref.wide_residual_read(
        streams_mid, ffn_conn.read_logit.cpu(), ffn_norm_w.cpu(), 1e-5
    )
    logits_ref = F.linear(routed_normed.float(), moe.gate.weight.cpu().float())
    w_ref, ids_ref = ref.router_topk(logits_ref, moe.router_biases.cpu(), topk=2, routed_scale=3.16)
    latent_ref = ref.linear_bf16(routed_normed, moe.routed_expert_down_proj.weight.cpu())
    combined_ref = experts_fn(latent_ref, ids_ref, w_ref)
    normed_ref = ref.rms_norm(combined_ref, moe.routed_expert_norm.weight.cpu(), 1e-5)
    routed_ref = ref.linear_bf16(normed_ref, moe.routed_expert_up_proj.weight.cpu())
    shared_ref = ref.dense_mlp(
        ffn_input, moe.shared_experts.w1.weight.cpu(), moe.shared_experts.w2.weight.cpu(),
        mxfp8=False, clamp_scale=16.0, round_before_square=False,
    )
    update_ref = routed_ref + shared_ref
    out_ref = ref.wide_residual_write(
        streams_mid, update_ref, ffn_conn.write_logit.cpu(), ffn_conn.retention_logit.cpu(), 0.1
    )
    assert torch.equal(res["topk_ids"].cpu(), ids_ref)
    _assert_close(res["update"], update_ref, "moe update")
    _assert_close(out, out_ref, "shortcut block out")

    # A wrong ordering (routed branch reading post-mixer streams) must differ.
    wrong_normed = ref.wide_residual_read(
        streams_mid, moe.shortcut_wide_residual.read_logit.cpu(), moe.shortcut_norm.weight.cpu(), 1e-5
    )
    wrong_logits = F.linear(wrong_normed.float(), moe.gate.weight.cpu().float())
    w_wrong, ids_wrong = ref.router_topk(wrong_logits, moe.router_biases.cpu(), topk=2, routed_scale=3.16)
    wrong_latent = ref.linear_bf16(wrong_normed, moe.routed_expert_down_proj.weight.cpu())
    wrong_comb = experts_fn(wrong_latent, ids_wrong, w_wrong)
    wrong_routed = ref.linear_bf16(
        ref.rms_norm(wrong_comb, moe.routed_expert_norm.weight.cpu(), 1e-5),
        moe.routed_expert_up_proj.weight.cpu(),
    )
    wrong_update = wrong_routed + shared_ref
    wrong_out = ref.wide_residual_write(
        streams_mid, wrong_update, ffn_conn.write_logit.cpu(), ffn_conn.retention_logit.cpu(), 0.1
    )
    assert not torch.allclose(out.cpu().float(), wrong_out.float(), atol=2e-2, rtol=2e-2)

    # State-dict keys match the checkpoint mapping.
    sd = moe.state_dict()
    for key in (
        "shortcut_wide_residual.read_logit", "shortcut_norm.weight", "gate.weight",
        "router_biases", "routed_expert_down_proj.weight", "routed_expert_norm.weight",
        "routed_expert_up_proj.weight", "shared_experts.w1.weight",
        "shared_experts.w1.qscale_weight", "shared_experts.w2.weight",
    ):
        assert key in sd, key
