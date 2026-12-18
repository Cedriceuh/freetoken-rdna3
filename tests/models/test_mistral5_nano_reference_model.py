"""Mistral 5 Nano CPU reference model (N0.7e): 40-block tiny forward, switches, MTP."""

from __future__ import annotations

import pytest
import torch

from freetoken.models.mistral5_nano.reference import (
    linear_dense,
    lm_head_logits_fp32,
    moe_mlp_forward,
    rms_norm,
)
from freetoken.models.mistral5_nano.reference_model import (
    forward_model,
    mtp_forward,
    sdsa_forward,
)
from tests.models.mistral5_nano_fixture import TINY, make_tiny_case


@pytest.fixture(scope="module")
def case():
    return make_tiny_case()


@pytest.fixture(scope="module")
def ref_result(case):
    return forward_model(
        case["input_ids"], case["state"], case["args"],
        expert_banks=case["expert_banks"],
        dense_mxfp8=True, kv_fp8=True, indexer_fp8=True,
    )


def test_tiny_model_shapes_debug_determinism_and_no_nan(case, ref_result):
    args = case["args"]
    ids = case["input_ids"]
    t_len = ids.numel()
    logits = ref_result["logits"]
    hidden = ref_result["hidden"]
    assert logits.shape == (t_len, TINY["vocab"]) and logits.dtype == torch.float32
    assert hidden.shape == (t_len, TINY["hidden"]) and hidden.dtype == torch.bfloat16
    assert torch.isfinite(logits).all() and torch.isfinite(hidden.float()).all()

    debug = ref_result["debug"]
    assert len(debug) == 40
    assert [d["block"] for d in debug] == list(range(40))
    assert sum(1 for d in debug if d["mixer"] == "linear_attention") == 32
    assert sum(1 for d in debug if d["mixer"] == "full_attention") == 8
    assert sum(1 for d in debug if d["ffn"] == "moe") == 28
    assert sum(1 for d in debug if d["ffn"] == "dense") == 4
    assert sum(1 for d in debug if d["ffn"] == "none") == 8
    # every SDSA block ran its own indexer/top-k (causal request-relative indices)
    sdsa_blocks = [3, 7, 12, 17, 22, 27, 32, 36]
    for b in sdsa_blocks:
        idx = debug[b]["indices"]
        assert idx.shape == (t_len, TINY["index_topk"])
        for t in range(t_len):
            valid = idx[t][idx[t] >= 0].tolist()
            assert all(0 <= p <= t for p in valid)
            assert len(valid) == min(TINY["index_topk"], t + 1)
    # every MoE block has top-2 expert ids and weights summing to 3.16 (not stored in debug;
    # check the router through a block rerun is done in the MoE test module)

    # deterministic repeat
    again = forward_model(
        ids, case["state"], args, expert_banks=case["expert_banks"],
        dense_mxfp8=True, kv_fp8=True, indexer_fp8=True,
    )
    assert torch.equal(again["logits"], logits)
    assert torch.equal(again["hidden"], hidden)
    # different input ids move the output
    other = forward_model(
        torch.tensor([2, 4, 1], dtype=torch.long), case["state"], args,
        expert_banks=case["expert_banks"],
    )
    assert other["logits"].shape == (3, TINY["vocab"])
    assert not torch.equal(other["logits"], logits[:3])


def test_precision_switches_change_outputs_within_tolerance(case, ref_result):
    from freetoken.models.mistral5_nano.reference import sdsa_indexer

    args = case["args"]
    ids = case["input_ids"]
    base = ref_result["logits"]
    base_std = float(base.std())
    base_max = float(base.abs().max())
    variants = {
        "bf16_dense": dict(dense_mxfp8=False, kv_fp8=True, indexer_fp8=True),
        "bf16_kv": dict(dense_mxfp8=True, kv_fp8=False, indexer_fp8=True),
        "all_bf16": dict(dense_mxfp8=False, kv_fp8=False, indexer_fp8=False),
    }
    for name, kw in variants.items():
        res = forward_model(
            ids, case["state"], args, expert_banks=case["expert_banks"], **kw
        )
        logits = res["logits"]
        assert torch.isfinite(logits).all(), name
        assert logits.shape == base.shape
        assert not torch.equal(logits, base), name
        diff = (logits - base).abs()
        rel_rms = float(diff.pow(2).mean().sqrt()) / max(base_std, 1e-6)
        # tiny random model: the three precision switches move the distribution by
        # ~0.5-0.6 relative RMS (recorded in NOTES-p1-parity); stay finite and bounded.
        assert rel_rms < 1.0, (name, rel_rms)
        assert float(diff.max()) < 3.0 * max(base_max, 1e-6), name

    # The indexer switch is wired even when the tiny top-3 selection happens to match:
    # compare indexer logits directly on the same hidden input.
    rng = torch.Generator().manual_seed(99)
    h = TINY["hidden"]
    hidden = (torch.randn(ids.numel(), h, generator=rng) * 0.2).to(torch.bfloat16)
    state = case["state"]
    p = "model.layers.3.self_attn"
    idx_fp8 = sdsa_indexer(
        hidden, q_input_norm_weight=state[f"{p}.indexer.q_input_norm.weight"],
        q_input_norm_bias=state[f"{p}.indexer.q_input_norm.bias"],
        wq_b=state[f"{p}.indexer.wq_b.weight"], qscale_wq_b=state[f"{p}.indexer.wq_b.qscale_weight"],
        wk=state[f"{p}.indexer.wk.weight"], weights_proj=state[f"{p}.indexer.weights_proj.weight"],
        k_norm_weight=state[f"{p}.indexer.k_norm.weight"], k_norm_bias=state[f"{p}.indexer.k_norm.bias"],
        n_heads=TINY["index_heads"], head_dim=TINY["index_dim"], mxfp8_wq_b=True, fp8=True,
    )
    idx_bf = sdsa_indexer(
        hidden, q_input_norm_weight=state[f"{p}.indexer.q_input_norm.weight"],
        q_input_norm_bias=state[f"{p}.indexer.q_input_norm.bias"],
        wq_b=state[f"{p}.indexer.wq_b.weight"], qscale_wq_b=state[f"{p}.indexer.wq_b.qscale_weight"],
        wk=state[f"{p}.indexer.wk.weight"], weights_proj=state[f"{p}.indexer.weights_proj.weight"],
        k_norm_weight=state[f"{p}.indexer.k_norm.weight"], k_norm_bias=state[f"{p}.indexer.k_norm.bias"],
        n_heads=TINY["index_heads"], head_dim=TINY["index_dim"], mxfp8_wq_b=True, fp8=False,
    )
    finite_mask = torch.isfinite(idx_fp8["logits"]) & torch.isfinite(idx_bf["logits"])
    assert not torch.equal(idx_fp8["logits"][finite_mask], idx_bf["logits"][finite_mask])
    # the full all-bf16 model also runs through the non-fp8 indexer path and is deterministic
    r1 = forward_model(ids, state, args, expert_banks=case["expert_banks"],
                       dense_mxfp8=False, kv_fp8=False, indexer_fp8=False)
    r2 = forward_model(ids, state, args, expert_banks=case["expert_banks"],
                       dense_mxfp8=False, kv_fp8=False, indexer_fp8=False)
    assert torch.equal(r1["logits"], r2["logits"])


def test_mtp_forward_skeleton_matches_manual_wiring(case, ref_result):
    args = case["args"]
    state = case["mtp_state"]
    experts = case["mtp_experts"]
    ids = case["input_ids"]
    emb = torch.nn.functional.embedding(ids, case["state"]["model.embed_tokens.weight"])
    hidden = ref_result["hidden"]
    res = mtp_forward(
        emb, hidden, state, args, experts=experts,
        lm_head_weight=case["state"]["lm_head.weight"],
    )
    assert res["hidden"].shape == hidden.shape and res["hidden"].dtype == torch.bfloat16
    assert res["logits"].shape == (ids.numel(), TINY["vocab"]) and res["logits"].dtype == torch.float32
    assert torch.isfinite(res["hidden"].float()).all() and torch.isfinite(res["logits"]).all()
    assert res["topk_ids"].shape == (ids.numel(), TINY["topk"])
    assert res["indices"].shape == (ids.numel(), TINY["index_topk"])

    # manual composition of the MTP block formulas
    eps = args.rms_norm_eps
    e = rms_norm(emb, state["mtp.norm_e.weight"], eps)
    h = rms_norm(hidden, state["mtp.norm_h.weight"], eps)
    x = linear_dense(
        torch.cat([e, h], dim=-1), state["mtp.eagle_linear.weight"],
        state["mtp.eagle_linear.qscale_weight"], mxfp8=True,
    )
    attn_in = rms_norm(x, state["mtp.layers.0.attention_norm.weight"], eps)
    attn_out, _ = sdsa_forward(
        attn_in, state, "mtp.layers.0.self_attn",
        num_heads=args.num_attention_heads, head_dim=args.head_dim,
        index_n_heads=args.index_n_heads, index_head_dim=args.index_head_dim,
        index_topk=args.index_topk, indexer_norm_eps=args.indexer_norm_eps,
        dense_mxfp8=True, kv_fp8=False, indexer_fp8=True,
    )
    residual = x + attn_out
    ffn_in = rms_norm(residual, state["mtp.layers.0.ffn_norm.weight"], eps)
    routed_in = rms_norm(x, state["mtp.layers.0.shortcut_norm.weight"], eps)
    mp = "mtp.layers.0.mlp"
    moe = moe_mlp_forward(
        routed_in, ffn_in,
        gate_weight=state[f"{mp}.gate.weight"],
        router_biases=state[f"{mp}.router_biases"],
        routed_expert_down_proj=state[f"{mp}.routed_expert_down_proj.weight"],
        routed_expert_norm_weight=state[f"{mp}.routed_expert_norm.weight"],
        routed_expert_up_proj=state[f"{mp}.routed_expert_up_proj.weight"],
        expert_w1={eid: (v[0], v[1]) for eid, v in experts.items()},
        expert_w2={eid: (v[2], v[3]) for eid, v in experts.items()},
        shared_w1=state[f"{mp}.shared_experts.w1.weight"],
        shared_w2=state[f"{mp}.shared_experts.w2.weight"],
        shared_qscale1=state[f"{mp}.shared_experts.w1.qscale_weight"],
        shared_qscale2=state[f"{mp}.shared_experts.w2.qscale_weight"],
        topk=args.num_experts_per_tok, routed_scale=args.routed_scaling_factor,
        bias_space=args.router_bias_space, clamp_scale=args.activation_tanh_clamp_scale,
        eps=eps, mxfp8_shared=True, act_quant=True,
    )
    exp_hidden = rms_norm(residual + moe["update"], state["mtp.norm.weight"], eps)
    exp_logits = lm_head_logits_fp32(exp_hidden, case["state"]["lm_head.weight"])
    assert torch.equal(res["hidden"], exp_hidden)
    assert torch.equal(res["logits"], exp_logits)
    assert torch.equal(res["topk_ids"], moe["topk_ids"])

    # the routed shortcut reads the PRE-attention residual (x), not the post-attn one:
    # an implementation reading ffn_in instead would change the router ids
    wrong_moe = moe_mlp_forward(
        ffn_in, ffn_in,
        gate_weight=state[f"{mp}.gate.weight"],
        router_biases=state[f"{mp}.router_biases"],
        routed_expert_down_proj=state[f"{mp}.routed_expert_down_proj.weight"],
        routed_expert_norm_weight=state[f"{mp}.routed_expert_norm.weight"],
        routed_expert_up_proj=state[f"{mp}.routed_expert_up_proj.weight"],
        expert_w1={eid: (v[0], v[1]) for eid, v in experts.items()},
        expert_w2={eid: (v[2], v[3]) for eid, v in experts.items()},
        shared_w1=state[f"{mp}.shared_experts.w1.weight"],
        shared_w2=state[f"{mp}.shared_experts.w2.weight"],
        shared_qscale1=state[f"{mp}.shared_experts.w1.qscale_weight"],
        shared_qscale2=state[f"{mp}.shared_experts.w2.qscale_weight"],
        topk=args.num_experts_per_tok, routed_scale=args.routed_scaling_factor,
        bias_space=args.router_bias_space, clamp_scale=args.activation_tanh_clamp_scale,
        eps=eps, mxfp8_shared=True, act_quant=True,
    )
    assert not torch.equal(wrong_moe["topk_ids"], moe["topk_ids"]) or not torch.equal(
        wrong_moe["update"], moe["update"]
    )
    # deterministic repeat
    res2 = mtp_forward(
        emb, hidden, state, args, experts=experts,
        lm_head_weight=case["state"]["lm_head.weight"],
    )
    assert torch.equal(res2["logits"], res["logits"])
    assert torch.equal(res2["hidden"], res["hidden"])
