"""Tiny deterministic Mistral 5 Nano case for the CPU reference tests (N0.7e).

A reduced but structurally complete 40-block model: hidden 32, vocab 16, GDP
2 heads x (8,4) with 3 Householder steps, SDSA 2 q heads x 256 + single KV head
with a 4x128 indexer, 4 MXFP4 experts top-2 with latent 32 and expert inner 64,
dense/shared FFN inner 64. Every tensor name matches ``map_weight_name``'s model
state-dict layout; routed experts are separate packed pieces. Weights are tiny
random values from a fixed generator seed so CPU runs are fast and deterministic.
"""

from __future__ import annotations

import dataclasses

import torch

from freetoken.models.mistral5_nano.args import load_args
from freetoken.utils.hf import RawConfigShim

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"

# Trimmed copy of the real params.json (shape fields are replaced for the tiny case).
PARAMS = {
    "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
    "n_heads": 16, "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-05,
    "vocab_size": 262144, "tied_embeddings": False, "max_position_embeddings": 1048576,
    "nope": "nope", "ssmax_scaling": False,
    "dsa": {
        "topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0,
        "match_nope": True, "ssmax_scaling": False, "norm_eps": 1e-06,
        "sharing": ",".join("full" if i in (5, 12, 21, 30, 39, 48, 57, 64) else "off" for i in range(72)),
        "fp8_indexer": True, "fp8_kv_cache": True,
    },
    "moe": {
        "num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16,
        "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768,
        "expert_latent_rms_norm": True, "shortcut_moe_pos1": True,
        "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
        "use_load_balancing_bias": True, "router_bias_space": "score",
    },
    "vision_encoder": {"image_token_id": 10, "hidden_size": 2048, "num_hidden_layers": 30},
    "mtp": {
        "n_layers": 1, "depth": 3, "is_moe": True, "shortcut_moe": True,
        "norm_strategy": "megatron", "target_activation_layers": "-1",
        "dsa": {"topk": 2048, "fp8_kv_cache": False},
    },
    "hybrid_layer_pattern": PATTERN, "layer_naming_convention": "megatron",
    "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
    "unemb_logits_in_fp32": True,
    "gdp": {
        "n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64,
        "conv_kernel_size": 4, "output_gate": "mamba2",
        "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3,
    },
    "residual": {
        "residual_discount": None,
        "wide_residual": {
            "num_residuals": 3, "wide_embedding": False, "write_init_scale": 0.01,
            "retention": {"init": 0.999, "max_forget": 0.1},
        },
    },
    "quantization": {
        "qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qdynamic_act": True,
        "qscheme_weight": "BLOCK", "use_ue8m0_for_qscales": True,
        "block_size_out": 1, "block_size_in": 32, "qformat_act": "fp8_e4m3",
    },
}

TINY = {
    "hidden": 32, "vocab": 16, "inter": 64, "latent": 32,
    "n_experts": 4, "topk": 2,
    "sdsa_heads": 2, "sdsa_head_dim": 256,
    "gdp_heads": 2, "gdp_qk": 8, "gdp_v": 4, "nhh": 3, "conv_k": 4,
    "index_heads": 4, "index_dim": 128, "index_topk": 3,
}
DEFAULT_IDS = (1, 3, 7, 2, 5)
DEFAULT_SEED = 20261217


def tiny_args():
    cfg = RawConfigShim({**PARAMS, "architectures": ["MistralLarge5ForCausalLM"]})
    args = load_args(cfg)
    return dataclasses.replace(
        args,
        hidden_size=TINY["hidden"], vocab_size=TINY["vocab"],
        intermediate_size=TINY["inter"], moe_latent_size=TINY["latent"],
        moe_intermediate_size=TINY["inter"], num_experts=TINY["n_experts"],
        num_experts_per_tok=TINY["topk"], num_attention_heads=TINY["sdsa_heads"],
        head_dim=TINY["sdsa_head_dim"], gdp_n_qk_heads=TINY["gdp_heads"],
        gdp_n_v_heads=TINY["gdp_heads"], gdp_qk_head_dim=TINY["gdp_qk"],
        gdp_v_head_dim=TINY["gdp_v"], gdp_num_householder=TINY["nhh"],
        gdp_conv_kernel=TINY["conv_k"], index_n_heads=TINY["index_heads"],
        index_head_dim=TINY["index_dim"], index_topk=TINY["index_topk"],
    )


def qscale_for(w: torch.Tensor, block: int = 32) -> torch.Tensor:
    n, k = w.shape
    amax = w.float().reshape(n, k // block, block).abs().amax(-1)
    return torch.exp2(torch.ceil(torch.log2(torch.clamp(amax / 448.0, min=1e-38)))).float()


def _expert(rng: torch.Generator, latent: int, inter: int):
    w1 = torch.randint(0, 256, (inter, latent // 2), dtype=torch.uint8, generator=rng)
    s1 = torch.randint(120, 131, (inter, latent // 32), dtype=torch.uint8, generator=rng)
    w2 = torch.randint(0, 256, (latent, inter // 2), dtype=torch.uint8, generator=rng)
    s2 = torch.randint(120, 131, (latent, inter // 32), dtype=torch.uint8, generator=rng)
    return w1, s1, w2, s2


def _sdsa_weights(rng, prefix: str, hidden: int, heads: int, hd: int):
    q_dim = heads * hd
    def w(rows, cols, scale=0.08):
        return (torch.randn(rows, cols, generator=rng) * scale).to(torch.bfloat16)
    out = {
        f"{prefix}.wq.weight": w(q_dim, hidden),
        f"{prefix}.wk.weight": w(hd, hidden),
        f"{prefix}.wv.weight": w(hd, hidden),
        f"{prefix}.wo.weight": w(hidden, q_dim),
    }
    for name in ("wq", "wk", "wv", "wo"):
        out[f"{prefix}.{name}.qscale_weight"] = qscale_for(out[f"{prefix}.{name}.weight"])
    idx = f"{prefix}.indexer"
    out[f"{idx}.q_input_norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
    out[f"{idx}.q_input_norm.bias"] = torch.zeros(hidden, dtype=torch.bfloat16)
    out[f"{idx}.wq_b.weight"] = w(TINY["index_heads"] * TINY["index_dim"], hidden)
    out[f"{idx}.wq_b.qscale_weight"] = qscale_for(out[f"{idx}.wq_b.weight"])
    out[f"{idx}.wk.weight"] = w(TINY["index_dim"], hidden)
    out[f"{idx}.weights_proj.weight"] = w(TINY["index_heads"], hidden)
    out[f"{idx}.k_norm.weight"] = torch.ones(TINY["index_dim"], dtype=torch.bfloat16)
    out[f"{idx}.k_norm.bias"] = torch.zeros(TINY["index_dim"], dtype=torch.bfloat16)
    return out


def _gdp_weights(rng, prefix: str, hidden: int, heads: int, qk: int, v: int, nhh: int, ck: int):
    def w(rows, cols, scale=0.08):
        return (torch.randn(rows, cols, generator=rng) * scale).to(torch.bfloat16)
    q_dim = heads * qk
    return {
        f"{prefix}.wq.weight": w(q_dim, hidden),
        f"{prefix}.wk.weight": w(heads * nhh * qk, hidden),
        f"{prefix}.wv.weight": w(heads * nhh * v, hidden),
        f"{prefix}.wo_gate.weight": w(heads * v, hidden),
        f"{prefix}.w_beta.weight": w(heads * nhh, hidden),
        f"{prefix}.w_decay.weight": w(heads, hidden),
        f"{prefix}.q_conv1d.weight": w(q_dim, ck),
        f"{prefix}.k_conv1d.weight": w(heads * nhh * qk, ck),
        f"{prefix}.v_conv1d.weight": w(heads * nhh * v, ck),
        f"{prefix}.A_log": -torch.rand(heads, generator=rng, dtype=torch.float32),
        f"{prefix}.dt_bias": (torch.randn(heads, generator=rng) * 0.2).float(),
        f"{prefix}.o_norm.weight": (torch.ones(heads * v) + 0.05 * torch.randn(heads * v, generator=rng)).to(torch.bfloat16),
        f"{prefix}.o_proj.weight": w(hidden, heads * v),
    }


def _mlp_weights(rng, prefix: str, hidden: int, inter: int, latent: int, n_exp: int):
    def w(rows, cols, scale=0.08):
        return (torch.randn(rows, cols, generator=rng) * scale).to(torch.bfloat16)
    out = {
        f"{prefix}.gate.weight": w(n_exp, hidden, 0.1),
        f"{prefix}.router_biases": torch.zeros(n_exp, dtype=torch.float32),
        f"{prefix}.routed_expert_down_proj.weight": w(latent, hidden),
        f"{prefix}.routed_expert_norm.weight": torch.ones(latent, dtype=torch.bfloat16),
        f"{prefix}.routed_expert_up_proj.weight": w(hidden, latent),
        f"{prefix}.shared_experts.w1.weight": w(inter, hidden),
        f"{prefix}.shared_experts.w2.weight": w(hidden, inter),
    }
    out[f"{prefix}.router_biases"][0] = 0.5  # exercise the score-space bias in every tiny MoE
    out[f"{prefix}.shared_experts.w1.qscale_weight"] = qscale_for(out[f"{prefix}.shared_experts.w1.weight"])
    out[f"{prefix}.shared_experts.w2.qscale_weight"] = qscale_for(out[f"{prefix}.shared_experts.w2.weight"])
    out[f"{prefix}.shortcut_norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
    out[f"{prefix}.shortcut_wide_residual.read_logit"] = (torch.randn(3, generator=rng) * 0.2).to(torch.bfloat16)
    return out


def make_tiny_case(seed: int = DEFAULT_SEED, ids=DEFAULT_IDS):
    args = tiny_args()
    rng = torch.Generator().manual_seed(seed)
    h = TINY["hidden"]
    state: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": (torch.randn(TINY["vocab"], h, generator=rng) * 0.2).to(torch.bfloat16),
        "model.norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "model.wide_residual_readout.read_logit": (torch.randn(3, generator=rng) * 0.2).to(torch.bfloat16),
        "lm_head.weight": (torch.randn(TINY["vocab"], h, generator=rng) * 0.2).to(torch.bfloat16),
    }
    banks: dict[int, dict[int, tuple]] = {}
    for b, spec in enumerate(args.layer_specs):
        p = f"model.layers.{b}"
        state[f"{p}.input_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        for kind in ("read", "write"):
            state[f"{p}.attention_wide_residual.{kind}_logit"] = (torch.randn(3, generator=rng) * 0.2).to(torch.bfloat16)
        state[f"{p}.attention_wide_residual.retention_logit"] = (torch.randn(3, generator=rng) * 0.2).to(torch.bfloat16)
        if spec.is_gdp:
            state.update(_gdp_weights(
                rng, f"{p}.self_attn", h, TINY["gdp_heads"], TINY["gdp_qk"],
                TINY["gdp_v"], TINY["nhh"], TINY["conv_k"],
            ))
        else:
            state.update(_sdsa_weights(rng, f"{p}.self_attn", h, TINY["sdsa_heads"], TINY["sdsa_head_dim"]))
        if not spec.has_ffn:
            continue
        state[f"{p}.post_attention_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        for kind in ("read", "write"):
            state[f"{p}.ffn_wide_residual.{kind}_logit"] = (torch.randn(3, generator=rng) * 0.2).to(torch.bfloat16)
        state[f"{p}.ffn_wide_residual.retention_logit"] = (torch.randn(3, generator=rng) * 0.2).to(torch.bfloat16)
        if spec.is_moe:
            state.update(_mlp_weights(rng, f"{p}.mlp", h, TINY["inter"], TINY["latent"], TINY["n_experts"]))
            banks[b] = {e: _expert(rng, TINY["latent"], TINY["inter"]) for e in range(TINY["n_experts"])}
        else:
            w1 = (torch.randn(TINY["inter"], h, generator=rng) * 0.08).to(torch.bfloat16)
            w2 = (torch.randn(h, TINY["inter"], generator=rng) * 0.08).to(torch.bfloat16)
            state[f"{p}.mlp.w1.weight"] = w1
            state[f"{p}.mlp.w1.qscale_weight"] = qscale_for(w1)
            state[f"{p}.mlp.w2.weight"] = w2
            state[f"{p}.mlp.w2.qscale_weight"] = qscale_for(w2)

    # MTP skeleton state + its own expert bank.
    mp = "mtp.layers.0"
    mtp_state: dict[str, torch.Tensor] = {
        "mtp.norm_e.weight": torch.ones(h, dtype=torch.bfloat16),
        "mtp.norm_h.weight": torch.ones(h, dtype=torch.bfloat16),
        "mtp.norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "mtp.eagle_linear.weight": (torch.randn(h, 2 * h, generator=rng) * 0.08).to(torch.bfloat16),
        f"{mp}.attention_norm.weight": torch.ones(h, dtype=torch.bfloat16),
        f"{mp}.ffn_norm.weight": torch.ones(h, dtype=torch.bfloat16),
        f"{mp}.shortcut_norm.weight": torch.ones(h, dtype=torch.bfloat16),
    }
    mtp_state["mtp.eagle_linear.qscale_weight"] = qscale_for(mtp_state["mtp.eagle_linear.weight"])
    mtp_state.update(_sdsa_weights(rng, f"{mp}.self_attn", h, TINY["sdsa_heads"], TINY["sdsa_head_dim"]))
    mtp_state.update(_mlp_weights(rng, f"{mp}.mlp", h, TINY["inter"], TINY["latent"], TINY["n_experts"]))
    mtp_experts = {e: _expert(rng, TINY["latent"], TINY["inter"]) for e in range(TINY["n_experts"])}

    return {
        "args": args,
        "state": state,
        "expert_banks": banks,
        "input_ids": torch.tensor(list(ids), dtype=torch.long),
        "mtp_state": mtp_state,
        "mtp_experts": mtp_experts,
    }


__all__ = ["TINY", "PARAMS", "PATTERN", "DEFAULT_SEED", "DEFAULT_IDS", "tiny_args", "make_tiny_case", "qscale_for"]
