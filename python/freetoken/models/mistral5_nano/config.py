"""Engine-facing config for Mistral 5 Nano (``mistral_large5``).

The checkpoint is Mistral's consolidated format (``params.json``, no ``config.json``).
``parse_config`` builds the 40-block layout from ``hybrid_layer_pattern``: GDP linear
attention on 32 blocks, SDSA full/sparse attention on 8 (NoPE MQA, 1 KV head of 256),
interleaved MoE on 28 blocks and dense FFN on 4. Everything model-specific beyond
``ModelConfig`` rides in ``mistral5_args`` (``Mistral5Args``).

P0 scope: config/parse only. Attention/MoE engine plumbing (explicit ``moe_layer_ids``,
the GDP state geometry, the SDSA backend/pool and the MXFP4 expert kernel) lands in P2
(REPO-MAP.md). The attention groups here describe the geometry the engine will use.
"""

from __future__ import annotations

from typing import Any

from freetoken.models.config import (
    LinearGatedDeltaGroupConfig,
    ModelConfig,
    RotaryConfig,
    SDSAAttentionGroupConfig,
)

from .args import Mistral5Args, load_args, parse_vision_config


def parse_config(hf_config: Any) -> ModelConfig:
    args = load_args(hf_config)
    architectures = getattr(hf_config, "architectures", None) or ["MistralLarge5ForCausalLM"]

    # SDSA is NoPE: positional information enters only through the GDP recurrence.
    no_pe = RotaryConfig(
        head_dim=args.head_dim,
        rotary_dim=0,
        max_position=args.max_position,
        base=args.rope_theta,
        scaling=None,
    )
    linear_group = LinearGatedDeltaGroupConfig(
        name="linear",
        layer_ids=args.gdp_layer_ids,
        num_key_heads=args.gdp_n_qk_heads,
        num_value_heads=args.gdp_n_v_heads,
        key_head_dim=args.gdp_qk_head_dim,
        value_head_dim=args.gdp_v_head_dim,
        conv_kernel_dim=args.gdp_conv_kernel,
        output_gate="silu",  # mamba2 gate -> silu-grouped RMSNorm (norm_before_gate=False)
        variant="gdp",
        num_householder=args.gdp_num_householder,
    )
    full_group = SDSAAttentionGroupConfig(
        name="full",
        layer_ids=args.sdsa_layer_ids,
        num_kv_heads=args.num_key_value_heads,
        head_dim=args.head_dim,
        rotary_config=no_pe,
        index_n_heads=args.index_n_heads,
        index_head_dim=args.index_head_dim,
        index_topk=args.index_topk,
        index_rope_head_dim=args.index_rope_head_dim,
        indexer_norm_eps=args.indexer_norm_eps,
        fp8_indexer=args.dsa_fp8_indexer,
        fp8_kv_cache=args.dsa_fp8_kv_cache,
        fp8_kv_cache_scale_floor=args.dsa_fp8_kv_cache_scale_floor,
        fp8_indexer_k_amax_floor=args.dsa_fp8_indexer_k_amax_floor,
        fp8_indexer_q_amax_floor=args.dsa_fp8_indexer_q_amax_floor,
    )
    groups = tuple(sorted((linear_group, full_group), key=lambda g: g.layer_ids[0]))

    return ModelConfig(
        num_layers=args.num_layers,
        num_qo_heads=args.num_attention_heads,
        num_kv_heads=args.num_key_value_heads,
        head_dim=args.head_dim,
        hidden_size=args.hidden_size,
        vocab_size=args.vocab_size,
        intermediate_size=args.intermediate_size,
        rms_norm_eps=args.rms_norm_eps,
        rotary_config=no_pe,
        hidden_act=args.hidden_act,
        tie_word_embeddings=args.tie_word_embeddings,
        num_experts=args.num_experts,
        num_experts_per_tok=args.num_experts_per_tok,
        moe_intermediate_size=args.moe_intermediate_size,
        norm_topk_prob=args.norm_topk_prob,
        model_type=getattr(hf_config, "model_type", "mistral_large5"),
        architectures=list(architectures),
        moe_enabled=True,
        # MXFP4 experts + the fp8 qscale metadata are read by the family loader (P2);
        # explicit bank ids describe the 28 interleaved trunk MoE blocks + MTP slot 28.
        expert_quant="none",
        first_k_dense_replace=0,
        moe_layer_ids=args.moe_layer_ids,
        moe_layer_order=args.moe_layer_ids,  # not the MTP slot: its head has its own experts, no forward reads that bank
        mtp_layers=args.mtp_n_layers,
        n_shared_experts=args.n_shared_experts,
        routed_scaling_factor=args.routed_scaling_factor,
        n_group=1,
        topk_group=1,
        attn_sm_scale=args.head_dim**-0.5,
        has_router_bias=args.use_load_balancing_bias,
        attention_groups=groups,
        # the engine drops the section when it builds no tower (engine/config.py)
        vision_config=None if args.vision_encoder is None else parse_vision_config(args.vision_encoder),
        image_token_id=None if args.vision_encoder is None else args.vision_encoder["image_token_id"],
        mistral5_args=args,
    )


__all__ = ["Mistral5Args", "parse_config", "load_args"]
