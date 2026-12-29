"""Mistral 5 Nano (mistral_large5) P0: pattern map, params.json shim, config and registry."""

from __future__ import annotations

import json

import pytest

from freetoken.models.config import (
    LinearGatedDeltaGroupConfig,
    SDSAAttentionGroupConfig,
)
from freetoken.models.mistral5_nano import (
    MistralLarge5ForCausalLM,
    blocks_of_sublayers,
    layer_specs,
    load_args,
    parse_config,
    parse_hybrid_layer_pattern,
    tensor_prefixes,
)
from freetoken.models.register import get_model_spec
from freetoken.utils.hf import RawConfigShim, cached_load_hf_config

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"

# Trimmed copy of mistralai/NemoChonk-Nano-95B-A7B-Preview params.json.
PARAMS = {
    "dim": 3072,
    "n_layers": 72,
    "head_dim": 256,
    "hidden_dim": 12288,
    "n_heads": 16,
    "n_kv_heads": 1,
    "rope_theta": 10000.0,
    "norm_eps": 1e-05,
    "vocab_size": 262144,
    "tied_embeddings": False,
    "max_position_embeddings": 1048576,
    "nope": "nope",
    "ssmax_scaling": False,
    "dsa": {
        "topk": 2048,
        "n_heads": 4,
        "head_dim": 128,
        "rope_head_dim": 0,
        "match_nope": True,
        "ssmax_scaling": False,
        "norm_eps": 1e-06,
        "sharing": ",".join(
            "full" if i in (5, 12, 21, 30, 39, 48, 57, 64) else "off" for i in range(72)
        ),
        "fp8_indexer": True,
        "fp8_kv_cache": True,
    },
    "moe": {
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "routed_scale": 3.16,
        "expert_hidden_dim": 4096,
        "num_shared_experts": 1,
        "expert_latent_dim": 768,
        "expert_latent_rms_norm": True,
        "shortcut_moe_pos1": True,
        "experts_fake_quant": "mxfp4",
        "renorm_strategy": "NORMALIZED_SIGMOID",
        "use_load_balancing_bias": True,
        "router_bias_space": "score",
    },
    "vision_encoder": {
        "image_token_id": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
        "intermediate_size": 6144,
        "num_hidden_layers": 30,
        "num_attention_heads": 16,
        "mm_projector_id": "patch_merge",
        "spatial_merge_size": 2,
        "hidden_size": 2048,
        "num_channels": 3,
        "image_size": 1540,
        "max_image_size": 1540,
        "patch_size": 14,
        "rope_theta": 10000.0,
        "add_pre_mm_projector_layer_norm": True,
        "adapter_bias": False,
        "projector_gelu_tanh_approximate": True,
    },
    "mtp": {
        "n_layers": 1,
        "depth": 3,
        "is_moe": True,
        "shortcut_moe": True,
        "norm_strategy": "megatron",
        "target_activation_layers": "-1",
        "dsa": {"topk": 2048, "fp8_kv_cache": False},
    },
    "hybrid_layer_pattern": PATTERN,
    "layer_naming_convention": "megatron",
    "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 16.0,
    "unemb_logits_in_fp32": True,
    "gdp": {
        "n_qk_heads": 24,
        "n_v_heads": 24,
        "qk_head_dim": 128,
        "v_head_dim": 64,
        "conv_kernel_size": 4,
        "output_gate": "mamba2",
        "decay": {"activation": "softplus", "lower_bound": None},
        "num_householder": 3,
    },
    "residual": {
        "residual_discount": None,
        "wide_residual": {
            "num_residuals": 3,
            "wide_embedding": False,
            "write_init_scale": 0.01,
            "retention": {"init": 0.999, "max_forget": 0.1},
        },
    },
    "quantization": {
        "qscheme_act": "BLOCK",
        "qformat_weight": "fp8_e4m3",
        "qdynamic_act": True,
        "qscheme_weight": "BLOCK",
        "use_ue8m0_for_qscales": True,
        "block_size_out": 1,
        "block_size_in": 32,
        "qformat_act": "fp8_e4m3",
    },
}


def _write_params(tmp_path, data=None):
    (tmp_path / "params.json").write_text(json.dumps(data or PARAMS))
    return str(tmp_path)


def test_layer_pattern_expands_to_40_blocks_with_the_reference_layout():
    mixers, ffns = parse_hybrid_layer_pattern(PATTERN)
    assert len(mixers) == 40 and len(ffns) == 40
    assert mixers.count("linear_attention") == 32
    assert mixers.count("full_attention") == 8
    assert ffns.count("moe") == 28 and ffns.count("dense") == 4 and ffns.count("none") == 8
    specs = layer_specs(PATTERN)
    assert [s.block for s in specs if s.is_sdsa] == [3, 7, 12, 17, 22, 27, 32, 36]
    assert [s.mixer_sublayer for s in specs if s.is_sdsa] == [5, 12, 21, 30, 39, 48, 57, 64]
    assert [s.block for s in specs if s.ffn == "dense"] == [0, 1, 38, 39]
    assert [s.ffn_sublayer for s in specs if s.ffn == "dense"] == [1, 3, 69, 71]
    assert [s.block for s in specs if s.ffn == "none"] == [2, 6, 11, 16, 21, 26, 31, 35]
    # MoE shares the mixer prefix; dense has the following sublayer prefix.
    assert specs[3].ffn == "moe" and specs[3].ffn_sublayer == 5
    assert specs[1].ffn == "dense" and specs[1].ffn_sublayer == 3
    prefixes = tensor_prefixes(PATTERN)
    assert len(prefixes) == 44
    assert sorted(prefixes) == sorted([s.mixer_sublayer for s in specs] + [1, 3, 69, 71])
    blocks = blocks_of_sublayers(PATTERN)
    assert len(blocks) == 72
    assert blocks[5] == 3 and blocks[6] == 3 and blocks[12] == 7


def test_parse_hybrid_layer_pattern_rejects_malformed_patterns():
    # M-M is valid (GDP, dense, GDP); these are the malformed shapes.
    with pytest.raises(ValueError):
        parse_hybrid_layer_pattern("-ME")  # FFN before any mixer
    with pytest.raises(ValueError):
        parse_hybrid_layer_pattern("MEE")  # two FFNs on one mixer
    with pytest.raises(ValueError):
        parse_hybrid_layer_pattern("M-MX")  # unknown symbol


def test_params_json_shim_and_args(tmp_path):
    path = _write_params(tmp_path)
    cfg = cached_load_hf_config(path)
    assert isinstance(cfg, RawConfigShim)
    assert cfg.architectures == ["MistralLarge5ForCausalLM"]
    assert cfg.model_type == "mistral_large5"
    args = load_args(cfg)
    assert args.num_layers == 40 and args.n_sublayers == 72
    assert args.gdp_layer_ids and len(args.gdp_layer_ids) == 32
    assert args.sdsa_layer_ids == (3, 7, 12, 17, 22, 27, 32, 36)
    assert len(args.moe_layer_ids) == 28 and args.moe_bank_index(3) == 0
    assert args.moe_bank_index(0) is None
    assert args.dense_layer_ids == (0, 1, 38, 39)
    assert args.index_sharing == tuple(
        "full" if i in args.sdsa_layer_ids else "off" for i in range(40)
    )
    assert args.gdp_num_householder == 3 and args.gdp_conv_kernel == 4
    assert args.moe_latent_size == 768 and args.num_experts == 512
    assert args.routed_scaling_factor == 3.16 and args.norm_topk_prob
    assert args.num_residual_streams == 3 and args.wide_residual_max_forget == 0.1
    assert args.mtp_depth == 3 and args.mtp_n_layers == 1 and not args.mtp_fp8_kv_cache
    assert args.head_dtype == "float32" and args.unemb_logits_in_fp32
    assert args.weight_block_size_in == 32 and args.qformat_weight == "fp8_e4m3"
    assert args.vision_encoder is not None and args.vision_encoder["image_token_id"] == 10
    assert args.weight_prefix_block(5) == 3
    assert args.weight_prefix_block(1) == 0
    assert args.weight_prefix_block(69) == 38
    assert args.weight_prefix_block(6) is None


def test_parse_config_builds_the_model_config(tmp_path):
    path = _write_params(tmp_path)
    cfg = cached_load_hf_config(path)
    mc = parse_config(cfg)
    assert mc.num_layers == 40 and mc.hidden_size == 3072 and mc.vocab_size == 262144
    assert mc.num_experts == 512 and mc.num_experts_per_tok == 10
    assert mc.moe_intermediate_size == 4096 and mc.mistral5_args.moe_latent_size == 768
    assert mc.hidden_act == "clamped_relu2" and not mc.tie_word_embeddings
    assert mc.model_type == "mistral_large5"
    assert mc.architectures == ["MistralLarge5ForCausalLM"]
    assert mc.mistral5_args is not None and mc.mistral5_args.num_moe_layers == 28
    assert len(mc.attention_groups) == 2
    linear, full = mc.attention_groups
    assert isinstance(linear, LinearGatedDeltaGroupConfig)
    assert linear.variant == "gdp" and linear.layer_ids == mc.mistral5_args.gdp_layer_ids
    assert linear.num_key_heads == 24 and linear.value_head_dim == 64
    assert linear.num_householder == 3 and linear.conv_kernel_dim == 4
    assert linear.state_dims == (64, 128)  # GDP reference state [V, K]
    assert linear.local_conv_dim(24, 24) == 16896
    assert linear.local_conv_dim(12, 12) == 8448  # TP=2 even split
    assert isinstance(full, SDSAAttentionGroupConfig)
    assert full.layer_ids == mc.mistral5_args.sdsa_layer_ids
    assert full.num_kv_heads == 1 and full.head_dim == 256
    assert full.rotary_config.rotary_dim == 0
    assert full.index_n_heads == 4 and full.index_head_dim == 128 and full.index_topk == 2048
    assert full.fp8_indexer and full.fp8_kv_cache and full.indexer_norm_eps == 1e-6
    assert mc.is_multimodal and mc.vision_config.num_hidden_layers == 30 and mc.image_token_id == 10
    # the engine clears the section of a server that takes text only
    text = parse_config(RawConfigShim({**PARAMS, "vision_encoder": None, "architectures": ["MistralLarge5ForCausalLM"]}))
    assert not text.is_multimodal and text.image_token_id is None
    # explicit MoE layer ids: 28 interleaved trunk blocks + the MTP slot (29 banks)
    assert mc.moe_layer_ids == mc.mistral5_args.moe_layer_ids
    assert mc.num_moe_layers == 29 and mc.mtp_layers == 1
    assert mc.is_moe_layer(3) and not mc.is_moe_layer(0) and not mc.is_moe_layer(2)
    assert mc.moe_bank_index(3) == 0 and mc.moe_bank_index(37) == 27
    assert mc.moe_bank_index(40) == 28 and mc.moe_bank_index(0) is None
    from freetoken.attention.base import AttnType

    assert mc.attn_type_for_layer(0) is AttnType.LINEAR
    assert mc.attn_type_for_layer(3) is AttnType.SDSA
    (sdsa_spec,) = mc.kv_cache_group_specs()
    assert sdsa_spec.name == "full" and sdsa_spec.attn_type is AttnType.SDSA
    assert sdsa_spec.num_layers == 8 and sdsa_spec.num_kv_heads == 1 and sdsa_spec.head_dim == 256
    assert sdsa_spec.index_head_dim == 128 and sdsa_spec.num_index_layers == 8 and not sdsa_spec.mla


def test_gdp_linear_state_pool_geometry():
    import torch
    from freetoken.kvcache.linear_state_pool import LinearStatePool, linear_state_bytes_per_req
    from freetoken.utils.hf import RawConfigShim

    mc = parse_config(RawConfigShim({**PARAMS, "architectures": ["MistralLarge5ForCausalLM"]}))
    group = mc.attention_groups[0]
    assert isinstance(group, LinearGatedDeltaGroupConfig)

    for tp, conv_dim, v_heads in ((1, 16896, 24), (2, 8448, 12)):
        pool = LinearStatePool(group=group, num_slots=3, dtype=torch.bfloat16, device=torch.device("cpu"), tp_size=tp)
        assert pool.conv_states.shape == (32, 3, conv_dim, 3)
        assert pool.recurrent_states.shape == (32, 3, v_heads, 64, 128)
        assert pool.recurrent_states.dtype == torch.float32
        assert pool.bytes_per_slot() == linear_state_bytes_per_req(group, tp, torch.bfloat16)
        # rebuild keeps the geometry
        pool.rebuild(2)
        assert pool.recurrent_states.shape == (32, 2, v_heads, 64, 128)


def test_registry_entry_resolves():
    spec = get_model_spec("MistralLarge5ForCausalLM")
    assert spec.module == "freetoken.models.mistral5_nano"
    assert spec.model_cls == "MistralLarge5ForCausalLM"
    assert callable(MistralLarge5ForCausalLM)


def _write_tiny_checkpoint(tmp_path):
    """A tiny consolidated-format checkpoint: one shard + index + params.json."""
    import torch
    from safetensors.torch import save_file

    tensors = {
        "tok_embeddings.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
        "norm.weight": torch.ones(4, dtype=torch.bfloat16),
        "output.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
        "wide_residual_readout.read_logit": torch.zeros(3, dtype=torch.bfloat16),
        # block 0: GDP + dense FFN (prefixes 0 and 1)
        "layers.0.attention_norm.weight": torch.ones(4, dtype=torch.bfloat16),
        "layers.0.attention.wq.weight": torch.arange(16, dtype=torch.bfloat16).reshape(4, 4),
        "layers.0.attention.decay.A_log": torch.zeros(2, dtype=torch.bfloat16),
        "layers.0.attention_connection.reader.read_logit": torch.zeros(3, dtype=torch.bfloat16),
        "layers.0.attention_connection.writer.write_logit": torch.zeros(3, dtype=torch.bfloat16),
        "layers.0.attention_connection.writer.discount.retention_logit": torch.zeros(3, dtype=torch.bfloat16),
        "layers.1.ffn_norm.weight": torch.ones(4, dtype=torch.bfloat16),
        "layers.1.ffn.ffn.w1.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
        "layers.1.ffn.ffn.w1.qscale_weight": torch.ones(8, 1, dtype=torch.float32),
        "layers.1.ffn.ffn.w2.weight": torch.zeros(4, 8, dtype=torch.bfloat16),
        "layers.1.ffn.ffn.w2.qscale_weight": torch.ones(4, 2, dtype=torch.float32),
        "layers.1.ffn_connection.reader.read_logit": torch.zeros(3, dtype=torch.bfloat16),
        "layers.1.ffn_connection.writer.write_logit": torch.zeros(3, dtype=torch.bfloat16),
        "layers.1.ffn_connection.writer.discount.retention_logit": torch.zeros(3, dtype=torch.bfloat16),
        # block 3: SDSA + MoE (prefix 5)
        "layers.5.attention_norm.weight": torch.ones(4, dtype=torch.bfloat16),
        "layers.5.attention.wq.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
        "layers.5.attention.wq.qscale_weight": torch.ones(4, 1, dtype=torch.float32),
        "layers.5.attention.wo.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
        "layers.5.attention.wo.qscale_weight": torch.ones(4, 1, dtype=torch.float32),
        "layers.5.attention.indexer.wq_b.weight": torch.zeros(2, 4, dtype=torch.bfloat16),
        "layers.5.attention.indexer.wq_b.qscale_weight": torch.ones(2, 1, dtype=torch.float32),
        "layers.5.attention.indexer.wk.weight": torch.zeros(1, 4, dtype=torch.bfloat16),
        "layers.5.ffn_norm.weight": torch.ones(4, dtype=torch.bfloat16),
        "layers.5.shortcut_moe_pre_norm.weight": torch.ones(4, dtype=torch.bfloat16),
        "layers.5.shortcut_moe_reader.read_logit": torch.zeros(3, dtype=torch.bfloat16),
        "layers.5.gate.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
        "layers.5.router_biases": torch.zeros(4, dtype=torch.float32),
        "layers.5.routed_expert_down_proj.weight": torch.zeros(2, 4, dtype=torch.bfloat16),
        "layers.5.routed_expert_norm.weight": torch.ones(2, dtype=torch.bfloat16),
        "layers.5.routed_expert_up_proj.weight": torch.zeros(4, 2, dtype=torch.bfloat16),
        "layers.5.shared_experts.w1.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
        "layers.5.shared_experts.w1.qscale_weight": torch.ones(8, 1, dtype=torch.float32),
        "layers.5.shared_experts.w2.weight": torch.zeros(4, 8, dtype=torch.bfloat16),
        "layers.5.shared_experts.w2.qscale_weight": torch.ones(4, 2, dtype=torch.float32),
        "layers.5.attention_connection.reader.read_logit": torch.zeros(3, dtype=torch.bfloat16),
        "layers.5.ffn_connection.reader.read_logit": torch.zeros(3, dtype=torch.bfloat16),
        # block 4: GDP + MoE (prefix 7) with one expert
        "layers.7.experts.0.w1.weight": torch.zeros(4, 2, dtype=torch.uint8),
        "layers.7.experts.0.w1.weight_scale": torch.ones(4, 1, dtype=torch.uint8),
        "layers.7.experts.0.w2.weight": torch.zeros(2, 4, dtype=torch.uint8),
        "layers.7.experts.0.w2.weight_scale": torch.ones(2, 1, dtype=torch.uint8),
        # block 3 MoE expert 0 and the MTP expert 0 (bank layer 28)
        "layers.5.experts.0.w1.weight": torch.zeros(4, 2, dtype=torch.uint8),
        "layers.5.experts.0.w1.weight_scale": torch.ones(4, 1, dtype=torch.uint8),
        "layers.5.experts.0.w2.weight": torch.zeros(2, 4, dtype=torch.uint8),
        "layers.5.experts.0.w2.weight_scale": torch.ones(2, 1, dtype=torch.uint8),
        "mtp_layers.0.experts.0.w1.weight": torch.zeros(4, 2, dtype=torch.uint8),
        "mtp_layers.0.experts.0.w1.weight_scale": torch.ones(4, 1, dtype=torch.uint8),
        "mtp_layers.0.experts.0.w2.weight": torch.zeros(2, 4, dtype=torch.uint8),
        "mtp_layers.0.experts.0.w2.weight_scale": torch.ones(2, 1, dtype=torch.uint8),
        # skipped by the dense target reader
        "mtp_norm.weight": torch.ones(4, dtype=torch.bfloat16),
        "mtp_linear.weight": torch.zeros(4, 8, dtype=torch.bfloat16),
        "vision_encoder.ln_pre.weight": torch.ones(4, dtype=torch.bfloat16),
    }
    shard = "consolidated-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard))
    index = {"metadata": {}, "weight_map": {name: shard for name in tensors}}
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "params.json").write_text(json.dumps(PARAMS))
    return str(tmp_path)


def test_consolidated_reader_maps_dense_and_streams_expert_pieces(tmp_path):
    import torch
    from freetoken.layers.quantization import QuantKind
    from freetoken.models.loader import safetensors_weight_map
    from freetoken.models.mistral5_nano import iter_expert_pieces, iter_weights

    path = _write_tiny_checkpoint(tmp_path)
    wm = safetensors_weight_map(path)
    assert "layers.0.attention.wq.weight" in wm  # consolidated index recognized
    cfg = cached_load_hf_config(path)
    mc = parse_config(cfg)

    loaded = dict(iter_weights(path, torch.device("cpu"), include_moe_experts=False))
    assert "model.embed_tokens.weight" in loaded
    assert "lm_head.weight" in loaded
    assert "model.wide_residual_readout.read_logit" in loaded
    assert "model.layers.0.self_attn.wq.weight" in loaded
    assert torch.equal(loaded["model.layers.0.self_attn.wq.weight"], torch.arange(16, dtype=torch.bfloat16).reshape(4, 4))
    assert "model.layers.0.self_attn.A_log" in loaded
    assert "model.layers.0.attention_wide_residual.read_logit" in loaded
    assert "model.layers.0.attention_wide_residual.retention_logit" in loaded
    assert "model.layers.0.mlp.w1.weight" in loaded
    assert "model.layers.0.mlp.w1.qscale_weight" in loaded  # dense FFN prefix 1 -> block 0
    assert "model.layers.0.ffn_wide_residual.write_logit" in loaded
    assert "model.layers.3.self_attn.o_proj.weight" in loaded
    assert "model.layers.3.self_attn.indexer.wq_b.qscale_weight" in loaded
    assert "model.layers.3.mlp.gate.weight" in loaded
    assert "model.layers.3.mlp.router_biases" in loaded
    assert "model.layers.3.mlp.routed_expert_norm.weight" in loaded
    assert "model.layers.3.mlp.shared_experts.w1.qscale_weight" in loaded
    assert "model.layers.3.mlp.shortcut_norm.weight" in loaded
    assert "model.layers.3.mlp.shortcut_wide_residual.read_logit" in loaded
    assert not any(".experts." in k for k in loaded)
    assert not any("mtp" in k or "vision" in k for k in loaded)

    with pytest.raises(ValueError):
        list(iter_weights(path, torch.device("cpu"), include_moe_experts=True))
    with_vision = dict(iter_weights(path, torch.device("cpu"), include_vision=True))
    assert with_vision.keys() - loaded.keys() == {"visual.ln_pre.weight"}

    pieces = list(iter_expert_pieces(path, mc, QuantKind.MXFP4))
    by_layer = {bank: (e0, e1, sorted(piece)) for bank, e0, e1, piece in pieces}
    assert by_layer == {
        0: (0, 1, ["w1", "w1_scale", "w2", "w2_scale"]),
        1: (0, 1, ["w1", "w1_scale", "w2", "w2_scale"]),
        28: (0, 1, ["w1", "w1_scale", "w2", "w2_scale"]),
    }
    only = list(iter_expert_pieces(path, mc, QuantKind.MXFP4, layers=[0, 28]))
    assert {p[0] for p in only} == {0, 28}
    assert iter_expert_pieces(path, mc, QuantKind.NONE) is None
    for bank, e0, e1, piece in pieces:
        assert piece["w1"].shape[0] == 1 and piece["w1"].dtype == torch.uint8
        assert piece["w2_scale"].dtype == torch.uint8


def test_moe_bank_slot_mapping_covers_28_interleaved_blocks_and_mtp():
    from dataclasses import replace
    from freetoken.moe.expert_pieces import bank_layer_of, num_moe_layers
    from freetoken.utils.hf import RawConfigShim

    mc = parse_config(RawConfigShim({**PARAMS, "architectures": ["MistralLarge5ForCausalLM"]}))
    assert num_moe_layers(mc) == 29 and len(mc.moe_layer_ids) == 28
    assert [mc.moe_bank_index(b) for b in mc.moe_layer_ids] == list(range(28))
    assert [bank_layer_of(mc, b) for b in mc.moe_layer_ids] == list(range(28))
    assert [b for b in range(40) if mc.moe_bank_index(b) is not None] == list(mc.moe_layer_ids)
    for b in range(40):
        if b not in mc.moe_layer_ids:
            assert mc.moe_bank_index(b) is None and bank_layer_of(mc, b) is None
    assert mc.moe_bank_index(40) == 28 and bank_layer_of(mc, 40) == 28
    assert mc.moe_bank_index(41) is None and bank_layer_of(mc, 41) is None
    assert mc.moe_bank_order() == tuple(range(28))  # a prompt never stages the MTP bank: nothing would wait for its copy

    tiny = replace(mc, num_layers=5, moe_layer_ids=(1, 3), mtp_layers=1, moe_layer_order=(3, 1))
    assert tiny.num_moe_layers == 3 and num_moe_layers(tiny) == 3
    assert [tiny.moe_bank_index(i) for i in range(6)] == [None, 0, None, 1, None, 2]
    assert [bank_layer_of(tiny, i) for i in range(6)] == [None, 0, None, 1, None, 2]
    assert tiny.moe_bank_order() == (1, 0)
    with pytest.raises(ValueError):
        replace(tiny, moe_layer_ids=(3, 1))
    with pytest.raises(ValueError):
        replace(tiny, moe_layer_ids=(1, 1))
    with pytest.raises(ValueError):
        replace(tiny, moe_layer_ids=(1, 5))
    bad_order = replace(tiny, moe_layer_order=(0, 1))
    with pytest.raises(ValueError):
        bad_order.moe_bank_order()


def test_expert_pieces_fallback_and_order_moe_layers():
    from types import SimpleNamespace
    from freetoken.moe.expert_pieces import bank_layer_of, num_moe_layers
    from freetoken.moe.offload_cache import order_moe_layers

    raw = SimpleNamespace(num_layers=5, moe_layer_ids=(1, 3), mtp_layers=1)
    assert num_moe_layers(raw) == 3
    assert [bank_layer_of(raw, i) for i in range(6)] == [None, 0, None, 1, None, 2]

    layers = [SimpleNamespace(layer_id=2), SimpleNamespace(layer_id=0), SimpleNamespace(layer_id=1)]
    assert [layer.layer_id for layer in order_moe_layers(layers, 3)] == [0, 1, 2]
    with pytest.raises(ValueError):
        order_moe_layers([SimpleNamespace(layer_id=0), SimpleNamespace(layer_id=0), SimpleNamespace(layer_id=2)], 3)
    with pytest.raises(ValueError):
        order_moe_layers([SimpleNamespace(layer_id=0), SimpleNamespace(layer_id=2)], 2)
    with pytest.raises(ValueError):
        order_moe_layers([SimpleNamespace(layer_id=None)], 1)


def test_gdp_op_declares_sharding_ready_local_shapes():
    from freetoken.distributed import info
    from freetoken.models.mistral5_nano.gdp import Mistral5GDP
    from freetoken.utils.hf import RawConfigShim

    mc = parse_config(RawConfigShim({**PARAMS, "architectures": ["MistralLarge5ForCausalLM"]}))
    saved = info._TP_INFO
    try:
        info._TP_INFO = info.DistributedInfo(rank=0, size=1)
        op = Mistral5GDP(mc, layer_id=0)
        assert op.wq.weight.shape == (3072, 3072)
        assert op.wk.weight.shape == (9216, 3072)
        assert op.wv.weight.shape == (4608, 3072)
        assert op.wo_gate.weight.shape == (1536, 3072)
        assert op.w_beta.weight.shape == (72, 3072)
        assert op.w_decay.weight.shape == (24, 3072)
        assert op.q_conv1d.weight.shape == (3072, 4)
        assert op.k_conv1d.weight.shape == (9216, 4)
        assert op.v_conv1d.weight.shape == (4608, 4)
        assert op.A_log.shape == op.dt_bias.shape == (24,)
        assert op.o_norm.weight.shape == (1536,)
        assert op.o_norm.group_size == 64 and not op.o_norm.norm_before_gate
        assert op.o_proj.weight.shape == (3072, 1536)

        for rank in (0, 1):
            info._TP_INFO = info.DistributedInfo(rank=rank, size=2)
            op2 = Mistral5GDP(mc, layer_id=0)
            assert op2.wq.weight.shape == (1536, 3072)
            assert op2.wk.weight.shape == (4608, 3072)
            assert op2.wv.weight.shape == (2304, 3072)
            assert op2.wo_gate.weight.shape == (768, 3072)
            assert op2.w_beta.weight.shape == (36, 3072)
            assert op2.w_decay.weight.shape == (12, 3072)
            assert op2.q_conv1d.weight.shape == (1536, 4)
            assert op2.k_conv1d.weight.shape == (4608, 4)
            assert op2.v_conv1d.weight.shape == (2304, 4)
            assert op2.A_log.shape == op2.dt_bias.shape == (12,)
            assert op2.o_norm.weight.shape == (768,)
            assert op2.o_proj.weight.shape == (3072, 768)
    finally:
        info._TP_INFO = saved


def test_sdsa_op_declares_sharding_ready_local_shapes_and_state_names():
    from freetoken.distributed import info
    from freetoken.models.mistral5_nano.attention import Mistral5SDSA
    from freetoken.utils.hf import RawConfigShim

    mc = parse_config(RawConfigShim({**PARAMS, "architectures": ["MistralLarge5ForCausalLM"]}))
    saved = info._TP_INFO
    try:
        info._TP_INFO = info.DistributedInfo(rank=0, size=1)
        op = Mistral5SDSA(mc, layer_id=3)
        sd = op.state_dict()
        for key in (
            "wq.weight", "wq.qscale_weight", "wk.weight", "wk.qscale_weight",
            "wv.weight", "wv.qscale_weight", "o_proj.weight", "o_proj.qscale_weight",
            "indexer.q_input_norm.weight", "indexer.q_input_norm.bias",
            "indexer.wq_b.weight", "indexer.wq_b.qscale_weight",
            "indexer.wk.weight", "indexer.weights_proj.weight",
            "indexer.k_norm.weight", "indexer.k_norm.bias",
        ):
            assert key in sd, key
        assert op.wq.weight.shape == (4096, 3072) and op.wq.qscale_weight.shape == (4096, 96)
        assert op.wk.weight.shape == (256, 3072) and op.wk.qscale_weight.shape == (256, 96)
        assert op.wv.weight.shape == (256, 3072) and op.wv.qscale_weight.shape == (256, 96)
        assert op.o_proj.weight.shape == (3072, 4096) and op.o_proj.qscale_weight.shape == (3072, 128)
        assert op.indexer.q_input_norm.weight.shape == (3072,)
        assert op.indexer.wq_b.weight.shape == (512, 3072)
        assert op.indexer.wq_b.qscale_weight.shape == (512, 96)
        assert op.indexer.wk.weight.shape == (128, 3072)
        assert op.indexer.weights_proj.weight.shape == (4, 3072)
        assert op.indexer.k_norm.weight.shape == (128,)

        for rank in (0, 1):
            info._TP_INFO = info.DistributedInfo(rank=rank, size=2)
            op2 = Mistral5SDSA(mc, layer_id=3)
            assert op2.wq.weight.shape == (2048, 3072)
            assert op2.wq.qscale_weight.shape == (2048, 96)
            assert op2.wk.weight.shape == (256, 3072)  # 1 KV head replicated
            assert op2.wv.weight.shape == (256, 3072)
            assert op2.o_proj.weight.shape == (3072, 2048)
            assert op2.o_proj.qscale_weight.shape == (3072, 64)
            assert op2.indexer.wq_b.weight.shape == (512, 3072)  # replicated indexer
    finally:
        info._TP_INFO = saved
