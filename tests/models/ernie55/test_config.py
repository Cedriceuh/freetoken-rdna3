"""ERNIE 5.5 Flash (``ernie5_5``): the GGUF geometry, the 37/6 layer split, the expert layout, the rope and the tensor map.

Every number comes from the two fixtures the port measured off the served checkpoint's headers --
``fixtures/config-gguf-q3km.json`` (the ``ernie5_5.*`` metadata) and ``fixtures/tensor-map-q3km.json``
(every tensor of the five shards: name, dims, ggml type, group). No weights, no GPU: the config is
built from a ``GgufConfigShim`` around that metadata, exactly as ``build_gguf_shim`` builds one from a
real file.
"""

from __future__ import annotations

import importlib
import inspect
import json
from pathlib import Path

import pytest

from freetoken.attention import AttnType
from freetoken.models.config import FullAttentionGroupConfig, RotaryConfig
from freetoken.models.ernie55 import (
    ARCH,
    EXPERT_TENSORS,
    HCA_LAYER,
    MLA_DSA_LAYER,
    Ernie55Args,
    iter_gguf_weights,
    parse_gguf_config,
    tensor_map,
    to_gguf,
)
from freetoken.models.ernie55.gguf import Q3_K_M_EXPERT_TYPES, expert_bases, layer_leaves
from freetoken.models.gguf.config import GGUF_ARCH_TO_REGISTRY, GgufConfigShim
from freetoken.models.register import get_model_spec

FIXTURES = Path(__file__).parent / "fixtures"
METADATA = json.loads((FIXTURES / "config-gguf-q3km.json").read_text())
_SHARDS = json.loads((FIXTURES / "tensor-map-q3km.json").read_text())["shards"]
TENSORS = {tensor["name"]: tensor for shard in _SHARDS for tensor in shard["tensors"]}

# The layers whose attention is MLA-DSA instead of HCA: attention.compress_ratios is 0 there.
DSA_LAYERS = (7, 14, 21, 28, 35, 42)
HCA_LAYERS = tuple(layer for layer in range(43) if layer not in DSA_LAYERS)
VOCAB_SIZE = TENSORS["token_embd.weight"]["dims"][1]  # ggml [hidden, vocab]


def _args(metadata: dict | None = None) -> Ernie55Args:
    return Ernie55Args.from_metadata(METADATA if metadata is None else metadata)


def _shim(metadata: dict | None = None) -> GgufConfigShim:
    md = METADATA if metadata is None else metadata
    return GgufConfigShim(
        architectures=["Ernie55GGUFForCausalLM"],
        model_path="ERNIE-5.5-Flash-Preview-Q3_K_M-00001-of-00005.gguf",
        model_type=md["general.architecture"],
        metadata=md,
        vocab_size=VOCAB_SIZE,
        tie_word_embeddings="output.weight" not in TENSORS,
    )


def test_geometry():
    args = _args()
    assert args.num_layers == 43 and args.hidden_size == 4096
    assert args.num_heads == 64 and args.num_kv_heads == 1
    # MLA-DSA: glm_moe_dsa's geometry (192 nope | 64 rope, v 256), on a 1024-wide q latent
    assert (args.q_lora_rank, args.kv_lora_rank) == (1024, 512)
    assert (args.qk_nope_head_dim, args.qk_rope_head_dim, args.v_head_dim) == (192, 64, 256)
    assert args.qk_head_dim == 256
    # both geometries store the same latent row; HCA's value is the row itself (no kv_b_proj)
    assert args.latent_dim == args.hca_key_length == 576 and args.hca_v_head_dim == 512
    assert args.hca_sliding_window == 128
    assert (args.output_group_count, args.output_lora_rank) == (8, 1024)
    assert (args.index_n_heads, args.index_head_dim, args.index_topk) == (64, 128, 2048)
    assert (args.hc_mult, args.hc_sinkhorn_iters) == (4, 20)
    assert args.hc_eps == pytest.approx(1e-6) and args.norm_eps == pytest.approx(1e-6)
    assert (args.situ_beta, args.situ_linear_beta) == (4.0, 25.0)
    assert len(args.logit_multimax) == 8


def test_layer_split_follows_compress_ratios():
    args = _args()
    assert args.compress_ratios == tuple(
        [128] * 7 + [0] + [128] * 6 + [0] + [128] * 6 + [0] + [128] * 6 + [0] + [128] * 6 + [0] + [128] * 6 + [0]
    )
    assert args.mla_dsa_layer_ids == DSA_LAYERS and args.hca_layer_ids == HCA_LAYERS
    assert args.layer_kinds[7] == MLA_DSA_LAYER and args.layer_kinds[0] == HCA_LAYER
    assert (len(args.hca_layer_ids), len(args.mla_dsa_layer_ids)) == (37, 6)
    # a ratio of 0 is the only non-HCA kind; a negative one is not a ratio
    from freetoken.models.ernie55 import layer_kind

    with pytest.raises(ValueError, match="not a ratio"):
        layer_kind(-1)


def test_expert_layout():
    args = _args()
    assert (args.num_experts, args.num_experts_per_tok) == (512, 10)
    assert (args.expert_intermediate_size, args.latent_size) == (2048, 2048)
    assert (args.n_shared_experts, args.first_k_dense_replace) == (1, 1)
    assert args.gating_func == 2  # llama.cpp ExpertGatingFuncType.SIGMOID
    assert args.norm_topk_prob is True and args.routed_scaling_factor == 1.0
    assert (args.n_group, args.topk_group) == (1, 1)

    # layer 0 is the dense MLP; every layer after it owns the three stacked expert banks
    assert TENSORS["blk.0.ffn_gate.weight"]["dims"] == [4096, args.dense_intermediate_size]
    assert TENSORS["blk.0.ffn_up.weight"]["dims"] == [4096, args.dense_intermediate_size]
    assert TENSORS["blk.0.ffn_down.weight"]["dims"] == [args.dense_intermediate_size, 4096]
    assert not any(f"blk.0.{tensor}.weight" in TENSORS for _, tensor in EXPERT_TENSORS)
    declared = dict(Q3_K_M_EXPERT_TYPES)
    for layer in range(1, args.num_layers):
        for role, tensor in EXPERT_TENSORS:
            info = TENSORS[f"blk.{layer}.{tensor}.weight"]
            assert info["group"] == "experts"
            assert info["dims"] == [args.expert_intermediate_size, args.expert_intermediate_size, args.num_experts]
            assert info["type"] == declared[role]
        assert expert_bases(layer, args) == tuple(f"blk.{layer}.{tensor}" for _, tensor in EXPERT_TENSORS)

    # the dual router projects to 2 x expert_count sums; the shared expert is one expert wide
    assert TENSORS["blk.1.ffn_gate_inp.weight"]["dims"] == [4096, 2 * args.num_experts]
    assert TENSORS["blk.1.exp_probs_b.bias"]["dims"] == [args.num_experts]
    assert TENSORS["blk.1.exp_scale.weight"]["dims"] == [args.num_experts]
    assert TENSORS["blk.1.ffn_gate_shexp.weight"]["dims"] == [4096, args.expert_intermediate_size]
    # hidden -> latent -> hidden around the experts, and the latent norm
    assert TENSORS["blk.1.ffn_routed_up.weight"]["dims"] == [args.latent_size, 4096]
    assert TENSORS["blk.1.ffn_routed_down.weight"]["dims"] == [4096, args.latent_size]
    assert TENSORS["blk.1.ffn_routed_norm.weight"]["dims"] == [args.latent_size]
    assert dict(Q3_K_M_EXPERT_TYPES) == {"w1": "Q3_K", "w3": "Q3_K", "w2": "Q4_K"}


def test_rope_params():
    args = _args()
    assert args.rope_theta == 8_000_000.0 and args.compress_rope_theta == 160_000.0
    assert args.rope_scaling_type == "yarn" and args.rope_factor == 16.0
    assert (args.rope_original_context, args.rope_beta_fast, args.rope_beta_slow) == (65536, 32.0, 1.0)
    assert args.max_position == 1_048_576 and args.qk_rope_head_dim == 64
    yarn = {
        "rope_type": "yarn",
        "factor": 16.0,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "original_max_position_embeddings": 65536,
    }
    assert parse_gguf_config(_shim()).rotary_config == RotaryConfig(
        head_dim=256, rotary_dim=64, max_position=1_048_576, base=8_000_000.0, scaling=yarn
    )


def _claimed() -> dict[str, str]:
    """GGUF tensor name -> the one engine module that owns it."""
    owners: dict[str, str] = {}
    for module, bases in tensor_map(_args()).items():
        stored = [f"{base}{suffix}" for base in bases for suffix in (".weight", ".bias") if f"{base}{suffix}" in TENSORS]
        assert stored, f"{module}: the map names no tensor of the file"
        for name in stored:
            assert name not in owners, f"{name} is claimed by {owners[name]} and by {module}"
            owners[name] = module
    return owners


def test_tensor_map_covers_every_tensor_of_the_file():
    owners = _claimed()
    assert len(TENSORS) == 1471 and len(owners) == 1471
    assert set(owners) == set(TENSORS), sorted(set(TENSORS) ^ set(owners))
    # the per-layer map is the two geometries plus the mHC mixers
    hca = layer_leaves(0, _args())  # layer 0: HCA attention, dense MLP
    assert "attn.compressor.wkv" in hca and "attn.kv_b_proj" not in hca
    assert "ffn.gate_proj" in hca and "ffn.experts.0.w1" not in hca
    assert "hc_attn_fn" in hca and "ffn_norm" in hca
    dsa = layer_leaves(7, _args())  # layer 7: MLA-DSA, MoE
    assert "attn.indexer.wk" in dsa and "attn.compressor.wkv" not in dsa
    assert "ffn.experts.0.w1" in dsa and "ffn.gate_proj" not in dsa


def test_to_gguf_resolves_the_geometry_from_the_file():
    """``to_gguf`` feeds the QuantConfig's NameMap and cannot be told the layer kind: the file decides."""
    types = {name: 0 for name in TENSORS}
    assert to_gguf("model.embed_tokens", types) == ("token_embd",)
    assert to_gguf("lm_head", types) == ("output",)
    assert to_gguf("model.norm", types) == ("output_norm",)
    # the two geometries' kv rows
    assert to_gguf("model.layers.0.attn.wkv", types) == ("blk.0.attn_kv",)
    assert to_gguf("model.layers.7.attn.wkv", types) == ("blk.7.attn_kv_a_mqa",)
    # HCA output vs MLA-DSA output, and the MLA-DSA kv_b pair
    assert to_gguf("model.layers.0.attn.wo_a", types) == ("blk.0.attn_output_a",)
    assert to_gguf("model.layers.0.attn.wo_b", types) == ("blk.0.attn_output_b",)
    assert to_gguf("model.layers.7.attn.wo", types) == ("blk.7.attn_output",)
    assert to_gguf("model.layers.7.attn.kv_b_proj", types) == ("blk.7.attn_k_b", "blk.7.attn_v_b")
    assert to_gguf("model.layers.7.attn.indexer.wk", types) == ("blk.7.indexer.attn_k",)
    assert to_gguf("model.layers.7.attn.compressor.wkv", types) == ()
    assert to_gguf("model.layers.0.attn.indexer.wk", types) == ()
    # dense MLP vs MoE
    assert to_gguf("model.layers.0.ffn.up_proj", types) == ("blk.0.ffn_up",)
    assert to_gguf("model.layers.7.ffn.experts.0.w1", types) == ("blk.7.ffn_gate_exps",)
    assert to_gguf("model.layers.7.ffn.shared_experts.w3", types) == ("blk.7.ffn_up_shexp",)
    # a module the file has no matrix for
    assert to_gguf("model.layers.0.mlp", types) == ()


def test_model_config_declares_both_geometries():
    mc = parse_gguf_config(_shim())
    assert mc.num_layers == 43 and mc.num_qo_heads == 64 and mc.num_kv_heads == 1
    assert mc.head_dim == 576 and mc.hidden_size == 4096 and mc.vocab_size == VOCAB_SIZE
    assert mc.intermediate_size == 14336 and mc.moe_intermediate_size == 2048
    assert mc.shared_expert_intermediate_size == 2048
    assert mc.expert_quant == "gguf" and mc.is_moe and mc.num_moe_layers == 42
    assert mc.norm_topk_prob and mc.has_router_bias and mc.routed_scaling_factor == 1.0
    assert mc.hidden_act == "situ_glu"  # layers/activation.py does not know it yet (PLAN.md P2.2)
    assert mc.ernie55_args is not None and mc.ernie55_args.num_experts == 512

    assert len(mc.attention_groups) == 2
    dsa, hca = mc.attention_groups
    assert type(dsa) is FullAttentionGroupConfig and type(hca) is FullAttentionGroupConfig
    assert (dsa.name, dsa.layer_ids) == ("mla_dsa", DSA_LAYERS)
    assert dsa.mla and (dsa.index_head_dim, dsa.num_index_layers, dsa.index_ratio) == (128, 6, 1)
    assert dsa.head_dim == 576 and dsa.num_kv_heads == 1
    assert (hca.name, hca.layer_ids) == ("hca", HCA_LAYERS)
    assert hca.mla and hca.index_head_dim == 0 and mc.ernie55_args.hca_sliding_window == 128
    assert hca.rotary_config.base == 160_000.0 and hca.rotary_config.scaling is None

    assert mc.attn_type_for_layer(7) is AttnType.DSA and mc.attn_type_for_layer(0) is AttnType.MLA
    assert [(s.name, s.num_layers, s.head_dim) for s in mc.kv_cache_group_specs()] == [
        ("mla_dsa", 6, 576),
        ("hca", 37, 576),
    ]
    assert mc.attn_sm_scale == pytest.approx(256**-0.5)


def test_a_file_this_build_reads_differently_is_refused():
    with pytest.raises(NotImplementedError, match="gating function"):
        parse_gguf_config(_shim({**METADATA, f"{ARCH}.expert_gating_func": 1}))
    with pytest.raises(NotImplementedError, match="rope scaling"):
        parse_gguf_config(_shim({**METADATA, f"{ARCH}.rope.scaling.type": "linear"}))
    with pytest.raises(ValueError, match="entries for 43 layers"):
        parse_gguf_config(_shim({**METADATA, f"{ARCH}.attention.compress_ratios": [128] * 42}))
    with pytest.raises(NotImplementedError, match="latent KV heads"):
        parse_gguf_config(_shim({**METADATA, f"{ARCH}.attention.head_count_kv": 8}))
    # the HCA row is ckv | kpe
    with pytest.raises(ValueError, match="not kv_lora_rank"):
        parse_gguf_config(_shim({**METADATA, f"{ARCH}.attention.key_length": 512}))
    missing = {k: v for k, v in METADATA.items() if k != f"{ARCH}.expert_latent_length"}
    with pytest.raises(KeyError, match="expert_latent_length"):
        parse_gguf_config(_shim(missing))


def test_registry_wires_the_gguf_family():
    assert GGUF_ARCH_TO_REGISTRY[ARCH] == "Ernie55GGUFForCausalLM"
    spec = get_model_spec("Ernie55GGUFForCausalLM")
    assert spec.module == "freetoken.models.ernie55"
    assert (spec.parse_config, spec.iter_weights) == ("parse_gguf_config", "iter_gguf_weights")
    assert spec.packed_modules_mapping == (("experts", ("experts.0.w1", "experts.0.w3", "experts.0.w2")),)
    # the *engine* model is not written yet, so the class refuses to build (a served model exists beside it, W7a)
    model_cls = getattr(importlib.import_module(spec.module), spec.model_cls)
    with pytest.raises(NotImplementedError, match="no engine model yet"):
        model_cls(parse_gguf_config(_shim()))
    # the loader is: a generator, so a path is read (and refused) when the first tensor is asked for
    assert inspect.isgeneratorfunction(iter_gguf_weights)


def test_tiny_layer_layouts_still_parse():
    """A two-layer file (a truncated GGUF) keeps the derivation: kinds from ratios, dense MLP prefix."""
    md = {
        **METADATA,
        f"{ARCH}.block_count": 2,
        f"{ARCH}.attention.compress_ratios": [0, 128],
        f"{ARCH}.leading_dense_block_count": 1,
    }
    args = _args(md)
    assert args.num_layers == 2
    assert args.layer_kinds == (MLA_DSA_LAYER, HCA_LAYER)
    assert args.mla_dsa_layer_ids == (0,) and args.hca_layer_ids == (1,)
