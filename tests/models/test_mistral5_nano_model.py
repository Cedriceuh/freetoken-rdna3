"""Mistral 5 Nano N2.6 model assembly, TP sharding and MXFP4 layer wiring (CPU)."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from freetoken.models.mistral5_nano import parse_config
from freetoken.models.mistral5_nano.model import MistralLarge5ForCausalLM
from freetoken.models.mistral5_nano.weight import _shard_for_rank
from tests.models.mistral5_nano_fixture import PARAMS, make_tiny_case, tiny_args
from freetoken.utils.hf import RawConfigShim


@pytest.fixture(autouse=True)
def _single_rank_tp():
    from freetoken.distributed import set_tp_info, try_get_tp_info

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


def _tiny_model_config(quant=None):
    args = tiny_args()
    mc = parse_config(RawConfigShim({**PARAMS, "architectures": ["MistralLarge5ForCausalLM"]}))
    return dataclasses.replace(
        mc,
        hidden_size=args.hidden_size,
        vocab_size=args.vocab_size,
        intermediate_size=args.intermediate_size,
        moe_intermediate_size=args.moe_intermediate_size,
        num_qo_heads=args.num_attention_heads,
        num_kv_heads=args.num_key_value_heads,
        head_dim=args.head_dim,
        num_experts=args.num_experts,
        num_experts_per_tok=args.num_experts_per_tok,
        mistral5_args=args,
        moe_layer_ids=args.moe_layer_ids,
        quant=quant,
    )


def test_gdp_track_metadata_maps_chunk_boundaries():
    from types import SimpleNamespace

    from freetoken.models.mistral5_nano.model import build_gdp_track_metadata

    fla = SimpleNamespace(
        track_dst=torch.tensor([5, 9], dtype=torch.int64),
        track_seq_chunk=[(2, 1), (0, 3)],
    )
    snap_dst, snap_pos = build_gdp_track_metadata(fla, 3, torch.device("cpu"))
    assert snap_dst.tolist() == [9, -1, 5]
    assert snap_pos.tolist() == [3 * 64, 0, 1 * 64]
    # Cached once per forward so the 32 GDP layers share the two tensors.
    assert build_gdp_track_metadata(fla, 3, torch.device("cpu")) == (snap_dst, snap_pos)
    untracked = SimpleNamespace(track_dst=None)
    assert build_gdp_track_metadata(untracked, 3, torch.device("cpu")) is None


def test_model_state_keys_load_tiny_checkpoint_layout():
    from freetoken.utils.torch_utils import torch_dtype

    case = make_tiny_case()
    with torch_dtype(torch.bfloat16):
        model = MistralLarge5ForCausalLM(_tiny_model_config())
    sd = model.state_dict()
    # The tiny reference fixture names SDSA's output projection ``wo`` (the raw
    # checkpoint name); the mapped model state name is ``o_proj``.
    state = {}
    for key, value in case["state"].items():
        mapped = key.replace(".self_attn.wo.", ".self_attn.o_proj.")
        if mapped in sd:
            state[mapped] = value.to(dtype=sd[mapped].dtype, device=sd[mapped].device)
    assert set(state) == set(sd)
    for key, want in sd.items():
        assert state[key].shape == want.shape, key
    model.load_state_dict(dict(state))


def test_quant_config_marks_only_routed_experts_mxfp4():
    from freetoken.layers.quantization import QuantKind
    from freetoken.models.mistral5_nano.quant import make_quant_config
    from freetoken.models.register import checkpoint_quant_config, get_model_spec

    cfg = RawConfigShim({**PARAMS, "architectures": ["MistralLarge5ForCausalLM"]})
    quant = make_quant_config(cfg)
    for prefix in (
        "model.layers.3.mlp.experts",
        "model.layers.37.mlp.experts",
        "mtp.layers.0.mlp.experts",
    ):
        scheme = quant.scheme_for(prefix)
        assert scheme is not None and scheme.kind is QuantKind.MXFP4, prefix
    for prefix in (
        "model.layers.3.mlp.shared_experts.w1",
        "model.layers.3.mlp.gate",
        "model.layers.3.self_attn.wq",
        "model.layers.0.self_attn.wq",
        "lm_head",
        "model.embed_tokens",
    ):
        assert quant.scheme_for(prefix) is None, prefix
    spec = get_model_spec("MistralLarge5ForCausalLM")
    made = checkpoint_quant_config("", cfg, spec)
    assert isinstance(made, type(quant))
    assert made.scheme_for("model.layers.3.mlp.experts").kind is QuantKind.MXFP4


def _full_args():
    return parse_config(RawConfigShim({**PARAMS, "architectures": ["MistralLarge5ForCausalLM"]})).mistral5_args


@pytest.mark.parametrize(
    "name,kind",
    [
        ("model.embed_tokens.weight", "vocab"),
        ("lm_head.weight", "vocab"),
        ("model.layers.0.self_attn.wq.weight", "rows"),
        ("model.layers.0.self_attn.wk.weight", "rows"),
        ("model.layers.0.self_attn.wv.weight", "rows"),
        ("model.layers.0.self_attn.wo_gate.weight", "rows"),
        ("model.layers.0.self_attn.w_beta.weight", "rows"),
        ("model.layers.0.self_attn.w_decay.weight", "rows"),
        ("model.layers.0.self_attn.q_conv1d.weight", "rows"),
        ("model.layers.0.self_attn.k_conv1d.weight", "rows"),
        ("model.layers.0.self_attn.v_conv1d.weight", "rows"),
        ("model.layers.0.self_attn.A_log", "rows"),
        ("model.layers.0.self_attn.dt_bias", "rows"),
        ("model.layers.0.self_attn.o_norm.weight", "rows"),
        ("model.layers.0.self_attn.o_proj.weight", "cols"),
        ("model.layers.3.self_attn.wq.weight", "rows"),
        ("model.layers.3.self_attn.wq.qscale_weight", "rows"),
        ("model.layers.3.self_attn.wk.weight", "replicated"),
        ("model.layers.3.self_attn.wv.weight", "replicated"),
        ("model.layers.3.self_attn.o_proj.weight", "cols"),
        ("model.layers.3.self_attn.o_proj.qscale_weight", "cols"),
        ("model.layers.3.self_attn.indexer.wq_b.weight", "replicated"),
        ("model.layers.0.mlp.w1.weight", "rows"),
        ("model.layers.0.mlp.w1.qscale_weight", "rows"),
        ("model.layers.0.mlp.w2.weight", "cols"),
        ("model.layers.0.mlp.w2.qscale_weight", "cols"),
        ("model.layers.3.mlp.shared_experts.w1.weight", "rows"),
        ("model.layers.3.mlp.shared_experts.w1.qscale_weight", "rows"),
        ("model.layers.3.mlp.shared_experts.w2.weight", "cols"),
        ("model.layers.3.mlp.shared_experts.w2.qscale_weight", "cols"),
        ("model.layers.3.mlp.gate.weight", "replicated"),
    ],
)
def test_tp2_sharding_shapes_and_reassembly(name, kind):
    args = tiny_args()
    hidden, vocab = args.hidden_size, args.vocab_size
    qk = args.gdp_qk_head_dim
    vh = args.gdp_v_head_dim
    nh = args.gdp_n_qk_heads
    nhh = args.gdp_num_householder
    hd = args.head_dim
    inter = args.moe_intermediate_size
    dense_inter = args.intermediate_size
    if name.endswith("embed_tokens.weight") or name == "lm_head.weight":
        full = torch.arange(vocab * hidden, dtype=torch.float32).reshape(vocab, hidden)
    elif ".model.layers." in name or name.startswith("model.layers."):
        parts = name.split(".")
        block = int(parts[2])
        rest = ".".join(parts[3:])
        if rest.startswith("self_attn."):
            leaf = rest[len("self_attn."):]
        elif rest.startswith("mlp."):
            leaf = rest[len("mlp."):]
        else:
            leaf = rest
        spec = args.layer_specs[block]
        if kind == "replicated":
            if leaf == "gate.weight":
                full = torch.randn(args.num_experts, hidden)
            elif leaf.startswith("indexer."):
                from tests.models.mistral5_nano_fixture import TINY

                full = torch.randn(TINY["index_heads"] * TINY["index_dim"], hidden)
            else:
                full = torch.randn(hd, hidden)
        elif leaf.startswith("shared_experts."):
            sub = leaf[len("shared_experts."):]
            if sub == "w1.weight":
                full = torch.randn(inter, hidden)
            elif sub == "w1.qscale_weight":
                full = torch.randn(inter, hidden // 32)
            elif sub == "w2.weight":
                full = torch.randn(hidden, inter)
            elif sub == "w2.qscale_weight":
                full = torch.randn(hidden, inter // 32)
            else:
                raise AssertionError(leaf)
        elif leaf.startswith("w1.") or leaf.startswith("w2."):
            if leaf == "w1.weight":
                full = torch.randn(dense_inter, hidden)
            elif leaf == "w1.qscale_weight":
                full = torch.randn(dense_inter, hidden // 32)
            elif leaf == "w2.weight":
                full = torch.randn(hidden, dense_inter)
            elif leaf == "w2.qscale_weight":
                full = torch.randn(hidden, dense_inter // 32)
            else:
                raise AssertionError(leaf)
        elif spec.is_gdp:
            if leaf == "wq.weight" or leaf == "q_conv1d.weight":
                shape = (nh * qk, hidden if leaf == "wq.weight" else args.gdp_conv_kernel)
            elif leaf in ("wk.weight", "k_conv1d.weight"):
                shape = (nh * nhh * qk, hidden if leaf == "wk.weight" else args.gdp_conv_kernel)
            elif leaf in ("wv.weight", "v_conv1d.weight"):
                shape = (nh * nhh * vh, hidden if leaf == "wv.weight" else args.gdp_conv_kernel)
            elif leaf == "wo_gate.weight":
                shape = (nh * vh, hidden)
            elif leaf == "w_beta.weight":
                shape = (nh * nhh, hidden)
            elif leaf == "w_decay.weight":
                shape = (nh, hidden)
            elif leaf in ("A_log", "dt_bias"):
                shape = (nh,)
            elif leaf == "o_norm.weight":
                shape = (nh * vh,)
            elif leaf == "o_proj.weight":
                shape = (hidden, nh * vh)
            else:
                raise AssertionError(leaf)
            full = torch.randn(*shape)
        elif spec.is_sdsa:
            if leaf == "wq.weight":
                full = torch.randn(args.num_attention_heads * hd, hidden)
            elif leaf == "wq.qscale_weight":
                full = torch.randn(args.num_attention_heads * hd, hidden // 32)
            elif leaf == "o_proj.weight":
                full = torch.randn(hidden, args.num_attention_heads * hd)
            elif leaf == "o_proj.qscale_weight":
                full = torch.randn(hidden, args.num_attention_heads * hd // 32)
            else:
                raise AssertionError(leaf)
        else:
            raise AssertionError(name)
    else:
        raise AssertionError(name)

    shards = [_shard_for_rank(name, full, args, r, 2) for r in (0, 1)]
    if kind == "replicated":
        assert torch.equal(shards[0], full) and torch.equal(shards[1], full)
    elif kind == "rows":
        assert torch.equal(torch.cat(shards, dim=0), full)
        for s in shards:
            assert s.shape[0] * 2 == full.shape[0]
    elif kind == "cols":
        assert torch.equal(torch.cat(shards, dim=1), full)
        for s in shards:
            assert s.shape[1] * 2 == full.shape[1]
    else:  # vocab rows, padded to div_ceil(V, 2)
        per = (full.shape[0] + 1) // 2
        for s in shards:
            assert s.shape == (per, full.shape[1])
        assert torch.equal(torch.cat(shards, dim=0)[: full.shape[0]], full)


def test_tp_uneven_055_keeps_e8m0_blocks_aligned(monkeypatch):
    from freetoken.distributed import split
    from freetoken.layers.quantization import MoEConfig, QuantKind
    from freetoken.layers.quantization.moe.mxfp4 import TritonMistralMxfp4MoEKernel
    from freetoken.layers.quantization.scheme import QuantScheme, WeightDesc
    from freetoken.models.mistral5_nano.quant import Mistral5QuantConfig
    from freetoken.moe.fused_mistral_fp4 import _decode_block_size

    old_unit = split._intermediate_unit
    try:
        monkeypatch.setenv("FREETOKEN_TP_SPLIT", "0.55")
        cfg = RawConfigShim({**PARAMS, "architectures": ["MistralLarge5ForCausalLM"]})
        Mistral5QuantConfig(hf_config=cfg)
        assert split._intermediate_unit == 32
        scheme = QuantScheme(QuantKind.MXFP4, WeightDesc("e2m1", (1, 32), "e8m0"), {"weight", "weight_scale"})
        kernel = TritonMistralMxfp4MoEKernel()
        for rank, expect in ((0, (0, 2240)), (1, (2240, 1856))):
            moe = MoEConfig(
                num_experts=512, hidden=768, intermediate=4096, top_k=10,
                tp_rank=rank, tp_size=2, scheme=scheme, activation="clamped_relu2",
                limit=16.0, act_block=32, decode_target="gpu",
            )
            assert moe.local_intermediate_range == expect
            assert kernel.unusable_reason(moe) is None
            # the decode kernel supports the uneven w2 packed-K bytes via a smaller K tile
            assert expect[1] % 32 == 0
            assert _decode_block_size(expect[1] // 2) in (16, 32, 64, 128)
        # dense/shared sharding follows the same 32-row unit under the uneven split
        from freetoken.models.mistral5_nano.weight import _shard_for_rank

        args = _full_args()
        t = torch.zeros(4096, 3072, dtype=torch.bfloat16)
        s0 = _shard_for_rank("model.layers.3.mlp.shared_experts.w1.weight", t, args, 0, 2)
        s1 = _shard_for_rank("model.layers.3.mlp.shared_experts.w1.weight", t, args, 1, 2)
        assert (s0.shape[0], s1.shape[0]) == (2240, 1856)
        assert torch.equal(torch.cat([s0, s1], dim=0), t)
    finally:
        split._intermediate_unit = old_unit


def test_tp2_mxfp4_kernel_layout_and_pack_reassemble():
    from freetoken.layers.quantization import MoEConfig, QuantKind
    from freetoken.layers.quantization.moe.mxfp4 import TritonMistralMxfp4MoEKernel
    from freetoken.layers.quantization.scheme import QuantScheme, WeightDesc

    scheme = QuantScheme(QuantKind.MXFP4, WeightDesc("e2m1", (1, 32), "e8m0"), {"weight", "weight_scale"})
    def cfg(rank=0, size=1):
        return MoEConfig(
            num_experts=4, hidden=64, intermediate=128, top_k=2,
            tp_rank=rank, tp_size=size, scheme=scheme, activation="clamped_relu2",
            limit=16.0, act_block=32, decode_target="gpu",
        )

    kernel = TritonMistralMxfp4MoEKernel()
    assert kernel.unusable_reason(cfg()) is None
    assert kernel.unusable_reason(dataclasses.replace(cfg(), decode_target="cpu")) is not None
    assert kernel.unusable_reason(dataclasses.replace(cfg(), activation="silu")) is not None
    assert kernel.unusable_reason(cfg(0, 2)) is None

    layout1 = kernel.layout(cfg())
    assert layout1["w1"].shape == (128, 32) and layout1["w1_scale"].shape == (128, 2)
    assert layout1["w2"].shape == (64, 64) and layout1["w2_scale"].shape == (64, 4)
    layout2 = kernel.layout(cfg(0, 2))
    assert layout2["w1"].shape == (64, 32) and layout2["w2"].shape == (64, 32)
    assert layout2["w2_scale"].shape == (64, 2)

    piece = {
        "w1": torch.randint(0, 256, (1, 128, 32), dtype=torch.uint8),
        "w1_scale": torch.randint(0, 256, (1, 128, 2), dtype=torch.uint8),
        "w2": torch.randint(0, 256, (1, 64, 64), dtype=torch.uint8),
        "w2_scale": torch.randint(0, 256, (1, 64, 4), dtype=torch.uint8),
    }
    outs = []
    for rank in (0, 1):
        c = cfg(rank, 2)
        out = {role: torch.empty((1, *spec.shape), dtype=spec.dtype) for role, spec in kernel.layout(c).items()}
        kernel.pack(piece, c, out)
        outs.append(out)
    assert torch.equal(torch.cat([o["w1"] for o in outs], dim=1), piece["w1"])
    assert torch.equal(torch.cat([o["w1_scale"] for o in outs], dim=1), piece["w1_scale"])
    assert torch.equal(torch.cat([o["w2"] for o in outs], dim=2), piece["w2"])
    assert torch.equal(torch.cat([o["w2_scale"] for o in outs], dim=2), piece["w2_scale"])
