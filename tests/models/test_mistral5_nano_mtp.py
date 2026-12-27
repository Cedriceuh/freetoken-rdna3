"""Mistral 5 Nano MTP draft: config, checkpoint mapping, sharding and expert method (CPU)."""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pytest
import torch

from freetoken.models.mistral5_nano import parse_config
from freetoken.models.mistral5_nano.mtp import (
    Mistral5MTPDraft,
    draft_config,
    mtp_expert_method,
)
from freetoken.models.mistral5_nano.weight import _shard_mtp_for_rank, map_mtp_weight_name
from freetoken.utils.hf import RawConfigShim
from freetoken.utils.torch_utils import torch_dtype
from tests.models.mistral5_nano_fixture import PARAMS, tiny_args


@pytest.fixture(autouse=True)
def _single_rank_tp():
    from freetoken.distributed import set_tp_info, try_get_tp_info

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


def _tiny_config():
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
    )


def _mtp_raw_names():
    """The 33 dense MTP tensor names of the checkpoint (no routed experts)."""
    layer = [
        "attention.indexer.k_norm.bias", "attention.indexer.k_norm.weight",
        "attention.indexer.q_input_norm.bias", "attention.indexer.q_input_norm.weight",
        "attention.indexer.weights_proj.weight", "attention.indexer.wk.weight",
        "attention.indexer.wq_b.qscale_weight", "attention.indexer.wq_b.weight",
        "attention.wk.qscale_weight", "attention.wk.weight",
        "attention.wo.qscale_weight", "attention.wo.weight",
        "attention.wq.qscale_weight", "attention.wq.weight",
        "attention.wv.qscale_weight", "attention.wv.weight",
        "attention_norm.weight", "ffn_norm.weight", "gate.weight",
        "routed_expert_down_proj.weight", "routed_expert_norm.weight",
        "routed_expert_up_proj.weight", "router_biases",
        "shared_experts.w1.qscale_weight", "shared_experts.w1.weight",
        "shared_experts.w2.qscale_weight", "shared_experts.w2.weight",
        "shortcut_moe_pre_norm.weight",
    ]
    return [f"mtp_layers.0.{n}" for n in layer] + [
        "mtp_linear.qscale_weight", "mtp_linear.weight",
        "mtp_norm.weight", "mtp_norm_e.weight", "mtp_norm_h.weight",
    ]


def test_draft_config_and_state_keys_match_mtp_mapping():
    cfg = _tiny_config()
    dcfg = draft_config(cfg)
    assert dcfg.num_layers == 1 and len(dcfg.attention_groups) == 1
    assert dcfg.attention_groups[0].layer_ids == (0,)
    assert dcfg.moe_layer_ids == () and dcfg.mtp_layers == 0
    raw = _mtp_raw_names()
    args = cfg.mistral5_args
    expected = {map_mtp_weight_name(name, args) for name in raw}
    assert None not in expected and len(expected) == 33
    assert map_mtp_weight_name("mtp_layers.0.experts.0.w1.weight", args) is None
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=None))
    with torch.device("meta"), torch_dtype(torch.bfloat16):
        draft = Mistral5MTPDraft(cfg, target)
    assert set(draft.state_dict()) == expected
    with pytest.raises(ValueError, match="unmapped"):
        map_mtp_weight_name("mtp_unknown.weight", args)


def test_mtp_dense_sharding_slices_by_tp_axis():
    args = tiny_args()
    h = args.hidden_size
    inter = args.moe_intermediate_size
    eagle = torch.randn(h, 2 * h).to(torch.bfloat16)
    eagle_q = torch.randn(h, 2 * h // 32)
    w1 = torch.randn(inter, h).to(torch.bfloat16)
    w2 = torch.randn(h, inter).to(torch.bfloat16)
    wq = torch.randn(2 * 256, h).to(torch.bfloat16)
    wo = torch.randn(h, 2 * 256).to(torch.bfloat16)
    wo_q = torch.randn(h, 2 * 256 // 32)
    p0 = _shard_mtp_for_rank("eagle_linear.weight", eagle, args, 0, 2)
    p1 = _shard_mtp_for_rank("eagle_linear.weight", eagle, args, 1, 2)
    assert p0.shape == p1.shape == (h, h)
    assert torch.equal(torch.cat([p0, p1], dim=1), eagle)
    q0 = _shard_mtp_for_rank("eagle_linear.qscale_weight", eagle_q, args, 0, 2)
    q1 = _shard_mtp_for_rank("eagle_linear.qscale_weight", eagle_q, args, 1, 2)
    assert torch.equal(torch.cat([q0, q1], dim=1), eagle_q)
    r0 = _shard_mtp_for_rank("layers.0.mlp.shared_experts.w1.weight", w1, args, 0, 2)
    r1 = _shard_mtp_for_rank("layers.0.mlp.shared_experts.w1.weight", w1, args, 1, 2)
    assert torch.equal(torch.cat([r0, r1], dim=0), w1)
    c0 = _shard_mtp_for_rank("layers.0.mlp.shared_experts.w2.weight", w2, args, 0, 2)
    c1 = _shard_mtp_for_rank("layers.0.mlp.shared_experts.w2.weight", w2, args, 1, 2)
    assert torch.equal(torch.cat([c0, c1], dim=1), w2)
    a0 = _shard_mtp_for_rank("layers.0.self_attn.wq.weight", wq, args, 0, 2)
    a1 = _shard_mtp_for_rank("layers.0.self_attn.wq.weight", wq, args, 1, 2)
    assert a0.shape == (256, h) and torch.equal(torch.cat([a0, a1], dim=0), wq)
    b0 = _shard_mtp_for_rank("layers.0.self_attn.o_proj.weight", wo, args, 0, 2)
    b1 = _shard_mtp_for_rank("layers.0.self_attn.o_proj.weight", wo, args, 1, 2)
    assert torch.equal(torch.cat([b0, b1], dim=1), wo)
    oq0 = _shard_mtp_for_rank("layers.0.self_attn.o_proj.qscale_weight", wo_q, args, 0, 2)
    oq1 = _shard_mtp_for_rank("layers.0.self_attn.o_proj.qscale_weight", wo_q, args, 1, 2)
    assert torch.equal(torch.cat([oq0, oq1], dim=1), wo_q)
    # the single KV head is replicated on both ranks
    wk = torch.randn(256, h).to(torch.bfloat16)
    assert _shard_mtp_for_rank("layers.0.self_attn.wk.weight", wk, args, 1, 2).shape == wk.shape
    # replicated norms / router / latent projections stay whole
    assert _shard_mtp_for_rank("norm.weight", torch.ones(h), args, 1, 2).shape == (h,)


def test_mtp_expert_method_picks_mistral_mxfp4_kernel():
    cfg = _tiny_config()
    method = mtp_expert_method(draft_config(cfg))
    assert method.kernel.name == "triton_mistral"
    layout = method.layout()
    assert layout["w1"].shape == (args_inter(cfg), args_hidden(cfg) // 2)


def args_inter(cfg):
    return cfg.mistral5_args.moe_intermediate_size


def args_hidden(cfg):
    return cfg.mistral5_args.moe_latent_size


def test_mtp_check_source_requires_mtp_tensors(tmp_path):
    model = tmp_path / "m"
    model.mkdir()
    (model / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"tok_embeddings.weight": "a.safetensors"}}))
    with pytest.raises(ValueError, match="no mtp_linear"):
        Mistral5MTPDraft.check_source(str(model), str(model))
    (model / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp_linear.weight": "a.safetensors"}}))
    Mistral5MTPDraft.check_source(str(model), str(model))


def test_mistral_spec_registers_mtp_draft():
    from freetoken.models.register import get_model_spec

    spec = get_model_spec("MistralLarge5ForCausalLM")
    assert ("mtp", "freetoken.models.mistral5_nano.mtp:Mistral5MTPDraft") in spec.spec_drafts


def _write_tiny_mtp_checkpoint(tmp_path):
    from safetensors.torch import save_file
    from tests.models.mistral5_nano_fixture import make_tiny_case

    case = make_tiny_case()
    raw = {}
    top = {"mtp.norm.weight": "mtp_norm.weight", "mtp.norm_e.weight": "mtp_norm_e.weight",
           "mtp.norm_h.weight": "mtp_norm_h.weight"}
    for key, value in case["mtp_state"].items():
        if key in top:
            raw[top[key]] = value
        elif key.startswith("mtp.eagle_linear."):
            raw["mtp_linear." + key[len("mtp.eagle_linear."):]] = value
        elif key.startswith("mtp.layers.0."):
            rest = key[len("mtp.layers.0."):]
            if rest.startswith("self_attn."):
                rest = "attention." + rest[len("self_attn."):]
            elif rest == "shortcut_norm.weight":
                rest = "shortcut_moe_pre_norm.weight"
            elif rest.startswith("mlp."):
                rest = rest[len("mlp."):]
                if rest == "shortcut_norm.weight":
                    rest = "shortcut_moe_pre_norm.weight"
                elif rest.startswith("shortcut_wide_residual."):
                    continue  # target MoE fixture key; the MTP block has no wide residual
            raw["mtp_layers.0." + rest] = value
        else:
            raise AssertionError(key)
    for e, (w1, s1, w2, s2) in case["mtp_experts"].items():
        prefix = f"mtp_layers.0.experts.{e}"
        raw[f"{prefix}.w1.weight"] = w1
        raw[f"{prefix}.w1.weight_scale"] = s1
        raw[f"{prefix}.w2.weight"] = w2
        raw[f"{prefix}.w2.weight_scale"] = s2
    shard = "consolidated-00001-of-00001.safetensors"
    save_file(raw, str(tmp_path / shard))
    index = {"metadata": {}, "weight_map": {name: shard for name in raw}}
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps(index))
    return str(tmp_path), case


def test_mtp_draft_loads_tiny_consolidated_checkpoint_on_cpu(tmp_path):
    path, case = _write_tiny_mtp_checkpoint(tmp_path)
    cfg = _tiny_config()
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=None))
    draft = Mistral5MTPDraft.load(cfg, target, path, torch.device("cpu"), torch.bfloat16)
    sd = draft.state_dict()
    # mapped names and packed resident expert banks
    assert torch.equal(draft.eagle_linear.weight, case["mtp_state"]["mtp.eagle_linear.weight"])
    assert torch.equal(draft.norm_e.weight, case["mtp_state"]["mtp.norm_e.weight"])
    block = draft.layers.op_list[0]
    assert len(block.experts_bank) == 4
    e0w1, e0s1, e0w2, e0s2 = case["mtp_experts"][0]
    assert torch.equal(block.experts_bank[0][0], e0w1)
    assert torch.equal(block.experts_bank[1][0], e0s1)
    assert torch.equal(block.experts_bank[2][0], e0w2)
    assert torch.equal(block.experts_bank[3][0], e0s2)
    assert block.experts_bank[0].shape[0] == cfg.mistral5_args.num_experts
    assert set(sd) == {map_mtp_weight_name(name, cfg.mistral5_args)
                       for name in _mtp_raw_names()} | set()
    Mistral5MTPDraft.check_source(path, path)


def test_mtp_draft_config_kv_spec_makes_a_one_layer_sdsa_pool():
    from freetoken.attention import AttnType
    from freetoken.kvcache import create_kvcache_pool
    from freetoken.spec.mtp.proposer import with_resident_moe

    cfg = _tiny_config()
    dcfg = draft_config(with_resident_moe(cfg))
    specs = [s for s in dcfg.kv_cache_group_specs() if s.num_layers > 0]
    assert len(specs) == 1
    spec = specs[0]
    assert spec.attn_type is AttnType.SDSA and spec.layer_ids == (0,)
    assert spec.num_layers == 1 and spec.num_index_layers == 1
    pool = create_kvcache_pool(
        model_config=dcfg, num_pages=8, page_size=64, dtype=torch.bfloat16, device=torch.device("cpu")
    )
    assert pool.dtype is torch.bfloat16
    # one layer of BF16 MQA K/V and one 132-byte indexer slab
    assert pool.index_k_rows(0).shape == (8 * 64, 132)


def test_mtp_proposer_budget_counts_relay_and_draft_kv():
    from types import SimpleNamespace
    from freetoken.kvcache.format import NONE
    from freetoken.models.register import get_model_spec
    from freetoken.spec.mtp.proposer import MTPProposer

    cfg = _tiny_config()
    spec = get_model_spec("MistralLarge5ForCausalLM")
    fake = SimpleNamespace(
        model_spec=spec, model_config=cfg, dtype=torch.bfloat16, speculative_num_steps=3,
        max_running_req=2, kv_format=NONE, tp_info=SimpleNamespace(size=1, rank=0),
    )
    fixed, per_token = MTPProposer.budget(fake)
    rows = fake.max_running_req + 1
    assert fixed == rows * (3 + 3) * cfg.hidden_size * 2
    # one SDSA draft layer: 2 K/V slabs of BF16 heads + 132-byte indexer rows
    assert per_token == 2 * 256 * 2 + 132


def test_mtp_forward_hidden_norm_eagle_linear_and_norm(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from freetoken.models.mistral5_nano import mtp as mtp_mod
    from freetoken.models.mistral5_nano import ops

    path, _ = _write_tiny_mtp_checkpoint(tmp_path)
    cfg = _tiny_config()
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=None))
    draft = Mistral5MTPDraft.load(cfg, target, path, torch.device("cpu"), torch.bfloat16)
    seen = {}

    def stub_block(x, batch):
        seen["x"] = x
        return x

    draft.layers.op_list[0].forward = stub_block
    monkeypatch.setattr(mtp_mod, "get_global_ctx", lambda: SimpleNamespace(batch=object()))
    emb = (torch.randn(3, cfg.hidden_size) * 0.2).to(torch.bfloat16)
    prev = (torch.randn(3, cfg.hidden_size) * 0.2).to(torch.bfloat16)
    got = draft.forward_hidden(emb, prev)
    e = ops.rms_norm(emb, draft.norm_e.weight, float(cfg.rms_norm_eps))
    h = ops.rms_norm(prev, draft.norm_h.weight, float(cfg.rms_norm_eps))
    x = ops.linear_fp32(torch.cat([e, h], dim=-1), draft.eagle_linear.weight).to(torch.bfloat16)
    want = ops.rms_norm(x, draft.norm.weight, float(cfg.rms_norm_eps))
    assert torch.equal(seen["x"], x)
    assert torch.equal(got, want)


def test_mtp_block_residual_and_shortcut_wiring(tmp_path):
    from types import SimpleNamespace
    from freetoken.models.mistral5_nano import ops

    path, _ = _write_tiny_mtp_checkpoint(tmp_path)
    cfg = _tiny_config()
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=None))
    draft = Mistral5MTPDraft.load(cfg, target, path, torch.device("cpu"), torch.bfloat16)
    block = draft.layers.op_list[0]
    block.experts_bank = (torch.zeros(1),)
    x = (torch.randn(2, cfg.hidden_size) * 0.2).to(torch.bfloat16)
    attn_out = (torch.randn(2, cfg.hidden_size) * 0.1).to(torch.bfloat16)
    calls = {}

    def fake_attn(hidden, batch=None):
        calls["attn_in"] = hidden
        return attn_out

    def fake_mlp(routed, ffn, **kwargs):
        calls["routed"] = routed
        calls["ffn"] = ffn
        calls["kwargs"] = kwargs
        return {"update": torch.zeros_like(ffn)}

    block.self_attn.forward = fake_attn
    block.mlp.forward = fake_mlp
    out = block.forward(x, SimpleNamespace(is_prefill=False))
    residual = x + attn_out
    assert torch.equal(calls["attn_in"], block.input_layernorm.forward(x))
    # routed reads the pre-attention residual through shortcut_norm; shared reads the post-attention norm
    assert torch.equal(calls["routed"], ops.rms_norm(x, block.mlp.shortcut_norm.weight, block.mlp.eps))
    assert torch.equal(calls["ffn"], block.post_attention_layernorm.forward(residual))
    assert torch.equal(out, residual)


def test_moe_short_chunk_hands_the_experts_a_bf16_latent(tmp_path):
    """Up to 16 rows the merged GEMV gives an fp32 latent; the prefill expert kernel only takes BF16."""
    path, _ = _write_tiny_mtp_checkpoint(tmp_path)
    cfg = _tiny_config()
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=None))
    mlp = Mistral5MTPDraft.load(cfg, target, path, torch.device("cpu"), torch.bfloat16).layers.op_list[0].mlp
    x = (torch.randn(2, cfg.hidden_size) * 0.2).to(torch.bfloat16)
    logits, weights, ids, latent = mlp.route_latent(x)
    mlp.route_latent = lambda _: (logits, weights, ids, latent.float())
    seen = []
    mlp.forward(x, x, experts_fn=lambda lat, i, w: seen.append(lat.dtype) or lat)
    assert seen == [torch.bfloat16]


def test_mtp_proposer_verify_concurrency_cap(monkeypatch):
    from freetoken.spec.mtp.proposer import MTPProposer
    import freetoken.spec_decode as spec_decode

    assert Mistral5MTPDraft.verify_concurrency_cap is True
    p = object.__new__(MTPProposer)
    # a draft without the cap always verifies and needs no decode graph family
    p.draft = SimpleNamespace()
    assert p.use_verify([object(), object()]) and not p.decode_graphs_needed(4)
    p.draft.verify_concurrency_cap = True
    monkeypatch.setattr(spec_decode, "SPEC_BS_MAX", 1)
    assert p.use_verify([object()])
    assert not p.use_verify([object(), object()])
    assert p.decode_graphs_needed(4) and not p.decode_graphs_needed(1)
    monkeypatch.setattr(spec_decode, "SPEC_BS_MAX", 3)
    assert p.use_verify([object()] * 3) and not p.use_verify([object()] * 4)
    assert p.decode_graphs_needed(4) and not p.decode_graphs_needed(3)
