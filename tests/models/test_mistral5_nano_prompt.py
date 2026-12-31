"""FREETOKEN_MISTRAL_PROMPT_EARLY: a prompt chunk's experts are routed and copied before the mixer, the next block's predicted
ones after them. Only copies: every block's output must have the bits of its whole bank."""

from __future__ import annotations

import pytest
import torch

from freetoken.models.mistral5_nano import ops
from tests.models.test_mistral5_nano_ops import _tiny_config, _vals

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None, reason="needs ROCm")

LATENT, INNER, HIDDEN, STREAMS, EXPERTS, TOP_K, BLOCKS = 768, 4096, 64, 3, 16, 3, 3


@pytest.fixture(autouse=True)
def _single_rank_tp():
    from freetoken.distributed import set_tp_info, try_get_tp_info

    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)


def _blocks(monkeypatch):
    """BLOCKS MoE blocks over one slot cache of 40 of their 48 experts, and its host banks."""
    from freetoken.layers import moe as layers_moe
    from freetoken.layers.quantization import QuantKind
    from freetoken.models.mistral5_nano.quant import make_quant_config
    from freetoken.moe.offload_cache import OffloadMoeCache
    from freetoken.utils.torch_utils import torch_dtype
    from tests.models.mistral5_nano_fixture import PARAMS, RawConfigShim

    monkeypatch.setattr(ops, "_MOE_BLOCKS", {})
    monkeypatch.setattr(layers_moe, "_PREFILL_CACHED_SET", 4096)
    cfg = _tiny_config(hidden=HIDDEN, streams=STREAMS, latent=LATENT, shared_inter=INNER, experts=EXPERTS, topk=TOP_K)
    cfg.mistral5_args.moe_bank_index = lambda layer_id: layer_id
    cfg.quant = make_quant_config(RawConfigShim({**PARAMS, "architectures": ["MistralLarge5ForCausalLM"]}))
    assert cfg.quant.scheme_for("model.layers.3.mlp.experts").kind is QuantKind.MXFP4
    with torch_dtype(torch.bfloat16):
        blocks = [ops.Mistral5MoE(cfg, layer_id=i, prefix=f"model.layers.{i + 3}.mlp") for i in range(BLOCKS)]
    g = torch.Generator().manual_seed(3)

    def bank(*shape, low=0, high=256):
        return torch.randint(low, high, (EXPERTS, *shape), dtype=torch.uint8, generator=g).pin_memory()

    sources = {"w1": [bank(INNER, LATENT // 2) for _ in blocks], "w1_scale": [bank(INNER, LATENT // 32, low=118, high=124) for _ in blocks],
               "w2": [bank(LATENT, INNER // 2) for _ in blocks], "w2_scale": [bank(LATENT, INNER // 32, low=118, high=124) for _ in blocks]}
    cache = OffloadMoeCache(num_layers=BLOCKS, num_experts=EXPERTS, cache_size=40, device=torch.device("cuda"),
                            quant_format="mistral_fp4", prefill_overlap=True, prefill_hit_d2d=True)
    cache.set_bank_sources(sources)
    cache.reset()
    for i, m in enumerate(blocks):
        m.gate.weight = _vals(20 + i, EXPERTS, HIDDEN, device="cuda", scale=0.2)
        m.router_biases = _vals(30 + i, EXPERTS, device="cuda", dtype=torch.float32, scale=0.05)
        m.shortcut_wide_residual.read_logit = _vals(40 + i, STREAMS, device="cuda", dtype=torch.float32, scale=0.8)
        m.shortcut_norm.weight = _vals(50 + i, HIDDEN, device="cuda", scale=0.2) + 1.0
        m.routed_expert_down_proj.weight = _vals(60 + i, LATENT, HIDDEN, device="cuda", scale=0.2)
        m.routed_expert_norm.weight = _vals(70 + i, LATENT, device="cuda", scale=0.2) + 1.0
        m.routed_expert_up_proj.weight = _vals(80 + i, HIDDEN, LATENT, device="cuda", scale=0.2)
        m.shared_experts.w1.weight = _vals(90 + i, INNER, HIDDEN, device="cuda", scale=0.2)
        m.shared_experts.w2.weight = _vals(100 + i, HIDDEN, INNER, device="cuda", scale=0.2)
        m.experts.offload_cache = cache
    return blocks, cache, sources


@pytest.mark.parametrize("rows", [1, 5, 90])
def test_a_prompt_read_early_has_the_bits_of_the_whole_banks(rows, monkeypatch):
    from freetoken.moe.fused_mistral_fp4 import routed_experts_mistral_fp4_prefill

    blocks, cache, sources = _blocks(monkeypatch)
    ahead = []
    launch = cache._launch_prefetch
    monkeypatch.setattr(cache, "_launch_prefetch", lambda layer, slots: (ahead.append(layer), launch(layer, slots)))
    for turn in range(2):  # the second one finds experts of the first in their slots
        for i, m in enumerate(blocks):
            streams = _vals(200 + 10 * turn + i, rows, STREAMS * HIDDEN, device="cuda")
            x, ffn_input = m.read_routed(streams), _vals(300 + 10 * turn + i, rows, HIDDEN, device="cuda")
            admitted = m.admit_prompt(x, streams)
            assert admitted is not None
            routed, shared = m.forward_prompt(ffn_input, admitted)
            _, weights, ids, latent = m.route_latent(x)
            want = routed_experts_mistral_fp4_prefill(
                latent.to(torch.bfloat16), ids.to(torch.int32).contiguous(), weights.contiguous(),
                *(sources[n][i].cuda() for n in ("w1", "w1_scale", "w2", "w2_scale")), clamp_scale=16.0, num_rows=EXPERTS)
            want = ops.linear_bf16(m.routed_expert_norm.forward(want.to(torch.bfloat16)), ops.weight_of(m.routed_expert_up_proj))
            assert torch.equal(routed, want), (turn, i)
            assert torch.equal(shared, m.shared_experts.forward(ffn_input)), (turn, i)
    assert ahead == [1, 2, 1, 2]


def test_the_early_path_leaves_the_other_chunks_alone(monkeypatch):
    blocks, _, _ = _blocks(monkeypatch)
    streams = _vals(1, 4, STREAMS * HIDDEN, device="cuda")
    x = blocks[0].read_routed(streams)
    monkeypatch.setattr(ops, "_EARLY_PROMPT", False)
    assert blocks[0].admit_prompt(x, streams) is None
    monkeypatch.setattr(ops, "_EARLY_PROMPT", True)
    monkeypatch.setattr(blocks[0].experts, "prefill_cached", lambda rows: False)
    assert blocks[0].admit_prompt(x, streams) is None
