"""ERNIE 5.5 Flash (``ernie5_5``): the eager block forward, its state-dict contract and its two decisions.

No weights are read here: the served GGUF's 129 GiB stay on disk (the real-weight parity is
``work/ernie55/tools/layer_parity.py``, which needs the model directory). What these tests pin is what
a tiny configuration can pin on its own -- the keys a block loads from ``gguf.state_dict_keys``, the
invariants SPEC.md states (Sinkhorn's columns, the sink's ``sum p < 1``, one compressed row per
completed block, the indexer's window exclusion, routing ties to the lower id, MultiMax's form) and
which backend each layer kind builds.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest
import torch

from freetoken.models.ernie55 import Ernie55Args
from freetoken.models.ernie55.gguf import state_dict_keys, tensor_specs
from freetoken.models.ernie55.model import (
    DenseMlp,
    DsaAttention,
    Ernie55Block,
    Ernie55Head,
    HcaAttention,
    SparseMoE,
    multimax,
    rms_norm,
)
from freetoken.models.gguf.reader import GgufTensorInfo
from freetoken.third_party.gguf.constants import GGMLQuantizationType

FIXTURES = Path(__file__).parent / "fixtures"
METADATA = json.loads((FIXTURES / "config-gguf-q3km.json").read_text())

# A reduced geometry of the served model: 4 HCA pools per block instead of 128, so a 9-token sequence
# completes two blocks and reaches the compressor's boundary logic.
TINY = dict(
    num_layers=2,
    # heads * kv_lora_rank == groups * hidden_size, as at the release's geometry (8 * 512 == 8 * 512)
    hidden_size=16,
    dense_intermediate_size=24,
    num_heads=4,
    q_lora_rank=8,
    kv_lora_rank=8,
    qk_nope_head_dim=4,
    qk_rope_head_dim=4,
    v_head_dim=4,
    hca_sliding_window=4,
    compress_ratios=(4, 0),
    output_group_count=2,
    output_lora_rank=4,
    index_n_heads=4,
    index_head_dim=8,
    index_topk=2,
    num_experts=8,
    num_experts_per_tok=2,
    expert_intermediate_size=16,
    latent_size=8,
    n_shared_experts=1,
    first_k_dense_replace=1,
    hc_sinkhorn_iters=3,
    logit_multimax=(15.625, 15.9375, 8.75, 0.3671875, -0.1337890625, 0.279296875, -0.09765625, -0.0301513671875),
)
TOKENS = 9


@pytest.fixture(scope="module")
def tiny_args() -> Ernie55Args:
    return dataclasses.replace(Ernie55Args.from_metadata(METADATA), **TINY)


def fill(module: torch.nn.Module, seed: int = 1) -> None:
    """Give every parameter a defined value: a block allocates it uninitialized (the file always supplies it)."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            scale = 1.0 / math.sqrt(max(parameter.shape[-1], 1))
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * scale)


def expert_of(args: Ernie55Args, seed: int = 7):
    """A stand-in for the expert tier: one id -> its three projections, drawn on the spot (the block streams them)."""
    generator = torch.Generator().manual_seed(seed)
    ff, latent = args.expert_intermediate_size, args.latent_size

    def load(expert: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        draw = lambda out, inn: torch.randn(out, inn, generator=generator) / math.sqrt(inn)  # noqa: E731
        return draw(ff, latent), draw(ff, latent), draw(latent, ff)

    return load


def build(args: Ernie55Args, layer_id: int) -> Ernie55Block:
    block = Ernie55Block(args, layer_id)
    fill(block, seed=layer_id + 1)
    return block


# ============================================================================================ contract
def _declared(args: Ernie55Args) -> dict[str, tuple[str, ...]]:
    """The loader's own state-dict contract for this geometry: ``tensor_specs`` dims the map, ``state_dict_keys`` names it."""
    specs = tensor_specs(args, vocab_size=64)
    index = {
        name: GgufTensorInfo(name, "shard.gguf", 0, 0, GGMLQuantizationType.F32, tuple(dims))
        for name, (dims, _bucket) in specs.items()
    }
    return state_dict_keys(args, index)


def test_block_state_dict_is_the_tensor_map(tiny_args):
    """A block loads exactly the keys ``gguf.state_dict_keys`` declares for its layer, minus the routed banks.

    The routed banks are the one thing a block does not own (26 GiB dequantized, served from the expert
    tier), so they are the only declared keys it must not have.
    """
    declared = _declared(tiny_args)
    for layer_id in range(tiny_args.num_layers):
        want = {k for k in declared if k.startswith(f"model.layers.{layer_id}.") and ".ffn.experts." not in k}
        got = {f"model.layers.{layer_id}.{k}" for k in Ernie55Block(tiny_args, layer_id).state_dict()}
        assert got == want


def test_the_head_state_dict_is_its_map_entries(tiny_args):
    head = Ernie55Head(tiny_args, vocab_size=64)
    assert set(head.state_dict()) == {
        "hc_head_fn.weight",
        "hc_head_base.weight",
        "hc_head_scale.weight",
        "norm.weight",
        "lm_head.weight",
    }
    assert tuple(head.hc_head_fn.weight.shape) == (tiny_args.hc_mult, tiny_args.hc_mult * tiny_args.hidden_size)


def test_each_layer_kind_builds_its_own_backend(tiny_args):
    hca = Ernie55Block(tiny_args, 0)
    dsa = Ernie55Block(tiny_args, 1)
    assert isinstance(hca.attn, HcaAttention) and not hasattr(hca.attn, "indexer")
    assert isinstance(dsa.attn, DsaAttention)
    assert isinstance(hca.ffn, DenseMlp) and isinstance(dsa.ffn, SparseMoE)
    # the grouped output: 8 groups of 1024 at the release's geometry, groups x o_lora here
    assert tuple(hca.attn.wo_a.weight.shape) == (
        tiny_args.output_group_count * tiny_args.output_lora_rank,
        tiny_args.hidden_size,
    )


# ============================================================================================ forward
def test_both_kinds_run_and_the_sink_only_grows_the_denominator(tiny_args):
    pos = torch.arange(TOKENS)
    streams = torch.randn(TOKENS, tiny_args.hc_mult, tiny_args.hidden_size) * 0.1
    for layer_id in range(tiny_args.num_layers):
        block = build(tiny_args, layer_id)
        trace: dict = {}
        with torch.no_grad():
            out = block(streams.clone(), pos, expert_of=expert_of(tiny_args), trace=trace)
        assert out.shape == streams.shape and torch.isfinite(out).all()
        assert all(torch.isfinite(v).all() for v in trace.values() if isinstance(v, torch.Tensor))
        # one compressed row per completed block, a partial block leaves none (SPEC 3-3)
        if isinstance(block.attn, HcaAttention):
            blocks = TOKENS // tiny_args.compress_ratios[layer_id]
            assert trace["hca_comp"].shape == (blocks, tiny_args.kv_lora_rank)
            # the window is [max(0, t+1-4) .. t]: never wider than the window itself
            assert trace["hca_kv_row"].shape == (TOKENS, tiny_args.kv_lora_rank)
        if "hca_psum" in trace:
            psum = trace["hca_psum"]
            assert bool((psum < 1.0).all()) and bool((psum > 0.0).all())


def test_a_moe_layer_refuses_to_run_without_its_experts(tiny_args):
    block = build(tiny_args, 1)
    with pytest.raises(ValueError, match="not block parameters"):
        block(torch.randn(TOKENS, tiny_args.hc_mult, tiny_args.hidden_size) * 0.1, torch.arange(TOKENS))


def test_the_mhc_combination_is_column_normalized(tiny_args):
    """Sinkhorn leaves every column summing to one (eps aside), and the combination is [in, out]."""
    block = build(tiny_args, 0)
    trace: dict = {}
    with torch.no_grad():
        block(torch.randn(TOKENS, tiny_args.hc_mult, tiny_args.hidden_size) * 0.1, torch.arange(TOKENS), trace=trace)
    comb = trace["hc_attn_comb"]
    assert comb.shape == (TOKENS, tiny_args.hc_mult, tiny_args.hc_mult)
    assert (comb.sum(-2) - 1.0).abs().max() < 1e-5  # sum over the input stream: the column
    pre = trace["hc_attn_pre"]
    assert bool((pre > 0).all()) and bool((pre <= 1 + 1e-6).all())  # sigmoid + hc_eps, never zero


def test_the_router_breaks_ties_to_the_lower_id(tiny_args):
    """Equal scores keep the lower expert ids: the ranking is a stable descending sort (SPEC 3-11)."""
    block = build(tiny_args, 1)
    moe = block.ffn
    with torch.no_grad():
        moe.gate.weight.zero_()
        moe.gate.bias.zero_()
    x = torch.randn(3, tiny_args.hidden_size)
    trace: dict = {}
    moe.route(x, trace)
    expected = torch.arange(tiny_args.num_experts_per_tok).expand(3, -1)
    assert torch.equal(trace["moe_ids"], expected)
    # the ranking bias never multiplies a weight: the weights are the biased-out scores, renormalized
    equal_scores = torch.full_like(trace["moe_w"], 1.0 / tiny_args.num_experts_per_tok)
    assert torch.allclose(trace["moe_w"], equal_scores * moe.expert_scale.weight[: tiny_args.num_experts_per_tok])


def test_the_indexer_excludes_the_window_and_caps_at_top_k(tiny_args):
    """Candidates are the rows older than the window; the window itself is merged afterwards (SPEC 3-14)."""
    block = build(tiny_args, 1)
    pos = torch.arange(TOKENS)
    trace: dict = {}
    with torch.no_grad():
        block(torch.randn(TOKENS, tiny_args.hc_mult, tiny_args.hidden_size) * 0.1, pos,
              expert_of=expert_of(tiny_args), trace=trace)
    selected = trace["dsa_sel"]
    window, topk = tiny_args.hca_sliding_window, tiny_args.index_topk
    for t, rows in enumerate(selected):
        candidates = max(t + 1 - window, 0)
        assert len(rows) == min(candidates, topk)
        if len(rows):
            assert int(rows.max()) < candidates  # every selected row is outside the window
            assert torch.equal(rows, rows.sort().values)  # and the selection is ordered


# ============================================================================================ head
def test_multimax_is_the_documented_map_and_stays_monotone_for_serving(tiny_args):
    ranges = torch.tensor(tiny_args.logit_multimax[:4])
    factors = torch.tensor(tiny_args.logit_multimax[4:])
    x = torch.linspace(-10.0, 30.0, 4001)
    got = multimax(x, ranges, factors)
    manual = (
        x
        + factors[0] * torch.relu(ranges[0] - x)
        + factors[1] * torch.relu(x - ranges[1])
        + factors[2] * torch.relu(ranges[2] - x).square()
        + factors[3] * torch.relu(x - ranges[3]).square()
    )
    assert torch.equal(got, manual)
    # the served parameters' slope turns negative only around x = 21.6 (SPEC 4a), so argmax below it is safe
    slope = got.diff() / x.diff()
    assert bool((slope[x[:-1] < 20.5] > 0).all())


def test_the_head_uses_the_other_rms_denominator(tiny_args):
    """``rsqrt(mean + eps)`` on the streams, not the mixers' ``1/(sqrt(mean) + eps)`` (SPEC 3-7)."""
    head = Ernie55Head(tiny_args, vocab_size=64)
    fill(head, seed=3)
    streams = torch.randn(TOKENS, tiny_args.hc_mult, tiny_args.hidden_size) * 0.5
    flat = streams.reshape(TOKENS, -1)
    mixes = (flat @ head.hc_head_fn.weight.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + tiny_args.hc_eps)
    pre = torch.sigmoid(mixes * head.hc_head_scale.weight[0] + head.hc_head_base.weight) + tiny_args.hc_eps
    expected = (pre.unsqueeze(-1) * streams).sum(1).to(torch.bfloat16).to(torch.float32)
    assert torch.equal(head.mix_streams(streams), expected)
    # the two denominators are not interchangeable: at a small state scale the eps dominates one of them
    quiet = flat * 1e-6
    factor_inside = torch.rsqrt(quiet.square().mean(-1, keepdim=True) + tiny_args.hc_eps)
    factor_outside = 1.0 / (quiet.square().mean(-1, keepdim=True).sqrt() + tiny_args.hc_eps)
    assert (factor_outside - factor_inside).abs().max() > 1e3 * factor_inside.abs().max() * 1e-3


def test_rms_norm_keeps_eps_inside_the_root(tiny_args):
    x = torch.randn(4, 8) * 1e-4
    w = torch.ones(8)
    got = rms_norm(x, w, tiny_args.norm_eps)
    assert torch.allclose(got, x * torch.rsqrt(x.square().mean(-1, keepdim=True) + tiny_args.norm_eps))
    assert not torch.allclose(got * x.square().mean(-1, keepdim=True).sqrt(), x)  # the eps matters at this scale


def test_the_layers_shapes_follow_the_map(tiny_args):
    """Every parameter's shape is the declared tensor's ggml dims reversed: the loader loads it without renaming or reshaping."""
    specs = tensor_specs(tiny_args, vocab_size=64)
    declared = _declared(tiny_args)
    checked = 0
    for layer_id in range(tiny_args.num_layers):
        block = Ernie55Block(tiny_args, layer_id)
        for key, tensor in block.state_dict().items():
            sources = declared.get(f"model.layers.{layer_id}.{key}")
            if sources is None:
                continue  # a rope table the block derives from the config, not a weight
            if len(sources) > 1:
                continue  # the fused kv_b pair: [heads * (nope + v), kv_lora] (gguf's own layout test covers it)
            assert tuple(tensor.shape) == tuple(reversed(specs[sources[0]][0])), (key, tensor.shape, specs[sources[0]])
            checked += 1
    assert checked >= 50

# ============================================================================================ streams
def test_the_streams_are_read_in_their_own_order(tiny_args):
    """mHC's mixers read streams 0..3 positionally: swapping two streams is not an identity (a control).

    The per-layer parity harness enters every layer with the embedding broadcast to four *identical*
    streams, which hides a mixer that summed them or read the wrong index; `--stack 0,1` fixes that on real
    weights, and this pins the same property on the tiny geometry.
    """
    streams = torch.randn(TOKENS, tiny_args.hc_mult, tiny_args.hidden_size) * 0.1
    pos = torch.arange(TOKENS)
    block = build(tiny_args, 0)
    swapped = streams[:, [1, 0, 2, 3]].clone()  # contiguous: the mixer reads it as one flat vector
    with torch.no_grad():
        once = block(streams.clone(), pos)
        twice = block(swapped, pos)
    moved = float((once - twice[:, [1, 0, 2, 3]]).abs().max())
    assert moved > 1e-3 * float(once.abs().max()), moved


def test_a_two_layer_stack_carries_the_streams(tiny_args):
    """Layer 0's four streams are layer 1's input, and the order still matters two layers down (B4)."""
    streams = torch.randn(TOKENS, tiny_args.hc_mult, tiny_args.hidden_size) * 0.1
    pos = torch.arange(TOKENS)
    first, second = build(tiny_args, 0), build(tiny_args, 1)
    # a fresh `expert_of` per forward: the lookup draws its weights from the generator it is given, so a
    # shared one would hand the two runs different experts
    with torch.no_grad():
        plain = second(first(streams.clone(), pos), pos, expert_of=expert_of(tiny_args))
        swapped = second(first(streams[:, [1, 0, 2, 3]].clone(), pos), pos, expert_of=expert_of(tiny_args))
    assert plain.shape == streams.shape and torch.isfinite(plain).all()
    assert float((plain - swapped).abs().max()) > 1e-3 * float(plain.abs().max())
    # and feeding the stack is the same as running the two blocks one after the other
    with torch.no_grad():
        again = second(first(streams.clone(), pos), pos, expert_of=expert_of(tiny_args))
    assert torch.equal(plain, again)
