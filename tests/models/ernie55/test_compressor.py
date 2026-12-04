"""ERNIE 5.5 Flash (``ernie5_5``): the HCA compressor's 128-token boundary, pooled on known values.

``layer_parity.py`` diffs the fork's compressor against the CPU reference on the real GGUF, but both
were written from the same reading of SPEC §2.3, so a shared misreading would pass it. These tests
pin the four semantics on values whose answer is computable by hand -- one row per **whole** block,
a per-channel softmax over the block's slots with the APE inside it at slot ``p % block``, and the
row rotated at the block's **start** -- plus the two traps around them: the bf16 re-round before the
rotation, and the fact that this path owns the whole sequence (a chunk taken mid-sequence needs the
compressor's state ring, PLAN.md W1, and is refused rather than guessed).

A reduced geometry: a 4-token block, an 8-wide latent, 4 rope dims. The compressor's two projections
are replaced by a pass-through (``st_kv = x[:, :8]``) and by zeros (``st_sc = ape[p % 4]``), so the
pooled row is a function of the APE alone and the expected weights are closed-form.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest
import torch

from freetoken.models.ernie55 import Ernie55Args
from freetoken.models.ernie55.model import HcaAttention, inv_freq_yarn, rope_gptj

FIXTURES = Path(__file__).parent / "fixtures"
METADATA = json.loads((FIXTURES / "config-gguf-q3km.json").read_text())

BLOCK = 4  # the compressor's block length here (128 at the release's geometry)
LATENT = 8
ROPE = 4
NOPE = LATENT - ROPE

TINY = dict(
    num_layers=2,
    hidden_size=16,
    dense_intermediate_size=24,
    num_heads=4,
    q_lora_rank=8,
    kv_lora_rank=LATENT,
    qk_nope_head_dim=ROPE,
    qk_rope_head_dim=ROPE,
    v_head_dim=ROPE,
    hca_sliding_window=BLOCK,
    compress_ratios=(BLOCK, 0),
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
)


@pytest.fixture(scope="module")
def tiny_args() -> Ernie55Args:
    return dataclasses.replace(Ernie55Args.from_metadata(METADATA), **TINY)


@pytest.fixture(scope="module")
def inv(tiny_args: Ernie55Args) -> torch.Tensor:
    """The HCA layer's YaRN map, the same table ``Ernie55Block`` registers (§2.3, §3-2)."""
    return inv_freq_yarn(
        ROPE,
        tiny_args.compress_rope_theta,
        tiny_args.rope_factor,
        tiny_args.rope_original_context,
        tiny_args.rope_beta_fast,
        tiny_args.rope_beta_slow,
    )


def controlled(tiny_args: Ernie55Args, peaks: tuple[float, ...] = (0.7, 0.1, 0.05, 0.9)) -> HcaAttention:
    """An HCA layer whose pooled row is decided by ``peaks``: slot ``d`` owns channel ``d`` at weight ``peaks[d]``."""
    attn = HcaAttention(tiny_args, blocks=BLOCK)
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for parameter in attn.parameters():  # a layer allocates its weights uninitialized (the file supplies them)
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
        attn.compressor.wkv.weight.zero_()
        attn.compressor.wkv.weight[:, :LATENT] = torch.eye(LATENT)  # st_kv = x[:, :8]
        attn.compressor.wgate.weight.zero_()  # st_sc = ape[p % 4]
        attn.compressor.ape.weight.zero_()
        for slot, peak in enumerate(peaks):
            # the block's other slots carry logit 0, so the winner's weight is e^a / (e^a + block - 1)
            attn.compressor.ape.weight[slot, slot] = math.log((BLOCK - 1) * peak / (1.0 - peak))
        attn.compressor.norm.weight.fill_(1.0)  # the RMSNorm is one scalar: the row keeps the pool's direction
    return attn


def states(tokens: int, tail: bool = False) -> torch.Tensor:
    """Hidden states whose first ``LATENT`` columns are one-hot per slot, so channel ``d`` carries slot ``d``'s value."""
    x = torch.zeros(tokens, 16)
    ramp = torch.linspace(-0.5, 0.5, 16 - NOPE)
    for slot in range(tokens):
        x[slot, slot % LATENT] = 1.0
        if tail:  # a nonzero rope half (channels 4..7), so a rotation test is not comparing zeros
            x[slot, NOPE:] = ramp * (slot + 1) / tokens
    return x


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.dot(a.detach(), b.detach()) / (a.norm().detach() * b.norm().detach()))


# ======================================================================================= row count
@pytest.mark.parametrize("tokens,rows", [(1, 0), (3, 0), (4, 1), (7, 1), (8, 2), (9, 2), (12, 3)])
def test_one_row_per_whole_block_and_a_partial_block_leaves_none(tiny_args, inv, tokens, rows):
    """A row is written at ``(p+1) % 4 == 0`` and only then; the tail block is window-only (§3-3)."""
    attn = controlled(tiny_args)
    got = attn.compress(states(tokens), torch.arange(tokens), inv)
    assert got.shape == (rows, LATENT)


def test_a_row_covers_only_its_own_block(tiny_args, inv):
    """Each row is a function of its block alone: later tokens cannot change it, earlier ones cannot either."""
    attn = controlled(tiny_args)
    x = states(12) + torch.randn(12, 16) * 0.01
    pos = torch.arange(12)
    rows = attn.compress(x, pos, inv)

    later = x.clone()
    later[BLOCK:] += 5.0
    rows_later = attn.compress(later, pos, inv)
    assert torch.equal(rows[0], rows_later[0])  # block 0 is closed
    assert not torch.equal(rows[1], rows_later[1])  # while block 1 was rewritten

    earlier = x.clone()
    earlier[:BLOCK] -= 3.0
    rows_earlier = attn.compress(earlier, pos, inv)
    assert torch.equal(rows[1], rows_earlier[1])
    assert torch.equal(rows[2], rows_earlier[2])
    assert not torch.equal(rows[0], rows_earlier[0])


# ======================================================================================= pooling
def test_the_pool_is_a_per_channel_softmax_over_the_block_with_the_ape_inside_it(tiny_args, inv):
    """Channel ``d`` of the row is ``sum_slots softmax_slots(ape[:, d]) * st_kv[slot, d]``, not a mean."""
    peaks = (0.98, 0.02, 0.01, 0.99)
    attn = controlled(tiny_args, peaks)
    row = attn.compress(states(BLOCK), torch.arange(BLOCK), inv)[0]

    expected = torch.tensor(peaks)  # slot d is the only nonzero value on channel d, so the pool is p_d itself
    assert cos(row[:NOPE], expected) > 0.9999
    # the wrong pool this rules out: a mean (0.25 on every channel and the same direction, but not this one)
    mean = torch.full((NOPE,), 1.0 / BLOCK)
    assert cos(row[:NOPE], mean) < 0.99
    # the weights really are the APE's softmax, taken per channel: channel d peaks at slot d with p_d
    for d, peak in enumerate(peaks):
        weights = torch.softmax(attn.compressor.ape.weight[:, d], dim=0)
        assert abs(float(weights[d].detach()) - peak) < 1e-6
        assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-6)


def test_the_ape_slot_is_the_absolute_position_modulo_the_block(tiny_args, inv):
    """A chunk starting on a later boundary pools the same slots in the same order (§3-4)."""
    attn = controlled(tiny_args)
    x = states(BLOCK, tail=True)
    at_0 = attn.compress(x, torch.arange(0, BLOCK), inv)[0]
    at_4 = attn.compress(x, torch.arange(4, 2 * BLOCK), inv)[0]
    # the same APE slots 0..3, so the same pooled content ...
    assert torch.equal(at_0[:NOPE], at_4[:NOPE])
    # ... while the rotation is absolute, at the block's start: 0 leaves the tail alone, 4 rotates it
    assert torch.equal(at_0[NOPE:].unsqueeze(0), rope_gptj(at_0[NOPE:].unsqueeze(0), torch.tensor([0]), inv))
    expected = rope_gptj(at_0[NOPE:].unsqueeze(0), torch.tensor([4]), inv).squeeze(0)
    assert torch.allclose(at_4[NOPE:], expected, atol=1e-7)
    assert not torch.allclose(at_4[NOPE:], at_0[NOPE:], atol=1e-3)


def test_a_chunk_may_start_mid_block_and_pools_the_next_complete_one(tiny_args, inv):
    """Positions 2..9 contain block ``4..7`` whole: exactly one row, pooled from slots 0..3, rotated at 4."""
    attn = controlled(tiny_args)
    block_states = states(BLOCK, tail=True)
    x = torch.zeros(2 + BLOCK + 2, 16)
    x[2 : 2 + BLOCK] = block_states  # rows 2..5 are the block at absolute positions 4..7
    mid = attn.compress(x, torch.arange(2, 2 + x.shape[0]), inv)
    assert mid.shape == (1, LATENT)
    whole = attn.compress(block_states, torch.arange(0, BLOCK), inv)[0]
    assert torch.equal(mid[0, :NOPE], whole[:NOPE])
    expected = rope_gptj(whole[NOPE:].unsqueeze(0), torch.tensor([4]), inv).squeeze(0)
    assert torch.allclose(mid[0, NOPE:], expected, atol=1e-7)
    # the partial blocks at both ends leave nothing: positions 8..9 and 2..3 pool no row of their own
    assert mid.shape[0] == 1


# ======================================================================================= rounding
def test_the_pooled_row_is_re_rounded_through_bf16_before_the_rotation(tiny_args, inv):
    """SPEC trap 4: ``q_in = comp.to(bf16).float()``, then the rotation -- every nope value is a bf16."""
    attn = controlled(tiny_args)
    row = attn.compress(states(BLOCK), torch.arange(BLOCK), inv)[0]
    nope = row[:NOPE]
    assert torch.equal(nope.to(torch.bfloat16).to(torch.float32), nope)
    # the fp32 pool is not a bf16 to begin with, so the re-round is a real cut
    pooled = torch.tensor((0.7, 0.1, 0.05, 0.9))
    raw = pooled / (pooled.square().sum() / LATENT).sqrt()  # the RMS is over the row's LATENT channels
    assert not torch.equal(raw, raw.to(torch.bfloat16).to(torch.float32))
    assert torch.allclose(nope, raw.to(torch.bfloat16).to(torch.float32), atol=1e-7)


# ======================================================================================= the trap
def test_the_whole_sequence_path_refuses_a_chunk_taken_mid_sequence(tiny_args, inv):
    """The visible rows are counted from position 0, so an offset sequence is refused, not mis-rotated (W1)."""
    attn = controlled(tiny_args)
    x = states(8)
    with pytest.raises(ValueError, match="whole sequence"):
        attn(x, torch.arange(4, 12), inv)
    assert attn(x, torch.arange(8), inv).shape == (8, 16)  # the 0-based path still runs
