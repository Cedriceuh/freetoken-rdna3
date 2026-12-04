"""ERNIE 5.5 Flash (``ernie5_5``): the sampling contract — MultiMax before the sampler, and the release's stop ids (W4).

The head applies MultiMax to the fp32 logits, and MultiMax's slope turns negative at x ~ 21.58, so the raw logits and
the served logits can disagree on the argmax (B5 measured raw 1218 vs MultiMax 2759 on the real weights). These tests
pin that the sampler only ever sees the head's output, the greedy pick follows it, the two stop ids end a turn, and
the reference sampler does what its temperature/top-k/top-p say.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from freetoken.models.ernie55 import Ernie55Args
from freetoken.models.ernie55 import model as em
from freetoken.models.ernie55.model import Ernie55Head, multimax
from freetoken.models.ernie55.sampling import BOS_ID, STOP_IDS, greedy, sample, sampler_input, should_stop

FIXTURES = Path(__file__).parent / "fixtures"
METADATA = json.loads((FIXTURES / "config-gguf-q3km.json").read_text())


@pytest.fixture(scope="module")
def args() -> Ernie55Args:
    return Ernie55Args.from_metadata(METADATA)


def test_multimax_can_change_the_greedy_token_and_the_sampler_follows_it(args):
    """A row whose raw maximum is past the turn-over: the head's argmax is not the raw one, and greedy uses the head's.

    The logits are shaped so the raw winner sits above 21.58 with a competitor just below: MultiMax compresses the
    tail hard enough to hand the win to the competitor, which is the B5 case in miniature.
    """
    ranges = torch.tensor(args.logit_multimax[:4])
    factors = torch.tensor(args.logit_multimax[4:])
    raw = torch.full((1, 8), 0.0)
    raw[0, 3] = 25.0  # above the turn-over
    raw[0, 5] = 20.0  # below it
    served = multimax(raw, ranges, factors)
    assert greedy(raw[0]) == 3
    assert greedy(served[0]) == 5, "MultiMax's tail correction hands the win to the lower raw logit"
    # and sampler_input *is* that path: the head's raw logits, MultiMaxed, not the raw tensor
    head = Ernie55Head(args, vocab_size=8)
    generator = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
    streams = torch.randn(1, args.hc_mult, args.hidden_size, generator=generator) * 0.5
    with torch.no_grad():
        logits = sampler_input(streams, head)
        plain = head.lm_head(em.rms_norm(head.mix_streams(streams), head.norm.weight, args.norm_eps)).float()
    assert torch.allclose(logits, multimax(plain, ranges, factors))
    assert not torch.allclose(logits, plain)


def test_the_release_stop_ids_end_a_turn():
    assert BOS_ID == 2
    assert STOP_IDS == {2, 8}
    assert should_stop(2) and should_stop(8)
    assert not should_stop(0) and not should_stop(9)


def test_temperature_zero_is_greedy_and_sampling_is_reproducible():
    logits = torch.tensor([0.0, 2.0, 1.0, -1.0])
    assert sample(logits, temperature=0.0) == 1
    assert sample(logits, temperature=0.0, top_p=0.1) == 1  # greedy ignores the filters
    draws = [sample(logits, temperature=1.0, generator=torch.Generator().manual_seed(5)) for _ in range(5)]
    assert draws == [sample(logits, temperature=1.0, generator=torch.Generator().manual_seed(5)) for _ in range(5)]
    # a top_k of 1 is greedy whatever the temperature
    assert sample(logits, temperature=5.0, top_k=1, generator=torch.Generator().manual_seed(1)) == 1


def test_top_p_keeps_the_shortest_prefix_and_top_k_the_largest():
    """Temperature 1, probabilities [0.6, 0.3, 0.1]: top_p 0.7 keeps the two largest, top_k 1 keeps the largest."""
    logits = torch.log(torch.tensor([0.6, 0.3, 0.1]))
    generator = torch.Generator().manual_seed(3)
    picks = {sample(logits, temperature=1.0, top_p=0.7, generator=generator) for _ in range(200)}
    assert picks <= {0, 1}, picks  # the 0.1 token is never drawn
    assert 0 in picks
    # distinct scores, top_k 1: the largest, whatever the temperature
    assert sample(torch.log(torch.tensor([0.45, 0.40, 0.15])), temperature=1.0, top_k=1,
                  generator=torch.Generator().manual_seed(2)) == 0
