"""ERNIE 5.5 Flash (``ernie5_5``): MultiMax through a sparse-logits gather.

MultiMax is elementwise, so it commutes with a gather: a sampler that keeps only the top-m logits can apply it to the
gathered values and get exactly the dense path's numbers -- which is what lets a sparse-logits sampler stay sparse
and still answer what the model's logits say.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from freetoken.models.ernie55 import Ernie55Args
from freetoken.models.ernie55.ops import multimax

FIXTURES = Path(__file__).parent / "fixtures"
METADATA = json.loads((FIXTURES / "config-gguf-q3km.json").read_text())


@pytest.fixture(scope="module")
def args() -> Ernie55Args:
    return Ernie55Args.from_metadata(METADATA)


def test_multimax_commutes_with_a_gather(args):
    """The sparse-logits path may gather first: ``multimax(gathered) == gathered(multimax)``, exactly."""
    torch.manual_seed(7)
    logits = torch.randn(4, 4096) * 8.0
    ranges = torch.tensor(args.logit_multimax[:4])
    factors = torch.tensor(args.logit_multimax[4:])
    dense = multimax(logits, ranges, factors)
    for top_m in (1, 8, 64, 512):
        order = logits.topk(top_m, dim=-1).indices
        gathered = torch.gather(logits, 1, order)
        assert torch.equal(multimax(gathered, ranges, factors), torch.gather(dense, 1, order))
    served = multimax(logits, ranges, factors)
    # a sparse gather must rank on the *served* logits: the served winner is not always in the raw top-8, because
    # MultiMax's tail correction reorders past the turn-over (B5's measured trap, here on random logits)
    served_order = served[0].topk(8).indices
    assert int(served_order[0]) == int(served[0].argmax())
    raw_order = logits[0].topk(8).indices
    assert int(raw_order[0]) != int(served[0].argmax())  # True on this seed: the raw winner lost the serve
