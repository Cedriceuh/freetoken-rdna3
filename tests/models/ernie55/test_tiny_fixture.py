"""ERNIE 5.5 Flash (``ernie5_5``): the tiny fixture, against the CPU reference's logits.

`fixtures/tiny/` holds a three-layer model (HCA + dense MLP, HCA + latent MoE, MLA-DSA + latent MoE) at a
16-wide hidden, a 4-token compressor block, 8 experts top-2 and a 64-token vocabulary, with six tokens so
one block completes and the trailing partial one does not. Its golden logits were produced by the **CPU
reference** (`work/ernie55/ref/model.py`, the second implementation cross-checked against Strata's fp32
oracle), so this file compares the fork against an independent implementation — and it runs in a second,
with no ``/mnt`` mount: the loop's fast gate for every later kernel.

The two controls are the point of a fixture: each switches off the feature it names and asserts the logits
move far beyond the tolerance, so a fixture that had stopped exercising mHC or MultiMax would fail. Measured
on this fixture (`work/ernie55/tools/fixture_controls.py`): the fork reproduces the reference's logits exactly
(max|d| 0.0 on logits up to 11.9); switching mHC for a plain residual moves them by 0.80 and changes the greedy
token (26 -> 47); dropping MultiMax moves them by 11.1.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch

from freetoken.models.ernie55 import Ernie55Args
from freetoken.models.ernie55 import model as em
from freetoken.models.ernie55.model import Ernie55Block, Ernie55Head
from freetoken.models.ernie55.sampling import greedy, should_stop

FIXTURES = Path(__file__).parent / "fixtures"
METADATA = json.loads((FIXTURES / "config-gguf-q3km.json").read_text())
TINY = json.loads((FIXTURES / "tiny" / "args.json").read_text())
# the fixture's logits are the reference's fp32 and the fork matched them bit for bit when it was generated;
# the tolerance only leaves room for another BLAS's reduction order
TOL = 1e-5


@pytest.fixture(scope="module")
def tiny():
    """``(args, blocks, head, weights, golden)``: the fork's modules loaded from the fixture's own state dict."""
    args = dataclasses.replace(Ernie55Args.from_metadata(METADATA), **TINY["overrides"])
    weights = torch.load(FIXTURES / "tiny" / "weights.pt", weights_only=True)
    golden = torch.load(FIXTURES / "tiny" / "golden.pt", weights_only=True)
    state = weights["state"]
    blocks = []
    for layer in range(args.num_layers):
        prefix = f"model.layers.{layer}."
        block = Ernie55Block(args, layer)
        block.load_state_dict({k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}, strict=True)
        block.eval()
        blocks.append(block)
    head = Ernie55Head(args, TINY["vocab"])
    head.load_state_dict(
        {
            "hc_head_fn.weight": state["model.hc_head_fn.weight"],
            "hc_head_base.weight": state["model.hc_head_base.weight"],
            "hc_head_scale.weight": state["model.hc_head_scale.weight"],
            "norm.weight": state["model.norm.weight"],
            "lm_head.weight": state["lm_head.weight"],
        },
        strict=True,
    )
    head.eval()
    return args, blocks, head, weights, golden


def logits(args, blocks, head, weights, ids) -> torch.Tensor:
    """The fixture's whole forward: embedding, every block in order (the routed experts from the fixture), the head."""
    streams = weights["state"]["model.embed_tokens.weight"][ids]
    streams = streams.unsqueeze(1).expand(ids.numel(), args.hc_mult, args.hidden_size).contiguous()
    pos = torch.arange(ids.numel())
    with torch.no_grad():
        for layer, block in enumerate(blocks):
            bank = weights["experts"].get(layer)
            load = (lambda e, bank=bank: (bank["w1"][e], bank["w3"][e], bank["w2"][e])) if bank is not None else None
            streams = block(streams, pos, expert_of=load)
        return head(streams)


def test_the_fork_reproduces_the_references_logits(tiny):
    args, blocks, head, weights, golden = tiny
    got = logits(args, blocks, head, weights, golden["ids"])
    assert got.shape == golden["logits"].shape
    worst = float((got - golden["logits"]).abs().max())
    assert worst <= TOL, worst


def test_switching_mhc_off_moves_the_logits(tiny, monkeypatch):
    """The Hy4-style control: with mHC replaced by a plain residual on stream 0, the logits must move.

    The fixture's four streams are equal only at the embedding, so this also shows the mixers are what turn
    them into four different ones (the checker that made mHC necessary in the first place).
    """

    def residual_pre(streams, fn, base, scale, *, mult, eps, iters, trace=None, prefix=""):
        post = torch.zeros(streams.shape[0], mult)
        post[:, 0] = 1.0
        mix = torch.eye(mult).expand(streams.shape[0], mult, mult).contiguous()
        return streams[:, 0], post, mix

    args, blocks, head, weights, golden = tiny
    expected = logits(args, blocks, head, weights, golden["ids"])
    monkeypatch.setattr(em, "mhc_pre", residual_pre)
    without = logits(args, blocks, head, weights, golden["ids"])
    moved = float((without - expected).abs().max())
    assert moved > 10 * TOL, moved  # measured 0.80, i.e. ~8e4 x the tolerance; the greedy token changes 26 -> 47


def test_switching_multimax_off_moves_the_logits(tiny, monkeypatch):
    """The other control: the head's MultiMax is not a no-op at this scale either."""
    args, blocks, head, weights, golden = tiny
    expected = logits(args, blocks, head, weights, golden["ids"])
    monkeypatch.setattr(em, "multimax", lambda x, ranges, factors: x)
    without = logits(args, blocks, head, weights, golden["ids"])
    moved = float((without - expected).abs().max())
    assert moved > 10 * TOL, moved  # measured 11.1, i.e. ~1e6 x the tolerance


def test_a_greedy_run_on_the_fixture_follows_the_head_and_stops(tiny):
    """The sampling path end to end: ids -> blocks -> head (MultiMax) -> greedy -> append, stopping on 2 or 8.

    The first token is checked against the *reference's* golden logits, so this is a generation, not just a loop;
    the rest only has to stay in the vocabulary (the fixture's weights are random, the reference is not run again).
    """
    args, blocks, head, weights, golden = tiny
    ids = golden["ids"].tolist()
    generated: list[int] = []
    for _ in range(4):
        served = logits(args, blocks, head, weights, torch.tensor(ids))  # the module-level helper
        token = greedy(served[-1])
        generated.append(token)
        if should_stop(token):
            break
        ids.append(token)
    assert generated[0] == int(golden["logits"][-1].argmax())
    assert all(0 <= token < TINY["vocab"] for token in generated)
    assert len(ids) == len(golden["ids"]) + len(generated) - (1 if should_stop(generated[-1]) else 0)
