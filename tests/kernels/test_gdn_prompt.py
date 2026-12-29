"""FREETOKEN_GDN_PROMPT: a prompt's GatedDeltaNet front in two launches, against fp64 and the launches it replaces."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
BF, D, TAPS = torch.bfloat16, 128, 4


def _rand(*shape, seed, scale=1.0, dtype=BF):
    return (torch.randn(*shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed)) * scale).to(dtype)


def _bounds(lengths):
    starts = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int64, device="cuda")
    chunks = torch.tensor([(i, c) for i, n in enumerate(lengths) for c in range((n + 63) // 64)], dtype=torch.int32, device="cuda")
    return starts, chunks


@pytest.mark.parametrize("lengths", [[1], [2], [3], [150], [64, 1, 700, 2, 33], [5000]])
@pytest.mark.parametrize("hk, hv", [(9, 18), (7, 14)])
def test_conv_and_norms(lengths, hk, hv):
    from freetoken.kernel.triton.causal_conv1d_triton import causal_conv1d_varlen_rows
    from freetoken.kernel.triton.gdn_prompt import conv_qkv

    total, width, n = sum(lengths), (2 * hk + hv) * D, len(lengths)
    x = _rand(total, width + 64, seed=total)[:, :width]
    w = _rand(width, TAPS, seed=1, scale=0.5)
    states = _rand(n + 3, width, TAPS - 1, seed=2)
    starts, _ = _bounds(lengths)
    slots = torch.randperm(n + 3, generator=torch.Generator().manual_seed(n))[:n].int().cuda()
    warm = torch.tensor([i % 2 == 0 for i in range(n)], device="cuda")
    mine, theirs = states.clone(), states.clone()
    q, k, v = conv_qkv(x, w, mine, starts, slots, warm, max(lengths), hk, hv, D)
    old = causal_conv1d_varlen_rows(x, w, theirs, starts, slots, warm, torch.empty(total, width, dtype=BF, device="cuda"))
    assert torch.equal(mine, theirs)  # the states: copies of the last inputs

    want = []
    for i, (a, b) in enumerate(zip(starts.tolist(), starts.tolist()[1:])):
        left = states[slots[i]].T if warm[i] else torch.zeros(TAPS - 1, width, device="cuda")
        seen = torch.cat([left.double(), x[a:b].double()])
        want.append(sum(seen[j : j + b - a] * w[:, j].double() for j in range(TAPS)))
    want = torch.nn.functional.silu(torch.cat(want))
    error = lambda got, ref: ((got.double() - ref).norm() / ref.norm()).item()  # noqa: E731
    assert error(v[0].flatten(1), want[:, 2 * hk * D :]) < 1.05 * error(old[:, 2 * hk * D :], want[:, 2 * hk * D :]) < 1e-2
    heads = want[:, : 2 * hk * D].unflatten(1, (2 * hk, D))
    heads = heads / (heads.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()
    assert error(torch.cat([q[0], k[0]], 1), heads) < 5e-3


@pytest.mark.parametrize("lengths", [[1], [150], [64, 1, 700, 33], [5000]])
@pytest.mark.parametrize("heads", [18, 14, 27])
def test_gates(lengths, heads):
    from freetoken.kernel.triton.gdn_prompt import gates

    total = sum(lengths)
    logits = _rand(total, 100, seed=total, scale=4.0)
    logits[0, 0] = 40.0  # past the threshold where softplus is the identity
    a, b = logits[:, :heads], logits[:, 40 : 40 + heads]
    a_log, bias = _rand(heads, seed=1, dtype=torch.float32), _rand(heads, seed=2, dtype=torch.float32)
    starts, chunks = _bounds(lengths)
    g, beta = gates(a, b, a_log, bias, starts, chunks)
    decay = -a_log.double().exp() * torch.nn.functional.softplus(a.double() + bias.double())
    want = torch.cat([part.cumsum(0) for i, n in enumerate(lengths) for part in decay[starts[i] : starts[i] + n].split(64)])
    assert torch.allclose(g[0].double(), want, rtol=2e-6, atol=1e-6)
    assert torch.allclose(beta[0].double(), b.double().sigmoid(), rtol=4e-3, atol=1e-6)
    assert (beta[0] == beta[0].to(BF).float()).all()


@pytest.mark.parametrize("ratio, output_gate", [(2, "silu"), (3, "sigmoid")])
def test_layer_against_the_reference(monkeypatch, ratio, output_gate):
    """The layer's own test (prompts of several lengths, a decode step, a verify) with the fused front."""
    from freetoken.kernel.triton import gdn_prompt
    from freetoken.layers.linear_attn import gdn
    from tests.layers import test_gdn as T

    calls = []
    real = gdn_prompt.conv_qkv
    monkeypatch.setattr(gdn, "_GDN_PROMPT", True)
    monkeypatch.setattr(gdn_prompt, "conv_qkv", lambda *a: calls.append(1) or real(*a))
    T.test_prefill_decode_and_verify_match_reference(monkeypatch, ratio, output_gate)
    assert calls


def test_blocks_hand_over_the_whole_prompt(monkeypatch):
    """A prompt past FREETOKEN_GDN_PREFILL_BLOCK: the same rows and state as in one block."""
    from freetoken.layers.linear_attn import gdn
    from tests.layers import test_gdn as T

    monkeypatch.setattr(gdn, "_GDN_PROMPT", True)
    got = []
    for block in (4096, 256):
        monkeypatch.setattr(gdn, "_GDN_PREFILL_BLOCK", block)
        op, _ = T._make_layer(3, "sigmoid", seed=3)
        ctx = T._ctx(monkeypatch, 3)
        _, _, out = T._prefill(op, ctx, [1000, 700, 40], seed=5)
        got.append((out, ctx.linear_state_pool.recurrent_states.clone(), ctx.linear_state_pool.conv_states.clone()))
    for one, many in zip(*got):
        assert torch.equal(one, many)
