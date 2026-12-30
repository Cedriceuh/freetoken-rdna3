"""The matrix-core kernels of a prompt (gdn_delta, prompt_attention) and of the vision tower (packed_gemm, vit_packed), against
fp64."""

from __future__ import annotations

import random

import pytest
import torch
import torch.nn.functional as F

from freetoken.kernel import packed_gemm

pytestmark = pytest.mark.skipif(not packed_gemm.available(), reason="needs a gfx11 GPU")
BF = torch.bfloat16


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _rand(*shape, scale=1.0, dtype=BF):
    return (torch.randn(*shape, device="cuda") * scale).to(dtype)


def _error(got, want):
    return ((got.double() - want).norm() / want.norm()).item()


def _starts(lengths, dtype):
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=dtype, device="cuda")


@pytest.mark.parametrize("lengths", [[1], [37], [64], [150, 64, 1, 300], [128, 65]])
@pytest.mark.parametrize("hk, hv", [(16, 32), (9, 18)])
def test_delta_rule(lengths, hk, hv):
    from freetoken.kernel.gdn_delta import delta_rule, legs

    total, n, d = sum(lengths), len(lengths), 128
    unit = lambda x: (x / x.norm(dim=-1, keepdim=True)).to(BF)  # noqa: E731
    base = torch.randn(1, hk, d, device="cuda")
    q, k = (unit(torch.randn(total, hk, d, device="cuda") + base) for _ in range(2))
    v, beta = _rand(total, hv, d), torch.rand(total, hv, device="cuda").to(BF).float()
    decay = -torch.rand(total, hv, device="cuda") * torch.logspace(-3, 0.5, hv, device="cuda")
    starts = _starts(lengths, torch.int64)
    g = torch.cat([part.cumsum(0) for a, m in zip(starts.tolist(), lengths) for part in decay[a : a + m].split(64)])
    slots = torch.randperm(n + 2)[:n].int().cuda()
    state = _rand(n + 2, hv, d, d, scale=0.02, dtype=torch.float32)
    got_state = state.clone()
    out, kept = delta_rule(q, k, v, g, beta, got_state, slots, starts, d**-0.5)
    assert kept == []

    # stopping where a state is asked for changes nothing, and gives the state of the tokens before
    spans, cuts = list(zip(starts.tolist(), starts.tolist()[1:])), {i: [(m // 64, 2 * i), (m // 128, 2 * i + 1)] for i, m in enumerate(lengths) if i % 2 == 0}
    again = state.clone()
    same, kept = delta_rule(q, k, v, g, beta, again, slots, starts, d**-0.5, legs(spans, cuts, q.device))
    assert torch.equal(same, out) and torch.equal(again, got_state) and sorted(e for e, _ in kept) == sorted(e for c in cuts.values() for _, e in c)
    for entry, saved in kept:
        i = entry // 2
        a, m = spans[i][0], 64 * dict((e, c) for c, e in cuts[i])[entry]
        part = state.clone()
        if m:
            delta_rule(q[a : a + m], k[a : a + m], v[a : a + m], g[a : a + m], beta[a : a + m], part, slots[i : i + 1],
                       torch.tensor([0, m], device="cuda"), d**-0.5)
        assert torch.equal(saved, part[slots[i].item()])

    q, k, want, want_state = q.double().repeat_interleave(hv // hk, 1), k.double().repeat_interleave(hv // hk, 1), [], state.double()
    for slot, a, m in zip(slots.tolist(), starts.tolist(), lengths):
        s = want_state[slot]  # [heads, value, key]
        for t in range(a, a + m):
            s = s * decay[t].double().exp()[:, None, None]
            step = beta[t].double()[:, None] * (v[t].double() - torch.einsum("hvk,hk->hv", s, k[t]))
            s = s + step[:, :, None] * k[t][:, None, :]
            want.append(torch.einsum("hvk,hk->hv", s, q[t]) * d**-0.5)
        want_state[slot] = s
    assert _error(out, torch.stack(want)) < 9e-3
    assert _error(got_state, want_state) < 6e-3
    idle = [i for i in range(n + 2) if i not in slots.tolist()]
    assert torch.equal(got_state[idle], state[idle])


@pytest.mark.parametrize("lengths", [[1], [16], [17, 5, 64], [150, 700, 33]])
def test_prompt_attention(lengths):
    from freetoken.kernel.prompt_attention import pick_rows, prompt_attention

    total, h, hk, d = sum(lengths), 16, 4, 256
    rows = _rand(total, (2 * h + 2 * hk) * d, scale=1.7)
    y, k, v = rows.split([2 * h * d, hk * d, hk * d], 1)
    y, k, v = y.view(total, h, 2 * d), k.view(total, hk, d), v.view(total, hk, d)
    q_scale, k_scale = (1 + torch.rand(d, device="cuda") * 0.6 - 0.3 for _ in range(2))
    angle = torch.rand(total, 32, device="cuda") * 6.28
    rope, starts = torch.cat((angle.cos(), angle.sin()), 1), _starts(lengths, torch.int32)
    out, keys = prompt_attention(y, k, v, q_scale, k_scale, 1e-6, rope, starts, lengths)

    def turn(x, scale):
        x = x.double()
        x = x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt() * scale.double()
        (a, b), (c, s) = x[..., :64].chunk(2, -1), rope.double()[:, None].chunk(2, -1)
        return torch.cat((a * c - b * s, b * c + a * s, x[..., 64:]), -1)

    q, turned = turn(y[..., :d], q_scale), turn(k, k_scale)
    want = []
    for a, m in zip(starts.tolist(), lengths):
        scores = torch.einsum("qhd,khd->hqk", q[a : a + m], turned[a : a + m].repeat_interleave(4, 1)) / 16
        scores.masked_fill_(torch.ones(m, m, device="cuda", dtype=torch.bool).triu(1), -torch.inf)
        want.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), v[a : a + m].double().repeat_interleave(4, 1)))
    want = (torch.cat(want) * y[..., d:].double().sigmoid()).flatten(1)
    assert _error(out, want) < 5e-3
    assert _error(keys, turned.flatten(1)) < 3e-3

    wanted = sorted({random.Random(total).randrange(total) for _ in range(40)} | {b - 1 for b in starts.tolist()[1:]}, key=lambda r: r * 7919 % 101)
    picked = pick_rows(wanted, lengths, torch.device("cuda"))
    some, _ = prompt_attention(y[picked.rows], k, v, q_scale, k_scale, 1e-6, rope, starts, lengths, picked)
    assert torch.equal(some[picked.where], out[wanted])  # a row's bits do not depend on the rows asked for


def test_packing_is_a_permutation():
    x = _rand(37, 64)
    packed = packed_gemm.pack(x)
    assert packed.shape == (48, 64)
    assert torch.equal(packed_gemm.unpack(packed)[:37], x) and not packed_gemm.unpack(packed)[37:].any()


@pytest.mark.parametrize("width", [1024, 1152])
@pytest.mark.parametrize("rows", [1, 16, 130, 325])
def test_fold_adds_and_norms(rows, width):
    h, x = _rand(rows, width), _rand(rows, width, scale=3.0)
    weight, bias = _rand(width), _rand(width, scale=0.2)
    total = x + h
    want = F.layer_norm(total.double(), (width,), weight.double(), bias.double(), 1e-6)
    alone = packed_gemm.fold(None, total, weight, bias, 1e-6)
    out = packed_gemm.fold(h, x, weight, bias, 1e-6)
    assert torch.equal(x, total)  # the sum torch rounds
    assert torch.equal(packed_gemm.unpack(out)[:rows], packed_gemm.unpack(alone)[:rows])
    assert _error(packed_gemm.unpack(out)[:rows], want) < 2.5e-3


@pytest.mark.parametrize("rows", [1, 16, 130, 325])
@pytest.mark.parametrize("gelu", [False, True])
def test_product_with_its_activation(rows, gelu):
    x, w, bias = _rand(rows, 256), _rand(208, 256, scale=0.1), _rand(208)
    want = x.double() @ w.double().T + bias.double()
    if gelu:
        want = F.gelu(want, approximate="tanh")
    got = packed_gemm.product(packed_gemm.pack(x), packed_gemm.pack(w), bias, rows, gelu=gelu)
    assert got.shape == want.shape and _error(got, want) < 2.5e-3


@pytest.mark.parametrize("dim", [64, 72])
@pytest.mark.parametrize("lengths", [[1], [16], [324], [324, 280, 7, 16, 320]])
def test_vision_attention_stays_in_its_image(lengths, dim):
    from freetoken.kernel.vit_packed import attention, output_order

    total, heads, width = sum(lengths), 16, 16 * dim
    x, w, bias = _rand(total, width), _rand(3 * width, width, scale=0.05), _rand(3 * width, scale=0.2)
    angle, order = torch.rand(total, dim // 2, device="cuda") * 6.28, output_order(heads, dim).cuda()
    rope = torch.cat((angle.cos(), angle.sin()), 1)
    got = packed_gemm.unpack(attention(packed_gemm.pack(x), packed_gemm.pack(w[order]), bias[order], rope, lengths))[:total]

    q, k, v = (x.double() @ w.double().T + bias.double()).view(total, 3, heads, dim).unbind(1)
    c, s = rope.double()[:, None].chunk(2, -1)
    q, k = (torch.cat((a * c - b * s, b * c + a * s), -1) for a, b in (t.chunk(2, -1) for t in (q, k)))
    want, lo = [], 0
    for n in lengths:
        scores = torch.einsum("qhd,khd->hqk", q[lo : lo + n], k[lo : lo + n]) / dim**0.5
        want.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), v[lo : lo + n]).flatten(1))
        lo += n
    assert _error(got, torch.cat(want)) < 6e-3
