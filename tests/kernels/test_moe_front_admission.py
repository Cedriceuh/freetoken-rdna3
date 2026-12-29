"""FREETOKEN_MOE_FRONT_ADMIT (kernel/moe_front.py run with admit): the router's launch gives the picked experts their cache
slots exactly as the admission's own launch does after it (kernel/triton/ensure_copy.py), step after step."""

from __future__ import annotations

import pytest
import torch

from freetoken.utils.arch import get_rocm_gfx_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not (get_rocm_gfx_arch() or "").startswith("gfx11"),
                                reason="needs a gfx11 GPU")
E, LAYERS = 256, 3


def _state(slots: int):
    i32 = lambda n, v: torch.full((n,), v, dtype=torch.int32, device="cuda")
    i64 = lambda n: torch.zeros(n, dtype=torch.int64, device="cuda")
    return [i32(LAYERS * E, -1), i32(slots, -1), i64(slots), i64(1), i32(max(E, slots), 0), i32(max(E, slots), 0), i64(1)]


@pytest.mark.parametrize("slots", [100, 200, 300, 520, 700, 9000])  # 100: no stripes; 200 to 300: stripes of 1-3 slots
@pytest.mark.parametrize("M", [1, 3, 6, 17, 32])
@pytest.mark.parametrize("bonus", [0, 480])
def test_the_state_of_the_separate_admission(slots, M, bonus):
    from freetoken.kernel import moe_front
    from freetoken.kernel.triton import ensure_copy as ec
    from tests.kernels.test_moe_front import _operands

    if slots < 16 * M:
        pytest.skip("fewer slots than twice the routes")
    x, router, gu, dn, gw = _operands(512, slots + M)
    a, b = _state(slots), _state(slots)
    pair = torch.zeros(2, dtype=torch.int32, device="cuda")
    g = torch.Generator().manual_seed(M)
    missing, hits, old = 0, 0, ec._HIT_BONUS
    ec._HIT_BONUS = bonus
    try:
        for step in range(60):
            layer = step % LAYERS
            # rows drawn from a few directions, so that steps share experts
            rows = x[torch.randint(0, 5 if step % 4 else 32, (M,), generator=g).cuda()]
            if step % 5 == 0:
                rows = rows + torch.randn(M, 2048, generator=g).to(torch.bfloat16).cuda()
            shared, gate, weights, ids = moe_front.run(rows, router, gu, dn, gw, True)
            want = ids.clone().view(-1)
            ec.ensure_copy(want, a[0], a[1], a[2], a[3], a[4], a[5], a[6], layer * E, None, pair)
            got = moe_front.run(rows, router, gu, dn, gw, True, (*b, layer * E, bonus))
            n = int(a[6])
            assert int(b[6]) == n and torch.equal(got[3].view(-1), want), step
            for i, (p, q) in enumerate(zip(a, b)):
                assert torch.equal(p[:n], q[:n]) if i in (4, 5) else torch.equal(p, q), (step, i)
            for p, q in zip((shared, gate, weights), got):
                assert torch.equal(p, q), step
            assert torch.equal(a[1][want.long()], ids.view(-1) + layer * E)  # every id in its slot
            assert bool((moe_front._sync(x.device) == 0).all())
            missing, hits = missing + n, hits + M * 8 - n
    finally:
        ec._HIT_BONUS = old
    assert missing and hits


def test_in_a_graph():
    from freetoken.kernel import moe_front
    from freetoken.kernel.triton.ensure_copy import _HIT_BONUS, ensure_copy
    from tests.kernels.test_moe_front import _operands

    x, router, gu, dn, gw = _operands(512, 1)
    a, b, inp = _state(300), _state(300), x[:4].clone()
    pair = torch.zeros(2, dtype=torch.int32, device="cuda")
    moe_front.run(inp, router, gu, dn, gw, True, (*b, 0, _HIT_BONUS))
    ensure_copy(moe_front.run(inp, router, gu, dn, gw, True)[3].view(-1), a[0], a[1], a[2], a[3], a[4], a[5], a[6], 0, None, pair)
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        out = [moe_front.run(inp, router, gu, dn, gw, True, (*b, layer * E, _HIT_BONUS))[3] for layer in range(LAYERS)]
    for step in range(20):
        inp.copy_(x[step: step + 4])
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        ids = moe_front.run(inp, router, gu, dn, gw, True)[3]
        for layer in range(LAYERS):
            want = ids.clone().view(-1)
            ensure_copy(want, a[0], a[1], a[2], a[3], a[4], a[5], a[6], layer * E, None, pair)
            assert torch.equal(out[layer].view(-1), want), (step, layer)
        for p, q in zip(a[:4], b[:4]):
            assert torch.equal(p, q), step
