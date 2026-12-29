"""FREETOKEN_MOE_FRONT (kernel/moe_front.py): the router's top-k, the shared expert and its gate from one launch, against
the separate kernels; and the grouped experts' epilogue (kernel/nvfp4_grouped.py) against the Triton one."""

from __future__ import annotations

import pytest
import torch

from freetoken.utils.arch import get_rocm_gfx_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not (get_rocm_gfx_arch() or "").startswith("gfx11"),
                                reason="needs a gfx11 GPU")
H, E = 2048, 256


def _operands(I: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    int8 = lambda n, k: (torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=g).cuda(),
                         (torch.rand(n, generator=g) * 1e-3 + 1e-4).cuda())
    bf16 = lambda *s: (torch.randn(*s, generator=g) * 0.05).to(torch.bfloat16).cuda()
    x = torch.randn(32, H, generator=g).to(torch.bfloat16).cuda()
    return x, bf16(E, H), int8(2 * I, H), int8(H, I), bf16(H)


@pytest.mark.parametrize("I", [512, 288, 224])
@pytest.mark.parametrize("M", [1, 3, 4, 15, 16, 17, 24, 32])
def test_against_the_separate_kernels(I, M):
    from freetoken.kernel import moe_front
    from freetoken.kernel.int8_gemm_wmma import gemm_int8_wmma
    from freetoken.kernel.triton.activation import silu_and_mul
    from freetoken.kernel.triton.moe_router import fused_topk_softmax
    from freetoken.kernel.triton.moe_shared_gate import shared_gate_sigmoid

    x, router, gu, dn, gw = _operands(I, I + M)
    x = x[:M]
    assert moe_front.takes(x, router, gu[0], dn[0], 8)
    for renorm in (True, False):
        shared, gate, weights, ids = moe_front.run(x, router, gu, dn, gw, renorm)
        logits = (x.double() @ router.double().T).float().to(torch.bfloat16)
        want_w, want_ids = fused_topk_softmax(logits, 8, renorm)
        # logits next to a rounding boundary may land on either side: the picked logits are the same to one step of bf16
        picked, best = logits.gather(1, ids.long()).float(), logits.gather(1, want_ids.long()).float()
        assert bool(((picked - best).abs() <= 2.0 ** -7 * best.abs()).all())
        same = (ids == want_ids).all(1)
        assert same.float().mean() > 0.6
        assert bool(((weights - want_w).abs()[same] <= 0.02 * want_w[same]).all())
        assert all(len(set(r)) == 8 for r in ids.tolist())
        if renorm:
            assert bool(((weights.sum(1) - 1).abs() < 1e-5).all())
        want_gate = torch.sigmoid((x.double() * gw.double()).sum(1))
        assert bool(((gate.double() - want_gate).abs() < 1e-5).all())
        # 16 waves over K whatever the shared expert's width: the order of the sums
        act = silu_and_mul(gemm_int8_wmma(x, *gu, shape=(1, 16, 1, 4) if M <= 16 else (1, 16, 2, 2)))
        assert torch.equal(shared, gemm_int8_wmma(act, *dn))
        assert bool((moe_front._sync(x.device) == 0).all())


def test_the_topk_of_equal_logits_takes_the_lowest_ids():
    from freetoken.kernel import moe_front

    x, router, gu, dn, gw = _operands(288)
    router[:] = 0.0
    router[200:210] = router.new_ones(H) * 0.01
    _, _, weights, ids = moe_front.run(x[:5].abs(), router, gu, dn, gw, True)
    assert ids.tolist() == [list(range(200, 208))] * 5
    assert bool(((weights - 0.125).abs() < 1e-6).all())


@pytest.mark.parametrize("I", [512, 288, 224])
def test_rows_do_not_depend_on_each_other(I):
    from freetoken.kernel import moe_front

    x, router, gu, dn, gw = _operands(I, 7)
    alone = [torch.cat(t) for t in zip(*(moe_front.run(x[i:i + 1], router, gu, dn, gw, True) for i in range(32)))]
    for M in (2, 4, 5, 16, 17, 24, 32):
        for a, b in zip(alone, moe_front.run(x[:M], router, gu, dn, gw, True)):
            assert torch.equal(a[:M], b), M


@pytest.mark.parametrize("I", [288, 224])
@pytest.mark.parametrize("M", [1, 4, 13, 24, 32])
def test_the_grouped_epilogue(I, M):
    from freetoken.kernel import nvfp4_grouped as ng
    from freetoken.kernel.triton.moe_shared_gate import shared_gate_sigmoid, shared_gate_sum_mul_add

    g = torch.Generator().manual_seed(M)
    S = 40
    scale = torch.randint(0, 0x60, (S, H, I // 16), dtype=torch.uint8, generator=g).cuda().view(torch.float8_e4m3fn)
    bank = (torch.randint(0, 256, (S, H, I // 2), dtype=torch.uint8, generator=g).cuda(), scale,
            (torch.rand(S, H, generator=g) * 1e-2 + 1e-3).cuda())
    ids = torch.stack([torch.randperm(S, generator=g)[:8] for _ in range(M)]).to(torch.int32).cuda()
    h = torch.randn(M * 8, I, generator=g).to(torch.bfloat16).cuda()
    tw = torch.rand(M, 8, generator=g).cuda()
    x, gw = torch.randn(M, H, generator=g).to(torch.bfloat16).cuda(), (torch.randn(H, generator=g) * 0.05).to(torch.bfloat16).cuda()
    shared = torch.randn(M, H, generator=g).to(torch.bfloat16).cuda()
    want = shared_gate_sum_mul_add(ng.down(h, *bank, ids, tw), shared, x, gw)
    for _ in range(5):
        got = ng.down(h, *bank, ids, tw, epilogue=(shared, shared_gate_sigmoid(x, gw)))
        assert torch.equal(got, want)
        assert bool((ng._done(x.device) == 0).all())
