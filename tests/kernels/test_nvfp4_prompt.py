"""FREETOKEN_NVFP4_PROMPT: the routed NVFP4 experts over a prompt read's rows on the matrix cores (kernel/nvfp4_prompt.py)
against fp64, as close as the Triton tiles, a route's bits independent of the others, and the whole layer."""

from __future__ import annotations

import pytest
import torch

from freetoken.utils.arch import get_rocm_gfx_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not (get_rocm_gfx_arch() or "").startswith("gfx11"),
                                reason="needs a gfx11 GPU")
CODES = [0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6]
E, TOP_K = 32, 8


def _bank(N: int, K: int, g: torch.Generator):
    # e4m3 scales of both signs, subnormals included, no NaN
    scale = torch.randint(0, 0x60, (E, N, K // 16), dtype=torch.uint8, generator=g)
    scale |= torch.randint(0, 2, scale.shape, dtype=torch.uint8, generator=g) << 7
    return (torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, generator=g).cuda(),
            scale.cuda().view(torch.float8_e4m3fn), (torch.rand(E, N, generator=g) * 1e-2 + 1e-3).cuda())


def _dense(bank, slot: int) -> torch.Tensor:
    q = bank[0][slot].long()
    w = torch.stack((q & 15, q >> 4), -1).flatten(1)
    return (torch.tensor(CODES, dtype=torch.float64, device="cuda")[w]
            * bank[1][slot].double().repeat_interleave(16, 1) * bank[2][slot].double()[:, None])


def _routes(M: int, g: torch.Generator) -> torch.Tensor:
    """Expert ids of M tokens, some experts far more asked for than others."""
    weight = torch.linspace(3, 0, E)
    return (torch.rand(M, E, generator=g).log() / weight.exp()).topk(TOP_K, dim=1).indices.to(torch.int32).cuda()


@pytest.mark.parametrize("N,K,routed", [(576, 2048, False), (448, 2048, False), (2048, 288, True), (2048, 224, True), (704, 2560, False)])
@pytest.mark.parametrize("M", [1, 37, 700])
def test_against_fp64(N, K, routed, M):
    from freetoken.kernel import nvfp4_prompt as P
    from freetoken.kernel.triton.moe_align import moe_align_block_size

    g = torch.Generator().manual_seed(N + M)
    bank, ids = _bank(N, K, g), _routes(M, g)
    div = 1 if routed else TOP_K  # down reads a row a route, gate|up a row a token
    a = torch.randn(M * TOP_K // div, K, generator=g).to(torch.bfloat16).cuda()
    tw = torch.rand(M * TOP_K, generator=g).cuda()
    assert P.supports(a, *bank[:2])
    aligned = moe_align_block_size(ids, P.BLOCK, E)
    outs = []
    nb, waves = P._program(N, K)
    shapes = {(2, 1, 64), (nb, waves, 64)} | ({(nb, waves, 128)} if nb == 2 and waves >= 4 else set())
    for nb, waves, block in sorted(shapes):  # a wave alone, a block a program, two blocks a program
        out = torch.full((M * TOP_K, N), float("nan"), dtype=torch.bfloat16, device="cuda")
        P.gemm(a, *bank, out, tw, *aligned, M * TOP_K, div, routed, None, nb, waves, block)
        outs.append(out)
    flat = ids.view(-1)
    for e in flat.unique().tolist()[::5]:
        r = (flat == e).nonzero()[:, 0]
        w = _dense(bank, e)
        x = a[r // div].double()
        want = x @ w.T * (tw[r].double()[:, None] if routed else 1)
        tol = 2.0 ** -8 * want.abs() + 2e-6 * (x.abs() @ w.abs().T)
        for out in outs:
            assert bool(((out[r].double() - want).abs() <= tol).all()), e


def test_routes_do_not_depend_on_each_other():
    from freetoken.kernel import nvfp4_prompt as P
    from freetoken.kernel.triton.moe_align import moe_align_block_size

    g = torch.Generator().manual_seed(1)
    N, K, M = 576, 2048, 300
    bank, ids = _bank(N, K, g), _routes(M, g)
    a, tw = torch.randn(M, K, generator=g).to(torch.bfloat16).cuda(), torch.rand(M * TOP_K, device="cuda")

    def run(m):
        out = torch.empty((m * TOP_K, N), dtype=torch.bfloat16, device="cuda")
        P.gemm(a[:m], *bank, out, tw[: m * TOP_K], *moe_align_block_size(ids[:m], P.BLOCK, E), m * TOP_K, TOP_K, False)
        return out

    whole = run(M)
    for m in (1, 9, 130, M):
        assert torch.equal(run(m), whole[: m * TOP_K]), m


@pytest.mark.parametrize("slots", [False, True])
def test_whole_layer(monkeypatch, slots):
    """fused_experts_nvfp4 with the kernel and with the Triton tiles: the same result within bf16's rounding."""
    from freetoken.kernel import nvfp4_prompt as P
    from freetoken.moe.fused_nvfp4 import fused_experts_nvfp4

    g = torch.Generator().manual_seed(2)
    H, I, M = 2048, 288, 500
    up, down = _bank(2 * I, H, g), _bank(H, I, g)
    x, ids = torch.randn(M, H, generator=g).to(torch.bfloat16).cuda(), _routes(M, g)
    tw = torch.rand(M, TOP_K, generator=g).cuda()
    slot_map = torch.randperm(E, generator=g).to(torch.int32).cuda() if slots else None
    out = []
    for on in (False, True):
        monkeypatch.setattr(P, "ENABLED", on)
        out.append(fused_experts_nvfp4(x, *up, *down, tw, ids, E, slot_map=slot_map).double())
    assert ((out[1] - out[0]).norm() / out[0].norm()).item() < 8e-3 and not out[1].isnan().any()
