"""FREETOKEN_INT8_WMMA: the int8 projections on gfx11's matrix cores (kernel/int8_gemm_wmma.py) against the fp32 result, a
row's bits independent of the other rows and of their number, and the hyper-connection epilogues."""

from __future__ import annotations

import pytest
import torch

from freetoken.utils.arch import get_rocm_gfx_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not (get_rocm_gfx_arch() or "").startswith("gfx11"),
                                reason="needs a gfx11 GPU")


def _operands(M: int, N: int, K: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M, K, generator=g).to(torch.bfloat16).cuda()
    w = torch.randint(-127, 128, (N, K), dtype=torch.int8, generator=g).cuda()
    s = (torch.rand(N, generator=g) * 1e-2 + 1e-3).cuda()
    return x, w, s


@pytest.mark.parametrize("N,K", [(272, 8192), (256, 8192), (8192, 256), (6948, 2048), (2048, 2304), (2050, 304),
                                 (576, 2048), (17000, 2048), (40, 1040)])
def test_projection(N, K):
    from freetoken.kernel.int8_gemm_wmma import gemm_int8_wmma

    x, w, s = _operands(40, N, K)
    exact = (x.double() @ (w.double() * s.double()[:, None]).T).float()
    alone = torch.cat([gemm_int8_wmma(x[i:i + 1], w, s) for i in range(40)])
    # bf16 rounding of the fp32 sum: half a unit in the last place, and the sum's own rounding where terms cancel
    err = (alone.float() - exact).abs()
    assert bool((err <= exact.abs() * 2.0 ** -8 + 1e-5 * (x.float().abs() @ (w.float().abs() * s[:, None]).T)).all())
    for rows in (4, 9, 16, 17, 24, 32, 33, 40):
        assert torch.equal(gemm_int8_wmma(x[:rows], w, s), alone[:rows]), rows


def test_silu_columns():
    from freetoken.kernel.int8_gemm_wmma import gemm_int8_wmma
    from freetoken.kernel.triton.hc import hc_silu

    x, w, s = _operands(24, 272, 8192)
    plain = gemm_int8_wmma(x, w, s)
    got = gemm_int8_wmma(x, w, s, silu_hc=4, silu_cols=256)
    assert torch.equal(got[:, 256:], plain[:, 256:])
    assert torch.equal(got[:, :256], hc_silu(plain[:, :256].contiguous(), 4))


@pytest.mark.parametrize("shape", [None, (2, 1, 1), (4, 1, 2), (4, 2, 2), (8, 1, 1), (8, 2, 2)])
def test_hc_mix(shape):
    from freetoken.kernel.int8_gemm_wmma import hc_mix_int8_wmma
    from freetoken.kernel.triton.hc import hc_gate_mix

    down, w, s = _operands(24, 8192, 272, seed=1)
    x, w = down[:, :256], w[:, :256].contiguous()  # the down projection's first columns, read in place
    rn = torch.randn(24, 8192, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16).cuda()
    gate = (x.float() @ (w.float() * s[:, None]).T).to(torch.bfloat16)
    want = hc_gate_mix(rn, gate, 4).float()
    got = hc_mix_int8_wmma(x, w, s, rn, shape)
    assert float((got.float() - want).abs().max()) <= 2.0 ** -7 * float(want.abs().max())
    assert float((got.float() - want).abs().mean()) <= 1e-4 * float(want.abs().mean())
    for rows in (1, 4, 17):
        assert torch.equal(hc_mix_int8_wmma(x[:rows], w, s, rn[:rows], shape), got[:rows]), rows
