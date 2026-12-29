"""FREETOKEN_HC_CHAIN on one card (kernel/host_allreduce.py hc_chain_alone): the combine, the norm and the next
hyper-connection's int8 projections with the mix in one launch give the bits of the separate launches."""

from __future__ import annotations

import pytest
import torch

from freetoken.utils.arch import get_rocm_gfx_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not (get_rocm_gfx_arch() or "").startswith("gfx11"),
                                reason="needs a gfx11 GPU")


def _case(seed, rows, nd):
    from tests.kernels.test_hc_chain_two_ranks import _case

    return _case(0, seed, rows, nd, torch.device("cuda", torch.cuda.current_device()))


def _apart(x, res, prev, nw, down, up):
    from freetoken.kernel.int8_gemm_wmma import gemm_int8_wmma, hc_mix_int8_wmma
    from freetoken.kernel.int8_gemv_exact import gemv_int8_exact_k2048, gemv_int8_hc_mix_exact
    from freetoken.models.qwen4_exp.hc import hc_combine_rmsnorm

    res, rn = hc_combine_rmsnorm(res, x, prev[:, 256:260], nw, 1e-6, 4, inplace=True)
    if x.shape[0] <= 4:
        cols = gemv_int8_exact_k2048(rn, *down, silu_hc=4, silu_cols=256)
        return res, gemv_int8_hc_mix_exact(cols[:, :256], *up, rn), cols
    cols = gemm_int8_wmma(rn, *down, silu_hc=4, silu_cols=256)
    return res, hc_mix_int8_wmma(cols[:, :256], *up, rn, shape=(4, 1, 4)), cols


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 8, 15, 16, 17, 24, 32])
def test_the_bits_of_the_separate_launches(rows):
    from freetoken.kernel import host_allreduce

    for seed in range(3):
        x, res, prev, nw, down, up = _case(seed, rows, 256 if seed == 2 else 272)
        want = _apart(x.clone(), res.clone(), prev, nw, down, up)
        for _ in range(2):
            a, b = x.clone(), res.clone()
            got = host_allreduce.hc_chain_alone(a, b, prev[:, 256:260], nw, 1e-6, down, up)
            assert torch.equal(a, x)  # the block's output is only read
            for name, g, w in zip(("streams", "mixed", "columns"), (b, *got), want):
                assert torch.equal(g.view(torch.int16), w.view(torch.int16)), (seed, name)
            assert bool((host_allreduce._ALONE_SYNC[x.device.index] == 0).all())


@pytest.mark.parametrize("rows", [4, 24])
def test_three_in_a_row_in_a_graph(rows):
    from freetoken.kernel.host_allreduce import hc_chain_alone

    slot = _case(50, rows, 272)
    hc_chain_alone(slot[0], slot[1].clone(), slot[2][:, 256:260], slot[3], 1e-6, slot[4], slot[5])
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        for _ in range(3):
            out = hc_chain_alone(slot[0], slot[1], slot[2][:, 256:260], slot[3], 1e-6, slot[4], slot[5])
    for seed in range(60, 64):
        new = _case(seed, rows, 272)
        for a, b in zip((*slot[:3], *slot[4], *slot[5]), (*new[:3], *new[4], *new[5])):
            a.copy_(b)
        res = new[1].clone()
        for _ in range(3):
            res, *want = _apart(new[0], res, new[2], slot[3], new[4], new[5])
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        for g, w in zip((slot[1], *out), (res, *want)):
            assert torch.equal(g.view(torch.int16), w.view(torch.int16)), seed
