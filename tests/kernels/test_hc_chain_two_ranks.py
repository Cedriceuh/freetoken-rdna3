"""FREETOKEN_HC_CHAIN on two GPUs (ROCm, gfx11): a block's closing all-reduce, the hyper-connection's combine and norm, and
the next one's two int8 projections in one launch (csrc/jit/hc_chain.cuh) give the bits of the separate launches, eagerly
and replayed in a graph with new inputs."""

from __future__ import annotations

import os

import pytest
import torch

from freetoken.utils.arch import get_rocm_gfx_arch

from tests.kernels.test_host_allreduce_two_ranks import _free_port

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2 or not (get_rocm_gfx_arch() or "").startswith("gfx11"),
    reason="needs two gfx11 GPUs",
)
RANK, HD = 256, 2048


def _case(rank, seed, rows, nd, dev):
    own = torch.Generator(device=dev).manual_seed(1000 * seed + rows * 2 + rank)
    both = torch.Generator(device=dev).manual_seed(1000 * seed + rows)  # the same on the two ranks
    bf = torch.bfloat16
    x = (torch.randn(rows, HD, generator=own, device=dev) * (1 + seed % 3)).to(bf)
    res = (torch.randn(rows, 4 * HD, generator=both, device=dev) * (0.5 + seed % 3)).to(bf)
    prev = (torch.randn(rows, 272, generator=both, device=dev) * 3).to(bf)
    nw = (torch.randn(4 * HD if seed % 2 else HD, generator=both, device=dev) * 0.3).to(bf)
    down = (torch.randint(-127, 128, (nd, 4 * HD), generator=both, device=dev, dtype=torch.int8),
            torch.rand(nd, generator=both, device=dev) * 2e-3 + 1e-4)
    up = (torch.randint(-127, 128, (4 * HD, RANK), generator=both, device=dev, dtype=torch.int8),
          torch.rand(4 * HD, generator=both, device=dev) * 1e-2 + 1e-4)
    return x, res, prev, nw, down, up


def _apart(ar, x, res, prev, nw, down, up):
    from freetoken.kernel.int8_gemm_wmma import gemm_int8_wmma, hc_mix_int8_wmma

    rn = ar.hc_combine(x, res, prev[:, 256:260], nw, 1e-6)
    cols = gemm_int8_wmma(rn, *down, silu_hc=4, silu_cols=RANK)
    return x, res, hc_mix_int8_wmma(cols[:, :RANK], *up, rn, shape=(4, 1, 4)), cols


def _apart_exact(ar, x, res, prev, nw, down, up):
    from freetoken.kernel.int8_gemv_exact import gemv_int8_exact_k2048, gemv_int8_hc_mix_exact

    rn = ar.hc_combine(x, res, prev[:, 256:260], nw, 1e-6)
    cols = gemv_int8_exact_k2048(rn, *down, silu_hc=4, silu_cols=RANK)
    return x, res, gemv_int8_hc_mix_exact(cols[:, :RANK], *up, rn), cols


def _run(rank, port, results):
    import torch.distributed as dist

    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2)
    torch.cuda.set_device(rank)
    from freetoken.kernel.host_allreduce import HostAllReduce

    ar = HostAllReduce(rank, 2, dist.group.WORLD)
    dev, bad = torch.device("cuda", rank), []

    def same(got, want, what):
        for name, a, b in zip(("sum", "streams", "mixed", "columns"), got, want):
            if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
                bad.append((what, name))

    for seed in range(3):
        for rows in (1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 17, 24, 32):
            nd = 256 if seed == 2 else 272  # the top mixer has no inject columns
            x, res, prev, nw, down, up = _case(rank, seed, rows, nd, dev)
            for exact in (False, True) if rows <= 4 else (False,):
                want = (_apart_exact if exact else _apart)(ar, x.clone(), res.clone(), prev, nw, down, up)
                for again in range(2):
                    a, b = x.clone(), res.clone()
                    same((a, b, *ar.hc_chain(a, b, prev[:, 256:260], nw, 1e-6, down, up, exact=exact)), want,
                         (seed, rows, exact, again))
    stream = torch.cuda.Stream()
    for rows in (4, 24):
        slot = _case(rank, 50, rows, 272, dev)
        graph, out = torch.cuda.CUDAGraph(), []
        torch.cuda.synchronize()
        with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
            for _ in range(3):  # three in a row: the counts are clear again for the next
                out = ar.hc_chain(slot[0], slot[1], slot[2][:, 256:260], slot[3], 1e-6, slot[4], slot[5])
        for seed in range(60, 65):
            new = _case(rank, seed, rows, 272, dev)
            for a, b in zip((*slot[:3], *slot[4], *slot[5]), (*new[:3], *new[4], *new[5])):
                a.copy_(b)
            x, res = new[0].clone(), new[1].clone()
            for _ in range(3):
                want = (_apart_exact if rows <= 4 else _apart)(ar, x, res, new[2], slot[3], new[4], new[5])
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            same((slot[0], slot[1], *out), want, ("graph", seed, rows))
    results[rank] = bad
    ar.close()
    dist.destroy_process_group()


def test_the_chain_gives_the_bits_of_the_separate_launches():
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    results = ctx.Manager().dict()
    port = _free_port()
    procs = [ctx.Process(target=_run, args=(r, port, results)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=600)
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    assert results.get(0) == [] and results.get(1) == [], dict(results)
