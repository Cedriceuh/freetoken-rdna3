"""FREETOKEN_PREFILL_LATE_AR: a block leaves its closing all-reduces to the caller, which waits for the rows it reads."""

from __future__ import annotations

import os
import socket

import pytest
import torch

from freetoken.moe import prefill_hooks as P


class _Work:
    def __init__(self, log, name, parts=False):
        self.log, self.name = log, name
        if parts:
            self.wait_part = lambda num, of: log.append((name, num, of))

    def wait(self):
        self.log.append((self.name, "all"))


@pytest.fixture(autouse=True)
def _no_caller():
    yield
    P.LATE_AR[0], P.ASYNC_AR[0] = None, False


def test_works_are_waited_for_or_left():
    log = []
    P.finish([[0, 8, _Work(log, "a")], [8, 16, None], [16, 24, _Work(log, "b")]])
    assert log == [("a", "all"), ("b", "all")] and P.ASYNC_AR[0]
    P.LATE_AR[0], P.ASYNC_AR[0] = [], False
    P.finish([[0, 8, _Work(log, "c")]])
    assert len(log) == 2 and len(P.LATE_AR[0]) == 1 and not P.ASYNC_AR[0]


def test_a_caller_waits_for_the_rows_it_reads():
    log = []
    works = [[0, 8, _Work(log, "a")], [8, 24, _Work(log, "b", parts=True)]]
    P.settle(works, 4)  # no parts: the whole message
    assert log == [("a", "all")]
    P.settle(works, 8)
    assert len(log) == 1
    P.settle(works, 12)
    P.settle(works, 16)
    P.settle(works, 24)
    P.settle(works, 24)
    assert log[1:] == [("b", 4, 16), ("b", 8, 16), ("b", "all")] and not works


def _run(rank, port, results):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), FREETOKEN_DMA_ALLREDUCE="1",
                      FREETOKEN_DMA_ALLREDUCE_MIN_KB="1024", FREETOKEN_DMA_ALLREDUCE_PIECE_KB="4096")
    dist.init_process_group("gloo", rank=rank, world_size=2)
    torch.cuda.set_device(rank)
    from freetoken.kernel.dma_allreduce import DmaAllReduce

    ar, ok = DmaAllReduce(rank, 2, dist.group.WORLD), True
    g = torch.Generator().manual_seed(7)
    for it in range(24):
        rows, hidden = ((16384, 2048), (4263, 2560), (16384, 2560))[it % 3]
        pair = [(torch.randn(rows, hidden, generator=g) * (1 + r)).to(torch.bfloat16).cuda() for r in range(2)]
        want, x = (pair[0].float() + pair[1].float()).to(torch.bfloat16), pair[rank].clone()
        P.LATE_AR[0] = works = []
        P.finish([[0, rows, ar.all_reduce_async(x)]])
        P.LATE_AR[0] = None
        assert len(works[0][2].parts) == -(-x.numel() * 2 // (4 << 20))
        got = torch.empty_like(x)
        for a in range(0, rows, 2048):  # read as soon as the rows are there
            P.settle(works, min(a + 2048, rows))
            got[a : a + 2048] = x[a : a + 2048]
        ok &= not works and torch.equal(got, want) and torch.equal(x, want)
    results[rank] = bool(ok)
    ar.close()
    dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None or torch.cuda.device_count() < 2,
                    reason="needs two ROCm GPUs")
def test_rows_read_as_they_arrive_two_ranks():
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    results = ctx.Manager().dict()
    procs = [ctx.Process(target=_run, args=(r, port, results)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=300)
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    assert results.get(0) and results.get(1), dict(results)
