"""FREETOKEN_DMA_ALLREDUCE=out on two GPUs (ROCm): sent by a copy engine, added from host memory or, for a message sent
beside a computation, brought back by the same engine. The sums have the bits of
a + b in fp32 and an exchange leaves both halves on both ranks, with expert-like copies from host memory in flight on
another stream, whose bytes arrive whole too."""

from __future__ import annotations

import os
import socket

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None or torch.cuda.device_count() < 2,
    reason="needs two ROCm GPUs",
)


def _run(rank, port, results, batches="1", yields="1"):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), FREETOKEN_DMA_ALLREDUCE="out",
                      FREETOKEN_DMA_ALLREDUCE_MIN_KB="1024", FREETOKEN_DMA_ALLREDUCE_PIECE_KB="4096",
                      FREETOKEN_DMA_ALLREDUCE_SLOT_MB="112", FREETOKEN_BATCH_MEMCPY_ROCM="loop",
                      FREETOKEN_PREFILL_EXPERT_BATCHES="1" if batches == "many" else batches, FREETOKEN_PREFILL_EXPERTS_YIELD=yields)
    dist.init_process_group("gloo", rank=rank, world_size=2)
    torch.cuda.set_device(rank)
    from freetoken.kernel.batch_memcpy import load_batch_memcpy
    from freetoken.kernel.dma_allreduce import DmaAllReduce
    from freetoken.moe import prefill_hooks

    ar, copy = DmaAllReduce(rank, 2, dist.group.WORLD), load_batch_memcpy()
    many, batches = batches == "many", prefill_hooks.EXPERT_BATCHES[0]
    assert (batches is None) == (prefill_hooks.EXPERTS_QUEUED[0] is not None)
    ok, n, row = True, 32, 4 << 20
    src = torch.randint(0, 255, (n * row,), dtype=torch.uint8).pin_memory()
    dst, side = torch.empty(n * row, dtype=torch.uint8, device="cuda"), torch.cuda.Stream()
    off = torch.arange(n, dtype=torch.int64) * row
    g = torch.Generator().manual_seed(7)
    for it in range(24):
        shape, dt = (((8192, 3072), torch.bfloat16), ((2049, 768), torch.bfloat16), ((3000, 3072), torch.float32))[it % 3]
        pair = [(torch.randn(shape, generator=g) * (1 + r)).to(dt).cuda() for r in range(2)]
        want = (pair[0].float() + pair[1].float()).to(dt)
        if it % 2:
            dst.zero_()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                tables = off + dst.data_ptr(), off + src.data_ptr(), torch.full((n,), row, dtype=torch.int64)
                if batches is not None:
                    if many:  # a slot-cache prompt's batches between a long one's: the messages change engines
                        batches = (prefill_hooks.EXPERT_MANY if it % 4 == 1 else prefill_hooks.EXPERT_BATCHES)[0]
                    ticket = batches.copy(*tables)
                else:
                    copy(*tables, side.cuda_stream)
            if batches is None:
                prefill_hooks.EXPERTS_QUEUED[0]()
        x = torch.empty_like(want)
        assert ar.supports(x)
        x.copy_(pair[rank])  # a launch right before the message
        prefill_hooks.SIDE_AR[0] = it % 4 > 1  # the copy engine both ways
        ar(x)
        prefill_hooks.SIDE_AR[0] = False
        ok &= torch.equal(x, want)
        rows = (4096, 4097, 8192)[it % 3]
        keys = ((torch.arange(rows * 2048, device="cuda") * 2654435761 + it) % 262144 - 1).view(rows, 2048).to(torch.int32)
        y, half = keys.clone(), rows // 2
        mine, theirs = (y[:half], y[half:]) if rank == 0 else (y[half:], y[:half])
        theirs.zero_()
        assert ar.supports_exchange(mine, theirs)
        prefill_hooks.SIDE_AR[0] = it % 4 in (0, 3)
        ar.exchange(mine, theirs)
        prefill_hooks.SIDE_AR[0] = False
        mine.add_(0)  # may be written at once
        ok &= torch.equal(y, keys)
        if it % 2:
            side.synchronize()
            if batches is not None:
                batches.wait(ticket)
            ok &= torch.equal(dst.cpu(), src)
    results[rank] = bool(ok)
    ar.close()
    dist.destroy_process_group()


def _run_small(rank, port, results):
    """FREETOKEN_DMA_ALLREDUCE_SMALL_KB: small messages between large ones, on the same flags."""
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), FREETOKEN_DMA_ALLREDUCE="1",
                      FREETOKEN_DMA_ALLREDUCE_MIN_KB="8192", FREETOKEN_DMA_ALLREDUCE_SMALL_KB="256")
    dist.init_process_group("gloo", rank=rank, world_size=2)
    torch.cuda.set_device(rank)
    from freetoken.kernel.dma_allreduce import DmaAllReduce

    ar, ok = DmaAllReduce(rank, 2, dist.group.WORLD), True
    g = torch.Generator().manual_seed(7)
    for it in range(60):
        rows, dt = ((150, torch.bfloat16), (1337, torch.bfloat16), (2048, torch.bfloat16), (333, torch.float32), (9000, torch.bfloat16))[it % 5]
        pair = [(torch.randn((rows, 2048), generator=g) * (1 + r)).to(dt).cuda() for r in range(2)]
        want = (pair[0].float() + pair[1].float()).to(dt)
        x = torch.empty_like(want)
        assert ar.supports(x) and ar.is_small(x) == (rows * 2048 * dt.itemsize < 8 << 20)
        x.copy_(pair[rank])  # a launch right before the message
        ar(x)
        x.mul_(2)  # and one right behind it, then a second message at once
        y = pair[rank].clone()
        ar(y)
        ok &= torch.equal(x, want * 2) and torch.equal(y, want)
    assert not ar.supports(torch.empty(10, 2048, dtype=torch.bfloat16, device="cuda"))
    # the host far ahead of the cards: more copies queued than the ring has signals
    ar.small_piece, x = 64 << 10, pair[rank][:2000].clone()
    want = (pair[0][:2000].float() + pair[1][:2000].float()).to(dt)
    for _ in range(100):
        ar(x)
        x.copy_(pair[rank][:2000])
    ar(x)
    ok &= torch.equal(x, want)
    results[rank] = bool(ok)
    ar.close()
    dist.destroy_process_group()


def _run_trades(rank, port, results):
    """``trade_async``: halves summed on the rank that keeps them, then given back; all-reduces in between, on the same slot."""
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), FREETOKEN_DMA_ALLREDUCE="1", FREETOKEN_DMA_ALLREDUCE_SLOT_MB="80",
                      FREETOKEN_DMA_ALLREDUCE_MIN_KB="8192", FREETOKEN_DMA_ALLREDUCE_SMALL_KB="256")
    dist.init_process_group("gloo", rank=rank, world_size=2)
    torch.cuda.set_device(rank)
    from freetoken.kernel.dma_allreduce import DmaAllReduce

    ar, ok = DmaAllReduce(rank, 2, dist.group.WORLD), True
    g = torch.Generator().manual_seed(7)
    for it in range(40):
        rows, unit = (16384, 5000, 9000, 4100, 12288)[it % 5], 4096
        pair = [torch.randn((rows, 2048), generator=g).mul(1 + r).to(torch.bfloat16).cuda() for r in range(2)]
        want = pair[0] + pair[1]
        x = torch.empty_like(want)
        x.copy_(pair[rank])  # a launch right before the first message
        units = []
        for a in range(0, rows, unit):
            b = min(a + unit, rows)
            cut = b if b - a < 8 else a + (b - a) * (5 + it % 3) // 11
            units.append((slice(a, cut), slice(cut, b))[:: 1 if rank == 0 else -1])
        sums = [ar.trade_async(x[other], x[mine], True) for mine, other in units]
        if it % 3 == 0:  # a message of another kind while they are on their way
            y = pair[rank].clone()
            ar(y)
            ok &= torch.equal(y, want)
        for done in sums:
            done.wait()
        for mine, other in units:
            x[other] = 0  # its bytes have left
        done = [ar.trade_async(x[mine], x[other], False) for mine, other in units]
        for d in done:
            d.wait()
        ok &= torch.equal(x, want)
    results[rank] = bool(ok)
    ar.close()
    dist.destroy_process_group()


def test_trades_two_ranks():
    _spawn(_run_trades)


def test_small_messages_both_ways_at_once():
    _spawn(_run_small)


@pytest.mark.parametrize("batches, yields", [("1", "1"), ("1", "0"), ("many", "1"), ("0", "0")])
def test_dma_send_all_reduce_two_ranks(batches, yields):
    _spawn(_run, batches, yields)


def _spawn(target, *args):
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    results = ctx.Manager().dict()
    procs = [ctx.Process(target=target, args=(r, port, results, *args)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=300)
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    assert results.get(0) and results.get(1), dict(results)
