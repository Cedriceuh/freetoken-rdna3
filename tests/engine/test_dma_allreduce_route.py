"""FREETOKEN_DMA_ALLREDUCE: which all-reduces the host-staged communicator gives the copy-engine path (CPU, fakes)."""

import torch

from freetoken.distributed.impl import HostStagedDistributedImpl
from freetoken.moe import prefill_hooks


class _Path:
    def __init__(self, name, limit_lo, limit_hi, calls):
        self.name, self.lo, self.hi, self.calls = name, limit_lo, limit_hi, calls

    def supports(self, x):
        return self.lo <= x.numel() <= self.hi

    small_hi = 0  # FREETOKEN_DMA_ALLREDUCE_SMALL_KB: below it, a message queued on the current stream

    def is_small(self, x):
        return x.numel() < self.small_hi

    mid_hi = 0  # FREETOKEN_HOST_ALLREDUCE_MID_MB: the host path's mid slots, off by default

    def supports_mid(self, x):
        return self.hi < x.numel() <= self.mid_hi

    def mid(self, x):
        self.calls.append((self.name + "-mid", "sync"))
        return x

    def __call__(self, x):
        self.calls.append((self.name, "sync"))
        return x

    def all_reduce(self, x):
        return self(x)

    def all_reduce_async(self, x):
        self.calls.append((self.name, "async"))
        return self.name


def test_sizes_pick_host_then_dma_then_fallback():
    calls = []
    impl = HostStagedDistributedImpl(_Path("host", 0, 10, calls), _Path("rccl", 0, 1 << 30, calls),
                                     _Path("dma", 100, 1000, calls))
    prefill_hooks.ASYNC_AR[0] = False
    for n in (5, 50, 500, 5000):
        impl.all_reduce(torch.zeros(n))
    assert [c[0] for c in calls] == ["host", "rccl", "dma", "rccl"]
    assert prefill_hooks.ASYNC_AR[0]  # the engine synchronizes before the next decode step
    calls.clear()
    assert impl.all_reduce_async(torch.zeros(500)) == "dma"
    assert impl.all_reduce_async(torch.zeros(5)) is None  # the host path runs in place
    assert impl.all_reduce_async(torch.zeros(50)) == "rccl"
    assert calls == [("dma", "async"), ("host", "sync"), ("rccl", "async")]
    prefill_hooks.ASYNC_AR[0] = False


def test_without_dma_nothing_changes():
    calls = []
    impl = HostStagedDistributedImpl(_Path("host", 0, 10, calls), _Path("rccl", 0, 1 << 30, calls))
    prefill_hooks.ASYNC_AR[0] = False
    impl.all_reduce(torch.zeros(500))
    assert calls == [("rccl", "sync")] and not prefill_hooks.ASYNC_AR[0]


def test_mid_slots_take_what_neither_the_slots_nor_the_copy_engines_do():
    # FREETOKEN_HOST_ALLREDUCE_MID_MB: above the host slots and below the copy engines' minimum, the mid slots; the
    # fallback (RCCL, or the CPU group under FREETOKEN_NO_RCCL) only past them
    calls = []
    host = _Path("host", 0, 10, calls)
    host.mid_hi = 2000
    impl = HostStagedDistributedImpl(host, _Path("rccl", 0, 1 << 30, calls), _Path("dma", 100, 1000, calls))
    for n in (5, 50, 500, 1500, 5000):
        impl.all_reduce(torch.zeros(n))
    assert [c[0] for c in calls] == ["host", "host-mid", "dma", "host-mid", "rccl"]
    calls.clear()
    assert impl.all_reduce_async(torch.zeros(50)) is None and calls == [("host-mid", "sync")]
    prefill_hooks.ASYNC_AR[0] = False


def test_a_small_message_leaves_no_copy_stream_to_wait_for():
    calls = []
    dma = _Path("dma", 20, 1000, calls)
    dma.small_hi = 100
    impl = HostStagedDistributedImpl(_Path("host", 0, 10, calls), _Path("rccl", 0, 1 << 30, calls), dma)
    prefill_hooks.ASYNC_AR[0] = False
    impl.all_reduce(torch.zeros(50))
    assert calls == [("dma", "sync")] and not prefill_hooks.ASYNC_AR[0]
    impl.all_reduce(torch.zeros(500))
    assert prefill_hooks.ASYNC_AR[0]
    prefill_hooks.ASYNC_AR[0] = False
