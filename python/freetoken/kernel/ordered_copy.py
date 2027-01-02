"""Copies to host memory on a named copy engine, queued in program order (csrc/jit/ordered_copy.cuh; ROCm)."""
from __future__ import annotations

import time
from functools import lru_cache

import torch

from .utils import load_jit


@lru_cache(maxsize=None)
def _module():
    return load_jit("ordered_copy", "v15", cuda_files=["ordered_copy.cuh"],
                    cuda_wrappers=[(f, f"&OrderedCopy::{f}")
                                   for f in ("create", "copy", "batch", "has_batch", "swap", "announce", "wait", "busy", "destroy")])


class OrderedCopier:
    """``flag``: host address of the uint64 the ended copies are reported to. ``engine``: mask bit (1 or 2) of the copy
    engine the next copies take."""

    def __init__(self, flag: int, batches: bool = False) -> None:
        self._m, self._anchor = _module(), torch.zeros(1, device=torch.cuda.current_device())
        self.engine = 1
        self.handle = self._m.create(flag, int(batches))

    def claim_engines(self, host: int) -> None:
        """A copy of a few bytes to host memory at ``host`` on each of the two engines, at the start: the runtime opens an engine's
        queue at its first copy, and the driver gives queues the engines in turn. Opened later, with another queue of the
        card in between, both can be on one engine, where the two ways of a message wait for each other (5 ms each)."""
        before = self.engine
        for self.engine in (1, 2):
            self.copy(torch.tensor([host]), torch.tensor([self._anchor.data_ptr()]), torch.tensor([self._anchor.nbytes]),
                      to_host=True, first=0, each=False)
        self.engine = before

    def copy(self, dst: torch.Tensor, src: torch.Tensor, sizes: torch.Tensor, *, to_host: bool, first: int, each: bool,
             after: tuple[int, int] = (0, 0), beside: int = 0) -> None:
        """Queue the copies behind the current stream's work and until the uint64 at ``after``[0] (a device address)
        reaches ``after``[1]; the flag takes ``first`` + i as copy i ends (``each``), or ``first`` once all have.
        ``beside``: the handle of a copier whose announced messages go first (not with ``each``)."""
        self._m.copy(self.handle, self._anchor, dst, src, sizes, int(to_host), first, int(each), *after, self.engine, beside)

    def swap(self, x: torch.Tensor, into: torch.Tensor, mine: int, theirs: int, piece: int, base: int, *, ready: int,
             read: int, after: int, engine_in: int = 0) -> None:
        """Queue ``x`` to host memory at ``mine`` and, as the host flag ``ready`` counts the other rank's pieces, the bytes at
        ``theirs`` to ``into`` (its size may differ), on the one engine and behind the current stream's work (and the device
        flag ``after``, for ``base``); ``engine_in``: the copies to ``into`` on that engine instead. The pieces sent and read are counted from ``base`` in this copier's flag and the host
        flag ``read``."""
        self._m.swap(self.handle, self._anchor, mine, x.data_ptr(), into.data_ptr(), theirs, x.numel() * x.element_size(),
                     into.numel() * into.element_size(), piece, base, ready, read, after, self.engine, engine_in)

    def announce(self, read: int, last: int) -> None:
        """The copies queued last are half of a message; the other half is all there when the host flag ``read`` reaches
        ``last``."""
        self._m.announce(self.handle, read, last)

    def wait(self, a: int, value: int, b: int = 0, value_b: int = 0) -> None:
        """The current stream waits for the uint64 at device address ``a`` to reach ``value`` (and ``b``, ``value_b``). A
        wave of its own waits: a kernel of few long waves on another stream runs 2-3 times slower meanwhile (the GDP
        recurrence), so not for a wait that outlasts an all-reduce."""
        self._m.wait(self._anchor, a, value, b, value_b)

    def avoid_busy_engine(self, limit_s: float = 0.002) -> None:
        """Take the engine HIP did not give the copies just queued (it binds a stream to an engine each time it goes from
        idle to busy). Unchanged when no single engine is busy within ``limit_s``."""
        end, seen, count = time.perf_counter() + limit_s, 0, 0
        while time.perf_counter() < end:
            busy = self._m.busy(self.handle)
            count = count + 1 if busy == seen else 1
            seen = busy
            if busy in (1, 2) and count >= 3:
                self.engine = 3 - busy
                return

    def close(self) -> None:  # waits for nothing: the caller has synchronized the GPU
        if self.handle:
            self._m.destroy(self.handle)
            self.handle = 0


class CopyBatches:
    """Batches of host-to-VRAM copies on copy engine ``engine``, one queued right behind the other instead of each behind
    the completion of the last (HIP's stream copies). ``flag`` / ``flag_dev``: host and device address of a uint64.
    ``other``: the copier of the messages between the ranks, which takes the other engine from a batch on; ``yields``: the
    batches pause while a message it announced is under way."""

    def __init__(self, flag: int, flag_dev: int, engine: int, other: OrderedCopier, yields: bool = True, batches: bool = False) -> None:
        self._copier, self._flag_dev, self._count = OrderedCopier(flag, batches), flag_dev, 0
        self._other, self._beside = other, other.handle if yields else 0
        self._copier.engine = engine

    def copy(self, dst: torch.Tensor, src: torch.Tensor, sizes: torch.Tensor) -> int:
        """Queue a batch (int64 tables) behind the current stream's work; the ticket ``wait`` takes."""
        self._count += 1
        self._other.engine = 3 - self._copier.engine
        self._copier.copy(dst, src, sizes, to_host=False, first=self._count, each=False, beside=self._beside)
        return self._count

    def wait(self, ticket: int) -> None:
        """The current stream waits for a batch and those before it."""
        self._copier.wait(self._flag_dev, ticket)

    def close(self) -> None:
        self._copier.close()


class ManyCopies(CopyBatches):
    """CopyBatches for hundreds of copies of a few hundred KiB, in the runtime's batch call: 26 GB/s where a call per copy
    gives 15. That call always takes engine 1. ``ok``: the runtime has it."""

    def __init__(self, flag: int, flag_dev: int, other: OrderedCopier, yields: bool = True) -> None:
        super().__init__(flag, flag_dev, 1, other, yields, batches=True)
        self.ok = bool(self._copier._m.has_batch(self._copier.handle))

    def copy(self, dst: torch.Tensor, src: torch.Tensor, sizes: torch.Tensor) -> int:
        self._count += 1
        self._other.engine = 2
        self._copier._m.batch(self._copier.handle, self._copier._anchor, dst, src, sizes, self._count, self._beside)
        return self._count
