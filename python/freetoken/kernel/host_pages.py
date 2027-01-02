"""Private anonymous memory in 2 MiB pages, for the host memory a GPU reads and writes.

A bank or a K/V pool of tens of GiB takes the kernel, and then the GPU driver, one step a page: 6 GiB allocated by
``hipHostMalloc`` (4 KiB pages, one thread) took 4.3 s, the same 6 GiB faulted in as 2 MiB pages by four threads and
registered 0.35 s, with the same GPU read and write speeds (RX 7900 XT). FREETOKEN_HUGE_PAGES=0 goes back to the kernel's
default pages.

A host short of free 2 MiB blocks makes them by moving other pages, while the thread that asked waits: a server that
fills most of the RAM then loads slower than with small pages (63 GiB of experts in 75 s instead of 35). So
``fault_in`` asks for them only while the kernel has that many blocks (/proc/buddyinfo), and leaves them for good once they
have been slower than small pages, all steps of these counted, for ``_PATIENCE``."""

from __future__ import annotations

import ctypes
import functools
import mmap
import os
import sys
import threading
import time

HUGE = 2 << 20
MADV_POPULATE_WRITE = 23  # Linux 5.14
_STEP = 64 << 20
# what small pages come to, in bytes a second of one of four threads: 11 GiB a card of host K/V faulted in, locked and
# registered in 8.6 to 11.5 s, and the experts of two cards come from the drive no faster
_BREAK_EVEN = 0.45 * (1 << 30)
_PATIENCE = 2.0  # seconds, all threads together
_SPARE = 1 << 30  # blocks the other threads and ranks may take at the same moment

_late = 0.0
_late_lock = threading.Lock()


def enabled() -> bool:
    return sys.platform.startswith("linux") and hasattr(mmap, "MADV_HUGEPAGE") and os.environ.get("FREETOKEN_HUGE_PAGES", "1") != "0"


@functools.cache
def _libc() -> ctypes.CDLL:
    lib = ctypes.CDLL(None, use_errno=True)
    lib.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    return lib


def _in_blocks() -> float:
    """Bytes free in blocks of 2 MiB and more; no limit where the kernel does not say."""
    first = (HUGE // mmap.PAGESIZE).bit_length() - 1
    try:
        with open("/proc/buddyinfo") as f:
            zones = [line.split()[3:] for line in f]
        return sum(int(n) * mmap.PAGESIZE << order for zone in zones if not zone[0].startswith("DMA")
                   for order, n in enumerate(zone[1:]) if order >= first)
    except (OSError, ValueError, IndexError):
        return float("inf")


def anonymous(nbytes: int) -> mmap.mmap:
    """A lazy map of ``nbytes`` (a multiple of the page size) whose whole 2 MiB ranges are taken as huge pages.

    Private: a shared anonymous map is a tmpfs file to the kernel, which has its own setting for huge pages ("never" by
    default). The kernel aligns a map to 2 MiB when its size is a multiple of it, so the map is made so and cut back: the
    tail stays in small pages, and no more memory is used than asked for."""
    if nbytes < HUGE or not enabled():
        return mmap.mmap(-1, nbytes)
    buf = mmap.mmap(-1, -(-nbytes // HUGE) * HUGE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    if len(buf) != nbytes:
        buf.resize(nbytes)
    try:
        buf.madvise(mmap.MADV_HUGEPAGE, 0, nbytes // HUGE * HUGE)
    except OSError:  # a kernel without transparent huge pages
        pass
    return buf


def fault_in(addr: int, nbytes: int) -> bool:
    """Faults in the pages of a range about to be written; False when the kernel cannot (they come with the writes)."""
    global _late
    libc = _libc()
    huge = enabled() and nbytes >= HUGE
    if huge and (_late > _PATIENCE or _in_blocks() < nbytes + _SPARE):
        libc.madvise(addr, nbytes, mmap.MADV_NOHUGEPAGE)
        huge = False
    t0 = time.perf_counter()
    done = libc.madvise(addr, nbytes, MADV_POPULATE_WRITE) == 0
    if huge:
        with _late_lock:  # time won earlier is no credit: near the last free blocks every step costs seconds
            if _late <= _PATIENCE:
                _late = max(0.0, _late + time.perf_counter() - t0 - nbytes / _BREAK_EVEN)
    return done


def populate(addr: int, nbytes: int, threads: int = 8) -> bool:
    """Faults the pages in from ``threads`` threads; False when the kernel cannot and leaves them to the first use. Huge
    pages get a new chance: the memory has changed since the last large block. Eight threads: RAM the page cache holds
    comes back in small pages, 11 GiB in 2.4 s where four took 4."""
    global _late
    _late = 0.0
    offsets, lock, failed = iter(range(0, nbytes, _STEP)), threading.Lock(), []

    def work() -> None:
        while True:
            with lock:
                off = next(offsets, None)
            if off is None:
                return
            if not fault_in(addr + off, min(_STEP, nbytes - off)):
                failed.append(off)
                return

    pool = [threading.Thread(target=work, name=f"populate-{i}", daemon=True) for i in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    return not failed


def settle(addr: int, nbytes: int) -> None:
    """Before the GPU maps a private range: its pages stay where they are. khugepaged would gather small pages into huge
    ones, and a fork would mark them copy-on-write: both take the range from the GPU, whose queues stop meanwhile."""
    if enabled() and nbytes >= HUGE:
        _libc().madvise(addr, nbytes, mmap.MADV_NOHUGEPAGE)
        _libc().madvise(addr, nbytes, mmap.MADV_DONTFORK)


__all__ = ["HUGE", "anonymous", "enabled", "fault_in", "populate", "settle"]
