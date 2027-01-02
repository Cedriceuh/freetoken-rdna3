"""The process that reads the expert shards into memory the ranks share (see models/shared_read.py).

Run by path, without the package: it imports neither torch nor freetoken, so it starts in a few hundredths of a second
and its threads never wait for the interpreter lock of a rank that packs experts. (As threads of a rank they did: on
Qwen3.8-Flash-Next NVFP4 the drive gave 1.75 GB/s of its 3.5.)

It takes the list of segments on stdin, creates the buffers, reads the segments in order with O_DIRECT, and says on the
control page which buffer holds which one. A buffer is read into again once every rank has released it.

Started before the ranks exist (early_read.py), it first brings the dense weights into the page cache, then reads the
experts far ahead of them, then brings in what the ranks read last (a table they keep in RAM), and ends by itself when
nobody comes: the process that started it is gone, or a rank says so."""

from __future__ import annotations

import ctypes
import errno
import json
import mmap
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

BLK = 4096
MAX_SEGMENTS, MAX_BUFFERS, DECISIONS = 8192, 512, 16
POLL, LIVENESS = 0.0005, 0.5  # seconds: between two looks at the page, between two looks at the other processes


_libc = ctypes.CDLL(None)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]


class PeerFailed(RuntimeError):
    """Another process of a shared read stopped."""


def alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            return f.read().rpartition(b")")[2].split()[0] not in (b"Z", b"X")
    except OSError:
        return False


class Page:
    """The control page: 64-bit words, each written by one process only (a rank its own, the reader the rest)."""

    JOIN, DIGEST, FAILED, PID, ATTACHED, FINISHED, RANK_WORDS = range(7)
    OPEN, HEAD, READER_FAILED, READER_PID, DROPPED, DENSE_LOADED, READER_WORDS = range(7)

    def __init__(self, page: mmap.mmap, ranks: int):
        self.map, self.words, self.ranks = page, memoryview(page).cast("q"), ranks
        self.reader = ranks * self.RANK_WORDS
        self.decisions = self.reader + self.READER_WORDS
        self.segments = self.decisions + DECISIONS
        self.buffers = self.segments + MAX_SEGMENTS
        self.released = self.buffers + 2 * MAX_BUFFERS

    @classmethod
    def bytes(cls, ranks: int) -> int:
        words = ranks * cls.RANK_WORDS + cls.READER_WORDS + DECISIONS + MAX_SEGMENTS + (2 + ranks) * MAX_BUFFERS
        return (words * 8 + BLK - 1) // BLK * BLK

    def rank(self, r: int, word: int) -> int:
        return self.words[r * self.RANK_WORDS + word]

    def say(self, r: int, word: int, value: int) -> None:
        self.words[r * self.RANK_WORDS + word] = value

    def wait(self, ready, what: str, me: int | None, patience: float | None = None, idle=None, reader: bool = False) -> None:
        """Returns once ``ready()``; raises if another process failed or died. ``me``: this rank, None for the reader;
        ``reader``: the reader's own end counts too."""
        start = looked = time.monotonic()
        others = [r for r in range(self.ranks) if r != me]
        while not ready():
            now = time.monotonic()
            for r in others:
                if self.rank(r, self.FAILED):
                    raise PeerFailed(f"rank {r} stopped during the read of the experts ({what}): its own error is in the log")
            if reader and self.words[self.reader + self.READER_FAILED]:
                raise PeerFailed(f"the process that reads the experts failed ({what}): its error is in the log")
            if now - looked > LIVENESS:
                looked = now
                pids = [(f"rank {r}", self.rank(r, self.PID)) for r in others]
                if reader:
                    pids.append(("the process that reads the experts", self.words[self.reader + self.READER_PID]))
                for name, pid in pids:
                    if pid and not alive(pid) and not ready():
                        raise PeerFailed(f"{name} (process {pid}) died during the read of the experts ({what})")
            if patience is not None and now - start > patience:
                raise PeerFailed(f"no answer from the other ranks in {patience:.0f} s ({what}); FREETOKEN_SHARED_EXPERT_READ=0 "
                                 "gives each its own read")
            if idle is not None:
                idle()
            time.sleep(POLL)


def _open(path: str) -> int:
    try:
        return os.open(path, os.O_RDONLY | os.O_DIRECT)
    except OSError as exc:
        if exc.errno != errno.EINVAL:
            raise
        return os.open(path, os.O_RDONLY)  # a filesystem without direct I/O


def _read(fd: int, view: memoryview, offset: int, size: int) -> None:
    """``view`` from ``offset`` of the file (``size`` bytes long: the last block may be cut short)."""
    done = 0
    while done < len(view):
        n = os.preadv(fd, [view[done:]], offset + done)
        done += n
        if offset + done >= size:
            return
        if n <= 0 or done % BLK:
            raise OSError(f"short read: {n} bytes at {offset + done} of {size}")


class _Buffers:
    """The memory the parts of one read go into, as its control page names it."""

    KEEP = 4  # released buffers that keep their pages for the next parts
    EMPTY, EMPTYING = -1, -2  # in ``holds``: its pages were given back, or are being

    def __init__(self, page: Page, capacity: int):
        self.page, self.capacity = page, capacity
        self.maps: list[mmap.mmap] = []
        self.views: list[memoryview] = []
        self.holds: list[int] = []  # buffer -> part it holds or is being given

    def _released(self, b: int) -> bool:
        words, at, part = self.page.words, self.page.released + b, self.holds[b]
        if part < 0:
            return part == self.EMPTY
        return all(words[at + r * MAX_BUFFERS] == part + 1 for r in range(self.page.ranks))

    def take(self, part: int) -> int:
        free = sorted((b for b in range(len(self.maps)) if self._released(b)), key=lambda b: self.holds[b] < 0)
        if free:
            self.holds[free[0]] = part
            return free[0]
        b = len(self.maps)
        if b >= MAX_BUFFERS:
            raise RuntimeError(f"more than {MAX_BUFFERS} buffers in use")
        fd = os.memfd_create("freetoken-experts", os.MFD_CLOEXEC)
        os.ftruncate(fd, self.capacity)
        self.maps.append(mmap.mmap(fd, self.capacity))
        self.views.append(memoryview(self.maps[b]))
        self.holds.append(part)
        words = self.page.words
        words[self.page.buffers + 2 * b], words[self.page.buffers + 2 * b + 1] = fd, self.capacity
        return b

    def trim(self) -> None:
        """Gives one surplus buffer's pages back, in a thread. A read far ahead fills dozens of them, and the banks that take
        their place need the RAM."""
        if self.EMPTYING in self.holds:
            return
        full = [b for b, part in enumerate(self.holds) if part >= 0 and self._released(b)]
        if len(full) > self.KEEP:
            self.holds[full[-1]] = self.EMPTYING
            threading.Thread(target=self._empty, args=(full[-1],), daemon=True).start()

    def _empty(self, b: int) -> None:
        # not mmap.madvise: it keeps the interpreter lock, 130 ms for 512 MiB, and the threads that read wait for it (the
        # drive gave 1.85 GB/s of its 3.3)
        start = ctypes.addressof(ctypes.c_char.from_buffer(self.maps[b]))
        _libc.madvise(ctypes.c_void_p(start), ctypes.c_size_t(self.capacity), mmap.MADV_REMOVE)
        self.holds[b] = self.EMPTY


class _Cached:
    """Byte ranges of files, [path, begin, end], in the page cache until ``release``. Locked there until ``unlock``: a host
    whose RAM the page cache fills dropped the dense weights before the ranks came for them, and the drive, busy with the
    experts, took 9.5 s to read them again."""

    def __init__(self, ranges: list, threads: int = 16, lock: bool = True):
        self.ranges, self.maps, self.freeing = ranges, [], threading.Lock()
        step, jobs, local = 1 << 20, [], threading.local()
        fds = {path: os.open(path, os.O_RDONLY) for path, _, _ in ranges}

        def read(job: tuple[int, int, int, int | None]) -> None:
            if not hasattr(local, "buf"):
                local.buf = mmap.mmap(-1, step)
            fd, offset, size, at = job
            os.preadv(fd, [memoryview(local.buf)[:size]], offset)
            if at is not None:
                _libc.mlock(ctypes.c_void_p(at), ctypes.c_size_t(size))  # refused: they stay as long as there is room

        try:
            for path, begin, end in ranges:
                at, low = None, begin // BLK * BLK
                if lock:
                    at = _libc.mmap(None, end - low, mmap.PROT_READ, mmap.MAP_SHARED, fds[path], low)
                    if at == ctypes.c_void_p(-1).value:
                        at = None
                    else:
                        self.maps.append((at, end - low))
                jobs += [(fds[path], o, min(step, end - o), None if at is None else at + o - low) for o in range(begin, end, step)]
            with ThreadPoolExecutor(threads) as pool:
                list(pool.map(read, jobs))
        finally:
            for fd in fds.values():
                os.close(fd)

    def unlock(self) -> None:
        with self.freeing:
            maps, self.maps = self.maps, []
        for at, size in maps:
            _libc.munmap(ctypes.c_void_p(at), ctypes.c_size_t(size))

    def release(self) -> None:
        self.unlock()
        for path, begin, end in self.ranges:
            fd = os.open(path, os.O_RDONLY)
            os.posix_fadvise(fd, begin, end - begin, os.POSIX_FADV_DONTNEED)
            os.close(fd)


def _available() -> int:
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:")) * 1024


def serve(reads: list[tuple[Page, dict]], ahead: int, room: int = 0, spare=lambda: True, watch=None, after=None) -> None:
    """The reads one after the other, each a control page and its job: files (paths), segments [file, first byte,
    [[lo, hi], ...]] with block-aligned bounds, capacity (bytes of a buffer), workers, chunk. ``ahead``: segments read
    before the slowest rank is done with the one it is on, or more as long as they hold ``room`` bytes at most and the host
    has RAM to ``spare``. ``watch``: called while waiting. ``after``: called on a thread once the ranks hold all the parts."""
    pages = [page for page, _ in reads]
    buffers = [_Buffers(page, job["capacity"]) for page, job in reads]
    parts = [(k, i) for k, (_, job) in enumerate(reads) for i in range(len(job["segments"]))]
    upto = [0]  # bytes of the parts before each
    for k, i in parts:
        _, first, spans = reads[k][1]["segments"][i]
        upto.append(upto[-1] + max((hi for _, hi in spans), default=first) - first)
    last_use = {(k, reads[k][1]["segments"][i][0]): (k, i) for k, i in parts}
    sizes = [[os.path.getsize(p) for p in job["files"]] for _, job in reads]
    fds: dict[tuple[int, int], int] = {}
    reading: deque = deque()

    def publish(block: bool = False) -> None:
        while reading and (block or all(f.done() for f in reading[0][3])):
            k, i, b, futures = reading.popleft()
            for f in futures:
                f.result()
            page, file = pages[k], (k, reads[k][1]["segments"][i][0])
            page.words[page.segments + i] = b
            page.words[page.reader + page.HEAD] = i + 1
            if last_use[file] == (k, i):
                os.close(fds.pop(file))

    def idle() -> None:
        publish()
        for held in buffers:
            held.trim()
        if watch is not None:
            watch()

    def finished() -> int:
        return min(sum(page.rank(r, page.FINISHED) for page in pages) for r in range(pages[0].ranks))

    with ThreadPoolExecutor(max(job["workers"] for _, job in reads)) as pool:
        for at, (k, i) in enumerate(parts):
            page, job = reads[k]
            file, first, spans = job["segments"][i]
            page.wait(lambda: at - (done := finished()) <= ahead or upto[at + 1] - upto[done] <= room and spare(),
                      f"part {i + 1} of {len(job['segments'])}", None, idle=idle)
            if (k, file) not in fds:
                fds[k, file] = _open(job["files"][file])
            fd, size, chunk = fds[k, file], sizes[k][file], job["chunk"]
            for lo, hi in spans:  # cached copies of these bytes only: the ranks read the file's other tensors from the cache
                os.posix_fadvise(fd, lo, hi - lo, os.POSIX_FADV_DONTNEED)
            b = buffers[k].take(i)
            view = buffers[k].views[b]
            reading.append((k, i, b, [pool.submit(_read, fd, view[o - first:min(o + chunk, hi) - first], o, size)
                                      for lo, hi in spans for o in range(lo, hi, chunk)]))
            while len(reading) > 1:  # two at once: the drive has the next one's reads queued when this one's run out
                for f in reading[0][3]:
                    f.result()
                publish()
            idle()
        publish(block=True)
    for held in buffers:
        held.KEEP = 0  # no part to come
    # the ranks open the buffers through this process
    for page, job in reads:
        page.wait(lambda: all(page.rank(r, page.ATTACHED) >= len(job["segments"]) for r in range(page.ranks)), "end", None, idle=idle)
    if after is not None:
        last = threading.Thread(target=after, daemon=True)
        last.start()
        pages[-1].wait(lambda: not last.is_alive(), "end", None, idle=idle)


def _watch(pages: list[Page], owner: int, patience: float = 600.0):
    """Ends the process when its work is for nobody: its parent is gone, a rank wants another read, none has come."""
    start = looked = time.monotonic()

    def look() -> None:
        nonlocal looked
        now = time.monotonic()
        if any(page.words[page.reader + page.DROPPED] for page in pages):
            os._exit(0)
        if now - looked > LIVENESS:
            looked = now
            if not alive(owner) or now - start > patience and not pages[0].rank(0, Page.PID):
                os._exit(0)

    return look


def main() -> None:
    """Arguments: the number of ranks, then the control pages' descriptors. On stdin: ``reads`` (one job a page), ``ahead``,
    and for a read started before the ranks ``room``, ``floor`` (RAM to leave the host), ``owner`` (the process it is
    started for), ``dense`` (byte ranges) and ``after`` (byte ranges, and the RAM to leave)."""
    ranks, pages = int(sys.argv[1]), []
    for fd in sys.argv[2:]:
        pages.append(Page(mmap.mmap(int(fd), Page.bytes(ranks)), ranks))
    try:
        job = json.load(sys.stdin)
        try:
            dense = _Cached(job.get("dense", []))
        except OSError:  # a hint: the ranks read the same files and report what is wrong with them
            dense = None
        floor, loaded = job.get("floor", 0), pages[0].reader + Page.DENSE_LOADED

        def hold() -> None:
            while not pages[0].words[loaded]:
                if _available() < floor:
                    dense.unlock()  # most of it is on the cards by then
                time.sleep(0.1)
            dense.release()

        holder = threading.Thread(target=hold, daemon=True)
        if dense is not None:
            holder.start()

        def after() -> None:
            # not before: beside the dense weights' way to the cards, the table's read holds them back
            last = job.get("after")
            try:
                if last and sum(end - begin for _, begin, end in last["ranges"]) + last["keep"] <= _available():
                    _Cached(last["ranges"], threads=4, lock=False)
            except OSError:
                pass

        serve(list(zip(pages, job["reads"])), job["ahead"], job.get("room", 0), lambda: _available() >= floor,
              _watch(pages, job["owner"]) if "owner" in job else None, after)
        if dense is not None and pages[0].words[loaded]:
            holder.join()
    except PeerFailed as exc:
        print(f"expert reader: {exc}", file=sys.stderr, flush=True)
        os._exit(1)
    except BaseException as exc:
        print(f"expert reader: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        for page in pages:
            page.words[page.reader + page.READER_FAILED] = 1
        os._exit(1)
    os._exit(0)  # the ranks hold the mappings that are still read from


if __name__ == "__main__":
    main()
