"""The process that reads the expert shards into memory the ranks share (see shared_read.py).

Run by path, without the package: it imports neither torch nor freetoken, so it starts in a few hundredths of a second
and its threads never wait for the interpreter lock of a rank that packs experts. (As threads of a rank they did: on
Qwen3.8-Flash-Next NVFP4 the drive gave 1.75 GB/s of its 3.5.)

It takes the list of segments on stdin, creates the buffers, reads the segments in order with O_DIRECT, and says on the
control page which buffer holds which one. A buffer is read into again once every rank has released it."""

from __future__ import annotations

import errno
import json
import mmap
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

BLK = 4096
MAX_SEGMENTS, MAX_BUFFERS, DECISIONS = 8192, 512, 16
POLL, LIVENESS = 0.0005, 0.5  # seconds: between two looks at the page, between two looks at the other processes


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
    OPEN, HEAD, READER_FAILED, READER_PID, READER_WORDS = range(5)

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


def serve(page: Page, job: dict) -> None:
    """``job``: files (paths), segments [file, first byte, [[lo, hi], ...]] with block-aligned bounds, capacity (bytes of
    a buffer), workers, chunk, ahead (segments read before the slowest rank is done with the one it is on)."""
    words, ranks, segments = page.words, range(page.ranks), job["segments"]
    maps: list[mmap.mmap] = []
    views: list[memoryview] = []
    holds: list[int] = []  # buffer -> segment it holds or is being given
    reading: deque = deque()
    sizes = [os.path.getsize(p) for p in job["files"]]
    fds: dict[int, int] = {}
    last_use = {seg[0]: i for i, seg in enumerate(segments)}

    def publish(block: bool = False) -> None:
        while reading and (block or all(f.done() for f in reading[0][2])):
            i, b, futures = reading.popleft()
            for f in futures:
                f.result()
            words[page.segments + i] = b
            words[page.reader + page.HEAD] = i + 1
            if last_use[segments[i][0]] == i:
                os.close(fds.pop(segments[i][0]))

    def buffer(i: int) -> int:
        for b, held in enumerate(holds):
            if held >= 0 and all(words[page.released + r * MAX_BUFFERS + b] == held + 1 for r in ranks):
                holds[b] = i
                return b
        b = len(maps)
        if b >= MAX_BUFFERS:
            raise RuntimeError(f"more than {MAX_BUFFERS} buffers in use")
        fd = os.memfd_create("freetoken-experts", os.MFD_CLOEXEC)
        os.ftruncate(fd, job["capacity"])
        maps.append(mmap.mmap(fd, job["capacity"]))
        views.append(memoryview(maps[b]))
        holds.append(i)
        words[page.buffers + 2 * b], words[page.buffers + 2 * b + 1] = fd, job["capacity"]
        return b

    with ThreadPoolExecutor(job["workers"]) as pool:
        for i, (file, first, spans) in enumerate(segments):
            page.wait(lambda: all(i - page.rank(r, page.FINISHED) <= job["ahead"] for r in ranks), f"part {i + 1} of {len(segments)}",
                      None, idle=publish)
            if file not in fds:
                fds[file] = _open(job["files"][file])
            for lo, hi in spans:  # cached copies of these bytes only: the ranks read the file's other tensors from the cache
                os.posix_fadvise(fds[file], lo, hi - lo, os.POSIX_FADV_DONTNEED)
            b = buffer(i)
            reading.append((i, b, [
                pool.submit(_read, fds[file], views[b][o - first:min(o + job["chunk"], hi) - first], o, sizes[file])
                for lo, hi in spans for o in range(lo, hi, job["chunk"])
            ]))
            if len(reading) > 1:  # two at once: the drive has the next one's reads queued when this one's run out
                while len(reading) > 1:
                    i0, b0, futures = reading[0]
                    for f in futures:
                        f.result()
                    publish()
            publish()
        publish(block=True)
    # the ranks open the buffers through this process
    page.wait(lambda: all(page.rank(r, page.ATTACHED) >= len(segments) for r in ranks), "end", None)


def main() -> None:
    fd, ranks = int(sys.argv[1]), int(sys.argv[2])
    page = Page(mmap.mmap(fd, Page.bytes(ranks)), ranks)
    page.words[page.reader + page.READER_PID] = os.getpid()
    try:
        serve(page, json.load(sys.stdin))
    except PeerFailed as exc:
        print(f"expert reader: {exc}", file=sys.stderr, flush=True)
        os._exit(1)
    except BaseException as exc:
        print(f"expert reader: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        page.words[page.reader + page.READER_FAILED] = 1
        os._exit(1)
    os._exit(0)  # the ranks hold the mappings that are still read from


if __name__ == "__main__":
    main()
