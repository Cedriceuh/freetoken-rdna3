"""One read of the experts, by a process of its own, for every tensor-parallel rank of the host.

Each rank keeps its own slice of every expert, in its own banks, but both slices sit in the same bytes of the
checkpoint: with a reader per rank the drive delivers the whole expert set once per rank (Qwen3.8-Flash-Next NVFP4:
136 GB read to fill 63 GiB of banks), and the reader's threads and the packing share one interpreter lock. Here one
process (expert_reader.py) reads each part of the shards with O_DIRECT into a memfd, every rank maps it and packs its
slice from it, and the buffer is read into again once no rank holds a tensor over it. A shard is read in parts of
SEGMENT bytes, so the buffers stay small whatever the size of the files (Mistral 5 Nano: shards of 18.6 GB). The banks
stay private to their rank: nothing changes in what they hold or how they are pinned.

The processes meet on a control page (a memfd too) and poll it: no collective runs, so a load may go on in a thread
while the engine uses the process groups. One that fails says so on the page and one that dies is seen missing from
/proc: the others raise instead of waiting for it.

The read may be under way before the ranks exist, repeated from the last start (early_read.py), each of its reads on a
control page of its own: the ranks that ask for the same bytes go on with it, and end it when they ask for others.

FREETOKEN_SHARED_EXPERT_READ=0 gives every rank its own reader thread again."""

from __future__ import annotations

import hashlib
import mmap
import os
import platform
import subprocess
import sys
import threading
from contextlib import contextmanager
from typing import Iterator

from freetoken import early_read
from freetoken.expert_reader import BLK, DECISIONS, MAX_BUFFERS, MAX_SEGMENTS, Page, PeerFailed, alive
from freetoken.utils import init_logger

logger = init_logger(__name__)

SEGMENT = 512 << 20
_AHEAD = 4
_JOIN_PATIENCE = 600.0  # a peer that never asks for the same read: a bug, not a slow disk


def segments_of(files: list[tuple[str, list[tuple[str, int, int]]]], limit: int = SEGMENT, gap: int = 1 << 20) -> list[tuple]:
    """The parts of a read: ``(file index, first byte, [[lo, hi], ...], [(name, begin, end), ...])``. ``files``: each path
    with the byte ranges of its wanted tensors. A part covers at most ``limit`` bytes of a file (one tensor at least) and
    reads its tensors' ranges widened to whole blocks, through holes smaller than ``gap``."""
    out = []
    for f, (_, tensors) in enumerate(files):
        names: list[tuple[str, int, int]] = []
        spans: list[list[int]] = []
        first = 0
        for name, begin, end in sorted(tensors, key=lambda t: t[1]):
            lo, hi = begin // BLK * BLK, (end + BLK - 1) // BLK * BLK
            if names and hi - first > limit:
                out.append((f, first, spans, names))
                names, spans = [], []
            if not names:
                first = lo
            if end > begin:
                if spans and lo - spans[-1][1] < gap:
                    spans[-1][1] = max(spans[-1][1], hi)
                else:
                    spans.append([lo, hi])
            names.append((name, begin, end))
        if names:
            out.append((f, first, spans, names))
    return out


class SharedRead:
    """The control page as one rank sees it; ``connect`` builds it."""

    def __init__(self, page: mmap.mmap, rank: int, size: int, fd: int | None, early: list[tuple[mmap.mmap, int]] = []):
        self.page, self.rank, self.size = Page(page, size), rank, size
        self._fd = fd  # rank 0 hands it to the reader
        self._early = [(Page(given, size), digest) for given, digest in early]  # the reads under way, in order
        self._planned = [digest for _, digest in early]
        self._first = self._early[0][0] if early else None
        self._done: list[tuple[dict, int]] = []
        self._rounds = self._decided = 0
        for p in (self.page, *(p for p, _ in self._early)):
            p.say(rank, Page.PID, os.getpid())

    @property
    def under_way(self) -> bool:
        """The experts are being read since the server's first second: what they take of the RAM is not to be counted twice."""
        return bool(self._early)

    def dense_loaded(self) -> None:
        """Every rank has the dense weights on its card: the reader under way gives their RAM back."""
        if self.rank == 0 and self._first is not None:
            self._first.words[self._first.reader + Page.DENSE_LOADED] = 1

    def fail(self) -> None:
        """This rank stops: the others and the reader are told, whichever page they look at."""
        for p in (self.page, *(p for p, _ in self._early)):
            p.say(self.rank, Page.FAILED, 1)

    def same(self, value: bool) -> bool:
        """Rank 0's ``value``, on every rank: what each would decide from its own reading of the host's memory. Called
        in the same order by all."""
        self._decided += 1
        at = self.page.decisions + self._decided % DECISIONS
        if self.rank == 0:
            self.page.words[at] = self._decided * 2 + bool(value)
            return bool(value)
        self.page.wait(lambda: self.page.words[at] >> 1 == self._decided, "choice of the reader", self.rank, _JOIN_PATIENCE)
        return bool(self.page.words[at] & 1)

    def read(self, files: list[tuple[str, list[tuple[str, int, int]]]], *, workers: int, chunk: int) -> "Round | None":
        """The read of ``files`` (see ``segments_of``) with the other ranks, or None when they did not all ask for the
        same one: each then reads for itself."""
        self._rounds += 1
        page, ranks = self.page, range(self.size)
        parts = segments_of(files)
        digest = int.from_bytes(hashlib.blake2b(repr([(files[p[0]][0], p[1:]) for p in parts]).encode(), digest_size=7).digest(), "little")
        for word in (Page.ATTACHED, Page.FINISHED):
            page.say(self.rank, word, 0)
        for b in range(MAX_BUFFERS):
            page.words[page.released + self.rank * MAX_BUFFERS + b] = 0
        page.say(self.rank, Page.DIGEST, digest)
        page.say(self.rank, Page.JOIN, self._rounds)
        page.wait(lambda: all(page.rank(r, Page.JOIN) >= self._rounds for r in ranks), "start", self.rank, _JOIN_PATIENCE)
        agreed = len({page.rank(r, Page.DIGEST) for r in ranks}) == 1 and 0 < len(parts) <= MAX_SEGMENTS
        reader, repeated = None, False
        if self.rank == 0:
            repeated = agreed and self._offered(digest)
            if not repeated:
                self._end_early()
            for word in (Page.HEAD, Page.READER_FAILED, Page.READER_PID):
                page.words[page.reader + word] = 0
            if agreed:
                capacity = max(max((hi for _, hi in spans), default=first) - first for _, first, spans, _ in parts) or BLK
                job = {"files": [os.path.abspath(path) for path, _ in files], "segments": [p[:3] for p in parts],
                       "capacity": capacity, "workers": workers, "chunk": chunk}
                self._done.append((job, digest))
                if not repeated:
                    reader = self._start(job)
            page.words[page.reader + Page.OPEN] = self._rounds * 2 + repeated
        else:
            page.wait(lambda: page.words[page.reader + Page.OPEN] >> 1 >= self._rounds, "start", self.rank, _JOIN_PATIENCE)
            repeated = bool(page.words[page.reader + Page.OPEN] & 1)
        if repeated:
            return Round(self, self._early.pop(0)[0], parts, None)
        self._early = []
        if not agreed:
            if parts:
                logger.warning("the ranks ask for different expert tensors, or for too many parts: each reads its own")
            return None
        return Round(self, page, parts, reader)

    def _start(self, job: dict) -> subprocess.Popen:
        return early_read.launch(self.size, [self._fd], {"reads": [job], "ahead": _AHEAD})

    def _offered(self, digest: int) -> bool:
        """The next read under way is this one, and its reader is well."""
        if not self._early or self._early[0][1] != digest:
            return False
        words, at = self._early[0][0].words, self._early[0][0].reader
        return not words[at + Page.READER_FAILED] and alive(words[at + Page.READER_PID])

    def _end_early(self) -> None:
        for p, _ in self._early:
            p.words[p.reader + Page.DROPPED] = 1

    def finish(self, model_path: str | None) -> None:
        """The experts are loaded: a read under way that nobody asked for ends, and the reads of this start are kept for
        the next one (``model_path``: None when they are not to be repeated)."""
        if self.rank == 0:
            self._end_early()
            if model_path is not None and [digest for _, digest in self._done] != self._planned:
                early_read.remember(model_path, self.size, self._done)
        self._early = []


class Round:
    """One read, as one rank sees it: iterate ``parts()``."""

    def __init__(self, shared: SharedRead, page: Page, parts: list[tuple], reader: subprocess.Popen | None):
        self._shared, self._page, self._parts, self._reader = shared, page, parts, reader
        self._maps: dict[int, mmap.mmap] = {}  # buffer -> this rank's mapping
        self._pending: list[tuple[int, int]] = []  # (part, buffer) this rank is done with, but may hold a tensor of
        self._taken = 0

    @property
    def buffers(self) -> int:
        return len(self._maps)

    def _sweep(self) -> None:
        """Tells the reader which buffers this rank holds no tensor over any more."""
        from .weight import _idle

        kept = []
        for part, b in self._pending:
            if _idle(self._maps[b]):
                self._page.words[self._page.released + self._shared.rank * MAX_BUFFERS + b] = part + 1
            else:
                kept.append((part, b))
        self._pending = kept

    def parts(self) -> Iterator[tuple[memoryview, int, list[tuple[str, int, int]]]]:
        """``(buffer, the file's byte at its start, [(name, begin, end), ...])`` of each part, in order. The tensors may
        outlive the turn of the loop (an expert that goes on in the next part): the buffer waits for them."""
        page = self._page
        for i, (_, first, _, names) in enumerate(self._parts):
            page.wait(lambda: page.words[page.reader + Page.HEAD] > i, f"part {i + 1} of {len(self._parts)}", self._shared.rank,
                      idle=self._sweep, reader=True)
            b = page.words[page.segments + i]
            if b not in self._maps:
                at = page.buffers + 2 * b
                self._maps[b] = early_read.map_peer(page.words[page.reader + Page.READER_PID], page.words[at], page.words[at + 1])
            page.say(self._shared.rank, Page.ATTACHED, i + 1)
            view = memoryview(self._maps[b])
            yield view, first, names
            del view
            self._pending.append((i, b))
            self._taken = i + 1
            page.say(self._shared.rank, Page.FINISHED, i + 1)
            self._sweep()

    def close(self) -> None:
        """A rank that stops before the end tells the others. The buffers are unmapped in a thread: gigabytes each."""
        if self._taken < len(self._parts):
            self._page.say(self._shared.rank, Page.FAILED, 1)
            self._shared.fail()
        maps, self._maps, self._pending = list(self._maps.values()), {}, []

        def unmap() -> None:
            from .weight import _idle

            for buf in maps:
                if _idle(buf):
                    buf.close()  # one still read from goes with its last tensor
            if self._reader is not None:
                self._reader.wait()

        threading.Thread(target=unmap, name="expert-buffers-close", daemon=True).start()


def _possible() -> bool:
    return (os.environ.get("FREETOKEN_SHARED_EXPERT_READ", "1") != "0" and sys.platform.startswith("linux")
            # the page's words are published in program order: x86 stores keep it, and Python has no fence to ask for it
            and platform.machine() in ("x86_64", "AMD64") and hasattr(os, "memfd_create") and hasattr(os, "O_DIRECT"))


def connect(rank: int, size: int, group) -> SharedRead | None:
    """This rank's end of the control page, or None when the ranks cannot share memory. Collective over ``group`` (a CPU
    process group) when there are several: all call it at the same point, before any of them reads."""
    possible, nbytes = _possible(), Page.bytes(size)
    page = fd = None
    if possible and rank == 0:
        fd = os.memfd_create("freetoken-expert-read", os.MFD_CLOEXEC)
        os.ftruncate(fd, nbytes)
        page = mmap.mmap(fd, nbytes)
    try:
        early = early_read.pages(size) if possible else []
    except OSError:
        early = []
    if size == 1:
        return SharedRead(page, 0, 1, fd, early) if possible else None
    import torch.distributed as dist

    def gather(value) -> list:
        out: list = [None] * size
        dist.all_gather_object(out, value, group=group)
        return out

    offers = gather((os.getpid(), fd) if possible else None)
    try:
        if None not in offers and rank != 0:
            page = early_read.map_peer(*offers[0], nbytes)
    except OSError as exc:
        logger.warning(f"rank {rank} cannot map rank 0's memory ({exc}): each rank reads the experts for itself")
    seen = gather((page is not None, len(early)))
    shared = SharedRead(page, rank, size, fd, early) if page is not None else None
    if shared is not None and len(set(seen)) != 1:
        shared.finish(None)  # a read under way that one of the ranks cannot see
    return shared if all(mapped for mapped, _ in seen) else None


_local = threading.local()


def current() -> SharedRead | None:
    """What ``iter_expert_tensors_parallel`` reads through in this thread, set by the engine around the expert load."""
    return getattr(_local, "shared", None)


@contextmanager
def sharing(shared: SharedRead | None):
    before, _local.shared = current(), shared
    try:
        yield
    finally:
        _local.shared = before


__all__ = ["PeerFailed", "Round", "SharedRead", "connect", "current", "segments_of", "sharing"]
