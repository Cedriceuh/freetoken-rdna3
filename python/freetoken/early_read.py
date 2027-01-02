"""The drive at work from a start's first second (FREETOKEN_EARLY_READ, default 1).

The ranks know which tensors they need once they have imported PyTorch, set up their process groups and built the model:
ten seconds or more with an idle drive, which then delivers the experts for as long as the whole rest of the start. What
they read does not change from one start to the next, so it is written down once it is done (``remember``: in the cache
directory, under the server's arguments and settings and the sizes and dates of the checkpoint's files), and ``ft serve``
starts the expert reader with it before its own imports (``start``; this module needs neither PyTorch nor safetensors): the
dense weights into the page cache, then the experts into memory the ranks will map, up to a third of the free RAM ahead of
them, then what a rank will keep in RAM once its model is up (``then``: Qwen4's n-gram table), into the page cache again. The ranks take that read over when it is the one they ask for, byte range by byte
range; else they end it and read for themselves (models/shared_read.py)."""

from __future__ import annotations

import glob
import hashlib
import json
import mmap
import os
import subprocess
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

from freetoken import expert_reader, page_cache
from freetoken.expert_reader import Page

# internal, for the ranks: where this start's plan is kept, and the control pages of the read under way
_PLAN_ENV, _PAGES_ENV = "FREETOKEN_EARLY_READ_PLAN", "FREETOKEN_EARLY_READ_PAGES"
_FORMAT = 1


def enabled() -> bool:
    return sys.platform.startswith("linux") and all(os.environ.get(f"FREETOKEN_{name}", "1") != "0" for name in
                                                    ("EARLY_READ", "WARM_DENSE", "SHARED_EXPERT_READ", "EARLY_EXPERTS"))


def _plan_path(argv: Sequence[str], model: str) -> Path | None:
    files = sorted(glob.glob(f"{glob.escape(model)}/*.safetensors"))
    if not files:
        return None
    settings = sorted((k, v) for k, v in os.environ.items() if k.startswith("FREETOKEN_") and k != page_cache._RANGES_ENV)
    digest = hashlib.sha256(repr((_FORMAT, list(argv), settings)).encode())
    for path in files:
        st = os.stat(path)
        digest.update(repr((path, st.st_size, st.st_mtime_ns)).encode())
    folder = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "freetoken" / "read-plans"
    return folder / f"{digest.hexdigest()[:32]}.json"


def remember(model: str, ranks: int, reads: list[tuple[dict, int]]) -> None:
    """``reads``: the jobs of this start's reader, in order, each with the digest the ranks know it by."""
    path = os.environ.get(_PLAN_ENV)
    if path and reads:
        _keep(path, {"ranks": ranks, "dense": page_cache.known_ranges(model), "reads": reads})


def then(ranges: list[list], keep: int) -> None:
    """The byte ranges [path, begin, end] this start reads last, for the next one to bring in behind the experts where that
    leaves ``keep`` bytes of RAM available; none: it is not to."""
    path = os.environ.get(_PLAN_ENV)
    if not path:
        return
    try:
        plan = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):  # this start has kept none
        return
    after = {"ranges": ranges, "keep": keep} if ranges else None
    if plan.get("after") != after:
        _keep(path, {**plan, "after": after})


def _keep(path: str, plan: dict) -> None:
    part = f"{path}.{os.getpid()}"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(part, "w", encoding="utf-8") as f:
            json.dump(plan, f)
        os.replace(part, path)
    except OSError:  # a read-only home: the next start reads as this one did
        pass


def _ram() -> int:
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _free_ram() -> int:
    """What the host, and the container, have left."""
    free = page_cache._available()
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if limit != "max":
            free = min(free, int(limit) - int(Path("/sys/fs/cgroup/memory.current").read_text()))
    except (OSError, ValueError):
        pass
    return free


def start(argv: Sequence[str]) -> subprocess.Popen | None:
    """The read of the last start with these arguments, under way; None when there is none to repeat."""
    for name in (_PLAN_ENV, _PAGES_ENV):
        os.environ.pop(name, None)
    model = page_cache.model_folder(argv)
    if model is None or not enabled():
        return None
    try:
        path = _plan_path(argv, model)
        if path is None:
            return None
        os.environ[_PLAN_ENV] = str(path)
        plan = json.loads(path.read_text(encoding="utf-8"))
        jobs, digests = [job for job, _ in plan["reads"]], [digest for _, digest in plan["reads"]]
        fds = [os.memfd_create("freetoken-expert-read", os.MFD_CLOEXEC) for _ in jobs]
        for fd in fds:
            os.ftruncate(fd, Page.bytes(plan["ranks"]))
        reader = launch(plan["ranks"], fds, {"reads": jobs, "dense": plan["dense"], "owner": os.getpid(), "ahead": 4, "room": _free_ram() // 3,
                                             "floor": _ram() // 6, "after": plan.get("after")})
    except (OSError, ValueError, KeyError, TypeError):  # no plan yet, or not one of ours
        return None
    os.environ[_PAGES_ENV] = json.dumps({"owner": os.getpid(), "ranks": plan["ranks"], "pages": list(zip(fds, digests))})
    page_cache.keep_ranges(model, plan["dense"])
    threading.Thread(target=reader.wait, name="early-read", daemon=True).start()
    return reader


def launch(ranks: int, fds: list[int], job: dict) -> subprocess.Popen:
    """The reader's process over the control pages ``fds``, which then name it."""
    reader = subprocess.Popen([sys.executable, "-I", "-S", expert_reader.__file__, str(ranks), *map(str, fds)],
                              stdin=subprocess.PIPE, pass_fds=fds)
    for fd in fds:
        page = Page(mmap.mmap(fd, Page.bytes(ranks)), ranks)
        page.words[page.reader + Page.READER_PID] = reader.pid
    try:
        with reader.stdin as pipe:
            pipe.write(json.dumps(job).encode())
    except BrokenPipeError:
        pass  # it died at once: the ranks see it on /proc
    return reader


def pages(ranks: int) -> list[tuple[mmap.mmap, int]]:
    """A rank's view of the read under way: each control page and its digest. Raises OSError when they cannot be mapped."""
    given = json.loads(os.environ.get(_PAGES_ENV, "null"))
    if not given or given["ranks"] != ranks:
        return []
    return [(map_peer(given["owner"], fd, Page.bytes(ranks)), digest) for fd, digest in given["pages"]]


def map_peer(pid: int, fd: int, size: int) -> mmap.mmap:
    """The memory another process of this user holds as ``fd``."""
    mine = os.open(f"/proc/{pid}/fd/{fd}", os.O_RDWR | os.O_CLOEXEC)
    try:
        return mmap.mmap(mine, size)
    finally:
        os.close(mine)


__all__ = ["launch", "map_peer", "pages", "remember", "start", "then"]
