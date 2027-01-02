"""The dense weights into the page cache while the server still imports its modules.

A start spends its first ten seconds or so on imports, with an idle drive, and then reads the dense weights through
safetensors' memory map, one page fault after the other. ``ft serve`` asks for them before its own imports (so this
module needs neither PyTorch nor safetensors): the ranks then find them in RAM. The experts are left out (their reader
bypasses the page cache), and so is the n-gram table of the Qwen models, which a server may never load. The expert
reader keeps the drive busy to the last request, so it starts once ``finish_dense`` has found everything here read.
FREETOKEN_WARM_DENSE=0 leaves the reads to the ranks."""

from __future__ import annotations

import glob
import json
import mmap
import os
import struct
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

_STEP = 4 << 20
_THREADS = 6
_LIMIT = 24 << 30  # more than any dense part served so far; past it the files are left to the loader
_RANGES_ENV = "FREETOKEN_DENSE_RANGES"  # internal: what the server's first process found, for its ranks


def _left_out(name: str) -> bool:
    # Mistral's MTP experts are read through a memory map, not by the expert reader
    return ".experts." in name and not name.startswith("mtp_layers.") or "ngram_embedding" in name


def _shards(folder: str) -> list[str]:
    for index in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        if os.path.exists(os.path.join(folder, index)):
            with open(os.path.join(folder, index), encoding="utf-8") as f:
                return [os.path.join(folder, shard) for shard in sorted(set(json.load(f)["weight_map"].values()))]
    return sorted(glob.glob(f"{glob.escape(folder)}/*.safetensors"))


def _ranges(folder: str) -> list[tuple[str, int, int]]:
    out = []
    for path in _shards(folder):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        wanted = [(name, meta) for name, meta in header.items() if name != "__metadata__" and not _left_out(name)]
        for name, meta in sorted(wanted, key=lambda kv: kv[1]["data_offsets"][0]):
            begin, end = (8 + n + o for o in meta["data_offsets"])
            if out and out[-1][0] == path and begin - out[-1][2] < _STEP:
                out[-1] = (path, out[-1][1], end)
            else:
                out.append((path, begin, end))
    return out


def _available() -> int:
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:")) * 1024


def known_ranges(folder: str) -> list:
    """The byte ranges of the dense weights of ``folder``, if this start has looked for them."""
    kept = json.loads(os.environ.get(_RANGES_ENV, "null"))
    return kept["ranges"] if kept and kept["folder"] == folder else []


def keep_ranges(folder: str, ranges: list) -> None:
    os.environ[_RANGES_ENV] = json.dumps({"folder": folder, "ranges": ranges})


def _warm(folder: str) -> int:
    ranges = known_ranges(folder) or _ranges(folder)
    keep_ranges(folder, ranges)
    total = sum(end - begin for _, begin, end in ranges)
    if not total or total > min(_LIMIT, _available() // 4):
        return 0
    local = threading.local()

    def read(job: tuple[int, int, int]) -> None:
        if not hasattr(local, "buf"):
            local.buf = mmap.mmap(-1, _STEP)
        fd, offset, size = job
        os.preadv(fd, [memoryview(local.buf)[:size]], offset)

    fds = {path: os.open(path, os.O_RDONLY) for path in {r[0] for r in ranges}}
    try:
        with ThreadPoolExecutor(_THREADS, thread_name_prefix="warm-dense") as pool:
            jobs = [(fds[path], o, min(_STEP, end - o)) for path, begin, end in ranges for o in range(begin, end, _STEP)]
            list(pool.map(read, jobs))
    finally:
        for fd in fds.values():
            os.close(fd)
    return total


def _quietly(folder: str) -> None:
    try:
        _warm(folder)
    except Exception:  # noqa: BLE001 -- a hint: the loader reads the same files and reports what is wrong with them
        pass


def _wanted(folder: str | None) -> bool:
    return bool(folder) and os.environ.get("FREETOKEN_WARM_DENSE", "1") != "0" and os.path.isdir(folder)


def model_folder(argv: Sequence[str]) -> str | None:
    """The folder of the model named in the server's arguments, None when its weights are not to be read from one."""
    folder = None
    for i, arg in enumerate(argv):
        name, _, value = arg.partition("=")
        if name == "--dummy-weight":
            return None
        if name in ("--model", "--model-path"):
            folder = os.path.expanduser(value or next(iter(argv[i + 1 : i + 2]), ""))
    return folder if _wanted(folder) else None


def warm_dense(argv: Sequence[str]) -> threading.Thread | None:
    """Starts the reads for the model named in the server's arguments, in a daemon thread. Nothing depends on them."""
    folder = model_folder(argv)
    if folder is None:
        return None
    thread = threading.Thread(target=_quietly, args=(folder,), name="warm-dense", daemon=True)
    thread.start()
    return thread


def finish_dense(model_path: str) -> None:
    """Returns once the dense weights are in the page cache: reads them again, which costs a copy for what is there and
    waits for what another process is reading."""
    if _wanted(model_path):
        _quietly(model_path)


def drop_dense(model_path: str) -> None:
    """Gives back the pages ``warm_dense`` brought in, once the GPUs hold them: a server that fills the RAM has none to spare."""
    if not _wanted(model_path):
        return
    for path, begin, end in known_ranges(model_path):
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        os.posix_fadvise(fd, begin, end - begin, os.POSIX_FADV_DONTNEED)
        os.close(fd)


__all__ = ["drop_dense", "finish_dense", "keep_ranges", "known_ranges", "model_folder", "warm_dense"]
