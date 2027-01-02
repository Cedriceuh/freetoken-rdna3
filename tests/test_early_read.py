"""The last start's reads repeated from a start's first second (freetoken/early_read.py)."""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import sys
import threading
import time
import zlib

import pytest
import torch
from safetensors.torch import save_file

from freetoken import early_read, page_cache
from freetoken.expert_reader import Page, _Buffers, _Cached, alive

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux") or not hasattr(os, "O_DIRECT"), reason="O_DIRECT")


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    for name in (early_read._PLAN_ENV, early_read._PAGES_ENV, page_cache._RANGES_ENV):
        monkeypatch.setenv(name, "")  # so that what the code sets is undone
        monkeypatch.delenv(name)
    for name in ("EARLY_READ", "WARM_DENSE", "SHARED_EXPERT_READ", "EARLY_EXPERTS"):
        monkeypatch.delenv(f"FREETOKEN_{name}", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


@pytest.fixture
def model(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    gen, weight_map = torch.Generator().manual_seed(0), {}
    for s in range(4):
        part = {f"layers.{s}.experts.{e}.up": torch.randint(0, 256, (300, 100 + s), dtype=torch.uint8, generator=gen) for e in range(20)}
        part[f"layers.{s}.norm"] = torch.ones(3)
        save_file(part, str(folder / f"m{s}.safetensors"))
        weight_map.update({n: f"m{s}.safetensors" for n in part})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return str(folder)


def _load(model: str, wanted=("0", "1", "2", "3")):
    """One rank's start: the experts of each half of the layers in a read of its own; each tensor's CRC."""
    from freetoken.models import shared_read
    from freetoken.models.weight import iter_expert_tensors_parallel

    shared = shared_read.connect(0, 1, None)
    under_way, crcs = shared.under_way, {}
    with shared_read.sharing(shared):
        for half in (wanted[:2], wanted[2:]):
            for name, t in iter_expert_tensors_parallel(model, lambda n: ".experts." in n and n.split(".")[1] in half):
                crcs[name] = zlib.crc32(t.numpy().tobytes())
                del t
    shared.finish(model)
    return under_way, crcs


def _cached(path: str) -> bool:
    """Whether every page of the file is in the page cache."""
    with open(path, "rb") as f:
        held = mmap.mmap(f.fileno(), 0, mmap.MAP_PRIVATE, mmap.PROT_READ | mmap.PROT_WRITE)
    pages = (ctypes.c_ubyte * ((len(held) + 4095) // 4096))()
    start = ctypes.addressof(ctypes.c_char.from_buffer(held))
    assert ctypes.CDLL(None).mincore(ctypes.c_void_p(start), ctypes.c_size_t(len(held)), pages) == 0
    return all(p & 1 for p in pages)


def _evict(path: str) -> None:
    fd = os.open(path, os.O_RDWR)
    os.fsync(fd)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def _gone(reader) -> bool:
    for _ in range(200):
        if not alive(reader.pid):
            return True
        time.sleep(0.05)
    return False


def test_the_second_start_repeats_the_first(model, monkeypatch):
    argv = ["--model", model]
    assert early_read.start(argv) is None
    page_cache.warm_dense(argv).join()
    under_way, first = _load(model)
    assert not under_way and len(first) == 80

    reader = early_read.start(argv)
    assert reader is not None and page_cache.known_ranges(model)
    launched = []
    monkeypatch.setattr(early_read, "launch", lambda *a: launched.append(a))
    under_way, second = _load(model)
    assert under_way and second == first and not launched
    assert _gone(reader)


def test_other_tensors_end_it_and_are_read_all_the_same(model):
    argv = ["--model", model]
    early_read.start(argv)
    _, first = _load(model)
    reader = early_read.start(argv)
    _, got = _load(model, wanted=("1", "2", "3", "0"))
    assert got == first and _gone(reader)
    # and the plan is now the new one
    plan = json.loads(open(os.environ[early_read._PLAN_ENV]).read())
    assert [os.path.basename(f) for f in plan["reads"][0][0]["files"]] == ["m1.safetensors", "m2.safetensors"]


def test_a_read_nobody_asks_for_ends(model):
    argv = ["--model", model]
    early_read.start(argv)
    _load(model)
    reader = early_read.start(argv)
    from freetoken.models import shared_read

    shared_read.connect(0, 1, None).finish(None)
    assert _gone(reader)


@pytest.mark.parametrize("change", ["argument", "setting", "checkpoint", "switched off", "broken plan"])
def test_only_the_same_start_is_repeated(model, monkeypatch, change):
    argv = ["--model", model]
    early_read.start(argv)
    _load(model)
    plan = os.environ[early_read._PLAN_ENV]
    if change == "argument":
        argv = [*argv, "--tp-size", "2"]
    elif change == "setting":
        monkeypatch.setenv("FREETOKEN_MTP", "1")
    elif change == "checkpoint":
        os.utime(os.path.join(model, "m1.safetensors"), ns=(1, 1))
    elif change == "switched off":
        monkeypatch.setenv("FREETOKEN_EARLY_READ", "0")
    else:
        open(plan, "w").write("{}")
    assert early_read.start(argv) is None
    assert early_read._PAGES_ENV not in os.environ


def test_released_buffers_give_their_pages_back_without_stopping_the_readers():
    size, count = 256 << 20, 2
    page = Page(mmap.mmap(-1, Page.bytes(1)), 1)
    held = _Buffers(page, size)
    held.KEEP = 0
    for part in range(count):
        b = held.take(part)
        held.maps[b].madvise(23)  # MADV_POPULATE_WRITE: its pages
    for b in range(count):
        page.words[page.released + b] = held.holds[b] + 1
    fds = [page.words[page.buffers + 2 * b] for b in range(count)]
    assert all(os.fstat(fd).st_blocks for fd in fds)

    stops, over = [], threading.Event()

    def tick():
        last = time.perf_counter()
        while not over.is_set():
            time.sleep(0.0002)
            now = time.perf_counter()
            stops.append(now - last)
            last = now

    other = threading.Thread(target=tick)
    other.start()
    began = time.perf_counter()
    while any(os.fstat(fd).st_blocks for fd in fds) and time.perf_counter() - began < 30:
        held.trim()
        time.sleep(0.0002)
    took = time.perf_counter() - began
    over.set()
    other.join()
    assert not any(os.fstat(fd).st_blocks for fd in fds)
    assert max(stops) < took / count / 2, (max(stops), took)
    while held.EMPTYING in held.holds:
        time.sleep(0.001)
    b = held.take(count)  # serves again
    assert b < count and not any(held.views[b][:4096])


@pytest.mark.parametrize("keep, held", [(0, True), (1 << 50, False)])
def test_what_is_read_last_follows_the_experts(model, tmp_path, keep, held):
    argv = ["--model", model]
    table = tmp_path / "table.bin"
    table.write_bytes(os.urandom(5 << 20))
    early_read.start(argv)
    _, first = _load(model)
    early_read.then([[str(table), 0, 5 << 20]], keep)
    _evict(str(table))
    if _cached(str(table)):
        pytest.skip("this filesystem keeps its pages")
    reader = early_read.start(argv)
    under_way, second = _load(model)
    assert under_way and second == first and _gone(reader)
    assert _cached(str(table)) == held
    # kept by the starts that repeat it, until one has none
    assert json.loads(open(os.environ[early_read._PLAN_ENV]).read())["after"]["keep"] == keep
    early_read.then([], keep)
    assert json.loads(open(os.environ[early_read._PLAN_ENV]).read())["after"] is None


def test_dense_pages_stay_until_they_are_let_go(tmp_path):
    path = tmp_path / "dense.bin"
    path.write_bytes(os.urandom(2 << 20))
    _evict(str(path))
    if _cached(str(path)):
        pytest.skip("this filesystem keeps its pages")
    dense = _Cached([[str(path), 5000, (1 << 20) + 11], [str(path), (1 << 20) + 11, 2 << 20]])
    _evict(str(path))  # what a host short of RAM does to them
    os.posix_fadvise(fd := os.open(path, os.O_RDONLY), 0, 4096, os.POSIX_FADV_WILLNEED)
    os.close(fd)
    assert _cached(str(path))
    dense.unlock()
    assert _cached(str(path))  # no longer held, still there
    dense.release()
    assert not _cached(str(path))


@pytest.mark.parametrize("word", [True, False])
def test_the_reader_keeps_the_dense_pages_until_the_ranks_have_them(model, tmp_path, monkeypatch, word):
    dense = tmp_path / "dense.bin"
    dense.write_bytes(os.urandom(2 << 20))
    argv = ["--model", model]
    early_read.start(argv)
    _load(model)
    plan = json.loads(open(os.environ[early_read._PLAN_ENV]).read())
    early_read._keep(os.environ[early_read._PLAN_ENV], {**plan, "dense": [[str(dense), 0, 2 << 20]]})
    _evict(str(dense))
    if _cached(str(dense)):
        pytest.skip("this filesystem keeps its pages")
    monkeypatch.setattr(early_read, "_ram", lambda: 0)  # no floor: the host running the tests may be full
    reader = early_read.start(argv)
    for _ in range(200):
        if _cached(str(dense)):
            break
        time.sleep(0.05)
    time.sleep(0.3)
    _evict(str(dense))
    assert _cached(str(dense)) and alive(reader.pid)
    from freetoken.models import shared_read

    shared = shared_read.connect(0, 1, None)
    if word:
        shared.dense_loaded()
        for _ in range(100):
            if not _cached(str(dense)):
                break
            time.sleep(0.05)
        assert not _cached(str(dense)) and alive(reader.pid)
    shared.finish(None)  # nobody asks for the experts
    assert _gone(reader)
    for _ in range(100):  # its first thread is seen dead before the last has let the memory go
        _evict(str(dense))
        if not _cached(str(dense)):
            break
        time.sleep(0.05)
    assert not _cached(str(dense))
