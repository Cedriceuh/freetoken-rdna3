"""Bank pages faulted in ahead of the fill (FREETOKEN_BANK_PREFAULT)."""

import ctypes
import mmap
import sys

import pytest
import torch

from freetoken.kernel import host_pages
from freetoken.moe import host_banks as hb

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="MADV_POPULATE_WRITE is Linux's")

PAGE = mmap.PAGESIZE


def _resident(bank) -> int:
    """Pages of the bank's map that are in memory (mincore)."""
    pages = (len(bank._buf) + PAGE - 1) // PAGE
    vec = (ctypes.c_ubyte * pages)()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    assert libc.mincore(bank.addr, len(bank._buf), vec) == 0
    return sum(v & 1 for v in vec)


def _banks(n=3, mib=3):
    return [hb.HostBank((mib << 20,), torch.uint8, backing="mmap") for _ in range(n)]


def _populate_supported() -> bool:
    probe = mmap.mmap(-1, PAGE)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    return libc.madvise(ctypes.addressof(ctypes.c_char.from_buffer(probe)), PAGE, host_pages.MADV_POPULATE_WRITE) == 0


def test_pages_are_in_memory_before_the_fill(monkeypatch):
    if not _populate_supported():
        pytest.skip("this kernel has no MADV_POPULATE_WRITE")
    monkeypatch.delenv("FREETOKEN_BANK_PREFAULT", raising=False)
    banks = _banks()
    assert sum(map(_resident, banks)) == 0  # lazy maps
    pre = hb.Prefault([[b] for b in banks])
    pre.reach(len(banks) - 1)
    for t in pre._threads:
        t.join()
    pre.close()
    assert all(_resident(b) == len(b._buf) // PAGE for b in banks)
    assert all(int(b.tensor.max()) == 0 for b in banks)  # still the zeroes of a fresh map


def test_a_fill_under_way_keeps_what_it_wrote(monkeypatch):
    monkeypatch.setenv("FREETOKEN_BANK_PREFAULT", "2")
    banks = _banks(n=4, mib=5)
    for i, b in enumerate(banks):
        b.tensor[: 1 << 20] = i + 1  # written before its pages are asked for
    pre = hb.Prefault([[b] for b in banks])
    for i, b in enumerate(banks):
        b.tensor[1 << 20 :] = i + 1
    pre.close()
    assert all(bool((b.tensor == i + 1).all()) for i, b in enumerate(banks))


def test_switch_off_and_pinned_banks_start_no_thread(monkeypatch):
    monkeypatch.setenv("FREETOKEN_BANK_PREFAULT", "0")
    banks = _banks()
    pre = hb.Prefault([[b] for b in banks])
    assert pre._threads == []
    pre.close()
    assert sum(map(_resident, banks)) == 0
    monkeypatch.setenv("FREETOKEN_BANK_PREFAULT", "4")
    for b in banks:
        b._pinned = True  # born registered: its pages are there already
    pre = hb.Prefault([[b] for b in banks])
    assert pre._threads == []
    pre.close()


def test_a_kernel_without_the_advice_leaves_the_fill_alone(monkeypatch):
    monkeypatch.setenv("FREETOKEN_BANK_PREFAULT", "2")
    monkeypatch.setattr(host_pages, "MADV_POPULATE_WRITE", 9999)  # EINVAL, as on a kernel before 5.14
    banks = _banks()
    pre = hb.Prefault([[b] for b in banks])
    pre.close()
    assert sum(map(_resident, banks)) == 0
    banks[0].tensor.fill_(7)
    assert int(banks[0].tensor.min()) == 7


def _settled(banks):
    import time

    last = -1
    for _ in range(100):  # until the threads have nothing left they may ask for
        time.sleep(0.05)
        now = sum(map(_resident, banks))
        if now == last:
            return
        last = now


def test_the_threads_stay_a_few_layers_ahead_of_the_fill(monkeypatch):
    if not _populate_supported():
        pytest.skip("this kernel has no MADV_POPULATE_WRITE")
    monkeypatch.delenv("FREETOKEN_BANK_PREFAULT", raising=False)
    banks = _banks(n=8, mib=2)
    full = len(banks[0]._buf) // PAGE
    pre = hb.Prefault([[b] for b in banks])
    ahead = hb.Prefault._AHEAD
    _settled(banks)
    assert [_resident(b) for b in banks] == [full] * (ahead + 1) + [0] * (8 - ahead - 1)  # the layer being filled and the next ones
    pre.reach(3)
    _settled(banks)
    assert [_resident(b) for b in banks] == [full] * (3 + ahead + 1) + [0] * (8 - 3 - ahead - 1)
    pre.reach(1)  # a piece of an earlier layer: nothing is given back, nothing more asked
    _settled(banks)
    assert sum(_resident(b) for b in banks) == full * (3 + ahead + 1)
    pre.close()  # the rest is left to the fill
    assert _resident(banks[-1]) == 0
