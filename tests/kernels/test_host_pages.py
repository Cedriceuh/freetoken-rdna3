"""Host memory in 2 MiB pages (kernel/host_pages.py)."""

import ctypes
import mmap
import sys

import pytest
import torch

from freetoken.kernel import host_pages
from freetoken.moe.host_banks import HostBank

pytestmark = pytest.mark.skipif(not host_pages.enabled(), reason="transparent huge pages are Linux's")
MIB = 1 << 20


def _addr(buf) -> int:
    return ctypes.addressof(ctypes.c_char.from_buffer(buf))


def _flags(addr: int) -> set[str]:
    """VmFlags of the map that holds ``addr``."""
    inside = False
    for line in open("/proc/self/smaps"):
        head = line.split()[0]
        if "-" in head and not head.endswith(":"):
            lo, hi = (int(x, 16) for x in head.split("-"))
            inside = lo <= addr < hi
        elif inside and head == "VmFlags:":
            return set(line.split()[1:])
    return set()


def test_the_map_has_the_size_asked_for_and_small_pages_at_its_tail():
    size = 7 * MIB + 3 * mmap.PAGESIZE
    buf = host_pages.anonymous(size)
    assert len(buf) == size
    addr = _addr(buf)
    if "hg" not in _flags(addr):
        pytest.skip("no transparent huge pages in this kernel")
    assert "hg" not in _flags(addr + size - 1)
    assert buf[:16] == bytes(16) and buf[-16:] == bytes(16)


def test_settled_pages_are_left_alone():
    buf = host_pages.anonymous(4 * MIB)
    addr = _addr(buf)
    host_pages.populate(addr, 4 * MIB, threads=2)
    buf[5 * MIB // 2] = 7
    host_pages.settle(addr, 4 * MIB)
    flags = _flags(addr)
    assert "hg" not in flags and "dc" in flags  # no khugepaged, not copied by a fork
    assert buf[5 * MIB // 2] == 7


def test_huge_pages_are_left_when_they_cost_too_much(monkeypatch):
    monkeypatch.setattr(host_pages, "_late", 0.0)
    monkeypatch.setattr(host_pages, "_BREAK_EVEN", float("inf"))  # every second is one too many
    monkeypatch.setattr(host_pages, "_PATIENCE", 0.0)
    buf = host_pages.anonymous(8 * MIB)
    addr = _addr(buf)
    assert host_pages.fault_in(addr, 4 * MIB) and host_pages._late > 0
    assert host_pages.fault_in(addr + 4 * MIB, 4 * MIB)
    assert "hg" not in _flags(addr + 4 * MIB) and buf[6 * MIB] == 0


def test_huge_pages_are_asked_for_while_the_kernel_has_the_blocks(monkeypatch):
    monkeypatch.setattr(host_pages, "_late", 0.0)
    asked = []
    monkeypatch.setattr(host_pages, "_in_blocks", lambda: asked.append(1) or host_pages._SPARE + 4 * MIB - 1)
    buf = host_pages.anonymous(8 * MIB)
    addr = _addr(buf)
    assert host_pages.fault_in(addr, 4 * MIB) and asked
    assert "hg" not in _flags(addr) and buf[MIB] == 0
    monkeypatch.setattr(host_pages, "_in_blocks", lambda: float("inf"))
    assert host_pages.fault_in(addr + 4 * MIB, 4 * MIB) and "hg" in _flags(addr + 4 * MIB)


def test_free_blocks_are_read_from_the_kernel(monkeypatch, tmp_path):
    table = tmp_path / "buddyinfo"
    table.write_text("Node 0, zone      DMA      0      0      0      0      0      0      0      0      1      2      2\n"
                     "Node 0, zone   Normal      9      9      9      9      9      9      9      9      9      3      1\n")
    real = open
    monkeypatch.setattr("builtins.open", lambda path, *a, **k: real(table if path == "/proc/buddyinfo" else path, *a, **k))
    assert host_pages._in_blocks() == 3 * 2 * MIB + 1 * 4 * MIB
    table.write_text("nothing known")
    assert host_pages._in_blocks() == float("inf")


def test_time_won_is_no_credit_and_a_new_block_starts_afresh(monkeypatch):
    monkeypatch.setattr(host_pages, "_late", 1.0)
    monkeypatch.setattr(host_pages, "_BREAK_EVEN", 1.0)  # any real step is far ahead
    buf = host_pages.anonymous(4 * MIB)
    assert host_pages.fault_in(_addr(buf), 4 * MIB) and host_pages._late == 0.0
    monkeypatch.setattr(host_pages, "_late", 99.0)
    host_pages.populate(_addr(buf), 4 * MIB, threads=1)
    assert host_pages._late == 0.0


def test_off_switch(monkeypatch):
    monkeypatch.setenv("FREETOKEN_HUGE_PAGES", "0")
    buf = host_pages.anonymous(4 * MIB)
    assert "hg" not in _flags(_addr(buf))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None, reason="registers with the HIP driver")
def test_the_gpu_reads_and_writes_a_large_block():
    from freetoken.kernel.host_mapped import _OWN_PAGES, host_mapped_empty

    n = _OWN_PAGES + 4096
    t = host_mapped_empty((n,), torch.uint8, torch.device("cuda:0"))
    want = torch.randint(0, 256, (n,), dtype=torch.uint8)
    t.copy_(want.cuda())
    assert torch.equal(t.cpu(), want)
    del t
    bank = HostBank((n,), torch.uint8, backing="mmap")
    bank.tensor.copy_(want)
    bank.pin()
    assert torch.equal(bank.tensor.cuda(), want.cuda())
    bank.unpin()
