"""Host memory the GPU maps is mlocked as soon as it is filled (FREETOKEN_MLOCK_EARLY), not only once the model is
loaded: a bank registered early in a load must not be moved by the kernel's compaction while the others are read."""
from __future__ import annotations

import os
import resource

import pytest
import torch

from freetoken.moe import host_banks as hb


class _Libc:
    def __init__(self, calls):
        self.calls = calls

    def mlock(self, addr, nbytes):
        self.calls.append(("mlock", addr.value, nbytes.value))
        return 0


@pytest.fixture
def calls(monkeypatch):
    out = []
    monkeypatch.setattr(hb.ctypes, "CDLL", lambda *a, **k: _Libc(out))
    monkeypatch.setattr(torch.version, "hip", "7.1", raising=False)
    monkeypatch.setattr(resource, "getrlimit", lambda _which: (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    monkeypatch.delenv("FREETOKEN_MLOCK", raising=False)
    monkeypatch.delenv("FREETOKEN_MLOCK_EARLY", raising=False)
    monkeypatch.delenv("FREETOKEN_SKIP_BANK_PIN", raising=False)
    return out


def test_locks_on_rocm_with_an_unlimited_memlock(calls):
    hb.lock_for_gpu(4096, 8192)
    assert calls == [("mlock", 4096, 8192)]


@pytest.mark.parametrize("env", ["FREETOKEN_MLOCK", "FREETOKEN_MLOCK_EARLY"])
def test_either_switch_turns_it_off(calls, monkeypatch, env):
    monkeypatch.setenv(env, "0")
    hb.lock_for_gpu(4096, 8192)
    assert calls == []


def test_not_with_a_finite_memlock_limit_nor_off_rocm(calls, monkeypatch):
    monkeypatch.setattr(resource, "getrlimit", lambda _which: (64 << 20, 64 << 20))
    hb.lock_for_gpu(4096, 8192)
    monkeypatch.setattr(resource, "getrlimit", lambda _which: (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    hb.lock_for_gpu(4096, 8192)
    hb.lock_for_gpu(4096, 0)
    assert calls == []


def test_a_bank_is_locked_before_the_driver_maps_it(calls, monkeypatch):
    monkeypatch.setattr(hb, "_BANK_COARSE", True)
    monkeypatch.setattr(hb, "_hip_register_coarse", lambda addr, nbytes: calls.append(("register", addr, nbytes)))
    bank = hb.HostBank((3, 1000), torch.uint8)
    bank.tensor.fill_(7)
    bank.pin()
    assert [c[0] for c in calls] == ["mlock", "register"]
    assert calls[0][1:] == calls[1][1:] == (bank.addr, 4096)  # the whole page-rounded buffer
    bank.pin()  # pinned once
    assert len(calls) == 2


def _locked(bank) -> int:
    """Bytes of the bank's map that are locked in RAM (the kernel's own count)."""
    inside, total = False, 0
    for line in open("/proc/self/smaps"):
        head = line.split()[0]
        if "-" in head and not head.endswith(":"):
            lo, hi = (int(x, 16) for x in head.split("-"))
            inside = bank.addr <= lo and hi <= bank.addr + len(bank._buf)
        elif inside and head == "Locked:":
            total += int(line.split()[1]) * 1024
    return total


@pytest.fixture
def unlimited(monkeypatch):
    """The early lock on, in a process whose real limit may be 8 MiB: the banks below are smaller."""
    if not os.path.exists("/proc/self/smaps") or not hasattr(hb.ctypes.CDLL(None), "mlock2"):
        pytest.skip("mlock2 is Linux's")
    monkeypatch.setattr(torch.version, "hip", "7.1", raising=False)
    monkeypatch.setattr(resource, "getrlimit", lambda _which: (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    for name in ("FREETOKEN_MLOCK", "FREETOKEN_MLOCK_EARLY", "FREETOKEN_SKIP_BANK_PIN", "FREETOKEN_BANK_PREFAULT"):
        monkeypatch.delenv(name, raising=False)


def test_pages_are_locked_as_they_come_and_once(unlimited, monkeypatch):
    again = []
    monkeypatch.setattr(hb, "lock_for_gpu", lambda *a: again.append(a))
    monkeypatch.setattr(hb, "_BANK_COARSE", True)
    monkeypatch.setattr(hb, "_hip_register_coarse", lambda *a: None)
    bank, other = hb.HostBank((1 << 20,), torch.uint8, backing="mmap"), hb.HostBank((1 << 20,), torch.uint8, backing="mmap")
    bank.lock_ahead()
    assert _locked(bank) == 0  # nothing is brought in by the call
    bank.tensor[: 1 << 19] = 1
    assert _locked(bank) == 1 << 19
    bank.tensor.fill_(7)
    bank.pin()
    assert _locked(bank) == 1 << 20 and not again and bool((bank.tensor == 7).all())
    other.tensor.fill_(7)
    other.pin()  # not asked for before its fill
    assert len(again) == 1


def test_a_released_bank_gives_its_locked_pages_back(unlimited):
    bank = hb.HostBank((2 << 20,), torch.uint8, backing="mmap")  # a private map, as the real ones are
    bank.lock_ahead()
    bank.tensor.fill_(7)
    assert _locked(bank) == 2 << 20
    bank.release()
    assert _locked(bank) == 0 and int(bank.tensor.max()) == 0


@pytest.mark.parametrize("labels, lock, want", [(None, True, True), (None, False, False), (["pinned", "pageable"], True, False)])
def test_only_banks_to_be_pinned_are_locked_ahead(unlimited, labels, lock, want):
    with hb.requested_residency(labels):
        banks = [hb.HostBank((1 << 20,), torch.uint8, backing="mmap") for _ in range(2)]
        pre = hb.Prefault([[b] for b in banks], lock=lock)
    for b in banks:
        b.tensor.fill_(1)
    pre.close()
    assert [_locked(b) == 1 << 20 for b in banks] == [want] * 2
    for b in banks:
        b.release()


def test_a_kernel_that_refuses_leaves_the_lock_to_the_end(unlimited, monkeypatch):
    monkeypatch.setenv("FREETOKEN_MLOCK_EARLY", "0")
    bank = hb.HostBank((4096,), torch.uint8, backing="mmap")
    bank.lock_ahead()
    assert not bank._ahead
