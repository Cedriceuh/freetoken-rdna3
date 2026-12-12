"""Host memory the GPU maps is mlocked as soon as it is filled (FREETOKEN_MLOCK_EARLY), not only once the model is
loaded: a bank registered early in a load must not be moved by the kernel's compaction while the others are read."""
from __future__ import annotations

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
