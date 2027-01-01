"""Expert banks filled while the engine loads the dense weights (moe/early_load.py)."""

import threading
import time

import pytest
import torch

from freetoken.moe import early_load, host_banks
from freetoken.moe.expert_banks import _PackThreads


def test_result_opens_the_gpu_and_returns_the_banks():
    order = []

    def load():
        order.append("read")
        early_load.gpu_turn()
        order.append("gpu")
        return torch.is_inference_mode_enabled(), threading.current_thread().name

    job = early_load.EarlyLoad(load)
    time.sleep(0.1)
    assert order == ["read"]  # held until the engine asks
    assert job.result() == (True, "early-experts")
    assert order == ["read", "gpu"]


def test_result_raises_what_the_load_raised():
    def load():
        raise ValueError("expert rows missing")

    with pytest.raises(ValueError, match="rows missing"):
        early_load.EarlyLoad(load).result()


def test_outside_an_early_load_nothing_waits():
    assert early_load.current_gate() is None
    early_load.gpu_turn()


@pytest.fixture
def settled(monkeypatch):
    calls = []
    monkeypatch.setattr(host_banks.HostBank, "hold", lambda self: calls.append(("hold", self.nbytes)))
    monkeypatch.setattr(host_banks, "_settle", lambda bank, residency: calls.append((residency, bank.nbytes)))
    return calls


def _pipeline(calls, fail=False):
    """Three banks through a pipeline of an early load; what had been done to them before the gate opened."""
    def load():
        with host_banks.PinPipeline() as pins:
            for i in range(3):
                pins.submit(host_banks.HostBank((4096 * (i + 1),), torch.uint8, backing="mmap"))
            if fail:
                raise RuntimeError("bad shard")
        return list(calls)

    job = early_load.EarlyLoad(load)
    time.sleep(0.4)
    return list(calls), job


def test_banks_are_locked_early_and_registered_in_order_at_the_gate(settled):
    before, job = _pipeline(settled)
    assert before == [("hold", 4096), ("hold", 8192), ("hold", 12288)]
    job.result()
    assert settled[3:] == [("pinned", 4096), ("pinned", 8192), ("pinned", 12288)]


def test_a_failed_load_ends_without_the_gate(settled):
    _, job = _pipeline(settled, fail=True)
    assert not job._thread.is_alive()  # the pipeline's thread did not wait for the engine
    with pytest.raises(RuntimeError, match="bad shard"):
        job.result()
    assert all(kind == "hold" for kind, _ in settled)


def test_small_pieces_are_packed_by_one_thread():
    before = torch.get_num_threads()
    threads = _PackThreads()
    threads.fit({"codes": torch.empty(1 << 20, dtype=torch.uint8)})
    assert torch.get_num_threads() == 1
    threads.fit({"codes": torch.empty(65 << 20, dtype=torch.uint8)})
    assert torch.get_num_threads() == before
    threads.fit({"codes": torch.empty(1 << 20, dtype=torch.uint8)})
    threads.close()
    assert torch.get_num_threads() == before
