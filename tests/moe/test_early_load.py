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


def test_open_lets_the_load_go_on_before_the_banks_are_asked_for(monkeypatch):
    monkeypatch.setattr(early_load, "idle", threading.Event())
    at_the_gpu = threading.Event()

    def load():
        early_load.gpu_turn()
        at_the_gpu.set()
        return "banks"

    job = early_load.EarlyLoad(load)
    assert not at_the_gpu.wait(0.1)
    job.open()  # the encoder's first pass comes now, in the engine's thread
    assert at_the_gpu.wait(5) and not early_load.idle.is_set()
    assert job.result() == "banks" and early_load.idle.is_set()


def test_the_tokenizer_loads_once_the_engine_only_waits(monkeypatch):
    from freetoken.scheduler import scheduler

    monkeypatch.setattr(early_load, "idle", threading.Event())
    loaded = threading.Event()
    monkeypatch.setattr(scheduler, "load_tokenizer", lambda path: loaded.set() or f"tokenizer of {path}")
    job = scheduler._TokenizerLoad("/models/m")
    assert not loaded.wait(0.1)  # beside the dense weights it would only take the interpreter from them
    early_load.EarlyLoad(lambda: None).result()
    assert loaded.wait(5) and job.result() == "tokenizer of /models/m"


def test_a_tokenizer_that_does_not_load_stops_the_start(monkeypatch):
    from freetoken.scheduler import scheduler

    monkeypatch.setattr(early_load, "idle", threading.Event())  # never set: a start without an early load

    def broken(path):
        raise OSError("no tokenizer.json")

    monkeypatch.setattr(scheduler, "load_tokenizer", broken)
    with pytest.raises(OSError, match="tokenizer.json"):
        scheduler._TokenizerLoad("/models/m").result()


def test_the_thread_uses_the_card_of_its_creator(monkeypatch):
    """A fresh thread sits on device 0: the second rank's opened its queues on the first card."""
    used = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: used.append((threading.current_thread().name, device)))
    assert early_load.EarlyLoad(lambda: list(used)).result() == [("early-experts", 1)]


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
    assert threads.fit(1 << 20)
    assert torch.get_num_threads() == 1
    assert not threads.fit(65 << 20)
    assert torch.get_num_threads() == before
    threads.fit(1 << 20)
    threads.close()
    assert torch.get_num_threads() == before
