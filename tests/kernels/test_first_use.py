"""PyTorch's GPU code loaded while the engine waits for its experts (kernel/first_use.py)."""

import threading

import pytest
import torch

from freetoken.kernel import first_use
from freetoken.moe import early_load

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture
def idle(monkeypatch):
    event = threading.Event()
    monkeypatch.setattr(early_load, "idle", event)
    return event


def test_it_waits_for_the_engine_and_leaves_the_random_numbers_alone(monkeypatch, idle):
    ran = threading.Event()
    touch = first_use.touch
    monkeypatch.setattr(first_use, "touch", lambda device: (touch(device), ran.set()))
    torch.manual_seed(3)
    expect = torch.rand(4, device="cuda"), torch.rand(4)
    torch.manual_seed(3)
    job = first_use.start()
    assert not ran.wait(0.1)  # the dense weights are still loading
    idle.set()
    job.join()
    assert ran.is_set()
    assert torch.equal(torch.rand(4, device="cuda"), expect[0]) and torch.equal(torch.rand(4), expect[1])


def test_it_runs_on_its_creators_card(monkeypatch, idle):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    seen = []
    monkeypatch.setattr(first_use, "touch", lambda device: seen.append((device, torch.cuda.current_device())))
    idle.set()
    with torch.cuda.device(1):
        first_use.start().join()
    assert seen == [(1, 1)]


def test_a_failure_leaves_the_start_alone(monkeypatch, idle):
    def touch(device):
        raise RuntimeError("no such kernel")

    monkeypatch.setattr(first_use, "touch", touch)
    idle.set()
    first_use.start().join()


def test_it_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("FREETOKEN_FIRST_USE", "0")
    assert first_use.start() is None
