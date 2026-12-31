"""The prefill VRAM guard: the cap that follows the card, the tokens a chunk may hold, the ranks' common answer.

CPU-only: the card is a fake whose figures the tests move, as a desktop program started beside the server would.
"""
from __future__ import annotations

import pytest
import torch

from freetoken.engine import vram_guard as vg

MIB = 1 << 20


class FakeCard:
    """A 24 GiB card: ``other`` is what the driver counts outside this process, ``reserved``/``allocated`` torch's own."""

    def __init__(self, other=1800, reserved=20000, allocated=19900, private=0):
        self.total = 24560 * MIB
        # ``private``: the CUDA graphs' pools, reserved and never in memory_allocated
        self.other, self.reserved, self.allocated, self.private = other * MIB, (reserved + private) * MIB, allocated * MIB, private * MIB
        self.fraction = None
        self.released = 0

    def patch(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (self.total - self.reserved, self.total))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: self.reserved)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: self.allocated)
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d=None: self.allocated + self.peak)
        monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _d=None: None)
        monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, _d=None: setattr(self, "fraction", f))
        monkeypatch.setattr(vg, "vram_used_by_driver", lambda _d: self.other + self.reserved)
        monkeypatch.setattr(vg, "release_cached_vram", self._release)
        self.peak = 0
        return self

    def _release(self):
        self.released += 1
        self.reserved = self.allocated + self.private


def _guard(monkeypatch, **card):
    fake = FakeCard(**card).patch(monkeypatch)
    cap = vg.VramCap(torch.device("cpu"), 512 * MIB)
    cap.measure_held()
    cap.refresh(min_move=0)
    fake.released = 0
    logs = []
    return fake, cap, vg.PrefillVramGuard(cap, None, 0, 1, logs.append, per_token=40 << 10, fixed=768 * MIB), logs


def test_fit_tokens_and_rank_fit():
    assert vg.fit_tokens(1408 * MIB, 768 * MIB, 40 << 10) == 16384
    assert vg.fit_tokens(700 * MIB, 768 * MIB, 40 << 10) == 0
    assert vg.fit_tokens(1 << 30, 0, 0) == 1 << 30  # no estimate: no limit
    # a card with the room for the smallest chunk reads at least the floor, whatever the estimate says
    assert vg.rank_fit(600 * MIB, 768 * MIB, 40 << 10, 1024) == 1024
    assert vg.rank_fit(vg.MIN_RUN - 1, 768 * MIB, 40 << 10, 1024) == vg.TINY
    assert vg.rank_fit(vg.TINY_RUN - 1, 768 * MIB, 40 << 10, 1024) == -1


def test_chunk_budget_rounds_down_and_keeps_tiny_and_zero():
    assert vg.chunk_budget(1 << 30, 16384, 1024) == 16384
    assert vg.chunk_budget(7300, 16384, 1024) == 7168
    assert vg.chunk_budget(vg.TINY, 16384, 1024) == vg.TINY
    assert vg.chunk_budget(-1, 16384, 1024) == 0


def test_free_vram_takes_the_drivers_count(monkeypatch):
    fake = FakeCard(other=1600, reserved=0, allocated=0).patch(monkeypatch)
    # HIP sees the whole card free; the driver counts a desktop's 1.6 GiB
    assert vg.free_vram(torch.device("cpu")) == fake.total - 1600 * MIB
    monkeypatch.setenv("FREETOKEN_VRAM_PLAN_DRIVER", "0")
    assert vg.free_vram(torch.device("cpu")) == fake.total


def test_the_plan_waits_for_the_drivers_count(monkeypatch):
    # 1,212 MiB given back a moment ago, still in the driver's count at the first read
    counts = [6045, 4831, 4831, 4831]
    fake = FakeCard(other=0, reserved=4458, allocated=4415).patch(monkeypatch)
    monkeypatch.setattr(vg, "vram_used_by_driver", lambda _d: (counts.pop(0) if len(counts) > 1 else counts[0]) * MIB)
    monkeypatch.setattr(vg.time, "sleep", lambda _s: None)
    assert vg.settled_free_vram(torch.device("cpu")) == fake.total - 4831 * MIB


def test_a_count_that_never_stands_still_does_not_hold_the_start(monkeypatch):
    FakeCard().patch(monkeypatch)
    used, clock = [9000], [0.0]
    monkeypatch.setattr(vg, "vram_used_by_driver", lambda _d: used.__setitem__(0, used[0] - 1) or used[0] * MIB)
    monkeypatch.setattr(vg.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(vg.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    vg.settled_free_vram(torch.device("cpu"))
    assert clock[0] <= 3.5


def test_cap_follows_what_lives_outside_torch(monkeypatch):
    fake, cap, guard, _ = _guard(monkeypatch)
    assert cap.cap == fake.total - 1800 * MIB - 512 * MIB
    fake.reserved = 21500 * MIB  # 1.6 GiB of blocks cached by a prefill since
    assert guard.budget(16384) == 16384  # 2,348 MiB of headroom: a whole chunk
    fake.other += 1300 * MIB  # a program started beside the server
    budget = guard.budget(16384)
    assert cap.cap == fake.total - 3100 * MIB - 512 * MIB
    assert 1024 <= budget < 16384 and budget % 1024 == 0
    # the allocator held blocks above the new cap: they went back to the driver
    assert fake.released == 1 and fake.reserved == fake.allocated
    fake.other -= 1300 * MIB  # and gone again
    assert guard.budget(16384) == 16384


def test_the_graphs_pools_are_not_room_for_a_prefill(monkeypatch):
    # 988 MiB between the cap and the allocated bytes, 544 of them the graphs': a 5,120-token chunk (968 MiB planned)
    # does not fit, whatever memory_allocated says
    fake, cap, guard, _ = _guard(monkeypatch, other=7465, reserved=15594, allocated=15594, private=544)
    assert cap.cap - fake.allocated == 989 * MIB and cap.held == 544 * MIB
    assert cap.headroom() == 445 * MIB
    assert guard.budget(16384) == vg.TINY


def test_small_moves_leave_the_cap_alone(monkeypatch):
    fake, cap, _, _ = _guard(monkeypatch)
    before, fraction = cap.cap, fake.fraction
    fake.other += 32 * MIB
    assert cap.refresh() == before and fake.fraction == fraction


def test_starved_card_reads_tiny_chunks_then_nothing(monkeypatch):
    fake, cap, guard, logs = _guard(monkeypatch)
    fake.other = (fake.total - 512 * MIB - fake.allocated) - 400 * MIB  # 400 MiB of headroom left
    assert guard.budget(16384) == vg.TINY
    fake.other += 300 * MIB  # 100 MiB
    assert guard.budget(16384) == 0
    assert "not enough free VRAM" in guard.starved_reason()
    assert any(line.startswith("no prefill") for line in logs)


def test_a_chunk_close_to_its_estimate_raises_it(monkeypatch):
    fake, _, guard, logs = _guard(monkeypatch)
    guard.begin()
    fake.peak = 1225 * MIB  # the 16,384-token chunk measured: under 1,408 planned by more than the slack
    guard.end(16384, 1)
    assert guard.fixed == 768 * MIB and not logs
    guard.begin()
    fake.peak = 1306 * MIB  # a start's first chunk: within the slack
    guard.end(16384, 1)
    assert guard.fixed == 768 * MIB + (1306 * MIB + vg.SLACK - 1408 * MIB)
    assert logs and "estimate raised" in logs[0]


def test_measure_only_never_shrinks(monkeypatch):
    monkeypatch.setenv("FREETOKEN_PREFILL_VRAM_GUARD", "measure")
    fake, _, guard, _ = _guard(monkeypatch)
    fake.other += 2000 * MIB
    assert guard.budget(16384) == 16384
