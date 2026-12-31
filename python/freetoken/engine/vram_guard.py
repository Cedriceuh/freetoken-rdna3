"""VRAM a prefill may take, decided when it is scheduled.

The cache plan leaves a prefill's temporaries the ``(1 - memory_ratio)`` headroom, measured at start. What the card
holds outside this process moves afterwards (a desktop's buffers on the card that drives the display: a browser, a
second screen), and a prefill chunk whose temporaries no longer fit raises an out-of-memory error in the middle of a
forward, which ends the rank and with it the server. Here each rank reads, before a prefill is scheduled, what its
allocator may still take (the cap follows the driver's count of the card), turns it into the number of tokens one chunk
can hold from the peaks its own prefills reached, and the ranks take the smallest: the chunk shrinks instead.
"""

from __future__ import annotations

import os
import time
from typing import Callable

import torch
from freetoken.utils import release_cached_vram

_MIB = 1 << 20
# What a prefill chunk is planned to take: FIXED + PER_TOKEN * tokens. Measured on Qwen3.8-Flash-Next NVFP4 (two
# cards, the same on both): 400 MiB at 1k tokens, 760 at 4k, 890 at 9.6k, 1,225 at 16,384, one sequence or several;
# Qwen4-35B-A3B: 310, 455, 710 and 1,030. The first prefill after a start keeps ~250 MiB more for good. The plan
# stays above those with SLACK to spare: an allocator this full fails a block with ~170 MiB unallocated under its cap.
FIXED = int(os.environ.get("FREETOKEN_PREFILL_VRAM_FIXED_MIB", "768")) << 20
PER_TOKEN = int(os.environ.get("FREETOKEN_PREFILL_VRAM_PER_TOKEN_KIB", "40")) << 10
SLACK = 160 * _MIB
# under MIN_RUN (the 1k-token chunk measured, 400 MiB, plus the slack) a rank reads TINY tokens at a time, and under
# TINY_RUN no prompt at all
MIN_RUN = 560 * _MIB
TINY, TINY_RUN = 256, int(os.environ.get("FREETOKEN_PREFILL_VRAM_MIN_MIB", "288")) << 20


def vram_used_by_driver(device: torch.device) -> int | None:
    """VRAM in use on the card as the driver counts it (every process, the desktop's buffers included), from sysfs;
    None where it cannot be read. On ROCm the free memory HIP reports leaves out the graphics stack's buffers: 0.66 to
    1.8 GiB of a desktop on the 7900 XTX that drives the display, the same day."""
    try:
        props = torch.cuda.get_device_properties(device)
        bdf = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        with open(f"/sys/bus/pci/devices/{bdf}/mem_info_vram_used") as f:
            return int(f.read())
    except (OSError, AttributeError, ValueError):
        return None


def free_vram(device: torch.device) -> int:
    """Free VRAM on the card: HIP's figure, less what only the driver counts (FREETOKEN_VRAM_PLAN_DRIVER=0: HIP's)."""
    free, total = torch.cuda.mem_get_info(device)
    if os.environ.get("FREETOKEN_VRAM_PLAN_DRIVER", "1") == "0":
        return free
    used = vram_used_by_driver(device)
    return free if used is None else max(min(free, total - used), 0)


def settled_free_vram(device: torch.device, pause: float = 0.2, patience: float = 3.0) -> int:
    """``free_vram`` once the driver's count stands still. VRAM just given back stays in it for some tens of ms (ROCm 10.2,
    plain segments): the plan of the expert cache read it 1.2 GiB short after the input table had moved to host memory."""
    free, end = free_vram(device), time.monotonic() + patience
    while time.monotonic() < end:
        time.sleep(pause)
        last, free = free, free_vram(device)
        if free <= last:
            break
    return free


def fit_tokens(headroom: int, fixed: int, per_token: int) -> int:
    """Tokens one prefill chunk can hold in ``headroom`` bytes when a chunk takes ``fixed + per_token * tokens``."""
    if per_token <= 0:
        return 1 << 30
    return max((headroom - fixed) // per_token, 0)


def rank_fit(headroom: int, fixed: int, per_token: int, floor: int) -> int:
    """Tokens this rank can read in one chunk with ``headroom`` bytes: the estimate's, at least ``floor`` while the
    card has MIN_RUN, TINY under it, -1 (no prompt) under TINY_RUN."""
    if headroom < TINY_RUN:
        return -1
    if headroom < MIN_RUN:
        return TINY
    return max(fit_tokens(headroom, fixed, per_token), floor)


def chunk_budget(fit: int, max_tokens: int, step: int) -> int:
    """The chunk the scheduler gets from the ranks' smallest answer: ``max_tokens`` when it fits, else ``fit`` rounded
    down to ``step`` (kept as it is under one step); 0 when a rank answered -1."""
    if fit < 0:
        return 0
    if fit >= max_tokens:
        return max_tokens
    return (fit // step) * step if fit >= step else fit


class VramCap:
    """The torch allocator's cap on one card: the card less what lives outside torch less the margin
    (FREETOKEN_VRAM_MARGIN_MIB). ``refresh`` reads the outside part again and moves the cap with it."""

    def __init__(self, device: torch.device, margin: int):
        self.device, self.margin = device, margin
        self.total = torch.cuda.mem_get_info(device)[1]
        self.cap = self.total
        self.outside = 0
        # reserved by the allocator, counted by the cap, and neither in memory_allocated nor given back with the
        # cached blocks: the private pools of the captured CUDA graphs (0.5-0.7 GiB a card), split remnants
        self.held = 0

    def measure_held(self) -> int:
        """Between two forwards: the cached blocks go back to the driver, what stays reserved over the allocated
        bytes is held for good."""
        release_cached_vram()
        self.held = max(0, torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device))
        return self.held

    def read_outside(self) -> int:
        free, total = torch.cuda.mem_get_info(self.device)
        used = max(total - free, vram_used_by_driver(self.device) or 0)
        return used - torch.cuda.memory_reserved(self.device)

    def refresh(self, min_move: int = 64 * _MIB) -> int:
        outside = self.read_outside()
        cap = self.total - outside - self.margin
        if abs(cap - self.cap) >= min_move:
            if torch.cuda.memory_reserved(self.device) > cap:
                # the allocator's cached blocks above the new cap go back to the driver: the cap bounds what it
                # allocates from now on, not what it already holds, and the card would stay as full as before
                self.measure_held()
            torch.cuda.set_per_process_memory_fraction(max(cap, _MIB) / self.total, self.device)
            self.cap, self.outside = cap, outside
        return self.cap

    def headroom(self) -> int:
        """Bytes the allocator can still hand out: the cap less what is allocated and what the graphs' pools hold
        (its cached blocks are reusable)."""
        return self.cap - torch.cuda.memory_allocated(self.device) - self.held


class PrefillVramGuard:
    """Per-rank part of the prefill chunk decision; ``budget`` is a collective, called by every rank at the same
    point of the scheduling loop."""

    def __init__(self, cap: VramCap, group, rank: int, tp_size: int, log: Callable[[str], None],
                 per_token: int = PER_TOKEN, fixed: int = FIXED, floor: int = 1024, step: int = 1024):
        self.cap, self.group, self.rank, self.tp_size, self.log = cap, group, rank, tp_size, log
        self.per_token, self.fixed, self.floor, self.step = per_token, fixed, floor, step
        self.trace = os.environ.get("FREETOKEN_PREFILL_VRAM_LOG", "0") == "1"
        self.measure_only = os.environ.get("FREETOKEN_PREFILL_VRAM_GUARD", "1") == "measure"
        self._allocated = 0
        self._headroom = 0
        self._last_logged = None
        self.clock = 0.0  # seconds, the same on every rank: read with each answer (what waits for VRAM is timed on it)

    def local_fit(self) -> int:
        self.cap.refresh()
        self._headroom = self.cap.headroom()
        return rank_fit(self._headroom, self.fixed, self.per_token, self.floor)

    def starved_reason(self) -> str:
        return (
            f"not enough free VRAM to read a prompt: {max(self._headroom, 0) // _MIB} MiB left for this server on a card, "
            f"{self.cap.outside // _MIB} MiB held outside it; close a program that uses the GPU, or start the server "
            "with a lower --memory-ratio"
        )

    def budget(self, max_tokens: int) -> int:
        fit = min(self.local_fit(), 1 << 30)
        if self.measure_only:
            return max_tokens
        now = int(time.monotonic() * 1000)
        if self.tp_size > 1:
            t = torch.tensor([fit, now], dtype=torch.int64)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=self.group)
            fit, now = t.tolist()
        self.clock = now / 1000
        out = chunk_budget(fit, max_tokens, self.step)
        if out == 0 and out != self._last_logged:
            self.log(f"no prefill (rank {self.rank}): a card has under {TINY_RUN // _MIB} MiB for it; here " + self.starved_reason())
        elif out != max_tokens and out != self._last_logged:
            self.log(
                f"prefill chunks of {out} tokens instead of {max_tokens} (rank {self.rank}): {self._headroom // _MIB} MiB "
                f"left under the allocator's cap of {self.cap.cap // _MIB} MiB, {self.cap.outside // _MIB} MiB outside torch"
            )
        self._last_logged = out if out != max_tokens else None
        return out

    def begin(self) -> None:
        torch.cuda.reset_peak_memory_stats(self.cap.device)
        self._allocated = torch.cuda.memory_allocated(self.cap.device)

    def end(self, tokens: int, seqs: int) -> None:
        peak = torch.cuda.max_memory_allocated(self.cap.device) - self._allocated
        planned = self.fixed + self.per_token * tokens
        if self.per_token > 0 and peak + SLACK > planned:
            # a chunk that came closer to its estimate than the slack raises it for good: the worst seen holds
            self.fixed += peak + SLACK - planned
            self.log(
                f"prefill VRAM estimate raised (rank {self.rank}): {tokens} tokens peaked at {peak // _MIB} MiB, "
                f"{planned // _MIB} planned; now {self.fixed // _MIB} MiB + {self.per_token // 1024} KiB a token"
            )
        if self.trace:
            stats = torch.cuda.memory_stats(self.cap.device)
            self.log(
                f"prefill VRAM (rank {self.rank}): {tokens} tokens in {seqs} seq, peak +{peak // _MIB} MiB, "
                f"planned {planned // _MIB}, headroom {self._headroom // _MIB} MiB, "
                f"mapped {stats['reserved_bytes.large_pool.current'] // _MIB} MiB + "
                f"{stats['reserved_bytes.small_pool.current'] // _MIB} of small blocks"
            )
