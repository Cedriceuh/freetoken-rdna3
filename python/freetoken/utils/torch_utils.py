from __future__ import annotations

import functools
import os
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@contextmanager
def torch_dtype(dtype: torch.dtype):
    import torch  # real import when used

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)


def nvtx_annotate(name: str, layer_id_field: str | None = None):
    import torch.cuda.nvtx as nvtx

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            display_name = name
            if layer_id_field and hasattr(self, layer_id_field):
                display_name = name.format(getattr(self, layer_id_field))
            with nvtx.range(display_name):
                return fn(self, *args, **kwargs)

        return wrapper

    return decorator


# A machine was reported (two RX 7900 XTX, kernel 7.2) where writes into VRAM allocated right after a release were lost
# or overwritten for a fraction of a second; a pause of 0.5 s after the release was enough. FREETOKEN_VRAM_RELEASE_SETTLE
# = seconds to wait after every release (0: never). Unset: no wait until this process has seen the loss itself
# (the read-back after the int8 compaction, layers/quantization/int8_weight_only.py), 1 s after that.
_SETTLE_ENV = "FREETOKEN_VRAM_RELEASE_SETTLE"
_SETTLE_SEEN = 1.0
_release_race_seen = False


def note_vram_release_race() -> None:
    """This process lost writes into VRAM re-allocated right after a release: later releases wait."""
    global _release_race_seen
    _release_race_seen = True


def vram_release_settle() -> float:
    raw = os.environ.get(_SETTLE_ENV, "").strip()
    if raw:
        return max(0.0, float(raw))
    return _SETTLE_SEEN if _release_race_seen else 0.0


# With expandable segments on ROCm, an allocation that grows a stream's memory returns before the driver has written the
# new pages in the GPU's tables: it does so on a copy engine, behind the copies in flight. A kernel that starts at once
# (its stream was idle) then faults, and the server dies or hangs. So every stream gets its first pages while the card
# is idle: at the end of the start, and again after each release.
_streams: list = []
_primed = False


def side_stream(**kwargs):
    """A ``torch.cuda.Stream`` whose first pages are mapped ahead of its use (``prime_streams``)."""
    import torch

    stream = torch.cuda.Stream(**kwargs)
    _streams.append(stream)
    if _primed:
        prime_streams([stream])
    return stream


def prime_streams(streams: list | None = None) -> None:
    """Map 2 MiB for each of ``streams`` (default: every ``side_stream``), with nothing in flight on the card."""
    import torch

    global _primed
    _primed = True
    streams = _streams if streams is None else streams
    if not streams:
        return
    torch.cuda.synchronize()
    held = []
    for stream in streams:
        with torch.cuda.stream(stream):
            held.append(torch.empty(1 << 20, dtype=torch.uint8, device=stream.device))
    time.sleep(0.02)
    for stream, block in zip(streams, held):
        with torch.cuda.stream(stream):
            block.zero_()
        stream.synchronize()


def map_ahead(stream, size: int) -> None:
    """Map ``size`` bytes for ``stream`` with nothing in flight on the card, and 64 MiB for its blocks of 1 MiB and less,
    which the allocator keeps apart; both stay cached for the stream's next allocations."""
    import torch

    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        blocks = [torch.empty(n, dtype=torch.uint8, device=stream.device) for n in [size] + [1 << 20] * 64]
        time.sleep(0.02)
        for block in blocks:
            block[:: 1 << 21].zero_()
        del block, blocks
    stream.synchronize()


def release_cached_vram() -> None:
    """``torch.cuda.empty_cache()``, then the settle time when VRAM actually went back to the driver."""
    import torch

    if not torch.cuda.is_available():
        return
    wait = vram_release_settle()
    held = sum(torch.cuda.memory_reserved(i) for i in range(torch.cuda.device_count())) if wait else 0
    torch.cuda.empty_cache()
    if wait and sum(torch.cuda.memory_reserved(i) for i in range(torch.cuda.device_count())) < held:
        time.sleep(wait)
    if _primed:
        prime_streams()
