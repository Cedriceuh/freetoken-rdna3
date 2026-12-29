from __future__ import annotations

import functools
import os
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

from .logger import init_logger

if TYPE_CHECKING:
    import torch

logger = init_logger(__name__)

_FLOAT_DTYPE_ALIASES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}


def float_dtype_name(name: str) -> str:
    """The lowercase full torch name for fp32 / fp16 / bf16; any other name is only lowercased."""
    name = name.lower()
    return _FLOAT_DTYPE_ALIASES.get(name, name)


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


_plain_start = False


def plain_segments(on: bool) -> bool:
    """While the server starts on ROCm, plain segments (FREETOKEN_PLAIN_START, default 1): their call returns once the card
    sees the pages. Then expandable ones again. False when the allocator's settings are not ours to change."""
    import torch

    global _plain_start
    conf = os.environ.get("PYTORCH_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or "expandable_segments:True"
    if (torch.version.hip is None or conf.replace(" ", "") != "expandable_segments:True"
            or os.environ.get("FREETOKEN_PLAIN_START", "1") != "1"):
        return False
    change = getattr(torch._C, "_accelerator_setAllocatorSettings", None) or torch.cuda.memory._set_allocator_settings
    try:
        change(f"expandable_segments:{not on}")
    except Exception:  # depends on the torch build
        return False
    _plain_start = on
    return True


def starts_plain() -> bool:
    return _plain_start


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
# a few per process, as vLLM does: a stream per layer only floods the profile
_aux_streams: dict[int, torch.cuda.Stream] = {}


def aux_stream(index: int = 0) -> torch.cuda.Stream:
    """Auxiliary CUDA stream ``index`` of the process, created on first use; ``aux_stream()`` is ``aux_stream(0)``.

    Branches that must run beside each other take different indices.
    """
    import torch

    stream = _aux_streams.get(index)
    if stream is None:
        stream = _aux_streams[index] = torch.cuda.Stream()
    return stream


def if_runs_in_parallel(stream: torch.cuda.Stream | None) -> bool:
    """Whether ``maybe_run_parallel`` with ``stream`` runs its two functions in parallel here: only with a stream and while a CUDA graph is captured, and where FREETOKEN_AUX_STREAM_PARALLEL allows it."""
    import torch

    from freetoken.env import ENV

    from .arch import is_rocm

    parallel = ENV.AUX_STREAM_PARALLEL.value
    if parallel is None:
        # ROCm has few HW queues (4 on gfx12xx) and extra streams slow the GPU down, so the aux branch stays serial there for now
        parallel = not is_rocm()
    return stream is not None and parallel and torch.cuda.is_current_stream_capturing()


def maybe_run_parallel(aux_fn, main_fn, start_event: torch.cuda.Event, done_event: torch.cuda.Event, stream: torch.cuda.Stream | None = None):
    """Return ``(aux_fn(), main_fn())``: ``aux_fn`` first, then ``main_fn``; where ``if_runs_in_parallel(stream)``, ``aux_fn`` runs in parallel on ``stream``.

    In parallel ``aux_fn`` starts after ``start_event`` recorded on the current stream, and the current stream waits for ``done_event`` recorded after it; ``main_fn`` must not write what ``aux_fn`` reads.
    The caller owns the two events and reuses them.
    """
    import torch

    if not if_runs_in_parallel(stream):
        aux_out = aux_fn()
        return aux_out, main_fn()
    start_event.record()
    with torch.cuda.stream(stream):
        start_event.wait()
        aux_out = aux_fn()
        done_event.record()
    main_out = main_fn()
    done_event.wait()
    return aux_out, main_out


def limit_torch_threads() -> None:
    """Run torch CPU ops on one thread while serving, unless OMP_NUM_THREADS is set."""
    import torch

    # after a multi-threaded CPU op the OpenMP workers spin, taking the scheduler's CPU and a container's CPU quota
    if os.environ.get("OMP_NUM_THREADS") or torch.get_num_threads() == 1:
        return
    logger.info_rank0(f"torch CPU threads: {torch.get_num_threads()} -> 1 for serving (set OMP_NUM_THREADS to override)")
    torch.set_num_threads(1)
