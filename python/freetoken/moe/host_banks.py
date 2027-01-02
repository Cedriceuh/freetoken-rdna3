"""Reusable pinned host-bank primitives shared by the fast expert-load paths.

Two ideas the parallel read of the original checkpoint and FTW (read a repacked
contiguous cache) paths both rely on:

* **pin-after-fill** -- allocate the bank as a *lazy* anonymous ``mmap`` (no pages
  resident, instant), fill it with real data, and only THEN ``cudaHostRegister`` it.
  Registering already-resident pages just page-locks them; registering a lazy mmap first
  faults+zero-fills every page (~137 GiB -> ~47 s for DSV4) and that zero-fill is then
  immediately overwritten by the read. So pin-after-fill removes a whole redundant pass.
* **chunked multi-threaded O_DIRECT** -- DMA straight from disk into the (page-aligned)
  bank, bypassing the page cache, with many concurrent ``preadv`` on one fd (scales to the
  device's queue-depth ceiling even for a single file).

The mmaps are held for the process lifetime (the banks live as long as the offload cache).
"""

from __future__ import annotations

import collections
import contextlib
import ctypes
import math
import mmap
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from enum import Enum

import torch

from freetoken.kernel import host_pages
from freetoken.utils import init_logger

logger = init_logger(__name__)

_BLK = 4096  # O_DIRECT alignment (page size)
_MLOCK_ONFAULT = 1  # sys/mman.h


class PinFailed(RuntimeError):
    """cudaHostRegister refused a bank: the host is out of pinnable RAM or over its pin quota."""


class HostResidency(str, Enum):
    """Residency class of a host bank layer.

    Only PINNED (cudaHostRegister'd) memory can feed the GPU movement paths; LOCKED (mlock'd, no device address) and PAGEABLE layers must decode on the CPU executor.
    The non-pinned classes exist for hosts that cap CUDA pin quota (WSL/WDDM: ~half of RAM).
    """

    PINNED = "pinned"
    LOCKED = "locked"
    PAGEABLE = "pageable"
    # filled but not settled: probe_pin settles the layer after the load (--moe-cpu-layers auto finds the pin limit)
    DEFERRED = "deferred"


# FREETOKEN_SIMULATE_PIN_CAP_GB fails pins past that many GiB, like a driver pin quota (WSL/WDDM), to exercise the pin probe on hosts without one
_sim_pinned = 0


def _sim_pin_cap() -> int | None:
    value = os.environ.get("FREETOKEN_SIMULATE_PIN_CAP_GB")
    return int(float(value) * 2**30) if value else None


def charge_pin(nbytes: int) -> None:
    """Count ``nbytes`` against the simulated pin cap; raise PinFailed past it (no-op without the cap)."""
    global _sim_pinned
    cap = _sim_pin_cap()
    if cap is None:
        return
    if _sim_pinned + nbytes > cap:
        raise PinFailed(f"simulated pin cap {cap / 2**30:.1f} GiB reached")
    _sim_pinned += nbytes


def refund_pin(nbytes: int) -> None:
    global _sim_pinned
    if _sim_pin_cap() is not None:
        _sim_pinned -= nbytes


_DEFAULT_CHUNK = 8 << 20

# Hold the mmaps for the process lifetime; the offload cache reads from these banks forever.
_LIVE_BUFFERS: list[mmap.mmap] = []
# FREETOKEN_BANK_COARSE (default 1, ROCm): register the pinned banks coarse-grained (hipExtHostRegisterCoarseGrained):
# the GPU's L2 may keep the lines a kernel reads from them (the banks never change once filled). A decode GEMV that reads
# a missing expert from its bank (FREETOKEN_MOE_MISS_READS) then moves it at the copy kernel's speed (0.74 MB in 32.5
# us against 58.8 fine-grained, 7900 XTX); the copy kernel reads either kind at the same speed
_BANK_COARSE = os.environ.get("FREETOKEN_BANK_COARSE", "1") == "1"
_HIP_HOST_REGISTER_FLAGS = 0x1 | 0x2 | 0x8  # Portable | Mapped | CoarseGrained (hip_runtime_api.h)

def _env_born_pinned() -> bool | None:
    """``FREETOKEN_BANK_CUDA_ALLOC`` tri-state: unset -> ``None`` (default applies), else the parsed boolean."""
    v = os.environ.get("FREETOKEN_BANK_CUDA_ALLOC", "").strip().lower()
    if not v:
        return None
    return v in ("1", "true", "yes", "on")


def born_pinned_default() -> bool:
    """Whether PINNED serving banks use cudaHostAlloc instead of mmap + register-after-fill.

    Off by default: registered mmaps already read at the PCIe roofline and lazy mmaps commit pages only on fill. ``FREETOKEN_BANK_CUDA_ALLOC`` overrides."""
    env = _env_born_pinned()
    if env is not None:
        return env
    return False


def lock_for_gpu(addr: int, nbytes: int) -> None:
    """mlock host memory the GPU driver maps, as soon as it is filled (ROCm, FREETOKEN_MLOCK_EARLY, on by default).

    The driver maps registered host memory without pinning it; a page of it that the kernel's compaction moves stops
    every GPU queue of the process while the driver revalidates. ``_lock_memory`` locks the whole process once the
    model is loaded; until then a host short of free memory compacts while the banks are read, and each move of a page
    of a bank already registered stops the load (measured: queues stopped 200 s of a 298 s start). With
    vm.compact_unevictable_allowed=0 a locked range stays where it is. Needs an unlimited RLIMIT_MEMLOCK, like the
    final lock; a failure is left to that one to report."""
    if _locks_early() and nbytes > 0:
        ctypes.CDLL(None, use_errno=True).mlock(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes))


def lock_as_faulted(addr: int, nbytes: int) -> bool:
    """Before the fill of a range ``lock_for_gpu`` would lock after it: each page is locked as it comes, without a second
    walk over them all (1.6 s for 11 GiB of 4 KiB pages). False when it is left to ``lock_for_gpu``."""
    mlock2 = getattr(ctypes.CDLL(None, use_errno=True), "mlock2", None)  # Linux 4.4
    return bool(mlock2 and nbytes > 0 and _locks_early()) and mlock2(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes), _MLOCK_ONFAULT) == 0


def _locks_early() -> bool:
    if torch.version.hip is None:
        return False
    if os.environ.get("FREETOKEN_MLOCK", "1") == "0" or os.environ.get("FREETOKEN_MLOCK_EARLY", "1") == "0":
        return False
    import resource

    return resource.getrlimit(resource.RLIMIT_MEMLOCK)[0] == resource.RLIM_INFINITY



class Prefault:
    """Faults in the pages of banks about to be filled, in background threads (FREETOKEN_BANK_PREFAULT, default 4;
    0 leaves the pages to the fill).

    A bank is a lazy anonymous map: the first write to each page traps into the kernel, which hands out a zeroed
    page. Left to the thread that packs the experts, that was most of a load (one NVFP4 expert of Qwen3.8-Flash-Next
    packed in 0.24 ms into touched pages, 1.24 ms into fresh ones). MADV_POPULATE_WRITE does the same work without
    the traps and from several threads (1.5 GiB/s a thread); a kernel without it leaves the pages to the fill.
    Called through ctypes: ``mmap.madvise`` keeps the interpreter lock for the whole call.

    ``groups``: the banks in the order the fill takes them, a list a layer. The threads stay ``_AHEAD`` groups in
    front of the one the fill has reached (``reach``) and no further: all the banks asked for at once sat in RAM
    beside the reader's buffers from the first second, and a checkpoint with large shards (EXL3 3.05 bpw: up to
    32.6 GB) then peaked 12 to 16 GiB over what the same load took before."""

    _STEP = 64 << 20
    _AHEAD = 2

    def __init__(self, groups: list[list["HostBank"]], lock: bool = False):
        """``lock``: the banks are all to be pinned, so their pages are locked as they come."""
        lock = lock and (_requested_residency is None or not _requested_residency.has_unpinned)
        try:
            threads = max(0, int(os.environ.get("FREETOKEN_BANK_PREFAULT", "4")))
        except ValueError:
            threads = 4
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._cond = threading.Condition()
        self._limit = self._AHEAD  # groups up to this one may be asked for
        self._next = 0
        self._work: list[tuple[int, int, int]] = []
        for g, banks in enumerate(groups):
            for b in banks:
                # a bank of a shared arena (moe/shared_banks.py) has no map of its own: the fill faults its pages in
                if isinstance(getattr(b, "_buf", None), mmap.mmap) and not b._pinned:
                    nbytes = len(b._buf)
                    if lock and threads:
                        b.lock_ahead()
                    self._work.extend((g, b.addr + off, min(self._STEP, nbytes - off)) for off in range(0, nbytes, self._STEP))
        if not threads or not self._work or not sys.platform.startswith("linux"):
            return
        for i in range(threads):
            t = threading.Thread(target=self._run, name=f"bank-prefault-{i}", daemon=True)
            t.start()
            self._threads.append(t)

    def reach(self, group: int) -> None:
        """The fill is at ``group``: its banks and the next ``_AHEAD`` groups' may be asked for."""
        if self._threads and group + self._AHEAD > self._limit:
            with self._cond:
                self._limit = max(self._limit, group + self._AHEAD)
                self._cond.notify_all()

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._stop.is_set() and self._next < len(self._work) and self._work[self._next][0] > self._limit:
                    self._cond.wait()
                if self._stop.is_set() or self._next >= len(self._work):
                    return
                _, addr, nbytes = self._work[self._next]
                self._next += 1
            if not host_pages.fault_in(addr, nbytes):
                # no such advice on this kernel, or no memory: the fill faults the rest in, or fails where it did before
                self._stop.set()
                with self._cond:
                    self._cond.notify_all()
                return

    def close(self) -> None:
        """Stops at the next 64 MiB; what is not faulted in yet is left to the fill."""
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        for t in self._threads:
            t.join()


def _hip_register_coarse(addr: int, nbytes: int) -> None:
    """hipHostRegister portable + mapped + coarse-grained (the extension's cudaHostRegister has no such flag)."""
    from freetoken.kernel.host_mapped import _hip

    lib = _hip()
    lib.hipHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    err = lib.hipHostRegister(ctypes.c_void_p(addr), nbytes, _HIP_HOST_REGISTER_FLAGS)
    if err:
        raise RuntimeError(f"hipHostRegister(coarse-grained) failed with HIP error {err}")


class HostBank:
    """A page-aligned host buffer + its torch view, page-locked on demand: allocate -> fill -> ``pin()``/``lock()``.

    * ``"mmap"`` (default) -- lazy anonymous mmap; pages materialize on fill, then ``pin()`` registers or ``lock()`` OS-locks it.
    * ``"cuda"`` -- cudaHostAlloc, born pinned+mapped; ``pin()``/``lock()``/``release()`` are no-ops and it never takes LOCKED. See :func:`born_pinned_default`.

    The buffer is rounded up to the O_DIRECT block; ``tensor`` views exactly ``nbytes``. ``backing=None`` follows ``FREETOKEN_BANK_CUDA_ALLOC``."""

    __slots__ = ("tensor", "addr", "nbytes", "_buf", "_pinned", "_locked", "_held", "_ahead")

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype,
                 *, backing: str | None = None):
        if backing is None:
            plan = _requested_residency
            # a plan with non-pinned labels vetoes born-pinned: cudaHostAlloc spends the pin quota the plan exists to save
            born = _env_born_pinned() and (plan is None or not plan.has_unpinned)
            backing = "cuda" if born else "mmap"
        assert backing in ("mmap", "cuda"), backing
        elsize = torch.empty((), dtype=dtype).element_size()
        self.nbytes = math.prod(shape) * elsize
        asize = ((self.nbytes + _BLK - 1) // _BLK) * _BLK
        if backing == "cuda":
            from freetoken.kernel.pinned import alloc_pinned_tensor

            # direct-IO readers need page alignment, but cudaHostAlloc only guarantees ~512 in practice
            # over-allocate one block and carve the aligned window; the numpy slice keeps the pinned storage alive via .base
            raw = alloc_pinned_tensor(asize + _BLK, dtype=torch.uint8)  # cudaMallocHost
            raw.zero_()  # keep the anonymous-mmap guarantee: unwritten regions stay zero
            off = (-raw.data_ptr()) % _BLK
            self._buf = raw.numpy()[off:off + asize]
            self.addr = raw.data_ptr() + off
            assert self.addr % _BLK == 0
            self._pinned = True  # born pinned+mapped; pin() is a no-op
        else:
            self._buf = host_pages.anonymous(asize)  # lazy: address space only, no resident pages yet
            _LIVE_BUFFERS.append(self._buf)
            self.addr = ctypes.addressof(ctypes.c_char.from_buffer(self._buf))
            self._pinned = False
        self.tensor = torch.frombuffer(self._buf, dtype=dtype, count=self.nbytes // elsize).view(*shape)
        self._locked = self._held = self._ahead = False

    @property
    def residency(self) -> HostResidency:
        if self._pinned:
            return HostResidency.PINNED
        if self._locked:
            return HostResidency.LOCKED
        return HostResidency.PAGEABLE

    def memoryview(self) -> memoryview:
        return memoryview(self._buf)

    def lock_ahead(self) -> None:
        """Before the fill of a bank to be pinned: what ``hold`` would lock is locked page by page as it comes."""
        self._ahead = isinstance(self._buf, mmap.mmap) and not self._pinned and lock_as_faulted(self.addr, len(self._buf))

    def hold(self) -> None:
        """What ``pin()`` does before the driver: the filled pages locked in RAM."""
        if isinstance(self._buf, mmap.mmap) and not self._held and not self._pinned:
            host_pages.settle(self.addr, len(self._buf))
            if not self._ahead:
                lock_for_gpu(self.addr, len(self._buf))
            self._held = True

    def pin(self) -> None:
        """cudaHostRegister the (now-filled) buffer -- pin-after-fill.

        ``FREETOKEN_SKIP_BANK_PIN=1`` makes this a no-op for CPU-only tooling (the FTW converter); never set it when serving, the GPU paths need registered banks."""
        if self._pinned:
            return
        if os.environ.get("FREETOKEN_SKIP_BANK_PIN", "").strip().lower() in ("1", "true", "yes", "on"):
            return
        from freetoken.kernel.pinned import host_register

        charge_pin(len(self._buf))
        self.hold()
        try:
            if _BANK_COARSE and torch.version.hip is not None:
                _hip_register_coarse(self.addr, len(self._buf))
            else:
                host_register(self.addr, len(self._buf))
        except RuntimeError as exc:
            refund_pin(len(self._buf))
            raise PinFailed(f"cudaHostRegister failed for {len(self._buf) / 2**30:.1f} GiB") from exc
        self._pinned = True

    def unpin(self) -> None:
        """Undo ``pin()`` on an mmap bank; its pages stay resident (born-pinned banks cannot unpin)."""
        if not self._pinned or not isinstance(self._buf, mmap.mmap):
            return
        from freetoken.kernel.pinned import host_unregister

        host_unregister(self.addr)
        refund_pin(len(self._buf))
        self._pinned = False

    def release(self) -> None:
        """Drop the resident pages; the address space stays valid, the contents become undefined.

        For buffers that are done being read (the converter). No-op for born-pinned banks: registered pages cannot be dropped."""
        if self._pinned:
            return
        if self._ahead:  # locked pages are not given back
            ctypes.CDLL(None).munlock(ctypes.c_void_p(self.addr), ctypes.c_size_t(len(self._buf)))
            self._ahead = False
        self._buf.madvise(mmap.MADV_DONTNEED)

    def lock(self) -> None:
        """mlock the (now-filled) buffer: resident without CUDA pin quota, but with no device address, so the GPU cannot gather its rows.

        Lock after fill, or the lazy mmap faults+zero-fills every page. A failed lock (RLIMIT_MEMLOCK) warns once and leaves the bank PAGEABLE, which every consumer treats the same."""
        if self._locked or self._pinned:  # cudaHostRegister already page-locks
            return
        global _os_lock_failed
        if _os_lock_failed:
            return  # the quota is exhausted for good; skip the syscall spam
        try:
            _os_lock(self.addr, len(self._buf))
        except (OSError, ImportError) as exc:
            _os_lock_failed = True
            logger.warning(f"bank lock failed; leaving this and later banks pageable: {exc}")
            return
        self._locked = True


_os_locked_total = 0  # bytes locked so far; the OS lock ceiling is a per-process quota
_os_lock_failed = False  # sticky: once over quota, later (bigger-total) locks fail too


def _os_lock(addr: int, nbytes: int) -> None:
    global _os_locked_total
    import resource

    # grow the soft RLIMIT_MEMLOCK (defaults to a few MiB); the hard limit needs privilege, past it mlock fails below
    want = _os_locked_total + nbytes + (256 << 20)
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft != resource.RLIM_INFINITY and soft < want:
        new_soft = want if hard == resource.RLIM_INFINITY else min(want, hard)
        if new_soft > soft:
            try:
                resource.setrlimit(resource.RLIMIT_MEMLOCK, (new_soft, hard))
            except (OSError, ValueError):
                pass  # keep the old limit; mlock below reports the real ceiling
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes)):
        err = ctypes.get_errno()
        raise OSError(
            err,
            f"mlock({nbytes / 2**30:.1f} GiB): {os.strerror(err)} "
            f"(RLIMIT_MEMLOCK / `ulimit -l` caps OS-locked bytes; raise it or "
            f"shrink --moe-cpu-layers)",
        )
    _os_locked_total += nbytes


def alloc_banks(specs: dict[str, tuple[tuple[int, ...], torch.dtype]]) -> dict[str, HostBank]:
    """Allocate (lazy, unpinned) host banks from ``{name: (shape, dtype)}``."""
    return {name: HostBank(shape, dtype) for name, (shape, dtype) in specs.items()}


class _ResidencyPlan:
    """Per-layer ``HostResidency`` labels, ambiently visible to the bank settle points.

    Installed by ``load_expert_banks`` around the provider dispatch so every loader honors --moe-cpu-layers without a new parameter in each signature. ``applied`` flips once a settle point consults the plan."""

    __slots__ = ("labels", "applied", "has_unpinned", "actual", "deferred")

    def __init__(self, labels: list[str]):
        self.labels = list(labels)
        self.applied = False
        self.has_unpinned = any(r != HostResidency.PINNED.value for r in labels)
        self.actual: dict[int, str] = {}
        # DEFERRED layers' filled banks, for probe_pin
        self.deferred: dict[int, list[HostBank]] = {}

    def residency_for(self, layer_id: int) -> str:
        self.applied = True
        return self.labels[layer_id]

    def record(self, layer_id: int, achieved: str) -> None:
        """One pageable bank downgrades the whole layer (a failed lock settles PAGEABLE)."""
        if self.actual.get(layer_id) != HostResidency.PAGEABLE.value:
            self.actual[layer_id] = achieved


_requested_residency: _ResidencyPlan | None = None


@contextlib.contextmanager
def requested_residency(labels: list[str] | None):
    """Install the ambient per-layer residency plan for the enclosed bank load (``None`` = no plan, everything pins)."""
    global _requested_residency
    if labels is None:
        yield None
        return
    plan = _ResidencyPlan(labels)
    prev, _requested_residency = _requested_residency, plan
    try:
        yield plan
    finally:
        _requested_residency = prev


def _settle(bank: HostBank, residency: str) -> None:
    """Route a filled bank to its residency class (PAGEABLE = leave the plain mmap)."""
    if residency == HostResidency.PINNED.value:
        bank.pin()
    elif residency == HostResidency.LOCKED.value:
        bank.lock()


def pin_banks(banks: dict[str, HostBank | list[HostBank] | dict[int, HostBank]]) -> None:
    """Settle every bank after it has been filled -- pin-after-fill by default.
    List-valued entries (indexed by layer id) and dict-valued ones (layer id -> bank) are per-layer and honor the ambient :func:`requested_residency` plan; scalar banks always pin."""
    plan = _requested_residency
    for bank in banks.values():
        if isinstance(bank, (list, dict)):
            for layer_id, layer_bank in bank.items() if isinstance(bank, dict) else enumerate(bank):
                residency = (
                    HostResidency.PINNED.value if plan is None
                    else plan.residency_for(layer_id)
                )
                if residency == HostResidency.DEFERRED.value:
                    plan.deferred.setdefault(layer_id, []).append(layer_bank)
                    continue
                _settle(layer_bank, residency)
                if plan is not None and residency == HostResidency.LOCKED.value:
                    plan.record(layer_id, layer_bank.residency.value)
        else:
            bank.pin()


def _wddm() -> bool:
    return sys.platform == "win32" or (hasattr(os, "uname") and "microsoft" in os.uname().release.lower())


def pin_capped() -> bool:
    """Whether CUDA pinning is known to be capped: WDDM (WSL and native Windows), or FREETOKEN_SIMULATE_PIN_CAP_GB."""
    return _wddm() or _sim_pin_cap() is not None


def _probe_margin() -> int:
    """FREETOKEN_PIN_PROBE_MARGIN_GB, else 3 GiB under WDDM (WSL and native Windows)."""
    return int(float(os.environ.get("FREETOKEN_PIN_PROBE_MARGIN_GB", "3" if _wddm() else "0")) * 2**30)


def probe_pin(plan: _ResidencyPlan, num_layers: int, margin_bytes: int | None = None) -> list[str]:
    """Settle the DEFERRED layers: pin middle layers first until a pin fails, OS-lock the rest; returns each layer's residency.

    After a refusal, the last pinned layers give back at least ``margin_bytes`` (default ``_probe_margin()``)."""
    if margin_bytes is None:
        margin_bytes = _probe_margin()
    # per-layer decode miss rates are U-shaped, so the head and tail layers are the ones left unpinned
    order = sorted(plan.deferred, key=lambda l: (abs(l - (num_layers - 1) / 2), l))
    pinned: list[int] = []
    refused = None
    for layer in order:
        banks = plan.deferred[layer]
        try:
            for bank in banks:
                bank.pin()
        except PinFailed as exc:
            for bank in banks:
                bank.unpin()
            refused = exc
            break
        pinned.append(layer)
    if refused is not None:
        freed = 0
        while pinned and freed < margin_bytes:
            layer = pinned.pop()
            for bank in plan.deferred[layer]:
                freed += len(bank._buf) if bank._pinned else 0
                bank.unpin()
    labels = [HostResidency.PINNED.value] * num_layers
    kept = set(pinned)
    for layer, banks in plan.deferred.items():
        if layer in kept:
            continue
        for bank in banks:
            bank.lock()
        labels[layer] = (
            HostResidency.LOCKED.value if all(b.residency is HostResidency.LOCKED for b in banks) else HostResidency.PAGEABLE.value
        )
    return labels


class PinPipeline:
    """Settle (pin or lock) filled banks while other banks are still being read.

    cudaHostRegister is driver-serialized, so one background thread drains a queue and submitters never block: load time ~= max(read, settle).
    LOCKED banks mlock on the same thread (the quota bookkeeping in ``_os_lock`` is not thread-safe).
    A clean context-manager exit drains the queue and re-raises the first settle failure.
    Inside an early load (moe/early_load.py) the banks are locked in RAM at once and registered when its turn on the GPU comes.
    """

    def __init__(self) -> None:
        from freetoken.moe.early_load import current_gate

        self._gate = current_gate()
        self._given_up = False
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._exc: BaseException | None = None
        # the current device is thread-local: a fresh thread sits on device 0 and cudaHostRegister would build its context there -- carry the creator's (bound) device into the worker
        self._device = torch.cuda.current_device() if torch.cuda.is_available() else None
        self._seconds = self._slowest = 0.0  # time inside the driver's registrations, and the longest one
        self._nbytes = self._count = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        if self._device is not None:
            torch.cuda.set_device(self._device)
        held: collections.deque = collections.deque()  # locked, and waiting for the gate
        ended = False
        while True:
            if self._gate is not None and not self._gate.is_set() and not self._given_up:
                if ended:
                    self._gate.wait(0.05)
                    continue
                try:
                    item = self._q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is None:
                    ended = True
                    continue
                if item[1] == HostResidency.PINNED.value:
                    t0 = time.perf_counter()
                    item[0].hold()
                    self._seconds += time.perf_counter() - t0
                held.append(item)
                continue
            if held:
                item = held.popleft()
            elif ended:
                return
            else:
                item = self._q.get()
                if item is None:
                    return
            if self._exc is None and not self._given_up:  # else drain without settling after a failure
                self._settle_one(*item)

    def _settle_one(self, bank: HostBank, residency: str, plan, layer_id: int | None) -> None:
        if residency == HostResidency.DEFERRED.value:
            plan.deferred.setdefault(layer_id, []).append(bank)
            return
        try:
            t0 = time.perf_counter()
            _settle(bank, residency)
            dt = time.perf_counter() - t0
            self._seconds += dt
            self._slowest = max(self._slowest, dt)
            self._nbytes += bank.nbytes
            self._count += 1
            if plan is not None and residency == HostResidency.LOCKED.value:
                plan.record(layer_id, bank.residency.value)
        except BaseException as exc:  # surfaced by wait()/__exit__
            self._exc = exc

    def submit(self, bank: HostBank, residency: str = HostResidency.PINNED.value,
               plan=None, layer_id: int | None = None) -> None:
        self._q.put((bank, residency, plan, layer_id))

    def __call__(self, layer_id: int, banks: dict[str, HostBank]) -> None:
        """Layer-completion sink: queue every bank of the completed layer at its ambient :func:`requested_residency` label."""
        plan = _requested_residency
        residency = (
            HostResidency.PINNED.value if plan is None else plan.residency_for(layer_id)
        )
        for bank in banks.values():
            self.submit(bank, residency, plan, layer_id)

    def _join(self) -> None:
        self._q.put(None)
        self._thread.join()

    def wait(self) -> None:
        t0 = time.perf_counter()
        self._join()
        if self._exc is not None:
            raise self._exc
        if self._count:
            # the reads overlap the registrations: what a start waits for is the time left once the last bank is read
            logger.info(
                f"expert banks: {self._nbytes / 2**30:.1f} GiB in {self._count} banks page-locked for the GPU in "
                f"{self._seconds:.1f} s (longest {self._slowest:.2f} s), {time.perf_counter() - t0:.1f} s of it after the last read"
            )

    def __enter__(self) -> "PinPipeline":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self._given_up = True
            self._join()  # no thread leak; the in-flight exception wins
            return
        self.wait()


class LayerCompletionTracker:
    """Fire a sink once per layer, when all of that layer's writes have landed.

    ``note(layer_id)`` is called after each write; at ``expected_per_layer``
    notes the layer's banks are handed to ``on_layer(layer_id, {name: bank})``
    exactly once. Thread-safe (shard-driven loaders write layers from many
    threads in arbitrary order).
    """

    def __init__(
        self,
        expected_per_layer: int,
        banks: dict[str, list],
        on_layer,
    ) -> None:
        assert expected_per_layer > 0
        self._expected = expected_per_layer
        self._banks = banks
        self._on_layer = on_layer
        self._counts: dict[int, int] = {}
        self._lock = threading.Lock()

    def note(self, layer_id: int) -> None:
        with self._lock:
            n = self._counts.get(layer_id, 0) + 1
            self._counts[layer_id] = n
            fire = n == self._expected
        if fire:
            self._on_layer(layer_id, {name: per[layer_id] for name, per in self._banks.items()})


def read_file_into(buf: memoryview | mmap.mmap, path: str, *, workers: int = 8,
                   chunk: int = _DEFAULT_CHUNK, drop_cache: bool = True) -> int:
    """Chunked multi-threaded O_DIRECT read of the whole file ``path`` into ``buf``
    (page-aligned). Returns the file size. The buffer must be >= the rounded-up file size."""
    size = os.path.getsize(path)
    if drop_cache:
        try:
            fd0 = os.open(path, os.O_RDONLY)
            os.posix_fadvise(fd0, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd0)
        except OSError:
            pass
    mv = buf if isinstance(buf, memoryview) else memoryview(buf)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    offs = list(range(0, size, chunk))

    def rd(o):
        want = min(chunk, len(mv) - o)
        want = min(want, ((size - o + _BLK - 1) // _BLK) * _BLK)
        os.preadv(fd, [mv[o:o + want]], o)

    try:
        if len(offs) <= 1:
            for o in offs:
                rd(o)
        else:
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(rd, offs))
    finally:
        os.close(fd)
    return size


def _preadv_all(fd: int, dst: memoryview, offset: int, need: int) -> None:
    """preadv into ``dst`` until ``need`` bytes have landed; O_DIRECT may return a short count."""
    done = 0
    while done < need:
        if done % _BLK:  # a continuation read has to stay block-aligned on both sides
            raise OSError(f"unaligned short O_DIRECT read: {done} of {need} bytes at {offset}")
        got = os.preadv(fd, [dst[done:]], offset + done)
        if got <= 0:
            raise OSError(f"short O_DIRECT read: {done} of {need} bytes at {offset}")
        done += got


def read_range_into(buf: memoryview | mmap.mmap, path: str, *, file_offset: int, nbytes: int,
                    dest_offset: int = 0, workers: int = 8, chunk: int = _DEFAULT_CHUNK,
                    drop_cache: bool = True) -> int:
    """Chunked multi-threaded O_DIRECT read of ``path[file_offset : file_offset + nbytes]`` into ``buf`` at ``dest_offset``. Returns ``nbytes``.

    Byte-range counterpart of :func:`read_file_into`, for one tensor inside a shard. O_DIRECT needs the file offset AND the destination address block-aligned at the same time, which only holds when the two share their offset mod 4096 -- a safetensors data offset practically never lines up with the tensor's slot in the bank. Chunks that do line up DMA straight into ``buf``; the rest DMA into a page-aligned bounce (source window rounded out to whole blocks) and are copied into place, which also covers the unaligned head and tail.
    """
    mv = (buf if isinstance(buf, memoryview) else memoryview(buf)).cast("B")
    if dest_offset + nbytes > len(mv):
        raise ValueError(f"destination holds {len(mv)} bytes, need {dest_offset + nbytes}")
    base = ctypes.addressof(ctypes.c_char.from_buffer(mv))
    if drop_cache:
        try:
            fd0 = os.open(path, os.O_RDONLY)
            os.posix_fadvise(fd0, file_offset, nbytes, os.POSIX_FADV_DONTNEED)
            os.close(fd0)
        except OSError:
            pass
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    scratch = threading.local()

    def rd(i: int) -> None:
        n = min(chunk, nbytes - i)
        src, dst = file_offset + i, dest_offset + i
        if src % _BLK == 0 and (base + dst) % _BLK == 0 and n % _BLK == 0:
            _preadv_all(fd, mv[dst:dst + n], src, n)
            return
        head = src % _BLK
        span = ((head + n + _BLK - 1) // _BLK) * _BLK
        bounce = getattr(scratch, "buf", None)
        if bounce is None or len(bounce) < span:
            bounce = scratch.buf = mmap.mmap(-1, span)  # anonymous mmaps are page-aligned
        bmv = memoryview(bounce)
        _preadv_all(fd, bmv[:span], src - head, head + n)
        mv[dst:dst + n] = bmv[head:head + n]

    try:
        offs = list(range(0, nbytes, chunk))
        if len(offs) <= 1:
            for o in offs:
                rd(o)
        else:
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(rd, offs))
    finally:
        os.close(fd)
    return nbytes


__all__ = [
    "HostBank",
    "HostResidency",
    "LayerCompletionTracker",
    "PinPipeline",
    "alloc_banks",
    "born_pinned_default",
    "pin_banks",
    "read_file_into",
    "read_range_into",
    "requested_residency",
]
