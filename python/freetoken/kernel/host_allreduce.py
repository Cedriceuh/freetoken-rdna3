"""Two-rank all-reduce through shared host memory (FREETOKEN_HOST_ALLREDUCE=1).

For tensor parallelism on two GPUs without peer-to-peer access: the collective library stages
every small decode all-reduce through host memory with its own proxy machinery (~20-25 us per
5 KB message on the 7900 XTX + XT eagerly, ~12 us inside a CUDA graph). Here both ranks map the same shared-memory pages into
their GPU and one kernel per rank copies, signals, waits and sums (csrc/jit/host_allreduce.cuh).
Fixed launch arguments and a device-side sequence counter keep it CUDA-graph capturable.

Env:
  FREETOKEN_HOST_ALLREDUCE=1          enable (two ranks only; float32 / bfloat16, up to the slot size)
  FREETOKEN_HOST_ALLREDUCE_MAX        largest message in bytes (default 262144); bigger ones stay on RCCL
  FREETOKEN_HOST_ALLREDUCE_UNCACHED   1 (default): register the pages as uncached fine-grained memory;
                                      0: default registration (fine-grained)
  FREETOKEN_HOST_ALLREDUCE_TIMEOUT_S  a peer missing for this long traps the kernel (default 300; 0 = never).
                                      Generous on purpose: on a cold kernel cache the two ranks (different
                                      shapes under an uneven split) JIT-compile at different times.
  FREETOKEN_HOST_ALLREDUCE_AHEAD      1 (default): with uncached pages a message of up to 128 KB goes in 16 parts, each
                                      with its flag, so that a rank reads the first while it writes the last (4 / 12 /
                                      24 rows of 2048 bf16, both cards in step: 9.0 / 13.2 / 21.3 -> 7.7 / 10.4 / 15.0
                                      us a call in a graph); others 4 of the peer's 16-byte chunks at a time; 0: one
                                      chunk at a time, two 8-byte atomic loads each. The same bits
  FREETOKEN_HOST_ALLREDUCE_WAITLOG    debug, 1: every call stores how long it waited for the peer (100 MHz
                                      ticks) in the shared region, which then stays in /dev/shm
                                      (freetoken-hostar-*-waitlog) for a reader: int64 [rank][seq % 65536]
                                      after the four slots; each rank's last seq is the larger of its flags (offset
                                      rank * 64, and 4096 + rank * 4096 for the messages that go in 16 parts)
"""
from __future__ import annotations

import ctypes
import mmap
import os
import secrets
from functools import lru_cache

import torch

from .utils import load_jit

ENABLE_ENV = "FREETOKEN_HOST_ALLREDUCE"
MAX_ENV = "FREETOKEN_HOST_ALLREDUCE_MAX"
# FREETOKEN_HOST_ALLREDUCE_MID_MB (default 0 = off): all-reduces above the slots, up to this many MiB (a short
# prefill's, which RCCL carries otherwise), through four more slots of that size in the shared region, in three
# launches (copy, handshake, add: csrc/jit/host_allreduce.cuh); the same a + b as the small ones
MID_ENV = "FREETOKEN_HOST_ALLREDUCE_MID_MB"
_DATA_OFFSET = 12288
_WAIT_LOG_LEN = 1 << 16
_HIP_REGISTER_MAPPED = 0x2
_HIP_REGISTER_UNCACHED = 0x80000000


# FREETOKEN_HOST_ALLGATHER (default 1, with the host all-reduce): small all-gathers (the LM head's candidates) through the
# same shared slots instead of RCCL: copies only
_GATHER = os.environ.get("FREETOKEN_HOST_ALLGATHER", "1") == "1"


def enabled() -> bool:
    return os.environ.get(ENABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def max_bytes() -> int:
    return int(os.environ.get(MAX_ENV, str(256 * 1024)))


@lru_cache(maxsize=None)
def _module():
    return load_jit(
        "host_allreduce",
        "v37",  # v33: streamed, hc combine up to 32 rows; v22: hc combine for stream widths from 1032; v2: alignas(16) out buffer; v3: optional wait log; v6: the peer's chunks loaded ahead; v11: all-gather, hc combine; v15: mid-size
        cuda_files=["host_allreduce.cuh"],
        cuda_wrappers=[("run", "&HostAllReduce::run"), ("gather", "&HostAllGather::run"),
                       ("hc_combine", "&HostAllReduceHcCombine::run"), ("mid", "&HostAllReduceMid::run"),
                       ("mid_bytes", "&HostMidBytes::run")],
    )


@lru_cache(maxsize=None)
def _chain():
    return load_jit("hc_chain", "v13",
                    cuda_files=["host_allreduce.cuh", "int8_gemm_wmma.cuh", "int8_gemv_exact.cuh", "code_warm.cuh",
                                "hc_chain.cuh"],
                    cuda_wrappers=[("run", "&HostAllReduceHcChain::run")])


_ALONE_SYNC: dict[int, torch.Tensor] = {}


def hc_chain_alone(x: torch.Tensor, residual: torch.Tensor, inj: torch.Tensor, norm_weight: torch.Tensor, eps: float,
                   down: tuple[torch.Tensor, torch.Tensor], up: tuple[torch.Tensor, torch.Tensor],
                   exact: bool | None = None) -> tuple[torch.Tensor, torch.Tensor] | None:
    """:meth:`HostAllReduce.hc_chain` without the all-reduce, ``x`` being the block's whole output (one card). None while
    a graph is captured before any eager step: the launch's counts are allocated outside a capture."""
    if x.device.index not in _ALONE_SYNC:
        if torch.cuda.is_current_stream_capturing():
            return None
        _ALONE_SYNC[x.device.index] = torch.zeros(4, dtype=torch.int32, device=x.device)
    m, sync = x.shape[0], _ALONE_SYNC[x.device.index]
    out = torch.empty_like(x)
    cols = torch.empty((m, down[0].shape[0]), dtype=torch.bfloat16, device=x.device)
    _chain().run(x, sync, 0, 0, 0, 0, 0, residual, inj, norm_weight, torch.empty_like(residual), float(eps), *down, cols,
                 *up, out, sync, int(m <= 4 if exact is None else exact), 1)
    return out, cols


def _hip_library_path() -> str:
    """The HIP runtime torch already loaded (the pip ROCm SDK keeps it off the default loader path)."""
    torch.cuda.init()
    with open("/proc/self/maps") as maps:
        for line in maps:
            path = line.split()[-1]
            if "libamdhip64.so" in path:
                return path
    return "libamdhip64.so"


@lru_cache(maxsize=None)
def _hip():
    lib = ctypes.CDLL(_hip_library_path(), mode=ctypes.RTLD_GLOBAL)
    lib.hipHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    lib.hipHostRegister.restype = ctypes.c_int
    lib.hipHostUnregister.argtypes = [ctypes.c_void_p]
    lib.hipHostUnregister.restype = ctypes.c_int
    lib.hipHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
    lib.hipHostGetDevicePointer.restype = ctypes.c_int
    return lib


class HostAllReduce:
    """One per rank; ``cpu_group`` (gloo) only exchanges the shared-memory name at setup."""

    def __init__(self, rank: int, world: int, cpu_group, slot_bytes: int | None = None) -> None:
        if world != 2:
            raise ValueError("host all-reduce supports exactly two ranks")
        if getattr(torch.version, "hip", None) is None:
            raise RuntimeError("host all-reduce is implemented for ROCm (hipHostRegister) only")
        import torch.distributed as dist

        self.rank = rank
        self.slot_bytes = int(slot_bytes or max_bytes())
        self.slot_bytes = (self.slot_bytes + 4095) // 4096 * 4096
        self._wait_log = os.environ.get("FREETOKEN_HOST_ALLREDUCE_WAITLOG", "0") == "1"
        size = _DATA_OFFSET + 4 * self.slot_bytes + (2 * 8 * _WAIT_LOG_LEN if self._wait_log else 0)
        self.mid_bytes = max(0, int(float(os.environ.get(MID_ENV, "0")) * (1 << 20))) // 4096 * 4096
        if 0 < self.mid_bytes < 1 << 20:
            raise ValueError(f"{MID_ENV} must be 0 or at least 1")
        self._mid_offset = (size + 4095) // 4096 * 4096
        if self.mid_bytes:
            size = self._mid_offset + 4 * self.mid_bytes
        suffix = "-waitlog" if self._wait_log else ""
        name = [f"/dev/shm/freetoken-hostar-{os.getpid()}-{secrets.token_hex(6)}{suffix}" if rank == 0 else None]
        dist.broadcast_object_list(name, src=0, group=cpu_group)
        path = name[0]
        if rank == 0:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            os.ftruncate(fd, size)
        dist.barrier(group=cpu_group)
        if rank != 0:
            fd = os.open(path, os.O_RDWR)
        self._map = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fd)
        dist.barrier(group=cpu_group)
        if rank == 0 and not self._wait_log:
            os.unlink(path)  # both ranks hold the mapping; nothing is left in /dev/shm
        self._wait_log_path = path if rank == 0 and self._wait_log else None
        self._host = ctypes.addressof(ctypes.c_char.from_buffer(self._map))
        flags = _HIP_REGISTER_MAPPED
        if os.environ.get("FREETOKEN_HOST_ALLREDUCE_UNCACHED", "1") == "1":
            flags |= _HIP_REGISTER_UNCACHED
        hip = _hip()
        err = hip.hipHostRegister(ctypes.c_void_p(self._host), size, flags)
        if err != 0:
            raise RuntimeError(f"hipHostRegister failed ({err}) for the host all-reduce region")
        dev = ctypes.c_void_p()
        err = hip.hipHostGetDevicePointer(ctypes.byref(dev), ctypes.c_void_p(self._host), 0)
        if err != 0:
            raise RuntimeError(f"hipHostGetDevicePointer failed ({err})")
        self.base = int(dev.value)
        self.wait_log = (self.base + _DATA_OFFSET + 4 * self.slot_bytes + rank * 8 * _WAIT_LOG_LEN) if self._wait_log else 0
        self.counter = torch.zeros(1, dtype=torch.int64, device=torch.cuda.current_device())
        timeout_s = float(os.environ.get("FREETOKEN_HOST_ALLREDUCE_TIMEOUT_S", "300"))
        # wall_clock64 ticks at 100 MHz on gfx9 / gfx11; 0 or less: effectively never
        self.timeout_ticks = int(timeout_s * 1e8) if timeout_s > 0 else 1 << 62
        self._size = size
        self._run = _module().run
        self._mid = _module().mid
        self._mid_bytes = _module().mid_bytes
        self.mid_base = self.base + self._mid_offset
        self._gather = _module().gather
        self._hc = _module().hc_combine
        self._flags = None
        self._sync = torch.zeros(4, dtype=torch.int32, device=self.counter.device)  # hc_chain's, before any capture
        # 16-byte plain loads only on uncached pages (no cached copy of the peer's bytes to read)
        uncached = bool(flags & _HIP_REGISTER_UNCACHED)
        self._ahead = (2 if uncached else 1) if os.environ.get("FREETOKEN_HOST_ALLREDUCE_AHEAD", "1") == "1" else 0
        self.chains = self._ahead == 2  # hc_chain reads the peer with plain loads: uncached pages only
        dist.barrier(group=cpu_group)

    def close(self) -> None:
        """Unregister and unmap the shared region (idempotent). The kernel must no longer run."""
        if getattr(self, "_map", None) is None:
            return
        torch.cuda.synchronize()
        _hip().hipHostUnregister(ctypes.c_void_p(self._host))
        self._map.close()
        self._map = None
        if getattr(self, "_wait_log_path", None) is not None:  # a clean shutdown removes the debug region
            try:
                os.unlink(self._wait_log_path)
            except FileNotFoundError:
                pass
            self._wait_log_path = None

    def supports(self, x: torch.Tensor) -> bool:
        """Rank-invariant choice (dtype, size, layout only): both ranks must take the same path."""
        return (x.dtype in (torch.bfloat16, torch.float32) and x.is_contiguous()
                and x.numel() * x.element_size() <= self.slot_bytes)

    def supports_mid(self, x: torch.Tensor) -> bool:
        """FREETOKEN_HOST_ALLREDUCE_MID_MB: an all-reduce above the slots, up to the mid slots (rank-invariant choice)."""
        n = x.numel() * x.element_size()
        return (self.mid_bytes > 0 and x.dtype in (torch.bfloat16, torch.float32) and x.is_contiguous()
                and self.slot_bytes < n <= self.mid_bytes)

    def mid(self, x: torch.Tensor) -> torch.Tensor:
        """In-place all-reduce of a mid-size ``x``, by pieces (a rank-invariant split, by size only): a launch copies a
        piece into this rank's mid slot while it adds the peer's piece before it; between two launches the one-block
        kernel on no element does the handshake (publish, wait for the peer, bump the sequence)."""
        flat = x.view(-1)
        n, el = flat.numel(), x.element_size()
        # up to four pieces of whole 256 KiB blocks, 1 MiB at least: both PCIe directions busy at once
        per = max(1 << 20, -(-(n * el) // 4 // 262144) * 262144) // el
        wide = int(self._ahead == 2)
        prev = None
        for lo in range(0, n, per):
            cur = (lo, min(per, n - lo))
            self._mid(flat, self.counter, self.mid_base, self.rank, self.mid_bytes, *(prev or (0, 0)), *cur, wide)
            self._run(self._empty(x.device), self.counter, self.base, self.rank, self.slot_bytes, self.timeout_ticks,
                      self.wait_log, self._ahead)
            prev = cur
        self._mid(flat, self.counter, self.mid_base, self.rank, self.mid_bytes, *prev, 0, 0, wide)
        return x

    def supports_mid_broadcast(self, x: torch.Tensor) -> bool:
        """A broadcast of ``x`` (any dtype, any size) through the mid slots, in pieces (rank-invariant choice)."""
        return self.mid_bytes > 0 and x.is_contiguous() and x.numel() > 0

    def mid_broadcast(self, x: torch.Tensor) -> torch.Tensor:
        """Rank 0's ``x`` over rank 1's, by bytes, a mid slot at a time: rank 0 copies a piece into its slot, both
        ranks do the handshake, rank 1 fetches the piece."""
        raw = x.view(-1).view(torch.uint8)
        for lo in range(0, raw.numel(), self.mid_bytes):
            piece = raw[lo: lo + self.mid_bytes]
            if self.rank == 0:
                self._mid_bytes(piece, self.counter, self.mid_base, self.rank, self.mid_bytes, 0, 0)
            self._run(self._empty(x.device), self.counter, self.base, self.rank, self.slot_bytes, self.timeout_ticks,
                      self.wait_log, self._ahead)
            if self.rank != 0:
                self._mid_bytes(piece, self.counter, self.mid_base, self.rank, self.mid_bytes, 1, int(self._ahead == 2))
        return x

    def exchange(self, mine: torch.Tensor, theirs: torch.Tensor) -> None:
        """Each rank's ``mine`` into the other's ``theirs`` (any dtype, the two as large as each other or a rank's
        last piece shorter), by bytes, a mid slot at a time."""
        send, recv = (t.view(-1).view(torch.uint8) for t in (mine, theirs))
        for lo in range(0, max(send.numel(), recv.numel()), self.mid_bytes):
            out, into = send[lo:lo + self.mid_bytes], recv[lo:lo + self.mid_bytes]
            if out.numel():
                self._mid_bytes(out, self.counter, self.mid_base, self.rank, self.mid_bytes, 0, 0)
            self._run(self._empty(mine.device), self.counter, self.base, self.rank, self.slot_bytes, self.timeout_ticks,
                      self.wait_log, self._ahead)
            if into.numel():
                self._mid_bytes(into, self.counter, self.mid_base, self.rank, self.mid_bytes, 1, int(self._ahead == 2))

    def _empty(self, device) -> torch.Tensor:
        """The handshake's no-element tensor (the one-block kernel publishes, waits and bumps the sequence)."""
        if getattr(self, "_no_elems", None) is None:
            self._no_elems = torch.empty(16, dtype=torch.float32, device=device)[:0]
        return self._no_elems

    def supports_gather(self, x: torch.Tensor) -> bool:
        """FREETOKEN_HOST_ALLGATHER (default 1): an all-gather of ``x`` through the slots (rank-invariant choice)."""
        return (_GATHER and x.is_contiguous() and (x.numel() * x.element_size()) % 4 == 0
                and x.numel() * x.element_size() <= self.slot_bytes)

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """``[2 * x.shape[0], *x.shape[1:]]``: rank 0's ``x`` then rank 1's, as all_gather_into_tensor leaves them."""
        out = x.new_empty((2 * x.shape[0], *x.shape[1:]))
        self._gather(x.view(-1).view(torch.int32), out.view(-1).view(torch.int32), self.counter, self.base, self.rank,
                     self.slot_bytes, self.timeout_ticks, self.wait_log)
        return out

    def hc_combine(self, x: torch.Tensor, residual: torch.Tensor, inj: torch.Tensor, norm_weight: torch.Tensor,
                   eps: float) -> torch.Tensor:
        """FREETOKEN_HOST_AR_HC_COMBINE: all-reduce ``x`` [rows, hidden] (in place), then hc_combine_rmsnorm(residual,
        x, inj, norm_weight, eps, 4, inplace=True) in the same launch; returns the normed streams."""
        if self._flags is None:
            self._flags = torch.zeros(2, dtype=torch.int32, device=x.device)
        rn = torch.empty_like(residual)
        self._hc(x, self.counter, self.base, self.rank, self.slot_bytes, self.timeout_ticks, self.wait_log, self._ahead,
                 residual, inj, norm_weight, rn, float(eps), self._flags)
        return rn

    def hc_chain(self, x: torch.Tensor, residual: torch.Tensor, inj: torch.Tensor, norm_weight: torch.Tensor,
                 eps: float, down: tuple[torch.Tensor, torch.Tensor], up: tuple[torch.Tensor, torch.Tensor],
                 exact: bool | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """FREETOKEN_HC_CHAIN: ``hc_combine``, then the next hyper-connection's int8 projections (weight, scale) of the
        normed streams in one launch: the mixed streams [rows, hidden] and the down projection's columns [rows, down
        rows]. ``exact`` (default: up to 4 rows): the bits of kernel/int8_gemv_exact.py's down and mix; past them those of
        kernel/int8_gemm_wmma.py's down, and its mix at shape (4, 1, 4)."""
        m = x.shape[0]
        exact = m <= 4 if exact is None else exact
        out = torch.empty_like(x)
        cols = torch.empty((m, down[0].shape[0]), dtype=torch.bfloat16, device=x.device)
        _chain().run(x, self.counter, self.base, self.rank, self.slot_bytes, self.timeout_ticks, self.wait_log, residual,
                     inj, norm_weight, torch.empty_like(residual), float(eps), *down, cols, *up, out, self._sync,
                     int(exact), 0)
        return out, cols

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self._run(x.view(-1), self.counter, self.base, self.rank, self.slot_bytes, self.timeout_ticks, self.wait_log,
                  self._ahead)
        return x
