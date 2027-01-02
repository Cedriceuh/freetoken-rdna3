"""Two-rank all-reduce of large messages through shared host memory, moved by the copy engines (FREETOKEN_DMA_ALLREDUCE=1).

Without peer access between the two GPUs, RCCL stages a prefill's all-reduce through host memory at ~10-11 GB/s, with
kernels that hold CUs while the bytes cross PCIe (7.8 ms for 80 MiB on the 7900 XTX + XT). Here each rank copies its
message to its slot of a shared pinned region with the copy engines (D2H), piece by piece, and flags each piece; the
other rank waits for the flag on a stream (hipStreamWaitValue64), copies the piece into a small VRAM ring (H2D) and adds
it to its own. Both PCIe directions work at once (28 GB/s each on these cards), no CU waits on the bus, and a rank adds
the same two values RCCL adds: the same bits (one addition per element, commutative).

Every runtime call is made on the caller's thread, in program order: a stream that waits on the other rank's flag can
share a hardware queue with RCCL's spinning kernels, and both ranks issuing everything in the same order is what keeps
those waits from forming a cycle (issued from a thread, a 96k-token read hung on an RCCL all-reduce behind them).

Env:
  FREETOKEN_DMA_ALLREDUCE=1            enable (with FREETOKEN_HOST_ALLREDUCE, two ranks, ROCm)
  FREETOKEN_DMA_ALLREDUCE=out          for a prefill whose experts cross PCIe meanwhile: a copy engine sends, a kernel adds
                                       the peer's piece straight from host memory. HIP's batch call puts a layer of
                                       experts on both copy engines and a message then waits for all of it (15-30 ms):
                                       the expert copies go one by one instead (FREETOKEN_BATCH_MEMCPY_ROCM=loop), and
                                       the messages take the engine they did not get (ordered_copy.py). Defaults of the
                                       three below: 4096, 112, 4096
  FREETOKEN_DMA_ALLREDUCE_SWAP=0       with "out": a message sent while its caller computes (prefill_hooks.SIDE_AR) keeps the
                                       kernel that reads host memory instead of the copy engine both ways
  FREETOKEN_PREFILL_EXPERT_BATCHES=0   with "out": the expert copies stay on HIP's stream copies
  FREETOKEN_PREFILL_ENGINE_ROWS=n      with "out": the slot-cache prompts that use them, from n tokens on (moe/offload_cache.py)
  FREETOKEN_PREFILL_EXPERTS_YIELD=0    with "out": they no longer pause while the caller waits for a message
  FREETOKEN_DMA_ALLREDUCE_MIN_KB       smallest message taken (default 20480: a 4096-token block); smaller ones stay on
                                       RCCL / the host path (a short prefill streams its experts over PCIe meanwhile)
  FREETOKEN_DMA_ALLREDUCE_SMALL_KB     with "1" (default 0: off): the messages from this size up to MIN_KB go both ways at
                                       once, each way on a copy engine of its own, in pieces of SMALL_PIECE_KB (1024):
                                       a short prompt's, where no expert crosses PCIe meanwhile
  FREETOKEN_DMA_ALLREDUCE_SLOT_MB      largest message (default 80: a 16k-token chunk of hidden 2560 in bf16)
  FREETOKEN_DMA_ALLREDUCE_PIECE_KB     piece size (default 8192); the VRAM ring holds 4 pieces
"""
from __future__ import annotations

import ctypes
import mmap
import os
import secrets

import torch

from .host_allreduce import _HIP_REGISTER_UNCACHED, _hip_library_path, _module
from .ordered_copy import CopyBatches, ManyCopies, OrderedCopier
from freetoken.moe import prefill_hooks

ENABLE_ENV = "FREETOKEN_DMA_ALLREDUCE"
_HDR = 4096
_RING = 4
_ALL = 0xFFFFFFFFFFFFFFFF
_D2H, _H2D = 2, 1
_GTE = 0  # hipStreamWaitValueGte


def enabled() -> bool:
    return os.environ.get(ENABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on", "out")


def send_only() -> bool:
    """FREETOKEN_DMA_ALLREDUCE=out."""
    return os.environ.get(ENABLE_ENV, "").strip().lower() == "out"


_lib = None


def _hip():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(_hip_library_path(), mode=ctypes.RTLD_GLOBAL)
        vp, sz = ctypes.c_void_p, ctypes.c_size_t
        lib.hipHostRegister.argtypes = [vp, sz, ctypes.c_uint]
        lib.hipHostUnregister.argtypes = [vp]
        lib.hipHostGetDevicePointer.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_uint]
        lib.hipMemcpyAsync.argtypes = [vp, vp, sz, ctypes.c_int, vp]
        lib.hipStreamWaitValue64.argtypes = [vp, vp, ctypes.c_uint64, ctypes.c_uint, ctypes.c_uint64]
        lib.hipStreamWriteValue64.argtypes = [vp, vp, ctypes.c_uint64, ctypes.c_uint]
        for f in ("hipHostRegister", "hipHostUnregister", "hipHostGetDevicePointer", "hipMemcpyAsync",
                  "hipStreamWaitValue64", "hipStreamWriteValue64"):
            getattr(lib, f).restype = ctypes.c_int
        _lib = lib
    return _lib


def _check(err: int, what: str) -> None:
    if err != 0:
        raise RuntimeError(f"DMA all-reduce: {what} failed ({err})")


class _Done:
    """``wait()``: the current stream waits for the sum (the all_reduce_async handle). ``parts``: an event a piece."""

    def __init__(self, event: torch.cuda.Event, parts: list | None = None, piece: int = 0, size: int = 0) -> None:
        self.event, self.parts, self.piece, self.size = event, parts, piece, size

    def wait(self) -> None:
        torch.cuda.current_stream().wait_event(self.event)

    def wait_part(self, num: int, of: int) -> None:
        """The current stream waits for the first ``num`` of ``of`` equal rows of the message only."""
        if self.parts is None:
            return self.wait()
        torch.cuda.current_stream().wait_event(self.parts[(self.size // of * num - 1) // self.piece])


class DmaAllReduce:
    """One per rank; ``cpu_group`` (gloo) only exchanges the shared-memory name at setup. Both ranks must call it with
    the same sizes in the same order (the choice in ``supports`` depends on dtype, size and layout only)."""

    def __init__(self, rank: int, world: int, cpu_group) -> None:
        if world != 2:
            raise ValueError("DMA all-reduce supports exactly two ranks")
        import torch.distributed as dist

        self.rank, self.peer = rank, 1 - rank
        self._shader_in = send_only()
        least, slot, piece = ("4096", "112", "4096") if self._shader_in else ("20480", "80", "8192")
        self.min_bytes = int(os.environ.get("FREETOKEN_DMA_ALLREDUCE_MIN_KB", least)) << 10
        self.slot_bytes = int(os.environ.get("FREETOKEN_DMA_ALLREDUCE_SLOT_MB", slot)) << 20
        self.piece = int(os.environ.get("FREETOKEN_DMA_ALLREDUCE_PIECE_KB", piece)) << 10
        size = _HDR + 2 * self.slot_bytes
        name = [f"/dev/shm/freetoken-dmaar-{os.getpid()}-{secrets.token_hex(6)}" if rank == 0 else None]
        dist.broadcast_object_list(name, src=0, group=cpu_group)
        if rank == 0:
            fd = os.open(name[0], os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            os.ftruncate(fd, size)
        dist.barrier(group=cpu_group)
        if rank != 0:
            fd = os.open(name[0], os.O_RDWR)
        self._map = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fd)
        dist.barrier(group=cpu_group)
        if rank == 0:
            os.unlink(name[0])  # both ranks hold the mapping; nothing is left in /dev/shm
        self._host = ctypes.addressof(ctypes.c_char.from_buffer(self._map))
        hip = _hip()
        flags = 0x2 | (_HIP_REGISTER_UNCACHED if self._shader_in else 0)  # mapped; 16-byte loads need uncached pages
        _check(hip.hipHostRegister(ctypes.c_void_p(self._host), size, flags), "hipHostRegister")
        dev = ctypes.c_void_p()
        _check(hip.hipHostGetDevicePointer(ctypes.byref(dev), ctypes.c_void_p(self._host), 0), "hipHostGetDevicePointer")
        flags = int(dev.value)
        # pieces of rank r's slot in host memory, and pieces of the other slot rank r has copied in (cumulative)
        self._ready = [ctypes.c_void_p(flags + r * 64) for r in range(2)]
        self._read = [ctypes.c_void_p(flags + 256 + r * 64) for r in range(2)]
        self._slot = [self._host + _HDR + r * self.slot_bytes for r in range(2)]
        # D2H; H2D and the sums. "out": hardware queues of their own (the high-priority pool), not the expert copies'
        prio = -1 if self._shader_in else 0
        self._out, self._in = torch.cuda.Stream(priority=prio), torch.cuda.Stream(priority=prio)
        device = torch.cuda.current_device()
        self._sender = None
        if self._shader_in:
            self._peer_dev = int(dev.value) + _HDR + self.peer * self.slot_bytes
            self._mine_dev = int(dev.value) + _HDR + self.rank * self.slot_bytes
            self._sender = OrderedCopier(self._host + self.rank * 64)
            # FREETOKEN_DMA_ALLREDUCE_SWAP
            self._swap = os.environ.get("FREETOKEN_DMA_ALLREDUCE_SWAP", "1") == "1"
            self._stage: torch.Tensor | None = None
            # the experts' engine is the other one: HIP's choice, avoided, or ours (FREETOKEN_PREFILL_EXPERT_BATCHES)
            self._experts = None
            if os.environ.get("FREETOKEN_PREFILL_EXPERT_BATCHES", "1") == "1":
                # FREETOKEN_PREFILL_EXPERTS_YIELD
                yields = os.environ.get("FREETOKEN_PREFILL_EXPERTS_YIELD", "1") == "1"
                at = 512 + self.rank * 64
                self._experts = CopyBatches(self._host + at, int(dev.value) + at, 2, self._sender, yields)
                prefill_hooks.EXPERT_BATCHES[0] = self._experts
                # FREETOKEN_PREFILL_ENGINE_ROWS
                self._many = ManyCopies(self._host + 256 + at, int(dev.value) + 256 + at, self._sender, yields)
                prefill_hooks.EXPERT_MANY[0] = self._many if self._many.ok else None
            else:
                prefill_hooks.EXPERTS_QUEUED[0] = self._sender.avoid_busy_engine
            self._add, self._fetch = _module().mid, _module().mid_bytes
            self._zero = torch.zeros(1, dtype=torch.int64, device=device)
        else:
            self._ring = torch.empty(_RING * self.piece, dtype=torch.uint8, device=device)
        self.small_bytes = 0 if self._shader_in else int(os.environ.get("FREETOKEN_DMA_ALLREDUCE_SMALL_KB", "0")) << 10
        if self.small_bytes:
            self.small_piece = int(os.environ.get("FREETOKEN_DMA_ALLREDUCE_SMALL_PIECE_KB", "1024")) << 10
            self._sender, self._experts = OrderedCopier(self._host + self.rank * 64), None
            self._small_slot = [int(dev.value) + _HDR + r * self.slot_bytes for r in range(2)]  # the copy engines' addresses
            self._stage = torch.empty(self.min_bytes, dtype=torch.uint8, device=device)
        if self._sender is not None:
            self._sender.claim_engines(self._small_slot[self.rank] if self.small_bytes else self._mine_dev)
        self._pieces = 0  # pieces each rank has sent so far: the same count on both ranks
        # trade_async: its pieces' size, the count after the last trade, the count after the last message of another kind
        self.trade_piece = int(os.environ.get("FREETOKEN_DMA_TRADE_KB", "2048")) << 10
        self._traded = self._plain = 0
        dist.barrier(group=cpu_group)

    def close(self) -> None:
        if getattr(self, "_map", None) is None:
            return
        torch.cuda.synchronize()
        if self._sender is not None:
            if self._experts is not None:  # first: it looks at the sender's messages
                self._experts.close()
                self._many.close()
                prefill_hooks.EXPERT_BATCHES[0] = prefill_hooks.EXPERT_MANY[0] = self._experts = self._many = None
            self._sender.close()
            self._sender = None
        _hip().hipHostUnregister(ctypes.c_void_p(self._host))
        self._map.close()
        self._map = None

    def supports_trade(self) -> bool:
        return not self._shader_in and not torch.cuda.is_current_stream_capturing()

    def trade_async(self, send: torch.Tensor, recv: torch.Tensor, add: bool) -> _Done:
        """Queue each rank's ``send`` into the other's ``recv``, over it or added to it (``add``); the two directions may
        differ in size. Neither may be touched until ``wait()``. Several trades are on their way at once: their pieces take
        turns in the slot, and each waits only for the reader of the piece it writes over."""
        hip = _hip()
        start = torch.cuda.current_stream().record_event()
        self._out.wait_event(start)
        self._in.wait_event(start)
        so, si = ctypes.c_void_p(self._out.cuda_stream), ctypes.c_void_p(self._in.cuda_stream)
        el, piece = recv.element_size(), self.trade_piece
        out, into = send.numel() * send.element_size(), recv.numel() * el
        mine, theirs, src, flat = self._slot[self.rank], self._slot[self.peer], send.data_ptr(), recv.view(-1)
        ring, turns, held = self._ring.view(recv.dtype), self._ring.numel() // piece, self.slot_bytes // piece
        base = self._pieces
        if base != self._traded:  # the other messages start at the slot's first byte: their readers have to be done
            self._plain = base
        for i, off in enumerate(range(0, max(out, into), piece)):
            g, at = base + i + 1, (base + i) % held * piece
            if off < out:
                _check(hip.hipStreamWaitValue64(so, self._read[self.peer], max(g - held, self._plain), _GTE, _ALL), "hipStreamWaitValue64")
                _check(hip.hipMemcpyAsync(ctypes.c_void_p(mine + at), ctypes.c_void_p(src + off), min(piece, out - off), _D2H, so), "D2H")
            _check(hip.hipStreamWriteValue64(so, self._ready[self.rank], g, 0), "hipStreamWriteValue64")
            if off < into:
                ln, k = min(piece, into - off), (base + i) % turns * piece
                _check(hip.hipStreamWaitValue64(si, self._ready[self.peer], g, _GTE, _ALL), "hipStreamWaitValue64")
                to = self._ring.data_ptr() + k if add else recv.data_ptr() + off
                _check(hip.hipMemcpyAsync(ctypes.c_void_p(to), ctypes.c_void_p(theirs + at), ln, _H2D, si), "H2D")
                _check(hip.hipStreamWriteValue64(si, self._read[self.rank], g, 0), "hipStreamWriteValue64")
                if add:
                    with torch.cuda.stream(self._in):
                        flat[off // el:(off + ln) // el].add_(ring[k // el:(k + ln) // el])
            else:
                _check(hip.hipStreamWriteValue64(si, self._read[self.rank], g, 0), "hipStreamWriteValue64")
        self._pieces = self._traded = base + (max(out, into) + piece - 1) // piece
        # both ways: ``send`` may be freed or written once its bytes have left
        self._in.wait_event(self._out.record_event())
        return _Done(self._in.record_event())

    def supports(self, x: torch.Tensor) -> bool:
        n = x.numel() * x.element_size()
        return (x.dtype in (torch.bfloat16, torch.float32) and x.is_contiguous()
                and (self.small_bytes or self.min_bytes) <= n <= self.slot_bytes
                and not torch.cuda.is_current_stream_capturing())

    def is_small(self, x: torch.Tensor) -> bool:
        return 0 < self.small_bytes and x.numel() * x.element_size() < self.min_bytes

    def _reduce_small(self, x: torch.Tensor) -> None:
        """The sum on the current stream, its two halves on the two copy engines at once (FREETOKEN_DMA_ALLREDUCE_SMALL_KB)."""
        n, base = x.numel() * x.element_size(), self._pieces
        self._pieces = base + (n + self.small_piece - 1) // self.small_piece
        self._sender.swap(x, self._stage[:n], self._small_slot[self.rank], self._small_slot[self.peer], self.small_piece, base,
                          ready=self._host + self.peer * 64, read=self._host + 256 + self.rank * 64,
                          after=self._read[self.peer].value, engine_in=2)
        # the other rank's bytes are here, and this rank's have left (the sum overwrites them)
        self._sender.wait(self._read[self.rank].value, self._pieces, self._ready[self.rank].value, self._pieces)
        x.view(-1).add_(self._stage[:n].view(x.dtype))

    def all_reduce_async(self, x: torch.Tensor) -> _Done | None:
        """Queue the in-place sum of ``x`` on both ranks; ``x`` must stay alive and untouched until ``wait()``. None: a small
        message, queued on the current stream."""
        if self.is_small(x):
            self._reduce_small(x)
            return None
        if self._shader_in:
            return self._reduce_swap(x) if self._swap and prefill_hooks.SIDE_AR[0] else self._reduce_out(x)
        hip = _hip()
        start = torch.cuda.Event()
        start.record()
        self._out.wait_event(start)
        so, si = ctypes.c_void_p(self._out.cuda_stream), ctypes.c_void_p(self._in.cuda_stream)
        n, el = x.numel() * x.element_size(), x.element_size()
        base = self._pieces
        mine, theirs = self._slot[self.rank], self._slot[self.peer]
        # the other rank has copied in every piece of this rank's earlier messages: the slot can be written again
        _check(hip.hipStreamWaitValue64(so, self._read[self.peer], base, _GTE, _ALL), "hipStreamWaitValue64")
        flat, ring, src, dst = x.view(-1), self._ring.view(x.dtype), x.data_ptr(), self._ring.data_ptr()
        parts = [] if prefill_hooks.LATE_AR[0] is not None else None
        for i, off in enumerate(range(0, n, self.piece)):
            ln, g, k = min(self.piece, n - off), base + i + 1, i % _RING
            _check(hip.hipMemcpyAsync(ctypes.c_void_p(mine + off), ctypes.c_void_p(src + off), ln, _D2H, so), "D2H")
            _check(hip.hipStreamWriteValue64(so, self._ready[self.rank], g, 0), "hipStreamWriteValue64")
            # the other rank's piece is in host memory, and this rank's too (the sum overwrites it); the ring slot was
            # last read by a sum earlier on this stream
            _check(hip.hipStreamWaitValue64(si, self._ready[self.peer], g, _GTE, _ALL), "hipStreamWaitValue64")
            _check(hip.hipStreamWaitValue64(si, self._ready[self.rank], g, _GTE, _ALL), "hipStreamWaitValue64")
            _check(hip.hipMemcpyAsync(ctypes.c_void_p(dst + k * self.piece), ctypes.c_void_p(theirs + off), ln, _H2D, si),
                   "H2D")
            _check(hip.hipStreamWriteValue64(si, self._read[self.rank], g, 0), "hipStreamWriteValue64")
            with torch.cuda.stream(self._in):
                p0 = k * self.piece // el
                flat[off // el:(off + ln) // el].add_(ring[p0:p0 + ln // el])
            if parts is not None:
                parts.append(self._in.record_event())
        self._pieces = base + (n + self.piece - 1) // self.piece
        done = torch.cuda.Event()
        done.record(self._in)
        return _Done(done, parts, self.piece, n)

    def _announce(self, base: int, pieces: int) -> None:
        """The caller waits for the message whose copies were just queued: the expert copies pause meanwhile. Not for a
        message sent beside a computation: it uses the bus towards the GPU half of its time only, the experts need the rest."""
        self._sender.announce(self._host + 256 + self.rank * 64, base + pieces)

    def _reduce_out(self, x: torch.Tensor) -> _Done:
        hip = _hip()
        start = torch.cuda.current_stream().record_event()
        self._out.wait_event(start)
        self._in.wait_event(start)
        si = ctypes.c_void_p(self._in.cuda_stream)
        n, el, base = x.numel() * x.element_size(), x.element_size(), self._pieces
        offs = torch.arange(0, n, self.piece, dtype=torch.int64)
        with torch.cuda.stream(self._out):
            # sent once the other rank has added every piece of this rank's earlier messages (the slot is written again)
            self._sender.copy(offs + self._mine_dev, offs + x.data_ptr(), (n - offs).clamp(max=self.piece), to_host=True,
                              first=base + 1, each=True, after=(self._read[self.peer].value, base))
        self._announce(base, len(offs))
        flat = x.view(-1)
        for i, off in enumerate(range(0, n, self.piece)):
            ln, g = min(self.piece, n - off), base + i + 1
            with torch.cuda.stream(self._in):
                # the other rank's piece is in host memory, and this rank's too (the sum overwrites it)
                self._sender.wait(self._ready[self.peer].value, g, self._ready[self.rank].value, g)
                # the mid slots' add step, whose peer slot (parity 0) is this piece
                self._add(flat, self._zero, self._peer_dev + off - 2 * self.peer * self.slot_bytes, self.rank,
                          self.slot_bytes, off // el, ln // el, 0, 0, 1)
            _check(hip.hipStreamWriteValue64(si, self._read[self.rank], g, 0), "hipStreamWriteValue64")
        self._pieces = base + (n + self.piece - 1) // self.piece
        return _Done(self._in.record_event())

    def _reduce_swap(self, x: torch.Tensor) -> _Done:
        """``_reduce_out`` for a message whose caller computes meanwhile: the copy engine brings the other rank's bytes to VRAM
        too, and one short kernel adds them. A kernel that reads host memory gets no waves beside a GEMM that fills the
        GPU: the message stood still until that one ended."""
        n, base = x.numel() * x.element_size(), self._pieces
        if self._stage is None or self._stage.numel() < n:
            torch.cuda.synchronize()
            self._stage = torch.empty(n, dtype=torch.uint8, device=x.device)
        self._in.wait_event(torch.cuda.current_stream().record_event())
        self._pieces = base + (n + self.piece - 1) // self.piece
        with torch.cuda.stream(self._in):
            self._sender.swap(x, self._stage[:n], self._mine_dev, self._peer_dev, self.piece, base,
                              ready=self._host + self.peer * 64, read=self._host + 256 + self.rank * 64,
                              after=self._read[self.peer].value)
            self._sender.wait(self._read[self.rank].value, self._pieces)
            x.view(-1).add_(self._stage[:n].view(x.dtype))
        return _Done(self._in.record_event())

    def supports_exchange(self, mine: torch.Tensor, theirs: torch.Tensor) -> bool:
        """Rank-invariant: both ranks see the two sizes."""
        sizes = [t.numel() * t.element_size() for t in (mine, theirs)]
        return (self._shader_in and mine.is_contiguous() and theirs.is_contiguous() and min(sizes) >= self.piece // 4
                and max(sizes) <= self.slot_bytes)

    def exchange(self, mine: torch.Tensor, theirs: torch.Tensor) -> None:
        """Each rank's ``mine`` into the other's ``theirs`` (any dtype, by bytes; the sizes may differ)."""
        send, recv = (t.view(-1).view(torch.uint8) for t in (mine, theirs))
        n, base = send.numel(), self._pieces
        if self._swap and prefill_hooks.SIDE_AR[0]:  # beside a computation: _reduce_swap's reason
            self._pieces = base + (max(n, recv.numel()) + self.piece - 1) // self.piece
            self._sender.swap(send, recv, self._mine_dev, self._peer_dev, self.piece, base,
                              ready=self._host + self.peer * 64, read=self._host + 256 + self.rank * 64,
                              after=self._read[self.peer].value)
            self._sender.wait(self._read[self.rank].value, self._pieces)
            return
        offs = torch.arange(0, max(n, recv.numel()), self.piece, dtype=torch.int64)
        sizes = (n - offs).clamp(max=self.piece)
        # a rank whose message ends first still reports the other's piece count
        src, sizes = torch.where(sizes > 0, offs, 0), torch.where(sizes > 0, sizes, 16)
        self._sender.copy(offs + self._mine_dev, src + send.data_ptr(), sizes, to_host=True, first=base + 1, each=True,
                          after=(self._read[self.peer].value, base))
        self._announce(base, len(offs))
        cur = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        for i, off in enumerate(offs.tolist()):
            into = recv[off:off + self.piece]
            self._sender.wait(self._ready[self.peer].value, base + i + 1)
            if into.numel():
                self._fetch(into, self._zero, self._peer_dev + off - 2 * self.peer * self.slot_bytes, self.rank,
                            self.slot_bytes, 1, 1)
            _check(_hip().hipStreamWriteValue64(cur, self._read[self.rank], base + i + 1, 0), "hipStreamWriteValue64")
        self._pieces = base + len(offs)
        # nothing may write over ``mine`` before it has left
        self._sender.wait(self._ready[self.rank].value, self._pieces)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        done = self.all_reduce_async(x)
        if done is not None:
            done.wait()
        return x
