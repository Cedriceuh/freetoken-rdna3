"""The served model (W7a): the embedding, the 43 served layers, the expert slot tier and W4's head.

``served.ServedLayer`` is one decoder layer; this module is the model around it, and only two pieces are new:

- ``ExpertSlots`` -- the expert tier. The 42 routed layers' banks are 119.4 GiB and cannot be resident, so the model
  holds a VRAM pool of 5.96 MB slots (one expert's fused gate|up rows plus its down rows) and fills a slot from the
  file's packed rows when a route misses. The rows are a **memmap view** (``GgufTensorInfo.data``), never pinned and
  never copied to RAM: the page cache is the tier, and the pool is the only resident copy. ``select`` answers the same
  contract as ``ggml_moe.FixedBank``, so the expert kernels are K2's, unchanged, on a remapped id per route.
- ``ServedModel`` -- the glue: the embedding rows, the four mHC streams, the layers in order, and
  ``sampling.sampler_input`` for the head, so a greedy token comes from the path W4 closed.

``forward`` re-runs the whole prefix through the 43 layers (W7a's gate: one shot, no cache). ``allocate_caches`` +
``prefill`` + ``step`` are the cached path (W7b): the prefill writes each layer's rows a chunk at a time and a decode
step reads them, so a step's key set is the window plus the pooled rows -- constant in the prefix's length.
"""

from __future__ import annotations

import mmap
import os
import threading
import time
import warnings
from collections import OrderedDict

import numpy as np
import torch

from freetoken.layers.quantization.ggml_types import pad_rows
from freetoken.third_party.gguf import quants
from freetoken.third_party.gguf.constants import GGMLQuantizationType

from .args import Ernie55Args
from .ggml_moe import PoolOverflow
from .hca import STEP_PARAMS, dsa_step_params, step_params
from .model import Ernie55Head
from .sampling import sampler_input
from .served import ServedLayer, dense_tensor

def packed_rows(info) -> torch.Tensor:
    """One stacked ``[E, rows, row_bytes]`` view of the file's packed expert rows -- zero copy, memmap-backed."""
    k, rows, experts = info.ne
    raw = np.asarray(info.data())
    with warnings.catch_warnings():  # torch warns about the read-only numpy view; nothing writes through it
        warnings.simplefilter("ignore", UserWarning)
        return torch.from_numpy(raw).view(experts, rows, info.nbytes // (experts * rows))


def _pool(shape: tuple[int, int, int], ggml_type: int, k: int, device: torch.device) -> torch.Tensor:
    """A ``[slots, rows, row]`` uint8 pool with the zero rows ggml's MMQ tail reads past the end (``experts._device_bank``)."""
    slots, rows, row = shape
    flat = torch.empty(slots * rows + pad_rows(ggml_type, k), row, dtype=torch.uint8, device=device)
    flat[slots * rows :].zero_()
    return flat[: slots * rows].view(shape)


_STUB_SELECT = os.getenv("FREETOKEN_ERNIE_STUB_SELECT") == "1"
# The decode's missed experts on the CPU pool instead of a copy into a slot (the layout every fast offload port of this
# model uses), on by default; FREETOKEN_ERNIE_CPU_EXPERTS=0 copies every miss into a slot (the port's first shape).
# A decode step never changes the pool: a route whose expert is not resident is computed by the CPU pool from the
# mapped file. Measured at a 3.8k prompt, 1,400 slots a card: 174 ms a step copying, 151 with the pool; promoting a
# missed expert into a slot costs more than it returns here, synchronously (167-207 ms at 8/2 uses) or from a
# background thread (196-212 ms: the copies take the memory bandwidth the pool runs on).
_CPU_EXPERTS = os.getenv("FREETOKEN_ERNIE_CPU_EXPERTS", "1") not in ("", "0")
_CPU_THREADS = int(os.getenv("FREETOKEN_ERNIE_CPU_THREADS", "14") or 14)
# The resident tier: no expert is read from the drive after the load. Each card seats its most-routed experts in VRAM
# for good (``slots - _SCRATCH`` of them, chosen by a routing profile) and those are **not** kept in RAM; every other
# expert of the card's layers is copied once into anonymous RAM, and the file's pages are released. Without it the
# slots are only a cache, so the whole 119.4 GiB of experts must also sit in the page cache, which a 125 GiB machine
# cannot hold (measured: 30.5 GiB read off the drive during one 34k prefill).
_RESIDENT = os.getenv("FREETOKEN_ERNIE_RESIDENT", "0") not in ("", "0")
# slots a card left to the LRU (prefill streaming); "400,300" gives each card its own (the last value for the others)
_SCRATCH = tuple(int(part) for part in (os.getenv("FREETOKEN_ERNIE_SCRATCH", "400") or "400").split(","))


def scratch_of(device: torch.device) -> int:
    """The pool slots a card leaves to the LRU: its own entry of FREETOKEN_ERNIE_SCRATCH, or the last one."""
    return _SCRATCH[min(device.index or 0, len(_SCRATCH) - 1)]
_PROFILE = os.getenv("FREETOKEN_ERNIE_PROFILE", "")


def profile_counts(profile: str = _PROFILE) -> dict:
    """The routing profile's per-layer route counts (``{"<layer>": [count an expert]}``; empty without the file)."""
    import json
    from pathlib import Path

    path = Path(profile) if profile else Path(__file__).with_name("routing_profile.json")
    return json.loads(path.read_text())["counts"] if path.exists() else {}


def resident_keys(experts: int, layers, count: int, profile: str = _PROFILE) -> list[tuple[int, int]]:
    """The ``count`` most-routed ``(layer, expert)`` pairs of ``layers`` by the routing profile (a JSON of per-layer
    route counts over a corpus, ``routing_profile.json`` beside this module unless ``profile`` names another).
    Without a profile the choice is the lowest expert ids, spread evenly over the layers."""
    counts = profile_counts(profile)
    scored = []
    for layer in layers:
        row = counts.get(str(layer))
        for expert in range(experts):
            scored.append((-(row[expert] if row else 0), expert, layer))
    scored.sort()
    return [(layer, expert) for _, expert, layer in scored[: max(0, count)]]


class RamBank:
    """The experts that are not seated in VRAM, in anonymous RAM: ``rows[layer] = (gate, up, down)`` like the file's.

    One sparse mapping a tensor (4 KiB pages, so an expert that is skipped costs nothing: its range is page-aligned
    and never touched), filled from the file once; ``drop_file`` then releases the file's pages, which is what turns
    "the page cache holds the checkpoint" into "RAM holds what VRAM does not"."""

    def __init__(self, index) -> None:
        self.index = index
        self.rows: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._maps: list = []
        self.bytes = 0

    def reserve(self, layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The layer's three mappings, empty: address space only, so the CPU pool can be built on them (it keeps raw
        addresses) before a byte of RAM is taken."""
        import mmap

        out = []
        flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | getattr(mmap, "MAP_NORESERVE", 0)
        for role in ("gate", "up", "down"):
            info = self.index[f"blk.{layer}.ffn_{role}_exps.weight"]
            mapping = mmap.mmap(-1, info.nbytes, flags=flags)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                out.append(torch.frombuffer(mapping, dtype=torch.uint8).view(packed_rows(info).shape))
            self._maps.append(mapping)
        self.rows[layer] = tuple(out)
        return self.rows[layer]

    def load(self, layer: int, skip: set) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Copy the layer's experts that are not in ``skip`` from the file into its mappings."""
        if layer not in self.rows:
            self.reserve(layer)
        for role, dst in zip(("gate", "up", "down"), self.rows[layer]):
            src = packed_rows(self.index[f"blk.{layer}.ffn_{role}_exps.weight"])
            experts = int(src.shape[0])
            expert = 0
            while expert < experts:  # runs of consecutive experts that stay in RAM, one copy a run
                if (layer, expert) in skip:
                    expert += 1
                    continue
                first = expert
                while expert < experts and (layer, expert) not in skip:
                    expert += 1
                dst[first:expert].copy_(src[first:expert])
                self.bytes += (expert - first) * int(src[0].numel())
        return self.rows[layer]

    def pin(self, layer: int, skip: set) -> int:
        """Register the layer's experts that are in RAM with the current card, an expert and a role a range, so that
        one of them can leave the bank later (a reseat) without touching its neighbours. Returns the ranges made."""
        made = 0
        for rows in self.rows[layer]:
            for expert in range(int(rows.shape[0])):
                if (layer, expert) not in skip:
                    _pin_rows(rows[expert])
                    made += 1
        return made

    def drop_dense(self) -> None:
        """Release the file's pages of everything that is not an expert bank (the cards hold those tensors)."""
        for name, info in self.index.items():
            if "_exps." not in name and not name.startswith("token_embd"):
                self._release(info)

    def drop_file(self, layer: int) -> None:
        """Release the file's pages of this layer's experts (this process's mapping first, then the page cache)."""
        for role in ("gate", "up", "down"):
            self._release(self.index[f"blk.{layer}.ffn_{role}_exps.weight"])

    @staticmethod
    def _release(info) -> None:
        import ctypes
        import mmap

        page = mmap.PAGESIZE
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            address = int(torch.from_numpy(np.asarray(info.data())).data_ptr())
        start = (address + page - 1) // page * page
        length = (address + info.nbytes) // page * page - start
        if length > 0:
            ctypes.CDLL(None, use_errno=True).madvise(ctypes.c_void_p(start), ctypes.c_size_t(length), 4)  # DONTNEED
        fd = os.open(info.path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, info.offset, info.nbytes, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)

# The decode's admission into a slot: a missed expert is copied in once its decayed use count exceeds, by this margin,
# that of the least used among the pool's `_ADMIT_SCAN` oldest entries (0 = never: the pool only changes in a prefill).
# On a 256-step routing trace at a 3.8k prompt (1,400 slots a card) this is 67 / 78 % of the routes resident for ~10
# copies a step, where recency (copy every miss) is 62 / 73 % for 136 and a pool left as the prefill filled it 15 %.
# The margin, measured through the pair server once a promotion's copy was the step's only host cost (1 / 2 / 4 / 8):
# one request 38-40 / 40-41 / 37.5-39.6 / 40-43 ms a token, two requests 52.5 / 50 / 47.8 / 52.2 ms each -- 4.
_ADMIT_MARGIN = float(os.getenv("FREETOKEN_ERNIE_ADMIT_MARGIN", "4") or 0) or float("inf")
_ADMIT_SCAN = 64
_ADMIT_DECAY = 0.98 ** (1.0 / 21.0)  # ~2 % a decode step (a card's ~21 selects)
_CPU_ROWS = int(os.getenv("FREETOKEN_ERNIE_CPU_ROWS", "4") or 4)  # rows a call may hand the pool: decode steps only
# FREETOKEN_ERNIE_PREFILL_CPU_ROWS=R (0 = off): in a prefill chunk of at most FREETOKEN_ERNIE_CPU_CHUNK_ROWS rows, an
# expert that is not on the card and serves at most R of the chunk's rows is computed by the CPU pool instead of being
# copied to the card. A copy is ~0.27 ms whatever the rows it serves, a CPU route ~0.1 ms, and the pool works while the
# other experts are copied: of a 1.3k-token chunk's missing experts, 37 % serve at most 5 rows (12k routes for 4.9k
# copies). Measured through the pair server at R=5: a 29k-token prompt 64 -> 47.5 s, a conversation's 1.3k-token turn
# 5.5-6.1 -> 4.4-5.0 s; next-token NLL 1.8316 against 1.8324 (8k tokens, 1,344-row chunks) and 1.6121 against 1.6122
# (16k, 4,096-row chunks). R=8 and 12: 46.2 and 46.1 s on the 29k prompt, 5 is the best on the small chunk. On by
# default with the resident tier only (the pool then reads RAM; reading the mapped file this way was not measured).
_PREFILL_CPU_ROWS = int(os.getenv("FREETOKEN_ERNIE_PREFILL_CPU_ROWS", "") or (5 if _RESIDENT else 0))
_CPU_CHUNK_ROWS = int(os.getenv("FREETOKEN_ERNIE_CPU_CHUNK_ROWS", "4096") or 4096) if _PREFILL_CPU_ROWS > 0 else 0
# FREETOKEN_ERNIE_SPILL_ROUTES=N (0 = off): a prefill chunk whose layer needs more experts than the pool holds used to
# be split in two, each part filling its own experts -- the second part's copies wait for the first part's kernels.
# With N > 0 the experts in excess, the ones that serve the fewest rows among those not on the card, go to the CPU
# pool instead (as the rare ones already do) when that is at most N routes; past N the chunk is split as before.
_SPILL_ROUTES = int(os.getenv("FREETOKEN_ERNIE_SPILL_ROUTES", "0") or 0) if _PREFILL_CPU_ROWS > 0 else 0
# FREETOKEN_ERNIE_RESEAT=1 (the resident tier only): the seats follow what is decoded. Each pool keeps a decayed count
# of the routes of the tokens it decodes (halving every _RESEAT_HALF decoded tokens; the routing profile is the
# starting count, worth _RESEAT_PRIOR tokens) and, at the end of a prompt and every _RESEAT_EVERY decode steps, swaps
# its least-counted seated experts with the most-counted ones that are in RAM, while the newcomer's count beats the
# seat's by _RESEAT_MARGIN and by _RESEAT_FLOOR routes: the evicted expert's rows go back to its own place in the RAM
# bank, the promoted one's RAM pages are released, so neither RAM nor VRAM changes. Which experts the card computes
# and which the CPU pool computes changes with it, as it already does with the decode's admissions.
# The prompts' routes are NOT counted: replayed on a trace of three 23k-token prompts and their answers, counting
# them left fewer of the decode's routes on the card than the profile alone (46-51 % against 49.8 % on the 20 GB
# card), where the decoded tokens alone give 57 % (67.4 -> 75.6 % on the 24 GB card) -- the best fixed set for that
# whole trace, known in advance, is 58.7 / 78.0 %.
_RESEAT = os.getenv("FREETOKEN_ERNIE_RESEAT", "0") not in ("", "0")
_RESEAT_HALF = float(os.getenv("FREETOKEN_ERNIE_RESEAT_HALF", "4000") or 4000)
_RESEAT_PRIOR = float(os.getenv("FREETOKEN_ERNIE_RESEAT_PRIOR", "100") or 100)
_RESEAT_EVERY = int(os.getenv("FREETOKEN_ERNIE_RESEAT_EVERY", "32") or 0)
_RESEAT_MARGIN = float(os.getenv("FREETOKEN_ERNIE_RESEAT_MARGIN", "1.25") or 1.25)
_RESEAT_FLOOR = float(os.getenv("FREETOKEN_ERNIE_RESEAT_FLOOR", "8") or 8)
# FREETOKEN_ERNIE_ROUTE_TRACE=<path prefix>: each pool keeps every call's routes in order and `dump_trace` writes them
# (a census for the seat policy's offline replay; the pair's halves dump at a prompt's end and at a stats request).
_ROUTE_TRACE = os.getenv("FREETOKEN_ERNIE_ROUTE_TRACE", "")


def _release_rows(rows: torch.Tensor) -> None:
    """Give an expert's rows of the anonymous RAM bank back to the system (whole pages; they read as zeros after)."""
    import ctypes
    import mmap

    page = mmap.PAGESIZE
    address = int(rows.data_ptr())
    start = (address + page - 1) // page * page
    length = (address + rows.numel() * rows.element_size()) // page * page - start
    if length > 0:
        ctypes.CDLL(None, use_errno=True).madvise(ctypes.c_void_p(start), ctypes.c_size_t(length), 4)  # DONTNEED


def _pin_rows(rows: torch.Tensor) -> None:
    """Lock an expert's rows of the RAM bank where they are and register them with the current card (_BANK_PIN)."""
    import ctypes

    from freetoken.kernel.pinned import host_register

    address, length = int(rows.data_ptr()), rows.numel() * rows.element_size()
    if address % mmap.PAGESIZE or length % mmap.PAGESIZE:  # a range shares no page with its neighbours: each expert is pinned alone
        raise ValueError(f"FREETOKEN_ERNIE_BANK_PIN: an expert's rows ({length} bytes at {address:#x}) are not whole pages")
    if ctypes.CDLL(None, use_errno=True).mlock(ctypes.c_void_p(address), ctypes.c_size_t(length)):
        raise OSError(ctypes.get_errno(), f"mlock of {length} bytes of the expert bank failed (ulimit -l?)")
    host_register(address, length)


class HostExperts:
    """The decode's missed experts, computed by the fork's CPU MoE pool (ggml-cpu rows + the SiTU epilogue).

    The pool reads the packed rows **in place from the mapped file** -- the gate, up and down tensors of each layer as
    the GGUF stores them (``[E, I, row]`` twice and ``[E, H, row]``), no host copy: the page cache is the RAM tier, and
    the experts a VRAM slot holds simply stop being read. One instance a process: the pool pins cores and is not
    re-entrant.
    """

    def __init__(self, index, args: Ernie55Args, device: torch.device, *, threads: int = _CPU_THREADS,
                 first_layer: int = 1, bank: dict | None = None, max_rows: int | None = None, cores=None) -> None:
        from types import SimpleNamespace

        from freetoken.moe.cpu_executor import CpuMoeExecutor

        self.first = first_layer
        # `bank` (the resident tier's RAM rows, by layer) replaces the file's mapping for the layers it holds
        rows = [(bank or {}).get(layer) or
                tuple(packed_rows(index[f"blk.{layer}.ffn_{role}_exps.weight"]) for role in ("gate", "up", "down"))
                for layer in range(first_layer, args.num_layers)]
        self.rows = rows  # the views keep the mappings alive: the pool holds raw addresses into them
        types = {"gate_up_type": int(index[f"blk.{first_layer}.ffn_gate_exps.weight"].ggml_type),
                 "down_type": int(index[f"blk.{first_layer}.ffn_down_exps.weight"].ggml_type)}
        cache = SimpleNamespace(
            quant_format="gguf",
            bank_sources={"gate_up": [r[0] for r in rows], "up": [r[1] for r in rows], "down": [r[2] for r in rows]},
            num_layers=len(rows), num_experts=int(rows[0][0].shape[0]), decode_target="cpu", cpu_executor=None)
        # The pool's workers are pinned to cores at creation. Two processes (the pair's halves) must not share them, so
        # a caller names this process's cores (FREETOKEN_ERNIE_CPU_CORES="lo-hi"); the main thread's own affinity and
        # torch's thread count are restored afterwards (the executor clamps both for a pool that spins -- this one
        # does not: parking the workers costs nothing measurable here, 0.494 against 0.492 ms for a 4-route call, and
        # leaves the cores to the prefill's copies).
        affinity, torch_threads = os.sched_getaffinity(0), torch.get_num_threads()
        span = os.getenv("FREETOKEN_ERNIE_CPU_CORES", "")
        if cores is not None:  # a lane's pool (`ServedModel.lane_host`): its own CPUs, named by the caller
            cores = set(cores) & affinity
        elif span:
            lo, _, hi = span.partition("-")
            cores = set(range(int(lo), int(hi or lo) + 1)) & affinity
        if cores:
            os.sched_setaffinity(0, cores)
        try:
            self.executor = CpuMoeExecutor(
                cache, top_k=args.num_experts_per_tok, activation="situ", apply_router_weight_on_input=False,
                num_threads=threads, max_tokens=max_rows or max(_CPU_ROWS, _CPU_CHUNK_ROWS), device=device,
                situ_beta=args.situ_beta,
                situ_linear_beta=args.situ_linear_beta, graph_enabled=False,
                layer_formats=[("gguf", dict(types))] * len(rows))
        finally:
            os.sched_setaffinity(0, affinity)
            torch.set_num_threads(torch_threads)
        self.executor._ext.set_spin_wait(False)
        self.executor.spin_wait = False
        self.routes = 0
        self.max_rows = _CPU_ROWS
        self.chunk_rows = _CPU_CHUNK_ROWS

    def submit(self, layer: int, latent: torch.Tensor, weights: torch.Tensor, cpu_ids: torch.Tensor) -> tuple:
        """Hand the pool this layer's CPU routes (``cpu_ids`` ``[T, k]``, -1 = not the pool's) without waiting.

        ``cpu_ids`` is a host tensor: the caller's select has just synchronised the stream (its blocking read of the
        router's ids), so the previous layer's task is done and the pool's id row is free to overwrite."""
        ids = cpu_ids.to(latent.device) if self.executor._kernel_io else cpu_ids
        return self.executor.decode_submit(layer - self.first, latent, weights.float(), ids)

    def sync(self, pending: tuple) -> torch.Tensor:
        """The pool's partial sum ``[T, latent]`` on the card, in the activation dtype (a stream wait, not a host one)."""
        return self.executor.decode_sync(pending)

    def can_publish(self, device: torch.device) -> bool:
        """Whether a captured layer on ``device`` can hand the pool its routes from the card (the executor's publish and
        merge kernels, which read and write its pinned rows through device views made for one card)."""
        ex = self.executor
        return (getattr(ex, "_kflags", None) is not None and not getattr(ex, "_gpu_prequant", False)
                and ex._kflags_d.device == device)

    def publish(self, layer: int, latent: torch.Tensor, weights: torch.Tensor, cpu_ids: torch.Tensor) -> tuple:
        """``submit`` without the host: one kernel writes the latent row, the pool's expert ids (``cpu_ids``, a device
        ``[T, k]`` int32 with -1 for the card's own routes) and the weights into the pinned rows and rings the pool."""
        return self.executor.decode_publish(layer - self.first, latent, cpu_ids, weights)

    def merge(self, pending: tuple, combined: torch.Tensor) -> torch.Tensor:
        """``combined`` plus the pool's partial sum, added by a kernel that waits on the pool's done word."""
        return self.executor.decode_merge(pending, combined)

    def stats(self) -> dict:
        return {"cpu_routes": self.routes}

# FREETOKEN_ERNIE_BANK_PIN=1: the RAM bank's experts are registered with the card (pinned + device-mapped, and
# mlocked so that compaction leaves them where the card maps them), an expert a range. A fill is then three
# non-blocking copies straight out of the bank: no staging memcpy, and the host does not wait. One card, 350 experts:
# 221 ms through the staging pairs (the host's memcpy, 0.63 ms an expert) against 76 ms (25.8 GB/s, 3 ms of host).
# The same bytes land in the same slots. Registering is ~0.85 ms an expert at the load (mlock + register).
_BANK_PIN = os.getenv("FREETOKEN_ERNIE_BANK_PIN", "0") not in ("", "0")
# A registered range never gives its RAM back (the driver maps it again after a madvise, and unregistering does not
# end that: 1.36 GiB released came back within 2 s), so with the pinned bank a reseat cannot release the rows of the
# expert it seats. The experts are immutable, so those rows simply stay: an expert that has rows in RAM leaves a seat
# for free, later. Only a seat given up by an expert that never had rows in RAM (seated at the load) grows the bank,
# by 5.7 MiB; FREETOKEN_ERNIE_PIN_RESEAT_MIB is how much a card's bank may grow that way (0: free swaps only).
_PIN_RESEAT_BYTES = int(float(os.getenv("FREETOKEN_ERNIE_PIN_RESEAT_MIB", "1024") or 0) * 2**20)
# FREETOKEN_ERNIE_PREFETCH=1 (needs the pinned bank): a prefill chunk copies a layer's experts to the card WHILE that
# layer's attention runs. The experts a layer wanted in the pool at the previous chunk are the prediction (93-98 % of
# them are asked for again): when the chunk enters the layer, their copies are queued on a second stream (an event
# keeps them behind the previous layer's kernels, which may still read the slots they take) and the layer's expert
# kernels wait for them; the select then fills only what the prediction missed. The same bytes land in the slots
# before the same kernels read them: the same bits. Not from a thread, and not through staging buffers: a thread's
# memcpys wait for the interpreter's lock (0.28 ms an expert alone, 10 ms beside pure Python), and on the main thread
# the staging memcpy was all of the cost (no gain measured).
_PREFETCH = os.getenv("FREETOKEN_ERNIE_PREFETCH", "0") not in ("", "0")
_PREFETCH_ROWS = int(os.getenv("FREETOKEN_ERNIE_PREFETCH_ROWS", "512") or 512)  # chunks of fewer rows do not prefetch
# FREETOKEN_ERNIE_ROUTE_HISTOGRAM=1: the pools count every route a layer and expert (a routing profile's raw data).
_HISTOGRAM = os.getenv("FREETOKEN_ERNIE_ROUTE_HISTOGRAM", "0") not in ("", "0")

class ExpertSlots:
    """The expert tier: one VRAM pool of slots, shared by every layer, filled from the file on a miss.

    ``rows``/``k``/``types`` override the file (a test with synthetic banks); the default reads the 42 routed layers'
    packed rows as memmap views, so nothing is resident until a route asks for it.
    """

    def __init__(self, index, args: Ernie55Args, capacity: int, device: torch.device, *,
                 first_layer: int = 1, rows=None, k=None, types=None) -> None:
        if capacity < args.num_experts_per_tok * 2:
            raise ValueError(f"{capacity} slots cannot hold a step's routes ({args.num_experts_per_tok} an expert)")
        self.capacity = capacity
        self.device = device
        self.index = index
        if rows is None:
            self.gate_up_type = int(index[f"blk.{first_layer}.ffn_gate_exps.weight"].ggml_type)
            self.down_type = int(index[f"blk.{first_layer}.ffn_down_exps.weight"].ggml_type)
            self.rows = {
                layer: tuple(packed_rows(index[f"blk.{layer}.ffn_{role}_exps.weight"]) for role in ("gate", "up", "down"))
                for layer in range(first_layer, args.num_layers)
            }
            k = (index[f"blk.{first_layer}.ffn_gate_exps.weight"].ne[0],
                 index[f"blk.{first_layer}.ffn_down_exps.weight"].ne[0])
        else:
            self.gate_up_type, self.down_type = types
            self.rows = dict(rows)
        gate = self.rows[min(self.rows)][0]
        down = self.rows[min(self.rows)][2]
        self.experts = int(gate.shape[0])
        self.k_routes = int(args.num_experts_per_tok)
        # one slot past the pool is all zeros: a route the CPU pool computes points the GPU kernels at it, and zero rows
        # are a zero contribution (gate = up = 0 -> SiTU-GLU 0 -> down 0), so the fixed-width kernel stays exact
        self.gate_up = _pool((capacity + 1, 2 * gate.shape[1], gate.shape[2]), self.gate_up_type, k[0], device)
        self.down = _pool((capacity + 1, down.shape[1], down.shape[2]), self.down_type, k[1], device)
        self.gate_up[capacity].zero_()
        self.down[capacity].zero_()
        self.zero_slot = capacity
        self.fixed: dict[tuple[int, int], int] = {}  # the resident tier's seats: never evicted, not in the LRU
        self.trace: list | None = None
        self._uses: dict[tuple[int, int], tuple[float, int]] = {}  # (decayed use count, the tick it was taken at)
        self._tick = 0
        self.host: HostExperts | None = None  # set by the model when the CPU pool computes the decode's misses
        # A miss goes through a pinned staging pair (host memcpy out of the page cache, then a pinned H2D) unless
        # FREETOKEN_EXPERT_STAGE=direct. Measured on the 2,000-token prefill, interleaved: 240 tok/s staged against
        # 96 direct (and 33 on the first, cold-cache run) -- the same bytes moved, so it is a pure transport win.
        # TWO staging pairs, alternated (S3's lever 5): with one pair the H2D had to be synchronous (an in-flight async
        # copy was overwritten by the next miss's host memcpy, which cost a corrupt 8-token gate), so a fill was
        # memcpy + copy end to end. Alternating lets the host memcpy of miss i+1 run while miss i's H2D is in flight, and
        # an event a pair makes that safe: a pair is only reused once its own copy has completed.
        self.stage = os.getenv("FREETOKEN_EXPERT_STAGE", "pinned") != "direct"
        pinnable = self.stage and device.type == "cuda"
        pairs = 2 if os.getenv("FREETOKEN_EXPERT_STAGE_PAIRS", "2") != "1" else 1
        self._stage = [
            (torch.empty((2 * self.gate_up.shape[1] // 2, self.gate_up.shape[2]), dtype=torch.uint8,
                         pin_memory=pinnable),
             torch.empty((self.down.shape[1], self.down.shape[2]), dtype=torch.uint8, pin_memory=pinnable),
             torch.cuda.Event() if device.type == "cuda" else None)
            for _ in range(pairs)
        ]
        self._flip = 0
        # a servable pair of requests shares one pool: the fill and the slot table are guarded so two threads cannot
        # fill and read the same slot at once (the steps themselves still interleave -- the lock is only around the
        # admission, microseconds)
        self._lock = threading.RLock()
        self.slot_of: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.free = list(range(capacity - 1, -1, -1))
        self.dtype_ids = torch.int32
        self.hits = 0
        self.misses = 0
        self.overflows = 0  # calls refused because their experts did not fit the pool at once (the caller splits)
        self.spills = 0  # calls whose excess experts went to the CPU pool instead (_SPILL_ROUTES)
        self.bytes_copied = 0
        self.fill_s = 0.0  # wall time inside _fill: the copy's share of a prefill or a step (S3 lever 6)
        self.histogram: dict[int, torch.Tensor] = {}  # per layer, the routes each expert took (when collected)
        # The slot table as the card reads it: row = the layer, column = the expert, the value its slot or -1 when it
        # is not on the card. A captured layer's router remaps its own ids through it (ernie_rows.route), so the step
        # has no host round trip; the host keeps this mirror in step with `fixed` / `slot_of` and `sync_lut` copies it
        # down when it changed (88 KB).
        self.lut_host = np.full((max(self.rows) + 1, self.experts), -1, dtype=np.int32)
        self.lut: torch.Tensor | None = None
        self._lut_dirty = True
        # the live routing profile (_RESEAT): a decayed route count an expert, kept as count * _gain so that the decay
        # is one multiplication of the gain; None until the resident tier seeds it from the routing profile
        self.score: np.ndarray | None = None
        self._gain = 1.0
        self._mine = sorted(self.rows)  # the layers this pool serves (the resident tier names its card's)
        self.swaps = 0
        self.events: list = []  # FREETOKEN_ERNIE_ROUTE_TRACE
        self.bank_rows = False  # the rows are the anonymous RAM bank's: a promoted expert's pages can be released
        self._swap_stage: tuple | None = None
        self.pinned_bank = False  # _BANK_PIN: the rows are registered with the card, a fill copies straight from them
        self.homeless: set = set()  # with it: the seated experts that have no rows in RAM (leaving a seat grows the bank)
        self.pin_grown = 0  # bytes the bank grew by, for seats those experts gave up
        # _PREFETCH: the experts each layer wanted in the pool at its last chunk, and the copies in flight
        self._wanted: dict[int, list[int]] = {}
        self._begun: tuple | None = None
        self._pre_seen: set | None = None
        self._pre_stream = None
        self.prefetched = 0  # experts copied ahead, and how many of them the chunk then asked for
        self.prefetch_hits = 0
        self.prefetch_s = 0.0  # host seconds queueing the copies ahead

    def rebuild_lut(self) -> None:
        """The slot table from the two maps (after a bulk change; single changes update it in place)."""
        self.lut_host.fill(-1)
        for table in (self.fixed, self.slot_of):
            for (layer, expert), slot in table.items():
                self.lut_host[layer, expert] = slot
        self._lut_dirty = True

    def sync_lut(self) -> torch.Tensor:
        """The device slot table, brought up to date. The tensor is allocated once: captured graphs hold its address."""
        if self.lut is None:
            self.lut = torch.from_numpy(self.lut_host).to(self.device)
            self._lut_dirty = False
        elif self._lut_dirty:
            self.lut.copy_(torch.from_numpy(self.lut_host))
            self._lut_dirty = False
        return self.lut

    # ---- the tier's contract: the same one ggml_moe.FixedBank answers
    def select(self, layer: int, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(the gate_up pool, the down pool, ids remapped to slots)``; misses are filled here, synchronously.

        **One** device->host round trip a layer: the router's ids are copied once and the unique set and the LUT gather
        both read that copy (it used to be two). Measured, and worth keeping honest: the saving is in the noise -- the
        select phase of the pair's captured half stayed at 27.8 ms against 27.4 with two round trips -- because what
        that phase costs is the **fills** (~2-3 misses a layer at 1,500 slots), not the copy. The change is exact and
        one sync fewer; the lever it was meant to be is not there.
        """
        if _STUB_SELECT:
            # a MEASUREMENT switch (FREETOKEN_ERNIE_STUB_SELECT=1): the tier's cost without its device->host round trip
            # and without its fills. The experts are then wrong -- the step's *time* is the number, never an answer.
            return self.gate_up, self.down, (ids.to(self.dtype_ids) % self.capacity).to(self.device)
        self._join()
        ids_host = ids.detach().to("cpu", torch.int32)
        wanted = torch.unique(ids_host)
        # Every expert of this call must be in the pool at once (its kernels read them all), and the seats are never
        # evicted: with more non-seated experts than the pool has other slots, the fills below would evict -- and
        # overwrite -- experts this same call was just handed. A 4,096-row chunk reaches that (it routes a layer to
        # nearly all 512 experts); two fresh prefills of the same tokens then differed from the first routed layer on.
        room = self.capacity - len(self.fixed)
        need = sum(1 for expert in wanted.tolist() if (layer, expert) not in self.fixed)
        if need > room:
            self.overflows += 1
            raise PoolOverflow(f"layer {layer}: {need} experts beside the seats for {room} slots")
        if _HISTOGRAM:  # after the refusal: a refused call comes back as two halves, which are counted then
            self._count_routes(layer, ids_host)
        if _ROUTE_TRACE:
            self._trace_routes(layer, ids_host)
        with self._lock:  # one admission at a time: a fill must not race another thread's read of the same slot
            lut = torch.full((int(wanted.max()) + 1,), -1, dtype=torch.int32)
            lut[wanted] = torch.tensor(self._slots_of(layer, wanted.tolist(), ids.shape[0]), dtype=torch.int32)
        return self.gate_up, self.down, lut[ids_host].to(self.device, non_blocking=True)

    def _count_routes(self, layer: int, ids_host: torch.Tensor) -> None:
        counts = self.histogram.get(layer)
        if counts is None:
            counts = self.histogram[layer] = torch.zeros(self.experts, dtype=torch.int64)
        counts += torch.bincount(ids_host.reshape(-1).to(torch.int64), minlength=self.experts)

    def select_hybrid(self, layer: int, ids: torch.Tensor):
        """``select`` for a decode step with the CPU pool: ``(gate_up, down, slots, cpu_ids or None)``.

        A resident route keeps its slot. A missing one goes to the CPU pool: its slot is the zero slot and its expert id
        is in ``cpu_ids`` (a host ``[T, k]`` int32, -1 elsewhere). Prefill chunks (more rows than the pool takes) use
        ``select``, which is what fills and evicts the slots.
        """
        host = self.host
        if (host is not None and not _STUB_SELECT and _PREFILL_CPU_ROWS > 0
                and host.max_rows < ids.shape[0] <= getattr(host, "chunk_rows", 0)):
            return self.select_split(layer, ids)
        if host is None or _STUB_SELECT or ids.shape[0] > host.max_rows:
            return (*self.select(layer, ids), None)
        self._join()
        slots, cpu_ids = self.select_host(layer, ids.detach().to("cpu", torch.int32))
        return self.gate_up, self.down, slots.to(self.device, non_blocking=True), cpu_ids

    def select_split(self, layer: int, ids: torch.Tensor):
        """``select`` for a small prefill chunk: the experts that are not on the card and serve at most
        ``_PREFILL_CPU_ROWS`` of its rows go to the CPU pool (the zero slot here, their id in ``cpu_ids``), the others
        are filled as ``select`` fills them. The split follows the chunk's routing and what the card holds."""
        self._join()
        ids_host = ids.detach().to("cpu", torch.int64)
        counts = torch.bincount(ids_host.reshape(-1), minlength=self.experts)
        rare, keep = [], []
        for expert in torch.nonzero(counts).reshape(-1).tolist():
            key = (layer, expert)
            on_card = key in self.fixed or key in self.slot_of
            (rare if not on_card and int(counts[expert]) <= _PREFILL_CPU_ROWS else keep).append(expert)
        room = self.capacity - len(self.fixed)
        need = sum(1 for expert in keep if (layer, expert) not in self.fixed)
        if need > room:
            # more experts than slots: the ones the pool happens to hold (an earlier chunk's, or copied ahead) and that
            # serve as few rows as a rare one go to the CPU pool too, before the chunk is refused and cut in two
            few = {expert for expert in keep
                   if (layer, expert) not in self.fixed and int(counts[expert]) <= _PREFILL_CPU_ROWS}
            if few:
                keep = [expert for expert in keep if expert not in few]
                rare.extend(sorted(few))
                need -= len(few)
        if need > room and _SPILL_ROUTES > 0:
            away = sorted((expert for expert in keep
                           if (layer, expert) not in self.fixed and (layer, expert) not in self.slot_of),
                          key=lambda expert: int(counts[expert]))[: need - room]
            if len(away) == need - room and sum(int(counts[expert]) for expert in away) <= _SPILL_ROUTES:
                gone = set(away)
                keep = [expert for expert in keep if expert not in gone]
                rare.extend(away)
                need = room
                self.spills += 1
        if need > room:
            self.overflows += 1
            raise PoolOverflow(f"layer {layer}: {need} experts beside the seats for {room} slots")
        if _HISTOGRAM:
            self._count_routes(layer, ids_host)
        if _ROUTE_TRACE:
            self._trace_routes(layer, ids_host)
        lut = torch.full((self.experts,), self.zero_slot, dtype=torch.int32)
        with self._lock:
            if keep:
                lut[keep] = torch.tensor(self._slots_of(layer, keep, ids.shape[0]), dtype=torch.int32)
        slots = lut[ids_host].to(self.device, non_blocking=True)
        if not rare:
            return self.gate_up, self.down, slots, None
        to_pool = torch.zeros(self.experts, dtype=torch.bool)
        to_pool[rare] = True
        mine = to_pool[ids_host]
        self.host.routes += int(mine.sum())
        cpu_ids = torch.where(mine, ids_host, torch.full_like(ids_host, -1)).to(torch.int32)
        return self.gate_up, self.down, slots, cpu_ids

    def select_host(self, layer: int, ids_host: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``select_hybrid`` on host ids, answering host tensors: ``(slots int32 [T, k], cpu_ids or None)``."""
        slots, cpu, any_cpu = self._select_flat(layer, ids_host.reshape(-1).tolist())
        remapped = torch.tensor(slots, dtype=torch.int32).view_as(ids_host)
        cpu_ids = torch.tensor(cpu, dtype=torch.int32).view_as(ids_host) if any_cpu else None
        return remapped, cpu_ids

    def account(self, layer: int, flat: list) -> None:
        """A step's routes of ``layer`` **after** it ran on the card's own slot table: the same counters and the same
        admissions as ``select_host``, whose effect is then the next step's (the table is copied down by ``sync_lut``)."""
        self._select_flat(layer, flat)

    def _select_flat(self, layer: int, flat: list) -> tuple[list, list, bool]:
        host = self.host
        if self.trace is not None:  # a routing census (a probe sets it): the decode's raw routes, layer by layer
            self.trace.append((layer, flat))
        slots, cpu = [0] * len(flat), [-1] * len(flat)
        any_cpu = False
        if _ROUTE_TRACE:
            self._trace_routes(layer, flat)
        if self.score is not None:
            self.note(layer, flat)
        with self._lock:
            self._tick += 1
            tick = self._tick
            if tick % 8192 == 0:  # forget what has decayed away
                self._uses = {k: v for k, v in self._uses.items() if self._count(k, tick) >= 0.05}
            for i, expert in enumerate(flat):
                key = (layer, expert)
                slot = self.fixed.get(key)
                if slot is not None:
                    self.hits += 1
                    slots[i] = slot
                    continue
                count = self._count(key, tick) + 1.0
                self._uses[key] = (count, tick)
                slot = self.slot_of.get(key)
                if slot is not None:
                    self.slot_of.move_to_end(key)
                    self.hits += 1
                    slots[i] = slot
                    continue
                # promote on frequency, not on recency: the expert takes a slot only when its decayed use count
                # beats the least used of the pool's oldest entries by `_ADMIT_MARGIN`, so a one-off route never costs
                # a copy and the pool converges on what the decode keeps asking for
                if count >= _ADMIT_MARGIN and (self.free or len(self.slot_of) > 0):
                    victim = None
                    if not self.free:
                        lowest = count - _ADMIT_MARGIN
                        for seen, old in enumerate(self.slot_of):
                            if seen >= _ADMIT_SCAN:
                                break
                            used = self._count(old, tick)
                            if used <= lowest:
                                victim, lowest = old, used
                    if self.free or victim is not None:
                        if self.free:
                            slot = self.free.pop()
                        else:
                            slot = self.slot_of.pop(victim)
                            self.lut_host[victim] = -1
                        self._fill(layer, expert, slot)
                        self.slot_of[key] = slot
                        self.lut_host[key] = slot
                        self._lut_dirty = True
                        self.misses += 1
                        slots[i] = slot
                        continue
                host.routes += 1
                slots[i], cpu[i], any_cpu = self.zero_slot, expert, True
        return slots, cpu, any_cpu

    def _count(self, key: tuple[int, int], tick: int) -> float:
        """The expert's decayed use count at ``tick`` (one tick a select; the decay is `_ADMIT_DECAY` a tick)."""
        entry = self._uses.get(key)
        return 0.0 if entry is None else entry[0] * _ADMIT_DECAY ** (tick - entry[1])

    # ---- the seats follow the traffic (_RESEAT)
    def seed_score(self, counts: dict, layers) -> None:
        """Start the live profile from the routing profile's counts (a layer's row scaled to _RESEAT_PRIOR tokens)."""
        self.score = np.zeros(self.lut_host.shape, dtype=np.float64)
        self._gain = 1.0
        self._mine = sorted(layers)
        for layer in layers:
            row = counts.get(str(layer))
            if row:
                row = np.asarray(row, dtype=np.float64)
                tokens = row.sum() / max(1, self.k_routes)
                if tokens > 0:
                    self.score[layer] = row * (_RESEAT_PRIOR / tokens)

    def _trace_routes(self, layer: int, ids) -> None:
        """FREETOKEN_ERNIE_ROUTE_TRACE: a call's routes, in order (a prefill chunk as its counts an expert)."""
        flat = np.asarray(ids, dtype=np.int64).reshape(-1)
        self.events.append((layer, flat.astype(np.int16) if len(flat) <= 64 else
                            -1 - np.bincount(flat, minlength=self.experts).astype(np.int32)))

    def note(self, layer: int, flat: list) -> None:
        """Count a decode step's routes of ``layer`` in the live profile; the card's first routed layer also ages it."""
        if layer == self._mine[0]:
            self._gain *= 2.0 ** (len(flat) / self.k_routes / _RESEAT_HALF)
            if self._gain > 1e12:
                self.score /= self._gain
                self._gain = 1.0
        np.add.at(self.score[layer], flat, self._gain)

    def dump_trace(self, mark: str = "") -> None:
        """Write the routes seen so far (FREETOKEN_ERNIE_ROUTE_TRACE), after a marker event (``mark``: a prompt's end)."""
        if not _ROUTE_TRACE:
            return
        import pickle

        if mark:
            self.events.append((-1, mark))
        with open(f"{_ROUTE_TRACE}-{self.device.index}.pkl", "wb") as handle:
            pickle.dump({"fixed": sorted(self.fixed), "mine": self._mine, "capacity": self.capacity,
                         "events": self.events}, handle)

    def reseat(self, budget: int = 256, seconds: float = 0.25) -> int:
        """Swap the least-counted seated experts with the most-counted ones that are not seated, while the newcomer's
        count beats the seat's by _RESEAT_MARGIN; at most ``budget`` swaps and ``seconds``. Returns the swaps made.

        Called between the card's commands (nothing reads the pool meanwhile); the slot table goes down to the card
        at the next step's ``sync_lut``."""
        if self.score is None or not self.fixed:
            return 0
        started = time.perf_counter()
        seated = np.zeros(self.score.shape, dtype=bool)
        keys = np.asarray(list(self.fixed), dtype=np.int64)
        seated[keys[:, 0], keys[:, 1]] = True
        mine = np.zeros(self.score.shape, dtype=bool)
        mine[self._mine] = True
        budget = min(budget, len(self.fixed))
        outs = np.where(seated, self.score, np.inf).reshape(-1)
        ins = np.where(mine & ~seated, self.score, -np.inf).reshape(-1)
        budget = min(budget, int((mine & ~seated).sum()))
        if budget <= 0:
            return 0
        out_order = np.argpartition(outs, budget - 1)[:budget]
        out_order = out_order[np.argsort(outs[out_order])]
        in_order = np.argpartition(-ins, budget - 1)[:budget]
        in_order = in_order[np.argsort(-ins[in_order])]
        done = 0
        floor = _RESEAT_FLOOR * self._gain  # a swap is a 2.6 ms copy: it must be worth that many routes
        with self._lock, torch.no_grad():
            leaving = out_order.tolist()
            cost = sum(int(t[0].nbytes) for t in self.rows[self._mine[0]])  # an expert's bytes in RAM
            at = 0
            for i in in_order.tolist():
                # the pinned bank: a seat is given up by an expert whose rows are in RAM, or within the allowance
                while (self.pinned_bank and at < len(leaving) and divmod(leaving[at], self.experts) in self.homeless
                       and self.pin_grown + cost > _PIN_RESEAT_BYTES):
                    at += 1
                if at >= len(leaving):
                    break
                o = leaving[at]
                if ins[i] - outs[o] < floor or ins[i] <= outs[o] * _RESEAT_MARGIN:
                    break
                self._swap(divmod(i, self.experts), divmod(o, self.experts))
                at += 1
                done += 1
                if time.perf_counter() - started > seconds:
                    break
        if done and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.swaps += done
        return done

    def _swap(self, key_in: tuple[int, int], key_out: tuple[int, int]) -> None:
        """``key_out`` leaves its seat for its own rows of the RAM bank; ``key_in`` takes a seat and leaves RAM -- or,
        with the pinned bank, keeps its rows there (see ``_PIN_RESEAT_BYTES``), and ``key_out`` is written back only
        if it never had rows in RAM."""
        slot = self.fixed.pop(key_out)
        if not self.pinned_bank or key_out in self.homeless:
            if self._swap_stage is None:
                pinned = self.device.type == "cuda"
                self._swap_stage = (torch.empty(self.gate_up.shape[1:], dtype=torch.uint8, pin_memory=pinned),
                                    torch.empty(self.down.shape[1:], dtype=torch.uint8, pin_memory=pinned))
            stage, stage_down = self._swap_stage
            gate, up, down = self.rows[key_out[0]]
            half = self.gate_up.shape[1] // 2
            stage.copy_(self.gate_up[slot])  # card -> pinned (waits for the slot's last write), then into the bank
            gate[key_out[1]].copy_(stage[:half])
            up[key_out[1]].copy_(stage[half:])
            stage_down.copy_(self.down[slot])
            down[key_out[1]].copy_(stage_down)
            if self.pinned_bank:  # its rows are in the bank for good: the card may read them from there
                for tensor in self.rows[key_out[0]]:
                    _pin_rows(tensor[key_out[1]])
                    self.pin_grown += int(tensor[key_out[1]].nbytes)
                self.homeless.discard(key_out)
        self.lut_host[key_out] = -1
        held = self.slot_of.pop(key_in, None)
        if held is not None:  # already on the card as a streamed expert: its slot becomes its seat
            self.free.append(slot)
            slot = held
        else:
            self._fill(key_in[0], key_in[1], slot)  # the bank's rows are free after it (unless they are pinned)
        self.fixed[key_in] = slot
        self.lut_host[key_in] = slot
        self._lut_dirty = True
        if self.bank_rows and not self.pinned_bank:
            for tensor in self.rows[key_in[0]]:
                _release_rows(tensor[key_in[1]])

    # ---- a prefill chunk's experts copied while the layer's attention runs (_PREFETCH)
    def _slots_of(self, layer: int, experts: list, rows: int) -> list:
        """The slot of each of a chunk's experts, the missing ones filled. The ones already in the pool are marked
        used FIRST: a fill evicts the least recently used entry, which must not be an expert of this same call that
        a prefetch brought in and the loop has not reached yet."""
        if self._pre_seen:  # the copies made ahead that this call asks for: misses that were paid early, not hits
            used = [expert for expert in experts if expert in self._pre_seen and (layer, expert) in self.slot_of]
            self._pre_seen.difference_update(used)
            self.prefetch_hits += len(used)
            self.hits -= len(used)
            self.misses += len(used)
        for expert in experts:
            if (layer, expert) in self.slot_of:
                self.slot_of.move_to_end((layer, expert))
        if _PREFETCH and rows >= _PREFETCH_ROWS:
            # a chunk the pool refused comes back in pieces: the layer's list is the union of them, in their order
            wanted = self._wanted.setdefault(layer, [])
            known = set(wanted)
            wanted.extend(expert for expert in experts if expert not in known and (layer, expert) not in self.fixed)
        return [self._slot(layer, int(expert)) for expert in experts]

    def begin(self, layer: int, rows: int, overlap: bool = True) -> None:
        """A prefill chunk enters ``layer`` (see ``_PREFETCH``): queue the copies of the experts the layer wanted at
        its last chunk, on a second stream, behind an event of the calling stream -- the slots they take may still be
        read by the previous layer's kernels, which are queued before that event. The layer's attention and router
        run beside the copies; ``_join`` makes the expert kernels wait for them."""
        if not _PREFETCH or rows < _PREFETCH_ROWS or self.device.type != "cuda" or not self.pinned_bank:
            return
        wanted = self._wanted.pop(layer, None)  # this chunk writes the layer's next list (see _slots_of)
        self._pre_seen = None
        if not wanted:
            return
        started = time.perf_counter()
        self._join()
        jobs = []
        with self._lock:
            room = self.capacity - len(self.fixed)
            for expert in wanted[:room]:
                key = (layer, expert)
                if key in self.fixed or key in self.slot_of:
                    continue
                if self.free:
                    slot = self.free.pop()
                else:
                    old = next(iter(self.slot_of))
                    if old[0] == layer:  # only this layer's own experts are left: nothing to make room with
                        break
                    slot = self.slot_of.pop(old)
                    self.lut_host[old] = -1
                self.slot_of[key] = slot
                self.lut_host[key] = slot
                jobs.append((expert, slot))
            if not jobs:
                return
            self._lut_dirty = True
            self.prefetched += len(jobs)
            if self._pre_stream is None:
                self._pre_stream = torch.cuda.Stream(device=self.device)
            before = torch.cuda.Event()
            before.record(torch.cuda.current_stream(self.device))
            gate, up, down = self.rows[layer]
            half = self.gate_up.shape[1] // 2
            stream = self._pre_stream
            stream.wait_event(before)
            with torch.cuda.stream(stream):
                for expert, slot in jobs:
                    self.gate_up[slot, :half].copy_(gate[expert], non_blocking=True)
                    self.gate_up[slot, half:].copy_(up[expert], non_blocking=True)
                    self.down[slot].copy_(down[expert], non_blocking=True)
                done = torch.cuda.Event()
                done.record(stream)
            self._begun = (layer, done)
            self.bytes_copied += len(jobs) * (2 * gate[0].nbytes + down[0].nbytes)
            self._pre_seen = {expert for expert, _ in jobs}
        self.prefetch_s += time.perf_counter() - started

    def _join(self) -> None:
        """The calling stream waits for the copies ``begin`` queued: whatever it queues next (a fill into a slot they
        write, the expert kernels that read them) comes after them on the card. No host wait."""
        begun, self._begun = self._begun, None
        if begun is not None:
            torch.cuda.current_stream(self.device).wait_event(begun[1])

    def load_fixed(self, layer: int, experts, rows) -> None:
        """Seat ``experts`` of ``layer`` for good, reading their rows from ``rows`` (the file's: they are not in RAM)."""
        for expert in experts:
            slot = self.free.pop()
            self._fill(layer, int(expert), slot, rows)
            self.fixed[(layer, int(expert))] = slot
            self.lut_host[layer, int(expert)] = slot
            self._lut_dirty = True
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.bytes_copied, self.fill_s = 0, 0.0

    def _slot(self, layer: int, expert: int) -> int:
        key = (layer, expert)
        slot = self.fixed.get(key)
        if slot is not None:
            self.hits += 1
            return slot
        slot = self.slot_of.get(key)
        if slot is not None:
            self.slot_of.move_to_end(key)
            self.hits += 1
            return slot
        if self.free:
            slot = self.free.pop()
        else:
            old, slot = self.slot_of.popitem(last=False)  # evict the least recently used
            self.lut_host[old] = -1
        self._fill(layer, expert, slot)
        self.slot_of[key] = slot
        self.lut_host[key] = slot
        self._lut_dirty = True
        self.misses += 1
        return slot

    def _fill(self, layer: int, expert: int, slot: int, rows=None) -> None:
        started = time.perf_counter()
        gate, up, down = self.rows[layer] if rows is None else rows
        half = self.gate_up.shape[1] // 2
        if self._begun is not None:  # a slot the queued copies write must not be filled before them
            self._join()
        if self.pinned_bank and rows is None:  # the bank is registered: the card reads the rows where they are
            self.gate_up[slot, :half].copy_(gate[expert], non_blocking=True)
            self.gate_up[slot, half:].copy_(up[expert], non_blocking=True)
            self.down[slot].copy_(down[expert], non_blocking=True)
        elif self.stage:
            stage, stage_down, event = self._stage[self._flip]
            self._flip = (self._flip + 1) % len(self._stage)
            if event is not None:
                event.synchronize()  # this pair's own previous H2D, not the newest one: usually already done
            stage[:half].copy_(gate[expert])    # pageable -> pinned (a memcpy out of the page cache)
            stage[half:].copy_(up[expert])
            self.gate_up[slot].copy_(stage, non_blocking=event is not None)
            stage_down.copy_(down[expert])
            self.down[slot].copy_(stage_down, non_blocking=event is not None)
            if event is not None:
                event.record()
        else:
            self.gate_up[slot, :half].copy_(gate[expert], non_blocking=True)
            self.gate_up[slot, half:].copy_(up[expert], non_blocking=True)
            self.down[slot].copy_(down[expert], non_blocking=True)
        self.bytes_copied += gate[expert].nbytes + up[expert].nbytes + down[expert].nbytes
        self.fill_s += time.perf_counter() - started

    def stats(self) -> dict:
        """The counters since the last reset: routes served, misses filled, bytes moved, slots in use."""
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hits / max(self.hits + self.misses, 1),
            "bytes": self.bytes_copied,
            "fill_ms": round(self.fill_s * 1e3, 1),
            "slots_used": len(self.slot_of) + len(self.fixed),
            "fixed": len(self.fixed),
            "overflows": self.overflows,
            "spills": self.spills,
            "swaps": self.swaps,
            **({"bank_grown_mib": round(self.pin_grown / 2**20)} if self.pinned_bank else {}),
            **({"prefetched": self.prefetched, "prefetch_hits": self.prefetch_hits,
                "prefetch_ms": round(self.prefetch_s * 1e3, 1)} if _PREFETCH else {}),
            **({} if self.host is None else self.host.stats()),
        }

    def reset_stats(self) -> None:
        self.hits = self.misses = self.bytes_copied = self.overflows = self.spills = 0
        self.prefetched = self.prefetch_hits = 0
        self.fill_s = self.prefetch_s = 0.0
        self.histogram.clear()
        if self.host is not None:
            self.host.routes = 0


class LayerSlots:
    """``ExpertSlots`` bound to one layer, the object a layer's ``GgmlLatentMoE`` holds as its banks."""

    def __init__(self, slots: ExpertSlots, layer: int) -> None:
        self.slots = slots
        self.layer = layer

    @property
    def gate_up_type(self) -> int:
        return self.slots.gate_up_type

    @property
    def down_type(self) -> int:
        return self.slots.down_type

    @property
    def gate_up(self) -> torch.Tensor:
        """The pool's fused gate|up bank (``select`` returns the same tensor)."""
        return self.slots.gate_up

    @property
    def down(self) -> torch.Tensor:
        """The pool's down bank."""
        return self.slots.down

    def select(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.slots.select(self.layer, ids)

    def begin(self, rows: int, overlap: bool = True) -> None:
        self.slots.begin(self.layer, rows, overlap)

    def select_hybrid(self, ids: torch.Tensor):
        """``(gate_up, down, slots, (host, layer, cpu_ids) or None)``: the decode's select with the CPU pool."""
        gate_up, down, slots, cpu_ids = self.slots.select_hybrid(self.layer, ids)
        return gate_up, down, slots, (None if cpu_ids is None else (self.slots.host, self.layer, cpu_ids))


def walk_tensors(obj, path: str = "model", seen=None) -> list[tuple[str, torch.Tensor]]:
    """Every tensor ``obj`` holds, with the attribute path that names it (dicts, lists and objects included).

    The served model is a tree of plain objects, so this is how the device audit and the footprint census see it
    without each of them re-implementing the walk.
    """
    seen = set() if seen is None else seen
    out: list[tuple[str, torch.Tensor]] = []
    if id(obj) in seen:
        return out
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        return [(path, obj)]
    if isinstance(obj, HostExperts):  # the CPU pool: host banks and its own IO rows, not a layer's device tensors
        return out
    if isinstance(obj, dict):
        for key, value in obj.items():
            out += walk_tensors(value, f"{path}.{key}", seen)
        return out
    if isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            out += walk_tensors(value, f"{path}[{i}]", seen)
        return out
    if hasattr(obj, "__dict__"):
        for key, value in vars(obj).items():
            out += walk_tensors(value, f"{path}.{key}", seen)
    return out


def layer_ranges(layers: int, devices: int) -> list[tuple[int, int]]:
    """The contiguous ``[start, stop)`` ranges ``layers`` splits into over ``devices`` cards, an equal count each.

    The stream crosses a card boundary once per range (32 KB a step), so contiguous ranges are what a single request
    wants; a range can be empty when there are more cards than layers.
    """
    bounds = [round(i * layers / devices) for i in range(devices + 1)]
    return [(bounds[i], bounds[i + 1]) for i in range(devices)]


class ServedModel:
    """The 43 layers on the card(s): the embedding, ``ServedLayer`` in order, the slot tiers, and W4's head.

    ``devices`` is one card or several: the layers are split into contiguous ranges (an equal layer count each, the
    stream crossing PCIe once per range -- 32 KB a step, so nothing), and **each card owns its own slot pool**, because
    a pool must live where its MoE runs and because a card only sees its own layers' working set. ``slots`` is the
    pool size, one entry a card.

    ``forward`` takes a token id sequence and returns the final four streams; ``logits`` applies the head (with
    MultiMax) through ``sampling.sampler_input``, which is the only source of logits a sampler may read (W4).
    """

    def __init__(self, args: Ernie55Args, index, declared, devices, *, slots=1600, layers=None,
                 head: bool = True, defer_resident: bool = False) -> None:
        self.args = args
        self.index = index
        self.devices = list(devices) if isinstance(devices, (list, tuple)) else [devices]
        self.device = self.devices[0]
        sizes = list(slots) if isinstance(slots, (list, tuple)) else [slots] * len(self.devices)
        if len(sizes) != len(self.devices):
            raise ValueError(f"{len(sizes)} pool sizes for {len(self.devices)} devices")
        n = args.num_layers
        self.ranges = layer_ranges(n, len(self.devices))
        wanted = list(range(n)) if layers is None else list(layers)
        self.bank = None
        self.pools = {device: ExpertSlots(index, args, size, device) for device, size in zip(self.devices, sizes)}
        self.host = None
        self.layers = {}
        for layer in wanted:
            device = self._owner(layer)
            banks = None if layer < args.first_k_dense_replace else LayerSlots(self.pools[device], layer)
            self.layers[layer] = ServedLayer(args, index, layer, device, declared=declared, banks=banks)
        self.head = self._head(self.devices[-1]) if head else None
        self._embedding = None
        # after the layers and the head: their load dequantizes on the host (a ~13 GiB transient), which must not sit
        # on top of the resident tier's RAM
        self._resident = (wanted, sizes) if _RESIDENT else None
        if _RESIDENT:  # address space only: the CPU pool is built on the mappings, the RAM is taken by load_resident
            self.bank = RamBank(index)
            for layer in wanted:
                if layer >= args.first_k_dense_replace:
                    self.bank.reserve(layer)
        self.host = HostExperts(index, args, self.devices[0], bank=self.bank.rows if self.bank else None) \
            if _CPU_EXPERTS else None
        for pool in self.pools.values():
            pool.host = self.host
        self.audit_devices()
        if not defer_resident:
            self.load_resident()

    def lane_host(self, cores=None) -> "HostExperts":
        """Another CPU pool over the same expert rows, with its own flag words and IO rows (decode rows only): the
        routes of a second request's step can be computed while the first one's are (the pair's lanes). ``cores``:
        the CPUs its workers are pinned to."""
        return HostExperts(self.index, self.args, self.devices[0], bank=self.bank.rows if self.bank else None,
                           max_rows=_CPU_ROWS, cores=cores)

    def load_resident(self) -> None:
        """Take the resident tier's RAM (a no-op without it, or the second time). A caller that still has kernels to
        compile -- the captures of a fresh image -- defers this until they are done: a compile is gigabytes of host
        memory, and it must not sit on top of ~100 GiB of experts."""
        if self._resident is not None:
            wanted, sizes = self._resident
            self._resident = None
            self._load_resident(wanted, sizes)

    def _load_resident(self, wanted, sizes) -> None:
        """Seat each card's most-routed experts in VRAM and copy the others into RAM, then release the file's pages."""
        import gc

        import ctypes

        args, index = self.args, self.index
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)  # the load's freed host buffers back to the system before the bank takes RAM
        first = args.first_k_dense_replace
        for device, size in zip(self.devices, sizes):
            mine = [layer for layer in wanted if layer >= first and self._owner(layer) == device]
            if not mine:
                continue
            keys = resident_keys(args.num_experts, mine, size - scratch_of(device))
            skip = set(keys)
            started = time.perf_counter()
            pinned = 0
            pool = self.pools[device]
            with pool._lock:  # whatever a warmup left in the pool goes back: the seats come first
                pool.free.extend(pool.slot_of.values())
                pool.slot_of.clear()
                pool.rebuild_lut()
            with torch.cuda.device(device):
                for layer in mine:
                    file_rows = pool.rows[layer]
                    pool.load_fixed(layer, [e for (l, e) in keys if l == layer], file_rows)
                    pool.rows[layer] = self.bank.load(layer, skip)
                    self.bank.drop_file(layer)
                    if _BANK_PIN:
                        pinned += self.bank.pin(layer, skip)
            pool.pinned_bank = _BANK_PIN
            if _BANK_PIN:
                pool.homeless = set(keys)
            if _RESEAT:
                pool.bank_rows = True
                pool.seed_score(profile_counts(), mine)
            print(f"resident tier on {device}: {len(keys)} experts seated in VRAM, {len(mine)} layers' other experts in "
                  f"RAM ({self.bank.bytes / 2**30:.1f} GiB so far"
                  + (f", {pinned} ranges registered with the card" if _BANK_PIN else "")
                  + f"), {time.perf_counter() - started:.0f} s", flush=True)
        self.bank.drop_dense()

    def audit_devices(self) -> None:
        """Refuse a build where a layer holds a tensor on **another card**: that is an illegal access at the first
        kernel, not an error torch raises. Host tensors are allowed -- the tier's memmap rows live there by design.

        Worth a walk (a few thousand tensors, microseconds) because the failure it prevents is a GPU fault whose
        stack trace names whichever op happened to be in flight.
        """
        for layer, block in self.layers.items():
            wrong = {}
            for path, tensor in walk_tensors(block):
                if tensor.device.type == "cuda" and tensor.device != block.device:
                    wrong[path] = str(tensor.device)
            if wrong:
                sample = ", ".join(f"{path} on {device}" for path, device in list(wrong.items())[:3])
                raise ValueError(
                    f"layer {layer} runs on {block.device} but holds {len(wrong)} tensor(s) elsewhere "
                    f"({sample}); a kernel would fault on the first read")

    def _owner(self, layer: int):
        """The card a layer runs on (the last range absorbs any layer a caller adds beyond the split)."""
        for device, (start, stop) in zip(self.devices, self.ranges):
            if start <= layer < stop:
                return device
        return self.devices[-1]

    @property
    def slots(self) -> ExpertSlots:
        """The first card's pool: a caller reading ``stats()`` after a one-card build gets that card's counters."""
        return self.pools[self.devices[0]]

    def slot_stats(self) -> dict:
        """The tier's counters summed over the cards (a hit rate is per route, so summing is right)."""
        rows = [pool.stats() for pool in self.pools.values()]
        hits = sum(r["hits"] for r in rows)
        misses = sum(r["misses"] for r in rows)
        return {
            "hits": hits,
            "misses": misses,
            "hit_rate": hits / max(hits + misses, 1),
            "bytes": sum(r["bytes"] for r in rows),
            "slots_used": sum(r["slots_used"] for r in rows),
        }

    def reset_stats(self) -> None:
        for pool in self.pools.values():
            pool.reset_stats()

    # ---- the pieces around the layers
    def _head(self, device: torch.device) -> Ernie55Head:
        """W4's head with the file's fp32 tensors: the exact one (the packed Q8_0 head is a bench-gated lever)."""
        from .q8 import Q8_SPLIT, Q8Linear

        vocab = int(self.index["token_embd.weight"].ne[1])
        cpu = torch.device("cpu")
        state = {
            "hc_head_fn.weight": dense_tensor(self.index["output_hc_fn.weight"], cpu, torch.float32),
            "hc_head_base.weight": dense_tensor(self.index["output_hc_base.weight"], cpu, torch.float32),
            "hc_head_scale.weight": dense_tensor(self.index["output_hc_scale.weight"], cpu, torch.float32),
            "norm.weight": dense_tensor(self.index["output_norm.weight"], cpu, torch.float32),
        }
        if Q8_SPLIT and int(self.index["output.weight"].ggml_type) == 8:
            # the head at the file's size (0.8 GiB against 3.1 in fp32): every row through the fp32-accumulating
            # GEMV, the logits fp32 -- and no 3 GiB dequantize on the host at load
            head = Ernie55Head(self.args, 1)
            head.load_state_dict(state, strict=False)
            del head.lm_head
            head = head.to(device).eval()
            head.lm_head = Q8Linear(self.index["output.weight"], device, torch.float32, gemv_rows=None)
            return head
        head = Ernie55Head(self.args, vocab)
        state["lm_head.weight"] = dense_tensor(self.index["output.weight"], cpu, torch.float32)
        head.load_state_dict(state, strict=True)
        return head.to(device).eval()

    def embed(self, ids) -> torch.Tensor:
        """The embedding rows of ``ids``, dequantized from the file (only those rows: the table is 3.3 GiB in fp32)."""
        if self._embedding is None:
            info = self.index["token_embd.weight"]
            rows = info.nbytes // info.ne[1]
            raw = np.asarray(info.data()).view(np.uint8).reshape(info.ne[1], rows)
            self._embedding = (raw, int(info.ggml_type))
        raw, qtype = self._embedding
        wanted = np.asarray([int(i) for i in ids])
        flat = quants.dequantize(raw[wanted], GGMLQuantizationType(qtype))
        return torch.from_numpy(flat).view(len(wanted), -1).to(self.device, non_blocking=True)

    def forward(self, ids) -> torch.Tensor:
        """The four streams out of the last layer for the whole prefix (no KV cache: W7b).

        Every step runs under the device of the layer it is about to touch: a layer's kernels are handed that layer's
        tensors, but a kernel that asks the runtime for the *current* device would otherwise see whatever the last
        allocation left there -- on the pair, the second card, while layer 0's tensors sit on the first.
        """
        with torch.cuda.device(self.devices[0]):
            hidden = self.embed(ids)
        tokens = hidden.shape[0]
        streams = self._streams(hidden)
        positions = {device: torch.arange(tokens, dtype=torch.int64, device=device) for device in self.devices}
        for layer in sorted(self.layers):
            block = self.layers[layer]
            if streams.device != block.device:  # a card boundary: 32 KB a step over PCIe
                streams = streams.to(block.device)
            with torch.cuda.device(block.device):
                streams = block(streams, positions[block.device])
        return streams

    # ---- the KV path (W7b): a cache a layer, a chunked prefill, and a decode step that reads the prefix
    def _streams(self, hidden: torch.Tensor) -> torch.Tensor:
        """The embedding rows broadcast into the ``hc_mult`` streams, bf16 (the model's four streams)."""
        tokens = hidden.shape[0]
        return hidden.to(torch.bfloat16).unsqueeze(1).expand(
            tokens, self.args.hc_mult, self.args.hidden_size).contiguous()

    def allocate_caches(self, tokens: int, *, device: torch.device | None = None) -> dict:
        """One KV cache a layer for ``tokens`` positions: an HCA ring + compressed tier, or a DSA layer's slab view.

        ``device`` builds every cache on that card (the default is the card the layer runs on, which is where its
        kernels read it). A **host**-resident DSA slab -- K9's 371-slot lever, worth 0.70 ms a step -- needs the
        selected rows pulled to the card per step, which this path does not do; the slab is on the card.
        """
        from .kv import HcaKVCache, dsa_layer_caches

        caches: dict[int, object] = {}
        for home in self.devices:
            where = home if device is None else device
            mine = [layer for layer in sorted(self.layers) if self.layers[layer].device == home]
            dsa = [layer for layer in mine if not self.layers[layer].hca]
            if dsa:
                caches.update(dsa_layer_caches(self.args, dsa, tokens=tokens, device=where))
            for layer in mine:
                if self.layers[layer].hca:
                    caches[layer] = HcaKVCache(self.args, layer, tokens=tokens, device=where)
        return {layer: caches[layer] for layer in sorted(caches)}

    def prefill(self, ids, caches: dict, *, chunk: int = 512, progress=None) -> torch.Tensor:
        """The prefix through the layers a chunk at a time, writing every layer's rows (W7b).

        Returns the **last chunk's** streams (the rows a sampler needs); each chunk is a multiple of the HCA block
        length in practice, though the cache pools a straddling block from its state ring as well. ``progress(done,
        total)`` is called after every chunk: a long prefill is 40 tok/s (S1), so a caller needs to see it move.
        """
        ids = [int(i) for i in ids]
        streams = None
        for start in range(0, len(ids), chunk):
            piece = ids[start : start + chunk]
            with torch.cuda.device(self.devices[0]):
                hidden = self.embed(piece)
            streams = self._streams(hidden)
            for layer in sorted(self.layers):
                block = self.layers[layer]
                if streams.device != block.device:
                    streams = streams.to(block.device)
                positions = torch.arange(start, start + len(piece), dtype=torch.int64, device=block.device)
                with torch.cuda.device(block.device):
                    streams = block.forward_cached(streams, positions, caches[layer])
            if progress is not None:
                progress(start + len(piece), len(ids))
        return streams

    def step(self, token: int, pos: int, caches: dict) -> torch.Tensor:
        """One token at absolute ``pos`` through the layers with the caches: the decode shape, a fixed key set."""
        with torch.cuda.device(self.devices[0]):
            hidden = self.embed([token])
        streams = self._streams(hidden)
        for layer in sorted(self.layers):
            block = self.layers[layer]
            if streams.device != block.device:
                streams = streams.to(block.device)
            positions = torch.tensor([pos], dtype=torch.int64, device=block.device)
            with torch.cuda.device(block.device):
                streams = block.forward_cached(streams, positions, caches[layer])
        return self.logits(streams)

    def logits(self, streams: torch.Tensor) -> torch.Tensor:
        """The served logits of the **last** position's row: the head, MultiMax, nothing else (W4).

        Only the last row: a sampler cannot read an earlier one (the causal prefix is the same stream), and at 201,216
        logits a 256-row prefill chunk would land 200 MB of fp32 plus MultiMax's temporaries for rows nobody samples.
        """
        with torch.cuda.device(self.devices[-1]):
            return sampler_input(streams[-1:], self.head)

    def vram_bytes(self) -> int:
        """VRAM the model holds, summed over the cards it was built on."""
        return sum(int(torch.cuda.memory_allocated(device)) for device in self.devices)



# The routed layer's tail as two graphs, the resident routes replayed between the CPU pool's submit and its sync
# (FREETOKEN_ERNIE_TAIL_SPLIT=0: one tail graph after the sync, the A/B arm).
_TAIL_SPLIT = os.environ.get("FREETOKEN_ERNIE_TAIL_SPLIT", "1") != "0"
# a probe's switch: the step's phase census split by graph (head / select / tail) and by layer kind (hca / dsa)
_PHASE_DETAIL = os.environ.get("FREETOKEN_ERNIE_PHASE_DETAIL", "0") not in ("", "0")
# A layer as ONE graph, the tier's select on the card and the CPU pool rung and awaited by kernels (0: the head /
# experts / finish graphs around a host select, the A/B arm). It needs the executor's in-kernel flags on the layer's
# card, so with one process over two cards only the first card's layers take it.
_SELECT_GRAPH = os.environ.get("FREETOKEN_ERNIE_SELECT_GRAPH", "1") != "0"
# a boot's census: a line (and a sync) after every warmup pass of every layer's capture
_CAPTURE_TRACE = os.environ.get("FREETOKEN_ERNIE_CAPTURE_TRACE", "0") not in ("", "0")
# Every captured graph of a card draws its intermediates from ONE memory pool (0: a private pool a graph, the A/B arm).
# A private pool is at least one of the allocator's 20 MiB blocks, so a card's 21 layers cost ~620 MiB a session for
# buffers of a few MiB; shared, a graph reuses what the graph before it released. Safe because a card's graphs are
# replayed one at a time, in capture order within a step, and what a step keeps (a layer's output, its state) stays
# referenced and is therefore never handed out again. No arithmetic.
_GRAPH_POOL = os.environ.get("FREETOKEN_ERNIE_GRAPH_POOL", "1") != "0"
_graph_pools: dict = {}


def graph_pool(device, lane: int = 0):
    """The card's shared capture pool (None: each graph keeps its own). One a lane: the graphs of two lanes replay at
    the same time, so they must not hand each other's intermediates out."""
    if not _GRAPH_POOL:
        return None
    if (device, lane) not in _graph_pools:
        with torch.cuda.device(device):
            _graph_pools[device, lane] = torch.cuda.graph_pool_handle()
    return _graph_pools[device, lane]


class CapturedStep:
    """One request's decode as per-layer CUDA graphs (K15): two halves around the expert tier's host select.

    A capture bakes the request's **caches and buffers** in, so the graphs belong to one request (a shared,
    slot-addressed cache is the engine's pool, W8). Two head variants a layer, picked from the position: **mid-block**
    (``pool=False`` -- the pooling would be 0.37-0.45 ms for a row no query reads, K15's measurement) and **boundary**
    (the pooled row written at a staged device index). The **DSA layers stay eager**: their index key set grows a step,
    so ``cache.index_keys[:total]`` has no static shape (a static-shape indexer is K4's top-k kernel work).

    Build it **before the prefill**: the capture runs the layer at a placeholder position 0 and drops its pooled row on
    the cache's scratch row, so the prefill's own writes replace everything the capture touched. ``step(token, pos)``
    replays the same arithmetic ``ServedModel.step`` runs (each half is the same ops on the same buffers), with the
    per-layer CPU enqueue replaced by two graph launches and the tier's select.
    """

    def __init__(self, model: "ServedModel", caches: dict, *, warmup: int = 3, layers=None,
                 verbose: bool = False, dsa: bool = False, host=None, lane: int = 0) -> None:
        self.model, self.caches = model, caches
        # the CPU pool this request's graphs ring (a lane's own: `ServedModel.lane_host`) and the capture pool they
        # draw from; by default the model's
        self.host = model.host if host is None else host
        self.lane = int(lane)
        wanted = None if layers is None else {int(x) for x in layers}
        args = model.args
        self.graphs: dict[int, dict[str, tuple]] = {}
        self.buffers: dict[int, dict] = {}
        self.outs: dict[int, torch.Tensor] = {}
        self._side: dict = {}
        self._capstream: dict = {}
        # one position tensor a card, and the HCA geometries' position integers beside it (ernie_hca.step_params):
        # a step writes them once a card instead of filling a tensor a layer and deriving the rest in every graph
        self._pos: dict = {}
        self._params: dict = {}
        self._param_keys: dict = {}
        # the layers captured whole (FREETOKEN_ERNIE_SELECT_GRAPH): the routers' ids a card, read once after the step
        self._ids: dict = {}
        self._whole: dict = {}
        self._unsettled = False
        first = min(model.layers)
        self.input0 = torch.zeros(1, args.hc_mult, args.hidden_size, dtype=torch.bfloat16,
                                  device=model.layers[first].device)
        prev, prev_captured = None, False
        for layer in sorted(model.layers):
            block = model.layers[layer]
            device = block.device
            if prev is None and layer == first:
                inp = self.input0
            elif prev is not None and prev_captured and prev.device == device:
                inp = prev  # chained: the previous graph's output is this graph's input
            else:
                # a card boundary, or an eager layer upstream (its output is a fresh tensor): `step` copies into it
                shape = (1, args.hc_mult, args.hidden_size)
                inp = torch.zeros(*shape, dtype=torch.bfloat16, device=device)
            if device not in self._pos:
                self._pos[device] = torch.zeros(1, dtype=torch.int64, device=device)  # the capture's placeholder: 0
                self._params[device] = torch.zeros(4, STEP_PARAMS, dtype=torch.int32, device=device)
                self._param_keys[device] = []
            buf = {
                "input": inp,
                "state": {},
                "pos": self._pos[device],
                "index": torch.zeros(1, dtype=torch.int64, device=device),
            }
            if layer in caches:
                cache = caches[layer]
                key = (("hca", int(cache.ratio), int(cache.rows.shape[0]), int(cache.window)) if block.hca else
                       ("dsa", int(block.attn.window), min(int(args.index_topk), int(cache.index_keys.shape[0]))))
                keys = self._param_keys[device]
                if key not in keys and len(keys) < self._params[device].shape[0]:
                    keys.append(key)
                    self._write_params(device, 0)
                if key in keys:
                    buf["params"] = self._params[device][keys.index(key)]
            if layer >= args.first_k_dense_replace:
                buf["lut"] = torch.zeros(1, args.num_experts_per_tok, dtype=torch.int32, device=device)
                if self.host is not None:  # the CPU pool's partial sum, a graph input the step writes (zeros: no miss)
                    buf["state"]["partial"] = torch.zeros(1, args.latent_size, dtype=torch.bfloat16, device=device)
            routed = layer >= args.first_k_dense_replace
            if _SELECT_GRAPH and (not routed or (self.host is not None and self.host.can_publish(device))):
                buf["whole"] = True
                if routed:
                    pool = model.pools[device]
                    if device not in self._ids:
                        self._ids[device] = torch.zeros(args.num_layers, args.num_experts_per_tok, dtype=torch.int32,
                                                        device=device)
                        self._whole[device] = []
                    self._whole[device].append(layer)
                    buf["tier"] = {"lut": pool.sync_lut()[layer], "zero": pool.zero_slot, "host": self.host,
                                   "ids": self._ids[device][layer : layer + 1]}
            self.buffers[layer] = buf
            capturable = block.hca or dsa  # a DSA layer only with `dsa`: its staged path is not decision-equivalent yet
            if capturable and (wanted is None or layer in wanted):
                if verbose or _CAPTURE_TRACE:
                    torch.cuda.synchronize(device)
                    free = torch.cuda.mem_get_info(device)[0] / 2**20
                    print(f"  capture layer {layer} ({'hca' if block.hca else 'dsa'}): {free:.0f} MiB free before",
                          flush=True)
                self.outs[layer] = self._capture(layer, block, buf, warmup)
                prev, prev_captured = self.outs[layer], True
            else:
                prev, prev_captured = None, False

    breakdown: dict | None = None
    last_cpu: tuple = (0, 0)
    _steps = 0
    _rows: list | None = None  # the steps read off the cards and not accounted yet, oldest first

    def collect(self) -> None:
        """The last step's router ids off the cards (a small read once the step is done): what ``settle`` accounts.
        A caller that collects right after a step may leave the accounting for later -- the pair's halves do it while
        the card runs another request's step."""
        if self._unsettled:
            self._unsettled = False
            rows = {device: table.to("cpu").tolist() for device, table in self._ids.items()}
            self._rows = (self._rows or []) + [rows]

    def settle(self) -> None:
        """The last step's routes into the pools' counters and admissions, and the slot tables down to the cards.

        A layer captured whole reads the card's slot table, so the host's part of the select -- the use counts, a
        promotion's copy -- runs here, after the step, and takes effect at the next one."""
        model = self.model
        self.collect()
        pending, self._rows = self._rows or [], None
        for rows_by_device in pending:
            cpu_routes = cpu_layers = 0
            for device, rows in rows_by_device.items():
                pool = model.pools[device]
                host = pool.host
                with torch.cuda.device(device):  # a promotion's copy records its event on the pool's own card
                    for layer in self._whole[device]:
                        before = host.routes if host is not None else 0
                        pool.account(layer, rows[layer])
                        if host is not None and host.routes > before:
                            cpu_routes += host.routes - before
                            cpu_layers += 1
            self.last_cpu = (cpu_routes, cpu_layers)  # the step's routes the CPU pool computed, and in how many layers
            if _RESEAT and _RESEAT_EVERY > 0:
                self._steps += 1
                if self._steps % _RESEAT_EVERY == 0:
                    for device in self._ids:
                        with torch.cuda.device(device):
                            model.pools[device].reseat(budget=8, seconds=0.02)
        for device in self._ids:
            model.pools[device].sync_lut()

    def discard(self) -> None:
        """Forget the last step's routes instead of accounting them (a speculative step that turned out wrong)."""
        self._unsettled = False
        self._rows = None

    def _write_params(self, device, pos: int) -> None:
        keys = self._param_keys.get(device)
        if keys:
            rows = [step_params(pos, ratio=key[1], ring=key[2], window=key[3]) if key[0] == "hca" else
                    dsa_step_params(pos, window=key[1], topk=key[2]) for key in keys]
            self._params[device][: len(keys)].copy_(torch.tensor(rows, dtype=torch.int32))

    def _marker(self):
        """A **CUDA-event** phase timer for ``step``: a no-op unless a caller set ``breakdown``.

        Events, not host syncs: a sync a phase costs ~1 ms on this box and lands in whichever phase it happens to hit
        (the first, sync-based breakdown summed to 141 ms for a 120 ms step), while an event pair measures the interval
        it spans. Events are recorded on the phase's own device, and only pairs on one device are compared.
        """
        if self.breakdown is None:
            return lambda name, device: None

        chain: list = []

        def mark(name, device):
            with torch.cuda.device(device):
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
            chain.append((name, device, ev))

        def flush():
            torch.cuda.synchronize()
            for previous, current in zip(chain, chain[1:]):
                if previous[1] == current[1]:
                    self.breakdown[current[0]] = self.breakdown.get(current[0], 0.0) + \
                        previous[2].elapsed_time(current[2])
            chain.clear()

        mark.flush = flush
        return mark

    def _capture(self, layer: int, block, buf: dict, warmup: int) -> torch.Tensor:
        """Capture the layer's head (both variants) and its tail; returns the tail's output tensor (the capture's)."""
        args = self.model.args
        cache, device = self.caches[layer], block.device
        routed = layer >= args.first_k_dense_replace
        pos, index, lut, inp = buf["pos"], buf["index"], buf.get("lut"), buf["input"]
        # the capture never touches a block: the HCA tier's mid-block write pools nothing (`pool=False`), and a DSA
        # cache has no pooled rows at all
        scratch = torch.tensor([cache.scratch], dtype=torch.int64, device=device) if hasattr(cache, "scratch") else None

        if buf.get("whole"):
            stage = {"pos": pos, "pool": False, "params": buf.get("params")}

            def whole() -> torch.Tensor:
                return block.cached_layer(inp, pos, cache, stage, buf.get("tier"))

            side = self._side.setdefault(device, torch.cuda.Stream(device=device))
            side.wait_stream(torch.cuda.current_stream(device))
            torch.cuda.set_device(device)
            with torch.cuda.stream(side), torch.no_grad():
                for turn in range(warmup):
                    whole()
                    if _CAPTURE_TRACE:  # a boot's census: which layer, which warmup pass
                        torch.cuda.synchronize(device)
                        print(f"  [capture] layer {layer} ({'hca' if block.hca else 'dsa'}) warmup {turn} ok", flush=True)
            torch.cuda.current_stream(device).wait_stream(side)
            torch.cuda.synchronize(device)
            cap = self._capstream.setdefault(device, torch.cuda.Stream(device=device))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=graph_pool(device, self.lane), stream=cap), torch.no_grad():
                out = whole()
            if _CAPTURE_TRACE:
                torch.cuda.synchronize(device)
                print(f"  [capture] layer {layer} captured", flush=True)
            self.graphs[layer] = {"whole": graph}
            return out

        state = buf["state"]

        def head(pool: bool) -> None:
            stage = {"pos": pos, "pool": pool, "params": buf.get("params")}
            if pool and scratch is not None:
                stage["block"] = scratch
            block.cached_head(inp, pos, cache, 0, stage, state)

        split = routed and _TAIL_SPLIT

        def tail_experts() -> None:
            block.cached_experts(lut, state)

        def tail() -> torch.Tensor:
            return block.cached_finish(state) if split else block.cached_tail(lut if routed else None, state)

        # ONE warmup stream for every layer: the caching allocator's reuse is per stream, so a stream a layer would
        # pin that layer's warmup footprint forever (0.27 GiB a layer -- the first capture run's OOM)
        side = self._side.setdefault(device, torch.cuda.Stream(device=device))
        side.wait_stream(torch.cuda.current_stream(device))
        torch.cuda.set_device(device)  # a capture belongs to the current device, not to the tensors' device
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(warmup):
                head(False)
                if split:
                    tail_experts()
                tail()
        torch.cuda.current_stream(device).wait_stream(side)
        torch.cuda.synchronize(device)

        # the mid-block variant only: it is 127 of every 128 steps, and its graph pool is ~50 MB a layer (the boundary
        # step runs that layer eagerly instead -- the staged-block graph is a later step, K15's note)
        # an EXPLICIT capture stream on this layer's card: with the implicit one PyTorch records an *empty* graph on the
        # second card ("attempted to capture on wrong device or stream"), and the capture then faults
        cap = self._capstream.setdefault(device, torch.cuda.Stream(device=device))
        g_head, g_tail = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        g_experts = torch.cuda.CUDAGraph() if split else None
        with torch.cuda.graph(g_head, pool=graph_pool(device, self.lane), stream=cap), torch.no_grad():
            head(False)
        if split:
            with torch.cuda.graph(g_experts, pool=graph_pool(device, self.lane), stream=cap), torch.no_grad():
                tail_experts()
        with torch.cuda.graph(g_tail, pool=graph_pool(device, self.lane), stream=cap), torch.no_grad():
            out = tail()
        self.graphs[layer] = {"mid": (g_head, g_experts, g_tail)}
        return out

    def step(self, token: int, pos: int, *, logits: bool = True, settle: bool = True) -> torch.Tensor:
        """One token at absolute ``pos``: replay each captured layer, the host select between its two halves.

        ``logits=False`` returns the **last layer's four streams** instead of the head's logits -- a *half* of a
        pipeline has no head (the pair's two processes, S2). ``breakdown`` (a dict, when a caller sets one) accumulates
        each phase's milliseconds with a sync between them -- a diagnostic, since the syncs cost ~30 us and hide the
        pipelining the capture buys.
        """
        model = self.model
        mark = self._marker()
        device0 = model.devices[0]
        mark("embed", device0)
        with torch.cuda.device(device0):
            hidden = model.embed([token])
        streams = model._streams(hidden)
        mark("embed", device0)
        return self.step_streams(streams, pos, logits=logits, mark=mark, settle=settle)

    def step_streams(self, streams: torch.Tensor, pos: int, *, logits: bool = True, mark=None,
                     settle: bool = True) -> torch.Tensor:
        """The same step from **another stage's streams** (a pipeline half): a 32 KB copy instead of the local embed.

        The pair's second process receives card 0's four streams, not a token, so it cannot use ``step`` -- everything
        after the embed is the same capture, the same selects and the same graphs.
        """
        model, args = self.model, self.model.args
        if mark is None:
            mark = self._marker()
        self.input0.copy_(streams.to(self.input0.dtype))
        ratio = args.compress_ratio(next(layer for layer in model.layers if model.layers[layer].hca))
        boundary = (pos + 1) % ratio == 0
        prev = None
        if settle:  # False: the caller accounts the steps itself, when no other lane's step is in flight (the pair)
            self.settle()
        for device, shared in self._pos.items():
            shared.fill_(pos)
            self._write_params(device, pos)
        for layer in sorted(model.layers):
            block, buf = model.layers[layer], self.buffers[layer]
            # `needs_copy` is a **capture-time** fact (the upstream layer was captured, so the graph writes this buffer
            # on replay); it cannot express a *step* where the upstream layer ran eagerly instead -- a block boundary,
            # where every layer takes the eager path, or a DSA layer. There the graph never replayed, so this buffer
            # still holds the previous step's value: copy the current one in (32 KB), or the whole boundary step
            # computes on stale streams and pools a wrong compressed row into the cache (B11).
            if prev is not None and prev is not buf["input"]:
                buf["input"].copy_(prev.to(buf["input"].dtype))
            if layer in self.graphs and not boundary and "whole" in self.graphs[layer]:
                with torch.cuda.device(block.device):
                    self.graphs[layer]["whole"].replay()
                mark(("whole.hca" if block.hca else "whole.dsa") if _PHASE_DETAIL else "replays", block.device)
                self._unsettled = self._unsettled or "tier" in buf
                prev = self.outs[layer]
            elif layer in self.graphs and not boundary:
                g_head, g_experts, g_tail = self.graphs[layer]["mid"]
                with torch.cuda.device(block.device):
                    g_head.replay()
                kind = ("hca" if block.hca else "dsa") if _PHASE_DETAIL else ""
                mark(f"head.{kind}" if kind else "replays", block.device)
                if "lut" in buf:  # the tier's select is a host lookup: it cannot be captured
                    state = buf["state"]
                    # The CPU pool's routes go through the executor's stream handshake. Two leaner exchanges were
                    # measured and lost to it: staging the latent row and the weights before the blocking read of the
                    # ids and calling the pool directly (125.5 against 122.4 ms a step), and one packed row down and
                    # one up a layer (133.6-138.5).
                    with torch.cuda.device(block.device):
                        _, _, looked, cpu_ids = model.pools[block.device].select_hybrid(layer, state["ids"])
                        buf["lut"].copy_(looked)
                        pending = (self.host.submit(layer, state["latent"], state["weights"], cpu_ids)
                                   if cpu_ids is not None else None)
                        if g_experts is not None:  # the card's routes run while the pool computes its own
                            g_experts.replay()
                        if pending is not None:
                            state["partial"].copy_(self.host.sync(pending))
                    if cpu_ids is not None:
                        buf["cpu"] = True
                    elif buf.get("cpu"):
                        state["partial"].zero_()
                        buf["cpu"] = False
                mark(f"select.{kind}" if kind else "selects", block.device)
                with torch.cuda.device(block.device):
                    g_tail.replay()
                mark(f"tail.{kind}" if kind else "replays", block.device)
                prev = self.outs[layer]
            else:  # a DSA layer, or a block boundary (the pooled write is the eager path's)
                with torch.cuda.device(block.device), torch.no_grad():
                    prev = block.forward_cached(buf["input"], buf["pos"], self.caches[layer])
                mark("eager", block.device)
        out = model.logits(prev) if logits else prev
        mark("head", model.devices[-1])
        if hasattr(mark, "flush"):
            mark.flush()
        return out


__all__ = ["CapturedStep", "ExpertSlots", "HostExperts", "LayerSlots", "RamBank", "ServedModel", "layer_ranges",
           "packed_rows", "resident_keys"]

