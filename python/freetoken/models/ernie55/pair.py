"""The pair as two processes: a layer half a process, a 32 KB handoff, the driver on card 0 (S2).

The layer split runs the cards in turn (layer k+1 needs layer k's output), and one host thread cannot overlap two
devices (every layer is launch -> wait for the tier's select -> launch), while two threads in one process fault inside
ggml's expert path. So the pair is **a process a card**: card 0's process embeds and runs layers 0-21, hands the 32 KB
streams to card 1's process, which runs 22-42 and the head; the two requests' halves are offset by a tick, so both
cards compute at once. Measured (`work/ernie55/NOTES-s2-pipelined-pair.md`): two requests at 10.4-12.8 tok/s aggregate
at ~78 % a card, each request's tokens its solo ones, and a 97k prompt prefills at 51.6 tok/s (+29 % over one process
from the chunk pipelining).

This module is the ring itself -- the queues, the two processes and their half a step -- so a server can drive it. The
caller owns the scheduling: `prefill_chunks` and `step` only *enqueue*, `reply` takes card 1's answers, and a reply is
`(request, token)`.
"""

from __future__ import annotations

import os
import multiprocessing as mp
import time
from typing import Any

import torch

from .args import Ernie55Args
from .gguf import state_dict_keys
from .sampling import sample
from .served_model import CapturedStep, ServedModel, layer_ranges
from .tokenizer import first_shard
from ..gguf.reader import gguf_tensor_index, load_gguf_metadata

# While a request decodes, a half waits ~20 ms a token for the other card, long enough for its own card to drop its
# clocks (the memory clock idles at 96 MHz here) and pay the ramp at every token: 26.0 + 23.5 ms a token for the two
# halves, against 21 + 19 when the cards never idle. FREETOKEN_ERNIE_KEEP_WARM=<ms> (default 200, 0 = off): for that
# long after a decode step, the half polls its queue instead of sleeping on it and launches a tiny kernel a poll, so
# the card stays at its working clocks; then it blocks as before, and an idle server costs nothing. No arithmetic.
_KEEP_WARM = float(os.getenv("FREETOKEN_ERNIE_KEEP_WARM", "200") or 0) / 1e3


def next_command(queue, warm: dict):
    """The next command of a half's queue, keeping the card awake while a decode is in flight (``_KEEP_WARM``)."""
    if _KEEP_WARM <= 0 or time.perf_counter() > warm["until"]:
        return queue.get()
    import queue as _queue

    while True:
        try:
            return queue.get_nowait()
        except _queue.Empty:
            pass
        if time.perf_counter() > warm["until"]:
            return queue.get()
        warm["tick"].add_(1)


# a probe's switch: each half prints its own ms a step (and its settle's) with its stats row, and a line a prefill
# chunk: its seconds on the card, the wait before it, the experts copied so far. Moving layers between the cards was
# measured with it and dropped: the even split's stages take 7.3 and 5.7 s a 4,096-token chunk, 18 / 25 layers reads a
# 63k-token prompt no faster (542 against 546 tok/s) and 20 / 23 3 % faster with the 24 GB card's VRAM full.
_HALF_TIMES = os.getenv("FREETOKEN_ERNIE_HALF_TIMES", "0") not in ("", "0")
# Measured again with the pinned bank and the copies made ahead (22 / 21 is the even split): 21 / 22 and 20 / 23 both
# read a 23k-token prompt at 758 tok/s against 801 -- layer 21 is a heavy one (its cache is 350 MiB a session), the
# second card becomes the slow one and its VRAM fills.
_HALF_CENSUS = os.getenv("FREETOKEN_ERNIE_HALF_TIMES", "0") == "2"  # ... and each chunk's stages and memory (see make_half)
CHUNK = 256  # a prefill chunk (128-token multiple: the HCA cache refuses a chunk that straddles a compressor block)


class _Fit:
    """FREETOKEN_ERNIE_HALF_TIMES: a step's ms against the layers whose routes went to the CPU pool (least squares)."""

    def __init__(self) -> None:
        self.rows: list[tuple[float, int, int]] = []

    def add(self, ms: float, cpu: tuple) -> None:
        self.rows.append((ms, cpu[0], cpu[1]))

    def line(self) -> str:
        rows, self.rows = self.rows, []
        n = len(rows)
        if n < 8:
            return ""
        mt, mc, ml = (sum(r[i] for r in rows) / n for i in range(3))
        var = sum((r[2] - ml) ** 2 for r in rows)
        slope = sum((r[2] - ml) * (r[0] - mt) for r in rows) / var if var else 0.0
        return (f"; CPU pool: {mc:.1f} routes in {ml:.1f} layers a step, {slope:.3f} ms a layer with CPU routes "
                f"(a step with none: {mt - slope * ml:.2f} ms)")


# FREETOKEN_ERNIE_SETTLE_LATE=0: a step's host bookkeeping always right after its handoff (the A/B arm). By default,
# when another request's step is already waiting on this card, the bookkeeping (2-3 ms: the use counts, a promotion's
# copy, a seat swap) is done after that step is launched, while the card computes it. No arithmetic.
_SETTLE_LATE = os.getenv("FREETOKEN_ERNIE_SETTLE_LATE", "1") not in ("", "0")


# FREETOKEN_ERNIE_LANES=N (default 1: off): up to N requests' decode steps share a card at once. A step spends a third
# of its time waiting for the CPU pool's routes, with the card idle: a second stream of the same card runs kernels
# during that wait (measured: a 3.75 ms chain of GEMMs takes 3.89 ms beside a kernel that spins 20 ms, 23.9 ms behind it
# on the same stream). A lane is a stream, a CPU pool of its own (its flag words and IO rows; the workers of the second
# one on the SMT siblings of the first one's cores) and a capture pool; a request's graphs are captured on lane
# `request % N`. A step is launched on its lane as soon as its command arrives, whatever the other lanes have in
# flight, and read when its lane's event says it is through (launching together the steps that wait was measured
# first: with three requests a half finds one waiting, hardly ever two -- 4 groups of two in 590 steps). The
# accounting (use counts, promotions, seat swaps -- everything that writes the expert pool) is done on the card's main
# stream when no lane has a step in flight, and a lane's next step waits for it. No arithmetic changes.
_LANES = max(1, int(os.getenv("FREETOKEN_ERNIE_LANES", "1") or 1))
# Two requests alone do not queue in a half (one's step is on card 0 while the other's is on card 1), and overlapping
# the steps that do meet costs each more than it saves (measured: 16.3-18.2 tok/s a request against 18.3-19.0 one at a
# time); three do queue. So a step joins another one in flight only while this many requests are decoding.
_LANE_CROWD = max(2, int(os.getenv("FREETOKEN_ERNIE_LANE_CROWD", "3") or 3))
# the lanes' steps read off the card and not accounted yet: past this many, no step is launched until the lanes are
# through and the accounting is done (it writes the pool the steps read)
_LANE_PENDING = 16


def pin_threads(span: set, cpu: int) -> int:
    """Pin to ``cpu`` this process's threads whose affinity is exactly ``span`` (a CPU pool's threads that are not its
    pinned workers: they were started while the pool's cores were the process's affinity); how many."""
    moved = 0
    for task in os.listdir("/proc/self/task"):
        try:
            if os.sched_getaffinity(int(task)) == span:
                os.sched_setaffinity(int(task), {cpu})
                moved += 1
        except OSError:
            pass
    return moved


def lane_step(command, lanes: int, ratio: int) -> bool:
    """Whether a command is a step that can share the card: a plain step (not a speculative one), not at a compressor
    block's end (that step runs the layers eagerly, with the main CPU pool)."""
    return lanes > 1 and command[0] == "step" and (int(command[2]) + 1) % ratio != 0


def crowded(seen: dict, request: int | None = None) -> bool:
    """Whether enough requests are decoding for their steps to share a card (``seen``: when each one's last step
    arrived; ``request``: the one whose step arrives now)."""
    now = time.perf_counter()
    if request is not None:
        seen[request] = now
    return sum(when > now - 0.5 for when in seen.values()) >= _LANE_CROWD


def run_lanes(command, queue, warm: dict, half: dict, launch, harvest, pending: list, clock: list, groups: dict,
              seen: dict):
    """Serve the lanes' steps from ``command`` on, and return the first command that is not one -- or the first step
    that comes once too few requests decode (``crowded``) -- when every step before it is through and accounted, so
    the caller serves it as it always did.

    ``launch(command)`` starts a step on the current stream and returns what ``harvest(command, out)`` will read
    (and send on) when the step is through. A lane runs one step at a time, in arrival order."""
    import queue as _queue
    from collections import deque

    lanes, streams, ratio, device, captured = (half["lanes"], half["lane_streams"], half["ratio"], half["device"],
                                               half["captured"])
    base = torch.cuda.current_stream(device)
    waiting = [deque() for _ in range(lanes)]
    flying: list = [None] * lanes
    first = True
    while True:
        if command is not None and lane_step(command, lanes, ratio) and (
                first or crowded(seen, command[1]) or any(flying) or any(waiting)):
            waiting[command[1] % lanes].append(command)
            command = None
        first = False
        busy = queued = 0
        for lane in range(lanes):
            item = flying[lane]
            if item is not None and item[2].query():
                step = captured[item[0][1]]
                with torch.cuda.stream(streams[lane]):
                    harvest(item[0], item[1])
                    step.collect()
                pending.append(step)
                now = time.perf_counter()
                clock[0] += 1
                clock[1] += now - item[3]
                warm["until"] = now + _KEEP_WARM
                flying[lane] = item = None
            if item is None and waiting[lane] and len(pending) < _LANE_PENDING:
                step_command = waiting[lane].popleft()
                started = time.perf_counter()
                streams[lane].wait_stream(base)
                with torch.cuda.stream(streams[lane]):
                    out = launch(step_command)
                    event = torch.cuda.Event()
                    event.record()
                flying[lane] = (step_command, out, event, started)
                beside = sum(other is not None for other in flying)
                groups[beside] = groups.get(beside, 0) + 1
            busy += flying[lane] is not None
            queued += len(waiting[lane])
        if busy:
            if command is None:
                try:
                    command = queue.get_nowait()
                except _queue.Empty:
                    pass
            continue
        if pending:  # nothing in flight: the accounting, then the steps it held back
            began = time.perf_counter()
            settle_lanes(pending, streams, device)
            clock[2] += time.perf_counter() - began
        if queued:
            continue
        if command is not None:
            return command
        command = next_command(queue, warm)


def settle_lanes(pending: list, streams: list, device) -> None:
    """Account the steps the lanes ran (``pending``: their capture sets). What it writes on the card -- a promoted
    expert, the slot table, a seat swap -- goes on the main stream behind everything the lanes have in flight; a
    lane's next step waits for the main stream in turn."""
    if not pending:
        return
    base = torch.cuda.current_stream(device)
    for stream in streams:
        base.wait_stream(stream)
    for step in dict.fromkeys(pending):
        step.settle()
    pending.clear()


def settle_or_defer(late: list, step, queue) -> None:
    """After a step's handoff: account its routes now, or -- when a command already waits -- only read them off the
    card and leave the accounting to ``settle_late``, inside the next step."""
    if late[0] is not None and late[0] is not step:
        late[0].settle()
        late[0] = None
    if _SETTLE_LATE and not queue.empty():
        step.collect()
        late[0] = step
    else:
        step.settle()
        late[0] = None


def settle_late(late: list, running) -> None:
    """Inside a step (its graphs are launched, their result not read yet): the deferred accounting of the step before,
    unless that was this same request's (its own ``step`` has just settled it)."""
    step, late[0] = late[0], None
    if step is not None and step is not running:
        step.settle()


def bytes_of(streams: torch.Tensor) -> bytes:
    """The 32 KB a half hands over: the four streams, bf16, as bytes (a torch.bfloat16 tensor has no numpy dtype)."""
    return streams.detach().view(torch.uint8).cpu().numpy().tobytes()


# FREETOKEN_ERNIE_SHARED_HAND=1 (off): a prefill chunk's streams (128 MiB at 4,096 rows) reach the other half as a
# tensor in shared memory -- the card writes them there and the queue carries a handle -- instead of bytes through
# the queue's pipe (a copy to bytes here, the pipe, two copies there). The same bytes arrive; a step keeps its 32 KB.
_SHARED_HAND = os.getenv("FREETOKEN_ERNIE_SHARED_HAND", "0") not in ("", "0")


def chunk_of(streams: torch.Tensor):
    """A prefill chunk's four streams for the queue: ``bytes_of``, or a shared-memory tensor (``_SHARED_HAND``)."""
    if not _SHARED_HAND:
        return bytes_of(streams)
    flat = streams.detach().view(torch.uint8).reshape(-1)
    shared = torch.empty(flat.numel(), dtype=torch.uint8).share_memory_()
    shared.copy_(flat)
    return shared


def tensor_of(buf, device: torch.device, hc: int, hidden: int) -> torch.Tensor:
    """The bytes back into `[rows, hc, hidden]` bf16 (a prefill chunk carries a row a token, a step carries one)."""
    if torch.is_tensor(buf):  # a chunk handed over in shared memory (chunk_of)
        flat = buf.view(torch.bfloat16)
    else:
        flat = torch.frombuffer(bytearray(buf), dtype=torch.uint8).clone().view(torch.bfloat16)
    return flat.to(device).view(flat.numel() // (hc * hidden), hc, hidden)


def half_stats(model, card: int, half: int) -> dict:
    """One half's tier counters and VRAM -- the numbers a slot-budget A/B is decided on.

    The tier's ``stats()`` counts routes since the last reset (hits, misses, bytes, slots in use); the VRAM figures say
    whether a bigger pool had room. A host-side tier (a CPU test) reports zeros for the VRAM, not an error.
    """
    device = model.slots.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        free, total = torch.cuda.mem_get_info(device)
        allocated = torch.cuda.memory_allocated(device)
        reserved, peak = torch.cuda.memory_reserved(device), torch.cuda.max_memory_allocated(device)
    else:
        free = total = allocated = reserved = peak = 0
    return {
        "half": half,
        "card": card,
        **model.slots.stats(),
        "vram_gib": allocated / 2**30,
        "free_gib": free / 2**30,
        "total_gib": total / 2**30,
        # what the allocator holds beyond the live tensors, and the high-water mark (a prefill chunk's transients)
        "reserved_gib": reserved / 2**30,
        "peak_gib": peak / 2**30,
    }


def make_half(model_path: str, card: int, lo: int, hi: int, slots: int, ctx: int, head: bool, requests: int,
              phases: bool = False, compile_lock=None) -> dict:
    """One card's half: its layers, a cache set a request, a capture set a request, and the eager path for prefill."""
    args = Ernie55Args.from_metadata(load_gguf_metadata(model_path))
    index = gguf_tensor_index(model_path)
    declared = state_dict_keys(args, index)
    device = torch.device("cuda", card)
    torch.cuda.set_device(device)
    mine: list = []
    if os.getenv("FREETOKEN_ERNIE_CPU_EXPERTS", "1") not in ("", "0"):
        # each half's CPU pool pins its workers to its own share of the physical cores (16 a half on the 32-core box)
        from freetoken.moe.cpu_executor import physical_core_cpus

        physical = physical_core_cpus()
        mine = physical[card * len(physical) // 2:(card + 1) * len(physical) // 2]
        if mine and "FREETOKEN_ERNIE_CPU_CORES" not in os.environ:
            os.environ["FREETOKEN_ERNIE_CPU_CORES"] = f"{mine[0]}-{mine[-1]}"
    model = ServedModel(args, index, declared, [device], slots=slots, layers=range(lo, hi), head=head,
                        defer_resident=True)
    def held() -> float:  # the card's own count: a captured graph's memory is not in torch's
        free, total = torch.cuda.mem_get_info(device)
        return (total - free) / 2**20

    sizes = [held()]
    caches = []
    for _ in range(requests):
        caches.append(model.allocate_caches(tokens=ctx))
        sizes.append(held())
    # Before the prefill: scratch rows. The FIRST capture set is where a process compiles its kernels, and the two
    # halves share one kernel cache: one half at a time through that first set (`compile_lock`, the ring's), so the
    # second finds the cache filled instead of compiling the same kernels beside the first. (Written after a half died
    # of an illegal memory access during its captures on two first boots of an image; a boot has died of one since,
    # before any capture, so the lock is tidiness and not that failure's cure.)
    # the lanes (FREETOKEN_ERNIE_LANES): a CPU pool a lane, the second one's workers on the SMT siblings of this
    # half's cores (a further one shares the first one's cores)
    # (a server with fewer request slots than the crowd would never use a second one: it keeps one lane)
    lanes = min(_LANES, requests) if model.host is not None and requests >= _LANE_CROWD else 1
    hosts = [model.host]
    for lane in range(1, lanes):
        from freetoken.moe.cpu_executor import _smt_siblings

        siblings = [cpu for core in mine for cpu in _smt_siblings(core) if cpu != core] if lane == 1 else []
        hosts.append(model.lane_host(siblings or None))
        if lane == 1 and siblings:
            # A pool's coordinator polls its flag for 50 ms after a task, on any of the pool's CPUs: beside another
            # lane that is half of a core one of that lane's workers computes on, and a task ends with its slowest
            # worker (measured: two requests at 17.3-17.8 tok/s each against 18.5-18.9 with one pool). The two
            # physical cores of this half that no worker is pinned to take one coordinator each.
            taken = set(hosts[0].executor.core_ids)
            spare = [core for core in mine if core not in taken]
            if len(spare) >= 2:
                moved = (pin_threads(set(range(mine[0], mine[-1] + 1)), spare[0]),
                         pin_threads(set(siblings), spare[1]))
                print(f"[half {card}] lanes: the pools' coordinators on CPUs {spare[0]} and {spare[1]} "
                      f"({moved[0]} + {moved[1]} threads)", flush=True)
    captured = []
    for r in range(requests):
        if r == 0 and compile_lock is not None:
            with compile_lock:
                captured.append(CapturedStep(model, caches[r], dsa=True, host=hosts[r % lanes], lane=r % lanes))
                torch.cuda.synchronize(device)
        else:
            captured.append(CapturedStep(model, caches[r], dsa=True, host=hosts[r % lanes], lane=r % lanes))
    if lanes > 1 and not all("whole" in graphs for step in captured for graphs in step.graphs.values()):
        print(f"[half {card}] lanes off: a layer is not captured whole (its select is the host's)", flush=True)
        lanes = 1
    lane_streams = [torch.cuda.Stream(device=device) for _ in range(lanes)] if lanes > 1 else []
    sizes.append(held())
    # what a session costs on this card: its caches at ctx rows, and its capture set (graphs and their buffers)
    print(f"[half {card}] VRAM: model {sizes[0]:.0f} MiB (the {slots}-slot pool included), caches "
          f"{(sizes[requests] - sizes[0]) / requests:.0f} MiB a session, captures "
          f"{(sizes[-1] - sizes[requests]) / requests:.0f} MiB a session ({requests} sessions, ctx {ctx})", flush=True)
    model.load_resident()  # after the captures: their kernels' compilation must not sit on the resident tier's RAM
    if phases:  # a step's phases (CUDA events) for the census: it costs ~170 events a step, so it is off by default
        for step in captured:
            step.breakdown = {}
    hc, hidden = args.hc_mult, args.hidden_size

    phase: dict = {}  # FREETOKEN_ERNIE_HALF_TIMES=2: a chunk's seconds a stage (each stage synchronised: a census)

    def run(streams: torch.Tensor, start: int, count: int, request: int) -> torch.Tensor:
        positions = torch.arange(start, start + count, dtype=torch.int64, device=device)
        with torch.no_grad(), torch.cuda.device(device):
            for layer in range(lo, hi):
                block = model.layers[layer]
                hook = None
                if _HALF_CENSUS:
                    mark = [time.perf_counter(), model.slots.fill_s]

                    def hook(name, block=block, mark=mark):
                        torch.cuda.synchronize(device)
                        now, fills = time.perf_counter(), model.slots.fill_s
                        key = ("attn_hca" if block.hca else "attn_dsa") if name == "attn" else name.replace("_pre", "").replace("_post", "")
                        phase[key] = phase.get(key, 0.0) + now - mark[0]
                        if name == "ffn":  # the copies' host time is inside the FFN stage
                            phase["fills"] = phase.get("fills", 0.0) + fills - mark[1]
                        mark[0], mark[1] = now, fills
                streams = block.forward_cached(streams, positions, caches[request][layer], None, hook)
        return streams

    def census() -> str:
        """The HALF_TIMES=2 tail of a chunk's line: the stages' seconds, and the card's memory as torch and the driver see it."""
        if not _HALF_CENSUS:
            tier = model.slots.stats()
            return (f"; prefetched {tier['prefetched']} hits {tier['prefetch_hits']} in {tier['prefetch_ms'] / 1e3:.2f} s"
                    if "prefetched" in tier else "")
        free, total = torch.cuda.mem_get_info(device)
        tier = model.slots.stats()
        line = ("; " + (f"prefetched {tier['prefetched']} hits {tier['prefetch_hits']} in {tier['prefetch_ms'] / 1e3:.2f} s; "
                        if "prefetched" in tier else "") + ", ".join(f"{name} {seconds:.2f}" for name, seconds in sorted(phase.items()))
                + f"; torch allocated {torch.cuda.memory_allocated(device) / 2**20:.0f} reserved "
                f"{torch.cuda.memory_reserved(device) / 2**20:.0f} peak allocated {torch.cuda.max_memory_allocated(device) / 2**20:.0f} "
                f"MiB, card used {(total - free) / 2**20:.0f} of {total / 2**20:.0f} MiB")
        phase.clear()
        torch.cuda.reset_peak_memory_stats(device)
        return line

    def embed(tokens: list[int]) -> torch.Tensor:
        with torch.no_grad(), torch.cuda.device(device):
            return model._streams(model.embed(tokens))

    def keep(request: int, restore: bool = False, at: int | None = None, hold=None) -> None:
        """Snapshot (or restore) the request's resume point: the HCA caches' rings and compressor states. ``at`` names
        the snapshot by its position (several are then kept, in host RAM); ``hold`` is the positions to keep after
        this call -- the others are dropped, and ``at`` is taken only if it is one of them."""
        with torch.no_grad(), torch.cuda.device(device):
            for cache in caches[request].values():
                if not hasattr(cache, "snapshot"):
                    continue
                if restore:
                    cache.restore(at)
                    continue
                if hold is not None:
                    cache.forget(hold)
                    if at not in hold:
                        continue
                cache.snapshot(at)

    parked: dict = {}  # a conversation that lost its slot, in host RAM: {key: {layer: what its cache held}}

    def park(command: tuple) -> None:
        """``("park", request, key, tokens)``: the request's caches to host RAM under ``key`` (the slot goes to another
        conversation). ``("unpark", request, key)``: a parked conversation back into the request's caches, and
        ``("unpark", request, key, True)`` the same while its host copy stays. ``("unpark", None, key)``: forget it."""
        kind, request, key, *rest = command
        with torch.no_grad(), torch.cuda.device(device):
            if kind == "park":
                torch.cuda.synchronize(device)
                parked[key] = {layer: cache.park(rest[0]) for layer, cache in caches[request].items()}
                return
            blob = parked.get(key) if rest and rest[0] else parked.pop(key, None)  # (…, True): the copy stays
            if request is None or blob is None:
                return
            for layer, cache in caches[request].items():
                cache.unpark(blob[layer])

    def reseat() -> None:
        """The seats follow the prompts read so far (FREETOKEN_ERNIE_RESEAT; a no-op without it)."""
        with torch.no_grad(), torch.cuda.device(device):
            model.slots.dump_trace("prompt")
            started = time.perf_counter()
            swaps = model.slots.reseat()
            if swaps and _HALF_TIMES:
                print(f"[half {card}] reseat: {swaps} swaps in {time.perf_counter() - started:.2f} s", flush=True)

    return {"model": model, "device": device, "hc": hc, "hidden": hidden, "run": run, "embed": embed,
            "captured": captured, "census": census, "keep": keep, "reseat": reseat, "park": park, "lanes": lanes,
            "lane_streams": lane_streams, "ratio": args.compress_ratio(next(l for l in range(lo, hi)
                                                                              if model.layers[l].hca))}


def driver(model_path: str, lo: int, hi: int, slots: int, ctx: int, requests: int, out_q, in_q, stats_q,
           ready_q, phases: bool = False, compile_lock=None) -> None:
    """Card 0's process: embeds, runs its captured half, hands the streams on. ``in_q`` is the caller's, ``out_q``
    card 1's -- one writer each, so nothing is reordered. ``stats_q`` answers the tier's counters on request, and
    ``ready_q`` says when this half holds its model: a served request must not be admitted before that (~90 s)."""
    half = make_half(model_path, 0, lo, hi, slots, ctx, False, requests, phases, compile_lock)
    model, captured, run, embed = half["model"], half["captured"], half["run"], half["embed"]
    clock = [0, 0.0, 0.0]  # FREETOKEN_ERNIE_HALF_TIMES=1: steps, seconds in the step, seconds settling
    fit = _Fit()
    late: list = [None]  # the capture set whose last step is collected but not accounted yet (`settle_or_defer`)
    chunk_end = [time.perf_counter()]  # ... and when the last prefill chunk left this card
    warm = {"until": 0.0, "tick": torch.zeros(256, dtype=torch.int32, device=half["device"])}
    lanes, ratio = half["lanes"], half["ratio"]
    groups: dict = {}  # FREETOKEN_ERNIE_HALF_TIMES=1: how many steps were launched with 1, 2, ... in flight
    pending: list = []  # the lanes' steps read off the card and not accounted yet (`settle_lanes`)
    seen: dict = {}  # request: when its last step arrived (`crowded`)

    def launch(command):
        return captured[command[1]].step(command[4], command[2], logits=False, settle=False)

    def harvest(command, streams) -> None:
        out_q.put(("step", command[1], command[2], 1, bytes_of(streams)))

    ready_q.put(0)
    with torch.no_grad():
        while True:
            command = next_command(in_q, warm)
            # a step while enough requests decode: served on its lane, with those that follow
            if lane_step(command, lanes, ratio) and crowded(seen, command[1]):
                if late[0] is not None:
                    late[0].settle()
                    late[0] = None
                command = run_lanes(command, in_q, warm, half, launch, harvest, pending, clock, groups, seen)
            kind = command[0]
            if kind == "stop":
                return
            if late[0] is not None and kind not in ("step", "spec"):
                late[0].settle()
                late[0] = None
            if kind == "stats":  # (kind, reset) -- a reset first, so a request's counters are its own
                if len(command) > 1 and command[1]:
                    model.slots.reset_stats()
                    torch.cuda.reset_peak_memory_stats(model.slots.device)
                    for step in captured:
                        if step.breakdown is not None:
                            step.breakdown.clear()
                model.slots.dump_trace()
                row = half_stats(model, 0, 0)
                if _HALF_TIMES and clock[0]:
                    print(f"[half 0] {clock[0]} steps: {clock[1] / clock[0] * 1e3:.2f} ms a step, "
                          f"{clock[2] / clock[0] * 1e3:.2f} ms settling{fit.line()}; {model.slots.swaps} seat swaps so far"
                          + (f"; steps launched by lanes in flight {dict(sorted(groups.items()))}" if groups else ""), flush=True)
                    clock[:] = [0, 0.0, 0.0]
                    groups.clear()
                if captured[0].breakdown is not None:
                    row["phases"] = {name: round(ms, 1) for name, ms in captured[0].breakdown.items()}
                stats_q.put(row)
                continue
            if kind == "restore":  # (kind, request, snapshot): back to a resume point, on both cards, before a prefill
                half["keep"](command[1], restore=True, at=command[2] if len(command) > 2 else None)
                out_q.put(command)
                continue
            if kind in ("park", "unpark"):  # a conversation leaves its slot for host RAM, or comes back: both cards
                half["park"](command)
                out_q.put(command)
                continue
            if kind == "drop":  # (kind, request): the speculative step just run was for a wrong token
                captured[command[1]].discard()
                continue
            if kind == "prefill":  # (kind, request, start, total, token list)
                _, request, start, total, tokens, *more = command
                snaps = more[0] if more else None  # the snapshot positions to hold after this chunk (None: the end's)
                last = start + len(tokens) >= total
                began = time.perf_counter()
                streams = run(embed(tokens), start, len(tokens), request)
                if _HALF_TIMES:
                    torch.cuda.synchronize(half["device"])
                ran = time.perf_counter()
                out_q.put(("prefill", request, start, len(tokens), chunk_of(streams), last, snaps))
                if _HALF_TIMES:  # the chunk's wall on this card, its handoff, and the tier's counters so far
                    tier = model.slots.stats()
                    print(f"[half 0] chunk {start}+{len(tokens)}: run {ran - began:.2f} s, hand {time.perf_counter() - ran:.2f} s, "
                          f"idle before {began - chunk_end[0]:.2f} s; misses {tier.get('misses')}, "
                          f"{tier.get('bytes', 0) / 2**30:.1f} GiB copied, {tier.get('overflows', 0)} splits, {tier.get('spills', 0)} spills{half['census']()}", flush=True)
                    chunk_end[0] = time.perf_counter()
                if snaps is not None:  # a chunk's end is a later request's resume point, when the caller holds it
                    half["keep"](request, at=start + len(tokens), hold=snaps)
                elif last:  # the prompt's end is one
                    half["keep"](request)
                if last:
                    half["reseat"]()
                del streams
            else:  # (kind, request, pos, 1, token), and a speculative step's id after it
                _, request, pos, _, token, *spec = command
                started = time.perf_counter()
                streams = captured[request].step(token, pos, logits=False)  # launched: the card works from here
                settle_late(late, captured[request])
                payload = bytes_of(streams)
                out_q.put((kind, request, pos, 1, payload, *spec))
                handed = time.perf_counter()
                # the step's host bookkeeping (use counts, promotions) once the streams are on their way: card 1 works
                # on them meanwhile, so this is off the token's path -- and when another request's step already waits,
                # it is left for that step's launch (`settle_late`). A speculative step's routes wait for the verdict:
                # the next step accounts them, unless a "drop" came first.
                if kind == "step":
                    settle_or_defer(late, captured[request], in_q)
                    if _HALF_TIMES:
                        fit.add((handed - started) * 1e3, captured[request].last_cpu)
                warm["until"] = time.perf_counter() + _KEEP_WARM
                clock[0] += 1
                clock[1] += handed - started
                clock[2] += time.perf_counter() - handed


def follower(model_path: str, lo: int, hi: int, slots: int, ctx: int, requests: int, in_q, replies, stats_q,
             ready_q, phases: bool = False, compile_lock=None, acks: bool = False) -> None:
    """Card 1's process: the captured step from card 0's streams, the head, the sample back to the caller."""
    half = make_half(model_path, 1, lo, hi, slots, ctx, True, requests, phases, compile_lock)
    captured, run, device, hc, hidden, model = (half["captured"], half["run"], half["device"], half["hc"],
                                                half["hidden"], half["model"])
    clock = [0, 0.0, 0.0]
    fit = _Fit()
    late: list = [None]
    chunk_end = [time.perf_counter()]  # FREETOKEN_ERNIE_HALF_TIMES=1: when the last prefill chunk left this card
    warm = {"until": 0.0, "tick": torch.zeros(256, dtype=torch.int32, device=device)}
    lanes, ratio = half["lanes"], half["ratio"]
    groups: dict = {}
    pending: list = []
    seen: dict = {}

    def launch(command):
        return captured[command[1]].step_streams(tensor_of(command[4], device, hc, hidden), command[2], settle=False)

    def harvest(command, logits) -> None:
        replies.put((command[1], draw(logits[-1], command[1])))

    ready_q.put(1)
    # a request's sampler: (temperature, top_k, top_p, generator). Greedy until the caller says otherwise, which is what
    # every measurement of this ring was taken with (temperature 0 draws the argmax, so the ring's numbers are unchanged).
    samplers: dict[int, tuple[float, int, float, torch.Generator | None]] = {}
    # speculative steps (card 0 ran them on a guessed token while this card finished the token before): each waits
    # here for the parent's verdict, which may come before or after card 0's streams
    verdicts: dict[int, bool] = {}
    held: dict[int, tuple] = {}

    def draw(logits_row: torch.Tensor, request: int) -> int:
        temperature, top_k, top_p, generator = samplers.get(request, (0.0, 0, 1.0, None))
        return sample(logits_row.float(), temperature=temperature, top_k=top_k, top_p=top_p, generator=generator)

    with torch.no_grad():
        while True:
            command = next_command(in_q, warm)
            if lane_step(command, lanes, ratio) and crowded(seen, command[1]):  # see the driver
                if late[0] is not None:
                    late[0].settle()
                    late[0] = None
                command = run_lanes(command, in_q, warm, half, launch, harvest, pending, clock, groups, seen)
            if command[0] == "stop":
                return
            if late[0] is not None and command[0] not in ("step", "spec", "verdict", "params"):
                late[0].settle()
                late[0] = None
            if command[0] == "stats":
                if len(command) > 1 and command[1]:
                    model.slots.reset_stats()
                    torch.cuda.reset_peak_memory_stats(model.slots.device)
                    for step in captured:
                        if step.breakdown is not None:
                            step.breakdown.clear()
                model.slots.dump_trace()
                row = half_stats(model, 1, 1)
                if _HALF_TIMES and clock[0]:
                    print(f"[half 1] {clock[0]} steps: {clock[1] / clock[0] * 1e3:.2f} ms a step, "
                          f"{clock[2] / clock[0] * 1e3:.2f} ms settling{fit.line()}; {model.slots.swaps} seat swaps so far"
                          + (f"; steps launched by lanes in flight {dict(sorted(groups.items()))}" if groups else ""), flush=True)
                    clock[:] = [0, 0.0, 0.0]
                    groups.clear()
                if captured[0].breakdown is not None:
                    row["phases"] = {name: round(ms, 1) for name, ms in captured[0].breakdown.items()}
                stats_q.put(row)
                continue
            if command[0] == "restore":
                half["keep"](command[1], restore=True, at=command[2] if len(command) > 2 else None)
                continue
            if command[0] in ("park", "unpark"):
                half["park"](command)
                continue
            if command[0] in ("verdict", "spec"):
                if command[0] == "verdict":  # (kind, request, spec id, right or wrong), from the parent
                    _, request, spec_id, right = command
                    item = held.pop(spec_id, None)
                    if item is None:
                        verdicts[spec_id] = right
                        continue
                else:  # (kind, request, pos, 1, streams, spec id), from card 0
                    _, request, start, _, payload, spec_id = command
                    right = verdicts.pop(spec_id, None)
                    item = (request, start, payload)
                    if right is None:
                        held[spec_id] = item
                        continue
                if right:  # the guess was the token: this IS the next step, already half done
                    request, start, payload = item
                    started = time.perf_counter()
                    streams = tensor_of(payload, device, hc, hidden)
                    logits = captured[request].step_streams(streams, start)
                    settle_late(late, captured[request])
                    replies.put((request, draw(logits[-1], request)))
                    handed = time.perf_counter()
                    settle_or_defer(late, captured[request], in_q)
                    warm["until"] = time.perf_counter() + _KEEP_WARM
                    clock[0] += 1
                    clock[1] += handed - started
                    clock[2] += time.perf_counter() - handed
                continue
            if command[0] == "params":  # (kind, request, temperature, top_k, top_p, seed)
                _, request, temperature, top_k, top_p, seed = command
                generator = None
                if temperature > 0.0:
                    generator = torch.Generator(device=device)
                    generator.manual_seed(int(seed) if seed is not None else (time.perf_counter_ns() & 0x7FFFFFFF))
                samplers[request] = (float(temperature), int(top_k), float(top_p), generator)
                continue
            kind, request, start, count, payload, *rest = command
            if kind == "stop":
                return
            started = time.perf_counter()
            streams = tensor_of(payload, device, hc, hidden)
            if kind == "prefill":
                out = run(streams, start, count, request)
                if _HALF_TIMES:
                    torch.cuda.synchronize(device)
                    tier = model.slots.stats()
                    print(f"[half 1] chunk {start}+{count}: run {time.perf_counter() - started:.2f} s, idle before "
                          f"{started - chunk_end[0]:.2f} s; misses {tier.get('misses')}, "
                          f"{tier.get('bytes', 0) / 2**30:.1f} GiB copied, {tier.get('overflows', 0)} splits, {tier.get('spills', 0)} spills{half['census']()}", flush=True)
                    chunk_end[0] = time.perf_counter()
                snaps = rest[1] if len(rest) > 1 else None
                if rest and rest[0]:  # the last chunk: sample the prefill's row
                    with torch.cuda.device(device):
                        replies.put((request, draw(model.logits(out)[-1], request)))
                elif acks:  # the chunk is through both cards: the caller paces the next ones on this
                    replies.put((request, None))
                if snaps is not None:
                    half["keep"](request, at=start + count, hold=snaps)
                elif rest and rest[0]:
                    half["keep"](request)
                if rest and rest[0]:
                    half["reseat"]()
                del streams, out, payload, command
                continue
            logits = captured[request].step_streams(streams, start)  # launched: the card works from here
            settle_late(late, captured[request])
            replies.put((request, draw(logits[-1], request)))
            handed = time.perf_counter()
            # after the answer left: card 0 embeds and runs the next token meanwhile (or, with another request's step
            # already waiting here, during that step)
            settle_or_defer(late, captured[request], in_q)
            if _HALF_TIMES:
                fit.add((handed - started) * 1e3, captured[request].last_cpu)
            warm["until"] = time.perf_counter() + _KEEP_WARM
            clock[0] += 1
            clock[1] += handed - started
            clock[2] += time.perf_counter() - handed


def resume_chunks(start: int, total: int, chunk: int, block: int = 128) -> list[tuple[int, int]]:
    """The ``[lo, hi)`` chunks that take a prefix from ``start`` to ``total``. A chunk costs its experts' copies whatever
    its length (each one is a pass over the layers' expert sets), so what is left goes in ONE chunk when it fits; a
    longer rest starts with a chunk cut on a compressor block, so that the following ones start on blocks."""
    out = []
    lo = start
    if lo % block and total - lo > chunk:
        hi = (lo + chunk) // block * block
        out.append((lo, hi))
        lo = hi
    while lo < total:
        hi = min(total, lo + chunk)
        out.append((lo, hi))
        lo = hi
    return out


class PairRing:
    """The ring's processes and queues. The caller schedules: enqueue with ``prefill_chunks``/``step``, take card 1's
    answers with ``reply`` (which may block), and call ``stop`` once."""

    def __init__(self, model_path: str, *, slots: int = 1400, ctx: int = 32768, requests: int = 2,
                 spawn: Any = None, ready_timeout: float = 900.0, chunk: int = CHUNK,
                 phases: bool = False, acks: bool = False) -> None:
        model_path = str(first_shard(model_path))  # a checkpoint directory, or one of its shards
        args = Ernie55Args.from_metadata(load_gguf_metadata(model_path))
        ranges = layer_ranges(args.num_layers, 2)
        ctx_mp = spawn or mp.get_context("spawn")
        self.to_driver, self.to_follower, self.replies = ctx_mp.Queue(), ctx_mp.Queue(), ctx_mp.Queue()
        self.stats_q = ctx_mp.Queue()
        self.ready_q = ctx_mp.Queue()
        # one half at a time through the kernel-compiling part of its build (see make_half)
        compile_lock = ctx_mp.Lock() if hasattr(ctx_mp, "Lock") else None
        # the expert slots a card: one count for both, or one each (the larger card can seat more)
        per_card = list(slots) if isinstance(slots, (list, tuple)) else [slots, slots]
        self.procs = [
            ctx_mp.Process(target=driver, args=(model_path, ranges[0][0], ranges[0][1], per_card[0], ctx, requests,
                                                self.to_follower, self.to_driver, self.stats_q, self.ready_q,
                                                phases, compile_lock), daemon=True),
            ctx_mp.Process(target=follower, args=(model_path, ranges[1][0], ranges[1][1], per_card[1], ctx, requests,
                                                  self.to_follower, self.replies, self.stats_q, self.ready_q,
                                                  phases, compile_lock, acks), daemon=True),
        ]
        self.requests = requests
        self.ranges = ranges
        # a bigger chunk amortises each 5.96 MB expert fill over more tokens (S3's lever 2): the distinct set a layer
        # needs grows sublinearly with the chunk, so fills per token fall
        self.chunk = int(chunk)
        if self.chunk % 128 or self.chunk <= 0:
            raise ValueError(f"a prefill chunk must be a positive multiple of 128 (the compressor block), got {chunk}")
        for proc in self.procs:
            proc.start()
        # both halves load the weights, their caches and their captures before the ring can answer (~90 s), so the ring
        # is only handed out when they say so: a request admitted earlier would wait with no error, and a /health that
        # answers during the build would be a lie (measured once: 90 s between a client's POST and its admission).
        # The wait is polled so a half that dies while building (an OOM does) fails the boot at once, not after the
        # whole timeout: a caller that hangs 15 min on a dead child is the same defect one level up.
        import queue as _queue

        ready, deadline = 0, time.monotonic() + ready_timeout
        while ready < 2:
            try:
                self.ready_q.get(timeout=0.5)
                ready += 1
                continue
            except _queue.Empty:
                pass
            dead = [index for index, proc in enumerate(self.procs) if not proc.is_alive()]
            if dead:
                raise RuntimeError(f"pair half {dead[0]} died while building (exit {self.procs[dead[0]].exitcode})")
            if time.monotonic() > deadline:
                raise TimeoutError(f"the pair halves did not signal ready within {ready_timeout:.0f} s")

    def alive(self) -> bool:
        return all(proc.is_alive() for proc in self.procs)

    def prefill_chunks(self, request: int, ids: list[int], *, start: int = 0, restore: bool = False) -> None:
        """Queue a request's prefix in chunks (only the last one produces card 1's token).

        ``start`` resumes a conversation whose first ``start`` tokens the request's caches already hold: the first chunk
        then runs to the next compressor block and the others start on blocks, as a fresh prefill's do. ``restore``
        first brings both halves' caches back to their snapshot (the end of the previous prompt, which ``start`` is)."""
        if restore:
            self.to_driver.put(("restore", request))
        for lo, hi in resume_chunks(start, len(ids), self.chunk):
            self.to_driver.put(("prefill", request, lo, len(ids), ids[lo:hi]))

    def prefill_chunk(self, request: int, ids: list[int], lo: int, hi: int, *, restore=False, snaps=None) -> None:
        """Queue ONE chunk of a request's prefix (a caller that paces the chunks itself: with ``acks`` the ring
        answers ``(request, None)`` when a chunk that is not the prompt's last is through both cards).

        ``snaps``: the positions whose snapshots the halves hold once this chunk is through -- ``hi`` among them takes
        one at the chunk's end, any other they held is dropped (None: one snapshot, at the prompt's end). ``restore``:
        True for that single snapshot, or the position of the one to go back to."""
        if restore:
            self.to_driver.put(("restore", request) if restore is True else ("restore", request, int(restore)))
        if snaps is None:
            self.to_driver.put(("prefill", request, lo, len(ids), ids[lo:hi]))
        else:
            self.to_driver.put(("prefill", request, lo, len(ids), ids[lo:hi], tuple(snaps)))

    def park(self, request: int, key: int, tokens: int) -> None:
        """Copy what the request's caches hold of a conversation of ``tokens`` tokens to host RAM, under ``key`` (both
        halves, in queue order: before the chunks of whatever takes the slot next)."""
        self.to_driver.put(("park", request, int(key), int(tokens)))

    def unpark(self, request: int | None, key: int, keep: bool = False) -> None:
        """A parked conversation back into ``request``'s caches (None: forget it); its host copy is freed unless
        ``keep``."""
        self.to_driver.put(("unpark", request, int(key), bool(keep)))

    def step(self, request: int, token: int, pos: int) -> None:
        self.to_driver.put(("step", request, pos, 1, token))

    def speculate(self, request: int, token: int, pos: int, spec_id: int) -> None:
        """Card 0 runs the step at ``pos`` on a GUESSED token while card 1 finishes the token before; card 1 holds the
        result until ``verdict`` says whether the guess was the token."""
        self.to_driver.put(("spec", request, pos, 1, token, spec_id))

    def verdict(self, request: int, spec_id: int, right: bool) -> None:
        """The guess was right: card 1 runs its half of that step now. Wrong: card 1 drops it and card 0 forgets its
        routes (the real step, sent after this, rewrites the rows it wrote)."""
        self.to_follower.put(("verdict", request, spec_id, bool(right)))
        if not right:
            self.to_driver.put(("drop", request))

    def params(self, request: int, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0,
               seed: int | None = None) -> None:
        """Set a request's sampler on card 1 (greedy by default). Queue it before the request's prefill chunks: the
        follower serves its input queue in order, and the prefill's own last chunk is already sampled."""
        self.to_follower.put(("params", request, float(temperature), int(top_k), float(top_p),
                              None if seed is None else int(seed)))

    def reply(self, timeout: float | None = None):
        """``(request, token)``: a prefill's first token or a step's sample (``token`` is None for a chunk's ack)."""
        if timeout is None:
            return self.replies.get()
        return self.replies.get(timeout=timeout)

    def stats(self, *, reset: bool = False, timeout: float = 120.0) -> list[dict]:
        """Each half's tier counters and VRAM, **in card order** (S3's slot question).

        The children answer in queue order, so a stats request lands after the work already enqueued -- read it when the
        ring is between requests. ``reset=True`` zeroes the counters first (it returns the zeros), so a request's
        prefill + steps can be read on their own at the next call. The two children answer independently, so the rows are
        sorted by ``half`` rather than trusted to arrive in order (a swap silently subtracts one card's counters from the
        other's).
        """
        self.to_driver.put(("stats", reset))
        self.to_follower.put(("stats", reset))
        rows = [self.stats_q.get(timeout=timeout), self.stats_q.get(timeout=timeout)]
        return sorted(rows, key=lambda row: row.get("half", 0))

    def stop(self) -> None:
        self.to_driver.put(("stop", 0, 0, 0, 0))
        self.to_follower.put(("stop", 0, 0, 0, 0))
        for proc in self.procs:
            proc.join(timeout=30)


__all__ = ["CHUNK", "PairRing", "bytes_of", "half_stats", "driver", "follower", "make_half", "resume_chunks",
           "tensor_of"]
