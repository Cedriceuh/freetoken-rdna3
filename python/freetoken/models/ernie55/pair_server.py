"""The pair as a server: HTTP over the two-process ring (S2's serving shape, the profile's entrypoint).

The engine has no pipeline mode (`server/args.py` sets ``tp_info``; every rank runs every layer), and the layout that
fits this model's RAM budget is a **layer split** -- one copy of each layer's weights, 22 layers on the small card and 21
plus the head on the big one (W7c/W7d). So the pair is **a process a card**: card 0's process embeds and runs layers
0-21, hands the 32 KB streams to card 1's process (22-42 + the head), and two sessions are ticked so both cards compute.
Measured (`work/ernie55/NOTES-s2-pipelined-pair.md`): two requests at **10.3-12.8 tok/s aggregate** at ~78 % a card,
**each request's tokens its solo ones** (bit-exact), against 4.4 tok/s for the one-process interleave and 5.4 for one
request alone.

The ring is :mod:`freetoken.models.ernie55.pair` (the queues, the two processes and their half a step); this module is the
scheduling and the HTTP surface, so a served request needs nothing beside the checkpoint: the tokenizer is built from the
GGUF's own metadata (:mod:`freetoken.models.ernie55.tokenizer`) and the chat template ships with the package.

One model per server, one cache set and one capture set per session slot, built at boot: a request prefills from
position 0, so a later request overwrites every row it will read, which is what lets sequential requests share them.

    python3 -m freetoken.models.ernie55.pair_server --model DIR --port 1919 --slots 1800 --ctx 32768
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from typing import Any

THREADS = os.environ.get("FREETOKEN_PARITY_THREADS", "8")
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = THREADS

import torch  # noqa: E402

from .pair import PairRing, resume_chunks  # noqa: E402
from .sampling import BOS_ID, should_stop  # noqa: E402
from .chat import ContentStream, IncrementalText, normalise_messages, parse_tool_calls  # noqa: E402
from .tokenizer import load_tokenizer, render_chat  # noqa: E402

# at import, so the two spawned halves (which re-import this module) get the same pinned pools as the parent
torch.set_num_threads(int(THREADS))

MODEL_NAME = "ERNIE-5.5-Flash-Preview-Q3_K_M"

# A request that continues a conversation a session slot still holds prefills only what is new
# (FREETOKEN_ERNIE_PREFIX_CACHE=0: every request prefills from position 0, the A/B arm).
PREFIX_CACHE = os.environ.get("FREETOKEN_ERNIE_PREFIX_CACHE", "1") != "0"
# below this many reusable tokens a fresh prefill is as fast, and a captured step needs a full window behind it
MIN_RESUME = 256
# The resume points a session slot keeps (FREETOKEN_ERNIE_SNAPSHOTS, default 6; 1 = the prompt's end only): a snapshot
# of the caches' rings at the end of a prefill chunk, in host RAM (~12 MiB a card each). A prompt that departs from what
# the slot holds BEFORE the previous prompt's end -- its last message edited, another question on the same document --
# then resumes at the nearest one before the change instead of position 0. Which are kept: see ``thin``.
SNAPSHOTS = max(1, int(os.environ.get("FREETOKEN_ERNIE_SNAPSHOTS", "6") or 6))
# A conversation whose slot goes to another prompt is read again from position 0 when it comes back (a fourth
# requester on three slots, a side request between two turns). FREETOKEN_ERNIE_PARK_TOKENS=N keeps such conversations
# in host RAM instead, up to N tokens in all (the oldest go first; 8.5 KiB a token: 2.1 GiB for 262,144), and one
# that comes back is copied into a slot and resumes where it was. 0 (default): off. Conversations shorter than
# PARK_MIN tokens beyond what the newcomer shares with them are not worth the copy.
PARK_TOKENS = max(0, int(os.environ.get("FREETOKEN_ERNIE_PARK_TOKENS", "0") or 0))
PARK_MIN = 4096


# While one request decodes, card 0 idles half of every token (card 1 holds the token's second half) and cannot start
# the next token: it does not know it. FREETOKEN_ERNIE_SPECULATE=1 lets it start on a GUESS -- the token that followed
# the longest suffix of the context the last time that suffix occurred (`Drafter`), free and right about half the time
# on code -- and card 1 runs its half of that step only if the guess was the token. A right guess makes the token's
# period one card's time instead of two; a wrong one costs the ~2 ms card 0 was still busy. The arithmetic of the
# tokens kept is the unspeculated one. Only with one request in flight: two requests already keep both cards busy.
SPECULATE = os.environ.get("FREETOKEN_ERNIE_SPECULATE", "1") != "0"
# a probe: "wrong" speculates on every token and spoils every other guess, to check that a dropped step leaves no trace
SPECULATE_PROBE = os.environ.get("FREETOKEN_ERNIE_SPECULATE", "1") == "wrong"
# Two cards at work at once are each slower (they share the RAM's bandwidth for the CPU pool's routes, and the host
# bookkeeping is then on the token's path): measured, a right guess makes a token ~28 ms instead of 41 and a wrong one
# ~47. So a request only speculates while its guesses are landing: every token scores its guess (launched or not) in a
# moving average, and steps are launched on guesses between these two marks.
SPECULATE_ON, SPECULATE_OFF, SPECULATE_DECAY = 0.62, 0.48, 0.9


# A prefill is fed to the ring a few chunks ahead instead of all at once, and while another request decodes it is fed
# in bursts with a pause after each: the ring serves its queue in order, so a prompt queued whole kept every decoding
# request waiting for its end (measured: a request whose own 261k-token prefill was done got no token for the 26 min
# the two prompts behind it took). FREETOKEN_ERNIE_DECODE_SHARE is the share of the time the decoding requests get
# while a prefill runs (default 0.25; 0 = the prompt queued whole, as before). Scheduling only: no arithmetic.
DECODE_SHARE = min(max(float(os.environ.get("FREETOKEN_ERNIE_DECODE_SHARE", "0.25") or 0), 0.0), 0.9)


class PrefillFeed:
    """Which prefill chunk goes to the ring next, and when. ``add`` queues a prompt, ``ack`` counts a chunk that is
    through both cards, ``next(now, decoding)`` answers the chunk to send or None.

    Nothing decodes: ``depth`` chunks are kept in flight, so card 0 always has its next chunk queued while card 1
    works on the one before (the pipelining), and what waits is bounded (a chunk's handoff is 134 MB). A request
    decodes: ``BURST`` chunks, then nothing until they are through both cards and the decoding requests have had the
    cards to themselves for ``share`` of the cycle (between 1 and 20 s), then the next burst. Of several prompts the one
    with the least left to read goes first: a short turn does not wait for a long prompt's end. And a prompt that is
    ONE chunk (a conversation's next turn, a short request) does not wait for the pause either: it is queued at once,
    behind the chunks in flight -- the pause is there to let requests decode, and this one is about to."""

    BURST = 2

    def __init__(self, chunk: int, *, depth: int = 3, share: float = DECODE_SHARE) -> None:
        from collections import deque

        self.chunk, self.depth, self.share = int(chunk), int(depth), float(share)
        self.jobs: deque = deque()  # [slot, ids, the chunks left, restore before the first one, one chunk in all]
        self.sent = self.acked = 0
        self.mode = "free"  # free | burst | drain | decode
        self.burst_sent, self.burst_at, self.until = 0, 0.0, 0.0

    def add(self, slot: int, ids: list[int], start: int = 0, restore: bool = False) -> None:
        chunks = resume_chunks(start, len(ids), self.chunk)
        self.jobs.append([slot, ids, chunks, restore, len(chunks) == 1])

    def ack(self) -> None:
        self.acked = min(self.acked + 1, self.sent)

    def clear(self) -> None:
        self.jobs.clear()
        self.sent = self.acked = 0
        self.mode = "free"

    def next(self, now: float, decoding: bool):
        """``(slot, ids, lo, hi, restore)`` for the chunk to queue now, or None."""
        if not self.jobs:
            self.mode = "free"
            return None
        if self.share <= 0.0:  # the prompt whole, as before
            return self._take()
        if not decoding:
            self.mode = "free"
        elif self.mode == "free":
            self.mode, self.burst_sent, self.burst_at = "burst", 0, now
        if self.mode == "burst" and self.burst_sent >= self.BURST:
            self.mode = "drain"
        if self.mode == "drain":
            if self.sent > self.acked:
                return self._short()
            pause = (now - self.burst_at) * self.share / (1.0 - self.share)
            self.mode, self.until = "decode", now + min(max(pause, 1.0), 20.0)
        if self.mode == "decode":
            if now < self.until:
                return self._short()
            self.mode, self.burst_sent, self.burst_at = "burst", 0, now
        if self.sent - self.acked >= self.depth:
            return None
        if self.mode == "burst":
            self.burst_sent += 1
        return self._take()

    def _short(self):
        """During a burst's drain or the decode's pause: a one-chunk prompt's chunk, or None."""
        job = next((job for job in self.jobs if job[4]), None)
        if job is None or self.sent - self.acked >= self.depth:
            return None
        return self._take(job)

    def _take(self, job=None):
        # the prompt with the least left to read first (the earliest on a tie): a turn's 2k new tokens waited 418 s
        # behind two long prompts read in arrival order. A session's own chunks stay in order, and each session has
        # its caches, so a long read gives way between two of its chunks at no cost.
        if job is None:
            job = min(self.jobs, key=lambda j: len(j[2]))
        slot, ids, chunks, restore = job[:4]
        lo, hi = chunks.pop(0)
        job[3] = False
        if not chunks:
            self.jobs.remove(job)
        self.sent += 1
        return slot, ids, lo, hi, restore


class Drafter:
    """The next token by lookup: the one that followed the longest suffix of the context (up to ``ORDER`` tokens) at
    that suffix's last earlier occurrence. ``extend`` feeds tokens; ``guess`` answers for what was fed, or None."""

    ORDER = 6
    WINDOW = 65536  # the most recent tokens indexed at the start: a 250k-token prompt must not cost seconds here
    _MULT, _MASK = 1_000_003, (1 << 61) - 1

    def __init__(self, ids: list[int] | None = None) -> None:
        self.ctx: list[int] = []
        self.after: dict[int, int] = {}
        if ids:
            self.extend(ids[-self.WINDOW:])

    def _keys(self, end: int) -> list[int]:
        """One key a suffix length for the suffixes of ``ctx[:end]``, shortest first (a hash: a collision is a wrong
        guess, nothing more)."""
        keys, h = [], 0
        for n in range(1, min(self.ORDER, end) + 1):
            h = (h * self._MULT + self.ctx[end - n] + 1) & self._MASK
            keys.append((h << 3) | n)
        return keys

    def extend(self, tokens: list[int]) -> None:
        for token in tokens:
            end = len(self.ctx)
            for key in self._keys(end):  # every suffix that ends just before this token is now followed by it
                self.after[key] = token
            self.ctx.append(int(token))

    def guess(self) -> int | None:
        for key in reversed(self._keys(len(self.ctx))):  # the longest suffix seen before wins
            token = self.after.get(key)
            if token is not None:
                return token
        return None


def common_prefix(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def thin(positions, keep: int) -> list[int]:
    """The ``keep`` snapshot positions worth holding among ``positions``: the last one always (the prompt's end so far),
    and the others spread so that the gaps grow with the distance from it -- the one dropped is the one whose loss
    lengthens a resume the least relative to what is read after it anyway: each gap comes out twice the next one (six
    snapshots of a 262k prompt: its end, then 4k, 8k, 16k, 32k and 64k before it). A change near the end of a long
    prompt, the common one, costs a chunk; anywhere, a few times what follows the change."""
    out = sorted(set(int(p) for p in positions))
    while len(out) > max(1, keep):
        end = out[-1]

        def cost(i: int) -> float:
            before = out[i - 1] if i else 0
            return (out[i + 1] - before) / (end - before)

        del out[min(range(len(out) - 1), key=cost)]
    return out


def plan_snapshots(held, chunks: list[tuple[int, int]], keep: int = SNAPSHOTS) -> dict[int, tuple[int, ...]]:
    """For each chunk of a prefill (by its end), the snapshot positions the halves hold once it is through: ``held``
    (the slot's snapshots the prompt still shares) and the chunks' ends so far, thinned to ``keep``."""
    plan, current = {}, list(held)
    for _, hi in chunks:
        current = thin(current + [hi], keep)
        plan[hi] = tuple(current)
    return plan


def plan_resume(kept: list[int], snap_at, ids: list[int], spoiled: bool = False) -> tuple[int, int]:
    """``(start, restore)`` for a prompt ``ids`` on a slot whose caches hold the tokens ``kept``, with snapshots of the
    caches at the positions ``snap_at`` (one position or several; 0 or none = no snapshot). ``restore`` is the snapshot to
    go back to first, or False.

    The caches cannot be rewound to an arbitrary position (a layer's window ring holds its last 128 rows only), so
    the resume points are: the end of what is held, when the prompt continues ALL of it (the client sent the
    previous answer back token for token), and the last snapshot the prompt still shares, when it departs earlier
    (an answer re-tokenized differently, an edited turn). One token must be left to run -- the first sampled
    token comes from the last prompt token's row -- so a prompt that ends exactly at a resume point starts one token
    before it: that token's rows are written again with the values they already hold.

    ``spoiled``: the slot's last request ended with a speculative step in flight, which wrote the row AFTER the last
    held token on card 0 -- over the ring's oldest row. A resume at the end of what is held rewrites that row and never
    reads the lost one; a resume one token before it would read it, so that case goes to the snapshot or starts over."""
    shared = common_prefix(kept, ids)
    if shared == len(kept) and shared >= MIN_RESUME and not (spoiled and len(ids) <= shared):
        return min(shared, len(ids) - 1), False
    snaps = [snap_at] if isinstance(snap_at, int) else snap_at
    best = max((int(p) for p in snaps if MIN_RESUME <= p <= shared), default=0)
    if best:
        return min(best, len(ids) - 1), best
    return 0, False


def choose_slot(free: list[int], ids: list[int], kept: dict, snap_at: dict, used_at: dict,
                reuse: bool = True, spoiled: dict | None = None) -> tuple[int, int, bool]:
    """``(slot, start, restore)`` for a new prompt among the free slots: the one that holds the most of it, and when
    none holds any, the one used the longest ago.

    Least recently used is the rule that never starves a live conversation: one conversation with side requests
    around it keeps its slot, and two live conversations keep theirs whatever dead one sits beside them. Its bounded
    worst case, measured: with two live conversations a third request pushes one out, which comes back and pushes the
    other out (two prefills). Two cleverer rules were tried and each starved live conversations outright: the shortest
    conversation first (an old long request kept its slot while two live ones fought over the other), and
    single-request conversations first (the same, with an old two-request conversation)."""
    best = None
    for slot in free:
        start, restore = (plan_resume(kept[slot], snap_at[slot], ids, bool((spoiled or {}).get(slot)))
                          if reuse else (0, False))
        key = (start, -used_at[slot])
        if best is None or key > best[0]:
            best = (key, slot, start, restore)
    return best[1], best[2], best[3]


def choose_parked(parked: dict, ids: list[int], start: int) -> int | None:
    """The parked conversation worth bringing back for the prompt ``ids``, when the best free slot resumes it at
    ``start``: the one that resumes it the furthest, if that is at least ``PARK_MIN`` tokens further. None otherwise."""
    best, best_start = None, start + PARK_MIN - 1
    for key, held in parked.items():
        resumed = plan_resume(held["kept"], held["snaps"], ids, held["spoiled"])[0]
        if resumed > best_start:
            best, best_start = key, resumed
    return best


def make_room(parked: dict, tokens: int, budget: int) -> list[int] | None:
    """The parked conversations to forget (oldest first) so that ``tokens`` more fit in ``budget``; None when they
    cannot (a conversation longer than the budget is not parked)."""
    if tokens > budget:
        return None
    gone, total = [], sum(len(held["kept"]) for held in parked.values())
    for key in sorted(parked, key=lambda k: parked[k]["used_at"]):
        if total + tokens <= budget:
            break
        gone.append(key)
        total -= len(parked[key]["kept"])
    return gone


class RequestLog:
    """The finished requests, as the engine's server keeps them for ``/v1/requests``: a ring read forward from a cursor
    (a launcher's monitor pages through it), and the totals ``/v1/stats`` reports."""

    def __init__(self, capacity: int = 512) -> None:
        from collections import deque

        self._ring: deque = deque(maxlen=capacity)
        self._next = 0  # the all-time count: a cursor survives the ring's eviction
        self._lock = threading.Lock()
        self.completed = self.prompt_tokens = self.completion_tokens = 0

    def add(self, record: dict) -> None:
        with self._lock:
            self._ring.append((self._next, record))
            self._next += 1
            self.completed += 1
            self.prompt_tokens += int(record.get("prompt_tokens") or 0)
            self.completion_tokens += int(record.get("completion_tokens") or 0)

    def since(self, cursor: int, limit: int) -> tuple[list[dict], int]:
        """The records from ``cursor`` on (at most ``limit``) and the cursor to ask with next."""
        with self._lock:
            matched = [(index, record) for index, record in self._ring if index >= cursor]
            if len(matched) > limit:
                return [record for _, record in matched[:limit]], matched[limit - 1][0] + 1
            return [record for _, record in matched], self._next

    def summary(self) -> dict:
        with self._lock:
            durations = sorted(int(record["duration_ms"]) for _, record in self._ring)
            firsts = [int(record["ttft_ms"]) for _, record in self._ring if record.get("ttft_ms") is not None]
            p95 = durations[max(0, -(-95 * len(durations) // 100) - 1)] if durations else 0
            return {"completed": self.completed, "p95_ms": p95,
                    "ttft_mean_ms": int(sum(firsts) / len(firsts)) if firsts else 0,
                    "prompt_tokens_total": self.prompt_tokens, "completion_tokens_total": self.completion_tokens}


class Session:
    """One HTTP request: its ids, the tokens produced, and the slot it occupies in the ring."""

    def __init__(self, engine: "Engine", ids: list[int], max_tokens: int, temperature: float, top_p: float,
                 top_k: int, seed: int | None, slot: int) -> None:
        self.engine = engine
        self.ids = ids
        self.max_tokens = max_tokens
        self.temperature, self.top_p, self.top_k, self.seed = temperature, top_p, top_k, seed
        self.slot = slot
        self.tokens: list[int] = []
        self.done = False
        self.stopped = False
        self.abandoned = False  # the client of a stream went away: the next token ends the request
        self.error: BaseException | None = None
        self.in_flight = False
        self.prefill_ms: float | None = None
        self.prefill_tier: list[dict] | None = None
        self.step_ms: list[float] = []
        self.phase = "prefill"
        self.sent_at = time.perf_counter()
        self.started = time.perf_counter()
        self.first_at: float | None = None  # when the first token came back (the prefill's end)
        self.cond = threading.Condition()
        self.cached = 0  # the prompt tokens the slot already held (the prefill started there)
        # the speculative step in flight (`{"id", "pos", "token"}`), the lookup that guesses, and its score
        self.spec: dict | None = None
        self.drafter: Drafter | None = None
        self.fed = 0
        self.guesses = 0
        self.right = 0
        self.guess: tuple[int, int] | None = None  # (pos, token) guessed for the next token, launched or not
        self.landing = 0.0  # the moving share of right guesses
        self.engaged = False

    def finish_reason(self) -> str:
        """``stop`` when the model ended the turn, ``length`` when ``max_tokens`` did (the API's two reasons)."""
        return "stop" if self.stopped else "length"

    def _deliver(self, token: int) -> None:
        elapsed = (time.perf_counter() - self.sent_at) * 1e3
        if self.phase == "prefill" and self.engine.stats:
            # the prefill's tier counters, read before the first step runs: the decode's are the difference at the end
            try:
                self.prefill_tier = self.engine.ring.stats()
            except Exception as exc:
                self.prefill_tier = {"error": str(exc)}
        with self.cond:
            if self.phase == "prefill":
                self.prefill_ms = elapsed
                self.first_at = time.perf_counter()
                self.phase = "step"
            else:
                self.step_ms.append(elapsed)
            self.tokens.append(token)
            self.in_flight = False
            self.stopped = should_stop(token)
            self.done = self.stopped or self.abandoned or len(self.tokens) >= self.max_tokens
            self.cond.notify_all()

    def wait_tokens(self, seen: int) -> list[int]:
        with self.cond:
            while len(self.tokens) <= seen and not self.done and self.error is None:
                self.cond.wait()
            if self.error is not None:
                raise self.error
            return list(self.tokens)


class Engine:
    """The ring, the tokenizer and the scheduler: one thread drives the model, the handlers only wait."""

    def __init__(self, model: str, *, port: int = 1919, host: str = "0.0.0.0", slots: int = 1800, ctx: int = 32768,
                 parallel: int = 2, stats: bool = False, served_name: str | None = None,
                 chunk: int = 1024, phases: bool = False, default_temperature: float = 0.0) -> None:
        self.n = parallel
        self.ctx = ctx
        self.default_temperature = default_temperature  # a request that names no temperature takes this one
        self.stats = stats
        self.model_name = served_name or MODEL_NAME
        self.tokenizer = load_tokenizer(model)
        self.ring = PairRing(model, slots=slots, ctx=ctx, requests=parallel, chunk=chunk, phases=phases, acks=True)
        self.feed = PrefillFeed(self.ring.chunk)
        self.lock = threading.Lock()
        self.free = list(range(self.n))
        self.active: dict[int, Session] = {}
        self.pending: list[Session] = []
        # what each slot's caches hold between requests: the tokens run through them, and where their snapshot is
        self.kept: dict[int, list[int]] = {slot: [] for slot in range(self.n)}
        self.snap_at: dict[int, list[int]] = {slot: [] for slot in range(self.n)}
        self.snap_plan: dict[int, dict] = {slot: {} for slot in range(self.n)}  # a prefill's snapshots, by chunk end
        self.used_at: dict[int, float] = {slot: 0.0 for slot in range(self.n)}
        # a slot whose last request ended with a speculative step in flight (see `plan_resume`)
        self.spoiled: dict[int, bool] = {slot: False for slot in range(self.n)}
        # the conversations that lost their slot and wait in host RAM (FREETOKEN_ERNIE_PARK_TOKENS): by key,
        # {"kept", "snaps", "spoiled", "used_at"} as the slot had them
        self.parked: dict[int, dict] = {}
        self.park_id = 0
        self.unparked = 0
        self.spec_id = 0
        self.requests = 0
        # what a launcher's monitor reads: the finished requests, and the engine's two log lines (see `_report`)
        self.log = RequestLog()
        self.ready_at = time.monotonic()
        self.decoded = 0  # tokens produced by decode steps, all requests
        self._reported = (time.monotonic(), 0)
        self.decode_tps = 0.0
        self.host, self.port = host, port
        self.scheduler = threading.Thread(target=self._run, daemon=True, name="pair-scheduler")
        self.scheduler.start()

    # ---- the parent's two threads: feed the driver, drain the follower
    def _report(self) -> None:
        """Every 2 s, the lines the engine's scheduler logs and a monitor reads off ``docker logs``: what is decoding
        (requests at once, tokens in context, tokens a second) and what is prefilling. A prefill in progress is a
        ``#new-seq: 0`` line -- the line that counts a request's prefilled tokens is written once, when its first token
        comes back (`_run`), which is where a reader matches it to the request."""
        now = time.monotonic()
        at, seen = self._reported
        if now - at < 2.0:
            return
        self._reported = (now, self.decoded)
        self.decode_tps = (self.decoded - seen) / (now - at)
        with self.lock:
            sessions, queue = list(self.active.values()), len(self.pending)
        decoding = [s for s in sessions if s.phase == "step" and not s.done]
        if decoding and self.decoded > seen:
            print(f"[rank=0] Decode batch, #running-req: {len(decoding)}, "
                  f"#token: {sum(len(s.ids) + len(s.tokens) for s in decoding)}, "
                  f"gen throughput (token/s): {self.decode_tps:.2f}, #queue-req: {queue}", flush=True)
        for session in sessions:
            if session.phase == "prefill":
                print(f"[rank=0] Prefill batch, #new-seq: 0, #new-token: {len(session.ids) - session.cached}, "
                      f"#cached-token: {session.cached}, #running-req: {len(sessions)}, #queue-req: {queue}",
                      flush=True)

    def record(self, session: Session, path: str, stream: bool, status: int = 200, error: str | None = None) -> None:
        """A finished request into the log (the engine's record: the time is the END, the durations in ms)."""
        now = time.perf_counter()
        self.log.add({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "method": "POST", "path": path, "status": status,
            "model": self.model_name, "duration_ms": int((now - session.started) * 1e3),
            "ttft_ms": None if session.first_at is None else int((session.first_at - session.started) * 1e3),
            "prompt_tokens": len(session.ids), "completion_tokens": len(session.tokens), "stream": stream,
            "error": error})

    def stats_doc(self) -> dict:
        """``/v1/stats`` in the engine's shape, with what this server knows (no page pools: those are null)."""
        with self.lock:
            active = len(self.active) + len(self.pending)
        return {"model": {"id": self.model_name, "ctx": self.ctx}, "uptime_s": int(time.monotonic() - self.ready_at),
                "kv": None, "mamba": None, "swa": None, "gpus": [],
                "throughput": {"decode_tps": round(self.decode_tps, 1), "prefill_tps": 0.0},
                "requests": {"active": active, **self.log.summary()}}

    def _run(self) -> None:
        while True:
            self._report()
            with self.lock:
                for session in list(self.pending):
                    if self.free:
                        slot, start, restore = choose_slot(self.free, session.ids, self.kept, self.snap_at,
                                                           self.used_at, PREFIX_CACHE, self.spoiled)
                        if PARK_TOKENS and PREFIX_CACHE:
                            slot, start, restore = self._swap_parked(session.ids, slot, start, restore)
                        self.free.remove(slot)
                        session.slot = slot
                        session.cached = start
                        # the snapshots the prompt still shares stay, its chunks' ends join them (``plan_snapshots``)
                        shared = common_prefix(self.kept[slot], session.ids) if PREFIX_CACHE else 0
                        plan = plan_snapshots([p for p in self.snap_at[slot] if p <= shared],
                                              resume_chunks(start, len(session.ids), self.ring.chunk))
                        self.snap_plan[slot] = plan
                        # in flight: nothing to resume
                        self.kept[slot], self.snap_at[slot] = [], list(plan[len(session.ids)])
                        self.spoiled[slot] = False
                        self.active[session.slot] = session
                        self.pending.remove(session)
                        session.in_flight = True
                        session.phase = "prefill"
                        session.sent_at = time.perf_counter()
                        self.ring.params(session.slot, session.temperature, session.top_k, session.top_p, session.seed)
                        # the prefill goes in the ring's chunks, a few ahead (`PrefillFeed`)
                        self.feed.add(session.slot, session.ids, start, restore)
                decoding = any(s.phase == "step" and not s.done for s in self.active.values())
                while True:
                    chunk = self.feed.next(time.monotonic(), decoding)
                    if chunk is None:
                        break
                    slot, ids, lo, hi, restore = chunk
                    self.ring.prefill_chunk(slot, ids, lo, hi, restore=restore, snaps=self.snap_plan[slot].get(hi))
                steps = [(s, time.perf_counter()) for s in self.active.values() if not s.in_flight and not s.done]
                for session, _ in steps:
                    token = session.tokens[-1]
                    pos = len(session.ids) + len(session.tokens) - 1
                    session.in_flight = True
                    session.phase = "step"
                    session.sent_at = time.perf_counter()
                    if session.guess is not None:  # score the guess made for this token, whether a step rode on it
                        landed = session.guess == (pos, token)
                        session.landing = SPECULATE_DECAY * session.landing + (1.0 - SPECULATE_DECAY) * landed
                        session.guess = None
                    spec, session.spec = session.spec, None
                    if spec is not None and spec["pos"] == pos and spec["token"] == token:
                        # the guess was the token: its step is already past card 0, card 1 takes it from here
                        session.right += 1
                        self.ring.verdict(session.slot, spec["id"], True)
                    else:
                        if spec is not None:
                            self.ring.verdict(session.slot, spec["id"], False)
                        self.ring.to_driver.put(("step", session.slot, pos, 1, token))
                    self._speculate(session, pos + 1)
            try:
                slot, token = self.ring.reply(timeout=0.2)
            except Exception:
                if not self.ring.alive():
                    with self.lock:
                        for slot in fail_sessions(self.active, self.pending, RuntimeError("a pair half died")):
                            self.free.append(slot)
                        self.parked.clear()
                        self.feed.clear()
                continue
            if token is None:  # a prefill chunk is through both cards
                self.feed.ack()
                continue
            with self.lock:
                session = self.active.get(slot)
            if session is None:
                continue
            first = session.phase == "prefill"
            if first:  # the prompt's last chunk answers with its token
                self.feed.ack()
            session._deliver(token)
            if first:  # the engine's line for a prefill, written as it ends: new tokens + cached = the prompt
                print(f"[rank=0] Prefill batch, #new-seq: 1, #new-token: {len(session.ids) - session.cached}, "
                      f"#cached-token: {session.cached}, #running-req: {len(self.active)}, "
                      f"#queue-req: {len(self.pending)}", flush=True)
                self._reported = (time.monotonic(), self.decoded)  # the decode's rate is counted from here
            else:
                self.decoded += 1
            if session.done:
                if session.spec is not None:  # a guess past the end of the answer
                    self.ring.verdict(slot, session.spec["id"], False)
                    session.spec = None
                    self.spoiled[slot] = True
                with self.lock:
                    self.active.pop(slot, None)
                    # the caches hold the prompt and every sampled token that was fed back (all but the last)
                    self.kept[slot] = session.ids + session.tokens[:-1]
                    self.used_at[slot] = time.monotonic()
                    self.free.append(slot)

    def _swap_parked(self, ids: list[int], slot: int, start: int, restore) -> tuple[int, int, int]:
        """``(slot, start, restore)`` once the parked conversations had their say (called with the lock). The prompt
        continues a parked conversation: it comes back into the free slot used the longest ago. And what the chosen
        slot holds beyond what the prompt shares with it is parked first, when it is long enough to be worth it."""
        key = choose_parked(self.parked, ids, start)
        whole = False
        if key is not None:
            slot = min(self.free, key=lambda s: self.used_at[s])
            # the prompt continues ALL of the parked conversation: the slot will hold it and more, the copy goes. A
            # prompt that only shares its beginning (another question on the same document) leaves it where it is.
            whole = common_prefix(self.parked[key]["kept"], ids) == len(self.parked[key]["kept"])
        beyond = len(self.kept[slot]) - (0 if key is not None else common_prefix(self.kept[slot], ids))
        if beyond >= PARK_MIN:
            others = {k: v for k, v in self.parked.items() if k != key}
            staying = 0 if key is None or whole else len(self.parked[key]["kept"])
            gone = make_room(others, len(self.kept[slot]) + staying, PARK_TOKENS)
            if gone is not None:
                for old in gone:
                    self.ring.unpark(None, old)
                    del self.parked[old]
                self.park_id += 1
                self.ring.park(slot, self.park_id, len(self.kept[slot]))
                self.parked[self.park_id] = {"kept": self.kept[slot], "snaps": list(self.snap_at[slot]),
                                             "spoiled": self.spoiled[slot], "used_at": self.used_at[slot]}
                print(f"[park] slot {slot}: {len(self.kept[slot])} tokens to RAM ({len(self.parked)} parked, "
                      f"{sum(len(v['kept']) for v in self.parked.values())} tokens)", flush=True)
        if key is None:
            return slot, start, restore
        held = self.parked[key]
        self.ring.unpark(slot, key, keep=not whole)
        if whole:
            del self.parked[key]
        self.unparked += 1
        self.kept[slot], self.snap_at[slot], self.spoiled[slot] = held["kept"], list(held["snaps"]), held["spoiled"]
        start, restore = plan_resume(held["kept"], held["snaps"], ids, held["spoiled"])
        print(f"[park] slot {slot}: {len(held['kept'])} tokens {'back' if whole else 'copied'} from RAM, the prompt "
              f"resumes at {start}", flush=True)
        return slot, start, restore

    def _speculate(self, session: Session, pos: int) -> None:
        """Start the step at ``pos`` on card 0 with a guessed token, behind the step just sent (called with the lock)."""
        if not SPECULATE:
            return
        if len(self.active) != 1 or self.pending:
            return  # two requests keep both cards busy: nothing to guess for, and the lookup's build would hold the lock
        if session.drafter is None:
            session.drafter = Drafter(session.ids)
        session.drafter.extend(session.tokens[session.fed:])
        session.fed = len(session.tokens)
        guess = session.drafter.guess()
        if SPECULATE_PROBE:
            guess = (session.tokens[-1] if guess is None else guess) ^ (pos % 2)  # the low bit: stays a token id
            session.landing = 1.0
        if guess is None:
            session.landing *= SPECULATE_DECAY  # nothing to guess from counts against the streak
            session.engaged = session.engaged and session.landing >= SPECULATE_OFF
            return
        session.guess = (pos, int(guess))
        session.engaged = session.landing >= (SPECULATE_OFF if session.engaged else SPECULATE_ON)
        if not session.engaged or should_stop(guess):
            return
        if len(session.tokens) + 2 > session.max_tokens or pos + 1 >= self.ctx:
            return  # the step after this one would produce nothing the request asked for
        self.spec_id += 1
        session.spec = {"id": self.spec_id, "pos": pos, "token": int(guess)}
        session.guesses += 1
        self.ring.speculate(session.slot, int(guess), pos, self.spec_id)

    def run(self, ids: list[int], max_tokens: int, temperature: float, top_p: float, top_k: int,
            seed: int | None = None) -> Session:
        session = Session(self, ids, max_tokens, temperature, top_p, top_k, seed, slot=-1)
        with self.lock:
            self.pending.append(session)
            self.requests += 1
        return session

    def tokenize(self, text: str, *, bos: bool = True) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        return ([BOS_ID] + ids) if bos else ids

    def stop(self) -> None:
        self.ring.stop()


def make_handler(engine: Engine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _json(self, payload, status=200):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _chunk(self, data: bytes):
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                return self._json({"status": "ok", "model": engine.model_name, "parallel": engine.n,
                                   "requests": engine.requests, "ctx": engine.ctx})
            route = urlsplit(self.path)
            if route.path.rstrip("/") == "/v1/stats":
                return self._json(engine.stats_doc())
            if route.path.rstrip("/") == "/v1/requests":
                query = parse_qs(route.query)
                since = int((query.get("since") or ["0"])[0] or 0)
                limit = max(1, min(int((query.get("limit") or ["100"])[0] or 100), 512))
                entries, cursor = engine.log.since(since, limit)
                return self._json({"entries": entries, "next_cursor": cursor})
            if self.path.rstrip("/") == "/v1/models":
                return self._json({"object": "list", "data": [{"id": engine.model_name, "object": "model",
                                                               "owned_by": "freetoken", "ctx": engine.ctx}]})
            return self._json({"error": "not found"}, 404)

        def _stream_chat(self, session, req, ids, tools) -> None:
            """The answer as chat chunks: the role, the content as it comes (held back from a tool call's tag on), the
            tool calls in one chunk once the answer is whole, the finish reason, and the usage when it was asked for."""
            ident, created = f"chatcmpl-{engine.requests}", int(time.time())

            def chunk(delta=None, finish=None, usage=None):
                payload = {"id": ident, "object": "chat.completion.chunk", "created": created,
                           "model": engine.model_name,
                           "choices": [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]}
                if usage is not None:
                    payload["usage"] = usage
                self._chunk(b"data: " + json.dumps(payload).encode() + b"\n\n")

            try:
                chunk({"role": "assistant", "content": ""})
                text, content, seen = IncrementalText(engine.tokenizer.decode), ContentStream(), 0
                while True:
                    done = session.done  # read BEFORE the tokens: once it is set the list below is the whole answer
                    tokens = session.wait_tokens(seen)
                    seen = len(tokens)
                    piece = content.feed(text.push(tokens))
                    if piece:
                        chunk({"content": piece})
                    if done:
                        break
                whole = engine.tokenizer.decode(tokens)
                rest, calls = parse_tool_calls(whole, tools)
                if not calls:  # what was held back was not a call after all
                    piece = content.feed(whole, final=True)
                    if piece:
                        chunk({"content": piece})
                else:
                    chunk({"tool_calls": [dict(call, index=index) for index, call in enumerate(calls)]})
                chunk({}, "tool_calls" if calls else session.finish_reason())
                if (req.get("stream_options") or {}).get("include_usage"):
                    chunk(usage={"prompt_tokens": len(ids), "completion_tokens": len(tokens),
                                 "total_tokens": len(ids) + len(tokens),
                                 "prompt_tokens_details": {"cached_tokens": session.cached}})
                self._chunk(b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                engine.record(session, "/v1/chat/completions", True)
            except (BrokenPipeError, ConnectionResetError):
                session.abandoned = True  # nobody reads this answer any more: it ends at its next token
                engine.record(session, "/v1/chat/completions", True, 499, "the client went away")

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            try:
                req = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError as exc:
                return self._json({"error": f"bad json: {exc}"}, 400)
            path = self.path.rstrip("/")
            if path == "/v1/tokenize":
                return self._json({"ids": engine.tokenize(req.get("text", ""))})
            if path not in ("/v1/completions", "/v1/chat/completions"):
                return self._json({"error": "not found"}, 404)
            chat = path == "/v1/chat/completions"
            tools = (req.get("tools") or None) if chat else None
            if chat:
                try:
                    prompt = render_chat(normalise_messages(req.get("messages") or []), tools=tools)
                except Exception as exc:  # a message the template cannot read is the client's error, not a crash
                    return self._json({"error": f"bad messages: {exc}"}, 400)
            else:
                prompt = req.get("prompt", "")
            ids = engine.tokenize(prompt, bos=not chat)
            max_tokens = int(req.get("max_completion_tokens") or req.get("max_tokens") or (4096 if chat else 64))
            if chat and len(ids) < engine.ctx:
                # a chat client asks for its model's whole output limit at every turn: what the caches still hold
                max_tokens = max(1, min(max_tokens, engine.ctx - len(ids)))
            try:
                check_fits(len(ids), max_tokens, engine.ctx)
            except ValueError as exc:
                return self._json({"error": str(exc)}, 400)
            seed = req.get("seed")
            if engine.stats:  # zero the tier's counters before this request is admitted, so they describe it
                try:
                    engine.ring.stats(reset=True)
                except Exception as exc:  # a dead child must not take the request down
                    print(f"[tier] reset failed: {exc}", flush=True)
            temperature = req.get("temperature")
            session = engine.run(ids, max_tokens,
                                 engine.default_temperature if temperature is None else float(temperature),
                                 float(req.get("top_p") or 0.95), int(req.get("top_k") or 0),
                                 None if seed is None else int(seed))
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                if chat:
                    return self._stream_chat(session, req, ids, tools)
                seen = 0
                try:
                    while True:
                        done = session.done  # read BEFORE the tokens, or the last token could be missed
                        tokens = session.wait_tokens(seen)
                        for token in tokens[seen:]:
                            payload = json.dumps({"choices": [{"index": 0, "text": engine.tokenizer.decode([token]),
                                                               "finish_reason": None}]}).encode()
                            self._chunk(b"data: " + payload + b"\n\n")
                        seen = len(tokens)
                        if done:
                            break
                    self._chunk(b"data: " + json.dumps({"choices": [{"index": 0, "text": "",
                                                                     "finish_reason": session.finish_reason()}]}
                                                      ).encode() + b"\n\n")
                    self._chunk(b"data: [DONE]\n\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    engine.record(session, path, True)
                except (BrokenPipeError, ConnectionResetError):
                    engine.record(session, path, True, 499, "the client went away")
                    # nobody reads this answer any more: without this it decoded to max_tokens, holding its slot and
                    # making the other request a two-request one (48 ms a token instead of 41, and no speculation)
                    session.abandoned = True
                    return
                return
            tokens = session.wait_tokens(0)
            while not session.done:
                tokens = session.wait_tokens(len(tokens))
            text = engine.tokenizer.decode(tokens)
            engine.record(session, path, False)
            steps = sorted(session.step_ms)
            tier = None
            if engine.stats:
                try:
                    total = engine.ring.stats()
                    before = session.prefill_tier or []
                    tier = {"prefill": before, "total": total,
                            "decode": _tier_delta(total, before) if len(before) == len(total) else None}
                except Exception as exc:
                    tier = {"error": str(exc)}
                print(f"[tier] prompt {len(ids)} tokens, {len(tokens)} out, {session.right} of {session.guesses} guesses "
                      f"right: " + " | ".join(
                    _tier_line(t) for t in (tier.get("decode") or tier.get("total") or [])), flush=True)
            if chat:
                content, calls = parse_tool_calls(text, tools)
                message = {"role": "assistant", "content": content if content or not calls else None}
                if calls:
                    message["tool_calls"] = calls
                choice = {"index": 0, "message": message,
                          "finish_reason": "tool_calls" if calls else session.finish_reason()}
            else:
                choice = {"index": 0, "text": text, "finish_reason": session.finish_reason()}
            return self._json({
                "id": f"{'chatcmpl' if chat else 'cmpl'}-{engine.requests}",
                "object": "chat.completion" if chat else "text_completion",
                "created": int(time.time()),
                "model": engine.model_name,
                "choices": [choice],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": len(tokens),
                          "total_tokens": len(ids) + len(tokens),
                          "prompt_tokens_details": {"cached_tokens": session.cached}},
                "elapsed_s": round(time.perf_counter() - session.started, 3),
                "server": {"prefill_ms": round(session.prefill_ms or 0.0, 1),
                           "step_ms": round(steps[len(steps) // 2], 1) if steps else None,
                           "step_mean_ms": round(sum(steps) / len(steps), 1) if steps else None,
                           "guesses": session.guesses, "guessed_right": session.right,
                           "tier": tier},
            })

    return Handler


def check_fits(prompt_tokens: int, max_tokens: int, ctx: int) -> None:
    """Refuse a request the caches cannot hold, instead of letting the prefill write past them.

    The caches are allocated at ``ctx`` rows, and a write past the end is an out-of-bounds scatter on the card -- it took
    a GPU down (34,052-token prompt against ctx 32,768) rather than returning an error.
    """
    if prompt_tokens + max_tokens > ctx:
        raise ValueError(f"prompt ({prompt_tokens}) + max_tokens ({max_tokens}) exceeds the server's ctx ({ctx}): "
                         f"start it with --ctx {prompt_tokens + max_tokens} or send fewer tokens")


def fail_sessions(active: dict[int, "Session"], pending: list["Session"], error: BaseException) -> list[int]:
    """Fail every session a dead half can no longer serve, and return the slots they held.

    A half that dies (an OOM in a prefill does it) leaves the parent's reply queue silent: without this, every client
    waits forever with no error -- measured, a 4,096-token chunk OOM'd the XT and its request hung until the container
    was removed. The slots come back so a later request can use them.
    """
    for session in list(active.values()):
        session.error = error
        session.done = True
        with session.cond:
            session.cond.notify_all()
    for session in list(pending):
        session.error = error
        session.done = True
        with session.cond:
            session.cond.notify_all()
    slots = list(active)
    active.clear()
    pending.clear()
    return slots


def _tier_delta(total: list[dict], before: list[dict]) -> list[dict]:
    """``total - before``: the decode's own tier counters (the prefill's are the difference at the first token)."""
    start_of = {row.get("half"): row for row in before}
    out = []
    for after in total:
        start = start_of.get(after.get("half"), {})
        row = dict(after)
        for key in ("hits", "misses", "bytes", "fill_ms"):
            row[key] = after.get(key, 0) - start.get(key, 0)
        row["hit_rate"] = row["hits"] / max(row["hits"] + row["misses"], 1)
        out.append(row)
    return out


def _tier_line(row: dict) -> str:
    if "hit_rate" not in row:
        return f"half {row.get('half')}: {row}"
    return (f"half {row['half']} (card {row['card']}): {row['hit_rate'] * 100:.1f} % hit, {row['misses']} misses, "
            f"{row['bytes'] / 2**30:.2f} GiB copied, {row['slots_used']} slots, {row['vram_gib']:.1f} GiB VRAM "
            f"({row['free_gib']:.1f} free" + (f", peak {row['peak_gib']:.1f}, reserved {row['reserved_gib']:.1f}"
                                              if "peak_gib" in row else "") + ")")


def serve_loading(host: str, port: int, model_name: str):
    """Answer ``/health`` with ``"status": "loading"`` while the halves build (~90 s, ~170 s the first time an image
    runs), as the engine's server does: a launcher that finds nothing on the port takes the server for dead and starts
    it again -- over the load in progress. Every other path answers 503. Returns ``(server, thread)``: ``serve`` hands
    the same listening socket to the real handler, so the port never goes silent between the two."""

    class Loading(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _answer(self):
            health = self.path.rstrip("/") == "/health"
            body = json.dumps({"status": "loading", "model": model_name} if health else
                              {"error": "the model is loading"}).encode()
            if not health:  # a request's body must be read, or the connection's next request starts inside it
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(200 if health else 503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _answer

    server = ThreadingHTTPServer((host, port), Loading)
    thread = threading.Thread(target=server.serve_forever, daemon=True, name="pair-http")
    thread.start()
    return server, thread


def serve(engine: Engine, *, host: str | None = None, port: int | None = None, loading=None) -> None:
    """Serve until interrupted (``serve.sh`` execs into this through ``main``). ``loading`` is ``serve_loading``'s
    server, already listening: its next connection gets the real handler."""
    try:
        if loading is None:
            ThreadingHTTPServer((host or engine.host, port or engine.port), make_handler(engine)).serve_forever()
        else:
            server, thread = loading
            server.RequestHandlerClass = make_handler(engine)
            while thread.is_alive():
                thread.join(timeout=1.0)
    finally:
        engine.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve ERNIE 5.5 Flash on the two-card layer split (a process a card).")
    parser.add_argument("--model", required=True, help="the checkpoint directory (or its first GGUF shard)")
    parser.add_argument("--port", type=int, default=1919)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--slots", type=lambda s: [int(x) for x in str(s).split(",")] if "," in str(s) else int(s), default=1800, help="expert slots a card (S3: ~2,200 fits at 32k, ~1,900 at 262k)")
    parser.add_argument("--parallel", type=int, default=2, help="session slots (a cache set and a capture set each)")
    parser.add_argument("--ctx", type=int, default=32768, help="cache rows per session; must cover prompt + completion")
    parser.add_argument("--served-name", default=MODEL_NAME, help="the model id the API reports")
    parser.add_argument("--chunk", type=int, default=1024,
                        help="prefill chunk in tokens (a 128 multiple): a bigger one amortises each expert fill over more "
                             "rows (S3: 256 -> 1,024 is 2.3x the prefill rate); 2,048 needs ~1,800 slots of headroom")
    parser.add_argument("--phases", action="store_true",
                        help="report a step's phases (CUDA events: replays, selects, eager, head) -- a census, ~170 events a step")
    parser.add_argument("--default-temperature", type=float, default=0.0,
                        help="the temperature of a request that names none (0 is greedy)")
    parser.add_argument("--stats", action="store_true",
                        help="report each half's tier counters and VRAM per request (S3's slot question)")
    cli = parser.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    loading = serve_loading(cli.host, cli.port, cli.served_name)
    engine = Engine(cli.model, port=cli.port, host=cli.host, slots=cli.slots, ctx=cli.ctx, parallel=cli.parallel,
                    stats=cli.stats, served_name=cli.served_name, chunk=cli.chunk, phases=cli.phases,
                    default_temperature=cli.default_temperature)
    print(f"pair server: two processes (layers {engine.ring.ranges[0][0]}-{engine.ring.ranges[0][1] - 1} / "
          f"{engine.ring.ranges[1][0]}-{engine.ring.ranges[1][1] - 1}), {cli.slots} slots a card, {cli.parallel} "
          f"sessions, ctx {cli.ctx}, listening on {cli.host}:{cli.port}", flush=True)
    serve(engine, loading=loading)
    return 0


if __name__ == "__main__":
    sys.exit(main())
