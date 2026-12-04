"""ERNIE 5.5 Flash (``ernie5_5``): the pair ring's handoff codec.

The two-process pair hands a half's four streams to the next card as bytes (a torch.bfloat16 tensor has no numpy dtype)
and back. That codec is the ring's whole cross-process contract, so it is pinned here without a GPU or a checkpoint: a
round trip must be bit-exact and must recover the row count (a prefill chunk carries a row a token, a step one).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from freetoken.models.ernie55 import Ernie55Args
from freetoken.models.ernie55.pair import CHUNK, bytes_of, half_stats, tensor_of
from freetoken.models.ernie55.served_model import ExpertSlots
from freetoken.third_party.gguf.constants import GGMLQuantizationType

FIXTURES = Path(__file__).parent / "fixtures"


def test_the_handoff_codec_round_trips_a_chunk_and_a_row():
    generator = torch.Generator().manual_seed(23)
    hc, hidden = 4, 16
    chunk = torch.randn(7, hc, hidden, generator=generator).to(torch.bfloat16)
    encoded = bytes_of(chunk)
    assert len(encoded) == 7 * hc * hidden * 2, "two bytes an element, no header"
    decoded = tensor_of(encoded, torch.device("cpu"), hc, hidden)
    assert decoded.shape == (7, hc, hidden) and decoded.dtype == torch.bfloat16
    assert torch.equal(decoded, chunk), "the handoff is bit-exact"
    row = chunk[:1].contiguous()
    again = tensor_of(bytes_of(row), torch.device("cpu"), hc, hidden)
    assert again.shape == (1, hc, hidden) and torch.equal(again, row)


def test_a_chunk_handed_over_in_shared_memory_is_the_same_chunk(monkeypatch):
    """With the shared handoff a prefill chunk crosses the queue as a shared-memory tensor: the same bytes arrive."""
    import multiprocessing as mp

    from freetoken.models.ernie55 import pair

    generator = torch.Generator().manual_seed(29)
    hc, hidden = 4, 16
    chunk = torch.randn(9, hc, hidden, generator=generator).to(torch.bfloat16)
    assert isinstance(pair.chunk_of(chunk), bytes), "off: the bytes, as before"
    monkeypatch.setattr(pair, "_SHARED_HAND", True)
    handed = pair.chunk_of(chunk)
    assert torch.is_tensor(handed) and handed.is_shared() and handed.numel() == 9 * hc * hidden * 2
    queue = mp.get_context("spawn").Queue()
    queue.put(("prefill", 0, handed))
    _, _, arrived = queue.get(timeout=30)
    decoded = tensor_of(arrived, torch.device("cpu"), hc, hidden)
    assert decoded.shape == (9, hc, hidden) and decoded.dtype == torch.bfloat16
    assert torch.equal(decoded, chunk), "the handoff is bit-exact"


def test_the_prefill_chunk_is_a_compressor_block_multiple():
    """A served prefill chunk must not straddle the HCA compressor's 128-token block (the cache refuses it)."""
    assert CHUNK % 128 == 0


def test_a_chunk_that_straddles_a_compressor_block_is_refused(monkeypatch):
    """S3's lever 2 (a bigger chunk amortises each expert fill) is a boot setting, so it is validated where it is set:
    a chunk that is not a 128 multiple would make the HCA cache refuse the request halfway through a prompt."""
    import multiprocessing as mp

    from freetoken.models.ernie55 import pair

    metadata = json.loads((FIXTURES / "config-gguf-q3km.json").read_text())
    monkeypatch.setattr(pair, "load_gguf_metadata", lambda path: metadata)
    monkeypatch.setattr(pair, "first_shard", lambda path: path)
    monkeypatch.setattr(pair, "driver", lambda *a: None)
    monkeypatch.setattr(pair, "follower", lambda *a: None)
    try:
        pair.PairRing("/nowhere", slots=16, ctx=8, requests=1, spawn=mp.get_context("fork"), chunk=200)
    except ValueError as exc:
        assert "multiple of 128" in str(exc)
    else:
        raise AssertionError("a 200-token chunk must be refused, not served until it straddles a block")


def test_a_half_reports_its_tier_counters_and_vram():
    """The stats a slot-budget A/B is read from: the tier's own counters, and VRAM only where there is a card.

    A host tier reports zeros for the VRAM rather than an error, which is what lets this run without a GPU.
    """
    metadata = json.loads((FIXTURES / "config-gguf-q3km.json").read_text())
    tiny = json.loads((FIXTURES / "tiny" / "args.json").read_text())
    args = dataclasses.replace(Ernie55Args.from_metadata(metadata), **tiny["overrides"])
    rows = {1: tuple(torch.zeros(8, 8, 68, dtype=torch.uint8) for _ in range(3))}
    slots = ExpertSlots(None, args, 8, torch.device("cpu"), rows=rows, k=(64, 64),
                        types=(int(GGMLQuantizationType.Q8_0), int(GGMLQuantizationType.Q8_0)))
    ids = torch.tensor([[3, 3, 4]], dtype=torch.int32)
    slots.select(1, ids)
    slots.select(1, ids)  # a second pass: two hits
    stats = half_stats(SimpleNamespace(slots=slots), card=0, half=0)
    assert (stats["half"], stats["card"]) == (0, 0)
    assert (stats["hits"], stats["misses"]) == (2, 2), stats
    assert stats["hit_rate"] == 0.5 and stats["slots_used"] == 2
    assert int(stats["bytes"]) == 2 * 3 * 8 * 68, "two experts, gate + up + down each"
    assert (stats["vram_gib"], stats["free_gib"], stats["total_gib"]) == (0, 0, 0), "a host tier has no VRAM"


def _stub_halves(monkeypatch, pair_module, *, follower_delay: float = 0.0, follower_signals: bool = True):
    """Replace the two halves with stubs that signal (or not) after a delay: the ring's readiness contract, no GPU."""
    import time

    def driver(model_path, lo, hi, slots, ctx, requests, out_q, in_q, stats_q, ready_q, *args):
        time.sleep(0.5)
        ready_q.put(0)
        time.sleep(0.2)

    def follower(model_path, lo, hi, slots, ctx, requests, in_q, replies, stats_q, ready_q, *args):
        time.sleep(follower_delay)
        if follower_signals:
            ready_q.put(1)
        time.sleep(0.2)

    metadata = json.loads((FIXTURES / "config-gguf-q3km.json").read_text())
    monkeypatch.setattr(pair_module, "load_gguf_metadata", lambda path: metadata)
    monkeypatch.setattr(pair_module, "first_shard", lambda path: path)
    monkeypatch.setattr(pair_module, "driver", driver)
    monkeypatch.setattr(pair_module, "follower", follower)


def test_the_ring_is_handed_out_only_once_both_halves_hold_their_model(monkeypatch):
    """The halves build for ~90 s; a ring handed out earlier admits a request that then waits with no error, and a
    /health served during the build is a lie (measured once through serve.sh: 90 s between POST and admission)."""
    import multiprocessing as mp
    import time

    from freetoken.models.ernie55 import pair

    _stub_halves(monkeypatch, pair, follower_delay=0.4)
    started = time.perf_counter()
    pair.PairRing("/nowhere", slots=16, ctx=8, requests=1, spawn=mp.get_context("fork"), ready_timeout=10)
    waited = time.perf_counter() - started
    assert waited >= 0.4, f"the ring returned in {waited:.2f} s, before the slower half signalled"


def test_a_half_that_dies_while_building_fails_the_boot_at_once(monkeypatch):
    """An OOM while a half builds must fail the boot, not leave a server that answers /health and never decodes -- and
    it must fail *now*, not after the timeout (a caller hanging on a dead child is the same defect one level up)."""
    import multiprocessing as mp
    import time

    from freetoken.models.ernie55 import pair

    _stub_halves(monkeypatch, pair, follower_delay=0.0, follower_signals=False)
    started = time.perf_counter()
    try:
        pair.PairRing("/nowhere", slots=16, ctx=8, requests=1, spawn=mp.get_context("fork"), ready_timeout=60)
    except RuntimeError as exc:
        assert "died while building" in str(exc), exc
        assert time.perf_counter() - started < 10, "a dead half must fail the boot at once, not after the timeout"
    else:
        raise AssertionError("a half that dies while building must fail the boot")


def test_a_half_that_never_signals_times_the_build_out(monkeypatch):
    """A wedged but alive half: the boot gives up at its timeout instead of waiting for a signal that never comes."""
    import multiprocessing as mp
    import queue

    from freetoken.models.ernie55 import pair

    def follower(model_path, lo, hi, slots, ctx, requests, in_q, replies, stats_q, ready_q, *args):
        import time

        time.sleep(30)  # alive, never ready

    metadata = json.loads((FIXTURES / "config-gguf-q3km.json").read_text())
    monkeypatch.setattr(pair, "load_gguf_metadata", lambda path: metadata)
    monkeypatch.setattr(pair, "first_shard", lambda path: path)
    monkeypatch.setattr(pair, "follower", follower)
    def driver(model_path, lo, hi, slots, ctx, requests, out_q, in_q, stats_q, ready_q, *args):
        import time

        ready_q.put(0)    # ready, then stay alive (a returning half is a dead one, which is the other test)
        time.sleep(30)

    monkeypatch.setattr(pair, "driver", driver)
    try:
        pair.PairRing("/nowhere", slots=16, ctx=8, requests=1, spawn=mp.get_context("fork"), ready_timeout=0.5)
    except TimeoutError:
        pass
    else:
        raise AssertionError("a half that never signals must time the build out")
