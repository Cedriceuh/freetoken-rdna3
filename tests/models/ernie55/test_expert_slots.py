"""ERNIE 5.5 Flash (``ernie5_5``): the expert tier's slot policy, on synthetic banks (W7a).

``served_model.ExpertSlots`` is the piece W7a showed is easy to get wrong: a step's working set of
``(layer, expert)`` pairs (1,569 at 6 tokens, 2,334 at 13 on the real routing) exceeds a 1,600-slot pool, and LRU then
scan-thrashes to 0 % hits. These tests pin the *mechanics* -- a repeat hits, a fill copies the right rows into the
right slot, the ids the kernels see are slot ids, and eviction is least-recently-used -- with 68-byte rows, no GPU and
no checkpoint. The sizing question (a pool above the working set) is the tier's, not this policy's, and W7c carries it.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch

from freetoken.third_party.gguf.constants import GGMLQuantizationType
from freetoken.models.ernie55 import Ernie55Args
from freetoken.models.ernie55.served_model import ExpertSlots

FIXTURES = Path(__file__).parent / "fixtures"
METADATA = json.loads((FIXTURES / "config-gguf-q3km.json").read_text())
TINY = json.loads((FIXTURES / "tiny" / "args.json").read_text())
Q8_0 = int(GGMLQuantizationType.Q8_0)
ROWS, ROW_BYTES = 8, 68


@pytest.fixture(scope="module")
def args() -> Ernie55Args:
    return dataclasses.replace(Ernie55Args.from_metadata(METADATA), **TINY["overrides"])


def banks(layers=(1, 2), experts=8) -> dict:
    """Synthetic packed rows: expert ``e`` of role ``r`` is filled with ``e + 40 r``, so a copy is checkable."""
    return {
        layer: tuple(
            torch.full((experts, ROWS, ROW_BYTES), fill, dtype=torch.uint8).add(
                torch.arange(experts, dtype=torch.uint8).view(experts, 1, 1))
            for fill in (0, 40, 80)
        )
        for layer in layers
    }


def make(args, capacity: int) -> ExpertSlots:
    return ExpertSlots(None, args, capacity, torch.device("cpu"), rows=banks(), k=(64, 64), types=(Q8_0, Q8_0))


def test_a_repeat_hits_and_copies_once(args):
    slots = make(args, capacity=8)
    ids = torch.tensor([[3, 5]], dtype=torch.int32)
    _, _, first = slots.select(1, ids)
    _, _, again = slots.select(1, ids)
    stats = slots.stats()
    assert (stats["misses"], stats["hits"]) == (2, 2), stats  # two experts filled, then two hits
    assert torch.equal(first, again), "the same expert must land in the same slot"
    assert int(stats["bytes"]) == 2 * 3 * ROWS * ROW_BYTES, "two experts, gate + up + down each"


def test_the_kernels_see_slot_ids_and_shared_routes_share_one(args):
    slots = make(args, capacity=8)
    ids = torch.tensor([[6, 2, 6]], dtype=torch.int32)  # expert 6 twice, expert 2 once
    _, _, mapped = slots.select(1, ids)
    assert mapped.shape == ids.shape
    assert int(mapped[0, 0]) == int(mapped[0, 2]), "one expert, one slot"
    assert int(mapped[0, 0]) != int(mapped[0, 1])
    assert all(0 <= int(v) < 8 for v in mapped.flatten()), "every id is inside the pool"
    assert slots.stats()["misses"] == 2, "two distinct experts"


def test_the_rows_land_in_the_slot_the_ids_name(args):
    slots = make(args, capacity=8)
    _, _, mapped = slots.select(1, torch.tensor([[5]], dtype=torch.int32))
    slot, half = int(mapped[0, 0]), slots.gate_up.shape[1] // 2
    assert int(slots.gate_up[slot, 0, 0]) == 5, "the gate rows come first"
    assert int(slots.gate_up[slot, half, 0]) == 5 + 40, "then the up rows, in the same slot"
    assert int(slots.down[slot, 0, 0]) == 5 + 80, "and the down rows in the down pool"


def test_eviction_is_least_recently_used(args):
    slots = make(args, capacity=4)
    for expert in (0, 1, 2, 3):
        slots.select(1, torch.tensor([[expert]], dtype=torch.int32))
    slots.select(1, torch.tensor([[0]], dtype=torch.int32))  # expert 0 is now the most recent
    slots.select(1, torch.tensor([[4]], dtype=torch.int32))  # a 5th expert: evict expert 1, not 0
    assert slots.stats()["misses"] == 5
    slots.select(1, torch.tensor([[0]], dtype=torch.int32))
    assert slots.stats()["hits"] == 2, "expert 0 survived the eviction (the repeat above plus this one)"
    slots.select(1, torch.tensor([[1]], dtype=torch.int32))
    assert slots.stats()["misses"] == 6, "expert 1 was the one evicted"


def test_layers_do_not_alias_each_others_experts(args):
    slots = make(args, capacity=8)
    _, _, one = slots.select(1, torch.tensor([[3]], dtype=torch.int32))
    _, _, two = slots.select(2, torch.tensor([[3]], dtype=torch.int32))
    assert int(one[0, 0]) != int(two[0, 0]), "the same expert id on two layers is two entries"
    assert slots.stats()["misses"] == 2


def test_a_pool_below_a_step_is_refused(args):
    with pytest.raises(ValueError, match="slots cannot hold"):
        make(args, capacity=1)


# ---- the CPU pool's routes and the resident seats: what a decode step does with an expert that is not in a slot
class _Host:
    """The CPU pool as the slots see it: the rows a call may hand it, and a route counter."""

    max_rows, routes = 4, 0

    def stats(self) -> dict:
        return {"cpu_routes": self.routes}


def test_a_decode_miss_goes_to_the_cpu_pool_and_reads_the_zero_slot(args):
    slots = make(args, capacity=8)
    slots.host = _Host()
    mapped, cpu_ids = slots.select_host(1, torch.tensor([[3, 5]], dtype=torch.int32))
    assert cpu_ids.tolist() == [[3, 5]], "both routes are the pool's"
    assert mapped.tolist() == [[slots.zero_slot, slots.zero_slot]], "the card's kernels read the all-zero slot"
    assert int(slots.gate_up[slots.zero_slot].sum()) == 0 and int(slots.down[slots.zero_slot].sum()) == 0
    assert slots.stats()["misses"] == 0, "nothing was copied: a single use does not earn a slot"


def test_a_small_chunk_sends_its_rare_missing_experts_to_the_cpu_pool(args, monkeypatch):
    """A prefill chunk the pool can take: an expert that is not on the card and serves few of the chunk's rows is the
    CPU pool's (the zero slot here), one that serves many is copied, and one already on the card keeps its slot."""
    from freetoken.models.ernie55 import served_model

    monkeypatch.setattr(served_model, "_PREFILL_CPU_ROWS", 2)
    slots = ExpertSlots(None, args, 8, torch.device("cpu"), rows=banks(experts=16), k=(64, 64), types=(Q8_0, Q8_0))
    host = _Host()
    host.chunk_rows = 64
    slots.host = host
    slots.select(1, torch.tensor([[9, 9]], dtype=torch.int32))  # expert 9 is on the card before the chunk
    held = slots.slot_of[(1, 9)]
    # 6 rows of 2 routes: expert 3 serves 6 rows, expert 5 serves 3, experts 7 and 9 one each, expert 11 two
    chunk = torch.tensor([[3, 5], [3, 5], [3, 5], [3, 7], [3, 11], [3, 11]], dtype=torch.int32)
    chunk[3, 1], chunk[4, 1], chunk[5, 1] = 7, 11, 11
    chunk[2, 1] = 9
    _, _, mapped, cpu_ids = slots.select_hybrid(1, chunk)
    assert cpu_ids.tolist() == [[-1, 5], [-1, 5], [-1, -1], [-1, 7], [-1, 11], [-1, 11]], "5 (2 rows), 7 and 11 are the pool's"
    assert host.routes == 5
    mapped = mapped.tolist()
    assert all(row[0] == slots.slot_of[(1, 3)] for row in mapped), "3 serves six rows: copied"
    assert mapped[2][1] == held, "9 serves one row but is on the card: it keeps its slot"
    assert [mapped[i][1] for i in (0, 1, 3, 4, 5)] == [slots.zero_slot] * 5, "the pool's routes read the all-zero slot"
    assert (1, 5) not in slots.slot_of and (1, 7) not in slots.slot_of and (1, 11) not in slots.slot_of
    # a decode step (few rows) and a chunk past the pool's rows keep their own paths
    monkeypatch.setattr(served_model, "_PREFILL_CPU_ROWS", 0)
    _, _, mapped, cpu_ids = slots.select_hybrid(1, chunk)
    assert cpu_ids is None and slots.zero_slot not in mapped.reshape(-1).tolist(), "off: every expert is copied"


def test_a_full_small_chunk_sends_a_rare_expert_the_pool_holds_to_the_cpu_pool_before_it_is_refused(args, monkeypatch):
    """With more experts than slots, an expert the pool happens to hold and that serves few rows is the CPU pool's
    like a rare missing one: the chunk is not cut in two for it."""
    from freetoken.models.ernie55 import served_model

    monkeypatch.setattr(served_model, "_PREFILL_CPU_ROWS", 1)
    slots = ExpertSlots(None, args, 4, torch.device("cpu"), rows=banks(experts=16), k=(64, 64), types=(Q8_0, Q8_0))
    host = _Host()
    host.chunk_rows = 64
    slots.host = host
    slots.select(1, torch.tensor([[9, 9]], dtype=torch.int32))  # expert 9 is in the pool before the chunk
    room = slots.capacity - len(slots.fixed)
    busy = list(range(room))  # as many experts as the pool has slots, two rows each, and one row for expert 9
    chunk = torch.tensor([[expert, expert] for expert in busy] + [[busy[0], 9]], dtype=torch.int32)
    _, _, mapped, cpu_ids = slots.select_hybrid(1, chunk)
    assert slots.stats()["overflows"] == 0, "the chunk was taken whole"
    assert cpu_ids[-1].tolist() == [-1, 9] and mapped[-1, 1] == slots.zero_slot, "9 serves one row: the pool's"
    assert all((1, expert) in slots.slot_of for expert in busy)


def test_an_expert_that_keeps_missing_earns_a_slot_and_a_resident_one_stays(args):
    slots = make(args, capacity=4)
    slots.host = _Host()
    for expert in (0, 1, 2, 3):  # the pool as a prefill left it
        slots.select(1, torch.tensor([[expert]], dtype=torch.int32))
    from freetoken.models.ernie55 import served_model

    # expert 0 is used every step, expert 6 keeps missing: its decayed use count clears the admission margin after
    # that many misses and one more (the count decays a little between two of them)
    for _ in range(int(served_model._ADMIT_MARGIN) + 1):
        mapped, cpu_ids = slots.select_host(1, torch.tensor([[0, 6]], dtype=torch.int32))
    assert cpu_ids is None, "once its use count clears the margin, expert 6 is in a slot"
    assert int(slots.gate_up[int(mapped[0, 1]), 0, 0]) == 6
    assert int(slots.gate_up[int(mapped[0, 0]), 0, 0]) == 0, "the expert in use every step was not the one evicted"


def test_a_resident_seat_is_never_evicted_and_never_copied_again(args):
    slots = make(args, capacity=4)
    slots.load_fixed(1, [7], banks()[1])
    seat = slots.fixed[(1, 7)]
    for expert in (0, 1, 2, 3, 4, 5):  # more experts than the three slots left: the LRU turns over
        slots.select(1, torch.tensor([[expert]], dtype=torch.int32))
    _, _, mapped = slots.select(1, torch.tensor([[7]], dtype=torch.int32))
    assert int(mapped[0, 0]) == seat and int(slots.gate_up[seat, 0, 0]) == 7
    assert slots.stats()["fixed"] == 1 and slots.stats()["misses"] == 6, "the seat itself is not a miss"


def test_resident_keys_follow_the_profile_and_fall_back_to_low_ids(tmp_path):
    from freetoken.models.ernie55.served_model import resident_keys

    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"counts": {"1": [0, 9, 1, 0], "2": [5, 0, 0, 7]}}))
    assert resident_keys(4, [1, 2], 3, str(profile)) == [(1, 1), (2, 3), (2, 0)], "the most-routed pairs, any layer"
    missing = str(tmp_path / "none.json")
    assert resident_keys(4, [1, 2], 3, missing) == [(1, 0), (2, 0), (1, 1)], "no profile: low ids, spread over layers"


def test_each_card_may_leave_its_own_number_of_slots_to_the_pool(monkeypatch):
    from freetoken.models.ernie55 import served_model

    monkeypatch.setattr(served_model, "_SCRATCH", (400, 250))
    assert served_model.scratch_of(torch.device("cuda", 0)) == 400
    assert served_model.scratch_of(torch.device("cuda", 1)) == 250
    assert served_model.scratch_of(torch.device("cuda", 2)) == 250, "a third card takes the last value"
    monkeypatch.setattr(served_model, "_SCRATCH", (300,))
    assert served_model.scratch_of(torch.device("cuda", 1)) == 300 and served_model.scratch_of(torch.device("cpu")) == 300


# ---- the pair's layer split (W7c): the ranges the two cards own, pinned without a card
def test_layer_ranges_cover_every_layer_exactly_once():
    from freetoken.models.ernie55.served_model import layer_ranges

    for devices in (1, 2, 3, 4):
        ranges = layer_ranges(43, devices)
        assert len(ranges) == devices
        assert ranges[0][0] == 0 and ranges[-1][1] == 43
        assert all(stop == next_start for (_, stop), (next_start, _) in zip(ranges, ranges[1:])), "contiguous"
        assert sum(stop - start for start, stop in ranges) == 43, "no layer twice, none dropped"


def test_two_cards_split_the_model_in_half():
    from freetoken.models.ernie55.served_model import layer_ranges

    assert layer_ranges(43, 2) == [(0, 22), (22, 43)]
    assert layer_ranges(43, 1) == [(0, 43)]
    assert layer_ranges(43, 3) == [(0, 14), (14, 29), (29, 43)]


# ---- the size law W7a measured on the real routing: a pool below the working set is worse than useless
def test_a_pool_below_the_working_set_thrashes(args):
    """A cyclic scan over more experts than slots gets **no** hits -- LRU's worst case, which W7a measured at 0 %."""
    slots = make(args, capacity=4)  # the banks hold 8 experts; 4 slots cannot hold the cycle
    for _ in range(3):
        for expert in range(8):
            slots.select(1, torch.tensor([[expert]], dtype=torch.int32))
    stats = slots.stats()
    assert stats["hits"] == 0 and stats["misses"] == 24, stats


def test_a_pool_that_fits_hits_on_the_second_pass(args):
    slots = make(args, capacity=8)  # exactly the working set
    for expert in range(8):
        slots.select(1, torch.tensor([[expert]], dtype=torch.int32))
    misses = slots.stats()["misses"]
    for expert in range(8):
        slots.select(1, torch.tensor([[expert]], dtype=torch.int32))
    assert slots.stats()["misses"] == misses, "nothing was evicted between the passes"
    assert slots.stats()["hits"] == 8, "the second pass is all hits"


# ---- the device audit's walker (W7c's debugging aid): every tensor a layer holds, named, once
def test_walking_a_layer_tree_finds_every_tensor_once():
    from freetoken.models.ernie55.served_model import walk_tensors

    class Leaf:
        def __init__(self):
            self.w = torch.zeros(2)
            self.b = torch.ones(3)

    class Mid:
        def __init__(self):
            self.leaves = [Leaf(), Leaf()]
            self.shared = torch.ones(1)
            self.also_shared = self.shared  # one tensor, two names: counted once
            self.stash = {"pool": [torch.zeros(4)], "note": "not a tensor"}

    found = dict(walk_tensors(Mid()))
    # a tensor reachable by two names is counted once (the census must not double count a shared weight)
    assert sorted(found) == [
        "model.leaves[0].b", "model.leaves[0].w", "model.leaves[1].b",
        "model.leaves[1].w", "model.shared", "model.stash.pool[0]",
    ], sorted(found)
    assert found["model.stash.pool[0]"].numel() == 4
    assert found["model.shared"] is found["model.shared"]


# ---- the device audit's tolerance (W7c): the expert tier's rows are HOST tensors by design
def test_the_device_audit_allows_host_tensors():
    """A build must not be refused for the tier's memmap rows, which live on the host while the layer runs on a card.

    The audit only fires on a *cuda* tensor that sits on another card; this pins the half of that rule which, if it
    regressed, would refuse every build (and only on the GPU, where the tiers exist).
    """
    from freetoken.models.ernie55.served_model import ServedModel

    class Layer:
        device = torch.device("cpu")
        rows = torch.zeros(4)      # what ExpertSlots.rows holds: host memmaps
        gate_up = torch.ones(2)    # and its pool, on the layer's device (host here)

    class Model:
        layers = {0: Layer(), 1: Layer()}

    ServedModel.audit_devices(Model())  # no raise: nothing there is on another *card*


def test_a_call_that_needs_more_experts_than_the_pool_holds_is_refused_untouched(args):
    """A chunk that routes a layer to more experts than the pool has slots cannot be served in one call: filling
    the excess would evict -- and overwrite -- experts the same call was just handed. The pool says so before it
    touches a slot, and the MoE splits the chunk's rows."""
    from freetoken.models.ernie55.ggml_moe import PoolOverflow

    slots = ExpertSlots(None, args, 20, torch.device("cpu"), rows=banks(experts=32), k=(64, 64), types=(Q8_0, Q8_0))
    slots.select(1, torch.arange(0, 10, dtype=torch.int32).view(1, -1))  # fits: ten experts
    held = dict(slots.slot_of)
    wide = torch.arange(0, 30, dtype=torch.int32).view(3, 10)  # thirty experts of one layer against twenty slots
    with pytest.raises(PoolOverflow):
        slots.select(1, wide)
    assert dict(slots.slot_of) == held and slots.overflows == 1, "refused before any eviction"
    for half in (wide[:1], wide[1:]):  # split, each part fits
        _, _, remapped = slots.select(1, half)
        assert remapped.shape == half.shape and len(set(remapped.reshape(-1).tolist())) == half.numel()


# ---- the seats follow what is decoded (FREETOKEN_ERNIE_RESEAT)
def resident(args, seats, capacity=6, experts=8):
    """A pool as the resident tier leaves it: ``seats`` on the card and NOT in the bank (their rows are zeros)."""
    full = banks(experts=experts)
    slots = ExpertSlots(None, args, capacity, torch.device("cpu"), rows=full, k=(64, 64), types=(Q8_0, Q8_0))
    for layer in full:
        slots.load_fixed(layer, [e for (l, e) in seats if l == layer], full[layer])
    bank = {layer: tuple(t.clone() for t in full[layer]) for layer in full}
    for layer, expert in seats:
        for tensor in bank[layer]:
            tensor[expert].zero_()
    slots.rows = bank
    slots.seed_score({"1": [9, 8, 1, 1, 1, 1, 1, 1], "2": [3, 1, 1, 1, 1, 1, 1, 1]}, [1, 2])
    return slots, full


def decode(slots, layer, expert, steps):
    for _ in range(steps):
        slots.note(layer, [expert])


def test_a_reseat_swaps_the_least_routed_seat_for_the_most_routed_expert_in_ram(args):
    seats = [(1, 0), (1, 1), (2, 0)]
    slots, full = resident(args, seats)
    assert slots.reseat() == 0, "the seats are the profile's: nothing beats them yet"
    decode(slots, 1, 5, 4000)  # the decode routes layer 1 to expert 5 and never to the seated (2, 0)
    seat = slots.fixed[(2, 0)]
    assert slots.reseat() == 1
    half = slots.gate_up.shape[1] // 2
    assert slots.fixed.get((1, 5)) == seat and (2, 0) not in slots.fixed
    assert int(slots.lut_host[1, 5]) == seat and int(slots.lut_host[2, 0]) == -1
    # the newcomer's rows are in the seat ...
    assert torch.equal(slots.gate_up[seat, :half], full[1][0][5]) and torch.equal(slots.gate_up[seat, half:], full[1][1][5])
    assert torch.equal(slots.down[seat], full[1][2][5])
    # ... and the evicted expert's rows are back in the bank, where the CPU pool reads them
    for role in range(3):
        assert torch.equal(slots.rows[2][role][0], full[2][role][0])
    assert slots.stats()["swaps"] == 1


def test_a_reseat_gives_a_streamed_expert_its_own_slot_as_seat(args):
    slots, full = resident(args, [(1, 0), (1, 1), (2, 0)])
    _, _, mapped = slots.select(1, torch.tensor([[5]], dtype=torch.int32))  # streamed into a pool slot by a prefill
    held = int(mapped[0, 0])
    decode(slots, 1, 5, 4000)
    old = slots.fixed[(2, 0)]
    assert slots.reseat() == 1
    assert slots.fixed[(1, 5)] == held and (1, 5) not in slots.slot_of, "no second copy: the slot it had is its seat"
    assert old in slots.free, "and the evicted seat's slot is a pool slot again"
    assert torch.equal(slots.down[held], full[1][2][5])


def test_with_the_pinned_bank_a_reseat_keeps_the_rows_and_the_bank_grows_only_within_its_allowance(args, monkeypatch):
    """A registered range never gives its RAM back: the expert that takes a seat keeps its rows in the bank, an expert
    that never had rows there is written back once (the bank grows, within the allowance), and an expert that has
    them leaves its seat for free."""
    from freetoken.models.ernie55 import served_model

    pinned = []
    monkeypatch.setattr(served_model, "_pin_rows", lambda rows: pinned.append(int(rows.numel())))
    monkeypatch.setattr(served_model, "_release_rows", lambda rows: pytest.fail("a pinned row is never released"))
    seats = [(1, 0), (1, 1), (2, 0)]
    slots, full = resident(args, seats)
    slots.pinned_bank, slots.bank_rows, slots.homeless = True, True, set(seats)
    cost = sum(int(t[0].nbytes) for t in full[1])
    monkeypatch.setattr(served_model, "_PIN_RESEAT_BYTES", cost)  # one expert's worth
    decode(slots, 1, 5, 4000)
    assert slots.reseat() == 1 and (1, 5) in slots.fixed and (2, 0) not in slots.fixed
    assert slots.pin_grown == cost and len(pinned) == 3 and (2, 0) not in slots.homeless
    for role in range(3):  # (2, 0) is in the bank now, and (1, 5) is still there
        assert torch.equal(slots.rows[2][role][0], full[2][role][0])
        assert torch.equal(slots.rows[1][role][5], full[1][role][5])
    # the allowance is spent: (1, 1) never had rows in RAM and cannot leave; (1, 5) has them and can
    decode(slots, 1, 6, 9000)
    decode(slots, 1, 1, 4500)  # (1, 1) now counts more than (1, 5), which would otherwise stay
    assert slots.reseat() == 1 and (1, 6) in slots.fixed and (1, 5) not in slots.fixed and (1, 1) in slots.fixed
    assert slots.pin_grown == cost and len(pinned) == 3, "a free swap: nothing written, nothing registered"
    assert slots.stats()["bank_grown_mib"] == round(cost / 2**20)


def test_a_prompt_does_not_move_the_seats_and_a_few_routes_are_not_worth_a_swap(args):
    from freetoken.models.ernie55 import served_model

    slots, _ = resident(args, [(1, 0), (1, 1), (2, 0)])
    before = slots.score.copy()
    slots.select(1, torch.full((64, 1), 5, dtype=torch.int32))  # a prefill chunk: its routes are not counted
    assert (slots.score == before).all()
    decode(slots, 2, 4, int(served_model._RESEAT_FLOOR) - 2)  # beats nothing by the floor
    assert slots.reseat() == 0


def test_old_decodes_fade(args):
    from freetoken.models.ernie55 import served_model

    slots, _ = resident(args, [(1, 0), (1, 1), (2, 0)])
    before = slots.score[2, 0] / slots._gain
    for _ in range(int(served_model._RESEAT_HALF)):  # layer 1 is the pool's first: it ages the counts, a token a call
        slots.note(1, [7] * args.num_experts_per_tok)
    assert abs(slots.score[2, 0] / slots._gain - before / 2) < 1e-6 * before, "a count halves every _RESEAT_HALF tokens"
