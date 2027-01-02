"""Prefill through the slot cache (FREETOKEN_PREFILL_CACHED_MAX): the grouped GEMMs read each routed expert from its
cache slot instead of a full-layer buffer where position == expert id. The tiles are those of the expert ids, so the
output must be bit-identical; ``ensure_prefill_routed`` must leave every routed expert resident with its bytes, keep
the hits and evict the least recently used other slots."""

from __future__ import annotations

import pytest
import torch

from tests.moe.test_cpu_moe_exl3 import _cache, _experts
from tests.moe.test_nvfp4_backends import E as NV_E
from tests.moe.test_nvfp4_backends import H as NV_H
from tests.moe.test_nvfp4_backends import TOPK as NV_TOPK
from tests.moe.test_nvfp4_backends import _make_native_sources

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _scatter_to_slots(full: torch.Tensor, perm: torch.Tensor, slots: int, gen: torch.Generator) -> torch.Tensor:
    """A slot bank of ``slots`` rows of random bytes, with expert e's row copied to slot ``perm[e]``."""
    out = torch.empty((slots, *full.shape[1:]), dtype=full.dtype, device=full.device)
    raw = out.view(torch.uint8)
    raw.copy_(torch.randint(0, 256, raw.shape, dtype=torch.uint8, generator=gen))
    out[perm.long()] = full
    return out


@cuda
@pytest.mark.parametrize("M", [1, 7, 90, 300])
def test_exl3_prefill_from_slots_is_bit_identical(M):
    from freetoken.layers.quantization.exl3_codec import CB_MUL1
    from freetoken.moe.fused_exl3 import fused_experts_exl3

    dev = torch.device("cuda")
    E, H, I, top_k, S = 16, 256, 256, 4, 40
    bank = {k: v[0].to(dev) for k, v in _cache(_experts(E, H, I, 3, seed=11), 0, I).bank_sources.items()}
    gen = torch.Generator().manual_seed(M)
    perm = torch.randperm(S, generator=gen)[:E].to(dev).to(torch.int32)
    slots = {k: _scatter_to_slots(v, perm, S, gen) for k, v in bank.items()}
    x = (torch.randn(M, H, generator=gen) * 0.5).bfloat16().to(dev)
    ids = torch.stack([torch.randperm(E, generator=gen)[:top_k] for _ in range(M)]).to(torch.int32).to(dev)
    w = torch.rand(M, top_k, generator=gen).to(dev)
    names = ("gate_up", "gate_up_suh", "gate_up_svh", "down", "down_suh", "down_svh")
    ref = fused_experts_exl3(x, *(bank[n] for n in names), w, ids, codebook=CB_MUL1, is_prefill=True, num_experts=E)
    out = fused_experts_exl3(x, *(slots[n] for n in names), w, ids, codebook=CB_MUL1, is_prefill=True, num_experts=E,
                             slot_map=perm)
    assert torch.equal(out, ref)


@cuda
@pytest.mark.parametrize("M", [1, 9, 200])
def test_nvfp4_prefill_from_slots_is_bit_identical(M):
    from freetoken.moe.fused_nvfp4 import fused_experts_nvfp4

    dev = torch.device("cuda")
    S = 21
    sources = _make_native_sources(dev, seed=3)
    names = ("gate_up_packed", "gate_up_scale", "gate_up_global", "down_packed", "down_scale", "down_global")
    bank = {n: sources[n][1].to(dev) for n in names}
    gen = torch.Generator().manual_seed(100 + M)
    perm = torch.randperm(S, generator=gen)[:NV_E].to(dev).to(torch.int32)
    slots = {n: _scatter_to_slots(v, perm, S, gen) for n, v in bank.items()}
    x = (torch.randn(M, NV_H, generator=gen) / 4).bfloat16().to(dev)
    ids = torch.stack([torch.randperm(NV_E, generator=gen)[:NV_TOPK] for _ in range(M)]).to(torch.int32).to(dev)
    w = torch.rand(M, NV_TOPK, generator=gen).to(dev)
    ref = fused_experts_nvfp4(x, *(bank[n] for n in names), w, ids, NV_E, "silu", False)
    out = fused_experts_nvfp4(x, *(slots[n] for n in names), w, ids, NV_E, "silu", False, slot_map=perm)
    assert torch.equal(out, ref)


@cuda
def test_ensure_prefill_routed_keeps_hits_and_evicts_lru():
    from freetoken.moe.offload_cache import OffloadMoeCache

    dev = torch.device("cuda")
    L, E, S = 3, 8, 12
    g = torch.Generator().manual_seed(0)
    sources = {
        "gate_up": [torch.randn(E, 32, 8, generator=g).bfloat16().pin_memory() for _ in range(L)],
        "down": [torch.randn(E, 8, 16, generator=g).bfloat16().pin_memory() for _ in range(L)],
    }
    cache = OffloadMoeCache(num_layers=L, num_experts=E, cache_size=S, device=dev, prefill_overlap=False)
    cache.set_bank_sources(sources)
    cache.reset()
    # fewer slots than two layers of experts: a layer does not take the path (the plan could run out of free slots);
    # the plan itself runs below on a case that fits
    assert not cache.prefill_cached_ok(1)

    def seed(layer, expert, slot, usage):
        cache.slot_for_id[layer, expert] = slot
        cache.id_of_slot[slot] = layer * E + expert
        cache.usage[slot] = usage
        for name, per_layer in sources.items():
            cache.bank_caches[name][slot].copy_(per_layer[layer][expert])

    # layer 1 expert 3 (routed, a hit) in slot 5; other layers' experts with increasing usage; slots 9-11 empty
    seed(1, 3, 5, 2)
    for slot, (layer, expert, usage) in enumerate([(0, 0, 7), (0, 1, 3), (2, 4, 9), (2, 5, 1), (0, 6, 8)]):
        seed(layer, expert, slot, usage)
    seed(1, 6, 6, 4)  # layer 1, not routed: evictable
    seed(2, 7, 7, 6)
    seed(0, 2, 8, 5)
    cache.step.fill_(10)
    topk = torch.tensor([[3, 0], [5, 3], [0, 7], [2, 5]], dtype=torch.int32, device=dev)  # routed: 0 2 3 5 7
    row = cache.ensure_prefill_routed(1, topk)

    assert int(cache.step) == 11
    assert int(row[3]) == 5  # the hit stays put
    routed = [0, 2, 3, 5, 7]
    for e in routed:
        s = int(row[e])
        assert s >= 0 and int(cache.id_of_slot[s]) == E + e
        for name, per_layer in sources.items():
            assert torch.equal(cache.bank_caches[name][s].cpu(), per_layer[1][e])
    new_slots = sorted(int(row[e]) for e in routed if e != 3)
    # 4 misses: the 3 empty slots (usage 0) first, then the oldest resident (slot 3, usage 1)
    assert new_slots == [3, 9, 10, 11]
    assert int(cache.slot_for_id[2, 5]) == -1
    # every map entry agrees with its reverse
    for s in range(S):
        i = int(cache.id_of_slot[s])
        if i >= 0:
            assert int(cache.slot_for_id.view(-1)[i]) == s
    assert int(cache.usage[5]) == 11 and all(int(cache.usage[s]) == 11 for s in new_slots)
    assert int(cache.usage[6]) == 4  # layer 1's unrouted expert keeps its usage
    # once the GEMMs are queued, the experts the prefill brought in are the next victims; the hit stays recent
    cache.demote_prefill_slots()
    assert all(int(cache.usage[s]) == 0 for s in new_slots) and int(cache.usage[5]) == 11


@cuda
def test_prefill_plan_after_hit_bonus_stamps():
    """The decode admission stamps its hits ahead of the clock (FREETOKEN_MOE_HIT_BONUS): a short prefill's plan must
    still take its victims among those slots, the least recently stamped first, and keep its own hit in place, even
    when every other slot carries such a stamp."""
    from freetoken.moe.offload_cache import OffloadMoeCache

    dev = torch.device("cuda")
    L, E, S = 3, 8, 16
    g = torch.Generator().manual_seed(5)
    sources = {
        "gate_up": [torch.randn(E, 32, 8, generator=g).bfloat16().pin_memory() for _ in range(L)],
        "down": [torch.randn(E, 8, 16, generator=g).bfloat16().pin_memory() for _ in range(L)],
    }
    cache = OffloadMoeCache(num_layers=L, num_experts=E, cache_size=S, device=dev, prefill_overlap=False)
    cache.set_bank_sources(sources)
    cache.reset()
    assert cache.prefill_cached_ok(1)
    cache.step.fill_(10)

    def seed(layer, expert, slot, usage):
        cache.slot_for_id[layer, expert] = slot
        cache.id_of_slot[slot] = layer * E + expert
        cache.usage[slot] = usage
        for name, per_layer in sources.items():
            cache.bank_caches[name][slot].copy_(per_layer[layer][expert])

    seed(1, 3, 5, 600)  # the routed hit, stamped ahead too
    others = [(layer, e) for layer in (0, 2) for e in range(E)][:S - 1]
    for slot, (layer, expert) in zip([s for s in range(S) if s != 5], others):
        seed(layer, expert, slot, 500 - slot)  # every other slot ahead of the clock, the last slots oldest
    routed = [0, 1, 2, 3, 4, 6]
    row = cache.ensure_prefill_routed(1, torch.tensor(routed, dtype=torch.int32, device=dev).view(-1, 1))
    torch.cuda.synchronize()
    assert int(row[3]) == 5
    for e in routed:
        s = int(row[e])
        assert s >= 0 and int(cache.id_of_slot[s]) == E + e
        for name, per_layer in sources.items():
            assert torch.equal(cache.bank_caches[name][s].cpu(), per_layer[1][e])
    assert sorted(int(row[e]) for e in routed if e != 3) == [11, 12, 13, 14, 15]
    for s in range(S):
        i = int(cache.id_of_slot[s])
        if i >= 0:
            assert int(cache.slot_for_id.view(-1)[i]) == s


@cuda
def test_a_cache_that_holds_every_expert_is_filled_and_skips_the_plan():
    """FREETOKEN_MOE_WARM_ALL: a cache with a slot for every expert of every layer is filled at once, each expert's
    bytes in its slot. FREETOKEN_PREFILL_ALL_RESIDENT: a cached chunk then gets the layer's slots with no plan (the
    clock does not move, nothing is copied or demoted); an expert a full-layer chunk pushed out is brought back by
    the next cached chunk. A smaller cache does neither."""
    from freetoken.moe.offload_cache import OffloadMoeCache

    dev = torch.device("cuda")
    L, E = 3, 8
    g = torch.Generator().manual_seed(9)
    sources = {
        "gate_up": [torch.randn(E, 32, 8, generator=g).bfloat16().pin_memory() for _ in range(L)],
        "down": [torch.randn(E, 8, 16, generator=g).bfloat16().pin_memory() for _ in range(L)],
    }

    def resident(cache, layer, expert):
        s = int(cache.slot_for_id[layer, expert])
        return s >= 0 and int(cache.id_of_slot[s]) == layer * E + expert and all(
            torch.equal(cache.bank_caches[name][s].cpu(), per_layer[layer][expert]) for name, per_layer in sources.items())

    cache = OffloadMoeCache(num_layers=L, num_experts=E, cache_size=L * E, device=dev, prefill_overlap=False)
    cache.set_bank_sources(sources)
    cache.reset()
    assert cache.warm_all()
    assert all(resident(cache, layer, e) for layer in range(L) for e in range(E))

    cache.begin_cached_chunk(True)
    assert cache.prefill_all_resident
    step = int(cache.step)
    ids = torch.tensor([0, 3, 5], dtype=torch.int32, device=dev).view(-1, 1)
    row = cache.ensure_prefill_routed(1, ids, (2, ids.clone()), async_copy=True)
    cache.wait_prefill_fix()
    cache.demote_prefill_slots()
    assert torch.equal(row, cache.slot_for_id[1]) and int(cache.step) == step

    s = int(cache.slot_for_id[2, 5])        # a full-layer chunk staged over this slot
    cache.slot_for_id[2, 5] = -1
    cache.id_of_slot[s] = -1
    cache.usage[s] = 0
    for name in sources:
        cache.bank_caches[name][s].zero_()
    cache.begin_cached_chunk(False)         # that chunk itself: the full-layer path
    assert not cache.prefill_all_resident
    cache.begin_cached_chunk(True)
    torch.cuda.synchronize()
    assert cache.prefill_all_resident
    assert all(resident(cache, layer, e) for layer in range(L) for e in range(E))

    small = OffloadMoeCache(num_layers=L, num_experts=E, cache_size=2 * E, device=dev, prefill_overlap=False)
    small.set_bank_sources(sources)
    small.reset()
    assert not small.warm_all()
    small.begin_cached_chunk(True)
    assert not small.prefill_all_resident and int((small.slot_for_id >= 0).sum()) == 0


@cuda
def test_a_decode_that_reads_the_slot_map_gets_every_expert_back(monkeypatch):
    """FREETOKEN_NVFP4_GROUPED: experts that lost their slot (a full-layer chunk staged over them, a layer read whole) are
    back before the next decode step, the first one included; without those kernels the step brings nothing."""
    from freetoken.kernel import nvfp4_grouped
    from freetoken.moe.offload_cache import OffloadMoeCache

    dev = torch.device("cuda")
    L, E = 3, 8
    g = torch.Generator().manual_seed(4)
    sources = {
        "gate_up": [torch.randn(E, 32, 8, generator=g).bfloat16().pin_memory() for _ in range(L)],
        "down": [torch.randn(E, 8, 16, generator=g).bfloat16().pin_memory() for _ in range(L)],
    }
    cache = OffloadMoeCache(num_layers=L, num_experts=E, cache_size=L * E, device=dev, prefill_overlap=False)
    cache.set_bank_sources(sources)
    cache.reset()
    assert cache.warm_all() and not cache.slots_lost and cache.can_decode_by_map()

    def lose():
        s = int(cache.slot_for_id[1, 2])
        cache.slot_for_id[1, 2] = -1
        cache.id_of_slot[s] = -1
        cache.usage[s] = 0
        for name in sources:
            cache.bank_caches[name][s].zero_()
        cache.slots_lost = True

    lose()
    monkeypatch.setattr(nvfp4_grouped, "available", lambda: False)
    cache.before_decode()
    assert int(cache.slot_for_id[1, 2]) == -1
    monkeypatch.setattr(nvfp4_grouped, "available", lambda: True)
    cache.before_decode()
    torch.cuda.synchronize()
    assert not cache.slots_lost
    for layer in range(L):
        for e in range(E):
            s = int(cache.slot_for_id[layer, e])
            assert s >= 0 and int(cache.id_of_slot[s]) == layer * E + e
            assert all(torch.equal(cache.bank_caches[n][s].cpu(), per[layer][e]) for n, per in sources.items())
    cache.materialize_layer(0)  # a whole layer read through the cache may push others out
    assert cache.slots_lost


@cuda
def test_prefill_split_copy_matches_sources():
    """The hit/miss-split prefetch of a full layer into the double buffer (the small banks as whole layers, the misses of
    the big ones through the batched copy engine): every buffer row equals its source, including an expert left in a
    buffer slot (< 2E) whose bytes are poisoned. On ROCm too (the upstream tests of this path need CUDA >= 13)."""
    from freetoken.moe import offload_cache as oc

    dev = torch.device("cuda")
    L, E, S = 3, 8, 24
    g = torch.Generator().manual_seed(1)

    def rand(*shape, dtype=torch.uint8):  # random bytes viewed as dtype
        n = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
        return torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g).view(dtype).view(*shape)

    sources = {  # the native NVFP4 banks: the packed rows are big (256 KiB, gathered and copied by rows), the rest small
        "gate_up_packed": [rand(E, 1024, 256) for _ in range(L)],
        "gate_up_scale": [rand(E, 1024, 32) for _ in range(L)],
        "gate_up_global": [rand(E, 1024, dtype=torch.float32) for _ in range(L)],
        "down_packed": [rand(E, 512, 512) for _ in range(L)],
        "down_scale": [rand(E, 512, 64) for _ in range(L)],
        "down_global": [rand(E, 512, dtype=torch.float32) for _ in range(L)],
    }
    sources = {n: [t.pin_memory() for t in v] for n, v in sources.items()}
    cache = oc.OffloadMoeCache(num_layers=L, num_experts=E, cache_size=S, device=dev, quant_format="nvfp4",
                               prefill_overlap=True, prefill_hit_d2d=True)
    cache.set_bank_sources(sources)

    def seed(layer, expert, slot):
        cache.slot_for_id[layer, expert] = slot
        cache.id_of_slot[slot] = layer * E + expert
        for name, per_layer in sources.items():
            cache.bank_caches[name][slot].copy_(per_layer[layer][expert])

    seed(1, 1, 17)
    seed(1, 3, 20)
    seed(1, 0, 2)
    seed(2, 5, 23)
    for name in sources:
        cache.bank_caches[name][2].view(torch.uint8).fill_(0xFF)
    cache.begin_prefill()
    if not cache._prefill_hit_d2d_active:
        pytest.skip("hit-D2D split unavailable (no batch memcpy)")
    for layer_id in range(L):
        cache.prefetch_prefill_layer(layer_id)
        cache.prefetch_prefill_layer(layer_id + 1)
        views = cache.wait_prefill_layer(layer_id)
        torch.cuda.synchronize()
        for view, name in zip(views, cache.bank_schema):
            assert torch.equal(view.cpu().view(torch.uint8), sources[name][layer_id].view(torch.uint8)), (layer_id, name)
        cache.release_prefill_layer(layer_id)


@cuda
@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize("async_copy", [False, True, "engine"])
def test_predicted_prefetch_then_fixup_keeps_every_routed_expert(async_copy, defer, monkeypatch):
    """A layer's routed experts are resident with their bytes after the predicted prefetch (copy stream) and the
    fixup copy of what the prediction missed (in stream, or on the copy stream with ``async_copy`` until
    ``wait_prefill_fix``: FREETOKEN_PREFILL_COPY_OVERLAP); the prefetch never takes a slot of the layer still
    computing; the prefill's own slots end demoted, and the maps stay each other's inverse. ``defer``
    (FREETOKEN_PREFILL_PREFETCH_DEFER): the copy engine's part is queued once the layer's GEMMs are. ``engine``: both
    copies in the copy engine's batches (FREETOKEN_PREFILL_ENGINE_ROWS)."""
    from freetoken.moe import offload_cache as oc

    monkeypatch.setattr(oc, "_PREFETCH_DEFER", defer)
    engine = async_copy == "engine"
    if engine:
        if torch.version.hip is None:
            pytest.skip("ROCm only")
        from freetoken.kernel.ordered_copy import ManyCopies, OrderedCopier

        flags = torch.zeros(64, dtype=torch.int64).pin_memory()
        many = ManyCopies(flags.data_ptr() + 128, flags.data_ptr() + 128, OrderedCopier(flags.data_ptr()))
        if not many.ok:
            pytest.skip("no batch call in this runtime")
        monkeypatch.setattr(oc, "_ENGINE_ROWS", 1)
        monkeypatch.setattr(oc.prefill_hooks, "EXPERT_MANY", [many])

    dev = torch.device("cuda")
    L, E, S = 3, 16, 40
    g = torch.Generator().manual_seed(4)

    def rand(*shape, dtype=torch.uint8):
        n = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
        return torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g).view(dtype).view(*shape)

    sources = {
        "gate_up_packed": [rand(E, 1024, 256) for _ in range(L)],
        "gate_up_scale": [rand(E, 1024, 32) for _ in range(L)],
        "gate_up_global": [rand(E, 1024, dtype=torch.float32) for _ in range(L)],
        "down_packed": [rand(E, 512, 512) for _ in range(L)],
        "down_scale": [rand(E, 512, 64) for _ in range(L)],
        "down_global": [rand(E, 512, dtype=torch.float32) for _ in range(L)],
    }
    sources = {n: [t.pin_memory() for t in v] for n, v in sources.items()}
    cache = oc.OffloadMoeCache(num_layers=L, num_experts=E, cache_size=S, device=dev, quant_format="nvfp4",
                               prefill_overlap=True, prefill_hit_d2d=True)
    cache.set_bank_sources(sources)
    cache.reset()

    def check(layer, experts):
        row = cache.slot_for_id[layer]
        for e in experts:
            s = int(row[e])
            assert s >= 0, (layer, e)
            for name in cache.bank_schema:
                assert torch.equal(cache.bank_caches[name][s].cpu().view(torch.uint8),
                                   sources[name][layer][e].view(torch.uint8)), (layer, e, name)

    def ids(experts):
        return torch.tensor(experts, dtype=torch.int32, device=dev).view(-1, 1)

    routed0 = [0, 1, 2, 3, 5, 8, 13]
    predicted = torch.tensor([[1, 2, 4, 6, 7], [9, 10, 11, 12, 14]], dtype=torch.int64, device=dev)
    row0 = cache.ensure_prefill_routed(0, ids(routed0), (1, predicted), async_copy=bool(async_copy))
    if async_copy:
        cache.wait_prefill_fix()  # the checks below read on the current stream
    if defer and not engine:
        assert cache._prefetch_deferred is not None and 1 not in cache._prefill_prefetch
        cache._flush_prefetch()  # what demote_prefill_slots does once the layer's GEMMs are queued
    slots0 = {int(row0[e]) for e in routed0}
    pf_slots = {int(s) for s in cache._prefill_prefetch[1][1] if int(s) >= 0}
    assert len(pf_slots) == 10  # none of layer 1's experts was resident
    assert not pf_slots & slots0  # layer 0's routed slots are in use by its GEMMs
    check(0, routed0)
    cache.demote_prefill_slots()
    routed1 = [1, 2, 3, 4, 7, 15]  # 3 and 15 were not predicted
    cache.ensure_prefill_routed(1, ids(routed1), async_copy=bool(async_copy))
    if engine:
        assert isinstance(cache._prefill_prefetch.get(1, cache._prefill_fix_event), int)
    if async_copy:
        cache.wait_prefill_fix()
    assert int(cache.num_indices) == 2
    if not async_copy:
        torch.cuda.synchronize()
    check(1, routed1)
    cache.demote_prefill_slots()
    assert all(int(cache.usage[int(cache.slot_for_id[1, e])]) == 0 for e in routed1)  # all brought in by this prefill
    assert not cache._prefill_prefetch
    for s in range(S):
        i = int(cache.id_of_slot[s])
        if i >= 0:
            assert int(cache.slot_for_id.view(-1)[i]) == s
    for layer in range(L):
        for e in range(E):
            s = int(cache.slot_for_id[layer, e])
            if s >= 0:
                assert int(cache.id_of_slot[s]) == layer * E + e


@cuda
@pytest.mark.parametrize("dma", [True, False])
def test_the_next_plan_leaves_the_running_prefetch_its_own_list(dma, monkeypatch):
    """With ``async_copy`` a layer plans its slots while the copies predicted for it are still under way: that plan's own
    predictions must not overwrite the list those copies are read from."""
    from freetoken.moe import offload_cache as oc

    dev = torch.device("cuda")
    L, E, S = 4, 16, 60
    g = torch.Generator().manual_seed(9)
    sizes = {"gate_up_packed": (1024, 256), "gate_up_scale": (1024, 32), "gate_up_global": (4096,),
             "down_packed": (512, 512), "down_scale": (512, 64), "down_global": (2048,)}
    sources = {n: [torch.randint(0, 256, (E, *s), dtype=torch.uint8, generator=g).pin_memory() for _ in range(L)]
               for n, s in sizes.items()}
    cache = oc.OffloadMoeCache(num_layers=L, num_experts=E, cache_size=S, device=dev, quant_format="nvfp4",
                               prefill_overlap=True, prefill_hit_d2d=True)
    cache.set_bank_sources(sources)
    cache.reset()
    cache.prefetch_dma = dma
    busy, launch = torch.randn(4096, 4096, device=dev), cache._launch_prefetch

    def late(layer_id, slot_of):  # the copy stream has other work first
        with torch.cuda.stream(cache.prefill_copy_stream):
            for _ in range(20):
                busy @ busy
        launch(layer_id, slot_of)

    monkeypatch.setattr(cache, "_launch_prefetch", late)
    routed = [[0, 1, 2, 3], [4, 5, 6, 7, 8, 9], [10, 11], [1, 3, 5, 12, 14]]
    for _ in range(2):  # the first round compiles the kernels, long enough for every copy to end
        cache.reset()
        got = []
        for layer in range(L):
            ahead = (layer + 1, torch.tensor(routed[layer + 1], device=dev).view(-1, 1)) if layer + 1 < L else None
            ids = torch.tensor(routed[layer], dtype=torch.int32, device=dev).view(-1, 1)
            row = cache.ensure_prefill_routed(layer, ids, ahead, async_copy=True)
            cache.wait_prefill_fix()
            slots = row[ids.view(-1).long()].long()
            got.append({n: cache.bank_caches[n][slots] for n in sizes})  # what the layer's GEMMs read
            cache.demote_prefill_slots()
        torch.cuda.synchronize()
    for layer in range(L):
        for n in sizes:
            assert torch.equal(got[layer][n].cpu().view(torch.uint8), sources[n][layer][routed[layer]].view(torch.uint8)), (layer, n)


def test_path_is_decided_once_per_forward_for_every_layer(monkeypatch):
    """The first MoE layer decides from the chunk length; later layers, the MTP head's (one row a request) included,
    follow it: after a full-layer chunk the last layer has queued the head's experts into a double buffer."""
    from types import SimpleNamespace

    from freetoken.layers import moe
    from freetoken.layers.moe import OffloadMoELayer

    monkeypatch.setattr(moe, "_PREFILL_CACHED_SET", None)  # the default threshold, whatever FREETOKEN_PREFILL_CACHED_MAX says

    all_ok, holds_all = [True], [False]
    cache = SimpleNamespace(prefill_chunk_cached=False, prefill_cached_all_ok=lambda: all_ok[0],
                            begin_cached_chunk=lambda cached: None, prefill_needs_no_copy=lambda: holds_all[0])
    method = SimpleNamespace(kernel=SimpleNamespace(supports_prefill_slot_map=True))

    def layer(i):
        return SimpleNamespace(offload_cache=cache, layer_id=i, prefill_cached_default=True, quant_method=method)

    decide = OffloadMoELayer.prefill_cached
    assert not decide(layer(0), 4096) and not decide(layer(47), 4096) and not decide(layer(48), 1)
    assert decide(layer(0), 200) and decide(layer(47), 200) and decide(layer(48), 1)
    holds_all[0] = True  # a slot for every expert: nothing to copy, whatever the length, unless a limit is set
    assert decide(layer(0), 16384) and decide(layer(47), 16384)
    monkeypatch.setattr(moe, "_PREFILL_CACHED_SET", 2400)
    assert not decide(layer(0), 16384) and decide(layer(0), 2400)
    monkeypatch.setattr(moe, "_PREFILL_CACHED_SET", None)
    all_ok[0] = False  # a CPU or unpinned layer anywhere: no layer takes it
    assert not decide(layer(0), 200) and not decide(layer(48), 1)


def test_threshold_is_the_expert_kernels_own_unless_set(monkeypatch):
    """Unset, the threshold is the expert kernel's ``prefill_cached_max`` (NVFP4's 2400) or PREFILL_CACHED_DEFAULT
    (EXL3's); FREETOKEN_PREFILL_CACHED_MAX overrides both; a layer whose model predicts nothing takes 0."""
    from types import SimpleNamespace

    from freetoken.layers import moe
    from freetoken.layers.quantization.moe.exl3 import TritonExl3MoEKernel
    from freetoken.layers.quantization.moe.nvfp4 import TritonNvfp4MoEKernel

    def experts(kernel, predicts=True):
        return SimpleNamespace(prefill_cached_default=predicts, quant_method=SimpleNamespace(kernel=kernel))

    monkeypatch.setattr(moe, "_PREFILL_CACHED_SET", None)
    assert moe.prefill_cached_limit(experts(TritonNvfp4MoEKernel)) == 2400
    assert moe.prefill_cached_limit(experts(TritonExl3MoEKernel)) == moe.PREFILL_CACHED_DEFAULT == 1280
    assert moe.prefill_cached_limit(experts(TritonNvfp4MoEKernel, predicts=False)) == 0
    assert moe.prefill_cached_limit(SimpleNamespace(prefill_cached_default=True)) == 1280  # no quant method
    monkeypatch.setattr(moe, "_PREFILL_CACHED_SET", 900)
    assert moe.prefill_cached_limit(experts(TritonNvfp4MoEKernel)) == 900
    assert moe.prefill_cached_limit(experts(TritonExl3MoEKernel, predicts=False)) == 900
