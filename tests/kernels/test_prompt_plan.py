"""FREETOKEN_PROMPT_PLAN: the one-launch plan and align of a prompt layer against the Triton launches they stand for."""
from __future__ import annotations

import types

import pytest
import torch

from freetoken.utils.arch import get_rocm_gfx_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not (get_rocm_gfx_arch() or "").startswith("gfx11"), reason="needs a gfx11 GPU")
E, LAYERS = 256, 6


def _cache(slots: int, seed: int, resident: float = 1.0):
    dev, g = torch.device("cuda"), torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.randperm(LAYERS * E, device=dev, generator=g)[: int(slots * resident)].int()
    places = torch.randperm(slots, device=dev, generator=g)[: ids.numel()]
    owner = torch.full((slots,), -1, dtype=torch.int32, device=dev)
    owner[places] = ids
    slot = torch.full((LAYERS * E,), -1, dtype=torch.int32, device=dev)
    slot[ids.long()] = places.int()
    i32, i64 = (lambda n: torch.full((n,), -7, dtype=torch.int32, device=dev)), (lambda n: torch.zeros(n, dtype=torch.int64, device=dev))
    usage = torch.randint(0, 1480, (slots,), device=dev, generator=g)  # decode's hits are stamped ahead of the clock
    usage[owner < 0] = 0
    return types.SimpleNamespace(num_experts=E, cache_size=slots, slot_for_id=slot.view(LAYERS, E), id_of_slot=owner, usage=usage,
                                 step=torch.tensor(1000, device=dev), evict_slots=i32(slots), src_indices=i32(slots), num_indices=i64(1),
                                 _prefill_masks=torch.zeros(2 * E, dtype=torch.int8, device=dev),
                                 _prefill_miss=torch.empty(2 * E, dtype=torch.int8, device=dev), _prefill_keys=i64(slots),
                                 _prefill_pf_idx=i32(2 * E), _prefill_pf_num=i64(1))


def _state(c, fix, ahead):
    n, m = int(c.num_indices), int(c._prefill_pf_num)
    return (c.slot_for_id, c.id_of_slot, c.usage, c.step, fix, ahead, c.evict_slots[:n], c.src_indices[:n], c._prefill_pf_idx[:m],
            c._prefill_pf_idx[E : E + m])


@pytest.mark.parametrize("slots, resident", [(512, 1.0), (600, 0.5), (1000, 1.0), (1400, 0.9)])
def test_plan_leaves_the_state_of_the_triton_launches(slots, resident):
    from freetoken.kernel import prompt_plan as P
    from freetoken.moe.offload_kernels import prefill_demote, prefill_routed_plan

    dev = torch.device("cuda")
    old, new = (_cache(slots, slots, resident) for _ in range(2))
    g = torch.Generator(device="cuda").manual_seed(1)
    host = torch.empty(1 + 2 * E, dtype=torch.int32, pin_memory=True)
    before = {"old": [], "new": []}
    for call in range(24):
        layer = call % LAYERS
        nxt = layer + 1 if layer + 1 < LAYERS else -1
        rows = [1, 7, 40, 300][call % 4]
        ids = torch.randint(0, [E, 60][call % 2], (rows, 8), device=dev, dtype=torch.int32, generator=g)
        pred = torch.randint(0, E, (rows, 8), device=dev, generator=g) if nxt >= 0 else None
        states = []
        for name, c in (("old", old), ("new", new)):
            fix, ahead = (torch.empty(E, dtype=torch.int32, device=dev) for _ in range(2))
            if name == "old":
                prefill_demote(c, before[name])
                prefill_routed_plan(c, layer, ids, nxt, pred, fix, ahead)
            else:
                P.plan(c, layer, ids, nxt, pred, fix, ahead, before[name], host)
                torch.cuda.synchronize()
                m = int(host[0])
                assert m == int(c._prefill_pf_num)
                assert torch.equal(host[1 : 1 + m], c._prefill_pf_idx[:m].cpu()) and torch.equal(host[1 + E : 1 + E + m], c._prefill_pf_idx[E : E + m].cpu())
            states.append(_state(c, fix, ahead))
            before[name] = [fix, ahead] if call % 3 else []
        for a, b in zip(*states):
            assert torch.equal(a, b)


@pytest.mark.parametrize("rows, mapped", [(1, True), (31, False), (32, True), (33, True), (368, True), (1124, False), (2048, True)])
def test_align_gives_each_expert_its_routes(rows, mapped):
    from freetoken.kernel import prompt_plan as P
    from freetoken.kernel.triton.moe_align import moe_align_block_size

    dev, g = torch.device("cuda"), torch.Generator(device="cuda").manual_seed(rows)
    ids = (torch.rand(rows, 8, device=dev, generator=g) ** 2 * E).int()  # uneven, as real routing is
    slot = torch.randperm(5000, device=dev, generator=g)[:E].int() if mapped else None
    got, want = P.align(ids, 64, slot), moe_align_block_size(ids, 64, E)
    assert [t.shape for t in got] == [t.shape for t in want]
    n = int(want[2])
    assert int(got[2]) == n
    owner = want[1][: n // 64].long()
    assert torch.equal(got[1][: n // 64], owner.int() if slot is None else slot[owner])
    assert torch.equal(got[0][:n].view(-1, 64) >= rows * 8, want[0][:n].view(-1, 64) >= rows * 8)  # the pads are the last of a block
    for e in range(0, E, 5):
        mine = lambda t: t[:n].view(-1, 64)[owner == e].reshape(-1).sort().values
        assert torch.equal(mine(got[0]), mine(want[0]))
