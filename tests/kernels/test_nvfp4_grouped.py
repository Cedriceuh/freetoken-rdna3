"""FREETOKEN_NVFP4_GROUPED: the decode experts computed once for the rows that share them (kernel/nvfp4_grouped.py)
against the fp64 result and the Triton GEMVs' error, a row's bits independent of the other rows, and the slot map."""

from __future__ import annotations

import pytest
import torch

from freetoken.utils.arch import get_rocm_gfx_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not (get_rocm_gfx_arch() or "").startswith("gfx11"),
                                reason="needs a gfx11 GPU")
CODES = [0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6]


def _bank(S: int, N: int, K: int, g: torch.Generator):
    # e4m3 scales, subnormals included, no NaN
    scale = torch.randint(0, 0x60, (S, N, K // 16), dtype=torch.uint8, generator=g).cuda().view(torch.float8_e4m3fn)
    return (torch.randint(0, 256, (S, N, K // 2), dtype=torch.uint8, generator=g).cuda(), scale,
            (torch.rand(S, N, generator=g) * 1e-2 + 1e-3).cuda())


def _dense(bank, slot: int) -> torch.Tensor:
    q = bank[0][slot].long()
    w = torch.stack((q & 15, q >> 4), -1).flatten(1)
    return (torch.tensor(CODES, dtype=torch.float64, device="cuda")[w]
            * bank[1][slot].double().repeat_interleave(16, 1) * bank[2][slot].double()[:, None])


@pytest.mark.parametrize("H,I", [(2048, 288), (2048, 224), (2048, 512), (2560, 352), (2560, 160)])
def test_against_fp64(H, I):
    from freetoken.kernel import nvfp4_grouped as ng

    g = torch.Generator().manual_seed(I)
    S, M, top_k = 24, 24, 8
    gu, dn = _bank(S, 2 * I, H, g), _bank(S, H, I, g)
    x = torch.randn(M, H, generator=g).to(torch.bfloat16).cuda()
    ids = torch.stack([torch.randperm(S, generator=g)[:top_k] for _ in range(M)]).to(torch.int32).cuda()
    tw = torch.rand(M, top_k, generator=g).cuda()
    h = ng.gate_up_act(x, *gu, ids)
    out = ng.down(h, *dn, ids, tw)
    ulp = 2.0 ** -8
    for r in range(0, M * top_k, 7):
        slot = int(ids.view(-1)[r])
        w = _dense(gu, slot)
        y = w @ x[r // top_k].double()
        want = torch.nn.functional.silu(y[:I]) * y[I:]
        slack = (w.abs() @ x[r // top_k].double().abs())  # what cancels in the sums
        tol = 4 * ulp * want.abs() + 4 * ulp * (y[:I].abs() + 1) * y[I:].abs() + 1e-5 * slack[:I] * slack[I:].clamp(min=1)
        assert bool(((h[r].double() - want).abs() <= tol).all()), r
        w = _dense(dn, slot)
        want = (w @ h[r].double()) * float(tw.view(-1)[r])
        tol = 2 * ulp * want.abs() + 1e-5 * (w.abs() @ h[r].double().abs())
        assert bool(((out.view(-1, H)[r].double() - want).abs() <= tol).all()), r


@pytest.mark.parametrize("experts", [1, 9, 64])
def test_rows_do_not_depend_on_each_other(experts):
    """Every number of rows, every sharing: the bits of a row are those it has alone; ids through a slot map too."""
    from freetoken.kernel import nvfp4_grouped as ng

    g = torch.Generator().manual_seed(experts)
    H, I, top_k = 2048, 288, min(8, experts)
    S = 64
    gu, dn = _bank(S, 2 * I, H, g), _bank(S, H, I, g)
    M = 256 // top_k if top_k > 4 else 40
    x = torch.randn(M, H, generator=g).to(torch.bfloat16).cuda()
    ids = torch.stack([torch.randperm(experts, generator=g)[:top_k] for _ in range(M)]).to(torch.int32).cuda()
    tw = torch.rand(M, top_k, generator=g).cuda()
    slot_map = torch.randperm(S, generator=g).to(torch.int32).cuda()

    def run(rows, ids, m=None):
        h = ng.gate_up_act(x[rows], *gu, ids[rows], m)
        return h.view(-1, top_k, I), ng.down(h, *dn, ids[rows], tw[rows], m)

    alone = [run(slice(i, i + 1), ids) for i in range(M)]
    h1, d1 = (torch.cat([a[k] for a in alone]) for k in (0, 1))
    for rows in (2, 4, 5, 13, 24, M):
        h, d = run(slice(0, rows), ids)
        assert torch.equal(h, h1[:rows]) and torch.equal(d, d1[:rows]), rows
    h, d = run(slice(0, M), ids, slot_map)
    h2, d2 = run(slice(0, M), slot_map[ids.long()])
    assert torch.equal(h, h2) and torch.equal(d, d2)


@pytest.mark.parametrize("I", [512, 288, 224])
@pytest.mark.parametrize("experts", [9, 64])
def test_one_launch(I, experts):
    """Both projections with the epilogue in one launch: the bits of the two launches, the counters left zero."""
    from freetoken.kernel import nvfp4_grouped as ng

    g = torch.Generator().manual_seed(experts)
    H, top_k, S = 2048, 8, 64
    gu, dn = _bank(S, 2 * I, H, g), _bank(S, H, I, g)
    slot_map = torch.randperm(S, generator=g).to(torch.int32).cuda()
    for M in (1, 2, 4, 7, 13, 24, 32) * 3:
        x = torch.randn(M, H, generator=g).to(torch.bfloat16).cuda()
        ids = torch.stack([torch.randperm(experts, generator=g)[:top_k] for _ in range(M)]).to(torch.int32).cuda()
        tw, gate = torch.rand(M, top_k, generator=g).cuda(), torch.rand(M, generator=g).cuda()
        shared = torch.randn(M, H, generator=g).to(torch.bfloat16).cuda()
        want = ng.down(ng.gate_up_act(x, *gu, ids, slot_map), *dn, ids, tw, slot_map, (shared, gate))
        assert want.shape == (M, H)
        assert torch.equal(ng.experts(x, gu, dn, ids, tw, slot_map, (shared, gate)), want), M
        assert int(ng._done(x.device).abs().sum()) == 0


@pytest.mark.parametrize("I", [512, 288])
@pytest.mark.parametrize("globals_too", [True, False])
@pytest.mark.parametrize("missing", [0, 1, 7, 40])
def test_missing_experts_come_from_host_memory(I, globals_too, missing):
    """Slots being filled: the bits of an up-to-date cache, and every row of the experts read stored in their slots."""
    from freetoken.kernel import nvfp4_grouped as ng

    g = torch.Generator().manual_seed(missing)
    H, top_k, S, M = 2048, 8, 48, 7
    roles = ("gate_up", "gate_up_scale", "gate_up_global", "down", "down_scale", "down_global")
    full = [*_bank(S, 2 * I, H, g), *_bank(S, H, I, g)]
    host_row = torch.randperm(S, generator=g).to(torch.int32)  # a slot's row in the host banks
    order = torch.argsort(host_row)
    host = [t.cpu()[order].contiguous().pin_memory() for t in full]
    ids = torch.stack([torch.randperm(40, generator=g)[:top_k] for _ in range(M)]).to(torch.int32).cuda()
    used = ids.unique()
    gone = used[torch.randperm(used.numel(), generator=g).cuda()[:missing]]
    slots = [t.clone() for t in full]
    for role, t in zip(roles, slots):
        if globals_too or not role.endswith("global"):
            t.view(torch.uint8)[gone.long()] = 0x33
    room = torch.full((M * top_k,), 5, dtype=torch.int32)  # entries past the count mean nothing
    evict, src = room.clone(), room.clone()
    evict[: gone.numel()], src[: gone.numel()] = gone.cpu(), host_row[gone.cpu().long()]
    plan = (evict.cuda(), src.cuda(), torch.tensor([gone.numel()], dtype=torch.int64).cuda(),
            torch.tensor([t.data_ptr() for t in host], dtype=torch.int64).cuda())
    misses = plan, {r: (k, 0) for k, r in enumerate(roles) if globals_too or not r.endswith("global")}
    x, shared = (torch.randn(M, H, generator=g).to(torch.bfloat16).cuda() for _ in range(2))
    tw, gate = torch.rand(M, top_k, generator=g).cuda(), torch.rand(M, generator=g).cuda()
    want = ng.experts(x, full[:3], full[3:], ids, tw, None, (shared, gate))
    apart = [t.clone() for t in slots]
    assert torch.equal(ng.experts(x, slots[:3], slots[3:], ids, tw, None, (shared, gate), misses), want)
    h = ng.gate_up_act(x, *apart[:3], ids, misses=misses)
    assert torch.equal(ng.down(h, *apart[3:], ids, tw, epilogue=(shared, gate), misses=misses), want)
    for got in (slots, apart):
        for role, a, b in zip(roles, got, full):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), role
