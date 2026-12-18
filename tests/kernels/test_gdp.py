"""Kernel pin: Mistral 5 Nano GDP recurrent decode and chunked prefill vs eager fp32 reference."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

H, K, V, NHH = 2, 128, 64, 3
SCALE = K**-0.5


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)


def _reference(q, k, v, g, beta, h0):
    """q [T,H,K], k [T,H,NHH,K], v [T,H,NHH,V], g [T,H], beta [T,H,NHH], h0 [H,V,K] fp32."""
    T = q.shape[0]
    qn = _l2norm(q.float()) * SCALE
    kn = _l2norm(k.float())
    s = h0.clone().float()
    outs = []
    for t in range(T):
        s = s * torch.exp(g[t].float()).view(H, 1, 1)
        for hh in range(NHH):
            pred = torch.einsum("hvk,hk->hv", s, kn[t, :, hh, :])
            delta = beta[t, :, hh].float().view(H, 1) * (v[t, :, hh, :].float() - pred)
            s = s + delta.unsqueeze(-1) * kn[t, :, hh, :].unsqueeze(-2)
        outs.append(torch.einsum("hvk,hk->hv", s, qn[t]))
    return torch.stack(outs), s


def _make(T: int, seed: int, device="cuda"):
    torch.manual_seed(seed)
    mk = lambda *s: torch.randn(*s, device=device, dtype=torch.bfloat16) * 0.2
    q = mk(T, H, K)
    k = mk(T, H, NHH, K)
    v = mk(T, H, NHH, V)
    g = -torch.rand(T, H, device=device, dtype=torch.float32) * 0.2
    beta = torch.sigmoid(torch.randn(T, H, NHH, device=device, dtype=torch.float32))
    h0 = torch.randn(H, V, K, device=device, dtype=torch.float32) * 0.05
    return q, k, v, g, beta, h0


def _check(ours, ref, tag, atol):
    err = (ours.float() - ref.float()).abs().max().item()
    scale = ref.float().abs().max().item() + 1e-8
    assert err <= atol, f"{tag}: max abs err {err:.5f} (scale {scale:.3f}, tol {atol})"
    return err, err / scale


def test_gdp_recurrent_matches_reference():
    from freetoken.kernel.triton.gdp import gdp_recurrent

    T, seed = 1, 0
    q, k, v, g, beta, h0 = _make(T, seed)
    ref_out, ref_state = _reference(q, k, v, g, beta, h0)
    pool = torch.zeros(3, H, V, K, device="cuda", dtype=torch.float32)
    pool[1] = h0
    indices = torch.tensor([1], device="cuda", dtype=torch.int32)
    out = gdp_recurrent(
        q[:, :, None, :].expand(T, H, 1, K).contiguous()[:, :, 0, :],
        k, v, g, beta, pool, indices, scale=SCALE,
    )
    _check(out[0], ref_out[0], "recurrent out", 2e-2)
    _check(pool[1], ref_state, "recurrent state", 2e-2)
    assert pool[0].abs().max().item() == 0.0 and pool[2].abs().max().item() == 0.0


@pytest.mark.parametrize("T", [1, 2, 40])
def test_gdp_chunk_prefill_matches_reference(T):
    from freetoken.kernel.triton.gdp import gdp_chunk_prefill

    q, k, v, g, beta, h0 = _make(T, seed=T + 1)
    ref_out, ref_state = _reference(q, k, v, g, beta, h0)
    pool = torch.zeros(2, H, V, K, device="cuda", dtype=torch.float32)
    pool[1] = h0
    indices = torch.tensor([1], device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, T], device="cuda", dtype=torch.int32)
    out = gdp_chunk_prefill(q, k, v, g, beta, pool, indices, cu, scale=SCALE)
    _check(out, ref_out, "chunk out", 5e-2)
    _check(pool[1], ref_state, "chunk state", 5e-2)


def test_gdp_chunk_prefill_varlen_two_sequences():
    from freetoken.kernel.triton.gdp import gdp_chunk_prefill

    lens = [5, 7]
    seqs = [_make(n, seed=10 + i) for i, n in enumerate(lens)]
    q = torch.cat([s[0] for s in seqs])
    k = torch.cat([s[1] for s in seqs])
    v = torch.cat([s[2] for s in seqs])
    g = torch.cat([s[3] for s in seqs])
    beta = torch.cat([s[4] for s in seqs])
    pool = torch.zeros(3, H, V, K, device="cuda", dtype=torch.float32)
    pool[2] = seqs[0][5]
    pool[0] = seqs[1][5]
    cu = torch.tensor([0, lens[0], sum(lens)], device="cuda", dtype=torch.int32)
    indices = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
    out = gdp_chunk_prefill(q, k, v, g, beta, pool, indices, cu, scale=SCALE)
    off = 0
    for i, (s, slot) in enumerate(zip(seqs, (2, 0))):
        ref_out, ref_state = _reference(*s)
        _check(out[off:off + lens[i]], ref_out, f"varlen seq{i} out", 5e-2)
        _check(pool[slot], ref_state, f"varlen seq{i} state", 5e-2)
        off += lens[i]
    assert pool[1].abs().max().item() == 0.0


def test_gdp_prefill_then_recurrent_continuity():
    from freetoken.kernel.triton.gdp import gdp_chunk_prefill, gdp_recurrent

    T0, T1, seed = 40, 3, 2
    q, k, v, g, beta, h0 = _make(T0 + T1, seed)
    ref_out, ref_state = _reference(q, k, v, g, beta, h0)
    pool = torch.zeros(1, H, V, K, device="cuda", dtype=torch.float32)
    pool[0] = h0
    indices = torch.tensor([0], device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, T0], device="cuda", dtype=torch.int32)
    out0 = gdp_chunk_prefill(
        q[:T0], k[:T0], v[:T0], g[:T0], beta[:T0], pool, indices, cu, scale=SCALE,
    )
    outs = [out0]
    for t in range(T0, T0 + T1):
        outs.append(gdp_recurrent(
            q[t:t + 1], k[t:t + 1], v[t:t + 1], g[t:t + 1], beta[t:t + 1],
            pool, indices, scale=SCALE,
        ))
    got = torch.cat(outs, dim=0)
    _check(got, ref_out, "prefill+decode out", 5e-2)
    _check(pool[0], ref_state, "prefill+decode state", 5e-2)


def test_gdp_prefill_track_snapshot_restore_bit_exact():
    from freetoken.kernel.triton.gdp import gdp_chunk_prefill

    boundary, total, seed = 64, 100, 11
    q, k, v, g, beta, h0 = _make(total, seed)
    indices = torch.tensor([1], device="cuda", dtype=torch.int32)
    cu_full = torch.tensor([0, total], device="cuda", dtype=torch.int32)
    cu_head = torch.tensor([0, boundary], device="cuda", dtype=torch.int32)
    cu_tail = torch.tensor([0, total - boundary], device="cuda", dtype=torch.int32)

    pool = torch.zeros(3, H, V, K, device="cuda", dtype=torch.float32)
    pool[1] = h0
    snap = torch.zeros(2, H, V, K, device="cuda", dtype=torch.float32)
    snap_dst = torch.tensor([0], device="cuda", dtype=torch.int32)
    snap_pos = torch.tensor([boundary], device="cuda", dtype=torch.int32)
    out_full = gdp_chunk_prefill(
        q, k, v, g, beta, pool, indices, cu_full, scale=SCALE,
        snap_state=snap, snap_dst=snap_dst, snap_pos=snap_pos,
    )

    head_pool = torch.zeros(1, H, V, K, device="cuda", dtype=torch.float32)
    head_pool[0] = h0
    head_idx = torch.tensor([0], device="cuda", dtype=torch.int32)
    out_head = gdp_chunk_prefill(
        q[:boundary], k[:boundary], v[:boundary], g[:boundary], beta[:boundary],
        head_pool, head_idx, cu_head, scale=SCALE,
    )
    assert torch.equal(snap[0], head_pool[0]), "snapshot state differs from the true boundary state"

    cont_pool = torch.zeros(4, H, V, K, device="cuda", dtype=torch.float32)
    cont_pool[2] = snap[0]
    cont_idx = torch.tensor([2], device="cuda", dtype=torch.int32)
    out_tail = gdp_chunk_prefill(
        q[boundary:], k[boundary:], v[boundary:], g[boundary:], beta[boundary:],
        cont_pool, cont_idx, cu_tail, scale=SCALE,
    )
    assert torch.equal(out_full[:boundary], out_head)
    assert torch.equal(out_full[boundary:], out_tail), "restored continuation output differs"
    assert torch.equal(pool[1], cont_pool[2]), "restored continuation state differs"


def test_gdp_chunk_prefill_tile_and_warps_match_default():
    """FREETOKEN_GDP_PREFILL_BV / _WARPS: other V tiles and warps give the same recurrence."""
    from freetoken.kernel.triton.gdp import gdp_chunk_prefill

    T, seed = 40, 21
    q, k, v, g, beta, h0 = _make(T, seed)
    indices = torch.tensor([0], device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, T], device="cuda", dtype=torch.int32)

    def run(**kw):
        pool = torch.zeros(1, H, V, K, device="cuda", dtype=torch.float32)
        pool[0] = h0
        out = gdp_chunk_prefill(q, k, v, g, beta, pool, indices, cu, scale=SCALE, **kw)
        return out, pool[0]

    out_ref, state_ref = run()
    for bv in (8, 16, 32):
        for warps in (1, 2, 4):
            out, state = run(bv=bv, num_warps=warps)
            if warps == 1:
                # BV only splits the independent V columns: the same bits
                assert torch.equal(out, out_ref) and torch.equal(state, state_ref), (bv, warps)
            else:
                od = (out.float() - out_ref.float()).abs().max().item()
                sd = (state - state_ref).abs().max().item()
                assert od <= 1e-2 and sd <= 1e-5, (bv, warps, od, sd)


def test_gdp_recurrent_tile_and_warps_match_default():
    """FREETOKEN_GDP_DECODE_BV / _WARPS: other V tiles and warps decode the same recurrence."""
    from freetoken.kernel.triton.gdp import gdp_recurrent

    T, seed = 1, 22
    q, k, v, g, beta, h0 = _make(T, seed)
    indices = torch.tensor([0], device="cuda", dtype=torch.int32)

    def run(**kw):
        pool = torch.zeros(1, H, V, K, device="cuda", dtype=torch.float32)
        pool[0] = h0
        out = gdp_recurrent(q, k, v, g, beta, pool, indices, scale=SCALE, **kw)
        return out, pool[0]

    out_ref, state_ref = run()
    for bv in (8, 16, 32):
        for warps in (1, 2, 4):
            out, state = run(bv=bv, num_warps=warps)
            od = (out.float() - out_ref.float()).abs().max().item()
            sd = (state - state_ref).abs().max().item()
            assert od <= 1e-2 and sd <= 1e-5, (bv, warps, od, sd)


def test_gdp_verify_stash_and_replay_commit_bit_exact():
    """GDP verify forward (rows_per_req tokens a request, live state untouched, stash written) and the
    replay commit equal sequential ``gdp_recurrent`` token for token, bit for bit."""
    from freetoken.kernel.triton.gdp import gdp_recurrent, gdp_state_replay, gdp_verify

    bs, steps, max_bs, layers, slots = 2, 4, 3, 2, 5
    total = bs * steps
    q, k, v, g, beta, _ = _make(total, 31)
    state = torch.randn(layers, slots, H, V, K, device="cuda", dtype=torch.float32) * 0.05
    state_live = state[0].clone()
    state[1] = torch.randn(H, V, K, device="cuda", dtype=torch.float32) * 0.05
    idx = torch.tensor([1, 3], device="cuda", dtype=torch.int32)
    stash = (
        torch.zeros(max_bs, steps, H, NHH, K, device="cuda", dtype=torch.bfloat16),
        torch.zeros(max_bs, steps, H, NHH, V, device="cuda", dtype=torch.bfloat16),
        torch.zeros(max_bs, steps, H, device="cuda", dtype=torch.float32),
        torch.zeros(max_bs, steps, H, NHH, device="cuda", dtype=torch.float32),
    )
    out = gdp_verify(q, k, v, g, beta, state[0], idx, stash, scale=SCALE, rows_per_req=steps)
    assert torch.equal(state[0], state_live), "verify wrote the live state"
    # reference: sequential decode steps over a cloned state
    ref_state = state[0].clone()
    for t in range(steps):
        sel = torch.arange(t, total, steps, device="cuda")
        o = gdp_recurrent(q.index_select(0, sel), k.index_select(0, sel), v.index_select(0, sel),
                          g.index_select(0, sel), beta.index_select(0, sel), ref_state, idx, scale=SCALE)
        assert torch.equal(out.index_select(0, sel), o), f"verify out row {t}"
    # stash copies raw inputs
    assert torch.equal(stash[0][:bs], k.view(bs, steps, H, NHH, K))
    assert torch.equal(stash[1][:bs], v.view(bs, steps, H, NHH, V))
    assert torch.equal(stash[2][:bs], g.view(bs, steps, H))
    assert torch.equal(stash[3][:bs], beta.view(bs, steps, H, NHH))
    # commit 2 rows for request 0 and 4 for request 1, all layers in one replay launch
    st_full = tuple(torch.stack([t, torch.zeros_like(t)]) for t in stash)
    state_commit = torch.stack([state[0].clone(), state[1].clone()])
    meta = torch.tensor([[0, 1], [1, 3], [2, 4]], device="cuda", dtype=torch.int32)
    gdp_state_replay(state_commit, st_full, meta, scale=SCALE)
    ref2 = state[0].clone()
    for req_i, cnt in ((0, 2), (1, 4)):
        slot = torch.tensor([int(idx[req_i])], device="cuda", dtype=torch.int64)
        cur = ref2[slot].clone()
        for t in range(cnt):
            row = req_i * steps + t
            gdp_recurrent(q[row:row + 1], k[row:row + 1], v[row:row + 1], g[row:row + 1], beta[row:row + 1],
                          cur, torch.tensor([0], device="cuda", dtype=torch.int32), scale=SCALE)
        ref2[slot] = cur
    assert torch.equal(state_commit[0], ref2), "replay commit state differs"
    assert torch.equal(state_commit[1], state[1]), "layer 1 changed without stashed rows"
