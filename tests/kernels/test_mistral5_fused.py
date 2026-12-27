"""FREETOKEN_MISTRAL_FUSED kernels (kernel/triton/mistral5_fused.py) against the torch-first ops they replace."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
BF = torch.bfloat16


def _close(new, ref, atol_ulps=2, share=0.99):
    """BF16 outputs of two fp32 sum orders: equal nearly everywhere, a rounding step apart elsewhere."""
    new, ref = new.float(), ref.float()
    assert (new == ref).float().mean().item() >= share
    assert ((new - ref).abs() <= atol_ulps * 2.0**-7 * ref.abs().clamp_min(1e-3)).all()


@pytest.mark.parametrize("rows", [1, 3])
def test_streams_step_matches_wide_residual_ops(rows):
    from freetoken.kernel.triton.mistral5_fused import read_coeffs, streams_step, write_coeffs
    from freetoken.models.mistral5_nano.ops import wide_residual_read, wide_residual_write

    torch.manual_seed(0)
    d, dev = 3072, "cuda"
    s = torch.randn(rows, 3 * d, device=dev).to(BF)
    u, u2 = torch.randn(rows, d, device=dev).to(BF), torch.randn(rows, d, device=dev).to(BF)
    rl, wl, tl = (torch.randn(3, device=dev) for _ in range(3))
    nw = torch.rand(d, device=dev).to(BF)
    ref = wide_residual_write(s, (u + u2), wl, tl, 0.1)
    ref_read = wide_residual_read(ref, rl, nw, 1e-5)
    out, (y,) = streams_step(s.clone(), write=write_coeffs(wl, tl, 0.1), update=u, update2=u2,
                             reads=[(read_coeffs(rl), nw)], eps=1e-5)
    _close(out, ref)
    _close(y, ref_read)


def test_gemv_rows_do_not_depend_on_neighbours():
    from freetoken.kernel.triton.mistral5_fused import gemv, gemv_rows

    torch.manual_seed(1)
    w = torch.randn(1200, 3072, device="cuda").to(BF)
    x = torch.randn(6, 3072, device="cuda").to(BF)
    alone = torch.cat([gemv(x[i:i + 1], w) for i in range(6)])
    assert torch.equal(gemv_rows(x, w), alone)
    _close(alone, (x.float() @ w.float().T).to(BF))


def test_router_topk_matches_the_stable_sort():
    from freetoken.kernel.triton.mistral5_fused import router_topk

    torch.manual_seed(2)
    logits = (torch.randn(4, 512, device="cuda") * 8).round() / 8  # many equal keys
    bias = torch.zeros(512, device="cuda")
    s = torch.sigmoid(logits)
    ids = torch.argsort(-(s + bias), dim=-1, stable=True)[:, :10]
    ref = s.gather(-1, ids)
    ref = ref / ref.sum(-1, keepdim=True) * 2.0
    w, i = router_topk(logits, bias, 10, 2.0)
    assert torch.equal(i.long(), ids)
    torch.testing.assert_close(w, ref, rtol=1e-6, atol=0)


@pytest.mark.parametrize("rows", [1, 4])
def test_sdsa_prep_matches_torch_ops(rows):
    from freetoken.kernel.triton.mistral5_fused import layer_norm, sdsa_prep
    from freetoken.kernel.triton.sdsa import quantize_indexer_q, write_indexer_k_rows
    from freetoken.models.mistral5_nano.attention import _IdxLayerNorm

    torch.manual_seed(3)
    dev, lq, kv, pages = "cuda", 9 * 256, 256, 5
    merged = torch.randn(rows, lq + 2 * kv + 128 + 4, device=dev).to(BF)
    qb = (torch.randn(rows, 512, device=dev) * torch.logspace(-6, 3, 512, device=dev)).to(BF)
    qb[0, :128] = 0  # a head of zeros: the floor's scale
    ln = _IdxLayerNorm(128)
    ln.weight, ln.bias = torch.rand(128, device=dev).to(BF) + 0.5, torch.randn(128, device=dev).to(BF)
    kc, vc = (torch.zeros(pages, 64, 1, kv, device=dev, dtype=BF) for _ in range(2))
    slab = torch.zeros(pages * 64, 132, device=dev, dtype=torch.uint8)
    loc = torch.tensor([300, 7, 64, 191], device=dev, dtype=torch.int32)[:rows]
    q8, w = sdsa_prep(merged, qb, lq, kc, vc, slab, loc, ln.weight, ln.bias, eps=ln.eps, k_floor=1e-4, q_floor=1e-3,
                      weights_scale=512**-0.5)
    i = loc.long()
    assert torch.equal(kc.view(-1, kv)[i], merged[:, lq:lq + kv]) and torch.equal(vc.view(-1, kv)[i], merged[:, lq + kv:lq + 2 * kv])
    assert int((kc.view(-1, kv).abs().sum(1) > 0).sum()) == rows  # no other slot written
    kn = ln.forward(merged[:, lq + 2 * kv:lq + 2 * kv + 128])
    _close(layer_norm(merged[:, lq + 2 * kv:lq + 2 * kv + 128], ln.weight, ln.bias, ln.eps), kn)
    ref = write_indexer_k_rows(layer_norm(merged[:, lq + 2 * kv:lq + 2 * kv + 128], ln.weight, ln.bias, ln.eps), amax_floor=1e-4)
    got = slab[i]
    codes = lambda r: r[:, :128].contiguous().view(torch.float8_e4m3fn).float()  # noqa: E731 (-0 == 0)
    assert torch.equal(codes(got), codes(ref)) and torch.equal(got[:, 128:], ref[:, 128:])
    q_ref, s_ref = quantize_indexer_q(qb.view(rows, 4, 128), amax_floor=1e-3)
    assert torch.equal(q8, q_ref)
    assert torch.equal(w, merged[:, -4:].float() * s_ref * 512**-0.5)


@pytest.mark.parametrize("bs,rows", [(1, 3), (2, 2)])
def test_gdp_steps_match_the_separate_kernels(bs, rows):
    from freetoken.kernel.triton.gdp import gdp_verify
    from freetoken.kernel.triton.mistral5_fused import gdp_step, gdp_verify_step
    from freetoken.layers import GatedRMSNorm

    torch.manual_seed(4)
    dev, h, nh, k, v, n = "cuda", 13, 3, 128, 64, bs * rows
    q, kk, vv = (torch.randn(n, d, device=dev).to(BF) for d in (h * k, h * nh * k, h * nh * v))
    mixed = torch.cat([q, kk, vv], -1)
    gate, dec, beta = (torch.randn(n, d, device=dev).to(BF) for d in (h * v, h, h * nh))
    a_log, dtb = torch.randn(h, device=dev), torch.randn(h, device=dev)
    nw = (torch.rand(h * v, device=dev) + 0.5).to(BF)
    state = torch.randn(6, h, v, k, device=dev)
    before = state.clone()
    idx = torch.tensor([4, 1], device=dev, dtype=torch.int32)[:bs]
    stash = lambda: (torch.zeros(bs, rows, h, nh, k, device=dev, dtype=BF), torch.zeros(bs, rows, h, nh, v, device=dev, dtype=BF),  # noqa: E731
                     torch.zeros(bs, rows, h, device=dev), torch.zeros(bs, rows, h, nh, device=dev))
    s0, s1 = stash(), stash()
    x = dec.float() + dtb
    g = -torch.exp(a_log) * torch.log1p(torch.exp(x))
    core = gdp_verify(q.view(n, h, k), kk.view(n, h, nh, k), vv.view(n, h, nh, v), g, torch.sigmoid(beta.float()).view(n, h, nh),
                      state, idx, s0, scale=k**-0.5, rows_per_req=rows)
    norm = GatedRMSNorm(h * v, eps=1e-5, activation="silu", group_size=v, norm_before_gate=False)
    norm.weight = nw
    ref = norm.forward(core.reshape(n, h * v), gate)
    kw = dict(num_householder=nh, scale=k**-0.5, eps=1e-5)
    out = gdp_verify_step(mixed, gate, dec, beta, state, idx, s1, a_log, dtb, nw, rows_per_req=rows, **kw)
    assert torch.equal(state, before)
    assert torch.equal(s0[0], s1[0]) and torch.equal(s0[1], s1[1])
    torch.testing.assert_close(s1[2], s0[2], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(s1[3], s0[3], rtol=1e-6, atol=0)
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)
    # the same tokens one at a time through gdp_step, on the live state
    if bs == 1:
        alone = torch.cat([gdp_step(mixed[i:i + 1], gate[i:i + 1], dec[i:i + 1], beta[i:i + 1], state, idx, a_log, dtb, nw, **kw)
                           for i in range(rows)])
        torch.testing.assert_close(alone.float(), out.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("blocks", [False, True])
def test_gdp_prefill_matches_the_chunk_kernel(monkeypatch, blocks):
    """Two sequences, one with a snapshot inside; the states, the snapshot and the outputs of gdp_chunk_prefill."""
    from freetoken.kernel.triton import mistral5_prefill
    from freetoken.kernel.triton.gdp import gdp_chunk_prefill
    from freetoken.kernel.triton.mistral5_prefill import gdp_prefill

    monkeypatch.setattr(mistral5_prefill, "_BLOCKS", blocks)
    torch.manual_seed(5)
    dev, h, k, v, lens = "cuda", 11, 128, 64, (333, 77)
    n = sum(lens)
    mixed = torch.randn(n, h * (4 * k + 3 * v) + 40, device=dev).to(BF)[:, 8:-32]  # a strided view, as the conv output may be
    g = -torch.rand(n, h, device=dev) * 0.3
    beta = torch.sigmoid(torch.randn(n, 3 * h, device=dev))
    state = torch.randn(5, h, v, k, device=dev)
    idx = torch.tensor([3, 1], device=dev, dtype=torch.int32)
    q, kk, vv = torch.split(mixed, [h * k, 3 * h * k, 3 * h * v], -1)
    s0, s1 = state.clone(), state.clone()
    t0, t1 = (torch.zeros(4, h, v, k, device=dev) for _ in range(2))
    ref = gdp_chunk_prefill(
        q.view(n, h, k), kk.view(n, h, 3, k), vv.view(n, h, 3, v), g, beta.view(n, h, 3), s0, idx,
        torch.tensor([0, lens[0], n], device=dev, dtype=torch.int32), scale=k**-0.5, snap_state=t0,
        snap_dst=torch.tensor([2, -1], device=dev, dtype=torch.int32),
        snap_pos=torch.tensor([320, 0], device=dev, dtype=torch.int32))
    out = gdp_prefill(mixed, g, beta, s1, idx, [(0, lens[0]), (lens[0], n)], scale=k**-0.5, snaps=[(0, 320)],
                      snap_state=t1, snap_dst=torch.tensor([2], device=dev))
    torch.testing.assert_close(s1, s0, rtol=0, atol=2e-5)
    torch.testing.assert_close(t1, t0, rtol=0, atol=2e-5)
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=1e-3)


def test_gemm_keeps_fp32_sums():
    from freetoken.kernel.triton.mistral5_prefill import gemm

    torch.manual_seed(6)
    x, w = torch.randn(301, 3072, device="cuda").to(BF), (torch.randn(512, 3072, device="cuda") * 0.02).to(BF)
    torch.testing.assert_close(gemm(x, w), (x.double() @ w.double().T).float(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("columns", [700, 5000, 9000, 40000, 70000])
def test_padded_score_width_selects_the_same_keys(columns):
    from freetoken.attention.sdsa_sparse import score_width
    from freetoken.kernel.triton.sdsa import sdsa_topk_rows

    torch.manual_seed(7)
    rows, width = 9, score_width(columns)
    assert columns <= width <= max(4096, 2 * columns)
    logits = torch.full((rows, width), float("inf"), device="cuda")  # what a kernel leaves past the keys: anything
    logits[:, :columns] = (torch.randn(rows, columns, device="cuda") * 50).round()  # ties
    visible = torch.linspace(1, columns, rows, device="cuda").int()
    got = sdsa_topk_rows(logits, visible, 2048)
    ref = sdsa_topk_rows(logits[:, :columns].contiguous(), visible, 2048)
    assert torch.equal(got.sort(1).values, ref.sort(1).values)


@pytest.mark.parametrize("inner", [4096, 2240])
def test_expert_project_matches_the_grouped_gemv(inner):
    """The decode expert kernel: the same products as the grouped GEMV and its activation pass, an uneven TP slice and an
    inactive route included."""
    from freetoken.kernel.triton.mistral5_fused import expert_project
    from freetoken.kernel.triton.mistral_mxfp4 import clamped_relu2_mxfp8_roundtrip, mxfp8_roundtrip
    from freetoken.moe.fused_mistral_fp4 import _decode_block_size, _grouped_decode

    g = torch.Generator(device="cuda").manual_seed(4)
    bank = lambda *s, lo=0, hi=256: torch.randint(lo, hi, s, dtype=torch.uint8, device="cuda", generator=g)
    w1, s1 = bank(12, inner, 384), bank(12, inner, 24, lo=108, hi=119)
    w2, s2 = bank(12, 768, inner // 2), bank(12, 768, inner // 32, lo=108, hi=119)
    x = (torch.randn(3, 768, device="cuda", generator=g) * 40).to(BF)
    slots = torch.stack([torch.randperm(12, device="cuda", generator=g)[:10] for _ in range(3)]).to(torch.int32)
    slots[1, 4] = -1
    old1 = _grouped_decode(mxfp8_roundtrip(x), w1, s1, slots, None, a_row_is_route=False, mul_routed_weight=False,
                           block_size_kb=_decode_block_size(384), miss_kwargs=None)
    old1 = clamped_relu2_mxfp8_roundtrip(old1).view(30, inner)
    new1 = expert_project(x, w1, s1, slots, w1=True)
    assert (new1 != 0).float().mean() > 0.3
    _close(new1, old1.view_as(new1), share=0.999)
    old2 = _grouped_decode(old1, w2, s2, slots, None, a_row_is_route=True, mul_routed_weight=False,
                           block_size_kb=_decode_block_size(inner // 2), miss_kwargs=None)
    new2 = expert_project(old1, w2, s2, slots, w1=False)
    assert (new2[1, 4] == 0).all()
    _close(new2, old2.view_as(new2), share=0.999)
