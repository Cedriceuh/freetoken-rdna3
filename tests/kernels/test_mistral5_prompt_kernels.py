"""Mistral 5 Nano's prompt kernels under FREETOKEN_MISTRAL_FUSED=1, each against exact math or the path it replaces."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None, reason="needs ROCm")

LATENT, CLAMP, EXPERTS, TOP_K = 768, 16.0, 16, 10
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _rms(got: torch.Tensor, want: torch.Tensor) -> float:
    want = want.double()
    return float((got.double() - want).pow(2).mean().sqrt() / want.pow(2).mean().sqrt())


def _expert_case(inner: int, tokens: int):
    g = torch.Generator().manual_seed(inner + tokens)

    def u8(*shape, low=0, high=256):
        return torch.randint(low, high, shape, dtype=torch.uint8, generator=g).cuda()

    banks = (u8(EXPERTS, inner, LATENT // 2), u8(EXPERTS, inner, LATENT // 32, low=118, high=124),
             u8(EXPERTS, LATENT, inner // 2), u8(EXPERTS, LATENT, inner // 32, low=118, high=124))
    x = (torch.randn(tokens, LATENT, generator=g) * 0.5).to("cuda", torch.bfloat16)
    slots = torch.stack([torch.randperm(EXPERTS, generator=g)[:TOP_K] for _ in range(tokens)]).to("cuda", torch.int32)
    weights = torch.rand(tokens, TOP_K, generator=g).cuda()
    return banks, x, slots, weights


def _expert_exact(x, slots, weights, banks):
    from freetoken.models.mistral5_nano import reference as ref

    def dequant(packed, scale):
        lut = torch.tensor(E2M1, dtype=torch.float64, device="cuda")
        w = torch.stack([lut[(packed & 15).long()], lut[(packed >> 4).long()]], -1).flatten(-2)
        return w * torch.exp2(scale.double() - 127).repeat_interleave(32, -1)

    def roundtrip(t):
        q, e = ref.quantize_activation_mxfp8(t.float().cpu(), 32)
        return ref.dequantize_activation_mxfp8(q, e, 32).double().cuda()

    w1, w2, xq = dequant(*banks[:2]), dequant(*banks[2:]), roundtrip(x)
    out = torch.zeros(x.shape, dtype=torch.float64, device="cuda")
    for r in range(slots.shape[1]):
        ids = slots[:, r].long()
        h = torch.einsum("tnk,tk->tn", w1[ids], xq)
        h = ref.clamped_relu2(h.to(torch.bfloat16), CLAMP, round_before_square=True)
        out += weights[:, r, None].double() * torch.einsum("tnk,tk->tn", w2[ids], roundtrip(h))
    return out


@pytest.mark.parametrize("inner", [2240, 1856, 4096])
@pytest.mark.parametrize("tokens", [7, 100])
def test_hip_experts_are_as_close_to_exact_math_as_the_triton_path(inner, tokens, monkeypatch):
    from freetoken.moe import fused_mistral_fp4 as experts

    monkeypatch.setenv("FREETOKEN_MISTRAL_FUSED", "1")
    banks, x, slots, weights = _expert_case(inner, tokens)
    want, got = _expert_exact(x, slots, weights, banks), {}
    for hip in (True, False):
        monkeypatch.setattr(experts, "_HIP_EXPERTS", hip)
        assert experts._hip_prefill(x, TOP_K, inner, LATENT, 32) is hip
        got[hip] = experts.routed_experts_mistral_fp4_prefill(x, slots, weights, *banks, clamp_scale=CLAMP, num_rows=EXPERTS)
    errors = {hip: _rms(y, want) for hip, y in got.items()}
    assert errors[True] < 1e-2 and errors[True] < 1.2 * errors[False], errors


@pytest.mark.parametrize("inner", [2240, 1856])
def test_hip_experts_keep_their_bits_from_cache_slots_and_around_other_work(inner, monkeypatch):
    from freetoken.moe import prefill_hooks
    from freetoken.moe import fused_mistral_fp4 as experts

    monkeypatch.setenv("FREETOKEN_MISTRAL_FUSED", "1")
    monkeypatch.setattr(experts, "_HIP_EXPERTS", True)
    banks, x, slots, weights = _expert_case(inner, 300)
    want = experts.routed_experts_mistral_fp4_prefill(x, slots, weights, *banks, clamp_scale=CLAMP, num_rows=EXPERTS)
    perm = torch.randperm(2 * EXPERTS, generator=torch.Generator().manual_seed(3))[:EXPERTS].to("cuda", torch.int32)
    pool = []
    for bank in banks:
        pool.append(torch.full((2 * EXPERTS, *bank.shape[1:]), 0xFF, dtype=torch.uint8, device="cuda"))
        pool[-1][perm.long()] = bank
    calls = []
    prefill_hooks.BETWEEN[0] = lambda: calls.append(1)
    got = experts.routed_experts_mistral_fp4_prefill(x, slots, weights, *pool, clamp_scale=CLAMP, slot_map=perm)
    assert calls == [1] and prefill_hooks.BETWEEN[0] is None
    assert torch.equal(got, want)


@pytest.mark.parametrize("inner", [2240, 4096])
def test_hip_experts_by_parts_of_the_chunk_have_the_bits_of_the_whole(inner, monkeypatch):
    from freetoken.moe import fused_mistral_fp4 as experts, prefill_hooks

    monkeypatch.setenv("FREETOKEN_MISTRAL_FUSED", "1")
    monkeypatch.setattr(experts, "_HIP_EXPERTS", True)
    banks, x, slots, weights = _expert_case(inner, 500)
    got = {}
    for part in (0, 0.2, 2, 13, 320):
        monkeypatch.setattr(experts, "_PART_MIB", part)
        got[part] = experts.routed_experts_mistral_fp4_prefill(x, slots, weights, *banks, clamp_scale=CLAMP, num_rows=EXPERTS)
        calls = []
        prefill_hooks.BETWEEN[0] = lambda: calls.append(1)
        got[part, "other work"] = experts.routed_experts_mistral_fp4_prefill(x, slots, weights, *banks, clamp_scale=CLAMP, num_rows=EXPERTS)
        assert calls == [1] and prefill_hooks.BETWEEN[0] is None
    assert all(torch.equal(y, got[0]) for y in got.values())


def test_relu2_in_place_matches_the_reference():
    from freetoken.kernel.triton.mistral5_prefill import relu2_
    from freetoken.models.mistral5_nano.reference import clamped_relu2

    x = (torch.randn(333, 2240, generator=torch.Generator().manual_seed(4)) * 6).to(torch.bfloat16)
    want, y = clamped_relu2(x, CLAMP), x.cuda()
    assert relu2_(y, CLAMP) is y
    got = y.cpu()
    assert (got == want).float().mean() > 0.999
    assert ((got.float() - want.float()).abs() <= want.float().abs() / 64).all()  # at most a bf16 step


def _paged_fp8(tokens: int, pages: int, page: int, seed: int):
    from freetoken.models.mistral5_nano.reference import read_fp8_ds_mla_rows, write_fp8_ds_mla_rows

    g = torch.Generator().manual_seed(seed)
    rows = write_fp8_ds_mla_rows(*(torch.randn(tokens, 256, generator=g).to(torch.bfloat16) for _ in range(2)))
    k, v, _ = read_fp8_ds_mla_rows(rows)
    order = torch.randperm(pages, generator=g)
    slot = order[torch.arange(tokens) // page] * page + torch.arange(tokens) % page
    codes = torch.full((2, pages * page, 256), 0x55, dtype=torch.uint8)
    scales = torch.full((2, pages * page, 2), 99.0)
    codes[:, slot] = torch.stack([rows[:, :256], rows[:, 256:512]])
    scales[:, slot] = rows[:, 512:528].contiguous().view(torch.float32).view(-1, 2, 2).transpose(0, 1)
    k_codes, v_codes = (c.view(pages, page, 1, 256).cuda() for c in codes)
    k_scale, v_scale = (s.view(pages * page, 1, 2).contiguous().cuda() for s in scales)
    return k.double().cuda(), v.double().cuda(), k_codes, v_codes, k_scale, v_scale, order.to("cuda", torch.int32)


@pytest.mark.parametrize("heads", [16, 9, 7])
def test_hip_sparse_attention_is_as_close_to_exact_math_as_the_triton_kernel(heads):
    from freetoken.kernel.sdsa_attend import sdsa_attend
    from freetoken.kernel.triton.sdsa import sdsa_sparse_paged_attention
    from freetoken.kvcache.format import FP8_DS_MLA

    keys, page, rows, top_k = 5000, 64, 200, 2048
    k, v, kc, vc, ks, vs, order = _paged_fp8(keys, 80, page, heads)
    g = torch.Generator().manual_seed(5)
    q = (torch.randn(rows, heads, 256, generator=g) * 0.6).to("cuda", torch.bfloat16)
    limits = torch.tensor([keys, 1500], dtype=torch.int32, device="cuda")
    requests = (torch.arange(rows, device="cuda") >= 150).to(torch.int32)
    table = torch.stack([order, order])
    indices = torch.stack([torch.randperm(keys, generator=g)[:top_k] for _ in range(rows)]).to("cuda", torch.int32)
    indices[::3, 1000:] = -1
    keep = (indices >= 0) & (indices < limits[requests.long()][:, None])
    picked = indices.clamp(min=0).long()
    scores = torch.einsum("thd,tsd->ths", q.double(), k[picked]) / 16
    exact = torch.einsum("ths,tsd->thd", scores.masked_fill(~keep[:, None], float("-inf")).softmax(-1), v[picked])
    got = sdsa_attend(q, kc, vc, ks, vs, indices, table, requests, limits)
    old = sdsa_sparse_paged_attention(q, kc, vc, indices, table, requests, row_limit=limits[requests.long()],
                                      kv_format=FP8_DS_MLA, k_scale=ks, v_scale=vs)
    errors = _rms(got, exact), _rms(old, exact)
    assert errors[0] < 1e-2 and errors[0] < 1.2 * errors[1], errors


def test_fused_prep_stores_the_reference_fp8_rows():
    from freetoken.kernel.triton.mistral5_fused import sdsa_prep
    from freetoken.models.mistral5_nano.reference import write_fp8_ds_mla_rows

    rows, local_q, pages, page = 200, 9 * 256, 8, 64
    g = torch.Generator().manual_seed(6)
    merged = (torch.randn(rows, local_q + 512 + 128 + 4, generator=g) * 0.4).to("cuda", torch.bfloat16)
    merged[3, local_q:local_q + 512] = 0
    qb = torch.randn(rows, 512, generator=g).to("cuda", torch.bfloat16)
    codes = [torch.zeros(pages, page, 1, 256, dtype=torch.uint8, device="cuda") for _ in range(2)]
    scales = [torch.zeros(pages * page, 1, 2, device="cuda") for _ in range(2)]
    index_rows = torch.zeros(pages * page, 132, dtype=torch.uint8, device="cuda")
    loc = torch.randperm(pages * page, generator=g)[:rows].to("cuda", torch.int32)
    norm = torch.ones(128, dtype=torch.bfloat16, device="cuda"), torch.zeros(128, dtype=torch.bfloat16, device="cuda")
    sdsa_prep(merged, qb, local_q, *codes, index_rows, loc, *norm, eps=1e-5, k_floor=1e-4, q_floor=1e-4, weights_scale=1.0,
              k_scale=scales[0], v_scale=scales[1])
    want, at = write_fp8_ds_mla_rows(*(t.cpu() for t in merged[:, local_q:local_q + 512].split(256, -1))), loc.long()
    got = torch.cat([c.view(-1, 256)[at] for c in codes], 1).cpu()
    zero = got & 127 == 0  # a value that rounds to nothing may lose its sign
    assert torch.equal(got[~zero], want[:, :512][~zero]) and not (want[:, :512][zero] & 127).any()
    want_scales = want[:, 512:528].contiguous().view(torch.float32)
    assert torch.equal(torch.cat([s.view(-1, 2)[at] for s in scales], 1).cpu(), want_scales)


def test_gdp_pieces_cover_the_sequences_in_order():
    from freetoken.models.mistral5_nano.gdp import gdp_pieces

    assert gdp_pieces([(0, 5), (5, 900)], 0) == [(0, 2, 0, 900)]
    assert gdp_pieces([(0, 4100)], 4096) == [(0, 1, 0, 4100)]
    assert gdp_pieces([(0, 100), (100, 4000), (4000, 14000), (14000, 14007)], 4096) == [
        (0, 2, 0, 4000), (2, 3, 4000, 8096), (2, 3, 8096, 14000), (3, 4, 14000, 14007)]


def test_gdp_by_pieces_of_the_chunk_has_the_bits_of_the_whole(monkeypatch):
    from types import SimpleNamespace

    from freetoken.layers import GatedRMSNorm
    from freetoken.models.mistral5_nano import gdp

    monkeypatch.setenv("FREETOKEN_MISTRAL_FUSED", "1")
    g, heads = torch.Generator().manual_seed(9), 3
    rows = [heads * 7 * 128 - heads * 3 * 64, heads * 64, heads, heads * 3]  # q | k | v, gate, decay, beta

    def rand(*shape, scale=1.0, dtype=torch.float32):
        return (torch.randn(*shape, generator=g) * scale).to("cuda", dtype)

    layer = gdp.Mistral5GDP.__new__(gdp.Mistral5GDP)
    layer.scale, layer.local_gate_dim, layer._merged_cuts = 128**-0.5, heads * 64, rows
    layer._merged = rand(1, 1, dtype=torch.bfloat16)
    layer.A_log, layer.dt_bias = rand(heads, scale=0.1), rand(heads, scale=0.1) - 4
    conv = rand(rows[0], 4, scale=0.5, dtype=torch.bfloat16)
    layer._conv_weight = lambda: conv
    layer.o_norm = GatedRMSNorm(heads * 64, eps=1e-6, activation="silu", group_size=64, norm_before_gate=False)
    layer.o_norm.weight = torch.ones(heads * 64, device="cuda", dtype=torch.bfloat16)
    layer.o_proj = SimpleNamespace(forward=lambda y: y)

    bounds, snaps = [(0, 300), (300, 9800), (9800, 10900), (10900, 11300)], [(1, 5120), (2, 128)]
    # the projection looked up: the last bits of F.linear follow the row count
    x, projected = torch.arange(bounds[-1][1], device="cuda")[:, None], rand(bounds[-1][1], sum(rows), dtype=torch.bfloat16)
    monkeypatch.setattr(gdp, "F", SimpleNamespace(linear=lambda x, weight: projected[x[:, 0]]))
    start = rand(6, heads, 64, 128, scale=0.1), rand(6, rows[0], 3, dtype=torch.bfloat16)
    at = torch.stack([torch.arange(n - 3, n) + bounds[seq][0] for seq, n in snaps]).cuda()
    got = {}
    for size in (0, 1024, 4096):
        monkeypatch.setattr(gdp, "_PIECE", size)
        state, convs = start[0].clone(), start[1].clone()
        kept, kept_conv = torch.zeros_like(state), torch.zeros_like(convs)
        y = layer._prefill_fused(
            x, state, convs, torch.tensor([4, 0, 5, 2], dtype=torch.int32, device="cuda"),
            torch.tensor([0, *(hi for _, hi in bounds)], dtype=torch.int32, device="cuda"),
            torch.tensor([True, False, True, False], device="cuda"), bounds, snaps, kept, kept_conv,
            torch.tensor([3, 1], device="cuda"), at)
        got[size] = y, state, convs, kept, kept_conv
    assert got[0][3][3].any() and got[0][3][1].any()
    for size in (1024, 4096):
        assert [torch.equal(a, b) for a, b in zip(got[size], got[0])] == [True] * 5, size


@pytest.mark.parametrize("rank", [0, 1])
def test_gdp_output_from_both_ranks_heads_is_the_whole_projection(rank, monkeypatch):
    from types import SimpleNamespace

    from freetoken.models.mistral5_nano import gdp

    monkeypatch.setattr(gdp, "get_tp_info", lambda: SimpleNamespace(rank=rank, size=2))
    g = torch.Generator().manual_seed(7)
    weight = torch.randn(3072, 1536, generator=g).to("cuda", torch.bfloat16)
    heads = torch.randn(2000, 1536, generator=g).to("cuda", torch.bfloat16)
    cut = 13 * 64
    w, x = (weight[:, :cut], weight[:, cut:]), (heads[:, :cut], heads[:, cut:])
    layer = gdp.Mistral5GDP.__new__(gdp.Mistral5GDP)
    layer.o_proj = SimpleNamespace(weight=w[rank].contiguous())
    layer._peer_o = w[1 - rank].contiguous()
    assert torch.equal(layer.finish(x[rank], x[1 - rank]), F.linear(heads, weight))

    # the same through the engine's communicator, the layer holding the ParallelGroup its projection was built with
    from freetoken.distributed import DistributedCommunicator, ParallelGroup

    plugin = SimpleNamespace(ar=SimpleNamespace(mid_bytes=1), exchange=lambda mine, theirs: theirs.copy_(x[1 - rank]))
    monkeypatch.setattr(DistributedCommunicator, "plugins", [plugin])
    layer.o_proj._comm, layer.o_proj.defer_all_reduce = ParallelGroup(rank, 2), False
    assert torch.equal(layer._output(x[rank]), F.linear(heads, weight))
