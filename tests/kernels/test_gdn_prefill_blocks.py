"""FREETOKEN_GDN_PREFILL_BLOCK: the blocked GDN prefill gives the bits of the one-call prefill (GPU), output, final
states and the tracked h rows, for packed requests that span several blocks."""

import types

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_blocked_gdn_prefill_matches_one_call():
    from freetoken.layers.linear_attn.gdn import gdn_prefill_chunk_fla
    from freetoken.layers.linear_attn import gdn as G

    torch.manual_seed(0)
    dev = "cuda"
    lens = [9000, 5000]  # two requests, neither a multiple of the block
    T, HK, HV, D = sum(lens), 7, 21, 128  # one rank's heads at the uneven split
    q = torch.randn(1, T, HK, D, device=dev).to(torch.bfloat16)
    k = torch.randn(1, T, HK, D, device=dev).to(torch.bfloat16)
    v = torch.randn(1, T, HV, D, device=dev).to(torch.bfloat16)
    g = -torch.rand(1, T, HV, device=dev) * 0.1
    beta = torch.rand(1, T, HV, device=dev)
    state0 = torch.randn(4, HV, D, D, device=dev) * 0.01
    idx = torch.tensor([1, 3], device=dev, dtype=torch.int32)
    cu = torch.tensor([0, lens[0], T], device=dev, dtype=torch.int64)
    # track the state after 100 and after 70 chunks of 64 tokens (rows into the packed per-chunk h)
    track = [(0, 100), (1, 70)]
    boh = [0, (lens[0] + 63) // 64]
    s1 = state0.clone()
    o1, h = gdn_prefill_chunk_fla(q, k, v, g, beta, state_source=s1, indices=idx, cu_seqlens=cu, scale=D ** -0.5,
                                  return_h=True)
    rows1 = torch.stack([h[0, boh[i] + c] for i, c in track])
    fla = types.SimpleNamespace(seq_bounds=[(0, lens[0]), (lens[0], T)], cache_indices=idx, track_seq_chunk=track)
    s2 = state0.clone()
    o2, rows2 = G._gdn_prefill_blocked(q, k, v, g, beta, s2, fla, D ** -0.5, True)
    assert torch.equal(o1, o2)
    assert torch.equal(s1, s2)
    assert torch.equal(rows1, rows2)

    # FREETOKEN_GDN_WMMA: another kernel, the same blocks and tracked rows
    from freetoken.kernel import gdn_delta, packed_gemm

    if not packed_gemm.available():
        return
    unit = lambda x: (x / x.float().norm(dim=-1, keepdim=True)).to(torch.bfloat16)  # noqa: E731
    q, k = unit(q), unit(k)
    g = torch.cat([part.cumsum(1) for a, b in fla.seq_bounds for part in g[:, a:b].split(64, 1)], 1)
    close = lambda x, y: ((x.float() - y.float()).norm() / y.float().norm()).item() < 1e-2  # noqa: E731
    s3, s4, s5 = (state0.clone() for _ in range(3))
    o3, rows3 = G._gdn_prefill_blocked(q, k, v, g, beta, s3, fla, D ** -0.5, True, prepared=True)
    o4, rows4 = G._gdn_prefill_blocked(q, k, v, g, beta, s4, fla, D ** -0.5, True, prepared=True, wmma=True)
    fla.cu_seqlens = cu
    o5, rows5 = G._gdn_prefill_delta(q, k, v, g, beta, s5, fla, D ** -0.5, True)
    assert close(o4, o3) and close(s4, s3) and close(rows4, rows3)
    assert torch.equal(o5, o4) and torch.equal(s5, s4) and torch.equal(rows5, rows4)
