"""FREETOKEN_QSA_FUSED_WRITES: qsa_index_writes is the three launches after the QSA group compression
(qsa_index_norm_rope of the index keys into the slab, of the indexer queries, qsa_store_rows into the pending ring),
bit for bit."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="a CUDA or ROCm GPU is required")


def _case(tokens: int, heads: int, by_head: bool, seed: int, head_dim: int = 128, rotary: int = 64):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev, bf = "cuda", torch.bfloat16
    rand = lambda *s: torch.randn(*s, generator=g, device=dev).to(bf)
    k_rows = tokens
    pooled = rand(k_rows, head_dim)
    positions = torch.randint(0, 4000, (tokens,), generator=g, device=dev, dtype=torch.int32)
    cos_sin = torch.randn(4096, rotary, generator=g, device=dev)
    k_w, q_w = rand(head_dim), rand(head_dim)
    slab_rows = 3 * k_rows + 8
    dest = torch.randint(-1, slab_rows, (k_rows,), generator=g, device=dev, dtype=torch.int32)
    dest = torch.where(dest >= 0, torch.randperm(slab_rows, generator=g, device=dev)[:k_rows].to(torch.int32), dest)
    if by_head:  # [tokens, heads, head_dim] read in place from a wider projection row
        q = rand(tokens, heads * head_dim + 96)[:, : heads * head_dim].view(tokens, heads, head_dim)
    else:
        q = rand(tokens * heads, head_dim)
    blocks, page = 6, 64
    ring = rand(blocks, page, head_dim)
    raw = rand(tokens, head_dim)
    slots = torch.randint(-2, blocks * page, (tokens,), generator=g, device=dev, dtype=torch.int32)
    slots = torch.where(slots >= 0, torch.randperm(blocks * page, generator=g, device=dev)[:tokens].to(torch.int32), slots)
    return pooled, positions, cos_sin, k_w, dest, slab_rows, q, q_w, ring, slots, raw


@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 8, 13, 64, 300])
@pytest.mark.parametrize("heads,by_head", [(4, False), (4, True), (1, False)])
def test_fused_writes_match_the_three_launches(tokens, heads, by_head):
    from freetoken.kernel.triton.qsa import qsa_index_norm_rope, qsa_index_writes, qsa_store_rows

    pooled, positions, cos_sin, k_w, dest, slab_rows, q, q_w, ring, slots, raw = _case(tokens, heads, by_head, tokens)
    eps = 1e-6
    slab_a = torch.zeros(slab_rows, pooled.shape[1], dtype=pooled.dtype, device="cuda")
    slab_b = slab_a.clone()
    qa = torch.zeros(tokens * heads, pooled.shape[1], dtype=pooled.dtype, device="cuda")
    qb = qa.clone()
    ring_a, ring_b = ring.clone(), ring.clone()

    qsa_index_norm_rope(pooled, positions, cos_sin, k_w, eps, slab_a, dest_rows=dest)
    qsa_index_norm_rope(q, positions, cos_sin, q_w, eps, qa, heads=heads)
    qsa_store_rows(ring_a, slots, raw)
    qsa_index_writes(pooled, positions, cos_sin, k_w, slab_b, dest, q, positions, cos_sin, q_w, qb, heads,
                     ring_b, slots, raw, eps)
    torch.cuda.synchronize()
    assert torch.equal(slab_a.view(torch.int16), slab_b.view(torch.int16))
    assert torch.equal(qa.view(torch.int16), qb.view(torch.int16))
    assert torch.equal(ring_a.view(torch.int16), ring_b.view(torch.int16))


@pytest.mark.parametrize("requests", [1, 2, 4, 6])
@pytest.mark.parametrize("rows,capacity", [(1, 4), (1, 8), (2, 8), (3, 8), (5, 8), (6, 12), (9, 12)])
@pytest.mark.parametrize("seed", range(3))
def test_pooling_in_the_same_launch(requests, rows, capacity, seed):
    """FREETOKEN_QSA_FUSED_POOL: with ``pool`` the launch leaves what qsa_compress_groups then qsa_index_writes leave,
    up to the most rows a request (capacity - ratio + 1), from the start of a conversation on."""
    from freetoken.kernel.triton.qsa import qsa_compress_groups, qsa_index_writes

    dev, bf, ratio, head_dim, heads = "cuda", torch.bfloat16, 4, 128, 4
    g = torch.Generator(device=dev).manual_seed(1000 * seed + 10 * rows + requests)
    rand = lambda *s: torch.randn(*s, generator=g, device=dev).to(bf)
    tokens, ring_blocks = requests * rows, 8
    start = torch.randint(0, 9 if seed == 0 else 5000, (requests,), generator=g, device=dev)
    positions = (start[:, None] + torch.arange(rows, device=dev)).reshape(-1).to(torch.int32)
    token_to_req = torch.arange(requests, device=dev).repeat_interleave(rows).to(torch.int32)
    query_start = (torch.arange(requests + 1, device=dev) * rows).to(torch.int32)
    ring_of = torch.randperm(ring_blocks, generator=g, device=dev)[:requests].to(torch.int32)
    ring_rows = ring_of[token_to_req.long()] * capacity + positions % capacity
    raw = rand(tokens, 5 * head_dim)[:, 4 * head_dim:]  # read in place from the projection's row
    q = rand(tokens, 5 * head_dim)[:, : heads * head_dim].view(tokens, heads, head_dim)
    k_w, q_w = rand(head_dim), rand(head_dim)
    cos_sin = torch.randn(8192, 64, generator=g, device=dev)
    slab_rows = 4096
    dest = torch.where(positions % ratio == ratio - 1, token_to_req * 512 + positions % 2048 // ratio,
                       slab_rows + ring_of[token_to_req.long()]).to(torch.int32)
    ring0 = rand(ring_blocks, capacity, head_dim)

    def run(fused: bool):
        ring, slab = ring0.clone(), torch.zeros(slab_rows + ring_blocks, head_dim, dtype=bf, device=dev)
        pooled = torch.zeros(tokens, head_dim, dtype=bf, device=dev)
        first = torch.zeros(tokens, dtype=torch.int32, device=dev)
        q_out = torch.zeros(tokens * heads, head_dim, dtype=bf, device=dev)
        args = (ring_of, token_to_req, query_start, positions, ratio)
        if not fused:
            qsa_compress_groups(raw, ring, *args, pooled, first)
        qsa_index_writes(pooled, first, cos_sin, k_w, slab, dest, q, positions, cos_sin, q_w, q_out, heads, ring,
                         ring_rows, raw, 1e-6, pool=(*args, first) if fused else None)
        return pooled, first, slab[:slab_rows], q_out, ring  # past them: the rows of the groups still open, never read

    for i in range(3):  # a race would not show every time
        for a, b in zip(run(False), run(True)):
            assert torch.equal(a.view(torch.int16) if a.dtype is bf else a, b.view(torch.int16) if b.dtype is bf else b)
