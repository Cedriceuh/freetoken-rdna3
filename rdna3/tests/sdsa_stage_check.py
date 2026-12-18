"""GPU check: FREETOKEN_SDSA_STAGE_SELECTED copies the selected host K/V rows into VRAM and the
sparse attention output is bit-identical to reading the host slab directly."""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, "/src")


def main() -> int:
    os.environ["FREETOKEN_SDSA_KV_HOST"] = "1"
    os.environ["FREETOKEN_SDSA_STAGE_SELECTED"] = "1"
    import freetoken.kvcache.sdsa_pool as sp
    from freetoken.distributed.info import DistributedInfo
    from freetoken.kernel.triton.sdsa import sdsa_sparse_paged_attention

    import freetoken.kvcache.mha_pool as mha_pool
    mha_pool.get_tp_info = lambda: DistributedInfo(rank=0, size=1)
    sp._SDSA_STAGE_SELECTED = True
    assert sp.sdsa_kv_host_enabled()
    device = torch.device("cuda")
    torch.manual_seed(7)
    pages = 6
    pool = sp.SDSAKVCache(
        num_kv_heads=1, num_layers=1, head_dim=256, num_pages=pages, page_size=64,
        dtype=torch.bfloat16, device=device, index_head_dim=128, num_index_layers=1, layer_ids=(0,),
    )
    assert pool.has_staging
    k_src = torch.randn(pages, 64, 1, 256, device=device, dtype=torch.bfloat16) * 0.1
    v_src = torch.randn(pages, 64, 1, 256, device=device, dtype=torch.bfloat16) * 0.1
    pool.k_cache(0).copy_(k_src)
    pool.v_cache(0).copy_(v_src)
    rows = 5
    bt = torch.tensor([[3, 0], [5, 2], [1, 4]], device=device, dtype=torch.int32)[:1].repeat(rows, 1)
    # one request per row's table row would need distinct rows; use 3 requests: rows split 2/2/1
    bt = torch.tensor([[3, 0], [5, 2], [1, 4]], device=device, dtype=torch.int32)
    t2r = torch.tensor([0, 0, 1, 1, 2], device=device, dtype=torch.int32)
    lengths = torch.tensor([100, 120, 70], device=device, dtype=torch.int32)
    indices = torch.randint(0, 128, (rows, 32), device=device, dtype=torch.int32)
    # clip to each request's valid length and make a few -1 padded slots
    limit = lengths.index_select(0, t2r.to(torch.int64))
    indices = torch.where(indices < limit[:, None], indices, torch.full_like(indices, -1))
    q = torch.randn(rows, 16, 256, device=device, dtype=torch.bfloat16) * 0.1
    row_limit = lengths.index_select(0, t2r.to(torch.int64))
    direct = sdsa_sparse_paged_attention(
        q, pool.k_cache(0), pool.v_cache(0), indices, bt, t2r, row_limit=row_limit, decode=False,
    )
    page_ids = torch.tensor([3, 0, 5, 2, 1, 4], device=device, dtype=torch.int32)
    k_st, v_st = pool.staged_kv(0, page_ids, indices, t2r, bt)
    staged = sdsa_sparse_paged_attention(
        q, k_st, v_st, indices, bt, t2r, row_limit=row_limit, decode=False,
    )
    torch.cuda.synchronize()
    assert torch.equal(direct, staged)
    # every selected row was copied at its physical id
    for r in range(rows):
        req = int(t2r[r]); length = int(limit[r])
        for c in range(indices.shape[1]):
            tok = int(indices[r, c])
            if tok < 0:
                continue
            pg = int(bt[req, tok // 64]); off = tok % 64
            assert torch.equal(k_st[pg, off], pool.k_cache(0)[pg, off])
            assert torch.equal(v_st[pg, off], pool.v_cache(0)[pg, off])
    print("staged attention bit-identical; selected rows copied; PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
