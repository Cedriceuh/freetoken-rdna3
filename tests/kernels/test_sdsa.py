"""SDSA kernel/helper pins: FP8 indexer quant rows, scores, top-k rules and sparse paged MQA."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

H, D = 16, 256
PAGE_SIZE = 64


def _norm_set(row: torch.Tensor) -> list[int]:
    return sorted(int(x) for x in row.tolist() if int(x) >= 0)


def test_indexer_quant_matches_cpu_reference():
    from freetoken.kernel.triton.sdsa import quantize_indexer_q, write_indexer_k_rows
    from freetoken.models.mistral5_nano import reference as ref

    torch.manual_seed(0)
    q = torch.randn(5, 4, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(7, 128, device="cuda", dtype=torch.bfloat16)
    q_fp8, q_scale = quantize_indexer_q(q, amax_floor=0.0)
    q_codes_ref, q_scale_ref = ref.quantize_fp8_block(
        q.cpu().reshape(-1, 128), block=128, amax_floor=0.0
    )
    assert torch.equal(q_scale.cpu(), q_scale_ref.view(5, 4))
    assert torch.equal(q_fp8.cpu(), q_codes_ref.float().view(5, 4, 128))
    rows = write_indexer_k_rows(k, amax_floor=0.0)
    ref_rows = ref.write_indexer_k_rows(k.cpu(), amax_floor=0.0)
    assert torch.equal(rows.cpu(), ref_rows)


def test_indexer_scores_and_topk_match_reference():
    from freetoken.kernel.triton.sdsa import (
        quantize_indexer_q,
        read_indexer_k_rows,
        sdsa_indexer_scores,
        sdsa_topk_rows,
        write_indexer_k_rows,
    )
    from freetoken.models.mistral5_nano import reference as ref

    torch.manual_seed(1)
    t_len = 9
    q = torch.randn(t_len, 4, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(t_len, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(t_len, 4, device="cuda", dtype=torch.float32)
    q_fp8, q_scale = quantize_indexer_q(q)
    k_rows = write_indexer_k_rows(k)
    k_codes, k_scale = read_indexer_k_rows(k_rows)
    weights_scale = (128 * 4) ** -0.5
    weights_out = w * q_scale * weights_scale
    logits_gpu = sdsa_indexer_scores(q_fp8, weights_out, k_codes, k_scale)

    # CPU reference from the same quantized tensors
    q_codes_ref, q_scale_ref = ref.quantize_fp8_block(
        q.cpu().reshape(-1, 128).float(), block=128
    )
    k_codes_ref, k_scale_ref = ref.quantize_fp8_block(
        k.cpu().to(torch.bfloat16).float(), block=128
    )
    w_ref = w.cpu() * q_scale_ref.view(t_len, 4) * weights_scale
    dot = torch.einsum("thd,sd->hts", q_codes_ref.float().view(t_len, 4, 128), k_codes_ref.float())
    score = dot * k_scale_ref.view(1, 1, t_len)
    logits_ref = (score.relu() * w_ref.transpose(0, 1).unsqueeze(-1)).sum(dim=0)
    err = (logits_gpu.cpu() - logits_ref).abs().max().item()
    assert err < 5e-4, err

    causal = torch.tril(torch.ones(t_len, t_len, dtype=torch.bool))
    logits_causal = logits_ref.masked_fill(~causal, float("-inf"))
    visible = torch.arange(1, t_len + 1, device="cuda", dtype=torch.int32)
    got = sdsa_topk_rows(logits_causal.cuda(), visible, topk=4)
    want = ref.sdsa_topk(logits_causal, topk=4)
    for i in range(t_len):
        assert _norm_set(got[i]) == _norm_set(want[i]), i


def test_topk_ties_and_empty_selection():
    from freetoken.kernel.triton.sdsa import sdsa_topk_rows

    logits = torch.zeros((2, 8), device="cuda", dtype=torch.float32)
    visible = torch.tensor([5, 0], device="cuda", dtype=torch.int32)
    got = sdsa_topk_rows(logits, visible, topk=4)
    # Equal scores: the lower positions win (deterministic tie rule).
    assert got[0].tolist() == [0, 1, 2, 3]
    # Empty selection: all -1.
    assert got[1].tolist() == [-1, -1, -1, -1]
    # A row with fewer valid keys keeps all of them and pads the rest with -1.
    logits2 = torch.tensor([[3.0, 2.0, 1.0, 0.0]], device="cuda", dtype=torch.float32)
    got2 = sdsa_topk_rows(logits2, torch.tensor([2], device="cuda", dtype=torch.int32), topk=4)
    assert _norm_set(got2[0]) == [0, 1] and (got2[0, 2:] == -1).all()


def test_sdsa_sparse_paged_attention_matches_dense():
    from freetoken.kernel.triton.sdsa import sdsa_sparse_paged_attention
    from freetoken.models.mistral5_nano import reference as ref

    torch.manual_seed(2)
    seq = 70
    pages = 2
    rows = 8
    topk = 6
    k_flat = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16) * 0.2
    v_flat = torch.randn(seq, D, device="cuda", dtype=torch.bfloat16) * 0.2
    k_cache = torch.zeros(pages, PAGE_SIZE, 1, D, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.zeros_like(k_cache)
    k_cache.view(-1, 1, D)[:seq] = k_flat[:, None, :]
    v_cache.view(-1, 1, D)[:seq] = v_flat[:, None, :]
    q = torch.randn(rows, H, D, device="cuda", dtype=torch.bfloat16) * 0.2
    indices = torch.randint(0, seq, (rows, topk), device="cuda", dtype=torch.int32)
    indices[0, 1] = -1
    indices[1, :] = -1  # empty row
    indices[2, 0] = 999  # out of range
    block_table = torch.tensor([[0, 1]], device="cuda", dtype=torch.int32)
    token_to_req = torch.zeros(rows, device="cuda", dtype=torch.int32)
    row_limit = torch.full((rows,), seq, device="cuda", dtype=torch.int32)
    out = sdsa_sparse_paged_attention(
        q, k_cache, v_cache, indices, block_table, token_to_req, row_limit=row_limit
    )
    clean = indices.cpu().clone()
    clean[(clean < 0) | (clean >= seq)] = -1
    ref_out, _ = ref.sparse_mqa_attention(
        q.cpu(), k_flat.cpu(), v_flat.cpu(), clean, scale=D**-0.5, out_dtype=torch.bfloat16
    )
    err = (out.cpu().float() - ref_out.float()).abs().max().item()
    assert err < 5e-2, err
    assert out[1].abs().max().item() == 0.0  # empty selection -> zero, no NaN


def test_sdsa_host_kv_pool_stores_and_reads_mapped_rows(monkeypatch):
    from freetoken.distributed.info import DistributedInfo
    from freetoken.kvcache.sdsa_pool import SDSAKVCache

    monkeypatch.setattr("freetoken.kvcache.mha_pool.get_tp_info", lambda: DistributedInfo(rank=0, size=1))
    monkeypatch.setenv("FREETOKEN_SDSA_KV_HOST", "1")
    pool = SDSAKVCache(
        num_kv_heads=1, num_layers=40, head_dim=D, num_pages=2, page_size=PAGE_SIZE,
        dtype=torch.bfloat16, device=torch.device("cuda"),
        index_head_dim=128, num_index_layers=1, layer_ids=(3,),
    )
    assert pool.kv_on_host
    torch.manual_seed(4)
    k = torch.randn(4, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(4, D, device="cuda", dtype=torch.bfloat16)
    out_loc = torch.tensor([5, 6, 70, 71], device="cuda", dtype=torch.int32)
    pool.store_kv(k, v, out_loc, 3)
    torch.cuda.synchronize()
    got_k = pool.k_cache(3).reshape(-1, D)[out_loc.long()]
    got_v = pool.v_cache(3).reshape(-1, D)[out_loc.long()]
    assert torch.equal(got_k, k) and torch.equal(got_v, v)
    # The indexer slab stays in VRAM while the K/V slab is host-mapped.
    assert pool.index_k_rows(3).is_cuda and not pool.index_k_rows(3).is_meta


def test_sdsa_4k_32k_memory_bounded():
    from freetoken.kernel.triton.sdsa import sdsa_sparse_paged_attention, sdsa_topk_rows

    torch.manual_seed(3)
    # 32k-token paged cache, 16 queries x 2048 selected keys: no [T, topk, 256] workspace.
    seq = 32768
    pages = seq // PAGE_SIZE
    rows, topk = 16, 2048
    k_cache = torch.randn(pages, PAGE_SIZE, 1, D, device="cuda", dtype=torch.bfloat16) * 0.05
    v_cache = torch.randn_like(k_cache) * 0.05
    q = torch.randn(rows, H, D, device="cuda", dtype=torch.bfloat16) * 0.1
    indices = torch.randint(0, seq, (rows, topk), device="cuda", dtype=torch.int32)
    block_table = torch.arange(pages, device="cuda", dtype=torch.int32).view(1, pages)
    token_to_req = torch.zeros(rows, device="cuda", dtype=torch.int32)
    row_limit = torch.full((rows,), seq, device="cuda", dtype=torch.int32)
    torch.cuda.reset_peak_memory_stats()
    out = sdsa_sparse_paged_attention(
        q, k_cache, v_cache, indices, block_table, token_to_req, row_limit=row_limit
    )
    assert torch.isfinite(out).all()
    # 4k rows x 32k columns logits top-k: radix select must stay bounded too.
    logits = torch.randn(64, 32768, device="cuda", dtype=torch.float32)
    vis = torch.full((64,), 32768, device="cuda", dtype=torch.int32)
    sel = sdsa_topk_rows(logits, vis, topk=2048)
    assert sel.shape == (64, 2048) and (sel >= 0).all() and (sel < 32768).all()
    peak = torch.cuda.max_memory_allocated() / 2**30
    assert peak < 2.0, f"peak {peak:.2f} GiB"

def test_indexer_scores_paged_matches_torch_and_topk():
    """The graph decode indexer kernel reads the paged 132-byte slab directly and picks
    the same top-k set/order as the eager torch path (two query rows per request)."""
    from freetoken.kernel.triton.sdsa import (
        quantize_indexer_q,
        read_indexer_k_rows,
        sdsa_indexer_scores,
        sdsa_topk_rows,
        write_indexer_k_rows,
    )
    from freetoken.kernel.triton.sdsa_indexer import sdsa_indexer_scores_paged

    torch.manual_seed(5)
    page = PAGE_SIZE
    pages = 16
    slots = pages * page
    bs = 3
    lens = [19, 1000, 513]
    rows_per_req = 2
    t_len = bs * rows_per_req
    q = torch.randn(t_len, 4, 128, device="cuda", dtype=torch.bfloat16)
    k_normed = torch.randn(slots, 128, device="cuda", dtype=torch.bfloat16)
    index_rows = write_indexer_k_rows(k_normed, amax_floor=0.0)
    perm = torch.randperm(pages, device="cuda", dtype=torch.int32)
    block_table = perm.view(1, pages).repeat(bs, 1).contiguous()
    q_fp8, q_scale = quantize_indexer_q(q, amax_floor=0.0)
    w = torch.randn(t_len, 4, device="cuda", dtype=torch.float32).abs() * 0.1
    weights_out = w * q_scale * (128 * 4) ** -0.5
    token_to_req = torch.arange(bs, device="cuda", dtype=torch.int32).repeat_interleave(rows_per_req)
    positions = torch.tensor(
        [l - 2 for l in lens] + [l - 1 for l in lens], device="cuda", dtype=torch.int32
    ).view(2, bs).t().reshape(-1)
    seq_lens = torch.tensor(lens, device="cuda", dtype=torch.int32)
    columns = pages * page
    logits = torch.empty(t_len, columns, device="cuda", dtype=torch.float32)
    visible = torch.empty(t_len, device="cuda", dtype=torch.int32)
    sdsa_indexer_scores_paged(
        q_fp8, weights_out, index_rows, block_table, token_to_req,
        positions, seq_lens, logits, visible, num_progs=8,
    )
    offsets = torch.arange(page, device="cuda")
    for r in range(bs):
        kv_len = lens[r]
        page_ids = block_table[r, : (kv_len + page - 1) // page].to(torch.int64)
        slots_r = (page_ids[:, None] * page + offsets[None, :]).reshape(-1)[:kv_len]
        k_codes, k_scale = read_indexer_k_rows(index_rows.index_select(0, slots_r))
        for j in range(rows_per_req):
            t = r * rows_per_req + j
            vis = min(int(positions[t]), kv_len - 1) + 1
            assert int(visible[t]) == vis
            old = sdsa_indexer_scores(
                q_fp8[t : t + 1], weights_out[t : t + 1], k_codes[:vis], k_scale[:vis]
            )
            diff = (old - logits[t : t + 1, :vis]).abs().max().item()
            assert diff < 1e-4, diff
            vis_t = torch.tensor([vis], device="cuda", dtype=torch.int32)
            got = sdsa_topk_rows(logits[t : t + 1, :vis], vis_t, topk=2048)
            want = sdsa_topk_rows(old, vis_t, topk=2048)
            assert torch.equal(got, want), (t, int((got != want).sum()))

def test_sdsa_graph_decode_kernels_capture_and_replay():
    """The paged indexer score, radix top-k and sparse attention run inside one CUDA
    graph with static buffers and take new page tables/positions on replay."""
    from freetoken.kernel.triton.qsa import qsa_block_topk, qsa_block_topk_scratch_width
    from freetoken.kernel.triton.sdsa import (
        quantize_indexer_q,
        read_indexer_k_rows,
        sdsa_indexer_scores,
        sdsa_sparse_paged_attention,
        sdsa_topk_rows,
        write_indexer_k_rows,
    )
    from freetoken.kernel.triton.sdsa_indexer import sdsa_indexer_scores_paged

    torch.manual_seed(6)
    pages, page, bs = 8, PAGE_SIZE, 2
    slots = pages * page
    topk = 4
    columns = pages * page
    k_cache = torch.randn(pages, page, 1, D, device="cuda", dtype=torch.bfloat16) * 0.05
    v_cache = torch.randn_like(k_cache) * 0.05
    static = {
        "block_table": torch.zeros(bs, pages, device="cuda", dtype=torch.int32),
        "kvlen": torch.zeros(bs, device="cuda", dtype=torch.int32),
        "token_to_req": torch.arange(bs, device="cuda", dtype=torch.int32),
        "positions": torch.zeros(bs, device="cuda", dtype=torch.int32),
        "logits": torch.empty(bs, columns, device="cuda", dtype=torch.float32),
        "visible": torch.empty(bs, device="cuda", dtype=torch.int32),
        "indices": torch.empty(bs, topk, device="cuda", dtype=torch.int32),
    }
    scratch_width = qsa_block_topk_scratch_width(columns, topk)
    if scratch_width:
        static["scratch"] = torch.empty(bs, scratch_width, device="cuda", dtype=torch.int32)
    q = torch.randn(bs, H, D, device="cuda", dtype=torch.bfloat16) * 0.1
    k_normed = torch.randn(slots, 128, device="cuda", dtype=torch.bfloat16)
    index_rows = write_indexer_k_rows(k_normed, amax_floor=0.0)
    q_idx = torch.randn(bs, 4, 128, device="cuda", dtype=torch.bfloat16)
    q_fp8, q_scale = quantize_indexer_q(q_idx, amax_floor=0.0)
    weights_out = torch.randn(bs, 4, device="cuda", dtype=torch.float32) * q_scale * 0.05

    def stage(perm, lens):
        static["block_table"].copy_(perm.view(1, pages).repeat(bs, 1))
        static["kvlen"].copy_(torch.tensor(lens, device="cuda", dtype=torch.int32))
        static["positions"].copy_(
            torch.tensor([l - 1 for l in lens], device="cuda", dtype=torch.int32)
        )

    def run():
        sdsa_indexer_scores_paged(
            q_fp8, weights_out, index_rows, static["block_table"], static["token_to_req"],
            static["positions"], static["kvlen"], static["logits"], static["visible"],
            num_progs=4,
        )
        qsa_block_topk(
            static["logits"], static["visible"], static["indices"], static.get("scratch")
        )
        row_limit = static["kvlen"].index_select(0, static["token_to_req"].to(torch.int64))
        return sdsa_sparse_paged_attention(
            q, k_cache, v_cache, static["indices"], static["block_table"],
            static["token_to_req"], row_limit=row_limit, decode=True,
        )

    stage(torch.randperm(pages, dtype=torch.int32), [130, 300])
    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        with torch.cuda.graph(graph, stream=stream):
            out = run()
    torch.cuda.current_stream().wait_stream(stream)

    offsets = torch.arange(page, device="cuda")
    for perm, lens in ((torch.randperm(pages, dtype=torch.int32), [450, 77]),
                       (torch.randperm(pages, dtype=torch.int32), [511, 200])):
        stage(perm, lens)
        graph.replay()
        torch.cuda.synchronize()
        # Compare each request against the eager torch indexer path on the same pages.
        for r in range(bs):
            kv_len = lens[r]
            page_ids = static["block_table"][r, : (kv_len + page - 1) // page].to(torch.int64)
            slots_r = (page_ids[:, None] * page + offsets[None, :]).reshape(-1)[:kv_len]
            k_codes, k_scale = read_indexer_k_rows(index_rows.index_select(0, slots_r))
            old_logits = sdsa_indexer_scores(
                q_fp8[r : r + 1], weights_out[r : r + 1], k_codes, k_scale
            )
            diff = (old_logits - static["logits"][r : r + 1, :kv_len]).abs().max().item()
            assert diff < 1e-4, diff
            vis = torch.tensor([kv_len], device="cuda", dtype=torch.int32)
            want_idx = sdsa_topk_rows(old_logits, vis, topk=topk)
            assert torch.equal(static["indices"][r : r + 1], want_idx)
        ref = sdsa_sparse_paged_attention(
            q, k_cache, v_cache, static["indices"], static["block_table"],
            static["token_to_req"],
            row_limit=static["kvlen"].index_select(0, static["token_to_req"].to(torch.int64)),
            decode=True,
        )
        assert torch.equal(out, ref)



def test_sdsa_indexer_prefill_paged_matches_torch_and_selection():
    """FREETOKEN_SDSA_PREFILL_TRITON: the paged prefill scoring kernel (tensor-core bf16
    dots over the 132-byte slab, fp32 accumulation) matches the eager fp32 scoring and the
    exact top-k selection, with a scattered page table and ragged visibility."""
    from freetoken.kernel.triton.sdsa import (
        quantize_indexer_q,
        read_indexer_k_rows,
        sdsa_indexer_scores,
        sdsa_topk_rows,
        write_indexer_k_rows,
    )
    from freetoken.kernel.triton.sdsa_indexer import sdsa_indexer_scores_paged_prefill

    torch.manual_seed(17)
    pages, page, rows, topk = 6, PAGE_SIZE, 10, 32
    slots = pages * page
    columns = slots
    n_k = torch.randn(slots, 128, device="cuda", dtype=torch.bfloat16)
    slab_rows = write_indexer_k_rows(n_k, amax_floor=0.0)
    perm = torch.randperm(pages, device="cuda", dtype=torch.int32) + 1
    slab = torch.zeros(int(perm.max().item()) + 1, page, 132, device="cuda", dtype=torch.uint8)
    slab[perm.to(torch.int64)] = slab_rows.view(pages, page, 132)
    slab = slab.view(-1, 132)
    q_idx = torch.randn(rows, 4, 128, device="cuda", dtype=torch.bfloat16)
    q_fp8, q_scale = quantize_indexer_q(q_idx, amax_floor=0.0)
    weights_out = torch.randn(rows, 4, device="cuda", dtype=torch.float32) * q_scale * 0.05
    page_row = perm.contiguous()
    visible = torch.tensor([5, 17, 64, 65, 130, 200, 256, 300, 371, 384], device="cuda", dtype=torch.int32)

    logits = torch.full((rows, columns), -999.0, device="cuda", dtype=torch.float32)
    sdsa_indexer_scores_paged_prefill(
        q_fp8, weights_out, slab, page_row, visible, logits,
        rows=4, tiles_per_prog=1,
    )
    torch.cuda.synchronize()
    offsets = torch.arange(page, device="cuda")
    got = sdsa_topk_rows(logits, visible, topk)
    for t in range(rows):
        lim = int(visible[t])
        pids = page_row[: (lim + page - 1) // page].to(torch.int64)
        slots_t = (pids[:, None] * page + offsets[None, :]).reshape(-1)[:lim]
        k_codes, k_scale = read_indexer_k_rows(slab.index_select(0, slots_t))
        old = sdsa_indexer_scores(q_fp8[t:t + 1], weights_out[t:t + 1], k_codes, k_scale)
        diff = (old - logits[t:t + 1, :lim]).abs().max().item()
        assert diff < 1e-4, (t, diff)
        want = sdsa_topk_rows(old, visible[t:t + 1], topk)
        assert torch.equal(got[t:t + 1].sort(dim=1).values, want.sort(dim=1).values), t


def test_sdsa_host_kv_staged_selected_rows_bit_exact(monkeypatch):
    """FREETOKEN_SDSA_STAGE_SELECTED: staging the selected host K/V rows in VRAM gives the
    direct host-read attention's bits and copies every selected row."""
    import freetoken.kvcache.sdsa_pool as sp
    from freetoken.distributed.info import DistributedInfo
    from freetoken.kernel.triton.sdsa import sdsa_sparse_paged_attention

    monkeypatch.setattr("freetoken.kvcache.mha_pool.get_tp_info", lambda: DistributedInfo(rank=0, size=1))
    monkeypatch.setenv("FREETOKEN_SDSA_KV_HOST", "1")
    monkeypatch.setattr(sp, "_SDSA_STAGE_SELECTED", True)
    torch.manual_seed(8)
    pages = 6
    pool = sp.SDSAKVCache(
        num_kv_heads=1, num_layers=1, head_dim=256, num_pages=pages, page_size=64,
        dtype=torch.bfloat16, device="cuda", index_head_dim=128, num_index_layers=1, layer_ids=(0,),
    )
    assert pool.has_staging
    k_src = torch.randn(pages, 64, 1, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    v_src = torch.randn(pages, 64, 1, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    pool.k_cache(0).copy_(k_src)
    pool.v_cache(0).copy_(v_src)
    bt = torch.tensor([[3, 0], [5, 2], [1, 4]], device="cuda", dtype=torch.int32)
    t2r = torch.tensor([0, 0, 1, 1, 2], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([100, 120, 70], device="cuda", dtype=torch.int32)
    limit = lengths.index_select(0, t2r.to(torch.int64))
    indices = torch.randint(0, 128, (5, 32), device="cuda", dtype=torch.int32)
    indices = torch.where(indices < limit[:, None], indices, torch.full_like(indices, -1))
    q = torch.randn(5, 16, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    direct = sdsa_sparse_paged_attention(
        q, pool.k_cache(0), pool.v_cache(0), indices, bt, t2r, row_limit=limit, decode=False,
    )
    page_ids = torch.tensor([3, 0, 5, 2, 1, 4], device="cuda", dtype=torch.int32)
    k_st, v_st = pool.staged_kv(0, page_ids, indices, t2r, bt)
    staged = sdsa_sparse_paged_attention(
        q, k_st, v_st, indices, bt, t2r, row_limit=limit, decode=False,
    )
    torch.cuda.synchronize()
    assert torch.equal(direct, staged)
    for r in range(5):
        req, lim = int(t2r[r]), int(limit[r])
        for c in range(indices.shape[1]):
            tok = int(indices[r, c])
            if tok < 0:
                continue
            pg, off = int(bt[req, tok // 64]), tok % 64
            assert torch.equal(k_st[pg, off], pool.k_cache(0)[pg, off])
            assert torch.equal(v_st[pg, off], pool.v_cache(0)[pg, off])


def test_sdsa_fp8_host_kv_staged_rows_and_decode_reads_match_vram(monkeypatch):
    """fp8 K/V codes in host memory: the store, a decode's direct reads and a prompt's staged rows give the VRAM pool's bits."""
    import freetoken.kvcache.sdsa_pool as sp
    from freetoken.distributed.info import DistributedInfo
    from freetoken.kernel.triton.qsa import qsa_sparse_paged_attention
    from freetoken.kvcache.format import FP8_DS_MLA

    monkeypatch.setattr("freetoken.kvcache.mha_pool.get_tp_info", lambda: DistributedInfo(rank=0, size=1))
    monkeypatch.setattr(sp, "_SDSA_STAGE_SELECTED", True)
    pages, tokens, topk = 6, 300, 128
    g = torch.Generator(device="cuda").manual_seed(9)
    k, v = ((torch.randn(tokens, 256, device="cuda", generator=g) * 0.3).to(torch.bfloat16) for _ in range(2))
    table = torch.tensor([[3, 0, 5, 2, 1]], device="cuda", dtype=torch.int32)
    pos = torch.arange(tokens, device="cuda")
    loc = (table[0, pos // 64] * 64 + pos % 64).to(torch.int32)
    pools = []
    for host in ("0", "1"):
        monkeypatch.setenv("FREETOKEN_SDSA_KV_HOST", host)
        pools.append(sp.SDSAKVCache(
            num_kv_heads=1, num_layers=1, head_dim=256, num_pages=pages, page_size=64, dtype=torch.bfloat16, device="cuda",
            index_head_dim=128, num_index_layers=1, layer_ids=(0,), kv_format=FP8_DS_MLA,
        ))
        pools[-1].store_kv(k, v, loc, 0)
    vram, on_host = pools
    assert on_host.has_staging and not vram.has_staging
    assert torch.equal(vram.k_cache(0), on_host.k_cache(0)) and torch.equal(vram.v_scale(0), on_host.v_scale(0))
    q = (torch.randn(4, 9, 256, device="cuda", generator=g) * 0.2).to(torch.bfloat16)
    indices = torch.stack([torch.randperm(tokens, device="cuda", generator=g)[:topk] for _ in range(4)]).to(torch.int32)
    indices[1, 50:] = -1
    t2r = torch.zeros(4, device="cuda", dtype=torch.int32)

    def attend(pool, kc, vc, decode):
        return qsa_sparse_paged_attention(q, kc, vc, indices, table, t2r, decode=decode, kv_format=FP8_DS_MLA,
                                          k_scale=pool.k_scale(0), v_scale=pool.v_scale(0))

    want = attend(vram, vram.k_cache(0), vram.v_cache(0), True)
    assert torch.equal(attend(on_host, on_host.k_cache(0), on_host.v_cache(0), True), want)
    staged = on_host.staged_kv(0, table[0], indices, t2r, table)
    assert torch.equal(attend(on_host, *staged, True), want)


def test_sdsa_fp8_ds_mla_store_attention_equals_dequantized_bf16(monkeypatch):
    """FREETOKEN kv fp8_ds_mla: store quantizes K/V like the reference rows (528 B/token, 2 scales a slab)
    and sparse attention on the fp8 cache equals attention on the dequantized BF16 cache."""
    from freetoken.distributed.info import DistributedInfo
    from freetoken.kernel.triton.sdsa import sdsa_sparse_paged_attention
    from freetoken.kvcache.format import FP8_DS_MLA
    from freetoken.kvcache.sdsa_pool import SDSAKVCache
    from freetoken.models.mistral5_nano.reference import read_fp8_ds_mla_rows, write_fp8_ds_mla_rows

    monkeypatch.setattr("freetoken.kvcache.mha_pool.get_tp_info", lambda: DistributedInfo(rank=0, size=1))
    torch.manual_seed(17)
    pages, page_size, tokens = 4, 64, 128
    pool = SDSAKVCache(
        num_kv_heads=1, num_layers=1, head_dim=256, num_pages=pages, page_size=page_size,
        dtype=torch.bfloat16, device="cuda", index_head_dim=128, num_index_layers=1, layer_ids=(0,),
        kv_format=FP8_DS_MLA,
    )
    assert pool.k_cache(0).dtype is torch.uint8 and pool.k_cache(0).shape == (pages, page_size, 1, 256)
    assert pool.k_scale(0).shape == (pages * page_size, 1, 2)
    k = (torch.randn(tokens, 256, device="cuda", dtype=torch.bfloat16) * 0.3)
    v = (torch.randn(tokens, 256, device="cuda", dtype=torch.bfloat16) * 0.3)
    out_loc = torch.arange(tokens, device="cuda", dtype=torch.int32)
    pool.store_kv(k, v, out_loc, 0)
    # reference row layout [K | V | 4 scales] -> codes/scales match the GPU store
    ref_rows = write_fp8_ds_mla_rows(k.cpu(), v.cpu())
    k_codes = pool.k_cache(0).reshape(-1, 1, 256).index_select(0, out_loc.long())[:, 0].cpu()
    v_codes = pool.v_cache(0).reshape(-1, 1, 256).index_select(0, out_loc.long())[:, 0].cpu()
    ks = pool.k_scale(0).index_select(0, out_loc.long())[:, 0].cpu()
    vs = pool.v_scale(0).index_select(0, out_loc.long())[:, 0].cpu()
    assert torch.equal(k_codes, ref_rows[:, :256])
    assert torch.equal(v_codes, ref_rows[:, 256:512])
    scales = ref_rows[:, 512:528].contiguous().view(torch.float32)
    assert torch.equal(torch.cat([ks, vs], dim=-1), scales)
    # dequantized BF16 cache equals reference dequantization
    kd, vd, _ = read_fp8_ds_mla_rows(ref_rows)
    kd_full = torch.zeros(pages * page_size, 1, 256, dtype=torch.bfloat16)
    vd_full = torch.zeros_like(kd_full)
    kd_full[:tokens, 0] = kd.to(torch.bfloat16)
    vd_full[:tokens, 0] = vd.to(torch.bfloat16)
    kd_bf = kd_full.view(pages, page_size, 1, 256).cuda()
    vd_bf = vd_full.view(pages, page_size, 1, 256).cuda()
    q = torch.randn(tokens, 16, 256, device="cuda", dtype=torch.bfloat16) * 0.2
    topk = 32
    pos = torch.arange(tokens, device="cuda", dtype=torch.int32)
    lin = torch.randint(0, tokens, (tokens, topk), device="cuda", dtype=torch.int32)
    indices = torch.where(lin < pos[:, None], lin, torch.full_like(lin, -1))
    bt = torch.arange(pages, device="cuda", dtype=torch.int32).view(1, pages)
    t2r = torch.zeros(tokens, device="cuda", dtype=torch.int32)
    limit = (pos + 1).to(torch.int32)
    fp8_out = sdsa_sparse_paged_attention(
        q, pool.k_cache(0), pool.v_cache(0), indices, bt, t2r, row_limit=limit,
        kv_format=FP8_DS_MLA, k_scale=pool.k_scale(0), v_scale=pool.v_scale(0), decode=True,
    )
    bf_out = sdsa_sparse_paged_attention(
        q, kd_bf, vd_bf, indices, bt, t2r, row_limit=limit, decode=True,
    )
    torch.cuda.synchronize()
    assert torch.equal(fp8_out, bf_out), (fp8_out.float() - bf_out.float()).abs().max().item()
