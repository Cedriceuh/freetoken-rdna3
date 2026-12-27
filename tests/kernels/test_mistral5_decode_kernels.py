"""FREETOKEN_MISTRAL_FUSED: int8 rows, the drafts' MXFP4 head, the indexer scores, the missing experts' copies and the
short reads' attention, each against what it replaces."""
import glob
import os
import re
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None, reason="needs an AMD GPU")
BF, D = torch.bfloat16, "cuda"
ROW_BYTES = (4096, 256, 4096, 256)


def _int8_rows(n, k):
    from freetoken.kernel.triton.mistral5_fused import Int8Rows

    return Int8Rows(torch.randint(-127, 128, (n, k), dtype=torch.int8, device=D), torch.rand(n, device=D) * 1e-3 + 1e-4)


def _banks(layers=1, experts=64, slots=16):
    from freetoken.kernel.pinned import device_ptr

    src = [[torch.randint(0, 256, (experts, b), dtype=torch.uint8).pin_memory() for b in ROW_BYTES] for _ in range(layers)]
    dst = [torch.zeros((slots, b), dtype=torch.uint8, device=D) for b in ROW_BYTES]
    return src, dst, [[device_ptr(t) for t in row] for row in src], [t.data_ptr() for t in dst]


def _check_rows(src, dst, slots, rows, count):
    for bank, pool in zip(src, dst):
        assert torch.equal(pool[slots[:count].long()].cpu(), bank[rows[:count].long().cpu()])
        rest = torch.ones(pool.shape[0], dtype=torch.bool, device=D)
        rest[slots[:count].long()] = False
        assert not pool[rest].any()  # no other slot written


def test_int8_gemv_matches_the_product():
    from freetoken.kernel.triton.mistral5_fused import gemv_rows

    torch.manual_seed(0)
    w, x = _int8_rows(700, 3072), torch.randn(6, 3072, device=D).to(BF)
    ref = x.double() @ (w.q.double() * w.scale.double()[:, None]).T
    got = gemv_rows(x, w, out_dtype=torch.float32)
    assert ((got.double() - ref).norm() / ref.norm()).item() < 1e-5
    assert torch.equal(got[4:5], gemv_rows(x[4:5], w, out_dtype=torch.float32))


def test_sdsa_scores_match_the_paged_scorer():
    from freetoken.kernel.sdsa_score import sdsa_scores
    from freetoken.kernel.triton.sdsa import write_indexer_k_rows
    from freetoken.kernel.triton.sdsa_indexer import sdsa_indexer_scores_paged

    torch.manual_seed(1)
    columns, rows = 8192, 3
    slab = write_indexer_k_rows(torch.randn(columns + 640, 128, device=D))
    table = torch.randperm(columns // 64, device=D).to(torch.int32)[None]
    q = torch.randint(0, 256, (rows, 4, 128), dtype=torch.uint8, device=D).view(torch.float8_e4m3fn).float().nan_to_num(0)
    w, req = torch.rand(rows, 4, device=D) * 1e-3, torch.zeros(rows, dtype=torch.int32, device=D)
    pos = torch.arange(columns - 11, columns - 8, device=D, dtype=torch.int32)
    seq = torch.tensor([columns - 8], device=D, dtype=torch.int32)
    ref, vis_ref = torch.zeros((rows, columns), device=D), torch.zeros(rows, dtype=torch.int32, device=D)
    sdsa_indexer_scores_paged(q, w, slab, table, req, pos, seq, ref, vis_ref)
    for group in (1, 3):
        got, vis = torch.zeros_like(ref), torch.zeros_like(vis_ref)
        sdsa_scores(q.half(), w, slab, table, req, pos, seq, got, vis, group=group)
        assert torch.equal(vis, vis_ref)
        for r in range(rows):
            a, b = got[r, : int(vis[r])], ref[r, : int(vis[r])]
            assert (a - b).abs().max() <= 2e-6 * b.abs().max()


@pytest.mark.parametrize("group", [16, 64])
def test_chunk_scores_match_the_paged_scorer(group):
    from freetoken.kernel.sdsa_score import sdsa_scores_chunk
    from freetoken.kernel.triton.sdsa import write_indexer_k_rows
    from freetoken.kernel.triton.sdsa_indexer import sdsa_indexer_scores_paged_prefill

    torch.manual_seed(6)
    columns, rows = 8192 + 64, 70
    slab = write_indexer_k_rows(torch.randn(columns + 640, 128, device=D))
    table = torch.randperm(columns // 64 + 4, device=D).to(torch.int32)
    q = torch.randint(0, 256, (rows, 4, 128), dtype=torch.uint8, device=D).view(torch.float8_e4m3fn).float().nan_to_num(0)
    w = torch.rand(rows, 4, device=D) * 1e-3
    visible = torch.arange(columns - rows, columns, device=D, dtype=torch.int32)
    visible[:3] = torch.tensor([0, 1, 300], device=D)
    ref, got = (torch.full((rows, columns), -7.0, device=D) for _ in range(2))
    sdsa_indexer_scores_paged_prefill(q, w, slab, table, visible, ref)
    sdsa_scores_chunk(q.half(), w, slab, table, visible, got, group=group)
    assert (got - ref).abs().max() <= 2e-6 * ref.abs().max()
    past = torch.arange(columns, device=D)[None] >= visible[:, None]
    assert (got[past] == -7.0).all()  # nothing written past a row's keys


@pytest.mark.parametrize("columns", [1024, 8192, 40960, 200064])
def test_one_pass_topk_is_the_radix_topk(columns):
    from freetoken.kernel.sdsa_topk import SCRATCH_WIDTH, sdsa_topk
    from freetoken.kernel.triton.sdsa import sdsa_topk_rows

    torch.manual_seed(7)
    edges = [0, 1, 2047, 2048, 2049, 4095, 4096, 4097, 6144, 6145, 8191, 8192, 8193, columns - 1, columns, columns + 9]
    visible = torch.tensor(edges, dtype=torch.int32, device=D)
    shape = (len(edges), columns)
    noise, ramp = torch.randn(shape, device=D), torch.arange(columns, device=D).float().expand(shape)
    cases = dict(noise=noise, zeros=noise * 0, ties=(noise * 2).round(), rising=ramp, falling=-ramp,
                 holes=noise.masked_fill(torch.rand(shape, device=D) < 0.97, float("-inf")))
    for name, logits in cases.items():
        logits = logits.contiguous()
        ref = sdsa_topk_rows(logits, visible.clamp(max=columns), 2048)
        for per in (8, 16):
            out = torch.full((len(edges), 2048), -7, dtype=torch.int32, device=D)
            sdsa_topk(logits, visible, out, torch.empty((len(edges), SCRATCH_WIDTH), dtype=torch.int32, device=D), per=per)
            assert torch.equal(out, ref), (name, per)


@pytest.mark.parametrize("int8", [False, True])
def test_head_top1_finds_the_full_heads_argmax(int8):
    from freetoken.kernel.triton.mistral5_fused import head_top1, quantize_mxfp4

    torch.manual_seed(2)
    n, k = 4096, 1024
    weight = _int8_rows(n, k) if int8 else (torch.randn(n, k, device=D) * 0.02).to(BF)
    full = weight.q.float() * weight.scale[:, None] if int8 else weight.float()
    want = torch.tensor([5, 4095, 1234], device=D)
    x = (torch.randn(3, k, device=D) + 8 * full[want] / full[want].norm(dim=1, keepdim=True)).to(BF)
    logits = x.float() @ full.T
    best = head_top1(x, weight, *quantize_mxfp4(weight), id_offset=100)
    assert torch.equal(best[:, 1].long() - 100, logits.argmax(1))
    torch.testing.assert_close(best[:, 0], logits.amax(1), rtol=1e-3, atol=0)


@pytest.mark.parametrize("rows", [1, 6])
def test_copy_plan_rides_the_first_launch(rows):
    from freetoken.kernel.triton.mistral5_fused import CopyPlan, gemv_rows

    torch.manual_seed(3)
    src, dst, src_ptrs, dst_ptrs = _banks()
    slots = torch.tensor([3, 9, 0, 15, 7], dtype=torch.int32, device=D)
    ids = torch.tensor([60, 2, 33, 7, 1], dtype=torch.int32, device=D)
    x, w = torch.randn(rows, 3072, device=D).to(BF), torch.randn(600, 3072, device=D).to(BF)
    plan = CopyPlan(torch.tensor(dst_ptrs, device=D), torch.tensor(src_ptrs[0], device=D), slots, ids,
                    torch.tensor([4], device=D), ROW_BYTES)
    assert torch.equal(gemv_rows(x, w, copy=plan), gemv_rows(x, w))
    assert plan.done
    _check_rows(src[0], dst, slots, ids, 4)


@pytest.mark.parametrize("rows", [1, 6])
def test_copy_engine_brings_the_rows_between_two_launches(rows):
    from freetoken.kernel.expert_dma import ExpertDma
    from freetoken.kernel.triton.mistral5_fused import DmaPlan, gemv_rows

    torch.manual_seed(4)
    src, dst, src_ptrs, dst_ptrs = _banks(layers=2)
    torch.cuda.synchronize()
    dma = ExpertDma(src_ptrs, [dst_ptrs, dst_ptrs], [list(ROW_BYTES)] * 2, D)
    try:
        x, w = torch.randn(rows, 3072, device=D).to(BF), _int8_rows(600, 3072)
        ref = gemv_rows(x, w)
        for step, count in enumerate((5, 0, 3)):
            for t in dst:
                t.zero_()
            slots = torch.randperm(16, device=D)[:5].to(torch.int32)
            ids = torch.randperm(64, device=D)[:5].to(torch.int32)
            plan = DmaPlan(dma, slots, ids, torch.tensor([count], device=D), layer=step % 2)
            assert torch.equal(gemv_rows(x, w, copy=plan), ref)
            assert plan.rung and not plan.done  # more rows than a launch takes must not wait at once
            assert torch.equal(gemv_rows(x, w, copy=plan), ref)
            assert plan.done
            _check_rows(src[step % 2], dst, slots, ids, count)
        assert dma.stats()[0] == 8
    finally:
        torch.cuda.synchronize()
        dma.close()


@pytest.mark.parametrize("rows", [1, 3])
def test_experts_in_one_launch_wait_for_their_own_rows(rows):
    from freetoken.kernel.expert_dma import ExpertDma
    from freetoken.kernel.mistral5_expert_step import expert_step
    from freetoken.kernel.pinned import device_ptr
    from freetoken.kernel.triton.mistral5_fused import combine_routes, expert_project

    torch.manual_seed(8)
    inner, experts, slots = 1856, 64, 40
    shapes = [(inner, 384), (inner, 24), (768, inner // 2), (768, inner // 32)]
    src = [torch.randint(*((112, 119) if i % 2 else (0, 256)), (experts, *s), dtype=torch.uint8).pin_memory()
           for i, s in enumerate(shapes)]
    pool = [torch.zeros((slots, *s), dtype=torch.uint8, device=D) for s in shapes]
    dma = ExpertDma([[device_ptr(t) for t in src]], [[t.data_ptr() for t in pool]], [[a * b for a, b in shapes]], D)
    try:
        held = torch.randperm(experts)[:slots]
        x, weights = torch.randn(rows, 768, device=D) * 40, torch.rand(rows, 10, device=D)
        for count in (0, 5, 1):
            for t, s in zip(pool, src):
                t.copy_(s[held])
            ids = torch.randperm(slots, device=D)[: rows * 10].view(rows, 10).to(torch.int32)
            inside = expert_project(x, pool[0], pool[1], ids, w1=True).view(rows * 10, inner)
            ref = combine_routes(expert_project(inside, pool[2], pool[3], ids, w1=False), weights).float()
            filled = ids.view(-1)[:6].clone()
            for t in pool:
                t[filled[:count].long()] = 0
            num, wanted = torch.tensor([count], device=D), held.to(D)[filled.long()].to(torch.int32)
            dma.publish(filled, wanted, num, 0)
            got = expert_step(x, pool, ids, weights, dma.step, mail=dma.mail, counter=dma.counter, filled=filled, num=num)
            assert ((got.float() - ref).norm() / ref.norm()).item() < 1e-3
            assert not dma.step.ready.any()  # the counters are back to zero for the next launch
    finally:
        torch.cuda.synchronize()
        dma.close()


_ATTENTION = """
import torch
from freetoken.kernel.triton.sdsa import sdsa_sparse_paged_attention
torch.manual_seed(5); D = "cuda"; m = 2048
kc, vc = (torch.randn(64, 64, 1, 256, device=D).bfloat16() for _ in range(2))
p = torch.arange(m, device=D)
for rows in (3, 20, 54, 300, 512):
    vis = 1500 + torch.arange(rows, device=D)
    idx = torch.where(p[None] < vis[:, None], p[None], -1).to(torch.int32)
    q = torch.randn(rows, 8, 256, device=D).bfloat16()
    table = torch.randperm(64, device=D).to(torch.int32)[None]
    out = sdsa_sparse_paged_attention(q, kc, vc, idx, table, torch.zeros(rows, dtype=torch.int32, device=D))
    k, v = (c[table[0][p // 64].long(), p % 64, 0].double() for c in (kc, vc))
    s = torch.einsum("thd,nd->thn", q.double(), k) / 16
    ref = torch.einsum("thn,nd->thd", s.masked_fill(p[None, None] >= vis[:, None, None], float("-inf")).softmax(-1), v)
    assert ((out.double() - ref).norm() / ref.norm()).item() < 3e-3, rows
"""


def test_short_read_attention_uses_no_scratch(tmp_path):
    """The spilling profile returned NaN at random on a 7900 XTX (FREETOKEN_QSA_NO_SPILL): the bug needs a loaded
    server, the spill is what a test can see."""
    env = {**os.environ, "TRITON_CACHE_DIR": str(tmp_path), "FREETOKEN_QSA_NO_SPILL": "1"}
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run([sys.executable, "-c", _ATTENTION], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    built = [f for f in glob.glob(f"{tmp_path}/**/*.amdgcn", recursive=True) if "gqa_splitk" in f]
    assert built
    for f in built:
        with open(f, errors="ignore") as fh:
            assert re.findall(r"\.private_segment_fixed_size:\s*(\d+)", fh.read()) == ["0"], f
