"""FREETOKEN_QSA_NATIVE: the attention over the QSA selection in one native launch (kernel/qsa_prefill.py) against fp64,
with empty entries, several requests and K/V heads, the output gate, and a row's bits independent of the other rows."""

from __future__ import annotations

import pytest
import torch

from freetoken.utils.arch import get_rocm_gfx_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not (get_rocm_gfx_arch() or "").startswith("gfx11"),
                                reason="needs a gfx11 GPU")
H, PAGE = 256, 128


def _case(rows: int, kv_heads: int, requests: int, tokens: int, picked: int, seed: int):
    g = torch.Generator("cuda").manual_seed(seed)
    per_req = -(-tokens // PAGE)
    pages = per_req * requests
    k, v = (torch.randn(pages, PAGE, kv_heads, H, device="cuda", generator=g).bfloat16() for _ in range(2))
    q = torch.randn(rows, 8 * kv_heads, H, device="cuda", generator=g).bfloat16()
    table = torch.randperm(pages, device="cuda", generator=g).int().view(requests, per_req)
    req = torch.randint(0, requests, (rows,), device="cuda", generator=g).int().sort().values
    idx = torch.rand(rows, tokens, device="cuda", generator=g).argsort(1)[:, :picked].sort(1).values.int()
    idx = idx.masked_fill(torch.rand(idx.shape, device="cuda", generator=g) < 0.1, -1)
    idx[:, 0] = idx[:, 0].clamp(min=0)  # at least one token a row
    gate = torch.randn(rows, 8 * kv_heads, H, device="cuda", generator=g).bfloat16() * 3
    return q, k, v, idx, table, req, gate


def _exact(q, k, v, idx, table, req):
    rows, kv = q.shape[0], k.shape[2]
    ok, j = idx >= 0, idx.clamp(min=0).long()
    phys = table[req.long()[:, None], j // PAGE].long() * PAGE + j % PAGE
    kk, vv = (t.view(-1, kv, H)[phys].double() for t in (k, v))  # [rows, picked, kv, H]
    s = torch.einsum("rkhd,rnkd->rkhn", q.view(rows, kv, 8, H).double(), kk) / H**0.5
    s = s.masked_fill(~ok[:, None, None], float("-inf"))
    return torch.einsum("rkhn,rnkd->rkhd", s.softmax(-1), vv).reshape(q.shape)


@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize("rows,requests,tokens,picked", [(1, 1, 40, 33), (5, 2, 700, 515), (24, 6, 3000, 2051), (300, 3, 2600, 2051)])
@pytest.mark.parametrize("waves", [4, 8, 16])
def test_against_fp64(rows, requests, tokens, picked, kv_heads, waves):
    from freetoken.kernel import qsa_prefill as qp

    *args, gate = _case(rows, kv_heads, requests, tokens, picked, rows + waves)
    assert qp.supports(*args[:3])
    want = _exact(*args)
    out = qp.attend(*args, torch.full_like(args[0], float("nan")), waves=waves).double()
    assert ((out - want).norm() / want.norm()).item() < 6e-3 and not out.isnan().any()
    gated = qp.attend(*args, torch.full_like(args[0], float("nan")), gate, waves=waves).double()
    want = want * gate.double().sigmoid()
    assert ((gated - want).norm() / want.norm()).item() < 8e-3 and not gated.isnan().any()


@pytest.mark.parametrize("decode", [False, True])
def test_an_empty_entry_reads_nothing(decode):
    """Row 0 of the K/V, which no row selects, holds NaN: a pool that was never written (a staging buffer)."""
    from freetoken.kernel import qsa_prefill as qp

    q, k, v, idx, table, req, gate = _case(40, 1, 2, 700, 515, 9)
    owner, page = (table == 0).nonzero()[0].tolist()
    idx = idx.masked_fill((req[:, None] == owner) & (idx == page * PAGE), -1)
    want = _exact(q, k, v, idx, table, req)
    k.view(-1, 1, H)[0] = float("nan")
    v.view(-1, 1, H)[0] = float("nan")
    assert (idx < 0).any(1).all()
    out = qp.attend(q, k, v, idx, table, req, torch.empty_like(q), decode=decode).double()
    assert not out.isnan().any() and ((out - want).norm() / want.norm()).item() < 6e-3


def test_rows_do_not_depend_on_each_other():
    from freetoken.kernel import qsa_prefill as qp

    q, k, v, idx, table, req, gate = _case(36, 1, 4, 2600, 2051, 3)
    whole = qp.attend(q, k, v, idx, table, req, torch.empty_like(q), gate, decode=True)
    for rows in (1, 4, 13):
        part = qp.attend(q[:rows], k, v, idx[:rows], table, req[:rows], torch.empty_like(q[:rows]), gate[:rows], decode=True)
        assert torch.equal(part, whole[:rows]), rows
    for _ in range(20):
        assert torch.equal(qp.attend(q, k, v, idx, table, req, torch.empty_like(q), gate, decode=True), whole)


@pytest.mark.parametrize("decode,rows", [(False, 700), (True, 20)])
def test_as_served(monkeypatch, decode, rows):
    """Through qsa_sparse_paged_attention: as close to fp64 as the Triton kernel."""
    from freetoken.kernel import qsa_prefill as qp
    from freetoken.kernel.triton.qsa import attend as A

    q, k, v, idx, table, req, gate = _case(rows, 1, 2, 2600, 2051, 5)
    want = _exact(q, k, v, idx, table, req) * (gate.double().sigmoid() if decode else 1)
    err = []
    for level in (0, 2):
        monkeypatch.setattr(qp, "LEVEL", level)
        out = A.qsa_sparse_paged_attention(q, k, v, idx, table, req, decode=decode, gate=gate if decode else None)
        err.append(((out.double().view(q.shape) - want).norm() / want.norm()).item())
    assert err[1] < 1.1 * err[0], err
