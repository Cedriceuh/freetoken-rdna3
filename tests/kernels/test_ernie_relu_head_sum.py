"""ERNIE 5.5 Flash's prefill indexer scores: the head reduction in one kernel pass, and the selection built on it."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_the_head_sum_is_the_torch_form_to_the_last_bits():
    from freetoken.kernel.triton.ernie_rows import relu_head_sum

    torch.manual_seed(0)
    rows, heads, keys = 7, 64, 5000  # a key count that is not a block multiple
    dots = torch.randn(rows * heads, keys, device="cuda")
    w = torch.randn(rows, heads, device="cuda")
    ref = torch.bmm(w.unsqueeze(1), torch.relu(dots).view(rows, heads, keys)).squeeze(1)
    out = relu_head_sum(dots, w)
    assert out.shape == ref.shape and out.dtype == torch.float32
    assert (out - ref).abs().max().item() <= 1e-5 * ref.abs().max().item(), "the heads' sum, in another order"
    table = torch.full((rows, keys + 300), -7.0, device="cuda")
    relu_head_sum(dots, w, table[:, 100:100 + keys])  # into a slice of a wider table
    assert torch.equal(table[:, 100:100 + keys], out)
    assert bool((table[:, :100] == -7.0).all()) and bool((table[:, 100 + keys:] == -7.0).all()), "nothing outside it"


def test_the_kernel_selection_is_the_torch_selection():
    from freetoken.models.ernie55 import attention

    torch.manual_seed(1)
    heads, dim, topk, window, prefix, rows = 64, 128, 2048, 128, 40000, 256
    k_i = (torch.randn(prefix + rows, dim, device="cuda") * 0.5).to(torch.bfloat16)
    q_i = (torch.randn(rows, heads, dim, device="cuda") * 0.5).to(torch.bfloat16)
    w = torch.randn(rows, heads, device="cuda").to(torch.bfloat16)
    positions = torch.arange(prefix, prefix + rows, device="cuda")
    out = {}
    for arm in (False, True):
        out[arm] = attention.select_rows_table(q_i, k_i, w, window=window, topk=topk, positions=positions, kernel=arm)
    (sel0, n0), (sel1, n1) = out[False], out[True]
    assert torch.equal(n0, n1) and sel0.shape == sel1.shape
    # a row's two selections may trade ONE key at the top-k's edge (scores equal to ~2e-7): no more than that
    for a, b in zip(sel0.tolist(), sel1.tolist()):
        assert len(set(a) ^ set(b)) <= 2, "more than a near-tie at the edge"
    assert (sel0 == sel1).all(dim=1).float().mean().item() > 0.98
