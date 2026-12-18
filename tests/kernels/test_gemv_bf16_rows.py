"""``gemv_bf16`` with several rows (one reduce launch for all of them) gives each row exactly its batch-of-one bits."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("shape", [(512, 3072), (768, 3072), (3072, 768), (2256, 3072)])
def test_fp32_output_matches_fp32_reference(shape):
    """Mistral's fast head/router/dense path (N6.6): BF16 weights read once, fp32 accumulation and output."""
    import torch.nn.functional as F
    from freetoken.kernel.triton.dense_gemv import gemv_bf16, gemv_config

    N, K = shape
    gen = torch.Generator(device="cuda").manual_seed(N + K)
    w = (torch.randn(N, K, device="cuda", generator=gen) * 0.02).to(torch.bfloat16)
    x = (torch.randn(1, K, device="cuda", generator=gen) * 0.2).to(torch.bfloat16)
    cfg = gemv_config(w)
    assert cfg is not None, shape
    out = gemv_bf16(x, w, cfg, out_dtype=torch.float32)
    ref = F.linear(x.float(), w.float())
    assert out.dtype is torch.float32 and out.shape == ref.shape
    rel = (out - ref).abs().max().item() / (ref.abs().max().item() + 1e-8)
    assert rel < 5e-6, (shape, rel)


@pytest.mark.parametrize("rows", [2, 3, 4, 8])
def test_rows_match_one_at_a_time(rows):
    from freetoken.kernel.triton.dense_gemv import gemv_bf16

    gen = torch.Generator(device="cuda").manual_seed(rows)
    w = (torch.randn(512, 2560, device="cuda", generator=gen) * 0.02).bfloat16()
    x = torch.randn(rows, 2560, device="cuda", generator=gen).bfloat16()
    for cfg in [(4, 512, 4, 4), (2, 1024, 2, 4), (8, 256, 8, 8)]:
        together = gemv_bf16(x, w, cfg)
        alone = torch.cat([gemv_bf16(x[r : r + 1], w, cfg) for r in range(rows)])
        assert torch.equal(together, alone)
