"""A prompt chunk's sparse attention of Mistral 5 Nano over fp8_ds_mla K/V rows (csrc/jit/sdsa_attend.cuh; RDNA3)."""
from __future__ import annotations

from functools import lru_cache

import torch

from .utils import load_jit

MAX_HEADS = 9


@lru_cache(maxsize=None)
def _module(heads: int, page: int):
    flags = [f"-DSDSA_HEADS={heads}", f"-DSDSA_PAGE={page}"]
    return load_jit("sdsa_attend", "v1", *flags, cuda_files=["sdsa_attend.cuh"], cuda_wrappers=[("run", "&SdsaAttend::run")],
                    extra_cuda_cflags=flags)


def sdsa_attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, k_scale: torch.Tensor, v_scale: torch.Tensor,
                indices: torch.Tensor, table: torch.Tensor, requests: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
    """``q`` [T, H, 256] bf16 over the keys ``indices`` [T, 2048] selects (below 0, or at and past the request's
    ``limits``: none) in K/V pages [pages, page, 1, 256] uint8 with scales [pages, page, 1, 2]; bf16 [T, H, 256]."""
    t, heads, dim = q.shape
    if heads > MAX_HEADS:  # one card: 16 heads in two launches of 8
        parts = q.split(-(-heads // -(-heads // MAX_HEADS)), 1)
        return torch.cat([sdsa_attend(x, k, v, k_scale, v_scale, indices, table, requests, limits) for x in parts], 1)
    page = k.shape[1]
    # the codes unpack to the pairs (0, 2), (1, 3) of each word: the queries in that order
    x = q.reshape(t, heads, dim // 4, 2, 2).transpose(-1, -2).to(torch.float16).contiguous().view(t, heads, dim)
    out = torch.empty((t, heads, dim), dtype=torch.bfloat16, device=q.device)
    _module(heads, page).run(x, k.view(-1, dim), v.view(-1, dim), k_scale.view(-1, 2), v_scale.view(-1, 2), indices,
                             table, requests, limits, out)
    return out
