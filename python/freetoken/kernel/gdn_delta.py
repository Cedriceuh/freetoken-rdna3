"""FREETOKEN_GDN_WMMA: a prompt's gated delta rule on gfx11's matrix cores, one launch for every request and head
(csrc/jit/gdn_delta.cuh), instead of the five of kernel/fla/chunk.py."""
from __future__ import annotations

import os
from functools import lru_cache

import torch

from freetoken.utils.arch import get_rocm_gfx_arch

from .utils import load_jit

ENABLED = os.environ.get("FREETOKEN_GDN_WMMA", "0") == "1"


@lru_cache(maxsize=None)
def _module():
    return load_jit("gdn_delta", "v23", cuda_files=["gdn_delta.cuh"], cuda_wrappers=[("run", "&GdnDelta::run")])


def takes(q: torch.Tensor, v: torch.Tensor, state: torch.Tensor) -> bool:
    return (q.is_cuda and q.dtype is v.dtype is torch.bfloat16 and q.shape[-1] == v.shape[-1] == 128
            and v.shape[-2] % q.shape[-2] == 0 and state.dtype is torch.float32 and state.is_contiguous()
            and (get_rocm_gfx_arch() or "").startswith("gfx11"))


def delta_rule(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor, state: torch.Tensor,
               slots: torch.Tensor, starts: torch.Tensor, scale: float) -> torch.Tensor:
    """q, k [tokens, key heads, 128] l2-normalized, v [tokens, value heads, 128], all bf16; g [tokens, value heads] the log
    decay summed over each request's chunks of 64 and beta, fp32; ``state`` [slots, value heads, 128 (value), 128 (key)] fp32,
    request i's at ``slots[i]``, read and left at its last token; ``starts`` [requests + 1] int64. Returns o like v."""
    out = torch.empty_like(v)
    _module().run(q, k, v, g, beta, state, out, starts, slots, scale)
    return out
