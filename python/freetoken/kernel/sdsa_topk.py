"""Top-2048 keys of a prompt chunk's rows for Mistral 5 Nano's sparse attention (csrc/jit/sdsa_topk.cuh)."""
from __future__ import annotations

from functools import lru_cache

import torch

from .utils import load_jit

SCRATCH_WIDTH = 16384  # int32 words a row


@lru_cache(maxsize=None)
def _module():
    return load_jit("sdsa_topk", "v1", cuda_files=["sdsa_topk.cuh"], cuda_wrappers=[("run", "&SdsaTopk::run")])


def sdsa_topk(logits: torch.Tensor, visible: torch.Tensor, out: torch.Tensor, scratch: torch.Tensor, *, per: int = 8) -> None:
    """``out`` [T, 2048] int32: the columns of each row's 2,048 largest ``logits`` [T, S] fp32 below ``visible`` [T], in
    ascending order, -1 padded; the lower column wins a tie. ``qsa_block_topk``'s answer, bit for bit."""
    _module().run(logits, visible, out, scratch, per)
