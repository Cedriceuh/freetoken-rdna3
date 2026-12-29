"""FREETOKEN_QSA_NATIVE: a prompt read's attention over the QSA selection in one native launch on gfx11
(csrc/jit/qsa_prefill.cuh), for bf16 K/V, heads of 256 and 8 query heads a K/V head (Qwen4-35B). The same sums as
kernel/triton/qsa/attend.py's in another order, and no scratch memory: the Triton profiles of these shapes spill."""
from __future__ import annotations

import os
from functools import lru_cache

import torch

from freetoken.utils.arch import get_rocm_gfx_arch

from .utils import load_jit

# FREETOKEN_QSA_NATIVE (default 0): 1 for prompt reads, 2 for decode steps too (K/V in VRAM), 3: decode steps through
# kernel/qsa_step.py, wherever the K/V is
LEVEL = int(os.environ.get("FREETOKEN_QSA_NATIVE", "0"))
# waves a (row, K/V head): 8 below this many programs, 4 from it on (1,376 rows after 23k tokens 0.89 against 1.19 ms,
# 4,096 rows 2.80 against 2.92 on a 7900 XT)
WIDE_BELOW = int(os.environ.get("FREETOKEN_QSA_NATIVE_WIDE", "2048"))
# a decode step's: the same whatever its rows, so that a row has the bits it would have alone
DECODE_WAVES = int(os.environ.get("FREETOKEN_QSA_NATIVE_DECODE_WAVES", "16"))


@lru_cache(maxsize=None)
def available() -> bool:
    return (get_rocm_gfx_arch() or "").startswith("gfx11")


@lru_cache(maxsize=None)
def _module():
    return load_jit("qsa_prefill", "v5", cuda_files=["qsa_ops.cuh", "qsa_prefill.cuh"],
                    cuda_wrappers=[("run", "&QsaPrefill::run")])


def supports(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    page = k.shape[1]
    return (available() and q.dtype == k.dtype == v.dtype == torch.bfloat16 and q.shape[2] == 256
            and q.shape[1] == 8 * k.shape[2] and k.is_contiguous() and v.is_contiguous()
            and page & (page - 1) == 0 and k.shape[0] * page < 1 << 31
            and q.stride(0) % 8 == 0 and q.stride(1) % 8 == 0 and q.data_ptr() % 16 == 0)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor, table: torch.Tensor,
           token_to_req: torch.Tensor, out: torch.Tensor, gate: torch.Tensor | None = None, decode: bool = False,
           waves: int | None = None) -> torch.Tensor:
    """``out`` [rows, query heads, 256]: each row's softmax-weighted V over its selected tokens (-1: none), times
    sigmoid(gate) when there is one (kernel/triton/attn_gate.py's bits)."""
    if waves is None:
        waves = DECODE_WAVES if decode else 8 if q.shape[0] * k.shape[2] < WIDE_BELOW else 4
    g = (0, 0, 0) if gate is None else (gate.data_ptr(), gate.stride(0), gate.stride(1))
    _module().run(q, k, v, indices, table, token_to_req, out, waves, *g)
    return out
