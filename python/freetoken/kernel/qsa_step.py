"""FREETOKEN_QSA_NATIVE=3: a decode step's attention over the QSA selection in one native launch on gfx11
(csrc/jit/qsa_step.cuh), its K/V in VRAM or in host RAM behind the decode cache (kernel/triton/qsa/attend.py DecodeCache):
the cache's fill, the attention, the merge of its splits and the output gate, without scratch memory. For the shapes of
kernel/qsa_prefill.py, whose ``supports`` it shares."""
from __future__ import annotations

from functools import lru_cache

import torch

from . import qsa_prefill
from .utils import load_jit

TOKENS = 64  # selected tokens a workgroup (kQsTokens)
MAX_SPLITS = 64  # kQsMaxSplits
MAX_PROGRAMS = 1024  # (rows x K/V heads) of a call
# slots kept empty ahead of the cache's hand: as many rows as a call can bring in, the others stay in host RAM
WINDOW = 4096


@lru_cache(maxsize=None)
def _module():
    return load_jit("qsa_step", "v1", cuda_files=["qsa_ops.cuh", "code_warm.cuh", "qsa_step.cuh"],
                    cuda_wrappers=[("run", "&QsaStep::run"), ("run_cached", "&QsaStep::run_cached")])


@lru_cache(maxsize=None)
def _done(device: torch.device) -> torch.Tensor:
    """The programs' counters, zero between two launches (one stream runs them all)."""
    return torch.zeros(MAX_PROGRAMS, dtype=torch.int32, device=device)


def supports(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor) -> bool:
    return (qsa_prefill.LEVEL >= 3 and indices.shape[1] <= TOKENS * MAX_SPLITS
            and q.shape[0] * k.shape[2] <= MAX_PROGRAMS and qsa_prefill.supports(q, k, v))


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor, table: torch.Tensor,
           token_to_req: torch.Tensor, gate: torch.Tensor | None = None, cache=None, margin: int = 0) -> torch.Tensor:
    """[rows, query heads, 256]: each row's softmax-weighted V over its selected tokens (-1: none), times sigmoid(gate)
    when there is one. ``cache``: a token more than ``margin`` before its request's end is read there, or put there."""
    rows, heads, dim = q.shape
    out = torch.empty((rows, heads, dim), dtype=q.dtype, device=q.device)
    part = torch.empty((rows * k.shape[2], -(-indices.shape[1] // TOKENS), 8, 258), dtype=torch.float32, device=q.device)
    g = (0, 0, 0) if gate is None else (gate.data_ptr(), gate.stride(0), gate.stride(1))
    args = (q, k, v, indices, table, token_to_req, out, part, _done(q.device), *g)
    if cache is None:
        _module().run(*args)
    else:
        c = cache
        _module().run_cached(*args, c.k, c.v, c.tag, c.stamp, c.slot, c.hand, c.cnt, c.ctl, c.seq_lens, c.ring, margin,
                             min(WINDOW, c.k.shape[0] // 4))
    return out
