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
    return load_jit("gdn_delta", "v24", cuda_files=["gdn_delta.cuh"], cuda_wrappers=[("run", "&GdnDelta::run")])


def takes(q: torch.Tensor, v: torch.Tensor, state: torch.Tensor) -> bool:
    return (q.is_cuda and q.dtype is v.dtype is torch.bfloat16 and q.shape[-1] == v.shape[-1] == 128
            and v.shape[-2] % q.shape[-2] == 0 and state.dtype is torch.float32 and state.is_contiguous()
            and (get_rocm_gfx_arch() or "").startswith("gfx11"))


def delta_rule(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor, state: torch.Tensor,
               slots: torch.Tensor, starts: torch.Tensor, scale: float, legs: list | None = None) -> tuple[torch.Tensor, list]:
    """q, k [tokens, key heads, 128] l2-normalized, v [tokens, value heads, 128], all bf16; g [tokens, value heads] the log
    decay summed over each request's chunks of 64 and beta, fp32; ``state`` [slots, value heads, 128 (value), 128 (key)] fp32,
    request i's at ``slots[i]``, read and left at its last token; ``starts`` [requests + 1] int64. Returns o like v, and for
    ``legs`` (see ``legs`` below: the way to each state asked for is a launch of its own) [(entry, its state)]."""
    out, kept, run = torch.empty_like(v), [], _module().run
    if legs is None:
        run(q, k, v, g, beta, state, out, starts[:-1], starts[1:], slots, scale, True)
        return out, kept
    for a, b, tail, saves in legs:
        run(q, k, v, g, beta, state, out, a, b, slots, scale, tail)
        kept += [(entry, state.index_select(0, slots[i:i + 1])[0]) for entry, i in saves]
    return out, kept


def legs(spans: list, cuts: dict, device: torch.device) -> list | None:
    """The launches of ``delta_rule`` that stop where a state is asked for: ``spans`` [(first token, end)] a request, ``cuts``
    {request: [(chunk of 64, entry)]}, the state before that chunk. [(starts, ends, tokens past whole chunks, [(entry,
    request)])], one pinned copy for all; None without cuts."""
    if not cuts:
        return None
    stops = {i: sorted(c) for i, c in cuts.items()}
    at, out = [a for a, _ in spans], []
    for r in range(max(map(len, stops.values())) + 1):
        to = [spans[i][0] + 64 * stops[i][r][0] if r < len(stops.get(i, ())) else b for i, (_, b) in enumerate(spans)]
        out.append((at, to, any((y - x) % 64 for x, y in zip(at, to)), [(stops[i][r][1], i) for i in stops if r < len(stops[i])]))
        at = to
    table = torch.tensor([x for a, b, _, _ in out for x in (a, b)], dtype=torch.int64, pin_memory=device.type == "cuda").to(device, non_blocking=True)
    return [(table[2 * r], table[2 * r + 1], tail, saves) for r, (_, _, tail, saves) in enumerate(out)]
