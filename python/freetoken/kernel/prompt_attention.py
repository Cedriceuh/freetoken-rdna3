"""FREETOKEN_PROMPT_ATTN_WMMA: a gated attention layer over whole prompts on gfx11's matrix cores (csrc/jit/prompt_attention.cuh),
from the projection's rows to the output projection's, instead of norm, rope, paged attention and gate one by one."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import torch

from freetoken.utils.arch import get_rocm_gfx_arch

from .utils import load_jit

ENABLED = os.environ.get("FREETOKEN_PROMPT_ATTN_WMMA", "0") == "1"


@lru_cache(maxsize=None)
def _module():
    return load_jit("prompt_attention", "v7", cuda_files=["prompt_attention.cuh"], cuda_wrappers=[("run", "&PromptAttention::run")])


def takes(dtype: torch.dtype, head_dim: int, heads: int, kv_heads: int, turned: int) -> bool:
    """heads of 256 dimensions, four to a key head, the first 64 dimensions under the rope, on gfx11"""
    return (dtype is torch.bfloat16 and head_dim == 256 and heads == 4 * kv_heads and turned == 64
            and (get_rocm_gfx_arch() or "").startswith("gfx11"))


@dataclass
class PickedRows:
    """Some rows of a batch of prompts, as the kernel takes them: groups of 16 of one prompt."""

    rows: torch.Tensor  # [16 * groups] int32: rows of the batch, a group's last one repeated to fill it
    blocks: torch.Tensor  # [groups] int32: a block of 16 rows of the group's prompt, blocks counted over the batch
    where: torch.Tensor  # [wanted] int64: each wanted row's place in ``rows``


def pick_rows(wanted: list[int], lengths: list[int], device: torch.device) -> PickedRows:
    """``wanted``: rows of the batch, in any order, repeated or not; ``lengths``: the prompts' rows."""
    rows: list[int] = []
    blocks: list[int] = []
    place: dict[int, int] = {}
    todo = sorted(set(wanted))
    start = first = i = 0
    for n in lengths:
        mine = []
        while i < len(todo) and todo[i] < start + n:
            mine.append(todo[i])
            i += 1
        for lo in range(0, len(mine), 16):
            group = mine[lo : lo + 16]
            place.update({row: len(rows) + j for j, row in enumerate(group)})
            rows += group + group[-1:] * (16 - len(group))
            blocks.append(first)
        start, first = start + n, first - (-n // 16)
    assert i == len(todo), "a wanted row lies past the prompts"
    flat = torch.tensor(rows + blocks, dtype=torch.int32).pin_memory().to(device, non_blocking=True)
    where = torch.tensor([place[row] for row in wanted]).pin_memory().to(device, non_blocking=True)
    return PickedRows(flat[: len(rows)], flat[len(rows) :], where)


def prompt_attention(y: torch.Tensor, k: torch.Tensor, v: torch.Tensor, q_scale: torch.Tensor, k_scale: torch.Tensor, eps: float,
                     rope: torch.Tensor, starts: torch.Tensor, lengths: list[int],
                     picked: PickedRows | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """A gated attention layer between its projections, over prompts one after the other: ``lengths`` rows each from ``starts``
    [prompts + 1] int32 on, every row attends to its prompt's rows up to itself.

    ``y`` [rows, heads, 512] bf16: each head's query then its output gate, or the ``picked`` rows' only; ``k``, ``v`` [rows, key
    heads, 256] bf16, rows strided as the projection left them. ``q_scale``, ``k_scale`` [256] fp32: the RMS norms' scales;
    ``rope`` [rows, 64] fp32: cosines, then sines of the pairs (d, d + 32). Returns the gated output [y's rows, heads * 256]
    and the keys normed and turned [rows, key heads * 256]."""
    rows, heads, kheads = y.shape[0], y.shape[1], k.shape[1]
    blocks = sum(-(-n // 16) for n in lengths)
    new = lambda *shape: torch.empty(shape, dtype=y.dtype, device=y.device)
    q_out, k_out, out, none = new(rows, heads, 256), new(k.shape[0], kheads, 256), new(rows, heads, 256), starts[:0]
    _module().run(y, k, v, q_scale, k_scale, rope if picked is None else rope[picked.rows], rope, q_out, k_out,
                  new(blocks * kheads * 256 * 16), out, starts, picked.rows if picked else none, picked.blocks if picked else none,
                  blocks, eps)
    return out.view(rows, -1), k_out.view(k.shape[0], -1)
