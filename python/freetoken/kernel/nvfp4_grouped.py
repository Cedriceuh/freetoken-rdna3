"""FREETOKEN_NVFP4_GROUPED: the routed NVFP4 experts of a decode step on gfx11 (csrc/jit/nvfp4_grouped.cuh), an expert
read and decoded once for the rows of the step that route to it, instead of once a route.

The products are exact (4-bit codes in bf16), 16 columns add up in fp32 before their scale: a row's result depends
neither on the other rows of the step nor on how many there are. With ``slot_map`` the kernels read the experts' slots
themselves: a cache that holds every expert needs no admission launch. With ``misses`` (OffloadMoeCache.miss_reads: a
cache of part of them) the experts whose slots the step fills are read in host memory, and stored in their slots."""
from __future__ import annotations

import os
from functools import lru_cache

import torch

from freetoken.utils.arch import get_rocm_gfx_arch

from .utils import load_jit

# FREETOKEN_NVFP4_GROUPED=1 (default 0): the decode steps of a slot cache.
# us a layer in a graph, gate | up with its activation + down, Qwen4-35B's shapes, the experts the rows share as random
# routing gives them (109 distinct of 192 routes, 69 of 96, 28 of 32): 7900 XTX (I 288) at 24 rows 214 -> 154, 12 rows
# 121 -> 98, 4 rows 57 -> 49; 7900 XT (I 224) 175 -> 144, 101 -> 92, 52 -> 45
# Both projections in one launch where a step has the epilogue (``experts``), the second taking its weights in while the
# first ends: at 4 / 12 / 24 rows 60 / 110 / 165 -> 45 / 90 / 144 us a layer on the 7900 XTX, 57 / 100 / 155 -> 43 / 85 /
# 140 on the 7900 XT
ENABLED = os.environ.get("FREETOKEN_NVFP4_GROUPED", "0") == "1"
MAX_ROUTES = 256
_DOWN_BYTES = (80, 96, 112, 128, 144, 160, 176)  # a down row's codes read at once: whole rows, or halves


@lru_cache(maxsize=None)
def available() -> bool:
    return ENABLED and (get_rocm_gfx_arch() or "").startswith("gfx11")


@lru_cache(maxsize=None)
def _module():
    return load_jit("nvfp4_grouped", "v6", cuda_files=["code_warm.cuh", "nvfp4_grouped.cuh"],
                    cuda_wrappers=[("run", "&Nvfp4Grouped::run"), ("run_both", "&Nvfp4Grouped::run_both")])


def _down_chunk(row_bytes: int) -> int | None:
    return next((row_bytes // n for n in (1, 2) if row_bytes % n == 0 and row_bytes // n in _DOWN_BYTES), None)


def takes(routes: int, gate_up: torch.Tensor, down: torch.Tensor) -> bool:
    """Whether the kernels serve this many routes on these packed banks ([S, 2 I, H / 2], [S, H, I / 2])."""
    return (available() and routes <= MAX_ROUTES and gate_up.shape[2] % 64 == 0
            and _down_chunk(down.shape[2]) is not None and _aligned(gate_up) and _aligned(down))


def _aligned(packed: torch.Tensor) -> bool:
    return packed.stride(2) == 1 and packed.stride(1) % 16 == 0 and packed.data_ptr() % 16 == 0


_DONE: dict[int, torch.Tensor] = {}


def _done(device: torch.device) -> torch.Tensor | None:
    """The epilogue's counters (a token and 32 output rows each, zero, and left zero), then a route each for ``experts``,
    allocated outside a graph capture (the engine runs each shape eagerly first): None while capturing before any."""
    if device.index not in _DONE:
        if torch.cuda.is_current_stream_capturing():
            return None
        _DONE[device.index] = torch.zeros(MAX_ROUTES * 129, dtype=torch.int32, device=device)
    return _DONE[device.index]


def _misses(misses: tuple | None, prefix: str, ids: torch.Tensor) -> tuple:
    """The copy plan and the ``prefix`` banks' indices in its host addresses, as the kernels take them."""
    if misses is None:
        return ids, ids, ids, ids, -1, -1, -1
    (slots, rows, num, host), bank = misses
    assert slots.dtype is rows.dtype is torch.int32 and num.dtype is host.dtype is torch.int64
    return slots, rows, num, host, *(bank[prefix + s][0] if prefix + s in bank else -1 for s in ("", "_scale", "_global"))


def _args(a, packed, scale, glob, tw, ids, slot_map, out, row_div: int, N: int, epilogue: tuple | None = None,
          misses: tuple | None = None) -> tuple:
    assert a.dtype is torch.bfloat16 and a.stride(1) == 1 and a.stride(0) % 2 == 0 and a.data_ptr() % 4 == 0
    assert scale.stride(2) == 1 and scale.stride(1) % 2 == 0 and scale.data_ptr() % 2 == 0
    assert ids.is_contiguous() and ids.dtype is torch.int32 and out.stride(-1) == 1
    assert tw is None or (tw.is_contiguous() and tw.dtype is torch.float32)
    assert slot_map is None or (slot_map.is_contiguous() and slot_map.dtype is torch.int32)
    scale = scale.view(torch.uint8)
    return (a, packed, scale, glob, glob if tw is None else tw, tw is not None, ids,
            ids if slot_map is None else slot_map, slot_map is not None, out, *(epilogue or (out, glob, out, ids, 0)),
            ids.numel(), row_div, N, packed.shape[2] * 2, a.stride(0), packed.stride(0), packed.stride(1), scale.stride(0),
            scale.stride(1), glob.stride(0), out.stride(0), *(misses or _misses(None, "", ids)))


def gate_up_act(x: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, glob: torch.Tensor, ids: torch.Tensor,
                slot_map: torch.Tensor | None = None, misses: tuple | None = None) -> torch.Tensor:
    """silu(gate) * up of every route: x [M, H] bf16, the banks [S, 2 I, ...], ids [M, top_k] int32 (slots, or expert
    ids with ``slot_map``: expert id -> slot) -> [M * top_k, I]."""
    I = packed.shape[1] // 2
    out = torch.empty((ids.numel(), I), dtype=torch.bfloat16, device=x.device)
    _module().run(*_args(x, packed, scale, glob, None, ids, slot_map, out, ids.shape[1], I,
                         misses=_misses(misses, "gate_up", ids)), True, 8, 64)
    return out


def down(h: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, glob: torch.Tensor, ids: torch.Tensor,
         weights: torch.Tensor | None, slot_map: torch.Tensor | None = None,
         epilogue: tuple[torch.Tensor, torch.Tensor] | None = None, misses: tuple | None = None) -> torch.Tensor:
    """The down projection of every route's own row h [M * top_k, I], times its routed weight -> [M, top_k, H].
    ``epilogue`` (the shared expert's output [M, H], its gate [M] fp32): shared_gate_sum_mul_add's result [M, H] instead,
    the same bits, from the last program of each token."""
    N = packed.shape[1]
    out = torch.empty((*ids.shape, N), dtype=torch.bfloat16, device=h.device)
    done = None if epilogue is None or ids.shape[1] > 8 or N > 4096 else _done(h.device)
    if done is not None:
        shared, gate = epilogue
        assert shared.shape == (ids.shape[0], N) and shared.is_contiguous() and gate.dtype is torch.float32
        total = torch.empty_like(shared)
        epilogue = (shared, gate, total, done, ids.shape[1])
    _module().run(*_args(h, packed, scale, glob, weights, ids, slot_map, out.view(-1, N), 1, N,
                         epilogue if done is not None else None, _misses(misses, "down", ids)), False, 1,
                  _down_chunk(packed.shape[2]))
    return out if done is None else total


def experts(x: torch.Tensor, gate_up: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            down: tuple[torch.Tensor, torch.Tensor, torch.Tensor], ids: torch.Tensor, weights: torch.Tensor,
            slot_map: torch.Tensor | None, epilogue: tuple[torch.Tensor, torch.Tensor],
            misses: tuple | None = None) -> torch.Tensor | None:
    """:func:`gate_up_act` then :func:`down` with its epilogue in one launch -> [M, H], the same bits; None where only
    the two launches serve (no counters yet, other row widths)."""
    M, top_k = ids.shape
    I, N = gate_up[0].shape[1] // 2, down[0].shape[1]
    chunk = _down_chunk(down[0].shape[2])
    done = _done(x.device) if chunk in (112, 128, 144) and top_k <= 8 and N <= 4096 and gate_up[0].shape[2] % 128 == 0 else None
    if done is None:
        return None
    shared, gate = epilogue
    assert shared.shape == (M, N) and shared.is_contiguous() and gate.dtype is torch.float32
    act = torch.empty((M * top_k, I), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((M * top_k, N), dtype=torch.bfloat16, device=x.device)
    total = torch.empty_like(shared)
    _module().run_both(*_args(x, *gate_up, None, ids, slot_map, act, top_k, I, misses=_misses(misses, "gate_up", ids)),
                       *_args(act, *down, weights, ids, slot_map, out, 1, N, (shared, gate, total, done, top_k),
                              _misses(misses, "down", ids)),
                       done[MAX_ROUTES * 128:], chunk)
    return total


__all__ = ["available", "down", "experts", "gate_up_act", "takes"]
