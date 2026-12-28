"""FREETOKEN_MOE_FRONT: all that a decode MoE layer computes beside its routed experts (the router's logits and top-k,
the shared expert and its gate) in one launch on gfx11 (csrc/jit/moe_front.cuh)."""
from __future__ import annotations

import os
from functools import lru_cache

import torch

from freetoken.utils.arch import get_rocm_gfx_arch

from .utils import load_jit

# FREETOKEN_MOE_FRONT=1 (default 0): decode steps of up to MAX_ROWS rows of Qwen4-35B's shapes (hidden 2048, 256 experts,
# top 8, a shared expert of 288 or 224 columns a rank)
ENABLED = os.environ.get("FREETOKEN_MOE_FRONT", "0") == "1"
MAX_ROWS = 32
_SYNC: dict[int, torch.Tensor] = {}


@lru_cache(maxsize=None)
def available() -> bool:
    return ENABLED and (get_rocm_gfx_arch() or "").startswith("gfx11")


@lru_cache(maxsize=None)
def _module():
    return load_jit("moe_front", "v4", cuda_files=["int8_gemm_wmma.cuh", "int8_gemv_exact.cuh", "code_warm.cuh", "moe_front.cuh"],
                    cuda_wrappers=[("run", "&MoeFront::run")])


def _sync(device: torch.device) -> torch.Tensor | None:
    """The launch's counts (zero, and left zero), allocated outside a graph capture (the engine runs each shape eagerly
    first): None while capturing before any."""
    if device.index not in _SYNC:
        if torch.cuda.is_current_stream_capturing():
            return None
        _SYNC[device.index] = torch.zeros(3, dtype=torch.int32, device=device)
    return _SYNC[device.index]


def takes(x: torch.Tensor, router: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor, topk: int) -> bool:
    """Whether the kernel serves these operands (the row count aside, a layer's answer never changes)."""
    return (x.dim() == 2 and x.is_cuda and x.shape[0] <= MAX_ROWS and x.dtype is torch.bfloat16
            and router.dtype is torch.bfloat16 and topk == 8 and tuple(router.shape) == (256, 2048)
            and down.shape[0] == 2048 and down.shape[1] in (288, 224) and tuple(gate_up.shape) == (2 * down.shape[1], 2048)
            and all(t.stride(1) == 1 and t.data_ptr() % 16 == 0 and t.stride(0) * t.element_size() % 16 == 0
                    for t in (x, router, gate_up, down))
            and _sync(x.device) is not None)


def run(x: torch.Tensor, router: torch.Tensor, gate_up: tuple[torch.Tensor, torch.Tensor],
        down: tuple[torch.Tensor, torch.Tensor], shared_gate: torch.Tensor, renormalize: bool):
    """x [M, 2048] -> (the shared expert's output [M, 2048], its gate [M] fp32, the routed weights [M, 8] fp32, the
    expert ids [M, 8] int32); ``gate_up`` and ``down``: int8 weight and scale."""
    M, dev = x.shape[0], x.device
    shared = torch.empty((M, 2048), dtype=torch.bfloat16, device=dev)
    gate = torch.empty(M, dtype=torch.float32, device=dev)
    weights = torch.empty((M, 8), dtype=torch.float32, device=dev)
    ids = torch.empty((M, 8), dtype=torch.int32, device=dev)
    logits = torch.empty((M, 256), dtype=torch.bfloat16, device=dev)
    act = torch.empty((M, down[0].shape[1]), dtype=torch.bfloat16, device=dev)
    _module().run(x, router, *gate_up, *down, shared_gate, logits, act, shared, gate, weights, ids, _sync(dev), renormalize)
    return shared, gate, weights, ids


__all__ = ["available", "run", "takes"]
