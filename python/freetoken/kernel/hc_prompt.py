"""FREETOKEN_HC_PROMPT: the second half of a hyper-connection's mix over a prompt's rows on gfx11's matrix cores
(csrc/jit/hc_prompt.cuh). The up projection's gates are used where they are made: a library product writes 8,192 of them a
row, and the mix reads them all back.

Silu, up projection and mix of 4 streams of 2,048, ms before -> now on a 7900 XTX / XT: 517 rows 0.119 -> 0.040 / 0.120 -> 0.042,
1,024 rows 0.124 -> 0.058 / 0.121 -> 0.065, 2,048 rows 0.182 -> 0.113 / 0.208 -> 0.126, 4,096 rows 0.415 -> 0.206 / 0.512 -> 0.232."""
from __future__ import annotations

import os
from functools import lru_cache

import torch

from freetoken.utils.arch import get_rocm_gfx_arch

from .packed_gemm import pack, tiled
from .utils import load_jit

ENABLED = os.environ.get("FREETOKEN_HC_PROMPT", "0") == "1"
STREAMS = 4


@lru_cache(maxsize=None)
def available() -> bool:
    return torch.cuda.is_available() and (get_rocm_gfx_arch() or "").startswith("gfx11")


@lru_cache(maxsize=None)
def _module():
    return load_jit("hc_prompt", "v1", cuda_files=["hc_prompt.cuh"],
                    cuda_wrappers=[("weight", "&HcPrompt::weight"), ("mix", "&HcPrompt::mix")])


def weight(op) -> torch.Tensor | None:
    """The up projection ``op``'s weight as ``mix`` reads it, for one prompt read; None where this kernel does not apply."""
    from freetoken.layers.quantization.int8_weight_only import Int8WeightOnlyLinearMethod, dense_weight

    w = op.weight
    if not ENABLED or op.bias is not None or not w.is_cuda or w.dim() != 2 or not available():
        return None
    n, k = w.shape
    if n % (32 * STREAMS) or k % 16 or w.stride(1) != 1:
        return None
    if isinstance(op.quant_method, Int8WeightOnlyLinearMethod):
        if w.stride(0) % 16 or w.data_ptr() % 16:
            return None
        out = torch.empty((n, k), dtype=torch.bfloat16, device=w.device)
        _module().weight(w, op.weight_scale, out)
        return out
    dense = dense_weight(op)
    return None if dense is None else pack(dense)


def takes(x: torch.Tensor, rn: torch.Tensor, streams: int) -> bool:
    return (streams == STREAMS and x.dtype is rn.dtype is torch.bfloat16 and x.stride(1) == rn.stride(1) == 1 and x.stride(0) % 8 == 0
            and rn.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0 and rn.data_ptr() % 16 == 0)


def mix(x: torch.Tensor, up: torch.Tensor, rn: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """``hc_gate_mix(rn, hc_silu(x) @ up^T)``: x [M, K] the down projection's columns, ``up`` from ``weight``, rn [M, 4 H]."""
    rows, k = x.shape
    if out is None:
        out = torch.empty((rows, rn.shape[1] // STREAMS), dtype=rn.dtype, device=rn.device)
    _module().mix(x, up, rn, torch.empty((tiled(rows), k), dtype=x.dtype, device=x.device), out)
    return out
