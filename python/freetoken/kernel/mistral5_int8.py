"""FREETOKEN_INT8_DENSE: the decode GEMV of Mistral 5 Nano's dense layers over weight-only int8 rows
(csrc/jit/mistral5_int8.cuh)."""
from __future__ import annotations

from functools import lru_cache

import torch

from .utils import load_jit

_KINDS = {"bf16": 0, "relu2": 1, "fp32": 2}


@lru_cache(maxsize=None)
def _module(flags: tuple[str, ...] = ()):
    return load_jit("mistral5_int8", "v4", *flags, cuda_files=["mistral5_int8.cuh"],
                    cuda_wrappers=[("run", "&Mistral5Int8Gemv::run")], extra_cuda_cflags=list(flags))


def gemv_int8(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, *, kind: str = "bf16", clamp: float = 1.0,
              copy=None, out: torch.Tensor | None = None, shape: tuple[int, int] | None = None,
              flags: tuple[str, ...] = ()) -> torch.Tensor:
    """``x`` [1-4, K] bf16 @ (``weight`` [N, K] int8 * ``scale`` [N])^T in fp32 sums, stored as ``kind`` (relu2: the
    dense clamped relu2, bf16). ``copy``: a CopyPlan whose rows this launch brings in, or a DmaPlan it rings for, then (its
    second launch) waits for (kernel/triton/mistral5_fused.py)."""
    n, k = weight.shape
    # (warps, output columns a program): 6 warps read a 3,072-wide row in one pass; measured on the 7900 XTX and XT
    shape = shape or ((6, 4) if k == 3072 else (3, 4))
    if out is None:
        out = torch.empty((x.shape[0], n), dtype=torch.float32 if kind == "fp32" else torch.bfloat16, device=x.device)
    if copy is None or copy.done:
        plan = (0, scale, scale, scale, scale, scale, 0, 0, 0, 0, 0, 0, scale, 0)
    elif copy.dma is not None:
        side = 2 if copy.rung else 1
        copy.done, copy.rung = copy.rung, True
        plan = (1, scale, scale, copy.slots, copy.rows, copy.num, 0, 0, 0, 0, side, copy.dma.mail, copy.dma.counter, copy.layer)
    else:
        c, copy.done = copy.kwargs, True
        plan = (c["NC"], c["dst_ptrs"], c["src_ptrs"], c["slot_ptr"], c["row_ptr"], c["num_ptr"],
                c["B0"], c["B1"], c["B2"], c["B3"], 0, 0, scale, 0)
    _module(flags).run(x, weight, scale, out, *shape, _KINDS[kind], clamp, *plan)
    return out
