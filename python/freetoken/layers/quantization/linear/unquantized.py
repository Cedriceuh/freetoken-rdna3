"""bf16 Linear: the low-M Triton kernel where it beats cuBLAS on this GPU, else torch; no scheme."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F

from ..registry import LayerKind, register_method
from ..scheme import QuantKind
from .base import LinearConfig, LinearKernel, LinearMethod


# rows (concurrent decoding requests) served by the row-looped GEMV; same knob and meaning as the int8 path
_GEMV_ROWS_MAX = max(1, int(os.environ.get("FREETOKEN_INT8_ROWS_MAX", "8")))


class TorchLinearKernel(LinearKernel):
    name = "torch"

    def finalize(self, layer: Any) -> None:
        # arrival counters of the split-K GEMV's in-kernel reduce, allocated here: the first decode call is captured
        w = getattr(layer, "weight", None)
        if w is not None and w.is_cuda and w.dtype is torch.bfloat16 and getattr(layer, "bias", None) is None:
            from freetoken.kernel.triton.dense_gemv import gemv_counters

            cfg = _decode_gemv_config(w)
            layer._gemv_counters = gemv_counters(w, cfg) if cfg is not None else None

    def apply(self, layer: Any, x: torch.Tensor) -> torch.Tensor:
        # an fp32 activation stream (DeepSeek-V4's compressors) upcasts the bf16 weight on the fly, as the reference does
        w, b = layer.weight, layer.bias
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
            b = b.to(x.dtype) if b is not None else None
        # past 8 rows a small weight is read faster by the BLAS GEMM, whose time does not grow with the rows (the
        # 256 x 2048 router: 10.4 us at 2-12 rows, the GEMV 10.3 at 8 and 12.4 at 12)
        rows_max = _GEMV_ROWS_MAX if w.numel() >= 4 << 20 else min(_GEMV_ROWS_MAX, 8)
        if (b is None and x.is_cuda and x.dim() == 2 and 1 <= x.shape[0] <= rows_max
                and x.dtype is torch.bfloat16 and x.is_contiguous()):
            # decode on RDNA3 (one row per request, up to FREETOKEN_INT8_ROWS_MAX): a split-K Triton GEMV for the
            # shapes where it beats the BLAS pick; each row gets the bits it would get alone (batch-invariant)
            cfg = _decode_gemv_config(w)
            if cfg is not None:
                from freetoken.kernel.triton.dense_gemv import gemv_bf16

                return gemv_bf16(x, w, cfg, counters=getattr(layer, "_gemv_counters", None))
        return F.linear(x, w, b)


@lru_cache(maxsize=None)
def _rdna3() -> bool:
    """The GEMV tile table was measured on gfx1100 (RDNA3): other ROCm GPUs (CDNA, RDNA4) keep F.linear."""
    from freetoken.kernel.backend import is_rocm

    if not is_rocm() or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0].startswith("gfx11")


def _decode_gemv_config(w: torch.Tensor):
    if not _rdna3():
        return None
    from freetoken.kernel.triton.dense_gemv import gemv_config

    return gemv_config(w)
class TritonLinearKernel(TorchLinearKernel):
    """``bf16_linear``: per call, the split-K Triton kernel where its architecture's rule says it beats cuBLAS, else torch."""

    name = "triton"

    def worth_it(self, cfg: LinearConfig) -> bool:
        # NOTE: usable everywhere, so `linear=triton` (aimed at the quantized tables) still builds; bf16_linear runs torch where no rule is timed
        from freetoken.kernel.triton.bf16_linear import triton_path_enabled

        return torch.cuda.is_available() and triton_path_enabled(torch.cuda.current_device())

    def apply(self, layer: Any, x: torch.Tensor) -> torch.Tensor:
        from freetoken.kernel.triton.bf16_linear import bf16_linear

        if x.dtype != layer.weight.dtype:
            return super().apply(layer, x)
        return bf16_linear(x, layer.weight, layer.bias)


@register_method(QuantKind.NONE, LayerKind.LINEAR)
class UnquantizedLinearMethod(LinearMethod):
    candidates = (TritonLinearKernel, TorchLinearKernel)
    split_dims = {"weight": (0, 1)}

    def create_weights(self, layer: Any) -> None:
        g = self.cfg
        layer.weight = torch.empty(g.out_features, g.in_features)
