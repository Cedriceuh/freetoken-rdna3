"""A decode step's routed MXFP4 experts of Mistral 5 Nano in one launch (csrc/jit/mistral5_expert_step.cuh)."""
from __future__ import annotations

from functools import lru_cache

import torch

from .utils import load_jit

ROWS_MAX = 16
ROUTES = 10
LATENT = 768


@lru_cache(maxsize=None)
def _module(l1: int, l2: int):
    return load_jit("mistral5_expert_step", "v1", str(l1), str(l2), cuda_files=["mistral5_expert_step.cuh"],
                    cuda_wrappers=[("run", "&ExpertStep::run")], extra_cuda_cflags=[f"-DSTEP_L1={l1}", f"-DSTEP_L2={l2}"])


class StepState:
    """The counters the programs of a launch wait on, zero between launches, and the count of rows arrived."""

    def __init__(self, device) -> None:
        self.ready = torch.zeros(ROWS_MAX * (ROUTES + 2), dtype=torch.int32, device=device)
        self.arrived = torch.zeros(1, dtype=torch.int64, device=device)


def expert_step(x: torch.Tensor, banks, slots: torch.Tensor, weights: torch.Tensor, state: StepState, *, mail: int,
                counter: torch.Tensor, filled: torch.Tensor, num: torch.Tensor, clamp: float = 16.0,
                lines: tuple[int, int] | None = None) -> torch.Tensor:
    """``x`` [rows, 768] fp32 or bf16 through the experts in ``slots`` [rows, 10], weighted by ``weights``: [rows, 768] bf16.
    ``banks``: the slot pool's w1, w1 scale, w2, w2 scale. The last four: an ExpertDma's mailbox and counter, the slots the
    step fills and their count."""
    w1, s1, w2, s2 = banks
    rows, inner, latent = x.shape[0], w1.shape[1], w2.shape[1]
    new = lambda n, k, dtype: torch.empty((n, k), dtype=dtype, device=x.device)  # noqa: E731
    out = new(rows, latent, torch.bfloat16)
    # the times 32 inputs a thread reads at once in each projection, measured on both cards
    lines = lines or ((4, 8) if rows <= 2 else (24, 8))
    _module(*lines).run(
        x, w1, s1, w2, s2, slots, weights, new(rows, latent, torch.float16), new(rows * ROUTES, inner, torch.float16),
        new(rows * ROUTES, latent, torch.bfloat16), out, state.ready, state.arrived, mail, counter, filled, num, float(clamp))
    return out
