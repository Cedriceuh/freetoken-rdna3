"""FREETOKEN_GDN_STEP: a decode step of a GatedDeltaNet layer in one launch on gfx11 (csrc/jit/gdn_step.cuh), the recurrent
state brought up to date every few rows instead of copied after each.

A verify step runs m rows a request and keeps the first n. The layer kernels used to write the state after every row (a
copy of 64 KB a head and row) so that the step could go back to row n. Here each row leaves its rank-1 term beside the
state; :meth:`StepTerms.commit` counts those that are kept, and they are folded into the state once their places are
full. Whoever else reads or writes a slot of the pool (a prefill, a snapshot, a restore) goes through
:meth:`StepTerms.settle` or :meth:`StepTerms.forget` first; LinearStatePool calls them."""
from __future__ import annotations

import os
from functools import lru_cache

import torch

from freetoken.utils.arch import get_rocm_gfx_arch

from .utils import load_jit

# FREETOKEN_GDN_STEP=1 (default 0): the decode rows of Qwen4-35B's GDN layers (hidden 2048, int8 projections), whole on
# one card (16 key heads) or shared by two (9 and 7)
ENABLED = os.environ.get("FREETOKEN_GDN_STEP", "0") == "1"
# rows whose terms a slot keeps before they are folded: at least the most rows of a step
TERMS = int(os.environ.get("FREETOKEN_GDN_STEP_TERMS", "12"))
CAP, ROWS, RING, REQUESTS = 12, 6, 16, 8  # kGsCap, kGsRows, kGsRing; the most requests a step
HEADS, PROGRAMS = (16, 9, 7), 80  # key heads of a rank; the most head pairs x requests a step (run()'s check)


@lru_cache(maxsize=None)
def available() -> bool:
    return ENABLED and (get_rocm_gfx_arch() or "").startswith("gfx11")


@lru_cache(maxsize=None)
def _module():
    return load_jit("gdn_step", "v2", cuda_files=["int8_gemm_wmma.cuh", "int8_gemv_exact.cuh", "code_warm.cuh", "gdn_step.cuh"],
                    cuda_wrappers=[("run", "&GdnStep::run"), ("commit", "&GdnStep::commit"), ("flush", "&GdnStep::flush")])


class StepTerms:
    """The kept terms of a LinearStatePool's slots, every layer, and which slots have some (known to the host)."""

    def __init__(self, state: torch.Tensor, conv: torch.Tensor, cap: int = TERMS) -> None:
        L, S, HV, K, V = state.shape
        dev = state.device
        assert (K, V) == (128, 128) and state.dtype is torch.float32 and conv.shape[2:] == (4 * (HV // 2) * 128, 3)
        assert ROWS <= cap <= CAP
        self.state, self.conv, self.cap = state, conv, cap
        self.pk = torch.zeros((L, S, HV // 2, 128, CAP), dtype=torch.float32, device=dev)
        self.pv = torch.zeros((L, S, HV, 128, CAP), dtype=torch.float32, device=dev)
        self.pg = torch.zeros((L, S, HV, CAP), dtype=torch.float32, device=dev)
        self.ring = torch.zeros((L, S, conv.shape[2], RING), dtype=torch.bfloat16, device=dev)
        self.ctl = torch.zeros((S, 4), dtype=torch.int32, device=dev)
        self.sync = torch.zeros(2 * HV + 2, dtype=torch.int32, device=dev)
        self.one = torch.ones(32, dtype=torch.int64, device=dev)
        self.live: set[int] = set()   # slots whose terms belong to their state
        self.stale: set[int] = set()  # slots whose terms are a former owner's: cleared before the next step on them

    def layer(self, li: int) -> tuple[torch.Tensor, ...]:
        return self.state[li], self.conv[li], self.pk[li], self.pv[li], self.pg[li], self.ring[li]

    def commit(self, slots: torch.Tensor, n: torch.Tensor | None, pad: int, m: int) -> None:
        """A step of m rows a request ran on ``slots`` (int32) and request b keeps its first n[b] (int64; None: 1).
        ``pad``: the slot padded rows share, whose count stays 0."""
        n = self.one[: slots.numel()] if n is None else n.view(-1).to(torch.int64)
        _module().commit(self.ctl, slots.to(torch.int32), n, m, self.cap, pad)

    def before_step(self, slots: list[int]) -> None:
        self._clear(self.stale.intersection(slots))
        self.live.update(slots)

    def clear_stale(self, slots) -> None:
        self._clear(self.stale.intersection(slots))

    def settle(self, slots) -> None:
        """``slots`` as every other reader of the pool expects them: state and convolution inputs up to date."""
        todo = sorted(self.live.intersection(slots))
        for at in range(0, len(todo), 8):
            part = todo[at: at + 8]
            packed = 0
            for i, s in enumerate(part):
                packed |= s << (8 * i)
            # as a signed 64-bit integer
            _module().flush(self.state, self.conv, self.pk, self.pv, self.pg, self.ring, self.ctl,
                            packed - (1 << 64) if packed >> 63 else packed, len(part))
        self._clear(todo)

    def forget(self, slots) -> None:
        """What ``slots`` hold is about to be overwritten, or nobody's any more."""
        gone = self.live.intersection(slots)
        self.live -= gone
        self.stale |= gone

    def _clear(self, slots) -> None:
        for s in slots:
            self.ctl[s].zero_()
        self.live.difference_update(slots)
        self.stale.difference_update(slots)


def run(terms: StepTerms, li: int, x: torch.Tensor, slots: torch.Tensor, m: int, in_proj: tuple[torch.Tensor, torch.Tensor],
        out_proj: tuple[torch.Tensor, torch.Tensor], taps: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor,
        norm: torch.Tensor, *, silu_gate: bool, eps: float) -> torch.Tensor:
    """x [B * m, 2048] bf16, m rows of each request in ``slots`` -> this rank's part of the layer's output, x's shape.
    ``in_proj`` (q | k | v | z | b | a columns) and ``out_proj``: int8 weight and scale."""
    M, dev = x.shape[0], x.device
    proj = torch.empty((M, (in_proj[0].shape[0] + 15) // 16 * 16), dtype=torch.bfloat16, device=dev)
    act = torch.empty((M, out_proj[0].shape[1]), dtype=torch.bfloat16, device=dev)
    y = torch.empty((M, 2048), dtype=torch.bfloat16, device=dev)
    _module().run(x, *in_proj, *out_proj, taps, a_log, dt_bias, norm, *terms.layer(li), terms.ctl, slots, proj, act, y,
                  terms.sync, m, terms.cap, silu_gate, 128 ** -0.5, eps)
    return y


__all__ = ["REQUESTS", "ROWS", "StepTerms", "available", "run"]
