"""FREETOKEN_MOE_DMA_MISSES: a decode step's missing expert rows brought into their cache slots by the GPU's copy engine,
driven by a host thread, while the shaders run the block's mixer (csrc/jit/expert_dma.cuh)."""
from __future__ import annotations

from functools import lru_cache

import torch

from .mistral5_expert_step import StepState
from .utils import load_jit

_FUNCS = ("create", "mailbox", "copied", "busy_ns", "ok", "destroy", "publish", "wait")


@lru_cache(maxsize=None)
def _module():
    return load_jit("expert_dma", "v5", cuda_files=["expert_dma.cuh"],
                    cuda_wrappers=[(f, f"&ExpertDma::{f}") for f in _FUNCS])


class ExpertDma:
    """``src`` / ``dst`` / ``row_bytes``: per layer, the four banks' host address, slot pool address and row size."""

    def __init__(self, src: list[list[int]], dst: list[list[int]], row_bytes: list[list[int]], device) -> None:
        self._m = _module()
        table = [torch.tensor(t, dtype=torch.int64).reshape(-1) for t in (src, dst, row_bytes)]
        assert all(t.numel() == 4 * len(src) for t in table)
        self.handle = self._m.create(*table)
        self.mail = self._m.mailbox(self.handle)
        self.counter = torch.zeros(2, dtype=torch.int64, device=device)  # steps rung, rows asked for
        self.step = StepState(device)

    def publish(self, slots, rows, num, layer: int) -> None:
        self._m.publish(self.mail, self.counter, slots, rows, num, layer)

    def wait(self, num) -> None:
        self._m.wait(self.mail, self.counter, num)

    def stats(self) -> tuple[int, float]:
        """(rows copied, host seconds from the ring to done)."""
        return self._m.copied(self.handle), self._m.busy_ns(self.handle) / 1e9

    def close(self) -> None:
        if self.handle:
            self._m.destroy(self.handle)
            self.handle = 0
