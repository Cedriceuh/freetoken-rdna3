"""FREETOKEN_FIRST_USE (default 1): PyTorch's own GPU code loaded while the engine waits for its experts.

HIP loads an operation's code the first time it runs, rocBLAS its kernels at the first product: 10 to 350 ms each, and
the first prompt after a start paid for about fifteen of them. A thread runs each once on a few values, when the engine
has nothing left to do but wait (moe/early_load.py). What they return is dropped and none draws a random number."""
from __future__ import annotations

import os
import threading
import time

import torch
import torch.nn.functional as F

from freetoken.moe import early_load
from freetoken.utils import init_logger

logger = init_logger(__name__)


def enabled() -> bool:
    return os.environ.get("FREETOKEN_FIRST_USE", "1") != "0"


def touch(device: torch.device | int) -> None:
    """Every operation the prompts and the first decode steps of the served models were seen to load."""
    x = torch.ones(64, 64, device=device)
    half = torch.ones(300, 512, dtype=torch.bfloat16, device=device)
    ids = torch.arange(64, device=device)
    some = ids > 3
    torch.topk(ids, 8, largest=False, sorted=True)
    F.linear(half, half[:256])
    torch.maximum(x, x)
    (ids[:4].view(2, 2) == 1).to(torch.int64).cumprod(dim=1).sum(dim=1)
    ids[some]
    x[ids]
    bool((~some).all())
    for op in (torch.exp, torch.sigmoid, torch.sign, torch.neg):
        op(x)
    x.mean(-1)
    x.argmax(-1)
    ids.to(torch.int32)


class FirstUse:
    def __init__(self) -> None:
        self._device = torch.cuda.current_device()  # a fresh thread sits on device 0
        self._thread = threading.Thread(target=self._run, name="first-use", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        early_load.idle.wait()
        began = time.monotonic()
        try:
            torch.cuda.set_device(self._device)
            with torch.inference_mode():
                touch(self._device)
        except Exception as exc:  # the first prompt then loads them, as without this
            logger.warning(f"first use of PyTorch's operations: {exc!r}")
            return
        logger.debug(f"PyTorch's operations loaded in {time.monotonic() - began:.2f} s")

    def join(self) -> None:
        self._thread.join()


def start() -> FirstUse | None:
    return FirstUse() if enabled() and torch.cuda.is_available() else None


__all__ = ["FirstUse", "enabled", "start", "touch"]
