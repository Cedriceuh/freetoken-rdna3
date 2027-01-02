"""The experts read and packed while the engine still loads the dense weights (FREETOKEN_EARLY_EXPERTS, default 1).

The dense weights take a start 5 to 15 s in which the drive and most of the host are idle: their conversion, the draft
head, the encoder's placement. The expert banks only need the model's structure, so a thread fills them from then on.

It leaves the GPU alone until the engine asks for the banks: what the VRAM plan is made from is read before that, and
must not depend on how far the thread is (registered memory takes page tables in VRAM, a temporary takes a segment of
the allocator), and the driver refuses a registration while another thread captures a graph. So the banks are locked in
RAM as they fill and registered once ``open`` or ``result`` is called, and a piece made on the GPU (``gpu_turn``) waits for it."""

from __future__ import annotations

import os
import threading
from typing import Any, Callable

import torch

_local = threading.local()
idle = threading.Event()  # set once the engine only waits for the experts, or is done: other host work fits in there


def enabled() -> bool:
    return os.environ.get("FREETOKEN_EARLY_EXPERTS", "1") != "0"


def current_gate() -> threading.Event | None:
    """Set once the calling thread's load may use the GPU; None outside an early load."""
    return getattr(_local, "gate", None)


def gpu_turn() -> None:
    """Called before an expert reader uses the GPU: waits until the engine is done with the dense weights."""
    gate = current_gate()
    if gate is not None:
        gate.wait()


class EarlyLoad:
    """``load()`` in a thread; ``open()`` lets it use the GPU, ``result()`` too, then waits for it and gives what it returned
    or raises what it raised."""

    def __init__(self, load: Callable[[], Any]) -> None:
        self._load, self._gate = load, threading.Event()
        # a fresh thread sits on device 0: the second rank's would open its queues on the first card, and one of them takes
        # the copy engine an all-reduce there counts on (kernel/ordered_copy.py)
        self._device = torch.cuda.current_device() if torch.cuda.is_available() else None
        self._banks: Any = None
        self._exc: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="early-experts", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        _local.gate = self._gate
        try:
            if self._device is not None:
                torch.cuda.set_device(self._device)
            with torch.inference_mode():  # of the thread, as the engine's
                self._banks = self._load()
        except BaseException as exc:  # noqa: BLE001 -- raised by result(), in the engine's thread
            self._exc = exc

    def open(self) -> None:
        """The engine has read what its VRAM plan starts from: the thread may use the GPU."""
        self._gate.set()

    def result(self) -> Any:
        self.open()
        idle.set()
        self._thread.join()
        if self._exc is not None:
            raise self._exc
        return self._banks


__all__ = ["EarlyLoad", "current_gate", "enabled", "gpu_turn"]
