"""Safetensors files read straight into VRAM: file -> pinned buffer -> GPU.

``safetensors.safe_open(device="cuda")`` maps the file and hands each tensor's pages to the driver, which locks and
releases them around the copy. Beside the threads that fill the expert banks (moe/early_load.py) every one of those
steps waits for the process's memory map, and the 12.7 GiB of Mistral 5 Nano's dense weights took 20 s from RAM.
``open_shard`` gives the same interface and the same tensors; files opened for the CPU go to safetensors unchanged, as
does everything with FREETOKEN_DENSE_READ=0."""

from __future__ import annotations

import json
import math
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

_CHUNK = 64 << 20
_PIECE = 16 << 20  # one thread's share of a chunk
_DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2, "I64": torch.int64, "I32": torch.int32,
    "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool,
}

_lock = threading.Lock()
_users = 0
_staging: tuple[torch.Tensor, memoryview, ThreadPoolExecutor] | None = None


def _enter() -> None:
    global _users, _staging
    with _lock:
        _users += 1
        if _staging is None:
            buf = torch.empty(_CHUNK, dtype=torch.uint8, pin_memory=True)
            _staging = buf, memoryview(buf.numpy()).cast("B"), ThreadPoolExecutor(_CHUNK // _PIECE, "dense-read")


def _leave() -> None:
    """The last reader gives the pinned buffer and the threads back."""
    global _users, _staging
    with _lock:
        _users -= 1
        if _users == 0 and _staging is not None:
            _staging[2].shutdown()
            _staging = None


def _read(fd: int, view: memoryview, offset: int) -> None:
    done = 0
    while done < len(view):
        n = os.preadv(fd, [view[done:]], offset + done)
        if n <= 0:
            raise OSError(f"end of file {len(view) - done} bytes early")
        done += n


class _Shard:
    def __init__(self, path: str, device: str) -> None:
        import safetensors

        self._path, self._device = path, torch.device(device)
        self._inner = safetensors.safe_open(path, framework="pt", device=device)  # names, slices and unknown types
        self._fd = os.open(path, os.O_RDONLY)
        n = struct.unpack("<Q", os.pread(self._fd, 8, 0))[0]
        self._base = 8 + n
        self._header: dict | None = None  # with the first tensor: most shards hold experts only, whose headers take long to parse

    def __enter__(self) -> "_Shard":
        self._inner.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self._inner.__exit__(*exc)
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
            if self._header is not None:
                _leave()

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def get_tensor(self, name: str) -> torch.Tensor:
        if self._header is None:
            self._header = json.loads(os.pread(self._fd, self._base - 8, 8))
            _enter()
        meta = self._header.get(name)
        dtype = _DTYPES.get(meta["dtype"]) if meta else None
        if dtype is None:
            return self._inner.get_tensor(name)
        begin, end = meta["data_offsets"]
        out = torch.empty(meta["shape"], dtype=dtype, device=self._device)
        if end - begin != math.prod(meta["shape"]) * dtype.itemsize:
            raise ValueError(f"{self._path}: {name} holds {end - begin} bytes for {meta['dtype']} {meta['shape']}")
        if end == begin:
            return out
        flat = out.reshape(-1).view(torch.uint8)
        with _lock:
            staging, view, pool = _staging
            for at in range(0, end - begin, _CHUNK):
                size = min(_CHUNK, end - begin - at)
                offset = self._base + begin + at
                if size <= _PIECE:
                    _read(self._fd, view[:size], offset)
                else:
                    list(pool.map(lambda o: _read(self._fd, view[o : min(o + _PIECE, size)], offset + o), range(0, size, _PIECE)))
                flat[at : at + size].copy_(staging[:size])
        return out


def open_shard(path: str, device: torch.device | str):
    """``safetensors.safe_open(path, framework="pt", device=device)``, read directly when the device is a GPU."""
    import safetensors

    if torch.device(device).type != "cuda" or os.environ.get("FREETOKEN_DENSE_READ", "1") == "0":
        return safetensors.safe_open(path, framework="pt", device=str(device))
    return _Shard(path, str(device))


__all__ = ["open_shard"]
