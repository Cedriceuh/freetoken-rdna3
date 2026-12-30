"""Encoder embedding cache keyed by content hash; an entry lives while any request still has rows of it to gather, and after that
while the last ``keep_bytes`` hold it, for a request that brings the same image again."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict

import torch

from freetoken.utils import init_logger

logger = init_logger(__name__)


@dataclass
class _Entry:
    tensor: torch.Tensor | None = None
    # uid -> embedding rows the request still has to gather, summed over its occurrences of the image
    remaining: Dict[int, int] = field(default_factory=dict)


class EncoderCache:
    def __init__(self, storage: str = "cpu", keep_bytes: int = 0) -> None:
        assert storage in ("cpu", "cuda")
        self._storage = storage
        self._entries: Dict[int, _Entry] = {}
        self._keep_bytes = keep_bytes
        self._idle: OrderedDict[int, int] = OrderedDict()  # entries nobody holds, the oldest first: their bytes
        self._idle_bytes = 0
        self.reused = 0  # claims that found an embedding kept from an earlier request

    def register(self, item_hash: int, uid: int, rows: int) -> None:
        """Claim rows of the image for uid before any of its chunks run; a repeated image adds up."""
        if rows <= 0:
            return
        entry = self._entries.setdefault(item_hash, _Entry())
        if item_hash in self._idle:
            self._idle_bytes -= self._idle.pop(item_hash)
            self.reused += 1
        entry.remaining[uid] = entry.remaining.get(uid, 0) + rows

    def has(self, item_hash: int) -> bool:
        entry = self._entries.get(item_hash)
        return entry is not None and entry.tensor is not None

    def put(self, item_hash: int, embedding: torch.Tensor) -> None:
        entry = self._entries.get(item_hash)
        assert entry is not None, f"image {item_hash} encoded before any request registered it"
        if entry.tensor is not None:
            return
        if self._storage == "cpu":
            stored = torch.empty(
                embedding.shape, dtype=embedding.dtype, device="cpu",
                pin_memory=torch.cuda.is_available(),
            )
            stored.copy_(embedding, non_blocking=True)
        else:
            stored = embedding
        entry.tensor = stored

    def get_slice(self, item_hash: int, lo: int, hi: int, device: torch.device) -> torch.Tensor:
        view = self._entries[item_hash].tensor[lo:hi]
        if view.device == device:
            return view
        return view.to(device, non_blocking=True)

    def consume(self, item_hash: int, uid: int, rows: int) -> None:
        """Account rows uid gathered; the last row of the last holder frees the entry."""
        entry = self._entries[item_hash]
        left = entry.remaining[uid] - rows
        assert left >= 0, f"request {uid} gathered more rows of image {item_hash} than it registered"
        if left:
            entry.remaining[uid] = left
            return
        del entry.remaining[uid]
        if not entry.remaining:
            self._retire(item_hash, entry)

    def release(self, uid: int, hashes: list[int]) -> None:
        """Drop uid's claims whatever it gathered (abort); entries nobody else holds are kept or freed as after a last gather."""
        for h in hashes:
            entry = self._entries.get(h)
            if entry is None:
                continue
            entry.remaining.pop(uid, None)
            if not entry.remaining and h not in self._idle:
                self._retire(h, entry)

    def _retire(self, item_hash: int, entry: _Entry) -> None:
        """Nobody holds the entry any more: kept as the most recent one, or freed."""
        size = entry.tensor.nbytes if entry.tensor is not None else 0
        if not 0 < size <= self._keep_bytes:
            del self._entries[item_hash]
            return
        if entry.tensor.untyped_storage().nbytes() > size:
            entry.tensor = entry.tensor.clone()  # a slice of a group's rows would keep the whole group
        self._idle[item_hash] = size
        self._idle_bytes += size
        while self._idle_bytes > self._keep_bytes:
            oldest, freed = self._idle.popitem(last=False)
            self._idle_bytes -= freed
            del self._entries[oldest]

    def stats(self) -> tuple[int, int]:
        stored = [e.tensor for e in self._entries.values() if e.tensor is not None]
        return len(stored), sum(t.numel() * t.element_size() for t in stored)


__all__ = ["EncoderCache"]
