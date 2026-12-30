"""FREETOKEN_HC_SHARE: two ranks keep the residual streams of half a prompt's rows each.

The hyper-connections are the same on both cards: each one combines, norms and mixes every row. Here a rank does it for its
rows alone. A block's closing all-reduce becomes a half (each rank gets the sum of the rows it keeps), and the mixed rows,
which every block reads whole, cross in the other half's place: as many bytes, half the work. The next block starts on the
rows that are there. The kernels, the blocks of rows and the sums are those of FREETOKEN_HC_BLOCK: the same bits."""
from __future__ import annotations

import os

import torch
from freetoken.distributed import DistributedCommunicator, get_tp_info
from freetoken.moe import prefill_hooks

ENABLED = os.environ.get("FREETOKEN_HC_SHARE", "0") == "1"
UNIT = 4096  # rows cut in two at a time; the blocks' closing all-reduces come in multiples of it


class RowShare:
    """The rows each rank keeps, for one forward: ``units`` [(first row, cut, end)], rank 0's rows before the cut."""

    def __init__(self, rows: int, comm, rank: int) -> None:
        self.rank, self.comm, self.rows = rank, comm, rows
        self.units = [(a, a + (min(UNIT, rows - a) + 31) // 32 * 16, min(a + UNIT, rows)) for a in range(0, rows, UNIT)]
        self.units = [(a, min(cut, b), b) for a, cut, b in self.units]
        self.arriving: list = []  # the last mixed rows on their way: [first row, end, handle] a unit

    @classmethod
    def of(cls, rows: int, mixes: list) -> "RowShare | None":
        """For a prompt of ``rows`` rows through the hyper-connections ``mixes``, decided from what both ranks see alike."""
        if not ENABLED or get_tp_info().size != 2 or not all(hc.takes_blocks(rows) and hc.by_blocks() for hc in mixes):
            return None
        comm = DistributedCommunicator()
        return cls(rows, comm, get_tp_info().rank) if comm.can_trade() else None

    def parts(self, unit: tuple[int, int, int]) -> tuple[slice, slice]:
        """(this rank's rows, the other's)"""
        a, cut, b = unit
        return (slice(a, cut), slice(cut, b))[:: 1 if self.rank == 0 else -1]

    def reduce(self, y: torch.Tensor, start: int, end: int) -> list:
        """Start the sums of rows [start, end) of ``y``, each on the rank that keeps the row: works for ``finish``."""
        works = []
        for unit in self.units:
            if start <= unit[0] < end:
                assert unit[2] <= end, "a block's rows end inside a unit"
                mine, other = self.parts(unit)
                works.append([mine.start, mine.stop, self.comm.trade_async(y[other], y[mine], True)])
        return works

    def spread(self, x: torch.Tensor, unit: tuple[int, int, int]) -> list:
        """Start each rank's rows of a unit of ``x`` towards the other."""
        mine, other = self.parts(unit)
        return [unit[0], unit[2], self.comm.trade_async(x[mine], x[other], False)]

    def take_arriving(self) -> list:
        works, self.arriving = self.arriving, []
        return works

    def whole(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` with the other rank's rows filled in."""
        prefill_hooks.settle([self.spread(x, unit) for unit in self.units])
        return x
