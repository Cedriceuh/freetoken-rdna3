"""The server's worker processes started with the server itself (FREETOKEN_EARLY_WORKERS, default 1).

A rank spends four to five seconds importing PyTorch, transformers and the engine, and used to begin once the API process
was done with the same imports. ``ft serve`` starts the workers before its own (this module needs none of them): each imports
what its role uses, then waits on a pipe for what to run. None touches a GPU before that, and one whose server stops, or
turns out to want other workers than the arguments seemed to say, ends."""

from __future__ import annotations

import importlib
import multiprocessing as mp
import os
from collections.abc import Callable, Sequence
from multiprocessing.connection import Connection
from typing import Any

_RANK = ("torch", "freetoken.kernel.triton.fast_launch", "freetoken.scheduler", "freetoken.server.launch")
_TOKENIZER = ("freetoken.tokenizer", "freetoken.server.launch")

Job = tuple[str, Callable, dict[str, Any]]  # the process's name, what it runs, its arguments but the ack queue


def _work(pipe: Connection, modules: Sequence[str], ack_queue) -> None:
    for name in modules:
        importlib.import_module(name)
    try:
        environ, run, kwargs = pipe.recv()
    except EOFError:  # the server is gone, or has no use for this process
        return
    pipe.close()
    for name in set(os.environ) - set(environ):
        del os.environ[name]
    os.environ.update(environ)  # what the server found in the meantime
    run(**kwargs, ack_queue=ack_queue)


class EarlyWorkers:
    def __init__(self, roles: Sequence[Sequence[str]]) -> None:
        """One process per role, which is the modules it imports."""
        ctx = mp.get_context("spawn")
        self.ack_queue = ctx.Queue()
        self._waiting: list[tuple[Any, Connection]] = []
        for modules in roles:
            theirs, ours = ctx.Pipe(duplex=False)
            process = ctx.Process(target=_work, args=(theirs, modules, self.ack_queue))
            process.start()
            theirs.close()
            self._waiting.append((process, ours))

    def take(self, jobs: Sequence[Job]) -> list | None:
        """The processes, each at its job; None (and no process left) when there is not one for each, or one has died."""
        if len(jobs) != len(self._waiting) or not all(process.is_alive() for process, _ in self._waiting):
            self.drop()
            return None
        taken, self._waiting = self._waiting, []
        for (process, pipe), (name, run, kwargs) in zip(taken, jobs):
            process.name = name
            pipe.send((dict(os.environ), run, kwargs))
            pipe.close()
        return [process for process, _ in taken]

    def drop(self) -> None:
        """Ends the processes that were given nothing to do."""
        for process, pipe in self._waiting:
            pipe.close()
            process.terminate()
            process.join()
        self._waiting = []


def _count(argv: Sequence[str], names: Sequence[str], default: int) -> int:
    for i, arg in enumerate(argv):
        name, _, value = arg.partition("=")
        if name in names:
            value = value or next(iter(argv[i + 1 : i + 2]), "")
            default = int(value) if value.isdigit() else default
    return default


def start(argv: Sequence[str]) -> EarlyWorkers | None:
    """The workers these server arguments ask for: its ranks, the detokenizer, its tokenizers (see server/launch.py)."""
    if os.environ.get("FREETOKEN_EARLY_WORKERS", "1") == "0" or {"-h", "--help", "--shell-mode"} & set(argv):
        return None
    ranks = _count(argv, ("--tp-size", "--tensor-parallel-size"), 1)
    return EarlyWorkers([_RANK] * ranks + [_TOKENIZER] * (1 + _count(argv, ("--num-tokenizer",), 0)))


__all__ = ["EarlyWorkers", "start"]
