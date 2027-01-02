"""FREETOKEN_BUILD_AHEAD (default 1): a model's JIT modules built together, by the start that finds their sources changed.

A module is compiled where it is first called, about ten seconds each and one after the other: two minutes of a start and
half a minute of its first prompt after an update that touches a shared header. The modules a model calls are written down
in the cache directory, each with the digest of the sources it was last built from, and the next start builds the changed
ones in a few threads. A call then finds its module, or waits for it: tvm-ffi holds a lock on each."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from freetoken.utils import init_logger

logger = init_logger(__name__)

_FORGET = 20  # starts in a row without a call to a module, and it is dropped
_lock = threading.Lock()
_path: Path | None = None
_plan: dict[str, dict] = {}  # a module's name -> its load_jit call, the digest of its sources, the starts since its last call
_early: list[tuple[str, dict, str]] = []  # called before ``begin``


def _keep() -> None:
    part = f"{_path}.{os.getpid()}"
    try:
        _path.parent.mkdir(parents=True, exist_ok=True)
        Path(part).write_text(json.dumps(_plan), encoding="utf-8")
        os.replace(part, _path)
    except OSError:  # a read-only cache: every start builds as it goes
        pass


def note(name: str, call: dict, sources: str) -> None:
    """A module was asked for with ``load_jit(**call)``."""
    with _lock:
        if _path is None:
            _early.append((name, call, sources))
            return
        entry = {"call": call, "sources": sources, "idle": 0}
        if _plan.get(name) != entry:
            _plan[name] = entry
            _keep()


def begin(model: str) -> threading.Thread | None:
    """Builds what changed since the last start of this kind of model; one rank calls it, for all."""
    global _path
    if os.environ.get("FREETOKEN_BUILD_AHEAD", "1") == "0":
        return None
    from . import utils

    with _lock:
        _path = Path(os.environ.get("TVM_FFI_CACHE_DIR") or Path.home() / ".cache" / "tvm-ffi") / "modules" / f"{model}.json"
        _plan.clear()
        try:
            _plan.update(json.loads(_path.read_text(encoding="utf-8")))
            for name, entry in list(_plan.items()):
                entry["idle"] += 1
                if entry["idle"] > _FORGET:
                    del _plan[name]
            changed = [(name, e["call"]) for name, e in _plan.items() if e["sources"] != utils.jit_sources(e["call"])]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):  # none yet, or not one of ours
            _plan.clear()
            changed = []
        early = _early[:]
        _early.clear()
    for each in early:
        note(*each)
    if not changed:
        return None
    thread = threading.Thread(target=_build, args=(changed,), name="build-ahead", daemon=True)
    thread.start()
    return thread


def _build(changed: list[tuple[str, dict]]) -> None:
    from . import utils

    def one(job):
        name, call = job
        try:
            utils.build_jit(call)
            sources = utils.jit_sources(call)
        except Exception as exc:  # a module of another version, or one that does not compile: its call will say so
            logger.debug(f"{name} not built ahead: {exc!r}")
            sources = None
        with _lock:
            if sources is None:
                _plan.pop(name, None)
            elif name in _plan:
                _plan[name]["sources"] = sources

    def work() -> None:
        while True:
            try:
                job = left.pop()
            except IndexError:
                return
            one(job)

    logger.info(f"building {len(changed)} GPU modules whose sources changed")
    utils.pin_arch()
    left = changed[::-1]
    # not a pool: the interpreter would wait for all of its queue before it exits
    threads = [threading.Thread(target=work, name=f"build-ahead-{i}", daemon=True)
               for i in range(min(len(left), 12, max(2, (os.cpu_count() or 8) // 4)))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    with _lock:
        _keep()


__all__ = ["begin", "note"]
