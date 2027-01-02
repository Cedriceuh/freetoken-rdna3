"""The ranks of a host read each expert shard once between them (models/shared_read.py)."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import signal
import socket
import sys
import time
import traceback
import zlib

import pytest
import torch

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux") or not hasattr(os, "O_DIRECT"), reason="O_DIRECT")


def _checkpoint(folder, shards: int = 9, experts: int = 24) -> dict[str, int]:
    """Shards of unequal sizes, with experts that go on in the next shard; returns each tensor's CRC."""
    from safetensors.torch import save_file

    gen = torch.Generator().manual_seed(0)
    names = [f"model.layers.0.mlp.experts.{e}.{p}" for e in range(shards * experts) for p in ("gate", "up", "down")]
    per_shard = len(names) // shards + 1
    weight_map, crcs = {}, {}
    for s in range(shards):
        rows = 64 if s % 4 else 200  # a larger shard now and then: its buffer fits no other
        part = {}
        for name in names[s * per_shard:(s + 1) * per_shard]:
            part[name] = torch.randint(0, 256, (rows, 96), dtype=torch.uint8, generator=gen)
            crcs[name] = zlib.crc32(part[name].numpy().tobytes())
        part[f"model.layers.0.norm.{s}"] = torch.ones(3)
        file = f"model-{s:05d}.safetensors"
        save_file(part, str(folder / file))
        weight_map.update({n: file for n in part})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return crcs


def _read(folder: str, *, pause: float = 0.0, stop_after: int | None = None, die_after: int | None = None, wanted=None,
          held: int = 40) -> dict[str, int]:
    """Every tensor's CRC, taken ``held`` tensors after it was handed out: a buffer read into too early would show."""
    from freetoken.models.weight import iter_expert_tensors_parallel

    out, late = {}, []
    it = iter_expert_tensors_parallel(folder, wanted or (lambda n: ".experts." in n), workers=4, chunk=1 << 16)
    for i, (name, t) in enumerate(it):
        late.append((name, t))
        if len(late) > held:
            first, tensor = late.pop(0)
            out[first] = zlib.crc32(tensor.numpy().tobytes())
            del tensor
        if pause and i % 50 == 0:
            time.sleep(pause)
        if stop_after is not None and i >= stop_after:
            raise KeyError("the pack failed")
        if die_after is not None and i >= die_after:
            os.kill(os.getpid(), signal.SIGKILL)
        del t
    for name, t in late:
        out[name] = zlib.crc32(t.numpy().tobytes())
    return out


def _rank(rank: int, folder: str, port: int, case: str, out) -> None:
    import torch.distributed as dist
    from freetoken.models import shared_read

    try:
        dist.init_process_group("gloo", rank=rank, world_size=2, init_method=f"tcp://127.0.0.1:{port}")
        shared = shared_read.connect(rank, 2, dist.group.WORLD)
        if case == "off":
            out.put((rank, shared is None, None))
            return
        assert shared is not None
        shared_read.SEGMENT = 200_000
        shared_read.segments_of.__defaults__ = (200_000, 4096)
        if case == "remember":
            with shared_read.sharing(shared):
                _read(folder)
            shared.finish(folder)
            out.put((rank, "kept", None))
            return
        seen = {"buffers": 0}
        real = shared_read.Round.close

        def close(self):
            seen["buffers"] = self.buffers
            real(self)

        shared_read.Round.close = close
        with shared_read.sharing(shared):
            assert shared.same(rank == 0) is True and shared.same(rank == 1) is False
            if case == "same":
                # the slow rank holds the other back; a second read goes through the same page
                first = _read(folder, pause=0.02 if rank else 0.0)
                first_buffers = seen["buffers"]
                again = _read(folder, pause=0.0 if rank else 0.02)
                out.put((rank, (first, again), first_buffers))
            elif case == "early":
                assert shared.under_way
                got = _read(folder, pause=0.02 if rank else 0.0)
                shared.finish(folder)
                out.put((rank, got, None))
            elif case == "different":
                out.put((rank, _read(folder, wanted=lambda n: ".experts." in n and (rank == 0 or n.endswith("up"))), None))
            elif case in ("pack0", "pack1"):
                _read(folder, stop_after=300 if rank == int(case[-1]) else None)
                out.put((rank, "finished", None))
            elif case == "killed":
                _read(folder, die_after=300 if rank == 1 else None)
                out.put((rank, "finished", None))
            elif case == "reader killed":
                real_start = shared_read.SharedRead._start

                def start(self, *args):
                    reader = real_start(self, *args)
                    reader.kill()
                    return reader

                shared_read.SharedRead._start = start
                _read(folder)
                out.put((rank, "finished", None))
            elif case == "unreadable":
                _read(folder)
                out.put((rank, "finished", None))
    except BaseException as exc:
        traceback.print_exc()
        out.put((rank, f"{type(exc).__name__}: {exc}", None))


def _run(folder, case: str, answers: int = 2) -> dict:
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ranks = [ctx.Process(target=_rank, args=(r, str(folder), port, case, out)) for r in range(2)]
    for p in ranks:
        p.start()
    try:
        return {r: (value, extra) for r, value, extra in (out.get(timeout=90) for _ in range(answers))}
    finally:
        for p in ranks:
            p.join(20)
            if p.is_alive():
                p.kill()


def test_both_ranks_get_every_tensor_from_one_read(tmp_path):
    crcs = _checkpoint(tmp_path)
    got = _run(tmp_path, "same")
    for rank in range(2):
        (first, again), _ = got[rank]
        assert first == crcs and again == crcs
        assert 2 <= got[rank][1] <= 12  # buffers serve again: some fifty parts


def test_both_ranks_take_over_the_read_of_the_last_start(tmp_path, monkeypatch):
    from freetoken import early_read, page_cache

    for name in (early_read._PLAN_ENV, early_read._PAGES_ENV, page_cache._RANGES_ENV):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    crcs, argv = _checkpoint(tmp_path), ["--model", str(tmp_path)]
    assert early_read.start(argv) is None
    _run(tmp_path, "remember")
    reader = early_read.start(argv)
    assert reader is not None
    got = _run(tmp_path, "early")
    assert got[0][0] == crcs and got[1][0] == crcs
    assert reader.wait(20) == 0


def test_ranks_that_want_different_tensors_read_for_themselves(tmp_path):
    crcs = _checkpoint(tmp_path)
    got = _run(tmp_path, "different")
    assert got[0][0] == crcs
    assert got[1][0] == {n: c for n, c in crcs.items() if n.endswith("up")}


@pytest.mark.parametrize("failing", [0, 1])
def test_a_rank_whose_pack_fails_stops_the_other(tmp_path, failing):
    _checkpoint(tmp_path)
    got = _run(tmp_path, f"pack{failing}")
    assert got[failing][0].startswith("KeyError")
    assert got[1 - failing][0].startswith("PeerFailed")


def test_a_rank_that_dies_stops_the_other(tmp_path):
    _checkpoint(tmp_path)
    got = _run(tmp_path, "killed", answers=1)
    assert got[0][0].startswith("PeerFailed") and "died" in got[0][0]


def test_a_reader_that_dies_stops_both(tmp_path):
    _checkpoint(tmp_path)
    got = _run(tmp_path, "reader killed")
    assert all(value[0].startswith("PeerFailed") for value in got.values())
    assert any("the process that reads the experts" in value[0] for value in got.values())


def test_a_shard_cut_short_stops_both(tmp_path):
    _checkpoint(tmp_path)
    shard = tmp_path / "model-00005.safetensors"
    os.truncate(shard, shard.stat().st_size // 2)
    got = _run(tmp_path, "unreadable")
    assert all(value[0].startswith("ValueError") for value in got.values())


def test_switched_off(tmp_path, monkeypatch):
    monkeypatch.setenv("FREETOKEN_SHARED_EXPERT_READ", "0")
    got = _run(tmp_path, "off")
    assert got == {0: (True, None), 1: (True, None)}


def test_one_rank(tmp_path):
    from freetoken.models import shared_read

    crcs = _checkpoint(tmp_path)
    with shared_read.sharing(shared_read.connect(0, 1, None)):
        assert _read(str(tmp_path)) == crcs
    assert _read(str(tmp_path)) == crcs  # the reader thread of before


def test_parts_cover_the_tensors_and_nothing_else():
    from freetoken.models.shared_read import segments_of

    tensors = [("c", 50_000, 50_000), ("a", 100, 9_000), ("b", 9_000, 20_000), ("big", 3_000_000, 3_900_000), ("far", 9_000_000, 9_000_010)]
    parts = segments_of([("x", tensors), ("none", []), ("y", [("z", 8, 16)])], limit=500_000, gap=65_536)
    assert [[n for n, _, _ in p[3]] for p in parts] == [["a", "b", "c"], ["big"], ["far"], ["z"]]
    assert [p[0] for p in parts] == [0, 0, 0, 2]
    assert parts[0][1:3] == (0, [[0, 20_480]]) and parts[3][1:3] == (0, [[0, 4096]])
    for _, first, spans, names in parts:
        assert first % 4096 == 0 and all(lo % 4096 == 0 and hi % 4096 == 0 for lo, hi in spans)
        assert all(any(lo <= b and e <= hi for lo, hi in spans) for _, b, e in names if e > b)
