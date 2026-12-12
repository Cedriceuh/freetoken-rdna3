"""The parallel expert reader's buffers: used again from shard to shard, never while a tensor still reads from one."""

import os

import pytest
import torch
from safetensors.torch import save_file

from freetoken.models import weight as W

pytestmark = pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="needs O_DIRECT")

SHARDS, ROWS = 12, 3


def _checkpoint(tmp_path):
    import json

    weight_map = {}
    for s in range(SHARDS):
        shard = f"layer-{s}-experts.safetensors"
        tensors = {f"e.{s}.{r}": torch.full((64, 257), s * 10 + r, dtype=torch.int16) for r in range(ROWS)}
        tensors[f"e.{s}.scalar"] = torch.tensor(float(s))
        save_file(tensors, str(tmp_path / shard))
        weight_map.update({name: shard for name in tensors})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    try:
        os.close(os.open(str(tmp_path / shard), os.O_RDONLY | os.O_DIRECT))
    except OSError:
        pytest.skip("this filesystem has no O_DIRECT")
    return str(tmp_path)


def _counting(monkeypatch):
    pools = []
    real = W._ShardBuffers

    def make():
        pools.append(real())
        return pools[-1]

    monkeypatch.setattr(W, "_ShardBuffers", make)
    return pools


def _read(path):
    return W.iter_expert_tensors_parallel(path, lambda name: name.startswith("e."), workers=2, chunk=1 << 16, drop_cache=False)


def _value(name):
    _, s, r = name.split(".")
    return float(s) if r == "scalar" else int(s) * 10 + int(r)


def test_buffers_are_used_again(tmp_path, monkeypatch):
    import time

    pools = _counting(monkeypatch)
    seen = 0
    for name, t in _read(_checkpoint(tmp_path)):
        if name.endswith(".0"):
            time.sleep(0.05)  # the reader gets ahead: shards wait in its queue, their buffers not to be read into again
        assert bool((t == _value(name)).all()), name
        assert t.shape == ((1,) if name.endswith("scalar") else (64, 257))
        seen += 1
        del t
    assert seen == SHARDS * (ROWS + 1)
    assert pools[0].mapped < SHARDS  # a buffer a shard before


def test_a_held_tensor_keeps_its_bytes(tmp_path, monkeypatch):
    pools = _counting(monkeypatch)
    held = dict(_read(_checkpoint(tmp_path)))  # every tensor alive to the end: no buffer may be handed out twice
    for name, t in held.items():
        assert bool((t == _value(name)).all()), name
    assert pools[0].mapped == SHARDS


def test_one_tensor_held_across_shards(tmp_path, monkeypatch):
    pools = _counting(monkeypatch)
    first = None
    for name, t in _read(_checkpoint(tmp_path)):
        if first is None:
            first = (name, t)
        assert bool((t == _value(name)).all()), name
        del t
    assert bool((first[1] == _value(first[0])).all())
    assert pools[0].mapped < SHARDS


def test_a_consumer_that_stops_early_does_not_hang(tmp_path):
    it = _read(_checkpoint(tmp_path))
    next(it)
    it.close()  # the reader is ahead, its queue full


def test_switch_off_maps_a_buffer_a_shard(tmp_path, monkeypatch):
    monkeypatch.setenv("FREETOKEN_SHARD_BUF_REUSE", "0")
    pools = _counting(monkeypatch)
    for name, t in _read(_checkpoint(tmp_path)):
        assert bool((t == _value(name)).all()), name
        del t
    assert pools[0].mapped == SHARDS


def test_a_buffer_serves_only_shards_of_about_its_size(tmp_path, monkeypatch):
    """A large shard's buffer is not kept for the small ones after it: its pages would stay in RAM to the end."""
    import json

    weight_map, sizes = {}, {}
    for s in range(8):
        shard = f"layer-{s}-experts.safetensors"
        rows = 4096 if s == 2 else 64  # one shard 60 times the others
        tensors = {f"e.{s}.0": torch.full((rows, 257), s, dtype=torch.int16)}
        save_file(tensors, str(tmp_path / shard))
        weight_map.update({name: shard for name in tensors})
        sizes[s] = os.path.getsize(str(tmp_path / shard))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    try:
        os.close(os.open(str(tmp_path / shard), os.O_RDONLY | os.O_DIRECT))
    except OSError:
        pytest.skip("this filesystem has no O_DIRECT")
    pools = _counting(monkeypatch)
    it = W.iter_expert_tensors_parallel(str(tmp_path), lambda name: name.startswith("e."), workers=2, chunk=1 << 16, drop_cache=False, prefetch=1)
    for name, t in it:
        s = int(name.split(".")[1])
        assert bool((t == s).all()), name
        del t
        if s >= 6:  # the large shard is three shards behind: the reader took a buffer since, and freed that one
            assert all(len(b) < 4 * sizes[0] for b in pools[0]._lent), [len(b) for b in pools[0]._lent]
    assert pools[0].mapped < 8  # the small ones still share theirs


def test_a_buffer_just_handed_out_is_not_freed_under_the_reader():
    """The consumer's trim runs beside the reader: a buffer the reader took, of a size no later shard has, is idle
    until the reader holds a view of it, and was closed in between."""
    pool = W._ShardBuffers()
    if not pool.reuse:
        pytest.skip("no idle probe on this interpreter")
    pool.expect([1 << 20, 1 << 16])
    big = pool.take(1 << 20)  # the last shard of its size
    pool.trim()  # the consumer, done with an earlier shard
    memoryview(big)[:4] = b"abcd"  # ValueError on a closed map
    small = pool.take(1 << 16)  # the reader has queued the first; nothing reads from it any more
    assert big.closed and not small.closed
    pool.trim()
    assert not small.closed
    pool.close()
