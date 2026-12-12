"""The parallel expert reader reads only the byte ranges of the tensors asked for (FREETOKEN_SHARD_READ_EXTENTS): the
same tensors as a whole read, fewer bytes from the disk when a shard holds other tensors too."""

import json
import os

import pytest
import torch
from safetensors.torch import save_file

from freetoken.models import weight as W

pytestmark = pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="needs O_DIRECT")

SHARDS = 4
BIG = (1024, 1024)  # 4 MiB of fp32: larger than the hole the reader reads through


def _tensors(s):
    g = torch.Generator().manual_seed(s)
    out = {}
    for r in range(3):  # names sort so that expert and other tensors alternate in the file
        out[f"a{r}.e.{s}"] = torch.randint(-30000, 30000, (300, 1000 + r), dtype=torch.int16, generator=g)
        out[f"a{r}.other.{s}"] = torch.randn(BIG, generator=g)
    out[f"z.e.{s}.scalar"] = torch.tensor(float(s))
    return out


def _checkpoint(tmp_path):
    weight_map = {}
    for s in range(SHARDS):
        shard = f"model-{s}.safetensors"
        tensors = _tensors(s)
        save_file(tensors, str(tmp_path / shard))
        weight_map.update({name: shard for name in tensors})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    try:
        os.close(os.open(str(tmp_path / shard), os.O_RDONLY | os.O_DIRECT))
    except OSError:
        pytest.skip("this filesystem has no O_DIRECT")
    return str(tmp_path)


def _read_all(path, monkeypatch, extents):
    pools = []
    real = W._ShardBuffers

    def make():
        pools.append(real())
        return pools[-1]

    monkeypatch.setattr(W, "_ShardBuffers", make)
    monkeypatch.setattr(W, "_READ_EXTENTS", extents)
    got = {name: t.clone() for name, t in
           W.iter_expert_tensors_parallel(path, lambda name: ".e." in name, workers=3, chunk=1 << 16, drop_cache=False)}
    return got, pools[0].read_bytes


def test_the_same_tensors_from_fewer_bytes(tmp_path, monkeypatch):
    path = _checkpoint(tmp_path)
    files = sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path) if f.endswith(".safetensors"))
    whole, whole_bytes = _read_all(path, monkeypatch, False)
    part, part_bytes = _read_all(path, monkeypatch, True)
    assert whole_bytes >= files
    assert part_bytes < files // 4  # the other tensors are 12 MiB of each shard's 13.8
    assert set(part) == set(whole) and len(part) == SHARDS * 4
    for s in range(SHARDS):
        for name, want in _tensors(s).items():
            if ".e." in name:
                want = want.reshape(part[name].shape)  # the reader hands a scalar out as one element
                assert torch.equal(part[name], want) and torch.equal(whole[name], want), name


def test_extents_are_whole_blocks_merged_over_small_holes():
    blk = W._ODIRECT_BLK
    limit = 64 * blk + (4 << 20)
    assert W._extents([(10, 20), (blk + 1, blk + 2)], limit) == [(0, 2 * blk)]  # neighbours merge
    far = 3 * blk + W._EXTENT_GAP + blk
    assert W._extents([(far, far + 1), (0, 1)], limit) == [(0, blk), (far, far + blk)]  # a large hole is skipped
    assert W._extents([(limit - 5, limit + 100)], limit) == [(limit - blk, limit)]  # never past the buffer
    assert W._extents([(7, 7)], limit) == []  # an empty tensor
