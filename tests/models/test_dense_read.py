"""Files read straight into VRAM give what safetensors gives (models/dense_read.py)."""

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from freetoken.models import dense_read


@pytest.fixture
def shard(tmp_path):
    path = str(tmp_path / "model.safetensors")
    gen = torch.Generator().manual_seed(7)
    raw = lambda n: torch.randint(0, 256, (n,), dtype=torch.uint8, generator=gen)
    save_file({
        "scalar": torch.tensor(1.5), "flag": torch.tensor([True, False, True]), "none": torch.empty(0, 4),
        "bf16": raw(2 * 33 * 70).view(torch.bfloat16).reshape(33, 70), "fp8": raw(640).view(torch.float8_e4m3fn).reshape(20, 32),
        "long": torch.arange(-5, 90), "large": raw((3 << 20) + 12).view(torch.float32), "u32": raw(36).view(torch.uint32),
    }, path)
    return path


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
        a.cpu().reshape(-1).view(torch.uint8), b.cpu().reshape(-1).view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reads into VRAM")
def test_same_tensors_as_safetensors(shard, monkeypatch):
    monkeypatch.setattr(dense_read, "_CHUNK", 1 << 20)
    monkeypatch.setattr(dense_read, "_PIECE", 300_000)
    with safe_open(shard, framework="pt", device="cpu") as want, dense_read.open_shard(shard, "cuda:0") as got:
        assert isinstance(got, dense_read._Shard) and list(got.keys()) == list(want.keys())
        for name in want.keys():
            tensor = got.get_tensor(name)
            assert tensor.is_cuda and _same(tensor, want.get_tensor(name)), name
        assert got.get_slice("bf16").get_shape() == [33, 70]
    assert dense_read._staging is None and dense_read._users == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reads into VRAM")
def test_a_short_file_is_an_error(shard):
    with open(shard, "r+b") as f:
        f.seek(0, 2)
        size = f.tell()
    with dense_read.open_shard(shard, "cuda:0") as got:
        with open(shard, "r+b") as f:
            f.truncate(size // 2)
        with pytest.raises(OSError, match="early"):
            for name in got.keys():
                got.get_tensor(name)


def test_the_cpu_and_the_switch_go_to_safetensors(shard, monkeypatch):
    with dense_read.open_shard(shard, torch.device("cpu")) as f:
        assert not isinstance(f, dense_read._Shard) and f.get_tensor("long")[0] == -5
    monkeypatch.setenv("FREETOKEN_DENSE_READ", "0")
    if torch.cuda.is_available():
        assert not isinstance(dense_read.open_shard(shard, "cuda:0"), dense_read._Shard)
