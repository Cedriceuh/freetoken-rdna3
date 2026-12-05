"""A rank's slice of packed GGUF experts under tensor parallelism: gate / up rows, down columns in whole quantization blocks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from freetoken.models.gguf.experts import _narrow_columns, _narrow_rows, block_values
from freetoken.third_party.gguf import quants
from freetoken.third_party.gguf.constants import GGMLQuantizationType

Q8_0, Q4_K, BF16 = 8, 12, 30


def _packed(values: torch.Tensor, ggml_type: int) -> torch.Tensor:
    """[E, H, I] floats -> [E, H, row_bytes] packed rows."""
    e, h, _ = values.shape
    raw = quants.quantize(values.numpy().astype(np.float32), GGMLQuantizationType(ggml_type))
    return torch.from_numpy(np.ascontiguousarray(raw)).view(e, h, -1)


def _floats(packed: torch.Tensor, ggml_type: int, k: int) -> torch.Tensor:
    e, h, _ = packed.shape
    return torch.from_numpy(quants.dequantize(packed.numpy(), GGMLQuantizationType(ggml_type))).view(e, h, k)


def test_block_values():
    assert block_values(Q8_0) == 32
    assert block_values(Q4_K) == 256
    assert block_values(BF16) == 1


@pytest.mark.parametrize("lo,size", [(0, 288), (288, 224), (0, 256), (256, 256)])
def test_down_columns_q8_0(lo, size):
    torch.manual_seed(0)
    packed = _packed(torch.randn(3, 8, 512), Q8_0)
    info = SimpleNamespace(ggml_type=Q8_0, ne=(512, 8, 3), name="blk.0.ffn_down_exps.weight")
    cut = _narrow_columns(packed, info, lo, size)
    assert cut.shape == (3, 8, size // 32 * 34)
    assert torch.equal(_floats(cut.contiguous(), Q8_0, size), _floats(packed, Q8_0, 512)[:, :, lo : lo + size])


def test_down_columns_refuse_a_cut_inside_a_block():
    packed = _packed(torch.randn(1, 2, 512), Q8_0)
    info = SimpleNamespace(ggml_type=Q8_0, ne=(512, 2, 1), name="blk.0.ffn_down_exps.weight")
    with pytest.raises(NotImplementedError, match="blocks of 32"):
        _narrow_columns(packed, info, 0, 280)


def test_down_columns_float():
    rows = torch.arange(2 * 3 * 16, dtype=torch.float32).view(2, 3, 16)
    info = SimpleNamespace(ggml_type=BF16, ne=(16, 3, 2), name="x")
    assert torch.equal(_narrow_columns(rows, info, 5, 7), rows[:, :, 5:12])


def test_gate_up_rows():
    rows = torch.arange(2 * 8 * 3).view(2, 8, 3)
    assert torch.equal(_narrow_rows(rows, 2, 4, 1), rows[:, 2:6])
    # a fused gate_up tensor: the same slice of each half
    assert torch.equal(_narrow_rows(rows, 1, 2, 2), torch.cat([rows[:, 1:3], rows[:, 5:7]], dim=1))
