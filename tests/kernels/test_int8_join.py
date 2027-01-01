"""FREETOKEN_INT8_JOIN: two int8 projections of the same input, one after the other in VRAM, read by one decode launch,
give the bits of their own launches; the compaction places them so and keeps their values."""

import pytest
import torch

from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.layers import BaseOP, LinearReplicated, OPList
from freetoken.layers.quantization import int8_weight_only as iwo

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


class _Pair(BaseOP):
    def __init__(self, n1: int, n2: int, k: int):
        self.first = LinearReplicated(k, n1, has_bias=False, prefix="first")
        self.second = LinearReplicated(k, n2, has_bias=False, prefix="second")

    def int8_joined(self):
        return self.first, self.second


class _Root(BaseOP):
    def __init__(self, *shape: int):
        self.layers = OPList([_Pair(*shape) for _ in range(3)])


def _root(*shape: int):
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    root, g = _Root(*shape), torch.Generator().manual_seed(sum(shape))
    for pair in root.layers.op_list:
        for op in pair.int8_joined():
            op.weight = (torch.randn(op.weight.shape, generator=g) * 0.05).to(torch.bfloat16).cuda()
    assert iwo.convert_model(root)[0] == 6
    values = {k: v.cpu() for k, v in root.state_dict().items()}
    iwo.compact_device_tensors(root)
    assert all(torch.equal(values[k], v.cpu()) for k, v in root.state_dict().items())
    reserved = torch.cuda.memory_reserved()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_reserved() == reserved  # the copies' block was given back: nothing can settle in it
    return root


@pytest.mark.parametrize("n1", [4608, 5632, 9216])  # the q | gate, k and v rows of a rank of Qwen4-35B-A3B, and one card's
def test_one_launch_gives_both_outputs(n1):
    root = _root(n1, 640, 2048)
    for i, pair in enumerate(root.layers.op_list):
        joint = iwo.joined_weight(pair.first, pair.second)
        assert joint is not None and joint.weight.shape == (n1 + 640, 2048)
        for rows in range(1, 9):
            g = torch.Generator(device="cuda").manual_seed(10 * i + rows)
            x = torch.randn(rows, 2048, device="cuda", generator=g).bfloat16()
            if not iwo.joined_takes(joint, x):
                continue  # those rows run on the matrix cores (FREETOKEN_INT8_WMMA)
            both = pair.first.quant_method.apply(joint, x)
            assert torch.equal(both[:, :n1], pair.first.forward(x))
            assert torch.equal(both[:, n1:], pair.second.forward(x))


def test_other_shapes_stay_apart(monkeypatch):
    # Qwen3.8-Flash-Next: the index projection has its own tiles
    pair = _root(6656, 640, 2560).layers.op_list[0]
    assert iwo.joined_weight(pair.first, pair.second) is None
    assert not iwo.joined_takes(None, torch.zeros(1, 2560, device="cuda", dtype=torch.bfloat16))
    # without the option the compaction leaves each weight in its own allocation
    monkeypatch.setattr(iwo, "_JOIN", False)
    pair = _root(4608, 640, 2048).layers.op_list[0]
    assert iwo.joined_weight(pair.first, pair.second) is None


def test_rows_past_the_decode_kernels_are_not_joined():
    pair = _root(4608, 640, 2048).layers.op_list[0]
    joint = iwo.joined_weight(pair.first, pair.second)
    assert not iwo.joined_takes(joint, torch.zeros(9, 2048, device="cuda", dtype=torch.bfloat16))
