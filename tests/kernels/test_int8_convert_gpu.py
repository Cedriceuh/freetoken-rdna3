"""The INT8 conversion and the compaction that follows give the same bits on the GPU as through the host."""

import pytest
import torch

from freetoken.distributed import set_tp_info, try_get_tp_info
from freetoken.layers import BaseOP, LinearReplicated, OPList
from freetoken.layers.quantization import int8_weight_only as iwo

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _weights(rows: int, cols: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(rows, cols, generator=g) * torch.logspace(-9, 3, rows)[:, None]
    w[0] = 0  # the clamp's row
    w[1, 1:] = 0
    return w.to(torch.bfloat16)


@pytest.mark.parametrize("seed", range(4))
def test_rows_quantize_to_the_same_bits(seed):
    w = _weights(9000, 1024, seed)
    q, scale = iwo.quantize_rows(w)
    gq, gscale = iwo._quantize_on_gpu(w.cuda())
    assert torch.equal(gscale.cpu(), scale)
    assert torch.equal(gq.cpu(), q)


def test_every_bf16_magnitude():
    # each finite bf16 value against a spread of row maxima
    codes = torch.arange(0, 0x7F80, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    rows = [torch.where(codes.float() <= m, codes, torch.zeros((), dtype=torch.bfloat16)) for m in codes[200::211].float()]
    w = torch.stack(rows)
    for a, b in zip(iwo.quantize_rows(w), iwo._quantize_on_gpu(w.cuda())):
        assert torch.equal(a, b.cpu())


class _Root(BaseOP):
    def __init__(self) -> None:
        self.layers = OPList([LinearReplicated(512, 700 + 64 * i, has_bias=False, prefix=f"l{i}") for i in range(6)])
        self.norm = torch.empty(512)


def _root() -> _Root:
    if try_get_tp_info() is None:
        set_tp_info(rank=0, size=1)
    root = _Root()
    for i, op in enumerate(root.layers.op_list):
        op.weight = _weights(700 + 64 * i, 512, i).cuda()
    root.norm = torch.randn(512, generator=torch.Generator().manual_seed(9)).cuda()
    return root


def test_through_spare_vram_as_through_the_host(monkeypatch):
    through_host = _root()
    iwo.convert_model(through_host)
    monkeypatch.setattr(iwo._SpareBlock, "_MARGIN", 1 << 50)  # no room: the host path
    iwo.compact_device_tensors(through_host)
    monkeypatch.undo()
    root = _root()
    n, freed = iwo.convert_model(root, compacted=True)
    assert n == 6 and freed > 0
    iwo.compact_device_tensors(root)
    a, b = through_host.state_dict(), root.state_dict()
    assert a.keys() == b.keys()
    for k in a:
        assert b[k].is_cuda and a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]), k
        assert b[k].untyped_storage().nbytes() < 2 * b[k].numel() * b[k].element_size() + 4096  # its own allocation


def test_no_weight_settles_beside_the_copies():
    torch.cuda.empty_cache()
    # 32.7 MiB: a block of that size leaves 1.3 MiB of its 2 MiB steps
    weights = [torch.ones(32 << 20, dtype=torch.uint8, device="cuda"), torch.ones(700 << 10, dtype=torch.uint8, device="cuda")]
    before = torch.cuda.memory_reserved()
    block = iwo._SpareBlock(weights)
    assert block._block is not None
    placed = torch.ones(1200 << 10, dtype=torch.uint8, device="cuda")
    del block
    torch.cuda.empty_cache()
    assert torch.cuda.memory_reserved() - before <= 20 << 20 and placed[0] == 1  # its own segment


def test_a_transposed_weight_keeps_its_strides():
    block = iwo._SpareBlock([torch.ones(4, 8).cuda()])
    t = torch.arange(32.0).view(4, 8).cuda().t()
    kept = block.copy(t)
    assert not kept.is_contiguous() and torch.equal(kept.cpu(), t.cpu())
