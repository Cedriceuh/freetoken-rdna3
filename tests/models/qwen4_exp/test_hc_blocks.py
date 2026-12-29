"""A prompt's hyper-connections by blocks of rows (FREETOKEN_HC_BLOCK) against the whole prompt at once."""

from types import SimpleNamespace

import pytest
import torch

from freetoken.layers.quantization.int8_weight_only import convert_model, dense_weight
from freetoken.models.qwen4_exp import hc as H

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
BF = torch.bfloat16
HIDDEN, LOWRANK, HC = 512, 64, 4


def _pair(int8: bool, last_mixer: bool = False):
    args = SimpleNamespace(hc_count=HC, hidden_size=HIDDEN, hc_lowrank=LOWRANK, ple_state_width=HC * HIDDEN)
    config = SimpleNamespace(qwen4_args=args, rms_norm_eps=1e-6, quant=None)
    g = torch.Generator().manual_seed(3)
    torch.set_default_dtype(BF)
    try:
        pair = H.GatedResidual(config), H.GatedResidual(config, use_combine=not last_mixer)
    finally:
        torch.set_default_dtype(torch.float32)
    for op in pair:
        scale = lambda k: 0.1 if "norm" in k else 0.02  # noqa: E731
        op.load_state_dict({k: (torch.randn(v.shape, generator=g) * scale(k)).to(BF).cuda() for k, v in op.state_dict().items()})
        if int8:
            assert convert_model(op)[0] == 2
    return pair


def _inputs(rows: int):
    g = torch.Generator(device="cuda").manual_seed(rows)
    rand = lambda *s: torch.randn(*s, device="cuda", dtype=BF, generator=g)  # noqa: E731
    return rand(rows, HC * HIDDEN), rand(rows, HIDDEN), rand(rows, HC)


def _run(monkeypatch, block: int, pair, rows: int):
    monkeypatch.setattr(H, "_HC_BLOCK", block)
    r, y, s = _inputs(rows)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    first = pair[0].mix(r)
    r, normed = pair[0].combine_norm(r, y, s, pair[1])
    out = pair[1].mix_normed(normed)
    del normed
    return first, r, out, torch.cuda.max_memory_allocated() - before


@pytest.mark.parametrize("int8, last_mixer", [(True, False), (False, False), (True, True)])
def test_blocks_give_the_answer_of_the_whole_prompt(monkeypatch, int8, last_mixer):
    pair, rows = _pair(int8, last_mixer), 5000
    first, r, (mixed, inject), peak = _run(monkeypatch, 0, pair, rows)
    first_b, r_b, (mixed_b, inject_b), peak_b = _run(monkeypatch, 1024, pair, rows)
    assert torch.equal(r, r_b)
    # the normed streams are never there whole; a difference, because PyTorch 2.15 takes the GEMMs' 80 MiB workspace at each call
    assert peak - peak_b > rows * HC * HIDDEN * BF.itemsize
    assert (inject is None) == (inject_b is None) == last_mixer

    # the reference in fp64 from the weights the products read
    down, up = (dense_weight(op).double() for op in (
        pair[1].input_mix_weight_down if last_mixer else pair[1].input_mix_weight_down_block_inject, pair[1].input_mix_weight_up))
    x = r.double().unflatten(-1, (HC, HIDDEN))
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + pair[1].hc_norm.weight.double()).unflatten(-1, (HC, HIDDEN))
    cols = x.flatten(-2) @ down.T
    gate = torch.nn.functional.silu(cols[:, :LOWRANK] / HC) @ up.T
    want = (torch.sigmoid(gate).unflatten(-1, (HC, HIDDEN)) * x).mean(-2)
    error = lambda got, ref: ((got.double() - ref).norm() / ref.norm()).item()  # noqa: E731
    assert error(mixed_b, want) < 1.1 * error(mixed, want) < 1e-2
    if not last_mixer:
        assert error(inject_b, cols[:, LOWRANK : LOWRANK + HC]) < 1.1 * error(inject, cols[:, LOWRANK : LOWRANK + HC]) < 1e-2
    for a, b in zip(first, first_b):
        assert error(b, a.double()) < 5e-3


def test_a_caller_that_keeps_some_rows_gets_the_normed_streams(monkeypatch):
    monkeypatch.setattr(H, "_HC_BLOCK", 1024)
    pair = _pair(True)
    r, y, s = _inputs(4096)
    r, normed = pair[0].combine_norm(r, y, s, pair[1], mix=False)
    assert isinstance(normed, torch.Tensor) and normed.shape == r.shape


@pytest.mark.parametrize("rows", [1, 60, 700, 1535])
def test_a_short_prompt_keeps_its_bits(monkeypatch, rows):
    pair = _pair(True)
    whole, blocks = (_run(monkeypatch, block, pair, rows) for block in (0, 1024))
    for a, b in zip((*whole[0], whole[1], *whole[2]), (*blocks[0], blocks[1], *blocks[2])):
        assert torch.equal(a, b)


@pytest.mark.parametrize("hidden", [512, 2048, 2560])
def test_the_mix_has_the_same_bits_in_wider_tiles(hidden):
    from freetoken.kernel.triton import hc as T

    g = torch.Generator(device="cuda").manual_seed(hidden)
    x, gate = (torch.randn(300, HC * hidden, device="cuda", dtype=BF, generator=g) for _ in range(2))
    narrow = torch.empty(300, hidden, device="cuda", dtype=BF)
    T._hc_gate_mix_kernel[(300, -(-hidden // 512))](x, gate, narrow, HC * hidden, HC * hidden, hidden, HC * hidden, HC, 512, launch_pdl=False)
    assert torch.equal(narrow, T.hc_gate_mix(x, gate, HC))
