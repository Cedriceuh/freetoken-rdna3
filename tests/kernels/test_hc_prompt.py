"""FREETOKEN_HC_PROMPT: a prompt's hyper-connection gates made and used in one kernel, against the kernels it replaces."""
import pytest
import torch
import torch.nn.functional as F

from freetoken.kernel import hc_prompt
from freetoken.kernel.packed_gemm import pack
from freetoken.kernel.triton.hc import hc_gate_mix, hc_silu

pytestmark = pytest.mark.skipif(not hc_prompt.available(), reason="gfx11's matrix cores")
BF = torch.bfloat16


@pytest.mark.parametrize("rows,hidden,lowrank", [(1, 2048, 256), (15, 64, 32), (517, 2048, 256), (1024, 2048, 320), (2048, 2048, 256)])
def test_mix_is_as_close_as_the_separate_kernels(rows, hidden, lowrank):
    torch.manual_seed(rows)
    x = torch.randn(rows, lowrank + 16, device="cuda", dtype=BF) * 2
    up = torch.randn(4 * hidden, lowrank, device="cuda", dtype=BF) * 0.2
    rn = torch.randn(rows + 3, 4 * hidden, device="cuda", dtype=BF)[3:]
    lora = x[:, :lowrank]
    assert hc_prompt.takes(lora, rn, 4) and not hc_prompt.takes(lora, rn, 2)
    out = torch.full((rows + 2, hidden), 7.0, device="cuda", dtype=BF)
    hc_prompt.mix(lora, pack(up), rn, out=out[1:-1])
    before = hc_gate_mix(rn, F.linear(hc_silu(lora, 4), up), 4)
    exact = (torch.sigmoid(F.silu(lora.double() / 4) @ up.double().T).view(rows, 4, hidden) * rn.double().view(rows, 4, hidden)).mean(1)
    error = lambda y: ((y.double() - exact).norm() / exact.norm()).item()  # noqa: E731
    assert error(out[1:-1]) <= 1.05 * error(before) < 0.01
    assert (out[0] == 7).all() and (out[-1] == 7).all()  # nothing past the rows asked for


@pytest.mark.parametrize("n,k", [(8192, 256), (128, 48)])
def test_weight_has_the_bits_of_the_dequantized_one(n, k, monkeypatch):
    from types import SimpleNamespace

    from freetoken.layers.quantization.int8_weight_only import Int8WeightOnlyLinearMethod, quantize_rows
    from freetoken.layers.quantization.linear.unquantized import UnquantizedLinearMethod

    monkeypatch.setattr(hc_prompt, "ENABLED", True)
    w = torch.randn(n, k, device="cuda", dtype=BF)
    q, scale = quantize_rows(w)
    method = Int8WeightOnlyLinearMethod()
    op = SimpleNamespace(weight=q, weight_scale=scale, bias=None, quant_method=method)
    assert torch.equal(hc_prompt.weight(op), pack(method.dense(op, BF)))
    plain = UnquantizedLinearMethod.__new__(UnquantizedLinearMethod)
    assert torch.equal(hc_prompt.weight(SimpleNamespace(weight=w, bias=None, quant_method=plain)), pack(w))
    monkeypatch.setattr(hc_prompt, "ENABLED", False)
    assert hc_prompt.weight(op) is None
