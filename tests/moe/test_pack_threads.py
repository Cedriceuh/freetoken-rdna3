"""The copies of an expert load made by other threads (moe/expert_banks.py), and the packs written as copies."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch

from freetoken.layers.quantization.moe.base import BankSpec, run_copies
from freetoken.layers.quantization.moe.exl3 import TritonExl3MoEKernel
from freetoken.layers.quantization.moe.mxfp4 import TritonMistralMxfp4MoEKernel
from freetoken.moe import expert_banks

LAYERS, EXPERTS, ROWS = 3, 50, 16


class _Method:
    """Experts of one role, packed by a copy; ``listed``: a pack that can be listed as copies."""

    kind = expert_banks.QuantKind.NVFP4
    cfg = SimpleNamespace(num_experts=EXPERTS)

    def __init__(self, listed=True):
        self.kernel, self.listed, self.packed = SimpleNamespace(name="triton"), listed, 0

    def layout(self):
        return {"w": BankSpec((ROWS, 8), torch.float32)}

    def copies(self, piece, out):
        return [(out["w"], piece["w"])] if self.listed else None

    def pack(self, piece, out):
        self.packed += 1
        out["w"].copy_(piece["w"])
        return {}


def _pieces(skip=None, bad=None):
    for layer in range(LAYERS):
        for e in range(EXPERTS):
            if (layer, e) != skip:
                yield layer, e, e + 1, {"w": torch.full((1, ROWS, 9 if (layer, e) == bad else 8), float(layer * EXPERTS + e))}


def _build(method, pieces):
    return expert_banks.build_expert_banks(method, LAYERS, pieces, device=torch.device("cpu"))


@pytest.fixture(autouse=True)
def _small_turns(monkeypatch):
    monkeypatch.setattr(expert_banks._Copiers, "_BYTES", 7 * ROWS * 8 * 4)


@pytest.mark.parametrize("threads, listed, inline", [("4", True, 0), ("0", True, LAYERS * EXPERTS), ("4", False, LAYERS * EXPERTS)])
def test_every_row_lands_in_its_place(monkeypatch, threads, listed, inline):
    monkeypatch.setenv("FREETOKEN_PACK_THREADS", threads)
    before, method = torch.get_num_threads(), _Method(listed)
    banks = _build(method, _pieces())
    for layer, bank in enumerate(banks.sources["w"]):
        assert torch.equal(bank[:, 0, 0], torch.arange(EXPERTS) + float(layer * EXPERTS)) and bool((bank == bank[:, :1, :1]).all())
    assert method.packed == inline
    assert torch.get_num_threads() == before


def test_a_copy_that_fails_stops_the_load():
    with pytest.raises(RuntimeError, match="size"):
        _build(_Method(), _pieces(bad=(1, 7)))


def test_a_missing_expert_is_still_seen():
    with pytest.raises(ValueError, match="1 .layer, expert. rows missing"):
        _build(_Method(), _pieces(skip=(1, 7)))


def test_a_layer_is_counted_once_its_rows_are_written():
    seen, bank = {}, torch.full((LAYERS * EXPERTS, ROWS, 8), -1.0)
    names = set()

    def done(layer, count):
        names.add(threading.current_thread().name.split("_")[0])
        seen[layer] = seen.get(layer, 0) + count
        rows = bank[layer * EXPERTS : (layer + 1) * EXPERTS, 0, 0]
        assert int((rows >= 0).sum()) >= seen[layer]

    copiers = expert_banks._Copiers(done, 1)
    for layer, e0, e1, piece in _pieces():
        copiers.put(layer, e1 - e0, [(bank[layer * EXPERTS + e0 : layer * EXPERTS + e1], piece["w"])], ROWS * 8 * 4)
    copiers.finish()
    assert seen == {layer: EXPERTS for layer in range(LAYERS)} and names == {"expert-copy"}


def _rows(spec, n):
    return {role: torch.zeros((n, *s.shape), dtype=s.dtype) for role, s in spec.items()}


def _codes(shape, dtype, gen):
    return torch.randint(0, 100, shape, generator=gen).to(dtype)


def test_the_exl3_copies_are_its_pack():
    gen, kernel = torch.Generator().manual_seed(0), TritonExl3MoEKernel()
    full, lo, i, h, bits = 512, 128, 256, 384, 4
    cfg = SimpleNamespace(local_intermediate_range=(lo, i), local_intermediate=i, hidden=h,
                          scheme=SimpleNamespace(bits=bits))
    piece = {}
    for role, rows, cols in (("gate", h, full), ("up", h, full), ("down", full, h)):
        piece[role + "_trellis"] = _codes((2, rows // 16, cols // 16, 16 * bits), torch.int16, gen)
        piece[role + "_suh"], piece[role + "_svh"] = _codes((2, rows), torch.float16, gen), _codes((2, cols), torch.float16, gen)
    out = {"gate_up": torch.zeros((2, h // 16, 2 * i // 16, 16 * bits), dtype=torch.int16), "gate_up_suh": torch.zeros((2, 2, h), dtype=torch.float16),
           "gate_up_svh": torch.zeros((2, 2 * i), dtype=torch.float16), "down": torch.zeros((2, i // 16, h // 16, 16 * bits), dtype=torch.int16),
           "down_suh": torch.zeros((2, i), dtype=torch.float16), "down_svh": torch.zeros((2, h), dtype=torch.float16)}
    run_copies(kernel.copies(piece, cfg, out))
    t, c = slice(lo // 16, (lo + i) // 16), slice(lo, lo + i)
    assert torch.equal(out["gate_up"], torch.cat([piece["gate_trellis"][:, :, t], piece["up_trellis"][:, :, t]], dim=2))
    assert torch.equal(out["gate_up_suh"], torch.stack([piece["gate_suh"], piece["up_suh"]], dim=1))
    assert torch.equal(out["gate_up_svh"], torch.cat([piece["gate_svh"][:, c], piece["up_svh"][:, c]], dim=1))
    assert torch.equal(out["down"], piece["down_trellis"][:, t])
    assert torch.equal(out["down_suh"], piece["down_suh"][:, c]) and torch.equal(out["down_svh"], piece["down_svh"])


def test_the_mistral_copies_are_its_pack():
    gen, kernel = torch.Generator().manual_seed(0), TritonMistralMxfp4MoEKernel()
    full, lo, i, h = 512, 128, 256, 384
    cfg = SimpleNamespace(local_intermediate_range=(lo, i), local_intermediate=i, hidden=h)
    piece = {"w1": _codes((2, full, h // 2), torch.uint8, gen), "w1_scale": _codes((2, full, h // 32), torch.uint8, gen),
             "w2": _codes((2, h, full // 2), torch.uint8, gen), "w2_scale": _codes((2, h, full // 32), torch.uint8, gen)}
    out = _rows(kernel.layout(cfg), 2)
    run_copies(kernel.copies(piece, cfg, out))
    assert torch.equal(out["w1"], piece["w1"][:, lo : lo + i]) and torch.equal(out["w1_scale"], piece["w1_scale"][:, lo : lo + i])
    assert torch.equal(out["w2"], piece["w2"][:, :, lo // 2 : (lo + i) // 2])
    assert torch.equal(out["w2_scale"], piece["w2_scale"][:, :, lo // 32 : (lo + i) // 32])
