"""fused_copies writes separate gate / up pieces straight into a bank: the same bytes as the concatenation it replaces."""

import pytest
import torch

from freetoken.layers.quantization.moe.base import fused_copies, fused_piece, run_copies


def _pieces(e, rows_g, rows_u, tail, dtype, suffix=""):
    g = torch.Generator().manual_seed(e * 100 + rows_g)
    make = lambda rows: torch.randint(0, 255, (e, rows, *tail), generator=g).to(dtype)
    return {"gate" + suffix: make(rows_g), "up" + suffix: make(rows_u), "down" + suffix: make(3)}


@pytest.mark.parametrize("e, rows_g, rows_u, tail, dtype, suffix", [
    (1, 6, 6, (8,), torch.uint8, ""),
    (3, 5, 7, (4,), torch.uint8, ""),  # an uneven pair
    (2, 6, 6, (2,), torch.float8_e4m3fn, "_scale"),
    (2, 4, 4, (), torch.float32, "_bias"),
])
def test_same_bytes_as_the_concatenation(e, rows_g, rows_u, tail, dtype, suffix):
    pieces = _pieces(e, rows_g, rows_u, tail, dtype, suffix)
    role = "gate_up" + suffix
    want = torch.zeros((e, rows_g + rows_u, *tail), dtype=dtype)
    want.copy_(fused_piece(pieces, role))
    got = torch.full_like(want.view(torch.uint8) if dtype is torch.float8_e4m3fn else want, 7).view(dtype)
    run_copies(fused_copies(got, pieces, role))
    assert torch.equal(got.view(torch.uint8) if dtype is torch.float8_e4m3fn else got,
                       want.view(torch.uint8) if dtype is torch.float8_e4m3fn else want)


def test_a_piece_already_fused_is_copied_as_it_is():
    fused = torch.arange(2 * 6 * 4, dtype=torch.uint8).view(2, 6, 4)
    got = torch.zeros_like(fused)
    run_copies(fused_copies(got, {"gate_up": fused}, "gate_up"))
    assert torch.equal(got, fused)


def test_a_bank_of_another_dtype_converts_as_the_concatenation_did():
    pieces = {"gate": torch.arange(12, dtype=torch.int16).view(1, 3, 4), "up": -torch.arange(12, dtype=torch.int16).view(1, 3, 4)}
    want = torch.zeros(1, 6, 4, dtype=torch.float32)
    want.copy_(fused_piece(pieces, "gate_up"))
    got = torch.zeros_like(want)
    run_copies(fused_copies(got, pieces, "gate_up"))
    assert torch.equal(got, want)


def test_shapes_that_only_broadcast_go_the_old_way():
    pieces = {"gate": torch.ones(1, 2, 1, dtype=torch.uint8), "up": torch.full((1, 2, 1), 2, dtype=torch.uint8)}
    got = torch.zeros(1, 4, 5, dtype=torch.uint8)  # the last axis broadcasts
    run_copies(fused_copies(got, pieces, "gate_up"))
    assert got[0, :2].eq(1).all() and got[0, 2:].eq(2).all()
