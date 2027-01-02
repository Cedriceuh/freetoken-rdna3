"""kernel/ordered_copy.py ManyCopies (ROCm): hundreds of scattered copies in the runtime's batch call leave the bytes of
the source, whatever their sizes, for longer than the ring of signals lasts, and pause while a message is under way."""

from __future__ import annotations

import time

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None, reason="needs a ROCm GPU")


@pytest.fixture
def copies():
    from freetoken.kernel.ordered_copy import ManyCopies, OrderedCopier

    flags = torch.zeros(64, dtype=torch.int64).pin_memory()
    messages = OrderedCopier(flags.data_ptr())
    many = ManyCopies(flags.data_ptr() + 128, flags.data_ptr() + 128, messages)
    if not many.ok:
        pytest.skip("no batch call in this runtime")
    yield many, messages, flags
    torch.cuda.synchronize()
    many.close()
    messages.close()


@pytest.mark.parametrize("size", [4096, 16 << 10, (64 << 10) + 16, 100_000, 812_544, 5 << 20])
def test_scattered_copies_keep_their_bytes(copies, size):
    many, messages, _ = copies
    n = min(600, (160 << 20) // size)
    src = torch.randint(0, 256, (n * size,), dtype=torch.uint8).pin_memory()
    dst = torch.zeros(n * size, dtype=torch.uint8, device="cuda")
    order = torch.randperm(n)
    ticket = many.copy(dst.data_ptr() + torch.arange(n) * size, src.data_ptr() + order * size, torch.full((n,), size))
    many.wait(ticket)
    got = dst.clone()  # a launch behind the wait
    assert torch.equal(got.cpu().view(n, size), src.view(n, size)[order])
    assert messages.engine == 2  # the batch call takes the first engine


def test_mixed_sizes_past_the_ring_of_signals(copies):
    many, _, _ = copies
    sizes = torch.tensor([800_000, 50_000, 4096, 2 << 20, 65_536, 12_000] * 20)
    at = torch.cat((torch.zeros(1, dtype=torch.int64), sizes.cumsum(0)[:-1]))
    total = int(sizes.sum())
    src = torch.randint(0, 256, (total,), dtype=torch.uint8).pin_memory()
    dst = torch.zeros(total, dtype=torch.uint8, device="cuda")
    for _ in range(700):  # 8 groups each: 5,600 signals of 4,096
        ticket = many.copy(at + dst.data_ptr(), at + src.data_ptr(), sizes)
    many.wait(ticket)
    assert torch.equal(dst.clone().cpu(), src)


def test_batches_pause_while_a_message_is_under_way(copies):
    many, messages, flags = copies
    row = torch.zeros(1 << 20, dtype=torch.uint8, device="cuda")
    host = torch.empty(1 << 20, dtype=torch.uint8).pin_memory()
    messages.engine = 2
    messages.copy(torch.tensor([host.data_ptr()]), torch.tensor([row.data_ptr()]), torch.tensor([1 << 20]),
                  to_host=True, first=1, each=True)
    messages.announce(flags.data_ptr() + 8 * 40, 1)  # the other half is there once this flag reads 1
    torch.cuda.synchronize()
    src = torch.ones(32 << 20, dtype=torch.uint8).pin_memory()
    dst = torch.zeros(32 << 20, dtype=torch.uint8, device="cuda")
    ticket = many.copy(torch.tensor([dst.data_ptr()]), torch.tensor([src.data_ptr()]), torch.tensor([32 << 20]))
    time.sleep(0.1)
    assert int(flags[16]) < ticket
    flags[40] = 1
    many.wait(ticket)
    assert bool((dst.clone() == 1).all())
