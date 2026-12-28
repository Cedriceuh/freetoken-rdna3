"""Triton 3.9 has no block pointers: a kernel written with one fails at its first launch, on a GPU only. Upstream's kernels
still arrive with them; ``kernel/triton/block_ptr.py`` is what they become here."""

from pathlib import Path

import freetoken


def test_kernels_use_no_block_pointer():
    files = Path(freetoken.__file__).parent.rglob("*.py")
    assert [str(f) for f in files if "tl.make_block_ptr(" in f.read_text()] == []
