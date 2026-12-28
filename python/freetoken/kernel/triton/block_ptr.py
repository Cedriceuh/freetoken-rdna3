"""A tile's addresses and its in-bounds mask, for kernels written with ``tl.make_block_ptr``.

Triton 3.9 removed block pointers. These helpers build what its compiler turned them into: one address per element of the
tile and a mask over the padded shape, so a load takes ``mask=m, other=0.0`` and a store ``mask=m`` where they had
``boundary_check``. Offsets are never negative here, so only the upper bound is checked. The products are 64-bit, as they
were: a row offset times a stride passes 32 bits on long prompts.
"""

import triton
import triton.language as tl


@triton.jit
def block_1d(base, n, stride, off, BLOCK):
    i = off + tl.arange(0, BLOCK)
    return base + i.to(tl.int64) * stride, i < n


@triton.jit
def block_2d(base, n0, n1, stride0, stride1, off0, off1, BLOCK0, BLOCK1):
    i = (off0 + tl.arange(0, BLOCK0))[:, None]
    j = (off1 + tl.arange(0, BLOCK1))[None, :]
    return base + i.to(tl.int64) * stride0 + j.to(tl.int64) * stride1, (i < n0) & (j < n1)
