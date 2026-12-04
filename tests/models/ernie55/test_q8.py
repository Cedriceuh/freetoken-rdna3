"""ERNIE 5.5 Flash: the Q8_0 projections kept at the file's size (``models/ernie55/q8.py``), on CPU.

The split is a re-layout of the file's bytes, so the test is that it loses nothing: ``q8_split`` 's ``(q, d)`` rebuild
the matrix the GGUF dequantizer gives, and ``Q8Linear``'s chunked path -- the dense matrix, here the unsplit one, which
needs no GPU -- is ``x @ W.T``, grouped or not. The one-row GEMV is a Triton kernel and has its GPU check.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from freetoken.third_party.gguf import quants
from freetoken.third_party.gguf.constants import GGMLQuantizationType

Q8_0 = int(GGMLQuantizationType.Q8_0)
N, K = 16, 1024


def q8_info(n: int = N, k: int = K, seed: int = 0):
    """A synthetic Q8_0 tensor ``[n, k]`` as the reader exposes it: packed blocks of an fp16 scale and 32 int8."""
    gen = np.random.default_rng(seed)
    blocks = np.zeros((n, k // 32, 34), dtype=np.uint8)
    blocks[..., :2] = gen.uniform(0.001, 0.02, (n, k // 32)).astype(np.float16).view(np.uint8).reshape(n, k // 32, 2)
    blocks[..., 2:] = gen.integers(-127, 128, (n, k // 32, 32), dtype=np.int8).view(np.uint8)
    packed = blocks.reshape(n, -1)
    return SimpleNamespace(ne=(k, n), ggml_type=Q8_0, data=lambda: packed)


def reference(info) -> torch.Tensor:
    return torch.from_numpy(quants.dequantize(info.data(), info.ggml_type)).view(*reversed(info.ne)).float()


def test_the_split_rebuilds_the_dequantized_matrix():
    pytest.importorskip("triton")
    from freetoken.kernel.triton.ernie_q8 import q8_split

    info = q8_info()
    q, d = q8_split(torch.from_numpy(info.data()).view(N, -1), K)
    assert q.dtype == torch.int8 and q.shape == (N, K) and d.dtype == torch.float16 and d.shape == (N, K // 32)
    rebuilt = q.float().view(N, K // 32, 32) * d.float().view(N, K // 32, 1)
    assert torch.equal(rebuilt.view(N, K), reference(info))


def test_the_dense_path_is_the_matrix_product():
    from freetoken.models.ernie55.q8 import Q8Linear

    info = q8_info(seed=1)
    linear = Q8Linear(info, torch.device("cpu"), torch.float32, split=False)
    assert not linear.is_split and torch.equal(linear.dense(), reference(info))
    x = torch.randn(3, K, generator=torch.Generator().manual_seed(2))
    assert torch.equal(linear(x), x @ reference(info).T)


def test_the_grouped_dense_path_reads_one_input_group_an_output_group():
    from freetoken.models.ernie55.q8 import Q8Linear

    info = q8_info(seed=3)
    groups = 4
    linear = Q8Linear(info, torch.device("cpu"), torch.float32, groups=groups, split=False)
    x = torch.randn(2, groups, K, generator=torch.Generator().manual_seed(4))
    want = torch.einsum("tgr,gdr->tgd", x, reference(info).view(groups, N // groups, K)).reshape(2, N)
    assert torch.equal(linear(x), want)


def test_a_width_the_gemv_has_no_tile_for_stays_dense():
    from freetoken.models.ernie55.q8 import Q8Linear

    assert not Q8Linear(q8_info(k=96, seed=5), torch.device("cpu"), torch.float32).is_split


def test_the_float_gemv_declines_a_chunk():
    from freetoken.models.ernie55.q8 import DenseLinear, float_gemv

    weight = torch.randn(8, 64, generator=torch.Generator().manual_seed(6))
    x = torch.randn(3, 64, generator=torch.Generator().manual_seed(7))
    assert float_gemv(x, weight) is None  # several rows: the caller's GEMM
    assert torch.equal(DenseLinear(weight)(x), x @ weight.T)
