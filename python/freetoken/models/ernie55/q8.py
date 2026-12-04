"""A Q8_0 projection held at the file's size: a memory-bound GEMV for one row, the dense GEMM for a chunk.

The file stores the dense projections in Q8_0. Held as bf16 they are twice the bytes, and a decode step -- one row --
costs the bytes it reads; ``Q8Linear`` keeps the file's values as int8 + fp16 scales (``kernel/triton/ernie_q8``), reads
them with one GEMV launch at one row, and rebuilds the bf16 matrix for a prefill chunk (the same matrix a bf16 copy
would hold, bit for bit, so the chunked path's arithmetic is unchanged).

FREETOKEN_ERNIE_Q8_SPLIT: 0 keeps every such tensor dense in bf16 (and the head in fp32); 1 splits the ones that
were dense; 2 (the default) also replaces the packed projections ``ggml.mul_mat`` reads (their chunked path then becomes a
bf16 GEMM instead of the int8 MMQ).
"""

from __future__ import annotations

import os

import torch

Q8_SPLIT = int(os.environ.get("FREETOKEN_ERNIE_Q8_SPLIT", "2") or 0)
_Q8_0 = 8


class Q8Linear:
    """``x @ W.T`` for a file tensor ``W`` ``[N, K]``: split Q8_0 when the file has it so, a dense matrix otherwise.

    ``groups`` is HCA's grouped ``wo_a``: the call takes ``[T, groups, K]`` and group ``g`` of the output rows reads
    ``x[:, g]``. ``gemv_rows`` is the most rows the GEMV serves (a chunk above it goes through the dense matrix);
    ``None`` is every call, which is the head's case -- its dense form is 1.5 GiB.
    """

    def __init__(self, info, device: torch.device, dtype: torch.dtype = torch.bfloat16, *, groups: int = 1,
                 gemv_rows: int | None = 1, out_dtype: torch.dtype | None = None, split: bool = True) -> None:
        from freetoken.kernel.triton.ernie_q8 import q8_split

        self.k, self.out_features = int(info.ne[0]), int(info.ne[1])
        self.dtype, self.out_dtype = dtype, out_dtype or dtype
        self.groups, self.gemv_rows = groups, gemv_rows
        self.qtype = int(info.ggml_type)
        self.is_split = split and self.qtype == _Q8_0 and len(info.ne) == 2 and self.k % 1024 == 0
        if self.is_split:
            q, d = q8_split(torch.from_numpy(info.data()).view(self.out_features, -1), self.k)
            self.q, self.d = q.to(device), d.to(device)
            self.weight = None
        else:
            from .served import dense_tensor

            self.weight = dense_tensor(info, device, dtype).view(self.out_features, self.k)

    def dense(self) -> torch.Tensor:
        """The matrix ``[N, K]`` in the activation dtype (rebuilt on each call when the tensor is split)."""
        if not self.is_split:
            return self.weight
        from freetoken.kernel.triton.ernie_q8 import q8_dense

        return q8_dense(self.q, self.d, self.dtype)

    def one_row(self, x: torch.Tensor) -> bool:
        """Whether ``x`` takes the GEMV (which reads an fp32 row as its bf16 rounding, so the caller need not cast)."""
        return self.is_split and (self.gemv_rows is None or x.shape[0] <= self.gemv_rows)

    def __call__(self, x: torch.Tensor, *, gate: torch.Tensor | None = None,
                 add: torch.Tensor | None = None) -> torch.Tensor:
        """``x @ W.T``; ``gate`` multiplies ``x`` by ``sigmoid(gate)`` first and ``add`` is added to the result (both in
        the activation dtype) -- folded into the GEMV's launch at one row."""
        tokens = x.shape[0]
        if self.one_row(x):
            from freetoken.kernel.triton.ernie_q8 import q8_gemv

            return q8_gemv(x, self.q, self.d, rows_per_x=self.out_features // self.groups if self.groups > 1 else None,
                           out_dtype=self.out_dtype, gate=gate, add=add,
                           xround=x.dtype == torch.float32 and self.dtype == torch.bfloat16)
        if gate is not None:
            x = (x * torch.sigmoid(gate)).to(self.dtype)
        y = self._dense_call(x, tokens)
        return y if add is None else y + add

    def _dense_call(self, x: torch.Tensor, tokens: int) -> torch.Tensor:
        w = self.dense()
        if self.groups > 1:
            grouped = w.view(self.groups, self.out_features // self.groups, self.k)
            return torch.einsum("tgr,gdr->tgd", x.to(self.dtype), grouped).reshape(tokens, -1).to(self.out_dtype)
        return (x.to(self.dtype) @ w.T).to(self.out_dtype)


class DenseLinear:
    """``x @ W.T`` for a matrix already on the device: the form a caller without the file's tensor uses."""

    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight.contiguous()

    def dense(self) -> torch.Tensor:
        return self.weight

    def one_row(self, x: torch.Tensor) -> bool:
        return False

    def __call__(self, x: torch.Tensor, *, gate: torch.Tensor | None = None,
                 add: torch.Tensor | None = None) -> torch.Tensor:
        if gate is not None:
            x = (x * torch.sigmoid(gate)).to(self.weight.dtype)
        y = x @ self.weight.T
        return y if add is None else y + add


def float_gemv(x: torch.Tensor, weight: torch.Tensor, **kwargs) -> torch.Tensor | None:
    """One row through a float matrix as a GEMV launch, or ``None`` when the split is off or ``x`` has several rows."""
    if not Q8_SPLIT or x.shape[0] != 1:
        return None
    from freetoken.kernel.triton.ernie_q8 import gemv

    return gemv(x, weight, **kwargs)


__all__ = ["DenseLinear", "Q8Linear", "Q8_SPLIT", "float_gemv"]
