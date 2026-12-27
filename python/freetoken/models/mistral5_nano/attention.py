"""Mistral 5 Nano SDSA attention layer op (N2.3).

Checkpoint weights (block prefix ``self_attn``): ``wq`` [16*256, 3072], ``wk``/``wv``
[1*256, 3072] (one KV head, replicated across TP ranks), ``o_proj`` [3072, 16*256] and
the per-layer indexer (``q_input_norm`` LayerNorm+bias 3072, ``wq_b`` [4*128, 3072],
``wk`` [128, 3072], ``k_norm`` LayerNorm+bias 128, ``weights_proj`` [4, 3072]). The
stored dense weights are BF16 (with their unused ``qscale_weight`` metadata kept in
the state dict for the later MXFP8 path); the backend owns the KV/indexer cache,
indexer quantization/selection and sparse attention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from freetoken.core import get_global_ctx
from freetoken.distributed.split import attn_local_heads
from freetoken.layers import BaseOP, LinearColParallelMerged, LinearReplicated, LinearRowParallel

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig


@dataclass(frozen=True)
class SDSAIndexerInputs:
    """Per-token indexer projections handed to the SDSA backend for quantization/scoring."""

    q: torch.Tensor  # [T, index_n_heads, index_head_dim] bf16 (pre-quant)
    k: torch.Tensor  # [T, index_head_dim] bf16 (k_norm LayerNorm output)
    w: torch.Tensor  # [T, index_n_heads] fp32 raw weights_proj output


class _IdxLayerNorm(BaseOP):
    """LayerNorm with weight+bias in fp32, cast back to the input dtype (reference order)."""

    def __init__(self, size: int, eps: float = 1e-6) -> None:
        self.eps = eps
        self.weight = torch.empty(size)
        self.bias = torch.empty(size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mean = xf.mean(dim=-1, keepdim=True)
        centered = xf - mean
        var = centered.pow(2).mean(dim=-1, keepdim=True)
        out = centered * torch.rsqrt(var + self.eps) * self.weight.float() + self.bias.float()
        return out.to(x.dtype)


class _SDSAIndexer(BaseOP):
    """SDSA per-layer indexer weights; quantization/scoring live in the backend."""

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = "") -> None:
        args = config.mistral5_args
        self.layer_id = layer_id
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.eps = args.indexer_norm_eps
        hidden = args.hidden_size
        self.q_input_norm = _IdxLayerNorm(hidden, eps=self.eps)
        self.wq_b = LinearReplicated(
            hidden, self.n_heads * self.head_dim, has_bias=False,
            quant_config=None, prefix=f"{prefix}.wq_b",
        )
        self.wq_b.qscale_weight = torch.empty(
            self.n_heads * self.head_dim, hidden // 32, dtype=torch.float32
        )
        self.wk = LinearReplicated(
            hidden, self.head_dim, has_bias=False, quant_config=None, prefix=f"{prefix}.wk"
        )
        self.weights_proj = LinearReplicated(
            hidden, self.n_heads, has_bias=False, quant_config=None, prefix=f"{prefix}.weights_proj"
        )
        self.k_norm = _IdxLayerNorm(self.head_dim, eps=self.eps)

    def forward(self, hidden: torch.Tensor) -> SDSAIndexerInputs:
        t_len = hidden.shape[0]
        q_in = self.q_input_norm.forward(hidden)
        q = self.wq_b.forward(q_in).view(t_len, self.n_heads, self.head_dim)
        k = self.k_norm.forward(self.wk.forward(hidden))
        w = self.weights_proj.forward(hidden).float()
        return SDSAIndexerInputs(q=q, k=k, w=w)


class Mistral5SDSA(BaseOP):
    """Mistral 5 Nano SDSA layer (NoPE MQA 16x256 / 1x256, per-layer DSA indexer)."""

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = ""):
        args = config.mistral5_args
        self.layer_id = layer_id
        self.num_heads = attn_local_heads(config.num_qo_heads)
        self.num_kv_heads = attn_local_heads(config.num_kv_heads, allow_replicate=True)
        self.head_dim = config.head_dim
        self.full_q_dim = config.num_qo_heads * self.head_dim
        self.local_q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        hidden = args.hidden_size
        self.wq = LinearColParallelMerged(
            hidden, [self.full_q_dim], has_bias=False, local_output_sizes=[self.local_q_dim],
            quant_config=None, prefix=f"{prefix}.wq",
        )
        self.wq.qscale_weight = torch.empty(
            self.local_q_dim, hidden // 32, dtype=torch.float32
        )
        self.wk = LinearReplicated(
            hidden, self.kv_dim, has_bias=False, quant_config=None, prefix=f"{prefix}.wk"
        )
        self.wk.qscale_weight = torch.empty(self.kv_dim, hidden // 32, dtype=torch.float32)
        self.wv = LinearReplicated(
            hidden, self.kv_dim, has_bias=False, quant_config=None, prefix=f"{prefix}.wv"
        )
        self.wv.qscale_weight = torch.empty(self.kv_dim, hidden // 32, dtype=torch.float32)
        self.o_proj = LinearRowParallel(
            self.full_q_dim, hidden, has_bias=False, local_input_size=self.local_q_dim,
            quant_config=None, prefix=f"{prefix}.o_proj",
        )
        self.o_proj.qscale_weight = torch.empty(
            hidden, self.local_q_dim // 32, dtype=torch.float32
        )
        self.indexer = _SDSAIndexer(config, layer_id, prefix=f"{prefix}.indexer")

    _merged: torch.Tensor | None = None

    def prepare_fused(self) -> None:
        """One [q | k | v | indexer k | head weights, hidden] weight for the decode GEMV; the five layers become views."""
        layers = [self.wq, self.wk, self.wv, self.indexer.wk, self.indexer.weights_proj]
        from freetoken.kernel.triton.mistral5_fused import merge_rows

        self._merged = merge_rows(layers)

    def _forward_fused(self, hidden: torch.Tensor, batch, backend, copy=None) -> torch.Tensor:
        from freetoken.kernel.triton.mistral5_fused import gemv_rows, layer_norm, weight_of

        idx = self.indexer
        merged = gemv_rows(hidden, self._merged, copy=copy)
        qb = gemv_rows(layer_norm(hidden, idx.q_input_norm.weight, idx.q_input_norm.bias, idx.eps),
                       weight_of(idx.wq_b))
        out = backend.sdsa_decode_fused(merged, qb, self.local_q_dim, idx.k_norm, self.layer_id, batch)
        out = gemv_rows(out.reshape(hidden.shape[0], self.local_q_dim), weight_of(self.o_proj))
        return self.o_proj._comm.all_reduce(out) if self.o_proj._tp_size > 1 else out

    def _prefill_fused(self, hidden: torch.Tensor, batch, backend) -> torch.Tensor:
        """A prompt chunk's: two projections instead of seven, the rest of a row's preparation in one launch."""
        from freetoken.kernel.triton.mistral5_fused import as_bf16, layer_norm, weight_of

        idx = self.indexer
        merged = F.linear(hidden, as_bf16(self._merged))
        qb = F.linear(layer_norm(hidden, idx.q_input_norm.weight, idx.q_input_norm.bias, idx.eps),
                      as_bf16(weight_of(idx.wq_b)))
        out = backend.sdsa_prefill_fused(merged, qb, self.local_q_dim, idx.k_norm, self.layer_id, batch)
        return self.o_proj.forward(out.reshape(hidden.shape[0], self.local_q_dim))

    def forward(
        self,
        hidden: torch.Tensor,
        batch=None,
        kv_only: bool = False,
        copy=None,
    ) -> torch.Tensor | None:
        backend = get_global_ctx().attn_backend
        t_len = hidden.shape[0]
        if kv_only:
            keys = SDSAIndexerInputs(q=None, k=self.indexer.k_norm.forward(self.indexer.wk.forward(hidden)), w=None)
            return backend.sdsa_forward(
                None, self.wk.forward(hidden), self.wv.forward(hidden), keys, self.layer_id, batch, kv_only=True)
        if (self._merged is not None and t_len <= 16 and hidden.dtype is torch.bfloat16
                and hidden.stride(1) == 1 and backend.fused_decode_ok(batch)):
            return self._forward_fused(hidden, batch, backend, copy=copy)
        if self._merged is not None and hidden.dtype is torch.bfloat16 and backend.fused_prefill_ok(batch):
            return self._prefill_fused(hidden, batch, backend)
        q = self.wq.forward(hidden).view(t_len, self.num_heads, self.head_dim)
        k = self.wk.forward(hidden)
        v = self.wv.forward(hidden)
        index = self.indexer.forward(hidden)
        out = backend.sdsa_forward(q, k, v, index, self.layer_id, batch)
        return self.o_proj.forward(out.reshape(t_len, self.local_q_dim))


__all__ = ["Mistral5SDSA", "SDSAIndexerInputs"]
