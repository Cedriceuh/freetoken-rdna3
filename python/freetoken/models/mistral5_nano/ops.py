"""Mistral 5 Nano torch-first block ops (N2.5): wide residual, clamped relu2,
router, dense/shared MLP, latent MoE and shortcut ordering.

The pure-torch formulas mirror ``reference.py`` exactly in their dtype/rounding
boundaries (BF16 streams, fp32 connection logits/sigmoid, fp32 router logits and
weights, dense/shared clamped-relu2 squared in fp32, routed MoE clamped-relu2
rounded to BF16 before squaring inside the N2.4 expert kernel). The ops hold the
checkpoint state-dict names so the family model (N2.6) loads them directly.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Callable

import torch
import torch.nn.functional as F
from freetoken.distributed import DistributedCommunicator, get_tp_info
from freetoken.distributed.split import intermediate_partition, shared_intermediate_partition
from freetoken.layers import (
    BaseOP,
    LinearColParallelMerged,
    LinearReplicated,
    LinearRowParallel,
    OffloadMoELayer,
)

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig


# ---------------------------------------------------------------------------
# Reference-exact torch primitives
# ---------------------------------------------------------------------------

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """RMSNorm: cast x to weight dtype, fp32 variance, weight in fp32, cast back."""
    xw = x.to(weight.dtype).float()
    variance = (xw * xw).mean(dim=-1, keepdim=True)
    out = xw * torch.rsqrt(variance + eps) * weight.float()
    return out.to(weight.dtype)


FAST_DENSE_ENV = "FREETOKEN_MISTRAL_FAST_DENSE"


def fast_dense_enabled() -> bool:
    return os.environ.get(FAST_DENSE_ENV) == "1"


def _gemv_fp32_or_none(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """M==1 fp32-output GEMV reading a BF16 weight once (N6.6); None means use the old fp32 cast."""
    if (x.is_cuda and x.ndim == 2 and x.shape[0] == 1 and x.dtype is torch.bfloat16
            and weight.dtype is torch.bfloat16 and weight.stride(1) == 1):
        from freetoken.kernel.triton.dense_gemv import gemv_bf16, gemv_config

        cfg = gemv_config(weight)
        if cfg is not None:
            return gemv_bf16(x, weight, cfg, out_dtype=torch.float32)
    return None


def linear_bf16(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Dense linear from stored BF16 weights: fp32 accumulate, BF16 output.

    With ``FREETOKEN_MISTRAL_FAST_DENSE=1``: BF16 GEMV/GEMM on the stored BF16 weight
    (fp32 accumulation, no per-call fp32 weight copy); default keeps the exact old path.
    """
    if fast_dense_enabled() and x.is_cuda and x.dtype is torch.bfloat16 and weight.dtype is torch.bfloat16:
        if x.ndim == 2 and 1 <= x.shape[0] <= 8 and weight.stride(1) == 1:
            from freetoken.kernel.triton.dense_gemv import gemv_bf16, gemv_config

            cfg = gemv_config(weight)
            if cfg is not None:
                return gemv_bf16(x, weight, cfg, out_dtype=torch.bfloat16)
        return F.linear(x, weight)
    return F.linear(x.float(), weight.float()).to(x.dtype)


def linear_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Dense linear with fp32 output from stored BF16 weights (router/head)."""
    if fast_dense_enabled():
        out = _gemv_fp32_or_none(x, weight)
        if out is not None:
            return out
    return F.linear(x.float(), weight.float())


def clamped_relu2(
    x: torch.Tensor, clamp_scale: float = 16.0, *, round_before_square: bool = False
) -> torch.Tensor:
    """``relu(clamp_scale * tanh(x.float()/clamp_scale))^2`` cast to x.dtype.

    ``round_before_square`` selects the MoE Triton-fallback rounding variant
    (BF16 cast before relu/square); dense/shared use the fp32 kernel variant.
    """
    c = clamp_scale * torch.tanh(x.float() / clamp_scale)
    if round_before_square:
        xd = x.dtype
        c = c.to(xd)
        return torch.relu(c).square().to(xd)
    return torch.relu(c).square().to(x.dtype)


def wide_residual_read(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    n_streams = read_logit.shape[0]
    residuals = streams.unflatten(-1, (n_streams, -1))
    factors = torch.sigmoid(read_logit.float()).to(streams.dtype).float()
    mix = torch.zeros(
        residuals.shape[:-2] + (residuals.shape[-1],), dtype=torch.float32, device=streams.device
    )
    for s in range(n_streams):
        mix = mix + factors[s] * residuals[..., s, :].float()
    return rms_norm(mix.to(norm_weight.dtype), norm_weight, eps)


def wide_residual_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float = 0.1,
) -> torch.Tensor:
    n_streams = write_logit.shape[0]
    residuals = streams.unflatten(-1, (n_streams, -1))
    write = 2.0 * torch.sigmoid(write_logit.float())
    retention = 1.0 - max_forget * torch.sigmoid(-retention_logit.float())
    view = (1,) * (residuals.ndim - 2) + (n_streams, 1)
    new = (
        residuals.float() * retention.to(torch.float32).view(view)
        + update.float().unsqueeze(-2) * write.view(view)
    )
    return new.to(streams.dtype).flatten(-2)


def lm_head_logits_fp32(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Untied final head with fp32 logits (``unemb_logits_in_fp32``)."""
    return linear_fp32(hidden, weight)


# ---------------------------------------------------------------------------
# BaseOP components (state keys = checkpoint-mapped names)
# ---------------------------------------------------------------------------

class Mistral5RMSNorm(BaseOP):
    """RMSNorm weight holder (state key ``*.weight``) with reference torch math."""

    def __init__(self, size: int, eps: float = 1e-5) -> None:
        self.weight = torch.empty(size)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps)


class WideResidualConnection(BaseOP):
    """One wide-residual connection (3 streams): ``read_logit/write_logit/retention_logit`` fp32."""

    def __init__(self, num_streams: int = 3, max_forget: float = 0.1) -> None:
        self.read_logit = torch.empty(num_streams, dtype=torch.float32)
        self.write_logit = torch.empty(num_streams, dtype=torch.float32)
        self.retention_logit = torch.empty(num_streams, dtype=torch.float32)
        self.num_streams = num_streams
        self.max_forget = max_forget

    def read(self, streams: torch.Tensor, norm_weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        return wide_residual_read(streams, self.read_logit, norm_weight, eps)

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        return wide_residual_write(
            streams, update, self.write_logit, self.retention_logit, self.max_forget
        )


class WideResidualReader(BaseOP):
    """Read-only shortcut port (``shortcut_wide_residual.read_logit``)."""

    def __init__(self, num_streams: int = 3) -> None:
        self.read_logit = torch.empty(num_streams, dtype=torch.float32)

    def read(self, streams: torch.Tensor, norm_weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        return wide_residual_read(streams, self.read_logit, norm_weight, eps)


class WideResidualReadout(BaseOP):
    """Final stream mix readout (``wide_residual_readout.read_logit``)."""

    def __init__(self, num_streams: int = 3) -> None:
        self.read_logit = torch.empty(num_streams, dtype=torch.float32)

    def read_normed(self, streams: torch.Tensor, norm_weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        return wide_residual_read(streams, self.read_logit, norm_weight, eps)


class Mistral5DenseMLP(BaseOP):
    """Non-gated clamped-relu2 dense/shared MLP (``w1`` -> clamped_relu2 -> ``w2``)."""

    def __init__(
        self,
        config: "ModelConfig",
        *,
        intermediate_size: int | None = None,
        shared_split: bool = False,
        prefix: str = "",
    ) -> None:
        args = config.mistral5_args
        hidden = args.hidden_size
        inter = args.intermediate_size if intermediate_size is None else intermediate_size
        self.clamp_scale = float(args.activation_tanh_clamp_scale)
        tp = get_tp_info()
        # Column-parallel w1 (rows = intermediate slice) and row-parallel w2 (columns =
        # intermediate slice); TP=1 keeps the exact full shapes and math below. The split
        # follows weight.py: shared experts use shared_intermediate_partition, dense FFN
        # uses intermediate_partition (both even, or FREETOKEN_TP_SPLIT[_DENSE]).
        split = shared_intermediate_partition if shared_split else intermediate_partition
        _, local_inter = split(inter, rank=tp.rank, world_size=tp.size)
        self.w1 = LinearColParallelMerged(
            hidden, [inter], has_bias=False, local_output_sizes=[local_inter],
            quant_config=None, prefix=f"{prefix}.w1",
        )
        self.w2 = LinearRowParallel(
            inter, hidden, has_bias=False, local_input_size=local_inter, quant_config=None,
            prefix=f"{prefix}.w2",
        )
        self.w1.qscale_weight = torch.empty(local_inter, hidden // 32, dtype=torch.float32)
        self.w2.qscale_weight = torch.empty(hidden, local_inter // 32, dtype=torch.float32)
        self._comm = DistributedCommunicator()
        self._tp_size = get_tp_info().size

    def forward(
        self,
        x: torch.Tensor,
        *,
        mxfp8: bool = False,
        round_before_square: bool = False,
    ) -> torch.Tensor:
        if self._tp_size > 1:
            if mxfp8:
                raise NotImplementedError("Mistral5DenseMLP MXFP8 path is TP=1 only for now")
            h = linear_bf16(x, self.w1.weight)
            h = clamped_relu2(h, self.clamp_scale, round_before_square=round_before_square)
            y = linear_fp32(h, self.w2.weight)
            y = self._comm.all_reduce(y)
            return y.to(x.dtype)
        if mxfp8:
            from .reference import linear_mxfp8

            h = linear_mxfp8(x, self.w1.weight, self.w1.qscale_weight)
        else:
            h = linear_bf16(x, self.w1.weight)
        h = clamped_relu2(h, self.clamp_scale, round_before_square=round_before_square)
        if mxfp8:
            from .reference import linear_mxfp8

            return linear_mxfp8(h, self.w2.weight, self.w2.qscale_weight)
        return linear_bf16(h, self.w2.weight)


class Mistral5Router(BaseOP):
    """FP32 gate router: sigmoid, bias in score space (selection only), top-k ties lower
    expert id, unbiased selected sigmoid scores renormalized x routed_scale."""

    def __init__(self, config: "ModelConfig", *, prefix: str = "") -> None:
        args = config.mistral5_args
        hidden = args.hidden_size
        self.num_experts = args.num_experts
        self.top_k = args.num_experts_per_tok
        self.routed_scale = float(args.routed_scaling_factor)
        self.bias_space = str(args.router_bias_space)
        self.gate = LinearReplicated(
            hidden, self.num_experts, has_bias=False, quant_config=None,
            prefix=f"{prefix}.gate",
        )
        self.router_biases = torch.empty(self.num_experts, dtype=torch.float32)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return linear_fp32(x, self.gate.weight)

    def route_from_logits(
        self, logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = logits.float()
        scores = torch.sigmoid(logits)
        if self.bias_space == "score":
            keys = scores + self.router_biases.float()
        elif self.bias_space == "logit":
            keys = logits + self.router_biases.float()
        else:
            raise ValueError(f"unknown router bias space {self.bias_space!r}")
        # Stable descending sort preserves the lower expert id on equal keys.
        ids = torch.argsort(-keys, dim=-1, stable=True)[..., : self.top_k]
        weights = scores.gather(-1, ids)
        weights = weights / weights.sum(dim=-1, keepdim=True) * self.routed_scale
        return logits, weights.to(torch.float32), ids.to(torch.int64)

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.route_from_logits(self.logits(x))


class Mistral5RoutedExperts(OffloadMoELayer):
    """Offload-cache layer for the routed latent MXFP4 experts (bank slot = MoE index).

    The expert input is the 768-wide routed latent (not the block hidden); the
    kernel layout and expert-bank schema follow that width.
    """

    def __init__(self, config: "ModelConfig", layer_id: int, *, prefix: str = "") -> None:
        args = config.mistral5_args
        super().__init__(
            layer_id=layer_id,
            num_experts=args.num_experts,
            top_k=args.num_experts_per_tok,
            hidden_size=args.moe_latent_size,
            intermediate_size=args.moe_intermediate_size,
            renormalize=True,
            activation="clamped_relu2",
            limit=float(args.activation_tanh_clamp_scale),
            strategy=getattr(config, "moe_strategy", "offload"),
            decode_target=getattr(config, "decode_target", "gpu"),
            quant_config=getattr(config, "quant", None),
            prefix=prefix,
        )


class Mistral5MoE(Mistral5Router):
    """Latent shortcut MoE block weights and torch-first forward.

    Routed branch reads the pre-mixer shortcut port (``read_routed``) into the gate
    and latent down projection, runs the N2.4 MXFP4 expert bank (or a test
    ``experts_fn``), applies latent RMSNorm and up projection. Shared branch is the
    non-gated full-width MLP on the post-mixer FFN input.
    """

    def __init__(self, config: "ModelConfig", layer_id: int, *, prefix: str = "", shortcut_reader: bool = True) -> None:
        super().__init__(config, prefix=prefix)
        args = config.mistral5_args
        hidden = args.hidden_size
        latent = args.moe_latent_size
        self.layer_id = layer_id
        eps = float(config.rms_norm_eps)
        self.eps = eps
        self.max_forget = float(args.wide_residual_max_forget)
        self.clamp_scale = float(args.activation_tanh_clamp_scale)
        if shortcut_reader:
            self.shortcut_wide_residual = WideResidualReader(args.num_residual_streams)
        self.shortcut_norm = Mistral5RMSNorm(hidden, eps=eps)
        self.routed_expert_down_proj = LinearReplicated(
            hidden, latent, has_bias=False, quant_config=None,
            prefix=f"{prefix}.routed_expert_down_proj",
        )
        self.routed_expert_norm = Mistral5RMSNorm(latent, eps=eps)
        self.routed_expert_up_proj = LinearReplicated(
            latent, hidden, has_bias=False, quant_config=None,
            prefix=f"{prefix}.routed_expert_up_proj",
        )
        self.shared_experts = Mistral5DenseMLP(
            config, intermediate_size=args.moe_intermediate_size, shared_split=True,
            prefix=f"{prefix}.shared_experts",
        )
        # The engine's offload expert cache attaches to an OffloadMoELayer child when the
        # checkpoint's QuantConfig is present (tests without one use expert_bank/experts_fn).
        self.experts = None
        if getattr(config, "quant", None) is not None:
            from freetoken.moe import is_offload_moe_strategy

            if is_offload_moe_strategy(getattr(config, "moe_strategy", "offload")):
                self.experts = Mistral5RoutedExperts(
                    config, args.moe_bank_index(layer_id),
                    prefix=f"{prefix}.experts",
                )

    def read_routed(self, streams: torch.Tensor, eps: float | None = None) -> torch.Tensor:
        return self.shortcut_wide_residual.read(
            streams, self.shortcut_norm.weight, self.eps if eps is None else eps
        )

    def forward(
        self,
        routed_normed: torch.Tensor,
        ffn_input: torch.Tensor,
        *,
        expert_bank: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        experts_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        is_prefill: bool = False,
        mxfp8_shared: bool = False,
        clamp_scale: float | None = None,
        comm=None,
    ) -> dict[str, Any]:
        clamp = self.clamp_scale if clamp_scale is None else clamp_scale
        logits, weights, ids = self.route(routed_normed)
        latent = linear_bf16(routed_normed, self.routed_expert_down_proj.weight)
        if experts_fn is not None:
            combined = experts_fn(latent, ids, weights)
        elif expert_bank is not None:
            from freetoken.moe.fused_mistral_fp4 import (
                routed_experts_mistral_fp4,
                routed_experts_mistral_fp4_prefill,
            )

            fn = routed_experts_mistral_fp4_prefill if is_prefill else routed_experts_mistral_fp4
            combined = fn(
                latent, ids.to(torch.int32).contiguous(), weights.contiguous(),
                *expert_bank, clamp_scale=clamp, comm=comm,
            )
        elif self.experts is not None and self.experts.offload_cache is not None:
            combined = self.experts.routed_forward(
                latent, weights.contiguous(), ids.to(torch.int32).contiguous()
            )
        else:
            raise ValueError("Mistral5MoE.forward needs expert_bank, experts_fn or an attached offload cache")
        combined_bf = combined.to(torch.bfloat16)
        normed = self.routed_expert_norm.forward(combined_bf)
        routed_out = linear_bf16(normed, self.routed_expert_up_proj.weight)
        shared = self.shared_experts.forward(ffn_input, mxfp8=mxfp8_shared)
        update = routed_out + shared
        return {
            "routed_output": routed_out,
            "shared_output": shared,
            "update": update,
            "router_logits": logits,
            "topk_ids": ids,
            "topk_weights": weights,
            "combined_latent": combined_bf,
            "up_input": normed,
        }


# ---------------------------------------------------------------------------
# Shortcut block wiring (the exact model.py block order)
# ---------------------------------------------------------------------------

def _read_ffn_input(
    ffn_conn: WideResidualConnection,
    streams_after_mixer: torch.Tensor,
    ffn_norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return ffn_conn.read(streams_after_mixer, ffn_norm_weight, eps)


def shortcut_moe_block(
    streams: torch.Tensor,
    mixer_update: torch.Tensor,
    *,
    attention_wide_residual: WideResidualConnection,
    ffn_wide_residual: WideResidualConnection,
    ffn_norm_weight: torch.Tensor,
    moe: Mistral5MoE,
    eps: float = 1e-5,
    expert_bank: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    experts_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    is_prefill: bool = False,
    mxfp8_shared: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """One shortcut-MoE block: routed reads pre-mixer streams, shared post-mixer streams."""
    routed_normed = moe.read_routed(streams, eps)
    streams_after_mixer = attention_wide_residual.write(streams, mixer_update)
    ffn_input = _read_ffn_input(ffn_wide_residual, streams_after_mixer, ffn_norm_weight, eps)
    res = moe.forward(
        routed_normed, ffn_input,
        expert_bank=expert_bank, experts_fn=experts_fn, is_prefill=is_prefill,
        mxfp8_shared=mxfp8_shared,
    )
    out = ffn_wide_residual.write(streams_after_mixer, res["update"])
    return out, res


def dense_ffn_block(
    streams: torch.Tensor,
    mixer_update: torch.Tensor,
    *,
    attention_wide_residual: WideResidualConnection,
    ffn_wide_residual: WideResidualConnection,
    ffn_norm_weight: torch.Tensor,
    dense_mlp: Mistral5DenseMLP,
    eps: float = 1e-5,
    mxfp8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    streams_after_mixer = attention_wide_residual.write(streams, mixer_update)
    ffn_input = _read_ffn_input(ffn_wide_residual, streams_after_mixer, ffn_norm_weight, eps)
    update = dense_mlp.forward(ffn_input, mxfp8=mxfp8)
    out = ffn_wide_residual.write(streams_after_mixer, update)
    return out, update


class Mistral5FP32Head(BaseOP):
    """Untied final projection with fp32 logits (``unemb_logits_in_fp32``)."""

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        self.weight = torch.empty(vocab_size, hidden_size)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return lm_head_logits_fp32(hidden, self.weight)


__all__ = [
    "rms_norm",
    "linear_bf16",
    "clamped_relu2",
    "wide_residual_read",
    "wide_residual_write",
    "lm_head_logits_fp32",
    "Mistral5RMSNorm",
    "WideResidualConnection",
    "WideResidualReader",
    "WideResidualReadout",
    "Mistral5DenseMLP",
    "Mistral5Router",
    "Mistral5MoE",
    "Mistral5RoutedExperts",
    "shortcut_moe_block",
    "dense_ffn_block",
    "Mistral5FP32Head",
]
