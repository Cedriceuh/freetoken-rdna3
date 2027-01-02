"""MXFP4 experts: the standard OCP form (DeepSeek-V4) and the gpt-oss variant with biases."""

from __future__ import annotations

import math

import torch

from ..registry import LayerKind, register_method
from ..scheme import MX_GROUP as GROUP, QuantKind
from .base import BankSpec, ExpertView, fused_piece, is_resident, limit_or_inf, MoEConfig, MoEKernel, MoEMethod, run_copies
from .shard import COLS, GATE_UP_ROWS, ONCE, ROWS, IntermediateAxis

E8M0 = torch.float8_e8m0fnu


class TritonMxfp4MoEKernel(MoEKernel):
    """Standard OCP MXFP4 experts (DeepSeek-V4 / V4.1 ds_fp4): e2m1 pairs + e8m0 scales, no bias;
    W4A8 with the fp8 activation round-trips at the checkpoint's block."""

    name = "triton"
    cpu_format = "ds_fp4"
    supports_inactive_slots = True
    shards = True

    def unusable_reason(self, cfg: MoEConfig) -> str | None:
        if cfg.interleaved:
            return "standard MXFP4 kernel reads the concatenated gate|up row order"
        if cfg.activation not in ("swiglu_clamp", "silu"):
            return f"standard MXFP4 kernel is gated SwiGLU only, got {cfg.activation!r}"
        if (cfg.alpha, cfg.beta) != (1.0, 0.0):
            return "standard MXFP4 kernel has no alpha / beta in its swiglu"
        if cfg.act_block is None:
            return "W4A8 ds_fp4 experts need the fp8 activation quant block"
        return self._common_reject(cfg, tp_ok=False, cpu_ok=True, plain_silu_only=False)

    def cpu_options(self, cfg: MoEConfig) -> dict[str, int]:
        return {"act_block": int(cfg.act_block)}

    def shard_alignment(self, cfg: MoEConfig) -> int:
        from freetoken.moe.fused_ds_fp4 import DECODE_BLOCK_KB

        # whole decode K tiles, and the down GEMM's act_block activation quant runs along I: an edge inside one changes the numerics
        return math.lcm(2 * DECODE_BLOCK_KB, int(cfg.act_block or 1))

    def bank_axes(self, cfg: MoEConfig) -> dict[str, IntermediateAxis]:
        return {"gate_up": GATE_UP_ROWS, "gate_up_scale": GATE_UP_ROWS, "down": COLS, "down_scale": COLS}

    def layout(self, cfg: MoEConfig) -> dict[str, BankSpec]:
        i, h = cfg.local_intermediate, cfg.hidden
        return {
            "gate_up": BankSpec((2 * i, h // 2), torch.uint8),
            "gate_up_scale": BankSpec((2 * i, h // GROUP), E8M0),
            "down": BankSpec((h, i // 2), torch.uint8),
            "down_scale": BankSpec((h, i // GROUP), E8M0),
        }

    def pack(self, pieces, cfg: MoEConfig, out):
        out["gate_up"].copy_(fused_piece(pieces, "gate_up").view(torch.uint8))
        out["gate_up_scale"].copy_(fused_piece(pieces, "gate_up_scale").view(E8M0))
        out["down"].copy_(pieces["down"].view(torch.uint8))
        out["down_scale"].copy_(pieces["down_scale"].view(E8M0))
        return {}

    def apply(self, layer, x, topk_weights, topk_ids, view: ExpertView, *, is_prefill: bool):
        t = view.tensors
        banks = (t["gate_up"], t["gate_up_scale"], t["down"], t["down_scale"])
        limit = limit_or_inf(layer)
        act_block = layer.quant_method.cfg.act_block
        if is_prefill and view.n is not None:
            from freetoken.moe.fused_ds_fp4 import routed_experts_fp4_prefill

            return routed_experts_fp4_prefill(x, topk_ids, topk_weights, *banks, limit, view.n, act_block=act_block)
        from freetoken.moe.fused_ds_fp4 import routed_experts_fp4

        return routed_experts_fp4(x, topk_ids, topk_weights, *banks, limit, act_block=act_block)


class TritonGptossMxfp4MoEKernel(MoEKernel):
    """gpt-oss MXFP4: bias, alpha / limit swiglu, interleaved gate|up rows, transposed split-K banks."""

    name = "triton_gptoss"
    cpu_format = "mxfp4_triton"
    shards = True

    def unusable_reason(self, cfg: MoEConfig) -> str | None:
        if not cfg.has_bias:
            return "gpt-oss kernel needs the expert biases"
        return None

    def bank_axes(self, cfg: MoEConfig) -> dict[str, IntermediateAxis]:
        # transposed split-K banks: gate|up interleaved along the last axis, down's I on the rows
        cols = IntermediateAxis("split", 1)
        return {"gate_up": cols, "gate_up_scale": cols, "gate_up_bias": ROWS, "down": ROWS, "down_scale": ROWS, "down_bias": ONCE}

    def layout(self, cfg: MoEConfig) -> dict[str, BankSpec]:
        i, h = cfg.local_intermediate, cfg.hidden
        return {
            "gate_up": BankSpec((h // 2, 2 * i), torch.uint8),
            "gate_up_scale": BankSpec((h // GROUP, 2 * i), torch.uint8),
            "gate_up_bias": BankSpec((2 * i,), torch.bfloat16),
            "down": BankSpec((i // 2, h), torch.uint8),
            "down_scale": BankSpec((i // GROUP, h), torch.uint8),
            "down_bias": BankSpec((h,), torch.bfloat16),
        }

    def pack(self, pieces, cfg: MoEConfig, out):
        # HF [e, N, K//32, 16] blocks / [e, N, K//32] scales -> split-K layout with N innermost
        def blocks_t(t):
            e, n = t.shape[0], t.shape[1]
            return t.reshape(e, n, -1).permute(0, 2, 1)

        out["gate_up"].copy_(blocks_t(fused_piece(pieces, "gate_up")))
        out["gate_up_scale"].copy_(fused_piece(pieces, "gate_up_scale").permute(0, 2, 1))
        out["gate_up_bias"].copy_(fused_piece(pieces, "gate_up_bias"))
        out["down"].copy_(blocks_t(pieces["down"]))
        out["down_scale"].copy_(pieces["down_scale"].permute(0, 2, 1))
        out["down_bias"].copy_(pieces["down_bias"])
        return {}

    def apply(self, layer, x, topk_weights, topk_ids, view: ExpertView, *, is_prefill: bool):
        from freetoken.moe.fused_mxfp4 import MXFP4_DECODE_MAX_TOKENS, run_mxfp4_prefill_experts_t, run_mxfp4_splitk_decode_experts

        t = view.tensors
        # the resident layer picks the split-K decode kernel by token count, not by phase
        decode = x.shape[0] <= MXFP4_DECODE_MAX_TOKENS if is_resident(layer) else not is_prefill
        run = run_mxfp4_splitk_decode_experts if decode else run_mxfp4_prefill_experts_t
        return run(
            x, topk_weights, topk_ids,
            t["gate_up"], t["gate_up_scale"], t["gate_up_bias"], t["down"], t["down_scale"], t["down_bias"],
            top_k=layer.top_k, hidden_act_alpha=float(layer.alpha), swiglu_limit=layer.limit,
        )


class TritonMistralMxfp4MoEKernel(MoEKernel):
    """Mistral 5 Nano routed MXFP4 experts: non-gated clamped_relu2, latent 768,
    packed ``w1``/``w2`` with e8m0 scales, W4A8 at block 32, TP intermediate slice."""

    name = "triton_mistral"
    cpu_format = "mistral_fp4"
    supports_inactive_slots = True
    supports_prefill_slot_map = True
    decode_reads_misses = ("w1", "w1_scale", "w2", "w2_scale")

    def unusable_reason(self, cfg: MoEConfig) -> str | None:
        if cfg.activation != "clamped_relu2":
            return f"Mistral MXFP4 kernel serves clamped_relu2 experts, got {cfg.activation!r}"
        if cfg.has_bias:
            return "Mistral MXFP4 experts have no bias"
        if cfg.interleaved:
            return "Mistral MXFP4 experts are non-gated single w1/w2 projections"
        if cfg.decode_target != "gpu":
            return "Mistral MXFP4 kernel has no CPU executor format; decode must run on the GPU"
        lo, n = cfg.local_intermediate_range
        if lo % 32 or n % 32:
            return f"TP intermediate slice [{lo}, {lo + n}) is not 32-aligned (e8m0 block)"
        if cfg.hidden % 32:
            return f"expert input width {cfg.hidden} is not a multiple of 32"
        return None

    def layout(self, cfg: MoEConfig) -> dict[str, BankSpec]:
        i, h = cfg.local_intermediate, cfg.hidden
        return {
            "w1": BankSpec((i, h // 2), torch.uint8),
            "w1_scale": BankSpec((i, h // GROUP), torch.uint8),
            "w2": BankSpec((h, i // 2), torch.uint8),
            "w2_scale": BankSpec((h, i // GROUP), torch.uint8),
        }

    def copies(self, pieces, cfg: MoEConfig, out):
        lo, n = cfg.local_intermediate_range
        return [
            (out["w1"], pieces["w1"][:, lo:lo + n, :]),
            (out["w1_scale"], pieces["w1_scale"][:, lo:lo + n, :]),
            (out["w2"], pieces["w2"][:, :, lo // 2:(lo + n) // 2]),
            (out["w2_scale"], pieces["w2_scale"][:, :, lo // GROUP:(lo + n) // GROUP]),
        ]

    def pack(self, pieces, cfg: MoEConfig, out):
        run_copies(self.copies(pieces, cfg, out))
        return {}

    def apply(self, layer, x, topk_weights, topk_ids, view: ExpertView, *, is_prefill: bool):
        from freetoken.moe.fused_mistral_fp4 import (
            routed_experts_mistral_fp4,
            routed_experts_mistral_fp4_prefill,
        )

        t = view.tensors
        banks = (t["w1"], t["w1_scale"], t["w2"], t["w2_scale"])
        clamp = 16.0 if layer.limit is None else float(layer.limit)
        slots = topk_ids.to(torch.int32).contiguous()
        weights = topk_weights.float().contiguous()
        if is_prefill and view.n is not None:
            return routed_experts_mistral_fp4_prefill(
                x, slots, weights, *banks, clamp_scale=clamp, num_rows=view.n, slot_map=view.slot_map
            )
        return routed_experts_mistral_fp4(
            x, slots, weights, *banks, clamp_scale=clamp, misses=None if is_prefill else view.misses
        )


@register_method(QuantKind.MXFP4, LayerKind.MOE)
class Mxfp4MoEMethod(MoEMethod):
    candidates = (TritonMxfp4MoEKernel, TritonMistralMxfp4MoEKernel, TritonGptossMxfp4MoEKernel)
