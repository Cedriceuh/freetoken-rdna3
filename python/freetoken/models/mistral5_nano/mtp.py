"""Mistral 5 Nano MTP draft: the checkpoint's own ``mtp_*`` block, one SDSA+MoE layer.

``mtp_norm_strategy = megatron``: per draft row, ``x = eagle_linear(cat(norm_e(embed), norm_h(hidden)))``,
then one plain-residual block (SDSA attention, routed shortcut MoE reading ``shortcut_norm(x)`` and shared
experts reading the post-attention norm), final ``norm``; the target's LM head reads the hidden. The MTP
experts live in their own GPU-resident banks of 512 MXFP4 experts (not the target's offload cache).
"""

from __future__ import annotations

import dataclasses
import os
from typing import TYPE_CHECKING

import torch
from freetoken.core import get_global_ctx
from freetoken.distributed import DistributedCommunicator, get_tp_info
from freetoken.layers import LinearRowParallel, OPList
from freetoken.layers.base import BaseOP
from freetoken.layers.quantization import finalize_quant
from freetoken.models.mistral5_nano import ops
from freetoken.models.mistral5_nano.attention import Mistral5SDSA
from freetoken.models.mistral5_nano.weight import iter_mtp_expert_pieces, iter_mtp_weights
from freetoken.utils import div_even, release_cached_vram, torch_dtype

if TYPE_CHECKING:
    from freetoken.layers.embedding import VocabParallelEmbedding
    from freetoken.models.config import ModelConfig


def draft_config(config: ModelConfig) -> ModelConfig:
    """The target config cut to one SDSA layer (layer id 0) with no GDP and no trunk MTP bank."""
    from freetoken.models.config import SDSAAttentionGroupConfig

    groups = [g for g in config.attention_groups if isinstance(g, SDSAAttentionGroupConfig)]
    assert len(groups) == 1, f"expected one SDSA group in the draft config, got {len(groups)}"
    return dataclasses.replace(
        config,
        num_layers=1,
        attention_groups=(dataclasses.replace(groups[0], layer_ids=(0,)),),
        moe_layer_ids=(),
        mtp_layers=0,
        slot_states=(),
        vision_config=None,
    )


def mtp_expert_method(config: ModelConfig):
    """The MXFP4 method for the draft's resident MTP expert banks, sized for this TP rank."""
    from freetoken.layers.quantization.moe.base import MoEConfig
    from freetoken.layers.quantization.moe.mxfp4 import Mxfp4MoEMethod
    from freetoken.layers.quantization.scheme import mxfp4_scheme

    args = config.mistral5_args
    tp = get_tp_info()
    cfg = MoEConfig(
        num_experts=args.num_experts,
        hidden=args.moe_latent_size,
        intermediate=args.moe_intermediate_size,
        top_k=args.num_experts_per_tok,
        tp_rank=tp.rank,
        tp_size=tp.size,
        scheme=mxfp4_scheme(),
        activation="clamped_relu2",
        limit=float(args.activation_tanh_clamp_scale),
        interleaved=False,
        has_bias=False,
        act_block=int(getattr(getattr(config, "quant", None), "block", 32)),
        strategy="resident",
        decode_target="gpu",
        dtype=torch.bfloat16,
    )
    return Mxfp4MoEMethod(cfg)


# 0: every prompt row goes through the whole draft block, as before
_PREFILL_KV_ONLY = os.environ.get("FREETOKEN_MTP_PREFILL_KV_ONLY", "1") != "0"


class Mistral5MTPBlock(BaseOP):
    """One MTP decoder block: plain residual SDSA attention + shortcut MoE (no wide residual)."""

    def __init__(self, config: ModelConfig) -> None:
        args = config.mistral5_args
        hidden = args.hidden_size
        eps = float(config.rms_norm_eps)
        self.input_layernorm = ops.Mistral5RMSNorm(hidden, eps=eps)
        self.self_attn = Mistral5SDSA(config, 0, prefix="layers.0.self_attn")
        self.post_attention_layernorm = ops.Mistral5RMSNorm(hidden, eps=eps)
        self.mlp = ops.Mistral5MoE(config, 0, prefix="layers.0.mlp", shortcut_reader=False)
        self.experts_bank = None
        self._comm = DistributedCommunicator()
        self._tp_size = get_tp_info().size

    def forward(self, x: torch.Tensor, batch) -> torch.Tensor:
        eps = float(self.mlp.eps)
        attn = self.self_attn.forward(self.input_layernorm.forward(x), batch=batch)
        residual = x + attn
        ffn_in = self.post_attention_layernorm.forward(residual)
        routed_in = ops.rms_norm(x, self.mlp.shortcut_norm.weight, eps)
        if self.experts_bank is None:
            raise RuntimeError("Mistral 5 Nano MTP experts were never loaded")
        res = self.mlp.forward(
            routed_in,
            ffn_in,
            expert_bank=self.experts_bank,
            is_prefill=batch.is_prefill,
            comm=self._comm if self._tp_size > 1 else None,
        )
        return residual + res["update"]


class Mistral5MTPDraft(BaseOP):
    int8_dense_skip = ("routed_expert_down_proj",)
    attention_backend = "sdsa_sparse"
    drafts_agree_across_ranks = True
    # verify only while at most FREETOKEN_SPEC_BS_MAX requests decode (default 1): the 4-row verify step is
    # slower than one-row decode at concurrency (N6.9); the scheduler runs a plain decode step beyond it
    verify_concurrency_cap = True

    draft_config = staticmethod(draft_config)

    @staticmethod
    def relay_width(config: ModelConfig) -> int:
        return config.hidden_size

    @staticmethod
    def check_source(path: str, target_path: str) -> None:
        from freetoken.models.loader import safetensors_weight_map

        if not os.path.isdir(path):
            raise ValueError(f"the Mistral 5 Nano MTP draft loads from a consolidated checkpoint directory, not {path}")
        names = safetensors_weight_map(path)
        if not any(name.startswith(("mtp_linear.", "mtp_layers.")) for name in names):
            raise ValueError(f"{path} has no mtp_linear.* or mtp_layers.* tensors")

    def __init__(self, config: ModelConfig, target_model) -> None:
        self.config = draft_config(config)
        hidden = self.config.hidden_size
        eps = float(self.config.rms_norm_eps)
        self.norm_e = ops.Mistral5RMSNorm(hidden, eps=eps)
        self.norm_h = ops.Mistral5RMSNorm(hidden, eps=eps)
        tp = get_tp_info()
        self._eagle_local = div_even(2 * hidden, tp.size)
        self._eagle_off = tp.rank * self._eagle_local
        self.eagle_linear = LinearRowParallel(
            2 * hidden, hidden, has_bias=False, local_input_size=self._eagle_local,
            quant_config=None, prefix="eagle_linear",
        )
        self.eagle_linear.qscale_weight = torch.empty(
            hidden, self._eagle_local // 32, dtype=torch.float32
        )
        self.layers = OPList([Mistral5MTPBlock(self.config)])
        self.norm = ops.Mistral5RMSNorm(hidden, eps=eps)
        self._comm = DistributedCommunicator()
        self._tp_size = tp.size
        self._embed_tokens = target_model.model.embed_tokens
        self._head_fp4: tuple | None = None

    @classmethod
    def load(cls, config: ModelConfig, target_model, model_path: str, device: torch.device, dtype: torch.dtype) -> Mistral5MTPDraft:
        from freetoken.moe.expert_banks import build_expert_banks

        with torch.device("meta"), torch_dtype(dtype):
            draft = cls(config, target_model)
        expected = draft.state_dict()
        loaded = {}
        for name, tensor in iter_mtp_weights(model_path, device, draft.config):
            if name not in expected:
                raise ValueError(f"{model_path}: unexpected MTP tensor {name!r}")
            loaded[name] = tensor.to(device=device, dtype=expected[name].dtype)
        if missing := sorted(set(expected) - set(loaded)):
            raise ValueError(f"{model_path}: MTP tensors missing: {missing}")
        draft.load_state_dict(loaded)
        method = mtp_expert_method(draft.config)
        pieces = iter_mtp_expert_pieces(model_path, draft.config, device)
        banks = build_expert_banks(method, 1, pieces, device=device, resident=True)
        draft.layers.op_list[0].experts_bank = tuple(
            banks.sources[role][0] for role in ("w1", "w1_scale", "w2", "w2_scale")
        )
        for module in (draft.eagle_linear, draft.layers):
            finalize_quant(module)
        if ops.fused_enabled() and draft.norm.weight.is_cuda:
            from freetoken.layers.quantization import int8_weight_only

            if int8_weight_only.enabled():
                int8_weight_only.convert_model(draft)
            draft.layers.op_list[0].self_attn.prepare_fused()
            draft.layers.op_list[0].mlp.prepare_fused()
            if os.environ.get("FREETOKEN_MTP_HEAD_FP4", "1") == "1":
                draft._prepare_head(target_model.lm_head)
        return draft

    def _prepare_head(self, head) -> None:
        """An MXFP4 copy of the target's LM head (204 MiB a rank at TP=2) for the drafts only: it finds the candidates,
        the head's own BF16 rows rank them, and verification still reads the full head."""
        from freetoken.kernel.triton.mistral5_fused import quantize_mxfp4

        if head.kept_rows is None and head.weight is not None:
            weight = ops.weight_of(head)
        else:
            return
        if ((not isinstance(weight, torch.Tensor) or weight.dtype is torch.bfloat16) and weight.shape[0] & (weight.shape[0] - 1) == 0 and weight.shape[1] % 1024 == 0):
            offset = head.vocab_shards[get_tp_info().rank][0] if head.vocab_shards else get_tp_info().rank * weight.shape[0]
            self._head_fp4 = (weight, *quantize_mxfp4(weight), offset)
            release_cached_vram()  # the expert cache is sized from the free memory next

    def draft_token(self, hidden: torch.Tensor) -> torch.Tensor | None:
        """The LM head's argmax for each draft row from the MXFP4 copy, or None without one."""
        if self._head_fp4 is None:
            return None
        from freetoken.kernel.triton.mistral5_fused import head_top1

        weight, packed, codes, offset = self._head_fp4
        best = head_top1(hidden, weight, packed, codes, id_offset=offset)
        if self._tp_size > 1:
            best = self._comm.all_gather(best).view(self._tp_size, -1, 2)
            best = best.gather(0, best[..., 0].argmax(0)[None, :, None].expand(1, -1, 2))[0]
        return best[:, 1].long()

    @property
    def embed_tokens(self) -> VocabParallelEmbedding:
        return self._embed_tokens

    @property
    def prefill_kv_only(self) -> bool:
        """A prompt's rows only feed the draft's K/V, its last row aside: ``forward_kv`` stops there."""
        return _PREFILL_KV_ONLY and ops.fused_enabled()

    def forward_kv(self, embeds: torch.Tensor, prev_hidden: torch.Tensor) -> None:
        x_in = torch.cat([self.norm_e.forward(embeds), self.norm_h.forward(prev_hidden)], dim=-1)
        x = ops.linear_bf16(x_in[:, self._eagle_off:self._eagle_off + self._eagle_local].contiguous(),
                            ops.weight_of(self.eagle_linear))
        if self._tp_size > 1:
            x = self._comm.all_reduce(x)
        block = self.layers.op_list[0]
        block.self_attn.forward(block.input_layernorm.forward(x), batch=get_global_ctx().batch, kv_only=True)

    def forward_hidden(self, embeds: torch.Tensor, prev_hidden: torch.Tensor) -> torch.Tensor:
        e = self.norm_e.forward(embeds)
        h = self.norm_h.forward(prev_hidden)
        x_in = torch.cat([e, h], dim=-1)
        x_local = x_in[:, self._eagle_off:self._eagle_off + self._eagle_local]
        x = ops.linear_fp32(x_local, ops.weight_of(self.eagle_linear))
        if self._tp_size > 1:
            x = self._comm.all_reduce(x)
        x = x.to(embeds.dtype)
        batch = get_global_ctx().batch
        out = self.layers.op_list[0].forward(x, batch)
        return self.norm.forward(out)

    def head_input(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden


__all__ = ["Mistral5MTPDraft", "draft_config", "mtp_expert_method"]
