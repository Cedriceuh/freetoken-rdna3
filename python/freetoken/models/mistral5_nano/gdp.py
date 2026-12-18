"""Mistral 5 Nano GDP (Gated DeltaProduct) mixer op (P2 N2.2).

Weights mirror the vLLM reference key map (``self_attn.wq.weight``, ``wk``, ``wv``,
``wo_gate``, ``w_beta``, ``w_decay``, ``q/k/v_conv1d.weight``, ``A_log``, ``dt_bias``,
``o_norm.weight``, ``o_proj.weight``). Shapes and TP head slicing follow
``gdn_head_partition``; ranks hold their local q/k/v head slices and ``o_proj``
all-reduces at TP > 1.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from freetoken.distributed.split import gdn_head_partition
from freetoken.kernel.causal_conv1d import causal_conv1d_decode, causal_conv1d_varlen, causal_conv1d_verify
from freetoken.kernel.triton.gdp import gdp_chunk_prefill, gdp_recurrent, gdp_verify
from freetoken.layers import BaseOP, GatedRMSNorm, LinearColParallelMerged, LinearRowParallel

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig

class _ConvWeight2d(BaseOP):
    """Depthwise conv weight stored 2-D ``[channels, kernel]`` (consolidated checkpoint layout)."""

    def __init__(self, channels: int, kernel: int):
        self.weight = torch.empty(channels, kernel)


class Mistral5GDP(BaseOP):
    """Mistral 5 Nano GDP mixer (3 Householder steps, 24 heads x 128/64, width-4 conv)."""

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = ""):
        args = config.mistral5_args
        self.layer_id = layer_id
        self.num_heads = args.gdp_n_qk_heads
        self.num_value_heads = args.gdp_n_v_heads
        self.head_k_dim = args.gdp_qk_head_dim
        self.head_v_dim = args.gdp_v_head_dim
        self.num_householder = args.gdp_num_householder
        self.conv_kernel_size = args.gdp_conv_kernel
        self.rms_norm_eps = args.rms_norm_eps
        self.scale = self.head_k_dim**-0.5
        assert args.gdp_output_gate in ("mamba2", "silu")
        assert self.num_heads == self.num_value_heads  # both currently 24 in Mistral 5 Nano

        _, k_heads, _, v_heads = gdn_head_partition(self.num_heads, self.num_value_heads)
        self.local_k_heads = k_heads
        self.local_v_heads = v_heads
        hidden = args.hidden_size
        self.q_dim = self.num_heads * self.head_k_dim
        self.k_dim = self.num_heads * self.num_householder * self.head_k_dim
        self.v_dim = self.num_heads * self.num_householder * self.head_v_dim
        self.gate_dim = self.num_value_heads * self.head_v_dim
        self.local_q_dim = self.local_k_heads * self.head_k_dim
        self.local_k_dim = self.local_k_heads * self.num_householder * self.head_k_dim
        self.local_v_dim = self.local_v_heads * self.num_householder * self.head_v_dim
        self.local_gate_dim = self.local_v_heads * self.head_v_dim

        self.wq = LinearColParallelMerged(
            hidden, [self.q_dim], False, local_output_sizes=[self.local_q_dim],
            quant_config=config.quant, prefix=f"{prefix}.wq",
        )
        self.wk = LinearColParallelMerged(
            hidden, [self.k_dim], False, local_output_sizes=[self.local_k_dim],
            quant_config=config.quant, prefix=f"{prefix}.wk",
        )
        self.wv = LinearColParallelMerged(
            hidden, [self.v_dim], False, local_output_sizes=[self.local_v_dim],
            quant_config=config.quant, prefix=f"{prefix}.wv",
        )
        self.wo_gate = LinearColParallelMerged(
            hidden, [self.gate_dim], False, local_output_sizes=[self.local_gate_dim],
            quant_config=config.quant, prefix=f"{prefix}.wo_gate",
        )
        self.w_beta = LinearColParallelMerged(
            hidden, [self.num_heads * self.num_householder], False,
            local_output_sizes=[self.local_k_heads * self.num_householder],
            quant_config=config.quant, prefix=f"{prefix}.w_beta",
        )
        self.w_decay = LinearColParallelMerged(
            hidden, [self.num_heads], False, local_output_sizes=[self.local_k_heads],
            quant_config=config.quant, prefix=f"{prefix}.w_decay",
        )
        self.q_conv1d = _ConvWeight2d(self.local_q_dim, self.conv_kernel_size)
        self.k_conv1d = _ConvWeight2d(self.local_k_dim, self.conv_kernel_size)
        self.v_conv1d = _ConvWeight2d(self.local_v_dim, self.conv_kernel_size)
        self.A_log = torch.empty(self.local_k_heads, dtype=torch.float32)
        self.dt_bias = torch.empty(self.local_k_heads, dtype=torch.float32)
        self.o_norm = GatedRMSNorm(
            self.local_gate_dim, eps=self.rms_norm_eps, activation="silu",
            group_size=self.head_v_dim, norm_before_gate=False,
        )
        self.o_proj = LinearRowParallel(
            self.gate_dim, hidden, False, local_input_size=self.local_gate_dim,
            quant_config=config.quant, prefix=f"{prefix}.o_proj",
        )
        self._conv_cache: torch.Tensor | None = None
        self._conv_cache_key: tuple | None = None

    def _conv_weight(self) -> torch.Tensor:
        key = (
            self.q_conv1d.weight.data_ptr(),
            self.k_conv1d.weight.data_ptr(),
            self.v_conv1d.weight.data_ptr(),
            self.q_conv1d.weight.dtype,
            self.q_conv1d.weight.device,
        )
        if self._conv_cache is None or self._conv_cache_key != key:
            self._conv_cache = torch.cat(
                [self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight], dim=0
            ).contiguous()
            self._conv_cache_key = key
        return self._conv_cache

    def _log_decay(self, decay_logits: torch.Tensor) -> torch.Tensor:
        x = decay_logits.float() + self.dt_bias.float()
        softplus = torch.where(x <= 20.0, torch.log1p(torch.exp(x.clamp(max=20.0))), x)
        return -torch.exp(self.A_log.float()) * softplus

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        state_source: torch.Tensor,
        conv_state_source: torch.Tensor,
        indices: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        has_initial_state: torch.Tensor | None = None,
        is_prefill: bool | None = None,
        is_verify: bool = False,
        rows_per_req: int = 1,
        verify_scratch=None,
        verify_li: int = 0,
        snap_state: torch.Tensor | None = None,
        snap_dst: torch.Tensor | None = None,
        snap_pos: torch.Tensor | None = None,
        track_conv: torch.Tensor | None = None,
        track_conv_dst: torch.Tensor | None = None,
        track_conv_src: torch.Tensor | None = None,
    ) -> torch.Tensor:
        total = hidden_states.shape[0]
        q_raw = self.wq.forward(hidden_states)
        k_raw = self.wk.forward(hidden_states)
        v_raw = self.wv.forward(hidden_states)
        gate = self.wo_gate.forward(hidden_states)
        decay_logits = self.w_decay.forward(hidden_states)
        beta_logits = self.w_beta.forward(hidden_states)

        raw = torch.cat([q_raw, k_raw, v_raw], dim=-1)
        if is_prefill is None:
            is_prefill = total > int(indices.numel())
        if is_prefill:
            assert cu_seqlens is not None
            x = raw.transpose(0, 1).contiguous()
            if has_initial_state is None:
                has_initial_state = torch.zeros(indices.numel(), dtype=torch.bool, device=x.device)
            out = causal_conv1d_varlen(
                x, self._conv_weight(), conv_state_source,
                cu_seqlens.to(torch.int32), indices.to(torch.int32),
                has_initial_state.to(torch.bool),
            )
            mixed = out.transpose(0, 1).contiguous()
            if track_conv is not None:
                assert track_conv_dst is not None and track_conv_src is not None
                conv_win = raw[track_conv_src.to(torch.long)].transpose(-1, -2).contiguous()
                track_conv.index_copy_(
                    0,
                    track_conv_dst.to(device=track_conv.device, dtype=torch.long),
                    conv_win.to(track_conv.dtype),
                )
        elif is_verify:
            assert verify_scratch is not None and rows_per_req > 1 and total % rows_per_req == 0
            bs = total // rows_per_req
            x = raw.reshape(bs, rows_per_req, -1).transpose(1, 2)
            out = causal_conv1d_verify(
                x, conv_state_source, self._conv_weight(), indices.to(torch.int32),
                verify_scratch.conv_window[verify_li],
            )
            mixed = out.transpose(1, 2).reshape(total, -1)
        else:
            mixed = causal_conv1d_decode(
                raw, conv_state_source, self._conv_weight(), indices.to(torch.int32)
            )

        q, k, v = torch.split(mixed, [self.local_q_dim, self.local_k_dim, self.local_v_dim], dim=-1)
        q = q.view(total, self.local_k_heads, self.head_k_dim)
        k = k.view(total, self.local_k_heads, self.num_householder, self.head_k_dim)
        v = v.view(total, self.local_v_heads, self.num_householder, self.head_v_dim)
        g = self._log_decay(decay_logits)
        beta = torch.sigmoid(beta_logits.float()).view(total, self.local_k_heads, self.num_householder)

        if is_prefill:
            core = gdp_chunk_prefill(
                q, k, v, g, beta, state_source, indices, cu_seqlens,
                scale=self.scale,
                snap_state=snap_state,
                snap_dst=snap_dst,
                snap_pos=snap_pos,
            )
        elif is_verify:
            core = gdp_verify(
                q, k, v, g, beta, state_source, indices.to(torch.int32).contiguous(),
                verify_scratch.input_stash(verify_li),
                scale=self.scale, rows_per_req=rows_per_req,
            )
        else:
            core = gdp_recurrent(
                q, k, v, g, beta, state_source, indices, scale=self.scale
            )
        core = core.reshape(total, self.local_gate_dim)
        normed = self.o_norm.forward(core, gate)
        return self.o_proj.forward(normed)


__all__ = ["Mistral5GDP"]
