"""Mistral 5 Nano (``mistral_large5``) 40-block wide-residual decoder.

Blocks follow the 72-character ``hybrid_layer_pattern``: GDP or SDSA mixer, then no
FFN, a dense clamped-relu2 FFN, or a shortcut MoE (routed MXFP4 latent branch reads the
pre-mixer streams through ``shortcut_wide_residual``; shared expert reads the post-mixer
``ffn_wide_residual`` input). The final readout mixes the 3 streams with ``model.norm``
and an untied fp32 logits head (``unemb_logits_in_fp32``).

The vision encoder (vision.py) is built on rank 0 when the engine serves images; the MTP draft head (mtp.py) is not
built here: its expert bank slot is declared as an attached offload layer (no forward) so the engine's 29-bank expert
cache and loader are aligned from the start.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from freetoken.core import get_global_ctx
from freetoken.distributed import get_tp_info
from freetoken.layers import BaseOP, OPList, ParallelLMHead, VocabParallelEmbedding
from freetoken.moe import is_offload_moe_strategy
from freetoken.models.blocks import BaseLLMModel, embed_input_ids
from freetoken.models.mistral5_nano import ops
from freetoken.models.mistral5_nano.attention import Mistral5SDSA
from freetoken.models.mistral5_nano.gdp import Mistral5GDP
from freetoken.utils import nvtx_annotate, release_cached_vram

if TYPE_CHECKING:
    from freetoken.message import MMItem
    from freetoken.models.config import ModelConfig


def build_gdp_track_metadata(fla, num_seqs: int, device: torch.device):
    """Per-sequence GDP snapshot destination/position tensors for one forward.

    ``_build_track_metadata`` names one 64-token boundary per tracked request
    (``track_seq_chunk`` gives the request row and chunk index). The GDP kernel
    wants ``[num_seqs]`` arrays, built once per forward and reused by all GDP layers.
    """
    cached = getattr(fla, "_mistral_gdp_track", None)
    if cached is not None:
        return cached
    if getattr(fla, "track_dst", None) is None:
        return None
    from freetoken.kernel.fla.chunk import CHUNK_SIZE

    snap_dst = torch.full((num_seqs,), -1, dtype=torch.int32, device=device)
    snap_pos = torch.zeros((num_seqs,), dtype=torch.int32, device=device)
    pairs = getattr(fla, "track_seq_chunk", None) or []
    if pairs:
        seq_idx = torch.tensor([i for i, _ in pairs], dtype=torch.long, device=device)
        pos = torch.tensor([c * CHUNK_SIZE for _, c in pairs], dtype=torch.int32, device=device)
        snap_dst.index_copy_(
            0, seq_idx, fla.track_dst.to(device=device, dtype=torch.int32)
        )
        snap_pos.index_copy_(0, seq_idx, pos)
    cached = (snap_dst, snap_pos)
    fla._mistral_gdp_track = cached
    return cached


class Mistral5DecoderLayer(BaseOP):
    """One decoder block: wide-residual read, GDP/SDSA mixer, optional FFN."""

    def __init__(self, config: "ModelConfig", layer_id: int, *, prefix: str = "") -> None:
        args = config.mistral5_args
        spec = args.layer_specs[layer_id]
        self._layer_id = layer_id
        self._spec = spec
        self._is_gdp = spec.is_gdp
        self._has_ffn = spec.has_ffn
        self._is_moe = spec.is_moe
        self.eps = float(config.rms_norm_eps)
        hidden = args.hidden_size
        streams = args.num_residual_streams
        forget = float(args.wide_residual_max_forget)

        self.input_layernorm = ops.Mistral5RMSNorm(hidden, eps=self.eps)
        self.attention_wide_residual = ops.WideResidualConnection(streams, forget)
        if spec.is_gdp:
            self.self_attn = Mistral5GDP(config, layer_id, prefix=f"{prefix}.self_attn")
        else:
            self.self_attn = Mistral5SDSA(config, layer_id, prefix=f"{prefix}.self_attn")
        if spec.has_ffn:
            self.post_attention_layernorm = ops.Mistral5RMSNorm(hidden, eps=self.eps)
            self.ffn_wide_residual = ops.WideResidualConnection(streams, forget)
            if spec.is_moe:
                self.mlp = ops.Mistral5MoE(config, layer_id, prefix=f"{prefix}.mlp")
            else:
                self.mlp = ops.Mistral5DenseMLP(config, prefix=f"{prefix}.mlp")

    def _gdp(self, normed: torch.Tensor, batch, copy=None) -> torch.Tensor:
        ctx = get_global_ctx()
        pool = ctx.linear_state_pool
        assert pool is not None, "Mistral 5 Nano GDP layers need ctx.linear_state_pool"
        fla = getattr(batch, "fla_metadata", None)
        if fla is None:
            from freetoken.attention.linear import build_fla_metadata

            fla = build_fla_metadata(batch, normed.device, pool)
            batch.fla_metadata = fla
        li = pool.local_index(self._layer_id)
        state = pool.recurrent_states[li]
        conv = pool.conv_states[li]
        phase = getattr(batch, "phase", None)
        is_prefill = bool(getattr(batch, "is_prefill", phase == "prefill"))
        is_verify = phase == "verify"
        if is_prefill and getattr(fla, "fresh_state_indices", None) is not None:
            fresh = fla.fresh_state_indices.to(device=state.device, dtype=torch.long)
            state.index_fill_(0, fresh, 0.0)
            conv.index_fill_(0, fresh, 0.0)
        track_kwargs = {}
        if is_prefill:
            track = build_gdp_track_metadata(fla, int(fla.cache_indices.numel()), state.device)
            if track is not None:
                snap_dst, snap_pos = track
                track_kwargs = dict(
                    snap_state=pool.track_recurrent(li),
                    snap_dst=snap_dst,
                    snap_pos=snap_pos,
                    track_conv=pool.track_conv(li),
                    track_conv_dst=fla.track_dst,
                    track_conv_src=fla.track_conv_src,
                )
            bounds = getattr(fla, "seq_bounds", None)
            if bounds is not None and len(bounds) == int(fla.cache_indices.numel()):
                from freetoken.kernel.fla.chunk import CHUNK_SIZE

                track_kwargs.update(seq_bounds=bounds, snap_tokens=[
                    (seq, c * CHUNK_SIZE) for seq, c in getattr(fla, "track_seq_chunk", None) or []])
        return self.self_attn.forward(
            normed,
            state_source=state,
            conv_state_source=conv,
            indices=fla.cache_indices,
            cu_seqlens=fla.cu_seqlens.to(torch.int32) if is_prefill else None,
            has_initial_state=getattr(fla, "has_initial_state", None) if is_prefill else None,
            is_prefill=is_prefill,
            is_verify=is_verify,
            rows_per_req=int(getattr(batch, "rows_per_req", 1) or 1),
            verify_scratch=getattr(fla, "verify_scratch", None) if is_verify else None,
            verify_li=li,
            copy=copy,
            **track_kwargs,
        )

    def forward_fused(self, streams: torch.Tensor, pending: dict, batch):
        """``forward`` with the stream ops of kernel/triton/mistral5_fused.py: the previous block's write (``pending``)
        runs in the launch that reads this block's ports, and this block's last write is returned pending."""
        from freetoken.kernel.triton.mistral5_fused import streams_step

        reads = [(self.attention_wide_residual._read_c, self.input_layernorm.weight)]
        if self._is_moe:
            reads.append((self.mlp.shortcut_wide_residual._read_c, self.mlp.shortcut_norm.weight))
        streams, ports = streams_step(streams, reads=reads, eps=self.eps, **pending)
        pending.clear()
        normed = ports.pop(0)
        is_prefill = bool(getattr(batch, "is_prefill", getattr(batch, "phase", None) == "prefill"))
        admitted = self.mlp.admit_prompt(ports[0], streams) if self._is_moe and is_prefill else None
        side = (ops.SideReduce.get(normed.shape[0], admitted is not None) if self._is_moe and is_prefill
                and self.mlp.experts is not None else None)
        if side is not None:
            return self._prefill_overlapped(streams, normed, ports[0], batch, side, admitted)
        early = self.mlp.route_early(ports[0]) if self._is_moe and not is_prefill else None
        copy = early[1] if early is not None else None
        update = (self._gdp(normed, batch, copy=copy) if self._is_gdp
                  else self.self_attn.forward(normed, batch=batch, copy=copy))
        del normed
        write = dict(write=self.attention_wide_residual._write_c, update=update)
        if not self._has_ffn:
            return streams, write
        streams, (ffn_input,) = streams_step(
            streams, reads=[(self.ffn_wide_residual._read_c, self.post_attention_layernorm.weight)],
            eps=self.eps, **write)
        ffn_write = self.ffn_wide_residual._write_c
        if not self._is_moe:
            return streams, dict(write=ffn_write, update=self.mlp.forward(ffn_input))
        if admitted is not None:
            routed, shared = self.mlp.forward_prompt(ffn_input, admitted)
            return streams, dict(write=ffn_write, update=routed, update2=shared)
        res = self.mlp.forward(ports.pop(0), ffn_input, is_prefill=is_prefill, sum_update=False, early=early)
        return streams, dict(write=ffn_write, update=res["routed_output"], update2=res["shared_output"])

    def _prefill_overlapped(self, streams: torch.Tensor, normed: torch.Tensor, routed_in: torch.Tensor, batch, side, admitted=None):
        """A prompt chunk's MoE block: the routed experts only read the block's input, so the mixer's all-reduce runs under
        their first projection, and the shared expert's (queued between the two) under the second."""
        from freetoken.kernel.triton.mistral5_fused import streams_step

        o_proj = self.self_attn.o_proj
        o_proj.defer_all_reduce = True
        try:
            update = self._gdp(normed, batch) if self._is_gdp else self.self_attn.forward(normed, batch=batch)
        finally:
            o_proj.defer_all_reduce = False
        out, theirs = {}, None
        if update.shape[1] != normed.shape[1]:  # GDP heads (gdp.py _GATHER)
            theirs, mixer_done = side.exchange(update, self.self_attn._peer_o.shape[1])
        else:
            mixer_done = side.start(update)

        def between():
            nonlocal update
            side.wait(mixer_done)
            if theirs is not None:
                update = self.self_attn.finish(update, theirs)
            out["streams"], (ffn_input,) = streams_step(
                streams, reads=[(self.ffn_wide_residual._read_c, self.post_attention_layernorm.weight)], eps=self.eps,
                write=self.attention_wide_residual._write_c, update=update)
            out["shared"] = self.mlp.shared_experts.forward(ffn_input, defer_all_reduce=True)
            out["done"] = side.start(out["shared"])

        routed = self.mlp.forward_overlapped(routed_in, side, between, admitted)
        side.wait(out["done"])
        return out["streams"], dict(write=self.ffn_wide_residual._write_c, update=routed, update2=out["shared"])

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(self, streams: torch.Tensor, batch=None) -> torch.Tensor:
        if batch is None:
            batch = get_global_ctx().batch
        normed = self.attention_wide_residual.read(
            streams, self.input_layernorm.weight, self.eps
        )
        if self._is_gdp:
            mixer_update = self._gdp(normed, batch)
        else:
            mixer_update = self.self_attn.forward(normed, batch=batch)
        if not self._has_ffn:
            return self.attention_wide_residual.write(streams, mixer_update)
        is_prefill = bool(getattr(batch, "is_prefill", getattr(batch, "phase", None) == "prefill"))
        if self._is_moe:
            out, _ = ops.shortcut_moe_block(
                streams,
                mixer_update,
                attention_wide_residual=self.attention_wide_residual,
                ffn_wide_residual=self.ffn_wide_residual,
                ffn_norm_weight=self.post_attention_layernorm.weight,
                moe=self.mlp,
                eps=self.eps,
                is_prefill=is_prefill,
                mxfp8_shared=False,
            )
            return out
        out, _ = ops.dense_ffn_block(
            streams,
            mixer_update,
            attention_wide_residual=self.attention_wide_residual,
            ffn_wide_residual=self.ffn_wide_residual,
            ffn_norm_weight=self.post_attention_layernorm.weight,
            dense_mlp=self.mlp,
            eps=self.eps,
            mxfp8=False,
        )
        return out


class Mistral5Model(BaseOP):
    def __init__(self, config: "ModelConfig", *, prefix: str = "model") -> None:
        args = config.mistral5_args
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            quant_config=config.quant,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = OPList(
            [
                Mistral5DecoderLayer(config, layer_id, prefix=f"{prefix}.layers.{layer_id}")
                for layer_id in range(config.num_layers)
            ]
        )
        self.norm = ops.Mistral5RMSNorm(config.hidden_size, eps=float(config.rms_norm_eps))
        self.wide_residual_readout = ops.WideResidualReadout(args.num_residual_streams)
        self.num_streams = int(args.num_residual_streams)
        self.eps = float(config.rms_norm_eps)
        self._fused = False

    def release_fused(self) -> None:
        """Drop the merged decode weights, which the state just loaded replaces."""
        for layer in self.layers.op_list:
            layer.self_attn._merged = None
            if layer._is_gdp:
                layer.self_attn._peer_o = None
            if layer._is_moe:
                layer.mlp._merged = None

    def prepare_fused(self) -> None:
        """FREETOKEN_MISTRAL_FUSED: after the weights load, before VRAM sizing and graph capture."""
        self.wide_residual_readout.prepare_fused()
        for layer in self.layers.op_list:
            layer.attention_wide_residual.prepare_fused()
            layer.self_attn.prepare_fused()
            if layer._has_ffn:
                layer.ffn_wide_residual.prepare_fused()
            if layer._is_moe:
                layer.mlp.shortcut_wide_residual.prepare_fused()
                layer.mlp.prepare_fused()
        gdps = [layer.self_attn for layer in self.layers.op_list if layer._is_gdp]
        if any(gdp._peer_o is not None for gdp in gdps):
            release_cached_vram()
            for gdp in gdps:
                gdp.place_peer()
        self._fused = self.num_streams == 3

    def forward(self, input_ids: torch.Tensor, batch=None) -> torch.Tensor:
        if batch is None:
            batch = get_global_ctx().batch
        hidden = embed_input_ids(self.embed_tokens, input_ids, batch)
        if hidden.ndim != 2:
            hidden = hidden.reshape(-1, hidden.shape[-1])
        streams = hidden.repeat(*((1,) * (hidden.ndim - 1)), self.num_streams)
        if self._fused:
            from freetoken.kernel.triton.mistral5_fused import streams_step

            pending: dict = {}
            for layer in self.layers.op_list:
                streams, pending = layer.forward_fused(streams, pending, batch)
            _, (hidden,) = streams_step(
                streams, reads=[(self.wide_residual_readout._read_c, self.norm.weight)], eps=self.eps, **pending)
        else:
            for layer in self.layers.op_list:
                streams = layer.forward(streams, batch)
            hidden = self.wide_residual_readout.read_normed(
                streams, self.norm.weight, self.eps
            )
        # a draft model (MTP proposer) reads the final normed hidden
        features = getattr(batch, "features", None)
        if features is not None:
            features.final_hidden(hidden)
        return hidden


class Mistral5LMHead(ParallelLMHead):
    """Untied vocab-parallel head with fp32 logits (``unemb_logits_in_fp32``)."""

    def logits(self, x: torch.Tensor, local: bool = False) -> torch.Tensor:
        if ops.fused_enabled() and x.is_cuda:
            # the BF16 weight read once, fp32 sums and logits; four rows at a time
            from freetoken.kernel.triton.mistral5_fused import gemv_rows, weight_of

            logits = gemv_rows(x, weight_of(self), out_dtype=torch.float32)
        elif ops.fast_dense_enabled():
            logits = ops.lm_head_logits_fp32(x, self.weight)
        else:
            # The default head computes fp32 logits from the stored BF16 weight by widening it
            # on every call (1.6 GiB a rank a step). Widen once outside CUDA-graph capture and
            # keep the fp32 head: the same values and the same F.linear call, and a graph pool
            # no longer pins the transient copy.
            if (self.weight.dtype is torch.bfloat16 and self.weight.is_cuda
                    and not torch.cuda.is_current_stream_capturing()):
                self.weight = self.weight.to(torch.float32).contiguous()
            logits = self.quant_method.apply(self, x.float())
        if self.tp_size == 1 or local:
            return logits
        return self.gather_full(logits)


class MistralLarge5ForCausalLM(BaseLLMModel):
    # FREETOKEN_INT8_DENSE: merged with the router's rows, which stay BF16
    int8_dense_skip = ("routed_expert_down_proj",)

    def __init__(self, config: "ModelConfig") -> None:
        self._config = config
        self.model = Mistral5Model(config)
        self.lm_head = Mistral5LMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
            quant_config=config.quant,
            prefix="lm_head",
            uneven=True,
        )
        # The expert cache reserves one bank layer for the MTP block (checkpoint
        # ``mtp_layers.0.experts.*`` -> bank 28); the MTP forward lands in P4.
        self._mtp_experts = None
        if (
            getattr(config, "quant", None) is not None
            and is_offload_moe_strategy(getattr(config, "moe_strategy", "offload"))
            and getattr(config, "mtp_layers", 0)
        ):
            self._mtp_experts = ops.Mistral5RoutedExperts(
                config, len(config.moe_layer_ids), prefix="mtp.layers.0.mlp.experts"
            )
        # rank 0 alone encodes (the engine broadcasts its embeddings): the other ranks hold no tower
        if config.is_multimodal and get_tp_info().rank == 0:
            from .vision import Mistral5Vision

            self.visual = Mistral5Vision(config.vision_config, config.hidden_size, float(config.rms_norm_eps))
        super().__init__()

    def place_encoder_weights(self, mode: str) -> None:
        if hasattr(self, "visual"):
            self.visual.place_weights(mode)

    def encode(self, item: MMItem) -> torch.Tensor:
        _, rows, cols = item.grid_thw
        return self.visual.forward(item.feature, rows, cols)

    def load_state_dict(self, state_dict, **kwargs):
        super().load_state_dict(state_dict, **kwargs)
        if ops.fused_enabled():
            self.model.release_fused()
            if self.model.norm.weight.is_cuda:
                from freetoken.layers.quantization import int8_weight_only

                if int8_weight_only.enabled():  # before the merges: the engine's own pass then finds nothing left
                    int8_weight_only.convert_model(self, compacted=int8_weight_only.compacts())
                self.model.prepare_fused()
            return
        # Widen the head once, before the engine sizes its VRAM pools: the default fp32-logits
        # path would cast the BF16 weight on every call, and a graph would pin that transient.
        head = getattr(self, "lm_head", None)
        if (head is not None and not ops.fast_dense_enabled() and head.weight.is_cuda
                and head.weight.dtype is torch.bfloat16):
            head.weight = head.weight.to(torch.float32).contiguous()

    def forward(self) -> torch.Tensor:
        batch = get_global_ctx().batch
        hidden = self.model.forward(batch.input_ids, batch)
        return self.lm_head.forward(hidden)


__all__ = [
    "Mistral5DecoderLayer",
    "Mistral5Model",
    "Mistral5LMHead",
    "MistralLarge5ForCausalLM",
]
