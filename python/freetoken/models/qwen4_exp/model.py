"""Qwen3.8-Flash-Next decoder stack (text-only).

The residual state is ``R [T, hc_count*hidden]`` end to end: the embedding is repeated over the
``hc_count`` streams, every layer mixes them down to one ``[T, hidden]`` block input and injects
its output back, and the top-level mixer collapses them once before ``lm_head``. There is no
input/post layernorm and no final ``model.norm`` -- the hyper-connection norms are the only ones.

Layer contract (frozen): ``forward(R [T, hc*hidden], batch) -> R' [T, hc*hidden]`` with an
immediate combine::

    R  = R + ple(R, batch)                 # zero-based layer 1 only
    x, s = attn_hc.mix(R); y = (GDN | QSA)(x); R = attn_hc.combine(R, y, s)
    x, s = mlp_hc.mix(R);  y = MoE(x);        R = mlp_hc.combine(R, y, s)
"""

from __future__ import annotations

import os

from typing import TYPE_CHECKING, List

import torch
from freetoken.core import get_global_ctx
from freetoken.distributed import get_tp_info
from freetoken.layers import BaseOP, OPList, ParallelLMHead, VocabParallelEmbedding
from freetoken.models.blocks import BaseLLMModel
from freetoken.spec_decode import MTP_ENABLED
from freetoken.utils import nvtx_annotate

from .attention import Qwen4ExpAttention
from .config import PLE_NGRAM_STATE
from .hc import _HC_INPLACE, GatedResidual
from .moe import Qwen4ExpMoE
from .ple import PLELayer
from .share import RowShare
from freetoken.moe import prefill_hooks
from freetoken.models.blocks import embed_input_ids
from freetoken.models.qwen3_vl.vision import SPLIT, Qwen3VLVisionModel, QwenVLVisionMixin

if TYPE_CHECKING:
    from freetoken.core import Batch
    from freetoken.models.blocks import FeatureSink
    from freetoken.models.config import ModelConfig


def build_linear_mixer(config: ModelConfig, layer_id: int, prefix: str) -> BaseOP:
    """GDN mixer of a linear_attention layer (Qwen3.5's GDN with a configurable output gate)."""
    from freetoken.layers.linear_attn import GatedDeltaNet

    g = config.linear_attention_group()
    return GatedDeltaNet(
        hidden_size=config.hidden_size,
        num_k_heads=g.num_key_heads,
        num_v_heads=g.num_value_heads,
        head_k_dim=g.key_head_dim,
        head_v_dim=g.value_head_dim,
        conv_kernel_size=g.conv_kernel_dim,
        rms_norm_eps=config.rms_norm_eps,
        layer_id=layer_id,
        output_gate=g.output_gate,
        quant_config=config.quant,
        prefix=prefix,
        out_heads_tiled=config.qwen4_args.gdn_out_heads_tiled,
    )


# FREETOKEN_FUSED_HC_NORM (default 1): every hc combine and the grouped RMSNorm that reads the streams next (the MLP
# block's, the next layer's attention block's, the final mixer's) in one kernel, the same arithmetic in the same order
# (same bits), two launches fewer per layer; 0 keeps them apart
_FUSED_HC_NORM = os.environ.get("FREETOKEN_FUSED_HC_NORM", "1") == "1"
# FREETOKEN_HOST_AR_HC_COMBINE (default 1): with the host all-reduce, a decode step's combine + RMSNorm after a block
# runs in the launch of the block's closing all-reduce (distributed/impl.py HC_COMBINE): the same arithmetic, one launch
# fewer a block
_AR_HC_COMBINE = os.environ.get("FREETOKEN_HOST_AR_HC_COMBINE", "1") == "1"
# FREETOKEN_PREFILL_LATE_AR (default 1): with FREETOKEN_HC_BLOCK, a prompt's combine starts on the rows whose all-reduce is
# done while the others are still on their way (moe/prefill_hooks.py LATE_AR): the same sums, the same bits
_LATE_AR = os.environ.get("FREETOKEN_PREFILL_LATE_AR", "1") == "1"


def _block_then_combine_norm(block, x: torch.Tensor, hidden: torch.Tensor, inject: torch.Tensor,
                             hc: GatedResidual, nxt: GatedResidual, chain: bool = True):
    """``block(x)``, then ``hc.combine_norm(hidden, out, inject, nxt)``: ``(hidden', normed)``. Under
    FREETOKEN_HOST_AR_HC_COMBINE the block's closing all-reduce applies the combine and the norm; any other case runs
    combine_norm after it. Under FREETOKEN_HC_CHAIN or FREETOKEN_HC_BLOCK (and ``chain``) it runs ``nxt``'s mix too, and ``normed`` is what
    ``nxt.mix_normed`` returns, which hands it on."""
    from freetoken.distributed import impl
    from freetoken.moe import prefill_hooks

    rows = x.shape[0]
    ctx = None
    works = [] if _LATE_AR and chain and x.is_cuda and nxt.takes_blocks(rows) else None
    if (_AR_HC_COMBINE and _HC_INPLACE and 1 <= rows <= 32 and hidden.dtype is torch.bfloat16 and hidden.is_contiguous()
            and inject is not None and nxt.hc_norm.weight.dtype is torch.bfloat16):
        ctx = {"res": hidden, "inj": inject, "w": nxt.hc_norm.weight, "eps": nxt.hc_norm.eps, "rows": rows,
               "hidden": hidden.shape[1] // hc.hc_count, "next": nxt.chain_operands() if chain else None}
        impl.HC_COMBINE[0] = ctx
    prefill_hooks.LATE_AR[0] = works
    share = prefill_hooks.SHARE[0]
    if share is not None:
        assert works is not None, "FREETOKEN_HC_SHARE needs the closing all-reduces by rows"
        prefill_hooks.ARRIVING[0] = share.take_arriving()
    try:
        out = block(x)
    finally:
        impl.HC_COMBINE[0] = prefill_hooks.LATE_AR[0] = None
        prefill_hooks.arrived()
    if ctx is not None and "rn" in ctx:
        assert ctx["x"].data_ptr() == out.data_ptr() and ctx["x"].shape == out.shape, \
            "the combine went to an all-reduce that is not the block's output"
        return hidden, nxt.chained(*ctx["rn"]) if isinstance(ctx["rn"], tuple) else ctx["rn"]
    return hc.combine_norm(hidden, out, inject, nxt, mix=chain, works=works)


def _add_ple(hidden: torch.Tensor, ple: PLELayer, batch: Batch) -> torch.Tensor:
    """The PLE output added to the streams, in place under FREETOKEN_HC_INPLACE (same dtype and shape: the same bits as
    ``hidden + ple_out``, without a third [T, hc * hidden] buffer; a long one-request prefill adds block by block,
    without the PLE's own)."""
    return ple.forward(hidden, batch, add_into=True) if _HC_INPLACE else hidden + ple.forward(hidden, batch)

class Qwen4ExpDecoderLayer(BaseOP):
    """One decoder layer over the hyper-connection streams (see the module docstring for the flow)."""

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = "") -> None:
        self._layer_id = layer_id
        self._is_linear = config.is_linear_layer(layer_id)
        if self._is_linear:
            self.linear_attn = build_linear_mixer(config, layer_id, f"{prefix}.linear_attn")
        else:
            self.self_attn = Qwen4ExpAttention(config, layer_id, prefix=f"{prefix}.self_attn")
        self.mlp = Qwen4ExpMoE(config, layer_id, prefix=f"{prefix}.mlp")
        self.attn_hyper_connection = GatedResidual(config, prefix=f"{prefix}.attn_hyper_connection")
        self.mlp_hyper_connection = GatedResidual(config, prefix=f"{prefix}.mlp_hyper_connection")
        self.ple = (
            PLELayer(config, layer_id, prefix=f"{prefix}.ple") if layer_id in config.qwen4_args.ple_layer_ids else None
        )

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(self, hidden: torch.Tensor, batch: Batch, features: FeatureSink | None = None) -> torch.Tensor:
        """``features`` takes this layer's attention mix as the tap of the layer before (``tap_via_attn_mix``)."""
        if self.ple is not None:
            hidden = _add_ple(hidden, self.ple, batch)
        block_input, inject = self.attn_hyper_connection.mix(hidden)
        if features is not None:
            features.layer_output(self._layer_id - 1, block_input)
        if self._is_linear:
            block_output = self.linear_attn.forward(block_input)
        else:
            block_output = self.self_attn.forward(block_input, batch)
        if _FUSED_HC_NORM and hidden.is_cuda:
            hidden, normed = self.attn_hyper_connection.combine_norm(hidden, block_output, inject, self.mlp_hyper_connection)
            block_input, inject = self.mlp_hyper_connection.mix_normed(normed)
            del normed
        else:
            hidden = self.attn_hyper_connection.combine(hidden, block_output, inject)
            block_input, inject = self.mlp_hyper_connection.mix(hidden)
        return self.mlp_hyper_connection.combine(hidden, self.mlp.forward(block_input), inject)

    def forward_hc_fused(self, hidden: torch.Tensor, batch: Batch, carry: list, nxt, share=None) -> torch.Tensor:
        """``forward`` with every hc combine fused into the grouped RMSNorm after it (FREETOKEN_FUSED_HC_NORM):
        ``carry`` holds this layer's attention norm of ``hidden`` from the layer before (empty: compute it here); the
        layer takes it out and leaves the normed streams for ``nxt`` (None: plain combine) in it. Normed streams live
        only until read: a 16k-token prefill chunk's are 320 MiB, held through a block they would raise the prefill peak
        by that much. ``share``: the ranks share out the streams' rows from here on (FREETOKEN_HC_SHARE)."""
        normed = carry.pop() if carry else None
        if self.ple is not None:
            assert normed is None, "the PLE adds to the streams after the combine before"
            hidden = _add_ple(hidden, self.ple, batch)
        if share is not None:
            assert normed is None, "the streams' rows are shared out before a mix"
            prefill_hooks.SHARE[0] = share
        if normed is None:
            block_input, inject = self.attn_hyper_connection.mix(hidden)
        else:
            block_input, inject = self.attn_hyper_connection.mix_normed(normed)
        del normed
        if self._is_linear:
            attn = self.linear_attn.forward
        else:
            attn = lambda x: self.self_attn.forward(x, batch)  # noqa: E731
        hidden, normed = _block_then_combine_norm(attn, block_input, hidden, inject, self.attn_hyper_connection,
                                                  self.mlp_hyper_connection)
        block_input, inject = self.mlp_hyper_connection.mix_normed(normed)
        del normed
        if nxt is None:
            return self.mlp_hyper_connection.combine(hidden, self.mlp.forward(block_input), inject)
        hidden, normed = _block_then_combine_norm(self.mlp.forward, block_input, hidden, inject,
                                                  self.mlp_hyper_connection, nxt)
        carry.append(normed)
        return hidden


class Qwen4ExpModel(BaseOP):
    def __init__(self, config: ModelConfig, *, prefix: str = "model") -> None:
        self.hc_count = config.qwen4_args.hc_count
        self.tap_via_attn_mix = config.qwen4_args.dflash_tap_via_attn_mix
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            quant_config=config.quant,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = OPList(
            [
                Qwen4ExpDecoderLayer(config, layer_id, prefix=f"{prefix}.layers.{layer_id}")
                for layer_id in range(config.num_layers)
            ]
        )
        self.hyper_connection_mixer = GatedResidual(config, use_combine=False, prefix=f"{prefix}.hyper_connection_mixer")
        # plain tuple (not an OP child), so it never shows up in the state dict
        self._ple = tuple(layer.ple for layer in self.layers.op_list if layer.ple is not None)
        self._mixes = tuple(hc for layer in self.layers.op_list for hc in (layer.attn_hyper_connection, layer.mlp_hyper_connection))
        self._mixes += (self.hyper_connection_mixer,)
        # the layer from which the ranks may share out the streams' rows (share.py): the PLE reads and writes whole ones
        self._share_from = max((i for i, layer in enumerate(self.layers.op_list) if layer.ple is not None), default=0)

    @property
    def ple_layers(self) -> List[PLELayer]:
        """The PLE layers in decoder order -- the seam the loader attaches table backends to."""
        return list(self._ple)

    def forward(self, input_ids: torch.Tensor, batch: Batch) -> torch.Tensor:
        hidden = embed_input_ids(self.embed_tokens, input_ids, batch)
        hidden = hidden.repeat(1, self.hc_count)
        meta = None
        if self._ple:
            from .ple import build_ple_metadata, commit_ngram_context

            meta = build_ple_metadata(batch, self._ple[0].args, input_ids.device)
            for ple in self._ple:  # gather the pinned-host PLE rows while the early layers run
                ple.start_prefetch(batch, meta)
        features = getattr(batch, "features", None)
        wanted = features.wanted_layers if features is not None else ()
        layers = self.layers.op_list
        if self.tap_via_attn_mix:
            assert len(layers) - 1 not in wanted, "the last layer has no next layer to tap"
        carry = []
        share = None
        if _FUSED_HC_NORM and hidden.is_cuda and not wanted:
            if _LATE_AR and _HC_INPLACE and features is None and batch.is_prefill:
                share = RowShare.of(hidden.shape[0], self._mixes)
            try:
                for i, layer in enumerate(layers):
                    if i + 1 == len(layers):
                        nxt = self.hyper_connection_mixer
                    else:
                        nxt = layers[i + 1].attn_hyper_connection if layers[i + 1].ple is None else None
                    hidden = layer.forward_hc_fused(hidden, batch, carry, nxt, share if i == self._share_from else None)
            finally:
                prefill_hooks.SHARE[0] = None
        else:
            # a draft that reads layer outputs (upstream's DFlash) gets them from the plain per-layer forward
            for i, layer in enumerate(layers):
                if self.tap_via_attn_mix:
                    hidden = layer.forward(hidden, batch, features if i - 1 in wanted else None)
                    continue
                hidden = layer.forward(hidden, batch)
                if i in wanted:
                    features.layer_output(i, hidden, num_streams=self.hc_count)
        if meta is not None and meta.is_verify:
            # the commit rolls the context by the accepted rows only
            get_global_ctx().linear_state_pool.verify_handler(PLE_NGRAM_STATE).stash(meta)
        elif meta is not None:
            # single writer: the layers only read the context, so a second PLE layer's
            # prefetch sees the un-rolled window
            commit_ngram_context(meta, getattr(batch, "fla_metadata", None))
        if share is not None and MTP_ENABLED:
            share.whole(hidden)
        if MTP_ENABLED:
            self._keep_streams(hidden, batch)
        if features is not None:
            # a draft reads the residual streams before the final mix
            features.final_hidden(hidden)
        if share is not None:
            prefill_hooks.settle(share.take_arriving())
        if carry:
            return self.hyper_connection_mixer.mix_normed(carry.pop())[0]
        return self.hyper_connection_mixer.mix(hidden)[0]

    def _keep_streams(self, hidden: torch.Tensor, batch: Batch) -> None:
        """The streams the MTP draft head reads: a prefill's by reference, a decode step's in a static buffer (the
        captured graphs write it; the engine slices it by the replayed row count)."""
        if not batch.is_decode:
            self.last_streams = hidden
            return
        buf = getattr(self, "streams_buf", None)
        if buf is None:
            assert not torch.cuda.is_current_stream_capturing(), "spec buffers must exist before the capture"
            buf = self.streams_buf = torch.empty_like(hidden)
        if buf.shape[0] < hidden.shape[0]:
            # an eager step with more rows than any captured graph: its own streams (the graphs keep writing the buffer)
            self.last_streams = hidden
            return
        buf[: hidden.shape[0]].copy_(hidden)
        self.last_streams = buf[: hidden.shape[0]]

    def decode_streams(self, rows: int) -> torch.Tensor:
        """The streams of the decode step just run: ``rows`` rows of the buffer the captured graphs write, or an eager
        step's own when it ran more rows than the buffer holds."""
        buf = self.streams_buf
        return buf[:rows] if buf.shape[0] >= rows else self.last_streams


class Qwen4ExpForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig) -> None:
        self._config = config
        self.model = Qwen4ExpModel(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
            quant_config=config.quant,
            prefix="lm_head",
            uneven=True,  # weight.py cuts lm_head.weight by vocab_shards (FREETOKEN_LMHEAD_SPLIT)
        )
        if config.mtp_layers:
            from .mtp_head import Qwen4ExpMTP

            self.mtp = Qwen4ExpMTP(config)  # the draft head (spec_decode.MTP_ENABLED)
        super().__init__()

    def load_host_tables(self, engine_config) -> int:
        """Attach the PLE n-gram table (pinned checkpoint bank, or zeros for dummy weights); returns the pinned host bytes the engine reserves from its pin budget."""
        ple_layers = self.model.ple_layers
        if not ple_layers:
            return 0
        from .ple import PinnedUVATable, ZeroTable, derive_ngram_hash_constants

        if getattr(engine_config, "use_dummy_weight", False):
            # Dummy fill leaves the int64 hash buffers garbage (a zero vocab size divides by
            # zero in the hash), so re-derive the real constants and read a zero table.
            for ple in ple_layers:
                args = ple.args
                mult, sizes, offsets = derive_ngram_hash_constants(
                    vocab_size=self._config.vocab_size,
                    ngram_size=args.ngram_size,
                    num_ngram_heads=args.num_ngram_heads,
                    ngram_vocab_size_base=args.ngram_vocab_size_base,
                    ple_layer_index=ple.ple_index,
                )
                emb = ple.ple_embedding
                emb.layer_multipliers.copy_(torch.tensor(mult, dtype=torch.int64))
                emb.ngram_heads_vocab_sizes.copy_(torch.tensor(sizes, dtype=torch.int64))
                emb.ngram_heads_offsets.copy_(torch.tensor(offsets, dtype=torch.int64))
                emb.attach_table(ZeroTable(offsets[-1] + sizes[-1], args.ngram_head_dim))
            return 0

        for ple in ple_layers:
            ple.ple_embedding.check_hash_constants()
        if engine_config.ple_backend == "disk":
            from .ple_disk import DiskRowTable, resolve_row_source

            # one WAIT node per captured graph: the flag protocol supports a single consume
            assert len(ple_layers) == 1, "disk PLE backend expects exactly one PLE layer"
            emb, args = ple_layers[0].ple_embedding, ple_layers[0].args
            # hash with the state-dict-loaded constants, the same source the pinned path reads
            constants = {
                "num_ngram_heads": args.num_ngram_heads,
                "layer_multipliers": emb.layer_multipliers.tolist(),
                "per_head_vocab_sizes": emb.ngram_heads_vocab_sizes.tolist(),
                "per_head_offsets": emb.ngram_heads_offsets.tolist(),
                "eos_token_id": args.ngram_boundary_token_id,
                "image_token_id": args.image_token_id,
            }
            rows = engine_config.decode_rows_per_req
            disk_table = DiskRowTable(
                resolve_row_source(engine_config.model_path),
                constants,
                # verify graphs stop at max_running_req requests, decode graphs at cuda_graph_max_bs
                max_graph_rows=engine_config.max_running_req * rows if rows > 1 else max(256, engine_config.cuda_graph_max_bs or 0),
                # an eager decode or verify step stages max_running_req * rows tokens, which can exceed a prefill chunk
                max_eager_tokens=max(engine_config.max_extend_tokens, engine_config.max_running_req * rows),
            )
            self._ple_table = disk_table
            for ple in ple_layers:
                ple.ple_embedding.attach_table(disk_table)
            # engine enters this around every dispatch; the graph itself never waits on the disk
            self.forward_host_ctx = disk_table.forward_host_ctx
            return 0

        from .weight import load_ple_table

        table = load_ple_table(engine_config.model_path, self._config.qwen4_args)
        self._ple_table = table  # owns the pinned HostBank; keep it alive
        for ple in ple_layers:
            ple.ple_embedding.attach_table(
                PinnedUVATable(table.bank.tensor, float(table.weight_scale))
            )
        return table.bank.nbytes

    def forward(self) -> torch.Tensor:
        batch = get_global_ctx().batch
        # the model hands its pre-mix streams to batch.features itself
        return self.lm_head.forward(self.model.forward(batch.input_ids, batch), export_hidden=False)


class Qwen4ExpForConditionalGeneration(QwenVLVisionMixin, Qwen4ExpForCausalLM):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        # rank 0 alone encodes (the engine broadcasts its embeddings): the other ranks hold no tower without FREETOKEN_VIT_SPLIT
        if config.is_multimodal and (get_tp_info().rank == 0 or SPLIT):
            assert not config.vision_config.deepstack_visual_indexes, "Qwen3.8 consumes no DeepStack features"
            self.visual = Qwen3VLVisionModel(config.vision_config, quant_config=config.quant, prefix="visual")


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpModel",
    "build_linear_mixer",
]
