"""Engine-facing config for ERNIE 5.5 Flash (``ernie5_5``), GGUF only.

Two attention groups over the same latent-KV pool row (``kv_lora_rank | qk_rope_head_dim`` = 576):

- ``mla_dsa`` (6 layers, 7/14/21/28/35/42): ``mla=True`` plus the per-token index slab
  (``index_head_dim`` 128 over ``num_index_layers`` 6, ``index_ratio`` 1), i.e. ``AttnType.DSA``
  with the ``dsa`` backend and ``DSAKVCache``. Like ``glm_moe_dsa``, attention is replicated across
  TP ranks and only the experts are sharded.
- ``hca`` (37 layers): ``mla=True`` with the 128-token window. Its KV is the window ring plus one
  KV entry per ``compress_ratio`` (128) tokens plus the request's compressor state; ``kv_layout``
  below declares that cost, and ``kv.HcaKVCache`` is the storage (``model.py`` still refuses to
  construct: the *backend* and the kernels are P2.1/P4).

Everything model-specific beyond ``ModelConfig`` rides in ``ernie55_args`` (``Ernie55Args``), which
is also what the loader (``gguf.py``) and the forward will read.

SiTU-GLU (betas 4 / 25, on every GLU site) is not one of ``layers/activation.GATED_ACTIVATIONS``:
``hidden_act="situ_glu"`` names the gate the MoE and dense kernels must add (PLAN.md P2.2), and
``gated_act_and_mul`` raises on it until then rather than computing a plain SwiGLU.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from freetoken.models.config import FullAttentionGroupConfig, ModelConfig, RotaryConfig

from .args import Ernie55Args

if TYPE_CHECKING:
    from freetoken.models.gguf.config import GgufConfigShim

# The activation every GLU site of this model uses; layers/activation.py does not know it yet.
HIDDEN_ACT = "situ_glu"


def _yarn(args: Ernie55Args) -> dict:
    """The rope scaling dict the engine reads, in the form DeepSeek-V4.1's config builds."""
    return {
        "rope_type": args.rope_scaling_type,
        "factor": args.rope_factor,
        "beta_fast": args.rope_beta_fast,
        "beta_slow": args.rope_beta_slow,
        "original_max_position_embeddings": args.rope_original_context,
    }


def parse_gguf_config(shim: GgufConfigShim) -> ModelConfig:
    """The ``ModelConfig`` of an ``ernie5_5`` GGUF: geometry, the two attention groups, the latent MoE and the mHC payload."""
    args = Ernie55Args.from_metadata(shim.metadata)
    if not args.hca_layer_ids:
        raise NotImplementedError(
            f"{shim.model_path}: no HCA layer in attention.compress_ratios, so this is not the served geometry"
        )
    if args.first_k_dense_replace >= args.num_layers:
        raise NotImplementedError(
            f"{shim.model_path}: leading_dense_block_count {args.first_k_dense_replace} leaves no MoE layer"
        )

    # The mla_dsa layers' rope: the checkpoint's own base, yarn over the 64 rotating dims of a
    # 256-wide q/k. The HCA layers rotate their compressed rows at ``compress_rope_theta``.
    dsa_rotary = RotaryConfig(
        head_dim=args.qk_head_dim,
        rotary_dim=args.qk_rope_head_dim,
        max_position=args.max_position,
        base=args.rope_theta,
        scaling=_yarn(args),
    )
    # No scaling: whether the compressed rows also ride the YaRN ramp (as DeepSeek-V4's compressors
    # do) is one of the kernel questions P0.1 has to close before the HCA path is written.
    hca_rotary = RotaryConfig(
        head_dim=args.hca_key_length,
        rotary_dim=args.qk_rope_head_dim,
        max_position=args.max_position,
        base=args.compress_rope_theta,
        scaling=None,
    )

    groups = (
        FullAttentionGroupConfig(
            name="mla_dsa",
            layer_ids=args.mla_dsa_layer_ids,
            num_kv_heads=args.num_kv_heads,
            head_dim=args.latent_dim,
            rotary_config=dsa_rotary,
            mla=True,
            index_head_dim=args.index_head_dim,
            num_index_layers=len(args.mla_dsa_layer_ids),
            index_ratio=1,  # one index key per token: the indexer ranks tokens, not blocks
        ),
        FullAttentionGroupConfig(
            name="hca",
            layer_ids=args.hca_layer_ids,
            num_kv_heads=args.num_kv_heads,
            head_dim=args.hca_key_length,
            rotary_config=hca_rotary,
            mla=True,
            # The 128-token window of the HCA backend lives in args.hca_sliding_window: this group
            # config has no window field, and the 1:128 compressed tier is not a pool yet (P2.1).
        ),
    )

    return ModelConfig(
        num_layers=args.num_layers,
        num_qo_heads=args.num_heads,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.latent_dim,
        hidden_size=args.hidden_size,
        vocab_size=shim.vocab_size,
        intermediate_size=args.dense_intermediate_size,
        hidden_act=HIDDEN_ACT,
        rms_norm_eps=args.norm_eps,
        tie_word_embeddings=bool(shim.tie_word_embeddings),
        rotary_config=dsa_rotary,
        attention_groups=groups,
        num_experts=args.num_experts,
        num_experts_per_tok=args.num_experts_per_tok,
        moe_intermediate_size=args.expert_intermediate_size,
        # the shared expert is one more expert of the same width, on the hidden size
        shared_expert_intermediate_size=args.expert_intermediate_size,
        norm_topk_prob=args.norm_topk_prob,
        model_type=shim.model_type,
        architectures=list(shim.architectures),
        moe_enabled=True,
        expert_quant="gguf",
        first_k_dense_replace=args.first_k_dense_replace,
        n_shared_experts=args.n_shared_experts,
        routed_scaling_factor=args.routed_scaling_factor,
        n_group=args.n_group,
        topk_group=args.topk_group,
        attn_sm_scale=args.qk_head_dim**-0.5,
        has_router_bias=True,  # exp_probs_b.bias: selection only
        ernie55_args=args,
    )


@dataclasses.dataclass(frozen=True)
class KVLayout:
    """What the two geometries' KV costs, in bytes, per token of history and per request (W1).

    ``hca`` holds a ``window``-token row ring and the compressor's fp32 ``kv|score`` state *per request*
    -- the live window only, never the history -- plus one row per ``ratio`` tokens of history. Its row is the
    rotated kv latent alone (``kv_lora_rank``: K == V, no separate k_pe).
    ``dsa`` holds one latent row (``kv_lora_rank | qk_rope_head_dim``) and one index row per token, per
    layer: those six layers are what make a conversation's cost linear in its length.
    """

    hca_layers: int
    dsa_layers: int
    window: int
    ratio: int
    hca_row_bytes: int  # the rotated kv latent, kv_lora_rank at bf16
    dsa_row_bytes: int  # kv_lora_rank | qk_rope_head_dim at bf16
    state_bytes: int  # one compressor slot: kv | score, fp32
    index_row_bytes: int  # index_head_dim at bf16

    @property
    def hca_per_token(self) -> int:
        """One compressed row per ``ratio`` tokens of history (a floor, as the tier is block-granular)."""
        return self.hca_row_bytes // self.ratio

    @property
    def dsa_per_token(self) -> int:
        return self.dsa_row_bytes + self.index_row_bytes

    def per_request_bytes(self) -> int:
        """The fixed cost of a conversation: the window ring and the compressor state, all HCA layers."""
        return self.hca_layers * self.window * (self.hca_row_bytes + self.state_bytes)

    def history_bytes(self, tokens: int) -> int:
        return tokens * (self.hca_layers * self.hca_per_token + self.dsa_layers * self.dsa_per_token)

    def total_bytes(self, tokens: int, *, requests: int = 1) -> int:
        return requests * self.per_request_bytes() + self.history_bytes(tokens)


def kv_layout(args: Ernie55Args) -> KVLayout:
    """The declared KV cost of the release's geometry, from the args an ``ernie5_5`` GGUF carries."""
    return KVLayout(
        hca_layers=len(args.hca_layer_ids),
        dsa_layers=len(args.mla_dsa_layer_ids),
        window=args.hca_sliding_window,
        ratio=args.compress_ratio(args.hca_layer_ids[0]),
        hca_row_bytes=args.kv_lora_rank * 2,
        dsa_row_bytes=(args.kv_lora_rank + args.qk_rope_head_dim) * 2,
        state_bytes=2 * args.kv_lora_rank * 4,
        index_row_bytes=args.index_head_dim * 2,
    )


__all__ = ["HIDDEN_ACT", "KVLayout", "kv_layout", "parse_gguf_config"]
