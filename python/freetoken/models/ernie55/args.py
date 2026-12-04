"""ERNIE 5.5 Flash (``ernie5_5``) hyperparameters, read straight from a llama.cpp GGUF's metadata.

One text backbone of 43 decoder layers in two attention geometries, both latent-KV MLA with 64
heads and one shared latent row:

- ``hca`` (``compress_ratios`` > 0, 37 layers): compressed-KV attention. q goes down to
  ``q_lora_rank`` and back up to 64 heads of ``kv_lora_rank`` (512); the stored row is
  ``attention.key_length`` (576 = ``kv_lora_rank`` 512 | ``qk_rope_head_dim`` 64), the rope part
  shared by every head. There is no ``kv_b_proj``: the ``linear_kv`` row *is* the value. The layer
  pools every ``compress_ratio`` (128) tokens into one entry
  (``attn_compressor_{kv,gate,norm,ape}``, the ``ape`` holding one positional embedding per slot of
  the block), attends its own 128-token window plus those entries, and writes its output through a
  grouped gated projection (``output_group_count`` x ``output_lora_rank``) mixed by VHA.
- ``mla_dsa`` (``compress_ratios`` 0, layers 7/14/21/28/35/42): plain MLA with the ``glm_moe_dsa``
  geometry (q_lora 1024, kv_lora 512, qk 192 nope | 64 rope, v 256) plus a Lightning-style indexer
  (64 heads x 128, keeping the top 2048 rows of the history).

Every layer runs 4 hyper-connection residual streams (mHC, 20 Sinkhorn iterations), 512
sigmoid-routed experts top-10 in a 2048-wide latent space plus one 2048-wide shared SiTU-GLU
expert; layer 0 is a dense 14336-wide MLP. The head mixes the four streams, norms, projects and
applies MultiMax to the fp32 logits.

Field spellings follow the GGUF keys (``ernie5_5.*``). Nothing is read from a HF ``config.json``:
the only checkpoint this family serves is the GGUF.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

# GGUF ``general.architecture`` of the family, and the prefix of every key read below.
ARCH = "ernie5_5"

# Layer kinds, derived from ``attention.compress_ratios``: a positive ratio is an HCA layer that
# pools ``ratio`` tokens into one KV entry, 0 is an mla_dsa layer (its own indexer, per-token KV).
HCA_LAYER = "hca"
MLA_DSA_LAYER = "mla_dsa"

# ``attention.compress_ratios`` value of a layer with no compressor.
_NO_COMPRESSION = 0

_MISSING = object()


def layer_kind(compress_ratio: int) -> str:
    """``HCA_LAYER`` for a pooling layer, ``MLA_DSA_LAYER`` for the one that indexes the history."""
    if compress_ratio > 0:
        return HCA_LAYER
    if compress_ratio == _NO_COMPRESSION:
        return MLA_DSA_LAYER
    raise ValueError(f"attention.compress_ratios entry {compress_ratio} is not a ratio")


@dataclass(frozen=True)
class Ernie55Args:
    # ---- backbone ----
    num_layers: int
    hidden_size: int
    dense_intermediate_size: int  # layer 0's MLP width
    num_heads: int
    num_kv_heads: int  # 1: both geometries store a single latent row per token
    norm_eps: float
    # ---- rope ----
    rope_theta: float  # the mla_dsa layers' base
    compress_rope_theta: float  # the HCA layers' base, for the rotation of the compressed rows
    rope_scaling_type: str
    rope_factor: float
    rope_original_context: int
    rope_beta_fast: float
    rope_beta_slow: float
    max_position: int  # context_length: the longest sequence the plan covers
    # ---- MLA (the mla_dsa layers) ----
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    # ---- HCA (the compressed layers) ----
    hca_sliding_window: int  # the window each HCA layer always attends, in tokens
    compress_ratios: tuple[int, ...]
    # ---- grouped output projection ----
    output_group_count: int
    output_lora_rank: int
    # ---- indexer (the mla_dsa layers) ----
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    # ---- latent MoE ----
    num_experts: int
    num_experts_per_tok: int
    n_group: int
    topk_group: int
    gating_func: int  # llama.cpp's ExpertGatingFuncType of the router
    n_shared_experts: int
    expert_intermediate_size: int
    latent_size: int  # the width the routed experts run in
    norm_topk_prob: bool
    routed_scaling_factor: float
    first_k_dense_replace: int
    # ---- activation (SiTU-GLU, on every GLU site) ----
    situ_beta: float
    situ_linear_beta: float
    # ---- mHC hyper-connections ----
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    # ---- head (values verbatim: their layout is not settled, see the docstring of ``logit_multimax``) ----
    logit_multimax: tuple[float, ...]

    @property
    def qk_head_dim(self) -> int:
        """Row width of the mla_dsa q/k: ``qk_nope_head_dim | qk_rope_head_dim`` (256)."""
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def latent_dim(self) -> int:
        """Width of one stored latent row, in both geometries: ``kv_lora_rank | qk_rope_head_dim``."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def hca_key_length(self) -> int:
        """The HCA stored row (``attention.key_length``): ``kv_lora_rank`` | the 64-dim rope, which the heads share."""
        return self.latent_dim

    @property
    def hca_v_head_dim(self) -> int:
        """The HCA value width: the ``linear_kv`` row itself, which is why the layer has no ``kv_b_proj``."""
        return self.kv_lora_rank

    @property
    def layer_kinds(self) -> tuple[str, ...]:
        return tuple(layer_kind(r) for r in self.compress_ratios)

    @property
    def hca_layer_ids(self) -> tuple[int, ...]:
        return tuple(i for i, k in enumerate(self.layer_kinds) if k == HCA_LAYER)

    @property
    def mla_dsa_layer_ids(self) -> tuple[int, ...]:
        return tuple(i for i, k in enumerate(self.layer_kinds) if k == MLA_DSA_LAYER)

    def kind(self, layer_id: int) -> str:
        return self.layer_kinds[layer_id]

    def compress_ratio(self, layer_id: int) -> int:
        return self.compress_ratios[layer_id]

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any]) -> "Ernie55Args":
        """Parse a GGUF's ``general.*`` / ``ernie5_5.*`` metadata; a missing key is a ``KeyError`` naming it."""

        def kv(key: str, default: Any = _MISSING) -> Any:
            name = f"{ARCH}.{key}"
            if name in metadata:
                return metadata[name]
            if default is _MISSING:
                raise KeyError(f"GGUF metadata has no {name!r}")
            return default

        num_layers = int(kv("block_count"))
        hidden_size = int(kv("embedding_length"))
        num_heads = int(kv("attention.head_count"))
        num_kv_heads = int(kv("attention.head_count_kv"))
        if num_kv_heads != 1:
            # Both geometries keep one latent row per token (MLA); a file with separate KV heads is
            # not ERNIE's attention.
            raise NotImplementedError(f"{ARCH}: {num_kv_heads} latent KV heads, both ERNIE geometries keep 1")

        rope_dim = int(kv("rope.dimension_count"))
        kv_lora_rank = int(kv("attention.kv_lora_rank"))
        key_length = int(kv("attention.key_length"))
        if key_length != kv_lora_rank + rope_dim:
            raise ValueError(
                f"{ARCH}: attention.key_length {key_length} is not kv_lora_rank {kv_lora_rank} + "
                f"rope.dimension_count {rope_dim}; the HCA row is ckv | kpe and its value is the ckv half"
            )
        qk_head_dim = int(kv("attention.key_length_mla"))
        v_head_dim = int(kv("attention.value_length_mla"))
        if qk_head_dim <= rope_dim:
            raise ValueError(f"{ARCH}: attention.key_length_mla {qk_head_dim} does not hold the {rope_dim}-dim rope")
        if v_head_dim != qk_head_dim:
            # The MLA up-projection feeds one generic-MHA head width (as glm_moe_dsa's args assert).
            raise NotImplementedError(
                f"{ARCH}: attention.value_length_mla {v_head_dim} differs from key_length_mla {qk_head_dim}"
            )

        compress_ratios = tuple(int(r) for r in kv("attention.compress_ratios"))
        if len(compress_ratios) != num_layers:
            raise ValueError(
                f"{ARCH}: attention.compress_ratios has {len(compress_ratios)} entries for {num_layers} layers"
            )

        scaling_type = str(kv("rope.scaling.type"))
        if scaling_type != "yarn":
            raise NotImplementedError(f"{ARCH}: rope scaling {scaling_type!r} is not served, ERNIE ships yarn")

        gating_func = int(kv("expert_gating_func"))
        from freetoken.third_party.gguf.constants import ExpertGatingFuncType

        if gating_func != int(ExpertGatingFuncType.SIGMOID):
            raise NotImplementedError(
                f"{ARCH}: expert gating function {gating_func} is not served, ERNIE routes its experts with sigmoid"
            )

        return cls(
            num_layers=num_layers,
            hidden_size=hidden_size,
            dense_intermediate_size=int(kv("feed_forward_length")),
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            norm_eps=float(kv("attention.layer_norm_rms_epsilon")),
            rope_theta=float(kv("rope.freq_base")),
            compress_rope_theta=float(kv("attention.compress_rope_freq_base")),
            rope_scaling_type=scaling_type,
            rope_factor=float(kv("rope.scaling.factor")),
            rope_original_context=int(kv("rope.scaling.original_context_length")),
            rope_beta_fast=float(kv("rope.scaling.yarn_beta_fast")),
            rope_beta_slow=float(kv("rope.scaling.yarn_beta_slow")),
            max_position=int(kv("context_length")),
            q_lora_rank=int(kv("attention.q_lora_rank")),
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_head_dim - rope_dim,
            qk_rope_head_dim=rope_dim,
            v_head_dim=v_head_dim,
            hca_sliding_window=int(kv("attention.sliding_window")),
            compress_ratios=compress_ratios,
            output_group_count=int(kv("attention.output_group_count")),
            output_lora_rank=int(kv("attention.output_lora_rank")),
            index_n_heads=int(kv("attention.indexer.head_count")),
            index_head_dim=int(kv("attention.indexer.key_length")),
            index_topk=int(kv("attention.indexer.top_k")),
            num_experts=int(kv("expert_count")),
            num_experts_per_tok=int(kv("expert_used_count")),
            n_group=int(kv("expert_group_count")),
            topk_group=int(kv("expert_group_used_count")),
            gating_func=gating_func,
            n_shared_experts=int(kv("expert_shared_count")),
            expert_intermediate_size=int(kv("expert_feed_forward_length")),
            latent_size=int(kv("expert_latent_length")),
            norm_topk_prob=bool(kv("expert_weights_norm")),
            # The Preview writes no expert_weights_scale: the router's per-expert factor is the only
            # scaling, applied after renormalization.
            routed_scaling_factor=float(kv("expert_weights_scale", 1.0)),
            first_k_dense_replace=int(kv("leading_dense_block_count")),
            situ_beta=float(kv("activation.situ_beta")),
            situ_linear_beta=float(kv("activation.situ_linear_beta")),
            hc_mult=int(kv("hyper_connection.count")),
            hc_sinkhorn_iters=int(kv("hyper_connection.sinkhorn_iterations")),
            hc_eps=float(kv("hyper_connection.epsilon")),
            # Verbatim. The official checkpoint keeps MultiMax as two [4] vectors (four ranges then
            # four factors, `multimax_ranges` / `multimax_ts`) and this file's eight values do not
            # match those, so the split is NOT assumed here: the head stays unimplemented until the
            # layout is settled against the goldens (PLAN.md P2.5).
            logit_multimax=tuple(float(v) for v in kv("logit_multimax")),
        )


__all__ = ["ARCH", "HCA_LAYER", "MLA_DSA_LAYER", "Ernie55Args", "layer_kind"]
