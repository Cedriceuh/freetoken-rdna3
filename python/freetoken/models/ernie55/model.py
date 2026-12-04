"""Engine model for ERNIE 5.5 Flash (``ernie5_5``): the block and the head, assembled from the family's modules.

One decoder layer (``Ernie55Block``) carries this model's whole shape: four mHC residual streams around both
half-layers, an attention backend picked by layer kind (HCA in ``hca.py``, MLA-DSA in ``attention.py``), a dense or
latent-MoE FFN (``moe.py``). ``Ernie55Head`` reduces the streams, norms, projects with the untied head and applies
MultiMax. The formulas are ``WORK/SPEC.md`` §2, and the decisions the served oracle (llama.cpp PR #31925) settles
are its §4(f): no per-head norm on the HCA query, no Hadamard in the indexer, the compressed rows stored in bf16
(no fp8 re-round).

This is the correctness path, not the served one: eager torch, batch 1, no kernels, no KV pool and no expert tier.
It exists so a layer of the real GGUF can be diffed stage by stage against the CPU reference
(``work/ernie55/ref/model.py``, harness ``work/ernie55/tools/layer_parity.py``). The state dict is exactly
``gguf.tensor_map``'s, so a block loads with ``load_state_dict(..., strict=True)`` and no renaming, and a block
allocates its parameters uninitialized (``torch.empty``): every weight comes from the file.

``serving.py`` holds the engine hooks, which still refuse to build (``PLAN.md`` P2/P3); this file re-exports the
module-level names the tests and the parity harness reach for.
"""

from __future__ import annotations

import torch
from torch import nn

from .args import Ernie55Args
from .attention import DsaAttention, build_attention
from .hca import HcaAttention
from .mhc import mhc_head, mhc_post, mhc_pre
from .moe import DenseMlp, SparseMoE
from .ops import (  # Linear/Weight are the block's, the rest are the public re-exports below
    Linear,
    Weight,
    inv_freq_plain,
    inv_freq_yarn,
    multimax,
    rms_norm,
    rope_gptj,
    rope_neox,
    situ_glu,
)
from .serving import Ernie55ForCausalLM


class Ernie55Block(nn.Module):
    """One decoder layer: mHC -> attention -> mHC -> FFN -> mHC, in the order of §2.1.

    ``forward`` takes the four residual streams ``[T, hc_mult, hidden]`` and returns them; ``trace``
    collects the stage outputs under the CPU reference's own names, which is what the parity harness
    compares (``work/ernie55/tools/layer_parity.py``).
    """

    def __init__(self, args: Ernie55Args, layer_id: int) -> None:
        super().__init__()
        if not 0 <= layer_id < args.num_layers:
            raise ValueError(f"layer {layer_id} is not one of the model's {args.num_layers}")
        self.layer_id = layer_id
        self.mult = args.hc_mult
        self.eps = args.norm_eps
        self.hc_eps = args.hc_eps
        self.hc_iters = args.hc_sinkhorn_iters
        # the block's docstring keeps the two geometries apart; the kind comes from compress_ratios (§3-15)
        self.attn_norm = Weight(args.hidden_size)
        self.ffn_norm = Weight(args.hidden_size)
        mixes = 2 * self.mult + self.mult * self.mult
        flat = self.mult * args.hidden_size
        for half in ("attn", "ffn"):
            setattr(self, f"hc_{half}_fn", Weight(mixes, flat))
            setattr(self, f"hc_{half}_base", Weight(mixes))
            setattr(self, f"hc_{half}_scale", Weight(3))
        self.attn = build_attention(args, layer_id)  # HCA or MLA-DSA, from compress_ratios (§3-15)
        if layer_id < args.first_k_dense_replace:
            self.ffn = DenseMlp(args)
        else:
            self.ffn = SparseMoE(args)
        self._rope(args)

    def _rope(self, args: Ernie55Args) -> None:
        """The layer's three tables: HCA's YaRN map (theta 1.6e5 x 16) and the DSA/indexer plain ones (§3-2)."""
        rope_dim = args.qk_rope_head_dim
        yarn = inv_freq_yarn(
            rope_dim,
            args.compress_rope_theta,
            args.rope_factor,
            args.rope_original_context,
            args.rope_beta_fast,
            args.rope_beta_slow,
        )
        plain = inv_freq_plain(rope_dim, args.rope_theta)
        self.register_buffer("inv_rope", yarn, persistent=False)
        self.register_buffer("inv_rope_plain", plain, persistent=False)
        # the indexer rotates the first qk_rope_head_dim dims of its 128 with the same plain map (§3-1)
        self.register_buffer("inv_rope_index", inv_freq_plain(args.qk_rope_head_dim, args.rope_theta), persistent=False)

    def forward(
        self,
        streams: torch.Tensor,
        pos: torch.Tensor | None = None,
        *,
        expert_of: ExpertLookup | None = None,
        trace: dict | None = None,
    ) -> torch.Tensor:
        tokens = streams.shape[0]
        if pos is None:
            pos = torch.arange(tokens, dtype=I64, device=streams.device)
        half = dict(mult=self.mult, eps=self.hc_eps, iters=self.hc_iters, trace=trace)

        x_in, post, mix = mhc_pre(
            streams, self.hc_attn_fn.weight, self.hc_attn_base.weight, self.hc_attn_scale.weight,
            prefix="hc_attn_", **half,
        )
        normed = rms_norm(x_in, self.attn_norm.weight, self.eps)
        if trace is not None:
            trace["attn_norm"] = normed.detach()
        if isinstance(self.attn, HcaAttention):
            y = self.attn(normed, pos, self.inv_rope, trace)
        else:
            y = self.attn(normed, pos, self.inv_rope_plain, self.inv_rope_index, trace)
        streams = mhc_post(streams, y, post, mix)
        if trace is not None:
            trace["attn_out"] = y.detach()
            trace["attn_streams"] = streams.detach()

        x_in, post, mix = mhc_pre(
            streams, self.hc_ffn_fn.weight, self.hc_ffn_base.weight, self.hc_ffn_scale.weight,
            prefix="hc_ffn_", **half,
        )
        normed = rms_norm(x_in, self.ffn_norm.weight, self.eps)
        y = self.ffn(normed, expert_of, trace) if isinstance(self.ffn, SparseMoE) else self.ffn(normed)
        streams = mhc_post(streams, y, post, mix)
        if trace is not None:
            trace["ffn_norm"] = normed.detach()
            trace["ffn_out"] = y.detach()
            trace["l_out"] = streams.detach()
        return streams


class Ernie55Head(nn.Module):
    """The 4 streams' final reduce, the norm, the untied head and MultiMax (§2.2, §2.8).

    MultiMax runs on the fp32 logits before argmax **and** before sampling: with the served parameters
    it is a learned temperature whose slope turns negative only near x = 21.6.
    """

    def __init__(self, args: Ernie55Args, vocab_size: int) -> None:
        super().__init__()
        self.eps = args.hc_eps
        self.mult = args.hc_mult
        self.hc_head_fn = Weight(args.hc_mult, args.hc_mult * args.hidden_size)
        self.hc_head_base = Weight(args.hc_mult)
        self.hc_head_scale = Weight(1)
        self.norm = Weight(args.hidden_size)
        self.lm_head = Linear(vocab_size, args.hidden_size)
        self.register_buffer("multimax_params", torch.tensor(args.logit_multimax, dtype=torch.float64), persistent=False)

    def mix_streams(self, streams: torch.Tensor) -> torch.Tensor:
        return mhc_head(
            streams, self.hc_head_fn.weight, self.hc_head_base.weight, self.hc_head_scale.weight, eps=self.eps
        )

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        hidden = rms_norm(self.mix_streams(streams), self.norm.weight, self.eps)
        logits = self.lm_head(hidden).float()
        params = self.multimax_params.to(logits.dtype)
        return multimax(logits, params[:4], params[4:])

__all__ = [
    "DenseMlp",
    "DsaAttention",
    "Ernie55Block",
    "Ernie55ForCausalLM",
    "Ernie55Head",
    "HcaAttention",
    "SparseMoE",
    "inv_freq_plain",
    "inv_freq_yarn",
    "mhc_head",
    "mhc_post",
    "mhc_pre",
    "multimax",
    "rms_norm",
    "rope_gptj",
    "rope_neox",
    "situ_glu",
]
