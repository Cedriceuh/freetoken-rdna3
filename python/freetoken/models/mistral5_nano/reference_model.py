"""Assembled CPU reference model for Mistral 5 Nano (N0.7e).

Builds the 40-block decoder from a ``Mistral5Args`` layout and a state dict keyed by
the names produced by ``map_weight_name`` (``model.layers.<block>.*``), using the
pure-torch ops in ``reference.py``. Routed experts come from per-block expert banks.
The same primitives drive the trunk, a dense-FFN block, a shortcut-MoE block and the
single-block MTP drafter skeleton.

Switches mirror the open precision questions: ``dense_mxfp8`` (stored BF16 weight vs
reference MXFP8 W8A8), ``kv_fp8`` (bf16 KV vs 528-byte fp8_ds_mla rows) and
``indexer_fp8`` (bf16 vs FP8 indexer). Defaults are the reference configuration.
This is an oracle for parity tests and goldens, not the served path.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch

from .args import Mistral5Args
from .reference import (
    dense_mlp,
    embed_three_streams,
    gdp_mixer,
    linear_dense,
    lm_head_logits_fp32,
    moe_mlp_forward,
    read_fp8_ds_mla_rows,
    rms_norm,
    sdsa_indexer,
    sdsa_topk,
    sparse_mqa_attention,
    wide_residual_read,
    wide_residual_readout,
    wide_residual_write,
    write_fp8_ds_mla_rows,
)


def _t(state: Mapping[str, torch.Tensor], name: str) -> torch.Tensor:
    try:
        return state[name]
    except KeyError:
        raise KeyError(f"reference model state dict is missing {name!r}") from None


def sdsa_forward(
    hidden: torch.Tensor,
    state: Mapping[str, torch.Tensor],
    prefix: str,
    *,
    num_heads: int,
    head_dim: int,
    index_n_heads: int,
    index_head_dim: int,
    index_topk: int,
    indexer_norm_eps: float,
    dense_mxfp8: bool,
    kv_fp8: bool,
    indexer_fp8: bool,
    q_amax_floor: float = 0.0,
    k_amax_floor: float = 0.0,
    kv_scale_floor: float = 0.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """SDSA attention layer (QKV MXFP8/BF16 proj, indexer, topk, sparse MQA, o_proj)."""
    t_len = hidden.shape[0]
    q = linear_dense(
        hidden, _t(state, f"{prefix}.wq.weight"), state.get(f"{prefix}.wq.qscale_weight"),
        mxfp8=dense_mxfp8,
    )
    k = linear_dense(
        hidden, _t(state, f"{prefix}.wk.weight"), state.get(f"{prefix}.wk.qscale_weight"),
        mxfp8=dense_mxfp8,
    )
    v = linear_dense(
        hidden, _t(state, f"{prefix}.wv.weight"), state.get(f"{prefix}.wv.qscale_weight"),
        mxfp8=dense_mxfp8,
    )
    assert q.shape == (t_len, num_heads * head_dim)
    assert k.shape == (t_len, head_dim) and v.shape == (t_len, head_dim)
    qh = q.view(t_len, num_heads, head_dim)

    idx = sdsa_indexer(
        hidden,
        q_input_norm_weight=_t(state, f"{prefix}.indexer.q_input_norm.weight"),
        q_input_norm_bias=_t(state, f"{prefix}.indexer.q_input_norm.bias"),
        wq_b=_t(state, f"{prefix}.indexer.wq_b.weight"),
        qscale_wq_b=state.get(f"{prefix}.indexer.wq_b.qscale_weight"),
        wk=_t(state, f"{prefix}.indexer.wk.weight"),
        weights_proj=_t(state, f"{prefix}.indexer.weights_proj.weight"),
        k_norm_weight=_t(state, f"{prefix}.indexer.k_norm.weight"),
        k_norm_bias=_t(state, f"{prefix}.indexer.k_norm.bias"),
        n_heads=index_n_heads,
        head_dim=index_head_dim,
        q_amax_floor=q_amax_floor,
        k_amax_floor=k_amax_floor,
        norm_eps=indexer_norm_eps,
        hidden_norm_eps=indexer_norm_eps,
        mxfp8_wq_b=dense_mxfp8,
        fp8=indexer_fp8,
    )
    indices = sdsa_topk(idx["logits"], topk=index_topk)
    if kv_fp8:
        rows = write_fp8_ds_mla_rows(k, v, scale_floor=kv_scale_floor)
        kd, vd, _ = read_fp8_ds_mla_rows(rows)
    else:
        kd, vd = k, v
    attn_out, lse = sparse_mqa_attention(
        qh, kd, vd, indices, scale=head_dim**-0.5, out_dtype=torch.bfloat16
    )
    out = linear_dense(
        attn_out.reshape(t_len, num_heads * head_dim),
        _t(state, f"{prefix}.wo.weight"),
        state.get(f"{prefix}.wo.qscale_weight"),
        mxfp8=dense_mxfp8,
    )
    return out, {
        "indexer_logits": idx["logits"],
        "topk_indices": indices,
        "lse": lse,
    }


def _gdp_forward(
    hidden: torch.Tensor,
    state: Mapping[str, torch.Tensor],
    prefix: str,
    *,
    args: Mistral5Args,
    eps: float,
) -> torch.Tensor:
    res = gdp_mixer(
        hidden,
        wq=_t(state, f"{prefix}.wq.weight"),
        wk=_t(state, f"{prefix}.wk.weight"),
        wv=_t(state, f"{prefix}.wv.weight"),
        wo_gate=_t(state, f"{prefix}.wo_gate.weight"),
        w_beta=_t(state, f"{prefix}.w_beta.weight"),
        w_decay=_t(state, f"{prefix}.w_decay.weight"),
        q_conv1d=_t(state, f"{prefix}.q_conv1d.weight"),
        k_conv1d=_t(state, f"{prefix}.k_conv1d.weight"),
        v_conv1d=_t(state, f"{prefix}.v_conv1d.weight"),
        A_log=_t(state, f"{prefix}.A_log").float(),
        dt_bias=_t(state, f"{prefix}.dt_bias").float(),
        o_norm=_t(state, f"{prefix}.o_norm.weight"),
        wo=_t(state, f"{prefix}.o_proj.weight"),
        num_heads=args.gdp_n_qk_heads,
        num_householder=args.gdp_num_householder,
        head_k_dim=args.gdp_qk_head_dim,
        head_v_dim=args.gdp_v_head_dim,
        eps=eps,
        conv_kernel_dim=args.gdp_conv_kernel,
    )
    return res["output"]


def forward_block(
    streams: torch.Tensor,
    block: int,
    state: Mapping[str, torch.Tensor],
    args: Mistral5Args,
    *,
    expert_banks: Mapping[int, Mapping[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]],
    dense_mxfp8: bool = True,
    kv_fp8: bool = True,
    indexer_fp8: bool = True,
    max_forget: float | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """One decoder block on the 3-stream wide residual (reference model.py order)."""
    spec = args.layer_specs[block]
    eps = args.rms_norm_eps
    forget = args.wide_residual_max_forget if max_forget is None else max_forget
    p = f"model.layers.{block}"
    attn_prefix = f"{p}.self_attn"
    attn_read = _t(state, f"{p}.attention_wide_residual.read_logit")
    attn_write = _t(state, f"{p}.attention_wide_residual.write_logit")
    attn_ret = _t(state, f"{p}.attention_wide_residual.retention_logit")

    normed = wide_residual_read(
        streams, attn_read, _t(state, f"{p}.input_layernorm.weight"), eps
    )
    dbg: dict[str, Any] = {"block": block, "mixer": spec.mixer, "ffn": spec.ffn}
    if spec.is_gdp:
        mixer_update = _gdp_forward(normed, state, attn_prefix, args=args, eps=eps)
    else:
        mixer_update, sdsa_dbg = sdsa_forward(
            normed,
            state,
            attn_prefix,
            num_heads=args.num_attention_heads,
            head_dim=args.head_dim,
            index_n_heads=args.index_n_heads,
            index_head_dim=args.index_head_dim,
            index_topk=args.index_topk,
            indexer_norm_eps=args.indexer_norm_eps,
            dense_mxfp8=dense_mxfp8,
            kv_fp8=kv_fp8,
            indexer_fp8=indexer_fp8,
            q_amax_floor=args.dsa_fp8_indexer_q_amax_floor,
            k_amax_floor=args.dsa_fp8_indexer_k_amax_floor,
            kv_scale_floor=args.dsa_fp8_kv_cache_scale_floor,
        )
        dbg["indices"] = sdsa_dbg["topk_indices"]

    if not spec.has_ffn:
        streams = wide_residual_write(
            streams, mixer_update, attn_write, attn_ret, forget
        )
        return streams, dbg

    ffn_read = _t(state, f"{p}.ffn_wide_residual.read_logit")
    ffn_write = _t(state, f"{p}.ffn_wide_residual.write_logit")
    ffn_ret = _t(state, f"{p}.ffn_wide_residual.retention_logit")
    ffn_norm = _t(state, f"{p}.post_attention_layernorm.weight")

    if spec.is_moe:
        # Routed branch reads the pre-mixer streams; shared branch reads post-mixer.
        routed_normed = wide_residual_read(
            streams,
            _t(state, f"{p}.mlp.shortcut_wide_residual.read_logit"),
            _t(state, f"{p}.mlp.shortcut_norm.weight"),
            eps,
        )
        streams_mid = wide_residual_write(
            streams, mixer_update, attn_write, attn_ret, forget
        )
        ffn_input = wide_residual_read(streams_mid, ffn_read, ffn_norm, eps)
        bank = expert_banks.get(block, {})
        mp = f"{p}.mlp"
        res = moe_mlp_forward(
            routed_normed,
            ffn_input,
            gate_weight=_t(state, f"{mp}.gate.weight"),
            router_biases=_t(state, f"{mp}.router_biases"),
            routed_expert_down_proj=_t(state, f"{mp}.routed_expert_down_proj.weight"),
            routed_expert_norm_weight=_t(state, f"{mp}.routed_expert_norm.weight"),
            routed_expert_up_proj=_t(state, f"{mp}.routed_expert_up_proj.weight"),
            expert_w1={e: (v[0], v[1]) for e, v in bank.items()},
            expert_w2={e: (v[2], v[3]) for e, v in bank.items()},
            shared_w1=_t(state, f"{mp}.shared_experts.w1.weight"),
            shared_w2=_t(state, f"{mp}.shared_experts.w2.weight"),
            shared_qscale1=state.get(f"{mp}.shared_experts.w1.qscale_weight"),
            shared_qscale2=state.get(f"{mp}.shared_experts.w2.qscale_weight"),
            topk=args.num_experts_per_tok,
            routed_scale=args.routed_scaling_factor,
            bias_space=args.router_bias_space,
            clamp_scale=args.activation_tanh_clamp_scale,
            eps=eps,
            mxfp8_shared=dense_mxfp8,
            act_quant=True,
        )
        update = res["update"]
        dbg["router_ids"] = res["topk_ids"]
    else:
        streams_mid = wide_residual_write(
            streams, mixer_update, attn_write, attn_ret, forget
        )
        ffn_input = wide_residual_read(streams_mid, ffn_read, ffn_norm, eps)
        mp = f"{p}.mlp"
        update = dense_mlp(
            ffn_input,
            _t(state, f"{mp}.w1.weight"),
            _t(state, f"{mp}.w2.weight"),
            state.get(f"{mp}.w1.qscale_weight"),
            state.get(f"{mp}.w2.qscale_weight"),
            mxfp8=dense_mxfp8,
            clamp_scale=args.activation_tanh_clamp_scale,
            round_before_square=False,
        )
    streams = wide_residual_write(
        streams_mid, update, ffn_write, ffn_ret, forget
    )
    return streams, dbg


def forward_model(
    input_ids: torch.Tensor,
    state: Mapping[str, torch.Tensor],
    args: Mistral5Args,
    *,
    expert_banks: Mapping[int, Mapping[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]],
    dense_mxfp8: bool = True,
    kv_fp8: bool = True,
    indexer_fp8: bool = True,
    max_forget: float | None = None,
) -> dict[str, Any]:
    """Full CPU reference forward on a token id sequence [T].

    Returns logits [T, vocab] fp32, final hidden [T, hidden] bf16, and per-block debug
    entries (topk ids / indexer indices for the SDSA blocks). Deterministic on CPU.
    """
    input_ids = input_ids.to(torch.long)
    streams = embed_three_streams(input_ids, _t(state, "model.embed_tokens.weight"), 3)
    debug: list[dict[str, Any]] = []
    for block in range(args.num_layers):
        streams, dbg = forward_block(
            streams,
            block,
            state,
            args,
            expert_banks=expert_banks,
            dense_mxfp8=dense_mxfp8,
            kv_fp8=kv_fp8,
            indexer_fp8=indexer_fp8,
            max_forget=max_forget,
        )
        debug.append(dbg)
    hidden = wide_residual_readout(
        streams,
        _t(state, "model.wide_residual_readout.read_logit"),
        _t(state, "model.norm.weight"),
        args.rms_norm_eps,
    )
    logits = lm_head_logits_fp32(hidden, _t(state, "lm_head.weight"))
    return {"logits": logits, "hidden": hidden, "debug": debug}


def mtp_forward(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    state: Mapping[str, torch.Tensor],
    args: Mistral5Args,
    *,
    experts: Mapping[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    lm_head_weight: torch.Tensor | None = None,
    dense_mxfp8: bool = True,
    max_forget: float = 0.1,
) -> dict[str, Any]:
    """MTP depth-1 block skeleton (one physical block; P4 chains 3 draft steps).

    State keys are prefixed ``mtp.``: norm_e/norm_h/norm, eagle_linear.weight and
    qscale_weight, layers.0.{attention_norm,ffn_norm,shortcut_norm}.weight, the
    SDSA self_attn keys (same names as a trunk layer) and the MoE mlp keys. MTP
    attention uses bf16 KV (per ``mtp.dsa.fp8_kv_cache=false``) and its own indexer.
    The block has plain pre-norm residuals (no wide residual); routed reads
    shortcut_norm(x) on the pre-attention residual, shared reads post-attn norm.
    Returns draft hidden (post mtp.norm) and fp32 logits from the shared lm_head.
    """
    eps = args.rms_norm_eps
    if lm_head_weight is None:
        lm_head_weight = _t(state, "lm_head.weight")
    e = rms_norm(inputs_embeds, _t(state, "mtp.norm_e.weight"), eps)
    h = rms_norm(hidden_states, _t(state, "mtp.norm_h.weight"), eps)
    x = linear_dense(
        torch.cat([e, h], dim=-1),
        _t(state, "mtp.eagle_linear.weight"),
        state.get("mtp.eagle_linear.qscale_weight"),
        mxfp8=dense_mxfp8,
    )
    p = "mtp.layers.0"
    attn_in = rms_norm(x, _t(state, f"{p}.attention_norm.weight"), eps)
    attn_out, sdsa_dbg = sdsa_forward(
        attn_in,
        state,
        f"{p}.self_attn",
        num_heads=args.num_attention_heads,
        head_dim=args.head_dim,
        index_n_heads=args.index_n_heads,
        index_head_dim=args.index_head_dim,
        index_topk=args.index_topk,
        indexer_norm_eps=args.indexer_norm_eps,
        dense_mxfp8=dense_mxfp8,
        kv_fp8=False,  # mtp.dsa.fp8_kv_cache = false
        indexer_fp8=args.dsa_fp8_indexer,
        q_amax_floor=args.dsa_fp8_indexer_q_amax_floor,
        k_amax_floor=args.dsa_fp8_indexer_k_amax_floor,
    )
    residual = x + attn_out  # fused_add_rms_norm residual update (bf16 add)
    ffn_in = rms_norm(residual, _t(state, f"{p}.ffn_norm.weight"), eps)
    routed_in = rms_norm(x, _t(state, f"{p}.shortcut_norm.weight"), eps)
    mp = f"{p}.mlp"
    res = moe_mlp_forward(
        routed_in,
        ffn_in,
        gate_weight=_t(state, f"{mp}.gate.weight"),
        router_biases=_t(state, f"{mp}.router_biases"),
        routed_expert_down_proj=_t(state, f"{mp}.routed_expert_down_proj.weight"),
        routed_expert_norm_weight=_t(state, f"{mp}.routed_expert_norm.weight"),
        routed_expert_up_proj=_t(state, f"{mp}.routed_expert_up_proj.weight"),
        expert_w1={eid: (v[0], v[1]) for eid, v in experts.items()},
        expert_w2={eid: (v[2], v[3]) for eid, v in experts.items()},
        shared_w1=_t(state, f"{mp}.shared_experts.w1.weight"),
        shared_w2=_t(state, f"{mp}.shared_experts.w2.weight"),
        shared_qscale1=state.get(f"{mp}.shared_experts.w1.qscale_weight"),
        shared_qscale2=state.get(f"{mp}.shared_experts.w2.qscale_weight"),
        topk=args.num_experts_per_tok,
        routed_scale=args.routed_scaling_factor,
        bias_space=args.router_bias_space,
        clamp_scale=args.activation_tanh_clamp_scale,
        eps=eps,
        mxfp8_shared=dense_mxfp8,
        act_quant=True,
    )
    out_hidden = rms_norm(
        residual + res["update"], _t(state, "mtp.norm.weight"), eps
    )
    logits = lm_head_logits_fp32(out_hidden, lm_head_weight)
    return {
        "hidden": out_hidden,
        "logits": logits,
        "topk_ids": res["topk_ids"],
        "indices": sdsa_dbg["topk_indices"],
    }


__all__ = [
    "sdsa_forward",
    "forward_block",
    "forward_model",
    "mtp_forward",
]
