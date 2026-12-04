"""ERNIE 5.5 Flash (``ernie5_5``) from a llama.cpp ``ernie5_5`` GGUF (Xylolabs ``ERNIE-5.5-Flash-Preview-Q3_K_M``): the tensor map and the expert layout.

This module is the loader's contract: :func:`tensor_map` names every tensor the file stores, per
layer and per geometry, and :func:`to_gguf` answers the registry's question (which GGUF tensors
store this engine module) for ``checkpoint_quant_config``'s ``NameMap``.

What the file looks like (measured from the five shards' headers, 1,471 tensors):

- ``blk.N.attn_norm`` / ``blk.N.ffn_norm`` / ``blk.N.hc_attn_{fn,base,scale}`` /
  ``blk.N.hc_ffn_{fn,base,scale}`` on every layer: the mHC mixers, one pair per half-layer. ``fn`` is
  stored [hidden*hc_mult, hc_mult3] ([16384, 24] with hc_mult 4 and hc_mult3 = 2*4 + 4*4: the pre
  mix, the post mix and the 4x4 stream combination), ``base`` the [hc_mult3] bias and ``scale`` the
  three [alpha_pre, alpha_post, alpha_res] magnitudes. The converter already transposed the mixer out
  of the checkpoint's [in, out], so here one row is one mix and the loader only reverses the dims;
- HCA layers: ``attn_{q_a,q_a_norm,q_b,kv,kv_a_norm}``, ``attn_compressor_{kv,gate,norm,ape}``,
  ``attn_gate``/``attn_output_a``/``attn_output_b`` (the grouped gated output), ``attn_sinks``,
  ``attn_vha`` (the [heads, heads] mixing matrix, F32);
- mla_dsa layers: ``attn_{q_a,q_a_norm,q_b,kv_a_mqa,kv_a_norm}``, ``attn_k_b``/``attn_v_b`` (the
  per-head kv_b pair, loaded as one module), ``attn_output``, ``attn_gate``, ``attn_sinks``,
  ``attn_vha``, and the indexer (``indexer.{attn_q_b,attn_k,k_norm,proj}``);
- MoE layers (every layer after ``leading_dense_block_count``): ``ffn_gate_inp`` (the dual router,
  2 x expert_count outputs), ``exp_probs_b.bias`` (the selection bias), ``exp_scale.weight`` (the
  per-expert factor), ``ffn_routed_{up,down,norm}`` (hidden -> latent, latent -> hidden, the latent
  norm), ``ffn_{gate,up,down}_shexp`` (the shared expert) and the stacked banks
  ``ffn_{gate,up,down}_exps`` [expert_ff, expert_ff, expert_count] in their own ggml type;
- layer 0 only: the dense MLP ``ffn_{gate,up,down}``;
- top level: ``token_embd``, ``output`` (untied), ``output_norm`` and the head's own mHC
  (``output_hc_fn`` [hidden*hc_mult, hc_mult], its [hc_mult] base and its single scale scalar).

The experts load as GGUF expert banks (``freetoken.models.gguf.experts.load_gguf_expert_banks``),
which is what the three stacked tensors per layer are for.

Loading (:func:`iter_gguf_weights`) is a plain reversal of the ggml dims -- the converter already
transposed everything to GEMV orientation -- except at three points, all of them ``WORK/SPEC.md`` §1.3:

- the mHC mixers are stored ``[flat, mixes]`` and load as ``[mixes, flat]`` (``x @ Fn.T``), the head's
  ``output_hc_fn`` alike;
- the MLA ``kv_b`` ship as two per-head tensors of *opposite* orientation (``attn_k_b`` transposed,
  ``attn_v_b`` not), fused back into one dense ``[heads * (nope + v), kv_lora]`` module;
- ``attn_output_a`` is a grouped GEMM: its ``[hidden, groups * lora]`` rows keep group ``g``
  contiguous, so ``weight.view(groups, lora, hidden)`` is the operand and no layout change is needed.

:func:`check_layout` is what makes those yields trustworthy: it refuses any file that is not exactly
the map, naming the tensor, before a single byte is read.
"""

from __future__ import annotations

import re
from typing import Iterator, Mapping

import torch

from freetoken.layers.quantization.ggml_types import float_dtype, is_quantized, pad_rows, type_name
from freetoken.models.gguf.reader import GgufTensorInfo, gguf_tensor_index
from freetoken.models.gguf.tensors import dequantized_tensor, matrix

from .args import HCA_LAYER, Ernie55Args
from .config import parse_gguf_config

_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

# Engine name -> GGUF tensor bases (the loader appends ".weight", or ".bias" where the file stores
# one). Names follow deepseek_v41's, whose mHC and MLA tensors this file spells the same way.
_TOP_LEAVES: dict[str, tuple[str, ...]] = {
    "model.embed_tokens": ("token_embd",),
    "lm_head": ("output",),
    "model.norm": ("output_norm",),
    # the head's own stream mixing, before the norm
    "model.hc_head_fn": ("output_hc_fn",),
    "model.hc_head_base": ("output_hc_base",),
    "model.hc_head_scale": ("output_hc_scale",),
}

# Every decoder layer.
_COMMON_LAYER_LEAVES: dict[str, tuple[str, ...]] = {
    "attn_norm": ("attn_norm",),
    "ffn_norm": ("ffn_norm",),
    "hc_attn_fn": ("hc_attn_fn",),
    "hc_attn_base": ("hc_attn_base",),
    "hc_attn_scale": ("hc_attn_scale",),
    "hc_ffn_fn": ("hc_ffn_fn",),
    "hc_ffn_base": ("hc_ffn_base",),
    "hc_ffn_scale": ("hc_ffn_scale",),
}

_HCA_LAYER_LEAVES: dict[str, tuple[str, ...]] = {
    # q path, shared with the mla_dsa layers
    "attn.wq_a": ("attn_q_a",),
    "attn.q_norm": ("attn_q_a_norm",),
    "attn.wq_b": ("attn_q_b",),
    # no kv_b_proj: the linear_kv row is the value
    "attn.wkv": ("attn_kv",),
    "attn.kv_norm": ("attn_kv_a_norm",),
    # the compressor: the per-slot positional embedding of the block plus its pooling projections
    "attn.compressor.wkv": ("attn_compressor_kv",),
    "attn.compressor.wgate": ("attn_compressor_gate",),
    "attn.compressor.norm": ("attn_compressor_norm",),
    "attn.compressor.ape": ("attn_compressor_ape",),
    # gated grouped output, mixed by VHA
    "attn.gate": ("attn_gate",),
    "attn.wo_a": ("attn_output_a",),
    "attn.wo_b": ("attn_output_b",),
    "attn.sink": ("attn_sinks",),
    "attn.vha": ("attn_vha",),
}

_MLA_DSA_LAYER_LEAVES: dict[str, tuple[str, ...]] = {
    "attn.wq_a": ("attn_q_a",),
    "attn.q_norm": ("attn_q_a_norm",),
    "attn.wq_b": ("attn_q_b",),
    # kv_lora_rank | qk_rope_head_dim, one MQA row per token
    "attn.wkv": ("attn_kv_a_mqa",),
    "attn.kv_norm": ("attn_kv_a_norm",),
    # per-head pairs of the kv_b up-projection: (qk_nope, kv_lora, heads) and (kv_lora, v, heads)
    "attn.kv_b_proj": ("attn_k_b", "attn_v_b"),
    "attn.wo": ("attn_output",),
    "attn.gate": ("attn_gate",),
    "attn.sink": ("attn_sinks",),
    "attn.vha": ("attn_vha",),
    "attn.indexer.wk": ("indexer.attn_k",),
    "attn.indexer.k_norm": ("indexer.k_norm",),
    "attn.indexer.wq_b": ("indexer.attn_q_b",),
    "attn.indexer.weights_proj": ("indexer.proj",),
}

_MOE_LAYER_LEAVES: dict[str, tuple[str, ...]] = {
    # the dual router: one projection to 2 x expert_count logits, summed per expert
    "ffn.gate": ("ffn_gate_inp",),
    "ffn.gate.bias": ("exp_probs_b",),  # selection only, never the weight
    "ffn.expert_scale": ("exp_scale",),  # the per-expert factor, after renormalization
    # hidden -> latent | latent -> hidden, around the routed experts
    "ffn.routed_up_proj": ("ffn_routed_up",),
    "ffn.routed_down_proj": ("ffn_routed_down",),
    "ffn.routed_norm": ("ffn_routed_norm",),
    "ffn.shared_experts.w1": ("ffn_gate_shexp",),
    "ffn.shared_experts.w3": ("ffn_up_shexp",),
    "ffn.shared_experts.w2": ("ffn_down_shexp",),
    # the routed banks: one stacked tensor per projection
    "ffn.experts.0.w1": ("ffn_gate_exps",),
    "ffn.experts.0.w3": ("ffn_up_exps",),
    "ffn.experts.0.w2": ("ffn_down_exps",),
}

_DENSE_MLP_LEAVES: dict[str, tuple[str, ...]] = {
    "ffn.gate_proj": ("ffn_gate",),
    "ffn.up_proj": ("ffn_up",),
    "ffn.down_proj": ("ffn_down",),
}

_LEAF_MAPS = (
    _COMMON_LAYER_LEAVES,
    _HCA_LAYER_LEAVES,
    _MLA_DSA_LAYER_LEAVES,
    _MOE_LAYER_LEAVES,
    _DENSE_MLP_LEAVES,
)

# The routed experts, in the order the GGUF scheme reads an expert's three projections (llama.cpp's
# w1 = gate, w3 = up, w2 = down). Every one of them is ONE tensor holding all ``expert_count``
# experts: the banks (``freetoken.models.gguf.experts``) read them as [E, rows, row_bytes].
EXPERT_TENSORS: tuple[tuple[str, str], ...] = (
    ("w1", "ffn_gate_exps"),
    ("w3", "ffn_up_exps"),
    ("w2", "ffn_down_exps"),
)
# The per-projection ggml types of the served checkpoint (Xylolabs Q3_K_M), for the loader's sizing
# and for the test that pins the layout; a mixed gate/down type is what the banks already handle.
Q3_K_M_EXPERT_TYPES: tuple[tuple[str, str], ...] = (
    ("w1", "Q3_K"),
    ("w3", "Q3_K"),
    ("w2", "Q4_K"),
)


def layer_leaves(layer_id: int, args: Ernie55Args) -> dict[str, tuple[str, ...]]:
    """Engine module leaf -> GGUF tensor bases (without ``blk.N.``) for one decoder layer."""
    leaves = dict(_COMMON_LAYER_LEAVES)
    leaves.update(_HCA_LAYER_LEAVES if args.kind(layer_id) == HCA_LAYER else _MLA_DSA_LAYER_LEAVES)
    leaves.update(_DENSE_MLP_LEAVES if layer_id < args.first_k_dense_replace else _MOE_LAYER_LEAVES)
    return leaves


def layer_map(layer_id: int, args: Ernie55Args) -> dict[str, tuple[str, ...]]:
    """Engine module name -> GGUF tensor bases, for one decoder layer."""
    prefix = f"blk.{layer_id}"
    return {
        f"model.layers.{layer_id}.{leaf}": tuple(f"{prefix}.{base}" for base in bases)
        for leaf, bases in layer_leaves(layer_id, args).items()
    }


def tensor_map(args: Ernie55Args) -> dict[str, tuple[str, ...]]:
    """Every engine module the GGUF stores, mapped to its GGUF tensor bases: the loader's full contract."""
    out = dict(_TOP_LEAVES)
    for layer_id in range(args.num_layers):
        out.update(layer_map(layer_id, args))
    return out


def expert_bases(layer_id: int, args: Ernie55Args) -> tuple[str, ...]:
    """The routed banks' three tensor bases of one MoE layer, in w1 / w3 / w2 order."""
    if layer_id < args.first_k_dense_replace:
        raise ValueError(f"layer {layer_id} is a dense MLP layer, it has no routed experts")
    return tuple(f"blk.{layer_id}.{tensor}" for _, tensor in EXPERT_TENSORS)


def _stored_names(base: str, tensors: Mapping[str, object]) -> tuple[str, ...]:
    """The file's own name(s) of one GGUF base: ``.weight``, ``.bias``, or both (the indexer's LayerNorm)."""
    if f"{base}.weight" in tensors or f"{base}.bias" in tensors:
        return tuple(f"{base}{suffix}" for suffix in (".weight", ".bias") if f"{base}{suffix}" in tensors)
    # some writers store a tensor without the suffix the engine appends
    return (base,) if base in tensors else ()


# Type buckets of the map (WORK/SPEC.md §1). "float" is a tensor the engine consumes as numbers -- a
# norm, a router, a mixer, a sink, the APE -- so the file must store it unquantized; "matrix" is a
# linear's rows, kept in the file's ggml type when it quantized them; "expert" is a stacked bank.
_FLOAT = "float"
_MATRIX = "matrix"
_EXPERT = "expert"


def _layer_specs(layer_id: int, args: Ernie55Args) -> dict[str, tuple[tuple[int, ...], str]]:
    """GGUF leaf (without ``blk.N.``) -> (ggml dims, type bucket) of one decoder layer: WORK/SPEC.md §1.2."""
    hidden, heads, mult = args.hidden_size, args.num_heads, args.hc_mult
    mixes = 2 * mult + mult * mult  # pre(mult) | post(mult) | the mult x mult stream combination
    out: dict[str, tuple[tuple[int, ...], str]] = {
        "attn_norm.weight": ((hidden,), _FLOAT),
        "ffn_norm.weight": ((hidden,), _FLOAT),
    }
    for half in ("attn", "ffn"):
        # stored [flat, mixes], one row per mix: [mixes, flat] once reversed, which is the GEMV's x @ Fn.T
        out[f"hc_{half}_fn.weight"] = ((hidden * mult, mixes), _FLOAT)
        out[f"hc_{half}_base.weight"] = ((mixes,), _FLOAT)
        out[f"hc_{half}_scale.weight"] = ((3,), _FLOAT)
    latent = args.q_lora_rank
    out["attn_q_a.weight"] = ((hidden, latent), _MATRIX)
    out["attn_q_a_norm.weight"] = ((latent,), _FLOAT)
    if args.kind(layer_id) == HCA_LAYER:
        out.update(
            {
                # 64 heads of the stored row's width (kv_lora_rank; its last 64 dims rotate): the
                # linear_kv row is the value, so there is no kv_b_proj
                "attn_q_b.weight": ((latent, heads * args.kv_lora_rank), _MATRIX),
                "attn_kv.weight": ((hidden, args.kv_lora_rank), _MATRIX),
                "attn_kv_a_norm.weight": ((args.kv_lora_rank,), _FLOAT),
                "attn_compressor_kv.weight": ((hidden, args.kv_lora_rank), _MATRIX),
                "attn_compressor_gate.weight": ((hidden, args.kv_lora_rank), _MATRIX),
                "attn_compressor_norm.weight": ((args.kv_lora_rank,), _FLOAT),
                # one positional embedding per slot of the block: [channel, slot], 128 on the slot axis
                "attn_compressor_ape.weight": ((args.kv_lora_rank, args.compress_ratio(layer_id)), _FLOAT),
                # the gate reads the q latent and writes one value per output group
                "attn_gate.weight": ((latent, args.output_group_count * args.output_lora_rank), _MATRIX),
                # the grouped output: group g of weight.view(groups, lora, hidden) reads heads 8g..8g+7
                "attn_output_a.weight": ((hidden, args.output_group_count * args.output_lora_rank), _MATRIX),
                "attn_output_b.weight": ((args.output_group_count * args.output_lora_rank, hidden), _MATRIX),
                "attn_sinks.weight": ((heads,), _FLOAT),
                "attn_vha.weight": ((heads, heads), _FLOAT),
            }
        )
    else:
        out.update(
            {
                "attn_q_b.weight": ((latent, heads * args.qk_head_dim), _MATRIX),
                # kv_c | k_pe in one GEMM
                "attn_kv_a_mqa.weight": ((hidden, args.latent_dim), _MATRIX),
                "attn_kv_a_norm.weight": ((args.kv_lora_rank,), _FLOAT),
                # the per-head kv_b pair, of opposite orientation: k is [nope, kv_lora, heads], v [kv_lora, v, heads]
                "attn_k_b.weight": ((args.qk_nope_head_dim, args.kv_lora_rank, heads), _MATRIX),
                "attn_v_b.weight": ((args.kv_lora_rank, args.v_head_dim, heads), _MATRIX),
                "attn_output.weight": ((heads * args.v_head_dim, hidden), _MATRIX),
                "attn_gate.weight": ((latent, heads * args.v_head_dim), _MATRIX),
                "attn_sinks.weight": ((heads,), _FLOAT),
                "attn_vha.weight": ((heads, heads), _FLOAT),
                "indexer.attn_k.weight": ((hidden, args.index_head_dim), _FLOAT),
                "indexer.attn_q_b.weight": ((latent, args.index_n_heads * args.index_head_dim), _FLOAT),
                # an affine LayerNorm with a bias, unlike every other norm here
                "indexer.k_norm.weight": ((args.index_head_dim,), _FLOAT),
                "indexer.k_norm.bias": ((args.index_head_dim,), _FLOAT),
                "indexer.proj.weight": ((hidden, args.index_n_heads), _FLOAT),
            }
        )
    if layer_id < args.first_k_dense_replace:
        out.update(
            {
                "ffn_gate.weight": ((hidden, args.dense_intermediate_size), _MATRIX),
                "ffn_up.weight": ((hidden, args.dense_intermediate_size), _MATRIX),
                "ffn_down.weight": ((args.dense_intermediate_size, hidden), _MATRIX),
            }
        )
    else:
        expert = args.expert_intermediate_size
        # the shared expert is one more expert of the same width, on the hidden width
        shared = expert * max(1, args.n_shared_experts)
        out.update(
            {
                # two routers stacked: rows 0:512 and 512:1024 of the [1024, 4096] this loads as
                "ffn_gate_inp.weight": ((hidden, 2 * args.num_experts), _FLOAT),
                "exp_probs_b.bias": ((args.num_experts,), _FLOAT),
                "exp_scale.weight": ((args.num_experts,), _FLOAT),
                # hidden -> latent | latent -> hidden around the routed experts, and the latent norm
                "ffn_routed_down.weight": ((hidden, args.latent_size), _MATRIX),
                "ffn_routed_up.weight": ((args.latent_size, hidden), _MATRIX),
                "ffn_routed_norm.weight": ((args.latent_size,), _FLOAT),
                "ffn_gate_shexp.weight": ((hidden, shared), _MATRIX),
                "ffn_up_shexp.weight": ((hidden, shared), _MATRIX),
                "ffn_down_shexp.weight": ((shared, hidden), _MATRIX),
                "ffn_gate_exps.weight": ((expert, expert, args.num_experts), _EXPERT),
                "ffn_up_exps.weight": ((expert, expert, args.num_experts), _EXPERT),
                "ffn_down_exps.weight": ((expert, expert, args.num_experts), _EXPERT),
            }
        )
    return out


def tensor_specs(args: Ernie55Args, vocab_size: int) -> dict[str, tuple[tuple[int, ...], str]]:
    """Every tensor the served file carries -> (ggml dims, type bucket): WORK/SPEC.md §1 as a table the loader checks the file against."""
    hidden, mult = args.hidden_size, args.hc_mult
    specs: dict[str, tuple[tuple[int, ...], str]] = {
        "token_embd.weight": ((hidden, vocab_size), _MATRIX),
        "output.weight": ((hidden, vocab_size), _MATRIX),
        "output_norm.weight": ((hidden,), _FLOAT),
        # the head's own stream mixing, one row per stream
        "output_hc_fn.weight": ((hidden * mult, mult), _FLOAT),
        "output_hc_base.weight": ((mult,), _FLOAT),
        "output_hc_scale.weight": ((1,), _FLOAT),
    }
    for layer_id in range(args.num_layers):
        specs.update({f"blk.{layer_id}.{leaf}": spec for leaf, spec in _layer_specs(layer_id, args).items()})
    return specs


def check_layout(args: Ernie55Args, vocab_size: int, index: Mapping[str, GgufTensorInfo]) -> None:
    """Refuse any file that is not exactly this map: every declared tensor present, every tensor of the file claimed once, every dimension and every ggml type as declared.

    The error names the tensor. Once this returns, :func:`iter_gguf_weights` cannot load a tensor
    under the wrong name, twice, or in a shape nothing declared.
    """
    specs = tensor_specs(args, vocab_size)
    if missing := sorted(set(specs) - set(index)):
        raise ValueError(f"{missing[0]}: the ernie5_5 map declares it, the file does not carry it ({len(missing)} missing)")
    if unknown := sorted(set(index) - set(specs)):
        raise ValueError(f"{unknown[0]}: the file carries it, no ernie5_5 map claims it ({len(unknown)} unknown)")
    for name, (dims, bucket) in specs.items():
        info = index[name]
        if tuple(info.ne) != dims:
            raise ValueError(f"{name}: the file stores ggml dims {tuple(info.ne)}, the map declares {dims}")
        stored = type_name(info.ggml_type)  # raises on a ggml type this build does not know
        if bucket == _FLOAT and is_quantized(info.ggml_type):
            raise ValueError(f"{name}: stored {stored}, the map consumes it as a float tensor (WORK/SPEC.md §1)")
    # raises on a tensor the map claims twice or a key two modules would land on
    claimed = {name for sources in state_dict_keys(args, index).values() for name in sources}
    if drift := sorted(claimed ^ set(specs)):
        raise ValueError(f"{drift[0]}: the tensor map and the layout table disagree about it")
    # the banks read gate and up as one matrix, so their ggml types have to agree
    for layer_id in range(args.first_k_dense_replace, args.num_layers):
        gate, up = (index[f"blk.{layer_id}.{tensor}.weight"] for _, tensor in EXPERT_TENSORS[:2])
        if gate.ggml_type != up.ggml_type:
            raise ValueError(
                f"{gate.name}: stored {type_name(gate.ggml_type)} next to {up.name} in {type_name(up.ggml_type)}; "
                "the routed banks read the two as one gate_up matrix"
            )


def _state_key(module: str, tensor: str) -> str:
    """The state-dict key of one of a module's tensors: its own ``.weight`` / ``.bias``, unless the map already spells it (``ffn.gate.bias``)."""
    suffix = ".bias" if tensor.endswith(".bias") else ".weight"
    return module if module.endswith(suffix) else f"{module}{suffix}"


def state_dict_keys(args: Ernie55Args, index: Mapping[str, GgufTensorInfo]) -> dict[str, tuple[str, ...]]:
    """State-dict key -> the GGUF tensor(s) behind it: exactly what :func:`iter_gguf_weights` yields, name for name.

    A ``ValueError`` names the tensor when the map claims one twice, and the key when two modules would
    land on it. The MLA ``kv_b`` pair is the one entry built from two tensors (fused on load).
    """
    keys: dict[str, tuple[str, ...]] = {}
    owners: dict[str, str] = {}
    for module, bases in tensor_map(args).items():
        if len(bases) > 1:
            names = tuple(f"{base}.weight" for base in bases)
            entries = {f"{module}.weight": names}
        else:
            names = _stored_names(bases[0], index)
            entries = {_state_key(module, name): (name,) for name in names}
        if not names:
            raise ValueError(f"{module}: the map names no tensor of the file")
        for name in names:
            if name in owners:
                raise ValueError(f"{name}: claimed by both {owners[name]} and {module}")
            owners[name] = module
        for key, sources in entries.items():
            if key in keys:
                raise ValueError(f"{key}: two modules of the map name the same state-dict key")
            keys[key] = sources
    return keys


def _rows(info: GgufTensorInfo) -> torch.Tensor:
    """A linear's rows as the GGML kernels read them: its packed ggml blocks (bf16 rows when the file kept the tensor float), with the zero rows MMQ reads past the last one."""
    rows = matrix(info)
    if not is_quantized(info.ggml_type):
        rows = rows.to(torch.bfloat16)
    tail = pad_rows(info.ggml_type, info.ne[0])
    return torch.cat([rows, torch.zeros(tail, rows.shape[1], dtype=rows.dtype)]) if tail else rows


def _kv_b(k_b: GgufTensorInfo, v_b: GgufTensorInfo, args: Ernie55Args) -> torch.Tensor:
    """The MLA up-projection as one dense module: per-head k ``[heads, kv_lora, nope]`` (the file stores it transposed) and v ``[heads, v, kv_lora]`` -> ``[heads * (nope + v), kv_lora]`` bf16 (WORK/SPEC.md §1.3-2)."""
    k = dequantized_tensor(k_b).transpose(1, 2)
    fused = torch.cat([k, dequantized_tensor(v_b)], dim=1)
    if fused.shape[0] != args.num_heads:
        raise ValueError(f"{k_b.name}: {fused.shape[0]} heads, the map declares {args.num_heads}")
    return fused.reshape(args.num_heads * fused.shape[1], args.kv_lora_rank).to(torch.bfloat16).contiguous()


def _bank_rows(info: GgufTensorInfo) -> torch.Tensor:
    """One stacked expert tensor in the shape the GGUF banks hold: ``[expert_count, rows, row_bytes]`` packed rows, or ``[expert_count, rows, K]`` in the file's float dtype."""
    _, rows, experts = info.ne
    raw = torch.from_numpy(info.data()).view(experts, rows, info.nbytes // (experts * rows))
    dtype = float_dtype(info.ggml_type)
    return raw if dtype is None else raw.view(dtype)


def _stored(base: str, tensors: Mapping[str, object]) -> bool:
    """A base is stored when the file carries it, with or without the ".weight" the engine appends."""
    return bool(_stored_names(base, tensors))


def to_gguf(name: str, tensors: Mapping[str, int]) -> tuple[str, ...]:
    """Engine module name -> the GGUF tensors (without ``.weight``) that store it; empty for a module the file has no matrix for.

    The HCA and mla_dsa geometries share most leaf names but not their tensors (``attn.wkv`` is
    ``attn_kv`` on one and ``attn_kv_a_mqa`` on the other), so the file's own tensor table decides:
    the first candidate whose tensors are all stored wins.
    """
    if name in _TOP_LEAVES:
        return _TOP_LEAVES[name]
    m = _LAYER_RE.match(name)
    if m is None:
        return ()
    prefix = f"blk.{m.group(1)}"
    for bases in (leaves[m.group(2)] for leaves in _LEAF_MAPS if m.group(2) in leaves):
        if all(_stored(f"{prefix}.{base}", tensors) for base in bases):
            return tuple(f"{prefix}.{base}" for base in bases)
    return ()


def iter_gguf_weights(
    model_path: str,
    device: "torch.device",
    *,
    include_moe_experts: bool,
    include_non_moe: bool,
) -> Iterator[tuple[str, "torch.Tensor"]]:
    """The state dict from the GGUF, named exactly as :func:`tensor_map` declares it: a map module plus the parameter leaf its tensor carries (``.weight``, or ``.bias`` where the map already spells it).

    ``include_non_moe`` walks the whole map -- embedding, head, and every layer's norms, mHC mixers,
    attention, compressor, indexer, routers and dense/shared MLP -- and ``include_moe_experts`` the
    routed banks, one ``[expert_count, rows, row_bytes]`` packed tensor per projection. A quantized
    linear keeps its packed ggml rows (the GGML kernels read those); everything the engine consumes as
    numbers comes back as float, in torch order, and the MLA ``kv_b`` pair as one dense bf16 module.
    ``device`` is the interface's: tensors come from the file's mapping and the loader moves them.
    """
    from freetoken.utils import cached_load_hf_config

    config = parse_gguf_config(cached_load_hf_config(model_path))
    args = config.ernie55_args
    index = gguf_tensor_index(model_path)
    check_layout(args, config.vocab_size, index)
    specs = tensor_specs(args, config.vocab_size)

    for key, sources in state_dict_keys(args, index).items():
        if len(sources) > 1:
            # only the MLA kv_b pair is stored as several tensors, and as one module it loads
            k_b, v_b = (index[name] for name in sources)
            if include_non_moe:
                yield key, _kv_b(k_b, v_b, args)
            continue
        info = index[sources[0]]
        if specs[sources[0]][1] == _EXPERT:
            if include_moe_experts:
                yield key, _bank_rows(info)
        elif include_non_moe:
            yield key, dequantized_tensor(info) if specs[sources[0]][1] == _FLOAT else _rows(info)


__all__ = [
    "EXPERT_TENSORS",
    "Q3_K_M_EXPERT_TYPES",
    "check_layout",
    "expert_bases",
    "iter_gguf_weights",
    "layer_leaves",
    "layer_map",
    "state_dict_keys",
    "tensor_map",
    "tensor_specs",
    "to_gguf",
]
