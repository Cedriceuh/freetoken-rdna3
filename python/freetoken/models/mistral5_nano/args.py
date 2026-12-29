"""Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) hyperparameters (``mistral_large5``).

The checkpoint ships no ``config.json``: ``params.json`` is the config. Its 72-character
``hybrid_layer_pattern`` expands to 40 decoder blocks (32 GDP linear-attention mixers and
8 SDSA sparse-attention mixers; 28 MoE FFNs, 4 dense FFNs, 8 blocks without FFN). The
checkpoint's ``layers.<s>`` tensor prefixes use the sublayer index in that pattern: the
40 mixer sublayers plus the 4 dense-FFN sublayers (44 prefixes). MoE weights sit under the
preceding mixer prefix. ``Mistral5Args`` carries everything beyond ``ModelConfig`` on
``ModelConfig.mistral5_args`` (opaque to the engine).

References: ``work/mistral5-nano/REFERENCE-VLLM.md`` sections 1-5, 7-8; the original
``parse_hybrid_layer_pattern``/``blocks_of_sublayers`` in the reference fork.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Tuple

MIXER_SYMBOLS = {"M": "linear_attention", "*": "full_attention"}
FFN_SYMBOLS = {"-": "dense", "E": "moe"}


@dataclass(frozen=True)
class Mistral5LayerSpec:
    """One decoder block: its mixer, its FFN and the checkpoint tensor prefixes."""

    block: int
    mixer: str  # "linear_attention" (GDP) or "full_attention" (SDSA)
    ffn: str  # "none", "dense" or "moe"
    mixer_sublayer: int
    # dense FFN: the following sublayer; MoE: the mixer sublayer; none: None
    ffn_sublayer: int | None

    @property
    def is_gdp(self) -> bool:
        return self.mixer == "linear_attention"

    @property
    def is_sdsa(self) -> bool:
        return self.mixer == "full_attention"

    @property
    def is_moe(self) -> bool:
        return self.ffn == "moe"

    @property
    def has_ffn(self) -> bool:
        return self.ffn != "none"


def parse_hybrid_layer_pattern(pattern: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Expand the 72-character pattern into per-block mixer and FFN types.

    Each mixer (``M`` GDP, ``*`` SDSA) opens a block; a following ``-`` (dense) or
    ``E`` (MoE) attaches to it; a mixer followed by another mixer gets no FFN.
    """
    mixers: list[str] = []
    ffns: list[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in MIXER_SYMBOLS:
            mixers.append(MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern "
                f"{pattern!r}: blocks are a mixer (M or *) and at most one feed-forward (- or E)."
            )
    return tuple(mixers), tuple(ffns)


def blocks_of_sublayers(pattern: str) -> tuple[int, ...]:
    """Map each sublayer index in ``pattern`` to its decoder block index."""
    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in MIXER_SYMBOLS:
            block += 1
        if block < 0:
            raise ValueError(f"sublayer before the first mixer in {pattern!r}")
        blocks.append(block)
    return tuple(blocks)


def layer_specs(pattern: str) -> tuple[Mistral5LayerSpec, ...]:
    """The 40 decoder-block specs with their checkpoint (sublayer) prefixes."""
    mixers, ffns = parse_hybrid_layer_pattern(pattern)
    blocks = blocks_of_sublayers(pattern)
    # Sub-layer indices of the mixers and of the following dense-FFN sublayers.
    mixer_sublayers = [i for i, c in enumerate(pattern) if c in MIXER_SYMBOLS]
    specs: list[Mistral5LayerSpec] = []
    for block, (mixer, ffn) in enumerate(zip(mixers, ffns)):
        mixer_s = mixer_sublayers[block]
        ffn_s: int | None
        if ffn == "none":
            ffn_s = None
        elif ffn == "moe":
            ffn_s = mixer_s
        else:
            # The dense FFN lives in its own sublayer prefix right after the mixer.
            ffn_s = mixer_s + 1
            if pattern[ffn_s] != "-" or blocks[ffn_s] != block:
                raise ValueError(
                    f"dense FFN for block {block} is not the sublayer after mixer {mixer_s} in {pattern!r}"
                )
        specs.append(
            Mistral5LayerSpec(
                block=block,
                mixer=mixer,
                ffn=ffn,
                mixer_sublayer=mixer_s,
                ffn_sublayer=ffn_s,
            )
        )
    return tuple(specs)


def tensor_prefixes(pattern: str) -> tuple[int, ...]:
    """The sublayer indices that carry tensors in the consolidated checkpoint (44)."""
    return tuple(
        p
        for spec in layer_specs(pattern)
        for p in (
            (spec.mixer_sublayer, spec.ffn_sublayer)
            if spec.ffn == "dense"
            else (spec.mixer_sublayer,)
        )
    )


@dataclass(frozen=True)
class Mistral5Args:
    """Everything the Mistral 5 Nano model/loader needs beyond ``ModelConfig``."""

    # ---- backbone ----
    hidden_size: int
    vocab_size: int
    tie_word_embeddings: bool
    max_position: int
    rms_norm_eps: float
    rope_theta: float
    num_layers: int  # 40 decoder blocks (not the 72 sublayers)
    n_sublayers: int  # 72 pattern characters
    intermediate_size: int  # dense FFN intermediate (12288)
    hidden_act: str  # "clamped_relu2"
    activation_tanh_clamp_scale: float  # 16.0
    hybrid_layer_pattern: str
    layer_types: Tuple[str, ...]  # per block: linear_attention | full_attention
    ffn_layer_types: Tuple[str, ...]  # per block: none | dense | moe
    layer_specs: Tuple[Mistral5LayerSpec, ...]
    # ---- full attention (SDSA) geometry ----
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    nope: str
    # ---- GDP linear attention ----
    gdp_n_qk_heads: int
    gdp_n_v_heads: int
    gdp_qk_head_dim: int
    gdp_v_head_dim: int
    gdp_conv_kernel: int
    gdp_num_householder: int
    gdp_decay_activation: str
    gdp_decay_lower_bound: float | None
    gdp_output_gate: str  # "mamba2" in params -> silu gated RMSNorm
    # ---- SDSA DSA indexer ----
    index_topk: int
    index_n_heads: int
    index_head_dim: int
    index_rope_head_dim: int
    index_match_nope: bool
    index_ssmax_scaling: bool
    indexer_norm_eps: float
    dsa_fp8_indexer: bool
    dsa_fp8_kv_cache: bool
    dsa_fp8_kv_cache_scale_floor: float
    dsa_fp8_indexer_k_amax_floor: float
    dsa_fp8_indexer_q_amax_floor: float
    # per block: "off" on GDP blocks, "full" on SDSA blocks (no "shared" in Nano)
    index_sharing: Tuple[str, ...]
    # ---- MoE ----
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int  # expert_hidden_dim (4096)
    moe_latent_size: int  # 768
    n_shared_experts: int
    routed_scaling_factor: float
    scoring_func: str
    norm_topk_prob: bool
    router_bias_space: str
    use_load_balancing_bias: bool
    shortcut_moe_pos1: bool
    expert_latent_rms_norm: bool
    experts_fake_quant: str
    renorm_strategy: str
    # ---- wide residual ----
    num_residual_streams: int
    wide_residual_max_forget: float
    wide_embedding: bool
    residual_in_fp32: bool
    # ---- layer groups (block ids) ----
    gdp_layer_ids: Tuple[int, ...]
    sdsa_layer_ids: Tuple[int, ...]
    moe_layer_ids: Tuple[int, ...]  # 28 trunk MoE blocks, ascending
    dense_layer_ids: Tuple[int, ...]
    no_ffn_layer_ids: Tuple[int, ...]
    # ---- MTP ----
    mtp_n_layers: int
    mtp_depth: int
    mtp_is_moe: bool
    mtp_shortcut_moe: bool
    mtp_norm_strategy: str
    mtp_target_activation_layers: str
    mtp_fp8_kv_cache: bool
    # ---- output / quantization metadata ----
    unemb_logits_in_fp32: bool
    head_dtype: str
    qformat_weight: str
    qformat_act: str
    qscheme_weight: str
    qscheme_act: str
    qdynamic_act: bool
    use_ue8m0_for_qscales: bool
    weight_block_size_out: int
    weight_block_size_in: int
    # ---- vision section, raw; None when the engine builds no tower ----
    vision_encoder: dict[str, Any] | None

    @property
    def num_moe_layers(self) -> int:
        return len(self.moe_layer_ids)

    def is_moe_layer(self, layer_id: int) -> bool:
        return self.ffn_layer_types[layer_id] == "moe"

    def moe_bank_index(self, layer_id: int) -> int | None:
        """Bank slot of a trunk MoE block (0..27 in block order), None for non-MoE."""
        try:
            return self.moe_layer_ids.index(layer_id)
        except ValueError:
            return None

    def weight_prefix_block(self, sublayer: int) -> int | None:
        """Decoder block owning checkpoint prefix ``layers.<sublayer>.*`` (mixers + dense FFNs)."""
        for spec in self.layer_specs:
            if spec.mixer_sublayer == sublayer:
                return spec.block
            if spec.ffn == "dense" and spec.ffn_sublayer == sublayer:
                return spec.block
        return None


@dataclass(frozen=True)
class Mistral5VisionConfig:
    """The vision encoder (params.json ``vision_encoder``): a ViT over 14x14 patches, a 2x2 patch merger and the adapter."""

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_channels: int
    patch_size: int
    spatial_merge_size: int
    rope_theta: float


def parse_vision_config(section: dict[str, Any]) -> Mistral5VisionConfig:
    """The ``vision_encoder`` section, refusing the variants the tower does not implement."""
    wanted = {
        "mm_projector_id": "patch_merge",
        "add_pre_mm_projector_layer_norm": True,
        "projector_gelu_tanh_approximate": True,
        "adapter_bias": False,
    }
    for key, value in wanted.items():
        if section.get(key) != value:
            raise NotImplementedError(f"mistral_large5 vision_encoder {key}={section.get(key)!r}; only {value!r} is implemented")
    return Mistral5VisionConfig(**{f.name: section[f.name] for f in fields(Mistral5VisionConfig)})


def _get(cfg: Any, name: str, default: Any = None) -> Any:
    return getattr(cfg, name, default)


def _require_dict(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"mistral_large5 params.json is missing the {name!r} section")
    return value


def _parse_sharing(block_sharing: Any, num_blocks: int) -> tuple[str, ...]:
    # The checkpoint's dsa.sharing has one entry per pattern sublayer; vLLM filters it
    # to the mixer components. Our raw loader receives that already-filtered list when
    # available, otherwise the 72-entry string; both end up as 40 per-block entries.
    if block_sharing is None:
        return ("off",) * num_blocks
    if isinstance(block_sharing, str):
        entries = [s.strip() for s in block_sharing.split(",") if s.strip()]
    else:
        entries = list(block_sharing)
    if len(entries) != num_blocks:
        raise ValueError(
            f"dsa.sharing has {len(entries)} block entries for {num_blocks} blocks; "
            "filter it to the pattern's mixer entries before parse"
        )
    return tuple(str(s) for s in entries)


def load_args(hf_config: Any) -> Mistral5Args:
    """Build ``Mistral5Args`` from a params.json-backed config (or RawConfigShim)."""
    cfg = _get(hf_config, "text_config", hf_config)
    pattern = _get(cfg, "hybrid_layer_pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("mistral_large5 config requires hybrid_layer_pattern (params.json)")
    mixers, ffns = parse_hybrid_layer_pattern(pattern)
    specs = layer_specs(pattern)
    num_layers = len(specs)
    declared_sublayers = int(_get(cfg, "n_layers", len(pattern)))
    if declared_sublayers != len(pattern):
        raise ValueError(f"params n_layers={declared_sublayers} != pattern length {len(pattern)}")

    gdp = _require_dict(_get(cfg, "gdp"), "gdp")
    dsa = _require_dict(_get(cfg, "dsa"), "dsa")
    moe = _require_dict(_get(cfg, "moe"), "moe")
    residual = _require_dict(_get(cfg, "residual"), "residual")
    wide = _require_dict(residual.get("wide_residual"), "residual.wide_residual")
    mtp = _require_dict(_get(cfg, "mtp"), "mtp")
    mtp_dsa = mtp.get("dsa") or {}
    quant = _get(cfg, "quantization") or {}

    if _get(cfg, "layer_naming_convention") != "megatron":
        raise ValueError("mistral_large5 requires layer_naming_convention 'megatron'")
    if _get(cfg, "ffn_type") != "squared_relu":
        raise ValueError("mistral_large5 requires ffn_type 'squared_relu'")
    if gdp.get("output_gate") != "mamba2":
        raise NotImplementedError(
            f"mistral_large5 GDP output gate {gdp.get('output_gate')!r}; only mamba2 is implemented"
        )
    if int(gdp.get("n_qk_heads", 0)) != int(gdp.get("n_v_heads", 0)):
        raise NotImplementedError("mistral_large5 GDP requires n_qk_heads == n_v_heads")
    if not moe.get("shortcut_moe_pos1", False):
        raise NotImplementedError("mistral_large5 requires moe.shortcut_moe_pos1")
    if not moe.get("expert_latent_rms_norm", False):
        raise NotImplementedError("mistral_large5 requires moe.expert_latent_rms_norm")

    # dsa.sharing in params.json has 72 sublayer entries; the per-block view keeps the
    # entries of the mixer sublayers (reference _remap_mistral_large5_args).
    raw_sharing = dsa.get("sharing")
    if raw_sharing is not None:
        if isinstance(raw_sharing, str):
            raw_entries = [s.strip() for s in raw_sharing.split(",") if s.strip()]
        else:
            raw_entries = list(raw_sharing)
        if len(raw_entries) == len(pattern):
            block_sharing = [raw_entries[spec.mixer_sublayer] for spec in specs]
        else:
            block_sharing = raw_entries
    else:
        block_sharing = None

    index_sharing = _parse_sharing(block_sharing, num_layers)
    # Nano has no "shared" SDSA layer; each SDSA block owns its indexer.
    if "shared" in index_sharing:
        raise NotImplementedError("mistral_large5 shared SDSA indexer is not implemented")

    max_pos = int(_get(cfg, "max_position_embeddings", 1048576))
    hidden_size = int(_get(cfg, "dim"))
    intermediate = int(_get(cfg, "hidden_dim"))
    clamp = float(_get(cfg, "squared_relu_tanh_clamp_scale", 16.0))

    return Mistral5Args(
        hidden_size=hidden_size,
        vocab_size=int(_get(cfg, "vocab_size")),
        tie_word_embeddings=bool(_get(cfg, "tied_embeddings", False)),
        max_position=max_pos,
        rms_norm_eps=float(_get(cfg, "norm_eps", 1e-5)),
        rope_theta=float(_get(cfg, "rope_theta", 10000.0)),
        num_layers=num_layers,
        n_sublayers=len(pattern),
        intermediate_size=intermediate,
        hidden_act="clamped_relu2",
        activation_tanh_clamp_scale=clamp,
        hybrid_layer_pattern=pattern,
        layer_types=mixers,
        ffn_layer_types=ffns,
        layer_specs=specs,
        num_attention_heads=int(_get(cfg, "n_heads")),
        num_key_value_heads=int(_get(cfg, "n_kv_heads")),
        head_dim=int(_get(cfg, "head_dim")),
        nope=str(_get(cfg, "nope", "nope")),
        gdp_n_qk_heads=int(gdp["n_qk_heads"]),
        gdp_n_v_heads=int(gdp["n_v_heads"]),
        gdp_qk_head_dim=int(gdp["qk_head_dim"]),
        gdp_v_head_dim=int(gdp["v_head_dim"]),
        gdp_conv_kernel=int(gdp["conv_kernel_size"]),
        gdp_num_householder=int(gdp["num_householder"]),
        gdp_decay_activation=str((gdp.get("decay") or {}).get("activation", "softplus")),
        gdp_decay_lower_bound=(gdp.get("decay") or {}).get("lower_bound"),
        gdp_output_gate=str(gdp["output_gate"]),
        index_topk=int(dsa["topk"]),
        index_n_heads=int(dsa["n_heads"]),
        index_head_dim=int(dsa["head_dim"]),
        index_rope_head_dim=int(dsa.get("rope_head_dim", 0)),
        index_match_nope=bool(dsa.get("match_nope", False)),
        index_ssmax_scaling=bool(dsa.get("ssmax_scaling", False)),
        indexer_norm_eps=float(dsa.get("norm_eps", 1e-6)),
        dsa_fp8_indexer=bool(dsa.get("fp8_indexer", False)),
        dsa_fp8_kv_cache=bool(dsa.get("fp8_kv_cache", False)),
        dsa_fp8_kv_cache_scale_floor=float(dsa.get("fp8_kv_cache_scale_floor") or 0.0),
        dsa_fp8_indexer_k_amax_floor=float(dsa.get("fp8_indexer_k_amax_floor") or 0.0),
        dsa_fp8_indexer_q_amax_floor=float(dsa.get("fp8_indexer_q_amax_floor") or 0.0),
        index_sharing=index_sharing,
        num_experts=int(moe["num_experts"]),
        num_experts_per_tok=int(moe["num_experts_per_tok"]),
        moe_intermediate_size=int(moe["expert_hidden_dim"]),
        moe_latent_size=int(moe["expert_latent_dim"]),
        n_shared_experts=int(moe.get("num_shared_experts", 0)),
        routed_scaling_factor=float(moe.get("routed_scale", 1.0)),
        scoring_func="sigmoid",
        norm_topk_prob=str(moe.get("renorm_strategy", "")) == "NORMALIZED_SIGMOID",
        router_bias_space=str(moe.get("router_bias_space", "score")),
        use_load_balancing_bias=bool(moe.get("use_load_balancing_bias", False)),
        shortcut_moe_pos1=bool(moe["shortcut_moe_pos1"]),
        expert_latent_rms_norm=bool(moe["expert_latent_rms_norm"]),
        experts_fake_quant=str(moe.get("experts_fake_quant", "")),
        renorm_strategy=str(moe.get("renorm_strategy", "")),
        num_residual_streams=int(wide["num_residuals"]),
        wide_residual_max_forget=float((wide.get("retention") or {}).get("max_forget", 0.1)),
        wide_embedding=bool(wide.get("wide_embedding", False)),
        residual_in_fp32=bool(_get(cfg, "residual_in_fp32", False)),
        gdp_layer_ids=tuple(s.block for s in specs if s.is_gdp),
        sdsa_layer_ids=tuple(s.block for s in specs if s.is_sdsa),
        moe_layer_ids=tuple(s.block for s in specs if s.is_moe),
        dense_layer_ids=tuple(s.block for s in specs if s.ffn == "dense"),
        no_ffn_layer_ids=tuple(s.block for s in specs if s.ffn == "none"),
        mtp_n_layers=int(mtp.get("n_layers", 0)),
        mtp_depth=int(mtp.get("depth", 0)),
        mtp_is_moe=bool(mtp.get("is_moe", False)),
        mtp_shortcut_moe=bool(mtp.get("shortcut_moe", False)),
        mtp_norm_strategy=str(mtp.get("norm_strategy", "")),
        mtp_target_activation_layers=str(mtp.get("target_activation_layers", "")),
        mtp_fp8_kv_cache=bool(mtp_dsa.get("fp8_kv_cache", False)),
        unemb_logits_in_fp32=bool(_get(cfg, "unemb_logits_in_fp32", False)),
        head_dtype="float32" if _get(cfg, "unemb_logits_in_fp32", False) else "bfloat16",
        qformat_weight=str(quant.get("qformat_weight", "")),
        qformat_act=str(quant.get("qformat_act", "")),
        qscheme_weight=str(quant.get("qscheme_weight", "")),
        qscheme_act=str(quant.get("qscheme_act", "")),
        qdynamic_act=bool(quant.get("qdynamic_act", False)),
        use_ue8m0_for_qscales=bool(quant.get("use_ue8m0_for_qscales", False)),
        weight_block_size_out=int(quant.get("block_size_out", 0)),
        weight_block_size_in=int(quant.get("block_size_in", 0)),
        vision_encoder=(
            dict(v) if isinstance((v := _get(cfg, "vision_encoder")), dict) else None
        ),
    )


__all__ = [
    "Mistral5Args",
    "Mistral5LayerSpec",
    "Mistral5VisionConfig",
    "layer_specs",
    "load_args",
    "parse_hybrid_layer_pattern",
    "parse_vision_config",
    "blocks_of_sublayers",
    "tensor_prefixes",
]
