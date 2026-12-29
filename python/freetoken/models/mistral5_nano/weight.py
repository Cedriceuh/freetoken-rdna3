"""Weight loading for Mistral 5 Nano (``mistral_large5``), Mistral consolidated format.

The checkpoint has no ``config.json``/``model.safetensors.index.json``: it is four
``consolidated-0000X-of-00004.safetensors`` shards indexed by
``consolidated.safetensors.index.json`` (``loader.safetensors_weight_map`` reads that
index), with flat megatron tensor names. ``layers.<s>`` uses the sublayer index in
``params.json``'s 72-char pattern (44 prefixes: 40 mixers + 4 dense-FFN sublayers).

``iter_weights`` serves the dense target weights (no routed experts, no vision tower,
no MTP head yet); names follow the vLLM reference map (``model.layers.<block>.*``,
``attention_wide_residual.*``, ``ffn_wide_residual.*``, ``self_attn.o_proj.*``,
``mlp.w1/w2.*``...). Stored BF16 dense weights and their F32 ``qscale_weight``
companions are passed through unchanged (the MXFP8 conversion is a P2 decision).

``iter_expert_pieces`` streams the routed MXFP4 experts: 28 trunk MoE blocks (bank
layers 0..27 in block order) and the 1 MTP block (bank layer 28 when inspected), one
piece per expert with roles ``w1``, ``w1_scale``, ``w2``, ``w2_scale`` (uint8 packed
E2M1 pairs + E8M0 scales; geometry in NOTES-precision.md).
"""

from __future__ import annotations

import json
import os
import re
import struct
from typing import Any, Iterator

import torch
from freetoken.distributed import try_get_tp_info
from freetoken.distributed.split import (
    attn_owner,
    gdn_head_partition,
    intermediate_partition,
    shared_intermediate_partition,
    vocab_shards,
)
from freetoken.layers.quantization import QuantKind
from freetoken.models.loader import ShardReader, safetensors_weight_map
from freetoken.utils import cached_load_hf_config, div_ceil, div_even, download_hf_weight

from .args import Mistral5Args, load_args

_VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "vision_language_adapter.",
    "pre_mm_projector_norm.",
    "image_tokens_fake_quantizer.",
)
_VISION_NAMES = {
    "vision_encoder.patch_conv.weight": "visual.patch_embed.weight",
    "vision_encoder.ln_pre.weight": "visual.ln_pre.weight",
    "pre_mm_projector_norm.weight": "visual.merger_norm.weight",
    "patch_merger.merging_layer.weight": "visual.merger.weight",
    "vision_language_adapter.w_in.weight": "visual.adapter_in.weight",
    "vision_language_adapter.w_out.weight": "visual.adapter_out.weight",
}

_EXPERT_RE = re.compile(
    r"^(?P<prefix>layers\.(?P<layer>\d+)|mtp_layers\.(?P<mtp>\d+))\.experts\."
    r"(?P<expert>\d+)\.(?P<proj>w1|w2)\.(?P<kind>weight|weight_scale)$"
)
_MTP_EXPERT_RE = re.compile(
    r"^mtp_layers\.0\.experts\.(?P<expert>\d+)\.(?P<proj>w1|w2)\.(?P<kind>weight|weight_scale)$"
)


def _args_for(model_path: str, config: Any | None) -> Mistral5Args:
    if config is not None:
        args = getattr(config, "mistral5_args", None)
        if args is not None:
            return args
    return load_args(cached_load_hf_config(model_path))


def _map_layer_rest(rest: str) -> str:
    """Map a ``layers.<sublayer>.<rest>`` suffix to the model's block attribute path."""
    connection = {
        "attention_connection.reader.read_logit": "attention_wide_residual.read_logit",
        "attention_connection.writer.write_logit": "attention_wide_residual.write_logit",
        "attention_connection.writer.discount.retention_logit": "attention_wide_residual.retention_logit",
        "ffn_connection.reader.read_logit": "ffn_wide_residual.read_logit",
        "ffn_connection.writer.write_logit": "ffn_wide_residual.write_logit",
        "ffn_connection.writer.discount.retention_logit": "ffn_wide_residual.retention_logit",
        "shortcut_moe_reader.read_logit": "mlp.shortcut_wide_residual.read_logit",
    }
    if rest in connection:
        return connection[rest]
    if rest == "attention_norm.weight":
        return "input_layernorm.weight"
    if rest == "ffn_norm.weight":
        return "post_attention_layernorm.weight"
    if rest == "shortcut_moe_pre_norm.weight":
        return "mlp.shortcut_norm.weight"
    if rest in ("attention.decay.A_log", "attention.decay.dt_bias"):
        return "self_attn." + rest[len("attention.decay.") :]
    if rest.startswith("attention.wo."):
        return "self_attn.o_proj." + rest[len("attention.wo.") :]
    if rest.startswith("attention."):
        return "self_attn." + rest[len("attention.") :]
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest[len("ffn.ffn.") :]
    if rest.startswith("shared_experts."):
        return "mlp.shared_experts." + rest[len("shared_experts.") :]
    if rest.startswith(("gate.weight", "router_biases", "routed_expert_")):
        return "mlp." + rest
    raise ValueError(f"unmapped Mistral 5 Nano tensor suffix: {rest!r}")


def map_weight_name(raw_name: str, args: Mistral5Args) -> str | None:
    """Consolidated checkpoint tensor name -> model state-dict name.

    Returns None for routed experts, the MTP head and the vision tower (the dense target
    state dict does not own them); raises on an unknown ``layers.<s>.*`` or top-level name.
    """
    if raw_name in ("tok_embeddings.weight", "norm.weight", "output.weight", "wide_residual_readout.read_logit"):
        top = {
            "tok_embeddings.weight": "model.embed_tokens.weight",
            "norm.weight": "model.norm.weight",
            "output.weight": "lm_head.weight",
            "wide_residual_readout.read_logit": "model.wide_residual_readout.read_logit",
        }
        return top[raw_name]
    if raw_name.startswith(_VISION_PREFIXES) or raw_name.startswith("mtp_") or raw_name.startswith("mtp_layers."):
        return None
    if ".experts." in raw_name:
        return None
    match = re.match(r"^layers\.(?P<layer>\d+)\.(?P<rest>.+)$", raw_name)
    if match is None:
        raise ValueError(f"unmapped Mistral 5 Nano tensor name: {raw_name!r}")
    sublayer = int(match["layer"])
    block = args.weight_prefix_block(sublayer)
    if block is None:
        raise ValueError(
            f"checkpoint tensor {raw_name!r}: sublayer {sublayer} is not a mixer or dense-FFN prefix "
            f"in pattern {args.hybrid_layer_pattern!r}"
        )
    return f"model.layers.{block}.{_map_layer_rest(match['rest'])}"


def map_vision_weight_name(raw_name: str) -> str | None:
    """Consolidated vision tensor name -> model state-dict name (``visual.*``); None for any other tensor."""
    if raw_name.startswith("vision_encoder.transformer.layers."):
        return "visual.blocks." + raw_name[len("vision_encoder.transformer.layers.") :]
    if raw_name in _VISION_NAMES:
        return _VISION_NAMES[raw_name]
    # the fake quantizer of the image tokens served the training only
    if raw_name.startswith(_VISION_PREFIXES) and not raw_name.startswith("image_tokens_fake_quantizer."):
        raise ValueError(f"unmapped Mistral 5 Nano vision tensor name: {raw_name!r}")
    return None


def map_mtp_weight_name(raw_name: str, args: Mistral5Args) -> str | None:
    """Consolidated MTP tensor name -> ``Mistral5MTPDraft`` state-dict name.

    Returns None for the routed MTP experts (built as resident banks) and unknown
    prefixes; raises on an unmapped ``mtp_layers.0.*`` suffix.
    """
    if raw_name in ("mtp_linear.weight", "mtp_linear.qscale_weight"):
        return "eagle_linear." + raw_name.split(".", 1)[1]
    if raw_name in ("mtp_norm.weight", "mtp_norm_e.weight", "mtp_norm_h.weight"):
        return raw_name[len("mtp_"):]
    if raw_name.startswith("mtp_layers."):
        match = re.match(r"^mtp_layers\.(?P<layer>\d+)\.(?P<rest>.+)$", raw_name)
        if match is None or int(match["layer"]) != 0:
            raise ValueError(f"unmapped Mistral 5 Nano MTP tensor name: {raw_name!r}")
        rest = match["rest"]
        if rest.startswith("experts."):
            return None
        return f"layers.0.{_map_layer_rest(rest)}"
    if raw_name.startswith("mtp_"):
        raise ValueError(f"unmapped Mistral 5 Nano MTP tensor name: {raw_name!r}")
    return None


def _shard_mtp_for_rank(name: str, t: torch.Tensor, args: Mistral5Args, rank: int, world_size: int) -> torch.Tensor:
    if world_size == 1:
        return t
    if name in ("eagle_linear.weight", "eagle_linear.qscale_weight"):
        local = div_even(2 * args.hidden_size, world_size)
        return _cols(t, name, rank * local, local)
    if name.startswith("layers.0."):
        rest = name[len("layers.0."):]
        if rest.startswith("self_attn."):
            return _shard_sdsa(rest[len("self_attn."):], t, args, rank, world_size)
        if rest.startswith("mlp.shared_experts."):
            sub = rest[len("mlp.shared_experts."):]
            off, count = shared_intermediate_partition(args.moe_intermediate_size, rank=rank, world_size=world_size)
            sharded = _shard_dense_intermediate(sub, t, args.moe_intermediate_size, off, count)
            return t if sharded is None else sharded
    return t


def _tp() -> tuple[int, int]:
    info = try_get_tp_info()
    return (0, 1) if info is None else (info.rank, info.size)


def _slice(t: torch.Tensor, dim: int, off: int, count: int) -> torch.Tensor:
    if off == 0 and count == t.shape[dim]:
        return t
    return t.narrow(dim, off, count).clone()


def _head_range(num_heads: int, rank: int, world_size: int, *, allow_replicate: bool = False) -> tuple[int, int]:
    owner = attn_owner(world_size)
    if owner is not None:
        return (0, num_heads) if rank == owner else (0, 0)
    if allow_replicate and world_size > num_heads:
        assert world_size % num_heads == 0, (world_size, num_heads)
        return 0, num_heads
    local = div_even(num_heads, world_size)
    return rank * local, local


def _rows(t: torch.Tensor, name: str, off: int, count: int) -> torch.Tensor:
    return _slice(t, 0, off, count)


def _cols(t: torch.Tensor, name: str, off: int, count: int) -> torch.Tensor:
    if name.endswith(".qscale_weight"):
        assert off % 32 == 0 and count % 32 == 0, (name, off, count)
        return _slice(t, 1, off // 32, count // 32)
    return _slice(t, 1, off, count)


def _shard_gdp(leaf: str, t: torch.Tensor, args: Mistral5Args, rank: int, world_size: int) -> torch.Tensor:
    k_off, k_n, v_off, v_n = gdn_head_partition(
        args.gdp_n_qk_heads, args.gdp_n_v_heads, rank=rank, world_size=world_size
    )
    nhh, kh, vh = args.gdp_num_householder, args.gdp_qk_head_dim, args.gdp_v_head_dim
    rows = {
        "wq.weight": (k_off * kh, k_n * kh),
        "q_conv1d.weight": (k_off * kh, k_n * kh),
        "wk.weight": (k_off * nhh * kh, k_n * nhh * kh),
        "k_conv1d.weight": (k_off * nhh * kh, k_n * nhh * kh),
        "wv.weight": (v_off * nhh * vh, v_n * nhh * vh),
        "v_conv1d.weight": (v_off * nhh * vh, v_n * nhh * vh),
        "wo_gate.weight": (v_off * vh, v_n * vh),
        "w_beta.weight": (k_off * nhh, k_n * nhh),
        "w_decay.weight": (k_off, k_n),
        "A_log": (k_off, k_n),
        "dt_bias": (k_off, k_n),
        "o_norm.weight": (v_off * vh, v_n * vh),
    }
    if leaf in rows:
        off, count = rows[leaf]
        return _rows(t, leaf, off, count)
    if leaf == "o_proj.weight":
        return _cols(t, leaf, v_off * vh, v_n * vh)
    return t


def _shard_sdsa(leaf: str, t: torch.Tensor, args: Mistral5Args, rank: int, world_size: int) -> torch.Tensor:
    hd = args.head_dim
    q_off, q_n = _head_range(args.num_attention_heads, rank, world_size)
    if leaf in ("wq.weight", "wq.qscale_weight"):
        return _rows(t, leaf, q_off * hd, q_n * hd)
    if leaf in ("wk.weight", "wk.qscale_weight", "wv.weight", "wv.qscale_weight"):
        kv_off, kv_n = _head_range(args.num_key_value_heads, rank, world_size, allow_replicate=True)
        return _rows(t, leaf, kv_off * hd, kv_n * hd)
    if leaf == "o_proj.weight":
        return _cols(t, leaf, q_off * hd, q_n * hd)
    if leaf == "o_proj.qscale_weight":
        return _cols(t, leaf, q_off * hd, q_n * hd)
    return t


def _shard_dense_intermediate(
    leaf: str, t: torch.Tensor, full_inter: int, off: int, count: int
) -> torch.Tensor | None:
    if leaf in ("w1.weight", "w1.qscale_weight"):
        return _rows(t, leaf, off, count)
    if leaf in ("w2.weight",):
        return _cols(t, leaf, off, count)
    if leaf == "w2.qscale_weight":
        return _cols(t, leaf, off, count)
    return None


def _shard_for_rank(name: str, t: torch.Tensor, args: Mistral5Args, rank: int, world_size: int) -> torch.Tensor:
    if world_size == 1:
        return t
    if name == "model.embed_tokens.weight":
        per_rank = div_ceil(t.shape[0], world_size)
        start = rank * per_rank
        end = min(start + per_rank, t.shape[0])
        local = t[start:end].clone()
        if local.shape[0] < per_rank:
            local = torch.cat([local, local.new_zeros(per_rank - local.shape[0], *local.shape[1:])], dim=0)
        return local
    if name == "lm_head.weight":
        shards = vocab_shards(t.shape[0], world_size)
        if shards is not None:
            off, rows = shards[rank]
            return t[off:off + rows].clone()
        per_rank = div_ceil(t.shape[0], world_size)
        start = rank * per_rank
        end = min(start + per_rank, t.shape[0])
        local = t[start:end].clone()
        if local.shape[0] < per_rank:
            local = torch.cat([local, local.new_zeros(per_rank - local.shape[0], *local.shape[1:])], dim=0)
        return local
    if not name.startswith("model.layers."):
        return t
    parts = name.split(".")
    block = int(parts[2])
    rest = ".".join(parts[3:])
    spec = args.layer_specs[block]
    if rest.startswith("self_attn."):
        leaf = rest[len("self_attn."):]
        if spec.is_gdp:
            return _shard_gdp(leaf, t, args, rank, world_size)
        return _shard_sdsa(leaf, t, args, rank, world_size)
    if rest.startswith("mlp."):
        leaf = rest[len("mlp."):]
        if spec.is_moe and leaf.startswith("shared_experts."):
            sub = leaf[len("shared_experts."):]
            off, count = shared_intermediate_partition(args.moe_intermediate_size, rank=rank, world_size=world_size)
            sharded = _shard_dense_intermediate(sub, t, args.moe_intermediate_size, off, count)
            return t if sharded is None else sharded
        if spec.ffn == "dense":
            off, count = intermediate_partition(args.intermediate_size, rank=rank, world_size=world_size)
            sharded = _shard_dense_intermediate(leaf, t, args.intermediate_size, off, count)
            return t if sharded is None else sharded
    return t


def iter_weights(
    model_path: str,
    device: torch.device,
    *,
    include_moe_experts: bool = False,
    include_non_moe: bool = True,
    include_vision: bool = False,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Dense target weights of the consolidated checkpoint, mapped to model names and
    sharded for the current TP rank (GDP/SDSA heads, dense/shared intermediate, vocab).

    Routed experts are served from the offload cache (``iter_expert_pieces``, sliced to the
    rank's intermediate range by the expert kernel's ``pack``) and the MTP head by
    ``iter_mtp_weights``. ``include_vision`` adds the tower (``visual.*``), whole on the rank that asks.
    """
    if include_moe_experts:
        raise ValueError(
            "Mistral 5 Nano routed experts are served from the offload cache; "
            "run with --moe-strategy offload (include_moe_experts must be False)."
        )
    if not include_non_moe:
        return
    args = _args_for(model_path, None)
    rank, world_size = _tp()
    reader = ShardReader(model_path, device)
    try:
        for raw_name in reader.names():  # per-shard handles are opened lazily
            mapped = map_weight_name(raw_name, args)
            if mapped is None:
                if include_vision and (visual := map_vision_weight_name(raw_name)) is not None:
                    yield visual, _vision_tensor(visual, reader.get_tensor(raw_name))
                continue
            tensor = reader.get_tensor(raw_name)
            yield mapped, _shard_for_rank(mapped, tensor, args, rank, world_size)
    finally:
        reader.close()


def _vision_tensor(name: str, tensor: torch.Tensor) -> torch.Tensor:
    # the patch convolution (stride = kernel) runs as a matrix product over flat patches
    return tensor.flatten(1) if name == "visual.patch_embed.weight" else tensor


def iter_vision_weights(model_path: str, device: torch.device) -> Iterator[tuple[str, torch.Tensor]]:
    """The vision tower alone, named as iter_weights names it."""
    reader = ShardReader(model_path, device)
    try:
        for raw_name in reader.names():
            if (name := map_vision_weight_name(raw_name)) is not None:
                yield name, _vision_tensor(name, reader.get_tensor(raw_name))
    finally:
        reader.close()


def _bank_layer_for_prefix(args: Mistral5Args, match: re.Match, include_mtp: bool = True) -> int | None:
    if match.group("mtp") is not None:
        if not include_mtp or int(match.group("mtp")) != 0:
            return None
        if not (args.mtp_n_layers >= 1 and args.mtp_is_moe):
            return None
        return args.num_moe_layers
    sublayer = int(match.group("layer"))
    for spec in args.layer_specs:
        if spec.is_moe and spec.mixer_sublayer == sublayer:
            return args.moe_bank_index(spec.block)
    return None


def iter_expert_pieces(
    model_path: str,
    config: Any,
    kind: QuantKind,
    *,
    layers: Any = None,
    parallel: bool | None = False,
    workers: int = 8,
    chunk: int = 8 << 20,
):
    """Routed MXFP4 experts, one piece per expert: ``w1`` [1,4096,384] U8, ``w1_scale``
    [1,4096,24] U8, ``w2`` [1,768,2048] U8, ``w2_scale`` [1,768,128] U8.

    Bank layers: 0..27 are the 28 trunk MoE blocks in block order (checkpoint prefixes
    are their mixer sublayers); bank layer 28 is the MTP block (prefix ``mtp_layers.0``).
    ``layers`` filters by bank layer id. Returns None for other quant kinds so the
    generic readers handle them.
    """
    if kind is not QuantKind.MXFP4:
        return None
    from freetoken.moe.expert_pieces import per_expert_pieces

    args = _args_for(model_path, config)
    keep = None if layers is None else set(int(x) for x in layers)

    def locate(raw_name: str):
        match = _EXPERT_RE.match(raw_name)
        if match is None:
            return None
        bank_layer = _bank_layer_for_prefix(args, match)
        if bank_layer is None or (keep is not None and bank_layer not in keep):
            return None
        role = match["proj"] + ("" if match["kind"] == "weight" else "_scale")
        return bank_layer, int(match["expert"]), role

    if parallel:
        from freetoken.models.weight import iter_expert_tensors_parallel

        tensors = iter_expert_tensors_parallel(
            model_path, lambda n: locate(n) is not None, workers=workers, chunk=chunk
        )
        return per_expert_pieces(tensors, locate, tensors_per_expert=4)

    def _serial():
        # Read each shard in file order (header offsets) as zero-copy mmap views: the index
        # order jumps across shards and safe_open copied every tensor (a ~70 MB/s load).
        import mmap

        from freetoken.models.weight import _ST_DTYPE

        folder = download_hf_weight(model_path)
        by_shard: dict[str, list[str]] = {}
        for raw_name, shard in safetensors_weight_map(folder).items():
            if locate(raw_name) is not None:
                by_shard.setdefault(shard, []).append(raw_name)
        held = []
        for shard in sorted(by_shard):
            path = os.path.join(folder, shard)
            fd = os.open(path, os.O_RDONLY)
            try:
                buf = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            finally:
                os.close(fd)
            held.append(buf)
            header_len = struct.unpack("<Q", buf[:8])[0]
            header = json.loads(buf[8:8 + header_len])
            base = 8 + header_len
            names = sorted(by_shard[shard], key=lambda n: header[n]["data_offsets"][0])
            for raw_name in names:
                meta = header[raw_name]
                b, e = meta["data_offsets"]
                dtype = _ST_DTYPE[meta["dtype"]]
                count = (e - b) // torch.empty((), dtype=dtype).element_size()
                t = torch.frombuffer(buf, dtype=dtype, count=count, offset=base + b)
                yield raw_name, t.view(*meta["shape"]) if meta["shape"] else t
        # views may still be referenced by the caller until the generator closes; mmaps
        # close when the generator and its last views are dropped

    return per_expert_pieces(_serial(), locate, tensors_per_expert=4)


def iter_mtp_weights(model_path: str, device: torch.device, config: Any | None = None) -> Iterator[tuple[str, torch.Tensor]]:
    """Dense MTP draft tensors of the checkpoint (``mtp_linear``, ``mtp_norm*``, ``mtp_layers.0.*``
    except experts), mapped to ``Mistral5MTPDraft`` state-dict names and sharded for the current TP rank."""
    args = _args_for(model_path, config)
    rank, world_size = _tp()
    reader = ShardReader(model_path, device)
    try:
        for raw_name in reader.names():
            mapped = map_mtp_weight_name(raw_name, args)
            if mapped is None:
                continue
            tensor = reader.get_tensor(raw_name)
            yield mapped, _shard_mtp_for_rank(mapped, tensor, args, rank, world_size)
    finally:
        reader.close()


def iter_mtp_expert_pieces(model_path: str, config: Any | None = None):
    """Routed MXFP4 experts of the MTP block (``mtp_layers.0.experts.*``) as bank layer 0 pieces."""
    from freetoken.moe.expert_pieces import per_expert_pieces

    def locate(raw_name: str):
        match = _MTP_EXPERT_RE.match(raw_name)
        if match is None:
            return None
        role = match["proj"] + ("" if match["kind"] == "weight" else "_scale")
        return 0, int(match["expert"]), role

    def _serial():
        import mmap

        from freetoken.models.weight import _ST_DTYPE

        folder = download_hf_weight(model_path)
        by_shard: dict[str, list[str]] = {}
        for raw_name, shard in safetensors_weight_map(folder).items():
            if locate(raw_name) is not None:
                by_shard.setdefault(shard, []).append(raw_name)
        held = []
        for shard in sorted(by_shard):
            path = os.path.join(folder, shard)
            fd = os.open(path, os.O_RDONLY)
            try:
                buf = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            finally:
                os.close(fd)
            held.append(buf)
            header_len = struct.unpack("<Q", buf[:8])[0]
            header = json.loads(buf[8:8 + header_len])
            base = 8 + header_len
            names = sorted(by_shard[shard], key=lambda n: header[n]["data_offsets"][0])
            for raw_name in names:
                meta = header[raw_name]
                b, e = meta["data_offsets"]
                dtype = _ST_DTYPE[meta["dtype"]]
                count = (e - b) // torch.empty((), dtype=dtype).element_size()
                t = torch.frombuffer(buf, dtype=dtype, count=count, offset=base + b)
                yield raw_name, t.view(*meta["shape"]) if meta["shape"] else t

    return per_expert_pieces(_serial(), locate, tensors_per_expert=4)


__all__ = [
    "iter_weights", "iter_expert_pieces", "iter_vision_weights", "map_weight_name", "map_vision_weight_name",
    "iter_mtp_weights", "iter_mtp_expert_pieces", "map_mtp_weight_name",
]
