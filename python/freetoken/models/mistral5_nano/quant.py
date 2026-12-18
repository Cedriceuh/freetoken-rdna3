"""Quantization config for Mistral 5 Nano (``mistral_large5``).

The checkpoint has no HF ``quantization_config``: dense weights are stored BF16
(some with a ``qscale_weight`` companion for the reference MXFP8 path, kept as
metadata by the family loader), while the routed experts are packed MXFP4 with
e8m0 scales and W4A8 activation rounding at block 32 (``params.json``
``quantization.block_size_in``). This dialect maps only ``*.experts`` modules to
``QuantKind.MXFP4``; everything else resolves to bf16.
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar

from freetoken.layers.quantization import LayerKind, MoEConfig, QuantConfig, QuantKind, QuantScheme
from freetoken.layers.quantization.names import is_routed_expert
from freetoken.layers.quantization.scheme import mxfp4_scheme


class Mistral5QuantConfig(QuantConfig):
    dialect = "mistral_large5"
    STORAGE: ClassVar[dict[QuantKind, dict[str, str]]] = {
        QuantKind.MXFP4: {"weight": "weight", "weight_scale": "weight_scale"},
    }
    SCHEME: ClassVar[QuantScheme] = mxfp4_scheme()

    def __init__(self, q: dict[str, Any] | None = None, hf_config: Any = None, *, name_map=None, unquantized=()):
        from freetoken.distributed.split import set_intermediate_unit

        super().__init__(name_map, unquantized)
        self.block = 32
        quant = getattr(hf_config, "quantization", None) if hf_config is not None else None
        if isinstance(quant, dict):
            self.block = int(quant.get("block_size_in") or self.block)
        # a rank's expert slice must hold whole 32-value e8m0 blocks (uneven TP split)
        set_intermediate_unit(self.block)

    @classmethod
    def claims(cls, q: dict[str, Any]) -> bool:
        return str(q.get("quant_method") or "").lower() == cls.dialect

    def scheme_for_name(self, name: str) -> QuantScheme | None:
        return self.SCHEME if is_routed_expert(name) else None

    def layer_config(self, layer: Any, layer_kind: LayerKind, scheme: QuantScheme | None):
        cfg = super().layer_config(layer, layer_kind, scheme)
        if layer_kind is LayerKind.MOE and scheme is not None and scheme.kind is QuantKind.MXFP4:
            cfg = dataclasses.replace(cfg, act_block=self.block)
        return cfg


def make_quant_config(hf_config: Any, *, name_map=None, unquantized=(), model_path: str | None = None):
    cfg = Mistral5QuantConfig(hf_config=hf_config, name_map=name_map, unquantized=unquantized)
    cfg.model_path = model_path
    return cfg


__all__ = ["Mistral5QuantConfig", "make_quant_config"]
