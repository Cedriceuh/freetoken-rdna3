"""ERNIE 5.5 Flash (``ernie5_5``), served from a llama.cpp GGUF.

43 decoder layers in two latent-KV MLA geometries: 37 HCA layers (``compress_ratios`` 128, one KV
entry per 128 tokens, a 128-token window, no ``kv_b_proj``) and 6 MLA-DSA layers
(7/14/21/28/35/42, the ``glm_moe_dsa`` MLA geometry plus an indexer keeping the top 2048 rows).
Every layer runs 4 mHC residual streams, 512 sigmoid-routed experts top-10 in a 2048-wide latent
space and one shared SiTU-GLU expert; the head applies MultiMax to the fp32 logits.

Served checkpoint: ``Xylolabs/ERNIE-5.5-Flash-Preview-Q3_K_M`` (standard GGUF, 5 shards,
129.0 GiB; llama.cpp PR #31925's ``ernie5_5``). It carries no DSpark drafter.

Shipped today: the metadata parsing (``args.py``), the engine config (``config.py``), the loader's
tensor map with the expert layout and the weight loading itself (``gguf.py``), and the block forward
in eager torch, split the way the kernels will be: ``ops.py`` (norms, RoPE, MultiMax, the weight
holders), ``mhc.py`` (the four streams), ``hca.py`` (the compressed KV tier), ``attention.py`` (the
MLA-DSA backend and the per-layer dispatch), ``moe.py`` (the routers, the experts' lookup, the shared
expert), ``model.py`` (the block and the head) and ``serving.py`` (hooks). ``work/ernie55/tools/
layer_parity.py`` diffs it per stage against the CPU reference on the real weights.
Serving needs the HCA compressed-KV pool, the MoE kernels, the TP layout and the expert tier
(PLAN.md P2/P3), so ``Ernie55ForCausalLM`` still raises ``NotImplementedError``.
"""

from .args import ARCH, HCA_LAYER, MLA_DSA_LAYER, Ernie55Args, layer_kind
from .config import HIDDEN_ACT, parse_gguf_config
from .gguf import (
    EXPERT_TENSORS,
    check_layout,
    expert_bases,
    iter_gguf_weights,
    layer_leaves,
    layer_map,
    tensor_map,
    tensor_specs,
    to_gguf,
)
from .ggml_moe import GgmlLatentMoE
from .model import (
    DenseMlp,
    DsaAttention,
    Ernie55Block,
    Ernie55ForCausalLM,
    Ernie55Head,
    HcaAttention,
    SparseMoE,
    multimax,
    rms_norm,
    situ_glu,
)

__all__ = [
    "ARCH",
    "EXPERT_TENSORS",
    "HCA_LAYER",
    "HIDDEN_ACT",
    "MLA_DSA_LAYER",
    "DenseMlp",
    "GgmlLatentMoE",
    "DsaAttention",
    "Ernie55Args",
    "Ernie55Block",
    "Ernie55ForCausalLM",
    "Ernie55Head",
    "HcaAttention",
    "SparseMoE",
    "check_layout",
    "expert_bases",
    "iter_gguf_weights",
    "layer_kind",
    "layer_leaves",
    "layer_map",
    "multimax",
    "parse_gguf_config",
    "rms_norm",
    "situ_glu",
    "tensor_map",
    "tensor_specs",
    "to_gguf",
]
