"""ERNIE 5.5 Flash (``ernie5_5``): the loader's layout contract, checked against the served file's tensor table.

``gguf.check_layout`` is what makes ``iter_gguf_weights`` trustworthy -- every declared tensor present,
every tensor of the file claimed exactly once, every dimension and every ggml type as WORK/SPEC.md §1
records them -- and a refusal has to name the tensor. The five shards' headers stand in for the 129 GiB
of weights: ``fixtures/tensor-map-q3km.json`` carries, per tensor, its name, ggml dims, ggml type and
byte size, i.e. everything the check reads. No weights are copied into the repository.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from freetoken.models.ernie55 import ARCH, Ernie55Args
from freetoken.models.ernie55.gguf import Q3_K_M_EXPERT_TYPES, check_layout, state_dict_keys, tensor_specs
from freetoken.models.gguf.reader import GgufTensorInfo
from freetoken.third_party.gguf.constants import GGMLQuantizationType

FIXTURES = Path(__file__).parent / "fixtures"
METADATA = json.loads((FIXTURES / "config-gguf-q3km.json").read_text())
_SHARDS = json.loads((FIXTURES / "tensor-map-q3km.json").read_text())["shards"]
TENSORS = {tensor["name"]: tensor for shard in _SHARDS for tensor in shard["tensors"]}
VOCAB_SIZE = TENSORS["token_embd.weight"]["dims"][1]


def _args(metadata: dict | None = None) -> Ernie55Args:
    return Ernie55Args.from_metadata(METADATA if metadata is None else metadata)


def _index(tensors: dict | None = None) -> dict[str, GgufTensorInfo]:
    """The file's tensor table as ``gguf_tensor_index`` returns it, from the headers alone."""
    return {
        name: GgufTensorInfo(name, "shard.gguf", 0, t["bytes"], int(GGMLQuantizationType[t["type"]]), tuple(t["dims"]))
        for name, t in (TENSORS if tensors is None else tensors).items()
    }


def test_the_served_file_is_exactly_the_map():
    specs = tensor_specs(_args(), VOCAB_SIZE)
    assert set(specs) == set(TENSORS)
    check_layout(_args(), VOCAB_SIZE, _index())


def test_every_float_tensor_of_the_file_is_one_the_engine_consumes_as_float():
    """The loader yields a float tensor for the bucket, so the file must not have quantized one of them."""
    specs = tensor_specs(_args(), VOCAB_SIZE)
    floats = {name for name, (_, bucket) in specs.items() if bucket == "float"}
    # everything 1-D or small, the mHC mixers, the compressor APE, and the indexer's BF16 projections
    assert floats == {name for name, t in TENSORS.items() if t["type"] in ("F32", "BF16")}
    assert TENSORS["blk.7.indexer.attn_q_b.weight"]["type"] == "BF16" and "blk.7.indexer.attn_q_b.weight" in floats
    assert "blk.0.attn_output_a.weight" not in floats  # a grouped GEMM stays in its ggml blocks


def test_the_expert_banks_are_the_served_quantization():
    args = _args()
    specs = tensor_specs(args, VOCAB_SIZE)
    experts = {name for name, (_, bucket) in specs.items() if bucket == "expert"}
    assert experts == {
        f"blk.{layer}.ffn_{proj}_exps.weight" for layer in range(1, args.num_layers) for proj in ("gate", "up", "down")
    }
    assert len(experts) == 42 * 3
    # the tensors the loader sizes the banks from, in the order the bank reads them (w1 = gate, w3 = up, w2 = down)
    roles = dict(zip(("w1", "w3", "w2"), ("gate", "up", "down")))
    for role, ggml_type in Q3_K_M_EXPERT_TYPES:
        info = TENSORS[f"blk.1.ffn_{roles[role]}_exps.weight"]
        assert info["type"] == ggml_type
        assert info["dims"] == [args.expert_intermediate_size, args.expert_intermediate_size, args.num_experts]


def test_the_loader_names_every_tensor_once():
    """What ``iter_gguf_weights`` yields, name for name, from the headers: 1,471 tensors -> 1,465 keys."""
    keys = state_dict_keys(_args(), _index())
    sources = [name for names in keys.values() for name in names]
    assert len(sources) == len(set(sources)) == len(TENSORS) == 1471
    assert len(keys) == 1471 - len(_args().mla_dsa_layer_ids)  # the six kv_b pairs load as one module
    assert sum(len(names) == 2 for names in keys.values()) == 6
    assert {key for key, names in keys.items() if len(names) == 2} == {
        f"model.layers.{layer}.attn.kv_b_proj.weight" for layer in _args().mla_dsa_layer_ids
    }
    # the routed banks are one key each and the pair of selection parameters keeps the map's spelling
    banks = (".experts.0.w1.weight", ".experts.0.w3.weight", ".experts.0.w2.weight")
    assert sum(key.endswith(banks) for key in keys) == 126
    assert keys["model.layers.1.ffn.gate.bias"] == ("blk.1.exp_probs_b.bias",)
    assert keys["model.layers.7.attn.indexer.k_norm.bias"] == ("blk.7.indexer.k_norm.bias",)
    assert sum(key.endswith(".bias") for key in keys) == 42 + len(_args().mla_dsa_layer_ids)


def test_a_tensor_the_map_does_not_know_is_refused():
    tensors = dict(TENSORS)
    tensors["blk.0.attn_router.weight"] = {**tensors["blk.0.attn_gate.weight"]}
    with pytest.raises(ValueError, match="blk.0.attn_router.weight"):
        check_layout(_args(), VOCAB_SIZE, _index(tensors))


def test_a_declared_tensor_the_file_lacks_is_refused():
    tensors = dict(TENSORS)
    del tensors["blk.7.attn_k_b.weight"]
    with pytest.raises(ValueError, match="blk.7.attn_k_b.weight"):
        check_layout(_args(), VOCAB_SIZE, _index(tensors))


def test_a_dimension_the_map_does_not_declare_is_refused():
    # the two geometries' q_b: 64 x 512 on an HCA layer, 64 x 256 on the MLA-DSA one
    tensors = dict(TENSORS)
    tensors["blk.1.attn_q_b.weight"] = {
        **tensors["blk.1.attn_q_b.weight"],
        "dims": list(TENSORS["blk.7.attn_q_b.weight"]["dims"]),
    }
    with pytest.raises(ValueError, match="blk.1.attn_q_b.weight"):
        check_layout(_args(), VOCAB_SIZE, _index(tensors))


def test_a_quantized_tensor_the_map_reads_as_float_is_refused():
    tensors = dict(TENSORS)
    tensors["blk.1.attn_norm.weight"] = {**tensors["blk.1.attn_norm.weight"], "type": "Q8_0"}
    with pytest.raises(ValueError, match="blk.1.attn_norm.weight"):
        check_layout(_args(), VOCAB_SIZE, _index(tensors))


@pytest.mark.parametrize("proj", ["ffn_up_exps", "ffn_gate_exps"])
def test_the_gate_and_up_banks_must_share_a_ggml_type(proj):
    """The banks read them as one gate_up matrix, so a file that split their types is not servable."""
    tensors = dict(TENSORS)
    tensors[f"blk.1.{proj}.weight"] = {**tensors[f"blk.1.{proj}.weight"], "type": "Q4_K"}
    with pytest.raises(ValueError, match="ffn_"):
        check_layout(_args(), VOCAB_SIZE, _index(tensors))


def test_a_second_architecture_revision_is_refused():
    # compress_ratios decides the layer kinds: with layer 0 an MLA-DSA layer the file's template moves
    md = {**METADATA, f"{ARCH}.attention.compress_ratios": [0, 128] + [128] * 41}
    with pytest.raises(ValueError, match=r"blk\.0\."):
        check_layout(_args(md), VOCAB_SIZE, _index())
    # one more layer than the file carries is a missing template, not a smaller model
    ratios = [*METADATA[f"{ARCH}.attention.compress_ratios"], 128]
    md = {**METADATA, f"{ARCH}.block_count": 44, f"{ARCH}.attention.compress_ratios": ratios}
    with pytest.raises(ValueError, match=r"blk\.43\."):
        check_layout(_args(md), VOCAB_SIZE, _index())
    # a wider vocabulary is a different head
    with pytest.raises(ValueError, match="token_embd.weight"):
        check_layout(_args(), VOCAB_SIZE + 1, _index())
