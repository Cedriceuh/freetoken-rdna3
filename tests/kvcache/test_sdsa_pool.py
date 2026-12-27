"""SDSAKVCache: paged MQA BF16 K/V, 132-byte index rows, TP-replicated KV head, cost model."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from freetoken.attention import AttnType
from freetoken.kvcache.base import spec_kv_bytes_per_token
from freetoken.kvcache.sdsa_pool import INDEXER_ROW_BYTES, SDSAKVCache
from freetoken.models.config import KVCacheGroupSpec

DEV = torch.device("cpu")


@pytest.fixture(autouse=True)
def _tp(monkeypatch):
    from freetoken.distributed.info import DistributedInfo

    monkeypatch.setattr("freetoken.kvcache.mha_pool.get_tp_info", lambda: DistributedInfo(rank=0, size=1))


def _pool(num_pages=2, page_size=64, layer_ids=(3, 7)):
    return SDSAKVCache(
        num_kv_heads=1,
        num_layers=40,
        head_dim=256,
        num_pages=num_pages,
        page_size=page_size,
        dtype=torch.bfloat16,
        device=DEV,
        index_head_dim=128,
        num_index_layers=len(layer_ids),
        layer_ids=layer_ids,
    )


def test_pool_shapes_and_index_rows():
    pool = _pool()
    assert pool.k_cache(3).shape == (2, 64, 1, 256)
    assert pool.v_cache(7).shape == (2, 64, 1, 256)
    assert pool.index_k_rows(3).shape == (128, INDEXER_ROW_BYTES)
    with pytest.raises(KeyError):
        pool.k_cache(0)
    rows = torch.randint(0, 256, (4, INDEXER_ROW_BYTES), dtype=torch.uint8)
    slots = torch.tensor([5, 6, 70, 71], dtype=torch.int32)
    pool.store_index_rows(rows, slots, 7)
    got = pool.index_k_rows(7)
    assert torch.equal(got[slots.long()], rows)
    assert got[0].abs().sum().item() == 0  # other slots untouched
    assert pool.index_k_rows(3).abs().sum().item() == 0  # other layer untouched


def test_pool_rebuild_and_cost_model():
    pool = _pool()
    spec = KVCacheGroupSpec(
        name="full",
        layer_ids=(3, 7),
        num_kv_heads=1,
        head_dim=256,
        sliding_window=None,
        index_head_dim=128,
        num_index_layers=2,
        index_ratio=1,
        index_row_bytes=132,
        attn_type=AttnType.SDSA,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(kv_cache_group_specs=lambda: (spec,)),
        page_size=64,
        dtype=torch.bfloat16,
        tp_info=SimpleNamespace(size=1),
    )
    # 2 slabs x 1 kv head x 256 dims x 2 bytes x 2 layers + 2 index layers x 132 bytes
    assert spec_kv_bytes_per_token(spec, config) == 2 * 256 * 2 * 2 + 132 * 2
    assert pool.unit_bytes()[0] == spec_kv_bytes_per_token(spec, config)
    assert SDSAKVCache.kv_cost(config)[0] == spec_kv_bytes_per_token(spec, config) * 64
    pool.rebuild(4)
    assert pool.k_cache(3).shape == (4, 64, 1, 256)
    assert pool.index_k_rows(7).shape == (256, INDEXER_ROW_BYTES)


def test_sdsa_host_kv_cost_prices_only_index_slab_in_vram(monkeypatch):
    from freetoken.kvcache.sdsa_pool import SDSAKVCache
    from freetoken.models.config import KVCacheGroupSpec

    spec = KVCacheGroupSpec(
        name="full",
        layer_ids=(3, 7),
        num_kv_heads=1,
        head_dim=256,
        sliding_window=None,
        index_head_dim=128,
        num_index_layers=2,
        index_ratio=1,
        index_row_bytes=132,
        attn_type=AttnType.SDSA,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(kv_cache_group_specs=lambda: (spec,)),
        page_size=64,
        dtype=torch.bfloat16,
        tp_info=SimpleNamespace(size=1, rank=0),
    )
    monkeypatch.setenv("FREETOKEN_SDSA_KV_HOST", "1")
    assert SDSAKVCache.kv_cost(config)[0] == 132 * 2 * 64
    monkeypatch.setenv("FREETOKEN_SDSA_KV_HOST", "0")
    assert SDSAKVCache.kv_cost(config)[0] == (2 * 256 * 2 * 2 + 132 * 2) * 64


def test_pool_replicates_the_single_kv_head_at_tp2(monkeypatch):
    from freetoken.distributed.info import DistributedInfo

    for rank in (0, 1):
        monkeypatch.setattr(
            "freetoken.kvcache.mha_pool.get_tp_info", lambda rank=rank: DistributedInfo(rank=rank, size=2)
        )
        pool = _pool()
        # 1 KV head < 2 ranks -> replicated: each rank stores the same one head.
        assert pool.k_cache(3).shape == (2, 64, 1, 256)
        assert pool.index_k_rows(3).shape == (128, INDEXER_ROW_BYTES)


def test_pool_validates_geometry():
    with pytest.raises(ValueError, match="page_size=64"):
        _pool(page_size=32)
    with pytest.raises(ValueError, match="index_head_dim=128"):
        SDSAKVCache(
            num_kv_heads=1, num_layers=40, head_dim=256, num_pages=2, page_size=64,
            dtype=torch.bfloat16, device=DEV, index_head_dim=64,
            num_index_layers=1, layer_ids=(3,),
        )
    with pytest.raises(ValueError, match="num_index_layers"):
        SDSAKVCache(
            num_kv_heads=1, num_layers=40, head_dim=256, num_pages=2, page_size=64,
            dtype=torch.bfloat16, device=DEV, index_head_dim=128,
            num_index_layers=2, layer_ids=(3,),
        )


def test_resolve_pool_class_and_factory():
    from freetoken.kvcache import create_kvcache_pool, resolve_pool_class
    from freetoken.models.config import ModelConfig, RotaryConfig, SDSAAttentionGroupConfig

    mc = ModelConfig(
        num_layers=4, num_qo_heads=16, num_kv_heads=1, head_dim=256, hidden_size=3072,
        vocab_size=1000, intermediate_size=1024, rms_norm_eps=1e-5,
        rotary_config=RotaryConfig(head_dim=256, rotary_dim=0, max_position=1024, base=1e4, scaling=None),
        hidden_act="clamped_relu2", tie_word_embeddings=False, num_experts=0,
        num_experts_per_tok=0, moe_intermediate_size=0, norm_topk_prob=False,
        model_type="mistral_large5", architectures=["MistralLarge5ForCausalLM"],
        attention_groups=(
            SDSAAttentionGroupConfig(
                name="full", layer_ids=(3,), num_kv_heads=1, head_dim=256,
                rotary_config=RotaryConfig(head_dim=256, rotary_dim=0, max_position=1024, base=1e4, scaling=None),
                index_n_heads=4, index_head_dim=128, index_topk=2048,
            ),
        ),
    )
    assert resolve_pool_class(mc) is SDSAKVCache
    pool = create_kvcache_pool(mc, num_pages=2, page_size=64, device=DEV, dtype=torch.bfloat16)
    assert isinstance(pool, SDSAKVCache)
    assert pool.index_k_rows(3).shape == (128, INDEXER_ROW_BYTES)


def test_sdsa_host_kv_staging_prices_one_layer_and_allocates_when_enabled(monkeypatch):
    import freetoken.kvcache.sdsa_pool as sp
    from freetoken.models.config import KVCacheGroupSpec

    spec = KVCacheGroupSpec(
        name="full", layer_ids=(3, 7), num_kv_heads=1, head_dim=256, sliding_window=None,
        index_head_dim=128, num_index_layers=2, index_ratio=1, index_row_bytes=132,
        attn_type=AttnType.SDSA,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(kv_cache_group_specs=lambda: (spec,)),
        page_size=64, dtype=torch.bfloat16, tp_info=SimpleNamespace(size=1, rank=0),
    )
    monkeypatch.setenv("FREETOKEN_SDSA_KV_HOST", "1")
    monkeypatch.setattr(sp, "_SDSA_STAGE_SELECTED", True)
    # index slab (2 layers x 132 B) + one staged K/V layer (2 x 256 x 2 B), per token
    assert SDSAKVCache.kv_cost(config)[0] == (132 * 2 + 2 * 256 * 2) * 64
    # with the host flag off no staging buffer is made even when the env is set
    monkeypatch.setenv("FREETOKEN_SDSA_KV_HOST", "0")
    pool = _pool()
    assert pool.has_staging is False
    # the staging buffer is allocated for host K/V pools (plain tensors on the CPU test device here)
    monkeypatch.setenv("FREETOKEN_SDSA_KV_HOST", "1")
    from freetoken.kernel import host_mapped
    monkeypatch.setattr(host_mapped, "host_mapped_empty", lambda shape, dtype, device: torch.empty(shape, dtype=dtype))
    pool2 = _pool(num_pages=3)
    assert pool2.has_staging is True
    assert pool2._staging.shape == (2, 3, 64, 1, 256)


def test_sdsa_staged_kv_wires_selected_and_whole_page_staging(monkeypatch):
    import freetoken.kvcache.sdsa_pool as sp
    from freetoken.kernel import host_mapped
    from freetoken.kernel.triton.qsa import stage as stage_mod

    monkeypatch.setenv("FREETOKEN_SDSA_KV_HOST", "1")
    monkeypatch.setattr(sp, "_SDSA_STAGE_SELECTED", True)
    monkeypatch.setattr(host_mapped, "host_mapped_empty", lambda shape, dtype, device: torch.empty(shape, dtype=dtype))
    pool = _pool(num_pages=3, layer_ids=(3, 7))
    assert pool.has_staging and pool._staging.shape == (2, 3, 64, 1, 256)
    calls = {}

    def fake_selected(src_k, dst_k, src_v, dst_v, pages, indices, t2r, bt, mark, stamp):
        calls["selected"] = (src_k.shape, src_v.shape, dst_k.shape, dst_v.shape, pages.tolist(), stamp)
        calls["bufs"] = (src_k, dst_k, src_v, dst_v)

    monkeypatch.setattr(stage_mod, "stage_selected_pages", fake_selected)
    pages = torch.tensor([0, 2], dtype=torch.int32)
    indices = torch.zeros((2, 4), dtype=torch.int32)
    t2r = torch.zeros(2, dtype=torch.int32)
    bt = torch.zeros((1, 3), dtype=torch.int32)
    k, v = pool.staged_kv(3, pages, indices, t2r, bt)
    assert k.data_ptr() == pool._staging[0].data_ptr() and v.data_ptr() == pool._staging[1].data_ptr()
    assert calls["selected"] == ((3, 64, 1, 256), (3, 64, 1, 256), (3, 64, 1, 256), (3, 64, 1, 256),
                                 [0, 2], 1)
    k2, v2 = pool.staged_kv(7, pages, indices, t2r, bt)
    assert calls["selected"][-1] == 2 and k2.data_ptr() == pool._staging[0].data_ptr()
    # whole-page path without indices
    whole = []
    monkeypatch.setattr(stage_mod, "stage_pages", lambda src, dst, p: whole.append((src.shape, dst.shape, p.tolist())))
    k3, v3 = pool.staged_kv(3, pages)
    assert len(whole) == 2 and k3.data_ptr() == pool._staging[0].data_ptr() and v3.data_ptr() == pool._staging[1].data_ptr()


def test_sdsa_fp8_ds_mla_pool_layout_and_cost_in_vram_and_on_the_host(monkeypatch):
    import freetoken.kvcache.sdsa_pool as sp
    from freetoken.distributed.info import DistributedInfo
    from freetoken.kernel import host_mapped
    from freetoken.kvcache.format import FP8_DS_MLA

    monkeypatch.setattr("freetoken.kvcache.mha_pool.get_tp_info", lambda: DistributedInfo(rank=0, size=1))
    assert FP8_DS_MLA.row_bytes(256, torch.bfloat16) == 264  # one slab: 256 e4m3 bytes + 2 fp32 scales
    pool = SDSAKVCache(
        num_kv_heads=1, num_layers=40, head_dim=256, num_pages=2, page_size=64,
        dtype=torch.bfloat16, device=torch.device("cpu"), index_head_dim=128, num_index_layers=1,
        layer_ids=(3,), kv_format=FP8_DS_MLA,
    )
    assert pool.k_cache(3).dtype is torch.uint8 and pool.k_cache(3).shape == (2, 64, 1, 256)
    assert pool.k_scale(3).shape == (128, 1, 2) and pool.k_scale(3).dtype is torch.float32
    # 528 B per token a layer (two 264 B slabs) + 132 B index row a layer
    assert pool.unit_bytes()[0] == 528 + 132
    monkeypatch.setenv("FREETOKEN_SDSA_KV_HOST", "1")
    monkeypatch.setattr(sp, "_SDSA_STAGE_SELECTED", True)
    asked = []
    monkeypatch.setattr(host_mapped, "host_mapped_empty",
                        lambda shape, dtype, device: asked.append((shape, dtype)) or torch.ones(shape, dtype=dtype))
    pool = SDSAKVCache(
        num_kv_heads=1, num_layers=40, head_dim=256, num_pages=2, page_size=64,
        dtype=torch.bfloat16, device=torch.device("cpu"), index_head_dim=128, num_index_layers=1,
        layer_ids=(3,), kv_format=FP8_DS_MLA,
    )
    # the codes only are on the host, zeroed; the staging buffer holds one layer's codes
    assert asked == [((2, 1, 2, 64, 1, 256), torch.uint8)] and not pool.k_cache(3).any()
    assert pool._staging.dtype is torch.uint8 and pool._staging.shape == (2, 2, 64, 1, 256)
    from freetoken.models.config import KVCacheGroupSpec

    spec = KVCacheGroupSpec(
        name="full", layer_ids=(3, 7), num_kv_heads=1, head_dim=256, sliding_window=None,
        index_head_dim=128, num_index_layers=2, index_ratio=1, index_row_bytes=132, attn_type=AttnType.SDSA,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(kv_cache_group_specs=lambda: (spec,)), kv_format=FP8_DS_MLA,
        page_size=64, dtype=torch.bfloat16, tp_info=SimpleNamespace(size=1, rank=0),
    )
    # VRAM per token: two layers of index rows and of scales (2 x 2 fp32), one staged layer of codes
    assert SDSAKVCache.kv_cost(config)[0] == (2 * (132 + 16) + 2 * 256) * 64
