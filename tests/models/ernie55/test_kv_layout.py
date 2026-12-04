"""ERNIE 5.5 Flash (``ernie5_5``): the two KV geometries store and read back at 300 tokens, and what they cost.

W1. The HCA layers keep a 128-token window ring and one pooled row per completed 128-token block, plus the
compressor's fp32 state for the live window; the six DSA layers keep a per-token latent row ``ckv | kpe`` and
a per-token index row. A conversation's cost is therefore fixed per request (the window and its state) plus
one compressed row per 128 tokens for HCA and a full row pair *per token* for the six DSA layers -- which is
why those six dominate, and why `config.kv_layout` is the thing to read before designing around it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from freetoken.models.ernie55 import Ernie55Args
from freetoken.models.ernie55.config import kv_layout
from freetoken.models.ernie55.kv import HcaKVCache, build_dsa_cache, dsa_layer_ids

FIXTURES = Path(__file__).parent / "fixtures"
METADATA = json.loads((FIXTURES / "config-gguf-q3km.json").read_text())
TOKENS = 300  # two completed 128-blocks and a 44-token tail


@pytest.fixture(scope="module")
def args() -> Ernie55Args:
    return Ernie55Args.from_metadata(METADATA)


def test_the_layout_is_the_release_geometry(args):
    """The declared row/state/index widths come from the GGUF's own args, not from a constant."""
    layout = kv_layout(args)
    assert (layout.hca_layers, layout.dsa_layers) == (37, 6)
    assert (layout.window, layout.ratio) == (128, 128)
    assert layout.hca_row_bytes == args.kv_lora_rank * 2  # the rotated latent alone: 512 dims at bf16 = 1024
    assert layout.dsa_row_bytes == (args.kv_lora_rank + args.qk_rope_head_dim) * 2  # ckv | kpe: 576 = 1152
    assert layout.state_bytes == 2 * args.kv_lora_rank * 4  # kv | score, fp32
    assert layout.index_row_bytes == args.index_head_dim * 2
    # one compressed row per 128 tokens, per HCA layer
    assert layout.hca_per_token == 8
    # and a full latent+index row per token, per DSA layer
    assert layout.dsa_per_token == 1408
    # the fixed part is the live window and its state, per request
    assert layout.per_request_bytes() == 37 * 128 * (1024 + 4096)


def test_the_hca_ring_keeps_the_live_window_and_one_row_per_block(args):
    cache = HcaKVCache(args, args.hca_layer_ids[0], tokens=TOKENS)
    generator = torch.Generator().manual_seed(1)
    kv = torch.randn(TOKENS, cache.row, generator=generator, dtype=torch.bfloat16)
    state_kv = torch.randn(TOKENS, args.kv_lora_rank, generator=generator)
    state_score = torch.randn(TOKENS, args.kv_lora_rank, generator=generator)
    for pos in range(TOKENS):
        cache.store(pos, kv[pos], state_kv[pos], state_score[pos])
        if (pos + 1) % cache.ratio == 0:  # the attention would pool here; the store takes its row
            cache.write_compressed(pos // cache.ratio, kv[pos])

    # the window of the last position is the last 128 rows, oldest first
    window = cache.window_rows(TOKENS - 1)
    assert window.shape == (cache.window, cache.row)
    assert torch.equal(window, kv[TOKENS - cache.window :])
    # a block's row is readable long after its tokens left the window
    assert torch.equal(cache.compressed_rows(2), kv[[127, 255]])
    # 300 tokens = two completed blocks; the 44-token tail has no row
    assert cache.compressed.shape[0] == TOKENS // cache.ratio + 1 == 3, "the blocks and the staged write's scratch row"
    # the state of the live position comes back as it went in
    live = cache.state_at(TOKENS - 1)
    assert torch.equal(live[: args.kv_lora_rank], state_kv[TOKENS - 1])
    assert torch.equal(live[args.kv_lora_rank :], state_score[TOKENS - 1])

    # and the store is the size the layout declares
    sizes = cache.bytes()
    assert sizes["window"] == cache.window * 1024  # the HCA row is the rotated latent: 512 dims at bf16
    assert sizes["compressed"] == 3 * 1024, "two blocks' rows plus the staged write's scratch row (512 B a layer)"
    assert sizes["state"] == (cache.state.n_slots + 1) * 2 * args.kv_lora_rank * 4


def test_the_dsa_slab_round_trips_at_300_tokens(args):
    layers = dsa_layer_ids(args)
    assert layers == tuple(args.mla_dsa_layer_ids) and len(layers) == 6
    cache = build_dsa_cache(args, tokens=TOKENS)
    generator = torch.Generator().manual_seed(2)
    ckv = torch.randn(TOKENS, args.kv_lora_rank, generator=generator, dtype=torch.bfloat16)
    kpe = torch.randn(TOKENS, args.qk_rope_head_dim, generator=generator, dtype=torch.bfloat16)
    index = torch.randn(TOKENS, args.index_head_dim, generator=generator, dtype=torch.bfloat16)
    where = torch.arange(TOKENS)
    for slot, layer in enumerate(layers):
        cache.store_kv(ckv, kpe, where, layer)
        cache.store_index_k(index, where, slot)
        rows = cache.latent_rows(layer)
        assert torch.equal(rows[:, : args.kv_lora_rank], ckv)
        assert torch.equal(rows[:, args.kv_lora_rank :], kpe)
        assert torch.equal(cache.index_k_cache(slot), index)
    # the engine's own per-token accounting agrees with the declared layout: DSAKVCache counts every
    # indexer layer in its single number, the layout quotes one layer at a time
    per_token, _swa = cache.unit_bytes()
    layout = kv_layout(args)
    assert per_token == layout.dsa_layers * layout.dsa_per_token == 6 * 1408


def test_a_parked_dsa_layer_comes_back_into_another_requests_cache(args):
    """A conversation that loses its slot: its first N rows go to host RAM and come back into another slab."""
    from freetoken.models.ernie55.kv import dsa_layer_caches

    layers = dsa_layer_ids(args)[:2]
    generator = torch.Generator().manual_seed(4)
    mine = dsa_layer_caches(args, layers, tokens=TOKENS)
    other = dsa_layer_caches(args, layers, tokens=TOKENS)
    held = 200
    for caches, rows in ((mine, held), (other, TOKENS)):
        for cache in caches.values():
            cache.store(torch.randn(rows, args.kv_lora_rank, generator=generator),
                        torch.randn(rows, args.qk_rope_head_dim, generator=generator),
                        torch.randn(rows, args.index_head_dim, generator=generator), torch.arange(rows))
    blobs = {layer: cache.park(held) for layer, cache in mine.items()}
    assert all(blob["latent"].shape[0] == held and blob["index"].shape[0] == held for blob in blobs.values())
    beyond = {layer: cache.latent[held:].clone() for layer, cache in other.items()}
    for layer, cache in other.items():
        cache.unpark(blobs[layer])
        assert torch.equal(cache.latent[:held], mine[layer].latent[:held])
        assert torch.equal(cache.index_keys[:held], mine[layer].index_keys[:held])
        assert torch.equal(cache.latent[held:], beyond[layer]), "the rows past the conversation are not touched"


def test_the_declared_totals(args):
    """What a 262,144-token conversation, and a 1M one, cost: the number the profile has to live inside."""
    layout = kv_layout(args)
    at_262k = layout.total_bytes(262_144, requests=2)
    at_1m = layout.total_bytes(1_048_576, requests=2)
    assert layout.history_bytes(262_144) == 262_144 * (37 * 8 + 6 * 1408)
    # the six DSA layers are ~96 % of the history term: 6 * 1408 against 37 * 8
    assert layout.dsa_layers * layout.dsa_per_token > 25 * layout.hca_layers * layout.hca_per_token
    # 2.14 GiB at 262k and 8.54 GiB at 1M, so the 1M *increment* is 6.4 GiB -- the plan's +6.6 GiB, now
    # derived from the geometry (bf16 rows; the DSV4 fp8 row is 584 B and would cut it to about a third,
    # PLAN K9/S3)
    assert layout.history_bytes(262_144) == 2_292_187_136
    assert layout.history_bytes(1_048_576) == 9_168_748_544
    assert layout.history_bytes(1_048_576) - layout.history_bytes(262_144) < 7.0e9
    assert at_262k < at_1m
