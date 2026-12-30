"""EncoderCache ownership: rows claimed at admission, freed when the last claim is gathered."""

from __future__ import annotations

import torch

from freetoken.mm.encoder_cache import EncoderCache

CPU = torch.device("cpu")


def test_entry_lives_until_every_claim_is_gathered():
    cache = EncoderCache(storage="cpu")
    emb = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    cache.register(7, 1, 6)
    cache.register(7, 2, 6)
    assert not cache.has(7)  # claimed, not encoded yet
    cache.put(7, emb)
    assert cache.has(7)
    assert torch.equal(cache.get_slice(7, 2, 4, CPU), emb[2:4])
    cache.consume(7, 1, 4)
    cache.consume(7, 1, 2)
    assert cache.has(7)  # request 2 still has rows to gather
    cache.consume(7, 2, 6)
    assert not cache.has(7) and cache.stats() == (0, 0)


def test_repeated_image_in_one_request_adds_up():
    cache = EncoderCache(storage="cpu")
    cache.register(7, 1, 4)
    cache.register(7, 1, 4)
    cache.put(7, torch.ones(4, 2))
    cache.consume(7, 1, 4)  # the first occurrence is done
    assert cache.has(7)
    cache.consume(7, 1, 4)
    assert not cache.has(7)


def test_release_drops_a_claim_even_before_the_tensor_arrives():
    cache = EncoderCache(storage="cpu")
    cache.register(5, 1, 3)
    cache.register(5, 2, 3)
    cache.release(1, [5, 99])  # unknown hash: no-op
    assert 5 in cache._entries
    cache.release(2, [5])
    assert cache._entries == {} and cache.stats() == (0, 0)


def _use(cache: EncoderCache, item_hash: int, uid: int, rows: torch.Tensor) -> bool:
    """One request with one image; whether the image had to be encoded."""
    cache.register(item_hash, uid, len(rows))
    encoded = not cache.has(item_hash)
    if encoded:
        cache.put(item_hash, rows)
    cache.consume(item_hash, uid, len(rows))
    return encoded


def test_the_last_images_are_kept_for_the_next_requests():
    group = torch.arange(24, dtype=torch.float32).reshape(12, 2)
    a, b, c = group.split(4)  # 32 bytes each, slices of one tensor as the tower's groups are
    cache = EncoderCache(storage="cuda", keep_bytes=64)
    assert _use(cache, 1, 1, a) and _use(cache, 2, 2, b)
    assert not _use(cache, 1, 3, a) and cache.reused == 1  # now the most recent
    assert torch.equal(cache.get_slice(1, 0, 4, CPU), a)
    assert cache._entries[1].tensor.untyped_storage().nbytes() == 32  # not the group's 96
    assert _use(cache, 3, 4, c)  # no room for three: the oldest, 2, goes
    assert cache.has(1) and not cache.has(2) and cache.has(3) and cache.stats() == (2, 64)


def test_a_kept_image_in_use_is_not_evicted_and_an_aborted_one_goes_back():
    rows = torch.ones(4, 2)
    cache = EncoderCache(storage="cuda", keep_bytes=32)
    assert _use(cache, 1, 1, rows)
    cache.register(1, 2, 4)
    assert _use(cache, 2, 3, rows)  # fills the room while request 2 holds image 1
    assert cache.has(1) and cache.has(2)
    cache.release(2, [1])
    assert cache.has(1) and not cache.has(2)
    cache.release(2, [1])  # again: nothing changes
    assert cache.stats() == (1, 32) and cache._idle_bytes == 32
    cache.register(4, 5, 4)
    cache.release(5, [4])  # never encoded: nothing to keep
    assert not cache.has(4) and cache._idle_bytes == 32


def test_an_image_larger_than_the_room_is_freed():
    cache = EncoderCache(storage="cuda", keep_bytes=16)
    assert _use(cache, 1, 1, torch.ones(4, 2))
    assert cache.stats() == (0, 0)
