"""ERNIE 5.5 Flash (``ernie5_5``): the HCA KV tier's rows, built incrementally (W7b).

``hca.rotate_tail`` / ``compressor_state`` / ``pool_block`` are the three pure pieces the eager path, the served
attention and a cached decode all use. On the tiny fixture (a 4-token block, a 4-row window) this file pins them
against the **eager path's own trace** -- ``hca_kv_row`` and ``hca_comp``, bit for bit -- and then drives W1's
``HcaKVCache`` one token at a time: after 300 tokens the window and the compressed tier it holds are the rows the
whole-prefix path computes, which is what a KV-cached step needs (today's served model re-runs the prefix instead).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch

from freetoken.models.ernie55 import Ernie55Args
from freetoken.models.ernie55.hca import compressor_state, pool_block, rotate_tail
from freetoken.models.ernie55.kv import HcaKVCache
from freetoken.models.ernie55.model import Ernie55Block
from freetoken.models.ernie55.ops import rms_norm

FIXTURES = Path(__file__).parent / "fixtures"
METADATA = json.loads((FIXTURES / "config-gguf-q3km.json").read_text())
TINY = json.loads((FIXTURES / "tiny" / "args.json").read_text())
TOKENS = 300


@pytest.fixture(scope="module")
def hca():
    """``(args, block, trace, pos, nope, length)``: layer 0's HCA block and one 300-token forward's traced rows."""
    args = dataclasses.replace(Ernie55Args.from_metadata(METADATA), **TINY["overrides"])
    state = torch.load(FIXTURES / "tiny" / "weights.pt", weights_only=True)["state"]
    block = Ernie55Block(args, 0)
    block.load_state_dict(
        {k.removeprefix("model.layers.0."): v for k, v in state.items() if k.startswith("model.layers.0.")},
        strict=True,
    )
    block.eval()
    generator = torch.Generator().manual_seed(7)
    ids = torch.randint(0, TINY["vocab"], (TOKENS,), generator=generator)
    hidden = state["model.embed_tokens.weight"][ids]
    streams = hidden.unsqueeze(1).expand(TOKENS, args.hc_mult, args.hidden_size).contiguous()
    pos = torch.arange(TOKENS)
    trace: dict = {}
    with torch.no_grad():
        block(streams, pos, trace=trace)
    return args, block, trace, pos, args.kv_lora_rank - args.qk_rope_head_dim, args.compress_ratio(0)


def rows_of(args, block, trace, pos, nope, length):
    """The whole prefix's KV rows, compressor state and pooled rows, from the shared functions."""
    attn = block.attn
    x = trace["attn_norm"]
    latent = rms_norm(x @ attn.wkv.weight.T, attn.kv_norm.weight, args.norm_eps)
    kv_row = rotate_tail(latent, pos, block.inv_rope, nope=nope)
    state_kv, state_score = compressor_state(x, pos, wkv=attn.compressor.wkv.weight,
                                             wgate=attn.compressor.wgate.weight,
                                             ape=attn.compressor.ape.weight, block=length)
    pooled = [pool_block(state_kv[s : s + length], state_score[s : s + length], attn.compressor.norm.weight,
                         block.inv_rope, start=s, eps=args.norm_eps, nope=nope)
              for s in range(0, TOKENS - length + 1, length)]
    return kv_row, state_kv, state_score, torch.stack(pooled)


def test_the_rows_are_the_eager_paths_bit_for_bit(hca):
    args, block, trace, pos, nope, length = hca
    kv_row, _, _, pooled = rows_of(args, block, trace, pos, nope, length)
    assert torch.equal(kv_row, trace["hca_kv_row"]), "the KV rows"
    assert torch.equal(pooled, trace["hca_comp"]), "the pooled rows of every completed block"


def test_the_cache_holds_what_the_whole_prefix_computes(hca):
    args, block, trace, pos, nope, length = hca
    kv_row, state_kv, state_score, pooled = rows_of(args, block, trace, pos, nope, length)
    cache = HcaKVCache(args, 0, tokens=TOKENS, device=torch.device("cpu"), dtype=torch.float32)
    for p in range(TOKENS):
        cache.store(p, kv_row[p], state_kv[p], state_score[p])
        if (p + 1) % length == 0:  # a block completed: pool its live state into the compressed tier
            start = p + 1 - length
            states = torch.stack([cache.state_at(q) for q in range(start, p + 1)])
            cache.write_compressed(start // length,
                                   pool_block(states[:, : args.kv_lora_rank], states[:, args.kv_lora_rank :],
                                              block.attn.compressor.norm.weight, block.inv_rope, start=start,
                                              eps=args.norm_eps, nope=nope))
        window = cache.window_rows(p)
        assert torch.equal(window, trace["hca_kv_row"][max(0, p + 1 - window.shape[0]) : p + 1]), f"window at {p}"
    assert cache.compressed.shape[0] == TOKENS // length + 1 == 76, "75 blocks and the scratch row"
    assert torch.equal(cache.compressed_rows(TOKENS // length), pooled), "every pooled row, in block order"


def test_a_block_is_pooled_from_the_state_the_cache_still_holds(hca):
    """The pooling reads the cache, not a copy: the block's last slot is still live when the block completes."""
    args, block, trace, pos, nope, length = hca
    kv_row, state_kv, state_score, _ = rows_of(args, block, trace, pos, nope, length)
    cache = HcaKVCache(args, 0, tokens=TOKENS, device=torch.device("cpu"), dtype=torch.float32)
    for p in range(length):
        cache.store(p, kv_row[p], state_kv[p], state_score[p])
    live = torch.stack([cache.state_at(q) for q in range(length)])
    assert torch.equal(live[:, : args.kv_lora_rank], state_kv[:length])
    assert torch.equal(live[:, args.kv_lora_rank :], state_score[:length])
    # and the ring is exactly one block long here, so the next token overwrites the oldest slot
    cache.store(length, kv_row[length], state_kv[length], state_score[length])
    assert torch.equal(cache.state_at(0)[: args.kv_lora_rank], state_kv[length]), "slot 0 is the newest token now"


# ---- W7b's incremental write: `append` holds what the whole prefix computes, one token or one chunk at a time
def test_append_a_token_at_a_time_holds_the_whole_prefix_rows(hca):
    """The decode path: one row a call, and the completed block is pooled out of the state ring."""
    args, block, trace, pos, nope, length = hca
    kv_row, state_kv, state_score, pooled = rows_of(args, block, trace, pos, nope, length)
    attn = block.attn
    cache = HcaKVCache(args, 0, tokens=TOKENS, device=torch.device("cpu"), dtype=torch.float32)
    for p in range(TOKENS):
        cache.append(p, kv_row[p : p + 1], state_kv[p : p + 1], state_score[p : p + 1],
                     norm=attn.compressor.norm.weight, inv=block.inv_rope, eps=args.norm_eps, nope=nope)
        assert torch.equal(cache.window_rows(p), trace["hca_kv_row"][max(0, p + 1 - cache.rows.shape[0]) : p + 1]), p
    assert torch.equal(cache.compressed_rows(TOKENS // length), pooled), "every pooled row, in block order"


def test_append_a_block_aligned_chunk_pools_from_the_chunk(hca):
    """A prefill chunk: 4 rows at a time through the same entry point (the fixture's block and its ring are 4)."""
    args, block, trace, pos, nope, length = hca
    kv_row, state_kv, state_score, pooled = rows_of(args, block, trace, pos, nope, length)
    attn = block.attn
    cache = HcaKVCache(args, 0, tokens=TOKENS, device=torch.device("cpu"), dtype=torch.float32)
    for start in range(0, TOKENS, length):
        cache.append(start, kv_row[start : start + length], state_kv[start : start + length],
                     state_score[start : start + length], norm=attn.compressor.norm.weight, inv=block.inv_rope,
                     eps=args.norm_eps, nope=nope)
    assert torch.equal(cache.compressed_rows(TOKENS // length), pooled)
    assert torch.equal(cache.window_rows(TOKENS - 1), trace["hca_kv_row"][-length:])


def test_a_resumed_chunk_inside_one_block_pools_from_the_ring(hca):
    """A resumed conversation's first chunk: it starts mid-block and ends on the block's boundary, so the block it
    completes is pooled from the ring (its own rows plus the ones already there), and aligned chunks follow."""
    args, block, trace, pos, nope, length = hca
    kv_row, state_kv, state_score, pooled = rows_of(args, block, trace, pos, nope, length)
    attn = block.attn
    write = dict(norm=attn.compressor.norm.weight, inv=block.inv_rope, eps=args.norm_eps, nope=nope)
    cache = HcaKVCache(args, 0, tokens=TOKENS, device=torch.device("cpu"), dtype=torch.float32)
    resume = 5 * length + 1
    for p in range(resume):
        cache.append(p, kv_row[p : p + 1], state_kv[p : p + 1], state_score[p : p + 1], **write)
    edge = 6 * length
    cache.append(resume, kv_row[resume:edge], state_kv[resume:edge], state_score[resume:edge], **write)
    for start in range(edge, TOKENS, 2 * length):
        stop = min(TOKENS, start + 2 * length)
        cache.append(start, kv_row[start:stop], state_kv[start:stop], state_score[start:stop], **write)
    assert torch.equal(cache.compressed_rows(TOKENS // length), pooled)
    assert torch.equal(cache.window_rows(TOKENS - 1), trace["hca_kv_row"][-length:])


def test_a_snapshot_is_a_resume_point(hca):
    """The end of a prompt, kept: after the cache has gone on (an answer), ``restore`` brings the ring and the state
    back, and the conversation written again from there holds the whole prefix's rows."""
    args, block, trace, pos, nope, length = hca
    kv_row, state_kv, state_score, pooled = rows_of(args, block, trace, pos, nope, length)
    attn = block.attn
    write = dict(norm=attn.compressor.norm.weight, inv=block.inv_rope, eps=args.norm_eps, nope=nope)
    cache = HcaKVCache(args, 0, tokens=TOKENS, device=torch.device("cpu"), dtype=torch.float32)
    prompt = 7 * length + 2
    for p in range(prompt):
        cache.append(p, kv_row[p : p + 1], state_kv[p : p + 1], state_score[p : p + 1], **write)
    cache.snapshot()
    junk = torch.Generator().manual_seed(11)
    for p in range(prompt, prompt + 5 * length):  # an answer the next request does not continue
        cache.append(p, torch.randn(kv_row[:1].shape, generator=junk), torch.randn(state_kv[:1].shape, generator=junk),
                     torch.randn(state_score[:1].shape, generator=junk), **write)
    cache.restore()
    for p in range(prompt, TOKENS):
        cache.append(p, kv_row[p : p + 1], state_kv[p : p + 1], state_score[p : p + 1], **write)
    assert torch.equal(cache.compressed_rows(TOKENS // length), pooled)
    assert torch.equal(cache.window_rows(TOKENS - 1), trace["hca_kv_row"][-length:])


def test_several_named_snapshots_are_each_a_resume_point(hca):
    """Snapshots named by their position (chunk ends along a prompt): the cache goes back to any of them, mid-block or
    not, and the prefix written again from there holds the whole prefix's rows; ``forget`` drops the others."""
    args, block, trace, pos, nope, length = hca
    kv_row, state_kv, state_score, pooled = rows_of(args, block, trace, pos, nope, length)
    write = dict(norm=block.attn.compressor.norm.weight, inv=block.inv_rope, eps=args.norm_eps, nope=nope)
    cache = HcaKVCache(args, 0, tokens=TOKENS, device=torch.device("cpu"), dtype=torch.float32)
    points = (2 * length, 4 * length + 3, 7 * length + 2)
    for p in range(points[-1]):
        cache.append(p, kv_row[p : p + 1], state_kv[p : p + 1], state_score[p : p + 1], **write)
        if p + 1 in points:
            cache.snapshot(p + 1)
    assert cache.snapshots() == list(points)
    junk = torch.Generator().manual_seed(11)
    for point in (points[1], points[0], points[2]):
        cache.restore(point)
        for p in range(point, point + 3 * length):  # a continuation the next request does not share
            cache.append(p, torch.randn(kv_row[:1].shape, generator=junk),
                         torch.randn(state_kv[:1].shape, generator=junk),
                         torch.randn(state_score[:1].shape, generator=junk), **write)
        cache.restore(point)
        for p in range(point, TOKENS):
            cache.append(p, kv_row[p : p + 1], state_kv[p : p + 1], state_score[p : p + 1], **write)
        assert torch.equal(cache.compressed_rows(TOKENS // length), pooled), point
        assert torch.equal(cache.window_rows(TOKENS - 1), trace["hca_kv_row"][-length:]), point
    cache.forget((points[0], points[2]))
    assert cache.snapshots() == [points[0], points[2]]
    with pytest.raises(RuntimeError, match="no snapshot at"):
        cache.restore(points[1])


def test_a_parked_cache_comes_back_into_another_requests_cache(hca):
    """A conversation that loses its slot: what its cache holds goes to host RAM (``park``) and comes back into ANOTHER
    request's cache of the layer, which had held another text; the conversation goes on there, and a snapshot taken
    before the move is still a resume point."""
    args, block, trace, pos, nope, length = hca
    kv_row, state_kv, state_score, pooled = rows_of(args, block, trace, pos, nope, length)
    write = dict(norm=block.attn.compressor.norm.weight, inv=block.inv_rope, eps=args.norm_eps, nope=nope)
    mine = HcaKVCache(args, 0, tokens=TOKENS, device=torch.device("cpu"), dtype=torch.float32)
    other = HcaKVCache(args, 0, tokens=TOKENS, device=torch.device("cpu"), dtype=torch.float32)
    held, point = 7 * length + 2, 4 * length + 1
    junk = torch.Generator().manual_seed(5)
    for p in range(TOKENS):
        other.append(p, torch.randn(kv_row[:1].shape, generator=junk), torch.randn(state_kv[:1].shape, generator=junk),
                     torch.randn(state_score[:1].shape, generator=junk), **write)
    for p in range(held):
        mine.append(p, kv_row[p : p + 1], state_kv[p : p + 1], state_score[p : p + 1], **write)
        if p + 1 == point:
            mine.snapshot(point)
    blob = mine.park(held)
    assert blob["compressed"].shape[0] == held // length
    other.unpark(blob)
    for p in range(held, TOKENS):
        other.append(p, kv_row[p : p + 1], state_kv[p : p + 1], state_score[p : p + 1], **write)
    assert torch.equal(other.compressed_rows(TOKENS // length), pooled)
    assert torch.equal(other.window_rows(TOKENS - 1), trace["hca_kv_row"][-length:])
    assert other.snapshots() == [point]
    other.restore(point)
    for p in range(point, TOKENS):
        other.append(p, kv_row[p : p + 1], state_kv[p : p + 1], state_score[p : p + 1], **write)
    assert torch.equal(other.compressed_rows(TOKENS // length), pooled)


def test_a_chunk_that_starts_inside_a_block_and_runs_over_many_holds_the_prefix_rows(hca):
    """A resumed conversation in one chunk: it starts mid-block and is longer than the ring, so the block it starts in
    is pooled from the ring's rows and its own BEFORE its rows overwrite the ring."""
    args, block, trace, pos, nope, length = hca
    kv_row, state_kv, state_score, pooled = rows_of(args, block, trace, pos, nope, length)
    write = dict(norm=block.attn.compressor.norm.weight, inv=block.inv_rope, eps=args.norm_eps, nope=nope)
    for resume, stop in ((2, 6), (5 * length + 3, 9 * length + 2), (3 * length + 1, TOKENS)):
        cache = HcaKVCache(args, 0, tokens=TOKENS, device=torch.device("cpu"), dtype=torch.float32)
        for p in range(resume):
            cache.append(p, kv_row[p : p + 1], state_kv[p : p + 1], state_score[p : p + 1], **write)
        cache.append(resume, kv_row[resume:stop], state_kv[resume:stop], state_score[resume:stop], **write)
        for p in range(stop, TOKENS):
            cache.append(p, kv_row[p : p + 1], state_kv[p : p + 1], state_score[p : p + 1], **write)
        assert torch.equal(cache.compressed_rows(TOKENS // length), pooled), (resume, stop)
        assert torch.equal(cache.window_rows(TOKENS - 1), trace["hca_kv_row"][-length:]), (resume, stop)


class _ScatterRecorder(torch.Tensor):
    """A tensor that records the index list of every ``index_put_`` it receives.

    ``x[slots] = v`` is one scatter, and a **repeated slot** inside it is unordered on CUDA: the wrap of a chunk longer
    than the ring used to write the dead rows too, so a live slot could keep a stale row and two identical prefills'
    caches differed (B10). A CPU run cannot see the race, but it can see the repeated index -- which is what this pins.
    """

    seen: list

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.index_put_.default:
            cls.seen.append(args[1][0].flatten())
        # `as_subclass` dispatches too: without the guard this re-enters `__torch_dispatch__` forever
        with torch._C._DisableTorchDispatch():
            plain = [a.as_subclass(torch.Tensor) if isinstance(a, cls) else a for a in args]
            out = func(*plain, **kwargs)
            if isinstance(out, torch.Tensor) and not isinstance(out, cls):
                return out.as_subclass(cls)
            return out


def test_a_chunk_longer_than_the_ring_writes_each_slot_once(hca):
    """Only a chunk's last ``ring`` rows can be live; writing the dead ones repeats slots (B10's nondeterminism)."""
    args, block, trace, pos, nope, length = hca
    kv_row, state_kv, state_score, pooled = rows_of(args, block, trace, pos, nope, length)
    cache = HcaKVCache(args, 0, tokens=TOKENS, device=torch.device("cpu"), dtype=torch.float32)
    ring = cache.rows.shape[0]
    assert ring == length, "the fixture's ring is one block"
    _ScatterRecorder.seen = []
    cache.rows = cache.rows.as_subclass(_ScatterRecorder)
    cache.state.buffer = cache.state.buffer.as_subclass(_ScatterRecorder)
    chunk = 2 * ring
    cache.append(0, kv_row[:chunk], state_kv[:chunk], state_score[:chunk],
                 norm=block.attn.compressor.norm.weight, inv=block.inv_rope, eps=args.norm_eps, nope=nope)
    assert _ScatterRecorder.seen, "the write went through no scatter this recorder could see"
    for indices in _ScatterRecorder.seen:
        assert indices.unique().numel() == indices.numel(), f"a scatter repeats a slot: {indices.tolist()}"
    # and the semantics are the ring's: the last `ring` rows of the chunk, and both its blocks pooled
    assert torch.equal(cache.rows, trace["hca_kv_row"][chunk - ring : chunk])
    assert torch.equal(cache.compressed_rows(chunk // length), pooled[: chunk // length])



def test_select_rows_tiles_the_key_axis_without_moving_a_choice():
    """``block_s`` bounds the ``[T, heads, S]`` tensor a prefill lands; the dots are per (query, key), so the
    selections it gives are the untiled call's, row for row."""
    from freetoken.models.ernie55.attention import select_rows

    generator = torch.Generator().manual_seed(5)
    q_i = torch.randn(7, 4, 8, generator=generator)
    k_i = torch.randn(200, 8, generator=generator).to(torch.bfloat16)
    w = torch.randn(7, 4, generator=generator)
    whole = select_rows(q_i, k_i, w, window=4, topk=2)
    tiled = select_rows(q_i, k_i, w, window=4, topk=2, block_s=32)
    for i, rows in enumerate(tiled):
        assert torch.equal(rows, whole[i]), f"query {i}"


def test_select_rows_keeps_the_eager_rule_with_ties_across_tiles():
    """The incremental top-k against the one-shot rule, with exact ties (integer keys) at every tile width: a tie goes
    to the lower position, and a tile's own top-k is a sound cut because an entry outside it has `topk` better ones."""
    from freetoken.models.ernie55.attention import select_rows

    generator = torch.Generator().manual_seed(11)
    tokens, heads, dim, keys, topk, window = 5, 3, 8, 300, 4, 2
    q_i = torch.randn(tokens, heads, dim, generator=generator)
    k_i = torch.randint(0, 3, (keys, dim), generator=generator).to(torch.float32)  # exact ties are common
    w = torch.rand(tokens, heads, generator=generator)
    dots = torch.einsum("thd,sd->tsh", q_i, k_i)
    scores = torch.einsum("th,tsh->ts", w, torch.relu(dots))
    for block_s in (16, 64, 128, 299):
        got = select_rows(q_i, k_i, w, window=window, topk=topk, block_s=block_s)
        for t in range(tokens):
            candidates = max(t + 1 - window, 0)
            if candidates <= topk:
                want = torch.arange(candidates)
            else:
                order = torch.argsort(scores[t, :candidates], descending=True, stable=True)
                want = order[:topk].sort().values
            assert torch.equal(got[t], want), (block_s, t, got[t].tolist(), want.tolist())


def test_select_rows_survives_a_block_that_is_not_a_multiple_of_the_tile():
    """The incremental top-k cuts the key axis into blocks of ~4 MB and tiles each block by ``block_s``; a block whose
    span is not a multiple of the tile used to assemble more columns than its index vector (RuntimeError), and the
    served prefill hit it on its last, short chunk (85 queries over 198k keys). 20k keys x block_s 385 reproduces it."""
    from freetoken.models.ernie55.attention import select_rows

    generator = torch.Generator().manual_seed(17)
    tokens, heads, dim, keys, topk, window = 85, 4, 8, 20000, 64, 128
    q_i = torch.randn(tokens, heads, dim, generator=generator)
    k_i = torch.randn(keys, dim, generator=generator).to(torch.bfloat16)
    w = torch.rand(tokens, heads, generator=generator)
    positions = torch.arange(keys - tokens, keys)
    got = select_rows(q_i, k_i, w, window=window, topk=topk, positions=positions, block_s=385)
    dots = torch.einsum("thd,sd->tsh", q_i, k_i.float())
    scores = torch.einsum("th,tsh->ts", w, torch.relu(dots))
    for t in range(tokens):
        candidates = max(int(positions[t]) + 1 - window, 0)
        order = torch.argsort(scores[t, :candidates], descending=True, stable=True)
        want = order[:topk].sort().values
        assert torch.equal(got[t], want), t


def test_the_staged_write_holds_the_host_paths_rows(hca):
    """K15's captured form: a one-element **device** position and block index, the pooled row always computed from the
    ring and dropped on the scratch row when the token completes no block. Over 300 tokens it is the host path's cache."""
    args, block, trace, pos, nope, length = hca
    kv_row, state_kv, state_score, pooled = rows_of(args, block, trace, pos, nope, length)
    attn = block.attn
    host = HcaKVCache(args, 0, tokens=TOKENS, device=torch.device("cpu"), dtype=torch.float32)
    staged = HcaKVCache(args, 0, tokens=TOKENS, device=torch.device("cpu"), dtype=torch.float32)
    for p in range(TOKENS):
        host.append(p, kv_row[p : p + 1], state_kv[p : p + 1], state_score[p : p + 1],
                    norm=attn.compressor.norm.weight, inv=block.inv_rope, eps=args.norm_eps, nope=nope)
        completes = (p + 1) % length == 0
        index = torch.tensor([p // length if completes else staged.scratch])
        staged.append(torch.tensor(p), kv_row[p : p + 1], state_kv[p : p + 1], state_score[p : p + 1],
                      norm=attn.compressor.norm.weight, inv=block.inv_rope, eps=args.norm_eps, nope=nope,
                      block_index=index)
        assert torch.equal(staged.window_rows(p), host.window_rows(p)), p
    blocks = TOKENS // length
    assert torch.equal(staged.compressed_rows(blocks), pooled), "every pooled row, in block order"
    assert torch.equal(staged.compressed[:blocks], host.compressed[:blocks])
    # and the scratch row is the last mid-block row, never read by `compressed_rows`
    assert torch.equal(staged.compressed[staged.scratch], staged.compressed[blocks])
    assert staged.compressed_rows(blocks).shape[0] == blocks


def test_the_unpooled_write_stores_the_rows_and_pools_nothing(hca):
    """K15's mid-block graph: `pool=False` writes the row and the state and leaves the compressed tier alone (the
    pooling would be 0.37 ms a layer for a row no query reads before the block completes)."""
    args, block, trace, pos, nope, length = hca
    kv_row, state_kv, state_score, _ = rows_of(args, block, trace, pos, nope, length)
    attn = block.attn
    cache = HcaKVCache(args, 0, tokens=TOKENS, device=torch.device("cpu"), dtype=torch.float32)
    before = cache.compressed.clone()
    for p in range(length - 1):  # up to the token before the first block completes
        cache.append(torch.tensor(p), kv_row[p : p + 1], state_kv[p : p + 1], state_score[p : p + 1],
                     norm=attn.compressor.norm.weight, inv=block.inv_rope, eps=args.norm_eps, nope=nope, pool=False)
    assert torch.equal(cache.compressed, before), "nothing pooled"
    assert torch.equal(cache.window_rows(length - 2), trace["hca_kv_row"][: length - 1]), "the rows still land"
    live = cache.state_at(length - 2)
    assert torch.equal(live[: args.kv_lora_rank], state_kv[length - 2])
    assert torch.equal(live[args.kv_lora_rank :], state_score[length - 2])


def test_a_block_past_the_bf16_integers_is_rotated_at_its_own_start(hca):
    """A bf16 row's block is rotated at its exact start: bf16 holds 8 bits, so a position carried in the row's dtype
    rounds past 32,768 (65,664 -> 65,536) and the pooled row would be rotated up to 512 positions away."""
    args, block, trace, pos, nope, length = hca
    _, state_kv, state_score, _ = rows_of(args, block, trace, pos, nope, length)
    kv, score = state_kv[:length].to(torch.bfloat16), state_score[:length].to(torch.bfloat16)
    norm, inv = block.attn.compressor.norm.weight.to(torch.bfloat16), block.inv_rope
    at_zero = pool_block(kv, score, norm, inv, start=0, eps=args.norm_eps, nope=nope)  # position 0: no rotation
    for start in (32896, 65664, 200064, 262016):
        assert float(torch.tensor([start], dtype=torch.bfloat16)) != start, "a start bf16 cannot hold"
        row = pool_block(kv, score, norm, inv, start=start, eps=args.norm_eps, nope=nope)
        want = rotate_tail(at_zero.unsqueeze(0), torch.tensor([start]), inv, nope=nope).squeeze(0)
        assert torch.equal(row, want), f"block at {start}"
        rounded = int(torch.tensor([start], dtype=torch.bfloat16))
        off = rotate_tail(at_zero.unsqueeze(0), torch.tensor([rounded]), inv, nope=nope).squeeze(0)
        assert not torch.equal(row, off), f"the test tells {start} from {rounded}"


def test_the_flash_router_keeps_the_heads_its_gate_ranks_first():
    """The head router ranks by gate + bias, weighs a kept head by its weight times the raw gate (no bias), and the
    kept queries are those heads' rows; with every head kept and a unit gate the selection is the full indexer's."""
    from freetoken.models.ernie55.attention import flash_heads, select_rows

    generator = torch.Generator().manual_seed(5)
    x = torch.randn(40, 16, generator=generator)
    q_i = torch.randn(40, 6, 8, generator=generator)
    w = torch.randn(40, 6, generator=generator)
    gate, bias = torch.randn(6, 16, generator=generator), torch.randn(6, generator=generator)
    q_kept, w_kept = flash_heads(x, q_i, w, gate, bias, keep=2)
    gates = x @ gate.T
    for t in range(40):
        order = sorted(range(6), key=lambda h: -float(gates[t, h] + bias[h]))[:2]
        assert [float(v) for v in w_kept[t]] == [float(w[t, h] * gates[t, h]) for h in order], f"row {t}"
        assert torch.equal(q_kept[t], q_i[t, order]), f"row {t}"
    # every head kept, the gate's logits all 1: the same scores up to the heads' order in the sum
    k_i = torch.randn(40, 8, generator=generator)
    ones = torch.zeros(6, 16)
    ones[:, 0] = 1.0
    x1 = torch.zeros(40, 16)
    x1[:, 0] = 1.0
    q_all, w_all = flash_heads(x1, q_i, w, ones, torch.arange(6.0).flip(0), keep=6)  # the bias keeps the heads' order
    assert torch.equal(q_all, q_i) and torch.equal(w_all, w)
    full = select_rows(q_i, k_i, w, window=4, topk=3)
    for mine, theirs in zip(select_rows(q_all, k_i, w_all, window=4, topk=3), full):
        assert torch.equal(mine, theirs)


def test_select_rows_reads_absolute_positions():
    """The cached selection (a query at its absolute position, a whole-history key set) is the eager one's."""
    from freetoken.models.ernie55.attention import select_rows

    generator = torch.Generator().manual_seed(3)
    q_i = torch.randn(120, 4, 8, generator=generator)
    k_i = torch.randn(120, 8, generator=generator)
    w = torch.randn(120, 4, generator=generator)
    full = select_rows(q_i, k_i, w, window=4, topk=2)  # the whole-prefix call: positions 0..119
    later = select_rows(q_i[100:], k_i, w[100:], window=4, topk=2,
                        positions=torch.arange(100, 120))  # one row a call, absolute positions
    for i, rows in enumerate(later):
        assert torch.equal(rows, full[100 + i]), f"position {100 + i}"


# ---- the other geometry: the DSA rows are the eager path's, and the widths the cache allocates
@pytest.fixture(scope="module")
def dsa():
    """``(args, block, trace, pos)``: the fixture's DSA layer (the one with ``compress_ratio 0``) over 300 tokens."""
    args = dataclasses.replace(Ernie55Args.from_metadata(METADATA), **TINY["overrides"])
    weights = torch.load(FIXTURES / "tiny" / "weights.pt", weights_only=True)
    state = weights["state"]
    layer = args.mla_dsa_layer_ids[0]
    block = Ernie55Block(args, layer)
    block.load_state_dict(
        {k.removeprefix(f"model.layers.{layer}."): v for k, v in state.items()
         if k.startswith(f"model.layers.{layer}.")}, strict=True)
    block.eval()
    bank = weights["experts"][layer]
    generator = torch.Generator().manual_seed(11)
    ids = torch.randint(0, TINY["vocab"], (TOKENS,), generator=generator)
    hidden = state["model.embed_tokens.weight"][ids]
    streams = hidden.unsqueeze(1).expand(TOKENS, args.hc_mult, args.hidden_size).contiguous()
    trace: dict = {}
    with torch.no_grad():
        block(streams, torch.arange(TOKENS), expert_of=lambda e: (bank["w1"][e], bank["w3"][e], bank["w2"][e]),
              trace=trace)
    return args, block, trace, torch.arange(TOKENS)


def test_the_dsa_rows_are_the_eager_paths_bit_for_bit(dsa):
    """``dsa_kv_parts`` and ``indexer_rows`` against the trace: the cache row's two halves and the index row."""
    from freetoken.models.ernie55.attention import dsa_kv_parts, indexer_rows

    args, block, trace, pos = dsa
    attn = block.attn
    x = trace["attn_norm"]
    q_c = rms_norm(x @ attn.wq_a.weight.T, attn.q_norm.weight, args.norm_eps)
    kv_c, k_pe = dsa_kv_parts(x @ attn.wkv.weight.T, pos, block.inv_rope_plain, kv=args.kv_lora_rank,
                              kv_norm=attn.kv_norm.weight, eps=args.norm_eps)
    assert torch.equal(kv_c, trace["dsa_kv_c"]), "the normalized latent"
    assert torch.equal(k_pe, trace["dsa_k_pe"]), "its rotated rope tail"

    indexer = attn.indexer
    q_i, k_i, _ = indexer_rows(x, q_c, pos, block.inv_rope_index, wq_b=indexer.wq_b.weight, wk=indexer.wk.weight,
                               weights_proj=indexer.weights_proj.weight, k_norm_w=indexer.k_norm.weight,
                               k_norm_b=indexer.k_norm.bias, heads=indexer.heads, dim=indexer.dim,
                               rope=indexer.rope_dim, eps=args.norm_eps)
    assert torch.equal(q_i, trace["idx_q"]), "the indexer's queries"
    assert torch.equal(k_i, trace["idx_k"]), "the index row"


def test_the_dsa_rows_fit_the_cache_the_model_owns(dsa):
    """HCA's row was 576 wide where the model's is 512; this is the same check on the DSA side, where the two
    geometries really do differ (``kv_lora_rank | qk_rope_head_dim`` plus a per-token index row)."""
    from freetoken.models.ernie55.kv import build_dsa_cache

    args, block, trace, pos = dsa
    cache = build_dsa_cache(args, tokens=TOKENS)
    latent = torch.cat([trace["dsa_kv_c"], trace["dsa_k_pe"]], -1)
    assert latent.shape[-1] == cache._latent_dim == args.kv_lora_rank + args.qk_rope_head_dim
    assert trace["idx_k"].shape[-1] == args.index_head_dim, "the index row is the indexer's key"
    cache.store_kv(trace["dsa_kv_c"].to(torch.bfloat16), trace["dsa_k_pe"].to(torch.bfloat16), pos,
                   args.mla_dsa_layer_ids[0])
    cache.store_index_k(trace["idx_k"].to(torch.bfloat16), pos, 0)
    rows = cache.latent_rows(args.mla_dsa_layer_ids[0])
    assert torch.equal(rows[:, : args.kv_lora_rank], trace["dsa_kv_c"].to(torch.bfloat16))
    assert torch.equal(rows[:, args.kv_lora_rank :], trace["dsa_k_pe"].to(torch.bfloat16))
    assert torch.equal(cache.index_k_cache(0), trace["idx_k"].to(torch.bfloat16))


def test_the_device_selection_is_the_eager_selection():
    """K15's captured DSA layer: `select_rows_device` picks the same rows **in the same order** as `select_rows`.

    The order is not cosmetic: the attention kernel accumulates the rows in the order it is given, and a score-ordered
    table moved the logits by 0.20-5.03 at 300 tokens through the routers' near-ties (K15's open defect). The eager
    path hands position order, so the device table does too."""
    from freetoken.models.ernie55.attention import select_rows, select_rows_device

    generator = torch.Generator().manual_seed(13)
    capacity = 200
    q_i = torch.randn(1, 4, 8, generator=generator)
    k_i = torch.randn(capacity, 8, generator=generator)
    w = torch.randn(1, 4, generator=generator)
    dots = torch.einsum("thd,sd->tsh", q_i, k_i)
    scores = torch.einsum("th,tsh->ts", w, torch.relu(dots))
    for pos in (0, 5, 127, 128, 150, 199):
        eager = select_rows(q_i, k_i, w, window=128, topk=2048, positions=torch.tensor([pos]))[0]
        sel, n_sel = select_rows_device(scores, torch.tensor([pos]), window=128, topk=2048)
        chosen = sel[0, : int(n_sel[0])].tolist()
        assert chosen == [int(x) for x in eager.tolist()], f"position {pos}: order differs"
        assert len(set(chosen)) == len(chosen), "no duplicates"
