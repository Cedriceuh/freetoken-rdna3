"""The two KV geometries' storage for ERNIE 5.5 Flash (W1): the HCA ring+tiers, and the DSA slab.

``HcaKVCache`` is the HCA path's store: a ``window``-token ring of KV rows (``kv_lora_rank | rope``), one
pooled row per completed ``ratio``-token block, and the compressor's per-slot ``kv | score`` state (fp32),
which only ever covers the live window. It composes ``CompressStateRing`` from
``kvcache/dsv4/window_tier.py`` -- the ring the DeepSeek-V4 pool already uses at ratio 128 -- and is
position-addressed, which is what the eager forward needs; the paged serving pool is P4's.

``build_dsa_cache`` returns the engine's own ``DSAKVCache`` (``kvcache/dsa_pool.py``): one latent row
``ckv | kpe`` and one index row per token, per full-indexer layer. Those six layers are the only KV that
grows with the conversation; ``config.kv_layout`` declares both costs.

The DSV4 *pool* is not instantiated for the HCA layers: it sizes every layer from ``compress_ratios`` and
treats a ratio of 0 as "no compressor", so it would put a 128-token sliding window under the global DSA
layers. What ERNIE needs from it -- the 128-slot state ring, the compressed-row arithmetic, the SWA page
floor -- is used here directly instead.
"""

from __future__ import annotations

import torch

from freetoken.kvcache.dsa_pool import DSAKVCache
from freetoken.kvcache.dsv4.window_tier import CompressStateRing

from .args import Ernie55Args
from .hca import pool_block

# The DSA layers' global ids (7, 14, 21, 28, 35, 42) come from their compress_ratios of 0; the cache
# addresses them by global id through ``layer_ids``.
def dsa_layer_ids(args: Ernie55Args) -> tuple[int, ...]:
    return tuple(args.mla_dsa_layer_ids)


class HcaKVCache:
    """One HCA layer's KV: the window ring, the compressed tier and the live compressor state.

    ``store`` writes a token's KV row and compressor state at its absolute position; the window is read
    back oldest-first and never holds more than ``window`` rows, the compressed tier gets one row per
    *completed* block (``(pos + 1) % ratio == 0``, SPEC §3-3: the trailing partial block has none), and
    ``state_at`` returns a live slot. A position far in the past is no longer readable -- that is the
    point of the ring, and the compressed row is what keeps it reachable.
    """

    def __init__(
        self,
        args: Ernie55Args,
        layer_id: int,
        *,
        tokens: int,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        ratio = args.compress_ratio(layer_id)
        if ratio <= 0:
            raise ValueError(f"layer {layer_id} is not an HCA layer (compress_ratio {ratio})")
        self.layer_id = layer_id
        self.ratio = ratio
        self.window = args.hca_sliding_window
        # HCA's K == V row is the kv latent with its own tail rotated -- there is no separate k_pe (SPEC §2.3),
        # unlike the DSA layers, whose row is ``kv_lora_rank | qk_rope_head_dim``
        self.row = args.kv_lora_rank
        self.tokens = tokens
        device = torch.device("cpu") if device is None else device
        # the ring is one window long, and at least one compressed block: a decode step pools the block it completes
        # out of those still-live slots (W7b), so a short conversation still pays one block's ring
        slots = min(max(tokens, ratio), self.window)
        self.rows = torch.zeros(slots, self.row, dtype=dtype, device=device)
        # one row per block the request can complete, plus a **scratch** row: the staged write (K15) always pools and
        # drops the result on the scratch row when the token completes no block, so the write has one shape everywhere
        self.blocks = tokens // ratio
        self.compressed = torch.zeros(self.blocks + 1, self.row, dtype=dtype, device=device)
        self.state = CompressStateRing(
            n_slots=slots,
            ring_size=ratio,
            overlap=False,
            head_dim=args.kv_lora_rank,
            device=device,
        )

    # -- writes -----------------------------------------------------------------
    def store(self, pos: int, kv_row: torch.Tensor, state_kv: torch.Tensor, state_score: torch.Tensor) -> None:
        """One token's KV row and compressor state at its own position (``state_score`` already has the APE)."""
        slot = pos % self.rows.shape[0]
        self.rows[slot] = kv_row
        self.state.set(torch.tensor([slot], device=self.rows.device),
                       torch.cat([state_kv, state_score]).unsqueeze(0))

    def append(self, pos0: int, kv_rows: torch.Tensor, state_kv: torch.Tensor, state_score: torch.Tensor, *,
               norm: torch.Tensor, inv: torch.Tensor, eps: float, nope: int,
               block_index: torch.Tensor | None = None, pool: bool = True) -> None:
        """Store ``T`` rows at their absolute positions and pool every block they complete (W7b's incremental write).

        ``T == 1`` is a decode step: the block it completes is pooled from the state ring's earlier slots and its own
        row. A chunk may start anywhere: a block it holds whole is pooled from its own state, the block it starts
        inside from the ring's rows and its own. A chunk longer than the ring keeps only its last ``ring`` rows, which
        is all the ring can hold: writing the dead ones in the same scatter repeats slots, and a repeated slot is
        unordered on CUDA.

        Two **captured** forms (K15). ``pool=False`` stores the rows and the state only -- the mid-block graph, whose
        pooling would be 0.37 ms a layer for a row nobody reads. ``block_index`` (a one-element device tensor) makes the
        write pool unconditionally from the ring and land the row at that index -- the boundary graph, where the host
        stages the block this token completes. Both take ``pos0`` as a host int **or** a one-element device tensor, so
        no position is baked into a graph.
        """
        t = kv_rows.shape[0]
        ring = self.rows.shape[0]
        if ring < self.ratio:
            raise ValueError(f"the state ring holds {ring} rows, one compressed block is {self.ratio}")
        if block_index is None and not pool:
            if t != 1:
                raise ValueError("`pool=False` is a decode step's (one row); a chunk uses the host path")
            pos = pos0 if torch.is_tensor(pos0) else torch.tensor(int(pos0), device=kv_rows.device)
            slot = (pos.view(1) + torch.arange(t, device=kv_rows.device)) % ring
            self.rows.index_copy_(0, slot, kv_rows)
            self.state.buffer.index_copy_(
                0, slot, torch.cat([state_kv, state_score], dim=-1).to(self.state.buffer.dtype))
            return
        if block_index is not None:
            if t != 1:
                raise ValueError("a staged block index is a decode step's (one row); a chunk uses the host path")
            if block_index.numel() != 1:
                raise ValueError(f"block_index is one element, got {tuple(block_index.shape)}")
            # the position may be a host int (the eager path) or a one-element device tensor (a captured step, where
            # nothing may be baked in as a constant)
            pos = pos0 if torch.is_tensor(pos0) else torch.tensor(int(pos0), device=kv_rows.device)
            slot = (pos.view(1) + torch.arange(t, device=kv_rows.device)) % ring
            self.rows.index_copy_(0, slot, kv_rows)
            self.state.buffer.index_copy_(
                0, slot, torch.cat([state_kv, state_score], dim=-1).to(self.state.buffer.dtype))
            start = pos.view(1) + 1 - self.ratio  # the block this token may complete
            slots = (start + torch.arange(self.ratio, device=kv_rows.device)) % ring
            states = self.state.get(slots)
            row = pool_block(states[:, : self.row], states[:, self.row :], norm, inv, start=0, eps=eps, nope=nope,
                             start_pos=start)
            self.compressed.index_copy_(0, block_index.view(1).to(self.compressed.device),
                                        row.view(1, -1).to(self.compressed.dtype))
            return
        # Every block whose last position falls inside this chunk is pooled BEFORE the chunk's rows go into the ring:
        # from the chunk's own rows when it holds the whole block, and otherwise (the chunk starts mid-block -- a
        # decode step, or a resumed conversation's first chunk, which may then run on over many blocks) from the
        # block's earlier positions, which the ring still holds at this point, followed by the chunk's. After the
        # write below a chunk longer than the ring would have overwritten them.
        state_dtype = self.state.buffer.dtype
        pooled = []
        for block in range(pos0 // self.ratio, (pos0 + t) // self.ratio):
            start = block * self.ratio
            lo = start - pos0
            if lo >= 0:
                row = pool_block(state_kv[lo : lo + self.ratio], state_score[lo : lo + self.ratio],
                                 norm, inv, start=start, eps=eps, nope=nope)
            else:
                mine = lo + self.ratio  # the chunk's rows of this block; the others are the ring's
                head = self.state.get(torch.arange(start, pos0, device=self.rows.device) % ring)
                row = pool_block(torch.cat([head[:, : self.row], state_kv[:mine].to(state_dtype)]),
                                 torch.cat([head[:, self.row :], state_score[:mine].to(state_dtype)]),
                                 norm, inv, start=start, eps=eps, nope=nope)
            pooled.append((block, row))
        # Only the last `ring` rows of a chunk can still be live: a longer chunk's earlier rows are overwritten by the
        # same write, and a slot repeated inside one scatter is *unordered* on CUDA -- the wrap would keep whichever
        # write won, i.e. a stale row for a live position (B10: two identical prefills' caches then differed).
        keep = min(t, ring)
        slots = torch.arange(pos0 + t - keep, pos0 + t, device=kv_rows.device) % ring
        self.rows[slots] = kv_rows[-keep:]
        self.state.set(slots, torch.cat([state_kv[-keep:], state_score[-keep:]], dim=-1).to(state_dtype))
        for block, row in pooled:
            self.write_compressed(block, row)

    def write_compressed(self, block: int, row: torch.Tensor) -> None:
        """The pooled row of block ``block`` (the caller pools: ``HcaAttention.compress`` owns that maths)."""
        assert 0 <= block < self.compressed.shape[0], (block, self.compressed.shape)
        self.compressed[block] = row

    # -- a conversation's resume point ---------------------------------------------
    def snapshot(self, at: int | None = None) -> None:
        """Keep the window ring and the compressor's state as they are now (the end of a prompt): a later request that
        shares that prompt but not what followed restores them and goes on from there. The compressed rows and a DSA
        slab need no copy -- they are addressed by position, and a resumed request rewrites what it will read.

        ``at`` names the snapshot (the position it was taken at) and keeps it in host RAM, so a request's caches can hold
        several (0.66 MiB a layer each); without it there is one, on the cache's device."""
        if at is not None:
            if getattr(self, "_snaps", None) is None:
                self._snaps = {}
            self._snaps[int(at)] = (self.rows.to("cpu", copy=True), self.state.buffer.to("cpu", copy=True))
            return
        if getattr(self, "_snap", None) is None:
            self._snap = (self.rows.clone(), self.state.buffer.clone())
        else:
            self._snap[0].copy_(self.rows)
            self._snap[1].copy_(self.state.buffer)

    def restore(self, at: int | None = None) -> None:
        """Bring the ring and the state back to the last ``snapshot`` (the one named ``at``)."""
        if at is not None:
            held = (getattr(self, "_snaps", None) or {}).get(int(at))
            if held is None:
                raise RuntimeError(f"no snapshot at {at} to restore")
            self.rows.copy_(held[0])
            self.state.buffer.copy_(held[1])
            return
        if getattr(self, "_snap", None) is None:
            raise RuntimeError("no snapshot to restore")
        self.rows.copy_(self._snap[0])
        self.state.buffer.copy_(self._snap[1])

    def park(self, tokens: int) -> dict:
        """What this cache holds of a conversation of ``tokens`` tokens, copied to host RAM: the ring, the compressor's
        state, the pooled rows of the blocks completed so far, and the named snapshots. ``unpark`` puts it back -- into
        this cache or another request's cache of the same layer."""
        blocks = min(int(tokens) // self.ratio, self.blocks)
        return {"rows": self.rows.to("cpu", copy=True), "state": self.state.buffer.to("cpu", copy=True),
                "compressed": self.compressed[:blocks].to("cpu", copy=True),
                "snaps": dict(getattr(self, "_snaps", None) or {})}

    def unpark(self, blob: dict) -> None:
        self.rows.copy_(blob["rows"])
        self.state.buffer.copy_(blob["state"])
        self.compressed[: blob["compressed"].shape[0]].copy_(blob["compressed"])
        self._snaps = dict(blob["snaps"])

    def forget(self, hold) -> None:
        """Drop every named snapshot whose position is not in ``hold``."""
        snaps = getattr(self, "_snaps", None) or {}
        for at in [at for at in snaps if at not in hold]:
            del snaps[at]

    def snapshots(self) -> list[int]:
        return sorted(getattr(self, "_snaps", None) or {})

    # -- reads ------------------------------------------------------------------
    def window_rows(self, pos: int) -> torch.Tensor:
        """The rows of ``[max(0, pos+1-window), pos]``, oldest first -- never more than the ring holds."""
        first = max(0, pos + 1 - self.rows.shape[0])
        slots = torch.arange(first, pos + 1, device=self.rows.device) % self.rows.shape[0]
        return self.rows[slots]

    def window_rows_device(self, pos: torch.Tensor) -> torch.Tensor:
        """``window_rows`` for a **device** position, always the full ring (a captured step assumes ``pos >= ring``).

        A CUDA graph cannot slice with a host integer, so the slot map is device arithmetic over a fixed ``ring`` rows;
        the shape never changes, which is what lets one capture serve every position.
        """
        ring = self.rows.shape[0]
        first = pos.view(1) + 1 - ring
        slots = (first + torch.arange(ring, device=self.rows.device)) % ring
        return self.rows.index_select(0, slots)

    def compressed_rows(self, completed: int) -> torch.Tensor:
        """The first ``completed`` pooled rows (``(pos+1)//ratio`` at position ``pos``); the scratch row is never here."""
        assert completed <= self.blocks, (completed, self.blocks)
        return self.compressed[:completed]

    @property
    def scratch(self) -> int:
        """The row the staged write drops a mid-block pooled row on (never read by ``compressed_rows``)."""
        return self.blocks

    def state_at(self, pos: int) -> torch.Tensor:
        """The ``kv | score`` state of a still-live position."""
        return self.state.get(torch.tensor([pos % self.rows.shape[0]], device=self.rows.device))[0]

    # -- what it costs ----------------------------------------------------------
    def bytes(self) -> dict[str, int]:
        return {
            "window": self.rows.numel() * self.rows.element_size(),
            "compressed": self.compressed.numel() * self.compressed.element_size(),
            "state": self.state.buffer.numel() * self.state.buffer.element_size(),
        }


def build_dsa_cache(
    args: Ernie55Args, *, tokens: int, device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16,
    layers: tuple[int, ...] | None = None,
) -> DSAKVCache:
    """The engine's ``DSAKVCache`` for ERNIE's full-indexer layers: one latent row and one index row per token.

    ``layers`` narrows the slab to the DSA layers one card owns (the serving split), so the other card's layers are
    not paid for; the default is every DSA layer of the model.
    """
    layers = dsa_layer_ids(args) if layers is None else tuple(int(x) for x in layers)
    return DSAKVCache(
        latent_dim=args.kv_lora_rank + args.qk_rope_head_dim,
        num_layers=len(layers),
        num_pages=tokens,
        page_size=1,
        dtype=dtype,
        device=torch.device("cpu") if device is None else device,
        index_head_dim=args.index_head_dim,
        num_index_layers=len(layers),
        layer_ids=layers,
    )


def dsa_slots(layers) -> dict[int, int]:
    """Global DSA layer id -> its slab slot (0-based) for the slab ``build_dsa_cache(layers=...)`` allocated."""
    return {int(layer): i for i, layer in enumerate(layers)}


class DsaLayerCache:
    """One DSA layer's view of a shared ``DSAKVCache``: its slab slot, and the rows a forward writes and reads.

    The slab is one allocation for the several DSA layers a card owns (W1's geometry: ``kv_c | k_pe`` and one index
    row a token); this wrapper is what the served attention holds, so it never has to know the slot arithmetic.
    """

    def __init__(self, slab: DSAKVCache, layer: int, slot: int) -> None:
        self.slab = slab
        self.layer = int(layer)
        self.slot = int(slot)

    def store(self, kv_c: torch.Tensor, k_pe: torch.Tensor, index_k: torch.Tensor, positions: torch.Tensor) -> None:
        """Write this chunk's latent rows and index rows at their absolute positions, one scatter each.

        The rows land in the slab's own dtype (bf16 at the release's geometry, which is the KV cost model's 2 B a
        token a layer): the cast here is the same rounding the whole-prefix path makes at the kernel's door.
        """
        with torch.no_grad():
            positions = positions.to(dtype=torch.int64)
            dtype = self.latent.dtype
            self.slab.store_kv(kv_c.to(dtype), k_pe.to(dtype), positions, self.layer)
            self.slab.store_index_k(index_k.to(self.index_keys.dtype), positions, self.slot)

    @property
    def latent(self) -> torch.Tensor:
        """The layer's row-flat latent slab ``[capacity, kv_lora + rope]`` (absolute rows)."""
        return self.slab.latent_rows(self.layer)

    @property
    def index_keys(self) -> torch.Tensor:
        """The layer's row-flat index-key slab ``[capacity, index_head_dim]`` (absolute rows)."""
        return self.slab.index_k_cache(self.slot)

    def park(self, tokens: int) -> dict:
        """The first ``tokens`` rows of this layer (latent and index keys), copied to host RAM; ``unpark`` puts them
        back, into this cache or another request's cache of the same layer."""
        tokens = int(tokens)
        return {"latent": self.latent[:tokens].to("cpu", copy=True),
                "index": self.index_keys[:tokens].to("cpu", copy=True)}

    def unpark(self, blob: dict) -> None:
        with torch.no_grad():
            self.latent[: blob["latent"].shape[0]].copy_(blob["latent"])
            self.index_keys[: blob["index"].shape[0]].copy_(blob["index"])

    def bytes(self) -> int:
        """This layer's share of the two slabs."""
        return int(self.slab.unit_bytes()[0] * self.slab._num_pages * self.slab._page_size)


def dsa_layer_caches(args: Ernie55Args, layers, *, tokens: int, device: torch.device | None = None) -> dict:
    """``{layer: DsaLayerCache}`` over one slab, for the DSA layers one card owns."""
    layers = tuple(int(x) for x in layers)
    slab = build_dsa_cache(args, tokens=tokens, device=device, layers=layers)
    return {layer: DsaLayerCache(slab, layer, slot) for layer, slot in dsa_slots(layers).items()}


__all__ = [
    "DsaLayerCache",
    "HcaKVCache",
    "build_dsa_cache",
    "dsa_layer_caches",
    "dsa_layer_ids",
    "dsa_slots",
]
