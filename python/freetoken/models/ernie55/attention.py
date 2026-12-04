"""MLA-DSA: the lightning indexer, the absorbed MLA backend, and the per-layer backend dispatch (SPEC §2.4, §3-14).

One place picks the geometry, so a caller asks for "this layer's attention" instead of re-deriving the kind
from ``compress_ratios``: ``build_attention`` answers an ``HcaAttention`` or a ``DsaAttention``.
"""

from __future__ import annotations

import os

import torch
from torch import nn

from .args import HCA_LAYER, Ernie55Args
from .hca import HcaAttention
from .ops import AffineNorm, Linear, Weight, rms_norm, rope_gptj, rope_neox


# ===================================================================================== MLA + DSA (§2.4)
# ===================================================================================== DSA rows (§2.4, §3-14)
# The pure pieces of the MLA-DSA cache row and the indexer's rows, shared by the eager path (the reference), the
# served attention and whatever drives the cache token by token (W7b) -- the same split hca.py makes for HCA.
def rotate_neox_tail(x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, *, rope: int) -> torch.Tensor:
    """NeoX (split-half) rotation of the **first** ``rope`` dims, the rest untouched -- the indexer's layout (§3-1)."""
    return torch.cat([rope_neox(x[..., :rope], pos, inv), x[..., rope:]], -1)


def dsa_kv_parts(kv_a: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, *, kv: int,
                 kv_norm: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The DSA cache row's two halves: the normalized latent and its rotated rope tail (``kv_c | k_pe``, §2.4)."""
    return rms_norm(kv_a[:, :kv], kv_norm, eps), rope_gptj(kv_a[:, kv:], pos, inv)


def indexer_rows(x: torch.Tensor, q_c: torch.Tensor, pos: torch.Tensor, inv_index: torch.Tensor, *,
                 wq_b: torch.Tensor, wk: torch.Tensor, weights_proj: torch.Tensor,
                 k_norm_w: torch.Tensor, k_norm_b: torch.Tensor,
                 heads: int, dim: int, rope: int, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The indexer's ``(queries, keys, per-head weights)``: an affine LayerNorm on the key and NeoX rope on the first
    ``rope`` dims of both, the weights scaled by ``(dim * heads) ** -0.5`` (§3-14)."""
    q_i = (q_c @ wq_b.T).view(q_c.shape[0], heads, dim)
    k_i = torch.nn.functional.layer_norm(x @ wk.T, (dim,), k_norm_w, k_norm_b, eps)
    logit_w = x @ weights_proj.T
    return (rotate_neox_tail(q_i, pos, inv_index, rope=rope), rotate_neox_tail(k_i, pos, inv_index, rope=rope),
            logit_w * (dim * heads) ** -0.5)


def flash_heads(x: torch.Tensor, q_i: torch.Tensor, logit_w: torch.Tensor, gate: torch.Tensor, bias: torch.Tensor,
                *, keep: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """The release's FlashIndexer head router: a query row scores with ``keep`` of its indexer heads.

    ``gate`` ``[heads, hidden]`` reads the row the head weights read (``x``, the layer's normalized input); the heads are
    ranked by ``gate(x) + bias`` and a kept head's weight is its own weight times the raw gate logit (no bias, no
    activation, no renormalization over the kept heads). Returns ``(q_i [T, keep, dim], logit_w [T, keep] fp32)``, which
    the selection scores as it scores the full set. An approximation of the 64-head ranking, for a prefill chunk.
    """
    gates = x.float() @ gate.float().T
    heads = (gates + bias.float()).topk(keep, dim=-1).indices  # [T, keep]
    weights = torch.gather(logit_w.float(), 1, heads) * torch.gather(gates, 1, heads)
    return torch.gather(q_i, 1, heads.unsqueeze(-1).expand(-1, -1, q_i.shape[-1])), weights


class Indexer(nn.Module):
    """The lightning indexer that ranks the history's rows for the DSA layers: 64 heads x 128 dims, relu-weighted."""

    def __init__(self, args: Ernie55Args) -> None:
        super().__init__()
        self.heads = args.index_n_heads
        self.dim = args.index_head_dim
        self.rope_dim = args.qk_rope_head_dim
        self.topk = args.index_topk
        self.wk = Weight(self.dim, args.hidden_size)
        self.k_norm = AffineNorm(self.dim)
        self.wq_b = Linear(self.heads * self.dim, args.q_lora_rank)
        self.weights_proj = Weight(self.heads, args.hidden_size)


class DsaAttention(nn.Module):
    """MLA with the ``glm_moe_dsa`` geometry plus the indexer: 192 nope | 64 rope per head, v 256, latent 512.

    The q latent is gated; the fused ``kv_a_mqa`` row stores ``kv_c | k_pe`` (one GEMM, §1.3); the
    up-projection is the loader's fused ``[heads * (nope + v), kv_lora]`` module, split back into the
    per-head ``k_b`` [in, out] and ``v_b`` [out, in] pair it was built from (§1.3-2). Attention runs in
    the absorbed form: score against ``kv_c``, apply ``v_b`` after the weighted sum.
    """

    def __init__(self, args: Ernie55Args) -> None:
        super().__init__()
        heads, dn, dr, dv, kv = args.num_heads, args.qk_nope_head_dim, args.qk_rope_head_dim, args.v_head_dim, args.kv_lora_rank
        self.heads, self.nope, self.rope_dim, self.v_dim, self.kv_lora = heads, dn, dr, dv, kv
        self.window = args.hca_sliding_window
        self.eps = args.norm_eps
        self.scale = (dn + dr) ** -0.5
        self.wq_a = Linear(args.q_lora_rank, args.hidden_size)
        self.q_norm = Weight(args.q_lora_rank)
        self.wq_b = Linear(heads * (dn + dr), args.q_lora_rank)
        self.wkv = Linear(kv + dr, args.hidden_size)  # kv_c | k_pe, one GEMM
        self.kv_norm = Weight(kv)  # the kv_c half only
        self.kv_b_proj = Weight(heads * (dn + dv), kv)
        self.wo = Linear(args.hidden_size, heads * dv)
        self.gate = Linear(heads * dv, args.q_lora_rank)
        self.sink = Weight(heads)
        self.vha = Weight(heads, heads)
        self.indexer = Indexer(args)

    def kv_b(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``k_b`` [heads, kv_lora, nope] = [in, out] and ``v_b`` [heads, v, kv_lora] = [out, in] (§1.3-2)."""
        fused = self.kv_b_proj.weight.view(self.heads, self.nope + self.v_dim, self.kv_lora)
        return fused[:, : self.nope].transpose(1, 2), fused[:, self.nope :]

    def select(self, q_i: torch.Tensor, k_i: torch.Tensor, w: torch.Tensor) -> list[torch.Tensor]:
        """The rows each position keeps: the top ``index_topk`` of the history **outside** the window (§3-14)."""
        return select_rows(q_i, k_i, w, window=self.window, topk=self.indexer.topk)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        inv: torch.Tensor,
        inv_index: torch.Tensor,
        trace: dict | None = None,
    ) -> torch.Tensor:
        tokens = x.shape[0]
        heads, dn, dr, dv, kv = self.heads, self.nope, self.rope_dim, self.v_dim, self.kv_lora
        eps = self.eps

        q_c = rms_norm(self.wq_a(x), self.q_norm.weight, eps)
        kv_a = self.wkv(x)
        kv_c, k_pe = dsa_kv_parts(kv_a, pos, inv, kv=kv, kv_norm=self.kv_norm.weight, eps=eps)
        q = self.wq_b(q_c).view(tokens, heads, dn + dr)
        q_nope, q_pe = q[..., :dn], rope_gptj(q[..., dn:], pos, inv)

        # the indexer: an affine LayerNorm with bias on the key, NeoX split-half rope on the FIRST rope_dim dims
        indexer = self.indexer
        q_i, k_i, logit_w = indexer_rows(
            x, q_c, pos, inv_index, wq_b=indexer.wq_b.weight, wk=indexer.wk.weight,
            weights_proj=indexer.weights_proj.weight, k_norm_w=indexer.k_norm.weight, k_norm_b=indexer.k_norm.bias,
            heads=indexer.heads, dim=indexer.dim, rope=indexer.rope_dim, eps=eps,
        )
        selected = self.select(q_i, k_i, logit_w)

        # the cache row is [kv_c | k_pe]; the window is merged after the selection
        latent = torch.cat([kv_c, k_pe], -1)
        k_b, v_b = self.kv_b()
        absorbed = torch.einsum("thd,hld->thl", q_nope, k_b)
        query = torch.cat([absorbed, q_pe], -1)
        sink = self.sink.weight
        out = torch.empty(tokens, heads, dv, dtype=x.dtype, device=x.device)
        for t in range(tokens):
            rows = torch.cat([selected[t], torch.arange(max(0, t + 1 - self.window), t + 1, device=query.device)])
            keys = latent[rows]
            scores = (query[t] @ keys.T) * self.scale
            top = torch.maximum(scores.amax(-1), sink)
            weights = torch.exp(scores - top[:, None])
            denominator = weights.sum(-1) + torch.exp(sink - top)
            pooled = (weights @ keys[:, :kv]) / denominator[:, None]
            out[t] = torch.einsum("hl,hvl->hv", pooled, v_b)

        mixed = torch.einsum("hg,tgd->thd", self.vha.weight, out).reshape(tokens, -1)
        gate = torch.sigmoid(self.gate(q_c))
        if trace is not None:
            trace["attn_q_c"] = q_c.detach()
            trace["dsa_kv_c"] = kv_c.detach()
            trace["dsa_k_pe"] = k_pe.detach()
            trace["idx_q"] = q_i.detach()
            trace["idx_k"] = k_i.detach()
            trace["dsa_sel"] = [s.detach() for s in selected]
            trace["dsa_o"] = out.detach()
        return self.wo(mixed * gate)




def build_attention(args: Ernie55Args, layer_id: int) -> nn.Module:
    """The layer's attention backend, from ``compress_ratios`` (§3-15): a pooled HCA layer or an MLA-DSA one."""
    if args.kind(layer_id) == HCA_LAYER:
        return HcaAttention(args, blocks=args.compress_ratio(layer_id))
    return DsaAttention(args)


def select_rows_device(scores: torch.Tensor, positions: torch.Tensor, *, window: int, topk: int
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """The indexer's selection with **device-side** bounds and a static output shape (K15's captured DSA layer).

    ``scores`` is ``[T, capacity]`` -- the whole slab, already reduced over the indexer's heads -- and ``positions``
    each query's absolute position. Returns ``(sel [T, topk] int32, n_sel [T] int32)``: the rows older than the window
    that ``select_rows`` would keep, **in score order** instead of position order (the attention kernel's softmax does
    not read the order, but its accumulation does, so the logits move at ~1e-7 rather than exactly). A capture cannot
    slice with a host integer or build a variable-width table, which is why this exists.
    """
    tokens, capacity = scores.shape
    candidates = (positions.view(-1, 1) + 1 - window).clamp(min=0)
    eligible = torch.arange(capacity, device=scores.device).view(1, -1) < candidates
    masked = scores.float().masked_fill(~eligible, float("-inf"))
    k = min(topk, capacity)
    values, indices = torch.topk(masked, k, dim=-1)  # [T, k], score order
    keep = torch.isfinite(values)
    order = torch.argsort(~keep, dim=-1, stable=True)  # the valid ones first, the padding after
    sel = torch.gather(indices, 1, order)
    sel = torch.where(torch.gather(keep, 1, order), sel, torch.full_like(sel, -1)).to(torch.int32)
    # the eager path hands the attention its rows in **position order** (`order[:topk].sort().values`), so the kernel's
    # accumulation matches it exactly; a score-ordered table moved the logits by 0.20-5.03 at 300 tokens once the
    # routers' near-ties amplified the ~1e-7 per row. Sort ascending, padding (-1) last.
    sentinel = torch.full_like(sel, torch.iinfo(torch.int32).max)
    sel = torch.where(sel < 0, sentinel, sel).sort(dim=-1).values
    sel = torch.where(sel == sentinel, torch.full_like(sel, -1), sel)
    return sel, keep.sum(-1).to(torch.int32)


# FREETOKEN_ERNIE_DSA_SCORE_KERNEL: a prefill chunk's indexer scores reduce over the heads in one kernel pass
# (ernie_rows.relu_head_sum) instead of relu_ + bmm, the product in tiles of _KEY_TILE keys and the selection a
# _SELECT_ROWS-row group (see select_rows_table). 0: the torch form.
_SCORE_KERNEL = os.environ.get("FREETOKEN_ERNIE_DSA_SCORE_KERNEL", "0") not in ("", "0")
# a check's arm: every chunk's selection both ways, and a line with the rows whose two selections differ
_SCORE_CHECK = os.environ.get("FREETOKEN_ERNIE_DSA_SCORE_CHECK", "0") not in ("", "0")
_KEY_TILE = 16384
_SELECT_ROWS = 64


def select_rows_table(q_i: torch.Tensor, k_i: torch.Tensor, w: torch.Tensor, *, window: int, topk: int,
                      positions: torch.Tensor, budget: int = 256 << 20,
                      kernel: bool | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The indexer's selection for a chunk of queries as a device table: ``(sel [T, K] int32, n_sel [T] int32)``.

    The same rule as ``select_rows`` (the rows older than the window, the ``topk`` best by
    ``sum_h w[t, h] relu(q_i[t, h] . k_i[s])``, handed over in position order, -1 padded), built for a prefill chunk:
    the queries are tiled, each tile scores the whole visible key axis with one GEMM (``[rows * heads, dim] @
    [dim, keys]``, at most ``budget`` bytes of fp32) and cuts it with one ``topk``. ``select_rows`` tiles the *key*
    axis and merges sorted blocks -- 80 blocks and ~240 sorts for a 4,096-row chunk at a 20k prefix, then a Python
    loop over the rows: 2.0-2.3 s a DSA layer, three quarters of a prefill chunk's compute. Ties are ``topk``'s
    (backend-defined) instead of the lower position; exact fp32 ties between distinct rows are not expected.
    """
    tokens, heads, dim = q_i.shape
    positions = positions.view(-1).long()
    counts = (positions + 1 - window).clamp(min=0)  # candidates a query
    # the rows' positions ascend by one (a chunk): the counts are host integers after ONE read of the first position,
    # where a read a group of rows made the host wait for the card 64 times a chunk and layer
    first = int(positions[0])
    seen = lambda row: max(0, first + row + 1 - window)  # noqa: E731
    most = seen(tokens - 1)
    width = min(topk, max(most, 1))
    sel = torch.full((tokens, width), -1, dtype=torch.int32, device=q_i.device)
    n_sel = counts.clamp(max=topk).to(torch.int32)
    if most <= topk:  # every candidate is selected: the table is the positions themselves, no score needed
        table = torch.arange(width, dtype=torch.int32, device=q_i.device).view(1, -1).expand(tokens, -1)
        return torch.where(table < n_sel.view(-1, 1), table, sel), n_sel
    kernel = (_SCORE_KERNEL if kernel is None else kernel) and q_i.is_cuda
    torch_sel = None
    if _SCORE_CHECK and kernel:
        torch_sel, _ = select_rows_table(q_i, k_i, w, window=window, topk=topk, positions=positions, budget=budget,
                                         kernel=False)
    keys = k_i[:most].float().t().contiguous()  # [dim, keys], once a chunk
    weights = w.float()
    if kernel:
        # The torch form below is bound by memory, not by its GEMM: at 200k keys a 256 MiB tile's product takes
        # 2.2 ms (5 rows against every key, a shape rocBLAS runs at a third of its rate), relu_ + bmm over it 3.0 ms,
        # and a top-k every 5 rows 0.56 s a chunk. Here the product is [rows * heads, _KEY_TILE] (0.84 ms the same
        # bytes), one kernel pass reduces it over the heads into the group's score table (0.43 ms) and the top-k cuts
        # _SELECT_ROWS rows at once: 2.6 s -> 1.1 s a 4,096-row chunk a layer at 200k keys. The kernel sums the
        # heads in order, the batched product in its own: scores equal to ~2e-7 relative, not to the bit.
        from freetoken.kernel.triton.ernie_rows import relu_head_sum

        group = max(1, min(_SELECT_ROWS, budget // (heads * min(_KEY_TILE, most) * 4)))
        for start in range(0, tokens, group):
            stop = min(start + group, tokens)
            visible = seen(stop - 1)
            if visible <= 0:
                continue
            queries = q_i[start:stop].float().reshape(-1, dim)
            table = torch.empty((stop - start, visible), dtype=torch.float32, device=q_i.device)
            for lo in range(0, visible, _KEY_TILE):
                hi = min(lo + _KEY_TILE, visible)
                relu_head_sum(queries @ keys[:, lo:hi], weights[start:stop], table[:, lo:hi])
            part, _ = select_rows_device(table, positions[start:stop], window=window, topk=topk)
            sel[start:stop, : part.shape[1]] = part
        if torch_sel is not None:
            differ = (sel != torch_sel).any(dim=1)
            traded = 0
            for row in torch.nonzero(differ).view(-1).tolist()[:64]:
                traded = max(traded, len(set(sel[row].tolist()) - set(torch_sel[row].tolist())))
            print(f"[dsa score check] positions {int(positions[0])}-{int(positions[-1])}: {int(differ.sum())} of {tokens} rows "
                  f"select differently, at most {traded} of {width} keys in a row", flush=True)
        return sel, n_sel
    rows = max(1, budget // (heads * most * 4))
    for start in range(0, tokens, rows):
        stop = min(start + rows, tokens)
        visible = seen(stop - 1)  # positions ascend within a chunk: the tile's last row sees the most
        if visible <= 0:
            continue
        dots = q_i[start:stop].float().reshape(-1, dim) @ keys[:, :visible]  # [rows * heads, visible]
        scores = torch.bmm(weights[start:stop].unsqueeze(1), torch.relu_(dots).view(stop - start, heads, visible))
        part, _ = select_rows_device(scores.squeeze(1), positions[start:stop], window=window, topk=topk)
        sel[start:stop, : part.shape[1]] = part
    return sel, n_sel


def select_rows(q_i: torch.Tensor, k_i: torch.Tensor, w: torch.Tensor, *, window: int,
                topk: int, positions: torch.Tensor | None = None, block_s: int | None = None) -> list[torch.Tensor]:
    """The indexer's selection for every position, outside the window; ties go to the lower position.

    A stable descending sort then the first ``topk``, re-sorted -- the eager rule both the block and the served path
    use (``DsaAttention.select`` is this function). ``positions`` is the absolute position of each query row (a cached
    step passes its own); it defaults to ``0..T-1``, the whole-prefix layout. ``block_s`` tiles the key axis: the dots
    are per ``(query, key)``, so tiling them is the same arithmetic. The tiled path **merges an incremental top-k**, so
    the live score state is ``[T, topk]`` whatever the key axis holds: a chunk's ``[T, candidates]`` tensor grew with
    the prefix (202 MB at 198k) and the allocator's blocks with it, which OOM'd the XT on S1's 198k read. A tile's own
    top-k is enough because an entry outside it already has ``topk`` better ones in its tile; the merge sorts by index
    (stable, ascending) then by score (stable, descending), i.e. exactly ``(score desc, index asc)``.
    """
    k_i = k_i.to(q_i.dtype) if k_i.dtype != q_i.dtype else k_i
    keys = k_i.shape[0]
    tokens = q_i.shape[0]
    if positions is None:
        positions = torch.arange(tokens, device=q_i.device)
    counts = (positions.view(-1).long() + 1 - window).clamp(min=0)  # candidates per query
    step = keys if block_s is None else max(1, int(block_s))
    # the scores are built and cut a **block** at a time: the dots keep their ~8 MiB tiles, and the block's score
    # tensor is ~4 MB of fp32 whatever the prefix (the old path built [T, keys] -- 205 MB at 198k -- and its
    # allocator blocks grew with the prefix, chunk after chunk, until the XT had 0 MB free on S1's 198k read). 4 MB,
    # not 32: the *sort* of a block costs more than its tensor (an int64 index a row plus the sort's own buffers)
    span = keys if step >= keys else max(step, (4 << 20) // max(1, tokens * 4))
    best_s = best_i = None
    for mstart in range(0, keys, span):
        mend = min(mstart + span, keys)
        pieces = []
        for start in range(mstart, mend, step):
            # the piece stops at the block's end: a block whose span is not a multiple of the tile would otherwise
            # assemble more columns than its index vector (an 85-query chunk over 198k keys hit exactly that)
            dots = torch.einsum("thd,sd->tsh", q_i, k_i[start : min(start + step, mend)])
            pieces.append(torch.einsum("th,tsh->ts", w, torch.relu(dots)))
        scores = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)  # [T, mend - mstart]
        index = torch.arange(mstart, mend, device=q_i.device).view(1, -1)
        scores = torch.where(index < counts.view(-1, 1), scores, torch.full_like(scores, float("-inf")))
        keep = min(topk, scores.shape[1])
        if keep <= 0:
            continue
        order = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :keep]
        block_s_ = torch.gather(scores, 1, order)
        block_i = torch.gather(index.expand(tokens, -1), 1, order)
        if best_s is None:
            best_s, best_i = block_s_, block_i
            continue
        all_s = torch.cat([best_s, block_s_], dim=1)
        all_i = torch.cat([best_i, block_i], dim=1)
        by_index = torch.argsort(all_i, dim=1, stable=True)
        all_s = torch.gather(all_s, 1, by_index)
        all_i = torch.gather(all_i, 1, by_index)
        order = torch.argsort(all_s, dim=1, descending=True, stable=True)[:, :topk]
        best_s = torch.gather(all_s, 1, order)
        best_i = torch.gather(all_i, 1, order)
    if best_s is None:  # no query has a candidate (a prefix shorter than the window)
        return [torch.arange(0, dtype=torch.int64, device=q_i.device) for _ in range(tokens)]
    selected: list[torch.Tensor] = []
    for t in range(tokens):
        n = int(counts[t])
        if n <= topk:
            selected.append(torch.arange(n, dtype=torch.int64, device=q_i.device))
        else:
            chosen = best_i[t][best_s[t].isfinite()][:topk]
            selected.append(chosen.sort().values)
    return selected


__all__ = ["DsaAttention", "Indexer", "build_attention", "select_rows", "select_rows_device"]
