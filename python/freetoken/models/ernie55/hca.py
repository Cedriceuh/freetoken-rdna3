"""HCA: the 1:128 KV tier's compression state, its pooled rows, and the inverse-RoPE output path (SPEC §2.3).

The stored row is the KV row itself (K == V, no ``kv_b_proj``), its last ``qk_rope_head_dim`` dims rotated,
so the attention output is de-rotated at the query's own position before the grouped ``wo_a``; the sink is a
virtual key of value 0 that only grows the softmax denominator (``NOTES-sink-yarn.md``).
"""

from __future__ import annotations

import torch
from torch import nn

from .args import Ernie55Args
from .ops import Linear, Weight, bf16_round, rms_norm, rope_gptj


# ===================================================================================== HCA (§2.3)
# The three pure pieces of the HCA KV tier, shared by the eager path (the reference) and the served one, and by
# whatever drives W1's cache token by token (W7b): the rotation of a row's tail, the compressor's per-token state,
# and the pooled row of a completed block.
def rotate_tail(x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, *, nope: int,
                inverse: bool = False) -> torch.Tensor:
    """Rotate the trailing dims at ``pos``, leaving the first ``nope`` untouched (HCA's K == V row, §3-1)."""
    return torch.cat([x[..., :nope], rope_gptj(x[..., nope:], pos, inv, inverse=inverse)], -1)


def compressor_state(x: torch.Tensor, pos: torch.Tensor, *, wkv: torch.Tensor, wgate: torch.Tensor,
                     ape: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The compressor's per-token state ``(kv, score)``: the score carries the APE of slot ``pos % block`` (§2.3)."""
    return x @ wkv.T, x @ wgate.T + ape[pos % block]


def pool_block(state_kv: torch.Tensor, state_score: torch.Tensor, norm: torch.Tensor, inv: torch.Tensor, *,
               start: int, eps: float, nope: int, start_pos: torch.Tensor | None = None) -> torch.Tensor:
    """One pooled row from a whole block's state rows, rotated at the block's **start** (SPEC §2.3, §3-3).

    A per-channel softmax over the block's slots, the weighted sum, the release's bf16 re-round, then the rotation --
    the order matters: the round happens before the rotation, as the reference does it. ``start_pos`` is the block's
    start as a one-element device tensor, for a caller whose position is a device value (a captured step, K15) rather
    than the host integer ``start``.
    """
    slots = torch.softmax(state_score, dim=0)
    pooled = (state_kv * slots).sum(0)
    pooled = bf16_round(rms_norm(pooled, norm, eps))
    # an integer made on the device: `pooled.new_tensor([start])` took the row's dtype, and bf16 holds 8 bits -- past
    # 32,768 a block's start was rounded (65,664 -> 65,536, 200,064 -> 199,680), so a served prefill rotated its
    # pooled rows up to 512 positions away from their block; it was also a host->device copy a block, which waits
    # for the card (608 waits a 4,096-token chunk on 19 layers)
    position = (torch.full((1,), int(start), dtype=torch.int64, device=pooled.device) if start_pos is None
                else start_pos.view(1))
    return rotate_tail(pooled.unsqueeze(0), position, inv, nope=nope).squeeze(0)


class Compressor(nn.Module):
    """The 1:128 KV tier's state: one key row and one score row per token, pooled at every block boundary."""

    def __init__(self, args: Ernie55Args, blocks: int) -> None:
        super().__init__()
        self.wkv = Linear(args.kv_lora_rank, args.hidden_size)
        self.wgate = Linear(args.kv_lora_rank, args.hidden_size)
        self.norm = Weight(args.kv_lora_rank)
        # one positional embedding per slot of the block: [slot, channel], the block length on the slot axis (§1.3-1)
        self.ape = Weight(blocks, args.kv_lora_rank)


class HcaAttention(nn.Module):
    """Compressed-KV attention: a 128-token window plus one pooled row per completed block, K == V, no ``kv_b_proj``.

    The query is normalized once, on its **down-projected** latent, and reads the stored row with no
    per-head norm (§4(f)-1). The value is the KV row itself, whose last 64 dims are rotated, so the
    output is de-rotated at the query's position before the grouped ``wo_a`` (§3-5).
    """

    def __init__(self, args: Ernie55Args, *, blocks: int) -> None:
        super().__init__()
        heads, kv, hidden = args.num_heads, args.kv_lora_rank, args.hidden_size
        self.heads = heads
        self.kv_lora = kv
        self.nope = kv - args.qk_rope_head_dim
        self.rope_dim = args.qk_rope_head_dim
        self.window = args.hca_sliding_window
        self.block = blocks
        self.groups = args.output_group_count
        self.o_lora = args.output_lora_rank
        # group g of wo_a reads heads g*heads/groups .. and writes o_lora rows; its input width is
        # heads * kv / groups, which equals hidden_size at the release's geometry (8 * 512 = 4096)
        self.group_in = heads * kv // self.groups
        self.eps = args.norm_eps
        self.scale = kv**-0.5
        self.wq_a = Linear(args.q_lora_rank, hidden)
        self.q_norm = Weight(args.q_lora_rank)
        self.wq_b = Linear(heads * kv, args.q_lora_rank)
        self.wkv = Linear(kv, hidden)
        self.kv_norm = Weight(kv)
        self.compressor = Compressor(args, blocks)
        self.gate = Linear(self.groups * self.o_lora, args.q_lora_rank)
        self.wo_a = Weight(self.groups * self.o_lora, self.group_in)
        self.wo_b = Linear(hidden, self.groups * self.o_lora)
        self.sink = Weight(heads)
        self.vha = Weight(heads, heads)

    def _rotate(self, x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """Rotate the trailing ``rope_dim`` dims, leaving ``nope`` untouched."""
        return rotate_tail(x, pos, inv, nope=self.nope, inverse=inverse)

    def compress(self, x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
        """One row per **whole** block inside ``x``, pooled over the block's absolute slots ``p % block``.

        Everything is keyed on the absolute position: a block completes at ``(p+1) % block == 0``, the
        APE slot is ``p % block`` and the row is rotated at the block's start, not at its last token.
        A chunk that begins or ends mid-block pools nothing for that block -- its per-token state lives
        in the ring, which this eager path does not have (``PLAN.md`` W1) -- so a chunk may cover any
        run of complete blocks, not only the first ones.
        """
        tokens, block = x.shape[0], self.block
        start = int(pos[0])
        state_kv, state_score = compressor_state(x, pos, wkv=self.compressor.wkv.weight,
                                                 wgate=self.compressor.wgate.weight,
                                                 ape=self.compressor.ape.weight, block=block)
        first = start + (-start) % block  # the first block boundary at or after this chunk
        rows = []
        for begin in range(first, start + tokens - block + 1, block):
            lo = begin - start
            rows.append(pool_block(state_kv[lo : lo + block], state_score[lo : lo + block],
                                   self.compressor.norm.weight, inv, start=begin, eps=self.eps, nope=self.nope))
        return torch.stack(rows) if rows else torch.zeros(0, self.kv_lora, dtype=x.dtype, device=x.device)

    def forward(
        self, x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, trace: dict | None = None
    ) -> torch.Tensor:
        tokens = x.shape[0]
        heads, kv, block = self.heads, self.kv_lora, self.block
        eps = self.eps

        q_c = rms_norm(self.wq_a(x), self.q_norm.weight, eps)
        # use_qk_norm / qk_norm_type "per_head": a weightless RMSNorm over each head's dims, before RoPE (the DSV4 C128A form)
        q = self._rotate(rms_norm(self.wq_b(q_c).view(tokens, heads, kv), None, eps), pos, inv)

        kv_latent = rms_norm(self.wkv(x), self.kv_norm.weight, eps)
        kv_row = self._rotate(kv_latent, pos, inv)

        # the visible rows are counted from position 0, so this path owns the whole sequence; a chunk
        # taken mid-sequence needs the compressor's state ring (PLAN.md W1) and must not guess here
        if int(pos[0]) != 0 or int(pos[-1]) != tokens - 1:
            raise ValueError(
                "the eager HCA path attends the whole sequence: positions must be 0..T-1 (a chunked "
                "prefill reads the compressor's state ring, PLAN.md W1)"
            )
        compressed = self.compress(x, pos, inv)

        # one softmax over the union of the completed rows and the window; the sink only grows the denominator
        sink = self.sink.weight
        out = torch.empty(tokens, heads, kv, dtype=x.dtype, device=x.device)
        psum = []
        for t in range(tokens):
            visible = (t + 1) // block
            window = kv_row[max(0, t + 1 - self.window) : t + 1]
            keys = torch.cat([compressed[:visible], window]) if visible else window
            scores = (q[t] @ keys.T) * self.scale
            top = torch.maximum(scores.amax(-1), sink)
            weights = torch.exp(scores - top[:, None])
            denominator = weights.sum(-1) + torch.exp(sink - top)
            out[t] = (weights @ keys) / denominator[:, None]
            psum.append(weights.sum(-1) / denominator)

        if trace is not None:
            trace["hca_o"] = out.detach()
        # VHA mixes whole heads, then the output is de-rotated at the QUERY's position (§2.5, §3-5)
        out = torch.einsum("hg,tgd->thd", self.vha.weight, out)
        out = self._rotate(out, pos, inv, inverse=True)
        grouped = self.wo_a.weight.view(self.groups, self.o_lora, self.group_in)
        z = torch.einsum("tgr,gdr->tgd", out.reshape(tokens, self.groups, -1), grouped).reshape(tokens, -1)

        gate = torch.sigmoid(self.gate(q_c))
        if trace is not None:
            trace["attn_q_c"] = q_c.detach()
            trace["hca_q"] = q.detach()
            trace["hca_kv_row"] = kv_row.detach()
            trace["hca_comp"] = compressed.detach()
            trace["hca_psum"] = torch.stack(psum).detach()
            trace["hca_z"] = z.detach()
        return self.wo_b(z * gate)


# A captured decode step's position integers for one HCA geometry (int32, ``STEP_PARAMS`` wide), which the host writes
# once a step and the step's kernels read (kernel/triton/ernie_hca.hca_store / hca_attention_ring).
STEP_PARAMS = 8


def step_params(pos: int, *, ratio: int, ring: int, window: int) -> list[int]:
    """``[pos, completed blocks, the window's first ring slot, its row count, the row's ring slot, its APE slot, 0, 0]``
    for the token at absolute ``pos``: the window is the last ``min(pos + 1, window)`` positions, read from the ring
    oldest first, and the row itself lands at ``pos % ring``."""
    n_win = min(pos + 1, window, ring)
    return [pos, (pos + 1) // ratio, (pos - n_win + 1) % ring, n_win, pos % ring, pos % ratio, 0, 0]


def dsa_step_params(pos: int, *, window: int, topk: int) -> list[int]:
    """The same row for a DSA layer: ``[pos, selected rows, the window's first absolute row, its row count, 0...]`` --
    the indexer keeps at most ``topk`` of the ``pos + 1 - window`` rows older than the window."""
    older = max(pos + 1 - window, 0)
    return [pos, min(older, topk), older, min(pos + 1, window), 0, 0, 0, 0]
