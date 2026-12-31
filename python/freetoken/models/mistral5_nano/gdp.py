"""Mistral 5 Nano GDP (Gated DeltaProduct) mixer op (P2 N2.2).

Weights mirror the vLLM reference key map (``self_attn.wq.weight``, ``wk``, ``wv``,
``wo_gate``, ``w_beta``, ``w_decay``, ``q/k/v_conv1d.weight``, ``A_log``, ``dt_bias``,
``o_norm.weight``, ``o_proj.weight``). Shapes and TP head slicing follow
``gdn_head_partition``; ranks hold their local q/k/v head slices and ``o_proj``
all-reduces at TP > 1.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from freetoken.distributed import DistributedCommunicator, get_tp_info
from freetoken.distributed.split import gdn_head_partition
from freetoken.kernel.causal_conv1d import causal_conv1d_decode, causal_conv1d_varlen, causal_conv1d_verify
from freetoken.kernel.triton.gdp import gdp_chunk_prefill, gdp_recurrent, gdp_verify
from freetoken.layers import BaseOP, GatedRMSNorm, LinearColParallelMerged, LinearRowParallel

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig

# FREETOKEN_GDP_GATHER (default 1; two ranks, FREETOKEN_MISTRAL_FUSED=1): a prompt chunk's ranks swap their heads' outputs,
# a quarter of the bytes of the two partial sums, and each runs the whole output projection: 75 MiB of weights more a card
_GATHER = os.environ.get("FREETOKEN_GDP_GATHER", "1") != "0"
_GATHER_MIN_ROWS = 1024
# FREETOKEN_GDP_PIECE: tokens a prompt chunk's recurrence takes at a time; 0: the whole chunk. A multiple of 64, as the
# positions whose states are kept: the conv rows kept with one are then in its piece
_PIECE = int(os.environ.get("FREETOKEN_GDP_PIECE", "4096")) & ~63


def gdp_pieces(bounds: list, size: int) -> list:
    """The sequences' rows ``bounds`` [start, end) as pieces (first sequence, end, start, end) of about ``size`` rows: whole
    sequences together, or a part of one, cut at multiples of ``size`` from its start."""
    if size <= 0:
        return [(0, len(bounds), bounds[0][0], bounds[-1][1])]
    pieces, i = [], 0
    while i < len(bounds):
        lo, hi = bounds[i]
        cuts = [*range(lo, max(hi - size // 2, lo + 1), size), hi]
        j = i + 1
        while len(cuts) == 2 and j < len(bounds) and bounds[j][1] - lo <= size:
            cuts[1], j = bounds[j][1], j + 1
        pieces += [(i, j, a, b) for a, b in zip(cuts, cuts[1:])]
        i = j
    return pieces


class _ConvWeight2d(BaseOP):
    """Depthwise conv weight stored 2-D ``[channels, kernel]`` (consolidated checkpoint layout)."""

    def __init__(self, channels: int, kernel: int):
        self.weight = torch.empty(channels, kernel)


class Mistral5GDP(BaseOP):
    """Mistral 5 Nano GDP mixer (3 Householder steps, 24 heads x 128/64, width-4 conv)."""

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = ""):
        args = config.mistral5_args
        self.layer_id = layer_id
        self.num_heads = args.gdp_n_qk_heads
        self.num_value_heads = args.gdp_n_v_heads
        self.head_k_dim = args.gdp_qk_head_dim
        self.head_v_dim = args.gdp_v_head_dim
        self.num_householder = args.gdp_num_householder
        self.conv_kernel_size = args.gdp_conv_kernel
        self.rms_norm_eps = args.rms_norm_eps
        self.scale = self.head_k_dim**-0.5
        assert args.gdp_output_gate in ("mamba2", "silu")
        assert self.num_heads == self.num_value_heads  # both currently 24 in Mistral 5 Nano

        _, k_heads, _, v_heads = gdn_head_partition(self.num_heads, self.num_value_heads)
        self.local_k_heads = k_heads
        self.local_v_heads = v_heads
        hidden = args.hidden_size
        self.q_dim = self.num_heads * self.head_k_dim
        self.k_dim = self.num_heads * self.num_householder * self.head_k_dim
        self.v_dim = self.num_heads * self.num_householder * self.head_v_dim
        self.gate_dim = self.num_value_heads * self.head_v_dim
        self.local_q_dim = self.local_k_heads * self.head_k_dim
        self.local_k_dim = self.local_k_heads * self.num_householder * self.head_k_dim
        self.local_v_dim = self.local_v_heads * self.num_householder * self.head_v_dim
        self.local_gate_dim = self.local_v_heads * self.head_v_dim

        self.wq = LinearColParallelMerged(
            hidden, [self.q_dim], False, local_output_sizes=[self.local_q_dim],
            quant_config=config.quant, prefix=f"{prefix}.wq",
        )
        self.wk = LinearColParallelMerged(
            hidden, [self.k_dim], False, local_output_sizes=[self.local_k_dim],
            quant_config=config.quant, prefix=f"{prefix}.wk",
        )
        self.wv = LinearColParallelMerged(
            hidden, [self.v_dim], False, local_output_sizes=[self.local_v_dim],
            quant_config=config.quant, prefix=f"{prefix}.wv",
        )
        self.wo_gate = LinearColParallelMerged(
            hidden, [self.gate_dim], False, local_output_sizes=[self.local_gate_dim],
            quant_config=config.quant, prefix=f"{prefix}.wo_gate",
        )
        self.w_beta = LinearColParallelMerged(
            hidden, [self.num_heads * self.num_householder], False,
            local_output_sizes=[self.local_k_heads * self.num_householder],
            quant_config=config.quant, prefix=f"{prefix}.w_beta",
        )
        self.w_decay = LinearColParallelMerged(
            hidden, [self.num_heads], False, local_output_sizes=[self.local_k_heads],
            quant_config=config.quant, prefix=f"{prefix}.w_decay",
        )
        self.q_conv1d = _ConvWeight2d(self.local_q_dim, self.conv_kernel_size)
        self.k_conv1d = _ConvWeight2d(self.local_k_dim, self.conv_kernel_size)
        self.v_conv1d = _ConvWeight2d(self.local_v_dim, self.conv_kernel_size)
        self.A_log = torch.empty(self.local_k_heads, dtype=torch.float32)
        self.dt_bias = torch.empty(self.local_k_heads, dtype=torch.float32)
        self.o_norm = GatedRMSNorm(
            self.local_gate_dim, eps=self.rms_norm_eps, activation="silu",
            group_size=self.head_v_dim, norm_before_gate=False,
        )
        self.o_proj = LinearRowParallel(
            self.gate_dim, hidden, False, local_input_size=self.local_gate_dim,
            quant_config=config.quant, prefix=f"{prefix}.o_proj",
        )
        self._conv_cache: torch.Tensor | None = None
        self._conv_cache_key: tuple | None = None
        self._merged: torch.Tensor | None = None
        self._merged_cuts: list[int] = []

    _peer_o = None  # the other rank's columns of o_proj, see _GATHER

    _MERGED = ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta")

    def prepare_fused(self) -> None:
        """One [q | k | v | gate | decay | beta, hidden] weight for the decode GEMV; the six layers become views of it."""
        layers = [getattr(self, n) for n in self._MERGED]
        from freetoken.kernel.triton.mistral5_fused import merge_rows

        sizes = [l.weight.shape[0] for l in layers]
        self._merged = merge_rows(layers)
        self._merged_cuts = [sum(sizes[:3]), *sizes[3:]]
        if _GATHER and get_tp_info().size == 2:
            self._peer_o = self._peer_columns()  # in host memory until place_peer
        self.A_log = self.A_log.float()
        self.dt_bias = self.dt_bias.float()
        self._conv_weight()

    def _peer_columns(self):
        """The other rank's o_proj weight, as this rank's is held, in host memory. Collective."""
        from freetoken.kernel.triton.mistral5_fused import Int8Rows

        w, rank, comm = self.o_proj.weight, get_tp_info().rank, self.o_proj._comm
        cut = self.local_gate_dim if rank == 0 else self.gate_dim - self.local_gate_dim  # rank 0's columns come first
        whole = torch.zeros(w.shape[0], self.gate_dim, dtype=torch.bfloat16, device=w.device)  # holds int8 values exactly
        whole[:, :cut].copy_(w) if rank == 0 else whole[:, cut:].copy_(w)
        whole = comm.all_reduce(whole)
        peer = (whole[:, cut:] if rank == 0 else whole[:, :cut]).to(w.dtype).contiguous().cpu()
        if w.dtype is not torch.int8:
            return peer
        scales = torch.zeros(2, w.shape[0], dtype=torch.float32, device=w.device)
        scales[rank].copy_(self.o_proj.weight_scale.view(-1))
        return Int8Rows(peer, comm.all_reduce(scales)[1 - rank].cpu())

    def place_peer(self) -> None:
        """The other rank's columns to VRAM, once every layer has its own and the temporaries are freed: placed one by one
        among them, 80 MiB of weights kept 600 MiB of the allocator's segments."""
        from freetoken.kernel.triton.mistral5_fused import Int8Rows

        peer, device = self._peer_o, self.o_proj.weight.device
        if isinstance(peer, Int8Rows):
            self._peer_o = Int8Rows(peer.q.to(device), peer.scale.to(device))
        elif peer is not None:
            self._peer_o = peer.to(device)

    def finish(self, mine: torch.Tensor, theirs: torch.Tensor) -> torch.Tensor:
        """The mixer's output from both ranks' heads: the same bits on both."""
        from freetoken.kernel.triton.mistral5_fused import as_bf16, weight_of

        halves = [(mine, weight_of(self.o_proj)), (theirs, self._peer_o)][:: 1 if get_tp_info().rank == 0 else -1]
        return F.linear(torch.cat([x for x, _ in halves], 1), torch.cat([as_bf16(w) for _, w in halves], 1))

    def _conv_weight(self) -> torch.Tensor:
        key = (
            self.q_conv1d.weight.data_ptr(),
            self.k_conv1d.weight.data_ptr(),
            self.v_conv1d.weight.data_ptr(),
            self.q_conv1d.weight.dtype,
            self.q_conv1d.weight.device,
        )
        if self._conv_cache is None or self._conv_cache_key != key:
            self._conv_cache = torch.cat(
                [self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight], dim=0
            ).contiguous()
            self._conv_cache_key = key
        return self._conv_cache

    def _log_decay(self, decay_logits: torch.Tensor) -> torch.Tensor:
        x = decay_logits.float() + self.dt_bias.float()
        softplus = torch.where(x <= 20.0, torch.log1p(torch.exp(x.clamp(max=20.0))), x)
        return -torch.exp(self.A_log.float()) * softplus

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        state_source: torch.Tensor,
        conv_state_source: torch.Tensor,
        indices: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        has_initial_state: torch.Tensor | None = None,
        is_prefill: bool | None = None,
        is_verify: bool = False,
        rows_per_req: int = 1,
        verify_scratch=None,
        verify_li: int = 0,
        snap_state: torch.Tensor | None = None,
        snap_dst: torch.Tensor | None = None,
        snap_pos: torch.Tensor | None = None,
        track_conv: torch.Tensor | None = None,
        track_conv_dst: torch.Tensor | None = None,
        track_conv_src: torch.Tensor | None = None,
        seq_bounds: list | None = None,
        snap_tokens: list | None = None,
        copy=None,
    ) -> torch.Tensor:
        total = hidden_states.shape[0]
        if is_prefill is None:
            is_prefill = total > int(indices.numel())
        fused = False
        if self._merged is not None and is_prefill and seq_bounds is not None:
            return self._prefill_fused(
                hidden_states, state_source, conv_state_source, indices.to(torch.int32), cu_seqlens, has_initial_state,
                seq_bounds, snap_tokens or [], snap_state, track_conv, track_conv_dst, track_conv_src)
        if self._merged is not None and not is_prefill:
            from freetoken.kernel.triton.mistral5_fused import gdp_step, gemv_rows, gemv_rows_ok

            fused = gemv_rows_ok(hidden_states, self._merged)
        if fused:
            raw, gate, decay_logits, beta_logits = torch.split(
                gemv_rows(hidden_states, self._merged, copy=copy), self._merged_cuts, dim=-1)
            if not is_verify:
                idx = indices.to(torch.int32)
                mixed = causal_conv1d_decode(raw.contiguous(), conv_state_source, self._conv_weight(), idx)
                y = gdp_step(
                    mixed, gate, decay_logits, beta_logits, state_source, idx, self.A_log, self.dt_bias,
                    self.o_norm.weight, num_householder=self.num_householder, scale=self.scale, eps=self.o_norm.eps,
                )
                return self._project_out(y)
        else:
            q_raw = self.wq.forward(hidden_states)
            k_raw = self.wk.forward(hidden_states)
            v_raw = self.wv.forward(hidden_states)
            gate = self.wo_gate.forward(hidden_states)
            decay_logits = self.w_decay.forward(hidden_states)
            beta_logits = self.w_beta.forward(hidden_states)
            raw = torch.cat([q_raw, k_raw, v_raw], dim=-1)
        if is_prefill:
            assert cu_seqlens is not None
            x = raw.transpose(0, 1).contiguous()
            if has_initial_state is None:
                has_initial_state = torch.zeros(indices.numel(), dtype=torch.bool, device=x.device)
            out = causal_conv1d_varlen(
                x, self._conv_weight(), conv_state_source,
                cu_seqlens.to(torch.int32), indices.to(torch.int32),
                has_initial_state.to(torch.bool),
            )
            mixed = out.transpose(0, 1).contiguous()
            if track_conv is not None:
                assert track_conv_dst is not None and track_conv_src is not None
                conv_win = raw[track_conv_src.to(torch.long)].transpose(-1, -2).contiguous()
                track_conv.index_copy_(
                    0,
                    track_conv_dst.to(device=track_conv.device, dtype=torch.long),
                    conv_win.to(track_conv.dtype),
                )
        elif is_verify:
            assert verify_scratch is not None and rows_per_req > 1 and total % rows_per_req == 0
            bs = total // rows_per_req
            x = raw.reshape(bs, rows_per_req, -1).transpose(1, 2)
            out = causal_conv1d_verify(
                x, conv_state_source, self._conv_weight(), indices.to(torch.int32),
                verify_scratch.conv_window[verify_li],
            )
            mixed = out.transpose(1, 2).reshape(total, -1)
            if fused:
                from freetoken.kernel.triton.mistral5_fused import gdp_verify_step

                return self._project_out(gdp_verify_step(
                    mixed, gate, decay_logits, beta_logits, state_source, indices.to(torch.int32).contiguous(),
                    verify_scratch.input_stash(verify_li), self.A_log, self.dt_bias, self.o_norm.weight,
                    num_householder=self.num_householder, scale=self.scale, eps=self.o_norm.eps,
                    rows_per_req=rows_per_req,
                ))
        else:
            mixed = causal_conv1d_decode(
                raw, conv_state_source, self._conv_weight(), indices.to(torch.int32)
            )

        q, k, v = torch.split(mixed, [self.local_q_dim, self.local_k_dim, self.local_v_dim], dim=-1)
        q = q.view(total, self.local_k_heads, self.head_k_dim)
        k = k.view(total, self.local_k_heads, self.num_householder, self.head_k_dim)
        v = v.view(total, self.local_v_heads, self.num_householder, self.head_v_dim)
        g = self._log_decay(decay_logits)
        beta = torch.sigmoid(beta_logits.float()).view(total, self.local_k_heads, self.num_householder)

        if is_prefill:
            core = gdp_chunk_prefill(
                q, k, v, g, beta, state_source, indices, cu_seqlens,
                scale=self.scale,
                snap_state=snap_state,
                snap_dst=snap_dst,
                snap_pos=snap_pos,
            )
        elif is_verify:
            core = gdp_verify(
                q, k, v, g, beta, state_source, indices.to(torch.int32).contiguous(),
                verify_scratch.input_stash(verify_li),
                scale=self.scale, rows_per_req=rows_per_req,
            )
        else:
            core = gdp_recurrent(
                q, k, v, g, beta, state_source, indices, scale=self.scale
            )
        core = core.reshape(total, self.local_gate_dim)
        normed = self.o_norm.forward(core, gate.contiguous() if fused else gate)
        return self._project_out(normed) if fused else self.o_proj.forward(normed)

    def _prefill_fused(self, x, state, conv_state, indices, cu_seqlens, has_initial_state, bounds, snap_tokens,
                       snap_state, track_conv, track_dst, track_conv_src) -> torch.Tensor:
        """FREETOKEN_MISTRAL_FUSED prefill, a few thousand tokens at a time: the states carry from one piece to the next, the
        buffers do not grow with the chunk. The sequence bounds and the snapshot positions come from the host. With
        ``o_proj.defer_all_reduce``: the partial sum, or this rank's heads [total, local_gate_dim] (_GATHER)."""
        from freetoken.kernel.triton.mistral5_fused import as_bf16

        pieces, heads, weight = gdp_pieces(bounds, _PIECE), None, as_bf16(self._merged)
        if has_initial_state is None:
            has_initial_state = torch.zeros(indices.numel(), dtype=torch.bool, device=x.device)
        for first, end, lo, hi in pieces:
            skip = lo - bounds[first][0]  # tokens of a cut sequence read by the pieces before
            snaps = [(row, seq - first, n - skip) for row, (seq, n) in enumerate(snap_tokens)
                     if first <= seq < end and (end - first > 1 or 0 < n - skip <= hi - lo)]
            track = {}
            if snaps and track_conv is not None:
                rows = slice(snaps[0][0], snaps[-1][0] + 1)
                track = dict(snap_state=snap_state, track_conv=track_conv, track_dst=track_dst[rows],
                             track_conv_src=track_conv_src[rows] - lo)
            if len(pieces) == 1:
                lens = cu_seqlens
            elif end - first > 1:
                lens = cu_seqlens[first:end + 1] - lo
            else:
                lens = torch.zeros(2, dtype=torch.int32, device=x.device)
                lens[1:].fill_(hi - lo)
            part = self._prefill_piece(
                x[lo:hi], weight, state, conv_state, indices[first:end], lens,
                has_initial_state[first:end] if skip == 0 else torch.ones(1, dtype=torch.bool, device=x.device),
                [(max(a, lo) - lo, min(b, hi) - lo) for a, b in bounds[first:end]], [(seq, n) for _, seq, n in snaps], **track)
            if len(pieces) == 1:
                heads = part
                break
            if heads is None:
                heads = torch.empty((x.shape[0], part.shape[1]), dtype=part.dtype, device=part.device)
            heads[lo:hi] = part
        return self._output(heads)

    def _prefill_piece(self, x, weight, state, conv_state, indices, cu_seqlens, has_initial_state, bounds, snap_tokens,
                       snap_state=None, track_conv=None, track_dst=None, track_conv_src=None) -> torch.Tensor:
        """One projection, the token-major conv, the recurrence with read-ahead -> the normed heads."""
        from freetoken.kernel.triton.causal_conv1d_triton import causal_conv1d_varlen_rows
        from freetoken.kernel.triton.mistral5_prefill import gdp_prefill

        total = x.shape[0]
        raw, gate, decay_logits, beta_logits = torch.split(
            F.linear(x, weight), self._merged_cuts, dim=-1)
        if track_conv is not None:
            window = raw[track_conv_src.to(torch.long)].transpose(-1, -2).contiguous()
            track_conv.index_copy_(0, track_dst.to(device=track_conv.device, dtype=torch.long),
                                   window.to(track_conv.dtype))
        mixed = causal_conv1d_varlen_rows(
            raw, self._conv_weight(), conv_state, cu_seqlens.to(torch.int32), indices, has_initial_state.to(torch.bool),
            torch.empty(raw.shape, dtype=raw.dtype, device=raw.device),
            max_seq_len=max(hi - lo for lo, hi in bounds), batch=len(bounds))
        core = gdp_prefill(
            mixed, self._log_decay(decay_logits).contiguous(), torch.sigmoid(beta_logits.float()).contiguous(), state,
            indices, bounds, scale=self.scale, snaps=snap_tokens, snap_state=snap_state, snap_dst=track_dst)
        return self.o_norm.forward(core.reshape(total, self.local_gate_dim), gate.contiguous())

    def _output(self, heads: torch.Tensor) -> torch.Tensor:
        """A prompt's output projection: from both ranks' heads where they are swapped, else this rank's share reduced."""
        total, comm = heads.shape[0], DistributedCommunicator()  # the layer's own ParallelGroup has no exchange
        if self._peer_o is None or total < _GATHER_MIN_ROWS or not comm.can_exchange():
            return self.o_proj.forward(heads)
        if self.o_proj.defer_all_reduce:  # the caller swaps the heads and calls ``finish``
            return heads
        theirs = torch.empty((total, self._peer_o.shape[1]), dtype=heads.dtype, device=heads.device)
        comm.exchange(heads, theirs)
        return self.finish(heads, theirs)

    def _project_out(self, y: torch.Tensor) -> torch.Tensor:
        from freetoken.kernel.triton.mistral5_fused import gemv_rows, weight_of

        out = gemv_rows(y, weight_of(self.o_proj))
        return self.o_proj._comm.all_reduce(out) if self.o_proj._tp_size > 1 else out


__all__ = ["Mistral5GDP"]
