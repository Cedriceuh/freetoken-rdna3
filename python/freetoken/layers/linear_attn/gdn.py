from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from freetoken.core import get_global_ctx
from freetoken.kernel import gdn_delta
from freetoken.kernel.causal_conv1d import causal_conv1d_decode, causal_conv1d_varlen, causal_conv1d_verify
from freetoken.distributed import get_tp_info
from freetoken.distributed.split import gdn_head_partition
from freetoken.layers import BaseOP, GatedRMSNorm, LinearColParallelMerged, LinearRowParallel
from freetoken.layers.quantization import QuantConfig
from freetoken.moe import prefill_hooks
from freetoken.spec_decode import SPEC_M, RollbackTarget, block_contiguous, register, register_commit, rows_of


def gdn_prefill_chunk_fla(
    q: torch.Tensor,        # [1, total, num_k_heads, head_k_dim] bf16 (NOT GQA-expanded)
    k: torch.Tensor,        # [1, total, num_k_heads, head_k_dim] bf16
    v: torch.Tensor,        # [1, total, num_v_heads, head_v_dim] bf16
    g: torch.Tensor,        # [1, total, num_v_heads] log-decay (<=0), fp32
    beta: torch.Tensor,     # [1, total, num_v_heads] fp32
    *,
    state_source: torch.Tensor,  # [num_slots, num_v_heads, head_k_dim, head_v_dim] fp32 (in place)
    indices: torch.Tensor,       # [num_seqs] slot id per sequence
    cu_seqlens: torch.Tensor,    # [num_seqs+1] int64
    scale: float,
    return_h: bool = False,
    prepared: bool = False,
) -> torch.Tensor:
    """Chunked gated-delta-rule prefill (the vendored fla kernel): GQA and the q/k l2norm in-kernel, each sequence's
    state read from and written back to ``state_source[indices]`` in place (fresh sequences pre-zeroed by the caller).
    Returns ``o [total, num_v_heads, head_v_dim]``; with ``return_h`` also the per-chunk states
    ``h [1, NT_total, num_v_heads, head_v_dim, head_k_dim]`` (``h[0, boh_i + c]``: the state after ``c * 64`` tokens of
    sequence ``i``, ``[V, K]``), which the hybrid-radix track snapshots read. ``prepared``: q and k are l2-normalized and g is
    summed over its 64-token chunks already (kernel/triton/gdn_prompt.py)."""
    if prepared:
        from freetoken.kernel.fla.chunk import CHUNK_SIZE, chunk_gated_delta_rule_fwd
        from freetoken.kernel.fla.index import prepare_chunk_indices

        starts = cu_seqlens.to(torch.int64)
        _, o, _, _, h, _ = chunk_gated_delta_rule_fwd(
            q, k, v, g, beta, scale, state_source, indices.to(torch.int32), starts, prepare_chunk_indices(starts, CHUNK_SIZE),
            g_summed=True)
        o = o.to(q.dtype)
        return (o[0], h) if return_h else o[0]
    from freetoken.kernel.fla import chunk_gated_delta_rule

    o, _, h = chunk_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=beta, scale=scale,
        initial_state=state_source, initial_state_indices=indices.to(torch.int32),
        cu_seqlens=cu_seqlens.to(torch.int64), head_first=False,
        use_qk_l2norm_in_kernel=True,
    )
    if return_h:
        return o[0], h
    return o[0]


def gdn_decode_fla(
    q: torch.Tensor,        # [1, B, num_k_heads, head_k_dim] bf16 (NOT GQA-expanded)
    k: torch.Tensor,        # [1, B, num_k_heads, head_k_dim] bf16
    v: torch.Tensor,        # [1, B, num_v_heads, head_v_dim] bf16
    a: torch.Tensor,        # [B, num_v_heads] raw
    b: torch.Tensor,        # [B, num_v_heads] raw
    *,
    A_log: torch.Tensor,        # [num_v_heads]
    dt_bias: torch.Tensor,      # [num_v_heads]
    state_source: torch.Tensor,  # [num_slots, num_v_heads, head_k_dim, head_v_dim] fp32 (in place)
    indices: torch.Tensor,      # [B] int32 slot id per request
    cu_seqlens: torch.Tensor,   # [B+1] query indptr from FLAMetadata
    scale: float,
    intermediate_states: torch.Tensor | None = None,  # [B, steps, num_v_heads, head_v_dim, head_k_dim]: state after each step < steps
    intermediate_indices: torch.Tensor | None = None,  # [B] int32 row of each request in intermediate_states
) -> torch.Tensor:
    """Fused sigmoid-gating gated-delta-rule decode (the vendored fla kernel): gating, in-kernel l2norm, recurrent
    update and the state read / write by index in one kernel. Returns ``[B, num_v, V]``."""
    from freetoken.kernel.fla import fused_sigmoid_gating_delta_rule_update

    o = fused_sigmoid_gating_delta_rule_update(
        A_log=A_log, a=a, dt_bias=dt_bias,  # already fp32 (stored fp32)
        softplus_beta=1.0, softplus_threshold=20.0,
        q=q, k=k, v=v, b=b,
        initial_state_source=state_source,
        initial_state_indices=indices,  # already int32 (built int32 in the scheduler)
        scale=scale, use_qk_l2norm_in_kernel=True, cu_seqlens=cu_seqlens,
        intermediate_states_buffer=intermediate_states, intermediate_state_indices=intermediate_indices,
    )
    # o = [NK, *v.shape] squeezed to [1, B, num_v, V]: o[0] keeps every row (o[0, 0] would drop B > 1)
    return o[0]


# FREETOKEN_FEWER_COPIES (default 1 on ROCm, 0 elsewhere, see models/qwen4_exp/attention.py): the gated norm reads z in
# place
_FEWER_COPIES = os.environ.get("FREETOKEN_FEWER_COPIES", "1" if torch.version.hip is not None else "0") == "1"
# FREETOKEN_GDN_PREFILL_BLOCK (default 4096, 0 = off): a prefill's delta rule runs this many tokens of a request at a
# time, the recurrent state chained through its pool slot: the same bits (the kernels work per 64-token chunk, the
# state in fp32), a quarter of the temporaries at a 16k-token chunk (~0.8 GiB less on a 7900 XT)
_GDN_PREFILL_BLOCK = int(os.environ.get("FREETOKEN_GDN_PREFILL_BLOCK", "4096"))
# FREETOKEN_GDN_CONV_ROWS (default 1): the prefill conv reads the projection's q / k / v columns in place and writes
# each group token-major into its own buffer (kernel/triton/causal_conv1d_triton.causal_conv1d_varlen_rows): the same
# kernel and taps, so the same values, without the channel-major transpose of the input and the strided copies of every
# 4096-token block's q / k / v (~0.2 s of each 16k-token chunk on NVFP4 xtx-xt-4x262k). Triton conv path only.
_CONV_ROWS = os.environ.get("FREETOKEN_GDN_CONV_ROWS", "1") != "0"
# FREETOKEN_GDN_AR_OVERLAP (default 1): at TP>1, a one-request prefill chunk of whole FREETOKEN_GDN_PREFILL_BLOCK
# blocks runs the gated norm and the output projection of each block as its delta rule finishes, and starts that
# block's all-reduce while the next block's delta rule runs. The same per-row arithmetic (the norm with the whole
# chunk's rows per program; the projection only where a check at first use finds hipBLASLt's rows of a block equal to
# those of the whole call, on every rank)
_AR_OVERLAP = os.environ.get("FREETOKEN_GDN_AR_OVERLAP", "1") == "1"
_SPLIT_OK: dict = {}  # (rows, out, in) -> whether F.linear's rows by blocks equal the whole call's
# the check runs a bf16 F.linear: what these methods run at a prefill's row counts (int8: dequantize, then F.linear)
_CHECKED_METHODS = ("UnquantizedLinearMethod", "Int8WeightOnlyLinearMethod")
assert _GDN_PREFILL_BLOCK % 64 == 0, "FREETOKEN_GDN_PREFILL_BLOCK must be a multiple of the 64-token chunk"
# FREETOKEN_GDN_PROMPT (default 0): a prompt's conv with the q / k norms, and its gates with their sum over each 64-token
# chunk, in two launches (kernel/triton/gdn_prompt.py) instead of ~15 a layer: under ~800 tokens a read waits for the
# launches. The conv's products are summed in fp32, before rounded to bf16 one by one
_GDN_PROMPT = os.environ.get("FREETOKEN_GDN_PROMPT", "0") == "1"
# FREETOKEN_GDN_WMMA (default 0, with FREETOKEN_GDN_PROMPT): the delta rule itself in one launch on gfx11's matrix cores
# (kernel/gdn_delta.py), all requests at once: no FREETOKEN_GDN_PREFILL_BLOCK, no temporaries of its own
# [(recurrent [layers, states, ...], conv [layers, m-1, reqs, ...])] once allocated. The recurrent states are flat: a
# step of m rows keeps request b's state after its row j at b * (m - 1) + j, so the buffer holds the most states a
# step keeps (two requests x 3 with SPEC_BS_DEEP=2, four x 1 past it: 6) instead of requests x (SPEC_M - 1) (12)
_SPEC_BUFS: list = []
_SPEC_ROWS: list = []


def _spec_buffers(pool, reqs: int, m: int, device):
    """spec_decode buffers shared by every GDN layer (one slice each): the recurrent kernel's per-step states and the
    conv state after each row but the last; one rollback target per pool tensor covers all the layers."""
    states = reqs * (m - 1)
    if not _SPEC_BUFS or _SPEC_BUFS[0][0].shape[1] < states or _SPEC_BUFS[0][1].shape[2] < reqs:
        assert not torch.cuda.is_current_stream_capturing(), "spec buffers must exist before the capture"
        if _SPEC_BUFS:  # never smaller: the graphs captured so far address the old sizes
            states, reqs = max(states, _SPEC_BUFS[0][0].shape[1]), max(reqs, _SPEC_BUFS[0][1].shape[2])
        rec, conv = pool.recurrent_states, pool.conv_states  # [layers, slots, ...]
        inter = rec.new_empty((rec.shape[0], states, *rec.shape[2:]))
        snaps = conv.new_empty((conv.shape[0], SPEC_M - 1, reqs, *conv.shape[2:]))
        _SPEC_BUFS[:] = [(inter, snaps)]
        _SPEC_ROWS[:] = [torch.arange(max(reqs, states), dtype=torch.int32, device=device)]
        pad = pool.padding_slot
        inner_r, inner_c = math.prod(rec.shape[2:]), math.prod(conv.shape[2:])
        # the recurrent copy's request stride follows the step's rows: (m - 1) states a request
        copy_r = ((lambda rows: (inter, inter.stride(0), (rows - 1) * inter.stride(1), inter.stride(1), 0,
                                 rec.stride(0), rec.stride(1), rec.shape[0], inner_r))
                  if block_contiguous(rec, 2) and block_contiguous(inter, 2) else None)
        copy_c = ((snaps, snaps.stride(0), snaps.stride(2), snaps.stride(1), 0, conv.stride(0), conv.stride(1),
                   conv.shape[0], inner_c) if block_contiguous(conv, 2) and block_contiguous(snaps, 3) else None)
        register("gdn.recurrent", RollbackTarget(rec, lambda step, b, rows: inter[:, b * (rows - 1) + step], dim=1,
                                                 padding_slot=pad, copy=copy_r, by_rows=True))
        register("gdn.conv", RollbackTarget(conv, lambda step, b: snaps[:, step, b], dim=1, padding_slot=pad,
                                            copy=copy_c))
    return _SPEC_BUFS[0]


class _DepthwiseConv1d(BaseOP):
    """Holds the depthwise conv weight ``[conv_dim, 1, K]`` (key ``conv1d.weight``)."""

    def __init__(self, conv_dim: int, kernel: int):
        self.weight = torch.empty(conv_dim, 1, kernel)


class GatedDeltaNet(BaseOP):
    """GatedDeltaNet op using the vendored flash-linear-attention triton kernels
    (``freetoken.kernel.fla``) for the recurrence and a per-request
    recurrent + conv state held in ``ctx.linear_state_pool`` (keyed by ``Req.table_idx``).

    Parameter names match HF (``in_proj_qkv``/``in_proj_z``/``in_proj_b``/``in_proj_a``/
    ``conv1d``/``A_log``/``dt_bias``/``norm``/``out_proj``). Handles prefill (incl. chunked
    continuation) and single-token decode; state is fresh when ``req.cached_len == 0``.

    ``output_gate`` is the gate activation name from ``LinearGatedDeltaGroupConfig``
    ("sigmoid" for Qwen3.8-Flash-Next).
    """

    def __init__(
        self, hidden_size, num_k_heads, num_v_heads, head_k_dim, head_v_dim,
        conv_kernel_size, rms_norm_eps, layer_id, output_gate: str = "silu",
        *, quant_config: QuantConfig | None = None, prefix: str = "", out_heads_tiled: bool = False,
    ):
        self.layer_id = layer_id
        self._out_heads_tiled = out_heads_tiled
        # The fla chunk/decode kernels read+write the recurrent state and the per-chunk h as
        # [V, K] while the LinearStatePool declares it [K, V]; these coincide (and the
        # hybrid-radix snapshot scatter h[h_row]->slot is a plain copy) only when the two head
        # dims are equal. Qwen3.5/3.6/3.8 satisfy this (128/128); guard any future config.
        assert head_k_dim == head_v_dim, (
            f"GatedDeltaNet requires head_k_dim == head_v_dim, got {head_k_dim} != {head_v_dim}"
        )
        # Head counts and every width derived from them are RANK-LOCAL, divided the way
        # LinearStatePool._linear_local_dims divides them (gdn_head_partition: even, or the uneven
        # FREETOKEN_TP_SPLIT), so the conv/recurrent state slots and this module's tensors agree;
        # full widths here would slice the next rank's heads out of the GEMM.
        tp_size = get_tp_info().size
        _, self.num_k_heads, _, self.num_v_heads = gdn_head_partition(num_k_heads, num_v_heads)
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = self.num_k_heads * head_k_dim
        self.value_dim = self.num_v_heads * head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = conv_kernel_size
        full_value_dim = num_v_heads * head_v_dim
        full_conv_dim = 2 * num_k_heads * head_k_dim + full_value_dim
        # The fused projections get this rank's segments explicitly. Evenly split, they must be the
        # quotient LinearColParallelMerged would have computed (it is not when only one head count
        # replicates); uneven, the ranks' segments add up to the full widths by construction.
        even = self.num_k_heads * tp_size == num_k_heads or tp_size > num_k_heads
        assert not even or self.conv_dim * tp_size == full_conv_dim, (
            f"local conv_dim {self.conv_dim} does not tile {full_conv_dim} at tp_size={tp_size}: "
            f"k heads {num_k_heads} -> {self.num_k_heads}, v heads {num_v_heads} -> {self.num_v_heads}"
        )
        # quantized checkpoints quantize qkv|z but not b|a, so the fusion splits into a qkvz GEMM and a ba GEMM with their own schemes (matches sglang / vLLM)
        self._split_in_proj = (
            quant_config is not None and quant_config.scheme_for(f"{prefix}.in_proj_qkvz") is not None
        )

        # b|a are one column per v head, so they shard with the v heads like everything else.
        self._in_proj_split = [self.conv_dim, self.value_dim, self.num_v_heads, self.num_v_heads]
        if self._split_in_proj:
            if tp_size > 1:
                # the quantized in_proj scales do not follow a head split; refuse rather than build a wrong layer
                raise NotImplementedError(f"GDN quantized in_proj is not implemented at tp_size={tp_size}")
            self.in_proj_qkvz = LinearColParallelMerged(
                hidden_size, [self.conv_dim, self.value_dim], has_bias=False,
                quant_config=quant_config, prefix=f"{prefix}.in_proj_qkvz",
            )
            self.in_proj_ba = LinearColParallelMerged(
                hidden_size, [num_v_heads, num_v_heads], has_bias=False,
                quant_config=quant_config, prefix=f"{prefix}.in_proj_ba",
            )
        else:
            # Fused input projection (one GEMM instead of four): qkv | z | b | a, declared with the
            # FULL widths -- the layer shards them itself.
            self.in_proj = LinearColParallelMerged(
                hidden_size, [full_conv_dim, full_value_dim, num_v_heads, num_v_heads], has_bias=False,
                local_output_sizes=self._in_proj_split, quant_config=quant_config, prefix=f"{prefix}.in_proj",
            )
            assert sum(self._in_proj_split) == self.in_proj.local_output_size, (
                f"declared split {self._in_proj_split} does not tile the local GEMM width "
                f"{self.in_proj.local_output_size} at tp_size={tp_size}"
            )
        self.conv1d = _DepthwiseConv1d(self.conv_dim, conv_kernel_size)
        # Recurrence-gating params kept in fp32 (exp/softplus is precision-sensitive,
        # and the fla kernel reads them as fp32) -- matches HF/sglang, and avoids a
        # per-call .float() upcast in the decode wrapper. The weight loader exempts
        # *.A_log / *.dt_bias from the model-dtype downcast. One entry per v head -> rank-local.
        self.dt_bias = torch.empty(self.num_v_heads, dtype=torch.float32)
        self.A_log = torch.empty(self.num_v_heads, dtype=torch.float32)
        self.norm = GatedRMSNorm(head_v_dim, eps=rms_norm_eps, activation=output_gate)
        # Column-sharded v heads leave each rank a partial sum: row-parallel over the FULL value_dim,
        # all-reduced at TP>1 (a plain linear at TP=1).
        self.out_proj = LinearRowParallel(
            full_value_dim, hidden_size, has_bias=False, local_input_size=self.value_dim,
            quant_config=quant_config, prefix=f"{prefix}.out_proj",
        )

    def _gate_params(self, a: torch.Tensor, b: torch.Tensor):
        beta = b.sigmoid()
        g = -self.A_log.exp() * F.softplus(a.float() + self.dt_bias)
        return g, beta

    def _conv_weight(self) -> torch.Tensor:
        return self.conv1d.weight.squeeze(1)  # [conv_dim, kernel] for the fused kernel

    def _conv_prefill(self, conv_in, pool, cu_seqlens, cache_indices, has_initial_state) -> torch.Tensor:
        """Varlen causal conv (fused sgl_kernel) with silu; reads/updates each request's
        conv state in place by ``cache_indices`` slot. ``conv_in`` [total, conv_dim].
        ``cu_seqlens`` / ``cache_indices`` / ``has_initial_state`` come from FLAMetadata."""
        li = pool.local_index(self.layer_id)
        x = conv_in.transpose(0, 1).contiguous()  # [conv_dim, total]
        out = causal_conv1d_varlen(x, self._conv_weight(), pool.conv_states[li],
                                   cu_seqlens, cache_indices, has_initial_state)
        return out.transpose(0, 1)  # [total, conv_dim]

    def _conv_prefill_rows(self, conv_in, pool, cu_seqlens, cache_indices, has_initial_state, seq_bounds=None):
        """``_conv_prefill`` split into q / k / v, each [total, dim] contiguous (FREETOKEN_GDN_CONV_ROWS)."""
        from freetoken.kernel.triton.causal_conv1d_triton import causal_conv1d_varlen_rows

        li = pool.local_index(self.layer_id)
        weight, states = self._conv_weight(), pool.conv_states[li]
        total = conv_in.shape[0]
        # the longest request from the host bounds (cu_seqlens is their device copy): a .item() here was a host sync in
        # every GDN layer of a prefill, 36 a forward
        max_len = (max(b - a for a, b in seq_bounds) if seq_bounds
                   else int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item()))
        outs, start = [], 0
        for dim in (self.key_dim, self.key_dim, self.value_dim):
            out = torch.empty((total, dim), dtype=conv_in.dtype, device=conv_in.device)
            causal_conv1d_varlen_rows(conv_in[:, start:start + dim], weight[start:start + dim],
                                      states[:, start:start + dim], cu_seqlens, cache_indices, has_initial_state, out,
                                      max_seq_len=max_len)
            outs.append(out)
            start += dim
        return outs

    def _prompt_front(self, conv_in, a, b, pool, li: int, fla):
        """FREETOKEN_GDN_PROMPT: (q, k, v, g, beta) as the delta rule reads them (``prepared``), or None."""
        d, weight, states = self.head_k_dim, self._conv_weight(), pool.conv_states[li]
        if not (_GDN_PROMPT and fla.seq_bounds is not None and fla.has_initial_state is not None and d == self.head_v_dim
                and d & (d - 1) == 0 and conv_in.dtype is torch.bfloat16 and states.stride(2) == 1 and weight.stride(1) == 1
                and states.shape[2] == weight.shape[1] - 1 and a.stride() == b.stride()):
            return None
        from freetoken.kernel.triton import gdn_prompt

        longest = max(y - x for x, y in fla.seq_bounds)
        q, k, v = gdn_prompt.conv_qkv(conv_in, weight, states, fla.cu_seqlens, fla.cache_indices, fla.has_initial_state,
                                      longest, self.num_k_heads, self.num_v_heads, d)
        g, beta = gdn_prompt.gates(a, b, self.A_log, self.dt_bias, fla.cu_seqlens, _chunk_table(fla, a.device))
        return q, k, v, g, beta

    def _conv_decode(self, conv_in: torch.Tensor, table_idx: torch.Tensor, pool) -> torch.Tensor:
        """Single-token causal conv update (fused sgl_kernel) by ``table_idx`` slot;
        updates conv state in place, no host loop -> CUDA-graph capturable.
        ``conv_in`` [B, conv_dim] -> silu(conv) [B, conv_dim]."""
        li = pool.local_index(self.layer_id)
        return causal_conv1d_decode(conv_in, pool.conv_states[li], self._conv_weight(), table_idx)

    def _spec_conv_decode(self, conv_in: torch.Tensor, slots: torch.Tensor, pool, li: int, m: int):
        """``m`` rows per request: one conv launch over the rows, the conv state after every row but the last saved,
        and the recurrent kernel's per-step buffer. Returns ``(mixed [B*m, conv_dim], intermediate [reqs, m-1, HV, V,
        K])``. Buffers are sized by the decode forwards with several rows that run eagerly before any capture
        (engine/graph.py sizing_shapes)."""
        reqs = conv_in.shape[0] // m
        conv = pool.conv_states[li]
        inter_all, conv_all = _spec_buffers(pool, reqs, m, conv_in.device)
        # this step's view of the flat states: [reqs, m - 1, ...] (the kernel keeps the steps below its second dim)
        self._spec_inter = inter_all[li, : reqs * (m - 1)].view(reqs, m - 1, *inter_all.shape[2:])
        self._spec_conv = conv_all[li]
        self._spec_rows = _SPEC_ROWS[0]
        from freetoken.kernel.triton.causal_conv1d_triton import causal_conv1d_decode_rows

        # one launch for the m rows, the state after each row but the last written into the rollback snapshots
        mixed = causal_conv1d_decode_rows(conv_in.view(reqs, m, -1), conv, self._conv_weight(), slots,
                                          snapshots=self._spec_conv[:, :reqs])
        return mixed.view(reqs * m, -1), self._spec_inter

    def _conv_verify(self, conv_in: torch.Tensor, fla, pool) -> torch.Tensor:
        """Causal conv over a verify batch's rows: rolls the live conv state as if every row were accepted and parks each row's window in ``fla.verify_scratch``."""
        li = pool.local_index(self.layer_id)
        total = conv_in.shape[0]
        bs = fla.cu_seqlens.numel() - 1
        # free views both ways: the conv reads any strides and writes token-major output
        x = conv_in.reshape(bs, total // bs, -1).transpose(1, 2)
        out = causal_conv1d_verify(x, pool.conv_states[li], self._conv_weight(), fla.cache_indices, fla.verify_scratch.conv_window[li])
        return out.transpose(1, 2).reshape(total, -1)

    def _write_track_snapshot(self, pool, li: int, conv_in: torch.Tensor,
                              h: torch.Tensor | None, fla, h_rows: torch.Tensor | None = None) -> None:
        """Snapshot this layer's recurrent + conv state at the chunk-aligned track boundary
        into a donatable pool slot, on the forward stream (hybrid-radix extra_buffer path).
        SSM: ``recurrent_states[li, dst] = h[0, h_row]`` -- a DIRECT copy (h is [V,K], the
        state pool is [K,V]; they coincide because GDN requires head_k_dim == head_v_dim).
        Conv: the last (kernel-1) raw conv-input timesteps ending at the boundary."""
        rec = pool.track_recurrent(li)
        if h_rows is None:  # the blocked prefill hands over the tracked rows only
            h_rows = h[0, fla.track_h_row]
        rec.index_copy_(0, fla.track_dst, h_rows.to(rec.dtype))
        cv = pool.track_conv(li)
        # conv_in [total, conv_dim]; gather the (kernel-1) window per tracked req.
        conv_win = conv_in[fla.track_conv_src].transpose(-1, -2).contiguous()  # [nt, conv_dim, K-1]
        cv.index_copy_(0, fla.track_dst, conv_win.to(cv.dtype))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        batch = ctx.batch
        pool = ctx.linear_state_pool
        total = hidden_states.shape[0]
        dtype = hidden_states.dtype

        # Per-forward GDN metadata (cu_seqlens / cache_indices / continuation flags),
        # built once and shared by all GDN layers. The scheduler/graph set it; build it
        # lazily here (cached on the batch) for direct-op callers (tests).
        fla = batch.fla_metadata
        if fla is None:
            from freetoken.attention.linear import build_fla_metadata

            fla = build_fla_metadata(batch, hidden_states.device, pool)
            batch.fla_metadata = fla

        if (_AR_OVERLAP and not batch.is_decode and self.out_proj._tp_size == 2 and total > _GDN_PREFILL_BLOCK > 0
                and total % _GDN_PREFILL_BLOCK == 0
                and type(self.out_proj.quant_method).__name__ in _CHECKED_METHODS):
            self._check_split(total)
        step = self._step(hidden_states, batch, pool, fla)
        if step is not None:
            return step
        if self._split_in_proj:
            prefill_hooks.arrived()
            qkvz = self.in_proj_qkvz.forward(hidden_states)
            conv_in, z = torch.split(qkvz, [self.conv_dim, self.value_dim], dim=-1)
            ba = self.in_proj_ba.forward(hidden_states)
            b, a = torch.split(ba, [self.num_v_heads, self.num_v_heads], dim=-1)
        else:
            proj = prefill_hooks.read_rows(self.in_proj, hidden_states)
            conv_in, z, b, a = torch.split(proj, self._in_proj_split, dim=-1)
        z = z.reshape(total, self.num_v_heads, self.head_v_dim)
        li = pool.local_index(self.layer_id)

        if not batch.is_prefill:
            # Fused fla decode kernel: gating + in-kernel l2norm + recurrent update +
            # per-request state read/write-by-index, all in one kernel (no gather/scatter,
            # no clone, no external l2norm). q/k stay at num_k_heads (kernel handles GQA).
            # A verify step (--speculative-algorithm) only reads the live state and stashes each row's inputs;
            # LinearVerifyScratch.commit replays the accepted rows into it.
            verify = batch.phase == "verify"
            inter = None
            m = rows_of(batch)
            if verify:
                mixed = self._conv_verify(conv_in, fla, pool)
            elif m > 1:  # m rows per request (spec_decode): one conv launch, states kept for the rollback
                mixed, inter = self._spec_conv_decode(conv_in, fla.cache_indices, pool, li, m)
            else:
                mixed = self._conv_decode(conv_in, fla.cache_indices, pool)  # [B, conv_dim]
            B = mixed.shape[0]
            qf, kf, vf = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q = qf.reshape(1, B, self.num_k_heads, self.head_k_dim).to(dtype)
            k = kf.reshape(1, B, self.num_k_heads, self.head_k_dim).to(dtype)
            v = vf.reshape(1, B, self.num_v_heads, self.head_v_dim).to(dtype)
            if verify:
                from freetoken.kernel.fla import fused_sigmoid_gating_delta_rule_update

                core_out = fused_sigmoid_gating_delta_rule_update(
                    A_log=self.A_log, a=a, dt_bias=self.dt_bias,  # already fp32 (stored fp32)
                    softplus_beta=1.0, softplus_threshold=20.0,
                    q=q, k=k, v=v, b=b,
                    initial_state_source=pool.recurrent_states[li],
                    initial_state_indices=fla.cache_indices,  # already int32 (built int32 by build_fla_metadata)
                    scale=self.head_k_dim ** -0.5, use_qk_l2norm_in_kernel=True, cu_seqlens=fla.cu_seqlens,
                    disable_state_update=True, input_stash=fla.verify_scratch.input_stash(li),
                )[0]  # [total, num_v, V]
            else:
                core_out = gdn_decode_fla(
                    q, k, v, a, b, A_log=self.A_log, dt_bias=self.dt_bias,
                    state_source=pool.recurrent_states[li], indices=fla.cache_indices,
                    cu_seqlens=fla.cu_seqlens, scale=self.head_k_dim ** -0.5,
                    intermediate_states=inter,
                    intermediate_indices=None if inter is None else self._spec_rows[: inter.shape[0]],
                )
        else:
            front = self._prompt_front(conv_in, a, b, pool, li, fla)
            # the rows kernel addresses tokens with int32 offsets (token * projection width): past 2^31 the
            # channel-major path, which keeps int64 feature offsets (a forward of ~175k+ tokens; chunks are 16k)
            if front is not None:
                q, k, v, g, beta = front
            else:
                if _CONV_ROWS and not _sgl_conv() and (total + 1) * conv_in.stride(0) < 2**31:
                    qf, kf, vf = self._conv_prefill_rows(
                        conv_in, pool, fla.cu_seqlens, fla.cache_indices, fla.has_initial_state, fla.seq_bounds)
                else:
                    mixed = self._conv_prefill(
                        conv_in, pool, fla.cu_seqlens, fla.cache_indices, fla.has_initial_state)
                    qf, kf, vf = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
                # fla chunk handles GQA in-kernel: q/k stay at num_k_heads, v at num_v_heads.
                q = qf.reshape(1, total, self.num_k_heads, self.head_k_dim).to(dtype)
                k = kf.reshape(1, total, self.num_k_heads, self.head_k_dim).to(dtype)
                v = vf.reshape(1, total, self.num_v_heads, self.head_v_dim).to(dtype)
                g, beta = self._gate_params(a, b)
                g = g.reshape(1, total, self.num_v_heads)
                beta = beta.float().reshape(1, total, self.num_v_heads)
            prepared = front is not None
            # The chunk kernel reads + writes back initial_state[cache_indices] in place;
            # fresh sequences (cached_len==0) must start from a zeroed slot.
            if fla.fresh_state_indices is not None:
                pool.recurrent_states[li].index_fill_(0, fla.fresh_state_indices, 0.0)
            track = fla.track_dst is not None
            wmma = (prepared and gdn_delta.ENABLED and gdn_delta.takes(q, v, pool.recurrent_states[li])
                    and (not track or fla.track_seq_chunk is not None and fla.seq_bounds is not None))
            if self._overlap_out(total, fla, dtype):
                return self._prefill_overlapped(q, k, v, g, beta, pool, li, fla, conv_in, z, track, prepared, wmma)
            elif wmma:
                core_out, h_rows = _gdn_prefill_delta(q, k, v, g, beta, pool.recurrent_states[li], fla, self.head_k_dim ** -0.5, track)
                if track:
                    self._write_track_snapshot(pool, li, conv_in, None, fla, h_rows=h_rows)
            elif _GDN_PREFILL_BLOCK > 0 and fla.seq_bounds is not None and total > _GDN_PREFILL_BLOCK:
                core_out, h_rows = _gdn_prefill_blocked(q, k, v, g, beta, pool.recurrent_states[li], fla,
                                                        self.head_k_dim ** -0.5, track, prepared=prepared)
                if track:
                    self._write_track_snapshot(pool, li, conv_in, None, fla, h_rows=h_rows)
            else:
                result = gdn_prefill_chunk_fla(
                    q, k, v, g, beta,
                    state_source=pool.recurrent_states[li], indices=fla.cache_indices,
                    cu_seqlens=fla.cu_seqlens, scale=self.head_k_dim ** -0.5,
                    return_h=track, prepared=prepared,
                )
                if track:
                    core_out, h = result
                    self._write_track_snapshot(pool, li, conv_in, h, fla)
                else:
                    core_out = result

        core_out = core_out.reshape(-1, self.head_v_dim)
        if not _FEWER_COPIES:
            z = z.reshape(-1, self.head_v_dim)  # a copy when z is a strided slice of several rows
        # decode: one row per norm program, so a verify step's rows (and a batch's) get their single-row bits
        out = self.norm.forward(core_out, z, rows_per_block=1 if batch.is_decode else None).reshape(total, -1)
        if self._out_heads_tiled:
            # grouped value heads (k-head major) -> tiled (k-head minor), the column order of a GGUF ssm_out
            r = self.num_v_heads // self.num_k_heads
            out = out.view(total, self.num_k_heads, r, self.head_v_dim).transpose(1, 2).reshape(total, -1)
        return prefill_hooks.project(self.out_proj, out)


    def _step(self, x: torch.Tensor, batch, pool, fla) -> torch.Tensor | None:
        """FREETOKEN_GDN_STEP, a decode step: the whole layer in one launch, its rows' terms kept in the pool's
        StepTerms (kernel/gdn_step.py); else None."""
        from freetoken.kernel import gdn_step

        if not gdn_step.available() or batch.is_prefill or batch.phase == "verify":
            return None
        if self.__dict__.get("_step_ok") is None:
            self._step_ok = self._step_fits(x, pool, fla.cache_indices.shape[0])
        if not self._step_ok:
            assert pool.step_terms is None, "FREETOKEN_GDN_STEP: every GDN layer or none"
            return None
        if pool.step_terms is None:
            assert not torch.cuda.is_current_stream_capturing(), "the kept terms must exist before the capture"
            pool.step_terms = gdn_step.StepTerms(pool.recurrent_states, pool.conv_states)
            register_commit("gdn.step", lambda *step: pool.step_terms.commit(*step))
            # without a graph capture before it this is a request's own step, past the engine's pool.before_forward
            from freetoken.attention.linear import gdn_slot

            pool.step_terms.before_step([gdn_slot(r) for r in batch.reqs])
        y = gdn_step.run(
            pool.step_terms, pool.local_index(self.layer_id), x, fla.cache_indices, rows_of(batch),
            (self.in_proj.weight, self.in_proj.weight_scale), (self.out_proj.weight, self.out_proj.weight_scale),
            self._conv_weight(), self.A_log, self.dt_bias, self.norm.weight,
            silu_gate=self.norm.activation == "silu", eps=self.norm.eps)
        return y if self.out_proj.defer_all_reduce else self.out_proj._group.all_reduce(y)

    def _step_fits(self, x: torch.Tensor, pool, requests: int) -> bool:
        """The first decode forward decides (the widest graph, captured first)."""
        from freetoken.kernel import gdn_step
        from freetoken.layers.quantization.int8_weight_only import Int8WeightOnlyLinearMethod

        return (not self._split_in_proj and not self._out_heads_tiled and pool.verify_scratch is None
                and pool.max_requests is not None and max(pool.max_requests, requests) <= gdn_step.REQUESTS
                and max(pool.max_requests, requests) * self.num_k_heads <= gdn_step.PROGRAMS
                and SPEC_M <= gdn_step.ROWS and pool.num_slots <= 256  # StepTerms.settle packs a slot in 8 bits
                and all(isinstance(p.quant_method, Int8WeightOnlyLinearMethod) and p.bias is None
                        for p in (self.in_proj, self.out_proj))
                and self.norm.activation in ("silu", "sigmoid") and self.norm.norm_before_gate and self.norm.group_size is None
                and self.norm.weight.dtype is torch.bfloat16 and self.conv1d.weight.dtype is torch.bfloat16
                and x.is_cuda and x.dtype is torch.bfloat16 and x.shape[1] == 2048 and self.conv_kernel_size == 4
                and self.num_k_heads in gdn_step.HEADS and self.num_v_heads == 2 * self.num_k_heads and self.head_k_dim == 128
                and pool.recurrent_states.dtype is torch.float32 and pool.conv_states.dtype is torch.bfloat16)

    def _overlap_out(self, total: int, fla, dtype: torch.dtype) -> bool:
        """FREETOKEN_GDN_AR_OVERLAP applies to this prefill chunk."""
        out_proj = self.out_proj
        if not (_AR_OVERLAP and _GDN_PREFILL_BLOCK > 0 and out_proj._tp_size == 2 and not out_proj.defer_all_reduce
                and type(out_proj.quant_method).__name__ in _CHECKED_METHODS
                and not self._out_heads_tiled and fla.seq_bounds is not None and len(fla.seq_bounds) == 1
                and total > _GDN_PREFILL_BLOCK and total % _GDN_PREFILL_BLOCK == 0 and dtype is torch.bfloat16):
            return False
        return _SPLIT_OK.get((total, *out_proj.weight.shape), False)

    def _check_split(self, total: int) -> None:
        """Run the projection's block check once per chunk size, at the layer's entry (before its temporaries), and
        agree on it across the ranks: they must all-reduce the same blocks."""
        key = (total, *self.out_proj.weight.shape)
        if key in _SPLIT_OK:
            return
        from freetoken.distributed.impl import agree

        _SPLIT_OK[key] = agree(_rows_split_equal(total, *key[1:], self.out_proj.weight.device))

    def _prefill_overlapped(self, q, k, v, g, beta, pool, li, fla, conv_in, z, track, prepared=False,
                            wmma=False) -> torch.Tensor:
        """The blocked delta rule with each block's gated norm, output projection and all-reduce started as the block
        finishes (FREETOKEN_GDN_AR_OVERLAP); returns the all-reduced projection."""
        from freetoken.kernel.fla.layernorm_gated import calc_rows_per_block

        total, vd = q.shape[1], self.head_v_dim
        rpb = calc_rows_per_block(total * self.num_v_heads, q.device)  # what the whole chunk's norm would take
        out = torch.empty((total, self.out_proj.weight.shape[0]), dtype=q.dtype, device=q.device)
        works = []
        comm = self.out_proj._comm

        def block_done(a: int, b: int, res: torch.Tensor) -> None:
            zb = z[a:b] if _FEWER_COPIES else z[a:b].reshape(-1, vd)
            o = self.norm.forward(res.reshape(-1, vd), zb, rows_per_block=rpb).reshape(b - a, -1)
            out[a:b] = self.out_proj.quant_method.apply(self.out_proj, o)
            works.extend(prefill_hooks.reduce_rows(comm, out, a, b))

        _, h_rows = _gdn_prefill_blocked(q, k, v, g, beta, pool.recurrent_states[li], fla, self.head_k_dim ** -0.5,
                                         track, block_done=block_done, prepared=prepared, wmma=wmma)
        if track:
            self._write_track_snapshot(pool, li, conv_in, None, fla, h_rows=h_rows)
        prefill_hooks.finish(works)
        return out


def _rows_split_equal(rows: int, n: int, k: int, device: torch.device) -> bool:
    """Whether F.linear over ``rows`` rows gives, block by block (FREETOKEN_GDN_PREFILL_BLOCK rows), the bits of the
    whole call for an [n, k] bf16 weight (hipBLASLt picks its kernel by shape; some keep each row's sum, some not)."""
    g = torch.Generator(device=device).manual_seed(rows + n + k)
    x = torch.randn(rows, k, device=device, dtype=torch.bfloat16, generator=g)
    w = (torch.randn(n, k, device=device, generator=g) * 0.02).to(torch.bfloat16)
    whole = F.linear(x, w)
    return all(torch.equal(F.linear(x[a:a + _GDN_PREFILL_BLOCK], w), whole[a:a + _GDN_PREFILL_BLOCK])
               for a in range(0, rows, _GDN_PREFILL_BLOCK))


def _sgl_conv() -> bool:
    from freetoken.kernel.backend import is_sgl_kernel_installed

    return is_sgl_kernel_installed()


def _chunk_table(fla, device: torch.device) -> torch.Tensor:
    """(request, chunk) of every 64-token chunk of the prefill's rows, [n, 2]; built once per forward from the host bounds."""
    table = getattr(fla, "_chunk_table", None)
    if table is None:
        rows = [(i, c) for i, (a, b) in enumerate(fla.seq_bounds) for c in range((b - a + 63) // 64)]
        table = fla._chunk_table = torch.tensor(rows, dtype=torch.int32, pin_memory=torch.cuda.is_available()).to(
            device, non_blocking=True)
    return table


def _gdn_blocks(fla, device: torch.device) -> list:
    """(start, end, request, cu_seqlens) per block of each request's prefill rows; built once per forward from the host
    bounds (one pinned non-blocking copy) and shared by every GDN layer."""
    blocks = getattr(fla, "_gdn_blocks", None)
    if blocks is None:
        spans = [(a, min(a + _GDN_PREFILL_BLOCK, end), i)
                 for i, (start, end) in enumerate(fla.seq_bounds) for a in range(start, end, _GDN_PREFILL_BLOCK)]
        cu = torch.tensor([[0, b - a] for a, b, _ in spans], dtype=torch.int64,
                          pin_memory=torch.cuda.is_available()).to(device, non_blocking=True)
        blocks = fla._gdn_blocks = [(a, b, i, cu[j]) for j, (a, b, i) in enumerate(spans)]
    return blocks


def _put_rows(rows: torch.Tensor | None, kept: list, fla) -> torch.Tensor | None:
    """The states ``kept`` [(track entry, state)] into the h rows of the track entries."""
    for e, h in kept:
        if rows is None:
            rows = h.new_empty((len(fla.track_seq_chunk), *h.shape))
        rows[e] = h
    return rows


def _gdn_prefill_delta(q, k, v, g, beta, state: torch.Tensor, fla, scale: float, track: bool):
    """The whole prefill, every request at once, on ``gdn_delta.delta_rule``: (o, the h rows of the track entries or None)."""
    legs = None
    if track:
        legs = getattr(fla, "_delta_legs_all", None)  # built once per forward, shared by every layer
        if legs is None:
            cuts: dict[int, list] = {}
            for e, (i, c) in enumerate(fla.track_seq_chunk):
                cuts.setdefault(i, []).append((c, e))
            legs = fla._delta_legs_all = gdn_delta.legs(fla.seq_bounds, cuts, q.device)
    o, kept = gdn_delta.delta_rule(q[0], k[0], v[0], g[0], beta[0], state, fla.cache_indices, fla.cu_seqlens, scale, legs)
    return o, _put_rows(None, kept, fla)


def _gdn_prefill_blocked(q, k, v, g, beta, state: torch.Tensor, fla, scale: float, track: bool, block_done=None,
                         prepared: bool = False, wmma: bool = False):
    """``gdn_prefill_chunk_fla`` (``wmma``: ``gdn_delta.delta_rule``) over the whole prefill, a block of one request at a time (the state chained through its
    slot); returns (o, the h rows of the track entries or None). ``block_done(start, end, o_block)``: called as each
    block's output is queued (then o is not assembled: None)."""
    blocks = _gdn_blocks(fla, q.device)
    want: dict[int, list] = {}
    if track:
        for e, (i, c) in enumerate(fla.track_seq_chunk):
            start = fla.seq_bounds[i][0]
            for j, (a, b, ii, _) in enumerate(blocks):
                if ii == i and a - start <= c * 64 < b - start:
                    want.setdefault(j, []).append((e, c - (a - start) // 64))
                    break
    o = rows = None
    for j, (a, b, i, cu) in enumerate(blocks):
        if wmma:
            made = fla.__dict__.setdefault("_delta_legs", {})  # one copy a block for every layer
            if j not in made:
                made[j] = gdn_delta.legs([(0, b - a)], {0: [(c, e) for e, c in want[j]]} if j in want else {}, q.device)
            res, kept = gdn_delta.delta_rule(q[0, a:b], k[0, a:b], v[0, a:b], g[0, a:b], beta[0, a:b], state, fla.cache_indices[i:i + 1],
                                             cu, scale, made[j])
            rows = _put_rows(rows, kept, fla)
        else:
            res = gdn_prefill_chunk_fla(q[:, a:b], k[:, a:b], v[:, a:b], g[:, a:b], beta[:, a:b], state_source=state,
                                        indices=fla.cache_indices[i:i + 1], cu_seqlens=cu, scale=scale, return_h=j in want,
                                        prepared=prepared)
        if j in want and not wmma:
            res, h = res
            if rows is None:
                rows = h.new_empty((len(fla.track_seq_chunk), *h.shape[2:]))
            for e, local in want[j]:
                rows[e] = h[0, local]
        if block_done is not None:
            block_done(a, b, res)
            continue
        if o is None:
            o = res.new_empty((q.shape[1], *res.shape[1:]))
        o[a:b] = res
    return o, rows


__all__ = ["GatedDeltaNet", "gdn_decode_fla", "gdn_prefill_chunk_fla"]
