"""Hyper-connection (gated residual) blocks for Qwen3.8-Flash-Next.

Every layer reads and writes ``hc_count`` residual streams packed as ``R [T, hc_count*hidden]``
(stream outer, hidden inner -- the checkpoint layout). On CUDA the mix/combine bodies are the
vendored vLLM Triton kernels (``kernel/triton/hc.py``: grouped_gemma_rmsnorm / hc_silu /
hc_gate_mix / hc_combine) around two ``F.linear`` GEMMs, or on int8 decode rows the norm and two
GEMVs that apply hc_silu and hc_gate_mix themselves; the pure-torch chain stays as the CPU
path and as the reference the kernels are diffed against. Both keep fp32 intermediates and cast
back at the store, so they agree to fp32 rounding.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Tuple

import torch
import torch.nn.functional as F
from freetoken.kernel import hc_prompt
from freetoken.kernel.triton.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_rmsnorm,
    hc_gate_mix,
    hc_silu,
)
from freetoken.layers import BaseOP, LinearReplicated
from freetoken.moe.prefill_hooks import SHARE, settle

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig

# FREETOKEN_HC_INPLACE (default 1): a combine writes the new streams over the old ones, which nothing reads after it
# (the same bits; one [T, hc * hidden] buffer less: 320 MiB at a 16k-token prefill chunk)
_HC_INPLACE = os.environ.get("FREETOKEN_HC_INPLACE", "1") == "1"
# FREETOKEN_HC_SILU_EPILOGUE=0: hc_silu as its own kernel between the int8 down and up projections
# (GatedResidual._mix_int8)
_HC_SILU_EPILOGUE = os.environ.get("FREETOKEN_HC_SILU_EPILOGUE", "1") != "0"
# FREETOKEN_HC_MIX_IN_GEMV=0: hc_gate_mix as its own kernel after the int8 up projection (GatedResidual._mix_int8)
_HC_MIX_IN_GEMV = os.environ.get("FREETOKEN_HC_MIX_IN_GEMV", "1") != "0"
# FREETOKEN_HC_DOWN_MIX (default 1): the int8 down projection and the up projection mixed into the streams in one
# launch (kernel/int8_gemv_exact.py, the same bits)
_HC_DOWN_MIX = os.environ.get("FREETOKEN_HC_DOWN_MIX", "1") == "1"

# FREETOKEN_HC_CHAIN (default 0): a decode step of up to 32 rows runs a block's closing (host) all-reduce, where there is
# one, the combine, the norm and the next hyper-connection's two int8 projections with the mix in one launch
# (kernel/csrc/jit/hc_chain.cuh): two to three launches less a block; up to 4 rows the bits of the separate GEMVs, past
# them the projections' sums are taken in an order of their own (a rounding change)
_HC_CHAIN = os.environ.get("FREETOKEN_HC_CHAIN", "0") == "1"

# FREETOKEN_HC_BLOCK (default 0: off): a prompt's hyper-connections run by blocks of about this many rows, from the
# combine to the mixed streams: a block stays in the card's last-level cache from one launch to the next, and the normed
# streams and the gates of a whole chunk are never in VRAM (512 MiB at 16k tokens). The products round differently
_HC_BLOCK = int(os.environ.get("FREETOKEN_HC_BLOCK", "0"))


def grouped_plus_one_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    """RMSNorm each of ``num_groups`` equal slices of the last dim on its own fp32 statistic, then scale by (1+w)."""
    xf = x.float().unflatten(-1, (num_groups, -1))
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf.flatten(-2) * (1.0 + weight.float())).to(x.dtype)


class GroupedPlusOneRMSNorm(BaseOP):
    """Per-stream RMSNorm of an ``[..., num_groups*group]`` tensor with one weight element per feature.

    HF ``Qwen4ExpTextRMSNorm(dim, group_size)``. The checkpoint weight is zero-centered and is
    loaded RAW: (1+w) is applied at runtime in fp32, never folded into the bf16 weight (the
    vendored Triton kernel does the same). ``ple.py`` reuses this class for norm_key /
    norm_query / norm_conv, so keep it exported.
    """

    def __init__(self, size: int, eps: float, num_groups: int) -> None:
        self.weight = torch.empty(size)
        self.eps = eps
        self.num_groups = num_groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # the kernel is 2D-only, higher-rank callers keep the torch chain
        if x.is_cuda and x.dim() == 2:
            return grouped_gemma_rmsnorm(x, self.weight, self.eps, self.num_groups)
        return grouped_plus_one_rms_norm(x, self.weight, self.eps, self.num_groups)


class GatedResidual(BaseOP):
    """One hyper-connection block: ``mix`` reads the residual streams, ``combine`` writes a block output back.

    API (HF ``Qwen4ExpTextGatedResidual``, formulas at modeling_qwen4_exp.py:959-969)::

        x, s = hc.mix(R)          # R [T, hc_count*hidden] -> x [T, hidden], s [T, hc_count] or None
        y    = block(x)           # attention / GDN / MoE, plain [T, hidden] -> [T, hidden]
        R    = hc.combine(R, y, s)

        Rn      = groupRMSNorm(R) * (1 + hc_norm.weight)        # per hidden-size stream, fp32 stats
        lora, s = input_mix_weight_down_block_inject(Rn)        # merged GEMM: [lowrank | hc_count | pad]
        gate    = input_mix_weight_up(silu(lora / hc_count))
        x       = mean_i(sigmoid(gate_i) * Rn_i)
        R'_i    = R_i + 2*sigmoid(s_i / hc_count) * y

    ``s`` is the RAW inject logit slice of the merged GEMM (pre 2*sigmoid), which is what the
    vendored ``hc_combine`` kernel expects; ``combine`` applies the activation. The merged weight
    is ``[lowrank + hc_count + pad, hc_count*hidden]`` (Qwen3.8: 320 + 4 + 12 = 336 rows), the pad
    rows are zero and their GEMM output is dropped. ``use_combine=False`` is the top-level mixer:
    it owns the unmerged ``input_mix_weight_down``, returns ``s = None`` and has no ``combine``.

    Weight keys (checkpoint names, prefix stripped): ``hc_norm.weight``,
    ``input_mix_weight_down_block_inject.weight`` (loader: concat of
    ``input_mix_weight_down`` [lowrank, hc*hidden], ``block_inject_weight`` [hc_count, hc*hidden]
    and ``pad`` zero rows), ``input_mix_weight_up.weight``. When the checkpoint stores the two parts with different schemes (int8 down
    rows, bf16 inject) they stay two linears, ``input_mix_weight_down`` and ``block_inject_weight`` (``inject_apart``).

    Launch budget on CUDA: ``mix`` is 3 kernels around 2 GEMMs (on int8 decode rows, the norm and 2
    GEMVs), ``combine`` is 1.
    """

    def __init__(self, config: ModelConfig, use_combine: bool = True, *, prefix: str = "") -> None:
        args = config.qwen4_args
        self.hc_count = args.hc_count
        self.hidden_size = args.hidden_size
        self.lowrank = args.hc_lowrank
        self.use_combine = use_combine
        width = args.ple_state_width
        self.hc_norm = GroupedPlusOneRMSNorm(width, config.rms_norm_eps, self.hc_count)
        self.inject_apart = use_combine and inject_apart(config.quant, prefix)
        if self.inject_apart:
            self.pad_size = 0
            self.input_mix_weight_down = LinearReplicated(
                width, self.lowrank, has_bias=False,
                quant_config=config.quant, prefix=f"{prefix}.input_mix_weight_down",
            )
            self.block_inject_weight = LinearReplicated(
                width, self.hc_count, has_bias=False,
                quant_config=config.quant, prefix=f"{prefix}.block_inject_weight",
            )
        elif use_combine:
            # 16-row alignment for the merged skinny GEMM (vLLM hyperconnection.py:98)
            self.pad_size = (-(self.lowrank + self.hc_count)) % 16
            self.input_mix_weight_down_block_inject = LinearReplicated(
                width, self.lowrank + self.hc_count + self.pad_size, has_bias=False,
                output_sizes=[self.lowrank, self.hc_count + self.pad_size],
                quant_config=config.quant, prefix=f"{prefix}.input_mix_weight_down_block_inject",
            )
        else:
            self.pad_size = 0
            self.input_mix_weight_down = LinearReplicated(
                width, self.lowrank, has_bias=False,
                quant_config=config.quant, prefix=f"{prefix}.input_mix_weight_down",
            )
        self.input_mix_weight_up = LinearReplicated(
            self.lowrank, width, has_bias=False,
            quant_config=config.quant, prefix=f"{prefix}.input_mix_weight_up",
        )

    def _down(self, rn: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """Run the down GEMM and split off the raw inject logits; the pad columns are dropped."""
        if not self.use_combine:
            return self.input_mix_weight_down.forward(rn), None
        if self.inject_apart:
            return self.input_mix_weight_down.forward(rn), self.block_inject_weight.forward(rn)
        down = self.input_mix_weight_down_block_inject.forward(rn)
        # both slices keep unit inner stride, so the kernels read them without a copy
        return down[:, : self.lowrank], down[:, self.lowrank : self.lowrank + self.hc_count]

    def _mix_kernel(self, R: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor | None]:
        norm = lambda a, b: grouped_gemma_rmsnorm(R[a:b], self.hc_norm.weight, self.hc_norm.eps, self.hc_count)  # noqa: E731
        by_blocks = self._mix_blocks(R, norm)
        if by_blocks is not None:
            return by_blocks
        return self.mix_normed(grouped_gemma_rmsnorm(R, self.hc_norm.weight, self.hc_norm.eps, self.hc_count))

    def mix_normed(self, rn: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """``mix`` from the already normed streams (``combine_norm`` of the block before computed them)."""
        if isinstance(rn, tuple):  # FREETOKEN_HC_CHAIN, FREETOKEN_HC_BLOCK: mixed with the norm already
            return rn
        fused = self._mix_int8(rn)
        if fused is not None:
            return fused
        lora, s = self._down(rn)
        up = hc_prompt.weight(self.input_mix_weight_up) if hc_prompt.takes(lora, rn, self.hc_count) else None
        if up is not None:
            return hc_prompt.mix(lora, up, rn), s
        gate = self.input_mix_weight_up.forward(hc_silu(lora, self.hc_count))
        return hc_gate_mix(rn, gate, self.hc_count), s

    def takes_blocks(self, rows: int) -> bool:
        """Whether a prompt of ``rows`` rows goes by blocks (FREETOKEN_HC_BLOCK), from its length alone."""
        return _HC_BLOCK > 0 and (rows + _HC_BLOCK // 2) // _HC_BLOCK >= 2

    def by_blocks(self) -> bool:
        """Whether ``_mix_blocks`` takes this hyper-connection's weights."""
        from freetoken.layers.quantization.int8_weight_only import has_dense_weight

        if self.inject_apart:
            return False
        down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
        return has_dense_weight(down) and has_dense_weight(self.input_mix_weight_up)

    def _mix_blocks(self, R: torch.Tensor, norm) -> Tuple[torch.Tensor, torch.Tensor | None] | None:
        """``mix`` of a prompt's rows by blocks (FREETOKEN_HC_BLOCK), ``norm(a, b)`` giving the normed streams of rows
        [a, b); None when it does not apply. The weights are dequantized once for all the blocks."""
        rows = R.shape[0]
        if not self.takes_blocks(rows) or self.inject_apart or R.dtype is not torch.bfloat16 or R.stride(-1) != 1:
            return None
        from freetoken.layers.quantization.int8_weight_only import dense_weight

        down = dense_weight(self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down)
        up = packed = hc_prompt.weight(self.input_mix_weight_up) if self.hc_count == hc_prompt.STREAMS else None
        if packed is None:
            up = dense_weight(self.input_mix_weight_up)
        if down is None or up is None:
            return None
        mixed = R.new_empty(rows, self.hidden_size)
        inject = R.new_empty(rows, self.hc_count) if self.use_combine else None
        step = -(-rows // ((rows + _HC_BLOCK // 2) // _HC_BLOCK)) + 15 & ~15
        share = SHARE[0]
        if share is None:
            blocks = [(a, min(a + step, rows), None) for a in range(0, rows, step)]
        else:  # FREETOKEN_HC_SHARE: this rank's rows, each unit's sent to the other rank as soon as they are mixed
            blocks = [(share.parts(unit)[0].start, share.parts(unit)[0].stop, unit) for unit in share.units]
        for a, b, unit in blocks:
            if a == b:
                share.arriving.append(share.spread(mixed, unit))
                continue
            rn = norm(a, b)
            cols = F.linear(rn, down)
            if packed is not None:
                hc_prompt.mix(cols[:, : self.lowrank], packed, rn, out=mixed[a:b])
            else:
                gate = F.linear(hc_silu(cols[:, : self.lowrank], self.hc_count), up)
                hc_gate_mix(rn, gate, self.hc_count, out=mixed[a:b])
                del gate
            if inject is not None:
                inject[a:b] = cols[:, self.lowrank : self.lowrank + self.hc_count]
            del rn, cols  # the next block takes the same memory: it is in the cache
            if unit is not None:
                share.arriving.append(share.spread(mixed, unit))
        return mixed, inject

    def _mix_int8(self, rn: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor | None] | None:
        """Int8 decode rows: the down GEMV stores the lora columns through ``hc_silu`` (FREETOKEN_HC_SILU_EPILOGUE) and
        the up GEMV reads them in place and mixes its gates into the streams as it goes (FREETOKEN_HC_MIX_IN_GEMV), the
        same bits, two kernels less per hyper-connection; None otherwise."""
        if not (_HC_SILU_EPILOGUE and rn.is_cuda and rn.dim() == 2 and rn.dtype is torch.bfloat16
                and rn.stride(-1) == 1 and not self.inject_apart):
            return None
        from freetoken.kernel import int8_gemm_wmma
        from freetoken.kernel.triton.int8_gemv import (ROWS_MAX, gemv_int8, gemv_int8_hc_down_mix, gemv_int8_hc_mix,
                                                       rows_max)
        from freetoken.layers.quantization.int8_weight_only import Int8WeightOnlyLinearMethod

        down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
        up = self.input_mix_weight_up
        if not all(isinstance(op.quant_method, Int8WeightOnlyLinearMethod) and op.bias is None for op in (down, up)):
            return None
        m = rn.shape[0]
        wide = int8_gemm_wmma.takes(rn, down.weight)  # FREETOKEN_INT8_WMMA
        if not wide and not (m == 1 or (1 < m <= ROWS_MAX and rn.is_contiguous())):  # the rows Int8WeightOnlyLinearMethod takes
            return None
        out = mixed = None
        if wide:
            out = int8_gemm_wmma.gemm_int8_wmma(rn, down.weight, down.weight_scale, silu_hc=self.hc_count,
                                                silu_cols=self.lowrank)
        elif _HC_DOWN_MIX and _HC_MIX_IN_GEMV:
            sync = self._down_mix_sync(rn.device)
            if sync is not None:
                fused = gemv_int8_hc_down_mix(rn, down.weight, down.weight_scale, up.weight, up.weight_scale,
                                              self.hc_count, self.lowrank, sync)
                if fused is not None:
                    out, mixed = fused
        if out is None:
            out = gemv_int8(rn, down.weight, down.weight_scale, silu_hc=self.hc_count, silu_cols=self.lowrank)
        s = out[:, self.lowrank : self.lowrank + self.hc_count] if self.use_combine else None
        lora = out[:, : self.lowrank]
        if mixed is None and _HC_MIX_IN_GEMV and not wide:
            mixed = gemv_int8_hc_mix(lora, up.weight, up.weight_scale, rn, self.hc_count)
        if mixed is None and int8_gemm_wmma.hc_mix_takes(lora, up.weight, rn, self.hc_count):
            mixed = int8_gemm_wmma.hc_mix_int8_wmma(lora, up.weight, up.weight_scale, rn)
        if mixed is None:
            # past the up projection's own row limit (its weight is cheaper dequantized for one GEMM): its forward
            gate = gemv_int8(lora, up.weight, up.weight_scale) if m <= rows_max(*up.weight.shape) else up.forward(lora)
            mixed = hc_gate_mix(rn, gate, self.hc_count)
        return mixed, s

    def chain_operands(self):
        """FREETOKEN_HC_CHAIN: the (weight, scale) of the down and up projections, for the all-reduce before this mix to
        run it in its own launch (kernel/host_allreduce.py HostAllReduce.hc_chain); None when they are not int8."""
        if not _HC_CHAIN or self.inject_apart or self.hc_count != 4 or self.lowrank % 256 or self.hidden_size % 512:
            return None
        from freetoken.layers.quantization.int8_weight_only import Int8WeightOnlyLinearMethod

        ops = (self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down,
               self.input_mix_weight_up)
        if not all(isinstance(op.quant_method, Int8WeightOnlyLinearMethod) and op.bias is None for op in ops):
            return None
        return tuple((op.weight, op.weight_scale) for op in ops)

    def chained(self, mixed: torch.Tensor, cols: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """What ``mix`` returns, from ``hc_chain``'s mixed streams and down columns."""
        return mixed, cols[:, self.lowrank : self.lowrank + self.hc_count] if self.use_combine else None

    def _down_mix_sync(self, device: torch.device) -> torch.Tensor | None:
        """The two counters of this hyper-connection's fused down + mix launch (FREETOKEN_HC_DOWN_MIX), allocated at
        its first eager decode step; None while a graph is captured before that."""
        sync = getattr(self, "_hc_down_mix_sync", None)
        if sync is None or sync.device != device:
            if torch.cuda.is_current_stream_capturing():
                return None
            sync = self._hc_down_mix_sync = torch.zeros(2, dtype=torch.int32, device=device)
        return sync

    def _mix_torch(self, R: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor | None]:
        rn = grouped_plus_one_rms_norm(R, self.hc_norm.weight, self.hc_norm.eps, self.hc_count)
        lora, s = self._down(rn)
        lora = F.silu(lora.float() / self.hc_count)
        gate = self.input_mix_weight_up.forward(lora.to(R.dtype))
        mixed = torch.sigmoid(gate.float()).unflatten(-1, (self.hc_count, self.hidden_size))
        mixed = mixed * rn.float().unflatten(-1, (self.hc_count, self.hidden_size))
        return mixed.mean(-2).to(R.dtype), s

    def _combine_torch(self, R: torch.Tensor, y: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        inject = 2.0 * torch.sigmoid(s.float() / self.hc_count)
        out = R.float().unflatten(-1, (self.hc_count, self.hidden_size))
        out = out + y.float().unsqueeze(-2) * inject.unsqueeze(-1)
        return out.flatten(-2).to(R.dtype)

    def mix(self, R: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """Return the block input ``x [T, hidden]`` and the inject logits ``s [T, hc_count]`` (None if no combine)."""
        return self._mix_kernel(R) if R.is_cuda else self._mix_torch(R)

    def combine_norm(self, R: torch.Tensor, y: torch.Tensor, s: torch.Tensor, nxt: "GatedResidual", mix: bool = True,
                     works: list | None = None):
        """``combine``, then the normed streams ``nxt.mix`` starts from, in one kernel: (R', Rn') for ``nxt.mix_normed``.
        A prompt under FREETOKEN_HC_BLOCK (and ``mix``): (R', what ``nxt.mix`` returns), which ``nxt.mix_normed`` hands on.
        ``works``: the all-reduces of ``y`` still on their way (moe/prefill_hooks.py LATE_AR), waited for as its rows are read."""
        works = works or []
        if _HC_BLOCK and _HC_INPLACE and mix:
            def norm(a: int, b: int) -> torch.Tensor:
                settle(works, b)
                return hc_combine_rmsnorm(R[a:b], y[a:b], s[a:b], nxt.hc_norm.weight, nxt.hc_norm.eps, self.hc_count,
                                          inplace=True)[1]

            by_blocks = nxt._mix_blocks(R, norm)
            if by_blocks is not None:
                settle(works)  # under FREETOKEN_HC_SHARE the rows sent have to have left
                return R, by_blocks
        assert SHARE[0] is None, "the rows of the streams are shared out, a whole combine has only its own"
        settle(works)
        if mix and _HC_CHAIN:
            chained = self._chain_alone(R, y, s, nxt)
            if chained is not None:
                return R, chained
        return hc_combine_rmsnorm(R, y, s, nxt.hc_norm.weight, nxt.hc_norm.eps, self.hc_count, inplace=_HC_INPLACE)

    def _chain_alone(self, R: torch.Tensor, y: torch.Tensor, s: torch.Tensor, nxt: "GatedResidual"):
        """FREETOKEN_HC_CHAIN where no all-reduce closes the block (one card): the combine, the norm and what ``nxt.mix``
        returns from one launch, up to 32 rows; else None."""
        w = nxt.hc_norm.weight
        if not (_HC_INPLACE and 1 <= R.shape[0] <= 32 and self.hidden_size > 1024 and s is not None
                and R.dtype is y.dtype is w.dtype is torch.bfloat16 and R.is_contiguous() and y.is_contiguous()
                and R.data_ptr() % 16 == 0 and y.data_ptr() % 16 == 0):
            return None
        ops = nxt.chain_operands()
        if ops is None:
            return None
        from freetoken.kernel.host_allreduce import hc_chain_alone

        out = hc_chain_alone(y, R, s, w, nxt.hc_norm.eps, *ops)
        return None if out is None else nxt.chained(*out)

    def combine(self, R: torch.Tensor, y: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """Inject the block output ``y [T, hidden]`` back into every stream of ``R``."""
        if R.is_cuda:
            return hc_combine(R, y, s, self.hc_count, inplace=_HC_INPLACE)
        return self._combine_torch(R, y, s)


def inject_apart(quant, prefix: str) -> bool:
    """Whether a layer's HC keeps ``input_mix_weight_down`` and ``block_inject_weight`` as two linears: its quant config gives them schemes one linear cannot hold."""
    if quant is None:
        return False
    return quant.scheme_for(f"{prefix}.input_mix_weight_down") != quant.scheme_for(f"{prefix}.block_inject_weight")


__all__ = ["GatedResidual", "GroupedPlusOneRMSNorm", "grouped_plus_one_rms_norm", "inject_apart"]
