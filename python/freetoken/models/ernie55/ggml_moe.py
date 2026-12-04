"""One ERNIE latent-MoE layer on the GPU (K2): the router, the routed experts through the vendored ggml kernels, the
latent projections and the shared expert in bf16.

The experts are the only part that needs a kernel: the fork's ``kernel/ggml`` reads their packed Q3_K/Q4_K rows in
place (MMVQ for a handful of rows, MMQ above), which is what turns B6's 58.8 ms an expert on the CPU into B7's
0.015 ms. Everything else in the layer is a few projections that bf16 torch GEMMs already do well.

``GgmlLatentMoE`` is the same arithmetic as ``moe.SparseMoE``, in the same order, so a comparison with the CPU eager
path isolates the kernels: the routers summed and ranked with the bias, the renorm and the per-expert scale, gate/up
through ``mul_mat_id``, SiTU-GLU in fp32, down through ``mul_mat_id``, the weighted sum, ``routed_norm`` + the latent
projection, and the shared expert. The one all-reduce the plan mentions is the TP one, which is absent at TP=1.
"""

from __future__ import annotations

import torch

from freetoken.kernel import ggml

from .args import Ernie55Args
from .ops import rms_norm, situ_glu
from .q8 import DenseLinear, float_gemv

import os

# the router's ranking, SiTU-GLU and the latent norm as one launch each (kernel/triton/ernie_rows.py); 0 = the torch forms
_FUSED = os.environ.get("FREETOKEN_ERNIE_FUSED_ROWS", "1") != "0"
# one row: the casts and the adds around the GEMVs ride their launches (served._STEP_FUSED's switch)
_STEP_FUSED = _FUSED and os.environ.get("FREETOKEN_ERNIE_STEP_FUSED", "1") != "0"


class PoolOverflow(RuntimeError):
    """One call routes a layer to more experts than the tier's pool can hold at once. The pool raises it BEFORE it
    evicts anything -- filling the excess would overwrite experts this same call still reads -- and the MoE answers by
    splitting the call's rows (``GgmlLatentMoE._routed``)."""


class FixedBank:
    """The two packed banks a MoE's kernels read, and the ids they see unchanged: the whole-layer case (K2)."""

    def __init__(self, gate_up: torch.Tensor, down: torch.Tensor, gate_up_type: int, down_type: int) -> None:
        self.gate_up, self.down = gate_up, down
        self.gate_up_type, self.down_type = int(gate_up_type), int(down_type)

    def select(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(gate_up bank, down bank, the ids the kernels should read)`` -- unchanged here."""
        return self.gate_up, self.down, ids


class GgmlLatentMoE:
    """The GPU MoE of one layer, loaded from that layer's tensors and its two expert banks.

    ``banks`` is where the packed expert rows come from: ``FixedBank`` for a whole layer resident on the card (K2's
    probe), and the expert tier's slot pool for a served model (W7a), which answers the same ``select`` contract with
    a remapped id per route. Everything else -- the router, SiTU-GLU, the latent projections, the shared expert -- is
    this layer's own tensors.
    """

    def __init__(
        self,
        args: Ernie55Args,
        *,
        banks=None,
        gate_up: torch.Tensor | None = None,
        down: torch.Tensor | None = None,
        gate_up_type: int | None = None,
        down_type: int | None = None,
        state: dict[str, torch.Tensor],
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.args = args
        self.device = device
        self.dtype = dtype
        if banks is None:
            if gate_up is None or down is None or gate_up_type is None or down_type is None:
                raise ValueError("GgmlLatentMoE needs `banks`, or gate_up/down with their ggml types")
            banks = FixedBank(gate_up, down, gate_up_type, down_type)
        self.banks = banks
        self.gate_up_type = banks.gate_up_type
        self.down_type = banks.down_type
        # the router is fp32 in the file and stays fp32: its ranking must not see bf16
        self.gate = state["gate.weight"].to(device=device, dtype=torch.float32).contiguous()
        self.bias = state["gate.bias"].to(device=device, dtype=torch.float32).contiguous()
        self.expert_scale = state["expert_scale.weight"].to(device=device, dtype=torch.float32)
        # a projection is the caller's (q8.Q8Linear: the file's Q8_0 at its own size) or a matrix, made dense here
        linear = lambda w: DenseLinear(w.to(device=device, dtype=dtype)) if torch.is_tensor(w) else w  # noqa: E731
        self.latent_w = linear(state["routed_down_proj.weight"])
        self.up_w = linear(state["routed_up_proj.weight"])
        self.latent_norm = state["routed_norm.weight"].to(device=device, dtype=dtype)
        self.shared = {
            role: linear(state[f"shared_experts.{role}.weight"]) for role in ("w1", "w3", "w2")
        }

    def route(self, x: torch.Tensor, **remap) -> tuple:
        """The router on the GPU: ``sigmoid(l[:E]) + sigmoid(l[E:])`` in fp32, ranked with the bias only.
        ``remap`` (``lut``, ``zero_slot``, ``ids_out``: ``ernie_rows.route``) also answers the tier's ``(slots, cpu_ids)``."""
        experts = self.args.num_experts
        x = x.to(torch.float32)
        logits = float_gemv(x, self.gate)  # one row: a GEMV launch (the fp32 table is 16 MB, the GEMM 2-3x its read)
        if logits is None:
            logits = x @ self.gate.T
        if _FUSED:
            from freetoken.kernel.triton.ernie_rows import route

            return route(logits, self.bias, self.expert_scale, self.args.num_experts_per_tok, **remap)
        assert not remap, "the device remap is the fused router's"
        scores = torch.sigmoid(logits[:, :experts]) + torch.sigmoid(logits[:, experts:])
        # stable, as the CPU path ranks: a tie keeps the lower expert id (SPEC §3-11)
        ids = torch.argsort(scores + self.bias, dim=-1, descending=True, stable=True)[:, : self.args.num_experts_per_tok]
        weights = torch.gather(scores, 1, ids)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
        return ids.to(torch.int32).contiguous(), (weights * self.expert_scale[ids]).contiguous()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(the layer's output, the router ids, the applied weights)`` for ``x`` ``[T, hidden]``."""
        fp32 = x.float()  # the router ranks on fp32: its near-ties are decided there, not in bf16
        x = fp32.to(self.dtype)  # the experts and the shared expert take the served dtype
        ids, weights = self.route(fp32)
        return self._routed(x, ids, weights), ids, weights

    def _routed(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """The routed FFN of ``x``'s rows through the tier's select. A chunk whose rows route to more experts than the
        pool holds at once is split in two (and again if need be): each half's experts are then all in the pool while
        its kernels run. The split follows the routing alone, so the same chunk always splits the same way."""
        hybrid = getattr(self.banks, "select_hybrid", None)
        try:
            if hybrid is not None:  # the slot pool: a decode step's misses may go to the CPU pool
                gate_up, down, slots, cpu = hybrid(ids)
            else:  # the whole layer's banks
                (gate_up, down, slots), cpu = self.banks.select(ids), None
        except PoolOverflow:
            rows = x.shape[0]
            if rows < 2:
                raise
            half = rows // 2
            self.splits = getattr(self, "splits", 0) + 1
            return torch.cat([self._routed(x[:half], ids[:half].contiguous(), weights[:half].contiguous()),
                              self._routed(x[half:], ids[half:].contiguous(), weights[half:].contiguous())], 0)
        return self.forward_after_select(x, slots, weights, gate_up=gate_up, down=down, cpu=cpu)

    def _row(self, x: torch.Tensor, *linears) -> torch.Tensor:
        """``x`` in the activation dtype -- or as it is, when every reader is a one-row GEMV that rounds it itself."""
        if x.dtype == self.dtype or (_STEP_FUSED and all(linear.one_row(x) for linear in linears)):
            return x
        return x.float().to(self.dtype)

    def latent(self, x: torch.Tensor) -> torch.Tensor:
        """The routed experts' input: the hidden row projected into the latent space (the row the CPU pool reads)."""
        return self.latent_w(self._row(x, self.latent_w))

    def forward_after_select(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                             gate_up: torch.Tensor | None = None, down: torch.Tensor | None = None,
                             cpu=None, partial: torch.Tensor | None = None) -> torch.Tensor:
        """The expert path from the **already selected** ids: the half a captured graph can hold (K15).

        ``forward`` is ``route`` + the tier's ``select`` + this, so a caller that must run the select on the host (a
        CUDA graph cannot hold it) can capture this half on its own and hand it the remapped ids (and the banks, when
        the select returns a different pair than ``self.banks`` holds).
        """
        combined, shared = self.experts(x, ids, weights, gate_up=gate_up, down=down, cpu=cpu)
        return self.finish(combined, shared, partial)

    def experts(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                gate_up: torch.Tensor | None = None, down: torch.Tensor | None = None, cpu=None,
                latent: torch.Tensor | None = None) -> tuple:
        """``(the resident routes' weighted sum, the shared expert's output)``: what the card computes from the
        selected ids alone -- the part a captured step runs *while* the CPU pool computes the missed routes.
        ``latent`` is the latent row when the caller already has it (the captured head computes it for the pool)."""
        x = self._row(x, self.latent_w, self.shared["w1"], self.shared["w3"])
        if latent is None:
            latent = self.latent_w(x)
        # the CPU pool's routes (`cpu` = (host, layer, ids)): submitted before the card's kernels and collected after,
        # so the two overlap; `partial` is the same sum already computed (the captured step's graph input)
        pending = None if cpu is None else (cpu[0], cpu[0].submit(cpu[1], latent, weights, cpu[2]))
        gate_up = self.banks.gate_up if gate_up is None else gate_up
        down = self.banks.down if down is None else down
        # one call on the fused bank returns both halves: rows 0:I are the gate, I:2I the up (a fused
        # mul_mat_id_glu would apply the GLU inside, but its GLUs do not include SiTU)
        both = ggml.mul_mat_id(gate_up, self.gate_up_type, latent, ids)  # [T, k, 2I]
        intermediate = self.args.expert_intermediate_size
        if _FUSED:
            from freetoken.kernel.triton.ernie_rows import situ_glu as situ_rows

            act = situ_rows(both, None, self.args.situ_beta, self.args.situ_linear_beta, out_dtype=self.dtype)
        else:
            gate, up = both[..., :intermediate], both[..., intermediate:]
            act = situ_glu(gate.float(), up.float(), self.args.situ_beta, self.args.situ_linear_beta).to(self.dtype)
        routed = ggml.mul_mat_id(down, self.down_type, act, ids)  # [T, k, latent]
        combined = ggml.moe_weighted_sum(routed, weights.float())
        if pending is not None:
            combined = combined + pending[0].sync(pending[1]).to(combined.dtype)
        if _FUSED:
            shared = self.shared["w2"](situ_rows(self.shared["w1"](x), self.shared["w3"](x), self.args.situ_beta,
                                                 self.args.situ_linear_beta, out_dtype=self.dtype))
        else:
            shared = self.shared["w2"](situ_glu(self.shared["w1"](x), self.shared["w3"](x), self.args.situ_beta,
                                                self.args.situ_linear_beta))
        return combined, shared

    def finish(self, combined: torch.Tensor, shared: torch.Tensor, partial: torch.Tensor | None = None) -> torch.Tensor:
        """The layer's output from the routed sum (plus the CPU pool's ``partial``) and the shared expert."""
        if _FUSED:
            from freetoken.kernel.triton.ernie_rows import norm_rotate

            if _STEP_FUSED and combined.shape[0] == 1 and self.up_w.one_row(combined):
                # one row: the partial's add rides the norm's launch and the shared expert's the up-projection's
                add = None if partial is None else partial.to(combined.dtype)
                return self.up_w(norm_rotate(combined, self.latent_norm, eps=self.args.norm_eps, add=add), add=shared)
            if partial is not None:
                combined = combined + partial.to(combined.dtype)
            return self.up_w(norm_rotate(combined, self.latent_norm, eps=self.args.norm_eps)) + shared
        if partial is not None:
            combined = combined + partial.to(combined.dtype)
        return self.up_w(rms_norm(combined, self.latent_norm, self.args.norm_eps)) + shared


__all__ = ["FixedBank", "GgmlLatentMoE", "PoolOverflow"]
