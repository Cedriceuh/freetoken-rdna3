"""The FFN: layer 0's dense SiTU-GLU MLP, and the latent MoE with two sigmoid routers and a shared expert (§2.6, §2.7).

The routed experts are **not** parameters of a block: one layer's three stacked banks are 26 GiB dequantized,
so serving reads them through the expert tier (``moe/expert_banks.py``) and ``SparseMoE.forward`` takes an
``expert_of`` lookup it asks for one expert id at a time -- a parity harness dequantizes one expert per call,
so a forward never holds more than the expert it is computing.
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import nn

from .args import Ernie55Args
from .ops import Linear, Weight, rms_norm, situ_glu

# One expert's three projections as the FFN reads them: ``w1``/``w3`` [expert_ff, latent] (gate, up)
# and ``w2`` [latent, expert_ff] (down), i.e. `[out, in]` like every other weight here.
ExpertWeights = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
# One expert id -> its three projections. Serving's expert tier answers this.
ExpertLookup = Callable[[int], ExpertWeights]


# ===================================================================================== FFN (§2.6, §2.7)
class DenseMlp(nn.Module):
    """Layer 0's SiTU-GLU MLP on the hidden width."""

    def __init__(self, args: Ernie55Args) -> None:
        super().__init__()
        self.beta, self.linear_beta = args.situ_beta, args.situ_linear_beta
        self.gate_proj = Linear(args.dense_intermediate_size, args.hidden_size)
        self.up_proj = Linear(args.dense_intermediate_size, args.hidden_size)
        self.down_proj = Linear(args.hidden_size, args.dense_intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(situ_glu(self.gate_proj(x), self.up_proj(x), self.beta, self.linear_beta))


class DualRouter(nn.Module):
    """The two sigmoid routers stacked in one projection: rows ``0:E`` and ``E:2E``, summed per expert (§2.6).

    ``bias`` is the ranking bias (``exp_probs_b``): it orders the experts and never multiplies a weight.
    """

    def __init__(self, experts: int, hidden: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(2 * experts, hidden))
        self.bias = nn.Parameter(torch.empty(experts))


class SharedExpert(nn.Module):
    """The one always-on SiTU-GLU expert, on the hidden width."""

    def __init__(self, args: Ernie55Args) -> None:
        super().__init__()
        self.w1 = Linear(args.expert_intermediate_size, args.hidden_size)
        self.w3 = Linear(args.expert_intermediate_size, args.hidden_size)
        self.w2 = Linear(args.hidden_size, args.expert_intermediate_size)


class SparseMoE(nn.Module):
    """The latent MoE: hidden -> latent, top-10 of 512 routed experts in the latent space, ``routed_norm`` + latent -> hidden, plus the shared expert.

    The routed banks are not parameters here (see the module docstring): ``forward`` asks the
    ``expert_of`` lookup for one expert at a time, so it holds one expert's weights at a time and
    never materializes the layer's three stacked banks.
    """

    def __init__(self, args: Ernie55Args) -> None:
        super().__init__()
        self.num_experts = args.num_experts
        self.top_k = args.num_experts_per_tok
        self.latent = args.latent_size
        self.eps = args.norm_eps
        self.beta, self.linear_beta = args.situ_beta, args.situ_linear_beta
        self.gate = DualRouter(args.num_experts, args.hidden_size)
        self.expert_scale = Weight(args.num_experts)
        self.routed_down_proj = Linear(args.latent_size, args.hidden_size)
        self.routed_up_proj = Linear(args.hidden_size, args.latent_size)
        self.routed_norm = Weight(args.latent_size)
        self.shared_experts = SharedExpert(args)

    def route(self, x: torch.Tensor, trace: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """The selected experts and their weights: ``s = sigmoid(l[:E]) + sigmoid(l[E:])``, ranked with the bias only."""
        experts = self.num_experts
        logits = (x @ self.gate.weight.T).float()
        scores = torch.sigmoid(logits[:, :experts]) + torch.sigmoid(logits[:, experts:])
        ids = torch.argsort(scores + self.gate.bias, dim=-1, descending=True, stable=True)[:, : self.top_k]
        weights = torch.gather(scores, 1, ids)
        # renormalize with a true division after a 1e-20 floor, then the learned per-expert factor
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
        weights = weights * self.expert_scale.weight[ids]
        if trace is not None:
            trace["moe_logits"] = logits.detach()
            trace["moe_ids"] = ids.detach()
            trace["moe_w"] = weights.detach()
        return ids, weights

    def forward(self, x: torch.Tensor, expert_of: ExpertLookup | None, trace: dict | None = None) -> torch.Tensor:
        tokens = x.shape[0]
        latent = self.routed_down_proj(x)
        ids, weights = self.route(x, trace)
        if expert_of is None:
            raise ValueError(
                "the routed experts of an ERNIE layer are not block parameters: pass expert_of=<id -> (w1, w3, w2)> "
                "(the expert tier, PLAN.md P3, answers this lookup in serving)"
            )
        combined = torch.zeros(tokens, self.latent, dtype=latent.dtype, device=latent.device)
        for expert in torch.unique(ids).tolist():
            w1, w3, w2 = expert_of(expert)
            rows, slot = (ids == expert).nonzero(as_tuple=True)
            activation = situ_glu(latent[rows] @ w1.T, latent[rows] @ w3.T, self.beta, self.linear_beta)
            combined.index_add_(0, rows, (activation @ w2.T) * weights[rows, slot][:, None])
        routed = self.routed_up_proj(rms_norm(combined, self.routed_norm.weight, self.eps))
        shared = self.shared_experts.w2(
            situ_glu(self.shared_experts.w1(x), self.shared_experts.w3(x), self.beta, self.linear_beta)
        )
        if trace is not None:
            trace["moe_lat"] = latent.detach()
            trace["moe_combine"] = combined.detach()
            trace["moe_routed"] = routed.detach()
            trace["moe_shared"] = shared.detach()
        return routed + shared


