"""mHC: the four residual streams' mixers, the Sinkhorn, and the head's stream reduce (SPEC §2.2, §3-6, §3-7).

``pre`` collapses the streams and yields the half-layer's post-mix and combination, ``post`` writes a
half-layer's output back into all four, and ``head`` reduces them for the final norm with the *other*
denominator (``rsqrt(mean + eps)``, not ``1/(sqrt(mean) + eps)``).
"""

from __future__ import annotations

import torch

from .ops import bf16_round, mhc_rms_factor


# ===================================================================================== mHC (§2.2)
def mhc_mix_inputs(streams: torch.Tensor, fn: torch.Tensor, *, mult: int, eps: float) -> torch.Tensor:
    """The mixer's ``mixes`` [T, 2*mult + mult^2]: ``(flat @ Fn.T) * 1/(sqrt(mean(flat^2)) + eps)``.

    Split out so the served layer can hand the same 24 numbers to a kernel instead of recomputing them (K13):
    the eager path and the card read one formula, and only the 4-wide arithmetic after it is duplicated.
    """
    flat = streams.reshape(streams.shape[0], mult * streams.shape[-1]).float()
    return (flat @ fn.T) * mhc_rms_factor(flat, eps)


def mhc_mixes_from_inputs(
    mixes: torch.Tensor,
    base: torch.Tensor,
    scale: torch.Tensor,
    *,
    mult: int,
    eps: float,
    iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The half-layer's 4-wide bookkeeping given ``mixes``: the pre mix, the post mix and the Sinkhorn combination.

    The combination is indexed ``B[in, out]``, whose mix is ``R @ B.T`` - ``R @ B`` is silently wrong. The Sinkhorn
    runs 20 alternating column/row normalizations with ``eps`` in every division (a column sums to 1 after the first,
    a row after each pair). ``kernel/triton/ernie_mhc.bookkeeping`` is this function's card twin (K13).
    """
    tokens = mixes.shape[0]
    pre = torch.sigmoid(mixes[:, :mult] * scale[0] + base[:mult]) + eps
    post = torch.sigmoid(mixes[:, mult : 2 * mult] * scale[1] + base[mult : 2 * mult]) * 2.0
    combination = (mixes[:, 2 * mult :] * scale[2] + base[2 * mult :]).view(tokens, mult, mult)
    mix = torch.softmax(combination, dim=-1) + eps
    mix = mix / (mix.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        mix = mix / (mix.sum(-1, keepdim=True) + eps)
        mix = mix / (mix.sum(-2, keepdim=True) + eps)
    return pre, post, mix


def mhc_mixes(
    streams: torch.Tensor,
    fn: torch.Tensor,
    base: torch.Tensor,
    scale: torch.Tensor,
    *,
    mult: int,
    eps: float,
    iters: int,
    trace: dict | None = None,
    prefix: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The half-layer's 4-wide bookkeeping: the pre mix [T, streams], the post mix [T, streams], the combination [T, in, out].

    The mixer is stored ``[mixes, flat]`` and read ``x @ Fn.T`` (never transposed again, §3-6). This is the eager
    reference the served layer's kernel is measured against (K13), and its two halves are shared with it.
    """
    mixes = mhc_mix_inputs(streams, fn, mult=mult, eps=eps)
    pre, post, mix = mhc_mixes_from_inputs(mixes, base, scale, mult=mult, eps=eps, iters=iters)
    if trace is not None:
        trace[f"{prefix}mixes"] = mixes.detach()
        trace[f"{prefix}pre"] = pre.detach()
        trace[f"{prefix}post_mix"] = post.detach()
        trace[f"{prefix}comb"] = mix.detach()
    return pre, post, mix


def mhc_pre(
    streams: torch.Tensor,
    fn: torch.Tensor,
    base: torch.Tensor,
    scale: torch.Tensor,
    *,
    mult: int,
    eps: float,
    iters: int,
    trace: dict | None = None,
    prefix: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``pre(R)``: the half-layer's collapsed input (bf16 re-rounded), the post-mix and the stream combination."""
    pre, post, mix = mhc_mixes(
        streams, fn, base, scale, mult=mult, eps=eps, iters=iters, trace=trace, prefix=prefix
    )
    x_in = (pre.unsqueeze(-1) * streams).sum(1)
    if trace is not None:
        trace[f"{prefix}x_in"] = x_in.detach()
    return bf16_round(x_in), post, mix


def mhc_post(streams: torch.Tensor, y: torch.Tensor, post: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
    """``R'[t, j] = post[j] * y[t] + sum_k B[t, k, j] * R[t, k]``: the half-layer's output written into every stream."""
    return post.unsqueeze(-1) * y.unsqueeze(1) + torch.einsum("tkj,tkh->tjh", mix, streams)


def mhc_head(
    streams: torch.Tensor, fn: torch.Tensor, base: torch.Tensor, scale: torch.Tensor, *, eps: float
) -> torch.Tensor:
    """The head's stream reduce: the **other** denominator, ``rsqrt(mean + eps)``, and no bias-free eps (§2.2, §3-7)."""
    tokens = streams.shape[0]
    flat = streams.reshape(tokens, -1).float()
    mixes = (flat @ fn.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
    pre = torch.sigmoid(mixes * scale[0] + base) + eps
    return bf16_round((pre.unsqueeze(-1) * streams).sum(1))


