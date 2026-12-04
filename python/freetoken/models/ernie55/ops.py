"""The small pieces every ERNIE module shares: tensor ops, the two RoPE layouts, the parameter holders.

Used by ``mhc.py``, ``hca.py``, ``attention.py``, ``moe.py`` and ``model.py``; the formulas are SPEC §2.2,
§2.8, §3-1, §3-2, §3-7 and §3-10. The three holders exist because the state dict must be exactly the
loader's: a norm, a mixer, a sink, the APE or a grouped matrix is one ``weight``, a projection is
``Linear``, and the indexer's ``k_norm`` is the one norm with a bias.
"""

from __future__ import annotations

import math

import torch
from torch import nn

F32 = torch.float32
I64 = torch.int64


# ===================================================================================== small ops
def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """``weight * x / sqrt(mean(x^2) + eps)``: eps **inside** the root, every RMSNorm but the mixers' (§3-7)."""
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return y if weight is None else y * weight


def mhc_rms_factor(x: torch.Tensor, eps: float) -> torch.Tensor:
    """``1 / (sqrt(mean(x^2)) + eps)``: the mHC mixers' denominator, eps **outside** the root (§2.2, §3-7)."""
    return 1.0 / (x.square().mean(-1, keepdim=True).sqrt() + eps)


def bf16_round(x: torch.Tensor) -> torch.Tensor:
    """The release's explicit bf16 re-round points (the mHC pre-mix, the head, the compressed row)."""
    return x.to(torch.bfloat16).to(x.dtype)


def situ_glu(gate: torch.Tensor, up: torch.Tensor, beta: float, linear_beta: float) -> torch.Tensor:
    """``[beta tanh(gate/beta) sigmoid(gate)] * [linear_beta tanh(up/linear_beta)]``, betas 4 / 25 (§2.6, §3-10)."""
    return beta * torch.tanh(gate / beta) * torch.sigmoid(gate) * (linear_beta * torch.tanh(up / linear_beta))


def multimax(x: torch.Tensor, ranges: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
    """The head's learned temperature on fp32 logits, one add per term, left to right (§2.8)."""
    y = x + factors[0] * torch.relu(ranges[0] - x)
    y = y + factors[1] * torch.relu(x - ranges[1])
    y = y + factors[2] * torch.relu(ranges[2] - x).square()
    return y + factors[3] * torch.relu(x - ranges[3]).square()


# ===================================================================================== rope
def inv_freq_plain(dim: int, theta: float, dtype: torch.dtype = F32) -> torch.Tensor:
    """``1 / theta^(2i/dim)`` per rotating pair: the MLA-DSA layers' and the indexer's frequencies, no scaling."""
    return 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=dtype) / dim))


def inv_freq_yarn(
    dim: int, theta: float, factor: float, original: int, beta_fast: float, beta_slow: float, dtype: torch.dtype = F32
) -> torch.Tensor:
    """The HCA layers' YaRN frequency map (§2.3, §3-2): dims above the correction range divided by ``factor``,
    a linear ramp between the two bands. A function of the dimension, so it applies at **every** position."""
    # the two correction radii, in the rotation's own units, as vLLM's rope computes them
    def correction(rot: float) -> float:
        return (dim * math.log(original / (rot * 2 * math.pi))) / (2 * math.log(theta))

    low = max(math.floor(correction(beta_fast)), 0)
    high = min(math.ceil(correction(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    base = theta ** (torch.arange(0, dim, 2, dtype=dtype) / dim)
    extrapolated, interpolated = 1.0 / base, 1.0 / (factor * base)
    ramp = ((torch.arange(dim // 2, dtype=dtype) - low) / (high - low)).clamp(0, 1)
    return interpolated * ramp + extrapolated * (1 - ramp)


def rope_gptj(x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """GPT-J (interleaved) rotation of the last dim's pairs ``(x[2i], x[2i+1])`` at ``pos`` (§3-1).

    ``x`` is ``[T, ..., d]`` and ``pos`` ``[T]``. ``inverse`` rotates by ``-angle``: the HCA layer's
    de-rotation of its output, which is what lets head mixing commute with the rotation (§2.3).
    """
    angle = pos.to(inv.dtype)[:, None] * inv[None, :]
    cos, sin = torch.cos(angle), torch.sin(angle)
    if inverse:
        sin = -sin
    shape = [x.shape[0]] + [1] * (x.dim() - 2) + [inv.shape[0]]
    cos, sin = cos.reshape(shape), sin.reshape(shape)
    even, odd = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = even * cos - odd * sin
    out[..., 1::2] = even * sin + odd * cos
    return out


def rope_neox(x: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """NeoX (split-half) rotation, pairs ``(x[i], x[i + d/2])``: the **indexer's** layout, not the attention's."""
    angle = pos.to(inv.dtype)[:, None] * inv[None, :]
    cos, sin = torch.cos(angle), torch.sin(angle)
    shape = [x.shape[0]] + [1] * (x.dim() - 2) + [inv.shape[0]]
    cos, sin = cos.reshape(shape), sin.reshape(shape)
    half = x.shape[-1] // 2
    first, second = x[..., :half], x[..., half:]
    return torch.cat([first * cos - second * sin, second * cos + first * sin], -1)


# ===================================================================================== nn primitives
class Weight(nn.Module):
    """A module whose state dict is the loader's single ``weight``: a norm, a mixer, a sink, the APE, a grouped matrix."""

    def __init__(self, *shape: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(*shape))


class Linear(nn.Module):
    """A projection, stored ``[out, in]`` as the GGUF delivers it (§1.3): ``x @ W.T``."""

    def __init__(self, out_features: int, in_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T


class AffineNorm(nn.Module):
    """The indexer's ``k_norm``: a LayerNorm with a bias, unlike every other norm of this model (§3-14)."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size))
        self.bias = nn.Parameter(torch.empty(size))


__all__ = [
    "F32",
    "I64",
    "Linear",
    "Weight",
    "bf16_round",
    "inv_freq_plain",
    "inv_freq_yarn",
    "mhc_rms_factor",
    "multimax",
    "rms_norm",
    "rope_gptj",
    "rope_neox",
    "situ_glu",
]
