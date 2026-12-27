"""Mistral 5 Nano MXFP8 activation round-trip / clamped-relu2 kernels for MXFP4 experts.

The routed expert activation contract is the reference W4A8 one:
- dynamic MXFP8 E4M3 values with E8M0 power-of-two scales per 32-wide block, then
  dequantized back to the compute dtype (``reference.quantize_activation_mxfp8``
  bit rule; zero blocks map to scale code 0 and zero values, no 1e-4 floor);
- the MoE clamped squared ReLU variant: ``c = 16 * tanh(x_fp32 / 16)`` cast to
  BF16 before ``relu(c)^2`` (``reference.clamped_relu2(..., round_before_square=True)``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from freetoken.kernel.triton.e4m3_compat import e4m3_native_cx, f32_to_e4m3, round_e4m3

BLOCK = 32


@triton.jit
def _mxfp8_roundtrip_kernel(
    x_ptr,
    o_ptr,
    M,
    K,
    stride_xm,
    stride_xk,
    stride_om,
    stride_ok,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CLAMPED_RELU2: tl.constexpr,
    clamp_scale,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (offs_m < M)[:, None] & (offs_k < K)[None, :]
    x = tl.load(
        x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
        mask=mask, other=0.0,
    ).to(tl.float32)
    if CLAMPED_RELU2:
        # reference MoE variant: fp32 tanh, bf16 cast before relu/square, bf16 result
        c = clamp_scale * libdevice.tanh(x / clamp_scale)
        c = c.to(tl.bfloat16).to(tl.float32)
        c = tl.maximum(c, 0.0)
        x = (c * c).to(tl.bfloat16).to(tl.float32)
    # dynamic MXFP8 E4M3 + E8M0 per 32-value block (reference bit rule)
    amax = tl.max(tl.abs(x), axis=1)
    raw = amax * (1.0 / 448.0)
    bits = raw.to(tl.uint32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF).to(tl.int32)
    mantissa = (bits & 0x7FFFFF).to(tl.int32)
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    code = tl.minimum(exponent + round_up.to(tl.int32), 254)
    zero = code == 0
    scale = tl.where(
        zero, 0.0, (code.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    )
    inv = tl.where(
        zero, 0.0, ((254 - code).to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    )
    q = tl.clamp(x * inv[:, None], -448.0, 448.0)
    if e4m3_native_cx():
        q = f32_to_e4m3(q).to(tl.float32)
    else:
        q = round_e4m3(q)
    y = q * scale[:, None]
    tl.store(
        o_ptr + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok,
        y.to(o_ptr.dtype.element_ty), mask=mask,
    )


def _run(x: torch.Tensor, *, clamped_relu2: bool, clamp_scale: float, block: int = BLOCK, dtype=None) -> torch.Tensor:
    assert block == BLOCK, f"MXFP8 activation block must be {BLOCK}, got {block}"
    *lead, k = x.shape
    assert k % BLOCK == 0, (k, BLOCK)
    x2d = x.reshape(-1, k)
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    m = x2d.shape[0]
    out = torch.empty_like(x2d, dtype=dtype)
    grid = (triton.cdiv(m, 32), k // BLOCK)
    _mxfp8_roundtrip_kernel[grid](
        x2d, out, m, k,
        x2d.stride(0), x2d.stride(1), out.stride(0), out.stride(1),
        BLOCK_M=32, BLOCK_K=BLOCK,
        CLAMPED_RELU2=clamped_relu2, clamp_scale=float(clamp_scale),
        num_warps=4,
    )
    return out.reshape(*lead, k)


def mxfp8_roundtrip(x: torch.Tensor, block: int = BLOCK, dtype=None) -> torch.Tensor:
    """Dynamic MXFP8 block-32 round-trip, output in ``dtype`` (``x``'s, BF16, by default; reference bit rule)."""
    return _run(x, clamped_relu2=False, clamp_scale=16.0, block=block, dtype=dtype)


def clamped_relu2_mxfp8_roundtrip(
    x: torch.Tensor, clamp_scale: float = 16.0, block: int = BLOCK
) -> torch.Tensor:
    """MoE clamped relu2 (bf16 before square) followed by the dynamic MXFP8 round-trip."""
    return _run(x, clamped_relu2=True, clamp_scale=clamp_scale, block=block)


__all__ = ["BLOCK", "mxfp8_roundtrip", "clamped_relu2_mxfp8_roundtrip"]
