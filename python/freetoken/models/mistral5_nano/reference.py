"""Pure-torch CPU reference for Mistral 5 Nano (mistral_large5).

The parity oracle for the port (P0/P1): the formulas are transcribed from the
Mistral reference vLLM implementation extracted in
``work/mistral5-nano/REFERENCE-VLLM.md`` (sections 2-5, 7) and
``NOTES-precision.md``. Everything runs on CPU tensors; there are no kernels, no
distributed code and no engine dependencies. Dtypes follow the reference where it
matters (fp32 accumulation and modulation, bf16 round-trips at the stream/norm/GEMM
boundaries); the helpers are deliberately small and inspectable so tests can check
them against hand-computed values and the GPU path can be compared to them later.

N0.7a covers the shared precision helpers, wide residual, embedding/final head,
clamped squared ReLU and the dense FFN. GDP (N0.7b), SDSA (N0.7c), MoE (N0.7d) and
the assembled model (N0.7e) extend this module.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# E2M1 (MXFP4) value table, indexed by the 4-bit code (sign bit 3).
E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
MXFP8_DTYPE = torch.float8_e4m3fn


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """RMSNorm: cast x to the weight dtype, normalize in fp32, scale by weight, cast back.

    Matches vLLM's RMSNorm kernel on the Mistral Large 5 path (wide_residual.py
    ``_rms_norm_store``): variance is the mean of x^2 over the last dim.
    """
    xw = x.to(weight.dtype).float()
    variance = (xw * xw).mean(dim=-1, keepdim=True)
    out = xw * torch.rsqrt(variance + eps) * weight.float()
    return out.to(weight.dtype)


# ---------------------------------------------------------------------------
# Wide residual (3 streams; reference wide_residual.py, model.py)
# ---------------------------------------------------------------------------

def wide_residual_read(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Mix the streams to one hidden vector and apply the pre-branch RMSNorm.

    ``streams`` is [..., num_streams * H] (stream-major flattened); ``read_logit``
    is [num_streams] fp32. Fused-kernel order: sigmoid in fp32, factor rounded to
    the stream dtype, fp32 FMA accumulation, then RMSNorm on the norm weight dtype.
    """
    n_streams = read_logit.shape[0]
    residuals = streams.unflatten(-1, (n_streams, -1))
    factors = torch.sigmoid(read_logit.float()).to(streams.dtype).float()
    mix = torch.zeros(residuals.shape[:-2] + (residuals.shape[-1],), dtype=torch.float32, device=streams.device)
    for s in range(n_streams):
        mix = mix + factors[s] * residuals[..., s, :].float()
    return rms_norm(mix.to(norm_weight.dtype), norm_weight, eps)


def wide_residual_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float = 0.1,
) -> torch.Tensor:
    """Write one branch update into every stream.

    ``Y_k = retention_k * X_k + 2 * sigmoid(write_logit_k) * U`` with
    ``retention_k = 1 - max_forget * sigmoid(-retention_logit_k)``. The fused kernel
    keeps the factors and the update in fp32 and rounds the new stream to the stream
    dtype (``_fused_wide_read_rms_norm_kernel``).
    """
    n_streams = write_logit.shape[0]
    residuals = streams.unflatten(-1, (n_streams, -1))
    write = 2.0 * torch.sigmoid(write_logit.float())
    retention = 1.0 - max_forget * torch.sigmoid(-retention_logit.float())
    view = (1,) * (residuals.ndim - 2) + (n_streams, 1)
    new = (
        residuals.float() * retention.to(torch.float32).view(view)
        + update.float().unsqueeze(-2) * write.view(view)
    )
    return new.to(streams.dtype).flatten(-2)


def wide_residual_readout(
    streams: torch.Tensor,
    readout_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Final stream mix + RMSNorm (``WideResidualReadout.read_normed``)."""
    return wide_residual_read(streams, readout_logit, norm_weight, eps)


# ---------------------------------------------------------------------------
# Activations and dense non-gated FFN
# ---------------------------------------------------------------------------

def clamped_relu2(
    x: torch.Tensor,
    clamp_scale: float = 16.0,
    *,
    round_before_square: bool = False,
) -> torch.Tensor:
    """``relu(clamp_scale * tanh(x.float() / clamp_scale))^2`` cast back to x's dtype.

    Dense/shared kernel path (``mlp.py``): fp32 tanh+square, one cast at the end.
    ``round_before_square=True`` is the MoE Triton fallback variant (cast to bf16
    before relu2); the two can differ by a bf16 rounding step and are kept
    selectable until the P2 parity check pins which path the served model matches.
    """
    c = clamp_scale * torch.tanh(x.float() / clamp_scale)
    if round_before_square:
        xd = x.dtype
        c = c.to(xd)
        out = torch.relu(c).square()
        return out.to(xd)
    out = torch.relu(c).square()
    return out.to(x.dtype)


# ---------------------------------------------------------------------------
# MXFP8 E4M3 + E8M0 helpers (qscale_weight / dense GEMM path)
# ---------------------------------------------------------------------------

def mxfp8_scale_exponents(scale: torch.Tensor) -> torch.Tensor:
    """F32 (or E8M0) block scales -> E8M0 uint8 exponents.

    Power-of-two, positive scales: IEEE-754 exponent field; raises ValueError on
    anything else (reference ``mxfp8_scale_exponents`` asserts on CPU).
    """
    if scale.dtype == torch.uint8:
        return scale
    scale_f32 = scale.float().contiguous()
    bits = scale_f32.view(torch.int32)
    if not torch.all((bits & 0x807FFFFF) == 0):
        raise ValueError("MXFP8 weight scales must be positive powers of 2")
    exp = (bits >> 23) & 0xFF
    if not torch.all((exp >= 1) & (exp <= 254)):
        raise ValueError("MXFP8 scale exponent out of E8M0 range")
    return exp.to(torch.uint8)


def e8m0_to_float32(e8m0: torch.Tensor) -> torch.Tensor:
    """E8M0 uint8 codes -> float32 values (code 0 -> 0, else 2^(code-127))."""
    e = e8m0.to(torch.int32)
    zero = e == 0
    scale = (e << 23).view(torch.float32)
    return torch.where(zero, torch.zeros_like(scale), scale)


def quantize_weight_to_mxfp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16 weight with its checkpoint block scale to E4M3 + E8M0.

    ``scale`` is [m, n] (1 x 32 blocks) F32 or E8M0 uint8; the weight is
    [m*bm, n*bn]; values are divided by the block scale, clamped to +-448 and
    rounded to e4m3fn (RTNE). Mirrors reference ``quantize_weight_to_mxfp8``.
    """
    m, n = scale.shape
    assert weight.ndim == 2 and weight.shape[0] % m == 0 and weight.shape[1] % n == 0, (
        f"weight {tuple(weight.shape)} does not align with scale {tuple(scale.shape)}"
    )
    if scale.dtype == torch.uint8:
        e8m0 = scale
        scale_f32 = e8m0_to_float32(scale)
    else:
        e8m0 = mxfp8_scale_exponents(scale)
        scale_f32 = scale.float()
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    scaled = (
        weight.float().view(m, bm, n, bn) / scale_f32.view(m, 1, n, 1)
    ).reshape_as(weight)
    finfo = torch.finfo(MXFP8_DTYPE)
    qweight = scaled.clamp(finfo.min, finfo.max).to(MXFP8_DTYPE)
    return qweight, e8m0


def dequantize_mxfp8_f32(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """E4M3 weight + block scale (F32 or E8M0, shape [m,n]) -> float32 [rows, cols]."""
    scale_f32 = scale.float() if scale.dtype != torch.uint8 else e8m0_to_float32(scale)
    m, n = scale_f32.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    out = weight.float().view(m, bm, n, bn) * scale_f32.view(m, 1, n, 1)
    return out.reshape_as(weight)


def dequantize_fp8_weight_to_bf16(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Reference ``dequantize_fp8_weight_to_bf16``: block-scale in float32, return bf16."""
    return dequantize_mxfp8_f32(weight, scale).to(torch.bfloat16)


def quantize_activation_mxfp8(
    x: torch.Tensor, block: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-32-block MXFP8 activation quant: E4M3 values + E8M0 scale [..., K/32].

    Scale = ceil_pow2(amax_block / 448) using the reference kernel's float-bit rule
    (non-power-of-two amax rounds up; zero block -> scale code 0 and zero values);
    values clamp to +-448 then cast e4m3fn (RTNE).
    """
    *lead, k = x.shape
    assert k % block == 0, f"MXFP8 activation K={k} is not a multiple of {block}"
    xf = x.float().reshape(*lead, k // block, block)
    amax = xf.abs().amax(dim=-1)
    bits = (amax * (1.0 / 448.0)).contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = torch.clamp(exponent + round_up.to(torch.int32), max=254).to(torch.uint8)
    inv = torch.where(
        e8m0 == 0,
        torch.zeros_like(amax),
        ((254 - e8m0.to(torch.int32)) << 23).view(torch.float32),
    )
    q = (xf * inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(MXFP8_DTYPE)
    return q.reshape_as(x), e8m0


def dequantize_activation_mxfp8(q: torch.Tensor, e8m0: torch.Tensor, block: int = 32) -> torch.Tensor:
    """E4M3 activation [..., K] + block scales [..., K/32] -> float32."""
    *lead, k = q.shape
    scale = e8m0_to_float32(e8m0).reshape(*lead, k // block, 1)
    return (q.float().reshape(*lead, k // block, block) * scale).reshape(q.shape)


def linear_bf16(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Dense linear from the stored bf16 weights: fp32 accumulate, bf16 output."""
    return F.linear(x.float(), weight.float()).to(torch.bfloat16)


def linear_mxfp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    qscale_weight: torch.Tensor,
    *,
    block: int = 32,
) -> torch.Tensor:
    """Dense linear as the reference serves it: W8A8 MXFP8 with fp32 accumulate, bf16 out.

    ``weight`` is the stored BF16 weight, ``qscale_weight`` its F32/E8M0 1x32 block
    scale. Weight and activations are rounded to e4m3 with block scales, then the
    products accumulate in fp32 (exact fp8 value * scale, no bf16 round-trip).
    """
    q_w, e_w = quantize_weight_to_mxfp8(weight, qscale_weight)
    w_vals = dequantize_mxfp8_f32(q_w, e_w)
    q_x, e_x = quantize_activation_mxfp8(x, block=block)
    x_vals = dequantize_activation_mxfp8(q_x, e_x, block=block)
    return F.linear(x_vals, w_vals).to(torch.bfloat16)


def linear_dense(
    x: torch.Tensor,
    weight: torch.Tensor,
    qscale_weight: torch.Tensor | None = None,
    *,
    mxfp8: bool = False,
) -> torch.Tensor:
    if mxfp8:
        if qscale_weight is None:
            raise ValueError("MXFP8 dense linear needs the checkpoint qscale_weight")
        return linear_mxfp8(x, weight, qscale_weight)
    return linear_bf16(x, weight)


def dense_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    qscale1: torch.Tensor | None = None,
    qscale2: torch.Tensor | None = None,
    *,
    mxfp8: bool = False,
    clamp_scale: float = 16.0,
    round_before_square: bool = False,
) -> torch.Tensor:
    """Non-gated clamped squared-ReLU FFN: ``w2(clamped_relu2(w1(x)))``."""
    h = linear_dense(x, w1, qscale1, mxfp8=mxfp8)
    h = clamped_relu2(h, clamp_scale, round_before_square=round_before_square)
    return linear_dense(h, w2, qscale2, mxfp8=mxfp8)


# ---------------------------------------------------------------------------
# Routed-expert MXFP4 dequant (shared with N0.7d)
# ---------------------------------------------------------------------------

def dequantize_mxfp4_e8m0(
    packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize packed MXFP4 (E2M1 nibbles) with E8M0 scales.

    ``packed`` is ``[..., N, K/2]`` uint8 (low nibble = even K, high nibble = odd K)
    and ``scale`` is ``[..., N, K/32]`` uint8 (E8M0 per 32 K values; value =
    2^(code-127)). Returns ``[..., N, K]`` in ``out_dtype`` (default float32;
    intermediate values are exact float32 before the optional cast).
    """
    assert packed.dtype == torch.uint8 and scale.dtype == torch.uint8
    *lead, n, half_k = packed.shape
    k = half_k * 2
    assert scale.shape[:-1] == packed.shape[:-1] and scale.shape[-1] == k // 32, (
        f"MXFP4 scale {tuple(scale.shape)} does not match packed {tuple(packed.shape)}"
    )
    lut = E2M1_LUT.to(device=packed.device)
    lo = lut[(packed & 0x0F).to(torch.long)]
    hi = lut[((packed >> 4) & 0x0F).to(torch.long)]
    vals = torch.empty(*lead, n, k, dtype=torch.float32, device=packed.device)
    vals[..., 0::2] = lo
    vals[..., 1::2] = hi
    group = torch.exp2(scale.to(torch.float32) - 127.0)
    vals = vals.reshape(*lead, n, scale.shape[-1], 32) * group.unsqueeze(-1)
    return vals.reshape(*lead, n, k).to(out_dtype)


# ---------------------------------------------------------------------------
# GDP mixer (Mistral's Gated DeltaProduct; reference gdp.py / gdp_log_decay.py)
# ---------------------------------------------------------------------------

def causal_conv1d_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Depthwise causal conv1d width K + SiLU (Mistral GDP q|k|v conv).

    ``x`` is [T, C] (bf16), ``weight`` [C, K] (bf16; column 0 is the oldest lag
    ``x[t-K+1]``, column K-1 the current token ``x[t]``), ``state`` [C, K-1] is the
    previous raw inputs, oldest to newest. Products and SiLU are fp32; output and
    returned state are stored in x's dtype (the conv state dtype is the model dtype).
    """
    k = weight.shape[1]
    assert k >= 1 and x.ndim == 2 and x.shape[1] == weight.shape[0]
    prev = (
        torch.zeros(x.shape[1], k - 1, dtype=x.dtype, device=x.device)
        if state is None
        else state.to(x.dtype)
    )
    assert prev.shape == (x.shape[1], k - 1)
    raw = torch.cat([prev.transpose(0, 1), x], dim=0)  # [T + K - 1, C], oldest -> newest
    # x[t-K+1+j] for j = 0..K-1 maps to raw[t + j] (raw[t] is x[t-K+1]).
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
    for j in range(k):
        out = out + raw[j : j + x.shape[0]].float() * weight[:, j].float().unsqueeze(0)
    out = out * torch.sigmoid(out)  # SiLU in fp32
    new_state = raw[-(k - 1) :].transpose(0, 1).contiguous() if k > 1 else prev
    return out.to(x.dtype), new_state.to(x.dtype)


def gdp_log_decay(
    decay_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None = None,
) -> torch.Tensor:
    """GDP log decay ``-exp(A_log) * softplus(decay + dt_bias)`` in fp32.

    ``softplus`` uses the FLA threshold: linear above x > 20, else log1p(exp(x)).
    ``lower_bound`` is optional (None for Mistral 5 Nano, whose GDP has no clamp).
    """
    x = decay_logits.float() + dt_bias.float()
    softplus = torch.where(x <= 20.0, torch.log1p(torch.exp(x.clamp(max=20.0))), x)
    log_decay = -torch.exp(a_log.float()) * softplus
    if lower_bound is not None:
        log_decay = torch.clamp(log_decay, min=lower_bound)
    return log_decay


def gdp_group_norm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    *,
    group_size: int,
    eps: float = 1e-5,
) -> torch.Tensor:
    """RMSNormGated(group_size, norm_before_gate=False, activation=silu), static torch path.

    ``out = rmsnorm_groups(x.float() * silu(gate.float())) * weight.float()`` with
    the variance over each ``group_size`` chunk; result cast to ``x.dtype``.
    """
    xf = x.float() * F.silu(gate.float())
    *lead, width = xf.shape
    assert width % group_size == 0, (width, group_size)
    xg = xf.reshape(*lead, width // group_size, group_size)
    variance = xg.pow(2).mean(dim=-1, keepdim=True)
    x_normed = (xg * torch.rsqrt(variance + eps)).reshape(*lead, width)
    return (x_normed * weight.float()).to(x.dtype)


def gdp_delta_product(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated DeltaProduct recurrence, one sequential pass over tokens and Householder steps.

    ``q``: [T, H, Dk] raw (normalized here, eps 1e-6, scaled by Dk**-0.5);
    ``k``: [T, H, nhh, Dk] raw; ``v``: [T, H, nhh, Dv]; ``g``: [T, H] fp32 log decay;
    ``beta``: [T, H, nhh] fp32 update strengths; ``state``: [H, Dv, Dk] fp32 initial
    state (shared by all heads; scalar reference for tests), or None for zero state.

    Per token: decay the state once (``exp(g)``), then ``nhh`` delta steps
    ``S <- S + beta_hh * (v_hh - S @ k_hh) outer k_hh``; after the last step read
    with the normalized/scaled q. Returns (out fp32 [T, H, Dv], final state fp32).
    Normalization and accumulation are fp32 (the FLA recurrent kernel path).
    """
    t_len, n_heads, nhh, dk = k.shape
    dv = v.shape[-1]
    assert q.shape == (t_len, n_heads, dk)
    assert v.shape == (t_len, n_heads, nhh, dv)
    assert g.shape == (t_len, n_heads) and beta.shape == (t_len, n_heads, nhh)
    qn = q.float() / torch.sqrt(q.float().pow(2).sum(-1, keepdim=True) + 1e-6)
    qn = qn * (dk ** -0.5)
    kn = k.float() / torch.sqrt(k.float().pow(2).sum(-1, keepdim=True) + 1e-6)
    s = (
        torch.zeros(n_heads, dv, dk, dtype=torch.float32, device=q.device)
        if state is None
        else state.float().clone()
    )
    out = torch.zeros(t_len, n_heads, dv, dtype=torch.float32, device=q.device)
    for t in range(t_len):
        s = s * torch.exp(g[t].float()).view(n_heads, 1, 1)
        for hh in range(nhh):
            k_t = kn[t, :, hh, :]  # [H, Dk]
            v_t = v[t, :, hh, :].float()  # [H, Dv]
            beta_t = beta[t, :, hh].float().view(n_heads, 1)
            pred = torch.einsum("hvk,hk->hv", s, k_t)
            delta = beta_t * (v_t - pred)
            s = s + delta.unsqueeze(-1) * k_t.unsqueeze(-2)
        out[t] = torch.einsum("hvk,hk->hv", s, qn[t])
    return out, s


def gdp_mixer(
    x: torch.Tensor,
    *,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wo_gate: torch.Tensor,
    w_beta: torch.Tensor,
    w_decay: torch.Tensor,
    q_conv1d: torch.Tensor,
    k_conv1d: torch.Tensor,
    v_conv1d: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    o_norm: torch.Tensor,
    wo: torch.Tensor,
    num_heads: int,
    num_householder: int = 3,
    head_k_dim: int = 128,
    head_v_dim: int = 64,
    eps: float = 1e-5,
    conv_kernel_dim: int = 4,
    state: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Whole GDP mixer for one sequence, mirroring the checkpoint weights and reference order.

    Checkpoint params: ``wq`` [H*Dk, hidden], ``wk`` [H*nhh*Dk, hidden], ``wv``
    [H*nhh*Dv, hidden], ``wo_gate`` [H*Dv, hidden], ``w_beta`` [H*nhh, hidden],
    ``w_decay`` [H, hidden], ``q/k/v_conv1d`` [channels, conv_kernel_dim], ``A_log``
    and ``dt_bias`` [H], ``o_norm`` [H*Dv], ``wo`` [hidden, H*Dv]. All linear
    weights are BF16 (no qscale); projections are BF16 GEMMs.

    Returns a dict: ``output`` [T, hidden] bf16, ``state`` [H, Dv, Dk] fp32,
    ``conv_state`` [conv_dim, K-1] bf16.
    """
    t_len, hidden = x.shape
    assert hidden == wq.shape[1]
    q_raw = linear_bf16(x, wq)  # [T, H*Dk]
    k_raw = linear_bf16(x, wk)  # [T, H*nhh*Dk]
    v_raw = linear_bf16(x, wv)  # [T, H*nhh*Dv]
    gate = linear_bf16(x, wo_gate)  # [T, H*Dv]

    conv_weight = torch.cat([q_conv1d, k_conv1d, v_conv1d], dim=0).to(torch.bfloat16)
    assert conv_weight.shape[1] == conv_kernel_dim
    raw = torch.cat([q_raw, k_raw, v_raw], dim=-1)
    if conv_state is None:
        conv_state_in = torch.zeros(
            raw.shape[1], conv_kernel_dim - 1, dtype=torch.bfloat16, device=x.device
        )
    else:
        conv_state_in = conv_state
    mixed, new_conv_state = causal_conv1d_silu(raw, conv_weight, conv_state_in)
    q_dim = num_heads * head_k_dim
    k_dim = num_heads * num_householder * head_k_dim
    v_dim = num_heads * num_householder * head_v_dim
    q_c, k_c, v_c = mixed.split([q_dim, k_dim, v_dim], dim=-1)
    q = q_c.view(t_len, num_heads, head_k_dim)
    k = k_c.view(t_len, num_heads, num_householder, head_k_dim)
    v = v_c.view(t_len, num_heads, num_householder, head_v_dim)

    decay_logits = linear_bf16(x, w_decay)  # [T, H] bf16
    beta_logits = linear_bf16(x, w_beta).view(t_len, num_heads, num_householder)
    g = gdp_log_decay(decay_logits, A_log, dt_bias)
    beta = torch.sigmoid(beta_logits.float())

    core, new_state = gdp_delta_product(q, k, v, g, beta, state=state)
    # The FLA/Cake kernel stores output in the hidden/state buffer dtype (bf16)
    # before the gated RMSNorm reads it.
    core_bf = core.to(torch.bfloat16).reshape(t_len, num_heads * head_v_dim)
    normed = gdp_group_norm_gated(
        core_bf, gate, o_norm, group_size=head_v_dim, eps=eps
    )
    output = linear_bf16(normed, wo)
    return {"output": output, "state": new_state, "conv_state": new_conv_state}


# ---------------------------------------------------------------------------
# SDSA sparse MQA + DSA indexer + fp8_ds_mla KV rows (reference sparse_mqa.py,
# indexer.py, sparse_mqa_fp8_cache.py, sparse_mqa_triton.py)
# ---------------------------------------------------------------------------

def layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Mean/variance LayerNorm in fp32 with weight+bias, cast back to x's dtype."""
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    centered = xf - mean
    var = centered.pow(2).mean(dim=-1, keepdim=True)
    out = centered * torch.rsqrt(var + eps) * weight.float() + bias.float()
    return out.to(x.dtype)


def fp8_pow2_scale(amax: torch.Tensor, amax_floor: float = 0.0, fp8_max: float = 448.0):
    """Ceil-power-of-two FP8 scale and zero-safe reciprocal (reference `_ue8m0_scale_from_amax`).

    Uses the kernel's float-bit rounding: ``bits = (bits(amax/448) + 0x7FFFFF) & 0x7F800000``;
    amax below the floor (or zero) yields scale 0 and reciprocal 0.
    """
    a = torch.maximum(amax.float(), torch.full_like(amax.float(), float(amax_floor)))
    raw = a / fp8_max
    bits = raw.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    scale_bits = (bits + 0x7FFFFF) & 0x7F800000
    scale = scale_bits.to(torch.int32).view(torch.float32)
    inv = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
    return scale, inv


def quantize_fp8_block(
    x: torch.Tensor,
    *,
    block: int = 128,
    amax_floor: float = 0.0,
    fp8_max: float = 448.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-``block``-element FP8 E4M3 quant of the last dim with ceil-pow2 scales.

    Returns (codes float8_e4m3fn [*, K], scale fp32 [*, K/block]); values are
    clamped to +-448 before the cast (RTNE). Blocks whose amax <= floor get scale
    0 and zero codes.
    """
    *lead, k = x.shape
    assert k % block == 0, (k, block)
    xf = x.float().reshape(*lead, k // block, block)
    amax = xf.abs().amax(dim=-1)
    scale, inv = fp8_pow2_scale(amax, amax_floor, fp8_max)
    q = (xf * inv.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(MXFP8_DTYPE)
    return q.reshape(*lead, k), scale


FP8_DS_MLA_ROW_BYTES = 528
INDEXER_ROW_BYTES = 132


def write_fp8_ds_mla_rows(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> torch.Tensor:
    """Quantize K/V [tokens, 256] into fp8_ds_mla uint8 rows [tokens, 528].

    Row layout: K e4m3 (256 bytes) | V e4m3 (256 bytes) | 4 fp32 power-of-two
    scales (2 per 128-element K group, then 2 per 128-element V group).
    """
    assert key.ndim == 2 and key.shape[-1] == 256 and value.shape == key.shape
    n = key.shape[0]
    rows = torch.zeros(n, FP8_DS_MLA_ROW_BYTES, dtype=torch.uint8, device=key.device)
    if n == 0:
        return rows
    qk, sk = quantize_fp8_block(key, block=128, amax_floor=448.0 * scale_floor)
    qv, sv = quantize_fp8_block(value, block=128, amax_floor=448.0 * scale_floor)
    rows[:, :256] = qk.contiguous().view(torch.uint8)
    rows[:, 256:512] = qv.contiguous().view(torch.uint8)
    scales = torch.cat([sk, sv], dim=-1).to(torch.float32).contiguous()
    rows[:, 512:528] = scales.view(torch.uint8)
    return rows


def read_fp8_ds_mla_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dequantize fp8_ds_mla rows [tokens, 528] -> (K fp32 [T,256], V fp32 [T,256], scales fp32 [T,4])."""
    assert rows.dtype == torch.uint8 and rows.shape[-1] == FP8_DS_MLA_ROW_BYTES
    n = rows.shape[0]
    k_codes = rows[:, :256].contiguous().view(torch.float8_e4m3fn).float()
    v_codes = rows[:, 256:512].contiguous().view(torch.float8_e4m3fn).float()
    scales = rows[:, 512:528].contiguous().view(torch.float32)
    sk = scales[:, :2].reshape(n, 2, 1)
    sv = scales[:, 2:].reshape(n, 2, 1)
    k = (k_codes.reshape(n, 2, 128) * sk).reshape(n, 256)
    v = (v_codes.reshape(n, 2, 128) * sv).reshape(n, 256)
    return k, v, scales


def write_indexer_k_rows(
    k_normed: torch.Tensor,
    *,
    amax_floor: float = 0.0,
) -> torch.Tensor:
    """Quantize indexer keys (LayerNorm output [T,128]) to 132-byte uint8 rows.

    The fused reference kernel casts the LayerNorm result to the key dtype (bf16)
    before quantizing; this helper does the same. Row = 128 e4m3 bytes + 4-byte
    fp32 per-token scale (power of two).
    """
    assert k_normed.ndim == 2 and k_normed.shape[-1] == 128
    xf = k_normed.to(torch.bfloat16).float()
    q, scale = quantize_fp8_block(xf, block=128, amax_floor=amax_floor)
    rows = torch.zeros(k_normed.shape[0], INDEXER_ROW_BYTES, dtype=torch.uint8, device=k_normed.device)
    rows[:, :128] = q.contiguous().view(torch.uint8)
    rows[:, 128:132] = scale.to(torch.float32).contiguous().view(torch.uint8)
    return rows


def read_indexer_k_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Read 132-byte indexer key rows -> (codes float32 [T,128], scale fp32 [T]).

    Codes are NOT multiplied by the scale: the indexer score applies the per-token
    scale outside the dot product.
    """
    assert rows.dtype == torch.uint8 and rows.shape[-1] == INDEXER_ROW_BYTES
    codes = rows[:, :128].contiguous().view(torch.float8_e4m3fn).float()
    scale = rows[:, 128:132].contiguous().view(torch.float32).reshape(-1)
    return codes, scale


def sdsa_indexer(
    hidden: torch.Tensor,
    *,
    q_input_norm_weight: torch.Tensor,
    q_input_norm_bias: torch.Tensor,
    wq_b: torch.Tensor,
    qscale_wq_b: torch.Tensor | None = None,
    wk: torch.Tensor,
    weights_proj: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    n_heads: int = 4,
    head_dim: int = 128,
    weights_scale: float | None = None,
    q_amax_floor: float = 0.0,
    k_amax_floor: float = 0.0,
    norm_eps: float = 1e-6,
    hidden_norm_eps: float | None = None,
    mxfp8_wq_b: bool = True,
    fp8: bool = True,
) -> dict[str, torch.Tensor]:
    """Whole per-layer DSA indexer over one sequence's hidden states [T, hidden].

    Mirrors MistralLarge5Indexer.forward (fused FP8 path): LayerNorm(3072) -> wq_b
    (4x128) for q; wk (128) -> LayerNorm(128) for k; weights_proj (4) weights;
    per-(token,head) and per-token ceil-pow2 FP8 quant; weights_out =
    weights * q_scale * 1/sqrt(128*4); causal logits
    ``sum_h weights_out[t,h] * relu(dot(q_fp8[t,h], k_fp8[s]) * k_scale[s])``.
    Returns q_fp8, q_scale, weights_out, k_fp8, k_scale, k_cache_rows [T,132],
    logits [T,T] fp32 with future positions -inf, and q/k normed intermediates.
    """
    t_len = hidden.shape[0]
    if hidden_norm_eps is None:
        hidden_norm_eps = norm_eps
    if weights_scale is None:
        weights_scale = head_dim**-0.5 * n_heads**-0.5
    q_in = layer_norm(hidden, q_input_norm_weight, q_input_norm_bias, eps=hidden_norm_eps)
    if mxfp8_wq_b:
        if qscale_wq_b is None:
            raise ValueError("mxfp8 wq_b needs its qscale_weight tensor")
        q_out = linear_mxfp8(q_in, wq_b, qscale_wq_b)
    else:
        q_out = linear_bf16(q_in, wq_b)
    q = q_out.view(t_len, n_heads, head_dim)
    k_raw = linear_bf16(hidden, wk)  # [T, head_dim] (wk BF16, no qscale)
    w_raw = linear_bf16(hidden, weights_proj).float()  # [T, n_heads]
    k_normed = layer_norm(k_raw, k_norm_weight, k_norm_bias, eps=norm_eps)

    k_cache_rows = None
    if fp8:
        if head_dim != 128:
            raise ValueError("FP8 indexer expects head_dim == 128")
        q_codes, q_scale = quantize_fp8_block(
            q.reshape(-1, head_dim), block=128, amax_floor=q_amax_floor
        )
        q_fp8 = q_codes.view(t_len, n_heads, head_dim)
        q_scale = q_scale.view(t_len, n_heads)
        weights_out = w_raw * q_scale * weights_scale
        # The fused reference kernel casts the LN result to the key dtype before quant.
        k_bf = k_normed.to(torch.bfloat16).float()
        k_codes, k_scale = quantize_fp8_block(k_bf, block=128, amax_floor=k_amax_floor)
        k_fp8 = k_codes.view(t_len, head_dim)
        k_scale = k_scale.reshape(t_len)
        k_cache_rows = write_indexer_k_rows(k_normed, amax_floor=k_amax_floor)
        # dot over the 128 dims: codes are exactly representable in bf16/fp32;
        # compute in fp32 for the CPU reference (the GPU kernel may use bf16 dot).
        dot = torch.einsum("thd,sd->hts", q_fp8.float(), k_fp8.float())  # [H,T,S]
        score = dot * k_scale.view(1, 1, t_len)
        logits = (score.relu() * weights_out.transpose(0, 1).unsqueeze(-1)).sum(dim=0)
    else:
        q_fp8 = q
        q_scale = torch.ones(t_len, n_heads, dtype=torch.float32, device=hidden.device)
        k_fp8 = k_normed
        k_scale = torch.ones(t_len, dtype=torch.float32, device=hidden.device)
        weights_out = w_raw * weights_scale
        dot = torch.einsum("thd,sd->hts", q.float(), k_normed.float())
        logits = (dot.relu() * weights_out.transpose(0, 1).unsqueeze(-1)).sum(dim=0)

    causal = torch.tril(torch.ones(t_len, t_len, dtype=torch.bool, device=hidden.device))
    logits = torch.where(causal, logits, torch.full_like(logits, float("-inf")))
    return {
        "q_fp8": q_fp8,
        "q_scale": q_scale,
        "weights_out": weights_out,
        "k_fp8": k_fp8,
        "k_scale": k_scale,
        "k_cache_rows": k_cache_rows,
        "logits": logits,
        "q_in": q_in,
        "k_normed": k_normed,
    }


def sdsa_topk(
    logits: torch.Tensor,
    topk: int = 2048,
    *,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Top-``topk`` causal key positions per query row; -1 pad.

    ``logits`` is [T, S] fp32 with -inf (or a False valid_mask) for invalid keys.
    Deterministic tie rule: equal logits keep the lower position first (stable sort
    of the ascending candidate positions); selected positions are returned in
    score-descending order (stable), padded with -1 to ``topk`` columns. A row
    with fewer than ``topk`` valid keys keeps all of them.
    """
    t_len, seq = logits.shape
    out = torch.full((t_len, topk), -1, dtype=torch.int64, device=logits.device)
    finite = torch.isfinite(logits) if valid_mask is None else valid_mask & torch.isfinite(logits)
    for t in range(t_len):
        valid = finite[t]
        positions = torch.nonzero(valid, as_tuple=False).flatten()
        row = logits[t, positions]
        if positions.numel() == 0:
            continue
        order = torch.argsort(-row, stable=True)
        keep = positions[order[:topk]]
        out[t, : keep.numel()] = keep
    return out


def sparse_mqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    *,
    scale: float = 256.0**-0.5,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SDSA sparse MQA attention over selected keys (NoPE, 1 KV head, 16 q heads).

    ``q`` [T, H, 256]; ``k``/``v`` [S, 256] (already dequantized values);
    ``indices`` [T, K] int with request-relative positions, ``-1`` padding and
    out-of-range (>= S) masked out. Scores ``q . k * scale`` and softmax run in
    fp32; output is cast to ``out_dtype`` (default q.dtype). Empty rows output 0
    and LSE +inf. Returns (out [T, H, 256], lse [T, H] fp32 natural log).
    """
    t_len, n_heads, head_dim = q.shape
    seq = k.shape[0]
    assert k.shape == (seq, head_dim) and v.shape == (seq, head_dim)
    out_dtype = q.dtype if out_dtype is None else out_dtype
    out = torch.zeros(t_len, n_heads, head_dim, dtype=out_dtype, device=q.device)
    lse = torch.full((t_len, n_heads), float("inf"), dtype=torch.float32, device=q.device)
    for t in range(t_len):
        ids = indices[t].to(torch.int64)
        valid = (ids >= 0) & (ids < seq)
        if not bool(valid.any()):
            continue
        idx = ids[valid]
        qf = q[t].float()  # [H, D]
        kf = k[idx].float()  # [Kv, D]
        vf = v[idx].float()  # [Kv, D]
        scores = (qf @ kf.transpose(0, 1)) * scale  # [H, Kv]
        m = scores.max(dim=-1, keepdim=True).values
        p = torch.exp(scores - m)
        denom = p.sum(dim=-1, keepdim=True)
        probs = p / denom
        out[t] = (probs @ vf).to(out_dtype)
        lse[t] = (m.squeeze(-1) + torch.log(denom.squeeze(-1))).float()
    return out, lse


# ---------------------------------------------------------------------------
# Latent shortcut MoE (reference moe.py, model.py block order)
# ---------------------------------------------------------------------------

def mxfp8_roundtrip(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Dynamic MXFP8 block-32 quantize -> dequantize in float32 (W4A8/W8A8 act emulation)."""
    q, e = quantize_activation_mxfp8(x.float(), block=block)
    return dequantize_activation_mxfp8(q, e, block=block)


def router_topk(
    logits: torch.Tensor,
    router_biases: torch.Tensor | None,
    topk: int = 10,
    routed_scale: float = 3.16,
    *,
    bias_space: str = "score",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mistral ML5 sigmoid router: top-k ids and renormalized weights.

    ``logits`` [T, E] fp32 (GateLinear fp32). ``scores = sigmoid(logits)`` fp32; the
    load-balancing bias is added in score or logit space **for selection only**;
    ties select the lower expert id (stable sort on ascending ids). Weights are the
    unbiased selected sigmoid scores renormalized to sum 1 and multiplied by
    ``routed_scale`` (3.16). Returns (weights fp32 [T, topk], ids int64 [T, topk]).
    """
    logits = logits.float()
    scores = torch.sigmoid(logits)
    if router_biases is None:
        keys = scores
    elif bias_space == "score":
        keys = scores + router_biases.float()
    elif bias_space == "logit":
        keys = logits + router_biases.float()
    else:
        raise ValueError(f"unknown router bias space {bias_space!r}")
    # Stable descending key sort keeps lower ids first on ties.
    ids = torch.argsort(-keys, dim=-1, stable=True)[..., :topk]
    weights = scores.gather(-1, ids)
    weights = weights / weights.sum(dim=-1, keepdim=True) * routed_scale
    return weights.to(torch.float32), ids.to(torch.int64)


def _moe_expert_from_dequant(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    clamp_scale: float = 16.0,
    act_quant: bool = True,
) -> torch.Tensor:
    """One routed expert with already-dequantized fp32 weights w1 [inter, latent], w2 [latent, inter]."""
    x_vals = mxfp8_roundtrip(x.float(), 32) if act_quant else x.float()
    h = x_vals @ w1.transpose(0, 1)  # [T, inner] fp32
    h_act = clamped_relu2(h.to(torch.bfloat16), clamp_scale, round_before_square=True)
    act_vals = mxfp8_roundtrip(h_act.float(), 32) if act_quant else h_act.float()
    y = act_vals @ w2.transpose(0, 1)  # [T, latent] fp32
    return y.to(torch.bfloat16)


def moe_expert_forward(
    x: torch.Tensor,
    w1_packed: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    clamp_scale: float = 16.0,
    act_quant: bool = True,
) -> torch.Tensor:
    """One routed MXFP4 expert (non-gated): w1 -> clamped relu2 -> w2.

    ``x`` [T, 768] (latent); ``w1`` [4096,384] + scale [4096,24]; ``w2`` [768,2048]
    + scale [768,128] (packed E2M1 + E8M0). Dynamic MXFP8 block-32 activation
    round-trips before each GEMM when ``act_quant`` (reference W4A8); accumulation
    is fp32, the intermediate is rounded to bf16 and clamped_relu2 uses the MoE
    rounding variant (bf16 cast before square, ``moe.py:195``); output is bf16.
    """
    w1 = dequantize_mxfp4_e8m0(w1_packed, w1_scale)  # [inner, latent] fp32
    w2 = dequantize_mxfp4_e8m0(w2_packed, w2_scale)  # [latent, inner] fp32
    return _moe_expert_from_dequant(
        x, w1, w2, clamp_scale=clamp_scale, act_quant=act_quant
    )


def routed_moe_forward(
    routed_normed: torch.Tensor,
    *,
    gate_weight: torch.Tensor,
    router_biases: torch.Tensor | None,
    routed_expert_down_proj: torch.Tensor,
    routed_expert_norm_weight: torch.Tensor,
    routed_expert_up_proj: torch.Tensor,
    expert_w1: dict[int, tuple[torch.Tensor, torch.Tensor]],
    expert_w2: dict[int, tuple[torch.Tensor, torch.Tensor]],
    topk: int = 10,
    routed_scale: float = 3.16,
    bias_space: str = "score",
    clamp_scale: float = 16.0,
    eps: float = 1e-5,
    act_quant: bool = True,
) -> dict[str, torch.Tensor]:
    """Routed shortcut branch: gate + latent down -> 10/512 MXFP4 experts -> latent norm -> up.

    ``routed_normed`` [T, hidden] is the RMSNorm of the pre-mixer shortcut read.
    ``expert_w1``/``expert_w2`` map expert id to its (packed, scale) pair (only the
    routed experts are needed). Returns routed_output [T, hidden] bf16, topk ids,
    weights, router logits (fp32), combined latent (pre-norm, bf16) and up input.
    """
    t_len = routed_normed.shape[0]
    # GateLinear(force_fp32_compute): fp32 weights and logits on the reference CPU path.
    logits = torch.nn.functional.linear(routed_normed.float(), gate_weight.float())
    weights, ids = router_topk(
        logits, router_biases, topk=topk, routed_scale=routed_scale, bias_space=bias_space
    )
    latent = linear_bf16(routed_normed, routed_expert_down_proj)  # [T, 768] bf16
    combined = torch.zeros_like(latent, dtype=torch.float32)
    # Per-token top-k accumulation in fp32; dequantize each expert once per call.
    w_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for t in range(t_len):
        for j in range(topk):
            eid = int(ids[t, j])
            if eid not in w_cache:
                w1 = expert_w1[eid]
                w2 = expert_w2[eid]
                w_cache[eid] = (
                    dequantize_mxfp4_e8m0(w1[0], w1[1]),
                    dequantize_mxfp4_e8m0(w2[0], w2[1]),
                )
            dw1, dw2 = w_cache[eid]
            y = _moe_expert_from_dequant(
                latent[t : t + 1], dw1, dw2,
                clamp_scale=clamp_scale, act_quant=act_quant,
            )
            combined[t] += weights[t, j] * y[0].float()
    combined_bf = combined.to(torch.bfloat16)
    normed = rms_norm(combined_bf, routed_expert_norm_weight, eps)
    routed_out = linear_bf16(normed, routed_expert_up_proj)
    return {
        "routed_output": routed_out,
        "router_logits": logits,
        "topk_ids": ids,
        "topk_weights": weights,
        "combined_latent": combined_bf,
        "up_input": normed,
    }


def moe_mlp_forward(
    routed_normed: torch.Tensor,
    ffn_input: torch.Tensor,
    *,
    gate_weight: torch.Tensor,
    router_biases: torch.Tensor | None,
    routed_expert_down_proj: torch.Tensor,
    routed_expert_norm_weight: torch.Tensor,
    routed_expert_up_proj: torch.Tensor,
    expert_w1: dict[int, tuple[torch.Tensor, torch.Tensor]],
    expert_w2: dict[int, tuple[torch.Tensor, torch.Tensor]],
    shared_w1: torch.Tensor,
    shared_w2: torch.Tensor,
    shared_qscale1: torch.Tensor | None = None,
    shared_qscale2: torch.Tensor | None = None,
    topk: int = 10,
    routed_scale: float = 3.16,
    bias_space: str = "score",
    clamp_scale: float = 16.0,
    eps: float = 1e-5,
    mxfp8_shared: bool = True,
    act_quant: bool = True,
) -> dict[str, torch.Tensor]:
    """Whole shortcut-MoE FFN branch: routed from ``routed_normed`` (pre-mixer read),
    shared from ``ffn_input`` (post-mixer read), combined as ``routed + shared`` (bf16)."""
    routed = routed_moe_forward(
        routed_normed,
        gate_weight=gate_weight,
        router_biases=router_biases,
        routed_expert_down_proj=routed_expert_down_proj,
        routed_expert_norm_weight=routed_expert_norm_weight,
        routed_expert_up_proj=routed_expert_up_proj,
        expert_w1=expert_w1,
        expert_w2=expert_w2,
        topk=topk,
        routed_scale=routed_scale,
        bias_space=bias_space,
        clamp_scale=clamp_scale,
        eps=eps,
        act_quant=act_quant,
    )
    shared = dense_mlp(
        ffn_input,
        shared_w1,
        shared_w2,
        shared_qscale1,
        shared_qscale2,
        mxfp8=mxfp8_shared,
        clamp_scale=clamp_scale,
        round_before_square=False,  # dense/shared kernel path squares in fp32
    )
    update = routed["routed_output"] + shared
    return {
        "routed_output": routed["routed_output"],
        "shared_output": shared,
        "update": update,
        "router_logits": routed["router_logits"],
        "topk_ids": routed["topk_ids"],
        "topk_weights": routed["topk_weights"],
        "combined_latent": routed["combined_latent"],
    }


def shortcut_moe_block(
    streams: torch.Tensor,
    mixer_update: torch.Tensor,
    *,
    attention_write_logit: torch.Tensor,
    attention_retention_logit: torch.Tensor,
    shortcut_read_logit: torch.Tensor,
    shortcut_norm_weight: torch.Tensor,
    ffn_read_logit: torch.Tensor,
    ffn_norm_weight: torch.Tensor,
    ffn_write_logit: torch.Tensor,
    ffn_retention_logit: torch.Tensor,
    moe_kwargs: dict,
    eps: float = 1e-5,
    max_forget: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """One shortcut MoE block's wide-residual wiring (``model.py`` block order).

    Routed branch reads the streams **before** the mixer writes (shortcut read +
    shortcut_moe_pre_norm -> gate/down); shared branch reads **after** the mixer
    write (ffn wide-residual read + ffn_norm); the combined ``routed + shared``
    update is written through the ffn wide-residual connection.
    """
    routed_normed = wide_residual_read(streams, shortcut_read_logit, shortcut_norm_weight, eps)
    streams_after_mixer = wide_residual_write(
        streams, mixer_update, attention_write_logit, attention_retention_logit, max_forget
    )
    ffn_input = wide_residual_read(streams_after_mixer, ffn_read_logit, ffn_norm_weight, eps)
    res = moe_mlp_forward(routed_normed, ffn_input, **moe_kwargs)
    out = wide_residual_write(
        streams_after_mixer, res["update"], ffn_write_logit, ffn_retention_logit, max_forget
    )
    return out, res


def dense_ffn_block(
    streams: torch.Tensor,
    mixer_update: torch.Tensor,
    *,
    attention_write_logit: torch.Tensor,
    attention_retention_logit: torch.Tensor,
    ffn_read_logit: torch.Tensor,
    ffn_norm_weight: torch.Tensor,
    ffn_write_logit: torch.Tensor,
    ffn_retention_logit: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    qscale1: torch.Tensor | None = None,
    qscale2: torch.Tensor | None = None,
    mxfp8: bool = True,
    clamp_scale: float = 16.0,
    eps: float = 1e-5,
    max_forget: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense-FFN shortcut block wiring: the dense FFN reads the post-mixer streams."""
    streams_after_mixer = wide_residual_write(
        streams, mixer_update, attention_write_logit, attention_retention_logit, max_forget
    )
    ffn_input = wide_residual_read(streams_after_mixer, ffn_read_logit, ffn_norm_weight, eps)
    ffn_update = dense_mlp(
        ffn_input, w1, w2, qscale1, qscale2, mxfp8=mxfp8, clamp_scale=clamp_scale
    )
    out = wide_residual_write(
        streams_after_mixer, ffn_update, ffn_write_logit, ffn_retention_logit, max_forget
    )
    return out, ffn_update


# ---------------------------------------------------------------------------
# Embedding / final head
# ---------------------------------------------------------------------------

def embed_three_streams(
    input_ids: torch.Tensor,
    embed_weight: torch.Tensor,
    num_streams: int = 3,
) -> torch.Tensor:
    """Token embedding repeated across the wide-residual streams (stream-major width)."""
    emb = F.embedding(input_ids, embed_weight)
    return emb.repeat(*((1,) * (emb.ndim - 1)), num_streams)


def lm_head_logits_fp32(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
) -> torch.Tensor:
    """Untied LM head with fp32 logits (``unemb_logits_in_fp32`` / head_dtype float32)."""
    return F.linear(hidden.float(), lm_head_weight.float())


__all__ = [
    "E2M1_LUT",
    "MXFP8_DTYPE",
    "rms_norm",
    "wide_residual_read",
    "wide_residual_write",
    "wide_residual_readout",
    "clamped_relu2",
    "mxfp8_scale_exponents",
    "e8m0_to_float32",
    "quantize_weight_to_mxfp8",
    "dequantize_mxfp8_f32",
    "dequantize_fp8_weight_to_bf16",
    "quantize_activation_mxfp8",
    "dequantize_activation_mxfp8",
    "linear_bf16",
    "linear_mxfp8",
    "linear_dense",
    "dense_mlp",
    "dequantize_mxfp4_e8m0",
    "causal_conv1d_silu",
    "gdp_log_decay",
    "gdp_group_norm_gated",
    "gdp_delta_product",
    "gdp_mixer",
    "layer_norm",
    "fp8_pow2_scale",
    "quantize_fp8_block",
    "FP8_DS_MLA_ROW_BYTES",
    "INDEXER_ROW_BYTES",
    "write_fp8_ds_mla_rows",
    "read_fp8_ds_mla_rows",
    "write_indexer_k_rows",
    "read_indexer_k_rows",
    "sdsa_indexer",
    "sdsa_topk",
    "sparse_mqa_attention",
    "mxfp8_roundtrip",
    "router_topk",
    "moe_expert_forward",
    "routed_moe_forward",
    "moe_mlp_forward",
    "shortcut_moe_block",
    "dense_ffn_block",
    "embed_three_streams",
    "lm_head_logits_fp32",
]
