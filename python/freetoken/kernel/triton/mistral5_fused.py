"""Mistral 5 Nano decode: one launch where the torch-first ops make 13 to 26 (FREETOKEN_MISTRAL_FUSED=1).

A decode step is launch-bound on RDNA3 (about 3 us for the smallest kernel under CUDA-graph replay), and the default
linears re-widen their BF16 weight to fp32 on every call. These kernels keep the reference's rounding points (BF16
streams, fp32 mixing, BF16 before the dense clamped relu2) and accumulate in fp32 from the stored BF16 weight; only
the order of the fp32 sums differs. A row's bits do not depend on the rows beside it.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from freetoken.kernel.triton.dsv4.fused_moe import _fill_rows, _miss_row
from freetoken.kernel.triton.e4m3_compat import e4m3_f32_to_u8, round_e4m3

FUSED_ENV = "FREETOKEN_MISTRAL_FUSED"
GEMV_ROWS_MAX = 4


def fused_enabled() -> bool:
    return os.environ.get(FUSED_ENV) == "1"


@triton.jit
def _norm_store(x, y_ptr, w_ptr, offs, mask, DIM: tl.constexpr, EPS: tl.constexpr):
    x = x.to(tl.bfloat16).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, axis=0) / DIM + EPS) * w
    tl.store(y_ptr + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _streams_kernel(s_ptr, o_ptr, u_ptr, u2_ptr, y0_ptr, y1_ptr, wc_ptr, r0_ptr, r1_ptr, n0_ptr, n1_ptr,
                    stride_s, stride_o, stride_u, stride_u2, stride_y0, stride_y1,
                    DIM: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
                    WRITE: tl.constexpr, READS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < DIM
    p = s_ptr + row * stride_s + offs
    s0 = tl.load(p, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(p + DIM, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(p + 2 * DIM, mask=mask, other=0.0).to(tl.float32)
    if WRITE > 0:
        u = tl.load(u_ptr + row * stride_u + offs, mask=mask, other=0.0).to(tl.bfloat16).to(tl.float32)
        if WRITE == 2:
            u2 = tl.load(u2_ptr + row * stride_u2 + offs, mask=mask, other=0.0).to(tl.bfloat16).to(tl.float32)
            u = (u + u2).to(tl.bfloat16).to(tl.float32)
        q = o_ptr + row * stride_o + offs
        b0 = (s0 * tl.load(wc_ptr) + u * tl.load(wc_ptr + 3)).to(tl.bfloat16)
        b1 = (s1 * tl.load(wc_ptr + 1) + u * tl.load(wc_ptr + 4)).to(tl.bfloat16)
        b2 = (s2 * tl.load(wc_ptr + 2) + u * tl.load(wc_ptr + 5)).to(tl.bfloat16)
        tl.store(q, b0, mask=mask)
        tl.store(q + DIM, b1, mask=mask)
        tl.store(q + 2 * DIM, b2, mask=mask)
        s0 = b0.to(tl.float32)
        s1 = b1.to(tl.float32)
        s2 = b2.to(tl.float32)
    if READS > 0:
        mix = tl.load(r0_ptr) * s0 + tl.load(r0_ptr + 1) * s1 + tl.load(r0_ptr + 2) * s2
        _norm_store(mix, y0_ptr + row * stride_y0, n0_ptr, offs, mask, DIM, EPS)
    if READS > 1:
        mix1 = tl.load(r1_ptr) * s0 + tl.load(r1_ptr + 1) * s1 + tl.load(r1_ptr + 2) * s2
        _norm_store(mix1, y1_ptr + row * stride_y1, n1_ptr, offs, mask, DIM, EPS)


def write_coeffs(write_logit: torch.Tensor, retention_logit: torch.Tensor, max_forget: float) -> torch.Tensor:
    """[retention x 3, write x 3] fp32, as wide_residual_write computes them. Build outside graph capture."""
    return torch.cat([1.0 - max_forget * torch.sigmoid(-retention_logit.float()),
                      2.0 * torch.sigmoid(write_logit.float())]).float().contiguous()


def read_coeffs(read_logit: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(read_logit.float()).to(torch.bfloat16).float().contiguous()


def streams_step(streams: torch.Tensor, *, write=None, update=None, update2=None, reads=(), eps: float = 1e-5):
    """Optional wide-residual write (``write`` = write_coeffs, ``update`` [+ ``update2``]) then up to two
    read + RMSNorm ports (``reads`` = [(read_coeffs, norm_weight), ...]) of the result, in one launch.
    Returns (streams, [normed, ...])."""
    rows, width = streams.shape
    dim = width // 3
    assert width == 3 * dim and streams.stride(1) == 1 and len(reads) <= 2
    out = streams  # in place: a program reads its whole row before it writes it
    ys = [torch.empty((rows, dim), dtype=torch.bfloat16, device=streams.device) for _ in reads]
    y0 = ys[0] if ys else streams
    y1 = ys[1] if len(ys) > 1 else y0
    r0, n0 = reads[0] if reads else (streams, streams)
    r1, n1 = reads[1] if len(reads) > 1 else (r0, n0)
    u = streams if update is None else update
    u2 = u if update2 is None else update2
    _streams_kernel[(rows,)](
        streams, out, u, u2, y0, y1, write if write is not None else r0, r0, r1, n0, n1,
        streams.stride(0), out.stride(0), u.stride(0), u2.stride(0), y0.stride(0), y1.stride(0),
        DIM=dim, BLOCK=triton.next_power_of_2(dim), EPS=eps,
        WRITE=0 if write is None else (1 if update2 is None else 2), READS=len(reads), num_warps=8,
    )
    return out, ys


@triton.jit
def _rmsnorm_kernel(x_ptr, y_ptr, w_ptr, stride_x, stride_y, DIM: tl.constexpr, BLOCK: tl.constexpr,
                    EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < DIM
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    _norm_store(x, y_ptr + row * stride_y, w_ptr, offs, mask, DIM, EPS)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    y = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    _rmsnorm_kernel[(x.shape[0],)](x, y, weight, x.stride(0), y.stride(0), DIM=x.shape[1],
                                   BLOCK=triton.next_power_of_2(x.shape[1]), EPS=eps, num_warps=4)
    return y


@triton.jit
def _epilogue(acc, clamp, ACT: tl.constexpr):
    if ACT:
        h = acc.to(tl.bfloat16).to(tl.float32)
        c = tl.maximum(clamp * libdevice.tanh(h / clamp), 0.0)
        acc = c * c
    return acc


COPY_PROGRAMS = 16


@triton.jit
def _copy_pages(pid, dst_ptrs, src_ptrs, slot_ptr, row_ptr, num_ptr, NC: tl.constexpr, B0: tl.constexpr, B1: tl.constexpr,
                B2: tl.constexpr, B3: tl.constexpr):
    """One of NC programs copying the planned expert rows (four banks of B0..B3 bytes a row) from host memory into their
    slots, a 4 KiB page at a time."""
    P1: tl.constexpr = (B0 + 4095) // 4096
    P2: tl.constexpr = P1 + (B1 + 4095) // 4096
    P3: tl.constexpr = P2 + (B2 + 4095) // 4096
    PAGES: tl.constexpr = P3 + (B3 + 4095) // 4096
    offs = tl.arange(0, 512)
    for page in range(pid, tl.load(num_ptr).to(tl.int32) * PAGES, NC):
        m = page // PAGES
        p = page - m * PAGES
        k = (p >= P1).to(tl.int32) + (p >= P2).to(tl.int32) + (p >= P3).to(tl.int32)
        first = tl.where(k == 0, 0, tl.where(k == 1, P1, tl.where(k == 2, P2, P3)))
        size = tl.where(k == 0, B0, tl.where(k == 1, B1, tl.where(k == 2, B2, B3))).to(tl.int64)
        at = (p - first) * 4096
        mask = at + 8 * offs < size
        src = tl.load(src_ptrs + k) + tl.load(row_ptr + m).to(tl.int64) * size + at
        dst = tl.load(dst_ptrs + k) + tl.load(slot_ptr + m).to(tl.int64) * size + at
        tl.store(dst.to(tl.pointer_type(tl.int64)) + offs, tl.load(src.to(tl.pointer_type(tl.int64)) + offs, mask=mask), mask=mask)


@triton.jit
def _gemv_kernel(a_ptr, w_ptr, o_ptr, N, K, stride_am, stride_wn, stride_om, clamp,
                 BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, ROWS: tl.constexpr, ACT: tl.constexpr,
                 NC: tl.constexpr = 0, dst_ptrs=None, src_ptrs=None, slot_ptr=None, row_ptr=None, num_ptr=None,
                 B0: tl.constexpr = 0, B1: tl.constexpr = 0, B2: tl.constexpr = 0, B3: tl.constexpr = 0):
    if NC > 0:
        if tl.program_id(0) < NC:
            _copy_pages(tl.program_id(0), dst_ptrs, src_ptrs, slot_ptr, row_ptr, num_ptr, NC, B0, B1, B2, B3)
            return
    offs_n = (tl.program_id(0) - NC) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    # one sum over K after the loop: a sum inside it makes the warps meet at every tile
    acc0 = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        acc0 += w * tl.load(a_ptr + offs_k, mask=k_mask, other=0.0).to(tl.float32)[None, :]
        if ROWS > 1:
            acc1 += w * tl.load(a_ptr + stride_am + offs_k, mask=k_mask, other=0.0).to(tl.float32)[None, :]
        if ROWS > 2:
            acc2 += w * tl.load(a_ptr + 2 * stride_am + offs_k, mask=k_mask, other=0.0).to(tl.float32)[None, :]
        if ROWS > 3:
            acc3 += w * tl.load(a_ptr + 3 * stride_am + offs_k, mask=k_mask, other=0.0).to(tl.float32)[None, :]
    ty = o_ptr.dtype.element_ty
    tl.store(o_ptr + offs_n, _epilogue(tl.sum(acc0, axis=1), clamp, ACT).to(ty), mask=n_mask)
    if ROWS > 1:
        tl.store(o_ptr + stride_om + offs_n, _epilogue(tl.sum(acc1, axis=1), clamp, ACT).to(ty), mask=n_mask)
    if ROWS > 2:
        tl.store(o_ptr + 2 * stride_om + offs_n, _epilogue(tl.sum(acc2, axis=1), clamp, ACT).to(ty), mask=n_mask)
    if ROWS > 3:
        tl.store(o_ptr + 3 * stride_om + offs_n, _epilogue(tl.sum(acc3, axis=1), clamp, ACT).to(ty), mask=n_mask)


class Int8Rows:
    """A dense weight held as int8 rows [N, K] with one fp32 scale each (FREETOKEN_INT8_DENSE): what the functions here
    take in place of a BF16 weight."""

    __slots__ = ("q", "scale")

    def __init__(self, q: torch.Tensor, scale: torch.Tensor) -> None:
        self.q, self.scale = q, scale

    @property
    def shape(self) -> torch.Size:
        return self.q.shape

    def bf16(self) -> torch.Tensor:
        """The whole weight dequantized, for a prompt's GEMM."""
        from freetoken.kernel.triton.int8_dequant import dequant_int8_rows

        return dequant_int8_rows(self.q, self.scale, torch.empty(self.q.shape, dtype=torch.bfloat16, device=self.q.device))


def weight_of(layer) -> torch.Tensor | Int8Rows:
    w = layer.weight
    return Int8Rows(w, layer.weight_scale) if w.dtype is torch.int8 else w


def as_bf16(weight: torch.Tensor | Int8Rows) -> torch.Tensor:
    return weight.bf16() if isinstance(weight, Int8Rows) else weight


def merge_rows(layers) -> torch.Tensor | Int8Rows:
    """The layers' rows as one weight, the layers left with views of it."""
    sizes = [l.weight.shape[0] for l in layers]
    merged = torch.cat([l.weight for l in layers]).contiguous()
    for l, w in zip(layers, torch.split(merged, sizes)):
        l.weight = w
    if merged.dtype is not torch.int8:
        return merged
    scale = torch.cat([l.weight_scale for l in layers]).contiguous()
    for l, s in zip(layers, torch.split(scale, sizes)):
        l.weight_scale = s
    return Int8Rows(merged, scale)


def gemv_ok(x: torch.Tensor, weight: torch.Tensor | Int8Rows) -> bool:
    return (x.is_cuda and x.ndim == 2 and x.shape[0] <= GEMV_ROWS_MAX and x.dtype is torch.bfloat16 and x.stride(1) == 1
            and (isinstance(weight, Int8Rows) or (weight.dtype is torch.bfloat16 and weight.stride(1) == 1)))


# a decode step's rows (one a request, or a verify step's): beyond this many a GEMM over the whole weight takes over
GEMV_ROWS_MANY = 16


def gemv_rows_ok(x: torch.Tensor, weight: torch.Tensor | Int8Rows) -> bool:
    return x.ndim == 2 and x.shape[0] <= GEMV_ROWS_MANY and gemv_ok(x[:1], weight)


class CopyPlan:
    """The expert rows a decode step brings into cache slots (OffloadMoeCache.decode_copy_plan). The next ``gemv`` given
    it copies them in a few programs of its own launch, beside the programs that compute."""

    dma = None

    def __init__(self, dst_ptrs, src_ptrs, slots, rows, num, row_bytes: tuple[int, ...]) -> None:
        assert len(row_bytes) == 4 and all(b % 8 == 0 for b in row_bytes)
        b0, b1, b2, b3 = row_bytes
        self.kwargs = dict(NC=COPY_PROGRAMS, dst_ptrs=dst_ptrs, src_ptrs=src_ptrs, slot_ptr=slots, row_ptr=rows,
                           num_ptr=num, B0=b0, B1=b1, B2=b2, B3=b3)
        self.done = False


class DmaPlan:
    """The same rows for the copy engine (kernel/expert_dma.py): the first int8 ``gemv`` given the plan rings the host
    thread, the second waits until the rows are in their slots."""

    def __init__(self, dma, slots, rows, num, layer: int) -> None:
        self.dma, self.slots, self.rows, self.num, self.layer = dma, slots, rows, num, layer
        self.rung = self.done = False


def gemv(x: torch.Tensor, weight: torch.Tensor, *, out_dtype: torch.dtype = torch.bfloat16,
         relu2_clamp: float | None = None, copy: CopyPlan | None = None) -> torch.Tensor:
    """``x`` [1-4, K] @ ``weight`` [N, K]^T, fp32 sums; ``relu2_clamp`` applies the dense clamped relu2 before the store."""
    if isinstance(weight, Int8Rows):
        from freetoken.kernel.mistral5_int8 import gemv_int8

        kind = "relu2" if relu2_clamp is not None else "fp32" if out_dtype is torch.float32 else "bf16"
        return gemv_int8(x, weight.q, weight.scale, kind=kind, clamp=float(relu2_clamp or 1.0), copy=copy)
    n, k = weight.shape
    out = torch.empty((x.shape[0], n), dtype=out_dtype, device=x.device)
    block_n = 8 if n > 512 else 4  # 16 rows a program leave a 7900 XTX short of work at the end of a launch
    extra = {}
    if copy is not None and copy.dma is None and not copy.done:
        extra, copy.done = copy.kwargs, True
    _gemv_kernel[(extra.get("NC", 0) + triton.cdiv(n, block_n),)](
        x, weight, out, n, k, x.stride(0), weight.stride(0), out.stride(0), float(relu2_clamp or 1.0),
        BLOCK_N=block_n, BLOCK_K=512, ROWS=x.shape[0], ACT=relu2_clamp is not None, num_warps=8, **extra,
    )
    return out


@triton.jit
def _mxfp8_blocks(x):
    """Dynamic MXFP8 round-trip of [blocks, 32] fp32 values (mistral_mxfp4's rule)."""
    bits = (tl.max(tl.abs(x), axis=1) * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF).to(tl.int32)
    mantissa = (bits & 0x7FFFFF).to(tl.int32)
    code = tl.minimum(exponent + ((mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))).to(tl.int32), 254)
    zero = code == 0
    scale = tl.where(zero, 0.0, (code.to(tl.uint32) << 23).to(tl.float32, bitcast=True))
    inv = tl.where(zero, 0.0, ((254 - code).to(tl.uint32) << 23).to(tl.float32, bitcast=True))
    return round_e4m3(tl.clamp(x * inv[:, None], -448.0, 448.0)) * scale[:, None]


@triton.jit
def _expert_kernel(a_ptr, p_ptr, s_ptr, slot_ptr, o_ptr, N, K, stride_am, stride_pe, stride_pn, stride_se, stride_sn,
                   clamp, BN: tl.constexpr, KB: tl.constexpr, TOP_K: tl.constexpr, W1: tl.constexpr,
                   MISS: tl.constexpr = False, ev_ptr=None, src_ptr=None, num_ptr=None, hostp_ptr=None,
                   BANK_P: tl.constexpr = 0, BANK_S: tl.constexpr = 0, MP: tl.constexpr = 1):
    route = tl.program_id(0)
    n0 = tl.program_id(1) * BN
    offs_n = n0 + tl.arange(0, BN)
    n_mask = offs_n < N
    slot = tl.load(slot_ptr + route).to(tl.int64)
    out = o_ptr + route * N + offs_n
    if slot < 0:  # a route the CPU computes
        tl.store(out, tl.zeros((BN,), dtype=tl.bfloat16), mask=n_mask)
        return
    NB: tl.constexpr = KB // 16
    a = a_ptr + (route // TOP_K if W1 else route) * stride_am
    p_slot = p_ptr + slot * stride_pe
    s_slot = s_ptr + slot * stride_se
    if MISS:
        row = _miss_row(ev_ptr, src_ptr, num_ptr, slot, MP)
        if row >= 0:  # this step fills the slot: this program's rows first, then the same reads as on a hit
            nr = tl.minimum(BN, N - n0)
            hp = tl.load(hostp_ptr + BANK_P).to(p_ptr.dtype) + row * stride_pe + n0 * stride_pn
            hs = tl.load(hostp_ptr + BANK_S).to(s_ptr.dtype) + row * stride_se + n0 * stride_sn
            _fill_rows(hp, p_slot + n0 * stride_pn, nr * stride_pn)
            _fill_rows(hs, s_slot + n0 * stride_sn, nr * stride_sn)
            tl.debug_barrier()
    acc = tl.zeros((BN, NB, 16), dtype=tl.float32)
    for kb in range(0, K // 2, KB):
        offs_kb = kb + tl.arange(0, KB)
        offs_nb = kb // 16 + tl.arange(0, NB)
        offs_k = 2 * kb + tl.arange(0, 2 * KB)
        b = tl.load(p_slot + offs_n[:, None] * stride_pn + offs_kb[None, :],
                    mask=n_mask[:, None] & (offs_kb < K // 2)[None, :], other=0).to(tl.int32)
        code = tl.load(s_slot + offs_n[:, None] * stride_sn + offs_nb[None, :],
                       mask=n_mask[:, None] & (offs_nb < K // 32)[None, :], other=0).to(tl.uint32)
        x = tl.reshape(tl.load(a + offs_k, mask=offs_k < K, other=0.0).to(tl.bfloat16).to(tl.float32), (NB, 32))
        if W1:
            x = _mxfp8_blocks(x)
        x_lo, x_hi = tl.split(tl.reshape(x, (NB, 16, 2)))
        # An E2M1 code placed at the bottom of an fp32's exponent is its value times 2^-126, the two subnormal codes
        # included. 2^126 comes back in two halves so that nothing overflows; these products are exact.
        b = tl.reshape(b, (BN, NB, 16))
        lo = (((b & 0x7) << 22) | ((b & 0x8) << 28)).to(tl.float32, bitcast=True)
        hi = (((b & 0x70) << 18) | ((b & 0x80) << 24)).to(tl.float32, bitcast=True)
        scale = ((code << 23).to(tl.float32, bitcast=True) * 9223372036854775808.0)[:, :, None]
        acc += (lo * scale) * (x_lo * 9223372036854775808.0)[None, :, :] \
            + (hi * scale) * (x_hi * 9223372036854775808.0)[None, :, :]
    h = tl.sum(tl.reshape(acc, (BN, KB)), axis=1)
    if W1:  # clamped_relu2_mxfp8_roundtrip of the BF16 output
        h = h.to(tl.bfloat16).to(tl.float32)
        c = tl.maximum((clamp * libdevice.tanh(h / clamp)).to(tl.bfloat16).to(tl.float32), 0.0)
        c = (c * c).to(tl.bfloat16).to(tl.float32)
        h = tl.reshape(_mxfp8_blocks(tl.reshape(c, (BN // 32, 32))), (BN,))
    tl.store(out, h.to(tl.bfloat16), mask=n_mask)


def expert_project(a: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, slots: torch.Tensor, *, w1: bool,
                   clamp_scale: float = 16.0, miss_kwargs: dict | None = None) -> torch.Tensor:
    """One MXFP4 projection of every route of ``slots`` [T, top_k]: BF16 [T, top_k, N]. ``w1``: ``a`` is the latent
    [T, K] before its MXFP8 round-trip, and the output is activated and round-tripped; else ``a`` has a row a route."""
    t, top_k = slots.shape
    n, k = packed.shape[1], packed.shape[2] * 2
    assert k % 32 == 0 and packed.stride(2) == 1 and scale.stride(2) == 1 and a.stride(1) == 1 and (not w1 or n % 32 == 0)
    out = torch.empty((t, top_k, n), dtype=torch.bfloat16, device=a.device)
    bn = 32 if w1 else 8
    _expert_kernel[(t * top_k, triton.cdiv(n, bn))](
        a, packed, scale, slots.contiguous(), out, n, k, a.stride(0), packed.stride(0), packed.stride(1),
        scale.stride(0), scale.stride(1), float(clamp_scale),
        BN=bn, KB=128 if w1 else 256, TOP_K=top_k, W1=w1, num_warps=4, **(miss_kwargs or {}),
    )
    return out


def quantize_mxfp4(weight: torch.Tensor, rows: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    """``weight`` [N, K] as MXFP4 (E2M1 codes [N, K // 2], one power-of-two scale code per 32 values [N, K // 32]): the
    scale of least squared error among the three that bracket the block's maximum."""
    n, k = weight.shape
    device = weight.q.device if isinstance(weight, Int8Rows) else weight.device
    packed = torch.empty((n, k // 2), dtype=torch.uint8, device=device)
    codes = torch.empty((n, k // 32), dtype=torch.uint8, device=device)
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)
    cuts = (grid[1:] + grid[:-1]) / 2
    for lo in range(0, n, rows):
        if isinstance(weight, Int8Rows):
            w = (weight.q[lo:lo + rows].float() * weight.scale[lo:lo + rows, None]).view(-1, k // 32, 32)
        else:
            w = weight[lo:lo + rows].float().view(-1, k // 32, 32)
        top = torch.ceil(torch.log2(w.abs().amax(-1).clamp_min(2.0**-100) / 6))
        best = None
        for shift in (0, -1, -2):
            r = w / torch.exp2(top + shift)[..., None]
            q = torch.bucketize(r.abs(), cuts)
            err = ((grid[q] * r.sign() - r) * torch.exp2(top + shift)[..., None]).square().sum(-1)
            if best is None:
                best = [err, q, top + shift]
            else:
                better = err < best[0]
                best = [torch.where(better, err, best[0]), torch.where(better[..., None], q, best[1]),
                        torch.where(better, top + shift, best[2])]
        nib = (best[1] + 8 * (w < 0)).to(torch.uint8).view(-1, k)
        packed[lo:lo + rows] = nib[:, 0::2] | (nib[:, 1::2] << 4)
        codes[lo:lo + rows] = (best[2] + 127).to(torch.uint8)
    return packed, codes


@triton.jit
def _fp4_scan_kernel(x_ptr, p_ptr, s_ptr, val_ptr, N, K, stride_x, BLOCKS, BN: tl.constexpr, KB: tl.constexpr):
    block = tl.program_id(0)
    row = tl.program_id(1)
    offs_n = block * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    NB: tl.constexpr = KB // 16
    acc = tl.zeros((BN, NB, 16), dtype=tl.float32)
    for kb in range(0, K // 2, KB):
        offs_kb = kb + tl.arange(0, KB)
        offs_k = 2 * kb + tl.arange(0, 2 * KB)
        b = tl.reshape(tl.load(p_ptr + offs_n[:, None] * (K // 2) + offs_kb[None, :], mask=n_mask[:, None], other=0).to(tl.int32),
                       (BN, NB, 16))
        code = tl.load(s_ptr + offs_n[:, None] * (K // 32) + (kb // 16 + tl.arange(0, NB))[None, :],
                       mask=n_mask[:, None], other=0).to(tl.uint32)
        x_lo, x_hi = tl.split(tl.reshape(tl.load(x_ptr + row * stride_x + offs_k).to(tl.float32), (NB, 16, 2)))
        lo = (((b & 0x7) << 22) | ((b & 0x8) << 28)).to(tl.float32, bitcast=True)  # as in _expert_kernel
        hi = (((b & 0x70) << 18) | ((b & 0x80) << 24)).to(tl.float32, bitcast=True)
        scale = ((code << 23).to(tl.float32, bitcast=True) * 9223372036854775808.0)[:, :, None]
        acc += (lo * scale) * (x_lo * 9223372036854775808.0)[None, :, :] \
            + (hi * scale) * (x_hi * 9223372036854775808.0)[None, :, :]
    h = tl.where(n_mask, tl.sum(tl.reshape(acc, (BN, KB)), axis=1), float("-inf"))
    best, at = tl.max(h, axis=0, return_indices=True)
    tl.store(val_ptr + row * BLOCKS + block, best)
    tl.store(val_ptr.to(tl.pointer_type(tl.int32)) + (tl.num_programs(1) + row) * BLOCKS + block, block * BN + at)


@triton.jit
def _rescore_kernel(x_ptr, w_ptr, scale_ptr, val_ptr, o_ptr, ROWS, stride_x, stride_w, id_offset, BLOCKS: tl.constexpr,
                    K: tl.constexpr, PAD: tl.constexpr, TOP: tl.constexpr, INT8: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCKS)
    vals = tl.load(val_ptr + row * BLOCKS + offs)
    ids = tl.load(val_ptr.to(tl.pointer_type(tl.int32)) + (ROWS + row) * BLOCKS + offs)
    ko = tl.arange(0, PAD)
    x = tl.load(x_ptr + row * stride_x + ko, mask=ko < K, other=0.0).to(tl.float32)
    best_v = tl.full((), float("-inf"), tl.float32)
    best_i = tl.full((), 0, tl.int32)
    for _ in range(TOP):
        _, at = tl.max(vals, axis=0, return_indices=True)
        cand = tl.max(tl.where(offs == at, ids, 0), axis=0)
        vals = tl.where(offs == at, float("-inf"), vals)
        v = tl.sum(x * tl.load(w_ptr + cand.to(tl.int64) * stride_w + ko, mask=ko < K, other=0).to(tl.float32), axis=0)
        if INT8:
            v *= tl.load(scale_ptr + cand)
        best_i = tl.where(v > best_v, cand, best_i)
        best_v = tl.maximum(v, best_v)
    tl.store(o_ptr + 2 * row, best_v)
    tl.store(o_ptr + 2 * row + 1, (best_i + id_offset).to(tl.float32))


def head_top1(x: torch.Tensor, weight: torch.Tensor, packed: torch.Tensor, codes: torch.Tensor, *, id_offset: int = 0,
              top: int = 8) -> torch.Tensor:
    """[rows, 2] fp32: the largest logit of ``x @ weight^T`` and its token id (+ ``id_offset``), found by scanning the
    MXFP4 copy (:func:`quantize_mxfp4`) and rescoring the best ``top`` blocks' winners with the BF16 weight."""
    rows, (n, k) = x.shape[0], weight.shape
    bn, kb = 32, 256
    int8 = isinstance(weight, Int8Rows)
    rows_w, scale = (weight.q, weight.scale) if int8 else (weight, weight)
    assert n % bn == 0 and triton.next_power_of_2(n) == n and (k // 2) % kb == 0 and x.stride(1) == 1 and rows_w.stride(1) == 1
    blocks = n // bn
    vals = torch.empty((2 * rows, blocks), dtype=torch.float32, device=x.device)
    _fp4_scan_kernel[(blocks, rows)](x, packed, codes, vals, n, k, x.stride(0), blocks, BN=bn, KB=kb, num_warps=8)
    out = torch.empty((rows, 2), dtype=torch.float32, device=x.device)
    _rescore_kernel[(rows,)](x, rows_w, scale, vals, out, rows, x.stride(0), rows_w.stride(0), id_offset, BLOCKS=blocks,
                             K=k, PAD=triton.next_power_of_2(k), TOP=top, INT8=int8, num_warps=8)
    return out


@triton.jit
def _router_topk_kernel(l_ptr, b_ptr, w_ptr, i_ptr, stride_l, stride_o, scale, E: tl.constexpr,
                        TOPK: tl.constexpr, PAD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    ids = tl.arange(0, E)
    s = tl.sigmoid(tl.load(l_ptr + row * stride_l + ids))
    keys = s + tl.load(b_ptr + ids)
    slot = tl.arange(0, PAD)
    top_w = tl.zeros((PAD,), dtype=tl.float32)
    top_i = tl.zeros((PAD,), dtype=tl.int32)
    total = 0.0
    for j in tl.static_range(TOPK):
        best = tl.max(keys, axis=0)
        # equal keys: the lower expert id, as the stable sort
        e = tl.min(tl.where(keys == best, ids, E), axis=0)
        v = tl.sum(tl.where(ids == e, s, 0.0), axis=0)
        total += v
        top_w = tl.where(slot == j, v, top_w)
        top_i = tl.where(slot == j, e, top_i)
        keys = tl.where(ids == e, float("-inf"), keys)
    tl.store(w_ptr + row * stride_o + slot, top_w / total * scale, mask=slot < TOPK)
    tl.store(i_ptr + row * stride_o + slot, top_i, mask=slot < TOPK)


def router_topk(logits: torch.Tensor, bias: torch.Tensor, top_k: int, scale: float):
    """Score-space biased top-k: (weights fp32, ids int32), [rows, top_k]."""
    rows, e = logits.shape
    assert e == triton.next_power_of_2(e) and logits.dtype is torch.float32 and bias.dtype is torch.float32
    w = torch.empty((rows, top_k), dtype=torch.float32, device=logits.device)
    ids = torch.empty((rows, top_k), dtype=torch.int32, device=logits.device)
    _router_topk_kernel[(rows,)](logits, bias, w, ids, logits.stride(0), top_k, scale, E=e, TOPK=top_k,
                                 PAD=triton.next_power_of_2(top_k), num_warps=4)
    return w, ids


@triton.jit
def _combine_kernel(y_ptr, w_ptr, o_ptr, N, stride_t, stride_r, stride_w, stride_o, TOPK: tl.constexpr,
                    BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for r in tl.static_range(TOPK):
        acc += tl.load(y_ptr + row * stride_t + r * stride_r + offs, mask=mask, other=0.0).to(tl.float32) \
            * tl.load(w_ptr + row * stride_w + r)
    tl.store(o_ptr + row * stride_o + offs, acc.to(tl.bfloat16), mask=mask)


def combine_routes(y: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    t, k, n = y.shape
    out = torch.empty((t, n), dtype=torch.bfloat16, device=y.device)
    _combine_kernel[(t, triton.cdiv(n, 256))](y, weights, out, n, y.stride(0), y.stride(1), weights.stride(0),
                                              out.stride(0), TOPK=k, BLOCK=256, num_warps=4)
    return out


@triton.jit(do_not_specialize=["scale"])
def _gdp_step_kernel(x_ptr, gate_ptr, dec_ptr, beta_ptr, o_ptr, state, indices, alog_ptr, dtb_ptr, nw_ptr,
                     stride_x, stride_gate, stride_dec, stride_beta, stride_o,
                     stride_s_slot, stride_s_h, stride_s_v, stride_s_k,
                     H: tl.constexpr, NHH: tl.constexpr, K: tl.constexpr, V: tl.constexpr, EPS: tl.constexpr, scale):
    i_h = tl.program_id(0)
    i_n = tl.program_id(1)
    o_k = tl.arange(0, K)
    o_v = tl.arange(0, V)
    idx = tl.load(indices + i_n).to(tl.int64)
    p_s = state + idx * stride_s_slot + i_h * stride_s_h + o_v[None, :] * stride_s_v + o_k[:, None] * stride_s_k
    h = tl.load(p_s).to(tl.float32)
    x = x_ptr + i_n * stride_x
    q = tl.load(x + i_h * K + o_k).to(tl.float32)
    q = q / tl.sqrt(tl.sum(q * q) + 1e-6) * scale
    # log decay: -exp(A_log) * softplus(logit + dt_bias)
    d = tl.load(dec_ptr + i_n * stride_dec + i_h).to(tl.float32) + tl.load(dtb_ptr + i_h)
    sp = tl.where(d <= 20.0, libdevice.log1p(tl.exp(tl.minimum(d, 20.0))), d)
    h = h * tl.exp(-tl.exp(tl.load(alog_ptr + i_h)) * sp)
    p_k = x + H * K + i_h * NHH * K
    p_v = x + H * K * (1 + NHH) + i_h * NHH * V
    for j in tl.static_range(NHH):
        k = tl.load(p_k + j * K + o_k).to(tl.float32)
        k = k / tl.sqrt(tl.sum(k * k) + 1e-6)
        v = tl.load(p_v + j * V + o_v).to(tl.float32)
        b = tl.sigmoid(tl.load(beta_ptr + i_n * stride_beta + i_h * NHH + j).to(tl.float32))
        delta = b * (v - tl.sum(h * k[:, None], 0))
        h = h + k[:, None] * delta[None, :]
    tl.store(p_s, h)
    # o_norm, one group per head: norm(out * silu(gate)) * weight
    y = tl.sum(h * q[:, None], 0).to(tl.bfloat16).to(tl.float32)
    z = tl.load(gate_ptr + i_n * stride_gate + i_h * V + o_v).to(tl.float32)
    y = y * z * tl.sigmoid(z)
    y = y * tl.rsqrt(tl.sum(y * y) / V + EPS) * tl.load(nw_ptr + i_h * V + o_v).to(tl.float32)
    tl.store(o_ptr + i_n * stride_o + i_h * V + o_v, y.to(tl.bfloat16))


def gdp_step(mixed: torch.Tensor, gate: torch.Tensor, decay: torch.Tensor, beta: torch.Tensor, state: torch.Tensor,
             indices: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor, norm_weight: torch.Tensor, *,
             num_householder: int, scale: float, eps: float) -> torch.Tensor:
    """One decode token a request: decay, the Householder delta steps, the read and the gated group RMSNorm, in one
    launch. ``mixed`` is the conv output [B, q | k | v], the logits are the raw BF16 projections."""
    _, h, v, k = state.shape
    rows = mixed.shape[0]
    out = torch.empty((rows, h * v), dtype=torch.bfloat16, device=mixed.device)
    _gdp_step_kernel[(h, rows)](
        mixed, gate, decay, beta, out, state, indices, a_log, dt_bias, norm_weight,
        mixed.stride(0), gate.stride(0), decay.stride(0), beta.stride(0), out.stride(0),
        state.stride(0), state.stride(1), state.stride(2), state.stride(3),
        H=h, NHH=num_householder, K=k, V=v, EPS=eps, scale=scale, num_warps=4,
    )
    return out


@triton.jit(do_not_specialize=["scale"])
def _gdp_verify_kernel(x_ptr, gate_ptr, dec_ptr, beta_ptr, o_ptr, state, indices, alog_ptr, dtb_ptr, nw_ptr,
                       sk_ptr, sv_ptr, sg_ptr, sb_ptr,
                       stride_x, stride_gate, stride_dec, stride_beta, stride_o,
                       stride_s_slot, stride_s_h, stride_s_v, stride_s_k,
                       stride_sk_b, stride_sk_t, stride_sk_h, stride_sk_j, stride_sv_b, stride_sv_t, stride_sv_h, stride_sv_j,
                       stride_sg_b, stride_sg_t, stride_sg_h, stride_sb_b, stride_sb_t, stride_sb_h, stride_sb_j,
                       H: tl.constexpr, NHH: tl.constexpr, K: tl.constexpr, V: tl.constexpr, ROWS: tl.constexpr,
                       EPS: tl.constexpr, scale):
    i_h = tl.program_id(0)
    i_n = tl.program_id(1)
    o_k = tl.arange(0, K)
    o_v = tl.arange(0, V)
    idx = tl.load(indices + i_n).to(tl.int64)
    h = tl.zeros([K, V], dtype=tl.float32)
    if idx >= 0:
        h = tl.load(state + idx * stride_s_slot + i_h * stride_s_h + o_v[None, :] * stride_s_v
                    + o_k[:, None] * stride_s_k).to(tl.float32)
    nw = tl.load(nw_ptr + i_h * V + o_v).to(tl.float32)
    rate = tl.exp(tl.load(alog_ptr + i_h))
    bias = tl.load(dtb_ptr + i_h)
    for t in range(0, ROWS):
        r = i_n * ROWS + t
        x = x_ptr + r * stride_x
        q = tl.load(x + i_h * K + o_k).to(tl.float32)
        q = q / tl.sqrt(tl.sum(q * q) + 1e-6) * scale
        d = tl.load(dec_ptr + r * stride_dec + i_h).to(tl.float32) + bias
        g = -rate * tl.where(d <= 20.0, libdevice.log1p(tl.exp(tl.minimum(d, 20.0))), d)
        tl.store(sg_ptr + i_n * stride_sg_b + t * stride_sg_t + i_h * stride_sg_h, g)
        h = h * tl.exp(g)
        p_k = x + H * K + i_h * NHH * K
        p_v = x + H * K * (1 + NHH) + i_h * NHH * V
        for j in tl.static_range(NHH):
            raw_k = tl.load(p_k + j * K + o_k)
            raw_v = tl.load(p_v + j * V + o_v)
            b = tl.sigmoid(tl.load(beta_ptr + r * stride_beta + i_h * NHH + j).to(tl.float32))
            tl.store(sk_ptr + i_n * stride_sk_b + t * stride_sk_t + i_h * stride_sk_h + j * stride_sk_j + o_k, raw_k)
            tl.store(sv_ptr + i_n * stride_sv_b + t * stride_sv_t + i_h * stride_sv_h + j * stride_sv_j + o_v, raw_v)
            tl.store(sb_ptr + i_n * stride_sb_b + t * stride_sb_t + i_h * stride_sb_h + j * stride_sb_j, b)
            k = raw_k.to(tl.float32)
            k = k / tl.sqrt(tl.sum(k * k) + 1e-6)
            delta = b * (raw_v.to(tl.float32) - tl.sum(h * k[:, None], 0))
            h = h + k[:, None] * delta[None, :]
        y = tl.sum(h * q[:, None], 0).to(tl.bfloat16).to(tl.float32)
        z = tl.load(gate_ptr + r * stride_gate + i_h * V + o_v).to(tl.float32)
        y = y * z * tl.sigmoid(z)
        y = y * tl.rsqrt(tl.sum(y * y) / V + EPS) * nw
        tl.store(o_ptr + r * stride_o + i_h * V + o_v, y.to(tl.bfloat16))


def gdp_verify_step(mixed: torch.Tensor, gate: torch.Tensor, decay: torch.Tensor, beta: torch.Tensor,
                    state: torch.Tensor, indices: torch.Tensor, stash, a_log: torch.Tensor, dt_bias: torch.Tensor,
                    norm_weight: torch.Tensor, *, num_householder: int, scale: float, eps: float,
                    rows_per_req: int) -> torch.Tensor:
    """``gdp_step`` over ``rows_per_req`` rows a request (request-major) from the live state, which stays untouched:
    each row's raw k / v, log decay and beta go to ``stash`` for gdp_state_replay, as gdp_verify leaves them."""
    _, h, v, k = state.shape
    rows = mixed.shape[0]
    bs = rows // rows_per_req
    sk, sv, sg, sb = stash
    assert bs * rows_per_req == rows and sk.shape[1] == rows_per_req and sk.shape[0] >= bs
    assert sk.dtype is torch.bfloat16 and sg.dtype is torch.float32 and sk.stride(4) == sv.stride(4) == 1
    out = torch.empty((rows, h * v), dtype=torch.bfloat16, device=mixed.device)
    _gdp_verify_kernel[(h, bs)](
        mixed, gate, decay, beta, out, state, indices, a_log, dt_bias, norm_weight, sk, sv, sg, sb,
        mixed.stride(0), gate.stride(0), decay.stride(0), beta.stride(0), out.stride(0),
        state.stride(0), state.stride(1), state.stride(2), state.stride(3),
        sk.stride(0), sk.stride(1), sk.stride(2), sk.stride(3), sv.stride(0), sv.stride(1), sv.stride(2), sv.stride(3),
        sg.stride(0), sg.stride(1), sg.stride(2), sb.stride(0), sb.stride(1), sb.stride(2), sb.stride(3),
        H=h, NHH=num_householder, K=k, V=v, ROWS=rows_per_req, EPS=eps, scale=scale, num_warps=4,
    )
    return out


@triton.jit
def _layer_norm(x, w_ptr, b_ptr, offs, mask, DIM: tl.constexpr, EPS: tl.constexpr):
    c = tl.where(mask, x - tl.sum(x, axis=0) / DIM, 0.0)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    return (c * tl.rsqrt(tl.sum(c * c, axis=0) / DIM + EPS) * w + b).to(tl.bfloat16)


@triton.jit
def _layer_norm_kernel(x_ptr, y_ptr, w_ptr, b_ptr, stride_x, stride_y, DIM: tl.constexpr, BLOCK: tl.constexpr,
                       EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < DIM
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * stride_y + offs, _layer_norm(x, w_ptr, b_ptr, offs, mask, DIM, EPS), mask=mask)


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    """LayerNorm with weight and bias, fp32 inside, BF16 out (the SDSA indexer's)."""
    y = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    _layer_norm_kernel[(x.shape[0],)](x, y, weight, bias, x.stride(0), y.stride(0), DIM=x.shape[1],
                                      BLOCK=triton.next_power_of_2(x.shape[1]), EPS=eps, num_warps=4)
    return y


@triton.jit
def _pow2_scale(amax, floor):
    """sdsa._pow2_scale: ceil_pow2(max(amax, floor) / 448) and its reciprocal, on the exponent bits (448 = 1.75 * 2^8)."""
    a = tl.maximum(amax, floor)
    bits = a.to(tl.uint32, bitcast=True).to(tl.int32)
    e = (bits >> 23) - 8 + ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)
    scale = tl.where(a > 0.0, (e << 23).to(tl.float32, bitcast=True), 0.0)
    inv = tl.where(a > 0.0, ((254 - e) << 23).to(tl.float32, bitcast=True), 0.0)
    return scale, inv


@triton.jit
def _sdsa_prep_kernel(m_ptr, qb_ptr, kc_ptr, vc_ptr, rows_ptr, scales_ptr, loc_ptr, nw_ptr, nb_ptr, qo_ptr, wo_ptr,
                      stride_m, stride_qb, stride_kc, stride_vc, k_floor, q_floor, weights_scale,
                      LQ: tl.constexpr, KV: tl.constexpr, D: tl.constexpr, HEADS: tl.constexpr,
                      ROW_BYTES: tl.constexpr, EPS: tl.constexpr, ks_ptr=None, vs_ptr=None, GROUPS: tl.constexpr = 0):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(loc_ptr + row).to(tl.int64)
    m = m_ptr + row * stride_m + LQ
    if GROUPS > 0:  # fp8_ds_mla rows: E4M3 with a power-of-two scale a group (kv_rows.py _store_fp8_group_kernel)
        GD: tl.constexpr = KV // GROUPS
        o_g = tl.arange(0, GD)
        for g in tl.static_range(GROUPS):
            x = tl.load(m + g * GD + o_g).to(tl.float32)
            xs, xi = _pow2_scale(tl.max(tl.abs(x), axis=0), 0.0)
            tl.store(kc_ptr + slot * stride_kc + g * GD + o_g, e4m3_f32_to_u8(round_e4m3(x * xi)))
            tl.store(ks_ptr + slot * GROUPS + g, xs)
            x = tl.load(m + KV + g * GD + o_g).to(tl.float32)
            xs, xi = _pow2_scale(tl.max(tl.abs(x), axis=0), 0.0)
            tl.store(vc_ptr + slot * stride_vc + g * GD + o_g, e4m3_f32_to_u8(round_e4m3(x * xi)))
            tl.store(vs_ptr + slot * GROUPS + g, xs)
    else:
        o_kv = tl.arange(0, KV)
        tl.store(kc_ptr + slot * stride_kc + o_kv, tl.load(m + o_kv))
        tl.store(vc_ptr + slot * stride_vc + o_kv, tl.load(m + KV + o_kv))
    # the indexer key: LayerNorm, then E4M3 with one power-of-two scale, 132 bytes
    o_d = tl.arange(0, D)
    k = tl.load(m + 2 * KV + o_d).to(tl.float32)
    k = _layer_norm(k, nw_ptr, nb_ptr, o_d, o_d < D, D, EPS).to(tl.float32)
    ks, ki = _pow2_scale(tl.max(tl.abs(k), axis=0), k_floor)
    kr = round_e4m3(tl.minimum(tl.maximum(k * ki, -448.0), 448.0))
    tl.store(rows_ptr + slot * ROW_BYTES + o_d, e4m3_f32_to_u8(kr))
    tl.store(scales_ptr + slot * (ROW_BYTES // 4) + D // 4, ks.to(tl.int32, bitcast=True))
    # the indexer queries, one scale a head, folded into the head's weight
    for h in tl.static_range(HEADS):
        q = tl.load(qb_ptr + row * stride_qb + h * D + o_d).to(tl.float32)
        qs, qi = _pow2_scale(tl.max(tl.abs(q), axis=0), q_floor)
        tl.store(qo_ptr + (row * HEADS + h) * D + o_d, round_e4m3(tl.minimum(tl.maximum(q * qi, -448.0), 448.0)))
        w = tl.load(m + 2 * KV + D + h).to(tl.float32)
        tl.store(wo_ptr + row * HEADS + h, w * qs * weights_scale)


def sdsa_prep(merged: torch.Tensor, qb: torch.Tensor, local_q: int, k_cache: torch.Tensor, v_cache: torch.Tensor,
              index_rows: torch.Tensor, out_loc: torch.Tensor, norm_weight: torch.Tensor, norm_bias: torch.Tensor, *,
              eps: float, k_floor: float, q_floor: float, weights_scale: float, q_dtype: torch.dtype = torch.float32,
              k_scale: torch.Tensor | None = None, v_scale: torch.Tensor | None = None):
    """What a decode row does before the indexer scores, in one launch: its K/V and 132-byte indexer key stored at
    ``out_loc`` (fp8_ds_mla codes when the scale tensors come with them), its indexer queries quantized. ``merged`` is
    [q | k | v | indexer k | head weights]. Returns (q_fp8 [T, 4, 128] ``q_dtype`` (fp16 holds the codes exactly),
    weights [T, 4] fp32)."""
    t = merged.shape[0]
    _, page, heads, kv = k_cache.shape
    assert heads == 1 and k_cache.dtype is (torch.bfloat16 if k_scale is None else torch.uint8)
    assert index_rows.is_contiguous()
    quantized = {}
    if k_scale is not None:
        assert k_scale.dtype is v_scale.dtype is torch.float32 and k_scale.is_contiguous() and v_scale.is_contiguous()
        quantized = dict(ks_ptr=k_scale, vs_ptr=v_scale, GROUPS=k_scale.shape[-1])
    assert k_cache.stride(0) == page * k_cache.stride(1) and v_cache.stride(0) == page * v_cache.stride(1)
    n_heads, dim = qb.shape[1] // 128, 128
    assert merged.shape[1] == local_q + 2 * kv + dim + n_heads
    q_out = torch.empty((t, n_heads, dim), dtype=q_dtype, device=merged.device)
    w_out = torch.empty((t, n_heads), dtype=torch.float32, device=merged.device)
    _sdsa_prep_kernel[(t,)](
        merged, qb, k_cache, v_cache, index_rows, index_rows.view(torch.int32), out_loc, norm_weight, norm_bias,
        q_out, w_out, merged.stride(0), qb.stride(0), k_cache.stride(1), v_cache.stride(1),
        float(k_floor), float(q_floor), float(weights_scale),
        LQ=local_q, KV=kv, D=dim, HEADS=n_heads, ROW_BYTES=index_rows.shape[1], EPS=eps, num_warps=4,
        **quantized)
    return q_out, w_out


def gemv_rows(x: torch.Tensor, weight: torch.Tensor, copy: CopyPlan | None = None, **kwargs) -> torch.Tensor:
    """gemv for any row count, GEMV_ROWS_MAX at a time: each row keeps the bits it has alone."""
    if x.shape[0] <= GEMV_ROWS_MAX:
        return gemv(x, weight, copy=copy, **kwargs)
    # the plan goes to the first launch only: a DmaPlan's second launch would wait for the copies
    return torch.cat([gemv(x[i:i + GEMV_ROWS_MAX], weight, copy=copy if i == 0 else None, **kwargs)
                      for i in range(0, x.shape[0], GEMV_ROWS_MAX)])


__all__ = ["Int8Rows", "as_bf16", "combine_routes", "expert_project", "fused_enabled", "gdp_step", "gdp_verify_step", "gemv",
           "gemv_ok", "gemv_rows", "gemv_rows_ok", "head_top1", "layer_norm", "merge_rows", "quantize_mxfp4", "read_coeffs",
           "rmsnorm", "router_topk", "sdsa_prep", "streams_step", "weight_of", "write_coeffs"]
