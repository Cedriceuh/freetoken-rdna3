#include <freetoken/tensor.h>
#include <freetoken/utils.cuh>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

// The int8 weight-only projections of a wide decode step (9 rows and more: several requests, each with its drafts) on
// gfx11's matrix cores (FREETOKEN_INT8_WMMA). The int8 weight is read once per 16 or 32 activation rows and widened to
// bf16 in registers (exact: |q| <= 127), so nothing is dequantized to memory first; the products add up in fp32 and the
// row's fp32 scale is applied once, as in the GEMVs of kernel/triton/int8_gemv.py. A row's result does not depend on
// the other rows of the batch.
//
// One wave (32 lanes) is one matrix instruction's operand: A = 16 weight rows x 16 columns, lane l holding all 16
// columns of row l % 16 (lanes 16-31 repeat 0-15), B = 16 activation rows held the same way, and the result
// D[2 i + l / 16][l % 16] in 8 registers.
namespace {

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define FT_WMMA_GFX11 1
#else
#define FT_WMMA_GFX11 0
#endif

typedef short wm_s16 __attribute__((ext_vector_type(16)));
typedef uint32_t wm_u8 __attribute__((ext_vector_type(8)));
typedef float wm_f8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wm_f8 wm_bf16(const wm_s16& a, const wm_s16& b, const wm_f8& c) {
#if FT_WMMA_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    return c;  // host pass; run() refuses other GPUs
#endif
}

__device__ __forceinline__ float wm_bf16_to_f32(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }

// round to nearest even, a NaN as 0x7FFF
__device__ __forceinline__ uint16_t wm_f32_to_bf16(float f) {
    if (f != f) return 0x7FFFu;
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float wm_sigmoid(float x) {
    return 1.0f / (1.0f + __builtin_amdgcn_exp2f(x * -1.44269502162933349609375f));
}

// two small integers held in fp32 as a pair of bf16 (their upper halves)
__device__ __forceinline__ uint32_t wm_pair(float lo, float hi) {
#if FT_WMMA_GFX11
    return __builtin_amdgcn_perm(__float_as_uint(hi), __float_as_uint(lo), 0x07060302u);
#else
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u);
#endif
}

// 16 int8 as 16 bf16
__device__ __forceinline__ wm_s16 wm_widen(const uint4& q) {
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
    wm_u8 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v = static_cast<int>(w[i]);
        const float f0 = static_cast<float>((v << 24) >> 24), f1 = static_cast<float>((v << 16) >> 24);
        const float f2 = static_cast<float>((v << 8) >> 24), f3 = static_cast<float>(v >> 24);
        r[2 * i] = wm_pair(f0, f1);
        r[2 * i + 1] = wm_pair(f2, f3);
    }
    return __builtin_bit_cast(wm_s16, r);
}

__device__ __forceinline__ wm_s16 wm_load_bf16(const uint16_t* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    const uint4 lo = q[0], hi = q[1];
    const wm_u8 r = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(wm_s16, r);
}

__device__ __forceinline__ uint16_t wm_epilogue(float s, int n, int hc, int silu_cols) {
    uint16_t y = wm_f32_to_bf16(s);
    if (hc > 0 && n < silu_cols) {
        const float x = wm_bf16_to_f32(y) / static_cast<float>(hc);
        y = wm_f32_to_bf16(x * wm_sigmoid(x));
    }
    return y;
}

// NB x 16 weight rows a wave, KW waves over K (their partial sums added in wave order), MT x 16 activation rows, U
// 16-column steps loaded at a time
template <int NB, int KW, int MT, int U>
__global__ void __launch_bounds__(32 * KW) int8_gemm_wmma_kernel(
    const uint16_t* __restrict__ a, const int8_t* __restrict__ w, const float* __restrict__ scale,
    uint16_t* __restrict__ out, int M, int N, int K, int kpart, int nblocks, int64_t stride_wn, int64_t stride_am,
    int64_t stride_om, int hc, int silu_cols) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, l16 = lane & 15, hi = lane >> 4;
    const int n0 = (blockIdx.x % nblocks) * NB * 16, m0 = (blockIdx.x / nblocks) * MT * 16;
    const int k0 = warp * kpart, k1 = k0 + kpart < K ? k0 + kpart : K;
    const uint16_t* arow[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = m0 + t * 16 + l16;
        arow[t] = a + (m < M ? m : M - 1) * stride_am;
    }
    const int8_t* wrow[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int n = n0 + b * 16 + l16;
        wrow[b] = w + (n < N ? n : N - 1) * stride_wn;
    }
    wm_f8 acc[NB][MT];
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[b][t] = wm_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int k = k0;
    if constexpr (U > 1) {
        for (; k + 16 * U <= k1; k += 16 * U) {
            uint4 wq[U][NB];
            wm_s16 x[U][MT];
#pragma unroll
            for (int u = 0; u < U; ++u) {
#pragma unroll
                for (int b = 0; b < NB; ++b) wq[u][b] = *reinterpret_cast<const uint4*>(wrow[b] + k + 16 * u);
#pragma unroll
                for (int t = 0; t < MT; ++t) x[u][t] = wm_load_bf16(arow[t] + k + 16 * u);
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    const wm_s16 q = wm_widen(wq[u][b]);
#pragma unroll
                    for (int t = 0; t < MT; ++t) acc[b][t] = wm_bf16(q, x[u][t], acc[b][t]);
                }
            }
        }
    }
    for (; k < k1; k += 16) {
        wm_s16 x[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) x[t] = wm_load_bf16(arow[t] + k);
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const wm_s16 q = wm_widen(*reinterpret_cast<const uint4*>(wrow[b] + k));
#pragma unroll
            for (int t = 0; t < MT; ++t) acc[b][t] = wm_bf16(q, x[t], acc[b][t]);
        }
    }
    if constexpr (KW == 1) {
#pragma unroll
        for (int b = 0; b < NB; ++b)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int n = n0 + b * 16 + 2 * i + hi;
                if (n >= N) continue;
                const float sc = scale[n];
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const int m = m0 + t * 16 + l16;
                    if (m < M) out[m * stride_om + n] = wm_epilogue(acc[b][t][i] * sc, n, hc, silu_cols);
                }
            }
    } else {
        __shared__ float part[KW][NB * MT * 8][32];
#pragma unroll
        for (int b = 0; b < NB; ++b)
#pragma unroll
            for (int t = 0; t < MT; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) part[warp][(b * MT + t) * 8 + i][lane] = acc[b][t][i];
        __syncthreads();
        for (int j = warp; j < NB * MT * 8; j += KW) {
            const int i = j % 8, t = (j / 8) % MT, b = j / 8 / MT;
            const int n = n0 + b * 16 + 2 * i + hi, m = m0 + t * 16 + l16;
            if (n >= N || m >= M) continue;
            float s = part[0][j][lane];
#pragma unroll
            for (int p = 1; p < KW; ++p) s += part[p][j][lane];
            out[m * stride_om + n] = wm_epilogue(s * scale[n], n, hc, silu_cols);
        }
    }
}

// hc_gate_mix(rn, a @ (w * scale)^T) of a hyper-connection's up projection: w [4 HD, K], a wave taking 16 hidden
// indices of the 4 streams (KW waves over K, U steps loaded at a time), so that a lane ends with the 4 gates of its
// (row, index) and mixes them itself
template <int KW, int MT, int U>
__global__ void __launch_bounds__(32 * KW) int8_hc_mix_wmma_kernel(
    const uint16_t* __restrict__ a, const int8_t* __restrict__ w, const float* __restrict__ scale,
    const uint16_t* __restrict__ rn, uint16_t* __restrict__ out, int M, int K, int HD, int kpart, int nblocks,
    int64_t stride_wn, int64_t stride_am, int64_t stride_rn, int64_t stride_om) {
    constexpr int HC = 4;
    __shared__ float part[KW][HC * MT * 8][32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, l16 = lane & 15, hi = lane >> 4;
    const int h0 = (blockIdx.x % nblocks) * 16, m0 = (blockIdx.x / nblocks) * MT * 16;
    const int k0 = warp * kpart, k1 = k0 + kpart < K ? k0 + kpart : K;
    const uint16_t* arow[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = m0 + t * 16 + l16;
        arow[t] = a + (m < M ? m : M - 1) * stride_am;
    }
    const int8_t* wrow = w + (h0 + l16 < HD ? h0 + l16 : HD - 1) * stride_wn;
    wm_f8 acc[HC][MT];
#pragma unroll
    for (int s = 0; s < HC; ++s)
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[s][t] = wm_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = k0; k < k1; k += 16 * U) {
        uint4 wq[U][HC];
        wm_s16 x[U][MT];
#pragma unroll
        for (int u = 0; u < U; ++u) {
#pragma unroll
            for (int s = 0; s < HC; ++s)
                wq[u][s] = *reinterpret_cast<const uint4*>(wrow + s * HD * stride_wn + k + 16 * u);
#pragma unroll
            for (int t = 0; t < MT; ++t) x[u][t] = wm_load_bf16(arow[t] + k + 16 * u);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                const wm_s16 q = wm_widen(wq[u][s]);
#pragma unroll
                for (int t = 0; t < MT; ++t) acc[s][t] = wm_bf16(q, x[u][t], acc[s][t]);
            }
        }
    }
#pragma unroll
    for (int s = 0; s < HC; ++s)
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) part[warp][(s * MT + t) * 8 + i][lane] = acc[s][t][i];
    __syncthreads();
    for (int j = warp; j < MT * 8; j += KW) {
        const int i = j % 8, t = j / 8, h = h0 + 2 * i + hi, m = m0 + t * 16 + l16;
        if (h >= HD || m >= M) continue;
        float y = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const int n = s * HD + h;
            float g = part[0][(s * MT + t) * 8 + i][lane];
#pragma unroll
            for (int p = 1; p < KW; ++p) g += part[p][(s * MT + t) * 8 + i][lane];
            const float sig = wm_sigmoid(wm_bf16_to_f32(wm_f32_to_bf16(g * scale[n])));
            y = __builtin_fmaf(sig, wm_bf16_to_f32(rn[m * stride_rn + n]), y);
        }
        out[m * stride_om + h] = wm_f32_to_bf16(y / static_cast<float>(HC));
    }
}

struct Int8GemmWmma {
    template <int NB, int KW, int MT, int U>
    static void go(const tvm::ffi::TensorView& x, const tvm::ffi::TensorView& w, const tvm::ffi::TensorView& scale,
                   const tvm::ffi::TensorView& out, DLDevice device, int m, int n, int k, int64_t sx, int64_t sw,
                   int64_t so, int hc, int silu_cols) {
        const int nblocks = (n + NB * 16 - 1) / (NB * 16), mblocks = (m + MT * 16 - 1) / (MT * 16);
        const int kpart = (k / 16 + KW - 1) / KW * 16;
        host::LaunchKernel(nblocks * mblocks, 32 * KW, device)(
            int8_gemm_wmma_kernel<NB, KW, MT, U>, static_cast<const uint16_t*>(x.data_ptr()),
            static_cast<const int8_t*>(w.data_ptr()), static_cast<const float*>(scale.data_ptr()),
            static_cast<uint16_t*>(out.data_ptr()), m, n, k, kpart, nblocks, sw, sx, so, hc, silu_cols);
    }

    template <int NB, int KW, int MT, typename... Args>
    static void steps(int u, Args&&... args) {
        if (u == 1) return go<NB, KW, MT, 1>(args...);
        if (u == 2) return go<NB, KW, MT, 2>(args...);
        go<NB, KW, MT, 4>(args...);
    }

    template <int NB, int KW, typename... Args>
    static void rows(int mt, int u, Args&&... args) {
        if (mt == 1) return steps<NB, KW, 1>(u, args...);
        steps<NB, KW, 2>(u, args...);
    }

    static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView scale,
                    tvm::ffi::TensorView out, int hc, int silu_cols, int nb, int kw, int mt, int u) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto M = SymbolicSize{"rows"};
        auto N = SymbolicSize{"N"};
        auto K = SymbolicSize{"K"};
        auto xs = SymbolicSize{"x row stride"};
        auto ws = SymbolicSize{"w row stride"};
        auto os = SymbolicSize{"out row stride"};
        auto xd = SymbolicDType{};
        auto od = SymbolicDType{};
        TensorMatcher({M, K}).with_strides({xs, 1}).with_dtype(xd).with_device<kDLCUDA, kDLROCM>(device).verify(x);
        TensorMatcher({N, K}).with_strides({ws, 1}).with_dtype<int8_t>().with_device<kDLCUDA, kDLROCM>(device)
            .verify(w);
        TensorMatcher({N}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(scale);
        TensorMatcher({M, N}).with_strides({os, 1}).with_dtype(od).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        for (const auto dt : {xd.unwrap(), od.unwrap()}) {
            RuntimeCheck(dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1, "int8 WMMA GEMM: bfloat16 x and out");
        }
        const int m = static_cast<int>(M.unwrap()), n = static_cast<int>(N.unwrap()), k = static_cast<int>(K.unwrap());
        RuntimeCheck(k % 16 == 0, "int8 WMMA GEMM: K a multiple of 16");
        RuntimeCheck(mt == 1 || mt == 2, "int8 WMMA GEMM: 16 or 32 activation rows a wave");
        const auto dev = device.unwrap();
        const int64_t sx = xs.unwrap(), sw = ws.unwrap(), so = os.unwrap();
        const int tiles = nb * 100 + kw;
        switch (tiles) {
            case 104: return rows<1, 4>(mt, u, x, w, scale, out, dev, m, n, k, sx, sw, so, hc, silu_cols);
            case 108: return rows<1, 8>(mt, u, x, w, scale, out, dev, m, n, k, sx, sw, so, hc, silu_cols);
            case 116: return rows<1, 16>(mt, u, x, w, scale, out, dev, m, n, k, sx, sw, so, hc, silu_cols);
            case 204: return rows<2, 4>(mt, u, x, w, scale, out, dev, m, n, k, sx, sw, so, hc, silu_cols);
            case 208: return rows<2, 8>(mt, u, x, w, scale, out, dev, m, n, k, sx, sw, so, hc, silu_cols);
            default: RuntimeCheck(false, "int8 WMMA GEMM: no such tiles");
        }
    }
};

struct Int8HcMixWmma {
    static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView scale,
                    tvm::ffi::TensorView rn, tvm::ffi::TensorView out, int kw, int mt, int u) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto M = SymbolicSize{"rows"};
        auto N = SymbolicSize{"N"};
        auto K = SymbolicSize{"K"};
        auto H = SymbolicSize{"hidden"};
        auto xs = SymbolicSize{"x row stride"};
        auto ws = SymbolicSize{"w row stride"};
        auto rs = SymbolicSize{"rn row stride"};
        auto os = SymbolicSize{"out row stride"};
        auto xd = SymbolicDType{};
        auto rd = SymbolicDType{};
        auto od = SymbolicDType{};
        TensorMatcher({M, K}).with_strides({xs, 1}).with_dtype(xd).with_device<kDLCUDA, kDLROCM>(device).verify(x);
        TensorMatcher({N, K}).with_strides({ws, 1}).with_dtype<int8_t>().with_device<kDLCUDA, kDLROCM>(device)
            .verify(w);
        TensorMatcher({N}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(scale);
        TensorMatcher({M, N}).with_strides({rs, 1}).with_dtype(rd).with_device<kDLCUDA, kDLROCM>(device).verify(rn);
        TensorMatcher({M, H}).with_strides({os, 1}).with_dtype(od).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        for (const auto dt : {xd.unwrap(), rd.unwrap(), od.unwrap()}) {
            RuntimeCheck(dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1, "int8 WMMA hc mix: bfloat16 operands");
        }
        const int m = static_cast<int>(M.unwrap()), hd = static_cast<int>(H.unwrap()), k = static_cast<int>(K.unwrap());
        RuntimeCheck(k % 16 == 0 && N.unwrap() == 4 * H.unwrap(), "int8 WMMA hc mix: K a multiple of 16, 4 streams");
        const int nblocks = (hd + 15) / 16, mblocks = (m + mt * 16 - 1) / (mt * 16);
        const int kpart = (k / 16 + kw - 1) / kw * 16;
        RuntimeCheck(k % (kw * 16 * u) == 0, "int8 WMMA hc mix: K a multiple of the waves' steps");
        auto launch = LaunchKernel(nblocks * mblocks, 32 * kw, device.unwrap());
        auto* xa = static_cast<const uint16_t*>(x.data_ptr());
        auto* wa = static_cast<const int8_t*>(w.data_ptr());
        auto* sa = static_cast<const float*>(scale.data_ptr());
        auto* ra = static_cast<const uint16_t*>(rn.data_ptr());
        auto* oa = static_cast<uint16_t*>(out.data_ptr());
        const int64_t sx = xs.unwrap(), sw = ws.unwrap(), sr = rs.unwrap(), so = os.unwrap();
#define FT_HC_MIX(KW, MT, U)                                                                                      \
    if (kw == KW && mt == MT && u == U) {                                                                         \
        launch(int8_hc_mix_wmma_kernel<KW, MT, U>, xa, wa, sa, ra, oa, m, k, hd, kpart, nblocks, sw, sx, sr, so); \
        return;                                                                                                   \
    }
        FT_HC_MIX(1, 1, 4) FT_HC_MIX(2, 1, 1) FT_HC_MIX(2, 1, 2) FT_HC_MIX(2, 1, 4) FT_HC_MIX(2, 2, 1) FT_HC_MIX(2, 2, 2)
        FT_HC_MIX(4, 1, 1) FT_HC_MIX(4, 1, 2) FT_HC_MIX(4, 1, 4) FT_HC_MIX(4, 2, 1) FT_HC_MIX(4, 2, 2)
        FT_HC_MIX(8, 1, 1) FT_HC_MIX(8, 1, 2) FT_HC_MIX(8, 2, 1) FT_HC_MIX(8, 2, 2)
#undef FT_HC_MIX
        RuntimeCheck(false, "int8 WMMA hc mix: no such tiles");
    }
};

}  // namespace
