#pragma once

#include "wmma.cuh"

// Matrix products on gfx11's matrix cores whose results leave the registers finished: activated, turned, laid out for the next
// step (kernel/packed_gemm.py). A library's product writes them, the next kernel reads them all back and writes them again.
// Operands lie packed, [tiles of 16 rows, K / 16, 16, 16]: a wave's load is whole cache lines used at once.
namespace {

template <class T>
__device__ __forceinline__ T& pg_at(T* base, uint32_t bytes) {  // a wave's address + a lane's offset
    return *reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(base) + bytes);
}
__device__ __forceinline__ wm_s16 pg_load(const uint16_t* base, uint32_t bytes) {
    const uint4 lo = pg_at(reinterpret_cast<const uint4*>(base), bytes), up = pg_at(reinterpret_cast<const uint4*>(base) + 1, bytes);
    return __builtin_bit_cast(wm_s16, wm_u8{lo.x, lo.y, lo.z, lo.w, up.x, up.y, up.z, up.w});
}
__device__ __forceinline__ float pg_sigmoid(float x) { return __builtin_amdgcn_rcpf(1.f + wm_expe(-x)); }
__device__ __forceinline__ uint4 pg_half(const wm_s16& x, int hi) {
    const wm_u8 y = __builtin_bit_cast(wm_u8, x);
    return hi ? make_uint4(y[4], y[5], y[6], y[7]) : make_uint4(y[0], y[1], y[2], y[3]);
}

constexpr int kPgWaves = 4, kPgBand = 12;

// A wave makes 64 rows x 64 columns; a group is 2 x 2 waves, which read the same operands. Groups go in bands of 12 along the
// rows, so that those in flight find each other's operands in the L2.
struct PgTile {
    int m0, n0;
    __device__ __forceinline__ PgTile(int group, int wave, int M, int across) {
        const int down = (M + 127) / 128, band = group / (kPgBand * across), left = down - band * kPgBand, high = left < kPgBand ? left : kPgBand;
        const int at = group - band * kPgBand * across;
        m0 = ((band * kPgBand + at % high) * 2 + wave / 2) * 64, n0 = (at / high * 2 + wave % 2) * 64;
    }
};
inline int pg_across(int n) { return (n + 127) / 128; }
inline int pg_groups(int m, int n) { return pg_across(n) * ((m + 127) / 128); }

// acc[i][j]: rows m0 + 16 i + l16 of x, columns n0 + 16 j + 2 r + hi, r the register
__device__ __forceinline__ void pg_multiply(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const PgTile& at, int M, int N, int K, int l16,
                                            wm_f8 (&acc)[4][4]) {
    const uint16_t* xp = x + static_cast<int64_t>(at.m0) * K;
    const uint16_t* wp = w + static_cast<int64_t>(at.n0) * K;
    const uint32_t of = l16 * 32;
    int tile[4], column[4];  // those past the end read the first one's
#pragma unroll
    for (int i = 0; i < 4; ++i) tile[i] = (at.m0 + 16 * i < M ? i : 0) * 16 * K, column[i] = (at.n0 + 16 * i < N ? i : 0) * 16 * K;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = kWmZero;
    for (int k = 0; k < K; k += 16) {
        wm_s16 f[4], g[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) f[i] = pg_load(xp + tile[i] + k * 16, of);
#pragma unroll
        for (int j = 0; j < 4; ++j) g[j] = pg_load(wp + column[j] + k * 16, of);
        wm_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i][j] = wm_bf16(g[j], f[i], acc[i][j]);
    }
}

// fp32 to bf16 as torch rounds, ties to even: sums of two bf16 often fall halfway
__device__ __forceinline__ uint32_t pg_even_pair(float lo, float hi) {
    const uint32_t a = __float_as_uint(lo), b = __float_as_uint(hi);
    return wm_pair(__uint_as_float(a + 0x7FFFu + (a >> 16 & 1u)), __uint_as_float(b + 0x7FFFu + (b >> 16 & 1u)));
}

// residual += x (without x: as it is), then its layer norm, packed. A wave a row, 256 values at a time, K a multiple of 128.
template <int K>
__global__ void __launch_bounds__(8 * 32) pg_fold_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ residual, const uint16_t* __restrict__ weight,
                                                         const uint16_t* __restrict__ bias, uint16_t* __restrict__ out, int M, float eps) {
    constexpr int PER = (K + 255) / 256;
    const int lane = threadIdx.x % 32, row = __builtin_amdgcn_readfirstlane(blockIdx.x * 8 + threadIdx.x / 32);
    if (row >= M) return;
    const uint32_t of = lane * 16;
    const auto in = [&](int i) { return 256 * i + 8 * lane < K; };
    uint4* r = reinterpret_cast<uint4*>(residual + static_cast<int64_t>(row) * K);
    const uint4* h = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * K);
    uint4 a[PER], b[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        a[i] = b[i] = make_uint4(0u, 0u, 0u, 0u);
        if (!in(i)) continue;
        a[i] = pg_at(r + 32 * i, of);
        if (x) b[i] = pg_at(h + 32 * i, of);
    }
    wm_fence();
    float v[PER][8], sum = 0.f, square = 0.f;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        uint32_t s[4] = {a[i].x, a[i].y, a[i].z, a[i].w};
        const uint32_t t[4] = {b[i].x, b[i].y, b[i].z, b[i].w};
        if (x) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                s[j] = pg_even_pair(__uint_as_float(s[j] << 16) + __uint_as_float(t[j] << 16),
                                    __uint_as_float(s[j] & 0xFFFF0000u) + __uint_as_float(t[j] & 0xFFFF0000u));
            if (in(i)) pg_at(r + 32 * i, of) = make_uint4(s[0], s[1], s[2], s[3]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[i][2 * j] = __uint_as_float(s[j] << 16), v[i][2 * j + 1] = __uint_as_float(s[j] & 0xFFFF0000u);
            sum += v[i][2 * j] + v[i][2 * j + 1];
        }
    }
    const auto all = [&](float y) {  // the sum over the wave
        y += wm_other(y);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = __float_as_uint(y);
            const uint32_t o = i == 0   ? __builtin_amdgcn_permlane16(u, u, 0x67452301u, 0xefcdab89u, false, false)
                               : i == 1 ? __builtin_amdgcn_permlane16(u, u, 0x54761032u, 0xdcfe98bau, false, false)
                               : i == 2 ? __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false)
                                        : __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false);
            y += __uint_as_float(o);
        }
        return y;
    };
    const float mean = all(sum) / K;
#pragma unroll
    for (int i = 0; i < PER; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) v[i][j] = in(i) ? v[i][j] - mean : 0.f, square = __builtin_fmaf(v[i][j], v[i][j], square);
    const float scale = 1.f / __builtin_sqrtf(all(square) / K + eps);
    uint16_t* o = out + (static_cast<int64_t>(row / 16) * K + row % 16) * 16;
    const uint32_t to = lane / 2 * 512 + lane % 2 * 16;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        if (!in(i)) break;
        const uint4 wq = pg_at(reinterpret_cast<const uint4*>(weight) + 32 * i, of), bq = pg_at(reinterpret_cast<const uint4*>(bias) + 32 * i, of);
        const uint32_t w[4] = {wq.x, wq.y, wq.z, wq.w}, c[4] = {bq.x, bq.y, bq.z, bq.w};
        uint32_t y[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float w0 = __uint_as_float(w[j] << 16), w1 = __uint_as_float(w[j] & 0xFFFF0000u), v0 = v[i][2 * j] * scale, v1 = v[i][2 * j + 1] * scale;
            y[j] = wm_near_pair(__builtin_fmaf(v0, w0, __uint_as_float(c[j] << 16)), __builtin_fmaf(v1, w1, __uint_as_float(c[j] & 0xFFFF0000u)));
        }
        pg_at(reinterpret_cast<uint4*>(o + i * 16 * 256), to) = make_uint4(y[0], y[1], y[2], y[3]);
    }
}

// out [M, N] = act(x W^T + bias), act GELU (its tanh form) or nothing
template <bool GELU>
__global__ void __launch_bounds__(kPgWaves * 32) pg_product_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ bias,
                                                                   uint16_t* __restrict__ out, int M, int N, int K, int across) {
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32), lane = threadIdx.x % 32, l16 = lane & 15, hi = lane >> 4;
    const PgTile at(blockIdx.x, wave, M, across);
    if (at.m0 >= M || at.n0 >= N) return;
    wm_f8 acc[4][4];
    pg_multiply(x, w, at, M, N, K, l16, acc);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (at.n0 + 16 * j >= N) break;
        float b[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) b[r] = wm_bf16_to_f32(bias[at.n0 + 16 * j + 2 * r + hi]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = at.m0 + 16 * i + l16;
            wm_f8 z;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float y = acc[i][j][r] + b[r];
                // y (1 + tanh a) / 2 = y sigmoid(2 a), a = sqrt(2 / pi) (y + 0.044715 y^3)
                z[r] = GELU ? y * pg_sigmoid(1.5957691216057308f * (y + 0.044715f * y * y * y)) : y;
            }
            const uint4 y = pg_half(wm_column(z, hi), hi);
            if (row < M) *reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * N + at.n0 + 16 * j + 8 * hi) = y;
        }
    }
}

struct PackedGemm {
    static void fold(tvm::ffi::Optional<tvm::ffi::TensorView> x, tvm::ffi::TensorView residual, tvm::ffi::TensorView weight, tvm::ffi::TensorView bias,
                     tvm::ffi::TensorView out, double eps) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto M = SymbolicSize{"rows"};
        auto P = SymbolicSize{"padded rows"};
        auto K = SymbolicSize{"width"};
        auto dt = SymbolicDType{};
        TensorMatcher({M, K}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(residual);
        TensorMatcher({K}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(weight);
        TensorMatcher({P, K}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        if (x.has_value()) TensorMatcher({M, K}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(x.value());
        TensorMatcher({K}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(bias);
        const auto d = dt.unwrap();
        const int m = static_cast<int>(M.unwrap());
        RuntimeCheck(d.code == kDLBfloat && d.bits == 16 && d.lanes == 1, "packed products: bfloat16");
        RuntimeCheck(P.unwrap() == (m + 15) / 16 * 16, "packed products: whole tiles of 16 rows");
        const int k = static_cast<int>(K.unwrap());
        RuntimeCheck(k == 1024 || k == 1152, "packed products: a layer norm of width 1024 or 1152");
        LaunchKernel((m + 7) / 8, 256, device.unwrap())(k == 1024 ? pg_fold_kernel<1024> : pg_fold_kernel<1152>, x.has_value() ? static_cast<const uint16_t*>(x.value().data_ptr()) : nullptr,
            static_cast<uint16_t*>(residual.data_ptr()), static_cast<const uint16_t*>(weight.data_ptr()), static_cast<const uint16_t*>(bias.data_ptr()),
            static_cast<uint16_t*>(out.data_ptr()), m, static_cast<float>(eps));
    }

    static void product(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView bias, tvm::ffi::TensorView out, bool gelu) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto M = SymbolicSize{"rows"};
        auto P = SymbolicSize{"padded rows"};
        auto N = SymbolicSize{"columns"};
        auto K = SymbolicSize{"inner"};
        auto dt = SymbolicDType{};
        TensorMatcher({P, K}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(x);
        TensorMatcher({N, K}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(w);
        TensorMatcher({M, N}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        TensorMatcher({N}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(bias);
        const auto d = dt.unwrap();
        const int m = static_cast<int>(M.unwrap()), n = static_cast<int>(N.unwrap()), k = static_cast<int>(K.unwrap());
        RuntimeCheck(d.code == kDLBfloat && d.bits == 16 && d.lanes == 1, "packed products: bfloat16");
        RuntimeCheck(P.unwrap() == (m + 15) / 16 * 16, "packed products: whole tiles of 16 rows");
        RuntimeCheck(n % 16 == 0 && k % 16 == 0, "packed products: whole tiles of 16 columns");
        LaunchKernel(pg_groups(m, n), kPgWaves * 32, device.unwrap())(gelu ? pg_product_kernel<true> : pg_product_kernel<false>, static_cast<const uint16_t*>(x.data_ptr()),
            static_cast<const uint16_t*>(w.data_ptr()), static_cast<const uint16_t*>(bias.data_ptr()), static_cast<uint16_t*>(out.data_ptr()), m, n, k, pg_across(n));
    }
};

}  // namespace
