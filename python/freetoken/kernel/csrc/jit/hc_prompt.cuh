#pragma once

#include "packed_gemm.cuh"

// The second half of a hyper-connection's mix over a prompt's rows (kernel/hc_prompt.py): the up projection's gates of the four
// streams are used in the registers where they are made, on the normed streams of the same rows, and never go to memory.
namespace {

constexpr int kHpWaves = 4;

// 16 rows of x by 16 of w, both packed: tiles i of x at xt[i], j of w at wt[j]
template <int I, int J>
__device__ __forceinline__ void hp_multiply(const uint16_t* xp, const uint16_t* wp, const int (&xt)[I], const int (&wt)[J], int K, int l16,
                                            wm_f8 (&acc)[I][J]) {
    const uint32_t of = l16 * 32;
#pragma unroll
    for (int i = 0; i < I; ++i)
#pragma unroll
        for (int j = 0; j < J; ++j) acc[i][j] = kWmZero;
    for (int k = 0; k < K; k += 16) {
        wm_s16 f[I], g[J];
#pragma unroll
        for (int i = 0; i < I; ++i) f[i] = pg_load(xp + xt[i] + k * 16, of);
#pragma unroll
        for (int j = 0; j < J; ++j) g[j] = pg_load(wp + wt[j] + k * 16, of);
        wm_fence();
#pragma unroll
        for (int j = 0; j < J; ++j)
#pragma unroll
            for (int i = 0; i < I; ++i) acc[i][j] = wm_bf16(g[j], f[i], acc[i][j]);
    }
}

// lora [tiles, L / 16, 16, 16] = silu(x / 4) of the first L columns of x [M, ...], packed as packed_gemm.cuh has it
__global__ void __launch_bounds__(kHpWaves * 32) hp_silu_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ lora, int M, int L, int64_t stride) {
    const int i = blockIdx.x * kHpWaves * 32 + threadIdx.x, per = L / 8, row = i / per, at = i % per;  // 8 values a lane
    if (row >= (M + 15) / 16 * 16) return;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (row < M) v = *reinterpret_cast<const uint4*>(x + row * stride + at * 8);
    const uint32_t in[4] = {v.x, v.y, v.z, v.w};
    uint32_t y[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = __uint_as_float(in[j] << 16) * .25f, b = __uint_as_float(in[j] & 0xFFFF0000u) * .25f;
        y[j] = wm_near_pair(a * pg_sigmoid(a), b * pg_sigmoid(b));
    }
    *reinterpret_cast<uint4*>(lora + static_cast<int64_t>(row / 16) * 16 * L + (at / 2 * 16 + row % 16) * 16 + at % 2 * 8) = make_uint4(y[0], y[1], y[2], y[3]);
}

// the int8 weight [N, K] times its rows' scales as bf16, packed; a lane 16 values, N and K multiples of 16
__global__ void __launch_bounds__(kHpWaves * 32) hp_weight_kernel(const int8_t* __restrict__ q, const float* __restrict__ scale, uint16_t* __restrict__ out, int N, int K,
                                                                  int64_t stride) {
    const int i = blockIdx.x * kHpWaves * 32 + threadIdx.x, per = K / 16, tile = i / (16 * per), at = i / 16 % per, row = tile * 16 + i % 16;
    if (row >= N) return;
    const uint4 v = *reinterpret_cast<const uint4*>(q + row * stride + at * 16);
    const uint32_t in[4] = {v.x, v.y, v.z, v.w};
    const float s = scale[row];
    uint32_t y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int w = static_cast<int>(in[j]);
        y[2 * j] = pg_even_pair(static_cast<float>(w << 24 >> 24) * s, static_cast<float>(w << 16 >> 24) * s);
        y[2 * j + 1] = pg_even_pair(static_cast<float>(w << 8 >> 24) * s, static_cast<float>(w >> 24) * s);
    }
    uint4* o = reinterpret_cast<uint4*>(out + (static_cast<int64_t>(tile) * K + at * 16 + i % 16) * 16);
    o[0] = make_uint4(y[0], y[1], y[2], y[3]), o[1] = make_uint4(y[4], y[5], y[6], y[7]);
}

// out [M, H] = mean over the 4 streams of sigmoid(lora up^T) rn
template <int I>
__global__ void __launch_bounds__(kHpWaves * 32) hp_mix_kernel(const uint16_t* __restrict__ lora, const uint16_t* __restrict__ up, const uint16_t* __restrict__ rn,
                                                               uint16_t* __restrict__ out, int M, int H, int L, int across, int64_t stride) {
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32), lane = threadIdx.x % 32, l16 = lane & 15, hi = lane >> 4;
    const int m0 = (blockIdx.x / across * 2 + wave / 2) * I * 16, h0 = (blockIdx.x % across * 2 + wave % 2) * 16;
    if (m0 >= M || h0 >= H) return;
    int xt[I], wt[4];
#pragma unroll
    for (int i = 0; i < I; ++i) xt[i] = (m0 + 16 * i < M ? i : 0) * 16 * L;
#pragma unroll
    for (int s = 0; s < 4; ++s) wt[s] = s * H * L;
    wm_f8 acc[I][4];
    hp_multiply<I, 4>(lora + static_cast<int64_t>(m0) * L, up + static_cast<int64_t>(h0) * L, xt, wt, L, l16, acc);
#pragma unroll
    for (int i = 0; i < I; ++i) {
        const int row = m0 + 16 * i;
        if (row >= M) break;
        const uint16_t* mine = rn + (row + l16 < M ? row + l16 : M - 1) * stride + h0;
        wm_f8 y = kWmZero;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const wm_u8 v = __builtin_bit_cast(wm_u8, wm_load_bf16(mine + s * H));
#pragma unroll
            for (int r = 0; r < 8; ++r)
                y[r] = __builtin_fmaf(pg_sigmoid(acc[i][s][r]), __uint_as_float(hi ? v[r] & 0xFFFF0000u : v[r] << 16), y[r]);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) y[r] *= .25f;
        const uint4 z = pg_half(wm_column(y, hi), hi);
        if (row + l16 < M) *reinterpret_cast<uint4*>(out + static_cast<int64_t>(row + l16) * H + h0 + 8 * hi) = z;
    }
}

struct HcPrompt {
    static const uint16_t* at(const tvm::ffi::TensorView& t) { return static_cast<const uint16_t*>(t.data_ptr()); }
    static uint16_t* to(const tvm::ffi::TensorView& t) { return static_cast<uint16_t*>(t.data_ptr()); }

    static bool bf16(const tvm::ffi::TensorView& t) { return t.dtype().code == kDLBfloat && t.dtype().bits == 16 && t.dtype().lanes == 1; }

    static void weight(tvm::ffi::TensorView q, tvm::ffi::TensorView scale, tvm::ffi::TensorView out) {
        using namespace host;
        RuntimeCheck(q.ndim() == 2 && out.ndim() == 2 && bf16(out), "hc prompt: an int8 weight, packed as bfloat16");
        const int64_t n = q.shape()[0], k = q.shape()[1];
        auto device = SymbolicDevice{};
        auto S = SymbolicSize{"row stride"};
        TensorMatcher({n, k}).with_strides({S, 1}).with_dtype<int8_t>().with_device<kDLCUDA, kDLROCM>(device).verify(q);
        TensorMatcher({n}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(scale);
        TensorMatcher({n, k}).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        RuntimeCheck(n % 16 == 0 && k % 16 == 0 && S.unwrap() % 16 == 0, "hc prompt: whole tiles of 16 x 16");
        LaunchKernel(static_cast<int>((n * k / 16 + kHpWaves * 32 - 1) / (kHpWaves * 32)), kHpWaves * 32, device.unwrap())(
            hp_weight_kernel, static_cast<const int8_t*>(q.data_ptr()), static_cast<const float*>(scale.data_ptr()), to(out), static_cast<int>(n), static_cast<int>(k),
            S.unwrap());
    }

    static void mix(tvm::ffi::TensorView x, tvm::ffi::TensorView up, tvm::ffi::TensorView rn, tvm::ffi::TensorView lora, tvm::ffi::TensorView out) {
        using namespace host;
        RuntimeCheck(bf16(x) && bf16(up) && bf16(rn) && bf16(lora) && bf16(out) && out.ndim() == 2 && lora.ndim() == 2, "hc prompt: bfloat16");
        const int64_t m = out.shape()[0], h = out.shape()[1], l = lora.shape()[1];
        auto device = SymbolicDevice{};
        auto X = SymbolicSize{"x row stride"};
        auto R = SymbolicSize{"streams row stride"};
        TensorMatcher({m, l}).with_strides({X, 1}).with_device<kDLCUDA, kDLROCM>(device).verify(x);
        TensorMatcher({m, 4 * h}).with_strides({R, 1}).with_device<kDLCUDA, kDLROCM>(device).verify(rn);
        TensorMatcher({4 * h, l}).with_device<kDLCUDA, kDLROCM>(device).verify(up);
        TensorMatcher({(m + 15) / 16 * 16, l}).with_device<kDLCUDA, kDLROCM>(device).verify(lora);
        TensorMatcher({m, h}).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        RuntimeCheck(h % 32 == 0 && l % 16 == 0 && X.unwrap() % 8 == 0 && R.unwrap() % 8 == 0, "hc prompt: whole tiles");
        const int across = static_cast<int>(h) / 32, M = static_cast<int>(m), H = static_cast<int>(h), L = static_cast<int>(l);
        LaunchKernel(((M + 15) / 16 * 16 * (L / 8) + kHpWaves * 32 - 1) / (kHpWaves * 32), kHpWaves * 32, device.unwrap())(hp_silu_kernel, at(x), to(lora), M, L,
                                                                                                                         X.unwrap());
        LaunchKernel((M + 127) / 128 * across, kHpWaves * 32, device.unwrap())(hp_mix_kernel<4>, at(lora), at(up), at(rn), to(out), M, H, L, across, R.unwrap());
    }
};

}  // namespace
