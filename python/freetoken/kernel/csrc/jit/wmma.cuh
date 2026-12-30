#pragma once

#include <freetoken/tensor.h>
#include <freetoken/utils.cuh>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

// gfx11's 16 x 16 x 16 matrix instruction from a wave of 32 lanes: D = A B + C, bf16 factors, fp32 sums. Lane l holds row
// l % 16 of A and column l % 16 of B, 16 values each, and D[2 i + l / 16][l % 16] in 8 registers.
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

// the upper halves of two fp32 as a pair of bf16
__device__ __forceinline__ uint32_t wm_pair(float lo, float hi) {
#if FT_WMMA_GFX11
    return __builtin_amdgcn_perm(__float_as_uint(hi), __float_as_uint(lo), 0x07060302u);
#else
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u);
#endif
}

__device__ __forceinline__ wm_s16 wm_load_bf16(const uint16_t* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    const uint4 lo = q[0], hi = q[1];
    const wm_u8 r = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(wm_s16, r);
}

constexpr wm_f8 kWmZero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

__device__ __forceinline__ float wm_other(float x) {  // the lane 16 away
    const uint32_t u = __float_as_uint(x);
    return __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
}

// fp32 to bf16, to nearest, ties up
__device__ __forceinline__ uint16_t wm_near(float x) { return static_cast<uint16_t>((__float_as_uint(x) + 0x8000u) >> 16); }
__device__ __forceinline__ uint32_t wm_near_pair(float lo, float hi) {
    return wm_pair(__uint_as_float(__float_as_uint(lo) + 0x8000u), __uint_as_float(__float_as_uint(hi) + 0x8000u));
}

// a product's rows as they lie in a wave (2 i + lane / 16 of column lane % 16) to the 16 bf16 of that column: a factor B
__device__ __forceinline__ wm_s16 wm_column(const wm_f8& x, int hi) {
    wm_u8 w;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float a = x[i], o = wm_other(a);
        w[i] = hi ? wm_near_pair(o, a) : wm_near_pair(a, o);
    }
    return __builtin_bit_cast(wm_s16, w);
}

__device__ __forceinline__ float wm_expe(float x) { return __builtin_amdgcn_exp2f(x * 1.44269504088896340736f); }

// keeps the compiler from moving loads across it: fewer of them live at once
__device__ __forceinline__ void wm_fence() { asm volatile("" ::: "memory"); }

}  // namespace
