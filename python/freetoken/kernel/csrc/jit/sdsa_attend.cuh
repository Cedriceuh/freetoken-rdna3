#pragma once

#include <freetoken/tensor.h>
#include <freetoken/utils.cuh>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

// A prompt chunk's sparse attention over fp8_ds_mla K/V rows (kernel/sdsa_attend.py): one wave a query row, all its heads,
// 64 selected keys at a time, a softmax whose maximum moves. E4M3 codes become fp16 with three integer operations a pair
// (the exponents are 2^8 apart), and fp16 dot2 are issued two at a time (VOPD). The scores: a thread takes two keys, the
// query is read by scalar loads. The values: a thread takes four dimensions of each half, the weights go to scalars.
namespace {

constexpr int kAttendThreads = 32, kAttendDim = 256, kAttendTile = 64;

typedef uint32_t attend_u32x32 __attribute__((ext_vector_type(32)));
typedef uint32_t attend_u32x16 __attribute__((ext_vector_type(16)));
typedef uint32_t attend_u32x4 __attribute__((ext_vector_type(4)));
typedef float attend_f32x32 __attribute__((ext_vector_type(32)));
typedef float attend_f32x16 __attribute__((ext_vector_type(16)));
typedef float attend_f32x8 __attribute__((ext_vector_type(8)));
typedef const __attribute__((address_space(4))) int32_t* attend_ints;

// 32 dimensions of n heads (from head m on) by a thread's two keys: words in v[8:39], sums in v[40:63], queries in s[16:95]
#define ATTEND_SCORES                                                                                          \
    ".set g, 0\n .rept %c[n]\n s_load_b512 s[16+16*g:31+16*g], %[a], 512*(%c[m]+g)\n .set g, g+1\n .endr\n"      \
    "s_waitcnt lgkmcnt(0)\n .set j, 0\n .rept 8\n .set h, 0\n .rept 2\n .set g, 0\n .rept %c[n]\n"             \
    "v_dual_dot2acc_f32_f16 v[40+2*(%c[m]+g)], s[16+16*g+j+h], v[8+j+h] :: "                                   \
    "v_dual_dot2acc_f32_f16 v[41+2*(%c[m]+g)], s[16+16*g+j+1-h], v[24+j+1-h]\n"                                \
    ".set g, g+1\n .endr\n .set h, h+1\n .endr\n .set j, j+2\n .endr\n"

// four dimensions of two values (v[8:11]) by the n heads' weights (s[32:47]): sums in v[64:135], eight a head
#define ATTEND_VALUES                                                                                          \
    ".set t, 0\n .rept 2\n .set h, 0\n .rept %c[n]\n"                                                         \
    "v_dual_dot2acc_f32_f16 v[64+8*h+%c[b]+t], s[32+h], v[8+t] :: "                                            \
    "v_dual_dot2acc_f32_f16 v[65+8*h+%c[b]+t], s[32+h], v[9+t]\n"                                              \
    ".set h, h+1\n .endr\n .set t, t+2\n .endr\n"

template <int N, int FIRST>
__device__ __forceinline__ void attend_scores(const uint16_t* q, attend_u32x32 w, attend_f32x16& s0, attend_f32x8& s1) {
    asm volatile(ATTEND_SCORES
                 : "+{v[40:55]}"(s0), "+{v[56:63]}"(s1)
                 : "{v[8:39]}"(w), [a] "s"(q), [n] "i"(N), [m] "i"(FIRST)
                 : "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31",
                   "s32", "s33", "s34", "s35", "s36", "s37", "s38", "s39", "s40", "s41", "s42", "s43", "s44", "s45", "s46", "s47",
                   "s48", "s49", "s50", "s51", "s52", "s53", "s54", "s55", "s56", "s57", "s58", "s59", "s60", "s61", "s62", "s63",
                   "s64", "s65", "s66", "s67", "s68", "s69", "s70", "s71", "s72", "s73", "s74", "s75", "s76", "s77", "s78", "s79",
                   "s80", "s81", "s82", "s83", "s84", "s85", "s86", "s87", "s88", "s89", "s90", "s91", "s92", "s93", "s94", "s95");
}

template <int M, int FIRST = 0>
__device__ __forceinline__ void attend_all_scores(const uint16_t* q, attend_u32x32 w, attend_f32x16& s0, attend_f32x8& s1) {
    if constexpr (FIRST < M) {
        constexpr int left = M - FIRST, n = left == 5 || left == 9 || left == 10 ? 5 : left < 4 ? left : 4;
        attend_scores<n, FIRST>(q, w, s0, s1);
        attend_all_scores<M, FIRST + n>(q, w, s0, s1);
    }
}

// two E4M3 codes in the low bytes of the halves to fp16 of the value / 2^8
__device__ __forceinline__ uint32_t attend_fp16(uint32_t x) { return (x + (x & 0x00800080u)) << 7; }

__device__ __forceinline__ uint32_t attend_bf16(float x) {  // round to nearest, ties to even
    const uint32_t u = __float_as_uint(x);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ uint32_t attend_pair(float a, float b) {
    const _Float16 x = static_cast<_Float16>(a), y = static_cast<_Float16>(b);
    return static_cast<uint32_t>(__builtin_bit_cast(uint16_t, x)) | static_cast<uint32_t>(__builtin_bit_cast(uint16_t, y)) << 16;
}

template <class F>
__device__ __forceinline__ float attend_reduce(float x, F f) {
    x = f(x, __builtin_amdgcn_update_dpp(x, x, 0x128, 0xF, 0xF, true));  // row_ror:8
    x = f(x, __builtin_amdgcn_update_dpp(x, x, 0x124, 0xF, 0xF, true));
    x = f(x, __builtin_amdgcn_update_dpp(x, x, 0x122, 0xF, 0xF, true));
    x = f(x, __builtin_amdgcn_update_dpp(x, x, 0x121, 0xF, 0xF, true));
    const uint32_t u = __float_as_uint(x);
    return f(x, __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0u, 0u, true, false)));
}

template <int M, int PAGE>
__global__ void __launch_bounds__(kAttendThreads) sdsa_attend_kernel(
    const uint16_t* q, const uint8_t* k_codes, const uint8_t* v_codes, const float* k_scale, const float* v_scale,
    const int32_t* indices, const int32_t* table, const int32_t* requests, const int32_t* limits, uint16_t* out, int topk,
    int pages, int blocks) {
    static_assert(M >= 1 && M <= 9);
    const int64_t row = blockIdx.x;
    const int lane = threadIdx.x, request = ((attend_ints)requests)[row];
    const int bound = ((attend_ints)limits)[request], limit = bound < pages * PAGE ? bound : pages * PAGE;
    const int32_t *map = table + static_cast<int64_t>(request) * pages, *ids = indices + row * topk;
    const uint16_t* queries = q + row * M * kAttendDim;
    attend_f32x32 a0 = 0.f, a1 = 0.f;  // the heads' weighted values: 8 a head, dimensions 4 * lane + t of each half
    attend_f32x8 a2 = 0.f;
    float top[M], norm[M];
#pragma unroll
    for (int m = 0; m < M; ++m) top[m] = -1e20f, norm[m] = 0.f;
    for (int tile = 0; tile < topk; tile += kAttendTile) {
        const int2 token = *reinterpret_cast<const int2*>(ids + tile + 2 * lane);
        const int at[2] = {token.x, token.y};
        int slot[2];
        bool ok[2];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            ok[c] = at[c] >= 0 && at[c] < limit;
            const int safe = ok[c] ? at[c] : 0, page = map[safe / PAGE];
            ok[c] = ok[c] && page >= 0 && page < blocks;
            slot[c] = ok[c] ? page * PAGE + safe % PAGE : 0;
        }
        float z[M][2];
#pragma unroll
        for (int m = 0; m < M; ++m) z[m][0] = z[m][1] = 0.f;
        const uint8_t* keys[2] = {k_codes + static_cast<int64_t>(slot[0]) * kAttendDim, k_codes + static_cast<int64_t>(slot[1]) * kAttendDim};
        const float2 ks[2] = {*reinterpret_cast<const float2*>(k_scale + static_cast<int64_t>(slot[0]) * 2),
                              *reinterpret_cast<const float2*>(k_scale + static_cast<int64_t>(slot[1]) * 2)};
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            attend_f32x16 s0 = 0.f;
            attend_f32x8 s1 = 0.f;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int first = g * 128 + b * 32;
                attend_u32x32 w;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const uint4* p = reinterpret_cast<const uint4*>(keys[c] + first);
                    const uint4 x = p[0], y = p[1];
                    const uint32_t codes[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        w[16 * c + 2 * i] = attend_fp16(codes[i] & 0x00FF00FFu);
                        w[16 * c + 2 * i + 1] = attend_fp16((codes[i] >> 8) & 0x00FF00FFu);
                    }
                }
                attend_all_scores<M>(queries + first, w, s0, s1);
            }
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    z[m][c] = fmaf(m < 8 ? s0[2 * m % 16 + c] : s1[2 * m % 16 + c], g ? ks[c].y : ks[c].x, z[m][c]);
        }
        constexpr float to_log2 = 256.f * 1.4426950408889634f / 16.f;  // the codes' 2^8, log2(e), 1 / sqrt(256)
        float best[M];
        bool moves = false;
#pragma unroll
        for (int m = 0; m < M; ++m) {
#pragma unroll
            for (int c = 0; c < 2; ++c) z[m][c] = ok[c] ? z[m][c] * to_log2 : -1e20f;
            best[m] = fmaxf(top[m], attend_reduce(fmaxf(z[m][0], z[m][1]), [](float a, float b) { return fmaxf(a, b); }));
            moves |= best[m] > top[m];
        }
        if (__builtin_amdgcn_readfirstlane(moves)) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float fade = __builtin_amdgcn_exp2f(top[m] - best[m]);
                norm[m] *= fade;
                top[m] = best[m];
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (m < 4) a0[(8 * m + t) % 32] *= fade;
                    else if (m < 8) a1[(8 * m + t) % 32] *= fade;
                    else a2[(8 * m + t) % 8] *= fade;
                }
            }
        }
        const float2 vs[2] = {*reinterpret_cast<const float2*>(v_scale + static_cast<int64_t>(slot[0]) * 2),
                              *reinterpret_cast<const float2*>(v_scale + static_cast<int64_t>(slot[1]) * 2)};
        uint32_t weights[2][M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float p0 = __builtin_amdgcn_exp2f(z[m][0] - top[m]), p1 = __builtin_amdgcn_exp2f(z[m][1] - top[m]);
            norm[m] += p0 + p1;
            weights[0][m] = attend_pair(p0 * (vs[0].x * 4096.f), p1 * (vs[1].x * 4096.f));
            weights[1][m] = attend_pair(p0 * (vs[0].y * 4096.f), p1 * (vs[1].y * 4096.f));
        }
        for (int l0 = 0; l0 < 32; l0 += 4) {
            uint32_t codes[4][2][2];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int64_t at_row = static_cast<int64_t>(static_cast<int>(__builtin_amdgcn_readlane(slot[c], l0 + i)));
                    const uint32_t* v = reinterpret_cast<const uint32_t*>(v_codes + at_row * kAttendDim) + lane;
                    codes[i][0][c] = v[0], codes[i][1][c] = v[32];
                }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    attend_u32x16 s = 0u;
#pragma unroll
                    for (int m = 0; m < M; ++m) s[m] = __builtin_amdgcn_readlane(weights[g][m], l0 + i);
                    attend_u32x4 w;
#pragma unroll
                    for (int t = 0; t < 4; ++t)
                        w[t] = attend_fp16(__builtin_amdgcn_perm(codes[i][g][1], codes[i][g][0], 0x0C040C00u + 0x00010001u * t));
                    asm volatile(ATTEND_VALUES
                                 : "+{v[64:95]}"(a0), "+{v[96:127]}"(a1), "+{v[128:135]}"(a2)
                                 : "{s[32:47]}"(s), "{v[8:11]}"(w), [n] "i"(M), [b] "i"(4 * g));
                }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float total = attend_reduce(norm[m], [](float a, float b) { return a + b; });
        const float scale = total > 0.f ? (256.f / 4096.f) / total : 0.f;
        uint32_t* to = reinterpret_cast<uint32_t*>(out + (row * M + m) * kAttendDim) + 2 * lane;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            float x[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int i = 8 * m + 4 * g + t;
                x[t] = (m < 4 ? a0[i % 32] : m < 8 ? a1[i % 32] : a2[i % 8]) * scale;
            }
            *reinterpret_cast<uint2*>(to + 64 * g) = make_uint2(attend_bf16(x[0]) | attend_bf16(x[1]) << 16, attend_bf16(x[2]) | attend_bf16(x[3]) << 16);
        }
    }
}

struct SdsaAttend {
    static void run(tvm::ffi::TensorView q, tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView k_scale,
                    tvm::ffi::TensorView v_scale, tvm::ffi::TensorView indices, tvm::ffi::TensorView table,
                    tvm::ffi::TensorView requests, tvm::ffi::TensorView limits, tvm::ffi::TensorView out) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto T = SymbolicSize{"rows"};
        auto H = SymbolicSize{"heads"};
        auto D = SymbolicSize{"head dim"};
        auto S = SymbolicSize{"slots"};
        auto Two = SymbolicSize{"scales"};
        auto K = SymbolicSize{"selected keys"};
        auto R = SymbolicSize{"requests"};
        auto W = SymbolicSize{"pages a request"};
        auto qd = SymbolicDType{};
        auto od = SymbolicDType{};
        TensorMatcher({T, H, D}).with_dtype(qd).with_device<kDLCUDA, kDLROCM>(device).verify(q);
        TensorMatcher({S, D}).with_dtype<uint8_t>().with_device<kDLCUDA, kDLROCM>(device).verify(k);
        TensorMatcher({S, D}).with_dtype<uint8_t>().with_device<kDLCUDA, kDLROCM>(device).verify(v);
        TensorMatcher({S, Two}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(k_scale);
        TensorMatcher({S, Two}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(v_scale);
        TensorMatcher({T, K}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(indices);
        TensorMatcher({R, W}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(table);
        TensorMatcher({T}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(requests);
        TensorMatcher({R}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(limits);
        TensorMatcher({T, H, D}).with_dtype(od).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        RuntimeCheck(qd.unwrap().code == kDLFloat && qd.unwrap().bits == 16 && od.unwrap().code == kDLBfloat, "SDSA attention: fp16 to bf16");
        RuntimeCheck(H.unwrap() == SDSA_HEADS && D.unwrap() == kAttendDim && Two.unwrap() == 2 && K.unwrap() % kAttendTile == 0, "SDSA attention: shape");
        const dim3 grid(static_cast<int>(T.unwrap()));
        LaunchKernel(grid, kAttendThreads, device.unwrap())(
            sdsa_attend_kernel<SDSA_HEADS, SDSA_PAGE>, static_cast<const uint16_t*>(q.data_ptr()), static_cast<const uint8_t*>(k.data_ptr()),
            static_cast<const uint8_t*>(v.data_ptr()), static_cast<const float*>(k_scale.data_ptr()),
            static_cast<const float*>(v_scale.data_ptr()), static_cast<const int32_t*>(indices.data_ptr()),
            static_cast<const int32_t*>(table.data_ptr()), static_cast<const int32_t*>(requests.data_ptr()),
            static_cast<const int32_t*>(limits.data_ptr()), static_cast<uint16_t*>(out.data_ptr()), static_cast<int>(K.unwrap()),
            static_cast<int>(W.unwrap()), static_cast<int>(S.unwrap() / SDSA_PAGE));
    }
};

}  // namespace
