#include <freetoken/utils.cuh>

#include <cstdint>

// What the sparse attention kernels share (qsa_prefill.cuh, qsa_step.cuh): gfx11's v_dot2 over bf16 pairs, a sum across
// the 32 lanes of a wave, bf16 rounding and the output gate.
namespace {

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define FT_QP_GFX11 1
#else
#define FT_QP_GFX11 0
#endif

constexpr int kQpHeads = 8;
constexpr int kQpDim = 256;

__device__ __forceinline__ float qp_dot2(uint32_t a, uint32_t b, float c) {
#if FT_QP_GFX11
    typedef __bf16 pair __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(pair, a), __builtin_bit_cast(pair, b), c, false);
#else
    return c;  // host pass; run() refuses other GPUs
#endif
}

// the value of the lane whose number differs in bit D
template <int D>
__device__ __forceinline__ float qp_across(float v) {
#if FT_QP_GFX11
    if constexpr (D == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
    } else {
        return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + D, 0xF, 0xF, false));
    }
#else
    return v;
#endif
}

__device__ __forceinline__ uint32_t qp_readlane(uint32_t v, int lane) {
#if FT_QP_GFX11
    return __builtin_amdgcn_readlane(v, lane);
#else
    return v;
#endif
}

__device__ __forceinline__ uint32_t qp_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
#if FT_QP_GFX11
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    return lo;
#endif
}

// x[i] summed over the 32 lanes, for i < 32: lane i returns the sum of x[i]
template <int D>
__device__ __forceinline__ void qp_fold(float* x, int lane) {
    const bool up = (lane & D) != 0;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        const float a = x[i], b = x[i + D];
        x[i] = (up ? b : a) + qp_across<D>(up ? a : b);
    }
}

__device__ __forceinline__ float qp_sum32(float* x, int lane) {
    qp_fold<16>(x, lane);
    qp_fold<8>(x, lane);
    qp_fold<4>(x, lane);
    qp_fold<2>(x, lane);
    qp_fold<1>(x, lane);
    return x[0];
}

// fp32 -> bf16 bits, to nearest even (finite values)
__device__ __forceinline__ uint32_t qp_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ float qp_exp2(float x) {
#if FT_QP_GFX11
    return __builtin_amdgcn_exp2f(x);
#else
    return x;
#endif
}

// kernel/triton/attn_gate.py's arithmetic: the output and the gate's sigmoid rounded to bf16, then their product
__device__ __forceinline__ uint32_t qp_gated(float o, uint32_t gate_bits) {
    const float s = 1.0f / (1.0f + qp_exp2(__uint_as_float(gate_bits) * -1.44269502162933349609375f));
    return qp_bf16(__uint_as_float(qp_bf16(o) << 16) * __uint_as_float(qp_bf16(s) << 16));
}

}  // namespace
