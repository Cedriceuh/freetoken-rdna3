#include "expert_dma.cuh"
#include "mistral5_experts.cuh"

// A decode step's routed MXFP4 experts in one launch (kernel/mistral5_expert_step.py): the latent's MXFP8 round trip, both
// projections of every route, the activation between them and the weighted sum of a token's routes. A program waits for
// the ones it reads by a counter in VRAM, and a route whose expert is still crossing PCIe for its own row only: the
// others compute meanwhile. The programs start in order, so a waiting one never keeps out what it waits for.
namespace {

constexpr int kStepThreads = 128, kStepLatent = 768, kStepRoutes = 10, kStepFlags = kStepRoutes + 2;

typedef uint32_t step_u32v __attribute__((ext_vector_type(16)));
typedef _Float16 step_half2 __attribute__((ext_vector_type(2)));

struct StepArgs {
    const void* x;  // [rows, latent] fp32, or bf16
    int64_t stride_x;
    const uint8_t *w1, *s1, *w2, *s2;
    const int32_t* slots;  // [rows, routes]
    const float* weights;
    uint16_t* xq;   // [rows, latent] fp16
    uint16_t* act;  // [rows * routes, inner] fp16
    uint16_t* y;    // [rows * routes, latent] bf16
    uint16_t* out;
    int32_t* ready;  // [rows, 2 + routes] programs done: the round trip, the second projections, each route's first one
    uint64_t* arrived;  // DmaMail::arrived, brought into VRAM by one program
    const DmaMail* mail;
    const uint64_t* counter;
    const int32_t* filled;  // the slots this step fills, in the order they arrive
    const int64_t* num;
    int rows, inner;
    float clamp;
    bool fp32;
};

__device__ __forceinline__ void step_done(int32_t* flag) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) __hip_atomic_fetch_add(flag, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

template <typename T>
__device__ __forceinline__ void step_until(const T* flag, T target) {
    while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) __builtin_amdgcn_s_sleep(1);
}

__device__ __forceinline__ void step_acquire() {  // after step_until by the first thread
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    __builtin_amdgcn_s_dcache_inv();
}

// The MXFP8 scale of a block's largest magnitude (kernel/triton/mistral_mxfp4.py) and a value rounded with it.
__device__ __forceinline__ uint32_t step_code(float top) {
    const uint32_t bits = __float_as_uint(top * (1.0f / 448.0f)), exponent = bits >> 23, mantissa = bits & 0x7FFFFFu;
    return exponent + (mantissa != 0 && (exponent != 0 || mantissa > 0x400000u));
}

__device__ __forceinline__ uint32_t step_fp8(float v, uint32_t code) {  // -> fp16 bits
    if (code == 0) return 0u;
    const float scale = __uint_as_float(code << 23), inverse = __uint_as_float((254u - code) << 23);
    const float q = fminf(fabsf(v) * inverse, 448.f);
    const uint32_t b = __float_as_uint(q);
    const float normal = __uint_as_float((b + 524287u + ((b >> 20) & 1u)) & 0xFFF00000u), small = (q + 24576.f) - 24576.f;
    const _Float16 h = static_cast<_Float16>(copysignf((q >= 0.015625f ? normal : small) * scale, v));
    return static_cast<uint32_t>(__builtin_bit_cast(uint16_t, h));
}

// One weight row by one activation row, LINES times 32 inputs read at once.
template <int LINES>
__device__ __forceinline__ float step_dot(const uint8_t* w, const uint8_t* s, const uint16_t* a, int k_in) {
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    for (int k = 0; k < k_in; k += 32 * LINES) {
        uint4 line[LINES];
        uint32_t code[LINES / 2];
#pragma unroll
        for (int l = 0; l < LINES; l += 2) {
            if (k + 32 * l >= k_in) break;
            const uint4* p = reinterpret_cast<const uint4*>(w + k / 2);
            line[l] = p[l], line[l + 1] = p[l + 1];
            code[l / 2] = *reinterpret_cast<const uint16_t*>(s + k / 32 + l);
        }
#pragma unroll
        for (int l = 0; l < LINES; ++l) {
            if (l % 2 == 0 && k + 32 * l >= k_in) break;
            step_u32v x;
            asm volatile("s_load_b512 %0, %1, %2\n s_waitcnt lgkmcnt(0)" : "=&s"(x) : "s"(a), "s"((k + 32 * l) * 2));
            uint32_t words[16];
            expert_unpack(line[l], (code[l / 2] >> (8 * (l % 2))) & 0xFFu, words);
#pragma unroll
            for (int i = 0; i < 16; ++i)
                acc[i % 8] = __builtin_amdgcn_fdot2(__builtin_bit_cast(step_half2, words[i]),
                                                    __builtin_bit_cast(step_half2, static_cast<uint32_t>(x[i])), acc[i % 8], false);
        }
    }
    return (((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))) * (1.0f / (1 << kExpertBias));
}

// The clamped squared relu of a sum and its MXFP8 round trip, a thread a column: a wave holds a block of 32.
__device__ __forceinline__ uint32_t step_activation(float v, float clamp) {
    const float u = fminf(fmaxf(expert_round_bf16(v), 0.f) / clamp, 3.6f), s = u * u;  // tanh as in expert_activation
    const float t = u * (945.f + s * (105.f + s)) * __builtin_amdgcn_rcpf(945.f + s * (420.f + s * 15.f));
    const float r = expert_round_bf16(clamp * fminf(t, 1.f)), x = expert_round_bf16(r * r);
    float top = fmaxf(x, __builtin_amdgcn_update_dpp(x, x, 0x128, 0xF, 0xF, true));  // row_ror:8
    top = fmaxf(top, __builtin_amdgcn_update_dpp(top, top, 0x124, 0xF, 0xF, true));
    top = fmaxf(top, __builtin_amdgcn_update_dpp(top, top, 0x122, 0xF, 0xF, true));
    top = fmaxf(top, __builtin_amdgcn_update_dpp(top, top, 0x121, 0xF, 0xF, true));
    const uint32_t other = __builtin_amdgcn_permlanex16(__float_as_uint(top), __float_as_uint(top), 0u, 0u, true, false);
    return step_fp8(x, step_code(fmaxf(top, __uint_as_float(other))));
}

template <int L1, int L2>
__global__ void __launch_bounds__(kStepThreads) expert_step_kernel(StepArgs c) {
    const int me = threadIdx.x, tiles1 = (c.inner + kStepThreads - 1) / kStepThreads, tiles2 = kStepLatent / kStepThreads;
    const int routes = c.rows * kStepRoutes;
    int p = blockIdx.x;
    if (p == 0) {  // the one program that reads the host's count
        const int64_t n = *c.num;
        if (me != 0 || n <= 0) return;
        const uint64_t want = c.counter[1];
        const int64_t t0 = static_cast<int64_t>(wall_clock64());
        for (uint64_t got = 0, seen = 0; got < want;) {
            got = __hip_atomic_load(&c.mail->arrived, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            if (got != seen) __hip_atomic_store(c.arrived, got, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            seen = got;
            if (got < want) __builtin_amdgcn_s_sleep(1);
            if (static_cast<int64_t>(wall_clock64()) - t0 > 3000000000ll) __builtin_trap();  // 30 s: the host thread is gone
        }
        return;
    }
    p -= 1;
    if (p < c.rows) {
        if (me < kStepLatent / 32) {
            float v[32];
            if (c.fp32) {
                const float4* from = reinterpret_cast<const float4*>(static_cast<const float*>(c.x) + p * c.stride_x + me * 32);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 f = from[i];
                    v[4 * i] = f.x, v[4 * i + 1] = f.y, v[4 * i + 2] = f.z, v[4 * i + 3] = f.w;
                }
            } else {
                const uint2* from = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(c.x) + p * c.stride_x + me * 32);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint2 f = from[i];
                    v[4 * i] = __uint_as_float(f.x << 16), v[4 * i + 1] = __uint_as_float(f.x & 0xFFFF0000u);
                    v[4 * i + 2] = __uint_as_float(f.y << 16), v[4 * i + 3] = __uint_as_float(f.y & 0xFFFF0000u);
                }
            }
            float top = 0.f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                v[i] = expert_round_bf16(v[i]);
                top = fmaxf(top, fabsf(v[i]));
            }
            const uint32_t code = step_code(top);
            uint32_t* to = reinterpret_cast<uint32_t*>(c.xq + p * kStepLatent + me * 32);
#pragma unroll
            for (int i = 0; i < 16; ++i) to[i] = step_fp8(v[2 * i], code) | step_fp8(v[2 * i + 1], code) << 16;
        }
        step_done(c.ready + p * kStepFlags);
        return;
    }
    p -= c.rows;
    if (p < routes * tiles1) {
        const int r = p / tiles1, t = r / kStepRoutes, row = (p - r * tiles1) * kStepThreads + me;
        const int64_t slot = c.slots[r];
        if (me == 0) {
            const int64_t n = *c.num;
            for (int64_t m = 0; m < n; ++m)
                if (c.filled[m] == slot) {
                    step_until(c.arrived, c.counter[1] - static_cast<uint64_t>(n - m - 1));
                    break;
                }
            step_until(c.ready + t * kStepFlags, 1);
        }
        step_acquire();
        if (row < c.inner) {
            const int64_t at = slot * c.inner + row;
            const float v = step_dot<L1>(c.w1 + at * (kStepLatent / 2), c.s1 + at * (kStepLatent / 32), c.xq + t * kStepLatent, kStepLatent);
            c.act[static_cast<int64_t>(r) * c.inner + row] = static_cast<uint16_t>(step_activation(v, c.clamp));
        }
        step_done(c.ready + t * kStepFlags + 2 + (r - t * kStepRoutes));
        return;
    }
    p -= routes * tiles1;
    if (p < routes * tiles2) {
        const int r = p / tiles2, t = r / kStepRoutes, row = (p - r * tiles2) * kStepThreads + me;
        if (me == 0) step_until(c.ready + t * kStepFlags + 2 + (r - t * kStepRoutes), tiles1);
        step_acquire();
        const int64_t at = static_cast<int64_t>(c.slots[r]) * kStepLatent + row;
        const float v = step_dot<L2>(c.w2 + at * (c.inner / 2), c.s2 + at * (c.inner / 32), c.act + static_cast<int64_t>(r) * c.inner, c.inner);
        c.y[r * kStepLatent + row] = expert_bf16(v);
        step_done(c.ready + t * kStepFlags + 1);
        return;
    }
    p -= routes * tiles2;
    if (me == 0) {
        step_until(c.ready + p * kStepFlags + 1, kStepRoutes * tiles2);
#pragma unroll
        for (int i = 0; i < kStepFlags; ++i) c.ready[p * kStepFlags + i] = 0;  // all of the token's programs are past it
    }
    step_acquire();
    constexpr int kPairs = kStepLatent / kStepThreads / 2;
    uint32_t v[kStepRoutes][kPairs];
#pragma unroll
    for (int r = 0; r < kStepRoutes; ++r)
#pragma unroll
        for (int i = 0; i < kPairs; ++i)
            v[r][i] = reinterpret_cast<const uint32_t*>(c.y + (p * kStepRoutes + r) * kStepLatent)[me * kPairs + i];
    float acc[2 * kPairs] = {};
#pragma unroll
    for (int r = 0; r < kStepRoutes; ++r) {
        const float weight = c.weights[p * kStepRoutes + r];
#pragma unroll
        for (int i = 0; i < kPairs; ++i) {
            acc[2 * i] = fmaf(__uint_as_float(v[r][i] << 16), weight, acc[2 * i]);
            acc[2 * i + 1] = fmaf(__uint_as_float(v[r][i] & 0xFFFF0000u), weight, acc[2 * i + 1]);
        }
    }
#pragma unroll
    for (int i = 0; i < kPairs; ++i)
        reinterpret_cast<uint32_t*>(c.out + p * kStepLatent)[me * kPairs + i] =
            expert_bf16(acc[2 * i]) | static_cast<uint32_t>(expert_bf16(acc[2 * i + 1])) << 16;
}

struct ExpertStep {
    static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView w1, tvm::ffi::TensorView s1, tvm::ffi::TensorView w2,
                    tvm::ffi::TensorView s2, tvm::ffi::TensorView slots, tvm::ffi::TensorView weights, tvm::ffi::TensorView xq,
                    tvm::ffi::TensorView act, tvm::ffi::TensorView y, tvm::ffi::TensorView out, tvm::ffi::TensorView ready,
                    tvm::ffi::TensorView arrived, int64_t mail, tvm::ffi::TensorView counter, tvm::ffi::TensorView filled,
                    tvm::ffi::TensorView num, float clamp) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto T = SymbolicSize{"rows"};
        auto S = SymbolicSize{"slots"};
        auto I = SymbolicSize{"inner"};
        auto L = SymbolicSize{"latent"};
        auto L2 = SymbolicSize{"latent bytes"};
        auto LS = SymbolicSize{"latent scales"};
        auto I2 = SymbolicSize{"inner bytes"};
        auto IS = SymbolicSize{"inner scales"};
        auto R = SymbolicSize{"routes a row"};
        auto N = SymbolicSize{"all routes"};
        auto xs = SymbolicSize{"x stride"};
        auto xd = SymbolicDType{};
        auto half = SymbolicDType{};
        auto brain = SymbolicDType{};
        TensorMatcher({T, L}).with_strides({xs, 1}).with_dtype(xd).with_device<kDLCUDA, kDLROCM>(device).verify(x);
        TensorMatcher({S, I, L2}).with_dtype<uint8_t>().with_device<kDLCUDA, kDLROCM>(device).verify(w1);
        TensorMatcher({S, I, LS}).with_dtype<uint8_t>().with_device<kDLCUDA, kDLROCM>(device).verify(s1);
        TensorMatcher({S, L, I2}).with_dtype<uint8_t>().with_device<kDLCUDA, kDLROCM>(device).verify(w2);
        TensorMatcher({S, L, IS}).with_dtype<uint8_t>().with_device<kDLCUDA, kDLROCM>(device).verify(s2);
        TensorMatcher({T, R}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(slots);
        TensorMatcher({T, R}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(weights);
        TensorMatcher({T, L}).with_dtype(half).with_device<kDLCUDA, kDLROCM>(device).verify(xq);
        TensorMatcher({N, I}).with_dtype(half).with_device<kDLCUDA, kDLROCM>(device).verify(act);
        TensorMatcher({N, L}).with_dtype(brain).with_device<kDLCUDA, kDLROCM>(device).verify(y);
        TensorMatcher({T, L}).with_dtype(brain).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        const int64_t t = T.unwrap(), inner = I.unwrap();
        RuntimeCheck(L.unwrap() == kStepLatent && L2.unwrap() * 2 == kStepLatent && LS.unwrap() * 32 == kStepLatent &&
                         I2.unwrap() * 2 == inner && IS.unwrap() * 32 == inner && inner % 64 == 0 && R.unwrap() == kStepRoutes &&
                         N.unwrap() == t * kStepRoutes && ready.shape()[0] >= t * kStepFlags,
                     "expert step: sizes");
        const bool fp32 = xd.unwrap().code == kDLFloat && xd.unwrap().bits == 32;
        RuntimeCheck(fp32 || (xd.unwrap().code == kDLBfloat && xd.unwrap().bits == 16), "expert step: fp32 or bf16 latents");
        StepArgs c;
        c.x = x.data_ptr(), c.stride_x = xs.unwrap(), c.fp32 = fp32;
        c.w1 = static_cast<const uint8_t*>(w1.data_ptr()), c.s1 = static_cast<const uint8_t*>(s1.data_ptr());
        c.w2 = static_cast<const uint8_t*>(w2.data_ptr()), c.s2 = static_cast<const uint8_t*>(s2.data_ptr());
        c.slots = static_cast<const int32_t*>(slots.data_ptr()), c.weights = static_cast<const float*>(weights.data_ptr());
        c.xq = static_cast<uint16_t*>(xq.data_ptr()), c.act = static_cast<uint16_t*>(act.data_ptr());
        c.y = static_cast<uint16_t*>(y.data_ptr()), c.out = static_cast<uint16_t*>(out.data_ptr());
        c.ready = static_cast<int32_t*>(ready.data_ptr()), c.arrived = static_cast<uint64_t*>(arrived.data_ptr());
        c.mail = reinterpret_cast<const DmaMail*>(mail), c.counter = static_cast<const uint64_t*>(counter.data_ptr());
        c.filled = static_cast<const int32_t*>(filled.data_ptr()), c.num = static_cast<const int64_t*>(num.data_ptr());
        c.rows = static_cast<int>(t), c.inner = static_cast<int>(inner), c.clamp = clamp;
        const int tiles = (c.inner + kStepThreads - 1) / kStepThreads + kStepLatent / kStepThreads;
        LaunchKernel(1 + 2 * c.rows + c.rows * kStepRoutes * tiles, kStepThreads, device.unwrap())(expert_step_kernel<STEP_L1, STEP_L2>, c);
    }
};

}  // namespace
