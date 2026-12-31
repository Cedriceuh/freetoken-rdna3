#include <freetoken/tensor.h>
#include <freetoken/utils.cuh>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

// A prompt chunk's routed MXFP4 experts (kernel/mistral5_experts.py), the routes sorted by expert: both projections, the
// activation between them and the weighted sum of a token's routes. A program takes 32 routes of one expert and 512
// output columns, two a thread. What the shape comes from, measured on RDNA3:
// - two fp16 dot2 are issued together (VOPD) only if neither waits for the sums of the instructions just before: the core
//   below keeps 16 sums in flight (60 T op/s alone, 45 with 8), in an order the compiler does not keep by itself, so it is
//   written in assembly;
// - the activations are read by scalar loads, one request a cache line: the number of requests limits the kernel;
// - fp16 rather than bf16: the weights unpack with one table lookup a nibble, the products are the same.
namespace {

constexpr int kExpertThreads = 256, kExpertColumns = 2, kExpertRows = 32;
constexpr int kExpertBias = 12;  // weights * 2^12, so that the small e8m0 scales stay normal in fp16

typedef uint32_t expert_u32v __attribute__((ext_vector_type(32)));
typedef float expert_f32v __attribute__((ext_vector_type(32)));
typedef const __attribute__((address_space(4))) int32_t* expert_ints;

__device__ __forceinline__ uint32_t expert_pick(uint32_t hi, uint32_t lo, uint32_t sel) {
    return __builtin_amdgcn_perm(hi, lo, sel);  // four bytes of hi:lo by index, 0x0C: a zero byte
}

// 32 weights of one e8m0 scale (4 words of E2M1 nibbles, the lower one first) to 16 words of fp16 pairs. The magnitudes
// 0 .5 1 1.5 2 3 4 6 have a zero low byte in fp16: one table lookup a nibble, the scale added to the exponent.
__device__ __forceinline__ void expert_unpack(uint4 packed, uint32_t code, uint32_t* out) {
    const int shift = static_cast<int>(code) - 127 + kExpertBias;
    const uint32_t e = static_cast<uint32_t>(shift);
    const bool tiny = shift < -13;  // under 2^-26: nothing next to the others
    const uint32_t t01 = tiny ? 0u : 0x3E3C3800u + e * 0x04040400u, t23 = tiny ? 0u : 0x46444240u + e * 0x04040404u;
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t w = words[j];
        const uint32_t even = expert_pick(t23, t01, w & 0x07070707u) | ((w & 0x08080808u) << 4);
        const uint32_t odd = expert_pick(t23, t01, (w >> 4) & 0x07070707u) | (w & 0x80808080u);
        out[j * 4] = expert_pick(odd, even, 0x040C000Cu);
        out[j * 4 + 1] = expert_pick(odd, even, 0x050C010Cu);
        out[j * 4 + 2] = expert_pick(odd, even, 0x060C020Cu);
        out[j * 4 + 3] = expert_pick(odd, even, 0x070C030Cu);
    }
}

__device__ __forceinline__ uint16_t expert_bf16(float x) {  // round to nearest, ties to even
    const uint32_t u = __float_as_uint(x);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float expert_round_bf16(float x) {
    return __uint_as_float(static_cast<uint32_t>(expert_bf16(x)) << 16);
}

// 32 inputs of 8 rows by a thread's two weight rows, 16 inputs at a time. Registers: the weights in v[8:39], the 64 sums
// in v[40:103], the activations in s[32:95].
#define EXPERT_LOADS(at)                                                                                  \
    "s_load_b256 s[32:39], %[a], %[o0]" at "\n s_load_b256 s[40:47], %[a], %[o1]" at "\n"                 \
    "s_load_b256 s[48:55], %[a], %[o2]" at "\n s_load_b256 s[56:63], %[a], %[o3]" at "\n"                 \
    "s_load_b256 s[64:71], %[a], %[o4]" at "\n s_load_b256 s[72:79], %[a], %[o5]" at "\n"                 \
    "s_load_b256 s[80:87], %[a], %[o6]" at "\n s_load_b256 s[88:95], %[a], %[o7]" at "\n s_waitcnt lgkmcnt(0)\n"
#define EXPERT_SUMS(w)                                                                                    \
    ".set j, 0\n .rept 4\n .set h, 0\n .rept 2\n .set g, 0\n .rept 8\n"                                  \
    "v_dual_dot2acc_f32_f16 v[40+2*%c[m]+2*g], s[32+8*g+j+h], v[8+" w "+j+h] :: "                        \
    "v_dual_dot2acc_f32_f16 v[41+2*%c[m]+2*g], s[32+8*g+j+1-h], v[24+" w "+j+1-h]\n"                     \
    ".set g, g+1\n .endr\n .set h, h+1\n .endr\n .set j, j+2\n .endr\n"
#define EXPERT_CORE EXPERT_LOADS("") EXPERT_SUMS("0") EXPERT_LOADS(" offset:32") EXPERT_SUMS("8")

// The clamped squared relu of a route's row and its dynamic MXFP8 round trip (kernel/triton/mistral_mxfp4.py), on two
// columns a thread: 16 threads, a DPP row, hold a block of 32.
__device__ __forceinline__ uint32_t expert_activation(float x0, float x1, float clamp) {
    float x[2] = {x0, x1};
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        // tanh by its continued fraction: 1e-7 off at 1, 4e-4 at 3, against 4e-3 for a bf16 step
        const float u = fminf(fmaxf(expert_round_bf16(x[c]), 0.f) / clamp, 3.6f), s = u * u;
        const float t = u * (945.f + s * (105.f + s)) * __builtin_amdgcn_rcpf(945.f + s * (420.f + s * 15.f));
        const float r = expert_round_bf16(clamp * fminf(t, 1.f));
        x[c] = expert_round_bf16(r * r);
    }
    float top = fmaxf(x[0], x[1]);
    top = fmaxf(top, __builtin_amdgcn_update_dpp(top, top, 0x128, 0xF, 0xF, true));  // row_ror:8
    top = fmaxf(top, __builtin_amdgcn_update_dpp(top, top, 0x124, 0xF, 0xF, true));
    top = fmaxf(top, __builtin_amdgcn_update_dpp(top, top, 0x122, 0xF, 0xF, true));
    top = fmaxf(top, __builtin_amdgcn_update_dpp(top, top, 0x121, 0xF, 0xF, true));
    const uint32_t bits = __float_as_uint(top * (1.0f / 448.0f)), exponent = bits >> 23, mantissa = bits & 0x7FFFFFu;
    const uint32_t code = exponent + (mantissa != 0 && (exponent != 0 || mantissa > 0x400000u));
    if (code == 0) return 0u;
    const float scale = __uint_as_float(code << 23), inverse = __uint_as_float((254u - code) << 23);
    uint32_t out = 0;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const float q = fminf(x[c] * inverse, 448.f);
        const uint32_t b = __float_as_uint(q);
        const float normal = __uint_as_float((b + 524287u + ((b >> 20) & 1u)) & 0xFFF00000u), small = (q + 24576.f) - 24576.f;
        const _Float16 h = static_cast<_Float16>((q >= 0.015625f ? normal : small) * scale);
        out |= static_cast<uint32_t>(__builtin_bit_cast(uint16_t, h)) << (16 * c);
    }
    return out;
}

// PER_ROW: the routes that share a row of activations. ACTIVATE: the first projection, its output is the second one's
// fp16 input; otherwise the bf16 projection.
// PLACED: the rows between the two projections lie in the order of the sorted ids, not of the routes.
// AHEAD: the weights are read 32 * AHEAD inputs at a time. A row's cache line is gone from the cache at the next turn, so
// more is better, until its registers leave too few waves. 2 or 4.
template <int PER_ROW, bool ACTIVATE, int AHEAD, bool PLACED>
__global__ void __launch_bounds__(kExpertThreads) expert_gemm_kernel(
    const uint16_t* a, int64_t stride_a, const uint8_t* packed, const uint8_t* scale, uint16_t* out, int64_t stride_out,
    const int32_t* sorted_ids, const int32_t* block_rows, const int32_t* padded, int n_out, int k_in, int routes, float clamp,
    int start) {
    const int row = blockIdx.y * kExpertRows, first = start * kExpertRows + row;
    const int column = (blockIdx.x * kExpertThreads + threadIdx.x) * kExpertColumns;
    if (first >= *(expert_ints)padded || column >= n_out) return;
    const int64_t bank = static_cast<int64_t>(((expert_ints)block_rows)[start + blockIdx.y]) * n_out + column;
    const uint8_t* weights = packed + bank * (k_in / 2);
    const uint8_t* scales = scale + bank * (k_in / 32);
    const expert_ints ids = (expert_ints)sorted_ids + first;
    const uint32_t row_bytes = static_cast<uint32_t>(stride_a) * 2;
    expert_f32v low = 0.f, high = 0.f;  // the sums of the first 16 routes, of the others
    for (int k2 = 0; k2 < k_in; k2 += 32 * AHEAD) {
        // a cache line's worth of a weight row at once: the line is gone from the cache at the next turn
        uint4 line[2][AHEAD];
        uint32_t codes[2];
        const int from = min(k2 / 32, k_in / 32 - AHEAD);  // not past the row's end
#pragma unroll
        for (int half = 0; half < AHEAD; half += 2) {
            if (k2 + 32 * half >= k_in) break;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint4* p = reinterpret_cast<const uint4*>(weights + c * (k_in / 2) + k2 / 2);
                line[c][half] = p[half], line[c][half + 1] = p[half + 1];
            }
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint8_t* at = scales + c * (k_in / 32) + from;
            codes[c] = (AHEAD == 2 ? *reinterpret_cast<const uint16_t*>(at) : *reinterpret_cast<const uint32_t*>(at)) >> (8 * (k2 / 32 - from));
        }
#pragma unroll
        for (int part = 0; part < AHEAD; ++part) {
            if (part % 2 == 0 && k2 + 32 * part >= k_in) break;
            uint32_t words[32];
#pragma unroll
            for (int c = 0; c < 2; ++c) expert_unpack(line[c][part], (codes[c] >> (8 * part)) & 0xFFu, words + 16 * c);
            expert_u32v w;
#pragma unroll
            for (int i = 0; i < 32; ++i) w[i] = words[i];
#pragma unroll
            for (int m = 0; m < kExpertRows; m += 8) {
                if (ids[m] >= routes) break;  // an expert's padding comes after its routes
                uint32_t at[8];
#pragma unroll
                for (int g = 0; g < 8; ++g)
                    at[g] = (ids[m + g] >= routes ? 0u : PLACED && !ACTIVATE ? static_cast<uint32_t>(row + m + g)
                                                                             : static_cast<uint32_t>(ids[m + g] / PER_ROW)) * row_bytes + (k2 + part * 32) * 2;
                expert_u32v x0, x1;
                asm(EXPERT_CORE
                    : "=&{s[32:63]}"(x0), "=&{s[64:95]}"(x1), "={v[40:71]}"(low), "={v[72:103]}"(high)
                    : "{v[8:39]}"(w), "2"(low), "3"(high), [a] "s"(a), [m] "i"(m), [o0] "s"(at[0]), [o1] "s"(at[1]),
                      [o2] "s"(at[2]), [o3] "s"(at[3]), [o4] "s"(at[4]), [o5] "s"(at[5]), [o6] "s"(at[6]), [o7] "s"(at[7]));
            }
        }
    }
    constexpr float unbias = 1.0f / (1 << kExpertBias);
#pragma unroll
    for (int m = 0; m < kExpertRows; ++m) {
        const int r = ids[m];
        if (r >= routes) break;
        const float y0 = (m < 16 ? low[2 * m % 32] : high[2 * m % 32]) * unbias;
        const float y1 = (m < 16 ? low[2 * m % 32 + 1] : high[2 * m % 32 + 1]) * unbias;
        uint32_t* to = reinterpret_cast<uint32_t*>(out + (PLACED && ACTIVATE ? row + m : r) * stride_out + column);
        *to = ACTIVATE ? expert_activation(y0, y1, clamp) : expert_bf16(y0) | static_cast<uint32_t>(expert_bf16(y1)) << 16;
    }
}

// A token's weighted sum over its routes, eight columns a thread.
constexpr int kCombineThreads = 128, kCombineTokens = 4;
template <int ROUTES>
__global__ void __launch_bounds__(kCombineThreads) expert_combine_kernel(
    const uint16_t* y, const float* weights, uint16_t* out, int64_t stride_out, int tokens, int n) {
    const int column = (blockIdx.x * kCombineThreads + threadIdx.x) * 8;
    if (column >= n) return;
    const __attribute__((address_space(4))) float* w = (const __attribute__((address_space(4))) float*)weights;
    for (int t = blockIdx.y * kCombineTokens; t < tokens && t < static_cast<int>(blockIdx.y + 1) * kCombineTokens; ++t) {
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.f;
        uint4 v[ROUTES];
#pragma unroll
        for (int r = 0; r < ROUTES; ++r) v[r] = *reinterpret_cast<const uint4*>(y + (static_cast<int64_t>(t) * ROUTES + r) * n + column);
#pragma unroll
        for (int r = 0; r < ROUTES; ++r) {
            const float weight = w[static_cast<int64_t>(t) * ROUTES + r];
            const uint32_t words[4] = {v[r].x, v[r].y, v[r].z, v[r].w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[2 * i] = fmaf(__uint_as_float(words[i] << 16), weight, acc[2 * i]);
                acc[2 * i + 1] = fmaf(__uint_as_float(words[i] & 0xFFFF0000u), weight, acc[2 * i + 1]);
            }
        }
        uint32_t o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = expert_bf16(acc[2 * i]) | static_cast<uint32_t>(expert_bf16(acc[2 * i + 1])) << 16;
        *reinterpret_cast<uint4*>(out + t * stride_out + column) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

struct ExpertGemm {
    static void run(tvm::ffi::TensorView a, tvm::ffi::TensorView packed, tvm::ffi::TensorView scale, tvm::ffi::TensorView out,
                    tvm::ffi::TensorView sorted_ids, tvm::ffi::TensorView block_rows, tvm::ffi::TensorView padded,
                    float clamp, int placed, int start) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto A = SymbolicSize{"activation rows"};
        auto K = SymbolicSize{"inputs"};
        auto S = SymbolicSize{"experts"};
        auto N = SymbolicSize{"outputs"};
        auto KB = SymbolicSize{"packed bytes"};
        auto KS = SymbolicSize{"scales"};
        auto R = SymbolicSize{"routes"};
        auto E = SymbolicSize{"sorted ids"};
        auto B = SymbolicSize{"blocks"};
        auto One = SymbolicSize{"padded count"};
        auto as = SymbolicSize{"activation stride"};
        auto os = SymbolicSize{"out stride"};
        auto ad = SymbolicDType{};
        auto od = SymbolicDType{};
        TensorMatcher({A, K}).with_strides({as, 1}).with_dtype(ad).with_device<kDLCUDA, kDLROCM>(device).verify(a);
        TensorMatcher({S, N, KB}).with_dtype<uint8_t>().with_device<kDLCUDA, kDLROCM>(device).verify(packed);
        TensorMatcher({S, N, KS}).with_dtype<uint8_t>().with_device<kDLCUDA, kDLROCM>(device).verify(scale);
        TensorMatcher({R, N}).with_strides({os, 1}).with_dtype(od).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        TensorMatcher({E}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(sorted_ids);
        TensorMatcher({B}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(block_rows);
        TensorMatcher({One}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(padded);
        // the first projection reads a token's row for its ten routes; placed: the chunk's routes, and one side has a row for each
        // sorted id of the blocks from `start` on
        const int64_t routes = placed > 0 ? placed : R.unwrap();
        const bool ten = routes == A.unwrap() * 10 && (placed == 0 || od.unwrap().code == kDLFloat);
        const int64_t rows = placed > 0 ? (ten ? R.unwrap() : A.unwrap()) : E.unwrap();
        RuntimeCheck(placed > 0 ? rows % kExpertRows == 0 && start >= 0 && start * kExpertRows + rows <= E.unwrap() && (ten || R.unwrap() == routes)
                                : start == 0 && (ten || R.unwrap() == A.unwrap()), "expert GEMM: ten routes a row, or one");
        RuntimeCheck(ad.unwrap().code == kDLFloat && ad.unwrap().bits == 16 && od.unwrap().bits == 16 &&
                         od.unwrap().code == (ten ? kDLFloat : kDLBfloat),
                     "expert GEMM: fp16 activations; fp16 then bf16 outputs");
        const int k = static_cast<int>(K.unwrap()), n = static_cast<int>(N.unwrap());
        RuntimeCheck(KB.unwrap() * 2 == k && KS.unwrap() * 32 == k && k % 64 == 0 && n % 64 == 0 && os.unwrap() % 2 == 0, "expert GEMM: tile");
        RuntimeCheck(E.unwrap() <= B.unwrap() * kExpertRows, "expert GEMM: routes");
        constexpr int kWide = kExpertThreads * kExpertColumns;
        const dim3 grid((n + kWide - 1) / kWide, static_cast<int>(rows / kExpertRows));
        auto launch = LaunchKernel(grid, kExpertThreads, device.unwrap());
        auto go = [&](auto kernel) {
            launch(kernel, static_cast<const uint16_t*>(a.data_ptr()), static_cast<int64_t>(as.unwrap()),
                   static_cast<const uint8_t*>(packed.data_ptr()), static_cast<const uint8_t*>(scale.data_ptr()),
                   static_cast<uint16_t*>(out.data_ptr()), static_cast<int64_t>(os.unwrap()),
                   static_cast<const int32_t*>(sorted_ids.data_ptr()), static_cast<const int32_t*>(block_rows.data_ptr()),
                   static_cast<const int32_t*>(padded.data_ptr()), n, k, static_cast<int>(routes), clamp, start);
        };
        if (placed > 0) ten ? go(expert_gemm_kernel<10, true, 2, true>) : go(expert_gemm_kernel<1, false, 4, true>);
        else ten ? go(expert_gemm_kernel<10, true, 2, false>) : go(expert_gemm_kernel<1, false, 4, false>);
    }

    static void combine(tvm::ffi::TensorView y, tvm::ffi::TensorView weights, tvm::ffi::TensorView out) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto T = SymbolicSize{"tokens"};
        auto Ten = SymbolicSize{"routes a token"};
        auto N = SymbolicSize{"outputs"};
        auto os = SymbolicSize{"out stride"};
        auto yd = SymbolicDType{};
        TensorMatcher({T, Ten, N}).with_dtype(yd).with_device<kDLCUDA, kDLROCM>(device).verify(y);
        TensorMatcher({T, Ten}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(weights);
        TensorMatcher({T, N}).with_strides({os, 1}).with_dtype(yd).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        RuntimeCheck(yd.unwrap().code == kDLBfloat && Ten.unwrap() == 10 && N.unwrap() % 8 == 0, "expert sum: ten bf16 routes");
        const int tokens = static_cast<int>(T.unwrap()), n = static_cast<int>(N.unwrap());
        const dim3 grid((n / 8 + kCombineThreads - 1) / kCombineThreads, (tokens + kCombineTokens - 1) / kCombineTokens);
        LaunchKernel(grid, kCombineThreads, device.unwrap())(
            expert_combine_kernel<10>, static_cast<const uint16_t*>(y.data_ptr()), static_cast<const float*>(weights.data_ptr()),
            static_cast<uint16_t*>(out.data_ptr()), static_cast<int64_t>(os.unwrap()), tokens, n);
    }
};

}  // namespace
