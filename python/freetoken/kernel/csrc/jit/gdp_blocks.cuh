#pragma once

#include <freetoken/tensor.h>
#include <freetoken/utils.cuh>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

// The GDP recurrence over a prompt chunk (kernel/gdp_blocks.py): a token decays the state S [K, V], applies three
// Householder steps S += k (b (v - k'S)) with k of unit length, and reads r'S. Token by token every step waits for the one
// before, on a GPU that is almost idle. Here four tokens at a time: their 16 vectors (12 steps, 4 reads) against the state
// at the block's start in one go, the steps on each other through a 16 x 16 matrix (the inverse of a triangle of inner
// products, which the first kernel makes for every block at once), then one update of the state: the same sums in another
// order. The second kernel runs the blocks in order. Its registers hold the vectors in a layout where no number ever goes
// through a scalar register (8 cycles each): among 16 threads, register i of thread l has part l of vector i ^ l, so that
// sums over the threads, the matrix and the update all read their other operand from thread l ^ i (DPP row_xmask).
namespace {

constexpr int kGdpK = 128, kGdpV = 64, kGdpSteps = 12, kGdpVectors = 16, kGdpRow = 20, kGdpConsts = kGdpVectors * kGdpRow;
constexpr int kGdpPairs = 2;  // columns a row of threads: 1 is 13 % slower, 4 spills

__device__ __forceinline__ float gdp_permx(float x) {  // the lane 16 away
    const uint32_t u = __float_as_uint(x);
    return __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xFEDCBA98u, true, false));
}

template <int M>
__device__ __forceinline__ float gdp_other(float x) {  // the lane whose number differs by the bit M
    if constexpr (M == 16) return gdp_permx(x);
    else return __builtin_amdgcn_update_dpp(x, x, 0x160 + M, 0xF, 0xF, true);
}

// 32 partial sums a lane -> lane l: the whole sum l
template <int N, int M = 1>
__device__ __forceinline__ float gdp_sums(const float* x, int lane) {
    if constexpr (M == 32) return x[0];
    else {
        float y[N / 2];
        const bool odd = lane & M;
#pragma unroll
        for (int i = 0; i < N / 2; ++i) {
            const float keep = odd ? x[2 * i + 1] : x[2 * i], give = odd ? x[2 * i] : x[2 * i + 1];
            y[i] = keep + gdp_other<M>(give);
        }
        return gdp_sums<N / 2, 2 * M>(y, lane);
    }
}

__device__ __forceinline__ uint16_t gdp_bf16(float x) {
    const uint32_t u = __float_as_uint(x);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// dimensions 4 * lane + 0..3 of a bf16 vector
__device__ __forceinline__ void gdp_load(const uint16_t* at, int lane, float* x) {
    const uint2 w = *reinterpret_cast<const uint2*>(at + 4 * lane);
    x[0] = __uint_as_float(w.x << 16), x[1] = __uint_as_float(w.x & 0xFFFF0000u);
    x[2] = __uint_as_float(w.y << 16), x[3] = __uint_as_float(w.y & 0xFFFF0000u);
}

// where step c (three a token) or read 12 + t of a block lies in a row of the inputs [q | k | v]
__device__ __forceinline__ const uint16_t* gdp_vector(const uint16_t* rows, int64_t stride, int heads, int h, int c) {
    return c < kGdpSteps ? rows + (c / 3) * stride + heads * kGdpK + (3 * h + c % 3) * kGdpK : rows + (c - kGdpSteps) * stride + h * kGdpK;
}

constexpr int gdp_pair(int a, int b) { return a * (a + 1) / 2 + b; }  // a >= b

__global__ void __launch_bounds__(32) gdp_products_kernel(const uint16_t* x, int64_t stride, const float* log_decay, const float* beta,
                                                          float* consts, int heads, int tokens, float read_scale) {
    const int block = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const int first = min(4 * block, tokens - 4), done = 4 * block - first;  // the last block: the last four tokens, some done
    __shared__ float dots[160];
    float v[kGdpVectors][4];
#pragma unroll
    for (int c = 0; c < kGdpVectors; ++c) gdp_load(gdp_vector(x + first * stride, stride, heads, h, c), lane, v[c]);
    // all pairs (a, b <= a) but the reads against each other, 136 numbers, 32 at a time
#pragma unroll
    for (int first_pair = 0; first_pair < 136; first_pair += 32) {
        float part[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) part[i] = 0.f;
#pragma unroll
        for (int a = 0; a < kGdpVectors; ++a)
#pragma unroll
            for (int b = 0; b <= a; ++b) {
                const int i = gdp_pair(a, b) - first_pair;
                if (i < 0 || i >= 32 || (b >= kGdpSteps && a != b)) continue;
                part[i] = fmaf(v[a][3], v[b][3], fmaf(v[a][2], v[b][2], fmaf(v[a][1], v[b][1], v[a][0] * v[b][0])));
            }
        dots[first_pair + lane] = gdp_sums<32>(part, lane);
    }
    __syncthreads();
    float so_far[5], length[kGdpVectors];  // the log decay from the block's start through token t
    so_far[0] = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) so_far[t + 1] = so_far[t] + (t >= done ? log_decay[static_cast<int64_t>(first + t) * heads + h] : 0.f);
#pragma unroll
    for (int c = 0; c < kGdpVectors; ++c) length[c] = __builtin_amdgcn_rsqf(dots[gdp_pair(c, c)] + 1e-6f) * (c < kGdpSteps ? 1.f : read_scale);
    float* out = consts + (static_cast<int64_t>(block) * heads + h) * kGdpConsts;
    if (lane >= kGdpVectors) return;
    // thread j < 12 solves for a one in place j: writes[c] = beta[c] * (d[c] - sum over b < c of near(c, b) * writes[b]),
    // d the values less the products with the state at the block's start, near(c, b) the product of c and b, decayed from
    // b's token to c's; a read adds near(12 + t, b) * writes[b] to its own product
    auto near = [&](int d, int c) {
        const int t = d < kGdpSteps ? d / 3 : d - kGdpSteps;
        return dots[gdp_pair(d, c)] * length[c] * length[d] * __expf(so_far[t + 1] - so_far[c / 3 + 1]);
    };
    float writes[kGdpSteps];
#pragma unroll
    for (int c = 0; c < kGdpVectors; ++c) {
        const int t = c < kGdpSteps ? c / 3 : c - kGdpSteps;
        float cell = c == lane ? 1.f : 0.f;
#pragma unroll
        for (int b = 0; b < (c < kGdpSteps ? c : 3 * t + 3); ++b) cell = fmaf(c < kGdpSteps ? -near(c, b) : near(c, b), writes[b], cell);
        if (c < kGdpSteps) {
            writes[c] = t >= done ? cell * beta[(static_cast<int64_t>(first + t) * heads + h) * 3 + c % 3] : 0.f;
            cell = writes[c] * length[c] * __expf(so_far[4] - so_far[t + 1]);  // as the state at the block's end takes it
        }
        out[c * kGdpRow + (c ^ lane)] = cell;
    }
    if (lane != 0) return;
#pragma unroll
    for (int c = 0; c < kGdpVectors; ++c) {
        out[c * kGdpRow + 16] = length[c] * __expf(so_far[(c < kGdpSteps ? c / 3 : c - kGdpSteps) + 1]);
        out[c * kGdpRow + 17] = __expf(so_far[4]);
    }
}

// x of the thread whose number differs by I, among 16
template <int I>
__device__ __forceinline__ float gdp_swap(float x) {
    if constexpr (I == 0) return x;
    else return __builtin_amdgcn_update_dpp(x, x, 0x160 + I, 0xF, 0xF, true);
}

// register i of thread l: a part of vector i ^ l's sum -> thread l: vector l's whole sum
template <int N>
__device__ __forceinline__ float gdp_gather(const float* x) {
    if constexpr (N == 1) return x[0];
    else {
        float y[N / 2];
#pragma unroll
        for (int i = 0; i < N / 2; ++i) y[i] = x[i] + gdp_swap<N / 2>(x[i + N / 2]);
        return gdp_gather<N / 2>(y);
    }
}

template <int I = 0>
__device__ __forceinline__ float gdp_matrix(const float* m, float z, float sum) {
    if constexpr (I == kGdpVectors) return sum;
    else return gdp_matrix<I + 1>(m, z, fmaf(gdp_swap<I>(z), m[I], sum));
}

// a bf16 vector's eight dimensions, unpacked where they are used: all vectors at once do not fit in the registers
__device__ __forceinline__ void gdp_unpack(const uint4& w, float* x) {
    const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int r = 0; r < 4; ++r) x[2 * r] = __uint_as_float(words[r] << 16), x[2 * r + 1] = __uint_as_float(words[r] & 0xFFFF0000u);
}

template <int P, int I = 0>
__device__ __forceinline__ void gdp_update(const uint4* k, const float* w, float (*s)[8]) {
    if constexpr (I < kGdpVectors) {
        float x[8];
        uint4 again = k[I];  // opaque, or the compiler keeps the first unpacking, and spills
        asm("" : "+v"(again.x), "+v"(again.y), "+v"(again.z), "+v"(again.w));
        gdp_unpack(again, x);
#pragma unroll
        for (int p = 0; p < P; ++p) {
            const float by = gdp_swap<I>(w[p]);
#pragma unroll
            for (int r = 0; r < 8; ++r) s[p][r] = fmaf(by, x[r], s[p][r]);
        }
        gdp_update<P, I + 1>(k, w, s);
    }
}

// PAIRS: a wave has two rows of 16 threads, each with PAIRS value columns of a head
template <int PAIRS>
__global__ void __launch_bounds__(32) gdp_blocks_kernel(const uint16_t* x, int64_t stride, const float* consts, float* states, const int32_t* slot,
                                                        uint16_t* out, int heads, int tokens) {
    const int lane = threadIdx.x % 16, h = blockIdx.y, column = (blockIdx.x * 2 + threadIdx.x / 16) * PAIRS;
    float* columns = states + ((static_cast<int64_t>(slot[0]) * heads + h) * kGdpV + column) * kGdpK + 8 * lane;
    float s[PAIRS][8];
#pragma unroll
    for (int p = 0; p < PAIRS; ++p) {
        const float4 a = *reinterpret_cast<const float4*>(columns + p * kGdpK), b = *reinterpret_cast<const float4*>(columns + p * kGdpK + 4);
        s[p][0] = a.x, s[p][1] = a.y, s[p][2] = a.z, s[p][3] = a.w, s[p][4] = b.x, s[p][5] = b.y, s[p][6] = b.z, s[p][7] = b.w;
    }
    const int blocks = (tokens + 3) / 4;
    const uint32_t token_bytes = static_cast<uint32_t>(stride) * 2;
    uint32_t key_at[kGdpVectors], value_at;  // where a thread's parts lie from a block's first token on
#pragma unroll
    for (int i = 0; i < kGdpVectors; ++i) {
        const int c = i ^ lane;
        key_at[i] = (c < kGdpSteps ? c / 3 : c - kGdpSteps) * token_bytes + ((c < kGdpSteps ? heads + 3 * h + c % 3 : h) * kGdpK + 8 * lane) * 2;
    }
    const int step_of = lane < kGdpSteps ? lane : 0;
    value_at = step_of / 3 * token_bytes + (4 * heads * kGdpK + (3 * h + step_of % 3) * kGdpV + column) * 2;
    struct Inputs {
        uint4 k[kGdpVectors], f[5];
        uint32_t v[PAIRS];
    };
    Inputs in;  // read a block early: a wave has nothing else to do while it waits
    auto fetch = [&](int block) {
        if (block >= blocks) return;
        const char* rows = reinterpret_cast<const char*>(x) + static_cast<int64_t>(min(4 * block, tokens - 4)) * token_bytes;
#pragma unroll
        for (int i = 0; i < kGdpVectors; ++i) in.k[i] = *reinterpret_cast<const uint4*>(rows + key_at[i]);
        const char* row = reinterpret_cast<const char*>(consts + (static_cast<int64_t>(block) * heads + h) * kGdpConsts);
#pragma unroll
        for (int i = 0; i < 5; ++i) in.f[i] = *reinterpret_cast<const uint4*>(row + static_cast<uint32_t>(lane * kGdpRow * 4 + 16 * i));
#pragma unroll
        for (int p = 0; p < PAIRS; ++p) in.v[p] = *reinterpret_cast<const uint16_t*>(rows + (value_at + 2 * p));
    };
    fetch(0);
    for (int block = 0; block < blocks; ++block) {
        uint4 k[kGdpVectors];
        float m[20], z[PAIRS], w[PAIRS], part[PAIRS][kGdpVectors];
#pragma unroll
        for (int i = 0; i < kGdpVectors; ++i) k[i] = in.k[i];
#pragma unroll
        for (int i = 0; i < 5; ++i)
            m[4 * i] = __uint_as_float(in.f[i].x), m[4 * i + 1] = __uint_as_float(in.f[i].y), m[4 * i + 2] = __uint_as_float(in.f[i].z),
            m[4 * i + 3] = __uint_as_float(in.f[i].w);
#pragma unroll
        for (int p = 0; p < PAIRS; ++p) z[p] = __uint_as_float(in.v[p] << 16);
        fetch(block + 1);
#pragma unroll
        for (int i = 0; i < kGdpVectors; ++i) {
            float x[8];
            gdp_unpack(k[i], x);
#pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                part[p][i] = x[0] * s[p][0];
#pragma unroll
                for (int r = 1; r < 8; ++r) part[p][i] = fmaf(x[r], s[p][r], part[p][i]);
            }
        }
#pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            const float y = gdp_gather<kGdpVectors>(part[p]) * m[16];
            z[p] = lane < kGdpSteps ? z[p] - y : y;
            w[p] = gdp_matrix(m, z[p], 0.f);
        }
        const int first = min(4 * block, tokens - 4);
        if (lane >= kGdpSteps && first + lane - kGdpSteps >= 4 * block) {
            uint16_t* to = out + (static_cast<int64_t>(first + lane - kGdpSteps) * heads + h) * kGdpV + column;
#pragma unroll
            for (int p = 0; p < PAIRS; ++p) to[p] = gdp_bf16(w[p]);
        }
#pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            w[p] = lane < kGdpSteps ? w[p] : 0.f;
#pragma unroll
            for (int r = 0; r < 8; ++r) s[p][r] *= m[17];
        }
        gdp_update<PAIRS>(k, w, s);
    }
#pragma unroll
    for (int p = 0; p < PAIRS; ++p) {
        *reinterpret_cast<float4*>(columns + p * kGdpK) = make_float4(s[p][0], s[p][1], s[p][2], s[p][3]);
        *reinterpret_cast<float4*>(columns + p * kGdpK + 4) = make_float4(s[p][4], s[p][5], s[p][6], s[p][7]);
    }
}

struct GdpBlocks {
    static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView log_decay, tvm::ffi::TensorView beta, tvm::ffi::TensorView states,
                    tvm::ffi::TensorView slot, tvm::ffi::TensorView out, tvm::ffi::TensorView consts, float read_scale) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto T = SymbolicSize{"tokens"};
        auto W = SymbolicSize{"inputs"};
        auto H = SymbolicSize{"heads"};
        auto B = SymbolicSize{"betas"};
        auto V = SymbolicSize{"values"};
        auto K = SymbolicSize{"keys"};
        auto S = SymbolicSize{"slots"};
        auto N = SymbolicSize{"constants"};
        auto xs = SymbolicSize{"input stride"};
        auto bf = SymbolicDType{};
        TensorMatcher({T, W}).with_strides({xs, 1}).with_dtype(bf).with_device<kDLCUDA, kDLROCM>(device).verify(x);
        TensorMatcher({T, H}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(log_decay);
        TensorMatcher({T, B}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(beta);
        TensorMatcher({S, H, V, K}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(states);
        TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(slot);
        TensorMatcher({T, H, V}).with_dtype(bf).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        TensorMatcher({N}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(consts);
        const int h = static_cast<int>(H.unwrap()), t = static_cast<int>(T.unwrap()), blocks = (t + 3) / 4;
        RuntimeCheck(bf.unwrap().code == kDLBfloat && t >= 4 && K.unwrap() == kGdpK && V.unwrap() == kGdpV && B.unwrap() == 3 * h &&
                         W.unwrap() == h * (4 * kGdpK + 3 * kGdpV) && N.unwrap() >= static_cast<int64_t>(blocks) * h * kGdpConsts,
                     "GDP blocks: shape");
        const auto* inputs = static_cast<const uint16_t*>(x.data_ptr());
        const int64_t stride = static_cast<int64_t>(xs.unwrap());
        auto* parts = static_cast<float*>(consts.data_ptr());
        LaunchKernel(dim3(blocks, h), 32, device.unwrap())(gdp_products_kernel, inputs, stride, static_cast<const float*>(log_decay.data_ptr()),
                                                           static_cast<const float*>(beta.data_ptr()), parts, h, t, read_scale);
        LaunchKernel(dim3(kGdpV / (2 * kGdpPairs), h), 32, device.unwrap())(
            gdp_blocks_kernel<kGdpPairs>, inputs, stride, static_cast<const float*>(parts), static_cast<float*>(states.data_ptr()),
            static_cast<const int32_t*>(slot.data_ptr()), static_cast<uint16_t*>(out.data_ptr()), h, t);
    }
};

}  // namespace
