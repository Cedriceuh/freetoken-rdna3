#include <freetoken/tensor.h>
#include <freetoken/utils.cuh>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

// The routed NVFP4 experts of a decode step on gfx11 (FREETOKEN_NVFP4_GROUPED): an expert that several rows of the step
// route to is read and decoded once for all of them, instead of once a route.
//
// A program is a route and 32 weight rows, a lane each. It looks its expert up among the step's routes: the first route of
// an expert computes the block for the second too, the third for the fourth, and the others leave at once, so no launch
// sorts the routes first. A route's sums do not depend on the route it is computed with: a row's bits depend neither on
// the other rows of the step nor on their number.
//
// Included after code_warm.cuh (kernel/nvfp4_grouped.py): the first 16 waves fetch the code for all.
//
// The activations are the same for every lane: they stay in scalar registers. The 4-bit codes become bf16 pairs by byte
// permutes (exact) and go through v_dot2_f32_bf16; NVFP4's scale covers 16 columns of a weight row, so it multiplies
// their sum, once.
namespace {

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define FT_NG_GFX11 1
#else
#define FT_NG_GFX11 0
#endif

typedef uint32_t ng_u32u __attribute__((aligned(2)));  // the scales of a row start at any even byte
// a uniform read-only address: scalar loads
typedef const __attribute__((address_space(4))) uint32_t* ng_const;
// N words in consecutive registers
template <int N>
using ng_vec = uint32_t __attribute__((ext_vector_type(N)));

constexpr int kNgWords = 8;  // of 32 routes

__device__ __forceinline__ uint32_t ng_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
#if FT_NG_GFX11
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    return hi ^ lo ^ sel;  // host pass; run() refuses other GPUs
#endif
}

// c + a.lo * b.lo + a.hi * b.hi, the bf16 pairs in 32 bits
__device__ __forceinline__ float ng_dot2(uint32_t a, uint32_t b, float c) {
#if FT_NG_GFX11
    typedef __bf16 pair __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(pair, a), __builtin_bit_cast(pair, b), c, false);
#else
    return c + a + b;
#endif
}

// a value every lane agrees on, in a scalar register
__device__ __forceinline__ int64_t ng_uniform(int v) {
#if FT_NG_GFX11
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

__device__ __forceinline__ uint32_t ng_ballot(bool p) {
#if FT_NG_GFX11
    return __builtin_amdgcn_ballot_w32(p);
#else
    return p;
#endif
}

__device__ __forceinline__ float ng_bf16_to_f32(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }

// round to nearest even, a NaN as 0x7FFF
__device__ __forceinline__ uint16_t ng_f32_to_bf16(float f) {
    if (f != f) return 0x7FFFu;
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// silu(g) * u of two bf16 values, as bf16 (kernel/triton/activation.py)
__device__ __forceinline__ uint16_t ng_silu_mul(float g, float u) {
    const float x = ng_bf16_to_f32(ng_f32_to_bf16(g)), v = ng_bf16_to_f32(ng_f32_to_bf16(u));
    const float s = 1.0f / (1.0f + __builtin_amdgcn_exp2f(x * -1.44269502162933349609375f));
    return ng_f32_to_bf16(x * s * v);
}

// fp8 e4m3 byte (in bits 0-7 of b, the rest zero) as fp32, subnormals included
__device__ __forceinline__ float ng_e4m3(uint32_t b) {
    const float mag = __uint_as_float((b & 0x7Fu) << 20) * 0x1p120f;
    return b & 0x80u ? -mag : mag;
}

// 8 codes (e2m1, nibble j = column j) as bf16 pairs, the columns in the order 0 2 | 4 6 | 1 3 | 5 7
__device__ __forceinline__ void ng_codes(uint32_t x, uint32_t (&r)[4]) {
    const uint32_t lo = x & 0x07070707u, hi = (x >> 4) & 0x07070707u;
    // the bytes of 0 0.5 1 1.5 2 3 4 6 in bf16: high 00 3F 3F 3F 40 40 40 40, low 00 00 80 C0 00 40 80 C0
    const uint32_t h0 = ng_perm(0x40404040u, 0x3F3F3F00u, lo) | ((x << 4) & 0x80808080u);
    const uint32_t h1 = ng_perm(0x40404040u, 0x3F3F3F00u, hi) | (x & 0x80808080u);
    const uint32_t l0 = ng_perm(0xC0804000u, 0xC0800000u, lo), l1 = ng_perm(0xC0804000u, 0xC0800000u, hi);
    r[0] = ng_perm(h0, l0, 0x05010400u);
    r[1] = ng_perm(h0, l0, 0x07030602u);
    r[2] = ng_perm(h1, l1, 0x05010400u);
    r[3] = ng_perm(h1, l1, 0x07030602u);
}

struct NgArgs {
    const uint16_t* a;       // activations, a row a token (row_div = top_k) or a route (row_div = 1)
    const uint8_t* packed;   // [slot, row, K / 2]
    const uint8_t* scale;    // [slot, row, K / 16] e4m3
    const float* glob;       // [slot, row]
    const float* tw;         // [routes] or null: the routed weights
    const int32_t* ids;      // [routes]: slots, or expert ids where map is given
    const int32_t* map;      // expert id -> slot, or null
    uint16_t* out;           // [routes, N]
    // the layer's epilogue (down projection), or null: eout [tokens, N] = the sum of a token's routes + gate * shared
    const uint16_t* shared;  // [tokens, N]
    const float* gate;       // [tokens]
    uint16_t* eout;
    int* done;               // [tokens, nblocks] routes finished, zero between two launches
    int top_k;
    int routes, row_div, N, K, nblocks;
    int64_t sa, spe, spn, sse, ssn, sge, so;
    // the slots this step fills (OffloadMoeCache.miss_reads): the programs read those experts in host memory and store
    // them in their slots; bank: the packed, scale and global (or -1: copied before) banks' indices in host
    const int32_t* miss_slot;  // [n]
    const int32_t* miss_row;   // [n]: their rows in the host banks
    const int64_t* miss_n;
    const int64_t* host;       // the banks' addresses
    int bank[3];
};

// the host row of the expert whose slot this step fills, -1 where the slot is up to date
__device__ __forceinline__ int64_t ng_missing(const NgArgs& p, int slot, int lane) {
    const int n = static_cast<int>(ng_uniform(static_cast<int>(*p.miss_n)));
    for (int j = 0; j < n; j += 32) {
        const uint32_t mask = ng_ballot(j + lane < n && p.miss_slot[j + lane < n ? j + lane : 0] == slot);
        if (mask) return ng_uniform(p.miss_row[j + __builtin_ctz(mask)]);
    }
    return -1;
}

// sum[t][j] of R activation rows with the T weight rows of a lane over the bytes [from, to) of their codes, CB at a time.
// wait(), called with the first weights on their way: 0, once the activations are there. FILL: the weights read are stored
// dw (codes) and ds (scales) bytes further
template <bool FILL, int T, int R, int CB, typename W>
__device__ __forceinline__ void ng_sums(const uint8_t* const (&wrow)[T], const uint8_t* const (&srow)[T],
                                        const uint16_t* const* arow, int from, int to, float (&sum)[T][R], const W& wait,
                                        int64_t dw = 0, int64_t ds = 0) {
    constexpr int STEPS = CB / 8;
    int there = 0;
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int j = 0; j < R; ++j) sum[t][j] = 0.f;
    for (int at = from; at < to; at += CB) {
        ng_vec<CB / 16> q[T][4];  // [weight row][word of 16 bytes], indexed by the 32 columns they hold
        ng_vec<(STEPS + 3) / 4> sc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
#pragma unroll
            for (int i = 0; i < CB / 16; ++i) {
                const uint4 v = *reinterpret_cast<const uint4*>(wrow[t] + at + 16 * i);
                q[t][0][i] = v.x;
                q[t][1][i] = v.y;
                q[t][2][i] = v.z;
                q[t][3][i] = v.w;
                if (FILL) *reinterpret_cast<uint4*>(const_cast<uint8_t*>(wrow[t] + at + 16 * i + dw)) = v;
            }
            const uint8_t* const s = srow[t] + at / 8;
#pragma unroll
            for (int i = 0; i < (STEPS + 3) / 4; ++i) {
                sc[t][i] = 4 * i + 4 <= STEPS ? *reinterpret_cast<const ng_u32u*>(s + 4 * i)
                                              : *reinterpret_cast<const uint16_t*>(s + 4 * i);
                if (FILL) {
                    uint8_t* const to_slot = const_cast<uint8_t*>(s + 4 * i + ds);
                    if (4 * i + 4 <= STEPS) *reinterpret_cast<ng_u32u*>(to_slot) = sc[t][i];
                    else *reinterpret_cast<uint16_t*>(to_slot) = static_cast<uint16_t>(sc[t][i]);
                }
            }
        }
        if (at == from) there = wait();
// 32 columns, their words picked by a register index: unrolled, the code would not fit the instruction cache
#pragma clang loop unroll(disable)
        for (int i = 0; i < CB / 16; ++i) {
            uint32_t a[R][16];
            const int64_t off = 2 * at + 32 * i + there;
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const ng_const p = (ng_const)(arow[j] + off);
#pragma unroll
                for (int d = 0; d < 16; ++d) a[j][d] = p[d];
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {  // the 16 columns of a scale
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    uint32_t w0[4], w1[4];
                    ng_codes(q[t][2 * h][i], w0);
                    ng_codes(q[t][2 * h + 1][i], w1);
                    const int k = 2 * i + h;
                    const float f = ng_e4m3((sc[t][k / 4] >> (8 * (k % 4))) & 0xFFu);
#pragma unroll
                    for (int j = 0; j < R; ++j) {
                        const uint32_t* const x = a[j] + 8 * h;
                        float d = 0.f;
#pragma unroll
                        for (int o = 0; o < 2; ++o) {  // the activations in ng_codes' order
                            const uint32_t* const y = x + 4 * o;
                            const uint32_t* const w = o ? w1 : w0;
                            d = ng_dot2((y[0] & 0xFFFFu) | (y[1] << 16), w[0], d);
                            d = ng_dot2((y[2] & 0xFFFFu) | (y[3] << 16), w[1], d);
                            d = ng_dot2((y[0] >> 16) | (y[1] & 0xFFFF0000u), w[2], d);
                            d = ng_dot2((y[2] >> 16) | (y[3] & 0xFFFF0000u), w[3], d);
                        }
                        sum[t][j] = __builtin_fmaf(d, f, sum[t][j]);
                    }
                }
            }
        }
    }
}

// a token's last program over these 32 rows adds up its routes, in order in fp32 and rounded to bf16, then the gated shared
// expert (kernel/triton/moe_shared_gate.py: _gate_sum_mul_add_kernel's arithmetic)
__device__ __forceinline__ void ng_epilogue(const NgArgs& p, const int (&routes)[2], int have, int block, int lane) {
    const int n = block * 32 + lane;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= have) return;
        const int token = static_cast<int>(ng_uniform(routes[j] / p.top_k));
        int* const count = p.done + token * p.nblocks + block;
        int before = 0;
        if (lane == 0) before = __hip_atomic_fetch_add(count, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (ng_uniform(before) != p.top_k - 1) continue;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (lane == 0) __hip_atomic_store(count, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (n >= p.N) continue;
        const uint16_t* const o = p.out + static_cast<int64_t>(token) * p.top_k * p.so + n;
        uint16_t v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = *reinterpret_cast<const volatile uint16_t*>(o + (k < p.top_k ? k : 0) * p.so);
        const float shared = ng_bf16_to_f32(p.shared[static_cast<int64_t>(token) * p.N + n]), gate = p.gate[token];
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc = k < p.top_k ? acc + ng_bf16_to_f32(v[k]) : acc;
        p.eout[static_cast<int64_t>(token) * p.N + n] =
            ng_f32_to_bf16(__builtin_fmaf(gate, shared, ng_bf16_to_f32(ng_f32_to_bf16(acc))));
    }
}

// the routes of r's expert that a program computes: r and the next one. How many, 0 where the route before computes r too
__device__ __forceinline__ int ng_routes(const NgArgs& p, int r, int id, int lane, int (&routes)[2]) {
    int have = 0, before = 0;
    routes[0] = routes[1] = r;
#pragma unroll
    for (int j = 0; j < kNgWords; ++j) {
        const int i = 32 * j + lane;
        if (32 * j >= p.routes || have == 2) break;
        uint32_t mask = ng_ballot(i < p.routes && p.ids[i < p.routes ? i : 0] == id);
        if (32 * j <= r) {
            const uint32_t earlier = r - 32 * j > 31 ? 0xFFFFFFFFu : (1u << (r - 32 * j)) - 1u;
            before += __builtin_popcount(mask & earlier);
            mask &= ~earlier;
            if (r - 32 * j <= 31 && before % 2 != 0) return 0;
        }
        for (; mask != 0 && have < 2; mask &= mask - 1, ++have)
            if (have == 1) routes[1] = 32 * j + __builtin_ctz(mask);
    }
    return have;
}

// 32 output columns of R routes of an expert. CB: the bytes of a row's codes read at a time (2 CB columns, CB / 8 of its
// scales); KW waves over K, their sums added in wave order through lds [KW][T * 2][32]. ACT: a lane has a gate row and the
// up row N further, stored as silu(gate) * up.
template <bool ACT, int KW, int CB, int R, bool FILL, typename W>
__device__ __forceinline__ void ng_tile(const NgArgs& p, const int (&routes)[2], int id, int block, int warp, int lane,
                                        float* lds, const W& wait, int64_t from_row = -1) {
    constexpr int T = ACT ? 2 : 1;
    const int n = block * 32 + lane;
    // an expert without a slot (the dummy steps of a graph capture): any slot will do
    const int slot = p.map ? (p.map[id] > 0 ? p.map[id] : 0) : id;
    const int row = n < p.N ? n : p.N - 1;
    const uint8_t *wrow[T], *srow[T];
    float g[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        wrow[t] = p.packed + slot * p.spe + (row + t * p.N) * p.spn;
        srow[t] = p.scale + slot * p.sse + (row + t * p.N) * p.ssn;
        g[t] = p.glob[slot * p.sge + row + t * p.N];
    }
    int64_t dw = 0, ds = 0;
    if (FILL) {  // host and slot rows share one layout
        const int64_t codes = p.packed - reinterpret_cast<const uint8_t*>(p.host[p.bank[0]]) + (slot - from_row) * p.spe;
        const int64_t scales = p.scale - reinterpret_cast<const uint8_t*>(p.host[p.bank[1]]) + (slot - from_row) * p.sse;
        dw = codes, ds = scales;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            wrow[t] -= codes;
            srow[t] -= scales;
            if (p.bank[2] >= 0) {
                g[t] = reinterpret_cast<const float*>(p.host[p.bank[2]])[from_row * p.sge + row + t * p.N];
                const_cast<float*>(p.glob)[slot * p.sge + row + t * p.N] = g[t];
            }
        }
    }
    const int part = (p.K / (2 * CB) + KW - 1) / KW * CB;
    const int from = warp * part, to = from + part < p.K / 2 ? from + part : p.K / 2;
    const uint16_t* arow[R];
#pragma unroll
    for (int j = 0; j < R; ++j) arow[j] = p.a + ng_uniform(routes[j] / p.row_div) * p.sa;
    float sum[T][R];
    ng_sums<FILL, T, R, CB>(wrow, srow, arow, from, to, sum, wait, dw, ds);
    auto store = [&](int route, const float (&s)[T]) {
        if (n >= p.N) return;
        const float w = p.tw ? p.tw[route] : 1.0f;
        uint16_t* const o = p.out + route * p.so + n;
        if constexpr (ACT) *o = ng_silu_mul(s[0] * g[0] * w, s[1] * g[1] * w);
        else *o = ng_f32_to_bf16(s[0] * g[0] * w);
    };
    float s[T];
    if constexpr (KW > 1) {
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int j = 0; j < R; ++j) lds[(warp * T * 2 + t * 2 + j) * 32 + lane] = sum[t][j];
        __syncthreads();
        if (warp >= R) return;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            s[t] = lds[(t * 2 + warp) * 32 + lane];
#pragma unroll
            for (int q = 1; q < KW; ++q) s[t] += lds[(q * T * 2 + t * 2 + warp) * 32 + lane];
        }
        store(routes[warp], s);
    } else {
#pragma unroll
        for (int j = 0; j < R; ++j) {
#pragma unroll
            for (int t = 0; t < T; ++t) s[t] = sum[t][j];
            store(routes[j], s);
        }
    }
}

// the tile of one or two routes; MISS: of an expert that may have to come from host memory
template <bool ACT, int KW, int CB, bool MISS, typename W>
__device__ __forceinline__ void ng_tiles(const NgArgs& p, const int (&routes)[2], int have, int id, int block, int warp,
                                         int lane, float* lds, const W& there) {
    if (MISS) {
        const int64_t row = ng_missing(p, id, lane);
        if (row >= 0) {
            if (have == 2) ng_tile<ACT, KW, CB, 2, true>(p, routes, id, block, warp, lane, lds, there, row);
            else ng_tile<ACT, KW, CB, 1, true>(p, routes, id, block, warp, lane, lds, there, row);
            return;
        }
    }
    if (have == 2) ng_tile<ACT, KW, CB, 2, false>(p, routes, id, block, warp, lane, lds, there);
    else ng_tile<ACT, KW, CB, 1, false>(p, routes, id, block, warp, lane, lds, there);
}

template <bool ACT, int KW, int CB, bool MISS>
__global__ void __launch_bounds__(32 * KW) nvfp4_grouped_kernel(NgArgs p) {
    if (blockIdx.x * KW < 16) ft_code_warm<CB + 500 * MISS>(ft_code_here(), 32768, blockIdx.x * KW * 32 + threadIdx.x, 512);
    __shared__ float lds[KW * (ACT ? 2 : 1) * 2 * 32];
    const int warp = KW == 1 ? 0 : static_cast<int>(ng_uniform(threadIdx.x / 32)), lane = threadIdx.x % 32;
    const int r = blockIdx.x / p.nblocks, block = blockIdx.x % p.nblocks, id = p.ids[r];
    int routes[2];
    const int have = ng_routes(p, r, id, lane, routes);
    if (have == 0) return;
    const auto there = [] { return 0; };
    ng_tiles<ACT, KW, CB, MISS>(p, routes, have, id, block, warp, lane, lds, there);
    if (KW == 1 && p.done) ng_epilogue(p, routes, have, block, lane);
}

// Both projections in one launch, bit for bit: the programs of gate | up, then the down projection's, 8 of whose blocks
// make a program (138 registers a lane: ten waves a SIMD).
// Those have their weights on their way to the registers while they wait for the activations of their own route: ready[r]
// counts the programs of gate | up that computed route r (and the route computed with it), then those of the down
// projection that have read them; the last one clears it. Programs start in order: those waited for are running already
template <int CB, bool MISS>
__global__ void __launch_bounds__(256) nvfp4_experts_kernel(NgArgs up, NgArgs down, int* ready) {
    if (blockIdx.x < 2) ft_code_warm<1000 + CB + 500 * MISS>(ft_code_here(), 32768, blockIdx.x * 256 + threadIdx.x, 512);
    __shared__ float lds[8 * 2 * 2 * 32];
    const int warp = static_cast<int>(ng_uniform(threadIdx.x / 32)), lane = threadIdx.x % 32;
    const int ups = up.routes * up.nblocks, wide = (down.nblocks + 7) / 8, b = blockIdx.x;
    const bool second = b >= ups;
    const int r = second ? (b - ups) / wide : b / up.nblocks, id = up.ids[r];
    int routes[2];
    const int have = ng_routes(up, r, id, lane, routes);
    if (have == 0) return;
    int* const count = ready + r;
    if (!second) {
        const auto there = [] { return 0; };
        ng_tiles<true, 8, 128, MISS>(up, routes, have, id, b % up.nblocks, warp, lane, lds, there);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (threadIdx.x == 0) __hip_atomic_fetch_add(count, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        return;
    }
    const int block = (b - ups) % wide * 8 + warp;
    const auto there = [&] {
        if (threadIdx.x == 0) {
            while (__hip_atomic_load(count, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < up.nblocks) __builtin_amdgcn_s_sleep(1);
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        int zero = 0;
#if FT_NG_GFX11
        // the activations are read through the constant address space, whose loads may move up: not over this
        __asm__ volatile("" : "+s"(zero) : : "memory");
#endif
        return zero;
    };
    ng_tiles<false, 1, CB, MISS>(down, routes, have, id, block, 0, lane, lds, there);
    if (block < down.nblocks) ng_epilogue(down, routes, have, block, lane);
    __syncthreads();
    if (threadIdx.x == 0 && __hip_atomic_fetch_add(count, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == up.nblocks + wide - 1)
        __hip_atomic_store(count, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

struct Nvfp4Grouped {
    template <typename T>
    static T* ptr(const tvm::ffi::TensorView& t) { return static_cast<T*>(t.data_ptr()); }

// a projection's operands. N: the rows of a route's output (gate | up: half the weight's); strides in elements of each tensor
#define FT_NG_OPERANDS(P)                                                                                               \
    tvm::ffi::TensorView P##a, tvm::ffi::TensorView P##packed, tvm::ffi::TensorView P##scale, tvm::ffi::TensorView P##glob, \
        tvm::ffi::TensorView P##tw, bool P##weighted, tvm::ffi::TensorView P##ids, tvm::ffi::TensorView P##map,        \
        bool P##mapped, tvm::ffi::TensorView P##out, tvm::ffi::TensorView P##shared, tvm::ffi::TensorView P##gate,     \
        tvm::ffi::TensorView P##eout, tvm::ffi::TensorView P##done, int P##top_k, int P##routes, int P##row_div, int P##N, \
        int P##K, int64_t P##sa, int64_t P##spe, int64_t P##spn, int64_t P##sse, int64_t P##ssn, int64_t P##sge, int64_t P##so, \
        tvm::ffi::TensorView P##mslot, tvm::ffi::TensorView P##mrow, tvm::ffi::TensorView P##mn, tvm::ffi::TensorView P##host, \
        int P##b0, int P##b1, int P##b2
#define FT_NG_PASS(P)                                                                                              \
    P##a, P##packed, P##scale, P##glob, P##tw, P##weighted, P##ids, P##map, P##mapped, P##out, P##shared, P##gate, \
        P##eout, P##done, P##top_k, P##routes, P##row_div, P##N, P##K, P##sa, P##spe, P##spn, P##sse, P##ssn, P##sge, P##so, \
        P##mslot, P##mrow, P##mn, P##host, P##b0, P##b1, P##b2

    static NgArgs args(FT_NG_OPERANDS()) {
        using namespace host;
        RuntimeCheck(routes >= 1 && routes <= 32 * kNgWords, "grouped NVFP4 GEMM: 1-256 routes");
        RuntimeCheck(top_k == 0 || (top_k <= 8 && routes % top_k == 0 && done.size(0) >= routes / top_k * int64_t{(N + 31) / 32}),
                     "grouped NVFP4 GEMM: the epilogue's operands");
        return NgArgs{ptr<const uint16_t>(a), ptr<const uint8_t>(packed), ptr<const uint8_t>(scale), ptr<const float>(glob),
                      weighted ? ptr<const float>(tw) : nullptr, ptr<const int32_t>(ids),
                      mapped ? ptr<const int32_t>(map) : nullptr, ptr<uint16_t>(out), ptr<const uint16_t>(shared),
                      ptr<const float>(gate), ptr<uint16_t>(eout), top_k ? ptr<int>(done) : nullptr, top_k, routes, row_div,
                      N, K, (N + 31) / 32, sa, spe, spn, sse, ssn, sge, so, ptr<const int32_t>(mslot),
                      ptr<const int32_t>(mrow), ptr<const int64_t>(mn), ptr<const int64_t>(host), {b0, b1, b2}};
    }

    static void run(FT_NG_OPERANDS(), bool act, int kw, int cb) {
        using namespace host;
        RuntimeCheck(K % (2 * cb) == 0 && (top_k == 0 || (!act && kw == 1)), "grouped NVFP4 GEMM: tiles");
        const NgArgs p = args(FT_NG_PASS());
        auto launch = LaunchKernel(routes * p.nblocks, 32 * kw, a.device());
#define FT_NG(ACT, KW, CB)                              \
    if (act == ACT && kw == KW && cb == CB) {           \
        if (b0 >= 0) launch(nvfp4_grouped_kernel<ACT, KW, CB, true>, p); \
        else launch(nvfp4_grouped_kernel<ACT, KW, CB, false>, p);        \
        return;                                         \
    }
        FT_NG(true, 8, 64)
        FT_NG(false, 1, 80) FT_NG(false, 1, 96) FT_NG(false, 1, 112) FT_NG(false, 1, 128) FT_NG(false, 1, 144)
        FT_NG(false, 1, 160) FT_NG(false, 1, 176)
#undef FT_NG
        RuntimeCheck(false, "grouped NVFP4 GEMM: no such tiles");
    }

    // ready [routes], zero between two launches; cb: the down projection's
    static void run_both(FT_NG_OPERANDS(u), FT_NG_OPERANDS(d), tvm::ffi::TensorView ready, int cb) {
        using namespace host;
        RuntimeCheck(uK % 128 == 0 && dK % (2 * cb) == 0 && dtop_k > 0 && uroutes == droutes && ready.size(0) >= uroutes &&
                         ptr<int32_t>(uids) == ptr<int32_t>(dids), "NVFP4 experts: operands");
        const NgArgs up = args(FT_NG_PASS(u)), down = args(FT_NG_PASS(d));
        auto launch = LaunchKernel(up.routes * (up.nblocks + (down.nblocks + 7) / 8), 256, ua.device());
#define FT_NG(CB)                                                   \
    if (cb == CB) {                                                 \
        if (ub0 >= 0) launch(nvfp4_experts_kernel<CB, true>, up, down, ptr<int>(ready)); \
        else launch(nvfp4_experts_kernel<CB, false>, up, down, ptr<int>(ready));         \
        return;                                                     \
    }
        FT_NG(112) FT_NG(128) FT_NG(144)
#undef FT_NG
        RuntimeCheck(false, "NVFP4 experts: no such tiles");
    }
#undef FT_NG_OPERANDS
#undef FT_NG_PASS
};

}  // namespace
