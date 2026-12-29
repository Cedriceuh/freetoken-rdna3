// Included after int8_gemm_wmma.cuh, int8_gemv_exact.cuh and code_warm.cuh (kernel/moe_front.py).
//
// FREETOKEN_MOE_FRONT: all that a decode MoE layer computes beside its routed experts, in one launch: the router's logits
// (bf16 weight) with their softmax top-k, the shared expert (int8 gate | up with its activation, int8 down) and its gate.
//
// On a cache that does not hold every expert (run_admit) the program that ends the routing also gives the picked experts
// their slots, while the others compute the shared expert: kernel/triton/ensure_copy.py's admission, the same slots,
// victims, plan and clock.
//
// Programs of 16 waves in four groups, in this order: the router's logits (32 experts each), gate | up (16 activation
// columns each), the top-k with the shared gate (a wave a row), the down projection (256 rows each). The last two wait
// for the counts of the first two; programs start in order, so those waited for are always running already. The last
// program to finish clears the counts for the next launch (stream order).
//
// Every sum is over the same pieces of K in the same order at every row count, so a row's results depend neither on the
// other rows of the step nor on how many there are. The int8 projections have int8_gemm_wmma_kernel<1, 16, *, *>'s and
// <1, 4, *, *>'s bits.
namespace {

constexpr int kMfThreads = 512;
constexpr int kMfHidden = 2048, kMfExperts = 256, kMfTopk = 8;
constexpr int kMfStripes = 128;  // FREETOKEN_MOE_ENSURE_STRIPES

struct MfAdmit {          // none without slot_of_id
    int* slot_of_id;      // [layers * E] -1: not in the cache
    int* id_of_slot;      // [slots]
    int64_t* usage;       // [slots]
    int64_t* step;
    int* src;             // the plan: the missing experts, their slots, their count
    int* dst;
    int64_t* count;
    int slots, base, bonus;
};

struct MfArgs {
    const uint16_t* x;       // [M, HD] the block's input
    const uint16_t* router;  // [E, HD]
    const int8_t* gu;        // [2 I, HD] the shared expert's gate rows, then its up rows
    const float* gus;
    const int8_t* dn;        // [HD, I]
    const float* dns;
    const uint16_t* gw;      // [HD] the shared expert's gate
    uint16_t* logits;        // [M, E]
    uint16_t* act;           // [M, I]
    uint16_t* shared;        // [M, HD] out
    float* gate;             // [M] out
    float* weights;          // [M, topk] out
    int* ids;                // [M, topk] out
    int* sync;               // [4] counts of finished programs, zero between two launches
    int M, I, renorm;
    int64_t sx, srouter, sgu, sdn;
    MfAdmit a;
};

__device__ __forceinline__ void mf_wait(int* count, int target) {
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(count, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

// every thread's stores, device-wide, then the count; the count before, on thread 0
__device__ __forceinline__ int mf_done(int* count) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    return threadIdx.x == 0 ? __hip_atomic_fetch_add(count, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) : -1;
}

__device__ __forceinline__ void mf_last(int* sync, int programs) {
    if (mf_done(sync + 2) == programs - 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) __hip_atomic_store(sync + i, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// 16 weight columns as bf16: loaded, then widened once they are used
struct MfInt8 {
    typedef int8_t type;
    uint4 q;
    __device__ __forceinline__ void load(const int8_t* p) { q = *reinterpret_cast<const uint4*>(p); }
    __device__ __forceinline__ wm_s16 get() const { return wm_widen(q); }
};
struct MfBf16 {
    typedef uint16_t type;
    wm_s16 v;
    __device__ __forceinline__ void load(const uint16_t* p) { v = wm_load_bf16(p); }
    __device__ __forceinline__ wm_s16 get() const { return v; }
};

// two tiles of 16 weight rows (n0 and n1 on) over K 2048, 16 waves over K, MT x 16 activation rows; end(row's index in
// its tile, activation row, the two tiles' sums)
template <typename WT, int MT, typename F>
__device__ __forceinline__ void mf_wide(const MfArgs& p, const typename WT::type* w, int64_t sw, int n0, int n1, float* lds,
                                        const F& end) {
    constexpr int STEPS = kMfHidden / 256, U = MT == 1 ? STEPS : STEPS / 2;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, l16 = lane & 15, hi = lane >> 4;
    const int k0 = warp * (kMfHidden / 16);
    const typename WT::type* const wrow[2] = {w + (n0 + l16) * sw + k0, w + (n1 + l16) * sw + k0};
    wm_f8 acc[2][MT];
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[b][t] = wm_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < STEPS; s += U) {
        WT q[U][2];
        wm_s16 x[U][MT];
#pragma unroll
        for (int u = 0; u < U; ++u) {
#pragma unroll
            for (int b = 0; b < 2; ++b) q[u][b].load(wrow[b] + (s + u) * 16);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const int m = t * 16 + l16;
                x[u][t] = wm_load_bf16(p.x + (m < p.M ? m : p.M - 1) * p.sx + k0 + (s + u) * 16);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const wm_s16 v = q[u][b].get();
#pragma unroll
                for (int t = 0; t < MT; ++t) acc[b][t] = wm_bf16(v, x[u][t], acc[b][t]);
            }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t) __syncthreads();
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
            for (int i = 0; i < 8; ++i) lds[((warp * 2 + b) * 8 + i) * 32 + lane] = acc[b][t][i];
        __syncthreads();
        const int m = t * 16 + l16;
        if (warp < 8 && m < p.M) {
            float s[2];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                s[b] = lds[(b * 8 + warp) * 32 + lane];
#pragma unroll
                for (int q = 1; q < 16; ++q) s[b] += lds[((q * 2 + b) * 8 + warp) * 32 + lane];
            }
            end(2 * warp + hi, m, s[0], s[1]);
        }
    }
}

__device__ __forceinline__ uint32_t mf_max32(uint32_t v) {
    float f = __uint_as_float(v);  // the moves of int8_gemv_exact.cuh, on the bits
    auto step = [&](float o) {
        const uint32_t a = __float_as_uint(f), b = __float_as_uint(o);
        f = __uint_as_float(a > b ? a : b);
    };
    step(dpp_xor<8>(f));
    step(dpp_xor<4>(f));
    step(dpp_xor<2>(f));
    step(dpp_xor<1>(f));
    step(xor16(f));
    return __float_as_uint(f);
}

__device__ __forceinline__ float mf_exp(float x) { return __builtin_amdgcn_exp2f(x * 1.44269502162933349609375f); }

// the stores of every thread of the program, seen by all of them
__device__ __forceinline__ void mf_seen() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

// the step's experts in ids become slots; the oldest slot of a stripe each makes room for the missing ones, or the oldest
// of all where a stripe has none to give
__device__ __forceinline__ void mf_admit(const MfAdmit& a, int* ids, int K, float* room) {
    constexpr int kRoutes = 256, kWays = 16;
    constexpr int64_t kNone = 0x7FFFFFFFFFFFFFFFll;
    int64_t* best = reinterpret_cast<int64_t*>(room);  // [stripes]
    int* q = reinterpret_cast<int*>(best + kMfStripes);
    int *first = q + kRoutes, *gone = first + kRoutes, *slot = gone + kRoutes, *n = slot + kRoutes;  // n: [3]
    const int t = threadIdx.x;
    const int64_t now = *a.step + 1;
    const bool live = t < K;
    const int id = live ? ids[t] + a.base : -1, s = live ? a.slot_of_id[id] : 0;
    if (live) q[t] = id;
    if (t < 3) n[t] = 0;
    __syncthreads();
    if (s < 0) __hip_atomic_store(n, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    if (live && s >= 0) {
        a.usage[s] = now + a.bonus;
        ids[t] = s;
    }
    __syncthreads();
    if (t == 0) *a.step = now;
    if (n[0] == 0) {
        if (t == 0) *a.count = 0;
        return;
    }
    bool lead = s < 0;
    for (int j = 0; j < t && lead; ++j) lead = q[j] != id;
    if (live) first[t] = lead;
    if (lead) __hip_atomic_fetch_add(n + 1, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    if (t < kMfStripes) best[t] = kNone;
    mf_seen();
    const int missing = n[1];
    int rank = 0;
    if (s < 0) {
        for (int j = 0; j < K; ++j) rank += first[j] && q[j] < id;
    }
    if (lead) {
        gone[rank] = id;
        a.src[rank] = id - a.base;
    }
    if (t == 0) *a.count = missing;
    // the hits carry this call's stamp: never victims
    auto oldest = [&](int64_t* to, int taken) {
        int64_t low = kNone;
        for (int c0 = t; c0 < a.slots; c0 += kWays * kMfThreads) {
            int64_t u[kWays];
#pragma unroll
            for (int w = 0; w < kWays; ++w) {
                const int c = c0 + w * kMfThreads;
                u[w] = a.usage[c < a.slots ? c : t];
            }
#pragma unroll
            for (int w = 0; w < kWays; ++w) {
                const int c = c0 + w * kMfThreads;
                bool ok = c < a.slots && u[w] != now + a.bonus;
                for (int i = 0; i < taken && ok; ++i) ok = slot[i] != c;
                const int64_t key = ok ? u[w] << 20 | c : kNone;
                low = key < low ? key : low;
            }
        }
        if (low != kNone) __hip_atomic_fetch_min(to, low, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        __syncthreads();
    };
    bool striped = a.slots > kMfStripes && missing <= kMfStripes;
    if (striped) {
        oldest(best + t % kMfStripes, 0);
        const int i = static_cast<int>(((t - now * 79) % kMfStripes + kMfStripes) % kMfStripes);
        if (t < kMfStripes && i < missing) {
            if (best[t] == kNone) __hip_atomic_store(n + 2, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
            slot[i] = static_cast<int>(best[t] & 0xFFFFF);
        }
        __syncthreads();
        striped = n[2] == 0;
    }
    if (!striped) {
        for (int i = 0; i < missing; ++i) {
            __syncthreads();
            if (t == 0) best[0] = kNone;
            __syncthreads();
            oldest(best, i);
            if (t == 0) slot[i] = static_cast<int>(best[0] & 0xFFFFF);
            __syncthreads();
        }
    }
    if (t < missing) {
        const int to = slot[t], old = a.id_of_slot[to];
        if (old >= 0) a.slot_of_id[old] = -1;
        a.id_of_slot[to] = gone[t];
        a.slot_of_id[gone[t]] = to;
        a.usage[to] = now;
        a.dst[t] = to;
    }
    if (s < 0) ids[t] = slot[rank];
}

// a wave a row: the shared expert's gate, then the row's top-k (softmax over all experts, the lowest id first among
// equal logits, the picked weights renormalized)
__device__ __forceinline__ void mf_route(const MfArgs& p, int m0, int routers, int programs, int routes, float* lds) {
    const int lane = threadIdx.x % 32, m = m0 + threadIdx.x / 32;
    const bool live = m < p.M;
    if (live) {
        uint4 xq[8], wq[8];
#pragma unroll
        for (int i = 0; i < kMfHidden / 256; ++i) {
            xq[i] = *reinterpret_cast<const uint4*>(p.x + m * p.sx + i * 256 + lane * 8);
            wq[i] = *reinterpret_cast<const uint4*>(p.gw + i * 256 + lane * 8);
        }
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kMfHidden / 256; ++i) {
            const uint32_t a[4] = {xq[i].x, xq[i].y, xq[i].z, xq[i].w}, b[4] = {wq[i].x, wq[i].y, wq[i].z, wq[i].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s = __builtin_fmaf(__uint_as_float(a[j] << 16), __uint_as_float(b[j] << 16), s);
                s = __builtin_fmaf(__uint_as_float(a[j] & 0xFFFF0000u), __uint_as_float(b[j] & 0xFFFF0000u), s);
            }
        }
        const float g = wm_sigmoid(lanes32_dpp(s));
        if (lane == 0) p.gate[m] = g;
    }
    mf_wait(p.sync, routers);
    if (live) {
        const uint4 q = *reinterpret_cast<const uint4*>(p.logits + m * kMfExperts + lane * 8);
        const uint32_t w[4] = {q.x, q.y, q.z, q.w};
        uint32_t key[8], top = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t b = i % 2 ? w[i / 2] >> 16 : w[i / 2] & 0xFFFFu;
            if ((b & 0x7FFFu) > 0x7F80u) b = 0xF14Au;  // a NaN as -1e30
            if (b == 0x8000u) b = 0u;
            // the largest key: the largest logit, at its lowest expert id
            key[i] = ((b & 0x8000u ? 0xFFFFu - b : b | 0x8000u) << 16) | (0xFFFFu - (lane * 8 + i));
            top = key[i] > top ? key[i] : top;
        }
        auto value = [](uint32_t k) {
            const uint32_t o = k >> 16;
            return __uint_as_float((o & 0x8000u ? o & 0x7FFFu : 0xFFFFu - o) << 16);
        };
        top = mf_max32(top);
        const float peak = value(top);
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum += mf_exp(value(key[i]) - peak);
        const float denom = lanes32_dpp(sum);
        float picked[kMfTopk], total = 0.f;
        int id[kMfTopk];
#pragma unroll
        for (int k = 0; k < kMfTopk; ++k) {
            id[k] = 0xFFFF - static_cast<int>(top & 0xFFFFu);
            picked[k] = mf_exp(value(top) - peak) / denom;
            total += picked[k];
            uint32_t next = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                key[i] = key[i] == top ? 0u : key[i];
                next = key[i] > next ? key[i] : next;
            }
            if (k + 1 < kMfTopk) top = mf_max32(next);
        }
        if (lane < kMfTopk) {
            float v = picked[0];
            int e = id[0];
#pragma unroll
            for (int k = 1; k < kMfTopk; ++k) {
                v = lane == k ? picked[k] : v;
                e = lane == k ? id[k] : e;
            }
            p.weights[m * kMfTopk + lane] = p.renorm ? v / (total > 0.f ? total : 1.f) : v;
            p.ids[m * kMfTopk + lane] = e;
        }
    }
    if (p.a.slot_of_id != nullptr) {
        const int before = mf_done(p.sync + 3);  // the last of the routing's programs has every row's experts
        if (threadIdx.x == 0) reinterpret_cast<int*>(lds)[0] = before;
        __syncthreads();
        if (reinterpret_cast<int*>(lds)[0] == routes - 1) {
            mf_seen();
            mf_admit(p.a, p.ids, p.M * kMfTopk, lds);
        }
    }
    mf_last(p.sync, programs);
}

// 256 rows of the down projection: a wave 16 of them over the whole of K, whose four parts add up as
// int8_gemm_wmma_kernel<1, 4, *, *>'s waves do. The weights are in registers before the activations are there
template <int MT, int STEPS>
__device__ __forceinline__ void mf_down(const MfArgs& p, int n0, int target, int programs) {
    constexpr int KP = (STEPS + 3) / 4;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, l16 = lane & 15, hi = lane >> 4;
    n0 += warp * 16;
    uint4 wq[STEPS];
#pragma unroll
    for (int s = 0; s < STEPS; ++s) wq[s] = *reinterpret_cast<const uint4*>(p.dn + (n0 + l16) * p.sdn + s * 16);
    mf_wait(p.sync + 1, target);
    wm_f8 sum[MT];
    if (STEPS > 18) {  // the weights fill 128 registers: the activations of a few steps at a time
        constexpr int J = 4 / MT;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            wm_f8 acc[MT];
#pragma unroll
            for (int t = 0; t < MT; ++t) acc[t] = wm_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j0 = 0; j0 < KP; j0 += J) {
                wm_s16 x[J][MT];
#pragma unroll
                for (int j = 0; j < J; ++j)
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        const int m = t * 16 + l16, s = q * KP + j0 + j;
                        if (s < STEPS) x[j][t] = wm_load_bf16(p.act + (m < p.M ? m : p.M - 1) * p.I + s * 16);
                    }
#pragma unroll
                for (int j = 0; j < J; ++j) {
                    const int s = q * KP + j0 + j;
                    if (s >= STEPS) continue;
                    const wm_s16 v = wm_widen(wq[s]);
#pragma unroll
                    for (int t = 0; t < MT; ++t) acc[t] = wm_bf16(v, x[j][t], acc[t]);
                }
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) sum[t] = q ? sum[t] + acc[t] : acc[t];
        }
    } else {
    constexpr int QS = MT == 1 ? 4 : 1;  // parts whose activations are loaded together
#pragma unroll
    for (int q0 = 0; q0 < 4; q0 += QS) {
        wm_s16 x[QS * KP][MT];
#pragma unroll
        for (int j = 0; j < QS * KP; ++j)
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const int m = t * 16 + l16;
                if (q0 * KP + j < STEPS) x[j][t] = wm_load_bf16(p.act + (m < p.M ? m : p.M - 1) * p.I + (q0 * KP + j) * 16);
            }
#pragma unroll
        for (int q = 0; q < QS; ++q) {
            wm_f8 acc[MT];
#pragma unroll
            for (int t = 0; t < MT; ++t) acc[t] = wm_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < KP; ++j) {
                const int s = (q0 + q) * KP + j;
                if (s >= STEPS) continue;
                const wm_s16 v = wm_widen(wq[s]);
#pragma unroll
                for (int t = 0; t < MT; ++t) acc[t] = wm_bf16(v, x[q * KP + j][t], acc[t]);
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) sum[t] = q0 + q ? sum[t] + acc[t] : acc[t];
        }
    }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n = n0 + 2 * i + hi;
        const float sc = p.dns[n];
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const int m = t * 16 + l16;
            if (m < p.M) p.shared[m * kMfHidden + n] = wm_f32_to_bf16(sum[t][i] * sc);
        }
    }
    mf_last(p.sync, programs);
}

template <int MT, int STEPS>
__global__ void __launch_bounds__(kMfThreads) moe_front_kernel(MfArgs p) {
    const uint64_t code = ft_code_here();
    __shared__ float lds[16 * 2 * 8 * 32];
    constexpr int nr = kMfExperts / 32, ng = STEPS, nd = kMfHidden / 256;
    int b = blockIdx.x;
    if (b < nr) {
        mf_wide<MfBf16, MT>(p, p.router, p.srouter, b * 32, b * 32 + 16, lds, [&](int n, int m, float s0, float s1) {
            p.logits[m * kMfExperts + b * 32 + n] = wm_f32_to_bf16(s0);
            p.logits[m * kMfExperts + b * 32 + 16 + n] = wm_f32_to_bf16(s1);
        });
        mf_done(p.sync);
        return;
    }
    b -= nr;
    if (b < ng) {
        mf_wide<MfInt8, MT>(p, p.gu, p.sgu, b * 16, p.I + b * 16, lds, [&](int n, int m, float s0, float s1) {
            const int c = b * 16 + n;
            const float g = wm_bf16_to_f32(wm_f32_to_bf16(s0 * p.gus[c]));
            const float u = wm_bf16_to_f32(wm_f32_to_bf16(s1 * p.gus[p.I + c]));
            p.act[m * p.I + c] = wm_f32_to_bf16(g * wm_sigmoid(g) * u);
        });
        mf_done(p.sync + 1);
        return;
    }
    b -= ng;
    if (b == MT) ft_code_warm<MT * 100 + STEPS>(code, 25600, threadIdx.x, kMfThreads);  // while it would only wait
    if (b < MT) return mf_route(p, b * 16, nr, MT + nd, MT, lds);
    mf_down<MT, STEPS>(p, (b - MT) * 256, ng, MT + nd);
}

struct MoeFront {
    template <typename T>
    static T* ptr(const tvm::ffi::TensorView& t) { return static_cast<T*>(t.data_ptr()); }

    static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView router, tvm::ffi::TensorView gu, tvm::ffi::TensorView gus,
                    tvm::ffi::TensorView dn, tvm::ffi::TensorView dns, tvm::ffi::TensorView gw, tvm::ffi::TensorView logits,
                    tvm::ffi::TensorView act, tvm::ffi::TensorView shared, tvm::ffi::TensorView gate,
                    tvm::ffi::TensorView weights, tvm::ffi::TensorView ids, tvm::ffi::TensorView sync, bool renorm) {
        launch(x, router, gu, gus, dn, dns, gw, logits, act, shared, gate, weights, ids, sync, renorm, MfAdmit{});
    }

    // the ids come back as the slots of a cache that may not hold every expert
    static void run_admit(tvm::ffi::TensorView x, tvm::ffi::TensorView router, tvm::ffi::TensorView gu, tvm::ffi::TensorView gus,
                          tvm::ffi::TensorView dn, tvm::ffi::TensorView dns, tvm::ffi::TensorView gw, tvm::ffi::TensorView logits,
                          tvm::ffi::TensorView act, tvm::ffi::TensorView shared, tvm::ffi::TensorView gate,
                          tvm::ffi::TensorView weights, tvm::ffi::TensorView ids, tvm::ffi::TensorView sync, bool renorm,
                          tvm::ffi::TensorView slot_of_id, tvm::ffi::TensorView id_of_slot, tvm::ffi::TensorView usage,
                          tvm::ffi::TensorView step, tvm::ffi::TensorView src, tvm::ffi::TensorView dst,
                          tvm::ffi::TensorView count, int base, int bonus) {
        const int slots = static_cast<int>(id_of_slot.size(0)), K = static_cast<int>(x.size(0)) * kMfTopk;
        host::RuntimeCheck(slots >= 2 * K && slots < 1 << 20 && usage.size(0) == slots && base >= 0 &&
                               slot_of_id.size(0) >= base + kMfExperts && src.size(0) >= K && dst.size(0) >= K && bonus >= 0,
                           "moe front: the expert cache's shapes");
        for (const auto* t : {&slot_of_id, &id_of_slot, &usage, &src, &dst}) {
            host::RuntimeCheck(t->ndim() == 1 && t->stride(0) == 1, "moe front: the expert cache's arrays in one piece");
        }
        launch(x, router, gu, gus, dn, dns, gw, logits, act, shared, gate, weights, ids, sync, renorm,
               MfAdmit{ptr<int>(slot_of_id), ptr<int>(id_of_slot), ptr<int64_t>(usage), ptr<int64_t>(step), ptr<int>(src),
                       ptr<int>(dst), ptr<int64_t>(count), slots, base, bonus});
    }

    static void launch(tvm::ffi::TensorView x, tvm::ffi::TensorView router, tvm::ffi::TensorView gu, tvm::ffi::TensorView gus,
                       tvm::ffi::TensorView dn, tvm::ffi::TensorView dns, tvm::ffi::TensorView gw, tvm::ffi::TensorView logits,
                       tvm::ffi::TensorView act, tvm::ffi::TensorView shared, tvm::ffi::TensorView gate,
                       tvm::ffi::TensorView weights, tvm::ffi::TensorView ids, tvm::ffi::TensorView sync, bool renorm,
                       const MfAdmit& a) {
        using namespace host;
        for (const auto* t : {&x, &router, &gu, &dn, &logits, &act, &shared}) {
            RuntimeCheck(t->ndim() == 2 && t->stride(1) == 1 && reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                         "moe front: rows of unit stride, 16-byte aligned");
        }
        const int M = static_cast<int>(x.size(0)), I = static_cast<int>(dn.size(1));
        RuntimeCheck(M >= 1 && M <= 32 && x.size(1) == kMfHidden && x.stride(0) % 8 == 0, "moe front: 1-32 rows of 2048");
        RuntimeCheck(router.size(0) == kMfExperts && router.size(1) == kMfHidden && router.stride(0) % 8 == 0,
                     "moe front: 256 experts");
        RuntimeCheck(gu.size(0) == 2 * I && gu.size(1) == kMfHidden && gu.stride(0) % 16 == 0 && dn.size(0) == kMfHidden &&
                     dn.stride(0) % 16 == 0 && gus.size(0) == 2 * I && dns.size(0) == kMfHidden && gw.size(0) == kMfHidden,
                     "moe front: the shared expert's shapes");
        RuntimeCheck(logits.size(0) == M && logits.stride(0) == kMfExperts && act.size(0) == M && act.stride(0) == I &&
                     shared.size(0) == M && shared.stride(0) == kMfHidden && gate.size(0) == M && weights.size(0) == M &&
                     weights.stride(0) == kMfTopk && ids.size(0) == M && ids.stride(0) == kMfTopk && sync.size(0) == 4,
                     "moe front: the outputs' shapes");
        const MfArgs p{ptr<const uint16_t>(x), ptr<const uint16_t>(router), ptr<const int8_t>(gu), ptr<const float>(gus),
                       ptr<const int8_t>(dn), ptr<const float>(dns), ptr<const uint16_t>(gw), ptr<uint16_t>(logits),
                       ptr<uint16_t>(act), ptr<uint16_t>(shared), ptr<float>(gate), ptr<float>(weights), ptr<int>(ids),
                       ptr<int>(sync), M, I, static_cast<int>(renorm), x.stride(0), router.stride(0), gu.stride(0),
                       dn.stride(0), a};
        const int mt = M <= 16 ? 1 : 2;
        auto go = LaunchKernel(kMfExperts / 32 + I / 16 + mt + kMfHidden / 256, kMfThreads, x.device());
        if (I == 288) go(mt == 1 ? moe_front_kernel<1, 18> : moe_front_kernel<2, 18>, p);
        else if (I == 224) go(mt == 1 ? moe_front_kernel<1, 14> : moe_front_kernel<2, 14>, p);
        else if (I == 512) go(mt == 1 ? moe_front_kernel<1, 32> : moe_front_kernel<2, 32>, p);
        else RuntimeCheck(false, "moe front: no such shared expert");
    }
};

}  // namespace
