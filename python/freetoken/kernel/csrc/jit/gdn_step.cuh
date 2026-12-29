// Included after int8_gemm_wmma.cuh, int8_gemv_exact.cuh and code_warm.cuh (kernel/gdn_step.py).
//
// FREETOKEN_GDN_STEP: a decode step of a GatedDeltaNet layer in one launch: the int8 input projection, the causal
// convolution, the gated delta rule, the gated RMS norm and the int8 output projection, for B requests of m rows each.
//
// The recurrent state S [V, K] of a head is large (64 KB in fp32) and a row changes it by a rank-1 term,
//     S_j = exp(g_j) S_(j-1) + v'_j k_j^T,   v'_j = beta_j (v_j - S~_j k_j),   o_j = S_j q_j,
// so the rows' terms (k_j, v'_j, exp(g_j)) are kept beside the state instead of a copy of the state after every row. A
// step reads S once and gets every d_j = S~_j k_j and o_j from S k, S q and the products of the rows' keys and queries.
// The terms of the rows a request kept are folded into S when they no longer fit in their CAP places; undoing the rows
// it did not keep is a matter of a count (gdn_step_commit). The convolution's inputs are kept the same way, in a ring.
//
// Programs of 8 waves in this order: b | a's columns, one a head pair and request (the state's), the other projected
// columns, the output projection (16 columns each). A state program waits for its columns, an output program for the
// heads; the state programs are few enough (run()) never to keep the ones they wait for from starting.
//
// Every sum is over the same pieces in the same order at every row count: a row's results do not depend on the others.
namespace {

constexpr int kGsThreads = 256, kGsHidden = 2048, kGsDim = 128;
constexpr int kGsCap = 12, kGsRows = 6, kGsRing = 16;  // terms a slot keeps at most, rows a request, the ring's rows

struct GsState {              // one layer's
    float* state;             // [slots, HV, 128 (V), 128 (K)]
    uint16_t* conv;           // [slots, CONV, 3] the inputs before the first row, for a slot whose ring is not in use
    float* pk;                // [slots, HK, 128, CAP] the terms: k, normed
    float* pv;                // [slots, HV, 128, CAP] v'
    float* pg;                // [slots, HV, CAP] exp(g)
    uint16_t* ring;           // [slots, CONV, RING]
};

struct GsArgs {
    const uint16_t* x;        // [M, HD]
    const int8_t* in;         // [N, HD]: q | k | v | z | b | a
    const float* ins;
    const int8_t* out;        // [HD, HV * 128]
    const float* outs;
    const uint16_t* cw;       // [CONV, 4] the convolution's taps, oldest first
    const float* a_log;       // [HV]
    const float* dt;          // [HV]
    const uint16_t* nw;       // [128] the norm's weight
    GsState s;
    const int* ctl;           // [slots, 4]: terms kept, ring position of the next row, ring in use, 0
    const int* slots;         // [B]
    uint16_t* proj;           // [M, SP]
    uint16_t* act;            // [M, HV * 128]
    uint16_t* y;              // [M, HD] out
    int* sync;                // counts of finished programs, zero between two launches
    int B, m, M, MB, N, sp, cap, silu;
    int64_t sx, sin, sout;
    float scale, eps;
};

__device__ __forceinline__ int gs_load(const int* p) {
    return __hip_atomic_load(const_cast<int*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ int gs_done(int* count) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    return threadIdx.x == 0 ? __hip_atomic_fetch_add(count, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) : -1;
}

// no load moves across it: keeps the registers of an unrolled loop to those of one of its pieces
__device__ __forceinline__ void gs_piece() {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    __builtin_amdgcn_sched_barrier(0);
#endif
}

// the value exists from here on
__device__ __forceinline__ void gs_here(float& x) {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    __asm__ volatile("" : "+v"(x));
#endif
}

// p[k] for the same p on every thread: one register of address instead of two
__device__ __forceinline__ uint16_t gs_at(const uint16_t* p, int k) {
    return *reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(p) + static_cast<uint64_t>(static_cast<uint32_t>(k) * 2u));
}

__device__ __forceinline__ float gs_exp(float x) { return __builtin_amdgcn_exp2f(x * 1.44269502162933349609375f); }

// 16 of the input projection's columns for MT x 16 rows, 8 waves over K (int8_gemm_wmma_kernel<1, 8, MT, 4>'s sums)
template <int MT>
__device__ __forceinline__ void gs_in(const GsArgs& p, int n0, int m0, float* lds) {
    constexpr int KP = kGsHidden / 8;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, l16 = lane & 15, hi = lane >> 4;
    const int8_t* wrow = p.in + (n0 + l16 < p.N ? n0 + l16 : p.N - 1) * p.sin + warp * KP;
    const uint16_t* arow[MT];
    wm_f8 acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = m0 + t * 16 + l16;
        arow[t] = p.x + (m < p.M ? m : p.M - 1) * p.sx + warp * KP;
        acc[t] = wm_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
#pragma unroll
    for (int s = 0; s < KP / 16; s += 4) {
        gs_piece();
        uint4 wq[4];
        wm_s16 x[4][MT];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            wq[u] = *reinterpret_cast<const uint4*>(wrow + (s + u) * 16);
#pragma unroll
            for (int t = 0; t < MT; ++t) x[u][t] = wm_load_bf16(arow[t] + (s + u) * 16);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const wm_s16 q = wm_widen(wq[u]);
#pragma unroll
            for (int t = 0; t < MT; ++t) acc[t] = wm_bf16(q, x[u][t], acc[t]);
        }
    }
    const int n = n0 + 2 * warp + hi;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t) __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) lds[(warp * 8 + i) * 32 + lane] = acc[t][i];
        __syncthreads();
        const int m = m0 + t * 16 + l16;
        float s = lds[warp * 32 + lane];
#pragma unroll
        for (int q = 1; q < 8; ++q) s += lds[(q * 8 + warp) * 32 + lane];
        if (n < p.N && m < p.M) p.proj[m * p.sp + n] = wm_f32_to_bf16(s * p.ins[n]);
    }
}

// 16 rows of the output projection for MT x 16 rows: the weights are in registers before the heads are there
template <int HK, int MT>
__device__ __forceinline__ void gs_out(const GsArgs& p, int n0, int m0, float* lds) {
    constexpr int STEPS = 2 * HK, U = (HK > 9 ? 4 : 6) / MT;  // 32 steps of weights already take 128 registers
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, l16 = lane & 15, hi = lane >> 4;
    const int k0 = warp * STEPS * 16;
    uint4 wq[STEPS];
#pragma unroll
    for (int s = 0; s < STEPS; ++s) wq[s] = *reinterpret_cast<const uint4*>(p.out + (n0 + l16) * p.sout + k0 + s * 16);
    if (lane == 0) {
        for (int h = k0 / 256; h <= (k0 + STEPS * 16 - 1) / 256; ++h) {
            while (gs_load(p.sync + HK + 1 + h) < p.B) __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const uint16_t* arow[MT];
    wm_f8 acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = m0 + t * 16 + l16;
        arow[t] = p.act + (m < p.M ? m : p.M - 1) * HK * 256 + k0;
        acc[t] = wm_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
#pragma unroll
    for (int s = 0; s < STEPS; s += U) {
        gs_piece();
        wm_s16 x[U][MT];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int t = 0; t < MT; ++t)
                if (s + u < STEPS) x[u][t] = wm_load_bf16(arow[t] + (s + u) * 16);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (s + u >= STEPS) continue;
            const wm_s16 q = wm_widen(wq[s + u]);
#pragma unroll
            for (int t = 0; t < MT; ++t) acc[t] = wm_bf16(q, x[u][t], acc[t]);
        }
    }
    const int n = n0 + 2 * warp + hi;
    const float sc = p.outs[n];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t) __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) lds[(warp * 8 + i) * 32 + lane] = acc[t][i];
        __syncthreads();
        const int m = m0 + t * 16 + l16;
        float s = lds[warp * 32 + lane];
#pragma unroll
        for (int q = 1; q < 8; ++q) s += lds[(q * 8 + warp) * 32 + lane];
        if (m < p.M) p.y[m * kGsHidden + n] = wm_f32_to_bf16(s * sc);
    }
}

// where a head pair's things are in a slot, for thread t (its V column i of head 2 h + side)
template <int HK>
struct GsAt {
    static constexpr int HV = 2 * HK, CONV = 4 * HK * kGsDim;
    int t, i, side, h, hv;
    int64_t slot;
    float *st, *pk, *pv, *pg;
    uint16_t *ring[2], *conv[2];
    int dv, dk;  // the convolution's columns the thread computes: its v's, and a q's (side 0) or a k's (side 1)
    __device__ __forceinline__ GsAt(const GsState& s, int h_, int slot_)
        : t(threadIdx.x), i(threadIdx.x & 127), side(threadIdx.x >> 7), h(h_), hv(2 * h_ + (threadIdx.x >> 7)), slot(slot_) {
        st = s.state + ((slot * HV + hv) * kGsDim + i) * kGsDim;
        pk = s.pk + ((slot * HK + h) * kGsDim + i) * kGsCap;
        pv = s.pv + ((slot * HV + hv) * kGsDim + i) * kGsCap;
        pg = s.pg + (slot * HV + hv) * kGsCap;
        dv = (2 * HK + hv) * kGsDim + i;
        dk = (side ? HK + h : h) * kGsDim + i;
        ring[0] = s.ring + (slot * CONV + dv) * kGsRing;
        ring[1] = s.ring + (slot * CONV + dk) * kGsRing;
        conv[0] = s.conv + (slot * CONV + dv) * 3;
        conv[1] = s.conv + (slot * CONV + dk) * 3;
    }
    // the input r rows before the ring position, column dv (c 0) or dk (c 1)
    __device__ __forceinline__ uint16_t* before(int pos, int r, int c) const {
        return ring[c] + (static_cast<uint32_t>(pos + kGsRing - r) % kGsRing);
    }
};

// a slot's n terms in shared memory: k in Lf's rows of 128, v' in V's of 256, exp(g) in E's pairs
template <int HK>
__device__ __forceinline__ void gs_terms(const GsAt<HK>& at, int n, float* Lf, float* V, float* E) {
    static_assert(kGsCap % 4 == 0);
    float4 k[kGsCap / 4], v[kGsCap / 4], g[kGsCap / 4];
#pragma unroll
    for (int q = 0; q < kGsCap / 4; ++q) {
        k[q] = reinterpret_cast<const float4*>(at.pk)[q];
        v[q] = reinterpret_cast<const float4*>(at.pv)[q];
        g[q] = reinterpret_cast<const float4*>(at.pg)[q];
    }
#pragma unroll
    for (int r = 0; r < kGsCap; ++r) {
        if (r < n) {
            const float4 &a = k[r / 4], &b = v[r / 4], &c = g[r / 4];
            const int w = r % 4;
            if (at.side == 0) Lf[r * kGsDim + at.i] = w == 0 ? a.x : w == 1 ? a.y : w == 2 ? a.z : a.w;
            V[r * kGsThreads + at.t] = w == 0 ? b.x : w == 1 ? b.y : w == 2 ? b.z : b.w;
            if (at.i == 0) E[r * 2 + at.side] = w == 0 ? c.x : w == 1 ? c.y : w == 2 ? c.z : c.w;
        }
    }
    __syncthreads();
}

// the thread's K values of the state brought up to date with n terms, in their order
template <int HK>
__device__ __forceinline__ void gs_fold(const GsAt<HK>& at, float4 (&s)[32], int n, const float* Lf, const float* V,
                                        const float* E) {
    const float4* L = reinterpret_cast<const float4*>(Lf);
    for (int r = 0; r < n; ++r) {
        const float a = E[r * 2 + at.side], v = V[r * kGsThreads + at.t];
#pragma unroll
        for (int c0 = 0; c0 < 32; c0 += 4) {
            gs_piece();
            float4 k[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) k[c] = L[r * 32 + c0 + c];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float4& z = s[c0 + c];
                z.x = __builtin_fmaf(k[c].x, v, z.x * a);
                z.y = __builtin_fmaf(k[c].y, v, z.y * a);
                z.z = __builtin_fmaf(k[c].z, v, z.z * a);
                z.w = __builtin_fmaf(k[c].w, v, z.w * a);
            }
        }
    }
}

// the pieces of the shared memory a state program uses, in floats
constexpr int kGsL = 0, kGsV = kGsL + (kGsCap + kGsRows) * kGsDim, kGsE = kGsV + kGsCap * kGsThreads,
              kGsG = kGsE + kGsCap * 2, kGsN = kGsG + (kGsCap + kGsRows) * 2 * kGsRows, kGsP = kGsN + 2 * kGsRows,
              kGsB = kGsP + kGsRows * 8, kGsLds = kGsB + kGsRows * 2;

template <int HK>
__device__ __forceinline__ void gs_state(const GsArgs& p, int h, int b, float* lds) {
    constexpr int HV = 2 * HK, CONV = 4 * HK * kGsDim;
    const int slot = p.slots[b], m = p.m;
    const int cnt = p.ctl[slot * 4], pos = p.ctl[slot * 4 + 1], in_ring = p.ctl[slot * 4 + 2];
    const GsAt<HK> at(p.s, h, slot);
    const int t = at.t, i = at.i, side = at.side, warp = t >> 5, lane = t & 31;
    float* Lf = lds + kGsL;                                  // rows of 128: the kept terms' k, then this step's k, its q
    const float4* L = reinterpret_cast<const float4*>(Lf);
    float *V = lds + kGsV, *E = lds + kGsE, *G = lds + kGsG, *N = lds + kGsN, *P = lds + kGsP, *Bt = lds + kGsB;
    const bool fold = cnt + m > p.cap;

    // what does not depend on this step's projections
    float4 s[32];
#pragma unroll
    for (int c = 0; c < 32; ++c) s[c] = reinterpret_cast<const float4*>(at.st)[c];
    uint16_t before[2][3];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        before[0][r] = *(in_ring ? at.before(pos, 3 - r, 0) : at.conv[0] + r);
        before[1][r] = *(in_ring ? at.before(pos, 3 - r, 1) : at.conv[1] + r);
    }
    const uint2 tv = *reinterpret_cast<const uint2*>(p.cw + at.dv * 4), tk = *reinterpret_cast<const uint2*>(p.cw + at.dk * 4);
    const float nw = wm_bf16_to_f32(p.nw[i]);
    gs_terms(at, cnt, Lf, V, E);
    int r0 = cnt;
    if (fold) {
        gs_fold(at, s, cnt, Lf, V, E);
#pragma unroll
        for (int c = 0; c < 32; ++c) reinterpret_cast<float4*>(at.st)[c] = s[c];
        r0 = 0;
    }

    if (t == 0) {
        while (gs_load(p.sync + HK) < (4 * HK + 15) / 16 * p.MB) __builtin_amdgcn_s_sleep(1);
        while (gs_load(p.sync + h) < 48 * p.MB) __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    // the convolution, its silu, the gates
    const uint16_t* proj = p.proj + b * m * p.sp;
    uint16_t now[2][kGsRows], z[kGsRows];
#pragma unroll
    for (int j = 0; j < kGsRows; ++j) {
        if (j < m) {
            const uint16_t* row = proj + j * p.sp;
            now[0][j] = gs_at(row, at.dv);
            now[1][j] = gs_at(row, at.dk);
            z[j] = gs_at(row, CONV + at.hv * kGsDim + i);
        }
    }
    if (i < m) {  // row i's gates
        const uint16_t* row = proj + i * p.sp + CONV + HV * kGsDim + at.hv;
        const float x = wm_bf16_to_f32(row[HV]) + p.dt[at.hv];
        const float soft = x <= 20.f ? __builtin_logf(1.f + gs_exp(x)) : x;
        E[(r0 + i) * 2 + side] = gs_exp(-gs_exp(p.a_log[at.hv]) * soft);
        Bt[i * 2 + side] = wm_sigmoid(wm_bf16_to_f32(row[0]));
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const uint2 w = c ? tk : tv;
        const float w0 = wm_bf16_to_f32(w.x & 0xFFFFu), w1 = wm_bf16_to_f32(w.x >> 16);
        const float w2 = wm_bf16_to_f32(w.y & 0xFFFFu), w3 = wm_bf16_to_f32(w.y >> 16);
        float x0 = wm_bf16_to_f32(before[c][0]), x1 = wm_bf16_to_f32(before[c][1]), x2 = wm_bf16_to_f32(before[c][2]);
        if (!in_ring) {
#pragma unroll
            for (int r = 0; r < 3; ++r) *at.before(pos, 3 - r, c) = before[c][r];
        }
#pragma unroll
        for (int j = 0; j < kGsRows; ++j) {
            if (j < m) {
                const float x3 = wm_bf16_to_f32(now[c][j]);
                const float a = __builtin_fmaf(x3, w3, __builtin_fmaf(x2, w2, __builtin_fmaf(x1, w1, x0 * w0)));
                const float y = a * wm_sigmoid(a);
                if (c == 0) V[(r0 + j) * kGsThreads + t] = y;
                else Lf[(r0 + (side ? 0 : m) + j) * kGsDim + i] = y;
                *at.before(pos + j, 0, c) = now[c][j];
                x0 = x1;
                x1 = x2;
                x2 = x3;
            }
        }
    }
    __syncthreads();

    // G[r, c]: the products of (the kept k, this step's k, its q) with (this step's k, its q), then of the normed ones
    const int C = 2 * m, R = r0 + C;
    const int gr = t / C, gc = t % C;
    if (gr < R) {
        float4 a = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int c0 = 0; c0 < 32; c0 += 4) {
            gs_piece();
            float4 u[4], v[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) u[c] = L[gr * 32 + c0 + c], v[c] = L[(r0 + gc) * 32 + c0 + c];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                a.x = __builtin_fmaf(u[c].x, v[c].x, a.x);
                a.y = __builtin_fmaf(u[c].y, v[c].y, a.y);
                a.z = __builtin_fmaf(u[c].z, v[c].z, a.z);
                a.w = __builtin_fmaf(u[c].w, v[c].w, a.w);
            }
        }
        G[t] = (a.x + a.z) + (a.y + a.w);
    }
    __syncthreads();
    if (t < C) N[t] = __builtin_amdgcn_rsqf(G[(r0 + t) * C + t] + 1e-6f) * (t < m ? 1.f : p.scale);
    __syncthreads();
    if (gr < R) G[t] = G[t] * N[gc] * (gr >= r0 ? N[gr - r0] : 1.f);
    if (side == 0) {
        for (int j = 0; j < m; ++j) at.pk[r0 + j] = Lf[(r0 + j) * kGsDim + i] * N[j];
    }
    __syncthreads();

    // the delta rule, a row after the other; the thread's column of S only
    float o[kGsRows];
    for (int j = 0; j < m; ++j) {
        float4 u = {0.f, 0.f, 0.f, 0.f}, w = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int c0 = 0; c0 < 32; c0 += 4) {
            gs_piece();
            float4 k[4], q[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) k[c] = L[(r0 + j) * 32 + c0 + c], q[c] = L[(r0 + m + j) * 32 + c0 + c];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4& y = s[c0 + c];
                u.x = __builtin_fmaf(y.x, k[c].x, u.x);
                w.x = __builtin_fmaf(y.x, q[c].x, w.x);
                u.y = __builtin_fmaf(y.y, k[c].y, u.y);
                w.y = __builtin_fmaf(y.y, q[c].y, w.y);
                u.z = __builtin_fmaf(y.z, k[c].z, u.z);
                w.z = __builtin_fmaf(y.z, q[c].z, w.z);
                u.w = __builtin_fmaf(y.w, k[c].w, u.w);
                w.w = __builtin_fmaf(y.w, q[c].w, w.w);
            }
        }
        // computed here: left to the compiler it is moved below the next loop, and all of L's loads stay in registers
        float sk = (u.x + u.z) + (u.y + u.w), sq = (w.x + w.z) + (w.y + w.w);
        gs_here(sk);
        gs_here(sq);
        const int r1 = r0 + j;
        float f = E[r1 * 2 + side], d = 0.f;
        for (int r = r1 - 1; r >= 0; --r) {
            d = __builtin_fmaf(f * G[r * C + j], V[r * kGsThreads + t], d);
            f *= E[r * 2 + side];
        }
        d = __builtin_fmaf(f * N[j], sk, d);
        const float v1 = Bt[j * 2 + side] * (V[r1 * kGsThreads + t] - d);
        V[r1 * kGsThreads + t] = v1;
        at.pv[r1] = v1;
        if (i == 0) at.pg[r1] = E[r1 * 2 + side];
        float e = 0.f;
        f = 1.f;
        for (int r = r1; r >= 0; --r) {
            // G's column of q_j holds k_r q_j for this step's rows up to j and the kept ones
            e = __builtin_fmaf(f * G[r * C + m + j], V[r * kGsThreads + t], e);
            f *= E[r * 2 + side];
        }
        e = __builtin_fmaf(f * N[m + j], sq, e);
#pragma unroll
        for (int k = 0; k < kGsRows; ++k) o[k] = j == k ? e : o[k];
    }

    // the gated norm of every head's output
#pragma unroll
    for (int j = 0; j < kGsRows; ++j) {
        if (j < m) {
            const float q = lanes32_dpp(o[j] * o[j]);
            if (lane == 0) P[j * 8 + warp] = q;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kGsRows; ++j) {
        if (j < m) {
            const float* q = P + j * 8 + side * 4;
            const float r = __builtin_amdgcn_rsqf(((q[0] + q[2]) + (q[1] + q[3])) / static_cast<float>(kGsDim) + p.eps);
            const float g = wm_bf16_to_f32(z[j]);
            const float y = o[j] * r * nw * (p.silu ? g * wm_sigmoid(g) : wm_sigmoid(g));
            p.act[((b * m + j) * HV + at.hv) * kGsDim + i] = wm_f32_to_bf16(y);
        }
    }
    gs_done(p.sync + HK + 1 + h);
}

template <int HK, int MT>
__global__ void __launch_bounds__(kGsThreads) gdn_step_kernel(GsArgs p) {
    const uint64_t code = ft_code_here();
    __shared__ float lds[kGsLds];
    constexpr int AB = 6 * HK * kGsDim;  // b | a's first column
    constexpr int nab = (4 * HK + 15) / 16;
    const int first = nab * p.MB, states = HK * p.B, rest = 48 * HK * p.MB;
    int k = blockIdx.x;
    if (k >= first && k < first + states) {
        k -= first;
        if (k < 2) ft_code_warm<HK * 10 + MT>(code, 32768, threadIdx.x + k * kGsThreads, 2 * kGsThreads);
        gs_state<HK>(p, k / p.B, k % p.B, lds);
        return;
    }
    if (k < first + states + rest) {
        int n0 = AB + k / p.MB * 16;
        int* count = p.sync + HK;
        if (k >= first) {
            k -= first + states;
            const int h = k / (48 * p.MB), c = k % (48 * p.MB) / p.MB;
            n0 = c < 8 ? h * 128 + c * 16 : c < 16 ? (HK + h) * 128 + (c - 8) * 16
               : c < 32 ? (2 * HK + 2 * h) * 128 + (c - 16) * 16 : (4 * HK + 2 * h) * 128 + (c - 32) * 16;
            count = p.sync + h;
        }
        gs_in<MT>(p, n0, k % p.MB * MT * 16, lds);
        gs_done(count);
        return;
    }
    k -= first + states + rest;
    gs_out<HK, MT>(p, k / p.MB * 16, k % p.MB * MT * 16, lds);
    if (gs_done(p.sync + 2 * HK + 1) == kGsHidden / 16 * p.MB - 1) {
        for (int c = 0; c < 2 * HK + 2; ++c) __hip_atomic_store(p.sync + c, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// after a step whose requests kept n[b] of their m rows: the terms and inputs of the others are forgotten
__global__ void __launch_bounds__(32) gdn_step_commit_kernel(int* ctl, const int* slots, const int64_t* n, int B, int m, int cap,
                                                             int pad) {
    const int b = threadIdx.x;
    if (b >= B) return;
    const int slot = slots[b];
    int* c = ctl + slot * 4;
    if (slot == pad) return;  // several rows may share it: its count stays 0
    const int cnt = c[0], kept = static_cast<int>(n[b]);
    c[0] = (cnt + m > cap ? 0 : cnt) + kept;
    c[1] = (c[1] + kept) % kGsRing;
    c[2] = 1;
}

struct GsFlushArgs {
    GsState s;  // of layer 0
    int64_t l_state, l_conv, l_pk, l_pv, l_pg, l_ring;  // from a layer to the next, in elements
    const int* ctl;
    int slots[8];
    int n, layers;
};

// slots brought to what every other reader of the pool expects: the terms folded, the convolution's inputs in place. A
// program a (layer, slot, head pair)
template <int HK>
__global__ void __launch_bounds__(kGsThreads) gdn_step_flush_kernel(GsFlushArgs p) {
    __shared__ float lds[kGsLds];
    const int h = blockIdx.x % HK, l = blockIdx.x / HK / p.n;
    const int slot = p.slots[blockIdx.x / HK % p.n];
    const int cnt = p.ctl[slot * 4], pos = p.ctl[slot * 4 + 1], in_ring = p.ctl[slot * 4 + 2];
    const GsState s{p.s.state + l * p.l_state, p.s.conv + l * p.l_conv, p.s.pk + l * p.l_pk, p.s.pv + l * p.l_pv,
                    p.s.pg + l * p.l_pg, p.s.ring + l * p.l_ring};
    const GsAt<HK> at(s, h, slot);
    if (cnt > 0) {
        float4 v[32];
#pragma unroll
        for (int c = 0; c < 32; ++c) v[c] = reinterpret_cast<const float4*>(at.st)[c];
        gs_terms(at, cnt, lds + kGsL, lds + kGsV, lds + kGsE);
        gs_fold(at, v, cnt, lds + kGsL, lds + kGsV, lds + kGsE);
#pragma unroll
        for (int c = 0; c < 32; ++c) reinterpret_cast<float4*>(at.st)[c] = v[c];
    }
    if (in_ring) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            at.conv[0][r] = *at.before(pos, 3 - r, 0);
            at.conv[1][r] = *at.before(pos, 3 - r, 1);
        }
    }
}

struct GdnStep {
    template <typename T>
    static T* ptr(const tvm::ffi::TensorView& t) { return static_cast<T*>(t.data_ptr()); }

    static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView in, tvm::ffi::TensorView ins, tvm::ffi::TensorView out,
                    tvm::ffi::TensorView outs, tvm::ffi::TensorView cw, tvm::ffi::TensorView a_log, tvm::ffi::TensorView dt,
                    tvm::ffi::TensorView nw, tvm::ffi::TensorView state, tvm::ffi::TensorView conv, tvm::ffi::TensorView pk,
                    tvm::ffi::TensorView pv, tvm::ffi::TensorView pg, tvm::ffi::TensorView ring, tvm::ffi::TensorView ctl,
                    tvm::ffi::TensorView slots, tvm::ffi::TensorView proj, tvm::ffi::TensorView act, tvm::ffi::TensorView y,
                    tvm::ffi::TensorView sync, int m, int cap, bool silu, double scale, double eps) {
        using namespace host;
        for (const auto* t : {&x, &in, &out, &proj, &act, &y}) {
            RuntimeCheck(t->ndim() == 2 && t->stride(1) == 1 && reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                         "gdn step: rows of unit stride, 16-byte aligned");
        }
        const int M = static_cast<int>(x.size(0)), B = static_cast<int>(slots.size(0)), N = static_cast<int>(in.size(0));
        const int HV = static_cast<int>(out.size(1)) / kGsDim, HK = HV / 2, S = static_cast<int>(state.size(0));
        RuntimeCheck(m >= 1 && m <= kGsRows && M == B * m && cap >= m && cap <= kGsCap, "gdn step: rows a request");
        RuntimeCheck(HK == 9 || HK == 7 || HK == 16, "gdn step: 16, 9 or 7 key heads");
        // at most 1536 / 192 registers' worth of waves a SIMD: 4 programs a WGP, 160 at least; the state programs leave
        // the ones they wait for half of them
        RuntimeCheck(HK * B <= 80, "gdn step: too many requests");
        RuntimeCheck(x.size(1) == kGsHidden && in.size(1) == kGsHidden && N == 6 * HK * kGsDim + 4 * HK &&
                     out.size(0) == kGsHidden && x.stride(0) % 8 == 0 && in.stride(0) % 16 == 0 && out.stride(0) % 16 == 0 &&
                     ins.size(0) == N && outs.size(0) == kGsHidden, "gdn step: the projections' shapes");
        RuntimeCheck(proj.size(0) == M && proj.size(1) >= N && act.size(0) == M && act.stride(0) == HV * kGsDim &&
                     y.size(0) == M && y.stride(0) == kGsHidden && sync.size(0) >= 2 * HK + 2, "gdn step: the outputs' shapes");
        RuntimeCheck(state.size(1) == HV && state.size(2) == kGsDim && state.size(3) == kGsDim && conv.size(0) == S &&
                     conv.size(1) == 4 * HK * kGsDim && conv.size(2) == 3 && pk.size(0) == S && pk.size(1) == HK &&
                     pk.size(3) == kGsCap && pv.size(0) == S && pv.size(1) == HV && pg.size(0) == S && ring.size(0) == S &&
                     ring.size(1) == 4 * HK * kGsDim && ring.size(2) == kGsRing && ctl.size(0) == S && ctl.size(1) == 4 && cw.size(0) == 4 * HK * kGsDim &&
                     cw.size(1) == 4, "gdn step: the states' shapes");
        const int mt = M <= 16 ? 1 : 2, MB = (M + mt * 16 - 1) / (mt * 16);
        const GsArgs p{ptr<const uint16_t>(x), ptr<const int8_t>(in), ptr<const float>(ins), ptr<const int8_t>(out),
                       ptr<const float>(outs), ptr<const uint16_t>(cw), ptr<const float>(a_log), ptr<const float>(dt),
                       ptr<const uint16_t>(nw),
                       GsState{ptr<float>(state), ptr<uint16_t>(conv), ptr<float>(pk), ptr<float>(pv), ptr<float>(pg),
                               ptr<uint16_t>(ring)},
                       ptr<const int>(ctl), ptr<const int>(slots), ptr<uint16_t>(proj), ptr<uint16_t>(act),
                       ptr<uint16_t>(y), ptr<int>(sync), B, m, M, MB, N, static_cast<int>(proj.stride(0)), cap,
                       static_cast<int>(silu), x.stride(0), in.stride(0), out.stride(0), static_cast<float>(scale),
                       static_cast<float>(eps)};
        auto launch = LaunchKernel(((4 * HK + 15) / 16 + 48 * HK + kGsHidden / 16) * MB + HK * B, kGsThreads, x.device());
        if (HK == 9) launch(mt == 1 ? gdn_step_kernel<9, 1> : gdn_step_kernel<9, 2>, p);
        else if (HK == 7) launch(mt == 1 ? gdn_step_kernel<7, 1> : gdn_step_kernel<7, 2>, p);
        else launch(mt == 1 ? gdn_step_kernel<16, 1> : gdn_step_kernel<16, 2>, p);
    }

    static void commit(tvm::ffi::TensorView ctl, tvm::ffi::TensorView slots, tvm::ffi::TensorView n, int m, int cap, int pad) {
        const int B = static_cast<int>(slots.size(0));
        host::RuntimeCheck(B <= 32 && n.size(0) == B, "gdn step: a commit of up to 32 requests");
        host::LaunchKernel(1, 32, ctl.device())(gdn_step_commit_kernel, ptr<int>(ctl), ptr<const int>(slots),
                                                ptr<const int64_t>(n), B, m, cap, pad);
    }

    static void flush(tvm::ffi::TensorView state, tvm::ffi::TensorView conv, tvm::ffi::TensorView pk, tvm::ffi::TensorView pv,
                      tvm::ffi::TensorView pg, tvm::ffi::TensorView ring, tvm::ffi::TensorView ctl, int64_t packed, int n) {
        GsFlushArgs p{};
        p.s = GsState{ptr<float>(state), ptr<uint16_t>(conv), ptr<float>(pk), ptr<float>(pv), ptr<float>(pg),
                      ptr<uint16_t>(ring)};
        p.l_state = state.stride(0), p.l_conv = conv.stride(0), p.l_pk = pk.stride(0), p.l_pv = pv.stride(0);
        p.l_pg = pg.stride(0), p.l_ring = ring.stride(0);
        p.ctl = ptr<const int>(ctl);
        host::RuntimeCheck(n >= 1 && n <= 8, "gdn step: a flush of 1-8 slots");
        for (int i = 0; i < n; ++i) p.slots[i] = static_cast<int>(packed >> (8 * i) & 255);  // a byte a slot
        p.n = n;
        p.layers = static_cast<int>(state.size(0));
        const int HK = static_cast<int>(state.size(2)) / 2;
        host::RuntimeCheck(HK == 9 || HK == 7 || HK == 16, "gdn step: 16, 9 or 7 key heads");
        host::LaunchKernel(p.layers * n * HK, kGsThreads, ctl.device())(
            HK == 9 ? gdn_step_flush_kernel<9> : HK == 7 ? gdn_step_flush_kernel<7> : gdn_step_flush_kernel<16>, p);
    }
};

}  // namespace
