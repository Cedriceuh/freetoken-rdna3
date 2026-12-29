// Included after host_allreduce.cuh, int8_gemm_wmma.cuh, int8_gemv_exact.cuh and code_warm.cuh (kernel/host_allreduce.py).
//
// FREETOKEN_HC_CHAIN: a decode block's closing all-reduce and all that the hyper-connections do before the next block, in
// one launch: the all-reduce, the combine into the streams with their RMSNorm (host_allreduce_hc_combine_kernel's
// arithmetic), the int8 down projection of the normed streams (int8_gemm_wmma_kernel<1, 16, 1, U>'s) and the up projection
// mixed into them (int8_hc_mix_wmma_kernel<4, 1, 4>'s sums, not those of kernel/int8_gemm_wmma.py's default shape).
//
// The programs come in four groups, in this order: 1 all-reduces (2 past 32 KB); one a row combines; 17 a 16 rows (272 / 16) project
// down; hidden / 64 a 16 rows project up and mix. A group waits for a count of the group before; programs start in
// order, so those waited for are always running already. On one card there is no all-reduce, and no program of it. While they wait, the projections' programs bring their
// weights into the L2 cache. The last program to finish clears the counts for the next launch (stream order).
namespace {

struct HcChainArgs {
    bf16_bits* x;  // [M, HD]: this rank's part, then the sum
    int64_t n;
    char* base;
    int rank;
    int64_t slot_bytes;
    unsigned long long* counter;
    int64_t timeout_ticks;
    unsigned long long* wait_log;
    uint16_t* res;        // [M, 4 HD] the streams, updated in place
    const uint16_t* inj;  // [M, 4] the inject logits of the mix before
    const uint16_t* nw;   // [HD] or [4 HD] the norm's weight
    uint16_t* rn;         // [M, 4 HD] out: the normed streams
    const int8_t* wd;     // [ND, 4 HD] the down projection
    const float* sd;
    uint16_t* down;       // [M, ND] out: the low-rank columns through hc_silu, then the next inject logits
    const int8_t* wu;     // [4 HD, KU] the up projection
    const float* su;
    uint16_t* out;        // [M, HD] out: the next block's input
    int* sync;            // [4] counts of finished programs, zero between two launches
    int M, HD, ND, KU, w_shared, progs;
    float eps;
    int64_t stride_res, stride_inj, stride_rn, stride_wd, stride_down, stride_wu, stride_out;
};

// until `target` programs of the group before have finished; then what they stored is visible to every thread
__device__ __forceinline__ void hc_chain_wait(int* count, int target) {
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(count, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

// every thread's stores, device-wide, then the count; returns the count before on thread 0
__device__ __forceinline__ int hc_chain_done(int* count) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    return threadIdx.x == 0 ? __hip_atomic_fetch_add(count, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) : -1;
}

// the end of a program of the last group: the last one readies the counts for the next launch
__device__ __forceinline__ void hc_chain_last(const HcChainArgs& p, int programs) {
    if (hc_chain_done(p.sync + 3) == programs - 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) __hip_atomic_store(p.sync + i, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (p.progs > 1) *p.counter += 1;
    }
}

// a load whose value nothing reads: its cache line is in L2 after it
__device__ __forceinline__ void hc_chain_touch(const void* p) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(p);
    __asm__ volatile("" : : "v"(v));
}

// a microsecond, in which the all-reduce's own reads of the video memory go first
__device__ __forceinline__ void hc_chain_later() {
    __builtin_amdgcn_s_sleep(40);  // not the clock: all the waves of a launch at it hold each other up for 12 us
}

// element i (0-7, any wave's own) of a result
__device__ __forceinline__ float hc_chain_at(const wm_f8& v, int i) { return v[i]; }

// one row: its 4 streams, 128 threads each (host_allreduce_hc_combine_kernel's program)
__device__ __forceinline__ void hc_chain_combine(const HcChainArgs& p, int r, float* red) {
    const int st = threadIdx.x / 128, t = threadIdx.x % 128, warp = t / 32, lane = t % 32, hd = p.HD;
    uint16_t* rp = p.res + r * p.stride_res + st * hd;
    const uint16_t* yp = reinterpret_cast<const uint16_t*>(p.x) + static_cast<int64_t>(r) * hd;
    const uint16_t* wp = p.nw + (p.w_shared ? 0 : st * hd);
    uint4 rv[4], wv[4];
    const float s = hc_bf16_to_f32(p.inj[r * p.stride_inj + st]) * 0.25f;
    const float injv = 2.0f * (1.0f / (1.0f + __builtin_amdgcn_exp2f(s * -1.44269502162933349609375f)));
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int e0 = rr * 1024 + t * 8;
        if (e0 < hd) {
            rv[rr] = *reinterpret_cast<const uint4*>(rp + e0);
            wv[rr] = *reinterpret_cast<const uint4*>(wp + e0);
        }
    }
    hc_chain_wait(p.sync, p.progs);
    uint32_t xw[4][4];
    float sq[32];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int e0 = rr * 1024 + t * 8;
        uint4 yq = make_uint4(0u, 0u, 0u, 0u);
        if (e0 < hd) yq = *reinterpret_cast<const uint4*>(yp + e0);
        const uint32_t rw[4] = {rv[rr].x, rv[rr].y, rv[rr].z, rv[rr].w}, yw[4] = {yq.x, yq.y, yq.z, yq.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t pair = 0;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float xf = 0.f;
                uint16_t xb = 0;
                if (e0 < hd) {
                    const float rf = hc_bf16_to_f32(static_cast<uint16_t>(h ? (rw[i] >> 16) : (rw[i] & 0xFFFFu)));
                    const float yf = hc_bf16_to_f32(static_cast<uint16_t>(h ? (yw[i] >> 16) : (yw[i] & 0xFFFFu)));
                    xb = hc_f32_to_bf16(__builtin_fmaf(injv, yf, rf));
                    xf = hc_bf16_to_f32(xb);
                }
                sq[rr * 8 + 2 * i + h] = xf * xf;
                pair |= static_cast<uint32_t>(xb) << (16 * h);
            }
            xw[rr][i] = pair;
        }
    }
    const float part = hc_lanes32(hc_tree16(sq) + hc_tree16(sq + 16));
    if (lane == 0) red[st * 4 + warp] = part;
    __syncthreads();
    const float total = (red[st * 4] + red[st * 4 + 2]) + (red[st * 4 + 1] + red[st * 4 + 3]);
    const float rrms = __builtin_amdgcn_rsqf(total / static_cast<float>(hd) + p.eps);
    uint16_t* op = p.rn + r * p.stride_rn + st * hd;
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int e0 = rr * 1024 + t * 8;
        if (e0 >= hd) continue;
        const uint32_t ww[4] = {wv[rr].x, wv[rr].y, wv[rr].z, wv[rr].w};
        uint32_t yo[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t pair = 0;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float wf = hc_bf16_to_f32(static_cast<uint16_t>(h ? (ww[i] >> 16) : (ww[i] & 0xFFFFu)));
                const float xf = hc_bf16_to_f32(static_cast<uint16_t>(h ? (xw[rr][i] >> 16) : (xw[rr][i] & 0xFFFFu)));
                const float y1 = rrms * xf;
                pair |= static_cast<uint32_t>(hc_f32_to_bf16(__builtin_fmaf(y1, wf, y1))) << (16 * h);
            }
            yo[i] = pair;
        }
        *reinterpret_cast<uint4*>(rp + e0) = make_uint4(xw[rr][0], xw[rr][1], xw[rr][2], xw[rr][3]);
        *reinterpret_cast<uint4*>(op + e0) = make_uint4(yo[0], yo[1], yo[2], yo[3]);
    }
    hc_chain_done(p.sync + 1);
}

// 16 rows of the down projection x 16 activation rows, 16 waves over K (int8_gemm_wmma_kernel<1, 16, 1, 4>)
__device__ __forceinline__ void hc_chain_down(const HcChainArgs& p, int n0, int m0, float* lds) {
    constexpr int KW = 16, U = 4;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, l16 = lane & 15, hi = lane >> 4, K = 4 * p.HD;
    const int kpart = K / KW, k0 = warp * kpart, k1 = k0 + kpart;
    const int m = m0 + l16, nl = n0 + l16;
    const uint16_t* arow = p.rn + (m < p.M ? m : p.M - 1) * p.stride_rn;
    const int8_t* wrow = p.wd + (nl < p.ND ? nl : p.ND - 1) * p.stride_wd;
    hc_chain_later();
    if (hi == 0) {
        for (int k = k0; k < k1; k += 128) hc_chain_touch(wrow + k);
    }
    hc_chain_wait(p.sync + 1, p.M);
    wm_f8 acc = wm_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = k0; k < k1; k += 16 * U) {
        uint4 wq[U];
        wm_s16 x[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            wq[u] = *reinterpret_cast<const uint4*>(wrow + k + 16 * u);
            x[u] = wm_load_bf16(arow + k + 16 * u);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) acc = wm_bf16(wm_widen(wq[u]), x[u], acc);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) lds[(warp * 8 + i) * 32 + lane] = acc[i];
    __syncthreads();
    if (warp < 8) {
        const int n = n0 + 2 * warp + hi;
        if (n < p.ND && m < p.M) {
            float s = lds[warp * 32 + lane];
#pragma unroll
            for (int q = 1; q < KW; ++q) s += lds[(q * 8 + warp) * 32 + lane];
            p.down[m * p.stride_down + n] = wm_epilogue(s * p.sd[n], n, 4, p.KU);
        }
    }
    hc_chain_done(p.sync + 2);
}

// 4 x 16 hidden indices of the 4 streams x 16 activation rows, 4 waves over K each (int8_hc_mix_wmma_kernel<4, 1, 4>).
// Of a tile's 8 result registers a wave ends 2: it keeps its own part of those and shares the 6 others
__device__ __forceinline__ void hc_chain_mix(const HcChainArgs& p, int h0, int m0, int before, int programs, float* lds) {
    constexpr int KW = 4, U = 2, HC = 4;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, l16 = lane & 15, hi = lane >> 4, HD = p.HD;
    const int tile = warp / KW, q = warp % KW, m = m0 + l16;
    h0 += tile * 16;
    const uint16_t* arow = p.down + (m < p.M ? m : p.M - 1) * p.stride_down;
    const int8_t* wrow = p.wu + (h0 + l16) * p.stride_wu;
    const int64_t next = HD * p.stride_wu;
    hc_chain_wait(p.sync, p.progs);
    if (hi == 0)
        for (int k = 0; k < p.KU; k += 128) hc_chain_touch(wrow + q * next + k);
    hc_chain_wait(p.sync + 2, before);
    wm_f8 acc[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) acc[s] = wm_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = q * (p.KU / KW); k < (q + 1) * (p.KU / KW); k += 16 * U) {
        uint4 wq[U][HC];
        wm_s16 x[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
#pragma unroll
            for (int s = 0; s < HC; ++s) wq[u][s] = *reinterpret_cast<const uint4*>(wrow + s * next + k + 16 * u);
            x[u] = wm_load_bf16(arow + k + 16 * u);
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int s = 0; s < HC; ++s) acc[s] = wm_bf16(wm_widen(wq[u][s]), x[u], acc[s]);
    }
    // two streams at a time: [tile][the wave that ends it][the part's wave after that one][stream, register / 4][lane]
    float* part = lds + tile * KW * 3 * 4 * 32 + lane;
    float y[2] = {0.f, 0.f};
#pragma unroll
    for (int two = 0; two < HC; two += 2) {
        if (two) __syncthreads();
#pragma unroll
        for (int d = 1; d < KW; ++d) {
            const int o = (q + d) % KW, slot = KW - 1 - d;  // q is the (KW - d)th wave after o
#pragma unroll
            for (int s = 0; s < 2; ++s)
#pragma unroll
                for (int j = 0; j < 2; ++j) part[((o * 3 + slot) * 4 + s * 2 + j) * 32] = hc_chain_at(acc[two + s], o + 4 * j);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = q + 4 * j, h = h0 + 2 * i + hi;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                float g = 0.f;
#pragma unroll
                for (int w = 0; w < KW; ++w) {  // the parts in wave order
                    const float v = w == q ? hc_chain_at(acc[two + s], i) : part[((q * 3 + (w - q + KW) % KW - 1) * 4 + s * 2 + j) * 32];
                    g = w == 0 ? v : g + v;
                }
                const int n = (two + s) * HD + h;
                const float sig = wm_sigmoid(wm_bf16_to_f32(wm_f32_to_bf16(g * p.su[n])));
                if (m < p.M) y[j] = __builtin_fmaf(sig, wm_bf16_to_f32(p.rn[m * p.stride_rn + n]), y[j]);
            }
        }
    }
    if (m < p.M) {
#pragma unroll
        for (int j = 0; j < 2; ++j) p.out[m * p.stride_out + h0 + 2 * (q + 4 * j) + hi] = wm_f32_to_bf16(y[j] / static_cast<float>(HC));
    }
    hc_chain_last(p, programs);
}

// 96 registers a thread and 25 KB shared: four programs a WGP, so that the last group is already there when it can start
// 1-4 rows (one request decoding): the sums of kernel/int8_gemv_exact.py's kernels, whose tiles waste nothing
// there, with every weight already in the registers when the streams arrive.
// Four output columns of the down projection, 8 waves for two (k2048_column's sums), four rows a pass
template <int ROWS>
__device__ __forceinline__ void hc_chain_down_exact(const HcChainArgs& p, int n0, float* lds) {
    constexpr int RB = ROWS < 4 ? ROWS : 4, KK = 5;
    const int half = threadIdx.x / 256, warp = threadIdx.x / 32 % 8, lane = threadIdx.x % 32, K = 4 * p.HD;
    const int at = warp * 256 + lane * 8;
    uint2 wq[2][KK];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < KK; ++i)
            if (i * 2048 < K && n0 + 2 * half + j < p.ND)
                wq[j][i] = *reinterpret_cast<const uint2*>(p.wd + (n0 + 2 * half + j) * p.stride_wd + at + i * 2048);
    hc_chain_wait(p.sync + 1, p.M);
    float* red = lds + half * 2 * 8 * ROWS;  // [column][warp][row]
#pragma unroll
    for (int r0 = 0; r0 < ROWS; r0 += 4) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float acc[RB][8];
#pragma unroll
            for (int r = 0; r < RB; ++r)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[r][i] = 0.f;
#pragma unroll
            for (int kk = 0; kk < KK; ++kk) {
                if (kk * 2048 >= K) continue;
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    if (r0 + r >= ROWS) continue;
                    const uint4 av = *reinterpret_cast<const uint4*>(p.rn + (r0 + r) * p.stride_rn + kk * 2048 + at);
                    const uint32_t words[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t w = i < 2 ? wq[j][kk].x : wq[j][kk].y;
                        acc[r][2 * i] += int8_at(w, 2 * i % 4) * bf16_to_f32(static_cast<uint16_t>(words[i] & 0xFFFFu));
                        acc[r][2 * i + 1] += int8_at(w, 2 * i % 4 + 1) * bf16_to_f32(static_cast<uint16_t>(words[i] >> 16));
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                if (r0 + r >= ROWS) continue;
                const float t = lanes32_dpp(tree8(acc[r]));
                if (lane == 0) red[(j * 8 + warp) * ROWS + r0 + r] = t;
            }
        }
    }
    __syncthreads();
    const int n = n0 + 2 * half + warp;
    if (warp < 2 && lane < ROWS && n < p.ND) {
        const float* q = red + warp * 8 * ROWS + lane;
        const float a = (q[0] + q[4 * ROWS]) + (q[2 * ROWS] + q[6 * ROWS]);
        const float b = (q[ROWS] + q[5 * ROWS]) + (q[3 * ROWS] + q[7 * ROWS]);
        uint16_t y = f32_to_bf16_rne((a + b) * p.sd[n]);
        if (n < p.KU) {
            const float x = bf16_to_f32(y) / 4.f;
            y = f32_to_bf16_rne(x * sigmoid_triton(x));
        }
        p.down[lane * p.stride_down + n] = y;
    }
    hc_chain_done(p.sync + 2);
}

// int8_hc_mix_exact_kernel's sums at 1-4 rows for an up projection of up to 256 columns, which fill 16 lanes of its
// 32-lane tile (the others add +0): each half of a wave takes two hidden indices of its own
struct HcChainMixW {
    uint4 q[2][4];
};

__device__ __forceinline__ void hc_chain_mix_load(const HcChainArgs& p, HcChainMixW& wv, int h0, int l16) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
#pragma unroll
        for (int st = 0; st < 4; ++st)
            wv.q[hh][st] = l16 * 16 < p.KU ? *reinterpret_cast<const uint4*>(p.wu + (st * p.HD + h0 + hh) * p.stride_wu + l16 * 16)
                                           : make_uint4(0u, 0u, 0u, 0u);
}

template <int ROWS>
__device__ __forceinline__ void hc_chain_mix_exact(const HcChainArgs& p, const HcChainMixW& wv, int h0, int lane) {
    const int l16 = lane & 15;
    float av[ROWS][16];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        uint4 q[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
        if (l16 * 16 < p.KU) {
            const uint4* ap = reinterpret_cast<const uint4*>(p.down + r * p.stride_down + l16 * 16);
            q[0] = ap[0];
            q[1] = ap[1];
        }
        const uint32_t words[8] = {q[0].x, q[0].y, q[0].z, q[0].w, q[1].x, q[1].y, q[1].z, q[1].w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            av[r][2 * i] = bf16_to_f32(static_cast<uint16_t>(words[i] & 0xFFFFu));
            av[r][2 * i + 1] = bf16_to_f32(static_cast<uint16_t>(words[i] >> 16));
        }
    }
    float v[32];  // gate j = (hh * 4 + r) * 4 + stream
#pragma unroll
    for (int j = 0; j < 32; ++j) v[j] = 0.f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int hh = g / 4, st = g % 4;
        uint32_t w0 = wv.q[hh][st].x, w1 = wv.q[hh][st].y, w2 = wv.q[hh][st].z, w3 = wv.q[hh][st].w;
        // one stream's weights at a time in fp32: they come after the sums before, or the compiler converts all eight
        // together and runs out of registers
        if (g) __asm__ volatile("" : "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3), "+v"(v[(g - 1) / 4 * 16 + (g - 1) % 4]),
                                "+v"(v[(g - 1) / 4 * 16 + (ROWS - 1) * 4 + (g - 1) % 4]));
        const uint32_t ww[4] = {w0, w1, w2, w3};
        float wf[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) wf[i] = int8_at(ww[i / 4], i % 4);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float q[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) q[i] = wf[i] * av[r][i];
            v[(hh * 4 + r) * 4 + st] = tree16(q);
        }
    }
    // the lanes at distances 8, 4, 2, 1, half the gates a lane fewer each time: two stay, a pair of streams
    float buf[16];
#define FT_HALVE(D, COUNT, SRC, DST)                                                       \
    {                                                                                       \
        const bool upper = (lane & (D)) != 0;                                               \
        _Pragma("unroll") for (int j = 0; j < (COUNT) / 2; ++j) {                           \
            const float send = upper ? (SRC)[j] : (SRC)[j + (COUNT) / 2];                    \
            const float keep = upper ? (SRC)[j + (COUNT) / 2] : (SRC)[j];                    \
            (DST)[j] = keep + xor_lane<(D)>(send);                                           \
        }                                                                                   \
    }
    FT_HALVE(8, 32, v, buf)
    FT_HALVE(4, 16, buf, v)
    FT_HALVE(2, 8, v, buf)
    FT_HALVE(1, 4, buf, v)
#undef FT_HALVE
    const int h = h0 + (l16 >> 3), r = (l16 >> 1) & 3, s0 = (lane & 1) * 2;  // the gate's index: hh, row, stream / 2
    float sig[2] = {0.f, 0.f}, x[2] = {0.f, 0.f};
    if (r < ROWS) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int n = (s0 + i) * p.HD + h;
            sig[i] = sigmoid_triton(bf16_to_f32(f32_to_bf16_rne(v[i] * p.su[n])));
            x[i] = bf16_to_f32(p.rn[r * p.stride_rn + n]);
        }
    }
    const float s2 = dpp_xor<1>(sig[0]), x2 = dpp_xor<1>(x[0]), s3 = dpp_xor<1>(sig[1]), x3 = dpp_xor<1>(x[1]);
    if (s0 == 0 && r < ROWS) {
        float acc = __builtin_fmaf(sig[0], x[0], 0.f);
        acc = __builtin_fmaf(sig[1], x[1], acc);
        acc = __builtin_fmaf(s2, x2, acc);
        acc = __builtin_fmaf(s3, x3, acc);
        p.out[r * p.stride_out + h] = f32_to_bf16_rne(acc / 4.f);
    }
}

// 12 waves a SIMD (128 registers): three programs a WGP, all 105 at once on a 42-WGP card
template <int ROWS>
__attribute__((amdgpu_waves_per_eu(12))) __global__ void __launch_bounds__(kThreads) hc_chain_exact_kernel(HcChainArgs p) {
    const uint64_t code = ft_code_here();
    __shared__ float lds[2 * 2 * 8 * 8];
    const int nd = (p.ND + 3) / 4, nu = p.HD / 64;
    int b = blockIdx.x;
    if (b < p.progs) {
        allreduce_stream<bf16_bits, 4>(p.x, p.n, p.base, p.rank, p.slot_bytes, p.counter, p.timeout_ticks, p.wait_log, b,
                                       p.progs);
        hc_chain_done(p.sync);
        return;
    }
    b -= p.progs;
    if (b < p.M) return hc_chain_combine(p, b, lds);
    b -= p.M;
    if (b < nd) return hc_chain_down_exact<ROWS>(p, b * 4, lds);
    b -= nd;
    const int lane = threadIdx.x % 32, h0 = (b * 32 + threadIdx.x / 16) * 2;
    HcChainMixW wv;
    hc_chain_mix_load(p, wv, h0, lane & 15);
    if (b == 0) ft_code_warm<ROWS>(code, 32768, threadIdx.x, kThreads);  // while it would only wait
    hc_chain_wait(p.sync + 2, nd);
    hc_chain_mix_exact<ROWS>(p, wv, h0, lane);
    hc_chain_last(p, nu);
}

template <int kAhead>
__attribute__((amdgpu_waves_per_eu(16))) __global__ void __launch_bounds__(kThreads) hc_chain_kernel(HcChainArgs p) {
    const uint64_t code = ft_code_here();
    __shared__ float lds[4 * 4 * 3 * 4 * 32];
    const int mb = (p.M + 15) / 16, nd = (p.ND + 15) / 16, nu = p.HD / 64;
    int b = blockIdx.x;
    if (b < p.progs) {
        allreduce_stream<bf16_bits, kAhead>(p.x, p.n, p.base, p.rank, p.slot_bytes, p.counter, p.timeout_ticks, p.wait_log,
                                            b, p.progs);
        hc_chain_done(p.sync);
        return;
    }
    b -= p.progs;
    if (b < p.M) return hc_chain_combine(p, b, lds);
    b -= p.M;
    if (b < nd * mb) return hc_chain_down(p, b % nd * 16, b / nd * 16, lds);
    b -= nd * mb;
    if (b == 0) ft_code_warm<100 + kAhead>(code, 32768, threadIdx.x, kThreads);  // while it would only wait
    hc_chain_mix(p, b % nu * 64, b / nu * 16, nd * mb, nu * mb, lds);
}

struct HostAllReduceHcChain {
    template <typename T>
    static T* ptr(const tvm::ffi::TensorView& t) { return static_cast<T*>(t.data_ptr()); }

    static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView counter, int64_t base, int64_t rank, int64_t slot_bytes,
                    int64_t timeout_ticks, int64_t wait_log, tvm::ffi::TensorView res, tvm::ffi::TensorView inj,
                    tvm::ffi::TensorView nw, tvm::ffi::TensorView rn, double eps, tvm::ffi::TensorView wd,
                    tvm::ffi::TensorView sd, tvm::ffi::TensorView down, tvm::ffi::TensorView wu, tvm::ffi::TensorView su,
                    tvm::ffi::TensorView out, tvm::ffi::TensorView sync, int64_t exact, int64_t alone) {
        using namespace host;
        for (const auto* t : {&x, &res, &rn, &wd, &down, &wu, &out}) {
            RuntimeCheck(t->ndim() == 2 && t->stride(1) == 1 && reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                         "hc chain: rows of unit stride, 16-byte aligned");
        }
        const int M = static_cast<int>(x.size(0)), HD = static_cast<int>(x.size(1));
        const int ND = static_cast<int>(wd.size(0)), KU = static_cast<int>(wu.size(1));
        RuntimeCheck(M >= 1 && M <= 32 && HD > 1024 && HD <= 4096 && HD % 512 == 0, "hc chain: 1-32 rows, the hidden size");
        RuntimeCheck((nw.size(0) == HD || nw.size(0) == 4 * HD) && inj.stride(1) == 1, "hc chain: norm weight, inject logits");
        RuntimeCheck(x.stride(0) == HD && res.size(1) == 4 * HD && rn.size(1) == 4 * HD && res.size(0) == M && rn.size(0) == M,
                     "hc chain: 4 streams");
        RuntimeCheck(wd.size(1) == 4 * HD && wu.size(0) == 4 * HD && KU % 256 == 0 && KU <= ND && down.size(1) == ND &&
                     down.size(0) == M && out.size(0) == M && out.size(1) == HD, "hc chain: the projections' shapes");
        RuntimeCheck(sd.size(0) == ND && su.size(0) == 4 * HD && sync.size(0) == 4 && inj.size(1) >= 4, "hc chain: operands");
        RuntimeCheck(res.stride(0) % 8 == 0 && rn.stride(0) % 8 == 0 && down.stride(0) % 8 == 0 && wd.stride(0) % 16 == 0 &&
                     wu.stride(0) % 16 == 0, "hc chain: 16-byte row strides");
        RuntimeCheck(alone || (int64_t{2} * M * HD <= slot_bytes && streams(int64_t{2} * M * HD, 2) && (rank == 0 || rank == 1)),
                     "hc chain: slot, ranks");
        const int64_t bytes = int64_t{2} * M * HD;
        const int progs = alone ? 0 : bytes > 32768 ? 2 : 1;
        const HcChainArgs p{ptr<bf16_bits>(x), int64_t{1} * M * HD, reinterpret_cast<char*>(base), static_cast<int>(rank),
                            slot_bytes, ptr<unsigned long long>(counter), timeout_ticks,
                            reinterpret_cast<unsigned long long*>(wait_log), ptr<uint16_t>(res), ptr<const uint16_t>(inj),
                            ptr<const uint16_t>(nw), ptr<uint16_t>(rn), ptr<const int8_t>(wd), ptr<const float>(sd),
                            ptr<uint16_t>(down), ptr<const int8_t>(wu), ptr<const float>(su), ptr<uint16_t>(out),
                            ptr<int>(sync), M, HD, ND, KU, static_cast<int>(nw.size(0) == HD), progs, static_cast<float>(eps),
                            res.stride(0), inj.stride(0), rn.stride(0), wd.stride(0), down.stride(0), wu.stride(0),
                            out.stride(0)};
        if (exact) {
            RuntimeCheck(M <= 4 && KU <= 256 && HD <= 2560, "hc chain: the GEMVs' sums at 1-4 rows");
            auto launch = LaunchKernel(progs + M + (ND + 3) / 4 + HD / 64, kThreads, x.device());
            switch (M) {
                case 1: launch(hc_chain_exact_kernel<1>, p); break;
                case 2: launch(hc_chain_exact_kernel<2>, p); break;
                case 3: launch(hc_chain_exact_kernel<3>, p); break;
                default: launch(hc_chain_exact_kernel<4>, p); break;
            }
            return;
        }
        const int mb = (M + 15) / 16;
        auto launch = LaunchKernel(progs + M + mb * ((ND + 15) / 16 + HD / 64), kThreads, x.device());
        launch(bytes <= 65536 ? hc_chain_kernel<4> : hc_chain_kernel<8>, p);
    }
};

}  // namespace
