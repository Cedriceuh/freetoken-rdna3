#include "wmma.cuh"

// A prompt's gated delta rule on gfx11's matrix cores (kernel/gdn_delta.py), in one launch: a group of 8 waves walks one
// request's tokens for one value head, 64 at a time, each wave holding 16 of the 128 value columns of the state.
//   n_t = beta_t (v_t - a_t S_(t-1)^T k_t),  S_t = a_t S_(t-1) + k_t n_t^T,  o_t = scale S_t^T q_t,  a_t = exp(decay)
// Over a chunk that starts from S, with g the decay summed from the chunk's first token on:
//   (I + L) n = beta (v - e^g K S),  L[t, s] = beta_t e^(g_t - g_s) k_t.k_s (s < t)
//   o = scale (e^g Q S + M n),       M[t, s] = e^(g_t - g_s) q_t.k_s (s <= t)
//   S' = e^(g_last) S + K^T (e^(g_last - g) n)
// L, M and the inverses of the 16 x 16 diagonal blocks are the same for the 8 waves: each makes a part, in shared memory.
// The operands are bf16, the sums and the state fp32.
namespace {

constexpr int kDeltaWaves = 8, kDeltaDim = 128;
static_assert(kDeltaWaves * 16 == kDeltaDim);

// Blocks of 16 x 16 in one piece each: a wave reads one with every bank busy (gd_half). With whole rows of 64 its 16 rows
// would meet in the same banks, and the reads of 8 waves take ten times the products they feed.
struct DeltaShared {
    uint16_t mix[4][4][16][16];                  // M: tokens t, tokens s
    uint16_t low[4][4][16][16];                  // -L below the diagonal blocks, inverse - I in them
    uint16_t keys[kDeltaDim / 16][4][16][16];    // K^T: dimensions, tokens
};

typedef const __attribute__((address_space(4))) int64_t* delta_longs;  // read by scalar loads
typedef const __attribute__((address_space(4))) int32_t* delta_ints;

struct DeltaChunk {  // the same for the whole group: scalar registers
    const uint16_t *q, *k, *v;
    const float *g, *beta;
    uint16_t* out;
    int m;
};

template <class T>
__device__ __forceinline__ const T& gd_at(const T* base, uint32_t bytes) {  // a wave's address + a lane's offset
    return *reinterpret_cast<const T*>(reinterpret_cast<const char*>(base) + bytes);
}

__device__ __forceinline__ wm_s16 gd_load(const uint16_t* base, uint32_t bytes) {
    const uint4 lo = gd_at(reinterpret_cast<const uint4*>(base), bytes), up = gd_at(reinterpret_cast<const uint4*>(base) + 1, bytes);
    return __builtin_bit_cast(wm_s16, wm_u8{lo.x, lo.y, lo.z, lo.w, up.x, up.y, up.z, up.w});
}

// row l16 of a shared block as a factor: half a row a lane, the other half from the lane 16 away
__device__ __forceinline__ uint4 gd_half(const uint16_t (&block)[16][16], int l16, int hi) {
    return *reinterpret_cast<const uint4*>(&block[l16][8 * hi]);
}
__device__ __forceinline__ wm_s16 gd_whole(const uint4& half, int hi) {
    const uint32_t x[4] = {half.x, half.y, half.z, half.w};
    wm_u8 w;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t o = __builtin_amdgcn_permlanex16(x[i], x[i], 0x76543210u, 0xfedcba98u, false, false);
        w[i] = hi ? o : x[i], w[i + 4] = hi ? x[i] : o;
    }
    return __builtin_bit_cast(wm_s16, w);
}

// lane LANE's value (of the lane's own 16) in every lane
template <int LANE>
__device__ __forceinline__ float gd_from(float x) {
    const uint32_t u = __float_as_uint(x);
    return __uint_as_float(__builtin_amdgcn_permlane16(u, u, LANE * 0x11111111u, LANE * 0x11111111u, false, false));
}
// x: a value a token, token l16 ^ hi of 16 in a lane; to the rows of a product, tokens 2 i + hi
__device__ __forceinline__ wm_f8 gd_rows(float x) {
    return {gd_from<0>(x), gd_from<2>(x), gd_from<4>(x), gd_from<6>(x), gd_from<8>(x), gd_from<10>(x), gd_from<12>(x), gd_from<14>(x)};
}

template <int J>
__device__ __forceinline__ float gd_dot(float row, const float (&x)[16], float f) {  // f + sum over j < J of row_j x_j
    if constexpr (J == 0) return f;
    else return __builtin_fmaf(gd_from<J - 1>(row), x[J - 1], gd_dot<J - 1>(row, x, f));
}
// x: column l16 of the inverse of I - z, z a product's rows (2 i + hi), zero from the diagonal on
template <int I>
__device__ __forceinline__ void gd_inverse(const wm_f8& z, float (&x)[16], int l16, int hi) {
    if constexpr (I < 16) {
        const float mine = z[I / 2];
        const float other = wm_other(mine);  // outside the choice: every lane must take part
        x[I] = gd_dot<I>(I % 2 == hi ? mine : other, x, I == l16 ? 1.f : 0.f);
        gd_inverse<I + 1>(z, x, l16, hi);
    }
}

// one chunk of 64 tokens (FULL), or of the last m
template <bool FULL>
__device__ __forceinline__ void gdn_delta_chunk(DeltaShared& w, const DeltaChunk& c, wm_f8 (&s)[kDeltaDim / 16], int wave, int lane,
                                                int krow, int heads, float scale) {
    constexpr int A = kDeltaDim / 16;
    const int l16 = lane & 15, hi = lane >> 4, vrow = heads * kDeltaDim, m = FULL ? 64 : c.m;
    // byte offsets of a lane: token l16 of a block of 16 (factors), token hi of a pair (a product's rows)
    const uint32_t of_token = l16 * krow * 2, of_value = (hi * vrow + l16) * 2;
    const auto token = [&](const uint16_t* base, int b, int d) {  // 16 dimensions of token 16 b + l16; past the end the first one
        if constexpr (FULL) return gd_load(base + 16 * b * krow + d, of_token);
        else return gd_load(base + d, static_cast<uint32_t>((16 * b + l16 < m ? 16 * b + l16 : 0) * krow * 2));
    };
    const auto gate = [&](const float* base, int b, int i) {  // token 16 b + i
        if constexpr (FULL) return gd_at(base + 16 * b * heads, static_cast<uint32_t>(i * heads * 4));
        else return gd_at(base, static_cast<uint32_t>((16 * b + i < m ? 16 * b + i : 0) * heads * 4));
    };
    float decay[4], beta[4];  // tokens 16 b + (l16 ^ hi): see gd_rows
#pragma unroll
    for (int b = 0; b < 4; ++b) decay[b] = gate(c.g, b, l16 ^ hi), beta[b] = gate(c.beta, b, l16 ^ hi);
    const float last = c.g[(m - 1) * heads];
    // K^T: a lane moves 32 dimensions of one token
    {
        const int half = wave % 2 * 32, a = wave / 2 * 2;
        const bool on = FULL || half + lane < m;
        const uint4* p = reinterpret_cast<const uint4*>(c.k + (FULL ? half * krow : 0) + 16 * a);
        const uint32_t of_lane = (FULL ? lane : on ? half + lane : 0) * krow * 2;
        uint4 x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = gd_at(p + j, of_lane);
        wm_fence();
        uint16_t* to = &w.keys[a][half / 16 + hi][0][l16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t y[4] = {x[j].x, x[j].y, x[j].z, x[j].w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint16_t* o = to + j / 2 * (4 * 16 * 16) + (8 * (j & 1) + 2 * i) * 16;
                o[0] = on ? static_cast<uint16_t>(y[i]) : 0, o[16] = on ? static_cast<uint16_t>(y[i] >> 16) : 0;
            }
        }
    }
    // the 10 blocks of M and the 10 of L: waves 0 to 3 make three, waves 4 to 7 one and a diagonal block of L, which they invert
    // What only depends on a lane's place would be made once, before the loop over the chunks, and wait in scratch memory: own, and
    // lane further down, are copies the compiler knows nothing about.
    int own = lane;
    if constexpr (FULL) asm volatile("" : "+v"(own));
    for (int turn = 0; turn < (wave < 4 ? 3 : 2); ++turn) {
        const int l16 = own & 15, hi = own >> 4 & 1;
        const bool diagonal = wave >= 4 && turn == 0;
        const int task = wave < 4 ? wave + 4 * turn : 8 + wave;  // of the 16 others: 0 to 9 M, 10 to 15 L below the diagonal
        const bool of_keys = diagonal || task >= 10;
        const int pair = task % 10, low = pair < 1 ? 0 : pair < 3 ? 1 : 2;
        const int b = diagonal ? wave - 4 : task >= 10 ? low + 1 : pair < 1 ? 0 : pair < 3 ? 1 : pair < 6 ? 2 : 3;
        const int e = diagonal ? b : task >= 10 ? pair - low * (low + 1) / 2 : pair - b * (b + 1) / 2;
        const int col = 16 * e + l16;
        const uint16_t* rows = of_keys ? c.k : c.q;
        const float gs = gate(c.g, e, l16);
        wm_f8 z = kWmZero;
#pragma unroll
        for (int a = 0; a < A; a += 4) {  // four steps' factors on their way at a time
            wm_s16 f[4], h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) f[j] = token(rows, b, 16 * (a + j)), h[j] = token(c.k, e, 16 * (a + j));
            wm_fence();
#pragma unroll
            for (int j = 0; j < 4; ++j) z = wm_bf16(f[j], h[j], z);
        }
        const wm_f8 gt = gd_rows(b < 2 ? b < 1 ? decay[0] : decay[1] : b < 3 ? decay[2] : decay[3]);
        const wm_f8 bt = gd_rows(b < 2 ? b < 1 ? beta[0] : beta[1] : b < 3 ? beta[2] : beta[3]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = 16 * b + 2 * i + hi;
            const bool on = (FULL || (t < m && col < m)) && (of_keys ? col < t : col <= t);
            z[i] = on ? z[i] * wm_expe(__builtin_fminf(gt[i] - gs, 0.f)) * (of_keys ? -bt[i] : 1.f) : 0.f;
        }
        if (diagonal) {
            float x[16];
            gd_inverse<0>(z, x, l16, hi);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float y = hi ? x[2 * i + 1] : x[2 * i];
                z[i] = 2 * i + hi > l16 ? y : 0.f;
            }
        }
        uint16_t* to = of_keys ? &w.low[b][e][hi][l16] : &w.mix[b][e][hi][l16];
#pragma unroll
        for (int i = 0; i < 8; ++i) to[32 * i] = wm_near(z[i]);
    }
    wm_f8 r[4], o[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) r[b] = o[b] = kWmZero;
    {
        wm_s16 f[4], h[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) f[b] = token(c.k, b, 0);
        wm_fence();
#pragma unroll
        for (int a = 0; a < A; ++a) {  // each product's factors arrive during the one before
            const wm_s16 y = wm_column(s[a], hi);
#pragma unroll
            for (int b = 0; b < 4; ++b) h[b] = token(c.q, b, 16 * a);
            wm_fence();
#pragma unroll
            for (int b = 0; b < 4; ++b) r[b] = wm_bf16(f[b], y, r[b]);
            if (a + 1 < A) {
#pragma unroll
                for (int b = 0; b < 4; ++b) f[b] = token(c.k, b, 16 * (a + 1));
                wm_fence();
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) o[b] = wm_bf16(h[b], y, o[b]);
        }
    }
    {
        uint16_t v[4][8];
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = 16 * b + 2 * i;
                if constexpr (FULL) v[b][i] = gd_at(c.v + t * vrow, of_value);
                else v[b][i] = gd_at(c.v, static_cast<uint32_t>(((t + hi < m ? t + hi : 0) * vrow + l16) * 2));
            }
        wm_fence();
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const wm_f8 e = gd_rows(wm_expe(decay[b])), bt = gd_rows(beta[b]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float y = bt[i] * (wm_bf16_to_f32(v[b][i]) - e[i] * r[b][i]);
                r[b][i] = FULL || 16 * b + 2 * i + hi < m ? y : 0.f;
                o[b][i] *= e[i];
            }
        }
    }
    if constexpr (FULL) asm volatile("" : "+v"(lane));
    const int place = lane & 15, side = lane >> 4 & 1;
    const float fade = wm_expe(last);
#pragma unroll
    for (int a = 0; a < A; ++a) s[a] *= fade;
    __syncthreads();
    wm_s16 n[4];
    {
        uint4 f[4][4], h[4][4];
        const auto load = [&](int b) {
#pragma unroll
            for (int e = 0; e <= b; ++e) f[b][e] = gd_half(w.low[b][e], place, side), h[b][e] = gd_half(w.mix[b][e], place, side);
            wm_fence();
        };
        if (FULL) load(0);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (!FULL) load(b);
            else if (b < 3) load(b + 1);
            wm_f8 x = r[b];
#pragma unroll
            for (int e = 0; e < b; ++e) x = wm_bf16(gd_whole(f[b][e], side), n[e], x);
            x = wm_bf16(gd_whole(f[b][b], side), wm_column(x, side), x);
            n[b] = wm_column(x, side);
            r[b] = x;
#pragma unroll
            for (int e = 0; e <= b; ++e) o[b] = wm_bf16(gd_whole(h[b][e], side), n[e], o[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = 16 * b + 2 * i;
            const uint16_t y = wm_near(o[b][i] * scale);
            if constexpr (FULL) const_cast<uint16_t&>(gd_at(c.out + t * vrow, of_value)) = y;
            else if (t + side < m) const_cast<uint16_t&>(gd_at(c.out + t * vrow, of_value)) = y;
        }
#pragma unroll
    for (int b = 0; b < 4; ++b) n[b] = wm_column(r[b] * gd_rows(wm_expe(last - decay[b])), side);
    {
        uint4 f[2][4];
        const auto load = [&](int a) {
#pragma unroll
            for (int b = 0; b < 4; ++b) f[a & 1][b] = gd_half(w.keys[a][b], place, side);
            wm_fence();
        };
        load(0);
#pragma unroll
        for (int a = 0; a < A; ++a) {
            if (a + 1 < A) load(a + 1);
#pragma unroll
            for (int b = 0; b < 4; ++b) s[a] = wm_bf16(gd_whole(f[a & 1][b], side), n[b], s[a]);
        }
    }
    __syncthreads();
}

// The whole chunks (LAST = false), then in a launch of their own the tokens after them: in one kernel the few values the last
// chunk needs would be made before the loop and wait for it in scratch memory, which has stopped a card before.
template <bool LAST, bool AHEAD>
__global__ void __launch_bounds__(32 * kDeltaWaves) gdn_delta_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta, float* __restrict__ states, uint16_t* __restrict__ out,
    const int64_t* __restrict__ starts, const int64_t* __restrict__ ends, const int32_t* __restrict__ slots, int heads, int key_heads,
    float scale) {
    __shared__ __align__(16) DeltaShared shared;
    constexpr int A = kDeltaDim / 16;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32), lane = threadIdx.x % 32, l16 = lane & 15, hi = lane >> 4;
    const int seq = blockIdx.x / heads, head = blockIdx.x % heads, key_head = head / (heads / key_heads);
    const int64_t start = ((delta_longs)starts)[seq];
    const int n = static_cast<int>(((delta_longs)ends)[seq] - start), krow = key_heads * kDeltaDim, vrow = heads * kDeltaDim;
    DeltaChunk c = {q + start * krow + key_head * kDeltaDim, k + start * krow + key_head * kDeltaDim,
                    v + start * vrow + head * kDeltaDim + wave * 16, g + start * heads + head, beta + start * heads + head,
                    out + start * vrow + head * kDeltaDim + wave * 16, 64};
    const int whole = n / 64 * 64;
    if (LAST) {
        if (whole == n) return;
        c.q += whole * krow, c.k += whole * krow, c.v += whole * vrow, c.g += whole * heads, c.beta += whole * heads, c.out += whole * vrow;
        c.m = n - whole;
    } else if (whole == 0) return;
    float* state = states + ((static_cast<int64_t>(((delta_ints)slots)[seq]) * heads + head) * kDeltaDim + wave * 16 + l16) * kDeltaDim;
    wm_f8 s[A];  // s[a][i]: key dimension 16 a + 2 i + hi, value column 16 wave + l16
#pragma unroll
    for (int a = 0; a < A; ++a)
#pragma unroll
        for (int i = 0; i < 8; ++i) s[a][i] = state[16 * a + 2 * i + hi];

    if constexpr (LAST) gdn_delta_chunk<false>(shared, c, s, wave, lane, krow, heads, scale);
    else for (int t0 = 0; t0 < whole; t0 += 64) {
        // the next chunk's cache lines start on their way: q and k (two lines a token), then v, g and beta. Up to two requests
        // the groups wait for memory; past that the card is full and the extra reads only cost.
        uint32_t early[2] = {0u, 0u};
        if (AHEAD && t0 + 128 <= whole) {
            early[0] = gd_at(reinterpret_cast<const uint32_t*>((wave < 4 ? c.k : c.q) + (64 + wave % 4 * 16) * krow),
                             static_cast<uint32_t>((lane / 2 * krow + lane % 2 * 64) * 2));
            const int t = 64 + wave % 2 * 32;
            early[1] = wave < 4 ? gd_at(reinterpret_cast<const uint32_t*>((wave < 2 ? c.g : c.beta) + t * heads), static_cast<uint32_t>(lane * heads * 4))
                                : gd_at(reinterpret_cast<const uint32_t*>(c.v - wave * 16 + t * vrow + (wave / 2 - 2) * 64), static_cast<uint32_t>(lane * vrow * 2));
        }
        gdn_delta_chunk<true>(shared, c, s, wave, lane, krow, heads, scale);
        asm volatile("" ::"v"(early[0]), "v"(early[1]));
        c.q += 64 * krow, c.k += 64 * krow, c.v += 64 * vrow, c.g += 64 * heads, c.beta += 64 * heads, c.out += 64 * vrow;
    }
#pragma unroll
    for (int a = 0; a < A; ++a)
#pragma unroll
        for (int i = 0; i < 8; ++i) state[16 * a + 2 * i + hi] = s[a][i];
}

struct GdnDelta {
    static void run(tvm::ffi::TensorView q, tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView g,
                    tvm::ffi::TensorView beta, tvm::ffi::TensorView states, tvm::ffi::TensorView out,
                    tvm::ffi::TensorView starts, tvm::ffi::TensorView ends, tvm::ffi::TensorView slots, double scale, bool tail) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto T = SymbolicSize{"tokens"};
        auto HK = SymbolicSize{"key heads"};
        auto HV = SymbolicSize{"value heads"};
        auto D = SymbolicSize{"head dimension"};
        auto P = SymbolicSize{"state slots"};
        auto N = SymbolicSize{"requests"};
        auto dt = SymbolicDType{};
        TensorMatcher({T, HK, D}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(q);
        TensorMatcher({T, HK, D}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(k);
        TensorMatcher({T, HV, D}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(v);
        TensorMatcher({T, HV, D}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        TensorMatcher({T, HV}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(g);
        TensorMatcher({T, HV}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(beta);
        TensorMatcher({P, HV, D, D}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(states);
        TensorMatcher({N}).with_dtype<int64_t>().with_device<kDLCUDA, kDLROCM>(device).verify(starts);
        TensorMatcher({N}).with_dtype<int64_t>().with_device<kDLCUDA, kDLROCM>(device).verify(ends);
        TensorMatcher({N}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(slots);
        const auto d = dt.unwrap();
        RuntimeCheck(d.code == kDLBfloat && d.bits == 16 && d.lanes == 1, "delta rule: bfloat16 q, k, v");
        const int hk = static_cast<int>(HK.unwrap()), hv = static_cast<int>(HV.unwrap()), n = static_cast<int>(N.unwrap());
        RuntimeCheck(D.unwrap() == kDeltaDim && hv % hk == 0, "delta rule: heads of 128 dimensions");
        const auto launch = [&](auto kernel) {
            LaunchKernel(n * hv, 32 * kDeltaWaves, device.unwrap())(
                kernel, static_cast<const uint16_t*>(q.data_ptr()), static_cast<const uint16_t*>(k.data_ptr()),
                static_cast<const uint16_t*>(v.data_ptr()), static_cast<const float*>(g.data_ptr()),
                static_cast<const float*>(beta.data_ptr()), static_cast<float*>(states.data_ptr()),
                static_cast<uint16_t*>(out.data_ptr()), static_cast<const int64_t*>(starts.data_ptr()),
                static_cast<const int64_t*>(ends.data_ptr()), static_cast<const int32_t*>(slots.data_ptr()), hv, hk, static_cast<float>(scale));
        };
        if (T.unwrap() >= 64) launch(n <= 2 ? gdn_delta_kernel<false, true> : gdn_delta_kernel<false, false>);
        if (tail) launch(gdn_delta_kernel<true, false>);
    }
};

}  // namespace
