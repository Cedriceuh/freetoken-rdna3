#include <freetoken/tensor.h>
#include <freetoken/utils.cuh>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

// FREETOKEN_NVFP4_PROMPT: a projection of the routed NVFP4 experts over a prompt read's rows, on gfx11's matrix cores,
// without scratch memory. The routes come sorted by expert in blocks of BM (kernel/triton/moe_align.py), an expert's last
// block padded. A program is one wave: a block's rows against NB x 16 weight rows. The weights of 32 columns are read and
// decoded once for all the block's rows: a 4-bit code times its group's e4m3 scale has at most 6 significant bits, exact
// in bf16, so the scale goes into the byte tables the codes are looked up in. Each v_wmma adds 16 x 16 x 16 products to
// fp32 sums; the row's fp32 scale (and the routed weight) multiplies them once, at the end. Rows go 16 at a time and the
// empty sixteens of a padded block are skipped. A route's bits depend on neither the other routes nor their number.
//
// A matrix operand: lane l holds 16 columns of row l % 16 (lanes 16-31 repeat 0-15); the result's register i, lane l is
// [activation row 2 i + l / 16][weight row l % 16]. Both operands hold their columns in the order 0 2 4 6 1 3 5 7, which
// the byte lookups give without a last shuffle.
namespace {

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define FT_NP_GFX11 1
#else
#define FT_NP_GFX11 0
#endif

typedef short np_s16 __attribute__((ext_vector_type(16)));
typedef uint32_t np_u8 __attribute__((ext_vector_type(8)));
typedef float np_f8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ np_f8 np_wmma(const np_u8& a, const np_u8& b, const np_f8& c) {
#if FT_NP_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(np_s16, a), __builtin_bit_cast(np_s16, b), c);
#else
    return c;  // host pass; run() refuses other GPUs
#endif
}

// bytes 0-3 of lo and 4-7 of hi, by sel
__device__ __forceinline__ uint32_t np_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
#if FT_NP_GFX11
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    return hi ^ lo ^ sel;
#endif
}

__device__ __forceinline__ int np_uniform(int v) {
#if FT_NP_GFX11
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

__device__ __forceinline__ uint16_t np_f32_to_bf16(float f) {
    if (f != f) return 0x7FFFu;
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// 16 activation columns (bf16 pairs 0 1 | 2 3 | ...) in the operands' column order
__device__ __forceinline__ np_u8 np_columns(const uint4& p, const uint4& q) {
    np_u8 r;
    r[0] = np_perm(p.y, p.x, 0x05040100u);
    r[1] = np_perm(p.w, p.z, 0x05040100u);
    r[2] = np_perm(p.y, p.x, 0x07060302u);
    r[3] = np_perm(p.w, p.z, 0x07060302u);
    r[4] = np_perm(q.y, q.x, 0x05040100u);
    r[5] = np_perm(q.w, q.z, 0x05040100u);
    r[6] = np_perm(q.y, q.x, 0x07060302u);
    r[7] = np_perm(q.w, q.z, 0x07060302u);
    return r;
}

// 16 e2m1 codes (nibble j = column j) times their e4m3 scale (a byte), as bf16 in the operands' column order
__device__ __forceinline__ np_u8 np_weights(uint32_t x0, uint32_t x1, uint32_t scale_byte) {
    const float mag = __uint_as_float((scale_byte & 0x7Fu) << 20) * 0x1p120f;  // subnormals included
    const float s = scale_byte & 0x80u ? -mag : mag;
    // the products by 0 0.5 1 1.5 | 2 3 4 6, their bf16 low and high bytes as two tables of 8
    const uint32_t v1 = __float_as_uint(0.5f * s), v2 = __float_as_uint(s), v3 = __float_as_uint(1.5f * s);
    const uint32_t v4 = __float_as_uint(2.f * s), v5 = __float_as_uint(3.f * s), v6 = __float_as_uint(4.f * s);
    const uint32_t v7 = __float_as_uint(6.f * s);
    const uint32_t t01 = v1 & 0xFFFF0000u, t23 = np_perm(v3, v2, 0x07060302u);
    const uint32_t t45 = np_perm(v5, v4, 0x07060302u), t67 = np_perm(v7, v6, 0x07060302u);
    const uint32_t lo0 = np_perm(t23, t01, 0x06040200u), hi0 = np_perm(t23, t01, 0x07050301u);
    const uint32_t lo1 = np_perm(t67, t45, 0x06040200u), hi1 = np_perm(t67, t45, 0x07050301u);
    const uint32_t x[2] = {x0, x1};
    np_u8 r;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t even = x[j] & 0x07070707u, odd = (x[j] >> 4) & 0x07070707u;
        const uint32_t h0 = np_perm(hi1, hi0, even) ^ ((x[j] << 4) & 0x80808080u);
        const uint32_t h1 = np_perm(hi1, hi0, odd) ^ (x[j] & 0x80808080u);
        const uint32_t l0 = np_perm(lo1, lo0, even), l1 = np_perm(lo1, lo0, odd);
        r[4 * j] = np_perm(h0, l0, 0x05010400u);
        r[4 * j + 1] = np_perm(h0, l0, 0x07030602u);
        r[4 * j + 2] = np_perm(h1, l1, 0x05010400u);
        r[4 * j + 3] = np_perm(h1, l1, 0x07030602u);
    }
    return r;
}

struct NpArgs {
    const uint16_t* a;      // activations, a row a token (row_div = top_k) or a route (row_div = 1)
    const uint8_t* packed;  // [slot, row, K / 2]
    const uint8_t* scale;   // [slot, row, K / 16] e4m3
    const float* glob;      // [slot, row]
    const float* tw;        // [routes] or null: the routed weights
    const int* sorted;      // routes by expert, padded with the number of routes
    const int* slot;        // [blocks]
    const int* padded;      // [1]: how many of `sorted` are in use
    uint16_t* out;          // [routes, N]
    int routes, row_div, N, K, ntiles;
    int64_t sa, spe, spn, sse, ssn, sge, so;
};

template <int NB, int MT>
__global__ void __launch_bounds__(32) nvfp4_prompt_kernel(NpArgs p) {
    constexpr int kRows = 16 * MT;
    const int block = blockIdx.x / p.ntiles, tile = blockIdx.x % p.ntiles;
    if (block * kRows >= *p.padded) return;
    const int lane = threadIdx.x, l16 = lane & 15, up = lane >> 4;
    const int* ids = p.sorted + block * kRows;
    int used = 0;  // sixteens with a route
    const uint4* arow[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int id = ids[16 * t + l16];
        used += np_uniform(ids[16 * t]) < p.routes;
        arow[t] = reinterpret_cast<const uint4*>(p.a + (id < p.routes ? id / p.row_div : 0) * p.sa);
    }
    const int64_t slot = np_uniform(p.slot[block]);
    // the first sixteen of the weight rows; the others are at uniform distances
    const int n0 = tile * NB * 16 + l16;
    const char* wrow = reinterpret_cast<const char*>(p.packed + slot * p.spe + n0 * p.spn);
    const char* srow = reinterpret_cast<const char*>(p.scale + slot * p.sse + n0 * p.ssn);
    np_f8 d[MT][NB];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int b = 0; b < NB; ++b) d[t][b] = np_f8(0.f);

    // Rows of 4 KB (2048 bf16 columns) put a column of every row in one L2 channel, and the waves of a launch run in
    // step: each starts at a column of its own, by the expert's slot and its weight rows. The sums' order, so a route's last
    // bits, thus follow the slot its expert holds, not the other routes
    const int steps = p.K / 32, turn = static_cast<int>((slot * 5 + tile * 7) % steps);
#pragma unroll 1
    for (int kk = 0; kk < steps; ++kk) {
        const int k = kk + turn < steps ? kk + turn : kk + turn - steps;
        uint4 code[NB];
        uint32_t sc[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            code[b] = *reinterpret_cast<const uint4*>(wrow + (b * 16 * p.spn + k * 16));
            sc[b] = *reinterpret_cast<const uint16_t*>(srow + (b * 16 * p.ssn + k * 2));
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4 act[MT][2];
#pragma unroll
            for (int t = 0; t < MT; ++t)
                if (t < used) {
                    act[t][0] = arow[t][4 * k + 2 * half];
                    act[t][1] = arow[t][4 * k + 2 * half + 1];
                }
            np_u8 w[NB];
#pragma unroll
            for (int b = 0; b < NB; ++b)
                w[b] = half ? np_weights(code[b].z, code[b].w, sc[b] >> 8) : np_weights(code[b].x, code[b].y, sc[b]);
#pragma unroll
            for (int t = 0; t < MT; ++t)
                if (t < used) {
                    const np_u8 x = np_columns(act[t][0], act[t][1]);
#pragma unroll
                    for (int b = 0; b < NB; ++b) d[t][b] = np_wmma(x, w[b], d[t][b]);
                }
        }
    }
    float glob[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) glob[b] = p.glob[slot * p.sge + n0 + 16 * b];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t >= used) break;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int id = ids[16 * t + 2 * i + up];
            if (id < p.routes) {
                const float f = p.tw != nullptr ? p.tw[id] : 1.f;
                uint16_t* o = p.out + id * p.so + tile * NB * 16 + l16;
#pragma unroll
                for (int b = 0; b < NB; ++b) o[16 * b] = np_f32_to_bf16(d[t][b][i] * glob[b] * f);
            }
        }
    }
}

// The same with W waves a program (blockDim / 32) that read the block's activations once for all, 32 columns at a time,
// through LDS: two buffers, the next columns on their way while the waves work on these. MT sixteens of routes: the more,
// the fewer times an expert's weights are read and decoded
template <int NB, int MT>
__device__ __forceinline__ void np_shared_block(const NpArgs& p, uint4 (*buf)[MT * 64], const int* ids, int used, int64_t slot, int tile) {
    const int threads = blockDim.x, lane = threadIdx.x & 31, wave = threadIdx.x >> 5, l16 = lane & 15, up = lane >> 4;
    const int n0 = (tile * (threads >> 5) + wave) * NB * 16 + l16;
    const char* wrow = reinterpret_cast<const char*>(p.packed + slot * p.spe + n0 * p.spn);
    const char* srow = reinterpret_cast<const char*>(p.scale + slot * p.sse + n0 * p.ssn);
    // this thread's parts of every step: a part's 8 columns are read in memory order, 2 parts make an operand's 16
    constexpr int kMine = 4;  // a thread a route or more
    const uint4* from[kMine];
    bool mine[kMine];
#pragma unroll
    for (int j = 0; j < kMine; ++j) {
        const int e = threadIdx.x + j * threads;
        mine[j] = e < 64 * used;
        const int id = mine[j] ? ids[e >> 2] : p.routes;
        from[j] = reinterpret_cast<const uint4*>(p.a + (id < p.routes ? id / p.row_div : 0) * p.sa) + (e & 3);
    }
    np_f8 d[MT][NB];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int b = 0; b < NB; ++b) d[t][b] = np_f8(0.f);

    const int steps = p.K / 32, turn = static_cast<int>((slot * 5 + tile * 7) % steps);
    uint4 next[kMine];
#pragma unroll
    for (int j = 0; j < kMine; ++j)
        if (mine[j]) next[j] = from[j][4 * turn];
#pragma unroll 1
    for (int kk = 0; kk < steps; ++kk) {
        const int k = kk + turn < steps ? kk + turn : kk + turn - steps;
        uint4* to = buf[kk & 1];
#pragma unroll
        for (int j = 0; j < kMine; ++j)
            if (mine[j]) {
                const uint4 v = next[j];
                to[threadIdx.x + j * threads] = make_uint4(np_perm(v.y, v.x, 0x05040100u), np_perm(v.w, v.z, 0x05040100u),
                                                           np_perm(v.y, v.x, 0x07060302u), np_perm(v.w, v.z, 0x07060302u));
            }
        uint4 code[NB];
        uint32_t sc[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            code[b] = *reinterpret_cast<const uint4*>(wrow + (b * 16 * p.spn + k * 16));
            sc[b] = *reinterpret_cast<const uint16_t*>(srow + (b * 16 * p.ssn + k * 2));
        }
        if (kk + 1 < steps) {
            const int k1 = k + 1 < steps ? k + 1 : 0;
#pragma unroll
            for (int j = 0; j < kMine; ++j)
                if (mine[j]) next[j] = from[j][4 * k1];
        }
        __syncthreads();
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            np_u8 w[NB];
#pragma unroll
            for (int b = 0; b < NB; ++b)
                w[b] = half ? np_weights(code[b].z, code[b].w, sc[b] >> 8) : np_weights(code[b].x, code[b].y, sc[b]);
#pragma unroll
            for (int t = 0; t < MT; ++t)
                if (t < used) {
                    const uint4 x0 = to[(16 * t + l16) * 4 + 2 * half], x1 = to[(16 * t + l16) * 4 + 2 * half + 1];
                    const np_u8 x = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                    for (int b = 0; b < NB; ++b) d[t][b] = np_wmma(x, w[b], d[t][b]);
                }
        }
    }
    float glob[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) glob[b] = p.glob[slot * p.sge + n0 + 16 * b];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t >= used) break;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int id = ids[16 * t + 2 * i + up];
            if (id < p.routes) {
                const float f = p.tw != nullptr ? p.tw[id] : 1.f;
                uint16_t* o = p.out + id * p.so + n0;
#pragma unroll
                for (int b = 0; b < NB; ++b) o[16 * b] = np_f32_to_bf16(d[t][b][i] * glob[b] * f);
            }
        }
    }
}

template <int NB>
__global__ void __launch_bounds__(512) nvfp4_prompt_shared_kernel(NpArgs p) {
    __shared__ uint4 buf[2][4 * 64];
    const int block = blockIdx.x / p.ntiles, tile = blockIdx.x % p.ntiles;
    if (block * 64 >= *p.padded) return;
    const int* ids = p.sorted + block * 64;
    int used = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) used += np_uniform(ids[16 * t]) < p.routes;
    np_shared_block<NB, 4>(p, buf, ids, used, np_uniform(p.slot[block]), tile);
}

// Two blocks of 64 a program, together where they are the same expert's: its weights are decoded once for both. Else, or
// for a last block alone, one after the other
template <int NB>
__global__ void __launch_bounds__(512) nvfp4_prompt_pair_kernel(NpArgs p) {
    __shared__ uint4 buf[2][8 * 64];
    const int pair = blockIdx.x / p.ntiles, tile = blockIdx.x % p.ntiles, blocks = np_uniform(*p.padded) / 64;
    int block = 2 * pair;
    if (block >= blocks) return;
    const int last = block + 1 < blocks ? block + 1 : block;
    const int64_t s0 = np_uniform(p.slot[block]), s1 = np_uniform(p.slot[last]);
    const bool one = last > block && s0 == s1;  // the first of an expert's two blocks is full
#pragma unroll 1
    for (; block <= last; block += one ? 2 : 1) {
        const int* ids = p.sorted + block * 64;
        int used = 0;
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if (t < 4 || one) used += np_uniform(ids[16 * t]) < p.routes;
        np_shared_block<NB, 8>(p, buf, ids, used, block == last ? s1 : s0, tile);
        __syncthreads();
    }
}

}  // namespace

struct Nvfp4Prompt {
    static void run(tvm::ffi::TensorView a, tvm::ffi::TensorView packed, tvm::ffi::TensorView scale, tvm::ffi::TensorView glob,
                    tvm::ffi::TensorView out, tvm::ffi::TensorView tw, tvm::ffi::TensorView sorted, tvm::ffi::TensorView slot,
                    tvm::ffi::TensorView padded, int64_t routes, int64_t row_div, int64_t routed, int64_t rows, int64_t nb,
                    int64_t waves) {
        // rows: a program's routes (32 or 64, or 128: two blocks of 64, with 4 waves or more); nb: sixteens of weight rows a
        // wave (2 or 4); waves: that share a block's activations (1: each reads its own)
        using namespace host;
        auto device = SymbolicDevice{};
        auto R = SymbolicSize{"activation rows"};
        auto K = SymbolicSize{"columns"};
        auto Sl = SymbolicSize{"slots"};
        auto N = SymbolicSize{"weight rows"};
        auto KB = SymbolicSize{"packed bytes a row"};
        auto KS = SymbolicSize{"scales a row"};
        auto T = SymbolicSize{"routes"};
        auto W = SymbolicSize{"routed weights"};
        auto L = SymbolicSize{"sorted routes"};
        auto B = SymbolicSize{"blocks"};
        auto sa = SymbolicSize{"activation stride"};
        auto pe = SymbolicSize{"packed slot stride"};
        auto pn = SymbolicSize{"packed row stride"};
        auto se = SymbolicSize{"scale slot stride"};
        auto sn = SymbolicSize{"scale row stride"};
        auto ge = SymbolicSize{"global slot stride"};
        auto so = SymbolicSize{"output stride"};
        auto ad = SymbolicDType{}, od = SymbolicDType{}, sd = SymbolicDType{};
        TensorMatcher({R, K}).with_strides({sa, 1}).with_dtype(ad).with_device<kDLCUDA, kDLROCM>(device).verify(a);
        TensorMatcher({Sl, N, KB}).with_strides({pe, pn, 1}).with_dtype<uint8_t>().with_device<kDLCUDA, kDLROCM>(device).verify(packed);
        TensorMatcher({Sl, N, KS}).with_strides({se, sn, 1}).with_dtype(sd).with_device<kDLCUDA, kDLROCM>(device).verify(scale);
        TensorMatcher({Sl, N}).with_strides({ge, 1}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(glob);
        TensorMatcher({T, N}).with_strides({so, 1}).with_dtype(od).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        TensorMatcher({W}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(tw);
        TensorMatcher({L}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(sorted);
        TensorMatcher({B}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(slot);
        TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(padded);
        for (const auto dt : {ad.unwrap(), od.unwrap()})
            RuntimeCheck(dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1, "nvfp4 prompt: bfloat16");
        RuntimeCheck(sd.unwrap().bits == 8, "nvfp4 prompt: e4m3 scales");
        const int64_t k = K.unwrap(), n = N.unwrap();
        RuntimeCheck(k % 32 == 0 && KB.unwrap() == k / 2 && KS.unwrap() == k / 16, "nvfp4 prompt: columns by 32");
        RuntimeCheck((nb == 2 || nb == 4) && waves >= 1 && n % (16 * nb * waves) == 0, "nvfp4 prompt: weight rows a program");
        RuntimeCheck(waves == 1 ? rows == 32 || rows == 64
                                : waves <= 16 && (rows == 64 || (rows == 128 && nb == 2 && waves >= 4)),
                     "nvfp4 prompt: routes a block, waves a program");
        RuntimeCheck(T.unwrap() == routes && (!routed || W.unwrap() >= routes), "nvfp4 prompt: routes");
        RuntimeCheck(row_div >= 1 && (routes + row_div - 1) / row_div <= R.unwrap(), "nvfp4 prompt: activation rows");
        RuntimeCheck(sa.unwrap() % 8 == 0 && pe.unwrap() % 16 == 0 && pn.unwrap() % 16 == 0 && se.unwrap() % 2 == 0
                     && sn.unwrap() % 2 == 0, "nvfp4 prompt: strides");
        for (auto* q : {a.data_ptr(), packed.data_ptr()})
            RuntimeCheck(reinterpret_cast<uintptr_t>(q) % 16 == 0, "nvfp4 prompt: 16-byte aligned rows");
        const int64_t sorted_blocks = L.unwrap() / (rows == 128 ? 64 : rows), tiles = n / (16 * nb * waves);
        const int64_t blocks = rows == 128 ? (sorted_blocks + 1) / 2 : sorted_blocks;
        RuntimeCheck(B.unwrap() >= sorted_blocks, "nvfp4 prompt: a slot a block");
        const NpArgs p{static_cast<const uint16_t*>(a.data_ptr()), static_cast<const uint8_t*>(packed.data_ptr()),
                       static_cast<const uint8_t*>(scale.data_ptr()), static_cast<const float*>(glob.data_ptr()),
                       routed ? static_cast<const float*>(tw.data_ptr()) : nullptr, static_cast<const int*>(sorted.data_ptr()),
                       static_cast<const int*>(slot.data_ptr()), static_cast<const int*>(padded.data_ptr()),
                       static_cast<uint16_t*>(out.data_ptr()), static_cast<int>(routes), static_cast<int>(row_div),
                       static_cast<int>(n), static_cast<int>(k), static_cast<int>(tiles), sa.unwrap(), pe.unwrap(), pn.unwrap(),
                       se.unwrap(), sn.unwrap(), ge.unwrap(), so.unwrap()};
        auto launch = LaunchKernel(static_cast<int>(blocks * tiles), static_cast<int>(32 * waves), device.unwrap());
        if (waves > 1) {
            launch(rows == 128 ? nvfp4_prompt_pair_kernel<2> : nb == 4 ? nvfp4_prompt_shared_kernel<4> : nvfp4_prompt_shared_kernel<2>, p);
            return;
        }
        launch(rows == 64 ? (nb == 4 ? nvfp4_prompt_kernel<4, 4> : nvfp4_prompt_kernel<2, 4>)
                          : (nb == 4 ? nvfp4_prompt_kernel<4, 2> : nvfp4_prompt_kernel<2, 2>), p);
    }
};
