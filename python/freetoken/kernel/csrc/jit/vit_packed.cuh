#include "packed_gemm.cuh"

// The vision tower's attention (kernel/vit_packed.py) from its packed input to the packed input of its output projection: the
// qkv product turns q and k and transposes v before they leave the registers, then every row of an image attends to every row
// of it, all images in one launch. Heads of 64 or 72 dimensions, bf16 operands, fp32 sums.
namespace {

// Columns go by halves of a tile, 8 of one head: a head takes D / 8. q's and k's hold the pairs that turn together,
// (4 e + p, D / 2 + 4 e + p) at columns p and p + 4 of half e (query_order in vit_packed.py); v's stay in order. q, k [heads, M, D];
// v [heads, tiles of 16 rows, D, 16], so that both products of the attention find the rows they add over in one register.
// rope [M, D]: the pairs' cosines, then their sines
template <int D>
__global__ void __launch_bounds__(kPgWaves * 32) vit_qkv_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, const uint16_t* __restrict__ bias,
                                                                const float* __restrict__ rope, uint16_t* __restrict__ q, uint16_t* __restrict__ k,
                                                                uint16_t* __restrict__ v, int M, int K, int heads, int across) {
    constexpr int H = D / 8;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32), lane = threadIdx.x % 32, l16 = lane & 15, hi = lane >> 4;
    const PgTile at(blockIdx.x, wave, M, across);
    if (at.m0 >= M || at.n0 >= 3 * K) return;
    wm_f8 acc[4][4];
    pg_multiply(x, w, at, M, 3 * K, K, l16, acc);
    const int part = at.n0 / K, first = at.n0 % K / 8, tiles = (M + 15) / 16;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wm_f8 b;
#pragma unroll
        for (int r = 0; r < 8; ++r) b[r] = wm_bf16_to_f32(bias[at.n0 + 16 * j + 2 * r + hi]);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i][j] += b;
    }
    if (part == 2) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (at.m0 + 16 * i >= M) break;
            const bool on = at.m0 + 16 * i + l16 < M;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int half = first + 2 * j + u;
                    uint16_t* o = v + ((static_cast<int64_t>(half / H) * tiles + at.m0 / 16 + i) * D + half % H * 8 + hi) * 16 + l16;
#pragma unroll
                    for (int r = 0; r < 4; ++r) o[2 * r * 16] = on ? wm_near(acc[i][j][4 * u + r]) : 0;
                }
        }
        return;
    }
    uint16_t* to = part ? k : q;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = at.m0 + 16 * i + l16;
        const float* t = rope + static_cast<int64_t>(row < M ? row : 0) * D + hi;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wm_f8 z;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const float* p = t + (first + 2 * j + u) % H * 4;
#pragma unroll
                for (int r = 4 * u; r < 4 * u + 2; ++r) {
                    const float c = p[2 * (r % 4)], s = p[D / 2 + 2 * (r % 4)], a = acc[i][j][r], b = acc[i][j][r + 2];
                    z[r] = a * c - b * s, z[r + 2] = b * c + a * s;
                }
            }
            const uint4 y = pg_half(wm_column(z, hi), hi);
            const int half = first + 2 * j + hi;
            if (row < M) *reinterpret_cast<uint4*>(to + (static_cast<int64_t>(half / H) * M + row) * D + half % H * 8) = y;
        }
    }
}

// 16 bf16, or 8 and zeros where a head ends halfway through a tile
template <bool WHOLE>
__device__ __forceinline__ wm_s16 vit_load(const uint16_t* p) {
    if (WHOLE) return wm_load_bf16(p);
    const uint4 y = *reinterpret_cast<const uint4*>(p);
    return __builtin_bit_cast(wm_s16, wm_u8{y.x, y.y, y.z, y.w, 0u, 0u, 0u, 0u});
}

// A wave takes 16 queries of one head and walks the keys of their image a tile at a time: D / 16 matrix instructions for the
// scores, as many for the values, a softmax whose maximum moves. blocks [n, 3]: first query, the image's first row and its end
template <int D>
__global__ void __launch_bounds__(32) vit_packed_attention_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                                                                  const int* __restrict__ blocks, uint16_t* __restrict__ out, int n, int M, int heads, float scale) {
    constexpr int F = D / 16, C = (D + 15) / 16;  // whole tiles of a head, and with its half
    const int lane = threadIdx.x, l16 = lane & 15, hi = lane >> 4, head = blockIdx.x / n, tiles = (M + 15) / 16;
    const auto* block = reinterpret_cast<const __attribute__((address_space(4))) int*>(reinterpret_cast<uintptr_t>(blocks + 3 * (blockIdx.x % n)));
    const int row = block[0] + l16, start = block[1], end = block[2];
    q += static_cast<int64_t>(head) * M * D, k += static_cast<int64_t>(head) * M * D, v += static_cast<int64_t>(head) * tiles * 16 * D;
    const uint16_t* xp = q + static_cast<int64_t>(row < end ? row : end - 1) * D;
    wm_s16 x[C];
    wm_f8 acc[C];
    float top = -1e30f, norm = 0.f;
#pragma unroll
    for (int c = 0; c < C; ++c) x[c] = c < F ? vit_load<true>(xp + 16 * c) : vit_load<false>(xp + 16 * c), acc[c] = kWmZero;
    for (int b = start / 16 * 16; b < end; b += 16) {
        const uint16_t *kp = k + static_cast<int64_t>(b + l16 < M ? b + l16 : M - 1) * D, *vp = v + static_cast<int64_t>(b) * D;
        wm_s16 key[C], val[C];
#pragma unroll
        for (int c = 0; c < C; ++c) key[c] = c < F ? vit_load<true>(kp + 16 * c) : vit_load<false>(kp + 16 * c);
#pragma unroll
        for (int c = 0; c < C; ++c) val[c] = wm_load_bf16(vp + 256 * c + 16 * (c < F ? l16 : l16 & 7));
        if (F < C && l16 > 7) val[C - 1] = wm_s16{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        wm_f8 z = kWmZero;
#pragma unroll
        for (int c = 0; c < C; ++c) z = wm_bf16(key[c], x[c], z);  // z[i]: key b + 2 i + hi, query l16
        if (b < start || b + 16 > end) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (b + 2 * i + hi < start || b + 2 * i + hi >= end) z[i] = -1e30f;
        }
        float m = z[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) m = __builtin_fmaxf(m, z[i]);
        m = __builtin_fmaxf(m, wm_other(m));
        if (m > top) {
            const float r = __builtin_amdgcn_exp2f((top - m) * scale);
            top = m, norm *= r;
#pragma unroll
            for (int c = 0; c < C; ++c) acc[c] *= r;
        }
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            z[i] = __builtin_amdgcn_exp2f((z[i] - top) * scale);
            s += z[i];
        }
        norm += s + wm_other(s);
        const wm_s16 weights = wm_column(z, hi);
#pragma unroll
        for (int c = 0; c < C; ++c) acc[c] = wm_bf16(val[c], weights, acc[c]);  // dimension 16 c + 2 i + hi
    }
    const float r = 1.f / norm;
    uint16_t* o = out + (static_cast<int64_t>(row / 16) * heads * D + row % 16) * 16;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        const uint4 y = pg_half(wm_column(acc[c] * r, hi), hi);
        const int half = head * (D / 8) + 2 * c + hi;
        if (row < end && 2 * c + hi < D / 8) *reinterpret_cast<uint4*>(o + half / 2 * 256 + half % 2 * 8) = y;
    }
}

struct VitPacked {
    static void attention(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView bias, tvm::ffi::TensorView rope, tvm::ffi::TensorView blocks,
                          tvm::ffi::TensorView turned, tvm::ffi::TensorView out) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto M = SymbolicSize{"rows"};
        auto P = SymbolicSize{"padded rows"};
        auto K = SymbolicSize{"width"};
        auto N = SymbolicSize{"q, k and v"};
        auto D = SymbolicSize{"head dimension"};
        auto B = SymbolicSize{"blocks of queries"};
        auto S = SymbolicSize{"turned q, k and v"};
        auto dt = SymbolicDType{};
        TensorMatcher({P, K}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(x);
        TensorMatcher({P, K}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        TensorMatcher({N, K}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(w);
        TensorMatcher({N}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(bias);
        TensorMatcher({M, D}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(rope);
        TensorMatcher({B, 3}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(blocks);
        TensorMatcher({S}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(turned);
        const auto d = dt.unwrap();
        const int m = static_cast<int>(M.unwrap()), p = static_cast<int>(P.unwrap()), k = static_cast<int>(K.unwrap()), n = static_cast<int>(B.unwrap()), dim = static_cast<int>(D.unwrap()), heads = k / dim;
        RuntimeCheck(d.code == kDLBfloat && d.bits == 16 && d.lanes == 1, "vision attention: bfloat16 operands");
        RuntimeCheck((dim == 64 || dim == 72) && k % dim == 0 && k % 64 == 0 && N.unwrap() == 3 * k && p == (m + 15) / 16 * 16, "vision attention: heads of 64 or 72 dimensions side by side");
        RuntimeCheck(S.unwrap() == static_cast<int64_t>(2 * m + p) * k, "vision attention: room for q, k and v");
        const auto dev = device.unwrap();
        auto* q = static_cast<uint16_t*>(turned.data_ptr());
        uint16_t *key = q + static_cast<int64_t>(m) * k, *v = key + static_cast<int64_t>(m) * k;
        const auto run = [&](auto qkv, auto attend) {
            LaunchKernel(pg_groups(m, 3 * k), kPgWaves * 32, dev)(qkv, static_cast<const uint16_t*>(x.data_ptr()), static_cast<const uint16_t*>(w.data_ptr()),
                static_cast<const uint16_t*>(bias.data_ptr()), static_cast<const float*>(rope.data_ptr()), q, key, v, m, k, heads, pg_across(3 * k));
            LaunchKernel(n * heads, 32, dev)(attend, static_cast<const uint16_t*>(q), static_cast<const uint16_t*>(key), static_cast<const uint16_t*>(v),
                static_cast<const int*>(blocks.data_ptr()), static_cast<uint16_t*>(out.data_ptr()), n, m, heads, 1.44269504088896340736f / __builtin_sqrtf(static_cast<float>(dim)));  // powers of two
        };
        if (dim == 64) run(vit_qkv_kernel<64>, vit_packed_attention_kernel<64>);
        else run(vit_qkv_kernel<72>, vit_packed_attention_kernel<72>);
    }
};

}  // namespace
