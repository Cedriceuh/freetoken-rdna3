#include "wmma.cuh"

// Causal attention of whole prompts (kernel/prompt_attention.py) on gfx11's matrix cores: heads of 256 dimensions, bf16
// factors, fp32 sums. A group takes 16 queries of the 4 heads that share a key head, so that its 8 waves read the same keys
// and values (with one head to a group, reading them again and again is what bounds the kernel). A head's dimensions are
// spread over two waves: their halves of the scores are added through shared memory, then each weighs its half of the values.
// The launches before it norm and turn q and k (prompt_turn_kernel) and transpose v; the last also applies the output gate.
namespace {

constexpr int kPromptDim = 256, kPromptShare = 4;  // query heads to a key head

// the prompt that holds a block of 16 rows, blocks counted over all the prompts, each padded to whole blocks
struct PromptBlock {
    int start, n, block, first;  // its rows, the block within it, the blocks before it
};
__device__ __forceinline__ PromptBlock pa_find(const int32_t* starts, int at) {
    typedef const __attribute__((address_space(4))) int32_t* scalar_ints;
    const scalar_ints s = (scalar_ints)starts;
    PromptBlock p = {s[0], s[1] - s[0], at, 0};
    for (int i = 1; p.block >= (p.n + 15) / 16; ++i) {
        p.block -= (p.n + 15) / 16, p.first += (p.n + 15) / 16;
        p.start = s[i], p.n = s[i + 1] - s[i];
    }
    return p;
}

__device__ __forceinline__ wm_s16 pa_load(const uint16_t* base, uint32_t bytes) {  // a wave's address + a lane's offset
    return wm_load_bf16(reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(base) + bytes));
}

// v [rows, key heads, 256] to [blocks, key heads, 256, 16]: a thread writes one dimension of 16 rows
__global__ void __launch_bounds__(kPromptDim) prompt_values_kernel(const uint16_t* __restrict__ v, uint16_t* __restrict__ vt,
                                                                   const int32_t* __restrict__ starts, int kheads, int row) {
    const PromptBlock at = pa_find(starts, blockIdx.x / kheads);
    const int head = blockIdx.x % kheads, d = threadIdx.x, left = at.n - 16 * at.block;
    const uint16_t* p = v + static_cast<int64_t>(at.start + 16 * at.block) * row + head * kPromptDim;
    uint32_t w[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) w[i] = (p + (i < left ? i : 0) * row)[d];
    wm_fence();
    uint4* o = reinterpret_cast<uint4*>(vt + (static_cast<int64_t>(blockIdx.x) * kPromptDim + d) * 16);
#pragma unroll
    for (int j = 0; j < 2; ++j)
        o[j] = make_uint4(w[8 * j] | w[8 * j + 1] << 16, w[8 * j + 2] | w[8 * j + 3] << 16, w[8 * j + 4] | w[8 * j + 5] << 16,
                          w[8 * j + 6] | w[8 * j + 7] << 16);
}

__device__ __forceinline__ float pa_sum(float x) {  // over the 32 lanes
    uint32_t u = __float_as_uint(x);
    x += __uint_as_float(__builtin_amdgcn_permlane16(u, u, 0x67452301u, 0xefcdab89u, false, false));
    u = __float_as_uint(x);
    x += __uint_as_float(__builtin_amdgcn_permlane16(u, u, 0x54761032u, 0xdcfe98bau, false, false));
    u = __float_as_uint(x);
    x += __uint_as_float(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false));
    u = __float_as_uint(x);
    x += __uint_as_float(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false));
    return x + wm_other(x);
}

// The RMS norm (times `weight`) and the rope of a head's 256 dimensions, 16 rows a wave, 8 dimensions a lane. x: the rows of a
// projection, heads `step` apart; rope [rows, 64]: cosines, then sines of the pairs (d, d + 32), d < 32
__global__ void __launch_bounds__(32) prompt_turn_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ out,
                                                         const float* __restrict__ rope, const float* __restrict__ weight, int rows,
                                                         int heads, int stride, int step, float eps) {
    const int lane = threadIdx.x, head = blockIdx.x % heads, first = blockIdx.x / heads * 16;
    const uint4* p = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(first) * stride + head * step) + lane;
    uint4* o = reinterpret_cast<uint4*>(out + (static_cast<int64_t>(first) * heads + head) * kPromptDim) + lane;
    float scale[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) scale[i] = weight[8 * lane + i];
    for (int r = 0; r < 16 && first + r < rows; ++r) {
        const uint4 u = p[r * static_cast<int64_t>(stride / 8)];
        const uint32_t y[4] = {u.x, u.y, u.z, u.w};
        float f[8], sum = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[2 * i] = wm_bf16_to_f32(static_cast<uint16_t>(y[i])), f[2 * i + 1] = __uint_as_float(y[i] & 0xFFFF0000u);
            sum += f[2 * i] * f[2 * i] + f[2 * i + 1] * f[2 * i + 1];
        }
        const float n = 1.f / __builtin_sqrtf(pa_sum(sum) * (1.f / kPromptDim) + eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) f[i] *= n * scale[i];
        if (lane < 8) {
            const float* t = rope + static_cast<int64_t>(first + r) * 64 + 8 * (lane & 3);
            const float4 c0 = reinterpret_cast<const float4*>(t)[0], c1 = reinterpret_cast<const float4*>(t)[1];
            const float4 s0 = reinterpret_cast<const float4*>(t + 32)[0], s1 = reinterpret_cast<const float4*>(t + 32)[1];
            const float c[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w}, s[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t v = __float_as_uint(f[i]);  // the pair's other half: four lanes away
                const float g = __uint_as_float(__builtin_amdgcn_permlane16(v, v, 0x32107654u, 0xba98fedcu, false, false));
                f[i] = f[i] * c[i] + (lane < 4 ? -g : g) * s[i];
            }
        }
        o[r * 32 * heads] = make_uint4(wm_near_pair(f[0], f[1]), wm_near_pair(f[2], f[3]), wm_near_pair(f[4], f[5]), wm_near_pair(f[6], f[7]));
    }
}

struct PromptState {
    wm_s16 x[8];   // 16 queries, this wave's 128 dimensions
    wm_f8 acc[8];  // weighted values: dimension 16 c + 2 i + hi of query l16
    float top, norm;
};
struct PromptPlace {
    int n, at, krow, kheads, half, lane;  // the prompt's rows, the lane's query among them
    float scale;
};

// the block b of 16 keys; LAST: some may come after a query, or after the prompt: left out
template <bool LAST>
__device__ __forceinline__ void pa_step(PromptState& s, float (&part)[2][8][32], const uint16_t* keys, const uint16_t* values,
                                        int b, const PromptPlace& p) {
    const int l16 = p.lane & 15, hi = p.lane >> 4;
    const uint16_t* k = keys + static_cast<int64_t>(16 * b) * p.krow + p.half * 128;
    const uint16_t* v = values + (static_cast<int64_t>(b) * p.kheads * kPromptDim + p.half * 128) * 16;
    const uint32_t of_key = (LAST && 16 * b + l16 >= p.n ? 0 : l16) * p.krow * 2, of_value = l16 * 32;
    wm_f8 z = kWmZero;  // z[i]: key 2 i + hi, query l16
#pragma unroll
    for (int c = 0; c < 8; c += 4) {
        wm_s16 f[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) f[e] = pa_load(k + 16 * (c + e), of_key);
        wm_fence();
#pragma unroll
        for (int e = 0; e < 4; ++e) z = wm_bf16(f[e], s.x[c + e], z);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) part[p.half][i][p.lane] = z[i];
    __syncthreads();
    float m = -1e30f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        z[i] = part[0][i][p.lane] + part[1][i][p.lane];  // both waves must find the same maximum
        if (LAST && 16 * b + 2 * i + hi > p.at) z[i] = -1e30f;
        m = __builtin_fmaxf(m, z[i]);
    }
    m = __builtin_fmaxf(m, wm_other(m));
    if (m > s.top) {
        const float r = __builtin_amdgcn_exp2f((s.top - m) * p.scale);
        s.top = m, s.norm *= r;
#pragma unroll
        for (int c = 0; c < 8; ++c) s.acc[c] *= r;
    }
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        z[i] = __builtin_amdgcn_exp2f((z[i] - s.top) * p.scale);
        sum += z[i];
    }
    s.norm += sum + wm_other(sum);
    const wm_s16 w = wm_column(z, hi);
#pragma unroll
    for (int c = 0; c < 8; c += 4) {
        wm_s16 f[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) f[e] = pa_load(v + 256 * (c + e), of_value);
        wm_fence();
#pragma unroll
        for (int e = 0; e < 4; ++e) s.acc[c + e] = wm_bf16(f[e], w, s.acc[c + e]);
    }
}

// PICKED: a group's queries are 16 rows of one prompt, in order, named by picked[16 x group ...]; the prompt by a block of it,
// blocks[group]; q and out hold the picked rows. Otherwise a group takes one of the blocks of 16 rows of all the prompts
template <bool PICKED>
__global__ void __launch_bounds__(2 * kPromptShare * 32) prompt_attention_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, const uint16_t* __restrict__ k, const uint16_t* __restrict__ vt,
    uint16_t* __restrict__ out, const int32_t* __restrict__ starts, const int32_t* __restrict__ picked, const int32_t* __restrict__ blocks,
    int kheads, int gate_row, float scale) {
    __shared__ float part[2][kPromptShare][2][8][32];  // by turns: the other wave may still read the last step's
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32), lane = threadIdx.x % 32, l16 = lane & 15, hi = lane >> 4;
    const int half = wave % 2, share = wave / 2, khead = blockIdx.x % kheads, group = blockIdx.x / kheads, krow = kheads * kPromptDim;
    const PromptBlock at = pa_find(starts, PICKED ? blocks[group] : group);
    const int mine = PICKED ? picked[16 * group + l16] - at.start : 16 * at.block + l16;
    const int64_t row = PICKED ? 16 * static_cast<int64_t>(group) + l16 : at.start + static_cast<int64_t>(mine < at.n ? mine : 16 * at.block);
    const int64_t place = ((row * kheads + khead) * kPromptShare + share) * kPromptDim + half * 128;
    PromptState s;
    s.top = -1e30f, s.norm = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) s.x[c] = wm_load_bf16(q + place + 16 * c), s.acc[c] = kWmZero;
    const uint16_t* keys = k + static_cast<int64_t>(at.start) * krow + khead * kPromptDim;
    const uint16_t* values = vt + (static_cast<int64_t>(at.first) * kheads + khead) * kPromptDim * 16;
    const PromptPlace p = {at.n, mine, krow, kheads, half, lane, scale};
    int b = 0;
    if constexpr (PICKED) {
        const int last = (picked[16 * group + 15] - at.start) / 16;
        for (; b <= last; ++b) pa_step<true>(s, part[b & 1][share], keys, values, b, p);
    } else {
        for (; b < at.block; ++b) pa_step<false>(s, part[b & 1][share], keys, values, b, p);
        pa_step<true>(s, part[b & 1][share], keys, values, b, p);
    }
    const float r = 1.f / s.norm;
    uint4* o = reinterpret_cast<uint4*>(out + place);
    // a lane writes dimensions 64 hi + 16 .. of its query: its row's gate there
    const uint16_t* gp = gate + row * gate_row + (khead * kPromptShare + share) * 2 * kPromptDim + half * 128;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        wm_f8 y = s.acc[c] * r;  // dimensions 16 c + 2 i + hi
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] /= 1.f + wm_expe(-wm_bf16_to_f32((gp + 16 * c + 2 * i)[hi]));
        const wm_u8 z = __builtin_bit_cast(wm_u8, wm_column(y, hi));
        if (mine < at.n && hi == c / 4) {
            o[2 * c] = make_uint4(z[0], z[1], z[2], z[3]);
            o[2 * c + 1] = make_uint4(z[4], z[5], z[6], z[7]);
        }
    }
}

struct PromptAttention {
    // y [query rows, heads, 512]: each head's query, then its gate; k, v [rows, key heads, 256] as projected; k_out: k normed and
    // turned; rope [rows, 64] (q_rope: the query rows'). picked, blocks: empty for every row's attention, or the rows wanted
    // by groups of 16 (see the kernel)
    static void run(tvm::ffi::TensorView y, tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView q_weight,
                    tvm::ffi::TensorView k_weight, tvm::ffi::TensorView q_rope, tvm::ffi::TensorView rope, tvm::ffi::TensorView q_out,
                    tvm::ffi::TensorView k_out, tvm::ffi::TensorView vt, tvm::ffi::TensorView out, tvm::ffi::TensorView starts,
                    tvm::ffi::TensorView picked, tvm::ffi::TensorView blocks, int all, double eps) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto R = SymbolicSize{"query rows"};
        auto T = SymbolicSize{"rows"};
        auto H = SymbolicSize{"query heads"};
        auto HK = SymbolicSize{"key heads"};
        auto D = SymbolicSize{"head dimension"};
        auto D2 = SymbolicSize{"query and gate"};
        auto P = SymbolicSize{"rope"};
        auto N1 = SymbolicSize{"prompts + 1"};
        auto VT = SymbolicSize{"transposed values"};
        auto NP = SymbolicSize{"picked rows"};
        auto NG = SymbolicSize{"groups of picked rows"};
        auto yrow = SymbolicSize{"query stride"};
        auto krow = SymbolicSize{"key stride"};
        auto vrow = SymbolicSize{"value stride"};
        auto dt = SymbolicDType{};
        TensorMatcher({R, H, D2}).with_strides({yrow, D2, 1}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(y);
        TensorMatcher({T, HK, D}).with_strides({krow, D, 1}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(k);
        TensorMatcher({T, HK, D}).with_strides({vrow, D, 1}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(v);
        for (const auto* w : {&q_weight, &k_weight}) TensorMatcher({D}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(*w);
        TensorMatcher({R, P}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(q_rope);
        TensorMatcher({T, P}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(rope);
        TensorMatcher({R, H, D}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(q_out);
        TensorMatcher({T, HK, D}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(k_out);
        TensorMatcher({VT}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(vt);
        TensorMatcher({R, H, D}).with_dtype(dt).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        TensorMatcher({N1}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(starts);
        TensorMatcher({NP}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(picked);
        TensorMatcher({NG}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(blocks);
        const auto d = dt.unwrap();
        RuntimeCheck(d.code == kDLBfloat && d.bits == 16 && d.lanes == 1, "prompt attention: bfloat16 q, k, v");
        const int kheads = static_cast<int>(HK.unwrap()), groups = static_cast<int>(NG.unwrap());
        const int rows = static_cast<int>(T.unwrap()), queries = static_cast<int>(R.unwrap());
        RuntimeCheck(D.unwrap() == kPromptDim && D2.unwrap() == 2 * kPromptDim && H.unwrap() == kPromptShare * HK.unwrap() && P.unwrap() == 64,
                     "prompt attention: heads of 256 dimensions, 4 to a key head, 64 of them turned");
        RuntimeCheck(yrow.unwrap() % 8 == 0 && krow.unwrap() % 8 == 0, "prompt attention: rows of whole 16 bytes");
        RuntimeCheck(VT.unwrap() == static_cast<int64_t>(all) * kheads * kPromptDim * 16, "prompt attention: values by blocks of 16");
        RuntimeCheck(NP.unwrap() == 16 * groups && queries == (groups ? NP.unwrap() : T.unwrap()), "prompt attention: a query for every row or for the picked ones");
        const float scale = 0.0625f * 1.44269504088896340736f;  // 1 / sqrt(256), in powers of two
        const auto dev = device.unwrap();
        const auto* sp = static_cast<const int32_t*>(starts.data_ptr());
        const auto *yp = static_cast<const uint16_t*>(y.data_ptr()), *kp = static_cast<const uint16_t*>(k.data_ptr());
        auto *qo = static_cast<uint16_t*>(q_out.data_ptr()), *ko = static_cast<uint16_t*>(k_out.data_ptr()), *tp = static_cast<uint16_t*>(vt.data_ptr());
        const int heads = kheads * kPromptShare, ystride = static_cast<int>(yrow.unwrap()), vstride = static_cast<int>(vrow.unwrap());
        LaunchKernel((queries + 15) / 16 * heads, 32, dev)(prompt_turn_kernel, yp, qo, static_cast<const float*>(q_rope.data_ptr()),
                                                           static_cast<const float*>(q_weight.data_ptr()), queries, heads, ystride, 2 * kPromptDim, static_cast<float>(eps));
        LaunchKernel((rows + 15) / 16 * kheads, 32, dev)(prompt_turn_kernel, kp, ko, static_cast<const float*>(rope.data_ptr()),
                                                         static_cast<const float*>(k_weight.data_ptr()), rows, kheads, static_cast<int>(krow.unwrap()), kPromptDim, static_cast<float>(eps));
        LaunchKernel(all * kheads, kPromptDim, dev)(prompt_values_kernel, static_cast<const uint16_t*>(v.data_ptr()), tp, sp, kheads, vstride);
        LaunchKernel((groups ? groups : all) * kheads, 2 * kPromptShare * 32, dev)(
            groups ? prompt_attention_kernel<true> : prompt_attention_kernel<false>, static_cast<const uint16_t*>(qo), yp + kPromptDim,
            static_cast<const uint16_t*>(ko), static_cast<const uint16_t*>(tp), static_cast<uint16_t*>(out.data_ptr()), sp,
            static_cast<const int32_t*>(picked.data_ptr()), static_cast<const int32_t*>(blocks.data_ptr()), kheads, ystride, scale);
    }
};

}  // namespace
