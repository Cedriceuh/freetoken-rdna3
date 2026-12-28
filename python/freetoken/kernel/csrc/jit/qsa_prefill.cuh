#include <freetoken/tensor.h>
#include <freetoken/utils.cuh>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

// FREETOKEN_QSA_NATIVE: the attention of a prompt read (and of a decode step) over the QSA selection (kernel/triton/qsa/attend.py's
// one-split profile: bf16 K/V pages, heads of 256, 8 query heads a K/V head) in gfx11's own instructions, without
// scratch memory. A program is one (row, K/V head); each of its W waves takes every W-th block of 32 selected tokens and
// keeps its own running softmax, so no wave waits for another before the end. Within a wave a lane holds 8 of the 256
// dimensions: a token's K or V row is one 16-byte load a lane. Eight tokens at a time: their 64 scores are v_dot2 sums,
// reduced across the lanes 32 at once (lane 8 t + h ends with token t's score for head h); the weights, rounded to bf16
// as the Triton kernel rounds them, go to scalar registers in pairs, and v_dot2 adds two tokens' V to each head's sums.
// At the end the waves bring their sums to the largest score of all and add them up in wave order through LDS; the last one
// applies the output gate as it stores.
namespace {

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define FT_QP_GFX11 1
#else
#define FT_QP_GFX11 0
#endif

constexpr int kQpHeads = 8;
constexpr int kQpDim = 256;

__device__ __forceinline__ float qp_dot2(uint32_t a, uint32_t b, float c) {
#if FT_QP_GFX11
    typedef __bf16 pair __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(pair, a), __builtin_bit_cast(pair, b), c, false);
#else
    return c;  // host pass; run() refuses other GPUs
#endif
}

// the value of the lane whose number differs in bit D
template <int D>
__device__ __forceinline__ float qp_across(float v) {
#if FT_QP_GFX11
    if constexpr (D == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
    } else {
        return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + D, 0xF, 0xF, false));
    }
#else
    return v;
#endif
}

__device__ __forceinline__ uint32_t qp_readlane(uint32_t v, int lane) {
#if FT_QP_GFX11
    return __builtin_amdgcn_readlane(v, lane);
#else
    return v;
#endif
}

__device__ __forceinline__ uint32_t qp_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
#if FT_QP_GFX11
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    return lo;
#endif
}

// x[i] summed over the 32 lanes, for i < 32: lane i returns the sum of x[i]
template <int D>
__device__ __forceinline__ void qp_fold(float* x, int lane) {
    const bool up = (lane & D) != 0;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        const float a = x[i], b = x[i + D];
        x[i] = (up ? b : a) + qp_across<D>(up ? a : b);
    }
}

__device__ __forceinline__ float qp_sum32(float* x, int lane) {
    qp_fold<16>(x, lane);
    qp_fold<8>(x, lane);
    qp_fold<4>(x, lane);
    qp_fold<2>(x, lane);
    qp_fold<1>(x, lane);
    return x[0];
}

// fp32 -> bf16 bits, to nearest even (finite values)
__device__ __forceinline__ uint32_t qp_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ float qp_exp2(float x) {
#if FT_QP_GFX11
    return __builtin_amdgcn_exp2f(x);
#else
    return x;
#endif
}

// kernel/triton/attn_gate.py's arithmetic: the output and the gate's sigmoid rounded to bf16, then their product
__device__ __forceinline__ uint32_t qp_gated(float o, uint32_t gate_bits) {
    const float s = 1.0f / (1.0f + qp_exp2(__uint_as_float(gate_bits) * -1.44269502162933349609375f));
    return qp_bf16(__uint_as_float(qp_bf16(o) << 16) * __uint_as_float(qp_bf16(s) << 16));
}

struct QpArgs {
    const char* q;       // bf16 [rows, heads, 256]
    const char* k;       // bf16 [pages, page tokens, kv heads, 256], contiguous
    const char* v;
    const int* idx;      // [rows, topk], -1: none
    const int* table;    // [requests, table width]: physical pages
    const int* req;      // [rows]
    char* out;
    const char* gate;    // null, or bf16 like q: the output times its sigmoid
    int64_t q_row, q_head, out_row, out_head, gate_row, gate_head;  // bytes
    int64_t idx_row, table_row;                // elements
    int topk, page_shift, table_width, pages, requests, kv_heads;
};

// the K/V row (page * page tokens + token) of this lane's token of a block of 32, -1: none
__device__ __forceinline__ int qp_lookup(const QpArgs& a, const int* idx, const int* table, int col) {
    const int tok = col < a.topk ? idx[col] : -1;
    const int page = tok >> a.page_shift;
    if (tok < 0 || page >= a.table_width || table == nullptr) return -1;
    const int phys = table[page];
    if (phys < 0 || phys >= a.pages) return -1;
    return (phys << a.page_shift) + (tok & ((1 << a.page_shift) - 1));
}

template <int W>
__global__ void __launch_bounds__(32 * W) qsa_prefill_kernel(QpArgs a) {
    __shared__ float lds_max[W][kQpHeads], lds_sum[W][kQpHeads];
    __shared__ float4 lds_acc[2 * kQpHeads][32];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = blockIdx.x / a.kv_heads, kvh = blockIdx.x % a.kv_heads;
    const int request = a.req[row];
    const int* idx = a.idx + row * a.idx_row;
    const int* table = request >= 0 && request < a.requests ? a.table + request * a.table_row : nullptr;
    const int64_t kv_row = static_cast<int64_t>(a.kv_heads) * kQpDim * 2;
    const char* kb = a.k + kvh * int64_t{kQpDim * 2};
    const char* vb = a.v + kvh * int64_t{kQpDim * 2};
    const int at = lane * 16;

    uint4 q[kQpHeads];
#pragma unroll
    for (int h = 0; h < kQpHeads; ++h)
        q[h] = *reinterpret_cast<const uint4*>(a.q + row * a.q_row + (kvh * kQpHeads + h) * a.q_head + at);
    float acc[kQpHeads][8];
#pragma unroll
    for (int h = 0; h < kQpHeads; ++h)
#pragma unroll
        for (int d = 0; d < 8; ++d) acc[h][d] = 0.f;
    float top = -1.0e20f, sum = 0.f;  // lane l: head l % 8's
    constexpr float kScale = 0.0625f * 1.4426950408889634f;  // 256^-0.5, in powers of 2

    const int blocks = (a.topk + 31) / 32;
    int next = wave < blocks ? qp_lookup(a, idx, table, wave * 32 + lane) : -1;
    for (int b = wave; b < blocks; b += W) {
        const int rows = next;
        if (b + W < blocks) next = qp_lookup(a, idx, table, (b + W) * 32 + lane);  // while this block computes
#pragma unroll 1
        for (int t0 = 0; t0 < 32; t0 += 8) {
            int r[8];
            bool any = false, all = true;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                r[t] = static_cast<int>(qp_readlane(static_cast<uint32_t>(rows), t0 + t));
                any |= r[t] >= 0;
                all &= r[t] >= 0;
            }
            if (!any) continue;
            uint4 kt[8], vt[8];
#pragma unroll
            for (int t = 0; t < 8; ++t)
                kt[t] = *reinterpret_cast<const uint4*>(kb + (r[t] < 0 ? 0 : r[t]) * kv_row + at);
#pragma unroll
            for (int t = 0; t < 8; ++t)
                vt[t] = *reinterpret_cast<const uint4*>(vb + (r[t] < 0 ? 0 : r[t]) * kv_row + at);
            float s[2];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float x[32];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint4 kk = kt[4 * half + t];
#pragma unroll
                    for (int h = 0; h < kQpHeads; ++h)
                        x[8 * t + h] = qp_dot2(q[h].w, kk.w, qp_dot2(q[h].z, kk.z, qp_dot2(q[h].y, kk.y, qp_dot2(q[h].x, kk.x, 0.f))));
                }
                s[half] = qp_sum32(x, lane) * kScale;
            }
            if (!all) {
                const int t = lane >> 3;
                const int r0 = t < 2 ? (t == 0 ? r[0] : r[1]) : (t == 2 ? r[2] : r[3]);
                const int r1 = t < 2 ? (t == 0 ? r[4] : r[5]) : (t == 2 ? r[6] : r[7]);
                if (r0 < 0) s[0] = -1.0e20f;
                if (r1 < 0) s[1] = -1.0e20f;
                // row 0 stands in for them, whatever it holds: a weight of 0 does not clear a NaN
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (r[i] < 0) vt[i] = make_uint4(0u, 0u, 0u, 0u);
            }
            float m = fmaxf(s[0], s[1]);
            m = fmaxf(m, qp_across<8>(m));
            m = fmaxf(m, qp_across<16>(m));
            m = fmaxf(m, top);
            const float alpha = qp_exp2(top - m);
            if (__builtin_amdgcn_ballot_w32(m != top) != 0u) {
#pragma unroll
                for (int h = 0; h < kQpHeads; ++h) {
                    const float ah = __uint_as_float(qp_readlane(__float_as_uint(alpha), h));
#pragma unroll
                    for (int d = 0; d < 8; ++d) acc[h][d] *= ah;
                }
                sum *= alpha;
            }
            top = m;
            float p0 = qp_exp2(s[0] - m), p1 = qp_exp2(s[1] - m);
            if (!all) {
                if (s[0] <= -1.0e20f) p0 = 0.f;
                if (s[1] <= -1.0e20f) p1 = 0.f;
            }
            float ps = p0 + p1;
            ps += qp_across<8>(ps);
            ps += qp_across<16>(ps);
            sum += ps;
            const uint32_t pair = qp_bf16(p0) | (qp_bf16(p1) << 16);  // tokens t and t + 4 of head h, in lane 8 t + h
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint4 v0 = vt[t], v1 = vt[t + 4];
                const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w}, w1[4] = {v1.x, v1.y, v1.z, v1.w};
                uint32_t both[8];  // a dimension of the two tokens
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    both[2 * j] = qp_perm(w1[j], w0[j], 0x05040100u);
                    both[2 * j + 1] = qp_perm(w1[j], w0[j], 0x07060302u);
                }
#pragma unroll
                for (int h = 0; h < kQpHeads; ++h) {
                    const uint32_t w = qp_readlane(pair, 8 * t + h);
#pragma unroll
                    for (int d = 0; d < 8; ++d) acc[h][d] = qp_dot2(both[d], w, acc[h][d]);
                }
            }
        }
    }

    // the waves' sums brought to the largest score of all, then added up in wave order; the last wave stores
    if (lane < kQpHeads) {
        lds_max[wave][lane] = top;
        lds_sum[wave][lane] = sum;
    }
    __syncthreads();
    float f = 0.f;  // lane l: head l % 8's factor
    {
        const int h = lane & 7;
        float best = lds_max[0][h];
#pragma unroll
        for (int w = 1; w < W; ++w) best = fmaxf(best, lds_max[w][h]);
        float norm = 0.f;
#pragma unroll
        for (int w = 0; w < W; ++w) norm += lds_sum[w][h] * qp_exp2(lds_max[w][h] - best);
        f = norm > 0.f ? qp_exp2(top - best) / norm : 0.f;
    }
#pragma unroll
    for (int h = 0; h < kQpHeads; ++h) {
        const float fh = __uint_as_float(qp_readlane(__float_as_uint(f), h));
#pragma unroll
        for (int d = 0; d < 8; ++d) acc[h][d] *= fh;
    }
#pragma unroll
    for (int w = 0; w < W; ++w) {
        if (wave == w) {
#pragma unroll
            for (int h = 0; h < kQpHeads; ++h) {
                float4 lo = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
                float4 hi = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
                if (w > 0) {
                    const float4 pl = lds_acc[2 * h][lane], ph = lds_acc[2 * h + 1][lane];
                    lo = make_float4(lo.x + pl.x, lo.y + pl.y, lo.z + pl.z, lo.w + pl.w);
                    hi = make_float4(hi.x + ph.x, hi.y + ph.y, hi.z + ph.z, hi.w + ph.w);
                }
                if (w + 1 < W) {
                    lds_acc[2 * h][lane] = lo;
                    lds_acc[2 * h + 1][lane] = hi;
                } else {
                    const float o[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                    uint32_t bits[8];
                    if (a.gate != nullptr) {
                        const uint4 g4 = *reinterpret_cast<const uint4*>(a.gate + row * a.gate_row + (kvh * kQpHeads + h) * a.gate_head + at);
                        const uint32_t g[4] = {g4.x, g4.y, g4.z, g4.w};
#pragma unroll
                        for (int d = 0; d < 8; ++d) bits[d] = qp_gated(o[d], d & 1 ? g[d >> 1] & 0xFFFF0000u : g[d >> 1] << 16);
                    } else {
#pragma unroll
                        for (int d = 0; d < 8; ++d) bits[d] = qp_bf16(o[d]);
                    }
                    *reinterpret_cast<uint4*>(a.out + row * a.out_row + (kvh * kQpHeads + h) * a.out_head + at) =
                        make_uint4(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16), bits[4] | (bits[5] << 16), bits[6] | (bits[7] << 16));
                }
            }
        }
        if (w + 1 < W) __syncthreads();
    }
}

}  // namespace

struct QsaPrefill {
    static void run(tvm::ffi::TensorView q, tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView idx,
                    tvm::ffi::TensorView table, tvm::ffi::TensorView req, tvm::ffi::TensorView out, int64_t waves,
                    int64_t gate_ptr, int64_t gate_row, int64_t gate_head) {
        // gate_ptr: 0, or the address of a bf16 [rows, query heads, 256] on the same device; its strides in elements
        using namespace host;
        auto device = SymbolicDevice{};
        auto R = SymbolicSize{"rows"};
        auto QH = SymbolicSize{"query heads"};
        auto P = SymbolicSize{"pages"};
        auto T = SymbolicSize{"page tokens"};
        auto KH = SymbolicSize{"K/V heads"};
        auto S = SymbolicSize{"selected"};
        auto N = SymbolicSize{"requests"};
        auto L = SymbolicSize{"table width"};
        auto qr = SymbolicSize{"q row stride"};
        auto qh = SymbolicSize{"q head stride"};
        auto o_r = SymbolicSize{"out row stride"};
        auto oh = SymbolicSize{"out head stride"};
        auto ir = SymbolicSize{"index row stride"};
        auto tr = SymbolicSize{"table row stride"};
        auto bd = SymbolicDType{};
        TensorMatcher({R, QH, kQpDim}).with_strides({qr, qh, 1}).with_dtype(bd).with_device<kDLCUDA, kDLROCM>(device).verify(q);
        TensorMatcher({R, QH, kQpDim}).with_strides({o_r, oh, 1}).with_dtype(bd).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        TensorMatcher({P, T, KH, kQpDim}).with_dtype(bd).with_device<kDLCUDA, kDLROCM>(device).verify(k);
        TensorMatcher({P, T, KH, kQpDim}).with_dtype(bd).with_device<kDLCUDA, kDLROCM>(device).verify(v);
        TensorMatcher({R, S}).with_strides({ir, 1}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(idx);
        TensorMatcher({N, L}).with_strides({tr, 1}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(table);
        TensorMatcher({R}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(req);
        const auto dt = bd.unwrap();
        RuntimeCheck(dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1, "qsa prefill: bfloat16");
        const int64_t rows = R.unwrap(), kh = KH.unwrap(), page = T.unwrap();
        RuntimeCheck(QH.unwrap() == kQpHeads * kh, "qsa prefill: 8 query heads a K/V head");
        RuntimeCheck(page > 0 && (page & (page - 1)) == 0 && P.unwrap() * page < int64_t{1} << 31, "qsa prefill: pages");
        RuntimeCheck(waves == 4 || waves == 8 || waves == 16, "qsa prefill: 4, 8 or 16 waves");
        RuntimeCheck(gate_ptr % 16 == 0 && gate_row % 8 == 0 && gate_head % 8 == 0, "qsa prefill: 16-byte aligned gate");
        for (auto* p : {q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr()})
            RuntimeCheck(reinterpret_cast<uintptr_t>(p) % 16 == 0, "qsa prefill: 16-byte aligned rows");
        RuntimeCheck(qr.unwrap() % 8 == 0 && qh.unwrap() % 8 == 0 && o_r.unwrap() % 8 == 0 && oh.unwrap() % 8 == 0,
                     "qsa prefill: 16-byte strides");
        int shift = 0;
        while ((int64_t{1} << shift) < page) ++shift;
        const QpArgs a{static_cast<const char*>(q.data_ptr()), static_cast<const char*>(k.data_ptr()),
                       static_cast<const char*>(v.data_ptr()), static_cast<const int*>(idx.data_ptr()),
                       static_cast<const int*>(table.data_ptr()), static_cast<const int*>(req.data_ptr()),
                       static_cast<char*>(out.data_ptr()), reinterpret_cast<const char*>(gate_ptr), qr.unwrap() * 2,
                       qh.unwrap() * 2, o_r.unwrap() * 2, oh.unwrap() * 2, gate_row * 2, gate_head * 2, ir.unwrap(), tr.unwrap(), static_cast<int>(S.unwrap()), shift, static_cast<int>(L.unwrap()),
                       static_cast<int>(P.unwrap()), static_cast<int>(N.unwrap()), static_cast<int>(kh)};
        auto launch = LaunchKernel(static_cast<int>(rows * kh), static_cast<int>(32 * waves), device.unwrap());
        launch(waves == 4 ? qsa_prefill_kernel<4> : waves == 8 ? qsa_prefill_kernel<8> : qsa_prefill_kernel<16>, a);
    }
};
