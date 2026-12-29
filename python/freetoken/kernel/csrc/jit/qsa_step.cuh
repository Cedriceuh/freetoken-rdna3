// Included after qsa_ops.cuh and code_warm.cuh (kernel/qsa_step.py).
#include <freetoken/tensor.h>
#include <freetoken/utils.cuh>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

// The attention of a decode step over the QSA selection, its K/V rows in host RAM (behind a cache in VRAM) or in VRAM, in
// one launch: what _dc_fill_kernel, the 64-split profile and _qsa_merge_splitk_kernel of kernel/triton/qsa/attend.py do
// in three, without scratch memory. A program is one (row, K/V head), cut into workgroups of 64 selected tokens, 8 a wave:
// a step has few rows, so its time is one wave's chain of loads and not the work, and the workgroups spread over the card.
// Within a wave the arithmetic is qsa_prefill.cuh's. A workgroup's waves bring their sums to its largest score and leave
// them in VRAM, one head a wave; the program's last workgroup adds them up in token order, applies the output gate and
// stores. The bits depend on the row alone, not on which workgroup ends last.
//
// The cache (attend.py's DecodeCache): a token's row is read from its slot when the slot's tag names it, else from the
// host, and then the first row of the call to ask for it also writes it to a slot, after its sums are handed over. The
// slots written are the `window` ones from the hand on: empty (tag -1) since the call before, so nothing reads a slot
// that is being written, and a tag is stored after its rows. The call's last workgroup moves the hand past the slots
// taken and empties as many beyond the window. Kernels that fill the cache otherwise must not share it.
namespace {

constexpr int kQsWaves = 8;
constexpr int kQsTokens = 8 * kQsWaves;  // a workgroup's
constexpr int kQsThreads = 32 * kQsWaves;
constexpr int kQsMaxSplits = 64;
constexpr int kQsSlot = 1 << 30;  // a row that a cache slot holds
constexpr float kQsNone = -1.0e20f;

struct QsArgs {
    const char* q;       // bf16 [rows, heads, 256]
    const char* k;       // bf16 [pages, page tokens, kv heads, 256], contiguous
    const char* v;
    const int* idx;      // [rows, topk], -1: none
    const int* table;    // [requests, table width]: physical pages
    const int* req;      // [rows]
    char* out;           // bf16 [rows, heads, 256], contiguous
    const char* gate;    // null, or bf16 like q: the output times its sigmoid
    int64_t q_row, q_head, gate_row, gate_head;  // bytes
    int64_t idx_row, table_row;                  // elements
    int topk, splits, page_shift, table_width, pages, requests, kv_heads, programs;
    float4* part;        // [programs, splits, 8 heads, 64]: a workgroup's 256 sums a head
    float2* part_top;    // [programs, splits, 8 heads]: its largest score, the sum of its weights
    int* done;           // [programs]: workgroups done, zero between two launches
    // the cache, for a CACHED kernel
    char* dk;            // bf16 [slots, kv heads, 256]
    char* dv;
    int64_t* tag;        // [slots]: physical page << 32 | key
    int* stamp;          // [cache requests, tokens]: by key, the last call that took it from the host
    int* slot;           // [cache requests, tokens]: by key
    int* hand;
    int* cnt;            // slots taken by this call
    int* ctl;            // this call's stamp, its workgroups done
    const int* seq_lens; // [requests]
    const int* ring;     // [requests]: its row of slot
    int64_t tokens;
    int slots, cache_requests, margin, window;
};

template <bool CACHED>
__global__ void __launch_bounds__(kQsThreads) qsa_step_kernel(QsArgs a) {
    __shared__ float lds_top[kQsWaves][kQpHeads], lds_sum[kQsWaves][kQpHeads];
    __shared__ float4 lds_acc[kQsWaves][4][2][32];
    __shared__ int lds_last;
    const uint64_t code = ft_code_here();
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    if (blockIdx.x < 2) ft_code_warm<CACHED>(code, 16384, blockIdx.x * kQsThreads + threadIdx.x, 2 * kQsThreads);
    const int prog = blockIdx.x / a.splits, split = blockIdx.x % a.splits;
    const int row = prog / a.kv_heads, kvh = prog % a.kv_heads;
    const int at = lane * 16;
    const int64_t kv_row = static_cast<int64_t>(a.kv_heads) * kQpDim * 2, kv_head = kvh * int64_t{kQpDim * 2};
    uint4 q[kQpHeads];
#pragma unroll
    for (int h = 0; h < kQpHeads; ++h)
        q[h] = *reinterpret_cast<const uint4*>(a.q + row * a.q_row + (kvh * kQpHeads + h) * a.q_head + at);

    // the wave's 8 tokens, one a lane: which row holds each (kQsSlot | slot, a row of k / v, or -1)
    const int request = a.req[row];
    const bool known = request >= 0 && request < a.requests;
    const int* table = a.table + (known ? request : 0) * a.table_row;
    int64_t key0 = 0;
    int cached = 0;
    if constexpr (CACHED) {
        const int ring = known ? a.ring[request] : -1;
        if (ring >= 0 && ring < a.cache_requests) {
            key0 = ring * a.tokens;
            cached = a.seq_lens[request] - a.margin;
        }
    }
    int where = -1;
    int64_t key = -1, name = -1;  // of a token to bring into the cache
    if (lane < 8) {
        const int col = split * kQsTokens + wave * 8 + lane;
        const int tok = col < a.topk ? a.idx[row * a.idx_row + col] : -1;
        const int page = tok >> a.page_shift;
        if (known && tok >= 0 && page < a.table_width) {
            const int64_t at_key = key0 + tok;
            int s = -1;
            if constexpr (CACHED) {
                if (tok < cached) s = a.slot[at_key];
            }
            const int phys = table[page];
            if (phys >= 0 && phys < a.pages) {
                where = (phys << a.page_shift) + (tok & ((1 << a.page_shift) - 1));
                if constexpr (CACHED) {
                    if (tok < cached) {
                        const int64_t want = (static_cast<int64_t>(phys) << 32) | at_key;
                        if (s >= 0 && s < a.slots && a.tag[s] == want) {
                            where = kQsSlot | s;
                        } else {
                            key = at_key;
                            name = want;
                        }
                    }
                }
            }
        }
    }

    int r[8];
    bool any = false, all = true;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        r[t] = static_cast<int>(qp_readlane(static_cast<uint32_t>(where), t));
        any |= r[t] >= 0;
        all &= r[t] >= 0;
    }
    float acc[kQpHeads][8];
    float top = kQsNone, sum = 0.f;  // lane l: head l % 8's
    uint4 kt[8], vt[8];
#pragma unroll
    for (int h = 0; h < kQpHeads; ++h)
#pragma unroll
        for (int d = 0; d < 8; ++d) acc[h][d] = 0.f;
#pragma unroll
    for (int t = 0; t < 8; ++t) kt[t] = vt[t] = make_uint4(0u, 0u, 0u, 0u);
    if (any) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (r[t] < 0) continue;
            const char *kr = a.k, *vr = a.v;
            if constexpr (CACHED) {
                if (r[t] & kQsSlot) kr = a.dk, vr = a.dv;
            }
            const int64_t o = (r[t] & (kQsSlot - 1)) * kv_row + kv_head + at;
            kt[t] = *reinterpret_cast<const uint4*>(kr + o);
            vt[t] = *reinterpret_cast<const uint4*>(vr + o);
        }
        constexpr float kScale = 0.0625f * 1.4426950408889634f;  // 256^-0.5, in powers of 2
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
            if (r0 < 0) s[0] = kQsNone;
            if (r1 < 0) s[1] = kQsNone;
        }
        top = fmaxf(s[0], s[1]);
        top = fmaxf(top, qp_across<8>(top));
        top = fmaxf(top, qp_across<16>(top));
        float p0 = qp_exp2(s[0] - top), p1 = qp_exp2(s[1] - top);
        if (!all) {
            if (s[0] <= kQsNone) p0 = 0.f;
            if (s[1] <= kQsNone) p1 = 0.f;
        }
        sum = p0 + p1;
        sum += qp_across<8>(sum);
        sum += qp_across<16>(sum);
        const uint32_t pair = qp_bf16(p0) | (qp_bf16(p1) << 16);  // tokens t and t + 4 of head h, in lane 8 t + h
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t w0[4] = {vt[t].x, vt[t].y, vt[t].z, vt[t].w}, w1[4] = {vt[t + 4].x, vt[t + 4].y, vt[t + 4].z, vt[t + 4].w};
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

    // the workgroup's sums at its largest score, wave w the head w's
    if (lane < kQpHeads) {
        lds_top[wave][lane] = top;
        lds_sum[wave][lane] = sum;
    }
    __syncthreads();
    float best = kQsNone, norm = 0.f;
    {
        const int h = lane & 7;
#pragma unroll
        for (int w = 0; w < kQsWaves; ++w) best = fmaxf(best, lds_top[w][h]);
#pragma unroll
        for (int w = 0; w < kQsWaves; ++w) norm += lds_sum[w][h] * qp_exp2(lds_top[w][h] - best);
        const float f = qp_exp2(top - best);
#pragma unroll
        for (int i = 0; i < kQpHeads; ++i) {
            const float fh = __uint_as_float(qp_readlane(__float_as_uint(f), i));
#pragma unroll
            for (int d = 0; d < 8; ++d) acc[i][d] *= fh;
        }
    }
    float4 lo = make_float4(0.f, 0.f, 0.f, 0.f), hi = lo;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* s = acc[4 * half + j];
            lds_acc[wave][j][0][lane] = make_float4(s[0], s[1], s[2], s[3]);
            lds_acc[wave][j][1][lane] = make_float4(s[4], s[5], s[6], s[7]);
        }
        __syncthreads();
        if ((wave >> 2) == half) {
#pragma unroll
            for (int w = 0; w < kQsWaves; ++w) {
                const float4 l = lds_acc[w][wave & 3][0][lane], u = lds_acc[w][wave & 3][1][lane];
                lo = make_float4(lo.x + l.x, lo.y + l.y, lo.z + l.z, lo.w + l.w);
                hi = make_float4(hi.x + u.x, hi.y + u.y, hi.z + u.z, hi.w + u.w);
            }
        }
        __syncthreads();
    }
    const int64_t mine = static_cast<int64_t>(prog) * a.splits * kQpHeads;  // the program's (workgroup, head) entries
    {
        const int64_t e = mine + split * kQpHeads + wave;
        a.part[e * 64 + 2 * lane] = lo;
        a.part[e * 64 + 2 * lane + 1] = hi;
        if (lane == wave) a.part_top[e] = make_float2(best, norm);
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0)
        lds_last = __hip_atomic_fetch_add(a.done + prog, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == a.splits - 1;
    __syncthreads();

    if (lds_last) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (threadIdx.x == 0) __hip_atomic_store(a.done + prog, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        // lane l: workgroups l and l + 32
        float2 p0 = make_float2(kQsNone, 0.f), p1 = p0;
        if (lane < a.splits) p0 = a.part_top[mine + lane * kQpHeads + wave];
        if (lane + 32 < a.splits) p1 = a.part_top[mine + (lane + 32) * kQpHeads + wave];
        float m = fmaxf(p0.x, p1.x);
        m = fmaxf(m, qp_across<16>(m));
        m = fmaxf(m, qp_across<8>(m));
        m = fmaxf(m, qp_across<4>(m));
        m = fmaxf(m, qp_across<2>(m));
        m = fmaxf(m, qp_across<1>(m));
        float f0 = qp_exp2(p0.x - m), f1 = qp_exp2(p1.x - m);
        float n = p0.y * f0 + p1.y * f1;
        n += qp_across<16>(n);
        n += qp_across<8>(n);
        n += qp_across<4>(n);
        n += qp_across<2>(n);
        n += qp_across<1>(n);
        const float inv = n > 0.f ? 1.0f / n : 0.f;
        f0 *= inv;
        f1 *= inv;
        float o[8];
#pragma unroll
        for (int d = 0; d < 8; ++d) o[d] = 0.f;
        constexpr int kAtOnce = 12;
#pragma unroll 1
        for (int s0 = 0; s0 < a.splits; s0 += kAtOnce) {
            float4 x[kAtOnce][2];
#pragma unroll
            for (int i = 0; i < kAtOnce; ++i) {
                x[i][0] = x[i][1] = make_float4(0.f, 0.f, 0.f, 0.f);
                if (s0 + i < a.splits) {
                    const float4* from = a.part + (mine + (s0 + i) * kQpHeads + wave) * 64 + 2 * lane;
                    x[i][0] = from[0];
                    x[i][1] = from[1];
                }
            }
#pragma unroll
            for (int i = 0; i < kAtOnce; ++i) {
                const int s = s0 + i;
                const float f = s < a.splits ? __uint_as_float(qp_readlane(__float_as_uint(s < 32 ? f0 : f1), s & 31)) : 0.f;
                o[0] += x[i][0].x * f;
                o[1] += x[i][0].y * f;
                o[2] += x[i][0].z * f;
                o[3] += x[i][0].w * f;
                o[4] += x[i][1].x * f;
                o[5] += x[i][1].y * f;
                o[6] += x[i][1].z * f;
                o[7] += x[i][1].w * f;
            }
        }
        const int64_t head = kvh * kQpHeads + wave;
        uint32_t bits[8];
        if (a.gate != nullptr) {
            const uint4 g4 = *reinterpret_cast<const uint4*>(a.gate + row * a.gate_row + head * a.gate_head + at);
            const uint32_t g[4] = {g4.x, g4.y, g4.z, g4.w};
#pragma unroll
            for (int d = 0; d < 8; ++d) bits[d] = qp_gated(o[d], d & 1 ? g[d >> 1] & 0xFFFF0000u : g[d >> 1] << 16);
        } else {
#pragma unroll
            for (int d = 0; d < 8; ++d) bits[d] = qp_bf16(o[d]);
        }
        *reinterpret_cast<uint4*>(a.out + (static_cast<int64_t>(row) * a.kv_heads * kQpHeads + head) * (kQpDim * 2) + at) =
            make_uint4(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16), bits[4] | (bits[5] << 16), bits[6] | (bits[7] << 16));
    }

    if constexpr (CACHED) {
        const int now = a.ctl[0], hand = a.hand[0];
        int fresh = -1;
        if (key >= 0 && __hip_atomic_exchange(a.stamp + key, now, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != now) {
            const int n = __hip_atomic_fetch_add(a.cnt, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (n < a.window) fresh = (hand + n) % a.slots;
        }
        if (__builtin_amdgcn_ballot_w32(fresh >= 0) != 0u) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int f = static_cast<int>(qp_readlane(static_cast<uint32_t>(fresh), t));
                if (f < 0) continue;
                const int64_t to = f * kv_row + at;
                *reinterpret_cast<uint4*>(a.dk + to + kv_head) = kt[t];
                *reinterpret_cast<uint4*>(a.dv + to + kv_head) = vt[t];
#pragma unroll 1
                for (int h = 0; h < a.kv_heads; ++h) {
                    if (h == kvh) continue;
                    const int64_t o = h * int64_t{kQpDim * 2}, from = r[t] * kv_row + o + at;
                    *reinterpret_cast<uint4*>(a.dk + to + o) = *reinterpret_cast<const uint4*>(a.k + from);
                    *reinterpret_cast<uint4*>(a.dv + to + o) = *reinterpret_cast<const uint4*>(a.v + from);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            if (fresh >= 0) {
                __hip_atomic_store(a.tag + fresh, name, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(a.slot + key, fresh, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (threadIdx.x == 0)
            lds_last = __hip_atomic_fetch_add(a.ctl + 1, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == a.programs * a.splits - 1;
        __syncthreads();
        if (lds_last) {  // no slot is read any more: the next call's window
            const int count = __hip_atomic_load(a.cnt, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            const int taken = count < a.window ? count : a.window;
            for (int i = threadIdx.x; i < taken; i += kQsThreads) a.tag[(static_cast<int64_t>(hand) + a.window + i) % a.slots] = -1;
            __syncthreads();
            if (threadIdx.x == 0) {
                a.hand[0] = static_cast<int>((static_cast<int64_t>(hand) + taken) % a.slots);
                a.cnt[0] = 0;
                a.ctl[0] = now + 1;
                a.ctl[1] = 0;
            }
        }
    }
}

}  // namespace

struct QsaStep {
    // gate_ptr: 0, or the address of a bf16 [rows, query heads, 256] on the same device; its strides in elements.
    // part: fp32 [programs, splits, 8, 258]; done: [programs or more], zero between two launches
    static void run(tvm::ffi::TensorView q, tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView idx,
                    tvm::ffi::TensorView table, tvm::ffi::TensorView req, tvm::ffi::TensorView out, tvm::ffi::TensorView part,
                    tvm::ffi::TensorView done, int64_t gate_ptr, int64_t gate_row, int64_t gate_head) {
        launch<false>(fill(q, k, v, idx, table, req, out, part, done, gate_ptr, gate_row, gate_head), q);
    }

    // dk .. ring: the DecodeCache's
    static void run_cached(tvm::ffi::TensorView q, tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView idx,
                           tvm::ffi::TensorView table, tvm::ffi::TensorView req, tvm::ffi::TensorView out,
                           tvm::ffi::TensorView part, tvm::ffi::TensorView done, int64_t gate_ptr, int64_t gate_row,
                           int64_t gate_head, tvm::ffi::TensorView dk, tvm::ffi::TensorView dv, tvm::ffi::TensorView tag,
                           tvm::ffi::TensorView stamp, tvm::ffi::TensorView slot, tvm::ffi::TensorView hand,
                           tvm::ffi::TensorView cnt, tvm::ffi::TensorView ctl, tvm::ffi::TensorView seq_lens,
                           tvm::ffi::TensorView ring, int64_t margin, int64_t window) {
        using namespace host;
        QsArgs a = fill(q, k, v, idx, table, req, out, part, done, gate_ptr, gate_row, gate_head);
        auto device = SymbolicDevice{};
        auto C = SymbolicSize{"slots"};
        auto Row = SymbolicSize{"slot row"};
        auto CR = SymbolicSize{"cache requests"};
        auto CT = SymbolicSize{"cache tokens"};
        auto N = SymbolicSize{"requests"};
        auto Ctl = SymbolicSize{"control words"};
        auto bd = SymbolicDType{};
        TensorMatcher({C, Row}).with_dtype(bd).with_device<kDLCUDA, kDLROCM>(device).verify(dk);
        TensorMatcher({C, Row}).with_dtype(bd).with_device<kDLCUDA, kDLROCM>(device).verify(dv);
        TensorMatcher({C}).with_dtype<int64_t>().with_device<kDLCUDA, kDLROCM>(device).verify(tag);
        TensorMatcher({CR, CT}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(stamp);
        TensorMatcher({CR, CT}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(slot);
        TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(hand);
        TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(cnt);
        TensorMatcher({Ctl}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(ctl);
        TensorMatcher({N}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(seq_lens);
        TensorMatcher({N}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(ring);
        const auto dt = bd.unwrap();
        RuntimeCheck(dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1, "qsa step: bfloat16 cache");
        RuntimeCheck(Row.unwrap() == k.size(2) * kQpDim && Ctl.unwrap() >= 2, "qsa step: a cache slot holds a K/V row");
        RuntimeCheck(N.unwrap() >= table.size(0), "qsa step: a length and a cache row for every request");
        RuntimeCheck(CT.unwrap() >= table.size(1) * k.size(1), "qsa step: a cache entry for every token");
        RuntimeCheck(k.size(0) * k.size(1) < kQsSlot && C.unwrap() < kQsSlot, "qsa step: pages of a cached call");
        RuntimeCheck(window > 0 && 2 * window <= C.unwrap(), "qsa step: the empty slots, at most half of them");
        for (auto* p : {dk.data_ptr(), dv.data_ptr()})
            RuntimeCheck(reinterpret_cast<uintptr_t>(p) % 16 == 0, "qsa step: 16-byte aligned slots");
        a.dk = static_cast<char*>(dk.data_ptr());
        a.dv = static_cast<char*>(dv.data_ptr());
        a.tag = static_cast<int64_t*>(tag.data_ptr());
        a.stamp = static_cast<int*>(stamp.data_ptr());
        a.slot = static_cast<int*>(slot.data_ptr());
        a.hand = static_cast<int*>(hand.data_ptr());
        a.cnt = static_cast<int*>(cnt.data_ptr());
        a.ctl = static_cast<int*>(ctl.data_ptr());
        a.seq_lens = static_cast<const int*>(seq_lens.data_ptr());
        a.ring = static_cast<const int*>(ring.data_ptr());
        a.tokens = CT.unwrap();
        a.slots = static_cast<int>(C.unwrap());
        a.cache_requests = static_cast<int>(CR.unwrap());
        a.margin = static_cast<int>(margin);
        a.window = static_cast<int>(window);
        launch<true>(a, q);
    }

    static QsArgs fill(tvm::ffi::TensorView q, tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView idx,
                       tvm::ffi::TensorView table, tvm::ffi::TensorView req, tvm::ffi::TensorView out,
                       tvm::ffi::TensorView part, tvm::ffi::TensorView done, int64_t gate_ptr, int64_t gate_row,
                       int64_t gate_head) {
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
        auto G = SymbolicSize{"programs"};
        auto X = SymbolicSize{"splits"};
        auto D = SymbolicSize{"counters"};
        auto qr = SymbolicSize{"q row stride"};
        auto qh = SymbolicSize{"q head stride"};
        auto ir = SymbolicSize{"index row stride"};
        auto tr = SymbolicSize{"table row stride"};
        auto bd = SymbolicDType{};
        TensorMatcher({R, QH, kQpDim}).with_strides({qr, qh, 1}).with_dtype(bd).with_device<kDLCUDA, kDLROCM>(device).verify(q);
        TensorMatcher({R, QH, kQpDim}).with_dtype(bd).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        TensorMatcher({P, T, KH, kQpDim}).with_dtype(bd).with_device<kDLCUDA, kDLROCM>(device).verify(k);
        TensorMatcher({P, T, KH, kQpDim}).with_dtype(bd).with_device<kDLCUDA, kDLROCM>(device).verify(v);
        TensorMatcher({R, S}).with_strides({ir, 1}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(idx);
        TensorMatcher({N, L}).with_strides({tr, 1}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(table);
        TensorMatcher({R}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(req);
        TensorMatcher({G, X, kQpHeads, 258}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(part);
        TensorMatcher({D}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(done);
        const auto dt = bd.unwrap();
        RuntimeCheck(dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1, "qsa step: bfloat16");
        const int64_t kh = KH.unwrap(), page = T.unwrap(), programs = R.unwrap() * kh, splits = X.unwrap();
        RuntimeCheck(QH.unwrap() == kQpHeads * kh, "qsa step: 8 query heads a K/V head");
        RuntimeCheck(page > 0 && (page & (page - 1)) == 0 && P.unwrap() * page < int64_t{1} << 31, "qsa step: pages");
        RuntimeCheck(splits == (S.unwrap() + kQsTokens - 1) / kQsTokens && splits <= kQsMaxSplits, "qsa step: at most 4,096 selected tokens");
        RuntimeCheck(G.unwrap() == programs && D.unwrap() >= programs, "qsa step: a counter a program");
        RuntimeCheck(gate_ptr % 16 == 0 && gate_row % 8 == 0 && gate_head % 8 == 0, "qsa step: 16-byte aligned gate");
        for (auto* p : {q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), part.data_ptr()})
            RuntimeCheck(reinterpret_cast<uintptr_t>(p) % 16 == 0, "qsa step: 16-byte aligned rows");
        RuntimeCheck(qr.unwrap() % 8 == 0 && qh.unwrap() % 8 == 0, "qsa step: 16-byte strides");
        int shift = 0;
        while ((int64_t{1} << shift) < page) ++shift;
        QsArgs a{};
        a.q = static_cast<const char*>(q.data_ptr());
        a.k = static_cast<const char*>(k.data_ptr());
        a.v = static_cast<const char*>(v.data_ptr());
        a.idx = static_cast<const int*>(idx.data_ptr());
        a.table = static_cast<const int*>(table.data_ptr());
        a.req = static_cast<const int*>(req.data_ptr());
        a.out = static_cast<char*>(out.data_ptr());
        a.gate = reinterpret_cast<const char*>(gate_ptr);
        a.q_row = qr.unwrap() * 2;
        a.q_head = qh.unwrap() * 2;
        a.gate_row = gate_row * 2;
        a.gate_head = gate_head * 2;
        a.idx_row = ir.unwrap();
        a.table_row = tr.unwrap();
        a.topk = static_cast<int>(S.unwrap());
        a.splits = static_cast<int>(splits);
        a.page_shift = shift;
        a.table_width = static_cast<int>(L.unwrap());
        a.pages = static_cast<int>(P.unwrap());
        a.requests = static_cast<int>(N.unwrap());
        a.kv_heads = static_cast<int>(kh);
        a.programs = static_cast<int>(programs);
        a.part = static_cast<float4*>(part.data_ptr());
        a.part_top = reinterpret_cast<float2*>(a.part + programs * splits * kQpHeads * 64);
        a.done = static_cast<int*>(done.data_ptr());
        return a;
    }

    template <bool CACHED>
    static void launch(const QsArgs& a, tvm::ffi::TensorView q) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto R = SymbolicSize{"rows"};
        auto QH = SymbolicSize{"query heads"};
        auto bd = SymbolicDType{};
        auto qr = SymbolicSize{"q row stride"};
        auto qh = SymbolicSize{"q head stride"};
        TensorMatcher({R, QH, kQpDim}).with_strides({qr, qh, 1}).with_dtype(bd).with_device<kDLCUDA, kDLROCM>(device).verify(q);
        LaunchKernel(a.programs * a.splits, kQsThreads, device.unwrap())(qsa_step_kernel<CACHED>, a);
    }
};
