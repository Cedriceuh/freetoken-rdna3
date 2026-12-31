#include <freetoken/tensor.h>
#include <freetoken/utils.cuh>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

// FREETOKEN_PROMPT_PLAN: the bookkeeping of a prompt layer's routed experts, one program a launch. plan: what
// moe/offload_kernels.py's prefill_routed_plan and prefill_demote do in nine launches (the slots of the routed experts
// and of the ones predicted for the next layer, the copies of the absent ones). align: kernel/triton/moe_align.py's
// large path and blocks_to_slots in one.
namespace {

constexpr int kPpThreads = 256, kPpExperts = 256, kPpMaxSlots = 12288, kPpMaxRoutes = 16384;

// exclusive prefix sum over the program's threads (two counts packed in 16 bits each pass too); total: the whole sum
__device__ __forceinline__ uint32_t pp_scan(uint32_t (*buf)[kPpThreads], uint32_t v, uint32_t& total) {
    const int t = threadIdx.x;
    uint32_t sum = v;
    int b = 0;
#pragma unroll
    for (int d = 1; d < kPpThreads; d *= 2, b ^= 1) {
        buf[b][t] = sum;
        __syncthreads();
        if (t >= d) sum += buf[b][t - d];
        __syncthreads();
    }
    buf[0][t] = sum;
    __syncthreads();
    total = buf[0][kPpThreads - 1];
    __syncthreads();
    return sum - v;
}

// decode stamps its hits ahead of the clock (FREETOKEN_MOE_HIT_BONUS), so a slot's steps since then may be negative
__device__ __forceinline__ uint32_t pp_age(int64_t steps) {
    const int64_t a = steps + (1 << 20);
    return a < 1 ? 1u : a > 0xFFFFFFFFll ? 0xFFFFFFFFu : static_cast<uint32_t>(a);
}

struct PpArgs {
    const int* ids;        // [n] the routed experts
    const int64_t* pred;   // [n_pred] the ones predicted for the next layer
    int *slot_of_id, *id_of_slot;
    int64_t *usage, *step;
    int *fix_dst, *fix_src, *ahead;  // ahead: [E] slots, [E] experts
    int64_t *fix_num, *ahead_num;
    int *slot_of_fix, *slot_of_ahead;
    const int *old_a, *old_b;  // or null: [E] slots of the layer before to give up first, -1 = none
    int* host;                 // or null: pinned [1 + 2 E], the copies ahead as the host reads them
    int n, n_pred, base, base_next, has_next, slots;
};

__global__ void __launch_bounds__(kPpThreads) prompt_plan_kernel(PpArgs p) {
    __shared__ uint32_t age[kPpMaxSlots];  // a slot's steps since its last use (pp_age), 0 = in use by this call
    __shared__ uint8_t mark[2][kPpExperts];
    __shared__ uint32_t hist[kPpThreads], buf[2][kPpThreads], pick[2];
    __shared__ int victim[2 * kPpExperts], found_at[2 * kPpExperts];
    const int e = threadIdx.x, C = p.slots;
    const int64_t step = *p.step + 1;
    mark[0][e] = mark[1][e] = 0;
    for (int c = e; c < C; c += kPpThreads) {
        const int64_t u = p.usage[c];
        age[c] = u == step ? 0u : pp_age(step - u);
    }
    __syncthreads();
    for (const int* old : {p.old_a, p.old_b}) {
        const int s = old != nullptr ? old[e] : -1;
        if (s >= 0) {
            p.usage[s] = 0;
            age[s] = pp_age(step);
        }
    }
    for (int q = e; 4 * q < p.n; q += kPpThreads) {
        const int4 v = reinterpret_cast<const int4*>(p.ids)[q];
        mark[0][v.x] = 1, mark[0][v.y] = 1, mark[0][v.z] = 1, mark[0][v.w] = 1;
    }
    for (int q = e; 2 * q < p.n_pred; q += kPpThreads) {
        const int4 v = reinterpret_cast<const int4*>(p.pred)[q];
        mark[1][v.x] = 1, mark[1][v.z] = 1;
    }
    __syncthreads();
    const bool r = mark[0][e], a = p.has_next && mark[1][e];
    const int sr = r ? p.slot_of_id[p.base + e] : 0, sa = a ? p.slot_of_id[p.base_next + e] : 0;
    if (r && sr >= 0) p.usage[sr] = step, age[sr] = 0;
    if (a && sa >= 0) p.usage[sa] = step, age[sa] = 0;
    const bool need_r = r && sr < 0, need_a = a && sa < 0;
    uint32_t total;
    const uint32_t rank = pp_scan(buf, (need_r ? 1u : 0u) | (need_a ? 1u << 16 : 0u), total);
    const int nr = total & 0xFFFF, na = total >> 16, rr = rank & 0xFFFF, ra = rank >> 16;
    if (nr + na > 0) {
        // the oldest nr + na slots: every age above `cut`, then the first `left` slots of that age. A byte of cut a pass
        uint32_t cut = 0;
        int left = nr + na;
#pragma unroll 1
        for (int shift = 24; shift >= 0; shift -= 8) {
            hist[e] = 0;
            __syncthreads();
            for (int c = e; c < C; c += kPpThreads) {
                const uint32_t v = age[c] >> shift;
                if ((shift == 24 ? 0u : v >> 8) == cut) atomicAdd(&hist[v & 255], 1u);
            }
            __syncthreads();
            uint32_t all;
            const uint32_t mine = hist[255 - e], before = pp_scan(buf, mine, all);
            if (before < static_cast<uint32_t>(left) && before + mine >= static_cast<uint32_t>(left)) {
                pick[0] = 255 - e;
                pick[1] = left - before;
            }
            __syncthreads();
            cut = cut << 8 | pick[0];
            left = pick[1];
            __syncthreads();
        }
        const int each = (C + kPpThreads - 1) / kPpThreads, c0 = e * each, c1 = c0 + each < C ? c0 + each : C;
        uint32_t found = 0;
        for (int c = c0; c < c1; ++c) found += age[c] > cut ? 1u : age[c] == cut ? 1u << 16 : 0u;
        uint32_t sum;
        const uint32_t at = pp_scan(buf, found, sum);
        int above = at & 0xFFFF, same = at >> 16;
        for (int c = c0; c < c1; ++c) {
            if (age[c] > cut) found_at[above++] = c;
            else if (age[c] == cut && same++ < left) found_at[nr + na - left + same - 1] = c;
        }
        __syncthreads();
        for (int i = e; i < nr + na; i += kPpThreads) {  // the oldest first, then by slot
            const int s = found_at[i];
            const uint32_t mine = age[s];
            int before = 0;
            for (int j = 0; j < nr + na; ++j) before += age[found_at[j]] > mine || (age[found_at[j]] == mine && found_at[j] < s);
            victim[before] = s;
        }
        __syncthreads();
    }
    const int vr = need_r ? victim[rr] : -1, va = need_a ? victim[nr + ra] : -1;
    if (need_r) {
        const int old = p.id_of_slot[vr];
        if (old >= 0) p.slot_of_id[old] = -1;
        p.id_of_slot[vr] = p.base + e, p.slot_of_id[p.base + e] = vr, p.usage[vr] = step;
        p.fix_dst[rr] = vr, p.fix_src[rr] = e;
    }
    if (need_a) {
        const int old = p.id_of_slot[va];
        if (old >= 0) p.slot_of_id[old] = -1;
        p.id_of_slot[va] = p.base_next + e, p.slot_of_id[p.base_next + e] = va, p.usage[va] = step;
        p.ahead[ra] = va, p.ahead[kPpExperts + ra] = e;
        if (p.host != nullptr) p.host[1 + ra] = va, p.host[1 + kPpExperts + ra] = e;
    }
    p.slot_of_fix[e] = vr;
    p.slot_of_ahead[e] = va;
    if (e == 0) {
        *p.step = step, *p.fix_num = nr, *p.ahead_num = na;
        if (p.host != nullptr) p.host[0] = na;
    }
}

struct PaArgs {
    const int* ids;       // [n]
    const int* slot_map;  // [E] or null
    int *sorted, *owner, *padded;
    int n, block;
};

__global__ void __launch_bounds__(kPpThreads) prompt_align_kernel(PaArgs p) {
    __shared__ uint8_t id[kPpMaxRoutes];
    __shared__ int count[kPpExperts], next[kPpExperts];
    __shared__ uint32_t buf[2][kPpThreads];
    const int e = threadIdx.x;
    count[e] = 0;
    __syncthreads();
    for (int q = e; 4 * q < p.n; q += kPpThreads) {
        const int4 v = reinterpret_cast<const int4*>(p.ids)[q];
        reinterpret_cast<uint32_t*>(id)[q] = v.x | v.y << 8 | v.z << 16 | v.w << 24;
        atomicAdd(&count[v.x], 1), atomicAdd(&count[v.y], 1), atomicAdd(&count[v.z], 1), atomicAdd(&count[v.w], 1);
    }
    __syncthreads();
    const int c = count[e], blocks = (c + p.block - 1) / p.block;
    uint32_t total;
    const int first = pp_scan(buf, blocks, total);
    if (blocks > 0) {
        const int owner = p.slot_map != nullptr ? p.slot_map[e] : e;
        for (int j = 0; j < blocks; ++j) p.owner[first + j] = owner;
        for (int j = c; j < blocks * p.block; ++j) p.sorted[first * p.block + j] = p.n;
    }
    next[e] = first * p.block;
    if (e == 0) *p.padded = total * p.block;
    __syncthreads();
    for (int i = e; i < p.n; i += kPpThreads) p.sorted[atomicAdd(&next[id[i]], 1)] = i;
}

struct PromptPlan {
    template <typename T>
    static T* ptr(const tvm::ffi::TensorView& t) { return static_cast<T*>(t.data_ptr()); }
    static void flat(const tvm::ffi::TensorView& t, int64_t least, int bits, const char* what) {
        host::RuntimeCheck(t.ndim() <= 1 && (t.ndim() == 0 || (t.stride(0) == 1 && t.size(0) >= least)) && t.dtype().bits == bits, what);
    }

    // old_a, old_b, host: addresses, 0 = none
    static void plan(tvm::ffi::TensorView ids, tvm::ffi::TensorView pred, tvm::ffi::TensorView slot_of_id, tvm::ffi::TensorView id_of_slot,
                     tvm::ffi::TensorView usage, tvm::ffi::TensorView step, tvm::ffi::TensorView fix_dst, tvm::ffi::TensorView fix_src,
                     tvm::ffi::TensorView fix_num, tvm::ffi::TensorView ahead, tvm::ffi::TensorView ahead_num,
                     tvm::ffi::TensorView slot_of_fix, tvm::ffi::TensorView slot_of_ahead, int64_t old_a, int64_t old_b, int64_t host_plan,
                     int64_t base, int64_t base_next, bool has_next) {
        using host::RuntimeCheck;
        const int64_t C = id_of_slot.size(0), n = ids.size(0), m = pred.size(0);
        flat(ids, 0, 32, "prompt plan: int32 routes"), flat(pred, 0, 64, "prompt plan: int64 predictions");
        flat(slot_of_id, (base > base_next ? base : base_next) + kPpExperts, 32, "prompt plan: the slot map");
        flat(id_of_slot, 2 * kPpExperts, 32, "prompt plan: the slots' owners"), flat(usage, C, 64, "prompt plan: the slots' use");
        for (const auto* t : {&fix_dst, &fix_src, &slot_of_fix, &slot_of_ahead}) flat(*t, kPpExperts, 32, "prompt plan: a row an expert");
        flat(ahead, 2 * kPpExperts, 32, "prompt plan: the copies ahead");
        for (const auto* t : {&step, &fix_num, &ahead_num}) flat(*t, 1, 64, "prompt plan: int64 counters");
        RuntimeCheck(C <= kPpMaxSlots && base >= 0 && base_next >= 0 && n % 4 == 0 && m % 2 == 0, "prompt plan: sizes");
        RuntimeCheck(reinterpret_cast<uintptr_t>(ids.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(pred.data_ptr()) % 16 == 0,
                     "prompt plan: 16-byte aligned ids");
        const PpArgs p{ptr<const int>(ids), ptr<const int64_t>(pred), ptr<int>(slot_of_id), ptr<int>(id_of_slot), ptr<int64_t>(usage),
                       ptr<int64_t>(step), ptr<int>(fix_dst), ptr<int>(fix_src), ptr<int>(ahead), ptr<int64_t>(fix_num),
                       ptr<int64_t>(ahead_num), ptr<int>(slot_of_fix), ptr<int>(slot_of_ahead), reinterpret_cast<const int*>(old_a),
                       reinterpret_cast<const int*>(old_b), reinterpret_cast<int*>(host_plan), static_cast<int>(n), static_cast<int>(m),
                       static_cast<int>(base), static_cast<int>(base_next), static_cast<int>(has_next), static_cast<int>(C)};
        host::LaunchKernel(1, kPpThreads, id_of_slot.device())(prompt_plan_kernel, p);
    }

    static void align(tvm::ffi::TensorView ids, int64_t slot_map, tvm::ffi::TensorView sorted, tvm::ffi::TensorView owner,
                      tvm::ffi::TensorView padded, int64_t block) {
        using host::RuntimeCheck;
        const int64_t n = ids.size(0), most = n + kPpExperts * (block - 1);
        flat(ids, 4, 32, "prompt align: int32 routes"), flat(padded, 1, 32, "prompt align: the padded count");
        const int64_t need = n < kPpExperts ? n * block : most;
        flat(sorted, need, 32, "prompt align: the sorted routes"), flat(owner, (need + block - 1) / block, 32, "prompt align: the blocks");
        RuntimeCheck(n % 4 == 0 && n <= kPpMaxRoutes && block >= 1 && reinterpret_cast<uintptr_t>(ids.data_ptr()) % 16 == 0,
                     "prompt align: up to 16384 routes, 16-byte aligned");
        const PaArgs p{ptr<const int>(ids), reinterpret_cast<const int*>(slot_map), ptr<int>(sorted), ptr<int>(owner), ptr<int>(padded),
                       static_cast<int>(n), static_cast<int>(block)};
        host::LaunchKernel(1, kPpThreads, ids.device())(prompt_align_kernel, p);
    }
};

}  // namespace
