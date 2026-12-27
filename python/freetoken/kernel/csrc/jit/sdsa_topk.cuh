#include <freetoken/tensor.h>
#include <freetoken/utils.cuh>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

// Exact top-K columns of wide score rows, in one pass (kernel/sdsa_topk.py): a program a row reads it left to right and
// appends the columns above a rising bound to a buffer of kTopkCap entries; a full buffer is cut down to its own top K,
// whose K-th key becomes the bound. A row of S columns needs about 1 + ln(S / 8192) / 1.4 cuts.
namespace {

constexpr int kTopkThreads = 256;
constexpr int kTopkWaves = kTopkThreads / 32;
constexpr int kTopkCap = 8192;
constexpr int kTopkHeld = kTopkCap / kTopkThreads;  // buffer entries a thread holds during a cut

__device__ __forceinline__ uint32_t topk_ballot(bool x) { return __builtin_amdgcn_ballot_w32(x); }
__device__ __forceinline__ int topk_below(uint32_t mask) { return __builtin_amdgcn_mbcnt_lo(mask, 0); }

// fp32 -> uint32 in the float order; 0: a dead column (-inf, NaN)
__device__ __forceinline__ uint32_t topk_key(uint32_t bits) {
    const uint32_t key = (bits >> 31) ? ~bits : (bits | 0x80000000u);
    return __uint_as_float(bits) > -__builtin_inff() ? key : 0u;
}

struct TopkGroup {
    int* slots;  // two sets of kTopkWaves words, written in turn: one barrier an exchange
    int turn;

    // sum over the program of a value the wave's threads share; before: the sum over the waves before this one
    __device__ __forceinline__ int sum(int mine, int& before) {
        int* set = slots + (turn ? kTopkWaves : 0);
        turn ^= 1;
        const int wave = threadIdx.x / 32;
        if (threadIdx.x % 32 == 0) set[wave] = mine;
        __syncthreads();
        int all = 0;
        before = 0;
#pragma unroll
        for (int w = 0; w < kTopkWaves; ++w) {
            const int s = set[w];
            before += w < wave ? s : 0;
            all += s;
        }
        return all;
    }

    // exclusive prefix over the threads of a count of at most 63
    __device__ __forceinline__ int scan(int count, int& first) {
        int mine = 0, inside = 0, before;
#pragma unroll
        for (int b = 0; b < 6; ++b) {
            const uint32_t mask = topk_ballot((count >> b) & 1);
            mine += __builtin_popcount(mask) << b;
            inside += topk_below(mask) << b;
        }
        const int all = sum(mine, before);
        first = before + inside;
        return all;
    }
};

// The K largest of the buffer's n > K entries (the lower column wins a tie), in column order: to the buffer's front, or
// their columns to out. Returns the bound the next keys must exceed.
template <int K>
__device__ __forceinline__ uint32_t topk_cut(TopkGroup& group, uint32_t* keys, int32_t* cols, int n, int32_t* out) {
    uint32_t key[kTopkHeld];
    int32_t col[kTopkHeld];
    const int base = threadIdx.x * kTopkHeld;
#pragma unroll
    for (int i = 0; i < kTopkHeld; i += 4) {
        uint4 k = make_uint4(0, 0, 0, 0), c = k;
        if (base + i < n) {
            k = *reinterpret_cast<const uint4*>(keys + base + i);
            c = *reinterpret_cast<const uint4*>(cols + base + i);
        }
        const uint32_t kw[4] = {k.x, k.y, k.z, k.w}, cw[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            key[i + j] = base + i + j < n ? kw[j] : 0u;
            col[i + j] = static_cast<int32_t>(cw[j]);
        }
    }
    int before;
    auto count = [&](uint32_t least) {
        int mine = 0;
#pragma unroll
        for (int i = 0; i < kTopkHeld; ++i) mine += __builtin_popcount(topk_ballot(key[i] >= least));
        return group.sum(mine, before);
    };
    uint32_t bound = 0;  // the largest value at least K keys reach, bit by bit
    int reach = n;
    for (int bit = 31; bit >= 0 && reach != K; --bit) {
        const uint32_t least = bound | (1u << bit);
        const int c = count(least);
        if (c >= K) {
            bound = least;
            reach = c;
        }
    }
    uint32_t keep = 0;
    if (reach == K) {
        bound -= 1;  // keys equal to it may still come: the next cut settles them
#pragma unroll
        for (int i = 0; i < kTopkHeld; ++i) keep |= (key[i] > bound ? 1u : 0u) << i;
    } else {
        const int above = bound == 0xFFFFFFFFu ? 0 : count(bound + 1);
        uint32_t ties = 0;
#pragma unroll
        for (int i = 0; i < kTopkHeld; ++i) {
            keep |= (key[i] > bound ? 1u : 0u) << i;
            ties |= (key[i] == bound ? 1u : 0u) << i;
        }
        int rank;
        group.scan(__builtin_popcount(ties), rank);
#pragma unroll
        for (int i = 0; i < kTopkHeld; ++i)
            if ((ties >> i) & 1) {
                if (rank < K - above) keep |= 1u << i;
                ++rank;
            }
    }
    int at;
    group.scan(__builtin_popcount(keep), at);
#pragma unroll
    for (int i = 0; i < kTopkHeld; ++i)
        if ((keep >> i) & 1) {
            if (out != nullptr) {
                out[at] = col[i];
            } else {
                keys[at] = key[i];
                cols[at] = col[i];
            }
            ++at;
        }
    return bound;
}

// PER: columns a thread reads at a time
template <int K, int PER>
__global__ void __launch_bounds__(kTopkThreads) sdsa_topk_kernel(
    const uint32_t* logits, int64_t stride_logits, const int32_t* visible, int32_t* out, int64_t stride_out,
    uint32_t* scratch, int64_t stride_scratch, int columns) {
    __shared__ int slots[2 * kTopkWaves];
    TopkGroup group{slots, 0};
    const int64_t row = blockIdx.x;
    int limit = visible[row];
    limit = limit < columns ? limit : columns;
    const uint32_t* scores = logits + row * stride_logits;
    uint32_t* keys = scratch + row * stride_scratch;
    int32_t* cols = reinterpret_cast<int32_t*>(keys + kTopkCap);
    out += row * stride_out;
    int n = 0;
    uint32_t bound = 0;
    for (int a = 0; a < limit; a += PER * kTopkThreads) {
        const int first = a + threadIdx.x * PER;
        uint32_t key[PER], hit = 0;
#pragma unroll
        for (int i = 0; i < PER; i += 4) {
            uint4 s = make_uint4(0, 0, 0, 0);
            if (first + i < limit) s = *reinterpret_cast<const uint4*>(scores + first + i);
            const uint32_t sw[4] = {s.x, s.y, s.z, s.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                key[i + j] = first + i + j < limit ? topk_key(sw[j]) : 0u;
                hit |= (key[i + j] > bound ? 1u : 0u) << (i + j);
            }
        }
        int at;
        const int more = group.scan(__builtin_popcount(hit), at);
        at += n;
#pragma unroll
        for (int i = 0; i < PER; ++i)
            if ((hit >> i) & 1) {
                keys[at] = key[i];
                cols[at] = first + i;
                ++at;
            }
        n += more;
        if (n > kTopkCap - PER * kTopkThreads && a + PER * kTopkThreads < limit) {
            __syncthreads();
            bound = topk_cut<K>(group, keys, cols, n, nullptr);
            __syncthreads();
            n = K;
        }
    }
    __syncthreads();
    if (n > K) {
        topk_cut<K>(group, keys, cols, n, out);
        return;
    }
    for (int i = threadIdx.x; i < K; i += kTopkThreads) out[i] = i < n ? cols[i] : -1;
}

struct SdsaTopk {
    static void run(tvm::ffi::TensorView logits, tvm::ffi::TensorView visible, tvm::ffi::TensorView out,
                    tvm::ffi::TensorView scratch, int per) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto T = SymbolicSize{"rows"};
        auto C = SymbolicSize{"columns"};
        auto K = SymbolicSize{"top k"};
        auto W = SymbolicSize{"scratch width"};
        auto ls = SymbolicSize{"logits stride"};
        auto os = SymbolicSize{"out stride"};
        auto ss = SymbolicSize{"scratch stride"};
        TensorMatcher({T, C}).with_strides({ls, 1}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(logits);
        TensorMatcher({T}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(visible);
        TensorMatcher({T, K}).with_strides({os, 1}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(out);
        TensorMatcher({T, W}).with_strides({ss, 1}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(scratch);
        RuntimeCheck(K.unwrap() == 2048 && W.unwrap() == 2 * kTopkCap, "SDSA top-k: 2048 of a row, 16384 words of scratch");
        RuntimeCheck(C.unwrap() % 4 == 0 && ls.unwrap() % 4 == 0, "SDSA top-k: columns in fours");
        auto launch = LaunchKernel(dim3(static_cast<int>(T.unwrap())), kTopkThreads, device.unwrap());
        auto go = [&](auto kernel) {
            launch(kernel, static_cast<const uint32_t*>(logits.data_ptr()), static_cast<int64_t>(ls.unwrap()),
                   static_cast<const int32_t*>(visible.data_ptr()), static_cast<int32_t*>(out.data_ptr()),
                   static_cast<int64_t>(os.unwrap()), static_cast<uint32_t*>(scratch.data_ptr()),
                   static_cast<int64_t>(ss.unwrap()), static_cast<int>(C.unwrap()));
        };
        switch (per) {
            case 8: go(sdsa_topk_kernel<2048, 8>); break;
            case 16: go(sdsa_topk_kernel<2048, 16>); break;
            default: RuntimeCheck(false, "SDSA top-k: columns a thread");
        }
    }
};

}  // namespace
