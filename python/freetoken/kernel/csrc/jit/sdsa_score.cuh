#include <freetoken/tensor.h>
#include <freetoken/utils.cuh>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

// SDSA indexer scores of a few query rows over a request's paged 132-byte key rows (kernel/sdsa_score.py): a thread a
// column, its 128 E4M3 codes unpacked to fp16 pairs (bits << 7: the value / 256, exact) once for every query row, fp32
// sums of packed fp16 dots against query words read by scalar loads.
namespace {

constexpr int kScoreThreads = 256;  // columns a program: 4 pages
constexpr int kKeyBytes = 132;
constexpr int kKeyDim = 128;

typedef _Float16 score_f16x2 __attribute__((ext_vector_type(2)));
typedef const __attribute__((address_space(4))) uint32_t* score_words;

__device__ __forceinline__ float score_dot2(uint32_t a, uint32_t b, float acc) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(score_f16x2, a), __builtin_bit_cast(score_f16x2, b), acc, false);
}

// codes: two E4M3 bytes at bits 0 and 16
__device__ __forceinline__ uint32_t score_unpack(uint32_t codes) {
    return ((codes & 0x00800080u) << 8) | ((codes & 0x007F007Fu) << 7);
}

// p, known only once `done` is computed: the query words read through it wait, where all of them loaded ahead would
// overflow the scalar registers into scratch memory
__device__ __forceinline__ score_words score_after(score_words p, float done) {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    __asm__("" : "+s"(p) : "v"(done));
#endif
    return p;
}

#ifndef FT_SCORE_PAIRS
#define FT_SCORE_PAIRS (ROWS <= 3 ? 8 : 4)
#endif

template <int ROWS>
__global__ void __launch_bounds__(kScoreThreads) sdsa_score_kernel(
    const uint32_t* q, const float* weights, const uint8_t* slab, const int32_t* table, int64_t stride_table,
    const int32_t* pos, const int32_t* seq, const int32_t* req_of_row, float* logits, int64_t stride_logits,
    int32_t* visible, int columns, int num_rows) {
    const int row0 = blockIdx.y * ROWS;
    const int req = req_of_row[row0], len = seq[req];
    int vis[ROWS], most = 0;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        vis[r] = 0;
        if (row0 + r >= num_rows) continue;
        const int upto = pos[row0 + r] + 1;
        int v = upto < len ? upto : len;
        v = v < columns ? v : columns;
        vis[r] = v > 0 ? v : 0;
        most = vis[r] > most ? vis[r] : most;
        if (blockIdx.x == 0 && threadIdx.x == 0) visible[row0 + r] = vis[r];
    }
    const int column = blockIdx.x * kScoreThreads + threadIdx.x;
    if (column >= most) return;
    const int64_t slot = static_cast<int64_t>(table[req * stride_table + column / 64]) * 64 + column % 64;
    const uint32_t* key = reinterpret_cast<const uint32_t*>(slab + slot * kKeyBytes);
    uint4 codes[kKeyDim / 16];
#pragma unroll
    for (int i = 0; i < kKeyDim / 16; ++i) codes[i] = reinterpret_cast<const uint4*>(key)[i];
    const float scale = __uint_as_float(key[kKeyDim / 4]) * 256.0f;
    score_words qw = (score_words)(q + static_cast<int64_t>(row0) * 4 * (kKeyDim / 2));
    float acc[ROWS * 4];
#pragma unroll
    for (int h = 0; h < ROWS * 4; ++h) acc[h] = 0.f;
#pragma unroll
    for (int i = 0; i < kKeyDim / 16; ++i) {
        const uint32_t words[4] = {codes[i].x, codes[i].y, codes[i].z, codes[i].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t w = words[j];
            const uint32_t lo = score_unpack((w & 0xFFu) | ((w & 0xFF00u) << 8));
            const uint32_t hi = score_unpack(((w >> 16) & 0xFFu) | ((w >> 8) & 0xFF0000u));
            const int pair = i * 8 + j * 2;
            if (pair && pair % (FT_SCORE_PAIRS) == 0) {
#pragma unroll
                for (int h = 0; h < ROWS * 4; ++h) qw = score_after(qw, acc[h]);
            }
#pragma unroll
            for (int h = 0; h < ROWS * 4; ++h) {
                acc[h] = score_dot2(lo, qw[h * (kKeyDim / 2) + pair], acc[h]);
                acc[h] = score_dot2(hi, qw[h * (kKeyDim / 2) + pair + 1], acc[h]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (column >= vis[r]) continue;
        float out = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) out += fmaxf(acc[r * 4 + h] * scale, 0.f) * weights[(row0 + r) * 4 + h];
        logits[(row0 + r) * stride_logits + column] = out;
    }
}

// A prompt chunk's rows of one request, up to ROWS a program: the thread keeps its column unpacked and walks the rows.
template <int ROWS>
__global__ void __launch_bounds__(kScoreThreads) sdsa_score_chunk_kernel(
    const uint32_t* q, const float* weights, const uint8_t* slab, const int32_t* table, const int32_t* visible,
    float* logits, int64_t stride_logits, int columns, int num_rows) {
    const int row0 = blockIdx.y * ROWS, column = blockIdx.x * kScoreThreads + threadIdx.x;
    if (column >= columns) return;
    const int page = table[column / 64];
    if (page < 0) return;
    const uint32_t* key = reinterpret_cast<const uint32_t*>(slab + (static_cast<int64_t>(page) * 64 + column % 64) * kKeyBytes);
    uint32_t k[kKeyDim / 2];
#pragma unroll
    for (int i = 0; i < kKeyDim / 16; ++i) {
        const uint4 c = reinterpret_cast<const uint4*>(key)[i];
        const uint32_t words[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            k[i * 8 + j * 2] = score_unpack((words[j] & 0xFFu) | ((words[j] & 0xFF00u) << 8));
            k[i * 8 + j * 2 + 1] = score_unpack(((words[j] >> 16) & 0xFFu) | ((words[j] >> 8) & 0xFF0000u));
        }
    }
    const float scale = __uint_as_float(key[kKeyDim / 4]) * 256.0f;
    const int last = row0 + ROWS < num_rows ? row0 + ROWS : num_rows;
    for (int row = row0; row < last; ++row) {
        const score_words qw = (score_words)(q + static_cast<int64_t>(row) * 4 * (kKeyDim / 2));
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < kKeyDim / 2; ++i)
#pragma unroll
            for (int h = 0; h < 4; ++h) acc[h] = score_dot2(k[i], qw[h * (kKeyDim / 2) + i], acc[h]);
        if (column >= visible[row]) continue;
        float out = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) out += fmaxf(acc[h] * scale, 0.f) * weights[row * 4 + h];
        logits[row * stride_logits + column] = out;
    }
}

struct SdsaScore {
    static void chunk(tvm::ffi::TensorView q, tvm::ffi::TensorView weights, tvm::ffi::TensorView slab,
                      tvm::ffi::TensorView table, tvm::ffi::TensorView visible, tvm::ffi::TensorView logits, int group) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto T = SymbolicSize{"rows"};
        auto S = SymbolicSize{"slots"};
        auto P = SymbolicSize{"pages"};
        auto C = SymbolicSize{"columns"};
        auto ls = SymbolicSize{"logits stride"};
        auto qd = SymbolicDType{};
        auto Four = SymbolicSize{"heads"};
        auto Dim = SymbolicSize{"dim"};
        auto RowB = SymbolicSize{"key row bytes"};
        TensorMatcher({T, Four, Dim}).with_dtype(qd).with_device<kDLCUDA, kDLROCM>(device).verify(q);
        TensorMatcher({T, Four}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(weights);
        TensorMatcher({S, RowB}).with_dtype<uint8_t>().with_device<kDLCUDA, kDLROCM>(device).verify(slab);
        TensorMatcher({P}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(table);
        TensorMatcher({T}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(visible);
        TensorMatcher({T, C}).with_strides({ls, 1}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(logits);
        RuntimeCheck(qd.unwrap().code == kDLFloat && qd.unwrap().bits == 16, "SDSA scores: fp16 queries");
        RuntimeCheck(Four.unwrap() == 4 && Dim.unwrap() == kKeyDim && RowB.unwrap() == kKeyBytes, "SDSA scores: key layout");
        RuntimeCheck(C.unwrap() <= P.unwrap() * 64, "SDSA scores: a page for every column");
        const int rows = static_cast<int>(T.unwrap()), columns = static_cast<int>(C.unwrap());
        const dim3 grid((columns + kScoreThreads - 1) / kScoreThreads, (rows + group - 1) / group);
        auto launch = LaunchKernel(grid, kScoreThreads, device.unwrap());
        auto go = [&](auto kernel) {
            launch(kernel, static_cast<const uint32_t*>(q.data_ptr()), static_cast<const float*>(weights.data_ptr()),
                   static_cast<const uint8_t*>(slab.data_ptr()), static_cast<const int32_t*>(table.data_ptr()),
                   static_cast<const int32_t*>(visible.data_ptr()), static_cast<float*>(logits.data_ptr()),
                   static_cast<int64_t>(ls.unwrap()), columns, rows);
        };
        switch (group) {
            case 16: go(sdsa_score_chunk_kernel<16>); break;
            case 32: go(sdsa_score_chunk_kernel<32>); break;
            case 64: go(sdsa_score_chunk_kernel<64>); break;
            case 128: go(sdsa_score_chunk_kernel<128>); break;
            default: RuntimeCheck(false, "SDSA scores: group");
        }
    }

    // group: query rows of one request a program scores together
    static void run(tvm::ffi::TensorView q, tvm::ffi::TensorView weights, tvm::ffi::TensorView slab,
                    tvm::ffi::TensorView table, tvm::ffi::TensorView pos, tvm::ffi::TensorView seq,
                    tvm::ffi::TensorView req_of_row, tvm::ffi::TensorView logits, tvm::ffi::TensorView visible, int group) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto T = SymbolicSize{"rows"};
        auto S = SymbolicSize{"slots"};
        auto B = SymbolicSize{"requests"};
        auto P = SymbolicSize{"pages"};
        auto C = SymbolicSize{"columns"};
        auto ts = SymbolicSize{"table stride"};
        auto ls = SymbolicSize{"logits stride"};
        auto qd = SymbolicDType{};
        auto Four = SymbolicSize{"heads"};
        auto Dim = SymbolicSize{"dim"};
        auto RowB = SymbolicSize{"key row bytes"};
        TensorMatcher({T, Four, Dim}).with_dtype(qd).with_device<kDLCUDA, kDLROCM>(device).verify(q);
        TensorMatcher({T, Four}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(weights);
        TensorMatcher({S, RowB}).with_dtype<uint8_t>().with_device<kDLCUDA, kDLROCM>(device).verify(slab);
        TensorMatcher({B, P}).with_strides({ts, 1}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(table);
        TensorMatcher({T}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(pos);
        TensorMatcher({B}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(seq);
        TensorMatcher({T}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(req_of_row);
        TensorMatcher({T, C}).with_strides({ls, 1}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(logits);
        TensorMatcher({T}).with_dtype<int32_t>().with_device<kDLCUDA, kDLROCM>(device).verify(visible);
        RuntimeCheck(qd.unwrap().code == kDLFloat && qd.unwrap().bits == 16, "SDSA scores: fp16 queries");
        RuntimeCheck(Four.unwrap() == 4 && Dim.unwrap() == kKeyDim && RowB.unwrap() == kKeyBytes, "SDSA scores: key layout");
        const int rows = static_cast<int>(T.unwrap()), columns = static_cast<int>(C.unwrap());
        const dim3 grid((columns + kScoreThreads - 1) / kScoreThreads, (rows + group - 1) / group);
        auto launch = LaunchKernel(grid, kScoreThreads, device.unwrap());
        auto go = [&](auto kernel) {
            launch(kernel, static_cast<const uint32_t*>(q.data_ptr()), static_cast<const float*>(weights.data_ptr()),
                   static_cast<const uint8_t*>(slab.data_ptr()), static_cast<const int32_t*>(table.data_ptr()),
                   static_cast<int64_t>(ts.unwrap()), static_cast<const int32_t*>(pos.data_ptr()),
                   static_cast<const int32_t*>(seq.data_ptr()), static_cast<const int32_t*>(req_of_row.data_ptr()),
                   static_cast<float*>(logits.data_ptr()), static_cast<int64_t>(ls.unwrap()),
                   static_cast<int32_t*>(visible.data_ptr()), columns, rows);
        };
        switch (group) {
            case 1: go(sdsa_score_kernel<1>); break;
            case 2: go(sdsa_score_kernel<2>); break;
            case 3: go(sdsa_score_kernel<3>); break;
            case 4: go(sdsa_score_kernel<4>); break;
            case 8: go(sdsa_score_kernel<8>); break;
            case 16: go(sdsa_score_kernel<16>); break;
            default: RuntimeCheck(false, "SDSA scores: group");
        }
    }
};

}  // namespace
