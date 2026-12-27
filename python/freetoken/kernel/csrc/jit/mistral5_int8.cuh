#include "expert_dma.cuh"

// GEMV over weight-only int8 rows (one fp32 scale a row) for Mistral 5 Nano's decode steps (kernel/mistral5_int8.py):
// 1-4 bf16 activation rows, fp32 sums, bf16 / clamped-relu2 / fp32 outputs. The first programs of a launch may bring in a
// step's missing expert rows instead (kernel/triton/mistral5_fused.py CopyPlan, DmaPlan): copy them from host memory, or
// ring the copy engine's host thread, or wait for it (expert_dma.cuh).
namespace {

enum SideWork { kCopyRows = 0, kRing = 1, kWait = 2 };
enum OutKind { kBf16 = 0, kRelu2 = 1, kFp32 = 2 };

struct CopyArgs {
    const int64_t* dst;   // [4] slot pool address of each bank
    const int64_t* src;   // [4] host bank address
    const int32_t* slot;  // the slots filled
    const int32_t* row;   // their rows in the host banks
    const int64_t* num;
    int64_t bytes[4];     // row bytes of each bank
    int programs;
    int side;             // SideWork of those programs
    DmaMail* mail;
    uint64_t* counter;
    int layer;
};

__device__ __forceinline__ float m5_bf16(uint32_t b) { return __uint_as_float(b << 16); }

__device__ __forceinline__ uint16_t m5_to_bf16(float f) {
    if (f != f) return 0x7FFFu;
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

template <int M>
__device__ __forceinline__ float m5_xmask(float v) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + M, 0xF, 0xF, false));
}

__device__ __forceinline__ float m5_lanes(float t) {
    t += m5_xmask<8>(t);
    t += m5_xmask<4>(t);
    t += m5_xmask<2>(t);
    t += m5_xmask<1>(t);
    return t + __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(t), 0x76543210u, 0xFEDCBA98u, false, false));
}

// program p of c.programs: every programs-th 4 KiB page of the planned rows, the threads side by side
__device__ __forceinline__ void m5_copy(const CopyArgs& c, int p, int threads) {
    int first[5];
    first[0] = 0;
    for (int k = 0; k < 4; ++k) first[k + 1] = first[k] + static_cast<int>((c.bytes[k] + 4095) / 4096);
    const int pages = first[4], total = static_cast<int>(*c.num) * pages;
    for (int page = p; page < total; page += c.programs) {
        const int m = page / pages, q = page - m * pages;
        const int k = (q >= first[1]) + (q >= first[2]) + (q >= first[3]);
        const int64_t at = static_cast<int64_t>(q - first[k]) * 4096, size = c.bytes[k];
        const char* s = reinterpret_cast<const char*>(c.src[k]) + c.row[m] * size + at;
        char* d = reinterpret_cast<char*>(c.dst[k]) + static_cast<int64_t>(c.slot[m]) * size + at;
        for (int off = threadIdx.x * 16; off < 4096; off += threads * 16)
            if (at + off < size) *reinterpret_cast<uint4*>(d + off) = *reinterpret_cast<const uint4*>(s + off);
    }
}

template <int W, int BN, int ROWS, int KIND>
__global__ void __launch_bounds__(32 * W) m5_int8_gemv_kernel(const uint16_t* __restrict__ a, const int8_t* __restrict__ w,
                                                              const float* __restrict__ scale, void* __restrict__ out,
                                                              int K, int64_t sw, int64_t sa, int64_t so, float clamp,
                                                              CopyArgs copy) {
    if (static_cast<int>(blockIdx.x) < copy.programs) {
        if (copy.side == kRing) dma_publish(copy.mail, copy.counter, copy.slot, copy.row, copy.num, copy.layer);
        else if (copy.side == kWait) dma_wait(copy.mail, copy.counter, copy.num);
        else m5_copy(copy, blockIdx.x, 32 * W);
        return;
    }
    __shared__ float red[W][ROWS * BN];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x - copy.programs) * BN;
    float acc[ROWS][BN];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int n = 0; n < BN; ++n) acc[r][n] = 0.f;
    for (int k = threadIdx.x * 16; k < K; k += 32 * W * 16) {
        float av[ROWS][16];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint4* ap = reinterpret_cast<const uint4*>(a + r * sa + k);
            const uint4 lo = ap[0], hi = ap[1];
            const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                av[r][2 * i] = m5_bf16(words[i]);
                av[r][2 * i + 1] = __uint_as_float(words[i] & 0xFFFF0000u);
            }
        }
#pragma unroll
        for (int n = 0; n < BN; ++n) {
            const uint4 q = *reinterpret_cast<const uint4*>(w + (n0 + n) * sw + k);
            const uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float wf = static_cast<float>(static_cast<int8_t>((words[i / 4] >> (8 * (i % 4))) & 0xFF));
#pragma unroll
                for (int r = 0; r < ROWS; ++r) acc[r][n] = __builtin_fmaf(wf, av[r][i], acc[r][n]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int n = 0; n < BN; ++n) {
            const float t = m5_lanes(acc[r][n]);
            if (lane == 0) red[warp][r * BN + n] = t;
        }
    __syncthreads();
    if (threadIdx.x < ROWS * BN) {
        const int r = threadIdx.x / BN, n = threadIdx.x % BN;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < W; ++i) s += red[i][threadIdx.x];
        s *= scale[n0 + n];
        const int64_t at = r * so + n0 + n;
        if constexpr (KIND == kFp32) {
            static_cast<float*>(out)[at] = s;
        } else {
            if constexpr (KIND == kRelu2) {
                const float h = m5_bf16(m5_to_bf16(s)), c = fmaxf(clamp * tanhf(h / clamp), 0.f);
                s = c * c;
            }
            static_cast<uint16_t*>(out)[at] = m5_to_bf16(s);
        }
    }
}

struct Args {
    const uint16_t* a;
    const int8_t* w;
    const float* scale;
    void* out;
    int k;
    int64_t sw, sa, so;
    float clamp;
    CopyArgs copy;
};

template <int W, int BN, int ROWS, class L>
void m5_launch_kind(L& launch, int kind, const Args& g) {
    if (kind == kFp32) launch(m5_int8_gemv_kernel<W, BN, ROWS, kFp32>, g.a, g.w, g.scale, g.out, g.k, g.sw, g.sa, g.so, g.clamp, g.copy);
    else if (kind == kRelu2) launch(m5_int8_gemv_kernel<W, BN, ROWS, kRelu2>, g.a, g.w, g.scale, g.out, g.k, g.sw, g.sa, g.so, g.clamp, g.copy);
    else launch(m5_int8_gemv_kernel<W, BN, ROWS, kBf16>, g.a, g.w, g.scale, g.out, g.k, g.sw, g.sa, g.so, g.clamp, g.copy);
}

template <int W, int BN, class L>
void m5_launch_rows(L& launch, int rows, int kind, const Args& g) {
    if (rows == 1) m5_launch_kind<W, BN, 1>(launch, kind, g);
    else if (rows == 2) m5_launch_kind<W, BN, 2>(launch, kind, g);
    else if (rows == 3) m5_launch_kind<W, BN, 3>(launch, kind, g);
    else m5_launch_kind<W, BN, 4>(launch, kind, g);
}

// the (warps, rows a program) shapes built
#ifdef M5_SWEEP
#define M5_CASES M5_CASE(2, 2) M5_CASE(2, 4) M5_CASE(3, 2) M5_CASE(3, 4) M5_CASE(4, 2) M5_CASE(4, 4) M5_CASE(6, 2) M5_CASE(6, 4)
#else
#define M5_CASES M5_CASE(3, 4) M5_CASE(6, 4)
#endif

struct Mistral5Int8Gemv {
    // warps, bn: the program's shape; copy: programs (0: none), then the plan's five tensors and the banks' row bytes
    static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView scale, tvm::ffi::TensorView out,
                    int warps, int bn, int kind, double clamp, int programs, tvm::ffi::TensorView dst,
                    tvm::ffi::TensorView src, tvm::ffi::TensorView slot, tvm::ffi::TensorView row, tvm::ffi::TensorView num,
                    int64_t b0, int64_t b1, int64_t b2, int64_t b3, int side, int64_t mail,
                    tvm::ffi::TensorView counter, int layer) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto M = SymbolicSize{"rows"};
        auto N = SymbolicSize{"N"};
        auto K = SymbolicSize{"K"};
        auto xs = SymbolicSize{"x row stride"};
        auto ws = SymbolicSize{"w row stride"};
        auto os = SymbolicSize{"out row stride"};
        auto xd = SymbolicDType{};
        auto od = SymbolicDType{};
        TensorMatcher({M, K}).with_strides({xs, 1}).with_dtype(xd).with_device<kDLCUDA, kDLROCM>(device).verify(x);
        TensorMatcher({N, K}).with_strides({ws, 1}).with_dtype<int8_t>().with_device<kDLCUDA, kDLROCM>(device).verify(w);
        TensorMatcher({N}).with_dtype<float>().with_device<kDLCUDA, kDLROCM>(device).verify(scale);
        TensorMatcher({M, N}).with_strides({os, 1}).with_dtype(od).with_device<kDLCUDA, kDLROCM>(device).verify(out);
        RuntimeCheck(xd.unwrap().code == kDLBfloat && xd.unwrap().bits == 16, "mistral5 int8 GEMV: bf16 x");
        RuntimeCheck(kind == kFp32 ? od.unwrap().code == kDLFloat && od.unwrap().bits == 32
                                   : od.unwrap().code == kDLBfloat && od.unwrap().bits == 16, "mistral5 int8 GEMV: out dtype");
        const int m = static_cast<int>(M.unwrap()), n = static_cast<int>(N.unwrap()), k = static_cast<int>(K.unwrap());
        RuntimeCheck(m >= 1 && m <= 4 && k % 16 == 0 && n % bn == 0, "mistral5 int8 GEMV: 1-4 rows, K % 16, N % bn");
        const Args g{static_cast<const uint16_t*>(x.data_ptr()), static_cast<const int8_t*>(w.data_ptr()),
                     static_cast<const float*>(scale.data_ptr()), out.data_ptr(), k, ws.unwrap(), xs.unwrap(), os.unwrap(),
                     static_cast<float>(clamp),
                     CopyArgs{static_cast<const int64_t*>(dst.data_ptr()), static_cast<const int64_t*>(src.data_ptr()),
                              static_cast<const int32_t*>(slot.data_ptr()), static_cast<const int32_t*>(row.data_ptr()),
                              static_cast<const int64_t*>(num.data_ptr()), {b0, b1, b2, b3}, programs,
                              side, reinterpret_cast<DmaMail*>(mail), static_cast<uint64_t*>(counter.data_ptr()), layer}};
        auto launch = LaunchKernel(programs + n / bn, 32 * warps, device.unwrap());
#define M5_CASE(W_, BN_) if (warps == W_ && bn == BN_) return m5_launch_rows<W_, BN_>(launch, m, kind, g);
        M5_CASES
#undef M5_CASE
        RuntimeCheck(false, "mistral5 int8 GEMV: no such program shape");
    }
};

}  // namespace
