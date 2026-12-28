#include <freetoken/utils.cuh>

#include <cstdint>

// A large kernel's code read as data, ahead of its instruction fetch. After a wide decode step's experts (over 100 MB of
// weights a layer) a kernel's code is in no cache, and the fetch brings it from the video memory a line after the other: 8
// us for the 25 KB of moe_front.cuh. A few threads that load all of it at once put it in the L2 cache in one round trip.
//
// Only this module's code is ever read: up to ft_code_end<TAG>, a function that a compiler emits after the kernel that
// names it (a TAG of its own each). Should one place it before, nothing is read (the kernel only loses the time won).
namespace {

template <int TAG>
__device__ __attribute__((noinline)) void ft_code_end() {
    __asm__ volatile("s_nop %0" : : "i"(TAG % 8));
}

__device__ __forceinline__ uint64_t ft_code_here() {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    uint64_t pc;
    __asm__ volatile("s_getpc_b64 %0" : "=s"(pc));
    return pc & ~uint64_t{63};
#else
    return 0;
#endif
}

// `bytes` of code from `from` (ft_code_here() at the kernel's start), a line of 64 bytes a thread of `threads`
template <int TAG>
__device__ __forceinline__ void ft_code_warm(uint64_t from, int bytes, int thread, int threads) {
    const uint64_t end = reinterpret_cast<uint64_t>(&ft_code_end<TAG>);
    uint32_t v = 0;
    for (int at = thread * 64; at < bytes && from + at + 64 <= end; at += threads * 64) {
        v |= *reinterpret_cast<const volatile uint32_t*>(from + at);
    }
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    __asm__ volatile("" : : "v"(v));
#endif
}

}  // namespace
