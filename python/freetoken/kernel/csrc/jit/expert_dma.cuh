#pragma once

#include <freetoken/tensor.h>
#include <freetoken/utils.cuh>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <dlfcn.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <sys/prctl.h>
#include <time.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

// A decode step's missing expert rows copied by the GPU's copy engine while its shaders compute (kernel/expert_dma.py).
// A program of an earlier launch writes the cache's copy plan into a mailbox in host memory and raises its sequence
// number; a host thread hands the rows to the copy engine (hsa_amd_memory_async_copy) and raises `done` once they are
// in VRAM; a program of the last launch before the experts waits for it. A step without a miss touches neither.
namespace {

constexpr int kDmaRows = 512;
constexpr int kDmaBanks = 4;
constexpr int kDmaSignals = 64;

struct DmaMail {
    alignas(64) uint64_t seq;   // GPU -> host
    alignas(64) uint64_t done;  // host -> GPU
    uint64_t arrived;           // host -> GPU: the rows in VRAM since the start, in the order they were asked for
    alignas(64) int32_t num;
    int32_t layer;
    int32_t slot[kDmaRows];
    int32_t row[kDmaRows];
};

// the launch's program that rings: every thread stores its rows, then the first raises the sequence number
__device__ __forceinline__ void dma_publish(DmaMail* mail, uint64_t* counter, const int32_t* slot, const int32_t* row,
                                            const int64_t* num, int layer) {
    const int n = static_cast<int>(*num);
    if (n <= 0) return;
    for (int i = threadIdx.x; i < n && i < kDmaRows; i += blockDim.x) {
        mail->slot[i] = slot[i];
        mail->row[i] = row[i];
    }
    if (threadIdx.x == 0) {
        mail->num = n;
        mail->layer = layer;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t seq = *counter + 1;
        counter[0] = seq;
        counter[1] += n < kDmaRows ? n : kDmaRows;
        __hip_atomic_store(&mail->seq, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__device__ __forceinline__ void dma_wait(DmaMail* mail, const uint64_t* counter, const int64_t* num) {
    if (threadIdx.x != 0 || *num <= 0) return;
    const uint64_t seq = *counter;
    const int64_t t0 = static_cast<int64_t>(wall_clock64());
    while (__hip_atomic_load(&mail->done, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
        __builtin_amdgcn_s_sleep(1);
        if (static_cast<int64_t>(wall_clock64()) - t0 > 3000000000ll) __builtin_trap();  // 30 s: the host thread is gone
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

__global__ void dma_publish_kernel(DmaMail* mail, uint64_t* counter, const int32_t* slot, const int32_t* row,
                                   const int64_t* num, int layer) {
    dma_publish(mail, counter, slot, row, num, layer);
}

__global__ void dma_wait_kernel(DmaMail* mail, const uint64_t* counter, const int64_t* num) { dma_wait(mail, counter, num); }

struct HsaApi {
    decltype(&hsa_init) init;
    decltype(&hsa_iterate_agents) iterate_agents;
    decltype(&hsa_agent_get_info) agent_get_info;
    decltype(&hsa_signal_create) signal_create;
    decltype(&hsa_signal_store_relaxed) signal_store;
    decltype(&hsa_signal_load_scacquire) signal_load;
    decltype(&hsa_amd_memory_async_copy) copy;
    decltype(&hsa_amd_memory_async_copy_on_engine) copy_on;
    decltype(&hsa_amd_memory_copy_engine_status) engine_status;

    HsaApi() {
        void* lib = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);  // the one HIP runs on
        if (lib == nullptr) throw std::runtime_error("expert DMA: libhsa-runtime64.so.1 is not loaded");
        auto get = [&](auto& f, const char* name) {
            f = reinterpret_cast<std::decay_t<decltype(f)>>(dlsym(lib, name));
            if (f == nullptr) throw std::runtime_error(std::string("expert DMA: no ") + name);
        };
        get(init, "hsa_init");
        get(iterate_agents, "hsa_iterate_agents");
        get(agent_get_info, "hsa_agent_get_info");
        get(signal_create, "hsa_signal_create");
        get(signal_store, "hsa_signal_store_relaxed");
        get(signal_load, "hsa_signal_load_scacquire");
        get(copy, "hsa_amd_memory_async_copy");
        get(copy_on, "hsa_amd_memory_async_copy_on_engine");
        get(engine_status, "hsa_amd_memory_copy_engine_status");
        if (init() != HSA_STATUS_SUCCESS) throw std::runtime_error("expert DMA: hsa_init failed");
    }
};

struct DmaEngine {
    HsaApi hsa;
    hsa_agent_t gpu{0}, cpu{0};
    hsa_signal_t signals[kDmaSignals] = {};  // one a row, the last one for all the rows past it
    DmaMail* mail = nullptr;
    std::vector<int64_t> src, dst, bytes;  // [layers x banks]: host bank, slot pool and row size of each layer
    std::atomic<bool> stop{false}, failed{false};
    std::atomic<int64_t> copies{0}, busy_ns{0};
    uint32_t want_bdf = 0;
    int engines = 0;  // copy engines a row's banks alternate between (two: ~24 GB/s instead of ~20; 0: the runtime's choice)
    uint32_t engine[8] = {};
    std::thread thread;

    static hsa_status_t pick(hsa_agent_t agent, void* self_) {
        auto* self = static_cast<DmaEngine*>(self_);
        hsa_device_type_t type;
        self->hsa.agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
        if (type == HSA_DEVICE_TYPE_CPU && self->cpu.handle == 0) self->cpu = agent;
        if (type == HSA_DEVICE_TYPE_GPU) {
            uint32_t bdf = 0;
            self->hsa.agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID), &bdf);
            if (bdf == self->want_bdf) self->gpu = agent;
        }
        return HSA_STATUS_SUCCESS;
    }

    static int64_t now_ns() {
        timespec t;
        clock_gettime(CLOCK_MONOTONIC, &t);
        return t.tv_sec * 1000000000ll + t.tv_nsec;
    }

    void loop() {
        prctl(PR_SET_NAME, "expert-dma");
        prctl(PR_SET_TIMERSLACK, 1000);
        uint64_t last = 0, arrived = 0;
        int64_t active = now_ns();
        for (int spins = 0; !stop.load(std::memory_order_relaxed);) {
            const uint64_t seq = __atomic_load_n(&mail->seq, __ATOMIC_ACQUIRE);
            if (seq == last) {
                __builtin_ia32_pause();
                if (++spins & 255) continue;
                // decoding rings every few hundred us: spin through that, sleep when nothing decodes
                if (now_ns() - active > 20000000) {
                    timespec t{0, 20000};
                    nanosleep(&t, nullptr);
                }
                continue;
            }
            const int64_t t0 = now_ns();
            const int n = mail->num < kDmaRows ? mail->num : kDmaRows, at = mail->layer * kDmaBanks;
            int parts = 0;
            for (int k = 0; k < kDmaBanks; ++k) parts += bytes[at + k] > 0;
            const int rows = n < kDmaSignals ? n : kDmaSignals;  // signals in use
            for (int r = 0; r < rows; ++r)
                hsa.signal_store(signals[r], static_cast<hsa_signal_value_t>(r + 1 < rows ? 1 : n - r) * parts);
            for (int m = 0; m < n; ++m)
                for (int k = 0; k < kDmaBanks; ++k) {
                    const int64_t size = bytes[at + k];
                    if (size == 0) continue;
                    void* to = reinterpret_cast<void*>(dst[at + k] + mail->slot[m] * size);
                    const void* from = reinterpret_cast<const void*>(src[at + k] + mail->row[m] * size);
                    const hsa_signal_t signal = signals[m < rows ? m : rows - 1];
                    const auto err = engines == 0 ? hsa.copy(to, gpu, from, cpu, size, 0, nullptr, signal)
                                                  : hsa.copy_on(to, gpu, from, cpu, size, 0, nullptr, signal,
                                                                static_cast<hsa_amd_sdma_engine_id_t>(engine[(m * 2 + k / 2) % engines]), false);
                    if (err != HSA_STATUS_SUCCESS) {
                        std::fprintf(stderr, "expert copies: HSA refused a copy (status 0x%x)\n", static_cast<unsigned>(err));
                        failed = true;  // the GPU's wait traps: a wrong slot must not be read
                        return;
                    }
                }
            for (int r = 0; r < rows; ++r) {
                hsa_signal_value_t left;
                while ((left = hsa.signal_load(signals[r])) > 0) __builtin_ia32_pause();
                if (left < 0) {
                    std::fprintf(stderr, "expert copies: a copy failed\n");
                    failed = true;
                    return;
                }
                arrived += r + 1 < rows ? 1 : n - r;
                __atomic_store_n(&mail->arrived, arrived, __ATOMIC_RELEASE);
            }
            __atomic_store_n(&mail->done, seq, __ATOMIC_RELEASE);
            last = seq;
            active = now_ns();
            copies += n;
            busy_ns += active - t0;
        }
    }
};

struct ExpertDma {
    // tables: [layers x 4] int64 each, on the host. Returns the engine's handle
    static int64_t create(tvm::ffi::TensorView src, tvm::ffi::TensorView dst, tvm::ffi::TensorView bytes) {
        auto* e = new DmaEngine;
        const int64_t n = src.shape()[0];
        auto fill = [&](std::vector<int64_t>& v, tvm::ffi::TensorView t) {
            const auto* p = static_cast<const int64_t*>(t.data_ptr());
            v.assign(p, p + n);
        };
        fill(e->src, src);
        fill(e->dst, dst);
        fill(e->bytes, bytes);
        int device = 0, bus = 0, dev = 0;
        hipGetDevice(&device);
        hipDeviceGetAttribute(&bus, hipDeviceAttributePciBusId, device);
        hipDeviceGetAttribute(&dev, hipDeviceAttributePciDeviceId, device);
        e->want_bdf = static_cast<uint32_t>((bus << 8) | (dev << 3));
        e->hsa.iterate_agents(DmaEngine::pick, e);
        if (e->gpu.handle == 0 || e->cpu.handle == 0) throw std::runtime_error("expert DMA: no HSA agent for this GPU");
        for (auto& signal : e->signals)
            if (e->hsa.signal_create(0, 0, nullptr, &signal) != HSA_STATUS_SUCCESS)
                throw std::runtime_error("expert DMA: hsa_signal_create failed");
        uint32_t mask = 0;
        if (e->hsa.engine_status(e->gpu, e->cpu, &mask) == HSA_STATUS_SUCCESS)
            for (int b = 0; b < 8 && e->engines < 2; ++b)
                if (mask >> b & 1) e->engine[e->engines++] = 1u << b;
        void* p = nullptr;
        if (hipHostMalloc(&p, sizeof(DmaMail), hipHostMallocCoherent | hipHostMallocMapped) != hipSuccess)
            throw std::runtime_error("expert DMA: hipHostMalloc failed");
        std::memset(p, 0, sizeof(DmaMail));
        e->mail = static_cast<DmaMail*>(p);
        e->thread = std::thread([e] { e->loop(); });
        return reinterpret_cast<int64_t>(e);
    }

    static int64_t mailbox(int64_t handle) { return reinterpret_cast<int64_t>(reinterpret_cast<DmaEngine*>(handle)->mail); }
    static int64_t copied(int64_t handle) { return reinterpret_cast<DmaEngine*>(handle)->copies.load(); }
    static int64_t busy_ns(int64_t handle) { return reinterpret_cast<DmaEngine*>(handle)->busy_ns.load(); }
    static bool ok(int64_t handle) { return !reinterpret_cast<DmaEngine*>(handle)->failed.load(); }

    static void destroy(int64_t handle) {
        auto* e = reinterpret_cast<DmaEngine*>(handle);
        e->stop = true;
        if (e->thread.joinable()) e->thread.join();
        hipHostFree(e->mail);
        delete e;
    }

    static void publish(int64_t mail, tvm::ffi::TensorView counter, tvm::ffi::TensorView slot, tvm::ffi::TensorView row,
                        tvm::ffi::TensorView num, int layer) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto N = SymbolicSize{"n"};
        TensorMatcher({N}).with_dtype<int64_t>().with_device<kDLCUDA, kDLROCM>(device).verify(num);
        auto launch = LaunchKernel(1, 64, device.unwrap());
        launch(dma_publish_kernel, reinterpret_cast<DmaMail*>(mail), static_cast<uint64_t*>(counter.data_ptr()),
               static_cast<const int32_t*>(slot.data_ptr()), static_cast<const int32_t*>(row.data_ptr()),
               static_cast<const int64_t*>(num.data_ptr()), layer);
    }

    static void wait(int64_t mail, tvm::ffi::TensorView counter, tvm::ffi::TensorView num) {
        using namespace host;
        auto device = SymbolicDevice{};
        auto N = SymbolicSize{"n"};
        TensorMatcher({N}).with_dtype<int64_t>().with_device<kDLCUDA, kDLROCM>(device).verify(num);
        auto launch = LaunchKernel(1, 1, device.unwrap());
        launch(dma_wait_kernel, reinterpret_cast<DmaMail*>(mail), static_cast<const uint64_t*>(counter.data_ptr()),
               static_cast<const int64_t*>(num.data_ptr()));
    }
};

}  // namespace
