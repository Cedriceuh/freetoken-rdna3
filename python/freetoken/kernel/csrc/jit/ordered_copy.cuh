#pragma once

#include <freetoken/tensor.h>
#include <freetoken/utils.cuh>
#include <freetoken/utils.h>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <dlfcn.h>
#include <hsa/amd_hsa_signal.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <sys/prctl.h>
#include <time.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// Copies between host memory and VRAM on a copy engine the caller names (kernel/ordered_copy.py). HIP binds a stream to
// one of the two engines each time it goes from idle to busy, and its batch call takes both: a prefill's all-reduce then
// waits behind a whole layer of experts (15-30 ms). Every copy is queued on the caller's thread, in program order, with
// a dependency on a signal a kernel of the caller's stream clears: nothing is submitted later from another thread, whose
// copy could land behind one that waits for it. A host thread only reports: it raises a flag, in order, as copies end.
namespace {

struct CopyApi {
    decltype(&hsa_init) init;
    decltype(&hsa_iterate_agents) iterate_agents;
    decltype(&hsa_agent_get_info) agent_get_info;
    decltype(&hsa_amd_signal_create) signal_create;
    decltype(&hsa_signal_destroy) signal_destroy;
    decltype(&hsa_signal_store_screlease) signal_store;
    decltype(&hsa_signal_load_scacquire) signal_load;
    decltype(&hsa_amd_memory_async_copy_on_engine) copy_on;
    decltype(&hsa_amd_memory_copy_engine_status) engine_status;

    CopyApi() {
        void* lib = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);  // the one HIP runs on
        if (lib == nullptr) throw std::runtime_error("ordered copy: libhsa-runtime64.so.1 is not loaded");
        auto get = [&](auto& f, const char* name) {
            f = reinterpret_cast<std::decay_t<decltype(f)>>(dlsym(lib, name));
            if (f == nullptr) throw std::runtime_error(std::string("ordered copy: no ") + name);
        };
        get(init, "hsa_init");
        get(iterate_agents, "hsa_iterate_agents");
        get(agent_get_info, "hsa_agent_get_info");
        get(signal_create, "hsa_amd_signal_create");
        get(signal_destroy, "hsa_signal_destroy");
        get(signal_store, "hsa_signal_store_screlease");
        get(signal_load, "hsa_signal_load_scacquire");
        get(copy_on, "hsa_amd_memory_async_copy_on_engine");
        get(engine_status, "hsa_amd_memory_copy_engine_status");
        if (init() != HSA_STATUS_SUCCESS) throw std::runtime_error("ordered copy: hsa_init failed");
    }
};

// A stream waits for a flag in host memory with one sleeping wave: a pending hipStreamWaitValue64, on any queue, made a
// kernel of few long waves on another queue (the GDP recurrence) 2.7 times slower on the 7900 XTX and XT.
__device__ __forceinline__ void await_flag(const uint64_t* flag, uint64_t value) {
    const int64_t t0 = static_cast<int64_t>(wall_clock64());
    while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < value) {
        __builtin_amdgcn_s_sleep(1);
        if (static_cast<int64_t>(wall_clock64()) - t0 > 30000000000ll) __builtin_trap();  // 300 s: the other side is gone
    }
}

__global__ void copy_go_kernel(int64_t* go, const uint64_t* flag, uint64_t value) {
    if (flag != nullptr) await_flag(flag, value);
    __hip_atomic_store(go, int64_t{0}, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void copy_wait_kernel(const uint64_t* a, uint64_t va, const uint64_t* b, uint64_t vb) {
    await_flag(a, va);
    if (b != nullptr) await_flag(b, vb);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

struct CopyQueue {
    static constexpr int kSignals = 4096;  // more than the copies the host runs ahead of the GPU
    CopyApi hsa;
    hsa_agent_t gpu{0}, cpu{0};
    uint32_t want_bdf = 0;
    uint64_t* flag = nullptr;
    struct Report {
        hsa_signal_t signal;
        uint64_t value;
        uint64_t* flag;
    };
    std::vector<hsa_signal_t> go, done;
    int64_t next_go = 0, next_done = 0;
    std::atomic<int64_t> reported{0};  // `done` signals the report thread has seen end, in the order they were taken
    std::mutex mutex;
    std::condition_variable wake;
    std::deque<Report> reports;
    std::atomic<bool> stop{false};
    std::thread thread;
    // copies held back until the other rank's flag says their bytes are there
    std::mutex held_mutex;
    std::condition_variable held_wake;
    std::deque<Report> held;
    std::thread held_thread;
    // this queue's messages, for the queue whose copies make way for them: one is under way from its go until `read` >= last.
    // The pause cannot lock the two ranks: the one that has not reached a message has none under way, so its copies go on
    struct Message {
        hsa_signal_t go;
        const uint64_t* read;
        uint64_t last;
    };
    hsa_signal_t last_go{0};
    std::mutex messages_mutex;
    std::deque<Message> messages;
    // copies in small groups, each held back until the one before has almost ended and no message of `beside` is under way
    struct Group {
        hsa_signal_t gate, batch;
        hsa_signal_value_t left;  // the batch's copies still to end when this group may go
        CopyQueue* beside;
    };
    std::mutex groups_mutex;
    std::condition_variable groups_wake;
    std::deque<Group> groups;
    std::thread groups_thread;

    static hsa_status_t pick(hsa_agent_t agent, void* self_) {
        auto* self = static_cast<CopyQueue*>(self_);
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

    static void nap() {
        timespec t{0, 4000};
        nanosleep(&t, nullptr);
    }

    // the next signal of a ring, once the copies that used it last have ended
    hsa_signal_t take(std::vector<hsa_signal_t>& ring, int64_t& next, hsa_signal_value_t value) {
        hsa_signal_t s = ring[next++ % kSignals];
        while (hsa.signal_load(s) > 0) nap();
        hsa.signal_store(s, value);
        return s;
    }

    // The next signal of `done`, once its last end is reported too: armed again before the report thread has read it, that
    // thread would wait for the new copy, which can depend on a flag it has not raised yet
    hsa_signal_t take_done(hsa_signal_value_t value) {
        while (reported.load(std::memory_order_acquire) <= next_done - kSignals) nap();
        return take(done, next_done, value);
    }

    void loop() {
        prctl(PR_SET_NAME, "copy-report");
        prctl(PR_SET_TIMERSLACK, 1000);
        while (true) {
            Report r;
            {
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait(lock, [&] { return stop.load() || !reports.empty(); });
                if (stop) return;
                r = reports.front();
                reports.pop_front();
            }
            hsa_signal_value_t left;
            for (int spins = 0; (left = hsa.signal_load(r.signal)) > 0; ++spins) {
                if (stop.load(std::memory_order_relaxed)) return;
                if (spins < 200) __builtin_ia32_pause();
                else nap();
            }
            if (left < 0) {
                std::fprintf(stderr, "ordered copy: a copy failed\n");
                std::abort();  // a stream waits for the flag: nothing after it may run on missing bytes
            }
            __atomic_store_n(r.flag, r.value, __ATOMIC_RELEASE);
            reported.fetch_add(1, std::memory_order_release);
        }
    }

    void release_loop() {
        prctl(PR_SET_NAME, "copy-release");
        prctl(PR_SET_TIMERSLACK, 1000);
        while (true) {
            Report r;
            {
                std::unique_lock<std::mutex> lock(held_mutex);
                held_wake.wait(lock, [&] { return stop.load() || !held.empty(); });
                if (stop) return;
                r = held.front();
                held.pop_front();
            }
            for (int spins = 0; __atomic_load_n(r.flag, __ATOMIC_ACQUIRE) < r.value; ++spins) {
                if (stop.load(std::memory_order_relaxed)) return;
                if (spins < 200) __builtin_ia32_pause();
                else nap();
            }
            hsa.signal_store(r.signal, 0);
        }
    }

    bool under_way() {
        std::lock_guard<std::mutex> lock(messages_mutex);
        while (!messages.empty() && __atomic_load_n(messages.front().read, __ATOMIC_ACQUIRE) >= messages.front().last) messages.pop_front();
        if (messages.empty()) return false;
        return hsa.signal_load(messages.front().go) <= 0;
    }

    void group_loop() {
        prctl(PR_SET_NAME, "copy-groups");
        prctl(PR_SET_TIMERSLACK, 1000);
        while (true) {
            Group g;
            {
                std::unique_lock<std::mutex> lock(groups_mutex);
                groups_wake.wait(lock, [&] { return stop.load() || !groups.empty(); });
                if (stop) return;
                g = groups.front();
                groups.pop_front();
            }
            while (hsa.signal_load(g.batch) > g.left || g.beside->under_way()) {
                if (stop.load(std::memory_order_relaxed)) return;
                nap();
            }
            hsa.signal_store(g.gate, 0);
        }
    }
};

struct OrderedCopy {
    // flag: host address of the uint64 the reports go to
    static int64_t create(int64_t flag) {
        auto* q = new CopyQueue;
        q->flag = reinterpret_cast<uint64_t*>(flag);
        int device = 0, bus = 0, dev = 0;
        hipGetDevice(&device);
        hipDeviceGetAttribute(&bus, hipDeviceAttributePciBusId, device);
        hipDeviceGetAttribute(&dev, hipDeviceAttributePciDeviceId, device);
        q->want_bdf = static_cast<uint32_t>((bus << 8) | (dev << 3));
        q->hsa.iterate_agents(CopyQueue::pick, q);
        if (q->gpu.handle == 0 || q->cpu.handle == 0) throw std::runtime_error("ordered copy: no HSA agent for this GPU");
        for (auto* ring : {&q->go, &q->done}) {
            ring->resize(CopyQueue::kSignals);
            for (auto& s : *ring)
                if (q->hsa.signal_create(0, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &s) != HSA_STATUS_SUCCESS)
                    throw std::runtime_error("ordered copy: hsa_amd_signal_create failed");
        }
        q->thread = std::thread([q] { q->loop(); });
        q->held_thread = std::thread([q] { q->release_loop(); });
        q->groups_thread = std::thread([q] { q->group_loop(); });
        return reinterpret_cast<int64_t>(q);
    }

    // Queue the copies (host int64 tables) behind the current stream's work, and until the uint64 at `after` (a device
    // address, 0: none) reaches `after_value`, on copy engine `engine` (a mask bit). The flag takes the value `first` once all
    // have ended (each = 0), or `first`, `first` + 1, ... as each does (each = 1). `anchor`: any tensor of the GPU.
    // `beside` (each = 0): a queue whose announced messages go first, the copies pause while one is under way; 0: none
    static void copy(int64_t handle, tvm::ffi::TensorView anchor, tvm::ffi::TensorView dst, tvm::ffi::TensorView src,
                     tvm::ffi::TensorView sizes, int64_t to_host, int64_t first, int64_t each,
                     int64_t after, int64_t after_value, int64_t engine, int64_t beside) {
        using namespace host;
        constexpr int64_t kPiece = 4 << 20, kGroup = 2, kEarly = 2;  // pieces a group; still to end when the next group goes
        auto* q = reinterpret_cast<CopyQueue*>(handle);
        const int64_t copies = sizes.shape()[0];
        RuntimeCheck(copies > 0 && dst.shape()[0] == copies && src.shape()[0] == copies, "ordered copy: tables of one length");
        const auto *d = static_cast<const int64_t*>(dst.data_ptr()), *s = static_cast<const int64_t*>(src.data_ptr()),
                   *b = static_cast<const int64_t*>(sizes.data_ptr());
        struct Piece {
            int64_t dst, src, size;
        };
        std::vector<Piece> pieces;
        for (int64_t i = 0; i < copies; ++i)
            for (int64_t off = 0, step = beside != 0 ? kPiece : b[i]; off < b[i]; off += step)
                pieces.push_back({d[i] + off, s[i] + off, b[i] - off < step ? b[i] - off : step});
        const int64_t n = static_cast<int64_t>(pieces.size());
        RuntimeCheck(n > 0 && (each == 0 || n == copies), "ordered copy: an empty copy");
        RuntimeCheck(n < CopyQueue::kSignals / 2, "ordered copy: too many copies in one call");
        hsa_signal_t go = q->last_go = q->take(q->go, q->next_go, 1);
        auto launch = LaunchKernel(1, 1, anchor.device());
        launch(copy_go_kernel, const_cast<int64_t*>(reinterpret_cast<const volatile int64_t*>(
                                   &reinterpret_cast<amd_signal_t*>(go.handle)->value)),
               reinterpret_cast<const uint64_t*>(after), static_cast<uint64_t>(after_value));
        std::vector<CopyQueue::Report> reports;
        std::vector<CopyQueue::Group> groups;
        hsa_signal_t done{0}, deps[2] = {go, go};
        for (int64_t i = 0; i < n; ++i) {
            if (each || i == 0) {
                done = q->take_done(each ? 1 : n);
                reports.push_back({done, static_cast<uint64_t>(first + i), q->flag});
            }
            if (beside != 0 && i % kGroup == 0) {
                deps[1] = q->take(q->go, q->next_go, 1);
                groups.push_back({deps[1], done, i > kEarly ? n - i + kEarly : n, reinterpret_cast<CopyQueue*>(beside)});
            }
            const auto err = q->hsa.copy_on(reinterpret_cast<void*>(pieces[i].dst), to_host ? q->cpu : q->gpu,
                                            reinterpret_cast<const void*>(pieces[i].src), to_host ? q->gpu : q->cpu,
                                            static_cast<size_t>(pieces[i].size), beside != 0 ? 2 : 1, deps, done,
                                            static_cast<hsa_amd_sdma_engine_id_t>(engine), false);
            RuntimeCheck(err == HSA_STATUS_SUCCESS, "ordered copy: hsa_amd_memory_async_copy_on_engine failed");
        }
        {
            std::lock_guard<std::mutex> lock(q->mutex);
            for (const auto& r : reports) q->reports.push_back(r);
        }
        q->wake.notify_one();
        if (groups.empty()) return;
        {
            std::lock_guard<std::mutex> lock(q->groups_mutex);
            for (const auto& g : groups) q->groups.push_back(g);
        }
        q->groups_wake.notify_one();
    }

    // The copies queued last belong to a message whose other half is all there when the host flag `read` reaches `last`
    static void announce(int64_t handle, int64_t read, int64_t last) {
        auto* q = reinterpret_cast<CopyQueue*>(handle);
        std::lock_guard<std::mutex> lock(q->messages_mutex);
        while (!q->messages.empty() && __atomic_load_n(q->messages.front().read, __ATOMIC_ACQUIRE) >= q->messages.front().last) q->messages.pop_front();
        q->messages.push_back({q->last_go, reinterpret_cast<const uint64_t*>(read), static_cast<uint64_t>(last)});
    }

    // Both ways of a two-rank message on one engine (or the way in on `engine_in`, if it is not 0), piece by piece: `out` (VRAM) to `mine` (host), and `theirs` (host)
    // to `into` (VRAM) once the host flag `ready` counts the other rank's piece; no kernel reads the bus, so the running
    // one keeps its waves. The pieces sent are counted in this queue's flag, the pieces read in the host flag `read`, both
    // from `base` on. Everything waits for the current stream's work, and for `after` as in copy()
    static void swap(int64_t handle, tvm::ffi::TensorView anchor, int64_t mine, int64_t out, int64_t into, int64_t theirs,
                     int64_t bytes_out, int64_t bytes_in, int64_t piece, int64_t base, int64_t ready, int64_t read, int64_t after,
                     int64_t engine, int64_t engine_in) {
        using namespace host;
        auto* q = reinterpret_cast<CopyQueue*>(handle);
        const int64_t n = ((bytes_out > bytes_in ? bytes_out : bytes_in) + piece - 1) / piece;
        RuntimeCheck(n > 0 && 2 * n < CopyQueue::kSignals, "ordered copy: an empty message, or too many pieces");
        hsa_signal_t go = q->last_go = q->take(q->go, q->next_go, 1);
        auto launch = LaunchKernel(1, 1, anchor.device());
        launch(copy_go_kernel, const_cast<int64_t*>(reinterpret_cast<const volatile int64_t*>(
                                   &reinterpret_cast<amd_signal_t*>(go.handle)->value)),
               reinterpret_cast<const uint64_t*>(after), static_cast<uint64_t>(base));
        std::vector<CopyQueue::Report> reports, held;
        auto queue = [&](int64_t i, bool sends) {
            // both ranks count the longer message's pieces: past the shorter one's end, its first bytes again
            const int64_t bytes = sends ? bytes_out : bytes_in, off = i * piece < bytes ? i * piece : 0;
            const size_t size = i * piece >= bytes ? 16 : static_cast<size_t>(bytes - off < piece ? bytes - off : piece);
            hsa_signal_t deps[2] = {go, go};
            hsa_signal_t done = q->take_done(1);
            const uint64_t count = static_cast<uint64_t>(base + i + 1);
            if (!sends) {
                deps[1] = q->take(q->go, q->next_go, 1);
                held.push_back({deps[1], count, reinterpret_cast<uint64_t*>(ready)});
            }
            reports.push_back({done, count, sends ? q->flag : reinterpret_cast<uint64_t*>(read)});
            const auto err = q->hsa.copy_on(reinterpret_cast<void*>((sends ? mine : into) + off), sends ? q->cpu : q->gpu,
                                            reinterpret_cast<const void*>((sends ? out : theirs) + off), sends ? q->gpu : q->cpu,
                                            size, sends ? 1 : 2, deps, done,
                                            static_cast<hsa_amd_sdma_engine_id_t>(sends || engine_in == 0 ? engine : engine_in), false);
            RuntimeCheck(err == HSA_STATUS_SUCCESS, "ordered copy: hsa_amd_memory_async_copy_on_engine failed");
        };
        // a piece comes in behind the next one out: its wait on the other rank is over by then
        for (int64_t i = 0; i < n; ++i) {
            queue(i, true);
            if (i > 0) queue(i - 1, false);
        }
        queue(n - 1, false);
        {
            std::lock_guard<std::mutex> lock(q->held_mutex);
            for (const auto& r : held) q->held.push_back(r);
        }
        q->held_wake.notify_one();
        {
            std::lock_guard<std::mutex> lock(q->mutex);
            for (const auto& r : reports) q->reports.push_back(r);
        }
        q->wake.notify_one();
    }

    // mask of the copy engines with something queued, among the first two
    static int64_t busy(int64_t handle) {
        auto* q = reinterpret_cast<CopyQueue*>(handle);
        uint32_t free = 0;
        const auto err = q->hsa.engine_status(q->cpu, q->gpu, &free);
        if (err != HSA_STATUS_SUCCESS && err != HSA_STATUS_ERROR_OUT_OF_RESOURCES) return 0;
        return ~free & 3u;
    }

    // the current stream waits until the uint64 at device address `a` reaches `va` (and `b` `vb`; b = 0: none)
    static void wait(tvm::ffi::TensorView anchor, int64_t a, int64_t va, int64_t b, int64_t vb) {
        auto launch = host::LaunchKernel(1, 1, anchor.device());
        launch(copy_wait_kernel, reinterpret_cast<const uint64_t*>(a), static_cast<uint64_t>(va),
               reinterpret_cast<const uint64_t*>(b), static_cast<uint64_t>(vb));
    }

    static void destroy(int64_t handle) {
        auto* q = reinterpret_cast<CopyQueue*>(handle);
        {
            std::lock_guard<std::mutex> lock(q->mutex);
            q->stop = true;
        }
        q->wake.notify_one();
        {
            std::lock_guard<std::mutex> lock(q->held_mutex);
        }
        q->held_wake.notify_one();
        {
            std::lock_guard<std::mutex> lock(q->groups_mutex);
        }
        q->groups_wake.notify_one();
        if (q->groups_thread.joinable()) q->groups_thread.join();
        if (q->thread.joinable()) q->thread.join();
        if (q->held_thread.joinable()) q->held_thread.join();
        for (auto* ring : {&q->go, &q->done})
            for (auto& s : *ring) q->hsa.signal_destroy(s);
        delete q;
    }
};

}  // namespace
