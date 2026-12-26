// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Small Level Zero layer of the five-card DeepSeek-V4.1 engine: one context over N cards, regular command lists that are
// recorded once and replayed, explicit barriers, optional per-launch timestamps.
#pragma once
#include <level_zero/ze_api.h>
#include <level_zero/zes_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace tp5 {

template <class T, class S>
T desc(S t) {      // a zeroed Level Zero structure of type t
    T d{};
    d.stype = t;
    return d;
}
inline void zck(ze_result_t r, const char* what) {
    if (r == ZE_RESULT_SUCCESS) return;
    char b[200];
    std::snprintf(b, sizeof b, "tp5: Level Zero error 0x%x in %s", (unsigned)r, what);
    throw std::runtime_error(b);
}

struct Card {
    ze_device_handle_t dev = nullptr;
    uint32_t ord = 0, copy_ord = 0, bus = 0;
    ze_command_queue_handle_t q = nullptr;
    ze_command_list_handle_t imm = nullptr;
    ze_command_list_handle_t blt = nullptr;     // synchronous immediate list: uploads, small reads
    std::map<std::string, ze_kernel_handle_t> kern;
    uint64_t allocated = 0;
};

// Before the driver starts (the first zeInit of the process). The compute driver reserves 184 MiB a card to save threads in the
// middle of a kernel, for the sake of other programs on the card. These cards run one program, kernels of a few milliseconds:
// switching between two groups of threads is enough, and that takes 2 MiB.
inline void small_preemption_area() {
    setenv("NEOReadDebugKeys", "1", 0);
    setenv("ForcePreemptionMode", "3", 0);
}

class Rt {
public:
    ze_driver_handle_t drv = nullptr;
    ze_context_handle_t ctx = nullptr;
    std::vector<Card> cards;
    double ns_per_tick = 0;
    uint64_t ts_mask = ~0ull;

    explicit Rt(int want) {
        small_preemption_area();
        zck(zeInit(ZE_INIT_FLAG_GPU_ONLY), "zeInit");
        uint32_t n = 1;
        zck(zeDriverGet(&n, &drv), "zeDriverGet");
        auto cd = desc<ze_context_desc_t>(ZE_STRUCTURE_TYPE_CONTEXT_DESC);
        zck(zeContextCreate(drv, &cd, &ctx), "zeContextCreate");
        n = 0;
        zck(zeDeviceGet(drv, &n, nullptr), "zeDeviceGet");
        std::vector<ze_device_handle_t> d(n);
        zck(zeDeviceGet(drv, &n, d.data()), "zeDeviceGet");
        for (auto h : d) {
            auto p = desc<ze_device_properties_t>(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2);
            zck(zeDeviceGetProperties(h, &p), "zeDeviceGetProperties");
            if (p.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) continue;
            auto pci = desc<ze_pci_ext_properties_t>(ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES);
            zck(zeDevicePciGetPropertiesExt(h, &pci), "zeDevicePciGetPropertiesExt");
            Card c;
            c.dev = h;
            c.bus = pci.address.bus;
            ns_per_tick = 1e9 / (double)p.timerResolution;
            ts_mask = p.kernelTimestampValidBits >= 64 ? ~0ull : (1ull << p.kernelTimestampValidBits) - 1;
            cards.push_back(c);
        }
        std::sort(cards.begin(), cards.end(), [](const Card& a, const Card& b) { return a.bus < b.bus; });
        if ((int)cards.size() < want) throw std::runtime_error("tp5: not enough cards");
        cards.resize(want);
        for (auto& c : cards) {
            uint32_t g = 0;
            zck(zeDeviceGetCommandQueueGroupProperties(c.dev, &g, nullptr), "queue groups");
            std::vector<ze_command_queue_group_properties_t> gp(g, desc<ze_command_queue_group_properties_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES));
            zck(zeDeviceGetCommandQueueGroupProperties(c.dev, &g, gp.data()), "queue groups");
            for (uint32_t i = 0; i < g; ++i)
                if (gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) { c.ord = i; break; }
            auto qd = desc<ze_command_queue_desc_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC);
            qd.ordinal = c.ord;
            qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
            zck(zeCommandQueueCreate(ctx, c.dev, &qd, &c.q), "zeCommandQueueCreate");
            qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
            zck(zeCommandListCreateImmediate(ctx, c.dev, &qd, &c.imm), "zeCommandListCreateImmediate");
            for (uint32_t i = 0; i < g; ++i)
                if ((gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) && !(gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) { qd.ordinal = i; break; }
            c.copy_ord = qd.ordinal;
            qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
            zck(zeCommandListCreateImmediate(ctx, c.dev, &qd, &c.blt), "copy queue");
        }
    }

    void load_module(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("tp5: cannot open " + path);
        std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), {});
        for (auto& c : cards) {
            auto md = desc<ze_module_desc_t>(ZE_STRUCTURE_TYPE_MODULE_DESC);
            md.format = ZE_MODULE_FORMAT_NATIVE;
            md.inputSize = b.size();
            md.pInputModule = b.data();
            ze_module_handle_t m;
            zck(zeModuleCreate(ctx, c.dev, &md, &m, nullptr), "zeModuleCreate");
            uint32_t n = 0;
            zck(zeModuleGetKernelNames(m, &n, nullptr), "kernel names");
            std::vector<const char*> names(n);
            zck(zeModuleGetKernelNames(m, &n, names.data()), "kernel names");
            for (auto nm : names) {
                if (!std::strncmp(nm, "Intel_", 6)) continue;
                auto kd = desc<ze_kernel_desc_t>(ZE_STRUCTURE_TYPE_KERNEL_DESC);
                kd.pKernelName = nm;
                ze_kernel_handle_t k;
                zck(zeKernelCreate(m, &kd, &k), nm);
                auto kp = desc<ze_kernel_properties_t>(ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES);
                zck(zeKernelGetProperties(k, &kp), nm);
                if (kp.spillMemSize) std::fprintf(stderr, "tp5: kernel %s spills %u B\n", nm, kp.spillMemSize);
                if (kp.requiredGroupSizeX) zck(zeKernelSetGroupSize(k, kp.requiredGroupSizeX, kp.requiredGroupSizeY, kp.requiredGroupSizeZ), nm);
                zck(zeKernelSetIndirectAccess(k, ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST), nm);
                c.kern[nm] = k;
            }
        }
    }

    // Free memory of a card as the kernel driver counts it (0: unknown).
    uint64_t vram_free(int c) const {
        if (zesInit(0) != ZE_RESULT_SUCCESS) return 0;
        uint32_t n = 1;
        zes_driver_handle_t d;
        if (zesDriverGet(&n, &d) != ZE_RESULT_SUCCESS || !n) return 0;
        n = 0;
        if (zesDeviceGet(d, &n, nullptr) != ZE_RESULT_SUCCESS) return 0;
        std::vector<zes_device_handle_t> v(n);
        if (zesDeviceGet(d, &n, v.data()) != ZE_RESULT_SUCCESS) return 0;
        for (auto h : v) {
            auto p = desc<zes_pci_properties_t>(ZES_STRUCTURE_TYPE_PCI_PROPERTIES);
            if (zesDevicePciGetProperties(h, &p) != ZE_RESULT_SUCCESS || p.address.bus != cards[c].bus) continue;
            uint32_t k = 1;
            zes_mem_handle_t m;
            auto s = desc<zes_mem_state_t>(ZES_STRUCTURE_TYPE_MEM_STATE);
            if (zesDeviceEnumMemoryModules(h, &k, &m) == ZE_RESULT_SUCCESS && k && zesMemoryGetState(m, &s) == ZE_RESULT_SUCCESS) return s.free;
        }
        return 0;
    }
    void* dev(int c, size_t bytes, size_t align = 4096) {
        auto d = desc<ze_device_mem_alloc_desc_t>(ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC);
        auto rl = desc<ze_relaxed_allocation_limits_exp_desc_t>(ZE_STRUCTURE_TYPE_RELAXED_ALLOCATION_LIMITS_EXP_DESC);
        rl.flags = ZE_RELAXED_ALLOCATION_LIMITS_EXP_FLAG_MAX_SIZE;
        d.pNext = &rl;
        void* p = nullptr;
        zck(zeMemAllocDevice(ctx, &d, bytes, align, cards[c].dev, &p), "zeMemAllocDevice");
        zck(zeContextMakeMemoryResident(ctx, cards[c].dev, p, bytes), "resident");
        cards[c].allocated += bytes;
        return p;
    }
    void free_host(void* p) { zck(zeMemFree(ctx, p), "zeMemFree"); }
    void free(int c, void* p, size_t bytes) { zck(zeMemFree(ctx, p), "zeMemFree"); cards[c].allocated -= bytes; }
    // Written by the other cards (uncached stores): resident on all of them, exported as the peer path expects.
    void* mailbox(int c, size_t bytes) {
        void* p = dev(c, bytes, 65536);
        for (size_t o = 0; o < cards.size(); ++o)
            if ((int)o != c) zck(zeContextMakeMemoryResident(ctx, cards[o].dev, p, bytes), "mailbox residency");
        ze_ipc_mem_handle_t h{};
        zck(zeMemGetIpcHandle(ctx, p, &h), "mailbox export");
        return p;
    }
    void* host(size_t bytes) {
        auto d = desc<ze_host_mem_alloc_desc_t>(ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC);
        void* p = nullptr;
        zck(zeMemAllocHost(ctx, &d, bytes, 4096, &p), "zeMemAllocHost");
        for (auto& c : cards) zck(zeContextMakeMemoryResident(ctx, c.dev, p, bytes), "host residency");
        std::memset(p, 0, bytes);
        return p;
    }
    void put(int c, void* dst, const void* src, size_t n) { zck(zeCommandListAppendMemoryCopy(cards[c].imm, dst, src, n, nullptr, 0, nullptr), "upload"); }
    // the copy engine, beside running kernels
    void send(int c, void* dst, const void* src, size_t n) { zck(zeCommandListAppendMemoryCopy(cards[c].blt, dst, src, n, nullptr, 0, nullptr), "send"); }
    void sent(int c) { zck(zeCommandListHostSynchronize(cards[c].blt, 20000000000ull), "sent"); }
    // Events that any card's queue may signal or wait for.
    std::vector<ze_event_handle_t> shared_events(int n, bool timed) {
        auto pd = desc<ze_event_pool_desc_t>(ZE_STRUCTURE_TYPE_EVENT_POOL_DESC);
        pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
        if (timed) pd.flags |= ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP;
        pd.count = (uint32_t)n;
        std::vector<ze_device_handle_t> dev;
        for (auto& c : cards) dev.push_back(c.dev);
        ze_event_pool_handle_t pool;
        zck(zeEventPoolCreate(ctx, &pd, (uint32_t)dev.size(), dev.data(), &pool), "event pool of all cards");
        std::vector<ze_event_handle_t> e(n);
        for (int i = 0; i < n; ++i) {
            auto ed = desc<ze_event_desc_t>(ZE_STRUCTURE_TYPE_EVENT_DESC);
            ed.index = (uint32_t)i;
            ed.signal = ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;      // out of the card's caches: other cards and copy engines read it
            zck(zeEventCreate(pool, &ed, &e[i]), "shared event");
        }
        return e;
    }
    ze_command_list_handle_t copy_list(int c) {      // one more queue on the card's copy engine
        auto qd = desc<ze_command_queue_desc_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC);
        qd.ordinal = cards[c].copy_ord;
        qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        ze_command_list_handle_t l;
        zck(zeCommandListCreateImmediate(ctx, cards[c].dev, &qd, &l), "copy queue");
        return l;
    }
    ze_event_handle_t flag(int c) {      // a host-visible event
        auto pd = desc<ze_event_pool_desc_t>(ZE_STRUCTURE_TYPE_EVENT_POOL_DESC);
        pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
        pd.count = 1;
        ze_event_pool_handle_t pool;
        zck(zeEventPoolCreate(ctx, &pd, 1, &cards[c].dev, &pool), "flag pool");
        auto ed = desc<ze_event_desc_t>(ZE_STRUCTURE_TYPE_EVENT_DESC);
        ed.signal = ed.wait = ZE_EVENT_SCOPE_FLAG_HOST;
        ze_event_handle_t e;
        zck(zeEventCreate(pool, &ed, &e), "flag");
        return e;
    }
    void get(int c, void* dst, const void* src, size_t n) { put(c, dst, src, n); }
    void fill(int c, void* dst, uint32_t v, size_t n) { zck(zeCommandListAppendMemoryFill(cards[c].imm, dst, &v, 4, n, nullptr, 0, nullptr), "fill"); }
};

// One recorded, replayable command list on one card; or (live) an immediate list whose launches start at once.
class Rec {
public:
    Rec(Rt& rt, int card, bool timed = false, bool live = false) : rt_(&rt), c_(card), timed_(timed) {
        if (live) {
            auto qd = desc<ze_command_queue_desc_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC);
            qd.ordinal = rt.cards[card].ord;
            qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
            zck(zeCommandListCreateImmediate(rt.ctx, rt.cards[card].dev, &qd, &cl_), "zeCommandListCreateImmediate");
            return;
        }
        auto d = desc<ze_command_list_desc_t>(ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC);
        d.commandQueueGroupOrdinal = rt.cards[card].ord;
        zck(zeCommandListCreate(rt.ctx, rt.cards[card].dev, &d, &cl_), "zeCommandListCreate");
        auto fd = desc<ze_fence_desc_t>(ZE_STRUCTURE_TYPE_FENCE_DESC);
        zck(zeFenceCreate(rt.cards[card].q, &fd, &fence_), "zeFenceCreate");
    }
    template <class... A>
    void run(const char* name, uint32_t gx, uint32_t gy, uint32_t gz, const A&... a) {
        auto it = rt_->cards[c_].kern.find(name);
        if (it == rt_->cards[c_].kern.end()) throw std::runtime_error(std::string("tp5: no kernel ") + name);
        ze_kernel_handle_t k = it->second;
        uint32_t i = 0;
        (arg(k, i, a, name), ...);
        ze_group_count_t g{gx, gy, gz};
        ze_event_handle_t ev = std::exchange(done_, nullptr);
        if (timed_) {
            if (ev) ev_.push_back(ev), names_.push_back(name), lent_.push_back(true);
            else ev = event(name);
        }
        zck(zeCommandListAppendLaunchKernel(cl_, k, &g, ev, 0, nullptr), name);
        ++launches;
    }
    void group(const char* name, uint32_t local) {      // for kernels without a fixed work-group size
        zck(zeKernelSetGroupSize(rt_->cards[c_].kern.at(name), local, 1, 1), name);
    }
    void done_with(ze_event_handle_t e) { done_ = e; }      // the next launch signals e when it is through
    void await(const std::vector<ze_event_handle_t>& e) { zck(zeCommandListAppendWaitOnEvents(cl_, (uint32_t)e.size(), const_cast<ze_event_handle_t*>(e.data())), "await"); }
    void drain() { zck(zeCommandListHostSynchronize(cl_, 20000000000ull), "drain"); }      // live lists only
    void signal(ze_event_handle_t e) { zck(zeCommandListAppendSignalEvent(cl_, e), "signal"); }
    void barrier() { zck(zeCommandListAppendBarrier(cl_, nullptr, 0, nullptr), "barrier"); }
    void copy(void* d, const void* s, size_t n, ze_event_handle_t done) { zck(zeCommandListAppendMemoryCopy(cl_, d, s, n, done, 0, nullptr), "copy"); }
    void copy(void* d, const void* s, size_t n) { zck(zeCommandListAppendMemoryCopy(cl_, d, s, n, nullptr, 0, nullptr), "copy"); }
    void close() { zck(zeCommandListClose(cl_), "close"); }
    void submit() { zck(zeCommandQueueExecuteCommandLists(rt_->cards[c_].q, 1, &cl_, fence_), "execute"); }
    void wait(uint64_t ns = 20000000000ull) {
        ze_result_t r = zeFenceHostSynchronize(fence_, 0);
        for (uint64_t spin = 0; r == ZE_RESULT_NOT_READY && spin < 4000000; ++spin) r = zeFenceHostSynchronize(fence_, 0);
        if (r == ZE_RESULT_NOT_READY) r = zeFenceHostSynchronize(fence_, ns);
        zck(r, "wait");
        zck(zeFenceReset(fence_), "fence reset");
    }
    struct Span { std::string name; double t0, t1; };
    std::vector<Span> spans(bool forget = false) {      // microseconds from the first launch
        std::vector<Span> out;
        read_times(forget);
        const uint64_t base = times_.empty() ? 0 : times_[0].t0;
        auto us = [&](uint64_t t) { return (double)((t - base) & rt_->ts_mask) * rt_->ns_per_tick * 1e-3; };
        for (const auto& t : times_) out.push_back({t.name, us(t.t0), us(t.t1)});
        times_.clear();
        return out;
    }
    // Times of the launches so far (all complete). forget: those events are not used again; borrowed ones are their owner's to reset.
    void read_times(bool forget) {
        for (size_t i = 0; i < ev_.size(); ++i) {
            ze_kernel_timestamp_result_t t{};
            zck(zeEventQueryKernelTimestamp(ev_[i], &t), "timestamp");
            times_.push_back({names_[i], t.global.kernelStart, t.global.kernelEnd});
            if (lent_[i]) continue;
            zck(zeEventHostReset(ev_[i]), "event reset");
            if (forget) zeEventDestroy(ev_[i]);
        }
        if (forget) ev_.clear(), names_.clear(), lent_.clear(), own_ = 0;      // (the pools stay: tests only)
    }
    int launches = 0;
    ze_command_list_handle_t list() const { return cl_; }

private:
    template <class T>
    void arg(ze_kernel_handle_t k, uint32_t& i, const T& v, const char* name) {
        static_assert(std::is_trivially_copyable_v<T>);
        zck(zeKernelSetArgumentValue(k, i, sizeof(T), &v), (std::string(name) + " argument " + std::to_string(i)).c_str());
        ++i;
    }
    ze_event_handle_t event(const char* name) {
        const size_t i = own_++;
        if (i % 1024 == 0) {
            auto pd = desc<ze_event_pool_desc_t>(ZE_STRUCTURE_TYPE_EVENT_POOL_DESC);
            pd.flags = ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP | ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
            pd.count = 1024;
            zck(zeEventPoolCreate(rt_->ctx, &pd, 1, &rt_->cards[c_].dev, &pool_), "event pool");
        }
        auto ed = desc<ze_event_desc_t>(ZE_STRUCTURE_TYPE_EVENT_DESC);
        ed.index = (uint32_t)(i % 1024);
        ze_event_handle_t e;
        zck(zeEventCreate(pool_, &ed, &e), "event");
        ev_.push_back(e);
        names_.push_back(name), lent_.push_back(false);
        return e;
    }
    Rt* rt_;
    int c_;
    bool timed_;
    ze_command_list_handle_t cl_ = nullptr;
    ze_fence_handle_t fence_ = nullptr;
    ze_event_pool_handle_t pool_ = nullptr;
    std::vector<ze_event_handle_t> ev_;
    std::vector<std::string> names_;
    std::vector<bool> lent_;                 // the event belongs to somebody else
    struct Ticks { std::string name; uint64_t t0, t1; };
    std::vector<Ticks> times_;
    ze_event_handle_t done_ = nullptr;
    size_t own_ = 0;
};

}  // namespace tp5
