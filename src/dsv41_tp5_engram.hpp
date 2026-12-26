// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Engram rows for the five-card DeepSeek-V4.1 engine. The 256-byte rows stay on the SSD and are read with O_DIRECT, one
// read a row, through one io_uring a worker thread. The scales (8 bytes a row, 3 % of a table) are kept in RAM: they would
// cost as many reads as the rows. A 4-way row cache holds what was read last.
#pragma once

#include "deepseek_v41_engram.hpp"

#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace tp5 {

// A ring of reads into its own 1 KB slots.
class ReadRing {
public:
    static constexpr unsigned kDepth = 128;
    static constexpr size_t kSlot = 1024;
    ReadRing() {
        io_uring_params p{};
        fd_ = (int)::syscall(__NR_io_uring_setup, kDepth, &p);
        if (fd_ < 0) throw std::runtime_error(std::string("Engram: io_uring_setup: ") + std::strerror(errno));
        const size_t sq = p.sq_off.array + p.sq_entries * sizeof(unsigned), cq = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        auto map = [&](size_t n, off_t at) {
            void* m = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, at);
            if (m == MAP_FAILED) throw std::runtime_error("Engram: io_uring mmap");
            maps_.push_back({m, n});
            return (char*)m;
        };
        char *s = map(sq, IORING_OFF_SQ_RING), *c = map(cq, IORING_OFF_CQ_RING);
        sqe_ = (io_uring_sqe*)map(p.sq_entries * sizeof(io_uring_sqe), IORING_OFF_SQES);
        sq_tail_ = (unsigned*)(s + p.sq_off.tail), sq_mask_ = *(unsigned*)(s + p.sq_off.ring_mask), sq_array_ = (unsigned*)(s + p.sq_off.array);
        cq_head_ = (unsigned*)(c + p.cq_off.head), cq_tail_ = (unsigned*)(c + p.cq_off.tail), cq_mask_ = *(unsigned*)(c + p.cq_off.ring_mask);
        cqe_ = (io_uring_cqe*)(c + p.cq_off.cqes);
        buf_ = map_ram(kDepth * kSlot);
    }
    ~ReadRing() {
        for (auto& [m, n] : maps_) ::munmap(m, n);
        if (buf_) ::munmap(buf_, kDepth * kSlot);
        if (fd_ >= 0) ::close(fd_);
    }
    ReadRing(const ReadRing&) = delete;
    static uint8_t* map_ram(size_t n) {
        void* m = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) throw std::bad_alloc();
        ::madvise(m, n, MADV_HUGEPAGE);
        return (uint8_t*)m;
    }
    // Reads bytes [off(i), off(i) + need) for i in [a, b); done(i, bytes) as they arrive, in any order.
    template <class Off, class Done>
    void read(int fd, size_t a, size_t b, size_t need, size_t align, const Off& off, const Done& done) {
        unsigned freed[kDepth], nfree = kDepth, tail = *sq_tail_;
        for (unsigned i = 0; i < kDepth; ++i) freed[i] = i;
        size_t next = a, left = b - a;
        std::string bad;
        while (left) {
            unsigned put = 0;
            while (nfree && next < b && bad.empty()) {
                const unsigned slot = freed[--nfree], at = tail & sq_mask_;
                const uint64_t o = off(next), lo = o & ~(uint64_t)(align - 1);
                io_uring_sqe& q = sqe_[at];
                std::memset(&q, 0, sizeof(q));
                q.opcode = IORING_OP_READ, q.fd = fd, q.off = lo, q.addr = (uint64_t)(buf_ + slot * kSlot);
                q.len = (uint32_t)((o - lo + need + align - 1) & ~(align - 1)), q.user_data = slot;
                item_[slot] = next, skew_[slot] = (uint32_t)(o - lo), sq_array_[at] = at;
                ++tail, ++next, ++put;
            }
            __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
            if (!bad.empty() && nfree == kDepth) break;
            const long r = ::syscall(__NR_io_uring_enter, fd_, put, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
            if (r < 0 && errno != EINTR) throw std::runtime_error(std::string("Engram: io_uring_enter: ") + std::strerror(errno));
            if (r >= 0 && (unsigned)r < put) throw std::runtime_error("Engram: io_uring took only a part of the reads");
            unsigned head = *cq_head_;
            for (const unsigned end = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE); head != end; ++head) {
                const io_uring_cqe& c = cqe_[head & cq_mask_];
                const unsigned slot = (unsigned)c.user_data;
                if (c.res < (int)(skew_[slot] + need)) bad = c.res < 0 ? std::strerror(-c.res) : "short read";
                else done(item_[slot], buf_ + slot * kSlot + skew_[slot]);
                freed[nfree++] = slot, --left;
            }
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
        }
        if (!bad.empty()) throw std::runtime_error("Engram: " + bad);
    }

private:
    int fd_ = -1;
    std::vector<std::pair<void*, size_t>> maps_;
    unsigned *sq_tail_, *sq_array_, *cq_head_, *cq_tail_, sq_mask_, cq_mask_;
    io_uring_sqe* sqe_;
    io_uring_cqe* cqe_;
    uint8_t* buf_ = nullptr;
    size_t item_[kDepth];
    uint32_t skew_[kDepth];
};

class EngramReader {
public:
    static constexpr int kRow = xe2::DsEngramStore::kFp8RowBytes, kScale = xe2::DsEngramStore::kScaleBytes, kThreads = 8;
    // `store` has opened and checked the tables (layers li = 0, 1).
    explicit EngramReader(const xe2::DsEngramStore& store) {
        for (int li = 0; li < 2; ++li) {
            const auto& t = store.table(li);
            if (t.fmt != xe2::DsEngramFormat::Fp8 || t.fd_dir < 0) throw std::runtime_error("tp5: the Engram tables must be FP8 files that allow O_DIRECT");
            t_[li] = &t;
        }
        for (int i = 0; i < kThreads; ++i) ring_.push_back(std::make_unique<ReadRing>());
        for (int i = 1; i < kThreads; ++i) pool_.emplace_back([this, i] { work(i); });
        for (int li = 0; li < 2; ++li) load_scales(li);
        rows_ = ReadRing::map_ram(kSets * kWays * (size_t)kRow);
        key_.assign(kSets * kWays, ~0ull), stamp_.assign(kSets * kWays, 0);
    }
    ~EngramReader() {
        { std::lock_guard lk(mu_); stop_ = true; }
        cv_.notify_all();
        for (auto& t : pool_) t.join();
        for (int li = 0; li < 2; ++li) if (scale_[li]) ::munmap(scale_[li], scale_bytes(li));
        if (rows_) ::munmap(rows_, kSets * kWays * (size_t)kRow);
    }
    EngramReader(const EngramReader&) = delete;

    // Rows of layer li into codes [n][256] and scales [n][8]. One caller at a time.
    void fetch(int li, const int64_t* rows, size_t n, uint8_t* codes, uint8_t* scales) {
        const auto& t = *t_[li];
        ++clock_;
        const size_t parts = n < 1024 ? 1 : kThreads;
        std::vector<std::vector<Miss>> miss(parts);
        run(parts, [&](size_t w) {
            for (size_t i = n * w / parts; i < n * (w + 1) / parts; ++i) {
                const int64_t r = rows[i];
                if (r < 0 || r >= t.rows) throw std::runtime_error("Engram: hashed row out of range");
                std::memcpy(scales + i * kScale, scale_[li] + (size_t)r * kScale, kScale);
                const uint64_t k = key(li, r);
                const size_t s = set(k) * kWays;
                int way = 0;
                while (way < kWays && key_[s + way] != k) ++way;
                if (way == kWays) { miss[w].push_back({set(k), r, (uint32_t)i}); continue; }
                __atomic_store_n(&stamp_[s + way], clock_, __ATOMIC_RELAXED);
                std::memcpy(codes + i * kRow, rows_ + (s + way) * kRow, kRow);
            }
        });
        std::vector<Miss> m;
        for (auto& x : miss) m.insert(m.end(), x.begin(), x.end());
        if (m.empty()) return;
        // by cache set: equal rows are neighbours, and no two workers ever fill the same set
        std::sort(m.begin(), m.end(), [](const Miss& a, const Miss& b) { return a.set != b.set ? a.set < b.set : a.row < b.row; });
        std::vector<uint32_t> first;
        for (size_t i = 0; i < m.size(); ++i) if (!i || m[i].row != m[i - 1].row) first.push_back((uint32_t)i);
        const size_t u = first.size(), np = u < 64 ? 1 : kThreads;
        first.push_back((uint32_t)m.size());
        std::vector<size_t> cut(np + 1, 0);
        for (size_t w = 1; w <= np; ++w) {
            size_t c = std::max(cut[w - 1], u * w / np);
            while (c > 0 && c < u && m[first[c]].set == m[first[c] - 1].set) ++c;
            cut[w] = c;
        }
        run(np, [&](size_t w) {
            ring_[w]->read(t.fd_dir, cut[w], cut[w + 1], kRow, t.align_w, [&](size_t i) { return t.w_off + (uint64_t)m[first[i]].row * kRow; },
                [&](size_t i, const uint8_t* b) {
                    for (uint32_t j = first[i]; j < first[i + 1]; ++j) std::memcpy(codes + (size_t)m[j].at * kRow, b, kRow);
                    const size_t s = m[first[i]].set * kWays;
                    int old = 0;
                    for (int k = 1; k < kWays; ++k) if (stamp_[s + k] < stamp_[s + old]) old = k;
                    key_[s + old] = key(li, m[first[i]].row), stamp_[s + old] = clock_;
                    std::memcpy(rows_ + (s + old) * kRow, b, kRow);
                });
        });
        reads += u;
    }
    size_t reads = 0;

private:
    struct Miss { size_t set; int64_t row; uint32_t at; };
    static constexpr int kWays = 4;
    static constexpr size_t kSets = 1u << 18;          // 1 M rows, 256 MB
    static uint64_t key(int li, int64_t r) { return ((uint64_t)li << 40) | (uint64_t)r; }
    static size_t set(uint64_t k) { return (size_t)((k * 0x9E3779B97F4A7C15ull) >> 46); }
    size_t scale_bytes(int li) const { return ((size_t)t_[li]->rows * kScale + 8191) & ~(size_t)4095; }

    void load_scales(int li) {
        const auto& t = *t_[li];
        const size_t bytes = (size_t)t.rows * kScale, step = 8u << 20;
        scale_[li] = ReadRing::map_ram(scale_bytes(li));
        std::atomic<size_t> at{0};
        run(kThreads, [&](size_t) {
            for (size_t a; (a = at.fetch_add(step)) < bytes;)
                for (size_t o = a, e = std::min(a + step, bytes); o < e;) {
                    const ssize_t r = ::pread(t.sfd_buf, scale_[li] + o, e - o, (off_t)(t.s_off + o));
                    if (r <= 0) throw std::runtime_error("tp5: cannot read the Engram scales");
                    o += (size_t)r;
                }
        });
        ::posix_fadvise(t.sfd_buf, (off_t)t.s_off, (off_t)bytes, POSIX_FADV_DONTNEED);
    }
    // f(0) .. f(parts - 1) on the workers and the caller
    void run(size_t parts, const std::function<void(size_t)>& f) {
        if (parts > 1) {
            std::lock_guard lk(mu_);
            job_ = &f, parts_ = parts, open_ = parts - 1, err_ = nullptr, ++round_;
        }
        if (parts > 1) cv_.notify_all();
        std::exception_ptr mine;
        try { f(0); } catch (...) { mine = std::current_exception(); }
        if (parts > 1) {
            std::unique_lock lk(mu_);
            done_.wait(lk, [&] { return open_ == 0; });
            if (!mine) mine = err_;
        }
        if (mine) std::rethrow_exception(mine);
    }
    void work(size_t i) {
        uint64_t seen = 0;
        std::unique_lock lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || round_ != seen; });
            if (stop_) return;
            seen = round_;
            if (i >= parts_) continue;
            const auto* f = job_;
            lk.unlock();
            std::exception_ptr e;
            try { (*f)(i); } catch (...) { e = std::current_exception(); }
            lk.lock();
            if (e && !err_) err_ = e;
            if (--open_ == 0) done_.notify_one();
        }
    }
    const xe2::DsEngramStore::Table* t_[2] = {};
    uint8_t* scale_[2] = {};
    uint8_t* rows_ = nullptr;
    std::vector<uint64_t> key_, stamp_;
    uint64_t clock_ = 0;
    std::vector<std::unique_ptr<ReadRing>> ring_;
    std::vector<std::thread> pool_;
    std::mutex mu_;
    std::condition_variable cv_, done_;
    const std::function<void(size_t)>* job_ = nullptr;
    size_t parts_ = 0, open_ = 0;
    uint64_t round_ = 0;
    std::exception_ptr err_;
    bool stop_ = false;
};

}  // namespace tp5
