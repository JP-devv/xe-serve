// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Host scans over the logit slices of the five-card DeepSeek-V4.1 engine.
#pragma once
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace xe2 {

namespace tp5_host {
// Largest value of v[0, n) and its first index.
inline float max_at(const float* v, int n, int& at) {
    float m = -std::numeric_limits<float>::infinity();
    int i = 0;
#if defined(__AVX2__)
    __m256 a = _mm256_set1_ps(m), b = a, c = a, d = a;
    for (; i + 32 <= n; i += 32) {
        a = _mm256_max_ps(_mm256_loadu_ps(v + i), a), b = _mm256_max_ps(_mm256_loadu_ps(v + i + 8), b);
        c = _mm256_max_ps(_mm256_loadu_ps(v + i + 16), c), d = _mm256_max_ps(_mm256_loadu_ps(v + i + 24), d);
    }
    alignas(32) float t[8];
    _mm256_store_ps(t, _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d)));
    for (float x : t) m = std::max(m, x);
#endif
    for (; i < n; ++i) if (v[i] > m) m = v[i];
    at = 0;
#if defined(__AVX2__)
    const __m256 w = _mm256_set1_ps(m);
    for (i = 0; i + 8 <= n; i += 8)
        if (const int k = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + i), w, _CMP_EQ_OQ))) { at = i + __builtin_ctz((unsigned)k); return m; }
#else
    i = 0;
#endif
    for (; i < n; ++i) if (v[i] == m) { at = i; return m; }
    return m;
}

// The K largest of the five slices, best first (ties: lower id). Returns how many were finite.
template <class Slice>
int top_k(Slice&& slice, int slices, int n, int K, float* vals, int* ids) {
    struct P { float v; int id; };
    std::vector<P> h;
    h.reserve((size_t)K);
    auto worse = [](const P& a, const P& b) { return a.v != b.v ? a.v > b.v : a.id < b.id; };
    float lo = -std::numeric_limits<float>::infinity();
    auto offer = [&](float v, int id) {
        if (!std::isfinite(v)) return;
        if ((int)h.size() < K) {
            h.push_back({v, id});
            if ((int)h.size() == K) std::make_heap(h.begin(), h.end(), worse), lo = h[0].v;
        } else if (v > h[0].v) {
            std::pop_heap(h.begin(), h.end(), worse);
            h.back() = {v, id};
            std::push_heap(h.begin(), h.end(), worse);
            lo = h[0].v;
        }
    };
    for (int c = 0; c < slices; ++c) {
        const float* v = slice(c);
        int i = 0;
        for (; i < n && (int)h.size() < K; ++i) offer(v[i], c * n + i);
#if defined(__AVX2__)
        for (; i + 16 <= n; i += 16) {
            const __m256 t = _mm256_set1_ps(lo);
            unsigned m = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + i), t, _CMP_GT_OQ)) |
                         (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + i + 8), t, _CMP_GT_OQ)) << 8;
            for (; m; m &= m - 1) { const int j = i + __builtin_ctz(m); offer(v[j], c * n + j); }
        }
#endif
        for (; i < n; ++i) offer(v[i], c * n + i);
    }
    std::sort(h.begin(), h.end(), worse);
    for (size_t i = 0; i < h.size(); ++i) vals[i] = h[i].v, ids[i] = h[i].id;
    return (int)h.size();
}
}  // namespace tp5_host

}  // namespace xe2
