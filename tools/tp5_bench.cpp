// SPDX-License-Identifier: Apache-2.0
// Microbenchmarks of the TP5 kernels on random codes (speed does not depend on the values).
// tp5_bench <kernel bin> [card]
#include "dsv41_tp5_rt.hpp"

#include <chrono>
#include <random>
using namespace tp5;

struct Exp { uint64_t w13, w2, vec; uint16_t b13, b2, nt, t0; };
struct Grp { int n_u, n_p, pad[14]; int ue[64], un[64], up0[64], us[64]; int prow[72], pexp[72]; float pw[72]; };

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const int c = argc > 2 ? atoi(argv[2]) : 0;
    Rt rt(5);
    rt.load_module(argv[1]);
    std::mt19937 rng(1);
    constexpr int H = 5120, NE = 256;
    auto rnd = [&](size_t bytes, bool half_like) {
        void* p = rt.dev(c, bytes);
        std::vector<uint32_t> h(std::min<size_t>(bytes, 64u << 20) / 4);
        for (auto& v : h) v = half_like ? (0x3C003C00u ^ (rng() & 0x80008000u)) : rng();
        for (size_t o = 0; o < bytes; o += h.size() * 4) rt.put(c, (char*)p + o, h.data(), std::min(bytes - o, h.size() * 4));
        return p;
    };
    const size_t wbytes = (size_t)2 << 30;
    char* pool = (char*)rnd(wbytes, false);
    void* vec = rnd((3 * H + 3 * 512) * 2, true);
    void* A = rnd((size_t)64 * 2 * H * 2, true);
    void* Act = rnd(72 * 512 * 2, true);
    void* out = rt.dev(c, (size_t)8 * 8 * H * 4);
    Exp* ht = (Exp*)rt.host(NE * sizeof(Exp));
    void* tab = rt.dev(c, NE * sizeof(Exp));
    Grp* hg = (Grp*)rt.host(sizeof(Grp));
    void* G = rt.dev(c, sizeof(Grp));
    auto bench = [&](int S, int uniq, int b13, int b2, int nt, int P) {
        size_t at = 0, bytes13 = 0, bytes2 = 0;
        for (int e = 0; e < NE; ++e) {
            const int x13 = e ? b13 : 12, x2 = e ? b2 : 12;
            const size_t n13 = (size_t)nt * 2 * 80 * x13 * 512, n2 = (size_t)40 * nt * 2 * x2 * 512;
            if (at + n13 + n2 > wbytes) at = 0;
            ht[e] = {(uint64_t)(pool + at), (uint64_t)(pool + at + n13), (uint64_t)vec, (uint16_t)x13, (uint16_t)x2, (uint16_t)nt, 0};
            at += n13 + n2;
            if (e < uniq) bytes13 += n13, bytes2 += n2;
        }
        std::memset(hg, 0, sizeof *hg);
        hg->n_u = uniq;
        int p = 0;
        for (int r = 0; r < S; ++r) hg->prow[p] = r, hg->pexp[p] = 0, hg->pw[p++] = 1.f;
        hg->un[0] = S;
        const int left = 6 * S, u1 = uniq - 1;
        for (int u = 0; u < u1; ++u) {
            const int n = left / u1 + (u < left % u1);
            hg->ue[u + 1] = u + 1, hg->un[u + 1] = n, hg->up0[u + 1] = p, hg->us[u + 1] = u < 14 ? 1 + u % 7 : (u - 14) & 7;
            for (int k = 0; k < n; ++k) hg->prow[p] = k, hg->pexp[p] = u + 1, hg->pw[p++] = .25f;
        }
        hg->n_p = p;
        rt.put(c, tab, ht, NE * sizeof(Exp));
        rt.put(c, G, hg, sizeof(Grp));
        Rec r(rt, c, true);
        for (int i = 0; i < 20; ++i) {
            r.run("tp5_gu", 1, 4, (uint32_t)uniq, G, tab, A, Act);
            r.barrier();
            r.run("tp5_down", 40, (uint32_t)P, 1, G, tab, Act, out, S);
            r.barrier();
        }
        r.close();
        double g = 1e9, d = 1e9, gap = 1e9;
        for (int k = 0; k < 5; ++k) {
            r.submit();
            r.wait();
            auto s = r.spans();
            for (size_t i = 0; i + 1 < s.size(); i += 2) {
                g = std::min(g, s[i].t1 - s[i].t0);
                d = std::min(d, s[i + 1].t1 - s[i + 1].t0);
                gap = std::min(gap, s[i + 1].t0 - s[i].t1);
            }
        }
        printf("S=%d uniq=%2d b13=%2d b2=%2d nt=%d P=%d | gate+up %6.1f us %5.0f GB/s | down %6.1f us %5.0f GB/s | gap %.2f us | layer %.1f us\n", S, uniq, b13, b2,
               nt, P, g, bytes13 / g * 1e-3, d, bytes2 / d * 1e-3, gap, g + d + gap);
    };
    for (int b : {3, 4, 5, 6, 8}) bench(1, 7, b, b, 4, 8);
    bench(1, 7, 4, 4, 4, 7);
    for (int S : {2, 4, 6}) for (int b : {3, 4, 5}) bench(S, 1 + (int)(6 * S * (S == 2 ? .85 : S == 4 ? .7 : .62)), b, b, 4, 8);
    bench(6, 23, 4, 4, 4, 4);
    bench(6, 23, 4, 4, 3, 8);
}
