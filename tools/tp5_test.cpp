// SPDX-License-Identifier: Apache-2.0
// Checks and timings of the TP5 engine against the layer-split engine's reference dumps (tools/tp5_ref.cpp).
// tp5_test <model dir> <engram dir> <kernel dir> <tokens.i32> <ref.bin> [layers] [rows per step]
#include "dsv41_tp5.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
using namespace xe2;

struct RefRow { int pos, next; float lse, ln; int id[8]; float v[8]; };

static std::vector<char> slurp(const char* p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(2); }
    return {std::istreambuf_iterator<char>(f), {}};
}
static float bf(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }

int main(int argc, char** argv) {
    if (argc < 6) return 2;
    const auto tb = slurp(argv[4]), rb = slurp(argv[5]);
    std::vector<int> tok(tb.size() / 4);
    std::memcpy(tok.data(), tb.data(), tb.size());
    int hdr[3];
    std::memcpy(hdr, rb.data(), 12);
    const int n = hdr[0], rows = hdr[1], steps = hdr[2];
    std::vector<RefRow> ref(rows + steps);
    std::memcpy(ref.data(), rb.data() + 12, ref.size() * sizeof(RefRow));
    const float* taps = (const float*)(rb.data() + 12 + ref.size() * sizeof(RefRow));
    Tp5Options o;
    o.kernel_dir = argv[3];
    o.engram_dirs = {argv[2]};
    o.layers = argc > 6 ? atoi(argv[6]) : 40;
    const int per = argc > 7 ? atoi(argv[7]) : 8;
    o.timed = getenv("TP5_TIMED") != nullptr;
    DeepseekV41Tp5 m(argv[1], o);
    for (int s = 0; s < steps; ++s) if (n + s >= (int)tok.size()) tok.push_back(ref[rows - 1 + s].next < 0 ? 0 : ref[rows - 1 + s].id[0]);
    const auto t0 = std::chrono::steady_clock::now();
    double nll = 0, nllr = 0, dl = 0, dmax = 0;
    int agree = 0, seen = 0;
    std::vector<float> l(DeepseekV41Tp5::kVocab);
    auto check = [&](int row, int pos) {
        const int k = pos - (n - rows);
        if (k < 0 || o.layers < 40) return;
        const auto& r = ref[k];
        m.logits_row(row, l.data());
        double mx = -1e30, s = 0;
        int am = 0;
        for (int i = 0; i < (int)l.size(); ++i) if (l[i] > mx) mx = l[i], am = i;
        for (float v : l) s += std::exp(v - mx);
        const double lse = std::log(s) + mx;
        nll += lse - l[r.next], nllr += r.lse - r.ln;
        for (int j = 0; j < 8; ++j) { const double d = std::fabs((l[r.id[j]] - lse) - (r.v[j] - r.lse)); dl += d, dmax = std::max(dmax, d); }
        agree += am == r.id[0];
        ++seen;
        if (getenv("TP5_ROWS")) printf("pos %d: argmax %d (%.3f) ref %d (%.3f) nll %.4f ref %.4f\n", pos, am, l[am] - lse, r.id[0], r.v[0] - r.lse, lse - l[r.next], r.lse - r.ln);
    };
    auto residual = [&](const float* t, int row) {
        if (getenv("TP5_NORES")) return;
        std::vector<uint16_t> h, h2;
        m.residual(0, row, h);
        for (int c = 1; c < 5; ++c) { m.residual(c, row, h2); if (h != h2) printf("card %d differs from card 0\n", c); }
        const float* r = t + (size_t)(o.layers - 1) * 20480;
        double e = 0, q = 0;
        for (int i = 0; i < 20480; ++i) { const double d = bf(h[i]) - r[i]; e += d * d, q += (double)r[i] * r[i]; }
        printf("residual after layer %d: relative error %.5f (rms %.4f)\n", o.layers - 1, std::sqrt(e / q), std::sqrt(q / 20480));
    };
    for (int p = 0; p < n;) {
        const int s = std::min(per, n - p);
        m.step(tok.data() + p, s, p);
        for (int r = 0; r < s; ++r) check(r, p + r);
        p += s;
        if (p == n) residual(taps, s - 1);
    }
    const double pre = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (seen) printf("prompt: %d rows, nll %.4f (ref %.4f), argmax equal %d / %d, top-8 logprob diff mean %.4f max %.3f\n", seen, nll / seen, nllr / seen, agree, seen, dl / seen / 8, dmax);
    printf("%d tokens in %d-row steps: %.1f tok/s\n", n, per, n / pre);
    nll = nllr = dl = dmax = 0, agree = seen = 0;
    for (int k = 0; k < steps; ++k) {
        m.step(tok.data() + n + k, 1, n + k);
        check(0, n + k);
        if (k == 0) residual(taps + (size_t)40 * 20480, 0);
    }
    if (seen) printf("decode: %d steps, argmax equal %d, top-8 logprob diff mean %.4f max %.3f\n", seen, agree, dl / seen / 8, dmax);
    for (int s : {1, 2, 4, 6, 8}) {
        std::vector<double> ms;
        for (int k = 0; k < 12; ++k) {
            const auto a = std::chrono::steady_clock::now();
            m.step(tok.data() + n - s, s, n - s);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
        }
        std::sort(ms.begin(), ms.end());
        printf("%d-row step: median %.2f ms, best %.2f ms\n", s, ms[6], ms[0]);
        if (o.timed && (s == 1 || s == 6)) m.print_times();
    }
}
