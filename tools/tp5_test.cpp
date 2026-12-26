// SPDX-License-Identifier: Apache-2.0
// Checks and timings of the TP5 engine against the layer-split engine's reference dumps (tools/tp5_ref.cpp).
// tp5_test <model dir> <engram dir> <kernel dir> <tokens.i32> <ref.bin> [layers] [rows per step]
#include "dsv41_tp5.hpp"
#include "dsv41_tp5_host.hpp"

#include <algorithm>
#include <chrono>
#include <thread>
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
    if (getenv("TP5_SEQ")) o.max_seq_len = atoi(getenv("TP5_SEQ"));
    o.timed = getenv("TP5_TIMED") != nullptr;
    o.timed_prefill = getenv("TP5_PTIME") != nullptr;
    o.dspark = getenv("TP5_NODSPARK") == nullptr;
    o.keys8 = getenv("TP5_FP4") == nullptr;
    DeepseekV41Tp5 m(argv[1], o);
    if (const char* so = getenv("TP5_SOAK")) {      // <seconds>: a context filled by prompts of random lengths, over and over; each pass must give the logits of the first
        const int cap = getenv("TP5_SEQ") ? atoi(getenv("TP5_SEQ")) : 8192, most = getenv("TP5_MOST") ? atoi(getenv("TP5_MOST")) : 6000;
        const auto a = std::chrono::steady_clock::now();
        auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count(); };
        std::vector<uint64_t> first;
        std::vector<float> lg(DeepseekV41Tp5::kVocab);
        long rows_ = 0, prompts = 0, other = 0, lost = 0;
        for (int pass = 0; secs() < atoi(so); ++pass) {
            std::srand(1);
            size_t k = 0;
            for (int pos = 0; secs() < atoi(so); ++k) {
                const int n = 40 + std::rand() % most, from = std::rand() % ((int)tok.size() - n - 16);
                if (pos + n + 8 > cap) break;
                try { m.prefill(tok.data() + from, n, pos, 2048); }
                catch (const DeepseekV41Tp5::PromptLost& e) { printf("lost at %d + %d: %s\n", pos, n, e.what()), ++lost; break; }
                uint64_t h = 14695981039346656037ull;
                m.logits_row(m.last_rows() - 1, lg.data());
                for (float v : lg) { uint32_t u; std::memcpy(&u, &v, 4); h = (h ^ u) * 1099511628211ull; }
                if (!pass) first.push_back(h);
                else if (k < first.size() && first[k] != h) ++other, printf("pass %d, prompt %zu at %d + %d: other logits\n", pass, k, pos, n);
                rows_ += n, ++prompts, pos += n;
            }
            printf("soak: pass %d, %ld prompts, %ld rows, %.0f s, %ld with other logits, %ld lost\n", pass, prompts, rows_, secs(), other, lost), fflush(stdout);
        }
        return 0;
    }
    if (const char* ro = getenv("TP5_SLOT")) {      // <first position>: the residual of row r of a 6-row step against the same token alone, from the same state
        const int n0 = atoi(ro), K = 120, R = 6;
        for (int p = 0; p < n0; p += 8) m.step(tok.data() + p, std::min(8, n0 - p), p);
        std::vector<std::vector<uint16_t>> one(K + R), six(K * R);
        for (int k = 0; k < K + R; ++k) {
            if (k < K) { m.step(tok.data() + n0 + k, R, n0 + k); for (int r = 0; r < R; ++r) m.residual(0, r, six[k * R + r]); }
            m.step(tok.data() + n0 + k, 1, n0 + k);
            m.residual(0, 0, one[k]);
        }
        printf("layers %d:", o.layers);
        for (int r = 0; r < R; ++r) {
            std::vector<double> e;
            int bits = 0;
            for (int k = 0; k < K; ++k) {
                double d = 0, q = 0;
                const auto &x = one[k + r], &y = six[k * R + r];
                for (size_t i = 0; i < x.size(); ++i) { const double a = bf(x[i]), b = bf(y[i]); d += (a - b) * (a - b), q += a * a; }
                e.push_back(std::sqrt(d / q)), bits += x == y;
            }
            std::sort(e.begin(), e.end());
            printf("  row %d: same %d, median %.1e, worst %.1e", r, bits, e[K / 2], e[K - 1]);
        }
        printf("\n");
        return 0;
    }
    if (const char* ro = getenv("TP5_ROLL")) {      // <prompt tokens>: rejected drafts must leave nothing behind; the same true tokens, with other rows after them in the step
        const int n0 = atoi(ro), K = 384, V = DeepseekV41Tp5::kVocab;
        struct Mode { const char* name; int rows, seed, by; };      // seed 0: the true tokens follow; by: rows kept of a step
        const std::vector<Mode> modes = {{"1 row", 1, 0, 1}, {"1 row again", 1, 0, 1}, {"6 rows, garbage A", 6, 1, 1}, {"6 rows, garbage B", 6, 2, 1}, {"6 rows, true tokens", 6, 0, 1},
                                         {"6 rows, all kept", 6, 0, 6}, {"2 rows, garbage", 2, 3, 1}, {"8 rows, all kept", 8, 0, 8}};
        std::vector<std::vector<float>> L(modes.size(), std::vector<float>((size_t)K * V));
        for (size_t q = 0; q < modes.size(); ++q) {
            const auto& o_ = modes[q];
            m.prefill(tok.data(), n0, 0);
            std::srand(o_.seed);
            for (int k = 0; k < K; k += o_.by) {
                int32_t v[8];
                for (int r = 0; r < o_.rows; ++r) v[r] = r < o_.by || !o_.seed ? tok[n0 + k + r] : std::rand() % V;
                m.step(v, o_.rows, n0 + k);
                for (int r = 0; r < o_.by && k + r < K; ++r) {
                    float* l = L[q].data() + (size_t)(k + r) * V;
                    m.logits_row(r, l);
                    double mx = -1e30, z = 0;
                    for (int i = 0; i < V; ++i) mx = std::max(mx, (double)l[i]);
                    for (int i = 0; i < V; ++i) z += std::exp(l[i] - mx);
                    for (int i = 0; i < V; ++i) l[i] = (float)(l[i] - mx - std::log(z));
                }
            }
            double nl = 0;
            for (int k = 0; k < K; ++k) nl -= L[q][(size_t)k * V + tok[n0 + k + 1]];
            printf("%-20s nll %.4f |", o_.name, nl / K);
            for (size_t w = 0; w < q; ++w) {
                double kl = 0, d = 0, worst = 0;
                int same = 0, bits = 0;
                for (int k = 0; k < K; ++k) {
                    const float *x = L[w].data() + (size_t)k * V, *y = L[q].data() + (size_t)k * V;
                    int ax = 0, ay = 0;
                    double e = 0;
                    for (int i = 0; i < V; ++i) { if (x[i] > x[ax]) ax = i; if (y[i] > y[ay]) ay = i; e += std::exp(x[i]) * (x[i] - y[i]); }
                    kl += e, same += ax == ay, bits += !std::memcmp(x, y, (size_t)V * 4);
                    const double g = std::fabs(x[ax] - y[ax]);
                    d += g, worst = std::max(worst, g);
                }
                printf(" [%zu] KL %.5f top %.3f/%.2f same %d bits %d", w, kl / K, d / K, worst, same, bits);
            }
            printf("\n"), fflush(stdout);
        }
        return 0;
    }
    if (const char* lg = getenv("TP5_LONG")) {      // no reference: rate of a long prompt and the nll of its last 256 tokens, prompt path against 8-row steps
        const int N = std::min(atoi(lg), (int)tok.size()), k = 256, p0 = N - k;
        const char* pc = getenv("TP5_PREFILL");
        for (int rep = 0; rep < (getenv("TP5_REPS") ? atoi(getenv("TP5_REPS")) : 2); ++rep) {
            const auto a = std::chrono::steady_clock::now();
            try { m.prefill(tok.data(), p0, 0, pc ? atoi(pc) : 2048); }
            catch (const DeepseekV41Tp5::PromptLost& e) { printf("lost: %s\n", e.what()), fflush(stdout), --rep; continue; }
            const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
            printf("prefill: %d tokens in %.1f ms, %.0f tok/s\n", p0, t * 1e3, p0 / t);
            if (o.timed_prefill) m.print_prefill_times();
            fflush(stdout);
        }
        double nl = 0;
        std::vector<float> lg_(DeepseekV41Tp5::kVocab);
        for (int p = p0; p < N - 1; p += per) {
            const int s = std::min(per, N - 1 - p);
            m.step(tok.data() + p, s, p);
            for (int r = 0; r < s; ++r) {
                m.logits_row(r, lg_.data());
                double mx = -1e30, z = 0;
                for (float v : lg_) mx = std::max(mx, (double)v);
                for (float v : lg_) z += std::exp(v - mx);
                nl += std::log(z) + mx - lg_[tok[p + r + 1]];
            }
        }
        printf("nll of the last %d tokens: %.4f\n", k - 1, nl / (k - 1));
        for (int s : {1, 6}) {
            std::vector<double> ms;
            for (int j = 0; j < 40; ++j) {
                const auto a = std::chrono::steady_clock::now();
                m.step(tok.data() + N - s, s, N - s);
                ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
            }
            std::sort(ms.begin(), ms.end());
            printf("%d-row step at %d: median %.2f ms\n", s, N, ms[20]);
            if (o.timed) m.print_times();
        }
        return 0;
    }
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
    int p0 = 0;
    if (const char* pc = getenv("TP5_PREFILL")) {      // the bulk through the prompt path, the reference rows in steps
        p0 = n - rows;
        for (int rep = 0; rep < (getenv("TP5_REPS") ? atoi(getenv("TP5_REPS")) : 1); ++rep) {
            if (rep && getenv("TP5_GAP")) std::this_thread::sleep_for(std::chrono::milliseconds(atoi(getenv("TP5_GAP"))));
            const auto a = std::chrono::steady_clock::now();
            m.prefill(tok.data(), p0, 0, atoi(pc));
            const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
            printf("prefill: %d tokens in %.1f ms, %.0f tok/s\n", p0, t * 1e3, p0 / t);
            if (o.timed_prefill) m.print_prefill_times();
        }
    }
    for (int p = p0; p < n;) {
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
    if (m.has_dspark()) {      // greedy generation with DSpark blocks of five, from the end of the prompt
        m.prefill(tok.data(), n, 0);
        int cur = m.argmax(m.last_rows() - 1), pos = n, rounds = 0, made = 0, same = 0;
        const auto a = std::chrono::steady_clock::now();
        double td = 0;
        std::vector<int> out{cur};
        while ((int)out.size() < 300) {
            int32_t v[6] = {cur};
            const auto b = std::chrono::steady_clock::now();
            m.draft_begin(cur, pos);
            for (int i = 0; i < 5; ++i) {
                m.draft_row(i, v[i], nullptr);
                float best = -1e30f;
                for (int c = 0; c < DeepseekV41Tp5::kCards; ++c) {
                    int at;
                    const float x = tp5_host::max_at(m.draft_logits(c), DeepseekV41Tp5::kVocabSlice, at);
                    if (x > best) best = x, v[i + 1] = c * DeepseekV41Tp5::kVocabSlice + at;
                }
            }
            td += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b).count();
            m.step(v, 6, pos);
            int k = 0;
            while (k < 5 && m.argmax(k) == v[k + 1]) out.push_back(v[++k]);
            cur = m.argmax(k);
            out.push_back(cur);
            pos += k + 1, made += k + 1, ++rounds;
        }
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
        for (int k = 0; k < steps && k < (int)out.size(); ++k) same += out[k] == ref[rows - 1 + k].id[0];
        printf("DSpark: %d tokens in %d rounds (%.2f a round), %.1f tok/s, %.2f ms a round, %.2f of it drafting; %d of the first %d equal the reference\n", made, rounds,
               (double)made / rounds, made / t, t * 1e3 / rounds, td / rounds, same, steps);
    }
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
