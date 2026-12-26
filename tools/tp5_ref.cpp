// SPDX-License-Identifier: Apache-2.0
// Reference numbers of the stock layer-split DeepSeek-V4.1 engine for the TP5 engine's tests.
// tp5_ref <model dir> <engram dir> <tokens.i32> <out.bin> <all-logit rows> <greedy steps>
// out: i32 n, rows, steps, then rows + steps records {i32 pos, i32 next (target / greedy), f32 lse, f32 logit(next), i32 id[8],
// f32 logit[8]}, then the last prompt row's residual [40][4 * 5120] f32, then the first greedy step's residual.
#include "deepseek_v41_model.hpp"

#include <cmath>
#include <fstream>
using namespace xe2;

int main(int argc, char** argv) {
    if (argc < 7) return 2;
    std::ifstream tf(argv[3], std::ios::binary);
    std::vector<char> raw((std::istreambuf_iterator<char>(tf)), {});
    std::vector<int32_t> tok(raw.size() / 4);
    std::memcpy(tok.data(), raw.data(), tok.size() * 4);
    const int n = (int)tok.size(), rows = std::min(n, atoi(argv[5])), steps = atoi(argv[6]);
    DeepseekV41PipelineOptions po;
    po.pp = 0;
    po.model.max_seq_len = 32768;
    po.model.engram_dirs = {argv[2]};
    po.model.capture_taps = true;
    po.model.load_dspark = false;
    po.host_budget_bytes = (uint64_t)(getenv("TP5_HOST_GB") ? atoi(getenv("TP5_HOST_GB")) : 12) << 30;      // pinned: more has starved a 61 GB host
    DeepseekV41Pipeline m(argv[1], po);
    const int V = m.config().vocab, D = 4 * m.config().H;
    std::ofstream out(argv[4], std::ios::binary);
    auto w = [&](const void* p, size_t b) { out.write((const char*)p, (std::streamsize)b); };
    const int hdr[3] = {n, rows, steps};
    w(hdr, sizeof hdr);
    auto rec = [&](const float* l, int pos, int next) {
        std::vector<int> id(V);
        for (int i = 0; i < V; ++i) id[i] = i;
        std::partial_sort(id.begin(), id.begin() + 8, id.end(), [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
        double s = 0;
        for (int i = 0; i < V; ++i) s += std::exp((double)l[i] - l[id[0]]);
        if (next < 0) next = id[0];
        const float lse = (float)(std::log(s) + l[id[0]]), ln = l[next];
        w(&pos, 4), w(&next, 4), w(&lse, 4), w(&ln, 4), w(id.data(), 32);
        for (int k = 0; k < 8; ++k) w(&l[id[k]], 4);
        return id[0];
    };
    auto taps = [&](std::vector<float>& to) {
        to.clear();
        for (int i = 0; i < m.num_stages(); ++i)
            for (int l = m.plan().begin[i]; l < m.plan().end[i]; ++l) {
                auto t = m.stage(i).layer_tap(l);
                if ((int)t.size() != D) throw std::runtime_error("tap size " + std::to_string(t.size()));
                to.insert(to.end(), t.begin(), t.end());
            }
    };
    std::vector<float> logits, t0, t1;
    int last = -1;
    for (int p = 0; p < n;) {
        const int plain = n - rows;
        if (p == 0 && plain > 0) {
            m.prefill(std::vector<int32_t>(tok.begin(), tok.begin() + plain), 2048, &logits);
            p = plain;
            continue;
        }
        const int s = getenv("TP5_REF_ROWS") ? std::min(atoi(getenv("TP5_REF_ROWS")), n - p) : p == 0 ? n : std::min(16, n - p);
        const bool all = p + s > n - rows;
        std::vector<int32_t> part(tok.begin() + p, tok.begin() + p + s);
        m.forward(part, p, &logits, all);
        if (all)
            for (int r = 0; r < s; ++r) last = rec(logits.data() + (size_t)r * V, p + r, p + r + 1 < n ? tok[p + r + 1] : -1);
        p += s;
        fprintf(stderr, "ref: %d / %d\n", p, n);
    }
    taps(t0);
    for (int k = 0; k < steps; ++k) {
        m.forward({last}, n + k, &logits, false);
        if (k == 0) taps(t1);
        last = rec(logits.data(), n + k, -1);
    }
    w(t0.data(), t0.size() * 4);
    w(t1.data(), t1.size() * 4);
    fprintf(stderr, "ref: done\n");
}
