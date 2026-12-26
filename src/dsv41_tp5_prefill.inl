// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Prompt path of the five-card DeepSeek-V4.1 engine (part of dsv41_tp5.cpp): chunks of up to PR rows through all cards at
// once. One host thread drives each card with a live command list. The routing of a layer goes through the host, which
// sorts the rows of every expert together so that each weight tile is decoded once for up to 32 rows.
//
// Past layer 20 nothing but the 128-row windows survives in the KV, so those layers only see the rows that the windows at
// the end of the prompt can depend on (exact, no approximation).

struct PreHdr { int pos0, S, pad[14]; };
constexpr int SL = 4, kHdrs = NL * SL * 2 + 1, kSliceRows = 640;      // a layer's attention runs in up to SL slices of rows
struct PreChunk { int e, m, p0, pad; };
struct PreBatch { int c0, cw, cn, p0, pn; };                   // chunks [c0, c0 + cw) of up to 64 rows, [c0 + cw, c0 + cn) of up to 32
struct PreAcc { int b0, b1, p0, p1; size_t at, list; };      // batches [b0, b1), pairs [p0, p1)

struct DeepseekV41Tp5::Impl::Pre {
    static constexpr int PR = 2048, PB = 2048, CB = 64, MAXC = 2048, MAXP = PR * 7 + 8 * (E + 1), MAXB = 48;
    struct CardMem {
        void *h, *xa, *x2, *mp, *mixa, *mixf, *one, *part, *A, *A2, *asum, *y, *act, *act2, *asa, *asa2, *asm2, *rs, *lists, *hdr, *cs, *tap;
        void *qa, *kv, *ckv, *cg, *q, *qi, *iw, *o, *wa, *lat, *score, *keep, *bk, *topk, *lin, *er, *gate, *gates, *wd, *fv;
        void *rowbox, *gatebox;
        void *inbox, *sbuf, *rbuf[2];     // the card sums: partials of the rows this card adds, its own partials, the finished rows
        ze_command_list_handle_t p2p;     // (attention, experts), and the copy engine's queue that carries them
        void *emb, *cod[2], *sca[2];      // the chunk's inputs, uploaded while the chunk before it runs (emb: only from host memory)
        ze_event_handle_t idle;           // the last chunk has read them
        std::unique_ptr<Rec> r;
    };
    std::array<CardMem, NC> C{};
    struct HostSet {                      // one chunk's inputs, prepared while the chunk before it runs
        PreHdr* hdr;                      // [NL][slice][window rows, compressor rows], [all rows]
        float* cs;                        // main [PR][64], compressed [1 + PR][64] (the first row belongs to pos0 - 1)
        uint16_t* emb;
        int* tok;
        uint8_t *cod[2], *sca[2];
        int pos0 = 0, n = 0;
        std::atomic<int> ready{0};        // 1: embeddings, 2, 3: the rows of the first, second Engram layer
        std::array<int, NL + 1> fk{}, ff{};
        std::array<std::array<int, SL + 1>, NL> cut{};      // the layer's slices of rows: [cut[i], cut[i + 1])
    } hs[2];
    int* oi;
    float* ow;
    uint8_t* lists;                       // PreChunk[MAXC], int2 pair[MAXP], float pw[MAXP], then at / list of the batches
    size_t lists_cap = 0, lists_used = 0;
    static constexpr int YP = 8192;       // pairs whose outputs fit in m.y: then they are added to the rows' sums
    static constexpr size_t kPair = MAXC * sizeof(PreChunk), kPw = kPair + MAXP * 8, kAt = kPw + MAXP * 4;
    std::vector<PreBatch> batches;
    std::vector<PreAcc> accs;
    static constexpr size_t kWd = (size_t)(PB + 32) * 4 * H;      // the experts' second batch, or the unpacked half of an Engram projection
    static constexpr size_t kAttW = (size_t)94 << 20;             // all of a layer's attention weights, unpacked
    size_t att_rows = 0;                  // latents that fit in the attention's scratch memory
    size_t score_bytes = 0;
    // events of the card sums: [layer][attention, experts][slice][phase][card]
    enum { PACKED, SENT, ADDED, BACK, PHASES };
    static constexpr int IN5 = PR / 5 + 2 * SL + 2;      // rows of a chunk that one card adds, at most
    std::vector<ze_event_handle_t> ev;
    ze_event_handle_t& at(int l, int kind, int s, int phase, int card) { return ev[(((l * 2 + kind) * SL + s) * PHASES + phase) * NC + card]; }
    std::atomic<int> plan_ready{0};
    std::atomic<bool> failed{false};
    double t_route = 0, t_wait = 0;
};

void DeepseekV41Tp5::Impl::pre_alloc() {
    using P = Pre;
    pre = std::make_unique<Pre>();
    auto& p = *pre;
    constexpr size_t R = P::PR;
    p.lists_cap = P::kAt + (size_t)P::MAXB * (R + 1) * 4 + (size_t)P::MAXP * 4;
    p.lists = (uint8_t*)rt->host(p.lists_cap);
    p.oi = (int*)rt->host(R * 8 * 4), p.ow = (float*)rt->host(R * 8 * 4);
    p.ev = rt->shared_events(NL * 2 * SL * P::PHASES * NC, opt.timed_prefill);
    for (auto& s : p.hs) {
        s.hdr = (PreHdr*)rt->host(sizeof(PreHdr) * kHdrs);
        s.cs = (float*)rt->host((2 * R + 1) * 64 * 4);
        s.emb = (uint16_t*)rt->host(R * H * 2), s.tok = (int*)rt->host(R * 4);
        for (int i = 0; i < 2; ++i) s.cod[i] = (uint8_t*)rt->host(R * 24 * 256), s.sca[i] = (uint8_t*)rt->host(R * 24 * 8);
    }
    std::vector<float> one(R * 32, 0.0f);
    for (size_t r = 0; r < R; ++r) one[r * 32] = 1.0f;
    for (int c = 0; c < NC; ++c) {
        auto& m = p.C[c];
        auto d = [&](size_t bytes) { return rt->dev(c, bytes); };
        m.h = d(R * HC * H * 2), m.xa = d(R * H * 2), m.x2 = zeros(c, R * 64 * 4), m.mp = d(R * 40 * 32 * 4);
        m.mixa = d(R * 128), m.mixf = d(R * 128), m.one = put_new(c, one.data(), one.size() * 4);
        const size_t na = (std::max(R, (size_t)P::PB) + 32) * 4 * H;
        p.att_rows = (na + R * H * 4) / 1024 - 16, p.score_bytes = na + R * H * 4;
        m.A = d(na + R * H * 4), m.part = (char*)m.A + na,      // one block: the attention's decoded latents take both
        m.asum = d(4 * R * 16), m.act = d((size_t)(P::PB + 32) * 1024), m.asa = d((size_t)P::PB * 16), m.asa2 = d((size_t)P::PB * 16), m.asm2 = d((size_t)P::PB * 16), m.act2 = d((size_t)(P::PB + 32) * 1024), m.rs = d(R * 512 * 4);
        m.lists = d(p.lists_cap), m.hdr = d(sizeof(PreHdr) * kHdrs), m.cs = d((2 * R + 1) * 64 * 4), m.tap = d((size_t)128 * 3 * H * 2);
        m.gate = d(R * 4), m.gates = d(R * 16), m.fv = d((size_t)3 * 40 * 32 * 384 * 4);
        // y (experts) and er (Engram rows) are never alive together with the attention buffers
        m.q = d(std::max(R * (8192 + 4096 + 8192) * 2, (size_t)P::YP * H * 2)), m.y = m.q, m.er = m.q;
        m.wd = d(c < 4 ? P::kAttW : P::kWd), m.A2 = m.wd;
        if (c < 4) {
            m.qa = d(R * QL * 2), m.kv = d(R * HD * 4), m.ckv = d(R * HD * 4), m.cg = d(R * HD * 4), m.qi = (char*)m.q + R * 8192 * 2, m.iw = m.rs;
            m.o = (char*)m.qi + R * 4096 * 2, m.wa = m.qi, m.lat = d(R * HD * 2), m.score = m.A;
            m.keep = d(R * ((size_t)(cap + 1023) / 1024 * 16)), m.bk = d(p.score_bytes / 8), m.topk = d(R * 512 * 4), m.lin = d((R + 128) * 1024);
        }
        const size_t rb = R * 40 * 256, gb = (size_t)4 * R * 256;
        m.inbox = rt->mailbox(c, (size_t)NC * P::IN5 * H * 2), m.sbuf = d(rb), m.p2p = rt->copy_list(c);
        for (auto& b : m.rbuf) b = rt->mailbox(c, rb);
        m.rowbox = rt->mailbox(c, rb), m.gatebox = rt->mailbox(c, gb);
        rt->fill(c, m.rowbox, 0xFFFFFFFFu, rb), rt->fill(c, m.gatebox, 0xFFFFFFFFu, gb);
        m.idle = rt->flag(c);
        for (int i = 0; i < 2; ++i) m.cod[i] = d(R * 24 * 256), m.sca[i] = d(R * 24 * 8);
        m.r = std::make_unique<Rec>(*rt, c, opt.timed_prefill, true);
        if (dspark) {
            ingest[c] = std::make_unique<Rec>(*rt, c);
            Rec& r = *ingest[c];
            Pass q = pass(SM, c);
            r.run("tp5_begin", 5u * SM, 1, 1, hst, B[c].st, hemb, B[c].h, B[c].xa, B[c].x2, SM);
            r.run("tp5_lin", (uint32_t)B[c].nmpmap, 1, 1, B[c].hjobs, B[c].mpmap, SM, kNormEps);
            r.barrier();
            draft_context(r, q, c);
            r.close();
        }
    }
}

// The embedding table and DSpark's Markov embedding go to the cards when both fit beside everything else.
void DeepseekV41Tp5::Impl::place_embeddings() {
    embed = want("embed.weight", "BF16").data;
    const size_t tile = (size_t)V * 256, mk = dspark ? (size_t)V / 4 * MR * 2 : 0;
    auto room = [&](int c, size_t used) { return (long)rt->vram_free(c) - (long)kVramSpare - (long)used; };
    const size_t box = (size_t)SM * 40 * 256, pbox = (size_t)Pre::PR * 40 * 256;      // of a step; of a chunk, on card 4
    long few = LONG_MAX;
    for (int c = 0; c < 4; ++c) few = std::min(few, room(c, mk + box));
    const int n0 = (int)std::clamp<long>(few / (long)tile, 0, 8), n4 = 40 - 4 * n0;
    emb_vram = opt.embed_vram && n0 > 0 && room(4, pbox + box) >= (long)(n4 * tile);
    for (int c = 0; c <= NC; ++c) emb0[c] = c < NC ? c * n0 : 40;
    if (!emb_vram) {
        for (int c = 0; c < NC; ++c) pre->C[c].emb = rt->dev(c, (size_t)Pre::PR * H * 2);
        return;
    }
    pre->C[4].emb = rt->mailbox(4, pbox);
    rt->fill(4, pre->C[4].emb, 0xFFFFFFFFu, pbox);
    for (int c = 0; c < NC; ++c) {
        const size_t w = (size_t)(emb0[c + 1] - emb0[c]) * 256;
        std::vector<uint8_t> t((size_t)V * w);
        parallel(64, 16, [&](int, int i) {
            for (size_t r = (size_t)V * i / 64; r < (size_t)V * (i + 1) / 64; ++r) std::memcpy(&t[r * w], embed + r * H * 2 + (size_t)emb0[c] * 256, w);
        });
        etab[c] = rt->dev(c, t.size());
        rt->put(c, etab[c], t.data(), t.size());
        ebox[c] = rt->mailbox(c, box);
        rt->fill(c, ebox[c], 0xFFFFFFFFu, box);
        if (!dspark) continue;
        mrow[c] = zeros(c, MR * 2);
        if (c < 4) mtab[c] = rt->dev(c, mk), rt->put(c, mtab[c], mk_embed + (size_t)c * mk, mk);
    }
    if (dspark) hprev = (int*)rt->host(64);
}
// Host half of a chunk: positions, embeddings, row ranges of every layer, Engram rows from the SSD. `idle` waits until the
// cards' upload buffers are free.
void DeepseekV41Tp5::Impl::pre_prepare(int set, const int32_t* tok, int pos0, int n, int end, bool first, const std::function<bool()>& idle) {
    auto& s = pre->hs[set];
    s.pos0 = pos0, s.n = n;
    const auto t0 = std::chrono::steady_clock::now();
    // need[l]: first row whose window entry of layer l can still be seen; its output is needed 127 rows later
    std::array<int, NL + 2> need{};
    need[NL] = end;
    need[NL - 1] = end - 128;
    for (int l = NL - 2; l > 20; --l) need[l] = need[l + 1] - 127;
    if (opt.layers < NL) for (int l = 21; l < NL; ++l) need[l] = 0;      // tests of a truncated model keep every row
    auto rel = [&](int x) { return std::min(std::max(x - pos0, 0), n); };
    for (int l = 0; l < NL; ++l) {
        s.ff[l] = l < 20 ? 0 : l == NL - 1 ? n : rel(need[l + 1]);
        s.fk[l] = l < 20 ? 0 : l == 20 ? rel(need[21] - 127) : rel(need[l]);
        if (opt.layers < NL) s.ff[l] = s.fk[l] = 0;
        const int rows = n - s.ff[l], k = std::clamp(rows / kSliceRows, 1, SL);
        for (int i = 0; i <= SL; ++i) s.cut[l][i] = i >= k ? n : i ? (s.ff[l] + rows * i / k + 7) & ~7 : 0;      // (a pair of positions stays together)
        for (int i = 0; i < SL; ++i) {
            const int lo = s.cut[l][i], hi = s.cut[l][i + 1], f = std::max(s.fk[l], lo);
            s.hdr[(l * SL + i) * 2] = {pos0 + f, std::max(hi - f, 0), {}};
            s.hdr[(l * SL + i) * 2 + 1] = {pos0 + lo, hi - lo, {}};
        }
    }
    s.hdr[kHdrs - 1] = {pos0, n, {}};
    float *cm = s.cs, *cc = s.cs + (size_t)Pre::PR * 64;
    parallel(16, 16, [&](int, int w) {
        for (int r = n * w / 16; r < n * (w + 1) / 16; ++r) {
            if (tok[r] < 0 || tok[r] >= V) throw std::runtime_error("tp5: token id out of range");
            s.tok[r] = tok[r];
            if (!emb_vram) std::memcpy(s.emb + (size_t)r * H, embed + (size_t)tok[r] * H * 2, H * 2);
            const float p = (float)(pos0 + r);
            for (int i = 0; i < 32; ++i) {
                cm[r * 64 + 2 * i] = std::cos(p * fm[i]), cm[r * 64 + 2 * i + 1] = std::sin(p * fm[i]);
                cc[(r + 1) * 64 + 2 * i] = std::cos(p * fc[i]), cc[(r + 1) * 64 + 2 * i + 1] = std::sin(p * fc[i]);
            }
        }
    });
    const float q = (float)std::max(pos0 - 1, 0);
    for (int i = 0; i < 32; ++i) cc[2 * i] = std::cos(q * fc[i]), cc[2 * i + 1] = std::sin(q * fc[i]);
    std::vector<int64_t> er, rows((size_t)n * 24);
    hash.hash(tok, n, pos0, er);
    auto each = [&](auto f) { for (int c = 0; c < NC; ++c) f(c, pre->C[c]); };
    // The first chunk starts with its embeddings: layer 0 runs while the first Engram rows are read. The others wait for their
    // rows before they ask for the upload buffers, which the chunk before them still uses.
    auto embeddings = [&] { if (!emb_vram) each([&](int c, auto& m) { rt->send(c, m.emb, s.emb, (size_t)n * H * 2); }); };
    if (first) {
        if (!idle()) return;
        embeddings();
        each([&](int c, auto&) { rt->sent(c); });
        s.ready.store(1, std::memory_order_release);
    }
    for (int li = 0; li < 2; ++li) {
        const bool on = (li ? 14 : 1) < opt.layers;
        if (on) {
            for (int t = 0; t < n; ++t) std::memcpy(&rows[(size_t)t * 24], &er[((size_t)t * 2 + li) * 24], 24 * 8);
            const auto f0 = std::chrono::steady_clock::now();
            const size_t before = engram->reads;
            engram->fetch(li, rows.data(), rows.size(), s.cod[li], s.sca[li]);
            if (opt.timed_prefill) std::fprintf(stderr, "[tp5] Engram table %d: %zu rows read, %.1f ms\n", li, engram->reads - before, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - f0).count());
        }
        if (li == 0 && !first) {
            if (!idle()) return;
            embeddings();
        }
        if (on) each([&](int c, auto& m) { rt->send(c, m.cod[li], s.cod[li], (size_t)n * 24 * 256), rt->send(c, m.sca[li], s.sca[li], (size_t)n * 24 * 8); });
        each([&](int c, auto&) { rt->sent(c); });
        s.ready.store(li + 2, std::memory_order_release);
    }
    if (opt.timed_prefill) std::fprintf(stderr, "[tp5] rows %d..: prepared in %.1f ms\n", pos0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

// Sorts the routing of rows [0, n) into decode chunks (one expert, up to 64 or 32 rows) and batches of at most PB pairs and CB
// groups of tp5p_gu: as many as run at once, a 65th would take as long as the 64. A chunk of 64 rows takes the room of two. Experts
// with more than 32 rows (a few dozen hold most of the pairs) go into the large ones, which decode a weight half as often a row.
void DeepseekV41Tp5::Impl::pre_plan(int n) {
    using P = Pre;
    auto& p = *pre;
    std::array<int, E + 2> cnt{};
    for (int i = 0; i < n * TOPK; ++i) ++cnt[p.oi[i]];
    cnt[E] = n;
    PreChunk* ck = (PreChunk*)p.lists;
    struct I2 { int x, y; };
    I2* pair = (I2*)(p.lists + P::kPair);
    float* pw = (float*)(p.lists + P::kPw);
    std::array<int, E + 1> at{}, turn{}, rest{};      // an expert's next pair; where its large chunks end and its last small one starts
    int np = 0, nc = 0;
    p.batches.clear();
    PreBatch b{};
    auto add = [&](int e, int m, int groups) {
        const int pad = (m + 7) & ~7;
        if (np + pad - b.p0 > P::PB || b.cn + b.cw + groups > P::CB) {      // (cn counts every chunk once, cw the large ones again)
            b.pn = np - b.p0;
            p.batches.push_back(b);
            b = {nc, 0, 0, np, 0};
        }
        ck[nc++] = {e, m, np, 0};
        ++b.cn, b.cw += groups - 1;
        for (int i = m; i < pad; ++i) pair[np + i] = {-1, e}, pw[np + i] = 0.0f;
        np += pad;
    };
    for (int e = E; e >= 0; --e) {
        at[e] = np;
        int left = cnt[e];
        for (; left > 32; left -= 64) add(e, std::min(left, 64), 2);
        turn[e] = left > 0 ? np : -1;
    }
    for (int e = 0; e <= E; ++e)
        if (turn[e] >= 0) {
            if (at[e] == turn[e]) at[e] = np;        // no large chunk
            rest[e] = np;
            add(e, (cnt[e] - 1) % 64 + 1, 1);
        }
    b.pn = np - b.p0;
    p.batches.push_back(b);
    if (nc > P::MAXC || np > P::MAXP || (int)p.batches.size() > P::MAXB) throw std::runtime_error("tp5: routing lists too long");
    auto next = [&](int e) {
        if (at[e] == turn[e]) at[e] = rest[e];
        return at[e]++;
    };
    for (int r = 0; r < n; ++r)
        for (int k = 0; k < TOPK; ++k) {
            const int e = p.oi[r * TOPK + k], i = next(e);
            pair[i] = {r, e}, pw[i] = p.ow[r * TOPK + k];
        }
    for (int r = 0; r < n; ++r) { const int i = next(E); pair[i] = {r, E}, pw[i] = 1.0f; }
    size_t o = P::kAt;
    p.accs.clear();
    for (int i = 0, e; i < (int)p.batches.size(); i = e) {
        auto end = [&](int k) { return p.batches[k].p0 + p.batches[k].pn; };
        for (e = i + 1; e < (int)p.batches.size() && end(e) - p.batches[i].p0 <= P::YP;) ++e;
        p.accs.push_back({i, e, p.batches[i].p0, end(e - 1), 0, 0});
    }
    for (auto& q : p.accs) {
        q.at = o;
        int* a = (int*)(p.lists + o);
        int* l = a + n + 1;
        q.list = o + (size_t)(n + 1) * 4;
        std::memset(a, 0, (size_t)(n + 1) * 4);
        for (int i = q.p0; i < q.p1; ++i) if (pair[i].x >= 0) ++a[pair[i].x + 1];
        for (int r = 0; r < n; ++r) a[r + 1] += a[r];
        for (int i = q.p0; i < q.p1; ++i) if (pair[i].x >= 0) l[a[pair[i].x]++] = i;
        for (int r = n; r > 0; --r) a[r] = a[r - 1];
        a[0] = 0;
        o = q.list + (size_t)a[n] * 4;
    }
    p.lists_used = o;
}

// One chunk on one card (its own thread).
void DeepseekV41Tp5::Impl::pre_run(int set, int c, int end) {
    using P = Pre;
    auto& p = *pre;
    auto& s = p.hs[set];
    auto& m = p.C[c];
    Rec& r = *m.r;
    const int n = s.n, pos0 = s.pos0;
    auto off = [](void* b, size_t bytes) { return (void*)((char*)b + bytes); };
    auto up8 = [](int x) { return (uint32_t)(x + 7) / 8; };
    void *cm = m.cs, *cc = off(m.cs, ((size_t)P::PR + 1) * 256), *cl = off(m.cs, (size_t)P::PR * 256), *err = B[c].err;
    auto fv = [&](int slot) { return off(m.fv, (size_t)slot * 40 * 32 * 384 * 4); };
    // staged input of a dense projection and its tiles
    auto rotin = [&](const void* in, int stride, int mode, const void* x2, const void* nw, const Lin& w, int kbs, int ksl, int slot, int rows) {
        r.group("tp5p_rotin", (uint32_t)kbs * 16);
        r.run("tp5p_rotin", (uint32_t)ksl, up8(rows), 1, in, stride, mode, x2, nw, (void*)w.suh, kbs, kbs * ksl, off(m.A, (size_t)slot * P::PR * H * 2), off(m.asum, (size_t)slot * P::PR * 16), rows, kNormEps);
    };
    auto gemm = [&](const Lin& w, void* tilesp, int tiles, int slot, int kbs, int ksl, int rows, int post, const void* cs, int stride, void* out) {
        r.run("tp5p_gemm", (uint32_t)(rows + 255) / 256, (uint32_t)(tiles + 1) / 2, 1, tilesp, (void*)w.svh, off(m.A, (size_t)slot * P::PR * H * 2), kbs * ksl, tiles, rows, post, cs, stride, out);
    };
    // a projection's weights as fp16 pairs; those of an attention once for all its slices
    auto unpack = [&](const Lin& w, int tiles, int nb, void* to) { r.run("tp5p_unpack", (uint32_t)tiles, (uint32_t)(nb + 3) / 4, 1, (void*)w.w, w.tile_words, w.bits, nb, to); };
    struct { void *kv, *qa, *ckv, *cg, *qb, *iqb, *oa[2], *ob; } u{};
    int unpacked = -1;
    auto unpack_attention = [&](int l) {
        if (c == 4 || unpacked == l) return;
        unpacked = l;
        auto& y = L[l][c];
        size_t at = 0;
        auto put = [&](const Lin& w, int tiles, int nb) {
            void* to = off(m.wd, at);
            at += (size_t)tiles * nb * 32768;
            if (at > P::kAttW) throw std::runtime_error("tp5: unpacked weights do not fit");
            unpack(w, tiles, nb, to);
            return to;
        };
        if (s.fk[l] < n) u.kv = put(y.wkv, 4, 40);
        if (kv_src(l) && y.ckv) u.ckv = put(y.ckv, 4, 40);
        if (kv_src(l) && y.cgate) u.cg = put(y.cgate, 4, 40);
        if (s.ff[l] == n) return;
        u.qa = put(y.wqa, 10, 40), u.qb = put(y.wqb, 64, 10);
        if (y.iwp) u.iqb = put(y.iwqb, 32, 10);
        for (int g = 0; g < 2; ++g) u.oa[g] = put(y.woa[g], 8, 32);
        u.ob = put(y.wob, 40, 16);
    };
    // The card sums. The copy engines carry the rows (pack / add / apply in kernels/dsv41_tp5.cl), so other rows' kernels run in the
    // meantime. Rows [a, b) of the chunk are slice s of sum (l, kind): owner o adds the o-th fifth. A buffer's rows are written again
    // only by cards that have seen the reader's next result: that is why attention and experts have a set of finished rows each.
    auto fifth = [](int a, int b, int o) { return a + (int)((long)(b - a) * o / NC); };
    auto line = [](void* b, long row) { return (void*)((char*)b + row * H * 2); };
    auto copies = [&](ze_event_handle_t first, ze_event_handle_t done, auto each) {      // to every other card, the next one first
        for (int i = 1; i < NC; ++i) each((c + i) % NC, i == 1 ? 1u : 0u, &first);
        tp5::zck(zeCommandListAppendBarrier(m.p2p, done, 0, nullptr), "sum copies");
    };
    auto pack = [&](int l, int kind, int s, int a, int b, int part0) {      // m.part's first row is row part0
        r.done_with(p.at(l, kind, s, P::PACKED, c));
        r.run("tp5p_pack", 5u * (uint32_t)(b - a), 1, 1, off(m.part, (size_t)(a - part0) * H * 4), b - a, line(m.sbuf, a));
        r.barrier();
    };
    struct Sum { int l, kind, s, a, b, base; void* mix; };      // base: the slice's first line of an inbox part; mix: of row 0
    auto send = [&](const Sum& q, int packed) {
        if (q.kind == 0 && c == 4) return;
        copies(p.at(q.l, q.kind, packed, P::PACKED, c), p.at(q.l, q.kind, q.s, P::SENT, c), [&](int o, uint32_t nw, ze_event_handle_t* w) {
            const int x = fifth(q.a, q.b, o), y = fifth(q.a, q.b, o + 1);
            tp5::zck(zeCommandListAppendMemoryCopy(m.p2p, line(p.C[o].inbox, (long)c * P::IN5 + q.base), line(m.sbuf, x), (size_t)(y - x) * H * 2, nullptr, nw, w), "partial rows");
        });
    };
    auto others = [&](const Sum& q, int phase, bool four) {
        std::vector<ze_event_handle_t> w;
        for (int o = 0; o < (four ? 4 : NC); ++o) if (o != c) w.push_back(p.at(q.l, q.kind, q.s, phase, o));
        return w;
    };
    auto add = [&](const Sum& q) {
        const int x = fifth(q.a, q.b, c), y = fifth(q.a, q.b, c + 1);
        void* out = line(m.rbuf[q.kind], x);
        const auto done = p.at(q.l, q.kind, q.s, P::ADDED, c);
        r.await(others(q, P::SENT, q.kind == 0));
        r.done_with(done);
        r.run("tp5p_add", 5u * (uint32_t)(y - x), 1, 1, line(m.sbuf, x), line(m.inbox, q.base), P::IN5, y - x, c, (int)(q.kind == 0), out);
        copies(done, p.at(q.l, q.kind, q.s, P::BACK, c), [&](int o, uint32_t nw, ze_event_handle_t* w) {
            tp5::zck(zeCommandListAppendMemoryCopy(m.p2p, line(p.C[o].rbuf[q.kind], x), out, (size_t)(y - x) * H * 2, nullptr, nw, w), "finished rows");
        });
    };
    auto apply = [&](const Sum& q) {      // (a barrier since add())
        r.await(others(q, P::BACK, false));
        r.run("tp5p_apply", 5u * (uint32_t)(q.b - q.a), 1, 1, line(m.rbuf[q.kind], q.a), q.b - q.a, fifth(q.a, q.b, c) - q.a, fifth(q.a, q.b, c + 1) - q.a, off(m.h, (size_t)q.a * HC * H * 2), off(q.mix, (size_t)q.a * 128),
              off(m.xa, (size_t)q.a * H * 2), off(m.x2, (size_t)q.a * 256));
    };
    // A sum on its way beside another slice's kernels. Those have four places for its two steps; it takes the ones where its rows
    // should have arrived, for the launches behind them wait too.
    Sum late{};
    int late_step = 0;                                       // 1: sent, 2: added
    auto beside = [&](int place) {
        if (late_step == 1 && place >= 1 + late.kind) add(late), late_step = 2;
        else if (late_step == 2 && place >= 2 + 2 * late.kind) apply(late), late_step = 0;
    };
    auto finish = [&] {
        if (late_step == 1) add(late), r.barrier(), late_step = 2;
        if (late_step == 2) apply(late), r.barrier(), late_step = 0;
    };
    auto whole = [&](const Sum& q) { finish(), add(q), r.barrier(), apply(q), r.barrier(); };

    r.copy(m.hdr, s.hdr, sizeof(PreHdr) * kHdrs);
    r.copy(m.cs, s.cs, (2 * (size_t)P::PR + 1) * 256);
    r.run("tp5p_fnv", 40, 1, 1, L[0][c].fna, fv(0));
    if (emb_vram) {
        // The row boxes are free here: every card had taken its last rows when the threads of the chunk before were joined. Card 4 has
        // a box of its own, for no partial of it holds back the first sum's rows.
        const std::array<void*, NC> box{p.C[0].rowbox, p.C[1].rowbox, p.C[2].rowbox, p.C[3].rowbox, p.C[4].emb};
        emb_send(r, c, s.tok, n, box);
        r.run("tp5_emb_take", 5u * (uint32_t)n, 1, 1, hst, B[c].st, box[c], emb0[1], err, m.h, m.xa, m.x2, n);
    } else {
        r.run("tp5_begin", 5u * (uint32_t)n, 1, 1, hst, B[c].st, m.emb, m.h, m.xa, m.x2, n);
    }
    r.barrier();
    void* pm = m.one;
    Src src;
    auto rows = [&](void* b, int f, size_t bytes) { return off(b, (size_t)f * bytes); };
    auto hdr = [&](int i) { return off(m.hdr, sizeof(PreHdr) * i); };
    void* ha = hdr(kHdrs - 1);
    for (int l = 0; l < opt.layers; ++l) {
        auto& y = L[l][c];
        const int fk = s.fk[l], ff = s.ff[l], nf = n - ff, ra = ratio_of(l), li = engram_of(l);
        if (kv_src(l)) src = y.src;
        if (fk == n && !nf && !kv_src(l)) break;
        void* cs = ra ? cc : cm;
        void* csg = ra == 2 ? cl : cc;
        if (li >= 0) {
            finish();
            while (s.ready.load(std::memory_order_acquire) < li + 2) {
                if (p.failed) throw std::runtime_error("tp5: the Engram rows did not arrive");
                std::this_thread::yield();
            }
            r.run("tp5_eg_rows", 24u * (uint32_t)n, 1, 1, m.cod[li], m.sca[li], m.er);
            r.barrier();
            if (li == 1) r.signal(m.idle);
            r.group("tp5p_rotin", 192);
            r.run("tp5p_rotin", 4, up8(n), 1, m.er, 6144, 2, m.x2, y.nwa, (void*)y.eg.suh, 12, 48, m.A, m.asum, n, kNormEps);
            r.barrier();
            for (int h = 0; h < 2; ++h) {         // 63 MB of fp16: in two halves
                Lin w = y.eg;
                w.w += (uint64_t)h * 20 * w.tile_words * 4, w.svh += (uint64_t)h * 20 * 256;
                unpack(w, 20, 48, m.wd);
                r.barrier();
                gemm(w, m.wd, 20, 0, 12, 4, n, 3, cs, H, (float*)m.part + h * 2560);
                r.barrier();
            }
            if (c < 4) {
                r.run("tp5_eg_gate", (uint32_t)n, 1, 1, m.h, m.part, 1, 0, y.wqk, m.gate, c, kNormEps);
                r.barrier();
            }
            r.run("tp5p_eg_send", c == 4 ? 5u * (uint32_t)n : up8(n), 1, 1, m.part, m.gate, n, c, p.C[0].rowbox, p.C[1].rowbox, p.C[2].rowbox, p.C[3].rowbox, p.C[4].rowbox,
                  p.C[0].gatebox, p.C[1].gatebox, p.C[2].gatebox, p.C[3].gatebox, p.C[4].gatebox);
            r.barrier();
            r.run("tp5p_eg_gates", (uint32_t)(n + 1) / 2, 1, 1, m.gate, n, c, m.gatebox, err, m.gates);
            r.barrier();
            r.run("tp5p_eg_apply", 5u * (uint32_t)n, 1, 1, m.part, m.gates, n, c, m.rowbox, err, m.h, pm, m.xa, m.x2);
            r.barrier();
        }
        if (dspark && l >= NL - NM) {                 // DSpark reads the inputs of the last three layers at the last 128 rows
            const int t0 = std::max(end - 128, pos0), k = pos0 + n - t0;
            if (k > 0) finish(), r.run("tp5_tap", 5u * (uint32_t)k, 1, 1, rows(m.h, t0 - pos0, HC * H * 2), rows(m.tap, t0 - (end - 128), 3 * H * 2), l - (NL - NM), k);
        }
        // Attention in slices of rows [lo, hi): the sum of one travels while the next is computed.
        unpack_attention(l);
        for (int i = 0, base = 0; i < SL && s.cut[l][i] < n; ++i) {
            const int lo = s.cut[l][i], hi = s.cut[l][i + 1];
            const int ks = std::max(fk, lo), as = std::max(ff, lo), nk = std::max(hi - ks, 0), na = std::max(hi - as, 0);      // window rows, attention rows
            const int ns = kv_src(l) ? hi - lo : 0;                                                                              // rows for the compressor
            void *hk = hdr((l * SL + i) * 2), *hs = hdr((l * SL + i) * 2 + 1), *xs = rows(m.xa, as, H * 2), *x2s = rows(m.x2, as, 256);
            if (na) r.run("tp5p_mix1", 5, up8(na), 1, rows(m.h, as, HC * H * 2), fv(l & 1), rows(m.mp, as, 5120), na);
            if (!i) {
                r.run("tp5p_fnv", 40, 1, 1, y.fnf, fv(2));
                if (l + 1 < opt.layers) r.run("tp5p_fnv", 40, 1, 1, L[l + 1][c].fna, fv((l + 1) & 1));
            }
            if (c < 4) {
                if (nk) {
                    if (!i) r.run("tp5p_window", 8, 1, 1, y.win, m.lin, pos0, n, 0);
                    rotin(rows(m.xa, ks, H * 2), H, 1, rows(m.x2, ks, 256), y.nwa, y.wkv, 10, 4, 0, nk);
                }
                if (na) rotin(xs, H, 1, x2s, y.nwa, y.wqa, 10, 4, 1, na);
                r.barrier();
                if (nk) gemm(y.wkv, u.kv, 4, 0, 10, 4, nk, 3, cs, HD, m.kv);
                if (na) gemm(y.wqa, u.qa, 10, 1, 10, 4, na, 0, cs, QL, rows(m.qa, as, QL * 2));
                if (na && y.iwp) r.run("tp5_route_score", 2, up8(na), 1, xs, x2s, y.nwa, y.iwp, rows(m.iw, as, 2048), na, 1, kNormEps);
                r.barrier();
                if (nk) r.run("tp5_kvwin", (uint32_t)nk, 1, 1, m.kv, 1, 0, y.kn, hk, rows(cs, ks, 256), m.lin, pos0 - 128, 0x7FFFFFFF, kNormEps);
                if (ns) {
                    void *xl = rows(m.xa, lo, H * 2), *x2l = rows(m.x2, lo, 256), *cg = rows(csg, lo, 256);
                    if (y.ckv) rotin(xl, H, 1, x2l, y.nwa, y.ckv, 10, 4, 0, ns);
                    else r.run("tp5_route_score", HD / 16, up8(ns), 1, xl, x2l, y.nwa, y.cwb, m.ckv, ns, 2, kNormEps);
                    if (y.cgate) rotin(xl, H, 1, x2l, y.nwa, y.cgate, 10, 4, 1, ns);
                    else if (y.cgb) r.run("tp5_route_score", HD / 16, up8(ns), 1, xl, x2l, y.nwa, y.cgb, m.cg, ns, 2, kNormEps);
                    r.barrier();
                    if (y.ckv) gemm(y.ckv, u.ckv, 4, 0, 10, 4, ns, 3, cs, HD, m.ckv);
                    if (y.cgate) gemm(y.cgate, u.cg, 4, 1, 10, 4, ns, 3, cs, HD, m.cg);
                    r.barrier();
                    r.run("tp5_latent", (uint32_t)ns, 1, 1, m.ckv, 1, m.cg, 1, 0, y.cn, hs, cg, ra, src.raw, m.lat, src.kc, src.ks, src.k8, kNormEps);
                    r.barrier();
                    r.run("tp5_ixkey", (uint32_t)ns, 1, 1, m.lat, y.iwk, y.ikn, hs, cg, ra, src.ic, src.is, kNormEps);
                }
                r.barrier();
                if (nk && hi == n) r.run("tp5p_window", 8, 1, 1, y.win, m.lin, pos0, n, 1);
            }
            if (!na) { r.barrier(); continue; }
            if (c < 4) {
                void* qs = rows(m.qa, as, QL * 2);
                rotin(qs, QL, 3, m.x2, y.qn, y.wqb, 10, 1, 0, na);
                if (y.iwp) rotin(qs, QL, 3, m.x2, y.qn, y.iwqb, 10, 1, 1, na);
                r.barrier();
                gemm(y.wqb, u.qb, 64, 0, 5, 2, na, 1, rows(cs, as, 256), 8192, rows(m.q, as, 16384));
                if (y.iwp) gemm(y.iwqb, u.iqb, 32, 1, 5, 2, na, 2, rows(cs, as, 256), 4096, rows(m.qi, as, 8192));
            }
            r.run("tp5_mix2", (uint32_t)na, 1, 1, rows(m.mp, as, 5120), y.sba, rows(m.mixa, as, 128), kNormEps, kHcEps, kSinkhorn);
            beside(1);
            r.barrier();
            if (c < 4) {
                if (y.iwp) {
                    const float ws = (float)(std::pow(128.0, -0.5) * std::pow(32.0, -0.5));
                    const int all = (pos0 + n) / ra, vis = (pos0 + hi) / ra, st_ = std::max(1024, (all + 1023) & ~1023);
                    const int bs = std::min(P::PR, (int)(p.score_bytes / 2 / st_) & ~7);
                    if (bs < 8) throw std::runtime_error("tp5: index scratch too small");
                    r.group("tp5_ixselect", all > 16384 ? 512 : 256);
                    for (int f = as; f < hi; f += bs) {
                        const int k = std::min(bs, hi - f);
                        void* kp = rows(m.keep, f, (size_t)st_ / 64);
                        r.run("tp5p_ixscore", (uint32_t)std::clamp(vis / 256 + 1, 1, 32), up8(k), 1, m.qi, m.iw, src.ic, src.is, ha, ra, f, k, st_, ws, m.score);
                        r.barrier();
                        if (l == 20) {
                            r.run("tp5_ixblocks", 4, (uint32_t)k, 1, m.score, ha, ra, f, st_, m.bk);
                            r.barrier();
                            r.run("tp5_ixselect", (uint32_t)k, 1, 1, m.bk, kp, ha, ra, f, st_, 2048, 2, m.topk);
                            r.barrier();
                        }
                        r.run("tp5_ixselect", (uint32_t)k, 1, 1, m.score, kp, ha, ra, f, st_, 512, l > 20 ? 1 : 0, m.topk);
                        r.barrier();
                    }
                }
                const int vis = ra ? (pos0 + hi) / ra : 0;
                void *qf = rows(m.q, as, 16384), *wf = rows(m.lin, as, 1024), *tf = rows(m.topk, as, 2048), *cf = rows(cs, as, 256);
                if ((size_t)vis > (src.k8 ? p.att_rows / 2 : p.att_rows)) {
                    r.run(src.k8 ? "tp5p_att84" : "tp5p_att4", (uint32_t)na, 1, 1, qf, wf, src.kc, src.ks, src.k8, tf, pos0 + as, 1, y.sink, cf, m.o);
                } else {
                    void* keys = src.k8 ? rows(m.A, (int)(p.att_rows / 2), 1024) : m.A;
                    if (ra) r.run("tp5p_kvdec", (uint32_t)(vis + 15) / 16, 1, 1, src.kc, src.ks, src.k8, vis, m.A, keys), r.barrier();
                    r.run("tp5p_att", (uint32_t)na, 1, 1, qf, wf, m.A, keys, tf, pos0 + as, (int)(ra != 0), y.sink, cf, m.o);
                }
                beside(2);
                r.barrier();
                for (int g = 0; g < 2; ++g) rotin((uint16_t*)m.o + g * 4096, 8192, 4, m.x2, y.qn, y.woa[g], 8, 4, g, na);
                r.barrier();
                for (int g = 0; g < 2; ++g) gemm(y.woa[g], u.oa[g], 8, g, 8, 4, na, 0, cs, 2048, (uint16_t*)m.wa + g * OL);
                beside(3);
                r.barrier();
                rotin(m.wa, 2048, 2, m.x2, y.qn, y.wob, 4, 4, 0, na);
                r.barrier();
                gemm(y.wob, u.ob, 40, 0, 4, 4, na, 3, cs, H, m.part);
                beside(4);
                r.barrier();
                pack(l, 0, i, as, hi, as);
            }
            const Sum q{l, 0, i, as, hi, base, m.mixa};
            base += (hi - as + 4) / 5 + 1;
            finish();                                         // one sum at a time is on its way
            send(q, i);
            if (hi < n) late = q, late_step = 1;
            else whole(q);
        }
        if (!nf) continue;
        void *xf = rows(m.xa, ff, H * 2), *x2f = rows(m.x2, ff, 256), *hf = rows(m.h, ff, HC * H * 2);

        // experts
        r.run("tp5p_mix1", 5, up8(nf), 1, hf, fv(2), m.mp, nf);
        if (c == 0) {
            r.run("tp5p_route", E / 64, up8(nf), 1, xf, x2f, y.nwf, y.gate, m.rs, nf, kNormEps);
            r.barrier();
            r.run("tp5p_pick", up8(nf), 1, 1, m.rs, y.bias, nf, E, TOPK, 1.5f, p.oi, p.ow);
        }
        r.barrier();
        r.run("tp5_mix2", (uint32_t)nf, 1, 1, m.mp, y.sbf, rows(m.mixf, ff, 128), kNormEps, kHcEps, kSinkhorn);
        if (c == 0) {
            const auto t0 = std::chrono::steady_clock::now();
            r.barrier();
            r.drain();
            const auto t1 = std::chrono::steady_clock::now();
            if (*(volatile int*)err) throw std::runtime_error("tp5: card 0 waited in vain for card " + std::to_string(*(int*)err - 1));
            pre_plan(nf);
            const auto t2 = std::chrono::steady_clock::now();
            p.t_wait += std::chrono::duration<double>(t1 - t0).count(), p.t_route += std::chrono::duration<double>(t2 - t1).count();
            p.plan_ready.store(l + 1, std::memory_order_release);
        } else {
            while (p.plan_ready.load(std::memory_order_acquire) != l + 1) {
                if (p.failed) throw std::runtime_error("tp5: another card failed");
                __builtin_ia32_pause();
            }
        }
        r.copy(m.lists, p.lists, p.lists_used);
        r.barrier();
        // Three batches overlap, each a stage behind the other: gate / up of one beside the inputs of the next and the down
        // projection of the last. The cores that are done with one kernel start on the other.
        const int nb_ = (int)p.batches.size();
        void *A_[2] = {m.A, m.A2}, *asa_[2] = {m.asa, m.asa2}, *act_[2] = {m.act, m.act2}, *asm_[2] = {m.asum, m.asm2};
        auto rot = [&](int i) {
            if (i < nb_) r.run("tp5p_rot", 2, up8(p.batches[i].pn), 1, xf, x2f, y.nwf, off(m.lists, P::kPair), p.batches[i].p0, y.tab, A_[i & 1], asa_[i & 1], kNormEps);
        };
        auto gu = [&](int i) {
            if (i >= nb_) return;
            const auto& b = p.batches[i];
            if (b.cw) r.run("tp5p_gu64", 1, (uint32_t)b.cw, 1, m.lists, b.c0, b.p0, y.tab, A_[i & 1], asa_[i & 1], act_[i & 1], asm_[i & 1]);
            if (b.cn > b.cw) r.run("tp5p_gu", 1, (uint32_t)(b.cn - b.cw), 1, m.lists, b.c0 + b.cw, b.p0, y.tab, A_[i & 1], asa_[i & 1], act_[i & 1], asm_[i & 1]);
        };
        auto down = [&](int i, void* out) {
            const auto& b = p.batches[i];
            if (b.cw) r.run("tp5p_down64", 40, (uint32_t)b.cw, 1, m.lists, b.c0, b.p0, off(m.lists, P::kPw), y.tab, act_[i & 1], asm_[i & 1], out);
            if (b.cn > b.cw) r.run("tp5p_down", 40, (uint32_t)(b.cn - b.cw), 1, m.lists, b.c0 + b.cw, b.p0, off(m.lists, P::kPw), y.tab, act_[i & 1], asm_[i & 1], out);
        };
        rot(0);
        r.barrier();
        gu(0), rot(1);
        r.barrier();
        for (const auto& a : p.accs) {
            for (int i = a.b0; i < a.b1; ++i) {
                const auto& b = p.batches[i];
                gu(i + 1);
                down(i, off(m.y, (size_t)(b.p0 - a.p0) * H * 2));
                rot(i + 2);
                r.barrier();
            }
            r.run("tp5p_acc", 5u * (uint32_t)nf, 1, 1, m.y, off(m.lists, a.at), off(m.lists, a.list), a.p0, (int)(a.p0 == 0), m.part, nf);
            r.barrier();
        }
        // the next layer starts with its first slice as soon as that has its sum
        pack(l, 1, 0, ff, n, ff);
        const int c2 = l + 1 < opt.layers ? s.cut[l + 1][1] : n;
        const Sum q{l, 1, 0, ff, c2, 0, m.mixf};
        send(q, 0);
        if (l + 1 < opt.layers && engram_of(l + 1) < 0) unpack_attention(l + 1);      // meanwhile
        whole(q);
        if (c2 < n) late = {l, 1, 1, c2, n, (c2 - ff + 4) / 5 + 1, m.mixf}, late_step = 1, send(late, 0);
        pm = m.mixf;
    }
    finish();
    r.barrier();
    if (opt.layers <= 14) r.signal(m.idle);
    r.drain();
    if (opt.timed_prefill) r.read_times(true);
    if (*(volatile int*)err) throw std::runtime_error("tp5: card " + std::to_string(c) + " waited in vain for card " + std::to_string(*(int*)err - 1));
}

// Rows [pos0, pos0 + n) of the prompt into the KV. No logits: the caller runs the prompt's last token through step().
bool DeepseekV41Tp5::Impl::prefill(const int32_t* tok, int n, int pos0, int chunk, const std::function<bool()>& abort) {
    auto& p = *pre;
    chunk = std::clamp(chunk, 128, (int)Pre::PR) & ~1;
    const int end = pos0 + n;
    const auto begin = std::chrono::steady_clock::now();
    std::vector<std::pair<int, int>> cut;
    for (int a = 0; a < n; a += chunk) cut.push_back({a, std::min(chunk, n - a)});
    // One thread prepares the chunks in order, one ahead of the cards. A chunk starts with its first Engram layer's rows: the
    // rows of layer 14 come while the layers before it run.
    std::exception_ptr err;
    std::mutex mu;
    auto fail = [&] {
        p.failed = true;
        std::lock_guard lk(mu);
        if (!err) err = std::current_exception();
    };
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    p.failed = false;
    for (auto& s : p.hs) s.ready = 0;
    std::thread feeder([&] {
        try {
            for (int i = 0; i < (int)cut.size(); ++i) {
                while (done.load(std::memory_order_acquire) < i - 1 && !stop) std::this_thread::sleep_for(std::chrono::microseconds(100));
                if (stop) return;
                pre_prepare(i & 1, tok + cut[i].first, pos0 + cut[i].first, cut[i].second, end, i == 0, [&, i] {
                    for (auto& m : p.C) {      // the upload buffers are free once the chunk before has passed layer 14
                        while (i && zeEventQueryStatus(m.idle) == ZE_RESULT_NOT_READY) {
                            if (stop) return false;
                            std::this_thread::sleep_for(std::chrono::microseconds(50));
                        }
                        tp5::zck(zeEventHostReset(m.idle), "flag reset");
                    }
                    return true;
                });
            }
        } catch (...) { fail(); }
    });
    bool aborted = false;
    for (int i = 0; i < (int)cut.size() && !p.failed; ++i) {
        if (abort && abort()) { aborted = true; break; }
        auto& s = p.hs[i & 1];
        while (s.ready.load(std::memory_order_acquire) < 1 && !p.failed) std::this_thread::yield();
        if (p.failed) break;
        p.plan_ready = 0;
        for (auto e : p.ev) tp5::zck(zeEventHostReset(e), "event reset");
        std::vector<std::thread> t;
        for (int c = 0; c < NC; ++c)
            t.emplace_back([&, c] { try { pre_run(i & 1, c, end); } catch (...) { fail(); } });
        for (auto& x : t) x.join();
        while (s.ready.load(std::memory_order_acquire) < 3 && !p.failed) std::this_thread::yield();
        s.ready = 0;
        done.store(i + 1, std::memory_order_release);
        if (opt.timed_prefill) std::fprintf(stderr, "[tp5] chunk %d done %.1f ms after the start\n", i, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
    }
    stop = true;
    feeder.join();
    if (err) std::rethrow_exception(err);
    if (aborted) return false;
    if (!dspark) return true;
    // the draft layers' window: the projected taps of the last 128 rows, eight at a time
    for (int a = std::max(end - 128, pos0); a < end; a += SM) {
        const int k = std::min(SM, end - a);
        const int32_t zero[SM] = {};
        fill_rows(hst, hemb, zero, SM, a);
        for (int c = 0; c < NC; ++c) rt->put(c, B[c].tap, (char*)p.C[c].tap + (size_t)(a - (end - 128)) * 3 * H * 2, (size_t)k * 3 * H * 2);
        run(ingest);
    }
    return true;
}
