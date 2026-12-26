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
struct PreChunk { int e, m, p0, pad; };
struct PreBatch { int c0, cw, cn, p0, pn; };                   // chunks [c0, c0 + cw) of up to 64 rows, [c0 + cw, c0 + cn) of up to 32
struct PreAcc { int b0, b1, p0, p1; size_t at, list; };      // batches [b0, b1), pairs [p0, p1)

struct DeepseekV41Tp5::Impl::Pre {
    static constexpr int PR = 2048, PB = 2048, CB = 64, MAXC = 2048, MAXP = PR * 7 + 8 * (E + 1), MAXB = 48;
    struct CardMem {
        void *h, *xa, *x2, *mp, *mixa, *mixf, *one, *part, *A, *A2, *asum, *y, *act, *act2, *asa, *asa2, *asm2, *rs, *lists, *hdr, *cs, *tap;
        void *qa, *kv, *ckv, *cg, *q, *qi, *iw, *o, *wa, *lat, *score, *keep, *bk, *topk, *lin, *er, *gate, *gates, *wd, *fv;
        void *sumbox, *rowbox, *gatebox;
        void *emb, *cod[2], *sca[2];      // the chunk's inputs, uploaded while the chunk before it runs (emb: only from host memory)
        ze_event_handle_t idle;           // the last chunk has read them
        std::unique_ptr<Rec> r;
    };
    std::array<CardMem, NC> C{};
    struct HostSet {                      // one chunk's inputs, prepared while the chunk before it runs
        PreHdr* hdr;                      // [NL][kv rows, full rows]
        float* cs;                        // main [PR][64], compressed [1 + PR][64] (the first row belongs to pos0 - 1)
        uint16_t* emb;
        int* tok;
        uint8_t *cod[2], *sca[2];
        int pos0 = 0, n = 0;
        std::atomic<int> ready{0};        // 1: embeddings, 2, 3: the rows of the first, second Engram layer
        std::array<int, NL + 1> fk{}, ff{};
    } hs[2];
    int* oi;
    float* ow;
    uint8_t* lists;                       // PreChunk[MAXC], int2 pair[MAXP], float pw[MAXP], then at / list of the batches
    size_t lists_cap = 0, lists_used = 0;
    static constexpr int YP = 8192;       // pairs whose outputs fit in m.y: then they are added to the rows' sums
    static constexpr size_t kPair = MAXC * sizeof(PreChunk), kPw = kPair + MAXP * 8, kAt = kPw + MAXP * 4;
    std::vector<PreBatch> batches;
    std::vector<PreAcc> accs;
    static constexpr size_t kWd = (size_t)(PB + 32) * 4 * H;      // unpacked weights: two slots, 21 MB apart
    size_t att_rows = 0;                  // latents that fit in the attention's scratch memory
    size_t score_bytes = kWd;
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
    for (auto& s : p.hs) {
        s.hdr = (PreHdr*)rt->host(sizeof(PreHdr) * 2 * NL);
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
        p.att_rows = (na + R * H * 4) / 1024 - 16;
        m.A = d(na + R * H * 4), m.part = (char*)m.A + na,      // one block: the attention's decoded latents take both
        m.asum = d(4 * R * 16), m.act = d((size_t)(P::PB + 32) * 1024), m.asa = d((size_t)P::PB * 16), m.asa2 = d((size_t)P::PB * 16), m.asm2 = d((size_t)P::PB * 16), m.act2 = d((size_t)(P::PB + 32) * 1024), m.rs = d(R * 512 * 4);
        m.lists = d(p.lists_cap), m.hdr = d(sizeof(PreHdr) * 2 * NL), m.cs = d((2 * R + 1) * 64 * 4), m.tap = d((size_t)128 * 3 * H * 2);
        m.gate = d(R * 4), m.gates = d(R * 16), m.fv = d((size_t)3 * 40 * 32 * 384 * 4);
        // y (experts) and er (Engram rows) are never alive together with the attention buffers
        m.q = d(std::max(R * (8192 + 4096 + 8192) * 2, (size_t)P::YP * H * 2)), m.y = m.q, m.er = m.q;
        m.wd = d(P::kWd), m.A2 = m.wd;       // decoded dense weights; the second batch of the experts
        if (c < 4) {
            m.qa = d(R * QL * 2), m.kv = d(R * HD * 4), m.ckv = d(R * HD * 4), m.cg = d(R * HD * 4), m.qi = (char*)m.q + R * 8192 * 2, m.iw = m.rs;
            m.o = (char*)m.qi + R * 4096 * 2, m.wa = m.qi, m.lat = d(R * HD * 2), m.score = m.wd;
            m.keep = d(R * (cap / 8)), m.bk = d(p.score_bytes / 8), m.topk = d(R * 512 * 4), m.lin = d((R + 128) * 1024);
        }
        const size_t sb = (size_t)NC * 410 * 40 * 256, rb = R * 40 * 256, gb = (size_t)4 * R * 256;
        m.sumbox = rt->mailbox(c, sb), m.rowbox = rt->mailbox(c, rb), m.gatebox = rt->mailbox(c, gb);
        rt->fill(c, m.sumbox, 0xFFFFFFFFu, sb), rt->fill(c, m.rowbox, 0xFFFFFFFFu, rb), rt->fill(c, m.gatebox, 0xFFFFFFFFu, gb);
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
        s.hdr[2 * l] = {pos0 + s.fk[l], n - s.fk[l], {}};
        s.hdr[2 * l + 1] = {pos0, n, {}};
    }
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
    if (std::getenv("TP5_FILL")) {      // DEBUG
        int c64 = 0, n64 = 0, c96 = 0, n96 = 0, c128 = 0, n128 = 0, c256 = 0, n256 = 0, zero = 0;
        for (int e = 0; e < E; ++e) { const int k = cnt[e], q = (k + 31) / 32; zero += !k; if (k > 64) c64 += q, ++n64; if (k > 96) c96 += q, ++n96; if (k > 128) c128 += q, ++n128; if (k > 256) c256 += q, ++n256; }
        std::fprintf(stderr, "fill n %d chunks %d pairs %d batches %zu unused %d | >64: %d in %d >96: %d in %d >128: %d in %d >256: %d in %d\n", n, nc, np, p.batches.size(), zero, n64, c64, n96, c96, n128, c128, n256, c256);
    }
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
    auto unp = [&](int slot) { return off(m.wd, (size_t)slot * (21u << 20)); };
    // staged input of a dense projection and its tiles
    auto rotin = [&](const void* in, int stride, int mode, const void* x2, const void* nw, const Lin& w, int kbs, int ksl, int slot, int rows) {
        r.group("tp5p_rotin", (uint32_t)kbs * 16);
        r.run("tp5p_rotin", (uint32_t)ksl, up8(rows), 1, in, stride, mode, x2, nw, (void*)w.suh, kbs, kbs * ksl, off(m.A, (size_t)slot * P::PR * H * 2), off(m.asum, (size_t)slot * P::PR * 16), rows, kNormEps);
    };
    auto gemm = [&](const Lin& w, int tiles, int slot, int kbs, int ksl, int rows, int post, const void* cs, int stride, void* out) {
        r.run("tp5p_gemm", (uint32_t)(rows + 255) / 256, (uint32_t)(tiles + 1) / 2, 1, unp(slot), (void*)w.svh, off(m.A, (size_t)slot * P::PR * H * 2), kbs * ksl, tiles, rows, post, cs, stride, out);
    };
    // the projection's weights as fp16 pairs, beside its staged input
    auto unpack = [&](const Lin& w, int tiles, int nb, int slot) { r.run("tp5p_unpack", (uint32_t)tiles, (uint32_t)(nb + 3) / 4, 1, (void*)w.w, w.tile_words, w.bits, nb, unp(slot)); };
    // the five-card sum of m.part (rows [0, k)) into rows [f, f + k) of the residual
    auto sum5 = [&](int f, int k, int mute4, void* mix) {
        void *h = off(m.h, (size_t)f * HC * H * 2), *xa = off(m.xa, (size_t)f * H * 2), *x2 = off(m.x2, (size_t)f * 256);
        if (!(mute4 && c == 4)) r.run("tp5p_send", 5u * (uint32_t)k, 1, 1, m.part, k, c, p.C[0].sumbox, p.C[1].sumbox, p.C[2].sumbox, p.C[3].sumbox, p.C[4].sumbox);
        r.run("tp5p_own", 5u * (uint32_t)((k + 4) / 5), 1, 1, m.part, k, c, mute4, m.sumbox, p.C[0].rowbox, p.C[1].rowbox, p.C[2].rowbox, p.C[3].rowbox, p.C[4].rowbox, err, h, mix, xa, x2);
        r.run("tp5p_recv", 5u * (uint32_t)k, 1, 1, k, c, m.rowbox, err, h, mix, xa, x2);
        r.barrier();
    };

    r.copy(m.hdr, s.hdr, sizeof(PreHdr) * 2 * NL);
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
    for (int l = 0; l < opt.layers; ++l) {
        auto& y = L[l][c];
        const int fk = s.fk[l], ff = s.ff[l], nk = n - fk, nf = n - ff, ra = ratio_of(l), li = engram_of(l);
        if (kv_src(l)) src = y.src;
        const int ns = kv_src(l) ? n : 0;             // rows for the compressor
        if (!nk && !nf && !ns) break;
        void *hk = off(m.hdr, sizeof(PreHdr) * 2 * l), *ha = off(hk, sizeof(PreHdr));
        void* cs = ra ? cc : cm;
        void* csg = ra == 2 ? cl : cc;
        auto rows = [&](void* b, int f, size_t bytes) { return off(b, (size_t)f * bytes); };
        void *xf = rows(m.xa, ff, H * 2), *x2f = rows(m.x2, ff, 256), *hf = rows(m.h, ff, HC * H * 2);
        if (li >= 0) {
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
                unpack(w, 20, 48, 0);
                r.barrier();
                gemm(w, 20, 0, 12, 4, n, 3, cs, H, (float*)m.part + h * 2560);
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
            if (k > 0) r.run("tp5_tap", 5u * (uint32_t)k, 1, 1, rows(m.h, t0 - pos0, HC * H * 2), rows(m.tap, t0 - (end - 128), 3 * H * 2), l - (NL - NM), k);
        }
        if (nf) r.run("tp5p_mix1", 5, up8(nf), 1, hf, fv(l & 1), m.mp, nf);
        r.run("tp5p_fnv", 40, 1, 1, y.fnf, fv(2));
        if (l + 1 < opt.layers) r.run("tp5p_fnv", 40, 1, 1, L[l + 1][c].fna, fv((l + 1) & 1));
        if (c < 4) {
            if (nk) {
                r.run("tp5p_window", 8, 1, 1, y.win, m.lin, pos0, n, 0);
                rotin(rows(m.xa, fk, H * 2), H, 1, rows(m.x2, fk, 256), y.nwa, y.wkv, 10, 4, 0, nk);
                unpack(y.wkv, 4, 40, 0);
            }
            if (nf) rotin(xf, H, 1, x2f, y.nwa, y.wqa, 10, 4, 1, nf), unpack(y.wqa, 10, 40, 1);
            r.barrier();
            if (nk) gemm(y.wkv, 4, 0, 10, 4, nk, 3, cs, HD, m.kv);
            if (nf) gemm(y.wqa, 10, 1, 10, 4, nf, 0, cs, QL, rows(m.qa, ff, QL * 2));
            if (nf && y.iwp) r.run("tp5_route_score", 2, up8(nf), 1, xf, x2f, y.nwa, y.iwp, rows(m.iw, ff, 2048), nf, 1, kNormEps);
            r.barrier();
            if (nk) r.run("tp5_kvwin", (uint32_t)nk, 1, 1, m.kv, 1, 0, y.kn, hk, rows(cs, fk, 256), m.lin, pos0 - 128, 0x7FFFFFFF, kNormEps);
            if (ns) {
                if (y.ckv) rotin(m.xa, H, 1, m.x2, y.nwa, y.ckv, 10, 4, 0, n), unpack(y.ckv, 4, 40, 0);
                else r.run("tp5_route_score", HD / 16, up8(n), 1, m.xa, m.x2, y.nwa, y.cwb, m.ckv, n, 2, kNormEps);
                if (y.cgate) rotin(m.xa, H, 1, m.x2, y.nwa, y.cgate, 10, 4, 1, n), unpack(y.cgate, 4, 40, 1);
                else if (y.cgb) r.run("tp5_route_score", HD / 16, up8(n), 1, m.xa, m.x2, y.nwa, y.cgb, m.cg, n, 2, kNormEps);
                r.barrier();
                if (y.ckv) gemm(y.ckv, 4, 0, 10, 4, n, 3, cs, HD, m.ckv);
                if (y.cgate) gemm(y.cgate, 4, 1, 10, 4, n, 3, cs, HD, m.cg);
                r.barrier();
                r.run("tp5_latent", (uint32_t)n, 1, 1, m.ckv, 1, m.cg, 1, 0, y.cn, ha, csg, ra, src.raw, m.lat, src.kc, src.ks, kNormEps);
                r.barrier();
                r.run("tp5_ixkey", (uint32_t)n, 1, 1, m.lat, y.iwk, y.ikn, ha, csg, ra, src.ic, src.is, kNormEps);
            }
            r.barrier();
            if (nk) r.run("tp5p_window", 8, 1, 1, y.win, m.lin, pos0, n, 1);
        }
        if (!nf) { r.barrier(); continue; }
        if (c < 4) {
            void* qaf = rows(m.qa, ff, QL * 2);
            rotin(qaf, QL, 3, m.x2, y.qn, y.wqb, 10, 1, 0, nf), unpack(y.wqb, 64, 10, 0);
            if (y.iwp) rotin(qaf, QL, 3, m.x2, y.qn, y.iwqb, 10, 1, 1, nf), unpack(y.iwqb, 32, 10, 1);
            r.barrier();
            gemm(y.wqb, 64, 0, 5, 2, nf, 1, rows(cs, ff, 256), 8192, rows(m.q, ff, 16384));
            if (y.iwp) gemm(y.iwqb, 32, 1, 5, 2, nf, 2, rows(cs, ff, 256), 4096, rows(m.qi, ff, 8192));
        }
        r.run("tp5_mix2", (uint32_t)nf, 1, 1, m.mp, y.sba, m.mixa, kNormEps, kHcEps, kSinkhorn);
        r.barrier();
        if (c < 4) {
            if (y.iwp) {
                const float ws = (float)(std::pow(128.0, -0.5) * std::pow(32.0, -0.5));
                const int vis = (pos0 + n) / ra, st_ = std::max(1024, (vis + 1023) & ~1023);
                const int bs = std::min(P::PR, (int)(p.score_bytes / 2 / st_) & ~7);
                if (bs < 8) throw std::runtime_error("tp5: index scratch too small");
                r.group("tp5_ixselect", vis > 16384 ? 512 : 256);
                for (int f = ff; f < n; f += bs) {
                    const int k = std::min(bs, n - f);
                    void* kp = rows(m.keep, f, (size_t)st_ / 8);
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
            const int vis = ra ? (pos0 + n) / ra : 0;
            void *qf = rows(m.q, ff, 16384), *wf = rows(m.lin, ff, 1024), *tf = rows(m.topk, ff, 2048), *cf = rows(cs, ff, 256);
            if ((size_t)vis > p.att_rows) {
                r.run("tp5p_att4", (uint32_t)nf, 1, 1, qf, wf, src.kc, src.ks, tf, pos0 + ff, 1, y.sink, cf, m.o);
            } else {
                if (ra) r.run("tp5p_kvdec", (uint32_t)(vis + 15) / 16, 1, 1, src.kc, src.ks, vis, m.A), r.barrier();
                r.run("tp5p_att", (uint32_t)nf, 1, 1, qf, wf, m.A, tf, pos0 + ff, (int)(ra != 0), y.sink, cf, m.o);
            }
            r.barrier();
            for (int g = 0; g < 2; ++g) rotin((uint16_t*)m.o + g * 4096, 8192, 4, m.x2, y.qn, y.woa[g], 8, 4, g, nf), unpack(y.woa[g], 8, 32, g);
            r.barrier();
            for (int g = 0; g < 2; ++g) gemm(y.woa[g], 8, g, 8, 4, nf, 0, cs, 2048, (uint16_t*)m.wa + g * OL);
            r.barrier();
            rotin(m.wa, 2048, 2, m.x2, y.qn, y.wob, 4, 4, 0, nf), unpack(y.wob, 40, 16, 0);
            r.barrier();
            gemm(y.wob, 40, 0, 4, 4, nf, 3, cs, H, m.part);
            r.barrier();
        }
        sum5(ff, nf, 1, m.mixa);

        // experts
        r.run("tp5p_mix1", 5, up8(nf), 1, hf, fv(2), m.mp, nf);
        if (c == 0) {
            r.run("tp5p_route", E / 64, up8(nf), 1, xf, x2f, y.nwf, y.gate, m.rs, nf, kNormEps);
            r.barrier();
            r.run("tp5p_pick", up8(nf), 1, 1, m.rs, y.bias, nf, E, TOPK, 1.5f, p.oi, p.ow);
        }
        r.barrier();
        r.run("tp5_mix2", (uint32_t)nf, 1, 1, m.mp, y.sbf, m.mixf, kNormEps, kHcEps, kSinkhorn);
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
        sum5(ff, nf, 0, m.mixf);
        pm = m.mixf;
    }
    r.barrier();
    if (opt.layers <= 14) r.signal(m.idle);
    r.drain();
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
