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
constexpr int SL = 4, kHdrs = NL * SL * 2 + 2, kLast = 128, kSliceRows = 1000, kRouter = 4;      // a layer's attention runs in up to SL slices of rows
struct PreChunk { int e, m, p0, pad; };
struct PreBatch { int c0, cw, cn, p0, pn; };                   // chunks [c0, c0 + cw) of up to 64 rows, [c0 + cw, c0 + cn) of up to 32
struct PreItem { int kind, b, y; };                            // the shared expert's front rows, routed batch b, its other rows; first row of m.y
struct PreAcc { int last, p0, p1; size_t at, list; };          // sums the outputs of pairs [p0, p1), the items up to `last`, into the rows

struct DeepseekV41Tp5::Impl::Pre {
    static constexpr int PR = 2048, PB = 2048, CB = 64, MAXC = 2048, MAXP = PR * 7 + 8 * (E + 8), MAXB = 48;
    struct CardMem {
        void *h, *xa, *x2, *mp, *mixa, *mixf, *one, *part, *A, *asum, *y, *act, *act2, *asm2, *rs, *lists, *hdr, *cs, *tap;
        void *qa, *kv, *ckv, *cg, *q, *qi, *iw, *o, *wa, *lat, *score, *keep, *topk, *lin, *er, *gate, *gates, *wd, *fv;
        void* gatebox;
        void* shl;                        // the shared expert's lists
        void *inbox, *sbuf, *rbuf[2];     // the card sums: partials of the rows this card adds, its own partials, the finished rows
        ze_command_list_handle_t p2p;     // (attention, experts), and the copy engine's queue that carries them
        void *cod[2], *sca[2];            // the chunk's Engram rows, uploaded while the chunk before it runs
        ze_event_handle_t idle;           // the last chunk has read them
        std::unique_ptr<Rec> r;
    };
    std::array<CardMem, NC> C{};
    struct HostSet {                      // one chunk's inputs, prepared while the chunk before it runs
        PreHdr* hdr;                      // [NL][slice][window rows, compressor rows], [the draft layers' rows], [all rows]
        float* cs;                        // main [PR][64], compressed [1 + PR][64] (the first row belongs to pos0 - 1)
        int* tok;
        uint8_t* shl;                     // the shared expert's chunks, pairs (row = pair), weights, and 0 1 2 ..
        uint8_t *cod[2], *sca[2];
        int pos0 = 0, n = 0;
        std::atomic<int> ready{0};        // 1: tokens and lists, 2, 3: the rows of the first, second Engram layer
        std::array<int, NL + 1> fk{}, ff{};
        std::array<std::array<int, SL + 1>, NL> cut{};      // the layer's slices of rows: [cut[i], cut[i + 1])
    } hs[2];
    int* oi;
    float* ow;
    // PreChunk[MAXC], int2 pair[MAXP], float pw[MAXP], then at / list of the batches: of the layer being planned. Even and odd layers have
    // memory of their own, for a card may still copy a layer's lists while the next one's are begun.
    uint8_t *lists, *lists_of[2];
    size_t lists_cap = 0, lists_used = 0;
    static constexpr int YP = 8192;       // pairs whose outputs fit in m.y: then they are added to the rows' sums
    static constexpr size_t kPair = MAXC * sizeof(PreChunk), kPw = kPair + MAXP * 8, kAt = kPw + MAXP * 4;
    std::vector<PreBatch> batches;
    std::vector<PreItem> items;
    std::vector<PreAcc> accs;
    int nc = 0, np = 0;                   // chunks and pairs of the lists so far
    int mid = 0;                          // the sum after which the next layer's first rows are complete
    std::array<int, E> used{};            // pairs of an expert in the early batches
    static constexpr size_t kWd = (size_t)20 * 48 * 32768;        // the unpacked half of an Engram projection, or the draft layers' context's
    static constexpr size_t kAttW = (size_t)94 << 20;             // all of a layer's attention weights, unpacked
    size_t att_rows = 0;                  // latents that fit in the attention's scratch memory
    size_t score_bytes = 0;
    static constexpr size_t kGateBox = (size_t)4 * PR * 256;
    static constexpr size_t kShPair = 576, kShPw = kShPair + (PR + 64) * 8, kShId = kShPw + (PR + 64) * 4, kShl = kShId + (PR + 1) * 4;
    // events of the card sums: [layer, then the draft layers' context][attention, experts][slice][phase][card]
    enum { PACKED, SENT, ADDED, BACK, PHASES };
    static constexpr int IN5 = PR / 5 + 2 * SL + 2;      // rows of a chunk that one card adds, at most
    std::vector<ze_event_handle_t> ev;
    ze_event_handle_t& at(int l, int kind, int s, int phase, int card) { return ev[(((l * 2 + kind) * SL + s) * PHASES + phase) * NC + card]; }
    // after them: card 4 has routed a layer's rows (scores, picks); a card has the lists of a layer
    enum { SCORED, PICKED, PICKED_EARLY, ROUTED };
    static constexpr int kSumEv = (NL + 1) * 2 * SL * PHASES * NC, kListEv = 8, kEv = kSumEv + NL * ROUTED + NL * NC * kListEv;
    ze_event_handle_t& routed(int l, int step) { return ev[kSumEv + l * ROUTED + step]; }
    ze_event_handle_t& listed(int l, int card, int i) { return ev[kSumEv + NL * ROUTED + (l * NC + card) * kListEv + i]; }      // 0..3 early, 4..6 the rest, 7: applied
    std::atomic<int> plan_ready{0};       // 2 l + 1, 2 l + 2: items, batches, accs, nc and np hold the early, the whole plan of layer l
    std::atomic<int> taken{NC};           // cards that have read it: card 0 makes the next one only when all have
    std::array<std::atomic<int>, NC> where{};      // the layer that a card's thread is at
    std::atomic<bool> failed{false};
    double t_route = 0, t_wait = 0;
};

void DeepseekV41Tp5::Impl::pre_alloc() {
    using P = Pre;
    pre = std::make_unique<Pre>();
    auto& p = *pre;
    constexpr size_t R = P::PR;
    p.lists_cap = P::kAt + (size_t)P::MAXB * (R + 1) * 4 + (size_t)P::MAXP * 4;
    for (auto& b : p.lists_of) b = (uint8_t*)rt->host(p.lists_cap);
    p.lists = p.lists_of[0];
    p.oi = (int*)rt->host(R * 8 * 4), p.ow = (float*)rt->host(R * 8 * 4);
    p.ev = rt->shared_events(P::kEv, opt.timed_prefill);
    for (auto& s : p.hs) {
        s.hdr = (PreHdr*)rt->host(sizeof(PreHdr) * kHdrs);
        s.cs = (float*)rt->host((2 * R + 1) * 64 * 4), s.shl = (uint8_t*)rt->host(P::kShl);
        s.tok = (int*)rt->host(R * 4);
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
        const size_t a = c < 4 ? na : R * 6144 * 2;            // card 4 has no attention: an Engram projection's input is its largest
        m.A = d(a + R * H * 4), m.part = (char*)m.A + a,      // one block: the attention's decoded latents take both
        m.asum = d(4 * R * 16), m.act = d((size_t)(P::PB + 32) * 1024), m.asm2 = d((size_t)P::PB * 16), m.act2 = d((size_t)(P::PB + 32) * 1024), m.rs = d(R * 512 * 4);
        m.lists = d(p.lists_cap), m.hdr = d(sizeof(PreHdr) * kHdrs), m.cs = d((2 * R + 1) * 64 * 4), m.tap = d((size_t)128 * 3 * H * 2);
        m.shl = d(P::kShl), m.gate = d(R * 4), m.gates = d(R * 16), m.fv = d((size_t)3 * 40 * 32 * 384 * 4);
        // y (experts) and er (Engram rows) are never alive together with the attention buffers
        m.q = d(std::max(R * (8192 + 4096 + 8192) * 2, (size_t)P::YP * H * 2)), m.y = m.q, m.er = m.q;
        m.wd = d(c < 4 ? P::kAttW : P::kWd);
        if (c < 4) {
            m.qa = d(R * QL * 2), m.kv = d(R * HD * 4), m.ckv = d(R * HD * 4), m.cg = d(R * HD * 4), m.qi = (char*)m.q + R * 8192 * 2, m.iw = m.rs;
            m.o = (char*)m.qi + R * 4096 * 2, m.wa = m.qi, m.lat = d(R * HD * 2), m.score = m.A;
            m.keep = d(R * 2048 * 4), m.topk = d(R * 512 * 4), m.lin = d((R + 128) * 1024);
        }
        const size_t rb = R * 40 * 256, gb = P::kGateBox;
        m.inbox = rt->mailbox(c, (size_t)NC * P::IN5 * H * 2), m.sbuf = d(rb), m.p2p = rt->copy_list(c);
        for (auto& b : m.rbuf) b = rt->mailbox(c, rb);
        m.gatebox = rt->mailbox(c, gb);
        rt->fill(c, m.gatebox, 0xFFFFFFFFu, gb);
        m.idle = rt->flag(c);
        for (int i = 0; i < 2; ++i) m.cod[i] = d(R * 24 * 256), m.sca[i] = d(R * 24 * 8);
        m.r = std::make_unique<Rec>(*rt, c, opt.timed_prefill, true);
    }
}

// The embedding table's columns, emb0[c] .. emb0[c + 1] from card c (plan_memory), and DSpark's Markov embedding. A card reads its columns
// from system memory when the table stays there: 2 KB a row.
void DeepseekV41Tp5::Impl::place_embeddings() {
    const uint8_t* embed = want("embed.weight", "BF16").data;
    const size_t mk = dspark ? (size_t)V / 4 * MR * 2 : 0;
    for (int c = 0; c < NC; ++c) {
        const size_t w = (size_t)(emb0[c + 1] - emb0[c]) * 256;
        std::vector<uint8_t> t(emb_vram ? (size_t)V * w : 0);
        uint8_t* to = emb_vram ? t.data() : (uint8_t*)rt->host((size_t)V * w);
        parallel(64, 16, [&](int, int i) {
            for (size_t r = (size_t)V * i / 64; r < (size_t)V * (i + 1) / 64; ++r) std::memcpy(to + r * w, embed + r * H * 2 + (size_t)emb0[c] * 256, w);
        });
        etab[c] = to;
        if (emb_vram) etab[c] = rt->dev(c, t.size()), rt->put(c, etab[c], t.data(), t.size());
        ebox[c] = rt->mailbox(c, emb_box());
        rt->fill(c, ebox[c], 0xFFFFFFFFu, emb_box());
        if (!dspark) continue;
        mrow[c] = zeros(c, MR * 2);
        if (c < 4) mtab[c] = rt->dev(c, mk), rt->put(c, mtab[c], mk_embed + (size_t)c * mk, mk);
    }
    st.drop_pages_prefix("embed.");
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
    need[NL] = end - 1;      // the prompt's last row goes to the head
    need[NL - 1] = end - 128;
    for (int l = NL - 2; l > 20; --l) need[l] = need[l + 1] - 127;
    if (opt.layers < NL) for (int l = 21; l < NL; ++l) need[l] = 0;      // tests of a truncated model keep every row
    auto rel = [&](int x) { return std::min(std::max(x - pos0, 0), n); };
    for (int l = 0; l < NL; ++l) {
        s.ff[l] = l < 20 ? 0 : rel(need[l + 1]);
        s.fk[l] = l < 20 ? 0 : l == 20 ? rel(need[21] - 127) : rel(need[l]);
        if (opt.layers < NL) s.ff[l] = s.fk[l] = 0;
        // The slices end at the same rows in every layer, multiples of 64: a chunk of the shared expert belongs to one slice.
        // The last layers, which see fewer rows, get another cut where those become few; the layer before has it too, for a layer's
        // first rows are ready early only when the one before it had them in a slice of their own.
        constexpr int kTail = 640;
        const int k = std::clamp(n / kSliceRows, 1, SL - 1);
        s.cut[l].fill(n);
        s.cut[l][0] = 0;
        int at = 1;
        for (int i = 1; i < k; ++i)
            if (const int x = (n * i / k + 63) & ~63; x >= s.ff[l] + 256 && x < n) s.cut[l][at++] = x;
        const int next = l < 20 || l + 1 >= NL ? s.ff[l] : rel(need[l + 2]), x = (n - kTail) & ~63;
        if (l >= 20 && x >= s.ff[l] + 256 && (at == 1 || s.cut[l][at - 1] < next + 256) && x > s.cut[l][at - 1]) s.cut[l][at++] = x;
        for (int i = 0; i < SL; ++i) {
            const int lo = s.cut[l][i], hi = s.cut[l][i + 1], f = std::max(s.fk[l], lo);
            s.hdr[(l * SL + i) * 2] = {pos0 + f, std::max(hi - f, 0), {}};
            s.hdr[(l * SL + i) * 2 + 1] = {pos0 + lo, hi - lo, {}};
        }
    }
    s.hdr[kHdrs - 1] = {pos0, n, {}};
    s.hdr[kHdrs - 2] = {std::max(end - kLast, pos0), pos0 + n - std::max(end - kLast, pos0), {}};
    {
        PreChunk* ck = (PreChunk*)s.shl;
        int *pr = (int*)(s.shl + Pre::kShPair), *id = (int*)(s.shl + Pre::kShId);
        float* pw = (float*)(s.shl + Pre::kShPw);
        for (int i = 0; i * 64 < n; ++i) ck[i] = {E, std::min(64, n - i * 64), i * 64, 0};
        for (int i = 0; i < (int)Pre::PR + 64; ++i) pr[2 * i] = i < n ? i : -1, pr[2 * i + 1] = E, pw[i] = 1.0f;
        for (int i = 0; i <= (int)Pre::PR; ++i) id[i] = i;
    }
    float *cm = s.cs, *cc = s.cs + (size_t)Pre::PR * 64;
    parallel(16, 16, [&](int, int w) {
        for (int r = n * w / 16; r < n * (w + 1) / 16; ++r) {
            if (tok[r] < 0 || tok[r] >= V) throw std::runtime_error("tp5: token id out of range");
            s.tok[r] = tok[r];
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
    if (first) {
        if (!idle()) return;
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
        if (li == 0 && !first && !idle()) return;
        if (on) each([&](int c, auto& m) { rt->send(c, m.cod[li], s.cod[li], (size_t)n * 24 * 256), rt->send(c, m.sca[li], s.sca[li], (size_t)n * 24 * 8); });
        each([&](int c, auto&) { rt->sent(c); });
        s.ready.store(li + 2, std::memory_order_release);
    }
    if (opt.timed_prefill) std::fprintf(stderr, "[tp5] rows %d..: prepared in %.1f ms\n", pos0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

// The routing of a layer becomes lists of pairs (row, expert), sorted into decode chunks (one expert, up to 64 or 32 rows) and batches
// of at most PB pairs and CB groups of tp5p_gu: as many as run at once, a 65th would take as long as the 64. A chunk of 64 rows takes
// the room of two. Experts with more than 32 rows (a few dozen hold most of the pairs) go into the large ones, which decode a weight
// half as often a row. Rows count from the layer's first one here.
//
// The order of the chunks hides the card sums. Full chunks of rows [0, s0) can run before the last slice of the attention has its sum:
// plan_early finds them as soon as those rows are routed. Chunks of rows from c2 on do not hold up the next layer's first slice: the
// last batch is made of them. The shared expert's rows are items of the same sequence, with lists of their own (HostSet::shl): the
// first `front` outputs are its rows [-shift, s0), the last ones its rows [s0, n).
void DeepseekV41Tp5::Impl::plan_early(int front, int shift, int s0, bool any) {
    using P = Pre;
    auto& p = *pre;
    PreChunk* ck = (PreChunk*)p.lists;
    struct I2 { int x, y; };
    I2* pair = (I2*)(p.lists + P::kPair);
    float* pw = (float*)(p.lists + P::kPw);
    p.batches.clear(), p.items.clear(), p.accs.clear(), p.used.fill(0);
    p.nc = 0, p.np = front;
    for (int i = 0; i < front; ++i) { const int r = i - shift; pair[i] = {r >= 0 && r < s0 ? r : -1, E}; }
    p.items.push_back({0, 0, 0});
    if (!any) return;
    std::array<int, E> cnt{}, first{}, seen{};
    for (int i = 0; i < s0 * TOPK; ++i) ++cnt[p.oi[i]];
    int full = 0;
    for (int e = 0; e < E; ++e) full += cnt[e] / 64;
    constexpr int B = P::CB / 2;
    full = std::min(full, 2 * B);
    if (full % B < (full > B ? B / 2 : 4)) full -= full % B;              // a batch takes its time, however small
    for (int e = 0; e < E && p.nc < full; ++e) {
        first[e] = p.np;
        for (int k = std::min(cnt[e] / 64, full - p.nc); k > 0; --k) ck[p.nc++] = {e, 64, p.np, 0}, p.np += 64, p.used[e] += 64;
    }
    for (int c = 0; c < full; c += B) {
        const int m = std::min(B, full - c);
        p.items.push_back({1, (int)p.batches.size(), front + c * 64});
        p.batches.push_back({c, m, m, front + c * 64, m * 64});
    }
    for (int r = 0; r < s0 && full; ++r)
        for (int k = 0; k < TOPK; ++k) {
            const int e = p.oi[r * TOPK + k], j = seen[e]++;
            if (j < p.used[e]) pair[first[e] + j] = {r, e}, pw[first[e] + j] = p.ow[r * TOPK + k];
        }
}

void DeepseekV41Tp5::Impl::plan_rest(int n, int s0, int c2) {
    using P = Pre;
    auto& p = *pre;
    PreChunk* ck = (PreChunk*)p.lists;
    struct I2 { int x, y; };
    I2* pair = (I2*)(p.lists + P::kPair);
    float* pw = (float*)(p.lists + P::kPw);
    std::array<int, E> cnt{}, base{}, seen{}, lack{};      // lack: what an expert's first chunk is short of 64; the others are full, so more of them start past c2
    for (int i = 0; i < n * TOPK; ++i) ++cnt[p.oi[i]];
    struct Ck { int e, m, first, p0; };
    static thread_local std::vector<Ck> cs;
    cs.clear();
    for (int e = 0; e < E; ++e) {
        base[e] = (int)cs.size();
        const int left = cnt[e] - p.used[e];
        lack[e] = -left & 63;
        for (int at = 0; at < left + lack[e]; at += 64) cs.push_back({e, at ? 64 : 64 - lack[e], n, 0});
    }
    for (int r = 0; r < n; ++r)
        for (int k = 0; k < TOPK; ++k) {
            const int e = p.oi[r * TOPK + k], j = seen[e]++ - p.used[e];
            if (j == 0 || (j > 0 && !((j + lack[e]) & 63))) cs[base[e] + ((j + lack[e]) >> 6)].first = r;
        }
    // the last batch: large chunks without a row before c2
    constexpr int B = P::CB / 2;
    int late = 0;
    if (s0 < n) {
        for (const auto& c : cs) late += c.m > 32 && c.first >= c2;
        late = late < 8 ? 0 : std::min(late, B);
    }
    PreBatch b{p.nc, 0, 0, p.np, 0};
    auto close = [&] {
        b.pn = p.np - b.p0;
        if (b.cn) p.items.push_back({1, (int)p.batches.size(), 0}), p.batches.push_back(b);
        b = {p.nc, 0, 0, p.np, 0};
    };
    auto add = [&](Ck& c) {
        const int pad = (c.m + 7) & ~7, groups = c.m > 32 ? 2 : 1;
        if (p.np + pad - b.p0 > P::PB || b.cn + b.cw + groups > P::CB) close();      // (cn counts every chunk once, cw the large ones again)
        c.p0 = p.np;
        ck[p.nc++] = {c.e, c.m, p.np, 0};
        ++b.cn, b.cw += groups - 1;
        for (int i = c.m; i < pad; ++i) pair[p.np + i] = {-1, c.e}, pw[p.np + i] = 0.0f;
        p.np += pad;
    };
    auto is_late = [&](const Ck& c) { return late && c.m > 32 && c.first >= c2; };
    for (int left = late, i = (int)cs.size(); i-- > 0;) if (is_late(cs[i])) { if (left) --left; else cs[i].first = -1; }      // more of them than fit: with the others
    for (auto& c : cs) if (c.m > 32 && !is_late(c)) add(c);
    for (auto& c : cs) if (c.m <= 32) add(c);
    close();
    const int mid = (int)p.items.size() - 1;
    for (auto& c : cs) if (is_late(c)) add(c);
    close();
    int tail = 0;
    if (s0 < n) {
        tail = p.np;
        for (int r = s0; r < n; ++r) pair[p.np++] = {r, E};
        while (p.np & 7) pair[p.np++] = {-1, E};
        p.items.push_back({2, 0, 0});
    }
    if (p.nc > P::MAXC || p.np > P::MAXP || (int)p.batches.size() > P::MAXB) throw std::runtime_error("tp5: routing lists too long");
    seen.fill(0);
    for (int r = 0; r < n; ++r)
        for (int k = 0; k < TOPK; ++k) {
            const int e = p.oi[r * TOPK + k], j = seen[e]++ - p.used[e];
            if (j < 0) continue;
            const int q = (j + lack[e]) >> 6, i = cs[base[e] + q].p0 + ((j + lack[e]) & 63) - (q ? 0 : lack[e]);
            pair[i] = {r, e}, pw[i] = p.ow[r * TOPK + k];
        }
    // the sums: as many outputs as m.y holds; one ends where the next layer's first rows are complete
    size_t o = P::kAt;
    const auto span = [&](int i) -> std::pair<int, int> {
        const auto& t = p.items[i];
        if (t.kind == 0) return {0, i + 1 < (int)p.items.size() && p.items[i + 1].kind == 1 ? p.batches[p.items[i + 1].b].p0 : tail};
        if (t.kind == 2) return {tail, p.np};
        return {p.batches[t.b].p0, p.batches[t.b].p0 + p.batches[t.b].pn};
    };
    for (int i = 0; i < (int)p.items.size();) {
        const int p0 = span(i).first;
        int e = i;
        for (; e < (int)p.items.size() && span(e).second - p0 <= P::YP; ++e) {
            p.items[e].y = span(e).first - p0;
            if (e == mid) { ++e; break; }
        }
        if (e == mid + 1) p.mid = (int)p.accs.size();
        p.accs.push_back({e - 1, p0, span(e - 1).second, 0, 0});
        i = e;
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
    auto copies = [&](std::vector<ze_event_handle_t> after, ze_event_handle_t done, auto each) {      // to every other card, the next one first
        for (int i = 1; i < NC; ++i) each((c + i) % NC, i == 1 ? (uint32_t)after.size() : 0u, after.data());
        tp5::zck(zeCommandListAppendBarrier(m.p2p, done, 0, nullptr), "sum copies");
    };
    auto pack = [&](int l, int kind, int s, int a, int b, int part0) {      // m.part's first row is row part0
        r.done_with(p.at(l, kind, s, P::PACKED, c));
        r.run("tp5p_pack", 5u * (uint32_t)(b - a), 1, 1, off(m.part, (size_t)(a - part0) * H * 4), b - a, line(m.sbuf, a));
    };
    // base: the slice's first line of an inbox part; mix: of row 0; fn: the next sub-block's functionals, whose mixes go to m.mp
    struct Sum { int l, kind, s, a, b, base; void *mix, *fn; };
    auto send = [&](const Sum& q, const std::vector<ze_event_handle_t>& also = {}) {
        if (q.kind == 0 && c == 4) return;
        auto after = also;
        after.push_back(p.at(q.l, q.kind, q.s, P::PACKED, c));
        if (!q.l && !q.kind && !q.s) for (int o = 0; o < NC; ++o) after.push_back(p.at(NL, 0, 3, P::PACKED, o));      // the embeddings have left its inbox
        copies(after, p.at(q.l, q.kind, q.s, P::SENT, c), [&](int o, uint32_t nw, ze_event_handle_t* w) {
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
        copies({done}, p.at(q.l, q.kind, q.s, P::BACK, c), [&](int o, uint32_t nw, ze_event_handle_t* w) {
            tp5::zck(zeCommandListAppendMemoryCopy(m.p2p, line(p.C[o].rbuf[q.kind], x), out, (size_t)(y - x) * H * 2, nullptr, nw, w), "finished rows");
        });
    };
    auto apply = [&](const Sum& q) {      // (a barrier since add())
        r.await(others(q, P::BACK, false));
        r.run("tp5p_apply", 5, up8(q.b - q.a), 1, line(m.rbuf[q.kind], q.a), q.b - q.a, fifth(q.a, q.b, c) - q.a, fifth(q.a, q.b, c + 1) - q.a, off(m.h, (size_t)q.a * HC * H * 2), off(q.mix, (size_t)q.a * 128),
              off(m.xa, (size_t)q.a * H * 2), off(m.x2, (size_t)q.a * 256), q.fn, off(m.mp, (size_t)q.a * 5120));
    };
    // Work of one slice beside the kernels of the next: the two steps of its sum and, after an attention, the routing of its rows.
    // The slice's kernels have places for it; a sum takes the ones where its rows should have arrived, for the launches behind
    // them wait too.
    // What every queue and every sum of layers l - 1 and l has reached, for the log: names the step that something waits for in vain.
    auto report = [&](int l) {
        auto open = [](ze_result_t x) { return x == ZE_RESULT_SUCCESS ? "idle" : "busy"; };
        std::string o = "[tp5] stuck at layer " + std::to_string(l) + " of rows " + std::to_string(pos0) + " + " + std::to_string(n) + ", Engram rows " + std::to_string(s.ready.load() - 1) + " of 2\n";
        for (int q = 0; q < NC; ++q)
            o += "[tp5]   card " + std::to_string(q) + ": host at layer " + std::to_string(p.where[q].load()) + ", kernels " + open(zeCommandListHostSynchronize(p.C[q].r->list(), 0)) + ", sums " +
                 open(zeCommandListHostSynchronize(p.C[q].p2p, 0)) + ", uploads " + open(zeCommandListHostSynchronize(rt->cards[q].blt, 0)) + "\n";
        for (int z : {std::max(l - 1, 0), l, NL})
            for (int k = 0; k < 2; ++k)
                for (int i = 0; i < SL; ++i) {
                    std::string x;
                    for (int ph = 0; ph < P::PHASES; ++ph, x += ' ')
                        for (int q = 0; q < NC; ++q) x += zeEventQueryStatus(p.at(z, k, i, ph, q)) == ZE_RESULT_SUCCESS ? '1' : '.';
                    if (x.find('1') != std::string::npos) o += "[tp5]   layer " + std::to_string(z) + (k ? " experts" : " attention") + " slice " + std::to_string(i) + ", packed sent added back: " + x + "\n";
                }
        std::fputs(o.c_str(), stderr);
    };
    Sum late{};
    int s_early = -1;                                        // the slice before the last
    int late_step = 0;                                       // 0: nothing, 1: sent, 2: added, 3: applied, 4: scored
    auto score = [&](const Sum& q, bool last) {              // the experts' mixes; card 4: the scores of all experts
        auto& y = L[q.l][c];
        r.run("tp5_mix2", (uint32_t)(q.b - q.a), 1, 1, off(m.mp, (size_t)q.a * 5120), y.sbf, off(m.mixf, (size_t)q.a * 128), kNormEps, kHcEps, kSinkhorn);
        if (c != kRouter) return;
        if (last) r.done_with(p.routed(q.l, P::SCORED));
        r.run("tp5p_route", E / 64, up8(q.b - q.a), 1, line(m.xa, q.a), off(m.x2, (size_t)q.a * 256), y.nwf, y.gate, off(m.rs, (size_t)q.a * 2048), q.b - q.a, kNormEps);
    };
    auto choose = [&](const Sum& q, bool last) {             // card 4: the best six
        if (c != kRouter) return;
        const int at = (q.a - s.ff[q.l]) * TOPK;
        if (last) r.await({p.routed(q.l, P::SCORED)});
        if (last || q.s == s_early) r.done_with(p.routed(q.l, last ? P::PICKED : P::PICKED_EARLY));
        r.run("tp5p_pick", up8(q.b - q.a), 1, 1, off(m.rs, (size_t)q.a * 2048), L[q.l][c].bias, q.b - q.a, E, TOPK, 1.5f, p.oi + at, p.ow + at);
    };
    auto step = [&] {
        if (late_step == 1) add(late), late_step = 2;
        else if (late_step == 2) apply(late), late_step = late.kind ? 0 : 3;
        else if (late_step == 3) score(late, false), late_step = c == kRouter ? 4 : 0;
        else if (late_step == 4) choose(late, false), late_step = 0;
    };
    auto beside = [&](int place) { if (late_step && place >= (late.kind ? 2 * late_step : late_step)) step(); };
    auto finish = [&] { while (late_step) step(), r.barrier(); };
    void *act_[2] = {m.act, m.act2}, *asm_[2] = {m.asum, m.asm2};      // of every other item

    r.copy(m.hdr, s.hdr, sizeof(PreHdr) * kHdrs);
    r.copy(m.cs, s.cs, (2 * (size_t)P::PR + 1) * 256);
    r.copy(m.shl, s.shl, P::kShl);
    r.run("tp5p_fnv", 40, 1, 1, L[0][c].fna, fv(0));
    {
        // The table's columns are spread over the cards, most of them on card 4. The cards exchange theirs; a quarter of card 4's goes
        // to each of the others, who pass it on.
        const int c0 = emb0[c], nc = emb0[c + 1] - c0;
        auto ev = [&](int phase, int o) { return p.at(NL, 0, 2, phase, o); };
        auto col = [&](void* b, int k) { return off(b, (size_t)k * n * 256); };
        auto part = [&](int q) { return emb0[4] + (40 - emb0[4]) * q / 4; };
        auto ship = [&](int o, int a, int b, void* from, ze_event_handle_t after) {
            tp5::zck(zeCommandListAppendMemoryCopy(m.p2p, col(p.C[o].inbox, a), col(from, a), (size_t)(b - a) * n * 256, nullptr, after ? 1 : 0, after ? &after : nullptr), "embeddings");
        };
        auto shipped = [&](ze_event_handle_t e) { tp5::zck(zeCommandListAppendBarrier(m.p2p, e, 0, nullptr), "embeddings"); };
        r.done_with(ev(P::PACKED, c));
        r.run("tp5p_emb_pack", up8(n * nc), 1, 1, etab[c], s.tok, n, nc, col(m.sbuf, c0));
        std::vector<ze_event_handle_t> here;
        if (c < 4) {
            for (int i = 1; i < NC; ++i) ship((c + i) % NC, c0, c0 + nc, m.sbuf, i == 1 ? ev(P::PACKED, c) : nullptr);
            shipped(ev(P::SENT, c));
            for (int i = 1; i < 4; ++i) ship((c + i) % 4, part(c), part(c + 1), m.inbox, i == 1 ? ev(P::ADDED, 3) : nullptr);
            shipped(ev(P::BACK, c));
        } else {
            for (int o = 0; o < 4; ++o) ship(o, part(o), part(o + 1), m.sbuf, o ? nullptr : ev(P::PACKED, 4)), shipped(ev(P::ADDED, o));
        }
        for (int o = 0; o < 4; ++o) {
            if (o != c) here.push_back(ev(P::SENT, o));
            if (c < 4) here.push_back(o == c ? ev(P::ADDED, c) : ev(P::BACK, o));
        }
        unpack_attention(0);
        r.barrier();
        r.await(here);
        r.done_with(p.at(NL, 0, 3, P::PACKED, c));      // the first sum's rows come to the same buffer
        r.run("tp5p_emb_take", 5u * (uint32_t)n, 1, 1, m.sbuf, m.inbox, c0, nc, n, m.h, m.xa, m.x2);
    }
    r.barrier();
    void* pm = m.one;
    bool mixed = false;                                      // m.mp has the mixes for the next attention
    Src src;
    auto rows = [&](void* b, int f, size_t bytes) { return off(b, (size_t)f * bytes); };
    auto hdr = [&](int i) { return off(m.hdr, sizeof(PreHdr) * i); };
    void* ha = hdr(kHdrs - 1);
    for (int l = 0; l < opt.layers; ++l) {
        auto& y = L[l][c];
        const int fk = s.fk[l], ff = s.ff[l], nf = n - ff, ra = ratio_of(l), li = engram_of(l);
        p.where[c] = l;
        if (kv_src(l)) src = y.src;
        if (fk == n && !nf && !kv_src(l)) break;
        void* cs = ra ? cc : cm;
        void* csg = ra == 2 ? cl : cc;
        if (li >= 0) {
            // The projection does not need the residual: the last rows' sum goes on beside it, unless the Engram rows are late.
            if (s.ready.load(std::memory_order_acquire) < li + 2) finish();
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
                if (late_step) step();
                r.barrier();
            }
            finish();
            if (c < 4) {
                r.run("tp5_eg_gate", (uint32_t)n, 1, 1, m.h, m.part, 1, 0, y.wqk, m.gate, c, kNormEps);
                r.barrier();
            }
            // Card 4 has the value rows. A quarter goes to each of the others, who pass it on: from card 4 alone all rows took 3.7 ms.
            auto quarter = [&](int o) { return (int)((long)n * o / 4); };
            auto ev = [&](int phase, int o) { return p.at(NL, 0, li, phase, o); };
            auto pass_on = [&](int o, int q, const void* from, ze_event_handle_t after) {
                tp5::zck(zeCommandListAppendMemoryCopy(m.p2p, line(p.C[o].rbuf[0], quarter(q)), from, (size_t)(quarter(q + 1) - quarter(q)) * H * 2, nullptr, after ? 1 : 0, after ? &after : nullptr), "Engram rows");
            };
            if (c == 4) r.done_with(ev(P::PACKED, 4));
            r.run("tp5p_eg_send", c == 4 ? 5u * (uint32_t)n : up8(n), 1, 1, m.part, m.gate, n, c, m.sbuf, p.C[0].gatebox, p.C[1].gatebox, p.C[2].gatebox, p.C[3].gatebox, p.C[4].gatebox);
            std::vector<ze_event_handle_t> here;
            if (c == 4) {
                for (int o = 0; o < 4; ++o) {
                    pass_on(o, o, line(m.sbuf, quarter(o)), o ? nullptr : ev(P::PACKED, 4));
                    tp5::zck(zeCommandListAppendBarrier(m.p2p, ev(P::SENT, o), 0, nullptr), "Engram rows");
                }
            } else {
                // (not before card 4 is done: with the links shared its four copies took 1.9 ms instead of 0.9)
                for (int i = 1; i < 4; ++i) pass_on((c + i) % 4, c, line(m.rbuf[0], quarter(c)), i == 1 ? ev(P::SENT, 3) : nullptr);
                tp5::zck(zeCommandListAppendBarrier(m.p2p, ev(P::BACK, c), 0, nullptr), "Engram rows");
                for (int o = 0; o < 4; ++o) here.push_back(ev(o == c ? P::SENT : P::BACK, o));
            }
            r.barrier();
            r.run("tp5p_eg_gates", (uint32_t)(n + 1) / 2, 1, 1, m.gate, n, c, m.gatebox, err, m.gates);
            r.barrier();
            mixed = false;
            unpack_attention(l);
            if (c < 4) r.await(here);
            r.run("tp5p_eg_apply", 5u * (uint32_t)n, 1, 1, m.part, m.gates, n, c, m.rbuf[0], m.h, pm, m.xa, m.x2);
            r.barrier();
        }
        if (dspark && l >= NL - NM) {                 // DSpark reads the inputs of the last three layers at the last 128 rows
            const int t0 = std::max(end - kLast, pos0), k = pos0 + n - t0;
            if (k > 0) finish(), r.run("tp5_tap", 5u * (uint32_t)k, 1, 1, rows(m.h, t0 - pos0, HC * H * 2), m.tap, l - (NL - NM), k);
        }
        // Attention in slices of rows [lo, hi): the sum of one travels while the next is computed.
        unpack_attention(l);
        s_early = -1;
        for (int i = 0; i + 1 < SL && s.cut[l][i + 1] < n; ++i) s_early = i;
        for (int i = 0, base = 0; i < SL && s.cut[l][i] < n; ++i) {
            const int lo = s.cut[l][i], hi = s.cut[l][i + 1];
            const int ks = std::max(fk, lo), as = std::max(ff, lo), nk = std::max(hi - ks, 0), na = std::max(hi - as, 0);      // window rows, attention rows
            const int ns = kv_src(l) ? hi - lo : 0;                                                                              // rows for the compressor
            void *hk = hdr((l * SL + i) * 2), *hs = hdr((l * SL + i) * 2 + 1), *xs = rows(m.xa, as, H * 2), *x2s = rows(m.x2, as, 256);
            if (na && !mixed) r.run("tp5p_mix1", 5, up8(na), 1, rows(m.h, as, HC * H * 2), fv(l & 1), rows(m.mp, as, 5120), na);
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
                    const int bs = std::min(P::PR, (int)(p.score_bytes / ((size_t)st_ * 2 + st_ / 4)) & ~7);      // the scores and their blocks' maxima
                    void* bk = off(m.score, (size_t)bs * st_ * 2);
                    if (bs < 8) throw std::runtime_error("tp5: index scratch too small");
                    for (const char* k : {"tp5_ixpick", "tp5_ixblocks"}) r.group(k, all > 65536 ? 512 : 256);
                    r.group("tp5_ixpick_kept", 512);
                    for (int f = as; f < hi; f += bs) {
                        const int k = std::min(bs, hi - f);
                        r.run("tp5p_ixscore", (uint32_t)std::clamp(vis / 256 + 1, 1, 32), up8(k), 1, m.qi, m.iw, src.ic, src.is, ha, ra, f, k, st_, ws, m.score, bk);
                        r.barrier();
                        if (l > 20) r.run("tp5_ixpick_kept", (uint32_t)k, 1, 1, m.score, m.keep, ha, ra, f, st_, m.topk);
                        else r.run("tp5_ixpick", (uint32_t)k, 1, 1, m.score, bk, ha, ra, f, st_, m.topk);
                        if (l == 20) r.run("tp5_ixblocks", (uint32_t)k, 1, 1, bk, ha, ra, f, st_, m.keep);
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
            const Sum q{l, 0, i, as, hi, base, m.mixa, fv(2)};
            base += (hi - as + 4) / 5 + 1;
            finish();                                         // one sum at a time is on its way
            if (c < 4) r.barrier();
            send(q);
            late = q, late_step = 1;
        }
        if (!nf) continue;
        void *xf = rows(m.xa, ff, H * 2), *x2f = rows(m.x2, ff, 256);

        // Experts: a sequence of items (plan_early, plan_rest), two of them at a time: gate / up of one beside the down projection of
        // the one before. The cores that are done with one kernel start on the next. The steps of the last attention sum, the routing of its rows and the first steps of the experts' sum take
        // their turns beside them.
        const bool more = l + 1 < opt.layers, direct = more && engram_of(l + 1) < 0;
        const int c2 = more ? s.cut[l + 1][1] : n;            // the next layer starts with the rows before c2
        const bool split = late.a > ff && c2 <= late.a;       // the slices before the last go ahead
        const int a1 = split ? late.a : n, first = ff & ~63, nfront = (a1 - first + 7) & ~7;
        void* fn = direct ? fv((l + 1) & 1) : nullptr;
        // The first rows' sum goes in two halves: the residual update of one runs while the other is on its way.
        const int c1 = c2 - ff >= 256 ? (ff + c2) / 2 : c2;
        auto lines = [](int rows) { return rows ? (rows + 4) / 5 + 1 : 0; };
        const Sum q1{l, 1, 0, ff, c1, 0, m.mixf, fn}, q1b{l, 1, 2, c1, c2, lines(c1 - ff), m.mixf, fn}, q2{l, 1, 1, c2, n, lines(c1 - ff) + lines(c2 - c1), m.mixf, fn};
        auto both = [&](auto f) { f(q1); if (c1 < c2) f(q1b); };
        int sum_step = 0;                                     // of q1, q1b. 1: sent, 2: added
        std::vector<PreItem> items{{0, 0, 0}};
        std::vector<PreBatch> bs;
        std::vector<PreAcc> accs;
        int planned = 0, mid = 0;                             // 1: the early batches are known, 2: all
        auto hold = [&](int step) {                           // the other cards' threads wait for the lists that card 0's thread makes
            while (p.plan_ready.load(std::memory_order_acquire) < l * 2 + step) {
                if (p.failed) throw std::runtime_error("tp5: another card failed");
                __builtin_ia32_pause();
            }
        };
        auto seen = [&](ze_event_handle_t e) {
            const auto t0 = std::chrono::steady_clock::now();
            for (uint64_t spin = 1; zeEventQueryStatus(e) == ZE_RESULT_NOT_READY; ++spin) {
                if (p.failed) throw std::runtime_error("tp5: another card failed");
                if (!(spin & 0xFFFF) && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) { report(l); throw std::runtime_error("tp5: the routing did not finish"); }
                __builtin_ia32_pause();
            }
            p.t_wait += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        auto upload = [&](int nc0, int np0, int ev) {         // chunks from nc0 and pairs from np0 on
            r.copy((PreChunk*)m.lists + nc0, (PreChunk*)p.lists + nc0, (size_t)(p.nc - nc0) * sizeof(PreChunk), p.listed(l, c, ev));
            r.copy(off(m.lists, P::kPair + (size_t)np0 * 8), p.lists + P::kPair + (size_t)np0 * 8, (size_t)(p.np - np0) * 8, p.listed(l, c, ev + 1));
            r.copy(off(m.lists, P::kPw + (size_t)np0 * 4), p.lists + P::kPw + (size_t)np0 * 4, (size_t)(p.np - np0) * 4, p.listed(l, c, ev + 2));
        };
        int nc_ = 0, np_ = nfront;
        auto all_took = [&] {
            while (p.taken.load(std::memory_order_acquire) < NC) {
                if (p.failed) throw std::runtime_error("tp5: another card failed");
                __builtin_ia32_pause();
            }
            p.taken.store(0, std::memory_order_relaxed);
        };
        auto last_rows_step = [&] {                           // the last attention slice's rows: sum, then the routing
            if (late_step == 1) return add(late), void(late_step = 2);
            if (late_step == 2) {
                r.done_with(p.listed(l, c, 7));
                apply(late), late_step = 3;
                r.await({p.listed(l, c, 7)});
            }
            if (late_step == 3) score(late, true), choose(late, true), late_step = 0;
        };
        auto plan = [&] {
            if (planned == 0) {
                planned = 1;
                if (c == 0) {
                    if (split) seen(p.routed(l, P::PICKED_EARLY));
                    all_took();
                    const auto t0 = std::chrono::steady_clock::now();
                    p.lists = p.lists_of[l & 1];
                    plan_early(nfront, ff - first, a1 - ff, split);
                    p.t_route += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    p.plan_ready.store(l * 2 + 1, std::memory_order_release);
                }
                hold(1);
                items = p.items, bs = p.batches;
                if (!bs.empty()) upload(0, nfront, 0), nc_ = p.nc, np_ = p.np;
                p.taken.fetch_add(1, std::memory_order_release);
                if (!bs.empty()) r.await({p.listed(l, c, 0), p.listed(l, c, 1), p.listed(l, c, 2)});
                return;
            }
            planned = 2;
            while (late_step) last_rows_step();
            if (c == 0) {
                seen(p.routed(l, P::PICKED));
                if (*(volatile int*)err) throw std::runtime_error("tp5: card 0 waited in vain for card " + std::to_string(*(int*)err - 1));
                all_took();
                const auto t0 = std::chrono::steady_clock::now();
                plan_rest(nf, a1 - ff, c2 - ff);
                p.t_route += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                p.plan_ready.store(l * 2 + 2, std::memory_order_release);
            }
            hold(2);
            items = p.items, bs = p.batches, accs = p.accs, mid = p.mid;
            upload(nc_, np_, 3);
            r.copy(off(m.lists, P::kAt), p.lists + P::kAt, p.lists_used - P::kAt, p.listed(l, c, 6));
            p.taken.fetch_add(1, std::memory_order_release);
            r.await({p.listed(l, c, 3), p.listed(l, c, 4), p.listed(l, c, 5), p.listed(l, c, 6)});
        };
        auto known = [&](int i) { return i < (int)items.size(); };
        auto rows_of = [&](int i) { return items[i].kind ? std::pair<int, int>{a1, n} : std::pair<int, int>{first, a1}; };      // the shared expert's
        auto gu = [&](int i) {
            const int k = i & 1;
            const auto& t = items[i];
            if (t.kind == 1) {
                const auto& b = bs[t.b];
                if (b.cw) r.run("tp5p_gu64", 1, (uint32_t)b.cw, 1, m.lists, b.c0, b.p0, y.tab, off(m.lists, P::kPair), xf, x2f, y.nwf, act_[k], asm_[k], kNormEps);
                if (b.cn > b.cw) r.run("tp5p_gu", 1, (uint32_t)(b.cn - b.cw), 1, m.lists, b.c0 + b.cw, b.p0, y.tab, off(m.lists, P::kPair), xf, x2f, y.nwf, act_[k], asm_[k], kNormEps);
                return;
            }
            const auto [u, v] = rows_of(i);
            r.run("tp5p_gu64", 1, (uint32_t)(v - u + 63) / 64, 1, m.shl, u / 64, u, y.tab, off(m.shl, P::kShPair), m.xa, m.x2, y.nwf, act_[k], asm_[k], kNormEps);
        };
        auto down = [&](int i) {
            const int k = i & 1;
            const auto& t = items[i];
            void* out = off(m.y, (size_t)t.y * H * 2);
            if (t.kind == 1) {
                const auto& b = bs[t.b];
                if (b.cw) r.run("tp5p_down64", 40, (uint32_t)b.cw, 1, m.lists, b.c0, b.p0, off(m.lists, P::kPw), y.tab, act_[k], asm_[k], out);
                if (b.cn > b.cw) r.run("tp5p_down", 40, (uint32_t)(b.cn - b.cw), 1, m.lists, b.c0 + b.cw, b.p0, off(m.lists, P::kPw), y.tab, act_[k], asm_[k], out);
                return;
            }
            const auto [u, v] = rows_of(i);
            r.run("tp5p_down64", 40, (uint32_t)(v - u + 63) / 64, 1, m.shl, u / 64, u, off(m.shl, P::kShPw), y.tab, act_[k], asm_[k], out);
        };
        auto beside_item = [&] {
            if (late_step) last_rows_step();
            else if (sum_step == 1) both(add), sum_step = 2;
            else if (sum_step == 2) both(apply), sum_step = 3;
        };
        if (!split) while (late_step < 3) step(), r.barrier();      // (one slice: nothing can start before its sum)
        size_t acc = 0;
        for (int i = -1; planned < 2 || i < (int)items.size(); ++i) {
            if (split && i == 0) plan();                      // (the early batches run while the last rows' sum is on its way)
            const bool now = known(i + 1);
            if (now) gu(i + 1);
            if (i >= 0) down(i);
            beside_item();
            if (!now) {
                while (!known(i + 1) && planned < 2) plan();
                if (known(i + 1)) gu(i + 1);
            }
            r.barrier();
            if (acc >= accs.size() || i != accs[acc].last) continue;
            const auto& a = accs[acc];
            const int f = (int)acc > mid ? c2 - ff : 0;       // after the first rows' sum only the others get more
            r.run("tp5p_acc", 5u * (uint32_t)(nf - f), 1, 1, m.y, off(m.lists, a.at + (size_t)f * 4), off(m.lists, a.list), a.p0, (int)(acc == 0), off(m.part, (size_t)f * H * 4), nf - f);
            r.barrier();
            if ((int)acc++ == mid) both([&](const Sum& q) { pack(l, 1, q.s, q.a, q.b, ff), send(q); }), sum_step = 1;
        }
        // The next layer starts with its first slice as soon as that has its sum; the other rows follow beside it.
        if (c2 < n) pack(l, 1, 1, c2, n, ff);
        if (direct) unpack_attention(l + 1);
        while (sum_step < 3) beside_item(), r.barrier();
        r.barrier();
        if (c2 < n) {      // sent once every card has the first rows: they would share the links with these
            const Sum& q = c1 < c2 ? q1b : q1;
            auto back = others(q, P::BACK, false);
            back.push_back(p.at(l, 1, q.s, P::BACK, c));
            send(q2, back);
            late = q2, late_step = 1;
        }
        mixed = direct;
        pm = m.mixf;
    }
    finish();
    r.barrier();
    if (pos0 + n == end) {
        // The last row's logits, and the draft layers' window: the last rows' projected taps, summed over the cards.
        auto& b = B[c];
        const int k = std::min(n, kLast);
        const Sum q{NL, 1, 0, 0, k, 0, nullptr, nullptr};
        r.copy(b.xa, rows(m.xa, n - 1, H * 2), H * 2);
        r.copy(b.x2, rows(m.x2, n - 1, 256), 256);
        if (dspark) {
            rotin((uint16_t*)m.tap + c * 3072, 3 * H, 2, m.x2, L[0][c].nwa, mproj[c], 12, 2, 0, k);
            unpack(mproj[c], 40, 24, m.wd);
        }
        r.barrier();
        r.run("tp5_lin", (uint32_t)b.nhmap, 1, 1, b.hjobs, b.hmap, 1, kNormEps);
        if (dspark) gemm(mproj[c], m.wd, 40, 0, 12, 2, k, 3, cm, H, m.part);
        r.barrier();
        r.run("tp5_head_sum", VS / 128, 1, 1, b.lo, 4, (int)(SM * VS), VS, b.hlog);
        if (dspark) {
            pack(NL, 1, 0, 0, k, 0);
            send(q);
            void *dw[NM], *dk[NM], *x = m.qa, *x2 = m.cg;
            for (int d = 0; d < NM && c < 4; ++d) dw[d] = off(m.wd, (size_t)d * 4 * 40 * 32768), dk[d] = rows(m.kv, d * kLast, HD * 4), unpack(L[NL + d][c].wkv, 4, 40, dw[d]);
            add(q);
            r.barrier();
            r.await(others(q, P::BACK, false));
            if (c < 4) {
                r.run("tp5p_take", 5u * (uint32_t)k, 1, 1, m.rbuf[1], k, fifth(0, k, c), fifth(0, k, c + 1), x, x2);
                r.barrier();
                for (int d = 0; d < NM; ++d) rotin(x, H, 1, x2, mnorm[c], L[NL + d][c].wkv, 10, 4, d, k);
                r.barrier();
                for (int d = 0; d < NM; ++d) gemm(L[NL + d][c].wkv, dw[d], 4, d, 10, 4, k, 3, cm, HD, dk[d]);
                r.barrier();
                for (int d = 0; d < NM; ++d) r.run("tp5_kvwin", (uint32_t)k, 1, 1, dk[d], 1, 0, L[NL + d][c].kn, hdr(kHdrs - 2), rows(cm, n - k, 256), L[NL + d][c].win, 0, WIN_RING - 1, kNormEps);
            }
        }
        r.barrier();
    }
    if (opt.layers <= 14) r.signal(m.idle);
    p.where[c] = NL;
    try { r.drain(); } catch (...) { report(NL - 1); throw; }
    if (opt.timed_prefill) r.read_times(true);
    if (*(volatile int*)err) throw std::runtime_error("tp5: card " + std::to_string(c) + " waited in vain for card " + std::to_string(*(int*)err - 1));
}

// After a failed prompt: queues may still wait for events that will not come, and the queues of later prompts would wait behind them.
// Signals them all, lets the queues run out and clears what the interrupted sums left behind. The windows of the KV are lost: the
// next prompt has to start at 0. False: a card does not answer.
bool DeepseekV41Tp5::Impl::recover() {
    auto& p = *pre;
    bool ok = true;
    for (auto e : p.ev) ok = zeEventHostSignal(e) == ZE_RESULT_SUCCESS && ok;
    for (auto& m : p.C) ok = zeEventHostSignal(m.idle) == ZE_RESULT_SUCCESS && ok;
    for (int c = 0; c < NC; ++c)
        for (auto q : {p.C[c].r->list(), p.C[c].p2p, rt->cards[c].blt}) ok = ok && zeCommandListHostSynchronize(q, 20000000000ull) == ZE_RESULT_SUCCESS;
    if (!ok) return false;
    for (auto e : p.ev) tp5::zck(zeEventHostReset(e), "event reset");
    for (int c = 0; c < NC; ++c) rt->fill(c, p.C[c].gatebox, 0xFFFFFFFFu, Pre::kGateBox);
    clear_boxes();
    return true;
}

// Rows [pos0, pos0 + n) of the prompt into the KV, and the last one's logits as row 0 of a step.
bool DeepseekV41Tp5::Impl::prefill(const int32_t* tok, int n, int pos0, int chunk, const std::function<bool()>& abort) {
    auto& p = *pre;
    chunk = std::clamp(chunk, 2 * kLast, (int)Pre::PR) & ~1;
    const int end = pos0 + n;
    const auto begin = std::chrono::steady_clock::now();
    std::vector<std::pair<int, int>> cut;
    for (int a = 0, k; a < n; a += k) {
        k = std::min(chunk, n - a);
        if (a + k < n && n - a - k < kLast) k -= kLast;      // the draft layers' rows are in one chunk
        cut.push_back({a, k});
    }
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
        p.plan_ready = 0, p.taken = NC;
        for (auto e : p.ev) tp5::zck(zeEventHostReset(e), "event reset");
        while (s.ready.load(std::memory_order_acquire) < 1 && !p.failed) std::this_thread::yield();
        if (p.failed) break;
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
    return true;
}
