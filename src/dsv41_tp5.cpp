// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#include "dsv41_tp5.hpp"

#include "deepseek_v41_engram.hpp"
#include "dsv41_tp5_host.hpp"
#include "dsv41_tp5_engram.hpp"
#include "dsv41_tp5_rt.hpp"
#include "qwen4_exl3.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <mutex>
#include <climits>
#include <thread>

namespace xe2 {
namespace {

using tp5::Rec;
using tp5::Rt;

constexpr int NM = 3, BLOCK = 5, ME = 128, MTOPK = 3, MR = 256, NOISE = 128799;     // DSpark
constexpr int H = 5120, HC = 4, I = 2304, E = 384, TOPK = 6, NC = 5, SM = 8, NL = 40, V = 129280, VS = V / NC;
constexpr int QL = 1280, OL = 1024, HD = 512, WIN_RING = 256;
constexpr float kNormEps = 1e-20f, kHcEps = 1e-6f;
constexpr int kSinkhorn = 20;
// Left free on a card. The recorded launches take 25 to 50 MiB of it later. Any other program that opens the compute driver takes 186 MiB of
// every card while it runs, xpu-smi too: without room for that the kernel driver moves this engine's buffers out in the middle of its launches,
// and that has most likely been what left all cards and the machine stuck once (Linux 7.0).
constexpr size_t kVramSpare = (size_t)256 << 20;

// Device structures (kernels/dsv41_tp5.cl)
struct Exp { uint64_t w13, w2, vec; uint16_t b13, b2, nt, t0; };
struct Grp { int n_u, n_p, pad[14]; int ue[64], un[64], up0[64], us[64]; int prow[72], pexp[72]; float pw[72]; };
struct Job {
    uint64_t w = 0, suh = 0, svh = 0, in = 0, out = 0, x2 = 0, cs = 0, nw = 0;
    int bits = 0, kb = 0, in_mode = 0, post = 0, P = 1, in_stride = 0, part_stride = 0, out_stride = 0, part_out = 0, tile_words = 0, pad[2] = {0, 0};
};
struct Step { int pos0, S, tok[SM], pad[6]; float csm[SM][64], csc[SM][64], csl[SM][64]; };

bool kv_src(int l) { return l == 2 || l == 8 || l == 14 || l == 20; }
bool idx_src(int l) { return kv_src(l) || l == 24 || l == 28 || l == 32 || l == 36; }
int ratio_of(int l) { return l < 2 || l >= NL ? 0 : l < 20 ? 2 : 1; }
int engram_of(int l) { return l == 1 ? 0 : l == 14 ? 1 : -1; }

void parallel(int n, int threads, const std::function<void(int, int)>& f) {
    std::atomic<int> next{0};
    std::exception_ptr err;
    std::mutex mu;
    std::vector<std::thread> t;
    for (int w = 0; w < std::min(n, threads); ++w)
        t.emplace_back([&, w] {
            try {
                for (int i; (i = next++) < n;) f(w, i);
            } catch (...) {
                std::lock_guard lk(mu);
                err = std::current_exception();
                next = n;
            }
        });
    for (auto& x : t) x.join();
    if (err) std::rethrow_exception(err);
}

// The five slices of an expert's 18 tiles: three cards hold 4, two hold 3. Card 4 has no attention weights and no KV, so it holds
// 4 in most experts: 3 in the fraction `three4` of them, which plan_memory chooses by the context's size.
std::array<int, 6> tile_cuts(int layer, int e, double three4) {
    int three[2];
    const int n = layer * 385 + e;
    const double x = std::fmod(n * 0.6180339887498949, 1.0);
    if (x < three4) {
        three[0] = n & 3, three[1] = 4;
    } else {
        static const int pr[6][2] = {{0, 1}, {2, 3}, {0, 2}, {1, 3}, {0, 3}, {1, 2}};
        three[0] = pr[n % 6][0], three[1] = pr[n % 6][1];
    }
    std::array<int, 6> cut{};
    for (int c = 0; c < NC; ++c) cut[c + 1] = cut[c] + (c == three[0] || c == three[1] ? 3 : 4);
    return cut;
}

// The draft layers' experts from the least used on (layer * 128 + expert), counted over 4,800 generated tokens of a dozen prompts in seven
// languages, code, mathematics and prose. The first 117 were never picked, the first 160 by one pick in 300, the first 232 by one in 25, all of
// these by one in 4. A long context takes their place on the cards, and the router then picks among the others. Reading them from system memory
// instead costs a draft more time than its better guesses save (150 against 158 tok/s with 256 of them). The main model checks every draft.
constexpr uint16_t kIdleDrafts[] = {
    1, 10, 12, 18, 25, 37, 40, 44, 55, 91, 116, 127, 128, 130, 136, 137, 141, 142, 143, 144, 145, 148, 150, 157, 161, 168,
    170, 178, 182, 187, 195, 197, 200, 209, 212, 214, 215, 216, 220, 221, 222, 223, 227, 232, 233, 234, 235, 245, 247, 255,
    256, 258, 259, 260, 263, 264, 274, 278, 279, 280, 281, 282, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 296, 297,
    298, 299, 300, 302, 306, 310, 311, 312, 313, 316, 318, 319, 320, 321, 324, 325, 326, 328, 329, 330, 331, 332, 342, 345,
    346, 347, 348, 351, 355, 356, 360, 361, 362, 363, 364, 369, 371, 373, 377, 379, 380, 381, 382, 81, 103, 172, 193, 198,
    201, 211, 365, 84, 151, 171, 174, 176, 188, 219, 9, 94, 120, 213, 164, 162, 343, 52, 303, 252, 112, 121, 125, 248, 375,
    236, 333, 104, 132, 266, 53, 140, 305, 327, 22, 114, 107, 175, 204, 317, 29, 270, 301, 350, 368, 32, 122, 166, 315, 119,
    230, 336, 73, 135, 82, 48, 309, 65, 224, 100, 238, 64, 366, 41, 229, 253, 20, 111, 231, 246, 30, 35, 191, 16, 76, 105,
    185, 13, 217, 205, 115, 78, 79, 156, 244, 192, 228, 243, 239, 269, 80, 165, 39, 62, 376, 51, 38, 28, 46, 190, 251, 67,
    42, 75, 129, 54, 50, 59, 158, 58, 106, 90, 98, 167, 254, 139, 149, 15, 272, 196, 49, 108, 118, 57, 66, 71, 89, 153, 349,
    322, 218, 113, 169, 11, 74, 147, 26, 63, 102, 173, 88, 203, 277, 7, 77, 267, 352, 163, 271, 83, 21, 60, 6, 17, 340, 133,
    126, 14, 273, 354, 27, 283, 367, 101, 207, 307, 70, 34, 177, 0, 24, 261, 2, 194, 323, 344, 4, 138, 295, 56, 23, 110,
    225, 294, 155, 160, 96, 250, 338, 383, 93, 99, 68, 181, 180, 123, 339, 154};
constexpr int kIdleN = sizeof(kIdleDrafts) / sizeof(kIdleDrafts[0]);

}  // namespace

struct DeepseekV41Tp5::Impl {
    struct Lin { uint64_t w = 0, suh = 0, svh = 0; int bits = 0, tile_words = 0; explicit operator bool() const { return w != 0; } };
    struct Kv { uint64_t win = 0; };
    // latents of a source layer: fp4 codes and scales, index keys and scales, the last uncompressed rows, 8-bit keys (k8v4)
    struct Src { void *kc = nullptr, *ks = nullptr, *ic = nullptr, *is = nullptr, *raw = nullptr, *k8 = nullptr; };
    struct LayerCard {
        void *nwa, *nwf, *fna, *fnf, *sba, *sbf, *gate, *bias, *tab, *jobs = nullptr;
        void *qn = nullptr, *kn = nullptr, *sink = nullptr, *win = nullptr, *cn = nullptr, *cwb = nullptr, *cgb = nullptr;
        void *iwp = nullptr, *iwk = nullptr, *ikn = nullptr, *wqk = nullptr;
        Lin wqa, wqb, wkv, woa[2], wob, ckv, cgate, iwqb, eg;
        void* map[6] = {};      // work-group lists: 0 engram, 1 wq_a + kv, 2 wq_b, 3 wo_a, 4 wo_b, 5 kv of the DSpark context
        int nmap[6] = {};
        Src src;
    };
    struct CardBuf {
        void *st, *h, *xa, *x2, *mp, *mixa, *mixf, *one, *box, *err, *qa, *kv, *ckv, *cg, *q, *qi, *iw, *a1, *ml, *o, *wa, *wo, *rs, *grp, *A, *act,
            *dn, *lat, *topk, *score, *keep, *bk, *er, *eo, *eg, *lo, *tap, *mo, *mx, *mx2, *mw2, *cw;
        void *hjobs, *hmap, *hmap2 = nullptr, *mpmap = nullptr;       // head, DSpark's head, DSpark's context projection
        int nhmap, nmpmap = 0;
        float *hlog, *hmk;
        void* tail = nullptr;
        size_t tail_left = 0;
    };

    Tp5Options opt;
    SafetensorsStore st, est;
    std::unique_ptr<Rt> rt;
    std::array<std::array<LayerCard, NC>, NL + NM> L{};      // the DSpark layers follow the model's
    std::array<CardBuf, NC> B{};
    std::array<std::mutex, NC> up;
    DsEngramHash hash;
    std::unique_ptr<DsEngramStore> store;      // opens and checks the tables
    std::unique_ptr<tp5::EngramReader> engram;
    // Embedding table: columns 128 [emb0[c], emb0[c + 1]) of every token are card c's; rows meet in the boxes.
    // DSpark's Markov embedding: a quarter of the tokens on each of cards 0..3.
    bool emb_vram = false;              // the token embeddings are on the cards, not in system memory
    double three4 = 0.30;               // see tile_cuts
    int idle_drafts = 0;                // kIdleDrafts left out
    std::array<int, NL + NM> n_exp{};
    std::array<int, NC + 1> emb0{};
    std::array<void*, NC> etab{}, ebox{}, mtab{}, mrow{};
    int* hprev = nullptr;
    std::vector<double> conf_tok;             // the token's part of DSpark's confidence logit
    Step* hst = nullptr;
    uint8_t *hcod[2] = {}, *hsca[2] = {};
    std::vector<int64_t> erows;
    std::array<float, 32> fm{}, fc{};
    std::array<std::array<std::unique_ptr<Rec>, NC>, SM + 1> rec;
    std::array<std::unique_ptr<Rec>, NC> draft;
    std::array<std::array<std::unique_ptr<Rec>, NC>, BLOCK> markov;
    Lin head[NC];
    void* fnorm[NC];
    Step* hdst = nullptr;
    float* hconf = nullptr;
    const uint8_t* mk_embed = nullptr;
    std::vector<float> conf_w;
    bool dspark = false;
    void* mnorm[NC];
    std::array<Lin, NC> mproj;
    int last_S = 0;
    int cap = 0;
    size_t box_bytes = 0;

    // ---- memory ----------------------------------------------------------------------------------------------------
    void* small(int c, size_t bytes) {        // 64-byte aligned pieces of 16 MiB blocks
        std::lock_guard lk(up[c]);
        bytes = (bytes + 127) & ~size_t(63);
        if (bytes > (8u << 20)) return rt->dev(c, bytes);
        auto& b = B[c];
        if (b.tail_left < bytes) b.tail = rt->dev(c, b.tail_left = 16u << 20);
        void* p = b.tail;
        b.tail = (char*)b.tail + bytes;
        b.tail_left -= bytes;
        return p;
    }
    void put(int c, void* d, const void* s, size_t n) { std::lock_guard lk(up[c]); rt->put(c, d, s, n); }
    void* put_new(int c, const void* s, size_t n) { void* p = small(c, n); put(c, p, s, n); return p; }
    void* zeros(int c, size_t n) { void* p = small(c, n); std::lock_guard lk(up[c]); rt->fill(c, p, 0, (n + 3) & ~size_t(3)); return p; }

    const TensorView& want(const std::string& n, const char* dt) {
        const auto& t = st.get(n);
        if (t.dtype != dt) throw std::runtime_error("tp5: " + n + " is " + t.dtype + ", expected " + dt);
        return t;
    }
    void* all(int c, const std::string& n, const char* dt) { const auto& t = want(n, dt); return put_new(c, t.data, t.nbytes); }

    // tiles [n0, n0 + nl) / 128 of a projection with the input slice [k0, k0 + kl): per tile contiguous along K
    std::vector<uint32_t> pack(const std::string& p, int k0, int kl, int n0, int nl, int& bits) {
        const auto& t = st.get(p + ".trellis");
        const int K = (int)t.shape[0] * 16, N = (int)t.shape[1] * 16;
        bits = (int)t.shape[2] / 8;
        const size_t tw = exl3_supertile_words(kl, 128, bits);
        std::vector<uint32_t> w(tw * (nl / 128));
        const int b = bits;
        parallel(nl / 128, 16, [&](int, int i) { exl3_pack_supertile_slice_into((const uint16_t*)t.data, K, N, b, k0, kl, n0 + i * 128, 128, w.data() + tw * i); });
        return w;
    }
    Lin lin(const std::string& p, int k0, int kl, int n0, int nl, std::initializer_list<int> cards, std::array<Lin, NC>* each = nullptr) {
        Lin r;
        const auto w = pack(p, k0, kl, n0, nl, r.bits);
        r.tile_words = (int)exl3_supertile_words(kl, 128, r.bits);
        const auto &su = want(p + ".suh", "F16"), &sv = want(p + ".svh", "F16");
        for (int c : cards) {
            r.w = (uint64_t)put_new(c, w.data(), w.size() * 4);
            r.suh = (uint64_t)put_new(c, su.data + k0 * 2, (size_t)kl * 2);
            r.svh = (uint64_t)put_new(c, sv.data + n0 * 2, (size_t)nl * 2);
            if (each) (*each)[c] = r;
        }
        return r;
    }
    // [N][K] bf16 -> [N / 16][K / 2][16] pairs
    std::vector<uint32_t> vnni(const std::string& n, int N, int K) {
        const auto& t = want(n, "BF16");
        if (t.shape != std::vector<int64_t>{N, K}) throw std::runtime_error("tp5: shape of " + n);
        const uint16_t* s = (const uint16_t*)t.data;
        std::vector<uint32_t> o((size_t)N * K / 2);
        for (int g = 0; g < N / 16; ++g)
            for (int k = 0; k < K / 2; ++k)
                for (int j = 0; j < 16; ++j) {
                    const uint16_t* r = s + (size_t)(g * 16 + j) * K + 2 * k;
                    o[((size_t)g * (K / 2) + k) * 16 + j] = r[0] | ((uint32_t)r[1] << 16);
                }
        return o;
    }

    // ---- experts -----------------------------------------------------------------------------------------------------
    // 128 fp16 values as sign and 7 bits of magnitude between the group's extremes: about 0.1 % off, on weights that are
    // some 25 % off themselves, for half the memory (250 MB a card).
    static void pack_signs(const uint16_t* s, uint8_t* o, float* h) {
        float a[128], lo = 1e30f, hi = 0.0f;
        for (int i = 0; i < 128; ++i) a[i] = std::ldexp((float)((s[i] & 0x3FF) | (s[i] & 0x7C00 ? 0x400 : 0)), std::max((s[i] >> 10) & 31, 1) - 25), lo = std::min(lo, a[i]), hi = std::max(hi, a[i]);
        const float st = (hi - lo) / 127.0f;
        for (int i = 0; i < 128; ++i) o[i] = (uint8_t)((st > 0 ? std::lround((a[i] - lo) / st) : 0) | (s[i] >> 15 << 7));
        h[0] = lo, h[1] = st;
    }
    // bytes of a card's part of an expert: w1 and w3, w2, the sign / scale vectors (the draft layers' at 3 bits)
    static std::array<size_t, 3> expert_bytes(int l, int b13, int b2, int nt) {
        const int s13 = l >= NL ? 6 : b13, s2 = l >= NL ? 6 : b2;
        return {(size_t)nt * 2 * exl3_supertile_words(H, 128, s13) * 4, (size_t)40 * exl3_supertile_words(nt * 128, 128, s2) * 4, ((size_t)(120 + 3 * nt) * (128 + 8) + 63) & ~size_t(63)};
    }
    bool left_out(int l, int e) const { return l >= NL && e < ME && std::find(kIdleDrafts, kIdleDrafts + idle_drafts, (l - NL) * ME + e) != kIdleDrafts + idle_drafts; }
    // What the experts and the token embeddings may take beside everything else, which is on the cards by now: their split over the cards, and
    // what must go for the context's sake: the idle draft experts are left out first, then the embeddings stay in system memory.
    void plan_memory() {
        struct Size { int l, e; std::array<size_t, 2> w, v; };      // of 3 and of 4 tiles
        std::vector<Size> all;
        const int last = dspark ? NL + NM : opt.layers;
        for (int l = 0; l < last; ++l)
            for (int e = 0; e <= n_exp[l]; ++e) {
                const std::string p = (l < NL ? "layers." + std::to_string(l) : "mtp." + std::to_string(l - NL)) + (e < n_exp[l] ? ".ffn.experts." + std::to_string(e) : std::string(".ffn.shared_experts"));
                const int b13 = (int)st.get(p + ".w1.trellis").shape[2] / 8, b2 = (int)st.get(p + ".w2.trellis").shape[2] / 8;
                Size z{l, e, {}, {}};
                for (int k = 0; k < 2; ++k) { const auto b = expert_bytes(l, b13, b2, 3 + k); z.w[k] = b[0] + b[1], z.v[k] = b[2]; }
                all.push_back(z);
            }
        constexpr int G = 51;                                   // three4 = 0, 0.01 .. 0.5
        std::vector<std::array<long, NC>> need(G);
        auto each = [&](const Size& z, int g, auto f) { const auto cut = tile_cuts(z.l, z.e, g * 0.01); for (int c = 0; c < NC; ++c) f(c, cut[c + 1] - cut[c] - 3); };
        for (int g = 0; g < G; ++g)
            for (const auto& z : all) each(z, g, [&](int c, int k) { need[g][c] += (long)(z.w[k] + z.v[k]); });
        std::array<long, NC> room;
        for (int c = 0; c < NC; ++c) room[c] = (long)rt->vram_free(c) - (long)kVramSpare - (4L << 20) - (long)(emb_box() + (dspark && c < 4 ? (size_t)V / 4 * MR * 2 : 0));
        const long column = (long)V * 256;
        auto fits = [&](bool emb) {                             // the split that leaves the fullest card the most
            long best = -1;
            for (int g = 0; g < G; ++g)
                for (int n0 = emb ? 1 : 0; n0 <= (emb ? 8 : 0); ++n0) {
                    long least = LONG_MAX;
                    for (int c = 0; c < NC; ++c) least = std::min(least, room[c] - need[g][c] - (emb ? c < 4 ? n0 : 40 - 4 * n0 : 0) * column);
                    if (least > best) best = least, three4 = g * 0.01, emb0[1] = emb ? n0 : 8;
                }
            return best >= 0;
        };
        auto more = [&](int to) {                               // draft experts [idle_drafts, to) leave the cards
            for (; idle_drafts < to; ++idle_drafts)
                for (const auto& z : all)
                    if (z.l == NL + kIdleDrafts[idle_drafts] / ME && z.e == kIdleDrafts[idle_drafts] % ME)
                        for (int g = 0; g < G; ++g) each(z, g, [&](int c, int k) { need[g][c] -= (long)(z.w[k] + z.v[k]); });
        };
        emb_vram = opt.embed_vram;
        const int most = dspark ? kIdleN : 0, few = std::min(most, 160);
        while (!fits(emb_vram)) {
            if (idle_drafts < few) more(std::min(idle_drafts + 8, few));
            else if (emb_vram) emb_vram = false;
            else if (idle_drafts < most) more(std::min(idle_drafts + 8, most));
            else throw std::runtime_error("tp5: no room for a context of " + std::to_string(opt.max_seq_len) + " tokens");
        }
        for (int c = 0; c <= NC; ++c) emb0[c] = c < NC ? c * emb0[1] : 40;
        const float never = -1e9f;
        for (int k = 0; k < idle_drafts; ++k)
            for (int c = 0; c < NC; ++c) put(c, (float*)L[NL + kIdleDrafts[k] / ME][c].bias + kIdleDrafts[k] % ME, &never, 4);
    }
    void load_experts(int l, const std::string& pref, int n_exp, const std::string& shared, void** tabs, uint8_t* const* stage) {
        struct Meta { int b13, b2; std::array<int, 6> cut; bool out; };
        const bool u3 = l >= NL;
        std::vector<Meta> m(n_exp + 1);
        std::vector<std::array<Exp, NC>> tab(n_exp + 1);
        std::array<size_t, NC> need{};
        auto name = [&](int e) { return e < n_exp ? pref + std::to_string(e) : shared; };
        for (int e = 0; e <= n_exp; ++e) {
            const std::string p = name(e);
            const auto &t1 = st.get(p + ".w1.trellis"), &t3 = st.get(p + ".w3.trellis"), &t2 = st.get(p + ".w2.trellis");
            m[e] = {(int)t1.shape[2] / 8, (int)t2.shape[2] / 8, tile_cuts(l, e, three4), left_out(l, e)};
            if (t3.shape != t1.shape || t1.shape[0] != H / 16 || t1.shape[1] != I / 16 || t2.shape[0] != I / 16 || t2.shape[1] != H / 16)
                throw std::runtime_error("tp5: unexpected expert shape at " + p);
            if (m[e].out) continue;
            for (int c = 0; c < NC; ++c) {
                const int nt = m[e].cut[c + 1] - m[e].cut[c];
                Exp& x = tab[e][c];
                x.b13 = (uint16_t)m[e].b13, x.b2 = (uint16_t)m[e].b2, x.nt = (uint16_t)nt, x.t0 = (uint16_t)m[e].cut[c];
                const auto [z13, z2, zv] = expert_bytes(l, m[e].b13, m[e].b2, nt);
                x.w13 = need[c], need[c] += z13;
                x.w2 = need[c], need[c] += z2;
                x.vec = need[c], need[c] += zv;
                if (u3 && (m[e].b13 != 8 || m[e].b2 != 8)) throw std::runtime_error("tp5: draft experts are expected at 4 bits");
            }
        }
        std::array<uint64_t, NC> base{};
        for (int c = 0; c < NC; ++c) base[c] = (uint64_t)rt->dev(c, need[c]);
        // The draft layers' experts only decide how many drafts are accepted: 3 bits instead of 4 (tp5_requant).
        constexpr size_t kTmp = 8u << 20;
        std::array<void*, NC> tmp{};
        std::array<std::unique_ptr<Rec>, NC> live;
        std::array<std::mutex, NC> lmu;
        if (u3)
            for (int c = 0; c < NC; ++c) tmp[c] = rt->dev(c, kTmp), live[c] = std::make_unique<Rec>(*rt, c, false, true);
        const auto sz = tab;      // offsets in the pools
        parallel(n_exp + 1, kLoadThreads, [&](int w, int e) {
            if (m[e].out) return;
            const std::string p = name(e);
            const uint16_t* t1 = (const uint16_t*)st.get(p + ".w1.trellis").data;
            const uint16_t* t3 = (const uint16_t*)st.get(p + ".w3.trellis").data;
            const uint16_t* t2 = (const uint16_t*)st.get(p + ".w2.trellis").data;
            const uint8_t* v[6];
            int i = 0;
            for (const char* s : {".w1.suh", ".w3.suh", ".w2.svh", ".w1.svh", ".w3.svh", ".w2.suh"}) v[i++] = want(p + s, "F16").data;
            for (int c = 0; c < NC; ++c) {
                Exp& x = tab[e][c];
                const int nt = x.nt, t0 = x.t0;
                const size_t w1 = exl3_supertile_words(H, 128, x.b13), w2 = exl3_supertile_words(nt * 128, 128, x.b2);
                uint32_t* o = (uint32_t*)stage[w];
                for (int t = 0; t < nt; ++t) {
                    exl3_pack_supertile_slice_into(t1, H, I, x.b13, 0, H, (t0 + t) * 128, 128, o), o += w1;
                    exl3_pack_supertile_slice_into(t3, H, I, x.b13, 0, H, (t0 + t) * 128, 128, o), o += w1;
                }
                for (int t = 0; t < 40; ++t) exl3_pack_supertile_slice_into(t2, I, H, x.b2, t0 * 128, nt * 128, t * 128, 128, o), o += w2;
                uint8_t* q = (uint8_t*)o;
                float* hd = (float*)(q + (size_t)(120 + 3 * nt) * 128);
                for (int k = 0; k < 6; ++k)
                    for (int g = 0; g < (k < 3 ? 40 : nt); ++g, q += 128, hd += 2) pack_signs((const uint16_t*)v[k] + (k < 3 ? g : t0 + g) * 128, q, hd);
                q = (uint8_t*)hd;
                const size_t wb = (size_t)((uint8_t*)o - stage[w]), all_ = (size_t)(q - stage[w]);
                const uint64_t w13 = base[c] + sz[e][c].w13, w2_ = base[c] + sz[e][c].w2, vec = base[c] + sz[e][c].vec;
                if (!u3) {
                    put(c, (void*)w13, stage[w], all_);
                } else {
                    const size_t vh = (size_t)(120 + 3 * nt) * 128;      // the groups' (lowest magnitude, step)
                    std::lock_guard lk(lmu[c]);
                    put(c, tmp[c], stage[w], wb);
                    put(c, (void*)vec, stage[w] + wb, all_ - wb);
                    live[c]->run("tp5_requant", 2u * nt, 1, 1, tmp[c], 40, (void*)w13, (void*)(vec + vh + 120 * 8), 1, nt);
                    live[c]->run("tp5_requant", 40, 1, 1, (char*)tmp[c] + (size_t)nt * 2 * w1 * 4, nt, (void*)w2_, (void*)(vec + vh + 80 * 8), 0, nt);
                    live[c]->drain();
                    x.b13 = x.b2 = 70;
                }
                x.w13 = w13, x.w2 = w2_, x.vec = vec;
            }
        });
        if (u3) for (int c = 0; c < NC; ++c) rt->free(c, tmp[c], kTmp);
        for (int c = 0; c < NC; ++c) {
            std::vector<Exp> t(n_exp + 1);
            for (int e = 0; e <= n_exp; ++e) t[e] = tab[e][c];
            tabs[c] = put_new(c, t.data(), t.size() * sizeof(Exp));
        }
    }
    static constexpr int kLoadThreads = 20;

    // One block per card: the window ring of every layer, then the pending pair halves of the compressors (layers 2, 8, 14, 20).
    static constexpr size_t kWinBytes = (size_t)(NL + NM) * WIN_RING * 1024, kRawBytes = 2 * 16 * 512 * 4, kRings = kWinBytes + 4 * kRawBytes;
    void* rings[NC] = {};
    void* scale_base(int c, const std::string& p) {
        float v[32] = {};
        std::memcpy(v, want(p + "_scale", "F32").data, 12);
        std::memcpy(v + 8, want(p + "_base", "F32").data, 96);
        return put_new(c, v, sizeof v);
    }

    void load_layer(int l) {
        const std::string p = l < NL ? "layers." + std::to_string(l) + "." : "mtp." + std::to_string(l - NL) + ".", a = p + "attn.";
        const int ne = l < NL ? E : ME;
        const auto g = vnni(p + "ffn.gate.weight", ne, H);
        for (int c = 0; c < NC; ++c) {
            auto& y = L[l][c];
            y.nwa = all(c, p + "attn_norm.weight", "BF16");
            y.nwf = all(c, p + "ffn_norm.weight", "BF16");
            y.fna = all(c, p + "hc_attn_fn", "F32");
            y.fnf = all(c, p + "hc_ffn_fn", "F32");
            y.sba = scale_base(c, p + "hc_attn");
            y.sbf = scale_base(c, p + "hc_ffn");
            y.gate = put_new(c, g.data(), g.size() * 4);
            y.bias = all(c, p + "ffn.gate.bias", "F32");
        }
        std::array<Lin, NC> t;
        lin(a + "wq_a", 0, H, 0, QL, {0, 1, 2, 3}, &t);
        for (int c = 0; c < 4; ++c) L[l][c].wqa = t[c];
        lin(a + "wkv", 0, H, 0, HD, {0, 1, 2, 3}, &t);
        for (int c = 0; c < 4; ++c) L[l][c].wkv = t[c];
        const bool src = kv_src(l), ix = idx_src(l);
        if (src)
            for (const char* w : {"wkv", "wgate"}) {
                const bool gate = w[1] == 'g';
                if (gate && ratio_of(l) == 1) continue;
                const std::string n = a + "compressor." + w;
                if (st.has(n + ".trellis")) {
                    lin(n, 0, H, 0, HD, {0, 1, 2, 3}, &t);
                    for (int c = 0; c < 4; ++c) (gate ? L[l][c].cgate : L[l][c].ckv) = t[c];
                } else {
                    const auto v = vnni(n + ".weight", HD, H);
                    for (int c = 0; c < 4; ++c) (gate ? L[l][c].cgb : L[l][c].cwb) = put_new(c, v.data(), v.size() * 4);
                }
            }
        if (ix) {
            lin(a + "indexer.wq_b", 0, QL, 0, 4096, {0, 1, 2, 3}, &t);
            const auto v = vnni(a + "indexer.weights_proj.weight", 32, H);
            for (int c = 0; c < 4; ++c) L[l][c].iwqb = t[c], L[l][c].iwp = put_new(c, v.data(), v.size() * 4);
        }
        for (int c = 0; c < 4; ++c) {
            auto& y = L[l][c];
            y.qn = all(c, a + "q_norm.weight", "BF16");
            y.kn = all(c, a + "kv_norm.weight", "BF16");
            y.sink = put_new(c, want(a + "attn_sink", "F32").data + c * 64, 64);
            y.win = (char*)rings[c] + (size_t)l * WIN_RING * 1024;
            y.wqb = lin(a + "wq_b", 0, QL, c * 8192, 8192, {c});
            for (int g2 = 0; g2 < 2; ++g2) y.woa[g2] = lin(a + "wo_a.slice." + std::to_string(2 * c + g2), 0, 4096, 0, OL, {c});
            y.wob = lin(a + "wo_b", c * 2048, 2048, 0, H, {c});
            if (src) {
                y.cn = all(c, a + "compressor.norm.weight", "BF16");
                y.iwk = all(c, a + "indexer.wk.weight", "BF16");
                y.ikn = all(c, a + "indexer.k_norm.weight", "BF16");
                const size_t n = (size_t)opt.max_seq_len / ratio_of(l) + 128;
                y.src = {rt->dev(c, n * 256), rt->dev(c, n * 32), rt->dev(c, n * 64), rt->dev(c, n * 4), (char*)rings[c] + kWinBytes + (size_t)(l / 6) * kRawBytes, opt.keys8 ? rt->dev(c, n * 512) : nullptr};
                if (y.src.k8) rt->fill(c, y.src.k8, 0, n * 512);
                for (void* q : {y.src.kc, y.src.ks, y.src.ic, y.src.is}) rt->fill(c, q, 0, n * (q == y.src.kc ? 256 : q == y.src.ks ? 32 : q == y.src.ic ? 64 : 4));
            }
        }
        if (engram_of(l) >= 0) {
            const auto &qw = want(p + "engram.q_weight", "BF16"), &kw = want(p + "engram.k_weight", "BF16");
            for (int c = 0; c < NC; ++c) {
                L[l][c].eg = lin(p + "engram.wkv", 0, 6144, c * H, H, {c});
                if (c == 4) continue;
                std::vector<float> w(H);
                for (int i = 0; i < H; ++i) {
                    uint32_t x = (uint32_t)((const uint16_t*)qw.data)[c * H + i] << 16, z = (uint32_t)((const uint16_t*)kw.data)[c * H + i] << 16;
                    float fx, fz;
                    std::memcpy(&fx, &x, 4), std::memcpy(&fz, &z, 4);
                    w[i] = fx * fz;
                }
                L[l][c].wqk = put_new(c, w.data(), H * 4);
            }
        }
        n_exp[l] = ne;
    }
    void load_layer_experts(int l, uint8_t* const* stage) {
        const std::string p = l < NL ? "layers." + std::to_string(l) + "." : "mtp." + std::to_string(l - NL) + ".";
        void* tabs[NC];
        load_experts(l, p + "ffn.experts.", n_exp[l], p + "ffn.shared_experts", tabs, stage);
        for (int c = 0; c < NC; ++c) L[l][c].tab = tabs[c];
        st.drop_pages_prefix(p);
    }

    // ---- buffers, jobs, recording ------------------------------------------------------------------------------------
    void alloc_buffers() {
        cap = opt.max_seq_len + 128;
        for (int c = 0; c < 4; ++c) rings[c] = rt->dev(c, kRings), rt->fill(c, rings[c], 0, kRings);
        hst = (Step*)rt->host(sizeof(Step));
        hdst = (Step*)rt->host(sizeof(Step)), hconf = (float*)rt->host(64);
        for (int i = 0; i < 2; ++i) hcod[i] = (uint8_t*)rt->host(SM * 24 * 256), hsca[i] = (uint8_t*)rt->host(SM * 24 * 8);
        for (int c = 0; c < NC; ++c) {
            auto& b = B[c];
            auto f = [&](size_t n) { return zeros(c, n * 4); };
            b.st = zeros(c, sizeof(Step));
            b.h = zeros(c, SM * HC * H * 2), b.xa = zeros(c, SM * H * 2), b.x2 = f(SM * 64);
            b.mp = f(SM * 40 * 32), b.mixa = f(SM * 32), b.mixf = f(SM * 32);
            float one[SM * 32] = {};
            for (int r = 0; r < SM; ++r) one[r * 32] = 1.0f;
            b.one = put_new(c, one, sizeof one);
            const size_t box = (size_t)3 * NC * SM * 40 * 256;
            b.box = rt->mailbox(c, box_bytes = box);
            rt->fill(c, b.box, 0xFFFFFFFFu, box);
            b.err = rt->host(64);
            b.rs = f(SM * 512), b.grp = zeros(c, sizeof(Grp)), b.A = zeros(c, (size_t)72 * 2 * H * 2), b.act = zeros(c, 72 * 512 * 2);
            b.dn = f((size_t)8 * SM * H), b.er = zeros(c, SM * 6144 * 2), b.eo = f((size_t)6 * SM * H), b.eg = f(SM);
            b.lo = f((size_t)4 * SM * VS), b.hlog = (float*)rt->host((size_t)SM * VS * 4), b.hmk = (float*)rt->host((size_t)VS * 4);
            b.tap = zeros(c, SM * 3 * H * 2), b.mo = f((size_t)3 * SM * H), b.mx = zeros(c, SM * H * 2), b.mx2 = f(SM * 64);
            if (c == 4) continue;
            b.qa = f(4 * SM * QL), b.kv = f(4 * SM * HD), b.ckv = f(4 * SM * HD), b.cg = f(4 * SM * HD);
            b.q = zeros(c, SM * 8192 * 2), b.qi = zeros(c, SM * 4096 * 2), b.iw = f(SM * 512);
            b.a1 = f((size_t)10 * SM * 8192), b.ml = f(10 * SM * 32), b.o = zeros(c, SM * 8192 * 2);
            b.wa = f((size_t)4 * SM * 2048), b.wo = f((size_t)2 * SM * H), b.lat = zeros(c, SM * 512 * 2), b.topk = f(SM * 512);
            b.score = zeros(c, (size_t)SM * cap * 2), b.keep = zeros(c, (size_t)SM * 2048 * 4), b.bk = zeros(c, (size_t)SM * cap / 8 * 2);
        }
    }
    struct JobList {
        std::vector<Job> jobs;
        std::vector<uint32_t> map;
        void add(const Job& j, int tiles, int kparts) {
            const uint32_t id = (uint32_t)jobs.size();
            jobs.push_back(j);
            for (int k = 0; k < kparts; ++k)
                for (int t = 0; t < tiles; ++t) map.push_back(id << 24 | (uint32_t)t << 8 | (uint32_t)k);
        }
    };
    static Job job(const Lin& w, const void* in, int mode, int kb, void* out, int out_stride, int in_stride) {
        Job j;
        j.w = w.w, j.suh = w.suh, j.svh = w.svh, j.bits = w.bits, j.tile_words = w.tile_words;
        j.in = (uint64_t)in, j.in_mode = mode, j.kb = kb, j.in_stride = in_stride;
        j.out = (uint64_t)out, j.out_stride = out_stride, j.part_out = SM * out_stride;
        return j;
    }
    void make_jobs(int l, int c) {
        auto& y = L[l][c];
        auto& b = B[c];
        JobList j;
        auto seal = [&](int k) { y.nmap[k] = (int)j.map.size(); if (!j.map.empty()) y.map[k] = put_new(c, j.map.data(), j.map.size() * 4); j.map.clear(); };
        if (y.eg) j.add(job(y.eg, b.er, 1, 8, b.eo, H, 6144), 40, 6);
        seal(0);
        if (c < 4) {
            auto from_x = [&](const Lin& w, void* out, int n) {
                Job q = job(w, b.xa, 1, 10, out, n, H);
                q.nw = (uint64_t)y.nwa, q.x2 = (uint64_t)b.x2;
                j.add(q, n / 128, 4);
            };
            from_x(y.wqa, b.qa, QL);
            from_x(y.wkv, b.kv, HD);
            if (y.ckv) from_x(y.ckv, b.ckv, HD);
            if (y.cgate) from_x(y.cgate, b.cg, HD);
            seal(1);
            const uint64_t cs = (uint64_t)b.st + (ratio_of(l) ? offsetof(Step, csc) : offsetof(Step, csm));
            auto from_q = [&](const Lin& w, void* out, int n, int post) {
                Job q = job(w, b.qa, 3, 10, out, 0, QL);
                q.P = 4, q.part_stride = SM * QL, q.nw = (uint64_t)y.qn, q.post = post, q.cs = cs;
                j.add(q, n / 128, 1);
            };
            from_q(y.wqb, b.q, 8192, 1);
            if (y.iwqb) from_q(y.iwqb, b.qi, 4096, 2);
            seal(2);
            for (int g = 0; g < 2; ++g) j.add(job(y.woa[g], (uint16_t*)b.o + g * 4096, 1, 8, (float*)b.wa + g * OL, 2048, 8192), 8, 4);
            seal(3);
            Job q = job(y.wob, b.wa, 2, 8, b.wo, H, 2048);
            q.P = 4, q.part_stride = SM * 2048;
            j.add(q, 40, 2);
            seal(4);
            if (l >= NL) {
                Job k = job(y.wkv, b.mx, 1, 10, b.kv, HD, H);
                k.nw = (uint64_t)mnorm[c], k.x2 = (uint64_t)b.mx2;
                j.add(k, 4, 4);
                seal(5);
            }
        }
        if (!j.jobs.empty()) y.jobs = put_new(c, j.jobs.data(), j.jobs.size() * sizeof(Job));
    }
    // One layer (model or DSpark) of S rows into r. pm: the mix whose "pre" made the current input.
    struct Pass { int S, par = 0; void* pm; Src src; void* box[5]; };
    void* cs_at(int c, size_t off) { return (char*)B[c].st + off; }
    void sum(Rec& r, Pass& q, int c, void* part, int P, int mute, void* mix) {
        auto& b = B[c];
        r.run("tp5_sum", 5u * q.S, 1, 1, part, P, (int)(SM * H), q.S, c, mute, q.par, q.box[0], q.box[1], q.box[2], q.box[3], q.box[4], b.err, b.h, mix, b.xa, b.x2);
        q.par ^= 1;
        r.barrier();
    }
    void layer(Rec& r, Pass& q, int l, int c) {
        auto& b = B[c];
        auto& y = L[l][c];
        const int S = q.S, li = engram_of(l), ra = ratio_of(l);
        const uint32_t s = (uint32_t)S;
        Src& src = q.src;
        const bool mtp = l >= NL;
        void* cs = cs_at(c, ra ? offsetof(Step, csc) : offsetof(Step, csm));                 // the rows' positions
        void* csg = cs_at(c, ra == 2 ? offsetof(Step, csl) : offsetof(Step, csc));             // first position of their groups
        if (li >= 0) {
            r.run("tp5_eg_rows", 24 * s, 1, 1, hcod[li], hsca[li], b.er);
            r.barrier();
            r.run("tp5_lin", (uint32_t)y.nmap[0], 1, 1, y.jobs, y.map[0], S, kNormEps);
            r.barrier();
            if (c < 4) {
                r.run("tp5_eg_gate", s, 1, 1, b.h, b.eo, 6, (int)(SM * H), y.wqk, b.eg, c, kNormEps);
                r.barrier();
            }
            r.run("tp5_eg_inject", 5 * s, 1, 1, b.eo, 6, (int)(SM * H), b.eg, S, c, q.par, q.box[0], q.box[1], q.box[2], q.box[3], q.box[4], b.err, b.h, q.pm, b.xa, b.x2);
            q.par ^= 1;
            r.barrier();
        }
        // attention
        if (c < 4) {
            r.run("tp5_lin", (uint32_t)y.nmap[1], 1, 1, y.jobs, y.map[1], S, kNormEps);
            if (y.cwb) r.run("tp5_route_score", HD / 16, 1, 1, b.xa, b.x2, y.nwa, y.cwb, b.ckv, S, 2, kNormEps);
            if (y.cgb) r.run("tp5_route_score", HD / 16, 1, 1, b.xa, b.x2, y.nwa, y.cgb, b.cg, S, 2, kNormEps);
            if (y.iwp) r.run("tp5_route_score", 2, 1, 1, b.xa, b.x2, y.nwa, y.iwp, b.iw, S, 1, kNormEps);
        }
        if (dspark && l >= NL - NM && l < NL) r.run("tp5_tap", 5 * s, 1, 1, b.h, b.tap, l - (NL - NM), S);
        r.run("tp5_mix1", 40, 1, 1, b.h, y.fna, b.mp, S);
        r.barrier();
        if (c < 4) {
            r.run("tp5_lin", (uint32_t)y.nmap[2], 1, 1, y.jobs, y.map[2], S, kNormEps);
            r.run("tp5_kvwin", s, 1, 1, b.kv, 4, (int)(SM * HD), y.kn, b.st, cs, y.win, 0, WIN_RING - 1, kNormEps);
            if (y.src.kc) {
                src = y.src;
                r.run("tp5_latent", s, 1, 1, b.ckv, y.cwb ? 1 : 4, b.cg, y.cgb ? 1 : 4, (int)(SM * HD), y.cn, b.st, csg, ra, src.raw, b.lat, src.kc, src.ks, src.k8, kNormEps);
            }
        }
        r.run("tp5_mix2", s, 1, 1, b.mp, y.sba, b.mixa, kNormEps, kHcEps, kSinkhorn);
        r.barrier();
        if (c < 4) {
            if (y.src.kc) {
                r.run("tp5_ixkey", s, 1, 1, b.lat, y.iwk, y.ikn, b.st, csg, ra, src.ic, src.is, kNormEps);
                r.barrier();
            }
            if (y.iwp) {
                const float ws = (float)(std::pow(128.0, -0.5) * std::pow(32.0, -0.5));
                if (l > 20) {                                  // only the best blocks of layer 20
                    r.run("tp5_ixkept", 32, s, 1, b.qi, b.iw, src.ic, src.is, b.keep, b.st, ra, cap, ws, b.score);
                    r.barrier();
                    r.group("tp5_ixpick_kept", 1024);
                    r.run("tp5_ixpick_kept", s, 1, 1, b.score, b.keep, b.st, ra, 0, cap, b.topk);
                } else {
                    r.run("tp5p_ixscore", 128, 1, 1, b.qi, b.iw, src.ic, src.is, b.st, ra, 0, S, cap, ws, b.score, b.bk);
                    r.barrier();
                    r.group("tp5_ixpick", 1024);
                    r.run("tp5_ixpick", s, 1, 1, b.score, b.bk, b.st, ra, 0, cap, b.topk);
                    if (l == 20) r.group("tp5_ixblocks", 1024), r.run("tp5_ixblocks", s, 1, 1, b.bk, b.st, ra, 0, cap, b.keep);
                }
                r.barrier();
            }
            const int nwin = mtp ? 3 : 2, nseg = ra ? 10 : nwin;
            r.run("tp5_attn1", (uint32_t)nseg, s, 1, b.q, y.win, src.kc, src.ks, src.k8, b.topk, b.st, nwin, b.a1, b.ml);
            r.barrier();
            r.run("tp5_attn2", 8, s, 1, b.a1, b.ml, y.sink, cs, nseg, b.o);
            r.barrier();
            r.run("tp5_lin", (uint32_t)y.nmap[3], 1, 1, y.jobs, y.map[3], S, kNormEps);
            r.barrier();
            r.run("tp5_lin", (uint32_t)y.nmap[4], 1, 1, y.jobs, y.map[4], S, kNormEps);
            r.barrier();
        }
        sum(r, q, c, c < 4 ? b.wo : b.dn, 2, 1, b.mixa);
        // experts
        const int ne = mtp ? ME : E, tk = mtp ? MTOPK : TOPK;
        r.run("tp5_route_score", (uint32_t)ne / 16, 1, 1, b.xa, b.x2, y.nwf, y.gate, b.rs, S, 0, kNormEps);
        r.run("tp5_mix1", 40, 1, 1, b.h, y.fnf, b.mp, S);
        r.barrier();
        r.run("tp5_route_pick", 1, 1, 1, b.rs, y.bias, b.grp, S, ne, tk, 1.5f);
        r.run("tp5_mix2", s, 1, 1, b.mp, y.sbf, b.mixf, kNormEps, kHcEps, kSinkhorn);
        r.barrier();
        r.run("tp5_rot", 10, (uint32_t)(tk + 1) * s, 1, b.xa, b.x2, y.nwf, b.grp, y.tab, b.A, kNormEps);
        r.barrier();
        r.run("tp5_gu", 1, 4, 1 + (uint32_t)tk * s, b.grp, y.tab, b.A, b.act);
        r.barrier();
        r.run("tp5_down", 40, 8, 1, b.grp, y.tab, b.act, b.dn, S);
        r.barrier();
        sum(r, q, c, b.dn, 8, 0, b.mixf);
        q.pm = b.mixf;
    }
    Pass pass(int S, int c) {
        Pass q{S, 0, B[c].one, {}, {}};
        for (int o = 0; o < NC; ++o) q.box[o] = B[o].box;
        return q;
    }
    // The rows' DSpark context: projected taps, summed over the cards, into the window of every draft layer.
    void draft_context(Rec& r, Pass& q, int c) {
        auto& b = B[c];
        const uint32_t s = (uint32_t)q.S;
        r.run("tp5_sum_row", 5 * s, 1, 1, b.mo, 3, (int)(SM * H), q.S, c, 2, q.box[0], q.box[1], q.box[2], q.box[3], q.box[4], b.err, b.mx, b.mx2);
        r.barrier();
        for (int m = NL; m < NL + NM && c < 4; ++m) {
            auto& y = L[m][c];
            r.run("tp5_lin", (uint32_t)y.nmap[5], 1, 1, y.jobs, y.map[5], q.S, kNormEps);
            r.barrier();
            r.run("tp5_kvwin", s, 1, 1, b.kv, 4, (int)(SM * HD), y.kn, b.st, cs_at(c, offsetof(Step, csm)), y.win, 0, WIN_RING - 1, kNormEps);
            r.barrier();
        }
    }
    struct Pre;
    std::unique_ptr<Pre> pre;
    void pre_alloc();
    void pre_prepare(int set, const int32_t* tok, int pos0, int n, int end, bool first, const std::function<bool()>& idle);
    void plan_early(int front, int shift, int s0, bool any);
    void plan_rest(int n, int s0, int c2);
    void pre_run(int set, int c, int end);
    bool recover();
    bool prefill(const int32_t* tok, int n, int pos0, int chunk, const std::function<bool()>& abort);
    void emb_send(Rec& r, int c, const void* tok, int rows, const std::array<void*, NC>& box) {
        const int n = emb0[c + 1] - emb0[c];
        r.run("tp5_emb_send", (uint32_t)(rows * n + 7) / 8, 1, 1, etab[c], tok, rows, emb0[c], n, box[0], box[1], box[2], box[3], box[4]);
    }
    // a step's data and embeddings
    void begin(Rec& r, int c, Step* hs, int S) {
        auto& b = B[c];
        emb_send(r, c, hs->tok, S, ebox);
        r.run("tp5_emb_take", 5u * (uint32_t)S, 1, 1, hs, b.st, ebox[c], emb0[1], b.err, b.h, b.xa, b.x2, S);
    }
    static size_t emb_box() { return (size_t)SM * 40 * 256; }      // of a step
    void place_embeddings();
    void record(int S) {
        for (int c = 0; c < NC; ++c) {
            auto& b = B[c];
            rec[S][c] = std::make_unique<Rec>(*rt, c, opt.timed);
            Rec& r = *rec[S][c];
            const uint32_t s = (uint32_t)S;
            Pass q = pass(S, c);
            begin(r, c, hst, S);
            r.barrier();
            for (int l = 0; l < opt.layers; ++l) layer(r, q, l, c);
            r.run("tp5_lin", (uint32_t)b.nhmap, 1, 1, b.hjobs, b.hmap, S, kNormEps);
            if (dspark) r.run("tp5_lin", (uint32_t)b.nmpmap, 1, 1, b.hjobs, b.mpmap, S, kNormEps);
            r.barrier();
            r.run("tp5_head_sum", VS / 128, s, 1, b.lo, 4, (int)(SM * VS), VS, b.hlog);
            if (dspark) draft_context(r, q, c);      // after the head's launch: both only read what the barrier above covers
            r.barrier();
            r.close();
        }
    }
    void record_draft() {
        for (int c = 0; c < NC; ++c) {
            auto& b = B[c];
            draft[c] = std::make_unique<Rec>(*rt, c, opt.timed);
            Rec& r = *draft[c];
            Pass q = pass(BLOCK, c);
            begin(r, c, hdst, BLOCK);
            r.barrier();
            for (int m = 0; m < NM; ++m) layer(r, q, NL + m, c);
            r.run("tp5_lin", (uint32_t)b.nhmap, 1, 1, b.hjobs, b.hmap2, BLOCK, kNormEps);
            if (c == 0) r.run("tp5_conf", BLOCK, 1, 1, b.xa, b.cw, hconf);
            r.barrier();
            r.close();
            for (int i = 0; i < BLOCK; ++i) {
                markov[i][c] = std::make_unique<Rec>(*rt, c);
                Rec& k = *markov[i][c];
                if (c < 4) k.run("tp5_mk_send", 1, 1, 1, mtab[c], hprev, c * (V / 4), V / 4, ebox[0], ebox[1], ebox[2], ebox[3], ebox[4]);
                k.run("tp5_mk_take", 1, 1, 1, ebox[c], b.err, mrow[c]);
                k.barrier();
                k.run("tp5_markov", (VS + 255) / 256, 1, 1, b.lo, 4, (int)(SM * VS), VS, i, mrow[c], b.mw2, b.hmk);
                markov[i][c]->barrier();
                markov[i][c]->close();
            }
        }
    }

    void load(const std::string& dir) {
        const auto t0 = std::chrono::steady_clock::now();
        auto say = [&](const std::string& s) {
            std::fprintf(stderr, "[tp5] %6.1f s  %s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), s.c_str());
        };
        st.open_dir(dir);
        rt = std::make_unique<Rt>(NC);
        rt->load_module(opt.kernel_dir + "/dsv41_tp5_bmg_g31.bin");
        rt->load_module(opt.kernel_dir + "/dsv41_tp5_pre_bmg_g31.bin");
        say("kernels ready");
        alloc_buffers();
        std::vector<uint8_t*> stage(kLoadThreads);
        for (auto& p : stage) p = (uint8_t*)rt->host(16u << 20);
        for (int l = 0; l < opt.layers; ++l) {
            load_layer(l);
            for (int c = 0; c < NC; ++c) make_jobs(l, c);
        }
        say("attention weights and KV on the cards");
        dspark = opt.dspark && opt.layers == NL && st.has("mtp.0.main_proj.trellis");
        void* mout[NC] = {};
        if (dspark) {
            for (int c = 0; c < NC; ++c) {
                mnorm[c] = all(c, "mtp.0.main_norm.weight", "BF16");
                mout[c] = all(c, "mtp.2.norm.weight", "BF16");
                mproj[c] = lin("mtp.0.main_proj", c * 3072, 3072, 0, H, {c});
            }
            for (int m = NL; m < NL + NM; ++m) {
                load_layer(m);
                for (int c = 0; c < NC; ++c) make_jobs(m, c);
            }
            const std::string h = "mtp.2.markov_head.";
            const bool alt = st.has(h + "markov_w1.weight");
            mk_embed = want(h + (alt ? "markov_w1.weight" : "embed.weight"), "BF16").data;
            const auto w2 = vnni(h + (alt ? "markov_w2.weight" : "head.weight"), V, MR);
            for (int c = 0; c < NC; ++c) B[c].mw2 = put_new(c, w2.data() + (size_t)c * VS * MR / 2, (size_t)VS * MR * 2);
            const auto& cf = st.get("mtp.2.confidence_head.proj.weight");
            conf_w.resize(H + MR);
            for (int i = 0; i < H + MR; ++i) {
                if (cf.dtype == "F32") { std::memcpy(&conf_w[i], cf.data + 4 * i, 4); continue; }
                if (cf.dtype != "BF16") throw std::runtime_error("tp5: confidence head is " + cf.dtype);
                const uint32_t u = (uint32_t)((const uint16_t*)cf.data)[i] << 16;
                std::memcpy(&conf_w[i], &u, 4);
            }
            B[0].cw = put_new(0, conf_w.data(), H * 4);
            conf_tok.resize(V);
            parallel(64, 16, [&](int, int i) {
                for (int t = (int)((long)V * i / 64); t < (int)((long)V * (i + 1) / 64); ++t) {
                    double z = 0;
                    for (int j = 0; j < MR; ++j) {
                        const uint32_t u = (uint32_t)((const uint16_t*)mk_embed)[(size_t)t * MR + j] << 16;
                        float f;
                        std::memcpy(&f, &u, 4);
                        z += (double)f * conf_w[H + j];
                    }
                    conf_tok[t] = z;
                }
            });
        }
        for (int c = 0; c < NC; ++c) {
            auto& b = B[c];
            head[c] = lin("head", 0, H, c * VS, VS, {c});
            fnorm[c] = all(c, "norm.weight", "BF16");
            std::vector<Job> jobs;
            auto list = [&](const Job& j, int tiles, int kparts, void*& map) {
                JobList k;
                k.jobs = jobs;
                k.add(j, tiles, kparts);
                jobs = k.jobs;
                map = put_new(c, k.map.data(), k.map.size() * 4);
                return (int)k.map.size();
            };
            Job q = job(head[c], b.xa, 1, 10, b.lo, VS, H);
            q.nw = (uint64_t)fnorm[c], q.x2 = (uint64_t)b.x2;
            b.nhmap = list(q, VS / 128, 4, b.hmap);
            if (dspark) {
                q.nw = (uint64_t)mout[c];
                list(q, VS / 128, 4, b.hmap2);
                b.nmpmap = list(job(mproj[c], (uint16_t*)b.tap + c * 3072, 1, 8, b.mo, H, 3 * H), 40, 3, b.mpmap);
            }
            b.hjobs = put_new(c, jobs.data(), jobs.size() * sizeof(Job));
        }
        load_rope(dir);
        load_engram(dir);
        pre_alloc();
        plan_memory();
        for (int l = 0; l < (dspark ? NL + NM : opt.layers); ++l) {
            load_layer_experts(l, stage.data());
            if (l % 5 == 4 || l + 1 == opt.layers || l + 1 == NL + NM) say("experts of layer " + std::to_string(l) + " on the cards");
        }
        for (auto p : stage) rt->free_host(p);
        place_embeddings();
        if (idle_drafts) say(std::to_string(idle_drafts) + " of the " + std::to_string(NM * ME) + " draft experts, the ones hardly ever used, are left out for the context");
        if (!emb_vram) say("token embeddings stay in system memory");
        for (int c = 0; c < NC; ++c) say("card " + std::to_string(c) + ": " + std::to_string(rt->cards[c].allocated >> 20) + " MiB, " + std::to_string(rt->vram_free(c) >> 20) + " MiB free");
        for (int s = 1; s <= SM; ++s) record(s);
        if (dspark) record_draft();
        say("ready");
    }
    void load_rope(const std::string& dir);
    void load_engram(const std::string& dir) {
        for (const auto& d : opt.engram_dirs)
            for (const auto& f : std::filesystem::directory_iterator(d))
                if (f.path().extension() == ".safetensors") est.open_file(f.path().string());
        if (const std::string f = dir + "/engram_meta.safetensors"; !st.has("engram.token_map") && std::filesystem::exists(f)) est.open_file(f);
        auto take = [&](const char* n, auto& out) {
            const auto& t = (st.has("engram.token_map") ? st : est).get(std::string("engram.") + n);
            out.resize(t.nbytes / sizeof(out[0]));
            std::memcpy(out.data(), t.data, t.nbytes);
        };
        hash.n_layers = 2, hash.max_ngram = 4, hash.n_heads = 8;
        take("token_map", hash.token_map), take("hash_multipliers", hash.multipliers), take("hash_primes", hash.primes), take("hash_offsets", hash.offsets);
        std::vector<int32_t> pad;
        take("pad_id", pad);
        hash.pad_id = pad[0];
        std::vector<const SafetensorsStore*> stores{&st, &est};
        std::vector<std::string> dirs{model_dir};
        for (const auto& d : opt.engram_dirs) dirs.push_back(d);
        store = std::make_unique<DsEngramStore>(stores, dirs, std::vector<int>{1, 14}, std::vector<int64_t>{384006168, 384016682}, DsEngramFormat::Fp8, 1024, 1);
        engram = std::make_unique<tp5::EngramReader>(*store);
    }
    std::string model_dir;

    void fill_rows(Step* st_, const int32_t* tok, int n, int pos0) {
        st_->pos0 = pos0, st_->S = n;
        for (int r = 0; r < n; ++r) {
            if (tok[r] < 0 || tok[r] >= V) throw std::runtime_error("tp5: token id out of range");
            st_->tok[r] = tok[r];
            const float p = (float)(pos0 + r), q = (float)std::max(pos0 + r - 1, 0);
            for (int i = 0; i < 32; ++i) {
                st_->csm[r][2 * i] = std::cos(p * fm[i]), st_->csm[r][2 * i + 1] = std::sin(p * fm[i]);
                st_->csc[r][2 * i] = std::cos(p * fc[i]), st_->csc[r][2 * i + 1] = std::sin(p * fc[i]);
                st_->csl[r][2 * i] = std::cos(q * fc[i]), st_->csl[r][2 * i + 1] = std::sin(q * fc[i]);
            }
        }
    }
    // A recording on every card. A kernel that waits in vain for another card's words gives up after a while: then the step, which writes the
    // same places again, gets a second chance with clean mailboxes.
    void run(std::array<std::unique_ptr<Rec>, NC>& r) {
        for (int tries = 0;; ++tries) {
            try {
                for (auto& x : r) x->submit();
                for (auto& x : r) x->wait();
            } catch (const std::exception& e) { the_end(e.what()); }
            std::string bad;
            for (int c = 0; c < NC; ++c)
                if (const int o = *(volatile int*)B[c].err) bad = "tp5: card " + std::to_string(c) + " waited in vain for card " + std::to_string(o - 1);
            if (bad.empty()) return;
            clear_boxes();
            if (tries) throw std::runtime_error(bad);
            std::fprintf(stderr, "[tp5] %s. The step runs again.\n", bad.c_str());
        }
    }
    void clear_boxes() {      // every queue is through
        for (int c = 0; c < NC; ++c) {
            rt->fill(c, B[c].box, 0xFFFFFFFFu, box_bytes), rt->fill(c, ebox[c], 0xFFFFFFFFu, emb_box());
            *(volatile int*)B[c].err = 0;
        }
    }
    [[noreturn]] static void the_end(const char* what) {      // nothing in this process can bring a card back
        std::fprintf(stderr, "[tp5] %s, and the cards do not answer any more. The process ends.\n", what);
        std::_Exit(70);
    }
    void fill_step(const int32_t* tok, int n, int pos0) {
        fill_rows(hst, tok, n, pos0);
        hash.hash(tok, n, pos0, erows);
        std::vector<int64_t> rows((size_t)n * 24);
        for (int li = 0; li < 2; ++li) {
            for (int t = 0; t < n; ++t) std::memcpy(&rows[(size_t)t * 24], &erows[((size_t)t * 2 + li) * 24], 24 * 8);
            engram->fetch(li, rows.data(), rows.size(), hcod[li], hsca[li]);
        }
    }
};

void DeepseekV41Tp5::Impl::load_rope(const std::string& dir) {
    // rope_theta 10000 for the uncompressed layers; compress_rope_theta with the config's YaRN scaling for the others
    std::ifstream f(dir + "/config.json");
    const std::string js((std::istreambuf_iterator<char>(f)), {});
    auto num = [&](const char* k, double dflt) {
        const size_t at = js.find(std::string("\"") + k + "\"");
        if (at == std::string::npos) return dflt;
        return std::strtod(js.c_str() + js.find(':', at) + 1, nullptr);
    };
    const double tm = num("rope_theta", 10000), tc = num("compress_rope_theta", 160000), factor = num("factor", 1), orig = num("original_max_position_embeddings", 0),
                 bf = num("beta_fast", 32), bs = num("beta_slow", 1);
    std::fprintf(stderr, "[tp5] rope: theta %g / %g, yarn factor %g, original %g, beta %g / %g\n", tm, tc, factor, orig, bf, bs);
    for (int i = 0; i < 32; ++i) fm[i] = 1.0f / std::pow((float)tm, (float)(2 * i) / 64.0f), fc[i] = 1.0f / std::pow((float)tc, (float)(2 * i) / 64.0f);
    if (orig > 0) {
        auto corrected = [&](double rot) { return 64 * std::log(orig / (rot * 2 * M_PI)) / (2 * std::log(tc)); };
        const int low = std::max((int)std::floor(corrected(bf)), 0), high = std::min((int)std::ceil(corrected(bs)), 63);
        const float den = (float)std::max((double)(high - low), 1e-3);
        for (int i = 0; i < 32; ++i) {
            const float ramp = std::min(1.0f, std::max(0.0f, ((float)i - (float)low) / den)), smooth = 1.0f - ramp;
            fc[i] = fc[i] / (float)factor * (1.0f - smooth) + fc[i] * smooth;
        }
    }
}

#include "dsv41_tp5_prefill.inl"

DeepseekV41Tp5::DeepseekV41Tp5(const std::string& dir, const Tp5Options& opt) : m_(std::make_unique<Impl>()) {
    m_->opt = opt;
    m_->model_dir = dir;
    m_->load(dir);
}
DeepseekV41Tp5::~DeepseekV41Tp5() = default;
void DeepseekV41Tp5::before_driver() { tp5::small_preemption_area(); }

void DeepseekV41Tp5::step(const int32_t* tokens, int n, int pos0) {
    auto& m = *m_;
    if (n < 1 || n > kRows || pos0 < 0 || pos0 + n > m.opt.max_seq_len) throw std::runtime_error("tp5: bad step");
    m.fill_step(tokens, n, pos0);
    m.run(m.rec[n]);
    m.last_S = n;
}
DeepseekV41Tp5::Snapshot DeepseekV41Tp5::snapshot() {
    Snapshot s;
    s.data.resize(Impl::kRings);
    m_->rt->get(0, s.data.data(), m_->rings[0], Impl::kRings);      // the attention cards hold equal copies
    return s;
}
void DeepseekV41Tp5::restore(const Snapshot& s) {
    if (s.data.size() != Impl::kRings) throw std::runtime_error("tp5: bad snapshot");
    for (int c = 0; c < 4; ++c) m_->rt->put(c, m_->rings[c], s.data.data(), Impl::kRings);
}
std::string DeepseekV41Tp5::describe() const {
    std::string s = "DeepSeek-V4.1-Flash on five cards (TP5), max_seq " + std::to_string(m_->opt.max_seq_len) + (m_->opt.keys8 ? ", KV k8v4" : ", KV fp4") + (m_->dspark ? ", DSpark" : "") + ", VRAM MiB";
    for (const auto& c : m_->rt->cards) s += " " + std::to_string(c.allocated >> 20);
    return s;
}
std::string DeepseekV41Tp5::engram_stats() const { return std::to_string(m_->engram->reads) + " rows read"; }
bool DeepseekV41Tp5::prefill(const int32_t* tokens, int n, int pos0, int chunk, const std::function<bool()>& abort) {
    auto& m = *m_;
    if (n < 1 || pos0 < 0 || pos0 + n > m.opt.max_seq_len) throw std::runtime_error("tp5: bad prefill");
    // a chunk starts at an even position (pairs of the compressed KV); short leftovers go through the decode path
    if (pos0 & 1) step(tokens, 1, pos0), ++tokens, --n, ++pos0;
    if (n > 32) {
        try {
            if (!m.prefill(tokens, n, pos0, chunk, abort)) return false;
        } catch (const std::exception& e) {
            if (m.recover()) throw PromptLost(e.what());
            m.the_end(e.what());
        }
        m.last_S = 1;
        return true;
    }
    for (int k; n > 0; tokens += k, pos0 += k, n -= k) k = std::min(n, kRows), step(tokens, k, pos0);
    return true;
}
std::string DeepseekV41Tp5::placement() const {
    std::string s = m_->emb_vram ? "every weight on the cards" : "every weight on the cards but the token embeddings, in system memory";
    if (m_->idle_drafts) s += ", " + std::to_string(m_->idle_drafts) + " of the " + std::to_string(NM * ME) + " draft experts, hardly ever used, left out";
    return s;
}
int DeepseekV41Tp5::last_rows() const { return m_->last_S; }
bool DeepseekV41Tp5::has_dspark() const { return m_->dspark; }
void DeepseekV41Tp5::draft_begin(int anchor, int pos_next) {
    auto& m = *m_;
    const int32_t t[BLOCK] = {anchor, NOISE, NOISE, NOISE, NOISE};
    m.fill_rows(m.hdst, t, BLOCK, pos_next);
    m.run(m.draft);
}
void DeepseekV41Tp5::draft_row(int i, int prev, float* conf) {
    auto& m = *m_;
    if (prev < 0 || prev >= V) throw std::runtime_error("tp5: token id out of range");
    *m.hprev = prev;
    m.run(m.markov[i]);
    if (conf) *conf = (float)(m.hconf[i] + m.conf_tok[prev]);
}
const float* DeepseekV41Tp5::draft_logits(int card) const { return m_->B[card].hmk; }
const float* DeepseekV41Tp5::logits(int card, int row) const { return m_->B[card].hlog + (size_t)row * VS; }
void DeepseekV41Tp5::logits_row(int row, float* out) const {
    for (int c = 0; c < NC; ++c) std::memcpy(out + c * VS, logits(c, row), VS * 4);
}
int DeepseekV41Tp5::argmax(int row) const {
    int best = 0;
    float v = -INFINITY;
    for (int c = 0; c < NC; ++c) {
        int at;
        const float x = tp5_host::max_at(logits(c, row), VS, at);
        if (x > v) v = x, best = c * VS + at;
    }
    return best;
}
void DeepseekV41Tp5::residual(int card, int row, std::vector<uint16_t>& out) const {
    out.resize(HC * H);
    m_->rt->get(card, out.data(), (uint16_t*)m_->B[card].h + (size_t)row * HC * H, HC * H * 2);
}
static void print_spans(const std::vector<Rec::Span>& spans, const std::string& what) {
    std::map<std::string, std::pair<int, double>> sum;
    double end = 0, busy_to = 0, idle = 0;
    for (const auto& s : spans) {
        auto& x = sum[s.name];
        ++x.first, x.second += s.t1 - s.t0;
        if (s.t0 > busy_to) idle += s.t0 - busy_to;
        busy_to = std::max(busy_to, s.t1);
        end = std::max(end, s.t1);
    }
    std::printf("%s: %.0f us, %.0f us between launches\n", what.c_str(), end, idle);
    for (auto& [n, x] : sum) std::printf("  %-18s %4d launches %9.1f us  (%.2f each)\n", n.c_str(), x.first, x.second, x.second / x.first);
}
void DeepseekV41Tp5::print_times() const {
    for (int c : {0, 4}) print_spans(m_->rec[m_->last_S][c]->spans(), "card " + std::to_string(c) + ", " + std::to_string(m_->last_S) + " rows");
}
void DeepseekV41Tp5::print_prefill_times() const {
    if (!m_->pre) return;
    for (int c : {0, 4}) print_spans(m_->pre->C[c].r->spans(true), "prefill, card " + std::to_string(c));
    std::printf("host: %.1f ms waiting for the routing, %.1f ms sorting it\n", m_->pre->t_wait * 1e3, m_->pre->t_route * 1e3);
    m_->pre->t_wait = m_->pre->t_route = 0;
}

}  // namespace xe2
