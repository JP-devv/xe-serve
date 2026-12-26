// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// DeepSeek-V4.1-Flash on five cards ("TP5"): the decode / verify / draft kernels (1..8 rows, 128-GRF).
//
// Everything a layer needs is on the cards, and every launch can be recorded once: positions, visible counts and rows
// come from a small step buffer, routing is resolved on the GPU, and the cross-card sums run inside kernels.
//   * routed experts are cut along the inner dimension in 128-wide tiles, a card holds 3 or 4 of an expert's 18 tiles
//   * attention: cards 0..3 hold 16 heads (2 output groups) each; card 4 holds none
//   * two sums per layer, after wo_b and after w2, in one hop over a mailbox whose words are their own flags
#include "dsv41_tp5_util.clh"

// The routing of one call: unique experts (u = 0 is the shared expert, every row) and their (row, weight) pairs,
// contiguous per expert.
typedef struct {
    int n_u, n_p, pad[14];
    int ue[MAXU], un[MAXU], up0[MAXU], us[MAXU];
    int prow[MAXP], pexp[MAXP];
    float pw[MAXP];
} Grp;


// ------------------------------------------------------------------------------------------------------------
// EXL3 decode loops: rows of A (fp16, rotated) times one 16-column strip of a 128-column tile, over the blocks
// b0, b0 + bs, .. < nb. dot[r] = sum_k A[r][k] * w[k][col], the mul1 affine applied once at the end.
// ------------------------------------------------------------------------------------------------------------
#define STEP1(P, B0, B1) { acc = DP(as_short(xr[0][2*(P)]), B0, acc); acc = DP(as_short(xr[0][2*(P)+1]), B1, acc); }
#define STEP2(P, B0, B1) { \
    acc = DP(as_short2((ushort2)(xr[0][2*(P)], xr[1][2*(P)])), B0, acc); \
    acc = DP(as_short2((ushort2)(xr[0][2*(P)+1], xr[1][2*(P)+1])), B1, acc); }
#define STEP4(P, B0, B1) { \
    acc = DP(as_short4((ushort4)(xr[0][2*(P)], xr[1][2*(P)], xr[2][2*(P)], xr[3][2*(P)])), B0, acc); \
    acc = DP(as_short4((ushort4)(xr[0][2*(P)+1], xr[1][2*(P)+1], xr[2][2*(P)+1], xr[3][2*(P)+1])), B1, acc); }
#define STEP8(P, B0, B1) { \
    acc = DP(as_short8((ushort8)(xr[0][2*(P)], xr[1][2*(P)], xr[2][2*(P)], xr[3][2*(P)], xr[4][2*(P)], xr[5][2*(P)], xr[6][2*(P)], xr[7][2*(P)])), B0, acc); \
    acc = DP(as_short8((ushort8)(xr[0][2*(P)+1], xr[1][2*(P)+1], xr[2][2*(P)+1], xr[3][2*(P)+1], xr[4][2*(P)+1], xr[5][2*(P)+1], xr[6][2*(P)+1], xr[7][2*(P)+1])), B1, acc); }

#define PUT1(D, V) { (D)[0] = (V); }
#define PUT2(D, V) { (D)[0] = (V).s0; (D)[1] = (V).s1; }
#define PUT4(D, V) { (D)[0] = (V).s0; (D)[1] = (V).s1; (D)[2] = (V).s2; (D)[3] = (V).s3; }
#define PUT8(D, V) { (D)[0] = (V).s0; (D)[1] = (V).s1; (D)[2] = (V).s2; (D)[3] = (V).s3; (D)[4] = (V).s4; (D)[5] = (V).s5; (D)[6] = (V).s6; (D)[7] = (V).s7; }

#define DEC_CASE(BITS, RPB, BM, TF, MV) \
    case BITS: { \
        const int tot = nb * (RPB); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int blk = b0; blk < nb; blk += bs) { \
            ushort8 xr[MV]; \
            _Pragma("unroll") \
            for (int r = 0; r < (MV); ++r) xr[r] = r < M ? intel_sub_group_block_read_us8((AQ const ushort*)(A + (size_t)r * pitch + blk * 128)) : (ushort8)0; \
            _Pragma("unroll") \
            for (int r = 0; r < (MV); ++r) { \
                const float8 xf = convert_float8(as_half8(xr[r])); \
                asum[r] += (xf.s0 + xf.s1) + (xf.s2 + xf.s3) + (xf.s4 + xf.s5) + (xf.s6 + xf.s7); \
            } \
            BM(W, tot, blk, TF, STEP##MV); \
        } } break;

#define DEF_DEC(NAME, ASPACE, MV, ACCT, CASES) \
inline void NAME(global const uint* W, ASPACE const half* A, const int pitch, const int M, const int bits, \
                 const int b0, const int bs, const int nb, const int n0, const int ch, float* dot) { \
    const int N = 128; \
    ACCT acc = 0.0f; \
    float asum[MV]; \
    _Pragma("unroll") for (int r = 0; r < (MV); ++r) asum[r] = 0.0f; \
    switch (bits) { CASES(MV) default: break; } \
    float t[MV]; \
    PUT##MV(t, acc) \
    _Pragma("unroll") \
    for (int r = 0; r < (MV); ++r) dot[r] = fma(t[r], EXL3_C_MUL1_F32, sub_group_reduce_add(asum[r]) * EXL3_D_MUL1_F32); \
}

#define CASES_EXP(MV) \
    DEC_CASE(3, 6, EXL3_BLK_STEP_b3, exl3_tile_f16_raw_from_v4, MV) \
    DEC_CASE(4, 8, EXL3_BLK_STEP_b4, exl3_tile_f16_raw_from_v4, MV) \
    DEC_CASE(5, 10, EXL3_BLK_STEP_b5, exl3_tile_f16_raw_from_v4, MV) \
    DEC_CASE(6, 12, EXL3_BLK_STEP_b6, exl3_tile_f16_raw_from_v4, MV) \
    DEC_CASE(7, 14, EXL3_BLK_STEP_b7, exl3_tile_f16_raw_from_v4, MV) \
    DEC_CASE(8, 16, EXL3_BLK_STEP_b8, exl3_tile_f16_raw_from_v4, MV) \
    DEC_CASE(10, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_raw_from_v4, MV) \
    DEC_CASE(12, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_raw, MV)
#define CASES_LIN(MV) \
    DEC_CASE(8, 16, EXL3_BLK_STEP_b8, exl3_tile_f16_raw_from_v4, MV) \
    DEC_CASE(10, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_raw_from_v4, MV) \
    DEC_CASE(12, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_raw, MV)

#define AQ global
DEF_DEC(dec_g1, global, 1, float, CASES_EXP)
DEF_DEC(dec_g2, global, 2, float2, CASES_EXP)
DEF_DEC(dec_g4, global, 4, float4, CASES_EXP)
DEF_DEC(dec_g8, global, 8, float8, CASES_EXP)
#undef AQ
#define AQ local
DEF_DEC(dec_l1, local, 1, float, CASES_LIN)
DEF_DEC(dec_l2, local, 2, float2, CASES_LIN)
DEF_DEC(dec_l4, local, 4, float4, CASES_LIN)
DEF_DEC(dec_l8, local, 8, float8, CASES_LIN)
#undef AQ

#define DEC_ROWS(PFX, W, A, PITCH, M, BITS, B0, BS, NB, N0, CH, DOT) \
    if ((M) == 1) PFX##1(W, A, PITCH, M, BITS, B0, BS, NB, N0, CH, DOT); \
    else if ((M) == 2) PFX##2(W, A, PITCH, M, BITS, B0, BS, NB, N0, CH, DOT); \
    else if ((M) <= 4) PFX##4(W, A, PITCH, M, BITS, B0, BS, NB, N0, CH, DOT); \
    else PFX##8(W, A, PITCH, M, BITS, B0, BS, NB, N0, CH, DOT);

// ------------------------------------------------------------------------------------------------------------
// Router: scores of all experts for S rows. gate: VNNI [E/16][HD/2][16] u32. raw = 0: sqrt(softplus(.)); raw = 1: bf16
// dot products (the indexer's head weights); raw = 2: the fp32 dot products (bf16 compressor weights).
// Grid (E/16, ceil(rows / 8)), local 256; out [row][512].
// ------------------------------------------------------------------------------------------------------------
WGS(256) SGA
kernel void tp5_route_score(global const ushort* xa, global const float* x2, global const ushort* nw,
                            global const uint* gate, global float* out, const int rows, const int raw, const float eps) {
    const int g = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id(), r0 = get_group_id(1) * SMAX;
    const int S = min(rows - r0, SMAX);
    local float part[16][SMAX][16];
    float ri[SMAX];
    xa += (size_t)r0 * HD; x2 += (size_t)r0 * 64; out += (size_t)r0 * 512;
    for (int r = 0; r < SMAX; ++r) ri[r] = r < S ? row_rinv(x2, r, eps) : 0.0f;
    const int d0 = sg * (HD / 16);
    global const uint* gp = gate + ((size_t)g * (HD / 2) + d0 / 2) * 16;
    float8 acc = 0.0f;
    for (int i = 0; i < HD / 256; ++i) {
        const float w = bf2f(intel_sub_group_block_read_us(nw + d0 + i * 16));
        ushort8 a = 0;
        #pragma unroll
        for (int r = 0; r < SMAX; ++r)
            if (r < S) a[r] = f2bf(w * (bf2f(intel_sub_group_block_read_us(xa + (size_t)r * HD + d0 + i * 16)) * ri[r]));
        acc = DPB(as_short8(a), as_int8(intel_sub_group_block_read8(gp + i * 128)), acc);
    }
    #pragma unroll
    for (int r = 0; r < SMAX; ++r) if (r < S) intel_sub_group_block_write((local uint*)&part[sg][r][0], as_uint(acc[r]));
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < S) {
        float v = 0.0f;
        for (int i = 0; i < 16; ++i) v += as_float(intel_sub_group_block_read((local const uint*)&part[i][sg][0]));
        const float o = raw == 2 ? v : raw ? bfr(v) : sqrt(v > 20.0f ? v : log1p(exp(v)));
        intel_sub_group_block_write((global uint*)(out + (size_t)sg * 512 + g * 16), as_uint(o));
    }
}

// Top-k of every row, then the unique experts with their (row, weight) pairs. One work-group of 256.
// us[u]: the slot (0..7) of the down projection that sums the expert; the shared expert (wide codes, every row) counts
// as three.
WGS(256) SGA
kernel void tp5_route_pick(global const float* score, global const float* bias, global Grp* G, const int S, const int E,
                           const int K, const float scale) {
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), id = get_local_id(0);
    local int le[64];
    local float lw[64];
    local int lf[64];
    if (sg < S) {
        const int nv = E >> 4;
        float sel[24];
        #pragma unroll
        for (int v = 0; v < 24; ++v)
            sel[v] = v < nv ? as_float(intel_sub_group_block_read((global const uint*)(score + (size_t)sg * 512 + v * 16)))
                            + as_float(intel_sub_group_block_read((global const uint*)(bias + v * 16))) : -INFINITY;
        float w[8], sum = 0.0f;
        int ix[8];
        for (int k = 0; k < K; ++k) {
            float best = -INFINITY;
            int bi = 0x7FFFFFF;
            #pragma unroll
            for (int v = 0; v < 24; ++v) { const int gt = sel[v] > best; best = gt ? sel[v] : best; bi = gt ? v * 16 + lane : bi; }
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const float ov = sub_group_shuffle_xor(best, off);
                const int oi = sub_group_shuffle_xor(bi, off);
                const int t = ov > best || (ov == best && oi < bi);
                best = t ? ov : best; bi = t ? oi : bi;
            }
            #pragma unroll
            for (int v = 0; v < 24; ++v) sel[v] = (v * 16 + lane) == bi ? -INFINITY : sel[v];
            ix[k] = clamp(bi, 0, E - 1);
            w[k] = score[(size_t)sg * 512 + ix[k]];
            sum += w[k];
        }
        if (lane == 0) for (int k = 0; k < K; ++k) { le[sg * K + k] = ix[k]; lw[sg * K + k] = w[k] / (sum + 1e-20f) * scale; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int n = S * K;
    int f = id;                     // first entry with my expert
    if (id < n) {
        const int e = le[id];
        for (int j = n - 1; j >= 0; --j) f = le[j] == e ? j : f;
        lf[id] = f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int nu = 0;
    if (id < n) {
        int before = 0, rank = 0, cnt = 0, u = 0;
        for (int j = 0; j < n; ++j) {
            const int fj = lf[j];
            before += fj < f;
            rank += fj == f && j < id;
            cnt += fj == f;
            u += fj == j && j < f;
        }
        const int p = S + before + rank;
        G->prow[p] = id / K;
        G->pexp[p] = le[id];
        G->pw[p] = lw[id];
        if (f == id) {
            const int uu = 1 + u;
            G->ue[uu] = le[id];
            G->un[uu] = cnt;
            G->up0[uu] = S + before;
            G->us[uu] = u < 14 ? 1 + u % 7 : (u - 14) & 7;
            nu = 1;
        }
    }
    nu = work_group_reduce_add(nu);
    if (id < S) { G->prow[id] = id; G->pexp[id] = E; G->pw[id] = 1.0f; }
    if (id == 0) { G->ue[0] = E; G->un[0] = S; G->up0[0] = 0; G->us[0] = 0; G->n_u = nu + 1; G->n_p = S + n; }
}

// x * w * rinv * suh, H128 per block, fp16: the gate and up inputs of every pair. Grid (10, pairs), local 128.
WGS(128) SGA
kernel void tp5_rot(global const ushort* xa, global const float* x2, global const ushort* nw, global const Grp* G,
                    global const Exp* tab, global half* A, const float eps) {
    const int p = get_group_id(1);
    if (p >= G->n_p) return;
    const int b = get_group_id(0) * 8 + get_sub_group_id(), up = b >= NCH, blk = b - up * NCH, lane = get_sub_group_local_id();
    const int r = G->prow[p];
    global const half* suh = (global const half*)tab[G->pexp[p]].vec + up * HD + blk * 128;
    const float ri = row_rinv(x2, r, eps);
    const ushort8 x = intel_sub_group_block_read_us8(xa + (size_t)r * HD + blk * 128);
    const ushort8 w = intel_sub_group_block_read_us8(nw + blk * 128);
    const float8 s = convert_float8(as_half8(intel_sub_group_block_read_us8((global const ushort*)suh)));
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = bfr(bf2f(w[j]) * (bf2f(x[j]) * ri)) * s[j]; fwht16v(&v[j], lane); }
    fwht8s(v);
    ushort8 o;
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = as_ushort(tohalf(v[j]));
    intel_sub_group_block_write_us8((global ushort*)(A + ((size_t)p * 2 + up) * HD + blk * 128), o);
}

// Gate and up of one (tile, expert), SwiGLU, and the rotated input of the down projection. Grid (1, 4, max experts),
// local 1024: gate / up x 4 K slices x 8 column strips.
WGS(1024) SGA
kernel void tp5_gu(global const Grp* G, global const Exp* tab, global const half* A, global half* Act) {
    const int u = get_group_id(2), tile = get_group_id(1);
    if (u >= G->n_u) return;
    global const Exp* x = tab + G->ue[u];
    const int nt = x->nt;
    if (tile >= nt) return;
    const int M = G->un[u], p0 = G->up0[u], bits = x->b13;
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), ch = lane >> 3;
    const int up = sg >> 5, ks = (sg >> 3) & 3, ns = sg & 7, n0 = ns * 16;
    local float part[2][4][SMAX][8][16];
    local float rt[SMAX][8][16];
    float dot[SMAX];
    global const uint* W = (global const uint*)x->w13 + (size_t)(tile * 2 + up) * (size_t)(NCH * 2 * bits * 128);
    DEC_ROWS(dec_g, W, A + ((size_t)p0 * 2 + up) * HD, 2 * HD, M, bits, ks, 4, NCH, n0, ch, dot)
    for (int r = 0; r < M; ++r) { fwht16v(&dot[r], lane); intel_sub_group_block_write((local uint*)&part[up][ks][r][ns][0], as_uint(dot[r])); }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int row = sg >> 3;
    if (row < M) {
        float s[2][8];
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint8 a0 = intel_sub_group_block_read8((local const uint*)&part[q][0][row][0][0]);
            const uint8 a1 = intel_sub_group_block_read8((local const uint*)&part[q][1][row][0][0]);
            const uint8 a2 = intel_sub_group_block_read8((local const uint*)&part[q][2][row][0][0]);
            const uint8 a3 = intel_sub_group_block_read8((local const uint*)&part[q][3][row][0][0]);
            const float8 t = (as_float8(a0) + as_float8(a1)) + (as_float8(a2) + as_float8(a3));
            #pragma unroll
            for (int j = 0; j < 8; ++j) s[q][j] = t[j];
        }
        global const half* v5 = (global const half*)x->vec + 3 * HD;
        const int c = tile * 128 + n0;
        const float h1 = convert_float(as_half(intel_sub_group_block_read_us((global const ushort*)(v5 + c))));
        const float h3 = convert_float(as_half(intel_sub_group_block_read_us((global const ushort*)(v5 + nt * 128 + c))));
        const float h2 = convert_float(as_half(intel_sub_group_block_read_us((global const ushort*)(v5 + nt * 256 + c))));
        const float gv = exl3_h8_row(s[0][0], s[0][1], s[0][2], s[0][3], s[0][4], s[0][5], s[0][6], s[0][7], ns) * h1;
        const float uv = exl3_h8_row(s[1][0], s[1][1], s[1][2], s[1][3], s[1][4], s[1][5], s[1][6], s[1][7], ns) * h3;
        float a = silu_f(fmin(gv, 10.0f)) * clamp(uv, -10.0f, 10.0f) * h2;
        fwht16v(&a, lane);
        intel_sub_group_block_write((local uint*)&rt[row][ns][0], as_uint(a));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < M) {
        const float8 t = as_float8(intel_sub_group_block_read8((local const uint*)&rt[row][0][0]));
        const float o = exl3_h8_row(t.s0, t.s1, t.s2, t.s3, t.s4, t.s5, t.s6, t.s7, ns);
        intel_sub_group_block_write_us((global ushort*)(Act + (size_t)(p0 + row) * 512 + tile * 128 + n0), as_ushort(tohalf(o)));
    }
}

// Down projection by output tile: every expert of one slot, weighted and summed per row. Grid (40, P), local 128;
// out [P][SMAX][HD] fp32.
WGS(128) SGA
kernel void tp5_down(global const Grp* G, global const Exp* tab, global const half* Act, global float* out, const int S) {
    const int tile = get_group_id(0), split = get_group_id(1), P = get_num_groups(1);
    const int ns = get_sub_group_id(), lane = get_sub_group_local_id(), ch = lane >> 3, n0 = ns * 16;
    local float part[2][SMAX][8][16];
    local float res[SMAX][8][16];              // in SLM: eight live rows next to the decoder would spill
    for (int r = 0; r < S; ++r) intel_sub_group_block_write((local uint*)&res[r][ns][0], 0u);
    const int nu = G->n_u;
    int par = 0;
    for (int u = 0; u < nu; ++u) {
        if (G->us[u] % P != split) continue;
        global const Exp* x = tab + G->ue[u];
        const int M = G->un[u], p0 = G->up0[u], bits = x->b2, nt = x->nt;
        float dot[SMAX];
        global const uint* W = (global const uint*)x->w2 + (size_t)tile * (size_t)(nt * 2 * bits * 128);
        DEC_ROWS(dec_g, W, Act + (size_t)p0 * 512, 512, M, bits, 0, 1, nt, n0, ch, dot)
        for (int r = 0; r < M; ++r) { fwht16v(&dot[r], lane); intel_sub_group_block_write((local uint*)&part[par][r][ns][0], as_uint(dot[r])); }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float sv = convert_float(as_half(intel_sub_group_block_read_us((global const ushort*)x->vec + 2 * HD + tile * 128 + n0)));
        for (int r = 0; r < M; ++r) {
            const float8 t = as_float8(intel_sub_group_block_read8((local const uint*)&part[par][r][0][0]));
            local uint* q = (local uint*)&res[G->prow[p0 + r]][ns][0];
            const float a = exl3_h8_row(t.s0, t.s1, t.s2, t.s3, t.s4, t.s5, t.s6, t.s7, ns) * sv * G->pw[p0 + r];
            intel_sub_group_block_write(q, as_uint(as_float(intel_sub_group_block_read((local const uint*)q)) + a));
        }
        par ^= 1;
    }
    for (int r = 0; r < S; ++r)
        intel_sub_group_block_write((global uint*)(out + ((size_t)split * SMAX + r) * HD + tile * 128 + n0),
                                    intel_sub_group_block_read((local const uint*)&res[r][ns][0]));
}

// ------------------------------------------------------------------------------------------------------------
// Dense EXL3 projections. A launch runs a list of jobs: wgmap[group] = job << 24 | tile << 8 | K part.
// in_mode 0: fp16 already rotated   1: bf16 (rms-normalised with nw / x2 when nw != 0) * suh
//         2: bf16(sum of P fp32 parts) * suh   3: as 2, rms-normalised over its K = kb * 128 values with nw
// post    0: fp32 parts   1: attention queries: RoPE on the last 64 of 512 dims, bf16 in the DPAS layout of tp5_attn1
//         2: index queries: RoPE on the last 64 of 128 dims, fp4 round trip, bf16 in the DPAS layout of tp5_ixscore
// ------------------------------------------------------------------------------------------------------------
typedef struct {
    ulong w, suh, svh, in, out, x2, cs, nw;
    int bits, kb, in_mode, post, P, in_stride, part_stride, out_stride, part_out, tile_words, pad[2];
} Job;

WGS(512) SGA
kernel void tp5_lin(global const Job* jobs, global const uint* wgmap, const int S, const float eps) {
    const uint m = wgmap[get_group_id(0)];
    global const Job* J = jobs + (m >> 24);
    const int tile = (m >> 8) & 0xFFFF, kp = m & 0xFF;
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), ch = lane >> 3, ks = sg >> 3, ns = sg & 7, n0 = ns * 16;
    const int kb = J->kb, bits = J->bits, k0 = kp * kb * 128, mode = J->in_mode;
    local half A[SMAX][1280] __attribute__((aligned(64)));
    local float part[4][SMAX][8][16];
    local float po[SMAX][8][16];
    global const half* suh = (global const half*)J->suh + k0;
    global const ushort* nw = (global const ushort*)J->nw;
    if (mode == 3) {
        for (int t = sg; t < S * kb; t += 32) {
            const int r = t / kb, b = t % kb;
            global const uint* q = (global const uint*)J->in + (size_t)r * J->in_stride + b * 128;
            float8 a = as_float8(intel_sub_group_block_read8(q));
            for (int i = 1; i < J->P; ++i) a += as_float8(intel_sub_group_block_read8(q + (size_t)i * J->part_stride));
            ushort8 o;
            float sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { o[j] = f2bf(a[j]); const float f = bf2f(o[j]); sq += f * f; }
            intel_sub_group_block_write_us8((local ushort*)&A[r][b * 128], o);
            sq = sub_group_reduce_add(sq);
            if (lane == 0) part[0][r][0][b] = sq;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int t = sg; t < S * kb; t += 32) {
        const int r = t / kb, b = t % kb;
        ushort8 o;
        if (mode == 0) {
            o = intel_sub_group_block_read_us8((global const ushort*)J->in + (size_t)r * J->in_stride + k0 + b * 128);
        } else {
            float v[8];
            if (mode == 2) {
                global const uint* q = (global const uint*)J->in + (size_t)r * J->in_stride + k0 + b * 128;
                float8 a = as_float8(intel_sub_group_block_read8(q));
                for (int i = 1; i < J->P; ++i) a += as_float8(intel_sub_group_block_read8(q + (size_t)i * J->part_stride));
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = bfr(a[j]);
            } else {
                const ushort8 x = mode == 1 ? intel_sub_group_block_read_us8((global const ushort*)J->in + (size_t)r * J->in_stride + k0 + b * 128)
                                            : intel_sub_group_block_read_us8((local const ushort*)&A[r][b * 128]);
                float ri = 1.0f;
                ushort8 w = 0x3F80;
                if (nw) {
                    if (mode == 1) {
                        ri = row_rinv((global const float*)J->x2, r, eps);
                    } else {
                        float q = 0.0f;
                        for (int i = 0; i < kb; ++i) q += part[0][r][0][i];
                        ri = 1.0f / sqrt(q / (float)(kb * 128) + eps);
                    }
                    w = intel_sub_group_block_read_us8(nw + k0 + b * 128);
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = nw ? bfr(bf2f(w[j]) * (bf2f(x[j]) * ri)) : bf2f(x[j]);
            }
            const float8 s = convert_float8(as_half8(intel_sub_group_block_read_us8((global const ushort*)suh + b * 128)));
            #pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] *= s[j]; fwht16v(&v[j], lane); }
            fwht8s(v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = as_ushort(tohalf(v[j]));
        }
        intel_sub_group_block_write_us8((local ushort*)&A[r][b * 128], o);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float dot[SMAX];
    global const uint* W = (global const uint*)J->w + (size_t)tile * J->tile_words + (size_t)kp * (size_t)(kb * 2 * bits * 128);
    DEC_ROWS(dec_l, W, &A[0][0], 1280, S, bits, ks, 4, kb, n0, ch, dot)
    for (int r = 0; r < S; ++r) { fwht16v(&dot[r], lane); intel_sub_group_block_write((local uint*)&part[ks][r][ns][0], as_uint(dot[r])); }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float sv = convert_float(as_half(intel_sub_group_block_read_us((global const ushort*)J->svh + tile * 128 + n0)));
    const int post = J->post;
    const int d = n0 + lane, ds = d & 7, dl = d >> 3;      // column inside the tile
    for (int r = ks; r < S; r += 4) {
        const float8 t = (as_float8(intel_sub_group_block_read8((local const uint*)&part[0][r][0][0])) +
                          as_float8(intel_sub_group_block_read8((local const uint*)&part[1][r][0][0]))) +
                         (as_float8(intel_sub_group_block_read8((local const uint*)&part[2][r][0][0])) +
                          as_float8(intel_sub_group_block_read8((local const uint*)&part[3][r][0][0])));
        float v = exl3_h8_row(t.s0, t.s1, t.s2, t.s3, t.s4, t.s5, t.s6, t.s7, ns) * sv;
        if (post == 0) {
            intel_sub_group_block_write((global uint*)J->out + (size_t)kp * J->part_out + (size_t)r * J->out_stride + tile * 128 + n0, as_uint(v));
        } else {
            v = bfr(v);
            if ((post == 2 || (tile & 3) == 3) && ns >= 4) {
                global const float* cs = (global const float*)J->cs + ((size_t)r * 32 + ((d - 64) >> 1)) * 2;
                v = bfr(rope_lane(v, lane, cs[0], cs[1]));
            }
            if (post == 1) {
                const int slot = (tile & 3) * 8 + ds, h = tile >> 2;
                ((global ushort*)J->out)[(size_t)r * 8192 + ((slot * 8 + (dl >> 1)) * 16 + h) * 2 + (dl & 1)] = f2bf(v);
            } else {
                intel_sub_group_block_write((local uint*)&po[r][ns][0], as_uint(v));
            }
        }
    }
    if (post == 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = ks; r < S; r += 4) {
            const float v = as_float(intel_sub_group_block_read((local const uint*)&po[r][ns][0]));
            const float o = as_float(intel_sub_group_block_read((local const uint*)&po[r][ns ^ 1][0]));
            const float amax = fmax(sub_group_reduce_max(fmax(fabs(v), fabs(o))), 6.0f * 0x1p-126f);
            const float sc = pow2_ceil(amax * (1.0f / 6.0f));
            const float q = e2m1_at(f_to_e2m1(clamp(v / sc, -6.0f, 6.0f)), 0, 0x1p126f) * sc;
            const int h = tile & 15, hh = tile >> 4;
            ((global ushort*)J->out)[(size_t)r * 4096 + (((hh * 8 + ds) * 8 + (dl >> 1)) * 16 + h) * 2 + (dl & 1)] = f2bf(q);
        }
    }
}

// Step data and embedding rows (host memory) to the card; the four copies start equal. Grid (5 * S).
WGS(128) SGA
kernel void tp5_begin(global const Step* hs, global Step* ds, global const ushort* emb, global ushort* h, global ushort* xa,
                      global float* x2, const int S) {
    const int t = get_group_id(0) * 8 + get_sub_group_id(), row = t / NCH, ch = t % NCH;
    if (get_group_id(0) == 0) {
        const int n = sizeof(Step) / 4;
        for (int i = get_local_id(0); i < n; i += 128) ((global uint*)ds)[i] = ((global const uint*)hs)[i];
    }
    if (row >= S) return;
    const ushort8 e = intel_sub_group_block_read_us8(emb + (size_t)row * HD + ch * 128);
    float xv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) xv[j] = bf2f(e[j]);
    #pragma unroll
    for (int c = 0; c < HC; ++c) intel_sub_group_block_write_us8(h + ((size_t)row * HC + c) * HD + ch * 128, e);
    put_xa(xv, xa, x2, row, ch);
}

// ------------------------------------------------------------------------------------------------------------
// mHC: 24 mixes and |h|^2 of every row by 128-column chunks (grid (NCH, ceil(rows / 8))), then the Sinkhorn split (grid S).
// mix[row][32]: pre[4] post[4] comb[4][4].
// ------------------------------------------------------------------------------------------------------------
WGS(128) SGA
kernel void tp5_mix1(global const ushort* h, global const float* fn, global float* part, const int rows) {
    const int r0 = get_group_id(1) * SMAX, S = min(rows - r0, SMAX);
    h += (size_t)r0 * (HC * HD); part += (size_t)r0 * NCH * MIXS;
    const int ch = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    float acc[3][SMAX], sq[SMAX];
    #pragma unroll
    for (int r = 0; r < SMAX; ++r) { acc[0][r] = acc[1][r] = acc[2][r] = 0.0f; sq[r] = 0.0f; }
    __attribute__((opencl_unroll_hint(1)))
    for (int c = 0; c < HC; ++c)
        __attribute__((opencl_unroll_hint(1)))
        for (int q = 0; q < 2; ++q) {
            const size_t at = (size_t)c * HD + ch * 128 + q * 64;
            float4 f[3];
            #pragma unroll
            for (int m = 0; m < 3; ++m) f[m] = as_float4(intel_sub_group_block_read4((global const uint*)(fn + (size_t)(sg * 3 + m) * (HC * HD) + at)));
            #pragma unroll
            for (int r = 0; r < SMAX; ++r) if (r < S) {
                const ushort4 x = intel_sub_group_block_read_us4(h + (size_t)r * (HC * HD) + at);
                const float4 v = (float4)(bf2f(x.s0), bf2f(x.s1), bf2f(x.s2), bf2f(x.s3));
                #pragma unroll
                for (int m = 0; m < 3; ++m) acc[m][r] += dot(v, f[m]);
                if (sg == 0) sq[r] += dot(v, v);
            }
        }
    for (int r = 0; r < S; ++r) {
        const float3 o = (float3)(sub_group_reduce_add(acc[0][r]), sub_group_reduce_add(acc[1][r]), sub_group_reduce_add(acc[2][r]));
        const float s2 = sg == 0 ? sub_group_reduce_add(sq[r]) : 0.0f;
        if (lane == 0) {
            global float* p = part + ((size_t)r * NCH + ch) * MIXS;
            p[sg * 3] = o.x; p[sg * 3 + 1] = o.y; p[sg * 3 + 2] = o.z;
            if (sg == 0) p[24] = s2;
        }
    }
}

WGS(16) SGA
kernel void tp5_mix2(global const float* part, global const float* sb, global float* mix, const float eps, const float hc_eps,
                     const int iters) {
    const int t = get_group_id(0), l = get_sub_group_local_id();
    uint2 a = 0;
    float2 v = 0.0f;
    for (int c = 0; c < NCH; ++c) v += as_float2(intel_sub_group_block_read2((global const uint*)(part + ((size_t)t * NCH + c) * MIXS)));
    // v.s0: mixes 0..15, v.s1: mixes 16..23, |h|^2 in lane 8. sb: scale[3], then base[24] from 8 on
    const float rs = 1.0f / sqrt(sub_group_broadcast(v.s1, 8) / (float)(HC * HD) + eps);
    global float* o = mix + t * 32;
    if (l < 8) {
        const float z = v.s0 * rs * sb[l >> 2] + sb[8 + l];
        o[l] = l < 4 ? sigmoid_f(z) + hc_eps : 2.0f * sigmoid_f(z);
    }
    const float m = l < 8 ? sub_group_shuffle(v.s0, (l + 8) & 15) : sub_group_shuffle(v.s1, (l - 8) & 15);
    const int rj = l & 12, ck = l & 3;
    float c = m * rs * sb[2] + sb[16 + l];
    float mx = -INFINITY;
    #pragma unroll
    for (int k = 0; k < 4; ++k) mx = fmax(mx, sub_group_shuffle(c, rj + k));
    c = exp(c - mx);
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) s += sub_group_shuffle(c, rj + k);
    c = c / s + hc_eps;
    s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) s += sub_group_shuffle(c, j * 4 + ck);
    c = c / (s + hc_eps);
    for (int it = 1; it < iters; ++it) {
        s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) s += sub_group_shuffle(c, rj + k);
        c = c / (s + hc_eps);
        s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) s += sub_group_shuffle(c, j * 4 + ck);
        c = c / (s + hc_eps);
    }
    o[8 + l] = c;
}

// The sum of the five cards' partial outputs, then the residual and the next sub-block's input. Grid (5 * S).
// mute4: card 4 has nothing to add. Order ((p0 + p1) + p4) + (p2 + p3) of the fp16 partials: equal bits everywhere.
WGS(128) SGA
kernel void tp5_sum(global const float* part, const int P, const int part_stride, const int S, const int card, const int mute4,
                    const int par, const ulong b0, const ulong b1, const ulong b2, const ulong b3, const ulong b4, global int* err,
                    global ushort* h, global const float* mix, global ushort* xa, global float* x2) {
    const int t = get_group_id(0) * 8 + get_sub_group_id(), row = t / NCH, ch = t % NCH;
    if (row >= S) return;
    const ulong box[5] = {b0, b1, b2, b3, b4};
    uint4 w[5];
    #pragma unroll
    for (int c = 0; c < 5; ++c) w[c] = 0u;
    if (!(mute4 && card == 4)) {
        global const uint* q = (global const uint*)part + (size_t)row * HD + ch * 128;
        float8 a = as_float8(intel_sub_group_block_read8(q));
        for (int i = 1; i < P; ++i) a += as_float8(intel_sub_group_block_read8(q + (size_t)i * part_stride));
        ushort8 o;
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = as_ushort(tohalf(a[j]));
        const uint4 v = pack8(o);
        #pragma unroll
        for (int c = 0; c < 5; ++c) if (c != card) box_send(box[c], par, card, row, ch, v);
        #pragma unroll
        for (int c = 0; c < 5; ++c) if (c == card) w[c] = v;
    }
    ulong mine = 0;
    #pragma unroll
    for (int c = 0; c < 5; ++c) mine = c == card ? box[c] : mine;
    #pragma unroll
    for (int c = 0; c < 5; ++c) if (c != card && !(mute4 && c == 4)) w[c] = box_take(mine, par, c, row, ch, err);
    const float8 s01 = unpack_h(w[0]) + unpack_h(w[1]);
    const float8 s014 = s01 + unpack_h(w[4]);
    const float8 s23 = unpack_h(w[2]) + unpack_h(w[3]);
    float y[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = bfr(s014[j] + s23[j]);
    hc_step(y, h, mix, xa, x2, row, ch);
}

// ------------------------------------------------------------------------------------------------------------
// Engram: rows from the SSD (e4m3 codes, e8m0 scales per 32) -> bf16 [row][6144]; card i < 4 gates copy i with its key,
// card 4 holds the value; everybody applies both.
// ------------------------------------------------------------------------------------------------------------
WGS(256) SGA
kernel void tp5_eg_rows(global const uchar* codes, global const uchar* scales, global ushort* out) {
    const int i = get_global_id(0);
    out[i] = f2bf(e4m3_to_f(codes[i]) * e8m0_to_f(scales[i >> 5]));
}

WGS(512) SGA
kernel void tp5_eg_gate(global const ushort* h, global const float* part, const int P, const int part_stride,
                        global const float* wqk, global float* gate, const int card, const float eps) {
    const int r = get_group_id(0), sg = get_sub_group_id();
    float a = 0.0f, b = 0.0f, d = 0.0f;
    for (int ch = sg; ch < NCH; ch += 32) {
        global const uint* q = (global const uint*)part + (size_t)r * HD + ch * 128;
        float8 k = as_float8(intel_sub_group_block_read8(q));
        for (int i = 1; i < P; ++i) k += as_float8(intel_sub_group_block_read8(q + (size_t)i * part_stride));
        const ushort8 x = intel_sub_group_block_read_us8(h + ((size_t)r * HC + card) * HD + ch * 128);
        const float8 w = as_float8(intel_sub_group_block_read8((global const uint*)(wqk + ch * 128)));
        #pragma unroll
        for (int j = 0; j < 8; ++j) { const float kv = bfr(k[j]), hv = bf2f(x[j]); a += hv * hv; b += kv * kv; d += (hv * w[j]) * kv; }
    }
    a = work_group_reduce_add(a); b = work_group_reduce_add(b); d = work_group_reduce_add(d);
    if (get_local_id(0) == 0) {
        const float z = d * ((1.0f / sqrt(a / (float)HD + eps)) * (1.0f / sqrt(b / (float)HD + eps))) * (1.0f / sqrt((float)HD));
        gate[r] = sigmoid_f(copysign(sqrt(fmax(fabs(z), 1e-6f)), z));
    }
}

WGS(128) SGA
kernel void tp5_eg_inject(global const float* part, const int P, const int part_stride, global const float* gate, const int S,
                          const int card, const int par, const ulong b0, const ulong b1, const ulong b2, const ulong b3,
                          const ulong b4, global int* err, global ushort* h, global const float* mix, global ushort* xa,
                          global float* x2) {
    const int t = get_group_id(0) * 8 + get_sub_group_id(), row = t / NCH, ch = t % NCH;
    if (row >= S) return;
    const ulong box[5] = {b0, b1, b2, b3, b4};
    uint4 w[5], v;
    if (card == 4) {
        global const uint* q = (global const uint*)part + (size_t)row * HD + ch * 128;
        float8 a = as_float8(intel_sub_group_block_read8(q));
        for (int i = 1; i < P; ++i) a += as_float8(intel_sub_group_block_read8(q + (size_t)i * part_stride));
        ushort8 o;
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = f2bf(a[j]);
        v = pack8(o);
    } else {
        v = (uint4)(as_uint(gate[row]));
    }
    ulong mine = 0;
    #pragma unroll
    for (int c = 0; c < 5; ++c) { if (c != card) box_send(box[c], par, card, row, ch, v); else mine = box[c]; }
    #pragma unroll
    for (int c = 0; c < 5; ++c) w[c] = c == card ? v : box_take(mine, par, c, row, ch, err);
    const ushort8 val = as_ushort8(w[4]);
    const float4 pre = vload4(0, mix + row * 32);
    global ushort* hp = h + (size_t)row * (HC * HD) + ch * 128;
    float xv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) xv[j] = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float g = as_float(w[c].s0);
        ushort8 x = intel_sub_group_block_read_us8(hp + c * HD);
        #pragma unroll
        for (int j = 0; j < 8; ++j) { x[j] = f2bf(bf2f(x[j]) + g * bf2f(val[j])); xv[j] += pre[c] * bf2f(x[j]); }
        intel_sub_group_block_write_us8(hp + c * HD, x);
    }
    put_xa(xv, xa, x2, row, ch);
}

// ------------------------------------------------------------------------------------------------------------
// KV. A 512-dim row is cut in 4 parts of 128 dims; inside a part, "slot" s = 0..7 holds the dims lane * 8 + s, which is how
// the 8 nibbles of one 32-bit word per lane fall. Window rows (bf16 after the fp8 round trip) are stored in that order:
// win[(pos - wbase) & wmask][part][slot][lane]
// (decode: a ring of 256; prefill: the chunk and the 128 rows before it). Compressed rows keep the model's own fp4 codes and scales: kc[g][256 B], ks[g][32 B].
// ------------------------------------------------------------------------------------------------------------
#define RING 256
inline float2 parts2(global const float* p, const int P, const int stride, const size_t at) {
    float2 v = vload2(0, p + at);
    for (int i = 1; i < P; ++i) v += vload2(0, p + (size_t)i * stride + at);
    return v;
}
// rms normalisation of a row of 32-dim blocks (one per sub-group), two values per lane
#define ROW_NORM(V, NWP, N, NSG) { \
    const float _q = sub_group_reduce_add(dot(V, V)); \
    if (lane == 0) red[sg] = _q; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    float _t = 0.0f; \
    for (int i = 0; i < (NSG); ++i) _t += red[i]; \
    const float _r = 1.0f / sqrt(_t / (float)(N) + eps); \
    const ushort2 _w = vload2(0, (NWP) + sg * 32 + 2 * lane); \
    V = (float2)(bfr(bf2f(_w.s0) * (V.s0 * _r)), bfr(bf2f(_w.s1) * (V.s1 * _r))); }
inline float2 rope2(const float2 v, global const float* cs, const int p) {
    const float c = cs[2 * p], s = cs[2 * p + 1];
    return (float2)(bfr(v.s0 * c - v.s1 * s), bfr(v.s0 * s + v.s1 * c));
}

WGS(256) SGA
kernel void tp5_kvwin(global const float* part, const int P, const int part_stride, global const ushort* nw,
                      global const Step* st, global const float* cs, global ushort* win, const int wbase, const int wmask,
                      const float eps) {
    const int r = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    local float red[16];
    float2 v = parts2(part, P, part_stride, (size_t)r * 512 + sg * 32 + 2 * lane);
    v = (float2)(bfr(v.s0), bfr(v.s1));
    ROW_NORM(v, nw, 512, 16)
    if (sg >= 14) v = rope2(v, cs + (size_t)r * 64, (sg - 14) * 16 + lane);
    const float amax = fmax(sub_group_reduce_max(fmax(fabs(v.s0), fabs(v.s1))), 1e-4f);
    const float sc = pow2_ceil(amax * (1.0f / 448.0f));
    const ushort2 o = (ushort2)(f2bf(e4m3_to_f(f_to_e4m3(clamp(v.s0 / sc, -448.0f, 448.0f))) * sc),
                                f2bf(e4m3_to_f(f_to_e4m3(clamp(v.s1 / sc, -448.0f, 448.0f))) * sc));
    const int d = sg * 32 + 2 * lane, j = d >> 7, q = d & 127;
    global ushort* w = win + (size_t)((st->pos0 + r - wbase) & wmask) * 512 + j * 128 + (q >> 3);
    w[(q & 7) * 16] = o.s0;
    w[((q & 7) + 1) * 16] = o.s1;
}

// Compressor: the pooled, normalised latent of every row that completes a group (bf16 to lat[row]), then RoPE and fp4
// (csg: the row's group position) into the compressed KV. raw[2][16][512]: the last positions' kv / gate values (ratio 2 pairs may span calls).
WGS(256) SGA
kernel void tp5_latent(global const float* kv, const int Pk, global const float* sc, const int Ps, const int part_stride,
                       global const ushort* nw, global const Step* st, global const float* csg, const int ratio, global float* raw,
                       global ushort* lat, global uchar* kc, global uchar* ks, const float eps) {
    const int r = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id(), pos = st->pos0 + r;
    const int d = sg * 32 + 2 * lane;
    local float red[16];
    float2 v = parts2(kv, Pk, part_stride, (size_t)r * 512 + d);
    if (ratio == 2) {
        const float2 g = parts2(sc, Ps, part_stride, (size_t)r * 512 + d);
        if (r >= st->S - 8) {       // a long prompt chunk starts at an even position: only its end is needed later
            vstore2(v, 0, raw + (pos & 15) * 512 + d);
            vstore2(g, 0, raw + (16 + (pos & 15)) * 512 + d);
        }
        if (!(pos & 1)) return;
        float2 v0, g0;
        if (r) {
            v0 = parts2(kv, Pk, part_stride, (size_t)(r - 1) * 512 + d);
            g0 = parts2(sc, Ps, part_stride, (size_t)(r - 1) * 512 + d);
        } else {
            v0 = vload2(0, raw + ((pos - 1) & 15) * 512 + d);
            g0 = vload2(0, raw + (16 + ((pos - 1) & 15)) * 512 + d);
        }
        const float2 mx = fmax(g0, g), e0 = exp(g0 - mx), e1 = exp(g - mx), s = e0 + e1;
        v = v0 * (e0 / s) + v * (e1 / s);
    }
    v = (float2)(bfr(v.s0), bfr(v.s1));
    ROW_NORM(v, nw, 512, 16)
    vstore2((ushort2)(f2bf(v.s0), f2bf(v.s1)), 0, lat + (size_t)r * 512 + d);
    if (sg >= 14) v = rope2(v, csg + (size_t)r * 64, (sg - 14) * 16 + lane);
    float h = fmax(fabs(v.s0), fabs(v.s1));
    #pragma unroll
    for (int x = 1; x < 8; x <<= 1) h = fmax(h, sub_group_shuffle_xor(h, x));
    const uint sb = f_to_e4m3(fmax(h, 6.0f * 0x1p-9f) / 6.0f);
    const float s = e4m3_to_f(sb);
    const size_t g = pos / ratio;
    kc[g * 256 + (d >> 1)] = (uchar)(f_to_e2m1(clamp(v.s0 / s, -6.0f, 6.0f)) | (f_to_e2m1(clamp(v.s1 / s, -6.0f, 6.0f)) << 4));
    if (!(lane & 7)) ks[g * 32 + (d >> 4)] = (uchar)sb;
}

// Index key of every completed group: wk . latent, norm, RoPE, fp4 (64 B codes + 4 B e8m0 scales).
WGS(64) SGA
kernel void tp5_ixkey(global const ushort* lat, global const ushort* wk, global const ushort* nw, global const Step* st,
                      global const float* csg, const int ratio, global uchar* ic, global uchar* is, const float eps) {
    const int r = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id(), pos = st->pos0 + r;
    if (ratio == 2 && !(pos & 1)) return;
    const int d = sg * 32 + 2 * lane;
    local float red[4];
    global const ushort* x = lat + (size_t)r * 512;
    float2 v = 0.0f;
    for (int k = 0; k < 512; k += 8) {
        const ushort8 a = vload8(0, x + k), b = vload8(0, wk + (size_t)d * 512 + k), c = vload8(0, wk + (size_t)(d + 1) * 512 + k);
        #pragma unroll
        for (int j = 0; j < 8; ++j) { const float f = bf2f(a[j]); v.s0 += f * bf2f(b[j]); v.s1 += f * bf2f(c[j]); }
    }
    v = (float2)(bfr(v.s0), bfr(v.s1));
    ROW_NORM(v, nw, 128, 4)
    if (sg >= 2) v = rope2(v, csg + (size_t)r * 64, (sg - 2) * 16 + lane);
    const float amax = fmax(sub_group_reduce_max(fmax(fabs(v.s0), fabs(v.s1))), 6.0f * 0x1p-126f);
    const float s = pow2_ceil(amax * (1.0f / 6.0f));
    const size_t g = pos / ratio;
    ic[g * 64 + (d >> 1)] = (uchar)(f_to_e2m1(clamp(v.s0 / s, -6.0f, 6.0f)) | (f_to_e2m1(clamp(v.s1 / s, -6.0f, 6.0f)) << 4));
    if (lane == 0) is[g * 4 + sg] = (uchar)f_to_e8m0(s);
}

// ------------------------------------------------------------------------------------------------------------
// Index: score of every visible key, as an order-preserving 16-bit key of the bf16 score (0 = not visible). The groups
// stride over the key blocks, so one recorded launch serves every length.
// ------------------------------------------------------------------------------------------------------------
inline ushort ord16(const ushort b) { return (b & 0x8000) ? (ushort)~b : (ushort)(b | 0x8000); }

WGS(256) SGA
kernel void tp5_ixscore(global const ushort* q, global const float* w, global const uint* ic, global const uchar* is,
                        global const Step* st, const int ratio, const int first, const int rows, const int cap, const float wscale,
                        global ushort* out) {
    // rows [first, first + rows) of the call, to out[row - first][cap]; grid (key stride, ceil(rows / 8))
    const int r0 = get_group_id(1) * SMAX, S = min(rows - r0, SMAX), pos0 = st->pos0 + first + r0;
    q += (size_t)(first + r0) * 4096; w += (size_t)(first + r0) * 512; out += (size_t)r0 * cap;
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), G = get_num_groups(0);
    const int nmax = (pos0 + S) / ratio;
    float2 wh[SMAX];
    for (int r = 0; r < S; ++r) {
        const uint2 a = intel_sub_group_block_read2((global const uint*)(w + (size_t)r * 512));
        wh[r] = (float2)(bfr(as_float(a.s0) * wscale), bfr(as_float(a.s1) * wscale));
    }
    for (int k0 = get_group_id(0) * 128 + sg * 8; k0 < nmax; k0 += G * 128) {
        const uint8 c = intel_sub_group_block_read8(ic + (size_t)k0 * 16);
        ushort8 kv[8];      // [slot][key]
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sc = e8m0_to_f(is[(size_t)(k0 + i) * 4 + (lane >> 2)]) * 0x1p126f;
            #pragma unroll
            for (int s = 0; s < 8; ++s) kv[s][i] = (ushort)(as_uint(e2m1_at(c[i], s, sc)) >> 16);
        }
        for (int r = 0; r < S; ++r) {
            float8 tot = 0.0f;
            __attribute__((opencl_unroll_hint(1)))
            for (int hh = 0; hh < 2; ++hh) {
                float8 acc = 0.0f;
                global const uint* qp = (global const uint*)(q + (size_t)r * 4096) + hh * 1024;
                #pragma unroll
                for (int s = 0; s < 8; ++s) acc = DPB(as_short8(kv[s]), as_int8(intel_sub_group_block_read8(qp + s * 128)), acc);
                const float ww = hh ? wh[r].s1 : wh[r].s0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) tot[i] += sub_group_reduce_add(bfr(fmax(bfr(acc[i]), 0.0f) * ww));
            }
            const int vis = (pos0 + r + 1) / ratio;
            ushort8 o;
            #pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = k0 + i < vis ? ord16(f2bf(tot[i])) : (ushort)0;
            if (lane == 0) vstore8(o, 0, out + (size_t)r * cap + k0);
        }
    }
}

// Candidate blocks: the best key of each block of 8, the newest block pinned.
WGS(256) SGA
kernel void tp5_ixblocks(global const ushort* score, global const Step* st, const int ratio, const int first, const int cap,
                         global ushort* bk) {
    const int r = get_global_id(1), n = (st->pos0 + first + r + 1) / ratio, last = (n - 1) >> 3, G = get_global_size(0);
    for (int b = get_global_id(0); b <= last && n > 0; b += G) {
        const ushort8 v = vload8(b, score + (size_t)r * cap);
        const ushort4 a = max(v.lo, v.hi);
        const ushort2 c = max(a.lo, a.hi);
        bk[(size_t)r * (cap >> 3) + b] = b == last ? (ushort)0xFFFF : max(c.s0, c.s1);
    }
}

// The k largest keys (ties: lower position first). mode 0: positions of the keys, ascending, then -1, to out[row][512]
// (1: only keys of kept blocks); mode 2: flags to keep[row][block]. One work-group per row, rows from `first` on.
WGS(1024) SGA
kernel void tp5_ixselect(global const ushort* key, global uchar* keep, global const Step* st, const int ratio,
                         const int first, const int cap, const int k_req, const int mode, global int* out) {
    const int r = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
    const int vis = (st->pos0 + first + r + 1) / ratio, n = mode == 2 ? (vis + 7) >> 3 : vis;
    const int stride = mode == 2 ? cap >> 3 : cap;
    global const ushort* kr = key + (size_t)r * stride;
    global uchar* kp = keep + (size_t)r * (cap >> 3);
    local uint hist[256];
    local uint pick[2];
    local int cnt[2][64];
    const int seg = (((n + 63) >> 6) + 127) & ~127, b0 = min(n, sg * seg), b1 = min(n, b0 + seg);
#define SEL_FOR(BODY) \
    for (int p = b0; p < b1; p += 128) { \
        const ushort8 _k = intel_sub_group_block_read_us8(kr + p); \
        for (int j = 0; j < 8; ++j) { \
            const int t = p + j * 16 + lane; \
            uint k = t < b1 ? _k[j] : 0u; \
            if (mode == 1 && k && !kp[t >> 3]) k = 0u; \
            BODY } }
    uint thr = 0u, need = 0u;
    int all = 0, k = 0;
    for (int level = 0; level < 2; ++level) {
        if (lid < 256) hist[lid] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (level == 0) { SEL_FOR(if (k) atomic_inc(&hist[k >> 8]);) }
        else { SEL_FOR(if (k && (k >> 8) == thr) atomic_inc(&hist[k & 255u]);) }
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint c = lid < 256 ? hist[255 - lid] : 0u;
        const uint cum = work_group_scan_inclusive_add(c);
        if (level == 0) {
            const int fin = work_group_reduce_add((int)c);
            k = min(k_req, fin);
            all = k == fin;
            if (all) break;
            need = k;
        }
        if (c && cum >= need && cum - c < need) { pick[0] = 255 - lid; pick[1] = cum - c; }
        barrier(CLK_LOCAL_MEM_FENCE);
        thr = level ? (thr << 8) | pick[0] : pick[0];
        need -= pick[1];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    int gt = 0, tie = 0;
    SEL_FOR(gt += all ? k != 0u : k > thr; tie += !all && k == thr && k;)
    gt = sub_group_reduce_add(gt);
    tie = sub_group_reduce_add(tie);
    if (lane == 0) { cnt[0][sg] = gt; cnt[1][sg] = tie; }
    barrier(CLK_LOCAL_MEM_FENCE);
    int gb = 0, tb = 0;
    for (int i = 0; i < sg; ++i) { gb += cnt[0][i]; tb += cnt[1][i]; }
    int at = gb + min(tb, (int)need);
    global int* o = out + (size_t)(first + r) * 512;
    SEL_FOR(
        const int g = all ? k != 0u : k > thr;
        const int e = !all && k == thr && k;
        const int take = g || (e && tb + sub_group_scan_exclusive_add(e) < (int)need);
        if (mode == 2) { if (t < b1) kp[t] = (uchar)take; }
        else { const int slot = at + sub_group_scan_exclusive_add(take); if (take) o[slot] = t; }
        at += sub_group_reduce_add(take);
        tb += sub_group_reduce_add(e);)
    if (mode != 2 && lid < 512 && lid >= k) o[lid] = -1;
#undef SEL_FOR
}

// ------------------------------------------------------------------------------------------------------------
// Sparse attention of 16 heads, stage 1: one work-group per row and segment of 64 keys (segments 0, 1: the window; 2..9:
// the index picks). Scores, probabilities against the segment's own maximum, P.V. Stage 2 merges the segments.
// part[seg][row][8192] fp32, ml[seg][row][32]: maximum and sum per head.
// ------------------------------------------------------------------------------------------------------------
inline ushort8 kv_part8(global const ushort* win, global const uint* kc, global const uchar* ks, const int win_seg, const int id,
                        const int j, const int lane) {
    if (win_seg) return intel_sub_group_block_read_us8(win + (size_t)(id & (RING - 1)) * 512 + j * 128);
    const uint w = intel_sub_group_block_read(kc + (size_t)id * 64 + j * 16);
    const float sc = e4m3_to_f(ks[(size_t)id * 32 + j * 8 + (lane >> 1)]) * 0x1p126f;
    ushort8 o;
    #pragma unroll
    for (int s = 0; s < 8; ++s) o[s] = (ushort)(as_uint(e2m1_at(w, s, sc)) >> 16);
    return o;
}
inline ushort4 kv_part4(global const ushort* win, global const uint* kc, global const uchar* ks, const int win_seg, const int id,
                        const int j, const int hf, const int lane) {
    if (win_seg) return intel_sub_group_block_read_us4(win + (size_t)(id & (RING - 1)) * 512 + j * 128 + hf * 64);
    const uint w = intel_sub_group_block_read(kc + (size_t)id * 64 + j * 16) >> (hf * 16);
    const float sc = e4m3_to_f(ks[(size_t)id * 32 + j * 8 + (lane >> 1)]) * 0x1p126f;
    ushort4 o;
    #pragma unroll
    for (int s = 0; s < 4; ++s) o[s] = (ushort)(as_uint(e2m1_at(w, s, sc)) >> 16);
    return o;
}

WGS(256) SGA
kernel void tp5_attn1(global const ushort* q, global const ushort* win, global const uint* kc, global const uchar* ks,
                      global const int* topk, global const Step* st, const int nwin, global float* part, global float* ml) {
    const int seg = get_group_id(0), r = get_group_id(1), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    // causal window: the row and the 127 before it; a draft block (nwin == 3) sees the 128 rows before it and all of itself
    const int draft = nwin == 3, hi = draft ? st->pos0 + st->S : st->pos0 + r + 1, lo = draft ? st->pos0 - 128 : hi - 128;
    const int in_win = seg < nwin;
    local int ids[64];
    local float m_slm[16][16];
    local ushort p_slm[2][4][8][16];
    const int lid = get_local_id(0);
    if (lid < 64) {
        const int p = lo + seg * 64 + lid;
        ids[lid] = in_win ? (p >= 0 && p < hi ? p : -1) : topk[(size_t)r * 512 + (seg - nwin) * 64 + lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    global float* mo = ml + ((size_t)seg * SMAX + r) * 32;
    if (ids[63] < 0 && ids[0] < 0) {       // picks and window positions are packed: an empty end means an empty segment
        if (sg == 0) { intel_sub_group_block_write((global uint*)mo, as_uint(-1e30f)); intel_sub_group_block_write((global uint*)(mo + 16), 0u); }
        return;
    }
    int id4[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) id4[i] = ids[sg * 4 + i];
    float4 sc = 0.0f;
    global const uint* qp = (global const uint*)(q + (size_t)r * 8192);
    __attribute__((opencl_unroll_hint(1)))
    for (int j = 0; j < 4; ++j) {
        ushort8 kv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = kv_part8(win, kc, ks, in_win, max(id4[i], 0), j, lane);
        #pragma unroll
        for (int s = 0; s < 8; ++s)
            sc = DPB(as_short4((ushort4)(kv[0][s], kv[1][s], kv[2][s], kv[3][s])), as_int8(intel_sub_group_block_read8(qp + (j * 8 + s) * 128)), sc);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sc[i] = id4[i] >= 0 ? sc[i] * 0.04419417382415922f : -INFINITY;
    intel_sub_group_block_write((local uint*)&m_slm[sg][0], as_uint(fmax(fmax(sc.s0, sc.s1), fmax(sc.s2, sc.s3))));
    barrier(CLK_LOCAL_MEM_FENCE);
    float m = -1e30f;
    #pragma unroll 4
    for (int i = 0; i < 16; ++i) m = fmax(m, as_float(intel_sub_group_block_read((local const uint*)&m_slm[i][0])));
    float ps = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float p = exp(sc[i] - m);
        ps += p;
        p_slm[lane >> 3][sg >> 2][lane & 7][(sg & 3) * 4 + i] = f2bf(p);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    intel_sub_group_block_write((local uint*)&m_slm[sg][0], as_uint(ps));
    if (sg == 0) intel_sub_group_block_write((global uint*)mo, as_uint(m));
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float l = 0.0f;
        for (int i = 0; i < 16; ++i) l += as_float(intel_sub_group_block_read((local const uint*)&m_slm[i][0]));
        intel_sub_group_block_write((global uint*)(mo + 16), as_uint(l));
    }
    const int hg = sg & 1, j = sg >> 2, hf = (sg >> 1) & 1;
    float8 acc[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) acc[s] = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int kg = 0; kg < 4; ++kg) {
        const short8 a = as_short8(intel_sub_group_block_read_us8((local const ushort*)&p_slm[hg][kg][0][0]));
        ushort4 v[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = kv_part4(win, kc, ks, in_win, max(ids[kg * 16 + i], 0), j, hf, lane);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int8 b;
            #pragma unroll
            for (int d = 0; d < 8; ++d) b[d] = as_int((ushort2)(v[2 * d][s], v[2 * d + 1][s]));
            acc[s] = DPB(a, b, acc[s]);
        }
    }
    global uint* o = (global uint*)part + ((size_t)seg * SMAX + r) * 8192 + hg * 4096 + j * 128 + hf * 64;
    #pragma unroll
    for (int h = 0; h < 8; ++h)
        intel_sub_group_block_write4(o + h * 512, as_uint4((float4)(acc[0][h], acc[1][h], acc[2][h], acc[3][h])));
}

// Stage 2: the segments and the sink, inverse RoPE, back to dimension order: o[row][head][512] bf16. Grid (8, S).
WGS(256) SGA
kernel void tp5_attn2(global const float* part, global const float* ml, global const float* sink, global const float* csr,
                      const int nseg, global ushort* out) {
    const int t = get_group_id(0) * 16 + get_sub_group_id(), r = get_group_id(1), lane = get_sub_group_local_id();
    const int h = t >> 3, j = (t >> 1) & 3, hf = t & 1;
    float m[10], l[10], gm = -1e30f;
    for (int s = 0; s < nseg; ++s) {
        m[s] = ml[((size_t)s * SMAX + r) * 32 + h];
        l[s] = ml[((size_t)s * SMAX + r) * 32 + 16 + h];
        if (l[s] > 0.0f) gm = fmax(gm, m[s]);
    }
    float tot = 0.0f;
    float4 o = 0.0f;
    for (int s = 0; s < nseg; ++s) {
        if (!(l[s] > 0.0f)) continue;
        const float w = exp(m[s] - gm);
        tot += l[s] * w;
        o += w * as_float4(intel_sub_group_block_read4((global const uint*)part + ((size_t)s * SMAX + r) * 8192 + h * 512 + j * 128 + hf * 64));
    }
    tot += exp(sink[h] - gm);
    float4 v;
    #pragma unroll
    for (int s = 0; s < 4; ++s) v[s] = bfr(o[s] / tot);
    if (j == 3 && lane >= 8) {
        global const float* cs = csr + (size_t)r * 64 + ((lane - 8) * 4 + hf * 2) * 2;
        const float c0 = cs[0], s0 = cs[1], c1 = cs[2], s1 = cs[3];
        v = (float4)(bfr(v.s0 * c0 + v.s1 * s0), bfr(v.s1 * c0 - v.s0 * s0), bfr(v.s2 * c1 + v.s3 * s1), bfr(v.s3 * c1 - v.s2 * s1));
    }
    vstore4((ushort4)(f2bf(v.s0), f2bf(v.s1), f2bf(v.s2), f2bf(v.s3)), 0, out + (size_t)r * 8192 + h * 512 + j * 128 + lane * 8 + hf * 4);
}

// Sum of the K parts of this card's vocabulary slice, to host memory. Grid (N / 128, S), local 128.
WGS(128) SGA
kernel void tp5_head_sum(global const float* part, const int P, const int part_stride, const int N, global float* out) {
    const int c = get_group_id(0) * 128 + get_sub_group_id() * 16, r = get_group_id(1);
    global const uint* q = (global const uint*)part + (size_t)r * N + c;
    float v = as_float(intel_sub_group_block_read(q));
    for (int i = 1; i < P; ++i) v += as_float(intel_sub_group_block_read(q + (size_t)i * part_stride));
    intel_sub_group_block_write((global uint*)out + (size_t)r * N + c, as_uint(v));
}

// Mean of the four copies at a layer's input (DSpark's context rows), tap[row][slot][H]. Grid (5 * S).
WGS(128) SGA
kernel void tp5_tap(global const ushort* h, global ushort* tap, const int slot, const int S) {
    const int t = get_group_id(0) * 8 + get_sub_group_id(), row = t / NCH, ch = t % NCH;
    if (row >= S) return;
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const ushort8 x = intel_sub_group_block_read_us8(h + ((size_t)row * HC + c) * HD + ch * 128);
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] += bf2f(x[j]);
    }
    ushort8 o;
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = f2bf(v[j] * 0.25f);
    intel_sub_group_block_write_us8(tap + ((size_t)row * 3 + slot) * HD + ch * 128, o);
}

// The five-card sum alone: bf16 rows and their squares (DSpark's projected context). Grid (5 * S).
WGS(128) SGA
kernel void tp5_sum_row(global const float* part, const int P, const int part_stride, const int S, const int card, const int par,
                        const ulong b0, const ulong b1, const ulong b2, const ulong b3, const ulong b4, global int* err,
                        global ushort* xa, global float* x2) {
    const int t = get_group_id(0) * 8 + get_sub_group_id(), row = t / NCH, ch = t % NCH;
    if (row >= S) return;
    const ulong box[5] = {b0, b1, b2, b3, b4};
    global const uint* q = (global const uint*)part + (size_t)row * HD + ch * 128;
    float8 a = as_float8(intel_sub_group_block_read8(q));
    for (int i = 1; i < P; ++i) a += as_float8(intel_sub_group_block_read8(q + (size_t)i * part_stride));
    ushort8 o;
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = as_ushort(tohalf(a[j]));
    const uint4 v = pack8(o);
    uint4 w[5];
    ulong mine = 0;
    #pragma unroll
    for (int c = 0; c < 5; ++c) { if (c != card) box_send(box[c], par, card, row, ch, v); else mine = box[c]; }
    #pragma unroll
    for (int c = 0; c < 5; ++c) w[c] = c == card ? v : box_take(mine, par, c, row, ch, err);
    const float8 y = ((unpack_h(w[0]) + unpack_h(w[1])) + unpack_h(w[4])) + (unpack_h(w[2]) + unpack_h(w[3]));
    float xv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) xv[j] = y[j];
    put_xa(xv, xa, x2, row, ch);
}

// DSpark's Markov head on this card's vocabulary slice: out[i] = base logit + w2[i] . emb. w2: [N / 16][128][16] pairs.
// Grid (N / 256), one 16-column strip per sub-group.
WGS(256) SGA
kernel void tp5_markov(global const float* base, const int P, const int part_stride, const int N, const int row,
                       global const ushort* emb, global const uint* w2, global float* out) {
    const int g = get_group_id(0) * 16 + get_sub_group_id();
    if (g * 16 >= N) return;
    float acc = 0.0f;
    global const uint* wp = w2 + (size_t)g * 128 * 16;
    const ushort8 e0 = intel_sub_group_block_read_us8(emb), e1 = intel_sub_group_block_read_us8(emb + 128);
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc = DPB(as_short((ushort)(i < 8 ? e0[i & 7] : e1[i & 7])), as_int8(intel_sub_group_block_read8(wp + i * 128)), acc);
    global const uint* q = (global const uint*)base + (size_t)row * N + g * 16;
    for (int i = 0; i < P; ++i) acc += as_float(intel_sub_group_block_read(q + (size_t)i * part_stride));
    intel_sub_group_block_write((global uint*)out + g * 16, as_uint(acc));
}

// DSpark's confidence head, hidden part: conf_w . x per row, to host memory. Grid (S).
WGS(128) SGA
kernel void tp5_conf(global const ushort* x, global const float* w, global float* out) {
    const int r = get_group_id(0), i0 = get_local_id(0);
    float a = 0.0f;
    for (int i = i0; i < HD; i += 128) a += bf2f(x[(size_t)r * HD + i]) * w[i];
    a = work_group_reduce_add(a);
    if (i0 == 0) out[r] = a;
}

// ============================================================================================================
// Prompt kernels that want 128 registers and many threads (the 256-register ones: dsv41_tp5_pre.cl).
// ============================================================================================================
// Routing of every row: expert ids and weights, to host memory. Grid (ceil(rows / 8)), one row per sub-group.
WGS(128) SGA
kernel void tp5p_pick(global const float* score, global const float* bias, const int rows, const int E, const int K, const float scale,
                      global int* oi, global float* ow) {
    const int row = get_group_id(0) * 8 + get_sub_group_id(), lane = get_sub_group_local_id(), nv = E >> 4;
    if (row >= rows) return;
    float sel[24], w[8], sum = 0.0f;
    int ix[8];
    #pragma unroll
    for (int v = 0; v < 24; ++v)
        sel[v] = v < nv ? as_float(intel_sub_group_block_read((global const uint*)(score + (size_t)row * 512 + v * 16)))
                        + as_float(intel_sub_group_block_read((global const uint*)(bias + v * 16))) : -INFINITY;
    for (int k = 0; k < K; ++k) {
        float best = -INFINITY;
        int bi = 0x7FFFFFF;
        #pragma unroll
        for (int v = 0; v < 24; ++v) { const int gt = sel[v] > best; best = gt ? sel[v] : best; bi = gt ? v * 16 + lane : bi; }
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const float ov = sub_group_shuffle_xor(best, off);
            const int oj = sub_group_shuffle_xor(bi, off);
            const int t = ov > best || (ov == best && oj < bi);
            best = t ? ov : best; bi = t ? oj : bi;
        }
        #pragma unroll
        for (int v = 0; v < 24; ++v) sel[v] = (v * 16 + lane) == bi ? -INFINITY : sel[v];
        ix[k] = clamp(bi, 0, E - 1);
        w[k] = score[(size_t)row * 512 + ix[k]];
        sum += w[k];
    }
    if (lane == 0) for (int k = 0; k < K; ++k) { oi[row * K + k] = ix[k]; ow[row * K + k] = w[k] / (sum + 1e-20f) * scale; }
}

// Window rows: the ring of the decode kernels to / from the chunk's linear window ([0, 128): the rows before the chunk).
WGS(256) SGA
kernel void tp5p_window(global ushort* ring, global ushort* lin, const int pos0, const int rows, const int save) {
    const int i = get_group_id(0) * 16 + get_sub_group_id();     // grid 8: 128 rows
    const int p = save ? pos0 + rows - 128 + i : pos0 - 128 + i;
    if (p < 0) return;
    global ushort* a = ring + (size_t)(p & (RING - 1)) * 512;
    global ushort* b = lin + (size_t)(p - (pos0 - 128)) * 512;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (save) intel_sub_group_block_write_us8(a + j * 128, intel_sub_group_block_read_us8(b + j * 128));
        else intel_sub_group_block_write_us8(b + j * 128, intel_sub_group_block_read_us8(a + j * 128));
    }
}

// Sparse attention of 16 heads for a prompt row: one work-group walks the row's segments (window 0, 1, then the picks in
// blocks of 64) with a running maximum, then the sink, the inverse RoPE and o[row][8192] in dimension order.
WGS(256) SGA
kernel void tp5p_attn(global const ushort* q, global const ushort* win, global const uint* kc, global const uchar* ks,
                      global const int* topk, const int pos0, const int nseg, global const float* sink, global const float* csr,
                      global ushort* out) {
    const int r = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
    const int pos = pos0 + r;
    local int ids[64];
    local float m_slm[16][16];
    local ushort p_slm[2][4][8][16];
    global const uint* qp = (global const uint*)(q + (size_t)r * 8192);
    const int hg = sg & 1, j0 = sg >> 2, hf = (sg >> 1) & 1;
    float8 acc[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) acc[s] = 0.0f;
    float m = -1e30f, tot = 0.0f;         // per head (lane)
    __attribute__((opencl_unroll_hint(1)))
    for (int seg = 0; seg < nseg; ++seg) {
        const int in_win = seg < 2;
        if (lid < 64) {
            const int p = pos - 127 + seg * 64 + lid;      // absolute; rows are stored from pos0 - 128 on
            ids[lid] = in_win ? (p >= 0 ? p - (pos0 - 128) : -1) : topk[(size_t)r * 512 + (seg - 2) * 64 + lid];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ids[63] < 0 && ids[0] < 0) { if (in_win) continue; break; }
        int id4[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) id4[i] = ids[sg * 4 + i];
        float4 sc = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int j = 0; j < 4; ++j) {
            ushort8 kv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (in_win) kv[i] = intel_sub_group_block_read_us8(win + (size_t)max(id4[i], 0) * 512 + j * 128);
                else kv[i] = kv_part8(win, kc, ks, 0, max(id4[i], 0), j, lane);
            }
            #pragma unroll
            for (int s = 0; s < 8; ++s)
                sc = DPB(as_short4((ushort4)(kv[0][s], kv[1][s], kv[2][s], kv[3][s])), as_int8(intel_sub_group_block_read8(qp + (j * 8 + s) * 128)), sc);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) sc[i] = id4[i] >= 0 ? sc[i] * 0.04419417382415922f : -INFINITY;
        intel_sub_group_block_write((local uint*)&m_slm[sg][0], as_uint(fmax(fmax(sc.s0, sc.s1), fmax(sc.s2, sc.s3))));
        barrier(CLK_LOCAL_MEM_FENCE);
        float nm = m;
        #pragma unroll 4
        for (int i = 0; i < 16; ++i) nm = fmax(nm, as_float(intel_sub_group_block_read((local const uint*)&m_slm[i][0])));
        const float resc = exp(m - nm);
        m = nm;
        float ps = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = exp(sc[i] - m);
            ps += p;
            p_slm[lane >> 3][sg >> 2][lane & 7][(sg & 3) * 4 + i] = f2bf(p);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        intel_sub_group_block_write((local uint*)&m_slm[sg][0], as_uint(ps));
        barrier(CLK_LOCAL_MEM_FENCE);
        tot *= resc;
        #pragma unroll 4
        for (int i = 0; i < 16; ++i) tot += as_float(intel_sub_group_block_read((local const uint*)&m_slm[i][0]));
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float f = sub_group_shuffle(resc, hg * 8 + h);
            #pragma unroll
            for (int s = 0; s < 4; ++s) acc[s][h] *= f;
        }
        __attribute__((opencl_unroll_hint(1)))
        for (int kg = 0; kg < 4; ++kg) {
            const short8 a = as_short8(intel_sub_group_block_read_us8((local const ushort*)&p_slm[hg][kg][0][0]));
            ushort4 v[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int id = max(ids[kg * 16 + i], 0);
                if (in_win) v[i] = intel_sub_group_block_read_us4(win + (size_t)id * 512 + j0 * 128 + hf * 64);
                else v[i] = kv_part4(win, kc, ks, 0, id, j0, hf, lane);
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int8 b;
                #pragma unroll
                for (int d = 0; d < 8; ++d) b[d] = as_int((ushort2)(v[2 * d][s], v[2 * d + 1][s]));
                acc[s] = DPB(a, b, acc[s]);
            }
        }
    }
    const float den = tot + exp(as_float(intel_sub_group_block_read((global const uint*)sink)) - m);
    float c0 = 1.0f, s0 = 0.0f, c1 = 1.0f, s1 = 0.0f;
    const int rot = j0 == 3 && lane >= 8;
    if (rot) {
        global const float* cs = csr + (size_t)r * 64 + ((lane - 8) * 4 + hf * 2) * 2;
        c0 = cs[0]; s0 = cs[1]; c1 = cs[2]; s1 = cs[3];
    }
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float d = sub_group_shuffle(den, hg * 8 + h);
        float4 v = (float4)(bfr(acc[0][h] / d), bfr(acc[1][h] / d), bfr(acc[2][h] / d), bfr(acc[3][h] / d));
        if (rot) v = (float4)(bfr(v.s0 * c0 + v.s1 * s0), bfr(v.s1 * c0 - v.s0 * s0), bfr(v.s2 * c1 + v.s3 * s1), bfr(v.s3 * c1 - v.s2 * s1));
        vstore4((ushort4)(f2bf(v.s0), f2bf(v.s1), f2bf(v.s2), f2bf(v.s3)), 0, out + (size_t)r * 8192 + (hg * 8 + h) * 512 + j0 * 128 + lane * 8 + hf * 4);
    }
}

// The five-card sum of many rows: row r belongs to card r % 5. Three launches, so no thread waits for work that has not been
// started everywhere: 1 the partials go to the owners, 2 the owner adds them, sends bf16 rows back and advances its own
// rows, 3 everybody advances the others' rows. sumbox[source 5][row / 5][NCH][16] uint4, rowbox[row][NCH][16] uint4.
inline global uint4* sumbox_at(const ulong b, const int src, const int row, const int ch) {
    return (global uint4*)b + (((size_t)src * PROWS5 + row / 5) * NCH + ch) * 16 + get_sub_group_local_id();
}
inline global uint4* rowbox_at(const ulong b, const int row, const int ch) {
    return (global uint4*)b + ((size_t)row * NCH + ch) * 16 + get_sub_group_local_id();
}
inline uint4 slot_take(global uint4* p, global int* err, const int who) {
    uint4 v = __builtin_IB_lsc_load_global_uint4(p, 0, LD_UCUC);
    int n = 0;
    while (sub_group_any(any(v == EMPTY))) {
        __builtin_IB_lsc_fence_global_untyped(FS_TG, FT_NONE);
        v = __builtin_IB_lsc_load_global_uint4(p, 0, LD_UCUC);
        if (++n > POLLS) { *err = 1 + who; v = 0u; break; }
    }
    __builtin_IB_lsc_store_global_uint4(p, 0, (uint4)(EMPTY), ST_UCUC);
    return v;
}
WGS(128) SGA
kernel void tp5p_send(global const float* part, const int rows, const int card, const ulong b0, const ulong b1, const ulong b2,
                      const ulong b3, const ulong b4) {
    const int t = get_group_id(0) * 8 + get_sub_group_id(), row = t / NCH, ch = t % NCH, own = row % 5;
    if (row >= rows || own == card) return;
    const ulong box[5] = {b0, b1, b2, b3, b4};
    const float8 a = as_float8(intel_sub_group_block_read8((global const uint*)part + (size_t)row * HD + ch * 128));
    ushort8 o;
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = as_ushort(tohalf(a[j]));
    __builtin_IB_lsc_store_global_uint4(sumbox_at(box[own], card, row, ch), 0, pack8(o), ST_UCUC);
}
WGS(128) SGA
kernel void tp5p_own(global const float* part, const int rows, const int card, const int mute4, const ulong mine, const ulong r0,
                     const ulong r1, const ulong r2, const ulong r3, const ulong r4, global int* err, global ushort* h,
                     global const float* mix, global ushort* xa, global float* x2) {
    // every fifth row: grid (5 * ceil(rows / 5)), eight chunks a group
    const int t = get_group_id(0) * 8 + get_sub_group_id(), row = (t / NCH) * 5 + card, ch = t % NCH;
    if (row >= rows) return;
    const ulong box[5] = {r0, r1, r2, r3, r4};
    float8 w[5];
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        if (mute4 && c == 4) { w[c] = 0.0f; continue; }
        if (c == card) {
            const float8 a = as_float8(intel_sub_group_block_read8((global const uint*)part + (size_t)row * HD + ch * 128));
            half8 o;
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = tohalf(a[j]);
            w[c] = convert_float8(o);
        } else {
            w[c] = unpack_h(slot_take(sumbox_at(mine, c, row, ch), err, c));
        }
    }
    const float8 s = ((w[0] + w[1]) + w[4]) + (w[2] + w[3]);
    float y[8];
    ushort8 o;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { o[j] = f2bf(s[j]); y[j] = bf2f(o[j]); }
    const uint4 v = pack8(o);
    __builtin_IB_lsc_fence_global_untyped(FS_TILE, FT_NONE);      // the slots read EMPTY before their senders may go on
    #pragma unroll
    for (int c = 0; c < 5; ++c) if (c != card) __builtin_IB_lsc_store_global_uint4(rowbox_at(box[c], row, ch), 0, v, ST_UCUC);
    hc_step(y, h, mix, xa, x2, row, ch);
}
WGS(128) SGA
kernel void tp5p_recv(const int rows, const int card, const ulong mine, global int* err, global ushort* h, global const float* mix,
                      global ushort* xa, global float* x2) {
    const int t = get_group_id(0) * 8 + get_sub_group_id(), row = t / NCH, ch = t % NCH;
    if (row >= rows || row % 5 == card) return;
    const ushort8 v = as_ushort8(slot_take(rowbox_at(mine, row, ch), err, row % 5));
    float y[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = bf2f(v[j]);
    hc_step(y, h, mix, xa, x2, row, ch);
}

// Engram of many rows: card 4 sends the value rows, cards 0..3 their gates (gatebox[source 4][row][16] uint4); then all apply.
WGS(128) SGA
kernel void tp5p_eg_send(global const float* part, global const float* gate, const int rows, const int card, const ulong r0, const ulong r1,
                         const ulong r2, const ulong r3, const ulong r4, const ulong g0, const ulong g1, const ulong g2, const ulong g3,
                         const ulong g4) {
    const int t = get_group_id(0) * 8 + get_sub_group_id(), lane = get_sub_group_local_id();
    if (card == 4) {                  // grid (5 * rows)
        const int row = t / NCH, ch = t % NCH;
        if (row >= rows) return;
        const ulong box[4] = {r0, r1, r2, r3};
        const float8 a = as_float8(intel_sub_group_block_read8((global const uint*)part + (size_t)row * HD + ch * 128));
        ushort8 o;
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = f2bf(a[j]);
        const uint4 v = pack8(o);
        #pragma unroll
        for (int c = 0; c < 4; ++c) __builtin_IB_lsc_store_global_uint4(rowbox_at(box[c], row, ch), 0, v, ST_UCUC);
    } else {                          // grid (ceil(rows / 8))
        if (t >= rows) return;
        const ulong box[5] = {g0, g1, g2, g3, g4};
        #pragma unroll
        for (int c = 0; c < 5; ++c)
            if (c != card) __builtin_IB_lsc_store_global_uint4((global uint4*)box[c] + ((size_t)card * PROWS + t) * 16 + lane, 0, (uint4)(as_uint(gate[t])), ST_UCUC);
    }
}
// Gates of the other cards into gates[row][4]. Grid (ceil(rows / 2)): 4 sub-groups a row.
WGS(128) SGA
kernel void tp5p_eg_gates(global const float* gate, const int rows, const int card, const ulong mine, global int* err, global float* gates) {
    const int t = get_group_id(0) * 8 + get_sub_group_id(), row = t >> 2, c = t & 3;
    if (row >= rows) return;
    const float g = c == card ? gate[row] : as_float(slot_take((global uint4*)mine + ((size_t)c * PROWS + row) * 16 + get_sub_group_local_id(), err, c).s0);
    if (get_sub_group_local_id() == 0) gates[row * 4 + c] = g;
}
WGS(128) SGA
kernel void tp5p_eg_apply(global const float* part, global const float* gates, const int rows, const int card, const ulong mine,
                          global int* err, global ushort* h, global const float* mix, global ushort* xa, global float* x2) {
    const int t = get_group_id(0) * 8 + get_sub_group_id(), row = t / NCH, ch = t % NCH;
    if (row >= rows) return;
    ushort8 val;
    if (card == 4) {
        const float8 a = as_float8(intel_sub_group_block_read8((global const uint*)part + (size_t)row * HD + ch * 128));
        #pragma unroll
        for (int j = 0; j < 8; ++j) val[j] = f2bf(a[j]);
    } else {
        val = as_ushort8(slot_take(rowbox_at(mine, row, ch), err, 4));
    }
    const float4 pre = vload4(0, mix + row * 32), g = vload4(row, gates);
    global ushort* hp = h + (size_t)row * (HC * HD) + ch * 128;
    float xv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) xv[j] = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        ushort8 x = intel_sub_group_block_read_us8(hp + c * HD);
        #pragma unroll
        for (int j = 0; j < 8; ++j) { x[j] = f2bf(bf2f(x[j]) + g[c] * bf2f(val[j])); xv[j] += pre[c] * bf2f(x[j]); }
        intel_sub_group_block_write_us8(hp + c * HD, x);
    }
    put_xa(xv, xa, x2, row, ch);
}
