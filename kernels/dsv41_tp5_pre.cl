// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// DeepSeek-V4.1-Flash on five cards: prompt kernels (256-GRF). Every weight tile is decoded once for up to 32 rows.
//
// Activations are staged rotated (x * suh, H128) in blocks of 8 rows, in DPAS order:
//   A[row / 8][K block][pair 4][half 2][row & 7][16 dims] fp16, dims = block * 128 + pair * 32 + half * 16 + lane
// and asum[row][K slice] holds the sum of a row's rotated values over one K slice (the mul1 affine needs it).
#include "dsv41_tp5_util.clh"

void __builtin_IB_lsc_prefetch_global_uint(const __global uint* p, int o, enum LSC_LDCC c);
#define PF_LINE(P, ON) { if (ON) __builtin_IB_lsc_prefetch_global_uint((P), 0, (enum LSC_LDCC)4); }      // into L1 and L2

#define MT 4                  // 8-row blocks per weight decode
#define MR (MT * 8)

// one row's block of 128 rotated values into the staged layout
inline void put_rot(global half* A8, const int row, const float* v) {      // A8: the row's 8-row block at this K block
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        intel_sub_group_block_write_us((global ushort*)A8 + (j >> 1) * 256 + (j & 1) * 128 + (row & 7) * 16, as_ushort(tohalf(v[j])));
}


// ------------------------------------------------------------------------------------------------------------
// Expert tiles, 64 output columns (four strips) per thread: the staged inputs of 32 K are read once and stay in
// registers for all four strips. acc[strip][t][r] = rows [8 t + r] . column strip `col0 / 16 + strip`.
// ------------------------------------------------------------------------------------------------------------
#define NS 4
#define LO(R) exl3_sel_lo(R, sub_group_shuffle_xor(R, 8), ch)
#define HI(R) exl3_sel_hi(R, sub_group_shuffle_xor(R, 8), ch)
#define TF exl3_tile_f16_raw_from_v4
#define HALF_b3(Q, w, B0, B1) { \
    const uint a = (Q) ? HI(w[1]) : LO(w[0]), b = (Q) ? LO(w[2]) : HI(w[0]), c = (Q) ? HI(w[2]) : LO(w[1]); \
    exl3_b3_build_v4_from_w2(a, b, ch, &v0, &v1, &v2, &v3); B0 = TF(v0, v1, v2, v3, 15u, 13u, 12u, 10u); \
    exl3_b3_build_v4_from_w2((b << 16) | (c >> 16), c << 16, ch, &v0, &v1, &v2, &v3); B1 = TF(v0, v1, v2, v3, 15u, 13u, 12u, 10u); }
#define HALF_b5(Q, w, B0, B1) { \
    const uint a = (Q) ? HI(w[2]) : LO(w[0]), b = (Q) ? LO(w[3]) : HI(w[0]), c = (Q) ? HI(w[3]) : LO(w[1]), \
               d = (Q) ? LO(w[4]) : HI(w[1]), e = (Q) ? HI(w[4]) : LO(w[2]); \
    exl3_b5_build_v4_from_w3(a, b, c, ch, &v0, &v1, &v2, &v3); B0 = TF(v0, v1, v2, v3, 14u, 11u, 9u, 6u); \
    exl3_b5_build_v4_from_w3((c << 16) | (d >> 16), (d << 16) | (e >> 16), e << 16, ch, &v0, &v1, &v2, &v3); B1 = TF(v0, v1, v2, v3, 14u, 11u, 9u, 6u); }
#define HALF_b7(Q, w, B0, B1) { \
    const uint a = (Q) ? HI(w[3]) : LO(w[0]), b = (Q) ? LO(w[4]) : HI(w[0]), c = (Q) ? HI(w[4]) : LO(w[1]), d = (Q) ? LO(w[5]) : HI(w[1]), \
               e = (Q) ? HI(w[5]) : LO(w[2]), f = (Q) ? LO(w[6]) : HI(w[2]), g = (Q) ? HI(w[6]) : LO(w[3]); \
    exl3_b7_build_v4_from_w4(a, b, c, d, ch, &v0, &v1, &v2, &v3); B0 = TF(v0, v1, v2, v3, 13u, 9u, 6u, 2u); \
    exl3_b7_build_v4_from_w4((d << 16) | (e >> 16), (e << 16) | (f >> 16), (f << 16) | (g >> 16), g << 16, ch, &v0, &v1, &v2, &v3); \
    B1 = TF(v0, v1, v2, v3, 13u, 9u, 6u, 2u); }
#define PAIR_b4(x, B0, B1) { \
    exl3_b4_build_v4(x.s0, ch, &v0, &v1, &v2, &v3); B0 = TF(v0, v1, v2, v3, 14u, 12u, 10u, 8u); \
    exl3_b4_build_v4(x.s1, ch, &v0, &v1, &v2, &v3); B1 = TF(v0, v1, v2, v3, 14u, 12u, 10u, 8u); }
#define PAIR_b6(x, B0, B1) { \
    exl3_b6_build_v4_from_w3(LO(x.s0), HI(x.s0), LO(x.s1), ch, &v0, &v1, &v2, &v3); B0 = TF(v0, v1, v2, v3, 13u, 10u, 7u, 4u); \
    exl3_b6_build_v4_from_w3(HI(x.s1), LO(x.s2), HI(x.s2), ch, &v0, &v1, &v2, &v3); B1 = TF(v0, v1, v2, v3, 13u, 10u, 7u, 4u); }
#define PAIR_b8(x, B0, B1) { \
    exl3_b8_build_v4(x.s0, x.s1, ch, &v0, &v1, &v2, &v3); B0 = TF(v0, v1, v2, v3, 12u, 8u, 4u, 0u); \
    exl3_b8_build_v4(x.s2, x.s3, ch, &v0, &v1, &v2, &v3); B1 = TF(v0, v1, v2, v3, 12u, 8u, 4u, 0u); }
#define PAIR_b10(x, B0, B1) { \
    const uint r0 = sub_group_shuffle_xor(x.s0, 8), r1 = sub_group_shuffle_xor(x.s1, 8), r2 = sub_group_shuffle_xor(x.s2, 8), \
               r3 = sub_group_shuffle_xor(x.s3, 8), r4 = sub_group_shuffle_xor(x.s4, 8); \
    exl3_b10_build_t0(x.s0, r0, x.s1, r1, x.s2, r2, ch, &v0, &v1, &v2, &v3); B0 = TF(v0, v1, v2, v3, 15u, 10u, 5u, 0u); \
    exl3_b10_build_t1(x.s2, r2, x.s3, r3, x.s4, r4, ch, &v0, &v1, &v2, &v3); B1 = TF(v0, v1, v2, v3, 15u, 10u, 5u, 0u); }
#define PAIR_b12(x, B0, B1) { B0 = exl3_b12_tile_f16_raw(x.s0, x.s1, x.s2, ch); B1 = exl3_b12_tile_f16_raw(x.s3, x.s4, x.s5, ch); }
#define WIDE_A(P) \
    ushort16 a[MTV]; \
    _Pragma("unroll") \
    for (int t = 0; t < MTV; ++t) a[t] = intel_sub_group_block_read_us16((global const ushort*)A + (size_t)t * stride + blk * 1024 + (P) * 256);
#define WIDE_ROWS(R, ROW) \
    _Pragma("unroll") \
    for (int y = 0; y < (R); ++y) { \
        const uint4 q = intel_sub_group_block_read4(W + (size_t)((ROW) + y) * 128 + col0); \
        w[0][y] = q.s0; w[1][y] = q.s1; w[2][y] = q.s2; w[3][y] = q.s3; }
#define WIDE_DP(S) \
    _Pragma("unroll") \
    for (int t = 0; t < MTV; ++t) { acc[S][t] = DP(as_short8(a[t].lo), b0, acc[S][t]); acc[S][t] = DP(as_short8(a[t].hi), b1, acc[S][t]); }
// (the loops over a block's quarters stay rolled: eight bit widths unrolled are 670 KB of code, and instruction fetch then
//  takes as long as the arithmetic)
#define WIDE_HALF(BITS, R, DECQ) \
    case BITS: { \
        __attribute__((opencl_unroll_hint(1))) \
        for (int blk = 0; blk < nb; ++blk) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int hi = 0; hi < 2; ++hi) { \
                uint w[NS][8]; \
                WIDE_ROWS(R, (blk * 2 + hi) * (R)) \
                _Pragma("unroll") for (int q = 0; q < 2; ++q) { \
                    WIDE_A(hi * 2 + q) \
                    _Pragma("unroll") for (int s = 0; s < NS; ++s) { uint v0, v1, v2, v3; int8 b0, b1; DECQ(q, w[s], b0, b1) WIDE_DP(s) } } } } } break;
#define WIDE_PAIR(BITS, R, DECP) \
    case BITS: { \
        __attribute__((opencl_unroll_hint(1))) \
        for (int blk = 0; blk < nb; ++blk) { \
            __attribute__((opencl_unroll_hint(1))) \
            for (int p = 0; p < 4; ++p) { \
                uint w[NS][8]; \
                WIDE_ROWS(R, (blk * 4 + p) * (R)) \
                WIDE_A(p) \
                _Pragma("unroll") for (int s = 0; s < NS; ++s) { \
                    uint8 x; x.s0 = w[s][0]; x.s1 = w[s][1]; x.s2 = w[s][2]; x.s3 = w[s][3]; x.s4 = w[s][4]; x.s5 = w[s][5]; uint v0, v1, v2, v3; int8 b0, b1; DECP(x, b0, b1) WIDE_DP(s) } } } } break;
#define DEF_WIDE(NAME, MTV_) \
inline void NAME(global const uint* W, global const half* A, const size_t stride, const int bits, const int nb, const int col0, const int ch, float8 acc[NS][MT]) { \
    switch (bits) { WIDE_CASES default: break; } }
#define WIDE_CASES \
    WIDE_HALF(3, 3, HALF_b3) WIDE_PAIR(4, 2, PAIR_b4) WIDE_HALF(5, 5, HALF_b5) WIDE_PAIR(6, 3, PAIR_b6) \
    WIDE_HALF(7, 7, HALF_b7) WIDE_PAIR(8, 4, PAIR_b8) WIDE_PAIR(10, 5, PAIR_b10) WIDE_PAIR(12, 6, PAIR_b12)
#define MTV 4
DEF_WIDE(wide4, 4)
#undef MTV
#define MTV 2
DEF_WIDE(wide2, 2)
#undef MTV
#define WIDE(W, A, STRIDE, NT8, BITS, NB, COL0, CH, ACC) \
    if ((NT8) > 2) wide4(W, A, STRIDE, BITS, NB, COL0, CH, ACC); else wide2(W, A, STRIDE, BITS, NB, COL0, CH, ACC);
// eight strips of a row from the two halves in SLM
inline void gather8(local const half* h0, local const half* h1, float* v) {
    const ushort4 a = intel_sub_group_block_read_us4((local const ushort*)h0), b = intel_sub_group_block_read_us4((local const ushort*)h1);
    v[0] = convert_float(as_half(a.s0)); v[1] = convert_float(as_half(a.s1)); v[2] = convert_float(as_half(a.s2)); v[3] = convert_float(as_half(a.s3));
    v[4] = convert_float(as_half(b.s0)); v[5] = convert_float(as_half(b.s1)); v[6] = convert_float(as_half(b.s2)); v[7] = convert_float(as_half(b.s3));
}
// ------------------------------------------------------------------------------------------------------------
// Experts. chunk[c]: expert, rows m <= 32, first pair p0 (a multiple of 8). pair[p]: row (-1: padding), expert; pw[p].
// ------------------------------------------------------------------------------------------------------------
typedef struct { int e, m, p0, pad; } Chunk;

// The gate and up inputs of pairs 8 g .. 8 g + 7. Grid (2 K halves, pairs / 8), local 20 sub-groups. Eight pairs a thread:
// every store fills its cache lines.
WGS(320) SGA
kernel void tp5p_rot(global const ushort* xa, global const float* x2, global const ushort* nw, global const int2* pair,
                     const int p_first, global const Exp* tab, global half* A, global float* asum, const float eps) {
    const int g8 = get_group_id(1), kh = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id(), blk = kh * 20 + sg;
    local float ls[20][16];
    const ushort8 wn = intel_sub_group_block_read_us8(nw + blk * 128);
    float8 v[2][8];                  // [gate, up][strip][pair]
    float16 q = 0.0f;                // lane sums: gate of pairs 0..7, up of pairs 0..7
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int2 pe = pair[p_first + g8 * 8 + i];
        float t[2][8];
        if (pe.x < 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) t[0][j] = t[1][j] = 0.0f;
        } else {
            const float ri = row_rinv(x2, pe.x, eps);
            const ushort8 x = intel_sub_group_block_read_us8(xa + (size_t)pe.x * HD + blk * 128);
            const ulong vec = tab[pe.y].vec;
            const int nt = tab[pe.y].nt;
            const float8 s0 = vec8(vec, nt, VEC_SUH1 + blk), s1 = vec8(vec, nt, VEC_SUH3 + blk);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float xn = bfr(bf2f(wn[j]) * (bf2f(x[j]) * ri));
                t[0][j] = xn * s0[j]; t[1][j] = xn * s1[j];
                fwht16v(&t[0][j], lane); fwht16v(&t[1][j], lane);
            }
            fwht8s(t[0]); fwht8s(t[1]);
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u)
            #pragma unroll
            for (int j = 0; j < 8; ++j) { const float r = convert_float(tohalf(t[u][j])); v[u][j][i] = r; q[u * 8 + i] += r; }
    }
    #pragma unroll
    for (int u = 0; u < 2; ++u)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            ushort8 o;
            #pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = as_ushort(tohalf(v[u][j][i]));
            intel_sub_group_block_write_us8((global ushort*)A + ((size_t)g8 * 2 + u) * (8 * HD) + blk * 1024 + j * 128, o);
        }
    float r[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] = sub_group_reduce_add(q[i]);
    if (lane == 0)
        #pragma unroll
        for (int i = 0; i < 16; ++i) ls[sg][i] = r[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = 0.0f;
        for (int k = 0; k < 20; ++k) t += as_float(intel_sub_group_block_read((local const uint*)&ls[k][0]));
        asum[(g8 * 8 + (lane & 7)) * 4 + (lane >> 3) * 2 + kh] = t;
    }
}

// Gate and up of (tile, chunk), SwiGLU, and the staged input of the down projection:
// Act[p / 8][tile][pair][half][p & 7][16], act_sum[p][tile]. Grid (4, chunks).
WGS(256) SGA
kernel void tp5p_gu(global const Chunk* chunk, const int c_first, const int p_first, global const Exp* tab, global const half* A,
                    global const float* asum, global half* Act, global float* act_sum) {
    // the group sits on one core: its 16 threads (4 tiles x gate / up x 2 halves) share the staged inputs through the L1
    const Chunk ck = chunk[c_first + get_group_id(1)];
    const int sgi = get_sub_group_id(), tile = sgi >> 2, sg0 = sgi & 3, p0 = ck.p0 - p_first, m = ck.m;
    global const Exp* x = tab + ck.e;
    const int nt = x->nt, bits = x->b13;
    const int lane = get_sub_group_local_id(), ch = lane >> 3, up = sg0 >> 1, hf = sg0 & 1;
    const int nt8 = (m + 7) >> 3;
    // The strips of a tile meet in local memory, eight rows at a time: local memory is taken from the L1, and two groups of
    // 64 KB on a core left so little of it that they ran slower than one after the other.
    local half part_[4][2][2][8][4][16];
    local half (*part)[2][8][4][16] = part_[tile];
    float8 acc[NS][MT];
    if (tile < nt) {
        #pragma unroll
        for (int i = 0; i < NS; ++i)
            #pragma unroll
            for (int t = 0; t < MT; ++t) acc[i][t] = 0.0f;
        global const uint* W = (global const uint*)x->w13 + (size_t)(tile * 2 + up) * (size_t)(NCH * 2 * bits * 128);
        WIDE(W, A + ((size_t)(p0 >> 3) * 2 + up) * (8 * HD), 16 * HD, nt8, bits, NCH, hf * 64, ch, acc)
    }
    for (int t = 0; t < nt8; ++t) {
        if (t) barrier(CLK_LOCAL_MEM_FENCE);
        if (tile < nt)
        for (int r = t * 8; r < min(m, t * 8 + 8); ++r) {
            const float d = (asum[(p0 + r) * 4 + up * 2] + asum[(p0 + r) * 4 + up * 2 + 1]) * EXL3_D_MUL1_F32;
            ushort4 o;
            #pragma unroll
            for (int i = 0; i < NS; ++i) { float v = fma(acc[i][r >> 3][r & 7], EXL3_C_MUL1_F32, d); fwht16v(&v, lane); o[i] = as_ushort(tohalf(v)); }
            intel_sub_group_block_write_us4((local ushort*)&part[up][hf][r & 7][0][0], o);
        }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tile < nt)
    for (int sg = t * 8 + sg0; sg < min(m, t * 8 + 8); sg += 4) {
    float s[2][8];
    #pragma unroll
    for (int q = 0; q < 2; ++q) { gather8(&part[q][0][sg & 7][0][0], &part[q][1][sg & 7][0][0], s[q]); fwht8s(s[q]); }
    const float8 h1 = vec8(x->vec, nt, VEC_TILES + tile), h3 = vec8(x->vec, nt, VEC_TILES + nt + tile), h2 = vec8(x->vec, nt, VEC_TILES + 2 * nt + tile);
    float a[8], q = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        a[j] = silu_f(fmin(s[0][j] * h1[j], 10.0f)) * clamp(s[1][j] * h3[j], -10.0f, 10.0f) * h2[j];
        fwht16v(&a[j], lane);
    }
    fwht8s(a);
    #pragma unroll
    for (int j = 0; j < 8; ++j) { a[j] = convert_float(tohalf(a[j])); q += a[j]; }
    const int p = p0 + sg;
    put_rot(Act + (size_t)(p >> 3) * 4096 + tile * 1024, p, a);
    q = sub_group_reduce_add(q);
    if (lane == 0) act_sum[p * 4 + tile] = q;
    }
    }
}

// Down projection of (out tile, chunk), weighted: y[p][H] fp16. Grid (40, chunks).
WGS(32) SGA
kernel void tp5p_down(global const Chunk* chunk, const int c_first, const int p_first, global const float* pw, global const Exp* tab,
                      global const half* Act, global const float* act_sum, global half* y) {
    const Chunk ck = chunk[c_first + get_group_id(1)];
    const int tile = get_group_id(0), p0 = ck.p0 - p_first, m = ck.m;
    global const Exp* x = tab + ck.e;
    const int nt = x->nt, bits = x->b2;
    const int hf = get_sub_group_id(), lane = get_sub_group_local_id(), ch = lane >> 3, nt8 = (m + 7) >> 3;
    local half part[2][8][4][16];
    float8 acc[NS][MT];
    {
        #pragma unroll
        for (int i = 0; i < NS; ++i)
            #pragma unroll
            for (int t = 0; t < MT; ++t) acc[i][t] = 0.0f;
        global const uint* W = (global const uint*)x->w2 + (size_t)tile * (size_t)(nt * 2 * bits * 128);
        WIDE(W, Act + (size_t)(p0 >> 3) * 4096, 4096, nt8, bits, nt, hf * 64, ch, acc)
    }
    const float8 sv = vec8(x->vec, nt, VEC_SVH2 + tile);
    for (int t = 0; t < nt8; ++t) {
        if (t) barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = t * 8; r < min(m, t * 8 + 8); ++r) {
            global const float* q = act_sum + (p0 + r) * 4;
            const float d = (q[0] + q[1] + q[2] + (nt > 3 ? q[3] : 0.0f)) * EXL3_D_MUL1_F32;
            ushort4 o;
            #pragma unroll
            for (int i = 0; i < NS; ++i) { float v = fma(acc[i][r >> 3][r & 7], EXL3_C_MUL1_F32, d); fwht16v(&v, lane); o[i] = as_ushort(tohalf(v)); }
            intel_sub_group_block_write_us4((local ushort*)&part[hf][r & 7][0][0], o);
        }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int r = t * 8 + hf; r < min(m, t * 8 + 8); r += 2) {
        float v[8];
        gather8(&part[0][r & 7][0][0], &part[1][r & 7][0][0], v);
        fwht8s(v);
        const float w = pw[ck.p0 + r];
        ushort8 o;
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = as_ushort(tohalf(v[j] * sv[j] * w));
        intel_sub_group_block_write_us8((global ushort*)y + (size_t)(p0 + r) * HD + tile * 128, o);
    }
    }
}

// Adds a batch's pairs to the rows' partial sums: row r owns list[at[r] .. at[r + 1]). Grid (5 * rows), local 128.
WGS(128) SGA
kernel void tp5p_acc(global const half* y, global const int* at, global const int* list, const int p_first, const int first,
                     global float* part, const int rows) {
    const int t = get_group_id(0) * 8 + get_sub_group_id(), row = t / NCH, ch = t % NCH;
    if (row >= rows) return;
    global uint* o = (global uint*)part + (size_t)row * HD + ch * 128;
    float8 a = first ? (float8)(0.0f) : as_float8(intel_sub_group_block_read8(o));
    const int i1 = at[row + 1];
    for (int i = at[row]; i < i1; ++i)
        a += convert_float8(as_half8(intel_sub_group_block_read_us8((global const ushort*)y + (size_t)(list[i] - p_first) * HD + ch * 128)));
    intel_sub_group_block_write8(o, as_uint8(a));
}

// ------------------------------------------------------------------------------------------------------------
// Dense projections. K is cut in `ksl` slices of `kbs` blocks.
// ------------------------------------------------------------------------------------------------------------
// Staged input of a dense projection. mode 1: bf16 rows normalised with x2 / nw   2: bf16 rows as they are
// 3: bf16 rows normalised over their K = kbs * 128 values (ksl == 1)   4: tp5p_att's rows as they are. Grid (ksl, rows), local kbs sub-groups.
SGA kernel void tp5p_rotin(global const ushort* in, const int in_stride, const int mode, global const float* x2, global const ushort* nw,
                           global const half* suh, const int kbs, const int nb, global half* A, global float* asum, const float eps) {
    const int r = get_group_id(1), ks = get_group_id(0), blk = ks * kbs + get_sub_group_id(), lane = get_sub_group_local_id();
    global const ushort* ip = in + (size_t)r * in_stride + blk * 128;
    float v[8], q = 0.0f;
    if (mode == 4) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = bf2f(ip[(lane & 7) * 16 + j * 2 + (lane >> 3)]);
    } else {
        const ushort8 x = intel_sub_group_block_read_us8(ip);
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = bf2f(x[j]);
    }
    if (mode & 1) {
        float ri;
        if (mode == 1) {
            ri = row_rinv(x2, r, eps);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) q += v[j] * v[j];
            ri = 1.0f / sqrt(work_group_reduce_add(q) / (float)(kbs * 128) + eps);
            q = 0.0f;
        }
        const ushort8 w = intel_sub_group_block_read_us8(nw + blk * 128);
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = bfr(bf2f(w[j]) * (v[j] * ri));
    }
    const float8 s = convert_float8(as_half8(intel_sub_group_block_read_us8((global const ushort*)suh + blk * 128)));
    #pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] *= s[j]; fwht16v(&v[j], lane); }
    fwht8s(v);
    #pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = convert_float(tohalf(v[j])); q += v[j]; }
    put_rot(A + (size_t)(r >> 3) * (size_t)(nb * 1024) + blk * 1024, r, v);
    q = work_group_reduce_add(q);
    if (get_local_id(0) == 0) {
        asum[r * 4 + ks] = q;
        if (get_num_groups(0) == 1) asum[r * 4 + 1] = asum[r * 4 + 2] = asum[r * 4 + 3] = 0.0f;   // any K split may follow
    }
}

// The tiles of a dense projection as plain fp16 pairs: out[tile * 8 + strip][K / 16][8 pairs][16]. Grid (tiles, nb / 4).
#define UNPACK(P, B0, B1) { \
    intel_sub_group_block_write8(o + (size_t)(blk * 4 + (P)) * 256, as_uint8(B0)); \
    intel_sub_group_block_write8(o + (size_t)(blk * 4 + (P)) * 256 + 128, as_uint8(B1)); }
#define UNPACK_CASE(BITS, RPB, BM, TF_) case BITS: { const int tot = nb * (RPB); for (int blk = b0; blk < b1; ++blk) { BM(W, tot, blk, TF_, UNPACK) } } break;
WGS(128) SGA
kernel void tp5p_unpack(global const uint* w, const int tile_words, const int bits, const int nb, global uint* out) {
    const int tile = get_group_id(0), ns = get_sub_group_id(), n0 = ns * 16, ch = get_sub_group_local_id() >> 3, N = 128;
    const int b0 = get_group_id(1) * 4, b1 = min(nb, b0 + 4);
    global const uint* W = w + (size_t)tile * tile_words;
    global uint* o = out + (size_t)(tile * 8 + ns) * (size_t)(nb * 1024);
    switch (bits) {
        UNPACK_CASE(8, 16, EXL3_BLK_STEP_b8, exl3_tile_f16_exact_from_v4)
        UNPACK_CASE(10, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_exact_from_v4)
        UNPACK_CASE(12, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_exact)
        default: break;
    }
}

// post 0: bf16 rows out[r][stride]   1: attention queries (RoPE)   2: index queries (RoPE, fp4, DPAS layout of tp5_ixscore)
//      3: fp32 rows. A thread takes 32 rows of half a tile; a work-group (one core) 256 rows of two tiles, so that its
//      threads share both operands through the L1. Grid (ceil(rows / 256), ceil(tiles / 2)).
WGS(512) SGA
kernel void tp5p_gemm(global const uint* W, global const half* svh, global const half* A, const int nb, const int tiles, const int rows,
                      const int post, global const float* cs, const int stride, global void* out) {
    const int gt = get_group_id(1), gr = get_group_id(0);
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), hf = (sg >> 3) & 1, rb = sg & 7;
    const int tile = gt * 2 + (sg >> 4), r0 = gr * 256 + rb * 32, m = min(rows - r0, 32);
    const int nt8 = min((min(rows - gr * 256, 32) + 7) >> 3, 4);      // of the group's first rows: the barriers must agree
    local half part_[2][8][2][8][4][16];
    local half (*part)[8][4][16] = part_[sg >> 4][rb];
    const int on = tile < tiles && m > 0;
    float8 acc[4][4];
    #pragma unroll
    for (int t = 0; t < 4; ++t)
        #pragma unroll
        for (int s = 0; s < 4; ++s) acc[t][s] = 0.0f;
    const size_t as = (size_t)nb * 1024;
    if (on) {
        global const ushort* ap = (global const ushort*)A + (size_t)(r0 >> 3) * as;
        global const uint* wp = W + (size_t)(tile * 8 + hf * 4) * as;
        const int t2 = m > 8, t3 = m > 16, t4 = m > 24;      // short blocks: do not read past the staged rows
        // One thread of those that share an operand fetches it into the L1, eight steps ahead. Without that they all miss at the
        // same moment, every miss goes to the L2 by itself, and the loop runs at half the speed.
        __attribute__((opencl_unroll_hint(1)))
        for (int k = 0; k < nb * 8; ++k) {
            const int kp = min(k + 8, nb * 8 - 1);
            if (rb == (k & 7)) {
                #pragma unroll
                for (int s = 0; s < 4; ++s) PF_LINE(wp + (size_t)s * as + kp * 128 + lane * 16, lane < 8)
            }
            if ((sg >> 3) == (k & 3)) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) PF_LINE((global const uint*)(ap + (size_t)t * as + kp * 128) + lane * 16, lane < 4)
            }
            short8 a[4];
            a[0] = as_short8(intel_sub_group_block_read_us8(ap + k * 128));
            a[1] = as_short8(intel_sub_group_block_read_us8(ap + t2 * as + k * 128));
            a[2] = as_short8(intel_sub_group_block_read_us8(ap + (t3 * 2) * as + k * 128));
            a[3] = as_short8(intel_sub_group_block_read_us8(ap + (t4 * 3) * as + k * 128));
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int8 b = as_int8(intel_sub_group_block_read8(wp + (size_t)s * as + k * 128));
                #pragma unroll
                for (int t = 0; t < 4; ++t) acc[t][s] = DP(a[t], b, acc[t][s]);
            }
        }
    }
    const float8 sv = on ? convert_float8(as_half8(intel_sub_group_block_read_us8((global const ushort*)svh + tile * 128))) : (float8)0.0f;
    for (int t = 0; t < nt8; ++t) {
    if (t) barrier(CLK_LOCAL_MEM_FENCE);
    if (on)
    for (int r = t * 8; r < min(m, t * 8 + 8); ++r) {
        ushort4 o;
        #pragma unroll
        for (int i = 0; i < 4; ++i) { float v = acc[r >> 3][i][r & 7]; fwht16v(&v, lane); o[i] = as_ushort(tohalf(v)); }
        intel_sub_group_block_write_us4((local ushort*)&part[hf][r & 7][0][0], o);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (on)
    for (int r = t * 8 + hf; r < min(m, t * 8 + 8); r += 2) {
        float v[8];
        gather8(&part[0][r & 7][0][0], &part[1][r & 7][0][0], v);
        fwht8s(v);
        const int row = r0 + r;
        if (post == 3) {
            float8 o;
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = v[j] * sv[j];
            intel_sub_group_block_write8((global uint*)out + (size_t)row * stride + tile * 128, as_uint8(o));
            continue;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = bfr(v[j] * sv[j]);
        if (post == 2 || (post == 1 && (tile & 3) == 3)) {
            global const uint* c = (global const uint*)cs + (size_t)row * 64;     // (cos, sin) of 32 pairs: 4 strips of 8 pairs
            const float4 a = as_float4(intel_sub_group_block_read4(c));           // element j: words 16 j + lane
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                // lanes 2 p, 2 p + 1 of strip j hold pair p: cos in word 2 p, sin in word 2 p + 1
                const float cv = sub_group_shuffle(a[j], lane & ~1), sn = sub_group_shuffle(a[j], lane | 1);
                v[4 + j] = bfr(rope_lane(v[4 + j], lane, cv, sn));
            }
        }
        if (post < 2) {
            ushort8 o;
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = f2bf(v[j]);
            intel_sub_group_block_write_us8((global ushort*)out + (size_t)row * stride + tile * 128, o);
            continue;
        }
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
                const float amax = fmax(sub_group_reduce_max(fmax(fabs(v[j]), fabs(v[j + 1]))), 6.0f * 0x1p-126f);
                const float sc = pow2_ceil(amax * (1.0f / 6.0f));
                v[j] = e2m1_at(f_to_e2m1(clamp(v[j] / sc, -6.0f, 6.0f)), 0, 0x1p126f) * sc;
                v[j + 1] = e2m1_at(f_to_e2m1(clamp(v[j + 1] / sc, -6.0f, 6.0f)), 0, 0x1p126f) * sc;
        }
        // column d = 16 j + lane: slot d & 7, dim-in-slot d >> 3 = 2 j + (lane >> 3)
        const int ds = lane & 7, hf = lane >> 3;
        const int slot = (tile >> 4) * 8 + ds, h = tile & 15;
        global ushort* o = (global ushort*)out + (size_t)row * stride + (slot * 128 + h) * 2 + hf;
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j * 32] = f2bf(v[j]);
    }
    }
}

// Requantises 4-bpw trellis tiles (the draft layers' experts) to U3. Grid (tiles); interleaved: tiles alternate gate / up,
// whose output scales are nt groups apart. sv: (lowest magnitude, step) of the first group. The step is the best one for a normal distribution of the tile's rms.
#define RQ_SUM(P, B0, B1) { \
    for (int j = 0; j < 8; ++j) { \
        const half4 h = (half4)(as_half2(B0[j]), as_half2(B1[j])); \
        const float4 v = convert_float4(h) * EXL3_C_MUL1_F32 + EXL3_D_MUL1_F32; \
        sq += dot(v, v); } }
#define RQ_PUT(P, B0, B1) { \
    uint c[32]; \
    for (int j = 0; j < 8; ++j) { \
        const half4 h = (half4)(as_half2(B0[j]), as_half2(B1[j])); \
        const float4 v = (convert_float4(h) * EXL3_C_MUL1_F32 + EXL3_D_MUL1_F32) / st + 4.0f; \
        const uint4 q = convert_uint4(clamp(floor(v), 0.0f, 7.0f)); \
        c[2 * j] = q.s0; c[2 * j + 1] = q.s1; c[16 + 2 * j] = q.s2; c[17 + 2 * j] = q.s3; } \
    uint w0 = 0, w1 = 0, w2 = 0; \
    for (int k = 0; k < 10; ++k) { w0 |= c[k] << (3 * k); w1 |= c[10 + k] << (3 * k); w2 |= c[20 + k] << (3 * k); } \
    w0 |= (c[30] & 3u) << 30; w2 |= (c[30] >> 2) << 30; w1 |= (c[31] & 3u) << 30; w2 |= (c[31] >> 2) << 31; \
    global uint* o = dst + (size_t)tile * (size_t)(nb * 12 * 128) + (size_t)(blk * 12 + (P) * 3) * 128 + n0; \
    intel_sub_group_block_write(o, w0); intel_sub_group_block_write(o + 128, w1); intel_sub_group_block_write(o + 256, w2); }
WGS(128) SGA
kernel void tp5_requant(global const uint* src, const int nb, global uint* dst, global float* sv, const int interleaved, const int nt) {
    const int tile = get_group_id(0), n0 = get_sub_group_id() * 16, ch = get_sub_group_local_id() >> 3, N = 128, tot = nb * 16;
    global const uint* W = src + (size_t)tile * (size_t)(tot * 128);
    float sq = 0.0f;
    for (int blk = 0; blk < nb; ++blk) { EXL3_BLK_STEP_b8(W, tot, blk, exl3_tile_f16_raw_from_v4, RQ_SUM) }
    const float st = 0.586f * sqrt(work_group_reduce_add(sq) / (float)(nb * 128 * 128));
    for (int blk = 0; blk < nb; ++blk) { EXL3_BLK_STEP_b8(W, tot, blk, exl3_tile_f16_raw_from_v4, RQ_PUT) }
    if (get_local_id(0) < 2) sv[(interleaved ? (tile & 1) * nt + (tile >> 1) : tile) * 2 + get_local_id(0)] *= st / (32.0f * EXL3_C_MUL1_F32);
}

// ------------------------------------------------------------------------------------------------------------
// Router scores of prompt rows: sqrt(softplus(x . gate)), 64 experts and eight rows a thread. Grid (E / 64, ceil(rows / 8)),
// local 8 K slices. gate: bf16 pairs [E / 16][HD / 2][16].
// ------------------------------------------------------------------------------------------------------------
WGS(128) SGA
kernel void tp5p_route(global const ushort* xa, global const float* x2, global const ushort* nw, global const uint* gate, global float* out,
                       const int rows, const float eps) {
    const int g = get_group_id(0) * 4, sg = get_sub_group_id(), r0 = get_group_id(1) * 8, S = min(rows - r0, 8);
    local float part[8][8][4][16];
    float ri[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) ri[r] = r < S ? row_rinv(x2, r0 + r, eps) : 0.0f;
    float8 acc[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) acc[s] = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int b = sg * 5; b < sg * 5 + 5; ++b) {
        const ushort8 w = intel_sub_group_block_read_us8(nw + b * 128);
        float8 wf;
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = bf2f(w[j]);
        ushort8 a[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const ushort8 x = r < S ? intel_sub_group_block_read_us8(xa + (size_t)(r0 + r) * HD + b * 128) : (ushort8)0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) a[j][r] = f2bf(wf[j] * (bf2f(x[j]) * ri[r]));
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int s = 0; s < 4; ++s)
                acc[s] = DPB(as_short8(a[j]), as_int8(intel_sub_group_block_read8(gate + ((size_t)(g + s) * (HD / 2) + b * 64 + j * 8) * 16)), acc[s]);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r)
        if (r < S) intel_sub_group_block_write4((local uint*)&part[sg][r][0][0], (uint4)(as_uint(acc[0][r]), as_uint(acc[1][r]), as_uint(acc[2][r]), as_uint(acc[3][r])));
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < S) {
        float4 v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v += as_float4(intel_sub_group_block_read4((local const uint*)&part[i][sg][0][0]));
        #pragma unroll
        for (int s = 0; s < 4; ++s) v[s] = sqrt(v[s] > 20.0f ? v[s] : log1p(exp(v[s])));
        intel_sub_group_block_write4((global uint*)(out + (size_t)(r0 + sg) * 512 + g * 16), as_uint4(v));
    }
}

// The 24 mix functionals of a sub-block as bf16 pairs, each the sum of two bf16 values (16 bits of mantissa), so that DPAS
// can apply them: f[ch][copy * 8 + step][3 strips][8 pairs][16]; strips: hi 0..15 | hi 16..23, lo 0..7 | lo 8..23.
// Grid (NCH): local 4 copies.
WGS(64) SGA
kernel void tp5p_fnv(global const float* fn, global uint* f) {
    const int ch = get_group_id(0), c = get_sub_group_id(), lane = get_sub_group_local_id();
    global const uint* p = (global const uint*)fn + (size_t)c * HD + ch * 128;
    // one functional at a time: 128 values in SLM, then transposed
    local ushort t[4][48][128];
    for (int m = 0; m < 24; ++m) {
        const float8 v = as_float8(intel_sub_group_block_read8(p + (size_t)m * (HC * HD)));
        ushort8 hi, lo;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { hi[j] = f2bf(v[j]); lo[j] = f2bf(v[j] - bf2f(hi[j])); }
        intel_sub_group_block_write_us8((local ushort*)&t[c][m][0], hi);
        intel_sub_group_block_write_us8((local ushort*)&t[c][24 + m][0], lo);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    global uint* o = f + ((size_t)(ch * 4 + c) * 8) * 384;
    for (int st = 0; st < 8; ++st)
        for (int s = 0; s < 3; ++s)
            for (int d = 0; d < 8; ++d) {
                const int k = st * 16 + d * 2, m = s * 16 + lane;
                intel_sub_group_block_write(o + (size_t)st * 384 + s * 128 + d * 16, (uint)t[c][m][k] | ((uint)t[c][m][k + 1] << 16));
            }
}

// tp5_mix1 for prompt rows. Grid (NCH / 8, ceil(rows / 8)): a thread takes eight rows of one 128-column chunk.
WGS(128) SGA
kernel void tp5p_mix1(global const ushort* h, global const uint* f, global float* part, const int rows) {
    const int r0 = get_group_id(1) * 8, S = min(rows - r0, 8), ch = get_group_id(0) * 8 + get_sub_group_id(), lane = get_sub_group_local_id();
    h += (size_t)r0 * (HC * HD) + ch * 128; part += ((size_t)r0 * NCH + ch) * MIXS;
    f += (size_t)(ch * 32) * 384;
    float8 acc[3], sq = 0.0f;
    acc[0] = acc[1] = acc[2] = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int c = 0; c < HC; ++c) {
        ushort8 a[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const ushort8 x = r < S ? intel_sub_group_block_read_us8(h + (size_t)(r * HC + c) * HD) : (ushort8)0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { a[j][r] = x[j]; const float v = bf2f(x[j]); sq[r] = fma(v, v, sq[r]); }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int s = 0; s < 3; ++s)
                acc[s] = DPB(as_short8(a[j]), as_int8(intel_sub_group_block_read8(f + (size_t)(c * 8 + j) * 384 + s * 128)), acc[s]);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) if (r < S) {
        // lanes 0..15 of mixes 0..15; mixes 16..23 and |h|^2 in lanes 0..8 of the second half
        const float l1 = acc[1][r], l2 = acc[2][r];
        const float x1 = sub_group_shuffle_xor(l1, 8), x2 = sub_group_shuffle_xor(l2, 8), lo0 = lane < 8 ? x1 : x2, lo1 = x2;
        const float s2 = sub_group_reduce_add(sq[r]);
        const float2 o = (float2)(acc[0][r] + lo0, lane < 8 ? l1 + lo1 : lane == 8 ? s2 : 0.0f);
        intel_sub_group_block_write2((global uint*)(part + (size_t)r * NCH * MIXS), as_uint2(o));
    }
}

// ------------------------------------------------------------------------------------------------------------
// Attention of prompt rows. The visible compressed latents are first decoded to bf16 rows; within a block of 128 the values
// stand as in the window rows: slot d & 7, then d >> 3.
// ------------------------------------------------------------------------------------------------------------
// Grid (ceil(n / 16)): a latent a thread.
WGS(256) SGA
kernel void tp5p_kvdec(global const uint* kc, global const uchar* ks, const int n, global ushort* out) {
    const int id = get_group_id(0) * 16 + get_sub_group_id(), lane = get_sub_group_local_id();
    if (id >= n) return;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint w = intel_sub_group_block_read(kc + (size_t)id * 64 + j * 16);
        const float sc = e4m3_to_f(ks[(size_t)id * 32 + j * 8 + (lane >> 1)]) * 0x1p126f;
        ushort8 o;
        #pragma unroll
        for (int s = 0; s < 8; ++s) o[s] = (ushort)(as_uint(e2m1_at(w, s, sc)) >> 16);
        intel_sub_group_block_write_us8(out + (size_t)id * 512 + j * 128, o);
    }
}

// One row a group: 128 window rows and, with picks, up to 512 latents. Scores: a thread takes 8 window rows and 32 latents
// for all heads, 64 values at a time, so the queries are read once. Values: a thread takes 32 of the 512 for all heads.
// q[row][head 16][512] bf16; win[row - pos0 + 128][512]; out[row][head][512], ordered like the window rows.
#define AT_G 5                // groups of 8 rows a thread scores: window, then latents
WGS(256) SGA
kernel void tp5p_att(global const ushort* q, global const ushort* win, global const ushort* kvd, global const int* topk, const int pos0,
                     const int picks, global const float* sink, global const float* csr, global ushort* out) {
    const int r = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id(), pos = pos0 + r;
    local uint slm[40 * 128];             // the queries as pairs [strip 32][pair 8][head], later the weights [group 40][head][16] bf16
    local float ms[16][16];
    {
        global const ushort* qh = q + (size_t)r * 8192 + sg * 512;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const ushort8 v = intel_sub_group_block_read_us8(qh + j * 128);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const ushort hi = sub_group_shuffle_xor(v[i], 8);
                if (lane < 8) slm[((j * 8 + lane) * 8 + i) * 16 + sg] = (uint)v[i] | ((uint)hi << 16);
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // rows this thread scores
    global const ushort* row[AT_G * 8];
    int ok[AT_G * 8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n = sg * 8 + i;
        ok[i] = pos - 127 + n >= 0;
        row[i] = win + (size_t)(ok[i] ? r + 1 + n : r + 128) * 512;
    }
    int more = 0;
    if (picks) {
        const uint2 t = intel_sub_group_block_read2((global const uint*)topk + (size_t)r * 512 + sg * 32);
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int id = as_int(sub_group_broadcast(i < 16 ? t.s0 : t.s1, i & 15));
            ok[8 + i] = id >= 0;
            row[8 + i] = kvd + (size_t)max(id, 0) * 512;
        }
        more = ok[8];                     // picks are packed
    }
    float8 sc[AT_G];
    #pragma unroll
    for (int g = 0; g < AT_G; ++g) sc[g] = 0.0f;
#define AT_LD(G) ushort4 k##G[8]; _Pragma("unroll") for (int i = 0; i < 8; ++i) k##G[i] = intel_sub_group_block_read_us4(row[(G) * 8 + i] + h * 64);
#define AT_DP(G) sc[G] = DPB(as_short8((ushort8)(k##G[0][s], k##G[1][s], k##G[2][s], k##G[3][s], k##G[4][s], k##G[5][s], k##G[6][s], k##G[7][s])), b, sc[G]);
    if (more) {
        __attribute__((opencl_unroll_hint(1)))
        for (int h = 0; h < 8; ++h) {
            AT_LD(0) AT_LD(1) AT_LD(2) AT_LD(3) AT_LD(4)
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int8 b = as_int8(intel_sub_group_block_read8(slm + (h * 4 + s) * 128));
                AT_DP(0) AT_DP(1) AT_DP(2) AT_DP(3) AT_DP(4)
            }
        }
    } else {
        __attribute__((opencl_unroll_hint(1)))
        for (int h = 0; h < 8; ++h) {
            AT_LD(0)
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int8 b = as_int8(intel_sub_group_block_read8(slm + (h * 4 + s) * 128));
                AT_DP(0)
            }
        }
    }
    float mx = -1e30f;
    #pragma unroll
    for (int g = 0; g < AT_G; ++g)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sc[g][i] = (g == 0 || more) && ok[g * 8 + i] ? sc[g][i] * 0.04419417382415922f : -INFINITY;
            mx = fmax(mx, sc[g][i]);
        }
    intel_sub_group_block_write((local uint*)&ms[sg][0], as_uint(mx));
    barrier(CLK_LOCAL_MEM_FENCE);
    float m = -1e30f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) m = fmax(m, as_float(intel_sub_group_block_read((local const uint*)&ms[i][0])));
    barrier(CLK_LOCAL_MEM_FENCE);
    local ushort* ps = (local ushort*)slm;
    float sum = 0.0f;
    #pragma unroll
    for (int g = 0; g < AT_G; ++g) if (g == 0 || picks)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int n = g ? 128 + sg * 32 + (g - 1) * 8 + i : sg * 8 + i;
            const float p = exp(sc[g][i] - m);
            sum += p;
            ps[((n >> 4) * 16 + lane) * 16 + (n & 15)] = f2bf(p);
        }
    intel_sub_group_block_write((local uint*)&ms[sg][0], as_uint(sum));
    barrier(CLK_LOCAL_MEM_FENCE);
    float den = exp(as_float(intel_sub_group_block_read((global const uint*)sink)) - m);
    #pragma unroll
    for (int i = 0; i < 16; ++i) den += as_float(intel_sub_group_block_read((local const uint*)&ms[i][0]));
    // values: strips 2 sp, 2 sp + 1 of block j
    const int j = sg >> 2, sp = sg & 3, at = j * 128 + sp * 32;
    float8 acc[2][2];
    acc[0][0] = acc[0][1] = acc[1][0] = acc[1][1] = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int g = 0; g < (picks ? 40 : 8); ++g) {
        ushort2 v[16];
        if (g < 8) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int n = g * 16 + i;
                v[i] = intel_sub_group_block_read_us2(win + (size_t)(pos - 127 + n >= 0 ? r + 1 + n : r + 128) * 512 + at);
            }
        } else {
            const int t = as_int(intel_sub_group_block_read((global const uint*)topk + (size_t)r * 512 + (g - 8) * 16));
            if (sub_group_broadcast(t, 0) < 0) break;
            #pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = intel_sub_group_block_read_us2(kvd + (size_t)max(sub_group_broadcast(t, i), 0) * 512 + at);
        }
        int8 b0, b1;
        #pragma unroll
        for (int d = 0; d < 8; ++d) { b0[d] = as_int((ushort2)(v[2 * d].s0, v[2 * d + 1].s0)); b1[d] = as_int((ushort2)(v[2 * d].s1, v[2 * d + 1].s1)); }
        #pragma unroll
        for (int hg = 0; hg < 2; ++hg) {
            const short8 a = as_short8(intel_sub_group_block_read_us8(ps + (g * 2 + hg) * 128));
            acc[hg][0] = DPB(a, b0, acc[hg][0]);
            acc[hg][1] = DPB(a, b1, acc[hg][1]);
        }
    }
    float c = 1.0f, sn = 0.0f;
    if (j == 3 && lane >= 8) { const float2 cs = vload2((lane - 8) * 4 + sp, csr + (size_t)r * 64); c = cs.s0; sn = cs.s1; }
    #pragma unroll
    for (int h = 0; h < 16; ++h) {
        const float d = 1.0f / sub_group_broadcast(den, h);
        float x = bfr(acc[h >> 3][0][h & 7] * d), y = bfr(acc[h >> 3][1][h & 7] * d);
        if (j == 3) { const float u = x; if (lane >= 8) { x = bfr(x * c + y * sn); y = bfr(y * c - u * sn); } }
        intel_sub_group_block_write_us2(out + (size_t)r * 8192 + h * 512 + at, (ushort2)(f2bf(x), f2bf(y)));
    }
}
