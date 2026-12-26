// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// DeepSeek-V4.1-Flash on five cards: prompt kernels (256-GRF). Every weight tile is decoded once for up to 32 rows.
//
// Activations are staged rotated (x * suh, H128) in blocks of 8 rows, in DPAS order:
//   A[row / 8][K block][pair 4][half 2][row & 7][16 dims] fp16, dims = block * 128 + pair * 32 + half * 16 + lane
// and asum[row][K slice] holds the sum of a row's rotated values over one K slice (the mul1 affine needs it).
#include "dsv41_tp5_util.clh"

#define MT 4                  // 8-row blocks per weight decode
#define MR (MT * 8)

#define STEPM(P, B0, B1) { \
    _Pragma("unroll") \
    for (int t = 0; t < MT; ++t) if (t < nt8) { \
        const ushort16 v = intel_sub_group_block_read_us16((global const ushort*)A + (size_t)t * stride + (blk) * 1024 + (P) * 256); \
        acc[t] = DP(as_short8(v.lo), B0, acc[t]); \
        acc[t] = DP(as_short8(v.hi), B1, acc[t]); \
    } }
#define DECM(BITS, RPB, BM, TF) \
    case BITS: { \
        const int tot = nb * (RPB); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int blk = b0; blk < b1; ++blk) { BM(W, tot, blk, TF, STEPM); } } break;

// acc[t][r] = rows [8 t + r] . one 16-column strip of the tile W, over K blocks [b0, b1) of nb. stride: halves between
// 8-row blocks of A.
inline void decm_all(global const uint* W, global const half* A, const size_t stride, const int nt8, const int bits, const int b0,
                     const int b1, const int nb, const int n0, const int ch, float8* acc) {
    const int N = 128;
    switch (bits) {
        DECM(3, 6, EXL3_BLK_STEP_b3, exl3_tile_f16_raw_from_v4)
        DECM(4, 8, EXL3_BLK_STEP_b4, exl3_tile_f16_raw_from_v4)
        DECM(5, 10, EXL3_BLK_STEP_b5, exl3_tile_f16_raw_from_v4)
        DECM(6, 12, EXL3_BLK_STEP_b6, exl3_tile_f16_raw_from_v4)
        DECM(7, 14, EXL3_BLK_STEP_b7, exl3_tile_f16_raw_from_v4)
        DECM(8, 16, EXL3_BLK_STEP_b8, exl3_tile_f16_raw_from_v4)
        DECM(10, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_raw_from_v4)
        DECM(12, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_raw)
        default: break;
    }
}
inline void decm_lin(global const uint* W, global const half* A, const size_t stride, const int nt8, const int bits, const int b0,
                     const int b1, const int nb, const int n0, const int ch, float8* acc) {
    const int N = 128;
    switch (bits) {
        DECM(8, 16, EXL3_BLK_STEP_b8, exl3_tile_f16_raw_from_v4)
        DECM(10, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_raw_from_v4)
        DECM(12, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_raw)
        default: break;
    }
}
// one row's block of 128 rotated values into the staged layout
inline void put_rot(global half* A8, const int row, const float* v) {      // A8: the row's 8-row block at this K block
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        intel_sub_group_block_write_us((global ushort*)A8 + (j >> 1) * 256 + (j & 1) * 128 + (row & 7) * 16, as_ushort(tohalf(v[j])));
}

// ------------------------------------------------------------------------------------------------------------
// Experts. chunk[c]: expert, rows m <= 32, first pair p0 (a multiple of 8). pair[p]: row (-1: padding), expert; pw[p].
// ------------------------------------------------------------------------------------------------------------
typedef struct { int e, m, p0, pad; } Chunk;

// The gate and up inputs of pair p. Grid (4 = up * 2 + K half, pairs), local 20 sub-groups.
WGS(320) SGA
kernel void tp5p_rot(global const ushort* xa, global const float* x2, global const ushort* nw, global const int2* pair,
                     const int p_first, global const Exp* tab, global half* A, global float* asum, const float eps) {
    const int p = get_group_id(1), g = get_group_id(0), up = g >> 1, lane = get_sub_group_local_id();
    const int blk = (g & 1) * 20 + get_sub_group_id();
    const int2 pe = pair[p_first + p];
    if (pe.x < 0) return;
    const float ri = row_rinv(x2, pe.x, eps);
    const ushort8 x = intel_sub_group_block_read_us8(xa + (size_t)pe.x * HD + blk * 128);
    const ushort8 w = intel_sub_group_block_read_us8(nw + blk * 128);
    const float8 s = convert_float8(as_half8(intel_sub_group_block_read_us8((global const ushort*)tab[pe.y].vec + up * HD + blk * 128)));
    float v[8], q = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = bfr(bf2f(w[j]) * (bf2f(x[j]) * ri)) * s[j]; fwht16v(&v[j], lane); }
    fwht8s(v);
    #pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = convert_float(tohalf(v[j])); q += v[j]; }
    put_rot(A + ((size_t)(p >> 3) * 2 + up) * (8 * HD) + blk * 1024, p, v);
    q = work_group_reduce_add(q);
    if (get_local_id(0) == 0) asum[p * 4 + g] = q;
}

// Gate and up of (tile, chunk), SwiGLU, and the staged input of the down projection:
// Act[p / 8][tile][pair][half][p & 7][16], act_sum[p][tile]. Grid (4, chunks).
WGS(512) SGA
kernel void tp5p_gu(global const Chunk* chunk, const int c_first, const int p_first, global const Exp* tab, global const half* A,
                    global const float* asum, global half* Act, global float* act_sum) {
    const Chunk ck = chunk[c_first + get_group_id(1)];
    const int tile = get_group_id(0), p0 = ck.p0 - p_first, m = ck.m;
    global const Exp* x = tab + ck.e;
    const int nt = x->nt, bits = x->b13;
    if (tile >= nt) return;
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), ch = lane >> 3, up = sg >> 4, ks = (sg >> 3) & 1, ns = sg & 7, n0 = ns * 16;
    const int nt8 = (m + 7) >> 3;
    local float part[2][2][MR][8][16];
    {
        float8 acc[MT];
        #pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.0f;
        global const uint* W = (global const uint*)x->w13 + (size_t)(tile * 2 + up) * (size_t)(NCH * 2 * bits * 128);
        decm_all(W, A + ((size_t)(p0 >> 3) * 2 + up) * (8 * HD), 16 * HD, nt8, bits, ks * 20, ks * 20 + 20, NCH, n0, ch, acc);
        for (int r = 0; r < m; ++r) {
            float v = fma(acc[r >> 3][r & 7], EXL3_C_MUL1_F32, asum[(p0 + r) * 4 + up * 2 + ks] * EXL3_D_MUL1_F32);
            fwht16v(&v, lane);
            intel_sub_group_block_write((local uint*)&part[up][ks][r][ns][0], as_uint(v));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg >= m) return;
    float s[2][8];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        const float8 t = as_float8(intel_sub_group_block_read8((local const uint*)&part[q][0][sg][0][0])) +
                         as_float8(intel_sub_group_block_read8((local const uint*)&part[q][1][sg][0][0]));
        #pragma unroll
        for (int j = 0; j < 8; ++j) s[q][j] = t[j];
        fwht8s(s[q]);
    }
    global const ushort* v5 = (global const ushort*)x->vec + 3 * HD + tile * 128;
    const float8 h1 = convert_float8(as_half8(intel_sub_group_block_read_us8(v5)));
    const float8 h3 = convert_float8(as_half8(intel_sub_group_block_read_us8(v5 + nt * 128)));
    const float8 h2 = convert_float8(as_half8(intel_sub_group_block_read_us8(v5 + nt * 256)));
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

// Down projection of (out tile, chunk), weighted: y[p][H] fp16. Grid (40, chunks).
WGS(128) SGA
kernel void tp5p_down(global const Chunk* chunk, const int c_first, const int p_first, global const float* pw, global const Exp* tab,
                      global const half* Act, global const float* act_sum, global half* y) {
    const Chunk ck = chunk[c_first + get_group_id(1)];
    const int tile = get_group_id(0), p0 = ck.p0 - p_first, m = ck.m;
    global const Exp* x = tab + ck.e;
    const int nt = x->nt, bits = x->b2;
    const int ns = get_sub_group_id(), lane = get_sub_group_local_id(), ch = lane >> 3, n0 = ns * 16, nt8 = (m + 7) >> 3;
    local float part[MR][8][16];
    {
        float8 acc[MT];
        #pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.0f;
        global const uint* W = (global const uint*)x->w2 + (size_t)tile * (size_t)(nt * 2 * bits * 128);
        decm_all(W, Act + (size_t)(p0 >> 3) * 4096, 4096, nt8, bits, 0, nt, nt, n0, ch, acc);
        for (int r = 0; r < m; ++r) {
            global const float* q = act_sum + (p0 + r) * 4;
            const float as = q[0] + q[1] + q[2] + (nt > 3 ? q[3] : 0.0f);
            float v = fma(acc[r >> 3][r & 7], EXL3_C_MUL1_F32, as * EXL3_D_MUL1_F32);
            fwht16v(&v, lane);
            intel_sub_group_block_write((local uint*)&part[r][ns][0], as_uint(v));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float8 sv = convert_float8(as_half8(intel_sub_group_block_read_us8((global const ushort*)x->vec + 2 * HD + tile * 128)));
    for (int r = ns; r < m; r += 8) {
        const float8 t = as_float8(intel_sub_group_block_read8((local const uint*)&part[r][0][0]));
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = t[j];
        fwht8s(v);
        const float w = pw[ck.p0 + r];
        ushort8 o;
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = as_ushort(tohalf(v[j] * sv[j] * w));
        intel_sub_group_block_write_us8((global ushort*)y + (size_t)(p0 + r) * HD + tile * 128, o);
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
// 3: bf16 rows normalised over their K = kbs * 128 values (ksl == 1). Grid (ksl, rows), local kbs sub-groups.
SGA kernel void tp5p_rotin(global const ushort* in, const int in_stride, const int mode, global const float* x2, global const ushort* nw,
                           global const half* suh, const int kbs, const int nb, global half* A, global float* asum, const float eps) {
    const int r = get_group_id(1), ks = get_group_id(0), blk = ks * kbs + get_sub_group_id(), lane = get_sub_group_local_id();
    const ushort8 x = intel_sub_group_block_read_us8(in + (size_t)r * in_stride + blk * 128);
    float v[8], q = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = bf2f(x[j]);
    if (mode != 2) {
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

// post 0: bf16 rows out[r][stride]   1: attention queries (RoPE, DPAS layout of tp5p_attn)   2: index queries (RoPE, fp4)
//      3: fp32 rows. Grid (tiles, ceil(rows / 32)), local ksl * 8 sub-groups.
SGA kernel void tp5p_gemm(global const uint* w, const int tile_words, const int bits, global const half* svh, global const half* A,
                          global const float* asum, const int kbs, const int nb, const int rows, const int post, global const float* cs,
                          const int stride, global void* out) {
    const int tile = get_group_id(0), r0 = get_group_id(1) * MR, m = min(rows - r0, MR), nt8 = (m + 7) >> 3;
    const int sg = get_sub_group_id(), nsg = get_num_sub_groups(), lane = get_sub_group_local_id(), ch = lane >> 3, ks = sg >> 3, ns = sg & 7, n0 = ns * 16;
    const int ksl = nsg >> 3;
    local float part[4][MR][8][16];
    {
        float8 acc[MT];
        #pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.0f;
        decm_lin(w + (size_t)tile * tile_words, A + (size_t)(r0 >> 3) * (size_t)(nb * 1024), (size_t)nb * 1024, nt8, bits, ks * kbs, ks * kbs + kbs, nb, n0, ch, acc);
        for (int r = 0; r < m; ++r) {
            float v = fma(acc[r >> 3][r & 7], EXL3_C_MUL1_F32, asum[(r0 + r) * 4 + ks] * EXL3_D_MUL1_F32);
            fwht16v(&v, lane);
            intel_sub_group_block_write((local uint*)&part[ks][r][ns][0], as_uint(v));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float8 sv = convert_float8(as_half8(intel_sub_group_block_read_us8((global const ushort*)svh + tile * 128)));
    for (int r = sg; r < m; r += nsg) {
        float8 t = as_float8(intel_sub_group_block_read8((local const uint*)&part[0][r][0][0]));
        for (int k = 1; k < ksl; ++k) t += as_float8(intel_sub_group_block_read8((local const uint*)&part[k][r][0][0]));
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = t[j];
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
        if (post == 0) {
            ushort8 o;
            #pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = f2bf(v[j]);
            intel_sub_group_block_write_us8((global ushort*)out + (size_t)row * stride + tile * 128, o);
            continue;
        }
        if (post == 2 || (tile & 3) == 3) {
            global const uint* c = (global const uint*)cs + (size_t)row * 64;     // (cos, sin) of 32 pairs: 4 strips of 8 pairs
            const float4 a = as_float4(intel_sub_group_block_read4(c));           // element j: words 16 j + lane
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                // lanes 2 p, 2 p + 1 of strip j hold pair p: cos in word 2 p, sin in word 2 p + 1
                const float cv = sub_group_shuffle(a[j], lane & ~1), sn = sub_group_shuffle(a[j], lane | 1);
                v[4 + j] = bfr(rope_lane(v[4 + j], lane, cv, sn));
            }
        }
        if (post == 2) {
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const float amax = fmax(sub_group_reduce_max(fmax(fabs(v[j]), fabs(v[j + 1]))), 6.0f * 0x1p-126f);
                const float sc = pow2_ceil(amax * (1.0f / 6.0f));
                v[j] = e2m1_at(f_to_e2m1(clamp(v[j] / sc, -6.0f, 6.0f)), 0, 0x1p126f) * sc;
                v[j + 1] = e2m1_at(f_to_e2m1(clamp(v[j + 1] / sc, -6.0f, 6.0f)), 0, 0x1p126f) * sc;
            }
        }
        // column d = 16 j + lane: slot d & 7, dim-in-slot d >> 3 = 2 j + (lane >> 3)
        const int ds = lane & 7, hf = lane >> 3;
        const int slot = post == 1 ? (tile & 3) * 8 + ds : (tile >> 4) * 8 + ds, h = post == 1 ? tile >> 2 : tile & 15;
        global ushort* o = (global ushort*)out + (size_t)row * stride + (slot * 128 + h) * 2 + hf;
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j * 32] = f2bf(v[j]);
    }
}
