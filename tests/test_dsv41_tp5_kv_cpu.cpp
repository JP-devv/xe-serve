// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// The five-card DeepSeek-V4.1 engine keeps the compressed key/value latents as the model defines them: 4-bit E2M1 codes with one
// E4M3 scale per 16 values. This proves, for every code and every scale, that nothing is lost against a wider cache: an 8-bit
// integer key under the same scale decodes to the same number, and so does the bf16 value the attention kernel works with.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

static float as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static uint32_t as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// kernels/dsv41_tp5_util.clh: e2m1_at, f_to_e2m1, bfr
static float e2m1_at(uint32_t w, int s, float sc126) {
    const uint32_t t = w >> (4 * s);
    return as_float(((t & 7u) << 22) | ((t & 8u) << 28)) * sc126;
}
static uint32_t f_to_e2m1(float v) {
    const float a = std::fabs(v);
    uint32_t m = a > 0.25f ? 1u : 0u;
    m = a >= 0.75f ? 2u : m; m = a > 1.25f ? 3u : m; m = a >= 1.75f ? 4u : m;
    m = a > 2.5f ? 5u : m; m = a >= 3.5f ? 6u : m; m = a > 5.0f ? 7u : m;
    return m | ((as_uint(v) >> 31) << 3);
}
static float bf16_round_trip(float f) {
    uint32_t u = as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return as_float(u & 0xFFFF0000u);
}
static float e4m3(uint32_t c) {      // OCP FP8: bias 7, no infinities, 0x7F is NaN
    const int e = (int)(c >> 3) & 15, m = (int)(c & 7);
    return e ? std::ldexp(1.0f + (float)m / 8.0f, e - 7) : std::ldexp((float)m / 8.0f, -6);
}

int main() {
    const float value[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};      // E2M1
    int bad = 0, seen = 0;
    for (uint32_t sc = 1; sc <= 71; ++sc) {      // tp5_latent caps the scale at 3.75
        const float s = e4m3(sc);
        for (uint32_t code = 0; code < 16; ++code) {
            const float want = (code & 8 ? -1.0f : 1.0f) * value[code & 7] * s;
            const float got = e2m1_at(code << 12, 3, std::ldexp(s, 126));
            const int8_t key8 = (int8_t)((code & 8 ? -2.0f : 2.0f) * value[code & 7]);      // -12 .. 12, in halves of the scale
            bad += got != want;
            bad += (float)key8 * (0.5f * s) != got;
            bad += bf16_round_trip(got) != got;
            bad += (code & 7) && f_to_e2m1(got / s) != code;                                  // quantising again changes nothing
            ++seen;
        }
    }
    std::printf("dsv41 tp5 KV: %d codes and scales, %d differences\n", seen, bad);
    return bad ? 1 : 0;
}
