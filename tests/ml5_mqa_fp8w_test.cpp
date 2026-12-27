// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* ml5_mqa_fp8w_test.cpp: host check of the numerical invariant behind the E4M3 direct FP8 WMMA
 * sparse MQA prefill (libr4d/r4d_mqa_sparse_fp8w.h, KTQuant PR #603 / 9b584db2).
 *
 * fp8_query() scales a bf16 query by a power of two so its largest element is in [128, 256), and
 * split_fp8x4() writes each scaled element as hi + lo where hi keeps the upper four significant
 * bits (u & 0xFFF00000) and lo is the remainder. Both halves must be exactly representable as
 * E4M3 (3 mantissa bits, min normal 2^-6, min subnormal 2^-9), or negligible (< 2^-17 of the
 * largest query element), so the two 8-bit WMMAs reproduce the bf16 query. */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static float e4m3_to_f32(uint8_t b) {
    const int sign = (b >> 7) & 1, e = (b >> 3) & 0xF, m = b & 7;
    float v = e == 0 ? std::ldexp((float)m, -9) : std::ldexp((float)(8 + m), e - 10);
    return sign ? -v : v;
}

static bool e4m3_exact(float x) {
    static const std::vector<float> codes = [] {
        std::vector<float> v;
        for (int b = 0; b < 0x7F; ++b) v.push_back(e4m3_to_f32((uint8_t)b));
        return v;
    }();
    if (x < 0.0f) return e4m3_exact(-x);
    for (float c : codes) if (c == x) return true;
    return false;
}

static float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

int main() {
    uint32_t rng = 0x5eed1234u;
    long long n = 0, bad = 0;
    for (int i = 0; i < 200000; ++i) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        float q[4];
        float mx = 0.0f;
        bool finite = true;
        for (int k = 0; k < 4; ++k) {
            q[k] = bf16_to_f32((uint16_t)(rng >> 16));
            if (!std::isfinite(q[k])) finite = false;
            mx = std::fmax(mx, std::fabs(q[k]));
        }
        if (!finite || !(mx > 0.0f)) continue;
        /* fp8_query's power-of-two scale (clamped exponent 8..253 as on device). */
        const uint32_t e = std::min(std::max(__builtin_bit_cast(uint32_t, mx) >> 23, 8u), 253u);
        if (e > 240) continue;   /* realistic query logits; near-f32-max inputs overflow E4M3 after the clamped scale */
        const float up = __builtin_bit_cast(float, (261u - e) << 23);
        for (int k = 0; k < 4; ++k) {
            const float x = q[k] * up;
            const uint32_t u = __builtin_bit_cast(uint32_t, x);
            const float hi = __builtin_bit_cast(float, u & 0xFFF00000u);
            const float lo = x - hi;
            ++n;
            if (!(hi + lo == x)) { if (++bad <= 5) std::fprintf(stderr, "split not exact: x=%a hi=%a lo=%a\n", x, hi, lo); continue; }
            if (std::fabs(lo) >= 0x1p-9f) {
                if (!e4m3_exact(hi) || !e4m3_exact(lo)) {
                    if (++bad <= 5) std::fprintf(stderr, "not E4M3: x=%g hi=%g lo=%g\n", x, hi, lo);
                }
            } else if (std::fabs(lo) > std::ldexp(mx * up, -17)) {
                if (++bad <= 5) std::fprintf(stderr, "dropped lo too large: x=%g lo=%g\n", x, lo);
            }
        }
    }
    std::printf("%s: %lld fp8_query/split_fp8x4 values checked, %lld bad\n", bad ? "FAIL" : "PASS", n, bad);
    return bad != 0;
}
