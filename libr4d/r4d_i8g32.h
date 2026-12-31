// r4d_i8g32.h -- INT8 symmetric per-32 wire format for the two-rank one-shot
// all-reduce (W27-1, gate RADIANCE_TP2_AR_INT8=1, wire == 8).
//
// Host + device, no HIP dependency. Codes plane and scale plane are separate
// planes (mirrors the fused kernel's q/s operands), both 16B-aligned:
//   [0, codes_plane)                      int8 codes, row-major, pitch q_ld (>= n)
//   [codes_plane, codes_plane+scales)     fp16 scales, row-major, pitch s_ld (>= n/32)
// scale = amax(|v|) / 127; amax == 0 => scale 1.0, all codes 0. Codes in
// [-127, 127] (never -128). Reduction dequantises both ranks in f32, sums in
// f32, rounds once to BF16.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#ifndef __HIPCC__
#define __host__
#define __device__
#endif

namespace r4d_i8g32 {
constexpr int kGroup = 32;
constexpr int kMaxCode = 127;

struct Layout { size_t codes_plane, scales_plane, total_bytes, total_16; };

__host__ __device__ inline Layout layout(int64_t M, int64_t n, int64_t q_ld, int64_t s_ld) {
  const int64_t cp = ((M * q_ld) + 15) & ~int64_t(15);
  const int64_t sp = ((M * s_ld * 2) + 15) & ~int64_t(15);
  return { (size_t)cp, (size_t)sp, (size_t)(cp + sp), (size_t)((cp + sp) / 16) };
}
__host__ __device__ inline size_t code_off(int64_t row, int64_t col, int64_t q_ld) {
  return (size_t)(row * q_ld + col);
}
__host__ __device__ inline size_t scale_off(int64_t row, int64_t grp, int64_t s_ld,
                                            size_t codes_plane) {
  return codes_plane + (size_t)(row * s_ld + grp) * 2;
}

// fp16 <-> f32 (round-to-nearest-even; used on host and device alike).
__host__ __device__ inline uint32_t f32_bits(float f) {
  uint32_t u; std::memcpy(&u, &f, 4); return u;
}
__host__ __device__ inline float bits_f32(uint32_t u) {
  float f; std::memcpy(&f, &u, 4); return f;
}
__host__ __device__ inline uint16_t f32_to_f16_bits(float f) {
  const uint32_t u = f32_bits(f);
  const uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = (int32_t)((u >> 23) & 0xff) - 112;
  const uint32_t mant = u & 0x7fffffu;
  if (((u >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));
  if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    uint32_t m = mant | 0x800000u;
    const int shift = 14 - exp;
    uint32_t half = (m >> shift) & 1u, sticky = (m & ((1u << shift) - 1u)) != 0;
    uint32_t r = m >> shift;
    if (half && (sticky || (r & 1u))) ++r;
    return (uint16_t)(sign | r);
  }
  uint32_t m = mant >> 13;
  const bool half = (mant >> 12) & 1u, sticky = (mant & 0xfffu) != 0;
  if (half && (sticky || (m & 1u))) ++m;
  if (m == 0x400u) { m = 0; ++exp; if (exp >= 31) return (uint16_t)(sign | 0x7c00u); }
  return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}
__host__ __device__ inline float f16_bits_to_f32(uint16_t h) {
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t mant = h & 0x3ffu;
  if (exp == 0x1f) return bits_f32(sign | 0xffu << 23 | (mant ? 0x400000u : 0u));
  if (exp == 0) {
    if (!mant) return bits_f32(sign);
    int e = -14; uint32_t m = mant;
    while (!(m & 0x400u)) { m <<= 1; --e; }
    return bits_f32(sign | (uint32_t)(e + 127) << 23 | ((m & 0x3ffu) << 13));
  }
  return bits_f32(sign | (exp + 112u) << 23 | (mant << 13));
}

// Quantise one group of 32 f32 values -> 32 int8 codes + one fp16 scale.
// Returns the fp16 scale bits. amax == 0 => scale 1.0, codes all 0.
__host__ __device__ inline uint16_t pack_group(const float* v, int8_t* q) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < kGroup; ++i) amax = fmaxf(amax, fabsf(v[i]));
  const float scale = amax > 0.f ? amax / (float)kMaxCode : 1.0f;
#pragma unroll
  for (int i = 0; i < kGroup; ++i) {
    float r = v[i] / scale;
    r = fminf(127.f, fmaxf(-127.f, r));
    q[i] = (int8_t)rintf(r);  // round-to-nearest-even
  }
  return f32_to_f16_bits(scale);
}
__host__ __device__ inline float unpack_elem(int8_t code, uint16_t scale_bits) {
  return (float)code * f16_bits_to_f32(scale_bits);
}

// Layer guard (host-side; env read once, cached). First 2 + last 2 layers
// stay BF16; n_layers < 5 => never quantise.
inline bool tp2_ar_int8_env() {
  static int v = -1;
  if (v < 0) {
    const char* e = std::getenv("RADIANCE_TP2_AR_INT8");
    v = (e && !std::strcmp(e, "1")) ? 1 : 0;
  }
  return v == 1;
}
__host__ __device__ inline bool tp2_ar_int8_layer(int layer, int n_layers) {
  return n_layers >= 5 && layer >= 2 && layer < n_layers - 2;
}
// W28 decode-only gate: the INT8 wire is an auto-upgrade for decode-sized
// steps only. M > 256 (large prefill) stays on the exact wire 0, so enabling
// RADIANCE_TP2_AR_INT8 has zero prefill regression. Explicit wire == 8
// callers are gated by the same bound in their host launchers.
constexpr int kTp2ArInt8MaxM = 256;
__host__ __device__ inline bool tp2_ar_int8_m_ok(int64_t M) { return M >= 1 && M <= kTp2ArInt8MaxM; }
}  // namespace r4d_i8g32