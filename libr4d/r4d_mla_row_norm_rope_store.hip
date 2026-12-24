#pragma once
// r4d_mla_row_norm_rope_store.hip -- Fused MLA latent RMSNorm + key GPT-J/IMRoPE RoPE + paged
// KV store (bf16 row or WHT128-rotated i8 row) in one 1D-grid, r4dchain-enabled launch.
//
// Operands (matching hyv4flash_attn.h and hyv4flash_dfly.h):
//   [0] row   : [M, latent + rope_dim] bf16 (in-place IO; stride[1] == 1, stride[0] >= latent+rope)
//   [1] gain  : [latent] f32 or bf16 weight (contiguous)
//   [2] pos   : [M] or [C, M] i32/u32 positions (stride[last] == 1)
//   [3] slot  : [M] i32/u32 slot_mapping (contiguous; negative or out-of-range skips cache write)
//   [4] cache : [n_blocks, 1, block_size, row_elems] bf16 (L+R) or i8 (L + 4*(L/128) + 2*R)
//
// Math is byte-identical to rmsnorm(row[0:L], gain, eps) + rope(row[L:L+R], pos, mode=gptj|imrope_gptj)
// + kv_store (bf16 or WHT128-rotated i8 latent row via r4d_row_i8::quant_row<256>).
#include <hip/hip_runtime.h>
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_rope.h"
#include "r4d_row_i8.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr uint32_t kMlaRowThreads = 256u;
constexpr uint32_t kMlaRowWaves   = kMlaRowThreads / 32u;

struct MlaRowMeta {
    uint32_t M;
    uint32_t L, R;
    uint32_t row_ld;
    uint32_t block_size;
    uint32_t n_blocks;
    uint32_t row_elems;   // L + R for bf16, r4d_row_i8::row_bytes(L, R) for i8
    float eps;
    float theta;
    float rscale;
    int mode;             // 1 = gptj, 3 = imrope_gptj
    int s0, s1, s2, n_sec;
    uint32_t plane;
    RadYarn yarn;
    RadLlama3 l3;
};

template <bool WF32, bool KV_I8, class CH>
__global__ __launch_bounds__(kMlaRowThreads) void mla_row_norm_rope_store_kernel(
    uint16_t* __restrict__ rows, const void* __restrict__ gain,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ slot,
    void* __restrict__ kv, MlaRowMeta m) {
    if constexpr (CH::on) r4d_chain_wait();

    __shared__ float s_sum[kMlaRowWaves];
    __shared__ int32_t s_slot;
    __shared__ uint16_t s_lat[KV_I8 ? 1024 : 1];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t tok  = blockIdx.x;

    if (tok < m.M) {
    uint16_t* __restrict__ xr = rows + (size_t)tok * m.row_ld;

    if (tid == 0u) s_slot = slot[tok];

    // 1. RMSNorm sum-of-squares over row[0 : L) matching r4d_lanes_sumsq / rmsnorm_kernel order.
    float ss = r4d_lanes_sumsq(xr, m.L, [](uint16_t h) { return bf16_to_f32(h); });
    ss = r4d_wave_sum(ss);
    if (lane == 0u) s_sum[wave] = ss;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kMlaRowWaves; ++w) total += s_sum[w];
    const float inv_rms = rsqrtf(total / (float)m.L + m.eps);

    const int32_t sl = s_slot;
    const bool valid_slot = sl >= 0 && (uint32_t)sl / m.block_size < m.n_blocks;
    const size_t kv_off = valid_slot
        ? ((size_t)((uint32_t)sl / m.block_size) * m.block_size +
           (uint32_t)sl % m.block_size) * m.row_elems
        : 0u;
    uint16_t* __restrict__ dst_bf16 =
        (!KV_I8 && valid_slot) ? (uint16_t*)kv + kv_off : nullptr;
    uint8_t* __restrict__ dst_i8 =
        (KV_I8 && valid_slot) ? (uint8_t*)kv + kv_off : nullptr;

    // 2. Apply RMSNorm in place on [0, L), mirroring into bf16 cache or LDS staging for i8.
    for (uint32_t i = tid; i < m.L; i += kMlaRowThreads) {
        const float g = WF32 ? ((const float*)gain)[i]
                             : bf16_to_f32(((const uint16_t*)gain)[i]);
        const uint16_t hb = f32_to_bf16(bf16_to_f32(xr[i]) * inv_rms * g);
        xr[i] = hb;
        if constexpr (!KV_I8) {
            if (dst_bf16) dst_bf16[i] = hb;
        } else {
            if (m.L <= 1024u) s_lat[i] = hb;
        }
    }

    // 3. Apply GPT-J / IMRoPE rotary in place on [L, L + R), mirroring into bf16/i8 cache.
    const uint32_t half = m.R >> 1;
    const int sec[3] = { m.s0, m.s1, m.s2 };
    uint16_t* __restrict__ kp = xr + m.L;
    uint16_t* __restrict__ dst_rope =
        dst_i8 ? (uint16_t*)(dst_i8 + r4d_row_i8::rope_offset(m.L))
               : (dst_bf16 ? dst_bf16 + m.L : nullptr);
    for (uint32_t i = tid; i < half; i += kMlaRowThreads) {
        float c = 1.0f, s = 0.0f;
        rope_turn(pos, tok, i, (int)m.R, half, m.theta, m.rscale, m.mode, sec, m.n_sec, m.plane,
                  m.yarn, m.l3, &c, &s);
        const uint32_t i0 = 2u * i;
        const uint32_t i1 = 2u * i + 1u;
        const float x0 = bf16_to_f32(kp[i0]);
        const float x1 = bf16_to_f32(kp[i1]);
        const uint16_t y0 = f32_to_bf16(x0 * c - x1 * s);
        const uint16_t y1 = f32_to_bf16(x0 * s + x1 * c);
        kp[i0] = y0;
        kp[i1] = y1;
        if (dst_rope) {
            dst_rope[i0] = y0;
            dst_rope[i1] = y1;
        }
    }

    // 4. For WHT128-rotated int8 cache, rotate and quantise the normed latent row.
    // Every thread enters quant_row when dst_i8 is non-null (block-uniform via s_slot).
    if constexpr (KV_I8) {
        if (m.L > 1024u) __threadfence_block();
        __syncthreads();
        if (dst_i8) {
            const uint16_t* src_lat = m.L <= 1024u ? s_lat : xr;
            r4d_row_i8::quant_row<kMlaRowThreads>(
                src_lat, dst_i8 + r4d_row_i8::codes_offset(),
                (float*)(dst_i8 + r4d_row_i8::scales_offset(m.L)), m.L);
        }
    }
    }  // tok < m.M

    if constexpr (CH::on) r4d_chain_done();
}

}  // namespace

extern "C" int r4d_rad_mla_row_norm_rope_store(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const RadTensor* row  = r4d_opt(a, 0);
    const RadTensor* gain = r4d_opt(a, 1);
    const RadTensor* pos  = r4d_opt(a, 2);
    const RadTensor* slot = r4d_opt(a, 3);
    const RadTensor* kv   = r4d_opt(a, 4);
    if (!row || !gain || !pos || !slot || !kv) return R4D_NO(RAD_E_INVAL);

    if (row->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (gain->dtype != RAD_F32 && gain->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (pos->dtype != RAD_I32 && pos->dtype != RAD_U32) return R4D_NO(RAD_E_DTYPE);
    if (slot->dtype != RAD_I32 && slot->dtype != RAD_U32) return R4D_NO(RAD_E_DTYPE);
    if (kv->dtype != RAD_BF16 && kv->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);

    const char* kv_dt = r4d_gets(a, "kv_dtype");
    const bool kv_i8 = kv->dtype == RAD_I8;
    if (kv_dt && *kv_dt) {
        if (kv_i8 && std::strcmp(kv_dt, "i8") != 0) return R4D_NO(RAD_E_DTYPE);
        if (!kv_i8 && std::strcmp(kv_dt, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);
    }

    const long long L  = r4d_geti_or(a, "latent", 0);
    const long long R  = r4d_geti_or(a, "rope_dim", 0);
    const long long bs = r4d_geti_or(a, "block_size", 0);
    if (L <= 0 || R <= 0 || (R & 1) || bs <= 0) return R4D_NO(RAD_E_SHAPE);
    if (kv_i8 && (L % r4d_row_i8::kBlock != 0)) return R4D_NO(RAD_E_SHAPE);

    if (row->rank != 2 || row->shape[0] < 1 || row->shape[0] > 65535 ||
        row->shape[1] != L + R || row->stride[1] != 1 || row->stride[0] < L + R)
        return R4D_NO(RAD_E_SHAPE);
    const long long M = row->shape[0];
    if (gain->rank != 1 || gain->shape[0] != L || gain->stride[0] != 1)
        return R4D_NO(RAD_E_SHAPE);
    if (slot->rank != 1 || slot->shape[0] < M || slot->stride[0] != 1)
        return R4D_NO(RAD_E_STRIDE);

    if (pos->rank != 1 && pos->rank != 2) return R4D_NO(RAD_E_SHAPE);
    const bool multi = pos->rank == 2;
    if (pos->rank == 2 ? pos->stride[1] != 1 : pos->stride[0] != 1)
        return R4D_NO(RAD_E_STRIDE);
    const long long Mp = multi ? pos->shape[1] : r4d_numel(pos);
    if (Mp < M) return R4D_NO(RAD_E_SHAPE);

    const char* mode_s = r4d_gets(a, "mode");
    int mode = 0;
    if (mode_s && !std::strcmp(mode_s, "gptj")) mode = 1;
    else if (mode_s && !std::strcmp(mode_s, "imrope_gptj")) mode = 3;
    else return R4D_NO(RAD_E_UNSUPPORTED);

    int sec[3] = { 0, 0, 0 }, n_sec = 0;
    for (const char* v = r4d_gets(a, "sections"); v && *v;) {
        char* e = nullptr;
        const long x = std::strtol(v, &e, 10);
        if (e == v) break;
        if (x <= 0 || n_sec >= 3) return R4D_NO(RAD_E_SHAPE);
        sec[n_sec++] = (int)x;
        v = e;
    }

    uint32_t plane = 0u;
    if (multi) {
        if (mode != 3 || n_sec != 3 || pos->shape[0] < 3) return R4D_NO(RAD_E_SHAPE);
        plane = (uint32_t)(pos->stride[0] >= pos->shape[1] ? pos->stride[0] : pos->shape[1]);
    }

    const int64_t expected_row = kv_i8 ? r4d_row_i8::row_bytes(L, R) : (L + R);
    if (kv->rank != 4 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] != expected_row || kv->shape[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    if (kv->stride[3] != 1 || kv->stride[2] != expected_row ||
        kv->stride[0] != bs * expected_row)
        return R4D_NO(RAD_E_STRIDE);
    if (kv_i8 && (((uintptr_t)kv->data & 15u) != 0u)) return R4D_NO(RAD_E_INVAL);

    const float eps    = (float)r4d_getf(a, "eps", 1e-6);
    const float theta  = (float)r4d_getf(a, "theta", 10000.0);
    const float rscale = (float)r4d_getf(a, "scale", 1.0);
    if (!(theta > 0.0f)) return R4D_NO(RAD_E_INVAL);

    const RadYarn yarn = rad_yarn_args(a);
    const RadLlama3 l3 = rad_llama3_args(a);
    if (!rad_yarn_valid(yarn) || !rad_llama3_valid(l3)) return R4D_NO(RAD_E_INVAL);
    if (yarn.factor != 0.0f && rscale != 1.0f) return R4D_NO(RAD_E_UNSUPPORTED);
    if (l3.factor != 0.0f && (multi || yarn.factor != 0.0f)) return R4D_NO(RAD_E_UNSUPPORTED);

    MlaRowMeta m{ (uint32_t)M, (uint32_t)L, (uint32_t)R, (uint32_t)row->stride[0], (uint32_t)bs,
                  (uint32_t)kv->shape[0], (uint32_t)expected_row, eps, theta, rscale, mode,
                  sec[0], sec[1], sec[2], n_sec, plane, yarn, l3 };

    const bool wf32  = gain->dtype == RAD_F32;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
    const unsigned grid_x = (unsigned)r4d_cliff_rows((uint32_t)M, 1u, kMlaRowWaves);

#define EMIT_MRNRS(WF, I8, CH)                                                                     \
    R4D_EMIT(stream, (mla_row_norm_rope_store_kernel<WF, I8, CH>), dim3(grid_x),                   \
             dim3(kMlaRowThreads), 0, (uint16_t*)row->data, gain->data,                            \
             (const int32_t*)pos->data, (const int32_t*)slot->data, kv->data, m)

    if (!kv_i8) {
        if (wf32) return chain ? EMIT_MRNRS(true, false, r4dchain) : EMIT_MRNRS(true, false, R4dUnchained);
        return chain ? EMIT_MRNRS(false, false, r4dchain) : EMIT_MRNRS(false, false, R4dUnchained);
    }
    if (wf32) return chain ? EMIT_MRNRS(true, true, r4dchain) : EMIT_MRNRS(true, true, R4dUnchained);
    return chain ? EMIT_MRNRS(false, true, r4dchain) : EMIT_MRNRS(false, true, R4dUnchained);
#undef EMIT_MRNRS
}
