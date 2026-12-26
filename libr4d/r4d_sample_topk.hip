// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 Stephan Pearce
/* r4d_sample_topk.hip -- multi-block sliced `sample_topk` for decode and verify rows (M <= 64).
 *
 * libgeneric's `sample_topk_f32` gives each row to one block, reading the logits row up to five
 * times (~83-90 us at 1-8 verify rows). Here a row is cut into slices of 8,192 logits, one block
 * each, holding its slice in registers and writing its k best to scratch in one global read; a
 * second launch merges the slice winners (one block per row) and bitonic-sorts them.
 *
 * Generalized over Hero422's PR #549 (`x_sattn_topk.h`) to handle any n_vocab in [8192, 131072]
 * (n_vocab % 4 == 0), including partial last slices (DeepSeek 32,320, Qwen 62,080, ERNIE 25,856)
 * and tail slices narrower than k. Output is bit-identical to libref (NaN lowest, -0 == +0, ties
 * broken to lower token id, descending by (key, ~id), holes (-1 / -INFINITY) behind live entries,
 * greedy rows all holes). */
#include "r4d.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "rad_sample.h"

#include <cmath>
#include <cstdint>

namespace {

constexpr int kTkSlice = 8192, kTkN1 = 512, kTkU1 = 4, kTkN2 = 1024, kTkU2 = 8, kTkCap = 1024;
constexpr int kTkMaxSlices = kTkN2 * kTkU2 * 2 / kTkCap; /* 16 slices -> up to 131,072 vocab */
constexpr int kTkBins0 = 4096, kTkBins = 1024;

struct SampleTopkArgs {
    const float*           lg;
    const RadSampleParams* sp;
    int32_t*               ci;
    float*                 cv;
    uint32_t*              pr;
    uint32_t*              ws; /* [M, slices, kTkCap, 2]: (key, id); slice p placed at p * k */
    long                   lg_ld, ci_ld, cv_ld, pr_ld;
    int                    n_vocab, n_cand, slices, vocab_off;
};

__device__ __forceinline__ uint32_t srv_topk_key(float f) {
    const uint32_t u = __float_as_uint(f + 0.0f);
    const uint32_t x = u ^ ((uint32_t)((int32_t)u >> 31) | 0x80000000u);
    return f != f ? 0u : x;
}

__device__ __forceinline__ int srv_topk_k(const SampleTopkArgs& a, int m) {
    const int k = a.sp[m].top_k > 0 ? a.sp[m].top_k : a.n_cand;
    return min(min(k, a.n_cand), a.n_vocab);
}

template <int N, int B>
__device__ __forceinline__ void srv_topk_find(const uint32_t* h, uint32_t* wsum, uint32_t* found,
                                              uint32_t want, int t, int lane, int wave) {
    constexpr int kPer = B >= N ? B / N : 1;
    const bool in = t * kPer < B;
    const uint32_t* const mine = h + min(t * kPer, B - kPer);
    uint32_t c[kPer], sum = 0u;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        c[j] = in ? mine[j] : 0u;
        sum += c[j];
    }
    const uint32_t suf = r4d_wave_suffix_u32(sum, lane);
    if (lane == 0) wsum[wave] = suf;
    __syncthreads();
    const uint32_t wc = lane < N / 32 ? wsum[lane] : 0u;
    const uint32_t ws = r4d_wave_suffix_u32(wc, lane);
    const uint32_t inc = suf + (uint32_t)__builtin_amdgcn_readlane((int)(ws - wc), wave);
    uint32_t after = inc - sum;
    if (inc >= want && after < want) {
        int bin = 0;
        uint32_t need = 0u;
        bool have = false;
#pragma unroll
        for (int j = kPer - 1; j >= 0; --j) {
            if (!have && after + c[j] >= want) {
                bin = t * kPer + j;
                need = want - after;
                have = true;
            }
            after += c[j];
        }
        found[0] = (uint32_t)bin;
        found[1] = need;
    }
    __syncthreads();
}

template <int N, int K, class Out>
__device__ __forceinline__ void srv_topk_pick(const uint32_t (&key)[K], const bool (&ok)[K],
                                              uint32_t k, uint32_t* hist, uint32_t (*wsum)[N / 32],
                                              uint32_t (*found)[2], uint32_t* cnt, int t, int lane,
                                              int wave, Out&& out) {
    constexpr int W = N / 32;
    uint32_t T = 0u, need = k;
#pragma unroll
    for (int j = 0; j < K; ++j)
        if (ok[j]) atomicAdd(&hist[key[j] >> 20], 1u);
    __syncthreads();
    srv_topk_find<N, kTkBins0>(hist, wsum[0], found[0], need, t, lane, wave);
    T    = (uint32_t)__builtin_amdgcn_readfirstlane((int)found[0][0]);
    need = (uint32_t)__builtin_amdgcn_readfirstlane((int)found[0][1]);
#pragma unroll
    for (int pass = 1; pass < 3; ++pass) {
        const int sh = 20 - 10 * pass;
        uint32_t* const h = hist + kTkBins0 + (pass - 1) * kTkBins;
#pragma unroll
        for (int j = 0; j < K; ++j)
            if (ok[j] && (key[j] >> (sh + 10)) == T)
                atomicAdd(&h[(key[j] >> sh) & (kTkBins - 1)], 1u);
        __syncthreads();
        srv_topk_find<N, kTkBins>(h, wsum[pass], found[pass], need, t, lane, wave);
        T    = (T << 10) | (uint32_t)__builtin_amdgcn_readfirstlane((int)found[pass][0]);
        need = (uint32_t)__builtin_amdgcn_readfirstlane((int)found[pass][1]);
    }
    constexpr int G = K / 4;
    uint32_t mask[G], pre[G];
#pragma unroll
    for (int u = 0; u < G; ++u) {
        uint32_t hm = 0u, em = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const bool v = ok[4 * u + j];
            hm |= (v & (key[4 * u + j] > T)) ? 1u << j : 0u;
            em |= (v & (key[4 * u + j] == T)) ? 1u << j : 0u;
        }
        const uint32_t pk =
            (uint32_t)__builtin_popcount(hm) | ((uint32_t)__builtin_popcount(em) << 16);
        const uint32_t ipk = r4d_wave_prefix_u32(pk, lane);
        if (lane == 31) cnt[u * W + wave] = ipk;
        pre[u]  = ipk - pk;
        mask[u] = hm | (em << 4);
    }
    __syncthreads();
    uint32_t run_h = 0u, run_e = 0u;
#pragma unroll
    for (int u = 0; u < G; ++u) {
        const uint32_t c = lane < W ? cnt[u * W + lane] : 0u;
        const uint32_t s = r4d_wave_prefix_u32(c, lane);
        const uint32_t before = (uint32_t)__builtin_amdgcn_readlane((int)(s - c), wave) + pre[u];
        const uint32_t tot    = (uint32_t)__builtin_amdgcn_readlane((int)s, 31);
        uint32_t to_h = run_h + (before & 0xFFFFu), to_e = run_e + (before >> 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((mask[u] >> j) & 1u) {
                out(4 * u + j, to_h++);
            } else if ((mask[u] >> (4 + j)) & 1u) {
                if (to_e < need) out(4 * u + j, k - need + to_e);
                ++to_e;
            }
        }
        run_h += tot & 0xFFFFu;
        run_e += tot >> 16;
    }
}

__device__ __forceinline__ void srv_topk_slice_body(const SampleTopkArgs& a) {
    __shared__ __align__(16) uint32_t hist[kTkBins0 + 2 * kTkBins];
    __shared__ uint32_t wsum[3][kTkN1 / 32], found[3][2], cnt[kTkU1 * (kTkN1 / 32)];
    const int p = (int)blockIdx.x, m = (int)blockIdx.y, t = (int)threadIdx.x, lane = t & 31;
    const int wave = __builtin_amdgcn_readfirstlane(t >> 5);
    if (a.sp[m].flags & RAD_SP_GREEDY) return;
    const int slice_base = p * kTkSlice;
    const int slice_n = min(kTkSlice, a.n_vocab - slice_base);
    if (slice_n <= 0) return;

    const float* const lg_row = a.lg + (size_t)m * a.lg_ld;
    uint32_t key[4 * kTkU1];
    bool ok[4 * kTkU1];
    if (slice_n == kTkSlice) {
        const float4* const row = (const float4*)(lg_row + slice_base);
        float4 v[kTkU1];
#pragma unroll
        for (int u = 0; u < kTkU1; ++u) v[u] = row[u * kTkN1 + t];
#pragma unroll
        for (int u = 0; u < kTkU1; ++u) {
            key[4 * u]     = srv_topk_key(v[u].x);
            key[4 * u + 1] = srv_topk_key(v[u].y);
            key[4 * u + 2] = srv_topk_key(v[u].z);
            key[4 * u + 3] = srv_topk_key(v[u].w);
        }
#pragma unroll
        for (int j = 0; j < 4 * kTkU1; ++j) ok[j] = true;
    } else {
        const float4* const row = (const float4*)(lg_row + slice_base);
#pragma unroll
        for (int u = 0; u < kTkU1; ++u) {
            const int off = 4 * (u * kTkN1 + t);
            if (off + 3 < slice_n) {
                const float4 v = row[u * kTkN1 + t];
                key[4 * u]     = srv_topk_key(v.x);
                key[4 * u + 1] = srv_topk_key(v.y);
                key[4 * u + 2] = srv_topk_key(v.z);
                key[4 * u + 3] = srv_topk_key(v.w);
                ok[4 * u] = ok[4 * u + 1] = ok[4 * u + 2] = ok[4 * u + 3] = true;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const bool in = (off + j) < slice_n;
                    key[4 * u + j] = in ? srv_topk_key(lg_row[slice_base + off + j]) : 0u;
                    ok[4 * u + j]  = in;
                }
            }
        }
    }
#pragma unroll
    for (int i = t; i < (kTkBins0 + 2 * kTkBins) / 4; i += kTkN1)
        *(uint4*)(hist + 4 * i) = uint4{ 0u, 0u, 0u, 0u };
    __syncthreads();
    const int k = srv_topk_k(a, m);
    const int slice_k = min(k, slice_n);
    uint2* const list = (uint2*)a.ws + ((size_t)m * a.slices) * kTkCap + (size_t)p * k;
    srv_topk_pick<kTkN1, 4 * kTkU1>(
        key, ok, (uint32_t)slice_k, hist, wsum, found, cnt, t, lane, wave,
        [&](int e, uint32_t slot) __attribute__((always_inline)) {
            list[slot] = uint2{ key[e],
                                (uint32_t)(slice_base + 4 * ((e >> 2) * kTkN1 + t) + (e & 3)) };
        });
}

__device__ __forceinline__ void srv_topk_merge_body(const SampleTopkArgs& a) {
    __shared__ __align__(16) uint32_t hist[kTkBins0 + 2 * kTkBins];
    __shared__ unsigned long long cand[kTkCap];
    __shared__ uint32_t wsum[3][kTkN2 / 32], found[3][2], cnt[(kTkU2 / 2) * (kTkN2 / 32)];
    const int m = (int)blockIdx.x, t = (int)threadIdx.x, lane = t & 31;
    const int wave = __builtin_amdgcn_readfirstlane(t >> 5);
    int32_t* const  oi = a.ci + (size_t)m * a.ci_ld;
    float* const    ov = a.cv + (size_t)m * a.cv_ld;
    uint32_t* const op = a.pr ? a.pr + (size_t)m * a.pr_ld : nullptr;
    int k = 0;
    if (!(a.sp[m].flags & RAD_SP_GREEDY)) {
        k = srv_topk_k(a, m);
        const int tail_n = a.n_vocab - (a.slices - 1) * kTkSlice;
        const int n = (a.slices - 1) * k + min(k, tail_n);
        const uint2* const lists = (const uint2*)a.ws + ((size_t)m * a.slices) * kTkCap;
#pragma unroll
        for (int i = t; i < (kTkBins0 + 2 * kTkBins) / 4; i += kTkN2)
            *(uint4*)(hist + 4 * i) = uint4{ 0u, 0u, 0u, 0u };
        if (t < kTkCap) cand[t] = 0ull;
        uint32_t key[2 * kTkU2], id[2 * kTkU2];
        bool ok[2 * kTkU2];
#pragma unroll
        for (int u = 0; u < kTkU2 / 2; ++u) {
            const int e = 4 * (u * kTkN2 + t);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int at = e + 2 * j;
                const bool in0 = at < n, in1 = at + 1 < n;
                uint4 v = { 0u, 0u, 0u, 0u };
                if (in1) {
                    v = *(const uint4*)(lists + at);
                } else if (in0) {
                    const uint2 w = lists[at];
                    v.x = w.x;
                    v.y = w.y;
                }
                key[4 * u + 2 * j]     = v.x;
                id[4 * u + 2 * j]      = v.y;
                ok[4 * u + 2 * j]      = in0;
                key[4 * u + 2 * j + 1] = v.z;
                id[4 * u + 2 * j + 1]  = v.w;
                ok[4 * u + 2 * j + 1]  = in1;
            }
        }
        __syncthreads();
        srv_topk_pick<kTkN2, 2 * kTkU2>(
            key, ok, (uint32_t)k, hist, wsum, found, cnt, t, lane, wave,
            [&](int e, uint32_t slot) __attribute__((always_inline)) {
                cand[slot] = ((unsigned long long)key[e] << 32) | (unsigned long long)(~id[e]);
            });
        __syncthreads();
        int sn = 1;
        while (sn < k) sn <<= 1;
        for (int sz = 2; sz <= sn; sz <<= 1) {
            for (int st = sz >> 1; st > 0; st >>= 1) {
                const int o = t ^ st;
                if (o > t && t < sn) {
                    const bool desc = (t & sz) == 0;
                    const unsigned long long x = cand[t], y = cand[o];
                    if (desc ? (x < y) : (x > y)) {
                        cand[t] = y;
                        cand[o] = x;
                    }
                }
                __syncthreads();
            }
        }
    }
    const float* const row = a.lg + (size_t)m * a.lg_ld;
    if (t < a.n_cand) {
        const bool live = t < k;
        const uint32_t loc = live ? ~(uint32_t)(cand[t] & 0xffffffffull) : 0u;
        const float val = live ? row[loc] : -INFINITY;
        oi[t] = live ? (int32_t)loc : -1;
        ov[t] = val;
        if (op) {
            op[2 * t]     = live ? (uint32_t)((int32_t)loc + a.vocab_off) : 0xffffffffu;
            op[2 * t + 1] = __float_as_uint(val);
        }
    }
}

__global__ __launch_bounds__(kTkN1) void r4d_sample_topk_slice_kernel(SampleTopkArgs a) {
    srv_topk_slice_body(a);
}

__global__ __launch_bounds__(kTkN2) void r4d_sample_topk_merge_kernel(SampleTopkArgs a) {
    srv_topk_merge_body(a);
}

}  /* namespace */

extern "C" int64_t r4d_rad_sample_topk_slices_scratch(const RadArgs* a) {
    const int64_t M = r4d_geti_or(a, "M", 0), nv = r4d_geti_or(a, "n_vocab", 0);
    return M < 1 || nv < 1 ? 0 : M * ((nv + kTkSlice - 1) / kTkSlice) * kTkCap * 8;
}

extern "C" int r4d_rad_sample_topk_slices(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 4) return R4D_NO(RAD_E_INVAL);
    const RadTensor* lg = r4d_opt(a, 0);
    const RadTensor* sp = r4d_opt(a, 1);
    const RadTensor* ci = r4d_opt(a, 2);
    const RadTensor* cv = r4d_opt(a, 3);
    const RadTensor* pr = r4d_opt(a, 4);
    if (!lg || !sp || !ci || !cv || !lg->data || !sp->data || !ci->data || !cv->data)
        return R4D_NO(RAD_E_INVAL);
    if (lg->dtype != RAD_F32 || ci->dtype != RAD_I32 || cv->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    const long M = (long)lg->shape[0], nv = (long)r4d_geti_or(a, "n_vocab", 0);
    const long slices = (nv + kTkSlice - 1) / kTkSlice;
    if (lg->rank != 2 || ci->rank != 2 || cv->rank != 2 || M < 1 || ci->shape[0] < M ||
        cv->shape[0] < M || nv < kTkSlice || (nv & 3) != 0 || slices > kTkMaxSlices ||
        lg->shape[1] != nv)
        return R4D_NO(RAD_E_SHAPE);
    const long nc = (long)ci->shape[1];
    if (nc < 1 || nc > kTkCap || cv->shape[1] < nc) return R4D_NO(RAD_E_SHAPE);
    if (lg->stride[1] != 1 || ci->stride[1] != 1 || cv->stride[1] != 1 || (lg->stride[0] & 3) != 0)
        return R4D_NO(RAD_E_STRIDE);
    if (((uintptr_t)lg->data & 15u) != 0u || ((uintptr_t)a->scratch & 15u) != 0u)
        return R4D_NO(RAD_E_ALIGN);
    if (pr && pr->data &&
        (pr->rank != 2 || pr->shape[0] < M || pr->shape[1] < 2 * nc || pr->stride[1] != 1))
        return R4D_NO(RAD_E_SHAPE);
    if (!a->scratch || a->scratch_bytes < (int64_t)M * slices * kTkCap * 8)
        return R4D_NO(RAD_E_NOMEM);
    const SampleTopkArgs k{
        (const float*)lg->data,
        (const RadSampleParams*)sp->data,
        (int32_t*)ci->data,
        (float*)cv->data,
        (pr && pr->data) ? (uint32_t*)pr->data : nullptr,
        (uint32_t*)a->scratch,
        (long)lg->stride[0],
        (long)ci->stride[0],
        (long)cv->stride[0],
        (pr && pr->data) ? (long)pr->stride[0] : 0,
        (int)nv,
        (int)nc,
        (int)slices,
        (int)r4d_geti_or(a, "vocab_off", 0),
    };
    const int rc =
        R4D_EMIT(s, r4d_sample_topk_slice_kernel, dim3((unsigned)k.slices, (unsigned)M),
                 dim3(kTkN1), 0, k);
    return rc != RAD_OK
        ? rc
        : R4D_EMIT(s, r4d_sample_topk_merge_kernel, dim3((unsigned)M), dim3(kTkN2), 0, k);
}
