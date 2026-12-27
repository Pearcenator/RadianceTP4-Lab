// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Ported from KTQuant PR #617 (commit b814f37b, merge 8fab402d, tag ktq-2.13.0-r0.7.10):
// the 32-wave gated FlashAttention prefill, here ungated -- TP4-Lab applies the sigmoid
// output gate as the arch's own sigmoid/mul (or gate_had_quant_i8g) step after attn_paged,
// so this kernel writes plain bf16 attention output.
//
// r4d_attn_flash_h128.hip -- 32-wave (1024-thread) RDNA 4 WMMA FlashAttention prefill for
// Muse Glimmer 1.0 / 1.5 head_dim=128 causal prefill (gqa=16 at TP1/TP2, gqa=8 at TP4):
//   - 32 waves (1024 threads = 8 waves/SIMD, 1 full WGP) with NS=1 (complete 128-dim dot per
//     wave, zero cross-wave QK^T LDS exchange, only 2 LDS barriers per 16-key block,
//     ~10.4 KiB static LDS)
//   - R = 512 query rows per workgroup (32 positions x gqa=16 or 64 x gqa=8: 4x KV reuse
//     over the 8-wave kWR=128 prefill)
//   - Disjoint-wave single-pass K/V/scale global register prefetch overlapped behind the
//     tile's 16 WMMAs
//   - 3-VALU v_perm_b32 + v_pk_add_f16 int8->f16x2 unpacking on i8 KV caches
//   - Reference-max LAZY online softmax + v_dot2_f32_f16 + LPT reverse causal tile scheduling
//
// Single KV pass (no split): the workgroup walks its whole causal range serially, so the
// launch needs no split scratch and the merge. Dispatch is shape-only -- causal=1,
// head_dim=128, gqa in {16, 8}, block_size=16, q_len >= 64, bf16 or i8 KV -- and the
// `chain` parameter only selects the chained or unchained wrapper over the same body and
// grid, so the flash dispatch is invariant across the chain parameter (KTQ #617's c3b08096
// fix, restated here as a host-side rule: never let chain change BQ, the grid, or whether
// the flash rows match).
//
// Chained form: r4d_chain_wait() (the scalar-cache-draining wait, r4d_chain.h) brackets
// the body, so chain_scalar_audit sees a drained post-acquire s_dcache_inv on every path.
// The body itself is a __device__ function, so every block reaches r4d_chain_done()
// exactly once, including blocks that exit early on npos <= 0.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <type_traits>

#include "r4d.h"
#include "r4d_attn_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "r4d_attn_flash_h128.hip requires wave32 (RDNA 4 / gfx12)"
#endif

namespace r4d_flash_h128 {

constexpr int kHD             = 128;
constexpr int kFlashNW        = 32;            /* 32 waves (1024 threads = 1 full RDNA 4 WGP) */
constexpr int kFlashThreads   = kFlashNW * 32;
constexpr int kFlashR         = kFlashNW * 16; /* 512 query rows/WG (4x KV reuse over kWR=128) */
constexpr int kWKS            = kHD * 2 + 16;  /* 272 bytes per key row in s_k (16B aligned) */
constexpr int kWVS            = 48;            /* 48 bytes per dim row in s_vt (16 keys f16 + pad) */
static_assert(kWKS % 16 == 0 && kWVS % 16 == 0, "16-byte aligned LDS rows");

typedef short    flash_v8s __attribute__((ext_vector_type(8)));
typedef float    flash_v8f __attribute__((ext_vector_type(8)));
typedef _Float16 flash_v8h __attribute__((ext_vector_type(8)));
typedef _Float16 flash_v2h __attribute__((ext_vector_type(2)));

__device__ __forceinline__ flash_v8f wmma_bf16(flash_v8s a, flash_v8s b, flash_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ flash_v8f wmma_f16(flash_v8h a, flash_v8h b, flash_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }

__device__ __forceinline__ unsigned f16_bits(float f) {
    if (f == f) f = __builtin_fminf(__builtin_fmaxf(f, -65504.0f), 65504.0f);
    return (unsigned)__builtin_bit_cast(unsigned short, (_Float16)f);
}
__device__ __forceinline__ unsigned f16x2_exact(float a, float b) {
#if defined(__GFX12__)
    return __builtin_bit_cast(unsigned, __builtin_amdgcn_cvt_pkrtz(a, b));
#else
    return f16_bits(a) | (f16_bits(b) << 16);
#endif
}
__device__ __forceinline__ unsigned f16x2_clamped(float a, float b) {
    if (a == a) a = __builtin_fminf(__builtin_fmaxf(a, -65504.0f), 65504.0f);
    if (b == b) b = __builtin_fminf(__builtin_fmaxf(b, -65504.0f), 65504.0f);
    return f16x2_exact(a, b);
}
__device__ __forceinline__ unsigned bf16w_to_f16x2(unsigned w) {
    return f16x2_clamped(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}
/* Two int8 codes (byte b0 of u_lo, byte b1 of u_hi, both XORed with 0x80808080u) -> packed f16x2 in 3 VALUs. */
__device__ __forceinline__ unsigned i8_pair_to_f16x2(unsigned u_lo, unsigned u_hi, unsigned b0, unsigned b1) {
#if defined(__GFX12__)
    const unsigned sel = b0 | 0x0c00u | ((4u + b1) << 16) | 0x0c000000u;
    const unsigned x   = __builtin_amdgcn_perm(u_hi, u_lo, sel) | 0x64006400u;
    const flash_v2h bi = { (_Float16)1152.0f, (_Float16)1152.0f };
    return __builtin_bit_cast(unsigned, __builtin_bit_cast(flash_v2h, x) - bi);
#else
    const int c0 = (int)(signed char)(((u_lo ^ 0x80808080u) >> (b0 * 8u)) & 0xffu);
    const int c1 = (int)(signed char)(((u_hi ^ 0x80808080u) >> (b1 * 8u)) & 0xffu);
    return f16x2_exact((float)c0, (float)c1);
#endif
}
__device__ __forceinline__ uint4 flash_ld_u4(const void* p) {
    const unsigned* u = reinterpret_cast<const unsigned*>(p);
    return make_uint4(u[0], u[1], u[2], u[3]);
}
/* Four floats -> two bf16 pair words, lo pair first (KTQ pack4). */
__device__ __forceinline__ uint2 flash_pack4(const float a[4]) {
    return make_uint2(bf16x2_rne(a[0], a[1]), bf16x2_rne(a[2], a[3]));
}

template <int GQA, int KV8>
__device__ __forceinline__ void flash_prefill_body(const R4DArgs& A) {
    constexpr int NTHR   = kFlashThreads;
    constexpr int R      = kFlashR;
    constexpr int BQ     = R / GQA;
    constexpr int ESZ    = KV8 ? 1 : 2;
    constexpr int SLOT   = 2 * kHD * ESZ + (KV8 ? 4 : 0);
    constexpr int CW     = 16 / ESZ;
    constexpr int NCH    = kHD / CW;
    constexpr int NKI    = 16 * NCH;
    constexpr int NVI    = 8 * NCH;
    constexpr float PSHIFT = KV8 ? -6.0f : 0.0f;
    constexpr float PGROW  = KV8 ?  6.0f : 14.0f;
    static_assert((GQA == 16 || GQA == 8) && (R % GQA) == 0, "FlashAttention GQA geometry");
    static_assert(256 + NVI + 16 <= NTHR && NKI <= 256, "disjoint-wave single-pass prefetch geometry");

    __shared__ uint4    s_k[16 * kWKS / 16];
    __shared__ uint4    s_vt[kHD * kWVS / 16];
    __shared__ unsigned s_sc[KV8 ? 16 : 1];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    uint32_t bx_u = blockIdx.x, by_u = blockIdx.y, bz_u = blockIdx.z;
    asm volatile("" : "+s"(bx_u), "+s"(by_u), "+s"(bz_u));
    /* LPT: causal tiles run longest-first (reverse blockIdx.x) so the tail of the launch
     * drains the short tiles. Same grid either way -- only the walk order changes. */
    const int tile = (A.causal != 0) ? ((int)gridDim.x - 1 - (int)bx_u) : (int)bx_u;
    const int kh   = (int)by_u;
    const int s    = (int)bz_u;

    const int qlen = r4d_q_len(A.cu_q, s, A.q_len);
    const int tokb = r4d_q_off(A.cu_q, s, A.q_len);
    const int ctx  = A.seqused_k ? A.seqused_k[s] : 0;
    const int pfirst = tile * BQ;
    const int npos   = imax(0, imin(BQ, qlen - pfirst));
    if (npos <= 0) return;

    const int tok0  = tokb + pfirst;
    const int qbase = ctx - qlen + pfirst;
    const int plast = qbase + npos - 1;
    int hi = A.causal ? (plast + 1) : ctx;
    hi = imin(imin(hi, ctx), A.max_blocks * 16);
    const int lo   = A.window > 0 ? imax(0, qbase - A.window + 1) : 0;
    const int lo_a = lo & ~15;
    const int nkt  = hi > lo_a ? (hi - lo_a + 15) / 16 : 0;

    const float kds    = A.k_descale ? A.k_descale[(long long)s * A.kv_heads + kh] : 1.0f;
    const float vds    = A.v_descale ? A.v_descale[(long long)s * A.kv_heads + kh] : 1.0f;
    const float sscale = (float)((double)A.scale * 1.4426950408889634) * kds;

    const int  n      = lane & 15;
    const int  h      = lane >> 4;
    const int  rq     = wave * 16 + n;
    const int  pq     = rq / GQA;
    const int  gq     = rq - pq * GQA;
    const bool rval   = pq < npos;
    const int  posq   = qbase + pq;
    const int  prg_lo = (wave * 16) / GQA;
    const int  prg_hi = imin(npos - 1, (wave * 16 + 15) / GQA);
    const bool rg_ok  = prg_lo < npos;

    using QFrag = typename std::conditional<KV8 != 0, flash_v8h, flash_v8s>::type;
    QFrag qf[kHD / 16];
    {
        const uint16_t* qp = (const uint16_t*)A.q +
                             (long long)(tok0 + (rval ? pq : 0)) * (A.q_heads * kHD) +
                             (long long)(kh * GQA + gq) * kHD + 8 * h;
#pragma unroll
        for (int kc = 0; kc < kHD / 16; ++kc) {
            const uint4 qw = rval ? *(const uint4*)(qp + kc * 16) : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (KV8 != 0) {
                const uint4 qh = make_uint4(bf16w_to_f16x2(qw.x), bf16w_to_f16x2(qw.y),
                                            bf16w_to_f16x2(qw.z), bf16w_to_f16x2(qw.w));
                qf[kc] = __builtin_bit_cast(flash_v8h, qh);
            } else {
                qf[kc] = __builtin_bit_cast(flash_v8s, qw);
            }
        }
    }

    flash_v8f oacc[kHD / 16];
#pragma unroll
    for (int mc = 0; mc < kHD / 16; ++mc)
#pragma unroll
        for (int e = 0; e < 8; ++e) oacc[mc][e] = 0.0f;
    float m_ref = -__builtin_inff();
    float l     = 0.0f;

    uint4    pk     = make_uint4(0u, 0u, 0u, 0u);
    uint4    pv0    = make_uint4(0u, 0u, 0u, 0u);
    uint4    pv1    = make_uint4(0u, 0u, 0u, 0u);
    unsigned psc    = 0u;
    bool     pre_ok = false;
    const int vtid  = tid - 256;
    const int stid  = tid - 384;

    auto fetch_kv = [&](int kt) __attribute__((always_inline)) {
        const int k0 = lo_a + kt * 16;
        const int lb = k0 >> 4;
        int blk = -1;
        if (lb < A.max_blocks && k0 < hi) blk = A.block_table[(long long)s * A.max_blocks + lb];
        pre_ok = blk >= 0;
        const unsigned char* base =
            (const unsigned char*)A.kv +
            ((long long)(pre_ok ? blk : 0) * A.kv_block_stride +
             (long long)kh * A.kv_head_stride) * ESZ;
        pk = make_uint4(0u, 0u, 0u, 0u);
        if (pre_ok && tid < NKI) {
            const int key = tid / NCH;
            const int ch  = tid - key * NCH;
            pk = flash_ld_u4(base + key * SLOT + ch * 16);
        }
        pv0 = pv1 = make_uint4(0u, 0u, 0u, 0u);
        if (pre_ok && vtid >= 0 && vtid < NVI) {
            const int kp = vtid & 7;
            const int ch = vtid >> 3;
            const unsigned char* v0 = base + (2 * kp) * SLOT + kHD * ESZ + ch * 16;
            pv0 = flash_ld_u4(v0);
            pv1 = flash_ld_u4(v0 + SLOT);
        }
        if constexpr (KV8 != 0) {
            psc = 0u;
            if (pre_ok && stid >= 0 && stid < 16)
                psc = *(const unsigned*)(base + stid * SLOT + 2 * kHD);
        }
    };

    unsigned char* kb = reinterpret_cast<unsigned char*>(s_k);
    unsigned char* vb = reinterpret_cast<unsigned char*>(s_vt);
    if (nkt > 0) fetch_kv(0);

    for (int kt = 0; kt < nkt; ++kt) {
        const int  k0  = lo_a + kt * 16;
        const bool tok = pre_ok;
        lds_barrier();

        if (tid < NKI) {
            const int   key  = tid / NCH;
            const int   ch   = tid - key * NCH;
            const int   kk   = k0 + key;
            const bool  keep = tok && kk >= lo && kk < hi;
            const uint4 w    = keep ? pk : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (KV8 != 0) {
                const unsigned u0 = w.x ^ 0x80808080u, u1 = w.y ^ 0x80808080u;
                const unsigned u2 = w.z ^ 0x80808080u, u3 = w.w ^ 0x80808080u;
                uint4* dst = reinterpret_cast<uint4*>(kb + key * kWKS + ch * 32);
                dst[0] = make_uint4(i8_pair_to_f16x2(u0, u0, 0u, 1u), i8_pair_to_f16x2(u0, u0, 2u, 3u),
                                    i8_pair_to_f16x2(u1, u1, 0u, 1u), i8_pair_to_f16x2(u1, u1, 2u, 3u));
                dst[1] = make_uint4(i8_pair_to_f16x2(u2, u2, 0u, 1u), i8_pair_to_f16x2(u2, u2, 2u, 3u),
                                    i8_pair_to_f16x2(u3, u3, 0u, 1u), i8_pair_to_f16x2(u3, u3, 2u, 3u));
            } else {
                *reinterpret_cast<uint4*>(kb + key * kWKS + ch * 16) = w;
            }
        }
        if (vtid >= 0 && vtid < NVI) {
            const int   kp  = vtid & 7;
            const int   ch  = vtid >> 3;
            const int   ka2 = k0 + 2 * kp;
            const int   kb1 = ka2 + 1;
            const uint4 wa  = (tok && ka2 >= lo && ka2 < hi) ? pv0 : make_uint4(0u, 0u, 0u, 0u);
            const uint4 wb  = (tok && kb1 >= lo && kb1 < hi) ? pv1 : make_uint4(0u, 0u, 0u, 0u);
            unsigned d[CW];
            if constexpr (KV8 != 0) {
                const unsigned ia[4] = { wa.x, wa.y, wa.z, wa.w };
                const unsigned ib[4] = { wb.x, wb.y, wb.z, wb.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const unsigned ua = ia[q] ^ 0x80808080u;
                    const unsigned ub = ib[q] ^ 0x80808080u;
                    d[q * 4 + 0] = i8_pair_to_f16x2(ua, ub, 0u, 0u);
                    d[q * 4 + 1] = i8_pair_to_f16x2(ua, ub, 1u, 1u);
                    d[q * 4 + 2] = i8_pair_to_f16x2(ua, ub, 2u, 2u);
                    d[q * 4 + 3] = i8_pair_to_f16x2(ua, ub, 3u, 3u);
                }
            } else {
                const unsigned ia[4] = { wa.x, wa.y, wa.z, wa.w };
                const unsigned ib[4] = { wb.x, wb.y, wb.z, wb.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    d[2 * q + 0] = f16x2_clamped(__uint_as_float(ia[q] << 16),
                                                 __uint_as_float(ib[q] << 16));
                    d[2 * q + 1] = f16x2_clamped(__uint_as_float(ia[q] & 0xffff0000u),
                                                 __uint_as_float(ib[q] & 0xffff0000u));
                }
            }
            const int rot = 2 * ((lane >> 3) & 3);
            unsigned* col = reinterpret_cast<unsigned*>(vb + (ch * CW) * kWVS) + kp;
#pragma unroll
            for (int t = 0; t < CW; ++t) {
                const unsigned v0 = d[t];
                const unsigned v2 = d[(t + 2) % CW];
                const unsigned v4 = d[(t + 4) % CW];
                const unsigned v6 = d[(t + 6) % CW];
                const unsigned v  = rot == 0 ? v0 : rot == 2 ? v2 : rot == 4 ? v4 : v6;
                const int e = (t + rot) % CW;
                col[e * (kWVS / 4)] = v;
            }
        }
        if constexpr (KV8 != 0) {
            if (stid >= 0 && stid < 16) {
                const int kk = k0 + stid;
                s_sc[stid] = (tok && kk >= lo && kk < hi) ? psc : 0u;
            }
        }
        lds_barrier();
        if (kt + 1 < nkt) fetch_kv(kt + 1);

        if (!rg_ok || !tok) continue;
        if (A.causal && k0 > qbase + prg_hi) continue;
        if (A.window > 0 && (qbase + prg_lo) - (k0 + 15) >= A.window) continue;

        flash_v8f sacc;
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
        {
            const unsigned char* ka = kb + n * kWKS + 8 * h * 2;
#pragma unroll
            for (int kc = 0; kc < kHD / 16; ++kc) {
                const uint4 kw = *reinterpret_cast<const uint4*>(ka + kc * 32);
                if constexpr (KV8 != 0)
                    sacc = wmma_f16(__builtin_bit_cast(flash_v8h, kw), qf[kc], sacc);
                else
                    sacc = wmma_bf16(__builtin_bit_cast(flash_v8s, kw), qf[kc], sacc);
            }
        }

        if constexpr (KV8 != 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e)
                sacc[e] *= (float)__builtin_bit_cast(_Float16, (unsigned short)(s_sc[8 * h + e] & 0xffffu));
        }

        float mx = -__builtin_inff();
        const bool interior = rval && k0 >= lo && (k0 + 16) <= hi &&
                              (!A.causal || (k0 + 15) <= posq) &&
                              (A.window <= 0 || (posq - k0) < A.window);
        if (interior) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sacc[e] *= sscale;
                mx = __builtin_fmaxf(mx, sacc[e]);
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int kk = k0 + 8 * h + e;
                bool vis = rval && kk >= lo && kk < hi;
                if (A.causal) vis = vis && (kk <= posq);
                if (A.window > 0) vis = vis && (posq - kk < A.window);
                sacc[e] = vis ? sacc[e] * sscale : -__builtin_inff();
                mx = __builtin_fmaxf(mx, sacc[e]);
            }
        }
        mx = __builtin_fmaxf(mx, r4d_xor_lane<16>(mx));

        if (__builtin_amdgcn_ballot_w32(rval && mx != -__builtin_inff()) != 0) {
            const bool grow = rval && (mx != -__builtin_inff()) &&
                              (m_ref == -__builtin_inff() || mx > m_ref + PGROW);
            if (__builtin_amdgcn_ballot_w32(grow) != 0) {
                const float corr = !grow ? 1.0f : (m_ref == -__builtin_inff() ? 0.0f : ex2(m_ref - mx));
                if (grow) m_ref = mx;
                l *= corr;
#pragma unroll
                for (int mc = 0; mc < kHD / 16; ++mc) oacc[mc] *= corr;
            }

            const float off = (m_ref == -__builtin_inff()) ? 0.0f : (PSHIFT - m_ref);
            float pe[8];
#pragma unroll
            for (int e = 0; e < 8; ++e)
                pe[e] = (sacc[e] == -__builtin_inff()) ? 0.0f : ex2(sacc[e] + off);

            unsigned pw[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) pw[q] = f16x2_exact(pe[2 * q], pe[2 * q + 1]);

#if defined(__GFX12__)
            const flash_v2h one = { (_Float16)1.0f, (_Float16)1.0f };
#pragma unroll
            for (int q = 0; q < 4; ++q)
                l = __builtin_amdgcn_fdot2(__builtin_bit_cast(flash_v2h, pw[q]), one, l, false);
#else
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const flash_v2h ph = __builtin_bit_cast(flash_v2h, pw[q]);
                l += (float)ph[0] + (float)ph[1];
            }
#endif

            flash_v8h pf = __builtin_bit_cast(flash_v8h, make_uint4(pw[0], pw[1], pw[2], pw[3]));
            if constexpr (KV8 != 0) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float p0 = (float)pf[e];
                    const float vs = (float)__builtin_bit_cast(_Float16, (unsigned short)(s_sc[8 * h + e] >> 16));
                    pf[e] = p0 != 0.0f ? (_Float16)(p0 * vs) : (_Float16)0.0f;
                }
            }

            const unsigned char* va = vb + n * kWVS + h * 16;
#pragma unroll
            for (int mc = 0; mc < kHD / 16; ++mc) {
                const uint4 vw = *reinterpret_cast<const uint4*>(va + mc * 16 * kWVS);
                oacc[mc] = wmma_f16(__builtin_bit_cast(flash_v8h, vw), pf, oacc[mc]);
            }
        }
    }

    const float lt2 = l + r4d_xor_lane<16>(l);
    if (!rval) return;
    const float inv = lt2 > 0.0f ? vds / lt2 : 0.0f;
    uint16_t* op = (uint16_t*)A.out + (long long)(tok0 + pq) * (A.q_heads * kHD) +
                   (long long)(kh * GQA + gq) * kHD + 8 * h;
#pragma unroll
    for (int mc = 0; mc < kHD / 16; ++mc) {
        float a0[4] = { oacc[mc][0] * inv, oacc[mc][1] * inv,
                        oacc[mc][2] * inv, oacc[mc][3] * inv };
        float a1[4] = { oacc[mc][4] * inv, oacc[mc][5] * inv,
                        oacc[mc][6] * inv, oacc[mc][7] * inv };
        const uint2 lo2 = flash_pack4(a0);
        const uint2 hi2 = flash_pack4(a1);
        *reinterpret_cast<uint4*>(op + mc * 16) = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
    }
}

template <int GQA, int KV8, class CH>
__global__ __launch_bounds__(kFlashThreads) void flash_prefill_kernel(const R4DArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    flash_prefill_body<GQA, KV8>(A);
    if constexpr (CH::on) r4d_chain_done();
}

}  // namespace r4d_flash_h128

/* Host launcher: shape checks only, then the chain parameter picks the wrapper. */
template <int GQA, int KV8>
static int flash_prefill_launch(const R4DArgs* a, hipStream_t s) {
    if (a->head_dim != r4d_flash_h128::kHD || a->block_size != 16) return -1;
    if (a->kv_heads <= 0 || a->q_heads != a->kv_heads * GQA) return -2;
    if (a->causal != 1) return -3;
    constexpr int BQ = r4d_flash_h128::kFlashR / GQA;
    if (a->q_len < 64) return -4;  /* below the flash band: the tiled prefill rows serve it */
    const dim3 grid((unsigned)((a->q_len + BQ - 1) / BQ), (unsigned)a->kv_heads,
                    (unsigned)a->num_seqs);
    if (a->chain)
        return R4D_EMIT(s, (r4d_flash_h128::flash_prefill_kernel<GQA, KV8, r4dchain>),
                        grid, dim3(r4d_flash_h128::kFlashThreads), 0, *a);
    return R4D_EMIT(s, (r4d_flash_h128::flash_prefill_kernel<GQA, KV8, R4dUnchained>),
                    grid, dim3(r4d_flash_h128::kFlashThreads), 0, *a);
}

extern "C" int r4d_rad_attn_flash_h128_gqa16_i8(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged_row(a, &r, 128, 2 * 128 + 4);
    if (rc != RAD_OK) return rc;
    return flash_prefill_launch<16, 1>(&r, (hipStream_t)s);
}
extern "C" int r4d_rad_attn_flash_h128_gqa16_bf16(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged(a, &r, 128);
    if (rc != RAD_OK) return rc;
    return flash_prefill_launch<16, 0>(&r, (hipStream_t)s);
}
extern "C" int r4d_rad_attn_flash_h128_gqa8_i8(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged_row(a, &r, 128, 2 * 128 + 4);
    if (rc != RAD_OK) return rc;
    return flash_prefill_launch<8, 1>(&r, (hipStream_t)s);
}
extern "C" int r4d_rad_attn_flash_h128_gqa8_bf16(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged(a, &r, 128);
    if (rc != RAD_OK) return rc;
    return flash_prefill_launch<8, 0>(&r, (hipStream_t)s);
}