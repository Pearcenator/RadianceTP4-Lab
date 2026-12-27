// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42 (KTQuant PR #613)
// SPDX-FileCopyrightText: Copyright 2026 the radiance contributors
/* r4d_attn_flash_g4.hip -- 32-wave (1024-thread) RDNA 4 WMMA FlashAttention prefill for Gemma 4,
 * ported from KTQuant PR #613 (@keptn42, commits bdedf444 + c3b08096, tag ktq-2.13.0-r0.7.10).
 *
 * Two instantiations of one body, for Gemma 4's sliding-window (h256, gqa 4/8, window >= 1) and
 * full (h512, gqa 2/4/8/16, window >= 0) layers:
 *   - 32 waves (1024 threads = 8 waves/SIMD, 1 full WGP on gfx1201) sharing one 56.2 KiB (h512) /
 *     44.2 KiB (h256) LDS tile; R=128 (h512) / R=256 (h256) query rows per workgroup, 2.0x the KV
 *     reuse of the 8-wave decode kernels.
 *   - Single-pass KPT=1, VPT=1 16-byte global register prefetch overlapped behind 16 WMMAs.
 *   - 3-VALU v_perm_b32 + v_pk_add_f16 int8->f16x2 unpacking (4x fewer unpack VALU on i8 KV).
 *   - Reference-max LAZY online softmax (rescaling 64 oacc VGPRs only on >=6/14-octave growth)
 *     + v_dot2_f32_f16; LDS-scoped barriers with zero L0 vector-cache invalidations; reverse LPT
 *     causal tile scheduling; multi-split prefill KV partition when (tile, kv-head) pairs < 64
 *     (window-0 prefill only, where the merge reads the flash tile's R).
 *
 * Dispatch invariant (KTQ c3b08096): the flash decision is made before, and independently of, the
 * `chain` parameter -- `chain = !pf_flash && ...` -- so a chained decode/verify launch and an
 * unchained prefill launch of the same shape take the same path, and the flash kernels are always
 * launched unchained (R4dUnchained). Every chained kernel in this file therefore does not exist:
 * the unit is trivially clean under tests/chain_scalar_audit.py. This unit serves only the
 * prefill band (q_len >= 65, causal, 16-byte-aligned q/out); decode/verify stay on
 * r4d_attn_paged_window.hip.
 *
 * Must compile with -ffp-contract=off (libr4d's global flag).
 */

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "r4d_attn_flash_g4.hip requires wave32 (RDNA)"
#endif

namespace r4d_flash_g4 {

constexpr int kThreads        = 256;
constexpr int kWaves          = kThreads / 32;
constexpr int kFlashPrefillNW = 32;   /* 32 waves (1024 threads = 8 waves/SIMD, 1 full WGP on gfx1201) */
constexpr int kTinfoMax       = 128;
constexpr int kMaxSplit       = 128;
constexpr int kH256R          = 64;   /* 8-wave decode tile (budget divisor) */
constexpr int kH512R          = 32;
constexpr int kH256FlashR     = 256;  /* RG=16 x 16 query rows per WG (2.0x KV reuse, 44.2 KiB LDS) */
constexpr int kH512FlashR     = 128;  /* RG=8  x 16 query rows per WG (2.0x KV reuse, 56.2 KiB LDS) */
constexpr int kH256PartBound  = 32;   /* bounded split-KV block budget (32 * 8 = 256 waves) */
constexpr int kH512PartBound  = 48;   /* bounded split-KV block budget (48 * 8 = 384 waves) */

typedef _Float16     v8h   __attribute__((ext_vector_type(8)));
typedef _Float16     v2h   __attribute__((ext_vector_type(2)));

struct FlashArgs {
    const uint16_t*      q;
    long long            q_rs;
    long long            q_hs;
    const unsigned char* kv;
    long long            kv_sb;
    long long            kv_sh;
    const int*           bt;
    long long            bt_rs;
    const int*           seqused;
    const int*           cu;
    const float*         kdes;
    const float*         vdes;
    uint16_t*            out;
    long long            o_rs;
    long long            o_hs;
    float*               part;
    int*                 tinfo;
    float                qscale;
    int                  max_blocks;
    int                  n_seq;
    int                  q_len;
    int                  tps;
    int                  kv_heads;
    int                  causal;
    int                  window;
    int                  n_split;
    int                  n_blocks;
};
static_assert(std::is_trivially_copyable_v<FlashArgs>, "FlashArgs must be POD");

/* ================================================================== device helpers */
__device__ __forceinline__ int lane_id() { return (int)(threadIdx.x & 31u); }
__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }

__device__ __forceinline__ float shfl_xor(float v, int m) {
    return __int_as_float(__builtin_amdgcn_ds_bpermute((lane_id() ^ m) << 2, __float_as_int(v)));
}

__device__ __forceinline__ int shfl_up(int v, int d) {
    const int l = lane_id();
    return __builtin_amdgcn_ds_bpermute((l >= d ? l - d : l) << 2, v);
}

__device__ __forceinline__ float readlane(float v, int l) {
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), l));
}

__device__ __forceinline__ float wave_max_f(float v) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) v = __builtin_fmaxf(v, shfl_xor(v, d));
    return v;
}

__device__ __forceinline__ float wave_sum_f(float v) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) v += shfl_xor(v, d);
    return v;
}

__device__ __forceinline__ float ex2(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ r4d_u32x4 ld_r4d_u32x4(const void* p) {
    return *reinterpret_cast<const r4d_u32x4*>(p);
}

__device__ __forceinline__ r4d_u32x4 zero_r4d_u32x4() {
    return (r4d_u32x4){ 0u, 0u, 0u, 0u };
}

__device__ __forceinline__ unsigned bf16_rtne(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}

__device__ __forceinline__ unsigned pack2(float a, float b) {
    return bf16_rtne(a) | (bf16_rtne(b) << 16);
}

__device__ __forceinline__ void bf16x4(uint2 w, float (&f)[4]) {
    f[0] = __uint_as_float(w.x << 16);
    f[1] = __uint_as_float(w.x & 0xffff0000u);
    f[2] = __uint_as_float(w.y << 16);
    f[3] = __uint_as_float(w.y & 0xffff0000u);
}

__device__ __forceinline__ void i8x4(unsigned w, float (&f)[4]) {
    f[0] = (float)(signed char)(w & 0xffu);
    f[1] = (float)(signed char)((w >> 8) & 0xffu);
    f[2] = (float)(signed char)((w >> 16) & 0xffu);
    f[3] = (float)(signed char)(w >> 24);
}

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

/* Two int8 codes (byte b of raw_lo, byte b of raw_hi) -> packed f16x2 in 3 VALU instructions. */
__device__ __forceinline__ unsigned i8_pair_to_f16x2(unsigned u_lo, unsigned u_hi, unsigned b0, unsigned b1) {
#if defined(__GFX12__)
    const unsigned sel = b0 | 0x0c00u | ((4u + b1) << 16) | 0x0c000000u;
    const unsigned x   = __builtin_amdgcn_perm(u_hi, u_lo, sel) | 0x64006400u;
    const v2h      bi  = { (_Float16)1152.0f, (_Float16)1152.0f };
    return __builtin_bit_cast(unsigned, __builtin_bit_cast(v2h, x) - bi);
#else
    const int c0 = (int)(signed char)(((u_lo ^ 0x80808080u) >> (b0 * 8u)) & 0xffu);
    const int c1 = (int)(signed char)(((u_hi ^ 0x80808080u) >> (b1 * 8u)) & 0xffu);
    return f16x2_exact((float)c0, (float)c1);
#endif
}

__device__ __forceinline__ void bf16x8_f16(r4d_u32x4 w, unsigned (&h)[8]) {
    const unsigned in[4] = { w[0], w[1], w[2], w[3] };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        h[2 * q]     = f16_bits(__uint_as_float(in[q] << 16));
        h[2 * q + 1] = f16_bits(__uint_as_float(in[q] & 0xffff0000u));
    }
}

__device__ __forceinline__ void i8x16_bf16(r4d_u32x4 w, unsigned (&h)[16]) {
    const unsigned in[4] = { w[0], w[1], w[2], w[3] };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        float f[4];
        i8x4(in[q], f);
#pragma unroll
        for (int e = 0; e < 4; ++e) h[q * 4 + e] = __float_as_uint(f[e]) >> 16;
    }
}

template <int H, int N>
__device__ __forceinline__ void reduce_scatter(float (&v)[N], int lane) {
    if constexpr (H >= 1) {
        const bool up = (lane & H) != 0;
#pragma unroll
        for (int i = 0; i < H; ++i) {
            const float lo = v[i], hi = v[i + H];
            const float keep = up ? hi : lo;
            const float send = up ? lo : hi;
            v[i] = keep + shfl_xor(send, H);
        }
        reduce_scatter<H / 2, N>(v, lane);
    }
}

template <int I> struct Ic { static constexpr int value = I; };
template <int I, int N> struct StaticFor {
    template <typename F> __device__ __forceinline__ static void run(F& f) {
        if constexpr (I < N) {
            f(Ic<I>{});
            StaticFor<I + 1, N>::run(f);
        }
    }
};

template <int BQ, int NW = kWaves>
__device__ void find_tile(const int* cu, int n_seq, int tile, int* s_scan, int* s_res,
                          int& s_out, int& lt_out) {
    constexpr int NTHR = NW * 32;
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    if (tid == 0) { s_res[0] = -1; s_res[1] = 0; }
    lds_barrier();
    int base = 0;
    for (int c0 = 0; c0 < n_seq; c0 += NTHR) {
        const int s = c0 + tid;
        int nt = 0;
        if (s < n_seq) {
            const int ql = cu[s + 1] - cu[s];
            nt = ql > 0 ? (ql + BQ - 1) / BQ : 0;
        }
        int x = nt;
        for (int d = 1; d < 32; d <<= 1) {
            const int y = shfl_up(x, d);
            if (lane >= d) x += y;
        }
        if (lane == 31) s_scan[wave] = x;
        lds_barrier();
        int before = 0, total = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            const int v = s_scan[w];
            before += (w < wave) ? v : 0;
            total  += v;
        }
        const int incl = base + before + x;
        if (nt > 0 && tile >= incl - nt && tile < incl) {
            s_res[0] = s;
            s_res[1] = tile - (incl - nt);
        }
        base += total;
        lds_barrier();
        if (s_res[0] >= 0 || base > tile) break;
    }
    s_out  = s_res[0];
    lt_out = s_res[1];
}

/* ================================================================== h256 & h512 WMMA split-KV + MT_Q=2 R=128 prefill */

/* ================================================================== 32-wave (1024-thread) RDNA 4 FlashAttention prefill
 *
 * Designed for Gemma 4 h512 global layers (gqa=2/4/8/16, R=128 rows/WG = 2.0x KV reuse over stock R=64)
 * and E4B/E2B h256 windowed layers (gqa=4/8, R=256 rows/WG = 2.0x KV reuse over stock R=128):
 *   - 32 waves (1024 threads = 8 waves/SIMD, 1 full WGP) sharing one 56.2 KiB (h512) / 44.2 KiB (h256) LDS tile
 *   - Single-pass KPT=1, VPT=1 16-byte global register prefetch overlapped behind 16 WMMAs
 *   - 3-VALU v_perm_b32 + v_pk_add_f16 int8->f16x2 unpacking (4x fewer unpack VALU instructions on i8 KV)
 *   - Reference-max LAZY online softmax (rescaling 64 oacc VGPRs only on >=6/14-octave growth) + v_dot2_f32_f16
 *   - LDS-scoped barriers (lds_barrier) with zero L0 vector-cache invalidations
 *   - Reverse LPT causal tile scheduling + multi-split prefill KV partition when pairs < 96/64
 */
template <int HD, int GQA, int KV8>
__device__ __forceinline__ void flash_prefill_body(FlashArgs A) {
    constexpr int NW     = kFlashPrefillNW;
    constexpr int NTHR   = NW * 32;
    constexpr int DQ     = 128;
    constexpr int NS     = HD / DQ;
    constexpr int RG     = NW / NS;
    constexpr int R      = RG * 16;
    constexpr int BQ     = R / GQA;
    constexpr int KS     = HD * 2 + 16;
    constexpr int VS     = 48;
    constexpr int ESZ    = (KV8 == 2) ? 1 : 2;
    constexpr int SLOT   = 2 * HD * ESZ + (KV8 == 2 ? 4 : 0);
    constexpr int CW     = 16 / ESZ;
    constexpr int NCH    = HD / CW;
    constexpr int NKI    = 16 * NCH;
    constexpr int NVI    = 8 * NCH;
    constexpr float PSHIFT = (KV8 == 2) ? -6.0f : 0.0f;
    constexpr float PGROW  = (KV8 == 2) ?  6.0f : 14.0f;
    static_assert((HD == 256 || HD == 512) && NKI <= NTHR && NVI <= NTHR, "single-pass prefetch geometry");
    static_assert(R % GQA == 0 && (NW % NS) == 0, "rows must divide cleanly across GQA and slices");

    union SharedKX {
        r4d_u32x4  k[16 * KS / 16];
        float4 x[NW * 32 * 2];
    };
    __shared__ SharedKX s_kx;
    __shared__ r4d_u32x4    s_vt[HD * VS / 16];
    __shared__ unsigned s_sc[KV8 == 2 ? 16 : 1];
    __shared__ int      s_scan[NW];
    __shared__ int      s_res[2];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int rg   = wave / NS;
    const int sl   = wave - rg * NS;
    uint32_t bx_u = blockIdx.x, by_u = blockIdx.y, bz_u = blockIdx.z;
    asm volatile("" : "+s"(bx_u), "+s"(by_u), "+s"(bz_u));
    /* LPT reverse causal tile scheduling when unsplit: heaviest tiles run first across all WGPs. */
    const int tile = (A.n_split == 1 && A.causal != 0) ? ((int)gridDim.x - 1 - (int)bx_u) : (int)bx_u;
    const int kh   = (int)by_u;
    const int z    = (int)bz_u;

    int s = -1, lt = 0;
    if (A.cu) {
        find_tile<BQ, NW>(A.cu, A.n_seq, tile, s_scan, s_res, s, lt);
    } else {
        s  = tile / A.tps;
        lt = tile - s * A.tps;
        if (s >= A.n_seq) s = -1;
    }
    int qlen = 0, tokb = 0, ctx = 0;
    if (s >= 0) {
        if (A.cu) { tokb = A.cu[s]; qlen = A.cu[s + 1] - tokb; }
        else      { tokb = s * A.q_len; qlen = A.q_len; }
        ctx = A.seqused[s];
    }
    const int pfirst = lt * BQ;
    const int npos   = s >= 0 ? imax(0, imin(BQ, qlen - pfirst)) : 0;
    if (A.n_split > 1 && kh == 0 && z == 0 && tid == 0) {
        A.tinfo[2 * tile]     = tokb + pfirst;
        A.tinfo[2 * tile + 1] = npos;
    }
    if (npos <= 0) return;

    const int tok0  = tokb + pfirst;
    const int qbase = ctx - qlen + pfirst;
    const int plast = qbase + npos - 1;
    int hi = A.causal ? plast + 1 : ctx;
    hi = imin(imin(hi, ctx), A.max_blocks * 16);
    const int lo    = A.window > 0 ? imax(0, qbase - A.window + 1) : 0;
    const int lo_a  = lo & ~15;
    const int nkt   = hi > lo_a ? (hi - lo_a + 15) / 16 : 0;
    int kt_lo = 0, kt_hi = nkt;
    if (A.n_split > 1) {
        const int per = (nkt + A.n_split - 1) / A.n_split;
        kt_lo = imin(nkt, z * per);
        kt_hi = imin(nkt, kt_lo + per);
    }

    const float kds    = A.kdes ? A.kdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float vds    = A.vdes ? A.vdes[(long long)s * A.kv_heads + kh] : 1.0f;
    const float sscale = A.qscale * kds;

    const int  n      = lane & 15;
    const int  h      = lane >> 4;
    const int  rq     = rg * 16 + n;
    const int  pq     = rq / GQA;
    const int  gq     = rq - pq * GQA;
    const bool rval   = pq < npos;
    const int  posq   = qbase + pq;
    const int  prg_lo = (rg * 16) / GQA;
    const int  prg_hi = imin(npos - 1, (rg * 16 + 15) / GQA);
    const bool rg_ok  = prg_lo < npos;

    using QFrag = typename std::conditional<KV8 == 2, v8h, v8s>::type;
    QFrag qf[DQ / 16];
    {
        const uint16_t* qp = A.q + (long long)(tok0 + (rval ? pq : 0)) * A.q_rs +
                             (long long)(kh * GQA + gq) * A.q_hs + sl * DQ + 8 * h;
#pragma unroll
        for (int kc = 0; kc < DQ / 16; ++kc) {
            const r4d_u32x4 qw = rval ? ld_r4d_u32x4(qp + kc * 16) : zero_r4d_u32x4();
            if constexpr (KV8 == 2) {
                const r4d_u32x4 qh = { bf16w_to_f16x2(qw[0]), bf16w_to_f16x2(qw[1]),
                                   bf16w_to_f16x2(qw[2]), bf16w_to_f16x2(qw[3]) };
                qf[kc] = __builtin_bit_cast(v8h, qh);
            } else {
                qf[kc] = __builtin_bit_cast(v8s, qw);
            }
        }
    }

    v8f oacc[DQ / 16];
#pragma unroll
    for (int mc = 0; mc < DQ / 16; ++mc)
#pragma unroll
        for (int e = 0; e < 8; ++e) oacc[mc][e] = 0.0f;
    float m_ref = -__builtin_inff();
    float l     = 0.0f;

    r4d_u32x4    pk     = zero_r4d_u32x4();
    r4d_u32x4    pv0    = zero_r4d_u32x4();
    r4d_u32x4    pv1    = zero_r4d_u32x4();
    unsigned psc    = 0u;
    bool     pre_ok = false;

    auto fetch_kv = [&](int kt) __attribute__((always_inline)) {
        const int k0 = lo_a + kt * 16;
        const int lb = k0 >> 4;
        int blk = -1;
        if (lb < A.max_blocks && k0 < hi) blk = A.bt[(long long)s * A.bt_rs + lb];
        pre_ok = (blk >= 0 && blk < A.n_blocks);
        const unsigned char* base =
            A.kv + ((long long)(pre_ok ? blk : 0) * A.kv_sb + (long long)kh * A.kv_sh) * ESZ;
        pk = zero_r4d_u32x4();
        if (pre_ok && tid < NKI) {
            const int key = tid / NCH;
            const int ch  = tid - key * NCH;
            pk = ld_r4d_u32x4(base + key * SLOT + ch * 16);
        }
        if constexpr (KV8 == 2) {
            psc = 0u;
            if (pre_ok && tid < 16)
                psc = *reinterpret_cast<const unsigned*>(base + tid * SLOT + 2 * HD);
        }
        pv0 = zero_r4d_u32x4();
        pv1 = zero_r4d_u32x4();
        if (pre_ok && tid < NVI) {
            const int kp = tid & 7;
            const int ch = tid >> 3;
            const unsigned char* v0 = base + (2 * kp) * SLOT + HD * ESZ + ch * 16;
            pv0 = ld_r4d_u32x4(v0);
            pv1 = ld_r4d_u32x4(v0 + SLOT);
        }
    };

    unsigned char* kb = reinterpret_cast<unsigned char*>(s_kx.k);
    unsigned char* vb = reinterpret_cast<unsigned char*>(s_vt);
    if (kt_lo < kt_hi) fetch_kv(kt_lo);

    for (int kt = kt_lo; kt < kt_hi; ++kt) {
        const int  k0  = lo_a + kt * 16;
        const bool tok = pre_ok;
        lds_barrier();

        /* Stage K into s_kx.k (bf16 for KV8==0, exact f16 via 3-VALU perm+bias for KV8==2). */
        if (tid < NKI) {
            const int   key  = tid / NCH;
            const int   ch   = tid - key * NCH;
            const int   kk   = k0 + key;
            const bool  keep = tok && kk >= lo && kk < hi;
            const r4d_u32x4 w    = keep ? pk : zero_r4d_u32x4();
            if constexpr (KV8 == 2) {
                const unsigned u0 = w[0] ^ 0x80808080u, u1 = w[1] ^ 0x80808080u;
                const unsigned u2 = w[2] ^ 0x80808080u, u3 = w[3] ^ 0x80808080u;
                r4d_u32x4* dst = reinterpret_cast<r4d_u32x4*>(kb + key * KS + ch * 32);
                dst[0] = (r4d_u32x4){ i8_pair_to_f16x2(u0, u0, 0u, 1u), i8_pair_to_f16x2(u0, u0, 2u, 3u),
                                  i8_pair_to_f16x2(u1, u1, 0u, 1u), i8_pair_to_f16x2(u1, u1, 2u, 3u) };
                dst[1] = (r4d_u32x4){ i8_pair_to_f16x2(u2, u2, 0u, 1u), i8_pair_to_f16x2(u2, u2, 2u, 3u),
                                  i8_pair_to_f16x2(u3, u3, 0u, 1u), i8_pair_to_f16x2(u3, u3, 2u, 3u) };
            } else {
                *reinterpret_cast<r4d_u32x4*>(kb + key * KS + ch * 16) = w;
            }
        }
        if constexpr (KV8 == 2) {
            if (tid < 16) s_sc[tid] = psc;
        }

        /* Stage V transposed into s_vt ([dim][key] f16 pairs, bank-rotated across 32 LDS banks). */
        if (tid < NVI) {
            const int   kp  = tid & 7;
            const int   ch  = tid >> 3;
            const int   ka2 = k0 + 2 * kp;
            const int   kb1 = ka2 + 1;
            const r4d_u32x4 wa  = (tok && ka2 >= lo && ka2 < hi) ? pv0 : zero_r4d_u32x4();
            const r4d_u32x4 wb  = (tok && kb1 >= lo && kb1 < hi) ? pv1 : zero_r4d_u32x4();
            unsigned d[CW];
            if constexpr (KV8 == 2) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const unsigned ua = wa[q] ^ 0x80808080u;
                    const unsigned ub = wb[q] ^ 0x80808080u;
                    d[q * 4 + 0] = i8_pair_to_f16x2(ua, ub, 0u, 0u);
                    d[q * 4 + 1] = i8_pair_to_f16x2(ua, ub, 1u, 1u);
                    d[q * 4 + 2] = i8_pair_to_f16x2(ua, ub, 2u, 2u);
                    d[q * 4 + 3] = i8_pair_to_f16x2(ua, ub, 3u, 3u);
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    d[2 * q + 0] = f16x2_clamped(__uint_as_float(wa[q] << 16),
                                                 __uint_as_float(wb[q] << 16));
                    d[2 * q + 1] = f16x2_clamped(__uint_as_float(wa[q] & 0xffff0000u),
                                                 __uint_as_float(wb[q] & 0xffff0000u));
                }
            }
            const int rot = 2 * ((lane >> 3) & 3);
            unsigned* col = reinterpret_cast<unsigned*>(vb + (ch * CW) * VS) + kp;
#pragma unroll
            for (int t = 0; t < CW; ++t) {
                const unsigned v0 = d[t];
                const unsigned v2 = d[(t + 2) % CW];
                const unsigned v4 = d[(t + 4) % CW];
                const unsigned v6 = d[(t + 6) % CW];
                const unsigned v  = rot == 0 ? v0 : rot == 2 ? v2 : rot == 4 ? v4 : v6;
                const int e = (t + rot) % CW;
                col[e * (VS / 4)] = v;
            }
        }
        lds_barrier();
        if (kt + 1 < kt_hi) fetch_kv(kt + 1);

        const bool rg_vis = rg_ok &&
                            (!A.causal || k0 <= qbase + prg_hi) &&
                            (A.window <= 0 || (qbase + prg_lo) - (k0 + 15) < A.window);

        v8f sacc;
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
        if (rg_vis) {
            const unsigned char* ka = kb + n * KS + (sl * DQ + 8 * h) * 2;
#pragma unroll
            for (int kc = 0; kc < DQ / 16; ++kc) {
                const r4d_u32x4 kw = *reinterpret_cast<const r4d_u32x4*>(ka + kc * 32);
                if constexpr (KV8 == 2) {
                    sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                        __builtin_bit_cast(v8h, kw), qf[kc], sacc);
                } else {
                    sacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        __builtin_bit_cast(v8s, kw), qf[kc], sacc);
                }
            }
        }
        /* All slice waves finish reading s_kx.k before s_kx.x overwrites the union. */
        lds_barrier();
        if (rg_vis) {
            s_kx.x[(wave * 2 + 0) * 32 + lane] = make_float4(sacc[0], sacc[1], sacc[2], sacc[3]);
            s_kx.x[(wave * 2 + 1) * 32 + lane] = make_float4(sacc[4], sacc[5], sacc[6], sacc[7]);
        }
        lds_barrier();

        if (rg_vis) {
            if constexpr (NS == 2) {
                const int other = rg * 2 + (1 - sl);
                const float4 a0 = s_kx.x[(other * 2 + 0) * 32 + lane];
                const float4 b0 = s_kx.x[(other * 2 + 1) * 32 + lane];
                sacc[0] = (sl == 0) ? (sacc[0] + a0.x) : (a0.x + sacc[0]);
                sacc[1] = (sl == 0) ? (sacc[1] + a0.y) : (a0.y + sacc[1]);
                sacc[2] = (sl == 0) ? (sacc[2] + a0.z) : (a0.z + sacc[2]);
                sacc[3] = (sl == 0) ? (sacc[3] + a0.w) : (a0.w + sacc[3]);
                sacc[4] = (sl == 0) ? (sacc[4] + b0.x) : (b0.x + sacc[4]);
                sacc[5] = (sl == 0) ? (sacc[5] + b0.y) : (b0.y + sacc[5]);
                sacc[6] = (sl == 0) ? (sacc[6] + b0.z) : (b0.z + sacc[6]);
                sacc[7] = (sl == 0) ? (sacc[7] + b0.w) : (b0.w + sacc[7]);
            } else {
                const int w0 = rg * 4;
                float4 a0 = s_kx.x[((w0 + 0) * 2 + 0) * 32 + lane];
                float4 a1 = s_kx.x[((w0 + 1) * 2 + 0) * 32 + lane];
                a0.x += a1.x; a0.y += a1.y; a0.z += a1.z; a0.w += a1.w;
                float4 a2 = s_kx.x[((w0 + 2) * 2 + 0) * 32 + lane];
                a1 = s_kx.x[((w0 + 3) * 2 + 0) * 32 + lane];
                a2.x += a1.x; a2.y += a1.y; a2.z += a1.z; a2.w += a1.w;
                sacc[0] = a0.x + a2.x; sacc[1] = a0.y + a2.y;
                sacc[2] = a0.z + a2.z; sacc[3] = a0.w + a2.w;

                a0 = s_kx.x[((w0 + 0) * 2 + 1) * 32 + lane];
                a1 = s_kx.x[((w0 + 1) * 2 + 1) * 32 + lane];
                a0.x += a1.x; a0.y += a1.y; a0.z += a1.z; a0.w += a1.w;
                a2 = s_kx.x[((w0 + 2) * 2 + 1) * 32 + lane];
                a1 = s_kx.x[((w0 + 3) * 2 + 1) * 32 + lane];
                a2.x += a1.x; a2.y += a1.y; a2.z += a1.z; a2.w += a1.w;
                sacc[4] = a0.x + a2.x; sacc[5] = a0.y + a2.y;
                sacc[6] = a0.z + a2.z; sacc[7] = a0.w + a2.w;
            }

            if constexpr (KV8 == 2) {
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    sacc[e] *= (float)__builtin_bit_cast(_Float16, (unsigned short)(s_sc[8 * h + e] & 0xffffu));
            }

            float mx = -__builtin_inff();
            const bool interior = rval && tok && k0 >= lo && (k0 + 16) <= hi &&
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
                    bool vis = rval && tok && kk >= lo && kk < hi;
                    if (A.causal) vis = vis && (kk <= posq);
                    if (A.window > 0) vis = vis && (posq - kk < A.window);
                    sacc[e] = vis ? sacc[e] * sscale : -__builtin_inff();
                    mx = __builtin_fmaxf(mx, sacc[e]);
                }
            }
            mx = __builtin_fmaxf(mx, shfl_xor(mx, 16));

            if (__builtin_amdgcn_ballot_w32(rval && mx != -__builtin_inff()) != 0) {
                const bool grow = rval && (mx != -__builtin_inff()) &&
                                  (m_ref == -__builtin_inff() || mx > m_ref + PGROW);
                if (__builtin_amdgcn_ballot_w32(grow) != 0) {
                    const float corr = !grow ? 1.0f : (m_ref == -__builtin_inff() ? 0.0f : ex2(m_ref - mx));
                    if (grow) m_ref = mx;
                    l *= corr;
#pragma unroll
                    for (int mc = 0; mc < DQ / 16; ++mc) oacc[mc] *= corr;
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
                const v2h one = { (_Float16)1.0f, (_Float16)1.0f };
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    l = __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, pw[q]), one, l, false);
#else
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const v2h ph = __builtin_bit_cast(v2h, pw[q]);
                    l += (float)ph[0] + (float)ph[1];
                }
#endif

                v8h pf = __builtin_bit_cast(v8h, (r4d_u32x4){ pw[0], pw[1], pw[2], pw[3] });
                if constexpr (KV8 == 2) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float p0 = (float)pf[e];
                        const float vs = (float)__builtin_bit_cast(_Float16, (unsigned short)(s_sc[8 * h + e] >> 16));
                        pf[e] = p0 != 0.0f ? (_Float16)(p0 * vs) : (_Float16)0.0f;
                    }
                }

                const unsigned char* va = vb + (sl * DQ + n) * VS + h * 16;
#pragma unroll
                for (int mc = 0; mc < DQ / 16; ++mc) {
                    const v8h vf = __builtin_bit_cast(v8h, *reinterpret_cast<const r4d_u32x4*>(va + mc * 16 * VS));
                    oacc[mc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pf, oacc[mc]);
                }
            }
        }
    }

    const float lt2 = l + shfl_xor(l, 16);
    if (!rval) return;
    if (A.n_split == 1) {
        const float inv = lt2 > 0.0f ? vds / lt2 : 0.0f;
        uint16_t* op = A.out + (long long)(tok0 + pq) * A.o_rs +
                       (long long)(kh * GQA + gq) * A.o_hs + sl * DQ + 8 * h;
#pragma unroll
        for (int mc = 0; mc < DQ / 16; ++mc) {
            const unsigned w0 = pack2(oacc[mc][0] * inv, oacc[mc][1] * inv);
            const unsigned w1 = pack2(oacc[mc][2] * inv, oacc[mc][3] * inv);
            const unsigned w2 = pack2(oacc[mc][4] * inv, oacc[mc][5] * inv);
            const unsigned w3 = pack2(oacc[mc][6] * inv, oacc[mc][7] * inv);
            *reinterpret_cast<uint4*>(op + mc * 16) = make_uint4(w0, w1, w2, w3);
        }
    } else {
        const long long slot = (((long long)tile * A.kv_heads + kh) * A.n_split + z) * R + rq;
        float* pp = A.part + slot * (HD + 4);
        const float m_eff = (m_ref == -__builtin_inff()) ? -__builtin_inff() : (m_ref - PSHIFT);
        if (sl == 0 && h == 0) {
            pp[HD]     = m_eff;
            pp[HD + 1] = lt2;
        }
        if (m_ref == -__builtin_inff()) return;
#pragma unroll
        for (int mc = 0; mc < DQ / 16; ++mc) {
            float* dst = pp + sl * DQ + mc * 16 + 8 * h;
            *reinterpret_cast<float4*>(dst + 0) = make_float4(oacc[mc][0] * vds, oacc[mc][1] * vds,
                                                              oacc[mc][2] * vds, oacc[mc][3] * vds);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(oacc[mc][4] * vds, oacc[mc][5] * vds,
                                                              oacc[mc][6] * vds, oacc[mc][7] * vds);
        }
    }
}

template <int HD, int GQA, int KV8, class CH>
__global__ __launch_bounds__(kFlashPrefillNW * 32) void flash_prefill_kernel(FlashArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    flash_prefill_body<HD, GQA, KV8>(A);
    if constexpr (CH::on) r4d_chain_done();
}

template <int HD, int GQA, int R_TILE>
__device__ __forceinline__ void flash_merge_body(FlashArgs A) {
    constexpr int EL = 4;
    constexpr int NC = HD / (32 * EL);  /* 2 for h256, 4 for h512 */
    static_assert(kMaxSplit <= 128, "four splits per lane");

    uint32_t bx_u = blockIdx.x, by_u = blockIdx.y;
    asm volatile("" : "+s"(bx_u), "+s"(by_u));
    const int tile = (int)bx_u;
    const int kh   = (int)by_u;
    const int lane = lane_id();
    const int wave = (int)(threadIdx.x >> 5);
    const int tok0 = A.tinfo[2 * tile];
    const int npos = A.tinfo[2 * tile + 1];
    const int ns   = A.n_split;
    const float ninf = -__builtin_inff();

    for (int r = wave; r < npos * GQA; r += kWaves) {
        const int p = r / GQA;
        const int g = r - p * GQA;
        const long long base = ((long long)tile * A.kv_heads + kh) * ns * R_TILE + r;
        uint16_t* op = A.out + (long long)(tok0 + p) * A.o_rs + (long long)(kh * GQA + g) * A.o_hs;

        float ms[4] = { ninf, ninf, ninf, ninf };
        float ls[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            const int idx = lane + sp * 32;
            if (idx < ns) {
                const float* pp = A.part + (base + (long long)idx * R_TILE) * (HD + 4);
                ms[sp] = pp[HD];
                ls[sp] = pp[HD + 1];
            }
        }
        const float mt = wave_max_f(__builtin_fmaxf(__builtin_fmaxf(ms[0], ms[1]),
                                                    __builtin_fmaxf(ms[2], ms[3])));
        if (mt == ninf) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
                *reinterpret_cast<uint2*>(op + c * 128 + lane * 4) = make_uint2(0u, 0u);
            continue;
        }
        const float ws[4] = { ex2(ms[0] - mt), ex2(ms[1] - mt), ex2(ms[2] - mt), ex2(ms[3] - mt) };
        const float lt = wave_sum_f(__builtin_fmaf(ls[0], ws[0],
                                    __builtin_fmaf(ls[1], ws[1],
                                    __builtin_fmaf(ls[2], ws[2], ls[3] * ws[3]))));
        const float inv = lt > 0.0f ? 1.0f / lt : 0.0f;

        float acc[NC][EL];
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int e = 0; e < EL; ++e) acc[c][e] = 0.0f;

        uint64_t live0 = (uint64_t)__builtin_amdgcn_ballot_w32(ws[0] != 0.0f) |
                         ((uint64_t)__builtin_amdgcn_ballot_w32(ws[1] != 0.0f) << 32);
        uint64_t live1 = (uint64_t)__builtin_amdgcn_ballot_w32(ws[2] != 0.0f) |
                         ((uint64_t)__builtin_amdgcn_ballot_w32(ws[3] != 0.0f) << 32);

        auto take = [&](int (&zi)[4], float (&wj)[4]) __attribute__((always_inline)) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (live0 != 0) {
                    const int b = __builtin_ctzll(live0);
                    live0 &= (live0 - 1);
                    zi[j] = b;
                    wj[j] = readlane(b < 32 ? ws[0] : ws[1], b & 31);
                } else if (live1 != 0) {
                    const int b = __builtin_ctzll(live1);
                    live1 &= (live1 - 1);
                    zi[j] = 64 + b;
                    wj[j] = readlane(b < 32 ? ws[2] : ws[3], b & 31);
                } else {
                    zi[j] = zi[0];
                    wj[j] = 0.0f;
                }
            }
        };
        auto load = [&](const int (&zi)[4], float4 (&v)[4][NC]) __attribute__((always_inline)) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float* pp = A.part + (base + (long long)zi[j] * R_TILE) * (HD + 4);
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    v[j][c] = *reinterpret_cast<const float4*>(pp + c * 128 + lane * 4);
            }
        };
        auto fold = [&](const float (&wj)[4], const float4 (&v)[4][NC]) __attribute__((always_inline)) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    acc[c][0] = __builtin_fmaf(wj[j], v[j][c].x, acc[c][0]);
                    acc[c][1] = __builtin_fmaf(wj[j], v[j][c].y, acc[c][1]);
                    acc[c][2] = __builtin_fmaf(wj[j], v[j][c].z, acc[c][2]);
                    acc[c][3] = __builtin_fmaf(wj[j], v[j][c].w, acc[c][3]);
                }
        };

        if ((live0 | live1) != 0) {
            int    za[4], zb[4];
            float  wa[4], wb[4];
            float4 va[4][NC], vb[4][NC];
            take(za, wa);
            load(za, va);
            while (true) {
                const bool more_b = (live0 | live1) != 0;
                if (more_b) { take(zb, wb); load(zb, vb); }
                fold(wa, va);
                if (!more_b) break;
                const bool more_a = (live0 | live1) != 0;
                if (more_a) { take(za, wa); load(za, va); }
                fold(wb, vb);
                if (!more_a) break;
            }
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            *reinterpret_cast<uint2*>(op + c * 128 + lane * 4) =
                make_uint2(pack2(acc[c][0] * inv, acc[c][1] * inv),
                           pack2(acc[c][2] * inv, acc[c][3] * inv));
        }
    }
}

template <int HD, int GQA, int R_TILE, class CH>
__global__ __launch_bounds__(kThreads) void flash_merge_kernel(FlashArgs A) {
    if constexpr (CH::on) r4d_chain_wait();
    flash_merge_body<HD, GQA, R_TILE>(A);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== host validation & launch */

bool head_view(const RadTensor* t, int64_t qh, int64_t hd,
               int64_t* rows, int64_t* rs, int64_t* hs) {
    if (!t || !t->data) return false;
    if (t->rank == 2) {
        if (t->shape[1] != qh * hd || t->stride[1] != 1) return false;
        *rows = t->shape[0];
        *rs   = t->stride[0];
        *hs   = hd;
        return *rs >= qh * hd;
    }
    if (t->rank == 3) {
        if (t->shape[1] != qh || t->shape[2] != hd || t->stride[2] != 1) return false;
        *rows = t->shape[0];
        *rs   = t->stride[0];
        *hs   = t->stride[1];
        return *hs >= hd && *rs >= qh * hd;
    }
    return false;
}

template <int HD>
int64_t part_bytes_for(int part_cap) {
    constexpr int R = (HD == 256) ? kH256R : kH512R;
    return (int64_t)part_cap * R * (HD + 4) * (int64_t)sizeof(float);
}

template <int HD>
int64_t scratch_need_for() {
    const int cap = (HD == 256) ? kH256PartBound : kH512PartBound;
    return part_bytes_for<HD>(cap) + (int64_t)kTinfoMax * 2 * (int64_t)sizeof(int);
}

template <int HD, int GQA, int KV8>
int launch_window_fallback(const RadArgs* a, RadStream s) {
    if constexpr (HD == 256 && GQA == 4  && KV8 == 0) return r4d_rad_attn_window_h256_gqa4_bf16(a, s);
    if constexpr (HD == 256 && GQA == 4  && KV8 == 2) return r4d_rad_attn_window_h256_gqa4_i8(a, s);
    if constexpr (HD == 256 && GQA == 8  && KV8 == 0) return r4d_rad_attn_window_h256_gqa8_bf16(a, s);
    if constexpr (HD == 256 && GQA == 8  && KV8 == 2) return r4d_rad_attn_window_h256_gqa8_i8(a, s);
    if constexpr (HD == 512 && GQA == 2  && KV8 == 0) return r4d_rad_attn_window_h512_gqa2_bf16(a, s);
    if constexpr (HD == 512 && GQA == 2  && KV8 == 2) return r4d_rad_attn_window_h512_gqa2_i8(a, s);
    if constexpr (HD == 512 && GQA == 4  && KV8 == 0) return r4d_rad_attn_window_h512_gqa4_bf16(a, s);
    if constexpr (HD == 512 && GQA == 4  && KV8 == 2) return r4d_rad_attn_window_h512_gqa4_i8(a, s);
    if constexpr (HD == 512 && GQA == 8  && KV8 == 0) return r4d_rad_attn_window_h512_gqa8_bf16(a, s);
    if constexpr (HD == 512 && GQA == 8  && KV8 == 2) return r4d_rad_attn_window_h512_gqa8_i8(a, s);
    if constexpr (HD == 512 && GQA == 16 && KV8 == 0) return r4d_rad_attn_window_h512_gqa16_bf16(a, s);
    if constexpr (HD == 512 && GQA == 16 && KV8 == 2) return r4d_rad_attn_window_h512_gqa16_i8(a, s);
    return R4D_NO(RAD_E_SHAPE);
}

template <int HD, int GQA, int KV8>
int launch_flash(const RadArgs* a, RadStream stream) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const RadTensor* q  = r4d_opt(a, 0);
    const RadTensor* kv = r4d_opt(a, 1);
    const RadTensor* bt = r4d_opt(a, 2);
    const RadTensor* su = r4d_opt(a, 3);
    const RadTensor* kd = r4d_opt(a, 4);
    const RadTensor* vd = r4d_opt(a, 5);
    const RadTensor* cu = r4d_opt(a, 6);
    const RadTensor* o  = r4d_opt(a, 7);
    if (!q || !kv || !bt || !su || !o) return R4D_NO(RAD_E_INVAL);

    if (r4d_geti_or(a, "head_dim", HD) != HD || r4d_geti_or(a, "gqa", GQA) != GQA ||
        r4d_geti_or(a, "block_size", 16) != 16)
        return R4D_NO(RAD_E_SHAPE);
    const long long causal = r4d_geti_or(a, "causal", 1);
    const long long window = r4d_geti_or(a, "window", 0);
    if (causal != 1 || window < 0 || window > (1ll << 30)) return R4D_NO(RAD_E_SHAPE);
    if (HD == 256 && window < 1) return R4D_NO(RAD_E_SHAPE);

    if (q->dtype != RAD_BF16 || o->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (kv->dtype != (uint32_t)(KV8 == 2 ? RAD_I8 : RAD_BF16)) return R4D_NO(RAD_E_DTYPE);
    if (bt->dtype != RAD_I32 || su->dtype != RAD_I32 || (cu && cu->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);
    if ((kd && kd->dtype != RAD_F32) || (vd && vd->dtype != RAD_F32)) return R4D_NO(RAD_E_DTYPE);

    constexpr int ESZ    = (KV8 == 2) ? 1 : 2;
    constexpr int SLOT_E = 2 * HD + (KV8 == 2 ? 4 : 0);
    if (kv->rank != 4 || kv->shape[2] != 16 || kv->shape[3] != SLOT_E) return R4D_NO(RAD_E_SHAPE);
    if (kv->stride[3] != 1 || kv->stride[2] != SLOT_E) return R4D_NO(RAD_E_STRIDE);
    const int64_t kvh = kv->shape[1];
    if (kvh <= 0 || kvh > 65535) return R4D_NO(RAD_E_SHAPE);
    const int64_t qh = kvh * GQA;

    int64_t rows = 0, q_rs = 0, q_hs = 0, orows = 0, o_rs = 0, o_hs = 0;
    if (!head_view(q, qh, HD, &rows, &q_rs, &q_hs) || !head_view(o, qh, HD, &orows, &o_rs, &o_hs))
        return R4D_NO(RAD_E_SHAPE);
    if (orows < rows) return R4D_NO(RAD_E_SHAPE);
    if (rows == 0) return RAD_OK;
    const int64_t n_seq = r4d_numel(su);
    if (n_seq <= 0 || n_seq > (1 << 24)) return R4D_NO(RAD_E_SHAPE);

    int64_t max_blocks = 0, bt_rs = 0;
    if (bt->rank >= 2) {
        if (bt->stride[bt->rank - 1] != 1) return R4D_NO(RAD_E_STRIDE);
        max_blocks = bt->shape[bt->rank - 1];
        bt_rs      = bt->stride[bt->rank - 2];
        if (r4d_numel(bt) / max_blocks < n_seq) return R4D_NO(RAD_E_SHAPE);
    } else {
        max_blocks = r4d_numel(bt) / n_seq;
        bt_rs      = max_blocks;
    }
    if (max_blocks <= 0 || max_blocks > (1 << 26)) return R4D_NO(RAD_E_SHAPE);
    if ((kd && r4d_numel(kd) < n_seq * kvh) || (vd && r4d_numel(vd) < n_seq * kvh))
        return R4D_NO(RAD_E_SHAPE);

    if (!r4d_aligned(q->data, 8) || !r4d_aligned(o->data, 8) || ((q_rs | q_hs | o_rs | o_hs) & 3) != 0)
        return R4D_NO(RAD_E_ALIGN);
    if (!r4d_aligned(kv->data, 16) || ((kv->stride[0] * ESZ) & 15) != 0 || ((kv->stride[1] * ESZ) & 15) != 0)
        return R4D_NO(RAD_E_ALIGN);

    /* KTQ c3b08096 invariant: pf_flash is decided before (and independently of) `chain`, and
     * chain is only ever true when pf_flash is false. This unit is the pf_flash path itself, so
     * a launch reaching here with chain set still takes the flash kernel -- never a chained
     * decode kernel -- and the decision does not depend on the chain parameter at all. */
    int64_t qmax_est = cu ? r4d_geti_or(a, "q_len", rows) : (rows / n_seq);
    if (qmax_est <= 0 || qmax_est > rows) qmax_est = rows;
    const bool q16_ok   = r4d_aligned(q->data, 16) && ((q_rs | q_hs) & 7) == 0;
    const bool o16_ok   = r4d_aligned(o->data, 16) && ((o_rs | o_hs) & 7) == 0;
    const bool pf_flash = (qmax_est > 64) && (rows >= n_seq * 32) && q16_ok && o16_ok;
    if (!pf_flash) return launch_window_fallback<HD, GQA, KV8>(a, stream);

    constexpr int R_PF  = (HD == 256) ? kH256FlashR : kH512FlashR;
    constexpr int R_DEC = (HD == 256) ? kH256R : kH512R;
    constexpr int BQ_PF = R_PF / GQA;

    int64_t nt = 0, tps = 0, qlen_u = 0;
    if (!cu) {
        if ((rows % n_seq) != 0) return R4D_NO(RAD_E_SHAPE);
        qlen_u = rows / n_seq;
        tps    = (qlen_u + BQ_PF - 1) / BQ_PF;
        nt     = n_seq * tps;
    } else {
        if (r4d_numel(cu) != n_seq + 1) return R4D_NO(RAD_E_SHAPE);
        int64_t qmax = r4d_geti_or(a, "q_len", rows);
        if (qmax <= 0 || qmax > rows) qmax = rows;
        const int64_t b1 = (rows + n_seq * (BQ_PF - 1)) / BQ_PF;
        const int64_t b2 = n_seq * ((qmax + BQ_PF - 1) / BQ_PF);
        nt = (b1 < b2) ? b1 : b2;
    }
    if (nt <= 0) return RAD_OK;
    if (nt > 0x7fffffff) return R4D_NO(RAD_E_SHAPE);

    const int part_cap = (HD == 256) ? kH256PartBound : kH512PartBound;
    const int budget   = part_cap / (R_PF / R_DEC);

    int64_t ns = 1;
    const int64_t pairs = nt * kvh;
    /* Multi-split KV only on low-tile-count full-attention (window == 0) prefill chunks, when
     * (tile, kv-head) pairs are below 64 WGPs*2 and the split budget allows it. */
    if (window == 0 && nt <= kTinfoMax && pairs < budget) {
        ns = budget / pairs;
        if (ns > kMaxSplit) ns = kMaxSplit;
        const int64_t span = r4d_geti_or(a, "max_ctx", max_blocks * 16);
        const int64_t nkt = (span + 15) / 16 + 1;
        if (ns > nkt / 16) ns = nkt / 16;
        if (ns < 1) ns = 1;
        if (ns > 1 && (!a->scratch || a->scratch_bytes < scratch_need_for<HD>() ||
                       !r4d_aligned(a->scratch, 16)))
            ns = 1;
    }

    FlashArgs ka;
    std::memset(&ka, 0, sizeof(ka));
    ka.q          = static_cast<const uint16_t*>(q->data);
    ka.q_rs       = q_rs;
    ka.q_hs       = q_hs;
    ka.kv         = static_cast<const unsigned char*>(kv->data);
    ka.kv_sb      = kv->stride[0];
    ka.kv_sh      = kv->stride[1];
    ka.bt         = static_cast<const int*>(bt->data);
    ka.bt_rs      = bt_rs;
    ka.seqused    = static_cast<const int*>(su->data);
    ka.cu         = cu ? static_cast<const int*>(cu->data) : nullptr;
    ka.kdes       = kd ? static_cast<const float*>(kd->data) : nullptr;
    ka.vdes       = vd ? static_cast<const float*>(vd->data) : nullptr;
    ka.out        = static_cast<uint16_t*>(o->data);
    ka.o_rs       = o_rs;
    ka.o_hs       = o_hs;
    ka.part       = ns > 1 ? static_cast<float*>(a->scratch) : nullptr;
    ka.tinfo      = ns > 1 ? reinterpret_cast<int*>(static_cast<char*>(a->scratch) + part_bytes_for<HD>(part_cap)) : nullptr;
    const double scale = r4d_getf(a, "scale", 1.0 / std::sqrt((double)HD));
    ka.qscale     = (float)(scale * 1.4426950408889634);
    ka.max_blocks = (int)max_blocks;
    ka.n_seq      = (int)n_seq;
    ka.q_len      = (int)qlen_u;
    ka.tps        = (int)tps;
    ka.kv_heads   = (int)kvh;
    ka.causal     = (int)causal;
    ka.window     = (int)window;
    ka.n_split    = (int)ns;
    ka.n_blocks   = (int)kv->shape[0];

    const dim3 grid((uint32_t)nt, (uint32_t)kvh, (uint32_t)ns);
    int rc = R4D_EMIT(stream, (flash_prefill_kernel<HD, GQA, KV8, R4dUnchained>),
                      grid, dim3(kFlashPrefillNW * 32), 0, ka);
    if (rc != RAD_OK) return rc;
    if (ns > 1) {
        const dim3 mgrid((uint32_t)nt, (uint32_t)kvh);
        rc = R4D_EMIT(stream, (flash_merge_kernel<HD, GQA, R_PF, R4dUnchained>),
                      mgrid, dim3(kThreads), 0, ka);
    }
    return rc;
}

}  /* namespace r4d_flash_g4 */

extern "C" {

int64_t r4d_rad_attn_flash_h256_scratch(const RadArgs* a) {
    return std::max(r4d_flash_g4::scratch_need_for<256>(), r4d_rad_attn_window_h256_scratch(a));
}
int64_t r4d_rad_attn_flash_h512_scratch(const RadArgs* a) {
    return std::max(r4d_flash_g4::scratch_need_for<512>(), r4d_rad_attn_window_h512_scratch(a));
}

int r4d_rad_attn_flash_h256_gqa4_bf16(const RadArgs* a, RadStream s) {
    return r4d_flash_g4::launch_flash<256, 4, 0>(a, s);
}
int r4d_rad_attn_flash_h256_gqa4_i8(const RadArgs* a, RadStream s) {
    return r4d_flash_g4::launch_flash<256, 4, 2>(a, s);
}
int r4d_rad_attn_flash_h256_gqa8_bf16(const RadArgs* a, RadStream s) {
    return r4d_flash_g4::launch_flash<256, 8, 0>(a, s);
}
int r4d_rad_attn_flash_h256_gqa8_i8(const RadArgs* a, RadStream s) {
    return r4d_flash_g4::launch_flash<256, 8, 2>(a, s);
}
int r4d_rad_attn_flash_h512_gqa2_bf16(const RadArgs* a, RadStream s) {
    return r4d_flash_g4::launch_flash<512, 2, 0>(a, s);
}
int r4d_rad_attn_flash_h512_gqa2_i8(const RadArgs* a, RadStream s) {
    return r4d_flash_g4::launch_flash<512, 2, 2>(a, s);
}
int r4d_rad_attn_flash_h512_gqa4_bf16(const RadArgs* a, RadStream s) {
    return r4d_flash_g4::launch_flash<512, 4, 0>(a, s);
}
int r4d_rad_attn_flash_h512_gqa4_i8(const RadArgs* a, RadStream s) {
    return r4d_flash_g4::launch_flash<512, 4, 2>(a, s);
}
int r4d_rad_attn_flash_h512_gqa8_bf16(const RadArgs* a, RadStream s) {
    return r4d_flash_g4::launch_flash<512, 8, 0>(a, s);
}
int r4d_rad_attn_flash_h512_gqa8_i8(const RadArgs* a, RadStream s) {
    return r4d_flash_g4::launch_flash<512, 8, 2>(a, s);
}
int r4d_rad_attn_flash_h512_gqa16_bf16(const RadArgs* a, RadStream s) {
    return r4d_flash_g4::launch_flash<512, 16, 0>(a, s);
}
int r4d_rad_attn_flash_h512_gqa16_i8(const RadArgs* a, RadStream s) {
    return r4d_flash_g4::launch_flash<512, 16, 2>(a, s);
}

}  /* extern "C" */
