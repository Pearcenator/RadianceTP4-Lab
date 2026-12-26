// r4d_gdn: the gated-delta-net chunked scan, gfx1201 WMMA. Entry point
// r4d_gdn_chunk_scan_k128_v128_c64_bf16 -- head_k 128, head_v 128, chunk 64, bf16 in.
// Used by prefill and chunked prefill; decode uses the recurrent update kernel. Replaces FLA's
// recompute_w_u_fwd + chunk_gated_delta_rule_fwd_h + chunk_fwd_o: the recurrent state stays in
// WMMA accumulators across the chunk loop, so h / w / u / v_new never touch HBM.
//
// The logical chunk remains 64 rows. Each workgroup evaluates it as two physical 32-row phases;
// BT below is only the K/A staging tile, not the recurrence boundary. In particular, both halves
// use the same incoming state, W and V' cover all 64 rows, decay is applied once, and the state
// reduction consumes source rows 0..63 in order. A plain BT=64 -> BT=32 grid change would instead
// reset g and update the state twice, which is not equivalent for the C=64 A matrix contract.
//
// Invariant: every decay factor formed is <= 1. The intra-chunk gate span reaches 558 nats on
// real Qwen3.8 prefill activations, so splitting the exponent about a per-chunk reference c
// (e^{g_i-c} * e^{c-g_j}) overflows fp32 on one side and underflows on the other for any c.
// e^{g_i-g_j} (j <= i) and e^{g_last-g_j} stay in (0, 1].
//
//   ge[j]=e^{g_j}   gg[j]=g_j   gs[j]=e^{g_last-g_j}
//   U  = K@S            W  = beta*(V - ge*U)      V' = A@W          (undecayed)
//   P  = Q@K^T          sA = scale*e^{g_i-g_j}*tril(P)
//   O  = scale*ge*(Q@S) + sA@V'
//   S  = e^{g_last}*S + V'^T@(gs*K)
// A is FLA's solve_tril output (decay folded in), so no decay enters W or V'. The (i,j) weight
// is applied per element in the score step (eight __expf per tile), and the state's
// e^{g_last-g_j} is applied to K, which is otherwise dead by then. V' stays undecayed because its
// consumers need different references (e^{g_i-g_j} for the output, e^{g_last-g_j} for the state),
// and serving both from one scaling would need the unsafe split.
#include <hip/hip_runtime.h>
#include "r4d.h"
#include "r4d_common.h"
#include "r4d_gdn_args.h"
#include "r4d_gdn_wmma.h"
// Barriers are lds_barrier(): __syncthreads() fences all address spaces, so the barrier after the
// global O store would wait on s_wait_storecnt_dscnt 0x0.

#define BT   32                 // physical token tile; two of these form one logical chunk
#define LC   64                 // logical decay / A-matrix / state-update chunk (public ABI)
#define KD   128
#define VD   128
#define BV   32                 // V per workgroup
#define KP   132                // row pitch of the [.][KD] buffers, in shorts
#define AP   36                 // row pitch of the physical [BT] score buffer, in shorts
#define WP   68                 // W and V' span all LC logical tokens
#define DP   WP
// Four waves own the four (2 token tiles) x (2 V tiles) output positions. The state grid is
// (K/16) x (BV/16) = 8 x 2; each wave owns two adjacent K tiles and both V tiles.
#define NW    4
#define NTHR  (NW * 32)
#define SKT   2
#define SVT   2
#define NST   (SKT * SVT)

struct Smem {
  unsigned short k[BT][KP];     // physical K tile / K^T for P=Q@K^T
  unsigned short A[BT][AP];     // physical sA tile, written as [i][j]
  unsigned short S[BV][KP];     // incoming state, V-major
  unsigned short W[BV][WP];     // full logical-chunk W, transposed as [v][token]
  unsigned short D[BV][DP];     // V staged flat as [token][v], then full V' as [v][token]
  float ge[LC], gv[LC], gg[LC], bt[LC];   // gv = gs, gg = raw g
};
static_assert(sizeof(Smem) == 28928, "GDN C64/BT32 shared-memory budget");

// byte offset of buffer[base + lo][4*hi] from the base of the shared block
#define ROWO(buf, pitch, base) \
  ((unsigned)((const char*)&(buf)[0][0] - (const char*)&s) + \
   (unsigned)((((base) + lo) * (pitch) + 4 * hi) * 2))

// SDT is the state cache's element type (0 = fp32, 1 = fp16) and nothing else; all arithmetic is
// fp32. The cache is shared with the recurrent update (whose time is the state traffic, so it
// favours fp16) and allocated from vLLM's --mamba-ssm-cache-dtype, so both kernels must agree.
typedef _Float16 cs_h8 __attribute__((ext_vector_type(8)));
template <int SDT> struct cs_state { using T = float; };
template <> struct cs_state<1>     { using T = _Float16; };

// H0 / HT: whether the optional initial and final state operands are present (template parameters,
// so the common both-present form has no runtime test). As in libref, no initial state starts from
// zero and no final state stores nothing.
template <int SDT, bool H0 = true, bool HT = true>
__global__ __launch_bounds__(NTHR, 2)
void r4d_gdn_chunk_scan_kernel(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v, const unsigned short* __restrict__ Amat,
    const float* __restrict__ gcs, const float* __restrict__ beta,
    const typename cs_state<SDT>::T* __restrict__ h0, unsigned short* __restrict__ o,
    typename cs_state<SDT>::T* __restrict__ ht, const int* __restrict__ cu,
    const int* __restrict__ sidx, long sidx_stride, long st_slot, long st_head,
    int H, int Hg, float scale)
{
  __shared__ Smem s;
  const int bv = blockIdx.x, hv = blockIdx.y, nq = blockIdx.z;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int hq = hv / (H / Hg), v0 = bv * BV;
  const int tb = cu[nq], te = cu[nq + 1];
  // The state slot comes from the cache manager (sidx), not the batch position; without sidx the
  // kernel uses state[nq], valid only while slots match batch order. A row may name several slots
  // (speculative decode adds scratch slots); column 0 is the state and the only one used here.
  const long si = sidx ? (long)sidx[(size_t)nq * sidx_stride] : (long)nq;
  if (si < 0) return;                                        // a padded row owns no state
  const size_t st_base = (size_t)si * st_slot + (size_t)hv * st_head;
  const int nchunk = (te - tb + LC - 1) / LC;
  const int lo = lane & 15, hi = lane >> 4;

  const int mt = w >> 1, nt = w & 1;       // one [16 token][16 v] output tile per wave
  // The state accumulator is held transposed, C[m=k-dim][n=v]. Each wave owns K tiles 2*w and
  // 2*w+1 and both V tiles, covering the 8 x 2 state grid exactly once.
  const int kt0 = 2 * w, vt0 = 0;

#define PFW 8                   // shorts staged per lane per step
#define PFZERO (r4d_u32x4){0u, 0u, 0u, 0u}
#define NKB (BT * KD / (NTHR * PFW))
#define NVB (BT * BV / (NTHR * PFW))
#define KRU (NTHR / (KD / PFW))
#define VRU (NTHR / (BV / PFW))
  const int kc = (tid * PFW) & (KD - 1), vc = (tid * PFW) & (BV - 1);
  const int kr0 = tid / (KD / PFW), vr0 = tid / (BV / PFW);
  // Do not change: staged rows past the chunk end are zeroed, not clamped to the last live row.
  // Zeroing also keeps absent physical halves from contributing to the logical-C64 recurrence.
#define PFSTORE(dst, val)                                                            \
  do {                                                                               \
    unsigned short* dp_ = (dst);                                                     \
    *(uint2*)dp_ = make_uint2((val).x, (val).y);                                      \
    *(uint2*)(dp_ + 4) = make_uint2((val).z, (val).w);                                \
  } while (0)
#define STAGE_K(PH)                                                                  \
  {                                                                                  \
    const int pc0_ = c0 + (PH) * BT;                                                 \
    const int pnv_ = max(0, min(BT, nval - (PH) * BT));                              \
    const unsigned short* kb_ = k + ((size_t)pc0_ * Hg + hq) * KD;                   \
    _Pragma("unroll") for (int u = 0; u < NKB; ++u) {                                \
      const int r = kr0 + KRU * u;                                                   \
      const r4d_u32x4 x = r < pnv_                                                  \
          ? *(const r4d_u32x4*)(kb_ + (unsigned)(r * (Hg * KD)) + kc) : PFZERO;       \
      PFSTORE(&s.k[r][kc], x);                                                       \
    }                                                                                \
  }
#define STAGE_V(PH)                                                                  \
  {                                                                                  \
    const int pc0_ = c0 + (PH) * BT;                                                 \
    const int pnv_ = max(0, min(BT, nval - (PH) * BT));                              \
    const unsigned short* vb_ = v + ((size_t)pc0_ * H + hv) * VD + v0;               \
    _Pragma("unroll") for (int u = 0; u < NVB; ++u) {                                \
      const int r = vr0 + VRU * u;                                                   \
      const r4d_u32x4 x = r < pnv_                                                  \
          ? *(const r4d_u32x4*)(vb_ + (unsigned)(r * (H * VD)) + vc) : PFZERO;       \
      /* V uses a compact [LC][BV] view of D. Its 2048 shorts fit D's 32*68 shorts; */ \
      /* the barrier after both W phases proves every V read retired before V' reuse. */ \
      PFSTORE(&(&s.D[0][0])[(PH * BT + r) * BV + vc], x);                            \
    }                                                                                \
  }

  v8f St[NST];                  // state: SKT k-tiles x SVT v-tiles
#define KT(t) (kt0 + (t) / SVT)
#define VT(t) (vt0 + (t) % SVT)
#define SROW(t) ((size_t)(v0 + VT(t) * 16 + lo) * KD + KT(t) * 16 + 8 * hi)
  if constexpr (!H0) {
#pragma unroll
    for (int t = 0; t < NST; ++t)
#pragma unroll
      for (int e = 0; e < 8; ++e) St[t][e] = 0.0f;
  } else {
    const typename cs_state<SDT>::T* p = h0 + st_base;
#pragma unroll
    for (int t = 0; t < NST; ++t) {
      // Eight elements per row-tile: two 16-byte accesses in fp32, one in fp16 (16-byte
      // aligned since SROW ends in 8*hi).
      if constexpr (SDT) {
        const cs_h8 x = *(const cs_h8*)(p + SROW(t));
#pragma unroll
        for (int e = 0; e < 8; ++e) St[t][e] = (float)x[e];
      } else {
        const float4 a = *(const float4*)(p + SROW(t));
        const float4 b = *(const float4*)(p + SROW(t) + 4);
        St[t][0]=a.x; St[t][1]=a.y; St[t][2]=a.z; St[t][3]=a.w;
        St[t][4]=b.x; St[t][5]=b.y; St[t][6]=b.z; St[t][7]=b.w;
      }
    }
  }
#define SWRITE()                                                                      \
  _Pragma("unroll") for (int t = 0; t < NST; ++t) {                                     \
    unsigned short* sp = &s.S[VT(t) * 16 + lo][KT(t) * 16 + 8 * hi];                  \
    *(uint2*)sp       = f2bf4(St[t][0], St[t][1], St[t][2], St[t][3]);                \
    *(uint2*)(sp + 4) = f2bf4(St[t][4], St[t][5], St[t][6], St[t][7]);                \
  }
  SWRITE();
  lds_barrier();

  const char* const sbase = (const char*)&s;
  // scale goes inside the score exponent, exp(g_i + log(scale) - g_j), saving eight multiplies
  // per tile.
  const float lgs = __logf(scale);
  for (int ci = 0; ci < nchunk; ++ci) {
    const int c0 = tb + ci * LC, nval = min(LC, te - c0);
    const int lim = nval - 1;
    const unsigned short* qg = q + ((size_t)c0 * Hg + hq) * KD;
    const unsigned short* ag = Amat + ((size_t)c0 * H + hv) * LC;
    const size_t qrs = (size_t)Hg * KD, ars = (size_t)H * LC;
    const float gl = gcs[(size_t)(c0 + lim) * H + hv];
    v8f O[2];                    // one initial-state output accumulator per physical half

    // Form W for all 64 rows and Q@S for both halves while S is still the incoming state.
    // D initially holds compact [token][v] V; W is full [v][token]. Every wave reaches both
    // barriers in each half, including an absent or partial second half.
#pragma unroll
    for (int ph = 0; ph < 2; ++ph) {
      STAGE_K(ph);
      STAGE_V(ph);
      if (tid < BT) {
        const int tok = ph * BT + tid;
        const bool ok = tid < nval - ph * BT;
        const float ggr = ok ? gcs[(size_t)(c0 + tok) * H + hv] : 0.f;
        const float btr = ok ? beta[(size_t)(c0 + tok) * H + hv] : 0.f;
        s.bt[tok] = btr;
        s.ge[tok] = __expf(ggr);
        // Padding receives gl, not zero, so its score exponent cannot overflow. Its output is
        // discarded and gv=0 removes its state contribution.
        s.gg[tok] = ok ? ggr : gl;
        s.gv[tok] = ok ? __expf(gl - ggr) : 0.f;
      }
      lds_barrier();                                           // staged K/V/gates visible
      {
        v8f u = (v8f){}, qs = (v8f){};
        unsigned oSn = ROWO(s.S, KP, nt * 16);
        unsigned okm = ROWO(s.k, KP, mt * 16);
        LDSOPAQUE(oSn); LDSOPAQUE(okm);
        const unsigned qo = rowGo((unsigned)qrs, ph * BT + mt * 16, lim, lane);
#pragma clang loop unroll(disable)
        for (int sk = 0; sk < KD / 16; ++sk) {
          const int ko = sk * 16;
          const v8bf ak = fragO(sbase, okm + ko * 2u);
          const v8bf b = fragO(sbase, oSn + ko * 2u);
          const v8bf aq = fragGo(qg, qo + ko);
          u = mma(ak, b, u);
          qs = mma(b, aq, qs);                // Q@incoming-S, transposed as [v][token]
        }
        O[ph] = qs;
        const float g = scale * s.ge[ph * BT + mt * 16 + lo];
#pragma unroll
        for (int e = 0; e < 8; ++e) O[ph][e] *= g;

        // W = beta * (V - ge*U), rounded to bf16 exactly as in the C64 kernel.
        float wa[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int tok = ph * BT + mt * 16 + 8 * hi + e;
          const float f = s.bt[tok], ge = s.ge[tok];
          const float vv = bf2f((&s.D[0][0])[tok * BV + nt * 16 + lo]);
          wa[e] = f * (vv - ge * u[e]);
        }
        unsigned short* wp = &s.W[nt * 16 + lo][ph * BT + mt * 16 + 8 * hi];
        *(uint2*)wp       = f2bf4(wa[0], wa[1], wa[2], wa[3]);
        *(uint2*)(wp + 4) = f2bf4(wa[4], wa[5], wa[6], wa[7]);
      }
      lds_barrier();                                           // K reusable; all W/V reads done
    }

    // V' = A @ W over the full logical 64-row reduction. The two physical output halves write
    // disjoint token columns of D; no state update has occurred, so both still use incoming S.
#pragma unroll
    for (int ph = 0; ph < 2; ++ph) {
      v8f d = (v8f){};
      const unsigned ao = rowGo((unsigned)ars, ph * BT + mt * 16, lim, lane);
      const unsigned short* pwn = rowP(&s.W[0][0], WP, nt * 16, lane);
#pragma clang loop unroll(disable)
      for (int sk = 0; sk < LC / 16; ++sk) {
        const int ko = sk * 16;
        const v8bf a = fragGo(ag, ao + ko);
        d = mma(a, fragP(pwn + ko), d);
      }
      unsigned short* dp = &s.D[nt * 16 + lo][ph * BT + mt * 16 + 8 * hi];
      *(uint2*)dp       = f2bf4(d[0], d[1], d[2], d[3]);
      *(uint2*)(dp + 4) = f2bf4(d[4], d[5], d[6], d[7]);
    }
    lds_barrier();                                             // full logical V' visible

    // The incoming-state products are complete, so decay the register state exactly once.
    const float ec = __expf(gl);
#pragma unroll
    for (int t = 0; t < NST; ++t)
#pragma unroll
      for (int e = 0; e < 8; ++e) St[t][e] *= ec;

    // Consume source halves in ascending order. For each source half, form sA and update both
    // output halves before scaling K and applying that half's state reduction. Thus every O
    // accumulator sees j=0..63 in the original order, and every St tile sees the same order too.
#pragma unroll
    for (int sj = 0; sj < 2; ++sj) {
      STAGE_K(sj);
      lds_barrier();                                           // raw K visible
#pragma unroll
      for (int ph = 0; ph < 2; ++ph) {
        // P^T = K_source @ Q_output^T, followed by the logical-C64 tril/decay mask.
        v8f p = (v8f){};
        unsigned okn = ROWO(s.k, KP, nt * 16);
        LDSOPAQUE(okn);
        const unsigned qo = rowGo((unsigned)qrs, ph * BT + mt * 16, lim, lane);
#pragma clang loop unroll(disable)
        for (int sk = 0; sk < KD / 16; ++sk) {
          const int ko = sk * 16;
          const v8bf ak = fragO(sbase, okn + ko * 2u);
          const v8bf aq = fragGo(qg, qo + ko);
          p = mma(ak, aq, p);
        }
        {
          const int ii = mt * 16 + lo;
          const int gi = ph * BT + ii;
          const float gis = s.gg[gi] + lgs;
          const int j0 = nt * 16 + 8 * hi;
          float a[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int gj = sj * BT + j0 + e;
            a[e] = (gj <= gi) ? p[e] * __expf(gis - s.gg[gj]) : 0.f;
          }
          *(uint2*)&s.A[ii][j0]     = f2bf4(a[0], a[1], a[2], a[3]);
          *(uint2*)&s.A[ii][j0 + 4] = f2bf4(a[4], a[5], a[6], a[7]);
        }
        lds_barrier();                                         // physical sA visible
        {
          const unsigned short* pA = rowP(&s.A[0][0], AP, mt * 16, lane);
          const unsigned short* pdn = rowP(&s.D[0][0], DP, nt * 16, lane) + sj * BT;
#pragma unroll
          for (int sk = 0; sk < BT / 16; ++sk) {
            const int ko = sk * 16;
            const v8bf b = fragP(pA + ko);
            O[ph] = mma(fragP(pdn + ko), b, O[ph]);
          }
        }
        lds_barrier();                                         // sA/K reads retired
      }

      // K <- gs*K in place, now that every raw-K score read for this source half has retired.
#pragma unroll
      for (int u = 0; u < BT * (KD / 4) / NTHR; ++u) {
        const int idx = tid + u * NTHR;
        const int t = idx / (KD / 4), c = (idx % (KD / 4)) * 4;
        const float f = s.gv[sj * BT + t];
        unsigned short* kp = &s.k[t][c];
        *(uint2*)kp = f2bf4(bf2f(kp[0]) * f, bf2f(kp[1]) * f,
                             bf2f(kp[2]) * f, bf2f(kp[3]) * f);
      }
      lds_barrier();                                           // decayed K visible
      {
        const unsigned short* pvn[SVT];
#pragma unroll
        for (int j = 0; j < SVT; ++j)
          pvn[j] = rowP(&s.D[0][0], DP, (vt0 + j) * 16, lane) + sj * BT;
#pragma unroll
        for (int sk = 0; sk < BT / 16; ++sk) {
          v8bf bv[SVT];
#pragma unroll
          for (int j = 0; j < SVT; ++j) bv[j] = fragP(pvn[j] + sk * 16);
#pragma unroll
          for (int ki = 0; ki < SKT; ++ki) {
            const v8bf ak = fragT(&s.k[0][0], KP, (kt0 + ki) * 16, sk * 16, lane);
#pragma unroll
            for (int j = 0; j < SVT; ++j)
              St[ki * SVT + j] = mma(ak, bv[j], St[ki * SVT + j]);
          }
        }
      }
      lds_barrier();                                           // K reusable / state complete
    }

    // Publish the once-updated logical-C64 state for the next chunk's U and Q@S products.
    SWRITE();
    lds_barrier();
    {
#pragma unroll
      for (int ph = 0; ph < 2; ++ph) {
        const int tok = ph * BT + mt * 16 + lo;
        if (tok < nval) {
          unsigned short* op = o + ((size_t)(c0 + tok) * H + hv) * VD + v0;
          unsigned short* q2 = op + nt * 16 + 8 * hi;
          *(uint2*)q2       = f2bf4(O[ph][0], O[ph][1], O[ph][2], O[ph][3]);
          *(uint2*)(q2 + 4) = f2bf4(O[ph][4], O[ph][5], O[ph][6], O[ph][7]);
        }
      }
    }
  }

  if constexpr (!HT) return;
  typename cs_state<SDT>::T* p = ht + st_base;
#pragma unroll
  for (int t = 0; t < NST; ++t) {
    if constexpr (SDT) {
      cs_h8 x;
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] = (_Float16)St[t][e];
      *(cs_h8*)(p + SROW(t)) = x;
    } else {
      *(float4*)(p + SROW(t))     = make_float4(St[t][0], St[t][1], St[t][2], St[t][3]);
      *(float4*)(p + SROW(t) + 4) = make_float4(St[t][4], St[t][5], St[t][6], St[t][7]);
    }
  }
}

// Slot-indexed form (the one radiance calls). `sidx` names each batch row's state slot; without
// it the cache is indexed by row. `st_slot` and `st_head` are the cache strides in elements, which
// may exceed H*V*K when a caller pads its slots (vLLM pads to the attention page size). Pass
// sidx = null and strides 0 for the packed [N, H, V, K] layout.
extern "C" int r4d_gdn_chunk_scan_k128_v128_c64_bf16_sidx(
    const void* q, const void* k, const void* v, const void* A, const void* g,
    const void* beta, const void* h0, void* o, void* ht, const void* cu,
    const void* ssm_state_indices, long indices_stride, long state_slot_stride,
    long state_head_stride,
    int N, int H, int Hg, int K, int V, int bt, float scale, int state_fp16, void* stream)
{
  if (K != KD || V != VD || bt != LC) return -1;
  // hq = hv / (H / Hg) truncates: H not a multiple of Hg would silently map v heads to the wrong
  // k heads. Refused with -2, as in the kkt_solve and recurrent_update siblings.
  if (Hg <= 0 || H % Hg) return -2;
  const long st_head = state_head_stride > 0 ? state_head_stride : (long)VD * KD;
  const long st_slot = state_slot_stride > 0 ? state_slot_stride : (long)H * VD * KD;
  dim3 grid(V / BV, H, N), blk(NTHR);
#define CS_LAUNCH(SDTC, H0C, HTC)                                                          \
  hipLaunchKernelGGL((r4d_gdn_chunk_scan_kernel<SDTC, H0C, HTC>), grid, blk, 0,            \
      (hipStream_t)stream,                                                                 \
      (const unsigned short*)q, (const unsigned short*)k, (const unsigned short*)v,        \
      (const unsigned short*)A, (const float*)g, (const float*)beta,                       \
      (const cs_state<SDTC>::T*)h0, (unsigned short*)o, (cs_state<SDTC>::T*)ht,            \
      (const int*)cu, (const int*)ssm_state_indices, (indices_stride > 0 ? indices_stride : 1),  \
      st_slot, st_head, H, Hg, scale)
#define CS_PICK(SDTC)                                                                      \
  do { if (h0 && ht) CS_LAUNCH(SDTC, true, true);                                          \
       else if (h0)  CS_LAUNCH(SDTC, true, false);                                         \
       else if (ht)  CS_LAUNCH(SDTC, false, true);                                         \
       else          CS_LAUNCH(SDTC, false, false); } while (0)
  if (state_fp16) CS_PICK(1); else CS_PICK(0);
#undef CS_PICK
#undef CS_LAUNCH
  return (int)hipGetLastError();
}

// Packed-layout entry point for the out-of-tree vLLM caller: one state per batch row,
// [N, H, V, K].
extern "C" int r4d_gdn_chunk_scan_k128_v128_c64_bf16(
    const void* q, const void* k, const void* v, const void* A, const void* g,
    const void* beta, const void* h0, void* o, void* ht, const void* cu,
    int N, int H, int Hg, int K, int V, int bt, float scale, int state_fp16, void* stream)
{
  return r4d_gdn_chunk_scan_k128_v128_c64_bf16_sidx(q, k, v, A, g, beta, h0, o, ht, cu,
                                                    nullptr, 0, 0, 0, N, H, Hg, K, V, bt, scale,
                                                    state_fp16, stream);
}

// The compiled geometry, so callers can check a model's GDN shape against it.
extern "C" void r4d_gdn_dims(int* head_k, int* head_v, int* chunk) {
  if (head_k) *head_k = KD;
  if (head_v) *head_v = VD;
  if (chunk)  *chunk  = LC;
}

// ============================================================== the plugin ABI entry points
// Shared operand helpers: r4d_gdn_args.h.
/* ------------------------------------------------------------------ chunk scan */

enum { CS_Q = 0, CS_K, CS_V, CS_A, CS_G, CS_BETA, CS_H0, CS_CU, CS_O, CS_HT, CS_SIDX };

extern "C" int r4d_rad_gdn_chunk_scan(const RadArgs* a, RadStream s) {
    if (gdn_dims_ok() != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    const RadTensor* q  = r4d_opt(a, CS_Q);
    const RadTensor* k  = r4d_opt(a, CS_K);
    const RadTensor* v  = r4d_opt(a, CS_V);
    const RadTensor* A  = r4d_opt(a, CS_A);
    const RadTensor* g  = r4d_opt(a, CS_G);
    const RadTensor* bt = r4d_opt(a, CS_BETA);
    const RadTensor* h0 = r4d_opt(a, CS_H0);
    const RadTensor* cu = r4d_opt(a, CS_CU);
    const RadTensor* o  = r4d_opt(a, CS_O);
    const RadTensor* ht = r4d_opt(a, CS_HT);
    const RadTensor* sidx = r4d_opt(a, CS_SIDX);
    if (!q || !k || !v || !A || !g || !bt || !cu || !o) return R4D_NO(RAD_E_INVAL);
    if (q->rank != 3 || k->rank != 3 || v->rank != 3 || o->rank != 3) return R4D_NO(RAD_E_SHAPE);
    if (A->rank != 3 || g->rank != 2 || bt->rank != 2) return R4D_NO(RAD_E_SHAPE);

    int N = 0;
    int rc = seqs_of(cu, &N);
    if (rc != RAD_OK) return rc;

    /* The entry point takes no pitches: everything must be dense. */
    if (!r4d_contig(q) || !r4d_contig(k) || !r4d_contig(v) || !r4d_contig(A) ||
        !r4d_contig(g) || !r4d_contig(bt) || !r4d_contig(o)) return R4D_NO(RAD_E_STRIDE);

    /* bf16 q/k/v/A/out, fp32 gate/beta. */
    R4D_DT(q, RAD_BF16); R4D_DT(k, RAD_BF16); R4D_DT(v, RAD_BF16); R4D_DT(A, RAD_BF16);
    R4D_DT(o, RAD_BF16); R4D_DT(g, RAD_F32);  R4D_DT(bt, RAD_F32);
    /* The state cache is f32 or f16, taken from the operand's dtype (a property of the
     * allocation), so this kernel and the recurrent update, which share the cache, agree on it. */
    const uint32_t st_dt = h0 ? h0->dtype : (ht ? ht->dtype : (uint32_t)RAD_F32);
    if (st_dt != RAD_F32 && st_dt != RAD_F16) return R4D_NO(RAD_E_DTYPE);
    if (h0) R4D_DT(h0, st_dt);
    if (ht) R4D_DT(ht, st_dt);
    /* Slot strides come from the tensor, not from H, V and K, so a cache with padded slots is
     * served too; the engine's own state cache is dense ([n_states, H, V, K] per layer). h0 and
     * ht must share strides, since the kernel uses one base offset for both. */
    long long st_slot = 0, st_head = 0;
    if (h0) {
        if (h0->rank < 2) return R4D_NO(RAD_E_SHAPE);
        st_slot = h0->stride[0];
        st_head = h0->stride[1];
    }
    if (ht) {
        if (ht->rank < 2) return R4D_NO(RAD_E_SHAPE);
        if (h0 && (ht->stride[0] != st_slot || ht->stride[1] != st_head))
            return R4D_NO(RAD_E_STRIDE);
        st_slot = ht->stride[0];
        st_head = ht->stride[1];
    }
    if (sidx) {
        R4D_DT(sidx, RAD_I32);
        if (sidx->rank < 1 || sidx->shape[0] != N) return R4D_NO(RAD_E_SHAPE);
        if (sidx->stride[sidx->rank - 1] != 1) return R4D_NO(RAD_E_STRIDE);
    }

    const long long T  = q->shape[0];
    const long long Hg = q->shape[1];
    const long long K  = q->shape[2];
    const long long H  = v->shape[1];
    const long long V  = v->shape[2];
    const long long bt_chunk = A->shape[2];
    if (k->shape[0] != T || k->shape[1] != Hg || k->shape[2] != K) return R4D_NO(RAD_E_SHAPE);
    if (v->shape[0] != T || o->shape[0] != T || o->shape[1] != H || o->shape[2] != V)
        return R4D_NO(RAD_E_SHAPE);
    if (A->shape[0] != T || A->shape[1] != H) return R4D_NO(RAD_E_SHAPE);
    if (g->shape[0] != T || g->shape[1] != H) return R4D_NO(RAD_E_SHAPE);
    if (bt->shape[0] != T || bt->shape[1] != H) return R4D_NO(RAD_E_SHAPE);
    if (H == 0 || Hg == 0 || H % Hg) return R4D_NO(RAD_E_SHAPE);

    const float scale = (float)r4d_getf(a, "scale", 1.0);
    const int state_fp16 = st_dt == RAD_F16;

    return R4D_RAW(r4d_gdn_chunk_scan_k128_v128_c64_bf16_sidx(
        q->data, k->data, v->data, A->data, g->data, bt->data,
        h0 ? h0->data : nullptr, o->data, ht ? ht->data : nullptr, cu->data,
        sidx ? sidx->data : nullptr, sidx && sidx->rank >= 2 ? (long)sidx->stride[0] : 1,
        (long)st_slot, (long)st_head,
        N, (int)H, (int)Hg, (int)K, (int)V, (int)bt_chunk, scale, state_fp16, s));
}

