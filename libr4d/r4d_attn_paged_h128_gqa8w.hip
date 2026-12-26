// R4D attention dispatch for a DFlash2 drafter with eight queries per KV head at head_dim 128 and a
// sliding window: RadixArk/Qwen4-35B-A3B-Dflash2 (16 query heads over 2, window 2048). The same
// instantiation of the h256/gqa6 kernel templates with WIN = 1 as r4d_attn_paged_h128_gqa2w.hip,
// at gqa 8.
//
// Both bands: decode (q_len * gqa <= 128, so q_len <= 16: up to an eight-wave workgroup) and the
// query-tiled prefill kernel (above q_len 16). window >= 1 only.
#include "r4d.h"
#include "r4d_attn_args.h"
#include "r4d_common.h"
#include <cmath>
#include <algorithm>
using std::max;
// The decode kernel uses helpers from the prefill unit, so prefill is included first. Both kernels
// are instantiated here with WIN = 1.
#include "r4d_attn_prefill_h256_gqa6.hip"
#include "r4d_attn_decode_h256_gqa6.hip"
#include "r4d_attn_prefill_split.h"

#define CHK4() do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; } while (0)

#define B_HEAD_DIM   128
#define B_GQA          8
#define B_BLOCK_SIZE  16
#define B_TILE 16                   // decode: r4d_decode_launch_win (r4d_attn_decode_h256_gqa6.hip)
// The DFlash2 drafter's head_dim 128 windowed decode set (r4d_attn_paged_h128_gqa4.hip): K
// prefetch 2 and O_KRAW. Not separately tuned for gqa 8.
#define B_OPT  20207163

extern "C" long r4d_attn_decode_h128_gqa8w_scratch_bytes(const R4DArgs* a) {
    return r4d_decode_scratch(a, r4d_decode_splits_win(a, B_TILE), B_OPT);
}

// The int8 cache: K is widened from the paged cache a fragment at a time, so without the one-round
// raw K loads.
extern "C" int r4d_attn_decode_h128_gqa8w_i8kv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, (B_OPT & ~O_KRAW) | O_KVI8, 0, 128>(a, s);
}
extern "C" int r4d_attn_decode_h128_gqa8w_bf16kv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, B_OPT, 1, 128>(a, s);
}

// ---- prefill ---------------------------------------------------------------------------------
// The windowless h128 prefill option set (r4d_attn_paged_gqa8.hip, G8_P_OPT_128: no O_KWIDE, which
// is a head_dim 256 fetch, K prefetch 4) with WIN on. At gqa 8 a block covers NWARPS * 16 / 8 = 48
// query positions. window <= 0 would give full attention, but the rows never send one here.
#define P_NWARPS 24
#define P_TILE   48
#define P_OPT    3430923
#define P_BQ     ((P_NWARPS * 16) / B_GQA)   // 48 query positions a workgroup

// Window split-KV prefill (O_PSPLIT with WIN = 1): a->splits > 1 with a->scratch set splits the
// full-ctx tile range into segments (the window is enforced per key, not by a partition floor --
// see the SPLIT/WIN note in r4d_attn_prefill_h256_gqa6.hip), then the WIN = 0 merge
// (r4d_prefill_combine) recombines the f32 partials. Segments wholly before a row's window store
// the empty partial (m = -3e38, l = 0) and are weighed 0 by the merge, so no row yields NaN/Inf.
// The split law (r4d_prefill_splits) returns 1 when no scratch is declared, so the plain form is
// unchanged for existing callers. B_OPT / P_NWARPS / P_TILE / P_OPT are left as tuned by the
// gqa-4/gqa-8 sets: the scout's sweep of those needs on-GPU timing, and the baseline already
// compiles every instantiation at 0 scratch / 0 spills.
template <int KVP, int XOPT = 0>
static int prefill_launch_h128_gqa8w(const R4DArgs* a, hipStream_t s) {
    if (a->head_dim != B_HEAD_DIM || a->block_size != B_BLOCK_SIZE) return -1;
    if (a->q_heads / a->kv_heads != B_GQA) return -2;
    const int splits = (a->scratch && a->splits > 1) ? a->splits : 1;
    g_prefill_last_splits = splits;
    dim3 grid((a->q_len + P_BQ - 1) / P_BQ * splits, a->kv_heads, a->num_seqs);
    if (splits > 1) {
        hipLaunchKernelGGL((r4d_attn_prefill_kernel<P_NWARPS, P_TILE, B_HEAD_DIM, B_GQA,
                                                    B_BLOCK_SIZE, KVP,
                                                    P_OPT | XOPT | O_PSPLIT, 1>),
                           grid, dim3(P_NWARPS * 32), 0, s, *a);
        CHK4();
        // Two rows a block, the wave form from 256 rows, as the windowed decode merge takes them.
        return r4d_prefill_combine<B_HEAD_DIM, 2, 256>(a, splits, P_TILE, s);
    }
    hipLaunchKernelGGL((r4d_attn_prefill_kernel<P_NWARPS, P_TILE, B_HEAD_DIM, B_GQA,
                                                B_BLOCK_SIZE, KVP, P_OPT | XOPT, 1>),
                       grid, dim3(P_NWARPS * 32), 0, s, *a);
    CHK4();
    return 0;
}

// Test hooks (r4d_selftest), not plugin entries: the split law at this geometry and the split
// count this unit's last prefill launch used.
extern "C" int r4d_attn_prefill_h128_gqa8w_splits(int q_len, int total_q, int num_seqs,
                                                  int kv_heads, int max_ctx) {
    return r4d_prefill_splits_law(P_BQ, P_TILE, q_len, total_q, num_seqs, kv_heads, max_ctx,
                                  r4d_prefill_wgps());
}
extern "C" int r4d_attn_prefill_h128_gqa8w_last_splits(void) { return g_prefill_last_splits; }

extern "C" int r4d_attn_prefill_h128_gqa8w_i8kv(const R4DArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa8w<0, O_KVI8>(a, s);
}
extern "C" int r4d_attn_prefill_h128_gqa8w_bf16kv(const R4DArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa8w<1>(a, s);
}

/* Prefill RadArgs wrappers; the int8 cache's token row is 2 * 128 + 4 bytes. The decode wrappers
 * are in r4d_attn_paged_h256_gqa6.hip beside decode_common. */
// The split's f32 partials at declare (r4d_prefill_scratch); a windowed launch now splits too,
// so this is no longer 0 for window > 0. Both prefill rows in r4d_rows.cpp register these
// hooks with RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT, so the engine sizes the partial region at
// declare and r4d_prefill_splits can return > 1 when the launch under-fills the card.
extern "C" int64_t r4d_rad_attn_prefill_h128_gqa8w_i8_scratch(const RadArgs* a) {
    return r4d_prefill_scratch(a, B_HEAD_DIM, 2LL * B_HEAD_DIM + 4, P_BQ, P_TILE);
}
extern "C" int64_t r4d_rad_attn_prefill_h128_gqa8w_bf16_scratch(const RadArgs* a) {
    return r4d_prefill_scratch(a, B_HEAD_DIM, 2LL * B_HEAD_DIM, P_BQ, P_TILE);
}
extern "C" int r4d_rad_attn_prefill_h128_gqa8w_i8(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged_row(a, &r, B_HEAD_DIM, 2 * B_HEAD_DIM + 4);
    if (rc != RAD_OK) return rc;
    r.splits = r4d_prefill_splits(a, &r, P_BQ, P_TILE);
    return r4d_attn_prefill_h128_gqa8w_i8kv(&r, (hipStream_t)s);
}
extern "C" int r4d_rad_attn_prefill_h128_gqa8w_bf16(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged(a, &r, B_HEAD_DIM);
    if (rc != RAD_OK) return rc;
    r.splits = r4d_prefill_splits(a, &r, P_BQ, P_TILE);
    return r4d_attn_prefill_h128_gqa8w_bf16kv(&r, (hipStream_t)s);
}
