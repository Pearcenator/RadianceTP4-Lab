// R4D attention dispatch for Muse Glimmer 1.5's sliding-window layers at decode and verify heights:
// head_dim 128, 16 queries per KV head (32 query heads over 2), window 2048. The h256/gqa6 decode
// templates with WIN = 1, as r4d_attn_paged_h128_gqa8w.hip, at gqa 16 and up to sixteen waves.
//
// Decode only (q_len * gqa <= 256: a plain decode and a DFlash2 verify of 15 drafts). Longer
// queries keep the windowed kernel of r4d_attn_paged_window.hip, whose WMMA form takes them from
// 64 rows. Before these rows a verify of the window layers ran that file's scalar form: two query
// positions a workgroup, scalar dot products, the window's keys read once per position pair. Here
// one workgroup holds all sixteen positions of one KV head on the matrix cores, as the full layers'
// gqa-16 decode (r4d_attn_paged_h128_gqa16.hip) does, and the window bounds the tiles it walks.
//
// window >= 1 only; the rows say so. Same masking as the windowed kernel: causal row i at position
// p sees keys p - window + 1 .. p; non-causal, |p - j| < window. The walk starts at the tile
// holding row 0's first window key, so it never reads a recycled block below the window.
#include "r4d.h"
#include "r4d_common.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
using std::max;
// The decode kernel uses helpers from the prefill unit, so prefill is included first. Nothing here
// instantiates r4d_attn_prefill_kernel.
#include "r4d_attn_prefill_h256_gqa6.hip"
#include "r4d_attn_decode_h256_gqa6.hip"

#define B_HEAD_DIM   128
#define B_GQA         16
#define B_TILE        16            // decode: r4d_decode_launch_win (r4d_attn_decode_h256_gqa6.hip)
#define B_MAX_ROWS   256            // sixteen waves: q_len <= 16
// The full layers' gqa-16 decode set (r4d_attn_paged_gqa8.hip, G8_D_OPT) plus O_KRAW for the bf16
// cache: the DFlash2 drafter's windowed set (r4d_attn_paged_h128_gqa4.hip, B_OPT). The int8 cache
// drops O_KRAW (K is widened a fragment at a time), which leaves exactly the full layers' set.
#define B_OPT  20207163

// Split law at sixteen waves (a verify of 9 to 16 rows): 64 workgroups total, one round on the
// 64-CU gfx1201 (one 16-wave workgroup a CU; VGPR use leaves no room for a second resident
// workgroup, so more workgroups only queue a second round at twice the partial traffic). The
// window bounds the walk (2048 keys, 129 tiles at a 16-row verify), so more segments buy a
// shorter walk at the cost of more partials to write and merge: 32 segments at 16 rows x 32 heads
// is 3.5 MB of partials, 64 is 5.8 MB. The count is chosen divisor-clean (below) so every
// launched segment is live: a plain `64 / units` cap left trailing segments empty -- at c=1,
// 32 segments of ceil(129/32)=5 tiles cover only 26 segments, the last six workgroups returning
// early and the merge reading 26 partials. Fewer rows keep the windowed legs' law
// (r4d_decode_splits_win). RADIANCE_R4D_WIN_SPLITS=N (1..64, read once a process) pins the count
// for timing runs; a tuned `splits` still wins over both.
//
// Window + split-KV safety (decode, unlike the prefill kernel's static_assert(!SPLIT || !WIN)):
// the body partitions tiles from the window floor tb = wlo0 / TILE (row 0's first window tile),
// so a segment never reads below the window; per-row masking (kbase >= wlo, kbase <= klimit)
// intersects each segment with the row's own [pos - window + 1, pos]. A segment with no live key
// for a row still writes a partial: m = -3.0e38f, l = 0, zero accumulator, which the merge
// treats as weight 0 (mm <= -3.0e38f) and drops from the LSE sum (tot > 0 guard) -- no NaN/Inf.
// The merge reads exactly ceil(neff / tps) segments, the same set the kernel writes; a shallow
// context (neff < span tiles) leaves trailing segments unwritten but also unread.
static constexpr int kG16wMaxSplits = 64;   // the vectorised merge's limit

static int g16w_env_splits() {
    static const int v = [] {
        const char* e = std::getenv("RADIANCE_R4D_WIN_SPLITS");
        if (!e || !e[0]) return 0;
        char* end = nullptr;
        const long n = std::strtol(e, &end, 10);
        if (*end || n < 1 || n > kG16wMaxSplits) {
            std::fprintf(stderr, "[r4d] RADIANCE_R4D_WIN_SPLITS='%s' ignored: want 1..%d\n", e,
                         kG16wMaxSplits);
            return 0;
        }
        std::fprintf(stderr, "[r4d] RADIANCE_R4D_WIN_SPLITS=%ld: the gqa-16 windowed decode takes "
                             "%ld segments\n", n, n);
        return (int)n;
    }();
    return v;
}

static inline int r4d_decode_splits_g16w(const R4DArgs* a) {
    if (a->splits > 0) return a->splits;
    if (const int f = g16w_env_splits()) return f;
    if (a->q_len * B_GQA <= 128) return r4d_decode_splits_win(a, B_TILE);
    const int span  = (a->window > 0 && a->window + a->q_len < a->max_ctx)
                    ? a->window + a->q_len : a->max_ctx;
    const int tiles = (span + B_TILE - 1) / B_TILE;
    const int units = std::max(1, a->kv_heads * a->num_seqs);
    if (tiles < 2) return 1;
    // Divisor-clean: pick the tiles-per-segment tps (at least 2, so a segment always has work)
    // that brings the segment count closest to the 64-workgroup target without exceeding it,
    // then take s = ceil(tiles / tps). Every segment then starts below ntl for a full window
    // span, and the merge's ceil(neff / tps) count matches the kernel's written set.
    const int target = std::max(1, 64 / units);
    int tps = (tiles + target - 1) / target;
    if (tps < 2) tps = 2;
    int s = (tiles + tps - 1) / tps;
    if (s > kG16wMaxSplits) s = kG16wMaxSplits;
    return s < 1 ? 1 : s;
}

// The launch with the law's count in R4DArgs::splits, which r4d_decode_launch_win's own law
// returns as given.
template <int OPT, int KVP>
static int g16w_launch(const R4DArgs* a, hipStream_t s) {
    R4DArgs r = *a;
    r.splits = r4d_decode_splits_g16w(a);
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, OPT, KVP, B_MAX_ROWS>(&r, s);
}

extern "C" long r4d_attn_decode_h128_gqa16w_scratch_bytes(const R4DArgs* a) {
    return r4d_decode_scratch(a, r4d_decode_splits_g16w(a), B_OPT);
}

// The int8 cache: K is widened from the paged cache a fragment at a time, so without the one-round
// raw K loads.
extern "C" int r4d_attn_decode_h128_gqa16w_i8kv(const R4DArgs* a, hipStream_t s) {
    return g16w_launch<(B_OPT & ~O_KRAW) | O_KVI8, 0>(a, s);
}
extern "C" int r4d_attn_decode_h128_gqa16w_bf16kv(const R4DArgs* a, hipStream_t s) {
    return g16w_launch<B_OPT, 1>(a, s);
}
