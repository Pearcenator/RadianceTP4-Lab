/* Absorbed MLA with a per-head sink logit (Hy4-flash): mla_attn_paged_sink (a paged latent cache,
 * one table a sequence, a sliding window counting the row's own token or none) and
 * mla_attn_sel_sink (a per-row table and length: the indexer's selection). Cache row of a token:
 * [latent 512 | rotated key 64] bf16, or the int8 latent row a store of the same geometry writes
 * ([512 codes | 4 scales] rotated | 64 rope columns, r4d_row_i8.h), which this reads when the op
 * declares `kv_dtype i8` and dequantises into the LDS tile at the load. Design:
 *
 * The kernel is attend_rows (r4d_mla.hip) with three changes: the rotary columns join the score
 * (one more WMMA a wave a chunk), the token range has a window lower bound, and the sink joins the
 * softmax once, at the store of an unsplit launch or in the merge of a split one. The sink-in-reduce
 * rule follows vLLM's rocm_aiter_mla_sparse.py (@820fce0d, Apache-2.0): the splits' partials are
 * relative to their own maxima, the merge reads all maxima first, and the sink is applied after the
 * merge, never per split. The code is new.
 *
 * Workgroup: one query row and HG groups of sixteen heads, four waves a group. Scores are
 * S^T = K Q^T: tokens are the WMMA rows, heads the columns, so a head's running maximum and
 * denominator live in its lane. Wave `quarter` of a group takes latent columns
 * [128 quarter, 128 quarter + 128) and rotary columns [16 quarter, 16 quarter + 16); the four
 * partial dots meet in LDS and every wave adds them in the order 0, 1, 2, 3, so all four hold the
 * same scores. P goes to the value product as bf16 high part plus bf16 remainder. The next chunk's
 * keys are fetched into registers while the current one is multiplied; two barriers a chunk, or
 * three with one key buffer (`kb` 1: half the LDS for a second workgroup a WGP).
 *
 * The stable law (anchored at the row's first visible key): a row's range
 * [lo, hi) is cut into slots of 64 tokens with a window and of 128 at window 0 and in the selection
 * form, slot j = [lo + SC j, lo + SC (j + 1)), each walked in 16-token chunks from its start. The
 * law has sink_law() slots (8 at a window of 512, kMaxSplits at window 0 and in the selection form),
 * the last one taking whatever lies past it. At window 0 and in the selection form lo is 0, so the
 * grid is absolute there. (perf.md's absolute grid for a window -- slots at multiples of 64 of the
 * sequence -- was built and measured: on the card under the engine a verify row then did not give
 * the decode row's bytes, although the emulator and r4d_selftest found the launch row-exact; the
 * lo-anchored grid does, and is the old split's at a full window. See notes/wp16s.md.)
 * The slots holding a visible key fold in ascending order
 * (the first copied, each later one acc * exp(acc_m - m') + part * exp(part_m - m')), then the sink
 * joins once. So a row's bytes are a function of its own operands, the cache it sees and the op's
 * parameters: not of M, the launch's other rows, HG, the form, the slots a launch needs (the
 * table's width bounds them) or the number of streams. A verify of k + 1 rows of any number of
 * streams gives the single-row decode at each position bit for bit, and the paged form at window 0
 * equals the selection form over a table listing the same pages in order (both anchor at 0).
 *
 * Two forms run the law. The split form (up to the form's row cap: kRowsWindow / kRowsFull for
 * `stable 0`, kRowsStableWindow / kRowsStableFull for `stable 1`): a workgroup a slot, the partial
 * (relative to its own maximum) to the scratch, merge_sink folds them. The fused form (more rows,
 * `stable 1`): one workgroup walks the row's chunks as the unsplit pass does and at
 * each super-chunk boundary folds the slot's state into an accumulator a row in the scratch with
 * the merge's arithmetic (sink_fold, explicit fmaf), so the bytes are the split form's without its
 * partials' traffic (8 or 20 of them a row and head). The order of the vLLM-style merge (every
 * maximum first) is not used: it cannot be computed in one pass.
 *
 * `stable 1` (the plugin's decode-class instance) always runs the law and refuses a launch whose
 * scratch does not hold the fused form's accumulator (RAD_E_SCRATCH); the scratch hook sizes the
 * split form's partials up to the cap and the accumulator for every row of the declared M.
 * `stable 0` (default; prefill rows) runs the split form up to the cap when the scratch holds it,
 * and unsplit (one pass over the row's chunks, one running maximum) past that, which differs from
 * the law in the last place. */
#include <hip/hip_runtime.h>
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_gdn_wmma.h"
#include "r4d_keyed.h"
#include "r4d_rope.h"
#include "r4d_row_i8.h"        /* the int8 row: decode16, kRotScale, its geometry */
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace {
/* A partial: 512 values, max, den, padded to 16 bytes for the merge's vector loads. */
constexpr int D = 512, RD = 64, W = D + RD, PART = D + 4;
/* Row pitch of a staged token in LDS: 576 + 8, so consecutive rows do not share a bank pattern. */
constexpr int kPitch = W + 8;
/* Super-chunks: 64 tokens with a window, 128 at window 0 and in the selection form. A lone
 * workgroup takes about 1.8 us a 16-token chunk (gfx1201), so a decode row's time is the chunks of
 * one super-chunk; more of them cost the partials' write and merge. The merge holds kMaxSplits. */
constexpr int kShiftWindow = 6, kShiftFull = 7, kMaxSplits = 20;
/* The most rows a `stable 0` launch splits; past them the workgroups fill the card unsplit, which
 * is then also faster (measured: the window at 16 rows 79 us split against 68 unsplit, the
 * selection at 64 rows 362 against 269).
 *
 * `stable 1` (the plugin's decode-class instance) splits to its own, larger cap: its rows are the
 * decode-class ones, and a speculative step (c4-c8 DFly2) asks for 17 to 48 of them, where the
 * `stable 0` measurement above did not reach: one workgroup a row then walks the row's whole
 * range instead of the 4 chunks a slot. 48 rows is the widest such step today (max_seqs x
 * (max_spec + 1) = 8 x 6), and what it costs in scratch is in the scratch hook's note below. */
constexpr long kRowsWindow = 16, kRowsFull = 32, kRowsStableWindow = 48, kRowsStableFull = 48;
/* Table entries a split reads through LDS: a selection split of 128 tokens at block size 1. */
constexpr int kSpanPages = 160;
/* Page-union pairing (`mla_sink_sel_pair`) for unsplit selection prefill at heads == 8, bs == 4:
 * pairs 2 adjacent query rows x 8 heads = 16 active WMMA columns (100% WMMA N-fill vs 50%
 * unpaired) and deduplicates shared selected pages via an open-addressed LDS hash table.
 * Hy4.1 Flash sparse layers have blocks = 512 <= kSelUnionBlocks = 520. */
constexpr int kSelUnionBlocks = 520;
constexpr int kSelUnionSlots = 1024;
constexpr int kSelMaxUnion = 2 * kSelUnionBlocks;
constexpr int kRopePitch = RD + 8; /* 72 bf16 (144 B): 16-byte aligned, bank-conflict free */
constexpr float kLog2E = 1.4426950408889634f;
/* Fuse merge_sink into the last-arriving split block for M <= 32 (at most 32 * 4 = 128
 * (row, head-group) counters <= kMaxMlaSinkCtr; the LAST_REDUCE counter index is
 * r * gridDim.y + blockIdx.y < rows * grid_y <= kMaxMlaSinkCtr, and the keyed block is
 * allocated at exactly kMaxMlaSinkCtr counters, so no OOB). The host gate below still
 * requires rows * grid_y <= kMaxMlaSinkCtr, so rows 25..32 only fuse when grid_y <= 4. */
constexpr int kMaxMlaSinkRows = 32;
constexpr int kMaxMlaSinkCtr  = 128;

struct SinkMeta {
    long qr, qh, rr, rh, kp, kt, bp, bc, lp, orr, oh, ss;
    /* rot: not a stride -- the cache's latent columns are the rotated ones (`kv_rot wht128`), so
     * the out columns leave the epilogue un-rotated, 0 when they are not. It sits with
     * the longs only so that the struct stays a multiple of 8 bytes (the ints and floats below are
     * 92 bytes together); nothing else reads it as an offset. */
    long rot;
    /* pos: the rotary's positions (`rope_pos`, [plane, rows] or [rows]) when the fragment is turned
     * here, null when q_rope arrives rotated. rope: 1 when it is -- the caller passes the raw
     * projection and the sink applies rope's own rotation, which is why no `rope` launch is needed
     * for these rows. theta / rscale / mode / n_sec / s0..s2 are rope's, and plane its component
     * pitch (0 for one-component positions). */
    const int* pos;
    double theta;
    /* splits: the launch's slots (grid z, the partial pitch; 1 = unsplit), law: the law's slot
     * count, sc_shift: log2 of the super-chunk, fused: an unsplit launch that still runs the law
     * (one workgroup walks the row's slots in order and folds each into an accumulator in the
     * scratch as merge_sink folds the partials). row0: the absolute row the launch's row 0 stands
     * for -- 0 for a whole step, the piece's offset for the pipelined prefill's first piece (a
     * piece at rows [row0, row0 + rows) of a one-sequence step is asked for its queries' absolute
     * positions, which `used - qlen + i` cannot give: that is the last qlen rows' formula). */
    int rows, heads, seqs, blocks, bs, bs_shift, pages, splits, law, sc_shift, fused, window, row0;
    int rope, plane, mode, n_sec, s0, s1, s2;
    float scale, rscale;
};
static_assert(sizeof(SinkMeta) == 13 * 8 + 8 + 8 + 20 * 4 + 2 * 4, "SinkMeta is a kernel argument "
              "by value and carries no padding");

/* r4d_mla_sink_pin_form: 0 the launcher's rule, 1 sixteen heads a workgroup, 2 thirty-two, 3 the
 * element-wise key load, 4 unsplit (not the law), 5 sixty-four heads a workgroup, 6 the fused
 * form (the law in one workgroup a row). A test hook (r4d_selftest, r4d_emu); nothing else sets it. */
int g_sink_form = 0;

__device__ __forceinline__ int sink_seq(const int* cu, int seqs, int r) {
    int s = 0;
    while (s + 1 < seqs && cu[s + 1] <= r) ++s;
    return s;
}

/* The visible token range of row r and the table row it reads. */
template <bool SEL>
__device__ __forceinline__ void sink_range(const int* used, const int* cu, const int* len,
                                           const SinkMeta& m, int r, int& lo, int& hi, int& trow) {
    const int cap = m.blocks * m.bs;
    if constexpr (SEL) {
        lo = 0;
        hi = min(max(len[(long)r * m.lp], 0), cap);
        trow = r;
    } else {
        const int s = sink_seq(cu, m.seqs, r);
        const int qlen = cu[s + 1] - cu[s], i = r - cu[s];
        const long p = (long)used[s] - qlen + i + m.row0;
        const long top = p + 1 < 0 ? 0 : p + 1 < cap ? p + 1 : cap,
                   bottom = m.window > 0 && p + 1 - m.window > 0 ? p + 1 - m.window : 0;
        hi = (int)top;
        lo = (int)(bottom < top ? bottom : top);
        trow = s;
    }
}

/* The law's merge, shared by merge_sink and the fused form so both give the same bytes: slots with
 * a visible key folded in ascending order into (acc_m, acc_d, acc), the first one copied, each later
 * one by acc = acc * exp(acc_m - m') + part * exp(part_m - m'), m' = max(acc_m, part_m); explicit
 * fmaf so no contraction choice of the compiler differs between the two kernels. */
struct SinkFold {
    float a, b, m;
};
__device__ __forceinline__ SinkFold sink_fold(float acc_m, float part_m) {
    const float mn = fmaxf(acc_m, part_m);
    return { expf(acc_m - mn), expf(part_m - mn), mn };
}
/* The sink once at the end: shift to max(m, sink) as libref does, so a sink far above every score
 * cannot overflow. No visible key gives zero, sink or not. */
__device__ __forceinline__ float sink_inv(float m, float d, float sink) {
    if (!(d > 0)) return 0;
    const float top = fmaxf(m, sink), c = expf(m - top);
    return c / fmaf(d, c, expf(sink - top));
}

/* Fast base-2 exponential and matching sink normalisation for unsplit `stable 0` prefill paths.
 * `m_l2e` is the running maximum already scaled by log2(e). */
__device__ __forceinline__ float sink_ex2(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}
__device__ __forceinline__ float sink_inv_l2e(float m_l2e, float d, float sink) {
    if (!(d > 0)) return 0;
    const float s_l2e = sink * kLog2E;
    const float top = fmaxf(m_l2e, s_l2e), c = sink_ex2(m_l2e - top);
    return c / fmaf(d, c, sink_ex2(s_l2e - top));
}

/* Pack eight FP32 probabilities into bf16 high (truncated) + bf16 low (RNE residual) dwords using
 * whole-register v_perm_b32 (avoids 16-bit half-register stalls on LLVM 22/24). */
__device__ __forceinline__ void sink_pack_p_bf16(const float (&p)[8], uint32_t (&phi)[4],
                                                 uint32_t (&plo)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float p0 = p[2 * i], p1 = p[2 * i + 1];
        const uint32_t u0 = __float_as_uint(p0) & 0xffff0000u;
        const uint32_t u1 = __float_as_uint(p1) & 0xffff0000u;
        phi[i] = bf16_pack_hi(u0, u1);
        plo[i] = bf16x2_rne(p0 - __uint_as_float(u0), p1 - __uint_as_float(u1));
    }
}

/* Raw signed int8 [-128..127] -> bf16 pair. Every 8-bit integer is exact in bf16 (7 mantissa
 * bits, zero low-16 bits), so no rounding is needed; the block's f32 scale is applied once per
 * wave quarter in QK (after the 8 latent WMMAs) and folded into P before PV. */
__device__ __forceinline__ uint32_t i8x2_to_bf16x2(int8_t a, int8_t b) {
    return bf16_pack_hi(__float_as_uint((float)a), __float_as_uint((float)b));
}

__device__ __forceinline__ v8bf i8_frag(const uint4 (*ks)[32], int piece, int lane) {
    const int t = lane & 15;
    const int swiz = piece ^ (t & 7);
    const uint32_t* p = (const uint32_t*)&ks[t][swiz];
    const int h = lane >> 4;
    const uint32_t w0 = p[h];
    const uint32_t w1 = p[h + 2];
    union {
        uint32_t w[4];
        v8bf f;
    } u;
    u.w[0] = i8x2_to_bf16x2((int8_t)(w0), (int8_t)(w0 >> 8));
    u.w[1] = i8x2_to_bf16x2((int8_t)(w0 >> 16), (int8_t)(w0 >> 24));
    u.w[2] = i8x2_to_bf16x2((int8_t)(w1), (int8_t)(w1 >> 8));
    u.w[3] = i8x2_to_bf16x2((int8_t)(w1 >> 16), (int8_t)(w1 >> 24));
    return u.f;
}

/* Transposed 16x16 fragment from XOR-swizzled raw int8 LDS `ks[16][32]` (0 bank conflicts).
 * Since ((k0 + 8 + e) & 7) == ((k0 + e) & 7), both halves share the same swizzled piece index. */
__device__ __forceinline__ v8bf i8_fragT(const uint4 (*ks)[32], int piece, int lane) {
    const int col = lane & 15;
    const int k0 = 4 * (lane >> 4);
    int8_t lo[4], hi[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int sw = piece ^ ((k0 + e) & 7);
        lo[e] = ((const int8_t*)&ks[k0 + e][sw])[col];
        hi[e] = ((const int8_t*)&ks[k0 + 8 + e][sw])[col];
    }
    union {
        uint32_t w[4];
        v8bf f;
    } u;
    u.w[0] = i8x2_to_bf16x2(lo[0], lo[1]);
    u.w[1] = i8x2_to_bf16x2(lo[2], lo[3]);
    u.w[2] = i8x2_to_bf16x2(hi[0], hi[1]);
    u.w[3] = i8x2_to_bf16x2(hi[2], hi[3]);
    return u.f;
}

__device__ __forceinline__ unsigned sel_union_slot(int page) {
    return ((unsigned)page * 2654435761u) >> 22;
}

__device__ __forceinline__ uint8_t sel_entry_mask(int idx, int live) {
    const int rem = live - idx * 4;
    return rem >= 4 ? (uint8_t)0xFu : (rem > 0 ? (uint8_t)((1u << rem) - 1u) : (uint8_t)0u);
}

/* The out site's rotated epilogue (`kv_rot wht128`): the lane's eight tiles of one 128-wide
 * block of its head's D=512 columns, already un-rotated in place (r4d_fwht_tile<8>, the layout this
 * site holds -- col = quarter * 128 + mt * 16 + 8 * (lane >> 4) + e), scaled by the inverse and
 * stored where the un-rotated epilogue stores. `live` is the slot's `den > 0`, so that a block no
 * visible key reached is zero rather than NaN. */
__device__ __forceinline__ void sink_out_rot(uint16_t* o, const v8f* v, int quarter, float vinv,
                                             int lane, bool live) {
#pragma unroll
    for (int mt = 0; mt < 8; ++mt)
#pragma unroll
        for (int e = 0; e < 8; ++e)
            o[quarter * 128 + mt * 16 + 8 * (lane >> 4) + e] =
                f32_to_bf16(live ? v[mt][e] * vinv : 0.f);
}

/* The prologue's reads that no op of a pass writes: the row's visible range, its table row, and the
 * block's slice of that table. In the paged form `used`, `cu` and `bt` are the host's (input
 * operands), so a chained block runs this in front of its wait, which then covers the dependent
 * reads -- the sequence, the used count, then the table. In the selection form `len` and the
 * table are qsa_select's, a kernel of the pass, so there the prologue stays behind the acquire. */
struct SinkPro {
    int lo, hi, trow;             /* the row's visible tokens, and the table row it reads */
    int begin, end;               /* that range as this slot cuts it */
    int first;                    /* the slot's first token */
    int first_block, span;        /* the table blocks the range touches, from `first_block` */
    bool spanned;                 /* they fit kSpanPages, so the prologue staged them in LDS */
    const int* table;             /* the row's table */
};

template <bool SEL>
__device__ __forceinline__ SinkPro sink_pro(const int* bt, const int* used, const int* cu,
                                            const int* len, const SinkMeta& m, int r) {
    SinkPro p;
    sink_range<SEL>(used, cu, len, m, r, p.lo, p.hi, p.trow);
    p.begin = p.lo;
    p.end = p.hi;
    const int split = blockIdx.z;
    if (m.splits > 1) {
        /* Slot `split` is the super-chunk [lo + SC split, lo + SC (split + 1)); the law's last
         * slot takes the rest of the range. */
        const long sc = (long)p.lo + ((long)split << m.sc_shift),
                   sc_end = sc + (1L << m.sc_shift);
        p.begin = sc < p.lo ? p.lo : sc < p.hi ? (int)sc : p.hi;
        if (split + 1 < m.law)
            p.end = sc_end < p.begin ? p.begin : sc_end < p.hi ? (int)sc_end : p.hi;
    }
    p.first = p.begin;
    p.table = bt + (long)p.trow * m.bp;
    p.first_block = p.begin >> m.bs_shift;
    p.span = p.begin < p.end ? ((p.end - 1) >> m.bs_shift) - p.first_block + 1 : 0;
    p.spanned = p.span <= kSpanPages;
    return p;
}

/* A split's whole table slice, where it fits, is read into LDS at once in the prologue: one table
 * round trip a workgroup instead of one every few chunks (a table read cold from memory otherwise
 * stalls the chunk that crosses into its next cache line). */
__device__ __forceinline__ void sink_spans(const SinkPro& p, const SinkMeta& m, int tid, int nt,
                                           int* span_pages) {
    if (p.begin < p.end && p.spanned)
        for (int i = tid; i < p.span; i += nt)
            span_pages[i] = p.table[(long)(p.first_block + i) * m.bc];
}

/* FUSED: the fused form (m.fused), its own instance so its accumulator's registers do not touch
 * the other forms' schedule. KB: key buffers in LDS (`kb` axis). 2 double-buffers the
 * fetched chunk so its store never waits for the chunk being read; 1 stores in place and costs a
 * third barrier a chunk, for half the LDS (a second workgroup a WGP). */
template <int HG, bool WIDE, bool KV8, bool SEL, bool FUSED, int KB = 2, bool LAST_REDUCE = false,
          bool SHARE = false>
__device__ __forceinline__ void mla_sink_rows_body(
    const uint16_t* q, const uint16_t* qrot, const uint16_t* kv, const int* bt, const int* used,
    const int* cu, const int* len, const float* sinks, uint16_t* out, float* scratch,
    unsigned* ctr, SinkMeta m, SinkPro pro, int* span_pages, float* p_share) {
    constexpr int NT = HG * 128;
    /* A staged piece is 16 bytes: eight bf16 columns of a bf16 row, or sixteen codes / eight bf16
     * rope columns of an int8 one (its 4 scales travel through row_scale, leaving 32 code + 8 rope
     * = 40 exact pieces, so 16 * 40 = 640 divides NT = 128 * 5 cleanly at HG = 1). */
    constexpr int kCodePieces = D / 16;
    constexpr int kRowPieces = KV8 ? (D + RD * 2) / 16 : W / 8;
    static_assert(!KV8 || (D % r4d_row_i8::kBlock == 0 && (RD * 2) % 16 == 0 &&
                           r4d_row_i8::rope_offset(D) % 16 == 0 &&
                           r4d_row_i8::row_elems((D + RD) / 2, RD) ==
                               r4d_row_i8::rope_offset(D) + RD * 2),
                  "int8 row layout must pack cleanly into 16-byte code and rope pieces");
    constexpr int kChunkPieces = 16 * kRowPieces;
    constexpr int LOADS = (kChunkPieces + NT - 1) / NT;
    static_assert(LOADS <= 32, "staged mask bits");
    static_assert(KB == 1 || KB == 2, "one key buffer or two");
    /* The buffer a chunk reads and the one its successor is stored into: the same buffer when
     * there is only one, hence the mask on the chunk's slot index. */
    constexpr int KMASK = KB - 1;
    __shared__ __align__(16) uint16_t keys[KB][16 * kPitch];
    /* The int8 row's four block scales a token, two chunks ahead with its row: the piece that
     * carries them belongs to the thread that loads it, and the code pieces that need them belong
     * to other threads, so they wait in LDS rather than travel in registers. They stay two slots
     * under `kb` 1 as well: a slot is 256 bytes, and the in-place key store does not touch them. */
    __shared__ __align__(16) float row_scale[2][KV8 ? 16 : 1][4];
    __shared__ __align__(32) float partial[HG * 4][32 * 8];
    __shared__ int visible[2][16];
    __shared__ long rows_at[2][16];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, quarter = wave & 3,
              group = wave >> 2, r = blockIdx.x, split = blockIdx.z;
    const int head = blockIdx.y * 16 * HG + group * 16 + (lane & 15);
    const bool mine = head < m.heads;
    /* The selection form's prologue reads a kernel of this pass, so it runs here, behind the
     * acquire, and fills its slice the same way the paged form's wrapper did. */
    if constexpr (SEL) {
        pro = sink_pro<SEL>(bt, used, cu, len, m, r);
        sink_spans(pro, m, tid, NT, span_pages);
        lds_barrier();
    }
    const int lo = pro.lo;
    const int begin = pro.begin, end = pro.end;
    const bool empty_slot = m.splits > 1 && begin >= end;
    if (empty_slot) {
        /* An empty slot: the merge skips it by its denominator and reads nothing else. */
        if (mine && !quarter && lane < 16) {
            float* dst = scratch + (((long)r * m.heads + head) * m.splits + split) * PART;
            dst[D] = -INFINITY;
            dst[D + 1] = 0;
        }
        /* Bare return only when !LAST_REDUCE (the last-reduce form falls through to the
         * LAST_REDUCE block below). Either way this is a __device__ body: the mla_sink_rows
         * wrapper calls r4d_chain_done() after the body returns, so a chained block always
         * counts exactly once -- the early return cannot skip it. */
        if constexpr (!LAST_REDUCE) return;
    }
    if (!empty_slot) {
    /* The 16-token chunks from the slot's first key; a slot is a whole number of them, so the
     * fused form's walk from `lo` meets every slot boundary at a chunk boundary. */
    const int first = pro.first;
    auto slot_of = [&](int token) { return min((token - lo) >> m.sc_shift, m.law - 1); };
    /* Query fragments: eight latent k-steps of the wave's quarter, one rotary. */
    v8bf query[9];
    {
        const uint16_t* qp =
            q + (long)r * m.qr + (long)(mine ? head : 0) * m.qh + quarter * 128 + 4 * (lane >> 4);
        const uint16_t* rp =
            qrot + (long)r * m.rr + (long)(mine ? head : 0) * m.rh + quarter * 16 + 4 * (lane >> 4);
#pragma unroll
        for (int s = 0; s < 9; ++s) {
            const uint16_t* src = s < 8 ? qp + s * 16 : rp;
            union {
                uint16_t h[8];
                v8bf f;
            } u;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                u.h[e] = mine ? src[e] : (uint16_t)0;
                u.h[4 + e] = mine ? src[8 + e] : (uint16_t)0;
            }
            query[s] = u.f;
        }
    }
    /* The rotary, on the fragment the lane already holds: rope_turn's angle and rope_body's two
     * expressions (r4d_rope.h), each rounded to bf16 exactly as the `rope` launch writes it to
     * q_rope, then packed. gptj's pair is adjacent, so a lane's eight rotary columns are four
     * pairs it owns; the launcher refuses the pairings whose partner is half a head away (no lane
     * holds both). With this the rows need no `rope` launch: the projection's raw columns are what
     * the operand holds, and the score sees the rotated ones. */
    if (m.rope) {
        const int sec[3] = { m.s0, m.s1, m.s2 };
        const uint32_t i0 = (uint32_t)(quarter * 16 + 4 * (lane >> 4)) >> 1;
        const uint32_t at = (uint32_t)r; /* this launch's row, as the operand gives them */
        union {
            uint16_t h[8];
            v8bf f;
        } u;
        u.f = query[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float cc, sn;
            /* The lane's columns are base + {0, 1, 2, 3} and base + {8, 9, 10, 11}: pairs
             * i0 + {0, 1, 4, 5}. */
            rope_turn(m.pos, at, i0 + (uint32_t)(e < 2 ? e : e + 2), RD, RD / 2, m.theta,
                      m.rscale, m.mode, sec, m.n_sec, (uint32_t)m.plane, RadYarn{}, RadLlama3{},
                      &cc, &sn);
            const float x0 = bf16_to_f32(u.h[2 * e]), x1 = bf16_to_f32(u.h[2 * e + 1]);
            u.h[2 * e] = f32_to_bf16(x0 * cc - x1 * sn);
            u.h[2 * e + 1] = f32_to_bf16(x0 * sn + x1 * cc);
        }
        query[8] = u.f;
    }
    const int* const table = pro.table;
    /* The cache offset of each token of a chunk, or -1 where nothing is visible, read from the
     * table two chunks ahead by sixteen lanes and passed through LDS, so a key load never waits
     * on a table load. */
    const int first_block = pro.first_block;
    const bool spanned = pro.spanned;
    auto token_at = [&](int token) -> long {
        if (token < begin || token >= end) return -1;
        const int block = token >> m.bs_shift;
        const int page = spanned ? span_pages[block - first_block] : table[(long)block * m.bc];
        return page >= 0 && page < m.pages
                   ? (long)page * m.kp + (long)(token & (m.bs - 1)) * m.kt
                   : -1;
    };
    uint4 staged[LOADS];
    unsigned staged_ok = 0;
    /* A row's four scales (the one 16-byte piece they are), read with the row's address two chunks
     * ahead. Zeros where the token is not visible: its codes are zero there too. */
    auto load_scale = [&](long row) -> float4 {
        float4 s = make_float4(0, 0, 0, 0);
        if (row >= 0)
            s = *(const float4*)((const uint8_t*)kv + row + r4d_row_i8::scales_offset(D));
        return s;
    };
    auto row_load_scale = [&](int slot, int token, long row) {
        if constexpr (KV8) *(float4*)row_scale[slot][token] = load_scale(row);
    };
    auto fetch = [&](int slot) {
#pragma unroll
        for (int j = 0; j < LOADS; ++j) {
            const int flat = tid + j * NT;
            if (LOADS * NT > kChunkPieces && flat >= kChunkPieces) continue;
            const int piece = flat % kRowPieces;
            const long row = rows_at[slot][flat / kRowPieces];
            /* The int8 row's scale piece is loaded by load_scale/row_load_scale; pieces [0..31]
             * are latent codes and [32..39] are rotary columns after the scales. */
            const bool ok = row >= 0;
            const long at =
                !ok ? 0
                    : KV8 ? row + (piece < kCodePieces
                                       ? piece * 16
                                       : r4d_row_i8::rope_offset(D) + (piece - kCodePieces) * 16)
                          : row + piece * 8;
            if constexpr (WIDE) {
                staged[j] = KV8 ? *(const uint4*)((const uint8_t*)kv + at)
                                : *(const uint4*)(kv + at);
                if (!ok) staged[j] = make_uint4(0, 0, 0, 0);
            } else {
                uint32_t w[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    w[i] = ok ? (uint32_t)kv[at + 2 * i] | (uint32_t)kv[at + 2 * i + 1] << 16 : 0u;
                staged[j] = make_uint4(w[0], w[1], w[2], w[3]);
            }
            staged_ok = ok ? staged_ok | 1u << j : staged_ok & ~(1u << j);
        }
    };
    /* `b` is the chunk's slot (the one the next chunk reads): the keys go to the buffer slot `b`
     * maps to, the visibility mask always to slot `b`. */
    auto stash = [&](int b) {
        const int slot = b & KMASK;
#pragma unroll
        for (int j = 0; j < LOADS; ++j) {
            const int flat = tid + j * NT;
            if (LOADS * NT > kChunkPieces && flat >= kChunkPieces) continue;
            const int token = flat / kRowPieces, piece = flat % kRowPieces;
            if constexpr (KV8) {
                /* The codes are the row's first D bytes, sixteen a piece, and they land where the
                 * bf16 row's eight columns would: `scale * code` as bf16, the rotated value the
                 * store put there, so the tile below is read the same way for both rows. */
                if (piece < kCodePieces) {
                    uint4 lo, hi;
                    r4d_row_i8::decode16(staged[j], row_scale[b][token][piece >> 3], lo, hi);
                    uint16_t* const dst = keys[slot] + token * kPitch + piece * 16;
                    *(uint4*)dst = lo;
                    *(uint4*)(dst + 8) = hi;
                } else {
                    /* The rope columns, 16 bytes a piece: copied as they arrived. */
                    *(uint4*)(keys[slot] + token * kPitch + D + (piece - kCodePieces) * 8) =
                        staged[j];
                }
            } else {
                *(uint4*)(keys[slot] + token * kPitch + piece * 8) = staged[j];
            }
            if (!piece) visible[b][token] = (int)(staged_ok >> j & 1u);
        }
    };
    v8f value[8];
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) value[mt] = (v8f){ 0 };
    float run_max = -INFINITY, run_den = 0;
    /* The fused form's accumulator: the row's (head's) maximum and denominator in registers, its
     * 512 values in the scratch, each lane reading back only what it wrote. */
    float acc_m = -INFINITY, acc_d = 0;
    float* const acc = scratch + ((long)r * m.heads + (mine ? head : 0)) * PART;
    auto fold = [&]() {
        if (run_den > 0 && mine) {
            if (!(acc_d > 0)) {
                acc_m = run_max;
                acc_d = run_den;
#pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    float* const to = acc + quarter * 128 + 8 * (lane >> 4) + mt * 16;
                    *(float4*)to = make_float4(value[mt][0], value[mt][1], value[mt][2], value[mt][3]);
                    *(float4*)(to + 4) =
                        make_float4(value[mt][4], value[mt][5], value[mt][6], value[mt][7]);
                }
            } else {
                /* Every load first (the chunk's staged registers are dead here), then the folds. */
                float4 old[16];
                const float* const at = acc + quarter * 128 + 8 * (lane >> 4);
#pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    old[2 * mt] = *(const float4*)(at + mt * 16);
                    old[2 * mt + 1] = *(const float4*)(at + mt * 16 + 4);
                }
                const SinkFold f = sink_fold(acc_m, run_max);
                acc_d = fmaf(run_den, f.b, acc_d * f.a);
                acc_m = f.m;
#pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    float4 lo4 = old[2 * mt], hi4 = old[2 * mt + 1];
                    lo4.x = fmaf(value[mt][0], f.b, lo4.x * f.a);
                    lo4.y = fmaf(value[mt][1], f.b, lo4.y * f.a);
                    lo4.z = fmaf(value[mt][2], f.b, lo4.z * f.a);
                    lo4.w = fmaf(value[mt][3], f.b, lo4.w * f.a);
                    hi4.x = fmaf(value[mt][4], f.b, hi4.x * f.a);
                    hi4.y = fmaf(value[mt][5], f.b, hi4.y * f.a);
                    hi4.z = fmaf(value[mt][6], f.b, hi4.z * f.a);
                    hi4.w = fmaf(value[mt][7], f.b, hi4.w * f.a);
                    *(float4*)(acc + quarter * 128 + 8 * (lane >> 4) + mt * 16) = lo4;
                    *(float4*)(acc + quarter * 128 + 8 * (lane >> 4) + mt * 16 + 4) = hi4;
                }
            }
        }
        run_max = -INFINITY;
        run_den = 0;
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) value[mt] = (v8f){ 0 };
    };
    int slot = slot_of(first);
    if (begin < end) {
        /* The slice is in LDS: the wrapper's fill synced, or SEL's above did. */
        if (tid < 32) {
            const long row = token_at(first + tid);
            rows_at[tid >> 4][tid & 15] = row;
            row_load_scale(tid >> 4, tid & 15, row);
        }
        lds_barrier();
        fetch(0);
        stash(0);
    }
    lds_barrier();
    int buf = 0;
    for (int start = first; begin < end && start < end; start += 16) {
        if (FUSED && slot_of(start) != slot) {
            fold();
            slot = slot_of(start);
        }
        const bool more = start + 16 < end;
        if (more) fetch(buf ^ 1);
        long ahead = -1;
        [[maybe_unused]] float4 ahead_sc = make_float4(0, 0, 0, 0);
        if (tid < 16) {
            if (start + 32 < end) {
                ahead = token_at(start + 32 + tid);
                if constexpr (KV8) ahead_sc = load_scale(ahead);
            }
        }
        const uint16_t* tile = keys[buf & KMASK];
        v8f dot = { 0 };
#pragma unroll
        for (int s = 0; s < 8; ++s)
            dot = mma(frag(tile, kPitch, 0, quarter * 128 + s * 16, lane), query[s], dot);
        dot = mma(frag(tile, kPitch, 0, D + quarter * 16, lane), query[8], dot);
        *(v8f*)&partial[wave][lane * 8] = dot;
        lds_barrier();
        v8f score = quarter == 0 ? dot : *(const v8f*)&partial[group * 4][lane * 8];
#pragma unroll
        for (int k = 1; k < 4; ++k)
            score += k == quarter ? dot : *(const v8f*)&partial[group * 4 + k][lane * 8];
        float chunk_max = -INFINITY;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            score[e] = visible[buf][8 * (lane >> 4) + e] ? score[e] * m.scale : -INFINITY;
            chunk_max = fmaxf(chunk_max, score[e]);
        }
        chunk_max = fmaxf(chunk_max, swap16(chunk_max));
        const float next_max = fmaxf(run_max, chunk_max);
        const float alpha = isfinite(next_max) ? expf(run_max - next_max) : 1;
        float p[8], sum = 0;
        if constexpr (SHARE) {
            /* Prefill: the four quarter waves of a head group hold the same scores, so each
             * computes two of the eight probabilities and all four reload the exact f32 values
             * after one barrier. The arithmetic and sum order are unchanged. */
            float pe0, pe1;
            const int e0 = quarter << 1;
            switch (quarter) {
            case 0:
                pe0 = isfinite(score[0]) ? expf(score[0] - next_max) : 0;
                pe1 = isfinite(score[1]) ? expf(score[1] - next_max) : 0;
                break;
            case 1:
                pe0 = isfinite(score[2]) ? expf(score[2] - next_max) : 0;
                pe1 = isfinite(score[3]) ? expf(score[3] - next_max) : 0;
                break;
            case 2:
                pe0 = isfinite(score[4]) ? expf(score[4] - next_max) : 0;
                pe1 = isfinite(score[5]) ? expf(score[5] - next_max) : 0;
                break;
            default:
                pe0 = isfinite(score[6]) ? expf(score[6] - next_max) : 0;
                pe1 = isfinite(score[7]) ? expf(score[7] - next_max) : 0;
                break;
            }
            p_share[(group * 8 + e0) * 32 + lane] = pe0;
            p_share[(group * 8 + e0 + 1) * 32 + lane] = pe1;
            lds_barrier();
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                p[e] = p_share[(group * 8 + e) * 32 + lane];
                sum += p[e];
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                p[e] = isfinite(score[e]) ? expf(score[e] - next_max) : 0;
                sum += p[e];
            }
        }
        /* Both halves add tokens 0-7 before 8-15, so the sixteen lanes of a head agree. */
        const float other = swap16(sum);
        run_den = run_den * alpha + (lane < 16 ? sum + other : other + sum);
        run_max = next_max;
        /* A B fragment's lane holds its head's tokens 0-3 and 8-11 (lanes 0-15) or 4-7 and 12-15
         * (16-31); a score lane holds 0-7 or 8-15. Each half sends the other the four it needs. */
        uint32_t phi[4], plo[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t h0 = f32_to_bf16(p[2 * i]), h1 = f32_to_bf16(p[2 * i + 1]);
            phi[i] = (uint32_t)h0 | (uint32_t)h1 << 16;
            plo[i] = (uint32_t)f32_to_bf16(p[2 * i] - bf16_to_f32(h0)) |
                     (uint32_t)f32_to_bf16(p[2 * i + 1] - bf16_to_f32(h1)) << 16;
        }
        const bool low = lane < 16;
        const uint32_t phi0 = phi[0], phi1 = phi[1], phi2 = phi[2], phi3 = phi[3];
        const uint32_t plo0 = plo[0], plo1 = plo[1], plo2 = plo[2], plo3 = plo[3];
        const uint32_t hx0 = r4d_xor_lane_u32<16>(low ? phi2 : phi0),
                       hx1 = r4d_xor_lane_u32<16>(low ? phi3 : phi1),
                       lx0 = r4d_xor_lane_u32<16>(low ? plo2 : plo0),
                       lx1 = r4d_xor_lane_u32<16>(low ? plo3 : plo1);
        union {
            uint32_t w[4];
            v8bf f;
        } ph, pl;
        ph.w[0] = low ? phi0 : hx0;
        ph.w[1] = low ? phi1 : hx1;
        ph.w[2] = low ? hx0 : phi2;
        ph.w[3] = low ? hx1 : phi3;
        pl.w[0] = low ? plo0 : lx0;
        pl.w[1] = low ? plo1 : lx1;
        pl.w[2] = low ? lx0 : plo2;
        pl.w[3] = low ? lx1 : plo3;
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            const auto v = fragT(tile, kPitch, quarter * 128 + mt * 16, 0, lane);
            value[mt] *= alpha;
            value[mt] = mma(v, ph.f, value[mt]);
            value[mt] = mma(v, pl.f, value[mt]);
        }
        if (more) {
            /* One buffer: every wave's reads of the chunk are done before it is overwritten. */
            if constexpr (KB == 1) lds_barrier();
            stash(buf ^ 1);
        }
        if (tid < 16) {
            rows_at[buf][tid] = ahead;
            if constexpr (KV8) *(float4*)row_scale[buf][tid] = ahead_sc;
        }
        lds_barrier();
        buf ^= 1;
    }
    /* fold() runs for every lane -- one without a head folds nothing -- so that the rotated
     * epilogue's barrier below is reached by the whole block. */
    if (FUSED) fold();
    /* The rotated epilogue's half-wave exchange reads the other half of the lane's block, which is
     * the partner lane's fold: publish the folds first. m.rot and FUSED are uniform in the block. */
    if (FUSED && m.rot) lds_barrier();
    if (mine) {
        if (FUSED) {
            const float inv = sink_inv(acc_m, acc_d, sinks[(long)head * m.ss]);
            uint16_t* const o = out + (long)r * m.orr + (long)head * m.oh;
            if (m.rot) {
                v8f v[8];
#pragma unroll
                for (int mt = 0; mt < 8; ++mt)
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        v[mt][e] = acc[quarter * 128 + mt * 16 + 8 * (lane >> 4) + e];
                r4d_fwht_tile<8>(v, lane);
                sink_out_rot(o, v, quarter, inv * r4d_row_i8::kRotScale, lane, acc_d > 0);
            } else {
#pragma unroll
                for (int mt = 0; mt < 8; ++mt)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int col = quarter * 128 + mt * 16 + 8 * (lane >> 4) + e;
                        o[col] = f32_to_bf16(acc_d > 0 ? acc[col] * inv : 0.f);
                    }
            }
        } else if (m.splits == 1) {
            /* The sink joins the softmax once (sink_inv). One slot: the law's bytes as well. */
            const float inv = sink_inv(run_max, run_den, sinks[(long)head * m.ss]);
            uint16_t* const o = out + (long)r * m.orr + (long)head * m.oh;
            if (m.rot) {
                r4d_fwht_tile<8>(value, lane);
                sink_out_rot(o, value, quarter, inv * r4d_row_i8::kRotScale, lane, true);
            } else {
#pragma unroll
                for (int mt = 0; mt < 8; ++mt)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int col = quarter * 128 + mt * 16 + 8 * (lane >> 4) + e;
                        o[col] = f32_to_bf16(value[mt][e] * inv);
                    }
            }
        } else {
            float* dst = scratch + (((long)r * m.heads + head) * m.splits + split) * PART;
#pragma unroll
            for (int mt = 0; mt < 8; ++mt)
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    dst[quarter * 128 + mt * 16 + 8 * (lane >> 4) + e] = value[mt][e];
            if (!quarter && lane < 16) {
                dst[D] = run_max;
                dst[D + 1] = run_den;
            }
        }
    }
    } /* !empty_slot */
    if constexpr (LAST_REDUCE) {
        __shared__ bool s_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int cidx = r * (int)gridDim.y + (int)blockIdx.y;
            const unsigned prev = __hip_atomic_fetch_add(&ctr[cidx], 1u, __ATOMIC_ACQ_REL,
                                                         __HIP_MEMORY_SCOPE_AGENT);
            s_last = (prev + 1u == (unsigned)m.splits);
        }
        __syncthreads();
        if (s_last) {
            if (tid == 0) {
                const int cidx = r * (int)gridDim.y + (int)blockIdx.y;
                __hip_atomic_store(&ctr[cidx], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#if defined(__GFX12__)
            asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#elif defined(__GFX10__) || defined(__GFX11__)
            asm volatile("s_gl1_inv\n\ts_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
#else
            asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
#endif
            const int t = tid & 127;
            for (int hh = 0; hh < 16; ++hh) {
                const int h = (int)blockIdx.y * 16 * HG + group * 16 + hh;
                if (h >= m.heads) break;
                const float* src = scratch + ((long)r * m.heads + h) * m.splits * PART;
                float4 val = make_float4(0, 0, 0, 0);
                float rm = -INFINITY, rden = 0;
                constexpr int kBatch = 4;
                for (int s0 = 0; s0 < m.splits; s0 += kBatch) {
                    float pm[kBatch], pd[kBatch];
                    float4 pv[kBatch];
#pragma unroll
                    for (int k = 0; k < kBatch; ++k) {
                        const int s = s0 + k;
                        if (s < m.splits) {
                            pm[k] = src[s * PART + D];
                            pd[k] = src[s * PART + D + 1];
                            pv[k] = pd[k] > 0 ? *(const float4*)(src + s * PART + 4 * t)
                                              : make_float4(0, 0, 0, 0);
                        }
                    }
#pragma unroll
                    for (int k = 0; k < kBatch; ++k) {
                        const int s = s0 + k;
                        if (!(s < m.splits && pd[k] > 0)) continue;
                        if (!(rden > 0)) {
                            rm = pm[k];
                            rden = pd[k];
                            val = pv[k];
                            continue;
                        }
                        const SinkFold f = sink_fold(rm, pm[k]);
                        rden = fmaf(pd[k], f.b, rden * f.a);
                        rm = f.m;
                        val.x = fmaf(pv[k].x, f.b, val.x * f.a);
                        val.y = fmaf(pv[k].y, f.b, val.y * f.a);
                        val.z = fmaf(pv[k].z, f.b, val.z * f.a);
                        val.w = fmaf(pv[k].w, f.b, val.w * f.a);
                    }
                }
                const float inv = sink_inv(rm, rden, sinks[(long)h * m.ss]);
                uint16_t* const o = out + (long)r * m.orr + (long)h * m.oh + 4 * t;
                if (m.rot) {
                    r4d_fwht_wave<128>((float*)&val, t & 31);
                    const float vinv = inv * r4d_row_i8::kRotScale;
                    o[0] = f32_to_bf16(val.x * vinv);
                    o[1] = f32_to_bf16(val.y * vinv);
                    o[2] = f32_to_bf16(val.z * vinv);
                    o[3] = f32_to_bf16(val.w * vinv);
                } else {
                    o[0] = f32_to_bf16(val.x * inv);
                    o[1] = f32_to_bf16(val.y * inv);
                    o[2] = f32_to_bf16(val.z * inv);
                    o[3] = f32_to_bf16(val.w * inv);
                }
            }
        }
    }
}

/* A workgroup a (row, head), thread t holding columns 4t..4t+3: every slot's maximum and partial
 * loaded at once (no serial dependency between the loads), then the slots with a visible key folded
 * in ascending order (sink_fold, the fused form's rule) and the sink once. An empty slot (den 0)
 * wrote only its maximum and denominator; its values are not read. */
__device__ __forceinline__ void merge_sink_body(const float* scratch, const float* sinks,
                                                uint16_t* out, SinkMeta m) {
    const int t = threadIdx.x, head = blockIdx.y, r = blockIdx.x;
    const float* src = scratch + ((long)r * m.heads + head) * m.splits * PART;
    float part_max[kMaxSplits], part_den[kMaxSplits];
    float4 part[kMaxSplits];
#pragma unroll
    for (int s = 0; s < kMaxSplits; ++s)
        if (s < m.splits) {
            part_max[s] = src[s * PART + D];
            part_den[s] = src[s * PART + D + 1];
            part[s] = part_den[s] > 0 ? *(const float4*)(src + s * PART + 4 * t)
                                      : make_float4(0, 0, 0, 0);
        }
    float4 value = make_float4(0, 0, 0, 0);
    float acc_m = -INFINITY, den = 0;
#pragma unroll
    for (int s = 0; s < kMaxSplits; ++s) {
        if (!(s < m.splits && part_den[s] > 0)) continue;
        if (!(den > 0)) {
            acc_m = part_max[s];
            den = part_den[s];
            value = part[s];
            continue;
        }
        const SinkFold f = sink_fold(acc_m, part_max[s]);
        den = fmaf(part_den[s], f.b, den * f.a);
        acc_m = f.m;
        value.x = fmaf(part[s].x, f.b, value.x * f.a);
        value.y = fmaf(part[s].y, f.b, value.y * f.a);
        value.z = fmaf(part[s].z, f.b, value.z * f.a);
        value.w = fmaf(part[s].w, f.b, value.w * f.a);
    }
    const float inv = sink_inv(acc_m, den, sinks[(long)head * m.ss]);
    uint16_t* const o = out + (long)r * m.orr + (long)head * m.oh + 4 * t;
    if (m.rot) {
        /* A block is a wave's here: thread t holds columns 4t..4t+3, so a wave of 32 lanes holds
         * one 128-wide block lane-major and its un-rotation is r4d_fwht_wave<128>. Every thread of
         * the workgroup reaches this, so the exchange is not divergent. */
        r4d_fwht_wave<128>((float*)&value, t & 31);
        const float vinv = inv * r4d_row_i8::kRotScale;
        o[0] = f32_to_bf16(value.x * vinv);
        o[1] = f32_to_bf16(value.y * vinv);
        o[2] = f32_to_bf16(value.z * vinv);
        o[3] = f32_to_bf16(value.w * vinv);
        return;
    }
    o[0] = f32_to_bf16(value.x * inv);
    o[1] = f32_to_bf16(value.y * inv);
    o[2] = f32_to_bf16(value.z * inv);
    o[3] = f32_to_bf16(value.w * inv);
}

/* Wave-group tiled sliding/paged MLA prefill (BQ query rows x 16 heads per BQ*128-thread
 * workgroup). Repurposes HG=BQ wave-groups so group = wave >> 2 owns query row r = r0 + group
 * while all groups share the single staged key tile keys[16 * kPitch] in LDS (KB=1).
 * BQ=4 (RADIANCE_MLA_BQ4=4): ~36.5 KiB LDS (1 WG/CU). BQ=2 (the default, and
 * RADIANCE_MLA_BQ4=2): partial halves, ~26.8 KiB LDS (< 32 KiB, 2 WG/CU); same
 * chunk/partial order as BQ=4, so bit-identical.
 * Uses a 1D flattened grid (n_rtiles * n_htiles) to avoid blockIdx.y (TTMP7) on gfx12.
 * Active rows sharing one sequence share span_pages and walk [min_lo, max_hi) with per-group
 * visibility masks; tiles crossing a sequence boundary fall back to cooperative bq=1 per group. */
template <int BQ, bool WIDE, bool KV8>
__device__ __forceinline__ void mla_sink_bq4_body(
    const uint16_t* q, const uint16_t* qrot, const uint16_t* kv, const int* bt,
    const float* sinks, uint16_t* out, SinkMeta m, int r0, int htile,
    const int* grp_lo, const int* grp_hi, const int* grp_trow,
    int same_seq, int min_lo, int max_hi, int first_block_shared, int spanned_shared,
    int* span_pages) {
    constexpr int HG = BQ;
    constexpr int NT = HG * 128;
    constexpr int kCodePieces = D / 16;
    constexpr int kRowPieces = KV8 ? (D + RD * 2) / 16 : W / 8;
    static_assert(!KV8 || (D % r4d_row_i8::kBlock == 0 && (RD * 2) % 16 == 0 &&
                           r4d_row_i8::rope_offset(D) % 16 == 0 &&
                           r4d_row_i8::row_elems((D + RD) / 2, RD) ==
                               r4d_row_i8::rope_offset(D) + RD * 2),
                  "int8 row layout must pack cleanly into 16-byte code and rope pieces");
    constexpr int kChunkPieces = 16 * kRowPieces;
    constexpr int LOADS = (kChunkPieces + NT - 1) / NT;
    static_assert(LOADS <= 32, "staged mask bits");
    __shared__ __align__(16) uint16_t keys[16 * kPitch];
    __shared__ __align__(16) float row_scale[2][KV8 ? 16 : 1][4];
    __shared__ __align__(32) float partial[HG * 4][32 * 8];
    __shared__ int visible[2][16];
    __shared__ long rows_at[2][16];
    static_assert(sizeof(keys) + sizeof(row_scale) + sizeof(partial) + sizeof(visible) +
                      sizeof(rows_at) + kSpanPages * sizeof(int) + 18 * sizeof(int) <= 65536,
                  "BQ LDS must fit gfx1201 64 KiB per workgroup");

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, quarter = wave & 3,
              group = wave >> 2;
    const int r = r0 + group;
    const bool row_live = r < m.rows;
    const int head = htile * 16 + (lane & 15);
    const bool mine = row_live && head < m.heads;

    v8bf query[9];
    {
        const uint16_t* qp =
            q + (long)(mine ? r : 0) * m.qr + (long)(mine ? head : 0) * m.qh +
            quarter * 128 + 4 * (lane >> 4);
        const uint16_t* rp =
            qrot + (long)(mine ? r : 0) * m.rr + (long)(mine ? head : 0) * m.rh +
            quarter * 16 + 4 * (lane >> 4);
#pragma unroll
        for (int s = 0; s < 9; ++s) {
            const uint16_t* src = s < 8 ? qp + s * 16 : rp;
            union {
                uint16_t h[8];
                v8bf f;
            } u;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                u.h[e] = mine ? src[e] : (uint16_t)0;
                u.h[4 + e] = mine ? src[8 + e] : (uint16_t)0;
            }
            query[s] = u.f;
        }
    }
    if (m.rope && row_live) {
        const int sec[3] = { m.s0, m.s1, m.s2 };
        const uint32_t i0 = (uint32_t)(quarter * 16 + 4 * (lane >> 4)) >> 1;
        const uint32_t at = (uint32_t)r;
        union {
            uint16_t h[8];
            v8bf f;
        } u;
        u.f = query[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float cc, sn;
            rope_turn(m.pos, at, i0 + (uint32_t)(e < 2 ? e : e + 2), RD, RD / 2, m.theta,
                      m.rscale, m.mode, sec, m.n_sec, (uint32_t)m.plane, RadYarn{}, RadLlama3{},
                      &cc, &sn);
            const float x0 = bf16_to_f32(u.h[2 * e]), x1 = bf16_to_f32(u.h[2 * e + 1]);
            u.h[2 * e] = f32_to_bf16(x0 * cc - x1 * sn);
            u.h[2 * e + 1] = f32_to_bf16(x0 * sn + x1 * cc);
        }
        query[8] = u.f;
    }

    const int my_lo = grp_lo[group];
    const int my_hi = grp_hi[group];
    uint4 staged[LOADS];
    unsigned staged_ok = 0;
    int tok_j[LOADS], piece_j[LOADS];
#pragma unroll
    for (int j = 0; j < LOADS; ++j) {
        const int flat = tid + j * NT;
        tok_j[j] = flat / kRowPieces;
        piece_j[j] = flat % kRowPieces;
    }

    auto token_at = [&](int token, int begin, int end, const int* table, int first_block,
                        bool spanned) -> long {
        if (token < begin || token >= end) return -1;
        const int block = token >> m.bs_shift;
        const int page = spanned ? span_pages[block - first_block] : table[(long)block * m.bc];
        return page >= 0 && page < m.pages
                   ? (long)page * m.kp + (long)(token & (m.bs - 1)) * m.kt
                   : -1;
    };
    auto load_scale = [&](long row) -> float4 {
        float4 s = make_float4(0, 0, 0, 0);
        if (row >= 0)
            s = *(const float4*)((const uint8_t*)kv + row + r4d_row_i8::scales_offset(D));
        return s;
    };
    auto row_load_scale = [&](int slot, int token, long row) {
        if constexpr (KV8) *(float4*)row_scale[slot][token] = load_scale(row);
    };
    auto fetch = [&](int slot) {
#pragma unroll
        for (int j = 0; j < LOADS; ++j) {
            const int flat = tid + j * NT;
            if (LOADS * NT > kChunkPieces && flat >= kChunkPieces) continue;
            const int piece = piece_j[j];
            const long row = rows_at[slot][tok_j[j]];
            const bool ok = row >= 0;
            const long at =
                !ok ? 0
                    : KV8 ? row + (piece < kCodePieces
                                       ? piece * 16
                                       : r4d_row_i8::rope_offset(D) + (piece - kCodePieces) * 16)
                          : row + piece * 8;
            if constexpr (WIDE) {
                staged[j] = KV8 ? *(const uint4*)((const uint8_t*)kv + at)
                                : *(const uint4*)(kv + at);
                if (!ok) staged[j] = make_uint4(0, 0, 0, 0);
            } else {
                uint32_t w[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    w[i] = ok ? (uint32_t)kv[at + 2 * i] | (uint32_t)kv[at + 2 * i + 1] << 16 : 0u;
                staged[j] = make_uint4(w[0], w[1], w[2], w[3]);
            }
            staged_ok = ok ? staged_ok | 1u << j : staged_ok & ~(1u << j);
        }
    };
    auto stash = [&](int b) {
#pragma unroll
        for (int j = 0; j < LOADS; ++j) {
            const int flat = tid + j * NT;
            if (LOADS * NT > kChunkPieces && flat >= kChunkPieces) continue;
            const int token = tok_j[j], piece = piece_j[j];
            if constexpr (KV8) {
                if (piece < kCodePieces) {
                    uint4 lo, hi;
                    r4d_row_i8::decode16(staged[j], row_scale[b][token][piece >> 3], lo, hi);
                    uint16_t* const dst = keys + token * kPitch + piece * 16;
                    *(uint4*)dst = lo;
                    *(uint4*)(dst + 8) = hi;
                } else {
                    *(uint4*)(keys + token * kPitch + D + (piece - kCodePieces) * 8) = staged[j];
                }
            } else {
                *(uint4*)(keys + token * kPitch + piece * 8) = staged[j];
            }
            if (!piece) visible[b][token] = (int)(staged_ok >> j & 1u);
        }
    };

    v8f value[8];
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) value[mt] = (v8f){ 0 };
    float run_max = -INFINITY, run_den = 0;
    const float scale_l2e = m.scale * kLog2E;

    auto run_range = [&](int begin, int end, const int* table, int first_block, bool spanned,
                         bool active_group) {
        if (tid < 32) {
            const long row = tid < end - begin
                                 ? token_at(begin + tid, begin, end, table, first_block, spanned)
                                 : -1;
            rows_at[tid >> 4][tid & 15] = row;
            row_load_scale(tid >> 4, tid & 15, row);
        }
        __syncthreads();
        staged_ok = 0;
        fetch(0);
        stash(0);
        __syncthreads();
        int buf = 0;
        int start = begin;
        for (;;) {
            const bool more = end - start > 16;
            if (more) fetch(buf ^ 1);
            long ahead = -1;
            [[maybe_unused]] float4 ahead_sc = make_float4(0, 0, 0, 0);
            if (tid < 16 && end - start > 32 && tid < end - (start + 32)) {
                ahead = token_at(start + 32 + tid, begin, end, table, first_block, spanned);
                if constexpr (KV8) ahead_sc = load_scale(ahead);
            }
            const int vis_lo = my_lo - start, vis_hi = my_hi - start;
            const bool group_live =
                active_group && my_lo < my_hi && vis_lo < 16 && vis_hi > 0;
            v8f dot = { 0 };
            if (group_live) {
#pragma unroll
                for (int s = 0; s < 8; ++s)
                    dot = mma(frag(keys, kPitch, 0, quarter * 128 + s * 16, lane), query[s], dot);
                dot = mma(frag(keys, kPitch, 0, D + quarter * 16, lane), query[8], dot);
                *(v8f*)&partial[wave][lane * 8] = dot;
            }
            lds_barrier();
            if (group_live) {
                v8f score = quarter == 0 ? dot : *(const v8f*)&partial[group * 4][lane * 8];
#pragma unroll
                for (int k = 1; k < 4; ++k)
                    score += k == quarter ? dot : *(const v8f*)&partial[group * 4 + k][lane * 8];
                float chunk_max = -INFINITY;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int tok_off = 8 * (lane >> 4) + e;
                    const bool vis =
                        visible[buf][tok_off] && tok_off >= vis_lo && tok_off < vis_hi;
                    score[e] = vis ? score[e] * scale_l2e : -INFINITY;
                    chunk_max = fmaxf(chunk_max, score[e]);
                }
                chunk_max = fmaxf(chunk_max, swap16(chunk_max));
                const float next_max = fmaxf(run_max, chunk_max);
                const float alpha =
                    isfinite(next_max) ? (isfinite(run_max) ? sink_ex2(run_max - next_max) : 0.f) : 1.f;
                float p[8], sum = 0;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    p[e] = isfinite(score[e]) ? sink_ex2(score[e] - next_max) : 0.f;
                    sum += p[e];
                }
                const float other = swap16(sum);
                run_den = run_den * alpha + (lane < 16 ? sum + other : other + sum);
                run_max = next_max;
                uint32_t phi[4], plo[4];
                sink_pack_p_bf16(p, phi, plo);
                const bool low = lane < 16;
                const uint32_t hx0 = r4d_xor_lane_u32<16>(low ? phi[2] : phi[0]),
                               hx1 = r4d_xor_lane_u32<16>(low ? phi[3] : phi[1]),
                               lx0 = r4d_xor_lane_u32<16>(low ? plo[2] : plo[0]),
                               lx1 = r4d_xor_lane_u32<16>(low ? plo[3] : plo[1]);
                union {
                    uint32_t w[4];
                    v8bf f;
                } ph, pl;
                ph.w[0] = low ? phi[0] : hx0;
                ph.w[1] = low ? phi[1] : hx1;
                ph.w[2] = low ? hx0 : phi[2];
                ph.w[3] = low ? hx1 : phi[3];
                pl.w[0] = low ? plo[0] : lx0;
                pl.w[1] = low ? plo[1] : lx1;
                pl.w[2] = low ? lx0 : plo[2];
                pl.w[3] = low ? lx1 : plo[3];
                if (__ballot(alpha != 1.0f)) {
#pragma unroll
                    for (int mt = 0; mt < 8; ++mt) value[mt] *= alpha;
                }
#pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    const auto v = fragT(keys, kPitch, quarter * 128 + mt * 16, 0, lane);
                    value[mt] = mma(v, ph.f, value[mt]);
                    value[mt] = mma(v, pl.f, value[mt]);
                }
            }
            if (more) {
                lds_barrier();
                stash(buf ^ 1);
            }
            if (tid < 16) {
                rows_at[buf][tid] = ahead;
                if constexpr (KV8) *(float4*)row_scale[buf][tid] = ahead_sc;
            }
            lds_barrier();
            if (!more) break;
            start += 16;
            buf ^= 1;
        }
    };

    if (same_seq) {
        if (min_lo < max_hi) {
            const int* const table = bt + (long)grp_trow[0] * m.bp;
            run_range(min_lo, max_hi, table, first_block_shared, spanned_shared != 0, row_live);
        }
    } else {
        /* Tile crosses a sequence boundary: run bq=1 sequentially per live group with keys. */
        for (int g = 0; g < BQ; ++g) {
            const int lo_g = grp_lo[g], hi_g = grp_hi[g], trow_g = grp_trow[g];
            if (r0 + g >= m.rows || lo_g >= hi_g) continue;
            const int* const table_g = bt + (long)trow_g * m.bp;
            const int fb_g = lo_g >> m.bs_shift;
            const int span_g = ((hi_g - 1) >> m.bs_shift) - fb_g + 1;
            const bool spanned_g = span_g <= kSpanPages;
            if (spanned_g) {
                for (int i = tid; i < span_g; i += NT)
                    span_pages[i] = table_g[(long)(fb_g + i) * m.bc];
            }
            __syncthreads();
            run_range(lo_g, hi_g, table_g, fb_g, spanned_g, group == g);
        }
    }

    if (mine) {
        const float inv = sink_inv_l2e(run_max, run_den, sinks[(long)head * m.ss]);
        uint16_t* const o = out + (long)r * m.orr + (long)head * m.oh;
        if (m.rot) {
            r4d_fwht_tile<8>(value, lane);
            sink_out_rot(o, value, quarter, inv * r4d_row_i8::kRotScale, lane, true);
        } else {
#pragma unroll
            for (int mt = 0; mt < 8; ++mt)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int col = quarter * 128 + mt * 16 + 8 * (lane >> 4) + e;
                    o[col] = f32_to_bf16(value[mt][e] * inv);
                }
        }
    }
}

/* Page-union paired selection prefill kernel (`heads == 8, bs == 4, blocks <= kSelUnionBlocks,
 * stable == 0, splits == 1, rows >= 64, unchained`).
 *
 * Packs two consecutive query rows (r0 = 2*bid, r1 = r0+1) x 8 heads into all 16 WMMA columns
 * of a single 128-thread (4-wave) workgroup (100% WMMA N-fill vs 50% unpaired).
 * Builds an exact open-addressed page union in LDS (reusing the key buffer during prologue) so
 * shared pages are fetched and multiplied once while preserving exact per-token masks for partial
 * tail pages, -1 holes, ragged lengths, and duplicate page IDs.
 *
 * For KV8 (`kv_dtype = i8`): stores raw int8 codes in XOR-swizzled KB=2 double-buffered LDS
 * (16 KiB codes + 4.5 KiB bf16 RoPE), eliminating `decode16` in `stash` and Barrier #2; applies
 * each wave quarter's exact f32 block scale once per chunk after latent QK and folded into P
 * before PV. Total LDS: 31,652 B (KV8, KB=2) / 28,340 B (BF16, KB=1) <= 32 KiB (2 WG/CU). */
struct SelUnionHash {
    int slot_page[kSelUnionSlots];
    int slot_first[kSelUnionSlots];
    int first_b[kSelUnionBlocks];
    int match[kSelUnionBlocks];
};
struct SelPairKeysI8 {
    uint4 codes[2][16][32];
    uint16_t rope[2][16 * kRopePitch];
};
struct SelPairKeysBf16 {
    uint16_t keys[16 * kPitch];
};
template <bool KV8>
struct SelPairShared {
    alignas(16) union {
        SelUnionHash hash;
        typename std::conditional<KV8, SelPairKeysI8, SelPairKeysBf16>::type kv;
    } u;
    alignas(32) float partial[4][32 * 8];
    alignas(16) float row_scale[KV8 ? 4 : 1][KV8 ? 16 : 1][4];
    int union_page[kSelMaxUnion];
    long rows_at[2][16];
    int union_count[4];
    uint8_t union_vis[kSelMaxUnion];
    uint8_t visible[4][16];
};
static_assert(sizeof(SelPairKeysI8) >= sizeof(SelUnionHash), "i8 keys hold union hash scratch");
static_assert(sizeof(SelPairKeysBf16) >= sizeof(SelUnionHash), "bf16 keys hold union hash scratch");
static_assert(sizeof(SelPairShared<true>) <= 32768,
              "KV8 KB=2 paired selection LDS must fit <= 32 KiB for 2 WG/CU on gfx1201");
static_assert(sizeof(SelPairShared<false>) <= 32768,
              "BF16 KB=1 paired selection LDS must fit <= 32 KiB for 2 WG/CU on gfx1201");

template <bool WIDE, bool KV8>
__global__ __launch_bounds__(128) void mla_sink_sel_pair(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ qrot,
    const uint16_t* __restrict__ kv, const int* __restrict__ bt, const int* __restrict__ len,
    const float* __restrict__ sinks, uint16_t* __restrict__ out, SinkMeta m) {
    constexpr int NT = 128;
    constexpr int kCodePieces = D / 16;
    constexpr int kRowPieces = KV8 ? (D + RD * 2) / 16 : W / 8;
    constexpr int kChunkPieces = 16 * kRowPieces;
    constexpr int LOADS = kChunkPieces / NT;
    static_assert(LOADS * NT == kChunkPieces && LOADS <= 12, "exact chunk piece partition");
    static_assert(!KV8 || (D % r4d_row_i8::kBlock == 0 && (RD * 2) % 16 == 0 &&
                           r4d_row_i8::rope_offset(D) % 16 == 0 &&
                           r4d_row_i8::row_elems((D + RD) / 2, RD) ==
                               r4d_row_i8::rope_offset(D) + RD * 2),
                  "int8 row layout must pack cleanly into 16-byte code and rope pieces");

    __shared__ SelPairShared<KV8> sm;
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5, quarter = wave;
    const int r0 = (int)blockIdx.x * 2, r1 = r0 + 1;
    const int rslot = (lane & 15) >> 3; /* 0 -> r0, 1 -> r1 */
    const int my_r = r0 + rslot;
    const int head = lane & 7;
    const bool mine = my_r < m.rows;

    /* ---- 1. Exact page-union prologue (reuses sm.u.hash before keys are touched) ---- */
    const int cap = m.blocks * 4;
    const int live0 = min(max(len[(long)r0 * m.lp], 0), cap);
    const int live1 = r1 < m.rows ? min(max(len[(long)r1 * m.lp], 0), cap) : 0;
    const int blocks_a = (live0 + 3) >> 2;
    const int blocks_b = (live1 + 3) >> 2;
    const int* const bt_a = bt + (long)r0 * m.bp;
    const int* const bt_b = bt + (long)(r1 < m.rows ? r1 : r0) * m.bp;

    int u_blocks = 0;
    if (blocks_b == 0) {
        for (int i = tid; i < blocks_a; i += NT) {
            const int page = bt_a[(long)i * m.bc];
            const bool ok = page >= 0 && page < m.pages;
            sm.union_page[i] = ok ? page : -1;
            sm.union_vis[i] = ok ? sel_entry_mask(i, live0) : 0u;
        }
        u_blocks = blocks_a;
        lds_barrier();
    } else if (blocks_a == 0) {
        for (int j = tid; j < blocks_b; j += NT) {
            const int page = bt_b[(long)j * m.bc];
            const bool ok = page >= 0 && page < m.pages;
            sm.union_page[j] = ok ? page : -1;
            sm.union_vis[j] = ok ? (uint8_t)(sel_entry_mask(j, live1) << 4) : 0u;
        }
        u_blocks = blocks_b;
        lds_barrier();
    } else {
        for (int i = tid; i < kSelUnionSlots; i += NT) {
            sm.u.hash.slot_page[i] = -1;
            sm.u.hash.slot_first[i] = INT_MAX;
        }
        for (int i = tid; i < blocks_a; i += NT) sm.u.hash.first_b[i] = INT_MAX;
        lds_barrier();
        for (int i = tid; i < blocks_a; i += NT) {
            const int page = bt_a[(long)i * m.bc];
            if (page < 0 || page >= m.pages) continue;
            for (unsigned at = sel_union_slot(page);; at = (at + 1u) & (kSelUnionSlots - 1u)) {
                const int seen = atomicCAS(&sm.u.hash.slot_page[at], -1, page);
                if (seen == -1 || seen == page) {
                    atomicMin(&sm.u.hash.slot_first[at], i);
                    break;
                }
            }
        }
        lds_barrier();
        for (int j = tid; j < blocks_b; j += NT) {
            const int page = bt_b[(long)j * m.bc];
            int found = -1;
            if (page >= 0 && page < m.pages) {
                for (unsigned at = sel_union_slot(page); sm.u.hash.slot_page[at] != -1;
                     at = (at + 1u) & (kSelUnionSlots - 1u)) {
                    if (sm.u.hash.slot_page[at] == page) {
                        found = sm.u.hash.slot_first[at];
                        break;
                    }
                }
            }
            sm.u.hash.match[j] = found;
            if (found >= 0) atomicMin(&sm.u.hash.first_b[found], j);
        }
        lds_barrier();
        for (int i = tid; i < blocks_a; i += NT) {
            const int page = bt_a[(long)i * m.bc];
            const bool ok = page >= 0 && page < m.pages;
            sm.union_page[i] = ok ? page : -1;
            uint8_t vis = ok ? sel_entry_mask(i, live0) : 0u;
            const int jb = sm.u.hash.first_b[i];
            if (ok && jb != INT_MAX) vis |= (uint8_t)(sel_entry_mask(jb, live1) << 4);
            sm.union_vis[i] = vis;
        }
        int appended = 0;
        for (int j0 = 0; j0 < blocks_b; j0 += NT) {
            const int j = j0 + tid;
            int page = -1;
            bool only = false;
            if (j < blocks_b) {
                page = bt_b[(long)j * m.bc];
                if (page >= 0 && page < m.pages) {
                    const int mt = sm.u.hash.match[j];
                    only = (mt < 0 || sm.u.hash.first_b[mt] != j);
                }
            }
            const unsigned long long ballot = __ballot(only);
            if (!lane) sm.union_count[wave] = (int)__popcll(ballot);
            lds_barrier();
            int before = appended, total = appended;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                before += w < wave ? sm.union_count[w] : 0;
                total += sm.union_count[w];
            }
            if (only) {
                const int dst = blocks_a + before + (int)__popcll(ballot & ((1ull << lane) - 1ull));
                sm.union_page[dst] = page;
                sm.union_vis[dst] = (uint8_t)(sel_entry_mask(j, live1) << 4);
            }
            appended = total;
            lds_barrier();
        }
        u_blocks = blocks_a + appended;
    }

    /* ---- 2. Query fragments & optional folded RoPE ---- */
    v8bf query[9];
    {
        const uint16_t* qp =
            q + (long)(mine ? my_r : 0) * m.qr + (long)head * m.qh + quarter * 128 +
            4 * (lane >> 4);
        const uint16_t* rp =
            qrot + (long)(mine ? my_r : 0) * m.rr + (long)head * m.rh + quarter * 16 +
            4 * (lane >> 4);
#pragma unroll
        for (int s = 0; s < 9; ++s) {
            const uint16_t* src = s < 8 ? qp + s * 16 : rp;
            union {
                uint16_t h[8];
                v8bf f;
            } u;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                u.h[e] = mine ? src[e] : (uint16_t)0;
                u.h[4 + e] = mine ? src[8 + e] : (uint16_t)0;
            }
            query[s] = u.f;
        }
    }
    if (m.rope && mine) {
        const int sec[3] = { m.s0, m.s1, m.s2 };
        const uint32_t i0 = (uint32_t)(quarter * 16 + 4 * (lane >> 4)) >> 1;
        const uint32_t at = (uint32_t)my_r;
        union {
            uint16_t h[8];
            v8bf f;
        } u;
        u.f = query[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float cc, sn;
            rope_turn(m.pos, at, i0 + (uint32_t)(e < 2 ? e : e + 2), RD, RD / 2, m.theta,
                      m.rscale, m.mode, sec, m.n_sec, (uint32_t)m.plane, RadYarn{}, RadLlama3{},
                      &cc, &sn);
            const float x0 = bf16_to_f32(u.h[2 * e]), x1 = bf16_to_f32(u.h[2 * e + 1]);
            u.h[2 * e] = f32_to_bf16(x0 * cc - x1 * sn);
            u.h[2 * e + 1] = f32_to_bf16(x0 * sn + x1 * cc);
        }
        query[8] = u.f;
    }

    /* ---- 3. Hoisted chunk piece indices (packed to 2-3 VGPRs) & pipelined fetch/stash ---- */
    uint32_t tok_pk0 = 0u, tok_pk1 = 0u, pc_pk0 = 0u, pc_pk1 = 0u, pc_pk2 = 0u;
#pragma unroll
    for (int j = 0; j < LOADS; ++j) {
        const int flat = tid + j * NT;
        const uint32_t tk = (uint32_t)(flat / kRowPieces);
        const uint32_t pc = (uint32_t)(flat % kRowPieces);
        if (j < 8) tok_pk0 |= tk << (4 * j);
        else tok_pk1 |= tk << (4 * (j - 8));
        if (j < 4) pc_pk0 |= pc << (8 * j);
        else if (j < 8) pc_pk1 |= pc << (8 * (j - 4));
        else pc_pk2 |= pc << (8 * (j - 8));
    }
    auto tok_of = [&](int j) -> int {
        return (int)((j < 8 ? (tok_pk0 >> (4 * j)) : (tok_pk1 >> (4 * (j - 8)))) & 15u);
    };
    auto piece_of = [&](int j) -> int {
        return (int)((j < 4 ? (pc_pk0 >> (8 * j))
                            : (j < 8 ? (pc_pk1 >> (8 * (j - 4))) : (pc_pk2 >> (8 * (j - 8))))) &
                     255u);
    };
    uint4 staged[LOADS];

    auto resolve_tok = [&](int t, long& row_out, uint8_t& vis_out) {
        const int u = t >> 2;
        const int in_blk = t & 3;
        if (u < u_blocks) {
            const int page = sm.union_page[u];
            const uint8_t vb = sm.union_vis[u];
            const uint8_t vp =
                (uint8_t)(((vb >> in_blk) & 1u) | (((vb >> (4 + in_blk)) & 1u) << 1));
            if (page >= 0 && vp != 0) {
                row_out = (long)page * m.kp + (long)in_blk * m.kt;
                vis_out = vp;
                return;
            }
        }
        row_out = -1;
        vis_out = 0;
    };
    auto load_scale = [&](long row) -> float4 {
        float4 s = make_float4(0, 0, 0, 0);
        if (row >= 0)
            s = *(const float4*)((const uint8_t*)kv + row + r4d_row_i8::scales_offset(D));
        return s;
    };
    auto fetch = [&](int rslot_in) {
#pragma unroll
        for (int j = 0; j < LOADS; ++j) {
            const int piece = piece_of(j);
            const long row = sm.rows_at[rslot_in][tok_of(j)];
            const bool ok = row >= 0;
            const long at =
                !ok ? 0
                    : KV8 ? row + (piece < kCodePieces
                                       ? piece * 16
                                       : r4d_row_i8::rope_offset(D) + (piece - kCodePieces) * 16)
                          : row + piece * 8;
            if constexpr (WIDE) {
                staged[j] = KV8 ? *(const uint4*)((const uint8_t*)kv + at)
                                : *(const uint4*)(kv + at);
                if (!ok) staged[j] = make_uint4(0, 0, 0, 0);
            } else {
                uint32_t w[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    w[i] = ok ? (uint32_t)kv[at + 2 * i] | (uint32_t)kv[at + 2 * i + 1] << 16 : 0u;
                staged[j] = make_uint4(w[0], w[1], w[2], w[3]);
            }
        }
    };
    auto stash = [&](int kslot_out) {
#pragma unroll
        for (int j = 0; j < LOADS; ++j) {
            const int token = tok_of(j), piece = piece_of(j);
            if constexpr (KV8) {
                if (piece < kCodePieces) {
                    sm.u.kv.codes[kslot_out][token][piece ^ (token & 7)] = staged[j];
                } else {
                    *(uint4*)(sm.u.kv.rope[kslot_out] + token * kRopePitch +
                              (piece - kCodePieces) * 8) = staged[j];
                }
            } else {
                (void)kslot_out;
                *(uint4*)(sm.u.kv.keys + token * kPitch + piece * 8) = staged[j];
            }
        }
    };

    /* ---- 4. Main 16-token chunk loop (2 barriers/chunk for KV8 KB=2) ---- */
    v8f value[8];
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) value[mt] = (v8f){ 0 };
    float run_max = -INFINITY, run_den = 0;
    const float scale_l2e = m.scale * kLog2E;
    const int u_tokens = u_blocks * 4;

    if (u_tokens > 0) {
        if (tid < 32) {
            long row = -1;
            uint8_t vp = 0;
            resolve_tok(tid, row, vp);
            sm.rows_at[tid >> 4][tid & 15] = row;
            sm.visible[tid >> 4][tid & 15] = vp;
            if constexpr (KV8) *(float4*)sm.row_scale[tid >> 4][tid & 15] = load_scale(row);
        }
        lds_barrier();
        fetch(0);
        stash(0);
        lds_barrier();
    }

    for (int it = 0, start = 0; start < u_tokens; ++it, start += 16) {
        const bool more = start + 16 < u_tokens;
        const int rslot_cur = it & 1;
        const int sslot_cur = it & 3;
        if (more) fetch(rslot_cur ^ 1);
        long ahead_row = -1;
        uint8_t ahead_vis = 0;
        [[maybe_unused]] float4 ahead_sc = make_float4(0, 0, 0, 0);
        if (tid < 16 && start + 32 < u_tokens) {
            resolve_tok(start + 32 + tid, ahead_row, ahead_vis);
            if constexpr (KV8) ahead_sc = load_scale(ahead_row);
        }

        v8f dot = { 0 };
        if constexpr (KV8) {
            const int kslot = it & 1;
#pragma unroll
            for (int s = 0; s < 8; ++s)
                dot = mma(i8_frag(sm.u.kv.codes[kslot], quarter * 8 + s, lane), query[s], dot);
#pragma unroll
            for (int e = 0; e < 8; ++e)
                dot[e] *= sm.row_scale[sslot_cur][8 * (lane >> 4) + e][quarter];
            dot = mma(frag(sm.u.kv.rope[kslot], kRopePitch, 0, quarter * 16, lane), query[8], dot);
        } else {
#pragma unroll
            for (int s = 0; s < 8; ++s)
                dot = mma(frag(sm.u.kv.keys, kPitch, 0, quarter * 128 + s * 16, lane), query[s],
                          dot);
            dot = mma(frag(sm.u.kv.keys, kPitch, 0, D + quarter * 16, lane), query[8], dot);
        }
        *(v8f*)&sm.partial[wave][lane * 8] = dot;
        lds_barrier();

        v8f score = quarter == 0 ? dot : *(const v8f*)&sm.partial[0][lane * 8];
#pragma unroll
        for (int k = 1; k < 4; ++k)
            score += k == quarter ? dot : *(const v8f*)&sm.partial[k][lane * 8];
        float chunk_max = -INFINITY;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int tok = 8 * (lane >> 4) + e;
            const bool vis = ((sm.visible[sslot_cur][tok] >> rslot) & 1u) != 0u;
            score[e] = vis ? score[e] * scale_l2e : -INFINITY;
            chunk_max = fmaxf(chunk_max, score[e]);
        }
        chunk_max = fmaxf(chunk_max, swap16(chunk_max));
        const float next_max = fmaxf(run_max, chunk_max);
        const float alpha =
            isfinite(next_max) ? (isfinite(run_max) ? sink_ex2(run_max - next_max) : 0.f) : 1.f;
        float pv[8], sum = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float pe = isfinite(score[e]) ? sink_ex2(score[e] - next_max) : 0.f;
            sum += pe;
            if constexpr (KV8)
                pv[e] = pe * sm.row_scale[sslot_cur][8 * (lane >> 4) + e][quarter];
            else
                pv[e] = pe;
        }
        const float other = swap16(sum);
        run_den = run_den * alpha + (lane < 16 ? sum + other : other + sum);
        run_max = next_max;

        uint32_t phi[4], plo[4];
        sink_pack_p_bf16(pv, phi, plo);
        const bool low = lane < 16;
        const uint32_t hx0 = r4d_xor_lane_u32<16>(low ? phi[2] : phi[0]),
                       hx1 = r4d_xor_lane_u32<16>(low ? phi[3] : phi[1]),
                       lx0 = r4d_xor_lane_u32<16>(low ? plo[2] : plo[0]),
                       lx1 = r4d_xor_lane_u32<16>(low ? plo[3] : plo[1]);
        union {
            uint32_t w[4];
            v8bf f;
        } ph, pl;
        ph.w[0] = low ? phi[0] : hx0;
        ph.w[1] = low ? phi[1] : hx1;
        ph.w[2] = low ? hx0 : phi[2];
        ph.w[3] = low ? hx1 : phi[3];
        pl.w[0] = low ? plo[0] : lx0;
        pl.w[1] = low ? plo[1] : lx1;
        pl.w[2] = low ? lx0 : plo[2];
        pl.w[3] = low ? lx1 : plo[3];

        if (__ballot(alpha != 1.0f)) {
#pragma unroll
            for (int mt = 0; mt < 8; ++mt) value[mt] *= alpha;
        }
        if constexpr (KV8) {
            const int kslot = it & 1;
#pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                const auto v = i8_fragT(sm.u.kv.codes[kslot], quarter * 8 + mt, lane);
                value[mt] = mma(v, ph.f, value[mt]);
                value[mt] = mma(v, pl.f, value[mt]);
            }
        } else {
#pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                const auto v = fragT(sm.u.kv.keys, kPitch, quarter * 128 + mt * 16, 0, lane);
                value[mt] = mma(v, ph.f, value[mt]);
                value[mt] = mma(v, pl.f, value[mt]);
            }
        }

        if (more) {
            if constexpr (!KV8) lds_barrier();
            stash((it + 1) & 1);
        }
        if (tid < 16) {
            sm.rows_at[rslot_cur][tid] = ahead_row;
            const int sslot_nxt = (it + 2) & 3;
            sm.visible[sslot_nxt][tid] = ahead_vis;
            if constexpr (KV8) *(float4*)sm.row_scale[sslot_nxt][tid] = ahead_sc;
        }
        lds_barrier();
    }

    /* ---- 5. Epilogue (unconditional FWHT across all 32 lanes before mine-gated store) ---- */
    if (m.rot) r4d_fwht_tile<8>(value, lane);
    if (mine) {
        const float inv = sink_inv_l2e(run_max, run_den, sinks[(long)head * m.ss]);
        uint16_t* const o = out + (long)my_r * m.orr + (long)head * m.oh;
        if (m.rot) {
            sink_out_rot(o, value, quarter, inv * r4d_row_i8::kRotScale, lane, run_den > 0);
        } else {
#pragma unroll
            for (int mt = 0; mt < 8; ++mt)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int col = quarter * 128 + mt * 16 + 8 * (lane >> 4) + e;
                    o[col] = f32_to_bf16(run_den > 0 ? value[mt][e] * inv : 0.f);
                }
        }
    }
}

template <int BQ, bool WIDE, bool KV8, class CH>
__global__ __launch_bounds__(BQ * 128) void mla_sink_bq4(
    const uint16_t* q, const uint16_t* qrot, const uint16_t* kv, const int* bt, const int* used,
    const int* cu, const float* sinks, uint16_t* out, SinkMeta m) {
    /* Wait + scalar L0 invalidate before reading `cu`, which `op_rebase` (sub_i32) writes on
     * device earlier in the same step for `op_paged_pf`. */
    if (CH::on) r4d_chain_wait();
    __shared__ int span_pages[kSpanPages];
    __shared__ int grp_lo[BQ], grp_hi[BQ], grp_trow[BQ];
    __shared__ int s_same_seq, s_min_lo, s_max_hi, s_first_block, s_span, s_spanned;
    const int tid = threadIdx.x;
    const int n_htiles = (m.heads + 15) >> 4;
    const int bid = (int)blockIdx.x;
    const int rtile = bid / n_htiles;
    const int htile = bid - rtile * n_htiles;
    const int r0 = rtile * BQ;
    if (tid == 0) {
        const int cap = m.blocks * m.bs;
        int s = sink_seq(cu, m.seqs, r0);
        int same = 1, first_trow = -1;
        int has_any = 0, min_lo = cap, max_hi = 0;
        for (int g = 0; g < BQ; ++g) {
            const int rr = r0 + g;
            if (rr >= m.rows) {
                grp_lo[g] = 0;
                grp_hi[g] = 0;
                grp_trow[g] = -1;
                continue;
            }
            while (s + 1 < m.seqs && cu[s + 1] <= rr) ++s;
            const int qlen = cu[s + 1] - cu[s], i = rr - cu[s];
            const long p = (long)used[s] - qlen + i + m.row0;
            const long top = p + 1 < 0 ? 0 : p + 1 < cap ? p + 1 : cap,
                       bottom = m.window > 0 && p + 1 - m.window > 0 ? p + 1 - m.window : 0;
            const int hi = (int)top;
            const int lo = (int)(bottom < top ? bottom : top);
            grp_lo[g] = lo;
            grp_hi[g] = hi;
            grp_trow[g] = s;
            if (g == 0) first_trow = s;
            else if (s != first_trow) same = 0;
            if (lo < hi) {
                if (!has_any) {
                    min_lo = lo;
                    max_hi = hi;
                    has_any = 1;
                } else {
                    if (lo < min_lo) min_lo = lo;
                    if (hi > max_hi) max_hi = hi;
                }
            }
        }
        s_same_seq = same;
        if (same && has_any) {
            const int fb = min_lo >> m.bs_shift;
            const int sp = ((max_hi - 1) >> m.bs_shift) - fb + 1;
            s_min_lo = min_lo;
            s_max_hi = max_hi;
            s_first_block = fb;
            s_span = sp;
            s_spanned = sp <= kSpanPages ? 1 : 0;
        } else {
            s_min_lo = 0;
            s_max_hi = 0;
            s_first_block = 0;
            s_span = 0;
            s_spanned = 0;
        }
    }
    __syncthreads();
    if (s_same_seq && s_min_lo < s_max_hi && s_spanned) {
        const int* const table = bt + (long)grp_trow[0] * m.bp;
        for (int i = tid; i < s_span; i += BQ * 128)
            span_pages[i] = table[(long)(s_first_block + i) * m.bc];
    }
    __syncthreads();
    mla_sink_bq4_body<BQ, WIDE, KV8>(q, qrot, kv, bt, sinks, out, m, r0, htile, grp_lo, grp_hi,
                                 grp_trow, s_same_seq, s_min_lo, s_max_hi, s_first_block,
                                 s_spanned, span_pages);
    if (CH::on) r4d_chain_done();
}

/* CH `r4dchain`: the chained forms (r4d_chain.h) of both kernels of the launch. The bodies keep
 * their early returns (!mine lanes, empty slots); the wrappers bracket them so every block counts
 * once. For `!SEL`, `cu` may be `m.cu_prefill` written on device earlier in the step by `sub_i32`,
 * so the paged form takes a full `r4d_chain_wait()` (with scalar L0 invalidation) before `sink_pro`
 * reads `cu`; the selection form keeps `r4d_chain_wait_vec()` because every load behind its acquire
 * is a vector load (tests/chain_scalar_audit.py: "scalar loads behind the acquire: 0"). */
template <int HG, bool WIDE, bool KV8, bool SEL, bool FUSED, class CH, int KB = 2, bool LAST_REDUCE = false,
          bool SHARE = false>
__global__ __launch_bounds__(HG * 128) void mla_sink_rows(
    const uint16_t* q, const uint16_t* qrot, const uint16_t* kv, const int* bt, const int* used,
    const int* cu, const int* len, const float* sinks, uint16_t* out, float* scratch,
    unsigned* ctr, SinkMeta m) {
    __shared__ int span_pages[kSpanPages];
    SinkPro pro{};
    if constexpr (!SEL) {
        if (CH::on) r4d_chain_wait();
        pro = sink_pro<SEL>(bt, used, cu, len, m, blockIdx.x);
        sink_spans(pro, m, threadIdx.x, HG * 128, span_pages);
        lds_barrier();
    } else {
        if (CH::on) r4d_chain_wait_vec();
    }
    if constexpr (SHARE) {
        __shared__ __align__(16) float p_share[HG][8][32];
        mla_sink_rows_body<HG, WIDE, KV8, SEL, FUSED, KB, LAST_REDUCE, SHARE>(
            q, qrot, kv, bt, used, cu, len, sinks, out, scratch, ctr, m, pro, span_pages,
            &p_share[0][0][0]);
    } else {
        mla_sink_rows_body<HG, WIDE, KV8, SEL, FUSED, KB, LAST_REDUCE, SHARE>(
            q, qrot, kv, bt, used, cu, len, sinks, out, scratch, ctr, m, pro, span_pages, nullptr);
    }
    if (CH::on) r4d_chain_done();
}

template <class CH>
__global__ __launch_bounds__(128) void merge_sink(const float* scratch, const float* sinks,
                                                  uint16_t* out, SinkMeta m) {
    if (CH::on) r4d_chain_wait();
    merge_sink_body(scratch, sinks, out, m);
    if (CH::on) r4d_chain_done();
}

int sink_shift(bool sel, long window) { return !sel && window > 0 ? kShiftWindow : kShiftFull; }
/* The law's slots: a window's range in super-chunks, window / SC rounded up (8 at 512), at most
 * kMaxSplits; kMaxSplits at window 0 and in the selection form. A function of the op and the
 * window alone. */
int sink_law(bool sel, long window) {
    if (sel || window <= 0) return kMaxSplits;
    const long sc = 1L << kShiftWindow;
    return (int)std::min<long>(kMaxSplits, (window + sc - 1) / sc);
}
/* The slots a launch needs: no visible token lies at or past the table's capacity, so a slot past
 * it is empty in every row. Moves no bits (empty slots are skipped). */
int sink_slots(bool sel, long window, long cap) {
    const long need = cap < 1 ? 1 : ((cap - 1) >> sink_shift(sel, window)) + 1;
    return (int)std::min<long>(sink_law(sel, window), need);
}
/* The most rows the launch splits: the form's cap, `stable 1` past `stable 0`'s. Moves no bits (both
 * forms run the law). */
long sink_rows_cap(bool sel, long window, bool stable) {
    if (stable) return !sel && window > 0 ? kRowsStableWindow : kRowsStableFull;
    return !sel && window > 0 ? kRowsWindow : kRowsFull;
}

void heads_view(RadTensor& t, long heads, long width) {
    long hw = 0;
    if (heads > 0 && t.rank == 2 && !__builtin_mul_overflow(heads, width, &hw) &&
        t.shape[1] == hw) {
        t.rank = 3;
        t.shape[1] = heads;
        t.shape[2] = width;
        t.stride[2] = t.stride[1];
        t.stride[1] *= width;
    }
}

bool row_tensor_ok(const RadTensor& t, long rows, long heads, long width) {
    long min_s0 = 0;
    return t.rank == 3 && t.shape[0] == rows && t.shape[1] == heads && t.shape[2] == width &&
           t.stride[2] == 1 && t.stride[1] >= width &&
           !__builtin_mul_overflow(heads, t.stride[1], &min_s0) && t.stride[0] >= min_s0;
}

/* Operands, paged: q [M, heads, 512], q_rope [M, heads, 64], kv [pages, 1, bs, >= 576],
 * block_table [seqs, blocks], seqused [seqs], cu_seqlens [seqs + 1], sinks [>= heads] f32, out
 * [M, heads, 512]. Selection: q, q_rope, kv, bt [>= M, blocks], length [>= M], sinks, out. */
template <bool SEL>
int sink_body(const RadArgs* a, RadStream stream) {
    const int nt = SEL ? 7 : 8;
    if (!a || a->n_t < nt) return RAD_E_INVAL;
    for (int i = 0; i < nt; ++i)
        if (!a->t[i].data) return RAD_E_INVAL;
    RadTensor q = a->t[0], qr = a->t[1], o = a->t[nt - 1];
    const RadTensor &kv = a->t[2], &bt = a->t[3], &sk = a->t[nt - 2];
    const RadTensor* su = SEL ? nullptr : &a->t[4];
    const RadTensor* cu = SEL ? nullptr : &a->t[5];
    const RadTensor* len = SEL ? &a->t[4] : nullptr;
    const long heads = r4d_geti_or(a, "heads", 0), bs = r4d_geti_or(a, "block_size", 0),
               window = SEL ? 0 : r4d_geti_or(a, "window", 0);
    const float scale = (float)r4d_getf(a, "scale", 0);
    const long stable = r4d_geti_or(a, "stable", 0), kb_in = r4d_geti_or(a, "kb", 0);
    heads_view(q, heads, D);
    heads_view(qr, heads, RD);
    heads_view(o, heads, D);
    /* The cache row: `kv_dtype bf16` (the default) is the [latent | rotary] bf16 row,
     * `i8` the int8 latent row a store of the same geometry writes (r4d_row_i8.h: the codes and
     * their four scales, the rotary columns bf16). `kv_rot wht128` says the latent columns are the
     * rotated ones, so the out columns leave the epilogue un-rotated by the same 128-point
     * transform before the inverse scales them: out is what the cache means, not the frame it
     * holds. The two are independent choices -- every pair of them is read -- and neither changes
     * a shape; a row of either form is the same width and the same strides. */
    const char* const kdt = r4d_gets(a, "kv_dtype");
    const bool kv8 = kdt && !std::strcmp(kdt, "i8");
    if (kdt && !kv8 && std::strcmp(kdt, "bf16")) return RAD_E_UNSUPPORTED;
    const char* const krt = r4d_gets(a, "kv_rot");
    long rot = 0;
    if (krt && !std::strcmp(krt, "wht128")) rot = 1;
    else if (krt && std::strcmp(krt, "none")) return RAD_E_UNSUPPORTED;
    if (q.dtype != RAD_BF16 || qr.dtype != RAD_BF16 || kv.dtype != (kv8 ? RAD_I8 : RAD_BF16) ||
        o.dtype != RAD_BF16 || bt.dtype != RAD_I32 || sk.dtype != RAD_F32 ||
        (su && su->dtype != RAD_I32) || (cu && cu->dtype != RAD_I32) ||
        (len && len->dtype != RAD_I32))
        return RAD_E_DTYPE;
    const long rows = q.shape[0];
    /* A row's width: W columns of bf16, or the int8 row's 656 bytes (512 codes, 4 scales, the 64
     * rotary columns), which a bf16-shaped tensor of the same strides cannot express, so the int8
     * row is a tensor of that many columns of one byte. */
    const long kvw = kv8 ? r4d_row_i8::row_elems((D + RD) / 2, RD) : (long)W;
    /* An int8 row exists only at a latent multiple of its block (row_elems says 0 otherwise), and
     * the rotation of the out columns is defined on the same block. */
    if (kv8 && kvw <= 0) return RAD_E_SHAPE;
    long min_kvs0 = 0, min_bts0 = 0;
    if (r4d_geti_or(a, "latent_dim", 0) != D || r4d_geti_or(a, "rope_dim", 0) != RD ||
        stable < 0 || stable > 1 || (kb_in < 0 || kb_in > 2) || heads < 8 || heads > 64 || heads % 8 || bs < 1 || bs > 256 || (bs & (bs - 1)) || window < 0 ||
        window > INT_MAX || !std::isfinite(scale) || scale <= 0 || q.rank != 3 || rows < 1 ||
        rows > 65535 || !row_tensor_ok(q, rows, heads, D) || !row_tensor_ok(qr, rows, heads, RD) ||
        !row_tensor_ok(o, rows, heads, D) || kv.rank != 4 || kv.shape[0] < 1 ||
        kv.shape[0] > INT_MAX || kv.shape[1] != 1 || kv.shape[2] != bs || kv.shape[3] < kvw ||
        kv.stride[3] != 1 || kv.stride[2] < kvw || kv.stride[1] < 0 ||
        __builtin_mul_overflow(bs, kv.stride[2], &min_kvs0) || kv.stride[0] < min_kvs0 ||
        bt.rank != 2 || bt.shape[1] < 1 || bt.shape[1] > INT_MAX / bs || bt.stride[1] < 1 ||
        __builtin_mul_overflow(bt.shape[1], bt.stride[1], &min_bts0) || bt.stride[0] < min_bts0 ||
        sk.rank != 1 || sk.shape[0] < heads || sk.stride[0] < 1)
        return RAD_E_SHAPE;
    if (SEL && (bt.shape[0] < rows || len->rank != 1 || len->shape[0] < rows ||
                len->stride[0] < 1))
        return RAD_E_SHAPE;
    if (!SEL && (su->rank != 1 || su->shape[0] < 1 || bt.shape[0] < su->shape[0] ||
                 !r4d_contig(su) || !r4d_contig(cu) || r4d_numel(cu) != su->shape[0] + 1))
        return RAD_E_SHAPE;
    /* The rotary folded into this launch (optional `rope_pos`): the caller passes the projection's
     * raw columns and this turns the fragment, so those rows need no `rope` launch. `rope_theta` /
     * `rope_scale` / `rope_mode` / `rope_sections` are rope's own parameters, so the rotation is the
     * launch's; with no `rope_pos` the operand must hold the rotated columns already and the four
     * are unused. gptj's adjacent pairs only: the pairing that reaches half a head away is refused
     * here rather than half applied in the body. */
    int rmode = 0, plane = 0, n_sec = 0, r_s0 = 0, r_s1 = 0, r_s2 = 0;
    const int* rpos = nullptr;
    double rtheta = 10000.0;
    float rscale = 1.0f;
    if (const RadTensor* p = r4d_opt(a, nt)) {
        if (p->dtype != RAD_I32) return RAD_E_DTYPE;
        if (p->rank != 1 && p->rank != 2) return RAD_E_SHAPE;
        if (p->rank == 2 ? p->stride[1] != 1 : p->stride[0] != 1) return RAD_E_STRIDE;
        const char* rl = r4d_gets(a, "rope_mode");
        if (!rl) rl = "gptj";
        if (!std::strcmp(rl, "gptj")) rmode = 0;
        else if (!std::strcmp(rl, "imrope_gptj")) rmode = 3;
        else return RAD_E_UNSUPPORTED;
        int sec[3] = { 0, 0, 0 };
        for (const char* v = r4d_gets(a, "rope_sections"); v && *v;) {
            while (*v == ' ' || *v == '\t' || *v == '\n' || *v == '\r' || *v == ',') ++v;
            if (!*v) break;
            char* e = nullptr;
            const long x = std::strtol(v, &e, 10);
            if (e == v || x <= 0 || n_sec >= 3 || !r4d_i32_ok(x)) return RAD_E_SHAPE;
            sec[n_sec++] = (int)x;
            v = e;
        }
        if (p->rank >= 2) {
            if (rmode != 3 || n_sec != 3 || p->shape[0] < 3 || p->shape[1] < rows)
                return RAD_E_SHAPE;
            if (p->stride[0] < p->shape[1]) return RAD_E_STRIDE;
            if (!r4d_i32_ok(p->stride[0])) return R4D_NO(RAD_E_SHAPE);
            plane = (int)p->stride[0];
        } else if (r4d_numel(p) < rows) {
            return RAD_E_SHAPE;
        }
        rpos = (const int*)p->data;
        r_s0 = sec[0];
        r_s1 = sec[1];
        r_s2 = sec[2];
        rtheta = r4d_getf(a, "rope_theta", 10000.0);
        rscale = (float)r4d_getf(a, "rope_scale", 1.0);
        if (!std::isfinite(rtheta) || rtheta <= 0 || !std::isfinite(rscale) || rscale <= 0)
            return RAD_E_SHAPE;
    }
    const int form = g_sink_form;
    const int law = sink_law(SEL, window);
    /* The split form up to the row cap (a workgroup a slot, merge_sink); past it, or where the
     * scratch holds no partials, `stable 1` runs the fused form (the same bytes: a workgroup walks
     * the row's slots and folds them as the merge does, an accumulator a row in the scratch) and
     * refuses a launch without even that scratch rather than change a bit; `stable 0` runs
     * unsplit. */
    /* The launch's slots: the selection's by its table width (the op's `blocks`); the paged form
     * always the law's count, because its table is the batch's block table, whose pitch can differ
     * between a recorded pass and its replay (a launch sized at a narrower table would drop the
     * keys of a later, longer context). */
    long long cap_tok = 0;
    const long long row0_ll = SEL ? 0 : r4d_geti_or(a, "row0", 0);
    if (!r4d_mul_ok(bt.shape[1], bs, &cap_tok) || !r4d_i32_ok(cap_tok) ||
        !r4d_i32_ok(rows) || !r4d_i32_ok(heads) || !r4d_i32_ok(kv.shape[0]) ||
        !r4d_i32_ok(window) || !r4d_i32_ok(row0_ll) ||
        (su && !r4d_i32_ok(su->shape[0])))
        return RAD_E_SHAPE;
    int splits = SEL ? sink_slots(true, 0, cap_tok) : sink_law(false, window), fused = 0;
    if (splits > 1) {
        const int64_t have = a->scratch ? a->scratch_bytes : 0;
        const bool split_fits = have >= rows * heads * splits * PART * 4,
                   fused_fits = have >= rows * heads * PART * 4;
        if (form == 4) {
            splits = 1;
        } else if (form == 6 ||
                   (stable && (rows > sink_rows_cap(SEL, window, true) || !split_fits))) {
            if (!fused_fits) return RAD_E_SCRATCH; /* never silently unsplit */
            splits = 1;
            fused = 1;
        } else if (rows > sink_rows_cap(SEL, window, stable != 0) || !split_fits) {
            splits = 1;
        }
    }
    const bool wide = kv8 ? !((uintptr_t)kv.data & 15) && !(kv.stride[0] % 16) &&
                                    !(kv.stride[2] % 16)
                          : form != 3 && !((uintptr_t)kv.data & 15) && !(kv.stride[0] % 8) &&
                                !(kv.stride[2] % 8);
    /* An int8 row is read in 16-byte pieces, so it has no narrow path to fall back to. */
    if (kv8 && !wide) return RAD_E_STRIDE;
    /* More heads a workgroup load each key chunk once for more of them: the widest group (64,
     * 32 or 16 heads) that still leaves 64 workgroups, two to each of the card's 32 WGPs. The
     * choice moves no bits. */
    int hg = 1;
    for (int g : { 4, 2 })
        if (heads > 16 * (g / 2) && rows * splits * ((heads + 16 * g - 1) / (16 * g)) >= 64) {
            hg = g;
            break;
        }
    if (form == 1) hg = 1;
    if (form == 2 && heads > 16) hg = 2;
    if (form == 5 && heads > 32) hg = 4;
    /* The `hg` axis: rad-tune's, the same sixteen-head groups the law above and the form pins
     * take -- 1, 2 or 4 a workgroup, 0 the law. The pin above wins where it is set, so the test that
     * compares the forms still pins them. A group the shape cannot fill (the law's own bound,
     * heads > 16 * (hg / 2): a workgroup more than half used) is refused rather than launched with
     * idle groups, and every accepted value computes each head exactly as the others do, so the
     * choice moves no bits (tests/r4d_emu/test_mla_sink.cpp walks it). */
    if (!form) {
        const long long hgb = r4d_geti_or(a, "hg", 0);
        if (hgb) {
            if (hgb != 1 && hgb != 2 && hgb != 4) return RAD_E_UNSUPPORTED;
            if (heads <= 16 * (hgb / 2)) return RAD_E_UNSUPPORTED;
            hg = (int)hgb;
        }
    }
    /* `kb`: an explicit op `kb` wins; else RADIANCE_MLA_KB=1|2; else KB=1 for the stable
     * decode band and for SEL decode at HG<=2 (LDS 23-28.4 KiB < 32 KiB -> 2 WG/CU; KB is
     * schedule-only, so the sink law is unchanged), KB=2 elsewhere. */
    long kb = kb_in;
    if (!kb) {
        static const int s_kb_env = []() {
            const char* e = std::getenv("RADIANCE_MLA_KB");
            return e && (e[0] == '1' || e[0] == '2') ? e[0] - '0' : 0;
        }();
        kb = s_kb_env ? s_kb_env : ((stable || SEL) && hg <= 2 ? 1 : 2);
    }
    /* The unsplit prefill (stable 0, rows past the split cap) has workgroups to spare and is
     * LDS-occupancy limited: one key buffer admits a second/third workgroup a WGP while the extra
     * barrier a chunk is hidden behind their waves. Decode/verify and split/fused forms keep the
     * resolved double-buffer choice. */
    const long kb_eff = (!stable && !fused && splits == 1 &&
                         rows > sink_rows_cap(SEL, window, false)) ? 1 : kb;
    /* Prefill only: decode/stable-1 rows keep the original per-wave softmax (and zero extra LDS). */
    const bool share_softmax = rows > 64 || (!stable && !fused && splits == 1);
    const SinkMeta m{ q.stride[0],
                      q.stride[1],
                      qr.stride[0],
                      qr.stride[1],
                      kv.stride[0],
                      kv.stride[2],
                      bt.stride[0],
                      bt.stride[1],
                      len ? (long)len->stride[0] : 0L,
                      o.stride[0],
                      o.stride[1],
                      sk.stride[0],
                      rot,
                      rpos,
                      rtheta,
                      (int)rows,
                      (int)heads,
                      su ? (int)su->shape[0] : 0,
                      (int)bt.shape[1],
                      (int)bs,
                      __builtin_ctzl((unsigned long)bs),
                      (int)kv.shape[0],
                      splits,
                      law,
                      sink_shift(SEL, window),
                      fused,
                      (int)window,
                      (int)row0_ll,
                      rpos ? 1 : 0,
                      plane,
                      rmode,
                      n_sec,
                      r_s0,
                      r_s1,
                      r_s2,
                      scale,
                      rscale };
    const auto* qp = (const uint16_t*)q.data;
    const auto* rp = (const uint16_t*)qr.data;
    const auto* kp = (const uint16_t*)kv.data;
    const auto* bp = (const int*)bt.data;
    const int* up = su ? (const int*)su->data : nullptr;
    const int* cp = cu ? (const int*)cu->data : nullptr;
    const int* lp = len ? (const int*)len->data : nullptr;
    const auto* sp = (const float*)sk.data;
    auto* op = (uint16_t*)o.data;
    auto* scr = (float*)a->scratch;
    const unsigned grid_y = (unsigned)((heads + 16 * hg - 1) / (16 * hg));
    unsigned* ctr = nullptr;
    bool last_reduce = false;
    static const bool s_last_reduce_env = []() {
        const char* e = std::getenv("RADIANCE_MLA_LAST_REDUCE");
        /* Default ON: the gate below still requires splits>1 && !fused &&
         * rows<=32 && rows*grid_y<=kMaxMlaSinkCtr. =0 is the kill-switch. */
        return !e || e[0] != '0';
    }();
    if (s_last_reduce_env && splits > 1 && !fused && rows <= kMaxMlaSinkRows &&
        rows * (long)grid_y <= kMaxMlaSinkCtr) {
        ctr = r4d::keyed_block(r4d::Keyed::MlaSink, (const void*)stream, (const void*)o.data,
                               (size_t)kMaxMlaSinkCtr * sizeof(unsigned));
        last_reduce = ctr != nullptr;
    }
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && rows <= 64;   /* decode heights */
    if constexpr (SEL) {
        static const int s_sel_pair_env = []() {
            const char* e = std::getenv("RADIANCE_MLA_SEL_PAIR");
            return !e || e[0] != '0' ? 1 : 0;
        }();
        const bool use_sel_pair = s_sel_pair_env != 0 && !form && !r4d_geti_or(a, "hg", 0) &&
                                  !kb_in && !chain && splits == 1 && !fused && !stable &&
                                  heads == 8 && bs == 4 && bt.shape[1] <= kSelUnionBlocks &&
                                  rows >= 64;
        if (use_sel_pair) {
            const dim3 pair_grid((unsigned)((rows + 1) / 2));
            const dim3 pair_block(128);
            if (kv8)
                return R4D_EMIT(stream, (mla_sink_sel_pair<true, true>), pair_grid, pair_block, 0,
                                qp, rp, kp, bp, lp, sp, op, m);
            return wide ? R4D_EMIT(stream, (mla_sink_sel_pair<true, false>), pair_grid, pair_block,
                                   0, qp, rp, kp, bp, lp, sp, op, m)
                        : R4D_EMIT(stream, (mla_sink_sel_pair<false, false>), pair_grid, pair_block,
                                   0, qp, rp, kp, bp, lp, sp, op, m);
        }
    }
    if constexpr (!SEL) {
        static const int s_bq4_env = []() {
            const char* e = std::getenv("RADIANCE_MLA_BQ4");
            /* Default BQ=2 (< 32 KiB LDS, 2 WG/CU, bit-identical to BQ=4); explicit
             * RADIANCE_MLA_BQ4=4 (or legacy '1') keeps BQ=4 for A/B, any other value
             * disables the bq4 path. */
            return !e || e[0] == '2' ? 2 : e[0] == '4' || e[0] == '1' ? 4 : 0;
        }();
        /* BQ=2 only: dead rows are guarded (row_live / rr >= m.rows) and the rtile grid
         * uses ceil(rows / BQ), so 2..15 rows tile cleanly (rows 2..5: a dead row in
         * the last rtile, mine-guarded loads/writes, empty grp range); BQ=4 keeps >= 16.
         * !stable and every other alignment/bounds check above are unchanged. */
        const bool use_bq4 = s_bq4_env != 0 && !form && !r4d_geti_or(a, "hg", 0) &&
                             splits == 1 && !fused && !stable &&
                             rows >= (s_bq4_env == 2 ? 2 : 16);
        if (use_bq4) {
            const unsigned n_rtiles = (unsigned)((rows + s_bq4_env - 1) / s_bq4_env);
            const unsigned n_htiles = (unsigned)((heads + 15) / 16);
            const dim3 bq4_grid(n_rtiles * n_htiles);
            const dim3 bq4_block((unsigned)(s_bq4_env * 128));
#define BQ4_EMIT2(BQ, WD, K8, CH)                                                                   \
    R4D_EMIT(stream, (mla_sink_bq4<BQ, WD, K8, CH>), bq4_grid, bq4_block, 0,                        \
             qp, rp, kp, bp, up, cp, sp, op, m)
#define BQ4_EMIT(BQ, WD, K8)                                                                       \
    (chain ? BQ4_EMIT2(BQ, WD, K8, r4dchain) : BQ4_EMIT2(BQ, WD, K8, R4dUnchained))
            if (s_bq4_env == 2) {
                if (kv8) return BQ4_EMIT(2, true, true);
                return wide ? BQ4_EMIT(2, true, false) : BQ4_EMIT(2, false, false);
            }
            if (kv8) return BQ4_EMIT(4, true, true);
            return wide ? BQ4_EMIT(4, true, false) : BQ4_EMIT(4, false, false);
#undef BQ4_EMIT
#undef BQ4_EMIT2
        }
    }
#define SINK_EMIT5(HG, WD, K8, FU, CH, KB, LR, SH)                                                  \
    R4D_EMIT(stream, (mla_sink_rows<HG, WD, K8, SEL, FU, CH, KB, LR, SH>),                         \
             dim3((unsigned)rows, (unsigned)((heads + 16 * HG - 1) / (16 * HG)), (unsigned)splits), \
             dim3(HG * 128), 0, qp, rp, kp, bp, up, cp, lp, sp, op, scr, ctr, m)
#define SINK_EMIT4(HG, WD, K8, FU, CH, KB, LR)                                                     \
    (share_softmax ? SINK_EMIT5(HG, WD, K8, FU, CH, KB, LR, true)                                  \
                   : SINK_EMIT5(HG, WD, K8, FU, CH, KB, LR, false))
#define SINK_EMIT3(HG, WD, K8, FU, KB, LR)                                                         \
    (chain ? SINK_EMIT5(HG, WD, K8, FU, r4dchain, KB, LR, false)                                   \
           : SINK_EMIT4(HG, WD, K8, FU, R4dUnchained, KB, LR))
#define SINK_EMIT2(HG, WD, K8, KB)                                                                 \
    (fused ? SINK_EMIT3(HG, WD, K8, true, KB, false)                                               \
           : (last_reduce ? SINK_EMIT3(HG, WD, K8, false, KB, true)                                \
                          : SINK_EMIT3(HG, WD, K8, false, KB, false)))
/* `kb`: one key buffer (a second workgroup a WGP) or two (a barrier a chunk fewer). */
#define SINK_EMIT(HG, WD, K8) (kb_eff == 1 ? SINK_EMIT2(HG, WD, K8, 1) : SINK_EMIT2(HG, WD, K8, 2))
    int rc;
    if (kv8) {
        if (hg == 4) rc = SINK_EMIT(4, true, true);
        else if (hg == 2) rc = SINK_EMIT(2, true, true);
        else rc = SINK_EMIT(1, true, true);
    } else if (hg == 4)
        rc = wide ? SINK_EMIT(4, true, false) : SINK_EMIT(4, false, false);
    else if (hg == 2)
        rc = wide ? SINK_EMIT(2, true, false) : SINK_EMIT(2, false, false);
    else
        rc = wide ? SINK_EMIT(1, true, false) : SINK_EMIT(1, false, false);
#undef SINK_EMIT
#undef SINK_EMIT2
#undef SINK_EMIT3
#undef SINK_EMIT4
#undef SINK_EMIT5
    if (rc == RAD_OK && splits > 1 && !last_reduce)
        rc = chain ? R4D_EMIT(stream, (merge_sink<r4dchain>), dim3((unsigned)rows, (unsigned)heads),
                              dim3(128), 0, (const float*)scr, sp, op, m)
                   : R4D_EMIT(stream, (merge_sink<R4dUnchained>),
                              dim3((unsigned)rows, (unsigned)heads), dim3(128), 0,
                              (const float*)scr, sp, op, m);
    return rc;
}

/* `stable 1`: every row of the declared M; `stable 0`: up to the split row cap. The selection's
 * `blocks` bounds its slots; a paged table's width is not known here, so the law's count. */
int64_t sink_scratch(const RadArgs* a, bool sel) {
    const long heads = r4d_geti_or(a, "heads", 0), rows = r4d_geti_or(a, "M", kRowsFull),
               window = sel ? 0 : r4d_geti_or(a, "window", 0), stable = r4d_geti_or(a, "stable", 0),
               blocks = sel ? r4d_geti_or(a, "blocks", 0) : 0, bs = r4d_geti_or(a, "block_size", 0);
    if (heads < 1 || heads > 64 || rows < 1 || rows > 65535 || window < 0 || stable < 0 ||
        stable > 1)
        return RAD_E_SHAPE;
    long long bbs = 0;
    if (sel && blocks > 0 && bs > 0 && !r4d_mul_ok(blocks, bs, &bbs)) return RAD_E_SHAPE;
    const int slots = sel && blocks > 0 && bs > 0 ? sink_slots(true, 0, bbs)
                                                  : sink_law(sel, window);
    if (slots <= 1) return 0;
    const long cap = std::min(rows, sink_rows_cap(sel, window, stable != 0));
    /* stable 1: the split form's partials up to the cap, the fused form's accumulator past it */
    return (stable ? std::max(cap * slots, rows) : cap * slots) * heads * PART * 4;
}
}  // namespace

extern "C" int r4d_rad_mla_attn_paged_sink(const RadArgs* a, RadStream stream) {
    return sink_body<false>(a, stream);
}
extern "C" int r4d_rad_mla_attn_sel_sink(const RadArgs* a, RadStream stream) {
    return sink_body<true>(a, stream);
}
/* Per row: 8 slots at a window of 512 and 64 heads 1.06 MiB (stable 0: 16 rows, 16.9 MiB; stable 1:
 * 48 rows at 32 heads, 24.2 MiB); 20 slots at window 0 and 32 heads 1.32 MiB (stable 0: 32 rows,
 * 42.3 MiB; stable 1: 48 rows, 60.4 MiB); the selection at blocks x block_size 2048 has 16 slots
 * (1.06 MiB a row at 32 heads: stable 1 48 rows, 48.4 MiB; 24.2 MiB at the 16 heads a rank has at
 * TP2). */
extern "C" int64_t r4d_rad_mla_attn_paged_sink_scratch(const RadArgs* a) {
    return sink_scratch(a, false);
}
extern "C" int64_t r4d_rad_mla_attn_sel_sink_scratch(const RadArgs* a) {
    return sink_scratch(a, true);
}
extern "C" void r4d_mla_sink_pin_form(int form) { g_sink_form = form; }
