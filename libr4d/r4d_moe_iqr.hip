// moe_gemm_q over routed experts stored as IQR weights (r4d_iqr.h): every expert's codes in VRAM at
// their own width, decoded where they are read.
//
// One kernel, the dense 16-token narrow tile (r4d_gemm_iqr.hip, iqr_m16_kernel) made run-aware. A
// block serves one run of sorted rows of one expert against a group of 16-row tiles of that
// expert's weight, and a wave decodes each 128-K unit of its tile where it reads it. Decode is the
// cost (about 300 vector instructions a unit and lane, whatever the code width), so the kernel is
// shaped to decode each unit once and to spend as little as it can beside that:
//
//   a run of one or two rows   takes no tile at all (dot_run): each decoded value's masked hash is
//                 dotted with its column's activation byte, which sums the hash's bytes and
//                 multiplies in one instruction. Nothing is packed, transposed or multiplied for
//                 token columns no row owns. A decode step's runs are almost all of this kind.
//   a longer run  transposes the unit into fragment order through the wave's LDS tile and runs its
//                 eight WMMA steps against each 16-row token tile the run reaches, the activation's
//                 fragments read from global memory where it sits in L2.
//
// There is no shared staging and no block barrier in the K loop; where a tile's K is shared between
// waves their partials are summed through LDS in ascending wave order. The output is the product
// within f32 rounding.
//
// Two grids over x, and the weight's tile groups over y:
//   decode   inside r4d_moe.hip's decode band. x is (16-row tile of the sorted rows, run within
//            it), T slots in all since a tile of r rows holds at most r runs. The block's first
//            wave finds the run from the expert offsets in one round of loads and the others take
//            it from LDS, so a decode step issues no map. A wave takes a tile and a block four
//            tiles; under twenty routed rows four waves share a wide-K tile (gate_up), and through
//            the middle of the band a narrow-K wave (down) takes two tiles in turn.
//   map      above it (a prefill chunk). x is an entry of the run map moe_blockmap_kernel builds in
//            the op's scratch, (expert, first row) at 64 rows an entry: a block decodes its
//            expert's tiles once for up to four token tiles, a wave a weight tile down all of K.
//            A large pass takes the packed map (moe_iqr_packmap_kernel) at 128 rows an entry and
//            eight token tiles a decode, the same bytes.
//
// The forms built are the computed trellis under one f32 scale a row (TrellisMad, kRowF32), IQR-V4's
// form for a feed-forward weight: the fold is the block's factor times the activation's scale, one
// fma a slot, and a row's scale meets its sum once at the store.

#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_emit.h"
#include "r4d_fp8_wmma.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"
#include "r4d_iqr.h"
#include "r4d_iqr_dec.h"
#include "r4d_keyed.h"
#include "r4d_moe_iqr_shape.h"
#include "r4d_moe_sort.h"

#include <algorithm>
#include <cstdio>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <mutex>

/* r4d_moe.hip: the run map of a grouped GEMM at `fm` rows a block, built in `scratch` by one
 * launch; its entry count bound, and the bytes it takes. */
long long r4d_moe_blockmap_cap(long long T, long long n_expert, long long fm);
long long r4d_moe_blockmap_bytes(long long cap);
int r4d_moe_blockmap_emit(RadStream s, const int32_t* off, uint32_t n_expert, uint32_t T,
                          uint32_t fm, uint32_t cap, uint32_t* map, bool skip_tail = false,
                          bool chain = false);
/* Whether T sorted rows over n_expert experts are served by the decode grid. */
bool r4d_moe_in_decode_band(long long T, long long n_expert);

namespace {

using namespace r4d_fp8;
using namespace r4d_iqr;
using namespace r4d_iqr_dev;
using r4d_moesort::kMaxExpert;
using r4d_moesort::wave_incl_scan_i32;

constexpr uint32_t kWave = 32, kBlock = 128;
/* Sorted rows a block serves: one WMMA tile of tokens. */
constexpr uint32_t kRows = 16;
constexpr uint32_t kShortRuns = 1u << 20, kCompactRuns = 128u, kRunStride = 4u;
constexpr uint32_t kZSkip = 1u << 21;
/* A run-map entry that owns no expert (r4d_moe.hip's kMapTail): dropped slots, zeroed. */
constexpr uint32_t kTail = 0xffffffffu;
/* The biased fold of the int8 tiles under one scale a block (r4d_gemm_8a8_prefill.h): a unit's
 * int32 sums start at 0x4B400000, so a slot read as an f32 is 12582912 plus its sum and one fma
 * folds it; 12582912 times the folded factors leaves every kRbFlush units and at the store. */
constexpr int kRbBias = 0x4B400000;
constexpr float kRbBiasF = 12582912.0f;
constexpr uint32_t kRbFlush = 8;

#define R4D_MOEIQR_CHK() do { hipError_t e_ = hipGetLastError();                    \
                              if (e_ != hipSuccess) return -100 - (int)e_; } while (0)

/* One class of experts (r4d_moe.hip's MoeCls): expert e is entry e >> cshift of class
 * e & (2^cshift - 1), each entry the expert's weight buffer and scale buffer in r4d_iqr.h's
 * layout; `n` its rows and `k` its K on this rank. */
struct IqrCls {
    const void* const* w;
    const void* const* s;
    uint32_t n, k;
    uint32_t fc, pad_;   /* its rows a part: n / parts */
};

/* Routed slot f's token, f / top_k, by the launch's reciprocal `inv_k` (0: top_k is 1): the high
 * half of f * (2^32 / top_k + 1) is the quotient for every f below 2^32 / top_k, and a slot index
 * is far below that. One multiply where a division is thirty instructions a lane. */
__device__ __forceinline__ uint32_t slot_token(uint32_t f, uint32_t inv_k) {
    return inv_k ? __umulhi(f, inv_k) : f;
}

/* A wave-uniform pointer held in scalar registers: its loads take their base from there and a
 * lane's offset beside it, with no 64-bit address arithmetic in the lanes. */
template <class T>
__device__ __forceinline__ T* uniform(T* p) {
    const uint64_t u = (uint64_t)p;
    /* the builtin returns an int: through uint32_t, or the low half sign-extends over the high */
    const uint64_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)u);
    const uint64_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)(u >> 32));
    return (T*)(hi << 32 | lo);
}

/* Vector-cache global loads with an opaque VGPR zero offset so LLVM emits global_load_b32/b64
 * rather than a scalar load behind r4d_chain_wait_vec() (zero stale-K$ violations under
 * tests/chain_scalar_audit.py). */
__device__ __forceinline__ uint32_t iqr_vload_u32(const void* p) {
    uint32_t zv = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(zv));
#endif
    return *(const __attribute__((address_space(1))) uint32_t*)((const uint8_t*)p + zv);
}
__device__ __forceinline__ uint64_t iqr_vload_u64(const void* p) {
    uint32_t zv = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(zv));
#endif
    return *(const __attribute__((address_space(1))) uint64_t*)((const uint8_t*)p + zv);
}

/* Pinned host-RAM pool extents registered per device activation arena by the engine
 * (Mover::pool_extents via r4d_moe_iqr_set_arena_host_pools, evicted automatically via
 * r4d::on_freed on Arena::release()), with a per-rank fallback (r4d_moe_iqr_set_host_pools) for
 * standalone selftests whose scratch lives outside an engine arena. Passed by value in kernarg to
 * moe_iqr_htf_map_kernel so every pool bound loads at a compile-time constant offset from s[0:1]
 * (audit-safe, tape-replay-safe, zero global-memory traffic). */
constexpr uint32_t kHtfMaxPools  = 16u;
constexpr uint32_t kHtfMaxRanks  = 16u;
constexpr uint32_t kHtfMaxArenas = 32u;
struct HtfPools {
    uint32_t n;
    uint32_t pad_;
    uint64_t lo[kHtfMaxPools];
    uint64_t hi[kHtfMaxPools];
};
static_assert(sizeof(HtfPools) + 128u <= 768u && sizeof(HtfPools) + 128u <= RAD_CHAIN_KARG_OFF,
              "moe_iqr_htf_map_kernel kernargs must fit ahead of kKargMax / RAD_CHAIN_KARG_OFF");

/* Data-race-free Boehm C++17 seqlock slot: all shared payload fields are std::atomic accessed
 * with memory_order_relaxed, bracketed by fetch_add(1, acq_rel) / store(s + 2, release) on
 * writers and load(acquire) / fence(acquire) / load(relaxed) on readers. */
struct HtfSlot {
    std::atomic<uint32_t> seq{0};
    std::atomic<uint64_t> arena_lo{0};
    std::atomic<uint64_t> arena_hi{0};
    std::atomic<uint32_t> n{0};
    std::atomic<uint64_t> lo[kHtfMaxPools]{};
    std::atomic<uint64_t> hi[kHtfMaxPools]{};
};
static HtfSlot g_htf_arenas[kHtfMaxArenas];
static HtfSlot g_htf_pools[kHtfMaxRanks];
static std::atomic<uint32_t> g_htf_arena_count{0};
static uint32_t g_htf_arena_cursor = 0u;
static std::mutex g_htf_pools_mu;

static inline HtfPools htf_build_pools(const uint64_t* lo, const uint64_t* hi, int n) {
    HtfPools next{};
    if (lo && hi && n > 0) {
        for (int i = 0; i < n && next.n < kHtfMaxPools; ++i) {
            if (hi[i] <= lo[i]) continue;
            next.lo[next.n] = lo[i];
            next.hi[next.n] = hi[i];
            ++next.n;
        }
    }
    return next;
}

static inline void htf_slot_write(HtfSlot& slot, uint64_t a_lo, uint64_t a_hi,
                                  const HtfPools& next) {
    const uint32_t s = slot.seq.fetch_add(1u, std::memory_order_acq_rel);
    slot.arena_lo.store(a_lo, std::memory_order_relaxed);
    slot.arena_hi.store(a_hi, std::memory_order_relaxed);
    slot.n.store(next.n, std::memory_order_relaxed);
    for (uint32_t i = 0u; i < kHtfMaxPools; ++i) {
        slot.lo[i].store(next.lo[i], std::memory_order_relaxed);
        slot.hi[i].store(next.hi[i], std::memory_order_relaxed);
    }
    slot.seq.store(s + 2u, std::memory_order_release);
}

static inline void htf_slot_read(const HtfSlot& slot, HtfPools* out) {
    for (;;) {
        const uint32_t s0 = slot.seq.load(std::memory_order_acquire);
        if (s0 & 1u) continue;
        HtfPools tmp{};
        const uint32_t cnt = slot.n.load(std::memory_order_relaxed);
        tmp.n = cnt <= kHtfMaxPools ? cnt : kHtfMaxPools;
        for (uint32_t i = 0u; i < tmp.n; ++i) {
            tmp.lo[i] = slot.lo[i].load(std::memory_order_relaxed);
            tmp.hi[i] = slot.hi[i].load(std::memory_order_relaxed);
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (s0 == slot.seq.load(std::memory_order_relaxed)) {
            *out = tmp;
            return;
        }
    }
}

static inline bool htf_slot_try_match(const HtfSlot& slot, uint64_t addr, HtfPools* out) {
    for (;;) {
        const uint32_t s0 = slot.seq.load(std::memory_order_acquire);
        if (s0 & 1u) continue;
        const uint64_t alo = slot.arena_lo.load(std::memory_order_relaxed);
        const uint64_t ahi = slot.arena_hi.load(std::memory_order_relaxed);
        if (ahi <= alo || addr < alo || addr >= ahi) {
            std::atomic_thread_fence(std::memory_order_acquire);
            if (s0 == slot.seq.load(std::memory_order_relaxed)) return false;
            continue;
        }
        HtfPools tmp{};
        const uint32_t cnt = slot.n.load(std::memory_order_relaxed);
        tmp.n = cnt <= kHtfMaxPools ? cnt : kHtfMaxPools;
        for (uint32_t i = 0u; i < tmp.n; ++i) {
            tmp.lo[i] = slot.lo[i].load(std::memory_order_relaxed);
            tmp.hi[i] = slot.hi[i].load(std::memory_order_relaxed);
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (s0 == slot.seq.load(std::memory_order_relaxed)) {
            *out = tmp;
            return true;
        }
    }
}

static void htf_arena_recount_locked() {
    uint32_t live = 0u;
    for (uint32_t i = 0u; i < kHtfMaxArenas; ++i) {
        const uint64_t alo = g_htf_arenas[i].arena_lo.load(std::memory_order_relaxed);
        const uint64_t ahi = g_htf_arenas[i].arena_hi.load(std::memory_order_relaxed);
        if (ahi > alo) ++live;
    }
    g_htf_arena_count.store(live, std::memory_order_release);
}

static void htf_arena_freed(const char* lo_p, const char* hi_p) {
    const uint64_t flo = (uint64_t)(uintptr_t)lo_p;
    const uint64_t fhi = (uint64_t)(uintptr_t)hi_p;
    if (fhi <= flo) return;
    std::lock_guard<std::mutex> lk(g_htf_pools_mu);
    const HtfPools empty{};
    for (uint32_t i = 0u; i < kHtfMaxArenas; ++i) {
        const uint64_t alo = g_htf_arenas[i].arena_lo.load(std::memory_order_relaxed);
        const uint64_t ahi = g_htf_arenas[i].arena_hi.load(std::memory_order_relaxed);
        if (ahi > alo && alo < fhi && ahi > flo) htf_slot_write(g_htf_arenas[i], 0u, 0u, empty);
    }
    htf_arena_recount_locked();
}
[[maybe_unused]] static const int g_htf_arena_reg = r4d::on_freed(htf_arena_freed);

static inline HtfPools htf_pools_for_launch(const void* scratch, int rank) {
    HtfPools out{};
    if (scratch && g_htf_arena_count.load(std::memory_order_acquire) > 0u) {
        const uint64_t addr = (uint64_t)(uintptr_t)scratch;
        for (uint32_t i = 0u; i < kHtfMaxArenas; ++i)
            if (htf_slot_try_match(g_htf_arenas[i], addr, &out)) return out;
    }
    if (rank >= 0 && rank < (int)kHtfMaxRanks) htf_slot_read(g_htf_pools[rank], &out);
    return out;
}

__device__ __forceinline__ bool htf_is_host(uint64_t addr, const HtfPools& pl) {
    if (pl.n == 0u) return false;
    bool hit = false;
#pragma unroll
    for (uint32_t i = 0u; i < kHtfMaxPools; ++i)
        hit = hit || (i < pl.n && addr >= pl.lo[i] && addr < pl.hi[i]);
    return hit;
}

/* A run of NR rows, NR at most kDotRows, without the WMMA tile: lane l holds columns 4l .. 4l + 3
 * of each unit, and a value's masked hash dotted with its column's activation byte, repeated in
 * each byte, sums the hash's bytes and multiplies in one instruction (the GEMV of
 * r4d_gemm_iqr.hip). Nothing is packed, transposed through LDS or multiplied for token columns no
 * row owns: a unit costs its decode and one dot a value and row. A row's dot starts at 0x4B400000
 * less 126 times the lane's activation sum, so read as an f32 it is 12582912 plus the lane's sum
 * and one fma folds it; 12582912 times the factors leaves at the end. Returns lane l's share: row
 * m's sum over the wave of tile row red16_row(l), in v[m]. */
constexpr uint32_t kDotRows = 2;
template <class F, uint32_t KW, uint32_t NR>
__device__ __forceinline__ void dot_run(const Ctx& c, uint32_t rt, uint32_t kph, uint32_t lane,
                                        const int8_t* const (&xrow)[kDotRows],
                                        const float* const (&xsr)[kDotRows], uint32_t ash,
                                        float (&v)[kDotRows], bool zskip) {
    using D = Dec<F>;
    constexpr Form ff{ F::KIND, F::B, F::LV, F::L, F::LRB, F::SC, 0 };
    const r4d_iqr_gu32 ab = (r4d_iqr_gu32)(c.W + aux_off(ff, c.N, (int64_t)c.nkb * 128));
    const r4d_iqr_gf32 cf = (r4d_iqr_gf32)(c.S + cf_off(ff, c.N, (int64_t)c.nkb * 128));
    const uint32_t A = (uint32_t)__builtin_amdgcn_readfirstlane((int)ab[0]);
    const uint32_t Bc = (uint32_t)__builtin_amdgcn_readfirstlane((int)ab[1]);
    if constexpr (KW == 1u) {
        if (c.nkb == 1u) {
            uint32_t xc1[NR], xs1[NR][4];
            float xsc1[NR], s1[NR], acc1[NR][16];
            int b01[NR];
            bool nz1 = false;
#pragma unroll
            for (uint32_t m = 0; m < NR; ++m) {
                xc1[m]  = *(const uint32_t*)(xrow[m] + 4u * lane);
                xsc1[m] = xsr[m][0];
                nz1 = nz1 || (xsc1[m] != 0.0f && xc1[m] != 0u);
            }
            if (zskip && __builtin_amdgcn_ballot_w32(nz1) == 0u) {
#pragma unroll
                for (uint32_t m = 0; m < kDotRows; ++m) v[m] = 0.0f;
                return;
            }
            const typename D::Raw cur1 = D::fetch(c, rt, 0u, lane, zskip ? nz1 : true);
            const float fb1 = cf[0];
#pragma unroll
            for (uint32_t m = 0; m < NR; ++m) {
#pragma unroll
                for (uint32_t e = 0; e < 4; ++e)
                    xs1[m][e] = __builtin_amdgcn_perm(0u, xc1[m], e * 0x01010101u);
                s1[m] = fb1 * xsc1[m];
                b01[m] = -__builtin_amdgcn_sudot4(true, (int)xc1[m], false, 0x7E7E7E7E, 0, false);
            }
            uint32_t cw1[4][D::NW], mw1[4][D::NW];
            D::columns(cur1, cw1);
            D::mids(cw1, mw1);
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) {
                int d1[NR];
#pragma unroll
                for (uint32_t m = 0; m < NR; ++m) d1[m] = b01[m];
#pragma unroll
                for (uint32_t e = 0; e < 4; ++e) {
                    const uint32_t h = (__umul24(D::state(cw1, mw1, q, e), A) + Bc) & 0x3F3F3F3Fu;
#pragma unroll
                    for (uint32_t m = 0; m < NR; ++m)
                        d1[m] = __builtin_amdgcn_sudot4(false, (int)h, true, (int)xs1[m][e], d1[m], false);
                }
#pragma unroll
                for (uint32_t m = 0; m < NR; ++m)
                    acc1[m][15u - q] = (float)d1[m] * s1[m];
            }
#pragma unroll
            for (uint32_t m = 0; m < NR; ++m) v[m] = red16(acc1[m], lane);
#pragma unroll
            for (uint32_t m = NR; m < kDotRows; ++m) v[m] = 0.0f;
            return;
        }
    }
    float acc[NR][16];
#pragma unroll
    for (uint32_t m = 0; m < NR; ++m)
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) acc[m][q] = 0.0f;
    uint32_t xc[NR], xn[NR];
    float xsc[NR], xsn[NR];
    bool cur_nz = false, nxt_nz = false;
#pragma unroll
    for (uint32_t m = 0; m < NR; ++m) {
        xc[m]  = kph < c.nkb ? *(const uint32_t*)(xrow[m] + kph * kBlock + 4u * lane) : 0u;
        xsc[m] = kph < c.nkb ? xsr[m][kph >> ash] : 0.0f;
        cur_nz = cur_nz || (xsc[m] != 0.0f && xc[m] != 0u);
        xn[m]  = (kph + KW < c.nkb) ? *(const uint32_t*)(xrow[m] + (kph + KW) * kBlock + 4u * lane) : 0u;
        xsn[m] = (kph + KW < c.nkb) ? xsr[m][(kph + KW) >> ash] : 0.0f;
        nxt_nz = nxt_nz || (xsn[m] != 0.0f && xn[m] != 0u);
    }
    const bool cur_live = zskip ? cur_nz : (kph < c.nkb);
    typename D::Raw cur{}, nxt{};
    if (kph < c.nkb && (!zskip || __builtin_amdgcn_ballot_w32(cur_live) != 0u))
        cur = D::fetch(c, rt, kph, lane, cur_live);
    for (uint32_t kb = kph; kb < c.nkb; kb += KW) {
        if (kb + KW < c.nkb) {
            const bool nxt_live = zskip ? nxt_nz : true;
            if (!zskip || __builtin_amdgcn_ballot_w32(nxt_live) != 0u)
                nxt = D::fetch(c, rt, kb + KW, lane, nxt_live);
        }
        uint32_t xnn[NR]{};
        float xsnn[NR]{};
        bool nn_nz = false;
        if (kb + 2u * KW < c.nkb) {
#pragma unroll
            for (uint32_t m = 0; m < NR; ++m) {
                xnn[m]  = *(const uint32_t*)(xrow[m] + (kb + 2u * KW) * kBlock + 4u * lane);
                xsnn[m] = xsr[m][(kb + 2u * KW) >> ash];
                nn_nz = nn_nz || (xsnn[m] != 0.0f && xnn[m] != 0u);
            }
        }
        if (!zskip || __builtin_amdgcn_ballot_w32(cur_nz) != 0u) {
            const float fb = cf[kb];
            uint32_t xs[NR][4];
            float s[NR];
            int b0[NR];
#pragma unroll
            for (uint32_t m = 0; m < NR; ++m) {
#pragma unroll
                for (uint32_t e = 0; e < 4; ++e)
                    xs[m][e] = __builtin_amdgcn_perm(0u, xc[m], e * 0x01010101u);
                s[m] = fb * xsc[m];
                b0[m] = kRbBias - __builtin_amdgcn_sudot4(true, (int)xc[m], false, 0x7E7E7E7E, 0, false);
            }
            uint32_t cw[4][D::NW], mw[4][D::NW];
            D::columns(cur, cw);
            D::mids(cw, mw);
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) {
                int d[NR];
#pragma unroll
                for (uint32_t m = 0; m < NR; ++m) d[m] = b0[m];
#pragma unroll
                for (uint32_t e = 0; e < 4; ++e) {
                    const uint32_t h = (__umul24(D::state(cw, mw, q, e), A) + Bc) & 0x3F3F3F3Fu;
#pragma unroll
                    for (uint32_t m = 0; m < NR; ++m)
                        d[m] = __builtin_amdgcn_sudot4(false, (int)h, true, (int)xs[m][e], d[m], false);
                }
                /* the stream's position q is tile row 15 - q; subtract kRbBiasF before scaling so
                 * (__int_as_float(0x4B400000 + dot) - 12582912.0f) is bit-identical (0 ULP) to
                 * (float)dot with zero FP32 cancellation and VOPD-pairable v_add_f32. */
#pragma unroll
                for (uint32_t m = 0; m < NR; ++m) {
                    const float r = __int_as_float(d[m]) - kRbBiasF;
                    acc[m][15u - q] = __builtin_fmaf(r, s[m], acc[m][15u - q]);
                }
            }
        }
        cur = nxt;
        cur_nz = nxt_nz;
        nxt_nz = nn_nz;
#pragma unroll
        for (uint32_t m = 0; m < NR; ++m) {
            xc[m]  = xn[m];
            xsc[m] = xsn[m];
            xn[m]  = xnn[m];
            xsn[m] = xsnn[m];
        }
    }
#pragma unroll
    for (uint32_t m = 0; m < NR; ++m) v[m] = red16(acc[m], lane);
#pragma unroll
    for (uint32_t m = NR; m < kDotRows; ++m) v[m] = 0.0f;
}

/* One wave of a decode block finds run `jrun` inside [r0, rN) over `NPT` consecutive experts
 * per lane (8 for n_expert <= 256, 16 up to kMaxExpert), storing {e, rs, re, nruns} in `s_sel`. */
template <uint32_t NPT>
__device__ __forceinline__ void moe_iqr_find_run(const int32_t* __restrict__ off,
                                                 uint32_t n_expert, uint32_t live, uint32_t r0,
                                                 uint32_t rN, uint32_t jrun, uint32_t lane,
                                                 uint32_t* __restrict__ s_sel) {
    uint32_t cv[NPT + 1];
#pragma unroll
    for (uint32_t k = 0; k <= NPT; ++k) {
        const uint32_t x = lane * NPT + k;
        const uint32_t o = x < n_expert ? (uint32_t)off[x] : live;
        cv[k] = o < r0 ? r0 : o > rN ? rN : o;
    }
    uint32_t pm = 0;
#pragma unroll
    for (uint32_t k = 0; k < NPT; ++k) pm |= (cv[k] < cv[k + 1] ? 1u : 0u) << k;
    const uint32_t cnt = (uint32_t)__builtin_popcount(pm);
    const uint32_t inc = (uint32_t)wave_incl_scan_i32((int32_t)cnt, lane);
    if (lane == kWave - 1) s_sel[3] = inc;
    const uint32_t before = inc - cnt;
    if (jrun >= before && jrun < before + cnt) {
        /* the lane's (jrun - before)-th run: a search of its mask by halves */
        uint32_t rem = jrun - before, pos = 0, bits = pm;
#pragma unroll
        for (uint32_t h = NPT / 2u; h; h >>= 1) {
            const uint32_t c = (uint32_t)__builtin_popcount(bits & ((1u << h) - 1u));
            const bool up = rem >= c;
            rem -= up ? c : 0u;
            pos += up ? h : 0u;
            bits = up ? bits >> h : bits;
        }
        const uint32_t ex = lane * NPT + pos;
        const uint32_t oa = (uint32_t)off[ex], ob = (uint32_t)off[ex + 1];
        s_sel[0] = ex;
        s_sel[1] = oa > r0 ? oa : r0;
        s_sel[2] = ob < rN ? ob : rN;
    }
}

/* KW waves across a tile's K, RTB tiles a block: a wide-K projection (gate_up) takes four waves a
 * tile, a narrow one (down, two or three 128-K blocks a rank) one wave a tile and four tiles a
 * block. MAP: the run-map grid, whose block serves NT token tiles of its run; PK: its entries are
 * packed ones, (expert | rows << 16, first row), from moe_iqr_packmap_kernel. */

/* ML5-06 PR2: exact relu2c_t<true,true> (limit a power of two, bf16-rounded clamp, squared)
 * + FWHT-128 + group-128 int8 quantisation, as in relu2_clamped_had_quant_i8g's fast path. */
__device__ __forceinline__ float moe_iqr_fast_tanh_pos(float x) {
    const float e = __builtin_amdgcn_exp2f(x * (-2.8853900817779268147f));
    const float t = (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e);
    return x < 0.004f ? x : t;
}
template <bool EXACT_INV, bool ROUND>
__device__ __forceinline__ float moe_iqr_relu2c_t(float v, float limit, float inv) {
    const float vp = (v <= 0.0f) ? 0.0f : v;
    const float x = EXACT_INV ? (vp * inv) : (vp / limit);
    float t = limit * moe_iqr_fast_tanh_pos(x);
    if constexpr (ROUND) t = bf16w_hi(bf16_hi_rne_nan(t));
    return t * t;
}
__device__ __forceinline__ float moe_iqr_wave_max(float v) {
    v = fmaxf(v, r4d_xor_lane<16>(v)); v = fmaxf(v, r4d_xor_lane<8>(v));
    v = fmaxf(v, r4d_xor_lane<4>(v));  v = fmaxf(v, r4d_xor_lane<2>(v));
    v = fmaxf(v, r4d_xor_lane<1>(v));  return v;
}

/* Compact per-expert variable-width table in kernargs (32 B, SGPR-uniform): up to kMwMaxRuns
 * contiguous expert runs [prev_end, end[r]) with width dim[r] (N_e on w1, K_e on w2).
 * end[0] == 0 disables multi-width lookup with zero overhead on uniform-width layers. */
constexpr uint32_t kMwMaxRuns = 8u;
struct IqrMwRuns {
    uint16_t end[kMwMaxRuns];
    uint16_t dim[kMwMaxRuns];
};

#define R4D_MOEIQR_PARAMS                                                                         \
    const int8_t* __restrict__ X, const float* __restrict__ XS, const IqrCls c_0,                 \
    const IqrCls c_1, const IqrCls c_2, const IqrCls c_3, const int32_t* __restrict__ sorted,     \
    const int32_t* __restrict__ off, uint16_t* __restrict__ Y, const uint32_t* __restrict__ map,  \
    uint32_t T, uint32_t fy, uint32_t n_expert, uint32_t inv_k, uint32_t x_ld, uint32_t xs_ld,    \
    uint32_t y_ld, uint32_t mode, uint32_t run_tiles, uint32_t inv_ft, uint32_t grid_fast,         \
    uint32_t grid_m, uint32_t grid_s,                                                             \
    int8_t* __restrict__ YQ, float* __restrict__ YS, uint32_t q_ld, uint32_t s_ld, float r_limit,  \
    float r_inv, uint32_t r_round, const IqrMwRuns mw
/* PAIRS: the decode grid's wide-K form for a step longer than one token. Every row is
 * dot_run's, a pair at a time, at this KW — the one-token step's accumulation, not the WMMA
 * tile's. A run of one or two rows already is; a longer one is the same function repeated. */
template <class F, uint32_t KW, uint32_t RTB, bool MAP, uint32_t NT, uint32_t TPW, bool PK = false,
          bool PAIRS = false, bool FUSED = false, bool MIXED = false, uint32_t FUS = 0u>
__device__ __forceinline__ void moe_iqr_body(R4D_MOEIQR_PARAMS, uint32_t bx, uint32_t by) {
    (void)grid_fast; (void)grid_m; (void)grid_s;
    using D = Dec<F>;
    static_assert(D::MAD && F::SC == kRowF32 && F::LRB == 0,
                  "the routed kernel reads a computed trellis under one f32 scale a row");
    static_assert(NT == 1u || (MAP && KW == 1u),
                  "several token tiles a block: the run map's grid, a wave a weight tile");
    static_assert(TPW == 1u || KW == 1u || FUSED, "whole K or FUSED dot_run split-K");
    static_assert(!PK || MAP, "packed entries: the run map's grid");
    static_assert(!FUSED || (!MAP && !PAIRS && !MIXED && KW == 4u && RTB == 1u && TPW == 8u && NT == 1u),
                  "fused epilogue: KW=4, one 128-column group (8x16) per wave, 4 waves/block");
    constexpr uint32_t fus_kind = FUS ? FUS : (FUSED ? 1u : 0u);
    static_assert(!PAIRS || (!MAP && NT == 1u),
                  "paired dot rows: the decode grid, one token tile a block");
    constexpr uint32_t NW = KW * RTB, NTHR = NW * kWave, kCols = RTB * TPW * 16u;
    /* `mode`: bit 0 `a_sorted`, bits 1-2 the class shift, bit 3 the activation's scale per 256 of
     * K, bit 4 `skip_tail`, bit 5 `yfast`, bit 6 `allow_dot`, bit 7 compact grid (B==1),
     * bits 8-15 `parts`, bits 16-18 `skip_mod6 + 1`, bit 20 short search (B==1),
     * bit 21 `kZSkip` (bit-exact ReLU^2 zero-block/lane skip). */
    const uint32_t a_sorted = mode & 1u, cshift = (mode >> 1) & 3u, ash = (mode >> 3) & 1u;
    const bool skip_tail = (mode & 16u) != 0u;
    const bool zskip = (mode & kZSkip) != 0u;
    (void)(mode >> 8);
    /* the waves' transpose tiles, then their partials (8 x 32 floats a wave, in its own tile) */
    __shared__ __attribute__((aligned(16))) uint8_t s_tr[NW * kTrBytes];
    static_assert(8u * kWave * 4u <= kTrBytes, "a wave's partials in its transpose tile");
    __shared__ uint32_t s_sel[4];
    __shared__ float s_fus[FUSED ? 4u : kDotRows][128];  /* FUSED only: one 128-group, up to 4 batch rows */
    __shared__ float s_fus_up[FUS == 2u ? 4u : 1u][128];  /* FUSED==2 (SwiGLU) only: up half */
    auto red = [&](uint32_t w) { return (float*)(s_tr + w * kTrBytes); };
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const uint32_t ycol0 = by * kCols;
    /* Rows [ra, rb) of the block's columns, zeroed: dropped slots, which no run owns. */
    auto zero_rows = [&](uint32_t ra, uint32_t rb) {
        if constexpr (FUSED) {
            for (uint32_t x = tid; x < (rb - ra) * 128u; x += NTHR)
                YQ[(size_t)(ra + x / 128u) * q_ld + (size_t)by * 128u + x % 128u] = 0;
            for (uint32_t r = ra + tid; r < rb; r += NTHR)
                YS[(size_t)r * s_ld + by] = 1.0f;
            return;
        }
        for (uint32_t x = tid; x < (rb - ra) * kCols; x += NTHR)
            Y[(size_t)(ra + x / kCols) * y_ld + ycol0 + x % kCols] = 0;
    };

    /* ---- the block's run: expert e, sorted rows [rs, re). */
    uint32_t e, rs, re;
    if constexpr (MAP) {
        if (bx >= map[0]) return;
        e = map[1 + 2 * bx];
        rs = map[2 + 2 * bx];
        if (e == kTail) {
            zero_rows(rs, rs + kRows * NT < T ? rs + kRows * NT : T);
            return;
        }
        if constexpr (PK) {
            /* a packed entry: the expert, and the entry's rows above it */
            re = rs + (e >> 16);
            e &= 0xFFFFu;
        } else {
            const uint32_t oe = (uint32_t)off[e + 1];
            re = oe < T ? oe : T;
            if (re > rs + kRows * NT) re = rs + kRows * NT;
        }
    } else {
        /* The (tile, run) grid. Skip empty tail tiles (live <= r0) before touching off[0..n_expert)
         * or taking an LDS barrier; only jrun == 0 zeroes their dropped rows. */
        static_assert(kMaxExpert % kWave == 0 && (kMaxExpert / kWave) <= 16,
                      "a lane's experts in one mask");
        const uint32_t r0 = (bx / kRows) * kRows, jrun = bx % kRows;
        if (r0 >= T) return;
        const uint32_t live = (uint32_t)off[n_expert];
        const uint32_t rN = r0 + kRows < T ? r0 + kRows : T;
        if (live <= r0) {
            if (jrun == 0u && !skip_tail) zero_rows(r0, rN);
            return;
        }
        const bool short_runs = (mode & kShortRuns) != 0;
        if (short_runs && jrun >= moe_run_slots((uint32_t)off[0], live, r0, rN)) return;
        if (wave == 0u) {
            if (n_expert <= 64u)
                moe_iqr_find_run<2u>(off, n_expert, live, r0, rN, jrun, lane, s_sel);
            else if (n_expert <= 256u)
                moe_iqr_find_run<8u>(off, n_expert, live, r0, rN, jrun, lane, s_sel);
            else
                moe_iqr_find_run<kMaxExpert / kWave>(off, n_expert, live, r0, rN, jrun, lane, s_sel);
        }
        lds_barrier();
        /* The tile's dropped slots, by one of its blocks. */
        if (jrun == 0u && !skip_tail && live < rN) zero_rows(live, rN);
        if (jrun >= s_sel[3]) return;
        e = s_sel[0];
        rs = s_sel[1];
        re = s_sel[2];
    }
    /* The run is the block's: in scalar registers, and with it the expert's buffers. */
    e = __builtin_amdgcn_readfirstlane(e);
    rs = __builtin_amdgcn_readfirstlane(rs);
    re = __builtin_amdgcn_readfirstlane(re);
    const uint32_t nrows = re - rs;

    const uint32_t skip = (mode >> 16) & 7u;
    if (skip && e % 6u == skip - 1u) {
        zero_rows(rs, re);
        return;
    }
    const uint32_t wi = skip ? e - (e + 6u - skip) / 6u : e >> cshift;

    /* ---- the expert's class and buffers, and this wave's tile of it. */
    typedef const void* const __attribute__((address_space(1)))* r4d_iqr_gvp;
    const uint32_t cls = e & ((1u << cshift) - 1u);
    const IqrCls C = cls == 0u ? c_0 : cls == 1u ? c_1 : cls == 2u ? c_2 : c_3;
    Ctx c{};
    c.W = uniform((const uint8_t*)((r4d_iqr_gvp)C.w)[wi]);
    c.S = uniform((const uint8_t*)((r4d_iqr_gvp)C.s)[wi]);
    c.tab = nullptr;
    c.N = C.n;
    c.nkb = C.k / kBlock;
    c.run_tiles = run_tiles;
    /* A part of the output is as wide as the widest class's; a narrower class fills each part's
     * leading columns and the rest are zero (r4d_moe.hip's `parts`).
     * MIXED (opt-in RADIANCE_IQR_MIXED_K=1, KW=4/RTB=2 only): short runs (<= 2 rows) take the
     * whole-K tile path — one wave a 16-column tile over all K — while longer runs keep KW=4
     * split-K. Eight waves cover a 128-column group, so only by % 4 == 0 blocks work for them. */
    const bool whole_k = MIXED && nrows <= kDotRows;
    const uint32_t rtb = whole_k ? wave : wave / KW, kph = whole_k ? 0u : wave % KW;
    /* `fy` is a part's rows at the widest class and `inv_ft` the reciprocal of its tiles (0: one
     * part), the launch's, so the wave's part and tile cost a multiply, not two divisions. */
    uint32_t fc = C.fc;
    const uint32_t ft = fy / 16u;
    if (mw.end[0] != 0u) {
        /* Resolve expert `e`'s exact width from the SGPR-resident multi-width table:
         * - sorted-order (w2 down): override K-blocks (`c.nkb = dim_e / 128`);
         * - token-order (w1 gate_up): override `c.N` / `fc`, and skip dead output tiles
         *   (`ycol0 >= c.N` when parts == 1) before touching activations or weights. */
        uint32_t de = mw.dim[0];
#pragma unroll
        for (uint32_t r = 1u; r < kMwMaxRuns; ++r)
            if (mw.end[r] != 0u && e >= (uint32_t)mw.end[r - 1u]) de = mw.dim[r];
        if (a_sorted) {
            c.nkb = de / kBlock;
        } else {
            const uint32_t parts_ = (mode >> 8) & 0xffu;
            c.N = de;
            fc = parts_ > 1u ? (de / parts_) : de;
            /* Early-exit dead padded workgroups on both single-part (w1 ReLU^2) and multi-part
             * (w1 SwiGLU gate_up, parts_ == 2) when every output tile in the block lies past
             * this expert's active width `fc` (aligned to 128 so downstream FWHT-128 groups in
             * [0, fc) never mix with skipped tail columns). */
            const uint32_t blk_col0 = whole_k ? (by / 4u) * 128u : ycol0;
            const uint32_t blk_cols = whole_k ? 128u : kCols;
            if (parts_ == 1u) {
                if (blk_col0 >= c.N) return;
            } else if (parts_ >= 2u && (fc & 127u) == 0u) {
                const uint32_t ty0 = blk_col0 / 16u;
                const uint32_t ty1 = (blk_col0 + blk_cols - 1u) / 16u;
                const uint32_t p0 = inv_ft ? __umulhi(ty0, inv_ft) : 0u;
                const uint32_t p1 = inv_ft ? __umulhi(ty1, inv_ft) : 0u;
                if (p0 == p1 && (ty0 - p0 * ft) * 16u >= fc) return;
            }
        }
    }

    /* ---- the run's activation rows, the same for every weight tile of the wave. In the decode
     * band (!MAP), a run of one or two rows takes the dot path (drow); in the prefill run-map grid
     * (MAP), every run takes the tile path so a token's output is invariant to how many other
     * tokens in the chunk route to the same expert (required for prefix-cache KV exactness).
     * Token tile j is the run's rows 16 j .. 16 j + 15, and a lane's token in it is its fragment
     * column's sorted row, the run's last row past the run (those columns are not stored).
     * gate_up gathers the token's row, down reads the sorted row. */
    const bool allow_dot = (mode & 64u) != 0u;
    const bool dot = !whole_k && (!MAP || allow_dot) && nrows <= kDotRows;
    const uint32_t col = frag_c(lane);
    const int8_t* drow[kDotRows];
    const float* dsr[kDotRows];
    bool dok[kDotRows];
    /* Past four token tiles a block the rows' token indices fit in one 32-bit VGPR per tile
     * instead of two separate byte/scale offsets (`-NT` VGPRs), keeping NT=8/10 spill-free. */
    constexpr bool XO = NT > 4u;
    const int8_t* xrow[NT];
    const float* xsr[NT];
    bool okr[NT];
    uint32_t tok_v[NT], okm = 0u;
    const uint32_t fk0 = frag_k0(lane);
    if (dot) {
#pragma unroll
        for (uint32_t m = 0; m < kDotRows; ++m) {
            const uint32_t sr = rs + (m < nrows ? m : nrows - 1u);
            const int32_t fr = a_sorted ? 0 : (int32_t)__builtin_amdgcn_readfirstlane((uint32_t)sorted[sr]);
            const uint32_t tk = a_sorted ? sr : (fr < 0 ? 0u : slot_token((uint32_t)fr, inv_k));
            dok[m] = a_sorted || fr >= 0;
            drow[m] = X + (size_t)tk * x_ld;
            dsr[m] = XS + (size_t)tk * xs_ld;
        }
    } else {
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            const uint32_t rj = j * kRows + col;
            const uint32_t srow = rs + (rj < nrows ? rj : nrows - 1u);
            const int32_t f = a_sorted ? 0 : sorted[srow];
            const uint32_t tok = a_sorted ? srow : (f < 0 ? 0u : slot_token((uint32_t)f, inv_k));
            if constexpr (XO) {
                tok_v[j] = tok;
                okm |= ((a_sorted || f >= 0) ? 1u : 0u) << j;
            } else {
                xrow[j] = X + (size_t)tok * x_ld + fk0;
                xsr[j] = XS + (size_t)tok * xs_ld;
                okr[j] = a_sorted || f >= 0;
            }
        }
    }

    uint32_t fus_rbase = 0, fus_batch = 0;  /* FUSED batch loop state */
    /* ---- one weight tile of the wave: `ty` among the block's column tiles. */
    auto tile = [&](const uint32_t ty) {
    if constexpr (FUSED) {
        const uint32_t tw_ = ty % TPW;
        auto info_ = [&](uint32_t ty_, uint32_t& part_, bool& pad_, uint32_t& rt_, uint32_t& row0_) {
            part_ = inv_ft ? __umulhi(ty_, inv_ft) : 0u;
            const uint32_t tin_ = ty_ - part_ * ft;
            pad_ = tin_ * 16u >= fc;
            rt_ = part_ * (fc / 16u) + tin_; row0_ = rt_ * 16u;
        };
        auto stage_ = [&](uint32_t rt_, uint32_t row0_, bool pad_, float (&dest)[4][128]) {
            for (uint32_t base = 0; base < fus_batch; base += kDotRows) {
                const uint32_t nr = fus_batch - base > kDotRows ? kDotRows : fus_batch - base;
                const int8_t* prow[kDotRows]; const float* psr[kDotRows]; bool pok[kDotRows];
#pragma unroll
                for (uint32_t m = 0; m < kDotRows; ++m) {
                    const uint32_t sr = rs + fus_rbase + base + (m < nr ? m : 0u);
                    const int32_t fr = a_sorted ? 0 : (int32_t)__builtin_amdgcn_readfirstlane((uint32_t)sorted[sr]);
                    const uint32_t tk = a_sorted ? sr : (fr < 0 ? 0u : slot_token((uint32_t)fr, inv_k));
                    pok[m] = a_sorted || fr >= 0;
                    prow[m] = X + (size_t)tk * x_ld; psr[m] = XS + (size_t)tk * xs_ld;
                }
                float v[kDotRows];
#pragma unroll
                for (uint32_t m = 0; m < kDotRows; ++m) v[m] = 0.0f;
                if (!pad_) {
                    if (nr == 1u) dot_run<F, KW, 1u>(c, rt_, kph, lane, prow, psr, ash, v, false);
                    else          dot_run<F, KW, 2u>(c, rt_, kph, lane, prow, psr, ash, v, false);
                }
                float o = r4d_pick(lane < 16u, v[0], v[1]);
                red(wave)[lane] = o;
                __syncthreads();
                if (kph == 0u) {
                    o = 0.0f;
#pragma unroll
                    for (uint32_t w = 0; w < KW; ++w) o += red(w)[lane];
                    const uint32_t m = lane >> 4, q = red16_row(lane);
                    if (m < nr) dest[base + m][tw_ * 16u + q] = !pad_ && pok[m]
                        ? bf16w_hi(bf16_hi_rne_nan(o * row_scale<F>(c, row0_ + q))) : 0.0f;
                }
                __syncthreads();
            }
        };
        if constexpr (fus_kind == 2u) {
            uint32_t part_; bool pad_; uint32_t rt_, row0_;
            info_(ty, part_, pad_, rt_, row0_); stage_(rt_, row0_, pad_, s_fus);
            info_(ty + ft, part_, pad_, rt_, row0_); stage_(rt_, row0_, pad_, s_fus_up);
        } else {
            uint32_t part_; bool pad_; uint32_t rt_, row0_;
            info_(ty, part_, pad_, rt_, row0_); stage_(rt_, row0_, pad_, s_fus);
        }
        return;
    }
    const uint32_t part = inv_ft ? __umulhi(ty, inv_ft) : 0u, tin = ty - part * ft;
    const bool pad = tin * 16u >= fc;
    const uint32_t rt = part * (fc / 16u) + tin, row0 = rt * 16u;
    /* Block-local column of this tile in s_fus: the block owns kCols = RTB*TPW*16 columns
     * starting at ycol0 = by*kCols, and the tile's 16 columns are block-local here. The fused
     * epilogue reads s_fus[mr][lane*4+j] over 0..127 (FUSED: RTB==1, TPW==8 => lcol == tw*16). */
    const uint32_t lcol = ty * 16u - (whole_k ? (by / 4u) * 128u : ycol0);

    /* The one-token accumulation, for every row of the run. A pair is dot_run's own two rows (their
     * partials do not meet); a leftover row is its one-row form. The cross-wave sum is the dot
     * path's: each wave's red16, then wave 0 adds those partials in wave order. */
    if constexpr (PAIRS) {
        for (uint32_t base = 0; base < nrows; base += kDotRows) {
            const uint32_t nr = nrows - base > kDotRows ? kDotRows : nrows - base;
            const int8_t* prow[kDotRows];
            const float* psr[kDotRows];
            bool pok[kDotRows];
#pragma unroll
            for (uint32_t m = 0; m < kDotRows; ++m) {
                const uint32_t sr = rs + base + (m < nr ? m : 0u);
                const int32_t fr = (int32_t)__builtin_amdgcn_readfirstlane((uint32_t)sorted[sr]);
                const uint32_t tk = a_sorted ? sr : (fr < 0 ? 0u : slot_token((uint32_t)fr, inv_k));
                pok[m] = a_sorted || fr >= 0;
                prow[m] = X + (size_t)tk * x_ld;
                psr[m] = XS + (size_t)tk * xs_ld;
            }
            float v[kDotRows];
#pragma unroll
            for (uint32_t m = 0; m < kDotRows; ++m) v[m] = 0.0f;
            if (!pad) {
                if (nr == 1u) dot_run<F, KW, 1u>(c, rt, kph, lane, prow, psr, ash, v, zskip);
                else          dot_run<F, KW, 2u>(c, rt, kph, lane, prow, psr, ash, v, zskip);
            }
            float o = r4d_pick(lane < 16u, v[0], v[1]);
            if constexpr (KW > 1u) {
                red(wave)[lane] = o;
                __syncthreads();
                if (kph == 0u) {
                    o = 0.0f;
#pragma unroll
                    for (uint32_t w = 0; w < KW; ++w) o += red(rtb * KW + w)[lane];
                }
                __syncthreads();
            }
            if (KW == 1u || kph == 0u) {
                const uint32_t m = lane >> 4, q = red16_row(lane);
                if (m < nr)
                    Y[(size_t)(rs + base + m) * y_ld + part * fy + tin * 16u + q] =
                        f32_to_bf16(!pad && pok[m] ? o * row_scale<F>(c, row0 + q) : 0.0f);
            }
        }
        return;
    }

    /* ---- a run of one or two rows: the dot path, no tile. */
    if (dot) {
        float v[kDotRows];
#pragma unroll
        for (uint32_t m = 0; m < kDotRows; ++m) v[m] = 0.0f;
        if (!pad) {
            if (nrows == 1u) dot_run<F, KW, 1u>(c, rt, kph, lane, drow, dsr, ash, v, zskip);
            else             dot_run<F, KW, 2u>(c, rt, kph, lane, drow, dsr, ash, v, zskip);
        }
        /* Lanes 0-15 hold row 0's sums and 16-31 the same; the upper half takes row 1's. */
        float o = r4d_pick(lane < 16u, v[0], v[1]);
        if constexpr (KW > 1u) {
            red(wave)[lane] = o;
            lds_barrier();
            if (kph != 0u) return;
            o = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) o += red(rtb * KW + w)[lane];
        }
        const uint32_t m = lane >> 4, q = red16_row(lane);
        if constexpr (FUSED) {
            if (m < nrows)
                /* Round to bf16 first: the standalone path feeds bf16 `egu` into
                 * relu2_clamped_had_quant_i8g, so the fused relu2/FWHT must see the
                 * same bf16-rounded input for bit-exactness. */
                s_fus[m][lcol + q] = !pad && dok[m]
                    ? bf16w_hi(bf16_hi_rne_nan(o * row_scale<F>(c, row0 + q))) : 0.0f;
        } else if (m < nrows) {
            Y[(size_t)(rs + m) * y_ld + part * fy + tin * 16u + q] =
                f32_to_bf16(!pad && dok[m] ? o * row_scale<F>(c, row0 + q) : 0.0f);
        }
        return;
    }
    /* FUSED runs of 3-4 rows: the wave's two 16-lane halves hold two rows, so take the run in
     * two dot batches of <= 2 (KW==1 for FUSED, so no cross-wave reduction). Each batch stages
     * into its own s_fus rows; the epilogue quantises all nrows. dot_run's accumulation is
     * per-row, so batching does not change any row's value. */
    if constexpr (FUSED) {
        if (nrows > kDotRows && nrows <= 4u) {
            for (uint32_t base = 0; base < nrows; base += kDotRows) {
                const uint32_t nr = nrows - base > kDotRows ? kDotRows : nrows - base;
                const int8_t* prow[kDotRows];
                const float* psr[kDotRows];
                bool pok[kDotRows];
#pragma unroll
                for (uint32_t m = 0; m < kDotRows; ++m) {
                    const uint32_t sr = rs + base + (m < nr ? m : nr - 1u);
                    const int32_t fr = a_sorted ? 0 : (int32_t)__builtin_amdgcn_readfirstlane((uint32_t)sorted[sr]);
                    const uint32_t tk = a_sorted ? sr : (fr < 0 ? 0u : slot_token((uint32_t)fr, inv_k));
                    pok[m] = a_sorted || fr >= 0;
                    prow[m] = X + (size_t)tk * x_ld;
                    psr[m] = XS + (size_t)tk * xs_ld;
                }
                float v[kDotRows];
#pragma unroll
                for (uint32_t m = 0; m < kDotRows; ++m) v[m] = 0.0f;
                if (!pad) {
                    if (nr == 1u) dot_run<F, KW, 1u>(c, rt, kph, lane, prow, psr, ash, v, false);
                    else          dot_run<F, KW, 2u>(c, rt, kph, lane, prow, psr, ash, v, false);
                }
                const float o = r4d_pick(lane < 16u, v[0], v[1]);
                const uint32_t m = lane >> 4, q = red16_row(lane);
                if (m < nr)
                    s_fus[base + m][lcol + q] = !pad && pok[m]
                        ? bf16w_hi(bf16_hi_rne_nan(o * row_scale<F>(c, row0 + q))) : 0.0f;
            }
            return;
        }
    }

    /* ---- the tile path. A unit is decoded and transposed once and then multiplied against each
     * token tile the run reaches, so a long run pays its decode once for NT * 16 rows. */

    f8v out[NT];
    float corr[NT];   /* the units' fold factors since the last flush */
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
        out[j] = acc_zero();
        corr[j] = 0.0f;
    }
    if (!pad) {
        uint32_t nflush = 0;
        uint32_t mad_A = 0u, mad_Bc = 0u;
        D::mad_ab(c, mad_A, mad_Bc);
        constexpr Form ff_cf{ F::KIND, F::B, F::LV, F::L, F::LRB, F::SC, 0 };
        const r4d_iqr_gf32 cf_ptr = (r4d_iqr_gf32)uniform((const float*)(c.S + cf_off(ff_cf, c.N, (int64_t)c.nkb * 128)));
        auto bload = [&](uint32_t j, uint32_t kb, i2v (&b)[8], float& sv) {
            const uint8_t* xp;
            if constexpr (XO) {
                xp = (const uint8_t*)(X + (size_t)(tok_v[j] * x_ld + fk0 + kb * kBlock));
                sv = XS[(size_t)(tok_v[j] * xs_ld + (kb >> ash))];
            } else {
                xp = (const uint8_t*)(xrow[j] + kb * kBlock);
                sv = xsr[j][kb >> ash];
            }
#pragma unroll
            for (uint32_t ks = 0; ks < 8; ++ks) {
                const uint2 v = *(const uint2*)(xp + ks * kK);
                b[ks][0] = (int)v.x;
                b[ks][1] = (int)v.y;
            }
        };
        auto b_has_nz = [](const i2v (&b)[8], float sv) -> bool {
            if (sv == 0.0f) return false;
            uint32_t acc = 0u;
#pragma unroll
            for (uint32_t ks = 0; ks < 8; ++ks)
                acc |= (uint32_t)b[ks][0] | (uint32_t)b[ks][1];
            return acc != 0u;
        };
        auto sv_of = [&](uint32_t j, uint32_t kb) -> float {
            if constexpr (XO) return XS[(size_t)(tok_v[j] * xs_ld + (kb >> ash))];
            else              return xsr[j][kb >> ash];
        };
        auto all_tiles_sv_zero = [&](uint32_t kb) -> bool {
            bool nz = false;
#pragma unroll
            for (uint32_t j = 0; j < NT; ++j)
                if (j * kRows < nrows) nz = nz || (sv_of(j, kb) != 0.0f);
            return __builtin_amdgcn_ballot_w32(nz) == 0u;
        };
        const uint32_t kstride = whole_k ? 1u : KW;
        /* For packed prefill (XO: NT > 4), omit the 16-VGPR bn[8] prefetch buffer and issue
         * bq[0] just before rows_mad + frag (~250 cycles of pure VALU/LDS hide L2 latency),
         * freeing 16 VGPRs so 3..6-bit NT=8/12 run spill-free.
         * For NT == 4 packed-map prefill (F::L == 16, B >= 4) the same one-buffer schedule is
         * used: the next activation tile is needed only after the current WMMA accumulations
         * retire, so it is issued at the end of the iteration (LateActivation). */
        constexpr bool LateActivation = !XO && MAP && NT == 4u && F::L == 16u && F::B >= 4u;
        i2v bq[2][8];
        [[maybe_unused]] i2v bn[(XO || LateActivation) ? 1 : 8];
        float xsv_q[2];
        [[maybe_unused]] float xsv_n = 0.0f;
        typename D::Raw cur{}, nxt{};
        if constexpr (NT == 1u) {
            /* Bit-exact (0-ULP) WMMA ZSKIP for NT == 1 (decode-band NR >= 3, c=1 verify, c=4/c=8):
             * load activations before D::fetch so all-zero 128-K blocks (both xsv_q == 0.0f and
             * relu2's xs == 1.0f, q == 0 contract) skip PCIe/GDDR6 weight reads, ~300-VALU trellis
             * decode, LDS transpose, and 8x WMMA while preserving exact kRbBiasF fold & flush order. */
            if (kph < c.nkb) bload(0u, kph, bq[0], xsv_q[0]);
            bool cur_nz = !zskip || (kph < c.nkb &&
                                     __builtin_amdgcn_ballot_w32(b_has_nz(bq[0], xsv_q[0])) != 0u);
            if (kph < c.nkb && cur_nz) cur = D::fetch(c, rt, kph, lane, true);
            for (uint32_t kb = kph; kb < c.nkb; kb += kstride) {
                bool nxt_nz = false;
                if (kb + kstride < c.nkb) {
                    bload(0u, kb + kstride, bn, xsv_n);
                    nxt_nz = !zskip || (__builtin_amdgcn_ballot_w32(b_has_nz(bn, xsv_n)) != 0u);
                    if (nxt_nz) nxt = D::fetch(c, rt, kb + kstride, lane, true);
                }
                if (cur_nz) {
                    uint32_t w[16];
                    D::rows_mad(cur, mad_A, mad_Bc, w);
                    Stage8 a8[2];
                    frag(w, s_tr + wave * kTrBytes, lane, a8);
                    const float fb = cf_ptr[kb];
                    f8v raw = __builtin_bit_cast(f8v, (i8v)(kRbBias));
#pragma unroll
                    for (uint32_t ks = 0; ks < kBlock / kK; ++ks) {
                        if (!zskip ||
                            __builtin_amdgcn_ballot_w32((uint32_t)bq[0][ks][0] |
                                                        (uint32_t)bq[0][ks][1]) != 0u)
                            raw = mma_i8(frag_of(a8[ks / 4u], ks % 4u), bq[0][ks], raw);
                    }
                    const float sb = fb * xsv_q[0];
                    corr[0] += sb;
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t)
                        out[0][t] = __builtin_fmaf(raw[t], sb, out[0][t]);
                } else if (__builtin_amdgcn_ballot_w32(xsv_q[0] != 0.0f) != 0u) {
                    const float sb = cf_ptr[kb] * xsv_q[0];
                    corr[0] += sb;
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t)
                        out[0][t] = __builtin_fmaf(kRbBiasF, sb, out[0][t]);
                }
                if (++nflush == kRbFlush) {
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t)
                        out[0][t] = __builtin_fmaf(-kRbBiasF, corr[0], out[0][t]);
                    corr[0] = 0.0f;
                    nflush = 0;
                }
                cur = nxt;
                cur_nz = nxt_nz;
#pragma unroll
                for (uint32_t ks = 0; ks < 8; ++ks) bq[0][ks] = bn[ks];
                xsv_q[0] = xsv_n;
            }
        } else {
            /* Bit-exact (0-ULP) WMMA ZSKIP for NT > 1 (prefill MAP=true, NT=4/8/10):
             * - skips D::fetch + decode + WMMA whenever all active tiles have sv == 0.0f;
             * - skips rows_mad + frag + WMMA when all active tiles have q == 0 (relu2 xs=1.0f);
             * - skips individual zero tiles and zero 16-col ks sub-blocks inside active tiles. */
            bool cur_sv_nz = !zskip || (kph < c.nkb && !all_tiles_sv_zero(kph));
            if (kph < c.nkb && cur_sv_nz) cur = D::fetch(c, rt, kph, lane, true);
            if constexpr (!XO) {
                if (kph < c.nkb && cur_sv_nz) bload(0u, kph, bq[0], xsv_q[0]);
            }
            for (uint32_t kb = kph; kb < c.nkb; kb += kstride) {
                bool nxt_sv_nz = false;
                if (kb + kstride < c.nkb) {
                    nxt_sv_nz = !zskip || !all_tiles_sv_zero(kb + kstride);
                    if (nxt_sv_nz) {
                        nxt = D::fetch(c, rt, kb + kstride, lane, true);
                        if constexpr (!XO && !LateActivation) bload(0u, kb + kstride, bn, xsv_n);
                    }
                }
                if (cur_sv_nz) {
                    if constexpr (XO) bload(0u, kb, bq[0], xsv_q[0]);
                    bool any_code_nz = true;
                    if (zskip && __builtin_amdgcn_ballot_w32(b_has_nz(bq[0], xsv_q[0])) == 0u) {
                        any_code_nz = false;
#pragma unroll
                        for (uint32_t j = 1; j < NT; ++j) {
                            if (j * kRows < nrows) {
                                const float sv = sv_of(j, kb);
                                uint32_t acc = 0u;
                                if (sv != 0.0f) {
                                    const uint8_t* xp;
                                    if constexpr (XO)
                                        xp = (const uint8_t*)(X + (size_t)(tok_v[j] * x_ld + fk0 + kb * kBlock));
                                    else
                                        xp = (const uint8_t*)(xrow[j] + kb * kBlock);
#pragma unroll
                                    for (uint32_t ks = 0; ks < 8; ++ks) {
                                        const uint2 v = *(const uint2*)(xp + ks * kK);
                                        acc |= v.x | v.y;
                                    }
                                }
                                if (__builtin_amdgcn_ballot_w32(acc != 0u) != 0u) {
                                    any_code_nz = true;
                                    break;
                                }
                            }
                        }
                    }
                    const float fb = cf_ptr[kb];
                    if (!any_code_nz) {
#pragma unroll
                        for (uint32_t j = 0; j < NT; ++j) {
                            if (j * kRows < nrows) {
                                const float sv = (j == 0u) ? xsv_q[0] : sv_of(j, kb);
                                if (__builtin_amdgcn_ballot_w32(sv != 0.0f) != 0u) {
                                    const float sb = fb * sv;
                                    corr[j] += sb;
#pragma unroll
                                    for (uint32_t t = 0; t < 8; ++t)
                                        out[j][t] = __builtin_fmaf(kRbBiasF, sb, out[j][t]);
                                }
                            }
                        }
                    } else {
                        uint32_t w[16];
                        D::rows_mad(cur, mad_A, mad_Bc, w);
                        Stage8 a8[2];
                        frag(w, s_tr + wave * kTrBytes, lane, a8);
#pragma unroll
                        for (uint32_t j = 0; j < NT; ++j) {
                            if (j * kRows < nrows) {
                                if (j + 1u < NT && (j + 1u) * kRows < nrows)
                                    bload(j + 1u, kb, bq[(j + 1u) & 1u], xsv_q[(j + 1u) & 1u]);
                                const bool tile_nz = !zskip ||
                                    (__builtin_amdgcn_ballot_w32(b_has_nz(bq[j & 1u], xsv_q[j & 1u])) != 0u);
                                if (tile_nz) {
                                    f8v raw = __builtin_bit_cast(f8v, (i8v)(kRbBias));
#pragma unroll
                                    for (uint32_t ks = 0; ks < kBlock / kK; ++ks) {
                                        if (!zskip ||
                                            __builtin_amdgcn_ballot_w32((uint32_t)bq[j & 1u][ks][0] |
                                                                        (uint32_t)bq[j & 1u][ks][1]) != 0u)
                                            raw = mma_i8(frag_of(a8[ks / 4u], ks % 4u), bq[j & 1u][ks], raw);
                                    }
                                    const float sb = fb * xsv_q[j & 1u];
                                    corr[j] += sb;
#pragma unroll
                                    for (uint32_t t = 0; t < 8; ++t)
                                        out[j][t] = __builtin_fmaf(raw[t], sb, out[j][t]);
                                } else if (__builtin_amdgcn_ballot_w32(xsv_q[j & 1u] != 0.0f) != 0u) {
                                    const float sb = fb * xsv_q[j & 1u];
                                    corr[j] += sb;
#pragma unroll
                                    for (uint32_t t = 0; t < 8; ++t)
                                        out[j][t] = __builtin_fmaf(kRbBiasF, sb, out[j][t]);
                                }
                            }
                        }
                    }
                }
                if (++nflush == kRbFlush) {
#pragma unroll
                    for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
                        for (uint32_t t = 0; t < 8; ++t)
                            out[j][t] = __builtin_fmaf(-kRbBiasF, corr[j], out[j][t]);
                        corr[j] = 0.0f;
                    }
                    nflush = 0;
                }
                cur = nxt;
                cur_sv_nz = nxt_sv_nz;
                if constexpr (LateActivation) {
                    if (kb + kstride < c.nkb && cur_sv_nz) bload(0u, kb + kstride, bq[0], xsv_q[0]);
                } else if constexpr (!XO) {
                    if (cur_sv_nz) {
#pragma unroll
                        for (uint32_t ks = 0; ks < 8; ++ks) bq[0][ks] = bn[ks];
                        xsv_q[0] = xsv_n;
                    }
                }
            }
        }
    }
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j)
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) out[j][t] = __builtin_fmaf(-kRbBiasF, corr[j], out[j][t]);
    if constexpr (KW > 1u) if (!whole_k) {
        /* each wave's partials in its own tile, behind its last transpose's reads */
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_wave_barrier();
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) red(wave)[t * kWave + lane] = out[0][t];
        lds_barrier();
        if (kph != 0u) return;
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) {
            float a = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) a += red(rtb * KW + w)[t * kWave + lane];
            out[0][t] = a;
        }
    }
    const uint32_t a0 = acc_row(lane, 0);
    float rsc[8];
#pragma unroll
    for (uint32_t t = 0; t < 8; ++t) rsc[t] = pad ? 0.0f : row_scale<F>(c, row0 + a0 + t);
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
        const uint32_t rj = j * kRows + col;
        if (rj < nrows) {
            float v[8];
            bool okj;
            if constexpr (XO) okj = ((okm >> j) & 1u) != 0u;
            else              okj = okr[j];
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) v[t] = okj ? out[j][t] * rsc[t] : 0.0f;
            *(uint4*)(Y + (size_t)(rs + rj) * y_ld + part * fy + tin * 16u + a0) =
                make_uint4(bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]),
                           bf16x2_rne(v[4], v[5]), bf16x2_rne(v[6], v[7]));
        }
    }
    };
    /* A wave whose tile is all of its K (KW 1) takes TPW tiles in turn: the run search and the
     * rows above are paid once for them, which a narrow-K projection (two or three units a tile)
     * otherwise pays as a third of its work. */
    if (whole_k) {
        /* Eight waves, one 16-column tile each over all of K: a 128-column group.
         * Only by % 4 == 0 blocks own such a group; the rest return. */
        if (by % 4u == 0u) tile((by / 4u) * 8u + wave);
        return;
    }
    if constexpr (FUSED) {
        /* KW=4 batch loop: batches of <=4 run rows; wave==batch row in the epilogue.
         * LDS reuse (s_tr/red, s_fus/s_fus_up) is fenced by __syncthreads() in stage_
         * and around the epilogue, including between r_base batches. */
        for (uint32_t r_base = 0; r_base < nrows; r_base += 4u) {
            fus_rbase = r_base;
            fus_batch = nrows - r_base > 4u ? 4u : nrows - r_base;
            for (uint32_t tw = 0; tw < TPW; ++tw) tile((by * RTB + rtb) * TPW + tw);
            __syncthreads();
            const uint32_t mr = wave;
            if (mr < fus_batch) {
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t col_ = lane * 4u + (uint32_t)j;
                    if constexpr (fus_kind == 2u) {
                        const float gv0 = s_fus[mr][col_];
                        const float uv0 = s_fus_up[mr][col_];
                        const float gv = r_limit > 0.0f ? fminf(gv0, r_limit) : gv0;
                        const float uv = r_limit > 0.0f ? fminf(fmaxf(uv0, -r_limit), r_limit) : uv0;
                        const float a_ = gv / (1.0f + expf(-gv));
                        v[j] = bf16w_hi(bf16_hi_rne_nan(a_ * uv));
                    } else {
                        v[j] = bf16w_hi(bf16_hi_rne_nan(
                            r_round ? moe_iqr_relu2c_t<true, true>(s_fus[mr][col_], r_limit, r_inv)
                                    : moe_iqr_relu2c_t<true, false>(s_fus[mr][col_], r_limit, r_inv)));
                    }
                }
                r4d_fwht_wave<128>(v, (int)lane);
                float mm = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                mm = moe_iqr_wave_max(mm);
                const float sc = mm > 0.0f ? mm * (1.0f / 127.0f) : 1.0f;
                if (lane == 0u) YS[(size_t)(rs + r_base + mr) * s_ld + by] = sc;
                *reinterpret_cast<uint32_t*>(YQ + (size_t)(rs + r_base + mr) * q_ld + (size_t)by * 128u + lane * 4u) =
                    q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
            }
            __syncthreads();
        }
        return;
    }
    for (uint32_t tw = 0; tw < TPW; ++tw) tile((by * RTB + rtb) * TPW + tw);
}

/* The kernel around the body, whose blocks return where their work ends: CH `r4dchain` is the
 * chained form (r4d_chain.h), every block waiting before its first read and adding once after
 * its last write. Eight token tiles a block hold <200 registers under rows_mad: seven waves a SIMD. */
template <class F, uint32_t KW, uint32_t RTB, bool MAP, uint32_t NT, uint32_t TPW, class CH,
          bool PK = false, bool PAIRS = false, bool FUSED = false, bool MIXED = false,
          uint32_t FUS = 0u, bool COMPACT = false>
__global__ __launch_bounds__(KW * RTB * kWave) R4D_WAVES(NT >= 10u ? 6 : (NT > 4u ? 7 : 8))
void moe_iqr_kernel(R4D_MOEIQR_PARAMS) {
    if (CH::on) r4d_chain_wait();
    /* 1D flattened grid (gx * ny): avoids reading blockIdx.y (TTMP7 on gfx12, where LLVM omits
     * the 16-bit mask when blockIdx.z is unused and CWSR trap state can leak into upper bits).
     * Four physical groups per tile handle the logical runs in strides of four.
     * The limit is uniform. Reuse LDS only after all waves finish each run.
     * A chained launch still completes exactly once per physical block. */
    const uint32_t bid = blockIdx.x;
    const uint32_t slow = (grid_fast == 1u)
        ? bid
        : (grid_m == 0u ? (bid >> grid_s)
                        : ((__umulhi(bid, grid_m) + ((bid - __umulhi(bid, grid_m)) >> 1)) >> grid_s));
    const uint32_t fast = bid - slow * grid_fast;
    const uint32_t by = (mode & 32u) ? fast : slow;
    uint32_t x = (mode & 32u) ? slow : fast;
    if constexpr (MAP || !COMPACT) {
        moe_iqr_body<F, KW, RTB, MAP, NT, TPW, PK, PAIRS, FUSED, MIXED, FUS>(
            X, XS, c_0, c_1, c_2, c_3, sorted, off, Y, map, T, fy, n_expert, inv_k,
            x_ld, xs_ld, y_ld, mode, run_tiles, inv_ft, grid_fast, grid_m, grid_s,
            YQ, YS, q_ld, s_ld, r_limit, r_inv, r_round, mw, x, by);
    } else {
        const uint32_t r0 = (x / kRunStride) * kRows;
        const uint32_t rN = r0 + kRows < T ? r0 + kRows : T;
        const uint32_t limit = r0 + moe_run_slots((uint32_t)off[0], (uint32_t)off[n_expert], r0, rN);
        x = r0 + x % kRunStride;
        while (x < limit) {
            moe_iqr_body<F, KW, RTB, MAP, NT, TPW, PK, PAIRS, FUSED, MIXED, FUS>(
                X, XS, c_0, c_1, c_2, c_3, sorted, off, Y, map, T, fy, n_expert, inv_k,
                x_ld, xs_ld, y_ld, mode, run_tiles, inv_ft, grid_fast, grid_m, grid_s,
                YQ, YS, q_ld, s_ld, r_limit, r_inv, r_round, mw, x, by);
            x += kRunStride;
            if (x < limit) lds_barrier();
        }
    }
    if (CH::on) r4d_chain_done();
}
#undef R4D_MOEIQR_PARAMS

/* 1-WG compact decode unit-table builder with Host-Tier-First & Longest-Run-First (LPT) ordering.
 *
 * Replaces per-WG 512-expert off[] scans across the decode/verify band (including T <= 64) and
 * orders active experts into 32 priority buckets:
 *   - Buckets  0..15: host-mapped/pinned RAM experts (PCIe tier), run length 16+ down to 1
 *   - Buckets 16..31: local VRAM experts, run length 16+ down to 1
 *   - Trailing entries: dropped-slot kTail zero-fill chunks (when !skip_tail)
 *
 * Multi-chunk experts (run > 16) claim contiguous slots in their tier's top bucket so L2 weight
 * reuse stays hot across chunks. With yfast dispatch on moe_iqr_kernel, slow PCIe host-RAM experts
 * start on cycle 0 across all column tiles while fast VRAM experts fill the tail behind them,
 * eliminating card-to-card straggler tails before TP collectives.
 *
 * LDS: 132 bytes (s_bkt[32] + s_total). Chained waits use r4d_chain_wait_vec(): every global load
 * goes through iqr_vload_u32/u64 (vector cache) and HtfPools is read from constant kernarg offsets. */
template <class CH>
__global__ __launch_bounds__(256) void moe_iqr_htf_map_kernel(
    const int32_t* __restrict__ off, const void* const* w0, const void* const* w1,
    const void* const* w2, const void* const* w3, uint32_t n_expert, uint32_t T, uint32_t cap,
    uint32_t* __restrict__ map, uint32_t mode, HtfPools pools) {
    constexpr uint32_t NT = 256u, kTiles = (kMaxExpert + NT - 1u) / NT;
    static_assert(kTiles == 2u, "kMaxExpert=512 -> 2 experts per thread at 256 threads");
    if constexpr (CH::on) r4d_chain_wait_vec();

    __shared__ uint32_t s_bkt[32];
    __shared__ uint32_t s_total;

    const uint32_t tid = threadIdx.x;
    if (tid < 32u) s_bkt[tid] = 0u;
    lds_barrier();

    const uint32_t cshift = (mode >> 1) & 3u;
    const uint32_t skip   = (mode >> 16) & 7u;
    const bool skip_tail  = (mode & 16u) != 0u;
    const uint32_t cmask  = (1u << cshift) - 1u;

    uint32_t lo[kTiles], run[kTiles], bkt[kTiles], tkt[kTiles];
#pragma unroll
    for (uint32_t i = 0u; i < kTiles; ++i) {
        const uint32_t e = tid + i * NT;
        lo[i] = 0u;
        run[i] = 0u;
        bkt[i] = 31u;
        tkt[i] = 0u;
        if (e < n_expert) {
            const uint32_t a = iqr_vload_u32(off + e);
            const uint32_t b = iqr_vload_u32(off + e + 1u);
            const uint32_t a_c = a < T ? a : T;
            const uint32_t b_c = b < T ? b : T;
            lo[i] = a_c;
            if (b_c > a_c) {
                const uint32_t r = b_c - a_c;
                run[i] = r;
                bool is_host = false;
                if (pools.n != 0u && !(skip && e % 6u == skip - 1u)) {
                    const uint32_t cls = e & cmask;
                    const uint32_t wi  = skip ? e - (e + 6u - skip) / 6u : (e >> cshift);
                    const void* const* wt = cls == 0u ? w0 : cls == 1u ? w1 : cls == 2u ? w2 : w3;
                    const uint64_t wp = iqr_vload_u64(wt + wi);
                    is_host = htf_is_host(wp, pools);
                }
                const uint32_t r_clamp = r < kRows ? r : kRows;
                const uint32_t bi = (is_host ? 0u : 16u) + (kRows - r_clamp);
                const uint32_t nchk = (r + kRows - 1u) / kRows;
                bkt[i] = bi;
                tkt[i] = atomicAdd(&s_bkt[bi], nchk);
            }
        }
    }
    lds_barrier();

    if (tid < 32u) {
        const int32_t v = (int32_t)s_bkt[tid];
        const int32_t inc = wave_incl_scan_i32(v, tid);
        s_bkt[tid] = (uint32_t)(inc - v);
        if (tid == 31u) s_total = (uint32_t)inc;
    }
    lds_barrier();

#pragma unroll
    for (uint32_t i = 0u; i < kTiles; ++i) {
        const uint32_t r = run[i];
        if (r == 0u) continue;
        const uint32_t e = tid + i * NT;
        uint32_t pos = s_bkt[bkt[i]] + tkt[i];
        for (uint32_t off_r = 0u; off_r < r; off_r += kRows, ++pos) {
            if (pos >= cap) break;
            map[1u + 2u * pos + 0u] = e;
            map[1u + 2u * pos + 1u] = lo[i] + off_r;
        }
    }

    if (tid == 0u) {
        const uint32_t live0 = iqr_vload_u32(off + n_expert);
        const uint32_t live = live0 < T ? live0 : T;
        uint32_t pos = s_total;
        if (!skip_tail && live < T) {
            for (uint32_t r = live; r < T; r += kRows, ++pos) {
                if (pos >= cap) break;
                map[1u + 2u * pos + 0u] = kTail;
                map[1u + 2u * pos + 1u] = r;
            }
        }
        map[0] = pos < cap ? pos : cap;
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* The packed map: the run map at CAP rows an entry for a block of CAP / 16 token tiles, built by
 * one workgroup as r4d_moe.hip's moe_blockmap_kernel builds the run map. An entry is
 * (expert | rows << 16, first row). Every entry on the run-map grid takes the tile path regardless
 * of row count, so packed-map and run-map passes agree bit-for-bit without special remainder splits.
 * The dropped slots' tail is an entry (kTail) every CAP rows. Offsets are clamped to T, where the
 * kernel clamps a run's end. */
__global__ __launch_bounds__(256) void moe_iqr_packmap_kernel(
    const int32_t* __restrict__ off, uint32_t n_expert, uint32_t T, uint32_t CAP,
    uint32_t cap, uint32_t* __restrict__ map, const int32_t* __restrict__ sorted,
    const int32_t* __restrict__ split, uint32_t top_k, uint32_t skip_tail) {
    constexpr uint32_t NT = 256, NW = NT / kWave, kTiles = (kMaxExpert + NT) / NT;
    __shared__ uint32_t s_cnt[kMaxExpert + 1];
    __shared__ int32_t  s_wt[kTiles][NW];
    const uint32_t tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
    /* `split` (a checkpoint inside the step): the rows of tokens below *split, which lead each
     * expert's run in the stable sort, are a run of their own and the rest another. Null: one run
     * an expert. */
    const uint32_t cslot = split ? (uint32_t)split[0] * top_k : 0u;
    /* a thread's experts (tid, tid + NT, ..): first row, the first run's rows, then the second
     * run's (none without a split) */
    uint32_t lo[kTiles], n[kTiles], n2[kTiles];
#pragma unroll
    for (uint32_t i = 0; i < kTiles; ++i) {
        const uint32_t e = tid + i * NT;
        const uint32_t a = (uint32_t)off[e < n_expert ? e : n_expert];
        const uint32_t b = (uint32_t)off[e + 1 < n_expert ? e + 1 : n_expert];
        lo[i] = a < T ? a : T;
        const uint32_t hi = b < T ? b : T;
        n[i] = hi > lo[i] ? hi - lo[i] : 0u;
        n2[i] = 0u;
        if (split && n[i] > 0u) {
            /* the first row at or past the split: rows hold slots, ascending within a run */
            uint32_t l = lo[i], h = lo[i] + n[i];
            while (l < h) {
                const uint32_t m = (l + h) >> 1;
                if ((uint32_t)sorted[m] < cslot) l = m + 1u;
                else h = m;
            }
            n2[i] = lo[i] + n[i] - l;
            n[i] = l - lo[i];
        }
    }
    const uint32_t live0 = (uint32_t)off[n_expert];
    const uint32_t live = live0 < T ? live0 : T;
#pragma unroll
    for (uint32_t i = 0; i < kTiles; ++i) {
        const uint32_t e = tid + i * NT;
        if (e < n_expert)
            s_cnt[e] = (n[i] + CAP - 1) / CAP + (n2[i] + CAP - 1) / CAP;
    }
    /* the tail of dropped slots, carried as one more "expert" so the scan places it too */
    if (tid == 0) s_cnt[n_expert] = (!skip_tail && T > live) ? (T - live + CAP - 1) / CAP : 0u;
    __syncthreads();
    /* the exclusive scan over the n_expert + 1 counts, NT at a time */
    uint32_t carry = 0;
    for (uint32_t b = 0, tl = 0; b <= n_expert; b += NT, ++tl) {
        const uint32_t e = b + tid;
        const int32_t  v = e <= n_expert ? (int32_t)s_cnt[e] : 0;
        const int32_t  x = wave_incl_scan_i32(v, lane);
        if (lane == kWave - 1) s_wt[tl][wave] = x;
        lds_barrier();
        int32_t below = 0, tot = 0;
#pragma unroll
        for (uint32_t k = 0; k < NW; ++k) {
            const int32_t cc = s_wt[tl][k];
            below += (k < wave) ? cc : 0;
            tot   += cc;
        }
        if (e <= n_expert) s_cnt[e] = carry + (uint32_t)(below + x - v);
        carry += (uint32_t)tot;
    }
    if (tid == 0) map[0] = carry < cap ? carry : cap;    /* the count, clamped to the grid */
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < kTiles; ++i) {
        const uint32_t e = tid + i * NT;
        if (e >= n_expert) continue;
        uint32_t o = s_cnt[e];
        const uint32_t m = n[i];
        for (uint32_t r = 0; r < m; r += CAP, ++o) {
            if (o >= cap) break;
            map[1 + 2 * o + 0] = e | (m - r < CAP ? m - r : CAP) << 16;
            map[1 + 2 * o + 1] = lo[i] + r;
        }
        /* the second run, after the first */
        const uint32_t lo2 = lo[i] + n[i], m2 = n2[i];
        for (uint32_t r = 0; r < m2; r += CAP, ++o) {
            if (o >= cap) break;
            map[1 + 2 * o + 0] = e | (m2 - r < CAP ? m2 - r : CAP) << 16;
            map[1 + 2 * o + 1] = lo2 + r;
        }
    }
    if (tid == 0 && !skip_tail) {
        uint32_t o = s_cnt[n_expert];
        for (uint32_t r = live; r < T; r += CAP, ++o) {
            if (o >= cap) break;
            map[1 + 2 * o + 0] = kTail;
            map[1 + 2 * o + 1] = r;
        }
    }
}

/* Token tiles a block of the run map's grid: a run of up to 64 rows decodes its expert once. */
constexpr uint32_t kMapTiles = 4;
/* ...and of the packed map's, a large pass's: a run of up to 128 rows decodes its expert once. The
 * run map's entry costs a decode of its expert (Flash-Next's gate_up on an R9700: ~1.1 us an entry
 * against ~0.26 us a 16-row token tile), and under a measured routing a pass has 1.3 entries an
 * expert at 2048 tokens, 1.9 at 4096 and 3.1 at 8192; at 128 rows 1.05, 1.3 and 1.9. Eight tiles'
 * accumulators cost the kernel two of its eight waves a SIMD (237 registers), sixteen spill 248
 * and are 2.3x slower. The bytes are the run map's (see moe_iqr_packmap_kernel).
 *
 * Flash-Next's gate_up (768:512 x 2560, 512 experts, top 10), us a layer in the engine's prefill at
 * two ranks (stamped, card 0), four tiles -> eight: a pass of 17920 rows 812 -> 763, 20480 rows
 * 1034 -> 965, 40960 rows 1779 -> 1623. r4d_selftest --perfmoeiqr, launches with the card idle
 * between them: 2048 tokens 1368 -> 1360, 4096 2057 -> 1945, 8192 3423 -> 3118; back to back
 * (R4D_PERF_IQR_GAP_MS unset) 2490 -> 2213 at 4096.
 *
 * What was tried beside it and is not here: a block of one decoding wave a weight tile and three
 * helper waves that multiply the decoded unit from LDS against six or seven token tiles each (one
 * decode for up to 336 rows, four weight tiles a block so the helpers share activation rows) is
 * 13-19 % faster than four tiles back to back at 4096 and 8192 tokens, but level with them where
 * the card is idle between launches and in the engine (40960 rows 1779 -> 1762, 20480 rows 4 %
 * slower): its helpers wait on each row gather with no decode of their own to hide it behind. */
constexpr uint32_t kPackTiles = 8;
/* The mean routed rows an expert from which a pass takes the packed map: 32, half a run-map entry
 * (16384 rows at 512 experts, a pass of 1639 tokens at top 10). A constant, so recorded and live
 * passes take the same kernels. */
constexpr long long kPackMinRowsPerExpert = 32;
/* The map's token tiles, pinnable for tests: 0 the rule, 4 the run map, 8 the packed map wherever
 * the form has it. r4d_selftest compares them byte for byte. */
static std::atomic<int> g_moe_iqr_map_tiles{0};
static uint32_t map_tiles_pin() {
    return (uint32_t)g_moe_iqr_map_tiles.load(std::memory_order_relaxed);
}
/* The routed rows between which a narrow-K wave takes two weight tiles. Flash-Next's down
 * projection (2560 x 384:256, 512 experts, top 10), us a launch at one tile -> two: 10 rows 11.1 ->
 * 11.9 (too few waves to fill the card), 20 rows level, 30 rows 21.1 -> 20.3, 80 rows 48.0 -> 44.1,
 * 160 rows 88.1 -> 78.4, 240 rows 134.8 -> 129.2, and 320 to 480 rows 4-6 % slower again. */
constexpr uint32_t kTwoTileMinRows = 24, kTwoTileMaxRows = 256;
/* The routed rows from which a wide-K tile is one wave's instead of four waves' share: fewer waves
 * pay the run search and the partial sum through LDS, once enough runs fill the card. Flash-Next's
 * gate_up (768:512 x 2560), us a launch at four waves -> one: 10 rows 15.5 -> 16.3, 20 rows 24.8 ->
 * 24.2, 40 rows 46.3 -> 41.0, 80 rows 81.7 -> 69.7, 160 rows 188 -> 168, 320 rows 380 -> 332,
 * 640 rows 642 -> 522. */
constexpr uint32_t kOneWaveMinRows = 20;

/* The forms built: the computed trellis under one f32 scale a row at one to six bits; the 1-bit
 * form is last so every existing form keeps its word index. */
#define R4D_MOEIQR_FORMS(X)                                                                       \
    X(2, 15) X(3, 15) X(2, 16) X(3, 16) X(4, 16) X(5, 16) X(6, 16) X(1, 15)

/* The 2- to 6-bit L=15/16 forms (full 8/10-tile packed map) and the 1-bit low-rate form. */
constexpr bool pack_map_form(uint32_t bits, uint32_t L) {
    return ((L == 15u || L == 16u) && bits >= 2u && bits <= 6u) || low_pack_form(bits, L);
}

struct Launch {
    const int8_t* x;
    const float* xs;
    IqrCls c[4];
    const int32_t *sorted, *off;
    uint16_t* y;
    uint32_t* map;
    uint32_t T, N, n_expert, inv_k, x_ld, xs_ld, y_ld, mode, run_tiles, inv_ft;
    uint32_t gx, nkb, pack_tiles;
    bool packed;   /* the map is the packed one, at pack_tiles token tiles a block */
    bool dec_map;  /* compact 16-row run map inside the decode band (c=4/c=8) */
    bool chain;    /* the chained form (r4d_chain.h) */
    bool dot_wide; /* deterministic: the one-token accumulation at every decode length */
    bool fused;    /* fused epilogue (decode band) */
    uint32_t fused_kind; /* 1: relu2 parts==1; 2: SwiGLU parts==2 */
    int8_t* yq; float* ys; uint32_t q_ld, s_ld; float r_limit, r_inv; uint32_t r_round;
    IqrMwRuns mw;
};

/* The packed map's entry bound: an expert one entry per 128 rows begun and one for its dot
 * remainder, and the dropped slots' tail. */
static inline long long pack_cap(long long T, long long n_expert) {
    return 2 * n_expert + T / (long long)(kRows * kPackTiles) + 2;
}
/* ...and with a split (moe_iqr_packmap_kernel): two runs an expert, one more partial entry and
 * dot remainder each. */
static inline long long pack_cap_split(long long T, long long n_expert) {
    return 4 * n_expert + T / (long long)(kRows * kPackTiles) + 2;
}
/* Tight launch-grid upper bound on map[0] emitted by moe_iqr_packmap_kernel (no separate dot
 * remainder entries): at most (split ? 2 : 1) * experts + 1 non-empty runs, each taking
 * ceil(r_i / rows_per_entry) <= 1 + (r_i - 1) / rows_per_entry entries. */
static inline long long pack_grid_cap(long long T, long long experts, long long rows_per_entry,
                                      bool split) {
    const long long groups = std::min(T, (split ? 2LL : 1LL) * experts + 1);
    return groups + (T - groups) / rows_per_entry;
}

/* 780 blocks for 256-expert single-stream decode/verify (n_expert<=256, T<=96: keeps 35B TP4
 * gate_up N=512 on KW=4 across full d11 verify); 512-expert gate_up (QFN N=512, ny_kw1=8)
 * keeps KW=4 up to T=30 (M=3, -91 us) and switches to KW=1 from T>=40 (M>=4, -294 to -436 us). */
static inline bool moe_iqr_wide_k(const Launch& g) {
    const uint32_t wide_k_blks = (g.n_expert <= 256u && g.T <= 96u) ? (kOneWaveMinRows * 39u)
                               : (g.n_expert >= 512u && g.N >= 512u) ? (kOneWaveMinRows * 16u)
                               : (kOneWaveMinRows * 12u);
    const uint32_t ny_kw1 = g.N / 64u;
    return g.nkb >= 8u &&
           ((ny_kw1 > 0u ? (uint64_t)g.T * ny_kw1 < (uint64_t)wide_k_blks
                         : g.T < kOneWaveMinRows) ||
            (g.N / 16u) % 4u);
}
static inline bool moe_iqr_kw2_enabled() {
    static const bool env = []() {
        const char* v = std::getenv("RADIANCE_MOE_IQR_KW2");
        return !(v && !std::strcmp(v, "0"));
    }();
    return env;
}
/* Split K across 2 waves only when K is wide enough to amortize the LDS barrier (nkb >= 16,
 * K >= 2048) and KW=1 workgroups (T * N/64) do not already heavily oversubscribe 64 CUs.
 * Keeps TP4 DS4.1 w1 (K=7168, N=1024, T*ny<=512) unchanged while preventing TP2 DS4.1 w2
 * (K=1024, nkb=8, N=7168, T*ny=896..3584) from doubling workgroups to 7,168 with an LDS
 * partial-reduction barrier on every 8-block tile. Opt-out via RADIANCE_MOE_IQR_KW2=0. */
static inline bool moe_iqr_use_kw2(const Launch& g, bool wide_k, bool two, bool dot_wide) {
    const uint32_t ny_kw1 = g.N / 64u;
    return moe_iqr_kw2_enabled() && !wide_k && !two && !dot_wide &&
           g.nkb >= 16u && g.T >= 7u && g.T < 64u &&
           (uint64_t)g.T * ny_kw1 <= 1024u &&
           (g.mw.end[0] == 0u || g.N >= 2048u) && (g.N % 32u) == 0u;
}
static inline uint32_t moe_iqr_decode_ny(const Launch& g) {
    if (g.fused) return g.fused_kind == 2u ? (g.N / 2u) / 128u : g.N / 128u;
    const bool wide_k = moe_iqr_wide_k(g);
    const bool two = !wide_k && g.nkb < 8u && g.N % (16u * 8u) == 0u &&
                     g.T >= kTwoTileMinRows && g.T <= kTwoTileMaxRows;
    const bool dot_wide = g.dot_wide && !g.map && g.nkb >= 8u && g.T >= kOneWaveMinRows;
    const bool kw2 = moe_iqr_use_kw2(g, wide_k, two, dot_wide);
    const bool rtb2 = (g.N % 32u) == 0u;
    if (dot_wide || wide_k) return g.N / (rtb2 ? 32u : 16u);
    if (kw2) return g.N / 32u;  /* GO(2,2): moe_iqr_use_kw2 already requires rtb2 */
    return g.N / (two ? 128u : 64u);
}

static std::atomic<int> g_moe_iqr_mixed_k_pin{-1};
static inline bool moe_iqr_mixed_k_enabled() {
    const int pin = g_moe_iqr_mixed_k_pin.load(std::memory_order_relaxed);
    if (pin >= 0) return pin != 0;
    static const bool env = []() {
        const char* v = std::getenv("RADIANCE_IQR_MIXED_K");
        return v && !std::strcmp(v, "1");
    }();
    return env;
}

template <class F>
int launch_form(const Launch& g, RadStream stream) {
    int rc;
    const bool yfast = (g.mode & 32u) != 0u;
    auto grid_fast = [&](uint32_t ny) -> uint32_t {
        return yfast ? ny : g.gx;
    };
    auto fast_ms = [&](uint32_t d, uint32_t& m, uint32_t& s) {
        if (d <= 1u) { m = 0u; s = 0u; return; }
        if ((d & (d - 1u)) == 0u) { m = 0u; s = (uint32_t)__builtin_ctz(d); return; }
        uint32_t l = 0u;
        while ((1ULL << l) < d) ++l;
        const uint64_t q = (((1ULL << l) - d) << 32) / d + 1ULL;
        m = (uint32_t)q;
        s = l - 1u;
    };
    auto make_grid = [&](uint32_t ny) -> dim3 {
        return dim3(g.gx * ny);
    };
#define R4D_MOEIQR_E(kw_, rtb_, map_, nt_, tpw_, ch_, pairs_, fused_, mixed_, fus_)                     \
    do {                                                                                          \
        const uint32_t ny_ = ((fus_ == 2u) ? (g.N / 2u) : g.N) / (16u * rtb_ * tpw_);                                           \
        if ((uint64_t)g.gx * ny_ > 0x7fffffffULL) { rc = R4D_NO(RAD_E_SHAPE); break; }            \
        const uint32_t gf_ = grid_fast(ny_); uint32_t gm_ = 0u, gs_ = 0u; fast_ms(gf_, gm_, gs_); \
        if (!map_ && (g.mode & kCompactRuns))                                                     \
            rc = R4D_EMIT(stream, (moe_iqr_kernel<F, kw_, rtb_, map_, nt_, tpw_, ch_, false, pairs_, fused_, mixed_, fus_, true>),\
                          make_grid(ny_), dim3(kw_ * rtb_ * kWave), 0, g.x, g.xs,                 \
                          g.c[0], g.c[1], g.c[2], g.c[3], g.sorted, g.off, g.y,                   \
                          (const uint32_t*)g.map, g.T, g.N / ((g.mode >> 8) & 0xffu), g.n_expert, \
                          g.inv_k, g.x_ld, g.xs_ld, g.y_ld, g.mode, g.run_tiles, g.inv_ft,        \
                          gf_, gm_, gs_, g.yq, g.ys, g.q_ld, g.s_ld, g.r_limit, g.r_inv,          \
                          g.r_round, g.mw);                                                       \
        else                                                                                      \
            rc = R4D_EMIT(stream, (moe_iqr_kernel<F, kw_, rtb_, map_, nt_, tpw_, ch_, false, pairs_, fused_, mixed_, fus_, false>),\
                          make_grid(ny_), dim3(kw_ * rtb_ * kWave), 0, g.x, g.xs,                 \
                          g.c[0], g.c[1], g.c[2], g.c[3], g.sorted, g.off, g.y,                   \
                          (const uint32_t*)g.map, g.T, g.N / ((g.mode >> 8) & 0xffu), g.n_expert, \
                          g.inv_k, g.x_ld, g.xs_ld, g.y_ld, g.mode, g.run_tiles, g.inv_ft,        \
                          gf_, gm_, gs_, g.yq, g.ys, g.q_ld, g.s_ld, g.r_limit, g.r_inv,          \
                          g.r_round, g.mw);                                                       \
    } while (0)
#define R4D_MOEIQR_GO(kw_, rtb_, map_, nt_, tpw_)                                                 \
    do { if (g.chain) R4D_MOEIQR_E(kw_, rtb_, map_, nt_, tpw_, r4dchain, false, false, false, 0u);    \
         else         R4D_MOEIQR_E(kw_, rtb_, map_, nt_, tpw_, R4dUnchained, false, false, false, 0u); } while (0)
#define R4D_MOEIQR_MIXED(kw_, rtb_)                                                               \
    do { if (g.chain) R4D_MOEIQR_E(kw_, rtb_, false, 1u, 1u, r4dchain, false, false, true, 0u);       \
         else         R4D_MOEIQR_E(kw_, rtb_, false, 1u, 1u, R4dUnchained, false, false, true, 0u); } while (0)
#define R4D_MOEIQR_PAIRS(kw_, rtb_)                                                               \
    do { if (g.chain) R4D_MOEIQR_E(kw_, rtb_, false, 1u, 1u, r4dchain, true, false, false, 0u);       \
         else         R4D_MOEIQR_E(kw_, rtb_, false, 1u, 1u, R4dUnchained, true, false, false, 0u); } while (0)
    /* The run map's grid (prefill): a wave a weight tile down all of its K, four tiles a block,
     * kMapTiles token tiles a decode. The decode grid: a wave a tile and a block four, except that
     * a wide K (eight 128-K blocks and up) under kOneWaveMinRows routed rows is shared between
     * four waves a tile, and a narrow one between kTwoTileMinRows and kTwoTileMaxRows rows gives a
     * wave two tiles in turn and a block eight.
     *
     * A longer decode-band step of a wide K would take KW=1, and a run of three or more rows the
     * WMMA tile. The int8 dots of a 128-K block agree; the float accumulation across blocks, and
     * the tile's reduction, do not. That step uses the one-token accumulation instead (KW=4,
     * dot_run a pair of rows at a time). The one-token launch below is unchanged. */
    const bool wide_k = moe_iqr_wide_k(g);
    const bool two = !wide_k && g.nkb < 8u && g.N % (16u * 8u) == 0u &&
                     g.T >= kTwoTileMinRows && g.T <= kTwoTileMaxRows;
    const bool dot_wide = g.dot_wide && !g.map && g.nkb >= 8u && g.T >= kOneWaveMinRows;
    const bool rtb2 = (g.N % 32u) == 0u;
    /* Opt-in mixed-K IQR cohort fusion (RADIANCE_IQR_MIXED_K=1, default off): short runs
     * (<= 2 rows) take whole-K tile accumulation while longer runs split K across 4 waves.
     * Restricted to token-order gate_up (!(g.mode & 1u)): sorted down_proj carries relu2
     * all-zero sentinel blocks (xs=1.0f, q=0) beside ~1e-3 active scales, where WMMA's
     * kRbBiasF cancellation loses ~0.05 BF16 precision vs exact dot_run. */
    const bool mixed_k = moe_iqr_mixed_k_enabled() && !(g.mode & 1u) && !g.dot_wide && !g.map &&
                         !g.fused && wide_k && rtb2 && g.T < kOneWaveMinRows && (g.N % 128u) == 0u;
    if (g.fused) {
        /* KW=4, RTB=1, TPW=8: one 128-column group per block, multi-row batches of <=4. */
        if (g.fused_kind == 2u) {
            if (g.chain) R4D_MOEIQR_E(4u, 1u, false, 1u, 8u, r4dchain, false, true, false, 2u);
            else         R4D_MOEIQR_E(4u, 1u, false, 1u, 8u, R4dUnchained, false, true, false, 2u);
        } else {
            if (g.chain) R4D_MOEIQR_E(4u, 1u, false, 1u, 8u, r4dchain, false, true, false, 1u);
            else         R4D_MOEIQR_E(4u, 1u, false, 1u, 8u, R4dUnchained, false, true, false, 1u);
        }
        return rc;
    }
    if (g.map && g.packed) {
        /* the packed map's grid, the forms built with it (see moe_iqr_launch) */
        rc = R4D_NO(RAD_E_UNSUPPORTED);
        if constexpr (pack_map_form(F::B, F::L)) {
#define R4D_MOEIQR_PK(nt_)                                                                        \
            do {                                                                                  \
                const uint32_t ny_ = g.N / 64u;                                                   \
                if ((uint64_t)g.gx * ny_ > 0x7fffffffULL) { rc = R4D_NO(RAD_E_SHAPE); break; }    \
                const uint32_t gf_ = grid_fast(ny_); uint32_t gm_ = 0u, gs_ = 0u; fast_ms(gf_, gm_, gs_); \
                rc = R4D_EMIT(stream, (moe_iqr_kernel<F, 1u, 4u, true, nt_, 1u, R4dUnchained, true>), \
                              make_grid(ny_), dim3(4u * kWave), 0, g.x, g.xs, g.c[0], g.c[1],     \
                              g.c[2], g.c[3], g.sorted, g.off, g.y, (const uint32_t*)g.map, g.T,  \
                              g.N / ((g.mode >> 8) & 0xffu), g.n_expert, g.inv_k, g.x_ld, g.xs_ld,\
                              g.y_ld, g.mode, g.run_tiles, g.inv_ft, gf_, gm_, gs_, g.yq, g.ys, g.q_ld, g.s_ld, g.r_limit, g.r_inv, g.r_round, g.mw);             \
            } while (0)
            if (g.pack_tiles == 10u) R4D_MOEIQR_PK(10u);
            else                     R4D_MOEIQR_PK(kPackTiles);
#undef R4D_MOEIQR_PK
        }
    } else if (g.map && g.dec_map) {
        if (wide_k && rtb2)           R4D_MOEIQR_GO(4u, 2u, true, 1u, 1u);
        else if (wide_k)              R4D_MOEIQR_GO(4u, 1u, true, 1u, 1u);
        else if (moe_iqr_use_kw2(g, wide_k, two, dot_wide))
                                      R4D_MOEIQR_GO(2u, 2u, true, 1u, 1u);
        else if (two)                 R4D_MOEIQR_GO(1u, 4u, true, 1u, 2u);
        else                          R4D_MOEIQR_GO(1u, 4u, true, 1u, 1u);
    }
    else if (g.map)                R4D_MOEIQR_GO(1u, 4u, true, kMapTiles, 1u);
    else if (dot_wide && rtb2)     R4D_MOEIQR_PAIRS(4u, 2u);
    else if (dot_wide)             R4D_MOEIQR_PAIRS(4u, 1u);
    else if (mixed_k)              R4D_MOEIQR_MIXED(4u, 2u);
    else if (wide_k && rtb2)       R4D_MOEIQR_GO(4u, 2u, false, 1u, 1u);
    else if (wide_k)               R4D_MOEIQR_GO(4u, 1u, false, 1u, 1u);
    /* KW=2 K-split middle form: NW = KW*RTB = 4 waves, same LDS as KW=1/RTB=4
     * (4 * kTrBytes = 4 * 2176 B = 8704 B), but each wave's dot_run K-loop halves
     * (kb += KW) and the existing KW>1 LDS partial reduction sums 2 waves in kph
     * order. VGPRs are KW-independent (acc[NR][16], cw/mw arrays); chain form via GO. */
    else if (moe_iqr_use_kw2(g, wide_k, two, dot_wide))
                                   R4D_MOEIQR_GO(2u, 2u, false, 1u, 1u);
    else if (!two)                 R4D_MOEIQR_GO(1u, 4u, false, 1u, 1u);
    else                           R4D_MOEIQR_GO(1u, 4u, false, 1u, 2u);
#undef R4D_MOEIQR_PAIRS
#undef R4D_MOEIQR_MIXED
#undef R4D_MOEIQR_GO
#undef R4D_MOEIQR_E
    return rc;
}

static inline long long moe_iqr_dec_map_min(long long n_expert, long long top_k,
                                            long long nkb = 0, long long N = 0) {
    /* Pin 512-expert TP1 models and Mistral Large 5 TP4 (top_k == 10, n_expert == 128) at 64
     * so c=1 verify stays on the single-kernel kShortRuns path; DS41 (top_k == 8) drops to 32,
     * 12 for wide-K, and 8 for u3 down (K=2048 -> N=7168). */
    if ((n_expert >= 512 && top_k >= 8) || top_k == 10) return 64;
    static const long long env_min = []() -> long long {
        const char* s = std::getenv("RADIANCE_DS41_DEC_MAP_MIN");
        if (!s || !*s) return -1;   /* unset: fall through to the shape rules */
        long long v = std::atoll(s);
        return (v >= 16 && v <= 240) ? v : 32;
    }();
    if (env_min >= 0) return env_min;   /* explicit override wins over the wide-K floor */
    if (nkb >= 16 && N == 7168) return 8;  /* u3 down (K=2048->N=7168) only */
    if (nkb >= 16 && N > 0 && (N / 16) % 4 == 0) return 12;
    return 32;
}

/* ReLU^2 zero-skipping kill switch for moe_gemm_iqr (RADIANCE_MOE_IQR_ZSKIP):
 *   0: disabled
 *   1: default enabled on sorted-order (down_proj) across dot_run (NR <= 2) and bit-exact
 *      0-ULP WMMA tile paths (decode band NR >= 3 and prefill MAP=true)
 *   2: forced on all launches regardless of a_order (used by selftests) */
static std::atomic<int> g_moe_iqr_zskip_pin{-1};
static inline int moe_iqr_zskip_mode() {
    const int pin = g_moe_iqr_zskip_pin.load(std::memory_order_relaxed);
    if (pin >= 0) return pin;
    static const int env = []() -> int {
        const char* s = std::getenv("RADIANCE_MOE_IQR_ZSKIP");
        if (!s || !*s) return 1;
        if (s[0] == '2') return 2;
        if (s[0] == '0') return 0;
        return 1;
    }();
    return env;
}

/* Host-Tier-First & LPT 1-WG decode unit-table kill switch (RADIANCE_MOE_IQR_HTF):
 *   unset (-1): auto-enabled strictly when host pools are present, n_expert <= 128, and the
 *               decode-band map launch is already active (T >= dec_map_min) — zero extra launches,
 *               leaves M=1 unmapped and 512-expert ML5 untouched
 *   0: force disabled
 *   1: opt-in enabled for decode band when host pools are present, n_expert >= 256, or T >= dec_map_min
 *   2: forced for all decode-band launches (any n_expert, T >= 1) */
static std::atomic<int> g_moe_iqr_htf_pin{-1};
static inline int moe_iqr_htf_mode() {
    const int pin = g_moe_iqr_htf_pin.load(std::memory_order_relaxed);
    if (pin >= 0) return pin;
    static const int env = []() -> int {
        const char* s = std::getenv("RADIANCE_MOE_IQR_HTF");
        if (!s || !*s) return -1;
        if (s[0] == '0') return 0;
        if (s[0] == '2') return 2;
        return 1;
    }();
    return env;
}

/* Like r4d_rows_pitch, but preserves a 2D tensor's row count and stride when its width
 * exceeds `n` (narrow cohort sharing a layer-wide activation/output buffer: Y[T, max_N] with
 * N <= max_N on w1, or Aq[M, max_K] / As[M, max_K/a_group] with K <= max_K on w2). */
static inline long long moe_iqr_rows_pitch(const RadTensor* t, long long n, long long* rows) {
    if (!t || t->rank < 1 || n <= 0) return -1;
    if (t->rank == 2 && t->shape[1] >= n && t->stride[1] == 1 && t->stride[0] >= n) {
        *rows = t->shape[0];
        return t->stride[0];
    }
    return r4d_rows_pitch(t, n, rows);
}

/* moe_gemm_q's operands (r4d_moe.hip's moe_gemm_launch): [0] a [1] a_scale [2] w [3] w_scale
 * [4] sorted [5] off, then the further classes' tables and y. */
int moe_iqr_launch(const RadArgs* a, RadStream stream, int ncls) {
    if (ncls != 1 && ncls != 2 && ncls != 4) return R4D_NO(RAD_E_INVAL);
    const RadTensor* Aq     = r4d_opt(a, 0);
    const RadTensor* As     = r4d_opt(a, 1);
    const RadTensor* sorted = r4d_opt(a, 4);
    const RadTensor* off    = r4d_opt(a, 5);
    const RadTensor* Wc[4]  = { r4d_opt(a, 2), r4d_opt(a, 6),
                                ncls == 4 ? r4d_opt(a, 8) : nullptr,
                                ncls == 4 ? r4d_opt(a, 10) : nullptr };
    const RadTensor* Wsc[4] = { r4d_opt(a, 3), r4d_opt(a, 7),
                                ncls == 4 ? r4d_opt(a, 9) : nullptr,
                                ncls == 4 ? r4d_opt(a, 11) : nullptr };
    const RadTensor* Y      = r4d_opt(a, ncls == 4 ? 12 : ncls == 1 ? 6 : 8);
    /* `split` (optional, after y): a checkpoint inside the step -- the token at which each expert's
     * run is cut in two for the map (moe_iqr_packmap_kernel). */
    const RadTensor* split  = r4d_opt(a, ncls == 4 ? 13 : ncls == 1 ? 7 : 9);
    if (!Aq || !As || !sorted || !off || !Y) return R4D_NO(RAD_E_INVAL);
    if (!Aq->data || !As->data || !sorted->data || !off->data || !Y->data)
        return R4D_NO(RAD_E_INVAL);

    static const char* const kNk[4][2] = { { "N", "K" }, { "N_1", "K_1" }, { "N_2", "K_2" },
                                           { "N_3", "K_3" } };
    long long Nc[4] = { 0, 0, 0, 0 }, Kc[4] = { 0, 0, 0, 0 };
    Nc[0] = r4d_geti_or(a, "N", 0);
    Kc[0] = r4d_geti_or(a, "K", 0);
    for (int q = 1; q < ncls; ++q) {
        Nc[q] = r4d_geti_or(a, ncls == 4 ? kNk[q][0] : "N_odd", Nc[0]);
        Kc[q] = r4d_geti_or(a, ncls == 4 ? kNk[q][1] : "K_odd", Kc[0]);
    }
    const int skip_mod6 = ncls == 1 ? (int)r4d_geti_or(a, "skip_mod6", -1) : -1;
    if (ncls == 1 && (skip_mod6 < 0 || skip_mod6 > 5)) return R4D_NO(RAD_E_SHAPE);
    const long long parts = r4d_geti_or(a, "parts", 1);
    const long long n_expert = r4d_geti_or(a, "n_expert", 0);
    const long long top_k = r4d_geti_or(a, "top_k", 0);
    if (parts <= 0 || parts > 255 || n_expert <= 0 || top_k <= 0) return R4D_NO(RAD_E_SHAPE);
    if (n_expert > (long long)kMaxExpert) return R4D_NO(RAD_E_UNSUPPORTED);
    if (r4d_geti_or(a, "group", kBlock) != (long long)kBlock) return R4D_NO(RAD_E_SHAPE);
    const long long a_group = r4d_geti_or(a, "a_group", kBlock);
    if (a_group != (long long)kBlock && a_group != 2 * (long long)kBlock)
        return R4D_NO(RAD_E_UNSUPPORTED);

    /* Every class holds one form: the tables' dtype is the layout's word (r4d_iqr.h). */
    const uint32_t wdt = Wc[0] ? Wc[0]->dtype : 0u;
    if (!is_weight_dtype(wdt)) return R4D_NO(RAD_E_DTYPE);
    const uint32_t word_ = wdt & kWordMask;
    const Form fm = form(word_);
    if (fm.kind != kTrellisMad || fm.scale != kRowF32 || fm.lrb != 0 || fm.lrun < 4)
        return R4D_NO(RAD_E_DTYPE);
    const long long run = (long long)1 << fm.lrun;

    long long N = 0, K = 0;
    Launch g{};
    for (int q = 0; q < ncls; ++q) {
        const long long cnt = ncls == 1 ? n_expert - (n_expert + 5 - skip_mod6) / 6
                                        : (n_expert + ncls - 1 - q) / ncls;
        if (!Wc[q] || !Wsc[q] || Nc[q] <= 0 || Kc[q] <= 0) return R4D_NO(RAD_E_INVAL);
        if (Wc[q]->dtype != wdt || Wsc[q]->dtype != (R4D_DT_IQR_S | word_))
            return R4D_NO(RAD_E_DTYPE);
        /* Pointer tables, one entry an expert (the core's weight_table_tensor). */
        if (Wc[q]->rank != 3 || Wsc[q]->rank != 3 || Wc[q]->stride[0] != 0 ||
            Wsc[q]->stride[0] != 0 || Wc[q]->shape[0] < cnt || Wsc[q]->shape[0] < cnt ||
            (cnt > 0 && (!Wc[q]->data || !Wsc[q]->data)))
            return R4D_NO(RAD_E_SHAPE);
        if (Kc[q] % a_group || !moe_parts_fit(Nc[q], Kc[q], parts, run, n_expert, top_k))
            return R4D_NO(RAD_E_SHAPE);
        g.c[q].w = (const void* const*)Wc[q]->data;
        g.c[q].s = (const void* const*)Wsc[q]->data;
        g.c[q].n = (uint32_t)Nc[q];
        g.c[q].fc = (uint32_t)(Nc[q] / parts);
        g.c[q].pad_ = 0;
        g.c[q].k = (uint32_t)Kc[q];
        if (Nc[q] > N) N = Nc[q];
        if (Kc[q] > K) K = Kc[q];
    }
    for (int q = ncls; q < 4; ++q) g.c[q] = g.c[0];
    if (Aq->dtype != RAD_I8 || As->dtype != RAD_F32 || Y->dtype != RAD_BF16 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);

    long long T = 0, M = 0, Ms = 0;
    if (parts > 1 && Y->rank == 2 && Y->shape[1] != N) return R4D_NO(RAD_E_SHAPE);
    const long long y_ld = moe_iqr_rows_pitch(Y, N, &T);
    if (y_ld < 0 || (y_ld & 7) || T <= 0) return R4D_NO(RAD_E_STRIDE);
    const long long a_ld = moe_iqr_rows_pitch(Aq, K, &M);
    if (a_ld < 0 || M <= 0) return R4D_NO(RAD_E_STRIDE);
    const long long as_ld = moe_iqr_rows_pitch(As, K / a_group, &Ms);
    if (as_ld < 0 || Ms < M) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(sorted) < T || r4d_numel(off) < n_expert + 1) return R4D_NO(RAD_E_SHAPE);
    const char* ord = r4d_gets(a, "a_order");
    const bool a_sorted = ord && !std::strcmp(ord, "sorted");
    if (ord && !a_sorted && std::strcmp(ord, "token")) return R4D_NO(RAD_E_UNSUPPORTED);
    if (M < (a_sorted ? T : (T + top_k - 1) / top_k)) return R4D_NO(RAD_E_SHAPE);

    /* Optional per-expert variable-width cohort table (`mw_runs = "end0:dim0,end1:dim1,..."`). */
    g.mw = IqrMwRuns{};
    if (const char* mws = r4d_gets(a, "mw_runs"); mws && *mws) {
        const long long max_dim = a_sorted ? K : N;
        const long long align = a_sorted ? a_group : (long long)kBlock;
        long long prev_end = 0;
        uint32_t nr = 0u;
        const char* p = mws;
        while (*p) {
            if (nr >= kMwMaxRuns) return R4D_NO(RAD_E_SHAPE);
            char* e1 = nullptr;
            const long long end_e = std::strtoll(p, &e1, 10);
            if (e1 == p || *e1 != ':' || end_e <= prev_end || end_e > n_expert)
                return R4D_NO(RAD_E_SHAPE);
            char* e2 = nullptr;
            const long long dim_e = std::strtoll(e1 + 1, &e2, 10);
            if (e2 == e1 + 1 || dim_e <= 0 || dim_e > max_dim || (dim_e % align) != 0 ||
                (dim_e % (long long)kBlock) != 0 || dim_e > 65535)
                return R4D_NO(RAD_E_SHAPE);
            if (!a_sorted && !moe_parts_fit(dim_e, K, parts, run, n_expert, top_k))
                return R4D_NO(RAD_E_SHAPE);
            g.mw.end[nr] = (uint16_t)end_e;
            g.mw.dim[nr] = (uint16_t)dim_e;
            prev_end = end_e;
            ++nr;
            if (*e2 == ',') p = e2 + 1;
            else if (*e2 == '\0') break;
            else return R4D_NO(RAD_E_SHAPE);
        }
        if (nr == 0u || prev_end != n_expert) return R4D_NO(RAD_E_SHAPE);
    }

    g.nkb = (uint32_t)(K / kBlock);
    const bool band = r4d_moe_in_decode_band(T, n_expert);
    /* a narrow-K projection and the run map's grid take four weight tiles a block */
    if (((!band || g.nkb < 8u) && (N / 16) % 4) || (N / parts) % 16) return R4D_NO(RAD_E_SHAPE);
    g.x = (const int8_t*)Aq->data;
    g.xs = (const float*)As->data;
    g.sorted = (const int32_t*)sorted->data;
    g.off = (const int32_t*)off->data;
    g.y = (uint16_t*)Y->data;
    g.T = (uint32_t)T;
    g.N = (uint32_t)N;
    g.n_expert = (uint32_t)n_expert;
    if (top_k * T > (long long)1 << 31) return R4D_NO(RAD_E_SHAPE);
    g.inv_k = top_k == 1 ? 0u : (uint32_t)(((uint64_t)1 << 32) / (uint64_t)top_k + 1u);
    g.x_ld = (uint32_t)a_ld;
    g.xs_ld = (uint32_t)as_ld;
    g.y_ld = (uint32_t)y_ld;
    g.run_tiles = (uint32_t)(run / 16);
    /* a part's tiles as a reciprocal (slot_token's bound: a tile index is far below 2^32 / tiles) */
    if (parts > 1 && N / parts < 32) return R4D_NO(RAD_E_SHAPE);
    g.inv_ft = parts > 1 ? (uint32_t)(((uint64_t)1 << 32) / (uint64_t)(N / parts / 16) + 1u) : 0u;
    const uint32_t cshift = ncls == 4 ? 2u : ncls == 1 ? 0u : 1u;
    const bool skip_tail = r4d_geti_or(a, "skip_tail", 0) != 0;
    const int zskip_mode = moe_iqr_zskip_mode();
    const bool zskip_on = zskip_mode >= 2 || (zskip_mode == 1 && a_sorted);
    g.mode = (a_sorted ? 1u : 0u) | cshift << 1 | (a_group == 2 * (long long)kBlock ? 8u : 0u) |
             (skip_tail ? 16u : 0u) | (uint32_t)parts << 8 | (uint32_t)(skip_mod6 + 1) << 16 |
             (zskip_on ? kZSkip : 0u);

    /* Fused epilogue (decode band only, KW=4/RTB=1/TPW=8, batches of <=4 rows):
     * operands after `split`: q [T,fc] i8, s [T,fc/128] f32 (fc = N for relu2=1,
     * N/2 for relu2=2); `limit` a power of two > 0 for relu2=1 (exact-inv path). */
    g.fused = false; g.fused_kind = 0; g.yq = nullptr; g.ys = nullptr; g.q_ld = g.s_ld = 0;
    g.r_limit = g.r_inv = 0.0f; g.r_round = 1;
    {
        const int relu2v = r4d_geti_or(a, "relu2", 0);
        if (relu2v != 0) {
            if (relu2v != 1 && relu2v != 2) return R4D_NO(RAD_E_SHAPE);
            if (!band && !(relu2v == 2 && T <= 512 && (N % 256) == 0)) return R4D_NO(RAD_E_SHAPE);
            if (relu2v == 1 && parts != 1) return R4D_NO(RAD_E_SHAPE);
            if (relu2v == 2 && (parts != 2 || (N % 256) != 0)) return R4D_NO(RAD_E_SHAPE);
            const long long fc_out = relu2v == 2 ? N / 2 : N;
            const RadTensor* Q = r4d_opt(a, (ncls == 4 ? 13 : ncls == 1 ? 7 : 9) + 1);
            const RadTensor* Sc = r4d_opt(a, (ncls == 4 ? 13 : ncls == 1 ? 7 : 9) + 2);
            const double lim = r4d_getf(a, "limit", 0.0);
            int lim_exp = 0;
            const bool lim_ok = (relu2v == 2 && lim >= 0.0) || ((lim > 0.0) && std::frexp(lim, &lim_exp) == 0.5);
            if (!Q || !Sc || !Q->data || !Sc->data || Q->dtype != RAD_I8 || Sc->dtype != RAD_F32 ||
                !lim_ok || fc_out % 128 != 0) return R4D_NO(RAD_E_SHAPE);
            long long Tq = 0, Ts = 0;
            const long long ql = moe_iqr_rows_pitch(Q, fc_out, &Tq);
            const long long sl = moe_iqr_rows_pitch(Sc, fc_out / 128, &Ts);
            if (ql < 0 || Tq < T || sl < 0 || Ts < T || (ql & 3) || ((uintptr_t)Q->data & 3u))
                return R4D_NO(RAD_E_STRIDE);
            g.fused = true; g.fused_kind = (uint32_t)relu2v; g.yq = (int8_t*)Q->data; g.ys = (float*)Sc->data;
            g.q_ld = (uint32_t)ql; g.s_ld = (uint32_t)sl;
            g.r_limit = (float)lim; g.r_inv = lim > 0.0 ? (float)(1.0 / lim) : 0.0f;
            g.r_round = r4d_geti_or(a, "round", 1) != 0 ? 1u : 0u;
        }
    }
    /* Compact 16-row run map inside the decode band: 1-WG HTF/LPT unit table eliminates
     * redundant 512-expert off[] scans across T <= 64 (c=1, MTP-3 verify, c=4) and orders
     * host-tier PCIe experts ahead of local VRAM experts (longest-run-first within each tier). */
    const long long dec_map_min = moe_iqr_dec_map_min(n_expert, top_k, (long long)g.nkb, N);
    if (band || g.fused) {
        g.dot_wide = r4d_geti_or(a, "dot_wide", 0) != 0;
        const bool wide_k = moe_iqr_wide_k(g);
        const int htf_mode = moe_iqr_htf_mode();
        const HtfPools pools = htf_mode != 0 ? htf_pools_for_launch(a->scratch, a->rank) : HtfPools{};
        const long long dcap = r4d_moe_blockmap_cap(T, n_expert, kRows);
        const bool htf_auto = htf_mode < 0 && pools.n > 0u && n_expert <= 128 &&
                              dec_map_min > 0 && T >= dec_map_min;
        const bool htf_elig = htf_auto || htf_mode >= 2 ||
                              (htf_mode == 1 && (pools.n > 0u || n_expert >= 256 ||
                                                 (dec_map_min > 0 && T >= dec_map_min)));
        const bool want_dec_map = !g.fused && !g.dot_wide && (wide_k || (N / 16) % 4 == 0) &&
                                  a->scratch && a->scratch_bytes >= r4d_moe_blockmap_bytes(dcap) &&
                                  (htf_elig || (dec_map_min > 0 && T >= dec_map_min));
        if (want_dec_map) {
            g.map = (uint32_t*)a->scratch;
            g.chain = r4d_geti_or(a, "chain", 0) != 0;
            int rc;
            if (htf_elig) {
                rc = g.chain
                    ? R4D_EMIT(stream, moe_iqr_htf_map_kernel<r4dchain>, dim3(1), dim3(256), 0,
                               g.off, g.c[0].w, g.c[1].w, g.c[2].w, g.c[3].w, g.n_expert, g.T,
                               (uint32_t)dcap, g.map, g.mode, pools)
                    : R4D_EMIT(stream, moe_iqr_htf_map_kernel<R4dUnchained>, dim3(1), dim3(256), 0,
                               g.off, g.c[0].w, g.c[1].w, g.c[2].w, g.c[3].w, g.n_expert, g.T,
                               (uint32_t)dcap, g.map, g.mode, pools);
                if (rc != RAD_OK) return rc;
                g.gx = (uint32_t)std::min<long long>(dcap, T);
            } else {
                rc = r4d_moe_blockmap_emit(stream, g.off, g.n_expert, g.T, kRows,
                                           (uint32_t)dcap, g.map, skip_tail, g.chain);
                if (rc != RAD_OK) return rc;
                const long long dmax = skip_tail ? T : (T + (T + kRows - 1) / kRows);
                g.gx = (uint32_t)std::min<long long>(dcap, dmax);
            }
            g.dec_map = true;
            g.mode |= 64u;
        } else {
            g.map = nullptr;
            /* A tile of r rows holds at most r runs, so T slots serve every tile: slot x is run
             * x % 16 of tile x / 16, and the last tile's slots end with its rows. */
            g.gx = (uint32_t)T;
            if (!g.fused && T <= 64 && (ds41_projection(N, K, parts, n_expert, top_k) || top_k == 10)) {
                g.mode |= kShortRuns;
                if ((uint64_t)g.T * moe_iqr_decode_ny(g) >= 1024u) {
                    g.mode |= kCompactRuns;
                    g.gx = ((g.T + kRows - 1) / kRows) * kRunStride;
                }
            }
            /* The band's one launch has a chained form; the run map's two launches stay plain. */
            g.chain = r4d_geti_or(a, "chain", 0) != 0;
        }
    } else {
        g.dot_wide = false;
        long long cap = r4d_moe_blockmap_cap(T, n_expert, kRows * kMapTiles);
        if (!a->scratch || a->scratch_bytes < r4d_moe_blockmap_bytes(cap))
            return R4D_NO(RAD_E_SCRATCH);
        g.map = (uint32_t*)a->scratch;
        /* All packed forms require 32-bit activation offsets and sufficient map scratch.
         * Low rates use eight tiles only, enabled for the large DeepSeek projections or
         * explicitly pinned for the byte-for-byte selftest. */
        const uint32_t pin = map_tiles_pin();
        /* A split takes the packed map whatever the rows: its entries carry their row counts, and
         * its bytes are the run map's. */
        const bool split_on = split && split->data && split->dtype == RAD_I32;
        const long long capp = split_on ? pack_cap_split(T, n_expert) : pack_cap(T, n_expert);
        static const bool u1_pack10 = []() {
            const char* e = getenv("RADIANCE_DS41_U1_PACK10");
            return !e || e[0] != '0';
        }();
        const bool low = low_pack_form(fm.bits, fm.L);
        const bool low_ok = u1_pack10
            ? (T >= n_expert * 64 && ds41_projection(N, K, parts, n_expert, top_k))
            : low_pack_shape(N, K, parts, n_expert, top_k, T);
        const bool eligible = !low || pin == kPackTiles || low_ok;
        g.packed = pack_map_form(fm.bits, fm.L) && eligible &&
                   (split_on || (pin ? pin == kPackTiles : T >= kPackMinRowsPerExpert * n_expert)) &&
                   (unsigned long long)M * (unsigned long long)a_ld + (unsigned long long)K <
                       (1ull << 32) &&
                   (unsigned long long)Ms * (unsigned long long)as_ld < (1ull << 32) &&
                   a->scratch_bytes >= r4d_moe_blockmap_bytes(capp);
        const uint32_t auto_pt = ((!low || u1_pack10) && K >= 1024 && T >= n_expert * 64)
            ? (fm.bits >= 3 ? 8u : 10u) : kPackTiles;  /* u3 (bits>=3) prefill: 8 tiles; u2 keeps 10 */
        g.pack_tiles = (pin == kPackTiles) ? kPackTiles : auto_pt;
        /* Chain the run-map pair (blockmap + moe_iqr_kernel) for decode/verify steps on small
         * mixed-rate cohorts (e.g. 24-32 U3/U4 experts), matching r4d_moe.hip's T <= 1024 gate. */
        g.chain = !g.packed && r4d_geti_or(a, "chain", 0) != 0 && T <= 1024;
        int rc;
        if (g.packed) {
            cap = capp;
            rc = R4D_EMIT(stream, moe_iqr_packmap_kernel, dim3(1), dim3(256), 0, g.off, g.n_expert,
                          g.T, kRows * g.pack_tiles, (uint32_t)cap, g.map, g.sorted,
                          split_on ? (const int32_t*)split->data : nullptr, (uint32_t)top_k,
                          skip_tail ? 1u : 0u);
        } else {
            rc = r4d_moe_blockmap_emit(stream, g.off, g.n_expert, g.T, kRows * kMapTiles,
                                       (uint32_t)cap, g.map, skip_tail, g.chain);
        }
        if (rc != RAD_OK) return rc;
        const long long grid_cap = g.packed
            ? std::min(cap, pack_grid_cap(T, n_expert, (long long)(kRows * g.pack_tiles), split_on))
            : cap;
        g.gx = (uint32_t)grid_cap;
    }
    /* Y-fastest dispatch for prefill map and single-stream decode/verify (T<=96, M<=12): keeps
     * expert activations hot in L2 across full d11 verify without hurting c=4..16 (T>=112). */
    if ((!band || g.dec_map || (!g.map && g.T <= 96u)) && g.gx <= 65535u) g.mode |= 32u;

    int rc = R4D_NO(RAD_E_DTYPE);
#define R4D_MOEIQR_CASE(b_, l_)                                                                   \
    if (fm.bits == b_ && fm.L == l_)                                                              \
        rc = launch_form<FormT<kTrellisMad, b_, 0, l_, 0, kRowF32>>(g, stream);
    R4D_MOEIQR_FORMS(R4D_MOEIQR_CASE)
#undef R4D_MOEIQR_CASE
    if (rc != RAD_OK) return rc;
    R4D_MOEIQR_CHK();
    return RAD_OK;
}

int64_t moe_iqr_scratch(const RadArgs* a) {
    if (r4d_geti_or(a, "relu2", 0) != 0) return 0;
    const long long n_expert = r4d_geti_or(a, "n_expert", 0);
    const long long top_k    = r4d_geti_or(a, "top_k", 0);
    const long long M        = r4d_geti_or(a, "M", 0);
    if (n_expert <= 0 || n_expert > (long long)kMaxExpert || top_k <= 0 || M <= 0) return 0;
    const long long T = M * top_k;
    if (r4d_moe_in_decode_band(T, n_expert)) {
        /* No N / K here: reserve for the u3-down floor (8) when DS41-eligible (keep 64 for
         * 512-expert TP1 and ML5 top_k==10), so scratch never falls short when wide-K applies. */
        const long long dec_map_min =
            ((n_expert >= 512 && top_k >= 8) || top_k == 10) ? 64 : 8;
        if (moe_iqr_htf_mode() > 0 || T >= dec_map_min)
            return r4d_moe_blockmap_bytes(r4d_moe_blockmap_cap(T, n_expert, kRows));
        return 0;
    }
    /* the run map's entries or the packed map's, whichever are more */
    return r4d_moe_blockmap_bytes(std::max(r4d_moe_blockmap_cap(T, n_expert, kRows * kMapTiles),
                                           pack_cap_split(T, n_expert)));
}

}  // namespace

extern "C" int r4d_rad_moe_gemm_iqr(const RadArgs* a, RadStream s) {
    return moe_iqr_launch(a, s, 2);
}
extern "C" int r4d_rad_moe_gemm_iqr_mod4(const RadArgs* a, RadStream s) {
    return moe_iqr_launch(a, s, 4);
}
extern "C" int64_t r4d_rad_moe_gemm_iqr_scratch(const RadArgs* a) { return moe_iqr_scratch(a); }
/* Pins the prefill map's token tiles of moe_gemm_iqr for tests: 4 the run map, 8 the packed map,
 * anything else the rule (see g_moe_iqr_map_tiles). */
extern "C" void r4d_moe_iqr_pin_map_tiles(int nt) {
    g_moe_iqr_map_tiles.store(nt == (int)kMapTiles || nt == (int)kPackTiles ? nt : 0,
                              std::memory_order_relaxed);
}
/* Registers a device activation arena [arena_lo, arena_hi) with its pinned host-pool extents
 * [lo, hi) for Host-Tier-First decode scheduling (multi-model fleet safe; evicted automatically
 * on Arena::release() via r4d::on_freed). Called once per rank at bringup by Engine
 * (core/engine_bringup.cpp); optional, zero ABI bump. */
extern "C" void r4d_moe_iqr_set_arena_host_pools(uint64_t arena_lo, uint64_t arena_hi,
                                                 const uint64_t* lo, const uint64_t* hi, int n) {
    if (arena_hi <= arena_lo) return;
    const HtfPools next = htf_build_pools(lo, hi, n);
    std::lock_guard<std::mutex> lk(g_htf_pools_mu);
    int target = -1;
    int first_free = -1;
    for (uint32_t i = 0u; i < kHtfMaxArenas; ++i) {
        const uint64_t alo = g_htf_arenas[i].arena_lo.load(std::memory_order_relaxed);
        const uint64_t ahi = g_htf_arenas[i].arena_hi.load(std::memory_order_relaxed);
        if (ahi > alo) {
            if (alo < arena_hi && ahi > arena_lo) {
                if (target < 0) target = (int)i;
                else htf_slot_write(g_htf_arenas[i], 0u, 0u, HtfPools{});
            }
        } else if (first_free < 0) {
            first_free = (int)i;
        }
    }
    if (target < 0) {
        target = first_free >= 0 ? first_free : (int)(g_htf_arena_cursor++ % kHtfMaxArenas);
    }
    htf_slot_write(g_htf_arenas[(uint32_t)target], arena_lo, arena_hi, next);
    htf_arena_recount_locked();
}
/* Fallback per-rank registration for standalone callers (e.g. r4d_selftest) whose scratch lives
 * outside any registered engine activation arena. */
extern "C" void r4d_moe_iqr_set_host_pools(int rank, const uint64_t* lo, const uint64_t* hi,
                                           int n) {
    if (rank < 0 || rank >= (int)kHtfMaxRanks) return;
    const HtfPools next = htf_build_pools(lo, hi, n);
    std::lock_guard<std::mutex> lk(g_htf_pools_mu);
    htf_slot_write(g_htf_pools[rank], 0u, 0u, next);
}
/* Pins the decode HTF/LPT unit-table mode for tests (-1: env var, 0: off, 1: default, 2: force). */
extern "C" void r4d_moe_iqr_set_htf_mode(int mode) {
    g_moe_iqr_htf_pin.store((mode >= 0 && mode <= 2) ? mode : -1, std::memory_order_relaxed);
}
/* Pins the ReLU^2 zero-skipping mode for tests (-1: env var, 0: off, 1: down_proj, 2: force). */
extern "C" void r4d_moe_iqr_set_zskip_mode(int mode) {
    g_moe_iqr_zskip_pin.store((mode >= 0 && mode <= 2) ? mode : -1, std::memory_order_relaxed);
}
/* Pins the opt-in mixed-K IQR cohort fusion mode for tests (-1: env var, 0: off, 1: on). */
extern "C" void r4d_moe_iqr_set_mixed_k_mode(int mode) {
    g_moe_iqr_mixed_k_pin.store((mode == 0 || mode == 1) ? mode : -1, std::memory_order_relaxed);
}
extern "C" int r4d_rad_moe_gemm_iqr_sparse6(const RadArgs* a, RadStream s) {
    return moe_iqr_launch(a, s, 1);
}
