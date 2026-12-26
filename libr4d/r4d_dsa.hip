#include <hip/hip_runtime.h>
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"
#include "r4d_fp8_wmma.h"
#include <climits>
#include <cmath>

namespace {
struct ScoreMeta {
    long qr, qh, qsr, qsc, gr, gc, kr, ksr, btr, btc, cur, ncr, op;
    float norm;
    int rows, blocks, btiles, seqs, pages, row0;
};
__device__ uint32_t bytes4(const uint8_t* p) {
    if (!((uintptr_t)p & 3)) return *(const uint32_t*)p;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
template <int kHeads, int kScoreTiles>
struct ScoreLds {
    static constexpr int kWaves = kHeads / 16, kScoreKeys = 16 * kScoreTiles;
    __align__(16) uint8_t qa[kHeads * 136];
    __align__(16) uint8_t kb[kScoreKeys * 136];
    int seq;
    int pages[kScoreKeys];
    float scales[kScoreKeys];
    float coefficients[kHeads];
    float partial[kWaves][kScoreKeys];
};

/* One wave covers 16 heads (heads=16, Hy4.1-flash) and two waves cover 32 heads (heads=32, DS4.1),
 * reusing the query across `kScoreTiles` 16-key tiles (one up to 32 blocks and two past them).
 * 1D flattened grid avoids the gfx12 TTMP7 blockIdx.y hazard. Factored into a __device__ helper
 * so the early return on `b0 >= live` never skips r4d_chain_done() on the chained form. */
template <int kHeads, int kScoreTiles>
__device__ __forceinline__ void dsa_score_work(
    const uint8_t* q, const float* qs, const float* gate, const uint8_t* k, const float* ks,
    const int* bt, const int* cu, const int* nc, float* out, const ScoreMeta& m,
    ScoreLds<kHeads, kScoreTiles>& L) {
    constexpr int kWaves = kHeads / 16;
    constexpr int kThreads = kWaves * 32;
    constexpr int kScoreKeys = 16 * kScoreTiles;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int r = (int)(blockIdx.x / (unsigned)m.btiles);
    const int b0 = (int)(blockIdx.x % (unsigned)m.btiles) * kScoreKeys;
    if (!tid) {
        L.seq = -1;
        for (int s = 0; s < m.seqs; ++s)
            if (m.row0 + r >= cu[(long)s * m.cur] && m.row0 + r < cu[(long)(s + 1) * m.cur]) {
                L.seq = s;
                break;
            }
    }
    __syncthreads();
    const int live = L.seq >= 0 ? min(nc[(long)L.seq * m.ncr], m.blocks) : 0;
    if (b0 >= live) {
        for (int i = tid; i < kScoreKeys; i += kThreads)
            if (b0 + i < m.blocks) out[(long)r * m.op + b0 + i] = -INFINITY;
        return;
    }
    for (int i = tid; i < kScoreKeys; i += kThreads) {
        const int b = b0 + i;
        int p = L.seq >= 0 && b < m.blocks && b < nc[(long)L.seq * m.ncr]
                    ? bt[(long)L.seq * m.btr + b * m.btc]
                    : -1;
        if (p >= m.pages) p = -1;
        L.pages[i] = p;
        L.scales[i] = p >= 0 ? ks[(long)p * m.ksr] : 0;
    }
    if (tid < kHeads)
        L.coefficients[tid] = qs[(long)r * m.qsr + tid * m.qsc] * gate[(long)r * m.gr + tid * m.gc];
    for (int j = tid; j < kHeads * 32; j += kThreads) {
        const int h = j / 32, d = (j % 32) * 4;
        *(uint32_t*)(L.qa + h * 136 + d) = bytes4(q + (long)r * m.qr + (long)h * m.qh + d);
    }
    __syncthreads();
    for (int j = tid; j < kScoreKeys * 32; j += kThreads) {
        const int b = j / 32, d = (j % 32) * 4, p = L.pages[b];
        *(uint32_t*)(L.kb + b * 136 + d) = p >= 0 ? bytes4(k + (long)p * m.kr + d) : 0;
    }
    __syncthreads();
    r4d_fp8::f8v acc[kScoreTiles];
#pragma unroll
    for (int tile = 0; tile < kScoreTiles; ++tile) acc[tile] = r4d_fp8::acc_zero();
#pragma unroll
    for (int d = 0; d < 128; d += 16) {
        const auto a = r4d_fp8::frag<128>(L.qa, wave * 16, d, lane);
#pragma unroll
        for (int tile = 0; tile < kScoreTiles; ++tile)
            acc[tile] = r4d_fp8::mma(a, r4d_fp8::frag<128>(L.kb, tile * 16, d, lane), acc[tile]);
    }
#pragma unroll
    for (int tile = 0; tile < kScoreTiles; ++tile) {
        float value = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            value += fmaxf(acc[tile][j], 0.0f) * L.coefficients[wave * 16 + (lane >> 4) * 8 + j];
        value += __shfl_xor(value, 16, 32);
        if (lane < 16) L.partial[wave][tile * 16 + lane] = value;
    }
    __syncthreads();
    for (int i = tid; i < kScoreKeys; i += kThreads) {
        if (b0 + i < m.blocks) {
            float sum = L.partial[0][i];
            if constexpr (kWaves > 1) sum += L.partial[1][i];
            out[(long)r * m.op + b0 + i] =
                L.pages[i] >= 0 ? sum * L.scales[i] * m.norm : -INFINITY;
        }
    }
}

template <int kHeads, int kScoreTiles, class C>
__global__ __launch_bounds__((kHeads / 16) * 32) void dsa_score_kernel(
    const uint8_t* q, const float* qs, const float* gate, const uint8_t* k, const float* ks,
    const int* bt, const int* cu, const int* nc, float* out, ScoreMeta m) {
    if constexpr (C::on) r4d_chain_wait();
    __shared__ ScoreLds<kHeads, kScoreTiles> L;
    dsa_score_work<kHeads, kScoreTiles>(q, qs, gate, k, ks, bt, cu, nc, out, m, L);
    if constexpr (C::on) r4d_chain_done();
}
constexpr int kDsaTRows = 16;
constexpr int kDsaTWaves = 8;
constexpr int kDsaTThreads = kDsaTWaves * 32;
constexpr int kDsaTKeys = kDsaTWaves * 16;
constexpr int kDsaTileRows = 256;

__device__ __forceinline__ int dsa_seq_of(const int* cu, long cur, int nseq, int row) {
    int lo = 0, hi = nseq;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (cu[(long)mid * cur] <= row) lo = mid;
        else hi = mid;
    }
    return (row >= cu[(long)lo * cur] && row < cu[(long)(lo + 1) * cur]) ? lo : -1;
}

/* 16-row x 128-key tiled FP8 WMMA scorer for prefill (m.rows >= 256), mirroring
 * r4d_idx_score_bf16.hip. Each wave owns 16 keys, holds their fragment registers across the
 * 16 query rows, and reloads them only when the row's sequence changes. Queries stage in LDS
 * (128 head-rows at pitch 136 B; ~17.6 KiB total LDS) for conflict-free fragment reads.
 * 1D flattened grid avoids the gfx12 TTMP7 blockIdx.y hazard. */
template <int kHeads>
__global__ __launch_bounds__(kDsaTThreads) void dsa_score_tile_kernel(
    const uint8_t* q, const float* qs, const float* gate, const uint8_t* k, const float* ks,
    const int* bt, const int* cu, const int* nc, float* out, ScoreMeta m) {
    static_assert(kHeads == 16 || kHeads == 32, "dsa_score_tile_kernel supports 16 or 32 heads");
    constexpr int kStage = 128 / kHeads;      /* 8 rows (heads=16), 4 rows (heads=32) */
    constexpr int kQRows = kStage * kHeads;   /* 128 head-rows = 17,408 B in LDS */
    constexpr int kKS = 8;                    /* 128 / 16 WMMA K steps */
    __shared__ __align__(16) uint8_t qa[kQRows * 136];
    __shared__ float sh_coeff[kQRows];
    __shared__ int sh_seq[kDsaTRows];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int half = lane >> 4, col = lane & 15;
    const int rt = (int)(blockIdx.x / (unsigned)m.btiles);
    const int btile = (int)(blockIdx.x % (unsigned)m.btiles);
    const int m0 = rt * kDsaTRows;
    const int b0 = btile * kDsaTKeys + wave * 16;
    const int b = b0 + col;

    if (tid < kDsaTRows) {
        const int r = m0 + tid;
        sh_seq[tid] = r < m.rows ? dsa_seq_of(cu, m.cur, m.seqs, m.row0 + r) : -1;
    }

    const bool q_aligned16 = !(((uintptr_t)q | (uintptr_t)m.qr | (uintptr_t)m.qh) & 15ul);
    const bool k_aligned8 = !(((uintptr_t)k | (uintptr_t)m.kr) & 7ul);

    /* Wave-uniform cache of the 16 keys for `kseq`, reused across rows of the same sequence. */
    int kseq = INT_MIN, live = 0;
    bool page_ok = false;
    float scale = 0.0f;
    r4d_fp8::i2v kf[kKS];

    /* No wave returns early: all waves execute every staging barrier. */
    for (int r0 = 0; r0 < kDsaTRows && m0 + r0 < m.rows; r0 += kStage) {
        __syncthreads(); /* sh_seq written (r0 == 0); prior stage's qa/sh_coeff read */
        if (q_aligned16) {
            for (int j = tid; j < kQRows * 8; j += kDsaTThreads) {
                const int h_all = j >> 3, d = (j & 7) * 16;
                const int rr = h_all / kHeads, h = h_all % kHeads;
                const int r = m0 + r0 + rr;
                if (r < m.rows) {
                    const uint4 v = *(const uint4*)(q + (long)r * m.qr + (long)h * m.qh + d);
                    /* LDS pitch 136 is 8B-aligned (not 16B-aligned), so store as two uint2s. */
                    *(uint2*)(qa + h_all * 136 + d) = make_uint2(v.x, v.y);
                    *(uint2*)(qa + h_all * 136 + d + 8) = make_uint2(v.z, v.w);
                }
            }
        } else {
            for (int j = tid; j < kQRows * 32; j += kDsaTThreads) {
                const int h_all = j >> 5, d = (j & 31) * 4;
                const int rr = h_all / kHeads, h = h_all % kHeads;
                const int r = m0 + r0 + rr;
                if (r < m.rows)
                    *(uint32_t*)(qa + h_all * 136 + d) =
                        bytes4(q + (long)r * m.qr + (long)h * m.qh + d);
            }
        }
        if (tid < kQRows) {
            const int rr = tid / kHeads, h = tid % kHeads;
            const int r = m0 + r0 + rr;
            if (r < m.rows)
                sh_coeff[tid] = qs[(long)r * m.qsr + (long)h * m.qsc] *
                                gate[(long)r * m.gr + (long)h * m.gc];
        }
        __syncthreads();
        if (b0 >= m.blocks) continue; /* wave-uniform */

        for (int rr = 0; rr < kStage && m0 + r0 + rr < m.rows; ++rr) {
            const int r = m0 + r0 + rr;
            const int seq = sh_seq[r0 + rr];
            if (seq != kseq) {
                kseq = seq;
                live = seq >= 0 ? min(nc[(long)seq * m.ncr], m.blocks) : 0;
                if (b0 < live) { /* wave-uniform */
                    int p = b < live ? bt[(long)seq * m.btr + (long)b * m.btc] : -1;
                    if (p >= m.pages) p = -1;
                    page_ok = p >= 0;
                    scale = page_ok ? ks[(long)p * m.ksr] : 0.0f;
                    if (page_ok) {
                        const uint8_t* kp = k + (long)p * m.kr + half * 8;
                        if (k_aligned8) {
#pragma unroll
                            for (int ks_i = 0; ks_i < kKS; ++ks_i) {
                                const uint2 v = *(const uint2*)(kp + ks_i * 16);
                                kf[ks_i][0] = (int)v.x;
                                kf[ks_i][1] = (int)v.y;
                            }
                        } else {
#pragma unroll
                            for (int ks_i = 0; ks_i < kKS; ++ks_i) {
                                kf[ks_i][0] = (int)bytes4(kp + ks_i * 16);
                                kf[ks_i][1] = (int)bytes4(kp + ks_i * 16 + 4);
                            }
                        }
                    } else {
#pragma unroll
                        for (int ks_i = 0; ks_i < kKS; ++ks_i) {
                            kf[ks_i][0] = 0;
                            kf[ks_i][1] = 0;
                        }
                    }
                }
            }
            if (b0 >= live) { /* wave-uniform */
                if (half == 0 && b < m.blocks) out[(long)r * m.op + b] = -INFINITY;
                continue;
            }
            const uint8_t* qa_row = qa + (size_t)(rr * kHeads) * 136u;
            const float* coeff_row = sh_coeff + rr * kHeads;
            float sum = 0.0f;
#pragma unroll
            for (int hh = 0; hh < kHeads / 16; ++hh) {
                r4d_fp8::f8v acc = r4d_fp8::acc_zero();
#pragma unroll
                for (int ks_i = 0; ks_i < kKS; ++ks_i)
                    acc = r4d_fp8::mma(r4d_fp8::frag<128>(qa_row, hh * 16, ks_i * 16, lane),
                                       kf[ks_i], acc);
                float value = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    value += fmaxf(acc[j], 0.0f) * coeff_row[hh * 16 + half * 8 + j];
                value += __shfl_xor(value, 16, 32);
                sum = hh == 0 ? value : sum + value;
            }
            if (half == 0 && b < m.blocks)
                out[(long)r * m.op + b] = page_ok ? sum * scale * m.norm : -INFINITY;
        }
    }
}
/* The step's cu rebased to a part's first row: an op that reads cu over the part's own rows
 * (qsa_select) then finds each row's sequence unchanged. */
__global__ void dsa_rebase_kernel(const int* cu, int* out, long cs, long os, int n, int row0) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(long)i * os] = cu[(long)i * cs] - row0;
}
int score_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    RadTensor q = a->t[0], qs = a->t[1], g = a->t[2];
    RadTensor k = a->t[3], ks = a->t[4];
    const bool packed = k.dtype == RAD_U8;
    if (packed) {
        if (ks.data || k.rank != 4 || k.shape[1] != 1 || k.shape[2] != 4 || k.shape[3] != 34 ||
            k.stride[3] != 1 || k.stride[2] != 34 || k.stride[0] < 136 || k.stride[0] % 4 ||
            ((uintptr_t)k.data & 3))
            return RAD_E_SHAPE;
        ks = {};
        ks.data = k.data ? (uint8_t*)k.data + 128 : nullptr;
        ks.dtype = RAD_F32;
        ks.rank = 1;
        ks.shape[0] = k.shape[0];
        ks.stride[0] = k.stride[0] / 4;
        k.dtype = RAD_F8E4M3;
        k.rank = 2;
        k.shape[1] = 128;
        k.stride[1] = 1;
    }
    const auto &bt = a->t[5], &cu = a->t[6], &nc = a->t[7], &o = a->t[8];
    const RadTensor* cu_part = rad_arg_in(a, 9);
    const long long part = r4d_geti_or(a, "row_part", -1);
    const long long heads = r4d_geti_or(a, "heads", 0);
    if (heads != 16 && heads != 32) return RAD_E_SHAPE;
    if (q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && g.rank == 2 &&
        q.shape[0] == g.shape[0] * heads && qs.shape[0] == q.shape[0]) {
        q.rank = 3;
        q.shape[0] = g.shape[0];
        q.shape[2] = q.shape[1];
        q.shape[1] = heads;
        q.stride[2] = q.stride[1];
        q.stride[1] = q.stride[0];
        q.stride[0] *= heads;
        qs.shape[0] = g.shape[0];
        qs.shape[1] = heads;
        qs.stride[1] = qs.stride[0];
        qs.stride[0] *= heads;
    }
    /* A part scores o's rows from step row part * rows; the query operands span the step. */
    const long long rows = o.rank == 2 ? o.shape[0] : 0, row0 = part > 0 ? part * rows : 0;
    if (part >= 0) {
        if (q.rank != 3 || qs.rank != 2 || g.rank != 2 || rows < 1 || part > INT_MAX / rows ||
            q.shape[0] < row0 + rows || qs.shape[0] != q.shape[0] || g.shape[0] != q.shape[0])
            return RAD_E_SHAPE;
        if (q.data && qs.data && g.data) {
            q.data = (uint8_t*)q.data + row0 * q.stride[0];
            qs.data = (float*)qs.data + row0 * qs.stride[0];
            g.data = (float*)g.data + row0 * g.stride[0];
        }
        q.shape[0] = qs.shape[0] = g.shape[0] = rows;
    }
    if (cu_part) {
        if (part < 0) return RAD_E_INVAL;
        if (cu_part->dtype != RAD_I32) return RAD_E_DTYPE;
        if (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1)
            return RAD_E_SHAPE;
    }
    if (q.dtype != RAD_F8E4M3 || k.dtype != RAD_F8E4M3 || qs.dtype != RAD_F32 ||
        g.dtype != RAD_F32 || ks.dtype != RAD_F32 || o.dtype != RAD_F32 || bt.dtype != RAD_I32 ||
        cu.dtype != RAD_I32 || nc.dtype != RAD_I32)
        return RAD_E_DTYPE;
    for (int i = 0; i < 9; ++i)
        if (!(packed && i == 4) && !a->t[i].data) return RAD_E_INVAL;
    if (r4d_geti_or(a, "n", 0) != 128 || q.rank != 3 || q.shape[0] < 1 || q.shape[0] > 65535 ||
        q.shape[1] != heads || q.shape[2] != 128 || q.stride[2] != 1 || q.stride[1] < 128 ||
        q.stride[0] < heads * q.stride[1] || qs.rank != 2 || g.rank != 2 ||
        qs.shape[0] != q.shape[0] || g.shape[0] != q.shape[0] || qs.shape[1] != heads ||
        g.shape[1] != heads || qs.stride[1] < 1 || g.stride[1] < 1 ||
        qs.stride[0] < heads * qs.stride[1] || g.stride[0] < heads * g.stride[1] || k.rank != 2 ||
        k.shape[0] < 1 || k.shape[0] > INT_MAX || k.shape[1] != 128 || k.stride[1] != 1 ||
        k.stride[0] < 128 || ks.rank != 1 || ks.shape[0] != k.shape[0] || ks.stride[0] < 1 ||
        bt.rank != 2 || bt.shape[0] < 1 || bt.shape[0] > INT_MAX || bt.stride[1] < 1 ||
        cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || nc.rank != 1 ||
        nc.shape[0] != bt.shape[0] || cu.stride[0] < 1 || nc.stride[0] < 1 || o.rank != 2 ||
        o.shape[0] != q.shape[0] || o.shape[1] < 1 || o.shape[1] > INT_MAX - 15 ||
        o.shape[1] > bt.shape[1] || o.stride[1] != 1 || o.stride[0] < o.shape[1] ||
        bt.stride[0] < bt.shape[1] * bt.stride[1])
        return RAD_E_SHAPE;
    const bool tiled = q.shape[0] >= kDsaTileRows;
    const int nt = o.shape[1] <= 32 ? 1 : 2;
    const long long rtiles = tiled ? (q.shape[0] + kDsaTRows - 1) / kDsaTRows : q.shape[0];
    const long long btiles = tiled ? (o.shape[1] + kDsaTKeys - 1) / kDsaTKeys
                                   : (o.shape[1] + 16 * nt - 1) / (16 * nt);
    if (rtiles * btiles > 0x7fffffffll) return RAD_E_SHAPE;
    const float norm = 1.0f / std::sqrt((float)(heads * 128));
    ScoreMeta m{ q.stride[0],      q.stride[1],    qs.stride[0],     qs.stride[1],
                 g.stride[0],      g.stride[1],    k.stride[0],      ks.stride[0],
                 bt.stride[0],     bt.stride[1],   cu.stride[0],     nc.stride[0],
                 o.stride[0],      norm,           (int)q.shape[0],  (int)o.shape[1],
                 (int)btiles,      (int)bt.shape[0], (int)k.shape[0], (int)row0 };
    if (cu_part) {
        const int rc = R4D_EMIT(stream, dsa_rebase_kernel, dim3(1), dim3(64), 0,
                                (const int*)cu.data, (int*)cu_part->data, cu.stride[0],
                                cu_part->stride[0], (int)cu.shape[0], (int)row0);
        if (rc != RAD_OK) return rc;
    }
    if (tiled) {
#define SCORE_TILE(H)                                                                              \
    R4D_EMIT(stream, (dsa_score_tile_kernel<H>), dim3((unsigned)(rtiles * btiles)),                \
             dim3(kDsaTThreads), 0, (const uint8_t*)q.data, (const float*)qs.data,                 \
             (const float*)g.data, (const uint8_t*)k.data, (const float*)ks.data,                  \
             (const int*)bt.data, (const int*)cu.data, (const int*)nc.data, (float*)o.data, m)
        return heads == 16 ? SCORE_TILE(16) : SCORE_TILE(32);
#undef SCORE_TILE
    }
#define SCORE_EMIT(H, NT, CH_)                                                                     \
    R4D_EMIT(stream, (dsa_score_kernel<H, NT, CH_>), dim3((unsigned)(rtiles * btiles)),            \
             dim3((H / 16) * 32), 0, (const uint8_t*)q.data, (const float*)qs.data,                \
             (const float*)g.data, (const uint8_t*)k.data, (const float*)ks.data,                  \
             (const int*)bt.data, (const int*)cu.data, (const int*)nc.data, (float*)o.data, m)
#define SCORE(H, NT)                                                                               \
    ((!cu_part && r4d_geti_or(a, "chain", 0) != 0 &&                                               \
      (uint64_t)rtiles * (uint64_t)btiles <= 128ull &&                                             \
      (uint64_t)rtiles * (uint64_t)btiles * (uint64_t)((H) / 16) <= 384ull)                        \
         ? SCORE_EMIT(H, NT, r4dchain)                                                             \
         : SCORE_EMIT(H, NT, R4dUnchained))
    if (heads == 16) return nt == 1 ? SCORE(16, 1) : SCORE(16, 2);
    return nt == 1 ? SCORE(32, 1) : SCORE(32, 2);
#undef SCORE
#undef SCORE_EMIT
}
}
extern "C" int r4d_rad_dsa_score(const RadArgs* a, RadStream stream) {
    return score_body(a, stream);
}

/* Compiled in this existing R4D_UNITS translation unit so libr4d/CMakeLists.txt stays untouched. */
#include "r4d_mla_row_norm_rope_store.hip"
