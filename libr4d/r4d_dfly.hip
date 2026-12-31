// r4d_dfly.hip -- dfly_sel: the page table and length a DFly2 draft row attends through.
//
//   For sequence s (rows [cu[s], cu[s+1])): a = pos[cu[s]], g0 = a > 0 ? (a-1)/ratio : 0,
//   k = src[s], n = nsel[k]. n > 0: nrec = n-1, out[r][c] = sel[k][c] for c < nrec (the source's
//   recalled pages; its own page is bt[g0]); n = 0: nrec = g0, out[r][c] = bt[s][c] (a densely
//   attended source). e = pos[r]/ratio - g0; out[r][nrec+j] = bt[s][g0+j] for j = 0..e; -1 to
//   `blocks`. len[r] = nrec*ratio + pos[r] - g0*ratio + 1; count[r] = nrec + e + 1 (optional).
//   A source of -1 or outside `sel`, a table past `blocks`, a recalled count past `blocks_in` or a
//   page past bt's pitch: the row is -1 and len (count) 0. Rows no sequence holds likewise.
//
// libref/ref_dfly.cpp is the oracle (byte for byte), kernels/dfly2.md §4 the design; written for
// this repository.
//
// One warp of 32 threads a (row, 64-column chunk): lane 0 computes the row's scalars (a, g0, k, n,
// nrec, e) once -- binary search of cu included -- and broadcasts them with __shfl_sync, so there
// is no LDS and no __syncthreads. Each lane writes two adjacent columns, as one int2 load/store
// when both columns fall in the same source region and both addresses are 8-byte aligned, else
// scalar. Bit-identical to the per-thread recompute. No scratch. len and count are written by
// lane 0. Columns of `out` at and past `blocks` are not touched.
//
// Also here, q_split_rope: one launch splitting q_b's [M, H*(N+RO)] output into q_nope [M, H*N]
// (plain copy) and q_rope [M, H*RO] rotated by rope_turn (the same expression, and the same
// (2i, 2i+1) pair layout, as the `rope` launch it replaces), so the draft layer's copy+copy+rope
// chain is one launch. Entry point only -- registration (r4d_rows.cpp / r4d_plugin.h / schemas)
// is outside this file's ownership; the kernel is byte-identical to the chain it replaces.
#include <hip/hip_runtime.h>
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_rope.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

enum { kDfThreads = 32, kDfCols = 64 };  // one warp, two columns a lane

struct DflySel {
    const int32_t* sel;
    const int32_t* nsel;
    const int32_t* src;
    const int32_t* bt;
    const int32_t* pos;
    const int32_t* cu;
    int32_t* out;
    int32_t* len;
    int32_t* cnt;          // may be null
    int64_t sp, bp, op;    // row pitches of sel, bt, out
    int32_t M, R, n_seq, pitch, blocks, blocks_in, ratio;
};

// The sequence a row belongs to: the last s with cu[s] <= m. -1 outside [cu[0], cu[n_seq]).
__device__ __forceinline__ int32_t df_seq_of(const int32_t* __restrict__ cu, int32_t n_seq,
                                             int32_t m) {
    if (m < cu[0] || m >= cu[n_seq]) return -1;
    int32_t lo = 0, hi = n_seq;  // cu[lo] <= m < cu[hi]
    while (hi - lo > 1) {
        const int32_t mid = (lo + hi) >> 1;
        if (cu[mid] <= m) lo = mid;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ void dfly_sel_body(DflySel p) {
    const int32_t r = (int32_t)blockIdx.x;
    const int32_t c0 = (int32_t)(blockIdx.y * kDfCols + (int32_t)threadIdx.x * 2);
    if (r >= p.M) return;
    /* Warp-per-row-chunk: only lane 0 runs the cu binary search and row scalars; the rest
     * broadcast through __shfl_sync. Values are exactly the former per-thread recompute. All
     * scalars fit int32: nrec <= blocks_in and e = ps/ratio - g0 with ps an int32 position. */
    int32_t s = -1, g0 = 0, k = -1, ps = 0, nrec = 0, e = 0, n = 0, row = 0;
    if (threadIdx.x == 0) {
        s = df_seq_of(p.cu, p.n_seq, r);
        if (s >= 0) {
            const int32_t r0 = p.cu[s] < 0 ? 0 : p.cu[s];
            const int32_t anc = p.pos[r0];
            g0 = anc > 0 ? (anc - 1) / p.ratio : 0;
            k = p.src[s];
            bool ok = k >= 0 && k < p.R && anc >= 0;
            n = ok ? p.nsel[k] : 0;
            nrec = n > 0 ? n - 1 : g0;
            if (ok && n > 0 && nrec > p.blocks_in) ok = false;
            ps = p.pos[r];
            e = ps / p.ratio - g0;
            row = ok && ps >= anc && e >= 0 ? 1 : 0;
            if (row && (nrec + e + 1 > p.blocks || g0 + e >= p.pitch || (n <= 0 && nrec > p.pitch)))
                row = 0;
        }
    }
    const uint64_t mask = 0xffffffffull;
    s    = __shfl_sync(mask, s, 0);
    g0   = __shfl_sync(mask, g0, 0);
    k    = __shfl_sync(mask, k, 0);
    ps   = __shfl_sync(mask, ps, 0);
    nrec = __shfl_sync(mask, nrec, 0);
    e    = __shfl_sync(mask, e, 0);
    n    = __shfl_sync(mask, n, 0);
    row  = __shfl_sync(mask, row, 0);
    const int32_t c1 = c0 + 1;
    if (c0 < p.blocks) {
        int32_t v0 = -1, v1 = -1;
        if (row) {
            const bool in0 = c0 < nrec, in1 = c1 < nrec;
            const bool tail0 = !in0 && c0 <= nrec + e, tail1 = !in1 && c1 <= nrec + e;
            if (in0 && in1) {
                const int64_t off = n > 0 ? (int64_t)k * p.sp + c0 : (int64_t)s * p.bp + c0;
                const int32_t* srcp = n > 0 ? p.sel : p.bt;
                if ((((uintptr_t)(srcp + off) | (uintptr_t)(p.out + (int64_t)r * p.op + c0)) & 7u) == 0) {
                    const int2 pair = *reinterpret_cast<const int2*>(srcp + off);
                    *reinterpret_cast<int2*>(p.out + (int64_t)r * p.op + c0) = pair;
                } else {
                    v0 = srcp[off]; v1 = srcp[off + 1];
                    p.out[(int64_t)r * p.op + c0] = v0;
                    if (c1 < p.blocks) p.out[(int64_t)r * p.op + c1] = v1;
                }
            } else if (tail0 && tail1) {
                const int64_t off = (int64_t)s * p.bp + g0 + (c0 - nrec);
                if ((((uintptr_t)(p.bt + off) | (uintptr_t)(p.out + (int64_t)r * p.op + c0)) & 7u) == 0) {
                    *reinterpret_cast<int2*>(p.out + (int64_t)r * p.op + c0) =
                        *reinterpret_cast<const int2*>(p.bt + off);
                } else {
                    v0 = p.bt[off]; v1 = p.bt[off + 1];
                    p.out[(int64_t)r * p.op + c0] = v0;
                    if (c1 < p.blocks) p.out[(int64_t)r * p.op + c1] = v1;
                }
            } else {
                if (in0) v0 = n > 0 ? p.sel[(int64_t)k * p.sp + c0] : p.bt[(int64_t)s * p.bp + c0];
                else if (tail0) v0 = p.bt[(int64_t)s * p.bp + g0 + (c0 - nrec)];
                if (c1 < p.blocks) {
                    if (in1) v1 = n > 0 ? p.sel[(int64_t)k * p.sp + c1] : p.bt[(int64_t)s * p.bp + c1];
                    else if (tail1) v1 = p.bt[(int64_t)s * p.bp + g0 + (c1 - nrec)];
                    p.out[(int64_t)r * p.op + c1] = v1;
                }
                p.out[(int64_t)r * p.op + c0] = v0;
            }
        } else {
            p.out[(int64_t)r * p.op + c0] = -1;
            if (c1 < p.blocks) p.out[(int64_t)r * p.op + c1] = -1;
        }
    }
    if (c0 == 0) {
        p.len[r] = row ? (int32_t)(nrec * p.ratio + (ps - g0 * p.ratio) + 1) : 0;
        if (p.cnt) p.cnt[r] = row ? (int32_t)(nrec + e + 1) : 0;
    }
}

// CH `r4dchain`: the chained form (r4d_chain.h); the body's early return stays inside it.
template <class CH>
__global__ __launch_bounds__(kDfThreads) void dfly_sel_kernel(DflySel p) {
    if (CH::on) r4d_chain_wait();
    dfly_sel_body(p);
    if (CH::on) r4d_chain_done();
}

bool df_i32(const RadTensor* t) { return t && t->dtype == RAD_I32; }

// ---------------------------------------------------------------- q_split_rope

struct QSplitRope {
    const uint16_t* q;    // [M, H*(N+RO)]
    const int32_t* pos;   // [M] or [3, M]
    uint16_t* q_nope;     // [M, H*N]
    uint16_t* q_rope;     // [M, H*RO]
    int64_t qp, np, rp;   // row pitches
    uint32_t M, H, N, RO, plane;
    float theta, rscale;
    int mode, s0, s1, s2, n_sec;
    RadYarn yarn;
    RadLlama3 l3;
};

template <class CH>
__global__ __launch_bounds__(32) void q_split_rope_kernel(QSplitRope p) {
    if (CH::on) r4d_chain_wait();
    const uint32_t r = blockIdx.x;
    if (r < p.M) {
        const uint16_t* __restrict__ qr = p.q + (size_t)r * (size_t)p.qp;
        uint16_t* __restrict__ nn = p.q_nope + (size_t)r * (size_t)p.np;
        uint16_t* __restrict__ rr = p.q_rope + (size_t)r * (size_t)p.rp;
        const int sec[3] = { p.s0, p.s1, p.s2 };
        const uint32_t half = p.RO >> 1;
        // nope part: plain copy, uint4 (8 bf16) when both addresses allow it.
        for (uint32_t h = 0; h < p.H; ++h) {
            const uint16_t* src = qr + (size_t)h * (p.N + p.RO);
            uint16_t* dst = nn + (size_t)h * p.N;
            uint32_t i = threadIdx.x;
            if ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0) {
                for (; i + 7 < p.N; i += 32) {
                    *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(src + i);
                }
            }
            for (; i < p.N; i += 32) dst[i] = src[i];
        }
        // rope part: rope_turn per pair, (2i, 2i+1) layout, one sincosf per pair.
        for (uint32_t h = 0; h < p.H; ++h) {
            const uint16_t* src = qr + (size_t)h * (p.N + p.RO) + p.N;
            uint16_t* dst = rr + (size_t)h * p.RO;
            for (uint32_t i = threadIdx.x; i < half; i += 32) {
                float c, s;
                rope_turn(p.pos, r, i, (int)p.RO, half, p.theta, p.rscale, p.mode, sec,
                          p.n_sec, p.plane, p.yarn, p.l3, &c, &s);
                const uint32_t i0 = 2 * i, i1 = 2 * i + 1;
                const float x0 = bf16_to_f32(src[i0]), x1 = bf16_to_f32(src[i1]);
                dst[i0] = f32_to_bf16(x0 * c - x1 * s);
                dst[i1] = f32_to_bf16(x0 * s + x1 * c);
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

}  // namespace

extern "C" int r4d_rad_dfly_sel(const RadArgs* a, RadStream s) {
    enum { SEL = 0, NSEL, SRC, BT, POS, CU, OUT, LEN, CNT };
    const RadTensor *sel = r4d_opt(a, SEL), *nsel = r4d_opt(a, NSEL), *src = r4d_opt(a, SRC),
                    *bt = r4d_opt(a, BT), *pos = r4d_opt(a, POS), *cu = r4d_opt(a, CU),
                    *out = r4d_opt(a, OUT), *len = r4d_opt(a, LEN), *cnt = r4d_opt(a, CNT);
    if (!sel || !nsel || !src || !bt || !pos || !cu || !out || !len) return R4D_NO(RAD_E_INVAL);
    if (!df_i32(sel) || !df_i32(nsel) || !df_i32(src) || !df_i32(bt) || !df_i32(pos) ||
        !df_i32(cu) || !df_i32(out) || !df_i32(len) || (cnt && !df_i32(cnt)))
        return R4D_NO(RAD_E_DTYPE);
    const long long ratio = r4d_geti_or(a, "ratio", 0), blocks = r4d_geti_or(a, "blocks", 0),
                    blocks_in = r4d_geti_or(a, "blocks_in", 0);
    if (ratio <= 0 || blocks <= 0 || blocks_in <= 0 || ratio > INT32_MAX || blocks > INT32_MAX ||
        blocks_in > INT32_MAX)
        return R4D_NO(RAD_E_SHAPE);
    if (sel->rank != 2 || bt->rank != 2 || out->rank != 2) return R4D_NO(RAD_E_SHAPE);
    const long long M = out->shape[0], R = sel->shape[0], pitch = bt->shape[1];
    const long long n_seq = r4d_numel(cu) - 1;
    if (M <= 0 || R < 1 || n_seq <= 0 || pitch < 1 || M > INT32_MAX || R > INT32_MAX ||
        n_seq > INT32_MAX || pitch > INT32_MAX)
        return R4D_NO(RAD_E_SHAPE);
    if (out->shape[1] < blocks || sel->shape[1] < blocks_in) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(pos) < M || r4d_numel(len) < M || r4d_numel(src) < n_seq ||
        bt->shape[0] < n_seq || r4d_numel(nsel) < R || (cnt && r4d_numel(cnt) < M))
        return R4D_NO(RAD_E_SHAPE);
    if (sel->stride[1] != 1 || bt->stride[1] != 1 || out->stride[1] != 1 ||
        sel->stride[0] < sel->shape[1] || bt->stride[0] < bt->shape[1] ||
        out->stride[0] < out->shape[1] || !r4d_contig(nsel) ||
        !r4d_contig(src) || !r4d_contig(pos) || !r4d_contig(cu) || !r4d_contig(len) ||
        (cnt && !r4d_contig(cnt)))
        return R4D_NO(RAD_E_STRIDE);
    DflySel p{};
    p.sel = (const int32_t*)sel->data;
    p.nsel = (const int32_t*)nsel->data;
    p.src = (const int32_t*)src->data;
    p.bt = (const int32_t*)bt->data;
    p.pos = (const int32_t*)pos->data;
    p.cu = (const int32_t*)cu->data;
    p.out = (int32_t*)out->data;
    p.len = (int32_t*)len->data;
    p.cnt = cnt ? (int32_t*)cnt->data : nullptr;
    p.sp = sel->stride[0];
    p.bp = bt->stride[0];
    p.op = out->stride[0];
    p.M = (int32_t)M;
    p.R = (int32_t)R;
    p.n_seq = (int32_t)n_seq;
    p.pitch = (int32_t)pitch;
    p.blocks = (int32_t)blocks;
    p.blocks_in = (int32_t)blocks_in;
    p.ratio = (int32_t)ratio;
    const long long chunks64 = (blocks + kDfCols - 1) / kDfCols;
    if (chunks64 <= 0 || chunks64 > 65535LL) return R4D_NO(RAD_E_SHAPE);
    const uint32_t chunks = (uint32_t)chunks64;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && M <= 64 &&
                       (uint64_t)M * chunks * (kDfThreads / 32u) <= 384u;
    return chain
               ? R4D_EMIT(s, (dfly_sel_kernel<r4dchain>), dim3((uint32_t)M, chunks),
                          dim3(kDfThreads), 0, p)
               : R4D_EMIT(s, (dfly_sel_kernel<R4dUnchained>), dim3((uint32_t)M, chunks),
                          dim3(kDfThreads), 0, p);
}

extern "C" int r4d_rad_q_split_rope(const RadArgs* a, RadStream s) {
    enum { Q = 0, POS, Q_NOPE, Q_ROPE };
    const RadTensor *q = r4d_opt(a, Q), *pos = r4d_opt(a, POS), *qn = r4d_opt(a, Q_NOPE),
                    *qr = r4d_opt(a, Q_ROPE);
    if (!q || !pos || !qn || !qr) return R4D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || qn->dtype != RAD_BF16 || qr->dtype != RAD_BF16 ||
        (pos->dtype != RAD_I32 && pos->dtype != RAD_U32))
        return R4D_NO(RAD_E_DTYPE);
    const long long H = r4d_geti_or(a, "n_head", 0), N = r4d_geti_or(a, "nope_dim", 0),
                    RO = r4d_geti_or(a, "rotary_dim", 0);
    const double theta = r4d_getf(a, "theta", 0), rscale = r4d_getf(a, "scale", 1.0);
    if (H < 1 || N < 1 || RO < 2 || (RO & 1) || !std::isfinite(theta) || theta <= 0 ||
        !std::isfinite(rscale) || rscale <= 0 || H > 65535 || N > INT32_MAX || RO > INT32_MAX)
        return R4D_NO(RAD_E_SHAPE);
    if (q->rank != 2 || qn->rank != 2 || qr->rank != 2 || q->shape[0] < 1 ||
        q->shape[1] != H * (N + RO) || qn->shape[1] != H * N || qr->shape[1] != H * RO ||
        qn->shape[0] < q->shape[0] || qr->shape[0] < q->shape[0] || q->stride[1] != 1 ||
        qn->stride[1] != 1 || qr->stride[1] != 1 || q->stride[0] < H * (N + RO) ||
        qn->stride[0] < H * N || qr->stride[0] < H * RO)
        return R4D_NO(RAD_E_SHAPE);
    if (pos->rank != 1 && pos->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (pos->rank == 2 ? pos->stride[1] != 1 : pos->stride[0] != 1) return R4D_NO(RAD_E_STRIDE);
    const long long Mp = pos->rank == 2 ? pos->shape[1] : r4d_numel(pos);
    if (Mp < q->shape[0]) return R4D_NO(RAD_E_SHAPE);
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
    uint32_t plane = 0;
    if (pos->rank == 2) {
        if (mode != 3 || n_sec != 3 || pos->shape[0] < 3) return R4D_NO(RAD_E_SHAPE);
        plane = (uint32_t)(pos->stride[0] >= pos->shape[1] ? pos->stride[0] : pos->shape[1]);
    }
    const RadYarn yarn = rad_yarn_args(a);
    const RadLlama3 l3 = rad_llama3_args(a);
    if (!rad_yarn_valid(yarn) || !rad_llama3_valid(l3)) return R4D_NO(RAD_E_INVAL);
    if (yarn.factor != 0.0f && rscale != 1.0f) return R4D_NO(RAD_E_UNSUPPORTED);
    if (l3.factor != 0.0f && (pos->rank == 2 || yarn.factor != 0.0f))
        return R4D_NO(RAD_E_UNSUPPORTED);
    QSplitRope p{};
    p.q = (const uint16_t*)q->data;
    p.pos = (const int32_t*)pos->data;
    p.q_nope = (uint16_t*)qn->data;
    p.q_rope = (uint16_t*)qr->data;
    p.qp = q->stride[0];
    p.np = qn->stride[0];
    p.rp = qr->stride[0];
    p.M = (uint32_t)q->shape[0];
    p.H = (uint32_t)H;
    p.N = (uint32_t)N;
    p.RO = (uint32_t)RO;
    p.plane = plane;
    p.theta = (float)theta;
    p.rscale = (float)rscale;
    p.mode = mode;
    p.s0 = sec[0];
    p.s1 = sec[1];
    p.s2 = sec[2];
    p.n_sec = n_sec;
    p.yarn = yarn;
    p.l3 = l3;
    return r4d_geti_or(a, "chain", 0) != 0
               ? R4D_EMIT(s, (q_split_rope_kernel<r4dchain>), dim3(p.M), dim3(32), 0, p)
               : R4D_EMIT(s, (q_split_rope_kernel<R4dUnchained>), dim3(p.M), dim3(32), 0, p);
}