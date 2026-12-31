/* xprefetch.hip -- the expert prefetch's kernels. See xprefetch.h. */
#include <hip/hip_runtime.h>
#include <math.h>

#include "xprefetch.h"

namespace {

__device__ __forceinline__ float xp_bf(uint32_t x) { return __uint_as_float(x << 16); }

/* logits[r, e] = h[r, :] . w[e, :], bf16 in, fp32 accumulation. A block takes 16 experts, two per
 * 32-lane group. Weight loads are issued per LDS chunk (kLgJ 16-byte loads per expert at a time,
 * held in registers) so the kernel waits on memory once per chunk; rows are staged in LDS in as
 * few 40 KiB chunks as fit (16 rows of 2560 need two). Requires n_embd % 256 == 0 and
 * n_embd <= rad::kXpMaxEmbd (the launcher checks); J = n_embd / 256 is looped over in chunks, so
 * widths above 4096 (5632, 6656, 8192) are not truncated to the first kLgJ slices. The grid is
 * wide on purpose: the router input is read in place and overwritten once the block's GEMMs
 * finish, so a narrower grid waiting for CUs reads it too late. */
constexpr uint32_t kLgE = 16, kLgRowTile = 16, kLgLds = 16u << 10;
/* On gfx9-4-generic LLVM does not unroll the row loop inside the unrolled K loop and warns per
 * copy; other targets unroll it. Silenced for this kernel only. */
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
__global__ __launch_bounds__(256, 2) void xp_logits(const uint16_t* __restrict__ h,
                                                 const uint16_t* __restrict__ w, float* __restrict__ lg,
                                                 uint32_t rows, uint32_t n_embd, uint32_t ne) {
    __shared__ uint4 s_h[kLgLds / 16];
    const uint32_t lane = threadIdx.x % 32u, grp = threadIdx.x / 32u;
    const uint32_t n_rt = (rows + kLgRowTile - 1u) / kLgRowTile;
    const uint32_t rt = blockIdx.x % n_rt, e_blk = blockIdx.x / n_rt;
    const uint32_t r0 = rt * kLgRowTile;
    const uint32_t tile_rows = min(kLgRowTile, rows - r0);
    if (tile_rows == 0) return;
    const uint32_t e0 = e_blk * kLgE + grp * 2u;
    const uint32_t J = n_embd / 256u;
    float acc[2][kLgRowTile];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (uint32_t r = 0; r < kLgRowTile; ++r) acc[a][r] = 0.f;
    /* A chunk is a whole number of 32-unit columns (one j) for every row of the tile. */
    const uint32_t jc = max(1u, min(J, (kLgLds / 16u) / (tile_rows * 32u)));
    for (uint32_t j0 = 0; j0 < J; j0 += jc) {
        const uint32_t j1 = min(J, j0 + jc), w32 = (j1 - j0) * 32u;
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < tile_rows * w32; i += blockDim.x) {
            const uint32_t r = i / w32, c = i % w32;
            s_h[r * w32 + c] = ((const uint4*)(h + (size_t)(r0 + r) * n_embd))[j0 * 32u + c];
        }
        __syncthreads();
        for (uint32_t j = j0; j < j1; ++j) {
            uint4 wv[2];
#pragma unroll
            for (int a = 0; a < 2; ++a)
                wv[a] = (j < J && e0 + (uint32_t)a < ne)
                            ? ((const uint4*)(w + (size_t)(e0 + (uint32_t)a) * n_embd))[j * 32u + lane]
                            : make_uint4(0u, 0u, 0u, 0u);
            float wf[2][8];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const uint32_t x[4] = { wv[a].x, wv[a].y, wv[a].z, wv[a].w };
#pragma unroll
                for (int tt = 0; tt < 4; ++tt) { wf[a][2 * tt] = xp_bf(x[tt] & 0xffffu); wf[a][2 * tt + 1] = xp_bf(x[tt] >> 16); }
            }
#pragma unroll
            for (uint32_t r = 0; r < kLgRowTile; ++r) {
                if (r >= tile_rows) break;
                const uint4 hv = s_h[r * w32 + (j - j0) * 32u + lane];
                const uint32_t y[4] = { hv.x, hv.y, hv.z, hv.w };
                float hf[8];
#pragma unroll
                for (int tt = 0; tt < 4; ++tt) { hf[2 * tt] = xp_bf(y[tt] & 0xffffu); hf[2 * tt + 1] = xp_bf(y[tt] >> 16); }
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    float d = 0.f;
#pragma unroll
                    for (int tt = 0; tt < 8; ++tt) d += wf[a][tt] * hf[tt];
                    acc[a][r] += d;
                }
            }
        }
    }
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const uint32_t e = e0 + (uint32_t)a;
        for (uint32_t r = 0; r < kLgRowTile; ++r) {
            if (r >= tile_rows) break;
            float v = acc[a][r];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
            if (lane == 0 && e < ne) lg[(size_t)(r0 + r) * ne + e] = v;
        }
    }
}
#pragma clang diagnostic pop

/* logits[r, e] = h[r, :] . w[e, :] for an f32 router (a sigmoid router not stored in bf16): one
 * 32-lane group an expert, eight experts a block, the weight row read once as float4 and every row
 * of h (bf16, at most kXpMaxRows, cached) against it. */
__global__ __launch_bounds__(256, 2) void xp_logits_f32(const uint16_t* __restrict__ h,
                                                     const float* __restrict__ w, float* __restrict__ lg,
                                                     uint32_t rows, uint32_t n_embd, uint32_t ne) {
    const uint32_t n_rt = (rows + kLgRowTile - 1u) / kLgRowTile;
    const uint32_t rt = blockIdx.x % n_rt, e_blk = blockIdx.x / n_rt;
    const uint32_t r0 = rt * kLgRowTile;
    const uint32_t tile_rows = min(kLgRowTile, rows - r0);
    if (tile_rows == 0) return;
    const uint32_t lane = threadIdx.x % 32u, e = e_blk * 8u + threadIdx.x / 32u;
    if (e >= ne) return;
    float acc[kLgRowTile];
#pragma unroll
    for (uint32_t r = 0; r < kLgRowTile; ++r) acc[r] = 0.f;
    const float4* wr = (const float4*)(w + (size_t)e * n_embd);
    for (uint32_t i = lane; i < n_embd / 4u; i += 32u) {
        const float4 wv = wr[i];
        for (uint32_t r = 0; r < tile_rows; ++r) {
            const uint2 hv = ((const uint2*)(h + (size_t)(r0 + r) * n_embd))[i];
            acc[r] += wv.x * xp_bf(hv.x & 0xffffu) + wv.y * xp_bf(hv.x >> 16) +
                      wv.z * xp_bf(hv.y & 0xffffu) + wv.w * xp_bf(hv.y >> 16);
        }
    }
    for (uint32_t r = 0; r < tile_rows; ++r) {
        float v = acc[r];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
        if (lane == 0) lg[(size_t)(r0 + r) * ne + e] = v;
    }
}

/* One block. Counts whether the group's previous records landed and were routed, takes each row's
 * top-k with softmax probabilities, keeps distinct experts whose entries sit in one pinned pool slot
 * (xp_unit_slot), scores each by its highest probability (x1.5 if the previous pass routed it at
 * this layer), and writes the kXpSlots best as jobs, then the mailbox number. xp_step has already
 * restored the previous records' entries. */
constexpr float kXpPrevBoost = 0.5f;
__global__ __launch_bounds__(256) void xp_plan(const float* __restrict__ lg, uint32_t rows, uint32_t ne,
                                               uint32_t k, void** const* __restrict__ map,
                                               const int32_t* __restrict__ place,
                                               const int32_t* __restrict__ cnt, rad::XpPools pools,
                                               uint64_t ring, uint64_t rs, rad::XpRec* rec, int32_t* nrec,
                                               rad::XpBox* box, uint32_t seq, rad::XpStats* stats,
                                               int sig, const float* __restrict__ bias,
                                               uint32_t max_slots, uint32_t flags) {
    constexpr int NC = rad::kXpMaxRows * rad::kXpMaxK;
    __shared__ int      s_e[NC];
    __shared__ float    s_pr[NC];
    __shared__ int      s_pool[NC];
    __shared__ uint64_t s_p[NC];       /* the start of the candidate's pool slot */
    __shared__ float    s_sc[NC];      /* the candidate's score, or -1 */
    __shared__ uint32_t s_mult[NC];    /* multiplicity of the expert across the batch rows */
    __shared__ int      s_sel[rad::kXpMaxSlots];
    __shared__ int      s_n;
    const uint32_t tid = threadIdx.x, lane = tid % warpSize, wave = tid / warpSize;
    const uint32_t nw = blockDim.x / warpSize;

    if (tid == 0) {
        const int nr = *nrec;
        for (int t = 0; t < nr; ++t) {
            const rad::XpRec& rc = rec[t];
            atomicAdd(&stats->copied, 1u);
            if (!rc.landed) continue;
            atomicAdd(&stats->landed, 1u);
            if (rc.cnt && rc.place >= 0 && rc.cnt[rc.place] > 0) atomicAdd(&stats->routed, 1u);
        }
    }

    /* Rank-major order: o = j * rows + r, every row's first choice before any second one. */
    for (uint32_t r = wave; r < rows; r += nw) {
        float v[16];
        float m = -INFINITY;
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t e = lane + i * warpSize;
            v[i] = e < ne ? lg[(size_t)r * ne + e] : -INFINITY;
            /* A sigmoid router selects by sigmoid + its correction bias (the bias for selection only). */
            if (e < ne) {
                /* kXpSigScore: sigmoid, then the correction bias. kXpSigLogit: the bias is added
                 * to the raw logit for ranking (before any sigmoid), matching router_scored_topk's
                 * sigmoid_logit; the unbiased sigmoid(raw logit) is recovered below. */
                if (sig == rad::kXpSigScore) v[i] = 1.f / (1.f + __expf(-v[i])) + (bias ? bias[e] : 0.f);
                else if (sig == rad::kXpSigLogit) v[i] += bias ? bias[e] : 0.f;
                else if (sig == rad::kXpSigSqrtSoftplus)
                    v[i] = sqrtf(v[i] > 20.f ? v[i] : log1pf(__expf(v[i]))) + (bias ? bias[e] : 0.f);
            }
            m = fmaxf(m, v[i]);
        }
        for (int o = warpSize / 2; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
        float sum = 0.f;
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i) sum += v[i] > -INFINITY ? __expf(v[i] - m) : 0.f;
        for (int o = warpSize / 2; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
        for (uint32_t j = 0; j < k; ++j) {
            float bv = -INFINITY;
            int bi = -1;
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (v[i] > bv) { bv = v[i]; bi = i; }
            const int be = bi >= 0 ? (int)(lane + (uint32_t)bi * warpSize) : 0x7fffffff;
            float rv = bv;
            int re = be;
            for (int o = warpSize / 2; o > 0; o >>= 1) {
                const float ov = __shfl_xor(rv, o);
                const int oe = __shfl_xor(re, o);
                if (ov > rv || (ov == rv && oe < re)) { rv = ov; re = oe; }
            }
            if (lane == 0) {
                s_e[j * rows + r] = re;
                if (sig == rad::kXpSigScore || sig == rad::kXpSigSqrtSoftplus)
                    /* rv is score + bias; the score alone (sigmoid / sqrtsoftplus). */
                    s_pr[j * rows + r] = rv - (bias && re < (int)ne ? bias[re] : 0.f);
                else if (sig == rad::kXpSigLogit)
                    /* rv is raw logit + bias; the score is sigmoid(raw logit), bias excluded. */
                    s_pr[j * rows + r] =
                        1.f / (1.f + __expf(-(rv - (bias && re < (int)ne ? bias[re] : 0.f))));
                else
                    s_pr[j * rows + r] = __expf(rv - m) / sum;
            }
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (i == bi && re == be) v[i] = -INFINITY;
        }
    }
    __syncthreads();

    const uint32_t nc = rows * k;
    for (uint32_t o = tid; o < nc; o += blockDim.x) {
        const int e = s_e[o];
        s_pool[o] = -1;
        s_p[o] = 0;
        if (e >= 0 && (uint32_t)e < ne) {
            /* The unit's entries must sit in one pool slot: the mover patches tables one at a
             * time, so skip a unit caught between two of its patches. */
            uint64_t base = 0;
            s_pool[o] = rad::xp_unit_slot(map + (size_t)e * rad::kXpEnts, pools, &base);
            s_p[o] = base;
        }
    }
    __syncthreads();
    /* The first occurrence of an expert carries its highest probability and row multiplicity; the rest drop out. */
    for (uint32_t o = tid; o < nc; o += blockDim.x) {
        const int e = s_e[o];
        float best = s_pr[o];
        uint32_t mult = 0u;
        bool first = true;
        for (uint32_t u = 0; u < nc; ++u)
            if (s_e[u] == e) {
                if (u < o) first = false;
                best = fmaxf(best, s_pr[u]);
                ++mult;
            }
        /* The counts row holds the previous pass until this layer's router runs. */
        if (first && cnt && place && e >= 0 && (uint32_t)e < ne) {
            const int pl = place[e];
            if (pl >= 0 && cnt[pl] > 0) best *= 1.f + kXpPrevBoost;
        }
        s_mult[o] = mult;
        s_sc[o] = (first && s_pool[o] >= 0) ? best : -1.f;
    }
    if (tid == 0) s_n = 0;
    __syncthreads();
    const uint32_t lim = max_slots > (uint32_t)rad::kXpMaxSlots ? (uint32_t)rad::kXpMaxSlots : max_slots;
    const bool sort_mult = (flags & rad::kXpPlanSortMult) != 0u;
    for (uint32_t o = tid; o < nc; o += blockDim.x) {
        const float sc = s_sc[o];
        if (sc < 0.f) continue;
        const uint32_t mo = s_mult[o];
        const uint64_t sto = pools.stride[s_pool[o]];
        uint32_t rank = 0;
        for (uint32_t u = 0; u < nc; ++u) {
            const float su = s_sc[u];
            if (su < 0.f) continue;
            bool better;
            if (sort_mult) {
                const uint32_t mu = s_mult[u];
                const uint64_t stu = pools.stride[s_pool[u]];
                better = (mu > mo) ||
                         (mu == mo && (stu > sto ||
                          (stu == sto && (su > sc || (su == sc && u < o)))));
            } else {
                better = (su > sc || (su == sc && u < o));
            }
            if (better) ++rank;
        }
        if (rank < lim) { s_sel[rank] = (int)o; atomicAdd(&s_n, 1); }
    }
    __syncthreads();
    const int n = s_n;
    for (int t = (int)tid; t < n * rad::kXpEnts; t += (int)blockDim.x) {
        const int j = t / rad::kXpEnts, q = t % rad::kXpEnts, o = s_sel[j], e = s_e[o], pi = s_pool[o];
        const uint64_t st = pools.stride[pi], base = s_p[o];
        const uint64_t dst = ring + (uint64_t)j * rs;
        if (q == 0) {
            /* System-scope stores write through to host memory, so the tag needs only their
             * completion, not a full L2 writeback (which would flush the compute stream's dirty
             * lines every layer). */
            __hip_atomic_store(&box->jobs[j].src, base, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&box->jobs[j].dst, dst, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&box->jobs[j].bytes, st, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            rec[j].cnt = cnt;
            rec[j].place = place ? place[e] : -1;
            rec[j].landed = 0;
        }
        /* Only an entry that names the slot is redirected; another table's entry of the same weight
         * that names something else (its op not issued since a move, or ever) is left as it is. */
        void** ent = map[(size_t)e * rad::kXpEnts + q];
        const uint64_t old = ent ? (uint64_t)*(void* volatile*)ent : 0;
        const bool in = ent && rad::xp_in_slot(old, base, st);
        rec[j].ent[q] = in ? ent : nullptr;
        if (in) {
            rec[j].oldv[q] = (void*)old;
            rec[j].newv[q] = (void*)(dst + (old - base));
        }
        /* Tag after the job's stores complete, so a visible tag implies a complete job. */
        if (q == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __hip_atomic_store(&box->jobs[j].tag, (uint64_t)seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
    __syncthreads();
    if (tid == 0) {
        *nrec = n;
        __hip_atomic_store(&box->n, n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        atomicAdd(&stats->planned, (unsigned)n);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __hip_atomic_store((uint32_t*)&box->seq, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

/* Compute stream, before a layer's routed GEMMs. Restores the previous layer's patches (its GEMMs
 * are earlier in the stream), then points this layer's units at the ring, only where an entry still
 * holds what the plan read (a later heat-engine move wins) and only if `done` holds the request
 * number, which the DMA list writes after its copies. Marks the units it redirects as landed. */
__global__ __launch_bounds__(256) void xp_step(const rad::XpRec* __restrict__ rrec, const int32_t* __restrict__ rn,
                                               rad::XpRec* __restrict__ prec, const int32_t* __restrict__ pn,
                                               const uint32_t* done, uint32_t seq) {
    static_assert(rad::kXpMaxSlots * rad::kXpEnts <= 256, "one thread an entry of a group's records");
    const int t = (int)threadIdx.x;
    if (rrec && t < *rn * rad::kXpEnts) {
        const rad::XpRec& r = rrec[t / rad::kXpEnts];
        const int q = t % rad::kXpEnts;
        if (r.ent[q])
            atomicCAS((unsigned long long*)r.ent[q], (unsigned long long)r.newv[q], (unsigned long long)r.oldv[q]);
    }
    if (!prec) return;
    __shared__ int s_ready;
    if (t == 0)
        s_ready = (__hip_atomic_load((uint32_t*)done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == seq);
    __syncthreads();
    if (!s_ready) return;
    /* Acquire agent caches and invalidate K$ so *pn and prec[] written on the prefetch stream
     * after this packet launched are not served from stale vL0/sL1 lines. */
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#if defined(__GFX12__)
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#elif defined(__GFX10__) || defined(__GFX11__)
    asm volatile("s_gl1_inv\n\ts_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
#else
    asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
#endif
    if (t >= *pn * rad::kXpEnts) return;
    rad::XpRec& r = prec[t / rad::kXpEnts];
    const int q = t % rad::kXpEnts;
    if (q == 0) r.landed = 1;
    if (r.ent[q])
        atomicCAS((unsigned long long*)r.ent[q], (unsigned long long)r.oldv[q], (unsigned long long)r.newv[q]);
}

}  // namespace

extern "C" int rad_xp_logits_launch(const uint16_t* h, const uint16_t* w, float* logits, uint32_t rows,
                                    uint32_t n_embd, uint32_t ne, void* stream) {
    if (rows == 0 || rows > (uint32_t)rad::kXpMaxRows || n_embd % 256u ||
        n_embd > (uint32_t)rad::kXpMaxEmbd) return -1;
    hipLaunchKernelGGL(xp_logits, dim3(((ne + kLgE - 1) / kLgE) * ((rows + kLgRowTile - 1) / kLgRowTile)), dim3(256), 0, (hipStream_t)stream, h, w,
                       logits, rows, n_embd, ne);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_xp_logits_f32_launch(const uint16_t* h, const float* w, float* logits, uint32_t rows,
                                        uint32_t n_embd, uint32_t ne, void* stream) {
    if (rows == 0 || rows > (uint32_t)rad::kXpMaxRows || n_embd % 4u ||
        n_embd > (uint32_t)rad::kXpMaxEmbd) return -1;
    hipLaunchKernelGGL(xp_logits_f32, dim3(((ne + 7u) / 8u) * ((rows + kLgRowTile - 1u) / kLgRowTile)), dim3(256), 0, (hipStream_t)stream, h, w, logits,
                       rows, n_embd, ne);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_xp_plan_launch(const float* logits, uint32_t rows, uint32_t ne, uint32_t k,
                                  void** const* map, const int32_t* place, const int32_t* cnt,
                                  rad::XpPools pools, uint64_t ring, uint64_t ring_stride, rad::XpRec* rec,
                                  int32_t* nrec, rad::XpBox* box, uint32_t seq, rad::XpStats* stats,
                                  int sig, const float* bias, uint32_t max_slots, uint32_t flags,
                                  void* stream) {
    if (k == 0 || k > (uint32_t)rad::kXpMaxK || ne > (uint32_t)rad::kXpMaxNe || sig < rad::kXpSigSoftmax ||
        sig > rad::kXpSigSqrtSoftplus || max_slots == 0 || max_slots > (uint32_t)rad::kXpMaxSlots) return -1;
    hipLaunchKernelGGL(xp_plan, dim3(1), dim3(256), 0, (hipStream_t)stream, logits, rows, ne, k, map, place,
                       cnt, pools, ring, ring_stride, rec, nrec, box, seq, stats, sig, bias, max_slots,
                       flags);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int rad_xp_step_launch(const rad::XpRec* rrec, const int32_t* rn, rad::XpRec* prec,
                                  const int32_t* pn, const uint32_t* done, uint32_t seq, void* stream) {
    hipLaunchKernelGGL(xp_step, dim3(1), dim3(256), 0, (hipStream_t)stream, rrec, rn, prec, pn, done, seq);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
