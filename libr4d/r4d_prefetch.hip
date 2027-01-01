// r4d_prefetch.hip - r4d_rad_prefetch: read a weight's leading bytes into the on-die cache.
//
// A decode step at a few rows streams each weight once from memory, and the all-reduce between two
// GEMMs leaves memory idle for its whole round trip: ~20 us at a DFlash2 verify's 8 rows on 4x
// R9700. A read issued on the second lane in that window puts the next GEMM's first bytes in the
// 64 MB Infinity Cache, and the GEMM then streams them from there. On four cards (a microbenchmark
// of the 8-row two-shot and a GEMM-like stream of a cold 29 MB weight) 16 MB read beside the
// all-reduce took a layer from 84.0 us to 70.1; the same read on the same stream gained nothing.
//
// It writes nothing at all. Each lane folds its loads into one word and hands it to an empty
// `asm volatile`, which the compiler can neither drop nor see into, so the loads stay.
//
// Nothing here reaches HIP's runtime: no allocation at launch and no `__device__` word, which HIP's
// runtime registers and places itself (the engine records only fat binaries and functions). Such a
// word cost ~8% of a DFlash2 step on 4x R9700, for a reason not pinned down.
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_emit.h"
#include "r4d_iqr.h"
#include <cstdint>

namespace {

__global__ __launch_bounds__(256) void prefetch_kernel(const int4* __restrict__ p, size_t n16) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t nt  = (size_t)gridDim.x * blockDim.x;
    unsigned acc = 0;
    for (size_t i = tid; i < n16; i += nt) {
        const int4 v = p[i];
        acc ^= (unsigned)(v.x ^ v.y ^ v.z ^ v.w);
    }
    asm volatile("" ::"v"(acc));
}

/* The chained form (RadKernelChainFn): it waits for the kernels before it on its queue, as every
 * chained form does, but adds its blocks to the counter at once, before reading: nothing after it
 * reads anything it writes, so the next kernel need not wait for its reads. Issued on lane 0
 * between a GEMM and the collective after it (where launches chain), it starts reading as the
 * GEMM's last block ends, with no event between the queues and no barrier bit on the GEMM. */
__global__ __launch_bounds__(256) void r4dchain_prefetch(const int4* __restrict__ p, size_t n16) {
    r4d_chain_wait_vec();
    r4d_chain_done();
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t nt  = (size_t)gridDim.x * blockDim.x;
    unsigned acc = 0;
    for (size_t i = tid; i < n16; i += nt) {
        const int4 v = p[i];
        acc ^= (unsigned)(v.x ^ v.y ^ v.z ^ v.w);
    }
    asm volatile("" ::"v"(acc));
}

/* Routed-aware form (one block per expert): read the leading `n16` int4s of every expert the
 * scatter routed at least one sorted row to, skipping the rest at no cost. `wtab` is the device
 * pointer array a RAD_WTAB operand carries and `eoff` the scatter's per-expert row offsets, so
 * `eoff[e+1] > eoff[e]` is exactly "expert e was routed this pass" -- deduplicated for free when
 * top_k hits one expert many times. Issued after gate_up and before the down GEMM, it warms only
 * the down weights that will actually be streamed. Writes nothing, like the single-weight form.
 * The chained form waits with the full r4d_chain_wait() (not _vec): eoff and the wtab entry are
 * uniform scalar loads, which the vector-only wait leaves in the scalar data cache. */
__device__ __forceinline__ int prefetch_routed_idx(int e, int ne, int ncls) {
    if (ncls == 2) return (e & 1) * ((ne + 1) >> 1) + (e >> 1);
    if (ncls == 4) {
        const int q = e & 3;
        const int b0 = (ne + 3) >> 2;
        const int b1 = (ne + 2) >> 2;
        const int b2 = (ne + 1) >> 2;
        const int base = q == 0 ? 0 : q == 1 ? b0 : q == 2 ? (b0 + b1) : (b0 + b1 + b2);
        return base + (e >> 2);
    }
    return e;
}

__global__ __launch_bounds__(256) void r4dchain_prefetch_routed(const void* const* __restrict__ wtab,
                                                                const int* __restrict__ eoff,
                                                                int ne, size_t n16, int ncls) {
    r4d_chain_wait();
    r4d_chain_done();
    const int e = (int)blockIdx.x;
    if (e >= ne || eoff[e + 1] <= eoff[e]) return;
    /* Class-major tables lay out experts grouped by e % ncls (ncls == 1, 2, or 4). */
    const int idx = prefetch_routed_idx(e, ne, ncls);
    const int4* p = (const int4*)wtab[idx];
    if (!p || (((uintptr_t)p) & 15u)) return;
    unsigned acc = 0;
    for (size_t i = threadIdx.x; i < n16; i += blockDim.x) {
        const int4 v = p[i];
        acc ^= (unsigned)(v.x ^ v.y ^ v.z ^ v.w);
    }
    asm volatile("" ::"v"(acc));
}

/* The plain (unchained) routed form: stream order already sequences it after the scatter. */
__global__ __launch_bounds__(256) void prefetch_routed(const void* const* __restrict__ wtab,
                                                       const int* __restrict__ eoff,
                                                       int ne, size_t n16, int ncls) {
    const int e = (int)blockIdx.x;
    if (e >= ne || eoff[e + 1] <= eoff[e]) return;
    const int idx = prefetch_routed_idx(e, ne, ncls);
    const int4* p = (const int4*)wtab[idx];
    if (!p || (((uintptr_t)p) & 15u)) return;
    unsigned acc = 0;
    for (size_t i = threadIdx.x; i < n16; i += blockDim.x) {
        const int4 v = p[i];
        acc ^= (unsigned)(v.x ^ v.y ^ v.z ^ v.w);
    }
    asm volatile("" ::"v"(acc));
}

}  // namespace

extern "C" int r4d_rad_layout_any(const RadParam*, int, int, const RadEncoding*, const int*,
                                  const RadTensor*, int, RadLayout*) {
    return RAD_LAYOUT_ANY;
}

extern "C" int r4d_rad_prefetch_routed(const RadArgs* a, RadStream stream) {
    {
        /* Routed form: operand 0 is a RAD_WTAB device pointer array (shape[0] = expert count,
         * shape[1..] one expert's extent), operand 1 is the scatter's eoff. The leading-byte
         * budget is the declared `bytes`; never read past one expert's stored bytes. */
        static const bool s_on = []() {
            const char* e = std::getenv("RADIANCE_ROUTED_PREFETCH");
            return !e || std::strcmp(e, "0") != 0;
        }();
        if (!s_on) return RAD_OK;
        const RadTensor* tab = r4d_opt(a, 0);
        const RadTensor* eo  = r4d_opt(a, 1);
        if (!tab || !tab->data || !eo || !eo->data) return R4D_NO(RAD_E_INVAL);
        const long long ne = tab->rank >= 1 ? r4d_dim(tab, 0) : 0;
        if (ne <= 0) return RAD_OK;
        long long bytes = r4d_geti_or(a, "bytes", 0);
        if (bytes <= 0) return RAD_OK;
        /* Explicit multi-width lower bound: when a table holds variable-width experts (e.g.
         * Route 1 pruned cohorts), tab->shape[1..] reflects entry 0 only, so callers pass
         * `min_bytes` (provable stored bytes of the narrowest expert) to guarantee no over-read. */
        const long long min_bytes = r4d_geti_or(a, "min_bytes", 0);
        if (min_bytes > 0 && bytes > min_bytes) bytes = min_bytes;
        /* One expert's stored bytes, from the table's per-entry shape (shape[1..], the
         * declared logical extent; RadTensor carries no nbytes and WeightInfo::stored_bytes
         * never reaches the kernel entry). rad_dtype_bits() is 0 for plugin-private stored
         * dtypes (IQR-V4 words 0x40000000|w, GGML/MXFP4 layouts -- all >= RAD_DT_PLUGIN_BASE),
         * so use a provable lower bound instead of a fixed 16 KiB cap: every packed format
         * stores at least 1 bit per logical element (the DS41 forms store >= 2 bits/elem of
         * codes plus scale planes), hence n/8 bytes is always inside the buffer. For core
         * dtypes the code plane alone (n*bits/8) is likewise a lower bound on the stored
         * bytes, since scale/aux planes live in separate weights or follow the codes. */
        if (tab->rank == 3 && (r4d_iqr::is_scale_dtype(tab->dtype) ||
                               r4d_iqr::is_weight_dtype(tab->dtype))) {
            const r4d_iqr::Form fm = r4d_iqr::form(tab->dtype & r4d_iqr::kWordMask);
            const int64_t N = r4d_dim(tab, 1);
            const int64_t K = r4d_iqr::is_scale_dtype(tab->dtype) ? r4d_dim(tab, 2) * 128
                                                                  : r4d_dim(tab, 2);
            const long long have = r4d_iqr::is_scale_dtype(tab->dtype)
                                       ? (long long)r4d_iqr::scale_bytes(fm, N, K)
                                       : (long long)r4d_iqr::weight_bytes(fm, N, K);
            if (have > 0 && bytes > have) bytes = have;
        } else if (tab->rank >= 2) {
            long long n = 1;
            for (uint32_t i = 1; i < tab->rank; ++i) n *= r4d_dim(tab, i);
            const int bits = rad_dtype_bits(tab->dtype);
            const long long have = n * (bits > 0 ? bits : 1) / 8;
            if (have > 0 && bytes > have) bytes = have;
        } else if (bytes > 16 * 1024) {
            bytes = 16 * 1024;
        }
        if (bytes < 16) return RAD_OK;
        if ((uintptr_t)tab->data % 16 || (uintptr_t)eo->data % 4) return R4D_NO(RAD_E_ALIGN);
        const int ncls = (int)r4d_geti_or(a, "ncls", 1);
        if (ncls != 1 && ncls != 2 && ncls != 4) return R4D_NO(RAD_E_INVAL);
        const bool ch = r4d_geti_or(a, "chain", 0) != 0;
        /* One block per expert; unrouted experts return immediately. */
        return R4D_EMIT(stream, (ch ? r4dchain_prefetch_routed : prefetch_routed),
                        dim3((unsigned)ne), dim3(256), 0,
                        (const void* const*)tab->data, (const int*)eo->data, (int)ne,
                        (size_t)(bytes / 16), ncls);
    }
}

extern "C" int r4d_rad_prefetch(const RadArgs* a, RadStream stream) {
    const RadTensor* w = r4d_opt(a, 0);
    if (!w || !w->data) return R4D_NO(RAD_E_INVAL);
    long long bytes = r4d_geti_or(a, "bytes", 0);
    if (bytes <= 0) return RAD_OK;
    // Never past what the tensor says it holds, where its dtype says how wide an element is.
    const int bits = rad_dtype_bits(w->dtype);
    if (bits > 0) {
        long long n = 1;
        for (uint32_t i = 0; i < w->rank; ++i) n *= w->shape[i];
        const long long have = n * bits / 8;
        if (have > 0 && bytes > have) bytes = have;
    }
    if ((uintptr_t)w->data % 16) return R4D_NO(RAD_E_ALIGN);
    int nb = r4d_cfg_prefetch_nb(a);
    if (nb < 1) nb = 64;
    /* The architecture's own count (`blocks`): the read shares the card with the kernels it runs
     * beside, whose loads queue behind its own and whose launches wait for the wave slots it
     * holds, so the best count follows what those kernels are. Qwen3.8-Flash-Next's delta-net
     * update, a latency-bound kernel of a few loads a block, loses more to 64 blocks of reads in
     * flight than the projection behind it gains (ms a step at 16 / 24 / 32 / 48 / 64 / 128 / 256
     * blocks, against 64: +0.77% / +0.14% / -0.31% / -0.24% / 0 / +2.0% / +7.4%). */
    {
        const long long blocks = r4d_geti_or(a, "blocks", 0);
        if (blocks > 0 && blocks <= 1024) nb = (int)blocks;
    }
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    return R4D_EMIT(stream, (ch ? r4dchain_prefetch : prefetch_kernel), dim3((unsigned)nb), dim3(256), 0,
                    (const int4*)w->data, (size_t)(bytes / 16));
}
