/* wtab.h -- writing entries of a device weight table in stream order.
 *
 * A routed layer's weight table is a device array of expert pointers; the mover changes a few
 * entries on most steps. The new values travel in the kernel arguments, which the backend copies
 * at enqueue. A copy from a host array would read it when the card reaches the copy, and since the
 * host runs ahead, it could then hold the next step's pointers, including one whose transfer this
 * step is not ordered behind.
 */
#pragma once
#include <cstdint>

#include "rad_device.h"

namespace rad {

/* One dispatch's worth of writes: dst[i] = val[i] for i < n. Sized so the argument block stays
 * inside the backend's per-dispatch argument slot with the implicit arguments beside it (648 of
 * the AQL backend's 768 bytes), and within the kernel's one 64-thread workgroup. A staged prefill
 * chunk patches every routed GEMM's tables, four to eight tables an op (Ctx::wtab_flush gathers
 * them): at 24 writes a Flash-Next chunk at two ranks took two dispatches a GEMM where 40 take
 * one.
 *
 * 40 is an ABI ceiling, not a tuning knob: the patch travels by value as the kernel's argument
 * block (8 + 16*n bytes: 648 at 40, inside the backend's 768-byte argument slot, and the kernel
 * is one 64-thread workgroup). Raising it to 128 would need a 2056-byte argument block and a
 * 128-thread kernel, so batches past 40 are split and chained instead (Mover::dma_batch, via
 * rad_xp_after behind the arming patch), never widened. */
constexpr int kWtabPatch = 40;

struct WtabPatch {
    uint32_t n   = 0;
    uint32_t pad = 0;
    void**   dst[kWtabPatch] = {};
    void*    val[kWtabPatch] = {};
};
static_assert(sizeof(WtabPatch) <= 768, "wtab patch argument block exceeds the 768-byte slot");

/* Enqueue `p` on `s`. Under the host backend, whose device memory is host memory, the writes
 * happen here once `s` has run everything issued before them. */
int wtab_patch(const WtabPatch& p, RadStream s);

}  /* namespace rad */

/* The launcher in wtab.hip: one kernel onto `stream` through hipLaunchKernel. */
extern "C" int rad_wtab_patch_launch(const rad::WtabPatch* p, void* stream);
