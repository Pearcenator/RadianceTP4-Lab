/* Selective invalidation of the FP8 NemoChonk ring. See stage.cpp. */
#pragma once
#include <cstdint>

namespace rad {

enum class WarmOp : uint32_t { Copy, Store, Owner };

struct WarmKV {
    int32_t *res, *reverse, *state;
    const int32_t* ids;
    uint32_t blocks, slots, layers, tokens;
};

#if defined(__HIPCC__)
#define RAD_WARM_INLINE __host__ __device__ inline
#else
#define RAD_WARM_INLINE inline
#endif

/* Several rows may name the same token. Exactly one worker clears the opposite
 * direction and CLOCK state. Copy, Store and Owner run in order, never racing
 * one direction of the map against a change to the other. */
RAD_WARM_INLINE int32_t warm_take(int32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    return atomicExch(p, -1);
#else
    const int32_t old = *p;
    *p = -1;
    return old;
#endif
}

RAD_WARM_INLINE void warm_drop(const WarmKV& a, WarmOp op, uint32_t i) {
    uint32_t flat;
    if (op == WarmOp::Owner) {
        const uint32_t layer = i / a.tokens;
        const uint32_t id = (uint32_t)a.ids[i % a.tokens];
        if (id >= a.blocks) return;     // includes the padding sentinel -1
        const uint32_t slot = (uint32_t)warm_take(a.res + (uint64_t)layer * a.blocks + id);
        if (slot >= a.slots) return;
        flat = layer * a.slots + slot;
        a.reverse[flat] = -1;
    } else {
        /* Stage is one row at base + 0. Physical id i therefore overwrites
         * layer i / slots, slot i % slots, not slot i in every layer. */
        flat = op == WarmOp::Copy ? i : (uint32_t)a.ids[i];
        if (flat >= a.blocks || flat >= a.layers * a.slots) return;
        const uint32_t id = (uint32_t)warm_take(a.reverse + flat);
        if (id >= a.blocks) return;
        a.res[(uint64_t)(flat / a.slots) * a.blocks + id] = -1;
    }
    a.state[2ull * flat] = a.state[2ull * flat + 1] = 0;
}

#undef RAD_WARM_INLINE
}  // namespace rad

extern "C" int rad_warm_kv_launch(const rad::WarmKV* a, rad::WarmOp op, uint32_t start,
                                  uint32_t count, void* stream);
