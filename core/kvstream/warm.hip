/* A regular stream-ordered dispatch before the first stage ride. Its barrier
 * orders the two directions of the residency map even on chained queues. */
#include <hip/hip_runtime.h>
#include "kvstream/warm.h"

namespace {
__global__ __launch_bounds__(256) void rad_warm_kv(rad::WarmKV a, rad::WarmOp op,
                                                   uint32_t start, uint32_t count) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) rad::warm_drop(a, op, start + i);
}
}  // namespace

extern "C" int rad_warm_kv_launch(const rad::WarmKV* a, rad::WarmOp op, uint32_t start,
                                  uint32_t count, void* stream) {
    if (!count) return 0;
    hipLaunchKernelGGL(rad_warm_kv, dim3((count + 255) / 256), dim3(256), 0,
                       (hipStream_t)stream, *a, op, start, count);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
