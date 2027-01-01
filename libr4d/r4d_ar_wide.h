#pragma once
#include "r4d_ar_seq.h"
#include "r4d_ar_shards.h"
/* Deadline for a peer-flag handshake spin. A healthy peer publishes in microseconds; the
 * deadline exists only to turn a rank-desync (a peer that will never publish this flag value,
 * e.g. parity-counter divergence on a shared AR instance) into a visible kernel trap instead
 * of a permanent GPU wave spin. It MUST stay well below the host stuck-exit (60 s default):
 * the previous 4e9 polls (~200 s at s_sleep(2) granularity) outlived stuck-exit, so the host
 * killed the process while waves were still spinning, leaving the gfx1201 MES/CWSR queue dirty
 * and the next process wedged at packet 1. 1e8 polls is still orders of magnitude above any
 * legitimate peer latency. */
/* 2e8 polls (~42-44 s at s_sleep(2)) stays safely below the 60 s host stuck-exit while
 * tolerating slow cold disk-Engram / NVMe I/O skew across ranks without false traps. */
#define R4D_AR_SPIN_MAX 200000000ULL
#define R4D_AR_WIDE_MAX_BLOCKS 64
#define R4D_AR_NB_DESIGN 16
#define R4D_AR_WIDE_MAX_PEERS 7
#define RAD_ARW_PFX     r4d
#define RAD_ARW_UPFX    R4D
#define RAD_ARW_PEERS_T R4DArWidePeers
#include "../kernelcommon/rad_gpu_ar_wide.h"
#undef RAD_ARW_PFX
#undef RAD_ARW_UPFX
#undef RAD_ARW_PEERS_T

// The wake word of a wide instance: the first word of the line behind the flags and the check
// words (kernelcommon/rad_ar_entry.h allocates kWakeBytes past (WS + 2) * max_blocks words).
// Nothing reads it; the store only puts traffic on the path to each peer ahead of the push.
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void r4d_ar_wide_link_wake(const R4DArWidePeers<S, NPEERS>& peers) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    __hip_atomic_store(&peers.flags[p][(size_t)(WS + 2) * R4D_AR_WIDE_MAX_BLOCKS], blockIdx.x,
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// r4d_ar_handshake with LDS-only barriers. Each wave waits for its own stores (s_wait_storecnt 0,
// or the full system fence at drain 1) and the barrier orders LDS only, so it does not wait on the
// counters' atomics or drop the vector caches.
template <int WS, typename S, int NPEERS>
__device__ __forceinline__ void r4d_ar_handshake_lds(const R4DArWidePeers<S, NPEERS>& peers,
                                                     unsigned int* __restrict__ my_flags, int b,
                                                     int rank, unsigned int val, int drain,
                                                     int acq, int pub) {
#if defined(__GFX12__)
  if (drain == 1) __threadfence_system();
  else asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
  if (drain == 1) __threadfence_system();
  else asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
  r4d_lds_barrier();
  const int tid = threadIdx.x;
  if (drain == 2 && tid == 0) __threadfence_system();
  if (drain == 2) r4d_lds_barrier();
  if (tid < NPEERS) {
    unsigned int* dst = peers.flags[0];
#pragma unroll
    for (int i = 1; i < NPEERS; ++i)
      if (i == tid) dst = peers.flags[i];
    if (pub) {
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
      r4d_ar_store_sys_rlx(&dst[(size_t)b * WS + rank], val);
    } else {
      r4d_ar_store_sys_rel(&dst[(size_t)b * WS + rank], val);
    }
  }
  if (tid < NPEERS) {
    const unsigned int* f = &my_flags[(size_t)b * WS + peers.rank[tid]];
    unsigned long long z = 0;
    unsigned long long t0 = 0;
    for (;;) {
      const unsigned int flag = r4d_ar_load_sys_rlx(f);
      /* A peer at most one launch ahead (diff == 2 in the 2*seq flag space) is normal;
       * > 2 means it has lapped this block's flag by a whole launch -- a lockstep
       * desync, not lateness, and waiting would only wedge the job. The signed
       * difference is wrap-safe: the flag advances monotonically, so a peer more
       * than 2^31 steps away cannot occur in a healthy run. */
      if ((int)(flag - val) > 2) __builtin_trap();
      if ((int)(flag - val) >= 0) break;
      __builtin_amdgcn_s_sleep(1);
      if (r4d_ar_spin_tick(z, t0)) __builtin_trap();  // lockstep violation
    }
  }
  r4d_lds_barrier();
  r4d_ar_acquire(acq);
}

// Fill peer scratch/flags/rank in ring-staggered order (d = (rank + 1 + i) % WS) to eliminate
// 3-to-1 PCIe Gen4 P2P receiver incast on rank 0 while keeping global-rank reduction order exact.
template <int WS, typename S, int NPEERS = WS - 1>
static inline bool r4d_ar_fill_peers_staggered(const long* peer_scratch, const long* peer_flags,
                                               int rank, R4DArWidePeers<S, NPEERS>& peers) {
  static_assert(NPEERS == WS - 1 && NPEERS <= R4D_AR_WIDE_MAX_PEERS, "invalid peer count");
  for (int i = 0; i < NPEERS; ++i) {
    const int d = (rank + 1 + i) % WS;
    const int idx = d < rank ? d : d - 1;
    if (!peer_scratch[idx] || !peer_flags[idx]) return false;
    peers.scratch[i] = reinterpret_cast<S*>(peer_scratch[idx]);
    peers.flags[i] = reinterpret_cast<unsigned int*>(peer_flags[idx]);
    peers.rank[i] = d;
  }
  return true;
}
