/* rank_barrier.cpp -- hybrid spin-then-park sense-reversing barrier for TP rank threads. */
#include "rank_barrier.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
static inline void rb_cpu_pause() { _mm_pause(); }
#elif defined(__aarch64__)
static inline void rb_cpu_pause() { __asm__ __volatile__("yield" ::: "memory"); }
#else
static inline void rb_cpu_pause() {}
#endif

namespace rad {

void RankBarrier::arrive_and_wait() {
    if (aborted_.load(std::memory_order_acquire)) return;

    const uint64_t my_gen = gen_.load(std::memory_order_acquire);
    if (waiting_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_) {
        /* Last one in resets the counter and flips the generation, so a rank that re-enters at
         * once waits on the new generation instead of racing through. seq_cst pairs with
         * parked_.fetch_add(1, seq_cst) so a thread entering cv_.wait never misses a wake. */
        waiting_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (parked_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(m_);
            cv_.notify_all();
        }
        return;
    }

    /* Fast path: spin briefly (~20-40 us) to avoid OS futex sleep/wake jitter across TP ranks. */
    for (int i = 0; i < 1500; ++i) {
        if (aborted_.load(std::memory_order_acquire) ||
            gen_.load(std::memory_order_acquire) != my_gen)
            return;
        rb_cpu_pause();
    }

    parked_.fetch_add(1, std::memory_order_seq_cst);
    {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] {
            return aborted_.load(std::memory_order_seq_cst) ||
                   gen_.load(std::memory_order_seq_cst) != my_gen;
        });
    }
    parked_.fetch_sub(1, std::memory_order_relaxed);
}

void RankBarrier::abort() {
    {
        std::lock_guard<std::mutex> lk(m_);
        aborted_.store(true, std::memory_order_seq_cst);
        waiting_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_seq_cst);
    }
    cv_.notify_all();
}

}  /* namespace rad */
