/* aql.h -- declarations shared by the AQL backend's translation units.
 *
 * aql_code.cpp reads code objects (offload bundle, ELF note, msgpack metadata), aql.cpp owns the
 * queues and all submission, and aql_blit.hip holds the backend's own copy and fill kernels.
 * aql_blit.hip is compiled as HIP, so this header must not pull in HSA.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rad {
namespace aql {

/* Write the buffered RADIANCE_AQL_STAMP rows and close the CSV: what std::atexit registers when
 * stamping is on, and what rad_dev_flush_stamps() calls for a process that exits by std::_Exit()
 * and so skips atexit. No-op when nothing was stamped; safe twice. */
void stamps_at_exit();

/* ------------------------------------------------------------------ code objects */

/* One kernel argument as laid out in the code object's metadata. `hidden` names the implicit
 * arguments the compiler appends; explicit parameters map in order onto hipLaunchKernel's
 * `kernelParams`. */
enum class Hidden : uint8_t {
    None,           /* an explicit parameter */
    Pad,            /* hidden_none: bytes the compiler reserved and reads nothing from */
    BlockCountX, BlockCountY, BlockCountZ,
    GroupSizeX, GroupSizeY, GroupSizeZ,
    RemainderX, RemainderY, RemainderZ,
    GlobalOffsetX, GlobalOffsetY, GlobalOffsetZ,
    GridDims,
    DynamicLds,
    Unsupported,    /* anything else: a kernel that wants it is refused by name */
};

struct KernelArg {
    uint32_t offset = 0;
    uint32_t size   = 0;
    Hidden   hidden = Hidden::None;
    std::string kind;              /* the metadata's value_kind, for the refusal message */
};

struct KernelMeta {
    std::string symbol;            /* "<name>.kd" */
    uint32_t kernarg_size = 0;
    uint32_t group_size   = 0;     /* static LDS */
    uint32_t private_size = 0;     /* static scratch */
    bool     dynamic_stack = false;
    std::vector<KernelArg> args;
};

/* Selects the card's code object from a clang offload bundle, or fails with `*why` naming what
 * the bundle holds and what the card accepts. `isas` lists the card's accepted targets in the
 * runtime's order of preference ("amdgcn-amd-amdhsa--gfx1036", then the family's
 * "amdgcn-amd-amdhsa--gfx10-3-generic"), each with its modes ("gfx942:sramecc+:xnack-"). The
 * bundle has no total length, so it is walked entry by entry. Compressed bundles are refused;
 * nothing in this tree builds one. */
bool bundle_code_object(const void* bundle, const std::vector<std::string>& isas, const void** out,
                        size_t* out_size, std::string* why);

/* Every kernel described in an AMDGPU code object's metadata note. */
bool code_object_kernels(const void* elf, size_t size, std::vector<KernelMeta>* out,
                         std::string* why);

/* ------------------------------------------------------------------ fence policy
 *
 * Extra fence scope for the next dispatch on this thread, beyond the agent scope every kernel
 * gets. Set by the backend around its own blits; cleared by the dispatch that consumes it. */
enum : uint8_t { kFenceAcquireSystem = 1, kFenceReleaseSystem = 2 };

/* ------------------------------------------------------------------ test hooks */

/* Enable or disable HSA command-processor queue profiling on all AQL streams (off by default
 * so normal inference pays zero CP-profiler overhead; enabled by --profile, RADIANCE_AQL_STAMP,
 * or RADIANCE_AQL_PROFILE=1). */
void set_profiling_enabled(bool on);
/* The last value set_profiling_enabled was given (the env vars aside). */
bool profiling_enabled();

/* Whether the signal behind a rad_ride token could be handed out again now (tests/device_test.cpp). */
bool ride_reusable(void* token);
/* Handout generation of a ride token's signal (increments on every sig_get reuse; 0 if the
 * token is not a live Sig). Tests use it to prove a recycled signal is a new generation. */
uint64_t ride_generation(void* token);
/* Whether a ride token's signal is currently handed out (not yet retired). */
bool ride_in_use(void* token);
/* Whether `p` lies in a pinned range, answered from the current thread's generation-stamped
 * lock-free snapshot only (false when the snapshot is stale or unloaded). Tests use it to
 * prove pin/unpin invalidations are observed without taking g_pinned_mu. */
bool pinned_range_from_snapshot(const void* p, uintptr_t* lo, int64_t* len);
/* Current pinned-range generation (bumped on every pin/unpin). */
uint64_t pinned_generation();
/* Whether `p` is covered by this thread's generation-current LocHit page-bucket entry
 * (side-effect free). */
bool loc_cache_probe(const void* p);
/* Signals the pool has ever made, live or free: bounded under a workload that recycles them. */
int64_t signals_made();
/* Whether rad_memcpy_list_event gives card `ord`'s lists to its DMA engine rather than the stream
 * (tests/device_test.cpp). Opens the card's DMA queue if nothing has yet. */
bool copy_lists_on_engine(int ord);

/* `pairs` launches of two chained kernels onto `stream`, one behind the other: the first stores
 * i + 1 over the 64 words at `x`; the second loads x[0] the way a kernel loads a value all its
 * lanes share (a scalar load) and each of its `blocks` blocks stores what it saw, at
 * seen[i * blocks + block]. Every reader must have seen the store in front of it
 * (tests/device_test.cpp). RAD_E_UNSUPPORTED in a build without the backend. */
int chain_probe(void* stream, unsigned* x, unsigned* seen, unsigned pairs, unsigned blocks);

/* `n` chained launches onto `stream`, launch i storing i + 1 at seen[i]: each takes where to
 * store from its own arguments, so a launch that read another's leaves a word unwritten
 * (tests/device_test.cpp). RAD_E_UNSUPPORTED in a build without the backend. */
int chain_marks(void* stream, unsigned* seen, unsigned n);
/* The creation parity of `stream`'s hardware queue, which tells the card's two CP pipes apart; -1 for a
 * stream that is not this backend's. For tests. */
int queue_parity(void* stream);

/* `n` chained launches onto `stream`, each a card-side copy of `bytes` (a multiple of 16) from
 * `src` to `dst` that also stores at seen[i] whether it found a chain record in its argument
 * slot: i + 1 if every block did, that with the top bit set if one did not. A block that found
 * none still counts, so the launches behind it are not left waiting (tests/device_test.cpp).
 * RAD_E_UNSUPPORTED in a build without the backend. */
int chain_asks(void* stream, const void* src, void* dst, uint64_t bytes, unsigned* seen, unsigned n);

/* Whether launches on `stream` chain now: the engine asked for them (rad_dev_chain_infer), the
 * backend writes the record a chained form reads, and the argument ring is in VRAM. A card that
 * keeps its ring in pinned host memory does not chain, so a test whose subject is what a chained
 * launch finds there skips on it (tests/device_test.cpp). */
int chains(void* stream);

/* Whether RADIANCE_AQL_CHAIN=0 disabled chained launches at the AQL stream layer while keeping
 * kernel arguments in VRAM and leaving rad_dev_chain_enabled() intact for lane-0 prefetching. */
bool chain_env_off();

/* Live doorbell/HDP batching cap from RADIANCE_AQL_BATCH, parsed once and cached in a
 * relaxed atomic (one atomic load per dispatch, never getenv() on the hot path): 0
 * (unset, "0", or any invalid value) disables batching and keeps the one-packet-per-doorbell
 * path; 1..64 batches up to that many dispatches into a single host_writes_out +
 * write-index + doorbell announcement. */
uint32_t aql_batch_cap();
/* Opt-in multi-rank HDP-flush/doorbell batching (RADIANCE_AQL_MR_BATCH=1, default false). */
bool aql_mr_batch_enabled();
/* Test-only: invalidate the cached cap so the next aql_batch_cap() / aql_mr_batch_enabled()
 * re-parses the environment. Tests call this after setenv()/unsetenv(); production never does. */
void aql_test_reload_batch_cap();
/* Number of batch flushes that announced at least one pending packet (tests/device_test.cpp). */
uint64_t aql_batch_flush_count();
/* Packets announced by batch flushes (tests prove a flush covered more than one packet). */
uint64_t aql_batch_packet_count();
/* Packets written to `stream` but not yet announced (0 when batching is off); -1 if not a
 * stream of this backend. */
int64_t aql_batch_pending(void* stream);

/* Non-null reason when every AQL device disables chaining by default (host-memory kargs or
 * low-CU guard without RADIANCE_AQL_HOST_CHAIN=1). */
const char* chain_blocked_why();

/* Sample NUMA residency of pinned host ranges via move_pages (Linux) and report any mbind errno. */
void pinned_numa_stats(int* target_node, int* spilled_node, int64_t* total_bytes,
                       int64_t* spilled_bytes, int* mbind_errno);

/* Counts of idle spares on card `ord` split by hardware priority; returns false when the AQL
 * backend is inactive. */
bool spare_priority_counts(int ord, int* normal, int* high);
/* Whether HSA_AMD_QUEUE_PRIORITY_HIGH is permitted on card `ord` (false once refused). */
bool high_priority_ok(int ord);
/* Hardware CP pipe parity (q_seq & 1) of an AQL stream, or -1 if not an AQL stream. */
int stream_pipe_parity(void* stream);
/* Test-only hooks for exercising high-priority refusal fallback without dropping privileges. */
void aql_test_force_high_refused(bool on);
void aql_test_set_high_ok(int ord, bool ok);
/* Whether `stream` keeps its barrier bit behind a peer collective due to card sharing or
 * multiple live compute streams (tests/device_test.cpp). False if not an AQL stream. */
bool strict_chain_room(void* stream);
/* Number of live non-auxiliary (compute) streams on card `ord`, or -1 if AQL is inactive. */
int live_compute_streams(int ord);

}  // namespace aql
}  // namespace rad

struct RadCopyRange;

/* Blit kernel launchers, defined in aql_blit.hip. Each issues one kernel onto `stream` through
 * hipLaunchKernel, which the backend intercepts. The caller guarantees alignment: the 16-byte
 * forms need both addresses and the length 16-byte aligned. */
extern "C" {
/* `link`: either side is pinned host memory, so use one narrow workgroup instead of a full grid
 * (see aql_blit.hip). */
int rad_aql_blit_copy(void* dst, const void* src, uint64_t bytes, void* stream, bool link = false);
int rad_aql_blit_copy2d(void* dst, uint64_t dpitch, const void* src, uint64_t spitch,
                        uint64_t width, uint64_t height, void* stream);
int rad_aql_blit_fill(void* dst, int value, uint64_t bytes, void* stream, int allow_chain = 1);
/* rad_memcpy_2d_cvt_async's kernels: `n` elements a row, a pair rad_cvt::pair_ok accepts, each
 * side's base and pitch aligned to its own element. */
int rad_aql_blit_cvt2d(void* dst, uint64_t dpitch, int dst_dtype, const void* src, uint64_t spitch,
                       int src_dtype, uint64_t n, uint64_t height, void* stream);
/* rad_memcpy_ranges_async's kernel: `prefix` a multiple of 16, both bases 16-byte aligned. */
int rad_aql_blit_ranges(void* dst, const void* src, uint64_t prefix, const RadCopyRange* ranges,
                        int n, void* stream);
/* aql::chain_probe's two kernels, aql::chain_marks's one and aql::chain_asks's one. */
int rad_aql_probe_store(unsigned* x, unsigned v, void* stream);
int rad_aql_probe_load(const unsigned* x, unsigned* seen, unsigned blocks, void* stream);
int rad_aql_probe_mark(unsigned* seen, unsigned v, void* stream);
int rad_aql_probe_ask(const void* src, void* dst, uint64_t bytes, unsigned* seen, unsigned v,
                      unsigned long long* ctr, void* stream);
}
