/* prefix_shared.h -- one prefix cache for several engines of one model (--prefix-cache-shared).
 *
 * Each engine keeps its own prefix cache (core/mem/prefix.h): the index, the LRU and the snapshot
 * store are that process's. Copies of one model on different cards therefore each prefill a
 * prompt the others have already computed, and a balancer in front of them makes every long
 * prompt a miss on all but one. This is the tier below the host tier that they share: a file in a
 * directory every engine can map (a tmpfs, /dev/shm), holding cache entries and linear-state
 * snapshots by the same content keys the private caches use.
 *
 *     VRAM --(copy on idle)--> host tier --(export, once landed)--> shared file
 *       ^                          ^                                     |
 *       +-----(a hit restores)-----+--------(import at admission)--------+
 *
 * An engine never serves from the mapping. An admission whose chain runs past what the engine
 * holds copies the rest out of the file into its own host tier and snapshot store, and the
 * ordinary restore brings it to VRAM. The file is CPU memory only: no card reads it, so it need
 * not be pinned, and a slot another process is rewriting is never a transfer's source.
 *
 * What makes the bytes safe to serve:
 *
 *   identity   the file's name is a hash of everything that decides whether KV bytes are valid
 *              (the model file, the build, tensor parallelism, the cache dtypes, every group's
 *              layout: Engine::prefix_file_identity), and the header holds the string. Engines of
 *              another model or layout open another file.
 *   tokens     a slot holds its entry's token ids; an index hit is compared against the prompt.
 *   checksum   a slot's payload is summed when written; a reader sums its own private copy and
 *              takes it only if that matches, so a slot recycled or torn under the copy is a miss.
 *   lineage    a snapshot is the state after one exact run of bytes. An entry's lineage is a hash
 *              of its parent's lineage and its own payload sum, so it names the bytes of the
 *              whole chain below it; a snapshot records the lineage it was computed over, and an
 *              importer takes it only for a chain of that lineage (PrefixCache::shared_import).
 *              Two engines that computed the same prompt in different step shapes hold KV that
 *              differs at rounding level; the keys are equal and the lineages are not.
 *
 * Concurrency. Processes may be in different containers, so a pthread mutex in the mapping is not
 * used: its robust-owner bookkeeping names thread ids, which collide across pid namespaces. The
 * index is guarded by an open-file-description lock on the file, which the kernel drops when its
 * holder dies. Payload copies run outside the lock under a per-slot generation: a writer bumps it
 * (under the lock) before it touches a slot and again when the slot is ready, and a reader takes
 * a copy only if the generation it saw before is the one it sees after.
 *
 * A holder that dies inside an index update leaves the header's `dirty` flag set; the next locker
 * rebuilds the index from the slot headers. A writer that dies mid-payload leaves a slot Writing;
 * it is reclaimed once stale. Nothing is ever repaired by trusting a payload: a slot is served
 * only through the checks above.
 *
 * The file outlives its engines on purpose: an engine that restarts finds the cache its
 * neighbours kept, and after all of them stop the next start is warm for as long as the tmpfs
 * lives. Removing the file is the operator's (rm, or a reboot).
 */
#pragma once
#include "mem/prefix.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace rad {

class SharedPrefixStore {
public:
    struct Geometry {
        int64_t entry_bytes  = 0;   /* one host-tier slot (IdleTiers::entry_bytes) */
        int64_t ckpt_bytes   = 0;   /* one snapshot slot; 0 on a model with none */
        int64_t block_tokens = 0;   /* tokens an entry covers */
    };
    struct Options {
        int64_t  cap_bytes = 0;     /* the file's size when this process creates it */
        /* Percent of the file given to snapshots on a model that has them. */
        int      ckpt_pct  = 25;
        /* An entry or snapshot unused this long is a miss and the first to be replaced. 0: never. */
        uint64_t ttl_ns    = 0;
        /* A slot used this recently is not given up for a new one: a chain being stored that is
         * larger than the file would otherwise replace its own start with its end. */
        uint64_t fresh_ns  = 2000000000ull;
        /* Slots looked at for one to give up when the file is full; the least recently used of
         * them goes. More is closer to exact LRU and longer under the file's lock. */
        int      evict_sample = 64;
    };
    /* ttl_ns, fresh_ns and evict_sample are the file's, not the engine's: whoever makes the file
     * writes them to its header and every engine that joins follows them, so all agree on what
     * is expired and what goes first. set_policy changes them for everyone at once. */

    SharedPrefixStore() = default;
    ~SharedPrefixStore();
    SharedPrefixStore(const SharedPrefixStore&)            = delete;
    SharedPrefixStore& operator=(const SharedPrefixStore&) = delete;

    /* Maps DIR/radiance-prefix-<identity hash>.shm, creating and sizing it when it is not there.
     * An existing file keeps the size it was made with. RAD_E_FORMAT when a file of that name
     * does not hold this identity and geometry (left alone, and the store stays off). */
    int  open(const std::string& dir, const std::string& identity, const Geometry& g,
              const Options& o);
    void close();
    bool enabled() const { return base_ != nullptr; }
    const std::string& path() const { return path_; }
    int64_t entry_slots() const { return n_e_; }
    int64_t ckpt_slots()  const { return n_c_; }
    int64_t file_bytes()  const { return map_bytes_; }

    /* ---------------- sums ---------------- */
    /* The payload checksum. Not cryptographic: it tells a recycled, torn or damaged slot from the
     * bytes that were stored, at memory speed. */
    static uint64_t sum(const void* p, size_t n);
    /* The lineage of a chain's first entry's parent. */
    static constexpr uint64_t kRootLineage = 0x52414450524546ull;   /* "RADPREF" */
    /* Never 0, which stands for "not known". */
    static uint64_t lineage(uint64_t parent, uint64_t payload_sum, const BlockHash& key);

    /* ---------------- entries ---------------- */
    struct Meta {
        uint64_t sum = 0, lin = 0;
        int64_t  depth = 0;
        uint8_t  n_children = 0;
        bool     has_ckpt = false;   /* a snapshot stands at this key (find_run only) */
        uint64_t ck_lin = 0;         /* its lineage */
        int64_t  ck_pos = 0;
    };
    /* How many of keys[0..n) the file holds from the first on, each with the tokens the caller
     * has for it (`tokens` holds n x block_tokens ids). One lock for the whole run; the entries
     * and the snapshots found are stamped as used. */
    int64_t find_run(const BlockHash* keys, int64_t n, const int32_t* tokens,
                     std::vector<Meta>* out);
    bool    find(const BlockHash& key, Meta* out);
    /* Copies the entry's payload to `dst` (entry_bytes). False when it is not there, has another
     * sum than `want_sum` (nonzero: the variant find_run reported), or did not survive the copy. */
    bool    read_entry(const BlockHash& key, void* dst, uint64_t want_sum, Meta* out);

    enum class Put : uint8_t {
        Stored,      /* written */
        Exists,      /* already there with these bytes */
        Differs,     /* already there with other bytes (another engine's rounding); kept */
        Refused,     /* no slot could be given up, or the write lost its slot */
    };
    /* `parent` is the key of the block before this one in its chain, all zero for a chain's
     * first: what lets the file be read back as prompts (list) and a prompt be kept (set_sticky). */
    Put put_entry(const BlockHash& key, const BlockHash& parent, const int32_t* tokens,
                  const void* bytes, uint64_t sum, uint64_t lin, int64_t depth,
                  uint8_t n_children);

    /* ---------------- snapshots ---------------- */
    bool read_ckpt(const BlockHash& prefix, void* dst, uint64_t want_lin, int64_t* pos_out);
    Put  put_ckpt(const BlockHash& prefix, int64_t pos, uint64_t lin, const void* bytes);

    /* ---------------- counters ----------------
     * Kept in the file, so they are every engine's together since the file was made. */
    struct Stats {
        int64_t entries = 0, ckpts = 0;            /* held now */
        int64_t entry_puts = 0, ckpt_puts = 0;
        int64_t entry_reads = 0, ckpt_reads = 0;
        int64_t evictions = 0, ckpt_evictions = 0;
        int64_t differs = 0;                       /* puts that found other bytes under the key */
        int64_t bad_reads = 0;                     /* copies a checksum or generation refused */
        int64_t rebuilds = 0;                      /* index rebuilt after a holder died */
        int64_t sticky_entries = 0, sticky_ckpts = 0;   /* held and never given up (set_sticky) */
    };
    Stats stats() const;

    /* What a read from the file costs here, in nanoseconds a byte: a copy and a sum of up to
     * `max_bytes` of entry payload spread over the file, as read_entry does them, whatever the
     * slots hold. 0 when the store is off. Takes no lock and serves nothing. */
    double probe_ns_per_byte(int64_t max_bytes) const;

    /* ---------------- prompts ----------------
     * The file holds blocks, not prompts; a prompt is a chain of them, and prompts that begin
     * alike share the blocks of their common start. What is listed is every chain's end: an
     * entry no other entry follows. Its id is that entry's key. */
    struct Prompt {
        BlockHash id;
        int64_t tokens = 0;          /* the chain's length, whether or not all of it is held */
        int64_t entries = 0;         /* blocks of it the file holds, counted from the end back */
        /* Every block down to the first is held. One that is not cannot be hit at all: its
         * blocks are what an eviction left behind and go as the file needs room. */
        bool    complete = false;
        int64_t snapshots = 0;       /* on the chain, of the chain's own lineage */
        /* What a hit on the whole prompt reuses: all of it on a model without snapshots, else
         * the position of the deepest snapshot. 0 when the chain is not complete. */
        int64_t resume_tokens = 0;
        int64_t shared_tokens = 0;   /* of its start, also the start of another listed prompt */
        int64_t bytes = 0;           /* payload the file holds for it, shared blocks included */
        double  idle_s = 0;          /* since any block of it was last stored or hit */
        double  age_s = 0;           /* since its end was stored */
        bool    sticky = false;      /* kept to its end: a pin holds all of it */
        int64_t sticky_entries = 0;  /* blocks of it that are kept, its own doing or another's */
        std::vector<int32_t> head, tail;   /* its first and last token ids (ListOptions) */
    };
    struct ListOptions {
        int64_t limit = 200;         /* most recently used first */
        int64_t preview_tokens = 0;  /* ids to return from each end of a prompt */
        bool    incomplete = false;  /* also the chains that are not complete */
    };
    struct Listing {
        std::vector<Prompt> prompts;
        int64_t n_prompts = 0;                       /* complete ones, before `limit` */
        int64_t n_incomplete = 0, incomplete_entries = 0;
    };
    /* The lock is held for a copy of the slot headers and again for the token ids of what is
     * returned, not for the walk between, so engines are not kept waiting on a long listing. */
    Listing list(const ListOptions& o);

    /* A pin: what set_sticky names. Up to three ends for one prompt, deepest first, because
     * the caller that pins by text cannot know where the engine that computes it will end the
     * chain it stores (a snapshot position at or before the text's end). The pin keeps the
     * deepest of them whose chain the file holds whole. tokens[i] is the length key[i] ends
     * at, 0 when the caller named a bare id. */
    struct PinSpec {
        BlockHash key[3];
        int64_t   tokens[3] = { 0, 0, 0 };
        int       n = 0;
    };
    enum class Sticky : uint8_t {
        Done,
        Pending,       /* pinned; nothing of it is held yet, it is kept once it is stored */
        NotFound,      /* no entry under the id (and pending was not asked for), or no such pin */
        Incomplete,    /* the chain below it is not all held; keeping it would keep nothing usable */
        TooMany,       /* kept blocks would pass three quarters of the file */
        Full,          /* the file's pin table is full */
    };
    struct StickyResult {
        BlockHash id;                                    /* the pin's id: its deepest end */
        int64_t tokens = 0, entries = 0, snapshots = 0, resume_tokens = 0;
        int64_t sticky_entries = 0, sticky_ckpts = 0;    /* the file's totals afterwards */
    };
    /* Pins (or unpins) a prompt. A pin is the file's, not a slot's: it stands until it is taken
     * away, through clear(), eviction of everything else and the chain's own absence. While the
     * chain to one of its ends is held whole, those entries and the snapshots of the chain's
     * lineage on them are not given up for room and do not expire, for every engine. A snapshot
     * or a deeper end stored later is taken in. Blocks stored past the pin (the conversation's
     * next turn) are not kept. With `pending`, a prompt the file does not hold is pinned all the
     * same and kept from the moment an engine stores it; without, that is NotFound/Incomplete.
     * Off: `spec` may name the pin by any of its ends. */
    Sticky set_sticky(const PinSpec& spec, bool on, bool pending, StickyResult* out);
    Sticky set_sticky(const BlockHash& id, bool on, StickyResult* out) {
        PinSpec s; s.key[0] = id; s.n = 1;
        return set_sticky(s, on, false, out);
    }
    struct PinInfo {
        BlockHash id;                /* its deepest end; what unpins it */
        int64_t tokens = 0;          /* of the end it was named by; 0 for a bare id */
        bool    kept = false;        /* a chain to one of its ends is held and kept */
        int64_t kept_tokens = 0, resume_tokens = 0, entries = 0, snapshots = 0;
        double  age_s = 0;
    };
    std::vector<PinInfo> pins();
    /* Re-derives what the pins keep when a put has made that due (a pinned chain arriving),
     * and starts the save set_autosave asked for. Cheap when there is nothing to do; the
     * engine calls it every tick. */
    void maintain(bool force = false);   /* force: the restick now, however recent the last */

    enum class Drop : uint8_t { Done, NotFound, Kept, HasChildren };
    /* Forgets the prompt ending at `id`: its blocks back to the first one another prompt also
     * runs through, and their snapshots. Kept blocks are not dropped (unpin first). Engines
     * that still hold the prompt themselves may store it again. */
    Drop drop(const BlockHash& id, int64_t* entries_out, int64_t* ckpts_out);

    /* ---------------- on disk ----------------
     * The file is memory and does not outlive a boot. save() writes entries, snapshots and pins
     * to an ordinary file (kept_only: just what the pins keep, and the pins), load() puts them
     * back into a file of the same model and geometry, whatever its layout version. */
    struct SaveStats { int64_t entries = 0, ckpts = 0, pins = 0, bytes = 0, skipped = 0; };
    int save(const std::string& path, bool kept_only, SaveStats* out);
    int load(const std::string& path, SaveStats* out);
    /* Saves the kept set to `path` in the background whenever it has changed and then stood
     * still for a while; one engine of those sharing the file does it. */
    void set_autosave(const std::string& path);
    bool made() const { return made_; }     /* open() created the file, it did not join one */

    /* The deepest entry of keys[0..n) the file holds from the first on, as find_run counts
     * them, without stamping anything; -1 for none. For naming a prompt by its tokens. */
    int64_t held_run(const BlockHash* keys, int64_t n, const int32_t* tokens);

    /* ---------------- administration (tools/rad_pshare.cpp) ----------------
     * attach() maps an existing file whatever model it was made for; nothing may be put or read
     * through such a handle, only the calls below. */
    int attach(const std::string& file);
    struct Info {
        std::string identity;
        int64_t file_bytes = 0, entry_bytes = 0, ckpt_bytes = 0, block_tokens = 0;
        int64_t entry_slots = 0, ckpt_slots = 0;
        uint64_t ttl_ns = 0, fresh_ns = 0;
        int64_t evict_sample = 0;
        /* Seconds since the least and most recently used entry was used; -1 with none held. */
        double  oldest_s = -1, newest_s = -1;
        Stats   stats;
    };
    Info info();
    /* Each argument: a negative value keeps what the file has. */
    void set_policy(int64_t ttl_ns, int64_t fresh_ns, int64_t evict_sample);
    /* Forgets every entry and snapshot, kept ones too; engines that have the file open go on
     * using it. Pins stay (their prompts are kept again once stored again) unless `pins`.
     * Returns how many objects went. */
    int64_t clear(bool pins = false);

private:
    struct Header;
    struct Slot;
    struct Table;
    class  Lock;

    Table   table(bool ckpt) const;
    int32_t idx_find(const Table& t, const BlockHash& key) const;
    void    idx_insert(const Table& t, const BlockHash& key, int32_t slot);
    void    idx_erase(const Table& t, const BlockHash& key);
    void    rebuild(const Table& t);
    void    recover();                          /* under the lock, when `dirty` was left set */
    int32_t take_slot(const Table& t, uint64_t now);
    bool    expired(const Slot& s, uint64_t now) const;
    Put     put(bool ckpt, const BlockHash& key, const BlockHash& parent, const int32_t* tokens,
                const void* bytes, uint64_t sum, uint64_t lin, int64_t depth, uint8_t n_children);
    struct Pin;
    Pin*    pin_table() const;
    void    restick();                          /* under the lock: Kept flags from the pins */
    void    save_claimed(uint64_t gen);
    bool    read(bool ckpt, const BlockHash& key, void* dst, uint64_t want_sum,
                 uint64_t want_lin, Meta* out);

    std::string path_;
    int      fd_ = -1;
    char*    base_ = nullptr;
    int64_t  map_bytes_ = 0;
    Header*  hdr_ = nullptr;
    Geometry geo_;
    int64_t  n_e_ = 0, n_c_ = 0;
    /* An open-file-description lock is the description's: this process's threads would all hold
     * it at once. They take this first. */
    mutable std::mutex mu_;
    bool     made_ = false;
    std::string autosave_;
    std::thread saver_;
    std::atomic<bool> saver_busy_{ false };
};

}  /* namespace rad */
