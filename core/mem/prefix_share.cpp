/* prefix_share.cpp -- the prefix cache's side of the cache several engines share; see
 * prefix_shared.h for the file and prefix.h for what these calls promise.
 *
 * Export follows publication. insert() queues the chain; shared_export_step() walks each queued
 * chain from its first block as host copies land, sums every copy once (IdleTiers::Rec keeps the
 * sum and the lineage beside the slot) and offers it to the file. A chain is walked in order
 * because an entry's lineage needs its parent's.
 *
 * Import precedes the restore. shared_import() finds where this cache's hold on the prompt's
 * chain ends, asks the file for the run that follows, and copies it into host-tier slots as
 * host-only entries, exactly as load() rebuilds a saved cache. With recurrent state the run is
 * worth nothing past the deepest snapshot it can resume from, so the snapshot is fetched first
 * and decides how much of the run is taken.
 */
#include "mem/hostarena.h"
#include "mem/kvtier.h"
#include "mem/prefix.h"

#include <cmath>
#include "mem/prefix_shared.h"

#include "rad_internal.h"

#include <algorithm>
#include <mutex>
#include <unordered_set>

namespace rad {

namespace {

/* Ids no request takes (request ids count up from one) and no restored session either
 * (prefix_file.cpp sets the top bit). */
constexpr uint64_t kSharedId = 1ull << 62;
/* How long a miss on the file is believed. */
constexpr uint64_t kMissNs = 1000000000ull;
/* The cost estimates: a timed read of this much of the file, again after this long without an
 * import, and how fast a new sample moves the average. */
constexpr int64_t  kProbeBytes = 16 << 20;
constexpr uint64_t kReprobeNs = 30ull * 1000000000ull;
constexpr double   kSmooth = 0.25;
/* A queued chain whose host copies never land (a full host tier holds them back) is given up. */
constexpr uint64_t kExportWaitNs = 120ull * 1000000000ull;
/* Hashes the export queue may hold: a chain is one per block of its conversation. */
constexpr int64_t  kExportQueueHashes = 4 << 20;

}  // namespace

void PrefixCache::set_shared(SharedPrefixStore* s, bool strict) {
    shared_ = s && s->enabled() && tiers_ && tiers_->host_on() && demotable_ ? s : nullptr;
    sh_strict_ = strict;
    sh_q_.clear();
    sh_q_hashes_ = 0;
    sh_miss_.clear();
    sh_rel_q_.clear();
    sh_import_ns_byte_ = 0;
    sh_prefill_ns_tok_ = 0;
    sh_restore_ns_tok_ = 0;
    sh_entry_bytes_ = shared_ ? tiers_->arena_.slot_bytes() : 0;
    sh_ckpt_bytes_ = shared_ && has_linear_ ? kv_->checkpoint_bytes() : 0;
    if (shared_) {
        sh_import_ns_byte_ = shared_->probe_ns_per_byte(kProbeBytes);
        sh_probe_ns_ = rad_mono_ns();
    }
}

void PrefixCache::shared_file_stats(SharedStats* s) const {
    if (!shared_) return;
    const SharedPrefixStore::Stats f = shared_->stats();
    s->file_entries = f.entries; s->file_ckpts = f.ckpts;
    s->file_entry_slots = shared_->entry_slots(); s->file_ckpt_slots = shared_->ckpt_slots();
    s->file_evictions = f.evictions + f.ckpt_evictions;
    s->file_bad_reads = f.bad_reads; s->file_rebuilds = f.rebuilds;
    s->file_sticky_entries = f.sticky_entries; s->file_sticky_ckpts = f.sticky_ckpts;
}

void PrefixCache::set_shared_policy(int64_t min_tokens, int64_t max_cost_pct) {
    sh_min_tokens_ = std::max<int64_t>(min_tokens, 0);
    sh_max_cost_ = (double)std::max<int64_t>(max_cost_pct, 1) / 100.0;
}

void PrefixCache::shared_note_prefill(int64_t tokens, int64_t ns) {
    if (!shared_ || tokens < block_size_ || ns <= 0) return;
    const double v = (double)ns / (double)tokens;
    /* A step of a few tokens is mostly its fixed cost and says little of the rate a long prompt
     * gets, so it moves the average in proportion to its size. */
    const double a = kSmooth * std::min(1.0, (double)tokens / 512.0);
    sh_prefill_ns_tok_ = sh_prefill_ns_tok_ > 0 ? sh_prefill_ns_tok_ + a * (v - sh_prefill_ns_tok_) : v;
}

void PrefixCache::shared_note_restore(int64_t entries, int64_t ns) {
    if (!shared_ || entries <= 0 || ns <= 0) return;
    sh_stats_.restored += entries;
    sh_stats_.restore_ns += ns;
    const int64_t tokens = entries * block_size_;
    const double v = (double)ns / (double)tokens;
    /* As a prefill step is weighed: a restore of a few blocks is mostly its fixed cost. */
    const double a = kSmooth * std::min(1.0, (double)tokens / 512.0);
    sh_restore_ns_tok_ = sh_restore_ns_tok_ > 0 ? sh_restore_ns_tok_ + a * (v - sh_restore_ns_tok_) : v;
}

int64_t PrefixCache::shared_floor_tokens() const {
    if (!shared_) return 0;
    if (sh_min_tokens_ > 0) return sh_min_tokens_;
    if (sh_prefill_ns_tok_ <= 0 || sh_import_ns_byte_ <= 0) return 0;
    /* tokens * per_tok + fixed <= max_cost * tokens * prefill: the fixed part is the one snapshot
     * a hit on recurrent state cannot do without. */
    const double per_tok = sh_import_ns_byte_ * (double)sh_entry_bytes_ / (double)block_size_;
    const double gain = sh_max_cost_ * sh_prefill_ns_tok_ - per_tok;
    if (gain <= 0) return -1;
    const double fixed = sh_import_ns_byte_ * (double)sh_ckpt_bytes_;
    const int64_t t = (int64_t)std::ceil(fixed / gain);
    return (t + block_size_ - 1) / block_size_ * block_size_;
}

bool PrefixCache::sh_worth(int64_t tokens, int64_t bytes) {
    if (sh_min_tokens_ > 0) return tokens >= sh_min_tokens_;
    if (sh_prefill_ns_tok_ <= 0) return true;        /* no prefill timed yet */
    /* The read cost is only refreshed by imports, so while they are being declined it is
     * probed again now and then: a neighbour's burst must not turn the file off for good. */
    const uint64_t now = rad_mono_ns();
    if (sh_import_ns_byte_ <= 0 || now - sh_probe_ns_ > kReprobeNs) {
        const double v = shared_->probe_ns_per_byte(kProbeBytes);
        if (v > 0) sh_import_ns_byte_ = sh_import_ns_byte_ > 0 ? sh_import_ns_byte_ + kSmooth * (v - sh_import_ns_byte_) : v;
        sh_probe_ns_ = now;
    }
    if (sh_import_ns_byte_ <= 0) return true;
    return sh_import_ns_byte_ * (double)bytes <= sh_max_cost_ * sh_prefill_ns_tok_ * (double)tokens;
}

void PrefixCache::sh_enqueue(const std::vector<BlockHash>& hs, uint64_t now_ns) {
    if (hs.empty()) return;
    /* What no engine would import is not offered. Engines of one file run one model on like
     * cards, so this engine's own floor stands for theirs. */
    const int64_t floor = shared_floor_tokens();
    if (floor < 0 || (int64_t)hs.size() * block_size_ < floor) return;
    /* A turn that extends the chain queued last replaces it: the walk skips what was offered. */
    if (!sh_q_.empty()) {
        ShExport& last = sh_q_.back();
        if (last.hs.size() <= hs.size() && last.hs.back() == hs[last.hs.size() - 1]) {
            sh_q_hashes_ += (int64_t)hs.size() - (int64_t)last.hs.size();
            last.hs = hs;
            last.queued_ns = now_ns;
            return;
        }
    }
    ShExport x;
    x.hs = hs;
    x.lin = SharedPrefixStore::kRootLineage;
    x.queued_ns = now_ns;
    sh_q_hashes_ += (int64_t)hs.size();
    sh_q_.push_back(std::move(x));
    while (sh_q_hashes_ > kExportQueueHashes && sh_q_.size() > 1) {
        sh_q_hashes_ -= (int64_t)sh_q_.front().hs.size();
        sh_q_.pop_front();
    }
}

/* ------------------------------------------------------------------ export */

int64_t PrefixCache::shared_export_step(int64_t budget_bytes, HostArena* ck_store) {
    if (!shared_ || !tiers_ || (sh_q_.empty() && !sh_ck_dirty_)) return 0;
    IdleTiers& T = *tiers_;
    const uint64_t t0 = rad_mono_ns();
    const int64_t entry_bytes = T.arena_.slot_bytes();
    const int64_t ck_bytes = ck_store && ck_store->enabled() ? ck_store->slot_bytes() : 0;
    int64_t moved = 0;

    for (size_t rounds = sh_q_.size(); rounds > 0 && !sh_q_.empty() && moved < budget_bytes;
         --rounds) {
        ShExport x = std::move(sh_q_.front());
        sh_q_.pop_front();
        sh_q_hashes_ -= (int64_t)x.hs.size();
        bool drop = false, wait = false;
        const char* why = "";
        while (x.cursor < x.hs.size() && moved < budget_bytes && !drop && !wait) {
            const BlockHash key = x.hs[x.cursor];
            auto e = map_.find(key);
            if (e == map_.end()) { why = "its entry left the cache"; drop = true; break; }

            int32_t host_slot = -1;
            uint64_t sum = 0, lin = 0;
            bool done = false;
            {
                std::lock_guard lk(T.mu_);
                auto r = T.recs_.find(key);
                if (r == T.recs_.end() || r->second.doomed) {
                    why = "the tiers do not hold it"; drop = true; break;
                }
                const IdleTiers::Rec& rec = r->second;
                if (rec.host_slot < 0 && rec.sh_released && rec.sh_lin != 0) {
                    /* Offered before, and its host copy given back since. */
                    x.lin = rec.sh_lin;
                    ++x.cursor;
                    continue;
                }
                if (rec.host_slot < 0) {
                    /* No landed copy. One on its way is waited for; one the full host tier
                     * refused will not come, and the chain cannot go on past it. */
                    if (rec.queued || rec.pending || T.wants_copy(rec)) {
                        wait = true;
                        /* A copy the full tier refused left its queue for good. Now that
                         * exported entries give slots back (sh_release_locked) it is asked for
                         * again. */
                        if (!rec.queued && !rec.pending && T.arena_.free_slots() > 0)
                            T.queue_copy(key, r->second);
                    } else {
                        why = "no host copy is coming";
                        drop = true;
                    }
                    break;
                }
                host_slot = rec.host_slot;
                sum = rec.sh_sum;
                lin = rec.sh_lin;
                done = rec.sh_done;
            }
            if (!done) {
                /* The slot is this thread's to read: host slots are freed and rewritten only by
                 * the engine's step thread under the scheduler's lock, which the caller holds. */
                const void* bytes = T.arena_.at(host_slot);
                if (!bytes) { why = "its host slot is gone"; drop = true; break; }
                if (lin == 0) {
                    sum = SharedPrefixStore::sum(bytes, (size_t)entry_bytes);
                    lin = SharedPrefixStore::lineage(x.lin, sum, key);
                }
                const SharedPrefixStore::Put put = shared_->put_entry(
                    key, x.cursor > 0 ? x.hs[x.cursor - 1] : BlockHash{}, e->second.tokens.data(),
                    bytes, sum, lin, (int64_t)x.cursor, e->second.n_children);
                moved += entry_bytes;
                if (put == SharedPrefixStore::Put::Refused) {
                    /* Nothing in the file is older than this burst. What follows would be
                     * unreachable behind the gap, so the chain stops; a later turn offers it
                     * again from here. */
                    ++sh_stats_.export_refused;
                    why = "the file is full of newer entries";
                    drop = true;
                    break;
                }
                if (put == SharedPrefixStore::Put::Stored) ++sh_stats_.exported;
                if (put == SharedPrefixStore::Put::Differs) ++sh_stats_.export_differs;
                std::lock_guard lk(T.mu_);
                auto r = T.recs_.find(key);
                if (r != T.recs_.end() && r->second.host_slot == host_slot) {
                    r->second.sh_sum = sum;
                    r->second.sh_lin = lin;
                    r->second.sh_done = true;
                    /* Other bytes under the key in the file: this copy is the only one of its. */
                    if (put != SharedPrefixStore::Put::Differs) sh_rel_q_.push_back(key);
                }
            }
            x.lin = lin;

            ++x.cursor;
        }
        if (drop)
            RAD_DEBUG("shared prefix cache: a chain of %zu block(s) stops at block %zu: %s",
                      x.hs.size(), x.cursor, why);
        if (drop || x.cursor >= x.hs.size()) continue;
        if (wait && rad_mono_ns() - x.queued_ns > kExportWaitNs) continue;
        sh_q_hashes_ += (int64_t)x.hs.size();
        sh_q_.push_back(std::move(x));
    }
    if (moved > 0) sh_ck_dirty_ = true;
    if (sh_ck_dirty_) moved += sh_export_ckpts(std::max<int64_t>(budget_bytes - moved, ck_bytes), ck_store);
    {
        std::lock_guard lk(T.mu_);
        sh_release_locked(0);
    }
    sh_stats_.export_ns += (int64_t)(rad_mono_ns() - t0);
    return moved;
}

/* Snapshots are offered apart from the chains: one is often saved after the entry under it was
 * offered (a request's last is copied out once the request ends, and one a live request holds
 * is not read), and a hit on a recurrent model ends on a snapshot, so one that missed its turn
 * would cap every other engine's hit below it. A snapshot goes once the entry it stands on is in
 * the file as this engine's variant: over another engine's bytes no importer could take it. */
int64_t PrefixCache::sh_export_ckpts(int64_t budget_bytes, HostArena* ck_store) {
    sh_ck_dirty_ = false;
    if (!has_linear_ || !ck_store || !ck_store->enabled()) return 0;
    IdleTiers& T = *tiers_;
    const int64_t ck_bytes = ck_store->slot_bytes();
    int64_t moved = 0;
    for (auto& kvp : ck_by_prefix_) {
        Ckpt& c = kvp.second;
        if (c.shared || !c.valid || c.doomed || c.slot < 0) continue;
        /* Out of budget, or a save is rewriting the slot: next tick. One whose entry is not
         * offered yet is looked at again when an entry is. */
        if (moved + ck_bytes > budget_bytes || reserved(kvp.first)) { sh_ck_dirty_ = true; continue; }
        uint64_t lin = 0;
        {
            std::lock_guard lk(T.mu_);
            auto r = T.recs_.find(kvp.first);
            if (r == T.recs_.end()) continue;
            const IdleTiers::Rec& rec = r->second;
            /* Known once the entry was offered; its host copy may have been given back since. */
            if (rec.sh_lin == 0 || !((rec.host_slot >= 0 && rec.sh_done) || rec.sh_released))
                continue;
            lin = rec.sh_lin;
        }
        SharedPrefixStore::Meta m;
        const void* bytes = ck_store->at(c.slot);
        if (bytes && shared_->find(kvp.first, &m) && m.lin == lin) {
            const SharedPrefixStore::Put put = shared_->put_ckpt(kvp.first, c.pos, lin, bytes);
            moved += ck_bytes;
            if (put == SharedPrefixStore::Put::Stored) ++sh_stats_.ckpt_exported;
            if (put != SharedPrefixStore::Put::Refused) c.shared = true;
        } else {
            c.shared = true;   /* not this lineage's to offer */
        }
    }
    return moved;
}

/* The host tier keeps a copy of everything VRAM holds, and gives one up only once VRAM has (its
 * list orders off-device entries alone). On a server with VRAM to spare that never happens: the
 * tier fills once and every later prompt gets no host copy, so nothing more could be offered to
 * the file. An entry the file holds needs no second copy in host memory while the card has it,
 * so when the tier runs short those copies go, oldest export first. When VRAM later gives such an
 * entry up it leaves this engine, and the next prompt that wants it imports it like any other
 * engine's. */
void PrefixCache::sh_release_locked(int64_t need) {
    IdleTiers& T = *tiers_;
    const int64_t cap = T.arena_.capacity();
    /* Keep an eighth free: room for the copies of a long prompt between two ticks. An import
     * asks for what it is about to read. */
    const int64_t want = std::min(cap, std::max(need, (cap + 7) / 8));
    for (size_t n = sh_rel_q_.size(); n > 0 && T.arena_.free_slots() < want; --n) {
        const BlockHash key = sh_rel_q_.front();
        sh_rel_q_.pop_front();
        auto r = T.recs_.find(key);
        if (r == T.recs_.end()) continue;
        IdleTiers::Rec& rec = r->second;
        if (rec.host_slot < 0 || !rec.sh_done || rec.doomed) continue;
        /* Only a clean copy of what the card still holds; an off-device entry's host copy is
         * the engine's only one, and the tier's own list orders those. One on its way to the
         * card, or being read, is looked at again later. */
        if (rec.tier != KVTier::Device || rec.pending || rec.blocks.empty() ||
            T.arena_.is_pinned(rec.host_slot)) {
            sh_rel_q_.push_back(key);
            continue;
        }
        const uint64_t sum = rec.sh_sum, lin = rec.sh_lin;
        T.free_host(rec);
        rec.sh_sum = sum;
        rec.sh_lin = lin;
        rec.sh_released = true;
        ++sh_stats_.host_released;
    }
    const size_t keep = (size_t)(2 * cap + 1024);
    if (sh_rel_q_.size() > 2 * keep)
        sh_rel_q_.erase(sh_rel_q_.begin(), sh_rel_q_.begin() + (std::ptrdiff_t)(sh_rel_q_.size() - keep));
}

int64_t PrefixCache::sh_host_room(int64_t want,
                                  const std::unordered_set<BlockHash, BlockHashHash>& spare) const {
    const IdleTiers& T = *tiers_;
    int64_t room = T.arena_.free_slots();
    for (auto it = T.host_lru_.begin(); it != T.host_lru_.end() && room < want; ++it) {
        if (spare.count(it->second)) continue;
        auto ri = T.recs_.find(it->second);
        if (ri == T.recs_.end() || ri->second.pending || T.arena_.is_pinned(ri->second.host_slot))
            continue;
        ++room;
    }
    return room;
}

int32_t PrefixCache::sh_host_slot(const std::unordered_set<BlockHash, BlockHashHash>& spare) {
    IdleTiers& T = *tiers_;
    int32_t s = T.arena_.alloc();
    if (s >= 0) return s;
    /* As a capacity drop gives a slot up (IdleTiers::report, DropHost): the least valuable
     * host-only entry goes, and the cache stops naming it. Its bytes are in the file if any
     * engine exported them, so this is seldom a loss. */
    for (auto it = T.host_lru_.begin(); it != T.host_lru_.end(); ++it) {
        const BlockHash key = it->second;
        if (spare.count(key)) continue;
        auto ri = T.recs_.find(key);
        if (ri == T.recs_.end()) continue;
        IdleTiers::Rec& r = ri->second;
        if (r.pending || T.arena_.is_pinned(r.host_slot)) continue;
        T.unlist(r);
        T.free_host(r);
        ++T.stats_.host_drops;
        T.recs_.erase(ri);
        T.drop_rooted(key);
        drop_offdevice(key);
        return T.arena_.alloc();
    }
    return -1;
}

int32_t PrefixCache::sh_ckpt_slot() {
    int32_t slot = -1;
    if (kv_->alloc_checkpoint(&slot) >= 0) return slot;
    std::vector<uint64_t> sessions;
    sessions.reserve(ck_by_session_.size());
    for (const auto& s : ck_by_session_) sessions.push_back(s.first);
    for (uint64_t s : sessions) retain(s);
    if (kv_->alloc_checkpoint(&slot) >= 0) return slot;
    const Ckpt* victim = nullptr;
    for (const auto& kvp : ck_by_prefix_) {
        if (handed(kvp.first) || reserved(kvp.first) || kv_->checkpoint_pinned(kvp.second.slot))
            continue;
        if (!victim || kvp.second.used < victim->used) victim = &kvp.second;
    }
    if (!victim) return -1;
    const BlockHash vh = victim->prefix;
    const uint64_t vs = victim->session;
    retire_ckpt(ck_by_prefix_.find(vh));
    ++stats_.ckpt_evictions;
    ++stats_.ckpt_lru;
    unindex_ckpt(vs, vh);
    return kv_->alloc_checkpoint(&slot) >= 0 ? slot : -1;
}

uint64_t PrefixCache::sh_local_lineage(const std::vector<BlockHash>& hs, int64_t n) {
    if (n <= 0) return SharedPrefixStore::kRootLineage;
    IdleTiers& T = *tiers_;
    const int64_t entry_bytes = T.arena_.slot_bytes();
    /* A known lineage stands for everything below it, so the walk starts at the deepest one. */
    int64_t from = 0;
    uint64_t lin = SharedPrefixStore::kRootLineage;
    {
        std::lock_guard lk(T.mu_);
        for (int64_t b = n - 1; b >= 0; --b) {
            auto r = T.recs_.find(hs[(size_t)b]);
            if (r == T.recs_.end()) return 0;
            if (r->second.sh_lin != 0 && (r->second.host_slot >= 0 || r->second.sh_released)) {
                lin = r->second.sh_lin;
                from = b + 1;
                break;
            }
        }
    }
    for (int64_t b = from; b < n; ++b) {
        const BlockHash& key = hs[(size_t)b];
        int32_t host_slot = -1;
        {
            std::lock_guard lk(T.mu_);
            auto r = T.recs_.find(key);
            if (r == T.recs_.end() || r->second.host_slot < 0) return 0;
            host_slot = r->second.host_slot;
        }
        const void* bytes = T.arena_.at(host_slot);
        if (!bytes) return 0;
        const uint64_t sum = SharedPrefixStore::sum(bytes, (size_t)entry_bytes);
        lin = SharedPrefixStore::lineage(lin, sum, key);
        std::lock_guard lk(T.mu_);
        auto r = T.recs_.find(key);
        if (r == T.recs_.end() || r->second.host_slot != host_slot) return 0;
        r->second.sh_sum = sum;
        r->second.sh_lin = lin;
    }
    return lin;
}

/* ------------------------------------------------------------------ import */

void PrefixCache::sh_adopt_ckpt(const BlockHash& prefix, int64_t pos, int32_t slot, uint64_t sid,
                                uint64_t now) {
    Ckpt c;
    c.prefix = prefix;
    c.session = sid;
    c.pos = pos;
    c.slot = slot;
    c.valid = true;
    c.shared = true;
    c.used = c.made = ++clock_;
    c.used_ns = now;
    ck_by_prefix_.emplace(c.prefix, c);
    ++ck_positions_[c.pos];
    ck_by_session_[sid].push_back(c.prefix);
    tiers_->note_snapshot(c.prefix, c.slot, c.pos);
    ++sh_stats_.ckpt_imported;
}

/* An engine keeps far more entries than snapshots (a snapshot is hundreds of entries' bytes), so
 * a prompt often outlives its snapshots here: the blocks are all held and a hit on them reuses
 * nothing, because recurrent state can only be resumed from a snapshot. The file's share for
 * snapshots is sized apart from any engine's store and tends to hold what this one gave up, its
 * own exports included. One snapshot read is then worth the whole prefill it stands for. */
void PrefixCache::sh_import_ckpt(const std::vector<BlockHash>& hs,
                                 const std::vector<int32_t>& tokens, int64_t n_have,
                                 HostArena* ck_store) {
    IdleTiers& T = *tiers_;
    /* The deepest block of the held run this cache can resume from. */
    int64_t have = -1;
    for (auto pit = ck_positions_.upper_bound(n_have * block_size_);
         pit != ck_positions_.begin() && have < 0;) {
        --pit;
        if (pit->first <= 0 || pit->first % block_size_) continue;
        const int64_t b = pit->first / block_size_ - 1;
        auto c = ck_by_prefix_.find(hs[(size_t)b]);
        if (c != ck_by_prefix_.end() && c->second.valid && !c->second.doomed &&
            c->second.pos == pit->first)
            have = b;
    }
    if (have >= n_have - 1) return;
    const uint64_t now = rad_mono_ns();
    /* Its own miss key: the entries' miss is keyed by the first block not held. */
    BlockHash mk = hs[(size_t)(n_have - 1)];
    mk.hi ^= 0x736e6170736e6170ull;
    {
        auto miss = sh_miss_.find(mk);
        if (miss != sh_miss_.end() && now - miss->second < kMissNs) return;
    }
    auto missed = [&]() {
        if (sh_miss_.size() > 4096) sh_miss_.clear();
        sh_miss_[mk] = now;
    };
    std::vector<SharedPrefixStore::Meta> metas;
    const int64_t run = shared_->find_run(hs.data(), n_have, tokens.data(), &metas);
    bool refused = false;
    for (int64_t b = run - 1; b > have; --b) {
        const SharedPrefixStore::Meta& m = metas[(size_t)b];
        const BlockHash& key = hs[(size_t)b];
        if (!m.has_ckpt || m.ck_pos != (b + 1) * block_size_) continue;
        /* A stale one of this cache's under the key is not replaced under a reader. */
        if (ck_by_prefix_.count(key)) continue;
        if (sh_strict_) {
            /* Only over the bytes this cache holds: the file's entry under the key must be this
             * cache's own variant, and the snapshot computed over it. */
            uint64_t lin = 0;
            {
                std::lock_guard lk(T.mu_);
                auto r = T.recs_.find(key);
                if (r != T.recs_.end() && r->second.sh_lin != 0 &&
                    (r->second.host_slot >= 0 || r->second.sh_released))
                    lin = r->second.sh_lin;
            }
            if (lin == 0) lin = sh_local_lineage(hs, b + 1);
            if (lin == 0 || lin != m.lin || m.ck_lin != m.lin) { refused = true; continue; }
        }
        if (!sh_worth((b - have) * block_size_, ck_store->slot_bytes())) {
            ++sh_stats_.cost_skips;
            break;
        }
        const uint64_t t_read = rad_mono_ns();
        const int32_t slot = sh_ckpt_slot();
        if (slot < 0) { ++sh_stats_.no_room; break; }
        void* dst = ck_store->at(slot);
        int64_t pos = 0;
        if (!dst || !shared_->read_ckpt(key, dst, m.ck_lin, &pos) || pos != (b + 1) * block_size_) {
            kv_->free_checkpoint(slot);
            continue;
        }
        const uint64_t sid = kSharedId | ++sh_seq_;
        sh_adopt_ckpt(key, pos, slot, sid, now);
        T.note_session(sid, std::vector<BlockHash>(hs.begin(), hs.begin() + (b + 1)), pos, now);
        ++sh_stats_.ckpt_refetched;
        ++sh_stats_.imports;
        sh_stats_.import_ns += (int64_t)(rad_mono_ns() - t_read);
        RAD_DEBUG("shared prefix cache: fetched the snapshot at token %lld for a chain this "
                  "engine holds; its own deepest was at %lld", (long long)pos,
                  (long long)((have + 1) * block_size_));
        return;
    }
    if (refused) ++sh_stats_.lineage_rejects;
    missed();
}

int64_t PrefixCache::shared_import(const std::vector<int32_t>& tokens,
                                   const std::vector<MMContentKey>& mm, HostArena* ck_store) {
    if (!shared_ || !enabled_ || !tiers_ || !tiers_->host_on() || !demotable_ || tokens.empty())
        return 0;
    if (whole_sequence_salt(mm)) return 0;
    const bool ck_on = ck_store && ck_store->enabled() && kv_;
    if (has_linear_ && !ck_on) return 0;
    IdleTiers& T = *tiers_;

    /* Only blocks a hit can use, as restorable_from counts them. */
    const int64_t n_use = ((int64_t)tokens.size() - 1) / block_size_;
    if (n_use <= 0) return 0;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, n_use);
    int64_t i0 = 0;
    for (; i0 < n_use; ++i0) {
        auto it = map_.find(hs[(size_t)i0]);
        if (it == map_.end()) break;
        if (!same_tokens(it->second, tokens.data() + i0 * block_size_)) return 0;
    }
    if (has_linear_ && i0 > 0) sh_import_ckpt(hs, tokens, i0, ck_store);
    if (i0 >= n_use) return 0;

    const uint64_t now = rad_mono_ns();
    const BlockHash& first = hs[(size_t)i0];
    {
        auto miss = sh_miss_.find(first);
        if (miss != sh_miss_.end() && now - miss->second < kMissNs) return 0;
    }
    auto missed = [&]() {
        if (sh_miss_.size() > 4096) sh_miss_.clear();
        sh_miss_[first] = now;
        return (int64_t)0;
    };

    std::vector<SharedPrefixStore::Meta> metas;
    const int64_t run = shared_->find_run(&hs[(size_t)i0], n_use - i0,
                                          tokens.data() + i0 * block_size_, &metas);
    if (run <= 0) return missed();
    struct Timer {
        SharedStats& s; uint64_t t0;
        ~Timer() { s.import_ns += (int64_t)(rad_mono_ns() - t0); }
    } timer{ sh_stats_, now };

    /* ---- which snapshot, and so how much of the run ---- */
    int64_t n_imp = run;
    std::vector<int64_t> cks;      /* run indexes of the snapshots to fetch, deepest first */
    if (has_linear_) {
        /* How far the file's run is one lineage with this cache's own start of the chain. */
        int64_t same = 0;
        if (sh_strict_) {
            uint64_t prev = sh_local_lineage(hs, i0);
            for (; prev != 0 && same < run; ++same) {
                const SharedPrefixStore::Meta& m = metas[(size_t)same];
                if (m.lin != SharedPrefixStore::lineage(prev, m.sum, hs[(size_t)(i0 + same)])) break;
                prev = m.lin;
            }
        }
        bool refused = false;
        for (int64_t b = run - 1; b >= 0 && cks.size() < 2; --b) {
            const SharedPrefixStore::Meta& m = metas[(size_t)b];
            if (!m.has_ckpt || m.ck_pos != (i0 + b + 1) * block_size_) continue;
            if (sh_strict_ && (b >= same || m.ck_lin != m.lin)) { refused = true; continue; }
            /* A snapshot this cache still holds under the key was computed over bytes it has
             * since lost; it is not mixed with the file's. */
            if (ck_by_prefix_.count(hs[(size_t)(i0 + b)])) continue;
            cks.push_back(b);
        }
        if (cks.empty()) {
            if (refused) {
                ++sh_stats_.lineage_rejects;
                RAD_DEBUG("shared prefix cache: %lld entries past token %lld are in the file, "
                          "but their snapshots were computed over another engine's rounding of "
                          "the chain; not imported", (long long)run,
                          (long long)(i0 * block_size_));
            }
            return missed();
        }
        n_imp = cks[0] + 1;
    }

    /* ---- room, before anything is copied ---- */
    std::unordered_set<BlockHash, BlockHashHash> spare(hs.begin(), hs.begin() + (i0 + n_imp));
    {
        std::lock_guard lk(T.mu_);
        /* Copies of what the card holds and the file holds too make way first. */
        sh_release_locked(n_imp);
        const int64_t room = sh_host_room(n_imp, spare);
        if (room < n_imp) {
            if (has_linear_) {
                while (!cks.empty() && cks[0] + 1 > room) cks.erase(cks.begin());
                n_imp = cks.empty() ? 0 : cks[0] + 1;
            } else {
                n_imp = room;
            }
        }
    }
    if (n_imp <= 0) { ++sh_stats_.no_room; return missed(); }

    /* ---- worth the read? ---- */
    if (ck_on) sh_ckpt_bytes_ = ck_store->slot_bytes();
    const int64_t want_bytes = n_imp * sh_entry_bytes_ +
                               (int64_t)std::min<size_t>(cks.size(), 2) * sh_ckpt_bytes_;
    if (!sh_worth(n_imp * block_size_, want_bytes)) {
        ++sh_stats_.cost_skips;
        RAD_DEBUG("shared prefix cache: %lld tokens are in the file and not imported: reading "
                  "%s would take longer than computing them (%.0f MB/s read, %.0f tokens/s "
                  "prefill), or they are under --prefix-cache-shared-min-tokens",
                  (long long)(n_imp * block_size_), humanb(want_bytes).c_str(),
                  sh_import_ns_byte_ > 0 ? 1e3 / sh_import_ns_byte_ : 0.0,
                  sh_prefill_ns_tok_ > 0 ? 1e9 / sh_prefill_ns_tok_ : 0.0);
        return missed();
    }
    const uint64_t t_read = rad_mono_ns();

    /* ---- snapshots first: without one the entries are not worth their slots ---- */
    struct Got { int64_t b; int32_t slot; };
    std::vector<Got> got;
    for (int64_t b : cks) {
        const int32_t slot = sh_ckpt_slot();
        if (slot < 0) continue;
        void* dst = ck_store->at(slot);
        int64_t pos = 0;
        const SharedPrefixStore::Meta& m = metas[(size_t)b];
        if (!dst || !shared_->read_ckpt(hs[(size_t)(i0 + b)], dst, m.ck_lin, &pos) ||
            pos != (i0 + b + 1) * block_size_) {
            kv_->free_checkpoint(slot);
            continue;
        }
        got.push_back({ b, slot });
    }
    if (has_linear_) {
        if (got.empty()) { ++sh_stats_.no_room; return missed(); }
        n_imp = got[0].b + 1;
    }

    /* ---- the entries, in chain order ---- */
    int64_t k = 0;
    for (; k < n_imp; ++k) {
        const BlockHash& h = hs[(size_t)(i0 + k)];
        const SharedPrefixStore::Meta& want = metas[(size_t)k];
        int32_t slot = -1;
        {
            std::lock_guard lk(T.mu_);
            slot = sh_host_slot(spare);
        }
        if (slot < 0) break;
        void* dst = T.arena_.at(slot);
        SharedPrefixStore::Meta m;
        /* `want.sum`: the variant the lineage check above was made on, not one stored since. */
        const bool ok = dst && shared_->read_entry(h, dst, want.sum, &m) && m.lin == want.lin;
        std::lock_guard lk(T.mu_);
        IdleTiers::Rec* r = ok ? &T.recs_[h] : nullptr;
        /* A record here can only be one a snapshot made for itself (note_snapshot). */
        if (!ok || r->pending || r->host_slot >= 0 || map_.count(h)) {
            T.give_slot(slot);
            break;
        }
        Entry e;
        e.tokens.assign(tokens.begin() + (i0 + k) * block_size_,
                        tokens.begin() + (i0 + k + 1) * block_size_);
        e.n_children = m.n_children;
        e.used_ns = now;
        map_.emplace(h, std::move(e));
        r->tier = KVTier::Host;
        r->host_slot = slot;
        r->used_ns = now;
        r->depth = i0 + k;
        r->sh_sum = m.sum;
        r->sh_lin = m.lin;
        r->sh_done = true;
        r->sh_released = false;
        T.relist(h, *r);
        sh_rel_q_.push_back(h);   /* the file holds it: once on the card its host copy can go */
    }

    /* A chain that stopped short of its snapshot resumes from a shallower one it reaches, or is
     * taken back: with recurrent state, blocks no snapshot covers are never hit. */
    if (has_linear_) {
        size_t keep = 0;
        for (const Got& g : got) {
            if (g.b < k) { got[keep++] = g; continue; }
            kv_->free_checkpoint(g.slot);
        }
        got.resize(keep);
        const int64_t reach = got.empty() ? 0 : got[0].b + 1;
        for (int64_t b = reach; b < k; ++b) {
            const BlockHash& h = hs[(size_t)(i0 + b)];
            {
                std::lock_guard lk(T.mu_);
                auto r = T.recs_.find(h);
                if (r != T.recs_.end()) {
                    T.unlist(r->second);
                    T.free_host(r->second);
                    if (r->second.ck_slot < 0) T.recs_.erase(r);
                    else r->second.tier = KVTier::Device;
                }
            }
            map_.erase(h);
        }
        k = reach;
    }
    if (k <= 0) { ++sh_stats_.no_room; return missed(); }

    const uint64_t sid = kSharedId | ++sh_seq_;
    for (const Got& g : got)
        sh_adopt_ckpt(hs[(size_t)(i0 + g.b)], (i0 + g.b + 1) * block_size_, g.slot, sid, now);
    /* A row, so the session view shows the conversation and a sweep weighs it like any other. */
    T.note_session(sid, std::vector<BlockHash>(hs.begin(), hs.begin() + (i0 + k)),
                   (i0 + k) * block_size_, now);
    ++sh_stats_.imports;
    sh_stats_.imported += k;
    {
        const int64_t bytes = k * sh_entry_bytes_ + (int64_t)got.size() * sh_ckpt_bytes_;
        const double v = (double)(rad_mono_ns() - t_read) / (double)std::max<int64_t>(bytes, 1);
        sh_import_ns_byte_ = sh_import_ns_byte_ > 0 ? sh_import_ns_byte_ + kSmooth * (v - sh_import_ns_byte_) : v;
        sh_probe_ns_ = rad_mono_ns();
    }
    RAD_DEBUG("shared prefix cache: imported %lld entries (tokens %lld to %lld) and %zu "
              "snapshot(s) in %.1f ms", (long long)k, (long long)(i0 * block_size_),
              (long long)((i0 + k) * block_size_), got.size(),
              (double)(rad_mono_ns() - now) * 1e-6);
    return k;
}

}  /* namespace rad */
