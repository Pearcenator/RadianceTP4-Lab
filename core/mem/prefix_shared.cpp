/* prefix_shared.cpp -- the file several engines of one model share a prefix cache through; see
 * prefix_shared.h.
 *
 * Layout, native byte order and this build's struct layout (the identity names the build):
 *
 *   header        kHeaderBytes: the fields below, then the identity string
 *   entry index   u32[idx_e]   slot + 1, 0 empty; linear probing, deletion by backward shift
 *   ckpt index    u32[idx_c]
 *   entry slots   Slot[n_e]    key, generation, sums, stamps
 *   ckpt slots    Slot[n_c]
 *   entry tokens  i32[n_e x block_tokens]
 *   entry bytes   n_e x entry_bytes, page aligned
 *   ckpt bytes    n_c x ckpt_bytes, page aligned
 */
#include "mem/prefix_shared.h"

#include "rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <unordered_map>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

namespace rad {

namespace {

constexpr uint64_t kMagic       = 0x4853584650444152ull;   /* "RADPFXSH" */
constexpr uint32_t kVersion     = 4;
constexpr int64_t  kHeaderBytes = 65536;
constexpr int64_t  kPage        = 4096;
constexpr uint32_t kFree = 0, kWriting = 1, kReady = 2;
/* A slot left Writing this long belongs to a writer that died. A live one finishes a payload in
 * milliseconds. */
constexpr uint64_t kStaleWriteNs = 60ull * 1000000000ull;
/* Slot flags. Kept: not given up for room and never expired; derived from the pins (restick).
 * Mark is restick's own, set and cleared inside it. */
constexpr uint8_t kKept = 1, kMark = 4;
constexpr int64_t  kPinCap = 1024;
/* A put that may have completed a pinned chain asks for a restick; they are done at most this
 * often, since each is a pass over every slot header under the file's lock. */
constexpr uint64_t kRestickNs = 1000000000ull;
/* The kept set is saved once it has stood still this long, and a save claimed this long ago
 * belongs to an engine that died. */
constexpr uint64_t kSaveQuietNs = 20ull * 1000000000ull;
constexpr uint64_t kSaveStaleNs = 1800ull * 1000000000ull;
constexpr uint64_t kSaveMagic = 0x4556415350444152ull;   /* "RADPSAVE" */
constexpr uint64_t kSaveEnd   = 0x444e455350444152ull;   /* "RADPSEND" */

uint64_t now_ns() {
    /* CLOCK_MONOTONIC is the host's, the same in every container on it, and the file does not
     * outlive a boot, so stamps compare across the engines that share it. */
    struct timespec ts{};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

int64_t round_up(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

int64_t pow2_at_least(int64_t v) {
    int64_t p = 16;
    while (p < v) p <<= 1;
    return p;
}

/* 128 bits of the identity, for the file's name and a quick compare. */
void id_hash(const std::string& id, uint64_t* hi, uint64_t* lo) {
    uint64_t a = 0xcbf29ce484222325ull, b = 0x84222325cbf29ce4ull;
    for (unsigned char c : id) {
        a = (a ^ c) * 0x100000001b3ull;
        b = (b ^ c) * 0x9e3779b97f4a7c15ull;
        b ^= b >> 32;
    }
    *hi = mix64(a ^ id.size());
    *lo = mix64(b + id.size());
}

}  // namespace

/* ------------------------------------------------------------------ the mapped structs */

struct SharedPrefixStore::Slot {
    BlockHash key;
    BlockHash parent;    /* an entry's: the block before it in its chain, zero for the first */
    /* Bumped under the lock whenever the slot changes hands or state; read without it by a
     * reader checking that its copy was not written under. */
    std::atomic<uint64_t> gen;
    uint64_t sum;        /* the payload's checksum */
    uint64_t lin;        /* lineage */
    uint64_t used_ns;    /* last put or hit; while Writing, when the write began */
    uint64_t made_ns;    /* when it was stored */
    int64_t  depth;      /* an entry's block index in its chain; a snapshot's token position */
    uint32_t state;
    uint8_t  n_children;
    uint8_t  flags;
    uint8_t  pad[2];
};

struct SharedPrefixStore::Pin {
    BlockHash key[3];    /* its ends, deepest first */
    int64_t   tokens[3];
    uint64_t  made_ns;
    uint32_t  n;         /* ends in use; 0: a free row */
    uint32_t  pad;
};

struct SharedPrefixStore::Header {
    uint64_t magic;      /* written last when the file is made */
    uint32_t version;
    uint32_t slot_size;  /* sizeof(Slot): a build with another layout does not read this file */
    uint64_t id_hi, id_lo;
    int64_t  entry_bytes, ckpt_bytes, block_tokens;
    int64_t  file_bytes;
    int64_t  n_e, n_c;
    int64_t  idx_e, idx_c;
    int64_t  off_eidx, off_cidx, off_eslot, off_cslot, off_etok, off_epay, off_cpay;
    /* Set for the length of every locked section. Found set by a locker, the last holder died
     * inside one. */
    std::atomic<uint32_t> dirty;
    uint32_t pad;
    int64_t  hand_e, hand_c;
    int64_t  used_e, used_c;        /* slots not Free */
    int64_t  ready_e, ready_c;      /* slots Ready */
    int64_t  entry_puts, ckpt_puts, entry_reads, ckpt_reads;
    int64_t  evictions, ckpt_evictions, differs, rebuilds;
    std::atomic<int64_t> bad_reads;
    /* The policy every engine follows (Options). */
    uint64_t ttl_ns, fresh_ns;
    int64_t  evict_sample;
    int64_t  sticky_e, sticky_c;    /* slots Kept */
    int64_t  off_pins;
    int64_t  pins, pins_open;       /* rows in use; of them, those that keep nothing yet */
    uint64_t pins_gen;              /* bumped when the pins or what they keep change */
    uint64_t pins_sig;              /* a hash of the kept slots, to tell a change by */
    uint64_t pins_change_ns, restick_ns;
    uint64_t saved_gen, saving_ns;  /* the pins_gen on disk; when an engine began saving */
    std::atomic<uint32_t> restick_due;
    uint32_t pad2;
    uint32_t id_len;
    char     id[1];                 /* id_len bytes, truncated to what the header holds */
};

static_assert(sizeof(std::atomic<uint64_t>) == 8, "the slot generation is one word in the file");

struct SharedPrefixStore::Table {
    uint32_t* idx = nullptr;
    int64_t   idx_n = 0;
    Slot*     slots = nullptr;
    int64_t   n = 0;
    char*     pay = nullptr;
    int64_t   pay_bytes = 0;
    int32_t*  tok = nullptr;        /* entries only */
    int64_t*  hand = nullptr;
    int64_t*  used = nullptr;
    int64_t*  ready = nullptr;
    int64_t*  evicted = nullptr;
    int64_t*  sticky = nullptr;
};

/* The process's threads first, then the file. Every section may stamp a slot, so each one is
 * bracketed by `dirty`; a section that finds it set repairs the index before it reads it. */
class SharedPrefixStore::Lock {
public:
    explicit Lock(SharedPrefixStore* s) : s_(s), lk_(s->mu_) {
        struct flock fl{};
        fl.l_type = F_WRLCK;
        fl.l_whence = SEEK_SET;
        while (::fcntl(s_->fd_, F_OFD_SETLKW, &fl) != 0 && errno == EINTR) {}
        if (s_->hdr_->dirty.exchange(1, std::memory_order_acq_rel) != 0) s_->recover();
    }
    ~Lock() {
        s_->hdr_->dirty.store(0, std::memory_order_release);
        struct flock fl{};
        fl.l_type = F_UNLCK;
        fl.l_whence = SEEK_SET;
        (void)::fcntl(s_->fd_, F_OFD_SETLK, &fl);
    }
private:
    SharedPrefixStore* s_;
    std::lock_guard<std::mutex> lk_;
};

/* ------------------------------------------------------------------ sums */

uint64_t SharedPrefixStore::sum(const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    const size_t n0 = n;
    /* Four independent lanes: one multiply chain runs at the multiplier's latency, four at its
     * throughput, and a payload is hundreds of megabytes on a long prompt. */
    uint64_t h[4] = { 0xcbf29ce484222325ull, 0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full,
                      0x165667b19e3779f9ull };
    for (; n >= 32; n -= 32, b += 32) {
        uint64_t w[4];
        std::memcpy(w, b, 32);
        for (int k = 0; k < 4; ++k) {
            h[k] = (h[k] ^ w[k]) * 0x100000001b3ull;
            h[k] ^= h[k] >> 29;
        }
    }
    for (; n >= 8; n -= 8, b += 8) {
        uint64_t w;
        std::memcpy(&w, b, 8);
        h[0] = (h[0] ^ w) * 0x100000001b3ull;
        h[0] ^= h[0] >> 29;
    }
    for (; n; --n, ++b) h[1] = (h[1] ^ *b) * 0x100000001b3ull;
    uint64_t x = mix64(h[0] ^ n0);
    x = mix64(x ^ h[1]);
    x = mix64(x ^ h[2]);
    x = mix64(x ^ h[3]);
    return x;
}

uint64_t SharedPrefixStore::lineage(uint64_t parent, uint64_t payload_sum, const BlockHash& key) {
    uint64_t x = mix64(parent ^ 0x6c696e65616765ull);
    x = mix64(x ^ payload_sum);
    x = mix64(x ^ key.hi);
    x = mix64(x ^ key.lo);
    return x ? x : 1;
}

/* ------------------------------------------------------------------ open and close */

SharedPrefixStore::~SharedPrefixStore() { close(); }

SharedPrefixStore::Pin* SharedPrefixStore::pin_table() const {
    return reinterpret_cast<Pin*>(base_ + hdr_->off_pins);
}

void SharedPrefixStore::close() {
    if (saver_.joinable()) saver_.join();
    made_ = false;
    if (base_) ::munmap(base_, (size_t)map_bytes_);
    if (fd_ >= 0) ::close(fd_);
    base_ = nullptr;
    hdr_ = nullptr;
    fd_ = -1;
    map_bytes_ = 0;
    n_e_ = n_c_ = 0;
}

int SharedPrefixStore::open(const std::string& dir, const std::string& identity,
                            const Geometry& g, const Options& o) {
    close();
    if (dir.empty() || identity.empty() || g.entry_bytes <= 0 || g.block_tokens <= 0 ||
        g.ckpt_bytes < 0)
        return RAD_E_INVAL;
    /* The layout version is in the name: a build with another layout makes its own file beside
     * the old one, so engines can be replaced one at a time. The old file is the operator's to
     * remove once nothing has it open. */
    uint64_t hi = 0, lo = 0;
    id_hash(identity + fmt("; layout %u", kVersion), &hi, &lo);
    path_ = fmt("%s/radiance-prefix-%016llx%016llx.shm", dir.c_str(), (unsigned long long)hi,
                (unsigned long long)lo);

    /* Owner-only: the file holds every stored conversation's token ids, and its bytes are served
     * as KV, so only a file this server's user owns and nobody else can change is mapped. */
    const int fd = ::open(path_.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        RAD_WARN("shared prefix cache: cannot open %s: %s", path_.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    struct Closer {
        int fd; bool keep = false;
        ~Closer() { if (!keep) ::close(fd); }
    } closer{ fd };
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() ||
        (st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
        RAD_WARN("shared prefix cache: %s is not a regular file owned and writable only by this "
                 "server's user; not used", path_.c_str());
        return RAD_E_FORMAT;
    }
    struct statfs sfs{};
    if (::fstatfs(fd, &sfs) == 0 && sfs.f_type != 0x01021994 /* tmpfs */ &&
        sfs.f_type != 0x958458f6 /* hugetlbfs */)
        RAD_WARN("shared prefix cache: %s is not on a tmpfs; the cache is written through to "
                 "whatever backs it", dir.c_str());

    /* Making and checking the file happen under the lock every later section takes, so two
     * engines starting together make it once. */
    struct flock fl{};
    fl.l_type = F_WRLCK;
    fl.l_whence = SEEK_SET;
    while (::fcntl(fd, F_OFD_SETLKW, &fl) != 0) {
        if (errno == EINTR) continue;
        RAD_WARN("shared prefix cache: cannot lock %s: %s", path_.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    struct Unlock {
        int fd;
        ~Unlock() {
            struct flock u{};
            u.l_type = F_UNLCK;
            u.l_whence = SEEK_SET;
            (void)::fcntl(fd, F_OFD_SETLK, &u);
        }
    } unlock{ fd };
    if (::fstat(fd, &st) != 0) return RAD_E_IO;

    /* A file with bytes and no magic was being made when its maker died: nobody is making it now
     * (the lock is ours), so it is made again. */
    bool make = st.st_size == 0;
    if (!make && st.st_size >= kHeaderBytes) {
        void* m = ::mmap(nullptr, (size_t)kHeaderBytes, PROT_READ, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) return RAD_E_IO;
        make = static_cast<const Header*>(m)->magic != kMagic;
        ::munmap(m, (size_t)kHeaderBytes);
    } else if (!make) {
        make = true;
    }

    if (make) {
        if (o.cap_bytes <= kHeaderBytes) {
            RAD_WARN("shared prefix cache: --prefix-cache-shared-mib is too small to make %s",
                     path_.c_str());
            return RAD_E_INVAL;
        }
        /* Per-slot costs: the payload, its header, its index words (the index is at least twice
         * the slots) and, for an entry, its token ids. */
        const int64_t e_each = g.entry_bytes + (int64_t)sizeof(Slot) + 16 +
                               g.block_tokens * (int64_t)sizeof(int32_t);
        const int64_t c_each = g.ckpt_bytes + (int64_t)sizeof(Slot) + 16;
        const int pct = std::min(90, std::max(1, o.ckpt_pct));
        int64_t n_c = g.ckpt_bytes > 0 ? (o.cap_bytes / 100 * pct) / c_each : 0;
        if (g.ckpt_bytes > 0 && n_c < 1) {
            RAD_WARN("shared prefix cache: %s of %s holds no snapshot (%s each); a larger "
                     "--prefix-cache-shared-mib is needed", humanb(o.cap_bytes / 100 * pct).c_str(),
                     humanb(o.cap_bytes).c_str(), humanb(g.ckpt_bytes).c_str());
            return RAD_E_INVAL;
        }
        const int64_t pin_bytes = kPinCap * (int64_t)sizeof(Pin);
        int64_t n_e = (o.cap_bytes - kHeaderBytes - pin_bytes - n_c * c_each - 4 * kPage) / e_each;
        Header h{};
        auto lay = [&](int64_t ne) {
            h.n_e = ne; h.n_c = n_c;
            h.idx_e = pow2_at_least(2 * ne);
            h.idx_c = n_c > 0 ? pow2_at_least(2 * n_c) : 0;
            int64_t off = kHeaderBytes;
            h.off_pins = off;  off += pin_bytes;
            h.off_eidx = off;  off += h.idx_e * 4;
            h.off_cidx = off;  off += h.idx_c * 4;
            off = round_up(off, 64);
            h.off_eslot = off; off += ne * (int64_t)sizeof(Slot);
            h.off_cslot = off; off += n_c * (int64_t)sizeof(Slot);
            h.off_etok = off;  off += ne * g.block_tokens * (int64_t)sizeof(int32_t);
            off = round_up(off, kPage);
            h.off_epay = off;  off += ne * g.entry_bytes;
            off = round_up(off, kPage);
            h.off_cpay = off;  off += n_c * g.ckpt_bytes;
            return round_up(off, kPage);
        };
        int64_t size = 0;
        while (n_e > 0 && (size = lay(n_e)) > o.cap_bytes) --n_e;   /* the index rounds up */
        if (n_e < 16 || n_e > INT32_MAX - 1 || n_c > INT32_MAX - 1) {
            RAD_WARN("shared prefix cache: %s holds %lld entries of %s; a larger "
                     "--prefix-cache-shared-mib is needed", humanb(o.cap_bytes).c_str(),
                     (long long)std::max<int64_t>(n_e, 0), humanb(g.entry_bytes).c_str());
            return RAD_E_INVAL;
        }
        /* Every page now, not at first touch: a tmpfs that runs out under a mapped write kills
         * the process with SIGBUS, and here it is an error at start instead. */
        if (::ftruncate(fd, 0) != 0) return RAD_E_IO;
        const int fa = ::posix_fallocate(fd, 0, size);
        if (fa != 0) {
            RAD_WARN("shared prefix cache: cannot reserve %s in %s: %s", humanb(size).c_str(),
                     dir.c_str(), std::strerror(fa));
            (void)::ftruncate(fd, 0);
            return RAD_E_NOMEM;
        }
        void* m = ::mmap(nullptr, (size_t)size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) { (void)::ftruncate(fd, 0); return RAD_E_NOMEM; }
        Header* H = static_cast<Header*>(m);
        std::memset(m, 0, (size_t)h.off_etok);   /* header, indexes and slot headers */
        const uint64_t magic = kMagic;
        h.version = kVersion;
        h.slot_size = (uint32_t)sizeof(Slot);
        h.id_hi = hi; h.id_lo = lo;
        h.entry_bytes = g.entry_bytes; h.ckpt_bytes = g.ckpt_bytes; h.block_tokens = g.block_tokens;
        h.file_bytes = size;
        /* Field by field: Header holds atomics and is not assignable. */
        H->version = h.version; H->slot_size = h.slot_size;
        H->id_hi = h.id_hi; H->id_lo = h.id_lo;
        H->entry_bytes = h.entry_bytes; H->ckpt_bytes = h.ckpt_bytes;
        H->block_tokens = h.block_tokens; H->file_bytes = h.file_bytes;
        H->n_e = h.n_e; H->n_c = h.n_c; H->idx_e = h.idx_e; H->idx_c = h.idx_c;
        H->off_eidx = h.off_eidx; H->off_cidx = h.off_cidx; H->off_eslot = h.off_eslot;
        H->off_cslot = h.off_cslot; H->off_etok = h.off_etok; H->off_epay = h.off_epay;
        H->off_cpay = h.off_cpay;
        H->off_pins = h.off_pins;
        H->ttl_ns = o.ttl_ns;
        H->fresh_ns = o.fresh_ns;
        H->evict_sample = std::clamp(o.evict_sample, 1, 4096);
        const size_t room = (size_t)kHeaderBytes - offsetof(Header, id);
        H->id_len = (uint32_t)std::min(identity.size(), room);
        std::memcpy(H->id, identity.data(), H->id_len);
        H->magic = magic;
        base_ = static_cast<char*>(m);
        map_bytes_ = size;
        made_ = true;
        RAD_INFO("shared prefix cache: made %s, %s: %lld entries (%lld tokens) and %lld "
                 "snapshot(s)", path_.c_str(), humanb(size).c_str(), (long long)h.n_e,
                 (long long)(h.n_e * g.block_tokens), (long long)h.n_c);
    } else {
        void* m = ::mmap(nullptr, (size_t)st.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) return RAD_E_NOMEM;
        const Header* H = static_cast<const Header*>(m);
        const size_t room = (size_t)kHeaderBytes - offsetof(Header, id);
        const size_t want_len = std::min(identity.size(), room);
        const bool same = H->version == kVersion && H->slot_size == sizeof(Slot) &&
                          H->id_hi == hi && H->id_lo == lo && H->id_len == want_len &&
                          std::memcmp(H->id, identity.data(), want_len) == 0 &&
                          H->entry_bytes == g.entry_bytes && H->ckpt_bytes == g.ckpt_bytes &&
                          H->block_tokens == g.block_tokens && H->file_bytes == st.st_size &&
                          H->n_e > 0 && H->off_cpay + H->n_c * H->ckpt_bytes <= st.st_size;
        if (!same) {
            ::munmap(m, (size_t)st.st_size);
            RAD_WARN("shared prefix cache: %s was made for another model, build or KV layout; "
                     "it is left alone and the shared cache is off. Remove it to start over",
                     path_.c_str());
            return RAD_E_FORMAT;
        }
        base_ = static_cast<char*>(m);
        map_bytes_ = st.st_size;
        if (o.cap_bytes > 0 && o.cap_bytes / 2 > map_bytes_)
            RAD_WARN("shared prefix cache: %s is %s, the size it was made with, not the %s asked "
                     "for; remove it while no engine has it open to resize", path_.c_str(),
                     humanb(map_bytes_).c_str(), humanb(o.cap_bytes).c_str());
        RAD_INFO("shared prefix cache: joined %s, %s: %lld of %lld entries and %lld of %lld "
                 "snapshot(s) held", path_.c_str(), humanb(map_bytes_).c_str(),
                 (long long)H->ready_e, (long long)H->n_e, (long long)H->ready_c,
                 (long long)H->n_c);
        if (H->ttl_ns != o.ttl_ns || H->fresh_ns != o.fresh_ns ||
            H->evict_sample != std::clamp(o.evict_sample, 1, 4096))
            RAD_INFO("shared prefix cache: %s keeps the policy it was made with (ttl %llu s, "
                     "just-used guard %llu ms, eviction sample %lld), not this engine's (ttl "
                     "%llu s, guard %llu ms, sample %d); rad-pshare policy changes it for "
                     "every engine", path_.c_str(), (unsigned long long)(H->ttl_ns / 1000000000ull),
                     (unsigned long long)(H->fresh_ns / 1000000ull), (long long)H->evict_sample,
                     (unsigned long long)(o.ttl_ns / 1000000000ull),
                     (unsigned long long)(o.fresh_ns / 1000000ull), o.evict_sample);
    }
    hdr_ = reinterpret_cast<Header*>(base_);
    geo_ = g;
    n_e_ = hdr_->n_e;
    n_c_ = hdr_->n_c;
    fd_ = fd;
    closer.keep = true;
    return RAD_OK;
}

/* ------------------------------------------------------------------ the index */

SharedPrefixStore::Table SharedPrefixStore::table(bool ckpt) const {
    Table t;
    Header* h = hdr_;
    if (ckpt) {
        t.idx = reinterpret_cast<uint32_t*>(base_ + h->off_cidx);
        t.idx_n = h->idx_c;
        t.slots = reinterpret_cast<Slot*>(base_ + h->off_cslot);
        t.n = h->n_c;
        t.pay = base_ + h->off_cpay;
        t.pay_bytes = h->ckpt_bytes;
        t.hand = &h->hand_c; t.used = &h->used_c; t.ready = &h->ready_c;
        t.evicted = &h->ckpt_evictions;
        t.sticky = &h->sticky_c;
    } else {
        t.idx = reinterpret_cast<uint32_t*>(base_ + h->off_eidx);
        t.idx_n = h->idx_e;
        t.slots = reinterpret_cast<Slot*>(base_ + h->off_eslot);
        t.n = h->n_e;
        t.pay = base_ + h->off_epay;
        t.pay_bytes = h->entry_bytes;
        t.tok = reinterpret_cast<int32_t*>(base_ + h->off_etok);
        t.hand = &h->hand_e; t.used = &h->used_e; t.ready = &h->ready_e;
        t.evicted = &h->evictions;
        t.sticky = &h->sticky_e;
    }
    return t;
}

static inline int64_t home_of(const BlockHash& k, int64_t idx_n) {
    return (int64_t)((k.lo ^ (k.hi * 0x9e3779b97f4a7c15ull)) & (uint64_t)(idx_n - 1));
}

int32_t SharedPrefixStore::idx_find(const Table& t, const BlockHash& key) const {
    if (t.idx_n <= 0) return -1;
    const int64_t mask = t.idx_n - 1;
    for (int64_t i = home_of(key, t.idx_n), n = 0; n < t.idx_n; i = (i + 1) & mask, ++n) {
        const uint32_t v = t.idx[i];
        if (v == 0) return -1;
        /* A word that names no slot is damage; it is not followed. */
        if ((int64_t)v > t.n) return -1;
        if (t.slots[v - 1].key == key) return (int32_t)(v - 1);
    }
    return -1;
}

void SharedPrefixStore::idx_insert(const Table& t, const BlockHash& key, int32_t slot) {
    const int64_t mask = t.idx_n - 1;
    for (int64_t i = home_of(key, t.idx_n), n = 0; n < t.idx_n; i = (i + 1) & mask, ++n) {
        if (t.idx[i] == 0) { t.idx[i] = (uint32_t)slot + 1; return; }
    }
}

void SharedPrefixStore::idx_erase(const Table& t, const BlockHash& key) {
    const int64_t mask = t.idx_n - 1;
    int64_t i = home_of(key, t.idx_n);
    for (int64_t n = 0;; i = (i + 1) & mask, ++n) {
        const uint32_t v = t.idx[i];
        if (v == 0 || n >= t.idx_n || (int64_t)v > t.n) return;
        if (t.slots[v - 1].key == key) break;
    }
    /* Backward shift: every later word of the run moves into the hole unless its home lies
     * cyclically after the hole, so no lookup ever meets an empty word before its key. */
    for (int64_t j = i;;) {
        j = (j + 1) & mask;
        const uint32_t v = t.idx[j];
        if (v == 0) break;
        if ((int64_t)v > t.n) break;
        const int64_t k = home_of(t.slots[v - 1].key, t.idx_n);
        const bool stays = i <= j ? (i < k && k <= j) : (i < k || k <= j);
        if (stays) continue;
        t.idx[i] = v;
        i = j;
    }
    t.idx[i] = 0;
}

void SharedPrefixStore::rebuild(const Table& t) {
    if (t.idx_n <= 0) return;
    std::memset(t.idx, 0, (size_t)t.idx_n * sizeof(uint32_t));
    int64_t used = 0, ready = 0, sticky = 0;
    for (int64_t s = 0; s < t.n; ++s) {
        Slot& S = t.slots[s];
        if (S.state == kReady) {
            /* Two slots under one key: the update that died was storing the second. */
            if (idx_find(t, S.key) >= 0) {
                S.state = kFree;
                S.flags = 0;
                S.gen.fetch_add(1, std::memory_order_acq_rel);
                continue;
            }
            idx_insert(t, S.key, (int32_t)s);
            ++used; ++ready;
            if (S.flags & kKept) ++sticky;
        } else if (S.state == kWriting) {
            S.flags = 0;
            ++used;     /* its writer finishes it or take_slot reclaims it */
        } else {
            S.state = kFree;
            S.flags = 0;
        }
    }
    *t.used = used;
    *t.ready = ready;
    *t.sticky = sticky;
    if (*t.hand < 0 || *t.hand >= t.n) *t.hand = 0;
}

void SharedPrefixStore::recover() {
    rebuild(table(false));
    if (hdr_->n_c > 0) rebuild(table(true));
    ++hdr_->rebuilds;
    RAD_WARN("shared prefix cache: %s was left mid-update by a process that died; its index was "
             "rebuilt from %lld entries and %lld snapshot(s)", path_.c_str(),
             (long long)hdr_->ready_e, (long long)hdr_->ready_c);
}

bool SharedPrefixStore::expired(const Slot& s, uint64_t now) const {
    const uint64_t ttl = hdr_->ttl_ns;
    if (s.flags & kKept) return false;
    return ttl > 0 && now > s.used_ns && now - s.used_ns > ttl;
}

/* A slot for a new object: a free one, else the least valuable of a sample (expired first, then
 * the least recently used, and among slots used at the same moment the deepest, as the host tier
 * orders its own). -1 when everything sampled is fresh or being written. */
int32_t SharedPrefixStore::take_slot(const Table& t, uint64_t now) {
    if (t.n <= 0) return -1;
    if (*t.used < t.n) {
        for (int64_t k = 0; k < t.n; ++k) {
            const int64_t s = (*t.hand + k) % t.n;
            if (t.slots[s].state != kFree) continue;
            *t.hand = (s + 1) % t.n;
            return (int32_t)s;
        }
        *t.used = t.n;    /* the count had drifted; fall through to eviction */
    }
    int64_t best = -1;
    bool best_dead = false;
    const int64_t sample = std::min<int64_t>(std::clamp<int64_t>(hdr_->evict_sample, 1, 4096), t.n);
    const uint64_t fresh = hdr_->fresh_ns;
    /* Kept slots are passed over without using up the sample: a kept prompt is a run of slots
     * far longer than one, and a hand inside the run would otherwise find nothing to give up
     * and refuse the put, once for every sample's worth of the run. */
    int64_t seen = 0, k = 0;
    for (; k < t.n && seen < sample; ++k) {
        const int64_t s = (*t.hand + k) % t.n;
        const Slot& S = t.slots[s];
        if (S.state == kReady && (S.flags & kKept)) continue;
        ++seen;
        if (S.state == kWriting) {
            if (now > S.used_ns && now - S.used_ns > kStaleWriteNs) { best = s; best_dead = true; break; }
            continue;
        }
        if (S.state != kReady) { best = s; best_dead = true; break; }
        if (expired(S, now)) { best = s; best_dead = true; break; }
        if (fresh > 0 && (now <= S.used_ns || now - S.used_ns < fresh)) continue;
        if (best < 0) { best = s; continue; }
        const Slot& B = t.slots[best];
        if (S.used_ns < B.used_ns || (S.used_ns == B.used_ns && S.depth > B.depth)) best = s;
    }
    *t.hand = (*t.hand + std::max<int64_t>(k, 1)) % t.n;
    if (best < 0) return -1;
    (void)best_dead;
    Slot& V = t.slots[best];
    if (V.state == kReady) {
        idx_erase(t, V.key);
        --*t.ready;
        ++*t.evicted;
    }
    if (V.state != kFree) --*t.used;
    V.state = kFree;
    V.flags = 0;
    V.gen.fetch_add(1, std::memory_order_acq_rel);
    return (int32_t)best;
}

/* ------------------------------------------------------------------ put and read */

SharedPrefixStore::Put SharedPrefixStore::put(bool ckpt, const BlockHash& key,
                                              const BlockHash& parent,
                                              const int32_t* tokens, const void* bytes,
                                              uint64_t sum_v, uint64_t lin, int64_t depth,
                                              uint8_t n_children) {
    if (!enabled() || !bytes) return Put::Refused;
    const Table t = table(ckpt);
    if (t.n <= 0) return Put::Refused;
    /* What is already under the key: the same object, or another engine's bytes for it. A
     * snapshot is the same when it was computed over the same lineage. */
    auto same = [&](const Slot& S) { return ckpt ? S.lin == lin : S.sum == sum_v; };
    int32_t slot = -1;
    uint64_t g = 0;
    {
        Lock lk(this);
        const uint64_t now = now_ns();
        const int32_t have = idx_find(t, key);
        if (have >= 0) {
            Slot& S = t.slots[have];
            if (!expired(S, now)) {
                if (same(S)) { S.used_ns = now; return Put::Exists; }
                ++hdr_->differs;
                return Put::Differs;
            }
            /* Expired: nothing reads it any more (find and read treat it as a miss), so the new
             * bytes replace it. */
            idx_erase(t, key);
            S.state = kFree;
            S.flags = 0;
            S.gen.fetch_add(1, std::memory_order_acq_rel);
            --*t.ready; --*t.used;
        }
        slot = take_slot(t, now);
        if (slot < 0) return Put::Refused;
        Slot& S = t.slots[slot];
        S.key = key;
        S.parent = parent;
        S.flags = 0;
        S.state = kWriting;
        S.used_ns = now;
        g = S.gen.fetch_add(1, std::memory_order_acq_rel) + 1;
        ++*t.used;
    }
    /* The payload, outside the lock: the slot is Writing, which no reader copies and no other
     * writer takes until it is stale. */
    if (t.tok && tokens)
        std::memcpy(t.tok + (int64_t)slot * geo_.block_tokens, tokens,
                    (size_t)geo_.block_tokens * sizeof(int32_t));
    std::memcpy(t.pay + (int64_t)slot * t.pay_bytes, bytes, (size_t)t.pay_bytes);
    {
        Lock lk(this);
        Slot& S = t.slots[slot];
        /* Reclaimed as stale while this thread was descheduled: the slot is another object's. */
        if (S.gen.load(std::memory_order_acquire) != g || S.state != kWriting || S.key != key)
            return Put::Refused;
        const int32_t have = idx_find(t, key);
        if (have >= 0) {
            /* Another engine stored the key meanwhile; theirs stays. */
            const bool eq = same(t.slots[have]);
            S.state = kFree;
            S.flags = 0;
            S.gen.fetch_add(1, std::memory_order_acq_rel);
            --*t.used;
            if (!eq) ++hdr_->differs;
            return eq ? Put::Exists : Put::Differs;
        }
        S.sum = sum_v;
        S.lin = lin;
        S.depth = depth;
        S.n_children = n_children;
        S.used_ns = S.made_ns = now_ns();
        S.state = kReady;
        if (ckpt) {
            /* Over a kept entry of its lineage: the chain is kept to be hit, and on a model
             * with snapshots a hit ends on one. */
            const Table te = table(false);
            const int32_t e = idx_find(te, key);
            if (e >= 0 && te.slots[e].state == kReady && (te.slots[e].flags & kKept) &&
                te.slots[e].lin == lin) {
                S.flags = kKept;
                ++*t.sticky;
                /* As restick would have counted it, so the save on disk gains it too. */
                hdr_->pins_sig += mix64(key.hi ^ mix64(key.lo ^ lin ^ 0x636bull));
                ++hdr_->pins_gen;
                hdr_->pins_change_ns = S.made_ns;
            }
        }
        S.gen.fetch_add(1, std::memory_order_acq_rel);
        idx_insert(t, key, slot);
        ++*t.ready;
        ++(ckpt ? hdr_->ckpt_puts : hdr_->entry_puts);
        if (!ckpt && hdr_->pins > 0) {
            /* A pin that keeps nothing yet may be this chain's; one that keeps a shallower end
             * takes a deeper one when it comes. */
            bool due = hdr_->pins_open > 0;
            const Pin* P = pin_table();
            for (int64_t i = 0; i < kPinCap && !due; ++i)
                for (uint32_t k = 0; k < P[i].n && !due; ++k) due = P[i].key[k] == key;
            if (due) hdr_->restick_due.store(1, std::memory_order_relaxed);
        }
        const uint64_t now = now_ns();
        if (hdr_->restick_due.load(std::memory_order_relaxed) &&
            (now < hdr_->restick_ns || now - hdr_->restick_ns > kRestickNs))
            restick();
    }
    return Put::Stored;
}

SharedPrefixStore::Put SharedPrefixStore::put_entry(const BlockHash& key, const BlockHash& parent,
                                                    const int32_t* tokens, const void* bytes,
                                                    uint64_t sum_v, uint64_t lin, int64_t depth,
                                                    uint8_t n_children) {
    if (!tokens) return Put::Refused;
    return put(false, key, parent, tokens, bytes, sum_v, lin, depth, n_children);
}

SharedPrefixStore::Put SharedPrefixStore::put_ckpt(const BlockHash& prefix, int64_t pos,
                                                   uint64_t lin, const void* bytes) {
    if (!enabled() || n_c_ <= 0 || !bytes) return Put::Refused;
    return put(true, prefix, BlockHash{}, nullptr, bytes, sum(bytes, (size_t)geo_.ckpt_bytes), lin,
               pos, 0);
}

bool SharedPrefixStore::read(bool ckpt, const BlockHash& key, void* dst, uint64_t want_sum,
                             uint64_t want_lin, Meta* out) {
    if (!enabled() || !dst) return false;
    const Table t = table(ckpt);
    if (t.n <= 0) return false;
    int32_t slot = -1;
    uint64_t g = 0;
    Meta m;
    {
        Lock lk(this);
        const uint64_t now = now_ns();
        slot = idx_find(t, key);
        if (slot < 0) return false;
        Slot& S = t.slots[slot];
        if (S.state != kReady || expired(S, now)) return false;
        if (want_sum != 0 && S.sum != want_sum) return false;
        if (want_lin != 0 && S.lin != want_lin) return false;
        g = S.gen.load(std::memory_order_acquire);
        m.sum = S.sum; m.lin = S.lin; m.depth = S.depth; m.n_children = S.n_children;
        S.used_ns = now;
        ++(ckpt ? hdr_->ckpt_reads : hdr_->entry_reads);
    }
    std::memcpy(dst, t.pay + (int64_t)slot * t.pay_bytes, (size_t)t.pay_bytes);
    /* The copy is taken only if no writer was given the slot while it ran, and only if it is the
     * bytes that were stored. Either check alone would do for an honest file; the sum is what
     * stands between a damaged one and wrong text. */
    const bool held = t.slots[slot].gen.load(std::memory_order_acquire) == g;
    if (!held || sum(dst, (size_t)t.pay_bytes) != m.sum) {
        hdr_->bad_reads.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (out) *out = m;
    return true;
}

bool SharedPrefixStore::read_entry(const BlockHash& key, void* dst, uint64_t want_sum, Meta* out) {
    return read(false, key, dst, want_sum, 0, out);
}

bool SharedPrefixStore::read_ckpt(const BlockHash& prefix, void* dst, uint64_t want_lin,
                                  int64_t* pos_out) {
    Meta m;
    if (!read(true, prefix, dst, 0, want_lin, &m)) return false;
    if (pos_out) *pos_out = m.depth;
    return true;
}

bool SharedPrefixStore::find(const BlockHash& key, Meta* out) {
    if (!enabled()) return false;
    const Table t = table(false);
    Lock lk(this);
    const int32_t s = idx_find(t, key);
    if (s < 0) return false;
    const Slot& S = t.slots[s];
    if (S.state != kReady || expired(S, now_ns())) return false;
    if (out) {
        *out = Meta{};
        out->sum = S.sum; out->lin = S.lin; out->depth = S.depth; out->n_children = S.n_children;
    }
    return true;
}

int64_t SharedPrefixStore::find_run(const BlockHash* keys, int64_t n, const int32_t* tokens,
                                    std::vector<Meta>* out) {
    if (out) out->clear();
    if (!enabled() || !keys || n <= 0) return 0;
    const Table te = table(false);
    const Table tc = table(true);
    Lock lk(this);
    const uint64_t now = now_ns();
    int64_t i = 0;
    for (; i < n; ++i) {
        const int32_t s = idx_find(te, keys[i]);
        if (s < 0) break;
        Slot& S = te.slots[s];
        if (S.state != kReady || expired(S, now)) break;
        /* The key is a 128-bit chained hash; the token compare makes a wrong hit impossible
         * rather than improbable, as the private cache's does. */
        if (tokens && std::memcmp(te.tok + (int64_t)s * geo_.block_tokens,
                                  tokens + i * geo_.block_tokens,
                                  (size_t)geo_.block_tokens * sizeof(int32_t)) != 0)
            break;
        S.used_ns = now;
        Meta m;
        m.sum = S.sum; m.lin = S.lin; m.depth = S.depth; m.n_children = S.n_children;
        if (tc.n > 0) {
            const int32_t c = idx_find(tc, keys[i]);
            if (c >= 0 && tc.slots[c].state == kReady && !expired(tc.slots[c], now)) {
                m.has_ckpt = true;
                m.ck_lin = tc.slots[c].lin;
                m.ck_pos = tc.slots[c].depth;
                tc.slots[c].used_ns = now;
            }
        }
        if (out) out->push_back(m);
    }
    return i;
}

/* ------------------------------------------------------------------ prompts */

int64_t SharedPrefixStore::held_run(const BlockHash* keys, int64_t n, const int32_t* tokens) {
    if (!enabled() || !keys || n <= 0) return -1;
    const Table te = table(false);
    Lock lk(this);
    const uint64_t now = now_ns();
    int64_t i = 0;
    for (; i < n; ++i) {
        const int32_t s = idx_find(te, keys[i]);
        if (s < 0) break;
        const Slot& S = te.slots[s];
        if (S.state != kReady || expired(S, now)) break;
        if (tokens && std::memcmp(te.tok + (int64_t)s * geo_.block_tokens,
                                  tokens + i * geo_.block_tokens,
                                  (size_t)geo_.block_tokens * sizeof(int32_t)) != 0)
            break;
    }
    return i - 1;
}

/* Kept is, for every pin, each block from the deepest of its ends whose chain the file holds
 * whole down to the chain's first, and the snapshots of the chain's lineage on them. Recomputed
 * whole: chains share their starts, so taking one pin away cannot tell on its own which blocks
 * another still holds. */
void SharedPrefixStore::restick() {
    const Table te = table(false);
    const Table tc = table(true);
    const uint64_t now = now_ns();
    /* Held: there, and either kept until now (kept slots do not expire) or not expired. */
    auto held = [&](const Slot& S) {
        return S.state == kReady && ((S.flags & kKept) || !expired(S, now));
    };
    Pin* P = pin_table();
    int64_t used = 0, open = 0;
    for (int64_t i = 0; i < kPinCap; ++i) {
        if (P[i].n == 0) continue;
        ++used;
        bool kept = false;
        for (uint32_t k = 0; k < P[i].n && k < 3 && !kept; ++k) {
            const int32_t end = idx_find(te, P[i].key[k]);
            if (end < 0 || !held(te.slots[end])) continue;
            /* Whole, or it is not kept: blocks above a gap cannot be hit. */
            bool whole = false;
            int64_t want = te.slots[end].depth;
            for (int32_t at = end; at >= 0;) {
                const Slot& S = te.slots[at];
                if (!held(S) || S.depth != want) break;
                if (S.depth == 0 || (S.flags & kMark)) { whole = true; break; }
                --want;
                at = idx_find(te, S.parent);
            }
            if (!whole) continue;
            for (int32_t at = end; at >= 0;) {
                Slot& S = te.slots[at];
                if (S.flags & kMark) break;      /* the rest is another pin's, marked already */
                S.flags |= kMark;
                if (tc.n > 0) {
                    const int32_t c = idx_find(tc, S.key);
                    if (c >= 0 && held(tc.slots[c]) && tc.slots[c].lin == S.lin)
                        tc.slots[c].flags |= kMark;
                }
                at = S.depth > 0 ? idx_find(te, S.parent) : -1;
            }
            kept = true;
        }
        if (!kept) ++open;
    }
    uint64_t sig = 0;
    int64_t n[2] = { 0, 0 };
    for (const bool ck : { false, true }) {
        const Table t = ck ? tc : te;
        for (int64_t s = 0; s < t.n; ++s) {
            Slot& S = t.slots[s];
            if (S.state == kReady && (S.flags & kMark)) {
                S.flags = kKept;
                ++n[ck];
                sig += mix64(S.key.hi ^ mix64(S.key.lo ^ S.lin ^ (ck ? 0x636bull : 0)));
            } else {
                S.flags = 0;
            }
        }
    }
    hdr_->sticky_e = n[0];
    hdr_->sticky_c = n[1];
    hdr_->pins = used;
    hdr_->pins_open = open;
    hdr_->restick_ns = now;
    hdr_->restick_due.store(0, std::memory_order_relaxed);
    if (sig != hdr_->pins_sig) {
        hdr_->pins_sig = sig;
        ++hdr_->pins_gen;
        hdr_->pins_change_ns = now;
    }
}

SharedPrefixStore::Sticky SharedPrefixStore::set_sticky(const PinSpec& spec, bool on,
                                                        bool pending, StickyResult* out) {
    if (out) *out = StickyResult{};
    if (!enabled() || spec.n < 1 || spec.n > 3) return Sticky::NotFound;
    const Table te = table(false);
    const Table tc = table(true);
    Lock lk(this);
    const uint64_t now = now_ns();
    Pin* P = pin_table();
    auto held = [&](const Slot& S) { return S.state == kReady && !expired(S, now); };
    /* The deepest end whose chain is whole, and what the chain is. */
    StickyResult r;
    r.id = spec.key[0];
    r.tokens = spec.tokens[0];
    bool any = false, whole = false;
    for (int k = 0; k < spec.n && !whole; ++k) {
        const int32_t end = idx_find(te, spec.key[k]);
        if (end < 0 || !held(te.slots[end])) continue;
        any = true;
        StickyResult c;
        int64_t want = te.slots[end].depth;
        bool ok = false;
        for (int32_t at = end; at >= 0;) {
            const Slot& S = te.slots[at];
            if (!held(S) || S.depth != want) break;
            ++c.entries;
            if (tc.n > 0) {
                const int32_t ck = idx_find(tc, S.key);
                if (ck >= 0 && held(tc.slots[ck]) && tc.slots[ck].lin == S.lin) {
                    ++c.snapshots;
                    c.resume_tokens = std::max(c.resume_tokens, tc.slots[ck].depth);
                }
            }
            if (S.depth == 0) { ok = true; break; }
            --want;
            at = idx_find(te, S.parent);
        }
        if (!ok) continue;
        whole = true;
        r.entries = c.entries; r.snapshots = c.snapshots;
        r.tokens = (te.slots[end].depth + 1) * geo_.block_tokens;
        r.resume_tokens = tc.n > 0 ? c.resume_tokens : r.tokens;
    }
    /* The pin there already: any end in common. */
    int64_t row = -1, free_row = -1;
    for (int64_t i = 0; i < kPinCap; ++i) {
        if (P[i].n == 0) { if (free_row < 0) free_row = i; continue; }
        for (uint32_t a = 0; a < P[i].n && row < 0; ++a)
            for (int b = 0; b < spec.n && row < 0; ++b)
                if (P[i].key[a] == spec.key[b]) row = i;
        if (row >= 0) break;
    }
    if (!on) {
        if (row < 0) return Sticky::NotFound;
        r.id = P[row].key[0];
        std::memset(static_cast<void*>(&P[row]), 0, sizeof(Pin));
        ++hdr_->pins_gen;
        hdr_->pins_change_ns = now;
        restick();
        r.sticky_entries = hdr_->sticky_e;
        r.sticky_ckpts = hdr_->sticky_c;
        if (out) *out = r;
        return Sticky::Done;
    }
    if (!whole && !pending) return any ? Sticky::Incomplete : Sticky::NotFound;
    if (row < 0) {
        if (free_row < 0) return Sticky::Full;
        row = free_row;
        Pin n{};
        for (int k = 0; k < spec.n; ++k) { n.key[k] = spec.key[k]; n.tokens[k] = spec.tokens[k]; }
        n.n = (uint32_t)spec.n;
        n.made_ns = now;
        std::memcpy(static_cast<void*>(&P[row]), &n, sizeof(Pin));
        ++hdr_->pins_gen;
        hdr_->pins_change_ns = now;
        restick();
        /* A file that is all kept takes nothing new, and every engine's exports stop. */
        if (hdr_->sticky_e * 4 > te.n * 3 || (tc.n > 0 && hdr_->sticky_c * 4 > tc.n * 3)) {
            std::memset(static_cast<void*>(&P[row]), 0, sizeof(Pin));
            restick();
            return Sticky::TooMany;
        }
    } else {
        restick();
    }
    r.id = P[row].key[0];
    r.sticky_entries = hdr_->sticky_e;
    r.sticky_ckpts = hdr_->sticky_c;
    if (out) *out = r;
    return whole ? Sticky::Done : Sticky::Pending;
}

std::vector<SharedPrefixStore::PinInfo> SharedPrefixStore::pins() {
    std::vector<PinInfo> v;
    if (!enabled()) return v;
    const Table te = table(false);
    const Table tc = table(true);
    Lock lk(this);
    const uint64_t now = now_ns();
    const Pin* P = pin_table();
    for (int64_t i = 0; i < kPinCap; ++i) {
        if (P[i].n == 0) continue;
        PinInfo o;
        o.id = P[i].key[0];
        o.tokens = P[i].tokens[0];
        o.age_s = now > P[i].made_ns ? (double)(now - P[i].made_ns) * 1e-9 : 0.0;
        for (uint32_t k = 0; k < P[i].n && !o.kept; ++k) {
            const int32_t end = idx_find(te, P[i].key[k]);
            if (end < 0 || te.slots[end].state != kReady || !(te.slots[end].flags & kKept)) continue;
            o.kept = true;
            o.kept_tokens = (te.slots[end].depth + 1) * geo_.block_tokens;
            for (int32_t at = end; at >= 0;) {
                const Slot& S = te.slots[at];
                if (S.state != kReady) break;
                ++o.entries;
                if (tc.n > 0) {
                    const int32_t c = idx_find(tc, S.key);
                    if (c >= 0 && tc.slots[c].state == kReady && (tc.slots[c].flags & kKept) &&
                        tc.slots[c].lin == S.lin) {
                        ++o.snapshots;
                        o.resume_tokens = std::max(o.resume_tokens, tc.slots[c].depth);
                    }
                }
                at = S.depth > 0 ? idx_find(te, S.parent) : -1;
            }
            if (tc.n <= 0) o.resume_tokens = o.kept_tokens;
        }
        v.push_back(o);
    }
    return v;
}

SharedPrefixStore::Drop SharedPrefixStore::drop(const BlockHash& id, int64_t* entries_out,
                                                int64_t* ckpts_out) {
    if (entries_out) *entries_out = 0;
    if (ckpts_out) *ckpts_out = 0;
    if (!enabled()) return Drop::NotFound;
    const Table te = table(false);
    const Table tc = table(true);
    Lock lk(this);
    const int32_t end = idx_find(te, id);
    if (end < 0 || te.slots[end].state != kReady) return Drop::NotFound;
    if (te.slots[end].flags & kKept) return Drop::Kept;
    /* The chain, and how many blocks follow each of its blocks. */
    std::vector<int32_t> chain;
    std::unordered_map<BlockHash, int32_t, BlockHashHash> kids;
    for (int32_t at = end; at >= 0;) {
        const Slot& S = te.slots[at];
        if (S.state != kReady) break;
        chain.push_back(at);
        kids.emplace(S.key, 0);
        at = S.depth > 0 ? idx_find(te, S.parent) : -1;
    }
    for (int64_t s = 0; s < te.n; ++s) {
        const Slot& S = te.slots[s];
        if (S.state != kReady || S.depth <= 0) continue;
        auto k = kids.find(S.parent);
        if (k != kids.end()) ++k->second;
    }
    if (kids[id] > 0) return Drop::HasChildren;
    int64_t ne = 0, nc = 0;
    for (size_t i = 0; i < chain.size(); ++i) {
        Slot& S = te.slots[chain[i]];
        /* Another prompt runs through this block, or a pin keeps it: the rest stays. */
        if ((S.flags & kKept) || kids[S.key] > (i == 0 ? 0 : 1)) break;
        if (tc.n > 0) {
            const int32_t c = idx_find(tc, S.key);
            if (c >= 0 && tc.slots[c].state == kReady && !(tc.slots[c].flags & kKept)) {
                idx_erase(tc, S.key);
                tc.slots[c].state = kFree;
                tc.slots[c].flags = 0;
                tc.slots[c].gen.fetch_add(1, std::memory_order_acq_rel);
                --*tc.ready; --*tc.used;
                ++nc;
            }
        }
        idx_erase(te, S.key);
        S.state = kFree;
        S.flags = 0;
        S.gen.fetch_add(1, std::memory_order_acq_rel);
        --*te.ready; --*te.used;
        ++ne;
    }
    if (entries_out) *entries_out = ne;
    if (ckpts_out) *ckpts_out = nc;
    return Drop::Done;
}

void SharedPrefixStore::maintain(bool force) {
    if (!enabled()) return;
    const uint64_t now = now_ns();
    if (hdr_->restick_due.load(std::memory_order_relaxed) &&
        (force || now < hdr_->restick_ns || now - hdr_->restick_ns > kRestickNs)) {
        Lock lk(this);
        if (hdr_->restick_due.load(std::memory_order_relaxed)) restick();
    }
    if (autosave_.empty() || hdr_->pins_gen == hdr_->saved_gen ||
        saver_busy_.load(std::memory_order_acquire))
        return;
    if (now < hdr_->pins_change_ns || now - hdr_->pins_change_ns < kSaveQuietNs) return;
    uint64_t gen = 0;
    {
        Lock lk(this);
        if (hdr_->pins_gen == hdr_->saved_gen) return;
        if (hdr_->saving_ns != 0 && now > hdr_->saving_ns && now - hdr_->saving_ns < kSaveStaleNs)
            return;                                  /* another engine is at it */
        hdr_->saving_ns = now;
        gen = hdr_->pins_gen;
    }
    if (saver_.joinable()) saver_.join();
    saver_busy_.store(true, std::memory_order_release);
    saver_ = std::thread([this, gen] { save_claimed(gen); });
}

void SharedPrefixStore::save_claimed(uint64_t gen) {
    SaveStats st;
    const uint64_t t0 = rad_mono_ns();
    const int rc = save(autosave_, true, &st);
    {
        Lock lk(this);
        /* A failed save is not tried again until the pins next change: a full disk would
         * otherwise be written to every tick. */
        hdr_->saved_gen = gen;
        hdr_->saving_ns = 0;
    }
    if (rc == RAD_OK)
        RAD_INFO("shared prefix cache: saved %lld pin(s), %lld kept entries and %lld snapshot(s), "
                 "%s in %.1f s (%s)", (long long)st.pins, (long long)st.entries,
                 (long long)st.ckpts, humanb(st.bytes).c_str(),
                 (double)(rad_mono_ns() - t0) * 1e-9, autosave_.c_str());
    else
        RAD_WARN("shared prefix cache: could not save the pinned prompts to %s: %s",
                 autosave_.c_str(), std::strerror(errno));
    saver_busy_.store(false, std::memory_order_release);
}

void SharedPrefixStore::set_autosave(const std::string& path) { autosave_ = path; }

/* ------------------------------------------------------------------ on disk */

namespace {
struct SaveHead {
    uint64_t magic;
    uint32_t version, id_len;
    int64_t  entry_bytes, ckpt_bytes, block_tokens;
};
struct SaveRec {
    uint32_t kind;       /* 1 entry, 2 snapshot, 3 pin, 0 end */
    uint32_t n_children;
    BlockHash key, parent;
    uint64_t sum, lin;
    int64_t  depth;
};
bool write_all(int fd, const void* p, size_t n) {
    const char* b = static_cast<const char*>(p);
    while (n > 0) {
        const ssize_t w = ::write(fd, b, n);
        if (w < 0) { if (errno == EINTR) continue; return false; }
        b += w; n -= (size_t)w;
    }
    return true;
}
bool read_all(int fd, void* p, size_t n) {
    char* b = static_cast<char*>(p);
    while (n > 0) {
        const ssize_t r = ::read(fd, b, n);
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) { errno = EIO; return false; }
        b += r; n -= (size_t)r;
    }
    return true;
}
}  // namespace

int SharedPrefixStore::save(const std::string& path, bool kept_only, SaveStats* out) {
    if (out) *out = SaveStats{};
    if (!enabled() || path.empty()) return RAD_E_INVAL;
    struct Want { int32_t slot; uint64_t gen; int64_t depth; };
    std::vector<Want> we, wc;
    std::vector<Pin> pins;
    std::string identity;
    {
        Lock lk(this);
        const uint64_t now = now_ns();
        identity.assign(hdr_->id, hdr_->id_len);
        for (const bool ck : { false, true }) {
            const Table t = table(ck);
            for (int64_t s = 0; s < t.n; ++s) {
                const Slot& S = t.slots[s];
                if (S.state != kReady || expired(S, now)) continue;
                if (kept_only && !(S.flags & kKept)) continue;
                (ck ? wc : we).push_back({ (int32_t)s, S.gen.load(std::memory_order_relaxed),
                                           S.depth });
            }
        }
        const Pin* P = pin_table();
        for (int64_t i = 0; i < kPinCap; ++i)
            if (P[i].n != 0) pins.push_back(P[i]);
    }
    /* A chain's first blocks first, so a load that runs out of room has kept what can be hit. */
    std::stable_sort(we.begin(), we.end(), [](const Want& a, const Want& b) { return a.depth < b.depth; });
    const std::string tmp = path + ".tmp";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return RAD_E_IO;
    SaveStats st;
    bool ok = true;
    SaveHead h{};
    h.magic = kSaveMagic; h.version = 1; h.id_len = (uint32_t)identity.size();
    h.entry_bytes = geo_.entry_bytes; h.ckpt_bytes = geo_.ckpt_bytes; h.block_tokens = geo_.block_tokens;
    ok = write_all(fd, &h, sizeof h) && write_all(fd, identity.data(), identity.size());
    std::vector<char> buf((size_t)std::max(geo_.entry_bytes, geo_.ckpt_bytes));
    std::vector<int32_t> toks((size_t)geo_.block_tokens);
    for (const bool ck : { false, true }) {
        const Table t = table(ck);
        for (const Want& w : ck ? wc : we) {
            if (!ok) break;
            SaveRec r{};
            {
                Lock lk(this);
                const Slot& S = t.slots[w.slot];
                if (S.state != kReady || S.gen.load(std::memory_order_relaxed) != w.gen) {
                    ++st.skipped;
                    continue;
                }
                r.kind = ck ? 2 : 1; r.n_children = S.n_children;
                r.key = S.key; r.parent = S.parent; r.sum = S.sum; r.lin = S.lin; r.depth = S.depth;
                if (!ck)
                    std::memcpy(toks.data(), t.tok + (int64_t)w.slot * geo_.block_tokens,
                                toks.size() * sizeof(int32_t));
            }
            std::memcpy(buf.data(), t.pay + (int64_t)w.slot * t.pay_bytes, (size_t)t.pay_bytes);
            if (t.slots[w.slot].gen.load(std::memory_order_acquire) != w.gen ||
                sum(buf.data(), (size_t)t.pay_bytes) != r.sum) {
                ++st.skipped;
                continue;
            }
            ok = write_all(fd, &r, sizeof r) &&
                 (ck || write_all(fd, toks.data(), toks.size() * sizeof(int32_t))) &&
                 write_all(fd, buf.data(), (size_t)t.pay_bytes);
            ++(ck ? st.ckpts : st.entries);
            st.bytes += t.pay_bytes;
        }
    }
    for (const Pin& p : pins) {
        if (!ok) break;
        SaveRec r{};
        r.kind = 3;
        ok = write_all(fd, &r, sizeof r) && write_all(fd, &p, sizeof p);
        ++st.pins;
    }
    SaveRec end{};
    end.sum = kSaveEnd;
    ok = ok && write_all(fd, &end, sizeof end) && ::fsync(fd) == 0;
    const int e = errno;
    ::close(fd);
    if (!ok || ::rename(tmp.c_str(), path.c_str()) != 0) {
        const int e2 = ok ? errno : e;
        ::unlink(tmp.c_str());
        errno = e2;
        return RAD_E_IO;
    }
    if (out) *out = st;
    return RAD_OK;
}

int SharedPrefixStore::load(const std::string& path, SaveStats* out) {
    if (out) *out = SaveStats{};
    if (!enabled() || path.empty()) return RAD_E_INVAL;
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return RAD_E_IO;
    struct Closer { int fd; ~Closer() { ::close(fd); } } closer{ fd };
    SaveHead h{};
    if (!read_all(fd, &h, sizeof h) || h.magic != kSaveMagic || h.version != 1 ||
        h.id_len > (uint32_t)kHeaderBytes)
        return RAD_E_FORMAT;
    std::string identity(h.id_len, '\0');
    if (!read_all(fd, identity.data(), identity.size())) return RAD_E_FORMAT;
    std::string mine;
    {
        Lock lk(this);
        mine.assign(hdr_->id, hdr_->id_len);
    }
    /* The header keeps as much of the identity as it has room for; compare that much. */
    if (identity.compare(0, mine.size(), mine) != 0 || h.entry_bytes != geo_.entry_bytes ||
        h.ckpt_bytes != geo_.ckpt_bytes || h.block_tokens != geo_.block_tokens)
        return RAD_E_FORMAT;
    SaveStats st;
    std::vector<char> buf((size_t)std::max(geo_.entry_bytes, geo_.ckpt_bytes));
    std::vector<int32_t> toks((size_t)geo_.block_tokens);
    std::vector<Pin> pins;
    bool ended = false;
    for (;;) {
        SaveRec r{};
        if (!read_all(fd, &r, sizeof r)) break;
        if (r.kind == 0) { ended = r.sum == kSaveEnd; break; }
        if (r.kind == 1) {
            if (!read_all(fd, toks.data(), toks.size() * sizeof(int32_t)) ||
                !read_all(fd, buf.data(), (size_t)geo_.entry_bytes))
                break;
            if (sum(buf.data(), (size_t)geo_.entry_bytes) != r.sum) { ++st.skipped; continue; }
            const Put p = put(false, r.key, r.parent, toks.data(), buf.data(), r.sum, r.lin,
                              r.depth, (uint8_t)r.n_children);
            if (p == Put::Stored || p == Put::Exists) { ++st.entries; st.bytes += geo_.entry_bytes; }
            else ++st.skipped;
        } else if (r.kind == 2) {
            if (geo_.ckpt_bytes <= 0 || !read_all(fd, buf.data(), (size_t)geo_.ckpt_bytes)) break;
            if (sum(buf.data(), (size_t)geo_.ckpt_bytes) != r.sum) { ++st.skipped; continue; }
            const Put p = put(true, r.key, BlockHash{}, nullptr, buf.data(), r.sum, r.lin,
                              r.depth, 0);
            if (p == Put::Stored || p == Put::Exists) { ++st.ckpts; st.bytes += geo_.ckpt_bytes; }
            else ++st.skipped;
        } else if (r.kind == 3) {
            Pin p{};
            if (!read_all(fd, &p, sizeof p)) break;
            if (p.n >= 1 && p.n <= 3) pins.push_back(p);
        } else {
            break;
        }
    }
    for (const Pin& p : pins) {
        PinSpec s;
        s.n = (int)p.n;
        for (uint32_t k = 0; k < p.n; ++k) { s.key[k] = p.key[k]; s.tokens[k] = p.tokens[k]; }
        const Sticky rc = set_sticky(s, true, true, nullptr);
        if (rc == Sticky::Done || rc == Sticky::Pending) ++st.pins;
        else ++st.skipped;
    }
    if (ended && path == autosave_) {
        Lock lk(this);
        hdr_->saved_gen = hdr_->pins_gen;      /* what is on disk is what was just put back */
    }
    if (out) *out = st;
    return ended ? RAD_OK : RAD_E_FORMAT;
}

SharedPrefixStore::Listing SharedPrefixStore::list(const ListOptions& o) {
    Listing L;
    if (!enabled()) return L;
    struct Row {
        BlockHash key, parent;
        uint64_t gen, lin, used_ns, made_ns;
        int64_t depth;
        int32_t slot;
        uint8_t flags;
        uint8_t kids = 0;        /* saturating */
        int32_t ck = -1;         /* index into cks: the snapshot of its lineage on it */
    };
    struct Ck { BlockHash key; uint64_t lin, used_ns; int64_t pos; };
    std::vector<Row> rows;
    std::vector<Ck> cks;
    uint64_t now = 0;
    {
        Lock lk(this);
        now = now_ns();
        const Table te = table(false);
        rows.reserve((size_t)std::max<int64_t>(hdr_->ready_e, 0));
        for (int64_t s = 0; s < te.n; ++s) {
            const Slot& S = te.slots[s];
            if (S.state != kReady || expired(S, now)) continue;
            Row r;
            r.key = S.key; r.parent = S.parent;
            r.gen = S.gen.load(std::memory_order_relaxed);
            r.lin = S.lin; r.used_ns = S.used_ns; r.made_ns = S.made_ns;
            r.depth = S.depth; r.slot = (int32_t)s; r.flags = S.flags;
            rows.push_back(r);
        }
        const Table tc = table(true);
        cks.reserve((size_t)std::max<int64_t>(hdr_->ready_c, 0));
        for (int64_t s = 0; s < tc.n; ++s) {
            const Slot& S = tc.slots[s];
            if (S.state != kReady || expired(S, now)) continue;
            cks.push_back({ S.key, S.lin, S.used_ns, S.depth });
        }
    }
    const int64_t bt = geo_.block_tokens;
    std::unordered_map<BlockHash, int32_t, BlockHashHash> at;
    at.reserve(rows.size() * 2);
    for (size_t i = 0; i < rows.size(); ++i) at.emplace(rows[i].key, (int32_t)i);
    for (size_t i = 0; i < cks.size(); ++i) {
        auto e = at.find(cks[i].key);
        if (e != at.end() && rows[(size_t)e->second].lin == cks[i].lin)
            rows[(size_t)e->second].ck = (int32_t)i;
    }
    std::vector<int32_t> up(rows.size(), -1);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].depth <= 0) continue;
        auto p = at.find(rows[i].parent);
        if (p == at.end() || rows[(size_t)p->second].depth != rows[i].depth - 1) continue;
        up[i] = p->second;
        if (rows[(size_t)p->second].kids < 255) ++rows[(size_t)p->second].kids;
    }
    struct Walked { Prompt p; uint64_t used = 0; int32_t end = -1, first = -1; };
    std::vector<Walked> found;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].kids != 0) continue;
        Walked w;
        Prompt& p = w.p;
        p.id = rows[i].key;
        p.tokens = (rows[i].depth + 1) * bt;
        p.sticky = (rows[i].flags & kKept) != 0;
        p.age_s = now > rows[i].made_ns ? (double)(now - rows[i].made_ns) * 1e-9 : 0.0;
        w.end = (int32_t)i;
        int32_t a = (int32_t)i;
        for (;; a = up[(size_t)a]) {
            const Row& r = rows[(size_t)a];
            ++p.entries;
            p.bytes += geo_.entry_bytes;
            w.used = std::max(w.used, r.used_ns);
            if (r.flags & kKept) ++p.sticky_entries;
            if (r.ck >= 0) {
                ++p.snapshots;
                p.bytes += geo_.ckpt_bytes;
                p.resume_tokens = std::max(p.resume_tokens, cks[(size_t)r.ck].pos);
            }
            if (r.kids > 1 && a != (int32_t)i && p.shared_tokens == 0)
                p.shared_tokens = (r.depth + 1) * bt;
            if (up[(size_t)a] < 0) break;
        }
        w.first = a;
        p.complete = rows[(size_t)a].depth == 0;
        if (n_c_ <= 0) p.resume_tokens = p.tokens;
        if (!p.complete) {
            p.resume_tokens = 0;
            ++L.n_incomplete;
            L.incomplete_entries += p.entries;
            if (!o.incomplete) continue;
        } else {
            ++L.n_prompts;
        }
        p.idle_s = now > w.used ? (double)(now - w.used) * 1e-9 : 0.0;
        found.push_back(std::move(w));
    }
    std::sort(found.begin(), found.end(), [](const Walked& a, const Walked& b) {
        if (a.p.sticky != b.p.sticky) return a.p.sticky;
        return a.used != b.used ? a.used > b.used : a.p.tokens > b.p.tokens;
    });
    if (o.limit >= 0 && (int64_t)found.size() > o.limit) found.resize((size_t)o.limit);

    /* The previews: token ids of blocks whose slots have not changed hands since the copy. */
    const int64_t pv = std::min<int64_t>(std::max<int64_t>(o.preview_tokens, 0), 4096);
    if (pv > 0 && !found.empty()) {
        const int64_t nb = (pv + bt - 1) / bt;
        struct Want { size_t f; bool head; std::vector<int32_t> slots; std::vector<uint64_t> gens; };
        std::vector<Want> wants;
        for (size_t f = 0; f < found.size(); ++f) {
            const Walked& w = found[f];
            /* The end's last blocks, in chain order. */
            Want t{ f, false, {}, {} };
            for (int32_t a = w.end; a >= 0 && (int64_t)t.slots.size() < nb; a = up[(size_t)a]) {
                t.slots.push_back(rows[(size_t)a].slot);
                t.gens.push_back(rows[(size_t)a].gen);
            }
            std::reverse(t.slots.begin(), t.slots.end());
            std::reverse(t.gens.begin(), t.gens.end());
            wants.push_back(std::move(t));
            if (!w.p.complete) continue;
            /* The start: the blocks of depth 0..nb-1, found by walking the whole way down. */
            Want h{ f, true, {}, {} };
            std::vector<int32_t> chain;
            for (int32_t a = w.end; a >= 0; a = up[(size_t)a])
                if (rows[(size_t)a].depth < nb) chain.push_back(a);
            for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
                h.slots.push_back(rows[(size_t)*it].slot);
                h.gens.push_back(rows[(size_t)*it].gen);
            }
            wants.push_back(std::move(h));
        }
        Lock lk(this);
        const Table te = table(false);
        for (const Want& w : wants) {
            std::vector<int32_t> ids;
            bool ok = true;
            for (size_t k = 0; k < w.slots.size() && ok; ++k) {
                const Slot& S = te.slots[w.slots[k]];
                ok = S.state == kReady && S.gen.load(std::memory_order_relaxed) == w.gens[k];
                if (ok) ids.insert(ids.end(), te.tok + (int64_t)w.slots[k] * bt,
                                   te.tok + ((int64_t)w.slots[k] + 1) * bt);
            }
            if (!ok) continue;
            Prompt& p = found[w.f].p;
            if (w.head) {
                if ((int64_t)ids.size() > pv) ids.resize((size_t)pv);
                p.head = std::move(ids);
            } else {
                if ((int64_t)ids.size() > pv) ids.erase(ids.begin(), ids.end() - pv);
                p.tail = std::move(ids);
            }
        }
    }
    L.prompts.reserve(found.size());
    for (Walked& w : found) L.prompts.push_back(std::move(w.p));
    return L;
}

int SharedPrefixStore::attach(const std::string& file) {
    close();
    path_ = file;
    const int fd = ::open(file.c_str(), O_RDWR | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return RAD_E_IO;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < kHeaderBytes) {
        ::close(fd);
        return RAD_E_FORMAT;
    }
    void* m = ::mmap(nullptr, (size_t)st.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { ::close(fd); return RAD_E_NOMEM; }
    const Header* H = static_cast<const Header*>(m);
    if (H->magic != kMagic || H->version != kVersion || H->slot_size != sizeof(Slot) ||
        H->file_bytes != st.st_size || H->n_e <= 0 ||
        H->off_cpay + H->n_c * H->ckpt_bytes > st.st_size) {
        ::munmap(m, (size_t)st.st_size);
        ::close(fd);
        return RAD_E_FORMAT;
    }
    base_ = static_cast<char*>(m);
    map_bytes_ = st.st_size;
    hdr_ = reinterpret_cast<Header*>(base_);
    geo_.entry_bytes = hdr_->entry_bytes;
    geo_.ckpt_bytes = hdr_->ckpt_bytes;
    geo_.block_tokens = hdr_->block_tokens;
    n_e_ = hdr_->n_e;
    n_c_ = hdr_->n_c;
    fd_ = fd;
    return RAD_OK;
}

SharedPrefixStore::Info SharedPrefixStore::info() {
    Info o;
    if (!enabled()) return o;
    Lock lk(this);
    const Header* h = hdr_;
    o.identity.assign(h->id, h->id_len);
    o.file_bytes = h->file_bytes; o.entry_bytes = h->entry_bytes; o.ckpt_bytes = h->ckpt_bytes;
    o.block_tokens = h->block_tokens; o.entry_slots = h->n_e; o.ckpt_slots = h->n_c;
    o.ttl_ns = h->ttl_ns; o.fresh_ns = h->fresh_ns; o.evict_sample = h->evict_sample;
    const Table t = table(false);
    const uint64_t now = now_ns();
    uint64_t lo = UINT64_MAX, hi = 0;
    for (int64_t s = 0; s < t.n; ++s) {
        if (t.slots[s].state != kReady) continue;
        lo = std::min(lo, t.slots[s].used_ns);
        hi = std::max(hi, t.slots[s].used_ns);
    }
    if (hi > 0) {
        o.oldest_s = now > lo ? (double)(now - lo) * 1e-9 : 0.0;
        o.newest_s = now > hi ? (double)(now - hi) * 1e-9 : 0.0;
    }
    o.stats = stats();
    return o;
}

void SharedPrefixStore::set_policy(int64_t ttl_ns, int64_t fresh_ns, int64_t evict_sample) {
    if (!enabled()) return;
    Lock lk(this);
    if (ttl_ns >= 0) hdr_->ttl_ns = (uint64_t)ttl_ns;
    if (fresh_ns >= 0) hdr_->fresh_ns = (uint64_t)fresh_ns;
    if (evict_sample >= 0) hdr_->evict_sample = std::clamp<int64_t>(evict_sample, 1, 4096);
}

int64_t SharedPrefixStore::clear(bool pins) {
    if (!enabled()) return 0;
    Lock lk(this);
    if (pins) std::memset(static_cast<void*>(pin_table()), 0, (size_t)kPinCap * sizeof(Pin));
    int64_t gone = 0;
    for (const bool ckpt : { false, true }) {
        const Table t = table(ckpt);
        if (t.n <= 0) continue;
        /* A slot being written is left to its writer, as an eviction leaves it. */
        for (int64_t s = 0; s < t.n; ++s) {
            Slot& S = t.slots[s];
            if (S.state != kReady) continue;
            S.state = kFree;
            S.flags = 0;
            S.gen.fetch_add(1, std::memory_order_acq_rel);
            ++gone;
        }
        rebuild(t);
    }
    restick();
    return gone;
}

double SharedPrefixStore::probe_ns_per_byte(int64_t max_bytes) const {
    if (!enabled() || n_e_ <= 0 || geo_.entry_bytes <= 0) return 0.0;
    const Table t = table(false);
    const int64_t n = std::clamp<int64_t>(max_bytes / geo_.entry_bytes, 1, std::min<int64_t>(n_e_, 4096));
    std::vector<char> buf((size_t)geo_.entry_bytes);
    uint64_t sink = 0;
    const uint64_t t0 = rad_mono_ns();
    for (int64_t i = 0; i < n; ++i) {
        const int64_t slot = i * (n_e_ / n);
        std::memcpy(buf.data(), t.pay + slot * geo_.entry_bytes, (size_t)geo_.entry_bytes);
        sink ^= sum(buf.data(), buf.size());
    }
    const uint64_t dt = rad_mono_ns() - t0;
    (void)sink;
    return (double)dt / (double)(n * geo_.entry_bytes);
}

SharedPrefixStore::Stats SharedPrefixStore::stats() const {
    Stats s;
    if (!enabled()) return s;
    /* Plain reads of counters other processes update under the lock: a view, not a ledger. */
    const Header* h = hdr_;
    s.entries = h->ready_e; s.ckpts = h->ready_c;
    s.entry_puts = h->entry_puts; s.ckpt_puts = h->ckpt_puts;
    s.entry_reads = h->entry_reads; s.ckpt_reads = h->ckpt_reads;
    s.evictions = h->evictions; s.ckpt_evictions = h->ckpt_evictions;
    s.differs = h->differs; s.rebuilds = h->rebuilds;
    s.bad_reads = h->bad_reads.load(std::memory_order_relaxed);
    s.sticky_entries = h->sticky_e; s.sticky_ckpts = h->sticky_c;
    return s;
}

}  /* namespace rad */
