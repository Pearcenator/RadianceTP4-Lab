/* rad-pshare -- look at, retune or empty a shared prefix cache file (--prefix-cache-shared,
 * core/mem/prefix_shared.h) while engines have it open.
 *
 *     rad-pshare stat   DIR|FILE...
 *     rad-pshare policy FILE [--ttl SECONDS] [--fresh-ms MS] [--evict-sample N]
 *     rad-pshare clear  FILE [--pins]
 *     rad-pshare list   FILE [--limit N] [--incomplete]
 *     rad-pshare sticky FILE ID on|off
 *     rad-pshare pins   FILE
 *     rad-pshare evict  FILE ID
 *     rad-pshare save   FILE OUT [--all]
 *     rad-pshare load   FILE IN
 *
 * list shows the file as prompts (a running server also shows their text: GET
 * /admin/prefix-cache/shared?preview=N); sticky pins one, by the id list prints, through
 * eviction and expiry until it is set off; pins lists what is pinned. save writes the pinned
 * prompts (or everything) to an ordinary file and load puts a save back, as an engine started
 * with --prefix-cache-shared-save does by itself.
 *
 * The policy is the file's: every engine that has it open follows the change from its next
 * eviction on. Run it as the user the engines run as (the file is theirs alone).
 */
#include "mem/prefix_shared.h"
#include "rad_internal.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <dirent.h>
#include <sys/stat.h>

static const char kUsage[] =
    "usage: rad-pshare stat DIR|FILE...\n"
    "       rad-pshare policy FILE [--ttl SECONDS] [--fresh-ms MS] [--evict-sample N]\n"
    "       rad-pshare list FILE [--limit N] [--incomplete]\n"
    "       rad-pshare sticky FILE ID on|off\n"
    "       rad-pshare pins FILE\n"
    "       rad-pshare evict FILE ID\n"
    "       rad-pshare save FILE OUT [--all]\n"
    "       rad-pshare load FILE IN\n"
    "       rad-pshare clear FILE [--pins]\n";

static std::vector<std::string> files_of(const std::string& p) {
    std::vector<std::string> out;
    struct stat st{};
    if (::stat(p.c_str(), &st) != 0) return out;
    if (!S_ISDIR(st.st_mode)) { out.push_back(p); return out; }
    if (DIR* d = ::opendir(p.c_str())) {
        while (const dirent* e = ::readdir(d)) {
            const std::string n = e->d_name;
            if (n.rfind("radiance-prefix-", 0) == 0 && n.size() > 4 &&
                n.compare(n.size() - 4, 4, ".shm") == 0)
                out.push_back(p + "/" + n);
        }
        ::closedir(d);
    }
    return out;
}

static double gib(int64_t b) { return (double)b / (double)(1ll << 30); }

static int stat_one(const std::string& f) {
    rad::SharedPrefixStore s;
    const int rc = s.attach(f);
    if (rc != RAD_OK) {
        fprintf(stderr, "rad-pshare: %s is not a shared prefix cache this build reads, or is not "
                        "this user's\n", f.c_str());
        return 1;
    }
    const rad::SharedPrefixStore::Info i = s.info();
    const auto& st = i.stats;
    printf("%s\n", f.c_str());
    printf("  model       %s\n", i.identity.c_str());
    printf("  size        %.2f GiB\n", gib(i.file_bytes));
    printf("  entries     %lld of %lld held (%lld of %lld tokens, %.1f KiB each, %lld tokens an entry)\n",
           (long long)st.entries, (long long)i.entry_slots,
           (long long)(st.entries * i.block_tokens), (long long)(i.entry_slots * i.block_tokens),
           (double)i.entry_bytes / 1024.0, (long long)i.block_tokens);
    printf("  snapshots   %lld of %lld held (%.2f MiB each)\n", (long long)st.ckpts,
           (long long)i.ckpt_slots, (double)i.ckpt_bytes / (double)(1 << 20));
    if (st.sticky_entries || st.sticky_ckpts)
        printf("  sticky      %lld entries and %lld snapshots kept\n", (long long)st.sticky_entries,
               (long long)st.sticky_ckpts);
    if (i.oldest_s >= 0)
        printf("  last used   newest %.0f s ago, oldest %.0f s ago\n", i.newest_s, i.oldest_s);
    printf("  policy      ttl %llu s%s, just-used guard %llu ms, eviction sample %lld\n",
           (unsigned long long)(i.ttl_ns / 1000000000ull), i.ttl_ns ? "" : " (never expires)",
           (unsigned long long)(i.fresh_ns / 1000000ull), (long long)i.evict_sample);
    printf("  since made  %lld entries and %lld snapshots stored; %lld and %lld read; %lld and "
           "%lld evicted\n", (long long)st.entry_puts, (long long)st.ckpt_puts,
           (long long)st.entry_reads, (long long)st.ckpt_reads, (long long)st.evictions,
           (long long)st.ckpt_evictions);
    printf("              %lld puts found other bytes under their key; %lld reads refused by "
           "checksum; %lld index rebuilds\n", (long long)st.differs, (long long)st.bad_reads,
           (long long)st.rebuilds);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) { fputs(kUsage, stderr); return 2; }
    const std::string cmd = argv[1];
    if (cmd == "stat") {
        int rc = 0, n = 0;
        for (int a = 2; a < argc; ++a)
            for (const std::string& f : files_of(argv[a])) { rc |= stat_one(f); ++n; }
        if (!n) { fprintf(stderr, "rad-pshare: no shared prefix cache file there\n"); return 1; }
        return rc;
    }
    rad::SharedPrefixStore s;
    if (s.attach(argv[2]) != RAD_OK) {
        fprintf(stderr, "rad-pshare: %s is not a shared prefix cache this build reads, or is not "
                        "this user's\n", argv[2]);
        return 1;
    }
    if (cmd == "clear" && (argc == 3 || (argc == 4 && std::string(argv[3]) == "--pins"))) {
        printf("%lld entries and snapshots forgotten%s\n", (long long)s.clear(argc == 4),
               argc == 4 ? ", and every pin" : "; pins stay");
        return 0;
    }
    if (cmd == "pins" && argc == 3) {
        printf("%-32s %-8s %9s %9s %9s %5s\n", "id", "state", "tokens", "kept", "resume", "snaps");
        for (const auto& p : s.pins())
            printf("%s %-8s %9lld %9lld %9lld %5lld\n", p.id.str().c_str(),
                   p.kept ? "kept" : "pending", (long long)p.tokens, (long long)p.kept_tokens,
                   (long long)p.resume_tokens, (long long)p.snapshots);
        return 0;
    }
    if ((cmd == "save" || cmd == "load") && (argc == 4 || (argc == 5 && cmd == "save" &&
                                                           std::string(argv[4]) == "--all"))) {
        rad::SharedPrefixStore::SaveStats st;
        const int rc = cmd == "save" ? s.save(argv[3], argc == 4, &st) : s.load(argv[3], &st);
        printf("%s: %lld entries, %lld snapshots, %lld pins, %.1f MiB; %lld skipped\n",
               cmd == "save" ? "saved" : "put back", (long long)st.entries, (long long)st.ckpts,
               (long long)st.pins, (double)st.bytes / (double)(1 << 20), (long long)st.skipped);
        if (rc != RAD_OK) {
            fprintf(stderr, "rad-pshare: %s\n", cmd == "save" ? "the save could not be written"
                    : "the save is missing, cut short, or was made for another model or KV layout");
            return 1;
        }
        return 0;
    }
    if (cmd == "evict" && argc == 4) {
        const std::string id = argv[3];
        if (id.size() != 32 || id.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) {
            fputs(kUsage, stderr);
            return 2;
        }
        rad::BlockHash key;
        key.hi = std::strtoull(id.substr(0, 16).c_str(), nullptr, 16);
        key.lo = std::strtoull(id.substr(16).c_str(), nullptr, 16);
        int64_t ne = 0, nc = 0;
        switch (s.drop(key, &ne, &nc)) {
            case rad::SharedPrefixStore::Drop::Done: break;
            case rad::SharedPrefixStore::Drop::NotFound:
                fprintf(stderr, "rad-pshare: the file holds no prompt of that id\n"); return 1;
            case rad::SharedPrefixStore::Drop::Kept:
                fprintf(stderr, "rad-pshare: that prompt is pinned; unpin it first\n"); return 1;
            case rad::SharedPrefixStore::Drop::HasChildren:
                fprintf(stderr, "rad-pshare: other prompts continue from that point\n"); return 1;
        }
        printf("%lld entries and %lld snapshots forgotten\n", (long long)ne, (long long)nc);
        return 0;
    }
    if (cmd == "list") {
        rad::SharedPrefixStore::ListOptions lo;
        for (int a = 3; a < argc; ++a) {
            const std::string k = argv[a];
            if (k == "--incomplete") { lo.incomplete = true; continue; }
            char* end = nullptr;
            const long long v = k == "--limit" && a + 1 < argc ? std::strtoll(argv[++a], &end, 10) : -1;
            if (!end || *end || v < 0) { fputs(kUsage, stderr); return 2; }
            lo.limit = v;
        }
        const rad::SharedPrefixStore::Listing L = s.list(lo);
        printf("%lld prompts; %lld chains (%lld entries) no longer reach their start\n",
               (long long)L.n_prompts, (long long)L.n_incomplete, (long long)L.incomplete_entries);
        printf("%-32s %9s %9s %9s %5s %9s %8s  %s\n", "id", "tokens", "resume", "shared", "snaps",
               "MiB", "idle s", "");
        for (const auto& p : L.prompts)
            printf("%s %9lld %9lld %9lld %5lld %9.1f %8.0f  %s%s\n", p.id.str().c_str(),
                   (long long)p.tokens, (long long)p.resume_tokens, (long long)p.shared_tokens,
                   (long long)p.snapshots, (double)p.bytes / (double)(1 << 20), p.idle_s,
                   p.sticky ? "sticky" : "", p.complete ? "" : "incomplete");
        return 0;
    }
    if (cmd == "sticky" && argc == 5) {
        const std::string id = argv[3], sw = argv[4];
        if (id.size() != 32 || id.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos ||
            (sw != "on" && sw != "off")) {
            fputs(kUsage, stderr);
            return 2;
        }
        rad::BlockHash key;
        key.hi = std::strtoull(id.substr(0, 16).c_str(), nullptr, 16);
        key.lo = std::strtoull(id.substr(16).c_str(), nullptr, 16);
        rad::SharedPrefixStore::StickyResult r;
        switch (s.set_sticky(key, sw == "on", &r)) {
            case rad::SharedPrefixStore::Sticky::Done: break;
            case rad::SharedPrefixStore::Sticky::NotFound:
                fprintf(stderr, "rad-pshare: the file holds no prompt of that id\n");
                return 1;
            case rad::SharedPrefixStore::Sticky::Incomplete:
                fprintf(stderr, "rad-pshare: the file no longer holds every block of that prompt\n");
                return 1;
            case rad::SharedPrefixStore::Sticky::Pending: break;
            case rad::SharedPrefixStore::Sticky::Full:
                fprintf(stderr, "rad-pshare: the file's pin table is full\n");
                return 1;
            case rad::SharedPrefixStore::Sticky::TooMany:
                fprintf(stderr, "rad-pshare: sticky prompts would hold more than three quarters "
                                "of the file\n");
                return 1;
        }
        printf("%s %s: %lld tokens (%lld reusable), %lld entries, %lld snapshots; the file now "
               "keeps %lld entries and %lld snapshots\n", id.c_str(),
               sw == "on" ? "is sticky" : "is no longer sticky", (long long)r.tokens,
               (long long)r.resume_tokens, (long long)r.entries, (long long)r.snapshots,
               (long long)r.sticky_entries, (long long)r.sticky_ckpts);
        return 0;
    }
    if (cmd == "policy") {
        int64_t ttl = -1, fresh = -1, sample = -1;
        for (int a = 3; a < argc; a += 2) {
            const std::string k = argv[a];
            char* end = nullptr;
            const long long v = a + 1 < argc ? std::strtoll(argv[a + 1], &end, 10) : -1;
            if (a + 1 >= argc || !end || *end || v < 0) { fputs(kUsage, stderr); return 2; }
            if (k == "--ttl") ttl = v * 1000000000ll;
            else if (k == "--fresh-ms") fresh = v * 1000000ll;
            else if (k == "--evict-sample" && v >= 1) sample = v;
            else { fputs(kUsage, stderr); return 2; }
        }
        s.set_policy(ttl, fresh, sample);
        s.close();
        return stat_one(argv[2]);
    }
    fputs(kUsage, stderr);
    return 2;
}
