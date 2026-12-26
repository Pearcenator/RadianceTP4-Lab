/* Admission credits for long histories. This policy limits concurrent work,
 * independently of KV allocation, prefix reuse or the global sequence cap. */
#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace rad {

struct LongBudget {
    int64_t limit = 0;
    int64_t threshold = 32768;
    int64_t short_slots = 4;

    static bool number(const char* key, int64_t* value) {
        const char* text = std::getenv(key);
        if (!text || !*text) return true;
        const char* end = text + std::strlen(text);
        auto parsed = std::from_chars(text, end, *value);
        return parsed.ec == std::errc{} && parsed.ptr == end && *value >= 0;
    }

    bool configure() {
        return number("RADIANCE_LONG_TOKEN_BUDGET", &limit) &&
               (!limit || (number("RADIANCE_LONG_THRESHOLD", &threshold) && threshold &&
                           number("RADIANCE_SHORT_SLOTS", &short_slots)));
    }

    /* A short request often omits max_tokens. Classify by actual history,
     * not its theoretical generation ceiling. As it grows, charge it from
     * the first admission pass that sees it reach the threshold. */
    template<class R>
    bool is_long(const R& r) const {
        return (int64_t)(r.prompt.size() + r.output.size()) >= threshold;
    }

    template<class R>
    int64_t charge(const R& r, int64_t ctx) const {
        if (!is_long(r)) return 0;
        const int64_t prompt = (int64_t)r.prompt.size();
        if (r.embed) return prompt;
        const int64_t end = prompt + std::max<int64_t>(r.max_tokens, (int64_t)r.output.size());
        if (ctx <= 0) return end;
        return r.max_tokens > 0 ? std::min(ctx, end) : ctx;
    }

    struct Credits {
        int64_t tokens;
        int64_t slots;
        bool blocked = false;
        void use(int64_t cost) {
            if (!cost) return;
            tokens -= std::min(cost, tokens);
            --slots;
        }
        /* A blocked long keeps its place ahead of later longs. Shorts
         * bypass it. One request larger than the soft budget may run alone
         * among longs, subject to all normal KV and context checks. */
        bool allows(int64_t cost, int64_t limit) {
            if (!cost) return true;
            if (slots <= 0 || tokens < std::min(cost, limit)) blocked = true;
            return !blocked;
        }
    };

    Credits credits(int64_t cap) const {
        return {limit, std::max<int64_t>(1, cap - short_slots)};
    }
};

} // namespace rad
