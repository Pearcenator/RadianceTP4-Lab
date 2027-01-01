/* draft_conf.h -- the confidence-gated draft window (`--draft-confidence FILE`).
 *
 * Ported from John Ventura's radiance-r9700 fork (commit 9f83fe6, "DSpark drafting:
 * confidence-gated windows"), reshaped for this tree's late-bound issue-ahead: the window is
 * chosen once for every drafting sequence together, in the engine, before the step behind the
 * draft is issued (Engine::conf_decide), rather than per sequence after the commit.
 *
 * A block drafter that states each draft's chance of acceptance (DeepSeek-V4.1's DSpark: the
 * release's confidence head, `mtp.N.confidence_head.proj`, a logit a draft position) lets every
 * step verify exactly the drafts that pay, instead of a fixed block or a smoothed per-sequence
 * window (draft.h). Each step:
 *
 *   p_j   the calibrated conditional acceptance of draft j given drafts 1..j-1 were accepted: the
 *         head's logit z_j looked up in a per-position table of observed outcomes (bins of z),
 *         a Beta prior at sigmoid(z) weighing kPriorWeight outcomes. The head's raw logit is not
 *         trusted as a probability: the trunk it drafts for is quantised, which shifts the hidden
 *         states the head was trained on, so the table, not the logit, is the estimate.
 *   E(K)  1 + sum_{k<=K} prod_{j<=k} p_j: the tokens a verify of the first K drafts emits.
 *   K     per sequence, jointly: argmax over the sequences' windows of
 *         (tokens the step emits) / T(rows the step carries), T the measured wall time of a
 *         drafting step by query rows (StepCost; its first kWarm samples of each row count are
 *         recordings, not samples). K = 0 is the plain decode step with the drafter behind it, so
 *         drafting is never worse than off by more than the drafter's own pass. One sequence
 *         reduces to the fork's rule; several are settled by coordinate ascent (choose_all).
 *
 * Outcomes are complete information: every proposed draft is scored against the tokens the
 * sequence goes on to emit, verified or not (as prompt lookup's held proposals are, lookup.h), so
 * a draft held back by a low K still teaches the table, and the calibration does not depend on
 * the windows it chose. At temperature 0 a draft is accepted exactly when it equals the emitted
 * token; under sampling the match is the acceptance's proxy.
 *
 * The head itself (head_on): its pass is not free, so K = 0 alone still pays the pass. The head
 * gate below is OFF by default (RADIANCE_DRAFT_HEAD_GATE=1 turns it on): on the fork's first real
 * session (32K-token tool-calling prompts) a polluted 1-row price made the window pick K = 0,
 * drafting then measured slower than plain, the gate switched the head off and its probes, priced
 * from the same table, never brought it back. With the gate off the head drafts every step and the
 * window alone decides how many drafts a step verifies. When on, the gate compares the tokens a
 * millisecond the steps actually reached with the head running against plain steps with it off
 * (both measured, never estimated; a step after a switch is neither) and turns the head off where
 * plain wins by kHeadHyst. Off, every probe interval (kProbeEvery cycles, doubling up to
 * kProbeMax after each probe that confirms off) runs the head kProbeSteps cycles to measure it
 * again; with no plain measurement yet, one plain probe after kPlainProbeAt drafting steps
 * measures it.
 *
 * It changes only how many of the head's drafts a step verifies: every emitted token is the
 * target's own. Greedy text should match decoding without drafting, but a different verify row
 * count can change kernel shapes, so that is a card gate (probe_diff), not a property assumed here.
 */
#pragma once
#include "step_cost.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace rad {

/* One sequence's proposals awaiting their score: the drafts of the last kPend proposals with the
 * logit each was drafted at. */
struct DraftConfSeq {
    enum { kPos = 8, kPend = 4 };
    struct Pend {
        int64_t base = -1;         /* output index draft 0 would occupy; -1 = free */
        int32_t np = 0, next = 0;  /* drafts proposed, the next one to score */
        int32_t k_verified = 0;    /* drafts actually verified (bounds coupled grading) */
        bool    coupled = false;   /* true when sampled under maximal coupling */
        int32_t tok[kPos] = {};
        float   z[kPos] = {};
    } pend[kPend];
    int32_t ring = 0;
    void reset() {
        for (Pend& p : pend) p.base = -1;
        ring = 0;
    }
    /* A proposal of `np` drafts (clipped to kPos) whose draft 0 is the token at output index
     * `base`. When `coupled` is true, grading stops at `k_verified` so held-back positions do not
     * poison online acceptance bins. */
    void note(int64_t base, const int32_t* tok, const float* z, int np,
              int k_verified = -1, bool coupled = false) {
        if (np > kPos) np = kPos;
        if (np <= 0) return;
        Pend& p = pend[ring];
        ring = (ring + 1) % kPend;
        p.base = base;
        p.np = np;
        p.next = 0;
        p.k_verified = (k_verified < 0) ? np : std::min(k_verified, np);
        p.coupled = coupled;
        for (int j = 0; j < np; ++j) { p.tok[j] = tok[j]; p.z[j] = z[j]; }
    }
};

class DraftConf {
public:
    enum { kPos = DraftConfSeq::kPos, kBins = 24, kSeqBuckets = 4 };
    static int seq_bucket(int n_seqs) {
        return std::clamp(n_seqs, 1, (int)kSeqBuckets) - 1;
    }
    /* Logit bins: [kZlo, kZhi) in kBins equal steps, the ends open. */
    static constexpr double kZlo = -6.0, kZhi = 6.0;
    /* The prior weighs as much as 4 outcomes; each bin's counts decay with a half-life of 2048
     * outcomes of its position, so the table follows a change of traffic within a few replies. */
    static constexpr double kPriorWeight = 4.0;
    static constexpr double kHalfLife = 2048.0;
    /* The first 2 steps of a row count record its pass shape (runtime/ctx.h): not samples. */
    static constexpr int kWarm = 2;
    /* A K within 1% of the best yield gives way to the smaller one: fewer rows, fewer shapes. */
    static constexpr double kTie = 0.01;
    /* An untimed row count is priced at +12% of a one-row step a row (the StepCost prior shape,
     * draft.h's kRowCost): optimistic on a MoE that reads each row's experts, so a deeper window
     * is tried, timed and then priced as measured. */
    static constexpr double kRowCost = 0.12;

    /* The head gate (see the top). */
    static constexpr double kHeadHyst = 0.02;
    static constexpr int kMinSamples = 16;
    static constexpr int kProbeEvery = 32, kProbeMax = 1024, kProbeSteps = 12, kPlainProbeAt = 48;
    static constexpr double kRateHalfLife = 32.0;

    /* RADIANCE_DRAFT_HEAD_GATE=1: the head gate decides head_on (see the top); off (the default)
     * the head runs every cycle. Not touched by reset(). */
    bool head_gate = false;
    /* RADIANCE_DRAFT_CONF_STATIC=1[,slope]: deterministic zero-jitter policy for Colab-calibrated
     * DSPKCONF heads. Uses pure sigmoid(z) and static linear step price 1 + static_row_cost*(R-1)
     * instead of live wall-clock step_time() or cross-request online bin counts, eliminating
     * run-to-run on-vs-on BF16 verify-shape drift. Default slope 0.095 = 1.55ms / 16.3ms on TP4 R9700. */
    bool static_policy = false;
    double static_row_cost = 0.095;
    /* RADIANCE_DRAFT_CONF_SKIP_REFILL=1 skips decode step_time() samples when the mover
     * executed > kRefillSkipPromos promotions during the step (opt-in; default OFF because
     * steady-state heat turnover on partial-residency MoEs regularly exceeds 2 promotions/step
     * and skipping them biases DraftConf toward small K). Not touched by reset(). */
    static constexpr uint64_t kRefillSkipPromos = 2;
    bool skip_refill = false;
    int64_t refill_skipped() const { return refill_skipped_; }
    void note_refill_skipped() { ++refill_skipped_; }
    /* Whether the head drafts this cycle. */
    bool head_on() const {
        if (force_k == -3) return false;      /* RADIANCE_DRAFT_FORCE_K=off: plain steps, measured */
        if (force_k != -1 || !head_gate) return true;
        return probe_left_ > 0 ? probe_on_ : on_;
    }
    /* Once a cycle, before head_on() is read for it. */
    void cycle() {
        ++cycles_;
        if (!head_gate) return;
        if (probe_left_ > 0) {
            if (--probe_left_ == 0) end_probe();
            return;
        }
        if (on_) {
            if (plain_.n == 0 && drafting_.n >= kPlainProbeAt && !plain_tried_) {
                plain_tried_ = true;
                start_probe(false);
            } else if (plain_.n >= kMinSamples / 2 && drafting_.n >= kMinSamples &&
                       drafting_.rate() < plain_.rate() * (1.0 - kHeadHyst)) {
                on_ = false;
                ++switches_;
                since_ = 0;
            }
        } else if (++since_ >= gap_) {
            start_probe(true);
        }
    }
    /* A decode step: whether the head ran behind it and behind the step before, its tokens and ms. */
    void observe_step(bool ran, bool ran_before, double tok, double ms) {
        if (!(ms > 0.0) || !std::isfinite(ms) || tok <= 0.0) return;
        if (ran != ran_before) return;                /* a switch: neither kind */
        Rate& r = ran ? drafting_ : plain_;
        r.add(tok, ms);
        if (probe_left_ > 0) (ran ? probe_d_ : probe_p_).add(tok, ms);
    }
    int64_t head_switches() const { return switches_; }
    double drafting_rate() const { return drafting_.rate(); }
    double plain_rate() const { return plain_.rate(); }

    DraftConf() { reset(); }
    void reset() {
        on_ = true; probe_left_ = 0; probe_on_ = true; plain_tried_ = false;
        gap_ = kProbeEvery; since_ = 0; cycles_ = 0; switches_ = 0;
        drafting_ = plain_ = probe_d_ = probe_p_ = Rate{};
        for (int j = 0; j < kPos; ++j)
            for (int b = 0; b < kBins; ++b) { hit_[j][b] = 0.0; n_[j][b] = 0.0; }
        for (int s = 0; s < kSeqBuckets; ++s) cost_[s].reset(kRowCost);
        for (int k = 0; k <= kPos; ++k) chose_[k] = 0;
        for (int j = 0; j < kPos; ++j) {
            pos_hit_[j] = pos_n_[j] = 0;
            for (int b = 0; b < kBins; ++b) raw_hit_[j][b] = raw_n_[j][b] = 0;
        }
        force_n = 0;
        probe_k0_ = 0;
        probe_k1_ = 0;
        refill_skipped_ = 0;
        scored_ = 0;
        decay_ = std::exp2(-1.0 / kHalfLife);
    }

    static int bin(double z) {
        if (!std::isfinite(z)) return z > 0 ? kBins - 1 : 0;
        const double t = (z - kZlo) / (kZhi - kZlo) * kBins;
        return t < 0 ? 0 : t >= kBins ? kBins - 1 : (int)t;
    }
    static double center(int b) { return kZlo + (b + 0.5) * (kZhi - kZlo) / kBins; }
    static double sigmoid(double z) { return 1.0 / (1.0 + std::exp(-z)); }

    /* p_j(z): the calibrated conditional acceptance of draft j (0-based). */
    double p(int j, double z) const {
        if (j < 0) j = 0;
        if (j >= kPos) j = kPos - 1;
        const int b = bin(z);
        const double pr = sigmoid(std::isfinite(z) ? z : center(b));
        if (static_policy) return pr;
        return (hit_[j][b] + kPriorWeight * pr) / (n_[j][b] + kPriorWeight);
    }
    /* One outcome of draft j at logit z. */
    void score(int j, double z, bool hit) {
        if (j < 0 || j >= kPos) return;
        const int b = bin(z);
        hit_[j][b] = hit_[j][b] * decay_ + (hit ? 1.0 : 0.0);
        n_[j][b] = n_[j][b] * decay_ + 1.0;
        ++scored_;
        ++pos_n_[j];
        if (hit) ++pos_hit_[j];
        ++raw_n_[j][b];
        if (hit) ++raw_hit_[j][b];
    }

    /* A drafting decode step of `rows` query rows across `n_seqs` decode sequences (the drafter's
     * pass included) took `ms`. Step-cost tables, warmup counts, linear fits, and staleness clocks
     * are isolated per sequence-count bucket (c=1, c=2, c=3, c>=4) so multi-sequence steps never
     * poison single-sequence verify prices or age out single-sequence samples. */
    void step_time(int n_seqs, int rows, double ms) {
        if (rows < 1 || !(ms > 0.0) || !std::isfinite(ms)) return;
        const int k = rows > kMaxRows ? kMaxRows : rows;
        CostBucket& cb = cost_[seq_bucket(n_seqs)];
        ++cb.steps;
        if (cb.warm[k] < kWarm) { ++cb.warm[k]; return; }
        /* A sample far above the width's own trusted mean (a pass recording, a loan refill burst
         * behind a prefill) is clipped to kFitClip times it, so one bad step cannot price a width out
         * for good. Never against the line over all widths: at a deep context the wide verifies cost
         * far more a row (2:51 3:82 5:207 ms at 32K), the line's intercept fell near zero, and
         * every 1-row sample was clipped to ~0.2 ms -- K = 0 then looked free, the window chose it
         * and drafting measured slower than plain. */
        if (cb.cost.samples(rows) >= kOwnTrust) {
            const double c = cb.cost.cost(rows);
            if (c > 0.0 && ms > kFitClip * c) ms = kFitClip * c;
        }
        cb.cost.sample(rows, ms);
        cb.fit_add((double)rows, ms);
        cb.seen_at[k] = cb.steps;
    }
    void step_time(int rows, double ms) { step_time(1, rows, ms); }
    /* A width's price within its sequence-count bucket: its own mean while it is sampled recently
     * and often enough, else the line fitted over every width in the same bucket (T = a + b R,
     * decaying least squares). The policy only samples the widths it chooses, so without the line
     * a width whose first samples were unlucky would keep their price forever (the arena loan's
     * refill bursts after each prompt priced 3-6 rows out and the K = 5 runs vanished, 39.9 vs
     * 41.4 tok/s). */
    double cost(int rows, int n_seqs = 1) const {
        const int k = rows < 1 ? 1 : rows > kMaxRows ? kMaxRows : rows;
        if (static_policy) return 1.0 + std::max(0.0, static_row_cost) * double(k - 1);
        const CostBucket& cb = cost_[seq_bucket(n_seqs)];
        const bool own = cb.cost.samples(rows) >= kOwnTrust && cb.steps - cb.seen_at[k] <= kOwnStale;
        /* The plain verify (K = 0, rows <= n_seqs) is priced from its own samples or StepCost's
         * prior shape, never from the line (whose intercept a deep context can drag to ~0). */
        const int base_rows = std::clamp(n_seqs, 1, (int)kMaxRows);
        if (own || cb.fit_n < kFitTrust || k <= base_rows) return cb.cost.cost(rows);
        double f = cb.fit(rows);
        /* A wider verify never costs less than a narrower width's own trusted price. */
        for (int r = 1; r < k; ++r)
            if (cb.cost.samples(r) >= kOwnTrust) f = std::max(f, cb.cost.cost(r));
        return f > 0.0 ? f : cb.cost.cost(rows);
    }
    int64_t cost_samples(int rows, int n_seqs = 1) const {
        return cost_[seq_bucket(n_seqs)].cost.samples(rows);
    }

    /* RADIANCE_DRAFT_FORCE_K (measurement): k >= 0 verifies min(k, cap) every step; -2 (`cycle`)
     * cycles 0, 1, .., cap step by step, so one run times every window on the same text; -3
     * (`off`) never runs the head (plain steps behind the context pass). -1: the policy. */
    int force_k = -1;
    int64_t force_n = 0;

    /* One drafting sequence of a step: its proposal's calibrated-to-be logits `z[0, n)` and the
     * most drafts the step may verify for it. */
    struct Row {
        const float* z = nullptr;
        int n = 0;
        int cap = 0;
    };
    /* The windows of every drafting sequence of a step at once. `rows_fixed` and `tok_fixed` are
     * the rows and the expected tokens of what else the step carries (decode rows no proposal was
     * made for). Fills k_out[0, nr). Each sequence's K is the one with the most expected tokens a
     * millisecond given the others', a larger K winning only by more than kTie; the sweep over the
     * sequences repeats until nothing moves (at most kSweeps). */
    void choose_all(const Row* rows, int nr, int64_t rows_fixed, double tok_fixed, int* k_out,
                    int n_seqs = 0) {
        if (nr <= 0) return;
        const int ns = n_seqs > 0 ? n_seqs : nr + (int)std::max<int64_t>(0, rows_fixed);
        e_tab_.assign((size_t)nr * (kPos + 1), 1.0);
        cap_.assign((size_t)nr, 0);
        int cap_max = 0;
        for (int i = 0; i < nr; ++i) {
            int cap = std::min(std::min(rows[i].cap, rows[i].n), (int)kPos);
            if (cap < 0 || !rows[i].z) cap = 0;
            cap_[(size_t)i] = cap;
            cap_max = std::max(cap_max, cap);
            double e = 1.0, chain = 1.0;
            for (int k = 1; k <= cap; ++k) {
                chain *= p(k - 1, (double)rows[i].z[k - 1]);
                e += chain;
                e_tab_[(size_t)i * (kPos + 1) + (size_t)k] = e;
            }
            for (int k = cap + 1; k <= kPos; ++k) e_tab_[(size_t)i * (kPos + 1) + (size_t)k] = e;
            k_out[i] = 0;
        }
        if (force_k >= 0 || force_k == -2) {
            const int f = force_k >= 0 ? force_k : (int)(force_n++ % (cap_max + 1));
            for (int i = 0; i < nr; ++i) k_out[i] = std::min(f, cap_[(size_t)i]);
        } else if (force_k != -3) {
            /* Exact O(N log N) concave marginal allocation: for each sequence i, marginal expected
             * tokens delta[i][k] = e_tab[i][k] - e_tab[i][k-1] = prod_{j<k} p_j is monotonically
             * non-increasing in k. Therefore, for any fixed total extra draft rows D = sum_i k_i,
             * taking the D largest marginals globally maximizes total expected tokens E*(D).
             * Single-sequence (nr == 1) reduces identically to scanning k = 0..cap. */
            struct Marg { double delta; int seq; int k; };
            std::vector<Marg> margs;
            margs.reserve((size_t)nr * (size_t)cap_max);
            int64_t base_rows = rows_fixed + nr;
            double base_tok = tok_fixed;
            for (int i = 0; i < nr; ++i) {
                const double* e = &e_tab_[(size_t)i * (kPos + 1)];
                base_tok += e[0];
                for (int k = 1; k <= cap_[(size_t)i]; ++k)
                    margs.push_back({ e[k] - e[k - 1], i, k });
            }
            std::stable_sort(margs.begin(), margs.end(), [](const Marg& a, const Marg& b) {
                if (a.delta != b.delta) return a.delta > b.delta;
                if (a.seq != b.seq) return a.seq < b.seq;
                return a.k < b.k;
            });
            double best_y = -1.0;
            int best_d = 0;
            const double t0 = cost((int)base_rows, ns);
            if (t0 > 0.0) best_y = base_tok / t0;
            double cum_tok = base_tok;
            for (size_t d = 0; d < margs.size(); ++d) {
                cum_tok += margs[d].delta;
                const double td = cost((int)(base_rows + (int64_t)d + 1), ns);
                if (!(td > 0.0)) continue;
                const double y = cum_tok / td;
                if (best_y < 0.0 || y > best_y * (1.0 + kTie)) {
                    best_y = y;
                    best_d = (int)(d + 1);
                }
            }
            for (int d = 0; d < best_d; ++d) ++k_out[margs[(size_t)d].seq];
            /* Exploration probes: keep j=0 and j=1 covered on under-sampled bins so coupled
             * grading (which stops at k_verified) can recover from transient K=0 or K=1 censoring. */
            if (!static_policy) {
                for (int i = 0; i < nr; ++i) {
                    if (k_out[i] == 0 && cap_[(size_t)i] >= 1 && rows[i].z) {
                        const int b0 = bin((double)rows[i].z[0]);
                        if (n_[0][b0] < kPriorWeight && (probe_k0_++ % 8 == 0)) k_out[i] = 1;
                    } else if (k_out[i] == 1 && cap_[(size_t)i] >= 2 && rows[i].z) {
                        const int b1 = bin((double)rows[i].z[1]);
                        if (n_[1][b1] < kPriorWeight && (probe_k1_++ % 16 == 0)) k_out[i] = 2;
                    }
                }
            }
        }
        for (int i = 0; i < nr; ++i) ++chose_[k_out[i]];
    }
    /* One sequence alone (the fork's rule): the window for a proposal carrying `n` logits, capped
     * at `cap`, in a step whose other decode rows are `rows_other` emitting about `tok_other`
     * tokens. */
    int choose(const float* z, int n, int cap, int64_t rows_other, double tok_other,
               int n_seqs = 0) {
        const Row r{z, n, cap};
        int k = 0;
        choose_all(&r, 1, rows_other, tok_other, &k, n_seqs);
        return k;
    }

    int64_t chosen(int k) const { return (k >= 0 && k <= kPos) ? chose_[k] : 0; }
    int64_t scored() const { return scored_; }

    /* One line per position: outcomes, acceptance, and the reliability by logit bin (mean
     * sigmoid(z) the head claimed against the observed rate) where a bin holds >= 16 outcomes. */
    std::string report() const {
        std::string s;
        char buf[160];
        for (int j = 0; j < kPos; ++j) {
            if (pos_n_[j] == 0) continue;
            std::snprintf(buf, sizeof buf, "\n  draft %d: %lld scored, %.3f accepted |", j + 1,
                          (long long)pos_n_[j], (double)pos_hit_[j] / (double)pos_n_[j]);
            s += buf;
            for (int b = 0; b < kBins; ++b) {
                if (raw_n_[j][b] < 16) continue;
                std::snprintf(buf, sizeof buf, " z%+.1f:%.2f/%lld", center(b),
                              (double)raw_hit_[j][b] / (double)raw_n_[j][b], (long long)raw_n_[j][b]);
                s += buf;
            }
        }
        s += "\n  windows chosen:";
        for (int k = 0; k <= kPos; ++k)
            if (chose_[k]) { std::snprintf(buf, sizeof buf, " K%d=%lld", k, (long long)chose_[k]); s += buf; }
        if (!head_gate)
            std::snprintf(buf, sizeof buf, "\n  head always on (gate off; RADIANCE_DRAFT_HEAD_GATE=1 enables it): drafting %.4f tok/ms (%lld steps), plain %.4f (%lld)",
                          drafting_.rate(), (long long)drafting_.n, plain_.rate(), (long long)plain_.n);
        else
            std::snprintf(buf, sizeof buf, "\n  head %s: drafting %.4f tok/ms (%lld steps), plain %.4f (%lld), %lld switch(es), probe gap %d",
                          head_on() ? "on" : "off", drafting_.rate(), (long long)drafting_.n, plain_.rate(),
                          (long long)plain_.n, (long long)switches_, gap_);
        s += buf;
        bool any_bucket = false;
        for (int sb = 0; sb < kSeqBuckets; ++sb) {
            bool has_sb = false;
            for (int r = 1; r <= kMaxRows && !has_sb; ++r)
                has_sb = cost_[sb].cost.samples(r) > 0;
            if (!has_sb) continue;
            any_bucket = true;
            std::snprintf(buf, sizeof buf, "\n  step ms by rows [c=%d%s]:", sb + 1,
                          sb + 1 == kSeqBuckets ? "+" : "");
            s += buf;
            for (int r = 1; r <= kMaxRows; ++r)
                if (cost_[sb].cost.samples(r) > 0) {
                    std::snprintf(buf, sizeof buf, " %d:%.1f(%lld)", r, cost_[sb].cost.cost(r),
                                  (long long)cost_[sb].cost.samples(r));
                    s += buf;
                }
        }
        if (!any_bucket) s += "\n  step ms by rows:";
        if (refill_skipped_ > 0) {
            std::snprintf(buf, sizeof buf, " [refill-skipped=%lld]", (long long)refill_skipped_);
            s += buf;
        }
        return s;
    }

private:
    /* Tokens a millisecond, as two moving sums (running mean first, half-life kRateHalfLife). */
    struct Rate {
        double tok = 0.0, ms = 0.0;
        int64_t n = 0;
        void add(double t, double m) {
            const double w = std::fmax(1.0 - std::exp2(-1.0 / kRateHalfLife), 1.0 / (double)(n + 1));
            tok = n ? tok + w * (t - tok) : t;
            ms = n ? ms + w * (m - ms) : m;
            ++n;
        }
        double rate() const { return ms > 0.0 ? tok / ms : 0.0; }
    };
    void start_probe(bool head) {
        probe_on_ = head;
        probe_left_ = kProbeSteps;
        probe_d_ = probe_p_ = Rate{};
    }
    void end_probe() {
        if (probe_on_) {
            /* A probe of the head from off: it stays on only if it beat plain. */
            const bool wins = probe_d_.n > 0 && probe_d_.rate() > plain_.rate() * (1.0 + kHeadHyst);
            if (wins) { on_ = true; gap_ = kProbeEvery; ++switches_; }
            else { gap_ = std::min(gap_ * 2, (int)kProbeMax); }
        }
        since_ = 0;
    }
    bool on_ = true, probe_on_ = true, plain_tried_ = false;
    int  probe_left_ = 0, gap_ = kProbeEvery, since_ = 0;
    int64_t cycles_ = 0, switches_ = 0;
    Rate drafting_, plain_, probe_d_, probe_p_;
    enum { kMaxRows = 128 };
    double  hit_[kPos][kBins], n_[kPos][kBins];
    int64_t raw_hit_[kPos][kBins] = {}, raw_n_[kPos][kBins] = {};
    int64_t pos_hit_[kPos] = {}, pos_n_[kPos] = {};
    /* The line over all widths: decaying sums (half-life kFitHalfLife samples), isolated per
     * sequence-count bucket alongside StepCost, warmup, and staleness clocks. */
    static constexpr double kFitHalfLife = 64.0, kFitClip = 2.0;
    static constexpr int64_t kFitTrust = 16, kOwnTrust = 8, kOwnStale = 256;
    struct CostBucket {
        StepCost cost{kRowCost};
        int32_t  warm[kMaxRows + 1] = {};
        double   sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        int64_t  fit_n = 0, steps = 0;
        int64_t  seen_at[kMaxRows + 1] = {};
        void reset(double row_cost) {
            cost.reset(row_cost);
            for (int k = 0; k <= kMaxRows; ++k) { warm[k] = 0; seen_at[k] = -(int64_t)1 << 40; }
            sw = sx = sy = sxx = sxy = 0.0;
            fit_n = 0;
            steps = 0;
        }
        void fit_add(double x, double y) {
            const double d = std::exp2(-1.0 / kFitHalfLife);
            sw = sw * d + 1.0; sx = sx * d + x; sy = sy * d + y;
            sxx = sxx * d + x * x; sxy = sxy * d + x * y;
            ++fit_n;
        }
        double fit(double x) const {
            if (sw <= 0.0) return -1.0;
            const double mx = sx / sw, my = sy / sw;
            const double vx = sxx / sw - mx * mx;
            if (vx < 0.25) return -1.0;               /* one width only: no slope */
            double b = (sxy / sw - mx * my) / vx;
            if (b < 0.0) b = 0.0;                     /* a wider window never costs less */
            return my + b * (x - mx);
        }
    };
    CostBucket cost_[kSeqBuckets];
    static constexpr int kSweeps = 3;
    std::vector<double> e_tab_;
    std::vector<int> cap_;
    int64_t chose_[kPos + 1];
    int64_t probe_k0_ = 0;
    int64_t probe_k1_ = 0;
    int64_t refill_skipped_ = 0;
    int64_t scored_ = 0;
    double  decay_ = 1.0;
};

/* The release's confidence head, folded for the host (scripts/make-dspark-conf.py): the logit of
 * draft j is w_h . x + cm[prev], x the head's pre-norm hidden row of the block's position j (bf16)
 * and prev the token draft j was drafted after. File: "DSPKCONF", u32 dim, u32 vocab, f32 w_h[dim],
 * f32 cm[vocab], little-endian. The format is John Ventura's (radiance-r9700, 9f83fe6). */
struct DraftConfHead {
    int64_t dim = 0;
    std::vector<float> wh, cm;

    bool load(const char* path, std::string* why) {
        std::FILE* f = std::fopen(path, "rb");
        if (!f) { if (why) *why = std::string("cannot open ") + path; return false; }
        char magic[8] = {};
        uint32_t dims[2] = {};
        bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "DSPKCONF", 8) == 0 &&
                  std::fread(dims, 4, 2, f) == 2 && dims[0] > 0 && dims[1] > 0 && dims[0] <= 65536 &&
                  dims[1] <= (1u << 24);
        if (ok) {
            wh.assign(dims[0], 0.0f);
            cm.assign(dims[1], 0.0f);
            ok = std::fread(wh.data(), 4, dims[0], f) == dims[0] &&
                 std::fread(cm.data(), 4, dims[1], f) == dims[1];
            /* No bytes may follow: a longer file was folded for another layout. */
            char extra;
            if (ok && std::fread(&extra, 1, 1, f) == 1) ok = false;
        }
        std::fclose(f);
        if (!ok) {
            if (why) *why = std::string(path) + " is not a folded confidence head";
            wh.clear(); cm.clear(); dim = 0;
            return false;
        }
        dim = dims[0];
        return true;
    }

    /* The logit of one draft from its bf16 hidden row; a predecessor outside the table adds 0. */
    double logit(const uint16_t* x, int32_t prev) const {
        double acc = 0.0;
        for (int64_t k = 0; k < dim; ++k) {
            const uint32_t u = (uint32_t)x[k] << 16;
            float v;
            std::memcpy(&v, &u, 4);
            acc += (double)v * (double)wh[(size_t)k];
        }
        if (prev >= 0 && (size_t)prev < cm.size()) acc += cm[(size_t)prev];
        return acc;
    }
};

}  /* namespace rad */
