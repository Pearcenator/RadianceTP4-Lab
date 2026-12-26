/* hyv4flash_dfly21_test.cpp -- host-only manifest/declare/step/refusal/schema/liveness tests and
 * standalone C++ numerical oracle for Hy4.1-flash DFly2.1 (`fuse012` + `logit_correction` +
 * `slot_scale` pre-`out_proj` + `dfly_rms_norm_eps=1e-5` + `dfly_sample_from_anchor=1` +
 * `confidence_head [1, E+rank]`) alongside Hy4.0 DFly2 backward compatibility (`slot0` +
 * `hidden_correction` + `depth=5`).
 *
 * Uses arch_fakes.h (RAD_TESTS_NO_CORE, does not link rad_core or rad_bufplan); validates buffer
 * [first_def, last_use] liveness intervals and declared read/write membership directly over the
 * recorded declare() and step() sequences. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "plugin_loader.h"

extern "C" int rad_op_domain(RadCtx*, rad_op) { return RAD_DOMAIN_DEVICE; }

#include "../arch/hyv4flash/hyv4flash.cpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int64_t kVocab = 256;
constexpr int64_t kEmbd = 64;
constexpr int64_t kLcRank = 16;
constexpr int64_t kLcInter = 64;

MetaKV hy4_base_meta() {
    RadModelMeta m{};
    m.n_embd = kEmbd;
    m.n_layers = 4;
    m.n_vocab = kVocab;
    m.n_head = 4;
    m.n_head_kv = 1;
    m.head_dim = 16;
    m.n_ff = 64;
    m.rope_theta = 10000.0f;
    m.rms_eps = 1e-6f;
    MetaKV kv(m);
    kv.set("text_config.hc_mult", "4");
    kv.set("text_config.q_lora_rank", "32");
    kv.set("text_config.kv_lora_rank", "32");
    kv.set("text_config.num_attention_heads", "4");
    kv.set("text_config.qk_nope_head_dim", "16");
    kv.set("text_config.qk_rope_head_dim", "16");
    kv.set("text_config.v_head_dim", "16");
    kv.set("text_config.intermediate_size", "64");
    kv.set("text_config.index_n_heads", "4");
    kv.set("text_config.index_head_dim", "32");
    kv.set("text_config.compressed_indexer_compress_ratio", "4");
    kv.set("text_config.compressed_indexer_group_topk", "4");
    kv.set("text_config.sliding_window", "64");
    kv.set("text_config.use_mla", "1");
    kv.set("text_config.gated_mla", "1");
    kv.set("text_config.learnable_sink", "1");
    kv.set("text_config.sandwich_norm", "1");
    kv.set("text_config.enable_ihc", "1");
    kv.set("text_config.use_dsa", "1");
    kv.set("text_config.use_compressed_indexer", "1");
    kv.set("text_config.attention_bias", "0");
    kv.set("text_config.moe_router_use_sigmoid", "1");
    kv.set("text_config.moe_router_enable_expert_bias", "1");
    kv.set("text_config.layer_types",
           "[\"sliding_attention\",\"deepseek_sparse_attention\","
           "\"sliding_attention\",\"deepseek_sparse_attention\"]");
    kv.set("text_config.mlp_layer_types", "[\"dense\",\"dense\",\"dense\",\"dense\"]");
    kv.set("dfly_num_hidden_layers", "2");
    kv.set("dfly_mask_token_id", "7");
    kv.set("dfly_target_kv_layers", "[1, 3]");
    kv.set("dfly_target_index_layer", "[1, 3]");
    kv.set("dfly_target_index_topk", "16");
    return kv;
}

MetaKV hy41_dfly21_meta() {
    MetaKV kv = hy4_base_meta();
    kv.set("dfly_block_size", "8");
    kv.set("dfly_rms_norm_eps", "1e-05");
    kv.set("dfly_mtp_fusion", "fuse012");
    kv.set("dfly_use_mtp_fuse012", "1");
    kv.set("dfly_enable_hidden_correction", "0");
    kv.set("dfly_enable_logit_correction", "1");
    kv.set("dfly_logit_correction_rank", std::to_string(kLcRank).c_str());
    kv.set("dfly_logit_correction_intermediate_size", std::to_string(kLcInter).c_str());
    kv.set("dfly_logit_correction_num_slots", "7");
    kv.set("dfly_confidence_head_with_lc", "1");
    kv.set("dfly_attn_causal", "1");
    kv.set("dfly_attn_post_proj_norm", "1");
    kv.set("dfly_sample_from_anchor", "1");
    return kv;
}

RadBuildCtx hy4_ctx(int rank = 0, int world = 1, int max_spec = 7, int64_t max_tok = 64,
                    int64_t max_seqs = 4) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = max_tok;
    c.max_seqs = max_seqs;
    c.max_ctx = 128;
    c.max_spec = max_spec;
    c.kv_dtype = RAD_BF16;
    c.scope = "";
    return c;
}

void check_schemas(const RadBuilder& b, const RadCtx& c) {
    const LoadedSchemas& lib = loaded_schemas();
    if (lib.ops.empty()) return;
    for (const RecOp& r : b.ops) {
        auto it = lib.ops.find(r.op);
        if (it == lib.ops.end()) {
            if (lib.r4d && !r.optional)
                fprintf(stderr, "    MISSING OP SCHEMA: %s\n", r.op.c_str());
            if (lib.r4d && !r.optional) REQUIRE(it != lib.ops.end());
            continue;
        }
        const int nw = (int)r.w.size();
        if (it->second.n_tab > 0) CHECK(nw - it->second.w_max >= it->second.n_tab);
        else {
            CHECK(nw >= it->second.w_req);
            CHECK(nw <= it->second.w_max);
        }
    }
    for (const RecIssue& is : c.issues) {
        const RecOp* op = b.op_of(is.op);
        REQUIRE(op);
        auto it = lib.ops.find(op->op);
        if (it == lib.ops.end()) continue;
        CHECK((int)is.opd.size() >= it->second.n_req_operands);
        CHECK((int)is.opd.size() <= it->second.n_operands);
    }
}

const RecWeight* find_w_local(const RadBuilder& b, const std::string& name) {
    for (const RecWeight& w : b.weights)
        if (w.name == name) return &w;
    return nullptr;
}

const RecBuf* find_buf_local(const RadBuilder& b, const std::string& name) {
    for (const RecBuf& buf : b.bufs)
        if (buf.name == name) return &buf;
    return nullptr;
}

rad_buf buf_handle(const RadBuilder& b, const std::string& name) {
    for (size_t i = 0; i < b.bufs.size(); ++i)
        if (b.bufs[i].name == name) return (rad_buf)(i + 1);
    return 0;
}

int count_dfly_rmsnorm_with_eps(const RadBuilder& b, double want_eps) {
    int n = 0;
    for (const RecOp& o : b.ops) {
        if (o.op != "rmsnorm" && o.op != "add_rmsnorm" && o.op != "rmsnorm_had_quant_i8g" &&
            o.op != "mla_row_norm_rope_store")
            continue;
        bool is_dfly = false;
        for (rad_weight w : o.w) {
            if (w >= 1 && (size_t)(w - 1) < b.weights.size() &&
                b.weights[(size_t)(w - 1)].name.rfind("dfly.", 0) == 0)
                is_dfly = true;
        }
        if (!is_dfly) continue;
        const RecParam* ep = param(&o, "eps");
        if (!ep) return -1;
        CHECK(std::fabs(ep->dval - want_eps) < 1e-12);
        ++n;
    }
    return n;
}

struct DraftHarness {
    RadCtx ctx{};
    RadBatch batch{};
    RadKVGroupBatch kvb{};
    std::vector<int32_t> cu, pos, tok, anc, slots, bt;

    DraftHarness(RadBuilder& b, rad_kvgroup kvg, int n_seq, int blk, int rank = 0, int world = 1) {
        const int64_t M = (int64_t)n_seq * blk;
        cu.resize((size_t)n_seq + 1);
        pos.resize((size_t)M);
        tok.resize((size_t)M);
        anc.resize((size_t)n_seq);
        for (int s = 0; s <= n_seq; ++s) cu[(size_t)s] = s * blk;
        for (int s = 0; s < n_seq; ++s) {
            anc[(size_t)s] = s;
            for (int j = 0; j < blk; ++j) {
                pos[(size_t)(s * blk + j)] = 8 + j;
                tok[(size_t)(s * blk + j)] = j == 0 ? 11 + s : 7;
            }
        }
        slots.assign((size_t)M, 0);
        bt.assign((size_t)n_seq * 16, 0);
        kvb.group = kvg;
        kvb.slot_mapping = slots.data();
        kvb.block_table = bt.data();
        kvb.block_table_pitch = 16;
        kvb.block_size = 4;
        batch.n_seq = n_seq;
        batch.n_tok = M;
        batch.draft_pass = 1;
        batch.cu_seqlens = cu.data();
        batch.positions = pos.data();
        batch.positions_h = pos.data();
        batch.token_ids = tok.data();
        batch.anchor_rows = anc.data();
        batch.n_kv_groups = 1;
        batch.kv = &kvb;
        ctx.b = &b;
        ctx.batch = &batch;
        ctx.rank = rank;
        ctx.world = world;
    }
};

rad_weight w_handle(const RadBuilder& b, const std::string& name) {
    for (size_t i = 0; i < b.weights.size(); ++i)
        if (b.weights[i].name == name) return (rad_weight)(i + 1);
    return 0;
}

struct LivenessResult {
    bool ok = true;
    std::string why;
};

/* Mirrors rad_bufplan's [first_def, last_use] check over declared ops and verifies every issued
 * transient buffer operand is declared in its op's reads or writes and lies inside its live
 * interval. Also checks that two named transient buffers overlap in lifetime when required. */
LivenessResult validate_liveness(const RadBuilder& b, const RadCtx& c,
                                 const std::string& no_alias_a = "",
                                 const std::string& no_alias_b = "") {
    LivenessResult res;
    auto fail = [&](std::string msg) {
        if (res.ok) {
            res.ok = false;
            res.why = std::move(msg);
        }
        return res;
    };
    const size_t nb = b.bufs.size();
    std::vector<int> first_def(nb, -1), last_use(nb, -1);
    for (size_t oi = 0; oi < b.ops.size(); ++oi) {
        const RecOp& op = b.ops[oi];
        auto touch = [&](rad_buf bh) {
            if (bh < 1 || (size_t)bh > nb) return;
            const size_t bi = (size_t)(bh - 1);
            if (first_def[bi] < 0) first_def[bi] = (int)oi;
            last_use[bi] = (int)oi;
        };
        for (rad_buf bh : op.reads) touch(bh);
        for (rad_buf bh : op.writes) touch(bh);
    }
    for (size_t ii = 0; ii < c.issues.size(); ++ii) {
        const RecIssue& is = c.issues[ii];
        if (is.op < 1 || (size_t)is.op > b.ops.size()) continue;
        const int oi = (int)(is.op - 1);
        const RecOp& op = b.ops[(size_t)oi];
        for (size_t k = 0; k < is.opd.size(); ++k) {
            const RadOperand& od = is.opd[k];
            if (od.kind != RAD_OPK_BUF || od.handle < 1 || (size_t)od.handle > nb) continue;
            const size_t bi = (size_t)(od.handle - 1);
            const RecBuf& buf = b.bufs[bi];
            if (buf.d.kind == RAD_BUF_PERSIST) continue;
            if (op.uses_declared) {
                const bool in_r = std::find(op.reads.begin(), op.reads.end(), od.handle) != op.reads.end();
                const bool in_w = std::find(op.writes.begin(), op.writes.end(), od.handle) != op.writes.end();
                if (!in_r && !in_w)
                    return fail("issue #" + std::to_string(ii) + " (" + op.op + ") uses undeclared buffer '" +
                                buf.name + "'");
            }
            if (first_def[bi] < 0 || oi < first_def[bi] || oi > last_use[bi])
                return fail("issue #" + std::to_string(ii) + " (" + op.op + ") uses buffer '" +
                            buf.name + "' at op " + std::to_string(oi) + " outside [" +
                            std::to_string(first_def[bi]) + ", " + std::to_string(last_use[bi]) + "]");
        }
    }
    if (!no_alias_a.empty() && !no_alias_b.empty()) {
        int ia = -1, ib = -1;
        for (size_t i = 0; i < nb; ++i) {
            if (b.bufs[i].name == no_alias_a) ia = (int)i;
            if (b.bufs[i].name == no_alias_b) ib = (int)i;
        }
        if (ia < 0 || ib < 0) return fail("missing overlap check buffer");
        const bool overlap = first_def[(size_t)ia] <= last_use[(size_t)ib] &&
                             first_def[(size_t)ib] <= last_use[(size_t)ia];
        if (!overlap)
            return fail("buffers '" + no_alias_a + "' [" + std::to_string(first_def[(size_t)ia]) +
                        ", " + std::to_string(last_use[(size_t)ia]) + "] and '" + no_alias_b +
                        "' [" + std::to_string(first_def[(size_t)ib]) + ", " +
                        std::to_string(last_use[(size_t)ib]) + "] do not overlap");
    }
    return res;
}

rad_kvgroup sparse_kv_handle(const RadBuilder& b) {
    for (size_t i = 0; i < b.kv_groups.size(); ++i)
        if (b.kv_groups[i].name == "kv_latent_sparse") return (rad_kvgroup)(i + 1);
    return 0;
}

/* Bf16 round-to-nearest-even helpers for the independent numerical oracle. */
float bf16_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    u &= 0xffff0000u;
    float y = 0.0f;
    std::memcpy(&y, &u, sizeof y);
    return y;
}

std::vector<float> rmsnorm_ref(const std::vector<float>& x, int rows, int cols,
                               const std::vector<float>& g, double eps) {
    std::vector<float> out((size_t)rows * cols);
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double v = x[(size_t)r * cols + c];
            ss += v * v;
        }
        const float inv = (float)(1.0 / std::sqrt(ss / (double)cols + eps));
        for (int c = 0; c < cols; ++c)
            out[(size_t)r * cols + c] = bf16_rne(x[(size_t)r * cols + c] * inv * g[c]);
    }
    return out;
}

std::vector<float> matmul_nt_f32(const std::vector<float>& a, int M, int K,
                                 const std::vector<float>& w, int N, bool round_bf16) {
    std::vector<float> out((size_t)M * N, 0.0f);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k)
                acc += (double)a[(size_t)m * K + k] * (double)w[(size_t)n * K + k];
            out[(size_t)m * N + n] = round_bf16 ? bf16_rne((float)acc) : (float)acc;
        }
    return out;
}

}  // namespace

TEST(hyv4flash_dfly21_manifest_declare_tp1_and_tp4) {
    MetaKV mk = hy41_dfly21_meta();
    for (int world : { 1, 4 }) {
        RadBuilder b;
        RadBuildCtx ctx = hy4_ctx(world > 1 ? 1 : 0, world, 7);
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& df = hyv4flash::models[ctx.rank]->df;
        REQUIRE(df.served);
        CHECK(df.fuse012);
        CHECK(!df.hidden_correction);
        CHECK(df.logit_correction);
        CHECK(df.sample_from_anchor);
        CHECK_EQ(df.slot_offset(), 0);
        CHECK_EQ(df.block_size, 8);
        CHECK_EQ(df.max_depth, 7);
        CHECK_EQ(df.depth, 7);
        CHECK_EQ(df.block, 7);
        CHECK_EQ(df.block_lo, 4);
        CHECK(std::fabs(df.dfly_eps - 1e-5) < 1e-12);
        CHECK_EQ(std::string(b.drafter.name), std::string("dfly2.1"));
        CHECK_EQ(b.drafter.depth, 7);
        CHECK_EQ(b.drafter.block, (int64_t)7);
        CHECK_EQ(b.drafter.kind, (int)RAD_DRAFT_BLOCK);

        /* sample_from_anchor=true: op_rowk_1 and st.op_rowk start at 0; short block has 4 rounds. */
        REQUIRE(df.op_rowk_1 != 0);
        CHECK_EQ(pint(b.op_of(df.op_rowk_1), "start"), 0);
        for (int k = 0; k < 7; ++k) {
            CHECK_EQ(pint(b.op_of(df.steps[(size_t)k].op_rowk), "start"), k);
            if (k < 4) {
                REQUIRE(df.steps[(size_t)k].op_rowk_lo != 0);
                CHECK_EQ(pint(b.op_of(df.steps[(size_t)k].op_rowk_lo), "start"), k);
            } else {
                CHECK_EQ(df.steps[(size_t)k].op_rowk_lo, (rad_op)0);
            }
        }
        /* fuse012 uses dedicated slot-1/2 ops declared strictly after slot 0's scatter. */
        CHECK(df.op_ea_s != 0 && df.op_ea_s != df.op_ea);
        CHECK(df.op_fadd_s != 0 && df.op_fadd_s != df.op_fadd);
        CHECK(df.op_scatter_s != 0 && df.op_scatter_s != df.op_scatter);
        CHECK(df.op_ea_s > df.op_scatter);
        CHECK(df.op_fgate1 > df.op_scatter && df.op_fgate2 > df.op_scatter);
        CHECK(df.op_fadd_s > df.op_fgate2 && df.op_scatter_s > df.op_fadd_s);

        /* New DFly2.1 tensors present; removed DFly2.0 hidden_correction tensors absent. */
        CHECK(find_w_local(b, "dfly.fusion_gate1") != nullptr);
        CHECK(find_w_local(b, "dfly.fusion_gate2") != nullptr);
        for (const char* gone : { "dfly.correct_embed_norm.weight", "dfly.correct_hidden_norm.weight",
                                  "dfly.correct_gate.weight", "dfly.correct_up.weight",
                                  "dfly.correct_down.weight" })
            CHECK(find_w_local(b, gone) == nullptr);

        const RecWeight* lc_en = find_w_local(b, "dfly.lc_embed_norm.weight");
        const RecWeight* lc_hn = find_w_local(b, "dfly.lc_hidden_norm.weight");
        const RecWeight* lc_g = find_w_local(b, "dfly.lc_gate.weight");
        const RecWeight* lc_u = find_w_local(b, "dfly.lc_up.weight");
        const RecWeight* lc_d = find_w_local(b, "dfly.lc_down.weight");
        const RecWeight* lc_o = find_w_local(b, "dfly.lc_out.weight");
        const RecWeight* lc_s = find_w_local(b, "dfly.lc_slot_scale");
        const RecWeight* conf = find_w_local(b, "dfly.confidence.weight");
        REQUIRE(lc_en && lc_hn && lc_g && lc_u && lc_d && lc_o && lc_s && conf);

        CHECK_EQ(lc_g->d.shape[0], kLcInter / world);
        CHECK_EQ(lc_g->d.shape[1], 2 * kEmbd);
        CHECK_EQ(lc_g->d.shard, world > 1 ? (int)RAD_SHARD_ROW : (int)RAD_SHARD_NONE);
        CHECK_EQ(lc_u->d.shape[0], kLcInter / world);
        CHECK_EQ(lc_u->d.shape[1], 2 * kEmbd);
        CHECK_EQ(lc_u->d.shard, world > 1 ? (int)RAD_SHARD_ROW : (int)RAD_SHARD_NONE);
        CHECK_EQ(lc_d->d.dtype, (uint32_t)RAD_BF16);
        CHECK_EQ(lc_d->d.shape[0], kLcRank);
        CHECK_EQ(lc_d->d.shape[1], kLcInter / world);
        CHECK_EQ(lc_d->d.shard, world > 1 ? (int)RAD_SHARD_COL : (int)RAD_SHARD_NONE);
        CHECK_EQ(lc_o->d.dtype, (uint32_t)RAD_BF16);
        CHECK_EQ(lc_o->d.shape[0], kVocab / world);
        CHECK_EQ(lc_o->d.shape[1], kLcRank);
        CHECK_EQ(lc_o->d.shard, world > 1 ? (int)RAD_SHARD_ROW : (int)RAD_SHARD_NONE);
        CHECK_EQ(lc_s->d.dtype, (uint32_t)RAD_F32);
        CHECK_EQ(lc_s->d.shape[0], 7);
        CHECK_EQ(lc_s->d.shard, (int)RAD_SHARD_NONE);
        CHECK_EQ(conf->d.shape[0], 1);
        CHECK_EQ(conf->d.shape[1], kEmbd + kLcRank);

        /* Generalized dfly_sel width: G + 1 + depth / pool = 4 + 1 + 7/4 = 6. */
        int n_sel = 0;
        for (const RecOp& o : b.ops)
            if (o.op == "dfly_sel") {
                CHECK_EQ(pint(&o, "blocks"), 4 + 1 + 7 / 4);
                ++n_sel;
            }
        CHECK_EQ(n_sel, 2);

        /* Every DFly RMSNorm uses dfly_rms_norm_eps = 1e-5 (not trunk's 1e-6). */
        CHECK(count_dfly_rmsnorm_with_eps(b, 1e-5) >= 10);

        /* Base logits_gemm is batched over 1..depth*S. */
        int n_batched_head = 0;
        for (const RecOp& o : b.ops)
            if (o.op == "logits_gemm" && pint(&o, "n_embd") == kEmbd) {
                const RecParam* mp = param(&o, "M");
                if (mp && mp->ihi == 7 * 4) ++n_batched_head;
            }
        CHECK_EQ(n_batched_head, 1);

        /* Step sequence verification (full block = 7, rounds = 7; short block = 4, rounds = 4). */
        for (int blk : { 7, 4 }) {
            const int rounds = blk == 7 ? 7 : 4;
            DraftHarness h(b, sparse_kv_handle(b), 2, blk, ctx.rank, world);
            hyv4flash::step(&h.ctx, &h.batch);
            CHECK(h.ctx.step_fail.empty());
            check_schemas(b, h.ctx);
            const LivenessResult lv = validate_liveness(b, h.ctx, "dfly.fusion_out", "dfly.anchor_embed");
            if (!lv.ok) fprintf(stderr, "    LIVENESS FAIL: %s\n", lv.why.c_str());
            CHECK(lv.ok);

            /* fuse012 applies gate, gate1, gate2 and scatters 3 slots. */
            int n_fuse_sc = 0, n_lc_scale = 0, n_lc_out = 0, n_lc_add = 0;
            long last_scale = -1, last_out = -1, last_add = -1, last_ar_lc = -1;
            const rad_weight ss_w = w_handle(b, "dfly.lc_slot_scale");
            for (size_t i = 0; i < h.ctx.issues.size(); ++i) {
                const RecIssue& is = h.ctx.issues[i];
                const RecOp* op = b.op_of(is.op);
                REQUIRE(op);
                if (op->op == "scatter_rows") ++n_fuse_sc;
                if (op->op == "all_reduce" && pint(op, "numel") == kLcRank) last_ar_lc = (long)i;
                if (op->op == "mul_weight" && pint(op, "scalar") == 1) {
                    REQUIRE(is.opd.size() >= 2);
                    CHECK_EQ(is.opd[1].handle, ss_w);
                    CHECK_EQ(is.opd[1].offset, (int64_t)n_lc_scale);
                    CHECK_EQ(is.opd[1].rows, (int64_t)1);
                    last_scale = (long)i;
                    ++n_lc_scale;
                }
                if (op->op == "logits_gemm" && pint(op, "n_embd") == kLcRank) {
                    CHECK(last_scale >= 0 && last_scale < (long)i);
                    if (world > 1) CHECK(last_ar_lc >= 0 && last_ar_lc < last_scale);
                    last_out = (long)i;
                    ++n_lc_out;
                }
                if (op->op == "add" && param(op, "dtype") && param(op, "dtype")->sval == "f32") {
                    CHECK(last_out >= 0 && last_out < (long)i);
                    last_add = (long)i;
                    ++n_lc_add;
                }
            }
            CHECK_EQ(n_fuse_sc, 3);
            CHECK_EQ(n_lc_scale, rounds);
            CHECK_EQ(n_lc_out, rounds);
            CHECK_EQ(n_lc_add, rounds);
            CHECK(last_add > last_out);
        }
    }
}

TEST(hyv4flash_dfly20_backward_compatibility) {
    MetaKV mk = hy4_base_meta();
    RadBuilder b;
    RadBuildCtx ctx = hy4_ctx(0, 1, 5);
    REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
    const auto& df = hyv4flash::models[0]->df;
    REQUIRE(df.served);
    CHECK(!df.fuse012);
    CHECK(df.hidden_correction);
    CHECK(!df.logit_correction);
    CHECK_EQ(df.block_size, 6);
    CHECK_EQ(df.max_depth, 5);
    CHECK(std::fabs(df.dfly_eps - 1e-6) < 1e-12);
    CHECK_EQ(std::string(b.drafter.name), std::string("dfly2"));
    CHECK(find_w_local(b, "dfly.fusion_gate1") == nullptr);
    CHECK(find_w_local(b, "dfly.lc_out.weight") == nullptr);
    CHECK(find_w_local(b, "dfly.correct_gate.weight") != nullptr);
    const RecWeight* conf = find_w_local(b, "dfly.confidence.weight");
    REQUIRE(conf);
    CHECK_EQ(conf->d.shape[1], kEmbd);
    CHECK(count_dfly_rmsnorm_with_eps(b, 1e-6) >= 10);

    DraftHarness h(b, sparse_kv_handle(b), 1, 6);
    hyv4flash::step(&h.ctx, &h.batch);
    CHECK(h.ctx.step_fail.empty());
    check_schemas(b, h.ctx);

    /* Depth 6 is still refused on Hy4.0 (default dfly_block_size = 6). */
    RadBuilder b6;
    RadBuildCtx ctx6 = hy4_ctx(0, 1, 6);
    REQUIRE_EQ(hyv4flash::declare(&b6, mk.meta(), &ctx6), RAD_OK);
    CHECK(!hyv4flash::models[0]->df.served);
    CHECK(hyv4flash::models[0]->df.why.find("1 to 5") != std::string::npos);
}

TEST(hyv4flash_dfly21_refuses_invalid_configs) {
    auto expect_refuse = [](MetaKV& mk, int max_spec, int world, const char* needle) {
        RadBuilder b;
        RadBuildCtx ctx = hy4_ctx(0, world, max_spec);
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& df = hyv4flash::models[0]->df;
        CHECK(!df.served);
        CHECK(df.why.find(needle) != std::string::npos);
    };

    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_enable_hidden_correction", "1"); expect_refuse(m, 7, 1, "cannot both"); }
    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_enable_logit_correction", "0"); expect_refuse(m, 7, 1, "must be enabled"); }
    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_attn_causal", "0"); expect_refuse(m, 7, 1, "non-causal"); }
    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_logit_correction_num_slots", "6"); expect_refuse(m, 7, 1, "smaller than"); }
    { MetaKV m = hy41_dfly21_meta(); expect_refuse(m, 8, 1, "1 to 7"); }
    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_mtp_fusion", "slot0"); expect_refuse(m, 7, 1, "disagrees"); }
    { MetaKV m = hy4_base_meta(); m.set("dfly_confidence_head_with_lc", "1"); expect_refuse(m, 5, 1, "requires"); }
    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_rms_norm_eps", "0"); expect_refuse(m, 7, 1, "positive"); }
    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_logit_correction_rank", "12"); expect_refuse(m, 7, 1, "divisible by 8"); }
    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_logit_correction_intermediate_size", "66"); expect_refuse(m, 7, 4, "evenly"); }

    /* Omitting dfly_enable_hidden_correction when dfly_enable_logit_correction=1 defaults it off. */
    {
        MetaKV m = hy41_dfly21_meta();
        m.drop("dfly_enable_hidden_correction");
        RadBuilder b;
        RadBuildCtx ctx = hy4_ctx(0, 1, 7);
        REQUIRE_EQ(hyv4flash::declare(&b, m.meta(), &ctx), RAD_OK);
        CHECK(hyv4flash::models[0]->df.served);
        CHECK(!hyv4flash::models[0]->df.hidden_correction);
        CHECK(hyv4flash::models[0]->df.logit_correction);
    }
}

TEST(hyv4flash_dfly21_depth1_sample_from_anchor) {
    MetaKV mk = hy41_dfly21_meta();
    RadBuilder b;
    RadBuildCtx ctx = hy4_ctx(0, 1, 1);
    REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
    const auto& df = hyv4flash::models[0]->df;
    REQUIRE(df.served);
    CHECK(df.sample_from_anchor);
    CHECK_EQ(df.depth, 1);
    CHECK_EQ(df.block, 2);     /* rad_builder requires block >= 2 */
    CHECK_EQ(df.block_lo, 0);
    CHECK_EQ(b.drafter.block, (int64_t)2);
    CHECK_EQ(pint(b.op_of(df.steps[0].op_rowk), "start"), 0);
    DraftHarness h(b, sparse_kv_handle(b), 1, 2, 0, 1);
    hyv4flash::step(&h.ctx, &h.batch);
    CHECK(h.ctx.step_fail.empty());
    check_schemas(b, h.ctx);
    const LivenessResult lv = validate_liveness(b, h.ctx, "dfly.fusion_out", "dfly.anchor_embed");
    if (!lv.ok) fprintf(stderr, "    LIVENESS FAIL: %s\n", lv.why.c_str());
    CHECK(lv.ok);
}

TEST(hyv4flash_dfly21_liveness_validator_catches_old_fuse012_bug) {
    /* Recreates the f496d9cf defect: op_ea declared for (x, row0 -> pe) and reused with
     * (x, row_s -> ea), with op_row1 declared before op_scatter so row_s expires early. */
    RadBuilder b;
    RadBufDecl bd{};
    bd.kind = RAD_BUF_TRANSIENT;
    bd.dtype = RAD_BF16;
    bd.rank = 2;
    bd.shape[0] = 4;
    bd.shape[1] = 16;
    const rad_buf x = rad_decl_buffer(&b, "x", &bd);
    const rad_buf pe = rad_decl_buffer(&b, "pe", &bd);
    const rad_buf ea = rad_decl_buffer(&b, "ea", &bd);
    const rad_buf fu = rad_decl_buffer(&b, "fu", &bd);
    const rad_buf row0 = rad_decl_buffer(&b, "row0", &bd);
    const rad_buf row_s = rad_decl_buffer(&b, "row_s", &bd);

    const rad_op op_row1 = hyv4flash::mk(&b, "iota", {}, {}, {}, { row_s });
    const rad_op op_ea = hyv4flash::mk(&b, "gather_rows", {}, {}, { x, row0 }, { pe });
    const rad_op op_fgate = hyv4flash::mk(&b, "mul_weight", {}, {}, { fu }, { fu });
    const rad_op op_scatter = hyv4flash::mk(&b, "scatter_rows", {}, {}, { ea, row0, x }, { x });
    (void)op_row1; (void)op_fgate;

    RadCtx c{};
    c.b = &b;
    /* Reusing op_ea with row_s and ea must fail validate_liveness. */
    c.issues.push_back({ op_ea, { RAD_B(x), RAD_B(row_s), RAD_B(ea) }, 1, 0 });
    c.issues.push_back({ op_scatter, { RAD_B(ea), RAD_B(row_s), RAD_B(x) }, 1, 0 });
    CHECK(!validate_liveness(b, c).ok);
}

TEST(hyv4flash_dfly21_numerical_parity_tp1_and_tp4) {
    /* Independent oracle verifying fuse012 + logit_correction + pre-out_proj slot_scale +
     * dfly_rms_norm_eps=1e-5 + TP4 vocab-sharded equivalence on identical inputs. */
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    auto gen = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = bf16_rne(nd(rng));
        return v;
    };
    const int E = 32, R = 16, I = 32, V = 64, blk = 8, rounds = 7, W = 4;
    auto x_block = gen((size_t)blk * E);
    auto h_anc = gen(E);
    auto enorm = gen(E), hnorm = gen(E), gate = gen(E), gate1 = gen(E), gate2 = gen(E);
    auto eh = gen((size_t)E * 2 * E);
    auto lc_en = gen(E), lc_hn = gen(E);
    auto lc_g = gen((size_t)I * 2 * E), lc_u = gen((size_t)I * 2 * E);
    auto lc_d = gen((size_t)R * I), lc_o = gen((size_t)V * R), head = gen((size_t)V * E);
    std::vector<float> slot_scale = { 0.1f, -0.25f, 0.5f, 0.75f, 1.1f, -0.4f, 0.9f };
    auto z = gen((size_t)blk * E);
    auto prev_emb = gen((size_t)rounds * E);

    /* fuse012 check */
    std::vector<float> cat_f(2 * E);
    auto fe = rmsnorm_ref(std::vector<float>(x_block.begin(), x_block.begin() + E), 1, E, enorm, 1e-5);
    auto fh = rmsnorm_ref(h_anc, 1, E, hnorm, 1e-5);
    std::copy(fe.begin(), fe.end(), cat_f.begin());
    std::copy(fh.begin(), fh.end(), cat_f.begin() + E);
    auto fused = matmul_nt_f32(cat_f, 1, 2 * E, eh, E, true);
    auto x_out = x_block;
    for (int i = 0; i < E; ++i) {
        x_out[i] = bf16_rne(x_out[i] + bf16_rne(fused[i] * gate[i]));
        x_out[E + i] = bf16_rne(x_out[E + i] + bf16_rne(fused[i] * gate1[i]));
        x_out[2 * E + i] = bf16_rne(x_out[2 * E + i] + bf16_rne(fused[i] * gate2[i]));
    }
    /* Slot 3..7 untouched by fuse012. */
    for (int i = 3 * E; i < blk * E; ++i) CHECK_EQ(x_out[i], x_block[i]);

    /* 1-rank logit_correction with pre-out_proj slot_scale. */
    auto compute_logits = [&](int k, int v0, int vw, bool sharded_tp4) {
        std::vector<float> zk(z.begin() + (size_t)(k + 1) * E, z.begin() + (size_t)(k + 2) * E);
        std::vector<float> pe(prev_emb.begin() + (size_t)k * E, prev_emb.begin() + (size_t)(k + 1) * E);
        auto hn = rmsnorm_ref(zk, 1, E, lc_hn, 1e-5);
        auto en = rmsnorm_ref(pe, 1, E, lc_en, 1e-5);
        std::vector<float> cc(2 * E);
        std::copy(hn.begin(), hn.end(), cc.begin());
        std::copy(en.begin(), en.end(), cc.begin() + E);
        std::vector<float> head_s(head.begin() + (size_t)v0 * E, head.begin() + (size_t)(v0 + vw) * E);
        auto base = matmul_nt_f32(zk, 1, E, head_s, vw, false);

        std::vector<float> low(R, 0.0f);
        if (!sharded_tp4) {
            auto g = matmul_nt_f32(cc, 1, 2 * E, lc_g, I, true);
            auto u = matmul_nt_f32(cc, 1, 2 * E, lc_u, I, true);
            std::vector<float> act(I);
            for (int i = 0; i < I; ++i) act[i] = bf16_rne((g[i] / (1.0f + std::exp(-g[i]))) * u[i]);
            low = matmul_nt_f32(act, 1, I, lc_d, R, true);
        } else {
            const int Iw = I / W;
            for (int r = 0; r < W; ++r) {
                std::vector<float> gs(lc_g.begin() + (size_t)r * Iw * 2 * E,
                                      lc_g.begin() + (size_t)(r + 1) * Iw * 2 * E);
                std::vector<float> us(lc_u.begin() + (size_t)r * Iw * 2 * E,
                                      lc_u.begin() + (size_t)(r + 1) * Iw * 2 * E);
                auto g = matmul_nt_f32(cc, 1, 2 * E, gs, Iw, true);
                auto u = matmul_nt_f32(cc, 1, 2 * E, us, Iw, true);
                std::vector<float> act(Iw);
                for (int i = 0; i < Iw; ++i)
                    act[i] = bf16_rne((g[i] / (1.0f + std::exp(-g[i]))) * u[i]);
                std::vector<float> ds((size_t)R * Iw);
                for (int row = 0; row < R; ++row)
                    for (int col = 0; col < Iw; ++col)
                        ds[(size_t)row * Iw + col] = lc_d[(size_t)row * I + r * Iw + col];
                auto part = matmul_nt_f32(act, 1, Iw, ds, R, true);
                for (int i = 0; i < R; ++i) low[i] += part[i];
            }
            for (int i = 0; i < R; ++i) low[i] = bf16_rne(low[i]);
        }
        std::vector<float> scaled(R);
        for (int i = 0; i < R; ++i) scaled[i] = bf16_rne(low[i] * slot_scale[k]);
        std::vector<float> out_s(lc_o.begin() + (size_t)v0 * R, lc_o.begin() + (size_t)(v0 + vw) * R);
        auto corr = matmul_nt_f32(scaled, 1, R, out_s, vw, false);
        std::vector<float> res(vw);
        for (int v = 0; v < vw; ++v) res[v] = base[v] + corr[v];
        return res;
    };

    for (int k = 0; k < rounds; ++k) {
        auto full = compute_logits(k, 0, V, false);
        std::vector<float> stitched;
        const int Vw = V / W;
        for (int r = 0; r < W; ++r) {
            auto part = compute_logits(k, r * Vw, Vw, true);
            stitched.insert(stitched.end(), part.begin(), part.end());
        }
        float max_diff = 0.0f;
        for (int v = 0; v < V; ++v) max_diff = std::max(max_diff, std::fabs(full[v] - stitched[v]));
        CHECK(max_diff < 5e-2f);
        /* Verify eps = 1e-5 differs meaningfully from 1e-6 on small-variance rows. */
        std::vector<float> tiny(E, 1e-3f);
        auto n5 = rmsnorm_ref(tiny, 1, E, lc_hn, 1e-5);
        auto n6 = rmsnorm_ref(tiny, 1, E, lc_hn, 1e-6);
        float eps_diff = 0.0f;
        for (int i = 0; i < E; ++i) eps_diff = std::max(eps_diff, std::fabs(n5[i] - n6[i]));
        CHECK(eps_diff > 1e-4f);
    }
}

TEST(hyv4flash_dfly21_q_split_rope_single_launch_and_fallback) {
    MetaKV mk = hy41_dfly21_meta();
    auto count_ops = [](const RadBuilder& b, const char* name) {
        int n = 0;
        for (const RecOp& o : b.ops)
            if (o.op == name) ++n;
        return n;
    };
    /* Fused: one q_split_rope per draft layer, no q-side `rope` (the key's stays), and the
     * step issues the fused op once a layer with `rope_pos` omitted from the attention. */
    {
        RadBuilder b;
        RadBuildCtx ctx = hy4_ctx(0, 1, 7);
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& df = hyv4flash::models[0]->df;
        REQUIRE(df.served);
        CHECK_EQ(count_ops(b, "q_split_rope"), 2);
        /* The fused input is a flat rank-2 view; q_nope/q_rope were already rank 2. */
        const RecBuf* qf = find_buf_local(b, "dfly.q_flat");
        const RecBuf* q3 = find_buf_local(b, "dfly.q");
        const RecBuf* qn = find_buf_local(b, "dfly.q_nope");
        const RecBuf* qr = find_buf_local(b, "dfly.q_rope");
        REQUIRE(qf && q3 && qn && qr);
        CHECK_EQ(qf->d.rank, 2u);
        CHECK_EQ(qf->d.shape[0], df.Md);
        CHECK_EQ(qf->d.shape[1], 4 * (16 + 16));
        CHECK_EQ(q3->d.rank, 3u);  /* the fallback's per-head slices keep their view */
        CHECK_EQ(q3->d.shape[1], 4);
        CHECK_EQ(q3->d.shape[2], 16 + 16);
        CHECK_EQ(qn->d.rank, 2u);
        CHECK_EQ(qn->d.shape[1], 4 * 16);
        CHECK_EQ(qr->d.rank, 2u);
        CHECK_EQ(qr->d.shape[1], 4 * 16);
        const rad_buf qf_h = buf_handle(b, "dfly.q_flat");
        const rad_buf qn_h = buf_handle(b, "dfly.q_nope");
        const rad_buf qr_h = buf_handle(b, "dfly.q_rope");
        for (const auto& d : df.lay) {
            REQUIRE(d.op_qsplit != 0);
            CHECK_EQ(d.op_qn, (rad_op)0);
            CHECK_EQ(d.op_qr, (rad_op)0);
            CHECK_EQ(d.op_q_rope, (rad_op)0);
            CHECK_EQ(d.q_b_out, qf_h);
            const RecOp* o = b.op_of(d.op_qsplit);
            REQUIRE(o);
            CHECK_EQ(pint(o, "n_head"), 4);
            CHECK_EQ(pint(o, "nope_dim"), 16);
            CHECK_EQ(pint(o, "rotary_dim"), 16);
            CHECK(std::find(o->reads.begin(), o->reads.end(), qf_h) != o->reads.end());
        }
        DraftHarness h(b, sparse_kv_handle(b), 1, 7);
        hyv4flash::step(&h.ctx, &h.batch);
        CHECK(h.ctx.step_fail.empty());
        int n_qsplit = 0, n_attn = 0, n_attn_with_pos = 0;
        for (const RecIssue& is : h.ctx.issues) {
            const RecOp* o = b.op_of(is.op);
            REQUIRE(o);
            if (o->op == "q_split_rope") {
                ++n_qsplit;
                /* Issued as {q_flat, pos, q_nope, q_rope}, all full-width rank-2 views. */
                REQUIRE(is.opd.size() == 4);
                CHECK_EQ(is.opd[0].handle, qf_h);
                CHECK_EQ(is.opd[0].rows, (int64_t)7);
                CHECK_EQ(is.opd[0].cols, (int64_t)0);
                CHECK_EQ(is.opd[0].offset, (int64_t)0);
                CHECK_EQ(is.opd[2].handle, qn_h);
                CHECK_EQ(is.opd[3].handle, qr_h);
            }
            if (o->op == "mla_attn_sel_sink") {
                ++n_attn;
                if (is.opd.size() > 7) ++n_attn_with_pos;  /* 7 + optional rope_pos */
            }
        }
        CHECK_EQ(n_qsplit, 2);
        CHECK_EQ(n_attn, 2);
        CHECK_EQ(n_attn_with_pos, 0);
    }
    /* Fallback: q_split_rope undeclared -> the two copies plus the q-side `rope` declare, and
     * the attention keeps `rope_pos`. */
    {
        RadBuilder b;
        b.undeclared.insert("q_split_rope");
        RadBuildCtx ctx = hy4_ctx(0, 1, 7);
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& df = hyv4flash::models[0]->df;
        REQUIRE(df.served);
        CHECK_EQ(count_ops(b, "q_split_rope"), 0);
        const RecBuf* q3 = find_buf_local(b, "dfly.q");
        REQUIRE(q3);
        CHECK_EQ(q3->d.rank, 3u);
        const rad_buf q_h = buf_handle(b, "dfly.q");
        for (const auto& d : df.lay) {
            CHECK_EQ(d.op_qsplit, (rad_op)0);
            CHECK_EQ(d.q_b_out, q_h);
            REQUIRE(d.op_qn != 0 && d.op_qr != 0 && d.op_q_rope != 0);
        }
        DraftHarness h(b, sparse_kv_handle(b), 1, 7);
        hyv4flash::step(&h.ctx, &h.batch);
        CHECK(h.ctx.step_fail.empty());
        int n_attn_with_pos = 0;
        for (const RecIssue& is : h.ctx.issues) {
            const RecOp* o = b.op_of(is.op);
            REQUIRE(o);
            if (o->op == "mla_attn_sel_sink" && is.opd.size() > 7) ++n_attn_with_pos;
        }
        CHECK_EQ(n_attn_with_pos, 2);
    }
}

/* The four-rank AR+iHC junction's fused bound: kjRows4 = 128, so aggregate M=65..128 (c=8..16
 * DFly2.1 depth-5 verify) stays on the one-shot ar_rmsnorm_ihc_junction and only M>128 falls
 * back to add + all_reduce + rmsnorm_ihc_junction in Junction::step. The bound is the declared
 * M range (the ArInst slot is sized for it), so assert it at both the helper and the declare. */
TEST(hyv4flash_junction_ar_rows_cap128) {
    CHECK_EQ(hyv4flash::junction_ar_rows(4, 1), 1);
    CHECK_EQ(hyv4flash::junction_ar_rows(4, 64), 64);
    CHECK_EQ(hyv4flash::junction_ar_rows(4, 65), 65);
    CHECK_EQ(hyv4flash::junction_ar_rows(4, 128), 128);
    CHECK_EQ(hyv4flash::junction_ar_rows(4, 129), 128);
    CHECK_EQ(hyv4flash::junction_ar_rows(4, 4096), 128);
    CHECK_EQ(hyv4flash::junction_ar_rows(1, 128), 0);
    CHECK_EQ(hyv4flash::junction_ar_rows(2, 128), 0);
    CHECK_EQ(hyv4flash::junction_ar_rows(3, 128), 0);
    for (int64_t max_tok : { 64, 65, 128, 129, 256 }) {
        RadBuilder b;
        RadBuildCtx ctx = hy4_ctx(1, 4, 7, max_tok);
        REQUIRE_EQ(hyv4flash::declare(&b, hy41_dfly21_meta().meta(), &ctx), RAD_OK);
        int n_ar = 0;
        for (const RecOp& o : b.ops) {
            if (o.op != "ar_rmsnorm_ihc_junction") continue;
            ++n_ar;
            const RecParam* m = param(&o, "M");
            REQUIRE(m);
            CHECK_EQ(m->ival, 1);
            CHECK_EQ(m->ihi, max_tok < 128 ? max_tok : 128);
            CHECK_EQ(pint(&o, "world_size"), 4);
        }
        CHECK(n_ar > 0);
    }
}

RAD_TEST_MAIN()
