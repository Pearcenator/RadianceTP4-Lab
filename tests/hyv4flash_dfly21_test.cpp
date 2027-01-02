/* hyv4flash_dfly21_test.cpp -- host-only manifest/declare/step/refusal/schema/liveness tests and
 * standalone C++ numerical oracle for Hy4.1-flash DFly2.1 (`fuse012` + `logit_correction` +
 * `slot_scale` pre-`out_proj` + `dfly_rms_norm_eps=1e-5` + `dfly_sample_from_anchor=1` +
 * `confidence_head [1, E+rank]`, coupled proposals, short block, IQ8R/block-FP8 linears, and
 * config refusals) alongside Hy4.0 DFly2 backward compatibility (`slot0` + `hidden_correction` +
 * `depth=5`).
 *
 * Uses arch_fakes.h (RAD_TESTS_NO_CORE, does not link rad_core or rad_bufplan); validates buffer
 * [first_def, last_use] liveness intervals and declared read/write membership directly over the
 * recorded declare() and step() sequences. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "plugin_loader.h"
#include "rad_test.h"

extern "C" int rad_op_domain(RadCtx*, rad_op) { return RAD_DOMAIN_DEVICE; }

#include "../arch/hyv4flash/hyv4flash.cpp"

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

using rad::arch::RAD_I8_GROUP_WIDE;
using rad_fake::build_ctx;
using rad_fake::count_issued;
using rad_fake::count_op;
using rad_fake::find_w;
using rad_fake::issued_ops;
using rad_fake::kit;
using rad_fake::pint;
using rad_fake::query_pass;
using rad_fake::run_passes;
using rad_fake::spec_ctx;

RadEncoding make_bf16_enc() { return rad_enc_plain(RAD_BF16); }

RadEncoding make_iq8r_enc() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_U8, 1, RAD_I8_GROUP_WIDE);
    rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0);
    return e;
}

MetaKV make_hy4_meta(bool dfly21, int lc_slots = 7, int64_t n_vocab = 256) {
    RadModelMeta m{};
    m.arch_id = "hyv4flash";
    m.name = dfly21 ? "hy41-flash-unit" : "hy4-flash-unit";
    m.quant = "";
    m.n_layers = 4;
    m.n_embd = 512;
    m.n_head = 8;
    m.n_head_kv = 8;
    m.head_dim = 128;
    m.n_ff = 512;
    m.n_vocab = n_vocab;
    m.n_ctx_train = 4096;
    m.n_expert = 4;
    m.n_expert_used = 2;
    m.rms_eps = 1e-6f;
    m.rope_theta = 1e4f;
    m.rope_scale = 1.0f;

    MetaKV k(m);
    k.set("hc_mult", "2")
        .set("q_lora_rank", "512")
        .set("kv_lora_rank", "512")
        .set("num_attention_heads", "8")
        .set("qk_nope_head_dim", "64")
        .set("qk_rope_head_dim", "64")
        .set("v_head_dim", "64")
        .set("intermediate_size", "512")
        .set("moe_intermediate_size", "512")
        .set("routed_expert_hidden_size", "512")
        .set("n_shared_experts", "1")
        .set("num_experts_per_tok", "2")
        .set("routed_scaling_factor", "1.0")
        .set("swiglu_limit", "7.0")
        .set("norm_topk_prob", "1")
        .set("sliding_window", "16")
        .set("index_n_heads", "4")
        .set("index_head_dim", "128")
        .set("compressed_indexer_compress_ratio", "4")
        .set("compressed_indexer_group_topk", "2")
        .set("use_mla", "1")
        .set("gated_mla", "1")
        .set("learnable_sink", "1")
        .set("sandwich_norm", "1")
        .set("enable_ihc", "1")
        .set("use_dsa", "1")
        .set("use_compressed_indexer", "1")
        .set("attention_bias", "0")
        .set("moe_router_use_sigmoid", "1")
        .set("moe_router_enable_expert_bias", "1")
        .set("layer_types",
             "sliding_attention deepseek_sparse_attention sliding_attention deepseek_sparse_attention")
        .set("mlp_layer_types", "dense sparse sparse sparse")
        .set("dfly_num_hidden_layers", "1")
        .set("dfly_mask_token_id", "1")
        .set("dfly_context_local_window", "0")
        .set("dfly_target_index_topk", "8")
        .set("dfly_target_kv_layers", "3")
        .set("dfly_target_index_layer", "3");

    if (dfly21) {
        k.set("dfly_block_size", "8")
            .set("dfly_sample_from_anchor", "1")
            .set("dfly_rms_norm_eps", "1e-5")
            .set("dfly_mtp_fusion", "fuse012")
            .set("dfly_use_mtp_fuse012", "1")
            .set("dfly_enable_hidden_correction", "0")
            .set("dfly_enable_logit_correction", "1")
            .set("dfly_logit_correction_rank", "128")
            .set("dfly_logit_correction_intermediate_size", "512")
            .set("dfly_logit_correction_num_slots", std::to_string(lc_slots).c_str())
            .set("dfly_enable_confidence_head", "1")
            .set("dfly_confidence_head_with_lc", "1")
            .set("dfly_intermediate_size", "1536")
            .set("dfly_mlp_type", "dense")
            .set("dfly_attn_causal", "1")
            .set("dfly_enable_ihc", "0")
            .set("dfly_has_own_lm_head", "0");
    }
    return k;
}

void add_bf16_experts(RadBuilder& b) {
    b.encs.push_back({ "ffn_gate_up_exps.", make_bf16_enc() });
    b.encs.push_back({ "ffn_down_exps.", make_bf16_enc() });
}

void add_dfly21_iq8r_encs(RadBuilder& b) {
    const RadEncoding iq8r = make_iq8r_enc();
    const RadEncoding bf = make_bf16_enc();
    b.encs.push_back({ "dfly.blk.0.attn_q_a.weight", iq8r });
    b.encs.push_back({ "dfly.blk.0.attn_q_b.weight", iq8r });
    b.encs.push_back({ "dfly.blk.0.attn_gate.weight", iq8r });
    b.encs.push_back({ "dfly.blk.0.attn_output.weight", iq8r });
    b.encs.push_back({ "dfly.blk.0.ffn_gate_up.weight", iq8r });
    b.encs.push_back({ "dfly.blk.0.ffn_down.weight", iq8r });
    b.encs.push_back({ "dfly.fusion.weight", iq8r });
    b.encs.push_back({ "dfly.logit_correct_gate.weight", iq8r });
    b.encs.push_back({ "dfly.logit_correct_up.weight", iq8r });
    b.encs.push_back({ "dfly.logit_correct_down.weight", iq8r });
    b.encs.push_back({ "dfly.logit_correct_out.weight", bf });
    b.encs.push_back({ "ffn_gate_up_exps.", bf });
    b.encs.push_back({ "ffn_down_exps.", bf });
    b.encs.push_back({ ".", bf });
}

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

        const RecWeight* lc_en = find_w_local(b, "dfly.logit_correct_embed_norm.weight");
        const RecWeight* lc_hn = find_w_local(b, "dfly.logit_correct_hidden_norm.weight");
        const RecWeight* lc_g = find_w_local(b, "dfly.logit_correct_gate.weight");
        const RecWeight* lc_u = find_w_local(b, "dfly.logit_correct_up.weight");
        const RecWeight* lc_d = find_w_local(b, "dfly.logit_correct_down.weight");
        const RecWeight* lc_o = find_w_local(b, "dfly.logit_correct_out.weight");
        const RecWeight* lc_s = find_w_local(b, "dfly.logit_correct_slot_scale");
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
            const rad_weight ss_w = w_handle(b, "dfly.logit_correct_slot_scale");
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

TEST(dfly21_manifest_and_forward_tp1_tp2) {
    for (int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            MetaKV mk = make_hy4_meta(/*dfly21=*/true, /*lc_slots=*/7);
            const RadModelMeta* meta = mk.meta();
            RadBuilder b{};
            b.kv_block = 4;
            add_bf16_experts(b);

            RadBuildCtx ctx = spec_ctx(rank, world, 7);
            CHECK_EQ(hyv4flash::declare(&b, meta, &ctx), RAD_OK);
            CHECK_EQ(b.drafter.kind, RAD_DRAFT_BLOCK);
            CHECK_EQ(b.drafter_name, std::string("dfly2.1"));
            CHECK_EQ(b.drafter.depth, 7);
            CHECK_EQ(b.drafter.block, 7);
            CHECK_EQ(b.drafter_short, 4);

            const RecWeight* g1 = find_w(b, "dfly.fusion_gate1");
            const RecWeight* g2 = find_w(b, "dfly.fusion_gate2");
            const RecWeight* lcg = find_w(b, "dfly.logit_correct_gate.weight");
            const RecWeight* lcu = find_w(b, "dfly.logit_correct_up.weight");
            const RecWeight* lcd = find_w(b, "dfly.logit_correct_down.weight");
            const RecWeight* lco = find_w(b, "dfly.logit_correct_out.weight");
            const RecWeight* lcs = find_w(b, "dfly.logit_correct_slot_scale");
            const RecWeight* conf = find_w(b, "dfly.confidence.weight");
            CHECK(g1 && g1->d.shape[0] == 512);
            CHECK(g2 && g2->d.shape[0] == 512);
            CHECK(lcg && lcg->d.shape[0] == 512 / world && lcg->d.shape[1] == 1024);
            CHECK(lcu && lcu->d.shape[0] == 512 / world && lcu->d.shape[1] == 1024);
            CHECK(lcd && lcd->d.shape[0] == 128 && lcd->d.shape[1] == 512 / world);
            CHECK(lco && lco->d.shape[0] == 256 / world && lco->d.shape[1] == 128);
            CHECK(lcs && lcs->d.shape[0] == 7);
            CHECK(conf && conf->d.shape[0] == 1 && conf->d.shape[1] == 640);
            CHECK(find_w(b, "dfly.correct_gate.weight") == nullptr);

            bool has_eps_1e5 = false;
            for (const auto& op : b.ops) {
                if (op.op == "rmsnorm") {
                    for (const auto& p : op.p)
                        if (p.key == "eps" && std::abs(p.dval - 1e-5) < 1e-9) has_eps_1e5 = true;
                }
            }
            CHECK_EQ(count_op(b, "logits_gemm_k128_scale_add_topk"), 7);
            CHECK(has_eps_1e5);

            auto dec = kit(b, { 1, 1 }, {});
            for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
            auto d_ctx = rad_fake::context_pass(b, *dec);
            auto d_full = query_pass(b, 2, 7, 7);
            auto d_short = query_pass(b, 2, 4, 4);
            std::vector<int32_t> anchors = { 0, 1 };
            d_full->b.anchor_rows = anchors.data();
            d_short->b.anchor_rows = anchors.data();

            auto vf = run_passes(b, hyv4flash::step, { d_ctx.get(), d_full.get() }, rank, world);
            CHECK_PASSES(b, vf);
            const auto ops_full = issued_ops(b, *vf[1]);
            CHECK_EQ(count_issued(ops_full, "logits_gemm"), 1);
            CHECK_EQ(count_issued(ops_full, "logits_gemm_k128_scale_add_topk"), 7);
            CHECK_EQ(count_issued(ops_full, "mul_weight"), 3);
            CHECK_EQ(count_issued(ops_full, "all_gather"), world > 1 ? 7 : 0);
            CHECK_EQ(count_issued(ops_full, "row_topk_merge"), world > 1 ? 7 : 0);

            auto vs = run_passes(b, hyv4flash::step, { d_ctx.get(), d_short.get() }, rank, world);
            CHECK_PASSES(b, vs);
            const auto ops_short = issued_ops(b, *vs[1]);
            CHECK_EQ(count_issued(ops_short, "logits_gemm"), 1);
            CHECK_EQ(count_issued(ops_short, "logits_gemm_k128_scale_add_topk"), 4);
            CHECK_EQ(count_issued(ops_short, "mul_weight"), 3);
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
    CHECK(find_w_local(b, "dfly.logit_correct_out.weight") == nullptr);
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

    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_has_own_lm_head", "1").set("dfly_enable_logit_correction", "0"); expect_refuse(m, 7, 1, "dfly_has_own_lm_head"); }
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
TEST(dfly21_single_sequence_uses_anchor_slot_zero) {
    MetaKV mk = make_hy4_meta(/*dfly21=*/true, /*lc_slots=*/7);
    const RadModelMeta* meta = mk.meta();
    RadBuilder b{};
    b.kv_block = 4;
    add_bf16_experts(b);

    RadArchProbe pr{};
    CHECK_EQ(hyv4flash::probe(meta, &pr), RAD_OK);
    CHECK_EQ(pr.draft_depth, 0);
    CHECK_EQ(pr.draft_depth_fixed, 1);

    RadBuildCtx ctx = spec_ctx(0, 1, 7);
    CHECK_EQ(hyv4flash::declare(&b, meta, &ctx), RAD_OK);

    /* op_rowk_1 must start at slot_offset=0 (not 1) so single-sequence drafting reads z[0..6]. */
    const auto& df = hyv4flash::models[rad_build_slot(&ctx)]->df;
    REQUIRE(df.op_rowk_1);
    CHECK_EQ(pint(b.op_of(df.op_rowk_1), "start"), 0);
    CHECK_EQ(pint(b.op_of(df.op_rowk_1), "step"), 1);

    auto d_single = query_pass(b, 1, 7, 7);
    std::vector<int32_t> anchors = { 0 };
    d_single->b.anchor_rows = anchors.data();
    RadCtx kc{};
    kc.b = &b;
    kc.rank = 0;
    kc.world = 1;
    CHECK_EQ(hyv4flash::pass_key(&kc, &d_single->b, nullptr), 9u);
    auto v = run_passes(b, hyv4flash::step, { d_single.get() }, 0, 1);
    CHECK_PASSES(b, v);
    CHECK_EQ(count_issued(issued_ops(b, *v[0]), "logits_gemm"), 1);
    CHECK_EQ(count_issued(issued_ops(b, *v[0]), "logits_gemm_k128_scale_add_topk"), 7);
}

TEST(dfly21_iq8r_coupled_and_no_slot_scale) {
    /* 1. IQ8R correction linears + BF16 out_proj + coupled drafting at TP2. */
    for (int rank = 0; rank < 2; ++rank) {
        MetaKV mk = make_hy4_meta(/*dfly21=*/true, /*lc_slots=*/7);
        const RadModelMeta* meta = mk.meta();
        RadBuilder b{};
        b.kv_block = 4;
        add_dfly21_iq8r_encs(b);

        RadBuildCtx ctx = spec_ctx(rank, 2, 7);
        ctx.draft_coupling = 1;
        CHECK_EQ(hyv4flash::declare(&b, meta, &ctx), RAD_OK);
        CHECK_EQ(count_op(b, "mtp_couple_propose"), 7);

        auto d_full = query_pass(b, 2, 7, 7);
        auto d_short = query_pass(b, 2, 4, 4);
        std::vector<int32_t> anchors = { 0, 1 };
        std::vector<int32_t> seq_ids = { 0, 1 };
        d_full->b.anchor_rows = anchors.data();
        d_full->b.seq_ids = seq_ids.data();
        d_short->b.anchor_rows = anchors.data();
        d_short->b.seq_ids = seq_ids.data();

        auto vf = run_passes(b, hyv4flash::step, { d_full.get() }, rank, 2);
        CHECK_PASSES(b, vf);
        CHECK_EQ(count_issued(issued_ops(b, *vf[0]), "mtp_couple_propose"), 7);

        auto vs = run_passes(b, hyv4flash::step, { d_short.get() }, rank, 2);
        CHECK_PASSES(b, vs);
        CHECK_EQ(count_issued(issued_ops(b, *vs[0]), "mtp_couple_propose"), 4);
    }

    /* 2. num_slots=0 omits slot_scale and runs cleanly. */
    {
        MetaKV mk = make_hy4_meta(/*dfly21=*/true, /*lc_slots=*/0);
        const RadModelMeta* meta = mk.meta();
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);

        RadBuildCtx ctx = spec_ctx(0, 1, 7);
        CHECK_EQ(hyv4flash::declare(&b, meta, &ctx), RAD_OK);
        CHECK_EQ(b.drafter.kind, RAD_DRAFT_BLOCK);
        CHECK(find_w(b, "dfly.logit_correct_slot_scale") == nullptr);

        auto d_full = query_pass(b, 2, 7, 7);
        std::vector<int32_t> anchors = { 0, 1 };
        d_full->b.anchor_rows = anchors.data();
        auto vf = run_passes(b, hyv4flash::step, { d_full.get() }, 0, 1);
        CHECK_PASSES(b, vf);
        CHECK_EQ(count_issued(issued_ops(b, *vf[0]), "mul_weight"), 3);
    }
}

/* Hy4.1-flash-INT4: block-fp8 gates, output projections, q_b and draft MLPs, w4a8 experts, int8
 * correction linears and the draft's own fp8 head. q_b runs whole and its output is copied apart;
 * every fp8 GEMM has a quantiser of its own in front; the draft's base logits come from its head. */
TEST(hy41_int4_block_fp8_linears_and_own_draft_head) {
    auto affine = [](uint32_t codes, int64_t br) {
        RadEncoding e{};
        rad_enc_clear(&e);
        rad_enc_copy_str(e.scheme, "affine");
        rad_enc_add_plane(&e, "codes", codes, 1, 1);
        rad_enc_add_plane(&e, "scale", RAD_BF16, br, 128);
        return e;
    };
    /* Conversion can only probe mapped names. A prebuilt container can expose either
     * family, with upstream names taking precedence when both are present. */
    enum class Source { Convert, Upstream, Legacy, Both };
    struct Case { int world; Source source; };
    const Case cases[] = { {1, Source::Convert}, {2, Source::Convert}, {4, Source::Convert},
                           {4, Source::Upstream}, {4, Source::Legacy}, {2, Source::Both} };
    for (auto [world, source] : cases) {
        const bool legacy = source == Source::Legacy;
        const std::string lc = legacy ? "dfly.lc_" : "dfly.logit_correct_";
        const std::string unused = legacy ? "dfly.logit_correct_" : "dfly.lc_";
        for (int rank = 0; rank < world; ++rank) {
            MetaKV mk = make_hy4_meta(/*dfly21=*/true, /*lc_slots=*/7, /*n_vocab=*/512);
            mk.set("dfly_has_own_lm_head", "1").drop("dfly_enable_hidden_correction");
            const RadModelMeta* meta = mk.meta();
            RadBuilder b{};
            b.kv_block = 4;
            b.encs_after_map = source == Source::Convert;
            const RadEncoding fp8 = affine(RAD_F8E4M3, 128), w4 = affine(RAD_I4, 1),
                              w8 = affine(RAD_I8, 1);
            for (const char* n : { "attn_q_b.weight", "attn_gate.weight", "attn_output.weight",
                                   "ffn_latent_in.weight", "ffn_latent_out.weight",
                                   "blk.2.ffn_gate_up_shexp.weight", "blk.3.ffn_down_shexp.weight",
                                   "dfly.blk.0.ffn_gate_up.weight", "dfly.blk.0.ffn_down.weight",
                                   "dfly.output.weight" })
                b.encs.push_back({ n, fp8 });
            b.encs.push_back({ "ffn_gate_up_exps.", w4 });
            b.encs.push_back({ "ffn_down_exps.", w4 });
            for (const char* n : { "gate", "up", "down", "out" })
                b.encs.push_back({ lc + n + ".weight", w8 });
            for (const char* n : { "embed_norm.weight", "hidden_norm.weight", "slot_scale" })
                b.encs.push_back({ lc + n, make_bf16_enc() });
            if (source == Source::Both) b.encs.push_back({ "dfly.lc_gate.weight", make_bf16_enc() });

            RadBuildCtx ctx = spec_ctx(rank, world, 7);
            REQUIRE_EQ(hyv4flash::declare(&b, meta, &ctx), RAD_OK);
            REQUIRE_EQ(b.drafter.kind, RAD_DRAFT_BLOCK);
            for (const char* n : { "embed_norm.weight", "hidden_norm.weight", "slot_scale",
                                   "gate.weight", "up.weight", "down.weight", "out.weight",
                                   "gate.scale", "up.scale", "down.scale", "out.scale" }) {
                CHECK(find_w(b, lc + n) != nullptr);
                CHECK(find_w(b, unused + n) == nullptr);
            }
            const RecWeight* qb = find_w(b, "blk.1.attn_q_b.weight");
            CHECK(qb && qb->d.shape[0] == 1024 / world && qb->d.shape[1] == 512);
            const RecWeight* qs = find_w(b, "blk.1.attn_q_b.scale");
            CHECK(qs && qs->d.shape[0] == 8 / world && qs->d.shape[1] == 4);
            if (world > 1) CHECK(qb && qs && qb->d.shard == RAD_SHARD_ROW && qs->d.shard == RAD_SHARD_ROW);
            CHECK(find_w(b, "blk.1.attn_q_nope.weight") == nullptr);
            const auto* dq = find_w(b, "dfly.blk.0.attn_q_b.weight");
            const auto* ds = find_w(b, "dfly.blk.0.attn_q_b.scale");
            REQUIRE(dq && ds && qb && qs);
            CHECK_EQ(dq->d.shape[0], qb->d.shape[0]);
            CHECK_EQ(ds->d.shape[0], qs->d.shape[0]);
            CHECK_EQ(dq->d.shard, world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE);
            CHECK_EQ(ds->d.shard, world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE);
            const RecWeight* hd = find_w(b, "dfly.output.weight");
            CHECK(hd && hd->d.dtype == RAD_F8E4M3 && hd->d.shape[0] == 512 / world);

            const int ns = world == 4 ? 7 : 2;
            auto dec = kit(b, std::vector<int>(ns, 1), {});
            for (size_t i = 0; i < dec->pos.size(); ++i) dec->pos[i] = 16;
            auto d_ctx = rad_fake::context_pass(b, *dec);
            auto d_full = query_pass(b, ns, 7, 7);
            std::vector<int32_t> anchors(ns);
            for (int j = 0; j < ns; ++j) anchors[j] = j;
            d_full->b.anchor_rows = anchors.data();
            auto v = run_passes(b, hyv4flash::step, { dec.get(), d_ctx.get(), d_full.get() }, rank,
                                world);
            CHECK_PASSES(b, v);
            check_schemas(b, *v[2]);
            const auto lv = validate_liveness(b, *v[2], "dfly.fusion_out", "dfly.anchor_embed");
            if (!lv.ok) fprintf(stderr, "    LIVENESS FAIL: %s\n", lv.why.c_str());
            CHECK(lv.ok);
            /* Equal input and latent widths force scratch reuse. Only the first MoE layer's
             * shared arm is bf16. The other two must wait until latent_out has read its codes. */
            const auto& model = *hyv4flash::models[rad_build_slot(&ctx)];
            const auto& issues = v[0]->issues;
            auto at = [&](rad_op op) {
                auto it = std::find_if(issues.begin(), issues.end(),
                                       [op](const RecIssue& i) { return i.op == op; });
                CHECK(it != issues.end());
                return it - issues.begin();
            };
            for (const auto& layer : model.layers) {
                const auto& a = layer.attn;
                REQUIRE(a.q_one && !a.qfuse);
                CHECK_EQ(a.q_b.N, 1024 / world);
                const auto ni = at(a.op_qb_n), ri = at(a.op_qb_r);
                REQUIRE(ni < ri && (size_t)ri < issues.size());
                CHECK(at(a.q_b.op) < ni);
                CHECK_EQ(issues[ni].opd[0].cols, 64);
                CHECK_EQ(issues[ri].opd[0].offset, 64);
                CHECK_EQ(issues[ri].opd[0].cols, 64);
            }
            for (int l = 1; l <= 3; ++l) {
                const auto& f = model.layers[l].ffn;
                CHECK(f.shared_side == (l == 1));
                CHECK(f.lat_in.fp8 && f.lat_out.fp8 && f.lat_in.qf == f.lat_out.qf);
                CHECK(f.moe.gin_q == f.w.lat.q && f.moe.gin_s == f.w.lat.s);
                CHECK(f.lat_out.qf != f.w.lat.q && f.lat_out.sf != f.w.lat.s);
                CHECK(at(f.lat_in.op_qf) + 1 == at(f.lat_in.op));
                CHECK(at(f.lat_out.op_qf) + 1 == at(f.lat_out.op));
                if (f.shared_side) CHECK(in(b.concurrent, f.w.sout) && in(b.concurrent, f.w.sgu));
                if (f.shared.gate_up.fp8) CHECK(at(f.lat_out.op) < at(f.shared.gate_up.op_qf));
                if (f.shared.down.fp8) CHECK(at(f.lat_out.op) < at(f.shared.down.op_qf));
                CHECK(at(f.lat_in.op) < at(f.op_lat_q));
                CHECK(at(f.op_lat_q) < at(f.moe.op_gu));
                CHECK(at(f.moe.op_gu) < at(f.shared.gate_up.op));
                CHECK((at(f.shared.gate_up.op) < at(f.lat_out.op)) == f.shared_side);
            }
            /* q_b, gate and o_proj per layer, two latent linears per MoE and two shared linears */
            const auto trunk = issued_ops(b, *v[0]);
            const int fp8_gemms = 3 * 4 + 2 * 3 + 2;
            CHECK_EQ(count_issued(trunk, "gemm_nt_q"), fp8_gemms);
            /* one in front of each, and the latent's in front of each MoE layer's experts */
            CHECK_EQ(count_issued(trunk, "quant_act_fp8"), fp8_gemms + 3);
            /* the query pass: a layer's five (q_b, gate, o_proj, gate_up, down) and the head */
            const auto q = issued_ops(b, *v[2]);
            CHECK_EQ(count_issued(q, "logits_gemm"), 0);
            CHECK_EQ(count_issued(q, "quant_act_fp8"), 6);
            CHECK_EQ(count_issued(q, "row_topk"), 7);
            CHECK_EQ(count_issued(q, "all_gather"), world > 1 ? 7 : 0);
            CHECK_EQ(count_issued(q, "row_topk_merge"), world > 1 ? 7 : 0);
            const auto& df = model.df;
            REQUIRE_EQ(df.steps.size(), 7u);
            for (int k = 0; k < 7; ++k) {
                CHECK_EQ(pint(b.op_of(df.steps[k].op_rowk), "start"), k);
                CHECK_EQ(pint(b.op_of(df.steps[k].op_rowk), "step"), 7);
                if (world > 1) CHECK_EQ(pint(b.op_of(df.steps[k].op_topk), "vocab_off"), rank * (512 / world));
            }
            CHECK_EQ(std::count_if(v[2]->issues.begin(), v[2]->issues.end(),
                                   [&](const RecIssue& i) { return i.op == df.p_head.lin.op && i.n == 7 * ns; }), 1);
            CHECK(df.p_head.lin.fp8 && df.p_head.lin.own_rows == 7 * ctx.max_seqs);
            CHECK(df.c_g.lin.i8 && df.c_u.lin.i8 && df.c_d.lin.i8 && df.c_out.lin.i8);
            CHECK(df.p_head.lin.qf != df.c_g.q8 && df.p_head.lin.sf != df.c_g.s8);
            CHECK_EQ(std::count_if(v[2]->issues.begin(), v[2]->issues.end(),
                                   [&](const RecIssue& i) { return i.op == df.op_ar_c; }),
                     world > 1 ? 7 : 0);
            if (world == 4) {
                auto short_pass = query_pass(b, ns, 4, 4);
                short_pass->b.anchor_rows = anchors.data();
                const auto vs = run_passes(b, hyv4flash::step, { short_pass.get() }, rank, world);
                CHECK_PASSES(b, vs);
                CHECK_EQ(count_issued(issued_ops(b, *vs[0]), "row_topk_merge"), 4);
                CHECK_EQ(std::count_if(vs[0]->issues.begin(), vs[0]->issues.end(),
                                       [&](const RecIssue& i) { return i.op == df.p_head.lin.op && i.n == 4 * ns; }), 1);
            }
        }
    }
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
        std::vector<float> zk(z.begin() + (size_t)k * E, z.begin() + (size_t)(k + 1) * E);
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
    CHECK_EQ(hyv4flash::junction_ar_rows(2, 1), 1);
    CHECK_EQ(hyv4flash::junction_ar_rows(2, 64), 64);
    CHECK_EQ(hyv4flash::junction_ar_rows(2, 65), 65);
    CHECK_EQ(hyv4flash::junction_ar_rows(2, 128), 128);
    CHECK_EQ(hyv4flash::junction_ar_rows(2, 129), 128);
    CHECK_EQ(hyv4flash::junction_ar_rows(2, 4096), 128);
    {
        const char* prev = std::getenv("RADIANCE_HY4_JUNCTION_TP2");
        const bool had_prev = prev != nullptr;
        std::string saved = had_prev ? prev : std::string();
        ::setenv("RADIANCE_HY4_JUNCTION_TP2", "0", 1);
        CHECK_EQ(hyv4flash::junction_ar_rows(2, 128), 0);
        CHECK_EQ(hyv4flash::junction_ar_rows(2, 1), 0);
        if (had_prev) ::setenv("RADIANCE_HY4_JUNCTION_TP2", saved.c_str(), 1);
        else ::unsetenv("RADIANCE_HY4_JUNCTION_TP2");
        CHECK_EQ(hyv4flash::junction_ar_rows(2, 128), 128);
    }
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

/* TP4 indexer row-shard: a rank whose shard starts at or past M has rn <= 0 and must not
 * take the shard path (query_nope/query_rope/head reject rn <= 0). Rp = 4*ceil(M/16) is a
 * per-rank run (~M/4), so at the M>=128 gate every rank has rows; the guard matters for
 * small chunks (M=17 -> Rp=8: rank 3 starts at 24 >= 17, rn would be -7). */
TEST(hyv4flash_indexer_shard_rank_has_rows) {
    CHECK(hyv4flash::ix_rank_has_shard_rows(0, 128));
    CHECK(hyv4flash::ix_rank_has_shard_rows(1, 128));
    CHECK(hyv4flash::ix_rank_has_shard_rows(3, 128));
    CHECK(hyv4flash::ix_rank_has_shard_rows(0, 512));
    CHECK(hyv4flash::ix_rank_has_shard_rows(1, 513));   /* Rp=132, rank 1 owns rows 132..513 */
    CHECK(hyv4flash::ix_rank_has_shard_rows(3, 1537));  /* Rp=388, rank 3 starts at 1164 */
    CHECK(hyv4flash::ix_rank_has_shard_rows(2, 17));
    CHECK(!hyv4flash::ix_rank_has_shard_rows(3, 17));
}

/* When RADIANCE_MOE_PREATTN_PREFETCH=1 is active, hyv4flash must suppress xp_next across
 * consecutive routed trunk layers so no layer double-fires xp (avoids layer <= x.last_layer
 * false wraparound and duplicate SDMA copies). */
TEST(hyv4flash_preattn_prefetch_suppresses_xp_next) {
    const char* old = std::getenv("RADIANCE_MOE_PREATTN_PREFETCH");
    const std::string saved = old ? old : "";
    auto count_xp_next = [&](const char* val, int* out) {
        if (val) setenv("RADIANCE_MOE_PREATTN_PREFETCH", val, 1);
        else unsetenv("RADIANCE_MOE_PREATTN_PREFETCH");
        MetaKV mk = make_hy4_meta(/*dfly21=*/true, /*lc_slots=*/7);
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = spec_ctx(0, 1, 7);
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& m = *hyv4flash::models[rad_build_slot(&ctx)];
        int linked = 0;
        for (const auto& L : m.layers)
            if (L.ffn.moe.xp_next != nullptr) ++linked;
        *out = linked;
    };
    int n_unset = -1, n_zero = -1, n_one = -1;
    count_xp_next(nullptr, &n_unset);
    count_xp_next("0", &n_zero);
    count_xp_next("1", &n_one);
    CHECK(n_unset > 0);
    CHECK(n_zero > 0);
    CHECK_EQ(n_one, 0);
    if (old) setenv("RADIANCE_MOE_PREATTN_PREFETCH", saved.c_str(), 1);
    else unsetenv("RADIANCE_MOE_PREATTN_PREFETCH");
}

/* Engram key+value fuse: one gemm_nt_bias over N = hc*E + E (key rows then value rows),
 * with the gate reading bcol_at column views of the stacked buffer. Exactness is by row:
 * a stacked row's dot over K is the same computation as the separate GEMM's, so the slices
 * are bit-identical (checked below with the double-accumulating oracle). Fallback: a
 * quantised value projection keeps the two separate GEMMs. */
TEST(hyv4flash_engram_kv_fuse_and_fallback) {
    auto engram_meta = [] {
        MetaKV mk = hy4_base_meta();
        for (const char* p : { "", "text_config." }) {
            mk.set((std::string(p) + "engram_max_ngram_size").c_str(), "3")
              .set((std::string(p) + "engram_n_head_per_ngram").c_str(), "1")
              .set((std::string(p) + "engram_n_embed_per_ngram").c_str(), "32")
              .set((std::string(p) + "engram_pad_id").c_str(), "0")
              .set((std::string(p) + "engram_layer_ids").c_str(), "[2]")
              .set((std::string(p) + "engram_layer_head_vocab_sizes.2").c_str(), "[16, 16]");
        }
        return mk;
    };
    const int64_t E = kEmbd, HC = 4, W = 2 * 32;  /* heads = (3-1)*1, head_dim = 32/1 */
    /* Fused (opt-in env=1): one stacked projection, no separate key/value weights. */
    setenv("RADIANCE_HY4_ENGRAM_KV_FUSE", "1", 1);
    {
        MetaKV mk = engram_meta();
        RadBuilder b;
        RadBuildCtx ctx = hy4_ctx(0, 1, 5);
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
        REQUIRE_EQ(hyv4flash::models[0]->engrams.size(), 1u);
        const auto& eg = hyv4flash::models[0]->engrams[0];
        CHECK(eg.kv_fused);
        CHECK(eg.op_kv && !eg.op_key && !eg.op_val);
        const RecWeight* kvw = find_w_local(b, "blk.1.engram_key.weight");
        const RecWeight* kvb = find_w_local(b, "blk.1.engram_key.bias");
        REQUIRE(kvw && kvb);
        CHECK_EQ(kvw->d.shape[0], HC * E + E);
        CHECK_EQ(kvw->d.shape[1], W);
        CHECK_EQ(kvb->d.dtype, (uint32_t)RAD_F32);
        CHECK_EQ(kvb->d.shape[0], HC * E + E);
        CHECK(find_w_local(b, "blk.1.engram_value.weight") == nullptr);
        const RecBuf* kv = find_buf_local(b, "blk.1.eg.kv");
        REQUIRE(kv);
        CHECK_EQ(kv->d.shape[1], HC * E + E);
        const RecOp* kv_op = b.op_of(eg.op_kv);
        REQUIRE(kv_op);
        CHECK_EQ(std::string(kv_op->op), "gemm_nt_bias");
        CHECK_EQ(pint(kv_op, "N"), HC * E + E);
        CHECK_EQ(pint(kv_op, "K"), W);
        /* The stacked weight map joins the hc key projections (map_join), then the value
         * projection appended as a second CONCAT map for the same declared name. */
        std::vector<std::string> joined_srcs;
        for (const auto& mp : b.maps)
            if (mp.declared == "blk.1.engram_key.weight" && mp.mode == RAD_MAP_CONCAT)
                joined_srcs.insert(joined_srcs.end(), mp.src.begin(), mp.src.end());
        CHECK_EQ(joined_srcs.size(), (size_t)HC + 1);
        CHECK(joined_srcs.back().find("value_proj.weight") != std::string::npos);
        /* Oracle exactness: stacked rows reproduce the separate GEMMs row for row. */
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        auto gen = [&](size_t n) {
            std::vector<float> v(n);
            for (float& x : v) x = bf16_rne(nd(rng));
            return v;
        };
        const int M = 2;
        auto a = gen((size_t)M * W);
        auto kw = gen((size_t)HC * E * W), vw = gen((size_t)E * W);
        std::vector<float> stacked(kw);
        stacked.insert(stacked.end(), vw.begin(), vw.end());
        auto fused = matmul_nt_f32(a, M, W, stacked, HC * E + E, true);
        auto keys = matmul_nt_f32(a, M, W, kw, HC * E, true);
        auto vals = matmul_nt_f32(a, M, W, vw, E, true);
        for (int m = 0; m < M; ++m) {
            for (int64_t i = 0; i < HC * E; ++i)
                CHECK_EQ(fused[(size_t)m * (HC * E + E) + i], keys[(size_t)m * HC * E + i]);
            for (int64_t i = 0; i < E; ++i)
                CHECK_EQ(fused[(size_t)m * (HC * E + E) + HC * E + i], vals[(size_t)m * E + i]);
        }
    }
    /* Fallback: a multi-plane (quantised) value bias cannot join the f32 bias vector, so
     * the separate key and value GEMMs are declared instead. */
    {
        MetaKV mk = engram_meta();
        RadBuilder b;
        b.encs.push_back({ "value_proj.bias", make_iq8r_enc() });
        RadBuildCtx ctx = hy4_ctx(0, 1, 5);
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& eg = hyv4flash::models[0]->engrams[0];
        CHECK(!eg.kv_fused);
        CHECK(!eg.op_kv && eg.op_key && eg.op_val);
        const RecWeight* kw = find_w_local(b, "blk.1.engram_key.weight");
        const RecWeight* vw = find_w_local(b, "blk.1.engram_value.weight");
        REQUIRE(kw && vw);
        CHECK_EQ(kw->d.shape[0], HC * E);
        CHECK_EQ(vw->d.shape[0], E);
        CHECK_EQ(vw->d.shape[1], W);
    }
    unsetenv("RADIANCE_HY4_ENGRAM_KV_FUSE");
}

/* Runtime pair fusion on existing .rad containers: ENGRAM_KV_PAIR one gemm_nt_multi_bias
 * over separate key/value weights+biases; QKV_GATE_PAIR one gemm_nt_multi over separate
 * q_a/kv_a/gate weights. Default off keeps the separate launches. */
TEST(hyv4flash_runtime_pair_fusion) {
    /* Engram pair: env=1 declares op_kv_pair (gemm_nt_multi_bias, N0=hc*E, N1=E, K=W)
     * alongside the separate key/value weights; no stacked weight, no eg.kv buffer. */
    {
        MetaKV mk = hy4_base_meta();
        for (const char* pfx : { "", "text_config." }) {
            mk.set((std::string(pfx) + "engram_max_ngram_size").c_str(), "3")
              .set((std::string(pfx) + "engram_n_head_per_ngram").c_str(), "1")
              .set((std::string(pfx) + "engram_n_embed_per_ngram").c_str(), "32")
              .set((std::string(pfx) + "engram_pad_id").c_str(), "0")
              .set((std::string(pfx) + "engram_layer_ids").c_str(), "[2]")
              .set((std::string(pfx) + "engram_layer_head_vocab_sizes.2").c_str(), "[16, 16]");
        }
        const int64_t E = kEmbd, HC = 4, W = 2 * 32;
        setenv("RADIANCE_HY4_ENGRAM_KV_PAIR", "1", 1);
        RadBuilder b;
        RadBuildCtx ctx = hy4_ctx(0, 1, 5);
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& eg = hyv4flash::models[0]->engrams[0];
        CHECK(eg.kv_pair && eg.op_kv_pair && eg.op_key && eg.op_val && !eg.kv_fused);
        CHECK(find_w_local(b, "blk.1.engram_key.weight") != nullptr);
        CHECK(find_w_local(b, "blk.1.engram_value.weight") != nullptr);
        CHECK(find_buf_local(b, "blk.1.eg.kv") == nullptr);
        const RecOp* op = b.op_of(eg.op_kv_pair);
        REQUIRE(op);
        CHECK_EQ(std::string(op->op), "gemm_nt_multi_bias");
        CHECK_EQ(pint(op, "N0"), HC * E);
        CHECK_EQ(pint(op, "N1"), E);
        CHECK_EQ(pint(op, "K"), W);
        unsetenv("RADIANCE_HY4_ENGRAM_KV_PAIR");
        RadBuilder b2;
        RadBuildCtx ctx2 = hy4_ctx(0, 1, 5);
        REQUIRE_EQ(hyv4flash::declare(&b2, mk.meta(), &ctx2), RAD_OK);
        CHECK(!hyv4flash::models[0]->engrams[0].kv_pair);
        CHECK(!hyv4flash::models[0]->engrams[0].op_kv_pair);
    }
    /* QKV+gate pair: env=1 declares op_qkv_pair (gemm_nt_multi, N0=32, N1=48, N2=64)
     * over the three separate weights; env unset keeps the three linears only. */
    const int64_t QL = 32, KV = 32 + 16, VW = 64, K = kEmbd;
    setenv("RADIANCE_HY4_QKV_GATE_PAIR", "1", 1);
    {
        RadBuilder b;
        MetaKV mk = hy4_base_meta();
        RadBuildCtx ctx = hy4_ctx(0, 1, 5);
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& at = hyv4flash::models[0]->layers[0].attn;
        CHECK(at.qkv_pair && at.op_qkv_pair && !at.qkv_gate_fused);
        CHECK(at.q_a.op && at.kv_a.op && at.gate.op);
        CHECK(find_w_local(b, "blk.0.attn_q_a.weight") != nullptr);
        CHECK(find_w_local(b, "blk.0.attn_kv_a.weight") != nullptr);
        CHECK(find_w_local(b, "blk.0.attn_gate.weight") != nullptr);
        CHECK(find_w_local(b, "blk.0.attn_qkv_gate.weight") == nullptr);
        const RecOp* op = b.op_of(at.op_qkv_pair);
        REQUIRE(op);
        CHECK_EQ(std::string(op->op), "gemm_nt_multi");
        CHECK_EQ(pint(op, "N0"), QL);
        CHECK_EQ(pint(op, "N1"), KV);
        CHECK_EQ(pint(op, "N2"), VW);
        CHECK_EQ(pint(op, "K"), K);
    }
    unsetenv("RADIANCE_HY4_QKV_GATE_PAIR");
    {
        RadBuilder b;
        MetaKV mk = hy4_base_meta();
        RadBuildCtx ctx = hy4_ctx(0, 1, 5);
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& at = hyv4flash::models[0]->layers[0].attn;
        CHECK(!at.qkv_pair && !at.op_qkv_pair);
    }
}

/* QKV+gate stack: env=1 joins q_a [32], kv_a [32+16] and the gate into one gemm_nt;
 * the gate part is cut by rank (TP4 rank 1 owns gate rows [16,32) of 64), q_a/kv_a
 * replicated. env=0 keeps the three separate linears. */
TEST(hyv4flash_qkv_gate_fuse_tp1_tp4) {
    const int64_t QL = 32, KV = 32 + 16, VW = 64, K = kEmbd;
    auto declare_at = [](RadBuilder& b, int rank, int world) {
        MetaKV mk = hy4_base_meta();
        RadBuildCtx ctx = hy4_ctx(rank, world, 5);
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
        REQUIRE(hyv4flash::models[0] != nullptr);
    };
    /* TP1, env=1: one stacked [144, K] weight, one gemm_nt, one kv cast. */
    setenv("RADIANCE_HY4_QKV_GATE_FUSE", "1", 1);
    {
        RadBuilder b;
        declare_at(b, 0, 1);
        const auto& at = hyv4flash::models[0]->layers[0].attn;
        CHECK(at.qkv_gate_fused);
        CHECK(at.qkv_gate.op && at.op_fuse_kv && !at.q_a.op && !at.kv_a.op && !at.gate.op);
        const RecWeight* w = find_w_local(b, "blk.0.attn_qkv_gate.weight");
        REQUIRE(w);
        CHECK_EQ(w->d.shape[0], QL + KV + VW);
        CHECK_EQ(w->d.shape[1], K);
        CHECK_EQ(w->n_part_spans, 3);
        CHECK_EQ(w->part_lo[2], 0); CHECK_EQ(w->part_hi[2], VW); CHECK_EQ(w->part_total[2], VW);
        CHECK(find_w_local(b, "blk.0.attn_q_a.weight") == nullptr);
        CHECK(find_w_local(b, "blk.0.attn_gate.weight") == nullptr);
        const RecBuf* buf = find_buf_local(b, "blk.0.attn_qkv_gate");
        REQUIRE(buf);
        CHECK_EQ(buf->d.shape[1], QL + KV + VW);
        const RecOp* op = b.op_of(at.qkv_gate.op);
        REQUIRE(op); CHECK_EQ(std::string(op->op), "gemm_nt");
        const RecOp* cast = b.op_of(at.op_fuse_kv);
        REQUIRE(cast); CHECK_EQ(std::string(cast->op), "cast");
    }
    /* TP4 rank 1: stacked [32+48+16, K]; q_a/kv_a replicated spans, gate span [16,32) of 64. */
    {
        RadBuilder b;
        declare_at(b, 1, 4);
        const auto& at = hyv4flash::models[0]->layers[0].attn;
        CHECK(at.qkv_gate_fused);
        const RecWeight* w = find_w_local(b, "blk.0.attn_qkv_gate.weight");
        REQUIRE(w);
        CHECK_EQ(w->d.shape[0], QL + KV + VW / 4);
        CHECK_EQ(w->d.shape[1], K);
        CHECK_EQ(w->n_part_spans, 3);
        CHECK_EQ(w->part_lo[0], 0); CHECK_EQ(w->part_hi[0], QL); CHECK_EQ(w->part_total[0], QL);
        CHECK_EQ(w->part_lo[1], 0); CHECK_EQ(w->part_hi[1], KV); CHECK_EQ(w->part_total[1], KV);
        CHECK_EQ(w->part_lo[2], VW / 4); CHECK_EQ(w->part_hi[2], 2 * VW / 4);
        CHECK_EQ(w->part_total[2], VW);
    }
    /* env=0: separate linears, no stacked weight. */
    setenv("RADIANCE_HY4_QKV_GATE_FUSE", "0", 1);
    {
        RadBuilder b;
        declare_at(b, 0, 1);
        const auto& at = hyv4flash::models[0]->layers[0].attn;
        CHECK(!at.qkv_gate_fused);
        CHECK(at.q_a.op && at.kv_a.op && at.gate.op && !at.qkv_gate.op);
        const RecWeight* qa = find_w_local(b, "blk.0.attn_q_a.weight");
        const RecWeight* gt = find_w_local(b, "blk.0.attn_gate.weight");
        REQUIRE(qa && gt);
        CHECK_EQ(qa->d.shape[0], QL); CHECK_EQ(gt->d.shape[0], VW);
        CHECK(find_w_local(b, "blk.0.attn_qkv_gate.weight") == nullptr);
    }
    unsetenv("RADIANCE_HY4_QKV_GATE_FUSE");
}

/* RADIANCE_HY4_ENGRAM_HOIST: with the coalesced engram_ids_multi, the first Engram layer's
 * step issues every layer's host-RAM gather into its own persistent raw_l; each layer's
 * norm still reads only its own raw_l. Off (default), each gather sits just before its
 * own norm. Both runs must step cleanly (decode, multi-seq). */
TEST(hyv4flash_engram_hoist_gathers) {
    MetaKV mk = hy4_base_meta();
    for (const char* p : { "", "text_config." }) {
        mk.set((std::string(p) + "engram_max_ngram_size").c_str(), "3")
          .set((std::string(p) + "engram_n_head_per_ngram").c_str(), "1")
          .set((std::string(p) + "engram_n_embed_per_ngram").c_str(), "32")
          .set((std::string(p) + "engram_pad_id").c_str(), "0")
          .set((std::string(p) + "engram_layer_ids").c_str(), "[2, 4]")
          .set((std::string(p) + "engram_layer_head_vocab_sizes.2").c_str(), "[16, 16]")
          .set((std::string(p) + "engram_layer_head_vocab_sizes.4").c_str(), "[16, 16]");
    }
    CHECK(!hyv4flash::engram_hoist_on());
    for (int on : { 0, 1 }) {
        if (on) setenv("RADIANCE_HY4_ENGRAM_HOIST", "1", 1);
        else unsetenv("RADIANCE_HY4_ENGRAM_HOIST");
        CHECK_EQ(hyv4flash::engram_hoist_on(), on != 0);
        RadBuilder b;
        RadBuildCtx ctx = hy4_ctx(0, 1, 5);
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& model = *hyv4flash::models[0];
        REQUIRE_EQ(model.engrams.size(), 2u);
        CHECK(model.engrams[0].w.multi);
        CHECK(model.engrams[0].raw_l && model.engrams[1].raw_l);
        CHECK(model.engrams[0].raw_l != model.engrams[1].raw_l);
        for (const auto& eg : model.engrams) {
            const RecOp* g = b.op_of(eg.op_gather);
            REQUIRE(g);
            const RecParam* ha = param(g, "host_async");
            REQUIRE(ha);
            CHECK_EQ(ha->sval, "1");
        }
        auto k = kit(b, { 1, 1 }, {});
        auto v = run_passes(b, hyv4flash::step, { k.get() }, 0, 1);
        CHECK_PASSES(b, v);
        const RadCtx& c = *v[0];
        std::vector<size_t> gathers, norms;
        for (size_t i = 0; i < c.issues.size(); ++i) {
            const RecOp* o = b.op_of(c.issues[i].op);
            REQUIRE(o);
            if (o->op == "embed_lookup_q") gathers.push_back(i);
            if (o->op == "engram_norm") norms.push_back(i);
        }
        REQUIRE_EQ(gathers.size(), 2u);
        REQUIRE_EQ(norms.size(), 2u);
        /* Each gather writes, and each norm reads, its own layer's raw_l. */
        for (size_t j = 0; j < 2; ++j) {
            const char* nm = j ? "blk.3.eg.rows_l" : "blk.1.eg.rows_l";
            const rad_buf rl = buf_handle(b, nm);
            REQUIRE(rl != 0);
            REQUIRE(c.issues[gathers[j]].opd.size() >= 4);
            bool wrote_rl = false;
            for (const auto& opd : c.issues[gathers[j]].opd) {
                if (opd.handle == rl) wrote_rl = true;
            }
            CHECK(wrote_rl);
            REQUIRE(c.issues[norms[j]].opd.size() >= 1);
            CHECK_EQ(c.issues[norms[j]].opd[0].handle, rl);
        }
        if (on) {
            CHECK(gathers[1] < norms[0]);  /* both gathers before any norm */
        } else {
            CHECK(gathers[1] > norms[0]);  /* second gather after the first norm */
        }
    }
    unsetenv("RADIANCE_HY4_ENGRAM_HOIST");
}

TEST(dfly21_invalid_config_is_refused_cleanly) {
    auto check_declined = [](const RadModelMeta* meta, int spec_depth, const char* needle) {
        RadBuilder b{};
        b.kv_block = 4;
        add_bf16_experts(b);
        RadBuildCtx ctx = spec_ctx(0, 1, spec_depth);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = hyv4flash::declare(&b, meta, &ctx); });
        CHECK_EQ(rc, RAD_OK);
        CHECK_EQ(b.drafter.kind, RAD_DRAFT_NONE);
        CHECK(err.find(needle) != std::string::npos);
    };

    {
        MetaKV mk = make_hy4_meta(/*dfly21=*/true, 7);
        const RadModelMeta* meta = mk.meta();
        check_declined(meta, 8, "--num-speculative-tokens 8");
    }
    {
        MetaKV mk = make_hy4_meta(/*dfly21=*/true, 7);
        mk.set("dfly_enable_hidden_correction", "1");
        check_declined(mk.meta(), 7, "dfly_enable_hidden_correction");
    }
    {
        MetaKV mk = make_hy4_meta(/*dfly21=*/true, 5);
        check_declined(mk.meta(), 7, "dfly_logit_correction_num_slots");
    }
    {
        MetaKV mk = make_hy4_meta(/*dfly21=*/true, 7);
        mk.set("dfly_has_own_lm_head", "1");
        mk.set("dfly_enable_logit_correction", "0");
        check_declined(mk.meta(), 7, "dfly_has_own_lm_head");
    }
    {
        MetaKV mk = make_hy4_meta(/*dfly21=*/true, 7);
        mk.set("dfly_mtp_fusion", "unknown");
        check_declined(mk.meta(), 7, "dfly_mtp_fusion");
    }
}

TEST(dfly2_legacy_manifest_and_forward_unchanged) {
    MetaKV mk = make_hy4_meta(/*dfly21=*/false);
    const RadModelMeta* meta = mk.meta();
    RadBuilder b{};
    b.kv_block = 4;
    add_bf16_experts(b);

    RadBuildCtx ctx = spec_ctx(0, 1, 5);
    CHECK_EQ(hyv4flash::declare(&b, meta, &ctx), RAD_OK);
    CHECK_EQ(b.drafter.kind, RAD_DRAFT_BLOCK);
    CHECK_EQ(b.drafter_name, std::string("dfly2"));
    CHECK_EQ(b.drafter.depth, 5);
    CHECK_EQ(b.drafter.block, 6);
    CHECK_EQ(b.drafter_short, 4);
    CHECK(find_w(b, "dfly.correct_gate.weight") != nullptr);
    CHECK(find_w(b, "dfly.logit_correct_gate.weight") == nullptr);
    CHECK(find_w(b, "dfly.fusion_gate1") == nullptr);

    auto d_full = query_pass(b, 2, 6, 5);
    std::vector<int32_t> anchors = { 0, 1 };
    d_full->b.anchor_rows = anchors.data();
    auto v = run_passes(b, hyv4flash::step, { d_full.get() }, 0, 1);
    CHECK_PASSES(b, v);
    CHECK_EQ(count_issued(issued_ops(b, *v[0]), "logits_gemm"), 5);
}

RAD_TEST_MAIN()
