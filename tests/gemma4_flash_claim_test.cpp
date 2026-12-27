/* Gemma 4 32-wave FlashAttention prefill claim (KTQuant PR #613, @keptn42): libr4d must carry
 * attn_flash_h{256,512}_gqa{*} rows for attn_paged, causal q_len >= 65, window >= 1 at h256 and
 * window >= 0 at h512, outranking the window rows (R4D_PRIO_ATTN_FLASH=51 > WINDOW=50), with a
 * launch and a scratch hook. Dispatch invariance (c3b08096): the flash band is defined purely by
 * q_len/causal/window -- no `chain` constraint, so the chain parameter can never change which
 * kernel serves a prefill. Usage: gemma4_flash_claim_test <libr4d.so> */
#include "rad_abi.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <string>
#include <vector>

namespace {
struct Row {
    const RadConstraint* find(const char* key) const {
        for (int i = 0; i < k->n_constraints; ++i)
            if (std::strcmp(k->constraints[i].key, key) == 0) return &k->constraints[i];
        return nullptr;
    }
    const RadKernelInfo* k;
};
const RadConstraint* ge(const Row& r, const char* key, long long v) {
    const RadConstraint* c = r.find(key);
    assert(c && c->op == RAD_C_GE && c->ival == v);
    return c;
}
const RadConstraint* eq(const Row& r, const char* key, long long v) {
    const RadConstraint* c = r.find(key);
    assert(c && c->op == RAD_C_EQ && c->ival == v);
    return c;
}
}  // namespace

int main(int argc, char** argv) {
    assert(argc == 2);
    void* h = dlopen(argv[1], RTLD_NOW);
    assert(h);
    auto count = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at    = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    auto abi   = (uint32_t (*)(void))dlsym(h, "rad_plugin_abi_version");
    assert(count && at && abi && abi() == 53u);
    std::map<std::string, Row> by;
    for (int i = 0; i < count(); ++i)
        if (const RadKernelInfo* k = at(i); k && k->name) by[k->name] = Row{k};

    struct Expect { const char* name; int hd; int gqa; int wmin; const char* kv; };
    const Expect exp[] = {
        {"attn_flash_h256_gqa4_bf16kv", 256, 4, 1, "bf16"}, {"attn_flash_h256_gqa4_i8kv", 256, 4, 1, "i8"},
        {"attn_flash_h256_gqa8_bf16kv", 256, 8, 1, "bf16"}, {"attn_flash_h256_gqa8_i8kv", 256, 8, 1, "i8"},
        {"attn_flash_h512_gqa2_bf16kv", 512, 2, 0, "bf16"}, {"attn_flash_h512_gqa2_i8kv", 512, 2, 0, "i8"},
        {"attn_flash_h512_gqa4_bf16kv", 512, 4, 0, "bf16"}, {"attn_flash_h512_gqa4_i8kv", 512, 4, 0, "i8"},
        {"attn_flash_h512_gqa8_bf16kv", 512, 8, 0, "bf16"}, {"attn_flash_h512_gqa8_i8kv", 512, 8, 0, "i8"},
        {"attn_flash_h512_gqa16_bf16kv", 512, 16, 0, "bf16"}, {"attn_flash_h512_gqa16_i8kv", 512, 16, 0, "i8"},
    };
    for (const auto& e : exp) {
        auto it = by.find(e.name);
        assert(it != by.end());
        const Row& r = it->second;
        assert(std::strcmp(r.k->op, "attn_paged") == 0);
        assert(r.k->launch && r.k->scratch);
        assert(r.k->priority == 51);
        ge(r, "q_len", 65); eq(r, "head_dim", e.hd); eq(r, "gqa", e.gqa);
        eq(r, "block_size", 16); eq(r, "causal", 1); ge(r, "window", e.wmin);
        const RadConstraint* qd = r.find("q_dtype"); assert(qd && qd->op == RAD_C_IN && std::strcmp(qd->sval, "bf16") == 0);
        const RadConstraint* kd = r.find("kv_dtype"); assert(kd && kd->op == RAD_C_IN && std::strcmp(kd->sval, e.kv) == 0);
        /* c3b08096: no chain constraint -- dispatch cannot depend on the chain parameter. */
        assert(r.find("chain") == nullptr);
        /* Flash outranks the window row of the same geometry. */
        std::string win = std::string("attn_window_h") + std::to_string(e.hd) + "_gqa" +
                          std::to_string(e.gqa) + "_" + (std::strcmp(e.kv, "bf16") ? "i8kv" : "bf16kv");
        auto wit = by.find(win);
        assert(wit != by.end() && wit->second.k->priority == 50 && r.k->priority > wit->second.k->priority);
    }
    auto s256 = (int64_t (*)(const RadArgs*))dlsym(h, "r4d_rad_attn_flash_h256_scratch");
    auto s512 = (int64_t (*)(const RadArgs*))dlsym(h, "r4d_rad_attn_flash_h512_scratch");
    auto w256 = (int64_t (*)(const RadArgs*))dlsym(h, "r4d_rad_attn_window_h256_scratch");
    auto w512 = (int64_t (*)(const RadArgs*))dlsym(h, "r4d_rad_attn_window_h512_scratch");
    assert(s256 && s512 && w256 && w512 && s256(nullptr) > 0 && s512(nullptr) > 0 &&
           s256(nullptr) >= w256(nullptr) && s512(nullptr) >= w512(nullptr));
    std::printf("gemma4_flash_claim_test: 12 flash rows, q_len>=65 causal, chain-invariant, ABI 53\n");
    return 0;
}