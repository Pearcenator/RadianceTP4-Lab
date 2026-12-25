# Radiance TP4 Lab — Optimization Queue (`docs/OPTIMIZATION_QUEUE.md`)

As of **2026-12-25 12:40 a.m. CST**. Base repo: `Pearcenator/RadianceTP4-Lab` (`main` @ `ae0f79e9`, upstream **Radiance `v2.13.0`**, `fdf733d9`, ABI `53`; 19 carried PRs + PRs #56–#74). Hardware: **4× AMD Radeon AI PRO R9700 (`gfx1201`, 128 GiB VRAM, 256 GiB RAM, 210 W / -70 mV, stock 1258/1259 MHz MCLK, `tp-wire: exact`, PCIe 4.0 x16 root ports)**.

Spine playbook: [`docs/PEARCE_MODEL_OPTIMIZATION_RUNBOOK.md`](PEARCE_MODEL_OPTIMIZATION_RUNBOOK.md).

---

## Active Queue — Carbon-Verified 6-Wave Fleet Speedup Lineup (Waves A–F, Dec 25)
Verified against `main` (`ae0f79e9`) by 21-agent 3-wave Helium swarm + Carbon adversarial audit. Shared primitives land first in **Wave A** so each of the 8 models is loaded and 20-pass locked in once (`210 W`, `tp-wire: exact`, overall mean KLD + Top-1, 64K cold prefill headline). Already merged in PRs #70–#74 (`ae0f79e9`): Rank-0 `kXpMaxPools=16`, effort parity CI, ML5 `fc2` row-shard + `#1715` SDSA, `#1702` MXFP4 `dot4` (`T<=64`), DS4.1 8-wave LDS indexer + `M<=64` multi-GEMMs + `256K` ctx (`51200 MiB` host pool).

### Wave A — Shared Fleet Primitives (`55–75 min`, unit/selftest/audit gates only)
- **Fleet `q_temp` fix (ABI-53 safe):** Pass `pack_temp=true` for all drafters in `core/engine_draft.cpp:1240`; make `rad_mtp_couple_eff_temp` (`abi/rad_spechub.h:94-97`) apply floored `sp.temp * q_temp` (keep serial MTP `q_temp=1.0`, clamp block multiplier below `sp.temp=0.5`); update `tests/mtp_couple_plan_test.cpp:398-400`.
- **`libr4d/r4d_gemm_8a8_prefill.h` 3-line bit-exact win:** `readfirstlane(blockIdx.x)` (`:145`), conflict-free `sr` bijection (`:169`, `512 -> 0` `st_a` bank conflicts/block), bit-exact `kBiasAcc` for `SB=256` (`:235`).
- **`libr4d/r4d_gemm_i8a8.hip` decode wins:** `N>=2048` `kpar2`, `KW=3/5/6/12 SINGLE=true`, `SB=256` `step_ug1` ping-pong + `rb_first<1>()` + `kpar2` (`<=8` waves/SIMD) + `gemm_i8a8_gated` `g=256`, and chain `gemm_i8_kpar2_relu2_had_i8g_kernel` **replacing `if (!smem.last) return;` with `if (smem.last) { ... }` + unpadded `dim3(nblk2)`** to prevent 4-GPU deadlock. Keep `KW` matched with `r4d_rad_gemm_i8a8_gated` for `r4d_selftest`.
- **TP4 exact AR safety & speed (keep `drain=1` on `world==4`):** Move `r4d_ar_wide_link_wake<4>` **after** `r4d_chain_flush_scalar()` in `r4d_ar_oneshot_Nrank_exact.hip`, `r4d_ar_ihc_junction.hip`, and `r4d_fused_quant.hip`; switch `ihc_junction` and `fused_quant` to `r4d_ar_handshake_lds<4>` (with `wake_bytes` extent checks); add `R4D_AR_4RANK_ONESHOT_MAX_ELEMS = 131071` (`256 KiB` BF16) on `cArTsExact4{,Lane}` and fix `r4d_ar_twoshot_coded_ok` (`r4d_ar_twoshot_Nrank_exact.hip:620`) to accept `coded_u4_fits_slot` (`n % 64 == 0`).
- **MoE safety + safe IQR wins:** Fix `r4d_moe_mxfp4.hip` stale scalar-cache hazard behind `r4d_chain_wait_vec()` using vector `vload()` on `offset[]`/`sorted[]`; apply safe `r4d_moe_iqr.hip` wins (`kShortRuns | kCompactRuns` for `top_k==10`, `D::fetch` `rt % c.run_tiles` hoist, `kDotRows=4`, 1D grids); fix `arch/common/rad_block_moe_q.h:2844` `xp.router_f32 = xp_sig && !glm_router.w_bf16 ? 1 : 0`.
- **Core placement fixes:** Gate `heat.cpp:287` `burst` wipe on `prefill` only (stops `c>=2` PCIe expert thrashing); gate `EarlyTiering` (`engine.cpp:1795`) on `mover.in_flight() > 0` (fixes 100% `c=1` `issue_ahead` stall under `expert-early-promote: true`); double-buffer `couple_draw_stage_[2]` with per-slot `couple_copy_ev_[2][r]`.
- **Gates:** `ctest -L unit`, `r4d_selftest`, `tests/chain_scalar_audit.py --check`, `libr4d/isa/res.sh` (0 VGPR spills).

### Wave B — Hy4.1 Flash Lock-In & `:11437` Prod Cutover (`55–75 min`)
- Wire `decl_gated_fold_i8` in `arch/hyv4flash/hyv4flash_moe.h:106` & `hyv4flash_dfly.h`; adapt `SharedSide` to single-queue lane-0 `MoeQ::Beside` (`rad_block_moe_q.h:799`); enable `arij_row_split` (`r4d_ar_ihc_junction.hip:210`) for `M <= 8`.
- Wire already-scaffolded `overlap=1` dense-output prefill AR (`ar_twoshot_4rank_exact_lane`) + chunk-0 `attn_kv_sink_nonabs_bq4` / trailing sliding compaction; A/B `RADIANCE_MLA_LAST_REDUCE=1`, `spec=5`, `place-shadow-slots: 4`, `checkpoint-policy: tip-only`, and `RADIANCE_HY4_INDEXER=fp8` (strict `< 0.003` mean KLD delta gate).
- Full 20-pass BetterBench + 64K PF + `c=1..16` + KLD check, push `main` + update `history.json`/`summary.svg`, cut over `:11437` prod.

### Wave C — Mistral 5 Nano 95B & Mistral 5 Flash 422B (`75–95 min`)
- Fanout-guarded `moe_mxfp4_dot4` widening (`T <= 256..320` for `KPL==1`/`RM==4`, `T <= 128` for `KPL==2`, keep `T <= 64` for `KPL==4`, add `R4D_WAVES(8)`).
- Fix `arch/mistrallarge5/mistrallarge5.cpp:1206` `expert-split: experts` validation; port `radiance-ktq` drop-in `r4d_mqa_sparse_pair_h256.hip` (`BQ=4`/`BQ=2`, zero-barrier `global_load_tr_b128`, audited for 0 `"+s"`); flatten 2D grids & chain `dsa_token_score8_kernel` / `dsa_token_select_1pass_kernel` in `r4d_ernie_dsa.hip`.
- **Flash 422B config:** Set `max-num-batched-tokens: 8192` **with `host-pool-mib: 73728`** (prevents `+2.0 GiB` arena eviction OOM at `65536`), `prefill-staging: "off"`, `place-shadow-slots: 4`; **reject** `MOE_PASS_ROWS=2048`; sweep `dual_lane` threshold (`T > 64/128/256`).
- Full 20-pass BetterBench + 64K PF + `c=1..16` on **Mistral Nano 95B** and **Mistral Flash 422B**.

### Wave D — DeepSeek V4.1 Flash 1214 V2 (`70–90 min`)
- Persistent worker thread + scratch in `Ctx::async_start()` (`core/runtime/issue.cpp:1610`); widen Engram `e_gemm1` from `T == 1` to `T <= 16` **with matching `m.ekv_part`, `L.e_gemm1`, and `L.e_gath` `numel` resizing**.
- Unlock DSpark MXFP4 `r4dchain` (`CT=2` in `body_swiglu_fp8`, `no_zero_tail=1` on `op_dn`, add `moe_gemm_q_swiglu_fp8` to `kChained`) + outer-K-tiled `dot4` (`K=2304`, `swiglu_fp8` `K=5120`, `< 128` VGPRs / 0 spills).
- Tier-1 GPU `dspark_conf_dots` (`983,040 B -> 384 B` D2H at `c=16`) + `CONF_NOSYNC` + gated `--draft-suffix` with `dspark-conf.bin` (skip `conf_.step_time`/`observe_step` on suffix steps) + coupled `conf_resolve` calibration; restore Dec 21 env flags (`INDEX_SHORT=1`, `U1_PACK10=1`, `PREFILL_PIPE=1`, A/B `PREFETCH_KB=0` & `expert-early-promote: false`).
- Full 20-pass BetterBench + 64K PF + `c=1..16` on **DeepSeek V4.1 Flash 1214 V2**.

### Wave E — Muse Glimmer 1.5 30B (`45–60 min`)
- Lift `op_qgkv_multi` & DFlash2 `kMultiMaxM` (`16 -> 64`) and `MuseJunction::sp_hi`/`max_rows` (`32 -> 64`).
- Optimize `ar_rmsnorm_post_had_quant_i8g_sp_kernel`: vectorized `uint4` HBM residual loads/stores + drop `sp=2` HBM re-read (**MUST keep `kR4dSumLanes = 256`** for `r4d_selftest` bit-identity!).
- Wire 72 trunk-junction `prefetch_beside` calls (`blocks=32`, after `ro`/`rdown` and before `j_am`/`j_ma`, A/B gated); implement zero-sync 3-tier adaptive depth (`15/7/3`, ABI-53 safe); add `vision-tower-placement: ram`, `checkpoint-interval: 8192`, `checkpoint-policy: tip-only`; A/B `dc.q_temp` `0.6` vs `0.75`.
- Full 20-pass BetterBench + 64K PF + `c=1..16` on **Muse Glimmer 1.5 30B**.

### Wave F — Qwen 4 35B, Qwen 3.8 Flash Next & ERNIE 5.5 Flash (`105–135 min`) + Final GHCR Container
- **Qwen 4 35B & Qwen 3.8 Flash Next:** `kDecodeGqMax` (`8 -> 16`), QSA `op_attn_gq` (`q_len <= 16`) + 2-way `k+v` multi-GEMM, re-enable wide TP4 `ar_hc_write_4rank` (safe post-Wave A `link_wake` fix; drop `RADIANCE_HC_QUANT_E4M3=1`), `MtpHcBlock` `declare_wread` + `weight-prefetch: "on"`, `16 -> 64` row caps, fix `configs/tp4-qwen38-flash-next.yaml` (`high: medium` bug, `prefill-span: 1`, `ngram-placement: ram`, `checkpoint-interval: 4096`), `opencast.so` ABI-53 `rad_kernel_chain=1`.
- **ERNIE 5.5 Flash:** Remove `prefill-span-pass: step` (`+5.76 GiB` VRAM), set `prefill-span: 1`, `copyless-residents: true`, `host-mib: 233472`, `place-shadow-slots: 4`; enable `ar_mhc_post` for `(g.world == 3 || g.world == 4)` (`fuse_max = 64`); 16-row tiled 1D `dsa_token_score` (`H=64`) + `#1715` row-shard + `mla_row_norm_rope_store`; A/B multi-row `topk_scatter_rows = 16`.
- Full 20-pass BetterBench + 64K PF + `c=1..8` on **Qwen 4 35B**, **Qwen 3.8 Flash Next**, and **ERNIE 5.5 Flash**, then rebuild/push final `ghcr.io/pearcenator/radiance-tp4-lab:latest` and ensure `:11437` prod is healthy at `210 W`.
- **Deferred / Rejected by Carbon:** `r4d_gfx12_occupancy.h` global header (24-VGPR granules already give 8w/SIMD), replacing `kR4dSumLanes=256` (breaks bit-identity for 16 ns), `drain=3` on `world==4` (PCIe slot-reuse race), `MOE_PASS_ROWS=2048` on Flash 422B (halves PCIe PF), `radiance-ktq` superseded plugins (`libr4d_museglimmer`, `r4d_qsa_select_bf16`, `r4d_ds41_ggml_pair`). Run `microBenchmark` (64-task suite) after Wave F (or split after Wave B if hard-pinned to 3:00 a.m. CST).

---

## HF Renames, GitHub Issues #1–#3, Prod Cutover & 20-Pass Lock-In — **DONE Dec 23 (7:29 p.m. CST)**
- **HF repos renamed (auto-redirects active):**
  - `Pearcenator/DeepSeek-V4.1-Flash-1214-V2-IQR-V4-1.83bpw-RAD` (recommended V2)
  - `Pearcenator/DeepSeek-V4.1-Flash-1214-V1-Legacy-IQR-V4-2.08bpw-RAD` (legacy V1, banner updated)
- **GitHub issues resolved & closed (`Pearcenator/RadianceTP4-Lab`):**
  - **#1 (`lbofeng-alt`, DS4.1 vision grid crash):** Confirmed fixed on `main` (`processor.cpp` checks `ceil(gh/3)*ceil(gw/3) <= P/9`, `engine_mm.cpp` rejects bad items per request via `fail_media_item`).
  - **#2 (`lbofeng-alt`, FlashNext TP2 `2.10.1 -> 2.11.0` drop):** Mapped exact SHAs (`v2.10.1..v2.13.0`), verified reporter's exact TP2 `wht6`/`expert_tiered` config on `main` (`330.7 tok/s` code vs `247.6` on `2.11.0` and `319.9` on `2.10.1`; `335.9` JSON vs `253.0` / `323.0`).
  - **#3 (`hirisov`, `tp: 3` DS4.1 V2 `N=25600` abort):** Fixed in PR #59 (`5df9cbe0`: contiguous `engram_kv_full` for `T>1` when padded + `g->M > 1` check in `libr4d/r4d_quant_args.h`); verified `deepseek41_test` (`1/1`) and live 3× R9700 (`17*23=391`, `0` refusals).
- **A/B tuning checks (`RADIANCE_ML5_DUAL_LANE`, `RADIANCE_AR4_NB_CAP_OV`):**
  - **Nano 95B (`RADIANCE_AR4_NB_CAP_OV=8` vs `4`):** Won every metric (`336.1 -> 339.3 tok/s`, `p99 8.6 -> 8.5 ms`, `16K PF 13,224.1 -> 13,351.1`, `64K PF 12,924.9 -> 13,120.7 tok/s`).
  - **Mistral Flash TP4 (`RADIANCE_ML5_DUAL_LANE=0` vs `1`):** `0` restores decode (`148.6 -> 152.1 tok/s`, `p99 26.3 -> 25.5 ms`, `KV 4.23 -> 4.26 GiB`) while dropping `64K PF` (`4,616.4 -> 4,407.5`).
- **Live `radiance-qwen4-prod` cut over** to `tp4-main-v2130-meeow/build` (`prev-v2130` kept stopped for rollback, `OPENCAST_BUNDLE`, `AR_CODED=1`, `HC_QUANT_E4M3=1`, `4K/48G/tip-only`): **`447.4 tok/s`** 5p, `p99 12.0 ms`, `16K PF 11,388.1`, `64K PF 11,199.8`, `19.57 GiB` KV, `UNRAID_TO_PROD_HTTP=200`, hold cleared.
- **BetterBench `26.12.2.2` lock-in sweep (`history.json` + `summary.svg` updated):**
  - **DS4.1 V2 TP4 (20p):** `119.5 tok/s`, `p99 26.4 ms`, `TTFT 96 ms`, `16K PF 6,428.8`, **`64K PF 7,458.5`**, `9.51 GiB/card` KV.
  - **ML5 Flash 422B TP4 (20p, `dual_lane=1`):** `146.7 tok/s`, `p99 26.0 ms`, `TTFT 103 ms`, `16K PF 4,644.4`, **`64K PF 4,625.1`**, `4.23 GiB/card` KV.
  - **Nano 95B TP4 (20p, `nb_cap_ov=8`):** **`333.7 tok/s`**, `p99 8.5 ms`, `TTFT 38 ms`, `16K PF 13,334.6`, `64K PF 13,051.2`, `12.70 GiB/card` KV.
  - **Glimmer 1.5 TP4 (20p):** `254.6 tok/s`, `p99 21.6 ms`, `TTFT 83 ms`, **`16K PF 5,522.2`**, `64K PF 5,181.9`, `13.58 GiB/card` KV.
  - **QFN TP4 (5p):** `334.3 tok/s`, `p99 15.0 ms`, `TTFT 50 ms`, `16K PF 8,489.2`, `64K PF 8,517.1`, `10.58 GiB/card` KV.
  - **ERNIE 5.5 Flash TP4 (5p):** `149.2 tok/s`, `p99 32.5 ms`, `TTFT 78 ms`, `16K PF 2,607.0`, `64K PF 2,252.0`, `3.78 GiB/card` KV.
- **Quick audits:** `microPi` `models.json` lists all 9 local prod models + `local-current` (`upi-daemon` up since Dec 22 3:07 p.m. CST, before `models.json` updated Dec 23 9:07 a.m. CST). Upstream PR `#1552` still open (`merged: False`). `RADIANCE_DS41_U1_PACK10` already wired opt-in (`r4d_moe_iqr.hip:1197`); `q_temp` hardcoded `0.6` (`rad_block_dflash2.h:1907`); `op_qgkv_multi` capped `T <= 16` (`museglimmer.cpp:1235`). Pre-existing `v2.13.0` selftest lines located (`r4d_selftest.cpp:35091, 43994`). `engram-gather-ahead` scoped across `ctx.h`, `ctx.cpp`, `issue.cpp`, `rowprefetch.h`, `deepseek41.cpp` (interleaved with `host_async`/`engram_odirect_on_`, not yet extracted/pushed to Codeberg).

---

## Saved Backlog — `microBenchmark` Community Eval
- **Repo:** [Code000-211/microBenchmark](https://github.com/Code000-211/microBenchmark) (pure Python stdlib, deterministic grading, no LLM-as-a-judge, automatic Radiance/Saber/Xenithium config audit).
- **Suite:** 52 tasks across 7 areas (Coding 10, Tools & Agents 8, Math & Science 6, Safety 6, Language & Grounding 12, Reasoning 6, Multimodal 4; 48 with `--text-only`). Default `5×` runs at `temperature=1.0`, `32k` token cap (`--seeds 42` for quick 1× run, `--no-cap` to lift cap).
- **Calibration:** `Gemini Helium (low, no tools)` = `34/52` (`65.4%`, macro `63.8%`) on `extreme`.
- **Quickstart (submit Pareto/leaderboard PR from `report.html` or `report --submission-out`):**
  ```bash
  git clone https://github.com/Code000-211/microBenchmark.git && cd microBenchmark
  python -m microbenchmark generate tasks.jsonl          # add --text-only for text-only models
  python -m microbenchmark run tasks.jsonl run.jsonl --label stock --allow-exec --workers 16
  python -m microbenchmark report run.jsonl --html-out report.html --config server.yaml
  ```
- **Why run it:** Cross-check quality on our active TP4 models (DeepSeek V4.1 V2, Mistral Flash 422B Pruned IQ3R, Qwen 4 35B OpenCast, Muse Glimmer 1.5, Nano 95B) and confirm `tp-wire: exact` / lossless settings in the audit.

---

## `meeow` TP4 Stack (W0–W5) & Profundus DS4.1 Stack (P1–P4) — **DONE Dec 23 (5:35 p.m. CST)**
- **Branch `feat/profundus-p4-moe-swiglu-fp8` (12 stacked commits over `main` `4695b3d7`, zero ABI 53 break, all `SMOKE: '391'`):**
  - **W0 (`0ce55ea4`):** `#1653` exact resume grid + `#1652` GGML multi-row `M=17..48` (`212/212` unit, `MRVERDICT 50/50`).
  - **W1A (`5debbc6c`):** `#1684` TP4 g128 `fc2` shard + `#1687` wres unroll + `#1688` 4-rank 1-shot fast path (`ML5` `143.4 -> 149.6`, KV `4.04 -> 4.26 GiB/card`).
  - **W1B (`da7d5698`):** `#1685` decode half (`nt_bytes4` + `dsa_token_score8_kernel`; `ML5` `149.9 tok/s`, `p99 24.9 ms`). W1C (`KWaves=8` prefill) reverted.
  - **W2S (`e0ba44b3`):** `#1686` + Neon zero-spill `rank%3` `pslot`/`prank` stagger (`ML5` `149.9 -> 152.0 tok/s`, `+6.0%` vs `v2.13.0`; `DS4.1` `120.5`, `8K PF 5,454.0`, `64K PF 7,456.8`).
  - **W3 (`68e0b8c2`):** Incremental `#1694` (`ar_wres_write_read_i8g_4rank` + TP4 `dual_world` + `#1592`/`!wr->u2` guards; `ML5` `16K PF 4,668.9`, `Nano` `321.4 -> 329.0`).
  - **W4A (`929094e5`) & W4B (`768da8ba`):** Incremental `#1695` (`link_wake` + `handshake_lds`) + `#1696` (TP4 MTP SDSA fusion). `DS4.1` **`124.5 tok/s` (`+4.7%`)**, `Nano` **`331.5 tok/s` (`+3.1%`, `p99 8.5 ms`)**, `ML5` `64K PF` **`4,635.4`**.
  - **W5 (`8ff2587b`):** `#1699` dual drafter `drafter: auto|dflash2|mtp` + opt-in `RADIANCE_ML5_MOE_ROWS`.
  - **Profundus P1 (`bd83fcfa`):** `47036393fd`, `7b7a5495a2+5fbcc0a58d`, `9e2eb0538e` (byte-identical; `DS4.1` `16K PF 6,525.9`, `Glimmer` `p99 21.2 ms`).
  - **Profundus P2 (`7c0367a3`):** `1f1115e052` (DSpark expert VRAM pin; `pinned hot` `97 -> 193` = `96` drafter + `97` trunk, KV unchanged `9.51 GiB`).
  - **Profundus P3 (`5a08ad80`) & P4 (`0ebba5e7`):** `swiglu_clamped_quant_fp8` UE8M0 + `no_zero_tail` + fused `moe_gemm_q_swiglu_fp8` (`f5834569f9`, `decode_chain`, DS4.1 f32-scale fix; `24/24` unit). `DS4.1` `update p50` dropped `-0.1` to `-0.4 ms/step` across every category (`chat 17.4->17.2`, `code 17.6->17.4`, `json 22.8->22.4`, `math 21.7->20.7`), `64K PF` **`7,483.4 tok/s`** (`TTFT 95 ms`).
  - **Qwen 4 OpenCast ABI-53 smoke:** `BOOT=OK`, `SMOKE: '391'`, `425.6 tok/s`, `p99 12.2 ms`.

---

## Wave 2A/2B/2C & Small-Model Wrap-Ups — **DONE Dec 23 (12:45 p.m. CST)**
- **Quick ops:** `radiance-qwen4-prod` cut over live to `v2.13.0` ABI 53 (`tp4-main-v2130/build` + `build-abi53/opencast.so`, `SMOKE: '391'`, `UNRAID_TO_PROD_HTTP=200`, hold cleared, `prev-v2121` kept); `vm.compact_unevictable_allowed=0` persisted (`/etc/sysctl.d/99-radiance-pin.conf`); `radiance-rebase` skill merged (`harness` PR #743); global Antigravity Pushover milestone rule merged (`harness` PR #744); old HF repo `Pearcenator/NemoChonk-Flash-422B-IQ3R-RAD` marked `[MOVED]`/`DEPRECATED`.
- **Wave 2A (`befcake` DS4.1 diffs) — DROPPED:** `compact-verification` was already merged upstream in `v2.12.0` (`45bdf760`). `adaptive-dspark` (without `dspark-conf.bin`) lost across every level (`108.9` vs `118.9` single-stream `-8.4%`; `c=1 92.9` vs `108.2`, `c=2 142.4` vs `157.4`, `c=4 194.5` vs `204.5`, `c=8 221.1` vs `228.1`). Branch deleted, `aibuild` scratch removed.
- **Wave 2B (`WANAB3` + `rheo`) — NO MISSING PORTABLE KERNELS:** `r4d_rad_logits_gemm_wmma`, `dflash_conv_had_quant_i8g`, `dflash_conv_add_rmsnorm`, and `spechub`'s `rad_mtp_rrs_draw_rheo`/`rad_mtp_trav_walk_tree` are already in tree; `gemm_i8a8_multi_sk` and `dflash_conv_add_rmsnorm_had_quant_i8g` are not in `WANAB3/r9700x2-extreme`; `ar_dflash_conv_add_rmsnorm` is TP2 P2P-only.
- **Wave 2C (upstream `#1646`/`#1650`/`#1682`):**
  - **PR `#1646` (plain-image vision cache):** **MERGED** as PR #56 (`bd50f353`, 4 files `+35/-24`, zero ABI break, `212/212` unit tests).
  - **PR `#1682` (`ced_replay`):** **SKIPPED** — `#1430`'s `ced_compact` (default on) already compacts DS4.1 V2's decoder layers to `2,560` rows while keeping graph replay.
  - **PR `#1650` (Sculpt-E):** **DEFERRED** — breaks ABI 53, not lossless, upstream benchmarks still empty.
- **Small-model wrap-ups:**
  - **Glimmer 1.5 TP4 (`couple_d15`, `bf16` KV, `draft_tree=1`):** JSON check passed at `max_tokens=2048` (`ok=True`, `finish=stop`); 12-prompt sysadmin refusal probe at `max_tokens=4096` scored **`0/12` refusals, `0/12` truncated, `12/12` answered** (no `control_vector_ok` needed).
  - **Glimmer 1.5 TP2 (`draft_tree=1`, `bf16` KV, `couple_d15`, `--passes 20`):** **`164.5 tok/s` weighted**, `p99 35.9 ms`, `TTFT 106 ms`, `16K PF 3,989.8`, `64K PF 3,707.2`, `6.96 GiB/card` KV.
  - **ML5 TP4 `16K` + `prefill-span: 1` + `tip-only` + `prefill-staging: "off"`:** **FAILED BOOT (OOM)** — activation arena jumps from `2.25 GiB` (`4K`) to `7.41 GiB` per card, spilling `4.52 GiB/card` to disk. `4K` preset stays default.
- **Deferred / external:** Wave 5 (`upstream/engram-gather-ahead`, scoped against `v2.13.0`), `RADIANCE_ML5_MTP_QTEMP` (`spechub` schema change needed), Flash 422B KTQ (external wait), optional `v2.13.0` `--passes 20` lock-in sweep on TP4 models.

---

## Upstream `v2.13.0` Rebase (`merge/v2.13.0`, ABI `53`) — **DONE Dec 23 (11:30 a.m. CST)**
Full summary: [`docs/merges/2026-12-23-v2.13.0.md`](merges/2026-12-23-v2.13.0.md).
- Merged `v2.13.0` (`fdf733d9`, 232 files changed) with Neon diff audit; dropped 15 merged/superseded PRs (`docs/carried_prs.json`: `34 -> 19`), kept `#1592`'s 6 TP4 safety guards + `#1515` `router_fuse` guard in `lab_only_stacks`.
- **`212/212` host unit tests passed (`0` failed)**; rebuilt `opencast 4.1.0` against merged ABI `53` headers (`build-abi53/opencast.so`, `ocast_plugin_test` passed, `rad-info --plugins` clean).
- **7-model 5-pass prod speed check (zero regressions, all `SMOKE: '391'`):** Qwen 4 `451.8` (`p99 12.0 ms`, `16K PF 11,355`, `19.57 GiB` KV), Nano `321.4` (`8.6 ms`, `13,452`), QFN `346.1` (`15.1 ms`, `8,513`), Glimmer `263.9` (`21.5 ms`, `5,539`), ERNIE `152.5` (`32.4 ms`, `2,619`), ML5 TP4 `143.4` (`25.7 ms`, `4,558`, `4.04 GiB` KV), DS4.1 V2 `118.9` (`26.7 ms`, `6,517` 16K / `7,444` 64K, `9.51 GiB` KV).
- Staged at `/srv/radiance-flash/tp4-main-v2130/build` awaiting cutover approval; live `radiance-qwen4-prod` intact (`HTTP 200` on `11437`, Unraid hold cleared, `568G` free).
- Created reusable skill `radiance-rebase` (`~/.agents/skills/radiance-rebase`).

---

## Neon Overnight Waves 3 & 4 (Fleet Sweep + `--passes 20` Lock-In) — **DONE Dec 23 (5:17 a.m. CST)**
- **Qwen 4 35B OpenCast (`4K/48G/tip-only`, `moe_iqr`):** `434.9 tok/s` (`--passes 20`, `470.4` 5-pass), `p99 12.0 ms`, `16K PF 11,387`, `64K PF 11,196`. *(Kept existing live `radiance-qwen4-prod` intact; staged build ready in `/srv/radiance-flash/tp4-main-v2121-post/build` for morning approval.)*
- **Mistral Nano 95B (`--passes 5`):** `329.9 tok/s` (`+2.5%`), **`p99 8.6 ms`**, `16K PF 13,422`, `12.74 GiB/card` KV.
- **Qwen 3.8 Flash Next (`4K/n9/tip-only`):** `322.2 tok/s` (`--passes 20`, `343.2` 5-pass), `p99 15.0 ms`, `16K PF 8,512`, `64K PF 8,482`, `10.61 GiB/card` KV. Updated `configs/tp4-qwen38-flash-next.yaml`.
- **Muse Glimmer 1.5 TP4 (`bf16` KV, `#1675`):** Default `couple_d15` **`262.3 tok/s`** (`--passes 20`, `p99 21.6 ms`, `16K PF 5,456`, tool/SVG pass) beats opt-in `RADIANCE_MUSE_DRAFT_TREE=1` (`256.9 tok/s`, `p99 25.2 ms`, `16K PF 5,516`; tree still wins `c=2/4/8`). `FUNC_JSON` truncated in `</think>` at `max_tokens=256`.
- **ERNIE 5.5 Flash (`prefill-staging: "off"`, `--passes 5`):** **`154.2 tok/s` (`+6.9%`)**, **`16K PF 2,598 (+17.4%)`**. Updated `configs/tp4-ernie55-flash.yaml`.
- **Hy4 Flash (`--passes 5`, no CAST vector):** `188.3 tok/s`, `p99 16.4 ms`, `16K PF 5,281`.
- **DeepSeek V4.1 V2 TP4 (`prefill-staging: "off"`, `--passes 20`):** **`121.2 tok/s`**, `p99 26.6 ms`, **`8K PF 5,311`**, **`16K PF 6,467`**, **`32K PF 7,070`**, **`64K PF 7,441.0 (+16.2%)`**, **`9.51 GiB/card` KV (`14.2` full 400K ctx)**.

---

## Neon Overnight Wave 1 (`feat/upstream-wave2-pr-batch`) — **DONE Dec 23 (4:00 a.m. CST)**
Applied `#1641`, `#1643`, `#1644`, `#1645`, `#1649`, `#1657`, `#1680` (+ `vram_budget.cpp` fix so `--prefill-staging off` skips ring reservation!), `#1681`, `gostar@48369e3ea1` (`moe_iqr_kernel` fast-path), and `gostar@5c7c6d138c` (drop unused BF16 `eff.x` on Mistral `expert_a8`). `211/211` unit tests pass.
- **Qwen 4 35B OpenCast TP4:** **`456.0 -> 470.4 tok/s` (`+3.2%`)**, `p99 11.8 ms`, `TTFT 30 ms`, `16K PF 11,381`, `64K PF 11,212`.
- **Muse Glimmer 1.5 TP4 (`couple_d15`):** **`275.6 -> 276.2 tok/s`** (`+5.4` vs `v2.12.1`), `p99 21.5 ms`, `TTFT 82 ms`, `16K PF 5,496`.
- **Muse Glimmer 1.5 TP4 (`draft_tree=1`):** `c=1 230.6`, `c=2 362.9`, `c=4 543.8`, `c=8 647.5`, `16K PF 5,524`, `64K PF 5,204` (`#1657` `gqa16w` applies to TP1/TP2; TP4 uses `gqa8`).
- **Mistral 5 Flash `pearce-165g` TP4 (`prefill-staging: "off"`):** **`145.2 tok/s`**, **`4,580` 16K PF**, **`4,528` 64K PF**, **`4.04 GiB/card` KV** (vs `3.65`). *(Caught & fixed `eff.x` drop triggering `1.15 GiB` ring which tanked PF to `3,008`!)*
- **Mistral 5 Flash `pearce-165g` TP2 `192G` (`prefill-staging: "off"`):** **`50.0 tok/s`**, **`1,976 / 2,006 / 2,002` PF**, **`7.83 GiB/card` KV (`3.2×` stock!)**.
- **DeepSeek V4.1 V2 TP4 (`prefill-staging: "off"`):** `123.4 tok/s` (`124.1` w/ staging on), `TTFT 96 ms`, **`8K PF 5,280 (+23.5%)`**, **`16K PF 6,381 (+6.7%)`**, **`32K PF 7,050 (+16.2%)`**, **`64K PF 7,422.3 (+16.2%)`**, **`9.51 GiB/card` KV (`14.2` full 400K ctx!)**.

---

## Post-`v2.12.1` PR Batch (`feat/post-v2121-pr-batch`) — **DONE Dec 23**
Applied and verified `#1637` (`kDmaBehindMax=2048`, merged upstream), `#1638` (`KVManager::prereclaim`, merged upstream), `#1672` (`r4d_ggml_wmma_moe` live-expert walk), `#1673` (`MADV_NOHUGEPAGE` post-lock), and `#1675` (`gate_had_quant_i8g` on Muse Glimmer). `211/211` unit tests pass (`museglimmer_test` updated for `gate_had_quant_i8g`).
- **Glimmer 1.5 TP4 (`couple_d15`, `bf16` KV, `--passes 5`):** `270.8 -> 275.6 tok/s` (`+1.8%`), `TTFT p50 84 -> 81 ms`, `p99 21.5 ms`, `2K PF +7.1%`, `16K PF 5,519.7`, `64K PF 5,181.4`.
- **Glimmer 1.5 TP4 (`RADIANCE_MUSE_DRAFT_TREE=1` + `#1675`, `--passes 5`):** `270.0 -> 291.5 tok/s` (`+8.0%`), `TTFT p50 86 -> 84 ms`, `16K PF 5,452.5 (+2.9%)`, `64K PF 5,191.1`; `c=1 230.0`, `c=2 358.6`, `c=4 536.1`, `c=8 627.1` (`48/48` ok each).
- **DeepSeek V4.1 V2 TP4 (`ds41-ram`, `--passes 5`):** `118.8 -> 124.0 tok/s` (`+4.4%`), `TTFT p50 100 -> 96 ms`, `8K` PF min `1,561 -> 4,232`, `64K` PF min `5,463 -> 6,386`.
- **Mistral 5 Flash `pearce-165g` TP4 (`--passes 5`):** `139.7 tok/s`, `p99 25.9 ms`, `16K PF 4,522.8`, `64K PF 4,534.5`, zero DMA fallback warnings.
- **Open upstream candidates next:** PR `#1680` (`--prefill-staging off` flag), PR `#1681` (lock ROCr runtime ranges + `vm.compact_unevictable_allowed=0` warning), standalone Engram gather-ahead PR split from `#1430`.

---

## Wave 5 — Immediate Post-Mistral Batch
1. ~~**Rebase/merge upstream Radiance `v2.12.1` (`60883f88`):**~~ **DONE** (`b5ffb266`, Gitea PR #37, `211/211` host unit tests green on `/srv/radiance-flash/tp4-main-v2121/build`).
2. ~~**`PrefillStager` ON/OFF & ring-size A/B (TP2 `192 GiB`):**~~ **DONE Dec 22 (`RADIANCE_PREFILL_STAGER=0`):** HUGE win on Mistral Flash TP2 `192 GiB`! Turning off the `4.36 GiB` ring jumped KV cache **`2.8×`** (`2.42 -> 6.78 GiB/card`, lending `6.29 GiB` to experts), decode `49.4 -> 49.9 tok/s`, and cold prefill **`+30%` to `+66%`** (`2K 623->1,032`, `8K 1,190->1,701`, `16K 1,498->1,952`, `32K 1,517->1,975`, `64K 1,504->1,986 tok/s`). Optional follow-up: test `max_num_batched_tokens: 16384` + `tip-only` on TP4.
3. ~~**DeepSeek V4.1 V2 Engram A/B (`ram` / `odirect` / `pagecache`, TP4 `256 GiB` + TP2 `128 GiB`):**~~ **DONE Dec 22 on `v2.12.1` (`--passes 3`):** TP4 `ram` (`212 s` boot) `118.8 tok/s` / `6,465` 64K PF; TP4 `pagecache` (`32 s`) **`120.6 tok/s`** / `6,161` 64K PF; TP4 `odirect` (`32 s`) `114.7 tok/s` / `2,478` 64K PF (`-62%`). TP2 strict `128 GiB` cgroup: `pagecache` (`34 s`) `59.4 tok/s` / **`3,127 / 3,569 / 3,629`** PF vs `odirect` (`32 s`) `59.7 tok/s` / `2,180 / 2,469 / 2,516` PF (`-31%`). Keep `O_DIRECT` off by default.
4. ~~**Restart `radiance-qwen4-prod` onto `v2.12.1` + config sweep:**~~ **DONE Dec 22 (10:29 p.m. CST):** Live `radiance-qwen4-prod` running `v2.12.1` (`opencast 4.1.0`, `4K` chunk, `48 GiB` prefix cache, `tip-only`, `19.57 GiB` KV, `2.12 GiB` host ckpt RAM, `19.5 s` boot, `SMOKE: '391'`, live `--passes 3`: `431.4 tok/s`, **`p99 11.8 ms`**, PF **`11,410` 16K / `11,179` 64K**). Rollback saved as `radiance-qwen4-prod.prev-v2120`. Unraid reaches `11437` and `/tmp/pearcegpt-successor-health.hold` cleared.
5. **Optional `RADIANCE_ML5_MTP_QTEMP` A/B on Mistral 5 Flash (`pearce-165g`):**
   - Verified Dec 22: `mtp_couple_propose` (`arch/mistrallarge5/rad_block_ml5_mtp.h:481`) has no `q_temp` operand today — deferred (requires `spechub` schema change).

---

## Longer-Tail Fleet Queue
1. ~~**DeepSeek V4.1 V1 vs V2 true-`max` (`100`, `131072` tokens) Pelican SVG A/B:**~~ **DONE Dec 22 (10:59 p.m. CST):** Both finished `stop` with valid animated SVGs (`seed 42`, `temp 1.0`). V1 (`2.08 bpw`): `44,181` tok (`38,766` think / `5,415` ans) in `398.4 s` (`110.9 tok/s`), `14,194 B` / `274` lines / `20` anims. V2 (`1.83 bpw`): `85,415` tok (`78,202` think / `7,213` ans) in `777.8 s` (`109.8 tok/s`), `18,638 B` / `341` lines / `23` anims. `build_pelican_gallery.py` heading already corrected to `High Effort, 75`.
2. **Shared engine & sampler wins:**
   - `RADIANCE_DS41_U1_PACK10` & `moe_iqr` mid-`T` tuning; opt-in phase-aware *NOWAIT* + soft `</think>` exit ramp; upstream PR `#1552` (CPU-tail MXFP4/IQR-V4); `DoSA++` audit for 8-head DSA prefill.
3. **All-VRAM 27B–35B models (Qwen 4 35B, Gemma 4):**
   - Optional Colab `SoloSpec` LoRA or `DFlash2` + `draft_tree` drafters.
4. **KTQ triage across models (verified Dec 22 from `keptn42/radiance-ktq`):**
   - **Muse Glimmer 1.5 30B — YES (Wave G2 below):** `keptn/muse-glimmer-1.5-30b-ktq` Rev 2.1 flagship **`h750-iq8r` (`32.50 GiB`, replaced `h709`)** beats stock `IQ8R` (`35.29 GiB`) on `wikitext-2` (`+0.00080` vs `+0.00094` Delta KLD, `98.89%` Top-1, `7.7893` PPL) and adds selective `a8g128` prefill acceleration (`+36% to +43%` TP2 prefill). `radiance-ktq` (`ktq-2.12.1-r0.7.6`) targets stock `v2.12.1` (ABI 52).
   - **Mistral 5 Flash 422B — WAIT:** `nemochonk_ktq.so` targets Nano 95B today (`keptn/nemochonk-nano-95B-a7b-preview-ktq` updated Dec 22 4:18 p.m. CST: `h406` `53.07 GiB` `+0.00714` wt2 KLD / `860K` KV, `h382` `50.70 GiB` `+0.01008` KLD / `1.06M` KV on TP2; `Hero422` idle since Dec 3). Wait for Flash 422B KTQ numbers before converting past `pearce-165g`.
   - **DeepSeek V4.1 Flash 1214 — SKIP for now:** `deepseek41_ktq` README lists `3.15 bpw` KTQ at `0.0222` KLD (nearly 2× worse than our V2 `1.83 bpw` IQR-V4's `0.011615`) and targets TP8 `_mod4`, not our TP4 256 GiB rig.
   - Skip `NemoSand`.
5. **Final wrap-up:** Before/after BetterBench `26.12.2.2` table across all active `configs/tp4-*.yaml` models and finalize `docs/PEARCE_MODEL_OPTIMIZATION_RUNBOOK.md`.

---

## Muse Glimmer 1.5 30B (`IQ8R` / `dyn8-i8` / `KTQ`) Game Plan

### Snapshot & Resolved Findings
- **Existing container:** `/srv/radiance-flash/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-IQ8R.rad` (~34.04 GiB, Danielkgr RTN `IQ8R` + DFlash2 + BF16 ViT-G/14, TP4 `all_vram`).
- **Root cause of `v2.12.0` "decode dip" (`258.8` -> `225.1 tok/s`):** Commit `c5a4d634` switched `num-speculative-tokens` from `15` to `7` 11 minutes before the run. Step latency improved (`update_p50` `20.0` -> `19.0 ms`, `-5%`) and prefill rose `+2.1%`. `d11` is illegal (`block_size = n_spec + 1` must be a power of two: `d3`, `d7`, `d15` only).
- **Guardrails:** 210 W / -70 mV, stock MCLK, `tp-wire: exact` (no `wht6`), `< 2 GiB`/card VRAM drain, never add `<|eom|>` to `eos_token_id`, keep chat grammar triggers disabled.
- **DFlash2 flag exclusions:**
  - `draft-suffix: "on"` works with linear chain (`d15`/`d7`/`d3`), `draft-coupling: "on"`, `--draft-verify token|traversal`; **blocks** `draft_tree`, `--draft-window adaptive`, `--draft-verify block`.
  - `draft-coupling: "on"` works with `draft-suffix: "on"` and `--draft-depth adaptive`; **blocks** `draft_tree` and hardcodes `dc.q_temp = 0.6` (`rad_block_dflash2.h:1907`).
  - `draft_tree` **blocks** both `draft-coupling` and `draft-suffix`.

### Waves G0–G4
- ~~**Wave G0 — Zero-code re-baseline & config sweep (chain arms, KV, concurrency, reasoning):**~~ **DONE Dec 22 on `v2.12.1` (`--passes 5`, `CONFIG_HSA_AMD_P2P=y` verified):** `couple_d15` (`draft-coupling: "on"`, `traversal`, `draft-suffix: "off"`) won at **`263.1 tok/s`** (`i8` KV) and **`270.8 tok/s`** (`bf16` KV, `+3.8%`, `p99 21.6 ms`, `16K PF 5,473`, new default in `configs/tp4-muse-glimmer-1.5.yaml`). Concurrency (`i8` KV): `d15` wins `c=1` (`228.9`), `d7` wins `c=2/4` (`359.3 / 561.6`), `d3` wins `c=8` (`724.2`). `reasoning_effort` (4-task smoke): `low` **4/4 in `1.91 s` (5× faster)** vs `medium` `6.05 s`, `high` `9.80 s`, `xhigh` `9.54 s`.
- ~~**Wave G1 — Small surgical C++/HIP wins:**~~ **DONE Dec 22 (`57741810`):** Shipped wide `KW=8` (`ngrp=26`) tail fix, `g256` DFlash2 multi-ops, and `16 MiB` prefetch (`r4d_selftest gemm_i8a8_multi_m16` 100% pass incl. `ngrp=9, 26`; `211/211` unit tests pass; `266.3 tok/s`, `16K PF 5,482`). `o.repl_layers=true` **NO-GO** (`246.2 tok/s`, `+3.0 ms/step`), reverted default to `false` (opt-in `RADIANCE_DF2_REPL=1`). Still open if needed: `MuseJunction` `M <= 64`, `op_qgkv_multi` `T <= 32`, configurable `q_temp`.
- ~~**Wave G2 — Quant, KV & TP topology shootout:**~~ **DONE Dec 22 (speed & topology; `kld-record` + optional `60k41p`/`IQ4R`/`g128` repack deferred):** Stock `IQ8R` won speed on both **TP4** (`270.8` vs `dyn8-i8` `252.1` vs `KTQ h750-iq8r` `230.7 tok/s`, `245.1` w/ `RADIANCE_MUSE_DRAFT_TREE=1`) and **TP2** (`167.7` vs `h750-iq8r` `155.3` vs `dyn8-i8` `153.6 tok/s`, `16K PF 3,957` vs `3,186` vs `3,815`). `h750-iq8r` stays the quality reference (`+0.00080` wt2 KLD, `-1.54 GiB`), while `c=8` TP4 dropped to `408.3` (`int8_verify` auto-off > `5.10 bpw`). `draft-verify: block` **NO-GO** (`227.1 tok/s`). `2× TP2` on stock `IQ8R` offers `~335 tok/s` aggregate.
- ~~**Wave G3 — Heavier fusions & tree drafting (profile first, `>= 3%` share):**~~ **DONE Dec 22 (11:34 p.m. CST):**
  - `draft_tree` (`RADIANCE_MUSE_DRAFT_TREE=1`, opt-in default off): **TP4 `270.0` single / `c=2 356.5 (+6.9%)` / `c=4 553.2 (+42.9%)` / `c=8 658.2`; TP2 `179.2 (+6.9%)` (`~358` at 2× TP2)**. Fused `muse_attn_paged_gate_tree`: **NO-GO** (`265.5` TP4 / `177.6` TP2, reverted).
  - **TP4 `profile-ops` (`IQ8R`, `bf16` KV, 88,264 ops, 4 ranks, 541.6 s accounted):** `gemm_nt_q` **`55.86%`**, `ar_rmsnorm_post_had_quant_i8g` **`17.86%`**, `gemm_nt_q_multi` **`8.32%`** (`82.04%` combined). Both deferred candidates fell **under `3%`**: `gated_had_quant_i8g` **`1.61%`** (skip 3-plane `gemm_i8a8_gated` loader) and `attn_paged(full_NoPE)` **`0.62%`** (skip NoPE kernel); `logits_gemm` `2.32%`, `attn_paged(sliding)` `2.19%`, `qkv_norm_rope_kv_store` `1.95%`, `gemm_nt` `1.92%`, `all_reduce` `1.69%`, `had_quant_act_i8g` `1.49%`, `act_mul` `1.29%`. Watchlist: `ReTrace`, `UBTree`/`DDTree`, `SoloSpec`, `fa4-amd`.
- **Wave G4 — Verification, refusal check, presets & docs:** Refusal probe (conditional local-only `control_vector_ok`), `ctest -L unit -LE gpu`, `--passes 20` BetterBench on final TP4/TP2 presets, `pytest`/JSON/vision/SVG checks, `record_benchmark.py`, update `README.md`/`TP4-LAB.md`, isolated upstream PRs, private HF upload first.

### Glimmer Dead Ends
- `d11` depth (non-power-of-two `block_size`), `--tp-wire wht6`, `DoSA++`, **KTQ/TurboQuant trellis *KV cache* (`llama-tq`)** for speed, `i4r`/`q4_1` KV today (refused by `museglimmer.cpp`), `EAGLE-3`/`MTP`/Weight-Space Top-1 Alignment, vision CPU offload, `RADIANCE_HC_QUANT_E4M3`, `--draft-vocab`, re-enabling chat grammar triggers, putting `<|eom|>` in `eos_token_id`.
