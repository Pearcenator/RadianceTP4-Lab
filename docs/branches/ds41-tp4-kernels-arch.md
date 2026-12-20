# ds41-tp4-kernels-arch: Stage 2A DS41 TP4 kernels, architecture and vision cache

Branch: `feat/ds41-tp4-kernels-arch` (base `main`, Radiance v2.11.0, ABI 52, commit `6ff9e6ba`)

## Goal

Port the non-absorbed DeepSeek-V4.1 TP4 architecture, vision cache, `#1417` exact router auto-downgrade and RDNA4 kernel speedups from the read-only reference `ds41-gh/main` (`bf97ffb6`) onto `main` (`6ff9e6ba`, v2.11.0 ABI 52 plus Stages 0/1A/1B/2B). Reconcile every overlapping hunk with v2.11.0's refactored kernels and runtime; keep all v2.11.0, Stage 1A and Stage 1B behavior intact. Stage 1A/1B files, Stage 2B placement/scheduler/config files and `libr4d/r4d_hc_bf16.hip` are untouched.

## Ported commits and features

| Upstream | Change in this branch |
| --- | --- |
| `de1790ac`, `6092f338` | DeepSeek-V4.1 TP4 architecture and non-absorbed RDNA4 kernel work: `arch/deepseek41/deepseek41.cpp` (`FUSE_CONN`, `RADIANCE_DS41_ENGRAM_GATHER_AHEAD`, `RADIANCE_DS41_CED_SKIP`, `CED_COMPACT`, `SPLIT_INDEX`, `QKV_MULTI` / `STEP_TRIM`, DSpark head/confidence buffer declarations and `u1` trellis routing), `arch/deepseek41/ds41_vision.h`, runtime gather-ahead/async helpers (`core/runtime/{ctx,issue,rowprefetch}.{h,cpp}`), builder/engine wiring, DS41 elementwise/sparse kernels, all-reduce coded-weight/shard-table and mHC PCN HQ entries, fused quant/gemm/moe/rmsnorm updates, plugin GLM/spechub updates, and their libref/libavx/shape/selftest/test wiring. |
| `d5248475` (#1417) | Exact F32-to-BF16 router auto-downgrade in `abi/rad_builder.h`, `core/build/{rad_build.h,rad_builder.cpp,startup.cpp}`, `arch/deepseek41/deepseek41.cpp`, `arch/common/rad_block_glm_router.h`, and `tests/{arch_fakes.h,build_test.cpp,deepseek41_test.cpp}`. Keeps v2.11.0's native BF16 `GlmRouter` detection/row split and Stage 1A's `rad_weight_row_order` selection; no `row_order` on `GlmRouter`. |
| `254da9ba` (#1367/#1425) | Encoded-media LRU cache and redundant TP follower-pass skip in `core/engine_mm.cpp` with `core/engine.cpp` / `core/engine.h` support (`enc_follower`, follower bookkeeping). Keeps v2.11.0's `max_r` / `max_segs` / `fail_item` row-budget model. `core/mm/processor.cpp` and `tests/mm_test.cpp` are left at main, where the #1367 row-capacity fix and `deepseek41_refuses_image_exceeding_merged_row_capacity` test are already present. `core/sched/batch.cpp` is untouched by scope, so `RadBatch` zero-initialisation leaves `ckpt_next` at 0. |
| `368b9f2d` | `ds41_vision.h`'s `map_pad_alt` compatibility (`588->592` pre-padded stem layout) combined with v2.11.0's merged-row capacity check. The placement/scheduler part of this commit belongs to Stage 2B and was not ported here. |
| `265a2adf` | Sampler narrow candidate exchange for short coupled traversals in `core/sample/sampler.{cpp,h}` and `tests/sample_test.cpp`. |
| `94401a76` | `u1` computed-trellis L15 routed experts and IQ8R head slices of at most 64 rows: `kernelcommon/rad_gpu_iqr.h`, `kernelcommon/rad_iqr_layout.h`, `libr4d/r4d_iqr_layout.cpp`, `libr4d/r4d_moe_iqr.hip`, schema/row/selftest/ref/AVX wiring, plus `tests/ds41_enc_class_test.cpp`, `tests/ds41_u1_trellis_test.cpp` and `tests/relayout_iqr_test.cpp`. |
| `ce4e3548` | mHC PCN `post_collapse_norm_hq_run` addition-order and rounding fix in `libr4d/r4d_ar_mhc_pcn.hip`, with `ar_mhc_pcn_hq_4rank` / `ar_mhc_pcn_hq_3rank` entries in `libr4d/r4d_ar_entry.hip`, `kernelcommon/rad_ar_entry.h`, rows/schemas, selftest and ref updates. |
| `13a2dbae` | Variable-vocab shard cooperation helpers only (`RAD_SPECHUB_HD` in `abi/rad_spechub.h`). DS41's older 2.10.1 `proposal_wave` kernel was NOT kept in `plugin/spechub/spechub.hip`: v2.11.0's register-only wave32 `propose` is strictly faster and preserves greedy confidence mode (`status = 2` for `--draft-depth adaptive`). |
| `ea2f4563` | `RAD_SPECHUB_HD` force-inline device attribute in `abi/rad_spechub.h` for strict gfx1201 `radisa` builds. |
| `489c8466` | Stage 1B width-split parity preservation in `r4d_moe_iqr.hip` (`dec_map_min` `top_k >= 8`). |

DS41-only helper files added on this branch: `libr4d/r4d_ar_coded_w.h`, `tests/ds41_enc_class_test.cpp`, `tests/ds41_u1_trellis_test.cpp`, `tests/r4d_ds41_pf_small_device_test.cpp`. `tests/CMakeLists.txt` registers the new tests, including the card test and its CPU budgets.

## Kernel reconciliation and v2.11.0 / Stage 1A-1B preservation

- **`r4d_hc_bf16.hip` and `core/util/json.h`:** `git diff main -- libr4d/r4d_hc_bf16.hip core/util/json.h` is empty. The v2.11.0 `r4d_hc_bf16.hip` is 100% untouched; DS41 selftest expectations that depend on DS41's `r4d_hc_bf16.hip` changes (PF2 write-read fusion, `M <= 32` chain behavior) were not adopted. Main's `hc_write_read` test semantics and its `M` 300/2048 guards remain.
- **`r4d_ds41_elem.{h,hip,inc}` and `r4d_ds41_elem_shapes.inc`:** DS41 speedups ported while keeping Stage 1A's `sigmoid_logit` and embed `F8E4M3` paths.
- **`r4d_ds41_sparse.{h,hip,inc}` and `r4d_ds41_sparse_shapes.inc`:** DS41 sparse kernel and shape updates ported with `tests/r4d_ds41_pf_small_device_test.cpp`; Stage 1B width-split parity untouched.
- **`r4d_fused_quant.hip`:** Main v2.11.0 kernels retained. Added DS41 `swiglu_clamped_quant_fp8_g32` and live-row support; unified launch signature keeps main's positional `g32`, `ue8m0` then appends `live`. `g32` mode 4 uses DS41's swiglu g32 kernel and dispatches via `R4D_GQ_NOG32(4)` for non-g32 so unreachable `<ACT=4>` g32 kernels are not compiled; g32 modes 0/1/3 use main's gated g32 with `live`. Launch rejects `g32 && (rot || i8 || wide)` and `g32 && mode == 4 && (n % 32)`; `rad_swiglu_clamped_quant` rejects `g32 && (K % 32)`; `shape_gated_quant_fp8` enforces `(g == 32 && (n % 32) != 0)` across both `gated_quant_fp8_g32` and `swiglu_clamped_quant_fp8_g32`. Chained live g32 forms use `r4d_chain_wait()` to invalidate scalar L0; unchained/other chained forms keep `r4d_chain_wait_vec()`. `live` validation returns `RAD_E_DTYPE` on bad dtype and `RAD_E_SHAPE` on empty `live`, aligned across `libref`, `libavx`, `libr4d`, and `plugin/glm`.
- **`r4d_gemm_i8a8.hip`:** Kept v2.11.0's refactored kernels, chain guard, cliff padding, `g_split_waves_force` and main `ngrp == 6` KW6 precedence. Ported only DS41's genuinely missing wins: the multi-tile pack kernel and dispatch, wide `gemm_i8a8_multi` (`group=256`, `M <= 64`, NT selection), and the widened KW8 decode window. Pack dispatch guards `N % 128 == 0` (whole 8-tile groups; narrow `knt` 1..4, wide `knt <= 2`) so the pack kernel and `R4D_I8K_PK` block count are safe. Verified `gemm_i8_kpar_accum`'s `kUG == 1` loop handles arbitrary `ngrp >= KW` (for example `ngrp` 9/10 with KW 8). DS41's `gemm_i8_kpar_gated_m16_kernel` was skipped as superseded by main's `gemm_i8_kpar_gated_kernel`; `gemm_i8a8_gated` keeps `origin/main`'s `nullptr` fusion hook so `rad_kbench` fusion byte-identity does not conflict with widened `KW` selection.
- **`r4d_moe.hip` and `arch/common/rad_block_moe_q.h`:** Main v2.11.0 scatter rewrite, gather batching, chain/cliff handling and `HAS_SH` retained. Ported DS41 gather `blockIdx` swap and `top_k <= 8` `SLOTS = 8` specialization, blockmap `skip_tail`, `ES && AL` branch, router preload and `R4D_EMIT`; removed `RADIANCE_XP_TP` (not ported). Kept main's `sgfused` / `sfused`, `use_gu_fused`, `active_rows_buf`, `gq_skips_tail`, `moe_iqr_pairs`, `shared_iqr_pair`, and main's `decl_gated_fold_i8` path for plain rotated int8 shared experts (`decl_gated_fold_iqr` restricted to `sh_gate_up.iqr`).
- **`r4d_moe_iqr.hip`, `r4d_rmsnorm_quant_i8.hip`, `r4d_ar_*.hip`:** DS41 speedups and `u1` trellis / mHC PCN HQ additions reconciled with Stage 1B's width-split parity, 4-rank `ar_wres` entries and `r4d_chain_wait_vec`. `r4d_ar_entry.hip` includes `r4d_ar_coded_w.h`; `rad_ar_entry.h` keeps the 4-rank shard-weight override (`R4D_AR4_SHARD_WEIGHTS`), coded weighted dispatch and 32 MiB slot cap. Stage 1B files `libr4d/r4d_ar_wres.hip`, `libr4d/r4d_wres_wrn.h` and `arch/mistrallarge5/` are untouched.
- **`r4d_ar_oneshot_Nrank_exact.hip`, `r4d_ar_twoshot_Nrank_exact.hip`:** Ported DS41 coded/shared-weight entry updates with Stage 1B 4-rank `ar_wres` entries intact; `r4d_ar_coded_w.h` is the shared declaration for `r4d_ar_twoshot_4rank_exact_coded_w`.
- **`plugin/glm/*`, `libref/ref_hy4.cpp`, `libavx/avx_hy4.cpp`, `libr3d/`:** Kept v2.11.0's `arch/common/rad_glm_tp.h` `w_bf16` shortcut and main's native BF16 GLM detection. Added DS41 `live` optional operand and dynamic active-row cap to `swiglu_clamped_had_quant_i8g` (schema, args, ref, AVX, and kernel); `ref_hy4.cpp` and `avx_hy4.cpp` validate all original descriptor capacities, `group`, `limit`, and `live` before narrowing or returning on `M == 0`, and never enlarge short outputs. `libgeneric/gen_shapes.cpp`, `libr3d/r3d_shapes.cpp`, and `kernelcommon/rad_gpu_fuse.h` expose/wire the 5th optional `live` operand, and `libr3d` explicitly rejects a supplied `live` tensor with `RAD_E_UNSUPPORTED`.
- **`plugin/spechub/spechub.hip`:** Kept unchanged at `origin/main` (v2.11.0 wave32 register-only `propose` and greedy confidence mode preserved); only `abi/rad_spechub.h` carries `RAD_SPECHUB_HD`.
- **Other kernel and core files:** `libgeneric/gen_glm.hip`, `libgeneric/gen_mhc.hip`, `libgeneric/gen_rowtopk_bf16.hip` (`dsp8` fast path guarded with `&& !ids` to preserve Stage 1A shortlist remapping), `libhalo/halo_fused_quant_fp8.hip`, `libr4d/r4d_hca.hip`, `libr4d/r4d_mla_sink.hip` carry the DS41 hunks reconciled onto v2.11.0. `core/engine_mm.cpp` bypasses the encoded-media LRU cache whenever `enc.align_dim > 0 || enc.bound_dim > 0` so v2.11.0 alignment/boundary outputs are never dropped on cache hit. `core/runtime/{ctx,issue}.{h,cpp}` record `async_ev_` once per `launch_async()` before spawning worker threads (eliminating multi-`host_async` event races), drain `ahead_worker_` in `live_pass_done()` (called after `record_pass()` too), and validate rank-2 `gather_ahead` shapes. `arch/deepseek41/deepseek41.cpp` emits `tape_flush` only on `l == c.ple.back()`.
- **ABI/schema:** `RAD_ABI_VERSION` remains `52`, but `RadBatch` grows from 560 bytes on `origin/main` to 568 bytes (`ckpt_next` at offset 560 in `abi/rad_runtime.h`, `abi/rad_abi_layout_rows.h`, `tests/abi_layout_table.h`, `tests/abi_layout_test.cpp`, `core/runtime/ctx.cpp`). This changes the ABI layout fingerprint (`core/plugin/loader.cpp`), so core and all kernel plugins must be rebuilt together. `kRadSo_80` stays at 4 operands for `gelu_mul_quant_i8` and `gelu_mul_quant_i8g`; the 5 live-aware ops use dedicated 5-operand `kRadSo_gated_quant_live`. New schema collision renames `kRadSp_ds303/304/305` and `kRadSo_ds339/340/341/342` keep the schema table unique.

### Skipped as already absorbed or out of Stage 2A scope

- `arch/deepseek41/deepseek41.cpp` merges DSpark/trunk MXFP4 onto DS41 `L.quant_f` group-32 and drops main's `d.ffn_q` group-128 path, while retaining main's `shared_iqr_pair` / `moe_iqr_pairs`.
- Split-index sizing combines DS41's `m.split_index` with main's generalized `aw` / `world` sizing and preserves CED compact offsets.
- Skipped Stage 2B / out-of-scope files: `core/place/*`, `core/sched/*` (including `core/sched/batch.cpp`), `core/device/aql.cpp`, `core/runtime/xprefetch.cpp`, `core/cputail.*`, `core/engine_draft.cpp`, `core/mm/processor.cpp`, release-2b engine/kv files, `RADIANCE_XP_TP`, arena-ladder changes and config presets. `core/config.cpp`, `core/engine_load.cpp` and `arch/rad_arch.h` `map_pad_alt` were already absorbed/superset in main. The DS41 `n_upload` skip was not ported.
- Left main versions where DS41's diff would remove newer main features: `r4d_gemm_8a8_prefill.h`, `r4d_gemm_bf16_nt_m64.hip`, `r4d_ernie_dsa.hip`; `arch/common/rad_glm_tp.h` retains v2.11.0's `w_bf16` shortcut; `tests/mm_test.cpp` retains main's newer vision test and cohere coverage.
- `shape_gated_quant_fp8` enforces `(g == 32 && (n % 32) != 0)` across both `gated_quant_fp8_g32` and `swiglu_clamped_quant_fp8_g32`.
- `ckpt_next` remains 0 because `core/sched/batch.cpp` is outside Stage 2A scope; `RadBatch` grows from 560 to 568 bytes at `RAD_ABI_VERSION` 52, changing the layout fingerprint so core and plugins must be rebuilt together. Normal scheduler runs leave `ckpt_next == 0`, so checkpoint-aware CED skip is NOT active yet.
- Main's v2.11.0 `r4d_hc_bf16.hip` semantics mean DS41 selftest expectations that depend on its PF2 write-read fusion or `M <= 32` chain changes were not ported.

## Modified `.hip` files (for Stage 2 `radisa`)

1. `libgeneric/gen_glm.hip`
2. `libgeneric/gen_mhc.hip`
3. `libgeneric/gen_rowtopk_bf16.hip`
4. `libhalo/halo_fused_quant_fp8.hip`
5. `libr4d/r4d_ar_entry.hip`
6. `libr4d/r4d_ar_mhc_pcn.hip`
7. `libr4d/r4d_ar_oneshot_Nrank_exact.hip`
8. `libr4d/r4d_ar_twoshot_Nrank_exact.hip`
9. `libr4d/r4d_ds41_elem.hip`
10. `libr4d/r4d_ds41_sparse.hip`
11. `libr4d/r4d_fused_quant.hip`
12. `libr4d/r4d_gemm_i8a8.hip`
13. `libr4d/r4d_hca.hip`
14. `libr4d/r4d_mla_sink.hip`
15. `libr4d/r4d_moe_iqr.hip`
16. `libr4d/r4d_moe.hip`
17. `libr4d/r4d_rmsnorm_quant_i8.hip`
18. `plugin/glm/glm.hip`
19. `libr3d/r3d_had_quant.hip` (live refusal only)
20. `libr3d/r3d_quant_fp8.hip` (live refusal only)
21. `libr3d/r3dh_gated_quant.hip` (live refusal only)

## Checks run

Worker checks are host-only; per task rules, no C++ was compiled on macOS and no local `build/` directory was created. No build was run on `aibuild`, and `:11437` / `:11438` were not touched.

1. `git diff --check`: clean (exit 0).
2. `git diff main -- libr4d/r4d_hc_bf16.hip core/util/json.h`: empty. `git diff main -- arch/mistrallarge5 libr4d/r4d_ar_wres.hip libr4d/r4d_wres_wrn.h configs/tp4-nemochonk-* core/place core/sched configs/tp4-ds41-*`: empty.
3. `RAD_ABI_VERSION` is `52`; `RadBatch` size/offset checks in `abi/rad_abi_layout_rows.h`, `tests/abi_layout_table.h`, `tests/abi_layout_test.cpp` and `core/runtime/ctx.cpp` agree on 568 bytes and `ckpt_next` at 560.
4. Conflict-marker scan over C/C++/HIP/INC files: none. Static brace/paren balance delta compared with `main` and `ds41-gh/main` baselines for the edited shared headers/tests: same pre-existing raw-string/comment imbalance, no new imbalance introduced.
5. Python audits confirmed DS41 row names, plugin declarations, schema `kRadSo_80` live operand, 15-argument gated-quant/swiglu launches, and DS41 `rad_kernel_chain` row entries are present in the work tree; `r4d_rows.cpp` includes its four DS41 include blocks twice intentionally (two sections, as on main).
6. Reviewed `r4d_gemm_i8a8.hip` pack dispatch (`N % 128 == 0`, narrow/wide NT guards), KW8 `ngrp >= 8` loop coverage, and `r4d_fused_quant.hip` g32/live restrictions by source inspection.
7. `tests/mm_test.cpp` needed no change: main already contains the #1367 fix and its `deepseek41_refuses_image_exceeding_merged_row_capacity` test.

### Verification limits and pending gates

- No local full C++ compile or GPU run was performed on this macOS checkout. Pending parent verification on Unraid: ABI 52 build, CTest (including the new DS41 u1 trellis, encoding-class, small-device prefetch and existing ABI/layout tests), strict Stage 2 `radisa` over the 19 `.hip` files above, and `chain_scalar_audit`.
- Live runtime checks for the new DS41 kernel paths (`u1` trellis, mHC PCN HQ, coded four-rank all-reduce, GLM live cap, encoded-media cache/follower skip) need the Unraid RDNA4 hardware run; source audits alone do not prove device behavior.
- Stage 2B's `--draft-confidence` engine path now has Stage 2A's `dspark_head_x` buffer declaration and `RADIANCE_DS41_CONF_HEAD` wiring in `arch/deepseek41/deepseek41.cpp`; end-to-end confidence runtime behavior remains to be exercised after the Unraid build.

## PR disposition

Branch `feat/ds41-tp4-kernels-arch` is committed and pushed to `origin`; `finish_job` opens PR #10 against `main` (Stage 2A). The branch is not merged, installed or activated. Parent reviews the diff, runs the Unraid ABI 52 build, CTest, strict Stage 2 `radisa` and `chain_scalar_audit`, then merges and cleans up. `upstream` and read-only remotes were not touched.

## Open questions

- Pending parent Unraid build/CTest/`radisa`/`chain_scalar_audit` results; any compiler or strict-disassembly finding in the 19 `.hip` files needs a follow-up commit on this branch before merge.
- `ckpt_next` stays zero until a scheduler-scoped change populates it from `core/sched/batch.cpp`. With 0, `ced_skip_after_layer` treats the checkpoint distance as unknown and stands down, so `RADIANCE_DS41_CED_SKIP` is wired here but will not skip prompt layers until the scheduler pass supplies real distances.
- Live TP4 performance and correctness on RDNA4 hardware remain unmeasured here; the upstream DS41 figures are reference measurements, not local Stage 2A results.
