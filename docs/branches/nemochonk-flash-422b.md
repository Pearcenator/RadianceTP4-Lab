# NemoChonk Flash 422B (Stage 1A)

## Goal

Port Stage 1A of the NemoChonk Flash 422B architecture, quantization, draft-vocabulary and sidecar int8 draft-head support from read-only remote `rnc-gh/main` (`ce35f236`) onto Radiance `v2.11.0` (ABI 52), keeping every `v2.11.0` feature and ABI signature intact. Stage 1B TP4 superopts and YAML configs are out of scope.

Base: `8fae5903` (merged `v2.11.0` plus Stage 0 PR #6). Branch: `feat/nemochonk-flash-422b`. Reconciled with `origin/main` `cfaa2786` (PR #7) in merge commit `f9210bd8`. PR #8.

## Ported commits

| Commit | Ported change |
| --- | --- |
| `5c759de5` | Optional `gdp.decay.lower_bound` clamp on step-0 log-decay. Schema parameter, builder/model options, AVX/reference validation and HIP/R4D clamp at every step-0 decay site; `tests/gdp_device_test.cpp` lower-bound cases. |
| `19c6e972` | Flash logit-space router bias: `sigmoid_logit` score mode for `router_scored_topk`, selected by `moe.router_bias_space = "logit"`. Schema, `NemoChonkMoe` config/declare, `mistrallarge5.cpp`, and AVX/ref/R4D DS41 router kernels; `avx_cases.cpp` case coverage. |
| `ae4c7929` | Parameterized SDSA geometry (`idx_heads`) and sequential Flash MTP wiring, with `v2.11.0` MTP q2 head paths preserved (see reconciliations). |
| `6de746c5` | IQ3R-S experts, TP4 per-linear g8 probing, MXFP4 EXPCALIB, and Flash tests. `rad_block_moe_q.h`, `rad_block_gdp.h`, `rad_block_latent_moe.h`, `mistrallarge5.cpp`, recipes, `r4d_selftest.cpp`, `mistrallarge5_sdsa_test.cpp`, `mistrallarge5_test.cpp`, `ref_test.cpp`, `gdp_device_test.cpp`. |
| `bfe36227` | Skip per-expert down-projection Gram scratch above 4 GiB unless `RADIANCE_CALIB_EXPERTS=1`. |
| `0724e520` | MTP block linear entries for the three NemoChonk Flash/TP4 recipes. |
| `3b3dc966` | `rad_weight_row_order` selection: a whole-row view declared with fewer rows is packed from the rows its order names. Builder declaration, finish validation, format/share bounds, `tests/share_test.cpp`. |
| `9c26b42a` | Optional `ids` table on `row_topk`: column `c` reports `ids[c]` instead of `vocab_off + c`. Draft top-k plumbing, AVX/ref kernels, generic f32/bf16 HIP kernel, generic/r3d/ref shape functions. |
| `ec9bfa04` | `--draft-vocab` shortlist for the MTP head plus `scripts/draft_vocab_rank.py`. |
| `a5c12fe2` | Shortlist top-k at one rank, reconciled with local q2 head and optional `ids` table (see reconciliations). |
| `92e845bf` | Draft head from a weight sidecar's int8 copy of `output.weight`; `rad_weight_row_order` selection on multi-plane view, builder sidecar handling, and `tools/rad_sidecar.cpp` `--copy SRC=DST`. |

## `v2.11.0` reconciliations

- Preserved `v2.11.0` `relu2_clamped_had_quant_i8g`, `wres_read_had_quant_i8g_dual`, `r4d_ar_wres_i8g.hip`, `RADIANCE_CALIB_ROWS`, `r4d_rowtopk`, and the `sel_split` single-pass top-2048 path in `r4d_ernie_dsa.hip`; none of the Stage 1B commits (`e9714381`, `14e5af03`, `3bd10a24`, `5c0de8d3`, `1691af3a`) or YAML configs were ported.
- Kept local `Ml5Mtp` q2 draft head. Shortlist (`sl`) forces the q2 allocation path so `dhead.topk.ids` and `sl_ids` exist; shortlist uses f32 `sl_logits` and I32 `sl_ids`, selects `mtp.output.weight` when encoded (falling back to `output.weight`), and `declare_topk` accepts optional `ids` unsharded as well as sharded. Shortlist skips `logit_rerank` when `world > 1` and keeps single-rank rerank; coupling allows `sl_head` without `op_drerank`.
- Local `row_topk` `ids` support is additive: AVX/ref validate ids dtype/stride/numel and report `ids[c]`; generic f32 supports `ids`, generic bf16 rejects it with `RAD_E_UNSUPPORTED`; shape functions leave the fifth operand unconstrained (`opd_none()` / `skip()`).
- MTP calibration: `mtp_calib` is enabled only when `ctx->max_spec == 0`, `ctx->calib_tokens > 0`, and the MTP layer is inside the calibration layer range. Calibration joins run all history rows, skip select ops and routed shortcut norm, register the drafter with `depth=0, mask_token=-1`, and bypass the draft-pass/head body. Wire allocation now forces `eff.x` for trunk wires whenever `m.calib_out_dir` is set, because MXFP4 calibration (`calib_bf16`) reads `w.eff.x` even when the shared trunk config's per-layer `calib` is false.
- Flash `mtp.shortcut_moe=false` routes the MTP MoE through `m.act` (no route/probe norm) and shares the trunk MoE wire when probe geometry matches; otherwise the MTP declares its own wire under `m.mtp.nm`.
- Multi-plane int8 draft head uses `decl_view(..., planes=nullptr, row_order)` over the two-plane codes+scale encoding; `logits_gemm`'s int8 layout hook joins codes and per-row group scales and the loader packs only the selected rows in `row_order`.
- `tools/rad_sidecar.cpp` adds `--copy SRC=DST` (validation, copy planning, `n_copies`, output entries).
- Local `data/recipes/nemochonk-nano-iq8r-head.recipe` already carried newer group-128 int8/MTP lines (including `mtp.blk.*.ffn_latent_out.weight` and `ffn_down_shexp.weight`); left unchanged. New recipes are `nemochonk-flash-iq3r-s.recipe`, `nemochonk-flash-tier0-iq8r-mxfp4.recipe`, and `nemochonk-nano-iq8r-head-tp4.recipe`, verified with the recipe checker.
- Added `tests/mistrallarge5_test.cpp` rejected-path block, `tests/mistrallarge5_sdsa_test.cpp`, `tests/gdp_device_test.cpp` lower-bound cases, `tests/ref_test.cpp` cases, and `tests/share_test.cpp` row-order bound update.

## Regression fixes after review

- Parent host run at `60008d49` failed 104 assertions across 10 test names in `mistrallarge5_test.cpp` and 43 assertions in `mistrallarge5_moe_test.cpp`. The first failure was `moe_gemm_q` operand 0 out of range at `tests/mistrallarge5_test.cpp:252`; calibration also read `eff` before it was written.
- `arch/common/rad_block_moe_q.h`: the port had changed the normal `op_gu` and `op_dn` issue guards from `act_bf16()` to `calib_bf16()`, so MXFP4 took bf16 issue branches against declared quantized operands. Both guards were restored to `act_bf16()`; `calib_bf16()` remains only on the calibration Gram taps. The main `MoeQ::declare` `gq_exp.declare` now requests its bf16 output plane when `c.calib && calib_bf16()`, so the MXFP4 calibration taps have a written `eff.x` (the wire already allocates `eff.x` when calibration can run).
- `arch/mistrallarge5/rad_block_ml5_mtp.h` and `arch/mistrallarge5/mistrallarge5.cpp`: sequential Flash MTP (`mtp.shortcut_moe=false`) now computes the residual on all T rows, gathers the proposal rows of `r1` once and copies them back (`op_sel_r`, `op_back_r`), matching remote semantics and the expected two `gather_rows` (hidden plus r1). The fused TP2 SDSA AR reduction and multi-sequence history pruning stay gated to `shortcut_moe=true`, preserving the local Nano paths unchanged.
- Fixed trailing whitespace at `arch/mistrallarge5/mistrallarge5.cpp:223`.
- Merged `origin/main` (`cfaa2786`, PR #7) with no force. Git auto-merged `core/rad_core.h`; no conflicts remained.

## Verification

- Host suites with the parent's Apple clang++ command and `test_run.py` after the fixes and after merging `origin/main`: `mistrallarge5` 28,351 checks over 18 cases (1 skipped), `mistrallarge5_sdsa` 158 checks over 6 cases, `mistrallarge5_moe` 433 checks over 9 cases; all passing. Skipped case: `mistrallarge5_declares_on_librefs_vocabulary` (`libref.so` under `$RADIANCE_HOME/kernels` is absent).
- `python3 -B scripts/check_radiance_recipe.py data/recipes/nemochonk-*.recipe` — passed.
- `python3 -B -m unittest discover -s tests -p 'test_check_radiance_*.py'` — 76 tests, OK.
- `git diff --check` — clean. `core/util/json.h` and `core/util/rowpool.cpp` were not touched or committed.
- Not run: full Unraid ABI 52 build, CTest, strict radisa and the `:11438` gate, and no GPU or live checks. Those remain parent verification; a radisa `--base-ref` PASS alone is not compile proof (a zero-kernel audit can pass when both revisions fail to compile).

## Changed `.hip` files for Stage 2 radisa

- `libgeneric/gen_rowtopk_bf16.hip` — optional `ids` handling in `row_topk` (generic f32 accepts; bf16 rejects).
- `libr4d/r4d_ds41_elem.hip` — `sigmoid_logit` router ranking mode.
- `libr4d/r4d_ds41_elem.inc` — kernel registration rows updated for the router score mode.
- `libr4d/r4d_gdp.hip` — optional `gdp.decay.lower_bound` clamp on step-0 log-decay.

## Open questions

- Unraid ABI 52 build, CTest, strict radisa and `:11438` gate results are pending parent verification; calibration (`--calib-dir` + EXPCALIB) at TP4 remains TP1-calibrated (MoeQ refuses calibration when experts are split across ranks), as in the remote code.
- The `row_topk` unsharded `ids` path is a local extension over remote `9c26b42a`; its generic f32 kernel path has not yet run on GPU.
