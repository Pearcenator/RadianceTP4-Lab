# NemoChonk Layer 2 TP4 superopts (Stage 1B)

## Goal

Port Stage 1B of the NemoChonk TP4 RDNA4 superopts and TP4 presets from read-only
`rnc-gh/main` (`ce35f236`) onto Radiance `v2.11.0` (ABI 52, base `d7dc8575`). Keep the
`v2.11.0` two-rank wide-residual and Stage 1A Flash paths intact, and keep
`RAD_ABI_VERSION` at 52. The four TP4 presets and `docs/NEMOCHONK.md` are positioned as
4x RDNA4 (`gfx1201`) TP4 only; TP1/TP2 are community best-effort only.

Branch: `feat/nemochonk-tp4-superopts`. Target: `main`. Worktree:
`/Users/stephanpearce/GitPearce/.herdr-worktrees/Radiance/ac8bcd7fd44ca78220b1b9c270f1a40c`.

## Ported commits

| Commit | Ported change |
| --- | --- |
| `4618143f` | Fused wide-residual junction `wres_write_read_rmsnorm` (local one-launch write + read + RMSNorm), including `abi/rad_op_schemas.h`, `rad_block_wide_resid.h`, `libavx/avx_wres.cpp`, `libref/ref_wres.cpp`, `r4d_nemochonk_elem_bf16.hip`, `r4d_rows.cpp`, `r4d_shapes.cpp`, and tests. Adapted around `v2.11.0`'s existing `wres_read_had_quant_i8g_dual` and two-rank path. |
| `c7b25946` | Branch all-reduce folded into the wide-residual junction (`ar_wres_write_read_rmsnorm` / `_had_quant_i8g`), adding `libr4d/r4d_ar_wres.hip` and `libr4d/r4d_wres_wrn.h`, `kernelcommon/rad_gpu_fuse.h` chain waits, `r4d_ar_entry.hip` entry points, rows/shapes, and plugin wiring. Kept `v2.11.0`'s two-rank `libr4d/r4d_ar_wres_i8g.hip` and `ar_wres_write_read_had_quant_i8g` path first for Stage 1A parity. |
| `e9714381` | Extends the inherited `v2.11.0` `relu2_clamped_had_quant_i8g` op with its optional `live` operand, and adds the new fused zero-spill four-rank IQ8R wide-residual junction kernels; extends `r4d_ar_wres.hip`, `r4d_nemochonk_elem_bf16.hip`, `r4d_wres_wrn.h`, ABI schemas, plugin entries, rows/shapes. |
| `3bd10a24` | Padding-free 280-byte `WrnArgs` for recorded-pass kernarg comparison (`r4d_ar_wres.hip`, `r4d_nemochonk_elem_bf16.hip`, `r4d_wres_wrn.h`). |
| `8c5acb46` | `dsa_token_score` tiled prefill form at 4, 8 or 16 heads (`libr4d/r4d_ernie_dsa.hip`) and `tests/sdsa_device_test.cpp` coverage. |
| `14e5af03` | Width-split TP4 experts, four-rank IQ8R wide-residual fusion, sharded `fc2` and `eh_proj`, `lane1` overlap, TP-split DSA indexer, and `r4d_selftest.cpp` / `mistrallarge5_test.cpp` coverage. Preserved `v2.11.0`'s `sel_split` / single-pass `sel1_*` top-2048 selection and split-chain guard. |
| `5c0de8d3` | Parity-balanced 512-row width-split for Flash 422B, `WrnLds` barrier fix, and single-queue `gfx1201` defaults; `rad_block_gdp.h`, `rad_block_latent_moe.h`, `rad_block_sdsa.h`, `rad_block_ernie_dsa`/`r4d_ernie_dsa.hip`, `r4d_moe_iqr.hip`, `r4d_moe_mxfp4.hip`, `r4d_nemochonk_elem_bf16.hip`, `r4d_rows.cpp`, `r4d_wres_wrn.h`, and `tests/mistrallarge5_moe_test.cpp`. |
| `1691af3a` | Keep `dsa_token_score_tiled_kernel<8>` WMMA wave-convergent on `gfx12` (`libr4d/r4d_ernie_dsa.hip`). |
| `6f157037` | `docs/NEMOCHONK.md`: TP4 IQ8R-Head serving notes, width-split/lane1 options, and measured results. |
| `ce35f236` | Four TP4 presets under the TP4 namespace and `docs/NEMOCHONK.md` updates: `configs/tp4-nemochonk-nano-allvram.yaml`, `configs/tp4-nemochonk-flash-128gib.yaml`, `configs/tp4-nemochonk-flash-256gib.yaml`, `configs/tp4-nemochonk-flash-1m-8lane-256gib.yaml`. |

## Skipped or absorbed work

- Skipped the `#1421` hunks of `5c0de8d3` (`core/engine.cpp`, `core/engine.h`, `docs/MULTIMODEL.md`, `tests/engine_memory_guard_test.cpp`); those changes are already on `main` via Stage 2B PR #7.
- Skipped `configs/nemochonk-nano-tp2-128gib.yaml` and the old TP2 serving example/benchmark table from `docs/NEMOCHONK.md`; documentation and presets are TP4 (`gfx1201`) only, with TP1/TP2 described as community best-effort only.
- Did not touch `libr4d/r4d_hc_bf16.hip`, `arch/deepseek41/`, `core/util/json.h`, or `RAD_ABI_VERSION` (kept at 52).
- Skipped `rnc-gh/main`'s older non-Layer-2 commits already absorbed by Stage 0/1A/2B or out of scope (`6de746c5`, `ae4c7929`, `19c6e972`, `bfe36227`, `0724e520`, etc.).

## Reconciliation notes

- `r4d_rows.cpp` registers both two-rank and four-rank canonical rows for `ar_wres_write_read_rmsnorm` and `ar_wres_write_read_rmsnorm_had_quant_i8g` (group 128 and 256); the `world_size` parameter selects the matching variant. Four-rank kernels reduce only operand 0, so at most one branch may be partial: `NemoChonkMoe` combines both partial branches locally into `w.out` (`op_add`, `combined_out() == true`, `u2 = 0`) when both routed and shared branches are partial.
- `WideJunction::declare` keeps `v2.11.0`'s legacy two-rank `ar_wres_write_read_had_quant_i8g` path first for exact-wire Stage 1A parity, then uses the fused `wres_write_read_rmsnorm[_had_quant_i8g]` local op when declared; fallback still emits `op_red` (or the writer's two-rank AR) plus the plain `wres_write` and read ops when fusion is unavailable.
- World-4 fallback declares optional `op_wrn_arw` with a row cap and a local `op_red` + `op_wrn` path for non-exact/small messages; world-2 exact-wire full-cap path returns after the fused AR op.
- `arch/common/rad_linear.h` keeps `v2.11.0`'s `GateQuant` fused declarations and adds group-256 support only where `n % group == 0`, avoiding duplicate declarations from the remote merge.
- Prefetch remains opt-in (`weight-prefetch=on`, no calibration output, prefetch op declared); `pos < 2048` bypass lives in `arch/mistrallarge5/rad_block_sdsa.h`; DSA and MoE chain waits use `r4d_chain_wait()`/`r4d_chain_done()`.
- **Inherited op vs new ops:** `relu2_clamped_had_quant_i8g` already exists on `v2.11.0` (schema `kRadSo_relu2c_hi8`); Stage 1B extends it with the optional fifth `live` operand and does not replace its existing group-128/256 behavior. The Stage 1B fused wide-residual junctions and their supporting entries are new additions, while `v2.11.0`'s two-rank `ar_wres_write_read_had_quant_i8g` path stays first and intact.
- **PR #9 review follow-up (`54ff0146` BLOCK):** reconciled the optional `live` operand across HIP, libref, libavx, and shape metadata while keeping the inherited group-128 optimized path and group-256/live paths:
  - HIP `r4d_rad_relu2_clamped_had_quant_i8g` already clamped device rows to `min(rows, max(*live, 0))` for groups 128 and 256; it now also rejects an empty `live` tensor with `RAD_E_SHAPE` after the existing `RAD_E_DTYPE` check.
  - `libref` and `libavx` now read operand 4, validate `RAD_I32` (`RAD_E_DTYPE`) and at least one element (`RAD_E_SHAPE`), clamp active rows to `min(rows, max(*live, 0))`, and process only those rows. Absent `live` (shorter operand list or null tensor) continues to process all rows.
  - `libref/ref_shapes.cpp` now emits the fifth descriptor with `.skip()` so the optional `live` operand is marked absent and the schema operand count matches; `libr4d/r4d_shapes.cpp` already emitted five descriptors with `opd_none()`.
  - Focused tests in `tests/ref_test.cpp` cover M=3, n=512, groups 128 and 256: absent (4-operand and null tensor), live=1 leaving sentinel q/scale/optional-BF16 bytes untouched beyond row 0 while row 0 matches the uncapped result, optional BF16 absent, zero and negative caps leaving every output byte untouched, caps at/past M matching the uncapped result, malformed dtype/empty shape refusals with no writes, and five-descriptor shape metadata.
  - `libavx/avx_check_hand.cpp` adds AVX-vs-libref hand cases with sentinel outputs for live=1 on both groups and refusal cases for f32 dtype and empty shape.

## Changed `.hip` files for Stage 2 `radisa`

- `libr4d/r4d_ar_entry.hip` — plugin entry hooks for fused wide-residual ops and chain-aware launches.
- `libr4d/r4d_ar_wres.hip` (new) — two- and four-rank `ar_wres_write_read_rmsnorm` / `_had_quant_i8g` wide-residual junctions with `WrnArgs`/`WrnLds`.
- `libr4d/r4d_ernie_dsa.hip` — TP-split DSA indexer support, `dsa_token_score` tiled prefill forms, and WMMA wave-convergence fix.
- `libr4d/r4d_moe_iqr.hip` — width-split/parity updates.
- `libr4d/r4d_moe_mxfp4.hip` — width-split/parity updates while preserving `v2.11.0` AG32/prefill/compact behavior.
- `libr4d/r4d_nemochonk_elem_bf16.hip` — fused `relu2_clamped_had_quant_i8g` and `wres_write_read_rmsnorm[_had_quant_i8g]` kernels.

Kernel header also added: `libr4d/r4d_wres_wrn.h` (shared row body and `WrnArgs`/`WrnLds` definitions); `libr4d/r4d_ar_wres.hip` includes it. `libr4d/r4d_ar_wres_i8g.hip` and `libr4d/r4d_hc_bf16.hip` were left unchanged.

## Verification

Local checks for this follow-up head:

- `python3 -B scripts/check_radiance_yaml.py configs/tp4-nemochonk-*.yaml` — passed.
- `python3 -B -m unittest discover -s tests -p 'test_check_radiance_*.py'` — passed.
- `git diff --check` — clean.
- No C++ was compiled or run on macOS and no local `build/` was created, per constraints; the new `tests/ref_test.cpp` and `libavx/avx_check_hand.cpp` cases are not compiled or run here.
- Parent Unraid ABI 52 build report explicitly covers commit `54ff0146` only, not `c4ccad04` or the current head: at `54ff0146`, `libr4d`, `r4d_selftest`, `libavx`, `libref`, and `core` compiled cleanly, and three `arch/mistrallarge5` compile errors were reported (`WideReadout` used before its definition, missing `Shape` in `probe_trunk`, and const `RadBuildCtx*` passed to a non-const parameter). Because `libref`, `libavx`, and HIP changed between `54ff0146` and `c4ccad04`, that build does not validate the live-row changes. The three `mistrallarge5` errors are fixed in this head by moving `WideReadout` above `WideJunction`, passing `const Shape&` into `probe_trunk`, and taking `const RadBuildCtx*` there. No target build has run at `c4ccad04` or the current head.
- The live-row tests in `tests/ref_test.cpp` and `libavx/avx_check_hand.cpp` were added, not run: they have not been compiled or executed here, or by the `54ff0146` build report (which predates them).

Earlier verification on this branch (before the review follow-up):

- Conflict-marker scan over `arch/`, `libr4d/`, `libavx/`, `libref/`, `tests/`, `abi/`, `kernelcommon/`, `docs/`, and `configs/` — none.
- `RAD_ABI_VERSION` verified unchanged at 52; no forbidden paths (`libr4d/r4d_hc_bf16.hip`, `arch/deepseek41/`, `core/util/json.h`) modified; no `configs/nemochonk-nano-tp2-128gib.yaml`.
- Parent Unraid ABI 52 build report for `54ff0146` only: every `.hip` kernel compiled cleanly; the reported `libr4d/r4d_selftest.cpp:33454` struct semicolon is present in this branch (`};` at line 33454). This report predates the `c4ccad04` live-row changes and the current head.

## PR disposition

PR #9 (`http://192.168.50.196:3001/pearce/radiance-tp4-lab/pulls/9`) was reviewed and blocked at `54ff0146` for the `live` operand mismatch. Commits `c4ccad04` (live reconciliation, shape metadata, and added live-row tests) and `28b73c27` (`mistrallarge5` compile fixes) follow up on this branch. No merge and no cleanup performed by the worker; target build, CTest, strict Stage 2 `radisa`, and `chain_scalar_audit` at the latest head remain parent verification.

## Open questions

- Parent Unraid ABI 52 build at the latest head is pending; the `54ff0146` report predates the live-row libref/libavx/HIP changes and does not confirm them. CTest, strict Stage 2 `radisa`, and `chain_scalar_audit` at the latest head are also pending, and the added live-row tests have not been compiled or run.
- Confirm the merged `can_overlap()` gating still exercises `v2.11.0`'s TP2 dual-lane overlap path where expected, now that local `op_add` combine is declared for the four-rank fused-junction case.
