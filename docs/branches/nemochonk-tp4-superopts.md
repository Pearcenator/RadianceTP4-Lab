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
| `e9714381` | Fused `relu2_clamped_had_quant_i8g` and zero-spill four-rank IQ8R wide-residual junction kernels; extends `r4d_ar_wres.hip`, `r4d_nemochonk_elem_bf16.hip`, `r4d_wres_wrn.h`, ABI schemas, plugin entries, rows/shapes. |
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

## Changed `.hip` files for Stage 2 `radisa`

- `libr4d/r4d_ar_entry.hip` — plugin entry hooks for fused wide-residual ops and chain-aware launches.
- `libr4d/r4d_ar_wres.hip` (new) — two- and four-rank `ar_wres_write_read_rmsnorm` / `_had_quant_i8g` wide-residual junctions with `WrnArgs`/`WrnLds`.
- `libr4d/r4d_ernie_dsa.hip` — TP-split DSA indexer support, `dsa_token_score` tiled prefill forms, and WMMA wave-convergence fix.
- `libr4d/r4d_moe_iqr.hip` — width-split/parity updates.
- `libr4d/r4d_moe_mxfp4.hip` — width-split/parity updates while preserving `v2.11.0` AG32/prefill/compact behavior.
- `libr4d/r4d_nemochonk_elem_bf16.hip` — fused `relu2_clamped_had_quant_i8g` and `wres_write_read_rmsnorm[_had_quant_i8g]` kernels.

Kernel header also added: `libr4d/r4d_wres_wrn.h` (shared row body and `WrnArgs`/`WrnLds` definitions); `libr4d/r4d_ar_wres.hip` includes it. `libr4d/r4d_ar_wres_i8g.hip` and `libr4d/r4d_hc_bf16.hip` were left unchanged.

## Verification

- `python3 -B scripts/check_radiance_yaml.py configs/tp4-nemochonk-*.yaml` — passed.
- `python3 -B -m unittest discover -s tests -p 'test_check_radiance_*.py'` — 76 tests, OK.
- `git diff --check` — clean.
- Conflict-marker scan over `arch/`, `libr4d/`, `libavx/`, `libref/`, `tests/`, `abi/`, `kernelcommon/`, `docs/`, and `configs/` — none.
- `RAD_ABI_VERSION` verified unchanged at 52; no forbidden paths (`libr4d/r4d_hc_bf16.hip`, `arch/deepseek41/`, `core/util/json.h`) modified; no `configs/nemochonk-nano-tp2-128gib.yaml`.
- Early parent Unraid ABI 52 compile feedback: every `.hip` kernel compiled cleanly; the reported `libr4d/r4d_selftest.cpp:33454` struct semicolon is present in this branch (`};` at line 33454).
- Not run here (per constraints): C++ compilation on macOS, local `build/`, Unraid ABI 52 full build, CTest, strict Stage 2 `radisa`, and `chain_scalar_audit`. Those remain parent verification.

## Open questions

- Parent Unraid ABI 52 build, CTest, strict Stage 2 `radisa`, and `chain_scalar_audit` results are pending; rerun after pulling this commit to confirm no remaining compile or runtime failures.
- Confirm the merged `can_overlap()` gating still exercises `v2.11.0`'s TP2 dual-lane overlap path where expected, now that local `op_add` combine is declared for the four-rank fused-junction case.
