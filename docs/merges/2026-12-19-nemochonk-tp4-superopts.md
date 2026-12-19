# You now have NemoChonk TP4 RDNA4 superopts, TP4 presets, and a consistent live-row cap across GPU and host quantisers

Branch: feat/nemochonk-tp4-superopts

PR #9.

## What changed for you

- NemoChonk Layer 2 on four RDNA4 (`gfx1201`) ranks now has the width-split experts, fused four-rank wide-residual IQ8R junction, sharded `fc2` and `eh_proj`, `lane1` overlap, and single-queue defaults ported from the unified TP4 branch.
- Four TP4-only presets and a TP4-focused NemoChonk guide are available: nano all-VRAM, Flash 128 GiB, Flash 256 GiB, and Flash 1M 8-lane 256 GiB. TP1/TP2 configurations are not shipped; they remain community best-effort.
- The existing `relu2_clamped_had_quant_i8g` op now takes an optional `live` row cap consistently in HIP, the CPU reference, and the AVX backend, and its shape description exposes all five schema operands so tools can draw it. A present cap leaves rows at or past the cap untouched in the quantised output, scales, and optional BF16 output.
- Malformed `live` operands are refused before any write: a non-i32 tensor with `RAD_E_DTYPE`, and an empty tensor with `RAD_E_SHAPE`.

## What you need to do

1. The parent session reviews the follow-up commit and re-runs the Unraid ABI 52 build, CTest, strict Stage 2 `radisa`, and `chain_scalar_audit` at the new head.
2. Use one of the four `configs/tp4-nemochonk-*.yaml` presets for 4x RDNA4 TP4 serving; nothing is installed or activated by this branch.
3. Parent session merges PR #9 and retires the branch worktree only after those target checks pass.

## Recommendations

- Run the target CTest build at the latest PR head before merging: the live-row changes to libref, libavx, HIP validation, and shape metadata, plus the added tests, have not been compiled or run on the target. The only reported Unraid ABI 52 build is for `54ff0146`, which predates those changes.
- Keep the TP4 presets as the supported NemoChonk layout. If someone wants TP1/TP2, treat it as community best-effort rather than adding a shipped preset without a validated four-rank layout.

## Limits and risks

- Observed locally in this follow-up: YAML validation and the Python config-check unittest suite, plus `git diff --check`. No C++ was compiled or run on macOS, and no local `build/` was created, per the job constraints.
- Observed from the parent's Unraid ABI 52 build report for `54ff0146` only (not `c4ccad04` or the current head): every `.hip` kernel compiled cleanly, and `libr4d`, `r4d_selftest`, `libavx`, `libref`, and `core` compiled cleanly. That report also listed three `mistrallarge5` compile errors (declaration order of `WideReadout`, missing shape argument to `probe_trunk`, and const context mismatch), fixed in `28b73c27`. Because `libref`, `libavx`, and HIP changed after `54ff0146`, that report does not validate the live-row changes.
- The live-row tests in `tests/ref_test.cpp` and `libavx/avx_check_hand.cpp` were added, not run: they have not been compiled or executed locally or by the `54ff0146` build report. Not verified at the current head: Unraid ABI 52 compilation, CTest, strict Stage 2 `radisa`, and `chain_scalar_audit`.
- The `live` cap contract is implemented as `min(rows, max(*live, 0))`, so zero or negative writes no rows and values above the row count process every row. Absent `live` (shorter operand list or null tensor) processes every row. Coverage for this was added in libref and AVX, but those cases have not been compiled or run yet, and target device execution is still to be run by the parent.
- Group-128 HIP launches keep the existing optimized V8 path when `live` is absent; group-128 with `live` and all group-256 launches use the wave-per-group kernel. The `v2.11.0` two-rank wide-residual path and ABI version 52 are unchanged.

## Where to look

- PR #9: http://192.168.50.196:3001/pearce/radiance-tp4-lab/pulls/9
- Branch record with ported commits, reconciliation notes, and verification: `docs/branches/nemochonk-tp4-superopts.md`
- TP4 presets: `configs/tp4-nemochonk-nano-allvram.yaml`, `configs/tp4-nemochonk-flash-128gib.yaml`, `configs/tp4-nemochonk-flash-256gib.yaml`, `configs/tp4-nemochonk-flash-1m-8lane-256gib.yaml`
- NemoChonk TP4 serving notes: `docs/NEMOCHONK.md`
- Focused live-cap tests: `tests/ref_test.cpp` and `libavx/avx_check_hand.cpp`
