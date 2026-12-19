# NemoChonk Flash 422B support is ready for review in PR #8

Branch: feat/nemochonk-flash-422b

PR #8.

## What changed for you

- PR #8 adds the Stage 1A NemoChonk Flash 422B architecture, quantization, draft-vocabulary shortlist and sidecar int8 draft head on top of Radiance v2.11.0 (ABI 52), without changing ABI 52 signatures or removing existing v2.11.0 features.
- It fixes the regressions found in the first review: the MXFP4 expert path takes its quantized branches again, MXFP4 calibration gets the bf16 output plane its Gram taps read, and sequential Flash MTP runs the full-row residual plus one proposal-row gather as intended.
- It merges the updated `origin/main` (PR #7) cleanly, including the overlapping `core/rad_core.h` additions.

## What you need to do

1. Parent session: review PR #8 and its branch record.
2. Parent session: run the Unraid ABI 52 build, CTest, strict radisa and the `:11438` gate before merging.
3. Nothing else; no merge, installation, activation or cleanup has happened.

## Recommendations

- Run the strict radisa comparison only together with a successful compile check and real kernel coverage, because a `--base-ref` pass alone can report zero audited kernels when both revisions fail to compile.
- Run the GPU calibration and MXFP4 paths on target hardware before relying on their performance or calibration output, because this branch only exercised host C++ tests.

## Limits and risks

- Verified on macOS with Apple clang++ host binaries only: the three mistrallarge5 suites passed (28,351 checks over 18 cases with one skipped, 158 checks over 6 cases, and 433 checks over 9 cases), the recipe checker passed, and 76 Python tests passed. This is not a full C++ build.
- The skipped host case `mistrallarge5_declares_on_librefs_vocabulary` needs `libref.so` under `$RADIANCE_HOME/kernels`, which was absent.
- The Unraid ABI 52 build, CTest, strict radisa, live `:11438` gate, GPU kernels and TP4 calibration remain unverified here. TP4 calibration stays TP1-calibrated because `MoeQ` refuses calibration when experts are split across ranks, as in the remote code.
- The local unsharded `row_topk` `ids` path is an extension over the remote commit and its generic f32 GPU kernel has not run on GPU.

## Where to look

- [PR #8](http://192.168.50.196:3001/pearce/radiance-tp4-lab/pulls/8)
- [Branch record](docs/branches/nemochonk-flash-422b.md)
- [Core MoE block](arch/common/rad_block_moe_q.h)
- [Flash MTP block](arch/mistrallarge5/rad_block_ml5_mtp.h)
