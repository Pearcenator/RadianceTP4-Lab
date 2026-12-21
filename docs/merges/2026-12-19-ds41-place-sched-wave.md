# Stage 2B DS41 placement, scheduler and Wave A changes are ready for review in PR #7

Branch: feat/ds41-place-sched-wave

PR #7.

## What changed for you

- PR #7 brings the non-absorbed DeepSeek-V4.1 placement, scheduler, VRAM-budget and Wave A optimizations onto Radiance v2.11.0 (ABI 52), including shadow slots, fast expert adaptation, early tiering and the scheduler/engine/config side of `--draft-confidence`.
- Five TP4 presets are generated under `configs/tp4-ds41-*.yaml` with corrected comments: performance figures are marked as upstream `ds41-gh` measurements rather than local Stage 2B results, and the Stage 2A layer-20 prefill skip is clearly marked as not implemented in this tree.
- The PR #7 review follow-up changes comments and documentation only; every preset keeps the same config keys and values as the first branch commit `0fd84c04`.

## What you need to do

1. Parent session: review PR #7 and account for the pending Stage 2A `arch/deepseek41` work.
2. Parent session: after the stages are integrated, run the Unraid ABI 52 build, CTest and the live `:11438` gate before merging.
3. No merge, installation or activation has happened yet.

## Recommendations

- Land Stage 2A before exercising `--draft-confidence` at runtime, because that path needs the `dspark_head_x` buffer declared in `arch/deepseek41`.
- Re-measure the five TP4 presets on target hardware when convenient, so the upstream reference figures can be replaced with local v2.11.0 results.

## Limits and risks

- No full C++ build ran on this branch. The parent compiled and ran four focused native C++20 host cases on commit `0fd84c04` with Apple clang++, and all four passed; that was not a full build.
- Stage 2A's layer-20 prefill skip (`RADIANCE_DS41_CED_SKIP`) is not implemented here, and `--draft-confidence` cannot find `dspark_head_x` at runtime until Stage 2A lands, so neither path was runtime-exercised on this branch.
- The Unraid ABI 52 build, CTest and live `:11438` gate have not run yet. PR #7 is open, not merged.
- The YAML checker exits 0 on all five presets; 192 GiB and 256 GiB still print its advisory `draft-max-lanes`/`draft-coupling` warning.
- Preset performance figures are upstream ds41-gh measurements, not local results on this v2.11.0 Stage 2B branch.

## Where to look

- [PR #7](http://192.168.50.196:3001/pearce/radiance-tp4-lab/pulls/7)
- [Branch record](docs/branches/ds41-place-sched-wave.md)
- [Preset generator](tools/ds41_presets.py)
- [TP4 presets](configs/tp4-ds41-256gib.yaml)
