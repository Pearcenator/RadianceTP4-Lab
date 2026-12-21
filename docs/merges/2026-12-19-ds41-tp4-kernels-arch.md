# Stage 2A ports DS41 TP4 kernels, architecture, vision cache, and router downgrade onto v2.11.0

Branch: feat/ds41-tp4-kernels-arch

PR #10.

## What changed for you

- DeepSeek-V4.1 TP4 architecture speedups, vision cache with TP follower skip, exact F32-to-BF16 router auto-downgrade, `u1` L15 computed-trellis experts, mHC PCN HQ all-reduce, coded 4-rank all-reduce, and narrower coupled sampler exchange are ported onto stock Radiance v2.11.0 (ABI 52) while keeping `r4d_hc_bf16.hip`, Stage 1A/1B NemoChonk paths, and Stage 2B placement/scheduler files intact.
- Review fixes resolved all source-level correctness and schema regressions: `libref/ref_hy4.cpp` and `libavx/avx_hy4.cpp` now validate full output capacity and `live` before narrowing or early-returning (never enlarging short outputs), `abi/rad_op_schemas.h` keeps unrelated GELU ops at 4 operands while splitting the 5 live-aware ops onto `kRadSo_gated_quant_live`, and `libgeneric/gen_shapes.cpp`, `libr3d/r3d_shapes.cpp`, and `kernelcommon/rad_gpu_fuse.h` expose and wire the 5th optional operand.
- Preserved v2.11.0 and Stage 1A features across integration seams: reverted the older 2.10.1 `proposal_wave` path in `plugin/spechub/spechub.hip` so single-row decodes keep v2.11.0's register-only wave32 `propose` and greedy confidence mode, guarded `libgeneric/gen_rowtopk_bf16.hip` `dsp8` with `&& !ids` to preserve shortlist token-ID remapping, bypassed the encoded-media LRU cache in `core/engine_mm.cpp` when `align_dim > 0 || bound_dim > 0`, fixed the multi-`host_async` shared `async_ev_` race and `ahead_worker_` live-pass drain in `core/runtime/{ctx,issue}.{h,cpp}`, unshadowed v2.11.0's `decl_gated_fold_i8` in `arch/common/rad_block_moe_q.h`, fixed `tape_flush` on non-adjacent Engram layers in `arch/deepseek41/deepseek41.cpp`, kept `gemm_i8a8_gated`'s fusion hook `nullptr` in `libr4d/r4d_rows.cpp`, and dropped 6 unreachable `g32` mode-4 instantiations in `libr4d/r4d_fused_quant.hip`.

## What you need to do

1. Run the Unraid ABI 52 Docker build, CTest (including the new sentinel, multi-`host_async`, `u1` trellis, encoding-class, and ABI layout tests), strict Stage 2 `radisa` over the modified `.hip` files, and `chain_scalar_audit.py --check` on the exact updated PR #10 head commit, recording a commit-bound verification receipt.
2. Rebuild core and every kernel plugin together because `RadBatch` grows from 560 to 568 bytes (`ckpt_next` at offset 560) at `RAD_ABI_VERSION` 52, changing the ABI layout fingerprint.
3. Merge PR #10 and clean up the worktree only after those exact-head target checks pass.

## Recommendations

- Keep `ckpt_next` documented as inactive until a scheduler-scoped follow-up populates it in `core/sched/batch.cpp`; normal scheduler runs leave `ckpt_next == 0`, so checkpoint-aware CED skip stands down cleanly.
- Exercise DSpark `dspark_head_x` with Stage 2B `--draft-confidence`, encoded-media cache hit/miss/eviction, and coupled sampler exactness on the target RDNA4 build before activating DS41 presets.

## Limits and risks

- Local verification on macOS covers `git diff --check`, protected-path checks, and Python config/reporter suites only; no C++ or HIP code was compiled or executed on macOS.
- Target Linux/ROCm ABI 52 compilation, CTest, strict Stage 2 `radisa`, `chain_scalar_audit`, and live RDNA4 device parity are pending at the updated head and remain unverified until the Unraid gate passes.
- `RadBatch` grows from 560 to 568 bytes (`ckpt_next` at offset 560), so older ABI 52 plugin `.so` files built against the 560-byte layout will fail the plugin loader's layout fingerprint check until rebuilt together.

## Where to look

- PR #10: http://192.168.50.196:3001/pearce/radiance-tp4-lab/pulls/10
- Branch record with ported commits, reconciliation notes, and modified `.hip` list: `docs/branches/ds41-tp4-kernels-arch.md`
- Key review-fix files: `abi/rad_op_schemas.h`, `libref/ref_hy4.cpp`, `libavx/avx_hy4.cpp`, `kernelcommon/rad_gpu_fuse.h`, `libgeneric/gen_shapes.cpp`, `libgeneric/gen_rowtopk_bf16.hip`, `core/engine_mm.cpp`, `core/runtime/ctx.cpp`, `core/runtime/issue.cpp`, `arch/common/rad_block_moe_q.h`, `arch/deepseek41/deepseek41.cpp`, `libr4d/r4d_fused_quant.hip`, `libr4d/r4d_rows.cpp`
- New regression tests: `tests/ref_test.cpp`, `libavx/avx_check_hand.cpp`, `tests/runtime_test.cpp`
