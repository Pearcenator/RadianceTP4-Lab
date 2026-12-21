# tp4-ci-radisa-gate: Stage 0 radisa CI gate port

Branch: `chore/tp4-ci-radisa-gate` (base `main`, Radiance v2.11.0, ABI 52)

## Goal

Port the Stage 2 radisa / radmath CI gate scripts, test fixtures and kernarg-padding helper from `ds41-gh/main` into the lab as Stage 0 of the unified TP4 migration. Nothing here is wired into CMake, Docker, `build.sh` or a GitHub workflow, and `scripts/ci/github-radmath-ci.yml` plus internal `docs/branches/scripts/ds41*` files are deliberately left out.

Files added: `scripts/ci/radisa_pr_report.py`, `scripts/ci/run_radmath_ci.sh` (mode 100755), `tests/radisa_pr_report_test.py`, `tests/data/radisa_pr_report/host_only.gfx1201.s`, `tests/data/radisa_pr_report/one_kernel.gfx1201.s`, `kernelcommon/rad_kernarg_padding.h`, this record.

## Stale assumption audit and edits

`scripts/ci/run_radmath_ci.sh` and `scripts/ci/radisa_pr_report.py` contained no v2.10.1 version checks and no ABI 51 assumptions (`abi/rad_abi.h:23` defines `RAD_ABI_VERSION 52u`). Both files were checked with a case-sensitive grep for `2.10`, `v2.10`, `ABI.*51` and `51`; none remain. Stale non-version references were cleaned:

- `radisa_pr_report.py`: removed the two v2.10.1 comments, the dead `_config_entry_to_prior_spec` helper (mapped retired `configs/*.yaml` ERNIE priors, unreachable because `audit-configs` is a retired no-op), and stale LightGBM SoL / R9700 / `$GITHUB_STEP_SUMMARY` wording from the module docstring and CLI help. Gate logic, JSON schema and `audit-configs` exit-0 stub are unchanged.
- `run_radmath_ci.sh`: replaced the `RadianceErnie55` / `RadianceDeepSeek41` header and usage wording with Radiance, dropped the reference to the non-ported `scripts/ci/github-radmath-ci.yml`, corrected the Python/hip-file help text, dropped the stale LightGBM SoL wording, and removed the nonexistent `r4d_ar2_coded_u4_test` from the Stage 3 ctest regex. The retired `run_stage_1` function remains unreachable because `--stage 1` prints a notice and exits 0; `--stage all` runs Stage 2 and Stage 3 as upstream.
- `kernelcommon/rad_kernarg_padding.h`: all uses are covered by its includes (`<cstddef>`, `<cstdint>`, `<cstring>`, `<limits>`, `<memory>`, `<type_traits>`, `<utility>`). Added the repo-standard `#if defined(__has_builtin)` guard around `__has_builtin(__builtin_vectorelements)`; no other edits. Header guard `RAD_KERNARG_PADDING_H` and namespace `rad_kernarg` do not collide with any v2.11.0 header, and the existing v2.11.0 `__builtin_clear_padding` helpers in `libgeneric/gen_common.h` and `libr4d/r4d_emit.h` are untouched. Header compiles strictly under C++20 (`-Wall -Wextra -Wpedantic -Werror`) with host `clang++` and `g++`, and `clear_padding` zeroes a padded struct's padding bytes in that test. No HIP/ROCm compile was run.

## Checks run

All from the worktree, host only, no `aibuild` use, no remote writes. Tests were run through the harness runner as well as directly.

1. `python3 -B -m unittest -v tests/radisa_pr_report_test.py` (also through `test_run.py --timeout 600 --stall 300`): `Ran 18 tests ... OK`.
2. `bash -n scripts/ci/run_radmath_ci.sh` OK; `python3 -m py_compile scripts/ci/radisa_pr_report.py` OK. `run_radmath_ci.sh` is executable (`chmod +x`, mode 100755).
3. `python3 -B -m unittest discover -s tests -p 'test_check_radiance_*.py'` (also through `test_run.py`): `Ran 76 tests ... OK`, zero regressions.
4. CLI sanity: `radisa_pr_report.py --help`, `radisa_pr_report.py isa-gate --help`, `run_radmath_ci.sh --help`, and `run_radmath_ci.sh --stage 1` all exit 0 and show the cleaned descriptions.
5. Stale-reference grep over both scripts: no `2.10`, `v2.10`, `ABI.*51`, `LightGBM`, `python3.12`, `Ernie55`, `github-radmath` or `GITHUB_STEP_SUMMARY` references remain.

The Stage 2 radisa gate itself was not run: it needs a `radiance-rdna4-isa-suite` checkout plus ROCm `clang++`/`llvm-mc` and HIP sources, none of which are present or requested on this host. Stage 3 CMake/Ninja was not run either; the task only asked for the unit and lab tests above.

## PR disposition

Auto-PR on. `finish_job` pushes `chore/tp4-ci-radisa-gate` to `origin` only and opens one PR to `main` of `pearce/radiance-tp4-lab`. The worker does not merge, tag or clean up; the lab parent reviews, squash-merges and cleans up. The `upstream` and read-only remotes (`rnc-gh`, `ds41-gh`, `ds41-lan`, `rf-lan`) were only read for provenance and were not modified or pushed.

## Provenance

Ported from read-only `ds41-gh/main` at `bf97ffb6e113a1824683b3ad06f1493e32ce9ff7`. The five script/test/fixture files are byte-identical to `rf-lan/pearce/fleet-r2101` at `28b0f9e4628f9e7886555efbeb24d7dd2b0d2ae7`; `kernelcommon/rad_kernarg_padding.h` exists only on `ds41-gh/main` in these refs. SHA-256 as copied:

```
1226c6c6246f639e43abc40702621c55c51376654e2d2b61f4cee689b5ce0ce5  scripts/ci/radisa_pr_report.py
71276aff3d15678dc7d6f31ee57452d28e1fd8538c4038cf84cdbdac584e9fad  scripts/ci/run_radmath_ci.sh
c620e9c56b4f5cbafc9238c6384c7089cd851c34aea8b9ceafb43fac24d42dfd  tests/radisa_pr_report_test.py
4617954832abbbd65ad7e1f9c74ac3f246037fb4b51e84b36ca4a38623b37520  tests/data/radisa_pr_report/host_only.gfx1201.s
d76c1acb9929f283729d08c6f5c07c363ac06f930955a4fb27ee7cb4db9dd8f3  tests/data/radisa_pr_report/one_kernel.gfx1201.s
6fb29ffc471d407ac565dcb47922ac4d676f994bd7ddc0b6ac9f3929dcdc3c95  kernelcommon/rad_kernarg_padding.h
```

After the stale-text cleanup the two edited scripts hash as `2fd4bc3ade115ff164f4cf6f27db211a2b92f47c349c5e45dfa0200eab48d799` (`radisa_pr_report.py`) and `4ac69469949c0c05ac146623919f6fc5d552b625fbe757966410fa8b2c977b38` (`run_radmath_ci.sh`); the edited header hashes as `492e3d2c0e930197d036e25d44d506a0d21d06ad34cc1966649600a49575735b`. Test file and fixtures are unchanged from source.

## Open questions

- `run_stage_1` is left in `run_radmath_ci.sh` as unreachable dead code (Stage 1 is retired); it can be deleted in a later cleanup if `radmath`/R9700 priors stay retired.
- `rad_kernarg_padding.h` is ported standalone; no v2.11.0 caller includes it yet. Wiring `clear_padding` into launchers belongs to later TP4 stages.
- Stage 2 requires an external radiance-rdna4-isa-suite checkout and ROCm tools; the lab CI wiring and workflow file are intentionally deferred.
- `kernelcommon/rad_kernarg_padding.h` relies on Clang binding packs (`__cpp_structured_bindings >= 202411L`) for padded arguments; older toolchains reject padded types at compile time by design and were not tested here.
