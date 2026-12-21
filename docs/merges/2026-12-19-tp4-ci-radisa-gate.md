# The lab now has an optional check for compiled GPU instructions

Branch: chore/tp4-ci-radisa-gate

PR #6.

## What changed for you

- The lab has a command-line tool to check compiled GPU instructions and report issues by kernel. No automatic workflow was added.
- A helper clears unused padding bytes in kernel arguments on supported compilers.

## What you need to do

Nothing to install. Do not rely on a passing comparison against a base revision as proof that compilation succeeded.

## Recommendations

Keep compilation failures blocking even when the base revision also fails. Add a regression test for that case and count successful compilations separately from attempted ones.

## Limits and risks

In a disposable copy, I substituted a compiler that always fails for one HIP source. The command failed normally, but with `--base-ref HEAD^1` it returned success and reported zero audited kernels. The comparison treats matching compilation failures as pre-existing findings. The summary also counted the attempted source as compiled.

All 18 report tests and 76 validator tests passed. The shell and Python syntax checks passed. The host padding probe passed with both compiler commands, which both resolve to Apple Clang. The local machine lacks the ROCm toolchain and the expected radisa suite checkout, so this review did not run a real GPU instruction audit or the CMake build.

## Where to look

- [PR #6](http://192.168.50.196:3001/pearce/radiance-tp4-lab/pulls/6)
- [Branch record](../branches/tp4-ci-radisa-gate.md)
- [Comparison logic](../../scripts/ci/radisa_pr_report.py#L763)
- [Command-line driver](../../scripts/ci/run_radmath_ci.sh)
- [Report tests](../../tests/radisa_pr_report_test.py)
- [Padding helper](../../kernelcommon/rad_kernarg_padding.h)
