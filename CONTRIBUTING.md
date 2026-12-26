# Contributing to `Pearcenator/RadianceTP4-Lab`

This fork targets **4x AMD Radeon AI PRO R9700 (`gfx1201`, 128 GiB VRAM, 256 GiB RAM, ROCm 7.2)** at a strict **`210 W`** power cap per card, **`tp-wire: exact`**, and **`RAD_ABI_VERSION = 53`** (so out-of-tree plugins such as `opencast.so` stay compatible).

## Mandatory Pre-PR Verification Gates

Every pull request must pass the automated repository checks before review, and any PR touching GPU kernels (`libr4d/`, `libgeneric/`), AQL/device runtime (`core/device/`), or model architectures (`arch/`) must include real-silicon verification receipts.

### 1. Automated Gate Script (CPU / Local)

Run from the repository root before opening a PR:

```sh
./scripts/pr_gate.sh --base origin/main
```

This checks:
1. `RAD_ABI_VERSION == 53` in `abi/rad_abi.h`.
2. YAML, benchmark, highlights, and dashboard consistency (`scripts/check_radiance_yaml.py`, `scripts/record_benchmark.py --check` verifying `docs/benchmarks/history.json`, `docs/highlights.json`, `docs/benchmarks/summary.svg`, `README.md`, and `docs/index.html`, plus no `tp-wire: wht6` in `configs/*.yaml`).
3. **Kernel selftest coverage guard:** Every modified `libr4d/*.hip` file is checked against `libr4d/r4d_selftest.cpp`. If a PR modifies a HIP kernel that lacks a `r4d_selftest` numeric parity case, you must add one and pass it on silicon before submitting.

To enforce the dashboard, README, and highlights sync automatically on every local `git push`, enable the repo hook once:

```sh
git config core.hooksPath .githooks
```

For full CPU + GFX1201 ISA verification (matching upstream `radmath` CI):

```sh
./scripts/ci/run_radmath_ci.sh --stage all --base-ref origin/main
```

### 2. Full Host CTest & Scalar-Cache Audit

```sh
ctest --test-dir build -LE "gpu|oot|parity" -j8 --output-on-failure
```

All host tests and `chain_scalar_audit` (`0` bad chained kernels) must pass.

### 3. Real 4x R9700 Silicon Checks (for kernel / runtime / arch PRs)

1. **`r4d_selftest` numeric parity:** Run `build/bin/r4d_selftest build/radiance_home/kernels/libr4d.so --case <row>` on every modified kernel. Never ship a rewritten default GPU kernel path that has zero `r4d_selftest` coverage.
2. **Live `temperature=0` coherence check:** Boot every affected production model (`hy4.1-flash`, `muse-glimmer-1.5`, `nemochonk-flash`, `deepseek-v4.1-flash`, `qwen-flash-iq4`, `nemochonk-nano`) and confirm coherent, accurate output before running speed benchmarks.
3. **`BetterBench 26.12.2.2` before/after (`210 W`, `tp-wire: exact`):** Report weighted decode, `c=4`/`c=8`, `16K` and `64K` cold prefill, and (for any math/quant change) overall **mean KLD** and **Top-1** (never median KLD).
4. **No silent prefill or multi-queue regressions:** Keep single-queue `gfx1201` defaults (no second compute queue on multi-rank RDNA4 where MES time-slicing stalls decode).

### 4. Rebase & Stack Hygiene

- Branch cleanly from current `main` (check `git log -n 5 main` first).
- If opening a cumulative rollup PR that supersedes earlier open PRs, list the superseded PR numbers clearly in the summary so they can be closed cleanly.
