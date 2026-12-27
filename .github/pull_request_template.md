# Pull Request Checklist (`Pearcenator/RadianceTP4-Lab`)

> Target hardware: **4x AMD Radeon AI PRO R9700 (`gfx1201`, 128 GiB VRAM, 256 GiB RAM, ROCm 7.2, `210 W` cap, `tp-wire: exact`, `RAD_ABI_VERSION = 53`)**.

## Summary
- What changed and why:
- Supersedes or depends on PR(s):

## Required Pre-PR Gates (fill in actual command outputs)

- [ ] **ABI & hardware invariants:** `RAD_ABI_VERSION = 53` unchanged in `abi/rad_abi.h`; `tp-wire: exact` preserved (`wht6` never enabled); `210 W` power cap preserved on all 4 cards.
- [ ] **Repo gate script:** `./scripts/pr_gate.sh` passed.
- [ ] **Host test suite:** Full `ctest -LE "gpu|oot|parity"` passed (`N/N` passed, `0` failed), plus `python3 tests/chain_scalar_audit.py` (`0` bad chained kernels).
- [ ] **GFX1201 ISA & radmath gate:** `scripts/ci/run_radmath_ci.sh` passed for all modified `.hip` / `.h` files (0 unexpected spills or regressions).

## Required GPU Silicon Gates (mandatory for any `libr4d/`, `libgeneric/`, `core/device/`, or `arch/` change)

- [ ] **Kernel numeric parity (`r4d_selftest`):** Ran `r4d_selftest <libr4d.so> --case <row>` against the reference oracle for **every** modified/added HIP kernel.
  - **No-untested-kernel rule:** If you modify a `.hip` kernel that currently has no `r4d_selftest` case (for example `gdp_chunk` / `gdp_update`), you **must add a numeric parity case to `libr4d/r4d_selftest.cpp` and pass it** before opening the PR.
- [ ] **Live model coherence check (`temperature=0`):** Verified non-gibberish, accurate output (e.g., arithmetic + short code prompt) on **every** affected production model.
- [ ] **BetterBench `26.12.2.2` before/after (`210 W`, `tp-wire: exact`):** Paste weighted decode, `c=4` / `c=8` / `c=16` concurrency, and `64K` cold prefill below (any prefill or decode regression must be explained or fixed before merge).
- [ ] **Quality parity (required for any quant, GEMM, attention, or math change):** Report overall **mean KLD** and **Top-1** measured against the original native unquantized release checkpoint only (never median KLD or quant-to-quant).

## Verification Receipts

```text
# Paste ctest, r4d_selftest, temperature=0 coherence snippet, and BetterBench 26.12.2.2 before/after here
```
