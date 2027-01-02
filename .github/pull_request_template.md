# Pull Request Checklist (`Pearcenator/RadianceTP4-Lab`)

> Target hardware: **4x AMD Radeon AI PRO R9700 (`gfx1201`, 128 GiB VRAM, 256 GiB RAM, ROCm 10.1.0-full / Clang 24, `210 W` cap / `0 mV` stock voltage, `tp-wire: exact`, `RAD_ABI_VERSION = 54`)**. *(TP1/TP2 is community best-effort.)*

## Summary
- What changed and why (link any related issue or upstream Radiance PR):
- Supersedes or depends on PR(s):

## Target Hardware & Scope
- [ ] TP4 (`4x R9700 gfx1201`)
- [ ] TP2 / TP1 (community best-effort)
- [ ] Host / CPU / Tooling / Docs only

## Required Pre-PR Gates (fill in actual command outputs)

- [ ] **ABI, lossless defaults & hardware invariants:** `RAD_ABI_VERSION = 54` unchanged in `abi/rad_abi.h`; lossless runtime defaults preserved (no silent expert skipping, precision downgrades, relaxed MTP acceptance, or `wht6` wire compression); `tp-wire: exact` on all `TP >= 2`; `210 W / 0 mV` preserved on all 4 cards.
- [ ] **Repo gate script:** `./scripts/pr_gate.sh --base origin/main` passed.
- [ ] **Host test suite:** Full `ctest -L unit -LE gpu` passed (`N/N` passed, `0` failed), plus `python3 tests/chain_scalar_audit.py` (`0` bad chained kernels).
- [ ] **GFX1201 ISA & radmath gate:** `scripts/ci/run_radmath_ci.sh` passed for all modified `.hip` / `.h` files (0 unexpected spills or regressions).

## Required GPU Silicon Gates (mandatory for any `libr4d/`, `libgeneric/`, `core/device/`, or `arch/` change)

- [ ] **Kernel numeric parity (`r4d_selftest`):** Ran `r4d_selftest <libr4d.so> --case <row>` against the reference oracle for **every** modified/added HIP kernel (no weakened gate guards; if no case existed yet, add one to `libr4d/r4d_selftest.cpp` and pass it).
- [ ] **Live model coherence check (`temperature=0`):** Verified non-gibberish, accurate output on **every** affected production model.
- [ ] **BetterBench `26.12.2.2` before/after (`210 W / 0 mV`, `tp-wire: exact`):** Paste weighted decode, `c=4` / `c=8` / `c=16` concurrency, and `64K` cold prefill below (any regression must be explained or fixed before merge).
- [ ] **Quality parity (required for any quant, GEMM, attention, or math change):** Report full-vocabulary `--kld-top 0` overall **mean KLD** (`<= 0.035` hard ceiling) and **Top-1** measured against the original native unquantized release checkpoint only (never median KLD or quant-to-quant).

## Verification Receipts

```text
# Paste ctest, chain_scalar_audit, r4d_selftest, T=0 coherence snippet, and BetterBench 26.12.2.2 before/after here
```
