# The Pearce Model Optimization Runbook

End-to-end playbook for onboarding, quantizing, accelerating, verifying, and releasing frontier open-weight models on **4× AMD Radeon AI PRO R9700 (128 GiB VRAM, `gfx1201`, ROCm 7.2, 210 W / -70 mV, 256 GiB host RAM)** with Radiance.

> Status: Working draft compiled Dec 21, 2026 while Mistral 5 Flash 422B Phase 2.3 converts. Will be finalized after Mistral Phases 2.3–5 and the post-Mistral production fleet sweep finish.

---

## 1. Hardware & Safety Guardrails (Never Skip)
- **GPU clocks & power:** Lock **210 W / -70 mV** and stock **1258/1259 MHz** MCLK on all 4 cards.
- **All-reduce wire:** Keep **`tp-wire: exact`** on TP4 (`--tp-wire wht6` uses lossy tiered-int8 and disables exact-only fused `ar_pcn_a` / `ar_pcn_f` / `split_index` kernels).
- **Build host:** Compile C++/HIP only on `aibuild` (`root@192.168.50.207`). Sync from macOS with `COPYFILE_DISABLE=1 tar --no-xattrs` (`--unlink-first` when writing into hardlinked build trees).
- **VRAM hygiene:** Always drain VRAM below `2 GB` per card between model swaps.
- **Release safety:** Never push `.github/workflows/*.yml`, never print secrets/tokens, and **never flip a new Hugging Face repo public** without explicit operator approval. Keep `control_vector_ok` local to `RadianceTP4-Lab`.

## 2. Phase 0 — Upstream Recon & Baseline
1. Check upstream Radiance release, ABI version, and open PRs (`python3 scripts/sync_upstream_prs.py --write`).
2. Audit model architecture files (`arch/<model>/`), quant support, drafter paths (`MTP`, `DSpark`, `DFlash2`), vision tower placement, and native weight formats (watch for retired `block fp8` / `MXFP4` layers).
3. Record a clean baseline BetterBench (`v26.12.2.2`, `--passes 5` for iteration, `--passes 20` for release) + prefill sweep (2K–64K) on stock/reference weights.

## 3. Phase 1 — Lossless Structural Pruning & Calibration
1. Apply verified structural pruning (e.g. dead-neuron width pruning aligned to `1024` so `can_split_width(w, 4, 512)` stays satisfied) and verify near-zero KLD vs unpruned reference.
2. Record a permanent reference capture (`kld-record` on 64K multi-domain corpus, `top=64`) on the pruned native reference **before** quantizing.
3. Capture full-rank `EXPCALIB` Hessians (`RADGRAM2`) + row reservoirs (`RADROWS1`).
4. **Integrity gate before converting:** Run a Python script checking every `gram.r*.bin` for `finite`, symmetry, positive-definiteness (Cholesky), and zero unexpected `NaN`/even-diagonal corruption (known `calib` bug on pruned `K=3072/5120` `ffn_down_exps`!). Rebuild any corrupt Gram cleanly from finite `rows.*` files before launching `rad-convert`.

## 4. Phase 2 — Mixed-Rate Quantization (`IQR-V4` / Kintsugi)
- **Check exact `libquant` constraints:** `u2` GPU trellis requires **`tcq=15`**, `u3`/`u4` use **`tcq=16`**.
- **Two proven allocation strategies:**
  - *Per-expert traffic-weighted (DeepSeek V4.1 V2):* `u3` hot / `u2` mid / `u1` cold tail, `IQ8R` attention/shared/Engram/head, `BF16` vision, **native `MXFP4` drafter**. Cut size from `252 GiB` (`2.08 bpw`) to `236.1 GiB` (`1.83 bpw`) while beating V1 KLD (`0.011615` vs `0.01723`, `94.71%` Top-1).
  - *Per-layer Kintsugi (Mistral 5 Flash 422B):* Uniform bit-width per layer for fewer grouped-GEMM launches — `u4` exit keystones, `u3` entry/bottleneck/transition layers, calibrated `u2` middle layers (zero `u1`), native `MXFP4` `mtp.blk.92`.
- **Hybrid reuse (`rad-convert --reuse`):** Copy unchanged `IQ8R` trunk, vision, embeddings, `lm_head`, native `MXFP4` drafter, and exact-rule `u3`/`u4` layers byte-for-byte to cut hours off conversion.
- **Hard quality gate (never ship blind):**
  - *Gate 1:* 85K-token KLD (`mean`, `median`, `p99`, `p99.9`, `max`), `PPL`, and `Top-1%` vs the native reference (and head-to-head against competing community quants on the **same** reference!).
  - *Gate 2:* Matched live coding, strict tool-call JSON, reasoning, obscure API recall, vision, and creative SVG runs (true `max` effort verified in payload, `max_tokens: 131072`).

## 5. Phase 3 — Runtime & Kernel Optimization
- Measure **before** writing HIP kernels (example: static `diag(H)` zero-block permutation on pruned Mistral showed only `0.17%` `w128` skip — saved us from writing dead code!).
- Shared TP4 engine wins: `kR4dChainMaxRows`, `u1_pack10`, fused `ar_mhc_pcn_hq_tail`, `swiglu_clamped_had_quant_i8g`, pitched-Y `gemm_i8a8`, 16 MiB weight prefetch, `draft-hybrid: "off"` when using local `--draft-confidence`, and `RADIANCE_ENGRAM_ODIRECT=1` / OS page-cache tuning on RAM-constrained hosts.
- Test every kernel change with bit-exact parity tests, thermal-matched A/B, and a **Gemini Neon (High)** diff audit before merging.

## 6. Phase 4 — Speculative Decoding (Alignment + DFlash2)
1. **Zero-training win first:** Closed-form nullspace-preserving Weight-Space Top-1 Alignment on the native MTP head + frequency-ranked draft shortlist (`49,152` rows).
2. **DFlash2 lessons (learned from DeepSeek Block-8):**
   - `block_size` MUST be a power of two (`8` or `16`).
   - Keep drafter weights in **`BF16` or `IQ8R`** (`<1.8 GiB`), **never `u2`**.
   - Capture **`100K+`** clean unbroken 8-domain sequences (not ~1K), exact `block_readout` taps, strict causal windowing.
   - Enforce a hard **step-500 go/no-go gate** against native `MTP`.

## 7. Phase 5 — Verification, Docs, HF Release & Upstream PRs
1. Full host unit suite (`ctest -L unit -LE gpu`) passing 100%.
2. `--passes 20` BetterBench `26.12.2.2` on TP4 (and TP2 `128 GiB` if shipping a community preset).
3. Rendered visual sanity checks (GIFs for animated SVGs — Discord renders `.svg` as code!).
4. Generate TP1–TP4 presets (`tools/ds41_presets.py` pattern), ingest JSONs via `scripts/record_benchmark.py`, update `README.md`, `TP4-LAB.md`, `docs/benchmarks/history.json`, `docs/benchmarks/summary.svg`, and sync the live Codeberg PR table.
5. Push clean, isolated upstream PRs to `StillDeadcode/radiance` (and Gostar where relevant).
6. Upload to a **PRIVATE** Hugging Face repo first; flip public **only** after operator approval.
7. Merge to `origin` (Gitea PR) and push `main` to `github` (`Pearcenator/RadianceTP4-Lab`). Verify `HEAD == origin/main == github/main`.
