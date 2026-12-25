# The Pearce Model Optimization Runbook

End-to-end playbook for onboarding, quantizing, accelerating, verifying, and releasing frontier open-weight models on **4× AMD Radeon AI PRO R9700 (128 GiB VRAM, `gfx1201`, ROCm 7.2, 210 W / -70 mV, 256 GiB host RAM)** with Radiance.

> Status: Updated Dec 22, 2026 (10:48 p.m. CST) with empirical `v2.12.1` lessons from Qwen 4 35B OpenCast, Muse Glimmer 1.5 (`IQ8R` vs `dyn8-i8` vs KTQ Rev 2.1 `h750-iq8r`, `draft_tree`), Mistral 5 Flash 422B (`PrefillStager=OFF`, HF release), and DeepSeek V4.1 V2 Engram A/B.

---

## 1. Hardware & Safety Guardrails (Never Skip)
- **GPU clocks & power:** Lock **210 W / -70 mV** and stock **1258/1259 MHz** MCLK on all 4 cards. Pass `--ulimit memlock=-1` on every GPU container.
- **All-reduce wire:** Keep **`tp-wire: exact`** on TP4 (`--tp-wire wht6` uses lossy tiered-int8 and disables exact-only fused `ar_pcn_a` / `ar_pcn_f` / `split_index` kernels).
- **Build host & NVMe hygiene:** Compile C++/HIP only on `aibuild` (`root@192.168.50.207`). Sync from macOS with `COPYFILE_DISABLE=1 tar --no-xattrs` (`--unlink-first` when writing into hardlinked build trees). Never run recursive `grep -rn` across `/srv/radiance-flash/` (stray reads over hundreds of GiB of `.rad` files triggered NVMe AER timeouts and stalled `aql_copy_link`).
- **VRAM hygiene:** Always drain VRAM below `2 GB` per card between model swaps (check `/sys/class/drm/card*/device/mem_info_vram_used`; `rocm-smi` is not on bare host PATH).
- **Agent harness rule:** Keep Radiance campaign work inside the native Antigravity harness (Helium/Neon subagents); do not spawn microPi branch jobs or Herdr/DeepSeek workers unless explicitly asked.
- **Release safety:** Never push `.github/workflows/*.yml`, never print secrets/tokens, and **never flip a new Hugging Face repo public** without explicit operator approval. Keep `control_vector_ok` local to `RadianceTP4-Lab`. Keep HF model cards concise, factual, and free of AI fluff.

## 2. Phase 0 — Upstream Recon & Baseline
1. Check upstream Radiance release, ABI version, and open PRs (`python3 scripts/sync_upstream_prs.py --write`).
2. Audit model architecture files (`arch/<model>/`), quant support, drafter paths (`MTP`, `DSpark`, `DFlash2`, `--draft-suffix`), vision tower placement, and native weight formats (watch for retired `block fp8` / `MXFP4` layers).
3. Record a clean baseline BetterBench (`v26.12.2.2`, `--passes 5` for iteration, `--passes 20` for release) + prefill sweep (2K–64K) on stock/reference weights using the exact same Radiance build and config knobs.

## 3. Phase 1 — Lossless Structural Pruning & Calibration
1. Apply verified structural pruning (e.g. lossless `< 2^-15` dead-neuron width pruning aligned to `1024` so `can_split_width(w, 4, 512)` stays satisfied) and verify near-zero KLD vs unpruned reference.
2. **Account for the `fwht128` dead-neuron noise sink on `ffn_down_exps` (`w2`):**
   - On unpruned sparse layers (`K = 7168`), `fwht128` distributes trellis quantization error isotropically across all `K` coordinates, so `(K - K_live) / K` of the error lands on dead neurons (`x_dead == 0`) and disappears at inference.
   - Pruning `w2` to `K_live` removes that free noise sink and multiplies output quantization MSE by `K / K_live` (`1.17x–3.50x`, or `-0.11` to `-0.90` effective bits). Compensate by promoting pruned `ffn_down_exps` to **`u4`** (cheap because `K_live` is smaller!).
   - If the pruner sorts surviving neurons by importance/norm, 128-column blocks develop `3.5x–40x+` RMS spread — pair **`tcq_colf=1`** (zero extra bpw) with **`tcq_order=0`** (see critical bug rule in Section 4).
3. Record a permanent reference capture (`kld-record` on 64K multi-domain corpus, `top=64`) on the pruned native reference **before** quantizing, and keep the reference directory permanently.
4. Capture full-rank `EXPCALIB` Hessians (`RADGRAM2`) + row reservoirs (`RADROWS1`).
5. **Integrity gate before converting:** Run a Python script checking every `gram.r*.bin` for `finite`, symmetry, positive-definiteness (Cholesky), and zero unexpected `NaN`/even-diagonal corruption (known `calib` bug on pruned `K=3072/5120` `ffn_down_exps`). Rebuild any corrupt Gram cleanly from finite `rows.*` files before launching `rad-convert`.

## 4. Phase 2 — Mixed-Rate Quantization (`IQR-V4` / Kintsugi)
- **Check exact `libquant` constraints:**
  - `u2` GPU trellis requires **`tcq=15`**; `u3`/`u4` use **`tcq=16`**.
  - **CRITICAL BUG (`libquant/lq_registry.cpp:209`):** **NEVER combine `tcq_order=1` and `tcq_colf=1`.** `tcq_order=1` permutes columns across 128-wide blocks, `gptq_tcq_colf()` computes `scale.col` on the permuted order, and un-permuting leaves `scale.col` scrambled (`+0.0029` mean KLD penalty observed on Mistral Flash!). Always use **`tcq_order=0` with `tcq_colf=1`** (and ship the `|| g.tcq_colf` refusal guard upstream).
- **Two proven allocation strategies:**
  - *Per-expert traffic-weighted (DeepSeek V4.1 V2):* `u3` hot / `u2` mid / `u1` cold tail, `IQ8R` attention/shared/Engram/head, `BF16` vision, **native `MXFP4` drafter**. Cut size from `252 GiB` (`2.08 bpw`) to `236.1 GiB` (`1.83 bpw`) while beating V1 KLD (`0.011615` vs `0.01723`, `94.71%` Top-1).
  - *Lossless-pruned uniform-cohort `u3`/`u4` (Mistral 5 Flash 422B `pearce-165g`):* Avoid `u2` on Mistral Flash (`kintsugi-133g` with 23 `u2` layers hit `0.02596` mean / `0.267` p99 KLD — rejected). Instead keep `u4` exit keystones (`blk.77..86`), `u3` bulk unpruned layers (`blk.9, 33..74`), `u3` pruned `gate_up`, and **`u4` + `tcq_order=0` + `tcq_colf=1` `EXPCALIB` GPTQ on all 11 pruned `ffn_down_exps`**. Landed at **`165.60 GiB`** (`-10.7 GiB` vs stock), **`0.011739` mean KLD / `0.12386` p99 / `96.245%` Top-1 / `3.4187` PPL** (beating Gostar `160.46 GiB` on every metric and beating stock `IQ3R-S` on PPL, decode, and prefill).
- **Hybrid reuse (`rad-convert --reuse`):**
  - Copy unchanged `IQ8R` trunk, vision, embeddings, `lm_head`, drafter, and exact-rule `u3`/`u4` layers byte-for-byte to avoid multi-hour full recooks.
  - `held_same()` wildcards **only `calib=`** — `tcq_rows`, `tcq_gain`, `damp`, `tcq_order`, `tcq_colf`, quantizer, and shape must match strictly.
  - Keep source checkpoint shards on disk when chaining multiple `--reuse` files (`plan_weight()` checks only the first `--reuse` container when shards are missing).
  - After iterating with `--in-place --replace`, always compact the final winner into a clean file via `--reuse ... --reuse-only` and verify `rad-info --unreferenced` reports zero wasted ranges.
- **Hard quality gate (never ship blind — optimize time-to-correct-answer, not raw `tok/s`):**
  - *Gate 1:* 85K-token KLD (`mean`, `median`, `p99`, `p99.9`, `p99.99`, `max`), `PPL`, and `Top-1%` vs the native reference (and head-to-head against competing community quants on the **same** reference!).
  - *Gate 2:* Matched live coding (verified with `pytest`), strict tool-call JSON, math reasoning, obscure API recall, vision, and creative SVG runs at high `max_tokens` (`24K–32K` for Flash, `131072` for DS4.1 true `max`) so thinking models finish their answers. Compare **wall-clock seconds to correct answer** and **thinking-token count** — a `+15%` `tok/s` gain is wiped out if higher KLD causes `+16%` extra thinking.

## 5. Phase 3 — Runtime & Kernel Optimization
- Measure **before** writing HIP kernels (example: static `diag(H)` zero-block permutation on pruned Mistral showed only `0.17%` `w128` skip — saved us from writing dead code).
- **Watch slab-class uniformity:** Making all 11 pruned `w2` layers uniform `u4` on Mistral Flash collapsed mixed `(width, u3)` vs `(width, u4)` slab classes in `core/place/planner.cpp`, lifting VRAM expert residency from `81%` to `85%` without carving out the `1.18 GiB` prefill staging ring and jumping 16K–64K cold prefill by **`+48–50%`** (`3,075` to `4,603 tok/s`).
- Shared TP4 engine wins: `kR4dChainMaxRows`, `u1_pack10`, fused `ar_mhc_pcn_hq_tail`, `swiglu_clamped_had_quant_i8g`, pitched-Y `gemm_i8a8`, 16 MiB weight prefetch, `draft-hybrid: "off"` when using local `--draft-confidence`, and `RADIANCE_ENGRAM_ODIRECT=1` / OS page-cache tuning on RAM-constrained hosts.
- **Future research bookmark:** `DoSA++` (one-query, one-scan sparse attention indexing, no retraining) for 8-head DSA long-context prefill/TTFT on Mistral Flash and DeepSeek V4.1.
- Test every kernel change with bit-exact parity tests, thermal-matched A/B, and a **Neon (High)** diff audit before merging.

## 6. Phase 4 — Speculative Decoding (Suffix + Native MTP Alignment First, DFlash2 Only If Needed)
1. **15-minute free win first (`draft-suffix: "on"` + native MXFP4 MTP A/B):**
   - Dec 22 live `temp=1.0` community data (`Into The Mild`, NemoChonk-Nano on 2× R9700) showed native `MXFP4` MTP + coupled traversal + **`draft-suffix: "on"`** beat DFlash2 across the board (`71.3%` pos-1 and `94.5%` SuffixDecoding pos 4–5 vs `42–44%` on DFlash2, `129.7` vs `92–102 tok/s`, and `6.29` vs `7.19 KiB/tok` KV).
   - Always test `draft-suffix: "on"` and compare native `MXFP4` MTP vs `u3` MTP (via 90-second `--reuse-only` swap) at the model's real serving temperature (`temp=1.0`) **before** spending Colab hours on DFlash2.
2. **Zero-training alignment second:** Closed-form nullspace-preserving Weight-Space Top-1 Alignment on **MTP-only weights** (on Mistral Flash, `mtp_norm.weight` over `13,003` pairs saturated at `+0.07%` top-1 / `-0.04%` `temp=1.0` accept despite `0.919` cosine stability — skip repacking unless held-out CV clears a meaningful threshold). **Weight-free `q_temp` lever:** `plugin/spechub/spechub.cpp:284` already supports `q_temp` in `mtp_couple_propose`, but `Ml5Mtp` currently leaves it unset (`Q` stays at `T=1.0` even when request `temp < 1.0`). Wiring `q_temp` matches request temperature with zero weight repacking and stays exact under coupled traversal verify.
3. **Conditional Colab DFlash2 (only if aligned MTP + SuffixDecoding still leaves clear `temp=1.0` decode headroom):**
   - `block_size` MUST be a power of two (`8` or `16`).
   - `target_layer_ids` on `mistrallarge5` index **blocks `0..51`** (`s.blocks.size() == 52`), **not** sublayers `0..91`.
   - Keep drafter weights in **`BF16` or `IQ8R`** (`<1.8 GiB`), **never `u2`**.
   - Capture **`100K+`** clean unbroken 8-domain sequences via an env-gated rank-0 tap-dump hook (`m.act.x` / `m.final_hidden`), strict causal windowing.
   - Enforce a hard **step-500 go/no-go gate** against aligned native `MTP + draft-suffix` at `temp=1.0`.

## 7. Phase 5 — Refusal Steering, Verification, Docs, HF Release & Upstream PRs
1. **Refusal probe & local-only `control_vector_ok`:** Wire `control_vector_ok` locally in `arch/mistrallarge5/` (~35–45 LOC, flushing `pending` `WideJunction` after each steered block, indexing by block `1..51`) — keeps Flash ready both for conditional refusal steering (if SSH/admin prompts trigger refusals) and for Code 000's upcoming ML-routed blended NemoChonk CVs.
2. Full host unit suite (`ctest -L unit -LE gpu`) passing 100%.
3. `--passes 20` BetterBench `26.12.2.2` on TP4 (`256 GiB`) and live-verified TP2 (`128 GiB`) preset.
4. Rendered visual sanity checks (GIFs for animated SVGs — Discord renders `.svg` as code).
5. Generate TP1–TP4 presets (`tools/ds41_presets.py` pattern), ingest JSONs via `scripts/record_benchmark.py` (which updates `docs/benchmarks/history.json`, `docs/benchmarks/summary.svg`, and the `README.md` table in one command; verified by `python3 scripts/record_benchmark.py --check`), update `TP4-LAB.md`, and sync the live Codeberg PR table.
6. Push clean, isolated upstream PRs to `StillDeadcode/radiance` (including `libquant/lq_registry.cpp:209` `|| g.tcq_colf` guard).
7. Upload to a **PRIVATE** Hugging Face repo first with a crisp, human-written card; flip public **only** after operator approval.
8. Merge to `origin` (Gitea PR) and push `main` to `github` (`Pearcenator/RadianceTP4-Lab`). Verify `HEAD == origin/main == github/main`.

## 8. Dec 22, 2026 Empirical Lessons (`v2.12.1`, `210 W / -70 mV`, `tp-wire: exact`)
- **Chunk size beats bigger chunks on `all_vram` MoEs:** On Qwen 4 35B OpenCast, `max-num-batched-tokens: 4096` beat `8192` on every metric (`456.0` vs `452.6 tok/s`, `11,399` vs `10,511` 16K PF, `19.57` vs `18.14 GiB` KV). On `expert_tiered` Mistral 5 Flash TP4, `4K` also beat `16K` at `2K–32K` because the `16K` arena took `6.66 GiB/card` from experts. Always drop `prefill-span-pass` / `prefill-span-min` / `prefill-span-first` when `prefill-span: 1`.
- **`RADIANCE_PREFILL_STAGER=0` on VRAM-tight TP2:** Removing the `4.36 GiB` staging ring on Mistral 5 Flash TP2 `192 GiB` expanded KV cache `2.8×` (`2.42 -> 6.78 GiB/card`), kept decode slightly faster (`49.4 -> 49.9 tok/s`), and jumped cold prefill `+30%` to `+66%`.
- **Keep `O_DIRECT` off for Engram unless RAM-starved:** On DeepSeek V4.1 V2, OS page cache hit `120.6 tok/s` / `6,161` 64K PF in a `32 s` boot (vs `212 s` for pinned RAM), while `RADIANCE_ENGRAM_ODIRECT=1` cut cold prefill by `-62%` on TP4 `256 GiB` and `-31%` on TP2 `128 GiB`.
- **KTQ vs `IQ8R` on 4× R9700 (`128 GiB` VRAM):** On Glimmer 1.5 30B, `keptn` KTQ Rev 2.1 `h750-iq8r` (`32.50 GiB`) edged stock `IQ8R` (`35.29 GiB`) by only `0.000145` `wikitext-2` Delta KLD (`+0.14 pp` Top-1), while losing `14.8%` TP4 decode (`230.7` vs `270.8`), `40%` at `c=8` (`int8_verify` auto-off > `5.10 bpw`), and `19.5%` TP2 16K prefill. Reserve KTQ for VRAM-pinched cards; keep stock `IQ8R` on 128 GiB rigs.
- **DFlash2 flags & trees:** `draft-coupling: "on"` + `bf16` KV + `traversal` beat `i8` KV (`+3.8%`), `draft-suffix` (`220.9`), and `draft-verify: block` (`227.1`). Opt-in `RADIANCE_MUSE_DRAFT_TREE=1` (`attn_paged_qrow_tree`) tied TP4 single-stream (`270.0`), lifted TP4 `c=4` **`+42.9%` (`553.2`)**, and lifted TP2 **`+6.9%` (`179.2 tok/s`)**; fusing `muse_attn_paged_gate_tree` regressed single-stream (`265.5` TP4 / `177.6` TP2).
- **`reasoning_effort` for everyday prompts:** On Glimmer 1.5 (`temp=0`, 4 simple tasks), `low` scored `4/4` in `1.91 s` (5× faster than `xhigh` `9.54 s`).
- **Host RAM savings:** `checkpoint-policy: tip-only` cut Qwen 4 pinned host checkpoint RAM from `9.56` to `2.12 GiB` (`-7.44 GiB`).
