# Radiance TP4 Lab — Optimization Queue (`docs/OPTIMIZATION_QUEUE.md`)

As of **2026-12-22 4:28 p.m. CST**. Base repo: `Pearcenator/RadianceTP4-Lab` at **`b5ffb266`** (merged upstream **Radiance `v2.12.1`**, `60883f88`, ABI `52`). Hardware: **4× AMD Radeon AI PRO R9700 (`gfx1201`, 128 GiB VRAM, 256 GiB RAM, 210 W / -70 mV, stock 1258/1259 MHz MCLK, `tp-wire: exact`)**.

Spine playbook: [`docs/PEARCE_MODEL_OPTIMIZATION_RUNBOOK.md`](PEARCE_MODEL_OPTIMIZATION_RUNBOOK.md).

---

## Wave 5 — Immediate Post-Mistral Batch
1. ~~**Rebase/merge upstream Radiance `v2.12.1` (`60883f88`):**~~ **DONE** (`b5ffb266`, Gitea PR #37, `211/211` host unit tests green on `/srv/radiance-flash/tp4-main-v2121/build`).
2. ~~**`PrefillStager` ON/OFF & ring-size A/B (TP2 `192 GiB`):**~~ **DONE Dec 22 (`RADIANCE_PREFILL_STAGER=0`):** HUGE win on Mistral Flash TP2 `192 GiB`! Turning off the `4.36 GiB` ring jumped KV cache **`2.8×`** (`2.42 -> 6.78 GiB/card`, lending `6.29 GiB` to experts), decode `49.4 -> 49.9 tok/s`, and cold prefill **`+30%` to `+66%`** (`2K 623->1,032`, `8K 1,190->1,701`, `16K 1,498->1,952`, `32K 1,517->1,975`, `64K 1,504->1,986 tok/s`). Optional follow-up: test `max_num_batched_tokens: 16384` + `tip-only` on TP4.
3. ~~**DeepSeek V4.1 V2 Engram A/B (`ram` / `odirect` / `pagecache`, TP4 `256 GiB` + TP2 `128 GiB`):**~~ **DONE Dec 22 on `v2.12.1` (`--passes 3`):** TP4 `ram` (`212 s` boot) `118.8 tok/s` / `6,465` 64K PF; TP4 `pagecache` (`32 s`) **`120.6 tok/s`** / `6,161` 64K PF; TP4 `odirect` (`32 s`) `114.7 tok/s` / `2,478` 64K PF (`-62%`). TP2 strict `128 GiB` cgroup: `pagecache` (`34 s`) `59.4 tok/s` / **`3,127 / 3,569 / 3,629`** PF vs `odirect` (`32 s`) `59.7 tok/s` / `2,180 / 2,469 / 2,516` PF (`-31%`). Keep `O_DIRECT` off by default.
4. **Restart `radiance-qwen4-prod` onto `v2.12.1` + config sweep:**
   - Verify ABI-52 `opencast.so` loads cleanly against `/srv/radiance-flash/tp4-main-v2121/build`.
   - Sweep `8K` chunk, `48 GiB` host-RAM prefix cache, `checkpoint-policy: tip-only`, `place-shadow-slots`, `--place-turnover-floor`, `RADIANCE_DS41_DEPTH_NOSYNC=1`.
   - Remove Unraid `/tmp/pearcegpt-successor-health.hold` once live health passes.
5. **Optional 5-min `RADIANCE_ML5_MTP_QTEMP` A/B on Mistral 5 Flash (`pearce-165g`):**
   - Wire env-gated `q_temp` into `Ml5Mtp` (`arch/mistrallarge5/rad_block_ml5_mtp.h:481`) and A/B `temp=0.7` acceptance/speed (weight-free).

---

## Longer-Tail Fleet Queue
1. **DeepSeek V4.1 V1 vs V2 true-`max` (`100`, `131072` tokens) Pelican SVG A/B:**
   - Render side-by-side HTML + GIFs and fix mislabeled `winner_animated_max` heading in `build_pelican_gallery.py`.
2. **Shared engine & sampler wins:**
   - `RADIANCE_DS41_U1_PACK10` & `moe_iqr` mid-`T` tuning; opt-in phase-aware *NOWAIT* + soft `</think>` exit ramp; upstream PR `#1552` (CPU-tail MXFP4/IQR-V4); `DoSA++` audit for 8-head DSA prefill.
3. **All-VRAM 27B–35B models (Qwen 4 35B, Gemma 4):**
   - Optional Colab `SoloSpec` LoRA or `DFlash2` + `draft_tree` drafters.
4. **KTQ triage across models (verified Dec 22 from `keptn42/radiance-ktq`):**
   - **Muse Glimmer 1.5 30B — YES (Wave G2 below):** `keptn/muse-glimmer-1.5-30b-ktq` `h709` (`31.33 GiB`) beats stock `IQ8R` (`35.29 GiB`) on `wikitext-2` (`0.000795` vs `0.000943` mean KLD, `0.563` vs `2.993` max, `98.86%` vs `98.75%` Top-1, `7.7899` vs `7.7921` PPL). `radiance-ktq` already targets stock `v2.12.1` (ABI 52).
   - **Mistral 5 Flash 422B — WAIT:** `nemochonk_ktq.so` targets Nano 95B today; wait for Hero's KTQ Nano 95B and Flash 422B numbers before spending hours converting past verified `pearce-165g`.
   - **DeepSeek V4.1 Flash 1214 — SKIP for now:** `deepseek41_ktq` README lists `3.15 bpw` KTQ at `0.0222` KLD (nearly 2× worse than our V2 `1.83 bpw` IQR-V4's `0.011615`) and targets TP8 `_mod4`, not our TP4 256 GiB rig.
   - Skip `NemoSand`.
5. **Final wrap-up:** Before/after BetterBench `26.12.2.2` table across all active `configs/tp4-*.yaml` models and finalize `docs/PEARCE_MODEL_OPTIMIZATION_RUNBOOK.md`.

---

## Muse Glimmer 1.5 30B (`IQ8R` / `dyn8-i8` / `KTQ`) Game Plan

### Snapshot & Resolved Findings
- **Existing container:** `/srv/radiance-flash/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-IQ8R.rad` (~34.04 GiB, Danielkgr RTN `IQ8R` + DFlash2 + BF16 ViT-G/14, TP4 `all_vram`).
- **Root cause of `v2.12.0` "decode dip" (`258.8` -> `225.1 tok/s`):** Commit `c5a4d634` switched `num-speculative-tokens` from `15` to `7` 11 minutes before the run. Step latency improved (`update_p50` `20.0` -> `19.0 ms`, `-5%`) and prefill rose `+2.1%`. `d11` is illegal (`block_size = n_spec + 1` must be a power of two: `d3`, `d7`, `d15` only).
- **Guardrails:** 210 W / -70 mV, stock MCLK, `tp-wire: exact` (no `wht6`), `< 2 GiB`/card VRAM drain, never add `<|eom|>` to `eos_token_id`, keep chat grammar triggers disabled.
- **DFlash2 flag exclusions:**
  - `draft-suffix: "on"` works with linear chain (`d15`/`d7`/`d3`), `draft-coupling: "on"`, `--draft-verify token|traversal`; **blocks** `draft_tree`, `--draft-window adaptive`, `--draft-verify block`.
  - `draft-coupling: "on"` works with `draft-suffix: "on"` and `--draft-depth adaptive`; **blocks** `draft_tree` and hardcodes `dc.q_temp = 0.6` (`rad_block_dflash2.h:1907`).
  - `draft_tree` **blocks** both `draft-coupling` and `draft-suffix`.

### Waves G0–G4
- ~~**Wave G0 — Zero-code re-baseline & config sweep (chain arms):**~~ **DONE Dec 22 on `v2.12.1` (`--passes 5`, `CONFIG_HSA_AMD_P2P=y` verified):** `couple_d15` (`draft-coupling: "on"`, `draft-verify: traversal`, `draft-suffix: "off"`) won at **`263.1 tok/s`** (`+4.7%` vs `base_d15` `251.3`, `p99 21.8 ms`, `TTFT p50 83 ms`); `both_d15` `248.9`; `suffix_d15` `220.9` (`draft-suffix` hurts DFlash2 `d15`). `base_d15` PF: `5,384 / 5,436 / 5,196 tok/s` at 16K/32K/64K. Remaining G0 items: concurrency sweep (`d15`/`d7`/`d3`/adaptive), `kv-cache-dtype: bf16` vs `i8`, `reasoning_strength` sweep.
- **Wave G1 — Small surgical C++/HIP wins:**
  1. Remove unnecessary `(ngrp % 8u) == 0u` guard in `libr4d/r4d_gemm_i8a8.hip:3104` (`op_qgkv_multi` has `ngrp=26` across all 52 layers).
  2. Set `o.repl_layers = true` (drops 10 PCIe collectives/decode step) and A/B `o.prefetch` `12 -> 16 MiB` in `arch/museglimmer/museglimmer.cpp:1026-1041`.
  3. Enable `group=256` in DFlash2 `multi_ok` (`arch/common/rad_block_dflash2.h:726-728`) for `op_ckv_multi` and `op_qkv_multi`.
  4. Lift `MuseJunction` cap `M <= 32` -> `64` (match `kR4dChainMaxRows`), check `op_qgkv_multi` `T <= 16 -> 32`.
  5. Wire configurable `q_temp` for DFlash2 `--draft-coupling` if it wins Wave G0.
- **Wave G2 — Quant, KV & TP topology shootout:** Record one reusable BF16/ref `kld-record` (64K–85K, `top=64`), then compare `Q0` current RTN `IQ8R` (`34.04 GiB`), `Q1` `eniga/muse-glimmer-1.5-30b-dyn8-i8` (GPTQ + BF16 sensitive layers, `+2.25 GiB`, reported KLD `0.00200`), `Q2` **`keptn/muse-glimmer-1.5-30b-ktq` `h709` (`31.33 GiB`, `0.000795` KLD) / `h665` (`30.03 GiB`)** on stock `v2.12.1` + `keptn42/radiance-ktq`, `Q3` `60k41p` `IQ8R`, `Q4` bandwidth probe (`IQ4R` / `ktq-m595`). Also test a `group=128` DFlash2 drafter repack via `--reuse` (unlocks `op_gug` + `gemm_i8_kpar2_kernel`), conditional split `kv_sliding=bf16` + `kv_full=i8`, and **TP4 vs TP2 vs 2× TP2** under `tp-wire: exact`.
- **Wave G3 — Heavier fusions & tree drafting (profile first, `>= 3%` share):** Extend `gemm_i8a8_gated` to `group=256`; specialize full-attention NoPE kernel (`13/52` layers); wire `draft_tree` (`o.tree` / `tree_pays`) vs winning chain combo; optional `NoWait` inside `assistant to=self`. Watchlist: `ReTrace`, `UBTree`/`DDTree`, `SoloSpec`, `fa4-amd`.
- **Wave G4 — Verification, refusal check, presets & docs:** Refusal probe (conditional local-only `control_vector_ok`), `ctest -L unit -LE gpu`, `--passes 20` BetterBench on final TP4/TP2 presets, `pytest`/JSON/vision/SVG checks, `record_benchmark.py`, update `README.md`/`TP4-LAB.md`, isolated upstream PRs, private HF upload first.

### Glimmer Dead Ends
- `d11` depth (non-power-of-two `block_size`), `--tp-wire wht6`, `DoSA++`, **KTQ/TurboQuant trellis *KV cache* (`llama-tq`)** for speed, `i4r`/`q4_1` KV today (refused by `museglimmer.cpp`), `EAGLE-3`/`MTP`/Weight-Space Top-1 Alignment, vision CPU offload, `RADIANCE_HC_QUANT_E4M3`, `--draft-vocab`, re-enabling chat grammar triggers, putting `<|eom|>` in `eos_token_id`.
