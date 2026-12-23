# Radiance TP4 Lab — Optimization Queue (`docs/OPTIMIZATION_QUEUE.md`)

As of **2026-12-22 4:28 p.m. CST**. Base repo: `Pearcenator/RadianceTP4-Lab` at **`b5ffb266`** (merged upstream **Radiance `v2.12.1`**, `60883f88`, ABI `52`). Hardware: **4× AMD Radeon AI PRO R9700 (`gfx1201`, 128 GiB VRAM, 256 GiB RAM, 210 W / -70 mV, stock 1258/1259 MHz MCLK, `tp-wire: exact`)**.

Spine playbook: [`docs/PEARCE_MODEL_OPTIMIZATION_RUNBOOK.md`](PEARCE_MODEL_OPTIMIZATION_RUNBOOK.md).

---

## Wave 5 — Immediate Post-Mistral Batch
1. ~~**Rebase/merge upstream Radiance `v2.12.1` (`60883f88`):**~~ **DONE** (`b5ffb266`, Gitea PR #37, `211/211` host unit tests green on `/srv/radiance-flash/tp4-main-v2121/build`).
2. ~~**`PrefillStager` ON/OFF & ring-size A/B (TP2 `192 GiB`):**~~ **DONE Dec 22 (`RADIANCE_PREFILL_STAGER=0`):** HUGE win on Mistral Flash TP2 `192 GiB`! Turning off the `4.36 GiB` ring jumped KV cache **`2.8×`** (`2.42 -> 6.78 GiB/card`, lending `6.29 GiB` to experts), decode `49.4 -> 49.9 tok/s`, and cold prefill **`+30%` to `+66%`** (`2K 623->1,032`, `8K 1,190->1,701`, `16K 1,498->1,952`, `32K 1,517->1,975`, `64K 1,504->1,986 tok/s`). Optional follow-up: test `max_num_batched_tokens: 16384` + `tip-only` on TP4.
3. ~~**DeepSeek V4.1 V2 Engram A/B (`ram` / `odirect` / `pagecache`, TP4 `256 GiB` + TP2 `128 GiB`):**~~ **DONE Dec 22 on `v2.12.1` (`--passes 3`):** TP4 `ram` (`212 s` boot) `118.8 tok/s` / `6,465` 64K PF; TP4 `pagecache` (`32 s`) **`120.6 tok/s`** / `6,161` 64K PF; TP4 `odirect` (`32 s`) `114.7 tok/s` / `2,478` 64K PF (`-62%`). TP2 strict `128 GiB` cgroup: `pagecache` (`34 s`) `59.4 tok/s` / **`3,127 / 3,569 / 3,629`** PF vs `odirect` (`32 s`) `59.7 tok/s` / `2,180 / 2,469 / 2,516` PF (`-31%`). Keep `O_DIRECT` off by default.
4. **Restart `radiance-qwen4-prod` onto `v2.12.1` + config sweep:**
   - **Isolated sweep DONE Dec 22** (`opencast 4.1.0` on `v2.12.1`, port `18080`): `8K/24G` hit `452.6 tok/s` (`+3.2%` vs `v2.12.0` `438.4`); **`4K/24G` won every metric** at **`456.0 tok/s` (`+4.0%`)**, **`19.57 GiB` KV (`+7.9%`)**, and **`11,399` 16K PF (`+8.4%`) / `11,173` 64K PF (`+5.2%`)** (`configs/tp4-qwen4-35b-opencast.yaml` updated). `tip-only` cut pinned host checkpoint RAM `9.56 -> 2.12 GiB` (`-7.44 GiB`).
   - Pending operator approval: swap stopped `radiance-qwen4-prod` onto `v2.12.1` + `4K` chunk (optionally `48 GiB` prefix cache + `tip-only`) and clear Unraid `/tmp/pearcegpt-successor-health.hold`.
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
   - **Muse Glimmer 1.5 30B — YES (Wave G2 below):** `keptn/muse-glimmer-1.5-30b-ktq` Rev 2.1 flagship **`h750-iq8r` (`32.50 GiB`, replaced `h709`)** beats stock `IQ8R` (`35.29 GiB`) on `wikitext-2` (`+0.00080` vs `+0.00094` Delta KLD, `98.89%` Top-1, `7.7893` PPL) and adds selective `a8g128` prefill acceleration (`+36% to +43%` TP2 prefill). `radiance-ktq` (`ktq-2.12.1-r0.7.6`) targets stock `v2.12.1` (ABI 52).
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
- ~~**Wave G0 — Zero-code re-baseline & config sweep (chain arms, KV, concurrency, reasoning):**~~ **DONE Dec 22 on `v2.12.1` (`--passes 5`, `CONFIG_HSA_AMD_P2P=y` verified):** `couple_d15` (`draft-coupling: "on"`, `traversal`, `draft-suffix: "off"`) won at **`263.1 tok/s`** (`i8` KV) and **`270.8 tok/s`** (`bf16` KV, `+3.8%`, `p99 21.6 ms`, `16K PF 5,473`, new default in `configs/tp4-muse-glimmer-1.5.yaml`). Concurrency (`i8` KV): `d15` wins `c=1` (`228.9`), `d7` wins `c=2/4` (`359.3 / 561.6`), `d3` wins `c=8` (`724.2`). `reasoning_effort` (4-task smoke): `low` **4/4 in `1.91 s` (5× faster)** vs `medium` `6.05 s`, `high` `9.80 s`, `xhigh` `9.54 s`.
- ~~**Wave G1 — Small surgical C++/HIP wins:**~~ **DONE Dec 22 (`57741810`):** Shipped wide `KW=8` (`ngrp=26`) tail fix, `g256` DFlash2 multi-ops, and `16 MiB` prefetch (`r4d_selftest gemm_i8a8_multi_m16` 100% pass incl. `ngrp=9, 26`; `211/211` unit tests pass; `266.3 tok/s`, `16K PF 5,482`). `o.repl_layers=true` **NO-GO** (`246.2 tok/s`, `+3.0 ms/step`), reverted default to `false` (opt-in `RADIANCE_DF2_REPL=1`). Still open if needed: `MuseJunction` `M <= 64`, `op_qgkv_multi` `T <= 32`, configurable `q_temp`.
- ~~**Wave G2 — Quant, KV & TP topology shootout:**~~ **DONE Dec 22 (speed & topology; `kld-record` + optional `60k41p`/`IQ4R`/`g128` repack deferred):** Stock `IQ8R` won speed on both **TP4** (`270.8` vs `dyn8-i8` `252.1` vs `KTQ h750-iq8r` `230.7 tok/s`, `245.1` w/ `RADIANCE_MUSE_DRAFT_TREE=1`) and **TP2** (`167.7` vs `h750-iq8r` `155.3` vs `dyn8-i8` `153.6 tok/s`, `16K PF 3,957` vs `3,186` vs `3,815`). `h750-iq8r` stays the quality reference (`+0.00080` wt2 KLD, `-1.54 GiB`), while `c=8` TP4 dropped to `408.3` (`int8_verify` auto-off > `5.10 bpw`). `draft-verify: block` **NO-GO** (`227.1 tok/s`). `2× TP2` on stock `IQ8R` offers `~335 tok/s` aggregate.
- **Wave G3 — Heavier fusions & tree drafting (profile first, `>= 3%` share):** ~~**`draft_tree` (`RADIANCE_MUSE_DRAFT_TREE=1`)**~~ **DONE Dec 22 on stock `IQ8R`** (`attn_paged_qrow_tree` via `libr4d_museglimmer.so`, opt-in default off): **TP4 `270.0` single / `c=2 356.5 (+6.9%)` / `c=4 553.2 (+42.9%)` / `c=8 658.2`; TP2 `179.2 (+6.9%)` (`~358` at 2× TP2)**. Fused `muse_attn_paged_gate_tree`: **NO-GO** (`265.5` TP4 / `177.6` TP2, reverted). Remaining G3 candidates: `gemm_i8a8_gated` at `group=256`, full-attention NoPE kernel (`13/52` layers), and optional `NoWait` inside `assistant to=self`. Watchlist: `ReTrace`, `UBTree`/`DDTree`, `SoloSpec`, `fa4-amd`.
- **Wave G4 — Verification, refusal check, presets & docs:** Refusal probe (conditional local-only `control_vector_ok`), `ctest -L unit -LE gpu`, `--passes 20` BetterBench on final TP4/TP2 presets, `pytest`/JSON/vision/SVG checks, `record_benchmark.py`, update `README.md`/`TP4-LAB.md`, isolated upstream PRs, private HF upload first.

### Glimmer Dead Ends
- `d11` depth (non-power-of-two `block_size`), `--tp-wire wht6`, `DoSA++`, **KTQ/TurboQuant trellis *KV cache* (`llama-tq`)** for speed, `i4r`/`q4_1` KV today (refused by `museglimmer.cpp`), `EAGLE-3`/`MTP`/Weight-Space Top-1 Alignment, vision CPU offload, `RADIANCE_HC_QUANT_E4M3`, `--draft-vocab`, re-enabling chat grammar triggers, putting `<|eom|>` in `eos_token_id`.
