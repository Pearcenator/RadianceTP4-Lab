# Radiance TP4 Lab — Optimization Queue (`docs/OPTIMIZATION_QUEUE.md`)

As of **2026-12-23 12:45 p.m. CST**. Base repo: `Pearcenator/RadianceTP4-Lab` (upstream **Radiance `v2.13.0`**, `fdf733d9`, ABI `53`; 19 carried PRs after dropping 15 merged upstream, plus upstream **PR `#1646`** merged as PR #56 `bd50f353`). Hardware: **4× AMD Radeon AI PRO R9700 (`gfx1201`, 128 GiB VRAM, 256 GiB RAM, 210 W / -70 mV, stock 1258/1259 MHz MCLK, `tp-wire: exact`, PCIe 4.0 x16 root ports)**.

Spine playbook: [`docs/PEARCE_MODEL_OPTIMIZATION_RUNBOOK.md`](PEARCE_MODEL_OPTIMIZATION_RUNBOOK.md).

---

## Wave 2A/2B/2C & Small-Model Wrap-Ups — **DONE Dec 23 (12:45 p.m. CST)**
- **Quick ops:** `radiance-qwen4-prod` cut over live to `v2.13.0` ABI 53 (`tp4-main-v2130/build` + `build-abi53/opencast.so`, `SMOKE: '391'`, `UNRAID_TO_PROD_HTTP=200`, hold cleared, `prev-v2121` kept); `vm.compact_unevictable_allowed=0` persisted (`/etc/sysctl.d/99-radiance-pin.conf`); `radiance-rebase` skill merged (`harness` PR #743); global Antigravity Pushover milestone rule merged (`harness` PR #744); old HF repo `Pearcenator/NemoChonk-Flash-422B-IQ3R-RAD` marked `[MOVED]`/`DEPRECATED`.
- **Wave 2A (`befcake` DS4.1 diffs) — DROPPED:** `compact-verification` was already merged upstream in `v2.12.0` (`45bdf760`). `adaptive-dspark` (without `dspark-conf.bin`) lost across every level (`108.9` vs `118.9` single-stream `-8.4%`; `c=1 92.9` vs `108.2`, `c=2 142.4` vs `157.4`, `c=4 194.5` vs `204.5`, `c=8 221.1` vs `228.1`). Branch deleted, `aibuild` scratch removed.
- **Wave 2B (`WANAB3` + `rheo`) — NO MISSING PORTABLE KERNELS:** `r4d_rad_logits_gemm_wmma`, `dflash_conv_had_quant_i8g`, `dflash_conv_add_rmsnorm`, and `spechub`'s `rad_mtp_rrs_draw_rheo`/`rad_mtp_trav_walk_tree` are already in tree; `gemm_i8a8_multi_sk` and `dflash_conv_add_rmsnorm_had_quant_i8g` are not in `WANAB3/r9700x2-extreme`; `ar_dflash_conv_add_rmsnorm` is TP2 P2P-only.
- **Wave 2C (upstream `#1646`/`#1650`/`#1682`):**
  - **PR `#1646` (plain-image vision cache):** **MERGED** as PR #56 (`bd50f353`, 4 files `+35/-24`, zero ABI break, `212/212` unit tests).
  - **PR `#1682` (`ced_replay`):** **SKIPPED** — `#1430`'s `ced_compact` (default on) already compacts DS4.1 V2's decoder layers to `2,560` rows while keeping graph replay.
  - **PR `#1650` (Sculpt-E):** **DEFERRED** — breaks ABI 53, not lossless, upstream benchmarks still empty.
- **Small-model wrap-ups:**
  - **Glimmer 1.5 TP4 (`couple_d15`, `bf16` KV, `draft_tree=1`):** JSON check passed at `max_tokens=2048` (`ok=True`, `finish=stop`); 12-prompt sysadmin refusal probe at `max_tokens=4096` scored **`0/12` refusals, `0/12` truncated, `12/12` answered** (no `control_vector_ok` needed).
  - **Glimmer 1.5 TP2 (`draft_tree=1`, `bf16` KV, `couple_d15`, `--passes 20`):** **`164.5 tok/s` weighted**, `p99 35.9 ms`, `TTFT 106 ms`, `16K PF 3,989.8`, `64K PF 3,707.2`, `6.96 GiB/card` KV.
  - **ML5 TP4 `16K` + `prefill-span: 1` + `tip-only` + `prefill-staging: "off"`:** **FAILED BOOT (OOM)** — activation arena jumps from `2.25 GiB` (`4K`) to `7.41 GiB` per card, spilling `4.52 GiB/card` to disk. `4K` preset stays default.
- **Deferred / external:** Wave 5 (`upstream/engram-gather-ahead`, scoped against `v2.13.0`), `RADIANCE_ML5_MTP_QTEMP` (`spechub` schema change needed), Flash 422B KTQ (external wait), optional `v2.13.0` `--passes 20` lock-in sweep on TP4 models.

---

## Upstream `v2.13.0` Rebase (`merge/v2.13.0`, ABI `53`) — **DONE Dec 23 (11:30 a.m. CST)**
Full summary: [`docs/merges/2026-12-23-v2.13.0.md`](merges/2026-12-23-v2.13.0.md).
- Merged `v2.13.0` (`fdf733d9`, 232 files changed) with Neon diff audit; dropped 15 merged/superseded PRs (`docs/carried_prs.json`: `34 -> 19`), kept `#1592`'s 6 TP4 safety guards + `#1515` `router_fuse` guard in `lab_only_stacks`.
- **`212/212` host unit tests passed (`0` failed)**; rebuilt `opencast 4.1.0` against merged ABI `53` headers (`build-abi53/opencast.so`, `ocast_plugin_test` passed, `rad-info --plugins` clean).
- **7-model 5-pass prod speed check (zero regressions, all `SMOKE: '391'`):** Qwen 4 `451.8` (`p99 12.0 ms`, `16K PF 11,355`, `19.57 GiB` KV), Nano `321.4` (`8.6 ms`, `13,452`), QFN `346.1` (`15.1 ms`, `8,513`), Glimmer `263.9` (`21.5 ms`, `5,539`), ERNIE `152.5` (`32.4 ms`, `2,619`), ML5 TP4 `143.4` (`25.7 ms`, `4,558`, `4.04 GiB` KV), DS4.1 V2 `118.9` (`26.7 ms`, `6,517` 16K / `7,444` 64K, `9.51 GiB` KV).
- Staged at `/srv/radiance-flash/tp4-main-v2130/build` awaiting cutover approval; live `radiance-qwen4-prod` intact (`HTTP 200` on `11437`, Unraid hold cleared, `568G` free).
- Created reusable skill `radiance-rebase` (`~/.agents/skills/radiance-rebase`).

---

## Neon Overnight Waves 3 & 4 (Fleet Sweep + `--passes 20` Lock-In) — **DONE Dec 23 (5:17 a.m. CST)**
- **Qwen 4 35B OpenCast (`4K/48G/tip-only`, `moe_iqr`):** `434.9 tok/s` (`--passes 20`, `470.4` 5-pass), `p99 12.0 ms`, `16K PF 11,387`, `64K PF 11,196`. *(Kept existing live `radiance-qwen4-prod` intact; staged build ready in `/srv/radiance-flash/tp4-main-v2121-post/build` for morning approval.)*
- **Mistral Nano 95B (`--passes 5`):** `329.9 tok/s` (`+2.5%`), **`p99 8.6 ms`**, `16K PF 13,422`, `12.74 GiB/card` KV.
- **Qwen 3.8 Flash Next (`4K/n9/tip-only`):** `322.2 tok/s` (`--passes 20`, `343.2` 5-pass), `p99 15.0 ms`, `16K PF 8,512`, `64K PF 8,482`, `10.61 GiB/card` KV. Updated `configs/tp4-qwen38-flash-next.yaml`.
- **Muse Glimmer 1.5 TP4 (`bf16` KV, `#1675`):** Default `couple_d15` **`262.3 tok/s`** (`--passes 20`, `p99 21.6 ms`, `16K PF 5,456`, tool/SVG pass) beats opt-in `RADIANCE_MUSE_DRAFT_TREE=1` (`256.9 tok/s`, `p99 25.2 ms`, `16K PF 5,516`; tree still wins `c=2/4/8`). `FUNC_JSON` truncated in `</think>` at `max_tokens=256`.
- **ERNIE 5.5 Flash (`prefill-staging: "off"`, `--passes 5`):** **`154.2 tok/s` (`+6.9%`)**, **`16K PF 2,598 (+17.4%)`**. Updated `configs/tp4-ernie55-flash.yaml`.
- **Hy4 Flash (`--passes 5`, no CAST vector):** `188.3 tok/s`, `p99 16.4 ms`, `16K PF 5,281`.
- **DeepSeek V4.1 V2 TP4 (`prefill-staging: "off"`, `--passes 20`):** **`121.2 tok/s`**, `p99 26.6 ms`, **`8K PF 5,311`**, **`16K PF 6,467`**, **`32K PF 7,070`**, **`64K PF 7,441.0 (+16.2%)`**, **`9.51 GiB/card` KV (`14.2` full 400K ctx)**.

---

## Neon Overnight Wave 1 (`feat/upstream-wave2-pr-batch`) — **DONE Dec 23 (4:00 a.m. CST)**
Applied `#1641`, `#1643`, `#1644`, `#1645`, `#1649`, `#1657`, `#1680` (+ `vram_budget.cpp` fix so `--prefill-staging off` skips ring reservation!), `#1681`, `gostar@48369e3ea1` (`moe_iqr_kernel` fast-path), and `gostar@5c7c6d138c` (drop unused BF16 `eff.x` on Mistral `expert_a8`). `211/211` unit tests pass.
- **Qwen 4 35B OpenCast TP4:** **`456.0 -> 470.4 tok/s` (`+3.2%`)**, `p99 11.8 ms`, `TTFT 30 ms`, `16K PF 11,381`, `64K PF 11,212`.
- **Muse Glimmer 1.5 TP4 (`couple_d15`):** **`275.6 -> 276.2 tok/s`** (`+5.4` vs `v2.12.1`), `p99 21.5 ms`, `TTFT 82 ms`, `16K PF 5,496`.
- **Muse Glimmer 1.5 TP4 (`draft_tree=1`):** `c=1 230.6`, `c=2 362.9`, `c=4 543.8`, `c=8 647.5`, `16K PF 5,524`, `64K PF 5,204` (`#1657` `gqa16w` applies to TP1/TP2; TP4 uses `gqa8`).
- **Mistral 5 Flash `pearce-165g` TP4 (`prefill-staging: "off"`):** **`145.2 tok/s`**, **`4,580` 16K PF**, **`4,528` 64K PF**, **`4.04 GiB/card` KV** (vs `3.65`). *(Caught & fixed `eff.x` drop triggering `1.15 GiB` ring which tanked PF to `3,008`!)*
- **Mistral 5 Flash `pearce-165g` TP2 `192G` (`prefill-staging: "off"`):** **`50.0 tok/s`**, **`1,976 / 2,006 / 2,002` PF**, **`7.83 GiB/card` KV (`3.2×` stock!)**.
- **DeepSeek V4.1 V2 TP4 (`prefill-staging: "off"`):** `123.4 tok/s` (`124.1` w/ staging on), `TTFT 96 ms`, **`8K PF 5,280 (+23.5%)`**, **`16K PF 6,381 (+6.7%)`**, **`32K PF 7,050 (+16.2%)`**, **`64K PF 7,422.3 (+16.2%)`**, **`9.51 GiB/card` KV (`14.2` full 400K ctx!)**.

---

## Post-`v2.12.1` PR Batch (`feat/post-v2121-pr-batch`) — **DONE Dec 23**
Applied and verified `#1637` (`kDmaBehindMax=2048`, merged upstream), `#1638` (`KVManager::prereclaim`, merged upstream), `#1672` (`r4d_ggml_wmma_moe` live-expert walk), `#1673` (`MADV_NOHUGEPAGE` post-lock), and `#1675` (`gate_had_quant_i8g` on Muse Glimmer). `211/211` unit tests pass (`museglimmer_test` updated for `gate_had_quant_i8g`).
- **Glimmer 1.5 TP4 (`couple_d15`, `bf16` KV, `--passes 5`):** `270.8 -> 275.6 tok/s` (`+1.8%`), `TTFT p50 84 -> 81 ms`, `p99 21.5 ms`, `2K PF +7.1%`, `16K PF 5,519.7`, `64K PF 5,181.4`.
- **Glimmer 1.5 TP4 (`RADIANCE_MUSE_DRAFT_TREE=1` + `#1675`, `--passes 5`):** `270.0 -> 291.5 tok/s` (`+8.0%`), `TTFT p50 86 -> 84 ms`, `16K PF 5,452.5 (+2.9%)`, `64K PF 5,191.1`; `c=1 230.0`, `c=2 358.6`, `c=4 536.1`, `c=8 627.1` (`48/48` ok each).
- **DeepSeek V4.1 V2 TP4 (`ds41-ram`, `--passes 5`):** `118.8 -> 124.0 tok/s` (`+4.4%`), `TTFT p50 100 -> 96 ms`, `8K` PF min `1,561 -> 4,232`, `64K` PF min `5,463 -> 6,386`.
- **Mistral 5 Flash `pearce-165g` TP4 (`--passes 5`):** `139.7 tok/s`, `p99 25.9 ms`, `16K PF 4,522.8`, `64K PF 4,534.5`, zero DMA fallback warnings.
- **Open upstream candidates next:** PR `#1680` (`--prefill-staging off` flag), PR `#1681` (lock ROCr runtime ranges + `vm.compact_unevictable_allowed=0` warning), standalone Engram gather-ahead PR split from `#1430`.

---

## Wave 5 — Immediate Post-Mistral Batch
1. ~~**Rebase/merge upstream Radiance `v2.12.1` (`60883f88`):**~~ **DONE** (`b5ffb266`, Gitea PR #37, `211/211` host unit tests green on `/srv/radiance-flash/tp4-main-v2121/build`).
2. ~~**`PrefillStager` ON/OFF & ring-size A/B (TP2 `192 GiB`):**~~ **DONE Dec 22 (`RADIANCE_PREFILL_STAGER=0`):** HUGE win on Mistral Flash TP2 `192 GiB`! Turning off the `4.36 GiB` ring jumped KV cache **`2.8×`** (`2.42 -> 6.78 GiB/card`, lending `6.29 GiB` to experts), decode `49.4 -> 49.9 tok/s`, and cold prefill **`+30%` to `+66%`** (`2K 623->1,032`, `8K 1,190->1,701`, `16K 1,498->1,952`, `32K 1,517->1,975`, `64K 1,504->1,986 tok/s`). Optional follow-up: test `max_num_batched_tokens: 16384` + `tip-only` on TP4.
3. ~~**DeepSeek V4.1 V2 Engram A/B (`ram` / `odirect` / `pagecache`, TP4 `256 GiB` + TP2 `128 GiB`):**~~ **DONE Dec 22 on `v2.12.1` (`--passes 3`):** TP4 `ram` (`212 s` boot) `118.8 tok/s` / `6,465` 64K PF; TP4 `pagecache` (`32 s`) **`120.6 tok/s`** / `6,161` 64K PF; TP4 `odirect` (`32 s`) `114.7 tok/s` / `2,478` 64K PF (`-62%`). TP2 strict `128 GiB` cgroup: `pagecache` (`34 s`) `59.4 tok/s` / **`3,127 / 3,569 / 3,629`** PF vs `odirect` (`32 s`) `59.7 tok/s` / `2,180 / 2,469 / 2,516` PF (`-31%`). Keep `O_DIRECT` off by default.
4. ~~**Restart `radiance-qwen4-prod` onto `v2.12.1` + config sweep:**~~ **DONE Dec 22 (10:29 p.m. CST):** Live `radiance-qwen4-prod` running `v2.12.1` (`opencast 4.1.0`, `4K` chunk, `48 GiB` prefix cache, `tip-only`, `19.57 GiB` KV, `2.12 GiB` host ckpt RAM, `19.5 s` boot, `SMOKE: '391'`, live `--passes 3`: `431.4 tok/s`, **`p99 11.8 ms`**, PF **`11,410` 16K / `11,179` 64K**). Rollback saved as `radiance-qwen4-prod.prev-v2120`. Unraid reaches `11437` and `/tmp/pearcegpt-successor-health.hold` cleared.
5. **Optional `RADIANCE_ML5_MTP_QTEMP` A/B on Mistral 5 Flash (`pearce-165g`):**
   - Verified Dec 22: `mtp_couple_propose` (`arch/mistrallarge5/rad_block_ml5_mtp.h:481`) has no `q_temp` operand today — deferred (requires `spechub` schema change).

---

## Longer-Tail Fleet Queue
1. ~~**DeepSeek V4.1 V1 vs V2 true-`max` (`100`, `131072` tokens) Pelican SVG A/B:**~~ **DONE Dec 22 (10:59 p.m. CST):** Both finished `stop` with valid animated SVGs (`seed 42`, `temp 1.0`). V1 (`2.08 bpw`): `44,181` tok (`38,766` think / `5,415` ans) in `398.4 s` (`110.9 tok/s`), `14,194 B` / `274` lines / `20` anims. V2 (`1.83 bpw`): `85,415` tok (`78,202` think / `7,213` ans) in `777.8 s` (`109.8 tok/s`), `18,638 B` / `341` lines / `23` anims. `build_pelican_gallery.py` heading already corrected to `High Effort, 75`.
2. **Shared engine & sampler wins:**
   - `RADIANCE_DS41_U1_PACK10` & `moe_iqr` mid-`T` tuning; opt-in phase-aware *NOWAIT* + soft `</think>` exit ramp; upstream PR `#1552` (CPU-tail MXFP4/IQR-V4); `DoSA++` audit for 8-head DSA prefill.
3. **All-VRAM 27B–35B models (Qwen 4 35B, Gemma 4):**
   - Optional Colab `SoloSpec` LoRA or `DFlash2` + `draft_tree` drafters.
4. **KTQ triage across models (verified Dec 22 from `keptn42/radiance-ktq`):**
   - **Muse Glimmer 1.5 30B — YES (Wave G2 below):** `keptn/muse-glimmer-1.5-30b-ktq` Rev 2.1 flagship **`h750-iq8r` (`32.50 GiB`, replaced `h709`)** beats stock `IQ8R` (`35.29 GiB`) on `wikitext-2` (`+0.00080` vs `+0.00094` Delta KLD, `98.89%` Top-1, `7.7893` PPL) and adds selective `a8g128` prefill acceleration (`+36% to +43%` TP2 prefill). `radiance-ktq` (`ktq-2.12.1-r0.7.6`) targets stock `v2.12.1` (ABI 52).
   - **Mistral 5 Flash 422B — WAIT:** `nemochonk_ktq.so` targets Nano 95B today (`keptn/nemochonk-nano-95B-a7b-preview-ktq` updated Dec 22 4:18 p.m. CST: `h406` `53.07 GiB` `+0.00714` wt2 KLD / `860K` KV, `h382` `50.70 GiB` `+0.01008` KLD / `1.06M` KV on TP2; `Hero422` idle since Dec 3). Wait for Flash 422B KTQ numbers before converting past `pearce-165g`.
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
- ~~**Wave G3 — Heavier fusions & tree drafting (profile first, `>= 3%` share):**~~ **DONE Dec 22 (11:34 p.m. CST):**
  - `draft_tree` (`RADIANCE_MUSE_DRAFT_TREE=1`, opt-in default off): **TP4 `270.0` single / `c=2 356.5 (+6.9%)` / `c=4 553.2 (+42.9%)` / `c=8 658.2`; TP2 `179.2 (+6.9%)` (`~358` at 2× TP2)**. Fused `muse_attn_paged_gate_tree`: **NO-GO** (`265.5` TP4 / `177.6` TP2, reverted).
  - **TP4 `profile-ops` (`IQ8R`, `bf16` KV, 88,264 ops, 4 ranks, 541.6 s accounted):** `gemm_nt_q` **`55.86%`**, `ar_rmsnorm_post_had_quant_i8g` **`17.86%`**, `gemm_nt_q_multi` **`8.32%`** (`82.04%` combined). Both deferred candidates fell **under `3%`**: `gated_had_quant_i8g` **`1.61%`** (skip 3-plane `gemm_i8a8_gated` loader) and `attn_paged(full_NoPE)` **`0.62%`** (skip NoPE kernel); `logits_gemm` `2.32%`, `attn_paged(sliding)` `2.19%`, `qkv_norm_rope_kv_store` `1.95%`, `gemm_nt` `1.92%`, `all_reduce` `1.69%`, `had_quant_act_i8g` `1.49%`, `act_mul` `1.29%`. Watchlist: `ReTrace`, `UBTree`/`DDTree`, `SoloSpec`, `fa4-amd`.
- **Wave G4 — Verification, refusal check, presets & docs:** Refusal probe (conditional local-only `control_vector_ok`), `ctest -L unit -LE gpu`, `--passes 20` BetterBench on final TP4/TP2 presets, `pytest`/JSON/vision/SVG checks, `record_benchmark.py`, update `README.md`/`TP4-LAB.md`, isolated upstream PRs, private HF upload first.

### Glimmer Dead Ends
- `d11` depth (non-power-of-two `block_size`), `--tp-wire wht6`, `DoSA++`, **KTQ/TurboQuant trellis *KV cache* (`llama-tq`)** for speed, `i4r`/`q4_1` KV today (refused by `museglimmer.cpp`), `EAGLE-3`/`MTP`/Weight-Space Top-1 Alignment, vision CPU offload, `RADIANCE_HC_QUANT_E4M3`, `--draft-vocab`, re-enabling chat grammar triggers, putting `<|eom|>` in `eos_token_id`.
