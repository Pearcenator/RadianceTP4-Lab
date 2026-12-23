# Radiance TP4 Lab — Continuity (`CONTEXT.md`)

As of **2026-12-22 9:54 p.m. CST**. Repo: `/Users/stephanpearce/GitPearce/Radiance`, branch `main` (upstream **Radiance `v2.12.1`**, `60883f88`, ABI `52`).

## Campaign

- **Mission:** Maintain `Pearcenator/RadianceTP4-Lab` (`4x R9700`, `gfx1201`, `128 GiB` VRAM, `256 GiB` RAM, ROCm `7.2`), finish Mistral 5 Flash `pearce-165g` private HF upload + upstream PR, then execute Wave 5 and the Muse Glimmer 1.5 `IQ8R`/KTQ plan in [`docs/OPTIMIZATION_QUEUE.md`](docs/OPTIMIZATION_QUEUE.md).
- **Done today (Dec 22):**
  - Deleted `nemochonk-flash-422b-pruned-tier0.rad` on `aibuild` (freed `207 GiB`; `579G` free, `kld-pruned-tier0/` kept permanently).
  - Merged Wave 4 docs, benchmarks (`143.8 tok/s` TP4 `--passes 20`, `4,610 tok/s` 16K PF; `49.4 tok/s` TP2 `192 GiB`), `configs/tp2-nemochonk-flash-192gib.yaml`, and updated `configs/tp4-nemochonk-flash-256gib.yaml` (Gitea PR #36, `24e1c06c`, synced to `github`).
  - Merged upstream Radiance **`v2.12.1`** (`60883f88`, ABI `52`, 0 of 20 carried PRs superseded) with Neon audit fixes (`aql.cpp` `loc_forget()`, `engine_bringup.cpp` `TpCardPause` around pinning span, 5 textual conflicts) via Gitea PR #37 (`b5ffb266`, synced to `github`). Verified `211/211` host unit tests passed (0 failed) on `/srv/radiance-flash/tp4-main-v2121/build`.
  - Completed 3 Helium sweeps + Neon synthesis for **Muse Glimmer 1.5 30B `IQ8R`** (including KTQ weight-quant correction: `keptn/muse-glimmer-1.5-30b-ktq` `h709` `31.33 GiB` beats stock `IQ8R` `35.29 GiB` on `wikitext-2` KLD `0.000795` vs `0.000943`) and added Gostar's `PrefillStager` TP4/TP2 A/B to [`docs/OPTIMIZATION_QUEUE.md`](docs/OPTIMIZATION_QUEUE.md).
  - **Published Mistral Flash 422B Pruned `IQ3R` GPTQ live on public Hugging Face** (`Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-GPTQ-RAD`, renamed from `IQ3R-Pruned-165G-RAD` with auto-redirect, `private: False`, `177,944,342,528` bytes exact match, cleaned `README.md` live). Old public `NemoChonk-Flash-422B-IQ3R-RAD` left untouched.
  - **Completed Wave G0 Glimmer 1.5 `d15` sweep on `v2.12.1` (`--passes 5`):** `couple_d15` (`draft-coupling: "on"`, `traversal`, `draft-suffix: "off"`) won at **`263.1 tok/s`** (`+4.7%` vs `base_d15` `251.3`, `both_d15` `248.9`, `suffix_d15` `220.9`); `base_d15` PF `5,384 / 5,436 / 5,196 tok/s`. Updated `configs/tp4-muse-glimmer-1.5.yaml` and recorded in `history.json`/`summary.svg`.
  - **Completed Wave 5 DS4.1 V2 Engram A/B on TP4 `256 GiB` (`v2.12.1`, `--passes 3`):** `ram` (`212 s` boot) `118.8 tok/s` / `6,465` 64K PF; `disk` page cache (`32 s` boot) **`120.6 tok/s`** / `6,161` 64K PF (95% of RAM, 6.6× faster boot); `odirect` (`32 s` boot) `114.7 tok/s` / `2,478` 64K PF (`-62%` cold prefill).
  - Wired Pushover updates via existing login Keychain entries `pearce-harness-pushover` (scratch helper `notify_pushover.py`).
  - **Completed Wave G0b/G1 Glimmer 1.5 + DS4.1 TP2 `128 GiB` + ML5 TP2 `PrefillStager=OFF` (`v2.12.1`):**
    - Glimmer `bf16` KV (`couple_d15`): **`270.8 tok/s`** (`+3.8%` vs `i8`, `p99 21.6 ms`, `16K PF 5,473`); `d7` wins `c=2/4` (`359.3 / 561.6`), `d3` wins `c=8` (`724.2`). `o.repl_layers=true` **NO-GO** (`-3.0 ms/step`, default kept `false`, opt-in `RADIANCE_DF2_REPL=1`); `KW=8` `ngrp=26` + `g256` DFlash2 multi-ops + `16 MiB` prefetch passed **`r4d_selftest`** 100% (`ngrp=9, 26`) and `211/211` unit tests.
    - DS4.1 V2 TP2 `128 GiB` cgroup: `pagecache` (`34 s`) `59.4 tok/s` / **`3,127 / 3,569 / 3,629`** PF vs `odirect` (`32 s`) `59.7 tok/s` / `2,180 / 2,469 / 2,516` PF (`-31%`). Keep `O_DIRECT` off by default.
    - Mistral Flash TP2 `192 GiB` **`RADIANCE_PREFILL_STAGER=0`**: KV cache **`2.8×`** (`2.42 -> 6.78 GiB/card`), decode `49.4 -> 49.9 tok/s`, cold prefill **`+30%` to `+66%`** (`1,498 -> 1,952` 16K, `1,504 -> 1,986` 64K).
  - **Completed Wave G2 Glimmer 1.5 shootout + cleared all 3 blockers (`v2.12.1`, Dec 22 8:00–8:49 p.m. CST):**
    - **Codeberg PR #1668 opened** (`vick2djax/radiance` via `aibuild` token): `libquant: refuse tcq_order=1 with tcq_colf=1` (`https://codeberg.org/StillDeadcode/radiance/pulls/1668`).
    - **`opencast 4.1.0` rebuilt cleanly against `v2.12.1`** from `/srv/radiance-flash/ocast-v58b-test/RadianceOpenCast` (`ocast_plugin_test` passed; `rad-info --plugins` verified clean load).
    - **HF `.rad` file renamed atomically** (`47bfe682`) to `nemochonk-flash-422b-pruned-iq3r-gptq.rad` inside `Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-GPTQ-RAD` (zero re-upload, `README.md` updated).
    - **ML5 TP4 `16K` chunk prefill check:** `4,544.1 tok/s` at 64K (`+10.1%` vs Gostar's `4,129`); `2K–32K` trailed `4K` preset (`6.66 GiB/card` arena cut experts), so `4K` stays default.
    - **Glimmer 1.5 Wave G2 (`bf16` KV, `d15`, `tp-wire: exact`, `--passes 5`):** Stock `IQ8R` won speed on **TP4** (`270.8` vs `dyn8-i8` `252.1` vs `KTQ h750-iq8r` `230.7 tok/s`) and **TP2** (`167.7` vs `h750-iq8r` `155.3` vs `dyn8-i8` `153.6 tok/s`, `16K PF 3,957` vs `3,186` vs `3,815`). `h750-iq8r` `c=8` TP4 dropped to `408.3` (`int8_verify` auto-off > `5.10 bpw`). `draft-verify: block` **NO-GO** (`227.1 tok/s`). **`RADIANCE_MUSE_DRAFT_TREE=1` jumped `h750-iq8r` TP4 `+6.2%` (`230.7 -> 245.1 tok/s`)**, making `draft_tree` on stock `IQ8R` the top Wave G3 target.
    - **Glimmer 1.5 Wave G3 `draft_tree` (opt-in `RADIANCE_MUSE_DRAFT_TREE=1`, `attn_paged_qrow_tree` via `libr4d_museglimmer.so`):** Wired into stock `arch/museglimmer/museglimmer.cpp` (default off; smoke `17×23=391` exact). **TP4:** `270.0` single (`p99 24.9 ms`, `16K/64K PF 5,301 / 5,152`), `c=1 224.2`, **`c=2 356.5 (+6.9%)`**, **`c=4 553.2 (+42.9%)`**, `c=8 658.2`. **TP2:** **`179.2 tok/s (+6.9%)`** (`16K/64K PF 3,967 / 3,680`, `2× TP2 ≈ 358 tok/s`).
    - **Glimmer 1.5 Wave G0 `reasoning_effort` 4-task smoke (`temp=0`):** `low` **`4/4` in `1.91 s` (5× faster)** vs `medium` `6.05 s`, `high` `9.80 s`, `xhigh` `9.54 s`.
    - **Glimmer 1.5 `muse_attn_paged_gate_tree`:** **NO-GO** (`265.5` TP4 / `177.6` TP2 vs `270.0` / `179.2` with `attn_paged_qrow_tree`); reverted cleanly.
    - **Qwen 4 35B OpenCast `v2.12.1` isolated sweep (`opencast 4.1.0`, `--passes 5`):** `8K/24G` hit `452.6 tok/s` (`+3.2%` vs `v2.12.0` `438.4`); **`4K/24G` won every metric** at **`456.0 tok/s` (`+4.0%`)**, **`19.57 GiB` KV (`+7.9%`)**, and **`11,399` 16K PF (`+8.4%`) / `11,173` 64K PF (`+5.2%`)** (`configs/tp4-qwen4-35b-opencast.yaml` updated). `tip-only` dropped host checkpoint RAM `9.56 -> 2.12 GiB` (`-7.44 GiB`).
- **In flight — Dec 22, 9:54 p.m. CST:**
  - No running jobs on `aibuild`; all 4 GPUs idle. Clean `8f81e6e4` `museglimmer.so` restored in `/srv/radiance-flash/oot-plugins/muse-attn-only`.
  - Next in [`docs/OPTIMIZATION_QUEUE.md`](docs/OPTIMIZATION_QUEUE.md): operator approval to restart `radiance-qwen4-prod` onto `v2.12.1` + `4K` chunk (optionally `48 GiB` prefix cache + `tip-only`) and clear Unraid `/tmp/pearcegpt-successor-health.hold`; Glimmer G3 (`gemm_i8a8_gated` `g256`, NoPE full-attn kernel); DS4.1 Pelican V1 vs V2 max A/B; optional `RADIANCE_ML5_MTP_QTEMP`.
- **Open operator choice:**
  - Whether to redirect or keep the older public `NemoChonk-Flash-422B-IQ3R-RAD` HF repo.
  - Note: `RadianceOpenCast` on `aibuild` (`/srv/radiance-flash/ocast-v58b-test/RadianceOpenCast`) still has uncommitted local chain/opt changes (`M src/exports.cpp`, `M src/opencast_hip.hip`); do not overwrite or pull over it.
- **Guardrails:** 210 W / -70 mV, stock 1258/1259 MHz MCLK, `tp-wire: exact`, `--ulimit memlock=-1`, drain VRAM `< 2 GiB`/card between swaps, native Antigravity harness only, never push `.github/workflows/*.yml`, keep `control_vector_ok` local, never print secrets, never overwrite `tp4-main-v2110`/`tp4-main-v2120`, never `grep -rn` `/srv/radiance-flash/`.
- **GitHub push note:** `osxkeychain` defaults to `vick2djax`; push to `github` using `-c credential.helper= -c credential.helper='!gh auth git-credential'` (active `gh` account is `Pearcenator`).

## Untracked artifacts

- `learnings.md` — pre-existing untracked file; do not stage or delete without operator instruction.
