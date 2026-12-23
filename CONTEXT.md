# Radiance TP4 Lab — Continuity (`CONTEXT.md`)

As of **2026-12-22 7:28 p.m. CST**. Repo: `/Users/stephanpearce/GitPearce/Radiance`, branch `main` (upstream **Radiance `v2.12.1`**, `60883f88`, ABI `52`).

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
- **In flight — Dec 22, 7:28 p.m. CST:**
  - No running jobs on `aibuild`; all 4 GPUs idle (`57 MiB`/card).
  - Next in [`docs/OPTIMIZATION_QUEUE.md`](docs/OPTIMIZATION_QUEUE.md): Glimmer G0 `reasoning_strength` sweep, Glimmer G2 (`dyn8-i8` vs **`keptn/muse-glimmer-1.5-30b-ktq` `h709` `31.33 GiB`**), ML5 TP4 `16K` chunk + `tip-only` test, rebuild `opencast.so` against `v2.12.1`'s `abi/` fingerprint (`ac67f1455a609478`), restart `radiance-qwen4-prod`, remove Unraid `/tmp/pearcegpt-successor-health.hold`.
- **Blocked / operator-gated:**
  - Create `Pearcenator/radiance` fork on Codeberg and sign in so `a81fd07c` (`Radiance-pr-colf`, `tcq_order=1` + `tcq_colf=1` guard) can be pushed upstream.
  - Locate `RadianceOpenCast` plugin source so `opencast.so` can be rebuilt for `v2.12.1`.
- **Guardrails:** 210 W / -70 mV, stock 1258/1259 MHz MCLK, `tp-wire: exact`, `--ulimit memlock=-1`, drain VRAM `< 2 GiB`/card between swaps, native Antigravity harness only, never push `.github/workflows/*.yml`, keep `control_vector_ok` local, never print secrets, never overwrite `tp4-main-v2110`/`tp4-main-v2120`, never `grep -rn` `/srv/radiance-flash/`.
- **GitHub push note:** `osxkeychain` defaults to `vick2djax`; push to `github` using `-c credential.helper= -c credential.helper='!gh auth git-credential'` (active `gh` account is `Pearcenator`).

## Untracked artifacts

- `learnings.md` — pre-existing untracked file; do not stage or delete without operator instruction.
