# Radiance TP4 Lab — Continuity (`CONTEXT.md`)

As of **2026-12-31 8:55 a.m. CST**. Prior Dec 24–26 state archived in `docs/archive/continuity/2026-12-26-context.md`. Repo: `/Users/stephanpearce/GitPearce/Radiance` on `main` (`60816a21`, synced `HEAD == origin/main == github/main`).

## 1. Campaign

- **Mission:** Maintain `Pearcenator/RadianceTP4-Lab` on `aibuild` (`4x R9700`, `gfx1201`, `128 GB` VRAM, `256 GB` RAM, ROCm `10.1.0-full`, Clang 24 + VOPD patch, strict `210 W` cap, `tp-wire: exact`) and ship high-accuracy TP4 quants (`<= 0.035` exact native-ref mean KLD, `0% u1`) (`file:AGENTS.md`).
- **Measured position (2026-12-31):** Rebased & shipped **Radiance v2.14.0** (`9de96b5f`, `RAD_ABI_VERSION=54u`, `259/259` host `ctest`, `0/5,350` `chain_scalar_audit`, `RadianceOpenCast` rebuilt in `build-abi54`, GHCR `:latest` + `:sha-60816a2` digest `01e5ddf2dffa`). Verified `210 W` BetterBench `26.12.2.2` (`file:docs/highlights.json`): **DeepSeek Compact `2.48 bpw`** `102.6 tok/s` decode (`c=8 147.9`, `64K` prefill `6,719.7`), **Mistral Flash `v2 3.60 bpw`** `c=8 327.9 tok/s` (`+10.1%` vs `297.7`), `0.01142` (`2048`) / `0.01145` (`T=16`) native KLD. Live `aibuild:11437` (`radiance-live`) serving **DeepSeek V4.1 Flagship `3.19 bpw`** (`v2.14.0`, `262K`, `c=8`, `fp8` KV + `PACK_KV=global`, `prefix-cache-mib: 4096`); microPi (`~/.micropi/agent/models.json`) and Pi (`~/.pi/agent/models.json`) updated to `:11437`.
- **Next concrete swing:** Rebase & verify GitHub PR `#54` (`goodman-b` `coded_u4` SGPR-base SADDR fix for KineticPotat's Device-1 crash + `!host` + `ar_restore` kind match) on top of `v2.14.0`, then triage `#51`, `#52`, `#53` (rotated `i6r`/`i4r` SDSA KV).
- **Done-when:** PR `#54` silicon-verified and merged; open PRs `#51`–`#53`, `#49`, `#45`, `#36`, `#33` and Issue `#41` triaged; MB5 runs reviewed & published only upon explicit operator go-ahead.
- **Dated dead ends:**
  - `2026-12-27`: `u1` routed experts on DS41 hit `~0.073` KLD cliff and double thinking tokens (`file:AGENTS.md`).
  - `2026-12-29`: `RADIANCE_MOE_IQR_HTF=1` regressed Mistral Flash `c=8`; kept default `0` (`file:docs/highlights.json`).
  - `2026-12-30`: `RADIANCE_DS41_PACK_KV=global` with `kv-cache-dtype: bf16` returns `RAD_E_UNSUPPORTED` by design (`file:arch/deepseek41/deepseek41.cpp`).
  - `2026-12-31`: Skipped Mistral Flash all-VRAM `2.37 bpw` cook (`operator:2026-12-31`); retired ERNIE 5.5, legacy DS V1/V2, Mistral Flash v1 (`operator:2026-12-31`).
  - `2026-12-31`: `microBenchmark v5` `opt_ts_ast_opt` fails under Node 18 (`microbench-v5-runner:latest` upgraded to Node `22.20.0`).
- **Authorized scope lock & hard holds (do not violate):**
  - **HOLD ON PUBLISHING `microBenchmark v5`:** Keep ALL local & cloud MB5 runs unpublished until operator explicitly approves (`operator:2026-12-31`).
  - **Local MB5 paused:** Do not resume local GPU MB5 runs while working out kinks (`operator:2026-12-31`).
  - **OpenCast OFF** for MB5 and showcase runs (`operator:2026-12-31`); **never mention "pelicans"** in HF cards or public git docs (`file:AGENTS.md`).
  - **Hardware/repo invariants:** Strict `210 W` cap (`210000000` uW), `tp-wire: exact`, `RAD_ABI_VERSION=54`, hard `<= 0.035` native-ref mean KLD ceiling, exact `bpw` HF naming, every-push dashboard/README/highlights sync, mandatory open-PR check (GitHub + Gitea), `--gpus 0,1,2,3 --gpu-workers 4` for GPTQ cooks, `COPYFILE_DISABLE=1 tar` (`file:AGENTS.md`). Do not overwrite `aibuild:/srv/radiance-flash/ocast-v58b-test/RadianceOpenCast` uncommitted edits.

## 2. In flight — 2026-12-31

- **`mb5-cloud-ds41` (detached Docker on `aibuild`, zero GPU):** Ollama Cloud `deepseek-v4.1-flash:1214` (`30` tasks, `temp: 1.0`, `top_p: 0.95`, `reasoning_effort: "max"`, `$0` marginal) at `24/30` (`15/24`, `900.6/3000`, `0` cutoffs) as of `8:53 a.m. CST`. Output: `aibuild:/srv/radiance-flash/ds41-v3/microbench_v5/ollama_ds41_fp8_v5_full30_results.jsonl`. Check via `docker ps` + `wc -l`.
- **Paused local MB5 (`--resume`-ready):** DeepSeek Compact `2.48 bpw` at `7/30` (`338.7` pts, `4/7` ok) saved intact at `aibuild:/srv/radiance-flash/ds41-v3/microbench_v5/ds41_compact_248bpw_v5_results.jsonl`.
- **Completed unpublished MB5 JSONLs (`aibuild:/srv/radiance-flash/ds41-v3/microbench_v5/`):**
  - Local Mistral Flash `v2 3.60 bpw`: `ml5_v2_360bpw_v5_results.jsonl` — `1,254.0 / 3,000` (`70.0%`, Node `22.20` re-graded).
  - OpenRouter native `mistralai/mistral-5-flash`: `or_mistral5_flash_v5_full30_results.jsonl` — `1,206.0 / 3,000` (`73.3%`, `0` cutoffs, `$0.33`).
  - OpenRouter native `meta/muse-glimmer-1.5`: `or_glimmer15_v5_full30_results.jsonl` — `1,109.7 / 3,000` (`66.7%`, `2` provider `32,768`-tok caps, `$1.20`).
  - OpenRouter native `mistralai/mistral-5-nano`: `or_mistral5_nano_v5_full30_results.jsonl` — `897.0 / 3,000` (`53.3%`, `5` runaway `131,072`-tok thinking loops without `top_p=0.95, top_k=20`, `$0.26`).

## 3. Blocked / waiting

- **Operator decisions pending:**
  1. Whether to publish any MB5 cloud/local runs (and whether to re-run Nano with `top_p=0.95, top_k=20` or Glimmer uncapped).
  2. When to resume local MB5 (Compact from `8/30` + Flagship lossless `bf16` KV).
  3. Whether to switch live `aibuild:11437` Flagship from `fp8` KV (`c=8`) to lossless `bf16` KV (`max-num-seqs: 2..4`).
- **Open GitHub PRs/Issues (`Pearcenator/RadianceTP4-Lab`):** PRs `#54` (commented, rebase next), `#53` (rotated `i6r`/`i4r` SDSA KV, ABI 53 -> needs rebase), `#52`, `#51`, `#49` (steals `1 GB/card` VRAM on DS41), `#45`, `#36`, `#33`; Issues `#41` (TP2 libavx->libref), `#12`. Zero open Gitea PRs.

## 4. Recently shipped

- **Radiance v2.14.0 (ABI 54) cutover (`60816a21`):** Rebased onto `9de96b5f`, fixed Mistral Flash `c=8` (`297.7 -> 327.9 tok/s`), fixed Issue `#38` (`g_card_aux_sig`), merged PRs `#50` & `#40`, pushed GHCR `:latest`/`:sha-60816a2`, verified GitHub Pages `built`, rebuilt `RadianceOpenCast` ABI 54 (`file:docs/merges/2026-12-31-v2.14.0.md`).
- **DeepSeek V4.1 Flagship (`3.19 bpw`, `439.34 GB`) & Compact (`2.48 bpw`, `298.60 GB`) on HF:** Finalized both HF repos with official 20-pass BetterBench `26.12.2.2`, `SHA256SUMS.txt`, `deepseek41-1214-minja.jinja`, `dspark-conf.bin`, and 22 TP1–TP4 configs (`url:https://huggingface.co/Pearcenator`). `goodman-b` independently scored Flagship `3.19 bpw` at `#1` local on MB5 (`1,520.3 / 3,000`, `80.0%`, `file:aibuild:/srv/radiance-flash/microBenchmark/results/goodman-b__deepseek-v4.1-flash-1214-iq3r-4r-3.19bpw-v3__iq3r-4r-3.19bpw__v5__ds41-iq3r-3.19bpw-tp4-fp8-v5__2026-12-31.json`).
- **Mistral Flash `v2 3.60 bpw` health proven:** Native KLD `0.011417` (`2048`) and `0.011450` (`T=16` decode) on `v2.14.0`; local `v2` (`1,254.0`) outscored native OpenRouter Mistral 5 Flash (`1,206.0`).
- **Live server & microPi sync:** Serving DeepSeek Flagship `3.19 bpw` live on `aibuild:11437` + `:11440`; updated `~/.micropi/agent/models.json` and `~/.pi/agent/models.json`.

## 5. Untracked artifacts

- `learnings.md` (`5` dated entries, under 80-entry curate limit) — pre-existing untracked file; never stage or delete.

## 6. Resume protocol

1. Read `AGENTS.md`, `CONTEXT.md`, and `docs/carried_prs.json`.
2. Check `aibuild` live server (`curl -s http://192.168.50.207:11437/v1/models`) and `mb5-cloud-ds41` final `30/30` score (`wc -l /srv/radiance-flash/ds41-v3/microbench_v5/ollama_ds41_fp8_v5_full30_results.jsonl`).
3. Check open GitHub/Gitea PRs (`gh pr list --repo Pearcenator/RadianceTP4-Lab --state open`) and start with PR `#54` rebase onto `v2.14.0` unless operator prioritizes MB5 or `bf16` KV live switch.
