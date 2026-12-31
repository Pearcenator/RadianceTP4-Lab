# Radiance TP4 Lab — Continuity (`CONTEXT.md`)

As of **2026-12-31 2:10 p.m. CST**. Prior Dec 24–26 state archived in `docs/archive/continuity/2026-12-26-context.md`. Repo: `/Users/stephanpearce/GitPearce/Radiance` on `main` (2 local commits ahead of `origin/main` `44fda935` after this handoff; `github/main` still at `ea963aa4`, no public push yet for picker or lossless config pass).

## 1. Campaign

- **Mission:** Maintain `Pearcenator/RadianceTP4-Lab` on `aibuild` (`4x R9700`, `gfx1201`, `128 GB` VRAM, `256 GB` RAM, ROCm `10.1.0-full`, Clang 24 + VOPD patch, strict `210 W` cap, `tp-wire: exact`) and ship high-accuracy TP4 quants (`<= 0.035` exact native-ref mean KLD, `0% u1`) (`file:AGENTS.md`).
- **Measured position (2026-12-31):** Rebased & shipped **Radiance v2.14.0** (`9de96b5f`, `RAD_ABI_VERSION=54u`, `259/259` host `ctest`, `0/5,350` `chain_scalar_audit`, `RadianceOpenCast` `build-abi54`, GHCR `:latest` + `:sha-60816a2` digest `01e5ddf2dffa`). Verified `210 W` BetterBench `26.12.2.2` (`file:docs/highlights.json`): **DeepSeek Compact `2.48 bpw`** `102.6 tok/s` decode (`c=8 147.9`, `64K` prefill `6,719.7`), **Mistral Flash `v2 3.60 bpw`** `c=8 327.9 tok/s` (`+10.1%` vs `297.7`), `0.01142` (`2048`) / `0.01145` (`T=16`) native KLD. Live `aibuild:11437` (`radiance-live`) serves the two-model exclusive DeepSeek picker (`configs/tp4-ds41-v3-exclusive-256gib.yaml`, `RADIANCE_DS41_PACK_KV=global`, Flagship `3.19 bpw` resident, Compact `2.48 bpw` cold on demand).
- **Next concrete swing:** Rebase & verify GitHub PR `#54` (`goodman-b` `coded_u4` SGPR-base SADDR fix for KineticPotat's Device-1 crash + `!host` + `ar_restore` kind match) on top of `v2.14.0`, then triage `#56`, `#55`, `#53`, `#52`, `#51`.
- **Done-when:** PR `#54` silicon-verified and merged; open PRs `#56`, `#55`, `#53`–`#51`, `#49`, `#45`, `#36`, `#33` and Issue `#41` triaged; local MB5 runs resumed/published only upon explicit operator go-ahead; lossless config commits pushed when operator authorizes.
- **Dated dead ends:**
  - `2026-12-27`: `u1` routed experts on DS41 hit `~0.073` KLD cliff and double thinking tokens (`file:AGENTS.md`).
  - `2026-12-29`: `RADIANCE_MOE_IQR_HTF=1` regressed Mistral Flash `c=8`; kept default `0` (`file:docs/highlights.json`).
  - `2026-12-30`: `RADIANCE_DS41_PACK_KV=global` with `kv-cache-dtype: bf16` returns `RAD_E_UNSUPPORTED` by design (`file:arch/deepseek41/deepseek41.cpp`).
  - `2026-12-31`: `RADIANCE_HY4_INDEXER=fp8` shifts Hy4.1 Flash sparse top-k selection (`goodman-b` MB5 `458.6/3000`, `64K` KLD `0.07703`); removed in favor of default `exact` (`file:arch/hyv4flash/hyv4flash_indexer.h`). `RADIANCE_HC_QUANT_E4M3=1` removed from Qwen 4 35B (`file:arch/common/rad_block_hc.h`).
  - `2026-12-31`: OpenRouter first-party Mistral rejects `top_p != 1.0` when `reasoning_effort` is set (HTTP 400 `code 3051`); `microBenchmark v5` `opt_ts_ast_opt` requires Node `22.20.0`.
- **Authorized scope lock & hard holds (do not violate):**
  - **HOLD ON PUBLISHING LOCAL `microBenchmark v5`:** Four 5-seed **cloud** controls were approved & published via PRs (`operator:2026-12-31`); keep all **local** MB5 runs unpublished until explicit operator approval (`operator:2026-12-31`).
  - **Local MB5 paused:** Do not resume local GPU MB5 runs while working out kinks (`operator:2026-12-31`).
  - **OpenCast OFF** for MB5 and showcase runs (`operator:2026-12-31`); **never mention "pelicans"** in HF cards or public git docs (`file:AGENTS.md`).
  - **Hardware/repo invariants:** Strict `210 W` cap (`210000000` uW), `tp-wire: exact`, `RAD_ABI_VERSION=54`, hard `<= 0.035` native-ref mean KLD ceiling, exact `bpw` HF naming, every-push dashboard/README/highlights sync, mandatory open-PR check (GitHub + Gitea), `--gpus 0,1,2,3 --gpu-workers 4` for GPTQ cooks, `COPYFILE_DISABLE=1 tar` (`file:AGENTS.md`). Do not overwrite `aibuild:/srv/radiance-flash/ocast-v58b-test/RadianceOpenCast` uncommitted edits.

## 2. In flight — 2026-12-31

- **Paused local MB5 (`--resume`-ready):** DeepSeek Compact `2.48 bpw` at `7/30` (`338.7` pts, `4/7` ok) saved intact at `aibuild:/srv/radiance-flash/ds41-v3/microbench_v5/ds41_compact_248bpw_v5_results.jsonl`. Local Mistral Flash `v2 3.60 bpw` (`1,254.0 / 3,000`, `70.0%`) remains unpublished at `aibuild:/srv/radiance-flash/ds41-v3/microbench_v5/ml5_v2_360bpw_v5_results.jsonl`.
- **Open `Code000-211/microBenchmark` PRs & Issue (awaiting upstream merge/triage):**
  - PR `#57` (`Mistral-5-Flash` 5-seed cloud control, `1,278.5 / 3,000`, CI green) (`url:https://github.com/Code000-211/microBenchmark/pull/57`).
  - PR `#59` (`DeepSeek-V4.1-Flash-1214` Ollama Cloud 5-seed control, `1,377.2 / 3,000`, CI green) (`url:https://github.com/Code000-211/microBenchmark/pull/59`).
  - Issue `#56` (lossless auditor blind spot for `RADIANCE_HY4_INDEXER=fp8`, `RADIANCE_KTQ_PREFILL`, `RADIANCE_DS41_PACK_KV=window|1`) (`url:https://github.com/Code000-211/microBenchmark/issues/56`).

## 3. Blocked / waiting

- **Operator decisions pending:**
  1. Whether to push the local `main` commits (two-model picker `#119`/`#120` + lossless `bf16` KV / exact Hy4.1 indexer / handoff) to `origin` and `github`.
  2. Whether to run an OpenRouter first-party DeepSeek V4.1 Flash 5-seed control (`~$6.50–$8.50`) to cross-check Ollama Cloud (`1,377.2 / 3,000`).
  3. When to resume local MB5 (Compact from `8/30` + Flagship) and whether to re-benchmark Hy4.1 Flash with `RADIANCE_HY4_INDEXER=exact` + `bf16` KV once `@LonelyJew`'s `exact` result lands.
- **Open GitHub PRs/Issues (`Pearcenator/RadianceTP4-Lab`):** PRs `#56` (`w37-ihc`), `#55` (`w36-moe` KW=4), `#54` (`coded_u4` SADDR, rebase next), `#53` (rotated `i6r`/`i4r` SDSA KV, ABI 53), `#52`, `#51`, `#49`, `#45`, `#36`, `#33`; Issues `#41`, `#12`. Zero open Gitea PRs.

## 4. Recently shipped

- **All four 5-seed `microBenchmark v5.0` cloud controls completed (`600/600` episodes, `0` errors) & published (`2026-12-31`):**
  - `DeepSeek-V4.1-Flash-1214` (Ollama Cloud, `$0`): **`1,377.2 / 3,000`** (`45.91`, `74.7%`, `0` cutoffs, range `1,324.8–1,430.8`) -> PR `#59` (CI ✓).
  - `Mistral-5-Flash` (OpenRouter 1P): **`1,278.5 / 3,000`** (`42.62`, `72.7%`, `0` cutoffs, range `1,146.7–1,505.5`) -> PR `#57` (CI ✓).
  - `Mistral-5-Nano` (OpenRouter 1P): **`1,109.1 / 3,000`** (`36.97`, `66.7%`, `16` single-turn `131K` caps, range `1,029.5–1,180.2`) -> PR `#58` (**merged**).
  - `Muse-Glimmer-1.5` (OpenRouter, excluded 32K/64K providers): **`1,090.0 / 3,000`** (`36.33`, `63.3%`, `1` cutoff, range `859.9–1,303.3`) -> PR `#55` (**merged**).
  - Local clone maintained at `/Users/stephanpearce/GitPearce/microBenchmark`; raw JSONLs preserved in `aibuild:/srv/radiance-flash/ds41-v3/microbench_v5/*_5seed_results.jsonl`.
- **Lossless runtime config audit & cleanup (`2026-12-31`, local commit):** Removed `RADIANCE_HY4_INDEXER=fp8` from `configs/tp4-hy41-flash.yaml`, `configs/tp2-hy41-flash.yaml`, `README.md`, and `TP4-LAB.md`; stripped `RADIANCE_HC_QUANT_E4M3=1` from `configs/tp4-qwen4-35b-opencast.yaml` and `README.md`; switched `tp4-nemochonk-nano-allvram.yaml` (`8x512K`), `tp4-hemmingway-1.5.yaml` (`4x256K`), `tp4-nemochonk-flash-3.60bpw-256gb.yaml` (`4x256K`, `host-pool-mib: 155648`), `tp4-hy41-flash.yaml` (`8x256K`), `tp2-hy41-flash.yaml` (`4x256K`), and `tp4-qwen38-flash-next.yaml` (`8x256K`) to `kv-cache-dtype: bf16`; kept DS41 on `fp8` + `RADIANCE_DS41_PACK_KV=global` (window stays `bf16` and compressed/index keys match native `fp4_e2m1` roundtrip in `file:arch/deepseek41/deepseek41.cpp`). Passed `./scripts/pr_gate.sh` and `record_benchmark.py --check`.
- **Live server & µPi two-model DeepSeek picker (`44fda935`, `2ab0a6fc`, LAN `#119`+`#120`):** `aibuild:11437` runs `configs/tp4-ds41-v3-exclusive-256gib.yaml` (`gpu-headroom-mib: 96`, `host-mib: 225280`, TP4 exact, `210 W`). Verified round-trip Flagship <-> Compact swaps (`47.96s` / `74.70s` / `56.02s`). Recovery files at `aibuild:/srv/radiance-flash/.ds41-picker-20261231/`.
- **Radiance v2.14.0 (ABI 54) cutover (`60816a21`) & DeepSeek V4.1 Flagship/Compact HF release:** Verified `210 W` BetterBench, GHCR `:latest`, GitHub Pages `built`, and HF repos (`file:docs/merges/2026-12-31-v2.14.0.md`).

## 5. Untracked artifacts

- `learnings.md` (`5` dated entries, under 80-entry curate limit) — pre-existing untracked file; never stage or delete.

## 6. Resume protocol

1. Read `AGENTS.md`, `CONTEXT.md`, and `docs/carried_prs.json`.
2. Check `aibuild` live server (`curl -s http://192.168.50.207:11437/v1/models`) and confirm open `Code000-211/microBenchmark` PRs `#57` & `#59` merged (`gh pr list --repo Code000-211/microBenchmark --author Pearcenator --state open`).
3. Check open `Pearcenator/RadianceTP4-Lab` PRs (`gh pr list --repo Pearcenator/RadianceTP4-Lab --state open`) and start with PR `#54` rebase onto `v2.14.0` (or push pending local `main` commits if operator approves).
