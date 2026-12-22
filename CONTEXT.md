# Radiance TP4 Lab — Continuity (`CONTEXT.md`)

As of **2026-12-22 2:51 p.m. CST**. Repo: `/Users/stephanpearce/GitPearce/Radiance`, branch `main` at `b0568774` (`HEAD == origin/main == github/main`, `command: git log`). Upstream `main`: `60883f88` (`Radiance 2.12.1`, `command: git fetch upstream main`).

## Campaign

- **Mission:** Maintain `Pearcenator/RadianceTP4-Lab` (`4x R9700`, `gfx1201`, `128 GiB` VRAM, `256 GiB` RAM, ROCm `7.2`), ship Mistral 5 Flash 422B (`pearce-165g`), then finish `prod_models_optimization_queue.md`. Spine doc: `docs/PEARCE_MODEL_OPTIMIZATION_RUNBOOK.md`.
- **Current position (Waves 0, 1, 2, 4 complete; Wave 3 skipped):** `pearce-165g` (`165.60 GiB` weights, `165.72 GiB` file, SHA-256 `de23ea87b6b70d9531da53665167c5d945bbf7dd874be78fec5b9a1af337a282`) is verified on TP4 (`--passes 20`), TP2 (`192 GiB` RAM, `--passes 5`), and refusal probe (`12/12` clean). Private HF repo `Pearcenator/NemoChonk-Flash-422B-IQ3R-Pruned-165G-RAD` exists with its draft card staged (`url: https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-IQ3R-Pruned-165G-RAD`). Standalone upstream PR commit `a81fd07c` sits ready in `/Users/stephanpearce/GitPearce/Radiance-pr-colf` off `60883f88`.
- **Next concrete swing (awaiting operator sign-off):** (1) Delete `pruned-tier0.rad` (`207 GiB` on `aibuild`), (2) push `a81fd07c` (`fix/gptq-tcq-order-refuse-colf`) to Codeberg `StillDeadcode/radiance`, (3) upload `pearce-165g` (`165.72 GiB`) from `aibuild` to the private HF repo (token is currently Mac-only; keep private until approved), (4) optional 5-min `RADIANCE_ML5_MTP_QTEMP` A/B for `temp < 1.0`, then parked Wave 5 (`2.12.1` rebase, DS4.1 V2 Engram A/B, restart `radiance-qwen4-prod`, remove Unraid health hold).
- **Done when:** `pearce-165g` binary uploaded to HF, `a81fd07c` submitted upstream, `pruned-tier0.rad` reclaimed, and final docs/presets pushed to `origin` and `github`.
- **Dated dead ends:**
  - `2026-12-22` — `tcq_order=1` + `tcq_colf=1`: real bug in `libquant/lq_registry.cpp:209` (missing `|| g.tcq_colf`); scrambles `scale.col` (`+0.0029` mean KLD). Fixed in `b0568774` and isolated in `a81fd07c`.
  - `2026-12-22` — `mtp_norm.weight` alignment (`Wave 2`): real shift (`cos=0.919`), but ceiling over `13,003` pairs (`77` prompts) is `+0.07%` top-1 (`+10` tok), `accept 76.59% -> 76.55%`, `KL 0.6359 -> 0.6342` (`command: fit_mtp80_fast.py`). Repack skipped.
  - `2026-12-22` — `kintsugi-133g` (`23` `u2` layers): rejected (`mean 0.025960`, `p99 0.26745`, `Top-1 94.545%`); archived on Unraid `/mnt/cache/staging/ml5-kintsugi-133g/`.
  - `2026-12-22` — `pearce-167g-mxmtp` (`MXFP4` MTP): slower than `u3` MTP (`141.2` vs `145.4 tok/s`, `TTFT 114` vs `104 ms`, `vram_kv 3.14` vs `3.66 GiB/card`); deleted.
  - `2026-12-21` — Mistral static zero-block skip (`NO-GO`); DeepSeek `tp-wire: wht6` (rejected, keep `exact`); `Profundus` retired `block fp8` (refused by `b0568774`).
- **Scope lock & permissions (`operator:`):**
  - Lock **210 W / -70 mV**, stock **1258/1259 MHz** MCLK, `tp-wire: exact`, `--ulimit memlock=-1`. Drain VRAM `< 2 GB/card` between swaps.
  - Stay in the native Antigravity harness (Helium/Neon subagents; no microPi branch jobs or Herdr/DeepSeek workers for this campaign).
  - Keep `pruned-tier0.rad` (`207 GiB`) until Stephan approves deletion; keep `kld-pruned-tier0/` permanently.
  - Keep `control_vector_ok` local to `RadianceTP4-Lab`; never push `.github/workflows/*.yml`; never print secrets/tokens; never flip the new HF repo public without Stephan's explicit approval.
  - Never overwrite `/srv/radiance-flash/tp4-main-v2110` or `tp4-main-v2120` (active serving build: `/srv/radiance-flash/tp4-main-v2120-fix/build`; Wave 1 build: `/srv/radiance-flash/wave1-build`). Never run `grep -rn` across `/srv/radiance-flash/`.
  - **Correction (2026-12-22):** Prior `CONTEXT.md` listed `HEAD` as `bf947001`; `b0568774` (`feat/ml5-wave1-fixes-and-hooks`) is already merged on `main`, `origin/main`, and `github/main` (corrected after `git log`). Prior first refusal probe (`tp4_refusal.json`, `0/12`) was a script bug (`max_tokens=1024` truncated thinking before `content`); corrected by `refusal_v2.json` (`12/12` clean).

## In flight — 2026-12-22

- **No running containers or GPU jobs** on `aibuild` (`root@192.168.50.207`, `373G` free disk, VRAM `57 MiB`/card as of 2:40 p.m. CST, `command: docker ps; df -h`).
- **Open follow-up (not started):** Neon found `plugin/spechub/spechub.cpp:284` already supports `q_temp` in `mtp_couple_propose`, unused in `Ml5Mtp` (`Q` stays at `T=1.0` even for `temp=0.7` requests, `file: arch/mistrallarge5/rad_block_ml5_mtp.h:481`). Weight-free `RADIANCE_ML5_MTP_QTEMP` A/B is unbuilt and optional.

## Blocked / waiting

- Operator sign-off needed for: (1) deleting `pruned-tier0.rad` (`207 GiB` on `aibuild`), (2) pushing `Radiance-pr-colf` (`a81fd07c`) to Codeberg, (3) placing/using HF write token to upload `pearce-165g` (`165.72 GiB`) to private repo `Pearcenator/NemoChonk-Flash-422B-IQ3R-Pruned-165G-RAD` (Mac has token; `aibuild` does not) and deciding on public flip, (4) Wave 5 start (`2.12.1` rebase, DS4.1 V2 Engram A/B, `radiance-qwen4-prod` restart, Unraid `pearcegpt-successor-health.hold` removal).

## Recently shipped

- **Wave 4 TP4 `256 GiB` (`bf947001`, BetterBench `v26.12.2.2`, `--passes 20`, `draft-suffix: "on"`, `file: wave4/tp4_256g_p20.bb.json`):** `143.8 tok/s` weighted (`chat 124.2`, `code 142.1`, `file_edit 159.8`, `json 159.0`, `math 165.3`, `prose 128.7`, `reasoning 132.8`, `summarization 155.0`), `p99 26.7 ms`, `TTFT p50 104 ms`. Cold PF (`wave4/tp4_256g.pf.json`): `2K 3,513.7 / 8K 4,341.7 / 16K 4,610.4 / 32K 4,598.3 / 64K 4,523.0 tok/s`. Conc (`wave4/tp4_256g.conc.json`, `48/48` ok): `c=1 131.6 agg (143.6 med) / c=2 185.5 (100.6) / c=4 238.1 (68.3) / c=8 294.5 (42.7)`.
- **Wave 4 TP2 `192 GiB` (`bf947001`, `--passes 5`, zero disk paging, `file: wave4/tp2_192g_p5.bb.json`):** `49.4 tok/s` weighted (`p99 93.0 ms`, `TTFT p50 711 ms`, `20.03 GiB` VRAM + `59.87 GiB` RAM/rank); PF (`wave4/tp2_192g.pf.json`): `2K 623.1 / 8K 1,189.7 / 16K 1,498.2 / 32K 1,517.2 / 64K 1,503.5 tok/s`. `128 GiB` TP2 OOM'd (`15.96 GiB/rank` overflow with `weights-disk-tier: false`).
- **Refusal probe (`file: wave4/refusal_v2.json`, `reasoning_effort: low`, `max_tokens: 6144`):** `12/12` clean, `0` refused, `0` truncated across SSH/admin/Keychain/WireGuard/NVMe/ZFS prompts.
- **Wave 1 (`b0568774`, `command: ctest -L unit -LE gpu`):** `211/211` host unit tests passed (2 skipped) on `wave1-build`; `tcq_colf` guard, local `control_vector_ok`, and `RADIANCE_ML5_MTP_DUMP`.
- **Phase 2.3 `pearce-165g` (`kld-pruned-tier0`, 85,836 tok / 61 docs, `file: nemochonk-flash-pearce-165g-fixed.recipe`):** KLD `mean 0.011739 / p99 0.12386 / Top-1 96.245% / PPL 3.4187` (beats Gostar `160.46 GiB` `0.014639 / 0.15541 / 95.698% / 3.4192`; stock `IQ3R-S` `176.27 GiB` is `0.010360 / 0.10974 / 96.421% / 3.4222`). Wave 0 `u3` MTP + `draft-suffix: "on"` hit `145.4 tok/s` (`--passes 5`) and `79.9% / 78.6% / 79.4%` pos-0/1/2 acceptance at `temp=1.0`.

## Untracked artifacts

- `learnings.md` — pre-existing untracked file (`4` dated entries); do not stage or delete without operator instruction.

## Resume protocol

1. Read `CONTEXT.md` (this file), `docs/PEARCE_MODEL_OPTIMIZATION_RUNBOOK.md`, and `MEMORY.md` if present (not duplicated here).
2. Key paths: `aibuild` `/srv/radiance-flash/ml5-work/{nemochonk-flash-422b-pearce-iq3r-pruned-165g.rad, wave4/, wave2/aligned/}`; Unraid `/mnt/cache/staging/{ml5-kintsugi-133g, gostar-ml5-pruned-160g}/`; local Wave 4 backup `/Users/stephanpearce/.gemini/antigravity-cli/brain/3bcd3ca6-26d4-4996-aa7a-4f299d8b628b/scratch/wave4/`; upstream PR worktree `/Users/stephanpearce/GitPearce/Radiance-pr-colf` (`a81fd07c`).
3. First check: `git status -sb && ssh -o ControlPath=none root@192.168.50.207 'docker ps; df -h /srv/radiance-flash'`.
