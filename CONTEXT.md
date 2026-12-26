# Radiance TP4 Lab — Continuity (`CONTEXT.md`)

As of **2026-12-25 7:30 p.m. CST**. Repo: `/Users/stephanpearce/GitPearce/Radiance`, branch `main` (upstream `v2.13.0`, ABI `53` unchanged, Waves A–F + Batches 1–5 + GitHub PRs #4/#5/#7 integrated). **`radiance-hy41-prod` is live on `aibuild:11437`** (`ghcr.io/pearcenator/radiance-tp4-lab:latest`, mounted from `/srv/radiance-flash/prod/tp4-hy41-flash.yaml` with `RADIANCE_HY4_INDEXER=fp8`, `210 W / -70 mV`, `tp-wire: exact`, direct `reasoning_effort: "max"` smoke `"391"`).

## Campaign

- **Mission:** Maintain `Pearcenator/RadianceTP4-Lab` (`4x R9700`, `gfx1201`, `128 GiB` VRAM, `256 GiB` RAM, ROCm `7.2`, `210 W` power cap, `tp-wire: exact`).
- **Completed Dec 25 evening (GitHub PRs #4/#5/#6/#7 + `AGENTS.md` rule):**
  - Enshrined mandatory open-PR awareness rule in `AGENTS.md` (always check, diagnose, and work GitHub + Gitea open PRs at session start and before shipping).
  - Integrated `opticblu` PR #4 (TP step-lock re-entry guard, fail-closed missing shared tower, tighter KV prereclaim), 2 remaining valid hunks from `opticblu` PR #5 (`!fc2_needs_x` on `sh_fc2_row`, `RADIANCE_DS41_CHAIN` default-ON startup note), and `goodman-b` PR #7 (Wave A.5 safety + TP4 P0 speedups: staggered 4-rank P2P ring, `wake_bytes` + chained mHC `link_wake`, 32-WGP tail deadlock fix + `thr_sp=512` + `int4` sandwich, `NC-2`, `DS41-CONF-01`, `PACK_KV=global` E2M1 decode fast path, zero-sync `EarlyTiering`, 1D vectorized `moe_gather`, `U1_PACK10` + `INDEX_SHORT`, stricter `chain_scalar_audit.py` with Carbon's 3 rebase fixes). Closed superseded PR #6.
  - Verified `6/6` host tests + `chain_scalar_audit` (`4,705` chained kernels, `0` bad) and 4-model `BetterBench 26.12.2.2` at `210 W` / `exact`: **Hy4.1 Flash** `192.6 tok/s` / `p99 16.6 ms` / `5,862` 64K PF; **Muse Glimmer 1.5** `261.4 tok/s` / `79 ms` TTFT / `5,605` 16K PF / `5,350` 64K PF; **Mistral Flash 422B** `150.4 tok/s` / `p99 22.3 ms` (`-3.5 ms`) / `c=4 276.5` / `c=8 316.0` / `4,749` 64K PF; **DeepSeek V4.1** `127.1 tok/s` / `6,620` 16K PF / `7,516` 64K PF.
- **Completed Dec 24–25 (Waves A–F + Batches 1–5 + Max-Effort Carbon Audit):**
  - **Waves A–F:** Fleet TP4 primitives (`ar_*` exact wake/LDS, `mxfp4` vload, `q_temp`, `ts_min=131072`), Hy4.1 Flash (`hy41-flash-iqr-v4-4.66bpw.rad`, `mean KLD 0.07703` / `94.35%` top-1), Mistral 5 Nano (`dot4 MXFP4`, `mqa_sparse_pair_h256`, `369.5 tok/s` 20p), Mistral 5 Flash 422B (`148.2 tok/s` / `4,767` 64K PF 20p), DeepSeek V4.1 (`draft-suffix: on`, persistent async workers, chained DSpark SwiGLU, `T<=16` Engram row-shard), Muse Glimmer 1.5 (`gemm_iq8r_gated`, chained `h128_gqa8w`, RAM vision tower, `254.0 tok/s` / `5,301` 64K PF 20p), and retired `Hy4 Flash Auto Router`.
  - **Batches 1–3 (PRs #83–#87):** Ported 14 upstream PRs (`#1761`, `#1706`, `#1703`, `#1705`, `#1752`, `#1751`, `#1730`, `#1745`, `#1767`, `#1781`, `#1708`, `#1685`, `#1782`, `#1765` `--prefix-cache-shared` + `rad-pshare`), `drwolfen 1ac516a0`, and Dyluhn's native `ktq_eblock` lossless 11-bit BF16 Engram codec (`libavx`, `libref`, `libquant`, `hyv4flash`, `deepseek41`).
  - **Max-Effort Carbon 24-Hour Audit Fixes + Batch 5 Verification (`235/235` host `ctest` passing):**
    - Fixed deterministic TP3 Engram collective deadlock in `arch/deepseek41/deepseek41.cpp` (`!m.ekv_full || T == 1`), wired `L.ids_ahead` for `embed_lookup_eblock`, and removed duplicate includes.
    - Registered `embed_lookup_eblock` in `abi/rad_op_schemas.h`, `docs/OPS.md`, `libref`, and `core/place/planner.h`, restoring `shipped_plugins_test`, `avx_check`, `ref_test`, and `ops_doc`.
    - Fixed `BatchBuilder::Out::derived_host` hot-path heap allocation (`core/sched/batch.cpp`), `mistrallarge5` `op_fc1_qfp8` calibration bug (`!cfg.calib`), and restored Wave C's `dsa_token_score8_reg_kernel` as default for `h == 8` prefill after live A/B showed it faster (`4,721 tok/s` 64K PF) and fault-free.
    - Fixed direct OpenAI `reasoning_effort` maps on 5 prod configs (`hy4.1-flash`, `qwen38-flash-next`, `qwen4-35b-opencast`, `hemmingway-1.5`, `ernie55-flash`), fixed live ERNIE 5.5 `prefill-span: 1 -> 4` drift, removed QFN `checkpoint-interval: 4096` regression + spurious `ngram-placement: ram`, removed dead `prefill-span: 4` on ML5 Flash configs, removed ghost env vars (`RADIANCE_MOE_IQR_FRAGPF`, `RADIANCE_HY4_MOE_PASS_ROWS`, `RADIANCE_AR_CODED`), and cleaned residual median KLD text.
    - Clean `BetterBench 26.12.2.2` verification at `210 W` / `exact`: **Hy4.1 Flash** (5p, `RADIANCE_HY4_INDEXER=fp8`) `190.5 tok/s` decode / `p99 16.7 ms` / `6,175` 16K PF / `5,862` 64K PF; **Qwen 3.8 Flash Next** (5p) `316.1` decode / `p99 14.9 ms` / `8,573` 16K PF / `8,536` 64K PF; **DeepSeek V4.1** (20p) `121.9 tok/s` decode / `p99 26.8 ms` / `TTFT 91 ms` / `6,462` 16K PF / `7,451` 64K PF / `c=8 240.3`.
    - Evaluated `inclusionAI/Ling-3.3-flash` (564B / 25B active, 63 KDA + 9 CSA, 512E top-8, MIT, AA v5.1.1 = `41.1`, 33.5% fewer tokens than DS4.1): wait for upstream Radiance or `radiance-ktq` CSA+DSpark support before building custom quant.
- **Open / Next:**
  - Port `#1715` TP4 row-sharded DSA to `arch/ernie55/rad_block_ernie_dsa.h` (medium Carbon audit catch).
  - Run 64-task microBenchmark V2 suite overnight when GPUs are idle (`DS4.1 V2 1.83 bpw`, `Hy4.1 Flash`, `Nano M382`).
  - Watch upstream Radiance / `ktquant/radiance-ktq` for `Ling-3.3-flash` CSA+DSpark support and Flash 422B KTQ.
  - Note: `RadianceOpenCast` on `aibuild` (`/srv/radiance-flash/ocast-v58b-test/RadianceOpenCast`) still has uncommitted local chain/opt changes (`src/exports.cpp`, `src/opencast_hip.hip`); do not overwrite.
- **Guardrails:** `210 W / -70 mV`, `tp-wire: exact`, headline 64K cold prefill, overall mean KLD only (never median KLD), ABI 53 preserved, `--ulimit memlock=-1`, `COPYFILE_DISABLE=1 tar` from macOS to `aibuild`, push to GitHub using `-c credential.helper= -c credential.helper='!gh auth git-credential'`.

## Untracked artifacts

- `learnings.md` — pre-existing untracked file; do not stage or delete without operator instruction.
