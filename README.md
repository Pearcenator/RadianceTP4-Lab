# RadianceTP4-Lab (Unofficial 4x R9700 TP4 Lab)

> **Personal lab fork** of [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) — **not** an official Radiance repository.
>
> Everything here is tuned and verified on a **4x AMD Radeon AI PRO R9700 (128 GiB VRAM, `gfx1201`, ROCm 7.2, 210 W / -70 mV, 256 GiB host RAM)** setup. The goal of this repo is to test TP4 optimizations, publish reproducible configs for anyone running a similar 4x R9700 box, rebase onto each new upstream Radiance release, and upstream clean fixes back into main Radiance. Currently based on **Radiance v2.13.0** (`fdf733d9`, **ABI 53**).

<!-- RECENT-HIGHLIGHTS:START -->
## Recent Highlights

_Significant engine, preset, and benchmark updates auto-synced from [`docs/highlights.json`](docs/highlights.json) onto both this README and the [interactive dashboard](https://pearcenator.github.io/RadianceTP4-Lab/) · updated Dec 31, 2026 · 2:20 a.m. CST._

- **Dec 31, 2026** (`Benchmarks`) — **Official 20-pass BetterBench 26.12.2.2 for DeepSeek V4.1 Compact (2.48 bpw) and Flagship (3.19 bpw) + active roster cleanup:** Recorded official 20-pass BetterBench 26.12.2.2 runs at 210 W (tp-wire: exact, RADIANCE_DS41_PACK_KV=global): DeepSeek V4.1 Compact 2.48 bpw (298.60 GB, 0% down=u2, RAM-pinned 110.6 GB nf4 Engram, 0.0266 native-ref Assistant KLD / 95.46% Top-1) scored 96.9 tok/s weighted decode (json 125.2, math 118.0, file_edit 116.0, summarization 113.1, code 95.3, p99 41.4 ms, TTFT 229 ms), c=1 88.5 / c=2 117.7 / c=4 142.4 / c=8 144.5 tok/s, and 6,713.2 tok/s 64K cold prefill (6,835.7 peak; 0 errors across 352 requests). DeepSeek V4.1 Flagship 3.19 bpw (439.34 GB, 0% u2, untouched 202.8 GB FP8 Engram, 0.0126 native-ref Assistant KLD / 96.9% Top-1) scored 63.5 tok/s weighted decode (file_edit 76.4, math 75.6, json 74.1, code 63.3, p99 73.2 ms, TTFT 418 ms), c=1 58.4 / c=2 71.7 tok/s, and 5,496.3 tok/s 64K cold prefill. Retired ERNIE 5.5 Flash, legacy DeepSeek V1/V2, and Mistral Flash v1 from the active production table while keeping Hemmingway 1.5, Muse Glimmer 1.5, Mistral Nano 95B, and Mistral Flash v2 (3.60 bpw).
- **Dec 31, 2026** (`Speed`) — **DeepSeek V4.1 Compact 2.48 bpw (0.0266 Assistant native KLD, 105.1 tok/s) + lossless NF4 device-direct Engram & StepCost isolation:** Cooked and verified DeepSeek-V4.1-Flash-1214-Compact-IQR-2.48bpw-Radiance (298.60 GB, 0% down=u2 and 0% u1, 110.6 GB RAM-pinned nf4 Engram + lossless native MXFP4 DSpark): exact native-reference full-vocabulary KLD measured 0.0266 across Assistant turns (95.46% Top-1, coding 0.0264, tools 0.0208, SQL 0.0217, long 32K-64K 0.0133, 0 NaNs over 149,229 BF16 KV positions). Landed 4 lossless engine optimizations (ABI 53 preserved): per-n_seqs DraftConf StepCost isolation removing multi-seq latency poisoning, device-direct RAM/VRAM Engram lookup removing GPU-to-Host-to-GPU roundtrips while keeping m.embd transient, hoisted s_lut[16] + single f16 scale load in embed_planes_vec4_u4_f16_f32 (verified bit-exact in GPU r4d_selftest), and KW=2/RTB=2 inside dec_map + split ar_moe_ov wiring. At 210 W (tp-wire: exact, BetterBench 26.12.2.2, RADIANCE_DS41_PACK_KV=global), DeepSeek Compact rose from 102.1 to 105.1 tok/s weighted decode (json 134.0, file_edit 128.0, summarization 126.1, code 111.4, R=4 step time from 32.3 to 28.4 ms) and 64K cold prefill rose from 6,650 to 6,745 tok/s default (6,818 tok/s with RADIANCE_DS41_PREFILL_PIPE=1). Added configs/tp4-ds41-v3-compact-256gib.yaml and 21 TP1-TP4 rig presets under configs/ds41-v3-compact/.
- **Dec 30, 2026** (`Stability`) — **Fixed DS41 disk-Engram rank skew and GPU all-reduce spin-timeout crashes (HSA_STATUS_ERROR_EXCEPTION):** Eliminated multi-GPU HSA_STATUS_ERROR_EXCEPTION core dumps on cold disk-mapped Engram tables without disabling coded two-shot all-reduce: defaulted RADIANCE_DS41_ENGRAM_GATHER_AHEAD to off (opt-in =1, removing per-rank 0 ms worker hit/miss skew), moved multi-rank cold row_prefetch onto the beside-gather helper thread so rank 0 no longer stalls ahead of sibling ranks entering GPU all-reduce, raised R4D_AR_SPIN_DEADLINE from 4 s to 45 s and R4D_AR_SPIN_MAX from 100M to 200M polls (staying inside the 60 s host stuck-exit), fixed a TP3 i_short rank_split deadlock in deepseek41.cpp, and added HSA_ENABLE_COREDUMP=0 to Dockerfile (ABI 53 preserved).
- **Dec 30, 2026** (`Models`) — **DeepSeek V4.1 Flash 3.19 bpw Flagship (0.0126 Assistant / 0.0195 non-prompt native KLD), zero-NaN BF16 mover fix, and PR #46A/#47A/#48 speed pack:** Published DeepSeek-V4.1-Flash-1214-IQ3R-4R-3.19bpw-Radiance (439.3 GB, 0% u2 and 0% u1, untouched lossless FP8 Engram and MXFP4 DSpark) freshly GPTQ-quantized with 15,360 live RADGRAM2 Hessians: exact native-reference full-vocabulary KLD measured 0.0126 across Assistant turns (96.9% Top-1) and 0.0195 across valid non-prompt turns (95.9% Top-1, PPL 3.2657 vs 3.2564 native) with zero NaNs over 149,229 BF16 KV positions after fixing Mover::bind_compute_stream dma_after_ system-scope L2 release. Added ready-to-run V3 Flagship TP4 256 GB and 21-rig presets (configs/tp4-ds41-v3-flagship-256gib.yaml and configs/ds41-v3-flagship/). Integrated community PRs #42, #43, #44, #46A (AQL cross-lane BARRIER=1 fix), #47A (<16 KiB register-cached DS4.1 sparse top-k), and #48 (4-rank gather-AR-RMSNorm-Had-Quant fusion removing 37 launches/step on Mistral Flash v2 with gfx1201 K-cache flush), enabled RADIANCE_MOE_IQR_MULTIWIDTH by default (+4.7 tok/s on Mistral Flash v2 3-pass), added staged HostAsync Engram and multi-threaded AVX decode for single-lane DS4.1, and capped Rank-0 xprefetch stride to expert_unit_max (ABI 53 preserved, 238/238 host tests and 7/7 GPU selftests passing).
- **Dec 29, 2026** (`Models`) — **Mistral Flash 422B v2 (3.60 bpw, 0.01142 native KLD), narrow-cohort MoE stride fix, Waves 13-18, and OpenCast CAST unlock:** Published NemoChonk-Flash-422B-Pruned-IQ3R-4R-3.60bpw-Radiance (173.56 GB, 0% u2 and 0% u1) freshly GPTQ-quantized from scratch against a 1.4M-token engineering, SQL, planning, tool-calling, and practical-knowledge calibration set: native-reference full-vocabulary KLD improved from 0.013390 to 0.011417 (96.56% Top-1, 0.00719 across 9 real assistant domains) while shrinking from 178.1 GB to 173.56 GB, scoring 147.8 tok/s weighted decode (c=4 279.3, c=8 332.3, p99 23.5 ms) and 4,508.9 tok/s 64K cold prefill on 20-pass BetterBench 26.12.2.2 at 210 W. Fixed narrow-cohort strided moe_gemm_iqr indexing (moe_iqr_rows_pitch) required to boot mixed u4/u3 pruned layers, integrated Waves 13-18 (PR #30/#32/#37 picks, heterogeneous width probing, prefetch_routed, DS41 sparse keep-mask and rank-split), added opt-in Tier-2 lossless ML5 speedups (RADIANCE_XP_TP4 and RADIANCE_MOE_IQR_MULTIWIDTH), unlocked hc=3 and dual-mode CAST/OpenCast steering with trailing-row activation taps on both Mistral Flash and DeepSeek V4.1 (ABI 53 preserved), and codified the HF repo and .rad naming standard in AGENTS.md.
- **Dec 27, 2026** (`Speed`) — **ROCm 10.1 / Clang 24 upstream toolchain parity, zero-spill MQA, 5 silent kernel fixes, and fleet-wide BetterBench records:** Upgraded the TP4-Lab build and runtime container to upstream ROCm 10.1.0-full (Clang 24 + llvm-vopd-pairing.patch + g++-14, ABI 53 preserved including rebuilt opencast.so), eliminated 115-VGPR Clang 24 spills in nemo_mqa_sparse_bq1_h256_kernel, restored Mistral Flash 4K/8K chunking and AR4_NB_CAP_OV=8, and fixed 4 pre-existing silent kernel bugs caught by full 735-row GPU r4d_selftest (register-form mHC all-reduce RTNE rounding in r4d_ar_oneshot_Nrank_exact.hip, WV>1 LDS drops in r4d_gemm_wa16/wa8_nt_m64.hip, and MB>=2 smem overwrite in r4d_gemm_mxfp4a8_nt_m64.hip). At 210 W, Qwen 4 35B OpenCast rose from 447.4 to 454.2 tok/s decode and 11,200 to 14,036 tok/s 64K prefill (+25.3%, c=4 860.1 / c=8 1,202.2), Qwen 3.8 Flash Next rose from 316.1 to 333.7 tok/s decode and 767.8 to 799.4 c=8, Muse Glimmer 1.5 rose from 265.0 to 272.1 tok/s decode and 658.6 to 697.4 c=8, Hy4.1 Flash 64K prefill rose from 5,935 to 6,076.3 tok/s, Mistral Flash 422B 64K prefill rose from 4,668 to 4,856.5 tok/s at 162.0 decode, and DeepSeek V4.1 64K prefill rose from 7,620 to 7,933.6 tok/s. Enforced a hard 0.035 max native-reference full-vocabulary KLD ceiling in AGENTS.md and scripts/pr_gate.sh.
<!-- RECENT-HIGHLIGHTS:END -->

## Active Production Models & Verified Configs

[![RadianceTP4-Lab Production Model Decode and Prefill Benchmarks](docs/benchmarks/summary.svg?v=20261231T071752Z-2bb824d5)](https://pearcenator.github.io/RadianceTP4-Lab/)

**[Open Interactive Benchmark Dashboard (filter by model, decode/prefill curves, and history over time)](https://pearcenator.github.io/RadianceTP4-Lab/)** · Raw ledger: [`docs/benchmarks/history.json`](docs/benchmarks/history.json)

<!-- BENCHMARKS-TABLE:START -->
Measured on **Radiance v2.13.0 + TP4-Lab (Official 20-Pass DS41 Compact 2.48bpw & Flagship 3.19bpw, NF4 Device-Direct Engram)** (`BetterBench v26.12.2.2`, `210 W` per card, `tp-wire: exact`, PCIe 4.0 x16 root ports; auto-synced from [`docs/benchmarks/history.json`](docs/benchmarks/history.json) via [`scripts/record_benchmark.py`](scripts/record_benchmark.py) · updated Dec 31, 2026 · 1:17 a.m. CST):

| Model | Role / Quant | Container / Weights | Weighted Decode | Prefill 64K | Concurrency (c4 / c8 / c16) | Code / Reasoning | TTFT p50 | Notes / Required Env | TP4 Config |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **Qwen 4 35B OpenCast** | 35B-A3B MoE (`IQ6R` + MTP-11 + OpenCast `4.1.0`) | Local IQ6R + `.ocast` v2 (or [StillDeadcode IQ8R-RTN](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn)) | **454.2 tok/s** | **14,036 tok/s** | c4 860 / c8 1202 | 485.4 / 393.4 | 31 ms | 5p (`4K/48G/tip-only`, `HC_QUANT_E4M3=1`), `p99 12.0 ms`, `19.57 GiB` KV | [`configs/tp4-qwen4-35b-opencast.yaml`](configs/tp4-qwen4-35b-opencast.yaml) |
| **Mistral Nano 95B** | 95B-A7B latent MoE (`IQ8R` `4.71 bpw`, `all_vram`, MTP-4, 512K KV) | [Pearcenator/NemoChonk-Nano-95B-IQ8R-4.71bpw-Radiance](https://huggingface.co/Pearcenator/NemoChonk-Nano-95B-IQ8R-4.71bpw-Radiance) (or [StillDeadcode IQ8R-RTN](https://huggingface.co/StillDeadcode/mistral-5-nano-iq8r-rtn)) | **377.5 tok/s** | **12,785 tok/s** | c4 747 / c8 944 | 392.7 / 326.7 | 41 ms | 5p Dec 26 (Hero #549 prefetch + GDP route-ahead, multi-block `sample_topk`, `512K` ctx), `p99 9.1 ms`, `c=8 943.6` | [`configs/tp4-nemochonk-nano-allvram.yaml`](configs/tp4-nemochonk-nano-allvram.yaml) |
| **Qwen 3.8 Flash Next** | MoE (`IQR-V4`, 114 GiB, `all_vram`, i8 KV) | [StillDeadcode/qwen3.8-next-flash-iqr-v4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) | **333.7 tok/s** | **7,716 tok/s** | c4 602 / c8 799 | 364.9 / 278.4 | 52 ms | 5p (`4K/n9`, `prefill-span: 4`, `tip-only`), `10.58 GiB/card` KV, `p99 14.9 ms`, `c=8 767.8` | [`configs/tp4-qwen38-flash-next.yaml`](configs/tp4-qwen38-flash-next.yaml) |
| **Muse Glimmer 1.5 30B** | 30B multimodal (`IQ8R`, `all_vram`, DFlash2-15 + coupling, `bf16` KV) | [Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance) | **272.1 tok/s** | **5,359 tok/s** | c4 546 / c8 697 | 249.4 / 246.8 | 90 ms | 5p Dec 26 (PR #24 + Keptn #558 prefetch + `sample_topk`, `thr_sp=512`, `int4` sandwich, RAM vision tower), `p99 21.8 ms`, `c=8 658.6` | [`configs/tp4-muse-glimmer-1.5.yaml`](configs/tp4-muse-glimmer-1.5.yaml) |
| **Hy4.1 Flash** | 220B MoE + Engram + DFly2.1 (`4.66 bpw` IQR-V4 `v2`, 165 GB, 256K i8 KV) | [Pearcenator/HY4.1-Flash-IQR-4.66bpw-Radiance](https://huggingface.co/Pearcenator/HY4.1-Flash-IQR-4.66bpw-Radiance) | **185.6 tok/s** | **6,076 tok/s** | c4 346 / c8 441 | 199.9 / 164.8 | 53 ms | 5p (`spec=5`, `mb=8k`, `hp=24576`, `RADIANCE_HY4_INDEXER=fp8`), `p99 16.6 ms`, `non-DSA-flip KLD ~0.0103` (`97.9%` top-1; `64K sparse-DSA mean KLD 0.07703` / `94.35%` top-1) | [`configs/tp4-hy41-flash.yaml`](configs/tp4-hy41-flash.yaml) |
| **Mistral Flash 422B v2** | 422B-A24B latent MoE (`IQ3R-4R` `3.60 bpw`, `0% u2`, 173.6 GB, `0.01142` KLD) | [Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-4R-3.60bpw-Radiance](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-4R-3.60bpw-Radiance) | **147.8 tok/s** | **4,509 tok/s** | c4 279 / c8 332 | 153.8 / 126.8 | 105 ms | 20p Dec 29 (`copyless-residents`, `0.01142` native KLD / `96.56%` Top-1, `8` lanes), `p99 23.5 ms`, `c=4 279.3`, `c=8 332.3` | [`configs/tp4-nemochonk-flash-3.60bpw-256gb.yaml`](configs/tp4-nemochonk-flash-3.60bpw-256gb.yaml) / [`1M Streaming`](configs/tp4-nemochonk-flash-1m-8lane-256gib.yaml) / [`TP2 192G`](configs/tp2-nemochonk-flash-192gib.yaml) |
| **Hemmingway 1.5** | 27B human-prose fine-tune (`IQ4R-S`, 15 GB, TP2 `all_vram`) | [gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq](https://huggingface.co/gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq) | **133.1 tok/s** | **3,078 tok/s** | — | 127.4 / 110.6 | 87 ms | TP2 `all_vram` with adaptive MTP-5 (retained for human-sounding prose) | [`configs/tp4-hemmingway-1.5.yaml`](configs/tp4-hemmingway-1.5.yaml) |
| **DeepSeek V4.1 Compact 2.48 bpw** *(default live)* | 763B MoE + MLA + RAM NF4 Engram (`2.48 bpw` IQR, `0% down=u2`, 298.6 GB, `0.0266` Asst KLD) | [Pearcenator/DeepSeek-V4.1-Flash-1214-Compact-IQR-2.48bpw-Radiance](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-Compact-IQR-2.48bpw-Radiance) | **96.9 tok/s** | **6,713 tok/s** | c4 142 / c8 144 | 95.3 / 76.8 | 229 ms | 20p (`RADIANCE_DS41_PACK_KV=global`, RAM `nf4` Engram, `0 B` swap), `p99 41.4 ms`, `0.0266` native Asst KLD (`95.46%` Top-1; 32K-64K `0.0133`) | [`configs/tp4-ds41-v3-compact-256gib.yaml`](configs/tp4-ds41-v3-compact-256gib.yaml) / [21-rig matrix](configs/ds41-v3-compact/tp4-ds41-128gib.yaml) |
| **DeepSeek V4.1 Flagship 3.19 bpw** | 763B MoE + MLA + Lossless FP8 Engram (`3.19 bpw` IQ3R-4R, `0% u2`, 439.3 GB, `0.0126` Asst KLD) | [Pearcenator/DeepSeek-V4.1-Flash-1214-IQ3R-4R-3.19bpw-Radiance](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-IQ3R-4R-3.19bpw-Radiance) | **63.5 tok/s** | **5,496 tok/s** | — | 63.3 / 52.3 | 418 ms | 20p (`RADIANCE_DS41_PACK_KV=global`, disk FP8 Engram), `p99 73.2 ms`, `0.0126` native Asst KLD (`96.9%` Top-1; `0.0195` non-prompt) | [`configs/tp4-ds41-v3-flagship-256gib.yaml`](configs/tp4-ds41-v3-flagship-256gib.yaml) / [21-rig matrix](configs/ds41-v3-flagship/tp4-ds41-256gib.yaml) |
<!-- BENCHMARKS-TABLE:END -->

<!-- UPSTREAM-PRS:START -->
## Upstream PRs Carried Here (Not Yet in Base Radiance)

Base upstream release: **[Radiance `v2.13.0`](https://codeberg.org/StillDeadcode/radiance/src/tag/v2.13.0)** (`fdf733d9`, ABI `53`). Carrying **33** upstream PRs (27 open, 6 closed).

| Upstream PR | Author | Area | What It Adds | Live Upstream Status |
| --- | --- | --- | --- | --- |
| [#1681](https://codeberg.org/StillDeadcode/radiance/pulls/1681) | gregnetau | Device / Host Pinning | Lock ROCr shared host ranges and warn when vm.compact_unevictable_allowed=1 | Open upstream |
| [#1680](https://codeberg.org/StillDeadcode/radiance/pulls/1680) | bakon | Config / Prefill Staging | Add --prefill-staging on\|off flag (extended in vram_budget.cpp + engine_bringup.cpp to skip ring reservation) | Open upstream |
| [#1657](https://codeberg.org/StillDeadcode/radiance/pulls/1657) | ErikBAndersen | Muse Glimmer / libr4d | Windowed decode rows (gqa16w) for sliding layers at q_len <= 16 | Open upstream |
| [#1649](https://codeberg.org/StillDeadcode/radiance/pulls/1649) | sodre90 | libr4d / DeepSeek V4.1 | Keep fast index_score and 2-level index_topk active past 262,144 positions | Open upstream |
| [#1645](https://codeberg.org/StillDeadcode/radiance/pulls/1645) | gostar | libr4d / Pixtral Vision | Sweep all M bands per N-tile for M>=2048 in gemm_bf16_nt_tiled | Open upstream |
| [#1644](https://codeberg.org/StillDeadcode/radiance/pulls/1644) | gostar | libr4d / Pixtral Vision | Generalize 1-pass WMMA FlashAttention embed_attn to head_dim 128 | Open upstream |
| [#1643](https://codeberg.org/StillDeadcode/radiance/pulls/1643) | gostar | NemoChonk / Pixtral Vision | Run replicated Pixtral encoder only on stage lead rank | Open upstream |
| [#1641](https://codeberg.org/StillDeadcode/radiance/pulls/1641) | foolian25 | Engine / Bringup | Fix TpCardPause self-deadlock loading an n-gram model next to a resident engine | Open upstream |
| [#1675](https://codeberg.org/StillDeadcode/radiance/pulls/1675) | demilenos | Muse Glimmer / libr4d | Fuse attention gating and rotated o_proj quantisation via gate_had_quant_i8g | Open upstream |
| [#1673](https://codeberg.org/StillDeadcode/radiance/pulls/1673) | gregnetau | Device / Host Pinning | Advise MADV_NOHUGEPAGE after pin_pieces locks host memory to stop khugepaged stalls | Open upstream |
| [#1672](https://codeberg.org/StillDeadcode/radiance/pulls/1672) | gregnetau | libr4d / DeepSeek V4.1 | Walk live experts in r4d_ggml_wmma_moe at every decode height when sharded across ranks | Open upstream |
| [#1668](https://codeberg.org/StillDeadcode/radiance/pulls/1668) | Pearcenator (vick2djax) | libquant / GPTQ TCQ | Refuse tcq_order=1 with tcq_colf=1 (prevents un-unpermuted scale.col) | Open upstream |
| [#1581](https://codeberg.org/StillDeadcode/radiance/pulls/1581) | Pearcenator (vick2djax) | DSpark / DeepSeek | Truncate DSpark post-backbone head, top-k, and walk to draft-depth-max | Closed upstream (review) |
| [#1430](https://codeberg.org/StillDeadcode/radiance/pulls/1430) | Pearcenator (vick2djax) | DeepSeek V4.1 / Scheduler | History-end chat snapshots, helper-thread Engram gather-ahead, and checkpoint-guarded CED prefill skip | Closed upstream (review) |
| [#1537](https://codeberg.org/StillDeadcode/radiance/pulls/1537) | gostar | TP4 Collectives | all_reduce2: pack two messages through one exact TP4 collective | Closed upstream (review) |
| [#1561](https://codeberg.org/StillDeadcode/radiance/pulls/1561) | ErikBAndersen | Engine / Offloaded Prefill | Choose prefill chunk size from host-tiered expert traffic with mid-chunk resume checkpoints | Closed upstream (review) |
| [#1493](https://codeberg.org/StillDeadcode/radiance/pulls/1493) | ErikBAndersen | Engram / Host Pinning | Pin the n-gram table's host copy alongside its disk read | Closed upstream (review) |
| [#1495](https://codeberg.org/StillDeadcode/radiance/pulls/1495) | meeow | Muse Glimmer / libr4d | Extend gemm_i8a8_multi_m16 to group=256 (IQ8R) and fuse Q+gate+K+V | Open upstream |
| [#1590](https://codeberg.org/StillDeadcode/radiance/pulls/1590) | demilenos | Prefix Cache | Prefer keeping checkpoints needed by queued text requests | Closed upstream (review) |
| [#1761](https://codeberg.org/StillDeadcode/radiance/pulls/1761) | meeow | libr4d / Int8 Prefill GEMM | Fold int8 prefill GEMM FMA epilogue in r4d_gemm_8a8_prefill.h | Open upstream |
| [#1706](https://codeberg.org/StillDeadcode/radiance/pulls/1706) | meeow | libr4d / MLA Attention | 4-wave split-K QK WMMA and direct fragT PV in r4d_mla.hip and plugin/glm | Open upstream |
| [#1703](https://codeberg.org/StillDeadcode/radiance/pulls/1703) | meeow | libr4d / QSA & Prefill Grids | 1D QSA score and prefill GEMM grids with bounds checks | Open upstream |
| [#1705](https://codeberg.org/StillDeadcode/radiance/pulls/1705) | ErikBAndersen | libgeneric / Chained Decode | Add r4dchain support on 9 hot decode rows in libgeneric | Open upstream |
| [#1752](https://codeberg.org/StillDeadcode/radiance/pulls/1752) | ErikBAndersen | Core / Tiered Expert Mover | Track per-class demand_mean_by_class_ in core/place/mover | Open upstream |
| [#1751](https://codeberg.org/StillDeadcode/radiance/pulls/1751) | ErikBAndersen | Core / Prefill Staging | Recycle prefill staging slots across steps | Open upstream |
| [#1730](https://codeberg.org/StillDeadcode/radiance/pulls/1730) | Hermsi1337 | Core / Expert Prefetch | Fix BF16 sigmoid router expert-prefetch decoding | Open upstream |
| [#1745](https://codeberg.org/StillDeadcode/radiance/pulls/1745) | StillDeadcode | Muse Glimmer / Chat | Fix Muse Glimmer 1.5 long-conversation HTTP 400 and template edge cases | Open upstream |
| [#1767](https://codeberg.org/StillDeadcode/radiance/pulls/1767) | StillDeadcode | Chat Template / Tool Parsing | 20x faster template rendering and tool-channel text preservation | Open upstream |
| [#1781](https://codeberg.org/StillDeadcode/radiance/pulls/1781) | StillDeadcode | Prefix Cache / Checkpoints | Cold-prefill checkpoint handling fixes | Open upstream |
| [#1708](https://codeberg.org/StillDeadcode/radiance/pulls/1708) | sodre90 | Engine / Fleet AR Scratch | Park and restore AR VRAM scratch across exclusive model switches | Open upstream |
| [#1685](https://codeberg.org/StillDeadcode/radiance/pulls/1685) | meeow | libr4d / DSA Indexer | 4x-reuse dsa_token_score8 with NT K-cache loads and 8-wave double-buffered tiled prefill | Open upstream |
| [#1782](https://codeberg.org/StillDeadcode/radiance/pulls/1782) | ErikBAndersen | libr4d / DSA Top-2048 Select | Chained 1-pass top-2048 decode selection and selftest coverage | Open upstream |
| [#1765](https://codeberg.org/StillDeadcode/radiance/pulls/1765) | StillDeadcode | Core / Shared Prefix Cache | Shared prefix cache across engines (--prefix-cache-shared) and rad-pshare tool | Open upstream |

**Lab-only stacks not yet PR'd upstream:**
- **Native Apache-2.0 ktq_eblock Lossless BF16 Engram Codec:** Ported Dyluhn/ktquant PR #485 lossless 11-bit BF16 Engram block codec natively into libavx (embed_lookup_eblock), libquant (ktq_eblock), hyv4flash, and deepseek41 (PRs #86-#87)
- **DeepSeek V4.1 V2 TP4 Stack (Waves 4-7C):** u1_pack10, fused ar_mhc_pcn_hq_tail, swiglu_clamped_had_quant_i8g, pitched-Y gemm_i8a8, 16 MiB weight prefetch, CHAIN_MAX_ROWS=64, lock-free EMA depth cut, 3+ width 0-spill pinning, RADIANCE_ENGRAM_ODIRECT=1, and opt-in RADIANCE_DS41_EFFORT_TIERS=1
- **NemoChonk TP4 Super-Optimizations & Upstream Safety Guards:** Fused wres_write_read_rmsnorm_had_quant_i8g (toggleable via RADIANCE_ML5_WRN_FUSE=0|1), Wave 1C group=128 ar_rmsnorm_had_quant_i8g_4rank, #1515 router_fuse guard for sigmoid_logit n_group<=1, and 6 TP4 safety guards on merged #1592 ar_wres_write_4rank (wire!=0, alias, M/max_numel bounds, decode-only chaining, Wres4Args pad=0, min_coded slot_bytes floor)
- **Lab Plugins, Configs & Benchmark Dashboard:** 20-cell DeepSeek & 8-model TP4 verified configs, tools/ds41_presets.py, plugin/glm (Hy4), out-of-tree OpenCast v2 ABI 53 build support, YAML/radisa CI checks, live Codeberg PR tracker, and interactive BetterBench dashboard

_Auto-checked against Codeberg on Dec 25, 2026 at 4:35 PM CST via [`scripts/sync_upstream_prs.py`](scripts/sync_upstream_prs.py) (manifest: [`docs/carried_prs.json`](docs/carried_prs.json))._
<!-- UPSTREAM-PRS:END -->

## Recent Fix Release (`reasoning_effort` & `block-fp8` Refusal)

Pull the latest `main` commit if you run DeepSeek V4.1 Flash (or any multi-model server using `RADIANCE_DS41_EFFORT_TIERS=1`):
- Fixed 7 `reasoning_effort` server bugs where `max`, `xhigh`, YAML defaults, or `/v1/responses` and `/tokenize` requests could silently drop to `high` (`75`), mishandle integer `1..100` efforts, let `null`/`""` kwargs mask defaults, or apply DeepSeek numeric tiers to non-DeepSeek models.
- Added a clean `"block fp8"` startup refusal for retired `fp8_e4m3*e8m0[32x32]` containers instead of falling through to a confusing BF16 widening error.

## Quick Build & Serve (4x R9700, `gfx1201`)

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_WITH_FFMPEG=ON \
  -DRAD_GPU_TARGETS=gfx1201
cmake --build build -j

# Example: serve Qwen 4 35B OpenCast (edit model/vector paths in configs/tp4-qwen4-35b-opencast.yaml)
RADIANCE_HOME=$PWD/build/radiance_home \
OPENCAST_BUNDLE=/path/to/control-vector.ocast \
RADIANCE_HC_QUANT_E4M3=1 \
  ./build/bin/radiance --config configs/tp4-qwen4-35b-opencast.yaml
```

> **ABI note:** `RAD_ABI_VERSION` is `53`. Build `radiance`, in-tree plugins (`build/radiance_home/kernels/*.so`), and any out-of-tree plugin (such as v2 `opencast.so`) against the same checkout.

### Docker / GHCR (4x R9700 Lab Image)

```sh
docker pull ghcr.io/pearcenator/radiance-tp4-lab:latest
docker run --rm -it --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined --ipc=host \
  -p 11437:11437 \
  -v /srv/models:/models:ro \
  -v "$PWD/configs:/configs:ro" \
  -e RADIANCE_HY4_INDEXER=fp8 \
  ghcr.io/pearcenator/radiance-tp4-lab:latest \
  --config /configs/tp4-hy41-flash.yaml
```

## Consolidated Single-Model Repos

Earlier single-model experiment repos are archived and redirect here:
- `Pearcenator/RadianceDeepSeek41` -> [`configs/tp4-ds41-256gib.yaml`](configs/tp4-ds41-256gib.yaml)
- `Pearcenator/RadianceNemoChonk` -> [`configs/tp4-nemochonk-flash-256gib.yaml`](configs/tp4-nemochonk-flash-256gib.yaml) / [`configs/tp4-nemochonk-nano-allvram.yaml`](configs/tp4-nemochonk-nano-allvram.yaml)
- `Pearcenator/RadianceErnie55` -> [`configs/tp4-ernie55-flash.yaml`](configs/tp4-ernie55-flash.yaml)
- `Pearcenator/RadianceQwen4` -> [`configs/tp4-qwen4-35b-opencast.yaml`](configs/tp4-qwen4-35b-opencast.yaml)
- `Pearcenator/RadianceHy4Flash` -> [`configs/tp4-hy41-flash.yaml`](configs/tp4-hy41-flash.yaml) *(Hy4.0 Flash retired; replaced by Hy4.1 Flash)*

Full hardware notes, [`v2.13.0` merge notes](docs/merges/2026-12-23-v2.13.0.md), OpenCast v2 ABI 53 plugin build steps, optimization queue, and automatic release/README sync policy live in **[`TP4-LAB.md`](TP4-LAB.md)**, **[`docs/OPTIMIZATION_QUEUE.md`](docs/OPTIMIZATION_QUEUE.md)**, and **[`docs/NEMOCHONK.md`](docs/NEMOCHONK.md)**. Upstream Radiance documentation follows below.

---

# radiance

An inference server for AMD GPUs written in C++20 and HIP. It serves language and vision-language models, embeddings, rerankers, speech recognition, text-to-speech, music, image, video and 3D generation behind one process and one port.

Its HTTP and WebSocket API speaks OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/images/*`, `/v1/audio/*`, `/v1/videos`, `/v1/realtime`), Anthropic (`/v1/messages`), vLLM (`/v1/rerank`, `/v1/classify`, `/metrics`, `/tokenize`) and llama-server (`/completion`, `/infill`, `/props`). Architectures, kernel libraries and quantisers are `.so` plugins using a stable C ABI ([`docs/PLUGIN.md`](docs/PLUGIN.md)).

**Hardware support:**
- **AMD RDNA4** (`gfx1200`, `gfx1201`, `gfx12-generic`): `libr4d` and `plugin/glm` (EXL3-V3 plugins are maintained out of tree).
- **AMD RDNA3** (`gfx110x`, `gfx11-generic`): `libr3d`.
- **AMD RDNA2** (`gfx1030`..`gfx1036`, `gfx10-3-generic`): `libr2d` (wave32 VALU; the family has no matrix cores).
- **AMD RDNA3.5** (Strix Point `gfx1150`, Strix Halo `gfx1151`, `gfx1152`): `libhalo` (WMMA), with `libr3d` behind it.
- **AMD Vega 20** (`gfx906`, Instinct MI50/MI60, Radeon VII): `libv20`, built with `-DRAD_GPU_TARGETS=gfx906`.
- **AMD CDNA1** (`gfx908`, Instinct MI100): `libcdna`, built with `-DRAD_GPU_TARGETS=gfx908`.
- **Shared GPU fallback**: `libgeneric` supplies hardware-neutral HIP kernels behind every GPU kernel library.
- **CPU (x86-64)**: `libavx` (AVX-512 / AVX2+FMA / AVX / scalar) serves every model without a GPU.

Support development on [Patreon](https://patreon.com/StillDeadCode). Release notes and changelogs are published at [radiance.stilldeadco.de/changelog](https://radiance.stilldeadco.de/changelog/).

---

## Quick Start (Docker)

The host needs Docker and an `amdgpu` kernel driver supporting ROCm 10.1 (no host ROCm install required). Enable **Above 4G Decoding** and **Resizable BAR** in firmware for full performance.

The [`stilldeadcode/radiance`](https://hub.docker.com/r/stilldeadcode/radiance) image bundles kernels for `gfx1201`, `gfx12-generic`, `gfx11-generic`, `gfx1150` and `gfx1151`:

```sh
docker pull stilldeadcode/radiance
git clone https://codeberg.org/StillDeadcode/radiance.git
cp -r radiance/deploy/compose ~/radiance-compose && cd ~/radiance-compose
cp .env.example .env                 # set RADIANCE_MODELS, RADIANCE_API_KEY, device GIDs
docker compose -f tp2.yaml up -d     # tp1.yaml for 1 card, tp2.yaml for 2, tp4.yaml for 4
```

Each compose file serves multiple models behind one port, loading and swapping them on demand ([`docs/MULTIMODEL.md`](docs/MULTIMODEL.md)). Edit the matching `tp*.radiance.yaml` to keep only the models you have. See [`docs/DOCKER.md`](docs/DOCKER.md) for standalone `docker run` and custom `docker/build.sh` targets.

Send a request or open the web dashboard at `http://localhost:8000/`:

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5-2b-iq8r","messages":[{"role":"user","content":"hi"}],"max_tokens":50}'
```

---

## Build from Source

Requires Linux, git, CMake 3.21+, Ninja, and C++20 (tested with the `clang` shipped in ROCm 10.1; ROCm 7.2 is also supported; set `ROCM_PATH` if not `/opt/rocm`).

```sh
git clone https://codeberg.org/StillDeadcode/radiance.git && cd radiance
./build.sh                                                 # build for attached GPUs + fast tests
./build.sh --no-hip                                        # host CPU backend only
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'   # cross-compile for specific targets
```

To install, set `-DCMAKE_INSTALL_PREFIX=/opt/radiance` at initial configure time and run `cmake --install build`. (The compiled-in plugin search path comes from that prefix; from a build tree, set `RADIANCE_HOME=$PWD/build/radiance_home`.)

Create a `radiance.yaml` (see [`docs/GUIDE.md`](docs/GUIDE.md) and [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) for all keys):

```yaml
server:
  port: 8000
models:
  minicpm5-2b-iq8r:
    model: StillDeadcode/minicpm5-2b-iq8r   # local .rad, HF checkpoint dir, or HF repo id
```

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance --config radiance.yaml --check
build/bin/radiance --config radiance.yaml
```

> Migrating from pre-2.0 CLI flags? Run `rad-yaml --model x.rad --tp 2 > radiance.yaml` to convert them.

---

## Supported Models

Radiance serves self-contained `.rad` containers (weights, tokenizer, chat template, and optional drafter/vision tower) as well as unquantised Hugging Face checkpoints directly. Ready-to-run containers and recipes are listed below; full architecture details live in [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md).

### Text & Multimodal LLMs

| Family | Notable Models & Modalities | Pre-built Containers / Conversion |
|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 / 4** | Qwen4-35B-A3B MoE (vision, DFlash2/MTP), Qwen3.8-27B (vision, DFlash2), Maincode Matilda Quokka 1 40B, Qwen3.6-35B-A3B MoE (MTP), Qwen3.8-Flash-Next MoE (vision, MTP), Qwen3-VL 32B | [Qwen4-35B-A3B IQ8R-RTN](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) · [Qwen4-35B-A3B IQ6R + DFlash2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq6r-df2) · [Qwen4-35B-A3B IQ5R + DFlash2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq5r-df2) · [Flash-Next IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) · [Flash-Next IQ5R BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-iq5r-v4-u5-w5-bf16ple) · [Flash-Next U4/W6NL BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-u4-w6-bf16ple) · [Flash-Next Q5 W5DN64 BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-radiance-q5-w5dn64-bf16ple) · [27B IQ8R](https://huggingface.co/StillDeadcode/qwen3.8-27b-iq8r-dflash) · [27B IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4) · [Hemmingway-1.5 (27B fine-tune) IQ4R-S + MTP](https://huggingface.co/gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq) · [35B-A3B IQ8R](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r) |
| **Gemma 3 & 4** | Gemma 4 12B / 26B-A4B MoE / 31B (vision, audio on E2B/E4B, DFlash2/MTP), TranslateGemma 27B | [31B EXL3-V3](https://huggingface.co/keptn/gemma4-31b-exl3) · [12B EXL3-V3](https://huggingface.co/keptn/gemma4-12b-exl3) · [TranslateGemma 27B](https://huggingface.co/StillDeadcode/translategemma-27b-i8) · [MedGemma 2 26B-A4B i8 TP2](https://huggingface.co/FrancyPantz/medgemma-2-26b-a4b-it-radiance-i8) |
| **GLM-5.3 / DeepSeek-V4.1 / ERNIE-5.5** | GLM-5.3-Flash (vision, MTP), DeepSeek-V4.1-Flash (vision, DSpark), ERNIE-5.5-Flash-Preview (DSpark) | [GLM-5.3 IQR-V4](https://huggingface.co/animusnull/glm-5.3-flash-iqr-v4) · [GLM-5.3 IQR-V4 + MTP](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp) · [DeepSeek-V4.1-1017](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad) · [DeepSeek-V4.1-1214 IQ2_XXS + Vision + DSpark](https://huggingface.co/AustinM731/deepseek-v4.1-flash-1214-iq2xxs-vision-dspark) · [DeepSeek-V4.1-1214 uncensored (IQ2_XXS/IQ3_XXS + Vision + DSpark)](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1214-Uncensored-Radiance) · [ERNIE-5.5 native + DSpark](https://huggingface.co/gostar77/ERNIE-5.5-Flash-Preview-radiance) · [ERNIE-5.5 IQ8R + DSpark](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance) · `rad-convert` |
| **OpenAI GPT-OSS** | GPT-OSS 120B MoE (128E top-4), GPT-OSS 20B MoE (32E top-4), Harmony reasoning & tool calls | [120B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) · [20B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-20b-iq4r-v4) · `tools/gptoss_prep.py` + `rad-convert` |
| **Nemotron / Ling / Inkling / Flint** | Nemotron-3.5-Bolt 74B-A9B & E4B, Ling-3.0-tiny, Inkling 2 Mini (vision, DFlash2), Recursive Flint (DFlash2) | [Inkling 2 Mini IQR-V4](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) · [Bolt-E4B EXL3](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-exl3) · [Flint IQ8R](https://huggingface.co/StillDeadcode/flint-iq8r) · [Ling-3.0-tiny](https://huggingface.co/StillDeadcode/ling-3.0-tiny-iq8r) |
| **MiniCPM / Spark / Muse / LFM / Hy / Raon** | MiniCPM5-2B (DSpark), Spark X2.6 4B (DSpark), Meta Muse Glimmer 30B (vision/video, DFlash2), LFM2/LFM3, Hy-Memory-30B-A3B, Hy4-Flash (vision, DFlash2/MTP), KRAFTON Raon-1 mini 30B-A4B (DFlash2) | [MiniCPM5-2B IQ8R](https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r) · [Muse Glimmer IQ8R](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash) · [Muse Glimmer IQ4R-V4](https://huggingface.co/gostar77/muse-glimmer-30b-iq4r-v4-radiance) · [Muse Glimmer IQ4R-S-V4](https://huggingface.co/gostar77/muse-glimmer-30b-iq4r-s-v4-radiance) · [Spark X2.6](https://huggingface.co/gostar77/spark-x2.6-4b-radiance) · [Hy-Memory](https://huggingface.co/gostar77/hy-memory-30b-a3b-radiance) · `rad-convert` |
| **OCR & Decision** | Unlimited-OCR, Cloudflare Clef (27B / Flash), [Clef-2](https://huggingface.co/Cloudflare/clef-2) (35B-A3B), Convai Laya, akivet Mica, Liquid AI D1, Qwen3.5 readout models (GLiDE, Meteor, Adjudex, pplx-decider), hindsight-ai hs-decide-1-flash | [Unlimited-OCR](https://huggingface.co/Aijuus/unlimited-ocr-bf16) · Clef (w8a8) · Laya (bf16) · Mica (w8a8) · D1 (w8a8) · hs-decide-1-flash (bf16, `--set decision.type=hsdecide`) · `rad-convert` |

### Image, Video, Audio & 3D Generation

| Modality | Models | Pre-built Containers / Conversion |
|---|---|---|
| **Image** (`/v1/images/*`) | Qwen-Image 2.1 / Turbo, Qwen-Image-Edit-2511, MOSS-Image, Krea 2 Raw / Turbo, FLUX.3 [klein], FLUX.2 [klein], MiniMax-H3-Image, SDXL & finetunes, Anima, Z-Image / Turbo | [Qwen-Image 2.1](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-iq8r) · [Turbo](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-turbo-iq8r) · [Krea 2 Turbo](https://huggingface.co/StillDeadcode/krea-2-turbo-radiance-iq8r) · [FLUX.3](https://huggingface.co/StillDeadcode/radiance-flux-3-klein-iq8r) · `data/recipes/minimax-h3-image-i8.recipe` |
| **Image Upscalers** (`/v1/images/edits`) | ESRGAN, RealPLKSR, DAT, Kandinsky ImageSR 2.0 & Flash, SeedVR2 3B (clips too, through `/v1/videos`) | `rad-convert` (`data/recipes/*{esrgan,realplksr,dat,kandinsky-imagesr,seedvr2}*.recipe`) |
| **Subject Masks** (`/v1/images/mask`) | U^2-Net (u2netp, u2net), IS-Net | `rad-convert` (`data/recipes/u2net-bf16.recipe`) |
| **Video** (`/v1/videos`) | MiniMax-H3 / FastH3 (stereo audio), LTX-2.5 (stereo audio), Wan 2.2 TI2V-5B, FlashVSR+ (upscaling) | [MiniMax-H3](https://huggingface.co/StillDeadcode/minimax-h3-i8) · [FastH3](https://huggingface.co/StillDeadcode/fasth3-8-step-v2-i8) · [LTX-2.5 Distilled](https://huggingface.co/StillDeadcode/radiance-ltx-2.5-distilled-iq8r) |
| **Speech & Music** (`/v1/audio/speech`) | Breeze-TTS-2 (streaming + WS), Fish Audio drama-3, Ming-3.0-TTS 0.5B (streaming, voice design, zero-shot cloning), MiniMax-Music3 (44.1 kHz stereo) | [Breeze-TTS-2](https://huggingface.co/StillDeadcode/radiance-breeze-tts2-bf16) · [Music3](https://huggingface.co/StillDeadcode/minimax-music3-bf16) · [Ming-3.0-TTS 0.5B](https://huggingface.co/gostar77/ming-3.0-tts-0.5b-bf16-radiance) · `data/recipes/drama3-i8.recipe` · `data/recipes/ming3-tts-bf16.recipe` |
| **3D Shape** (`/generate`) | Hunyuan3D-2 | `rad-convert` |

### Embeddings, Rerankers & Speech Recognition

| Task | Models | Source |
|---|---|---|
| **Embeddings** (`/v1/embeddings`) | EmbeddingGemma 2 (text/image/video/audio), Qwen3-Embedding (0.6B/4B/8B), Nemotron-3.5-Embed (1B/8B), nomic-embed-text-v2-moe, ModernBERT | Serve HF checkpoints directly or `rad-convert` |
| **Rerankers** (`/v1/rerank`) | Qwen3-Reranker (0.6B/4B/8B), Nemotron-3.5-Rerank 8B, ModernBERT cross-encoders | Serve HF checkpoints directly; a ModernBERT classifier is declared one with `rad-convert --set retrieval.type=rerank` |
| **ASR** (`/v1/audio/transcriptions`, `/v1/realtime`) | Qwen3-ASR 1.7B (30 languages, live WebSocket), Cohere Transcribe 2 (14 languages, word timestamps)| [Qwen/Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) · [Cohere Transcribe 2 BF16](https://huggingface.co/KharanHF/cohere-transcribe-2.0-radiance) |
| **Forced alignment** (`/v1/audio/align`, `timestamp_granularities` on speech) | Qwen3-ForcedAligner 0.6B (word times, 11 languages) | [Qwen/Qwen3-ForcedAligner-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf) |

> **Format note:** Legacy block-FP8, MXFP4 trunk, M2XFP4 and ParoQuant containers from 1.x are refused at startup; use BF16, IQ8R, IQR-V4, EXL3-V3 or GGUF containers instead.

---

## Convert a Checkpoint

`rad-convert` packs a Hugging Face or GGUF checkpoint into a `.rad` container using recipes from `data/recipes/` (use `scripts/hfget.sh <org/repo> <dir>` to download):

```sh
# Pack as-is (BF16)
build/bin/rad-convert /srv/models/hf/XHToken-Spark-X2.6-4B -o spark-x2.6-4b-bf16.rad --max-ctx 4096

# Quantise with a recipe and bundle a drafter
build/bin/rad-convert /srv/models/hf/google/gemma-4-31B-it -o gemma4-31b-q8-df.rad \
  --recipe data/recipes/gemma4-31b-dense-bf16-q8-df.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  --draft-model /srv/models/hf/z-lab/gemma-4-31B-it-DFlash

# Inside Docker (recipes live in /opt/radiance/share/radiance/recipes/)
docker run --rm -v /srv/models:/models --entrypoint rad-convert stilldeadcode/radiance ...
```

See [`docs/TOOLS.md`](docs/TOOLS.md) for all `rad-convert`, `rad-sidecar`, `rad-info`, `rad-kbench` and `rad-tune` options.

---

## Test

```sh
ctest --preset fast   # inner loop (<15 s); build.sh runs this
ctest --preset host   # all CPU/host tests (~5 min)
ctest --preset gpu    # GPU tests (require exclusive access to cards)
ctest --preset full   # host + gpu + out-of-tree plugin rebuild (oot)
```

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/GUIDE.md`](docs/GUIDE.md) | Configuration keys, memory/TP/context/speculation tuning, HTTP & WS API reference, operations |
| [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) | Multi-model fleet serving, parking/eviction, pools, hot reload |
| [`docs/DOCKER.md`](docs/DOCKER.md) | Docker image, compose files, `docker run` flags, custom builds |
| [`docs/PREPARING_YOUR_RIG.md`](docs/PREPARING_YOUR_RIG.md) | Bare-metal setup guide for a multi-GPU AMD Linux host |
| [`docs/TOOLS.md`](docs/TOOLS.md) | CLI tools (`rad-convert`, `rad-info`, `rad-kbench`, `rad-tune`, `rad-sidecar`, `rad-yaml`, etc.) and recipe syntax |
| [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md) | Supported model plugins, geometry and per-family notes |
| [`docs/PLUGIN.md`](docs/PLUGIN.md) | Writing kernel, architecture and quantiser `.so` plugins (ABI 53) |
| [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) | Contributor guide, layout and build conventions |
| [`docs/OPS.md`](docs/OPS.md) | Machine-checked op schema contract between arch plugins and kernel libraries |
| [`docs/KERNELS.md`](docs/KERNELS.md) | Kernel libraries and running `rad-kbench` verification/benchmarks |
| [`docs/DIAGNOSE.md`](docs/DIAGNOSE.md) | Built-in `diagnose` self-measurement and `--autodiagnose` verification modes |
| [`docs/DISAGG.md`](docs/DISAGG.md), [`docs/CPU-TAIL.md`](docs/CPU-TAIL.md) | Disaggregated prefill/decode pools and CPU-tail expert execution |
| [`docs/QWEN4-35B.md`](docs/QWEN4-35B.md) | Qwen4-35B-A3B conversion, calibration, DFlash2 and serving guide |
| [`docs/IQR.md`](docs/IQR.md), [`docs/MOE-W4.md`](docs/MOE-W4.md) | Low-bit quantisation formats (IQR-V1..V4, W4/W5/W6 MoE experts) |
| [`docs/KV-STREAMING.md`](docs/KV-STREAMING.md), [`docs/QSA.md`](docs/QSA.md), [`docs/YARN.md`](docs/YARN.md) | Long-context subsystems (host-streamed KV, QSA, YaRN) |
| [`docs/TP3.md`](docs/TP3.md), [`docs/LORA-ROTATED.md`](docs/LORA-ROTATED.md) | Arbitrary-world-size tensor parallelism (TP3/TP4) and rotated-trunk LoRA |
| [`spec.md`](spec.md) | Engine architecture specification |

---

## License

[Apache-2.0](LICENSE), copyright Deadcode and the radiance contributors. Keep [`NOTICE`](NOTICE) with any copy or derivative. Model weights retain their respective upstream licenses. The Docker image includes third-party libraries under their own licenses (listed in `/usr/share/doc/THIRD-PARTY` inside the image).
