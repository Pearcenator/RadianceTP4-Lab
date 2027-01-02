# RadianceTP4-Lab (Unofficial 4x R9700 TP4 Lab)

> **Personal lab fork** of [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) — **not** an official Radiance repository.
>
> Everything here is tuned and verified on a **4x AMD Radeon AI PRO R9700 (128 GiB VRAM, `gfx1201`, ROCm 10.1 / Clang 24, 210 W / 0 mV, 256 GiB host RAM)** setup. The goal of this repo is to test TP4 optimizations, publish reproducible configs for anyone running a similar 4x R9700 box, rebase onto each new upstream Radiance release, and upstream clean fixes back into main Radiance. Currently based on **Radiance v2.14.0** (`9de96b5f`, **ABI 54**).

> [!IMPORTANT]
> **4x R9700 TP4 Stability & Speed Preflight (check before running DeepSeek V4.1 or Mistral Flash):**
> - **Use stock `0 mV` voltage (no undervolt).** Even small undervolts (`-30 mV` to `-70 mV`) that look fine on smaller models can trigger silent GEMM errors or random-card GPU hangs (`MES REMOVE_QUEUE`) under sustained DeepSeek V4.1 TP4 load. Keep power capped at `210 W` (or stock) at **`0 mV`**.
> - **Disable GPU runtime PM & set passthrough IOMMU at boot:** add `iommu=pt amdgpu.runpm=0` to your kernel boot parameters so cards stay `power/control = on` instead of dropping into deep idle between chats and wedging on wake.
> - **Verify no card dropped to PCIe `x1` (`x8` or `x16` is fine):** standard bifurcated `x8/x8/x8/x8` boards work great, but a single loose riser or BIOS bug training one card down to `x1` cuts TP4 decode and prefill by ~3x. Check live with `lspci -d 1002: -vv | grep -E "VGA|Display|LnkSta:"`.
> - **Memory pinning, swap & compaction:** pass `--ulimit memlock=-1` to Docker/Podman, disable swap (`swapoff -a`), and set **`sudo sysctl -w vm.compact_unevictable_allowed=0`** (persist in `/etc/sysctl.d/99-radiance.conf`) so Linux compaction does not stall all four GPUs for seconds when 80–230 GiB of host RAM is pinned.
> - **Do not set `RADIANCE_ENGRAM_READER=hybrid` on NF4 Engram builds:** `hybrid` only supports **FP8 (`E4M3`/`E8M0`)** Engram (`fp8engram` / Flagship). On **NF4 Engram** (`nf4engram` / Compact) or mixed multi-model servers, leave `RADIANCE_ENGRAM_READER` unset (`mapped`) or `libavx` will stop startup with `RAD_E_UNSUPPORTED`.
> - **DeepSeek V4.1 concurrency & prefix reuse:** cap concurrency at **`c=4`** (`max-num-seqs: 4`; avoid `c=8`/`c=16` runs on tiered MoE) and keep **`checkpoint-interval: 16384`** with **`prefill-span: 1`** (avoid `65536`, which leaves a 16,384-token tail-snapshot dead zone above `262,144` that looks like a 256K prefix cache limit).
> - **Hit a hang, slow prefill, or startup error?** See **[Field Troubleshooting & Host Tuning in `TP4-LAB.md`](TP4-LAB.md#field-troubleshooting--host-tuning-lessons-from-live-tp4-rigs)**.

## Uncensored DeepSeek V4.1 Control Vectors (GLP v3 + DSpark)

> [!TIP]
> **Full DSpark Speed, Zero Model Reload, `0%` Stock Speed Penalty:** `RadianceTP4-Lab` lets you serve stock `deepseek-v4.1-flash-compact` and `deepseek-v4.1-flash-compact:uncensored` from the exact same loaded weights (`150–159 tok/s` steered vs `~57 tok/s` without DSpark, `~0.84 MiB`/card VRAM, salted KV cache isolation) with 3 lines in your YAML.
>
> **[Read the 3-step setup guide (`docs/DEEPSEEK-CONTROL-VECTORS.md`)](docs/DEEPSEEK-CONTROL-VECTORS.md)**

<!-- RECENT-HIGHLIGHTS:START -->
## Recent Highlights

_Significant engine, preset, and benchmark updates auto-synced from [`docs/highlights.json`](docs/highlights.json) onto both this README and the [interactive dashboard](https://pearcenator.github.io/RadianceTP4-Lab/) · updated Jan 2, 2027 · 2:30 p.m. CST._

- **Jan 2, 2027** (`Stability`) — **Critical Fix: DeepSeek V4.1 c2+ Sparse Indexer Rank-Split Corruption (ds41_index_score_decode_mv)** (`Fixes c2+ tool-call loss · Clamps row0 in decode_mv · Bit-exact r4d_selftest · Zero speed regression`): Fixed a critical silent accuracy regression affecting DeepSeek V4.1 at concurrency c >= 2 past 4K–8K context (and c=1 past 16K–32K): ds41_index_score_decode_mv ignored row0 on rank_split slices and iterated global cu_seqlens indices, scoring ranks 1–3 against Sequence 0's block table and writing -inf past the local score slice. Clamped sequence row ranges to [row0, row0 + M) with new bit-exact multi-seq rank_split GPU selftests.
- **Jan 2, 2027** (`Engine`) — **DeepSeek V4.1 GLP Control Vectors with DSpark Speculative Decode, Post-Fold Quant Fix & Cold Variant Discovery** (`150-159 tok/s steered · 164 tok/s stock (0% loss) · 29-layer quant fix · Cold :variant listing`): Enabled DeepSeek V4.1 GLP v3 control vectors alongside DSpark speculative decoding while fixing three audit-found bugs: post-fold fused conn_hq quantization across layers 2..31, stock CED preservation when control-vector is off, and cold fleet /v1/models discovery for :variant IDs. Verified live on 4x R9700 with mixed stock and :uncensored batches running concurrently at zero stock speed loss. Setup guide: docs/DEEPSEEK-CONTROL-VECTORS.md.
- **Jan 2, 2027** (`Stability`) — **Issue #68 & #41 Fixes: 8K-Chunk CED Arena Bounds, lane1_release Tape Fix & TP2 MoE KW=2 Guard** (`Fixes Issue #68 · Fixes AQL_CHAIN=0 crash · TP2 KW=2 guard (#41) · ROCm 7.1 header fix`): Fixed three community-reported engine bugs: bounded DeepSeek V4.1 rank_split() against the active 4096-row arena level on 8K-chunk CED prefills (Issue #68), fixed a Ctx::lane1_release() parallel tape_keys_ desync that crashed DSpark under RADIANCE_AQL_CHAIN=0 (Issue #41), gated MoE IQR KW=2 against TP2 down-projection over-splitting, and restored ROCm 7.1 header builds.
- **Jan 2, 2027** (`Engine`) — **Community PRs #36, #45, #58 & #60: Hy4.1 Wave 20-25, DS41 IQ4_NL WMMA & TP2 Fused Collectives** (`4 PRs merged · 0 scalar violations · 2-rank & Hy4.1 GPU verified · ABI 54 preserved`): Merged four silicon-verified community PRs from goodman-b: Hy4.1-Flash opt-in Wave 20-25 speedups (PR #36), DS41 GG_IQ4_NL BF16 WMMA and SDMA host-expert staging (PR #45), TP2 2-rank fused ar_mhc_post_collapse_rmsnorm and ar_gather_rmsnorm_had_quant_i8g (PR #58), and TP2 fused iHC junction ar_rmsnorm_ihc_junction_2rank (PR #60).
- **Jan 2, 2027** (`Speed`) — **Overnight Waves 1-4 Production Lock-In: 109.3 tok/s Decode (+10.4), c=4 155.5 tok/s, 67 s Load & GHCR Image** (`109.3 tok/s (+10.5%) · c=4 155.5 (51/lane) · Load 67 s (-27 s) · KLD +0.000000`): Shipped the full Waves 1-4 production container (ghcr.io/pearcenator/radiance-tp4-lab:latest, ROCm 10.1.0-full, ABI 54), lifting DeepSeek V4.1 Compact weighted decode from 98.9 to 109.3 tok/s across every category, c=1 from 89.5 to 98.0 tok/s, c=4 from 149.5 to 155.5 tok/s (51.0 tok/s per lane), and cutting cold load from 94.2 s to 67.0 s with zero native-reference KLD drift.
- **Jan 2, 2027** (`Engine`) — **Wave 4: Thinking-Budget Safeguards, Nano 512K Distributed SDSA & Automated KLD/A-B Tooling** (`Nano 512K dist SDSA · Zero answer starvation · KLD/AB gate scripts · 231/231 tests`): Enforced thinking_budget=0 for off-efforts on models without a native template off switch and reserved at least one-third of max_tokens for answers and tool calls, extended MistralLarge5 distributed TP4 sparse attention from 256K to 512K context, and shipped native-reference KLD and 210 W BetterBench A/B gate scripts plus gfx1201 platform advisories.
<!-- RECENT-HIGHLIGHTS:END -->

## Active Production Models & Verified Configs

[![RadianceTP4-Lab Production Model Decode and Prefill Benchmarks](docs/benchmarks/summary.svg?v=20270102T143703Z-0cb4d908)](https://pearcenator.github.io/RadianceTP4-Lab/)

**[Open Interactive Benchmark Dashboard (filter by model, decode/prefill curves, and history over time)](https://pearcenator.github.io/RadianceTP4-Lab/)** · Raw ledger: [`docs/benchmarks/history.json`](docs/benchmarks/history.json)

<!-- BENCHMARKS-TABLE:START -->
Measured on **Radiance v2.14.0 + TP4-Lab Waves 1-4 + c2+ Sparse Indexer Fix + GLP+DSpark (ABI 54)** (`BetterBench v26.12.2.2`, `210 W / 0 mV` per card, `tp-wire: exact`, PCIe 4.0 x16 root ports; auto-synced from [`docs/benchmarks/history.json`](docs/benchmarks/history.json) via [`scripts/record_benchmark.py`](scripts/record_benchmark.py) · updated Jan 2, 2027 · 8:37 a.m. CST):

| Model | Role / Quant | Container / Weights | Native Mean KLD (Top-1) | Weighted Decode | Prefill 64K | Concurrency (c4 / c8) | Code / Reasoning | TTFT p50 | Notes / Required Env | TP4 Config |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **Qwen 4 35B OpenCast** | 35B-A3B MoE (`IQ6R` + MTP-11 + OpenCast `v5.8b`, `all_vram`, `bf16` KV) | Local IQ6R + `.ocast` v5.8b (or [StillDeadcode IQ8R-RTN](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn)) | _TBD_ | **454.2 tok/s** | **14,036 tok/s** | c4 860 / c8 1202 | 485.4 / 393.4 | 31 ms | 5p (`4K/48G/tip-only`, exact BF16 hyper-connections), `p99 12.0 ms`, `19.57 GiB` KV *(Dec 28 run predates exact-HC update)* | [`configs/tp4-qwen4-35b-opencast.yaml`](configs/tp4-qwen4-35b-opencast.yaml) |
| **Mistral Nano 95B** | 95B-A7B latent MoE (`IQ8R` `4.71 bpw`, `all_vram`, MTP-4, `8×512K` `bf16` KV) | [Pearcenator/NemoChonk-Nano-95B-IQ8R-4.71bpw-Radiance](https://huggingface.co/Pearcenator/NemoChonk-Nano-95B-IQ8R-4.71bpw-Radiance) (or [StillDeadcode IQ8R-RTN](https://huggingface.co/StillDeadcode/mistral-5-nano-iq8r-rtn)) | `0.0081`* *(re-verify)* | **377.5 tok/s** | **12,785 tok/s** | c4 747 / c8 944 | 392.7 / 326.7 | 41 ms | 5p Dec 28 (`bf16` KV, Hero #549 prefetch + GDP route-ahead, `8×512K`), `p99 9.1 ms`, `c=8 943.6` | [`configs/tp4-nemochonk-nano-allvram.yaml`](configs/tp4-nemochonk-nano-allvram.yaml) |
| **Qwen 3.8 Flash Next** | MoE (`IQR-V4`, 114 GiB, `all_vram`, `bf16` KV) | [StillDeadcode/qwen3.8-next-flash-iqr-v4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) | _TBD_ | **333.7 tok/s** | **7,716 tok/s** | c4 602 / c8 799 | 364.9 / 278.4 | 52 ms | 5p (`4K/n9`, `prefill-span: 4`, `tip-only`, `bf16` KV), `p99 14.9 ms`, `c=8 799.4` *(Dec 28 run predates bf16 KV switch)* | [`configs/tp4-qwen38-flash-next.yaml`](configs/tp4-qwen38-flash-next.yaml) |
| **Muse Glimmer 1.5 30B** | 30B multimodal (`IQ8R`, `all_vram`, DFlash2-15 + coupling, `bf16` KV) | [Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance) | _TBD_ | **272.1 tok/s** | **5,359 tok/s** | c4 546 / c8 697 | 249.4 / 246.8 | 90 ms | 5p Dec 27 (PR #24 + Keptn #558 prefetch + `sample_topk`, `thr_sp=512`, RAM vision tower), `p99 21.8 ms`, `c=8 697.4` | [`configs/tp4-muse-glimmer-1.5.yaml`](configs/tp4-muse-glimmer-1.5.yaml) |
| **Hy4.1 Flash** | 220B MoE + Engram + DFly2.1 (`4.66 bpw` IQR-V4 `v2`, 165 GB, `bf16` KV) | [Pearcenator/HY4.1-Flash-IQR-4.66bpw-Radiance](https://huggingface.co/Pearcenator/HY4.1-Flash-IQR-4.66bpw-Radiance) | `0.0103`* *(re-verify)* | **185.6 tok/s** | **6,076 tok/s** | c4 346 / c8 441 | 199.9 / 164.8 | 53 ms | 5p (`spec=5`, `mb=8k`, `hp=24576`, exact BF16 indexer + `bf16` KV; Dec 28 speed run predates exact+bf16 switch), `p99 16.6 ms`, `non-DSA-flip KLD ~0.0103` (`97.9%` Top-1; `64K sparse-DSA 0.07703` under old `i8` KV — re-verify queued) | [`configs/tp4-hy41-flash.yaml`](configs/tp4-hy41-flash.yaml) |
| **Mistral Flash 422B v2** | 422B-A24B latent MoE (`IQ3R-4R` `3.60 bpw`, `0% u2`, 173.6 GB, `4×256K` `bf16` KV) | [Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-4R-3.60bpw-Radiance](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-4R-3.60bpw-Radiance) | **`0.0114`** (96.6%) | **147.8 tok/s** | **4,509 tok/s** | c4 279 / c8 332 | 153.8 / 126.8 | 105 ms | 20p Dec 29 (`copyless-residents`, `4×256K` `bf16` KV; separate `1M 8-lane` streaming preset), `p99 23.5 ms`, `c=4 279.3`, `c=8 332.3` | [`configs/tp4-nemochonk-flash-3.60bpw-256gb.yaml`](configs/tp4-nemochonk-flash-3.60bpw-256gb.yaml) / [`1M Streaming`](configs/tp4-nemochonk-flash-1m-8lane-256gib.yaml) / [`TP2 192G`](configs/tp2-nemochonk-flash-192gib.yaml) |
| **Hemmingway 1.5** | 27B human-prose fine-tune (`IQ4R-S`, 15 GB, TP2 `all_vram`, `bf16` KV) | [gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq](https://huggingface.co/gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq) | _TBD_ | **133.1 tok/s** | **3,078 tok/s** | — | 127.4 / 110.6 | 87 ms | TP2 `all_vram` with adaptive MTP-5 & `bf16` KV (retained for human-sounding prose) | [`configs/tp4-hemmingway-1.5.yaml`](configs/tp4-hemmingway-1.5.yaml) |
| **DeepSeek V4.1 Compact 2.48 bpw** *(default live)* | 763B MoE + MLA + RAM NF4 Engram (`2.48 bpw` IQR, `0% down=u2`, 298.6 GB, `4×512K`) | [Pearcenator/DeepSeek-V4.1-Flash-1214-Compact-IQR-2.48bpw-Radiance](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-Compact-IQR-2.48bpw-Radiance) | **`0.0266`** (95.5%) | **109.3 tok/s** | **5,950 tok/s** | c4 156 | 116.6 / 82.5 | 223 ms | 20p Jan 1 (`4×512K`, `PACK_KV=global`, `COARSE_MAPPED=1`, `PREFILL_PIPE=1`, RAM `nf4` Engram, `61 s` load), `c=4 149.5` (`46.3/lane`), Wave 1–3 KLD delta `+0.000002` | [`configs/tp4-ds41-v3-compact-256gib.yaml`](configs/tp4-ds41-v3-compact-256gib.yaml) / [21-rig matrix](configs/ds41-v3-compact/tp4-ds41-128gib.yaml) |
| **DeepSeek V4.1 Flagship 3.19 bpw** | 763B MoE + MLA + Lossless FP8 Engram (`3.19 bpw` IQ3R-4R, `0% u2`, 439.3 GB, `4×512K`) | [Pearcenator/DeepSeek-V4.1-Flash-1214-IQ3R-4R-3.19bpw-Radiance](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-IQ3R-4R-3.19bpw-Radiance) | **`0.0126`** (96.9%) | **60.2 tok/s** | **4,123 tok/s** | c4 79 | 61.8 / 49.9 | 432 ms | 20p Jan 1 (`4×512K`, `PACK_KV=global`, `COARSE_MAPPED=1`, `PREFILL_PIPE=1`, disk FP8 Engram, `49 s` load), `c=4 78.8` (`23.1/lane`) | [`configs/tp4-ds41-v3-flagship-256gib.yaml`](configs/tp4-ds41-v3-flagship-256gib.yaml) / [21-rig matrix](configs/ds41-v3-flagship/tp4-ds41-256gib.yaml) |
<!-- BENCHMARKS-TABLE:END -->

<!-- UPSTREAM-PRS:START -->
## Upstream PRs Carried Here (Not Yet in Base Radiance)

Base upstream release: **[Radiance `v2.14.0`](https://codeberg.org/StillDeadcode/radiance/src/tag/v2.14.0)** (`9de96b5f`, ABI `54`). Carrying **11** upstream PRs (3 open, 8 closed).

| Upstream PR | Author | Area | What It Adds | Live Upstream Status |
| --- | --- | --- | --- | --- |
| [#1645](https://codeberg.org/StillDeadcode/radiance/pulls/1645) | gostar | libr4d / Pixtral Vision | Sweep all M bands per N-tile for M>=2048 in gemm_bf16_nt_tiled | Closed upstream (review) |
| [#1581](https://codeberg.org/StillDeadcode/radiance/pulls/1581) | Pearcenator (vick2djax) | DSpark / DeepSeek | Truncate DSpark post-backbone head, top-k, and walk to draft-depth-max | Closed upstream (review) |
| [#1430](https://codeberg.org/StillDeadcode/radiance/pulls/1430) | Pearcenator (vick2djax) | DeepSeek V4.1 / Scheduler | History-end chat snapshots, helper-thread Engram gather-ahead, and checkpoint-guarded CED prefill skip | Closed upstream (review) |
| [#1537](https://codeberg.org/StillDeadcode/radiance/pulls/1537) | gostar | TP4 Collectives | all_reduce2: pack two messages through one exact TP4 collective | Closed upstream (review) |
| [#1561](https://codeberg.org/StillDeadcode/radiance/pulls/1561) | ErikBAndersen | Engine / Offloaded Prefill | Choose prefill chunk size from host-tiered expert traffic with mid-chunk resume checkpoints | Closed upstream (review) |
| [#1493](https://codeberg.org/StillDeadcode/radiance/pulls/1493) | ErikBAndersen | Engram / Host Pinning | Pin the n-gram table's host copy alongside its disk read | Closed upstream (review) |
| [#1495](https://codeberg.org/StillDeadcode/radiance/pulls/1495) | meeow | Muse Glimmer / libr4d | Extend gemm_i8a8_multi_m16 to group=256 (IQ8R) and fuse Q+gate+K+V | Open upstream |
| [#1590](https://codeberg.org/StillDeadcode/radiance/pulls/1590) | demilenos | Prefix Cache | Prefer keeping checkpoints needed by queued text requests | Closed upstream (review) |
| [#1703](https://codeberg.org/StillDeadcode/radiance/pulls/1703) | meeow | libr4d / Prefill Grids (w4a8 remainder) | 1D prefill GEMM grid flattening in r4d_gemm_w4a8_prefill.hip (qsa_score/8a8_prefill/gemm_iqr merged in v2.14.0) | Closed upstream (review) |
| [#1685](https://codeberg.org/StillDeadcode/radiance/pulls/1685) | meeow | libr4d / DSA Indexer | 4x-reuse dsa_token_score8 with NT K-cache loads and 8-wave double-buffered tiled prefill | Open upstream |
| [#1765](https://codeberg.org/StillDeadcode/radiance/pulls/1765) | StillDeadcode | Core / Shared Prefix Cache | Shared prefix cache across engines (--prefix-cache-shared) and rad-pshare tool | Open upstream |

**Lab-only stacks not yet PR'd upstream:**
- **Native Apache-2.0 ktq_eblock Lossless BF16 Engram Codec:** Ported Dyluhn/ktquant PR #485 lossless 11-bit BF16 Engram block codec natively into libavx (embed_lookup_eblock), libquant (ktq_eblock), hyv4flash, and deepseek41 (PRs #86-#87)
- **DeepSeek V4.1 TP4 Stack (Compact 2.48 bpw & Flagship 3.19 bpw):** NF4 device-direct Engram with transient m.embd, per-n_seqs DraftConf StepCost isolation, u1_pack10, fused ar_mhc_pcn_hq_tail, swiglu_clamped_had_quant_i8g, pitched-Y gemm_i8a8, 16 MiB weight prefetch, CHAIN_MAX_ROWS=64, PR #47A <16 KiB register-cached sparse top-k, disk-Engram rank-skew & 45 s AR spin-deadline fix, system-scope mover dma_after_ L2 release, RADIANCE_DS41_PACK_KV=global, and opt-in RADIANCE_DS41_EFFORT_TIERS=1
- **NemoChonk / Mistral Flash TP4 Super-Optimizations & Stability Guards:** Fused wres_write_read_rmsnorm_had_quant_i8g (toggleable via RADIANCE_ML5_WRN_FUSE=0|1), Wave 1C group=128 ar_rmsnorm_had_quant_i8g_4rank, PR #48 4-rank gather-AR-RMSNorm-Had-Quant (with single-gather ye cache and nbw<=8 cap), PR #50 zero-scratch r4d_ar_wres_word, multi-width MoE with parts>=2 dead-WG early-exit and narrow-cohort stride fix, #1515 router_fuse guard, 6 TP4 safety guards on ar_wres_write_4rank, PR #46A AQL cross-lane BARRIER=1, and GPU-completion-aware g_card_aux_sig auxiliary-stream barrier guard (GitHub Issue #38)
- **Lab Plugins, Configs & Benchmark Dashboard:** 21-rig DeepSeek V3 Compact & Flagship matrices + 9-model TP4/TP2 verified configs (incl. PR #40 tp2-hy41-flash.yaml), tools/ds41_presets.py, plugin/glm (Hy4), out-of-tree OpenCast v2 ABI 54 build support (hc=3/CAST trailing-row taps), YAML/radisa CI checks, live Codeberg PR tracker, and interactive BetterBench dashboard

_Auto-checked via `git ls-remote` + authenticated Codeberg API on Jan 1, 2027 at 2:41 PM CST via [`scripts/sync_upstream_prs.py`](scripts/sync_upstream_prs.py) (manifest: [`docs/carried_prs.json`](docs/carried_prs.json))._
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
  ./build/bin/radiance --config configs/tp4-qwen4-35b-opencast.yaml
```

> **ABI note:** `RAD_ABI_VERSION` is `54`. Build `radiance`, in-tree plugins (`build/radiance_home/kernels/*.so`), and any out-of-tree plugin (such as v2 `opencast.so`) against the same checkout.

### DeepSeek V4.1 Uncensored Control Vectors (GLP v3 + DSpark)

Serve both stock `deepseek-v4.1-flash-compact` and zero-reload `deepseek-v4.1-flash-compact:uncensored` at full DSpark speculative speed (`150–159 tok/s` steered, `0%` stock speed penalty, `~0.84 MiB`/card VRAM, salted KV isolation) with a 3-line YAML addition. See the full setup guide in **[`docs/DEEPSEEK-CONTROL-VECTORS.md`](docs/DEEPSEEK-CONTROL-VECTORS.md)**.

### Docker / GHCR (4x R9700 Lab Image)

```sh
docker pull ghcr.io/pearcenator/radiance-tp4-lab:latest
docker run --rm -it --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined --ipc=host \
  -p 11437:11437 \
  -v /srv/models:/models:ro \
  -v "$PWD/configs:/configs:ro" \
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

Full hardware notes, [`v2.13.0` merge notes](docs/merges/2026-12-23-v2.13.0.md), OpenCast v2 ABI 54 plugin build steps, optimization queue, and automatic release/README sync policy live in **[`TP4-LAB.md`](TP4-LAB.md)**, **[`docs/OPTIMIZATION_QUEUE.md`](docs/OPTIMIZATION_QUEUE.md)**, and **[`docs/NEMOCHONK.md`](docs/NEMOCHONK.md)**. Upstream Radiance documentation follows below.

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
cp -r radiance/deploy ~/radiance-deploy && cd ~/radiance-deploy/compose
cp .env.example .env && chmod 600 .env
```

In `.env`, set `RADIANCE_API_KEY` to a random string of your own (`openssl rand -hex 32`), `RADIANCE_MODELS` to the absolute path of your models directory, and `RADIANCE_UID`, `RADIANCE_GID`, `RENDER_GID` and `VIDEO_GID` as the comment there shows; Compose refuses to start without a key or the two device groups. Put a first model in that directory (here `~/models/rad`) and start the server:

```sh
mkdir -p ~/models/rad
curl -L -C - -o ~/models/rad/minicpm5-2b-iq8r.rad \
  https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r/resolve/main/minicpm5-2b-iq8r.rad   # 3.3 GB
docker compose -f tp2.yaml up -d     # tp1.yaml for 1 card, tp2.yaml for 2, tp4.yaml for 4
```

Each compose file serves multiple models behind one port, loading and swapping them on demand ([`docs/MULTIMODEL.md`](docs/MULTIMODEL.md)). Edit the matching `tp*.radiance.yaml` to keep only the models you have. See [`docs/DOCKER.md`](docs/DOCKER.md) for standalone `docker run` and custom `docker/build.sh` targets.

Send a request, or open the web dashboard at `http://localhost:8000/`. `model` is an entry's name under `models:` in the `tp*.radiance.yaml`, not the container's file name; `minicpm5-2b` is in every one but `tp4.radiance.yaml`:

```sh
KEY=$(grep ^RADIANCE_API_KEY= .env | cut -d= -f2-)
curl -s localhost:8000/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5-2b","messages":[{"role":"user","content":"hi"}],"max_tokens":50}'
```

---

## Build from Source

Requires Linux, git, CMake 3.21+ (3.25+ for the `ctest --preset` commands [below](#test)), Ninja, and C++20 (tested with the `clang` shipped in ROCm 10.1; ROCm 7.2 is also supported; set `ROCM_PATH` if not `/opt/rocm`).

```sh
git clone https://codeberg.org/StillDeadcode/radiance.git && cd radiance
./build.sh                                                 # build for attached GPUs + fast tests
./build.sh --no-hip                                        # host CPU backend only
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'   # cross-compile for specific targets
```

> **Kernel speed:** with ROCm 10.1's stock compiler (LLVM 24) a source build compiles its device kernels with VOPD pairing off, so they can run slower than the Docker image's. See the [ROCm 10.1 note](docs/GUIDE.md#from-source) before comparing timings.

To install, set `-DCMAKE_INSTALL_PREFIX=/opt/radiance` at initial configure time and run `cmake --install build`. (The compiled-in plugin search path comes from that prefix; from a build tree, set `RADIANCE_HOME=$PWD/build/radiance_home`.)

Create a `radiance.yaml` (see [`docs/GUIDE.md`](docs/GUIDE.md) and [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) for all keys):

```yaml
server:
  port: 8000
models:
  minicpm5-2b-iq8r:
    model: StillDeadcode/minicpm5-2b-iq8r   # local .rad, HF checkpoint dir, or HF repo id (fetched with curl and jq)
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
| **Image Upscalers** (`/v1/images/edits`) | ESRGAN, RealPLKSR, DAT, Kandinsky ImageSR 2.0 & Flash, SeedVR2 3B & 7B (clips too, through `/v1/videos`) | `rad-convert` (`data/recipes/*{esrgan,realplksr,dat,kandinsky-imagesr,seedvr2}*.recipe`) |
| **Subject Masks** (`/v1/images/mask`) | U^2-Net (u2netp, u2net), IS-Net, BEN2 | `rad-convert` (`data/recipes/u2net-bf16.recipe`, `ben2-bf16.recipe`) |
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
