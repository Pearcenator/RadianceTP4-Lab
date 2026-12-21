# Radiance TP4 Lab (`Pearcenator/RadianceTP4-Lab`)

> **Unofficial personal lab fork** of [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) targeting a **4x AMD Radeon AI PRO R9700 (128 GiB VRAM, `gfx1201`)** tensor-parallel (TP4) setup.
>
> This is **not** an official upstream Radiance repository. Everything here is developed with the intent to upstream proven fixes and optimizations back into main Radiance, and this branch is rebased onto each new upstream Radiance release (currently **v2.11.0**, commit `127f1647`, **ABI 52**).

## Hardware Baseline

- **GPUs:** 4x AMD Radeon AI PRO R9700 32 GiB (`gfx1201`, 64 CUs each, 128 GiB total VRAM)
- **Power / Clocks:** 210 W power cap per card, -70 mV undervolt, PCIe Gen 4/5 x16
- **Host RAM:** 256 GiB DDR5 (used for `expert_tiered` pinned host pools and DeepSeek V4.1's 103 GiB Engram n-gram page cache)
- **Software:** ROCm 7.2 (`rf-build-env:7.2-openblas` for builds/tests, `rf-build-env:7.2-ffmpeg` for serving), BetterBench v26.12.2.2

## Active Production Models (9 Models, Unified v2.11.0 Build)

All 9 production models were verified end-to-end on this unified v2.11.0 + DS41 V2 Wave 7C build (`BetterBench v26.12.2.2`, 210 W / -70 mV per card; DeepSeek V2 verified at 20 passes/cat, `temp 1.0`; Hy4 Flash AR from `0.6.1`):

| Model | Role / Quant | Container / Weights | Weighted Decode | Code / Reasoning | Update p99 | TTFT p50 | Primary Config |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **Qwen 4 35B OpenCast** *(default live)* | 35B-A3B MoE (`IQ6R`, MTP-11, OpenCast v5.8b) | Local IQ6R + `.ocast` v2 (or [StillDeadcode IQ8R-RTN](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn)) | **461.9 tok/s** | 493.0 / 414.7 | 11.3 ms | 29 ms | [`configs/tp4-qwen4-35b-opencast.yaml`](configs/tp4-qwen4-35b-opencast.yaml) |
| **Mistral Nano 95B** | 95B-A7B latent MoE (`IQ8R`, `all_vram`, MTP-4) | [StillDeadcode/mistral-5-nano-iq8r-rtn](https://huggingface.co/StillDeadcode/mistral-5-nano-iq8r-rtn) or [Pearcenator TP4 RAD](https://huggingface.co/Pearcenator/NemoChonk-Nano-95B-IQ8R-Head-TP4-RAD) | **348.3 tok/s** | 361.4 / 317.7 | 8.2 ms | 35 ms | [`configs/tp4-nemochonk-nano-allvram.yaml`](configs/tp4-nemochonk-nano-allvram.yaml) |
| **Qwen 3.8 Flash Next** | MoE (`IQR-V4`, 114 GiB, `all_vram`, i8 KV) | [StillDeadcode/qwen3.8-next-flash-iqr-v4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) | **313.5 tok/s** | 291.9 / 266.0 | 14.8 ms | 50 ms | [`configs/tp4-qwen38-flash-next.yaml`](configs/tp4-qwen38-flash-next.yaml) |
| **Muse Glimmer 1.5 30B** | 30B multimodal (`IQ8R`, `all_vram`, DFlash2-15, i8 KV) | [Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance) | **258.8 tok/s** | 243.9 / 273.3 | 21.1 ms | 84 ms | [`configs/tp4-muse-glimmer-1.5.yaml`](configs/tp4-muse-glimmer-1.5.yaml) |
| **Hy4 Flash Auto Router** | 220B MoE (`IQR-V4`, 141 GiB, CAST v3 `hy4:auto`) | Local `hy4-flash-iqr-v4-np.rad` + CAST v3 GGUF | **193.9 tok/s** | 207.9 / 164.2 | 17.7 ms | 52 ms | [`configs/tp4-hy4-flash-ar.yaml`](configs/tp4-hy4-flash-ar.yaml) |
| **ERNIE 5.5 Flash Preview** | MoE (`IQ8R` + `IQR-V4`, 121 GiB, DSpark-7) | Local `ernie55-u21.rad` (or [gostar77 IQ8R + DSpark](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance)) | **158.1 tok/s** | 176.3 / 148.0 | 32.1 ms | 87 ms | [`configs/tp4-ernie55-flash.yaml`](configs/tp4-ernie55-flash.yaml) |
| **Mistral Flash 422B** | 422B-A24B latent MoE (`IQ3R`, 3.52 bpw, 176 GiB, MTP-3) | [Pearcenator/NemoChonk-Flash-422B-IQ3R-RAD](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-IQ3R-RAD) | **139.0 tok/s** | 142.6 / 128.6 | 22.3 ms | 139 ms | [`configs/tp4-nemochonk-flash-256gib.yaml`](configs/tp4-nemochonk-flash-256gib.yaml) |
| **Hemmingway 1.5** | 27B fine-tune (`IQ4R-S`, 14 GiB, TP2 `all_vram`) | [gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq](https://huggingface.co/gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq) | **133.1 tok/s** | 127.4 / 110.6 | 26.2 ms | 87 ms | [`configs/tp4-hemmingway-1.5.yaml`](configs/tp4-hemmingway-1.5.yaml) |
| **DeepSeek V4.1 Flash 1214 V2** | MoE + MLA + RAM Engram + MXFP4 DSpark (`1.83 bpw` IQR-V4, 236.1 GiB) | [Pearcenator/DeepSeek-V4.1-Flash-1214-IQR-V4-1.83bpw-RAD](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-IQR-V4-1.83bpw-RAD) | **125.4 tok/s** | 123.9 / 100.5 | 25.3 ms | 114 ms | [`configs/tp4-ds41-256gib.yaml`](configs/tp4-ds41-256gib.yaml) |

### Required Runtime Environment Variables

- **Qwen 4 35B OpenCast:** `OPENCAST_BUNDLE=/path/to/control-vector.ocast` and `RADIANCE_HC_QUANT_E4M3=1` (halves HyperConnection mixing weight bandwidth on `gfx1201`).
- **Qwen 3.8 Flash Next:** `RADIANCE_HC_QUANT_E4M3=1`.
- **DeepSeek V4.1 Flash 1214 V2:** Zero manual env vars required (`PREFETCH_KB=16384`, `CHAIN_MAX_ROWS=64`, `DEC_MAP_MIN=64`, `ENGRAM_AHEAD`, `EP_BALANCE`, CED skip, and automatic `CONF_HEAD` are all default-ON; set `=0` to opt out). Optional `RADIANCE_DS41_EFFORT_TIERS=1` (or YAML `reasoning-effort-map: "low=25,medium=50,high=75,max=100"`) maps UI effort buttons to distinct thinking tiers.
- **ERNIE 5.5 Flash Preview:** Runs stock v2.11.0 DSpark (`draft-expert-placement: auto`, `host-pool-mib: 36864`). The earlier v2.10.1 PR #1236 branch (`pearce/ernie-r2101`, coupled DSpark + RDNA4 WMMA HCA/DSA/mHC, 190.6 tok/s) is not yet ported onto v2.11.0.

## Shipped TP4 Configs (`configs/tp4-*.yaml`)

All 15 TP4 presets are validated with `python3 scripts/check_radiance_yaml.py configs/tp4*.yaml`. Edit `model:`, template, control-vector, and `draft-vocab:` paths before starting.

- **Qwen / OpenCast:** [`configs/tp4-qwen4-35b-opencast.yaml`](configs/tp4-qwen4-35b-opencast.yaml), [`configs/tp4-qwen38-flash-next.yaml`](configs/tp4-qwen38-flash-next.yaml), [`configs/tp4-hemmingway-1.5.yaml`](configs/tp4-hemmingway-1.5.yaml)
- **Hy4 / ERNIE / Muse:** [`configs/tp4-hy4-flash-ar.yaml`](configs/tp4-hy4-flash-ar.yaml), [`configs/tp4-ernie55-flash.yaml`](configs/tp4-ernie55-flash.yaml), [`configs/tp4-muse-glimmer-1.5.yaml`](configs/tp4-muse-glimmer-1.5.yaml)
- **NemoChonk (`mistrallarge5`):** [`configs/tp4-nemochonk-nano-allvram.yaml`](configs/tp4-nemochonk-nano-allvram.yaml), [`configs/tp4-nemochonk-flash-128gib.yaml`](configs/tp4-nemochonk-flash-128gib.yaml), [`configs/tp4-nemochonk-flash-256gib.yaml`](configs/tp4-nemochonk-flash-256gib.yaml), [`configs/tp4-nemochonk-flash-1m-8lane-256gib.yaml`](configs/tp4-nemochonk-flash-1m-8lane-256gib.yaml) (details in [`docs/NEMOCHONK.md`](docs/NEMOCHONK.md))
- **DeepSeek V4.1 Flash V2 (full 20-cell matrix across `tp1..tp4` x `64..256 GiB` RAM, generated by `tools/ds41_presets.py`):** Empirically verified [`configs/tp4-ds41-256gib.yaml`](configs/tp4-ds41-256gib.yaml) (125.4 t/s decode, 6,405 t/s 64K prefill, 277.8 t/s @ c=16) and [`configs/tp2-ds41-128gib.yaml`](configs/tp2-ds41-128gib.yaml) (58.3 t/s decode, 3,040 t/s 16K prefill, 0 NVMe spill), plus 18 derived presets under `configs/tp{1..4}-ds41-{64..256}gib.yaml`.

## Summary of Changes Over Stock v2.11.0

- **Upstream Codeberg Wave 1 ports (PR #22):** Ported `#1486` (dropped occupancy unchaining cap on `r4d_gemm_i8a8`, lifting Mistral Nano 95B +12.1%, Hemmingway 1.5 +5.7%, Qwen 4 +4.4%, DS41 +4.1%), `#1480` (pipelined MXFP4 prefill), `#1483` (`arch/ernie55` 2-way fused `gemm_nt_q_multi`), `#1497` (`O_DIRECT` EOF partial block fix), `#1470` (stager park arena fix), and `#1493` (keep n-gram pages in RAM).
- **Muse Glimmer 1.5 TP4 RDNA4 stack + chained launches (PRs #23, #24):** Ported `#1445` (TP4 uneven FFN + KV span), `#1490` (`h128 gqa8` 8-wave decode + split-KV prefill), `#1433` (Glimmer 1.5 template, chat channels, video, `h128 gqa16` 16-wave decode), `#1485` (TP4 fused `ar_rmsnorm_post_had_quant_i8g`), `#1495` (IQ8R fused Q+gate+K+V multi-GEMM), and enabled `out->chain_pays = RAD_CHAIN_ALWAYS` in `arch/museglimmer/museglimmer.cpp` (jumping TP4 IQ8R DFlash2-15 decode from 138.4 to 258.8 tok/s, +87%, and 214.5 tok/s at 50K context).
- **AQL dedicated-card kernel chaining (`core/device/aql.cpp`, PR #16):** Limits v2.11.0's strict `chain_room` residency throttle and unconditional `peer_inflight` barrier to shared multi-engine GPUs (`card_shared(s)`), restoring unbroken kernel chaining on dedicated single-engine TP4 cards (overrideable via `RADIANCE_AQL_CHAIN_ROOM=0|1`). Recovered 5% to 21% single-stream throughput across the 4x R9700 fleet.
- **ROCm 7.2 sparse MQA `H <= 8` codegen fix (`libr4d/r4d_attn_mqa_sparse_h256.hip`, PR #15):** Prevents LLVM from sinking QK `v_wmma_f32_16x16x16_bf16` inside `if (n < 8)` with zero extra instructions and zero scratch spill, fixing garbled output on Mistral Nano 95B (TP2/TP4) and Flash 422B (TP4) with 48/48 `r4d_selftest` coverage.
- **NemoChonk Flash 422B, MTP wiring, and TP4 superopts (`arch/mistrallarge5`, `libr4d`, PRs #8, #9, #14):** `gdp.decay.lower_bound`, `sigmoid_logit` router scoring, runtime `5632 / 32 / 8` SDSA geometry, sequential Flash MTP, canonical/legacy MTP linear resolution + coupled draft buffer wiring, width-split routed experts, 4-rank fused wide-residual junctions, and single-queue `gfx1201` defaults.
- **DeepSeek V4.1 TP4 kernels, architecture, and runtime (PRs #7, #10, #11):** Fused mHC post-collapse-norm + FWHT128 int8 quantisation, CED prefill skip and compact prefill, async Engram gathers with per-rank GPU binding, DSpark `PassTape` geometry keying, encoded-media LRU cache with TP follower skip, exact-BF16 router auto-downgrade, `u1` trellis kernels, and placement/scheduler recall cooldown (`kLoanFillCooldown = 8`).
- **Validation & ISA CI gates (PRs #4, #6, #11):** Optional YAML/recipe validator (`scripts/check_radiance_yaml.py`) and strict GFX1201 `radisa` static ISA gate (`scripts/ci/run_radmath_ci.sh`, `scripts/ci/radisa_pr_report.py`).
- **ABI / Plugin Rebuild Note:** `RAD_ABI_VERSION` remains `52`, while `RadBatch` adds `ckpt_next` (560 to 568 bytes). Always build `radiance`, in-tree plugins (`build/radiance_home/kernels/*.so`), and out-of-tree plugins (`opencast.so`) against the same checkout.

## Building for 4x R9700 (`gfx1201`, ROCm 7.2)

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_WITH_FFMPEG=ON \
  -DRAD_GPU_TARGETS=gfx1201
cmake --build build -j
```

If serving Qwen 4 35B OpenCast, build the v2 `RadianceOpenCast` plugin in `Release` mode against this tree's `abi/` headers (for ABI 52) and copy `opencast.so` into `build/radiance_home/kernels/opencast.so`.

Run the YAML/recipe and `radisa` reporter self-checks locally:

```sh
python3 scripts/check_radiance_yaml.py configs/tp4*.yaml
python3 -m unittest discover -s tests -p 'test_check_radiance_*.py'
python3 tests/radisa_pr_report_test.py
```

## Archived Single-Model Repos

All five superseded single-model GitHub repositories are archived with redirect banners pointing here:
- `Pearcenator/RadianceDeepSeek41`
- `Pearcenator/RadianceNemoChonk`
- `Pearcenator/RadianceErnie55`
- `Pearcenator/RadianceQwen4`
- `Pearcenator/RadianceHy4Flash`

## Upstream & Rebase Policy

- Upstream base: [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance) (`v2.11.0`, `127f1647`).
- When a new upstream Radiance release lands, this repo is rebased onto it, dropping any local patches upstream has superseded and keeping stock models aligned.
- Proven fixes here (such as the sparse MQA ROCm 7.2 fix, `mistrallarge5` MTP wiring, and dedicated-card AQL chaining) are split into focused upstream PRs for main Radiance.
