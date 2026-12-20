# Radiance TP4 Lab (`Pearcenator/RadianceTP4-Lab`)

> **Unofficial personal lab fork** of [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) targeting a **4x AMD Radeon AI PRO R9700 (128 GiB VRAM, `gfx1201`)** tensor-parallel (TP4) setup.
>
> This is **not** an official upstream Radiance repository. Everything here is developed with the intent to upstream proven fixes and optimizations back into main Radiance, and this branch is rebased onto each new upstream Radiance release (currently **v2.11.0**, commit `127f1647`, **ABI 52**).

## Hardware Baseline

- **GPUs:** 4x AMD Radeon AI PRO R9700 32 GiB (`gfx1201`, 64 CUs each, 128 GiB total VRAM)
- **Power / Clocks:** 210 W power cap per card, -70 mV undervolt, PCIe Gen 4/5 x16
- **Host RAM:** 256 GiB DDR5 (used for `expert_tiered` pinned host pools and DeepSeek V4.1's 103 GiB Engram n-gram page cache)
- **Software:** ROCm 7.2 (`rf-build-env:7.2-openblas` for builds/tests, `rf-build-env:7.2-ffmpeg` for serving), BetterBench 0.6.1

## Active Production Models (9 Models, Unified v2.11.0 Build)

All 8 on-disk models were verified end-to-end on this unified v2.11.0 build (`BetterBench 0.6.1`, `--decode --passes 5 --warmup 2 --seed 42`, 210 W per card):

| Model | Role / Quant | Container / Weights | Weighted Decode | Code / Reasoning | Update p99 | TTFT p50 | Primary Config |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **Qwen 4 35B OpenCast** *(default live)* | 35B-A3B MoE (`IQ6R`, MTP-11, OpenCast v5.8b) | Local IQ6R + `.ocast` v2 (or [StillDeadcode IQ8R-RTN](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn)) | **481.3 tok/s** | 531.3 / 412.6 | 11.7 ms | 28 ms | [`configs/tp4-qwen4-35b-opencast.yaml`](configs/tp4-qwen4-35b-opencast.yaml) |
| **Qwen 3.8 Flash Next** | MoE (`IQR-V4`, 114 GiB, `all_vram`, i8 KV) | [StillDeadcode/qwen3.8-next-flash-iqr-v4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) | **331.6 tok/s** | 366.3 / 264.0 | 15.0 ms | 50 ms | [`configs/tp4-qwen38-flash-next.yaml`](configs/tp4-qwen38-flash-next.yaml) |
| **Mistral Nano 95B** | 95B-A7B latent MoE (`IQ8R`, `all_vram`, MTP-4) | [StillDeadcode/mistral-5-nano-iq8r-rtn](https://huggingface.co/StillDeadcode/mistral-5-nano-iq8r-rtn) or [Pearcenator TP4 RAD](https://huggingface.co/Pearcenator/NemoChonk-Nano-95B-IQ8R-Head-TP4-RAD) | **310.6 tok/s** | 314.3 / 282.5 | 9.1 ms | 36 ms | [`configs/tp4-nemochonk-nano-allvram.yaml`](configs/tp4-nemochonk-nano-allvram.yaml) |
| **Hy4 Flash Auto Router** | 220B MoE (`IQR-V4`, 141 GiB, CAST v3 `hy4:auto`) | Local `hy4-flash-iqr-v4-np.rad` + CAST v3 GGUF | **193.9 tok/s** | 207.9 / 164.2 | 17.7 ms | 52 ms | [`configs/tp4-hy4-flash-ar.yaml`](configs/tp4-hy4-flash-ar.yaml) |
| **ERNIE 5.5 Flash Preview** | MoE (`IQ8R` + `IQR-V4`, 121 GiB, DSpark-7) | Local `ernie55-u21.rad` (or [gostar77 IQ8R + DSpark](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance)) | **146.7 tok/s** | 176.9 / 108.9 | 34.0 ms | 87 ms | [`configs/tp4-ernie55-flash.yaml`](configs/tp4-ernie55-flash.yaml) |
| **Mistral Flash 422B** | 422B-A24B latent MoE (`IQ3R-S`, 176 GiB, MTP-3) | [Pearcenator/NemoChonk-Flash-422B-IQ3R-S-RAD](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-IQ3R-S-RAD) | **135.5 tok/s** | 137.0 / 130.5 | 23.3 ms | 141 ms | [`configs/tp4-nemochonk-flash-256gib.yaml`](configs/tp4-nemochonk-flash-256gib.yaml) |
| **Hemmingway 1.5** | 27B fine-tune (`IQ4R-S`, 14 GiB, TP2 `all_vram`) | [gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq](https://huggingface.co/gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq) | **126.7 tok/s** | 125.8 / 108.2 | 28.9 ms | 89 ms | [`configs/tp4-hemmingway-1.5.yaml`](configs/tp4-hemmingway-1.5.yaml) |
| **DeepSeek V4.1 Flash 1214** | MoE + MLA + Engram + DSpark (`IQR-V4`, 259 GiB) | [Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD) | **109.8 tok/s** | 113.0 / 96.5 | 27.1 ms | 169 ms | [`configs/tp4-ds41-256gib.yaml`](configs/tp4-ds41-256gib.yaml) |
| **Muse Glimmer 1.5 30B** | 30B multimodal (`museglimmer`, TP4 `all_vram`) | `meta-models/Muse-Glimmer-1.5-30B` (or [StillDeadcode IQ8R](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash)) | *pending download* | — | — | — | [`configs/tp4-muse-glimmer-1.5.yaml`](configs/tp4-muse-glimmer-1.5.yaml) |

### Required Runtime Environment Variables

- **Qwen 4 35B OpenCast:** `OPENCAST_BUNDLE=/path/to/control-vector.ocast` and `RADIANCE_HC_QUANT_E4M3=1` (halves HyperConnection mixing weight bandwidth on `gfx1201`).
- **Qwen 3.8 Flash Next:** `RADIANCE_HC_QUANT_E4M3=1`.
- **DeepSeek V4.1 Flash 1214:** `RADIANCE_DS41_CHAIN=1` (chains shared decode rows; CED prefill skip is enabled by default).
- **ERNIE 5.5 Flash Preview:** Runs stock v2.11.0 DSpark (`draft-expert-placement: auto`, `host-pool-mib: 36864`). The earlier v2.10.1 PR #1236 branch (`pearce/ernie-r2101`, coupled DSpark + RDNA4 WMMA HCA/DSA/mHC, 190.6 tok/s) is not yet ported onto v2.11.0.

## Shipped TP4 Configs (`configs/tp4-*.yaml`)

All 15 TP4 presets are validated with `python3 scripts/check_radiance_yaml.py configs/tp4*.yaml`. Edit `model:`, template, control-vector, and `draft-vocab:` paths before starting.

- **Qwen / OpenCast:** [`configs/tp4-qwen4-35b-opencast.yaml`](configs/tp4-qwen4-35b-opencast.yaml), [`configs/tp4-qwen38-flash-next.yaml`](configs/tp4-qwen38-flash-next.yaml), [`configs/tp4-hemmingway-1.5.yaml`](configs/tp4-hemmingway-1.5.yaml)
- **Hy4 / ERNIE / Muse:** [`configs/tp4-hy4-flash-ar.yaml`](configs/tp4-hy4-flash-ar.yaml), [`configs/tp4-ernie55-flash.yaml`](configs/tp4-ernie55-flash.yaml), [`configs/tp4-muse-glimmer-1.5.yaml`](configs/tp4-muse-glimmer-1.5.yaml)
- **NemoChonk (`mistrallarge5`):** [`configs/tp4-nemochonk-nano-allvram.yaml`](configs/tp4-nemochonk-nano-allvram.yaml), [`configs/tp4-nemochonk-flash-128gib.yaml`](configs/tp4-nemochonk-flash-128gib.yaml), [`configs/tp4-nemochonk-flash-256gib.yaml`](configs/tp4-nemochonk-flash-256gib.yaml), [`configs/tp4-nemochonk-flash-1m-8lane-256gib.yaml`](configs/tp4-nemochonk-flash-1m-8lane-256gib.yaml) (details in [`docs/NEMOCHONK.md`](docs/NEMOCHONK.md))
- **DeepSeek V4.1 Flash (5 RAM tiers):** [`configs/tp4-ds41-64gib.yaml`](configs/tp4-ds41-64gib.yaml), [`configs/tp4-ds41-96gib.yaml`](configs/tp4-ds41-96gib.yaml), [`configs/tp4-ds41-128gib.yaml`](configs/tp4-ds41-128gib.yaml), [`configs/tp4-ds41-192gib.yaml`](configs/tp4-ds41-192gib.yaml), [`configs/tp4-ds41-256gib.yaml`](configs/tp4-ds41-256gib.yaml)

## Summary of Changes Over Stock v2.11.0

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
