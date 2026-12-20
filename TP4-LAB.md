# Radiance TP4 Lab (`Pearcenator/RadianceTP4-Lab`)

> **Unofficial personal lab fork** of [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) targeting a **4x AMD Radeon AI PRO R9700 (128 GiB VRAM, `gfx1201`)** tensor-parallel (TP4) setup.
>
> This is **not** an official upstream Radiance repository. Everything here is developed with the intent to upstream proven improvements back into main Radiance, and this branch is periodically rebased onto the latest upstream Radiance release (currently **v2.11.0**, commit `127f1647`, **ABI 52**).

## Active Production Fleet

All models below run from this single unified Radiance v2.11.0 (ABI 52) build on 4x R9700 (`gfx1201`, ROCm 7.2):

| Model | Role / Quant | Container / Recipe | Primary Config |
| --- | --- | --- | --- |
| **DeepSeek-V4.1-Flash** | MoE + MLA + Engram + DSpark (`IQR-V4`, 259 GiB) | [Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-YOCO-RCO-IQR-V4-RAD) | [`configs/tp4-ds41-256gib.yaml`](configs/tp4-ds41-256gib.yaml) |
| **NemoChonk-Flash-422B-A24B-Preview** | 512-expert latent MoE + GDP + SDSA (`IQ3R-S`, 176.27 GiB) | [Pearcenator/NemoChonk-Flash-422B-IQ3R-S-RAD](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-IQ3R-S-RAD) / [`data/recipes/nemochonk-flash-iq3r-s.recipe`](data/recipes/nemochonk-flash-iq3r-s.recipe) | [`configs/tp4-nemochonk-flash-256gib.yaml`](configs/tp4-nemochonk-flash-256gib.yaml) |
| **NemoChonk-Nano-95B-A7B-Preview** | 512-expert latent MoE (`all_vram`, ~55 GiB) | [StillDeadcode/mistral-5-nano-iq8r-rtn](https://huggingface.co/StillDeadcode/mistral-5-nano-iq8r-rtn) (`data/recipes/nemochonk-nano-iq8r-head.recipe`) or [Pearcenator/NemoChonk-Nano-95B-IQ8R-Head-TP4-RAD](https://huggingface.co/Pearcenator/NemoChonk-Nano-95B-IQ8R-Head-TP4-RAD) | [`configs/tp4-nemochonk-nano-allvram.yaml`](configs/tp4-nemochonk-nano-allvram.yaml) |
| **Qwen4-35B-A3B** | Stock v2.11.0 `qwen4exp` + DFlash2 (`IQ8R`, 54.19 GiB) | [StillDeadcode/qwen4-35b-a3b-iq8r-rtn](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) (`qwen4-35b-a3b-iq8r-df2-1215.rad`) | Served via stock v2.11.0 `qwen4exp` (`docs/QWEN4-35B.md`) |

Stock Radiance v2.11.0 models (including Muse Glimmer, ERNIE-5.5, Hy4-Flash, Qwen3.8, and others) remain intact and untouched.

## Shipped TP4 Configs (`configs/tp4-*.yaml`)

All TP4 presets are validated with `python3 scripts/check_radiance_yaml.py configs/tp4*.yaml`. Edit `model:`, template, and `draft-vocab:` paths to match your local storage before serving.

### DeepSeek-V4.1-Flash (4x 32 GiB R9700)

Generated from `tools/ds41_presets.py` across five host-RAM tiers:

- [`configs/tp4-ds41-64gib.yaml`](configs/tp4-ds41-64gib.yaml) — 64 GiB host RAM (3-tier VRAM + pinned RAM + NVMe offload)
- [`configs/tp4-ds41-96gib.yaml`](configs/tp4-ds41-96gib.yaml) — 96 GiB host RAM
- [`configs/tp4-ds41-128gib.yaml`](configs/tp4-ds41-128gib.yaml) — 128 GiB host RAM (full expert plane in VRAM + pinned RAM, 0 NVMe reads)
- [`configs/tp4-ds41-192gib.yaml`](configs/tp4-ds41-192gib.yaml) — 192 GiB host RAM (8 sequences, 131K context)
- [`configs/tp4-ds41-256gib.yaml`](configs/tp4-ds41-256gib.yaml) — 256 GiB host RAM (default production budget; leaves ample page cache for the 103 GiB Engram n-gram table)

### NemoChonk (`mistrallarge5`, 4x 32 GiB R9700)

Detailed serving notes and measured 4x R9700 numbers are in [`docs/NEMOCHONK.md`](docs/NEMOCHONK.md):

- [`configs/tp4-nemochonk-nano-allvram.yaml`](configs/tp4-nemochonk-nano-allvram.yaml) — Nano 95B `all_vram`, 131K context, `spec=4`
- [`configs/tp4-nemochonk-flash-128gib.yaml`](configs/tp4-nemochonk-flash-128gib.yaml) — Flash 422B `expert_tiered`, 128 GiB host RAM, 131K context
- [`configs/tp4-nemochonk-flash-256gib.yaml`](configs/tp4-nemochonk-flash-256gib.yaml) — Flash 422B `expert_tiered`, 256 GiB host RAM, 256K context (default high-throughput preset)
- [`configs/tp4-nemochonk-flash-1m-8lane-256gib.yaml`](configs/tp4-nemochonk-flash-1m-8lane-256gib.yaml) — Flash 422B 8-lane long-context preset (`kv-streaming: "off"`, required because `rad_block_sdsa.h` refuses KV streaming on sparse SDSA caches)

## Summary of Changes Over Stock v2.11.0

- **DeepSeek-V4.1 TP4 kernels, architecture, and runtime**: fused mHC post-collapse-norm + FWHT128 int8 quantisation, CED prefill skip and compact prefill, async Engram gathers with per-rank GPU device binding, DSpark `PassTape` geometry keying (`rad_arch_pass_key`), encoded-media LRU cache with TP follower skip, exact-BF16 router auto-downgrade, `u1` trellis kernels, and placement/scheduler recall cooldown (`kLoanFillCooldown = 8`).
- **NemoChonk Flash 422B & TP4 superopts**: `gdp.decay.lower_bound`, `sigmoid_logit` router scoring, runtime `5632 / 32 / 8` SDSA geometry, sequential Flash MTP, width-split routed experts (`expert-split=width|auto`), 4-rank fused wide-residual junctions, and single-queue `gfx1201` defaults (`shortcut-overlap=off`, `weight-prefetch=off` under `auto`) to avoid RDNA4 MES multi-queue stalls.
- **Validation & ISA CI gates**: optional YAML/recipe validator (`scripts/check_radiance_yaml.py`) and strict GFX1201 `radisa` static ISA gate (`scripts/ci/run_radmath_ci.sh`, `scripts/ci/radisa_pr_report.py`).
- **ABI / Plugin Rebuild Note**: `RAD_ABI_VERSION` remains `52`, while `RadBatch` adds `ckpt_next` (560 to 568 bytes), which updates the ABI layout fingerprint. Always build `radiance` and all plugins (`build/radiance_home/kernels/*.so`) from the same commit together.

## Building for 4x R9700 (`gfx1201`, ROCm 7.2)

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_WITH_FFMPEG=ON \
  -DRAD_GPU_TARGETS=gfx1201
cmake --build build -j
```

Run the YAML/recipe and `radisa` reporter self-checks locally:

```sh
python3 scripts/check_radiance_yaml.py configs/tp4*.yaml
python3 -m unittest discover -s tests -p 'test_check_radiance_*.py'
python3 tests/radisa_pr_report_test.py
```

## Upstream & Rebase Policy

- Upstream base: [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance) (`v2.11.0`, `127f1647`).
- When a new upstream Radiance version lands, changes here are rebased/reconciled on top of the latest upstream release, dropping any local workarounds that upstream has superseded and keeping upstream stock models (`qwen4exp`, `museglimmer`, `ernie55`, `hyv4flash`, etc.) cleanly aligned.
- See [`README.md`](README.md) and [`docs/GUIDE.md`](docs/GUIDE.md) for full upstream Radiance documentation.
