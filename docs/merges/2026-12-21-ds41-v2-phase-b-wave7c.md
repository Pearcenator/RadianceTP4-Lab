# Merge Summary: DeepSeek-V4.1-Flash V2 (`feat/ds41-phase-c`)

**Date:** December 21, 2026
**Branch:** `feat/ds41-phase-c` -> `main`
**Target Hardware:** 4x AMD Radeon AI PRO R9700 (128 GiB VRAM, 251 GiB host RAM, 210 W / -70 mV locked, stock 1259 MHz MCLK) and verified 2x R9700 TP2 + 128 GiB RAM preset

## What Changed

This merge brings together the full DeepSeek-V4.1-Flash V2 kernel, scheduler, drafter, vision, and configuration stack on top of Radiance v2.11.0:

1. **Bit-exact RDNA4 decode and prefill fusions (Phases C, Waves 4-7C):**
   - Fused 2-group `wo_a` (`oa_multi`), fused `ffn_conn_hq` and `swiglu_clamped_had_quant_i8g`, atomic-retire 20-WG `mhc_mix`, and multi-cohort decode `iqr_multi` (`RADIANCE_DS41_DEC_MAP_MIN`).
   - Low-latency P2P `pcn_ar_wide_link_wake` with ring-staggered peers, split LDS publish/await, RTT `gate_word` overlap, and register `self_v` retention (`libr4d/r4d_ar_mhc_pcn.hip`).
   - Fast-path `gemm_i8_kpar2_kernel` (`kpar2_waves=8`, `SINGLE` path, `qkv_multi` `KW=8`, balanced `ngrp=10`) and `gemm_i8a8_multi_m16` lifted to `M <= 64` (`libr4d/r4d_gemm_i8a8.hip`).
   - Prefill overlap and DSA tiling: `RADIANCE_DS41_ENGRAM_AHEAD=1`, `RADIANCE_DS41_EP_BALANCE=1`, `RADIANCE_DS41_CHAIN_MAX_ROWS=64`, and 16 MiB weight prefetch (`RADIANCE_DS41_PREFETCH_KB=16384`).
2. **Drafter, Scheduler, Vision, and Thinking/Control Support:**
   - Truncated DSpark post-backbone head/topk/all-gather/walk/readback when `draft-depth-max < d.block` (`core/engine_draft.cpp`, `plugin/spechub/spechub.cpp`, `libgeneric/gen_dflash_select_bf16.hip`, `libref/ref_quant.cpp`).
   - Saturated `c=16` `issue_ahead` with overdue-waiter, vision-encoder, omitted-runner, `max_in_flight()`, and drafted-EOG guards (`core/sched/scheduler.cpp`).
   - OpenCast conditional control vector support (`control_vector_ok = 1`, `HcProject` with zero unsteered overhead), planner `--place-shadow-slots` VRAM accounting fix, ViT fusions (-65 launches/image), and `mm_cache_` bypass for DS41 vision.
   - `tools/ds41_presets.py` and full 20-cell V2 preset matrix (`configs/tp{1..4}-ds41-{64..256}gib.yaml`) fixing `pins_mib` double-counting and RAM Engram `host-mib` accounting.

## Verified Results (Zero Quality Loss)

- **16K KLD vs Native E4M3 (`16,812` positions, `13` docs):** `mean = 0.011615`, `median = 0.005215`, `p99 = 0.089795`, `Top-1 = 94.71%`, `PPL = 6.0148` (`0.99789x` vs native E4M3).
- **TP4 Winner (20 passes, BetterBench `26.12.2.2`, `temp 1.0`, `360/360 ok`, `236.09 GiB` V2 container + `dspark-conf.bin` + RAM Engram):**
  - Combined Decode: **125.4 t/s** (+10.1 t/s over V1 on `26.12.2.2`; json 171.3, file_edit 163.0, math 150.6, summarization 130.4, code 123.9, chat 104.8, reasoning 100.5, prose 87.2).
  - Update p99: **25.3 ms** | TTFT p50: **114 ms** (-65 ms vs V1 on `26.12.2.2`).
  - Concurrency @ 16: **277.8 t/s** (+18.0% over Dec 18 baseline, `32/32 ok`).
  - Cold Prefill @ 64K: **6,404.7 t/s** (+29.7% over Dec 18 baseline; 1% low 6,365.6 t/s).
- **TP2 + 128 GiB RAM Winner (5 passes, `ROCR_VISIBLE_DEVICES=0,1`, `host-mib: 100352`, `120/120 ok`, 0 NVMe expert spill):**
  - Combined Decode: **58.3 t/s** (+24.5% prose vs V1 TP2) | Cold Prefill: **3,040.0 t/s @ 16K** (+32.6%), **3,539.9 t/s @ 32K** | Concurrency: `c=2` **64.6 t/s**.
- **Blind Visual Sanity & Token Efficiency:** All 13 blind pelican SVGs (still max, animated 18.8 KB high, 6 thinking-efficiency modes, 5 isolated opt-in flag runs) completed 100% cleanly and passed visual inspection.
