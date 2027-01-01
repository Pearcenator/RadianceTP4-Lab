#!/usr/bin/env python3
"""Ingest BetterBench 26.12.2.2 JSON runs into docs/benchmarks/history.json
and regenerate docs/benchmarks/summary.svg for README.md.

Standard-library only (Python 3.10+).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

CENTRAL = ZoneInfo("America/Chicago")

DEFAULT_WEIGHTS = {
    "code": 0.30,
    "reasoning": 0.20,
    "prose": 0.15,
    "json": 0.15,
    "file_edit": 0.10,
    "summarization": 0.10,
}

# Canonical metadata for the active production models in RadianceTP4-Lab.
MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "qwen4-35b-opencast": {
        "name": "Qwen 4 35B OpenCast",
        "short": "Qwen 4 35B",
        "quant": "IQ6R + MTP-11 + OpenCast v5.8b (ABI 54) · all_vram · bf16 KV",
        "file": "qwen4-35b-a3b-iq6r-long-mtp.rad",
        "tp": 4,
        "config": "configs/tp4-qwen4-35b-opencast.yaml",
        "color": "#e5484d",
        "role": "35B-A3B MoE (`IQ6R` + MTP-11 + OpenCast `v5.8b`, `all_vram`, `bf16` KV)",
        "weights_md": "Local IQ6R + `.ocast` v5.8b (or [StillDeadcode IQ8R-RTN](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn))",
        "readme_notes": "5p (`4K/48G/tip-only`, exact BF16 hyper-connections), `p99 12.0 ms`, `19.57 GiB` KV *(Dec 28 run predates exact-HC update)*",
        "kld": {
            "status": "tbd",
            "mean": None,
            "top1_pct": None,
            "scope": "Pending unsteered --kld-top 0",
            "note": "Local TP4 bf16-KV --kld-top 0 run queued on base IQ6R with control-vector: off (OpenCast steering intentionally shifts logits).",
        },
        "specs": {
            "params_b": 35,
            "bpw": None,
            "size_gb": 29.0,
            "lanes": 8,
            "ctx_k": 256,
            "kv_dtype": "bf16",
            "prefix_gib": 48,
            "residency": "100% VRAM (all_vram · ~7.3 GiB/card + 19.6 GiB/card KV)",
            "boot_s": 12,
            "best_for": "Ultra-fast local coding, rapid edits & high-concurrency worker swarms",
            "effort": "high / xhigh (max maps to xhigh)",
            "max_seqs_note": "8 concurrent lanes with 19.57 GiB/card KV headroom; scales past 1,200 tok/s at c=8.",
            "long_ctx_note": "Holds 14,036 tok/s cold 64K prefill and 48 GiB prefix cache; stays fast across long sessions in all_vram.",
        },
        "links": {
            "hf": "https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn",
            "config": "https://github.com/Pearcenator/RadianceTP4-Lab/blob/main/configs/tp4-qwen4-35b-opencast.yaml",
        },
    },
    "qwen38-flash-next": {
        "name": "Qwen 3.8 Flash Next",
        "short": "Qwen 3.8 Flash",
        "quant": "IQR-V4 · all_vram · 8×256K bf16 KV",
        "file": "qwen3.8-next-flash-iqr-v4.rad",
        "tp": 4,
        "config": "configs/tp4-qwen38-flash-next.yaml",
        "color": "#f97316",
        "role": "MoE (`IQR-V4`, 114 GiB, `all_vram`, `bf16` KV)",
        "weights_md": "[StillDeadcode/qwen3.8-next-flash-iqr-v4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4)",
        "readme_notes": "5p (`4K/n9`, `prefill-span: 4`, `tip-only`, `bf16` KV), `p99 14.9 ms`, `c=8 799.4` *(Dec 28 run predates bf16 KV switch)*",
        "kld": {
            "status": "tbd",
            "mean": None,
            "top1_pct": None,
            "scope": "Pending local TP4 bf16-KV run",
            "note": "Local TP4 bf16-KV --kld-top 0 run queued (upstream StillDeadcode TP2 i8-KV card reports 0.0224 Asst / 94.93% Top-1).",
        },
        "specs": {
            "params_b": 235,
            "bpw": None,
            "size_gb": 113.3,
            "lanes": 8,
            "ctx_k": 256,
            "kv_dtype": "bf16",
            "prefix_gib": 32,
            "residency": "100% VRAM (all_vram · ~28.3 GiB/card)",
            "boot_s": 22,
            "best_for": "Fast all-VRAM medium-large MoE for parallel coding and reasoning",
            "effort": "high / xhigh (max maps to xhigh)",
            "max_seqs_note": "8 concurrent lanes in all_vram; hits 799.4 tok/s aggregate at c=8.",
            "long_ctx_note": "7,716 tok/s cold 64K prefill with zero host-RAM expert traffic.",
        },
        "links": {
            "hf": "https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4",
            "config": "https://github.com/Pearcenator/RadianceTP4-Lab/blob/main/configs/tp4-qwen38-flash-next.yaml",
        },
    },
    "mistral-nano-95b": {
        "name": "Mistral Nano 95B",
        "short": "Mistral Nano 95B",
        "quant": "IQ8R 4.71 bpw · all_vram · MTP-4 · 8×512K bf16 KV",
        "file": "nemochonk-nano-95b-iq8r-4.71bpw-v1.rad",
        "tp": 4,
        "config": "configs/tp4-nemochonk-nano-allvram.yaml",
        "color": "#38bdf8",
        "role": "95B-A7B latent MoE (`IQ8R` `4.71 bpw`, `all_vram`, MTP-4, `8×512K` `bf16` KV)",
        "weights_md": "[Pearcenator/NemoChonk-Nano-95B-IQ8R-4.71bpw-Radiance](https://huggingface.co/Pearcenator/NemoChonk-Nano-95B-IQ8R-4.71bpw-Radiance) (or [StillDeadcode IQ8R-RTN](https://huggingface.co/StillDeadcode/mistral-5-nano-iq8r-rtn))",
        "readme_notes": "5p Dec 28 (`bf16` KV, Hero #549 prefetch + GDP route-ahead, `8×512K`), `p99 9.1 ms`, `c=8 943.6`",
        "kld": {
            "status": "qualified",
            "mean": 0.00815,
            "top1_pct": 94.25,
            "scope": "539-pos preview (re-verify 64K bf16)",
            "note": "Full 262K vocab vs native BF16-trunk + MXFP4-expert checkpoint over 539 pos (prior fp8 KV). Full 64K bf16-KV pass queued.",
        },
        "specs": {
            "params_b": 95,
            "bpw": 4.71,
            "size_gb": 54.9,
            "lanes": 8,
            "ctx_k": 512,
            "kv_dtype": "bf16",
            "prefix_gib": 16,
            "residency": "100% VRAM (~13.0 GiB/card weights + RAM vision tower)",
            "boot_s": 14,
            "best_for": "High-speed all-VRAM swarms, algorithms, and 512K context worker pools",
            "effort": "high default (max for xhigh)",
            "max_seqs_note": "8 × 512K lanes fit entirely in VRAM with 943.6 tok/s aggregate at c=8.",
            "long_ctx_note": "12,785 tok/s cold 64K prefill with 41 ms TTFT and native 512K window.",
        },
        "links": {
            "hf": "https://huggingface.co/Pearcenator/NemoChonk-Nano-95B-IQ8R-4.71bpw-Radiance",
            "config": "https://github.com/Pearcenator/RadianceTP4-Lab/blob/main/configs/tp4-nemochonk-nano-allvram.yaml",
        },
    },
    "hy4.1-flash": {
        "name": "Hy4.1 Flash",
        "short": "Hy4.1 Flash",
        "quant": "IQR-V4 4.66 bpw · DFly2.1-5 · 8×256K bf16 KV · exact indexer",
        "file": "hy41-flash-iqr-v4-4.66bpw.rad",
        "tp": 4,
        "config": "configs/tp4-hy41-flash.yaml",
        "color": "#22c55e",
        "role": "220B MoE + Engram + DFly2.1 (`4.66 bpw` IQR-V4 `v2`, 165 GB, `bf16` KV)",
        "weights_md": "[Pearcenator/HY4.1-Flash-IQR-4.66bpw-Radiance](https://huggingface.co/Pearcenator/HY4.1-Flash-IQR-4.66bpw-Radiance)",
        "readme_notes": "5p (`spec=5`, `mb=8k`, `hp=24576`, exact BF16 indexer + `bf16` KV; Dec 28 speed run predates exact+bf16 switch), `p99 16.6 ms`, `non-DSA-flip KLD ~0.0103` (`97.9%` Top-1; `64K sparse-DSA 0.07703` under old `i8` KV — re-verify queued)",
        "kld": {
            "status": "qualified",
            "mean": 0.0103,
            "top1_pct": 97.9,
            "scope": "non-DSA-flip (re-verify exact+bf16)",
            "note": "Prior i8-KV/fp8-indexer pass: ~0.0103 non-DSA-flip (97.9% Top-1), 0.07703 64K sparse-DSA top-k boundary flips (94.35% Top-1). Re-verify on bf16 KV + exact indexer queued.",
        },
        "specs": {
            "params_b": 220,
            "bpw": 4.66,
            "size_gb": 165.0,
            "lanes": 8,
            "ctx_k": 256,
            "kv_dtype": "bf16",
            "prefix_gib": 16,
            "residency": "VRAM + 24 GiB pinned host expert pool (RAM Engram)",
            "boot_s": 28,
            "best_for": "Fast prose, multilingual grounding, and medium-size reasoning",
            "effort": "high default (off maps to no_think)",
            "max_seqs_note": "8 × 256K lanes in bf16 KV; scales to 441 tok/s at c=8.",
            "long_ctx_note": "6,076 tok/s cold 64K prefill; switched to exact BF16 sparse indexer on Dec 31.",
        },
        "links": {
            "hf": "https://huggingface.co/Pearcenator/HY4.1-Flash-IQR-4.66bpw-Radiance",
            "config": "https://github.com/Pearcenator/RadianceTP4-Lab/blob/main/configs/tp4-hy41-flash.yaml",
        },
    },
    "hy4-flash-ar": {
        "name": "Hy4 Flash Auto Router",
        "short": "Hy4 Flash AR",
        "quant": "IQR-V4 · CAST v3 hy4:auto",
        "file": "hy4-flash-iqr-v4-np.rad",
        "tp": 4,
        "config": "configs/tp4-hy4-flash-ar.yaml",
        "color": "#3fb950",
        "retired": True,
    },
    "ernie55-flash": {
        "name": "ERNIE 5.5 Flash Preview",
        "short": "ERNIE 5.5 Flash",
        "quant": "IQ8R + IQR-V4 · DSpark-7",
        "file": "ernie55-u21.rad",
        "tp": 4,
        "config": "configs/tp4-ernie55-flash.yaml",
        "color": "#a78bfa",
        "retired": True,
    },
    "mistral-flash-422b": {
        "name": "Mistral Flash 422B v2",
        "short": "Mistral Flash v2",
        "quant": "Pruned IQ3R-4R 3.60 bpw (0% u2) · MTP-5 + Suffix · 4×256K bf16 KV",
        "file": "nemochonk-flash-422b-pruned-iq3r-4r-3.60bpw-v2.rad",
        "tp": 4,
        "config": "configs/tp4-nemochonk-flash-3.60bpw-256gb.yaml",
        "color": "#ec4899",
        "role": "422B-A24B latent MoE (`IQ3R-4R` `3.60 bpw`, `0% u2`, 173.6 GB, `4×256K` `bf16` KV)",
        "weights_md": "[Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-4R-3.60bpw-Radiance](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-4R-3.60bpw-Radiance)",
        "extra_config_md": " / [`1M Streaming`](configs/tp4-nemochonk-flash-1m-8lane-256gib.yaml) / [`TP2 192G`](configs/tp2-nemochonk-flash-192gib.yaml)",
        "readme_notes": "20p Dec 29 (`copyless-residents`, `4×256K` `bf16` KV; separate `1M 8-lane` streaming preset), `p99 23.5 ms`, `c=4 279.3`, `c=8 332.3`",
        "kld": {
            "status": "verified",
            "mean": 0.01142,
            "top1_pct": 96.56,
            "scope": "64K full-vocab",
            "note": "Full-vocab --kld-top 0 vs native unpruned 422B BF16/MXFP4 checkpoint (bf16 KV, 0% u2; 0.00719 across 9 assistant domains).",
        },
        "specs": {
            "params_b": 422,
            "bpw": 3.60,
            "size_gb": 173.6,
            "lanes": 4,
            "ctx_k": 256,
            "kv_dtype": "bf16",
            "prefix_gib": 16,
            "residency": "VRAM ~96 GiB + RAM ~78 GiB experts (host-pool 152 GiB)",
            "boot_s": 34,
            "best_for": "Short-context parallel workers, SQL/TypeScript loops, and structured planning",
            "effort": "high default (max for xhigh)",
            "max_seqs_note": "Production bf16 preset sets 4 × 256K lanes for hot VRAM experts; 8-lane 1M streaming config available separately.",
            "long_ctx_note": "Runs 147.8 tok/s on short BetterBench, settling near 94–105 tok/s on 120K+ deep reasoning turns under heavy bf16 KV (41–44 s cold 125K re-prefill).",
        },
        "links": {
            "hf": "https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-4R-3.60bpw-Radiance",
            "config": "https://github.com/Pearcenator/RadianceTP4-Lab/blob/main/configs/tp4-nemochonk-flash-3.60bpw-256gb.yaml",
        },
    },
    "hemmingway-1.5": {
        "name": "Hemmingway 1.5",
        "short": "Hemmingway 1.5",
        "quant": "IQ4R-S · TP2 all_vram · MTP-5 · 4×256K bf16 KV",
        "file": "hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq.rad",
        "tp": 2,
        "config": "configs/tp4-hemmingway-1.5.yaml",
        "color": "#14b8a6",
        "role": "27B human-prose fine-tune (`IQ4R-S`, 15 GB, TP2 `all_vram`, `bf16` KV)",
        "weights_md": "[gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq](https://huggingface.co/gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq)",
        "readme_notes": "TP2 `all_vram` with adaptive MTP-5 & `bf16` KV (retained for human-sounding prose)",
        "kld": {
            "status": "tbd",
            "mean": None,
            "top1_pct": None,
            "scope": "Pending --kld-top 0 run",
            "note": "Local TP2 bf16-KV --kld-top 0 run queued against native BF16 (upstream author card used --kld-top 512 proxy, excluded by project rule).",
        },
        "specs": {
            "params_b": 27,
            "bpw": None,
            "size_gb": 14.8,
            "lanes": 4,
            "ctx_k": 256,
            "kv_dtype": "bf16",
            "prefix_gib": 16,
            "residency": "100% VRAM on TP2 (~7.4 GiB/card)",
            "boot_s": 8,
            "best_for": "Natural human-sounding prose, emails, and long-form writing",
            "effort": "high default",
            "max_seqs_note": "Runs on 2 cards (TP2 all_vram) with 4 × 256K bf16 KV lanes.",
            "long_ctx_note": "3,078 tok/s cold 64K prefill on TP2; concurrency sweep queued for next idle window.",
        },
        "links": {
            "hf": "https://huggingface.co/gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq",
            "config": "https://github.com/Pearcenator/RadianceTP4-Lab/blob/main/configs/tp4-hemmingway-1.5.yaml",
        },
    },
    "deepseek-v41-flash": {
        "name": "DeepSeek V4.1 Compact 2.48 bpw",
        "short": "DeepSeek Compact",
        "quant": "V3 Compact 2.48 bpw (0% down=u2) · RAM NF4 Engram · 4×512K fp8 KV",
        "file": "deepseek-v4.1-flash-1214-compact-iqr-2.48bpw-nf4engram-v3.rad",
        "tp": 4,
        "config": "configs/tp4-ds41-v3-compact-256gib.yaml",
        "color": "#f59e0b",
        "default_live": True,
        "role": "763B MoE + MLA + RAM NF4 Engram (`2.48 bpw` IQR, `0% down=u2`, 298.6 GB, `4×512K`)",
        "weights_md": "[Pearcenator/DeepSeek-V4.1-Flash-1214-Compact-IQR-2.48bpw-Radiance](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-Compact-IQR-2.48bpw-Radiance)",
        "extra_config_md": " / [21-rig matrix](configs/ds41-v3-compact/tp4-ds41-128gib.yaml)",
        "readme_notes": "20p Jan 1 (`4×512K`, `PACK_KV=global`, `COARSE_MAPPED=1`, `PREFILL_PIPE=1`, RAM `nf4` Engram, `61 s` load), `c=4 149.5` (`46.3/lane`), Wave 1–3 KLD delta `+0.000002`",
        "kld": {
            "status": "verified",
            "mean": 0.0266,
            "top1_pct": 95.46,
            "scope": "Asst turns (149K pos)",
            "note": "Full-vocab --kld-top 0 vs native FP8 release checkpoint across 149,229 pos (0% down=u2, 0% u1; Wave 1–3 engine regression delta +0.000002).",
        },
        "specs": {
            "params_b": 763,
            "bpw": 2.48,
            "size_gb": 298.6,
            "lanes": 4,
            "ctx_k": 512,
            "kv_dtype": "fp8 (bf16 window)",
            "prefix_gib": 16,
            "residency": "VRAM 96 GiB + RAM 84 GiB experts + RAM 103 GiB NF4 Engram",
            "boot_s": 61,
            "best_for": "Default daily driver: systems coding, Rust, long-context microPi agents & debugging",
            "effort": "high (75) tool coding · xhigh (88) one-shot design · max (100) escalation",
            "max_seqs_note": "Capped at 4 × 512K lanes (2.05M KV tokens) so 24 GiB/card stays dedicated to hot VRAM experts (~50% VRAM residency).",
            "long_ctx_note": "Stays flat at ~99 tok/s even out at 160K–180K context thanks to compressed MLA KV; 9.7K cached follow-ups drop from 2.48 s cold to 0.31 s (99.7% hit).",
        },
        "links": {
            "hf": "https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-Compact-IQR-2.48bpw-Radiance",
            "config": "https://github.com/Pearcenator/RadianceTP4-Lab/blob/main/configs/tp4-ds41-v3-compact-256gib.yaml",
        },
    },
    "deepseek-v41-flagship": {
        "name": "DeepSeek V4.1 Flagship 3.19 bpw",
        "short": "DeepSeek Flagship",
        "quant": "V3 Flagship 3.19 bpw (0% u2) · Disk FP8 Engram · 4×512K fp8 KV",
        "file": "deepseek-v4.1-flash-1214-iq3r-4r-3.19bpw-fp8engram-v3.rad",
        "tp": 4,
        "config": "configs/tp4-ds41-v3-flagship-256gib.yaml",
        "color": "#a855f7",
        "role": "763B MoE + MLA + Lossless FP8 Engram (`3.19 bpw` IQ3R-4R, `0% u2`, 439.3 GB, `4×512K`)",
        "weights_md": "[Pearcenator/DeepSeek-V4.1-Flash-1214-IQ3R-4R-3.19bpw-Radiance](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-IQ3R-4R-3.19bpw-Radiance)",
        "extra_config_md": " / [21-rig matrix](configs/ds41-v3-flagship/tp4-ds41-256gib.yaml)",
        "readme_notes": "20p Jan 1 (`4×512K`, `PACK_KV=global`, `COARSE_MAPPED=1`, `PREFILL_PIPE=1`, disk FP8 Engram, `49 s` load), `c=4 78.8` (`23.1/lane`)",
        "kld": {
            "status": "verified",
            "mean": 0.0126,
            "top1_pct": 96.9,
            "scope": "Asst turns (149K pos)",
            "note": "Full-vocab --kld-top 0 vs native FP8 release checkpoint across 149,229 pos (0% u2, 0% u1, untouched FP8 Engram; 0.0195 valid non-prompt / 95.9% Top-1).",
        },
        "specs": {
            "params_b": 763,
            "bpw": 3.19,
            "size_gb": 439.3,
            "lanes": 4,
            "ctx_k": 512,
            "kv_dtype": "fp8 (bf16 window)",
            "prefix_gib": 16,
            "residency": "VRAM 96 GiB + RAM ~154 GiB experts + NVMe 189 GiB FP8 Engram",
            "boot_s": 49,
            "best_for": "Maximum-fidelity one-shot architecture, math, and tough audits (0% u2)",
            "effort": "high (75) tool coding · xhigh (88) design · max (100) escalation",
            "max_seqs_note": "Capped at 4 × 512K lanes; disk-backed FP8 Engram leaves RAM headroom for 3.19 bpw experts.",
            "long_ctx_note": "4,123 tok/s cold 64K prefill with untouched lossless FP8 Engram and 49 s cold load.",
        },
        "links": {
            "hf": "https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-IQ3R-4R-3.19bpw-Radiance",
            "config": "https://github.com/Pearcenator/RadianceTP4-Lab/blob/main/configs/tp4-ds41-v3-flagship-256gib.yaml",
        },
    },
    "muse-glimmer-1.5": {
        "name": "Muse Glimmer 1.5 30B",
        "short": "Muse Glimmer 1.5",
        "quant": "IQ8R · all_vram · DFlash2-15 + coupling · bf16 KV",
        "file": "Muse-Glimmer-1.5-30B-IQ8R.rad",
        "tp": 4,
        "config": "configs/tp4-muse-glimmer-1.5.yaml",
        "color": "#94a3b8",
        "role": "30B multimodal (`IQ8R`, `all_vram`, DFlash2-15 + coupling, `bf16` KV)",
        "weights_md": "[Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance)",
        "readme_notes": "5p Dec 27 (PR #24 + Keptn #558 prefetch + `sample_topk`, `thr_sp=512`, RAM vision tower), `p99 21.8 ms`, `c=8 697.4`",
        "kld": {
            "status": "tbd",
            "mean": None,
            "top1_pct": None,
            "scope": "Pending --kld-top 0 run",
            "note": "Local TP4 bf16-KV --kld-top 0 run queued against native BF16 (upstream author card used --kld-top 512 proxy, excluded by project rule).",
        },
        "specs": {
            "params_b": 30,
            "bpw": None,
            "size_gb": 34.0,
            "lanes": 8,
            "ctx_k": 256,
            "kv_dtype": "bf16",
            "prefix_gib": 16,
            "residency": "100% VRAM (~8.5 GiB/card + RAM vision tower)",
            "boot_s": 10,
            "best_for": "Fast multimodal planning, decision logic, and lightweight vision tasks",
            "effort": "high default",
            "max_seqs_note": "8 concurrent lanes in all_vram with DFlash2 speculative decoding; 697.4 tok/s at c=8.",
            "long_ctx_note": "5,359 tok/s cold 64K prefill in lossless bf16 KV.",
        },
        "links": {
            "hf": "https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance",
            "config": "https://github.com/Pearcenator/RadianceTP4-Lab/blob/main/configs/tp4-muse-glimmer-1.5.yaml",
        },
    },
}


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    k = (len(xs) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return float(xs[lo])
    return float(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))


def median_or_none(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def r1(v: float | None) -> float | None:
    return round(v, 1) if v is not None else None


def r2(v: float | None) -> float | None:
    return round(v, 2) if v is not None else None


def parse_timestamp(ts: str | None) -> dt.datetime:
    if not ts:
        return dt.datetime.now(dt.timezone.utc)
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    if len(s) >= 5 and (s[-5] in "+-") and s[-4:].isdigit():
        s = s[:-2] + ":" + s[-2:]
    try:
        parsed = dt.datetime.fromisoformat(s)
    except ValueError:
        return dt.datetime.now(dt.timezone.utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def format_central(utc_dt: dt.datetime) -> str:
    local = utc_dt.astimezone(CENTRAL)
    hour12 = local.strftime("%I").lstrip("0") or "12"
    ampm = "a.m." if local.hour < 12 else "p.m."
    tz = local.tzname() or "CST"
    return f"{local.strftime('%b')} {local.day}, {local.year} · {hour12}:{local.strftime('%M')} {ampm} {tz}"


def extract_decode(data: dict[str, Any]) -> dict[str, Any] | None:
    ss = data.get("single_stream")
    if not isinstance(ss, dict) or not ss:
        return None
    weights = (data.get("config") or {}).get("weights") or DEFAULT_WEIGHTS
    cats: dict[str, dict[str, Any]] = {}
    for cat, recs in ss.items():
        if not isinstance(recs, list):
            continue
        ok = [r for r in recs if isinstance(r, dict) and r.get("ok")]
        if not ok:
            continue
        dtps = [float(r["decode_tps"]) for r in ok if r.get("decode_tps")]
        ttfts = [float(r["ttft_ms"]) for r in ok if r.get("ttft_ms")]
        gaps: list[float] = []
        for r in ok:
            ug = r.get("update_gaps_ms")
            if isinstance(ug, list) and ug:
                gaps.extend(float(x) for x in ug)
            else:
                itl = r.get("itl_ms") or []
                comp, nch = r.get("completion_tokens"), r.get("n_chunks")
                if itl and comp and nch:
                    scale = float(comp) / float(nch)
                    gaps.extend(float(x) * scale for x in itl)
                elif itl:
                    gaps.extend(float(x) for x in itl)
        comp_sum = sum(int(r.get("completion_tokens") or 0) for r in ok)
        chunk_sum = sum(int(r.get("n_chunks") or 0) for r in ok)
        cats[cat] = {
            "runs": len(ok),
            "decode_tps": r1(median_or_none(dtps)),
            "ttft_p50_ms": r1(median_or_none(ttfts)),
            "update_p50_ms": r1(median_or_none(gaps)),
            "update_p99_ms": r1(percentile(gaps, 99.0)),
            "tok_per_update": r2(comp_sum / chunk_sum) if chunk_sum else None,
        }
    if not cats:
        return None

    w_num, w_den = 0.0, 0.0
    ttft_num, ttft_den = 0.0, 0.0
    up99_num, up99_den = 0.0, 0.0
    up50_num, up50_den = 0.0, 0.0
    for cat, w in weights.items():
        row = cats.get(cat)
        if not row:
            continue
        wf = float(w)
        if row["decode_tps"] is not None:
            w_num += wf * row["decode_tps"]
            w_den += wf
        if row["ttft_p50_ms"] is not None:
            ttft_num += wf * row["ttft_p50_ms"]
            ttft_den += wf
        if row["update_p99_ms"] is not None:
            up99_num += wf * row["update_p99_ms"]
            up99_den += wf
        if row["update_p50_ms"] is not None:
            up50_num += wf * row["update_p50_ms"]
            up50_den += wf

    passes = (data.get("config") or {}).get("runs_per_category") or max(
        (c["runs"] for c in cats.values()), default=0
    )
    return {
        "weighted_tps": r1(w_num / w_den) if w_den > 0 else None,
        "ttft_p50_ms": r1(ttft_num / ttft_den) if ttft_den > 0 else None,
        "update_p50_ms": r1(up50_num / up50_den) if up50_den > 0 else None,
        "update_p99_ms": r1(up99_num / up99_den) if up99_den > 0 else None,
        "passes": int(passes),
        "categories": cats,
    }


def extract_prefill(data: dict[str, Any]) -> dict[str, Any] | None:
    pf = data.get("prefill")
    if not isinstance(pf, list) or not pf:
        return None
    depths: dict[str, dict[str, Any]] = {}
    for row in pf:
        if not isinstance(row, dict) or row.get("skipped"):
            continue
        depth = row.get("target_depth")
        if depth is None:
            continue
        pp = [float(x) for x in (row.get("pp_tps") or []) if x]
        tt = [float(x) for x in (row.get("ttft_ms") or []) if x]
        pt = [float(x) for x in (row.get("prompt_tokens") or []) if x]
        if not pp:
            continue
        depths[str(int(depth))] = {
            "pp_tps": r1(median_or_none(pp)),
            "ttft_p50_ms": r1(median_or_none(tt)),
            "prompt_tokens": int(round(median_or_none(pt) or depth)),
            "runs": len(pp),
        }
    if not depths:
        return None
    # Headline prefill metric: 64K depth if present, else closest depth.
    headline_depth = "64000" if "64000" in depths else sorted(
        depths.keys(), key=lambda k: abs(int(k) - 64000)
    )[0]
    peak_tps = max(v["pp_tps"] for v in depths.values() if v["pp_tps"] is not None)
    return {
        "headline_depth": int(headline_depth),
        "headline_tps": depths[headline_depth]["pp_tps"],
        "peak_tps": r1(peak_tps),
        "depths": depths,
    }


def extract_concurrency(data: dict[str, Any]) -> dict[str, dict[str, Any]] | None:
    raw = data.get("concurrency")
    if not isinstance(raw, list) or not raw:
        return None
    out: dict[str, dict[str, Any]] = {}
    for row in raw:
        if not isinstance(row, dict):
            continue
        lvl = row.get("level") or row.get("concurrency")
        agg = row.get("aggregate_tps") or row.get("aggregate_tok_s")
        if lvl is None or agg is None or float(agg) <= 0:
            continue
        ttfts = row.get("ttft_ms")
        dtps = row.get("decode_tps")
        entry: dict[str, Any] = {
            "aggregate_tps": r1(float(agg)),
            "ok": int(row.get("ok") or 0),
            "requests": int(row.get("requests") or 0),
        }
        if isinstance(ttfts, list) and ttfts:
            entry["ttft_p50_ms"] = r1(percentile([float(x) for x in ttfts if x], 50))
        if isinstance(dtps, list) and dtps:
            entry["per_req_tps"] = r1(percentile([float(x) for x in dtps if x], 50))
        out[str(int(lvl))] = entry
    return out or None


def run_conc_tps(run: dict[str, Any], level: int, fallback_text: str = "") -> float | None:
    conc = run.get("concurrency") or {}
    if isinstance(conc, dict):
        v = conc.get(str(level))
        if isinstance(v, dict) and v.get("aggregate_tps") is not None:
            return float(v["aggregate_tps"])
        if isinstance(v, (int, float)):
            return float(v)
    for txt in (run.get("notes") or "", fallback_text or ""):
        m = re.search(rf"\bc\s*=?\s*{level}\s*[=:]?\s*([0-9]+(?:\.[0-9]+)?)", txt)
        if m:
            return float(m.group(1))
    return None


def build_entry(
    model_key: str,
    radiance_version: str,
    label: str,
    decode_json: Path | None = None,
    prefill_json: Path | None = None,
    notes: str = "",
    power_w: int = 210,
    run_id: str | None = None,
) -> dict[str, Any]:
    decode_data = json.loads(decode_json.read_text()) if decode_json else None
    prefill_data = json.loads(prefill_json.read_text()) if prefill_json else None
    primary = decode_data or prefill_data
    if not primary:
        raise ValueError("Provide at least one of --decode-json or --prefill-json")

    env = primary.get("env") or {}
    utc_dt = parse_timestamp(env.get("timestamp"))
    decode_block = extract_decode(decode_data) if decode_data else None
    prefill_block = extract_prefill(prefill_data) if prefill_data else None
    if prefill_block is None and decode_data is not None:
        prefill_block = extract_prefill(decode_data)
    conc_block = extract_concurrency(decode_data) if decode_data else None
    if conc_block is None and prefill_data is not None:
        conc_block = extract_concurrency(prefill_data)

    eid = run_id or f"{model_key}__{utc_dt.strftime('%Y%m%dT%H%MZ')}__{radiance_version.replace(' ', '_')}"
    entry = {
        "id": eid,
        "model_key": model_key,
        "timestamp_utc": utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "date_cst": utc_dt.astimezone(CENTRAL).strftime("%Y-%m-%d"),
        "radiance_version": radiance_version,
        "label": label,
        "power_w": power_w,
        "served_model": env.get("model") or model_key,
        "betterbench_version": primary.get("betterbench_version") or "26.12.2.2",
        "notes": notes,
        "decode": decode_block,
        "prefill": prefill_block,
    }
    if conc_block:
        entry["concurrency"] = conc_block
    return entry


def load_history(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text())
    return {
        "schema_version": 1,
        "hardware": "4x AMD Radeon AI PRO R9700 (128 GiB VRAM, gfx1201, ROCm 10.1.0-full, 210 W / 0 mV)",
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "models": MODEL_CATALOG,
        "runs": [],
    }


def save_history(path: Path, hist: dict[str, Any]) -> None:
    hist["hardware"] = "4x AMD Radeon AI PRO R9700 (128 GiB VRAM, gfx1201, ROCm 10.1.0-full, 210 W / 0 mV)"
    hist["models"] = MODEL_CATALOG
    hist["runs"] = sorted(hist["runs"], key=lambda r: (r["timestamp_utc"], r["model_key"]))
    latest_ts = max(
        (parse_timestamp(r["timestamp_utc"]) for r in hist["runs"]),
        default=dt.datetime.now(dt.timezone.utc),
    )
    hist["updated_utc"] = latest_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    hist["updated_cst"] = format_central(latest_ts)
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(hist["runs"]) > 50:
        path.write_text(json.dumps(hist, separators=(",", ":")) + "\n")
    else:
        path.write_text(json.dumps(hist, indent=2) + "\n")


def latest_by_model(hist: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for run in hist.get("runs", []):
        mk = run["model_key"]
        prev = out.get(mk)
        if prev is None or run["timestamp_utc"] >= prev["timestamp_utc"]:
            out[mk] = run
    return out


def load_highlights(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {
            "schema_version": 1,
            "build_label": "Radiance v2.13.0 + TP4-Lab",
            "updated_cst": "",
            "highlights": [],
        }
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("highlights"), list):
        raise ValueError(f"Invalid highlights file: {path}")
    return data


def compute_sync_tag(hist: dict[str, Any], highlights: dict[str, Any] | None = None) -> str:
    base = re.sub(r"[^0-9A-Za-z]", "", str(hist.get("updated_utc") or ""))
    if highlights and highlights.get("highlights"):
        h_digest = hashlib.sha256(
            json.dumps(highlights, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:8]
        return f"{base}-{h_digest}" if base else h_digest
    return base


def render_summary_svg_text(hist: dict[str, Any], highlights: dict[str, Any] | None = None) -> str:
    latest = latest_by_model(hist)
    rows: list[dict[str, Any]] = []
    for mk, meta in MODEL_CATALOG.items():
        if meta.get("retired"):
            continue
        run = latest.get(mk)
        if not run:
            continue
        dec = (run.get("decode") or {}).get("weighted_tps")
        ttft = (run.get("decode") or {}).get("ttft_p50_ms")
        pf = run.get("prefill") or {}
        depths = pf.get("depths") or {}
        pf64 = (depths.get("64000") or {}).get("pp_tps")
        pf16 = (depths.get("16000") or {}).get("pp_tps")
        if pf64 is not None:
            pf_headline = pf64
            pf_depth = 64000
        else:
            pf_headline = pf.get("headline_tps")
            pf_depth = pf.get("headline_depth") or 64000
        if dec is None and pf_headline is None:
            continue
        rows.append(
            {
                "key": mk,
                "name": meta["name"],
                "quant": meta["quant"],
                "file": meta.get("file", ""),
                "color": meta["color"],
                "decode": dec or 0.0,
                "prefill": pf_headline or 0.0,
                "prefill_depth": pf_depth,
                "prefill_16k": pf16,
                "prefill_64k": pf64,
                "ttft": ttft,
                "c4": run_conc_tps(run, 4, meta.get("readme_notes", "")),
                "c8": run_conc_tps(run, 8, meta.get("readme_notes", "")),
                "c16": run_conc_tps(run, 16, meta.get("readme_notes", "")),
                "version": run.get("radiance_version") or "",
                "default_live": bool(meta.get("default_live")),
            }
        )

    rows.sort(key=lambda r: r["decode"], reverse=True)
    if not rows:
        return ""

    max_dec = max(max(r["decode"] for r in rows), 100.0)
    max_pf = max(max(r["prefill"] for r in rows), 1000.0)

    width = 1210
    pad_x = 28
    header_h = 84
    col_header_h = 30
    row_h = 62
    footer_h = 44
    height = header_h + col_header_h + len(rows) * row_h + footer_h

    name_x = pad_x
    dec_x = 396
    dec_w = 312
    pf_x = 806
    pf_w = 290

    updated_cst = hist.get("updated_cst") or format_central(dt.datetime.now(dt.timezone.utc))
    build_label = (highlights or {}).get("build_label") or "Radiance v2.14.0 + TP4-Lab"

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="RadianceTP4-Lab production model decode and prefill benchmarks">',
        "<defs>",
        "  <style>",
        '    .bg { fill: #0d1117; stroke: #262c36; stroke-width: 1; }',
        '    .title { fill: #e6edf3; font: 700 18px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }',
        '    .sub { fill: #8b949e; font: 400 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }',
        '    .col { fill: #8b949e; font: 600 11px ui-monospace, SFMono-Regular, Menlo, monospace; letter-spacing: 0.06em; }',
        '    .mname { fill: #e6edf3; font: 600 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }',
        '    .mmeta { fill: #8b949e; font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; }',
        '    .val { fill: #e6edf3; font: 700 12.5px ui-monospace, SFMono-Regular, Menlo, monospace; }',
        '    .valm { fill: #8b949e; font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; }',
        '    .track { fill: #161b22; }',
        '    .grid { stroke: #21262d; stroke-width: 1; }',
        '    .badge { fill: #1f2937; stroke: #30363d; stroke-width: 1; }',
        '    .badge-txt { fill: #e6edf3; font: 600 10px ui-monospace, SFMono-Regular, Menlo, monospace; }',
        '    .live { fill: #132a1c; stroke: #2ea043; stroke-width: 1; }',
        '    .live-txt { fill: #3fb950; font: 600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace; }',
        "  </style>",
        f'  <clipPath id="model-col"><rect x="{name_x}" y="0" width="{dec_x - name_x - 14}" height="{height}" /></clipPath>',
        "</defs>",
        f'<rect class="bg" x="0.5" y="0.5" width="{width-1}" height="{height-1}" rx="10" />',
        f'<text class="title" x="{pad_x}" y="34">RadianceTP4-Lab · Production Model Speeds (4x R9700, 210 W)</text>',
        f'<text class="sub" x="{pad_x}" y="56">{html.escape(build_label)} · BetterBench 26.12.2.2 weighted decode &amp; 64K cold prefill</text>',
        f'<rect class="badge" x="{width - pad_x - 196}" y="20" width="196" height="24" rx="12" />',
        f'<text class="badge-txt" x="{width - pad_x - 98}" y="35.5" text-anchor="middle">gfx1201 · 128 GiB VRAM</text>',
        f'<line class="grid" x1="{pad_x}" y1="{header_h - 6}" x2="{width - pad_x}" y2="{header_h - 6}" />',
    ]

    ch_y = header_h + 15
    parts.append(f'<text class="col" x="{name_x}" y="{ch_y}">MODEL</text>')
    parts.append(f'<text class="col" x="{dec_x}" y="{ch_y}">WEIGHTED DECODE (TOK/S)</text>')
    parts.append(f'<text class="col" x="{pf_x}" y="{ch_y}">PREFILL 64K (TOK/S)</text>')

    y0 = header_h + col_header_h
    for idx, r in enumerate(rows):
        ry = y0 + idx * row_h
        if idx > 0:
            parts.append(f'<line class="grid" x1="{pad_x}" y1="{ry}" x2="{width - pad_x}" y2="{ry}" />')

        # Model label + quant subline + filename subline
        name_esc = html.escape(r["name"])
        quant_esc = html.escape(r["quant"])
        file_esc = html.escape(r["file"])
        parts.append(f'<circle cx="{name_x + 5}" cy="{ry + 16}" r="4" fill="{r["color"]}" />')
        parts.append(f'<text class="mname" x="{name_x + 16}" y="{ry + 20}">{name_esc}</text>')
        if r["default_live"]:
            parts.append(f'<rect class="live" x="{name_x + 178}" y="{ry + 9}" width="40" height="15" rx="7.5" />')
            parts.append(f'<text class="live-txt" x="{name_x + 198}" y="{ry + 19.5}" text-anchor="middle">LIVE</text>')
        parts.append(f'<text class="mmeta" x="{name_x + 16}" y="{ry + 36}" clip-path="url(#model-col)">{quant_esc}</text>')
        if file_esc:
            parts.append(f'<text class="mmeta" x="{name_x + 16}" y="{ry + 51}" clip-path="url(#model-col)">{file_esc}</text>')

        # Decode bar
        bar_y = ry + 18
        bar_h = 16
        dec_bw = max(4.0, (r["decode"] / max_dec) * dec_w) if r["decode"] > 0 else 0.0
        parts.append(f'<rect class="track" x="{dec_x}" y="{bar_y}" width="{dec_w}" height="{bar_h}" rx="4" />')
        if dec_bw > 0:
            parts.append(f'<rect x="{dec_x}" y="{bar_y}" width="{dec_bw:.1f}" height="{bar_h}" rx="4" fill="#e5484d" />')
        dec_lbl = f'{r["decode"]:.1f}' if r["decode"] > 0 else "—"
        sub_bits = []
        if r["ttft"] is not None:
            sub_bits.append(f'TTFT {r["ttft"]:.0f} ms')
        for lv, key in ((4, "c4"), (8, "c8"), (16, "c16")):
            if r.get(key) is not None:
                sub_bits.append(f'c{lv} {r[key]:.0f}')
        ttft_lbl = " · ".join(sub_bits)
        parts.append(f'<text class="val" x="{dec_x + dec_w + 10}" y="{ry + 30}">{dec_lbl}</text>')
        if ttft_lbl:
            parts.append(f'<text class="valm" x="{dec_x}" y="{ry + 46}">{html.escape(ttft_lbl)}</text>')

        # Prefill bar
        pf_bw = max(4.0, (r["prefill"] / max_pf) * pf_w) if r["prefill"] > 0 else 0.0
        parts.append(f'<rect class="track" x="{pf_x}" y="{bar_y}" width="{pf_w}" height="{bar_h}" rx="4" />')
        if pf_bw > 0:
            parts.append(f'<rect x="{pf_x}" y="{bar_y}" width="{pf_bw:.1f}" height="{bar_h}" rx="4" fill="#f59e0b" />')
        pf_lbl = f'{r["prefill"]:,.0f}' if r["prefill"] > 0 else "—"
        parts.append(f'<text class="val" x="{pf_x + pf_w + 10}" y="{ry + 30}">{pf_lbl}</text>')
        if r["prefill"] > 0:
            depth_k = int(round(r["prefill_depth"] / 1000))
            parts.append(f'<text class="valm" x="{pf_x}" y="{ry + 46}">@{depth_k}K cold prompt</text>')

    fy = height - 16
    parts.append(f'<line class="grid" x1="{pad_x}" y1="{height - footer_h + 4}" x2="{width - pad_x}" y2="{height - footer_h + 4}" />')
    parts.append(f'<text class="sub" x="{pad_x}" y="{fy}">Updated {html.escape(updated_cst)} · Source: docs/benchmarks/history.json</text>')
    parts.append(f'<text class="valm" x="{width - pad_x}" y="{fy}" text-anchor="end">Interactive history &amp; filters: pearcenator.github.io/RadianceTP4-Lab</text>')
    parts.append("</svg>\n")

    return "\n".join(parts)


def render_summary_svg(hist: dict[str, Any], svg_path: Path, highlights: dict[str, Any] | None = None) -> None:
    text = render_summary_svg_text(hist, highlights)
    if not text:
        return
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(text)


README_START = "<!-- BENCHMARKS-TABLE:START -->"
README_END = "<!-- BENCHMARKS-TABLE:END -->"
HIGHLIGHTS_START = "<!-- RECENT-HIGHLIGHTS:START -->"
HIGHLIGHTS_END = "<!-- RECENT-HIGHLIGHTS:END -->"


def render_readme_highlights(highlights: dict[str, Any]) -> str:
    items = highlights.get("highlights") or []
    updated_cst = highlights.get("updated_cst") or ""
    lines = [
        HIGHLIGHTS_START,
        "## Recent Highlights",
        "",
    ]
    if updated_cst:
        lines.append(
            f"_Significant engine, preset, and benchmark updates auto-synced from [`docs/highlights.json`](docs/highlights.json) onto both this README and the [interactive dashboard](https://pearcenator.github.io/RadianceTP4-Lab/) · updated {updated_cst}._"
        )
        lines.append("")
    for item in items[:6]:
        date_s = str(item.get("date_cst") or "").strip()
        cat_s = str(item.get("category") or "").strip()
        title_s = str(item.get("title") or "").strip()
        summary_s = str(item.get("summary") or "").strip()
        stats = [str(s).strip() for s in (item.get("stats") or []) if str(s).strip()]
        prefix = f"**{date_s}**" if date_s else ""
        if cat_s:
            prefix = f"{prefix} (`{cat_s}`)" if prefix else f"(`{cat_s}`)"
        stat_str = f" (`{' · '.join(stats)}`)" if stats else ""
        head = f"{prefix} — **{title_s}**{stat_str}:" if prefix else f"**{title_s}**{stat_str}:"
        lines.append(f"- {head} {summary_s}")
    lines.append(HIGHLIGHTS_END)
    return "\n".join(lines)


def render_readme_table(hist: dict[str, Any], highlights: dict[str, Any] | None = None) -> str:
    latest = latest_by_model(hist)
    rows: list[tuple[float, str]] = []
    for mk, meta in MODEL_CATALOG.items():
        if meta.get("retired"):
            continue
        run = latest.get(mk)
        if not run:
            continue
        dec = run.get("decode") or {}
        wtps = dec.get("weighted_tps") or 0.0
        ttft = dec.get("ttft_p50_ms")
        cats = dec.get("categories") or {}
        code_tps = (cats.get("code") or {}).get("decode_tps")
        reas_tps = (cats.get("reasoning") or {}).get("decode_tps")
        pf = run.get("prefill") or {}
        depths = pf.get("depths") or {}
        pf64 = (depths.get("64000") or {}).get("pp_tps")
        if pf64 is None:
            pf64 = pf.get("headline_tps")
        name_md = f"**{meta['name']}**"
        if meta.get("default_live"):
            name_md += " *(default live)*"
        dec_md = f"**{wtps:.1f} tok/s**" if wtps else "—"
        pf_md = f"**{pf64:,.0f} tok/s**" if pf64 else "—"
        c4 = run_conc_tps(run, 4, meta.get("readme_notes", ""))
        c8 = run_conc_tps(run, 8, meta.get("readme_notes", ""))
        c16 = run_conc_tps(run, 16, meta.get("readme_notes", ""))
        c_bits = []
        if c4 is not None:
            c_bits.append(f"c4 {c4:.0f}")
        if c8 is not None:
            c_bits.append(f"c8 {c8:.0f}")
        if c16 is not None:
            c_bits.append(f"c16 {c16:.0f}")
        conc_md = " / ".join(c_bits) if c_bits else "—"
        cr_md = (
            f"{code_tps:.1f} / {reas_tps:.1f}"
            if code_tps is not None and reas_tps is not None
            else "—"
        )
        ttft_md = f"{ttft:.0f} ms" if ttft is not None else "—"
        kld = meta.get("kld") or {}
        k_st = kld.get("status")
        k_mean = kld.get("mean")
        k_top1 = kld.get("top1_pct")
        if k_st == "verified" and k_mean is not None:
            kld_md = f"**`{k_mean:.4f}`**" + (f" ({k_top1:.1f}%)" if k_top1 is not None else "")
        elif k_st == "qualified" and k_mean is not None:
            kld_md = f"`{k_mean:.4f}`* *(re-verify)*"
        else:
            kld_md = "_TBD_"
        cfg = meta["config"]
        cfg_md = f"[`{cfg}`]({cfg}){meta.get('extra_config_md', '')}"
        notes = meta.get("readme_notes") or run.get("notes") or ""
        line = (
            f"| {name_md} | {meta.get('role', meta['quant'])} | "
            f"{meta.get('weights_md', meta.get('file', ''))} | "
            f"{kld_md} | {dec_md} | {pf_md} | {conc_md} | {cr_md} | {ttft_md} | {notes} | {cfg_md} |"
        )
        rows.append((wtps, line))

    rows.sort(key=lambda r: r[0], reverse=True)
    updated_cst = hist.get("updated_cst") or format_central(dt.datetime.now(dt.timezone.utc))
    build_label = (highlights or {}).get("build_label") or "Radiance v2.14.0 + TP4-Lab"
    header = [
        README_START,
        f"Measured on **{build_label}** (`BetterBench v26.12.2.2`, `210 W / 0 mV` per card, `tp-wire: exact`, PCIe 4.0 x16 root ports; auto-synced from [`docs/benchmarks/history.json`](docs/benchmarks/history.json) via [`scripts/record_benchmark.py`](scripts/record_benchmark.py) · updated {updated_cst}):",
        "",
        "| Model | Role / Quant | Container / Weights | Native Mean KLD (Top-1) | Weighted Decode | Prefill 64K | Concurrency (c4 / c8) | Code / Reasoning | TTFT p50 | Notes / Required Env | TP4 Config |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    return "\n".join(header + [line for _, line in rows] + [README_END])


def sync_readme(
    hist: dict[str, Any],
    readme_path: Path,
    highlights: dict[str, Any] | None = None,
    check_only: bool = False,
) -> bool:
    if not readme_path.exists():
        return True
    cur = readme_path.read_text()
    new_text = cur

    if highlights and highlights.get("highlights"):
        h0 = new_text.find(HIGHLIGHTS_START)
        h1 = new_text.find(HIGHLIGHTS_END)
        if h0 < 0 or h1 < 0 or h1 < h0:
            if check_only:
                return False
        else:
            want_hl = render_readme_highlights(highlights)
            new_text = new_text[:h0] + want_hl + new_text[h1 + len(HIGHLIGHTS_END):]

    i0 = new_text.find(README_START)
    i1 = new_text.find(README_END)
    if i0 < 0 or i1 < 0 or i1 < i0:
        return not check_only
    want_block = render_readme_table(hist, highlights)
    new_text = new_text[:i0] + want_block + new_text[i1 + len(README_END):]
    # Bust GitHub's Camo/CDN image cache whenever history.json or highlights.json updates so summary.svg never shows stale numbers.
    vtag = compute_sync_tag(hist, highlights)
    if vtag:
        new_text = re.sub(
            r"docs/benchmarks/summary\.svg(?:\?v=[0-9A-Za-z_-]+)?",
            f"docs/benchmarks/summary.svg?v={vtag}",
            new_text,
        )
    if check_only:
        return new_text == cur
    if new_text != cur:
        readme_path.write_text(new_text)
    return True


def sync_dashboard(
    hist: dict[str, Any],
    dashboard_path: Path | None,
    highlights: dict[str, Any] | None = None,
    check_only: bool = False,
) -> bool:
    if dashboard_path is None or not dashboard_path.exists():
        return True
    cur = dashboard_path.read_text()
    vtag = compute_sync_tag(hist, highlights)
    if not vtag:
        return True
    pat = re.compile(r'(const DASHBOARD_DATA_VERSION = ")[^"]*(";\s*)')
    if not pat.search(cur):
        return False if check_only else True
    new_text = pat.sub(rf'\g<1>{vtag}\g<2>', cur, count=1)
    if check_only:
        return new_text == cur
    if new_text != cur:
        dashboard_path.write_text(new_text)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Record BetterBench JSON runs and regenerate README SVG, highlights, table, and dashboard stamp.")
    ap.add_argument("--history", type=Path, default=Path("docs/benchmarks/history.json"))
    ap.add_argument("--svg", type=Path, default=Path("docs/benchmarks/summary.svg"))
    ap.add_argument("--readme", type=Path, default=Path("README.md"))
    ap.add_argument("--highlights", type=Path, default=None)
    ap.add_argument("--dashboard", type=Path, default=None)
    ap.add_argument("--render-only", action="store_true", help="Only regenerate summary.svg, README.md, and dashboard stamp from history.json + highlights.json")
    ap.add_argument("--check", action="store_true", help="Verify summary.svg, README.md, and docs/index.html match history.json + highlights.json without writing")
    ap.add_argument("--model-key", choices=sorted(MODEL_CATALOG.keys()))
    ap.add_argument("--radiance-version", default="v2.14.0")
    ap.add_argument("--label", default="")
    ap.add_argument("--decode-json", type=Path)
    ap.add_argument("--prefill-json", type=Path)
    ap.add_argument("--notes", default="")
    ap.add_argument("--power-w", type=int, default=210)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()

    docs_dir = args.history.parent.parent if args.history.parent.name == "benchmarks" else args.readme.parent / "docs"
    highlights_path = args.highlights if args.highlights is not None else docs_dir / "highlights.json"
    dashboard_path = args.dashboard if args.dashboard is not None else docs_dir / "index.html"

    hist = load_history(args.history)
    highlights = load_highlights(highlights_path) if highlights_path.exists() else None
    if args.check:
        ok_svg = args.svg.exists() and args.svg.read_text() == render_summary_svg_text(hist, highlights)
        ok_readme = sync_readme(hist, args.readme, highlights, check_only=True)
        ok_dash = sync_dashboard(hist, dashboard_path, highlights, check_only=True)
        if not ok_svg or not ok_readme or not ok_dash:
            raise SystemExit(
                f"Benchmark/dashboard drift detected: summary.svg={'ok' if ok_svg else 'STALE'}, "
                f"README.md={'ok' if ok_readme else 'STALE'}, "
                f"docs/index.html={'ok' if ok_dash else 'STALE'}. "
                f"Run: python3 scripts/record_benchmark.py --render-only"
            )
        print("Benchmarks & dashboard in sync (history.json + highlights.json == summary.svg == README.md == docs/index.html)")
        return

    if not args.render_only:
        if not args.model_key:
            ap.error("--model-key is required unless --render-only is set")
        entry = build_entry(
            model_key=args.model_key,
            radiance_version=args.radiance_version,
            label=args.label or args.radiance_version,
            decode_json=args.decode_json,
            prefill_json=args.prefill_json,
            notes=args.notes,
            power_w=args.power_w,
            run_id=args.run_id,
        )
        hist["runs"] = [r for r in hist["runs"] if r.get("id") != entry["id"]]
        hist["runs"].append(entry)
        save_history(args.history, hist)
        print(
            f"Recorded {entry['id']}: decode={((entry['decode'] or {}).get('weighted_tps'))} tok/s, "
            f"prefill64k={((entry['prefill'] or {}).get('headline_tps'))} tok/s"
        )
    else:
        save_history(args.history, hist)
    render_summary_svg(hist, args.svg, highlights)
    sync_readme(hist, args.readme, highlights)
    sync_dashboard(hist, dashboard_path, highlights)
    print(f"Wrote {args.svg}, synced {args.readme}, and stamped {dashboard_path}")


if __name__ == "__main__":
    main()
