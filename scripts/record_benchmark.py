#!/usr/bin/env python3
"""Ingest BetterBench 0.6.1 JSON runs into docs/benchmarks/history.json
and regenerate docs/benchmarks/summary.svg for README.md.

Standard-library only (Python 3.10+).
"""
from __future__ import annotations

import argparse
import datetime as dt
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
        "quant": "IQ6R + MTP-11 + OpenCast v2",
        "file": "qwen4-35b-a3b-iq6r-long-mtp.rad",
        "tp": 4,
        "config": "configs/tp4-qwen4-35b-opencast.yaml",
        "color": "#e5484d",
        "role": "35B-A3B MoE (`IQ6R` + MTP-11 + OpenCast `4.1.0`)",
        "weights_md": "Local IQ6R + `.ocast` v2 (or [StillDeadcode IQ8R-RTN](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn))",
        "readme_notes": "5p (`4K/48G/tip-only`, `HC_QUANT_E4M3=1`), `p99 12.0 ms`, `16K PF 11,388`, `19.57 GiB` KV",
    },
    "qwen38-flash-next": {
        "name": "Qwen 3.8 Flash Next",
        "short": "Qwen 3.8 Flash",
        "quant": "IQR-V4 · all_vram · i8 KV",
        "file": "qwen3.8-next-flash-iqr-v4.rad",
        "tp": 4,
        "config": "configs/tp4-qwen38-flash-next.yaml",
        "color": "#f97316",
        "role": "MoE (`IQR-V4`, 114 GiB, `all_vram`, i8 KV)",
        "weights_md": "[StillDeadcode/qwen3.8-next-flash-iqr-v4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4)",
        "readme_notes": "5p (`4K/n9`, `prefill-span: 4`, `tip-only`, `checkpoint-interval` default), `10.58 GiB/card` KV, `p99 14.9 ms`, `c=8 767.8`, `16K PF 8,573`, `64K PF 8,536`",
    },
    "mistral-nano-95b": {
        "name": "Mistral Nano 95B",
        "short": "Mistral Nano 95B",
        "quant": "IQ8R · all_vram · MTP-4",
        "file": "nemochonk-nano-iq8r-head-tp4.rad",
        "tp": 4,
        "config": "configs/tp4-nemochonk-nano-allvram.yaml",
        "color": "#38bdf8",
        "role": "95B-A7B latent MoE (`IQ8R`, `all_vram`, MTP-4)",
        "weights_md": "[StillDeadcode/mistral-5-nano-iq8r-rtn](https://huggingface.co/StillDeadcode/mistral-5-nano-iq8r-rtn) or [Pearcenator TP4 RAD](https://huggingface.co/Pearcenator/NemoChonk-Nano-95B-IQ8R-Head-TP4-RAD)",
        "readme_notes": "20p Wave C (`dot4 MXFP4 T<=320`, `mqa_sparse_pair_h256`), `p99 9.2 ms`, `c=8 951.2`, `c=16 954.9`, `16K PF 13,831`",
    },
    "hy4.1-flash": {
        "name": "Hy4.1 Flash",
        "short": "Hy4.1 Flash",
        "quant": "IQR-V4 4.66 bpw · DFly2.1-5 · 256K i8 KV",
        "file": "hy41-flash-iqr-v4-4.66bpw.rad",
        "tp": 4,
        "config": "configs/tp4-hy41-flash.yaml",
        "color": "#22c55e",
        "default_live": True,
        "role": "220B MoE + Engram + DFly2.1 (`4.66 bpw` IQR-V4 `v2`, 154 GiB, 256K i8 KV)",
        "weights_md": "[`hy41-flash-iqr-v4-4.66bpw.rad`](https://huggingface.co/Pearcenator/Hy4.1-flash-IQR-V4-4.66bpw-RAD)",
        "readme_notes": "5p PR #4/#5/#7 (`spec=5`, `mb=8k`, `ckpt=8k`, `hp=24576`, `shadow=4`, `RADIANCE_HY4_INDEXER=fp8`), `p99 16.6 ms`, `c=4 347.1`, `c=8 442.3`, `16K PF 6,158`, `64K PF 5,862`, `mean KLD 0.07703` / `94.35%` top-1",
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
        "role": "MoE (`IQ8R` + `IQR-V4`, 121 GiB, DSpark-7)",
        "weights_md": "Local `ernie55-u21.rad` (or [gostar77 IQ8R + DSpark](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance))",
        "readme_notes": "5p (`prefill-span: 4`, `copyless-residents`, `shadow=4`, TP4 `ar_mhc_post`), `p99 32.5 ms`, `16K PF 2,607`, `3.78 GiB/card` KV",
    },
    "mistral-flash-422b": {
        "name": "Mistral Flash 422B",
        "short": "Mistral Flash 422B",
        "quant": "Pruned IQ3R GPTQ · MTP-3 + Suffix",
        "file": "nemochonk-flash-422b-pruned-iq3r-gptq.rad",
        "tp": 4,
        "config": "configs/tp4-nemochonk-flash-256gib.yaml",
        "color": "#ec4899",
        "role": "422B-A24B latent MoE (`IQ3R` `u3`/`u4` GPTQ, 165.6 GiB, MTP-3 + Suffix)",
        "weights_md": "[Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-GPTQ-RAD](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-GPTQ-RAD)",
        "extra_config_md": " / [`TP2 192G`](configs/tp2-nemochonk-flash-192gib.yaml)",
        "readme_notes": "5p PR #4/#5/#7 (`4K`, `hp=65536`, `shadow=4`, staggered P2P + EarlyTiering), `p99 22.3 ms` (`-3.5 ms`), `c=4 276.5`, `c=8 316.0`, `16K PF 4,635`, `64K PF 4,749`",
    },
    "hemmingway-1.5": {
        "name": "Hemmingway 1.5",
        "short": "Hemmingway 1.5",
        "quant": "IQ4R-S · TP2 all_vram · MTP-5",
        "file": "hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq.rad",
        "tp": 2,
        "config": "configs/tp4-hemmingway-1.5.yaml",
        "color": "#14b8a6",
        "role": "27B fine-tune (`IQ4R-S`, 14 GiB, TP2 `all_vram`)",
        "weights_md": "[gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq](https://huggingface.co/gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq)",
        "readme_notes": "TP2 `all_vram` with adaptive MTP-5 (`16K PF 3,870`, retained from v2.11.0 baseline)",
    },
    "deepseek-v41-flash": {
        "name": "DeepSeek V4.1 Flash 1214",
        "short": "DeepSeek V4.1",
        "quant": "V2 1.83 bpw · MXFP4 DSpark · RAM Engram",
        "file": "deepseek-v4.1-flash-1214-tp4-phaseb-b5-mxfp4.rad",
        "tp": 4,
        "config": "configs/tp4-ds41-256gib.yaml",
        "color": "#f59e0b",
        "role": "MoE + MLA + Engram + MXFP4 DSpark (`1.83 bpw` IQR-V4, 236.1 GiB, 256K fp8 KV)",
        "weights_md": "[Pearcenator/DeepSeek-V4.1-Flash-1214-V2-IQR-V4-1.83bpw-RAD](https://huggingface.co/Pearcenator/DeepSeek-V4.1-Flash-1214-V2-IQR-V4-1.83bpw-RAD)",
        "extra_config_md": " / [21-preset matrix](configs/tp2-ds41-128gib.yaml)",
        "readme_notes": "5p PR #4/#5/#7 (`256K fp8 KV`, `draft-suffix: on`, `conf_resolve` fix, `U1_PACK10`, `INDEX_SHORT`, 1D `moe_gather`), `p99 28.6 ms`, `16K PF 6,620`, `64K PF 7,516` (20p Batch 5: `121.9` dec, `c=8 240.3`)",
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
        "readme_notes": "5p PR #4/#5/#7 (`thr_sp=512`, `int4` sandwich, staggered P2P, RAM vision tower), `p99 22.1 ms`, `c=4 562.4`, `c=8 704.3`, `16K PF 5,605`, `64K PF 5,350`",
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

    eid = run_id or f"{model_key}__{utc_dt.strftime('%Y%m%dT%H%MZ')}__{radiance_version.replace(' ', '_')}"
    return {
        "id": eid,
        "model_key": model_key,
        "timestamp_utc": utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "date_cst": utc_dt.astimezone(CENTRAL).strftime("%Y-%m-%d"),
        "radiance_version": radiance_version,
        "label": label,
        "power_w": power_w,
        "served_model": env.get("model") or model_key,
        "betterbench_version": primary.get("betterbench_version") or "0.6.1",
        "notes": notes,
        "decode": decode_block,
        "prefill": prefill_block,
    }


def load_history(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text())
    return {
        "schema_version": 1,
        "hardware": "4x AMD Radeon AI PRO R9700 (128 GiB VRAM, gfx1201, ROCm 7.2, 210 W / -70 mV)",
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "models": MODEL_CATALOG,
        "runs": [],
    }


def save_history(path: Path, hist: dict[str, Any]) -> None:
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


def render_summary_svg_text(hist: dict[str, Any]) -> str:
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
        f'<text class="sub" x="{pad_x}" y="56">Radiance v2.13.0 + TP4-Lab (Waves A-F + Batch 5 + PRs #4/#5/#7) · BetterBench 26.12.2.2 weighted decode &amp; 64K cold prefill</text>',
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
        ttft_lbl = f'TTFT {r["ttft"]:.0f} ms' if r["ttft"] is not None else ""
        parts.append(f'<text class="val" x="{dec_x + dec_w + 10}" y="{ry + 30}">{dec_lbl}</text>')
        if ttft_lbl:
            parts.append(f'<text class="valm" x="{dec_x}" y="{ry + 46}">{ttft_lbl}</text>')

        # Prefill bar
        pf_bw = max(4.0, (r["prefill"] / max_pf) * pf_w) if r["prefill"] > 0 else 0.0
        parts.append(f'<rect class="track" x="{pf_x}" y="{bar_y}" width="{pf_w}" height="{bar_h}" rx="4" />')
        if pf_bw > 0:
            parts.append(f'<rect x="{pf_x}" y="{bar_y}" width="{pf_bw:.1f}" height="{bar_h}" rx="4" fill="#f59e0b" />')
        pf_lbl = f'{r["prefill"]:,.0f}' if r["prefill"] > 0 else "—"
        parts.append(f'<text class="val" x="{pf_x + pf_w + 10}" y="{ry + 30}">{pf_lbl}</text>')
        if r["prefill"] > 0:
            depth_k = int(round(r["prefill_depth"] / 1000))
            sec_lbl = ""
            if depth_k == 64 and r.get("prefill_16k") is not None:
                sec_lbl = f' · 16K: {r["prefill_16k"]:,.0f}'
            elif r.get("prefill_64k") and r["prefill_64k"] > r["prefill"] * 1.01:
                sec_lbl = f' · 64K: {r["prefill_64k"]:,.0f}'
            parts.append(f'<text class="valm" x="{pf_x}" y="{ry + 46}">@{depth_k}K prompt{sec_lbl}</text>')

    fy = height - 16
    parts.append(f'<line class="grid" x1="{pad_x}" y1="{height - footer_h + 4}" x2="{width - pad_x}" y2="{height - footer_h + 4}" />')
    parts.append(f'<text class="sub" x="{pad_x}" y="{fy}">Updated {html.escape(updated_cst)} · Source: docs/benchmarks/history.json</text>')
    parts.append(f'<text class="valm" x="{width - pad_x}" y="{fy}" text-anchor="end">Interactive history &amp; filters: pearcenator.github.io/RadianceTP4-Lab</text>')
    parts.append("</svg>\n")

    return "\n".join(parts)


def render_summary_svg(hist: dict[str, Any], svg_path: Path) -> None:
    text = render_summary_svg_text(hist)
    if not text:
        return
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(text)


README_START = "<!-- BENCHMARKS-TABLE:START -->"
README_END = "<!-- BENCHMARKS-TABLE:END -->"


def render_readme_table(hist: dict[str, Any]) -> str:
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
        cr_md = (
            f"{code_tps:.1f} / {reas_tps:.1f}"
            if code_tps is not None and reas_tps is not None
            else "—"
        )
        ttft_md = f"{ttft:.0f} ms" if ttft is not None else "—"
        cfg = meta["config"]
        cfg_md = f"[`{cfg}`]({cfg}){meta.get('extra_config_md', '')}"
        notes = meta.get("readme_notes") or run.get("notes") or ""
        line = (
            f"| {name_md} | {meta.get('role', meta['quant'])} | "
            f"{meta.get('weights_md', meta.get('file', ''))} | "
            f"{dec_md} | {pf_md} | {cr_md} | {ttft_md} | {notes} | {cfg_md} |"
        )
        rows.append((wtps, line))

    rows.sort(key=lambda r: r[0], reverse=True)
    updated_cst = hist.get("updated_cst") or format_central(dt.datetime.now(dt.timezone.utc))
    header = [
        README_START,
        f"Measured on **Radiance `v2.13.0` + TP4-Lab (Waves A–F + Batch 5 + PRs #4/#5/#7)** (`BetterBench v26.12.2.2`, `210 W` per card, `tp-wire: exact`, PCIe 4.0 x16 root ports; auto-synced from [`docs/benchmarks/history.json`](docs/benchmarks/history.json) via [`scripts/record_benchmark.py`](scripts/record_benchmark.py) · updated {updated_cst}):",
        "",
        "| Model | Role / Quant | Container / Weights | Weighted Decode | Prefill 64K | Code / Reasoning | TTFT p50 | Notes / Required Env | TP4 Config |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    return "\n".join(header + [line for _, line in rows] + [README_END])


def sync_readme(hist: dict[str, Any], readme_path: Path, check_only: bool = False) -> bool:
    if not readme_path.exists():
        return True
    cur = readme_path.read_text()
    i0 = cur.find(README_START)
    i1 = cur.find(README_END)
    if i0 < 0 or i1 < 0 or i1 < i0:
        return True
    want_block = render_readme_table(hist)
    new_text = cur[:i0] + want_block + cur[i1 + len(README_END):]
    # Bust GitHub's Camo/CDN image cache whenever history.json updates so summary.svg never shows stale numbers.
    vtag = re.sub(r"[^0-9A-Za-z]", "", str(hist.get("updated_utc") or ""))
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Record BetterBench JSON runs and regenerate README SVG + table.")
    ap.add_argument("--history", type=Path, default=Path("docs/benchmarks/history.json"))
    ap.add_argument("--svg", type=Path, default=Path("docs/benchmarks/summary.svg"))
    ap.add_argument("--readme", type=Path, default=Path("README.md"))
    ap.add_argument("--render-only", action="store_true", help="Only regenerate summary.svg and README.md from history.json")
    ap.add_argument("--check", action="store_true", help="Verify summary.svg and README.md match history.json without writing")
    ap.add_argument("--model-key", choices=sorted(MODEL_CATALOG.keys()))
    ap.add_argument("--radiance-version", default="v2.13.0")
    ap.add_argument("--label", default="")
    ap.add_argument("--decode-json", type=Path)
    ap.add_argument("--prefill-json", type=Path)
    ap.add_argument("--notes", default="")
    ap.add_argument("--power-w", type=int, default=210)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()

    hist = load_history(args.history)
    if args.check:
        ok_svg = args.svg.exists() and args.svg.read_text() == render_summary_svg_text(hist)
        ok_readme = sync_readme(hist, args.readme, check_only=True)
        if not ok_svg or not ok_readme:
            raise SystemExit(
                f"Benchmark drift detected: summary.svg={'ok' if ok_svg else 'STALE'}, "
                f"README.md={'ok' if ok_readme else 'STALE'}. Run: python3 scripts/record_benchmark.py --render-only"
            )
        print("Benchmarks in sync (history.json == summary.svg == README.md)")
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
    render_summary_svg(hist, args.svg)
    sync_readme(hist, args.readme)
    print(f"Wrote {args.svg} and synced {args.readme}")


if __name__ == "__main__":
    main()
