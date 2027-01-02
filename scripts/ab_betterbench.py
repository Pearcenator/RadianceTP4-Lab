#!/usr/bin/env python3
"""Compare two BetterBench 26.12.2.2 (schema v2) JSON runs with optional 210 W check.

Prints clean before-to-after deltas across weighted decode, update p99, TTFT p50,
prefill depths (2K..64K), and concurrency levels (c=1..8).
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from pathlib import Path
from typing import Any

EXPECTED_POWER_UW = 210_000_000
WEIGHTS = {
    "code": 0.30,
    "reasoning": 0.20,
    "prose": 0.15,
    "json": 0.15,
    "file_edit": 0.10,
    "summarization": 0.10,
}


def percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def check_local_power_caps() -> bool:
    paths = sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/power1_cap"))
    if not paths:
        print("WARN: no /sys/class/drm power1_cap nodes found on this host", file=sys.stderr)
        return True
    ok = True
    for p in paths:
        val = int(Path(p).read_text(encoding="utf-8").strip())
        status = "OK" if val == EXPECTED_POWER_UW else "MISMATCH"
        print(f"  {p}: {val // 1_000_000} W ({status})")
        if val != EXPECTED_POWER_UW:
            ok = False
    return ok


def summarize(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {"decode": None, "p99_ms": None, "ttft_ms": None, "prefill": {}, "conc": {}}

    ss = data.get("single_stream")
    if isinstance(ss, dict):
        cat_med: dict[str, float] = {}
        cat_p99: dict[str, float] = {}
        cat_ttft: dict[str, float] = {}
        for cat, runs in ss.items():
            ok_runs = [r for r in runs if isinstance(r, dict) and r.get("ok")]
            decs = [float(r["decode_tps"]) for r in ok_runs if r.get("decode_tps") is not None]
            ttfts = [float(r["ttft_ms"]) for r in ok_runs if r.get("ttft_ms") is not None]
            gaps = [float(g) for r in ok_runs for g in (r.get("update_gaps_ms") or [])]
            if decs:
                cat_med[cat] = statistics.median(decs)
            if ttfts:
                cat_ttft[cat] = statistics.median(ttfts)
            p99 = percentile(gaps, 99.0)
            if p99 is not None:
                cat_p99[cat] = p99

        if all(k in cat_med for k in WEIGHTS):
            out["decode"] = sum(cat_med[k] * w for k, w in WEIGHTS.items())
        if all(k in cat_p99 for k in WEIGHTS):
            out["p99_ms"] = sum(cat_p99[k] * w for k, w in WEIGHTS.items())
        if all(k in cat_ttft for k in WEIGHTS):
            out["ttft_ms"] = sum(cat_ttft[k] * w for k, w in WEIGHTS.items())

    for item in data.get("prefill", []) if isinstance(data.get("prefill"), list) else []:
        depth = item.get("target_depth")
        pps = item.get("pp_tps")
        if depth is not None and isinstance(pps, list) and pps:
            out["prefill"][int(depth)] = statistics.median(float(x) for x in pps)

    for item in data.get("concurrency", []) if isinstance(data.get("concurrency"), list) else []:
        lvl = item.get("level")
        agg = item.get("aggregate_tps")
        if lvl is not None and agg is not None:
            per_req = item.get("decode_tps")
            lane = statistics.median(float(x) for x in per_req) if isinstance(per_req, list) and per_req else None
            out["conc"][int(lvl)] = (float(agg), lane)
    return out


def fmt_delta(label: str, a: float | None, b: float | None, unit: str, lower_better: bool = False) -> str:
    if a is None or b is None:
        return f"  {label:<18}: n/a"
    diff = b - a
    pct = (diff / a * 100.0) if a else 0.0
    better = (diff < 0) if lower_better else (diff > 0)
    tag = "better" if better else ("worse" if diff != 0 else "flat")
    return f"  {label:<18}: from {a:8.1f} to {b:8.1f} {unit} ({diff:+7.1f}, {pct:+5.1f}%, {tag})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paired BetterBench A/B comparator with 210 W check.")
    ap.add_argument("baseline", type=Path, help="Baseline BetterBench JSON")
    ap.add_argument("candidate", type=Path, help="Candidate BetterBench JSON")
    ap.add_argument("--check-power", action="store_true", help="Verify local 210 W GPU power caps")
    args = ap.parse_args(argv)

    if args.check_power and not check_local_power_caps():
        print("FAIL: one or more GPUs are not capped at 210 W", file=sys.stderr)
        return 1

    a = summarize(args.baseline)
    b = summarize(args.candidate)
    print(f"A/B comparison: {args.baseline.name} vs {args.candidate.name}")
    print(fmt_delta("Weighted decode", a["decode"], b["decode"], "tok/s"))
    print(fmt_delta("Update p99", a["p99_ms"], b["p99_ms"], "ms", lower_better=True))
    print(fmt_delta("TTFT p50", a["ttft_ms"], b["ttft_ms"], "ms", lower_better=True))
    for depth in sorted(set(a["prefill"]) | set(b["prefill"])):
        print(fmt_delta(f"Prefill {depth // 1000}K", a["prefill"].get(depth), b["prefill"].get(depth), "tok/s"))
    for lvl in sorted(set(a["conc"]) | set(b["conc"])):
        va = a["conc"].get(lvl)
        vb = b["conc"].get(lvl)
        print(fmt_delta(f"Concurrency c={lvl}", va[0] if va else None, vb[0] if vb else None, "tok/s"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
