#!/usr/bin/env python3
"""Native-reference full-vocabulary KLD regression gate for RadianceTP4-Lab.

Enforces the repository's two concrete KLD rules against saved native-reference
`--kld-top 0` JSON outputs produced by `rad-kld`:
  1. Hard ceiling: mean KLD <= 0.035 on every production quant.
  2. Lossless drift gate: candidate - baseline <= +0.0005 (default) for
     intended-lossless engine optimization waves and rebases.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

HARD_KLD_CEILING = 0.035
DEFAULT_MAX_DRIFT = 0.0005


def extract_metrics(data: dict[str, Any], source: str | None = None) -> dict[str, float]:
    """Extract mean KLD, Top-1 agreement (%), and positions from rad-kld JSON."""
    if source is not None:
        by_src = data.get("by_source")
        if not isinstance(by_src, dict) or source not in by_src:
            raise ValueError(f"Source {source!r} not found in by_source")
        node = by_src[source]
    elif isinstance(data.get("all"), dict):
        node = data["all"]
    elif isinstance(data.get("summary"), dict):
        node = data["summary"]
    else:
        node = data

    mean_kld = None
    if isinstance(node.get("kld"), dict) and node["kld"].get("mean") is not None:
        mean_kld = float(node["kld"]["mean"])
    else:
        for key in ("kld_mean", "mean_kld", "mean", "kl_mean"):
            if key in node and node[key] is not None:
                mean_kld = float(node[key])
                break
    if mean_kld is None or not math.isfinite(mean_kld):
        raise ValueError("Could not find finite mean KLD field in JSON")

    top1 = None
    for key in ("top1_agreement", "top1", "top1_pct", "top1_agree"):
        if key in node and node[key] is not None:
            v = float(node[key])
            top1 = v * 100.0 if v <= 1.0 else v
            break

    tokens = None
    for key in ("positions", "tokens", "n_tokens", "total_tokens"):
        if key in node and node[key] is not None:
            tokens = float(node[key])
            break

    out: dict[str, float] = {"mean_kld": mean_kld}
    if top1 is not None:
        out["top1_pct"] = top1
    if tokens is not None:
        out["tokens"] = tokens
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify native-ref --kld-top 0 KLD ceiling & drift.")
    ap.add_argument("candidate", type=Path, help="Candidate rad-kld JSON output")
    ap.add_argument("--baseline", type=Path, default=None, help="Baseline rad-kld JSON for drift check")
    ap.add_argument("--source", default=None, help="Optional by_source subset key (default: overall 'all')")
    ap.add_argument("--ceiling", type=float, default=HARD_KLD_CEILING, help="Hard mean KLD ceiling (default 0.035)")
    ap.add_argument("--drift-only", action="store_true", help="Check lossless drift vs baseline without failing the production ceiling (e.g. 64K-boundary sparse corpus)")
    ap.add_argument("--max-drift", type=float, default=DEFAULT_MAX_DRIFT, help="Max allowed KLD regression vs baseline (default 0.0005)")
    ap.add_argument("--label", default="candidate", help="Display label for the run")
    args = ap.parse_args(argv)

    cand = extract_metrics(json.loads(args.candidate.read_text(encoding="utf-8")), args.source)
    kld = cand["mean_kld"]
    top1_str = f", Top-1 {cand['top1_pct']:.4f}%" if "top1_pct" in cand else ""
    tok_str = f", {int(cand['tokens']):,} positions" if "tokens" in cand else ""
    scope = f"/{args.source}" if args.source else ""
    print(f"[{args.label}{scope}] mean KLD = {kld:.6f}{top1_str}{tok_str}")

    failed = False
    if not args.drift_only:
        if kld > args.ceiling:
            print(f"FAIL: mean KLD {kld:.6f} exceeds hard ceiling {args.ceiling:.6f}", file=sys.stderr)
            failed = True
        else:
            print(f"PASS: hard ceiling ({kld:.6f} <= {args.ceiling:.6f})")

    if args.baseline is not None:
        base = extract_metrics(json.loads(args.baseline.read_text(encoding="utf-8")), args.source)
        delta = kld - base["mean_kld"]
        top1_delta = ""
        if "top1_pct" in cand and "top1_pct" in base:
            top1_delta = f", Top-1 delta {cand['top1_pct'] - base['top1_pct']:+.4f} pp"
        print(f"[drift vs {args.baseline.name}] KLD from {base['mean_kld']:.6f} to {kld:.6f} ({delta:+.6f}){top1_delta}")
        if delta > args.max_drift:
            print(f"FAIL: lossless drift +{delta:.6f} exceeds gate +{args.max_drift:.6f}", file=sys.stderr)
            failed = True
        else:
            print(f"PASS: lossless drift gate ({delta:+.6f} <= +{args.max_drift:.6f})")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
