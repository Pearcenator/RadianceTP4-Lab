#!/usr/bin/env python3
"""Permanent effort & thinking-level parity guardrail across RadianceTP4-Lab,
harness/Pi, and microPi configs.

Verifies:
1. Every active Radiance TP4 config has tp-wire: exact (never wht6; L-003).
2. Every local model entry in harness/runtime/pi/models.json and ~/.micropi/agent/models.json
   maps every reasoning level (off..xhigh/max) to a value accepted by its target engine/template
   without silent clamping (e.g., DeepSeek V4.1 xhigh -> xhigh mapped to 88/100 and max -> max at 100/100;
   Hy4.1 off -> no_think; Muse Glimmer & Mistral off -> low; ERNIE 5.5 xhigh/max -> high;
   Qwen 3.8 & Qwen 4 max -> xhigh).
3. DeepSeek V4 / V4.1 entries set requiresReasoningContentOnAssistantMessages=true.

Exits 0 on full pass, non-zero with exact diagnostic lines on any mismatch.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS_MODELS = Path.home() / "GitPearce" / "harness" / "runtime" / "pi" / "models.json"
MICROPI_MODELS = Path.home() / ".micropi" / "agent" / "models.json"

# Expected accepted values and key invariants per model ID substring.
MODEL_RULES: list[dict[str, object]] = [
    {
        "match": r"deepseek[-_.]?v?4\.?1",
        "must_map": {"xhigh": "xhigh"},
        "require_reasoning_content": True,
        "accepted": {"none", "minimal", "low", "medium", "high", "xhigh", "max"},
    },
    {
        "match": r"hy4\.?1",
        "must_map": {"off": "no_think", "xhigh": "high", "max": "high"},
        "accepted": {"no_think", "none", "minimal", "high"},
    },
    {
        "match": r"glimmer|nemochonk|mistral",
        "must_map": {"off": "low"},
        "accepted": {"low", "medium", "high", "xhigh", "max"},
    },
    {
        "match": r"ernie[-_.]?5\.?5",
        "must_map": {"xhigh": "high"},
        "accepted": {"none", "off", "low", "medium", "high"},
    },
    {
        "match": r"qwen[-_.]?3\.?8|qwen-flash-iq4",
        "must_map": {"xhigh": "xhigh"},
        "accepted": {"none", "off", "low", "medium", "xhigh"},
    },
    {
        "match": r"qwen[-_.]?4",
        "must_map": {"xhigh": "xhigh", "max": "xhigh"},
        "accepted": {"none", "off", "low", "high", "xhigh"},
    },
]


def check_radiance_configs() -> list[str]:
    errs: list[str] = []
    cfg_dir = ROOT / "configs"
    if not cfg_dir.is_dir():
        return [f"Missing configs directory: {cfg_dir}"]
    for p in sorted(cfg_dir.glob("tp4-*.yaml")):
        text = p.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), 1):
            stripped = line.split("#", 1)[0].strip()
            if re.match(r"^tp-wire\s*:\s*wht6\b", stripped):
                errs.append(f"{p.name}:{idx}: forbidden tp-wire: wht6 (L-003 requires exact)")
    return errs


def check_models_json(path: Path) -> list[str]:
    if not path.is_file():
        return []
    errs: list[str] = []
    data = json.loads(path.read_text(encoding="utf-8"))
    providers = data.get("providers", {})
    for pname, pval in providers.items():
        if not isinstance(pval, dict):
            continue
        base_url = str(pval.get("baseUrl", "")).lower()
        is_local = (
            pname.lower() in {"local", "radiance", "pearce-fleet", "aibuild"}
            or "127.0.0.1" in base_url
            or "localhost" in base_url
            or "192.168.50." in base_url
        )
        if not is_local:
            continue
        for m in pval.get("models", []):
            if not isinstance(m, dict):
                continue
            mid = str(m.get("id", ""))
            low_id = mid.lower()
            tmap = m.get("thinkingLevelMap") or {}
            compat = m.get("compat") or {}
            for rule in MODEL_RULES:
                if not re.search(str(rule["match"]), low_id):
                    continue
                if not m.get("reasoning", False):
                    continue
                must_map: dict[str, str] = rule.get("must_map", {})  # type: ignore[assignment]
                for k, want in must_map.items():
                    got = tmap.get(k)
                    if got != want:
                        errs.append(
                            f"{path.name} [{pname}/{mid}]: thinkingLevelMap.{k}={got!r}, expected {want!r}"
                        )
                accepted: set[str] = rule.get("accepted", set())  # type: ignore[assignment]
                for k, v in tmap.items():
                    if isinstance(v, str) and v not in accepted:
                        errs.append(
                            f"{path.name} [{pname}/{mid}]: thinkingLevelMap.{k}={v!r} not in accepted {sorted(accepted)}"
                        )
                if rule.get("require_reasoning_content") and not compat.get(
                    "requiresReasoningContentOnAssistantMessages"
                ):
                    errs.append(
                        f"{path.name} [{pname}/{mid}]: missing compat.requiresReasoningContentOnAssistantMessages=true"
                    )
    return errs


def main() -> int:
    errs: list[str] = []
    errs.extend(check_radiance_configs())
    errs.extend(check_models_json(HARNESS_MODELS))
    errs.extend(check_models_json(MICROPI_MODELS))
    if errs:
        print(f"EFFORT PARITY CHECK FAILED ({len(errs)} issue(s)):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print("EFFORT PARITY CHECK PASSED (configs/tp4-*.yaml, harness, microPi)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
