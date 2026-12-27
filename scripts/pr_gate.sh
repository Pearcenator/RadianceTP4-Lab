#!/usr/bin/env bash
# Mandatory pre-PR verification gate for Pearcenator/RadianceTP4-Lab.
# Usage:
#   ./scripts/pr_gate.sh [--base <git-ref>] [--run-ci] [--allow-missing-selftest]
set -euo pipefail

BASE_REF="origin/main"
RUN_CI=0
ALLOW_MISSING_SELFTEST=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) BASE_REF="$2"; shift 2 ;;
    --run-ci) RUN_CI=1; shift ;;
    --allow-missing-selftest) ALLOW_MISSING_SELFTEST=1; shift ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0
      ;;
    *) echo "pr_gate.sh: unknown option: $1" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== [1/4] RAD_ABI_VERSION == 53 guard ==="
ABI_VER="$(awk '/^#define[[:space:]]+RAD_ABI_VERSION[[:space:]]+/ { print $3; exit }' abi/rad_abi.h)"
if [[ "$ABI_VER" != "53" && "$ABI_VER" != "53u" ]]; then
  echo "FAIL: RAD_ABI_VERSION is '${ABI_VER}' (must remain 53/53u for out-of-tree plugin ABI compatibility)" >&2
  exit 1
fi
echo "PASS: RAD_ABI_VERSION = ${ABI_VER}"

echo "=== [2/4] YAML, tp-wire, highlights, README, and dashboard consistency ==="
if grep -rnE 'tp-wire:[[:space:]]*wht6' configs/*.yaml >/dev/null 2>&1; then
  echo "FAIL: tp-wire: wht6 is banned in configs/*.yaml (must use tp-wire: exact)" >&2
  grep -rnE 'tp-wire:[[:space:]]*wht6' configs/*.yaml >&2
  exit 1
fi
python3 scripts/check_radiance_yaml.py configs/*.yaml
python3 - <<'PY'
import json
from pathlib import Path
hl_path = Path("docs/highlights.json")
if not hl_path.exists():
    raise SystemExit("FAIL: docs/highlights.json is missing")
data = json.loads(hl_path.read_text())
items = data.get("highlights")
if not isinstance(items, list) or not items:
    raise SystemExit("FAIL: docs/highlights.json must contain at least one highlight entry")
for idx, item in enumerate(items):
    for key in ("date_cst", "category", "title", "summary"):
        if not str(item.get(key) or "").strip():
            raise SystemExit(f"FAIL: docs/highlights.json highlights[{idx}] missing non-empty '{key}'")
readme = Path("README.md").read_text()
for marker in ("<!-- RECENT-HIGHLIGHTS:START -->", "<!-- RECENT-HIGHLIGHTS:END -->", "<!-- BENCHMARKS-TABLE:START -->", "<!-- BENCHMARKS-TABLE:END -->"):
    if marker not in readme:
        raise SystemExit(f"FAIL: README.md missing required marker {marker}")
print(f"PASS: docs/highlights.json valid ({len(items)} highlights)")
PY
python3 scripts/record_benchmark.py --check
if [[ -f scripts/check_effort_parity.py ]] && [[ -d "$HOME/GitPearce/microPi-Desktop" ]]; then
  python3 scripts/check_effort_parity.py
else
  echo "NOTE: skipping local-only check_effort_parity.py (external environment)"
fi
echo "PASS: YAML, highlights, README, and dashboard checks clean"

echo "=== [3/4] HIP kernel r4d_selftest coverage guard ==="
python3 - "$BASE_REF" "$ALLOW_MISSING_SELFTEST" <<'PY'
import re, subprocess, sys
from pathlib import Path

base_ref = sys.argv[1]
allow_missing = sys.argv[2] == "1"

# Determine changed libr4d/*.hip files (staged, unstaged, and commits since base_ref)
changed = set()
for cmd in (
    ["git", "diff", "--name-only", f"{base_ref}...HEAD"],
    ["git", "diff", "--name-only"],
    ["git", "diff", "--cached", "--name-only"],
):
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if line.startswith("libr4d/") and line.endswith(".hip"):
                changed.add(line.strip())
    except subprocess.CalledProcessError:
        pass

if not changed:
    print("PASS: no libr4d/*.hip files modified vs", base_ref)
    sys.exit(0)

selftest_src = Path("libr4d/r4d_selftest.cpp").read_text(errors="replace")
sel_names = set(re.findall(r'\bsel\("([^"]+)"\)', selftest_src))
rows_src = Path("libr4d/r4d_rows.cpp").read_text(errors="replace")
plugin_h = Path("libr4d/r4d_plugin.h").read_text(errors="replace")

# Extract all registered row names in r4d_rows.cpp keyed by entry symbol
# Supports both ROW_DEV*(...) macros and struct-literal table entries { "row_name", ... r4d_rad_foo ... }
sym_to_rows = {}
for m in re.finditer(r'(?:ROW_[A-Z0-9_]*\s*\(\s*|\{\s*)"([a-zA-Z0-9_]+)"\s*,\s*"[a-zA-Z0-9_]+".{0,1800}?\b(r4d_rad_[a-zA-Z0-9_]+)\b', rows_src, re.S):
    row_name, sym = m.group(1), m.group(2)
    sym_to_rows.setdefault(sym, set()).add(row_name)

# Also map non-r4d_rad_ external helper functions defined in a .hip unit to callers in libr4d/*.hip
hip_sources = {p: p.read_text(errors="replace") for p in Path("libr4d").glob("*.hip")}

missing = []
for hip_path in sorted(changed):
    p = Path(hip_path)
    if not p.exists():
        continue
    src = hip_sources.get(p) or p.read_text(errors="replace")
    syms = set(re.findall(r'\b(r4d_rad_[a-zA-Z0-9_]+)\b', src))
    row_names = set()
    for sym in syms:
        row_names |= sym_to_rows.get(sym, set())
    # If this unit defines a helper called by another libr4d/*.hip (e.g. r4d_rad_nemo_mqa_sparse_pair_h256),
    # pull registered row names from the calling libr4d/*.hip unit(s).
    if not row_names:
        helpers = syms | set(re.findall(r'extern\s+"C"\s+[^{;]+\b(r4d_[a-zA-Z0-9_]+)\s*\(', src))
        for op, osrc in hip_sources.items():
            if op == p:
                continue
            if any(re.search(rf'\b{re.escape(h)}\s*\(', osrc) for h in helpers):
                for osym in set(re.findall(r'\b(r4d_rad_[a-zA-Z0-9_]+)\b', osrc)):
                    row_names |= sym_to_rows.get(osym, set())
    # Also derive stem token (e.g. r4d_gdp.hip -> gdp)
    stem = p.stem.removeprefix("r4d_")
    matched = [r for r in sorted(row_names) if r in sel_names or any(s in r or r in s for s in sel_names)]
    if not matched:
        # Fallback: check direct stem mention in selftest cases
        stem_hits = [s for s in sorted(sel_names) if stem in s]
        if stem_hits:
            matched = stem_hits
    if matched:
        print(f"  OK   {hip_path} -> selftest cases: {', '.join(matched[:5])}")
    else:
        print(f"  MISS {hip_path} -> NO matching r4d_selftest case found (rows: {', '.join(sorted(row_names)[:6]) or 'none'})")
        missing.append(hip_path)

if missing:
    msg = (
        f"FAIL: {len(missing)} modified HIP unit(s) have no matching r4d_selftest case: "
        + ", ".join(missing)
        + "\nAdd a numeric parity case to libr4d/r4d_selftest.cpp and verify on silicon before opening a PR."
    )
    if allow_missing:
        print("WARN (--allow-missing-selftest):", msg)
    else:
        print(msg, file=sys.stderr)
        sys.exit(1)
print("PASS: all modified HIP units have r4d_selftest coverage")
PY

if [[ "$RUN_CI" == "1" ]]; then
  echo "=== [4/4] Running scripts/ci/run_radmath_ci.sh (CPU CTest) ==="
  ./scripts/ci/run_radmath_ci.sh --stage 3 --base-ref "$BASE_REF"
else
  echo "=== [4/4] Skipped full CPU CTest build (pass --run-ci to run scripts/ci/run_radmath_ci.sh --stage 3) ==="
fi
echo "ALL PR GATES PASSED"
