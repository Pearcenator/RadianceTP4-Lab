#!/usr/bin/env bash
# Mandatory pre-PR and pre-push verification gate for Pearcenator/RadianceTP4-Lab.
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
      sed -n '2,5p' "$0"
      exit 0
      ;;
    *) echo "pr_gate.sh: unknown option: $1" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Resolve BASE_REF gracefully on both local clones and GitHub Actions runners.
RESOLVED_BASE=""
if git rev-parse --verify "${BASE_REF}^{commit}" >/dev/null 2>&1; then
  RESOLVED_BASE="$BASE_REF"
elif [[ "$BASE_REF" == "origin/main" ]] && git rev-parse --verify "main^{commit}" >/dev/null 2>&1; then
  RESOLVED_BASE="main"
fi

echo "=== [1/6] RAD_ABI_VERSION == 54 & version-anchor parity ==="
ABI_VER="$(awk '/^#define[[:space:]]+RAD_ABI_VERSION[[:space:]]+/ { print $3; exit }' abi/rad_abi.h)"
if [[ "$ABI_VER" != "54" && "$ABI_VER" != "54u" ]]; then
  echo "FAIL: RAD_ABI_VERSION is '${ABI_VER}' (must remain 54/54u for out-of-tree plugin ABI compatibility)" >&2
  exit 1
fi
python3 - "$ABI_VER" <<'PY'
import json, re, sys
from pathlib import Path

abi_raw = sys.argv[1]
abi_num = int(re.sub(r"[^0-9]", "", abi_raw))

cmake_text = Path("CMakeLists.txt").read_text(encoding="utf-8")
m = re.search(r"project\s*\(\s*radiance\s+VERSION\s+(\d+\.\d+\.\d+)\b", cmake_text)
if not m:
    raise SystemExit("FAIL: could not parse project(radiance VERSION X.Y.Z) from CMakeLists.txt")
ver = m.group(1)
vtag = f"v{ver}"

errors = []

carried_path = Path("docs/carried_prs.json")
if not carried_path.exists():
    errors.append("docs/carried_prs.json is missing")
else:
    carried = json.loads(carried_path.read_text(encoding="utf-8"))
    if carried.get("base_tag") != vtag:
        errors.append(f"docs/carried_prs.json base_tag={carried.get('base_tag')!r} (expected {vtag!r})")
    if carried.get("abi_version") != abi_num:
        errors.append(f"docs/carried_prs.json abi_version={carried.get('abi_version')!r} (expected {abi_num})")

readme_text = Path("README.md").read_text(encoding="utf-8")
intro_end = readme_text.find("<!-- RECENT-HIGHLIGHTS:START -->")
readme_intro = readme_text[:intro_end] if intro_end > 0 else "\n".join(readme_text.splitlines()[:25])
if f"Radiance {vtag}" not in readme_intro:
    errors.append(f"README.md top intro missing 'Radiance {vtag}'")
if f"ABI {abi_num}" not in readme_intro:
    errors.append(f"README.md top intro missing 'ABI {abi_num}'")

tp4_path = Path("TP4-LAB.md")
if not tp4_path.exists():
    errors.append("TP4-LAB.md is missing")
else:
    tp4_text = tp4_path.read_text(encoding="utf-8")
    if vtag not in tp4_text:
        errors.append(f"TP4-LAB.md missing '{vtag}'")
    stale_abi = re.findall(r"\bABI\s+5[123]\b", tp4_text)
    if stale_abi:
        errors.append(f"TP4-LAB.md contains stale ABI reference(s): {', '.join(sorted(set(stale_abi)))}")

hl_path = Path("docs/highlights.json")
if not hl_path.exists():
    errors.append("docs/highlights.json is missing")
else:
    hl = json.loads(hl_path.read_text(encoding="utf-8"))
    build_label = str(hl.get("build_label") or "")
    if not build_label.startswith(f"Radiance {vtag}"):
        errors.append(f"docs/highlights.json build_label={build_label!r} must start with 'Radiance {vtag}'")

if errors:
    for err in errors:
        print(f"FAIL: {err}", file=sys.stderr)
    sys.exit(1)

print(f"PASS: RAD_ABI_VERSION={abi_raw}, Radiance {vtag} anchored across CMakeLists.txt, carried_prs.json, README.md, TP4-LAB.md, and highlights.json")
PY

echo "=== [2/6] YAML, tp-wire: exact (TP>=2), recipe & effort parity ==="
if grep -rnE 'tp-wire:[[:space:]]*wht6' configs/*.yaml >/dev/null 2>&1; then
  echo "FAIL: tp-wire: wht6 is banned in configs/*.yaml (must use tp-wire: exact)" >&2
  grep -rnE 'tp-wire:[[:space:]]*wht6' configs/*.yaml >&2
  exit 1
fi
python3 scripts/check_radiance_yaml.py configs/*.yaml

python3 - <<'PY'
import glob, re, sys
from pathlib import Path

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None

errors = []
checked_blocks = 0

def fallback_model_blocks(text: str):
    """Minimal indent-aware model-block extractor for stdlib-only environments."""
    models_indent = None
    cur_model = None
    cur_indent = None
    cur_fields = {}
    blocks = []
    for raw in text.splitlines():
        line = re.sub(r"\s+#.*$", "", raw).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if models_indent is None:
            if stripped == "models:":
                models_indent = indent
            continue
        if indent <= models_indent:
            break
        if cur_model is None or indent == cur_indent:
            if cur_model is not None:
                blocks.append((cur_model, cur_fields))
            if stripped.endswith(":"):
                cur_model = stripped[:-1].strip().strip("'\"")
                cur_indent = indent
                cur_fields = {}
            continue
        if indent > (cur_indent or 0) and ":" in stripped:
            k, v = stripped.split(":", 1)
            k = k.strip().strip("'\"")
            v = v.strip().strip("'\"")
            if k in ("tp", "tp-wire"):
                cur_fields[k] = v
    if cur_model is not None:
        blocks.append((cur_model, cur_fields))
    return blocks

for path in sorted(glob.glob("configs/*.yaml")):
    text = Path(path).read_text(encoding="utf-8")
    if yaml is not None:
        data = yaml.safe_load(text) or {}
        models = data.get("models")
        if not isinstance(models, dict):
            continue
        items = list(models.items())
    else:
        items = fallback_model_blocks(text)

    for model_name, cfg in items:
        if not isinstance(cfg, dict):
            continue
        tp_raw = cfg.get("tp", 1)
        try:
            tp = int(tp_raw)
        except (TypeError, ValueError):
            continue
        if tp >= 2:
            checked_blocks += 1
            wire = str(cfg.get("tp-wire") or "").strip().strip("'\"")
            if wire != "exact":
                errors.append(f"{path} model '{model_name}': tp={tp} requires explicit 'tp-wire: exact' (got {wire!r})")

if errors:
    for err in errors:
        print(f"FAIL: {err}", file=sys.stderr)
    sys.exit(1)

print(f"PASS: all {checked_blocks} TP>=2 model block(s) across configs/*.yaml explicitly set tp-wire: exact")
PY

python3 - "$RESOLVED_BASE" <<'PY'
import json, subprocess, sys
from pathlib import Path

base_ref = sys.argv[1]
changed = set()
cmds = [
    ["git", "diff", "--name-only"],
    ["git", "diff", "--cached", "--name-only"],
]
if base_ref:
    cmds.insert(0, ["git", "diff", "--name-only", f"{base_ref}...HEAD"])
for cmd in cmds:
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            p = line.strip()
            if p:
                changed.add(p)
    except subprocess.CalledProcessError:
        pass

recipe_files = sorted(
    p for p in changed
    if Path(p).is_file() and (p.endswith(".recipe") or (p.startswith("data/recipes/") and p.endswith(".json")) or ("recipe" in Path(p).name.lower() and p.endswith(".json")))
)
if not recipe_files:
    print("PASS: no recipe files modified vs", base_ref or "working tree")
    sys.exit(0)

dot_recipes = [p for p in recipe_files if p.endswith(".recipe")]
json_recipes = [p for p in recipe_files if p.endswith(".json")]

if dot_recipes:
    res = subprocess.run([sys.executable, "scripts/check_radiance_recipe.py", *dot_recipes])
    if res.returncode != 0:
        sys.exit(res.returncode)
for jp in json_recipes:
    try:
        json.loads(Path(jp).read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"FAIL: invalid recipe JSON {jp}: {exc}", file=sys.stderr)
        sys.exit(1)

print(f"PASS: recipe validation clean ({len(recipe_files)} changed recipe file(s))")
PY

if [[ -f scripts/check_effort_parity.py ]] && [[ -d "$HOME/GitPearce/microPi-Desktop" ]] && [[ -f "$HOME/GitPearce/harness/runtime/pi/models.json" ]]; then
  python3 scripts/check_effort_parity.py
else
  echo "NOTE: skipping local-only check_effort_parity.py (sibling harness/microPi-Desktop checkout not present)"
fi

echo "=== [3/6] Power-cap (210 W), Native-Reference KLD policy, highlights, README & dashboard sync ==="
python3 - "$RESOLVED_BASE" <<'PY'
import json, re, subprocess, sys
from pathlib import Path

base_ref = sys.argv[1]

hl_path = Path("docs/highlights.json")
data = json.loads(hl_path.read_text(encoding="utf-8"))
items = data.get("highlights")
if not isinstance(items, list) or not items:
    raise SystemExit("FAIL: docs/highlights.json must contain at least one highlight entry")
for idx, item in enumerate(items):
    for key in ("date_cst", "category", "title", "summary"):
        if not str(item.get(key) or "").strip():
            raise SystemExit(f"FAIL: docs/highlights.json highlights[{idx}] missing non-empty '{key}'")

readme = Path("README.md").read_text(encoding="utf-8")
markers = (
    "<!-- RECENT-HIGHLIGHTS:START -->",
    "<!-- RECENT-HIGHLIGHTS:END -->",
    "<!-- BENCHMARKS-TABLE:START -->",
    "<!-- BENCHMARKS-TABLE:END -->",
)
for marker in markers:
    if marker not in readme:
        raise SystemExit(f"FAIL: README.md missing required marker {marker}")

# Power-cap (210 W) & betterbench_version check on added/modified history.json runs vs BASE_REF
hist_path = Path("docs/benchmarks/history.json")
cur_hist = json.loads(hist_path.read_text(encoding="utf-8"))
cur_runs = cur_hist.get("runs") or []
base_by_id = {}
have_base = False
if base_ref:
    try:
        base_raw = subprocess.check_output(
            ["git", "show", f"{base_ref}:docs/benchmarks/history.json"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        base_hist = json.loads(base_raw)
        base_by_id = {r.get("id"): r for r in (base_hist.get("runs") or []) if isinstance(r, dict)}
        have_base = True
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        have_base = False

runs_to_check = []
if have_base:
    for run in cur_runs:
        rid = run.get("id")
        if rid not in base_by_id or base_by_id[rid] != run:
            runs_to_check.append(run)
else:
    runs_to_check = cur_runs

MAX_KLD_MEAN = 0.035

hist_errors = []
for run in runs_to_check:
    rid = run.get("id", "<missing-id>")
    if run.get("power_w") != 210:
        hist_errors.append(f"docs/benchmarks/history.json run '{rid}': power_w={run.get('power_w')!r} (must be 210)")
    if not str(run.get("betterbench_version") or "").strip():
        hist_errors.append(f"docs/benchmarks/history.json run '{rid}': missing non-empty betterbench_version")
    for kld_key in ("kld_mean", "mean_kld", "native_kld_mean"):
        val = run.get(kld_key)
        if isinstance(val, (int, float)) and val > MAX_KLD_MEAN:
            hist_errors.append(
                f"docs/benchmarks/history.json run '{rid}': {kld_key}={val:.6f} exceeds hard {MAX_KLD_MEAN:.3f} max ceiling"
            )

# Native-Reference KLD text lint & 0.035 hard ceiling on docs/highlights.json and README.md
banned_kld_re = re.compile(r"\b(?:median\s+kld|quant-to-quant|q2q\s+kld)\b", re.I)
exempt_kld_re = re.compile(r"\b(?:internal(?:\s+proxy|\s+only)?|excluded|never|banned|not)\b", re.I)
kld_val_re = re.compile(r"(?:mean\s+kld[^0-9\n]{0,16}|kld(?:\s+mean)?\s*[:=]\s*)(0\.\d+)", re.I)
kld_fail_ok_re = re.compile(r"\b(?:fail|rejected|exceeds|above|ceiling|superseded|archived|non-production|legacy|proxy|sparse-dsa)\b", re.I)
kld_errors = []

for idx, item in enumerate(items):
    for field in ("title", "summary"):
        text = str(item.get(field) or "")
        m = banned_kld_re.search(text)
        if m and not exempt_kld_re.search(text):
            kld_errors.append(
                f"docs/highlights.json highlights[{idx}].{field} contains banned KLD phrase '{m.group(0)}' without internal/excluded qualifier"
            )
        for vm in kld_val_re.finditer(text):
            v = float(vm.group(1))
            if v > MAX_KLD_MEAN and not kld_fail_ok_re.search(text):
                kld_errors.append(
                    f"docs/highlights.json highlights[{idx}].{field} publishes mean KLD {v} > {MAX_KLD_MEAN:.3f} hard ceiling without fail/rejected qualifier"
                )

for start_m, end_m, label in (
    ("<!-- RECENT-HIGHLIGHTS:START -->", "<!-- RECENT-HIGHLIGHTS:END -->", "README.md RECENT-HIGHLIGHTS"),
    ("<!-- BENCHMARKS-TABLE:START -->", "<!-- BENCHMARKS-TABLE:END -->", "README.md BENCHMARKS-TABLE"),
):
    s = readme.find(start_m)
    e = readme.find(end_m)
    block = readme[s:e] if s >= 0 and e > s else ""
    for line in block.splitlines():
        m = banned_kld_re.search(line)
        if m and not exempt_kld_re.search(line):
            kld_errors.append(
                f"{label} contains banned KLD phrase '{m.group(0)}' without internal/excluded qualifier: {line.strip()[:120]}"
            )
        for vm in kld_val_re.finditer(line):
            v = float(vm.group(1))
            if v > MAX_KLD_MEAN and not kld_fail_ok_re.search(line):
                kld_errors.append(
                    f"{label} publishes mean KLD {v} > {MAX_KLD_MEAN:.3f} hard ceiling without fail/rejected qualifier: {line.strip()[:120]}"
                )

all_errs = hist_errors + kld_errors
if all_errs:
    for err in all_errs:
        print(f"FAIL: {err}", file=sys.stderr)
    sys.exit(1)

scope_msg = f"{len(runs_to_check)} added/modified run(s)" if have_base else f"all {len(runs_to_check)} run(s)"
print(f"PASS: highlights valid ({len(items)} entries), history.json 210 W check clean ({scope_msg}), Native-Reference KLD lint clean")
PY
python3 scripts/record_benchmark.py --check

echo "=== [4/6] Secret, large-blob & stray-file guard ==="
python3 - "$RESOLVED_BASE" <<'PY'
import fnmatch, re, subprocess, sys
from pathlib import Path

base_ref = sys.argv[1]
changed = set()
cmds = [
    ["git", "diff", "--name-only"],
    ["git", "diff", "--cached", "--name-only"],
]
if base_ref:
    cmds.insert(0, ["git", "diff", "--name-only", f"{base_ref}..HEAD"])
for cmd in cmds:
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            p = line.strip()
            if p:
                changed.add(p)
    except subprocess.CalledProcessError:
        pass

if changed:
    scan_files = sorted(changed)
    scan_mode = f"{len(scan_files)} changed file(s)"
else:
    scan_files = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
    scan_mode = f"all {len(scan_files)} tracked file(s)"

MAX_BYTES = 2 * 1024 * 1024
SIZE_ALLOWLIST = (
    "docs/benchmarks/history.json",
    "libr4d/r4d_selftest.cpp",
    "data/fixtures/*.rkb",
    "data/kernels.rkb",
    "data/kernels_moe.rkb",
    "tests/data/golden/*",
)
BINARY_EXT_ALLOWLIST = (
    "data/flint-zero-bias.safetensors",
    "tests/data/golden/*.safetensors",
    "tests/data/golden/*/*.safetensors",
    "tests/data/golden/*/*/*.safetensors",
)
BINARY_EXT_RE = re.compile(
    r"\.(?:rad|gguf|safetensors|so|o|a|zst|tar|tar\.gz|tgz|tar\.bz2|tar\.xz|tar\.zst)$",
    re.I,
)
JUNK_RE = re.compile(r"(?:^|/)(?:\._[^/]+|\.DS_Store)$|\.(?:bak|tmp)$", re.I)

# Split prefix literals so this guard script never self-matches.
SECRET_PATTERNS = [
    ("GitHub classic token", re.compile(r"\b" + "ghp" + r"_[A-Za-z0-9]{20,}")),
    ("GitHub fine-grained token", re.compile(r"\b" + "github_pat" + r"_[A-Za-z0-9_]{20,}")),
    ("Hugging Face token", re.compile(r"\b" + "hf" + r"_[A-Za-z0-9]{20,}")),
    ("API sk- token", re.compile(r"\b" + "sk" + r"-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}")),
    ("Private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?" + "PRIVATE KEY-----")),
    ("Pushover token literal", re.compile(r"(?i)pushover[_-]?(?:api[_-]?)?(?:token|key)\s*[:=]\s*[\"']?[A-Za-z0-9]{25,}")),
]

def matches_any(path_str: str, patterns) -> bool:
    return any(fnmatch.fnmatch(path_str, pat) for pat in patterns)

errors = []
for f in scan_files:
    if JUNK_RE.search(f):
        errors.append(f"stray/junk file blocked: {f}")
    if BINARY_EXT_RE.search(f) and not matches_any(f, BINARY_EXT_ALLOWLIST):
        errors.append(f"binary/artifact extension blocked: {f}")
    p = Path(f)
    if not p.is_file():
        continue
    sz = p.stat().st_size
    if sz > MAX_BYTES and not matches_any(f, SIZE_ALLOWLIST):
        errors.append(f"large file > 2 MiB blocked: {f} ({sz / (1024 * 1024):.2f} MiB)")
    if sz <= 5 * 1024 * 1024:
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue
        text = raw.decode("utf-8", errors="ignore")
        for label, pat in SECRET_PATTERNS:
            if pat.search(text):
                errors.append(f"possible secret ({label}) detected in {f}")

if errors:
    for err in errors:
        print(f"FAIL: {err}", file=sys.stderr)
    sys.exit(1)

print(f"PASS: secret, large-blob, and stray-file guard clean ({scan_mode})")
PY

echo "=== [5/6] HIP kernel r4d_selftest coverage guard ==="
python3 - "$RESOLVED_BASE" "$ALLOW_MISSING_SELFTEST" <<'PY'
import re, subprocess, sys
from pathlib import Path

base_ref = sys.argv[1]
allow_missing = sys.argv[2] == "1"

changed_hip_any = set()
changed = set()
cmds = [
    ["git", "diff", "--name-only"],
    ["git", "diff", "--cached", "--name-only"],
]
if base_ref:
    cmds.insert(0, ["git", "diff", "--name-only", f"{base_ref}...HEAD"])
for cmd in cmds:
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            f = line.strip()
            if f.endswith(".hip"):
                changed_hip_any.add(f)
            if f.startswith("libr4d/") and f.endswith(".hip"):
                changed.add(f)
    except subprocess.CalledProcessError:
        pass

if changed_hip_any:
    print(
        f"NOTICE: {len(changed_hip_any)} .hip file(s) modified — also run "
        "python3 tests/chain_scalar_audit.py and GPU r4d_selftest on aibuild before merge."
    )

if not changed:
    print("PASS: no libr4d/*.hip files modified vs", base_ref or "working tree")
    sys.exit(0)

selftest_src = Path("libr4d/r4d_selftest.cpp").read_text(errors="replace")
sel_names = set(re.findall(r'\bsel\("([^"]+)"\)', selftest_src))
sel_names |= set(re.findall(r'\b(?:gemm_case|require_row)\(\s*pl\s*,\s*"([^"]+)"', selftest_src))
sel_names |= set(re.findall(r'\{\s*(?:&kSplit\w+\s*,\s*)?"([a-zA-Z0-9_]+)"', selftest_src))
rows_src = "\n".join(
    p.read_text(errors="replace")
    for p in [Path("libr4d/r4d_rows.cpp"), *sorted(Path("libr4d").glob("*.inc"))]
    if p.exists()
)

sym_to_rows = {}
for m in re.finditer(r'(?:ROW_[A-Z0-9_]*\s*\(\s*|\{\s*)"([a-zA-Z0-9_]+)"\s*,\s*"[a-zA-Z0-9_]+".{0,1800}?\b(r4d_rad_[a-zA-Z0-9_]+)\b', rows_src, re.S):
    row_name, sym = m.group(1), m.group(2)
    sym_to_rows.setdefault(sym, set()).add(row_name)

hip_sources = {p: p.read_text(errors="replace") for p in Path("libr4d").glob("*.hip")}

missing = []
upstream_base = None
carried_p = Path("docs/carried_prs.json")
if carried_p.exists():
    try:
        upstream_base = json.loads(carried_p.read_text(encoding="utf-8")).get("base_commit")
    except Exception:
        upstream_base = None

for hip_path in sorted(changed):
    p = Path(hip_path)
    if not p.exists():
        continue
    if upstream_base:
        try:
            r_up = subprocess.run(["git", "diff", "--quiet", upstream_base, "HEAD", "--", hip_path])
            if r_up.returncode == 0:
                print(f"  SKIP {hip_path} -> verbatim upstream ({upstream_base[:8]})")
                continue
        except Exception:
            pass
    src = hip_sources.get(p) or p.read_text(errors="replace")
    syms = set(re.findall(r'\b(r4d_rad_[a-zA-Z0-9_]+)\b', src))
    row_names = set()
    for sym in syms:
        row_names |= sym_to_rows.get(sym, set())
    if not row_names:
        helpers = syms | set(re.findall(r'extern\s+"C"\s+[^{;]+\b(r4d_[a-zA-Z0-9_]+)\s*\(', src))
        for op, osrc in hip_sources.items():
            if op == p:
                continue
            if any(re.search(rf'\b{re.escape(h)}\s*\(', osrc) for h in helpers):
                for osym in set(re.findall(r'\b(r4d_rad_[a-zA-Z0-9_]+)\b', osrc)):
                    row_names |= sym_to_rows.get(osym, set())
    stem = p.stem.removeprefix("r4d_")
    matched = [r for r in sorted(row_names) if r in sel_names or any(s in r or r in s for s in sel_names)]
    if not matched:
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
  echo "=== [6/6] Running scripts/ci/run_radmath_ci.sh (CPU CTest) ==="
  ./scripts/ci/run_radmath_ci.sh --stage 3 --base-ref "${RESOLVED_BASE:-$BASE_REF}"
else
  echo "=== [6/6] Skipped full CPU CTest build (pass --run-ci to run scripts/ci/run_radmath_ci.sh --stage 3) ==="
fi
echo "ALL PR GATES PASSED"
