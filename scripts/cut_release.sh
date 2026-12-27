#!/usr/bin/env bash
# Cut a verified release tag + GitHub Release for Pearcenator/RadianceTP4-Lab.
# Usage:
#   ./scripts/cut_release.sh <tag> --title "<title>" [--evidence <json>] [--skip-ghcr] [--ack-open-prs] [--strict-hf] [--dry-run]
set -euo pipefail

if [[ $# -lt 1 ]]; then
  sed -n '2,4p' "$0" >&2
  exit 2
fi

TAG=""
TITLE=""
EVIDENCE=""
SKIP_GHCR=0
ACK_OPEN_PRS=0
STRICT_HF=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --title) TITLE="$2"; shift 2 ;;
    --evidence) EVIDENCE="$2"; shift 2 ;;
    --skip-ghcr) SKIP_GHCR=1; shift ;;
    --ack-open-prs) ACK_OPEN_PRS=1; shift ;;
    --strict-hf) STRICT_HF=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,4p' "$0"
      exit 0
      ;;
    -*)
      echo "cut_release.sh: unknown option: $1" >&2
      exit 2
      ;;
    *)
      if [[ -z "$TAG" ]]; then
        TAG="$1"
        shift
      else
        echo "cut_release.sh: unexpected positional argument: $1" >&2
        exit 2
      fi
      ;;
  esac
done

if [[ -z "$TAG" || -z "$TITLE" ]]; then
  echo "FAIL: both <tag> and --title \"<title>\" are required" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

REPO_GH="Pearcenator/RadianceTP4-Lab"

CHECK_ARGS=(--tag "$TAG" --fix-metadata)
[[ -n "$EVIDENCE" ]] && CHECK_ARGS+=(--evidence "$EVIDENCE")
[[ "$SKIP_GHCR" == "1" ]] && CHECK_ARGS+=(--skip-ghcr)
[[ "$ACK_OPEN_PRS" == "1" ]] && CHECK_ARGS+=(--ack-open-prs)
[[ "$STRICT_HF" == "1" ]] && CHECK_ARGS+=(--strict-hf)
[[ "$DRY_RUN" == "1" ]] && CHECK_ARGS+=(--dry-run)

echo "=== [1/3] Running scripts/release_check.py ==="
python3 scripts/release_check.py "${CHECK_ARGS[@]}"

NOTES_FILE="$(mktemp -t "radiance-release-${TAG}.XXXXXX.md")"
trap 'rm -f "$NOTES_FILE"' EXIT

echo "=== [2/3] Rendering release notes ==="
python3 - "$TAG" "$TITLE" "$EVIDENCE" "$NOTES_FILE" <<'PY'
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

tag, title, ev_arg, out_path = sys.argv[1:5]
head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
short_sha = head_sha[:12]

cmake_txt = Path("CMakeLists.txt").read_text(encoding="utf-8")
m_ver = re.search(r"project\s*\(\s*radiance\s+VERSION\s+(\d+\.\d+\.\d+)\b", cmake_txt)
rad_ver = f"v{m_ver.group(1)}" if m_ver else "v2.13.0"

central = ZoneInfo("America/Chicago")
now_cst = dt.datetime.now(central)
hour12 = now_cst.strftime("%I").lstrip("0") or "12"
ampm = "a.m." if now_cst.hour < 12 else "p.m."
tz = now_cst.tzname() or "CST"
stamp_cst = f"{now_cst.strftime('%b')} {now_cst.day}, {now_cst.year} · {hour12}:{now_cst.strftime('%M')} {ampm} {tz}"

hl = json.loads(Path("docs/highlights.json").read_text(encoding="utf-8"))
highlights = hl.get("highlights") or []

readme = Path("README.md").read_text(encoding="utf-8")
t0 = readme.find("<!-- BENCHMARKS-TABLE:START -->")
t1 = readme.find("<!-- BENCHMARKS-TABLE:END -->")
table_block = ""
if t0 >= 0 and t1 > t0:
    table_block = readme[t0 + len("<!-- BENCHMARKS-TABLE:START -->"):t1].strip()

ev_path = Path(ev_arg) if ev_arg else Path(f"docs/releases/{tag}-evidence.json")
ev_data = json.loads(ev_path.read_text(encoding="utf-8")) if ev_path.exists() else None

lines = [
    f"# {tag} — {title}",
    "",
    f"- **Commit:** `{short_sha}` (`{head_sha}`)",
    f"- **Upstream base:** Radiance `{rad_ver}` (`RAD_ABI_VERSION = 53`)",
    f"- **Hardware baseline:** 4x AMD Radeon AI PRO R9700 (`gfx1201`, ROCm 7.2, `210 W` cap, `tp-wire: exact`)",
    f"- **Cut:** {stamp_cst}",
    "",
    "## Highlights",
    "",
]
for item in highlights[:5]:
    lines.append(
        f"- **{item.get('date_cst', '')}** (`{item.get('category', '')}`) — **{item.get('title', '')}:** {item.get('summary', '')}"
    )

lines.extend([
    "",
    "## Active Production Models",
    "",
    table_block or "_See README.md for the active production benchmark table._",
    "",
    "## Verification Evidence",
    "",
    "| Check | Result |",
    "| --- | --- |",
])
if ev_data:
    for key, label in (
        ("commit", "Commit"),
        ("ctest_host", "Host CTest"),
        ("chain_scalar_audit", "Chain Scalar Audit"),
        ("r4d_selftest_gpu", "GPU r4d_selftest"),
        ("betterbench", "BetterBench 26.12.2.2"),
    ):
        lines.append(f"| {label} | {ev_data.get(key, '—')} |")
else:
    lines.append("| Verification evidence file | Not attached (`docs/releases/" + tag + "-evidence.json`) |")

lines.extend([
    "",
    "## Docker / GHCR Pull",
    "",
    "```sh",
    f"docker pull ghcr.io/pearcenator/radiance-tp4-lab:{tag}",
    "docker pull ghcr.io/pearcenator/radiance-tp4-lab:latest",
    "```",
    "",
    "## Interactive Benchmark Dashboard",
    "",
    "View full decode, 64K cold prefill, and `c=4`/`c=8`/`c=16` concurrency history at **[pearcenator.github.io/RadianceTP4-Lab](https://pearcenator.github.io/RadianceTP4-Lab/)**.",
    "",
])

Path(out_path).write_text("\n".join(lines), encoding="utf-8")
PY

if [[ "$DRY_RUN" == "1" ]]; then
  echo "=== [3/3] Dry-run preview (no git tags or GitHub releases created) ==="
  echo "--- Rendered Release Notes ---"
  cat "$NOTES_FILE"
  echo "--- Planned Release Commands ---"
  echo "  git tag -a \"${TAG}\" -m \"${TAG} — ${TITLE}\""
  echo "  git push origin \"refs/tags/${TAG}\""
  echo "  git -c credential.helper= -c credential.helper='!gh auth git-credential' push github \"refs/tags/${TAG}\""
  echo "  gh release create \"${TAG}\" --repo \"${REPO_GH}\" --title \"${TAG} — ${TITLE}\" --notes-file \"<notes.md>\""
  echo "  gh release view \"${TAG}\" --repo \"${REPO_GH}\""
  echo "DRY RUN PASSED"
  exit 0
fi

echo "=== [3/3] Creating annotated tag, pushing to origin & github, and publishing GitHub Release ==="
git tag -a "$TAG" -m "${TAG} — ${TITLE}"
git push origin "refs/tags/${TAG}"
git -c credential.helper= -c credential.helper='!gh auth git-credential' push github "refs/tags/${TAG}"
gh release create "$TAG" --repo "$REPO_GH" --title "${TAG} — ${TITLE}" --notes-file "$NOTES_FILE"
gh release view "$TAG" --repo "$REPO_GH"
echo "RELEASE ${TAG} PUBLISHED"
