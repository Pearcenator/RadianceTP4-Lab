#!/usr/bin/env bash
# Push main cleanly to both origin (Gitea) and github, verify exact SHA parity,
# wait for GitHub Pages to finish building HEAD, and surface open PRs.
# Usage:
#   ./scripts/push_main.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

REPO_GH="Pearcenator/RadianceTP4-Lab"
GITEA_API="${GITEA_API_URL:-http://192.168.50.196:3001/api/v1/repos/pearce/radiance-tp4-lab/pulls?state=open}"

BRANCH="$(git symbolic-ref --short HEAD 2>/dev/null || true)"
if [[ "$BRANCH" != "main" ]]; then
  echo "FAIL: push_main.sh must be run from 'main' (currently on '${BRANCH:-detached HEAD}')" >&2
  exit 1
fi

echo "=== [1/4] Pushing main to origin (Gitea) and github ==="
git push origin main
git -c credential.helper= -c credential.helper='!gh auth git-credential' push github main

echo "=== [2/4] Verifying HEAD == origin/main == github/main ==="
HEAD_SHA="$(git rev-parse HEAD)"
ORIGIN_SHA="$(git rev-parse origin/main)"
GITHUB_SHA="$(git rev-parse github/main)"
if [[ "$HEAD_SHA" != "$ORIGIN_SHA" || "$HEAD_SHA" != "$GITHUB_SHA" ]]; then
  echo "FAIL: SHA mismatch after push:" >&2
  echo "  HEAD:        $HEAD_SHA" >&2
  echo "  origin/main: $ORIGIN_SHA" >&2
  echo "  github/main: $GITHUB_SHA" >&2
  exit 1
fi
echo "PASS: HEAD == origin/main == github/main (${HEAD_SHA:0:12})"

echo "=== [3/4] Waiting for GitHub Pages build for ${HEAD_SHA:0:12} (up to 90s) ==="
PAGES_OK=0
DEADLINE=$((SECONDS + 90))
while (( SECONDS <= DEADLINE )); do
  PAGES_JSON="$(gh api "repos/${REPO_GH}/pages/builds/latest" 2>/dev/null || true)"
  STATUS="$(printf '%s' "$PAGES_JSON" | python3 -c 'import json,sys; d=json.loads(sys.stdin.read() or "{}"); print(d.get("status",""))' 2>/dev/null || true)"
  COMMIT="$(printf '%s' "$PAGES_JSON" | python3 -c 'import json,sys; d=json.loads(sys.stdin.read() or "{}"); print(d.get("commit",""))' 2>/dev/null || true)"
  if [[ "$STATUS" == "built" && "$COMMIT" == "$HEAD_SHA" ]]; then
    echo "PASS: GitHub Pages status=built at commit ${COMMIT:0:12}"
    PAGES_OK=1
    break
  fi
  if [[ "$STATUS" == "errored" && "$COMMIT" == "$HEAD_SHA" ]]; then
    echo "FAIL: GitHub Pages build errored for commit ${COMMIT:0:12}" >&2
    exit 1
  fi
  echo "  Pages status=${STATUS:-unknown} commit=${COMMIT:0:12} (waiting for ${HEAD_SHA:0:12})..."
  sleep 5
done

if [[ "$PAGES_OK" != "1" ]]; then
  echo "FAIL: Timed out after 90s waiting for GitHub Pages to build ${HEAD_SHA:0:12}" >&2
  exit 1
fi

echo "=== [4/4] Checking open PRs (GitHub & Gitea) ==="
echo "GitHub open PRs (${REPO_GH}):"
GH_PRS="$(gh pr list --repo "$REPO_GH" --state open 2>&1 || true)"
if [[ -n "$GH_PRS" ]]; then
  printf '%s\n' "$GH_PRS"
else
  echo "  (none)"
fi

if GITEA_RAW="$(curl -sf --max-time 3 "$GITEA_API" 2>/dev/null)"; then
  GITEA_COUNT="$(printf '%s' "$GITEA_RAW" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(len(d) if isinstance(d, list) else "?")' 2>/dev/null || echo "?")"
  echo "Gitea open PRs (pearce/radiance-tp4-lab): ${GITEA_COUNT}"
else
  echo "Gitea open PRs: unreachable (skipped)"
fi

echo "PUSH COMPLETE"
