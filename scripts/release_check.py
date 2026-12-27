#!/usr/bin/env python3
"""Pre-release verification gate for Pearcenator/RadianceTP4-Lab.

Usage:
  python3 scripts/release_check.py --tag vX.Y.Z-tp4lab.<N> \
      [--evidence <json>] [--fix-metadata] [--skip-ghcr] [--ack-open-prs] [--strict-hf] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_GH = "Pearcenator/RadianceTP4-Lab"
HOMEPAGE_URL = "https://pearcenator.github.io/RadianceTP4-Lab/"
GHCR_IMAGE = "ghcr.io/pearcenator/radiance-tp4-lab"
GITEA_API_URL = os.environ.get(
    "GITEA_API_URL",
    "http://192.168.50.196:3001/api/v1/repos/pearce/radiance-tp4-lab/pulls?state=open",
)
TAG_RE = re.compile(r"^v(\d+\.\d+\.\d+)-tp4lab\.([1-9]\d*)$")
RUNTIME_CONFIG_RE = re.compile(
    r"^(?:arch/|core/|server/|libr4d/|libavx/|libgeneric/|libquant/|plugin/|abi/|configs/|Dockerfile|docker/|CMakeLists\.txt)"
)
EVIDENCE_REQUIRED_KEYS = (
    "commit",
    "ctest_host",
    "chain_scalar_audit",
    "r4d_selftest_gpu",
    "betterbench",
)
DEFAULT_TOPICS = [
    "amd-gpu",
    "gfx1201",
    "llm-inference",
    "r9700",
    "radiance",
    "rdna4",
    "rocm",
    "tensor-parallelism",
]


def run(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=check)


def parse_cmake_version() -> str:
    text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    m = re.search(r"project\s*\(\s*radiance\s+VERSION\s+(\d+\.\d+\.\d+)\b", text)
    if not m:
        raise RuntimeError("Could not parse project(radiance VERSION X.Y.Z) from CMakeLists.txt")
    return m.group(1)


def previous_tp4lab_tag(current_tag: str) -> str | None:
    res = run(["git", "tag", "-l", "*-tp4lab*", "--sort=-creatordate"])
    if res.returncode != 0:
        return None
    for line in res.stdout.splitlines():
        t = line.strip()
        if t and t != current_tag:
            return t
    return None


def inspect_ghcr_digest(image_ref: str) -> tuple[str | None, str]:
    """Return (digest, method_note) for a GHCR tag using available local CLI tools."""
    if shutil.which("docker"):
        res = run(["docker", "buildx", "imagetools", "inspect", image_ref])
        if res.returncode == 0:
            m = re.search(r"Digest:\s*(sha256:[0-9a-f]{64})", res.stdout)
            if m:
                return m.group(1), "docker buildx imagetools"
        return None, f"docker buildx imagetools failed: {(res.stderr or res.stdout).strip()[:160]}"
    if shutil.which("skopeo"):
        res = run(["skopeo", "inspect", "--format", "{{.Digest}}", f"docker://{image_ref}"])
        if res.returncode == 0 and res.stdout.strip().startswith("sha256:"):
            return res.stdout.strip(), "skopeo"
        return None, f"skopeo inspect failed: {(res.stderr or res.stdout).strip()[:160]}"
    return None, "no docker/skopeo"


def inspect_ghcr_via_gh_api(tags: list[str]) -> tuple[dict[str, str], str | None]:
    """Fallback digest lookup via GitHub Packages API."""
    if not shutil.which("gh"):
        return {}, "gh CLI not available"
    for endpoint in (
        "/users/Pearcenator/packages/container/radiance-tp4-lab/versions?per_page=50",
        "/user/packages/container/radiance-tp4-lab/versions?per_page=50",
    ):
        res = run(["gh", "api", endpoint])
        if res.returncode == 0:
            try:
                versions = json.loads(res.stdout)
            except json.JSONDecodeError:
                continue
            found: dict[str, str] = {}
            for ver in versions:
                digest = ver.get("name", "")
                pkg_tags = ((ver.get("metadata") or {}).get("container") or {}).get("tags") or []
                for t in tags:
                    if t in pkg_tags and digest.startswith("sha256:"):
                        found[t] = digest
            return found, None
    return {}, "gh api packages endpoint unavailable or missing read:packages scope"


def check_hf_cards(cmake_ver: str, strict: bool) -> list[tuple[str, str]]:
    """Return list of (level, message) findings for Pearcenator Hugging Face cards in README.md."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    repos = sorted(set(re.findall(r"https://huggingface\.co/(Pearcenator/[A-Za-z0-9._-]+)", readme)))
    findings: list[tuple[str, str]] = []
    if not repos:
        findings.append(("PASS", "HF model-card check: no Pearcenator/* links in README.md"))
        return findings

    banned_re = re.compile(r"\b(?:median\s+kld|quant-to-quant|q2q\s+kld)\b", re.I)
    stale_abi_re = re.compile(r"\bABI\s+5[12]\b")
    level = "FAIL" if strict else "WARN"
    drifts = 0

    for repo in repos:
        url = f"https://huggingface.co/{repo}/raw/main/README.md"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "RadianceTP4-Lab-release-check/1.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                card = resp.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            findings.append(("WARN", f"HF card {repo}: unreachable/timeout ({exc})"))
            continue

        issues = []
        if stale_abi_re.search(card):
            issues.append("mentions stale ABI 51/52")
        if banned_re.search(card):
            issues.append("contains banned KLD phrasing (median/quant-to-quant)")
        if f"v{cmake_ver}" not in card and "RadianceTP4-Lab" in card:
            issues.append(f"does not mention v{cmake_ver}")
        if issues:
            drifts += 1
            findings.append((level, f"HF card {repo}: {'; '.join(issues)}"))

    if drifts == 0:
        findings.append(("PASS", f"HF model-card check clean across {len(repos)} Pearcenator/* repo(s)"))
    return findings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pre-release verification for Pearcenator/RadianceTP4-Lab.")
    ap.add_argument("--tag", required=True, help="Release tag matching vX.Y.Z-tp4lab.<N>")
    ap.add_argument("--evidence", type=Path, default=None, help="Path to verification evidence JSON")
    ap.add_argument("--fix-metadata", action="store_true", help="Fix drifted GitHub repo description/homepage/topics via gh repo edit")
    ap.add_argument("--skip-ghcr", action="store_true", help="Skip GHCR container digest parity check")
    ap.add_argument("--ack-open-prs", action="store_true", help="Allow proceeding when open GitHub/Gitea PRs exist")
    ap.add_argument("--strict-hf", action="store_true", help="Treat Hugging Face model-card drift as a hard failure")
    ap.add_argument("--dry-run", action="store_true", help="Non-mutating preview mode (downgrades unpushed HEAD/Pages parity mismatches to WARN)")
    args = ap.parse_args(argv)

    failures: list[str] = []
    warnings: list[str] = []

    def record(level: str, msg: str) -> None:
        print(f"[{level}] {msg}")
        if level == "FAIL":
            failures.append(msg)
        elif level == "WARN":
            warnings.append(msg)

    # 1. Tag format & CMakeLists.txt version parity
    cmake_ver = parse_cmake_version()
    m = TAG_RE.match(args.tag)
    if not m:
        record("FAIL", f"Tag '{args.tag}' must match ^vX.Y.Z-tp4lab.<N>$ (N >= 1)")
    elif m.group(1) != cmake_ver:
        record("FAIL", f"Tag base version v{m.group(1)} does not match CMakeLists.txt VERSION {cmake_ver}")
    else:
        record("PASS", f"Tag '{args.tag}' matches CMakeLists.txt VERSION {cmake_ver}")

    # 2. Working tree cleanliness
    st_tracked = run(["git", "status", "--porcelain", "--untracked-files=no"])
    if st_tracked.stdout.strip():
        record("FAIL", "Working tree has uncommitted tracked changes:\n" + st_tracked.stdout.strip())
    else:
        record("PASS", "Tracked working tree is clean")

    # 3. HEAD == origin/main == github/main
    head_sha = run(["git", "rev-parse", "HEAD"], check=True).stdout.strip()
    short7 = head_sha[:7]
    origin_sha = run(["git", "rev-parse", "--verify", "origin/main"]).stdout.strip()
    github_sha = run(["git", "rev-parse", "--verify", "github/main"]).stdout.strip()
    if head_sha == origin_sha == github_sha:
        record("PASS", f"HEAD == origin/main == github/main ({head_sha[:12]})")
    else:
        lvl = "WARN" if args.dry_run else "FAIL"
        record(
            lvl,
            f"Remote parity mismatch: HEAD={head_sha[:12]} origin/main={origin_sha[:12] or 'missing'} github/main={github_sha[:12] or 'missing'}",
        )

    # 4. Tag absence locally, on origin, and on github
    local_tag = run(["git", "rev-parse", "-q", "--verify", f"refs/tags/{args.tag}"])
    if local_tag.returncode == 0:
        record("FAIL", f"Tag '{args.tag}' already exists locally")
    else:
        origin_tag = run(["git", "ls-remote", "--tags", "origin", f"refs/tags/{args.tag}"])
        gh_tag = run([
            "git", "-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
            "ls-remote", "--tags", "github", f"refs/tags/{args.tag}",
        ])
        if origin_tag.returncode != 0:
            record("WARN", f"Could not query origin tags ({origin_tag.stderr.strip()[:120]})")
        elif origin_tag.stdout.strip():
            record("FAIL", f"Tag '{args.tag}' already exists on origin")
        if gh_tag.returncode != 0:
            record("WARN", f"Could not query github tags ({gh_tag.stderr.strip()[:120]})")
        elif gh_tag.stdout.strip():
            record("FAIL", f"Tag '{args.tag}' already exists on github")
        if local_tag.returncode != 0 and not origin_tag.stdout.strip() and not gh_tag.stdout.strip():
            record("PASS", f"Tag '{args.tag}' is unused locally and on origin/github")

    # 5. scripts/pr_gate.sh PASS
    gate_base = "main" if run(["git", "rev-parse", "--verify", "main^{commit}"]).returncode == 0 else "origin/main"
    gate_res = run(["./scripts/pr_gate.sh", "--base", gate_base])
    if gate_res.returncode != 0:
        record("FAIL", f"scripts/pr_gate.sh --base {gate_base} failed:\n{gate_res.stdout}\n{gate_res.stderr}")
    else:
        record("PASS", f"scripts/pr_gate.sh --base {gate_base} passed")

    # 6. Open PRs on GitHub and Gitea
    open_prs: list[str] = []
    if shutil.which("gh"):
        gh_prs_res = run(["gh", "pr", "list", "--repo", REPO_GH, "--state", "open", "--json", "number,title,author,url"])
        if gh_prs_res.returncode == 0:
            try:
                gh_prs = json.loads(gh_prs_res.stdout or "[]")
            except json.JSONDecodeError:
                gh_prs = []
            for pr in gh_prs:
                author = (pr.get("author") or {}).get("login") or "unknown"
                open_prs.append(f"GitHub #{pr.get('number')} ({author}): {pr.get('title')} {pr.get('url')}")
        else:
            record("WARN", f"Could not query GitHub open PRs: {gh_prs_res.stderr.strip()[:120]}")
    else:
        record("WARN", "gh CLI not installed; skipping GitHub open-PR query")

    try:
        with urllib.request.urlopen(GITEA_API_URL, timeout=3) as resp:
            gitea_prs = json.loads(resp.read().decode("utf-8", errors="replace"))
        if isinstance(gitea_prs, list):
            for pr in gitea_prs:
                author = (pr.get("user") or {}).get("login") or "unknown"
                open_prs.append(f"Gitea #{pr.get('number')} ({author}): {pr.get('title')} {pr.get('html_url')}")
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        record("WARN", "Gitea API unreachable; skipped Gitea open-PR check")

    if open_prs:
        summary = "\n  - ".join(open_prs)
        if args.ack_open_prs:
            record("WARN", f"{len(open_prs)} open PR(s) acknowledged via --ack-open-prs:\n  - {summary}")
        else:
            record("FAIL", f"{len(open_prs)} open PR(s) found (diagnose first or pass --ack-open-prs):\n  - {summary}")
    else:
        record("PASS", "No open PRs on GitHub or Gitea")

    # 7. GitHub Pages build & repository metadata
    if shutil.which("gh"):
        pages_res = run(["gh", "api", f"repos/{REPO_GH}/pages/builds/latest"])
        if pages_res.returncode == 0:
            pages = json.loads(pages_res.stdout)
            p_status = pages.get("status")
            p_commit = pages.get("commit")
            if p_status == "built" and p_commit == head_sha:
                record("PASS", f"GitHub Pages status=built at HEAD ({head_sha[:12]})")
            elif p_status == "built" and args.dry_run:
                record("WARN", f"GitHub Pages status=built at {str(p_commit)[:12]} (HEAD is {head_sha[:12]}; dry-run)")
            else:
                record("FAIL", f"GitHub Pages status={p_status!r} commit={str(p_commit)[:12]} (expected built at {head_sha[:12]})")
        else:
            record("FAIL", f"Could not read GitHub Pages status: {pages_res.stderr.strip()[:160]}")

        meta_res = run(["gh", "repo", "view", REPO_GH, "--json", "description,homepageUrl,repositoryTopics"])
        if meta_res.returncode == 0:
            meta = json.loads(meta_res.stdout)
            desc = str(meta.get("description") or "")
            homepage = str(meta.get("homepageUrl") or "")
            topics = [t.get("name") for t in (meta.get("repositoryTopics") or []) if isinstance(t, dict) and t.get("name")]
            meta_issues = []
            if f"Radiance v{cmake_ver}" not in desc:
                meta_issues.append(f"description missing 'Radiance v{cmake_ver}'")
            if homepage != HOMEPAGE_URL:
                meta_issues.append(f"homepageUrl={homepage!r} (expected {HOMEPAGE_URL!r})")
            if not topics:
                meta_issues.append("repositoryTopics is empty")

            if not meta_issues:
                record("PASS", f"GitHub repo metadata clean (Radiance v{cmake_ver}, homepage, {len(topics)} topics)")
            elif args.fix_metadata and not args.dry_run:
                new_desc = (
                    re.sub(r"Radiance v\d+\.\d+\.\d+", f"Radiance v{cmake_ver}", desc)
                    if "Radiance v" in desc
                    else f"Unofficial personal 4x R9700 (gfx1201) TP4 lab fork of Radiance v{cmake_ver} with verified configs & benchmarks"
                )
                edit_cmd = ["gh", "repo", "edit", REPO_GH, "--description", new_desc, "--homepage", HOMEPAGE_URL]
                if not topics:
                    for t in DEFAULT_TOPICS:
                        edit_cmd.extend(["--add-topic", t])
                edit_res = run(edit_cmd)
                if edit_res.returncode == 0:
                    record("PASS", "GitHub repo metadata updated via --fix-metadata")
                else:
                    record("FAIL", f"--fix-metadata failed: {edit_res.stderr.strip()[:160]}")
            else:
                lvl = "WARN" if args.dry_run else "FAIL"
                record(lvl, f"GitHub repo metadata drift ({'; '.join(meta_issues)}); rerun with --fix-metadata")
        else:
            record("WARN", f"Could not inspect GitHub repo metadata: {meta_res.stderr.strip()[:140]}")

    # 8. Runtime/config diffs since previous *-tp4lab* tag + GHCR digest parity
    prev_tag = previous_tp4lab_tag(args.tag)
    runtime_changed: list[str] = []
    if prev_tag:
        diff_res = run(["git", "diff", "--name-only", f"{prev_tag}..HEAD"])
        runtime_changed = [f for f in diff_res.stdout.splitlines() if RUNTIME_CONFIG_RE.search(f)]
        record("PASS", f"Diff since previous tag '{prev_tag}': {len(runtime_changed)} runtime/config file(s) changed")
    else:
        runtime_changed = ["<initial-release>"]
        record("PASS", "No prior *-tp4lab* tag found; treating as full runtime release")

    if runtime_changed:
        build_hint = (
            f"Build/tag/push GHCR images on aibuild:\n"
            f"  docker/build.sh -t gfx1201\n"
            f"  docker tag radiance:latest {GHCR_IMAGE}:latest\n"
            f"  docker tag radiance:latest {GHCR_IMAGE}:{args.tag}\n"
            f"  docker tag radiance:latest {GHCR_IMAGE}:sha-{short7}\n"
            f"  docker push {GHCR_IMAGE}:latest && docker push {GHCR_IMAGE}:{args.tag} && docker push {GHCR_IMAGE}:sha-{short7}"
        )
        if args.skip_ghcr:
            record("WARN", f"GHCR digest parity check skipped (--skip-ghcr)\n{build_hint}")
        else:
            want_tags = ["latest", args.tag, f"sha-{short7}"]
            digests: dict[str, str] = {}
            notes: list[str] = []
            for t in want_tags:
                d, note = inspect_ghcr_digest(f"{GHCR_IMAGE}:{t}")
                if d:
                    digests[t] = d
                else:
                    notes.append(f"{t}: {note}")
            if len(digests) < len(want_tags):
                api_digests, api_err = inspect_ghcr_via_gh_api(want_tags)
                digests.update(api_digests)
                if api_err and len(digests) < len(want_tags):
                    notes.append(api_err)
            missing = [t for t in want_tags if t not in digests]
            if missing:
                record("FAIL", f"GHCR tag(s) missing or unverifiable ({', '.join(missing)}): {'; '.join(notes[:3])}\n{build_hint}")
            elif len(set(digests.values())) != 1:
                detail = ", ".join(f"{t}={d[:19]}" for t, d in digests.items())
                record("FAIL", f"GHCR digest mismatch across release tags ({detail})\n{build_hint}")
            else:
                record("PASS", f"GHCR digest parity verified across :latest, :{args.tag}, :sha-{short7} ({next(iter(digests.values()))[:19]})")

    # 9. Verification Evidence JSON
    default_ev = ROOT / "docs" / "releases" / f"{args.tag}-evidence.json"
    ev_path = args.evidence if args.evidence is not None else (default_ev if default_ev.exists() else None)
    if ev_path is not None:
        if not ev_path.exists():
            record("FAIL", f"Specified evidence JSON does not exist: {ev_path}")
        else:
            try:
                ev = json.loads(ev_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                record("FAIL", f"Evidence JSON {ev_path} is not valid JSON: {exc}")
                ev = None
            if isinstance(ev, dict):
                missing_keys = [k for k in EVIDENCE_REQUIRED_KEYS if not str(ev.get(k) or "").strip()]
                if missing_keys:
                    record("FAIL", f"Evidence JSON {ev_path} missing required field(s): {', '.join(missing_keys)}")
                else:
                    ev_commit = str(ev["commit"]).strip()
                    if not head_sha.startswith(ev_commit) and not ev_commit.startswith(head_sha[:7]):
                        lvl = "WARN" if args.dry_run else "FAIL"
                        record(lvl, f"Evidence commit '{ev_commit}' does not match HEAD '{head_sha[:12]}'")
                    else:
                        record("PASS", f"Evidence JSON {ev_path} validated (all {len(EVIDENCE_REQUIRED_KEYS)} required fields)")
            elif ev is not None:
                record("FAIL", f"Evidence JSON {ev_path} must be a JSON object")
    else:
        record("WARN", f"No evidence JSON attached (optional path: docs/releases/{args.tag}-evidence.json)")

    # 10. Hugging Face model-card drift check
    for lvl, msg in check_hf_cards(cmake_ver, strict=args.strict_hf):
        record(lvl, msg)

    print(f"\nRelease check summary: {len(failures)} failure(s), {len(warnings)} warning(s)")
    if failures:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
