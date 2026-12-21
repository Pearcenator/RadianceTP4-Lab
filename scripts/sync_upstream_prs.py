#!/usr/bin/env python3
"""Check live Codeberg status for carried upstream Radiance PRs and latest tag,
and update the auto-managed PR table in README.md.

Standard-library only (Python 3.10+).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

CENTRAL = ZoneInfo("America/Chicago")
START_MARKER = "<!-- UPSTREAM-PRS:START -->"
END_MARKER = "<!-- UPSTREAM-PRS:END -->"


def load_token() -> str | None:
    tok = os.environ.get("CODEBERG_TOKEN", "").strip()
    if tok:
        return tok
    tok_file = os.environ.get("CODEBERG_TOKEN_FILE", "").strip()
    if tok_file and Path(tok_file).is_file():
        return Path(tok_file).read_text(encoding="utf-8").strip() or None
    default_file = Path("/root/.codeberg-token-pearcenator")
    if default_file.is_file():
        return default_file.read_text(encoding="utf-8").strip() or None
    return None


def fetch_json(url: str, token: str | None = None, timeout: int = 20) -> Any:
    headers = {"User-Agent": "RadianceTP4-Lab-PR-Checker/1.0", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"token {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def query_upstream(manifest: dict[str, Any], token: str | None = None) -> dict[str, Any]:
    repo = manifest["upstream_repo"]
    api_base = f"https://codeberg.org/api/v1/repos/{repo}"

    latest_tag = manifest["base_tag"]
    try:
        tags = fetch_json(f"{api_base}/tags?limit=5", token=token)
        if isinstance(tags, list) and tags:
            latest_tag = str(tags[0].get("name") or latest_tag)
    except Exception as exc:
        print(f"WARN: could not query upstream tags: {exc}", file=sys.stderr)

    statuses: list[dict[str, Any]] = []
    for entry in manifest.get("carried_prs", []):
        num = int(entry["number"])
        url = f"{manifest['upstream_url']}/pulls/{num}"
        status = {
            "number": num,
            "url": url,
            "author": entry.get("author", ""),
            "area": entry.get("area", ""),
            "summary": entry.get("summary", ""),
            "notes": entry.get("notes", ""),
            "state": "unknown",
            "merged": False,
            "merged_at": None,
            "upstream_title": "",
            "error": None,
        }
        try:
            data = fetch_json(f"{api_base}/pulls/{num}", token=token)
            status["state"] = str(data.get("state") or "unknown").lower()
            status["merged"] = bool(data.get("merged"))
            status["merged_at"] = data.get("merged_at")
            status["upstream_title"] = str(data.get("title") or "")
            if data.get("html_url"):
                status["url"] = str(data["html_url"])
        except Exception as exc:
            status["error"] = str(exc)
        statuses.append(status)

    return {
        "checked_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "checked_central": dt.datetime.now(CENTRAL).strftime("%b %-d, %Y at %-I:%M %p %Z"),
        "base_tag": manifest["base_tag"],
        "base_commit": manifest["base_commit"],
        "latest_tag": latest_tag,
        "new_release_available": latest_tag != manifest["base_tag"],
        "prs": statuses,
    }


def format_pr_status(pr: dict[str, Any]) -> str:
    if pr.get("error"):
        return "Unchecked (API error)"
    if pr.get("merged"):
        return "Merged upstream (drop on next rebase)"
    st = pr.get("state", "unknown")
    if st == "open":
        return "Open upstream"
    if st == "closed":
        return "Closed upstream (review)"
    return st.capitalize()


def render_markdown(manifest: dict[str, Any], report: dict[str, Any]) -> str:
    upstream_url = manifest["upstream_url"]
    base_tag = manifest["base_tag"]
    base_commit = manifest["base_commit"]
    latest_tag = report["latest_tag"]
    prs = report["prs"]

    open_cnt = sum(1 for p in prs if not p.get("merged") and p.get("state") == "open")
    merged_cnt = sum(1 for p in prs if p.get("merged"))
    closed_cnt = sum(1 for p in prs if not p.get("merged") and p.get("state") == "closed")

    lines: list[str] = [START_MARKER]
    lines.append("## Upstream PRs Carried Here (Not Yet in Base Radiance)")
    lines.append("")
    base_line = (
        f"Base upstream release: **[Radiance `{base_tag}`]({upstream_url}/src/tag/{base_tag})** "
        f"(`{base_commit}`, ABI `{manifest['abi_version']}`). "
        f"Carrying **{len(prs)}** upstream PRs ({open_cnt} open"
    )
    if merged_cnt:
        base_line += f", **{merged_cnt} newly merged upstream**"
    if closed_cnt:
        base_line += f", {closed_cnt} closed"
    base_line += ")."
    lines.append(base_line)

    if report.get("new_release_available"):
        lines.append("")
        lines.append(
            f"> **New upstream Radiance tag detected:** [`{latest_tag}`]({upstream_url}/src/tag/{latest_tag}) "
            f"(this branch is currently based on `{base_tag}`)."
        )

    lines.append("")
    lines.append("| Upstream PR | Author | Area | What It Adds | Live Upstream Status |")
    lines.append("| --- | --- | --- | --- | --- |")
    for pr in prs:
        pr_link = f"[#{pr['number']}]({pr['url']})"
        summary = pr["summary"].replace("|", "\\|")
        area = pr["area"].replace("|", "\\|")
        author = pr["author"].replace("|", "\\|")
        st = format_pr_status(pr)
        lines.append(f"| {pr_link} | {author} | {area} | {summary} | {st} |")

    stacks = manifest.get("lab_only_stacks", [])
    if stacks:
        lines.append("")
        lines.append("**Lab-only stacks not yet PR'd upstream:**")
        for s in stacks:
            lines.append(f"- **{s['name']}:** {s['summary']}")

    lines.append("")
    lines.append(
        f"_Auto-checked against Codeberg on {report['checked_central']} via "
        f"[`scripts/sync_upstream_prs.py`](scripts/sync_upstream_prs.py) "
        f"(manifest: [`docs/carried_prs.json`](docs/carried_prs.json))._"
    )
    lines.append(END_MARKER)
    return "\n".join(lines)


def splice_readme(readme_text: str, block: str) -> str:
    if START_MARKER in readme_text and END_MARKER in readme_text:
        pre, rest = readme_text.split(START_MARKER, 1)
        _, post = rest.split(END_MARKER, 1)
        return pre + block + post
    anchor = "## Quick Build & Serve"
    if anchor in readme_text:
        pre, post = readme_text.split(anchor, 1)
        return pre.rstrip() + "\n\n" + block + "\n\n" + anchor + post
    return readme_text.rstrip() + "\n\n" + block + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check carried upstream Radiance PRs and update README.md.")
    ap.add_argument("--manifest", default="docs/carried_prs.json", help="Path to carried_prs.json")
    ap.add_argument("--readme", default="README.md", help="Path to README.md")
    ap.add_argument("--write", action="store_true", help="Update README.md in place")
    ap.add_argument("--check", action="store_true", help="Exit 1 if any PR merged/closed or a newer tag dropped")
    ap.add_argument("--json-out", default="", help="Optional path to write machine-readable status JSON")
    args = ap.parse_args(argv)

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    token = load_token()
    report = query_upstream(manifest, token=token)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    block = render_markdown(manifest, report)
    if args.write:
        readme_path = Path(args.readme)
        old_text = readme_path.read_text(encoding="utf-8")
        new_text = splice_readme(old_text, block)
        if new_text != old_text:
            readme_path.write_text(new_text, encoding="utf-8")
            print(f"Updated {readme_path}")
        else:
            print(f"No change to {readme_path}")
    else:
        print(block)

    action_items: list[str] = []
    if report["new_release_available"]:
        action_items.append(f"New Radiance tag: {report['latest_tag']} (base {report['base_tag']})")
    for pr in report["prs"]:
        if pr["merged"]:
            action_items.append(f"PR #{pr['number']} merged upstream")
        elif pr["state"] == "closed":
            action_items.append(f"PR #{pr['number']} closed upstream")

    if action_items:
        print("UPSTREAM CHANGES DETECTED:", "; ".join(action_items), file=sys.stderr)
        if args.check:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
