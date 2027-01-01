#!/usr/bin/env python3
"""Authenticated Codeberg helper for StillDeadcode/radiance and vick2djax/radiance.

Reads the Codeberg token automatically from (in order):
  1. CODEBERG_TOKEN env var
  2. CODEBERG_TOKEN_FILE env var
  3. macOS login Keychain service `pearce-codeberg-token` (account `vick2djax`)
  4. ~/.codeberg-token-pearcenator
  5. /root/.codeberg-token-pearcenator (aibuild)

Never prints or logs the token. Standard-library only (Python 3.10+).
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sync_upstream_prs import load_token  # noqa: E402

API_BASE = "https://codeberg.org/api/v1"
DEFAULT_REPO = "StillDeadcode/radiance"
FORK_REPO = "vick2djax/radiance"


def codeberg_request(
    method: str,
    endpoint: str,
    token: str,
    payload: dict[str, Any] | None = None,
    timeout: int = 20,
) -> tuple[int, Any]:
    if "git.stilldeadco.de" in endpoint:
        raise RuntimeError("Refusing HTTP request to git.stilldeadco.de (git protocol only per llms.txt)")
    url = endpoint if endpoint.startswith("https://") else f"{API_BASE}/{endpoint.lstrip('/')}"
    if not url.startswith("https://codeberg.org/"):
        raise RuntimeError(f"Refusing non-Codeberg URL: {url}")
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/json",
        "User-Agent": "RadianceTP4-Lab-Codeberg-Tool/1.0",
    }
    data_bytes: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on {method.upper()} {url}: {body[:400]}") from exc


def require_token() -> str:
    tok = load_token()
    if not tok:
        raise RuntimeError(
            "Codeberg token not found (checked CODEBERG_TOKEN, CODEBERG_TOKEN_FILE, "
            "macOS Keychain 'pearce-codeberg-token', ~/.codeberg-token-pearcenator, "
            "and /root/.codeberg-token-pearcenator)."
        )
    return tok


def cmd_whoami(_args: argparse.Namespace) -> int:
    tok = require_token()
    st_u, user = codeberg_request("GET", "/user", tok)
    st_up, up = codeberg_request("GET", f"/repos/{DEFAULT_REPO}", tok)
    st_fk, fk = codeberg_request("GET", f"/repos/{FORK_REPO}", tok)
    out = {
        "status": st_u,
        "login": user.get("login"),
        "upstream": {
            "repo": up.get("full_name"),
            "http": st_up,
            "default_branch": up.get("default_branch"),
        },
        "fork": {
            "repo": fk.get("full_name"),
            "http": st_fk,
            "push": bool(fk.get("permissions", {}).get("push")),
        },
    }
    print(json.dumps(out, indent=2))
    return 0


def cmd_list_prs(args: argparse.Namespace) -> int:
    tok = require_token()
    qs = urllib.parse.urlencode({"state": args.state, "limit": args.limit})
    _, prs = codeberg_request("GET", f"/repos/{args.repo}/pulls?{qs}", tok)
    if args.json:
        print(json.dumps(prs, indent=2))
        return 0
    for pr in prs:
        user = (pr.get("user") or {}).get("login", "?")
        print(f"#{pr.get('number')} [{pr.get('state')}] ({user}) {pr.get('title')} — {pr.get('html_url')}")
    return 0


def cmd_get_pr(args: argparse.Namespace) -> int:
    tok = require_token()
    _, pr = codeberg_request("GET", f"/repos/{args.repo}/pulls/{args.number}", tok)
    if args.json:
        print(json.dumps(pr, indent=2))
        return 0
    summary = {
        "number": pr.get("number"),
        "state": pr.get("state"),
        "merged": bool(pr.get("merged")),
        "title": pr.get("title"),
        "author": (pr.get("user") or {}).get("login"),
        "head": (pr.get("head") or {}).get("label"),
        "base": (pr.get("base") or {}).get("ref"),
        "url": pr.get("html_url"),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _read_body(body: str | None, body_file: str | None) -> str:
    if body_file:
        return Path(body_file).read_text(encoding="utf-8")
    return body or ""


def cmd_open_pr(args: argparse.Namespace) -> int:
    tok = require_token()
    body = _read_body(args.body, args.body_file)
    payload = {
        "title": args.title,
        "head": args.head,
        "base": args.base,
        "body": body,
    }
    _, pr = codeberg_request("POST", f"/repos/{args.repo}/pulls", tok, payload=payload)
    print(json.dumps({"number": pr.get("number"), "state": pr.get("state"), "url": pr.get("html_url")}, indent=2))
    return 0


def cmd_comment_pr(args: argparse.Namespace) -> int:
    tok = require_token()
    body = _read_body(args.body, args.body_file)
    if not body.strip():
        raise RuntimeError("Comment body cannot be empty")
    _, res = codeberg_request("POST", f"/repos/{args.repo}/issues/{args.number}/comments", tok, payload={"body": body})
    print(json.dumps({"id": res.get("id"), "url": res.get("html_url")}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Authenticated Codeberg helper for RadianceTP4-Lab.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_who = sub.add_parser("whoami", help="Verify Codeberg token, upstream read access, and fork push access.")
    p_who.set_defaults(func=cmd_whoami)

    p_ls = sub.add_parser("list-prs", help="List pull requests on a Codeberg repo.")
    p_ls.add_argument("--repo", default=DEFAULT_REPO)
    p_ls.add_argument("--state", default="open", choices=("open", "closed", "all"))
    p_ls.add_argument("--limit", type=int, default=20)
    p_ls.add_argument("--json", action="store_true")
    p_ls.set_defaults(func=cmd_list_prs)

    p_get = sub.add_parser("get-pr", help="Inspect one pull request on Codeberg.")
    p_get.add_argument("number", type=int)
    p_get.add_argument("--repo", default=DEFAULT_REPO)
    p_get.add_argument("--json", action="store_true")
    p_get.set_defaults(func=cmd_get_pr)

    p_open = sub.add_parser("open-pr", help="Open a pull request on Codeberg.")
    p_open.add_argument("--repo", default=DEFAULT_REPO)
    p_open.add_argument("--head", required=True, help="Head branch (e.g. vick2djax:fix/my-branch)")
    p_open.add_argument("--base", default="main")
    p_open.add_argument("--title", required=True)
    p_open.add_argument("--body", default=None)
    p_open.add_argument("--body-file", default=None)
    p_open.set_defaults(func=cmd_open_pr)

    p_cmt = sub.add_parser("comment-pr", help="Post a comment on a Codeberg PR/issue.")
    p_cmt.add_argument("number", type=int)
    p_cmt.add_argument("--repo", default=DEFAULT_REPO)
    p_cmt.add_argument("--body", default=None)
    p_cmt.add_argument("--body-file", default=None)
    p_cmt.set_defaults(func=cmd_comment_pr)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
