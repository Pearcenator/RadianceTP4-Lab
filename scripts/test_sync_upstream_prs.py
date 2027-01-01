#!/usr/bin/env python3
"""Unit tests for scripts/sync_upstream_prs.py (offline, no network)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codeberg_tool as cb
import sync_upstream_prs as mod


class TestSyncUpstreamPRs(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = json.loads(
            (Path(__file__).resolve().parent.parent / "docs" / "carried_prs.json").read_text(encoding="utf-8")
        )

    def test_manifest_has_expected_entries(self) -> None:
        self.assertEqual(self.manifest["upstream_git_url"], "https://git.stilldeadco.de/radiance/radiance-ro.git")
        nums = {int(p["number"]) for p in self.manifest["carried_prs"]}
        for expected in (1645, 1581, 1430, 1537, 1561, 1493, 1495, 1590, 1703, 1685, 1765):
            self.assertIn(expected, nums)

    def test_parse_latest_semver_tag(self) -> None:
        sample = "\n".join([
            "aaa111\trefs/tags/v2.9.0",
            "bbb222\trefs/tags/v2.14.0",
            "ccc333\trefs/tags/v2.15.0",
            "ddd444\trefs/tags/v2.14.0-tp4lab.1",
            "eee555\trefs/tags/v2.2.1",
        ])
        self.assertEqual(mod.parse_latest_semver_tag(sample, "v2.14.0"), "v2.15.0")
        self.assertEqual(mod.parse_latest_semver_tag("aaa111\trefs/tags/v2.13.0", "v2.14.0"), "v2.14.0")

    def test_refuses_http_api_to_stilldeadcode_mirror(self) -> None:
        with self.assertRaises(RuntimeError):
            mod.fetch_json("https://git.stilldeadco.de/api/v1/repos/radiance/radiance-ro/tags")
        with self.assertRaises(RuntimeError):
            cb.codeberg_request("GET", "https://git.stilldeadco.de/api/v1/user", "dummy")
        with self.assertRaises(RuntimeError):
            cb.codeberg_request("GET", "https://example.com/api/v1/user", "dummy")

    def test_codeberg_tool_parser(self) -> None:
        parser = cb.build_parser()
        args = parser.parse_args(["open-pr", "--head", "vick2djax:fix/x", "--title", "Fix X", "--body", "Details"])
        self.assertEqual(args.cmd, "open-pr")
        self.assertEqual(args.repo, "StillDeadcode/radiance")
        self.assertEqual(args.base, "main")

    def test_format_pr_status_no_token_fallback(self) -> None:
        st = mod.format_pr_status({"state": "carried_unverified", "merged": False, "error": None}, base_tag="v2.14.0")
        self.assertIn("Carried on `v2.14.0`", st)

    def test_render_and_splice_idempotent(self) -> None:
        report = {
            "checked_central": "Jan 1, 2027 at 2:40 PM CST",
            "base_tag": "v2.14.0",
            "base_commit": "9de96b5f",
            "latest_tag": "v2.15.0",
            "new_release_available": True,
            "prs": [
                {
                    "number": 1645,
                    "url": "https://codeberg.org/StillDeadcode/radiance/pulls/1645",
                    "author": "gostar",
                    "area": "libr4d / Pixtral Vision",
                    "summary": "Sweep all M bands",
                    "state": "closed",
                    "merged": True,
                    "error": None,
                },
                {
                    "number": 1537,
                    "url": "https://codeberg.org/StillDeadcode/radiance/pulls/1537",
                    "author": "gostar",
                    "area": "TP4 Collectives",
                    "summary": "all_reduce2",
                    "state": "open",
                    "merged": False,
                    "error": None,
                },
            ],
        }
        block = mod.render_markdown(self.manifest, report)
        self.assertIn("[#1645](https://codeberg.org/StillDeadcode/radiance/pulls/1645)", block)
        self.assertIn("Merged upstream (drop on next rebase)", block)
        self.assertIn("Open upstream", block)
        self.assertIn("New upstream Radiance tag detected", block)

        readme = "# Top\n\n## Quick Build & Serve\n\nBody\n"
        once = mod.splice_readme(readme, block)
        twice = mod.splice_readme(once, block)
        self.assertEqual(once, twice)
        self.assertEqual(once.count(mod.START_MARKER), 1)
        self.assertEqual(once.count(mod.END_MARKER), 1)


if __name__ == "__main__":
    unittest.main()
