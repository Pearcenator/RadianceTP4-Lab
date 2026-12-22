#!/usr/bin/env python3
"""Unit tests for scripts/sync_upstream_prs.py (offline, no network)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sync_upstream_prs as mod


class TestSyncUpstreamPRs(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = json.loads(
            (Path(__file__).resolve().parent.parent / "docs" / "carried_prs.json").read_text(encoding="utf-8")
        )

    def test_manifest_has_expected_entries(self) -> None:
        nums = {int(p["number"]) for p in self.manifest["carried_prs"]}
        for expected in (1589, 1581, 1582, 1537, 1564, 1575, 1576, 1591, 1592, 1493, 1495):
            self.assertIn(expected, nums)

    def test_render_and_splice_idempotent(self) -> None:
        report = {
            "checked_central": "Dec 21, 2026 at 2:50 PM CST",
            "base_tag": "v2.12.0",
            "base_commit": "45bdf760",
            "latest_tag": "v2.12.1",
            "new_release_available": True,
            "prs": [
                {
                    "number": 1589,
                    "url": "https://codeberg.org/StillDeadcode/radiance/pulls/1589",
                    "author": "Pearcenator (vick2djax)",
                    "area": "MoE",
                    "summary": "Unscoped glm_router stem",
                    "state": "closed",
                    "merged": True,
                    "error": None,
                },
                {
                    "number": 1592,
                    "url": "https://codeberg.org/StillDeadcode/radiance/pulls/1592",
                    "author": "gostar",
                    "area": "libr4d",
                    "summary": "ar_wres_write_4rank",
                    "state": "open",
                    "merged": False,
                    "error": None,
                },
            ],
        }
        block = mod.render_markdown(self.manifest, report)
        self.assertIn("[#1589](https://codeberg.org/StillDeadcode/radiance/pulls/1589)", block)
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
