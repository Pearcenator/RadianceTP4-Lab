#!/usr/bin/env python3
"""Unit tests for tools/ds41_presets.py V2 compatibility and V3 sizing invariants."""

import glob
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import ds41_presets as dp  # noqa: E402


class TestDs41Presets(unittest.TestCase):
    def test_v2_default_preserves_shipped_budgets(self):
        c4_256 = next(c for c in dp.CELLS if (c[0], c[1]) == (4, 256))
        p = dp.plan(*c4_256)
        host_mib, pool_mib, prefix_mib, ngram, no_disk = dp.effective_budget(p)
        self.assertEqual((host_mib, pool_mib, prefix_mib, ngram, no_disk),
                         (233472, 51200, 40960, "ram", True))

        # Generated V2 YAML matches committed configs/tp4-ds41-256gib.yaml (non-comment keys).
        shipped = os.path.join(ROOT, "configs", "tp4-ds41-256gib.yaml")
        with open(shipped, encoding="utf-8") as f:
            shipped_body = [l for l in f.read().splitlines() if l.strip() and not l.lstrip().startswith("#")]
        gen_body = [l for l in dp.cell_yaml(p).splitlines() if l.strip() and not l.lstrip().startswith("#")]
        self.assertEqual(gen_body, shipped_body)

    def test_v3_flagship_sizing_invariants(self):
        prof = dp.resolve_profile("v3-flagship")
        self.assertAlmostEqual(prof["expert_plane_gib"], 208.57, places=2)

        for tp, ram, ctx, seqs, chunk, interval in dp.CELLS:
            p = dp.plan(tp, ram, ctx, seqs, chunk, interval, profile=prof)
            host_mib, pool_mib, prefix_mib, ngram, no_disk = dp.effective_budget(p)

            # V3 always places 188.83 GiB FP8 Engram on disk, even on 256 GiB hosts.
            self.assertEqual(ngram, "disk", f"({tp}, {ram}) must use ngram-placement: disk")
            self.assertGreaterEqual(p["free_mib"], 0, f"({tp}, {ram}) overran host-mib")
            self.assertLessEqual(host_mib + 4096, ram * dp.GIB, f"({tp}, {ram}) <4 GiB headroom")
            self.assertGreater(pool_mib, 0, f"({tp}, {ram}) non-positive host-pool-mib")

            if ram <= 192:
                self.assertEqual(prefix_mib, 0, f"({tp}, {ram}) must set prefix-cache-mib: 0")
            else:
                self.assertGreaterEqual(prefix_mib, 8192)
                self.assertLessEqual(prefix_mib, 16384)

            if (tp, ram) == (4, 256):
                self.assertGreaterEqual(pool_mib, 141312)
                self.assertLessEqual(pool_mib, 163840)
                self.assertTrue(no_disk, "(4, 256) V3 Flagship must fit with zero NVMe expert spill")
            if (tp, ram) in {(4, 192), (2, 256)}:
                self.assertTrue(no_disk, f"({tp}, {ram}) V3 Flagship should fit with zero NVMe expert spill")

    def test_v3_compact_profiles_unlock_tp4_128gib_zero_spill(self):
        for name, expected_gib, ram_at_256 in (("v3-compact", 164.43, True), ("v3-compact-157", 157.00, False)):
            prof = dp.resolve_profile(name)
            self.assertAlmostEqual(prof["expert_plane_gib"], expected_gib, places=2)
            for tp, ram, ctx, seqs, chunk, interval in dp.CELLS:
                p = dp.plan(tp, ram, ctx, seqs, chunk, interval, profile=prof)
                host_mib, pool_mib, prefix_mib, ngram, no_disk = dp.effective_budget(p)
                if ram_at_256 and (tp, ram) == (4, 256):
                    self.assertEqual(ngram, "ram")
                elif ram <= 192 or not ram_at_256:
                    self.assertEqual(ngram, "disk")
                self.assertGreaterEqual(p["free_mib"], 0)
                self.assertLessEqual(host_mib + 4096, ram * dp.GIB)
                if ram <= 192:
                    self.assertEqual(prefix_mib, 0)
                if (tp, ram) == (4, 128):
                    self.assertTrue(no_disk, f"{name} must fit TP4 128 GiB with zero NVMe expert spill")

    def test_cli_v3_and_compact_generate_valid_yaml(self):
        checker = os.path.join(ROOT, "scripts", "check_radiance_yaml.py")
        for cli_args, expected_engram in (
            (["--v3", "--all"], "ngram-placement: disk"),
            (["--profile", "v3-compact", "--all"], "ngram-placement: ram"),
            (["--profile", "v3-compact-157", "--all"], "ngram-placement: disk"),
        ):
            with tempfile.TemporaryDirectory() as td:
                rc = dp.main(cli_args + ["--out", td])
                self.assertEqual(rc, 0)
                yamls = sorted(glob.glob(os.path.join(td, "*.yaml")))
                self.assertEqual(len(yamls), len(dp.CELLS) + len(dp.EXTRA_PRESETS))
                res = subprocess.run([sys.executable, checker, *yamls],
                                     capture_output=True, text=True, check=False)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                # Verify tp4-256 YAML content directly.
                with open(os.path.join(td, "tp4-ds41-256gib.yaml"), encoding="utf-8") as f:
                    txt = f.read()
                self.assertIn(expected_engram, txt)
                self.assertIn("tp-wire: exact", txt)
                self.assertIn("weights-disk-tier: false", txt)
                self.assertIn("checkpoint-interval: 16384", txt)
                self.assertIn("prefill-span: 1", txt)
                self.assertIn("gpu-headroom-mib: 96", txt)
                self.assertIn("vm.compact_unevictable_allowed=0", txt)


if __name__ == "__main__":
    unittest.main()
