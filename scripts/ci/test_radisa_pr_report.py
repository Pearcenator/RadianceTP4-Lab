#!/usr/bin/env python3
"""Offline unit tests for radisa_pr_report.py ttmp7 and advisory VGPR checks."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import radisa_pr_report as mod


class TestRadisaPrReportPolicy(unittest.TestCase):
    def test_parse_asm_counts_ttmp7_and_ignores_comments(self) -> None:
        asm = """\
kernel_1d: ; @kernel_1d
    s_mov_b32 s2, ttmp9 ; no ttmp7 here
    v_dual_fmac_f32 v0, v1, v2 :: v_dual_fmac_f32 v3, v4, v5
    s_endpgm
kernel_2d: ; @kernel_2d
    s_mov_b32 s3, ttmp7
    s_and_b32 s4, ttmp7, 0xffff
    s_endpgm
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.gfx1201.s"
            p.write_text(asm, encoding="utf-8")
            st = mod._parse_asm_per_kernel_stats(p)
        self.assertEqual(st["kernel_1d"]["ttmp7_count"], 0)
        self.assertEqual(st["kernel_1d"]["vopd_count"], 1)
        self.assertEqual(st["kernel_2d"]["ttmp7_count"], 2)

    def test_classify_against_base_waives_preexisting_ttmp7_and_blocks_new(self) -> None:
        raw_failures = [
            {
                "key": ("libr4d/foo.hip", "old_2d", "hazard:TTMP7_2D_3D_GRID"),
                "unit": "libr4d/foo.hip",
                "msg": "libr4d/foo.hip::old_2d: ISA hazard(s): TTMP7_2D_3D_GRID",
            },
            {
                "key": ("libr4d/foo.hip", "new_2d", "hazard:TTMP7_2D_3D_GRID"),
                "unit": "libr4d/foo.hip",
                "msg": "libr4d/foo.hip::new_2d: ISA hazard(s): TTMP7_2D_3D_GRID",
            },
        ]
        rows = [
            {"unit": "libr4d/foo.hip", "kernel_full": "old_2d", "err_rules": ["TTMP7_2D_3D_GRID"]},
            {"unit": "libr4d/foo.hip", "kernel_full": "new_2d", "err_rules": ["TTMP7_2D_3D_GRID"]},
        ]
        base = {
            ("libr4d/foo.hip", "old_2d"): {"err_rules": ["TTMP7_2D_3D_GRID"]},
            ("libr4d/foo.hip", "new_2d"): {"err_rules": []},
        }
        gate, identical, cold = mod._classify_against_base(raw_failures, rows, base, [])
        self.assertEqual(len(identical), 1)
        self.assertEqual(identical[0]["kernel"], "old_2d")
        self.assertEqual(len(cold), 0)
        self.assertEqual(len(gate), 1)
        self.assertIn("new_2d", gate[0])


if __name__ == "__main__":
    unittest.main()
