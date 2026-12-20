"""The ISA gate never reads a missing kernel count as 0, and a unit with no device code is reported as such.

Drives `radisa_pr_report.py isa-gate` through `main()` with the compiler and radisa replaced by
fixtures: `one_kernel.gfx1201.s` (one kernel with full `.s` metadata) and `host_only.gfx1201.s`
(a real clang 22 / ROCm 7.2 compile of libr4d/r4d_ar_entry.hip: `amdhsa.kernels: []` and a CUID byte).
The fake radisa reports copy the shape radisa returns for those inputs.
"""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "radisa_pr_report"
sys.path.insert(0, str(ROOT / "scripts" / "ci"))
import radisa_pr_report as rpr

KERNEL = "_Z6k_testPf"
SHORT = rpr._shorten_kernel_name(KERNEL)  # messages name kernels the way the report table does
FULL_META = {
    ".group_segment_fixed_size": 0, ".max_flat_workgroup_size": 256, ".private_segment_fixed_size": 0,
    ".sgpr_count": 4, ".sgpr_spill_count": 0, ".vgpr_count": 1, ".vgpr_spill_count": 0, ".wavefront_size": 32,
}


def kernel_rep(meta=None, name=KERNEL, instructions=3, findings=()):
    return {"name": name, "instructions": instructions, "metadata": dict(FULL_META if meta is None else meta),
            "findings": list(findings)}


def report(*kernels):
    return {"schema": "radisa-check-v1", "status": "PASS", "findings": [], "kernels": list(kernels)}


# What radisa returns for host_only.gfx1201.s (radisa-check-v1, rel-ci-suite ec779d8).
SNIPPET = {
    "name": "<snippet>", "instructions": 0,
    "metadata": {".group_segment_fixed_size": 0, ".max_flat_workgroup_size": None,
                 ".private_segment_fixed_size": 0, ".sgpr_count": 0, ".sgpr_spill_count": None,
                 ".vgpr_count": 0, ".vgpr_spill_count": None, ".wavefront_size": 32},
    "findings": [{"rule": "BYTE_COVERAGE", "severity": "incomplete",
                  "message": "not every kernel byte was decoded", "pc": None}],
}


class IsaGateTest(unittest.TestCase):
    def run_gate(self, units, base=None, base_via_env=False):
        """units: {relative .hip path: (.s text, radisa report)}. Returns (rc, report json, markdown, stderr).

        base: a base radisa_pr_report.json (dict, or raw text) to pass as --base-report (or as env
        RADISA_BASE_REPORT when base_via_env); the lane's base_ref_waived.txt is left in self.waived_txt.
        """
        self.waived_txt = None
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src", Path(tmp) / "out"
            by_stem = {}
            for rel, (asm, rep) in units.items():
                p = src / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("// fixture\n")
                by_stem[p.stem] = (asm, rep)

            def fake_compile(hip_path, out_asm, **_kw):
                out_asm.parent.mkdir(parents=True, exist_ok=True)
                out_asm.write_text(by_stem[Path(hip_path).stem][0])
                return True, "", ["clang++", "-S", "--cuda-device-only", "-o", str(out_asm), str(hip_path)]

            def fake_radisa(asm_path, **_kw):
                rep = by_stem[Path(asm_path).name.split(".")[0]][1]
                return 0, copy.deepcopy(rep), ""

            md = Path(tmp) / "summary.md"
            argv = ["isa-gate", "--radiance-dir", str(src), "--suite-dir", str(src), "--clangxx", "/none/clang++",
                    "--rocm-include", str(src), "--out-dir", str(out), "--summary-md", str(md),
                    *[str(src / rel) for rel in units]]
            env = {}
            if base is not None:
                bp = Path(tmp) / "base" / "isa" / "radisa_pr_report.json"
                bp.parent.mkdir(parents=True)
                bp.write_text(base if isinstance(base, str) else json.dumps(base))
                summary = bp.parent.parent / "stage2_summary.md"  # the receipt path the lane names
                summary.write_text("base\n")
                if base_via_env:
                    env = {"RADISA_BASE_REPORT": str(summary), "RADISA_BASE_LABEL": "/lane/base/stage2_summary.md"}
                else:
                    argv[1:1] = ["--base-report", str(summary), "--base-label", "/lane/base/stage2_summary.md"]
            err = io.StringIO()
            with patch.dict(os.environ, env), \
                    patch.object(rpr, "_compile_hip_to_gfx1201_asm", fake_compile), \
                    patch.object(rpr, "_run_radisa_check", fake_radisa), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = rpr.main(argv)
            waived = out / "base_ref_waived.txt"
            self.waived_txt = waived.read_text() if waived.exists() else None
            if base is None:
                self.assertFalse(waived.exists(), "no base report: no waiver file")
            return rc, json.loads((out / "radisa_pr_report.json").read_text()), md.read_text(), err.getvalue()

    @classmethod
    def setUpClass(cls):
        cls.kernel_s = (DATA / "one_kernel.gfx1201.s").read_text()
        cls.host_s = (DATA / "host_only.gfx1201.s").read_text()

    def test_null_spill_count_filled_from_asm_metadata(self):
        meta = dict(FULL_META, **{".vgpr_spill_count": None})
        rc, rep, _, err = self.run_gate({"lib/k.hip": (self.kernel_s, report(kernel_rep(meta)))})
        self.assertEqual(rc, 0, rep["failures"])
        row = rep["kernels"][0]
        self.assertEqual(row["vgpr_spills"], 0)
        self.assertEqual(row["meta_from_asm"], [".vgpr_spill_count"])
        self.assertIn(f"[radisa-gate] lib/k.hip::{SHORT}", err)

    def test_null_in_both_sources_fails_naming_unit_kernel_field(self):
        meta = dict(FULL_META, **{".vgpr_spill_count": None})
        asm = self.kernel_s.replace("    .vgpr_spill_count: 0\n", "")
        rc, rep, _, _ = self.run_gate({"lib/k.hip": (asm, report(kernel_rep(meta)))})
        self.assertEqual(rc, 1)
        self.assertEqual(rep["status"], "FAIL")
        self.assertIn(f"lib/k.hip::{SHORT}: .vgpr_spill_count is missing in radisa's report and in the .s metadata",
                      rep["failures"])
        self.assertIsNone(rep["kernels"][0]["vgpr_spills"])

    def test_numeric_counts_unchanged(self):
        rc, rep, _, _ = self.run_gate({"lib/k.hip": (self.kernel_s, report(kernel_rep()))})
        self.assertEqual(rc, 0, rep["failures"])
        row = rep["kernels"][0]
        self.assertEqual((row["vgprs"], row["sgprs"], row["private_bytes"], row["vgpr_spills"], row["sgpr_spills"]),
                         (1, 4, 0, 0, 0))
        self.assertEqual(row["meta_from_asm"], [])
        self.assertEqual(rep["kernels_checked"], 1)
        # A real VGPR spill still fails the way it did before.
        meta = dict(FULL_META, **{".vgpr_spill_count": 2, ".private_segment_fixed_size": 8})
        rc, rep, _, _ = self.run_gate({"lib/k.hip": (self.kernel_s, report(kernel_rep(meta)))})
        self.assertEqual(rc, 1)
        self.assertIn("unexpected scratch spill (private=8B, vgpr_spills=2, sgpr_spills=0)", rep["failures"][0])

    def test_host_only_unit_is_a_visible_row(self):
        rc, rep, md, err = self.run_gate({"libr4d/r4d_ar_entry.hip": (self.host_s, report(SNIPPET))})
        self.assertEqual(rc, 0, rep["failures"])
        self.assertEqual(rep["host_only_units"], ["libr4d/r4d_ar_entry.hip"])
        self.assertEqual(rep["kernels_checked"], 0)
        self.assertIn("| `libr4d/r4d_ar_entry.hip` | 0 kernels (host-only) |", md)
        self.assertIn("Host-only units (0 kernels):** 1", md)
        self.assertIn("libr4d/r4d_ar_entry.hip: 0 kernels (host-only)", err)

    def test_empty_kernel_list_but_snippet_has_an_instruction_fails(self):
        snip = dict(SNIPPET, instructions=1)
        rc, rep, _, _ = self.run_gate({"libr4d/r4d_ar_entry.hip": (self.host_s, report(snip))})
        self.assertEqual(rc, 1)
        self.assertEqual(rep["host_only_units"], [])
        self.assertTrue(any("BYTE_COVERAGE" in f for f in rep["failures"]), rep["failures"])
        self.assertTrue(any(".vgpr_spill_count is missing" in f for f in rep["failures"]), rep["failures"])

    def test_other_near_misses_fail(self):
        two = report(SNIPPET, dict(SNIPPET, name="<snippet2>"))
        rc, rep, _, _ = self.run_gate({"libr4d/r4d_ar_entry.hip": (self.host_s, two)})
        self.assertEqual(rc, 1, "a second pseudo-kernel is not host-only")
        unreadable = self.host_s.replace("amdhsa.kernels:  []", "amdhsa.kernls:  []")
        rc, rep, _, _ = self.run_gate({"libr4d/r4d_ar_entry.hip": (unreadable, report(SNIPPET))})
        self.assertEqual(rc, 1)
        self.assertTrue(any("cannot read the amdhsa.kernels list" in f for f in rep["failures"]), rep["failures"])
        bare = self.host_s.replace("amdhsa.kernels:  []", "amdhsa.kernels:")
        rc, rep, _, _ = self.run_gate({"libr4d/r4d_ar_entry.hip": (bare, report(SNIPPET))})
        self.assertEqual(rc, 1, "a bare `amdhsa.kernels:` is null, not an explicit empty list")
        # An empty kernel list with no radisa entry at all is not host-only either: no silent skip.
        rc, rep, md, _ = self.run_gate({"libr4d/r4d_ar_entry.hip": (self.host_s, report())})
        self.assertEqual(rc, 1)
        self.assertIn("libr4d/r4d_ar_entry.hip: the .s lists no kernels, but it is not a host-only unit "
                      "(radisa returned 0 entries; host-only needs one 0-instruction <snippet> and no kernel "
                      "symbol in the .s)", rep["failures"])

    def test_asm_kernel_radisa_did_not_return_fails(self):
        rc, rep, _, _ = self.run_gate({"lib/k.hip": (self.kernel_s, report())})
        self.assertEqual(rc, 1)
        self.assertIn(f"lib/k.hip::{SHORT}: kernel is in the .s metadata but radisa did not report it",
                      rep["failures"])

    def test_two_units_are_both_audited(self):
        rc, rep, md, _ = self.run_gate({
            "libr4d/r4d_ar_entry.hip": (self.host_s, report(SNIPPET)),
            "lib/k.hip": (self.kernel_s, report(kernel_rep())),
        })
        self.assertEqual(rc, 0, rep["failures"])
        self.assertEqual(rep["units_checked"], 2)
        self.assertEqual(sorted({r["unit"] for r in rep["kernels"]}), ["lib/k.hip", "libr4d/r4d_ar_entry.hip"])
        self.assertEqual((rep["kernels_checked"], len(rep["host_only_units"])), (1, 1))
        self.assertIn("Units compiled on CPU (`--offload-arch=gfx1201`):** 2", md)


    # ---- opt-in base-report mode: judge against the upstream release's own report -------------------

    UNIT = "lib/k.hip"

    @staticmethod
    def spill_meta(private, vgpr):
        return dict(FULL_META, **{".vgpr_spill_count": vgpr, ".private_segment_fixed_size": private})

    @staticmethod
    def base_rep(private=0, vgpr=0, err_rules=(), unit=UNIT, name=KERNEL):
        row = {"unit": unit, "kernel_full": name, "kernel_short": SHORT, "private_bytes": str(private),
               "vgpr_spills": str(vgpr), "sgpr_spills": "0", "err_rules": list(err_rules), "warn_rules": []}
        return {"schema": "radisa-pr-gate/2", "status": "FAIL", "kernels": [row], "failures": ["x"]}

    def scratch_s(self, in_loop):
        """one_kernel.gfx1201.s with scratch ops: the store before the loop and the load after it (cold,
        as in the real kpar prologue/epilogue), or both ops between the loop label and its back-edge."""
        body = ("\ts_load_b64 s[0:1], s[0:1], 0x0\n"
                + ("" if in_loop else "\tscratch_store_b32 off, v14, off\n")
                + ".LBB0_1:                                ; =>This Inner Loop Header: Depth=1\n"
                + ("\tscratch_store_b32 off, v14, off\n\tscratch_load_b32 v14, off, off\n" if in_loop else "")
                + "\tv_add_nc_u32_e32 v0, 1, v0\n"
                + "\ts_cbranch_scc1 .LBB0_1\n"
                + ("" if in_loop else "\tscratch_load_b32 v14, off, off\n")
                + "\ts_endpgm\n")
        old = "\ts_load_b64 s[0:1], s[0:1], 0x0\n\tv_mov_b32_e32 v0, 0\n\ts_endpgm\n"
        self.assertIn(old, self.kernel_s)
        return self.kernel_s.replace(old, body)

    def gate_spill(self, base, private=8, vgpr=1, in_loop=False, **kw):
        return self.run_gate({self.UNIT: (self.scratch_s(in_loop), report(kernel_rep(self.spill_meta(private, vgpr))))},
                             base=base, **kw)

    def test_base_mode_off_keeps_the_strict_gate(self):
        rc, rep, md, _ = self.gate_spill(None)
        self.assertEqual(rc, 1)
        self.assertIn("unexpected scratch spill (private=8B, vgpr_spills=1, sgpr_spills=0)", rep["failures"][0])
        for key in ("base_report", "base_report_sha256", "waived_base_identical", "waived_cold"):
            self.assertNotIn(key, rep)
        self.assertNotIn("Judged against base report", md)

    def test_base_mode_waives_a_failure_the_base_has_too(self):
        # valid case: the same kernel spills the same 8B/1 in the base, so the candidate adds nothing
        rc, rep, md, _ = self.gate_spill(self.base_rep(8, 1), in_loop=True)  # even inside a loop
        self.assertEqual((rc, rep["status"], rep["failures"]), (0, "PASS", []), rep["failures"])
        self.assertEqual([(w["kind"], w["detail"]) for w in rep["waived_base_identical"]],
                         [("spill", "8B/1 (base 8B/1)")])
        self.assertEqual(rep["waived_cold"], [])
        self.assertEqual(rep["base_report"], "/lane/base/stage2_summary.md")
        self.assertEqual(len(rep["base_report_sha256"]), 64)
        lines = self.waived_txt.splitlines()
        self.assertEqual(lines[0], "radisa PASS base-ref /lane/base/stage2_summary.md")
        self.assertIn(f"radisa-waived base-identical {self.UNIT}::{SHORT} spill 8B/1 (base 8B/1)", lines)
        self.assertIn("radisa-waived base-identical 1 cold-spill 0", lines)
        self.assertIn("Judged against base report `/lane/base/stage2_summary.md`", md)

    def test_base_mode_env_var_equals_the_argument(self):
        rc, rep, _, _ = self.gate_spill(self.base_rep(8, 1), base_via_env=True)
        self.assertEqual(rc, 0, rep["failures"])
        self.assertEqual(rep["base_report"], "/lane/base/stage2_summary.md")

    def test_base_mode_waives_a_hazard_the_base_has_and_fails_a_new_one(self):
        haz = lambda rule: report(kernel_rep(findings=[{"rule": rule, "severity": "error", "message": "m", "pc": 1}]))
        rc, rep, _, _ = self.run_gate({self.UNIT: (self.kernel_s, haz("CHAIN_MISSING_DCACHE_INV"))},
                                      base=self.base_rep(err_rules=["CHAIN_MISSING_DCACHE_INV"]))
        self.assertEqual(rc, 0, rep["failures"])
        self.assertEqual(rep["waived_base_identical"][0]["kind"], "hazard:CHAIN_MISSING_DCACHE_INV")
        # invalid case: a rule the base kernel does not have (the base has a different one, or none)
        for base_rules in (["VALU_TRANS_USE_HAZARD"], []):
            rc, rep, _, _ = self.run_gate({self.UNIT: (self.kernel_s, haz("CHAIN_MISSING_DCACHE_INV"))},
                                          base=self.base_rep(err_rules=base_rules))
            self.assertEqual(rc, 1)
            self.assertEqual(rep["status"], "FAIL")
            self.assertEqual(rep["failures"], [f"{self.UNIT}::{SHORT}: ISA hazard(s): CHAIN_MISSING_DCACHE_INV"])
            self.assertTrue(self.waived_txt.startswith("radisa FAIL base-ref"))

    def test_base_mode_fails_a_worse_spill_inside_a_loop(self):
        # invalid case: 12B/2 against the base's 8B/1, with the scratch ops inside the loop
        rc, rep, _, _ = self.gate_spill(self.base_rep(8, 1), private=12, vgpr=2, in_loop=True)
        self.assertEqual(rc, 1)
        self.assertEqual(rep["failures"], [f"{self.UNIT}::{SHORT}: unexpected scratch spill "
                                          "(private=12B, vgpr_spills=2, sgpr_spills=0)"])
        self.assertEqual((rep["waived_base_identical"], rep["waived_cold"]), ([], []))

    def test_base_mode_waives_a_worse_spill_only_when_every_scratch_op_is_cold(self):
        rc, rep, _, _ = self.gate_spill(self.base_rep(8, 1), private=12, vgpr=2, in_loop=False)
        self.assertEqual(rc, 0, rep["failures"])
        self.assertEqual(rep["waived_base_identical"], [])
        (w,) = rep["waived_cold"]
        self.assertEqual(len(w["scratch_lines"]), 2)
        self.assertIn("12B/2 (base 8B/1)", w["detail"])
        self.assertIn("none inside a loop", w["detail"])
        self.assertIn(f"radisa-waived cold-spill {self.UNIT}::{SHORT} 12B/2 (base 8B/1)", self.waived_txt)
        # a kernel the base does not have at all is judged the same way
        rc, rep, _, _ = self.gate_spill(self.base_rep(8, 1, name="_Z5otherPf"), in_loop=False)
        self.assertEqual(rc, 0, rep["failures"])
        self.assertIn("no base kernel", rep["waived_cold"][0]["detail"])
        rc, rep, _, _ = self.gate_spill(self.base_rep(8, 1, name="_Z5otherPf"), in_loop=True)
        self.assertEqual(rc, 1)

    def test_base_mode_does_not_waive_what_it_cannot_prove(self):
        # the spill is real but the .s has no scratch op to place: not provably cold
        rc, rep, _, _ = self.run_gate({self.UNIT: (self.kernel_s, report(kernel_rep(self.spill_meta(8, 1))))},
                                      base=self.base_rep(0, 0))
        self.assertEqual(rc, 1, "a spill with no scratch op in the .s is not provably cold")
        # the base spills less in bytes only: private bytes alone make it worse
        rc, rep, _, _ = self.gate_spill(self.base_rep(8, 2), private=12, vgpr=2, in_loop=True)
        self.assertEqual(rc, 1)
        # a failure that is neither a spill nor a hazard is never waived, even for a base kernel
        meta = dict(FULL_META, **{".vgpr_spill_count": None})
        asm = self.kernel_s.replace("    .vgpr_spill_count: 0\n", "")
        rc, rep, _, _ = self.run_gate({self.UNIT: (asm, report(kernel_rep(meta)))}, base=self.base_rep())
        self.assertEqual(rc, 1)
        self.assertIn(".vgpr_spill_count is missing", rep["failures"][0])

    def test_base_mode_waives_a_metadata_gap_only_when_the_base_reports_the_same_message(self):
        # the rel_dec_score_loaded case: a field radisa and the .s both lack, in base and candidate alike
        asm = self.kernel_s.replace("    .vgpr_spill_count: 0\n", "")
        units = {self.UNIT: (asm, report(kernel_rep(dict(FULL_META, **{".vgpr_spill_count": None}))))}
        msg = f"{self.UNIT}::{SHORT}: .vgpr_spill_count is missing in radisa's report and in the .s metadata"
        same = dict(self.base_rep(), failures=[msg])
        rc, rep, _, _ = self.run_gate(units, base=same)
        self.assertEqual(rc, 0, rep["failures"])
        self.assertEqual([(w["kind"], w["detail"]) for w in rep["waived_base_identical"]],
                         [("meta:.vgpr_spill_count", "same message in base")])
        # invalid case: the base lists other messages (another field, another kernel, none): the candidate's is new
        for other in ([msg.replace("vgpr", "sgpr")], [msg.replace(SHORT, "other")], []):
            rc, rep, _, _ = self.run_gate(units, base=dict(self.base_rep(), failures=other))
            self.assertEqual(rc, 1, other)
            self.assertEqual(rep["failures"], [msg])

    def test_base_mode_unit_missing_from_the_base_is_all_new(self):
        rc, rep, _, _ = self.gate_spill(self.base_rep(8, 1, unit="lib/other.hip"), in_loop=True)
        self.assertEqual(rc, 1)

    def test_base_mode_refuses_an_unusable_base_report(self):
        for bad in ("not json", json.dumps({"schema": "other", "kernels": []}),
                    json.dumps({"schema": "radisa-pr-gate/2", "kernels": []})):
            rc, _, _, err = self._run_bad_base(bad)
            self.assertEqual(rc, 2, bad)
            self.assertIn("unusable base report", err)

    def _run_bad_base(self, bad):
        """run_gate reads the output files after the run; an unusable base returns before they exist."""
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "b.json"
            base.write_text(bad)
            src = Path(tmp) / "src" / "lib" / "k.hip"
            src.parent.mkdir(parents=True)
            src.write_text("// fixture\n")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = rpr.main(["isa-gate", "--base-report", str(base), "--radiance-dir", tmp, "--suite-dir", tmp,
                               "--clangxx", "/none/clang++", "--out-dir", str(Path(tmp) / "out"), str(src)])
        return rc, None, None, err.getvalue()

    def _run_base_ref_repo(self, base_hip_text, head_hip_text, fake_compile, fake_radisa, base_ref="HEAD~1"):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            repo, out = Path(tmp) / "repo", Path(tmp) / "out"
            repo.mkdir()
            def git(*a):
                subprocess.run(["git", *a], cwd=str(repo), check=True, capture_output=True, text=True)
            git("init", "-q", "-b", "main")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.invalid")
            hip = repo / "lib" / "k.hip"
            hip.parent.mkdir(parents=True)
            hip.write_text(base_hip_text)
            git("add", ".")
            git("commit", "-qm", "base")
            if head_hip_text is not None:
                hip.write_text(head_hip_text)
                git("add", ".")
                git("commit", "-qm", "head")
            md = Path(tmp) / "summary.md"
            argv = ["isa-gate", "--base-ref", base_ref, "--radiance-dir", str(repo),
                    "--suite-dir", str(repo), "--clangxx", "/none/clang++",
                    "--rocm-include", str(repo), "--out-dir", str(out), "--summary-md", str(md),
                    str(hip)]
            err = io.StringIO()
            with patch.object(rpr, "_compile_hip_to_gfx1201_asm", fake_compile), \
                    patch.object(rpr, "_run_radisa_check", fake_radisa), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = rpr.main(argv)
            return rc, json.loads((out / "radisa_pr_report.json").read_text()), md.read_text(), err.getvalue()

    def test_base_ref_never_waives_compile_failure_on_both_refs(self):
        def bad_compile(hip_path, out_asm, **_kw):
            return False, "fatal error: missing hip_runtime.h", ["clang++", str(hip_path)]
        def unused_radisa(**_kw):
            raise AssertionError("radisa should not run when compile failed")
        rc, rep, md, _ = self._run_base_ref_repo("// base\n", "// head\n", bad_compile, unused_radisa)
        self.assertEqual(rc, 1)
        self.assertEqual(rep["status"], "FAIL")
        self.assertEqual(rep["units_compiled"], 0)
        self.assertEqual(rep["kernels_checked"], 0)
        self.assertEqual(rep["pre_existing_failures"], [])
        self.assertTrue(any("compilation failed" in m for m in rep["failures"]))
        self.assertIn("0/1", md)

    def test_base_ref_never_waives_radisa_parse_error_on_both_refs(self):
        def ok_compile(hip_path, out_asm, **_kw):
            out_asm.parent.mkdir(parents=True, exist_ok=True)
            out_asm.write_text(self.kernel_s)
            return True, "", ["clang++", "-S", "--cuda-device-only", "-o", str(out_asm), str(hip_path)]
        def broken_radisa(asm_path, **_kw):
            return 2, {"schema": "radisa-check-v1", "status": "FAIL",
                       "findings": [{"rule": "RADISA_PARSE", "severity": "error", "message": "crash"}],
                       "kernels": []}, "crash"
        rc, rep, _, _ = self._run_base_ref_repo("// base\n", "// head\n", ok_compile, broken_radisa)
        self.assertEqual(rc, 1)
        self.assertEqual(rep["status"], "FAIL")
        self.assertEqual(rep["pre_existing_failures"], [])
        self.assertTrue(any("RADISA_PARSE" in m for m in rep["failures"]))

    def test_base_ref_blocks_worsened_spill_and_waives_equal_spill(self):
        def ok_compile(hip_path, out_asm, **_kw):
            out_asm.parent.mkdir(parents=True, exist_ok=True)
            is_head = "HEAD_MARK" in Path(hip_path).read_text()
            out_asm.write_text(self.kernel_s + ("\n; HEAD_MARK\n" if is_head else "\n; BASE_MARK\n"))
            return True, "", ["clang++", "-S", "--cuda-device-only", "-o", str(out_asm), str(hip_path)]
        # Worsened spill: base 4B/1 -> head 256B/64 must FAIL.
        def worse_radisa(asm_path, **_kw):
            is_head = "HEAD_MARK" in Path(asm_path).read_text()
            meta = dict(FULL_META, **{".private_segment_fixed_size": 256 if is_head else 4,
                                      ".vgpr_spill_count": 64 if is_head else 1})
            return 0, report(kernel_rep(meta)), ""
        rc, rep, _, _ = self._run_base_ref_repo("// BASE_MARK\n", "// HEAD_MARK\n", ok_compile, worse_radisa)
        self.assertEqual(rc, 1)
        self.assertEqual(rep["status"], "FAIL")
        self.assertEqual(rep["pre_existing_failures"], [])
        # Equal spill: base 4B/1 -> head 4B/1 is waived as pre-existing.
        def equal_radisa(asm_path, **_kw):
            meta = dict(FULL_META, **{".private_segment_fixed_size": 4, ".vgpr_spill_count": 1})
            return 0, report(kernel_rep(meta)), ""
        rc2, rep2, _, _ = self._run_base_ref_repo("// BASE_MARK\n", "// HEAD_MARK\n", ok_compile, equal_radisa)
        self.assertEqual(rc2, 0, rep2["failures"])
        self.assertEqual(len(rep2["pre_existing_failures"]), 1)

    def test_base_ref_same_commit_as_head_refuses_self_waiver(self):
        def ok_compile(hip_path, out_asm, **_kw):
            out_asm.parent.mkdir(parents=True, exist_ok=True)
            out_asm.write_text(self.kernel_s)
            return True, "", ["clang++", "-S", "--cuda-device-only", "-o", str(out_asm), str(hip_path)]
        def spill_radisa(asm_path, **_kw):
            meta = dict(FULL_META, **{".private_segment_fixed_size": 16, ".vgpr_spill_count": 2})
            return 0, report(kernel_rep(meta)), ""
        rc, rep, _, err = self._run_base_ref_repo("// same\n", None, ok_compile, spill_radisa, base_ref="HEAD")
        self.assertEqual(rc, 1)
        self.assertEqual(rep["status"], "FAIL")
        self.assertIn("refusing self-waiver", err)

    def test_base_ref_never_waives_missing_spill_metadata(self):
        stripped_s = "\n".join(
            ln for ln in self.kernel_s.splitlines() if ".vgpr_spill_count" not in ln
        ) + "\n"
        def ok_compile(hip_path, out_asm, **_kw):
            out_asm.parent.mkdir(parents=True, exist_ok=True)
            out_asm.write_text(stripped_s)
            return True, "", ["clang++", "-S", "--cuda-device-only", "-o", str(out_asm), str(hip_path)]
        def missing_meta_radisa(asm_path, **_kw):
            meta = dict(FULL_META)
            del meta[".vgpr_spill_count"]
            return 0, report(kernel_rep(meta)), ""
        rc, rep, _, _ = self._run_base_ref_repo("// base\n", "// head\n", ok_compile, missing_meta_radisa)
        self.assertEqual(rc, 1)
        self.assertEqual(rep["status"], "FAIL")
        self.assertEqual(rep["pre_existing_failures"], [])
        self.assertTrue(any(".vgpr_spill_count" in m for m in rep["failures"]))

    def test_same_stem_units_in_different_dirs_do_not_collide_on_asm_path(self):
        seen_asm = []
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src", Path(tmp) / "out"
            for rel in ("a/foo.hip", "b/foo.hip"):
                p = src / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(f"// {rel}\n")
            def fake_compile(hip_path, out_asm, **_kw):
                seen_asm.append(out_asm.name)
                out_asm.parent.mkdir(parents=True, exist_ok=True)
                out_asm.write_text(self.kernel_s)
                return True, "", ["clang++", "-S", "--cuda-device-only", "-o", str(out_asm), str(hip_path)]
            def fake_radisa(asm_path, **_kw):
                return 0, report(kernel_rep()), ""
            with patch.object(rpr, "_compile_hip_to_gfx1201_asm", fake_compile), \
                    patch.object(rpr, "_run_radisa_check", fake_radisa), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = rpr.main(["isa-gate", "--radiance-dir", str(src), "--suite-dir", str(src),
                               "--clangxx", "/none/clang++", "--rocm-include", str(src),
                               "--out-dir", str(out), str(src / "a/foo.hip"), str(src / "b/foo.hip")])
            self.assertEqual(rc, 0)
            self.assertEqual(len(set(seen_asm)), 2, seen_asm)


if __name__ == "__main__":
    unittest.main()
