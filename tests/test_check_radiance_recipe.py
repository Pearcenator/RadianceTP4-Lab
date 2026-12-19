#!/usr/bin/env python3
"""Host unit tests for scripts/check_radiance_recipe.py (stdlib only, no build/GPU)."""
import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_radiance_recipe.py"
spec = importlib.util.spec_from_file_location("check_radiance_recipe", SCRIPT)
lint = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = lint
spec.loader.exec_module(lint)


CLEAN_RECIPE = """\
# ERNIE example
*attn_kv_a_rope.weight             cast dtype=bf16

blk.*.attn_q_a.weight               gptq  codes=i8 group=256 scale=u8 block2=1x* transform=fwht128 clamp=sym  # trailing comment
blk.*.ffn_down_exps.*.weight        gptq  codes=u4 tcq=16 tcq_rows=1024 block=1x*
"""


def codes(findings):
    return [f.code for f in findings]


class CleanRecipes(unittest.TestCase):
    def test_clean_recipe_has_no_findings(self):
        self.assertEqual(lint.check_recipe(CLEAN_RECIPE), [])

    def test_clean_recipe_passes_tp4_check_when_groups_divide(self):
        findings = lint.check_recipe(CLEAN_RECIPE, [("*attn_q_a*", 1024)])
        self.assertEqual(findings, [])

    def test_line_numbers_count_comments_and_blank_lines(self):
        text = "# comment\n\nblk.{1,2}.weight cast dtype=bf16\n"
        findings = lint.check_recipe(text)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].line, 3)

    def test_hash_strips_rest_of_line_and_tabs_separate_words(self):
        text = "blk.1.weight\tgptq\tcodes=i8\tgroup=128 # group=64 {not a pattern}\n"
        self.assertEqual(lint.check_recipe(text), [])


class GlobSemantics(unittest.TestCase):
    """recipe_glob must match core/format/recipe.cpp: only `*` and `?` are wildcards."""

    def test_star_and_question_mark(self):
        self.assertTrue(lint.recipe_glob("*gdp_out*", "blk.3.gdp_out.weight"))
        self.assertTrue(lint.recipe_glob("blk.?.gdp_out.weight", "blk.3.gdp_out.weight"))
        self.assertFalse(lint.recipe_glob("blk.?.gdp_out.weight", "blk.33.gdp_out.weight"))
        self.assertTrue(lint.recipe_glob("blk.*", "blk.a.b.c"))
        self.assertTrue(lint.recipe_glob("a*b*c", "aXbYbZc"))
        self.assertFalse(lint.recipe_glob("a*b*c", "aXbYbZ"))
        self.assertTrue(lint.recipe_glob("exact.weight", "exact.weight"))
        self.assertFalse(lint.recipe_glob("exact.weight", "exact.weight2"))

    def test_braces_are_literal_not_expanded(self):
        self.assertFalse(lint.recipe_glob("blk.{83,85}.weight", "blk.83.weight"))
        self.assertTrue(lint.recipe_glob("blk.{83,85}.weight", "blk.{83,85}.weight"))

    def test_rank_prefix_is_stripped_for_tp4_matching(self):
        self.assertEqual(
            lint.strip_rank_prefix("rank:1-32:blk.*.gdp_out.weight"), "blk.*.gdp_out.weight"
        )
        self.assertEqual(lint.strip_rank_prefix("blk.*.gdp_out.weight"), "blk.*.gdp_out.weight")
        self.assertEqual(lint.strip_rank_prefix("rank:1-32"), "rank:1-32")


class BraceExpansion(unittest.TestCase):
    def test_brace_expansion_pattern_is_flagged(self):
        text = "blk.{83,85}.gdp_out.weight gptq codes=i8 group=256\n"
        findings = lint.check_recipe(text)
        self.assertEqual(codes(findings), ["brace-expansion"])
        self.assertEqual(findings[0].line, 1)
        self.assertIn("blk.{83,85}.gdp_out.weight", findings[0].message)
        self.assertIn("recipe_glob", findings[0].message)

    def test_single_brace_in_pattern_is_flagged(self):
        for pattern in ("blk.{83}.weight", "blk.83}.weight", "blk.{83.weight"):
            with self.subTest(pattern=pattern):
                findings = lint.check_recipe("%s gptq codes=i8\n" % pattern)
                self.assertEqual(codes(findings), ["brace-expansion"])

    def test_brace_in_option_or_comment_is_not_flagged(self):
        text = "blk.1.weight gptq codes=i8 calib=${CALIB} # blk.{1,2}.weight\n"
        self.assertEqual(lint.check_recipe(text), [])

    def test_rank_prefixed_pattern_keeps_full_pattern_in_diagnostics(self):
        text = "rank:1-32:blk.{83,85}.gdp_out.weight gptq codes=i8 group=128\n"
        findings = lint.check_recipe(text, [("blk.*.gdp_out.weight", 1536)])
        self.assertEqual(codes(findings), ["brace-expansion"])
        self.assertIn("rank:1-32:blk.{83,85}.gdp_out.weight", findings[0].message)

    def test_rank_prefixed_pattern_with_braces_still_matches_tp4_check(self):
        text = "rank:1-32:blk.{83,85}.gdp_out.weight gptq codes=i8 group=256\n"
        findings = lint.check_recipe(text, [("blk.*.gdp_out.weight", 1536)])
        self.assertEqual(codes(findings), ["brace-expansion", "tp4-group"])


class DuplicateOptions(unittest.TestCase):
    def test_duplicate_option_is_flagged(self):
        text = "blk.1.weight gptq codes=i8 group=128 group=256\n"
        findings = lint.check_recipe(text)
        self.assertEqual(codes(findings), ["duplicate-option"])
        self.assertIn("'group'", findings[0].message)

    def test_each_duplicated_key_reported_once_per_line(self):
        text = "blk.1.weight gptq codes=i8 codes=u4 codes=u4 group=128 group=256 block2=1x*\n"
        findings = lint.check_recipe(text)
        self.assertEqual(codes(findings), ["duplicate-option", "duplicate-option"])
        messages = " ".join(f.message for f in findings)
        self.assertIn("'codes'", messages)
        self.assertIn("'group'", messages)
        self.assertNotIn("'block2'", messages)

    def test_same_option_on_different_rule_lines_is_fine(self):
        text = (
            "blk.*.attn_q_a.weight gptq codes=i8 group=128\n"
            "blk.*.attn_q_b.weight gptq codes=i8 group=256\n"
        )
        self.assertEqual(lint.check_recipe(text), [])

    def test_token_without_equals_is_not_treated_as_an_option(self):
        self.assertEqual(lint.check_recipe("blk.1.weight gptq codes=i8 stray\n"), [])
        self.assertEqual(lint.check_recipe("blk.1.weight gptq stray stray\n"), [])
        self.assertEqual(lint.check_recipe("blk.1.weight gptq =i8 =i8\n"), [])


class Tp4GroupDivisibility(unittest.TestCase):
    def test_rank_prefix_is_stripped_before_tp4_glob_match(self):
        text = "rank:1-32:blk.*.gdp_out.weight gptq codes=i8 group=256\n"
        findings = lint.check_recipe(text, [("blk.*.gdp_out.weight", 1536)])
        self.assertEqual(codes(findings), ["tp4-group"])
        self.assertIn("group=256", findings[0].message)

    def test_rank_prefix_failure_passes_with_divisible_group(self):
        text = "rank:1-32:blk.*.gdp_out.weight gptq codes=i8 group=128\n"
        self.assertEqual(lint.check_recipe(text, [("blk.*.gdp_out.weight", 1536)]), [])

    def test_rank_prefixed_glob_in_check_flag_also_matches(self):
        text = "rank:1-32:blk.*.gdp_out.weight gptq codes=i8 group=256\n"
        findings = lint.check_recipe(
            text, [lint.parse_tp4_entry("rank:1-32:blk.*.gdp_out.weight:1536")]
        )
        self.assertEqual(codes(findings), ["tp4-group"])

    def test_duplicate_group_uses_last_value(self):
        text = "blk.*.gdp_out.weight gptq codes=i8 group=256 group=128\n"
        findings = lint.check_recipe(text, [("*gdp_out*", 1536)])
        # last group= is 128, which divides 384; the duplicate itself is still reported.
        self.assertEqual(codes(findings), ["duplicate-option"])
        self.assertNotIn("tp4-group", codes(findings))

    def test_duplicate_group_last_value_fails_when_indivisible(self):
        text = "blk.*.gdp_out.weight gptq codes=i8 group=128 group=256\n"
        findings = lint.check_recipe(text, [("*gdp_out*", 1536)])
        self.assertEqual(codes(findings), ["duplicate-option", "tp4-group"])
        tp4 = [f for f in findings if f.code == "tp4-group"][0]
        self.assertIn("group=256", tp4.message)

    def test_gdp_out_k1536_fails_group256(self):
        text = "blk.*.gdp_out.weight gptq codes=i8 group=256\n"
        findings = lint.check_recipe(text, [("*gdp_out*", 1536)])
        self.assertEqual(codes(findings), ["tp4-group"])
        self.assertIn("group=256", findings[0].message)
        self.assertIn("384", findings[0].message)

    def test_gdp_out_k1536_passes_group128(self):
        text = "blk.*.gdp_out.weight gptq codes=i8 group=128\n"
        self.assertEqual(lint.check_recipe(text, [("*gdp_out*", 1536)]), [])

    def test_tp4_messages_state_the_even_split_assumption(self):
        text = "blk.*.gdp_out.weight gptq codes=i8 group=256\n"
        group = lint.check_recipe(text, [("*gdp_out*", 1536)])
        self.assertIn("even", group[0].message)
        odd = lint.check_recipe(text, [("*gdp_out*", 1537)])
        self.assertIn("no even K // 4 slice", odd[0].message)

    def test_file_spelling_does_not_split_options_on_commas(self):
        # `--quant` (add_flag) splits on commas; a file rule (add_text) does not, so this is
        # one option named `codes`, not a duplicate `group`.
        rules = lint.parse_rules("blk.*.w gptq codes=i4,group=128 group=256\n")
        self.assertEqual(rules[0].options, [("codes", "i4,group=128"), ("group", "256")])
        self.assertEqual(lint.check_recipe("blk.*.w gptq codes=i4,group=128 group=256\n"), [])

    def test_k_not_multiple_of_four_is_flagged(self):
        text = "blk.*.gdp_out.weight gptq codes=i8 group=128\n"
        findings = lint.check_recipe(text, [("*gdp_out*", 1537)])
        self.assertEqual(codes(findings), ["tp4-k"])
        self.assertIn("1537", findings[0].message)

    def test_k_not_multiple_of_four_flagged_even_without_group(self):
        text = "blk.*.gdp_out.weight cast dtype=bf16\n"
        findings = lint.check_recipe(text, [("*gdp_out*", 1538)])
        self.assertEqual(codes(findings), ["tp4-k"])

    def test_rule_without_group_is_skipped_when_k_divides_by_four(self):
        text = "*.hc_attn.fn cast dtype=f32\n"
        self.assertEqual(lint.check_recipe(text, [("*", 1536)]), [])

    def test_non_matching_glob_is_skipped(self):
        text = "blk.*.gdp_out.weight gptq group=256\n"
        self.assertEqual(lint.check_recipe(text, [("*ffn_down*", 1536)]), [])

    def test_glob_question_mark_matches_one_character_only(self):
        text = (
            "blk.3.gdp_out.weight gptq group=192\n"
            "blk.33.gdp_out.weight gptq group=256\n"
        )
        findings = lint.check_recipe(text, [("blk.?.gdp_out.weight", 1024)])
        self.assertEqual(codes(findings), ["tp4-group"])
        self.assertEqual(findings[0].line, 1)
        self.assertIn("group=192", findings[0].message)

    def test_multiple_tp4_entries_are_all_checked(self):
        text = "blk.*.gdp_out.weight gptq group=128\n"
        findings = lint.check_recipe(
            text, [("*gdp_out*", 1536), ("blk.*.weight", 1536), ("blk.*.weight", 1024)]
        )
        # 1536 // 4 = 384: 384 % 128 == 0 (clean); 1024 // 4 = 256: 256 % 128 == 0 (clean)
        self.assertEqual(findings, [])
        findings = lint.check_recipe(text, [("*gdp_out*", 1536), ("blk.*.weight", 1152)])
        # 1152 // 4 = 288: 288 % 128 != 0
        self.assertEqual(codes(findings), ["tp4-group"])

    def test_group_from_environment_is_expanded(self):
        text = "blk.*.gdp_out.weight gptq group=$G\n"
        self.assertEqual(lint.check_recipe(text, [("*gdp_out*", 1536)], {"G": "128"}), [])
        self.assertEqual(
            codes(lint.check_recipe(text, [("*gdp_out*", 1536)], {"G": "256"})), ["tp4-group"]
        )
        braced = lint.check_recipe(
            "blk.*.gdp_out.weight gptq group=${G}\n", [("*gdp_out*", 1536)], {"G": "256"}
        )
        self.assertEqual(codes(braced), ["tp4-group"])

    def test_unset_or_invalid_group_environment_is_reported(self):
        unset = lint.check_recipe(
            "blk.*.gdp_out.weight gptq group=$G\n", [("*gdp_out*", 1536)], {}
        )
        self.assertEqual(codes(unset), ["tp4-group"])
        self.assertIn("$G is not set", unset[0].message)
        bad = lint.check_recipe(
            "blk.*.gdp_out.weight gptq group=$G\n", [("*gdp_out*", 1536)], {"G": "many"}
        )
        self.assertEqual(codes(bad), ["tp4-group"])
        self.assertIn("not a whole number", bad[0].message)

    def test_zero_or_negative_group_is_reported(self):
        for value in ("0", "-128"):
            with self.subTest(value=value):
                findings = lint.check_recipe(
                    "blk.*.gdp_out.weight gptq group=%s\n" % value, [("*gdp_out*", 1536)]
                )
                self.assertEqual(codes(findings), ["tp4-group"])


class CommandLine(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                status = lint.main(list(argv))
            except SystemExit as exc:
                status = exc.code
        return status, out.getvalue(), err.getvalue()

    def write_recipe(self, directory, text):
        path = Path(directory) / "sample.recipe"
        path.write_text(text, encoding="utf-8")
        return str(path)

    def test_clean_recipe_exits_zero_with_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_recipe(tmp, CLEAN_RECIPE)
            status, out, err = self.run_cli(path, "--check-tp4-k", "*attn_q_a*:1024")
        self.assertEqual((status, out, err), (0, "", ""))

    def test_findings_exit_one_with_path_and_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_recipe(
                tmp,
                "# heading\nblk.{83,85}.weight gptq codes=i8\nblk.1.weight gptq group=256\n",
            )
            status, out, err = self.run_cli(path, "--check-tp4-k", "*:1536")
        self.assertEqual(status, 1)
        lines = out.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("%s:2: brace-expansion:" % path))
        self.assertTrue(lines[1].startswith("%s:3: tp4-group:" % path))
        self.assertEqual(err, "")

    def test_multi_file_cli_lints_all_files_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = self.write_recipe(tmp, CLEAN_RECIPE)
            second = Path(tmp) / "second.recipe"
            second.write_text(
                "blk.{1,2}.weight gptq codes=i8\nblk.1.weight gptq group=128\nblk.1.weight gptq group=128 group=128\n",
                encoding="utf-8",
            )
            third = Path(tmp) / "third.recipe"
            third.write_text("blk.*.gdp_out.weight gptq group=256\n", encoding="utf-8")
            status, out, err = self.run_cli(
                str(second), first, str(third), "--check-tp4-k", "*gdp_out*:1536"
            )
        self.assertEqual(status, 1)
        self.assertEqual(err, "")
        lines = out.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("%s:1: brace-expansion:" % second))
        self.assertTrue(lines[1].startswith("%s:3: duplicate-option:" % second))
        self.assertTrue(lines[2].startswith("%s:1: tp4-group:" % third))

    def test_multi_file_cli_clean_exits_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = self.write_recipe(tmp, CLEAN_RECIPE)
            second = Path(tmp) / "second.recipe"
            second.write_text(CLEAN_RECIPE, encoding="utf-8")
            status, out, err = self.run_cli(first, str(second))
        self.assertEqual((status, out, err), (0, "", ""))

    def test_multi_file_cli_unreadable_file_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirty = Path(tmp) / "dirty.recipe"
            dirty.write_text("blk.1.weight gptq group=128 group=128\n", encoding="utf-8")
            missing = str(Path(tmp) / "missing.recipe")
            status, out, err = self.run_cli(str(dirty), missing)
        self.assertEqual(status, 2)
        self.assertIn("cannot read recipe", err)
        self.assertIn("%s:1: duplicate-option:" % dirty, out)

    def test_missing_file_exits_two(self):
        status, out, err = self.run_cli("/nonexistent/recipe.recipe")
        self.assertEqual(status, 2)
        self.assertEqual(out, "")
        self.assertIn("cannot read recipe", err)

    def test_bad_check_tp4_k_arguments_exit_two(self):
        for bad in ("*gdp_out*", "*gdp_out*:many", ":1536", "*gdp_out*:0"):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as tmp:
                path = self.write_recipe(tmp, CLEAN_RECIPE)
                status, _out, err = self.run_cli(path, "--check-tp4-k", bad)
                self.assertEqual(status, 2)
                self.assertIn("--check-tp4-k", err)

    def test_script_runs_as_a_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean = Path(tmp) / "clean.recipe"
            clean.write_text(CLEAN_RECIPE, encoding="utf-8")
            dirty = Path(tmp) / "dirty.recipe"
            dirty.write_text("blk.*.gdp_out.weight gptq group=256\n", encoding="utf-8")

            ok = subprocess.run(
                [sys.executable, str(SCRIPT), str(clean)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(ok.stdout, "")

            bad = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    str(dirty),
                    "--check-tp4-k",
                    "*gdp_out*:1536",
                    "--check-tp4-k",
                    "*ffn_down*:512",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad.returncode, 1, bad.stderr)
            self.assertIn("tp4-group", bad.stdout)
            self.assertIn("group=256", bad.stdout)


if __name__ == "__main__":
    unittest.main()
