#!/usr/bin/env python3
"""Host unit tests for scripts/check_radiance_yaml.py (no server or GPU)."""

import importlib.util
import io
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_radiance_yaml.py"
_spec = importlib.util.spec_from_file_location("check_radiance_yaml", SCRIPT)
yaml_lint = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = yaml_lint
_spec.loader.exec_module(yaml_lint)

CLEAN_CONFIG = textwrap.dedent(
    """\
    # Radiance production config, kept clean
    server:
      host: 0.0.0.0
      port: 11437
    memory:
      gpu-headroom-mib: 96
    models:
      qwen3.8-flash-next:
        model: /models/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad
        tp: 4
        max-num-seqs: 32
        prefix-cache-mib: 77824  # operator: +12 GiB for idle chats
        draft-window: fixed
        draft-coupling: on
        draft-suffix: 'off'
        draft-depth-load: "on"
        draft-verify: traversal
      qwen4-35b-a3b:
        tp: 4
        draft-coupling: off
        prefix-cache-ttl: 0
    """
)


def find(codes, text):
    return [f for f in yaml_lint.lint_text(text, "conf.yaml") if f.code in codes]


class CleanConfigs(unittest.TestCase):
    def test_reference_config_is_clean(self):
        self.assertEqual(yaml_lint.lint_text(CLEAN_CONFIG, "conf.yaml"), [])

    def test_unquoted_and_quoted_on_off_are_both_clean(self):
        # Radiance passes the scalar text through, so `on` needs no quotes (the shipped
        # deploy/compose/*.radiance.yaml files write it bare).
        text = textwrap.dedent(
            """\
            models:
              m:
                draft-coupling: on
                draft-depth-load: "on"
                draft-depth-load-late: off
                draft-suffix: 'off'
                draft-verify: yes
                draft-hybrid: no
            """
        )
        self.assertEqual(yaml_lint.lint_text(text, "conf.yaml"), [])

    def test_same_key_in_sibling_model_blocks_is_clean(self):
        text = textwrap.dedent(
            """\
            models:
              a:
                tp: 4
                draft-coupling: on
              b:
                tp: 4
                draft-coupling: off
            """
        )
        self.assertEqual(yaml_lint.lint_text(text, "conf.yaml"), [])

    def test_sequence_items_reuse_keys_without_duplicate_findings(self):
        text = textwrap.dedent(
            """\
            models:
              - name: a
                tp: 4
              - name: b
                tp: 4
            """
        )
        self.assertEqual(yaml_lint.lint_text(text, "conf.yaml"), [])

    def test_comment_text_is_ignored(self):
        text = textwrap.dedent(
            """\
            models:
              m:
                # draft-coupling: on
                draft-window: fixed  # draft-coupling: off
            """
        )
        self.assertEqual(yaml_lint.lint_text(text, "conf.yaml"), [])

    def test_block_scalar_body_is_ignored(self):
        text = textwrap.dedent(
            """\
            models:
              m:
                system-prompt: |
                  draft-coupling: on
                  tp: 1
                  tp: 2
                draft-coupling: on
            """
        )
        self.assertEqual(yaml_lint.lint_text(text, "conf.yaml"), [])


class BadOnOffValues(unittest.TestCase):
    KEYS = (
        "draft-coupling",
        "draft-depth-load",
        "draft-depth-load-late",
        "draft-suffix",
    )

    def test_each_key_flags_words_the_flag_parser_refuses(self):
        for key in self.KEYS:
            for word in ("yes", "no", "true", "false", "On", "OFF", "maximal", "1"):
                with self.subTest(key=key, word=word):
                    text = f"models:\n  m:\n    {key}: {word}\n"
                    hits = find({"bad-on-off"}, text)
                    self.assertEqual(len(hits), 1, hits)
                    self.assertEqual(hits[0].line, 3)
                    self.assertEqual(hits[0].severity, "error")
                    self.assertIn(key, hits[0].message)
                    self.assertIn(word, hits[0].message)

    def test_quoting_does_not_change_the_verdict(self):
        for quote in ('"', "'"):
            for word in ("true", "yes"):
                with self.subTest(quote=quote, word=word):
                    text = f"models:\n  m:\n    draft-suffix: {quote}{word}{quote}\n"
                    self.assertEqual(len(find({"bad-on-off"}, text)), 1)
            for word in ("on", "off"):
                with self.subTest(quote=quote, word=word):
                    text = f"models:\n  m:\n    draft-suffix: {quote}{word}{quote}\n"
                    self.assertEqual(find({"bad-on-off"}, text), [])

    def test_valid_words_are_clean_for_every_key(self):
        for key in self.KEYS:
            for word in ("on", "off"):
                with self.subTest(key=key, word=word):
                    text = f"models:\n  m:\n    {key}: {word}  # comment\n"
                    self.assertEqual(yaml_lint.lint_text(text, "conf.yaml"), [])

    def test_extra_onoff_key_via_argument(self):
        text = "models:\n  m:\n    draft-verify: yes\n"
        self.assertEqual(yaml_lint.lint_text(text, "conf.yaml"), [])
        hits = yaml_lint.lint_text(text, "conf.yaml", onoff_keys=("draft-verify",))
        self.assertEqual([f.code for f in hits], ["bad-on-off"])

    def test_values_whose_text_is_unknown_are_not_judged(self):
        for value in ("*anchor", "&a on", "!!str yes", "[on]", "{a: 1}", "|", ">-"):
            with self.subTest(value=value):
                text = f"models:\n  m:\n    draft-coupling: {value}\n"
                self.assertEqual(find({"bad-on-off"}, text), [])


class DuplicateKeys(unittest.TestCase):
    def test_duplicate_sibling_in_model_block_is_flagged(self):
        text = textwrap.dedent(
            """\
            models:
              m:
                tp: 4
                draft-window: fixed
                tp: 4
            """
        )
        hits = find({"duplicate-key"}, text)
        self.assertEqual(len(hits), 1, hits)
        self.assertEqual(hits[0].line, 5)
        self.assertEqual(hits[0].severity, "error")
        self.assertIn("tp", hits[0].message)
        self.assertIn("line 3", hits[0].message)
        self.assertIn("models.m", hits[0].message)

    def test_duplicate_at_root_and_nested_level(self):
        text = textwrap.dedent(
            """\
            server:
              port: 11437
              port: 11438
            server:
              host: 0.0.0.0
            """
        )
        hits = find({"duplicate-key"}, text)
        self.assertEqual([h.line for h in hits], [3, 4], hits)
        self.assertIn("<root>", hits[1].message)

    def test_same_key_in_different_blocks_is_not_duplicate(self):
        text = textwrap.dedent(
            """\
            models:
              a:
                tp: 4
              b:
                tp: 4
                nested:
                  tp: 4
            """
        )
        self.assertEqual(find({"duplicate-key"}, text), [])

    def test_duplicate_with_differing_indent_is_not_same_block(self):
        text = textwrap.dedent(
            """\
            models:
              a:
                tp: 4
                nested:
                  tp: 4
                  tp: 8
            """
        )
        hits = find({"duplicate-key"}, text)
        self.assertEqual([h.line for h in hits], [6], hits)


class DraftMaxLanesWarning(unittest.TestCase):
    def test_draft_max_lanes_with_draft_coupling_warns(self):
        text = textwrap.dedent(
            """\
            models:
              qwen4-35b-a3b:
                tp: 4
                draft-coupling: on
                draft-max-lanes: 4
            """
        )
        hits = find({"draft-max-lanes"}, text)
        self.assertEqual(len(hits), 1, hits)
        self.assertEqual(hits[0].severity, "warning")
        self.assertEqual(hits[0].line, 5)
        self.assertIn("qwen4-35b-a3b", hits[0].message)
        self.assertIn("block drafter", hits[0].message)
        self.assertIn("serial MTP", hits[0].message)

    def test_draft_max_lanes_before_draft_coupling_warns_at_second_key(self):
        text = textwrap.dedent(
            """\
            models:
              m:
                draft-max-lanes: 4
                draft-coupling: on
            """
        )
        hits = find({"draft-max-lanes"}, text)
        self.assertEqual(len(hits), 1, hits)
        self.assertEqual(hits[0].line, 4)

    def test_warning_fires_once_per_block(self):
        text = textwrap.dedent(
            """\
            models:
              m:
                draft-coupling: on
                draft-max-lanes: 4
                draft-max-lanes: 6
            """
        )
        self.assertEqual(len(find({"draft-max-lanes"}, text)), 1)
        self.assertEqual(len(find({"duplicate-key"}, text)), 1)

    def test_draft_max_lanes_in_other_model_block_is_clean(self):
        text = textwrap.dedent(
            """\
            models:
              mtp-model:
                draft-coupling: on
              block-model:
                draft-max-lanes: 4
            """
        )
        self.assertEqual(find({"draft-max-lanes"}, text), [])

    def test_draft_max_lanes_alone_and_draft_coupling_alone_are_clean(self):
        for text in (
            "models:\n  m:\n    draft-max-lanes: 4\n",
            "models:\n  m:\n    draft-coupling: \"on\"\n",
        ):
            with self.subTest(text=text):
                self.assertEqual(yaml_lint.lint_text(text, "conf.yaml"), [])

    def test_warning_alone_is_a_finding_but_not_an_error(self):
        text = "models:\n  m:\n    draft-coupling: on\n    draft-max-lanes: 4\n"
        findings = yaml_lint.lint_text(text, "conf.yaml")
        self.assertEqual([f.severity for f in findings], ["warning"])

    def test_zero_draft_max_lanes_does_not_warn(self):
        text = textwrap.dedent(
            """\
            models:
              m:
                draft-coupling: on
                draft-max-lanes: 0
            """
        )
        self.assertEqual(find({"draft-max-lanes"}, text), [])

    def test_draft_coupling_other_than_on_does_not_warn(self):
        for value in ("off", '"off"', "yes", "true", "maximal"):
            with self.subTest(value=value):
                text = (
                    "models:\n  m:\n"
                    f"    draft-coupling: {value}\n"
                    "    draft-max-lanes: 4\n"
                )
                self.assertEqual(find({"draft-max-lanes"}, text), [])

    def test_enabled_draft_coupling_and_positive_lanes_still_warns(self):
        text = textwrap.dedent(
            """\
            models:
              m:
                draft-coupling: on
                draft-max-lanes: 4
            """
        )
        hits = find({"draft-max-lanes"}, text)
        self.assertEqual(len(hits), 1, hits)
        self.assertEqual(hits[0].line, 4)
        self.assertIn("draft-max-lanes: 4", hits[0].message)

    def test_negative_or_non_integer_draft_max_lanes_does_not_warn(self):
        for value in ("-1", "0", "four", "4.0"):
            with self.subTest(value=value):
                text = (
                    "models:\n  m:\n    draft-coupling: \"on\"\n"
                    f"    draft-max-lanes: {value}\n"
                )
                self.assertEqual(find({"draft-max-lanes"}, text), [])

    def test_quoted_values_are_read_for_the_warning(self):
        text = "models:\n  m:\n    draft-coupling: 'on'\n    draft-max-lanes: '6'\n"
        self.assertEqual(len(find({"draft-max-lanes"}, text)), 1)


class CommandLine(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True,
            text=True,
        )

    def write(self, directory, name, content):
        path = Path(directory) / name
        path.write_text(content, encoding="utf-8")
        return str(path)

    def test_clean_file_exits_zero_with_no_findings(self):
        with tempfile.TemporaryDirectory() as tmp:
            conf = self.write(tmp, "clean.yaml", CLEAN_CONFIG)
            proc = self.run_cli(conf)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "")

    def test_error_finding_exits_one_and_prints_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            conf = self.write(tmp, "bad.yaml", "models:\n  m:\n    draft-coupling: yes\n")
            proc = self.run_cli(conf)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn(f"{conf}:3: error:", proc.stdout)
        self.assertIn("takes on or off, not 'yes'", proc.stdout)

    def test_warning_only_file_prints_and_exits_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            conf = self.write(
                tmp,
                "warn.yaml",
                "models:\n  m:\n    draft-coupling: \"on\"\n    draft-max-lanes: 4\n",
            )
            proc = self.run_cli(conf)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(":4: warning:", proc.stdout)

    def test_multiple_files_report_union_and_exit_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean = self.write(tmp, "clean.yaml", CLEAN_CONFIG)
            dup = self.write(tmp, "dup.yaml", "models:\n  m:\n    tp: 4\n    tp: 4\n")
            proc = self.run_cli(clean, dup)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn(f"{dup}:4: error:", proc.stdout)
        self.assertNotIn(clean, proc.stdout)

    def test_missing_file_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "nope.yaml")
            proc = self.run_cli(missing)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("cannot read file", proc.stderr)

    def test_no_paths_is_a_usage_error(self):
        proc = self.run_cli()
        self.assertEqual(proc.returncode, 2)

    def test_onoff_key_option_flags_extra_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            conf = self.write(tmp, "extra.yaml", "models:\n  m:\n    draft-verify: token\n")
            clean_run = self.run_cli(conf)
            flagged = self.run_cli("--onoff-key", "draft-verify", conf)
        self.assertEqual(clean_run.returncode, 0, clean_run.stdout)
        self.assertEqual(flagged.returncode, 1, flagged.stdout)
        self.assertIn("draft-verify", flagged.stdout)

    def test_main_returns_one_in_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            conf = self.write(tmp, "bad.yaml", "models:\n  m:\n    draft-suffix: no\n")
            out = io.StringIO()
            with redirect_stdout(out):
                code = yaml_lint.main([conf])
        self.assertEqual(code, 1)
        self.assertIn("draft-suffix", out.getvalue())


if __name__ == "__main__":
    unittest.main()
