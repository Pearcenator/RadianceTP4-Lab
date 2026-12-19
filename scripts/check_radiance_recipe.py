#!/usr/bin/env python3
"""Lint a Radiance `.recipe` file for a few mistakes that only show up at conversion time.

Optional, offline, stdlib only. It mirrors the FILE spelling read by `Recipe::add_text` in
`core/format/recipe.cpp` (v2.11.0) and reports only the findings below. No findings does not
mean the recipe loads: the converter is the authority.

* brace-expansion: `recipe_glob()` matches names with `*` and `?` only. A shell-style pattern
  such as `blk.{83,85}.gdp_out.weight` is accepted by the parser as a literal pattern and then
  matches no tensor name that has no braces in it.
* duplicate-option: `add_option()` refuses the same `key=value` key twice on one rule line
  (recipe.cpp:74-78, "option 'k' given twice").
* tp4-k / tp4-group, only with `--check-tp4-k GLOB:K`. This is an assertion you supply, not a
  rule of the recipe parser (recipe.cpp knows nothing about tensor parallelism): "tensors
  matching GLOB have input width K and are cut evenly in four along K". Under that assumption
  a rule's `group=<G>` must divide `K // 4` and K must be a multiple of 4. Radiance v2.11.0
  plugins do not all cut evenly: arch/common/rad_arch.h:1254-1265 splits whole 128-column scale
  groups with the remainder going to the first ranks, and arch/deepseek41/deepseek41.cpp:899-912
  cuts the shared expert in 256-column blocks (768/512/512/512 at four ranks). Use the flag only
  for tensors you know are split evenly. The match is made against the rule's pattern TEXT (a
  catch-all `*` rule is not matched by a narrower GLOB), and a leading `rank:<spec>:` selector
  is stripped first; the brace check and diagnostics keep the whole pattern. Rules without a
  `group=` are skipped for the divisibility test. If a rule repeats `group=`, the last value is
  checked (the converter would refuse the repeat; it is still reported).

Not covered, although the converter refuses them: a rule line with fewer than two words
(recipe.cpp:205-208), a word that is not `key=value` (recipe.cpp:67-71; ignored here when
collecting options), an unset `$NAME` in any option other than a checked `group=`
(recipe.cpp:43-64), a malformed `rank:` pattern (recipe.cpp:90-125), an unknown quantiser or
option, and the command-line spelling `PATTERN=QUANT:k=v,k=v` read by `Recipe::add_flag`
(recipe.cpp:226-260), where options are comma-separated. In a file the options are whitespace
separated, so `codes=i4,group=128` is one option named `codes`.

Exit status: 0 when no recipe has a finding, 1 when there is any finding, 2 when any file
cannot be read or the command line is malformed. Findings are printed one per line as
`PATH:LINE: CODE: MESSAGE`.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

ASCII_WS = " \t\n\r\v\f"


def recipe_glob(pattern: str, name: str) -> bool:
    """Port of `recipe_glob` from core/format/recipe.cpp (`*` and `?` only)."""
    star: Optional[int] = None
    retry = 0
    p = 0
    n = 0
    while n < len(name):
        if p < len(pattern) and pattern[p] == "*":
            star = p
            p += 1
            retry = n
            continue
        if p < len(pattern) and (pattern[p] == "?" or pattern[p] == name[n]):
            p += 1
            n += 1
            continue
        if star is None:
            return False
        p = star + 1
        retry += 1
        n = retry
    while p < len(pattern) and pattern[p] == "*":
        p += 1
    return p == len(pattern)


def strip_rank_prefix(pattern: str) -> str:
    """Drop a leading `rank:<spec>:` selector, leaving the tensor pattern."""
    if not pattern.startswith("rank:"):
        return pattern
    first = pattern.find(":")
    second = pattern.find(":", first + 1)
    if second == -1:
        return pattern
    return pattern[second + 1 :]


def _split_words(line: str) -> List[str]:
    """Split a recipe file line into words like `Recipe::add_text` does (recipe.cpp:193-202)."""
    line = line.split("#", 1)[0]
    words: List[str] = []
    i = 0
    while i < len(line):
        while i < len(line) and line[i] in ASCII_WS:
            i += 1
        start = i
        while i < len(line) and line[i] not in ASCII_WS:
            i += 1
        if i > start:
            words.append(line[start:i])
    return words


def _expand_env(text: str, environ: Dict[str, str]) -> Tuple[Optional[str], Optional[str]]:
    """Expand `$NAME` / `${NAME}` like recipe.cpp's `expand`; error text when it cannot."""
    out: List[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch != "$":
            out.append(ch)
            i += 1
            continue
        b = i + 1
        if b < len(text) and text[b] == "{":
            end = text.find("}", b + 1)
            if end == -1:
                return None, "an unclosed ${ in '%s'" % text
            name = text[b + 1 : end]
            i = end + 1
        else:
            end = b
            while end < len(text) and ((text[end].isascii() and text[end].isalnum()) or text[end] == "_"):
                end += 1
            name = text[b:end]
            i = end
        if not name:
            return None, "a bare $ in '%s'" % text
        if name not in environ:
            return None, "$%s is not set" % name
        out.append(environ[name])
    return "".join(out), None


@dataclass
class Rule:
    line: int
    pattern: str
    quantiser: str
    options: List[Tuple[str, str]] = field(default_factory=list)


@dataclass
class Finding:
    line: int
    code: str
    message: str

    def format(self, path: str) -> str:
        return "%s:%d: %s: %s" % (path, self.line, self.code, self.message)


def parse_rules(text: str) -> List[Rule]:
    """Parse file rules like `Recipe::add_text`, keeping 1-based line numbers.

    Unlike add_text, a one-word line and a non-`key=value` word are skipped, not refused.
    """
    rules: List[Rule] = []
    for number, line in enumerate(text.split("\n"), start=1):
        words = _split_words(line)
        if len(words) < 2:
            continue
        options: List[Tuple[str, str]] = []
        for token in words[2:]:
            key, sep, value = token.partition("=")
            if sep and key:
                options.append((key, value))
        rules.append(Rule(number, words[0], words[1], options))
    return rules


def check_recipe(
    text: str,
    tp4_entries: Sequence[Tuple[str, int]] = (),
    environ: Optional[Dict[str, str]] = None,
) -> List[Finding]:
    """Return every finding for the recipe text; empty means clean."""
    env = os.environ if environ is None else environ
    findings: List[Finding] = []
    for rule in parse_rules(text):
        if "{" in rule.pattern or "}" in rule.pattern:
            findings.append(
                Finding(
                    rule.line,
                    "brace-expansion",
                    "pattern '%s' uses shell brace expansion; Radiance recipe_glob only "
                    "supports '*' and '?', so the braces match literally" % rule.pattern,
                )
            )

        seen = set()
        reported = set()
        for key, _value in rule.options:
            if key in seen and key not in reported:
                findings.append(
                    Finding(
                        rule.line,
                        "duplicate-option",
                        "option '%s' is given twice on one rule line" % key,
                    )
                )
                reported.add(key)
            seen.add(key)

        group_value = None
        for key, value in rule.options:
            if key == "group":
                group_value = value
        match_pattern = strip_rank_prefix(rule.pattern)
        for glob, k in tp4_entries:
            if not recipe_glob(glob, match_pattern):
                continue
            if k % 4 != 0:
                findings.append(
                    Finding(
                        rule.line,
                        "tp4-k",
                        "--check-tp4-k %s:%d: K=%d is not a multiple of 4, so there is no even "
                        "K // 4 slice to check (plugins that split unevenly cut whole blocks)"
                        % (glob, k, k),
                    )
                )
                continue
            if group_value is None:
                continue
            expanded, error = _expand_env(group_value, env)
            if expanded is None:
                findings.append(
                    Finding(
                        rule.line,
                        "tp4-group",
                        "group=%s cannot be checked against %s:%d: %s"
                        % (group_value, glob, k, error),
                    )
                )
                continue
            try:
                group = int(expanded, 10)
            except ValueError:
                findings.append(
                    Finding(
                        rule.line,
                        "tp4-group",
                        "group=%s is not a whole number" % group_value,
                    )
                )
                continue
            per_rank = k // 4
            if group <= 0 or per_rank % group != 0:
                findings.append(
                    Finding(
                        rule.line,
                        "tp4-group",
                        "group=%s does not divide %d // 4 = %d (--check-tp4-k %s:%d); an even "
                        "four-way K slice would cut a scale group"
                        % (group_value, k, per_rank, glob, k),
                    )
                )
    return findings


def parse_tp4_entry(text: str) -> Tuple[str, int]:
    """Parse a `--check-tp4-k <glob>:<K>` argument."""
    glob, sep, k_text = text.rpartition(":")
    if not sep or not glob:
        raise argparse.ArgumentTypeError("expected <glob>:<K>, got '%s'" % text)
    try:
        k = int(k_text, 10)
    except ValueError:
        raise argparse.ArgumentTypeError("K in '%s' is not a whole number" % text)
    if k <= 0:
        raise argparse.ArgumentTypeError("K in '%s' must be positive" % text)
    return (strip_rank_prefix(glob), k)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Lint Radiance .recipe files: unsupported brace expansion in patterns, "
            "duplicate key=value options on a rule line, and (opt-in) group= divisibility "
            "under an even four-way K split."
        )
    )
    parser.add_argument(
        "recipes", nargs="+", metavar="RECIPE", help="path to a Radiance .recipe file"
    )
    parser.add_argument(
        "--check-tp4-k",
        metavar="GLOB:K",
        action="append",
        default=[],
        type=parse_tp4_entry,
        help=(
            "assert that tensors matching GLOB ('*' and '?' only, matched against the rule's "
            "pattern text) have width K and are split evenly in four along K, then check that "
            "group=<G> divides K // 4 (and K is a multiple of 4); not a rule of the recipe "
            "parser; repeatable"
        ),
    )
    args = parser.parse_args(argv)
    read_error = False
    all_findings: List[Tuple[str, Finding]] = []
    for recipe in args.recipes:
        try:
            with open(recipe, "r", encoding="utf-8") as handle:
                text = handle.read()
        except OSError as error:
            print("%s: cannot read recipe: %s" % (recipe, error), file=sys.stderr)
            read_error = True
            continue
        for finding in check_recipe(text, args.check_tp4_k):
            all_findings.append((recipe, finding))
    for recipe, finding in all_findings:
        print(finding.format(recipe))
    if read_error:
        return 2
    return 1 if all_findings else 0


if __name__ == "__main__":
    sys.exit(main())
