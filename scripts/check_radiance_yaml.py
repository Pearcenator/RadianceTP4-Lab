#!/usr/bin/env python3
"""Lint Radiance fleet YAML configs for on/off values, duplicate keys and a draft-max-lanes caveat.

Optional, offline, stdlib only. Not a YAML parser and not a substitute for the loader
(`core/fleet/config.cpp`, read with rapidyaml): the loader is the authority and a file this
script passes can still be refused by it. Block-style mappings only, one line at a time;
flow mappings such as `{a: 1}` and `<<` merge keys are not interpreted.

Checks, written against Radiance v2.11.0:
  1. bad-on-off (error). The on/off keys (draft-coupling, draft-depth-load,
     draft-depth-load-late, draft-suffix, plus any --onoff-key) reach the flag parser as the
     scalar's text, quoted or not (config.cpp `scalar_text`; ryml does not turn `on` into a
     bool), and core/config.cpp `opt_bool` accepts exactly `on` or `off`. Any other plain or
     quoted scalar (`yes`, `true`, `On`, `maximal`) is refused at startup with "takes off or
     on". An unquoted `on` or `off` is correct and is what deploy/compose/*.radiance.yaml use.
  2. duplicate-key (error). config.cpp `children()` refuses a key given twice in the mappings
     it walks (top level, sections, models, model keys, plugin-options); free-form JSON, MAP
     and LIST values are not checked there. Reported for a repeat inside one indented block.
  3. draft-max-lanes (warning, advisory). draft-max-lanes is read as a plain integer and
     gates only a block drafter (core/rad_core.h, core/sched/scheduler.cpp); with a serial MTP
     head the scheduler logs "nothing to gate (ignored)". draft-coupling: on does not say
     which drafter the model has (DFlash2's coupled walk is a block drafter and is gated), so
     this is only a prompt to check. It fires for `draft-coupling: on` beside a positive
     draft-max-lanes in one block and does not change the exit status.

Usage:
    python3 scripts/check_radiance_yaml.py CONF.yaml [CONF.yaml ...]

Exit status: 0 no errors (warnings may print), 1 at least one error, 2 usage or unreadable file.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass

DEFAULT_ONOFF_KEYS = (
    "draft-coupling",
    "draft-depth-load",
    "draft-depth-load-late",
    "draft-suffix",
)

ONOFF_VALUES = frozenset({"on", "off"})
# A value starting with one of these is an anchor, alias, tag, flow collection or block scalar:
# its text is not known here, so it is not judged.
NON_PLAIN_START = "&*!|>[{"

POSITIVE_INT_RE = re.compile(r"^\+?[0-9]+$")

KEY_RE = re.compile(r"^(?P<key>[^:#]+?)\s*:(?P<rest>.*)$")
BLOCK_SCALAR_RE = re.compile(r"^[|>][+-]?[0-9]?[+-]?$")
DRAFT_WARNING_KEYS = ("draft-coupling", "draft-max-lanes")


@dataclass
class Finding:
    path: str
    line: int
    severity: str  # "error" or "warning"
    code: str  # "bad-on-off", "duplicate-key", "draft-max-lanes"
    message: str

    def render(self) -> str:
        return f"{self.path}:{self.line}: {self.severity}: {self.message}"


@dataclass
class _Frame:
    indent: int
    block_id: int


def _strip_comment(line: str) -> str:
    """Drop a trailing YAML comment, honouring quoted scalars."""
    quote = None
    i = 0
    while i < len(line):
        ch = line[i]
        if quote:
            if ch == "\\" and quote == '"':
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i]
        i += 1
    return line


def _unquote_key(key: str) -> str:
    key = key.strip()
    if len(key) >= 2 and key[0] == key[-1] and key[0] in "\"'":
        return key[1:-1]
    return key


def _unquote_scalar(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _positive_int(value: str) -> int | None:
    text = _unquote_scalar(value)
    if not POSITIVE_INT_RE.match(text):
        return None
    number = int(text)
    return number if number > 0 else None


def lint_text(text: str, path: str = "<text>", onoff_keys=DEFAULT_ONOFF_KEYS) -> list[Finding]:
    """Return findings for the YAML text in one Radiance config."""
    onoff_keys = frozenset(onoff_keys)
    findings: list[Finding] = []

    frames: list[_Frame] = []
    next_block_id = 1
    block_paths = {0: ""}  # block id -> dotted path of the key that opened it
    block_keys: dict[int, dict[str, int]] = {0: {}}  # block id -> key -> first line
    block_values: dict[int, dict[str, tuple[int, str]]] = {0: {}}  # block id -> key -> (last line, raw value)
    block_checked: set[int] = set()
    sequence_index: dict[int, int] = {}
    scalar_indent: int | None = None

    def new_block(parent_id: int, label: str) -> int:
        nonlocal next_block_id
        block_id = next_block_id
        next_block_id += 1
        parent_path = block_paths[parent_id]
        block_paths[block_id] = f"{parent_path}.{label}" if parent_path else label
        block_keys[block_id] = {}
        block_values[block_id] = {}
        return block_id

    for lineno, raw in enumerate(text.splitlines(), 1):
        body = _strip_comment(raw).rstrip()
        indent = len(body) - len(body.lstrip(" "))
        stripped = body.strip()

        if scalar_indent is not None:
            if not stripped or indent > scalar_indent:
                continue
            scalar_indent = None
        if not stripped:
            continue

        if stripped == "-" or stripped.startswith("- "):
            content = body[indent + 1 :]
            spaces = len(content) - len(content.lstrip(" "))
            content_indent = indent + 1 + spaces
            while frames and frames[-1].indent >= indent:
                frames.pop()
            parent_id = frames[-1].block_id if frames else 0
            index = sequence_index.get(parent_id, 0) + 1
            sequence_index[parent_id] = index
            scope_id = new_block(parent_id, f"[{index}]")
            frames.append(_Frame(indent, scope_id))
            if not content.strip():
                continue
            stripped = content.strip()
            indent = content_indent

        match = KEY_RE.match(stripped)
        if not match:
            continue
        key = _unquote_key(match.group("key"))
        rest = match.group("rest").strip()

        while frames and frames[-1].indent >= indent:
            frames.pop()
        parent_id = frames[-1].block_id if frames else 0
        where = block_paths[parent_id] or "<root>"

        keys_here = block_keys[parent_id]
        if key in keys_here:
            findings.append(
                Finding(
                    path,
                    lineno,
                    "error",
                    "duplicate-key",
                    f"duplicate key '{key}' in mapping block '{where}' (first defined on line {keys_here[key]})",
                )
            )
        else:
            keys_here[key] = lineno

        if rest:
            if key in DRAFT_WARNING_KEYS and not BLOCK_SCALAR_RE.match(rest):
                block_values[parent_id][key] = (lineno, rest)
            if key in onoff_keys and rest[0] not in NON_PLAIN_START:
                value = _unquote_scalar(rest)
                if value not in ONOFF_VALUES:
                    findings.append(
                        Finding(
                            path,
                            lineno,
                            "error",
                            "bad-on-off",
                            f"'{key}' takes on or off, not '{value}'; the flag parser refuses it at startup",
                        )
                    )
            if BLOCK_SCALAR_RE.match(rest):
                scalar_indent = indent

        if parent_id not in block_checked:
            tracking = block_values[parent_id]
            coupling = tracking.get("draft-coupling")
            lanes = tracking.get("draft-max-lanes")
            if coupling and lanes:
                lane_count = _positive_int(lanes[1])
                if lane_count is not None and _unquote_scalar(coupling[1]) == "on":
                    block_checked.add(parent_id)
                    findings.append(
                        Finding(
                            path,
                            max(coupling[0], lanes[0]),
                            "warning",
                            "draft-max-lanes",
                            f"mapping block '{where}' sets draft-coupling: on with draft-max-lanes: {lane_count}; "
                            "draft-max-lanes gates only a block drafter and is ignored for a serial MTP head "
                            "(DFlash2's coupled walk is a block drafter); check which drafter the model has",
                        )
                    )

        frames.append(_Frame(indent, new_block(parent_id, key)))

    return findings


def lint_file(path: str, onoff_keys=DEFAULT_ONOFF_KEYS) -> list[Finding]:
    with open(path, encoding="utf-8") as handle:
        return lint_text(handle.read(), path=str(path), onoff_keys=onoff_keys)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Lint Radiance YAML configs for non on/off values, duplicate keys and a draft-max-lanes caveat."
    )
    parser.add_argument(
        "--onoff-key",
        action="append",
        default=[],
        metavar="KEY",
        help="extra key whose flag takes only on or off (repeatable)",
    )
    parser.add_argument("paths", nargs="+", metavar="FILE", help="Radiance YAML config file(s)")
    args = parser.parse_args(argv)

    onoff_keys = tuple(DEFAULT_ONOFF_KEYS) + tuple(args.onoff_key)
    findings: list[Finding] = []
    exit_code = 0
    for path in args.paths:
        try:
            findings.extend(lint_file(path, onoff_keys))
        except OSError as exc:
            print(f"{path}: error: cannot read file: {exc.strerror or exc}", file=sys.stderr)
            exit_code = 2

    for finding in findings:
        print(finding.render())

    if exit_code == 0 and any(f.severity == "error" for f in findings):
        exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
