#!/usr/bin/env python3
"""radisa_pr_report.py — CPU-only GFX1201 ISA hazard gate and occupancy/VOPD/spill
analyzer, with an optional base-report comparison mode.

Called by `scripts/ci/run_radmath_ci.sh` locally, without a GPU. Writes a Markdown
summary table to `--summary-md` and a JSON report to `<out-dir>/radisa_pr_report.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _ensure_suite_on_path(suite_dir: Path) -> None:
    s = str(suite_dir.resolve())
    if s not in sys.path:
        sys.path.insert(0, s)


# ---------------------------------------------------------------------------
# Subcommand 1: audit-configs (retired; kept so old CI invocations still exit 0)
# ---------------------------------------------------------------------------

def cmd_audit_configs(args: argparse.Namespace) -> int:
    print("[radisa-ci] audit-configs retired in public pure-radisa CI mode.")
    return 0


# ---------------------------------------------------------------------------
# Subcommand 2: isa-gate (CPU clang++ -> GFX1201 .s -> radisa + VOPD + occupancy/spill table)
# ---------------------------------------------------------------------------

def _shorten_kernel_name(mangled: str, max_len: int = 64) -> str:
    """Produce a readable short label for a C++/HIP mangled kernel symbol."""
    name = mangled
    if name.endswith(".kd"):
        name = name[:-3]
    if name.startswith("_Z"):
        # Strip anonymous namespace prefix (_ZN12_GLOBAL__N_1<len>) or _Z<len>
        m_anon = re.match(r"^_ZN12_GLOBAL__N_1(\d+)([A-Za-z_][A-Za-z0-9_]*)", name)
        m_plain = re.match(r"^_Z(\d+)([A-Za-z_][A-Za-z0-9_]*)", name)
        short = ""
        if m_anon:
            nlen = int(m_anon.group(1))
            short = m_anon.group(2)[:nlen]
        elif m_plain:
            nlen = int(m_plain.group(1))
            short = m_plain.group(2)[:nlen]
        if short:
            suffix = ""
            if "r4dchain" in name:
                suffix = " [chain]"
            elif "R4dUnchained" in name:
                suffix = " [unchained]"
            avail = max_len - len(suffix)
            if len(short) > avail:
                short = short[: max(1, avail - 3)] + "..."
            return short + suffix
    if len(name) > max_len:
        return name[: max_len - 3] + "..."
    return name


def _parse_asm_per_kernel_stats(asm_path: Path) -> Dict[str, Dict[str, Any]]:
    """Parse GFX1201 `.s` assembly to count VOPD (`v_dual_*`), WMMA, wait ops,
    and run the `r4dchain` scalar-load-behind-acquire check per kernel.
    """
    stats: Dict[str, Dict[str, Any]] = {}
    cur_name: Optional[str] = None
    cur: Optional[Dict[str, Any]] = None

    def _sregs(tok: str) -> List[int]:
        m = re.fullmatch(r"s\[(\d+):(\d+)\]", tok)
        if m:
            return list(range(int(m.group(1)), int(m.group(2)) + 1))
        m = re.fullmatch(r"s(\d+)", tok)
        return [int(m.group(1))] if m else []

    with asm_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m_lbl = re.match(r"^([A-Za-z0-9_.$]+):\s*;\s*@", line)
            if m_lbl:
                cur_name = m_lbl.group(1)
                cur = {
                    "total_inst": 0,
                    "vopd_count": 0,
                    "wmma_count": 0,
                    "wait_count": 0,
                    "ttmp7_count": 0,
                    "global_inv_dev": 0,
                    "s_dcache_inv": 0,
                    "chain_bad_sload": 0,
                    "kregs": {0, 1},
                }
                stats[cur_name] = cur
                continue
            if cur is None:
                continue
            s = line.strip()
            if not s or s.startswith((".", ";")):
                continue
            op = s.split()[0]
            if op.endswith(":"):
                continue
            cur["total_inst"] += 1
            code_part = s.split(";", 1)[0]
            if re.search(r"\bttmp7\b", code_part):
                cur["ttmp7_count"] += 1
            if op.startswith("v_dual_"):
                cur["vopd_count"] += 1
            elif op.startswith(("v_wmma_", "v_swmmac_")):
                cur["wmma_count"] += 1
            elif op.startswith("s_wait_"):
                cur["wait_count"] += 1

            # Track r4dchain acquire / s_dcache_inv scalar-load invariant
            if op == "global_inv" and ("SCOPE_DEV" in s or "SCOPE_SYS" in s):
                cur["global_inv_dev"] += 1
            if op == "s_dcache_inv":
                cur["s_dcache_inv"] += 1

            ops = [o.strip() for o in s.split(None, 1)[1].split(",")] if " " in s else []
            if op.startswith(("s_load_", "s_buffer_load_")) and len(ops) >= 2:
                base = None if op.startswith("s_buffer") else _sregs(ops[1])
                if cur["global_inv_dev"] > 0 and not (base and all(r in cur["kregs"] for r in base)):
                    cur["chain_bad_sload"] += 1
                for r in _sregs(ops[0]):
                    cur["kregs"].discard(r)
            elif ops and _sregs(ops[0]) and not op.startswith(("s_cmp", "s_bitcmp", "s_wait", "s_cbranch")):
                d = _sregs(ops[0])
                srcs = [_sregs(o) for o in ops[1:]]
                src0 = srcs[0] if srcs else []
                derived = False
                if op in ("s_mov_b64", "s_mov_b32", "s_add_nc_u64", "s_add_u32", "s_add_co_u32",
                          "s_add_nc_u32", "s_add_co_ci_u32", "s_addc_u32", "s_cselect_b32") and src0:
                    derived = all(r in cur["kregs"] for r in src0)
                if derived:
                    cur["kregs"].update(d)
                else:
                    for r in d:
                        cur["kregs"].discard(r)

    return stats


# Integer kernel fields the gate reads. A null or absent radisa value falls back to the number the
# compiler wrote into the `.s` metadata; if neither has one the gate fails naming the field. A missing
# count must never read as 0, since 0 is exactly what the spill gate looks for.
_META_INT_FIELDS = (
    ".vgpr_count",
    ".sgpr_count",
    ".group_segment_fixed_size",
    ".private_segment_fixed_size",
    ".vgpr_spill_count",
    ".sgpr_spill_count",
    ".max_flat_workgroup_size",
)
# Seconds each unit's device compile and each radisa check may take. The largest DS41 units can
# need more than the old fixed 300 s at -O3 -S (about 8 min on one idle core); the pass rules are
# unchanged. RADISA_TIMEOUT overrides it for one run.
_RADISA_TIMEOUT = int(os.environ.get("RADISA_TIMEOUT", "1200"))
_RADISA_SNIPPET = "<snippet>"  # the pseudo-kernel radisa reports for input with no kernel symbol


def _parse_asm_kernel_metadata(asm_text: str) -> Optional[Dict[str, Dict[str, int]]]:
    """Read `amdhsa.kernels` from the `.amdgpu_metadata` block of a gfx1201 `.s`.

    Returns {kernel name: {field: int}} for the fields in `_META_INT_FIELDS` that hold a number,
    `{}` for an explicit `amdhsa.kernels: []`, or None when the block or the list cannot be read.
    """
    m = re.search(r"^[ \t]*\.amdgpu_metadata[ \t]*$(.*?)^[ \t]*\.end_amdgpu_metadata", asm_text, re.M | re.S)
    if not m:
        return None
    entries: List[Dict[str, str]] = []
    in_list = False
    for line in m.group(1).splitlines():
        if not in_list:
            km = re.fullmatch(r"amdhsa\.kernels:\s*(\[\])?\s*", line)
            if km:
                if km.group(1):
                    return {}
                in_list = True
            continue
        if line and not line[0].isspace():
            break  # the next top-level key ends the kernel list
        em = re.fullmatch(r"  (- |  )(\.[\w.]+):\s*(.*?)\s*", line)
        if not em:
            continue  # deeper lines (.args entries) and blank lines
        if em.group(1) == "- ":
            entries.append({})
        if not entries:
            return None
        entries[-1][em.group(2)] = em.group(3).strip("'\"")
    if not in_list or not entries:
        return None  # no list, or a bare `amdhsa.kernels:` (null, not an explicit [])
    kernels: Dict[str, Dict[str, int]] = {}
    for e in entries:
        name = e.get(".name")
        if not name:
            return None
        kernels[name] = {f: int(e[f]) for f in _META_INT_FIELDS if re.fullmatch(r"\d+", e.get(f, ""))}
    return kernels


def _asm_has_kernel_symbol(asm_text: str) -> bool:
    return bool(re.search(r"^[ \t]*(\.amdhsa_kernel\s|\.type\s+[^,\n]+,\s*@function)", asm_text, re.M))


def _is_host_only_unit(asm_text: str, asm_meta: Optional[Dict[str, Dict[str, int]]], rep: Dict[str, Any]) -> bool:
    """True only for a unit that compiled to no device code: the `.s` lists `amdhsa.kernels: []`, has no
    `.amdhsa_kernel` directive or `@function` symbol, and radisa returned exactly one `<snippet>` with
    0 instructions. Anything else (instructions in the snippet, a second entry) is audited normally.
    """
    ks = rep.get("kernels") or []
    if asm_meta != {} or _asm_has_kernel_symbol(asm_text) or len(ks) != 1:
        return False
    k = ks[0]
    n = k.get("instructions")
    return k.get("name") == _RADISA_SNIPPET and type(n) is int and n == 0


def _resolve_meta_ints(
    radisa_meta: Dict[str, Any], asm_meta: Optional[Dict[str, int]]
) -> Tuple[Dict[str, int], Dict[str, str], List[str]]:
    """Return (values, fields taken from the `.s` metadata, fields missing from both sources)."""
    values: Dict[str, int] = {}
    from_asm: Dict[str, str] = {}
    missing: List[str] = []
    for f in _META_INT_FIELDS:
        v = radisa_meta.get(f)
        if type(v) is int or (isinstance(v, str) and re.fullmatch(r"\d+", v)):
            values[f] = int(v)
        elif asm_meta is not None and f in asm_meta:
            values[f] = asm_meta[f]
            from_asm[f] = "asm-metadata"
        else:
            missing.append(f)
    return values, from_asm, missing


def _compile_hip_to_gfx1201_asm(
    hip_path: Path,
    out_asm: Path,
    clangxx: str,
    radiance_dir: Path,
    rocm_include: Optional[str],
    extra_flags: Sequence[str],
) -> Tuple[bool, str, List[str]]:
    cmd = [
        clangxx,
        "-x", "hip",
        "--cuda-device-only",
        "-S",
        "--offload-arch=gfx1201",
        "-mllvm", "-amdgpu-enable-vopd=true",
        "-std=c++17",
        "-O3",
        f"-I{radiance_dir / 'abi'}",
        f"-I{radiance_dir / 'libr4d'}",
        f"-I{radiance_dir / 'libgeneric'}",
        f"-I{radiance_dir / 'kernelcommon'}",
        f"-I{radiance_dir}",
    ]
    if rocm_include and Path(rocm_include).is_dir():
        cmd.append(f"-I{rocm_include}")
    cmd.extend(extra_flags)
    cmd.extend(["-o", str(out_asm), str(hip_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=_RADISA_TIMEOUT)
    if proc.returncode != 0:
        return False, proc.stderr[-2000:], cmd
    return True, "", cmd


def _run_radisa_check(
    asm_path: Path,
    python_bin: str,
    suite_dir: Path,
    llvm_mc: Optional[str],
    strict: bool,
) -> Tuple[int, Dict[str, Any], str]:
    cmd = [python_bin, "-m", "radisa", "check", str(asm_path), "--format", "json"]
    if llvm_mc:
        cmd.extend(["--llvm-mc", llvm_mc])
    if strict:
        cmd.append("--strict")
    env = dict(os.environ)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{suite_dir}:{prev_pp}" if prev_pp else str(suite_dir)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=_RADISA_TIMEOUT)
    try:
        report = json.loads(proc.stdout)
    except Exception:
        report = {
            "status": "PARSE_ERROR",
            "exit_code": proc.returncode,
            "counts": {"error": 1},
            "kernels": [],
            "findings": [{"severity": "error", "rule": "RADISA_PARSE", "message": proc.stderr[-800:]}],
        }
    return proc.returncode, report, proc.stderr


# ---------------------------------------------------------------------------
# Opt-in base-report mode (--base-report / RADISA_BASE_REPORT)
#
# The strict gate fails every kernel with a VGPR spill or a radisa error. A tree that already
# carries the upstream release's own spills cannot pass it. This mode judges the candidate against
# the report the same gate wrote for that release:
#   * a failure the base has too, on the same unit and kernel symbol, is waived "base-identical" when
#     the candidate is not worse (spill: private bytes and VGPR spills each <= the base's; hazard:
#     the same rule is in the base kernel's rules);
#   * a VGPR-spill-only failure that is new or worse is waived "cold" only when every scratch op of
#     that kernel in the .s sits outside every loop (prologue or epilogue), the hard rule's exemption;
#   * a "radisa reported a kernel the .s metadata does not list" or "<field> is missing" failure is
#     waived "base-identical" only when the base report lists the very same message (same unit, same
#     kernel, same field): a parse gap that the release has too, not something the candidate changed;
#   * anything else (a new symbol, a new rule, more bytes, a spill inside a loop, no scratch op found
#     to prove it cold, any other failure kind) stays a gate failure.
# Without the option nothing here runs and the gate is the strict gate.
# ---------------------------------------------------------------------------

_BASE_REPORT_SCHEMA = "radisa-pr-gate/2"


def _load_base_report(path: str) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], str, frozenset]:
    """Read a base radisa_pr_report.json. `path` may be the JSON, a stage2_summary.md or its directory.

    Returns ({(unit, kernel_full): row}, sha256 of the JSON, the set of failure messages). Raises ValueError when the report is
    missing, is not a radisa-pr-gate/2 report, or lists no kernels (an empty base proves nothing).
    """
    p = Path(path)
    if p.is_dir():
        cands = [p / "isa" / "radisa_pr_report.json", p / "radisa_pr_report.json"]
    elif p.suffix == ".json":
        cands = [p]
    else:
        cands = [p.parent / "isa" / "radisa_pr_report.json", p.parent / "radisa_pr_report.json"]
    js = next((c for c in cands if c.is_file()), None)
    if js is None:
        raise ValueError(f"no radisa_pr_report.json for base report {path} (looked at {', '.join(map(str, cands))})")
    raw = js.read_bytes()
    try:
        doc = json.loads(raw)
    except ValueError as e:
        raise ValueError(f"base report {js} is not JSON: {e}") from e
    if not isinstance(doc, dict) or doc.get("schema") != _BASE_REPORT_SCHEMA:
        raise ValueError(f"base report {js} is not a {_BASE_REPORT_SCHEMA} report")
    rows = {(r["unit"], r["kernel_full"]): r for r in doc.get("kernels", []) or []
            if not r.get("host_only") and r.get("kernel_full")}
    if not rows:
        raise ValueError(f"base report {js} lists no kernels")
    return rows, hashlib.sha256(raw).hexdigest(), frozenset(m for m in doc.get("failures", []) or [] if isinstance(m, str))


def _int_or_none(v: Any) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _scratch_ops_vs_loops(asm_lines: Sequence[str], kname: str) -> Optional[Tuple[List[int], List[int]]]:
    """For kernel `kname` in a gfx1201 .s: (1-based lines of every scratch_* op, those inside a loop).

    A loop is the line range [target label, branch] of a backward s_branch / s_cbranch_*. Returns None
    when the kernel's label or its .Lfunc_end cannot be found.
    """
    lo = next((i for i, l in enumerate(asm_lines) if l.startswith(kname + ":")), None)
    if lo is None:
        return None
    hi = next((i for i in range(lo + 1, len(asm_lines)) if asm_lines[i].startswith(".Lfunc_end")), None)
    if hi is None:
        return None
    labels: Dict[str, int] = {}
    for i in range(lo, hi):
        m = re.match(r"^(\.?[A-Za-z_][\w.$]*):", asm_lines[i])
        if m:
            labels[m.group(1)] = i
    loops: List[Tuple[int, int]] = []
    ops: List[int] = []
    for i in range(lo, hi):
        line = asm_lines[i]
        m = re.match(r"^\s+s_(?:branch|cbranch_\w+)\s+(\S+)", line)
        if m and m.group(1) in labels and labels[m.group(1)] <= i:
            loops.append((labels[m.group(1)], i))
        elif re.match(r"^\s+scratch_(?:store|load)", line):
            ops.append(i)
    return [i + 1 for i in ops], [i + 1 for i in ops if any(a <= i <= b for a, b in loops)]


def _classify_against_base(
    raw_failures: Sequence[Dict[str, Any]],
    rows: Sequence[Dict[str, Any]],
    base: Dict[Tuple[str, str], Dict[str, Any]],
    u_results: Sequence[Dict[str, Any]],
    base_msgs: frozenset = frozenset(),
) -> Tuple[List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split raw failures into (gate failure messages, base-identical waivers, cold-spill waivers)."""
    cand = {(r["unit"], r["kernel_full"]): r for r in rows if not r.get("host_only")}
    asm_path = {r["unit"]: r.get("asm_path") for r in u_results if r.get("compile_ok")}
    asm_cache: Dict[str, List[str]] = {}
    gate: List[str] = []
    identical: List[Dict[str, Any]] = []
    cold: List[Dict[str, Any]] = []
    for f in raw_failures:
        unit, kname, kind = f["key"]
        c, b = cand.get((unit, kname)), base.get((unit, kname))
        short = _shorten_kernel_name(kname)
        if c is not None and kind == "spill":
            cp, cv = _int_or_none(c.get("private_bytes")), _int_or_none(c.get("vgpr_spills"))
            bp, bv = (_int_or_none(b.get("private_bytes")), _int_or_none(b.get("vgpr_spills"))) if b else (None, None)
            if None not in (cp, cv, bp, bv) and bv > 0 and cp <= bp and cv <= bv:
                identical.append({"unit": unit, "kernel": kname, "short": short, "kind": "spill",
                                  "detail": f"{cp}B/{cv} (base {bp}B/{bv})", "msg": f["msg"]})
                continue
            ap = asm_path.get(unit)
            if ap is not None and cv is not None and cv > 0:
                if unit not in asm_cache:
                    asm_cache[unit] = Path(ap).read_text(encoding="utf-8", errors="replace").split("\n")
                got = _scratch_ops_vs_loops(asm_cache[unit], kname)
                if got is not None and got[0] and not got[1]:
                    base_txt = f"base {bp}B/{bv}" if b else "no base kernel"
                    cold.append({"unit": unit, "kernel": kname, "short": short, "kind": "spill",
                                 "detail": (f"{cp}B/{cv} ({base_txt}), {len(got[0])} scratch ops at .s lines "
                                            f"{','.join(map(str, got[0]))}, none inside a loop"),
                                 "scratch_lines": got[0], "msg": f["msg"]})
                    continue
        elif kind == "not-in-asm" or kind.startswith("meta:"):
            if f["msg"] in base_msgs:
                identical.append({"unit": unit, "kernel": kname, "short": short, "kind": kind,
                                  "detail": "same message in base", "msg": f["msg"]})
                continue
        elif b is not None and kind.startswith("hazard:") and kind[len("hazard:"):] in (b.get("err_rules") or []):
            rule = kind[len("hazard:"):]
            identical.append({"unit": unit, "kernel": kname, "short": short, "kind": kind,
                              "detail": f"{rule} (also in base)", "msg": f["msg"]})
            continue
        gate.append(f["msg"])
    return gate, identical, cold


def _base_ref_text(verdict: str, label: str, sha: str,
                   identical: Sequence[Dict[str, Any]], cold: Sequence[Dict[str, Any]]) -> str:
    """The text the lane tool copies into its receipt and build.ok (plain lines, no JSON needed)."""
    lines = [f"radisa {verdict} base-ref {label}",
             f"radisa-base-report-sha256 {sha}",
             f"radisa-waived base-identical {len(identical)} cold-spill {len(cold)}"]
    lines += [f"radisa-waived base-identical {w['unit']}::{w['short']} {w['kind']} {w['detail']}" for w in identical]
    lines += [f"radisa-waived cold-spill {w['unit']}::{w['short']} {w['detail']}" for w in cold]
    return "\n".join(lines) + "\n"


def _rdna4_waves_per_simd(vgprs: int) -> int:
    """Exact RDNA4 Wave32 dynamic-VGPR occupancy (`1536` VGPRs / SIMD32, 8-VGPR blocks, max 16 waves)."""
    clamped = max(1, min(256, int(vgprs)))
    alloc = ((clamped + 7) // 8) * 8
    return max(1, min(16, 1536 // alloc))


def _compute_wgs_per_cu(vgprs: int, lds_bytes: int, wg_threads: int) -> Tuple[int, int]:
    """Return `(waves_per_simd, wgs_per_cu)` on RDNA4 (gfx1201: 4 SIMDs/CU, 64 KiB LDS/CU)."""
    waves_per_simd = _rdna4_waves_per_simd(vgprs)
    waves_per_wg = max(1, (max(32, wg_threads) + 31) // 32)
    wgs_by_reg = max(1, (waves_per_simd * 4) // waves_per_wg)
    if lds_bytes > 0:
        wgs_by_lds = 65536 // lds_bytes
        return waves_per_simd, min(wgs_by_reg, wgs_by_lds)
    return waves_per_simd, wgs_by_reg


def _append_markdown(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(text)


def cmd_isa_gate(args: argparse.Namespace) -> int:
    suite_dir = Path(args.suite_dir).resolve()
    radiance_dir = Path(args.radiance_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _ensure_suite_on_path(suite_dir)

    hip_files = [Path(p).resolve() for p in args.hip_files]
    if not hip_files:
        print("[radisa-gate] No .hip files provided; nothing to check.")
        return 0

    allow_spill_substrings = [s for s in (args.allow_spill_kernels or "").split(",") if s.strip()]
    extra_flags = args.extra_flag or []

    # Discover ROCm include dir near clang++
    rocm_include = args.rocm_include
    if not rocm_include:
        clang_p = Path(args.clangxx).resolve()
        for cand in (
            clang_p.parent.parent.parent.parent / "include",
            clang_p.parent.parent.parent / "include",
            Path("/opt/rocm/include"),
        ):
            if (cand / "hip" / "hip_runtime.h").is_file():
                rocm_include = str(cand)
                break

    all_rows: List[Dict[str, Any]] = []
    compile_commands_entries: List[Dict[str, Any]] = []
    gate_failures: List[str] = []

    workers = max(1, min(args.jobs, len(hip_files)))

    def _audit_units(root_dir: Path, files: Sequence[Path], asm_out_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Compile and run radisa on `files` under `root_dir`, returning (rows, failures, cc_entries, unit_results)."""
        rows: List[Dict[str, Any]] = []
        failures: List[Dict[str, Any]] = []
        cc_entries: List[Dict[str, Any]] = []

        def _proc(hip_path: Path) -> Dict[str, Any]:
            rel_unit = str(hip_path.relative_to(root_dir)) if hip_path.is_relative_to(root_dir) else hip_path.name
            unit_tag = hashlib.sha256(rel_unit.encode("utf-8")).hexdigest()[:8]
            asm_path = asm_out_dir / f"{hip_path.stem}.{unit_tag}.gfx1201.s"
            ok, err_msg, cmd_used = _compile_hip_to_gfx1201_asm(
                hip_path=hip_path,
                out_asm=asm_path,
                clangxx=args.clangxx,
                radiance_dir=root_dir,
                rocm_include=rocm_include,
                extra_flags=extra_flags,
            )
            if not ok:
                return {"unit": rel_unit, "unit_tag": unit_tag, "hip_path": hip_path, "compile_ok": False, "error": err_msg, "cmd": cmd_used}
            asm_stats = _parse_asm_per_kernel_stats(asm_path)
            rc, radisa_rep, radisa_stderr = _run_radisa_check(
                asm_path=asm_path,
                python_bin=sys.executable,
                suite_dir=suite_dir,
                llvm_mc=args.llvm_mc,
                strict=args.strict,
            )
            return {
                "unit": rel_unit,
                "unit_tag": unit_tag,
                "hip_path": hip_path,
                "asm_path": asm_path,
                "compile_ok": True,
                "cmd": cmd_used,
                "asm_stats": asm_stats,
                "radisa_rc": rc,
                "radisa_rep": radisa_rep,
                "radisa_stderr": radisa_stderr,
            }

        with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(files)))) as ex:
            u_results = list(ex.map(_proc, files))

        for res in u_results:
            unit = res["unit"]
            if not res["compile_ok"]:
                failures.append({
                    "key": (unit, "", "compile"),
                    "unit": unit,
                    "msg": f"{unit}: clang++ gfx1201 compilation failed:\n{res['error']}",
                })
                continue

            cc_cmd = [x for x in res["cmd"] if x not in ("-S", "--cuda-device-only")]
            cc_clean: List[str] = []
            i = 0
            while i < len(cc_cmd):
                if cc_cmd[i] == "-o" and i + 1 < len(cc_cmd):
                    cc_clean.extend(["-c", "-o", str(asm_out_dir / f"{res['hip_path'].stem}.{res['unit_tag']}.o")])
                    i += 2
                    continue
                cc_clean.append(cc_cmd[i])
                i += 1
            cc_entries.append({
                "directory": str(root_dir),
                "command": " ".join(cc_clean),
                "file": str(res["hip_path"]),
            })

            rep = res["radisa_rep"]
            asm_stats = res["asm_stats"]
            asm_text = res["asm_path"].read_text(encoding="utf-8", errors="replace")
            asm_meta = _parse_asm_kernel_metadata(asm_text)
            host_only = _is_host_only_unit(asm_text, asm_meta, rep)

            for gf in rep.get("findings", []):
                if gf.get("severity") in ("error", "incomplete"):
                    failures.append({
                        "key": (unit, "", f"top:{gf.get('rule')}"),
                        "unit": unit,
                        "msg": f"{unit}: radisa {gf.get('severity')} [{gf.get('rule')}]: {gf.get('message')}",
                    })

            if asm_meta is None:
                failures.append({
                    "key": (unit, "", "asm-metadata"),
                    "unit": unit,
                    "msg": f"{unit}: cannot read the amdhsa.kernels list in {res['asm_path'].name}",
                })
            else:
                returned = {str(k.get("name", "")) for k in rep.get("kernels", []) or []}
                for missed in sorted(set(asm_meta) - returned):
                    failures.append({
                        "key": (unit, missed, "not-audited"),
                        "unit": unit,
                        "msg": f"{unit}::{_shorten_kernel_name(missed)}: kernel is in the .s metadata but radisa did not report it",
                    })

            if asm_meta == {} and not host_only:
                n_rep = len(rep.get("kernels") or [])
                failures.append({
                    "key": (unit, "", "no-kernels"),
                    "unit": unit,
                    "msg": (
                        f"{unit}: the .s lists no kernels, but it is not a host-only unit "
                        f"(radisa returned {n_rep} entries; host-only needs one 0-instruction {_RADISA_SNIPPET} "
                        f"and no kernel symbol in the .s)"
                    ),
                })

            if host_only:
                # No device code: radisa's lone 0-instruction <snippet> carries an `incomplete`
                # BYTE_COVERAGE finding by construction. Only that finding is set aside.
                print(f"[radisa-gate] {unit}: 0 kernels (host-only)", file=sys.stderr, flush=True)
                for f in rep["kernels"][0].get("findings", []) or []:
                    if f.get("severity") in ("error", "incomplete") and not (
                        f.get("rule") == "BYTE_COVERAGE" and f.get("severity") == "incomplete"
                    ):
                        failures.append({
                            "key": (unit, _RADISA_SNIPPET, f"hazard:{f.get('rule')}"),
                            "unit": unit,
                            "msg": f"{unit}::{_RADISA_SNIPPET}: radisa {f.get('severity')} [{f.get('rule')}]: {f.get('message')}",
                        })
                rows.append({"unit": unit, "kernel_full": "", "kernel_short": "0 kernels (host-only)", "host_only": True})
                continue

            for k in rep.get("kernels", []):
                kname = str(k.get("name", ""))
                kshort = _shorten_kernel_name(kname)
                print(f"[radisa-gate] {unit}::{kshort}", file=sys.stderr, flush=True)
                meta = k.get("metadata", {}) or {}
                if asm_meta is not None and kname not in asm_meta:
                    failures.append({
                        "key": (unit, kname, "not-in-asm"),
                        "unit": unit,
                        "msg": f"{unit}::{kshort}: radisa reported a kernel the .s metadata does not list",
                    })
                vals, from_asm, missing = _resolve_meta_ints(meta, (asm_meta or {}).get(kname))
                for f in missing:
                    failures.append({
                        "key": (unit, kname, f"meta:{f}"),
                        "unit": unit,
                        "msg": f"{unit}::{kshort}: {f} is missing in radisa's report and in the .s metadata",
                    })
                vgprs, sgprs = vals.get(".vgpr_count"), vals.get(".sgpr_count")
                lds_b, priv_b = vals.get(".group_segment_fixed_size"), vals.get(".private_segment_fixed_size")
                v_spills, s_spills = vals.get(".vgpr_spill_count"), vals.get(".sgpr_spill_count")
                wg_thr = vals.get(".max_flat_workgroup_size")

                if vgprs is not None and lds_b is not None and wg_thr is not None:
                    waves_simd, wgs_cu = _compute_wgs_per_cu(vgprs, lds_b, wg_thr)
                else:
                    waves_simd = wgs_cu = None

                st = asm_stats.get(kname, {})
                total_inst = max(1, int(k.get("instructions", st.get("total_inst", 1)) or 1))
                vopd_cnt = int(st.get("vopd_count", 0))
                wmma_cnt = int(st.get("wmma_count", 0))
                ttmp7_cnt = int(st.get("ttmp7_count", 0))
                vopd_ratio = vopd_cnt / float(total_inst)

                k_findings = k.get("findings", []) or []
                err_rules = sorted({f.get("rule", "ERR") for f in k_findings if f.get("severity") in ("error", "incomplete")})
                warn_rules = sorted({f.get("rule", "WARN") for f in k_findings if f.get("severity") == "warning"})

                # Advisory RDNA4 VGPR soft targets (never hard failures; spills stay the hard gate):
                # <=192 VGPRs = 8 waves/SIMD (0 waste), 193-240 = 6-7 waves (valid for wide WMMA tiles),
                # 241-256 = 5-wave occupancy cliff.
                if vgprs is not None:
                    if vgprs > 240:
                        warn_rules.append("VGPR_5WAVE_CLIFF(>240)")
                    elif vgprs > 192:
                        warn_rules.append("VGPR_ABOVE_192(soft)")

                if ttmp7_cnt > 0 and args.fail_on_ttmp7:
                    err_rules.append("TTMP7_2D_3D_GRID")

                is_chain = "r4dchain" in kname
                chain_violation = bool(is_chain and st.get("s_dcache_inv", 0) == 0 and st.get("chain_bad_sload", 0) > 0)
                if chain_violation:
                    err_rules.append("CHAIN_SCALAR_LOAD_WITHOUT_DCACHE_INV")

                for er in err_rules:
                    failures.append({
                        "key": (unit, kname, f"hazard:{er}"),
                        "unit": unit,
                        "msg": f"{unit}::{_shorten_kernel_name(kname)}: ISA hazard(s): {er}",
                    })

                if missing:
                    err_rules.append("META_MISSING")  # failure already recorded per field above

                spill_findings = [f for f in k_findings if f.get("rule") == "REGISTER_SPILL"]
                if v_spills is None:
                    # No count in either source: already a named gate failure above, not a pass.
                    has_spill = False
                elif v_spills == 0:
                    # Pure SGPR-to-VGPR lane spills and local-array-only frames have 0 VGPR spills.
                    has_spill = False
                elif spill_findings and any("spill_analysis" in f for f in spill_findings):
                    has_spill = any(
                        not (f.get("spill_analysis") or {}).get("is_ok", False)
                        for f in spill_findings
                        if "spill_analysis" in f
                    )
                else:
                    has_spill = True
                spill_allowed = any(sub in kname for sub in allow_spill_substrings)
                if has_spill and args.fail_on_spill and not spill_allowed:
                    failures.append({
                        "key": (unit, kname, "spill"),
                        "unit": unit,
                        "msg": (
                            f"{unit}::{_shorten_kernel_name(kname)}: unexpected scratch spill "
                            f"(private={priv_b}B, vgpr_spills={v_spills}, sgpr_spills={s_spills})"
                        ),
                    })

                rows.append({
                    "unit": unit,
                    "kernel_full": kname,
                    "kernel_short": _shorten_kernel_name(kname),
                    "vgprs": vgprs,
                    "sgprs": sgprs,
                    "lds_bytes": lds_b,
                    "waves_per_simd": waves_simd,
                    "wgs_per_cu": wgs_cu,
                    "private_bytes": priv_b,
                    "vgpr_spills": v_spills,
                    "sgpr_spills": s_spills,
                    "vopd_count": vopd_cnt,
                    "vopd_pct": round(vopd_ratio * 100.0, 1),
                    "wmma_count": wmma_cnt,
                    "ttmp7_count": ttmp7_cnt,
                    "err_rules": err_rules,
                    "warn_rules": warn_rules,
                    "meta_from_asm": sorted(from_asm),
                })
        return rows, failures, cc_entries, u_results

    base_report_arg = (args.base_report or "").strip()
    base_rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
    base_sha = ""
    base_msgs: frozenset = frozenset()
    if base_report_arg:
        try:
            base_rows, base_sha, base_msgs = _load_base_report(base_report_arg)
        except ValueError as e:
            print(f"[radisa-gate] FAIL: unusable base report: {e}", file=sys.stderr)
            return 2
    all_rows, raw_failures, compile_commands_entries, unit_results = _audit_units(radiance_dir, hip_files, out_dir)

    pre_existing_failures: List[str] = []
    gate_failures: List[str] = []
    waived_identical: List[Dict[str, Any]] = []
    waived_cold: List[Dict[str, Any]] = []
    base_label = (args.base_label or "").strip() or base_report_arg
    base_ref = (args.base_ref or "").strip()
    # Failures that represent broken builds, broken tools, or missing kernel coverage are never
    # waivable as "pre-existing" under --base-ref.
    _unwaivable_kinds = frozenset({"compile", "asm-metadata", "no-kernels", "not-audited", "not-in-asm"})

    def _is_unwaivable(kind: str) -> bool:
        return kind in _unwaivable_kinds or kind.startswith("top:") or kind.startswith("meta:")

    if base_report_arg:
        gate_failures, waived_identical, waived_cold = _classify_against_base(
            raw_failures, all_rows, base_rows, unit_results, base_msgs)
    elif raw_failures and base_ref and not re.fullmatch(r"0+", base_ref):
        rev_proc = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", str(radiance_dir), "rev-parse", "--verify", f"{base_ref}^{{commit}}"],
            capture_output=True, text=True,
        )
        head_proc = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", str(radiance_dir), "rev-parse", "--verify", "HEAD^{commit}"],
            capture_output=True, text=True,
        )
        same_commit = (
            rev_proc.returncode == 0
            and head_proc.returncode == 0
            and rev_proc.stdout.strip() == head_proc.stdout.strip()
        )
        if same_commit:
            print(
                f"[radisa-gate] Note: base_ref '{base_ref}' resolves to HEAD ({head_proc.stdout.strip()[:12]}); "
                "refusing self-waiver",
                file=sys.stderr,
            )
            gate_failures = [f["msg"] for f in raw_failures]
        elif rev_proc.returncode == 0:
            import shutil
            import tempfile
            from collections import Counter

            waivable_units = sorted({f["unit"] for f in raw_failures if not _is_unwaivable(f["key"][2])})
            base_counts: Counter = Counter()
            base_row_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
            if waivable_units:
                tmp_wt_root = Path(tempfile.mkdtemp(prefix="radisa_base_"))
                tmp_wt = tmp_wt_root / "wt"
                base_out = tmp_wt_root / "out"
                base_out.mkdir(parents=True, exist_ok=True)
                try:
                    wt_add = subprocess.run(
                        ["git", "-c", "safe.directory=*", "-C", str(radiance_dir),
                         "worktree", "add", "--detach", str(tmp_wt), base_ref],
                        capture_output=True, text=True,
                    )
                    if wt_add.returncode == 0:
                        base_files = [tmp_wt / u for u in waivable_units if (tmp_wt / u).is_file()]
                        if base_files:
                            b_rows, base_failures, _, _ = _audit_units(tmp_wt, base_files, base_out)
                            base_counts = Counter(
                                bf["key"] for bf in base_failures if not _is_unwaivable(bf["key"][2])
                            )
                            base_row_map = {
                                (r["unit"], r["kernel_full"]): r
                                for r in b_rows
                                if not r.get("host_only")
                            }
                    else:
                        print(f"[radisa-gate] Note: could not check base_ref '{base_ref}': {wt_add.stderr.strip()}")
                finally:
                    subprocess.run(
                        ["git", "-c", "safe.directory=*", "-C", str(radiance_dir),
                         "worktree", "remove", "--force", str(tmp_wt)],
                        capture_output=True, text=True,
                    )
                    shutil.rmtree(tmp_wt_root, ignore_errors=True)

            cand_row_map = {
                (r["unit"], r["kernel_full"]): r
                for r in all_rows
                if not r.get("host_only")
            }
            seen_counts: Counter = Counter()
            for f in raw_failures:
                key = f["key"]
                unit, kname, kind = key
                if _is_unwaivable(kind):
                    gate_failures.append(f["msg"])
                    continue
                seen_counts[key] += 1
                if base_counts.get(key, 0) < seen_counts[key]:
                    gate_failures.append(f["msg"])
                    continue
                if kind == "spill":
                    c_row = cand_row_map.get((unit, kname))
                    b_row = base_row_map.get((unit, kname))
                    cp = c_row.get("private_bytes") if c_row else None
                    cv = c_row.get("vgpr_spills") if c_row else None
                    bp = b_row.get("private_bytes") if b_row else None
                    bv = b_row.get("vgpr_spills") if b_row else None
                    if (
                        cp is None or cv is None or bp is None or bv is None
                        or cp > bp or cv > bv
                    ):
                        gate_failures.append(f["msg"])
                        continue
                pre_existing_failures.append(f["msg"])
        else:
            gate_failures = [f["msg"] for f in raw_failures]
    else:
        gate_failures = [f["msg"] for f in raw_failures]

    # Write compile_commands.json for optional chain_scalar_audit.py invocation
    if args.write_compile_commands and compile_commands_entries:
        cc_path = Path(args.write_compile_commands)
        cc_path.parent.mkdir(parents=True, exist_ok=True)
        cc_path.write_text(json.dumps(compile_commands_entries, indent=2) + "\n", encoding="utf-8")

    kernel_rows = [r for r in all_rows if not r.get("host_only")]
    host_only_units = [r["unit"] for r in all_rows if r.get("host_only")]
    units_compiled = sum(1 for r in unit_results if r.get("compile_ok"))
    if hip_files and not kernel_rows and len(host_only_units) < len(hip_files) and not gate_failures:
        gate_failures.append("zero kernels audited across non-host-only HIP units")

    # Write JSON report
    report_json = {
        "schema": "radisa-pr-gate/2",
        "status": "FAIL" if gate_failures else "PASS",
        "units_checked": len(hip_files),
        "units_compiled": units_compiled,
        "kernels_checked": len(kernel_rows),
        "host_only_units": host_only_units,
        "failures": gate_failures,
        "pre_existing_failures": pre_existing_failures,
        "kernels": all_rows,
    }
    if base_report_arg:
        report_json.update({
            "base_report": base_label,
            "base_report_sha256": base_sha,
            "waived_base_identical": waived_identical,
            "waived_cold": waived_cold,
        })
    (out_dir / "radisa_pr_report.json").write_text(json.dumps(report_json, indent=2) + "\n", encoding="utf-8")

    # Build Markdown summary table
    md_lines = [
        "### GFX1201 (`radisa`) Static ISA Gate",
        "",
        f"- **Units compiled on CPU (`--offload-arch=gfx1201`):** {units_compiled}/{len(hip_files)}",
        f"- **Kernels audited:** {len(kernel_rows)}",
        f"- **Host-only units (0 kernels):** {len(host_only_units)}",
        f"- **Gate Verdict:** **{'FAIL' if gate_failures else 'PASS'}** ({len(gate_failures)} failure(s))",
        "",
        "| Unit | Kernel | VGPR | SGPR | LDS (B) | Waves/SIMD | WGs/CU | Spills (B/V/S) | VOPD (`v_dual_*`) | WMMA | `radisa` Hazards |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    def _n(v: Any) -> str:
        return "missing" if v is None else str(v)

    for r in all_rows:
        if r.get("host_only"):
            md_lines.append(f"| `{r['unit']}` | 0 kernels (host-only) | - | - | - | - | - | - | - | - | - |")
            continue
        spills_str = f"{_n(r['private_bytes'])}B / {_n(r['vgpr_spills'])} / {_n(r['sgpr_spills'])}"
        vopd_str = f"{r['vopd_count']} ({r['vopd_pct']}%)"
        if r["err_rules"]:
            haz_str = "FAIL: " + ", ".join(r["err_rules"])
        elif r["warn_rules"]:
            haz_str = "WARN: " + ", ".join(r["warn_rules"])
        else:
            haz_str = "PASS (0)"
        md_lines.append(
            f"| `{r['unit']}` | `{r['kernel_short']}` | {_n(r['vgprs'])} | {_n(r['sgprs'])} | {_n(r['lds_bytes'])} | "
            f"{_n(r['waves_per_simd'])} | {_n(r['wgs_per_cu'])} | {spills_str} | {vopd_str} | {r['wmma_count']} | {haz_str} |"
        )
    md_lines.append("")
    if pre_existing_failures:
        md_lines.append(f"#### Pre-existing Findings on `{base_ref}` ({len(pre_existing_failures)}, non-blocking)")
        for pf in pre_existing_failures[:25]:
            md_lines.append(f"- {pf}")
        if len(pre_existing_failures) > 25:
            md_lines.append(f"- ... ({len(pre_existing_failures) - 25} more)")
        md_lines.append("")
    if base_report_arg:
        md_lines.append(f"#### Judged against base report `{base_label}` (sha256 {base_sha[:16]}): "
                        f"{len(waived_identical)} base-identical and {len(waived_cold)} cold-spill failure(s) waived")
        for w in waived_cold:
            md_lines.append(f"- cold: {w['unit']}::{w['short']}: {w['detail']}")
        md_lines.append("")
    if gate_failures:
        md_lines.append("#### Failures")
        for gf in gate_failures:
            md_lines.append(f"- {gf}")
        md_lines.append("")

    if base_report_arg:
        (out_dir / "base_ref_waived.txt").write_text(
            _base_ref_text("FAIL" if gate_failures else "PASS", base_label, base_sha, waived_identical, waived_cold),
            encoding="utf-8")

    md_text = "\n".join(md_lines) + "\n"
    if args.summary_md:
        _append_markdown(Path(args.summary_md), md_text)

    print(md_text)
    return 1 if gate_failures else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="radisa CPU CI report & gate tool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cfg = sub.add_parser("audit-configs", help="Retired no-op (kept for old CI invocations)")
    p_cfg.add_argument("--radiance-dir", required=True)
    p_cfg.add_argument("--suite-dir", required=True)
    p_cfg.add_argument("--summary-md", default="")

    p_isa = sub.add_parser("isa-gate", help="Compile .hip to gfx1201 .s on CPU and run the radisa ISA gate")
    p_isa.add_argument("--radiance-dir", required=True)
    p_isa.add_argument("--suite-dir", required=True)
    p_isa.add_argument("--clangxx", required=True)
    p_isa.add_argument("--llvm-mc", default="")
    p_isa.add_argument("--rocm-include", default="")
    p_isa.add_argument("--out-dir", required=True)
    p_isa.add_argument("--summary-md", default="")
    p_isa.add_argument("--write-compile-commands", default="")
    p_isa.add_argument("--max-spill-bytes", type=int, default=0)
    p_isa.add_argument("--fail-on-spill", action="store_true", default=True)
    p_isa.add_argument("--no-fail-on-spill", dest="fail_on_spill", action="store_false")
    p_isa.add_argument("--fail-on-ttmp7", action="store_true", default=True,
                       help="fail kernels referencing gfx12 ttmp7 (2D/3D grids); waived automatically when already in base")
    p_isa.add_argument("--no-fail-on-ttmp7", dest="fail_on_ttmp7", action="store_false")
    p_isa.add_argument("--allow-spill-kernels", default="")
    p_isa.add_argument("--strict", action="store_true", default=False)
    p_isa.add_argument("--jobs", type=int, default=4)
    p_isa.add_argument("--extra-flag", action="append", default=[])
    p_isa.add_argument("--base-ref", default="")
    p_isa.add_argument("--base-report", default=os.environ.get("RADISA_BASE_REPORT", ""),
                       help="judge against this base radisa_pr_report.json (or its stage2_summary.md / directory) "
                            "instead of failing every spill: failures the base has are waived (env RADISA_BASE_REPORT)")
    p_isa.add_argument("--base-label", default=os.environ.get("RADISA_BASE_LABEL", ""),
                       help="how to name the base report in the receipt (default: the path given)")
    p_isa.add_argument("hip_files", nargs="*")

    args = ap.parse_args(argv)
    if args.cmd == "audit-configs":
        return cmd_audit_configs(args)
    if args.cmd == "isa-gate":
        return cmd_isa_gate(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
