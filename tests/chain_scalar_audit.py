#!/usr/bin/env python3
"""chain_scalar_audit.py BUILD_DIR OUT_DIR [--check]

A chained wait ends with an acquire: the agent-scope fence for the vector caches and, unless the kernel's wait is the
variant that leaves it out, `s_dcache_inv` for the scalar data cache (libr4d/r4d_chain.h). A kernel may use that
variant only when nothing it reads behind the wait goes through a scalar load. This audit compiles every HIP unit that
holds a chained kernel to gfx1201 assembly with the build's own flags (compile_commands.json) and checks each chained
(`r4dchain`) kernel: one that has no `s_dcache_inv` must have no scalar load, from a base other than the kernel
argument segment (s[0:1]), behind its in-kernel acquire (`global_inv` at device or system scope).

--list also lists the kernels that keep it, with their scalar-load counts.
--check exits 1 when a kernel breaks that rule. Without it the kernels that skip the instruction are listed.
A unit's assembly is kept in OUT_DIR and compiled again only when the build's own object for that unit is newer
(the build rebuilds the object whenever the source, a header or the command changes), or when AUDIT_FLAGS is set.
--reuse keeps any assembly already there; --fresh compiles every unit."""
import json, sys, os, re, shlex, subprocess, multiprocessing, concurrent.futures as cf

args = [a for a in sys.argv[1:] if not a.startswith("--")]
bd, out = os.path.abspath(args[0]), os.path.abspath(args[1])
check = "--check" in sys.argv
os.makedirs(out, exist_ok=True)
# Compile and walk J units at a time: the cores this process may use, at most 24 (CMake passes the
# same figure as J and as the test's PROCESSORS). Each compile is a whole libr4d unit, minutes for
# the largest, so a fixed 24 would overload a smaller machine.
J = int(os.environ.get("J") or min(24, len(os.sched_getaffinity(0))))
cc = json.load(open(bd + "/compile_commands.json"))
_SCAN_DIRS = (
    "/libr4d/",
    "/libgeneric/",
    "/core/device/",
    "/core/sched/",
    "/core/runtime/",
    "/plugin/spechub/",
)
units = [e for e in cc if e["file"].endswith(".hip") and
         any(d in e["file"] for d in _SCAN_DIRS)]


def sregs(t):
    """The scalar registers an operand names, [] for anything else (v, exec, vcc, an immediate)."""
    m = re.fullmatch(r"s\[(\d+):(\d+)\]", t)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    m = re.fullmatch(r"s(\d+)", t)
    return [int(m.group(1))] if m else []


def fresh(e, s):
    """The assembly at `s` is newer than the build's object for unit `e`: nothing it depends on has changed since."""
    obj = e.get("output")
    if not obj:
        return False
    obj = os.path.join(e["directory"], obj)
    try:
        return os.path.getmtime(s) > os.path.getmtime(obj)
    except OSError:
        return False


def run(e):
    a = shlex.split(e["command"])
    o = []
    i = 0
    while i < len(a):
        if a[i] == "-o":
            i += 2; continue
        if a[i] == "-c":
            i += 1; continue
        if a[i].startswith("--offload-arch=") and a[i] != "--offload-arch=gfx1201":
            i += 1; continue
        if a[i] == "--no-offload-compress":
            i += 1; continue
        o.append(a[i]); i += 1
    s = out + "/" + os.path.basename(e["file"]) + ".s"
    o += shlex.split(os.environ.get("AUDIT_FLAGS", ""))
    if "--reuse" in sys.argv and os.path.exists(s):
        return s
    if "--fresh" not in sys.argv and not os.environ.get("AUDIT_FLAGS") and fresh(e, s):
        return s
    o = [x for x in o if x != e["file"]] + ["--offload-device-only", "-S", "-o", s, e["file"]]
    r = subprocess.run(o, cwd=e["directory"], capture_output=True, text=True)
    if r.returncode:
        print("FAIL", e["file"], r.stderr[-400:])
        return None
    return s


with cf.ThreadPoolExecutor(J) as ex:
    sfs = [s for s in ex.map(run, units) if s]
LABEL = re.compile(r"^(\.LBB\w+):")
FALL = re.compile(r"^; %bb\.\d+:")
BRANCH = re.compile(r"^s_(c?branch)\w*\s+(\.LBB\w+)")


def vregs(t):
    """The vector registers an operand names, [] for anything else."""
    m = re.fullmatch(r"v\[(\d+):(\d+)\]", t)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    m = re.fullmatch(r"v(\d+)", t)
    return [int(m.group(1))] if m else []


def imm(t):
    return re.fullmatch(r"-?(0x[0-9a-fA-F]+|\d+)", t) is not None


def blocks(lines):
    """Splits a kernel's instructions into basic blocks: (label or None, [instruction], [successor label or
    index of the next block]). s_trap does not end one: after a divergent trap the other lanes run on."""
    out = [[None, [], []]]
    for s in lines:
        m = LABEL.match(s)
        if m or FALL.match(s):
            if out[-1][1] or out[-1][0]:
                out.append([m.group(1) if m else None, [], []])
            elif m:
                out[-1][0] = m.group(1)
            continue
        if not s or s.startswith((".", ";")):
            continue
        out[-1][1].append(s)
        op = s.split()[0]
        b = BRANCH.match(s)
        if b or op in ("s_endpgm", "s_setpc_b64"):
            out.append([None, [], []])
    out = [b for b in out if b[1] or b[0]]
    for i, b in enumerate(out):
        last = b[1][-1] if b[1] else ""
        op = last.split()[0] if last else ""
        m = BRANCH.match(last)
        if m:
            b[2].append(m.group(2))
            if m.group(1) == "cbranch":
                b[2].append(i + 1)
        elif op == "s_setpc_b64":
            # LLVM AMDGPU long-branch trampoline: s_getpc_b64 + s_add ... (.LBBx-.Lpost_getpcY) + s_setpc_b64.
            for ins in reversed(b[1]):
                lm = re.search(r"\((\.LBB\d+_\d+)-\.Lpost_getpc", ins)
                if lm:
                    b[2].append(lm.group(1))
                    break
        elif op != "s_endpgm":
            b[2].append(i + 1)
    return out


def _drains_kmcnt(op, s, ops):
    """True for instructions that drain a pending `s_dcache_inv` to 0."""
    if op == "s_wait_kmcnt" and ops:
        tok = re.split(r"[\s;]", ops[0], maxsplit=1)[0]
        try:
            return int(tok, 0) == 0
        except ValueError:
            return False
    if op == "s_waitcnt":
        return re.search(r"\blgkmcnt\(\s*0\s*\)", s) is not None
    return False


def step(st, s, row):
    """One instruction's effect on (known scalar registers, known spill lanes, acquired,
    dc_after_acq, dc_pending): known means holding the kernel argument segment pointer, an address
    derived from it, a value read back from it in the registers or a spill lane, or a literal.
    `dc_after_acq` and `dc_pending` both reset False on every DEV/SYS `global_inv`. A post-acquire
    `s_dcache_inv` sets `dc_pending=True` (and `dc_after_acq=False`), and `dc_after_acq` becomes
    True only once `s_wait_kmcnt 0x0` (or `s_waitcnt lgkmcnt(0)`) drains it, per
    libr4d/r4d_chain.h. A pre-poll `r4d_chain_flush_scalar()` never masks a stale K$ hazard.
    A scalar load behind the acquire without a drained post-acquire `s_dcache_inv` whose base is
    not known counts against `row`."""
    k, lanes, acq, dc, dc_pend = st
    parts = s.split(None, 1)
    op = parts[0]
    ops = [o.strip() for o in parts[1].split(",")] if len(parts) > 1 else []
    if op.startswith("global_inv") and ("SCOPE_DEV" in s or "SCOPE_SYS" in s):
        return k, lanes, True, False, False
    if op.startswith("s_dcache_inv"):
        if acq:
            return k, lanes, acq, False, True
        return k, lanes, acq, dc, dc_pend
    if _drains_kmcnt(op, s, ops):
        if acq and dc_pend:
            if row is not None:
                row["dc_post"] += 1
            return k, lanes, acq, True, False
        return k, lanes, acq, dc, dc_pend
    if op.startswith(("s_load_", "s_buffer_load_")) and len(ops) >= 2:
        base = None if op.startswith("s_buffer") else sregs(ops[1])
        if acq and not dc and not (base and all(r in k for r in base)) and row is not None:
            row["after"] += 1
            if len(row["ex"]) < 2:
                row["ex"].append(s)
        return k - set(sregs(ops[0])), lanes, acq, dc, dc_pend
    if op == "v_writelane_b32" and len(ops) >= 3 and vregs(ops[0]) and ops[2].isdigit():
        key = (vregs(ops[0])[0], int(ops[2]))
        src = sregs(ops[1])
        ok = (src and all(r in k for r in src)) or imm(ops[1])
        return k, (lanes | {key}) if ok else (lanes - {key}), acq, dc, dc_pend
    if op == "v_readlane_b32" and len(ops) >= 3 and sregs(ops[0]) and vregs(ops[1]) and ops[2].isdigit():
        d = set(sregs(ops[0]))
        ok = (vregs(ops[1])[0], int(ops[2])) in lanes
        return (k | d) if ok else (k - d), lanes, acq, dc, dc_pend
    if ops and vregs(ops[0]) and op.startswith("v_"):
        dv = set(vregs(ops[0]))
        # A carry-out (v_add_co_u32 v13, s2, ...) also writes its scalar destination.
        ds = set(sregs(ops[1])) if "_co_" in op and len(ops) > 1 else set()
        return k - ds, {x for x in lanes if x[0] not in dv}, acq, dc, dc_pend
    if ops and sregs(ops[0]) and not op.startswith(("s_cmp", "s_bitcmp", "s_wait", "s_cbranch")):
        d = set(sregs(ops[0]))
        ds = set()  # scalar _co_ ops carry into scc, not a register
        srcs = ops[1:]

        def kn(t):
            r = sregs(t)
            return (r and all(x in k for x in r)) or imm(t)
        derived = False
        if op in ("s_mov_b64", "s_mov_b32") and srcs:
            derived = kn(srcs[0])
        elif op in ("s_add_nc_u64", "s_add_u32", "s_add_co_u32", "s_add_nc_u32", "s_add_co_ci_u32",
                    "s_addc_u32") and len(srcs) >= 2:
            derived = kn(srcs[0]) and kn(srcs[1])
        elif op in ("s_sub_b32", "s_sub_b64", "s_sub_nc_u32", "s_sub_co_u32", "s_sub_nc_u64") and len(srcs) >= 2:
            # base - (immediate or known): stays a kernarg-segment address
            derived = kn(srcs[0]) and (imm(srcs[1]) or kn(srcs[1]))
        elif op in ("s_or_b32", "s_and_b32", "s_or_b64", "s_and_b64") and len(srcs) >= 2:
            # e.g. `s_or_b32 s36, s0, 8` / `s_mov_b32 s37, s1`: the compiler builds a
            # kernarg-segment field address by OR-ing the low word's offset bit. One side
            # must be the known segment address and the other an immediate (or known):
            # an arbitrary register on either side could point anywhere.
            derived = (kn(srcs[0]) and (imm(srcs[1]) or kn(srcs[1]))) or \
                      (kn(srcs[1]) and (imm(srcs[0]) or kn(srcs[0])))
        elif op in ("s_cselect_b32", "s_cselect_b64") and len(srcs) >= 2:
            derived = kn(srcs[0]) and kn(srcs[1])
        if derived:
            return (k | d | ds), lanes, acq, dc, dc_pend
        return (k - d - ds), lanes, acq, dc, dc_pend
    return k, lanes, acq, dc, dc_pend


def kernarg_pair(meta):
    """The entry SGPR pair holding kernarg_segment_ptr, from the kernel's .amdhsa_kernel
    user-SGPR flags. Per AMDHSA ABI: private_segment_buffer takes 4 SGPRs (s[0:3]),
    dispatch_ptr takes 2, queue_ptr takes 2, then kernarg_segment_ptr starts at the
    next pair. None when absent/unparsed."""
    if not meta.get("kernarg"):
        return None
    return (4 if meta.get("private") else 0) + 2 * sum(
        1 for k in ("dispatch", "queue") if meta.get(k)
    )


def audit(row, lines):
    """Forward dataflow over the kernel's blocks: a register is known at a block's entry only when it is known on
    every path into it, the block is behind the acquire when any path into it is, `dc_after_acq` holds only when
    every path into it has issued and drained K$ invalidation since the acquire (vacuously True before acquire),
    and `dc_pending` holds when every path has issued it (at least one not yet drained)."""
    bs = blocks(lines)
    at = {b[0]: i for i, b in enumerate(bs) if b[0]}
    entry = [None] * len(bs)
    kp = row.get("kernarg_pair")
    entry[0] = (frozenset({kp, kp + 1}) if kp is not None else frozenset({0, 1}), frozenset(), False, True, False)
    work = [0]
    while work:
        i = work.pop()
        st = (set(entry[i][0]), set(entry[i][1]), entry[i][2], entry[i][3], entry[i][4])
        for s in bs[i][1]:
            st = step(st, s, None)
        for t in bs[i][2]:
            j = at.get(t) if isinstance(t, str) else t
            if j is None or j >= len(bs):
                continue
            new = (frozenset(st[0]), frozenset(st[1]), st[2], st[3], st[4])
            old = entry[j]
            if old is not None:
                both_issued = (old[3] or old[4]) and (new[3] or new[4])
                dc = old[3] and new[3]
                new = (old[0] & new[0], old[1] & new[1], old[2] or new[2], dc, both_issued and not dc)
            if new != old:
                entry[j] = new
                work.append(j)
    for i, b in enumerate(bs):
        # A block no edge reaches is checked as if behind the acquire with nothing known and no
        # drained post-acquire s_dcache_inv: the audit may only miss a load by proving it safe.
        st = (set(entry[i][0]), set(entry[i][1]), entry[i][2], entry[i][3], entry[i][4]) if entry[i] is not None else (set(), set(), True, False, False)
        for s in b[1]:
            st = step(st, s, row)


def audit_file(fn):
    """Every chained kernel of one unit's assembly, audited: a row per kernel."""
    cur = None
    rows = []
    bodies = []
    body = []
    metas = {}
    meta_name = None
    meta = {}
    _usgpr = {"private_segment_buffer": "private", "dispatch_ptr": "dispatch",
              "queue_ptr": "queue", "kernarg_segment_ptr": "kernarg",
              "dispatch_id": "dispatch_id", "private_segment_size": "priv_size"}
    for line in open(fn, errors="replace"):
        km = re.match(r"^\s*\.amdhsa_kernel\s+(\S+)", line)
        if km:
            meta_name = km.group(1)
            meta = {}
            continue
        if line.strip().startswith(".end_amdhsa_kernel"):
            if meta_name is not None:
                metas[meta_name] = meta
            meta_name = None
            meta = {}
            continue
        if meta_name is not None:
            mm = re.match(r"^\s*\.amdhsa_user_sgpr_(\w+)\s+(\d+)", line)
            if mm and mm.group(1) in _usgpr:
                meta[_usgpr[mm.group(1)]] = bool(int(mm.group(2)))
            continue
        m = re.match(r"^(_Z\S+):\s*; @", line)
        if m:
            if cur is not None:
                bodies.append((cur, body))
            cur = None
            body = []
            # Only chained kernels are reported, so only their bodies are walked: the others are most
            # of every unit, and walking them took minutes.
            if "r4dchain" in m.group(1):
                cur = {"name": m.group(1), "dc": 0, "dc_post": 0, "after": 0, "ex": [],
                       "kernarg_pair": None}
                rows.append(cur)
            continue
        if cur is None:
            continue
        s = line.strip()
        if s.startswith(".Lfunc_end"):
            bodies.append((cur, body))
            cur = None
            body = []
            continue
        if s.startswith("s_dcache_inv"):
            cur["dc"] += 1
        body.append(s)
    if cur is not None:
        bodies.append((cur, body))
    for row, b in bodies:
        row["kernarg_pair"] = kernarg_pair(metas.get(row["name"], {}))
        audit(row, b)
    return rows


bad = nk = skip = keep = 0
# One process a unit: the walk is pure Python, and the units are independent. Forked, not the
# default forkserver (Python 3.14): this script is top-level code that a fresh interpreter would rerun.
with cf.ProcessPoolExecutor(J, mp_context=multiprocessing.get_context("fork")) as ex:
    per_file = list(ex.map(audit_file, sorted(sfs)))
for rows in per_file:
    for r in rows:
        if "r4dchain" not in r["name"]:
            continue
        nk += 1
        if r["dc_post"] and not r["after"]:
            keep += 1
            if "--list" in sys.argv:
                print("keeps s_dcache_inv: %-90s scalar loads behind the acquire: %d" % (r["name"][:90], r["after"]))
            continue
        skip += 1
        if r["after"]:
            bad += 1
        print("%s skips post-acq s_dcache_inv: %-80s scalar loads behind the acquire: %d %s" %
              ("BAD" if r["after"] else "ok ", r["name"][:80], r["after"], r["ex"]))
print("chained kernels %d: keep s_dcache_inv %d, skip it %d, of those with a scalar load behind the acquire %d" %
      (nk, keep, skip, bad))
sys.exit(1 if (check and bad) else 0)
