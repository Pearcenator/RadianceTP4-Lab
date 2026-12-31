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
import hashlib, json, sys, os, re, shlex, shutil, struct, subprocess, tempfile, multiprocessing, concurrent.futures as cf

LABEL = re.compile(r"^(\.LBB\w+):")
FALL = re.compile(r"^; %bb\.\d+:")
BRANCH = re.compile(r"^s_(c?branch)\w*\s+(\.LBB\w+)")
OBJ_FUNC = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
OBJ_INSN = re.compile(r"^\s*(.*?)\s*//\s*([0-9a-fA-F]+):\s*([0-9a-fA-F ]+?)(?:\s+<([^>]+)>)?\s*$")
OBJ_BRANCH = re.compile(r"^s_(c?branch)\w*\b")
_SCAN_DIRS = (
    "/libr4d/",
    "/libgeneric/",
    "/core/device/",
    "/core/sched/",
    "/core/runtime/",
    "/plugin/spechub/",
)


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


def asm_path(out_dir, src_file):
    """Unique assembly path for `src_file` so units with identical basenames never collide."""
    tag = hashlib.sha1(src_file.encode()).hexdigest()[:8]
    return os.path.join(out_dir, f"{os.path.basename(src_file)}.{tag}.s")


def run(e, out_dir, argv):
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
    s = asm_path(out_dir, e["file"])
    o += shlex.split(os.environ.get("AUDIT_FLAGS", ""))
    if "--reuse" in argv and os.path.exists(s):
        return (e["file"], s)
    if "--fresh" not in argv and not os.environ.get("AUDIT_FLAGS") and fresh(e, s):
        return (e["file"], s)
    o = [x for x in o if x != e["file"]] + ["--offload-device-only", "-S", "-o", s, e["file"]]
    r = subprocess.run(o, cwd=e["directory"], capture_output=True, text=True)
    if r.returncode:
        print("FAIL", e["file"], r.stderr[-400:], file=sys.stderr)
        return (e["file"], None)
    return (e["file"], s)


def vregs(t):
    """The vector registers an operand names, [] for anything else."""
    m = re.fullmatch(r"v\[(\d+):(\d+)\]", t)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    m = re.fullmatch(r"v(\d+)", t)
    return [int(m.group(1))] if m else []


def _parse_imm(t):
    """Parse an integer immediate or llvm-objdump `lit(...)` constant, or None."""
    s = t.strip()
    m = re.fullmatch(r"lit\((.+)\)", s)
    if m:
        s = m.group(1).strip()
    if re.fullmatch(r"-?(0x[0-9a-fA-F]+|\d+)", s) is None:
        return None
    try:
        return int(s, 0)
    except ValueError:
        return None


def imm(t):
    return _parse_imm(t) is not None


def _parse_scratch_off(tok):
    """Static byte offset for a `scratch_{load,store}_b32` saddr operand (`off [offset:N ...]`),
    or None when saddr is a dynamic register."""
    parts = tok.strip().split()
    if not parts or parts[0] != "off":
        return None
    off = 0
    for p in parts[1:]:
        if p.startswith("offset:"):
            try:
                off = int(p[7:], 0)
            except ValueError:
                return None
    return off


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
    """One instruction's effect on (known scalar registers, known spill lanes, known scratch spill
    slots, acquired, dc_after_acq, dc_pending, exec_all): known means holding the kernel argument
    segment pointer, an address derived from it, a value read back from it in the registers, a
    spill lane, or an all-lanes-active private scratch spill slot, or a literal.
    `dc_after_acq` and `dc_pending` both reset False on every DEV/SYS `global_inv`. A post-acquire
    `s_dcache_inv` sets `dc_pending=True` (and `dc_after_acq=False`), and `dc_after_acq` becomes
    True only once `s_wait_kmcnt 0x0` (or `s_waitcnt lgkmcnt(0)`) drains it, per
    libr4d/r4d_chain.h. A pre-poll `r4d_chain_flush_scalar()` never masks a stale K$ hazard.
    A scalar load behind the acquire without a drained post-acquire `s_dcache_inv` whose base is
    not known counts against `row`."""
    k, lanes, scratch, acq, dc, dc_pend, exec_all = st
    s_clean = s.split(";", 1)[0].strip()
    if not s_clean:
        return st
    parts = s_clean.split(None, 1)
    op = parts[0]
    ops = [o.strip() for o in parts[1].split(",")] if len(parts) > 1 else []

    next_exec = exec_all
    if op in ("s_or_saveexec_b32", "s_or_saveexec_b64") and len(ops) >= 2 and _parse_imm(ops[1]) == -1:
        next_exec = True
    elif op in ("s_mov_b32", "s_mov_b64") and len(ops) >= 2 and ops[0] in ("exec", "exec_lo", "exec_hi"):
        next_exec = ops[0] in ("exec", "exec_lo") and _parse_imm(ops[1]) == -1
    elif (op.startswith("v_cmpx") or "saveexec" in op or
          (ops and ops[0] in ("exec", "exec_lo", "exec_hi")) or
          op == "s_endpgm" or op.startswith(("s_branch", "s_cbranch", "s_setpc"))):
        next_exec = False

    if op.startswith("global_inv") and ("SCOPE_DEV" in s_clean or "SCOPE_SYS" in s_clean):
        return k, lanes, scratch, True, False, False, next_exec
    if op.startswith("s_dcache_inv"):
        if acq:
            return k, lanes, scratch, acq, False, True, next_exec
        return k, lanes, scratch, acq, dc, dc_pend, next_exec
    if _drains_kmcnt(op, s_clean, ops):
        if acq and dc_pend:
            if row is not None:
                row["dc_post"] += 1
            return k, lanes, scratch, acq, True, False, next_exec
        return k, lanes, scratch, acq, dc, dc_pend, next_exec
    if op.startswith(("s_load_", "s_buffer_load_")) and len(ops) >= 2:
        base = None if op.startswith("s_buffer") else sregs(ops[1])
        if acq and not dc and not (base and all(r in k for r in base)) and row is not None:
            row["after"] += 1
            if len(row["ex"]) < 2:
                row["ex"].append(s)
        return k - set(sregs(ops[0])), lanes, scratch, acq, dc, dc_pend, next_exec
    if op.startswith(("scratch_store_", "flat_store_")):
        if op == "scratch_store_b32" and len(ops) >= 3 and ops[0] == "off":
            sv = vregs(ops[1])
            off = _parse_scratch_off(ops[2])
            if len(sv) == 1 and off is not None:
                kept = {x for x in scratch if abs(x[0] - off) >= 4}
                if exec_all:
                    kept |= {(off, l) for (v, l) in lanes if v == sv[0]}
                return k, lanes, kept, acq, dc, dc_pend, next_exec
        return k, lanes, set(), acq, dc, dc_pend, next_exec
    if op == "scratch_load_b32" and len(ops) >= 3 and vregs(ops[0]):
        dv = set(vregs(ops[0]))
        kept_lanes = {x for x in lanes if x[0] not in dv}
        if len(dv) == 1 and ops[1] == "off" and exec_all:
            off = _parse_scratch_off(ops[2])
            if off is not None:
                dst_v = next(iter(dv))
                kept_lanes |= {(dst_v, l) for (so, l) in scratch if so == off}
        return k, kept_lanes, scratch, acq, dc, dc_pend, next_exec
    if op.startswith(("scratch_load_", "global_load_", "flat_load_", "ds_load_", "ds_read_",
                      "buffer_load_", "image_")) and ops and vregs(ops[0]):
        dv = set(vregs(ops[0]))
        return k, {x for x in lanes if x[0] not in dv}, scratch, acq, dc, dc_pend, next_exec
    if op == "v_writelane_b32" and len(ops) >= 3 and vregs(ops[0]) and ops[2].isdigit():
        key = (vregs(ops[0])[0], int(ops[2]))
        src = sregs(ops[1])
        ok = (src and all(r in k for r in src)) or imm(ops[1])
        return k, (lanes | {key}) if ok else (lanes - {key}), scratch, acq, dc, dc_pend, next_exec
    if op == "v_readlane_b32" and len(ops) >= 3 and sregs(ops[0]) and vregs(ops[1]) and ops[2].isdigit():
        d = set(sregs(ops[0]))
        ok = (vregs(ops[1])[0], int(ops[2])) in lanes
        return (k | d) if ok else (k - d), lanes, scratch, acq, dc, dc_pend, next_exec
    if ops and vregs(ops[0]) and op.startswith("v_"):
        dv = set(vregs(ops[0]))
        # A carry-out (v_add_co_u32 v13, s2, ...) also writes its scalar destination.
        ds = set(sregs(ops[1])) if "_co_" in op and len(ops) > 1 else set()
        if "::" in s_clean:
            for half in s_clean.split("::")[1:]:
                hp = half.strip().split(None, 1)
                if len(hp) > 1:
                    hops = [o.strip() for o in hp[1].split(",")]
                    if hops:
                        dv.update(vregs(hops[0]))
                        if "_co_" in hp[0] and len(hops) > 1:
                            ds.update(sregs(hops[1]))
        return k - ds, {x for x in lanes if x[0] not in dv}, scratch, acq, dc, dc_pend, next_exec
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
            return (k | d | ds), lanes, scratch, acq, dc, dc_pend, next_exec
        return (k - d - ds), lanes, scratch, acq, dc, dc_pend, next_exec
    return k, lanes, scratch, acq, dc, dc_pend, next_exec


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


def find_llvm_bin(cc):
    """Locate llvm-objcopy / clang-offload-bundler / llvm-objdump beside the build's HIP compiler."""
    dirs = []
    for e in cc:
        if e["file"].endswith(".hip"):
            cmd = shlex.split(e["command"])
            if cmd:
                d = os.path.dirname(os.path.realpath(cmd[0]))
                if d and d not in dirs:
                    dirs.append(d)
                d2 = os.path.dirname(cmd[0])
                if d2 and d2 not in dirs:
                    dirs.append(d2)
            break
    dirs.extend(["/opt/rocm/lib/llvm/bin", "/opt/rocm/llvm/bin"])
    for d in dirs:
        tools = [os.path.join(d, t) for t in ("llvm-objcopy", "clang-offload-bundler", "llvm-objdump")]
        if all(os.path.isfile(t) and os.access(t, os.X_OK) for t in tools):
            return tuple(tools)
    return None


def parse_elf_kernarg_pairs(co_path):
    """Extract AMDHSA entry `kernarg_segment_ptr` SGPR pair per chained kernel from the `.kd`
    kernel descriptors (`llvm::amdhsa::kernel_descriptor_t`) in an ELF64 gfx1201 code object."""
    out = {}
    try:
        with open(co_path, "rb") as fp:
            data = fp.read()
        if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
            return out
        e_shoff, = struct.unpack_from("<Q", data, 40)
        e_shentsize, e_shnum = struct.unpack_from("<HH", data, 58)
        if e_shoff == 0 or e_shentsize < 64:
            return out
        if e_shnum == 0:
            # ELF extended section numbering: sh_size of section 0 holds the count.
            e_shnum = struct.unpack_from("<Q", data, e_shoff + 32)[0]
        if e_shoff + e_shnum * e_shentsize > len(data):
            return out
        shdrs = [struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize)
                 for i in range(e_shnum)]
        symtab = next((s for s in shdrs if s[1] == 2), None)  # SHT_SYMTAB
        if symtab is None or symtab[9] < 24 or symtab[6] >= e_shnum:
            return out
        strtab_off = shdrs[symtab[6]][4]
        entsz = symtab[9]
        n_syms = symtab[5] // entsz
        for i in range(n_syms):
            st_name, _info, _other, st_shndx, st_value, st_size = struct.unpack_from(
                "<IBBHQQ", data, symtab[4] + i * entsz)
            if st_shndx == 0 or st_shndx >= e_shnum or st_size < 58:
                continue
            name_start = strtab_off + st_name
            name_end = data.find(b"\0", name_start)
            if name_end < 0:
                continue
            sname = data[name_start:name_end].decode("utf-8", "replace")
            if not sname.endswith(".kd") or "r4dchain" not in sname:
                continue
            sec = shdrs[st_shndx]
            file_off = sec[4] + (st_value - sec[3])
            if file_off < 0 or file_off + 58 > len(data):
                continue
            # AMDHSA kernel_descriptor_t: offset 56 is uint16_t kernel_code_properties
            # (bit 0=private_segment_buffer, 1=dispatch_ptr, 2=queue_ptr, 3=kernarg_segment_ptr).
            kcp, = struct.unpack_from("<H", data, file_off + 56)
            meta = {
                "private": bool(kcp & 0x1),
                "dispatch": bool(kcp & 0x2),
                "queue": bool(kcp & 0x4),
                "kernarg": bool(kcp & 0x8),
            }
            out[sname[:-3]] = kernarg_pair(meta)
    except (OSError, struct.error):
        pass
    return out


def _resolve_setpc_target(insns, idx):
    """Resolve an LLVM AMDGPU long-branch trampoline ending at `insns[idx]` (`s_setpc_b64 s[R:R+1]`):
    `s_getpc_b64 s[R:R+1]` + (`s_add_co_u32` + `s_add_co_ci_u32`, or `s_add_nc_u64`) + `s_setpc_b64`."""
    _addr, text, _ = insns[idx]
    parts = text.split(None, 1)
    if len(parts) < 2:
        return None
    dst_regs = sregs(parts[1].strip())
    if len(dst_regs) != 2 or dst_regs[1] != dst_regs[0] + 1:
        return None
    rlo, rhi = dst_regs
    lo_add = None
    hi_add = None
    add64 = None
    for k in range(idx - 1, max(-1, idx - 12), -1):
        a_k, t_k, _ = insns[k]
        p = t_k.split(None, 1)
        op = p[0]
        if OBJ_BRANCH.match(t_k) or op in ("s_endpgm", "s_setpc_b64"):
            return None
        ops = [o.strip() for o in p[1].split(",")] if len(p) > 1 else []
        if op == "s_getpc_b64" and ops and sregs(ops[0]) == [rlo, rhi]:
            post_pc = insns[k + 1][0] if k + 1 < len(insns) else a_k + 4
            if add64 is not None:
                return (post_pc + add64) & 0xFFFFFFFFFFFFFFFF
            if lo_add is not None and hi_add is not None:
                off = ((hi_add & 0xFFFFFFFF) << 32) | (lo_add & 0xFFFFFFFF)
                return (post_pc + off) & 0xFFFFFFFFFFFFFFFF
            return None
        if (op in ("s_add_co_u32", "s_add_u32") and len(ops) >= 3 and
                sregs(ops[0]) == [rlo] and sregs(ops[1]) == [rlo]):
            if lo_add is None:
                lo_add = _parse_imm(ops[2])
        elif (op in ("s_add_co_ci_u32", "s_addc_u32") and len(ops) >= 3 and
                sregs(ops[0]) == [rhi] and sregs(ops[1]) == [rhi]):
            if hi_add is None:
                hi_add = _parse_imm(ops[2])
        elif (op == "s_add_nc_u64" and len(ops) >= 3 and
                sregs(ops[0]) == [rlo, rhi] and sregs(ops[1]) == [rlo, rhi]):
            if add64 is None:
                add64 = _parse_imm(ops[2])
        elif ops and not op.startswith(("s_cmp", "s_bitcmp", "s_wait", "s_delay")):
            written = set(sregs(ops[0]))
            if rlo in written or rhi in written:
                return None
    return None


def obj_blocks(insns, func_base):
    """Split disassembled (addr, text, target_addr_or_None) instructions into basic blocks matching
    the assembly CFG representation."""
    if not insns:
        return []
    addr_to_idx = {a: i for i, (a, _, _) in enumerate(insns)}
    setpc_tgts = {}
    leaders = {0}
    for i, (_a, text, tgt) in enumerate(insns):
        op = text.split()[0]
        if op == "s_setpc_b64":
            stgt = _resolve_setpc_target(insns, i)
            if stgt is not None and stgt in addr_to_idx:
                setpc_tgts[i] = stgt
                leaders.add(addr_to_idx[stgt])
        if tgt is not None and tgt in addr_to_idx:
            leaders.add(addr_to_idx[tgt])
        if OBJ_BRANCH.match(text) or op in ("s_endpgm", "s_setpc_b64"):
            if i + 1 < len(insns):
                leaders.add(i + 1)
    sorted_leaders = sorted(leaders)
    idx_to_blk = {idx: bi for bi, idx in enumerate(sorted_leaders)}
    out = []
    for bi, start in enumerate(sorted_leaders):
        end = sorted_leaders[bi + 1] if bi + 1 < len(sorted_leaders) else len(insns)
        body = [insns[k][1] for k in range(start, end)]
        succs = []
        last_addr, last_text, last_tgt = insns[end - 1]
        op = last_text.split()[0]
        bm = OBJ_BRANCH.match(last_text)
        if bm:
            if last_tgt is not None and last_tgt in addr_to_idx:
                succs.append(idx_to_blk[addr_to_idx[last_tgt]])
            if bm.group(1) == "cbranch" and bi + 1 < len(sorted_leaders):
                succs.append(bi + 1)
        elif op == "s_setpc_b64":
            stgt = setpc_tgts.get(end - 1)
            if stgt is not None and stgt in addr_to_idx:
                succs.append(idx_to_blk[addr_to_idx[stgt]])
        elif op != "s_endpgm" and bi + 1 < len(sorted_leaders):
            succs.append(bi + 1)
        out.append([None, body, succs])
    return out


def audit_blocks(row, bs):
    """Forward dataflow over pre-built basic blocks: a register is known at a block's entry only when it is known on
    every path into it, the block is behind the acquire when any path into it is, `dc_after_acq` holds only when
    every path into it has issued and drained K$ invalidation since the acquire (vacuously True before acquire),
    and `dc_pending` holds when every path has issued it (at least one not yet drained)."""
    at = {b[0]: i for i, b in enumerate(bs) if b[0]}
    entry = [None] * len(bs)
    kp = row.get("kernarg_pair")
    entry[0] = (frozenset({kp, kp + 1}) if kp is not None else frozenset({0, 1}),
                frozenset(), frozenset(), False, True, False)
    work = [0]
    while work:
        i = work.pop()
        st = (set(entry[i][0]), set(entry[i][1]), set(entry[i][2]),
              entry[i][3], entry[i][4], entry[i][5], False)
        for s in bs[i][1]:
            st = step(st, s, None)
        for t in bs[i][2]:
            j = at.get(t) if isinstance(t, str) else t
            if j is None or j >= len(bs):
                continue
            new = (frozenset(st[0]), frozenset(st[1]), frozenset(st[2]), st[3], st[4], st[5])
            old = entry[j]
            if old is not None:
                both_issued = (old[4] or old[5]) and (new[4] or new[5])
                dc = old[4] and new[4]
                new = (old[0] & new[0], old[1] & new[1], old[2] & new[2],
                       old[3] or new[3], dc, both_issued and not dc)
            if new != old:
                entry[j] = new
                work.append(j)
    for i, b in enumerate(bs):
        # A block no edge reaches is checked as if behind the acquire with nothing known and no
        # drained post-acquire s_dcache_inv: the audit may only miss a load by proving it safe.
        st = ((set(entry[i][0]), set(entry[i][1]), set(entry[i][2]),
               entry[i][3], entry[i][4], entry[i][5], False)
              if entry[i] is not None else (set(), set(), set(), True, False, False, False))
        for s in b[1]:
            st = step(st, s, row)


def audit(row, lines):
    """Forward dataflow over the kernel's blocks: a register is known at a block's entry only when it is known on
    every path into it, and the block is behind the acquire when any path into it is."""
    bs = blocks(lines)
    if bs:
        audit_blocks(row, bs)


def audit_obj_unit(task):
    """Disassemble a built .hip.o's gfx1201 code object directly and audit every r4dchain kernel.
    Returns (ok, rows) or None if the object cannot be inspected directly and needs clang -S."""
    obj_path, llvm_tools = task
    if not obj_path or not os.path.isfile(obj_path):
        return None
    try:
        with open(obj_path, "rb") as fp:
            if b"r4dchain" not in fp.read():
                return (True, [])
    except OSError:
        return None
    objcopy, bundler, objdump = llvm_tools
    tmp = tempfile.mkdtemp(prefix="rad_csa_")
    try:
        fb = os.path.join(tmp, "fb")
        co = os.path.join(tmp, "co")
        r = subprocess.run([objcopy, "--dump-section", f".hip_fatbin={fb}", obj_path, "/dev/null"],
                           capture_output=True, text=True)
        if r.returncode != 0 or not os.path.isfile(fb):
            return (True, [])
        r = subprocess.run([bundler, "--type=o", f"--input={fb}", "--list"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            return None
        tgt = None
        for line in r.stdout.splitlines():
            t = line.strip()
            if t.endswith("--gfx1201"):
                tgt = t
                break
        if not tgt:
            return (True, [])
        r = subprocess.run([bundler, "--type=o", f"--input={fb}", "--unbundle",
                            f"--targets={tgt}", f"--output={co}"],
                           capture_output=True, text=True)
        if r.returncode != 0 or not os.path.isfile(co):
            return None
        kernarg_pairs = parse_elf_kernarg_pairs(co)
        r = subprocess.run([objdump, "-d", "--mcpu=gfx1201", co],
                           capture_output=True, text=True, errors="replace")
        if r.returncode != 0:
            return None
        rows = []
        cur = None
        cur_base = 0
        insns = []
        for line in r.stdout.splitlines():
            fm = OBJ_FUNC.match(line)
            if fm:
                if cur is not None:
                    audit_blocks(cur, obj_blocks(insns, cur_base))
                cur = None
                insns = []
                sym = fm.group(2)
                if "r4dchain" in sym and sym.startswith("_Z"):
                    cur = {"name": sym, "dc": 0, "dc_post": 0, "after": 0, "ex": [],
                           "kernarg_pair": kernarg_pairs.get(sym)}
                    cur_base = int(fm.group(1), 16)
                    rows.append(cur)
                continue
            if cur is None:
                continue
            im = OBJ_INSN.match(line)
            if not im:
                continue
            text = im.group(1).strip()
            if not text:
                continue
            addr = int(im.group(2), 16)
            tgt_addr = None
            sym_ref = im.group(4)
            if sym_ref:
                if "+0x" in sym_ref:
                    base_sym, off_hex = sym_ref.rsplit("+0x", 1)
                    if base_sym == cur["name"]:
                        tgt_addr = cur_base + int(off_hex, 16)
                elif sym_ref == cur["name"]:
                    tgt_addr = cur_base
            if text.startswith("s_dcache_inv"):
                cur["dc"] += 1
            insns.append((addr, text, tgt_addr))
        if cur is not None:
            audit_blocks(cur, obj_blocks(insns, cur_base))
        return (True, rows)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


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


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    args = [a for a in argv if not a.startswith("--")]
    if len(args) < 2:
        print("usage: chain_scalar_audit.py BUILD_DIR OUT_DIR [--check] [--list] [--reuse] [--fresh]",
              file=sys.stderr)
        return 2
    bd, out_dir = os.path.abspath(args[0]), os.path.abspath(args[1])
    check = "--check" in argv
    os.makedirs(out_dir, exist_ok=True)
    # Compile and walk J units at a time: the cores this process may use, at most 24 (CMake passes
    # the same figure as J and as the test's PROCESSORS). Each compile is a whole libr4d unit,
    # minutes for the largest, so a fixed 24 would overload a smaller machine.
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    J = max(1, int(os.environ.get("J") or min(24, cpus)))
    with open(os.path.join(bd, "compile_commands.json")) as fp:
        cc = json.load(fp)
    units = [e for e in cc if e["file"].endswith(".hip") and
             any(d in e["file"] for d in _SCAN_DIRS)]

    sfs = []
    compile_fails = 0
    per_file = []
    use_obj = ("--fresh" not in argv and "--reuse" not in argv and not os.environ.get("AUDIT_FLAGS"))
    llvm_tools = find_llvm_bin(cc) if use_obj else None
    fallback_units = []
    if units and llvm_tools is not None:
        tasks = [(os.path.join(e["directory"], e["output"]) if e.get("output") else "", llvm_tools)
                 for e in units]
        with cf.ProcessPoolExecutor(J, mp_context=multiprocessing.get_context("fork")) as ex:
            obj_res = list(ex.map(audit_obj_unit, tasks))
        for e, res in zip(units, obj_res):
            if res is None:
                fallback_units.append(e)
            else:
                per_file.append(res[1])
    else:
        fallback_units = units

    if fallback_units:
        with cf.ThreadPoolExecutor(J) as ex:
            results = list(ex.map(lambda e: run(e, out_dir, argv), fallback_units))
        for _src, s in results:
            if s is None:
                compile_fails += 1
            else:
                sfs.append(s)

    bad = nk = skip = keep = 0
    if sfs:
        # One process a unit: the walk is pure Python, and the units are independent.
        with cf.ProcessPoolExecutor(J, mp_context=multiprocessing.get_context("fork")) as ex:
            per_file.extend(ex.map(audit_file, sorted(sfs)))
    for rows in per_file:
        for r in rows:
            if "r4dchain" not in r["name"]:
                continue
            nk += 1
            if r["dc_post"] and not r["after"]:
                keep += 1
                if "--list" in argv:
                    print("keeps s_dcache_inv: %-90s scalar loads behind the acquire: %d" %
                          (r["name"][:90], r["after"]))
                continue
            skip += 1
            if r["after"]:
                bad += 1
            print("%s skips post-acq s_dcache_inv: %-80s scalar loads behind the acquire: %d %s" %
                  ("BAD" if r["after"] else "ok ", r["name"][:80], r["after"], r["ex"]))
    print("chained kernels %d: keep s_dcache_inv %d, skip it %d, of those with a scalar load behind the acquire %d" %
          (nk, keep, skip, bad))
    if compile_fails:
        print(f"chain_scalar_audit: {compile_fails} unit(s) failed to compile", file=sys.stderr)
    has_r4d = any("/libr4d/" in e["file"] for e in units)
    if check and has_r4d and nk == 0:
        print("chain_scalar_audit: 0 chained kernels audited across libr4d units", file=sys.stderr)
    if check and (bad or compile_fails or (has_r4d and nk == 0)):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
