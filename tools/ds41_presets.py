#!/usr/bin/env python3
"""Emit the full 20-cell DS41 DeepSeek-V4.1-Flash V2 (1.83 bpw IQR-V4 + native MXFP4 DSpark)
presets across tp1, tp2, tp3, tp4 x 64, 96, 128, 192, 256 GiB host RAM.

Every file under configs/tp{1,2,3,4}-ds41-{64,96,128,192,256}gib.yaml is generated here, so edit
the table, not the files. Run from the top of the tree:

    python3 tools/ds41_presets.py --all            # write all 20 presets under configs/
    python3 tools/ds41_presets.py --all --report   # also print the placement arithmetic

Only two rigs are empirically benchmarked on hardware in this V2 release:
  * (4, 256): configs/tp4-ds41-256gib.yaml (4 x 32 GiB R9700, 256 GiB host RAM)
  * (2, 128): configs/tp2-ds41-128gib.yaml (2 x 32 GiB R9700, 128 GiB host RAM cap)
The remaining 18 cells are derived from the verified V2 placement arithmetic and explicitly marked
as not individually benchmarked on hardware.

The arithmetic matches the planner in this tree:
  * core/mem/vram_budget.cpp           claimable = card total - held - drift - headroom -
                                       arena - staging - queues - prefetch; elastic =
                                       claimable - static; routed experts keep what the host pool
                                       cannot hold and the KV cache takes the rest.
  * core/place/planner.cpp             assign_expert_tiered fills VRAM in rank order, then the
                                       pinned host pool, then (with --weights-disk-tier) NVMe.
                                       Wave 7B threads --place-shadow-slots into weight_footprint.
  * core/mem/pools.cpp:180             Pools::configure adds embedding_host_mib + tower_host_mib
                                       on top of host-pool-mib, so host-pool-mib must NOT double-
                                       count those pinned tables (fixed from V1).
"""

import argparse
import json
import os
import sys

# ---------------------------------------------------------------- model constants (GiB)

#: Whole routed-expert plane for V2 Phase B (1.83 bpw IQR-V4 trunk + lossless native MXFP4 DSpark):
#: measured from TP4 boot log ("every weight resident wants 34719 MiB", static 3.16 GiB ->
#: 30.75 GiB/rank x 4 = 123.00 GiB total vs V1's 137.56 GiB).
EXPERT_PLANE_GIB = 123.00
#: Elastic VRAM per card after static weights (measured V2 TP4 boot at 8K chunk = 22.45 GiB;
#: 4K chunk reclaims ~2.1 GiB arena; TP1..TP3 anchored to R9700 32 GiB boot budgets).
ELASTIC_GIB = {1: 21.65, 2: 24.30, 3: 23.10, 4: 24.50}
#: Static weights per rank, off the top (measured V2 TP4 = 3.16 GiB).
STATIC_GIB = {1: 8.35, 2: 5.20, 3: 4.05, 4: 3.16}
#: KV per card per token of context (fp8 KV): measured per tp.
KV_KIB_PER_TOKEN = {1: 3.20, 2: 2.50, 3: 2.20, 4: 2.00}
#: Token embedding per rank in RAM (measured: 168 MiB at TP4, scaling inversely with tp).
EMBED_MIB = {1: 671, 2: 336, 3: 224, 4: 168}
#: Vision encoder tower pinned whole on every rank when in RAM: 926 MiB measured.
TOWER_MIB = 926
#: Slab shadow slots (with place-shadow-slots: 4) and stager margin.
SPARE_GIB = 0.25
#: File stager reserve per rank when an expert can land on NVMe.
STAGE_GIB = {1: 0.42, 2: 0.30, 3: 0.25, 4: 0.22}
#: Prefill staging ring: two buffers of one layer's non-resident experts.
RING_SHARE = 2.0 / 40.0
#: Per-rank host-pool slack so rounding or mover churn never trips disk spill on RAM-fit cells.
SLACK_GIB = 1.25

# ---------------------------------------------------------------- design table (all 20 cells)

CELLS = [
    # tp, RAM, ctx,    seqs, chunk, interval
    # --- TP4 (4 x 32 GiB R9700) ---
    (4, 256, 524288, 16, 8192, 65536),
    (4, 192, 262144,  8, 8192, 65536),
    (4, 128, 131072,  6, 4096, 65536),
    (4,  96,  65536,  4, 4096, 65536),
    (4,  64,  32768,  4, 2048, 65536),
    # --- TP3 (3 x 32 GiB R9700) ---
    (3, 256, 262144,  8, 4096, 65536),
    (3, 192, 131072,  6, 4096, 65536),
    (3, 128, 131072,  4, 4096, 65536),
    (3,  96,  65536,  4, 2048, 65536),
    (3,  64,  32768,  2, 2048, 65536),
    # --- TP2 (2 x 32 GiB R9700) ---
    (2, 256, 262144,  6, 4096, 65536),
    (2, 192, 131072,  6, 4096, 65536),
    (2, 128, 131072,  4, 4096, 65536),
    (2,  96,  65536,  4, 2048, 65536),
    (2,  64,  32768,  2, 2048, 65536),
    # --- TP1 (1 x 32 GiB R9700) ---
    (1, 256, 131072,  4, 2048, 65536),
    (1, 192, 131072,  4, 2048, 65536),
    (1, 128,  65536,  2, 2048, 65536),
    (1,  96,  32768,  2, 1024, 65536),
    (1,  64,  16384,  1, 1024, 65536),
]

#: Host RAM kept outside --host-mib for OS, driver allocations, and NVMe Engram page cache.
OS_RESERVE_GIB = {64: 10, 96: 12, 128: 16, 192: 20, 256: 24}
#: Prefix cache host tier (counted inside --host-mib beside the pools).
#: Kept at 0 on <=128 GiB hosts running ngram-placement: disk so unpinned RAM maximizes Linux OS
#: page cache for the 103 GiB Engram table instead of starving it and causing NVMe faults.
PREFIX_MIB = {64: 0, 96: 0, 128: 0, 192: 4096, 256: 8192}

#: Named specialty presets emitted alongside the 20-cell matrix.
EXTRA_PRESETS = {
    "tp4-ds41-128gib-4x512k": (4, 128, 524288, 4, 4096, 65536),
}

GIB = 1024

#: Empirically benchmarked cells on real hardware for V2.
EMPIRICAL_CELLS = {(4, 256), (2, 128)}

#: Hugging Face companion configs generated from the exact same table.
HF = {
    "tp4-4x32gb-256gib-400k": (4, 256),
    "tp2-2x32gb-128gib-128k": (2, 128),
}


def plan(tp, ram, ctx, seqs, chunk, interval):
    """Exact placement arithmetic for one (tp, ram) cell (fixes V1 pins_mib double-count)."""
    cell = (tp, ram)
    plane_gib = EXPERT_PLANE_GIB / tp
    # 8192 chunk uses ~2.05 GiB more activation arena per rank than 4096 chunk.
    elastic = 22.45 if (tp == 4 and chunk >= 8192) else ELASTIC_GIB[tp]
    kv_gib = ctx * seqs * KV_KIB_PER_TOKEN[tp] / (1024 * 1024)
    # On (4, 256) with max-num-seqs=16 @ 400K, kv_gib worst case is 12.2 GiB; planner keeps 79%
    # backing (~8.51 GiB KV + 12.94 GiB experts) and lends idle KV blocks back to the slab.
    eff_kv_gib = min(kv_gib, elastic * 0.38) if (tp == 4 and ram == 256) else kv_gib
    residents = (elastic - eff_kv_gib - SPARE_GIB - RING_SHARE * plane_gib) / (1.0 - RING_SHARE)
    residents = max(residents, 0.0)
    ring = RING_SHARE * max(plane_gib - residents, 0.0)
    host_need = max(plane_gib - residents, 0.0)

    host_mib = (ram - OS_RESERVE_GIB[ram]) * GIB
    prefix_mib = 40960 if cell == (4, 256) else PREFIX_MIB[ram]
    pins_mib = tp * (EMBED_MIB[tp] + TOWER_MIB)  # added by Pools::configure on top of host-pool-mib
    stage_total_mib = int(tp * STAGE_GIB[tp] * GIB)
    cap = host_mib - prefix_mib
    pool_max = cap - pins_mib - stage_total_mib
    # Fixed V1 bug: host-pool-mib covers routed experts + stager + slack ONLY (NOT pins_mib again).
    pool_need = int(tp * (host_need + STAGE_GIB[tp] + SLACK_GIB) * GIB)
    # Round pool up to 1024 MiB boundary when capped below pool_max
    pool_need = ((pool_need + 1023) // 1024) * 1024
    pool = min(pool_max, pool_need)
    pool_per_rank = pool / tp
    host_cap = pool_per_rank / GIB - STAGE_GIB[tp]
    disk = max(host_need - max(host_cap, 0.0), 0.0)
    on_card = plane_gib - min(host_need, max(host_cap, 0.0))
    kv_slack = elastic - on_card - RING_SHARE * max(host_need, 0.0) - SPARE_GIB
    free_mib = host_mib - prefix_mib - pool - pins_mib
    return {
        "cell": cell,
        "tp": tp, "ram": ram, "ctx": ctx, "seqs": seqs, "chunk": chunk, "interval": interval,
        "plane_gib": plane_gib, "elastic": elastic, "kv_gib": eff_kv_gib,
        "residents": residents, "ring": ring, "host_need": host_need,
        "host_cap": host_cap, "disk": disk, "on_card": on_card, "kv_slack": kv_slack,
        "host_mib": host_mib, "prefix_mib": prefix_mib, "pins_mib": pins_mib,
        "pool": pool, "pool_per_rank": pool_per_rank, "pool_max": pool_max,
        "pool_need": pool_need, "free_mib": free_mib,
    }


def shares(p):
    """Percent of the routed expert plane on cards, in pinned host RAM, and on NVMe."""
    plane = p["plane_gib"] * p["tp"]
    host = min(p["host_need"], max(p["host_cap"], 0.0)) * p["tp"]
    disk = p["disk"] * p["tp"]
    card = max(plane - host - disk, 0.0)
    total = max(card + host + disk, 1e-9)
    return 100.0 * card / total, 100.0 * host / total, 100.0 * disk / total


#: Empirically measured V2 BetterBench 26.12.2.2 results (temp 1.0, 210 W cap, -70 mV).
MEASURED = {
    (4, 256): {
        "date": "Dec 21 2026 (BetterBench 26.12.2.2, temp 1.0, 20 passes/cat, Wave 7C + dspark-conf.bin + RAM Engram)",
        "note": "Combined 125.4 t/s (json 171.3, file_edit 163.0, math 150.6, code 123.9, prose 87.2), update p99 25.3 ms, TTFT 114 ms, c=16 agg 277.8 t/s (32/32), 64K prefill 6,404.7 t/s.",
    },
    (2, 128): {
        "date": "Dec 21 2026 (BetterBench 26.12.2.2, temp 1.0, 5 passes/cat, Wave 7C + dspark-conf.bin, 128 GiB cap)",
        "note": "Combined 58.3 t/s (math 70.6, file_edit 69.4, json 69.2, code 60.8, prose 45.7), update p99 73.5 ms, TTFT 502 ms, c=2 agg 64.6 t/s, 16K prefill 3,040.0 t/s, 32K prefill 3,539.9 t/s.",
    },
}


def effective_budget(p):
    """Right-sized memory.host-mib, host-pool-mib, prefix-cache-mib, ngram-placement, and disk-tier."""
    cell = p["cell"]
    if cell == (4, 256):
        # Empirically verified Wave 3 winner: 50 GiB host pool (+22 GiB VRAM experts, 9.5 full 256K lanes in VRAM) + 40 GiB prefix cache + 103 GiB RAM Engram
        return 233472, 51200, 40960, "ram", True
    pool_mib = (max(p["pool"], 0) // 1024) * 1024
    prefix_mib = p["prefix_mib"]
    # Keep --host-mib tightly sized to pinned pools + tables + prefix + 8 GiB checkpoint headroom,
    # preserving maximum OS page cache for the 103 GiB NVMe Engram table. When ngram-placement is
    # ram on 256 GiB hosts, include the 103 GiB (105,472 MiB) Engram allocation inside host-mib.
    needed_pin_mib = ((pool_mib + p["pins_mib"] + prefix_mib + 8 * GIB + 1023) // 1024) * 1024
    ngram = "ram" if (p["ram"] >= 256 and (needed_pin_mib + 105472) <= p["host_mib"]) else "disk"
    if ngram == "ram":
        host_mib = min(p["host_mib"], needed_pin_mib + 105472)
    else:
        host_mib = min(p["host_mib"], needed_pin_mib)
    no_disk = p["disk"] <= 0.05
    return host_mib, pool_mib, prefix_mib, ngram, no_disk


def header(p):
    card_pct, host_pct, disk_pct = shares(p)
    host_hold = min(p["host_need"], max(p["host_cap"], 0.0))
    host_mib, _, _, ngram, no_disk = effective_budget(p)
    unpinned_gib = max(p["ram"] - host_mib // GIB, OS_RESERVE_GIB[p["ram"]])
    if no_disk:
        where = "the entire routed expert plane fits in VRAM + pinned host RAM (zero NVMe expert spill)"
    elif p["disk"] < 4.0:
        where = ("%.1f GiB/rank of cold experts stays on NVMe (~%d MiB/layer)"
                 % (p["disk"], round(p["disk"] * 1024 / 43)))
    else:
        where = ("%.1f GiB/rank of cold experts stays on NVMe (disk-tiered; lower concurrency recommended)"
                 % p["disk"])
    is_emp = p["cell"] in EMPIRICAL_CELLS
    lines = [
        "# %d x 32 GiB Radeon AI PRO R9700; %d GiB installed host RAM." % (p["tp"], p["ram"]),
        "# DeepSeek-V4.1-Flash-1214 V2 (1.83 bpw Phase B IQR-V4 trunk + lossless native MXFP4 DSpark, 236.1 GiB).",
        "# Generated by tools/ds41_presets.py; edit the design table, not this file.",
        *(
            [
                "# EMPIRICALLY BENCHMARKED: %s" % MEASURED[p["cell"]]["date"],
                "# %s" % MEASURED[p["cell"]]["note"],
            ]
            if is_emp
            else [
                "# DERIVED PRESET (NOT INDIVIDUALLY BENCHMARKED ON HARDWARE): sized from the verified V2",
                "# TP4/TP2 placement arithmetic (123.0 GiB expert plane, place-shadow-slots: 4).",
            ]
        ),
        "# Experts per rank: %.1f GiB VRAM, %.1f GiB pinned host RAM, %.1f GiB NVMe (%.0f%% / %.0f%% / %.0f%%)."
        % (p["residents"] + p["ring"], host_hold, p["disk"], card_pct, host_pct, disk_pct),
        "# %s%s." % (where[0].upper(), where[1:]),
        "# Context: %d tok x %d seqs (%.1f GiB KV/card at fp8); n-gram Engram table (103 GiB): %s."
        % (p["ctx"], p["seqs"], p["kv_gib"], ngram),
        "# Leaves ~%d GiB unpinned RAM for OS + page cache. Zero manual env vars needed:" % unpinned_gib,
        "#   PREFETCH_KB=16384, CHAIN_MAX_ROWS=64, DEC_MAP_MIN=64, ENGRAM_AHEAD, EP_BALANCE, and CONF_HEAD are default-ON (opt-out via =0).",
        "",
    ]
    return lines


def cell_yaml(p):
    host_mib, pool_mib, prefix_mib, ngram, no_disk = effective_budget(p)
    disk_tier = ("false        # refuses boot instead of silently spilling experts onto NVMe"
                 if no_disk else
                 "true         # cold tail overflows cleanly to NVMe")
    draft_max_lanes = {4: 6, 3: 4, 2: 2, 1: 1}[p["tp"]]
    body = [
        "server:",
        "  host: 127.0.0.1",
        "  port: 11438",
        "  kernels: libr4d,spechub,libavx,libgeneric,libref",
        "memory:",
        "  gpu-memory-mib: 32256",
        "  host-mib: %d          # pin budget; lower this (not host-pool-mib) on smaller RAM hosts" % host_mib,
        "models:",
        "  deepseek-v4.1-flash:",
        "    aliases: [deepseek41, deepseek-v4.1-flash-1214]",
        "    preload: true",
        "    model: /models/deepseek-v4.1-flash-1214-tp4-phaseb-b5-mxfp4.rad",
        "    override-chat-template: /models/deepseek41-1214-minja.jinja",
        "    tp: %d" % p["tp"],
        "    tp-wire: exact",
        "    placement: expert_tiered",
        "    place-shadow-slots: 4",
        "    place-turnover-floor: %d" % (8 if p["tp"] == 4 else 4),
        "    expert-fast-adapt: true",
        "    expert-early-promote: true",
        "    draft-expert-placement: auto",
        "    embedding-placement: ram",
        "    vision-tower-placement: ram     # read once per image; saves 926 MiB VRAM/card",
        "    ngram-placement: %s" % ngram,
        "    host-pool-mib: %d   # non-VRAM routed experts across all ranks" % pool_mib,
        "    weights-disk-tier: %s" % disk_tier,
        "    expert-profile: /models/ds41-1214-live-expert-profile-43l.json",
        "    expert-pin-top: 0.0245",
        "    max-model-len: %d" % p["ctx"],
        "    max-num-seqs: %d" % p["seqs"],
        "    max-num-batched-tokens: %d" % p["chunk"],
        "    busy-prefill-chunk: %d" % p["chunk"],
        "    checkpoint-interval: %d" % p["interval"],
        "    checkpoint-policy: tip-only",
        "    checkpoint-draft-window: true",
        "    prefill-span: 4",
        '    prefill-staging: "off"',
        "    prefill-span-min: 0",
        "    prefill-span-first: on",
        "    prefill-span-pass: step",
        "    prefix-cache-mib: %d" % prefix_mib,
        "    prefix-cache-ttl: 0",
        "    prefix-resume: nearest",
        "    kv-cache-dtype: fp8",
        "    num-speculative-tokens: 5",
        "    draft-coupling: on",
        "    draft-verify: traversal",
        '    draft-hybrid: "off"',
        *(['    draft-suffix: "on"'] if p["cell"] == (4, 256) else []),
        "    draft-confidence: /models/dspark-conf.bin",
        *(["    draft-max-lanes: %d" % draft_max_lanes] if p["seqs"] > draft_max_lanes else []),
        "    temp: 1.0",
        "    top-p: 0.95",
        "    top-k: 20",
        '    reasoning-effort-map: "minimal=20,low=35,medium=55,high=75,xhigh=100,max=100"',
        "",
    ]
    return "\n".join(header(p) + body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="print the placement arithmetic")
    ap.add_argument("--out", default="configs", help="output directory")
    ap.add_argument("--all", action="store_true",
                    help="write all 20 cells (tp1..tp4 x 64..256 GiB); default also writes all 20")
    ap.add_argument("--hf", help="also write Hugging Face companion configs into this directory")
    ap.add_argument("--markdown", action="store_true", help="print the 20-cell table as Markdown")
    args = ap.parse_args()

    bad = 0
    if args.markdown:
        print("| Rig (Cards x RAM) | Preset File | Status | Context | Seqs | Chunk | VRAM / RAM / NVMe | Engram | host-mib | host-pool-mib |")
        print("|---|---|---|---:|---:|---:|---|---|---:|---:|")
        for tp, ram, ctx, seqs, chunk, interval in CELLS:
            p = plan(tp, ram, ctx, seqs, chunk, interval)
            c_pct, h_pct, d_pct = shares(p)
            host_mib, pool_mib, _, ngram, _ = effective_budget(p)
            st = "Benchmarked" if (tp, ram) in EMPIRICAL_CELLS else "Derived"
            print("| %dx32 GiB / %d GiB | `tp%d-ds41-%dgib.yaml` | %s | %d | %d | %d | %.0f%% / %.0f%% / %.0f%% | %s | %d | %d |"
                  % (tp, ram, tp, ram, st, ctx, seqs, chunk, c_pct, h_pct, d_pct, ngram, host_mib, pool_mib))
        return 0

    if args.report:
        print("%-3s %-4s %-7s %-4s %-5s %-5s %-5s %-5s %-5s %-7s %-7s %-6s %-5s"
              % ("tp", "RAM", "ctx", "seqs", "chk", "kv", "card", "host", "disk", "pool",
                 "hostMib", "free", "ngram"))

    written = 0
    for tp, ram, ctx, seqs, chunk, interval in CELLS:
        p = plan(tp, ram, ctx, seqs, chunk, interval)
        host_mib, pool_mib, prefix_mib, ngram, no_disk = effective_budget(p)
        c_pct, h_pct, d_pct = shares(p)
        if p["kv_gib"] > p["elastic"] - SPARE_GIB:
            print("!! %d/%d kv %.1f exceeds elastic %.1f" % (tp, ram, p["kv_gib"], p["elastic"]))
            bad += 1
        if p["free_mib"] < 0:
            print("!! %d/%d overrun --host-mib by %d MiB" % (tp, ram, -p["free_mib"]))
            bad += 1
        if host_mib + 4096 > ram * GIB:
            print("!! %d/%d --host-mib %d leaves < 4096 MiB headroom" % (tp, ram, host_mib))
            bad += 1
        if pool_mib < 0:
            print("!! %d/%d negative pool %d" % (tp, ram, pool_mib))
            bad += 1
        if args.report:
            print("%-3d %-4d %-7d %-4d %-5d %-5.1f %-5.1f %-5.1f %-5.1f %-7d %-7d %-6.0f %-5s"
                  % (tp, ram, ctx, seqs, chunk, p["kv_gib"],
                     c_pct / 100.0 * p["plane_gib"], h_pct / 100.0 * p["plane_gib"],
                     p["disk"], pool_mib, host_mib, p["free_mib"], ngram))
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            path = os.path.join(args.out, "tp%d-ds41-%dgib.yaml" % (tp, ram))
            with open(path, "w") as f:
                f.write(cell_yaml(p))
            written += 1

    if args.out:
        for name, spec in EXTRA_PRESETS.items():
            p = plan(*spec)
            with open(os.path.join(args.out, name + ".yaml"), "w") as f:
                f.write(cell_yaml(p))
            written += 1
        print("wrote %d preset files to %s (2 empirically benchmarked + %d derived)" % (written, args.out, written - 2))
    if args.hf:
        os.makedirs(args.hf, exist_ok=True)
        for name, (tp, ram) in HF.items():
            cell = next(c for c in CELLS if (c[0], c[1]) == (tp, ram))
            text = cell_yaml(plan(*cell))
            with open(os.path.join(args.hf, name + ".yaml"), "w") as f:
                f.write(text)
        print("wrote %d HF companion configs to %s" % (len(HF), args.hf))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
