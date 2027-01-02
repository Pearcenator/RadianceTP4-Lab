#!/usr/bin/env python3
"""Emit the full 20-cell DS41 DeepSeek-V4.1-Flash presets across tp1, tp2, tp3, tp4 x 64, 96,
128, 192, 256 GiB host RAM for both V2 (1.83 bpw) and V3 (3.19 bpw Flagship / 2.80 bpw Compact /
2.44 bpw Ultra-Compact, lossless 188.83 GiB FP8 Engram + lossless native MXFP4 DSpark).

Every file under configs/tp{1,2,3,4}-ds41-{64,96,128,192,256}gib.yaml is generated here, so edit
the table, not the files. Run from the top of the tree:

    python3 tools/ds41_presets.py --all                    # write all 20 V2 presets (default)
    python3 tools/ds41_presets.py --v3 --all --report      # V3 Flagship (208.57 GiB plane)
    python3 tools/ds41_presets.py --profile v3-compact --all --report   # V3 Compact (179.70 GiB)
    python3 tools/ds41_presets.py --profile v3-compact-157 --all --report

V3 sizing invariants (avoiding RAD_E_NOMEM / host OOM on boot):
  * V3 keeps the full lossless 188.83 GiB FP8 Engram table, so `ngram-placement: disk` is enforced
    across ALL host RAM tiers including 256 GiB.
  * `prefix-cache-mib` is 8192..16384 on 256 GiB hosts and 0 on <= 192 GiB hosts so unpinned RAM
    maximizes Linux OS page cache for disk-mapped Engram lookups.
  * On `(4, 256)` V3 Flagship (`EXPERT_PLANE_GIB = 208.57`), `host-pool-mib` lands in
    141312..163840 MiB (zero NVMe expert spill, `weights-disk-tier: false`).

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
import os
import sys

# ---------------------------------------------------------------- model constants (GiB)

#: Whole routed-expert plane for V2 Phase B (1.83 bpw IQR-V4 trunk + lossless native MXFP4 DSpark):
#: measured from TP4 boot log ("every weight resident wants 34719 MiB", static 3.16 GiB ->
#: 30.75 GiB/rank x 4 = 123.00 GiB total vs V1's 137.56 GiB).
EXPERT_PLANE_GIB = 123.00
#: DS4.1 V3 routed-expert + DSpark planes (VRAM + pinned host pool).
V3_FLAGSHIP_EXPERT_PLANE_GIB = 208.57
V3_COMPACT_EXPERT_PLANE_GIB = 164.43
V3_COMPACT_157_EXPERT_PLANE_GIB = 157.00

#: Named model profiles (V2 default preserves exact compatibility with shipped V2 configs).
PROFILES = {
    "v2": {
        "name": "v2",
        "label": "DeepSeek-V4.1-Flash-1214 V2 (1.83 bpw Phase B IQR-V4 trunk + lossless native MXFP4 DSpark, 236.1 GiB).",
        "model": "/models/deepseek-v4.1-flash-1214-tp4-phaseb-b5-mxfp4.rad",
        "expert_profile": "/models/ds41-1214-live-expert-profile-43l.json",
        "expert_plane_gib": EXPERT_PLANE_GIB,
        "engram_gib": 103.0,
        "ring_share": 2.0 / 40.0,
        "force_disk_engram": False,
        "prefix_mib": {64: 0, 96: 0, 128: 0, 192: 4096, 256: 8192},
        "v2_tp4_256_override": True,
        "empirical_cells": {(4, 256), (2, 128)},
        "derived_tag": "verified V2",
    },
    "v3-flagship": {
        "name": "v3-flagship",
        "label": "DeepSeek-V4.1-Flash-1214 V3 Flagship (3.19 bpw 0% u2 IQ3R-4R trunk + lossless FP8 Engram + MXFP4 DSpark, ~409 GiB).",
        "model": "/models/deepseek-v4.1-flash-1214-iq3r-4r-3.19bpw-fp8engram-v3.rad",
        "expert_profile": "/models/deepseek-v4.1-flash-1214-iq3r-4r-3.19bpw-fp8engram-v3.profile.json",
        "expert_plane_gib": V3_FLAGSHIP_EXPERT_PLANE_GIB,
        "engram_gib": 188.83,
        "ring_share": 0.0,
        "force_disk_engram": True,
        "prefix_mib": {64: 0, 96: 0, 128: 0, 192: 0, 256: 16384},
        "v2_tp4_256_override": False,
        "empirical_cells": set(),
        "derived_tag": "V3 Flagship",
    },
    "v3-compact": {
        "name": "v3-compact",
        "label": "DeepSeek-V4.1-Flash-1214 V3 Compact (2.48 bpw IQR trunk, 0% down=u2, 0% u1 + 103.0 GiB nf4 Engram + MXFP4 DSpark, 278.1 GiB / 298.60 GB).",
        "model": "/models/deepseek-v4.1-flash-1214-compact-iqr-2.48bpw-nf4engram-v3.rad",
        "expert_profile": "/models/deepseek-v4.1-flash-1214-compact-iqr-2.48bpw-nf4engram-v3.profile.json",
        "expert_plane_gib": V3_COMPACT_EXPERT_PLANE_GIB,
        "engram_gib": 103.0,
        "ring_share": 0.0,
        "force_disk_engram": False,
        "prefix_mib": {64: 0, 96: 0, 128: 0, 192: 0, 256: 4096},
        "v2_tp4_256_override": False,
        "empirical_cells": {(4, 256)},
        "derived_tag": "V3 Compact 2.48 bpw",
    },
    "v3-compact-157": {
        "name": "v3-compact-157",
        "label": "DeepSeek-V4.1-Flash-1214 V3 Ultra-Compact (2.44 bpw IQR trunk + lossless FP8 Engram + MXFP4 DSpark, ~357 GiB).",
        "model": "/models/deepseek-v4.1-flash-1214-iqr-2.44bpw-fp8engram-v3.rad",
        "expert_profile": "/models/deepseek-v4.1-flash-1214-iqr-2.44bpw-fp8engram-v3.profile.json",
        "expert_plane_gib": V3_COMPACT_157_EXPERT_PLANE_GIB,
        "engram_gib": 188.83,
        "ring_share": 0.0,
        "force_disk_engram": True,
        "prefix_mib": {64: 0, 96: 0, 128: 0, 192: 0, 256: 16384},
        "v2_tp4_256_override": False,
        "empirical_cells": set(),
        "derived_tag": "V3 Ultra-Compact",
    },
}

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
#: Prefill staging ring: two buffers of one layer's non-resident experts (V2 arithmetic).
RING_SHARE = 2.0 / 40.0
#: Per-rank host-pool slack so rounding or mover churn never trips disk spill on RAM-fit cells.
SLACK_GIB = 1.25

# ---------------------------------------------------------------- design table (all 20 cells)

CELLS = [
    # tp, RAM, ctx,    seqs, chunk, interval
    # --- TP4 (4 x 32 GiB R9700) ---
    (4, 256, 524288, 16, 8192, 16384),
    (4, 192, 262144,  8, 8192, 16384),
    (4, 128, 131072,  6, 4096, 16384),
    (4,  96,  65536,  4, 4096, 16384),
    (4,  64,  32768,  4, 2048, 16384),
    # --- TP3 (3 x 32 GiB R9700) ---
    (3, 256, 262144,  8, 4096, 16384),
    (3, 192, 131072,  6, 4096, 16384),
    (3, 128, 131072,  4, 4096, 16384),
    (3,  96,  65536,  4, 2048, 16384),
    (3,  64,  32768,  2, 2048, 16384),
    # --- TP2 (2 x 32 GiB R9700) ---
    (2, 256, 262144,  6, 4096, 16384),
    (2, 192, 131072,  6, 4096, 16384),
    (2, 128, 131072,  4, 4096, 16384),
    (2,  96,  65536,  4, 2048, 16384),
    (2,  64,  32768,  2, 2048, 16384),
    # --- TP1 (1 x 32 GiB R9700) ---
    (1, 256, 131072,  4, 2048, 16384),
    (1, 192, 131072,  4, 2048, 16384),
    (1, 128,  65536,  2, 2048, 16384),
    (1,  96,  32768,  2, 1024, 16384),
    (1,  64,  16384,  1, 1024, 16384),
]

#: Host RAM kept outside --host-mib for OS, driver allocations, and NVMe Engram page cache.
OS_RESERVE_GIB = {64: 10, 96: 12, 128: 16, 192: 20, 256: 24}
#: Prefix cache host tier for V2 (counted inside --host-mib beside the pools).
#: Kept at 0 on <=128 GiB hosts running ngram-placement: disk so unpinned RAM maximizes Linux OS
#: page cache for the 103 GiB Engram table instead of starving it and causing NVMe faults.
PREFIX_MIB = PROFILES["v2"]["prefix_mib"]
#: Prefix cache host tier for V3 (0 on <=192 GiB, 8192..16384 on 256 GiB).
PREFIX_MIB_V3 = PROFILES["v3-flagship"]["prefix_mib"]

#: Named specialty presets emitted alongside the 20-cell matrix.
EXTRA_PRESETS = {
    "tp4-ds41-128gib-4x512k": (4, 128, 524288, 4, 4096, 16384),
}

GIB = 1024

#: Empirically benchmarked cells on real hardware for V2.
EMPIRICAL_CELLS = PROFILES["v2"]["empirical_cells"]

#: Hugging Face companion configs generated from the exact same table.
HF = {
    "tp4-4x32gb-256gib-400k": (4, 256),
    "tp2-2x32gb-128gib-128k": (2, 128),
}


def resolve_profile(profile="v2", expert_plane_gib=None):
    """Return a profile dict (with optional custom expert_plane_gib override)."""
    if isinstance(profile, dict):
        prof = dict(profile)
    else:
        key = "v3-flagship" if profile == "v3" else profile
        if key not in PROFILES:
            raise ValueError("unknown DS41 preset profile: %r" % (profile,))
        prof = dict(PROFILES[key])
    if expert_plane_gib is not None:
        prof["expert_plane_gib"] = float(expert_plane_gib)
    return prof


def plan(tp, ram, ctx, seqs, chunk, interval, profile="v2", expert_plane_gib=None):
    """Exact placement arithmetic for one (tp, ram) cell (fixes V1 pins_mib double-count)."""
    prof = resolve_profile(profile, expert_plane_gib)
    cell = (tp, ram)
    total_plane_gib = prof["expert_plane_gib"]
    ring_share = prof["ring_share"]
    plane_gib = total_plane_gib / tp
    # 8192 chunk uses ~2.05 GiB more activation arena per rank than 4096 chunk.
    elastic = 22.45 if (tp == 4 and chunk >= 8192) else ELASTIC_GIB[tp]
    kv_gib = ctx * seqs * KV_KIB_PER_TOKEN[tp] / (1024 * 1024)
    # On (4, 256) with max-num-seqs=16 @ 512K, kv_gib worst case is 16.0 GiB; planner keeps 38%
    # elastic backing (~8.53 GiB KV) and lends idle KV blocks back to the slab.
    eff_kv_gib = min(kv_gib, elastic * 0.38) if (tp == 4 and ram == 256) else kv_gib
    residents = (elastic - eff_kv_gib - SPARE_GIB - ring_share * plane_gib) / (1.0 - ring_share)
    residents = max(residents, 0.0)
    ring = ring_share * max(plane_gib - residents, 0.0)
    host_need = max(plane_gib - residents, 0.0)

    host_mib = (ram - OS_RESERVE_GIB[ram]) * GIB
    if prof["v2_tp4_256_override"] and cell == (4, 256):
        prefix_mib = 40960
    else:
        prefix_mib = prof["prefix_mib"][ram]
    pins_mib = tp * (EMBED_MIB[tp] + TOWER_MIB)  # added by Pools::configure on top of host-pool-mib
    stage_total_mib = int(tp * STAGE_GIB[tp] * GIB)
    # Fixed V1 bug: host-pool-mib covers routed experts + stager + slack ONLY (NOT pins_mib again).
    pool_need = int(tp * (host_need + STAGE_GIB[tp] + SLACK_GIB) * GIB)
    # Round pool up to 1024 MiB boundary when capped below pool_max
    pool_need = ((pool_need + 1023) // 1024) * 1024

    # On V3 256 GiB cells, trim prefix cache from 16384 -> 8192 MiB if doing so prevents disk spill.
    cap = host_mib - prefix_mib
    pool_max = cap - pins_mib - stage_total_mib
    if prof["force_disk_engram"] and ram >= 256 and prefix_mib > 8192 and pool_need > pool_max:
        alt_max = (host_mib - 8192) - pins_mib - stage_total_mib
        if pool_need <= alt_max:
            prefix_mib = 8192
            cap = host_mib - prefix_mib
            pool_max = alt_max

    pool = min(pool_max, pool_need)
    pool_per_rank = pool / tp
    host_cap = pool_per_rank / GIB - STAGE_GIB[tp]
    disk = max(host_need - max(host_cap, 0.0), 0.0)
    on_card = plane_gib - min(host_need, max(host_cap, 0.0))
    kv_slack = elastic - on_card - ring_share * max(host_need, 0.0) - SPARE_GIB
    free_mib = host_mib - prefix_mib - pool - pins_mib
    return {
        "profile": prof,
        "cell": cell,
        "tp": tp, "ram": ram, "ctx": ctx, "seqs": seqs, "chunk": chunk, "interval": interval,
        "total_plane_gib": total_plane_gib,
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
    prof = p["profile"]
    cell = p["cell"]
    if prof["v2_tp4_256_override"] and cell == (4, 256):
        # Empirically verified Wave 3 winner: 50 GiB host pool (+22 GiB VRAM experts, 9.5 full 256K lanes in VRAM) + 40 GiB prefix cache + 103 GiB RAM Engram
        return 233472, 51200, 40960, "ram", True
    if prof["name"] == "v3-compact" and cell == (4, 256):
        # Empirically verified on 4x R9700 + 256 GiB with RADIANCE_DS41_PACK_KV=global (lossless
        # nibble KV packing -> 1.71 GiB KV/card, 24.25 GiB VRAM weights, 20.91 GiB/rank host pool,
        # 103.00 GiB nf4 Engram pinned in RAM, 0 B swap, ~50 GiB OS headroom).
        return 225280, 81920, 4096, "ram", True
    pool_mib = (max(p["pool"], 0) // 1024) * 1024
    prefix_mib = p["prefix_mib"]
    # Keep --host-mib tightly sized to pinned pools + tables + prefix + 8 GiB checkpoint headroom,
    # preserving maximum OS page cache for the NVMe Engram table. On V2 256 GiB hosts where the
    # 103 GiB (105,472 MiB) Engram fits inside host-mib, pin it in RAM; on V3 (188.83 GiB FP8
    # Engram) ngram-placement is always disk across all RAM tiers including 256 GiB.
    needed_pin_mib = ((pool_mib + p["pins_mib"] + prefix_mib + 8 * GIB + 1023) // 1024) * 1024
    engram_mib = int(round(prof["engram_gib"] * GIB))
    if prof["force_disk_engram"]:
        ngram = "disk"
    else:
        ngram = "ram" if (p["ram"] >= 256 and (needed_pin_mib + engram_mib) <= p["host_mib"]) else "disk"
    if ngram == "ram":
        host_mib = min(p["host_mib"], needed_pin_mib + engram_mib)
    else:
        host_mib = min(p["host_mib"], needed_pin_mib)
    no_disk = p["disk"] <= 0.05
    return host_mib, pool_mib, prefix_mib, ngram, no_disk


def header(p):
    prof = p["profile"]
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
    is_emp = p["cell"] in prof["empirical_cells"]
    if prof["name"] == "v2":
        engram_str = "%d GiB" % int(round(prof["engram_gib"]))
    elif prof["name"] == "v3-compact":
        engram_str = "%.2f GiB nf4" % prof["engram_gib"]
    else:
        engram_str = "%.2f GiB FP8" % prof["engram_gib"]
    emp_info = (
        {
            "date": "Dec 31 2026 (BetterBench 26.12.2.2, 210 W cap, tp-wire: exact, RADIANCE_DS41_PACK_KV=global + RAM nf4 Engram)",
            "note": "Combined 105.1 t/s weighted decode (json 134.0, file_edit 128.0, summarization 126.1, code 111.4, math 106.8), TTFT 222 ms, 64K prefill 6,744.9 t/s (6,818.4 with RADIANCE_DS41_PREFILL_PIPE=1); native-ref Assistant KLD 0.0266 / 95.46% Top-1.",
        }
        if (prof["name"] == "v3-compact" and p["cell"] == (4, 256))
        else MEASURED.get(p["cell"])
    )
    engram_env_note = (
        "# Env note: NF4 Engram — leave RADIANCE_ENGRAM_READER unset (mapped); do NOT set =hybrid (FP8-only)."
        if prof["name"] in ("v2", "v3-compact")
        else "# Env note: FP8 Engram — RADIANCE_ENGRAM_READER=hybrid is optional for disk Engram (unset on mixed NF4+FP8 servers)."
    )
    lines = [
        "# %d x 32 GiB Radeon AI PRO R9700; %d GiB installed host RAM." % (p["tp"], p["ram"]),
        "# %s" % prof["label"],
        "# Generated by tools/ds41_presets.py; edit the design table, not this file.",
        *(
            [
                "# EMPIRICALLY BENCHMARKED: %s" % emp_info["date"],
                "# %s" % emp_info["note"],
            ]
            if is_emp
            else [
                "# DERIVED PRESET (NOT INDIVIDUALLY BENCHMARKED ON HARDWARE): sized from the %s"
                % prof["derived_tag"],
                "# TP4/TP2 placement arithmetic (%.2f GiB expert plane, place-shadow-slots: 4)."
                % p["total_plane_gib"],
            ]
        ),
        "# Experts per rank: %.1f GiB VRAM, %.1f GiB pinned host RAM, %.1f GiB NVMe (%.0f%% / %.0f%% / %.0f%%)."
        % (p["residents"] + p["ring"], host_hold, p["disk"], card_pct, host_pct, disk_pct),
        "# %s%s." % (where[0].upper(), where[1:]),
        "# Context: %d tok x %d seqs (%.1f GiB KV/card at fp8); n-gram Engram table (%s): %s."
        % (p["ctx"], p["seqs"], p["kv_gib"], engram_str, ngram),
        "# Leaves ~%d GiB unpinned RAM for OS + page cache. Host preflight: stock 0 mV (no undervolt), cap live load at c<=4," % unpinned_gib,
        "#   sudo sysctl -w vm.compact_unevictable_allowed=0, iommu=pt amdgpu.runpm=0. Optional: RADIANCE_DS41_TAIL_MIN=1024.",
        engram_env_note,
        "",
    ]
    return lines


def cell_yaml(p):
    prof = p["profile"]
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
        "  gpu-headroom-mib: 96",
        "  host-mib: %d          # pin budget; lower this (not host-pool-mib) on smaller RAM hosts" % host_mib,
        "models:",
        "  deepseek-v4.1-flash:",
        "    aliases: [deepseek41, deepseek-v4.1-flash-1214]",
        "    preload: true",
        "    model: %s" % prof["model"],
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
        "    expert-profile: %s" % prof.get("expert_profile", "/models/ds41-1214-live-expert-profile-43l.json"),
        "    expert-pin-top: 0.0245",
        "    max-model-len: %d" % p["ctx"],
        "    max-num-seqs: %d" % p["seqs"],
        "    max-num-batched-tokens: %d" % p["chunk"],
        "    busy-prefill-chunk: %d" % p["chunk"],
        "    prefill-interleave: auto",
        "    checkpoint-interval: %d" % p["interval"],
        "    checkpoint-policy: tip-only",
        "    checkpoint-draft-window: true",
        "    prefill-span: 1",
        '    prefill-staging: "off"',
        "    prefix-cache-mib: %d" % prefix_mib,
        "    prefix-cache-ttl: 0",
        "    prefix-resume: nearest",
        "    kv-cache-dtype: fp8",
        "    num-speculative-tokens: 5",
        "    draft-coupling: on",
        "    draft-verify: traversal",
        '    draft-hybrid: "off"',
        '    draft-suffix: "on"',
        "    draft-confidence: /models/dspark-conf.bin",
        *(["    draft-max-lanes: %d" % draft_max_lanes] if p["seqs"] > draft_max_lanes else []),
        "    temp: 1.0",
        "    top-p: 0.95",
        "    top-k: 20",
        '    reasoning-effort-map: "minimal=20,low=35,medium=55,high=75,xhigh=100,max=100"',
        "",
    ]
    return "\n".join(header(p) + body)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(list(PROFILES.keys()) + ["v3"]), default="v2",
                    help="model sizing profile (default: v2; use v3 / v3-flagship / v3-compact / v3-compact-157)")
    ap.add_argument("--v3", action="store_true",
                    help="shorthand for --profile v3-flagship (208.57 GiB expert plane, disk Engram)")
    ap.add_argument("--expert-plane-gib", type=float, default=None,
                    help="override total routed-expert + DSpark plane size in GiB")
    ap.add_argument("--report", action="store_true", help="print the placement arithmetic")
    ap.add_argument("--out", default="configs", help="output directory")
    ap.add_argument("--all", action="store_true",
                    help="write all 20 cells (tp1..tp4 x 64..256 GiB); default also writes all 20")
    ap.add_argument("--hf", help="also write Hugging Face companion configs into this directory")
    ap.add_argument("--markdown", action="store_true", help="print the 20-cell table as Markdown")
    args = ap.parse_args(argv)

    prof_name = "v3-flagship" if args.v3 else args.profile
    prof = resolve_profile(prof_name, args.expert_plane_gib)

    bad = 0
    if args.markdown:
        print("| Rig (Cards x RAM) | Preset File | Status | Context | Seqs | Chunk | VRAM / RAM / NVMe | Engram | host-mib | host-pool-mib |")
        print("|---|---|---|---:|---:|---:|---|---|---:|---:|")
        for tp, ram, ctx, seqs, chunk, interval in CELLS:
            p = plan(tp, ram, ctx, seqs, chunk, interval, profile=prof)
            c_pct, h_pct, d_pct = shares(p)
            host_mib, pool_mib, _, ngram, _ = effective_budget(p)
            st = "Benchmarked" if (tp, ram) in prof["empirical_cells"] else "Derived"
            print("| %dx32 GiB / %d GiB | `tp%d-ds41-%dgib.yaml` | %s | %d | %d | %d | %.0f%% / %.0f%% / %.0f%% | %s | %d | %d |"
                  % (tp, ram, tp, ram, st, ctx, seqs, chunk, c_pct, h_pct, d_pct, ngram, host_mib, pool_mib))
        return 0

    if args.report:
        print("%-3s %-4s %-7s %-4s %-5s %-5s %-5s %-5s %-5s %-7s %-7s %-6s %-6s %-5s"
              % ("tp", "RAM", "ctx", "seqs", "chk", "kv", "card", "host", "disk", "pool",
                 "hostMib", "prefix", "free", "ngram"))

    written = 0
    for tp, ram, ctx, seqs, chunk, interval in CELLS:
        p = plan(tp, ram, ctx, seqs, chunk, interval, profile=prof)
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
            print("%-3d %-4d %-7d %-4d %-5d %-5.1f %-5.1f %-5.1f %-5.1f %-7d %-7d %-6d %-6.0f %-5s"
                  % (tp, ram, ctx, seqs, chunk, p["kv_gib"],
                     c_pct / 100.0 * p["plane_gib"], h_pct / 100.0 * p["plane_gib"],
                     p["disk"], pool_mib, host_mib, prefix_mib, p["free_mib"], ngram))
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            path = os.path.join(args.out, "tp%d-ds41-%dgib.yaml" % (tp, ram))
            with open(path, "w") as f:
                f.write(cell_yaml(p))
            written += 1

    if args.out:
        for name, spec in EXTRA_PRESETS.items():
            p = plan(*spec, profile=prof)
            with open(os.path.join(args.out, name + ".yaml"), "w") as f:
                f.write(cell_yaml(p))
            written += 1
        n_emp = len(prof["empirical_cells"])
        print("wrote %d preset files (%s, %.2f GiB plane) to %s (%d empirically benchmarked + %d derived)"
              % (written, prof["name"], prof["expert_plane_gib"], args.out, n_emp, written - n_emp))
    if args.hf:
        os.makedirs(args.hf, exist_ok=True)
        for name, (tp, ram) in HF.items():
            cell = next(c for c in CELLS if (c[0], c[1]) == (tp, ram))
            text = cell_yaml(plan(*cell, profile=prof))
            with open(os.path.join(args.hf, name + ".yaml"), "w") as f:
                f.write(text)
        print("wrote %d HF companion configs to %s" % (len(HF), args.hf))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
