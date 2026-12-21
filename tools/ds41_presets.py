#!/usr/bin/env python3
"""Emit the TP4 DS41 DeepSeek-V4.1-Flash presets, one per host RAM cell.

The unified TP4 migration ships only the TP4 namespace: every file under
configs/tp4-ds41-*gib.yaml is generated here, so edit the table, not the files. TP1 and TP2
are community, best-effort only and their presets are not shipped in this tree. Run it from
the top of the tree:

    python3 tools/ds41_presets.py            # write configs/
    python3 tools/ds41_presets.py --report   # also print the placement arithmetic

The arithmetic is the planner's, from this tree:

  * core/mem/vram_budget.cpp:216-278   claimable = card total - held - drift - headroom -
                                       arena - staging - queues - prefetch; elastic =
                                       claimable - static; the routed experts keep what the
                                       host pool cannot hold and the KV cache takes the rest.
  * core/place/planner.cpp:730-760     assign_expert_tiered fills VRAM in rank order, then the
                                       pinned host pool, then (with --weights-disk-tier) the
                                       container on disk.
  * core/place/planner.cpp:826-860     the prefill staging ring is two buffers of one layer's
                                       non-resident experts, charged out of the VRAM residents.
  * core/config.cpp:2110-2112,         --host-pool-mib states all ranks together; a rank's pool
    core/rad_core.h:1148               is host-pool-mib/tp + its embedding and tower tables.
  * core/engine_bringup.cpp:356-397    every pin has to fit in MemAvailable minus what is still
                                       to be allocated minus --host-headroom-mib (default 4096).
  * core/fleet/fleet.cpp:767-780       --host-mib caps everything the fleet pins (pools, the
                                       pinned tables, the prefix cache).

Measured anchors the constants below come from (upstream ds41-gh boot logs of Dec 16, 2026;
not re-measured locally on this v2.11.0 Stage 2B branch):
claimable / static / elastic / staging ring, in GiB -

  * TP1, one card:  30.02 / 8.53 / 21.49 / 5.64 at a 1,024-token chunk
  * TP2, two cards: 29.49 / 5.39 / 24.10 / 2.15
  * TP4, four cards: 25.61 / 3.34 / 22.26 / 0.86

Everything the script prints as "model" is arithmetic, anchored to the upstream ds41-gh
boot-log figures; the Dec 16-19 performance figures in the generated comments are upstream
reference measurements, not local v2.11.0 Stage 2B results.
"""

import argparse
import json
import os
import sys

# ---------------------------------------------------------------- model constants (GiB)

#: Whole routed-expert plane, every rank together: 40 shard layers x 384 units + 3 x 128, from
#: the container's expert slab. Per rank it is this divided by tp.
EXPERT_PLANE_GIB = 137.56
#: Elastic VRAM a card after static weights, from the upstream ds41-gh boot logs per tp (see above).
#: tp4 corrected 2026-12-16 03:10 CST from the release gate's own boot of this shape at
#: gpu-memory-mib 32256 (serve-x-A-off: claimable 29.01, static 3.34, elastic 25.67); the earlier
#: 22.26 came from a boot with a smaller card budget.
ELASTIC_GIB = {1: 21.49, 2: 24.10, 3: 22.10, 4: 25.67}
#: Static weights a rank, off the top: measured per tp.
STATIC_GIB = {1: 8.53, 2: 5.39, 3: 4.20, 4: 3.34}
#: KV a card per token of context, measured: TP1 100.98 MiB/33348 tokens, TP2 307.97/131332,
#: TP4 4.00 GiB/2211212. tp3 interpolates between the tp2 and tp4 figures.
KV_KIB_PER_TOKEN = {1: 3.20, 2: 2.50, 3: 2.20, 4: 2.00}
#: The token embedding a rank: 670.70 MiB at TP1, halving with tp (measured).
EMBED_MIB = {1: 671, 2: 336, 3: 224, 4: 168}
#: The encoder tower, pinned whole on every rank when it lives in RAM (engine_bringup.cpp:
#: 660-668): 925.85 MiB measured.
TOWER_MIB = 926
#: Slab shadow slots and the file stager's buffers: a margin, not a number to trust.
SPARE_GIB = 0.40
#: File stager reserve when an expert can land on NVMe: 4 x the widest unit + 4 windows of
#: 32 MiB + 8 MiB (planner.h:150-158). The widest unit is the unsplit expert over tp.
STAGE_GIB = {1: 0.42, 2: 0.30, 3: 0.25, 4: 0.22}
#: 2 of every 40 routed layers' worth of non-resident experts, two buffers (planner.cpp:826).
RING_SHARE = 2.0 / 40.0
#: Slack a rank, so the file tier does not engage on a rounding error or an extra shadow slot.
SLACK_GIB = 2.0

# ---------------------------------------------------------------- design table

#: The design table, one row per cell:
#:   tp, host RAM GiB, max-model-len, max-num-seqs, chunk, checkpoint-interval
#: chunk and interval are chosen for the prefill skip: a chunk skips only when at least 2560
#: prompt tokens follow it and no checkpoint lies within 2560 tokens past its end, and the core
#: gives at most two chunks of lookahead, so chunk >= 1280. Every cell keeps the interval at 8192:
#: 2048/8192 skips two chunks in four, 4096/8192 one in two. Under prefix-resume: nearest, DS41's
#: 512-token trunk window also takes a tail snapshot a block short of the prompt's end from 528
#: tokens up (Scheduler::tail_checkpoint, window_ckpt), so follow-up turns resume from that tail
#: snapshot even on conversations under 8,192 tokens.
#: 65536 is never offered for chat: long prompts past an interval without a tail hit would re-read
#: up to 64K tokens.
CELLS = [
    # tp, RAM, ctx,     seqs, chunk, interval
    (4, 256, 400000, 16, 4096, 8192),
    (4, 192, 131072, 8, 4096, 8192),
    (4, 128, 131072, 6, 4096, 8192),
    (4, 96, 65536, 4, 2048, 8192),
    (4, 64, 32768, 4, 2048, 8192),
]

#: Host RAM kept out of --host-mib for the OS, the process's own allocations and the page
#: cache of the 103 GiB ngram table (mmap'd from the container, so it is reclaimable but the
#: table is read on every token of a match: a host that reclaims it runs at disk speed).
OS_RESERVE_GIB = {64: 10, 96: 10, 128: 14, 192: 20, 256: 24}
#: The prefix cache's host tier, counted inside --host-mib beside the pools.
PREFIX_MIB = {64: 512, 96: 512, 128: 1024, 192: 2048, 256: 4096}

GIB = 1024

#: The TP4 Hugging Face copy this tree ships: 4 x 32 GiB cards, 400,000 context on a 256 GiB
#: host. It is generated from the same table so the two sets cannot drift.
HF = {
    "tp4-4x32gb-400k": (4, 256),
}


def plan(tp, ram, ctx, seqs, chunk, interval):
    """The arithmetic for one cell, in MiB unless the name says GiB."""
    cell = (tp, ram)
    plane_gib = EXPERT_PLANE_GIB / tp
    elastic = ELASTIC_GIB[tp]
    kv_gib = ctx * seqs * KV_KIB_PER_TOKEN[tp] / (1024 * 1024)
    # residents = elastic - kv - spare - ring, ring = RING_SHARE * (plane - residents)
    residents = (elastic - kv_gib - SPARE_GIB - RING_SHARE * plane_gib) / (1.0 - RING_SHARE)
    residents = max(residents, 0.0)
    ring = RING_SHARE * (plane_gib - residents)
    host_need = max(plane_gib - residents, 0.0)

    host_mib = (ram - OS_RESERVE_GIB[ram]) * GIB
    cap = host_mib - PREFIX_MIB[ram]                      # for the pools and pinned tables
    pins_mib = tp * (EMBED_MIB[tp] + TOWER_MIB)           # every rank's own tables
    pool_max = cap - pins_mib - int(STAGE_GIB[tp] * GIB)
    # every rank's pool share carries its own copy of the embedding, the tower and the stager's
    # reserve, so the total the hosts must pin is the pool plus tp copies of those tables
    tables_gib = tp * (EMBED_MIB[tp] / GIB + TOWER_MIB / GIB + STAGE_GIB[tp])
    pool_need = int(tp * (host_need + tables_gib / tp + SLACK_GIB) * GIB)
    pool = min(pool_max, pool_need)
    pool_per_rank = pool / tp
    host_cap = pool_per_rank / GIB - EMBED_MIB[tp] / GIB - TOWER_MIB / GIB - STAGE_GIB[tp]
    disk = max(host_need - max(host_cap, 0.0), 0.0)
    resident_actual = plane_gib - min(host_need, max(host_cap, 0.0)) - disk
    del resident_actual
    # what the cards hold once the pool has taken what it can
    on_card = plane_gib - min(host_need, max(host_cap, 0.0))
    kv_slack = elastic - on_card - RING_SHARE * max(host_need, 0.0) - SPARE_GIB
    free_mib = host_mib - PREFIX_MIB[ram] - pool - tp * (EMBED_MIB[tp] + TOWER_MIB)
    return {
        "cell": cell,
        "tp": tp, "ram": ram, "ctx": ctx, "seqs": seqs, "chunk": chunk, "interval": interval,
        "plane_gib": plane_gib, "elastic": elastic, "kv_gib": kv_gib,
        "residents": residents, "ring": ring, "host_need": host_need,
        "host_cap": host_cap, "disk": disk, "on_card": on_card, "kv_slack": kv_slack,
        "host_mib": host_mib, "prefix_mib": PREFIX_MIB[ram], "pins_mib": pins_mib,
        "pool": pool, "pool_per_rank": pool_per_rank, "pool_max": pool_max,
        "pool_need": pool_need, "free_mib": free_mib,
    }


def shares(p):
    """Percent of the expert plane on the cards, in pinned host RAM and on NVMe."""
    plane = p["plane_gib"] * p["tp"]
    host = min(p["host_need"], max(p["host_cap"], 0.0)) * p["tp"]
    disk = p["disk"] * p["tp"]
    card = plane - host - disk
    total = max(card + host + disk, 1e-9)
    return 100.0 * card / total, 100.0 * host / total, 100.0 * disk / total


# All five published TP4 cells ship in configs/; the MEASURED figures are upstream ds41-gh
# measurements (the tp1-3 rows remain in the table for the dropped community presets).
PUBLISHED = {(tp, ram) for tp, ram, *_ in CELLS}

#: Upstream ds41-gh measurements for each published cell (not re-measured locally on this Stage 2B
#: branch), so a plain run of this script reproduces the committed files byte for byte. (4, 256),
#: (2, 256) and (2, 128) carry Dec 18, 2026 BetterBench 0.6.1 figures from a 0.0% dropped n-gram
#: page cache; the remaining 17 rows carry Dec 16, 2026 cell-harness figures (repeat 4 of a
#: 400-token generation and one cold 16,000-token prompt).
MEASURED = {
    (4, 256): {"date": "Dec 19 2026 (BetterBench 0.6.1, 0% dropped n-gram cache)", "code": (142.9, 3.06),
               "prose": (79.2, 1.60), "reason": (96.6, 1.94), "pf": 4442},
    (4, 192): {"date": "Dec 16 2026", "code": (141.2, 3.08), "prose": (65.6, 1.45),
               "reason": (135.4, 2.98), "pf": 3950},
    (4, 128): {"date": "Dec 16 2026 (at 2,048 chunk)", "code": (139.5, 3.08), "prose": (65.6, 1.45),
               "reason": (135.9, 2.98), "pf": 4456},
    (4, 96):  {"date": "Dec 16 2026", "code": (138.0, 3.05), "prose": (65.3, 1.44),
               "reason": (135.3, 2.99), "pf": 4677},
    (4, 64):  {"date": "Dec 16 2026", "code": (139.7, 3.08), "prose": (65.5, 1.44),
               "reason": (135.6, 2.99), "pf": 4682},
    (3, 256): {"date": "Dec 16 2026", "code": (106.4, 3.13), "prose": (49.8, 1.48),
               "reason": (101.8, 2.94), "pf": 2972},
    (3, 192): {"date": "Dec 16 2026", "code": (106.0, 3.13), "prose": (50.0, 1.48),
               "reason": (101.9, 2.94), "pf": 3519},
    (3, 128): {"date": "Dec 16 2026 (at 2,048 chunk)", "code": (106.5, 3.13), "prose": (50.4, 1.49),
               "reason": (102.3, 2.94), "pf": 2314},
    (3, 96):  {"date": "Dec 16 2026", "code": (107.9, 3.15), "prose": (50.1, 1.48),
               "reason": (102.1, 2.94), "pf": 2357},
    (3, 64):  {"date": "Dec 16 2026", "code": (90.8, 3.15), "prose": (43.2, 1.48),
               "reason": (87.2, 2.94), "pf": 3198},
    (2, 256): {"date": "Dec 18 2026 (BetterBench 0.6.1, 0% dropped n-gram cache)", "code": (55.5, 2.76),
               "prose": (36.1, 1.51), "reason": (43.7, 1.83), "pf": 2298},
    (2, 192): {"date": "Dec 16 2026", "code": (70.1, 3.05), "prose": (38.3, 1.50),
               "reason": (77.1, 3.01), "pf": 2307},
    (2, 128): {"date": "Dec 18 2026 (BetterBench 0.6.1, 0% dropped n-gram cache)", "code": (66.8, 3.22),
               "prose": (36.7, 1.57), "reason": (49.1, 2.08), "pf": 2292},
    (2, 96):  {"date": "Dec 16 2026", "code": (62.7, 3.08), "prose": (34.1, 1.50),
               "reason": (68.1, 3.01), "pf": 2864},
    (2, 64):  {"date": "Dec 16 2026", "code": (58.2, 3.05), "prose": (33.3, 1.50),
               "reason": (65.4, 3.01), "pf": 1921},
    (1, 256): {"date": "Dec 16 2026", "code": (20.8, 2.86), "prose": (13.4, 1.46),
               "reason": (26.7, 2.99), "pf": 583},
    (1, 192): {"date": "Dec 16 2026", "code": (20.7, 2.86), "prose": (13.4, 1.47),
               "reason": (26.4, 2.99), "pf": 583},
    (1, 128): {"date": "Dec 16 2026", "code": (20.2, 2.84), "prose": (13.1, 1.46),
               "reason": (25.9, 2.99), "pf": 618},
    (1, 96):  {"date": "Dec 16 2026", "code": (19.7, 2.84), "prose": (12.9, 1.46),
               "reason": (25.3, 2.99), "pf": 734},
    (1, 64):  {"date": "Dec 16 2026", "code": (5.3, 2.84), "prose": (5.2, 1.46),
               "reason": (9.9, 2.99), "pf": 306},
}


def measured_note(cell):
    """The measured header for one cell, wrapped, from the table above (or from a run JSON)."""
    m = MEASURED.get(cell)
    if not m:
        return None
    lines = [
        "# Upstream ds41-gh measurement: %s; %d card%s, server memory capped at this row's RAM:"
        % (m["date"], cell[0], "" if cell[0] == 1 else "s"),
        "# code %s tok/s (%s tokens a step), prose %s tok/s (%s), reasoning %s tok/s (%s); cold"
        % (m["code"][0], m["code"][1], m["prose"][0], "%.2f" % m["prose"][1], m["reason"][0],
           "%.2f" % m["reason"][1]),
        "# 16,000-token prompt {:,} tok/s".format(m["pf"])
        + (" prefill." if cell[0] == 2 else "."),
        "# Not re-measured locally on this v2.11.0 Stage 2B branch.",
    ]
    return lines


def effective_budget(p):
    """Right-sized memory.host-mib, host-pool-mib, prefix-cache-mib and disk-tier flag."""
    is_tp4_256 = p["cell"] == (4, 256)
    pool_mib = 77824 if is_tp4_256 else p["pool"]
    prefix_mib = 49152 if is_tp4_256 else p["prefix_mib"]
    # Cap memory.host-mib to actual pinned allocations + 16 GiB checkpoint-slot headroom so 192/256 GiB
    # presets boot cleanly on slightly smaller hosts (e.g. 224 GiB, iGPU carveouts, ZFS) without OOM.
    needed_pin_mib = ((pool_mib + p["pins_mib"] + prefix_mib + 16 * GIB + 1023) // 1024) * 1024
    host_mib = 233472 if is_tp4_256 else min(p["host_mib"], needed_pin_mib)
    no_disk = is_tp4_256 or p["disk"] <= 0.02
    return host_mib, pool_mib, prefix_mib, no_disk


def header(p, measured=True, row=None):
    card_pct, host_pct, disk_pct = shares(p)
    skip_num, skip_den = skip_fraction(p["chunk"], p["interval"])
    host_hold = min(p["host_need"], max(p["host_cap"], 0.0))
    host_mib, _, _, _ = effective_budget(p)
    unpinned_gib = max(p["ram"] - host_mib // GIB, OS_RESERVE_GIB[p["ram"]])
    if p["disk"] <= 0.02:
        where = "the whole expert plane is in VRAM or pinned host RAM, so nothing is read from NVMe"
    elif p["disk"] < 0.5:
        where = ("%.1f GiB a rank of experts is a rounding margin on the pool rather than a spill: "
                 "the planner may fetch %d MiB a layer from NVMe" % (p["disk"], round(p["disk"] * 1024 / 43)))
    elif p["disk"] < 4.0:
        where = ("%.1f GiB a rank of experts stays on NVMe, about %d MiB a layer; the README's "
                 "table gives the measured rate" % (p["disk"], round(p["disk"] * 1024 / 43)))
    else:
        where = ("%.1f GiB a rank of experts stays on NVMe: this cell is disk-bound, so expect "
                 "single-digit tokens a second" % p["disk"])
    lines = [
        "# %d x 32 GiB Radeon AI PRO R9700; %d GiB installed host RAM." % (p["tp"], p["ram"]),
        "# Generated by tools/ds41_presets.py from the design table; edit the table, not this file.",
        *([] if measured else
          ["# NOT MEASURED: this shape has not been run on cards, so treat every figure here as "
           "arithmetic."]),
        *(measured_note(p["cell"]) or []),
        "# Experts, per rank: %.1f GiB on the card, %.1f GiB pinned in host RAM, %.1f GiB on NVMe "
        "(%.0f%% / %.0f%% / %.0f%%)."
        % (p["residents"] + p["ring"], host_hold, p["disk"], card_pct, host_pct, disk_pct),
        "# %s%s." % (where[0].upper(), where[1:]),
        "#",
        "# Start the server with RADIANCE_DS41_CHAIN=1; docs/GUIDE.md documents the chained-launch",
        "# and memory flags. The lossless layer-20 prefill skip (RADIANCE_DS41_CED_SKIP) is Stage 2A",
        "# work and is not implemented in this Stage 2B tree; once Stage 2A lands, at {:,}-token".format(p["chunk"]),
        "# chunks with {} {:,}-token checkpoint interval, at most {} of {} chunks skip layer 21 and up.".format(
            "an" if "{:,}".format(p["interval"]).startswith("8") else "a", p["interval"], skip_num, skip_den),
        "# A follow-up turn resumes from the tail window snapshot (from 528 tokens up under",
        "# prefix-resume: nearest) or the last {:,}-token interval boundary.".format(p["interval"]),
        "#",
        "# %d-token context at %d sequence%s keeps the KV cache at %.1f GiB a card (%.1f KiB a token)."
        % (p["ctx"], p["seqs"], "" if p["seqs"] == 1 else "s", p["kv_gib"],
           KV_KIB_PER_TOKEN[p["tp"]]),
        "# --host-mib leaves %d GiB of this host outside the pinned pools for the OS and the page "
        "cache of" % unpinned_gib,
        "# the 103 GiB ngram table, which is mapped from the container and read on every match; "
        "take any",
        "# host-pool memory you add straight off that page cache.",
        "#",
        "# Edit the model, template and profile paths before starting; docs/GUIDE.md covers the",
        "# placement flags, host pinning, memory checks and DS41 environment notes.",
    ]
    return lines


def skip_fraction(chunk, interval):
    """How many chunks in a full interval end far enough from the next checkpoint to skip."""
    n = interval // chunk
    skipping = 0
    for i in range(1, n + 1):
        end = i * chunk
        if end >= interval:
            continue
        if interval - end >= 2560 and interval - end >= 0 and end + 2560 <= interval:
            skipping += 1
    # one chunk in four of a 2048/8192 grid also has to have 2560 tokens of prompt after it,
    # which only the prompt's own length can deny; the fraction above is the ceiling.
    return skipping, n


def cell_yaml(p, measured=True, row=None):
    host_mib, pool_mib, prefix_mib, no_disk = effective_budget(p)
    disk_tier = ("false        # refuses boot instead of silently spilling experts onto NVMe"
                 if no_disk else
                 "true         # only overflow lands here; see the disk share above")
    trim_lines = [
        "    place-shadow-slots: 8",
        "    place-turnover-floor: 8",
        *(["    expert-fast-adapt: true", "    expert-early-promote: true"]
          if p["cell"] == (4, 256) else []),
    ]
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
        "    model: /models/deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad",
        "    override-chat-template: /models/deepseek41-1214-minja.jinja",
        "    tp: %d" % p["tp"],
        "    tp-wire: exact",
        "    placement: expert_tiered",
        *trim_lines,
        "    draft-expert-placement: auto",
        "    embedding-placement: ram",
        "    vision-tower-placement: ram     # read once per image; on the card it costs 926 MiB of VRAM",
        "    ngram-placement: disk",
        "    host-pool-mib: %d   # holds non-VRAM experts across all ranks; do not lower below this" % pool_mib,
        "    weights-disk-tier: %s" % disk_tier,
        "    expert-profile: /models/ds41-1214-live-expert-profile-43l.json",
        "    expert-pin-top: 0.0245",
        "    max-model-len: %d" % p["ctx"],
        "    max-num-seqs: %d" % p["seqs"],
        "    max-num-batched-tokens: %d" % p["chunk"],
        "    busy-prefill-chunk: %d" % p["chunk"],
        "    checkpoint-interval: %d" % p["interval"],
        "    checkpoint-draft-window: true",
        "    prefill-span: 4",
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
        "    # Verify 3 of the drafter's 5 tokens every step (adaptive depth): the shape upstream",
        "    # release 1 measured (ds41-gh, not re-measured on this branch). Drafting itself matters",
        "    # more than the depth: with it off that box measured 62 tok/s at one request against 106",
        "    # with it on.",
        "    draft-depth: adaptive",
        "    draft-depth-stop: 0",
        "    draft-depth-min: 3",
        "    draft-depth-max: 3",
        *(["    draft-max-lanes: 6"] if p["seqs"] > 6 else []),
        "    temp: 1.0",
        "    top-p: 0.95",
        "    top-k: 20",
        "",
    ]
    return "\n".join(header(p, measured, row) + body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="print the placement arithmetic")
    ap.add_argument("--out", default="configs", help="output directory")
    ap.add_argument("--all", action="store_true",
                    help="write every cell in the table, not only the measured presets this update "
                         "publishes; their headers say they are not measured")
    ap.add_argument("--hf", help="also write the three Hugging Face copies into this directory")
    ap.add_argument("--markdown", action="store_true", help="print the table as Markdown rows")
    ap.add_argument("--measured", metavar="JSON",
                    help="join the run's pub-presets.json to the table and print measured rows")
    args = ap.parse_args()

    bad = 0
    MEAS = {}
    if args.measured:
        data = json.load(open(args.measured))
        MEAS = {(r["tp"], r["ram_gib"]): r for r in data if r.get("pass_ok")}
        for cell, row in MEAS.items():
            warm = row.get("warm") or {}
            exact = row.get("exact") or {}

            def pair(prompt):
                r = (warm.get(prompt) or {}).get("rep4") or {}
                return (round(r["tok_s"], 1), round(r["tok_step"], 2)) if r else None
            got = {"date": "Dec 16 2026", "code": pair("code"), "prose": pair("prose"),
                   "reason": pair("reason"),
                   "pf": round((exact.get("pf16000") or {}).get("prefill_tps") or 0)}
            MEASURED[cell] = {k: v for k, v in got.items() if v}
        by = {(r["tp"], r["ram_gib"]): r for r in data}
        extra = [r for r in data if "-" in str(r.get("tag", ""))]

        def pick(row, prompt, rep="rep4"):
            w = (row.get("warm") or {}).get(prompt) or {}
            for k in (rep, "rep3", "rep2", "rep1", "rep5"):
                v = w.get(k) or {}
                if v.get("tok_s"):
                    return v["tok_s"], v.get("tok_step")
            return None, None

        def follow(row, n=12000):
            t2 = (row.get("exact") or {}).get("turn%d.t2" % n) or {}
            if not t2.get("wall_s"):
                return None, None
            return t2["wall_s"], t2.get("cached_tokens")

        def follow_cell(row, n):
            # A follow-up that resumed shows the tokens it did not re-read; one that could not
            # resume shows 0 and the whole conversation's worth of seconds. Both are answers.
            wall, cached = follow(row, n)
            if not wall:
                return "failed"
            return "%.2f s (%s)" % (wall, cached)

        print("| cards x RAM | file | context | code tok/s | prose tok/s | 16K prefill tok/s "
              "| follow-up 6K | 12K | 26K | cached tokens 6K / 12K / 26K | experts on NVMe |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---|---|")
        for tp, ram, ctx, seqs, chunk, interval in sorted(CELLS):
            pl = plan(tp, ram, ctx, seqs, chunk, interval)
            row = by.get((tp, ram))
            if not row or not row.get("pass_ok"):
                print("| %d x 32 GiB | `tp4-ds41-%dgib.yaml` | %d | not measured | not measured "
                      "| not measured | not measured | not measured | not measured | — | %.1f GiB |"
                      % (tp, ram, ctx, pl["disk"]))
                continue
            code, code_step = pick(row, "code")
            prose, prose_step = pick(row, "prose")
            pf = ((row.get("exact") or {}).get("pf16000") or {}).get("prefill_tps")
            cached = []
            for n in (6000, 12000, 26000):
                wall, c = follow(row, n)
                cached.append("—" if c is None else str(c))
            print("| %d x 32 GiB | `tp4-ds41-%dgib.yaml` | %d | %s (%s tok/step) | %s (%s) | %s "
                  "| %s | %s | %s | %s | %s |"
                  % (tp, ram, ctx, code or "failed", code_step, prose or "failed", prose_step,
                     round(pf) if pf else "failed", follow_cell(row, 6000), follow_cell(row, 12000),
                     follow_cell(row, 26000), " / ".join(cached),
                     ("%.1f GiB" % pl["disk"]) if pl["disk"] >= 0.05 else "none"))
        if extra:
            print("")
            print("| extra pass | tag | code tok/s | prose tok/s | 16K prefill tok/s | follow-up |")
            print("|---|---|---:|---:|---:|---|")
            for row in sorted(extra, key=lambda r: r["tag"]):
                code, _ = pick(row, "code")
                prose, _ = pick(row, "prose")
                pf = ((row.get("exact") or {}).get("pf16000") or {}).get("prefill_tps")
                wall, cached = follow(row)
                print("| tp%d %s GiB | `%s` | %s | %s | %s | %s |"
                      % (row["tp"], row["ram_gib"], row["tag"], code or "failed",
                         prose or "failed", round(pf) if pf else "failed",
                         ("%.2f s, %s cached" % (wall, cached) if wall else "failed")))
        if not (args.out or args.hf):
            return 0
    if args.markdown:
        print("| cards x RAM | file | context | seqs | chunk / interval | chunks that skip | KV a card "
              "| card | host RAM | NVMe | --host-mib | --host-pool-mib |")
        print("|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for tp, ram, ctx, seqs, chunk, interval in sorted(CELLS):
            p = plan(tp, ram, ctx, seqs, chunk, interval)
            card_pct, host_pct, disk_pct = shares(p)
            host_hold = min(p["host_need"], max(p["host_cap"], 0.0))
            skip_num, skip_den = skip_fraction(chunk, interval)
            print("| %d x %d GiB | `tp4-ds41-%dgib.yaml` | %d | %d | %d / %d | %d of %d | %.1f GiB "
                  "| %.1f GiB | %.1f GiB | %.1f GiB | %d | %d |"
                  % (tp, 32, ram, ctx, seqs, chunk, interval, skip_num, skip_den, p["kv_gib"],
                     p["residents"] + p["ring"], host_hold, p["disk"], p["host_mib"], p["pool"]))
        if not (args.out or args.hf):
            return 0
    if args.report:
        print("%-3s %-4s %-7s %-5s %-9s %-6s %-6s %-6s %-6s %-6s %-7s %-6s"
              % ("tp", "RAM", "ctx", "seqs", "chunk/int", "kv", "card", "host", "disk", "pool",
                 "poolMax", "free"))
    written = 0
    for tp, ram, ctx, seqs, chunk, interval in CELLS:
        p = plan(tp, ram, ctx, seqs, chunk, interval)
        card_pct, host_pct, disk_pct = shares(p)
        skip_num, skip_den = skip_fraction(chunk, interval)
        if p["kv_gib"] > p["elastic"] - SPARE_GIB:
            print("!! %d/%d kv %.1f exceeds elastic %.1f" % (tp, ram, p["kv_gib"], p["elastic"]))
            bad += 1
        if p["free_mib"] < 0:
            print("!! %d/%d the pools, the pinned tables and the prefix cache overrun --host-mib "
                  "by %d MiB" % (tp, ram, -p["free_mib"]))
            bad += 1
        if p["host_mib"] + 4096 > ram * GIB:
            print("!! %d/%d --host-mib %d leaves no room for a 4096 MiB --host-headroom-mib"
                  % (tp, ram, p["host_mib"]))
            bad += 1
        if p["pool"] < 0:
            print("!! %d/%d no room for a pool at all" % (tp, ram))
            bad += 1
        if args.report:
            print("%-3d %-4d %-7d %-5d %-9s %-6.1f %-6.1f %-6.1f %-6.1f %-6.0f %-7.0f %-6.0f"
                  % (tp, ram, ctx, seqs, "%d/%d %d/%d" % (chunk, interval, skip_num, skip_den),
                     p["kv_gib"], card_pct / 100.0 * p["plane_gib"], host_pct / 100.0 * p["plane_gib"],
                     p["disk"], p["pool"], p["pool_max"], p["free_mib"]))
        if args.out and (args.all or (tp, ram) in PUBLISHED):
            path = os.path.join(args.out, "tp4-ds41-%dgib.yaml" % ram)
            os.makedirs(args.out, exist_ok=True)
            with open(path, "w") as f:
                f.write(cell_yaml(p, measured=(tp, ram) in PUBLISHED, row=MEAS.get((tp, ram))))
            written += 1
    if args.out:
        print("wrote %d files to %s" % (written, args.out))
        if not args.all:
            print("only the measured presets: add --all for the other %d, whose headers say they are "
                  "not measured" % (len(CELLS) - len(PUBLISHED)))
    if args.hf:
        os.makedirs(args.hf, exist_ok=True)
        hf_written = 0
        for name, (tp, ram) in HF.items():
            if not (args.all or (tp, ram) in PUBLISHED):
                print("left %s.yaml alone: its cell is not measured" % name)
                continue
            cell = next(c for c in CELLS if (c[0], c[1]) == (tp, ram))
            text = cell_yaml(plan(*cell), measured=(tp, ram) in PUBLISHED, row=MEAS.get((tp, ram)))
            note = (# a copy of one cell, with the same numbers as its repo preset
                "# Hugging Face copy of configs/tp4-ds41-%dgib.yaml (generated by\n"
                "# tools/ds41_presets.py from the same table). The server listens on loopback;\n"
                "# change host and port here if yours is published elsewhere.\n" % ram)
            with open(os.path.join(args.hf, name + ".yaml"), "w") as f:
                f.write(note + text)
            hf_written += 1
        print("wrote %d of %d Hugging Face copies to %s" % (hf_written, len(HF), args.hf))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
