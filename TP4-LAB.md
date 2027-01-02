# Radiance TP4 Lab (`Pearcenator/RadianceTP4-Lab`)

> **Unofficial personal lab fork** of [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) targeting a **4x AMD Radeon AI PRO R9700 (128 GiB VRAM, `gfx1201`)** tensor-parallel (TP4) setup.
>
> This is **not** an official upstream Radiance repository. Everything here is developed with the intent to upstream proven fixes and optimizations back into main Radiance, and this branch is based on each new upstream Radiance release (currently **v2.14.0**, commit `9de96b5f`, **ABI 54**).

## Hardware Baseline

- **GPUs:** 4x AMD Radeon AI PRO R9700 32 GiB (`gfx1201`, 64 CUs each, 128 GiB total VRAM)
- **Power / Clocks:** 210 W power cap per card (`210 W` is the hardware minimum power cap on Radeon AI PRO R9700), stock 0 mV voltage, stock 1258/1259 MHz MCLK, PCIe Gen 4/5 x16
- **Host RAM:** 256 GiB DDR4-3200 ECC RDIMM (used for `expert_tiered` pinned host pools and DeepSeek V4.1's 103 GiB Engram n-gram page cache)
- **Software:** ROCm 10.1.0-full (Clang 24 + `docker/llvm-vopd-pairing.patch` + `g++-14`), BetterBench v26.12.2.2

## Field Troubleshooting & Host Tuning (Lessons from Live TP4 Rigs)

Every item below came directly from diagnosing real multi-GPU R9700 setups running `RadianceTP4-Lab`. Apply the host setup first, then check the symptom table if something misbehaves.

### Recommended Linux Host Setup (128 GiB–256 GiB RAM, 4x R9700)

```sh
# 1. Kernel boot args (GRUB / systemd-boot): keep GPUs awake and IOMMU in passthrough
#    iommu=pt amdgpu.runpm=0

# 2. Prevent Linux memory compaction from freezing all 4 GPUs when 80-230 GiB is pinned
sudo sysctl -w vm.compact_unevictable_allowed=0
echo 'vm.compact_unevictable_allowed=0' | sudo tee /etc/sysctl.d/99-radiance.conf

# 3. Disable swap so host-pooled experts never fault to disk
sudo swapoff -a

# 4. Verify all 4 cards are at stock 0 mV, 210 W (210000000 uW), and not trained down to PCIe x1 (x8 or x16 is fine)
lspci -d 1002: -vv | grep -E "VGA|Display|LnkSta:"
grep -H . /sys/class/drm/card*/device/hwmon/hwmon*/power1_cap
```

Always pass `--ulimit memlock=-1` to `docker run` / Podman when pinning host pools or RAM Engram.

### Common Issues & Exact Fixes

| Symptom | Root Cause | Fix |
| --- | --- | --- |
| **`libavx: direct Engram requires an instance, i32/i64 IDs, contiguous E4M3/E8M0 planes and bf16 output`** (`RAD_E_UNSUPPORTED`) | `RADIANCE_ENGRAM_READER=hybrid` only supports **FP8 (`E4M3`/`E8M0`)** Engram (`fp8engram` / Flagship). It rejects **NF4 Engram** (`nf4engram` / Compact) in `libavx/avx_gemm.cpp`. | Unset `RADIANCE_ENGRAM_READER` (leave default `mapped`) on NF4 Engram or mixed NF4+FP8 servers. Only set `hybrid` on standalone FP8-Engram servers. |
| **Apparent "256K prefix cache limit"** (`Reused: 262,144` on 264K–278K turns while 255K–260K turns stayed <1 s TTFT) | `checkpoint-interval: 65536`. Radiance skips tail snapshots for the first `checkpoint-interval / 4` tokens past every interval boundary (`core/sched/scheduler.cpp`), creating a **16,384-token dead zone** right above `4 x 65,536 = 262,144`. | Set `checkpoint-interval: 16384` and `prefill-span: 1` (shrinks the dead zone from 16,384 to 4,096 tokens and clears the `--prefill-span 4 does nothing` warning). Optional: add `RADIANCE_DS41_TAIL_MIN=1024` for a 1K dead zone. |
| **Rank-0 GPU wedge / `MES REMOVE_QUEUE` timeout / sporadic wrong GEMM output (`hipBLASLt`)** | Any undervolt (`-30 mV` to `-70 mV`), GPU runtime PM sleep (`amdgpu.runpm=1`), or pushing tiered DeepSeek V4.1 past `c=4` (e.g., uncapped `c=8`/`c=16` BetterBench sweeps). | Return all cards to **stock `0 mV`** (keep `210 W` or stock power cap), boot with `iommu=pt amdgpu.runpm=0`, and cap DeepSeek V4.1 at `max-num-seqs: 4` (`c <= 4`). If a rank-0 wedge still reproduces at `0 mV` and `c <= 4`, A/B test with `RADIANCE_AQL_CHAIN=0` first to isolate chained AQL queue scheduling. |
| **Multi-second pauses across all 4 GPUs on 128–256 GiB hosts** | Linux default `vm.compact_unevictable_allowed=1` attempts to compact 80–230 GiB of pinned host pools when free RAM runs tight (`W device: ... vm.compact_unevictable_allowed is 1`). | Run `sudo sysctl -w vm.compact_unevictable_allowed=0` and persist it in `/etc/sysctl.d/99-radiance.conf`. |
| **Slow cold prefill (-31% to -62%) on disk Engram** | `RADIANCE_ENGRAM_ODIRECT=1` bypasses Linux's OS page cache, forcing repeated NVMe reads even on 128 GiB hosts. | Leave `RADIANCE_ENGRAM_ODIRECT` unset unless the host has almost zero spare RAM for page cache. On 128 GiB rigs running Compact (`103 GiB` NF4 Engram on `disk`), set `prefix-cache-mib: 0`, `prefill-staging: "off"`, and keep 25–35 GiB unpinned for OS page cache. |
| **~3x slower TP4 decode and prefill across every model** | One card trained down to PCIe `x1` (riser, bifurcation, or BIOS link power saving). | Check `LnkSta:` via `lspci -d 1002: -vv` and reseat/fix the affected slot or riser until every card reports at least `x8` (standard `x8/x8/x8/x8` bifurcation is fine; only `x1` link-down drops hurt). |

### `gfx1201` (R9700 / RDNA 4) Platform & Kernel Advisories

- **Linux kernel & AMDGPU stability:** Multi-GPU R9700 hosts pinning 80–230 GiB of coarse-grained host pools should run Linux `7.0+` (and avoid unverified early `7.3` regressions until KFD/MES queue teardown is confirmed) with `iommu=pt amdgpu.runpm=0` and `vm.compact_unevictable_allowed=0`. Note that `210 W` is the hardware minimum power cap on Radeon AI PRO R9700; to isolate a single suspect card at `0 mV`, cap max GFX clock (`-150` to `-200 MHz`) or test a small positive voltage offset (`+25 mV`) on that card rather than lowering wattage.
- **`hipBLASLt` BF16 `MT128x128x32 DTVB1` bug (`ROCm/rocm-libraries#18474`):** On `gfx1201`, that specific `hipBLASLt` BF16 kernel can intermittently miscompute ~1 in 400 GEMMs. Radiance's `libr4d` native WMMA/IQR/BF16 kernels bypass `hipBLASLt` on the inference hot path, so keep custom/native `libr4d` kernels active rather than routing production workloads through unpatched `hipBLASLt` BF16 kernels.
- **VRAM cache atomics (`global_atomic_add_f32` / seqlock caches):** On RDNA 4 (`gfx1201`), fine-grained cross-CU global atomics serialize heavily at L2. Prefer pure coalesced wave32 loads (e.g., `wave32` NF4 Engram gather without atomic VRAM cache) over software-managed atomic VRAM caches unless A/B silicon benchmarks prove a net gain.

### 128 GiB vs 256 GiB Host RAM Guidance (DeepSeek V4.1 Compact 2.48 bpw)

- **128 GiB host RAM:** Use `configs/ds41-v3-compact/tp4-ds41-128gib-4x512k.yaml` (or `tp4-ds41-128gib.yaml`) with `ngram-placement: disk`, `prefix-cache-mib: 0`, `prefill-staging: "off"`, `checkpoint-interval: 16384`, and `prefill-span: 1`. All routed experts still fit 100% in VRAM + pinned host RAM (zero NVMe expert spill), while leaving ~25–35 GiB of unpinned RAM so Linux page-caches hot NF4 Engram rows automatically.
- **256 GiB host RAM:** Use `configs/tp4-ds41-v3-compact-256gib.yaml` with `ngram-placement: ram` (pins the full 103 GiB NF4 Engram table in RAM alongside the 86 GiB expert pool) and `RADIANCE_DS41_PACK_KV=global`, `RADIANCE_HOST_COARSE_MAPPED=1`, `RADIANCE_DS41_PREFILL_PIPE=1` (leave `RADIANCE_ENGRAM_READER` unset).

## Active Production Models (`v2.14.0` + TP4-Lab Build, ABI 54)

The live canonical benchmark table, SVG chart, and per-model production configs are maintained automatically from `docs/benchmarks/history.json` in [`README.md`](README.md#active-production-models--verified-configs) and the interactive dashboard at [pearcenator.github.io/RadianceTP4-Lab](https://pearcenator.github.io/RadianceTP4-Lab/). Default live model on `aibuild:11437`: **DeepSeek V4.1 Compact 2.48 bpw** ([`configs/tp4-ds41-v3-compact-256gib.yaml`](configs/tp4-ds41-v3-compact-256gib.yaml), `RADIANCE_DS41_PACK_KV=global`).

### Active `v2.14.0` Highlights (`ABI 54`, `210 W / 0 mV`, `tp-wire: exact`)

- **Base release & merge notes:** Rebased on upstream **Radiance `v2.14.0`** (`9de96b5f`, `RAD_ABI_VERSION = 54`), dropping 22 carried PRs merged upstream and narrowing `#1703` to `r4d_gemm_w4a8_prefill.hip`, leaving 11 carried PRs plus the TP4-Lab kernel, preset, and plugin stacks.
- **Regression & stability fixes:** Fixed the Mistral Flash v2 `c=8` regression (`parts>=2` dead-WG early-exit and `dec_map GO(2,2)` gate in `r4d_moe_iqr.hip`, single-gather `ye` cache and `nbw<=8` cap in PR #48 gather-AR), fixed GitHub Issue #38 (`prefix-cache-mib > 0` AQL queue wedge via GPU-completion-aware `g_card_aux_sig`), fixed a mixed-batch buffer-aliasing bug in `arch/raon1mini/rad_block_raon_rda.h`, integrated PR #50 (`r4d_ar_wres_word` zero-scratch) and PR #40 (`configs/tp2-hy41-flash.yaml`), and rebuilt out-of-tree `RadianceOpenCast` against ABI 54 (`build-abi54`).
- **Dashboard & KLD policy:** `64K` cold prefill is the sole headline prefill metric alongside per-lane and aggregate `c=1/2/4/8` concurrency, a Speed vs. Native-Reference KLD frontier chart, and a zero-scroll Run Ledger across the dashboard, SVG, and `README.md`. All published mean KLD and Top-1 scores are full-vocabulary (`--kld-top 0`) measurements against original native unquantized release checkpoints with a hard `0.035` ceiling.

### Historical Wave 5 Results (`v2.12.1`, `210 W / -70 mV`, `tp-wire: exact`)

- **Muse Glimmer 1.5 30B `IQ8R` Wave G0 (`--passes 5`, `d15`):** `couple_d15` (`draft-coupling: "on"`, `draft-verify: traversal`, `draft-suffix: "off"`) hit **`263.1 tok/s`** (`p99 21.8 ms`, `TTFT p50 83 ms`, `file_edit 339.1`, `summarization 384.6`); `base_d15` `251.3` (`16K/32K/64K` PF `5,384 / 5,436 / 5,196 tok/s`); `both_d15` `248.9`; `suffix_d15` `220.9` (`draft-suffix` hurts DFlash2 `d15`).
- **DeepSeek V4.1 V2 Engram A/B (TP4 `256 GiB`, `--passes 3`, cold cache on disk arms):**
  - `ram` (103 GiB pinned, `212 s` boot): `118.8 tok/s` (`p99 26.5 ms`, `TTFT 100 ms`), PF `2K 3,635 / 8K 4,500 / 16K 6,066 / 32K 6,136 / 64K 6,465 tok/s`.
  - `disk` (OS page cache, `prefix-cache-mib: 0`, **`32 s` boot**): **`120.6 tok/s`** (`p99 28.4 ms`, `TTFT 115 ms`), PF `2K 2,730 / 8K 3,579 / 16K 4,754 / 32K 5,546 / 64K 6,161 tok/s` (**95% of pinned RAM at 64K**, 6.6× faster boot).
  - `disk` + `RADIANCE_ENGRAM_ODIRECT=1` (`32 s` boot): `114.7 tok/s` (`p99 27.6 ms`, `TTFT 120 ms`), PF `2K 1,793 / 8K 2,029 / 16K 2,304 / 32K 2,248 / 64K 2,478 tok/s` (**-62% cold prefill** — only use when RAM-starved).

- **DeepSeek V4.1 V2 Engram A/B (TP2 `128 GiB` cgroup cap, `--passes 3`, cold NVMe):**
  - `disk` (OS page cache, `34 s` boot): `59.4 tok/s` (`p99 69.8 ms`, `TTFT 483 ms`), PF `2K 869 / 8K 1,672 / 16K 3,127 / 32K 3,569 / 64K 3,629 tok/s`.
  - `disk` + `RADIANCE_ENGRAM_ODIRECT=1` (`32 s` boot): `59.7 tok/s` (`p99 69.4 ms`, `TTFT 486 ms`), PF `2K 804 / 8K 1,298 / 16K 2,180 / 32K 2,469 / 64K 2,516 tok/s` (**`O_DIRECT` cuts prefill by ~31% even at 128 GiB** — leave off by default).
- **Muse Glimmer 1.5 30B `bf16` KV + Concurrency × Depth (`v2.12.1`, `draft-coupling: "on"`):**
  - `bf16` KV (`couple_d15`): **`270.8 tok/s`** (`p99 21.6 ms`, `TTFT 84 ms`, `16K/32K/64K` PF `5,473 / 5,393 / 5,136`) — beats `i8` KV (`258.3–263.1`) with zero KV quant loss.
  - Concurrency (`i8` KV, `48/48` ok): `d15` wins `c=1` (`228.9 agg`, `291.0` med/req); **`d7`** wins `c=2` (`359.3`) & `c=4` (**`561.6`** vs `387.1` at `d15`); **`d3`** wins `c=8` (**`724.2`**, `150.6 ms` TTFT).
  - Wave G1 (`57741810`): `o.repl_layers=true` **NO-GO** (`246.2 tok/s`, `+3.0 ms/step`, `p99 24.7 ms`; flipped default back to `false`, opt-in `RADIANCE_DF2_REPL=1`); `KW=8` `ngrp=26` + `g256` DFlash2 multi-ops + `16 MiB` prefetch held `266.3 tok/s` (`p50 20.5–20.7 ms`, `16K PF 5,482`), **`r4d_selftest gemm_i8a8_multi_m16` passed 100%** (incl. `ngrp=9, 26`).
- **`PrefillStager` ON vs OFF A/B (Mistral Flash 422B Pruned `IQ3R` GPTQ, TP2 `192 GiB`, `RADIANCE_PREFILL_STAGER=0`):**
  - Stager ON (`4.36 GiB` ring): `49.4 tok/s` (`p99 93.0 ms`), `2.42 GiB` KV/card (`1.8` sessions), PF `2K 623 / 8K 1,190 / 16K 1,498 / 32K 1,517 / 64K 1,504 tok/s`.
  - **Stager OFF:** **`49.9 tok/s`** (`p99 91.4 ms`), **`6.78 GiB` KV/card (`5.7` sessions, `2.8×`)**, PF **`2K 1,032 (+65.7%) / 8K 1,701 (+43.0%) / 16K 1,952 (+30.3%) / 32K 1,975 (+30.1%) / 64K 1,986 (+32.1%) tok/s`**!
- **Mistral Flash 422B TP4 `16K` chunk prefill comparison (matching Gostar's `16384` chunk, `max_num_seqs: 2`, `tip-only`, `RADIANCE_PREFILL_STAGER=0`, `host-pool-mib: 90112`):**
  - PF `2K 3,261.0 / 8K 4,277.7 / 16K 4,318.0 / 32K 4,440.7 / 64K 4,544.1 tok/s` (`+10.1%` over Gostar's `4,129 tok/s` at 64K). `2K–32K` trailed our `4K` preset (`3,514 / 4,342 / 4,610 / 4,598 / 4,523`) because the `16K` arena took `6.66 GiB/card` from experts, so `4K` stays default.
- **Muse Glimmer 1.5 30B Wave G2 shootout (`v2.12.1`, `bf16` KV, `d15`, `tp-wire: exact`, `--passes 5`):**
  - `draft-verify: block` on TP4 stock `IQ8R` (`tp4-main-v2121-g1`): **NO-GO** (`227.1 tok/s`, `p99 23.9 ms`, `TTFT 89 ms`, `-14.7%` vs `traversal` `266.3 tok/s`).
  - **TP4 (`4× R9700`):** Stock `IQ8R` (`34.04 GiB`) **`270.8 tok/s`** (`p99 21.6 ms`, `TTFT 84 ms`, `16K/64K` PF `5,473 / 5,136`) > `eniga` `dyn8-i8` (`36.29 GiB`) `252.1 tok/s` (`p99 22.5 ms`, `16K/64K` PF `5,376 / 5,002`) > `keptn` KTQ Rev 2.1 `h750-iq8r` (`32.50 GiB`, `+0.00080` wt2 KLD) `230.7 tok/s` (`p99 26.6 ms`, `TTFT 101 ms`, `16K/64K` PF `5,245 / 4,952`; `c=1..8`: `192.7 / 292.4 / 385.7 / 408.3` — `c=8` dropped `-40%` vs stock because `int8_verify` auto-disables above `5.10 bpw`).
  - **DFlash2 tree (`RADIANCE_MUSE_DRAFT_TREE=1`) on `h750-iq8r` TP4:** **`245.1 tok/s`** (`p99 26.1 ms`, **`+6.2%`** over coupled chain `230.7 tok/s`) — top Wave G3 target for stock `IQ8R`.
  - **TP2 (`2× R9700`):** Stock `IQ8R` **`167.7 tok/s`** (`p99 36.0 ms`, `TTFT 108 ms`, PF `2K 3,674 / 8K 3,920 / 16K 3,957 / 32K 3,882 / 64K 3,676`) > `keptn` `h750-iq8r` `155.3 tok/s` (`p99 36.7 ms`, `TTFT 139 ms`, PF `3,006 / 3,182 / 3,186 / 3,139 / 3,008`) > `eniga` `dyn8-i8` `153.6 tok/s` (`p99 36.8 ms`, `TTFT 115 ms`, PF `3,528 / 3,789 / 3,815 / 3,741 / 3,548`). `2× TP2` on stock `IQ8R` yields `~335 tok/s` aggregate.
- **Muse Glimmer 1.5 30B Wave G3 `draft_tree` on stock `IQ8R` (opt-in `RADIANCE_MUSE_DRAFT_TREE=1`, `attn_paged_qrow_tree` via `libr4d_museglimmer.so`, `bf16` KV, `d15`, smoke `17×23=391` exact):**
  - **TP4:** **`270.0 tok/s`** single-stream (`p99 24.9 ms`, `TTFT 86 ms`, `16K/64K` PF `5,301 / 5,152`; `+3.3 ms` p99 vs `couple_d15` because `op_attn_tree` skips `attn_decode_ghq` fusion). Concurrency (`48/48` ok, auto short-block 7-node tree from `c=2` on): `c=1 224.2`, **`c=2 356.5 (+6.9%)`**, **`c=4 553.2 (+42.9% vs 387.1)`**, `c=8 658.2`.
  - **TP2:** **`179.2 tok/s`** (**`+6.9%`** vs `couple_d15` `167.7 tok/s`, `p99 36.9 ms`, `TTFT 109 ms`, PF `2K 3,701 / 8K 3,941 / 16K 3,967 / 32K 3,892 / 64K 3,680`) — **`2× TP2` ≈ `358 tok/s` aggregate**.
  - Fused `muse_attn_paged_gate_tree`: **NO-GO** (`265.5 tok/s` / `p99 25.7 ms` TP4, `177.6 tok/s` TP2; reverted to `attn_paged_qrow_tree`).
- **Qwen 4 35B OpenCast `v2.12.1` isolated sweep (`opencast 4.1.0`, `OPENCAST_BUNDLE` + `RADIANCE_AR_CODED=1` + `RADIANCE_HC_QUANT_E4M3=1`, `--passes 5`):**
  - `8K / 24G` (parity vs `v2.12.0` `438.4 tok/s`): `452.6 tok/s` (`+3.2%`, `p99 12.1 ms`, `18.14 GiB` KV, PF `8K 10,406 / 16K 10,511 / 32K 10,490 / 64K 10,617`).
  - **`4K / 24G` (winner):** **`456.0 tok/s` (`+4.0%` vs `v2.12.0`)**, `p99 12.1 ms`, **`19.57 GiB` KV (`+7.9%`, `6.5` sessions)**, PF **`2K 10,422 / 8K 11,301 (+8.6%) / 16K 11,399 (+8.4%) / 32K 11,267 (+7.4%) / 64K 11,173 (+5.2%)`**.
  - `8K / 48G / tip-only`: `449.2 tok/s` (`p99 12.3 ms`, PF `16K 10,514 / 64K 10,556`), pinned host checkpoint RAM dropped **`9.56 -> 2.12 GiB` (`-7.44 GiB`)**.

### Mistral Flash 422B `pearce-165g` Wave 4 (v2.12.0, `bf947001`)

- **Quality (`kld-pruned-tier0`, 85,836 tok / 61 docs):** `KLD mean 0.011739 / p99 0.12386 / Top-1 96.245% / PPL 3.4187` (beats Gostar `160.46 GiB` `0.014639 / 0.15541 / 95.698% / 3.4192`; stock `IQ3R-S` `176.27 GiB` is `0.010360 / 0.10974 / 96.421% / 3.4222`). Refusal probe: `12/12` clean, `0` refused.
- **TP4 `256 GiB` (`--passes 20`, `draft-suffix: "on"`):** `143.8 tok/s` weighted (`p99 26.7 ms`, `TTFT p50 104 ms`), prefill `2K 3,514 / 8K 4,342 / 16K 4,610 / 32K 4,598 / 64K 4,523 tok/s`, concurrency (`48/48` ok) `c=1 131.6 agg / c=2 185.5 / c=4 238.1 / c=8 294.5`.
- **TP2 `192 GiB` (`--passes 5`, zero disk paging, `draft-suffix: "on"`):** `49.4 tok/s` weighted (`p99 93.0 ms`, `TTFT p50 711 ms`), prefill `2K 623 / 8K 1,190 / 16K 1,498 / 32K 1,517 / 64K 1,504 tok/s`.
- **Prior `#1592` A/B (stock `IQ3R-S`, v2.12.0):** `RADIANCE_ML5_WRN_FUSE=1` hit `134.0 tok/s` (`2,929 tok/s` 16K PF) vs `WRN_FUSE=0` `121.7 tok/s` (`2,873 tok/s` 16K PF).

## v2.12.0 Rebase Issues & Fixes

1. **Upstream `--draft-vocab` coupled MTP regression (fixed in [PR #1596](https://codeberg.org/StillDeadcode/radiance/pulls/1596)):** `libgeneric/gen_rowtopk_bf16.hip` added the single-row `dsp8_s1`/`dsp8_s2` fast path without mapping `T_IDS`, emitting raw local column indices across TP ranks (~60% decode loss on Mistral Nano 95B and Flash 422B with `--draft-vocab` and `temp > 0`). Passing `IDS` into `dsp8_s2` restores coupled drafting while keeping the fast path active.
2. **PR `#1515` `router_fuse` conflict:** Upstream v2.12.0 cleared `c.router_fuse = 0` for all `router_score` in `arch/common/rad_block_moe_q.h:1028`, bypassing `#1515`'s fused `sigmoid_logit` path. Exempting `sigmoid_logit` with `c.n_group <= 1` restores it.
3. **Default `--draft-hybrid on` vs local `--draft-confidence`:** Upstream v2.12.0 set `Config::draft_hybrid = true` (`core/rad_core.h:1483`), which causes startup refusal on DeepSeek presets using local `--draft-confidence`. Fixed by adding `draft-hybrid: "off"` to all 21 `configs/tp*-ds41-*.yaml` presets + `tools/ds41_presets.py` and auto-disabling default `draft_hybrid` in `core/sched/scheduler.cpp`.
4. **Local `ar_mhc_pcn` `M=96` entry guard mismatch:** `libr4d/r4d_rows.cpp` and `r4d_ar_mhc_pcn.hip` already allow `M <= 96`, but `kernelcommon/rad_ar_entry.h` still capped `mhc_tail_nbt` and `rad_ar_mhc_post_collapse_rmsnorm` at `M=32`, aborting DS41 step 826 at `M=87`. Updated both guards to `96` (keeping `32` for `world == 6` and `wire == 6`).
5. **Glimmer 1.5 `dflash2` block depth:** v2.12.0 uncapped `dflash2` from depth 7 to 15 (and rejected non-power-of-two depth 11). Set `configs/tp4-muse-glimmer-1.5.yaml` to `num-speculative-tokens: 7`.
6. **ERNIE 5.5 Flash chat template path:** Updated `configs/tp4-ernie55-flash.yaml` to `/models/ernie55-u21/ernie55-chat-template.jinja`.
7. **Carried upstream PRs:** Tracked live in `docs/carried_prs.json` and auto-synced into `README.md` via `scripts/sync_upstream_prs.py` (daily `radiance-pr-checker.timer` at 7:00 a.m. CST on `aibuild`).
8. **Post-v2.12.0 host-test & regression fix pass (`146eb1fc`):** Fixed all 6 reproduced host unit failures (`abi_layout_test`, `plugin_test`, `format_test`, `relayout_iqr_test`, `arch_test`, `ref_test`) plus restored `draft_hybrid` default off, AQL peer-barrier gating, twoshot TP4 ring order, Glimmer `d15`, `i8a8` wide `KW=8` (`SINGLE=false`), and `ar_mhc_post_wide_launch` `M<=96` (`211/211` host `-L unit -LE gpu` passing, 2 skipped).
9. **`reasoning_effort` server fix pass & `block-fp8` refusal (post-`146eb1fc`):** Fixed 7 `reasoning_effort` bugs across `oai.cpp`, `oai_responses.cpp`, `admin.cpp`, `server.cpp`, and `engine_diagnose.cpp` (integer `1..100` handling, `"xhigh" -> "100"` under `RADIANCE_DS41_EFFORT_TIERS=1`, probing `template_accepts_int_effort` so non-DeepSeek models stay untouched, mapping deployment defaults before `is_off_effort`, ignoring `null`/`""` kwargs, syncing `enable_thinking` in place, and `/tokenize` + `/v1/responses` + diagnose parity), and added a clear `"block fp8"` refusal for retired `fp8_e4m3*e8m0[32x32]` weights (`arch/common/rad_linear.h`).
10. **Playbook & queue:** Reusable workflow lives at [`docs/PEARCE_MODEL_OPTIMIZATION_RUNBOOK.md`](docs/PEARCE_MODEL_OPTIMIZATION_RUNBOOK.md); active Wave 5 and Muse Glimmer 1.5 `IQ8R`/KTQ queue lives at [`docs/OPTIMIZATION_QUEUE.md`](docs/OPTIMIZATION_QUEUE.md).
11. **`v2.12.1` merge (`b5ffb266`, Gitea PR #37):** Merged upstream `60883f88` (plugin ABI unchanged from `v2.12.0`; 0 of 20 carried PRs superseded). Resolved 5 textual conflicts, kept `loc_forget()` on `aql.cpp`'s `pin_job_join` fast path, wrapped `engine_bringup.cpp`'s `else if (card)` pinning span in `TpCardPause` for gfx1201 CWSR safety, and kept `r4d_gemm_bf16_nt_m64.hip` 1D grid fix. Verified `211/211` host unit tests passing (0 failed) on `/srv/radiance-flash/tp4-main-v2121/build`.

## Standing Automatic Checklist (Every Push, Rebase, or Benchmark Run)

Whenever a push, rebase, or benchmark pass lands in this repo, automatically run all of the following without waiting to be asked:
1. For any significant update (new speed record, kernel/arch/scheduler change, preset/context change, bug fix, or merged PR), add or refresh the top entry in `docs/highlights.json` with a CST date and plain-English "from X to Y" summary.
2. Ingest any new BetterBench JSON runs via `scripts/record_benchmark.py` (or run `python3 scripts/record_benchmark.py --render-only`) so `docs/benchmarks/history.json`, `docs/highlights.json`, `docs/benchmarks/summary.svg`, `README.md` (Recent Highlights + Active Production Models), and `docs/index.html` (interactive GitHub Pages dashboard) stay in exact sync.
3. Re-sync the live Codeberg PR table via `python3 scripts/sync_upstream_prs.py --write` whenever carried upstream PRs change.
4. Run `./scripts/pr_gate.sh --base origin/main` (and keep `.githooks/pre-push` active via `git config core.hooksPath .githooks`).
5. Merge cleanly into `main` via Gitea PR (`origin`), push `main` to GitHub (`github`), verify `HEAD == origin/main == github/main`, and confirm GitHub Pages (`pearcenator.github.io/RadianceTP4-Lab/`) reports `status: built`.

## Container Image (GHCR)

Pre-built 4x R9700 (`gfx1201`, ABI 54) lab runtime images are published to GitHub Container Registry at **`ghcr.io/pearcenator/radiance-tp4-lab:latest`** (and pinned per release as `:vX.Y.Z-tp4lab.<N>` and `:sha-<short7>`):

```sh
docker pull ghcr.io/pearcenator/radiance-tp4-lab:latest
docker run --rm -it --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined --ipc=host \
  -p 11437:11437 \
  -v /srv/models:/models:ro \
  -v "$PWD/configs:/configs:ro" \
  ghcr.io/pearcenator/radiance-tp4-lab:latest \
  --config /configs/tp4-hy41-flash.yaml
```

## Building for 4x R9700 (`gfx1201`, ROCm 10.1.0-full)

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_WITH_FFMPEG=ON \
  -DRAD_GPU_TARGETS=gfx1201
cmake --build build -j
```

If serving Qwen 4 35B OpenCast, build the v2 `RadianceOpenCast` plugin in `Release` mode against this tree's `abi/` headers (for ABI 54) and copy `opencast.so` into `build/radiance_home/kernels/opencast.so`.

## DeepSeek V4.1 Uncensored Control Vectors (GLP v3 + DSpark)

See [`docs/DEEPSEEK-CONTROL-VECTORS.md`](docs/DEEPSEEK-CONTROL-VECTORS.md) for the 3-line YAML setup (`control-vector: "off"`, `control-vector-file`, `control-vector-variant: uncensored`) to run GLP v3 refusal steering alongside full DSpark speculative decoding with zero stock speed loss and zero model reloads.
