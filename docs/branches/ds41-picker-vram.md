# ds41-picker-vram: let the exclusive DeepSeek fleet size GPU memory from actual free VRAM

Branch: `bugfix/ds41-picker-vram` (base `main`, main `2ab0a6fc`, PR #119). Pull request: Gitea `pearce/radiance-tp4-lab` PR #120.

## Goal

Config-only correction to `configs/tp4-ds41-v3-exclusive-256gib.yaml`: replace the literal `gpu-memory-mib: 32256` with `gpu-headroom-mib: 96`, preserving every other byte of the file. No engine, script, preset, dashboard data, model client or hook changes.

Merge summary: `docs/merges/2026-12-31-ds41-picker-vram.md`.

## Decisions

- **Why the fixed claim failed.** The first live attempt against the exclusive two-model config failed before any model loaded: the host had 31622 MiB free against a hard 32256 MiB claim. In `core/fleet/fleet.cpp`, `use_broker` for more than one configured model pins the claim with an explicit `gpu-memory-mib` value, and `recompute_headroom_locked` plus the grant path then treat that value as a hard requirement.
- **Use the flexible headroom default.** Replacing `gpu-memory-mib: 32256` with `gpu-headroom-mib: 96` switches the fleet to its default 96 MiB headroom so the grant sizes GPU memory from actual free VRAM instead of a pinned absolute MiB figure. This matches other TP4 configs that use `gpu-headroom-mib` (for example `configs/tp4-hemmingway-1.5.yaml` uses 96).
- **Exact byte-only edit.** Only the one line changed: `  gpu-memory-mib: 32256` became `  gpu-headroom-mib: 96`. All comments, scheduler timings, model keys, paths, host cap and loopback settings are byte-identical to PR #119.
- **Host-adapted SHA.** Replacing only the `server.host` line value (`127.0.0.1` to `0.0.0.0`) in the revised file yields SHA-256 `8c5956134c3fcbf8ef7b828354d625742d639242d14a879e8b9ad8a86db911c8`, the expected revised-byte host-adapted hash. The unmodified file's own SHA-256 is `a9b3a6c317e60820b83f36ac6b1218434225e18314920602a1d2a3360e5d8bd3` before host adaptation.
- **Highlights lockstep.** The top existing opt-in picker entry in `docs/highlights.json` was updated in place to mention the VRAM correction (`gpu-headroom-mib: 96` instead of the fixed 32256 MiB claim). No performance, speed, quality or live-success claims were added, and the measured runtime `build_label` is unchanged. `python3 scripts/record_benchmark.py --render-only` regenerated `README.md`, `docs/benchmarks/summary.svg` and `docs/index.html`, then `--check` confirmed exact sync.

## Checks run

All checks ran from this worktree; no live host access, GPU run, start, activation or hardware change happened in this branch job.

1. Byte-level edit confirmation: Python read the config bytes before and after; exactly one occurrence of `gpu-memory-mib: 32256` was replaced by `gpu-headroom-mib: 96`, and `git diff` shows one changed line.
2. Host-adapted SHA-256 (only `  host: 127.0.0.1` changed to `  host: 0.0.0.0`): `8c5956134c3fcbf8ef7b828354d625742d639242d14a879e8b9ad8a86db911c8`, matching the required hash.
3. `python3 scripts/record_benchmark.py --render-only` then `python3 scripts/record_benchmark.py --check`: exit 0, "Benchmarks & dashboard in sync (history.json + highlights.json == summary.svg == README.md == docs/index.html)".
4. `python3 scripts/check_radiance_yaml.py configs/tp4-ds41-v3-exclusive-256gib.yaml`: exit 0, only the same two advisory `draft-coupling: on` + `draft-max-lanes: 6` warnings the PR #119 config already emitted.
5. Through `python3 ~/GitPearce/harness/runtime/pi/test_run.py --timeout 600 --stall 300 -- ./scripts/pr_gate.sh`: exit 0 (all stages, including the dashboard lockstep, YAML/tp-wire checks, and the changed-file hygiene checks).
6. Parent-reported (not rerun in this branch job): the live image's `radiance --check` and `/admin/reload/check` accepted the exact revised bytes, and an invalid control was rejected. No live serving or model-load success is claimed here; the parent checks live behavior separately.

## Open questions

None blocking. Live hot reload and serving verification remain parent-owned and separate from this PR; this branch makes no live-success claim.
