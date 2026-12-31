# The exclusive DeepSeek picker config now sizes GPU memory from actual free VRAM instead of a fixed 32256 MiB claim

Branch: bugfix/ds41-picker-vram

PR #120.

## What changed for you

- The opt-in DeepSeek V4.1 V3 exclusive picker config now uses the 96 MiB default GPU headroom (`gpu-headroom-mib: 96`) instead of a fixed 32256 MiB GPU memory claim.
- The exclusive fleet can now grant GPU memory from the machine's actual free VRAM, avoiding the hard 32256 MiB versus 31622 MiB available failure seen on the first load attempt.
- Every other byte of the template is unchanged: same two models, exclusive swap behavior, host cap, timings, paths and loopback-only server settings.
- The existing top picker highlight now mentions this VRAM correction, with the dashboard, README and summary image re-rendered in lockstep and no new performance claims.

## What you need to do

1. Parent session: verify the live host with your separate hot reload; this branch does not touch the running service or claim any live success.

## Recommendations

None.

## Limits and risks

- Only the one config line changed; this branch ran YAML lint, dashboard render and check, byte-level SHA confirmation and the pull-request gate. No live host, GPU load, engine build or activation ran here.
- The parent reported that the live image's `--check` and `/admin/reload/check` accepted these revised bytes and rejected an invalid control; that was not rerun in this branch job, and no model-load or serving success is claimed.

## Where to look

- PR: Gitea `pearce/radiance-tp4-lab` PR #120
- Branch record: `docs/branches/ds41-picker-vram.md`
- Config: `configs/tp4-ds41-v3-exclusive-256gib.yaml`
- Highlight: `docs/highlights.json` (top entry, Dec 31, 2026)
