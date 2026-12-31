# A config template now lets one loopback Radiance server offer DeepSeek V4.1 V3 Flagship and Compact through one picker

Branch: chore/ds41-v3-exclusive-picker

PR #119.

## What changed for you

- There is a new opt-in config template that serves both DeepSeek V4.1 Flash V3 models from one server on `127.0.0.1:11437`: Flagship 3.19 bpw as `deepseek-v4.1-flash` (also `deepseek41` and `deepseek-v4.1-flash-1214`) and Compact 2.48 bpw as `deepseek-v4.1-flash-compact` with no aliases.
- The two models share an exclusive group, so the server swaps them on demand instead of holding both: only one is resident at a time, neither is preloaded or pinned, and no parked copy is kept in host RAM. There is no idle timer; an idle model is unloaded only when a request for the other model needs its room.
- Memory limits come from the operator setup: 32256 MiB GPU and 225280 MiB shared host cap, with Flagship using a 135168 MiB host pool and disk n-gram Engram and Compact using 81920 MiB and RAM n-gram Engram. Both keep the TP4 V3 FP8 KV, 262144 context, 8-lane settings and refuse weights disk spill.
- A new highlights entry was added and `README.md`, `docs/index.html` and the summary image were re-rendered in lockstep; benchmark data and historical claims are unchanged.

## What you need to do

1. You: nothing is required before merging; the parent session already verified the mounted `.rad` and profile pairs, the `/models` assets, and the current image's `radiance --check` for both the host-adapted candidate and the original config, with duplicate alias, missing exclusive member and bad timing controls rejected.
2. Parent session: optional live activation on the serving host is parent-owned and separate from this PR; the template is not started or activated by the branch.

## Recommendations

None.

## Limits and risks

- This branch was not started, benchmarked or activated, and no live host, GPU run or C++ build happened here. Observed checks: the YAML checker exits 0 with only the two advisory draft-max-lanes warnings the Compact baseline also emits, Python checks cover alias collisions, exclusivity, distinct profile mapping and exact key deltas, and the dashboard check and pull-request gate pass.
- Swap timing is bounded, not an infinite guarantee: `swap-hold` 240s keeps a model resident while it has work, up to 240s into a waiting request's wait (the parser rejects `swap-hold` at or above `load-timeout`), then eviction starts and `drain-timeout` 3600s lets in-flight responses finish. Waiting clients can still hit the 300s load timeout, and a response still open after 3600s can still be ended.
- The template binds loopback only with no API key; add `api-key-env` and `allow-host` before binding any non-loopback address.

## Where to look

- PR: Gitea `pearce/radiance-tp4-lab` PR #119
- Branch record: `docs/branches/ds41-v3-exclusive-picker.md`
- Config: `configs/tp4-ds41-v3-exclusive-256gib.yaml`
- Highlight: `docs/highlights.json` (top entry, Dec 31, 2026)
