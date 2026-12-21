# Radiance Learnings

Cross-session experiential lessons for Radiance (5-section taxonomy, soft cap 80).

## Patterns That Work

- **2026-12-19** · `quant-recipe` · Prefer uniform `group=128 scale=bf16 transform=fwht128` over `group=256 scale=u8 scale2=bf16` for rotated int8 trunks on TP4 when any column-sharded linear has `K / 4` divisible by 128 but not 256 (Nano `gdp_out` `384`, Muse Glimmer `ffn_down` `4992`). Action: Default new TP4 rotated-int8 recipes to uniform `group=128 scale=bf16` unless VRAM is tight enough that ~0.5% scale overhead matters. Confidence: high. Branch: main@5924c3cb. [empirical: diff of data/recipes/nemochonk-nano-iq8r-head.recipe (9b94d288) vs nemochonk-nano-iq8r-head-tp4.recipe (131f4216) and museglimmer-30b-iq8r.recipe (37af81d9)]
- **2026-12-19** · `quant-recipe` · Quantising `mtp.eh_proj.weight` at the trunk's rotated int8 group unlocks fused MTP concat-norm quantisation (`arch/mistrallarge5/rad_block_ml5_mtp.h`), and quantising `mtp.draft_head.weight` (`codes=u2 zero=u8 group=128 scale=f16`) speeds up speculative drafting. Action: Explicitly include drafter projection and draft-head rules whenever converting a model with MTP or DFlash weights. Confidence: high. Branch: main@5924c3cb. [empirical: arch/mistrallarge5/rad_block_ml5_mtp.h (25815b80) lines 162-165 and data/recipes/nemochonk-nano-iq8r-head.recipe (9b94d288)]

## Mistakes to Avoid

- **2026-12-19** · `quant-recipe` · L-001 · status: pending · kind: technical
  - Symptom: `*blk.*` recipe globs silently leave `mtp.eh_proj.weight` and `mtp.draft_head.weight` unquantised, and `group=256` breaks TP4 column sharding when `K / 4 % 256 != 0`.
  - Rule: List trunk and drafter tensor patterns explicitly instead of relying on `*blk.*` globs, and verify `(K / 4) % group == 0` for every `RAD_SHARD_COL` linear before running `rad-convert`.
  - Check: `grep -n "RAD_SHARD_COL" arch/mistrallarge5/*.h arch/mistrallarge5/*.cpp arch/museglimmer/*.cpp`
  - Evidence: b9550fb1, 2026-12-19, diffing `nemochonk-nano-iq8r-head.recipe` against `nemochonk-nano-iq8r-head-tp4.recipe` and checking `museglimmer-30b-iq8r.recipe` `ffn_down` (`19968 / 4 = 4992`).
  - Scope: `data/recipes/*.recipe`, `rad-convert`
  - Models: operator-and-assistant
  - Citations: {data/recipes/nemochonk-nano-iq8r-head.recipe, 9b94d288}, {data/recipes/nemochonk-nano-iq8r-head-tp4.recipe, 131f4216}, {data/recipes/museglimmer-30b-iq8r.recipe, 37af81d9}, {arch/mistrallarge5/rad_block_ml5_mtp.h, 25815b80}
  - Projection: none · Review: 2027-03-19

## Domain Knowledge

- **2026-12-19** · `quant-recipe` · Check upstream `data/recipes/` after every Radiance version bump before carrying a custom TP4 recipe forward, since upstream v2.11.0 superseded the custom Nano TP4 workaround with uniform `group=128` plus full MTP coverage. Action: Diff upstream recipes against custom TP4 recipes during rebase and retire redundant forks. Confidence: high. Branch: main@5924c3cb. [empirical: data/recipes/nemochonk-nano-iq8r-head.recipe (9b94d288) vs nemochonk-nano-iq8r-head-tp4.recipe (131f4216)]

## Open Questions

## Consolidated Principles
