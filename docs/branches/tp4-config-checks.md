# tp4-config-checks: two offline config validators

Branch: `chore/tp4-config-checks` (base `main`, Radiance v2.11.0, commit 127f164)

## Goal

Port two optional, offline, stdlib-only validators into the lab, with their unit tests, after checking each check against the native v2.11.0 parsers and narrowing any that claimed more than the parser does. Nothing here is wired into CMake, CI, Docker, `build.sh` or any test target, and nothing is a required gate.

Files: `scripts/check_radiance_yaml.py`, `scripts/check_radiance_recipe.py`, `tests/test_check_radiance_yaml.py`, `tests/test_check_radiance_recipe.py`, this record, and `docs/merges/2026-12-19-tp4-config-checks.md`.

## Decisions per check

### YAML: unquoted YAML 1.1 boolean (`unquoted-boolean`): dropped, replaced by `bad-on-off`

The premise is false for v2.11.0. The loader reads YAML with rapidyaml, which does not turn `on` into a boolean.

- `core/fleet/config.cpp:211` `scalar_text` passes the scalar's text through, quoted or not. `to_json` (config.cpp:266-278) only types the literal `true`/`false`, and only for free-form JSON values.
- The four keys (`draft-coupling`, `draft-depth-load`, `draft-depth-load-late`, `draft-suffix`) are `opt_bool(..., "on", "off", "off or on")` flags: `core/config.cpp:1237`, `1280`, `1294`, `1313`. `opt_bool` (config.cpp:283-296) uses exact `strcmp`, and the error is `--X takes off or on, not 'V'`.
- `tests/engine_e2e_test.cpp:883-884` shows `--draft-coupling yes` refused with that text.
- The shipped samples write an unquoted `on`: `deploy/compose/tp1.radiance.yaml:56,62` and `tp2.radiance.yaml:55,61`. The original script flagged all four lines (output below), so it would have told a user to change correct files.

Replacement `bad-on-off` (error): for those keys, the value, quoted or not, must be exactly `on` or `off`. `yes`, `true`, `On`, `maximal` are flagged because the flag parser refuses them. Values starting with `&*!|>[{` (anchor, alias, tag, block scalar, flow collection) are not judged because their text is unknown here. The CLI flag `--string-key` became `--onoff-key`.

### YAML: duplicate keys (`duplicate-key`): kept, scoped

`core/fleet/config.cpp:193-204` `children()` refuses a key given twice, and its comment says "YAML parsers keep both silently". It is called for the top level, sections, models, model keys and plugin-options (config.cpp:390, 421, 494, 537, 542, 557, 586, 689, 849, 866). Free-form JSON, MAP and LIST values are not covered: `to_json` (config.cpp:266) is last-wins, so the script's finding is accurate for mappings the loader walks and unverified for those. The script is block-style and line-based; flow mappings and `<<` merge keys are not interpreted (docstring says so).

### YAML: `draft-max-lanes` beside `draft-coupling` (`draft-max-lanes`): narrowed to an advisory warning

The claim "no-op beside draft-coupling" is not provable from YAML.

- `core/rad_core.h:1395-1399`: `--draft-max-lanes K` gates a block drafter and is "Ignored without a block drafter". `core/config.cpp:1187-1193` says the same. `core/sched/scheduler.cpp:409-412` logs "this deployment runs no block drafter ... (ignored)" when `prog.drafter.kind != RAD_DRAFT_BLOCK`; the gate itself is `scheduler.cpp:4864-4875`.
- `rad_core.h:1423` says `draft-coupling` applies to "a linear serial drafter (or DFlash2's block walk)". DFlash2 is a block drafter (`deploy/compose/unified-128.radiance.yaml:70`), so `draft-coupling: on` plus `draft-max-lanes` can be a working combination.

Now: it only fires when `draft-coupling` is exactly `on` and `draft-max-lanes` is a positive integer in the same block, it is a `warning`, the message says to check which drafter the model has, and a warning-only file exits 0. The old script exited 1 on warnings and treated `yes`/`true`/other words as "enabled"; neither matches the loader.

### Recipe: `brace-expansion`: kept

`core/format/recipe.cpp:25-37` `recipe_glob` handles `*` and `?` only; `core/format/recipe.h` documents the same. A pattern like `blk.{83,85}.x` loads without error and matches no brace-free tensor name, which is the mistake the check catches. The Python glob matches the C++ one (tests cover it).

### Recipe: `duplicate-option`: kept

`recipe.cpp:66-81` `add_option` refuses an option key given twice on one rule ("option 'K' given twice", line 76). The Python port reports it on the same condition.

### Recipe: `tp4-k` / `tp4-group` (`--check-tp4-k GLOB:K`): narrowed, wording only

Nothing in `recipe.cpp` knows about tensor parallelism, and v2.11.0 does not split K evenly in four everywhere:

- `arch/common/rad_arch.h:1254-1265` (`split_span`, `block_slice_128`) splits whole 128-column groups, with the remainder going to the first ranks.
- `arch/deepseek41/deepseek41.cpp:899-912` cuts the shared expert in 256-blocks (768/512/512/512, not 576 each).
- `arch/common/rad_block_moe_q.h:1610-1618` refuses a per-rank width that is not a multiple of `RAD_SCALE_GROUP` (128).
- `libr4d/r4d_selftest.cpp:21960` shows tensors that do split evenly (attn_output_b 4096 to 2048), so an even split is a real case, not a fiction.
- `group=` is the K-direction scale group (`docs/MOE-W4.md:79,89`, `docs/IQR.md:30-31`).

The check stays opt-in and is now described as an assertion the user supplies: "tensors matching GLOB have width K and are cut evenly in four". The `K % 4` finding now says there is no even K // 4 slice to check instead of "cannot be split across TP ranks". The glob is matched against the rule's pattern text, so a catch-all `*` rule is not matched by a narrower GLOB. Logic is unchanged.

## Recipe parser differences, scoped in the docstring (no new checks)

The Python port of `Recipe::add_text` (recipe.cpp:184-224) matches the native whitespace split (C-locale `isspace`), `#` comments anywhere, `$NAME`/`${NAME}` expansion (recipe.cpp:41-64) for `group=`, and the `rank:` prefix strip (recipe.cpp:90-125). It does not refuse what the native parser refuses: a one-word rule (recipe.cpp:205-208), a word that is not `key=value` (recipe.cpp:67-70), an unset `$NAME` in options other than a checked `group=` (recipe.cpp:72), a malformed `rank:` shape, or an unknown quantiser/option. `Recipe::add_flag` (recipe.cpp:226-260, the `--quant` spelling) splits options on commas and is not covered; in a file `codes=i4,group=128` is one option, which both sides agree on (new test `test_file_spelling_does_not_split_options_on_commas`). "No findings" therefore means these checks found nothing, not that the recipe loads.

## Checks run

All from the worktree, host only, no C++ binary built or run.

1. Requested command, through the harness runner: `python3 ~/GitPearce/harness/runtime/pi/test_run.py --timeout 600 --stall 300 -- python3 -m unittest -v tests/test_check_radiance_yaml.py tests/test_check_radiance_recipe.py`: `Ran 76 tests ... OK` (34 YAML, 42 recipe).
2. Lab parent's discover command: `python3 ~/GitPearce/harness/runtime/pi/test_run.py --timeout 600 --stall 300 -- python3 -B -m unittest discover -s tests -p 'test_check_radiance_*.py'`: `Ran 76 tests ... OK`.
3. The YAML tests were rewritten for the narrowed semantics. A grep for `string_key`, `string-key`, `YAML 1.1` and `unquoted` over the tests and the script finds only the test name `test_unquoted_and_quoted_on_off_are_both_clean`, which asserts the new behaviour.

### CLI on valid and invalid input (examples in a temp dir outside the repo, shown as `$TMP`)

Config, valid (`draft-coupling: on`, `draft-suffix: "off"`):

```
$ python3 -B scripts/check_radiance_yaml.py $TMP/valid.yaml
[exit 0]
```

Config, invalid (`draft-coupling: yes` and a repeated `tp`):

```
$ python3 -B scripts/check_radiance_yaml.py $TMP/invalid.yaml
$TMP/invalid.yaml:4: error: 'draft-coupling' takes on or off, not 'yes'; the flag parser refuses it at startup
$TMP/invalid.yaml:5: error: duplicate key 'tp' in mapping block 'models.m' (first defined on line 3)
[exit 1]
```

Config, advisory only (`draft-coupling: on` plus `draft-max-lanes: 4`):

```
$ python3 -B scripts/check_radiance_yaml.py $TMP/warn.yaml
$TMP/warn.yaml:4: warning: mapping block 'models.m' sets draft-coupling: on with draft-max-lanes: 4; draft-max-lanes gates only a block drafter and is ignored for a serial MTP head (DFlash2's coupled walk is a block drafter); check which drafter the model has
[exit 0]
```

Recipe, valid:

```
$ python3 -B scripts/check_radiance_recipe.py $TMP/valid.recipe
[exit 0]
```

Recipe, invalid (brace pattern and a repeated `group=` on line 1):

```
$ python3 -B scripts/check_radiance_recipe.py $TMP/invalid.recipe
$TMP/invalid.recipe:1: brace-expansion: pattern 'blk.{1,2}.gdp_out.weight' uses shell brace expansion; Radiance recipe_glob only supports '*' and '?', so the braces match literally
$TMP/invalid.recipe:1: duplicate-option: option 'group' is given twice on one rule line
[exit 1]
```

Recipe, with the opt-in assertion (`--check-tp4-k '*gdp_out*:1536'`, line 2 has `group=256`):

```
$TMP/invalid.recipe:2: tp4-group: group=256 does not divide 1536 // 4 = 384 (--check-tp4-k *gdp_out*:1536); an even four-way K slice would cut a scale group
[exit 1]
```

Recipe, unreadable file: `cannot read recipe: [Errno 2] ...`, exit 2.

### Real v2.11.0 samples

- `deploy/compose/*.radiance.yaml` (tp1, tp2, tp4, unified-128): the ported YAML checker prints nothing, exit 0, because every `on`/`off` is valid and no key repeats. The retained original script on the same files exits 1 with four errors (tp1:56, tp1:62, tp2:55, tp2:61), each telling the user to quote a correct `on`. This is the evidence for dropping the original check.
- `data/recipes/*.recipe` (157 files): both the ported and the retained recipe checker print nothing and exit 0, so no recipe uses braces or repeats an option on a line.
- Same 157 recipes with `--check-tp4-k '*gdp_out*:1536'`: one finding, `data/recipes/nemochonk-nano-iq8r.recipe:24` (`group=256` against an asserted K of 1536). That K was typed on the command line, not read from the model, so this shows the flag works, not that the recipe is wrong.

## PR disposition

Auto-PR on. `finish_job` pushes `chore/tp4-config-checks` to `origin` only and opens one PR to `main` of `pearce/radiance-tp4-lab`. The worker does not merge, tag, clean up or push anything else; the `upstream` remote is not touched. The lab parent reviews, squash-merges and cleans up.

PR #4 opened against main of pearce/radiance-tp4-lab; lab parent review passed, squash merge follows.

## Provenance

Copied from `/Users/stephanpearce/GitPearce/RadianceFlash-retained-20261219/` (read only, not modified) and then edited. SHA-256 of the files as copied:

```
863ee31da6c562ea65a3acd5a1cc745870efb2014f3f65ccc840d1bbd34a96f9  scripts/check_radiance_yaml.py
dff4eef2d210346b6ac1133419a7e01aa847f0fbf67b5e1eb09c4dff8ed43694  scripts/check_radiance_recipe.py
0d3f02d89796b4b0e2c5fd67a8c8886c27c8ed64cc9f91ee336bcff0091fad7d  tests/test_check_radiance_yaml.py
489be74b264b233eb865268024fbabf0d89c429ae3fea5fc01ab028f67e8e3c0  tests/test_check_radiance_recipe.py
```

## Open questions

- Native behaviour for a duplicate `<<` merge key, or a key repeated through a merge, was not checked: it needs ryml run, and the task forbids building or running C++. The script does not interpret merge keys.
- The ryml parser's own handling of duplicate keys before `children()` sees them was read in `config.cpp` only, not run.
- Whether to add the recipe errors the converter already raises (one-word rule, non-`key=value` word, unset `$NAME`, bad `rank:`) as checks. They would make "clean" closer to "loads".
- `--check-tp4-k` is a heuristic over pattern text. A per-plugin table of real K splits would be more accurate but is beyond this port.
- Duplicates in free-form `JSON`/`MAP`/`LIST` values are last-wins natively (config.cpp:266), so the script's `duplicate-key` finding inside such a value is not backed by a loader refusal.
