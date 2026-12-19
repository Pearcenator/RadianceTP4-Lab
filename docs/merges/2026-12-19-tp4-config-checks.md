# You now have two optional offline checkers for Radiance config files and recipes

Branch: chore/tp4-config-checks

PR: #4 (http://192.168.50.196:3001/pearce/radiance-tp4-lab/pulls/4), squash-merged by the lab parent after review.

## What changed for you

- `scripts/check_radiance_yaml.py` reads a Radiance YAML config and reports two kinds of error: a value other than `on` or `off` in a flag that takes only those, and a key repeated in one block. It also prints an advisory warning when `draft-max-lanes` sits beside `draft-coupling: on`.
- `scripts/check_radiance_recipe.py` reads `.recipe` files and reports shell-style brace patterns (the recipe matcher knows only `*` and `?`) and a repeated option on one rule line. An opt-in flag asserts an even four-way split of a tensor's width and checks that `group=` divides it.
- Both run on the host with the Python standard library, take file paths, print `file:line` findings and exit 1 on an error. Nothing builds them in, and nothing requires them.
- The original YAML checker's first check was removed. It said a bare `on` is a YAML 1.1 boolean that breaks the config, but Radiance's loader passes the text through and the shipped `deploy/compose` files use a bare `on`. The old script would have flagged all four of those lines.

## What you need to do

1. The parent session reviews and squash-merges the PR.
2. Nothing else; there is no install, build or activation step.

## Recommendations

- Use the YAML checker before copying a config to a server. It catches `draft-coupling: yes` and repeated keys, which the loader would refuse at startup. It is quicker than a restart.
- Treat `--check-tp4-k` as a hint only. Some plugins cut tensors unevenly across four ranks, so an "even split" finding says nothing about those tensors.
- If the checkers prove useful, add the other things the recipe converter refuses (a one-word rule, a word without `=`, an unset `$NAME`) so a clean result is closer to "this loads".

## Limits and risks

- Observed: all 76 unit tests pass; on the shipped `deploy/compose/*.radiance.yaml` files and all 157 `data/recipes/*.recipe` files both checkers report nothing. The run used no server, GPU or network.
- A clean result does not mean the file loads. The checkers are line-based approximations of the real parsers and cover only the listed checks. The C++ loader and converter remain the authority.
- Not run, so not verified: the native behaviour for YAML `<<` merge keys and for how the YAML library handles repeated keys before the loader sees them. The tests do not cover these.
- The `draft-max-lanes` warning is a guess about which drafter a model has. A DFlash2 setup is a legitimate combination, so the warning does not fail the run.

## Where to look

- Branch record with the line-by-line evidence for each kept, narrowed and dropped check: `docs/branches/tp4-config-checks.md`
- `scripts/check_radiance_yaml.py`
- `scripts/check_radiance_recipe.py`
- `tests/test_check_radiance_yaml.py` and `tests/test_check_radiance_recipe.py`
