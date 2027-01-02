# RadianceTP4-Lab (`Pearcenator/RadianceTP4-Lab`)

Repository-specific rules for all agents working in `/Users/stephanpearce/GitPearce/Radiance`.

## Git, GitHub, Gitea & Codeberg Access (Pre-Wired Locally)

All four git remotes and APIs are pre-authenticated on this Mac (and on `aibuild`). Never tell the operator that GitHub or Codeberg push/PR access is missing without first running `python3 scripts/codeberg_tool.py whoami` or `GIT_TERMINAL_PROMPT=0 git ls-remote <remote> HEAD`:

1. **Gitea (`origin` — `ssh://git@192.168.50.196:2222/pearce/radiance-tp4-lab.git`):** SSH key pre-configured. `origin/main` is branch-protected — push a short branch (`git push -u origin <branch>`), create and merge the PR on `pearce/radiance-tp4-lab` via the Gitea MCP `pull_request_write` tool, then `git fetch origin main && git reset --hard origin/main`.
2. **GitHub (`github` — `https://github.com/Pearcenator/RadianceTP4-Lab.git`):** `gh auth` (`Pearcenator`) is wired globally via `credential.https://github.com.helper`. Plain `git push github main` (or `./scripts/push_main.sh`) and `gh pr ...` work directly without extra credential flags.
3. **Codeberg (`codeberg-fork` = `https://codeberg.org/vick2djax/radiance.git`, `codeberg-upstream` = `https://codeberg.org/StillDeadcode/radiance.git`):** Authenticated globally on this Mac via macOS login Keychain (`pearce-codeberg-token`, account `vick2djax`) + `~/.gitconfig` credential helper, and on `aibuild` via `/root/.codeberg-token-pearcenator` (never print or copy the token).
   - Git push/fetch works directly from this Mac: `git fetch codeberg-upstream`, `git push codeberg-fork <branch>`.
   - Codeberg API & PR CLI works directly from this Mac: `python3 scripts/codeberg_tool.py whoami`, `list-prs`, `get-pr <n>`, `open-pr --head vick2djax:<branch> --base main --title "..." --body-file ...`, `comment-pr <n> ...`.
   - Carried-PR refresh works directly from this Mac: `python3 scripts/sync_upstream_prs.py --write`.
   - Remember: anonymous `curl` to `codeberg.org/StillDeadcode/radiance` returns `404`; always use `codeberg_tool.py`, `sync_upstream_prs.py`, or authenticated `git`.
4. **Read-only upstream mirror (`upstream` — `https://git.stilldeadco.de/radiance/radiance-ro.git`):** Strictly `git ls-remote`/`git fetch`/`git clone` only (`llms.txt` anti-ban rule — never HTTP-scrape web pages or burst unauthenticated API requests).

## Mandatory Open-PR & Issue Awareness & Deep Diagnosis Rule

Operator rules:
- Dec 25, 2026: **"there's open PRs on my radiance tp4 you need to always be aware of them and diagnose and work them. this is a rule"**
- Jan 2, 2027: **"make sure to follow up on issues and make a rule that you diagnose issues from git to see if we need to make any fixes before shrugging them off"**

1. At the start of any work session, before launching new optimization waves, and before every ship or release cutover, always check open PRs **and** open issues on **both** GitHub (`gh pr list --repo Pearcenator/RadianceTP4-Lab --state open`, `gh issue list --repo Pearcenator/RadianceTP4-Lab --state open`) and Gitea (`pearce/radiance-tp4-lab`).
2. Never ignore, silently duplicate, or ship past open community or collaborator PRs. Diagnose every open PR promptly: check its diff, audit for correctness/ABI/hardware safety, identify overlap or superseding PRs, and either test and land it, cherry-pick valid pieces with attribution, or explain clearly why it should be closed or revised.
3. **Deep source & git diagnosis before attributing any issue to hardware or waiting passively:** For every open GitHub or Gitea issue (crashes, hangs, regressions, wrong output, config failures), inspect the actual source code, kernel/scheduler/placement dispatch paths, crash/freeze traces, and `git log` / `git diff` history across the reported commit range to determine whether a real engine, kernel, scheduler, or config fix is needed **before** ever concluding it is user/hardware-side or asking the reporter to bisect blindly. If a real bug or suboptimal heuristic exists in `main`, fix and test it first, then follow up on the issue with the exact source findings and commit/image reference.
4. When closing, fixing, or superseding a GitHub PR or issue, leave a clear, respectful comment referencing the merged commit, GHCR image refresh, or superseding PR.

## Mandatory Every-Push Dashboard, README & Highlights Rule

Operator rule (Dec 26, 2026): **"make rules that everytime we push, my dashboard on the git and readme gets updated and i need sgingifcant updates to be highlighted in readme"**

1. Before **every** push to `origin/main` or `github/main`, regenerate and verify the full GitHub benchmark dashboard and `README.md` stack via `python3 scripts/record_benchmark.py` (or `--render-only` when no new BetterBench JSONs are added). This keeps five files in exact lockstep: `docs/benchmarks/history.json`, `docs/highlights.json`, `docs/benchmarks/summary.svg` (with `?v=<sync-tag>` cache-buster), `README.md` (Recent Highlights + Active Production Models table), and `docs/index.html` (`DASHBOARD_DATA_VERSION` cache-buster + Recent Highlights panel).
2. Whenever a push includes any **significant update** (new speed record, kernel/arch/scheduler optimization, new model or preset, context expansion, stability/bug fix, or merged upstream/community PR), add or refresh a top entry in `docs/highlights.json` (`date_cst`, `category`, `title`, plain-English `summary` with real "from X to Y" deltas, and `build_label` / `updated_cst` in Central time) and run `python3 scripts/record_benchmark.py --render-only` so the update is prominently highlighted in both `README.md` and `https://pearcenator.github.io/RadianceTP4-Lab/`.
3. Keep the tracked `.githooks/pre-push` hook enabled (`git config core.hooksPath .githooks`). It automatically runs `scripts/record_benchmark.py --check`, `./scripts/pr_gate.sh`, and blocks pushing significant code/config/benchmark commits to `main` if `docs/highlights.json` and `README.md` were not updated.
4. After every push to `github main`, confirm `HEAD == origin/main == github/main` and verify GitHub Pages (`gh api repos/Pearcenator/RadianceTP4-Lab/pages/builds/latest`) completes with `status: built`.

## Mandatory Native-Reference KLD Rule, 0.035 Ceiling & Periodic Regression Checks

Operator rules (Dec 27, 2026 & Jan 1, 2027):
- **"kld mean should ALWAYS be measured against reference file. not from quant to quant. the whole idea of kld mean to me is a measurement of how close I am to just the original model file"**
- **"0.035 is the max ceiling make it a hard concrete rule in this project"**
- **"also add kld test every once in a while to track regressions that might not be obvious. make rule of project"**

1. Every published or headline **mean KLD** and **Top-1 agreement** figure (in `README.md`, dashboards, Hugging Face model cards, and comparison charts) must be measured against the **original native unquantized release checkpoint** (native BF16 or native FP8/MXFP4 release weights), never quant-to-quant and never component-only (such as an Engram-only delta).
2. If a quant-to-quant or hybrid-oracle delta is temporarily used internally during quantization experiments, label it explicitly as an internal proxy delta and never publish it as full-model KLD or plot it on a native-reference Pareto chart.
3. **Hard `0.035` max mean KLD ceiling (`>= 96.56%` fidelity):** No quantized model may be promoted, recommended, or shipped as a production daily driver if its true native-reference **mean KLD exceeds `0.035`** (`scripts/pr_gate.sh` enforces `<= 0.035` on recorded benchmark/highlight/README KLD claims). Any existing or experimental quant above `0.035` must be flagged as `FAIL` / non-production (or explicitly qualified if an architectural sparse-indexer boundary artifact at 64K is measured separately from standard-position KLD) and replaced with a cleaner quant.
4. **Periodic Engine KLD Regression Gate (every major wave & rebase):** Run a full-vocabulary native-reference `--kld-top 0` KLD regression check against the saved original unquantized reference logits on `aibuild` after every major engine optimization wave (Wave 1, Wave 2, etc.), every upstream Radiance rebase, and any multi-PR kernel, attention, quant, KV, or collective batch — even when all changes are intended to be lossless (`0.000` KLD). Record the result against each model's baseline (e.g., Compact `2.48 bpw` `0.0266` Asst / `95.46%` Top-1; Flagship `3.19 bpw` `0.0126` Asst / `96.9%` Top-1; Mistral Flash v2 `3.60 bpw` `0.01142` / `96.56%` Top-1) and block promotion or merge if an intended lossless wave regresses mean KLD by `> 0.0005` or ever breaches `0.035`.

## Mandatory Lossless Runtime & Placement-Invariance Rule

Operator rule (Jan 1, 2027): No silent lossy runtime shortcuts to pad benchmark speed.

1. **Ban default-on lossy runtime shortcuts:** Never enable default-on runtime approximations that alter model outputs — specifically banning host-RAM or router-weight expert skipping, prefill layer or context cuts outside mathematically exact causal margins (such as `CedMode::Lab`), relaxed speculative/MTP acceptance thresholds away from exact rejection sampling, coarse `-inf` vocabulary masking on `lm_head`, silent runtime precision downgrades on activations/KV/SSM state, static scales that replace dynamic per-token scaling, and `wht6` wire compression (`tp-wire: exact` required on all `TP >= 2`).
2. **Placement-invariant `T=0` determinism:** Moving weights or experts between VRAM, host RAM, and NVMe must never change which experts execute or alter greedy (`T=0`) outputs.
3. **Opt-in + native KLD gate for any lossy experiment:** Any experimental lossy speed lever must be explicitly opt-in (default OFF), clearly labeled lossy in logs and docs, and measured with full-vocabulary `--kld-top 0` native-reference KLD (still subject to the hard `<= 0.035` ceiling if ever proposed for production).

## Mandatory Push Hygiene & Release Standards

1. **Automated PR & pre-push gates:** `./scripts/pr_gate.sh` (also enforced in CI via `.github/workflows/pr-gate.yml` and locally via `.githooks/pre-push`) verifies `RAD_ABI_VERSION == 54`, version-anchor parity against `CMakeLists.txt`, explicit `tp-wire: exact` on every `TP >= 2` config block, changed `.recipe` files, `210 W` + `betterbench_version` on added/modified benchmark runs, Native-Reference KLD phrasing, secret/large-blob/stray-file hygiene, and `r4d_selftest` coverage for modified `libr4d/*.hip` files. Pushing `main` is blocked if tracked critical paths (`configs/`, `docs/highlights.json`, `docs/benchmarks/`, `README.md`, `TP4-LAB.md`, `libr4d/`) have uncommitted edits (`RADIANCE_ALLOW_DIRTY_PUSH=1` emergency override only).
2. **Canonical `main` push helper:** Use `./scripts/push_main.sh` to push `main` to `origin` (Gitea) and `github`, verify `HEAD == origin/main == github/main`, poll GitHub Pages until `status == "built"` at `HEAD`, and surface any open GitHub or Gitea PRs.
3. **Versioned releases (`vX.Y.Z-tp4lab.<N>`):** Cut every tagged release via `./scripts/cut_release.sh <tag> --title "<title>"` (backed by `scripts/release_check.py`). It verifies tag/version parity, clean tree, remote parity, `pr_gate.sh`, open PRs (blocks unless `--ack-open-prs`), GitHub Pages + repo metadata (`--fix-metadata`), GHCR digest parity across `:latest` / `:<tag>` / `:sha-<short7>`, optional/attached `docs/releases/<tag>-evidence.json`, and advisory Hugging Face model-card drift (`--strict-hf` to block), then pushes the annotated tag to both `origin` and `github` and publishes the GitHub Release.

## Mandatory Hugging Face Repo & `.rad` Filename Naming Standard

Operator rule (Dec 28, 2026): **"Do first option and then also add bpw to all my models ... Approved and make it the project standard on both HF names and file names and clean up the existing HF pages while working on the main work."**

1. **Zero internal lab labels:** Never publish internal test names (`route1`, `mckp`, `pearce-165g`, `exp`, `apex`, etc.) in any Hugging Face repo name or `.rad` filename.
2. **Exact measured `bpw` required:** Every Hugging Face repo name and `.rad` filename must include the model's exact measured bitrate (`<bpw>bpw`, from `rad-info`).
3. **Truth-in-labeling precision tags (strictly `0% u1` on all production builds):**
   - `IQ3R-4R` / `iq3r-4r` **strictly guarantees `0% u2` and `0% u1`** (mixed 3-bit and 4-bit only):
     - Repo: `Pearcenator/<BaseModel>[-Pruned]-IQ3R-4R-<bpw>bpw-Radiance`
     - File: `<model-slug>[-pruned]-iq3r-4r-<bpw>bpw[-fp8engram]-v<N>.rad`
   - `IQR` / `iqr` is used whenever a build includes any cold-tail `u2` experts alongside `u3`/`u4` (`0% u1`), and gets its **own dedicated Hugging Face repo** (never mixed under an `IQ3R-4R` repo title):
     - Repo: `Pearcenator/<BaseModel>-IQR-<bpw>bpw-Radiance`
     - File: `<model-slug>-iqr-<bpw>bpw[-fp8engram]-v<N>.rad`
4. **Model card standards:** Every HF model card must be reviewed/written with exact native-reference `--kld-top 0` mean KLD and Top-1 agreement, real `BetterBench 26.12.2.2` numbers at `210 W`, exact `u4`/`u3`/`u2` bit breakdown, and clear workload specialization notes (never mention "pelicans" in any card or doc).

## Hardware & Engine Invariants

- **Power cap & voltage:** Strictly `210 W` (`210000000` uW) and stock `0 mV` voltage on all 4 R9700 cards on `aibuild` (`root@192.168.50.207`). **`210 W` is the hardware minimum power cap on Radeon AI PRO R9700** (cards cannot be capped below `210 W`; never suggest sub-210 W caps like `180 W` — use a max GFX clock cap or positive voltage offset when diagnosing a marginal card). Never undervolt or raise the wattage cap.
- **Upstream Codeberg PRs & `git.stilldeadco.de` anti-ban rule:** See **Git, GitHub, Gitea & Codeberg Access** above — Codeberg (`vick2djax`, `pearce-codeberg-token` in macOS Keychain + `/root/.codeberg-token-pearcenator` on `aibuild`) works directly from both this Mac and `aibuild` via `git` (`codeberg-fork`/`codeberg-upstream`), `scripts/codeberg_tool.py`, and `scripts/sync_upstream_prs.py`. On `git.stilldeadco.de` (read-only Forgejo mirror), strictly follow `llms.txt`: use `git clone`/`git fetch`/`git ls-remote` only, never HTTP-scrape web pages or burst unauthenticated API requests (`> 1 req/s` or `> 3` 404s triggers a silent 4-hour IP ban).
- **GPTQ cooks (`rad-convert`):** Every GPTQ quantization cook on `aibuild` MUST pass `--gpus 0,1,2,3 --gpu-workers 4` (never copy an RTN-only wrapper that omits `--gpus`) and verify `gpu_busy_percent > 0` across the cards plus ~1 weight/sec progress inside the first 5 minutes.
- **Upstream toolchain parity:** Always build and ship using upstream `Dockerfile`'s `ROCM_VERSION` (`10.1.0-full`, LLVM/Clang 24 + `docker/llvm-vopd-pairing.patch` + `g++-14`) via `docker/build.sh -t gfx1201`. Never silently stay on an older cached ROCm/Clang container after rebasing onto a newer upstream Radiance release.
- **TP wire:** Strictly `tp-wire: exact` (`wht6` banned).
- **ABI:** Preserve `RAD_ABI_VERSION = 54` so out-of-tree plugins (`opencast.so` built in `build-abi54`) stay compatible.
- **Metrics:** Headline 64K cold prefill; report overall **mean KLD** and **Top-1** only (never median KLD). Use `BetterBench 26.12.2.2` (`/srv/radiance-flash/.venv-bb-26/bin/betterbench`).
- **Sync & ship:** Every push must pass `./scripts/pr_gate.sh` (`RAD_ABI_VERSION == 54`, `scripts/check_radiance_yaml.py`, `scripts/record_benchmark.py --check`, `scripts/check_effort_parity.py`, and HIP selftest coverage) and host `ctest` for code changes; keep `docs/benchmarks/history.json`, `docs/highlights.json`, `docs/benchmarks/summary.svg`, `README.md`, and `docs/index.html` synced; match `HEAD == origin/main == github/main`; verify GitHub Pages builds cleanly; and for runtime/config releases rebuild & push `ghcr.io/pearcenator/radiance-tp4-lab:latest` and restore live DeepSeek Compact (`2.48 bpw`) on `aibuild:11437`.
- **macOS tar:** Always use `COPYFILE_DISABLE=1 tar` when copying files to `aibuild`.
- **GitHub push:** `gh auth git-credential` is configured globally for `https://github.com`, so plain `git push github main` and `./scripts/push_main.sh` work directly without extra flags.
