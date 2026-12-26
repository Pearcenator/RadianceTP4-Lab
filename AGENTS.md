# RadianceTP4-Lab (`Pearcenator/RadianceTP4-Lab`)

Repository-specific rules for all agents working in `/Users/stephanpearce/GitPearce/Radiance`.

## Mandatory Open-PR Awareness Rule

Operator rule (Dec 25, 2026): **"there's open PRs on my radiance tp4 you need to always be aware of them and diagnose and work them. this is a rule"**

1. At the start of any work session, before launching new optimization waves, and before every ship or release cutover, always check open PRs on **both** GitHub (`gh pr list --repo Pearcenator/RadianceTP4-Lab --state open`) and Gitea (`pearce/radiance-tp4-lab`).
2. Never ignore, silently duplicate, or ship past open community or collaborator PRs. Diagnose every open PR promptly: check its diff, audit for correctness/ABI/hardware safety, identify overlap or superseding PRs, and either test and land it, cherry-pick valid pieces with attribution, or explain clearly why it should be closed or revised.
3. When closing or superseding a GitHub PR, leave a clear, respectful comment referencing the merged commit or superseding PR.

## Hardware & Engine Invariants

- **Power cap:** Strictly `210 W` (`210000000` uW) on all 4 R9700 cards on `aibuild` (`root@192.168.50.207`). Never raise or lower it.
- **TP wire:** Strictly `tp-wire: exact` (`wht6` banned).
- **ABI:** Preserve `RAD_ABI_VERSION = 53` so out-of-tree plugins (`opencast.so`) stay compatible.
- **Metrics:** Headline 64K cold prefill; report overall **mean KLD** and **Top-1** only (never median KLD). Use `BetterBench 26.12.2.2` (`/srv/radiance-flash/.venv-bb-26/bin/betterbench`).
- **Sync & ship:** Every benchmark/config push must pass `python3 scripts/record_benchmark.py --check`, `scripts/check_radiance_yaml.py`, `scripts/check_effort_parity.py`, and host `ctest`, sync `README.md` (with `?v=<timestamp>` SVG cache-buster) + `docs/benchmarks/summary.svg` + `docs/benchmarks/history.json`, match `HEAD == origin/main == github/main`, rebuild & push `ghcr.io/pearcenator/radiance-tp4-lab:latest`, and restore live `radiance-hy41-prod` on `aibuild:11437`.
- **macOS tar:** Always use `COPYFILE_DISABLE=1 tar` when copying files to `aibuild`.
- **GitHub push:** Use `git -c credential.helper= -c credential.helper='!gh auth git-credential' push github main`.
