# CI, workflow, runner and release lessons

Loaded by Claude Code when working on files under this directory. Moved verbatim from the
root `CLAUDE.md` (which keeps a one-line index of every section here). Same rules apply:
add a lesson here when Claude gets something wrong in this area.

## A dependency-sync commit runs no Tests and moves EVERY pin -- read its whole diff, then run the whole suite
The sync bot push of 2026-10-28 (45bb2e5e3) left main red and the next PR to run Tests showed five
failures. The hand-over named pandas 3.0.6 -> 3.1.0 as the likely cause; none of the five was pandas.
The same commit moved **duckdb 1.5.6 -> 2.0.0**, **cp_measure 0.2.0 -> 0.3.0**, pyside6 6.11.2 -> 6.11.3
and twelve more pins, and those three were the causes.
- **Build the venv from `install/requirements/requirements-ci.txt` and run the SAME marker expression
  CI runs** (`-m "not slow and not gpu and not requires_cellpose and not gui"`), not the five named
  tests: CI passes `--maxfail=5`, so a red run with exactly five failures has been truncated, and
  `test_colocalization_pipeline.py` was a sixth that the cap hid. On a machine that also has a 3.13t
  interpreter, `generate_third_party_notices.py --from-lock` needs `UV_PYTHON=<gil python>` or uv
  resolves cp313t wheels and fails.
- **DuckDB 2.0: a SELECT alias referenced from `QUALIFY` is unreliable when the same aliases occur in
  two subqueries of one statement.** The classifier-comparison join deduplicated each run with
  `SELECT ..., x AS __scene_key, ... FROM src QUALIFY ROW_NUMBER() OVER (PARTITION BY __scene_key,
  ...) = 1`; on 2.0 the second such subquery's partition collapsed to one row and every other feature
  row read NULL for that run. The subquery alone was correct, which is why it looked like a join bug.
  Root cause (#864): DuckDB 2.0 resolves a window's PARTITION BY names against the preceding join
  items (implicit LATERAL) before the subquery's own SELECT aliases. Materialize the keys in an
  inner SELECT and window over them in the outer one (`bfs2/analytics/track_data.py`).
- **cp_measure 0.3 changed the Costes contract:** `get_correlation_costes` takes `scale_max`, refuses a
  0-1 float image without it, validates `2 <= scale`, searches in float64 whatever the image dtype,
  and returns NaN (not 0.0) for undefined objects. BFS2 passes the SOURCE scale, refuses a scale
  below 2 itself and casts per object to float64; a float source image (scale 1) therefore fails
  Costes with an actionable message instead of the silent zero-threshold search it ran before. #864
  capped `cp_measure<0.3`; with the port the cap only holds cp_measure's NaN-for-undefined change
  out of feature tables, and lifting it is a re-lock of its own (the first attempt also dragged
  ome-zarr 0.21 -> 0.18 under a same-day pydantic 2.14 release). The test fixture
  `cp_measure_costes_at_scale` drives whichever API is installed, so the parity tests hold on 0.2
  and 0.3 -- run them against both (`uv pip install --target <dir> cp_measure==0.2.0 --no-deps`,
  then `PYTHONPATH=<dir>`).
- **A pyside6 cap at the next MINOR did not hold the py314 locks at the cp314t wheels' version**:
  `test_pyside6_cp314t_version_matches_the_py314_locks` requires the exact patch, so the cap is
  `<=6.11.2` (#864) until newer cp314t wheels are built and `PYSIDE6_CP314T_VERSION` moves with it; it moved to `<=6.12.0` once the 6.12.0 wheels were built. Build them against the SAME Qt SDK: the scripts' `QtVersion`/`QT_VERSION` default must move with the pyside tag, or the wheel bundles the old Qt (the first 6.12.0 build printed `PySide6 6.12.0 Qt 6.11.2` and passed every gate; check the smoke line before pinning).
  Dependabot will keep proposing the cap bump; it cannot land without the wheels.

## Docker Image Builds (CRITICAL)
These bugs only surface by running the built image (not unit tests). Test with `podman run … bfs batch …` on a GPU before publishing.
- **Never delete `testing/` dirs in the site-packages cleanup.** `testing` is a public, runtime-imported submodule in several packages — `xarray/__init__.py` does `from xarray import … testing`, and numpy/cupy expose `.testing` — so removing it breaks `import xarray` (hence ALL preprocessing) with a misleading "partially initialized module / circular import" error. The cleanup `find` must match only `tests`/`test`, NOT `testing`. The old per-package `-not -path` exclude list (torch, numpy, then cupy) was whack-a-mole and still missed xarray. **File**: `Dockerfile` (the `find "$VENV/lib" -type d` cleanup step).
- **torch must install from the PyTorch wheel index the lockfile uses, not PyPI default.** `uv pip install -e ".[headless,…]"` with no PyTorch index resolves to PyPI's default wheel, which is a *different* CUDA build from the Windows installers + `install/requirements/requirements.txt`. The index tracks the lockfile and moves with torch: it was cu132 at torch 2.12 and is **cu134 at torch 2.15.0** (v2.40.0). Read the current one from the `--extra-index-url` line in `requirements.txt`'s header rather than from this note, and pass it with `--index-strategy unsafe-best-match` (the flags the lockfile was compiled with). Verify in the image: `podman run --rm --entrypoint python <image> -c "import torch; print(torch.__version__)"` → must end with the lockfile's suffix (v2.40.0: `+cu134`). The image's entrypoint is `bfs`, so a bare `python -c` is parsed as a `bfs` argument. **File**: `Dockerfile` (main `.venv` install).
- **Local GPU smoke test on this WSL box: the CDI spec points at a stale Windows driver folder.** `--device nvidia.com/gpu=all` fails with `crun: cannot stat /usr/lib/wsl/drivers/…/libcuda.so.1.1`. Use `--device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro -e LD_LIBRARY_PATH=/usr/lib/wsl/lib` instead, and run a matmul **and** a `bmm` (the cuBLAS paths that broke on Blackwell). Beaker images are immutable and named per build (`derekt/bfs2-gpu-v2-40-0` exists, source `bfs2-gpu:2.40.0`): a job only picks up a new image if its spec says `image: {beaker: <name>}` or pulls a registry tag; re-running an old spec keeps the old image.

## Superseded-Head CI "Failures" Are Usually Cancellations
Pushing to an open PR cancels the in-flight Tests run via the concurrency group; its "All Checks Passed" rollup then completes with conclusion **failure** on the OLD head and arrives as a CI-failure event (hit on #688, #697). Before diagnosing: compare the event's `head_sha` with the PR's current head, and check the workflow run — `conclusion: "cancelled"` = supersede, not a red build. The authoritative run is the one on the current head.

## Windows CI `WinError 5` — it is Defender, not your diff
A Windows-only `PermissionError: [WinError 5] Access is denied` that lands on a **different test
each run** is the signature of Defender real-time scanning, not a bug in the code under test.
- **Where it surfaces:** zarr's `LocalStore._atomic_write` ends every write with
  `os.replace(tmp, final)`, and Windows fails that call outright when anything else holds the
  destination open. The OME-Zarr suites write hundreds of tiny files per store, so they lose this
  race far more often than anything else — but the failing test moves (`test_sharded_pyramid_levels_round_trip`,
  `test_overwrite_publish_failure_points_at_staging_not_at_a_rerun`,
  `test_convert_single_file_image_compliant_omero`), which is exactly why it reads as "unrelated to my PR".
- **Root cause:** `pytest`'s `tmp_path` defaults to the runner *service account's* `%TEMP%
  (C:\Windows\ServiceProfiles\NetworkService\AppData\Local\Temp)`. The Defender exclusion step
  listed `github.workspace`, `runner.temp`, the uv cache and the tool cache — **none of which is that
  directory**. Every temp file the suite wrote was therefore scanned.
- **Fix:** redirect `TMP`/`TEMP` and `--basetemp` into a child of `RUNNER_TEMP`, which is already
  excluded. Do **not** "fix" it by adding the service account's `$env:TEMP` to the exclusion list:
  `Add-MpPreference` persists across jobs and reboots and nothing here removes it, so on a
  self-hosted runner that leaves the account's entire temp directory unscanned forever — a far
  bigger exposure than the flake. `tests/test_ci_workflow_hygiene.py::test_windows_tests_keep_their_temp_files_inside_a_defender_exclusion`
  guards both halves, with line-anchored matches so the steps' own explanatory comments (which name
  `RUNNER_TEMP` and `%TEMP%`) cannot satisfy them. **File**: `.github/workflows/test.yml`.
- **Diagnosis rule:** before blaming a PR for a Windows-only failure, check whether the same
  `WinError 5` appears on `main` and whether the failing test *changes between attempts on the same
  SHA*. Both were true here. Re-running does not help — the flake just moves.

## A hung xdist run: the stuck worker is the SILENT one — get a stack, don't read the tail (CRITICAL)
Windows CI hung five times on 2026-09-27 (45-minute cap each, and the one-job self-hosted runner
blocked every PR behind it). Hours went to the wrong file because of how xdist prints.
- **xdist prints a result only when a test FINISHES.** The last line of a hung log belongs to a
  worker that is still making progress; the stuck worker is the one that went quiet. Every hung run
  ended on `test_classifier_trainer.py`, and a "4 of 4 hung runs, 0 of 3 passing" pattern built on
  that line was real but meaningless — it described the wrong worker. The same mistake made
  "neither hung worker ran a Manager test" look like it ruled out the actual cause.
- **Don't infer the stuck process from a traceback printed at cancellation.** Cancellation sends
  Ctrl-C to every process, so that traceback could come from any of them. Three plausible theories
  were each "ruled out" against logs that couldn't identify the process at all.
- **Get the stack instead.** `pytest.ini` sets `faulthandler_timeout = 300`: any test running past
  5 minutes (setup and teardown included) dumps every thread's stack. That named the real frame on
  its first recurrence. The runner is this workstation (`C:\actions-runner-win`), so a live hang can
  also be dumped with `py-spy dump --pid <pid>`, but only from an **elevated** shell: its processes
  run under the service account, and a Medium-integrity session gets `Access is denied`.
- **The cause: `mp.Manager()` STARTUP.** `BaseManager.start()` spawns a server process and waits,
  with no timeout, for it to report its address. Under the runner's service account that report
  intermittently never came. It never reproduced under a user account, even with CI's exact venv,
  flags, file order and no console attached. The feature queues started a Manager unconditionally,
  but only GPU tasks use its semaphores. They now start one only when a task has `gpu=True`
  (`bfs2/features/batch_processor.py`, #782). **Never start a Manager, pool or process "just in
  case" on a path CI runs.** Each one is a spawn the runner may not complete.
- **A reproduction must run the tree CI ran.** Three "CI-identical" local runs passed because they
  were run from a local `main` checkout that predated the merge under test. Check `git log -1` in the
  tree that actually runs, not just the venv.
- **`--timeout` under xdist makes a teardown hang WORSE unless `--max-worker-restart=0` is set.**
  The kill leaves the item incomplete, xdist reschedules it onto a replacement worker, and it hangs
  again. The default budget is `numprocesses * 4` restarts for the whole session (64 at CI's 16
  workers), far past the job's cap. With the flag, xdist 3.8 calls `triggershutdown()`: the
  session stops, so tests not yet run may not run, but it fails fast and names the test. CI passes
  `--timeout=600 --timeout-method=thread --max-worker-restart=0` (`thread` is the only method that
  works on Windows).

## Self-hosted runners moved to the RTX 5090 workstation — half the old box, fresh OS (CRITICAL)
Since 2026-11-26 every self-hosted job runs on `gpuworkstation`: **one** RTX 5090 (32 GB), 16 cores /
32 threads, 125 GB RAM, WSL `Ubuntu-26.04`. The Allen Threadripper (64 threads, two GPUs) is gone, so
numbers measured on it elsewhere in this file do not transfer. Runners `bfs-5090-wsl`, `-wsl-2`,
`-wsl-3` (label `bfs-wsl`) and `bfs-5090-win` (label `bfs-win`) kept the old labels, so
`LINUX_RUNNER`/`WINDOWS_RUNNER` did not change. Provisioning: `docs/self-hosted-runners.md`.
- **One GPU, so `WINDOWS_GPU_DEVICES=0`.** The default `1` names a device that does not exist, and
  `CUDA_VISIBLE_DEVICES=1` hides every GPU: the Windows GPU suite turns into silent skips. The WSL
  and Windows GPU jobs now share one card.
- **A GPU test bound sized around one GPU's library scratch is a hardware test.** The sparse-volume
  tracking guard capped the device peak at one 268 MB frame, but CUB's 65536-bin `cp.bincount`
  scratch is a fixed per-device cost — 165 MB on the old GPU, **267 MB** on the 5090, flat past ~8 MB
  of input — so it failed on every GPU run after the move (#946). Exclude library scratch **by
  attribution** (ignore allocations made inside that call), never by subtracting a measured size:
  subtraction also hides a whole-frame upload made while the scratch is not live. CodeRabbit caught
  both subtraction variants.
- **xdist × BLAS oversubscription.** `-n logical` puts a worker on every thread, and each worker's
  numpy/OpenMP/numba pools also sized themselves to every thread: load average 84–150, 11–21k native
  threads, and a slower suite. Pinning the five `_THREAD_ENV` variables to 1 in the pytest steps
  measured 223 s -> 170 s (#947). A hard cgroup CPU quota on the runners is the wrong fix — it makes
  CI slower.
- **Never benchmark from `/mnt/c` or `/mnt/d`.** The same full suite took 845 s from a `/mnt/d`
  worktree and 223 s from ext4, and one thread snapshot taken there wrongly suggested BLAS pools were
  not the cause. Benchmark from `~` with a `requirements-ci.txt` venv, as the runner's `_work` is.
- **Fresh-OS traps — each was a silent failure or a first-job failure:**
  - **Smart App Control** (on by default on a clean Windows 11) blocked CuPy's unsigned
    `core.cp313-win_amd64.pyd` with `An Application Control policy has blocked this file`. It was
    turned off; it cannot be re-enabled without reinstalling Windows. Code Integrity events
    3033/3077 name the blocked file.
  - **The Store `pwsh` is per-user**, so `NETWORK SERVICE` cannot run it and every `shell: pwsh` step
    fails. PowerShell 7.7 ships **no MSI**: the win-x64 zip is unpacked to
    `C:\Program Files\PowerShell\7` and that directory is on the machine PATH.
  - **The Windows GPU interpreter needs `cuda-toolkit[...]==13.*`** (`bfs2_installer.CUPY_CTK_HEADER_SPEC`)
    on top of the locked set, or CuPy imports but every kernel compile fails with
    `Failed to find CUDA headers`; and it needs the `-pillow12` centrosome wheel, or `centrosome==1.3.4`
    conflicts with the locked pillow 13. Linux needs neither.
  - **The Linux runner needs `libicu78`** (`Libicu's dependencies is missing for Dotnet Core 6.0`).
  - **Podman has no unqualified-search registries on Ubuntu 26.04**, so the Dockerfile's
    `FROM nvidia/cuda:...` does not resolve; `~/.config/containers/registries.conf` sets
    `unqualified-search-registries = ["docker.io"]`. It also needs `loginctl enable-linger`, or the
    docker job's `/run/user/<uid>` check fails whenever nobody is logged in. The first cold image
    build took 23.5 min.
- **The models bundle is local**: `MODELS_SOURCE_DIR=/mnt/d/dev/bfs_models/models`
  (`D:\dev\bfs_models\models`), cache `~/bfs2-models-cache`. The VAST share is no longer reachable.
- **A release merge can start nothing.** GitHub created no run at all for the 2.43.0 merge commit —
  no Release Please, Tests or GPU Tests — during a notification-latency incident. The
  `action_required` runs on `release-please--branches--…` are the normal bot-PR gate, NOT the release.
  If `gh api "repos/<o>/<r>/actions/runs?head_sha=<merge sha>"` is still empty after a few minutes,
  `gh workflow run release-please.yml --ref main` (empty `tag_name`) creates the release and runs the
  installers and docker; it is a no-op once the release exists.
- **Stale empty `.git/index.lock` files appeared twice on `/mnt/d`** with no git process in WSL or
  Windows. Check `pgrep` and Windows `Get-Process git` before deleting one; never delete a live lock.

## A `!` in a PR title cuts a MAJOR release — BFS2 stays on version 2 (CRITICAL)
release-please's default versioning strategy bumps **MAJOR** for any commit it reads as
breaking, with no other signal required. PR #718 shipped as `feat(installer)!: CP3 TensorRT
deps + remove dead seg_compile_model knob` and the pending release PR #709 silently retitled
itself `chore(main): release 3.0.0` — from 2.31.2, over one removed config knob.
- **Two markers make a commit breaking**, and the parser honours either: a `!` immediately
  before the colon in the header (`feat(scope)!:`), or a `BREAKING CHANGE:` / `BREAKING-CHANGE:`
  token at the start of a line **anywhere in the body or footer** — not just the footer.
  `src/versioning-strategies/default.ts` short-circuits to `MajorVersionUpdate` on the first one.
- **A bare `BREAKING:` is NOT one of them.** #718's body said `BREAKING: seg_compile_model is
  removed.`, which the conventional-commits parser ignores — only the `!` in the header did the
  damage. Don't "fix" a future occurrence by editing the body; the header is what counts.
- **Squash merges carry every commit message into the merge commit body**, so a
  `BREAKING CHANGE:` footer on any commit in a PR reaches release-please even when the PR title
  is clean. The guard checks the title AND every commit.
- **Guard**: `.github/workflows/no-major-bump.yml` fails any PR carrying either marker
  (`scripts/check_no_breaking_change_markers.py`, pinned by `tests/test_no_major_bump_guard.py`).
  It has **no `paths:` filter** on purpose — a breaking marker can ride on a PR touching any file,
  and a path-filtered job would report *skipped* rather than enforce.
- **Recovering an already-wrong release PR**: do NOT set `"release-as"` in
  `release-please-config.json` (deprecated, and sticky — it pins every future release until
  removed). Land a commit on main carrying a `Release-As: <version>` footer; release-please
  walks commits newest-first and the first one found forces the version, rewriting the open
  release PR in place. Describe a removal in prose and use `feat` (minor) or `fix` (patch).
- **A `Release-As:` footer is silently dropped in two ways** — both verified against
  `release-please/build/src/commit.js`, neither raises, and the only symptom is a release PR
  that keeps the wrong version:
  1. **A non-conventional squash header discards the WHOLE commit.** `parseConventionalCommits`
     wraps the parse in `try/catch` and only `logger.debug`s the failure, so a PR titled
     `Guard against major version bumps` (the squash header) parses to **zero** commits and every
     footer in it, `Release-As` included, is gone. The PR title must parse as a conventional
     header — `<type>: ...` or `<type>(<scope>): ...`; the scope is optional.
  2. **The footer must be in the TRAILING footer block.** Once any non-footer prose follows it,
     it is body text, not a footer. GitHub's squash body for a **multi-commit** PR is bulleted
     (`* ci: ...`), so a `Release-As:` in the first commit lands mid-body and is ignored; the same
     footer as the last line parses fine. `Co-Authored-By:`/`Claude-Session:` after it are
     footers too and are harmless.
- **Prefer `BEGIN_COMMIT_OVERRIDE` for a version override.** release-please's
  `preprocessCommitMessage` reads the merged PR's **body** for a
  `BEGIN_COMMIT_OVERRIDE`…`END_COMMIT_OVERRIDE` block and uses it as the entire commit message,
  so it is immune to both traps above and to whatever anyone types in the squash box:
  ```text
  BEGIN_COMMIT_OVERRIDE
  ci: <description>

  Release-As: 2.32.0
  END_COMMIT_OVERRIDE
  ```
  It is keyed on the commit's associated PR (`commit.pullRequest.body`), so it relies on the
  squash merge this repo uses — `git log origin/main --merges` is empty, every commit is a single
  squashed `... (#NNN)`. Under a plain merge each of the PR's commits carries the same PR
  association and would be replaced by the same override text, so the version still lands but the
  changelog repeats it; prefer a `Release-As:` footer as the last line there.
- **Verify a version override before merging, never by reading the spec.** Install the parser
  **pinned to the version the action actually runs** — `release-please.yml` uses
  `googleapis/release-please-action@v5`, so `npm i release-please@<the version that v5 bundles>`
  (check its `package.json`; v5.0.0 bundles 17.6.0, while a bare `npm i release-please` currently
  pulls 17.11.x). Then call
  `parseConventionalCommits([{sha, message, files: [], pullRequest: {body}}])` on the exact squash
  text and assert a `RELEASE AS` note comes back. Reasoning about the regex is how both traps
  above got shipped as "done". The four cases here were checked on **both** 17.6.0 and 17.11.2 and
  agree exactly, so the conclusions are not version-specific — but run the pinned one, because a
  procedure that tests a different parser than CI runs proves nothing about CI.

## Workflow / Actions Bumps
- **Never `gh run rerun` a docker job.** Burns paid Actions minutes from a metered monthly budget. `build-and-push` is non-blocking; it re-fires on the release-please tag, so PR-time docker failures get covered by the release build. If a docker run fails, diagnose + surface to the user; do not retry.
- **Concurrent auth failures across release-please downstream jobs == repo Workflow permissions toggle.** If `build-docker` fails with `ghcr.io ... denied: denied` AND `build-versioned-docs` checkout fails with `could not read Username for github.com` in the SAME release-please run, the YAML is almost certainly innocent. Check **Settings → Actions → General → Workflow permissions** first — a flip from "Read and write permissions" to the restrictive default strips token scopes from both reusable-workflow calls (packages: write) and inline jobs (contents: write at checkout). Re-publish a single tag via Actions → Docker Image Build & Push → Run workflow with `tag_name: v<X.Y.Z>` (and Release Please → Run workflow with the same tag) to recover without cutting a new release. First hit: v2.15.0 release on 2026-05-23.
- **Path-filtered workflows skip most Dependabot PRs.** `test.yml`'s path filter excludes most `.github/workflows/*.yml`, so bumps to `build-installer.yml` / `docs.yml` / `docker.yml` show only the `claude` (skipped) check and look untested. Pre-validate with `gh workflow run <wf>.yml --ref <branch>` against any workflow that supports `workflow_dispatch`.
- **Tests runs on `push: [main]` too — the README badge needs it.** `test.yml` also triggers on merge to `main` (same path filter). This is deliberate: `pull_request` runs are keyed to the PR head branch, never `main`, so the Actions status badge had no main run to reflect and showed a stale "failing" state. Don't "optimize" this back to PRs-only to save a run — the badge (`.../actions/workflows/test.yml/badge.svg?branch=main`) depends on the main run. Use the modern `/actions/workflows/<file>.yml/badge.svg?branch=main` URL for badges, never the deprecated `/workflows/<Name>/badge.svg` form (unreliable, camo-caches stale on private repos).
- **Release-please PR checks sit in `action_required` forever — that's normal, not a failure.** GitHub refuses to auto-run `pull_request` workflows on `github-actions[bot]`-authored PRs, so every release PR spawns ~4 gated runs (Tests, Conda Solve, Sync Deps, Claude). They can't be cleared via the fork "approve" endpoint (not a fork PR) and merging doesn't delete the history. Leave them — the release PR merges fine regardless (every prior release did). To force one green, `gh run rerun <id>` re-triggers it under your user (bypasses the bot gate); only worth it to unstick a specific check, not routinely (metered CI).
- **Land paired action bumps together.** `actions/upload-artifact` + `actions/download-artifact`, the docker-stack (`setup-buildx`, `login`, `metadata`, `build-push`), and any other matched pairs — merge same-major bumps back-to-back to minimize asymmetric prod windows. Merge order: fully CI-green PRs first, then paired bumps adjacent in time.
- **Release-only actions can't be pre-validated on a branch.** `softprops/action-gh-release` and `googleapis/release-please-action` only run on tags / push-to-main. Don't dispatch synthetic tags (creates junk GitHub releases). Trust-merge dependabot bumps and accept that revert is one-line per action if a regression appears at the next release.
- **Dependabot `github-actions` limit is 10** (`.github/dependabot.yml:64`). Lowering it queues bumps silently — we lost a week on checkout/setup-python/cache when the cap was 3 because the prior trio (upload/download/codecov) filled the quota.
- **Dependabot pyproject bumps auto-sync derived dep files.** Dependabot only edits `pyproject.toml`; it can't run `scripts/sync_deps.py`, so the Lint "Verify dependency files are in sync" step (`sync_deps.py --check --skip-locks`) would fail on every dep PR. `sync-deps.yml` now has a `sync-dependabot-pr` job that regenerates `install/{environments,requirements}/**` and pushes the `chore: sync …` commit back onto the Dependabot branch, turning Lint green pre-merge. It needs a PAT (repo `contents: write`) stored as a **Dependabot secret** named `DEPS_SYNC_PAT` (Settings → Secrets and variables → **Dependabot**, NOT Actions — Dependabot-triggered runs only see Dependabot secrets, and a default-`GITHUB_TOKEN` push wouldn't re-trigger Lint). `test.yml` watches `install/environments/**` + `install/requirements/**` so the sync commit re-runs Lint. If a dep PR's Lint still fails on sync drift, the secret is missing/expired.
- **Node-runtime deprecation deadlines.** Current cutover: Node 20 → 24. Forced default `2026-06-02`; Node 20 removed `2026-09-16`. Sweep deprecation annotations across recent runs:
  ```bash
  gh api repos/derekthirstrup/BFS/actions/runs/<id>/jobs --jq '.jobs[].id' | \
    xargs -I{} gh api "repos/derekthirstrup/BFS/check-runs/{}/annotations" \
      --jq '.[] | select(.message | contains("Node.js 20")) | .message'
  ```
  Transitive Node-20 warnings often come from a bundled action inside another (e.g., `actions/github-script` was bundled by `release-please-action@v4`; bumping the parent to v5 fixed the child).
- **Before clicking merge.** Per CLAUDE.md "Before Merging": all required checks must be green and every CodeRabbit inline comment resolved or explicitly dismissed. For Dependabot bumps where path filters block CI from running, "green" means a successful `workflow_dispatch` on the affected workflow, not the absence of failures.
