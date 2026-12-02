# CLAUDE.md

**TEAM MEMORY**: When Claude does something wrong, add it here. Update multiple times a week. The whole team benefits.

## Project Overview

BFS2 is a 3D bioimage analysis pipeline for nuclei segmentation, tracking, and feature extraction. Uses Cellpose 4 for segmentation, optionally Cellpose 3 (separate conda environment) for denoising.

## Common Commands

```bash
# Development
uv pip install --system -e ".[dev]"
streamlit run BFS.py

# Testing
pytest -m unit                      # Fast tests only
pytest -m "not slow and not gpu"    # Skip slow/GPU tests
pytest --cov=bfs2 --cov-report=html

# Linting & Type Checking
ruff check --fix bfs2/ tests/
mypy bfs2/

# CLI
bfs preprocess input.nd2 --output-dir output/
bfs segment input/ --channel 0
bfs pipeline input.nd2 --stages preprocess,segment,track,features

# Verification Workflow (Slash Commands)
/verify        # Static checks: tests, linting, type checking
/verify-app    # Runtime verification: actually use the Streamlit app
/simplify      # Code cleanup and refactoring
/commit-push-pr # Commit and create/update PR
```

## Verification Workflow

**Critical**: Always verify both statically AND by using the actual app before committing UI changes.

### Standard Workflow
```bash
/verify        # Run tests, linting, type checking
/verify-app    # Actually use the app (catches state/cache bugs)
/commit-push-pr
```

### After UI/State Changes
```bash
/verify
/verify-app full  # Comprehensive app testing
/simplify         # If code needs cleanup
/verify-app       # Re-test after simplification
/commit-push-pr
```

### verify-app Modes
- `/verify-app` - Smart test based on git changes (default)
- `/verify-app full` - Comprehensive test of all functionality
- `/verify-app quick` - Just startup and navigation check

**Why verify-app is critical for Streamlit:**
- Static tests miss state management bugs (session state lost, cache stale)
- Unit tests can't detect UI issues (parameters don't update, widgets broken)
- Claude Chrome Extension actually uses the app and detects subtle bugs
- Focuses tests on what actually changed in the commit

## Architecture Patterns

### Typed Request/Result Pattern
All operations use dataclass contracts in `bfs2/types/`:
- **Requests**: `PreprocessRequest`, `SegmentationRequest`, `TrackingRequest`, `FeatureRequest`, `PipelineRequest`
  - All extend `BaseRequest` with `analysis_id`, `run_id`, `output_dir`, `config_hash`
- **Results**: Corresponding types extending `BaseResult` with success, timing, manifest path

### Entry Points
- **CLI**: `bfs2/cli.py` - Python Fire auto-generation
- **REST API**: `bfs2/service/app.py` - FastAPI with Pydantic validation
- **Web UI**: `bfs2/ui/streamlit_app/` - Multi-page Streamlit app

### State Management (Streamlit)
- Centralized in `bfs2/ui/streamlit_app/state.py`
- `AppState` dataclass, `PipelineStage` enum
- Functions: `init_state()`, `get_state()`, `set_state()`, `reset_state()`
- CSV persistence: `load_params_csv_simple()`, `save_params_csv_simple()`

### Cross-Cutting Concerns
```python
# Context for structured logging
with context_scope(analysis_id="exp_001", stage="segmentation"):
    # All code has access to context

# Run logging
run_logger.start_run()  # Writes manifest.json with config hash, git info

# Array backend abstraction
xp = get_array_module()  # Returns cupy or numpy
```

### Configuration
CSV-based via `bfs2/config/parameter_manager.py`:
- Format: `Parameter, Value, Stage, Description`
- `BFS2Configuration` dataclass with defaults
- Scientists can edit in Excel/Sheets

## Key Modules

| Module | Purpose |
|--------|---------|
| `bfs2/preprocessing/` | Denoise (CP3), black reference, Z-attenuation, 3D bounding box cropping |
| `bfs2/segmentation/` | Cellpose 4, merge detection, re-segmentation |
| `bfs2/tracking/` | Overlap, Hungarian, hybrid tracking |
| `bfs2/features/` | Morphology, intensity, texture; CellProfiler integration |
| `bfs2/io/` | File I/O, metadata extraction, manifests |
| `bfs2/visualization/` | Napari viewer integration |

## Dual Environment Architecture

Two conda environments required:
1. **bfs2** (main): Cellpose 4, all processing
2. **bfs2-cp3**: Cellpose 3 for denoising (subprocess)

---

## Code Navigation (LSP)

**Use the LSP tool with pyright for code navigation** - runs locally, faster, saves tokens.

| Operation | Use Case |
|-----------|----------|
| `goToDefinition` | Jump to where a symbol is defined |
| `findReferences` | Find all usages of a symbol across codebase |
| `hover` | Get type info and docstrings |
| `documentSymbol` | List all symbols in a file |
| `incomingCalls` | Find what calls this function |
| `outgoingCalls` | Find what this function calls |

**Prefer LSP over Grep/Glob for:**
- Finding where a class/function is defined
- Finding all usages of a symbol
- Understanding call relationships
- Getting type information

**Example workflow:**
```
# Instead of grepping for "PreprocessRequest"
LSP goToDefinition → bfs2/types/requests.py:78
LSP findReferences → 36 refs across 11 files
LSP hover → type info + full docstring
```

---

## COMMON MISTAKES - DO NOT REPEAT

### Over-Engineering
- Don't add features/refactoring beyond what was asked
- Don't create helpers/abstractions for one-time operations
- Don't add error handling for impossible scenarios
- Don't design for hypothetical futures
- Three similar lines > premature abstraction

### Documentation
- Don't add docstrings/comments/type hints to unchanged code
- Don't create README/markdown files unless requested
- Only comment non-obvious logic

### Backwards Compatibility Theater
- Delete unused code completely
- No renaming to `_var`, no `# removed` comments
- No re-exporting unused types

### Stay Focused
- Don't modify files you're not working on
- Don't "notice" and fix unrelated issues
- Don't modify tests when only asked about production code

### Naming — Reuse Existing Variable Names (don't invent synonyms)
- **Never introduce a new name for a concept that already has a canonical variable/key in the codebase.** Search first and reuse it. Example: z voxel spacing is `voxel_z_um` everywhere (`bfs2/config/voxel_sampling.py`, `default_configs.py`, `parameter_manager.py`, `processing_parameters.csv`) — do NOT add a synonym like `z_step_um`. A second name for the same thing splits config keys, breaks CSV auto-detection, and confuses readers.
- This also means: **don't rename an already-defined variable** when editing nearby code. Keep the established name even if you'd have chosen differently.

### Architecture Violations
- **Always use typed Request/Result pattern** - don't pass dicts
- **Use `xp = get_array_module()`** - never import numpy directly
- **Use context variables** - for structured logging
- **Update `BFS2Configuration`** - when adding CSV parameters
- **Don't create new entry points** - only CLI/API/UI

### Corrective passes: plan every gate from pass 1, then apply them ALL in ONE re-track (CRITICAL)
`api._apply_corrective_passes` runs exactly **two** passes. Pass 1 tracks the raw masks. Every enabled
gate (`track_fragment_correction`, `track_bead_filter`, `track_fragment_rejoin`, `track_merge_split`)
is then planned from *that same* `tracking_data.json`, the targets are accumulated into one dict, and a
single re-track applies all of them at the mask-load hook in a fixed order (beads, rejoin, split).
- **Never re-track once per gate.** The original design nested `run_tracking` per gate, and a pass that
  forwarded only its OWN targets re-read the raw masks and erased the previous gate's work — beads came
  back while the log still reported both stages as having run. The nesting was deleted in the
  merge-split branch; do not reintroduce it.
- **Chaining is not merely slower, it changes the answer.** Each re-track OVERWRITES
  `tracking_data.json`, so a later gate plans against *corrected* tracks. `plan_fragment_rejoins` gates
  a shard on `volume >= 0.5 * frame_median[tp]`, and that median MOVES when another gate adds or
  removes objects. Measured on the AICS61 lattice series at T254: the bead filter dropped 6 objects
  from that frame, the median rose 829 -> 844 um3, the gate rose 414 -> 422, and a 420 um3 survivor
  that qualified without the bead filter silently stopped qualifying with it. Planning everything from
  pass 1 holds that median fixed by construction. Four passes also cost 95 min against 11 min of
  tracking; two passes are 38-47 min.
- **A single-flag test cannot catch the chaining bug**, which is why it stayed latent for as long as
  those gates existed. The guard is a test that enables two gates and asserts BOTH target kinds reach
  the applier.
- **Plans are keyed on `(timepoint, label_id)`, never track id.** Track ids are reassigned on every
  pass, so a plan keyed on them silently matches nothing. This also means a planned label can be gone
  by the time it is applied — an earlier gate may have removed or renumbered it — so every refusal
  path must log its reason. Silent skips hid ten unapplied merge splits across whole sessions.

### A new `bfs` subcommand needs a wrapper on `CSVParityBFS2CLI` — defining it on `BFS2CLI` is not enough
`bfs` dispatches through `BFS2Console(CSVParityBFS2CLI)`, which **composes** `BFS2CLI` (`self._base`) rather than inheriting it. **Fire routes only what `dir()` reports**, and `dir()` does not report names answered by `__getattr__` — so a command reachable only through that fallback dies with `ERROR: Could not consume arg: <command>`, even though the method, its docstring examples and `docs/cli.md` all shipped.
- This is not hypothetical and was not one command: `profile_timing` shipped unreachable in PR #655, and the same audit found `info`, `query`, `service` and `version` had been unreachable too — `bfs version` exited with the Fire error instead of printing a version. `__getattr__`'s docstring *claimed* to cover `info`/`version`, which was true for Python attribute access and false for Fire; trusting that comment is what produced the bug. It now says what it actually serves (shared helpers), and `UNROUTED_COMMANDS` is empty.
- **A test that does `BFS2CLI().my_command(...)` proves nothing about reachability** — it bypasses the console surface entirely. That is why 24 passing CLI tests and green CI still shipped an unreachable command. Assert through the console; `tests/test_cli_csv_parity.py::test_console_exposes_every_base_command_to_fire` now enforces it for every command with no exclusions.
- **Run the real entrypoint once before claiming a command works**: `bfs <command> --help`. If the CLI is too heavy to import in the sandbox, confirm the routing rule directly — `fire.Fire(obj, command=["<name>"])` refuses a `__getattr__`-only delegate and routes an explicitly defined one.

### Parallel worktree agents — `git stash` is shared across every worktree (CRITICAL)
`refs/stash` lives in the common git dir, so a `git stash push` in one worktree can be popped by an
agent in another. In one 17-worker round (PR #740 fixes), five workers popped each other's stashes:
one received the installer diff, one the catalog diff, and one worker's stash entry was dropped by a
sibling that could not re-push it. Every commit was verified file-by-file afterwards, but only because
each worker reported the incident.
- **Never `git stash` when other agents share the repo.** For a before/after comparison use
  `git show HEAD:<path> > /tmp/.../before_<name>.py` and import that copy, or a read-only
  `git worktree add <scratch> <sha>` of the baseline commit.
- **Worktree prompts must say this explicitly**, and must state that the editable `bfs2` install
  resolves to a *different* checkout, so every `python -m pytest`/`python -c` runs from the worktree
  root and asserts `bfs2.__file__` once.
- **Before merging worker branches, compare each one with its expected base (`git diff --name-status`,
  then the full `git diff`) and verify only the assigned changes are present**; drop any leftover
  stash entries only after checking their content equals what was committed.
- **User messages relayed into a worker's context are not addressed to it.** During the #815–#818
  round, the Docker worker received a user question to the coordinator about 3.14t wheels, answered
  it as its final result, and stopped without doing its task, so it had to be relaunched. Every
  worker prompt now carries a guard saying that relayed messages on other topics do not change the
  task and must never end it early.

### To read another ref's file, `git show <ref>:<path>` -- never `git checkout <ref> -- .`
`git checkout <ref> -- <pathspec>` is not a read: it overwrites the working tree with `<ref>`'s
version of every matching path **and stages the result**. With `.` as the pathspec, that is the
whole tree. It was run once to "look at main" from inside a developer's feature-branch checkout:
161 files (121 modified, 40 added) were silently replaced by main's versions and staged, on a
branch whose HEAD never moved -- so `git log` looked fine, and the checkout had been reported clean
minutes earlier. Recovered only because every changed path was verified byte-identical to main
before `git reset --hard HEAD`; had any held uncommitted work, it would have been gone.
- **Read with `git show <ref>:<path>`, `git diff <ref> -- <path>` or `git grep <pat> <ref>`** --
  none of them touch the working tree or the index.
- **Do edits in a worktree** (`git worktree add <scratch> -b <type>/<name> origin/main`), never in
  the checkout the user is working in.

### `import bfs2` can resolve to a DIFFERENT checkout — verify it before trusting any measurement (CRITICAL)
The `bfs2` conda env has an **editable** install whose `.pth` points at whichever clone was
`pip install -e`'d, not necessarily the one you are editing. `import bfs2` from any cwd outside the
repo (a `/tmp` harness, a git worktree, the `bfs` console script) then loads the *other* tree, so a
before/after run measures code you never changed and reports "no regression" for a fix that never ran.
Hit repeatedly during the #740 fix round: several workers produced a full set of AFTER numbers,
noticed `bfs2.__file__` pointed elsewhere, and had to discard and redo the run.
- **Run every `python -m pytest` / `python -c` / `python - < script` from the repo (or worktree) root**
  — cwd wins on `sys.path` — and print `bfs2.__file__` once per harness, asserting it starts with the
  tree under test. `python /tmp/harness.py` does NOT do this; `python - < /tmp/harness.py` from the
  root does.
- **Never verify a local change through the `bfs` console script**: it resolves through the installed
  entry point, i.e. the other checkout.
- Check with `python -c "import bfs2; print(bfs2.__file__)"`, and `pip show bfs2 | grep -i editable`
  to see where the install actually points.

### The local env is NOT the CI env — pin-skew bugs pass here and red CI (CRITICAL)
`install/requirements/requirements-ci.txt` pins **`pandas==3.0.5`** while `pyproject.toml` allows
`pandas>=2.2,<4`, so a conda env sitting on 2.3.x runs different pandas than every CI job. A guard
added in #742 passed locally and failed **both** Test (Linux) and Test (Windows):
```python
sorted(series.astype(str).unique())   # scene ids, one of them missing
# pandas 2.3.3 -> ['S0', 'None']  both str, sorts fine
# pandas 3.0.5 -> ['S0', nan]     str + float -> TypeError: '<' not supported
```
`astype(str)` **no longer stringifies NA in pandas 3** — it leaves a float `nan` in the array. Use
`sorted(str(v) for v in series.unique())`, or `nunique(dropna=False)` when you are counting.
- **Before claiming a change is green, run the touched tests against a second dependency set.** The
  2.33.0 Windows install at `C:\dev\BFS2_<version>_3.13\BFS\.venv` carries the CI-era pins
  (pandas 3.0.5) and is the cheapest second target — see the memory note for the WSLENV recipe.
- **For a large PR, build the CI env itself and also run natively on Windows before pushing.** Use a
  venv from `install/requirements/requirements-ci.txt` plus `pip install -e . --no-deps`. It has no torch, and it pins
  Streamlit 1.65 and pandas 3. #815 and #817 passed the full local suite (15,725 tests) and still went red in CI
  six ways, and none of them showed up in the conda env:
  - A page that imported torch unguarded crashed in a torch-free env.
  - `AppTest.query_params` returns a one-item list in Streamlit 1.64 and a bare `str` in 1.65.
  - A test hard-coded `/` in a path.
  - A test fixture had CRLF line endings.
  - A test had a timing race.
  - Concurrent appends lost data on Windows. Windows has no atomic `O_APPEND`: `open(..., "ab")`
    seeks to the end and then writes, so concurrent appenders overwrite each other. Use `CreateFileW`
    with `FILE_APPEND_DATA` and without `FILE_WRITE_DATA` (`bfs2/ui/assistant/notes.py`).

  Each of these cost a CI round trip that a CI-like run would have caught in minutes.
- **Windows filename rules bite test fixtures, not just production paths.** A fixture directory named
  `Python -> Install` (exercising a POSIX path containing `" -> "`) is unrepresentable on Windows:
  `>` is reserved, and `mkdir` fails with `OSError: [WinError 123] The filename, directory name, or
  volume label syntax is incorrect`. Mark such a case `@pytest.mark.skipif(sys.platform == "win32")`
  rather than reshaping the scenario.

### A dependency-sync commit runs no Tests and moves EVERY pin -- read its whole diff, then run the whole suite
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

### A regression test that passes on the pre-fix tree is not a test — run it there first
Non-negotiable for every new test in a fix PR: **check out the pre-fix code and watch the test fail.**
The #742 review round shipped one that could never fail. It asserted that a genuine `predict_proba`
error propagates instead of being swallowed, using a `random_forest` fixture — but
`RandomForestClassifier.predict()` is implemented as `proba = self.predict_proba(X)`, so the injected
failure raised inside `predict()`, one line *above* the branch under test, on both the fixed and the
broken tree. Switching the fixture to `logistic_regression` (whose `predict` goes through
`decision_function`) made it a real guard.
- **Check what the fixture's own implementation calls** before stubbing a method on it.
- **Use a pre-fix worktree** (`git worktree add <scratch> <base>`) whenever the module imports local
  siblings: `git show <base>:<module> > /tmp/before.py` loads that one file, but its `from bfs2...`
  imports still resolve to the *current* tree, so you end up testing pre-fix code against post-fix
  dependencies and can get a false pass. The single-file copy is only safe for a self-contained
  module whose local dependencies are unchanged.

### A detector checked only on the cases a reviewer NAMED has not been checked
Sampling bias reads as perfect accuracy. A bead-in-nucleus carve looked like **5/5 clean
separation** on the AICS61 series and was reverted the same day: those five labels were the three
the reviewer had flagged plus two "controls" that were the *merged objects* (T155/137, T212/191)
rather than the labels that actually carry bright cores (T155/70, T212/145). Scored over 18 whole
frames the same rule fired on **123 labels, ~7 per frame**, and nothing separated the three
confirmed ones: core volume (confirmed 38.6/47.8/109.0 µm³ against unflagged up to 126.9), peak
intensity (55.8–60.2k against 55.8–63.6k) and persistence all overlap.
- **Score the rule over whole frames the reviewer never mentioned** before claiming it separates.
  Counting only the cases you were handed measures the handing, not the rule.
- **A cue that identifies one population can invert for a neighbouring one.** Persistence finds a
  free fiducial bead, but `BEAD_FIDUCIAL_MIN_NUCLEUS_DIST_UM`'s own comment already said a
  phagocytosed bead *moves with the cell* — so a FUSED bead is precisely the one that does not sit
  still (confirmed 4/9 and 1/9 frames against unflagged 9/9 and 8/9). Read the constants' rationale
  before assuming their cue transfers.
- Beads may only be filtered at close to 100% accuracy: deleting a mitotic nucleus teaches the
  segmentation model to erase them, which is far worse than leaving a bead in.

### A corrective pass that judges its own output is the last resort, not the first
Look for the evidence in pass 1 before adding a pass that re-reads pass 2. A third tracking pass
was added to revert merge-splits whose piece the tracker could not follow; reviewer verdicts on 37
annotated cases showed it reverted **4 genuine two-nucleus merges out of 7**, and piece lifetime
separated nothing at any threshold (approved reverts 0/1/2 frames, rejected 0/4/4). Every false
split was already visible in pass 1 as a chronically large nucleus that had dipped for a frame or
two — 0.87–1.24x its own lifetime median against 1.57–2.68x for every confirmed split — so one
guard in the planner replaced a whole 20-minute pass and got a better answer.
- **A rolling baseline cannot flag its own anomaly.** The 3-frame window the trigger compares
  against is the thing that dipped, so a rebound reads as a jump; the track's own lifetime median
  is the reference that does not move with the defect.
- Deleting the extra pass is a better outcome than optimising it. The planned follow-up here was an
  in-place undo to make pass 3 cheap — wasted work, because the pass should not have existed.

### The sliding-window tracker never sets `avg_diameter` — "fixing" that regressed Figure 5 (CRITICAL)
On the default path (`track_global_window > 0`) `NucleusTracker` never sets `avg_diameter`, so
`detect_mitosis_by_volume` never runs and every diameter gate falls back to the search radius. It
reads like a bug: the detector has been dead on that path since it was added, and the four settings
only it reads (`track_mitosis_volume_percentile`, `track_daughter_max_distance_factor`,
`track_daughter_volume_ratio_max`, `track_min_track_length_for_mitosis`) do nothing there.
Setting `avg_diameter` on the window path was built, unit-tested green, and then re-run on the
Figure 5 lattice series (T100–T299, scored with the figure's own reference): **106/106 confirmed
divisions with 1 false call became 83/106 with 4**. The volume detector reads a mother's prophase
condensation (0.4–0.7x her usual volume) as a division one to five frames early and takes an
established neighbour 10–15 µm away as the second daughter, giving double divisions, orphaned real
daughters and identity swaps. The window path keeps the search-radius gates on purpose, warns when
one of those four settings is changed, and
`test_track_timepoint_sliding_window_keeps_avg_diameter_unset_and_skips_volume_mitosis` pins it.
- **A tracking change is validated on a scored real series, not on synthetic tests.** The synthetic
  division was found correctly before and after; only the 200-frame series showed the damage.
- **"The code never runs" is not "the code is safe to turn on".** Measure what dead code does on
  real data before reviving it; deleting or documenting it may be the better fix.

### numpy dtype promotion — two traps that silently double memory or lose labels
- **`np.min_scalar_type()` returns an UNSIGNED dtype for every non-negative integer** (it is signed
  only for negatives, float for floats), and label ids are always non-negative — so folding it into
  `np.result_type()` widens signed arrays that never overflow:
  `result_type(int16, int16, min_scalar_type(300))` is **int32**, and
  `result_type(int64, min_scalar_type(2**32+7))` is **float64** — an integer label array turned into
  floats. Widen only when the natural dtype cannot hold the value:
  ```python
  dtype = np.result_type(a.dtype, b.dtype)
  if max_id > np.iinfo(dtype).max:
      dtype = np.result_type(dtype, np.min_scalar_type(max_id))
  ```
- **A per-file property must be promoted across ALL files, never read from file 0.**
  `omezarr_converter` took the output dtype from the first TIFF, so a tracked-mask series that starts
  uint16 (ids still under 65535) and becomes uint32 later published a uint16 store and wrapped every
  later id back to zero. `visualization/dask_loaders._stack_metadata` already had this right
  (`np.promote_types` over every file); copy that. Read `tf.pages[0].dtype`, not
  `get_tiff_metadata()` — the latter walks all 996 IFDs (2.0 s vs 12 ms per real lattice file).
- **numpy slice assignment casts UNSAFELY and silently**: `a[box] = wider` wraps without raising, so a
  widened crop written back into a caller's fixed-dtype volume deletes objects
  (`65536 -> 0`). Promote the destination first.

### Branch Naming
- **NEVER use random/auto-generated branch names** (e.g., `claude/trusting-borg`, `claude/merry-otter`, `claude/focused-faraday-0EN1C`, `claude/release-please-pr-failure-XsW8Y`)
- Always use descriptive branch names following the PR title format: `<type>/<short-description>`
- Examples: `fix/dual-gpu-longpath`, `feat/model-caching`, `refactor/scene-loop`
- Worktrees are no exception — rename immediately if the tool generates a random name
- **Never use the `claude/` prefix.** Every branch is plain `<type>/<short-description>` (e.g. `fix/duckdb-win-segfault-diag`) — no exceptions for web sessions.
- **System-assigned branches**: when Claude Code on the web assigns a random `claude/<adjective>-<noun>-<id>` branch at session start, switch to a plain `<type>/<short-description>` branch BEFORE the first commit (e.g. `git checkout -b fix/gpu-vectorized-analyze-image`). Drop the `claude/` prefix entirely — do NOT keep it. Do NOT commit to the system-assigned branch. User instructions outrank the session-prompt's branch name.

### Detection/Compatibility Checks
When implementing detection logic (e.g., checking if a library supports a feature):
- Test against known positive AND negative cases before proceeding
- Verify actual function signatures from source, not assumptions
- Check library version and API docs before implementing version-dependent features
- Example: Cellpose tuple support detection needed multiple iterations because initial logic didn't properly detect tuple parameter acceptance

### Cellpose 4 Model Selection — `pretrained_model=`, never `model_type=` (CRITICAL)
CI has no cellpose, so this ships green and only shows up in a real run's log.
- **`CellposeModel(model_type=...)` is ignored in v4.0.1+** (it logs `model_type argument is not used in v4.0.1+. Ignoring this argument...`) and the constructor falls back to its `pretrained_model` default (`cpsam_v2` in 4.2.x). The orchestrator passed built-in names (`cpdino`, `cpsam`, …) as `model_type=` and only custom weights paths as `pretrained_model=`, so **every built-in selection silently ran cpsam_v2** while every log line claimed the selected model. Built-in names and weights paths both go through the same kwarg: `pretrained_model=`.
- **Cellpose substitutes its default for any name it doesn't recognize** (`pretrained_model not found, using default model` — a warning, not a raise), so a typo or a legacy CP3 name (`nuclei`, `cyto2`) mislabels a whole run. `_assert_loaded_model_matches` compares `model.pretrained_model` against the request after construction and raises `ModelDependencyError`. Keep that check next to every `CellposeModel(...)` call. **File**: `bfs2/segmentation/orchestrator.py`
- The UI label prefixes are cosmetic only: `built-in: <name>` options store a bare name, `<role>: <file>` options store an absolute weights path (`bfs2/ui/streamlit_app/model_discovery.py`). They are not what selects the model.

### CuPy Memory Pools (CRITICAL - GPU OOM)
- **Never call `cp.cuda.set_allocator(MyPool().malloc)` and then free `cp.get_default_memory_pool()` elsewhere.** After `set_allocator`, allocations go through your private pool but `get_default_memory_pool()` returns a *different* object — so every `get_default_memory_pool().free_all_blocks()` cleanup frees the wrong (empty) pool and the real VRAM is never reclaimed. This caused per-timepoint `OutOfMemoryError` in the CP features phase on large/lattice volumes: the fast-GPU-features step grabbed VRAM into the private pool, the "Freed GPU memory pools" pre-CP cleanup was a silent no-op, and CP starved (PR #379, v2.19.x).
- **Keep the whole process on CuPy's default pool.** `_init_cupy` binds `_CP_MEM = cp.get_default_memory_pool()` (no `set_allocator`) so all existing `free_all_blocks()` calls actually work. **File**: `bfs2/features/measurement_pipeline.py`
- **Free full-volume GPU temporaries before `free_all_blocks()`.** A still-referenced array (e.g. `mask_gpu` from relabeling) is "in use", so `free_all_blocks()` can't reclaim it. `del` the relabel temporaries once the CPU result is built, *then* free. **File**: `bfs2/features/cp_measure_wrapper.py`
- **Free blocks are stream-bound.** A block freed on one stream/worker-thread is not reusable by another, so a per-timepoint `cp.asarray` can OOM even when `pool=N GB, used=0`. Call `free_all_blocks()` (no stream arg) right before the large transfer to return blocks to the driver.
- GPU-only lines can't run on CI (no GPU) → mark them `# pragma: no cover` or `codecov/patch` fails.

### CuPy ↔ PyTorch cuBLAS conflict on Windows + Blackwell (CRITICAL - `bfs train`)
Only reproduces on a real Windows + Blackwell (sm_120) GPU with `torch …+cu132`; trains fine on Linux/WSL with the identical code, so unit tests and WSL runs never catch it. Symptom: `bfs train` fine-tuning dies right after `>>> saving model to …` with `CUDA error: CUBLAS_STATUS_NOT_INITIALIZED when calling cublasSgemm(...)` — even with tens of GB free VRAM (it is **NOT** OOM, and **NOT** a torch/CUDA mismatch; the warmup matmul and 3 min of GPU flow-gen succeed first).
- **Root cause:** importing CuPy (`cupy-cuda13x`, bundles its own cuBLAS) into the training process poisons PyTorch's *batched* `cublasSgemm`. The first failing op is Cellpose **4.2.x**'s torchvision data augmentation `random_rotate_and_resize` → `_gen_affine_grid` → `Tensor.bmm` (4.1.1 used a numpy path and never hit it). Isolation: no-CuPy → trains; CuPy imported (even without `.use()`) → crashes.
- **Fix:** initialize PyTorch's cuBLAS handles (a small `matmul` **and** `bmm`) on every visible GPU **before the first CuPy import**. `warmup_cublas_before_cupy()` (`bfs2/training/trainer.py`) does this; it is called at the very top of `bfs2.cli.main()` (the parity console transitively imports the preprocessing pipeline → CuPy) for the `train`/`train_sweep` subcommands, and again in `run_training()` as a secondary guard. **Warming AFTER CuPy is already imported does NOT work** (the handle gets dislodged by the model load), so the call must precede the CuPy import — placement matters.
- `finetune()` also binds the GPU with **PyTorch only** (no `bfs2.utils.gpu_scheduler`, which imports CuPy) and `_warn_if_gpu_unavailable()` probes via `torch.cuda`, to avoid *adding* CuPy imports to the train path.

### Relabeling a big label volume: four ways to make it 3x slower than it has to be
A continuation merge doubled a 2-pass lattice run, 40 min to 83. None of it was in the new
tracking passes: it was `_relabel_tracked_masks`, 18.9 min per pass against 4 s when the
merge is off. Measured per file on a real 702x970x1014 uint16 mask (1.4 GB in memory,
3.2 MB on disk), whole-path cost went **6.79 s -> 2.11 s** and output **13.0 MB -> 4.6 MB**.
Verified end to end on the same 200-timepoint series: **83.2 min -> 56.8 min**, relabel
**18.9 -> ~7.3 min per pass**, mask series back to **0.83 GB, all zstd** (it had been 1.75 GB
with 111 LZW files beside 89 zstd). Outputs are byte-identical across the two runs -- same
379 tracks, 95 divisions, 38204 detections, same track id set, no track's frame list or
volume changed -- which is the only thing that makes a perf change safe to keep.
- **An `int64` LUT indexing a `uint16` volume allocates 4x the input and costs 4x the time.**
  `np.arange(m + 1, dtype=np.int64)` then `lut[mask]` turns 1.4 GB into a **5.5 GB int64
  result** — **2.71 s vs 0.71 s** native — and it is immediately cast back down. Build the
  LUT in the narrowest dtype that holds every value it may *emit* (`_tracked_mask_dtype` of
  the max over `m`, the remap's values, and any `orphan_floor + m`), then `astype(...,
  copy=False)` so the cast is free when it already matches. Bound the output with
  `lut.max()` (O(labels)), never `relabeled.max()` (another 690 M-voxel pass).
- **Don't call `np.unique` on the volume to answer a question `max()` already answers.**
  It cost **2.01 s per frame** purely to drive "does this frame contain a remapped id".
  `any(0 < old <= int(mask.max()) for old in remap)` is exact for that and reuses a max()
  you already need. Keep the full label scan only where the labels themselves are needed
  (here, the compaction path's orphan remap).
- **An "affected" set containing items that cannot hold the thing you are changing defeats
  the optimization silently.** `affected_tps` unioned the merged child's span with the
  ROOT's, but a relabel only rewrites the child's OLD id and a track's label appears only in
  its own frames. Roots are often movie-length, so 9 merges marked **200 of 200** timepoints
  where the children alone cover 106 — every extra file read and scanned to hit an
  early-exit. The early-exit hid it: the work looked free because nothing was written.
- **A rewrite path that hardcodes a codec the writer didn't use silently inflates the
  dataset.** The tracking loop writes with `mask_compression` (**zstd** by default); the
  relabel wrote `compression="lzw"`, tripling every file it touched. One run ended with
  **111 LZW files beside 89 zstd** and the series at **1.75 GB vs 0.83 GB**. Preserve the
  source file's own codec (`TiffFile(...).series[0].pages[0].compression`) rather than
  naming one, so the series stays consistent whatever the project set.
- **Build a per-file cost model and check it reproduces the observed wall time before
  changing anything.** read 0.83 s + unique 2.01 s + int64 LUT 2.71 s + write, times ~111
  rewritten frames, lands within a minute of the measured 18.9 — which is what proved the
  slowdown was this function and not the new passes, without profiling a whole run.
- **But do NOT quote a wall time from that model.** The same single-file benchmark that
  localized the cost correctly was **2x optimistic** as a predictor: 2.11 s standalone
  against **~4.1 s in situ**, because it re-read an already-cached mask and wrote to a local
  temp dir, while the run reads and writes the network-backed output directory under
  concurrent load. Predicted ~47 min, measured 56.8. Use the model to find WHERE the time
  goes; measure a real run to say HOW MUCH you saved. Same cold-vs-cached trap as the
  OME-Zarr reader benchmarks above.
- **A model built from the RUN'S OWN phase timings does predict, though — the distinction is
  which model, not whether to model.** The next optimization on the same function (compose
  the two continuation remaps, relabel once instead of twice) was estimated at ~9.5 min from
  log timestamps alone — `merge -> post-filter` 7.7 min and `merge -> saved` 4.7 min, read
  straight out of the run that had just finished — and measured **9.7** (71.2 -> 61.5 min).
  Within 2%, because the inputs were already in-situ: real files, real filesystem, real
  concurrency. A standalone benchmark of one file has none of that and was 2x out. So: time
  phases from the log of a real run to predict; use a micro-benchmark only to localize.
  **File**: `bfs2/tracking/orchestrator.py`, `bfs2/tracking/nucleus_tracker.py`.

### Cellpose 3 denoise is CPU/GIL-bound, not GPU-bound — `tile=False` is ignored (CRITICAL)
Only visible on a real volume with a GPU, so nothing in CI sees it. The tell in a live run is
`nvidia-smi` reporting near-idle GPUs (0-6%) while `avg_eval_s` sits around 45 s per timepoint.
- **`DenoiseModel.eval(tile=False)` does nothing.** The `tile` argument is accepted, documented,
  and never read: `_eval` unconditionally calls `cellpose.core.run_net`, which always tiles. BFS2
  passes `tile=False` at both eval sites and has always been tiled anyway.
- **`batch_size` does nothing either** — `eval` never forwards it to `run_net`, which keeps its own
  default of 8. Measured 61.6 vs 61.1 ms/plane across `batch_size` 8..32; do not "fix" performance
  by raising it. Passing it to `run_net` directly is possible but was measured *slower*
  (58.6 ms/plane at 8, 75.3 at 72, 83.3 at 576) — the cost is not launch overhead.
- **Where the time actually goes** (cProfile of the shipping TensorRT+bf16 path, 970x1014 planes,
  36 tiles each): `Stream.synchronize` 0.577 s (GPU), `average_tiles` 0.177 s, `reshape`/`resize`/
  `make_tiles`/`pad` ~0.15 s — i.e. **~43% is NumPy on the CPU**, holding the GIL.
- **That GIL time is why `gpu_slots` barely scales on one device.** Per 702-plane volume, aggregate:
  eager 1 slot 42.2 s, 4 slots on one device 39.8 s (**1.06x**); TensorRT 1 slot 28.2 s, 4 slots on
  one device 19.2 s, 2 devices x 2 slots 15.1 s, 2 devices x 4 slots 12.0 s, 2 devices x 4+4 slots
  10.6 s. Eight slots DO get most of the way there by brute force -- they just do it by holding
  8 volumes in host RAM (the runner sat at 83.8 GB RSS with 12 in-flight).
- **The GPU tiler saturates at 2 slots, where Cellpose needs 8.** Same volume, TensorRT both sides:
  1 slot 18.2 s (1.55x over Cellpose's 28.2), and 9.3 s from 2 slots on 2 devices -- unchanged at
  4 and 8 slots, i.e. genuinely GPU-bound at last. Against Cellpose's *best* 8-slot 10.6 s the gap
  is only 1.14x, so quote the single-slot or the end-to-end figure, not the 8-slot one.
- **End-to-end through the production path it is 1.30x** -- 16 real timepoints, project CSV settings,
  2 GPUs x 4 slots: **30.9 s/tp off vs 23.8 s/tp on**. The off-case matches the real 99-timepoint
  gap-fill run (28.3 s/tp), so ~2/3 of production denoise time is NOT denoise compute (the compute
  ceiling is 10.6 s/volume). Whatever that remainder is -- read, rescale, stats, save -- it is the
  next thing to profile, and no amount of inference tuning will touch it.
- **Precision knobs are worth less than they look on the tiled path**: bf16 autocast is 58.2 ->
  54.4 ms/plane (1.07x) because the net is not the bottleneck; TensorRT is the real win
  (58.2 -> 38.4). `cudnn.benchmark` and `channels_last` changed nothing measurable.
- **Fix**: `bfs2/preprocessing/denoise_tiled_gpu.run_net_tiled_gpu` reimplements `run_net`'s tiling,
  taper mask and averaging in torch on the device — same geometry, same arithmetic, one upload and
  one download per chunk of planes. Enabled by `denoise_gpu_tiler` (default **off**). Output matches
  `core.run_net` to ~6e-5 absolute (3e-4 relative), which is the same order as Cellpose's own
  batch-to-batch cuDNN variation — but it is **not bit-identical, so do not switch it on partway
  through a timelapse.** Its batch must not exceed the TRT engine's dynamic profile `[1,
  trt_batch_size]`, so `denoise_trt_batch_size` feeds both.
- **Untiled full-plane inference is NOT a drop-in speedup.** It is 2.5x faster (58.2 -> 23.2 ms/plane
  with bf16) and removes the 1.8x tile-overlap redundancy, but the style vector is a global average
  pool, so computing it per-plane instead of per-tile changes the result materially: corr 0.992,
  max |delta| 0.90 on a 4.75 range. Do not "honor `tile=False`" by running the whole plane.

### Segmentation: four silent defects found by running one real lattice series (CRITICAL)
None of these raises on its own and CI sees none of them (no GPU, no cellpose). Three change
*which* path runs, so the stage reports success with the wrong result.
- **`seg_method` is a migrate-DELETED duplicate of `seg_nuclei_method`** and three call sites read
  it as `params.get("seg_method", "2d_stitched")`. A migrated project CSV carries only the canonical
  key, so every project configured `3d_flows` silently ran **2D+stitching** — different
  preprocessing, different inference dispatch, different object counts (150 vs 168 on one real
  timepoint) — while the CSV, the UI and the log line all said 3d_flows. `select_compartment_preproc_prefix(params, "nuclei")`
  already encodes the precedence; use it and never read the deleted key. A test greps the module
  for `params.get("seg_method"`.
- **`seg_use_bfloat16=True` silently DISABLED TensorRT, and broke the fallback it fell back to.**
  Cellpose ViT backbones keep precision in a plain `_dtype` attribute that `nn.Module.to()` never
  converts, and emit a placeholder style vector as `torch.randn(..., dtype=self._dtype)`
  (`cellpose/vit.py:229`, commented "for backwards compatibility"). The ONNX export therefore traced
  a **bf16** `RandomNormal` → `INVALID_VALUE: Unsupported data type in randomNormal` → WARNING and
  eager fallback. Worse, `_CPNetWrapper(net).to(dtype=fp32)` mutates the CALLER's net in place and
  nothing restored it, so the eager fallback then died with `Input type (struct c10::BFloat16) and
  bias type (float) should be the same` — the attempt to optimize broke the path it fell back to.
  `_net_export_dtype` now holds the net at the export dtype via Cellpose's own `dtype` property
  (which converts params AND `_dtype`) and restores it.
  **A bf16 TRT build failure is NOT missing hardware support.** Blackwell runs bf16
  ConvTranspose natively (cuDNN/CUTLASS map it to a dgrad matmul on the Tensor Cores). The failure
  is a known TensorRT 10.x/11.x **Myelin** bug: the Cast nodes TRT inserts to convert a fp32 ONNX
  graph to bf16 land either side of the ConvTranspose and type inference gives up --
  `Error Code 9: ... deconv: y_castOut-(bf16[...]) ... No matching rules found for input operand
  types`, then `Error Code 10: Could not find any implementation for node
  {ForeignNode[input_cast...y_castOut]}`. The code shipped a warning *guessing* "GPU may lack bf16
  ConvTranspose support" while `except RuntimeError:` threw the real message away, so nobody had
  ever seen it. **Log the exception, never a guess about the cause.** NVIDIA's documented workaround
  -- separate the ConvTranspose from the adjacent Casts -- is implemented as
  `_pin_deconv_layers_to_fp32` (`PREFER_PRECISION_CONSTRAINTS` + `layer.precision = float32`);
  measured on sm_120 / TensorRT 10.14 it turns an empty-blob build into a working bf16 engine.
  Strongly-typed bf16 is NOT the alternative -- it is reported to segfault in Myelin on sm_120.
- **Cellpose's ViT style output is `torch.randn(...)`** (`cellpose/vit.py`, commented "for backwards
  compatibility") -- pure noise nothing reads. It traces as ONNX `RandomNormalLike`, which TRT
  rejects in bf16 and cannot assign a tactic to in fp16. `_CPNetWrapper` exports it as
  `zeros_like` when a runtime probe (run the net twice, compare) shows the style is
  non-deterministic; a real computed style (the CP3 denoise CPnet's `make_style`) passes through.
- **Look the property up on the TYPE, not `type(net).__dict__`** — `dtype` is declared on the CPSAM
  base and CPDINO inherits it, so a `__dict__` lookup misses it and the fix silently no-ops. The
  first version of both the fix and its unit test had this bug: the fixture declared `dtype` on the
  concrete class, so the test passed while the real model still failed. **Verify a TRT fix by
  building an engine against the real model**, not only through a fake net.
- **The cuBLAS warmup was missing from the Streamlit entrypoint.** `bfs2.cli.main` warms for
  `train/train_sweep/batch/pipeline/segment`, but `BFS.py` did not, and `streamlit_app/app.py`
  imports CuPy — so a GUI segmentation run could never build a TRT engine on Windows + Blackwell
  (`CUBLAS_STATUS_NOT_INITIALIZED` from `cublasLtMatmulAlgoGetHeuristic` during the ONNX export).
  **Measured: warming AFTER the CuPy import does not work** — import the orchestrator, then warm,
  then `a @ a` still raises on both devices. It must run at process start, before the first bfs2
  import that pulls CuPy.
- **A flat preprocessed layout resolved to zero scenes.** `_resolve_batch_scene_inputs` only accepted
  `{file_stem}_S*` subdirectories, but the TIFF-folder + crop chain writes stage folders flat with
  the scene folded into the filename, and the denoise stage renames the stem to its *input folder*
  (`AttenuationCorrected_Crop_C1_T0100.tif`), so neither the subdirectory nor the original stem
  survives — `FileNotFoundError: Could not resolve segmentation input source` on data that is
  present and readable. It now treats a folder holding TIFFs directly as one scene. Related:
  `seg_nuclei_input_source` labels map to a *chain* name, and the denoise stage names its output
  after the chain it actually ran — a fixed-offset black reference yields
  `Raw_AttenuationCorrected_Denoised`, not the `BROffsetCorrected_...` the "Black Ref + …" label
  maps to — so an absent mapped folder now falls back to the **sole** denoised folder (two or zero
  stay an error; never guess between them).

### TensorRT 11 is strongly typed only — precision is chosen at ONNX export (CRITICAL)
torch-tensorrt 2.14 requires `tensorrt>=11.1,<11.2`, and TensorRT 11's Python bindings no longer have
`BuilderFlag.FP16/BF16/INT8`, `OBEY/PREFER_PRECISION_CONSTRAINTS`, `NetworkDefinitionCreationFlag.EXPLICIT_BATCH`,
`ILayer.precision` or `set_output_type` (verified in NVIDIA/TensorRT v11.1 `python/src`). A builder that probes
those with `getattr` does not fail; it silently builds an **FP32/TF32** engine. The CP3 env resolved 11.1
under a `<11.2` pin while the main env sat on 10.16, so it was already on that path.
- **The engine runs in the ONNX graph's dtypes.** Export the net in fp16 (bf16 only on request), and keep
  sensitive ops fp32 with `KeepOpsInFp32` (`bfs2/segmentation/trt_compile.py`), which writes the
  `Cast -> Op(fp32) -> Cast` islands into the graph. Engine I/O is then fp16/bf16, so callers must cast
  (`TRTEngineModule.forward` does).
- **Engine plans do not cross TensorRT versions.** The `TRT_ENGINE_VERSION` / `LF_TRT_ENGINE_VERSION` cache keys
  bump with every such change, and a plan that fails to deserialize is deleted and rebuilt, not treated
  as "TensorRT unavailable".
- **An fp16 export overflows any reduction whose sum can pass 65504 -- keep it in fp32 in the graph.**
  The CP3 denoise style vector is `x / sqrt(sum(x**2))` over 256 channels: a bright tile with mean
  activation ~16 overflows, the style becomes 0, and the whole tile is predicted with the wrong style.
  On a real lattice stack the v2 fp16 denoise engine matched eager in its float stats (max 1.5981 vs
  1.5972) yet bright tile-shaped regions over z 8-37 were off by up to ~20000/65535. Global stats and
  correlation (0.999) hid it; only the per-voxel diff distribution (p99.99, count over 5000, the
  z-range of large diffs) showed it. `_export_friendly_make_style` now upcasts the norm (`TRT_ENGINE_VERSION` 3).
  The Cellpose 4 ViT segmentation nets do not compute a style, which is why their masks matched (IoU 0.997).
- **An fp32 norm island can build into a pathologically slow kernel -- profile the engine, not the pipeline.**
  The v6 label-free engines (InstanceNorm -> GroupNorm, kept fp32 by `KeepOpsInFp32`) were correct but
  ~8x slower than eager (31 s vs 4 s per stack): Myelin fused each norm into one single-pass kernel, and the
  five full-resolution ones took 355 of 441 ms per batch. An `IProfiler` on the execution context named them
  at once. Writing the statistics as explicit fp32 two-stage `mean`s (`_SplitStatInstanceNorm`) built a 27 ms
  engine (eager 79 ms); an fp16 norm did not build at all (NVRTC failure). A verification pass says nothing
  about speed -- time the engine against eager before calling a TRT port done.
- **fp16 engine errors changed published masks (Figs 2/4) and none raised (v5).**
  - **cpsam: SAM's neck `LayerNorm2d` overflows in fp16, on TensorRT 11.1 AND 11.4.** It is hand-written
    `mean`/`pow(2)`/`sqrt`, not `F.layer_norm`, so pinning LayerNorm did nothing. Raw dim tokens deviate by 434
    and 434^2 = 188k > 65504, so the token collapsed to the bias: 66 nuclei where fp32 finds 9 (cpsam_v2 on 11.4:
    118 where it finds 20). 11.4's builder logs "Forcing Reduce or Pow Layers in FP32" and still overflows. v4's
    "residual stream peaks at 78, so not an overflow" was wrong (a norm squares deviations); autocast only fixed it
    because `pow` is on its fp32 list. `_keep_layernorm2d_in_fp32` plus `FP32_ISLAND_FUNCS` (norms, softmax, GELU)
    make it explicit; GELU in fp16 alone left a one-sided +0.015-logit shift.
  - **cpdino-vitb on TensorRT 10: an fp16 attention softmax.** DINOv3 activations reach 1842; pinning only the 12
    softmax layers took 28 nuclei back to fp32's 20.
  - **dino fp16 engines still shift 1-2 borderline nuclei on dim raw stacks** on any TensorRT (fp16 rounding of a
    residual stream at 1842; no island fixes it; denoised stacks match). `seg_tensorrt_exact` builds an fp32 graph
    with fp16 attention matmuls that matches eager fp32, at +69% (cpdino) / +23% (vitb) per stack.
  - `CellposeModel(use_bfloat16=True)` casts the net, so an engine exported from it carried bf16-rounded weights
    under the same plan name; `_fp32_export_source` reloads the checkpoint.
  **Judge an engine by the mean cellprob shift just below 0 on raw dim stacks against eager fp32, next to eager
  fp32 with TF32 off.** A shift whose flips all go one way is a defect even when object counts match and the
  flip rate is small. Locate it by running parts of the net in fp16 in PyTorch, then by pinning TensorRT layer
  kinds. **When comparing export variants, export each one from a tree that does not already contain the fix**:
  an "old export" run through the patched `_export_onnx` silently carried the new islands and made TensorRT 11.4
  look like it had fixed cpsam. Harness and evidence: `D:\BFS_repro_main_20261027\fig2\netprobe\`.
- **Dependabot can edit a COMMENT instead of the pin.** #790 changed `<2.13` to `<2.15` inside a
  `pyproject.toml` comment and left the real `torch-tensorrt` requirement untouched. Read the diff, not the title.
- **triton-windows moves with torch, never alone**: each minor pairs with one torch minor (3.7 <-> 2.12,
  3.8 <-> 2.14). Dependabot ignores its minor bumps.

### Benchmark and scaling sessions, 2026-09-28 to 10-06: traps that each cost hours
- **`expandable_segments` breaks CUDA under WSL2.** With `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  the first CUDA allocation raises `CUDA driver error: unknown error` (torch 2.12.1+cu132); native Linux
  and Windows are fine. 139 queued jobs died in ~6 s each. `ensure_expandable_segments()` is now a no-op
  under WSL (`bfs2/utils/wsl.py::is_wsl`). Smoke-test any allocator setting before a long queue:
  `python -c "import torch; torch.ones(16, device='cuda')"`.
- **A waiter can deadlock a measurement gate.** The gates treat any process whose command line holds the
  study folder name as a foreign job, so a wait script run from that folder blocked the ladder for 2 h.
  Run waiters from the scratchpad; anchor `pgrep -f` patterns (`python[^ ]* [^ ]*runseg\.py`) so they do
  not match their own shell; each queue honours only its own PAUSE/STOP file -- never wait for a "natural gap".
- **Copies stacked in z are not a scaling volume.** The ROI z-range kept one dominant run of slices, so
  z-tiled copies with empty margins came back as one copy (798 nuclei instead of 3,200, no warning). #800
  keeps every comparable run and warns on a dropped one, but tile in XY and assert the object count anyway.
- **Tiled translation copies are not a segmentation-exactness test.** Cellpose's `make_tiles` lays tiles
  with `np.linspace` over the whole image, so each copy sees a different tile layout and copies segmented
  in one volume differ at ambiguous boundaries (~0.3% split/merge on the 353 Gvox lattice volume, the
  same rate in C0). Exactness means OOC == C0 on the same volume; copy-count arithmetic holds only for
  MASK copies (the tracking scaling volumes).
- **Block-wise flow following: escaped points must move in bulk.** `blockwise_dynamics._follow_pointwise`
  stepped each point that left its halo one at a time; full-resolution cells send ~326k of them, and the
  job sat >2 h on one core with the GPU idle (C0: 37 min). `_follow_rebinned` fixes it bitwise-identically.
  Nuclei and downsample-2 runs send a few hundred, so **test with full-resolution cells**.
- **Windows memory-mapped scratch needs trimming, write-back and read-ahead** (none of it happens on Linux,
  so WSL runs never show it). Every touched page stays in the working set; a `FILE_ATTRIBUTE_TEMPORARY`
  file is never written out; trimmed dirty pages pile up on the Modified list (187 GB) and
  `psutil.virtual_memory().available` excludes them, so the 20 GiB floor kills the job while private bytes
  read 33 GB. Fix: no temporary flag, trim once a second, `FlushViewOfFile` in address order, backpressure.
  Scratch larger than RAM turns strided reads into 32 KB fault clusters (4.7 TB read for 350 GB):
  `PrefetchVirtualMemory` exact ranges plus row-band reads. Log Modified/Available/Standby with `typeperf`
  on every Windows run, and when a watchdog calls `os._exit`, kill its children too -- an orphaned
  `nvidia-smi -lms` held the WSL interop pipe open and hung the queue for 3.4 h.
- **WSL's page cache is Windows memory.** Streaming tens of GB of Parquet in WSL filled its cache to 93 GB
  mid native-Windows run; `autoMemoryReclaim=gradual` returns it slowly. No I/O-heavy WSL work during a
  native-Windows measurement.
- **"Compute once, reuse" state shared across worker threads must come from a defined input.** The denoise
  selfcal recast was frozen by whichever timepoint finished first: 5 identical runs, outputs 11-32% apart.
- **tifffile auto-switches to BigTIFF only for UNCOMPRESSED data.** A zstd stack over 4 GiB raises
  `struct.error` and leaves a 4 GiB partial file that opens as one 2-D page, which skip-if-exists then
  accepted. Pass `bigtiff=` from the uncompressed size; skip-if-exists checks page count and shape.
- **A feature can exist only in a local clone.** Fig 3 used `seg_boundary_mode=expand_cells` from an
  unpushed branch; `run_segmentation` read the raw value and silently ran "none" while the CLI raised
  (#796). Validate every CSV enum with `as_literal` at every entry point, and confirm each option a paper
  uses is on main (`git log origin/main -S <name>`, not `--all`, which also searches local branches).
- **Feature pipeline guards were undersized and failures silent.** CP measurement failures (OOM included)
  became NaN columns in a "successful" run -- they now fail it. Host-RAM peaks are 17-33 B/voxel (GPU) and
  37-110 (CPU), not the assumed 6-8. An int32 cast in the CP relabel wrapped ids >= 2^31 negative.
- **pandas' CSV float parser is not round-trip exact before 3.1** (1.8M of 10M doubles came back 1 ulp
  off; 3.1 parses the shortest-repr text `to_csv` writes back to the exact float64 and deprecates
  `float_precision`; rounded or custom-formatted text still cannot). A float32 column comes back as
  float64, and an arbitrary float32 value is not the float64 its decimal text parses to (300 of 300
  in the classification fixture; only values with a short exact decimal, such as 1.0, survive). An
  "exact" refactor of a CSV-intermediate path must reproduce that, or switch to Parquet deliberately.
- **`gh pr merge --delete-branch` from a checkout ON the PR branch** switches it to main, pulls and deletes
  the local branch. Merge via `gh api -X PUT repos/<o>/<r>/pulls/<n>/merge -f merge_method=squash -f sha=<head>`.
- **A dependency-sync bot push runs no Tests.** It raised CI streamlit 1.64 -> 1.65 and the next PR merge
  was the first run to see it (7 UI tests: an icon expander reports as "expander", not "status"; #798).
- **Check an output's build date before calling something a bug on main.** A "dangling parent_id" in a
  2026-09-11 (2.34) `tracking_data.json` was already fixed by #764 (`lineage_refs_pruned`) and #780
  (`truncated_lineage`). Read the output's manifest or date first.

### Napari Layer Loading (Visualization) — Lazy Dask, not eager (CRITICAL - OOM)
This only surfaces by launching napari on a real (large/multi-overlay) dataset; unit tests use tiny arrays and won't catch the OOM. **File**: `bfs2/visualization/widgets.py`.
- **Load additional layers lazily, like the primary path.** The primary image/mask layers stream via `create_lazy_stack` (Dask — one timepoint read on demand), but the *additional-layer* loaders `_load_additional_tif_image` / `_load_additional_tif_mask` originally read every timepoint eagerly with `tifffile.imread` + `np.stack`. A plugin emitting several overlay kinds (spheroid_fluidization: streamlines/flow_arrows/vorticity) then loaded *all* kinds' full time-series into RAM at once → napari hung on launch and ate all system memory. Always use `create_lazy_stack([str(f) for f in files])` for additional TIF layers too (PR #415).
- **Pass `cache=True` to `add_image`/`add_labels` for Dask arrays.** Required for correct 3D-mode support and to avoid re-reading chunks on every slice — the primary path's `add_*_layer` in `napari_viewer.py` already does this; the additional-layer calls must match (PR #417).
- **Never materialize a lazy stack to compute stats/contrast.** Percentiles over `stack[stack>0]`, or an `np.asarray(stack)` fallback, load ALL timepoints and reintroduce the OOM. Sample one timepoint (`stack[stack.shape[0]//2]`, fall back to `stack[0]` — never the whole stack). **File**: `_add_overlay_image_layer` (PR #417).

### `[tool.uv]` does not follow the bundled installer (CRITICAL — GPL leak)
`pyproject.toml`'s `[tool.uv] override-dependencies` is what keeps GPL-3.0 PyQt6 out of the tree (nellie declares `napari[all]` → `napari[pyqt]` → PyQt6). uv only reads that table when a `pyproject.toml` is in the resolve's working directory — true for `uv pip compile` in the repo (locked requirements) and for `uv pip install -e .` in install.sh/install.ps1, and **false for `install/bfs2_installer.py`**, which installs BFS2 from a bundled wheel `--no-deps` and then resolves an explicit requirement list in the *install* directory. So PR #586 cleaned every locked artifact and the 2.29.5 Windows installer still pulled `pyqt6`/`pyqt6-qt6`/`pyqt6-sip` next to PySide6 — both bindings, ~100 MB of GPL.
- **Nothing caught it.** `test_installers_do_not_fetch_gpl_wheels` greps installer *source text* for the literal `pyqt6`; a transitive pull has no literal to find. The tell in a real install log is `Downloading pyqt6-qt6` plus unrequested `napari[all]` siblings (`napari-console`, `qtconsole`).
- **Fix pattern:** the installer writes an overrides file and passes `uv pip install --overrides <file>`; the body is injected at build time from pyproject by `build_installer.py` (`BFS2_OVERRIDE_DEPS` / `__OVERRIDE_DEPS__`), same mechanism as `BFS2_BASE_DEPS`, so it cannot drift. On cp314t it emits the always-false-marker form (`napari ; python_version < "0"`) instead — forcing `napari[pyside6]` there is unsatisfiable.
- **Verify resolves against real uv, never by reading the spec**: `uv pip compile in.txt [--overrides ov.txt] --python-version 3.13 --python-platform x86_64-pc-windows-msvc` and count `^pyqt6` lines (3 without the override, 0 with).
- **General rule:** any new `uv pip install` that resolves outside the repo root needs `--overrides` passed explicitly. Adding a dep whose transitive tree includes `napari[all]` re-opens this.

### Docker Image Builds (CRITICAL)
These bugs only surface by running the built image (not unit tests). Test with `podman run … bfs batch …` on a GPU before publishing.
- **Never delete `testing/` dirs in the site-packages cleanup.** `testing` is a public, runtime-imported submodule in several packages — `xarray/__init__.py` does `from xarray import … testing`, and numpy/cupy expose `.testing` — so removing it breaks `import xarray` (hence ALL preprocessing) with a misleading "partially initialized module / circular import" error. The cleanup `find` must match only `tests`/`test`, NOT `testing`. The old per-package `-not -path` exclude list (torch, numpy, then cupy) was whack-a-mole and still missed xarray. **File**: `Dockerfile` (the `find "$VENV/lib" -type d` cleanup step).
- **torch must install from the PyTorch wheel index the lockfile uses, not PyPI default.** `uv pip install -e ".[headless,…]"` with no PyTorch index resolves to PyPI's default wheel, which is a *different* CUDA build from the Windows installers + `install/requirements/requirements.txt`. The index tracks the lockfile and moves with torch: it was cu132 at torch 2.12 and is **cu134 at torch 2.15.0** (v2.40.0). Read the current one from the `--extra-index-url` line in `requirements.txt`'s header rather than from this note, and pass it with `--index-strategy unsafe-best-match` (the flags the lockfile was compiled with). Verify in the image: `podman run --rm --entrypoint python <image> -c "import torch; print(torch.__version__)"` → must end with the lockfile's suffix (v2.40.0: `+cu134`). The image's entrypoint is `bfs`, so a bare `python -c` is parsed as a `bfs` argument. **File**: `Dockerfile` (main `.venv` install).
- **Local GPU smoke test on this WSL box: the CDI spec points at a stale Windows driver folder.** `--device nvidia.com/gpu=all` fails with `crun: cannot stat /usr/lib/wsl/drivers/…/libcuda.so.1.1`. Use `--device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro -e LD_LIBRARY_PATH=/usr/lib/wsl/lib` instead, and run a matmul **and** a `bmm` (the cuBLAS paths that broke on Blackwell). Beaker images are immutable and named per build (`derekt/bfs2-gpu-v2-40-0` exists, source `bfs2-gpu:2.40.0`): a job only picks up a new image if its spec says `image: {beaker: <name>}` or pulls a registry tag; re-running an old spec keeps the old image.

### Napari Annotator — debugging fixes that ship by copy-into-venv (CRITICAL)
These fixes are tested by copying files into an installed `.venv`
(`...\BFS\.venv\Lib\site-packages\bfs2`), so **a pasted log may come from a build without the fix** —
and a missing new debug line is indistinguishable from "the guard ran and didn't fire". PR #651 burned
three round trips on theories the log could never have confirmed.
- **Print a build marker.** `ANNOTATION_WIDGET_BUILD` is logged right after `Created annotation interface
  with N classes`. Check it in the next log before diagnosing anything; if it's absent, the old file is loaded.
- **Reproduce instead of reading logs.** Qt/magicgui/napari all import locally under
  `QT_QPA_PLATFORM=offscreen`. Five lines disproved "the table repopulate emits the phantom selection":
  a magicgui `Table.value` assignment emits a selection event with **zero** rows, while the log showed one.
- **Scene load fires `selected_label` on EVERY Labels layer.** The secondary (nuclei) layer reports its
  default `1`, which is unannotated, so the canvas→table handler reads it as "user clicked an unannotated
  cell" and clears the table selection *and* resets the colormap. Guard those `clearSelection()` calls with
  `_row_selection_is_protected(state)`, which checks `_pending_row_selection` — armed at scene-switch
  request time. `_protected_row` alone is armed too late (after `_select_summary_row`), which is why the
  bug was intermittent.
- **Assert Z more than once.** The load path resets the camera and dims *after* the first navigation, so a
  single `set_current_step` is silently reverted. The retry chain re-asserts until a genuine user selection
  clears the protection, and reads `viewer.dims.current_step` back so a reverted write logs
  `Z navigation did not stick` instead of looking like it never happened.
- **The annotations file decides which classes exist.** The template is chosen in a different tab; letting
  `--template_file`/`--classes` replace the class list puts every saved label outside it, and annotated
  cells render default grey with nothing in the log. `extend_template_with_annotation_classes` lets a
  template only ADD. **File**: `bfs2/scripts/launch_annotator.py`.

### Near-Twin Classes — trace the object, not the name (CRITICAL)
BFS2 has several near-twin classes: `annotations.AnnotationManager` vs `annotation_manager.CellAnnotationManager`,
`classifier.LabelClassifier` vs `classifier_trainer.ClassifierTrainer`. Grepping for a name finds the one you
already had in mind, so code lands on the wrong twin and **silently does nothing** — and the tests pass, because
they were written against the same wrong class. Hit twice in one PR (#651):
- CSV import written against `CellAnnotationManager` while the annotation widget holds `AnnotationManager`.
- `batch_normalized` added to `LabelClassifier` while `BatchClassifier` holds a `ClassifierTrainer`, so
  `getattr(self.trainer, "batch_normalized", False)` read False forever and the correction never ran.
- **Assert the consumer sees it, before writing tests**:
  `python -c "from x import Consumer; print(getattr(Consumer().thing, 'attr', '<<MISSING>>'))"`.
  If the consumer can't see it the wiring is wrong regardless of what the tests say.
- **Round-trip persistence too.** `CellAnnotationManager.load` rebuilt its key without `dataset_id` and collapsed
  two plates into one annotation — no in-memory test caught it, because each project had its own file.
- **A model bundle must satisfy its loader.** Prediction goes `BatchClassifier.from_model_file` →
  `ClassifierTrainer.load`, which needs `model_type`, `model_params`, `feature_names`. A hand-rolled
  `joblib.dump({model, feature_columns})` loads as nothing usable. Save via `trainer.save()`.

### Qt Table Setup — a `try/except` around widget config hides a dead setup block (CRITICAL)
Never `native.setModel(...)` on a magicgui `Table`. Its native widget is a **QTableWidget**, whose
`setModel()` is a private method that **raises** (`TypeError: QTableWidget.setModel() is a private
method`) — so a `QSortFilterProxyModel` cannot be installed there. Sort the dataframe instead and
rebuild the table, like the annotation summary table does.
- **The damage is everything *after* the raise.** The View Predictions setup block wrapped the whole
  configuration in one `try/except` logging at DEBUG, with `setModel` on line 4 of 8. The
  `setSelectionMode(ExtendedSelection)` / `setSelectionBehavior(SelectRows)` /
  `_apply_selected_row_highlight()` lines below it never ran, so the table sat at Qt's defaults:
  single-**cell** selection (looks like "I can only select one row"), no selected-row highlight, and
  a corner select-all with no rows to select. Three separate-looking UI bugs, one skipped line.
- **Order the calls by consequence** inside any best-effort config block: selection/behaviour first,
  cosmetics last. And prefer a testable helper (`configure_predictions_table`) over an inline block
  — a unit test can then assert `selectionMode()`/`selectionBehavior()`/the delegate, which is the
  only way this class of failure is visible without launching napari.
- **Do not blame the handler.** Two earlier "fixes" went into the selection handler, which was
  correct all along. Verify the widget's *runtime state* (`native.selectionMode()`) before editing
  logic. `QAbstractItemView.ExtendedSelection` unscoped is **not** the culprit — it resolves fine on
  both PyQt6 and PySide6 (class-level access); scoped form is still preferred for the enum guard test.

### Param Deregistration — a flat grep proves nothing dead (audit false positives)
Two keys nearly deleted in one PR (#690 prep) that a word-boundary grep called dead:
- **Dynamic f-string writers**: `lf_nuclei_ckpt_path`/`lf_cell_ckpt_path` are written via `set_param(f"lf_{model}_ckpt_path", ...)` — grep the *suffix* for f-string construction before removing any row. A registry description saying "for provenance" means write-only **by design**: the CSV row IS the output.
- **sm-widget binding**: `preview_z` had no `get_param` read, but `sm.number_input("Z Slice", "preview_z", ...)` both initializes FROM and persists TO params (`initialize_key` → `get_param`; `csv_name = param_name or key`). Grep `sm.` calls for the bare key too.
- Also verify a "read but unregistered" key isn't gated behind an sm widget on a *different page* than the one audited — the plan's evidence for `preview_z` only covered load_data.py; visualize.py had the live binding.

### Opt-in-by-Emptiness Params — empty at EVERY layer, pinned together (CP force-enable)
`batch_processor` auto-enables CellProfiler when `shape_basic`/`shape_advanced`/`percentiles` are non-empty (`needs_cp_sizeshape = bool(...)`), so `feat_cp_enabled=False` is only real if those default EMPTY everywhere. Fixing the registry (#686) was NOT enough — three more layers independently re-injected the old non-empty strings until #697: the `FeatureRequest` dataclass defaults, `params_adapter`'s CSV-read defaults (it substitutes its own default for a blank cell), and `api.py`'s `getattr(request, ..., fallback)` fallbacks. When emptiness gates behavior, align registry + dataclass + adapter + api fallbacks and pin them in one test (`test_registry_and_request_cp_optin_defaults_agree`) — a single-layer fix silently leaves every other entry point force-enabling.

### A parity test scoped to PART of a family passes while the rest of it drifts (CRITICAL)
`params_to_tracking_request` is what `bfs batch` builds its request from; the GUI track page instead
spreads `tracking_tuning_params_from_csv`. Two builders for one CSV, pinned by
`test_both_request_builders_agree_on_every_corrective_gate` — which compared **7 attributes**. The
mapper carried 30. The other 23 were never compared, and **12 of them were mapped by the GUI and by
the REST API but by neither the CLI nor the adapter**: the whole mitosis family
(`track_mitosis_cost_threshold`, `track_daughter_*`, `track_min_track_length_for_mitosis`, …), the
whole continuation family (`track_merge_continuations`, `track_continuation_*`) and
`track_min_volume_um3`. A registered, documented `track_merge_continuations=TRUE` therefore worked in
the GUI and did **nothing** under `bfs batch`, with nothing in the log to say so — the exact
headless/GUI parity break the shared mapper exists to prevent. Green CI, 11 passing tests in that
very file.
- **Pin the WHOLE family, derived from the mapper**, never a hand-listed subset: iterate
  `_TRACKING_TUNING_PARAMS` and assert every attribute agrees. A hand-written list silently stops
  covering each param added after it.
- **A parity fixture needs a non-default value for every key, and a test that says so.** Where both
  builders ignore the CSV they both return the dataclass default and agree — the assertion passes
  vacuously. `test_the_tuning_fixture_covers_every_param_with_a_non_default_value` fails if a fixture
  cell equals the default or a key is missing.
- **Build the fixture explicitly; do not compute "a different value" from the default.** The first
  probe did `{True: "TRUE", False: "TRUE"}.get(default)` to flip bools, and `hash(0.0) == hash(False)`,
  so the float `min_volume_um3` default of `0.0` matched the `False` key and got `"TRUE"` — unparseable
  on both sides, both fell back to `0.0`, and the gap read as 11 params instead of 12.
- **`_get_param` coerces to the DEFAULT's type, so an int default rejects `"3.0"`** — `int("3.0")`
  raises and the `except` silently returns the default. A spreadsheet writes integers as floats, so
  pass a float default and wrap: `int(float(_get_param(params, key, 2.0)))`. Mirrors the shared
  mapper's `int(float(...))`.
- Note `isinstance(default, bool)` must be tested **before** `isinstance(default, int)` in any such
  helper — `bool` subclasses `int`, so the int branch would swallow every flag.

### Codecov Patch Gate vs CI-Absent Deps — extract the loop, don't pragma
CI installs no imageio/cellpose/cupy, so a function that early-returns without them has an *uncovered body* — and any line you MODIFY inside it becomes an uncovered patch line even though the function was never covered (PR #693, `export_track_overlay`). Moving an import into a branch (`from cellpose import transforms`) also turns the import into a patch line. Fix pattern: extract the loop into a helper testable without the dep (`_build_track_overlay_frames`) and cover import/call lines by faking the module in `sys.modules` via monkeypatch. Check `install/requirements/requirements-ci.txt` for the dep BEFORE writing an e2e test that would skip in CI.

### Superseded-Head CI "Failures" Are Usually Cancellations
Pushing to an open PR cancels the in-flight Tests run via the concurrency group; its "All Checks Passed" rollup then completes with conclusion **failure** on the OLD head and arrives as a CI-failure event (hit on #688, #697). Before diagnosing: compare the event's `head_sha` with the PR's current head, and check the workflow run — `conclusion: "cancelled"` = supersede, not a red build. The authoritative run is the one on the current head.

### A stage run from the Pipeline page must read the SAVED params, not session_state (CRITICAL)
Every `run_*_action` re-collects its page's widgets and saves them (`batch_update_params(..., save=True)`)
before building its request, and `_collect_from_session` prefers `st.session_state[key]` over the params
dict for string values — correct on the owning page, wrong everywhere else. The Pipeline page renders none
of those widgets, so it collected a **stale mirror** left by `sync_widget_state_from_params` and wrote it
into both the params dict and the CSV. A Cellpose weights path picked on the Segment tab therefore ran
fine from Segment, then came back as the *previous workstation's* path on the next pipeline run — with the
CSV row reverted underneath it, which is why "I saved it and it didn't stick" looked like a save bug.
- **Wrap every cross-page `run_*_action` call in `widgets_offscreen()`** (`bfs2/ui/streamlit_app/widget_collectors.py`).
  Inside it the collectors and `get_widget_param()` read the params dict; on the owning page nothing changes.
  It logs the keys whose mirror disagreed, so the next occurrence names itself instead of running silently.
- **Never write `st.session_state.get(key, get_param(params, key, default))` in an action** — that idiom is
  the bug in miniature. Use `get_widget_param(params, key, default)`.
- **A widget-mirrored param that isn't in `DEFAULT_PARAMS` is deleted on every GUI save** —
  `save_params_csv_simple` writes only registered rows. `cellpose_model_dir`/`cellpose_variant` were read by
  the Segment page and unregistered, so any project pointing at a models tree outside the default folder lost
  that row the first time anything saved. Registering is not paperwork; it is what lets a project CSV carry it.
- **One params file**: `set_param`/`batch_update_params` write `get_cached_params_csv_path()`, so
  `reload_params_from_csv` and `save_params_csv_simple` must read/write that same path — the project-root
  path is a *different file* once a CSV has been imported or debug-auto-loaded.
- Nothing here shows up in CI: no test rendered two pages in one session, and the run only misbehaves after
  you navigate. The tell in a real log is `_assert_loaded_model_matches` firing — "Requested nuclei model X
  but Cellpose loaded cpsam_v2" — because the stale path does not exist on this machine.
- **Anything else the pipeline must tell a stage travels the same way** — as run-scoped context in
  `bfs2/ui/streamlit_app/stage_context.py`, never as a key in the dict passed to the action.
  `run_full_pipeline` had been writing `stage_params["pipeline_force_rerun"] = True` since the beginning and
  **every action throws that dict away** (`params = get_params()` / `reload_params_from_csv()`), so "Force
  Rerun All" only ever cleared the stage markers: skip-if-exists still skipped, and a rerun after a failed
  run silently reused the old outputs. It now sets a ContextVar the actions consult via
  `apply_force_rerun(params)`, which returns a copy with all seven skip flags off — a copy, because writing
  them into the params dict would persist the override to the CSV and change the user's saved checkboxes.
  `post_overwrite` is deliberately NOT in that set: overwriting a published OME-Zarr is destructive in a way
  that recomputing a mask is not.

### A GUI page that builds its own request drifts from the adapter — and a "does the name appear" test certifies the drift (CRITICAL)
The Streamlit track page builds `TrackingRequest(...)` **inline** from ~40 explicit kwargs plus
`**tracking_tuning_params_from_csv(params)`. The four corrective gates (`bead_filter`,
`fragment_rejoin`, `merge_split`, `fragment_correction`) and every bead/fiducial threshold were mapped
in `params_to_tracking_request` (the `bfs batch` path) and in **neither** half of the GUI path — so
every corrective checkbox on that page was silently discarded and a GUI run had all four gates OFF
while the identical CSV run headless had them ON. `TrackingRequest` had already written the warning
("a field missing here is silently unreachable from both the CLI and the GUI"); nothing enforced it.
- **Assert the binding, not the mention.** The test meant to guard this checked that each gate string
  appeared *somewhere in the page source* — satisfied by the widget keys, a comment, or a help string —
  so it passed for the entire period the gates were being thrown away. Parse the module with `ast` and
  require the key to be `args[1]` of a real `sm.checkbox` call; for the request, read the
  `TrackingRequest(` call to its balanced closing paren and require each field to be supplied, either
  explicitly or by a mapper the call spreads. A grep-shaped assertion cannot tell a control from a string.
- **A new `TrackingRequest` field belongs in the shared mapper (`_TRACKING_TUNING_PARAMS`), not in one
  call site's kwargs.** There are six construction sites and only the adapter is complete. Before adding
  a key: verify it is registered in `DEFAULT_PARAMS` (GUI Save serializes only registered rows, so an
  unregistered key is deleted on every save) and that its default equals the dataclass default.
- **`sm.text_input(label, key, *, default=...)` and `st.text_input(label, value, ...)` are not
  interchangeable.** The bead intensity folder shipped calling `st.` with the `sm.` convention: the param
  key landed in `value` and `default=` raised `TypeError`, so ticking the bead-filter checkbox took the
  whole page down. Every widget goes through `sm.`; a test asserts `st.text_input(` never appears in
  `pages/track.py`.

### A stage loop inside the Streamlit script run dies on every page reload (CRITICAL)
Streamlit stops the running script the moment the browser websocket closes:
`WebsocketSessionManager.disconnect_session` calls `request_script_stop()` **immediately**, and
`server.disconnectedSessionTTL` only decides how long the session *state* is kept for a reconnect.
PR #635 set the TTL to 24h and wrote comments claiming that keeps runs alive — it never did. A
465-position segmentation (build 2.32.0, Sept 2026) stalled four times, each a few minutes after a
`SYNC COMPLETE` page load, always on the first `st.progress`/`st.caption` after the in-flight scene
finished, with no log line: `StopException` derives from `BaseException`.
- **Reproduce, don't reason:** a 120-step loop under `--server.disconnectedSessionTTL 86400` is
  killed within one second of an F5 or a tab close; a *second* tab leaves it running (so "I only
  opened it in another tab" is consistent with no stall). Headless Playwright + a file log is enough.
- **Fix pattern:** the loop runs on a daemon thread owned by `bfs2/ui/streamlit_app/background_jobs.py`
  and makes **no `st.*` calls**; it reports through a `JobState` the page polls (`wait_for_job` in the
  run that started it, an `st.fragment(run_every=2)` panel after a reload). Session-state side effects
  (`set_param`, `add_completed_stage`) are applied by whichever script run first sees the job finished,
  exactly once (`acknowledged`). `stage_jobs.py` is the page-side half (`start_or_attach`, `render_job_panel`);
  segment, preprocessing, features, track (incl. auto-tuning), classification (training + batch prediction),
  plugins and postprocessing (conversion, network copy, manifests, and **Run All as ONE job** via `StepPlan`)
  all use it. A new long-running action goes through `start_or_attach` with an `on_complete` hook for its
  session-state writes — never `st.*` inside the worker. The Pipeline page's stage *sequencing* still runs in
  the script run, but a teardown mid-stage now files the run as `detached` in `.bfs_history.json` and remembers
  it (`PendingPipelineRun`); the Run tab re-attaches to the stage's job and resumes the remaining stages when it
  finishes (`render_pending_run`). Its classify/plugins/postprocess CLI fallback runs as one job
  (`_run_fallback_stage`, key `pipeline_<stage>`). Still in the script run by design: the visualize exports
  (seconds, and ~15 tests pin `run_export` as synchronous).
- **A reload lands on Home, and a job's panel only renders on its own page.** The sidebar lists every running or
  not-yet-shown job for the project with an "Open <page>" button (`stage_jobs.render_sidebar_jobs`; new job stages
  must be added to `JOB_PAGES`, a test enforces it). Keep buttons that call `st.rerun()` OUT of a `run_every`
  fragment: an app rerun requested from inside one left every timed fragment on the next page frozen (seen live).
  Text that must track a running job (counts, elapsed) goes inside the fragment, not above it — drawn once outside,
  it read `1/25 done` for a whole 40-minute run.
- **Fallback:** catch `SCRIPT_CONTROL_EXCEPTIONS` (`bfs2/ui/streamlit_app/script_control.py`) around
  any `st.*` polling loop, log where the job was, re-raise. Never `except Exception` for this.
- **Read the JSONL across files, by timestamp.** `configure_logging` opens a new file whenever a rerun
  arrives with a different `log_dir` (a fresh session before its project root is restored, or a second
  project open in another tab), and the *running* job's lines follow the handler into the new file. A
  log that "ends mid-Cellpose" usually continues in the next file — or in the other project's `logs/`.

### Streamlit Widget State (CRITICAL)
- **Always validate session state against current options** before creating selectbox/multiselect widgets
- Stale session state (e.g., channel index 4 from a 5-channel file) causes `InvalidOptionValue` crash when options change
- Guard pattern: `if key not in st.session_state or st.session_state[key] not in options:`
- **Never use `st.multiselect` with `max_selections=1`** — use `st.selectbox` instead. Multiselect produces an ambiguous empty-list `[]` state that doesn't survive `sync_widget_state_from_params` resets, causing widgets to silently revert to stale CSV values
- When adding new widgets with `key=`, ensure the pre-seed logic handles BOTH missing keys AND out-of-range values
- The `sync_widget_state_from_params` function deletes all `*_sel` keys periodically — widget code must be resilient to this

### A folder of TIFFs whose filenames no preset matches becomes ONE timepoint, silently (CRITICAL)
`scan_tiff_folder` keeps files that the regex does not match when `kind == "single_scene"` (t/c/z all
`None`), and `_summarize_scene` then reports `n_timepoints = len(t_vals) or 1`. A 200-file externally
stitched lattice export (`stitched_TP100_stitched.ome.tif`) matched **none** of the four shipped
presets, so BFS read it as a single frame — no error, no warning, and segmentation/tracking/exports
all inherited it. The project CSV looked fine; `tiff_filename_regex` held the `named_groups_STC`
preset, which is what a fresh project gets.
- **`TiffFolderLayout.regex` now defaults to `AUTO_REGEX` ("auto")**, resolved by
  `infer_timepoint_regex(names)` against the filenames actually present, falling back to the old
  preset when it declines. `_reject_collapsed_timelapse` raises when >1 file resolves no T/C/Z and the
  files carry no time axis, and the message includes the inferred pattern.
- **Inference must refuse a digit run the filename labels as another axis.** The first version read
  `T001_C0_Z00.tif` … (only the Z run varies) as a 3-timepoint series — it turned one z-stack into a
  timelapse and broke a passing test. `_NON_TIME_HINTS` guards this; a *positive* `t`/`tp`/`time` hint
  only disambiguates when several runs vary.
- **Verify against the real folder, not a fixture.** `tiff_folder_to_image_metadata` on the network
  path is a filename listing plus one header read (~7 s for 200 files); the collapse is invisible in
  any test that writes files matching the default preset.

### `anisotropy_ratio` is DERIVED — writing it "only when blank" freezes the first wrong value
Load Data wrote `anisotropy_ratio` only when the param was empty, at three sites with three different
rules. A real project carried `3.0769230769230766` (= 0.5 / 0.16, the old packaged defaults) long
after its voxels were corrected to an isotropic 0.145, so Cellpose was handed a threefold anisotropy
for a cubic voxel. `voxel_param_updates()` in `pages/load_data.py` is now the single rule: voxels fill
in only when blank (an override must survive), the ratio is **recomputed every time** from the
resolved voxels and **cleared** when they are unknown. Deliberate overrides live in
`seg_anisotropy_override` / `seg_anisotropy_override_value`.
- The packaged `bfs2/config/processing_parameters.csv` still shipped `voxel_xy_um,0.16` /
  `voxel_z_um,0.5` while `_default_params.py` was already blank. `_default_param_rows()` lets the
  registry win, so a *fresh* project was fine — but any project seeded from the packaged file or an
  older build carried them. Blank both when you blank the registry.
- **A widget that displays a detected value and does not persist it is worse than no widget.**
  `render_tiff_folder_setup` showed "Voxel autodetected from ome_xml — 0.1450" and wrote nothing
  unless the user *edited* the box, so every stage kept reading the stale CSV. It now always persists.
- **`get_param(params, key, None)` returns `""` for a registered-but-blank row, not `None`.**
  `float(voxel_z_raw) if voxel_z_raw is not None else 1.0` therefore raises on a blank row and
  silently yields 1.0 only for a *missing* one. Treat blank / absent / unparseable as one case.

### A "sensible default" for a measured quantity is indistinguishable from a measurement
`interval_min_from_metadata` returned `1.0` when a file carried no interval. That is a legal value —
a genuine one-minute acquisition — so nothing downstream could tell a measured cadence from a
fabricated one, and every rate, velocity and "Time (min)" axis inherited it. It returns `None` now and
the widget renders empty. The old test file asserted the 1.0 fallback in four tests: **a test that
pins a silent default is pinning the defect**, and rewriting it is part of the fix.

### CZI metadata — two parser bugs that only a real file exposes
Both fed `omero.channels[]` provenance and were found by running `parse_czi_xml_metadata` on an actual
lattice file, not by reading the code.
- **`Information/Image/Channel/ExposureTime` is NANOseconds.** The `/1000` (commented "microseconds")
  turned 10000000 into 10 s. ZEN's UI shows 10 ms, the `CameraFrameSetup` blocks in the same file
  record 12.43 / 19.555 on a 1–600000 ms range, and 951 planes x 2 channels at 10 s is 5.3 hours
  against a *measured* 309 s cadence. Divide by 1e6.
- **`_parse_objective` took the first `<Objective>`.** A lattice file declares the illumination
  objective (13.3x NA 0.44) before the detection objective (44.83x NA 1.0), plus an empty
  `<Objective Id="Objective:2" />` placeholder. `select_detection_objective` follows
  `Information/Image/ObjectiveSettings/ObjectiveRef` — **scoped narrowly on purpose**, because each
  channel also carries `SPIMIlluminationSettings/IlluminationObjectiveSettings/ObjectiveRef` naming
  the illumination optics, which a `.//ObjectiveRef` search finds first.

### Timing lives in the RAW per-timepoint CZIs, not the concatenated one
A concatenated lattice CZI can carry no usable timing at all: `TimeSeriesSetup IsActivated="false"`,
`Interval/TimeSpan = 0` (ZEN "as fast as possible"), a `CZTIMS` attachment holding **one** stamp, and
no `METADATA/Tags/AcquisitionTime` in any subblock — `bfs profile-timing` reports nothing for it. The
raw `volumestack_position01_TP<t><tile>_*.czi` files each carry
`Information/Image/AcquisitionDateAndTime`; 200 header reads (via `czi_timing.read_file_metadata_xml`,
no subblock directory) reconstruct the real cadence in 0.5 s. On the 2026-06-26 dataset the run was
configured for 300 s and held **309.487 s ± 7.13 s** across all 199 intervals — the nominal value
would have been 3.2% wrong everywhere. Never take the configured interval when the measured one exists.

### napari's builtin reader ignores OME `PhysicalSize` — correct metadata still shows scale 1
`read_data_with_plugins([p])` on an `.ome.tif` returns `(data,)` — a **one-element** tuple with no
metadata dict — so napari defaults every axis to scale 1. The only reader registered for `.ome.tif` in
the standard env is `napari.get_reader`; `bioio` being installed does not register a napari plugin,
and `napari-ome-zarr` only handles zarr. So "napari shows 1 for xyz" is **not** evidence that the
embedded voxel size is missing — check with `read_tiff_voxel_sizes()` before touching the file. Route
users to BFS's own viewer (it sets `scale` from the voxel params), to OME-Zarr, or to setting scale by
hand.
- The viewer has its own hardcoded `voxel_size=(0.50, 0.16, 0.16)` in `ViewerState.__init__` and
  `napari_viewer.py`; it is only reached when a caller omits the argument, but it is the same silent-
  default class.

### Patching a huge OME-TIFF: `TiffTag.overwrite` appends, it does not rewrite
`tifffile.TiffTag.overwrite(value)` writes a longer packed value at the end of the file and repoints
the tag, so replacing the OME-XML of a 3.8 GB timepoint costs **~3.6 KB** and leaves pixel data
byte-identical (verified page-by-page against the source). `scripts/embed_czi_metadata_in_tiffs.py`
does this for a whole folder; it is dry-run by default and `--out-dir` patches a copy.
- **A TIFF ASCII tag is 7-bit.** Emit the XML with `.encode("ascii", "xmlcharrefreplace")` so
  `PhysicalSizeXUnit="µm"` becomes `&#181;m` and still parses back to µm.
- **Never overwrite an existing backup file.** A second `--apply` over an already-patched folder would
  replace the original stitcher XML with the script's own output and destroy the only copy.
- Externally stitched lattice TIFFs are **already zstd** (`compression=50000`, ~2.0x). Re-encoding at
  level 6–12 buys 8–10%; measure before offering "add compression".

### Supported-format lists — curate them, and mind the multi-suffix trap
**File**: `bfs2/io/formats.py` is the single source of truth for input extensions. Don't reintroduce per-module extension tuples.
- **Never derive the scanner allowlist from `bioio.plugins.get_plugins()`.** `bioio-bioformats` declares **162** extensions including `.csv`, `.txt`, `.xml`, `.cfg`, `.dat`, `.png`, `.avi`. A dynamic list makes a `bfs2[bioformats]` install treat BFS2's own `processing_parameters.csv`, `manifest.json` and `.parquet` feature tables as image inputs. `NEVER_IMAGE_EXTENSIONS` encodes this and is checked *before* the allowlist; a test asserts the two sets stay disjoint. `get_plugins()` is for `bfs formats` output only.
- **`.ome.tif` ends with `.tif` — set-difference is the wrong tool.** Deriving "non-TIFF raw formats" as `SUPPORTED_EXTENSIONS - {".tif", ".tiff"}` leaves `.ome.tif`/`.ome.tiff` in the result, because neither string is literally in that set. `_directory_is_tiff_folder` tests that list first, so a folder of OME-TIFFs silently stopped being a TIFF folder. Exclude the family with `not ext.endswith((".tif", ".tiff"))`, and order any endswith-matched tuple longest-suffix-first. Caught only by diffing behaviour against the parent commit — unit tests covered `.tif` and `.nd2`, not `.ome.tif`.
- **A new reader plugin touches five places**, not one: `pyproject.toml`, the *hardcoded* plugin-name lines in `scripts/sync_deps.py`'s conda templates (a pyproject-only edit never reaches the YAMLs), the hand-curated `install/requirements/requirements-ci.txt`, `PLUGIN_EXTENSIONS`, and the docs. `sync_deps.py --check --skip-locks` catches only the second.
- **Check the licence of a reader's TRANSITIVE deps, not just its own.** A plugin's own metadata is not the answer. `bioio-lif` is MIT but requires **`readlif`, which is GPLv3** — shipping it by default put GPL code in a BSD-3 install, and the PyPI page for `bioio-lif` says nothing about it. Caught in review on PR #657, not by any test. Walk the whole chain: `curl -s https://pypi.org/pypi/<dep>/json | jq -r '.info.license'` for each entry in `requires_dist`. Copyleft anywhere in the chain ⇒ opt-in extra, excluded from `all`, both the plugin **and** the offending transitive dep added to `GPL_FORBIDDEN_IN_INSTALLERS`, kept out of every generated env. Current opt-in-for-licensing extras: `czi` (aicspylibczi), `lif` (readlif), `bioformats` (bffile + Bio-Formats jars). `bioio-dv` is clean all the way down (mrc, resource-backed-dask-array are BSD-3) and ships by default.
- **A stale `numpy<2` cap is not necessarily a real incompatibility.** `bioio-sldy` 1.4.1 caps `numpy<2`, but its whole numpy surface is `np.ndarray/dtype/uint16/array/load` and upstream already fixed it on main (PR #47, unreleased). Pin the git SHA in an opt-in extra rather than adding a blanket `numpy` entry to `[tool.uv] override-dependencies` — a global override silences *every* package's numpy constraint across the torch/cupy stack. Verify by installing and importing, not by reading the spec.
- **A registry-derived glob list multiplies discovery cost.** `omezarr_converter` globs once per pattern, and once per pattern *per subdirectory* for position discovery. Expanding its default from 4 patterns to every registered extension made that ~9x on network mounts. Scope discovery defaults to what a **default install can actually read** (`_DEFAULT_INSTALL_EXTENSIONS`), not to every extension the registry knows.
- **Tests that build paths must not assume `/`.** `iter_supported_files` uses `os.path.join`, so `p.rsplit("/", 1)[-1]` returns the whole path on Windows and the assertion fails there while passing on Linux. Use `Path(p).name`. Test (Linux) green + Test (Windows) red on a path-handling change is this bug until proven otherwise.
- Unresolvable against current pins, don't retry: `bioio-sldy` released (numpy<2), `bioio-ome-tiled-tiff` (`tifffile<2022.4.22` vs our `>=2026.2`).

### nvCOMP rejects any buffer >= 2 GiB — and CI can never see it (CRITICAL)
CI installs no nvcomp and has no GPU, so this ships green and only appears in a real run's log
as a *warning*: output stays correct, it just silently runs on the CPU.
- **The limit is on the total input, not the chunk size.** `configure_compression` fails at
  exactly 2^31 bytes (2^31-1 encodes fine) for every `uncomp_chunk_size` from 64 KiB to 4 MiB.
  Verified on `nvidia-nvcomp-cu13==5.3.0.16`. **Bumping nvcomp does not help** — 5.3.0.16 is
  the current release. `NVCOMP_MAX_INPUT_BYTES` + `_split_for_nvcomp` in `bfs2/postprocessing/
  nvcomp_codec.py` split oversized buffers and concatenate the zstd frames.
- **The OME-Zarr compressed fast path guarantees oversized buffers on tall stacks.** It forces
  chunks to the full spatial extent, one chunk per volume, so 305x2048x2048 uint16 = 2440 MiB
  (2.56 GB) — every chunk over the limit. The warning's sizes are MiB despite saying MB, so
  `2 bufs, 4880 MB` is 2 x 2440 MiB.
- **The error type differs by platform, and `except RuntimeError` is not enough.** Linux raises
  `RuntimeError: Could not determine the maximum compressed chunk size. : code=18`; Windows
  raises a pybind11 **TypeError** (`Unable to cast Python instance of type <class 'int'> to C++
  type '?'`). The narrow clause let the TypeError escape the batch helper's own fallback, so the
  warning came from `omezarr_converter` instead of `nvcomp_codec` — which is the tell for
  "the fallback you are reading is not the one you think".
- **Multi-frame zstd is legal but not universally decoded.** `numcodecs.Zstd` reads across
  frames (so zarr v2 and v3 are fine), but `zstandard`'s `decompress()` defaults to
  `read_across_frames=False` and returns a **truncated** chunk without raising, and rejects
  `read_across_frames=True` outright as unimplemented (0.25.0). Use
  `stream_reader(buf, read_across_frames=True)`, passing the flag explicitly rather than
  trusting the reader's default across the versions pyproject allows.
- **`encode()` is ASYNCHRONOUS.** It returns before the GPU has done anything; the work
  completes at `.cpu()`. Timing it without `cupy.cuda.Device(d).synchronize()` reports ~8000 GB/s
  and silently charges the encode to whatever you time next. Sync around every stage.
- **Stage the frames into page-locked memory and slice it — never rebuild bytes from it.**
  `bytes(arr.cpu())` per frame plus a join copies the payload twice at ~2 GB/s. cupy staging into
  one pinned buffer runs the copy at 13-32 GB/s, but the CPU *reads* pinned memory at only
  ~1.4 GB/s, so `.tobytes()` on the result is slower than the copy it saved (measured 1.19 s ->
  1.45 s, against 0.70 s for zero-copy slices). Hand the slices to the writer: a 1096 MiB
  `write_bytes` costs 0.328 s from pinned against 0.297 s from pageable.
- **Page-locking is NOT free, and the break-even is ~10 batches.** It costs ~2.4 s per GiB and
  happens twice before the pool settles — batch N+1 allocates while batch N's payloads are still
  queued for the writers, so nothing recycles until a third batch. End-to-end on 8 volumes /
  4 batches: 16.6 s pinned against 14.8 s unpinned, i.e. a **regression** on short runs, while
  the same four batches with warm pools compress 1.47x faster (6.17 s vs 9.08 s).
  `NVCOMP_PINNED_MIN_BATCHES` gates it on the batch count, which the converter knows up front.
  The pinned pool is per-process and survives across positions, so a long multi-position run
  pays the warm-up once.
- **Benchmark with DISTINCT volumes.** Reusing one array for both slots of a batch makes the
  second upload cache-warm and reported 2.88 GB/s where the real pipeline gets 0.93 GB/s — a 3x
  error that made a regression look like a 1.75x win. Likewise, a full-size warm-up batch before
  the timed loop hides the entire page-locking cost (5.39 s first batch vs 1.53 s after).
- **Dual-GPU compression: one PROCESS per GPU, never one thread.** Two code defects hid the
  second GPU: `_direct_store_compressed` ran a single compressor thread that only alternated
  devices between sequential batches, and nvCOMP's `Array.cuda()`/`.cpu()` HOLD the GIL while
  copying (probe: 38%/43% released) where cupy's copies release it (96-100%), with ~1,800 such
  calls per volume. Fixed both -- `_encode_staged` is now ~5 GPU calls per source -- and it was
  STILL 1.03x with two in-process workers on idle GPUs, on native Windows and WSL2 alike: the
  encode kernel scaled perfectly (CUDA-event 0.445 s solo, 0.407 s concurrent) while every copy
  phase inflated ~2x, pinned or not. Both run the GPUs in WDDM, whose per-process copy scheduling
  is the leading explanation (TCC would be the test). Barrier-synced *processes* scale, so with
  two devices and the direct-write path the converter now partitions the FILES and runs the whole
  pipeline once per device in a subprocess (`sys.executable -c`, not multiprocessing -- spawn
  would re-import Streamlit's `__main__`; stderr to a file, not a pipe; the child gets the parent's
  package root on `sys.path` so it runs the same module). Real 1669 MiB lattice stacks, native
  Windows: 46.6 s in-process vs 34.5 s per-device = **1.35x**, with the target disk as the floor.
- **nvCOMP zstd needs ~5.5x the input bytes on the device, and a failed encode poisons the codec.**
  Measured on real stacks: 5.50x/5.26x/5.14x for batches of 1/2/4 -- temp space, not output. The
  saved batch 8 of 1.67 GB stacks needed ~67 GiB on a 47.8 GiB card and OOMed; then EVERY later
  encode through the cached `Codec` failed ("Encountered Cuda Error from previous asynchronous
  launches") and a whole 16-stack run went silently to CPU zstd. `cap_batch_for_device_memory`
  sizes the batch from free device memory -- AFTER `_release_device_memory` on each device,
  because cupy's pool keeps freed blocks and a previous position in the same process left tens
  of GB "in use", which collapsed the workers to one volume per batch. `_release_device_memory`
  also drops the cached codec. And run every fallback OUTSIDE the `except` block: the
  exception's traceback pins the failing frame and with it the whole failed batch's device
  buffers (observed: retry OOMed with 28 GB "allocated so far").
- **Profile the DISK before blaming the compressor -- and measure sustained, not burst.** The
  F: 4x NVMe HighPoint array writes 6.4 GB/s for the first ~6 GiB and then **0.39-0.41 GB/s** for
  everything after (40 GiB, 4 threads, fsync); the converter's 0.57 GB/s on 19.5 GB IS that
  floor. Reads of preprocessed TIFFs are CPU work: they are ZSTD-compressed on disk (1.22 GB file
  for 1.75 GB of pixels), so the reader decodes at ~3.6 GB/s raw and that is the CPU spike seen
  while the GPU sits at ~30 GB. GPU zstd-1 on real denoised data: 1.7 GB/s per GPU at 1.43x,
  identical to CPU zstd-1/3 (1.437x). Free-threaded 3.14t on the same data: 41.5 s vs 45.2 s
  with the GIL -- noise; it does not unlock the disk.
- **The "0.4 GB/s sustained" was Windows' cache manager, not the array -- write chunk files
  unbuffered.** With the physical disk at queue depth 0.2-0.5 (idle) the cached path throttled to
  0.4-1.7 GB/s, while `FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH` wrote 48 GiB at
  **25.7 GB/s** on the same F: -- from fresh pageable buffers too (24.3 GB/s), so no page-locking
  is needed. `_write_chunk_file` does this on Windows from the codec's 4 KiB-aligned staging
  buffers; the real 16-stack conversion went 46.6 s -> 25.0 s (one GPU) and 34.5 s -> 24.2 s
  (two), 0 fallbacks. Two traps: (1) a NO_BUFFERING handle cannot have its file pointer at an
  unaligned offset, so `SetFilePointerEx`+`SetEndOfFile` to the exact length fails with error 87 --
  close the handle and `os.truncate`; (2) the wrapper's cached fallback made that failure
  INVISIBLE: every chunk was written unbuffered in full, then again through the cache, the file
  was byte-exact, the round-trip test passed, and the "faster" writer measured 25% slower. A
  fallback that doubles I/O logs at WARNING, and the test calls the unbuffered function directly.
- **The zstd-strip pass-through is GONE.** #748 removed `_tiff_zstd_strips`; its GPU decode helper
  `decode_zstd_strips_on_gpu` stayed behind with no callers and was deleted later. It wrote a
  preprocessed TIFF's zstd strips straight to the chunk key, and concatenated frames are the portability trap described
  below. Nothing in `bfs2/` reads strips directly now; the converter decodes through tifffile. Its
  read-path measurements still apply to any new reader of these files (native Windows, real
  1.22 GB zstd stacks: 996 pages x 7 strips of 136 rows, no predictor):
  - **Read contiguous runs, never strip by strip from threads.** 6,972 strip reads per file from
    eight threads took 30 s for 16 files where one thread took 6 s: each small read drops and
    re-takes the GIL while other threads parse IFDs. tifffile writes a page's strips back to back
    with only the next IFD between pages, so coalesced `(dataoffsets, databytecounts)` runs read
    through `open(path, "rb", buffering=0)` took 1.8 s.
  - **Cold reads on Windows: unbuffered, large blocks, IFDs parsed from memory.** Buffered ~4 MB
    reads from eight threads ran 2.4 GB/s against 8.5 GB/s with `FILE_FLAG_NO_BUFFERING`; walking
    996 IFDs through the cache cost 0.27 s per cold file against 0.02 s from memory; 1 MiB blocks
    4.0 GB/s, 16 MiB 7.8, 64 MiB 8.1. A NO_BUFFERING read at end of file returns short and the
    next call at the unaligned offset fails with error 87.
  - **tifffile traps:** after page 0 `series.pages` yields `TiffFrame`s, which carry
    `dataoffsets`/`databytecounts` but NOT `compression`/`predictor` -- read layout from
    `frame.keyframe`; a stack whose leading dim is <= 4 is written as ONE RGBA-style page unless
    `photometric="minisblack"` is given.
  - **"Cold" files often are not:** 274 GB of RAM holds most of a 366 GB dataset, so probe with one
    buffered single-thread read (cached ~4 GB/s, disk <1) before calling a benchmark cold.
- **Chunk shape decides READ speed, and one chunk per volume is the worst choice.** A reader
  turns each zarr chunk into one dask task, so the "compressed fast path" layout -- chunks forced
  to the full spatial extent so the direct writer can put one buffer at one key -- gives ONE task
  per timepoint and no parallelism at all. Measured through `napari-ome-zarr` on a real 1.75 GB
  lattice volume, reading one full-resolution timepoint:

      chunk 0.26 MB (a TIFF strip)   13944 tasks    123 MB/s
      chunk 1.8 MB                    1992 tasks    554 MB/s
      chunk 3.5 MB                     996 tasks   1069 MB/s
      chunk 7.0 MB                     498 tasks   1803 MB/s
      chunk  14 MB                     249 tasks   2147 MB/s   <- the default (target 16 MB)
      chunk  21 MB                     166 tasks   2232 MB/s
      chunk  28 MB                     124 tasks   2224 MB/s
      chunk 1750 MB (one volume)         2 tasks    219 MB/s   <- the old default

  (median of 8 interleaved passes through napari's own slicing context; the single-pass numbers
  in an earlier revision of this note were within run-to-run noise of each other below 14 MB.)

  The knee is 7-14 MB either way; sharding costs ~10-20% of read against plain chunks and buys
  one file per volume instead of hundreds. `chunk_mode="auto"` targets 16 MB and is the default;
  `nvme` still asks for the whole-volume layout. End to end on 8 real stacks: auto chunks write
  770 MB/s and read 2147, the whole-volume layout writes 180 and reads 463 -- the fine chunking
  is faster on BOTH sides, because zarr's multi-threaded zstd codec (what `blosc` resolves to
  when `zstandard` is installed) beats one giant GPU encode per volume.
- **Per-chunk GPU compression is a trap at these sizes.** `NvcompZstdCompat` re-uploads per chunk:
  0.14 GB/s at 7 MB chunks and 0.44 at 28 MB, against 1.28-1.38 GB/s for the multi-threaded CPU
  zstd codec. The GPU only wins when it gets a whole 1.75 GB volume in one call (~2.3 GB/s), which
  is exactly the layout that reads slowest. Chunked output belongs on the CPU codec.
- **A chunk of concatenated zstd frames is NOT portable.** `numcodecs` **0.16.5** reads it;
  **0.15.1** raises `Zstd decompression error: Destination buffer is too small`, and the
  `zstandard` binding returns **only the first frame with no error at all** -- silently truncated
  data. BFS2 pins `numcodecs>=0.16.4` so its own env was fine, which is why every test passed
  while a napari conda env at 0.15.1 could not open a single store. Anything written straight to
  a chunk key therefore asks the encoder for `single_frame=True`, which skips the 4 MiB
  segmentation (2.3 GB/s -> 1.0 GB/s on an idle GPU) and falls back to CPU zstd past nvCOMP's
  2 GiB input limit. Verify a store with the READER THE USER HAS: every round-trip test passed
  against `zarr.open_array` in BFS2's own environment while the published data was unreadable
  everywhere else.
- **A zstd TIFF's strips can be passed through verbatim as v3 shard inner chunks -- and it is not
  worth it.** Each strip is its own zstd frame, so a shard whose inner chunk IS a strip can be
  the file's bytes plus a 16-byte-per-chunk index: 2.9 GB/s to write against ~1.0. But a strip is
  0.26 MB, which is the slowest layout in the table above (123 MB/s), and `rowsperstrip` rarely
  divides the plane height (the real stacks are 917 rows in strips of 136), so each page's short
  last strip has to be decoded, zero-padded and re-encoded because zarr stores an edge inner
  chunk FULL. Built, measured, and removed. If it is ever revived: `array.chunks` is the INNER
  chunk of a sharded array and `array.shards` is the shard; the index is (offset, nbytes) uint64
  pairs in C order plus a crc32c, at the end, and the payload order inside a shard is arbitrary
  (zarr writes morton order), which is what lets the index point at strips where they already lie.
- **Check `nvidia-smi` BEFORE EVERY multi-GPU measurement, not once per session.** A
  `bfs train_labelfree --gpu-device 1` job sat at 98% util and its 300 W cap on GPU 1 for most
  of a session in which every dual-GPU number was taken; two early spot checks had caught it
  between phases at 1-2%. That produced a "hardware asymmetry" (GPU 1 alone 2.5x slower), a
  "GIL ceiling", and a 3.14t free-threading comparison -- all invalid. Also: two *processes*
  only prove scaling if their timed loops overlap -- use a start barrier; without one the
  "1.72x" was an artifact and the barrier-synced number was 0.52x. GPU 0 itself does not
  throttle when GPU 1 is loaded (held 2527-2550 MHz, no throttle reasons), so there is no
  PSU/thermal coupling to worry about.
- **Free-threaded 3.14t: `numcodecs` and `cupy` re-enable the GIL on import** (they have not
  declared free-threaded safety) and BFS2 imports both, so a free-threaded build gives nothing
  by default; `nvidia.nvcomp`, `numpy`, `torch`, `tifffile`, `zstandard` are clean. `-X gil=0`
  forces it off (unsupported for those two). Check `sys._is_gil_enabled()` AFTER the imports.
  The scaling figures measured on it were taken with GPU 1 busy and are not trustworthy.
- **On idle GPUs the encode KERNEL scales but the COPIES do not -- in-process, on native Windows
  and WSL2 alike (both WDDM).** CUDA-event kernel time: 0.445 s solo, 0.407 s with both GPUs
  encoding from two threads of one process -- perfect. Yet the full path with one worker per GPU
  is 1.03x (native Windows 3.13), 1.04x (WSL2), 1.10x through the converter, and the per-phase
  inflation says why: encode 1.02x, h2d 1.5x, device concat 2.3-3x, d2h 2x, with pinned
  buffers changing nothing. Barrier-synced *processes* on WSL2 (full path): **1.85x**. Leading
  explanation, untested because it needs TCC mode (admin, and a GPU with no display): WDDM
  schedules copy/paging work per process context, so two devices' copies inside one process
  queue behind each other while already-submitted kernels run free. Segmentation scales because
  it moves far fewer bytes per unit of compute. Net: one compressor worker per GPU is the right
  shape and costs nothing, but in-process it is capped at ~1.1x here; the measured route to the
  second GPU is one *process* per GPU.
- nvCOMP's headline 150-200 GB/s figures are *decompression* — and Blackwell's hardware engine
  (`NVCOMP_DECOMPRESS_BACKEND_HARDWARE`, for LZ4/Snappy/Deflate/GZip) is decompression-only, so
  it never runs on a write path. GPU zstd *compression* is a few GB/s.
- **Zstd is the only algorithm whose output a normal reader can decode.** Measured, same GPU:
  Zstd RAW 2.34x at 0.219 GB/s (`numcodecs.Zstd` reads it); LZ4 RAW 1.44x at 0.007 GB/s and
  LZ4 NVCOMP_NATIVE 1.43x at 1.430 GB/s -- both undecodable by `numcodecs.LZ4` (nvCOMP's own
  container; RAW starts `f1 1c 6e 00`, not the LZ4 frame magic) and capped at 16 MiB of input;
  Deflate/GDeflate ~0.003 GB/s; Snappy/ANS/Bitcomp/Cascaded have no CPU decoder anywhere.
  numcodecs ships no snappy at all, and zarr v3's core codecs are only zstd/gzip/blosc/crc32c.
  Do not add them as backend options: the store would only open in BFS2, on a GPU.

### A control that reads the CSV instead of its widget can filter invisibly (CRITICAL)
`_run_zarr_conversion` filtered TIFF conversion targets by `post_selected_zarr_dirs` — the
**packaging** multiselect, which lists zarr stores that ALREADY exist. Leaving "Select folders
to convert" blank then converted one folder, and nothing on screen explained why.
- **A widget that renders blank does not mean the param is empty.** The filter read the CSV via
  `get_param(...)` at the call site, while the widget only displays saved labels that still match
  a discovered store — and the filter normalised the `ZarrOut/` prefix away before comparing, so
  it matched labels the widget had already dropped. Never read a param at a call site when a
  widget on that page owns it; the two disagree exactly when it matters.
- **Never seed a multiselect with "everything currently available" when the options are past
  outputs.** `save_params_csv_simple()` collects the key, so the first run wrote "whatever has
  been converted so far" into the CSV as if the user had chosen it, pinning every later run.
- **Warn on a partial match, not only an empty one.** It warned only when the intersection was
  empty; a narrowing to 1 of 4 printed nothing and showed `[1/1]`.
- **Fix both sides or the CSV means two things.** `_do_postprocess` read the same row and applied
  the same override, so `bfs batch` inherited it headlessly. Removed there too.

### Postprocess Folder Picker — separate DISPLAY from CONVERSION (CRITICAL)
**File**: `bfs2/ui/streamlit_app/pages/postprocessing.py`. These bugs pass CI (unit tests covered the wrong shape) and only break on a real project, especially nested/crop layouts.
- **Decluttering the picker must not change what gets converted.** `_discover_tiff_targets` feeds BOTH the multiselect display AND the OME-Zarr conversion. Collapsing it to one aggregate `folder/*` per folder (just to shorten the list) silently broke conversion for nested datasets: `convert_folder` only treats *immediate* children of `input_dir` as positions, so an aggregate `input_dir=preprocessed` over `preprocessed/Raw_Crop/S0/*.tif` (crop outputs) found zero positions and converted nothing. Keep the full nested target set for conversion; filter only the *displayed* labels via `_aggregate_target_labels` (`mode=="all"`). (#416 broke it, #417 fixed it.)
- **"Clear all" must stick.** Re-seeding an empty multiselect to `default_labels` on every rerun (`pruned if pruned else default_labels`) made Clear-all instantly repopulate every option. Seed defaults only on first render (`if key not in st.session_state`); afterward prune stale options but respect an intentionally empty selection — empty already means "all in checked categories" downstream (PR #416). The sibling zarr-dir/artifact multiselects already did this correctly; copy that pattern.

### Load Data — Debug console level & concurrent metadata reads (PR #516)
- **The "Debug Mode" toggle must set the console to `DEBUG`, not `INFO`.** Load-time diagnostics are `logger.debug(...)` (metadata_extractor / remote_file_utils), and `configure_logging` runs the root logger at INFO — so a console capped at INFO drops them silently and the toggle looks dead. `set_console_level` must ALSO lower the `bfs2` logger namespace (cap at INFO so third-party debug stays quiet and the JSONL file stays INFO-clean); `configure_logging` resets it each rerun so nothing leaks. **Files**: `bfs2/utils/logging_setup.py`, `app.py` (`resolve_console_debug`).
- **Wire filelist parallelism into the path that runs on load, not the guarded sync path.** The concurrent metadata reader must warm `get_cached_metadata` in `_expand_paths_to_per_scene_rows` (the skeleton-CSV load hot path). Putting it only in the signature-guarded `_sync_metadata_to_all_files` leaves the actual load reading one file per row. Slow case = many *distinct* files; many scenes in one file was never slow. **File**: `bfs2/ui/streamlit_app/pages/load_data.py`.

### Typing — the patterns that produced 454 suppressed mypy errors (CRITICAL)

mypy is **BLOCKING** in CI (#691) and stage 13 is complete: 16 of 18 codes enabled, **zero**
`[[tool.mypy.overrides]]`. Only `annotation-unchecked` (a note) and `import-untyped` (missing
third-party stubs) stay off. **Never re-add a code to `disable_error_code`, and never reintroduce
an override block, to silence a new failure** — a new error is a new defect. Clearing 454 of them
found an unreachable import, a use-after-`del`, a one-arg callback declared as two, and a typo
that silently ran 2-D segmentation. None had a failing test.

**1. One name bound to two types in one function — by far the most common.** mypy keeps the FIRST
binding and every later use goes unchecked. `cli.py` reused `result` and `request` across five
pipeline stages, so `result.num_objects` was read off `PreprocessResult`. Also seen with `key`,
`fut`, `order`, `used`, `suffix`, `block`, `grid`, `value`, `f`, `proc`, `ex`, `requested`,
`shape`, `first` — almost always in functions long enough that the two bindings are hundreds of
lines apart. **Give the second one its own name.** A `with open(...) as f` makes every later
`for f in <paths>` a TextIOWrapper.

**2. Annotate what a value HOLDS, not what its constructor accepts.** `BaseRequest.output_dir` was
`Path | str` while `__post_init__` coerces it to `Path` — that one union cost **38 errors**, every
`.mkdir()` / `.glob()` / `.suffix` in the tree. Declare `Path`; keep the coercion for the CLI/CSV/
Streamlit callers that pass strings. Same for a parameter rebound as `x = Path(x)`: mypy keeps the
declared `str`, so widen the parameter to `str | Path` (or use a new local) — that is what made
`join_paths` resolve `.replace(a, b)` to one-argument `Path.replace`.

**3. `except ImportError` around a first-party import is dead code — and it hides worse.** Three
instances: seven modules shadowed the real `PerformanceTimer` with a no-op; `classification/
__init__` rebound eleven names to `None` that nothing checked (sklearn is a *required* dep);
`crop.py` did `from BFS import get_param`, which **never existed** — BFS.py has one top-level name
— so a blanket `except Exception` swallowed it and ran the fallback forever. **Before writing a
fallback, check the import can actually fail.**

**4. A fallback mirror must keep the real function's signature.** #697 added `use_tile_levels` to
`compute_optimize_contrast_edits` and not to `batch_norm`'s mirror of it → `TypeError` on the one
path the fallback exists for. mypy reports this as *"All conditional function variants must have
identical signatures"*. If the fallback cannot honour a new parameter, take it and **raise**;
silently ignoring an opt-in returns different numbers with no indication.

**5. CSV/CLI strings must be validated into `Literal` fields.** Nothing checked them at any layer,
and `SegmentationRequest.__post_init__` derives `use_3d = (nuclei_method == "3d_flows")` — so
`"3dflows"` silently ran 2-D while every log line said 3-D. Tracking's `output_format` behaved the
same way (an unrecognised value fell through to CSV; a test was passing `"json"`). Use
**`as_literal(value, allowed, field=...)`** from `bfs2.types.requests`.

**6. Container mechanics that look like noise but are not.**
- `tuple(seq)` / `tuple(genexpr)` is `tuple[X, ...]` — it **widens** a fixed-width tuple. Rebuild
  element-wise (`(a[0], a[1], a[2])`) when the callee declares `(z, y, x)`. A `tuple[int, ...]`
  reached a six-element bounding-box parameter unchecked this way.
- `list` and `dict` are **invariant**: `list[Path]` does not fit `list[str | Path]`, and
  `dict[str, X]` does not fit `dict[Hashable, X]`. For read-only parameters use `Sequence` /
  `Mapping`.
- A `**kwargs` dict splatted into a many-parameter call needs `dict[str, Any]`; a joined value
  union matches no parameter and yields one error *per parameter* (30 errors from 3 annotations).
- Empty containers (`[]`, `{}`, `[None]`, `set()`) need the annotation, or the whole container
  degrades and every downstream use goes unchecked.
- A heterogeneous record is a **TypedDict**, not `dict[str, A | B]` — that union made
  `profile["settings"]` a `str | dict` and `detected["x"]` a `float | tuple | None`.

**7. Measuring the debt — three rules, each learned the hard way.**
- **Flags are part of the number.** CI and `.pre-commit-config.yaml` pass
  `--ignore-missing-imports --no-strict-optional`; that second flag hides **45%** of the errors.
  A count without its flags is meaningless.
- **Verify the run finished.** Trust a count only if the output ends in `Found N errors` or
  `Success`. Reading a partially-written log once produced "99 errors / 23 files" and the
  conclusion that the debt had collapsed. It had not.
- **Re-measure, never subtract.** Clearing 79 errors dropped the total by 106, because better
  types let mypy resolve expressions the other codes had given up on — and `attr-defined` *rose*
  83 → 108 as previously-`object` expressions became checkable.

**8. After any rename, run `ruff check` before mypy.** Ruff's `F821` catches a missed occurrence
instantly; mypy will not, because the old name usually still resolves to something in an outer
scope. A `requested` → `requested_indices` rename shipped broken for one commit that way — the
loop kept iterating the outer *string*. **Rename by scope, not by a hand-picked list of lines.**

### Test Coverage (CI Requirement)
- **All new functions MUST have tests** — Codecov CI will fail if coverage drops
- New UI helper functions, utility functions, and any non-trivial logic need unit tests
- Use `@pytest.mark.unit` for fast tests, `@pytest.mark.gui` for widget tests
- If a function is too tightly coupled to Streamlit to test, extract the logic into a testable pure function
- **Tests that import a heavy/optional dep MUST `pytest.importorskip("<dep>")`** — the CI Test job installs the lightweight `install/requirements/requirements-ci.txt` then `uv pip install -e . --no-deps`, so pyproject-only deps (e.g. `geff`, and anything excluded from `requirements-ci.txt` like torch/cupy/napari) are **absent in CI**. A test that does real work with such a dep (not just monkeypatching its import) passes locally but reds Test (Linux) + Test (Windows). Guard the dep-requiring path with `pytest.importorskip("geff")` at the top of that test, like `tests/test_tracking/test_geff_export.py::test_write_geff_roundtrips`. Tests that only exercise the *failure* path (missing input, monkeypatched ImportError) don't need the guard — they never reach the import. First hit: PR #490 (geff export-failure tests).

### `.bat` Guards — parse-state bugs CI cannot catch (CRITICAL)
No CI job runs `.bat` files and there is no cmd.exe in the dev container, so a broken
guard ships green. Every edit to `scripts/windows/*.bat` or `install/*.bat` must be
re-read against cmd's *parse* rules, not just its runtime semantics. Hit three times in
one PR (#578), each time while "fixing" the previous one:
- **Count the quotes on every line you touch.** An ODD number leaves cmd inside a quoted
  region for the rest of the line, so `>nul`, `&&` and `&` become literal arguments and
  the guard silently never fires. `echo("%~2"| findstr /b /c:"\"-" >nul && goto x` has
  five quotes and is completely inert. A quote inside a `findstr` character class cannot
  be made to balance on one line — drop the pipe and read the value out-of-band instead
  (`powershell -NoProfile -Command "exit ([int]($env:VAR -notmatch '^[0-9,!-]+$'))"`).
- **Converting an `if ... ( ... )` block to a `goto`/label guard leaves an orphan `)`.**
  A bare `)` is a hard syntax error that aborts the script on its first line of real
  work — strictly worse than the bug being fixed. cmd parses a `( )` block as one unit,
  so a label inside it is unreachable; that is *why* the guard must be flat, and it means
  there is no paren to close after the label. **After any `.bat` edit, run a paren-balance
  scan** (ignore `REM`/`::` lines, don't count parens inside quotes) and require depth 0
  with no intermediate negative.
- **Use `%PAUSE%`, never bare `pause`, in new failure paths** when the script defines
  `set "PAUSE=pause"` / `if defined BFS_NONINTERACTIVE set "PAUSE=rem"` — a bare `pause`
  hangs unattended runs forever.
- **`if errorlevel 1`, not `"%ERRORLEVEL%"=="0"`, inside a `for /d ... do ( )` block** —
  `%ERRORLEVEL%` is expanded once at parse time and reads stale.
- **A script that overwrites a canonical file per-variant must restore it on the default
  path too**, or "default" silently runs the last variant while reporting `default`.

- **`install.ps1` runs under Windows PowerShell 5.1, which does not escape `"` in native arguments.**
  `& $python -c 'print("x")'` reaches Python as truncated code. The venv probe did this from #261 on: it
  failed every time, `$actualPyMinor` stayed empty, and every gate keyed on it silently did nothing (the
  cp314t Qt exclusion, fork-wheel pre-installs, mahotas), so a 3.14t install died on an unsatisfiable
  pyside6 resolve. A pwsh 7 parse/run shows nothing -- reproduce 5.1 with `$PSNativeCommandArgumentPassing
  = 'Legacy'`. Python passed via `-c` uses single quotes only (a test enforces it).

### Installer version resource + signing — the Windows half CI cannot see
The Linux installer job builds an ELF and the Windows job is the only place any of this
exists, so every bug here ships green. **Files**: `install/build_installer.py`,
`.github/workflows/build-installer.yml`, `docs/code-signing.md`.
- **PyInstaller emits a COMPLETELY EMPTY version block unless `EXE(version=<file>)` is
  set** — no `FileDescription`, no `FileVersion`, no `ProductName`. Paired with
  mark-of-the-web on a download, SmartScreen refuses the launch with Win32 **1223**
  (`ERROR_CANCELLED`) and **Explorer's double-click path swallows that code**: no window,
  no dialog, nothing. It reads as a broken build, not a security block; running the exe
  from PowerShell surfaces it. `Unblock-File` is the per-download workaround, signing is
  the fix. The workflow asserts the three fields are non-empty because nothing on Linux
  can observe whether the version file was applied.
- **A `StringTable` whose langid is not also in the `VarFileInfo` `Translation` is
  ignored by Explorer** — that is how a populated version block still reads blank.
  `040904B0` must pair with `[1033, 1200]`.
- **Secrets are unreadable inside an `if:` expression on a `workflow_call` workflow.**
  Gating a step on `secrets.X != ''` silently never fires. Resolve the choice in a `run:`
  step and gate on `steps.<id>.outputs.*`. Separately, a reusable workflow receives **no**
  secrets unless the caller passes them — so `release-please.yml` maps each signing secret
  explicitly under `secrets:` (never `secrets: inherit`, see below).
  Declare every signing secret `required: false`, or a repo without a certificate cannot
  release at all.
- **`secrets: inherit` does NOT filter by the callee's `secrets:` block** — it hands the
  called workflow *every* repository secret. Using it to pass two signing secrets into
  `build-installer.yml` would have run a job that pip-installs PyInstaller and freezes
  third-party wheels with `ALLENCELL_PAT`, `DEPS_SYNC_PAT`, `WHEELS_REPO_PAT` and
  `CLAUDE_CODE_OAUTH_TOKEN` in its environment, for zero benefit until a certificate
  exists. Name the secrets explicitly in the caller;
  `test_no_reusable_workflow_call_inherits_every_secret` now enforces it repo-wide.
- **Do not derive metadata from the wall clock in a build artifact.** Re-dispatching
  `build-installer.yml` for an already-released tag is a supported recovery path, so a
  `datetime.date.today().year` in the copyright string makes the rebuild differ from the
  asset already attached to that release, with nothing in the log saying why.
  `COPYRIGHT_YEAR` is pinned.
- **`upx=True` works against both goals**: packing is a first-order Defender/SmartScreen
  heuristic, it saves little on an exe that is mostly compressed wheels, and it
  invalidates the PE checksum Authenticode writes. Keep `upx=False`.
- **Parse-check every `shell: pwsh` block, like the `.bat` guards above.** Extract the
  `run:` body, substitute `${{ ... }}`, and run
  `[System.Management.Automation.Language.Parser]::ParseFile`. Prefer `-as [version]` over
  `[version]::TryParse(..., [ref]$x)` when filtering SDK directories: under
  `$ErrorActionPreference = 'Stop'` a failed cast inside `Sort-Object` aborts the step, and
  `bin\x64` (old SDK layout) and `bin\arm64\x64` are both non-version parents that hit it.
- **Public CAs have not issued code-signing certs as downloadable PFX since June 2023**
  (CA/Browser Forum: keys must live on FIPS 140-2 L2 hardware). The PFX path is for an
  internal-CA cert — which is the right answer for a WDAC/AppLocker block on domain-joined
  machines — not for public SmartScreen trust. Do not promise a "just get an OV pfx" fix.

### Default-encoding file I/O is a Windows-only break — fix the WRITE, not just the read
`read_text`/`write_text` with no `encoding=` use the platform default: UTF-8 on Linux,
the **ANSI codepage (cp1252)** on Windows. Every workflow-reading test in
`tests/test_ci_workflow_hygiene.py` passes `encoding="utf-8"` for this reason. Two
separate failures on one PR (#729), and the second was caused by "fixing" the first:
- **Reading a repo file** (UTF-8 on disk) with the default: a test that globs
  `.github/workflows/*.yml` dies on `test.yml`'s `⏭️` (U+23ED = `E2 8F AD`) because
  `0x8F` is **undefined** in cp1252. Em dashes alone are NOT enough — `E2 80 94` maps to
  three defined characters, so it decodes to mojibake and YAML still parses. Only the
  undefined bytes raise: `0x81 0x8D 0x8F 0x90 0x9D`.
- **Reading a file the program itself WROTE with the default** is the opposite bug, and
  adding `encoding="utf-8"` to the read makes it worse. `build_spec` wrote the `.spec`
  and the patched `bfs2_installer.py` with no encoding, so on a cp1252 runner the spec's
  em dash landed as byte `0x97` and the now-UTF-8 read raised
  `can't decode byte 0x97`. **Fix the writer.**
- **That writer bug was real, not just a test artifact.** PyInstaller loads both files as
  `compile(f.read(), ...)` on raw bytes, which PEP 263 decodes as **UTF-8** — so a
  cp1252-written spec is a `SyntaxError` at build time, and `bfs2_installer.py`'s 149
  non-ASCII runs include `→` (U+2192), which cp1252 **cannot encode at all**
  (`UnicodeEncodeError` on the write). The Windows installer build was one runner locale
  away from failing outright, and nothing on Linux could see it.
- **Check without a Windows box**: `p.read_bytes().decode("cp1252")` for reads,
  `text.encode("cp1252")` for writes. Patching `locale.getencoding` does NOT reproduce it
  — `open()` resolves the default in C and ignores the Python-level attribute.
- `test_build_installer_never_relies_on_the_platform_default_encoding` now greps the
  module for a bare `read_text`/`write_text`; verify a new guard like that is not vacuous
  by regressing one call site and watching it fail.


### Windows CI `WinError 5` — it is Defender, not your diff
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

### A hung xdist run: the stuck worker is the SILENT one — get a stack, don't read the tail (CRITICAL)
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

### Line Endings (CRITICAL - Windows Development)
- **ALWAYS use LF (Linux) line endings** - never CRLF (Windows)
- This repo uses LF even though developed on Windows
- Git is configured to prevent CRLF issues (see `.gitattributes`)
- **NEVER write files that cause "CRLF will be replaced by LF" warnings**
- If you see this warning, you've created a 100k+ line diff touching every file
- Use `git config core.autocrlf input` to prevent this
- All text files must use LF (`\n`), not CRLF (`\r\n`)

### A `!` in a PR title cuts a MAJOR release — BFS2 stays on version 2 (CRITICAL)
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

### Workflow / Actions Bumps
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

### AllenCell Mirror Sync (Bidirectional)

`derekthirstrup/BFS` is the **canonical source of truth**; `AllenCell/biofile-segmentation` is the public mirror. Sync runs both directions via the workflows under `.github/workflows/{,batch-}sync-prs-to-allencell.yml` (push) and `{,batch-}pull-prs-from-allencell.yml` (pull). Use the `/sync-allencell` skill — never invoke the workflows directly.

- **Before starting any new PR on personal, check AllenCell for open or recently-merged PRs first.** If an Allen contributor's PR is sitting on the AllenCell mirror, pull it to personal *first* via `/sync-allencell pull <AC#>` so personal-side work doesn't unknowingly diverge. At the next push sync, divergent merge-commit SHAs cause skipped/conflicting tree-replacements and you have to manually reconcile. Quick check (requires local auth with AllenCell read access — `gh auth login` with SSO-authorized PAT, or `GH_TOKEN=<your-allencell-PAT>` exported):
  ```bash
  gh pr list --repo AllenCell/biofile-segmentation --state all --limit 20 \
    --json number,title,state,mergedAt,headRefName,url
  ```
- **Personal merges are canonical. Pulled PRs never auto-merge** — they land via normal human review. The forward direction *does* auto-merge AllenCell PRs (`--rebase --admin --delete-branch`) because they're just mirrors of work already merged on personal.
- **AllenCell-side automation is intentionally disabled.** `release-please-action` is guarded by `github.repository == 'derekthirstrup/BFS'` (release commits flow via sync), and `.github/dependabot.yml` is in `NEVER_SYNC_RE` (Dependabot runs only on personal). The mirror has **no** `dependabot.yml` at all (it was removed; version-update Dependabot is off there) — don't add one.
- **Close stray bot PRs on the mirror; never merge them.** Dependabot or release-please PRs occasionally appear on AllenCell (pre-guard leftovers, or Dependabot *security* updates — that toggle lives in AllenCell's repo Settings → Code security & analysis and is **admin-locked to AllenCell org admins**, so we can't turn it off from our side). Always **close** them (with a one-line note that updates/releases flow via sync), never merge: a direct merge on the mirror diverges its tree from the source and breaks the next push-sync's tree-replacement. Precedent: closed Dependabot #246 and release-please #232 on the mirror (2026-06-09).
- **Loop-breaker:** the pull workflows refuse PRs whose head branch starts with `sync/personal-pr-` (forward-sync artifacts). Allen contributors who want amendments to flow back must open fresh PRs from non-`sync/`-prefixed branches.
- **Never create a `vX.Y.Z` release on the mirror with `--target main` — the tag silently lands on the wrong tree.** `mirror-release-assets-to-allencell.yml` fires when the installer finishes building (~20–40 min after the tag), which is often *before* `/sync-allencell` has mirrored the release PR. AllenCell `main` is therefore still the previous release's tree, so `gh release create --target main` tagged `v2.29.4` at the 2.29.3-era commit. Nothing errors: the release shows "Latest" with correct installer assets (those come from personal's build), and only the source tarball/zipball are wrong. It used to be permanent, because `batch-sync-prs-to-allencell.yml`'s tag step was guarded `if tag exists → skip` — **an existing tag is not proof of a correct tag**. Both halves are now fixed: the asset mirror requires the tag to already exist on AllenCell and binds to it with `--verify-tag` (wheel releases keep `--target main` — asset-only containers with no corresponding code state), and the batch sync compares the tag's SHA against the just-merged release commit and force-re-points it on drift. **AllenCell `main` is not a safe proxy for the release commit** — mirror-side automation (sync-deps, docs regeneration) pushes to `main` within ~30s of a merge, so read the SHA from the merged AllenCell PR (`gh pr view <AC#> --json mergeCommit`, populated for `--rebase` merges). Repair by hand *after* the code sync lands: `gh api -X PATCH repos/AllenCell/biofile-segmentation/git/refs/tags/vX.Y.Z -f sha=<release commit sha, NOT main> -F force=true`. First hit: v2.29.4 (2026-08-04).
- **A PR touching even one `NEVER_SYNC_RE` path is skipped whole**, not partially. PR #587's sibling #580 was skipped for a single `.claude/commands/*.md` file despite 70+ real code files. This is not data loss — sync is tree-replacement (`git read-tree` of the merge commit), so the next synced PR carries those files forward and strips the never-sync paths — but the changes land attributed to a *later* PR, so don't hunt for a `sync/personal-pr-580` branch that will never exist.
- **A `run:` block over 21,000 characters invalidates the whole workflow file — and it looks like the workflow is firing on every push.** GitHub rejects the file with `failed to parse workflow: (Line: N, Col: M): Exceeded max expression length 21000`. Because it never parses `on:`, it doesn't know the workflow is `workflow_dispatch`-only, so **every push to every branch logs a zero-second failed run** for it — which reads as "the sync workflow is running automatically". It isn't running; nothing is. Two tells: the run has **0 jobs**, and its `name` is the *file path* (`.github/workflows/batch-sync-prs-to-allencell.yml`) instead of the workflow's `name:`. `POST .../dispatches` returns 422 with the parse error — that's the fastest way to get the real message, since the Actions annotation isn't reachable via the REST API. Nothing local catches this: PyYAML parses fine, `check-jsonschema --builtin-schema vendor.github-workflows` passes, and no job ever starts. PR #593 pushed `batch-sync-prs-to-allencell.yml`'s "Sync each PR" step from 17,135 → 21,125 chars and left `/sync-allencell` batch mode dead for a day. After editing any large `run:` block, measure it (`yaml.safe_load` → `len(step['run'])`) and keep headroom; put rationale in `.claude/ALLENCELL_SYNC.md`, not workflow comments. **The per-PR loop body now lives in `.github/scripts/sync_one_pr.sh`** (no cap there; the workflow's largest block is back to 6,652) — edit the loop in that file. It is **sourced, not executed**, because the body appends to the `OK`/`FAIL`/`SKIPPED`/`MERGE_FAIL`/`ERRORS` arrays and uses `continue`; a subprocess would return empty arrays and the gate would pass on a failed sync.
- **Actions expressions do not expand in `.github/scripts/sync_one_pr.sh` — and the failure is GREEN.** `${{ … }}` is substituted only inside a `run:` block; the loop body is a `.sh` file that bash reads verbatim, so one left in there is a `bad substitution`. That error does **not** stop the script (there is no `set -e`) — it aborts the *enclosing statement*, so `if ! gh pr view … --repo "${{ github.repository }}"; then … continue; fi` runs neither branch and never fires its `continue`. Execution falls through to the `jq` below, which reads a file that was never written, `STATE` comes back empty, and every PR is filed under `SKIPPED` — which the gate does not count. The run reports success having synced nothing. Use runner env vars (`$GITHUB_REPOSITORY`) in that script and keep Actions expressions in the YAML. The workflow greps the staged copy and refuses to start if any remain. Caught by CodeRabbit on PR #603; the relocation was byte-identical, which is exactly why it slipped — the same bytes mean different things in a `run:` block and in a `.sh` file. **A harness that simulates the substitution proves nothing**: source the script exactly as the workflow does.
- **Never let a failed fetch of a PR's reviews/comments fall back to `[]`.** The three `gh api` calls that feed the AllenCell PR body *are* the mirrored conversation. `2>/dev/null || echo "[]"` turned any auth/rate-limit/network/partial-`--paginate` failure into an empty array, so the mirror PR was built with the reviews or comments missing, created, auto-merged, and nothing recorded — green run, discussion silently gone. A re-run fixes nothing (branch exists, tree matches), so these must **refuse the PR** into `ERRORS`, not degrade it. Same for `build_allencell_pr_body.py`'s exit status: it writes `body-<N>.md` before it can fail, so an unchecked status ships a truncated body and drops every continuation chunk. Both were live until PR #602. **The same rule covers the continuation chunks**: if `gh pr comment` fails, do not merge the mirror PR. `--delete-branch` plus an advanced `main` makes the gap permanent — the branch-exists guard has nothing to match and the tree now equals AllenCell main, so a re-run exits through the empty-diff path and never reposts. Leaving it open keeps the branch, so a re-run skips it as "branch exists" rather than duplicating it.
- **A `::warning::` in the sync workflows reaches nothing — record failures in `ERRORS` (or `WHEEL_FAIL`) or the run exits green.** Only `ERRORS` feeds `fail_count`, which is what the gate step fails on. #593 wired the tag paths and missed the release/asset paths beside them, so a release whose assets failed to upload reported success. Two traps when classifying: `gh release download` fails both when the installer is not built yet *and* when the download breaks, so read the source count with `gh release view --json assets` first; and the personal-side release-body fallback must fire only on an explicit 404, because later runs skip releases that already exist and a placeholder body is therefore permanent. The wheel-release step needs its own counter — it runs outside the per-PR loop.
- **`NEVER_SYNC_RE` lives in five places** (3 push workflows, 2 pull workflows) and must stay identical across all of them. If you add a new file that should never cross the mirror, update all five. The regex is the authoritative contents — `.claude/ALLENCELL_SYNC.md` documents it but the workflows are source of truth.
- **`GITHUB_TOKEN` cannot read a GHCR package that was pushed by hand, and `packages: read` does not change that.** That permission only reaches packages whose *Manage Actions access* list includes the calling repo, and GitHub populates that list automatically only for images pushed **by** Actions. `bfs2-gpu` qualifies (`docker.yml` pushes it); the hand-pushed `bfs2-models` image never did, so the mirror listed `bfs2-gpu` fine while `bfs2-models` returned `denied: permission_denied: read_package` in the same run. **The `org.opencontainers.image.source` label is a red herring**: it makes a package *display* under the repo but grants no Actions access, so the package looks linked when it isn't. Use a PAT whose owner owns the package (the mirror used `ALLENCELL_PAT`), and pass it to every call — inspect and copy need it as well as `list-tags`. `bfs2-models` and its mirror step are gone now that `bfs2-gpu` bakes the bundle, but the rule holds for any package pushed by hand. Also note **GHCR answers `denied` both for a package that does not exist and for one you cannot see** — it never says `name unknown` — so an "absent vs. unauthorized" classifier built on 404 is unreachable there; name both remedies in the error instead of guessing. First hit: v2.29.4 asset mirror (2026-08-05).

---

## Testing Conventions

### Test Markers
```python
@pytest.mark.unit          # Fast (<1s), no I/O, no GPU
@pytest.mark.integration   # Multi-component, I/O allowed
@pytest.mark.slow          # >5 seconds
@pytest.mark.gpu           # Requires CuPy/GPU
@pytest.mark.gui           # GUI components
```

### Test Naming
```python
def test_<function>_<scenario>_<outcome>():
    """Test that function does X when Y."""
```

### Fixtures
- Use `tmp_path` for temporary directories
- Shared fixtures in `tests/conftest.py`
- Keep test data <1MB or generate programmatically

### CI Coverage Requirement (CRITICAL)
- **All new functions MUST have tests** — Codecov CI will fail if patch coverage drops below threshold
- New UI helpers, utility functions, and non-trivial logic all require unit tests
- GPU-dependent code: mock CuPy/CUDA with `unittest.mock` and test CPU fallback paths
- Thread-safe code: test with concurrent threads to validate locking behavior
- Singletons (e.g. `RunLogger`, `enable_cellpose_verbose_logging`): reset global state in `setup_method`/fixtures
- When adding a function, add a corresponding `test_<function>_<scenario>_<outcome>` test in the same PR
- **Never ship a function without at least one unit test** — no exceptions

### Don't Test
- Third-party libraries (Cellpose, NumPy)
- Python built-ins
- Trivial getters/setters

---

## Code Style

### Naming
- Functions: `snake_case` verbs
- Classes: `PascalCase` nouns
- Constants: `UPPER_SNAKE_CASE`
- Private: `_prefix`

### Imports
1. Standard library
2. Third-party
3. Local
4. Blank lines between

### Error Messages
Be specific and actionable. Include what's wrong AND how to fix it.
```python
# BAD: raise ValueError("Invalid input")
# GOOD:
raise ValueError(
    f"Channel {channel} not found. Image has {n_channels} channels. "
    f"Valid range: 0-{n_channels-1}"
)
```

### Logging
- Use context variables for structured logging
- Levels: DEBUG (diagnostic), INFO (milestones), WARNING (unexpected), ERROR (failed)
- Include paths, parameters, timing

---

## PR Workflow

### Before Submitting
```bash
# Use slash commands (recommended)
/verify        # Tests, linting, type checking
/verify-app    # Actually use the Streamlit app (if UI changes)

# Or manually
pytest -m "not slow and not gpu"  # Must pass
ruff check --fix bfs2/ tests/     # Must pass
mypy bfs2/                        # Must pass
git status                        # Check for unintended changes

# CodeRabbit CLI — REQUIRED first-pass review of local changes BEFORE pushing
coderabbit review --committed --base origin/main   # plain text is the default
coderabbit review --agent                          # structured output (best for Claude)
```

**Flags (CLI v0.8.x):** there is no `--plain` — plain text is the default and passing
it errors out. Review scope is explicit: `--committed` (committed changes only),
`--uncommitted` (staged + tracked edits), `--include-untracked`. Always pass
`--base origin/main`, not `main` — a stale local `main` silently changes what gets
reviewed (the CLI warns "local main differs, using origin/main"). `--agent` must
follow the `review` subcommand. `coderabbit update` self-updates; check the current
release with `curl -s https://cli.coderabbit.ai/releases/latest/VERSION`.
- **`coderabbit usage` reports the quota WITHOUT spending a review** — the local
  equivalent of `@coderabbitai rate limit`, and the right way to check before a batch
  of pushes. It prints remaining included reviews, the window, and the billing period.
- New in 0.8.x: `--deep` (full PR review policy), `--base-commit <sha>`, `--dir <path>`
  (scope to a subtree), `--remote <owner/repo>` + `--source-branch` (review on the
  server with no local checkout), `--use-credits` (spend usage credits past the
  included limit), and a `findings` subcommand that re-prints the previous review
  without re-running it.
- **A `WebSocket closed` / "Connection failed" error was transient in the one session
  it was observed — retry once, and give the retry minutes, but do not assume every
  such error clears.** Hit three times in that session (twice on 0.7.6, once on 0.8.1
  with `--agent`) with the full allowance available and the seat assigned; the next
  plain `review --committed --base origin/main` returned `Review completed / No
  findings`. It is neither a review result nor a quota refusal. Two traps: the
  successful run took **over two minutes just to connect**, so a 120 s timeout reads as
  a hang and kills a review that would have passed — run it in the background instead;
  and **`coderabbit usage` / `auth status` succeed even while review fails** (plain
  HTTPS versus the review WebSocket), so a healthy `usage` does not prove a review will
  run. If retries keep failing it may be a real outage or a local network problem, not
  this pattern — stop retrying and say in the PR that the local pass did not run rather
  than implying it came back clean. (One session, 2026-09-25; n=4 attempts.)

**Run the CodeRabbit CLI as the first review pass, before you push.** The GitHub
CodeRabbit bot now **rate-limits code PRs** (free tier: a handful of reviews then a
~30-min cooldown; it posts a "rate limited by coderabbit.ai" comment while the
PR's `CodeRabbit` check can still misleadingly read "Review completed"). Running
`coderabbit review` locally (CLI is at `~/.local/bin/coderabbit`, `auth` once)
catches and lets you fix issues up front, so the eventual GitHub review is clean
and you burn fewer of the limited GitHub reviews. The CLI pass does **not**
replace the GitHub review gate (see Before Merging) — it precedes it.

### PR Title Format
```
<type>(<scope>): <description>

Types: feat, fix, docs, refactor, test, chore
Scopes: preprocessing, segmentation, tracking, features, api, cli, ui

Examples:
feat(tracking): add hybrid tracking method
fix(segmentation): resolve merge detection bug
docs: update CLAUDE.md
```

### PR Body — fill the template's sections, or CodeRabbit flags the description
`.github/pull_request_template.md` has 16 sections. `gh pr create --body` does **not**
apply it, so a hand-written body silently skips it and CodeRabbit's **Description check**
warns "omits most sections required by the repository template" (advisory, non-blocking —
seen on #769 and #770). Practice is split today: #767 and #756 follow the template, #758
and #747 are free prose.

**Always fill these five**, which is what the check looks for:
`## Description`, `## Related Issues` (write "None" rather than deleting the heading),
`## Type of Change`, `## Changes Made`, `## Testing` (paste the real pytest tail).
Add `## Performance Impact` and `## Backward Compatibility` when the change touches a
processing path or a public signature; drop `## Screenshots` and the reviewer block when
they do not apply.

**Two template checkboxes are stale — do NOT follow them:**
- *"Ran formatting: `black bfs2/ tests/`"* — **ruff is the formatter.** black is not a
  declared dependency and appears in no CI job or pre-commit hook (`.pre-commit-config.yaml`
  pins `ruff` + `ruff-format`); the PostToolUse hook runs `ruff format` on Python files
  edited via `Edit`/`Write`. Stale black instructions do still sit in the repo -- this
  checkbox and `docs/testing/ci-cd.md` (3 places, and they name a `BFS/` tree that no
  longer exists) -- so treat any black command you find as stale, not as a second option.
- *"CHANGELOG.md updated"* — there is no root `CHANGELOG.md`; `docs/CHANGELOG.md` is
  **generated by release-please** from commit messages. Hand-editing it conflicts with the
  release PR. Write the user-visible change in the commit message instead.

### Review Checklist
- [ ] Typed request/result pattern
- [ ] Uses `xp` not `np`
- [ ] Context variables for logging
- [ ] No over-engineering
- [ ] No backwards-compatibility hacks
- [ ] Tests if needed (not always)

### Before Merging (CRITICAL)
**Never merge a PR with open CodeRabbit comments or failing CI checks.**

Before calling `gh pr merge`, verify:
1. **CI is green**: `gh pr checks <PR#>` — every blocking check (Lint, Test (Linux), Test (Windows), Docs Build, Codecov) must pass. The `build-and-push` docker job is non-blocking; everything else is.
2. **CodeRabbit feedback resolved**: `gh api repos/<owner>/<repo>/pulls/<PR#>/comments` and read every inline comment from `coderabbitai[bot]`. Each one must be either:
   - Fixed in code with the fix pushed to the PR branch, or
   - Explicitly dismissed with a reply explaining why it doesn't apply (e.g., false positive, out of scope).
3. **Re-check CI** after pushing fixes — pushing new commits restarts the checks.

**CodeRabbit rate limit (CRITICAL):** never merge on a rate-limited skip. When the GitHub bot is rate-limited it posts a `rate limited by coderabbit.ai` comment ("more reviews available in N minutes") **yet the `CodeRabbit` check may still show "pass / Review completed"** — that review did NOT run. Before merging, confirm a *genuine* review: a CodeRabbit **walkthrough/summary** comment AND **no** rate-limit notice on that PR (`gh api repos/<owner>/<repo>/issues/<PR#>/comments` → grep for `rate limited by coderabbit`). If rate-limited, wait out the stated window, re-request with a `@coderabbitai review` PR comment, and only merge after the genuine review lands. The local `coderabbit review` CLI pass (above) is the *first* gate; the genuine GitHub review is still *required* to merge.

- **The rate-limit notice lives in an EDITED-IN-PLACE comment — grep the current body, never the timeline.** CodeRabbit reuses one summary comment (the earliest `coderabbitai[bot]` issue comment) and rewrites it: while throttled its body holds "Review limit reached"; once a real review lands, the *same* comment is overwritten with the walkthrough and the warning vanishes from history (`created_at` stays put, `updated_at` jumps). So "I saw a rate-limit comment earlier" and "there is no rate-limit comment now" are both weak evidence. Test the live body:
  ```bash
  gh api repos/derekthirstrup/BFS/issues/<PR#>/comments \
    --jq '.[0] | "created=\(.created_at) updated=\(.updated_at) ratelimited=\(.body|test("Review limit reached"))"'
  ```
  `ratelimited=false` **plus** a bot reply carrying `<review_comment_addressed>` on each thread is the real all-clear. `gh pr checks` reading "pass / Review completed" proves nothing either way. (PR #592, 2026-08-04.)
- **Incremental auto-review is paused after 1 commit — request the review by hand.** The throttling is *per-developer PR reviews per hour*, and every push to an open PR spent one, so a branch with a dozen fix commits burned a dozen reviews and starved every other PR. `.coderabbit.yaml` now sets `reviews.auto_review.auto_pause_after_reviewed_commits: 1`: CodeRabbit reviews a PR when it opens, then stops reviewing subsequent pushes. **Follow-up pushes getting no review is the expected behavior, not a rate-limit symptom** — don't "fix" it by re-pushing. **Do not send `@coderabbitai review` after pushing fixes** — see the next bullet for how fix commits are verified instead. `@coderabbitai review` is for a PR whose opening review never ran (rate-limited, or cancelled by a push), not for re-reviewing fixes. `ignore_title_keywords` also skips release-please (`chore(main): release`), Dependabot (`deps(deps)`, `deps-dev(deps-dev)`) and WIP titles.
- **CLI reviews do not consume the PR review quota, but the CLI has its own.** CodeRabbit meters each surface separately (PR / IDE / CLI / chat), so `coderabbit review` never eats a *GitHub* review — that is why the local pass belongs before every push. It is **not** unlimited, though: the CLI carries its own included-review budget (0.8.1 reports **5 of 5** on a **rolling 1-hour** window, per `coderabbit usage`) and refuses with `✗ Review limit reached / You've used all 5 included reviews currently available` once spent. Budget it across a session — a batch of PRs can exhaust it and leave a later push with no local pass. When it does, say so in the PR rather than presenting it as reviewed; the GitHub review is still the merge gate.
- **ONE GitHub review per PR — fix commits are verified by the CLI, not by a second GitHub review.** The GitHub review is the one CodeRabbit runs when the PR opens. After you push fixes for its findings, verify ONLY the new commits locally, scoped to what GitHub has not seen: `coderabbit review --committed --base-commit <sha GitHub last reviewed>` (the CLI has its own quota, so this costs no PR review). Then reply on each thread with the fixing SHA and let the bot acknowledge. A second GitHub review is warranted only for a substantial rework — not for routine fixes. *Why this is a rule:* the old merge gate said the newest bot review "must name the current head", which forced a fresh GitHub review after every fix push and silently defeated `auto_pause_after_reviewed_commits: 1`. The CodeRabbit dashboard (2026-09-25) showed the cost: incremental review events matched manual `@coderabbitai review` comments exactly (#765: 5 and 5, #766: 3 and 3; PRs with none had exactly one event), **84% of review events were on PRs reviewed more than once**, 56 events across 25 PRs, and the adaptive refill fell 5 → 4 → 3 reviews/hour over a week — until #774 was blocked with "included plan limit reached" on its last commit.
- **The refill rate is adaptive, not a fixed number — and it moves daily.** Observed 5 → 4 → 3 → 4 → 3 reviews/hour between 2026-09-19 and 09-25, each drop following a heavy day. Do not assume the plan tier from memory: the CLI's `coderabbit auth status` and every PR walkthrough this period report `Plan: Essentials` for org `derekthirstrup`, while the dashboard shows usage-based reviews enabled behind a monthly spend cap — check the dashboard (Review capacity) before reasoning about limits. Under the Fair Usage Limits Policy, a developer whose recent PR review volume hits the 95th percentile among CodeRabbit users gets quota refilled *gradually* rather than at the plan's normal rate — which is why the wait reads "31 minutes" / "37 minutes" instead of a clean hourly reset. Waiting out the window works; so does enabling usage-based reviews in Billing ($0.25/file past the plan limit), which is an org-admin billing decision, not a config change.
- **When throttled, check the quota with `@coderabbitai rate limit` — never probe with `@coderabbitai review`.** `@coderabbitai rate limit` (or `@coderabbitai reviews remaining?`) reports remaining capacity **without** starting a review, so it costs nothing and cannot extend the throttle. `@coderabbitai review` is the opposite: sent while still limited it is *rejected* and the bot rewrites the summary comment with a longer countdown. Ask for the quota, and only send `review` once capacity is reported available.
  *Documented behaviour* (docs.coderabbit.ai/management/plans): limits are per developer on a **rolling hourly window**, not a top-of-hour reset — capacity returns as earlier reviews age out. Pro is 5 PR reviews/hour; the Fair Usage Limits Policy spaces reviews out further for developers at the 95th percentile of recent volume. A rate-limited PR gets a **passing** "Review rate limited" check by design, so it never blocks merging on a protected branch — which is exactly why a green CodeRabbit check proves nothing (see above).
  *Observed on PR #641 (2026-08-10), not documented — treat as anecdote, not contract*: a rejected `review` request bumped the stated countdown **29 → 57 minutes**; a retry **+18 min past** the stated window was still rejected while **~+41 min past** was accepted; and the summary comment's body is only rewritten when CodeRabbit *acts*, so once throttled it sits frozen at the last countdown and is **stale, not evidence** of the current state. These are why guessing from the countdown is unreliable — and why the quota check above replaces the guess entirely.
  If the quota check reports capacity and `review` is still refused, stop retrying and raise it with the user: the remedies are waiting or an org admin enabling usage-based reviews ($0.25/file), and re-requesting is neither.
- **Force-pushing a rebase costs a full re-review — don't rebase a PR that's only waiting on CodeRabbit.** Rewritten SHAs break GitHub's incremental comparison, so the bot posts "GitHub couldn't provide a complete incremental comparison … performing a full review instead" and re-reviews every file from scratch — slower, and it spends another review against the same quota that may already be throttling you. Rebase to resolve a real conflict or to pick up required main commits; if the branch is `MERGEABLE`/`CLEAN` and you're just waiting on review, leave the SHAs alone. Corollary: after any force-push, re-verify the review with the live-body check above — prior `✅ Addressed in commit <sha>` markers now point at SHAs that no longer exist.
- **Pushing while a review is in flight cancels it — `@coderabbitai review` then reports "Action not completed / Head commit changed" and NOTHING is reviewed.** Land your fixes, wait for the push to settle, and only then request the review; if you push again, request it again. Verify which commit was actually reviewed rather than trusting the green check: `gh api repos/<owner>/<repo>/pulls/<PR#>/reviews --jq '.[] | select(.user.login=="coderabbitai[bot]") | "\(.submitted_at) \(.state) on \(.commit_id[0:8])"'` — the newest entry must name the head that was **genuinely** reviewed (a pause or rate-limit acknowledgement arrives as an empty-body review and is not one). Commits pushed after that are covered by the scoped CLI pass above, not by requesting another GitHub review.
- **Expect several rounds on one thread, each narrower than the last.** On #742 the bot re-raised the same defect class four times as the fix tightened (custom identifier excluded from features -> also guard `normalize()` -> also guard `impute_missing()` -> also guard when feature selection later drops the column). Each round was a real hole. Read the new comment as a *different* case, not a repeat, before replying "already fixed".

Skipping this is how a PR ends up with an unfixed bug shipped to main and a follow-up "fix(...): address CodeRabbit findings from #N" PR. Don't do this. If the user says "merge it", check the above first; if anything is open, surface it and ask.

### GitHub Action
Comment `@claude add to CLAUDE.md: [the pattern/issue]` on PRs to auto-update this file.

### Permissions Setup

**Use `/permissions` instead of `--dangerously-skip-permissions`**

Pre-allow safe commands to avoid permission prompts without giving unlimited access.

**Team-shared permissions in `.claude/settings.json` (checked into git):**
```json
{
  "permissions": {
    "allow": [
      "Bash(pytest:*)",
      "Bash(ruff check:*)",
      "Bash(mypy:*)",
      "Bash(git add:*)",
      "Bash(git commit:*)",
      "Bash(git push:*)",
      "Bash(streamlit run:*)",
      "Bash(pkill:*)",
      "Skill(verify)",
      "Skill(verify-app)",
      "Skill(simplify)",
      "Skill(commit-push-pr)",
      "WebSearch",
      "WebFetch(domain:github.com)"
    ]
  }
}
```

**Personal overrides in `.claude/settings.local.json` (gitignored):**
- Add personal paths, experimental commands, or one-off approvals
- This file is in `.gitignore` and not shared with the team
- Merges with team settings

**Why this pattern:**
- `.claude/settings.json` - Team shares safe baseline (everyone gets same setup)
- `.claude/settings.local.json` - Personal overrides (not tracked in git)
- New team members get sensible defaults immediately
- No permission prompts for common safe commands
- Scoped access (specific allowlist, not `--dangerously-skip-permissions`)

### Auto-Formatting Hooks

**Use PostToolUse hooks to auto-format code after edits**

PostToolUse hooks run automatically after Claude uses tools like Edit or Write. This catches formatting issues before CI, preventing "linting failed" errors.

**Auto-format configuration in `.claude/settings.json`:**
```json
{
  "hooks": {
    "PostToolUse": [
      {
        "matcher": "Edit|Write",
        "hooks": [
          {
            "type": "command",
            "command": "python3 \"$CLAUDE_PROJECT_DIR/.claude/hooks/auto_format.py\"",
            "timeout": 30
          }
        ]
      }
    ]
  }
}
```

**How it works:**
1. Claude edits a file using Edit or Write tool
2. Hook detects it's a Python file (`.py` extension)
3. Runs `ruff format` automatically on the file
4. Formatting happens silently - no manual intervention needed
5. Next git commit has properly formatted code

**Benefits:**
- Catches formatting issues immediately (not in CI later)
- No manual `ruff format` commands needed
- Team consistency - everyone's code auto-formats
- Prevents "linting failed" CI errors

**Why this is better than manual formatting:**
- Claude generates 90% correct code
- Hooks handle the last 10% (spacing, line length, etc.)
- No failed CI runs due to formatting
- Developers never think about formatting

**Note:** Hook uses `|| true` to silently ignore errors (e.g., if ruff not installed). Add `Bash(ruff format:*)` to permissions.

---

## Known Issues

<!-- Add issues as discovered. Use @claude on PRs to auto-add. -->

### Cellpose 3 Environment Activation
CP3 subprocess may fail if conda not in PATH. Use full path to environment.
**File**: `bfs2/preprocessing/denoise.py`

### Z-attenuation on Large Volumes
OOM errors on volumes >10GB. Process in chunks or use CPU mode.
**File**: `bfs2/preprocessing/z_attenuation.py`

### Per-plane acquisition times: nominal interval is NOT what the run did
The interval in file metadata (ND2 `TimeLoop.dPeriod`, CZI `Interval/Increment`) is what the acquisition was *configured* with. When a stack takes longer than the period, the software starts the next timepoint late and keeps advertising the configured value — so `time_interval_ms` overstates temporal resolution on any run that fell behind. Measure instead: `bfs profile-timing <file|dir>`.
- **ND2** per-frame times live in `CustomData|AcqTimesCache!` (float64 ms, one per frame, trim to `sequence_count` — the tail is zeroed on a run stopped early). `RemoteND2Reader.frame_times_ms()`.
- **CZI** carries two records: the `TimeStamps` (`CZTIMS`) attachment (one read at any file size) and `METADATA/Tags/AcquisitionTime` in each subblock. **Read the attachment first** — a stamp per subblock costs a range request each (398,898 for a 929 GB lattice file, which never finished a single file in 11 min over S3) and is only the fallback for a stamp count that maps onto nothing. **The fallback samples the first subblock of each timepoint**, not all of them: intervals need each stack's start, not every plane's time, which took that file to 7.7 s at the cost of stack durations (reported zero). **`pylibczirw` cannot reach either** — it exposes subblock *coordinates* (`EnumerateSubBlocks`) but no subblock metadata and no attachments, and `aicspylibczi` (which can) is the GPL opt-in extra. `bfs2/io/czi_timing.py` therefore walks the ZISRAW segments directly.
- The CZTIMS attachment is a bare array of seconds with **no coordinates**, so only two counts map unambiguously: one stamp per subblock (file order = acquisition order) or one per timepoint in a single-scene file. Refuse any other count — a wrong mapping produces plausible intervals attributed to the wrong timepoints, which nothing downstream can detect.
- A wrong offset in that walk does **not** raise, it returns neighbouring bytes. Test against a file libCZI itself wrote (`pylibCZIrw.czi.create_czi`) and assert the computed metadata offset + `metadata_size` lands exactly on the pixel data — `tests/test_io_czi_timing.py`.

### Local `/verify` vs CI Linting
Local `/verify` checks both `bfs2/` and `tests/` directories. CI only checks `bfs2/` (intentional - production code quality gate). This is **GOOD**: catch all issues locally before pushing to save CI runner costs. Always run `/verify` before `/commit-push-pr`.
**Files**: `.claude/commands/verify.md` (line 34), `.github/workflows/test.yml` (line 60)

---

## Updating This File

**Rule**: Anytime Claude does something wrong, add it immediately.

```bash
# Edit CLAUDE.md, then:
git add CLAUDE.md
git commit -m "docs: update CLAUDE.md - <what you added>"
git push
```

**Or use GitHub action**: `@claude add to CLAUDE.md: [pattern/issue]` on PRs

**When to update**:
- Claude over-engineered something
- Claude ignored a pattern
- Wrong assumption made
- Discovered a gotcha
- Found a workaround
- Team convention agreed

**Keep it concise** - ~2.5k tokens. Focus on BFS2-specific patterns, not general advice.
