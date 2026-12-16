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

**Use the LSP tool (pyright) over Grep/Glob** for definitions (`goToDefinition`), usages
(`findReferences`), call graphs (`incomingCalls`/`outgoingCalls`), symbols (`documentSymbol`) and types
(`hover`) — it runs locally and saves tokens.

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

## Area lessons — nested CLAUDE.md files (read the one for the area you touch)
The detailed lessons live next to their code. Claude Code loads a nested `CLAUDE.md` automatically
when it reads files under that directory; read it explicitly before planning a change there.

**`.github/CLAUDE.md` — PR process. Read before opening, updating or merging any PR.**
- Never merge with failing checks or unresolved CodeRabbit threads; a rate-limited CodeRabbit check
  that reads "pass" is not a review. Run the CodeRabbit CLI before every push; one GitHub review per
  PR, fix commits are verified with the CLI. Fill the PR template's five core sections.

**`.github/workflows/CLAUDE.md` — CI, runners, releases**
- A dependency-sync bot push runs no Tests and moves every pin: read the whole diff, run the CI marker set.
- Docker: never delete `testing/` dirs; torch from the lockfile's PyTorch index; WSL GPU smoke-test recipe.
- A red "All Checks Passed" on a superseded head is usually a cancellation. Windows `WinError 5` is Defender.
- Hung xdist: the stuck worker is the silent one — get a stack (`faulthandler_timeout`), don't read the tail.
- Self-hosted runners are the single-GPU 32-thread RTX 5090 box: `WINDOWS_GPU_DEVICES=0`, fresh-OS traps,
  benchmark from ext4 only, recovering a release merge that started no runs.
- A `!` or `BREAKING CHANGE:` anywhere in a PR cuts a MAJOR release. Workflow/Actions bump etiquette.

**`.github/scripts/CLAUDE.md` — AllenCell mirror sync** (personal repo is canonical; never merge bot
PRs on the mirror; `NEVER_SYNC_RE` lives in five places; failures must land in `ERRORS`).

**`tests/CLAUDE.md`**
- The local env is NOT the CI env (pandas 3 / Streamlit pins): build a `requirements-ci.txt` venv for big PRs.
- A regression test must fail on the pre-fix tree — run it there first.
- Codecov patch gate vs CI-absent deps: extract testable helpers; `pytest.importorskip` for optional deps.

**`install/CLAUDE.md`**
- `[tool.uv]` overrides do not reach the bundled installer (GPL PyQt6 leak) — pass `--overrides`.
- `.bat` parse-state rules (quote counts, orphan `)`), installer version resource and signing,
  default-encoding file I/O (fix the writer).

**`bfs2/CLAUDE.md` (whole package)**
- A new `bfs` subcommand needs a wrapper on `CSVParityBFS2CLI`; check it from the repo root with
  `python -m bfs2.cli <cmd> -- --help` (the `bfs` script may import another checkout).
- numpy dtype promotion traps (`min_scalar_type`, per-file dtype, unsafe slice assignment).
- Near-twin classes: trace the object the consumer holds, not the name.
- mypy is blocking: never re-add a disabled code or an override; one name, one type; `as_literal`.
- Benchmark/scaling traps (WSL `expandable_segments`, Windows mmap scratch, BigTIFF, enum validation).

**`bfs2/tracking/CLAUDE.md`**
- Corrective passes: plan every gate from pass 1, apply all in ONE re-track; key plans on `(timepoint, label_id)`.
- Score a detector over whole frames, not the cases a reviewer named; a self-judging pass is a last resort.
- The sliding-window tracker leaves `avg_diameter` unset ON PURPOSE (setting it regressed Figure 5).
- Relabeling big volumes: narrow LUT dtype, no `np.unique` for a max, preserve the source codec.
- Parity tests must cover the whole `_TRACKING_TUNING_PARAMS` family with non-default values.

**`bfs2/segmentation/CLAUDE.md`** — Cellpose 4 takes `pretrained_model=`, never `model_type=`; four silent
lattice defects (deleted `seg_method` key, bf16 TensorRT, cuBLAS warmup in every Streamlit entry script, flat layouts); TensorRT 11 is
strongly typed (precision at ONNX export, fp32 islands, profile the engine).

**`bfs2/training/CLAUDE.md`** — Windows (Blackwell and Ada): warm PyTorch cuBLAS before the first CuPy import.

**`bfs2/preprocessing/CLAUDE.md`** — Cellpose 3 denoise is CPU/GIL-bound; `tile=False` is ignored; the GPU
tiler is not bit-identical (never switch mid-timelapse).

**`bfs2/features/CLAUDE.md`** — one CuPy default memory pool, free temporaries before `free_all_blocks()`;
opt-in-by-emptiness params must be empty at every layer.

**`bfs2/postprocessing/CLAUDE.md`** — nvCOMP rejects buffers >= 2 GiB; chunk shape decides read speed;
concatenated zstd frames are not portable; Windows unbuffered writes; one process per GPU.

**`bfs2/io/CLAUDE.md`** — unmatched TIFF filenames collapse to one timepoint; a measured quantity defaults to
`None`, never a plausible value; CZI exposure is ns and the objective is the detection one; timing lives in
raw CZIs; `TiffTag.overwrite` appends; curate `formats.py` (`.ome.tif` suffix trap, transitive GPL);
libCZI's curl stream resets SIGPIPE on every remote read (silent process death).

**`bfs2/visualization/CLAUDE.md`** — napari layers load lazily (Dask, `cache=True`); annotator build marker;
never `setModel()` on a magicgui `Table`; napari's reader ignores OME `PhysicalSize`; napari under WSL
needs `GALLIUM_DRIVER=d3d12` or it renders on the CPU.

**`bfs2/ui/CLAUDE.md`** — cross-page actions read SAVED params (`widgets_offscreen`, `get_widget_param`);
long stages run as background jobs (no `st.*` in workers); GUI requests come from the shared mapper;
validate widget state against options; `anisotropy_ratio` is derived; never filter by a CSV key a page
widget owns; separate picker display from conversion targets.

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

### Line Endings (CRITICAL - Windows Development)
- **ALWAYS use LF (Linux) line endings** - never CRLF (Windows)
- This repo uses LF even though developed on Windows
- Git is configured to prevent CRLF issues (see `.gitattributes`)
- **NEVER write files that cause "CRLF will be replaced by LF" warnings**
- If you see this warning, you've created a 100k+ line diff touching every file
- Use `git config core.autocrlf input` to prevent this
- All text files must use LF (`\n`), not CRLF (`\r\n`)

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

### Review Checklist
- [ ] Typed request/result pattern
- [ ] Uses `xp` not `np`
- [ ] Context variables for logging
- [ ] No over-engineering
- [ ] No backwards-compatibility hacks
- [ ] Tests if needed (not always)

### GitHub Action
Comment `@claude add to CLAUDE.md: [the pattern/issue]` on PRs to auto-update this file.

### Permissions and auto-format hook
- Team allowlist lives in `.claude/settings.json` (checked in); personal additions go in the gitignored
  `.claude/settings.local.json`. Prefer `/permissions` over `--dangerously-skip-permissions`.
- A PostToolUse hook (`.claude/hooks/auto_format.py`) runs `ruff format` on every Python file edited via
  Edit/Write, so formatting never fails CI. It ignores errors, e.g. when ruff is missing.

---

## Known Issues

<!-- Add issues as discovered. Use @claude on PRs to auto-add. -->

### Cellpose 3 Environment Activation
CP3 subprocess may fail if conda not in PATH. Use full path to environment.
**File**: `bfs2/preprocessing/denoise.py`

### Z-attenuation on Large Volumes
OOM errors on volumes >10GB. Process in chunks or use CPU mode.
**File**: `bfs2/preprocessing/z_attenuation.py`

### Local `/verify` vs CI Linting
Local `/verify` checks both `bfs2/` and `tests/` directories. CI only checks `bfs2/` (intentional - production code quality gate). This is **GOOD**: catch all issues locally before pushing to save CI runner costs. Always run `/verify` before `/commit-push-pr`.
**Files**: `.claude/commands/verify.md` (line 34), `.github/workflows/test.yml` (line 60)

---

## Updating This File

**Rule**: Anytime Claude does something wrong, add it immediately.

**Where it goes:** a lesson about one area goes, in full, into that area's nested `CLAUDE.md` (see "Area
lessons" above), plus ONE line in that index here. Only rules that apply to every session belong in this
root file. Keep the root under ~30k characters: Claude Code warns above 40k, and before the split this file
was 191k and loaded into every session whether relevant or not. A nested file over ~30k should split by
subdirectory the same way.

```bash
# Edit the nested CLAUDE.md (and the index line here), then commit on a docs/ branch:
git commit -m "docs: update CLAUDE.md - <what you added>"
```

**Or use GitHub action**: `@claude add to CLAUDE.md: [pattern/issue]` on PRs

**When to update**:
- Claude over-engineered something
- Claude ignored a pattern
- Wrong assumption made
- Discovered a gotcha
- Found a workaround
- Team convention agreed

**Keep it concise** — BFS2-specific patterns, not general advice.
