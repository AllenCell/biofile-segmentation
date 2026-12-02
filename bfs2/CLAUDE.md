# bfs2 package-wide lessons

Loaded by Claude Code when working on files under this directory. Moved verbatim from the
root `CLAUDE.md` (which keeps a one-line index of every section here). Same rules apply:
add a lesson here when Claude gets something wrong in this area.

## A new `bfs` subcommand needs a wrapper on `CSVParityBFS2CLI` — defining it on `BFS2CLI` is not enough
`bfs` dispatches through `BFS2Console(CSVParityBFS2CLI)`, which **composes** `BFS2CLI` (`self._base`) rather than inheriting it. **Fire routes only what `dir()` reports**, and `dir()` does not report names answered by `__getattr__` — so a command reachable only through that fallback dies with `ERROR: Could not consume arg: <command>`, even though the method, its docstring examples and `docs/cli.md` all shipped.
- This is not hypothetical and was not one command: `profile_timing` shipped unreachable in PR #655, and the same audit found `info`, `query`, `service` and `version` had been unreachable too — `bfs version` exited with the Fire error instead of printing a version. `__getattr__`'s docstring *claimed* to cover `info`/`version`, which was true for Python attribute access and false for Fire; trusting that comment is what produced the bug. It now says what it actually serves (shared helpers), and `UNROUTED_COMMANDS` is empty.
- **A test that does `BFS2CLI().my_command(...)` proves nothing about reachability** — it bypasses the console surface entirely. That is why 24 passing CLI tests and green CI still shipped an unreachable command. Assert through the console; `tests/test_cli_csv_parity.py::test_console_exposes_every_base_command_to_fire` now enforces it for every command with no exclusions.
- **Run the real entrypoint once before claiming a command works**: from the repo (or worktree) root, `python -m bfs2.cli <command> -- --help`. That goes through the same `main()` and console routing as the `bfs` script (an unroutable command fails with the same `Could not consume arg`), but imports the tree under test. Do NOT use the `bfs` script for this: it imports `bfs2` from its own environment, which may be an editable install of a different clone (see "`import bfs2` can resolve to a DIFFERENT checkout" in the root `CLAUDE.md`). Fire's help flag needs the `--` separator; `<command> --help` passes `help` to the command as an argument. If the CLI is too heavy to import in the sandbox, confirm the routing rule directly — `fire.Fire(obj, command=["<name>"])` refuses a `__getattr__`-only delegate and routes an explicitly defined one.

## numpy dtype promotion — two traps that silently double memory or lose labels
- **`np.min_scalar_type()` returns an UNSIGNED dtype for every non-negative integer** (it is signed
  only for negatives, float for floats), and label ids are always non-negative — so folding it into
  `np.result_type()` widens signed arrays that never overflow:
  `result_type(int16, int16, min_scalar_type(300))` is **int32**, and
  `result_type(int64, min_scalar_type(2**32+7))` is **float64** — an integer label array turned into
  floats. Widen only when the natural dtype cannot hold the value, and never let promotion reach a
  float (`result_type(int64, uint64)` is **float64** by itself, and so is widening int64 for an id
  past 2^63 through `min_scalar_type`):
  ```python
  dtype = np.result_type(a.dtype, b.dtype)
  if dtype.kind not in "iu":  # int64 + uint64 promotes to float64
      raise TypeError(f"{a.dtype} + {b.dtype} promotes to {dtype}; label ids must stay integer")
  if max_id > np.iinfo(dtype).max:
      wider = [d for d in (np.dtype(f"{dtype.kind}{n}") for n in (2, 4, 8))
               if d.itemsize > dtype.itemsize and max_id <= np.iinfo(d).max]
      if not wider and max_id <= np.iinfo(np.uint64).max:
          wider = [np.dtype(np.uint64)]  # signed input, id past int64 max: only uint64 holds it
      if not wider:
          raise OverflowError(f"label id {max_id} fits no integer dtype")
      dtype = wider[0]
  ```
  Checked: int16+int16/300 stays int16; /70000 -> int32; int64/2^32+7 stays int64; uint16/70000 ->
  uint32; int64/2^63+1 -> uint64; int64+uint64 -> TypeError; uint64/2^64 -> OverflowError.
- **A per-file property must be promoted across ALL files, never read from file 0.**
  `omezarr_converter` took the output dtype from the first TIFF, so a tracked-mask series that starts
  uint16 (ids still under 65535) and becomes uint32 later published a uint16 store and wrapped every
  later id back to zero. `visualization/dask_loaders._stack_metadata` already had this right
  (`np.promote_types` over every file); copy that. Read `tf.pages[0].dtype`, not
  `get_tiff_metadata()` — the latter walks all 996 IFDs (2.0 s vs 12 ms per real lattice file).
- **numpy slice assignment casts UNSAFELY and silently**: `a[box] = wider` wraps without raising, so a
  widened crop written back into a caller's fixed-dtype volume deletes objects
  (`65536 -> 0`). Promote the destination first.

## Benchmark and scaling sessions, 2026-09-28 to 10-06: traps that each cost hours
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

## Near-Twin Classes — trace the object, not the name (CRITICAL)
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

## Typing — the patterns that produced 454 suppressed mypy errors (CRITICAL)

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
