# BFS2 Codebase Remediation Plan

**Date:** 2026-08-04 · **Empirical verification pass:** 2026-08-05 (§1a, §3a)
**Commit audited:** `47d7c459` (branch `main`, clean tree)
**Supersedes/complements:** PR #577 audit report (`docs/`, report-only, 596 lines, no code change)

---

## 1. Method, coverage, and limits

**Method.** Two inputs were combined:

1. **Re-verification of PR #577.** All 34 findings from the 2026-07-25 audit were re-opened
   against HEAD `47d7c459` (14 commits newer than the tree #577 was written against). Every
   cited line was re-read; every count was re-measured with the tool the audit claimed to use.
2. **A fresh adversarial multi-agent sweep.** Independent per-subsystem sweeps
   (preproc-seg, track-feat, io-config, ui-viz, svc-cli) produced candidate findings, each of
   which was then handed to a refutation pass whose job was to kill it. Only findings that
   survived refutation appear here — 35 new findings.

**What was verified for this document.** Every `file:line` quoted in §3 was opened and read at
`47d7c459`. Three claims were reproduced empirically rather than read in the first draft (a much
larger empirical pass followed — see **§1a**):

- Python Fire discards a command's return value as an exit status
  (`fire 0.7.1`: a command printing the batch failure summary and returning `1` exits `0`) — **confirmed**.
- Dask does not validate `from_delayed(shape=...)` against the delayed value's real shape
  (declared `(3,3,4,4)` from chunks of true Z-depth 3/5/3: `s[1,2].compute()` succeeds, a full
  `s.compute()` raises `ValueError: could not broadcast input array from shape (1,5,4,4)`) — **confirmed, with a
  correction to the reported symptom (see N25).**
- `torch._C._CudaDeviceProperties` exposes `total_memory`, not `total_mem` — **confirmed** (torch 2.12.0+cu132).

### 1a. Empirical verification pass (2026-08-05)

**This supersedes the "nothing was executed" limits of the first draft.** After the read-only
draft was written, **32 of the 69 findings were probed by running code** — the production symbols
imported from `bfs2.*`, never reimplemented — on:

- 2x NVIDIA RTX PRO 5000 Blackwell (48 GB each), driver 610.47
- torch 2.12.0+cu132, cupy 14.1.1, `torch.cuda.is_available() == True`, zarr-python 3.2.1,
  streamlit 1.58.0, cellpose 4.2.1.1, fire 0.7.1
- repo at `47d7c459`, working tree untouched (all probes live outside the repo)

**Result: 32 probed, 32 CONFIRMED, 0 REFUTED, 0 partial, 0 blocked.** Every probed defect
reproduced. The probes also produced 14 substantive *corrections* to mechanism, scope or severity
(§3a) — the claims survived, several of the impact framings did not.

**11 of the 32 probes executed real GPU work** (N03, N04, N07, N08, N09, N10, N15, N29, N30, N32,
C23), each kept under 2 GB of VRAM.

**What is still read-only.** 37 findings were not probed: C1, C2, C4–C11, C17–C22, C24–C34, N05,
N11, N14, N17, N28, N31, N33, N34, N35. Their evidence remains "line opened and read". The
per-finding `Emp.` column in §3 says which is which — do not read a blank cell as agreement.

**Still true after the empirical pass — what was NOT done:**

- **No test suite was executed.** Not `pytest`, not a single test. No claim here rests on a
  passing or failing test, and no estimate of "will this break tests" is evidence-based.
- **No pipeline was run on real data.** No `.nd2`, no plate, no multi-scene project. Probes used
  synthetic volumes (typically `(8,64,64)` to `(64,512,512)`) and synthetic project trees built to
  match the layout `raw_extraction.py:314-318` writes. Findings whose *severity* depends on real
  acquisition scale (N01, N14, N31) are still estimates.
- **No Streamlit app was launched** and no napari session opened. The UI findings (N20–N24, N27)
  were probed by importing the page modules and driving the real functions with `st` swapped for a
  call recorder and a fake napari viewer — that verifies the functions, not the rendered app.
  `/verify-app` is still required for phase 10.
- **The REST service was never started as a server.** C3 and C12 were probed in-process with
  `fastapi.testclient.TestClient` against the real `create_app()`; no port was bound and no live
  service was contacted.
- **Runtime cost figures are measured only where a probe exists.** Timings for N04, N09, N10,
  N13, N19, N24, C23 are real wall-clock numbers from this box. Every other "GB / minutes /
  x-fold" figure in §3 is still arithmetic from shapes and loop structure.
- **Counts are scoped.** Ruff counts below are `bfs2/` only unless stated; the #577 audit mixed
  `bfs2/` and `bfs2/ + scripts/` scopes, which explains most apparent drift.

### How each finding was verified

Every probe script, plus its captured stdout, is under:

```
/tmp/claude-1000/-mnt-c-dev-BFS2-main-source-BFS/5bed472f-dada-41fc-8d61-65355391223f/scratchpad/probes/
    seg-gpu/    N01 N02 N03 N04
    feat-gpu/   N06 N07 N08 N13 C23
    track-gpu/  N09 N10 N12 N32
    zarr-io/    N15 N16 N18 N19 N25 N26
    ui-viz/     N20 N21 N22 N23 N24 N27
    cli-svc/    N29 N30 C3 C12 C13 C14 C15
```

Naming is `probe_<ID>.py` / `<id>_<topic>.py`; multi-part investigations carry a `_b`/`_c` suffix.
These are a **scratch directory, not an artifact** — they are not checked in and will not survive
the machine. If a fix PR needs the evidence, port the relevant probe into `tests/` as a regression
test (that is the recommended shape for N03, N15, N16, N29, C3, C12, C13, C15).

The mypy figures in §4 phase 13 were produced by running
`mypy bfs2/ --enable-error-code <code>` in this session; the totals are reproducible.

---

## 2. Relationship to PR #577

### Re-triage result

| Outcome at `47d7c459` | Count |
|---|---|
| Still present, severity unchanged | 28 |
| Still present, **severity downgraded** on re-reading (C7, C14, C21, C22, C34) | 5 |
| **Not reproducible — wrong when written** (C16) | 1 |
| Fixed since #577 was written | **0** |

Zero of the 34 findings were remediated in the 14 intervening commits. The audit's *evidence*
is therefore overwhelmingly sound: 33 of 34 conditions still exist, most at byte-identical line
numbers.

Its *analysis* is weaker in five specific places, all of which overstate impact:

- **C16** (`path_utils.py:590`, "string method on a Path renames files") is **false**, and was
  false when written. `path_utils.py:573` (`parts = [str(p) for p in parts if p]`) coerces every
  element to `str` before the cited line can run. The mypy `call-arg` error that seeded the
  finding is a false positive — mypy keeps the declared `*parts: str | Path` type after the list
  rebinding. Verified byte-identical in the audited tree via `git show 7e49162`.
- **C7** (`exec(compile(...))` patch) — the stated failure ("wrong numbers, no error") is wrong.
  The patch is only reached after a runtime probe proves the upstream function *raises*
  (`cp_measure_wrapper.py:134-136`), so a pattern miss yields **missing** intensity columns with
  a warning, not corrupted ones. Medium → Low.
- **C14** (denoise accumulator arity) — the branch is **unreachable**. Both bad call sites sit
  under the `else` of `if args.threaded:`, and `--threaded` is a `store_true` with `default=True`
  and no `--no-threaded` counterpart anywhere in the tree. High → Low.
- **C21** (`subprocess.run` without `check=`) — 8 of 9 sites check `returncode` explicitly one or
  two lines later. Only `tools/process_and_train.py:733` is genuinely unchecked. High/Med → Low.
- **C22** (file handles without a context manager) — all 10 sites have an explicit close path
  (`finally`, `__exit__`, a drained handle list, or a documented ownership handoff). The stated
  `EMFILE` scenario cannot occur at any of them. Medium → Low (stylistic).

Two headline numbers also do not reproduce: **C32** ("156 unused `noqa`") yields 12 under the
audit's own stated command, 138 under the project's shipped ruff config, and 164 (= the total
number of `noqa` comments in the tree, i.e. a meaningless measurement) with `RUF100` selected
alone. **C25**'s parenthetical "1555 prints repo-wide" does not reproduce either, though its
load-bearing figure (198 in core packages) is exact.

### Recommendation: **merge #577 after edits.**

Not "as-is", and not "supersede".

- **Not supersede.** 33/34 conditions are live and the report carries 596 lines of file:line
  evidence that this plan deliberately does not duplicate. Discarding it to land a plan-only doc
  loses the corpus and gains nothing — it is a docs-only file with zero merge risk.
- **Not as-is.** Merging would put five materially wrong impact claims into `main` as a permanent
  reference, one of them (C16) describing a filesystem-renaming bug that cannot happen. The next
  reader would spend hours on it. A wrong audit finding is more expensive than a missing one,
  because it is acted on.
- **Therefore: edit, then merge.** The edit is bounded and mechanical — roughly a 60-line diff:
  1. Delete C16 entirely (or restate it as "mypy false positive; keep the `str()` coercion").
  2. Rewrite the failure scenario for C7; downgrade to Low.
  3. Add the unreachability note to C14; downgrade to Low.
  4. Downgrade C21 and C22, naming `process_and_train.py:733` as the single real C21 site.
  5. Restate C32 as "12 `noqa` directives are unused even under `--select ALL`"; drop 156.
  6. Refresh the drifted counts and add a one-line header noting re-verification at `47d7c459`
     (BLE001 983→967, S110+S112 200→201, B905 93→96, C901 396→406, PLR0915 302→313,
     mypy 597→**887 in 94 files** — the 612/78 figure does not reproduce; see phase 13,
     PLC0415 1793→1808). Note that none of these represent remediation.
  7. Add a pointer to this document as the actionable successor.

This plan is the execution vehicle; #577 (edited) remains the evidence record.

---

## 3. Findings

**ID scheme:** `C##` = carried from #577 (number matches its finding number). `N##` = new in this
sweep. **Status** column: `carried` / `new`.

**`Emp.` column — empirical status after the 2026-08-05 probe pass (§1a):**

| Value | Meaning |
|---|---|
| **CONFIRMED** | A probe was executed and the defect reproduced. Real output captured. |
| **REFUTED** | A probe was executed and the claim is wrong. Moved to §5; **zero this round.** |
| **PARTIAL** | Reproduced in part only. **Zero this round.** |
| **BLOCKED** | Needs a real acquisition/dataset to decide. **Zero this round.** |
| *not probed* | Read-verified only. Not evidence of correctness *or* of the defect. |

`Sev` shows `plan → empirical` where the probe changed the severity.

### Critical

| ID | Title | file:line | Sev | Emp. | Status | One-line fix |
|---|---|---|---|---|---|---|
| C1 | REST API has no authentication on any of 19 non-health routes | `bfs2/service/app.py:586` | Critical | not probed | carried | Add an `APIKeyHeader`/bearer dependency to `create_app` and attach it to every non-`/health` route. |
| C2 | Unauthenticated arbitrary filesystem read/write via unconfined path fields | `bfs2/service/app.py:123` | Critical | not probed | carried | Apply the confinement pattern that already exists at `app.py:814-819` (`resolve()` + `relative_to(project_root)` → 403) to all six pipeline endpoints. |
| C3 | SQL injection: `run_id` interpolated into a `FROM` clause at 10 sites, reachable from two routes | `bfs2/analytics/query.py:271` | High → **Critical** | **CONFIRMED** | carried | Validate `run_id` with the existing `_VALID_IDENTIFIER` (`query.py:56`) at every interpolation site. |

**C3 was promoted High → Critical by the probe.** It is not theoretical: a real `DROP TABLE`
executed against a real DuckDB catalog, a `UNION ALL` payload exfiltrated another table's rows,
and the attacker-controlled `run_id` survived FastAPI percent-decoding to return the injected
query's result as HTTP 200 (`{"columns":["owned"],"data":[{"owned":1337}]}`). All 10 interpolation
sites confirmed. See §3a.

### High

| ID | Title | file:line | Sev | Emp. | Status | One-line fix |
|---|---|---|---|---|---|---|
| N29 | `bfs batch` (and **17** other commands) always exit 0, even when every file failed | `bfs2/cli_entry.py:599` | High | **CONFIRMED** | new | `rc = fire.Fire(BFS2Console); sys.exit(rc if isinstance(rc, int) else 0)`. |
| N15 | OME-Zarr: an unreadable TIFF is dropped, leaving an unwritten chunk that reads back as zeros while conversion reports success | `bfs2/postprocessing/omezarr_converter.py:722` | High | **CONFIRMED** | new | Raise after the pipeline drains when `read_errors` is non-empty, matching `_mmap_store_direct:468-471`. |
| C12 | `/api/v1/pipeline` is broken on every call (7 kwargs `PipelineRequest` does not accept) | `bfs2/service/app.py:398` | High | **CONFIRMED** | carried | Build the nested `preprocess`/`segmentation`/`tracking`/`features` sub-requests the dataclass actually declares. |
| C13 | Classifier training path always raises `TypeError`; `train()`/`save()` do not exist either | `bfs2/api.py:2145` | High | **CONFIRMED** | carried | Construct `BatchClassifier(trainer=ClassifierTrainer(...))` and route training through `ClassifierTrainer`. |
| C15 | Five wrong-arity **call sites** (17 bad kwargs) in the public `segmentation.steps` API; the ROI one is swallowed as "no ROI found" | `bfs2/segmentation/steps.py:293` | High | **CONFIRMED** | carried | Fix the keyword names; narrow the `except Exception` at `:325` so a `TypeError` is never disguised. |
| C23 | Per-object `mask == id` full-volume scans at **20** sites (not 8) | `bfs2/features/cp_measure_gpu/measureobjectintensity.py:95` | High | **CONFIRMED** | carried | Use the in-tree `bincount`/`gpu_label_reductions` path (`features/gpu_measurements.py:162`). **Re-scoped — see §3a.** |
| C18 | 201 handlers discard the exception entirely (186 `S110` + 15 `S112`); 111 in core data paths | `bfs2/` (ruff `S110`,`S112`) | High | not probed | carried | Do not sweep blindly — narrow only where a finding proves harm; enable `S110`/`S112` on new code. |
| C19 | 967 blind `except Exception` handlers; `BLE001` not enabled in ruff config | `pyproject.toml:409` | High | not probed | carried | Same: targeted narrowing, then enable `BLE` for `bfs2/service/` and `bfs2/segmentation/` first. |
| C20 | 96 `zip()` without `strict=`, explicitly ignored by config | `pyproject.toml:416` | High | not probed | carried | Remove the `B905` ignore; fix the 96 sites (worst file is `preprocessing/channel_alignment.py`, 9). |
| C26 | mypy configured to a near-no-op: 18 error codes disabled, `disallow_untyped_defs = false` | `pyproject.toml:438` | High | **measured** | carried | Staged re-enable of **all 18** codes — see §4 phase 13. `call-arg` is 27 errors in 4 files, not 29 in 6. |

### Medium

| ID | Title | file:line | Sev | Emp. | Status | One-line fix |
|---|---|---|---|---|---|---|
| N01 | `norm3D` (`seg_flow_norm3d`/`seg_stitch_norm3d`) silently ignored on every production segmentation preprocess | `bfs2/segmentation/percentile_stretch.py:338` | Medium | **CONFIRMED** | new | Honour `norm3D=False` in the `percentile_values is not None` branch (per-Z stretch), or reject the combination instead of dropping it. **Fix direction corrected — see §3a.** |
| N03 | GPU fragment fixer reads the pre-modification host slice while writing the live device slice — GPU and CPU emit different masks | `bfs2/segmentation/postprocessing.py:497` | Low → **Medium** | **CONFIRMED** | new | Mirror each reassignment into a host `result_np` **immediately after every write**; extend the parity test to two reassigned labels in one slice. |
| N06 | Structure features silently fall back to a different timepoint's compartment mask | `bfs2/features/structure_features.py:76` | Medium | **CONFIRMED** | new | Return `None` when no candidate matches `tp`; log the timepoint and skip. |
| N07 | `get_radial_zernikes_gpu` reads Z and Y as the y/x axes on 3D masks — silently wrong Zernike values | `bfs2/features/cp_measure_gpu/measureobjectintensitydistribution.py:302` | Medium | **CONFIRMED** | new | Branch on `ndim`: use `coords[-2]`/`coords[-1]`, or raise `NotImplementedError` for 3D. |
| N12 | Outlier-step splitter ignores z anisotropy and only ever splits at the first outlier | `bfs2/tracking/outlier_splitter.py:85` | Medium | **CONFIRMED** | new | Add `z_scale` (as `plausibility_gates.py:75` does) and loop over all outlier indices. **Also use a robust scale (MAD) — see §3a.** |
| N14 | `RemoteND2Reader.read_frame` ignores `_channel_to_component` — GUI preview shows a different channel than the pipeline reads | `bfs2/io/remote_file_utils.py:2228` | Medium | not probed | new | Factor the 4-line lookup from `:2787-2793` into `_component_for_channel(c)` and call it from all five sites. |
| N16 | Pyramid generation crashes on thin-Z volumes (mean downsampler yields a zero-length Z axis) | `bfs2/postprocessing/omezarr_converter.py:1167` (not 1166) | Medium | **CONFIRMED** | new | Clamp the mean branch like the nearest branch — clamp the **trim** `zt`, not just the output length. |
| N18 | `post_sharding_enabled`/`post_shard_z_blocks` validated, threaded through five layers, then never applied — the feature is inert | `bfs2/postprocessing/omezarr_converter.py:3592` | Medium | **CONFIRMED** | new | Pass `shards=` to the three `create_zarr_array` calls and forward both kwargs to `_generate_pyramid_levels`; reject sharding for the raw-chunk direct-write paths. **`create_zarr_array` itself is also broken — see §3a.** |
| N20 | Streamlit cache-busting mtime token is named `_mtime_token`, so it never enters the cache key — stale tracking/feature data served | `bfs2/ui/streamlit_app/pages/visualize.py:2646` | Medium | **CONFIRMED** | new | Rename to `mtime_token` in all four functions (`visualize.py:41,2646,2668`, `features.py:136`). |
| N21 | `run_export` always reports success; **5 of 6** export types emit `st.error` and `st.success` in the same run | `bfs2/ui/streamlit_app/pages/visualize.py:2825` | Medium | **CONFIRMED** | new | `rglob` instead of `glob`; gate `st.success` on `output_file.exists()`. |
| N23 | `find_image_files` reads an unsorted `subdirs[0]`, one level deep — **zero** files under the real layout | `bfs2/ui/streamlit_app/pages/visualize.py:2713` | Medium | **CONFIRMED** | new | Take the selected scene explicitly, `rglob`, filter to one channel, sort by parsed timepoint. |
| N24 | Contact-sheet export caches every (scene, timepoint) volume in an unbounded dict | `bfs2/visualization/contact_sheet.py:518` | Medium | **CONFIRMED** | new | Sorting is **not** sufficient — add eviction (keep one entry, or `perf_helpers.lru_put`). |
| N27 | Plugin overlay TIFs stacked positionally with no timepoint alignment; the writer skips failed timepoints | `bfs2/visualization/widgets.py:1361` | Medium | **CONFIRMED** | new | Reuse `validate_file_alignment` (as `napari_viewer.py:742` does), or write zero volumes for skipped timepoints. |
| N30 | Tuner scores a fully-failed stage run as a success (`"succeeded" in stdout` matches the *failure* summary) | `bfs2/tuning/runner.py:89` | Medium | **CONFIRMED** | new | `ok = proc.returncode == 0` (**only works after N29**), and `rmtree` each combo's scratch dir before `mkdir`. Also fix `--no-gpu` → `--gpu=False`. |
| N31 | Label-free oversampling resolves every stack's gold mask and predictions from one arbitrary project | `bfs2/training/labelfree_trainer.py:1466` | Medium | not probed | new | Resolve per pair (`pair.dataset_dir`), as `labelfree_seg_eval.py:526-531` and `labelfree_trainer.py:1294,1337` already do. |
| N34 | `DELETE /api/v1/jobs/{id}` reports "cancelled" but the job keeps running and later overwrites its own status to COMPLETED | `bfs2/service/app.py:577` | Medium | not probed | new | Wire `bfs2.utils.stop_flag` into the job handlers; guard the completion writes with `if job.status != CANCELLED`. |
| N09 | Per-nucleus scalar writes into CuPy arrays make track-statistics O(N) device round-trips | `bfs2/tracking/tracking_statistics.py:113` | Medium | **CONFIRMED** | new | Build the `(N,3)` array on the host, then one `xp.asarray`. **Measured 183x**; `use_gpu=True` is currently 103x slower than this function's own numpy path. |
| C4 | SQL guard is a denylist, not an allowlist (`ATTACH`, `read_csv`, `COPY`, `INTERSECT` absent) | `bfs2/analytics/query.py:42` | Medium | not probed | carried | Replace with an allowlist parse for the WHERE/ORDER BY fragments. |
| C5 | CORS allows all origins with credentials, with no production branch | `bfs2/service/app.py:543` | Medium | not probed | carried | Read allowed origins from config; default to `[]` outside development. |
| C6 | Pickle deserialisation of model and diagnostic artifacts (3 sites) | `bfs2/classification/classifier.py:496` | Medium | not probed | carried | Document the trust boundary; prefer a non-pickle format for the z-attenuation diagnostic blob. |
| C8 | CI: one mutable action ref (`@main`) plus ~10 tag-pinned third-party actions | `.github/workflows/docker.yml:44` | Medium | not probed | carried | Pin third-party actions to a commit SHA, starting with `jlumbroso/free-disk-space@main`. |
| C9 | No dependency or vulnerability scanning in any of the 20 workflows | `.github/workflows/` | Medium | not probed | carried | Add `pip-audit` (or `dependency-review-action`) to the Lint job. |
| C17 | **887** mypy errors suppressed by configuration (**94** files, 14 codes) — was reported as 612/78 | `pyproject.toml:438` | Medium | **measured** | carried | Same action as C26; this is the measurement, C26 is the cause. Full staged plan in §4 phase 13. |
| C24 | Naive `datetime.now()` in provenance records (115 `DTZ005`, 0 tz-aware in run manifests) | `bfs2/utils/run_logger.py:172` | Medium | not probed | carried | `datetime.now(timezone.utc)` in `run_logger.py` and `io/manifest.py:473` at minimum. |
| C25 | 198 `print()` calls in core packages bypass structured logging (148 in `preprocessing/`) | `bfs2/preprocessing/denoise_parallel.py:862` | Medium | not probed | carried | Convert non-subprocess-plumbing prints to `logger`; `segmentation/` is already clean. |
| C27 | Functions of extreme size/complexity (peak: `build_dash_app`, complexity 210, 852 statements) | `bfs2/ui/dashboard/app.py:2611` | Medium | not probed | carried | Do not big-bang refactor; extract only where a phase below already touches the function. |
| C28 | Pre-commit runs neither the type checker nor tests (both hooks commented out) | `.pre-commit-config.yaml:38` | Medium | not probed | carried | Re-enable the mypy hook once phase 13a-13b is green. |
| C29 | `pytest.ini` and `pyproject.toml` both configure pytest; `pytest.ini` wins, so `[tool.pytest.ini_options]` is dead config and the two already disagree | `pytest.ini:1` | Medium | not probed | carried | Delete `pytest.ini`, port its `addopts`/markers into `pyproject.toml`. |
| C30 | Every core dependency is an unbounded `>=` floor (zero `<` in the block) | `pyproject.toml:55` | Medium | not probed | carried | Add upper bounds for the ones that break on major bumps (`numpy`, `zarr`, `cellpose`). |

### Low

| ID | Title | file:line | Sev | Emp. | Status | One-line fix |
|---|---|---|---|---|---|---|
| N02 | `filter_objects` relabels via connected components, fusing every pair of touching nuclei | `bfs2/segmentation/steps.py:578` | Low | **CONFIRMED** | new | Do not relabel; LUT the surviving original ids (pattern at `orchestrator.py:1494-1501`). Also preserves ids, which it currently does not. |
| N04 | Neighbour pre-filter issues 18 `cp.roll`s per call instead of 6 | `bfs2/segmentation/postprocessing.py:688` | Low | **CONFIRMED** | new | Roll once on the single non-zero axis. **Bandwidth, not VRAM — see §3a.** |
| N05 | Whole first raw TIFF decompressed just to read two shape integers, once per scene | `bfs2/preprocessing/black_reference.py:1894` | Low | not probed | new | `with tifffile.TiffFile(...) as tf: tf.series[0].shape`. |
| N08 | `get_radial_distribution_gpu` builds a 2-axis mgrid and always raises on 3D; swallowed to a warning | `bfs2/features/cp_measure_gpu/measureobjectintensitydistribution.py:157` | Low | **CONFIRMED** | new | Add a 3D path or raise `NotImplementedError` so the wrapper reports "unsupported", not "failed". |
| N10 | `gpu_overlap_hungarian` syncs the device once per assignment inside the matching loop | `bfs2/tracking/iou_matching.py:478` | Low | **CONFIRMED** | new | Move the existing `cost_np = cp.asnumpy(cost_gpu)` (`:508`) above the loop. **Measured: 60% of the function's wall time.** |
| N11 | Skip-if-exists reads the whole features CSV with `DataFrame.iterrows()` | `bfs2/features/batch_processor.py:2448` | Low | not probed | new | `drop_duplicates()` then `set(zip(...))`. |
| N13 | Structure-instance ownership builds a dense `(n_inst x n_comp)` int64 matrix with `np.add.at` | `bfs2/features/structure_features.py:247` | Low | **CONFIRMED** | new | Sparse `np.unique(key, return_counts=True)` + segmented argmax. **A full-range `np.bincount` is equally dense — see §3a.** |
| N17 | `_generate_pyramid_levels` re-reads every source TIFF once per pyramid level | `bfs2/postprocessing/omezarr_converter.py:1156` | Low | not probed | new | Invert the loop nesting: read each `(t,c)` once, derive level k+1 from level k. |
| N19 | Mask dtype pre-scan reads every mask TIFF fully **twice over the mask set** just for min/max | `bfs2/postprocessing/omezarr_converter.py:3546` | Low | **CONFIRMED** | new | Reduce page by page, cache for the writer, and early-exit once `global_max >= 2**16`. **I/O cost, not a RAM blow-up — see §3a.** |
| N22 | Max-Projection export ignores every projection parameter the UI collects (mean/sum/std become max) | `bfs2/ui/streamlit_app/pages/visualize.py:2831` | Low | **CONFIRMED** | new | Dispatch on `params['proj_type']` and slice per `proj_z_range` — or delete the widgets. `proj_overlay_masks`/`proj_opacity` are ignored too. |
| N25 | `create_lazy_stack` declares the first file's shape for every timepoint; Dask does not validate | `bfs2/visualization/dask_loaders.py:161` | Low | **CONFIRMED** | new | Read every file's header and declare each chunk's true shape, or skip/raise on mismatch. |
| N26 | `get_tiff_metadata` returns a hardcoded fake `(101,1400,1640)/uint16` on any read failure | `bfs2/visualization/dask_loaders.py:119` | Low | **CONFIRMED** | new | Re-raise or return `None`; never invent dimensions. Also route the warning through `logger`, not `print`. |
| N28 | Contact-sheet crop performs a full-volume `mask == object_id` scan per record | `bfs2/visualization/contact_sheet.py:77` | Low | not probed | new | One `find_objects(mask)` per cached volume (as `plugin_spheroid_thickness.py:3517` already does). |
| N32 | `detect_gpus()` torch fallback reads a nonexistent `total_mem`, so every GPU reports "CUDA Device N" / 0 bytes | `bfs2/utils/gpu_scheduler.py:133` | Low | **CONFIRMED** | new | `total_memory`; split the two calls so one failure does not discard the other's result. |
| N33 | Every training volume fully decoded and cast to float32 just to read `.shape` for a report table | `bfs2/training/labelfree_trainer.py:1502` | Low | not probed | new | Read the shape from the TIFF header. |
| N35 | Pipeline job progress jumps to 1.0 then falls back to 0.1; tracking and features share one band | `bfs2/service/app.py:419` | Low | not probed | new | Sum the weights of stages strictly *before* the current one using an explicit ordered list. |
| C7 | `exec(compile(...))` monkeypatch gated on exact upstream source text | `bfs2/features/cp_measure_wrapper.py:165` | Low (was Med) | not probed | carried | Leave the patch; make the pattern-miss path fail loudly instead of degrading to missing columns. |
| C10 | Weak hashes (`sha1`/`md5`) at 6 cache-key sites | `bfs2/ui/streamlit_app/perf_helpers.py:139` | Low | not probed | carried | Add `usedforsecurity=False` (silences the scanner; not a vulnerability). |
| C11 | Service binds `0.0.0.0` by default | `bfs2/cli.py:3549` | Low | not probed | carried | Default to `127.0.0.1`. |
| C14 | Denoise statistics accumulator called with wrong arity (2 sites) | `bfs2/preprocessing/denoise_cp3_runner.py:2744` | Low (was High) | **CONFIRMED-UNREACHABLE** | carried | Pass `seen`. **Unreachability re-proved by probe** — `--threaded` is `store_true default=True`, argparse rejects every false spelling, nothing in the tree negates it. |
| C21 | `subprocess.run` without `check=` — 1 genuinely unchecked site of 9 | `bfs2/tools/process_and_train.py:733` | Low (was High) | not probed | carried | Check the return code of the beaker submit before `processed.append(project)`. |
| C22 | 10 `SIM115` sites — all have an explicit close path; stylistic only | `bfs2/io/remote_file_utils.py:677` | Low (was Med) | not probed | carried | Leave, or convert opportunistically. |
| C32 | Unused `noqa` directives — **12** under `--select ALL` (not 156; see §2) | `bfs2/preprocessing/channel_alignment.py:1017` | Low | not probed | carried | `ruff check --select RUF100 --fix` under the full ruleset. |
| C33 | 69 unused unpacked variables (`RUF059`, `bfs2/` scope) | `bfs2/cli.py:4856` | Low | not probed | carried | `--fix` where safe. |

> **N03 moved out of this table** to Medium (empirical upgrade: 261/300 random volumes diverged
> between the GPU and CPU implementations through the public entry point).

---

## 3a. Empirical corrections (2026-08-05)

Every probed claim survived. Fourteen *framings* did not — these change what the fix should be, or
how urgent it is. **Read this section before implementing any phase.**

| ID | Correction from running it |
|---|---|
| **N01** | The suggested fix is wrong as written. For the production input shape `(Z,Y,X)`, cellpose 4.2.1.1 `transforms.normalize_img` treats a 3D array as **YXC** (`if img_norm.ndim == 3 or norm3D:`), so `norm3D` never had an effect on 3D volumes in *either* branch. Honouring `norm3D=False` as a per-Z stretch would introduce behaviour no user has ever had — not restore lost behaviour. Rejecting the combination, or fixing the flag only for 4D input, is the lower-risk option. **Bonus defect, same branch:** `normalize=False` is *also* ignored when `percentile_values` is set (output bit-identical to `normalize=True`). Both `preprocess_flow_volume` and `preprocess_stitched_volume` always pass `percentile_values`, so the dead branch is taken on 100% of production preprocesses. |
| **N02** | Second defect in the same function: original ids are not preserved even when nothing fuses (`[5,9]` in → `[1,2]` out). **Blast radius is narrower than implied:** the only in-tree call site is `steps.py:706` inside `SegmentationPipeline.run`; production goes through `segmentation.orchestrator.run_segmentation_pipeline` (`api.py:561`), not this one. Note `bfs2/segmentation/__init__.py:238` lazily exports the **steps** `run_segmentation_pipeline`, shadowing the orchestrator's same-named function. |
| **N03** | Upgraded to Medium. The dominant term is the **connected-component source**, not the perimeter fallback: at 13 of 24 `(z,label)` calls the stale host slice already differed from the live device slice. So mirroring into a host `result_np` is necessary but **not sufficient unless it happens immediately after every `result_gpu[z][cc] = best_neighbor` write** — `labels_in_slice`, `label_mask` and the main-CC search all read it within the same `z` iteration. |
| **N04** | **Not a peak-VRAM problem.** The two no-op nested rolls are freed immediately; peak pool bytes are identical between the current and minimal versions (3.3x volume in both). The real cost is bandwidth/time: 18x the volume moved per call, ~1.9x on this function (60.5 ms → 32.2 ms on a 67 MB volume). Same label set out. |
| **N09** | The GPU path is **103x slower than this same function's `use_gpu=False` numpy path** (227 ms vs 2.20 ms at N=2000). `use_gpu=True` is a net pessimisation here today; the fix is 183x and bit-identical. |
| **N12** | The threshold is `median + k*std` of the same displacement array, so **outliers inflate their own threshold**: a 12-step track with two 300-unit teleports produces a threshold of 445.8 and *zero* splits. Any fix should adopt a robust scale (MAD) as well as looping over all outliers and adding `z_scale`. |
| **N13** | The plan's "single `np.bincount`" is not the fix — a full-range bincount is equally dense (128 MB in the measured case). A sparse `np.unique(key, return_counts=True)` + segmented argmax gives identical winners at 0.5 ms / 0.32 MB versus 70 ms / 128 MB (140x faster, 400x less memory). |
| **N15** | `validate_ome_zarr_metadata()` returns **clean** (`[]`) on the corrupted store, so nothing downstream flags it, and the missing chunk is indistinguishable from real data because `fill_value=0`. Scope: the swallow is confined to the **nvCOMP GPU** path; the CPU zstd branch and `_mmap_store_direct` both correctly re-raise. A *structurally valid but empty* TIFF takes a third route and fails later with `RuntimeError: Zstd decompression error`. |
| **N16** | Line is **1167**, not 1166. It fires on the **default auto-pyramid path** (`pyramid_levels=-1`, `min_yx=256`) for any realistic thin-Z intensity volume — no special parameters needed. Trigger is exactly `Z < 2**lvl_idx` on the `mean` branch; masks (`nearest`) already clamp and do not crash. The fix must clamp the **trim** `zt = (z//factor)*factor`, which is what produces the empty axis. |
| **N18** | Worse than claimed: **the suggested fix would not work either.** `create_zarr_array`'s sharding branch (`:2371-2387`) calls `Group.create_array(..., codecs=[ShardingCodec(...)])`, but zarr-python 3.2.1's `Group.create_array` has no `codecs` parameter — the `TypeError` is swallowed and logged as "ShardingCodec unavailable ... falling back to plain chunking". Rewrite it to the native `shards=` kwarg *and* wire `_convert_position_to_zarr`. |
| **N19** | **I/O cost, not RAM.** The loop rebinds `data` each iteration, so RSS holds one volume at a time (measured flat at +17 MB, not +134 MB). What it really costs is an extra full pass over every mask file: exactly 2.00x read amplification, with no early exit even when file 0 already proves the downcast impossible. |
| **N20** | Mitigation the plan missed: these caches carry `ttl=300`, so staleness self-heals after 5 minutes. The window is bounded, not permanent — keep it Medium, not High. |
| **N21** | Stronger than claimed: **five of six** export types emit `st.error(...)` *and* `st.success("Exported to: ...")` in the same run, because the exporters return early instead of raising. Gating `st.success` on `output_file.exists()` fixes all six. |
| **N23** | The dominant defect is **depth, not sorting**: against the real `preprocessed/<base>/<stem>_S<n>/` layout, `find_image_files` returns **0 files**. The unsorted-`iterdir` claim is separately true (3 of 6 trials had `iterdir[0] != sorted[0]`). Extra unlisted defect: no channel filtering — a 2-channel scene yields `C1,C0,C1,C0` interleaved into what callers treat as a time series. |
| **N24** | **Sorting alone does not help** — there is no eviction at all, so the fix must include the single-entry/LRU part. The memory is reclaimed on return (peak-RSS problem, not a leak), but it scales: a real `(60,2048,2048)` intensity+mask pair is ~1.5 GB per key. |
| **N25** | One extra silent-wrong-result path: `stack.max().compute()` **succeeds** and returns a plausible number on a ragged stack, because per-chunk reductions never materialise the declared shape. So aggregate statistics over a mis-declared stack come back with no error at all. |
| **N29** | The count is **18** `BFS2Console` methods, all annotated `-> int`, all discarded — not "20 other commands". The real entry point is `bfs = bfs2.cli:main` delegating to `bfs2.cli_entry.main`; `bfs2/cli.py:main` converts *exceptions* to exit 1 but never a returned status. |
| **N30** | Strictly downstream of N29 — `ok = proc.returncode == 0` only works **after** N29 lands. Incidental bug in the same function: `_default_stage_runner` emits `--no-gpu`, which Fire rejects (`unexpected keyword argument '_gpu'`); the working spelling is `--gpu=False`. |
| **N32** | The task list called this "N33"; the plan row is **N32** (`gpu_scheduler.py:133`). Plan `N33` is the unrelated `labelfree_trainer` TIFF-shape finding and remains not probed. Both routes into the fallback reproduce (torch-only install; cupy present but `getDeviceCount()` raising). Because name and memory share one `try`, the successful `get_device_name()` result is discarded too. |
| **C3** | Promoted to **Critical** — see §3 Critical. |
| **C14** | Unreachability re-proved by driving the real argparse config: `--no-threaded` does not exist, `--threaded=False` and `--threaded False` are both rejected by argparse, and nothing in the tree sets it false. Keep Low; do **not** add a negation flag. |
| **C15** | Read "five" as **five broken call sites** (`:293, :382, :392, :460, :473`) carrying **17** bad keyword arguments; site `:293` alone passes 5. Behaviour splits: `detect_roi` silently degrades (TypeError caught at `:325`, recorded only in `ROIResult.metadata['error']`, no log line, so every caller falls back to the full volume), while `preprocess_for_cellpose` and `run_cellpose_step` raise to the caller on both method branches. The module docstring's own example pipeline is non-functional end to end. |
| **C23** | Two corrections. (a) **20 sites, not 8.** (b) **Re-scope:** the two cited `postprocessing.py` sites (`:276`, `:604`) are **CPU-fallback-only** — both dispatchers use already-vectorised GPU implementations when CuPy imports, so on a working GPU box those lines never run (they cost 13.2 s vs 2.4 s when they do). The genuinely hot, always-executed sites are the GPU-resident per-label loops in `cp_measure_gpu` (`measureobjectintensity.py:95`, enabled by default) and `merge_detection.py:160`, where `cp.bincount` is 2.4x / 18.8x / 37.6x faster at 144 / 512 / 1200 labels. Note `gpu_label_reductions` re-transfers mask+img H2D internally — warm it is 85 ms vs 1170 ms at 1200 labels, cold it looks no better than the loop. |

### Dismissed on re-verification

| ID | Title | Verdict |
|---|---|---|
| C16 | String method called on a `Path`, where the `Path` method renames files | **Not reproducible; wrong when written.** `path_utils.py:573` coerces to `str` first. The mypy error is a false positive (and is 1 of the 27 `call-arg` errors). Drop it. |
| C34 | 2 mutable class-attribute defaults | **Not a bug.** Both names (`_VALID_MATCHERS`, `_MATCHER_ALIASES`) are read-only validation constants; nothing mutates them. Lint conformance only — annotate `ClassVar`/`frozenset` if touched. |

Both were dismissed by **reading**, before the probe pass. The probe pass added **no** dismissals:
32 findings were executed and 32 reproduced.

---

## 4. Phased implementation plan

Ordered by severity ÷ effort. Each phase is one PR, independently shippable, with no dependency
on a later phase (the one exception is stated: N30 needs N29). **GPU / dataset** column says what
CI *cannot* verify — CI has neither a GPU nor a real acquisition, so anything marked there needs a
manual run before merge.

**Effect of the empirical pass on this table:** none of the 12 phases lost a finding, because
nothing was refuted. Three phases were **re-scoped** rather than renumbered (phase 5 now leads with
C3 at Critical; phase 9's N01 fix direction changed; phase 11's C23 work moved off the CPU
fallbacks and onto the GPU-resident loops). One phase was **added**: phase 13, the full mypy
re-enable, which the first draft covered only for `call-arg`.

| # | PR title | Findings | Effort | Verifiable in CI? | Needs GPU / real data |
|---|---|---|---|---|---|
| 1 | `fix(cli): propagate non-zero exit codes so failed runs stop reporting success` | N29, N30 | XS | Yes | No |
| 2 | `fix(postprocessing): fail OME-Zarr conversion when a source TIFF cannot be read` | N15 | S | Yes | No |
| 3 | `fix: correct four one-line lookups that silently produce wrong data` | N32, N20, N14, N06 | S | Partly | N14 needs a real interleaved ND2 |
| 4 | `fix(api): repair broken call sites and re-enable mypy call-arg` | C12, C13, C15, C14 | M | Yes | No |
| 5 | `feat(api): add authentication, path confinement and identifier validation to the REST service` | **C3**, C1, C2, C4, C5, C11 | M–L | Yes | No |
| 6 | `fix(service): honour job cancellation and correct pipeline progress accounting` | N34, N35 | S | Yes | No |
| 7 | `fix(features,tracking): correct 3D and anisotropy handling in GPU measurements and the outlier splitter` | N07, N08, N12 | M | Partly | **Yes** — GPU for `cp_measure_gpu`; a tracked dataset for N12 |
| 8 | `fix(postprocessing): pyramid thin-Z crash and inert sharding in the OME-Zarr converter` | N16, N18 | M | Partly | **Yes** — real multi-level conversion |
| 9 | `fix(segmentation): reject the ignored norm3D combination and stop fusing touching nuclei` | N01, N02, N03 | M | Partly | **Yes** — GPU + a segmented dataset; changes mask output, needs before/after comparison |
| 10 | `fix(ui): correct export paths, cache keys and overlay alignment in Visualize` | N21, N22, N23, N24, N25, N26, N27 | M | No | **Yes** — `/verify-app`, plus a real `preprocessed/` tree and a napari launch |
| 11 | `perf: remove full-volume rescans and per-object device round-trips` | C23, N04, N05, N09, N10, N11, N13, N17, N19, N28, N33 | L | Partly | **Yes** — GPU + large volume; several figures are now measured, not arithmetic |
| 12 | `chore: tooling, CI and provenance hygiene` | C24, C25, C28, C29, C30, C08, C09, C10, C32, C33 | M | Yes | No |
| **13a–13e** | **`chore(typing): re-enable the 18 disabled mypy error codes` (five PRs)** | **C26, C17** | XS→XL | Yes | No |

**Phase 5 now precedes phase 4 in priority** if only one security-shaped PR can be scheduled: C3
was promoted to Critical on evidence (a real `DROP TABLE` and a real cross-table exfiltration
through an HTTP path parameter). The ordering above is otherwise unchanged.

### Phase notes

**Phase 1 — start here.** Two small edits, the highest severity-to-effort ratio in the document,
and a prerequisite for trusting every wrapper that gates on an exit code (the tuner, the `.bat`
installers, CI jobs, the `process-datasets` watcher). Reproduced by subprocess: a `bfs batch` run
that failed 1/1 files printed `Batch Complete: 0/1 succeeded, 1 failed` and exited **0**.
Watch for the inverse hazard: **18** `BFS2Console` methods (all `-> int`) become live exit codes at
once, so confirm none of them returns non-zero on a benign path before merging. Add a subprocess
test asserting a non-zero exit for a wholly-failed batch. N30 rides along because it is the first
consumer — and it *cannot* be fixed independently: `ok = returncode == 0` is only meaningful after
N29. Fix `--no-gpu` → `--gpu=False` in `_default_stage_runner` in the same PR.

**Phase 3 — grouping rationale.** Four unrelated files, but one shared shape: a single wrong
identifier or name silently yields wrong data with no error. Each is a 1-4 line diff. Keeping
them together makes one reviewable PR instead of four trivial ones. N06 and N20 are unit-testable
with `tmp_path`; N14 is not, without an interleaved ND2.

**Phase 4 fixes the code; phase 13b enforces it.** The `call-arg` re-enable that used to live in
phase 4 now lands as part of the staged mypy work (13b), because enabling one code in isolation is
the same shape of job as enabling the other fifteen. Measured: **27 errors in 4 files** —
`segmentation/steps.py` 17, `service/app.py` 7, `api.py` 2, `utils/path_utils.py` 1 — i.e. exactly
C15, C12, C13 and the C16 false positive, and nothing else. That is a remarkably clean mapping:
fixing phase 4 leaves `call-arg` at 1 error, which is the false positive. Narrow that one with a
targeted `# type: ignore[call-arg]` plus a comment, not by keeping the code disabled. Land phase 4
first, then 13b flips the flag on an already-clean tree.

**Phase 9 is the riskiest, and its fix direction changed.** The probe showed cellpose 4.2.1.1
treats a 3D `(Z,Y,X)` array as YXC, so `norm3D` has **never** had an effect on 3D volumes in either
branch. "Honouring `norm3D=False` as a per-Z stretch" would therefore *introduce* behaviour no user
has ever had and would change masks on every run — the opposite of a safe fix. Prefer: reject the
`percentile_values` + `norm3D=False` combination explicitly (fail loudly at config time), and fix
the flag only for genuine 4D ZYXC input. Fix the same-branch `normalize=False` silent drop while
you are there. Whatever is chosen, ship it behind a release note with a side-by-side comparison on
a known dataset. N02 is low-blast-radius by comparison — the only in-tree caller is
`SegmentationPipeline.run`, which production does not use.

**Phase 11 is now partly measured.** N04, N09, N10, N13, N19, N24 and C23 carry real wall-clock
numbers from a dual-Blackwell box (§3a); N05, N11, N17, N28, N33 are still arithmetic. Two
re-scopes before starting:
- **C23**: do *not* start with the two `postprocessing.py` sites named in the original finding —
  they are CPU-fallback-only and never execute on a working GPU box. Start with
  `cp_measure_gpu/measureobjectintensity.py:95` (default-enabled) and `merge_detection.py:160`.
  Beware that `gpu_label_reductions` re-transfers mask+img H2D on every call; the win only appears
  when the arrays are already device-resident.
- **N13**: the "single `np.bincount`" wording would produce an equally dense allocation. Use the
  sparse `np.unique` + segmented-argmax form.

**CI cannot verify phases 7-11.** CI has no GPU and no acquisition data. Treat a green CI run on
those phases as "did not obviously break anything", not as verification. Per CLAUDE.md, run
`/verify-app` for phase 10 and a real `bfs batch` for phases 8, 9 and 11. The probe scripts in
§1a are a starting point for the regression tests these phases need — N03, N15, N16, N29, C3, C12,
C13 and C15 each have a probe that already fails on `main` and would pass after the fix.

### Phase 13 — re-enable **all 18** disabled mypy error codes (staged)

The first draft of this plan re-enabled exactly one code (`call-arg`) and left the other 17
disabled. That is not "fixing C26" — `pyproject.toml:438-457` disables 18 codes, and 17 of them
would have stayed off. This section covers all 18.

**Measurement (run in this session, reproducible).**

```bash
mypy bfs2/                                  # current config  -> Success: no issues found (267 files)
mypy bfs2/ --enable-error-code <code>       # per code
mypy bfs2/ --enable-error-code ... x16      # all 16 diagnostic codes at once
#   -> Found 887 errors in 94 files (checked 267 source files)
```

| Code | Errors | Stage |
|---|---|---|
| `arg-type` | 237 | 13e |
| `assignment` | 167 | 13e |
| `attr-defined` | 102 | 13d |
| `misc` | 94 | 13c |
| `operator` | 90 | 13c |
| `union-attr` | 65 | 13c |
| `call-arg` | 27 | 13b |
| `index` | 26 | 13b |
| `var-annotated` | 24 | 13b |
| `no-redef` | 24 | 13b |
| `return-value` | 18 | 13b |
| `call-overload` | 9 | 13b |
| `valid-type` | 2 | 13a |
| `list-item` | 2 | 13a |
| `no-any-return` | **0** | 13a |
| `truthy-function` | **0** | 13a |
| `annotation-unchecked` | n/a (note, not an error) | 13a — see below |
| `import-untyped` | n/a (dependency stubs) | 13a — see below |
| **Total** | **887 errors, 94 files** | |

> **Correction to the figures this section was seeded with.** A first tally reported 893 across 17
> codes including `str` 4 / `bytes` 1 / `bool` 1. Those three are **not error codes** — they are
> `note:` continuation lines whose text happens to end in `[str]` / `[bytes]` / `[bool]` (mypy
> printing `Popen` overloads). Counting only ` error: ` lines gives **887 in 94 files across 14
> non-zero codes**, which matches mypy's own summary line exactly. Also: C17's headline "612 errors
> in 78 files" does not reproduce — the real number is 887 in 94.

**The rule that governs every stage.** `disable_error_code` is *global* config, so re-enabling a
code with N errors means one of exactly two things:

1. **Fix all N sites**, repo-wide, in that PR — the only option that actually buys type safety; or
2. **Scope the enable** with a per-module escape hatch, which buys safety everywhere *except* the
   modules you excluded, and leaves a written-down debt list instead of a hidden one:

```toml
[[tool.mypy.overrides]]
module = ["bfs2.segmentation.orchestrator", "bfs2.utils.performance_tracker"]
disable_error_code = ["attr-defined"]
```

There is no third option: leaving a code enabled with errors outstanding turns the Lint job red.
**CI must stay green, so a stage lands only when its codes are clean repo-wide or scoped.**

---

**Stage 13a — free wins, land today.**
`no-any-return`, `truthy-function`, `valid-type`, `list-item` (+ dispose of the two non-diagnostic
entries). **4 errors total.**

- PR title: `chore(typing): re-enable six mypy error codes that are already clean`
- Recommendation: **fix all 4 sites, global enable.** No override. `no-any-return` and
  `truthy-function` are at **0** — they cost nothing and are pure regression protection
  (`truthy-function` in particular catches `if some_function:` where a call was meant).
- `annotation-unchecked` is not an error code in the diagnostic sense — it emits *notes* inside
  unchecked function bodies. Enabling it produces noise, not findings. **Decision: leave disabled,
  and record why in the config comment.** It becomes moot when `disallow_untyped_defs` is turned on.
- `import-untyped` is about missing third-party stubs, not about our code. **Decision: leave
  disabled globally**, and instead add `[[tool.mypy.overrides]] ignore_missing_imports = true` for
  the specific untyped dependencies (cellpose, cupy, nd2, napari, …) so a *new* untyped import is
  visible. Re-enabling it repo-wide would flag dependencies we cannot fix.
- These are the two codes the "18" reduces to "16 diagnostic". Both are explicitly accounted for
  here, not silently dropped.

**Stage 13b — small, high-signal codes.**
`call-overload` 9, `return-value` 18, `no-redef` 24, `var-annotated` 24, `index` 26, `call-arg` 27.
**128 errors.**

- PR title: `chore(typing): re-enable call-arg, index, no-redef, var-annotated, return-value and call-overload`
- Recommendation: **fix all 128, global enable, no override.** This is the highest value-per-error
  stage in the document: `call-arg` alone (27 errors in 4 files) is the entire C12/C13/C15 bug
  class, and `no-redef` (24) is dominated by the `try/except ImportError` optional-dependency
  pattern, which is mechanical to fix with a `if TYPE_CHECKING:` alias or a single
  `# type: ignore[no-redef]` per site.
- Land **after** phase 4, which removes 26 of the 27 `call-arg` errors as a side effect of fixing
  the actual bugs. The 27th is the C16 false positive → targeted `# type: ignore[call-arg]`.
- Split into two PRs if 128 is too large for one review: `call-arg`+`call-overload`+`return-value`
  (54) then the rest (74).

**Stage 13c — the medium bulk.**
`union-attr` 65, `operator` 90, `misc` 94. **249 errors.**

- PR title: `chore(typing): re-enable union-attr, operator and misc`
- Recommendation: **fix `union-attr` (65) globally; scope `operator` and `misc` initially.**
  `union-attr` is the genuinely dangerous one — every error is an `Optional` attribute access that
  is a latent `AttributeError` (the last line of the 16-code run is literally
  `Item "None" of "dict[Any, Any] | None" has no attribute "get"` in `ui/dashboard/launch.py:181`).
  Those 65 are worth fixing one by one. `operator` and `misc` are heavily numpy/cupy dunder-driven
  and mostly noise; enable them with a per-module `disable_error_code` list for the array-heavy
  modules, and shrink that list opportunistically.
- Do **not** merge this stage as one 249-line-of-diff PR. Three PRs, one per code.

**Stage 13d — `attr-defined`, 102 errors: the override case.**

- PR title: `chore(typing): re-enable attr-defined outside the array-dynamic modules`
- Recommendation: **scope it — this is the one stage where the escape hatch is the right tool, not
  a cop-out.** `attr-defined` fires on genuinely dynamic attribute access on numpy/cupy objects,
  where the "fix" is a cast or an `Any` annotation that adds no safety and obscures the code.
  Measured concentration: **76 of the 102 errors live in 6 files** — `segmentation/orchestrator.py`
  23, `utils/performance_tracker.py` 17, `visualization/annotation_widget.py` 16,
  `preprocessing/black_reference.py` 11, `features/cp_measure_gpu/benchmark.py` 5,
  `preprocessing/z_attenuation.py` 4. Override those 6 modules, fix the remaining ~26 (spread thin
  across the tree, where they are much more likely to be real typos), and enable globally otherwise.
- Note for reviewers: an `attr-defined` error on a *non*-array object is almost always a real bug
  (renamed attribute, wrong object). Do not let the override list grow past the array modules.

**Stage 13e — the two biggest: `assignment` 167, `arg-type` 237. 404 errors.**

- PR titles: `chore(typing): re-enable assignment` and `chore(typing): re-enable arg-type`
  (two separate PRs — never one).
- Recommendation: **scope both per-module first, then burn the list down over several PRs.**
  Attempting 404 fixes in one change is unreviewable and would touch most of the repo, which is
  exactly the failure mode §5 rejects for `BLE001`/`S110`.
- `arg-type` is heavily numpy-driven (dtype/shape unions passed into functions typed for a
  narrower type) and is the least likely per-error to be a real defect. Concentration: `cli.py` 41,
  `preprocessing/denoise_parallel.py` 20, `api.py` 16, `analytics/track_data.py` 13,
  `preprocessing/z_attenuation.py` 12, `preprocessing/crop.py` 11, `ui/dashboard/app.py` 9,
  `preprocessing/black_reference.py` 9 → **131 of 237 in 8 files**.
- `assignment` concentration: `classification/annotation_manager.py` 17,
  `segmentation/roi_detection.py` 16, `classification/annotations.py` 12,
  `segmentation/orchestrator.py` 11, `classification/__init__.py` 11, `cli.py` 8 → **75 of 167 in
  6 files**. The `classification/` cluster (40) is a single re-annotation job and is the sensible
  first burn-down target.
- Suggested sequencing: enable with an override list covering the top files → fix one module per
  follow-up PR → delete its entry. Each follow-up is small, reviewable and keeps CI green.

**Wiring, once 13a lands.** Re-enable the commented-out mypy hook in `.pre-commit-config.yaml:38`
(C28) so new code cannot add errors under the codes already turned on, and keep the Lint job's
`mypy bfs2/` invocation exactly as-is — the config, not the command line, is the source of truth.
Every stage should also delete the corresponding line from the `disable_error_code` list rather
than adding an `enable_error_code` entry, so the two lists never disagree.

**Conventions that constrain the fixes.** Array work goes through `xp = get_array_module()`
(relevant to phases 7, 9, 11); typed Request/Result dataclasses, never dicts (phases 4, 5);
CuPy default memory pool only, no `set_allocator` (phase 11); lazy Dask for napari layers — do
not "fix" N25 by materialising the stack (phase 10); LF line endings throughout.

---

## 5. Deliberately not doing

**Refuted findings belong here.** The 2026-08-05 probe pass produced **zero** REFUTED verdicts, so
nothing moved out of §4 into this section. Every item below was excluded on judgement (cost,
blast radius, or a read-verified non-bug), not because a probe killed it. If a later pass refutes a
finding, move the row here with its probe output as the reason and delete it from its phase.

| Item | Reason |
|---|---|
| **N01 as originally specified** — "honour `norm3D=False` with a per-Z stretch" | The probe showed cellpose 4.2.1.1 treats a 3D `(Z,Y,X)` array as YXC, so `norm3D` never affected 3D volumes in *either* branch. Implementing the per-Z stretch would introduce new behaviour and move every downstream number, while presenting itself as a bug fix. Reject the combination instead (phase 9). |
| **C23 at `postprocessing.py:276` and `:604`** | Both are CPU-fallback-only; on any box where CuPy imports, the already-vectorised GPU implementations run instead and these lines never execute. Optimising dead-on-GPU code is churn — fix the GPU-resident loops that always run. |
| **A negation flag for `--threaded` (C14)** | Making the unreachable branch reachable, purely so the arity bug can matter, is the wrong direction. Pass `seen` and leave the flag alone. |
| **Global `attr-defined` enable (phase 13d)** | 102 errors, ~76 of them dynamic numpy/cupy attribute access where the "fix" is a cast that adds no safety. Scope it per module instead. |
| **A single 404-error `assignment` + `arg-type` PR (phase 13e)** | Same failure mode as a blanket `BLE001` sweep: unreviewable, touches most of the repo, and no behavioural test protects it. Scope per module, burn down over several PRs. |
| **Re-enabling `annotation-unchecked` / `import-untyped`** | Neither is diagnostic about our code — one emits notes inside unchecked bodies, the other flags missing third-party stubs we cannot supply. Handle the second with targeted `ignore_missing_imports` overrides. Both are explicitly accounted for in phase 13a, not silently dropped. |
| **C16** — Path/`str` method confusion | Not a bug. `path_utils.py:573` coerces every element to `str` before the cited line. Fixing it would mean changing correct code to satisfy a mypy false positive. Suppress the diagnostic locally instead. |
| **C34** — 2 mutable class attributes | Both are read-only validation constants; nothing mutates them, so cross-instance sharing is intended. Pure lint conformance on 2 lines. |
| **C22** — 10 `SIM115` sites | All 10 have an explicit close path (`finally`, `__exit__`, drained handle list, documented ownership handoff). The claimed `EMFILE` leak cannot occur. Rewriting working, deliberately-structured resource code to satisfy a lint rule is churn. |
| **C14 beyond the one-line fix** | The branch is unreachable (`--threaded` cannot be false). Pass `seen` and move on; do not restructure the sequential path, and do not add a `--no-threaded` flag just to make the branch live. |
| **C21 at 8 of 9 sites** | They check `returncode` explicitly one or two lines later. Adding `check=True` there changes error handling from a logged message to a traceback for no gain. Fix only `process_and_train.py:733`. |
| **Blanket `BLE001` / `S110` sweep (C18, C19)** — 967 + 201 sites | A mechanical sweep of 1168 handlers is a very large diff, unreviewable, and would touch every module in the repo. Several handlers are legitimately broad (subprocess plumbing, optional-dependency probes). Narrow only where a finding demonstrates concrete harm (C15, N08, C7), then enable the rules for `bfs2/service/` and new code so the count cannot grow. |
| **C27** — function size/complexity refactor | 406 `C901` and 313 `PLR0915` violations, peak complexity 210. A standalone refactor PR of `run_segmentation` or `build_dash_app` is a high-risk, low-information change with no behavioural test to protect it. Extract only inside phases that already touch the function. |
| **C31** — 1808 function-body imports | Not a defect count. Many are deliberate: heavy optional deps, and the CuPy/PyTorch import-ordering constraint CLAUDE.md documents as load-bearing (`warmup_cublas_before_cupy` must precede the first CuPy import). Blindly hoisting these would reintroduce the Windows/Blackwell cuBLAS crash. |
| **C32 at "156"** | The number is unreproducible in any configuration. Do the 12 that are genuinely unused under `--select ALL` (folded into phase 12) and drop the headline figure. |
| **C6** — pickle deserialisation | Model files are produced by the pipeline itself, not accepted from users; there is no network-facing load path. Document the trust boundary rather than migrate three call sites to a new serialisation format. |

---

## 6. Confidence

**Personally verified at `47d7c459`** (file opened, line read, or command run in this session):
every `file:line` and quoted excerpt in §3; the absence of any `Depends`/`HTTPBearer`/`APIKeyHeader`
in `bfs2/service/`; the 20 route decorators; the CORS block; the mypy `disable_error_code` list;
the coexistence of `pytest.ini` and `[tool.pytest.ini_options]`; the ruff counts
BLE001 967 / C901 406 / S110 186 / B905 96 / S112 15 / RUF059 69 (`bfs2/` scope); the Fire
exit-code behaviour; the Dask no-validation behaviour; `torch` `total_memory`; the sharding
identifiers appearing only as parameter declarations in `_convert_position_to_zarr`; and the
mypy per-code error counts in phase 13 (`mypy bfs2/ --enable-error-code <code>`, run here).

**EXECUTED at `47d7c459` on 2026-08-05** (probe run, real output captured — see §1a, §3a):

- **32 findings reproduced**, 0 refuted: N01, N02, N03, N04, N06, N07, N08, N09, N10, N12, N13,
  N15, N16, N18, N19, N20, N21, N22, N23, N24, N25, N26, N27, N29, N30, N32, C3, C12, C13, C14,
  C15, C23.
- **11 of those ran real GPU work** on 2x RTX PRO 5000 Blackwell (N03, N04, N07, N08, N09, N10,
  N15, N29, N30, N32, C23), which retires the earlier "all GPU execution claims are unverified"
  caveat for those findings. N03's GPU/CPU divergence in particular is now measured, not inferred:
  261 of 300 random volumes diverged through the public entry point.
- **Runtime cost figures are measured** for N04, N09, N10, N13, N19, N24 and C23. They are no
  longer arithmetic.
- **The mypy totals** are re-measured: **887 errors in 94 files** across 14 non-zero codes, with a
  full per-code and per-file breakdown in phase 13. The previously carried "612 in 78 files" does
  not reproduce.
- **N25 is settled.** Confirmed as the draft corrected it: Dask does not silently truncate; the
  declared shape simply lies. Newly observed: `stack.max().compute()` *succeeds* on a ragged
  stack, so aggregate statistics come back wrong with no error at all.

**STILL UNVERIFIED:**

- **The 37 findings never probed** (listed in §1a). Read-verified only.
- **Runtime cost estimates for the unprobed performance findings** — N05, N11, N17, N28, N33.
  Still arithmetic from shapes and loop structure.
- **The real on-disk project layout** (`preprocessed/<base>/<stem>_S<n>/`) underpinning N21 and
  N23. The probes *built* that layout from `raw_extraction.py:314-318` and showed the code fails
  against it; no acquisition-produced tree was inspected.
- **Real-data scale.** Probes used synthetic volumes up to `(64,512,512)`. Extrapolations to
  `(60,2048,2048)` timepoints (N24) and 50k-nucleus runs (N09) are linear projections from
  measured per-unit costs, not observations.
- **N31's claim that scene dirs and stems collide across plates.** The code path is confirmed;
  that the wrong-plate path actually *exists* on disk depends on real multi-plate data.
- **C08's assertion that no workflow uses `pull_request_target`** and that all
  `github.event.*.body` references are confined to `if:` context — reported as re-verified by the
  triage pass, not re-run here.
- **Severity assignments for the unprobed findings.** Severity is a judgement about blast radius on
  real runs. For N14 and N31 it is still an informed estimate. N01's severity is now better
  understood than before but is still not checked against any real params CSV — the probe showed
  the flag is dropped on 100% of production preprocesses, while also showing the flag would have
  been inert for 3D input anyway.
