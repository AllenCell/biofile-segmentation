# BFS2 Master Fix Register

Single source of truth for every code fix owed across all reviews. Structured for **parallel git
worktrees**: each lane owns a disjoint set of files, so lanes can be implemented simultaneously
without merge conflicts.

| | |
|---|---|
| **Generated** | 2026-08-05 |
| **Base commit** | `b515f91f` (`main`) · last intake `e27d77dd` |
| **Open items** | 68 across 40 lanes |
| **Dismissed** | 2 (C16, C34) — see §6 |
| **Evidence** | 47 items executed on 2× RTX PRO 5000 Blackwell; 47 confirmed, 0 refuted |
| **Source detail** | [`CODEBASE_REMEDIATION_PLAN_2026-08.md`](CODEBASE_REMEDIATION_PLAN_2026-08.md) |

---

## 1. How to work this register

**The lane is the unit of parallelism — not the individual item.** Items inside a lane share
files and must be done in one worktree, in order. Lanes never share a file, so any number of
lanes can run at once.

```bash
# start a lane
git worktree add ../bfs-<slug> -b fix/<slug> main
cd ../bfs-<slug>
# ... implement every item in the lane ...
pytest -m 'not slow and not gpu' && ruff check --fix bfs2/ && mypy bfs2/
# one PR per lane, using the lane's PR title
```

**Rules**

1. Never run two lanes that share a file. §3 guarantees disjointness; adding an item by hand
   means re-checking it.
2. An item marked `not probed` is a **claim, not a fact** — reproduce it before writing a fix.
   Half this register is read-verified only.
3. Respect **Descoped** notes. Several items were deliberately narrowed; implementing the
   original wording would be churn or a regression.
4. `GPU` / `APP` lanes cannot be verified by CI. A green CI run there means "did not obviously
   break anything", not "works".
5. Per CLAUDE.md: `xp = get_array_module()` not numpy; typed Request/Result not dicts; LF line
   endings; branch names `<type>/<short-description>` with no `claude/` prefix.

---

## 2. Evidence standard

| Status | Meaning | Action |
|---|---|---|
| **CONFIRMED** | A probe was executed and reproduced the defect; output recorded. | Implement |
| not probed | Read-verified only — code opened, claim checked by eye. | **Reproduce first** |
| REFUTED | A probe disproved the claim. | Do not implement |

32 of the 68 original findings were executed as probes (11 using the GPU directly) on 2× RTX PRO
5000 Blackwell, driver 610.47, torch 2.12.0+cu132, CuPy 14.1.1. All 32 confirmed; none refuted.
M01 and M02 were subsequently reproduced on the same hardware by the existing test suite,
bringing the executed total to 34.

> **Read that rate sceptically.** These 32 were survivors of an earlier adversarial refutation
> pass that had already killed weak candidates, so a high confirmation rate is expected — it is
> not independent evidence that the probes were rigorous. The 36 unprobed items have had no such
> filtering at all.

**Not verified by anything:** no `pytest` run, no Streamlit or napari launch, no live REST
service, no real acquisition. Every runtime cost figure inherited from the source plan is
arithmetic, not measurement.

---

## 3. Conflict matrix — files owned by more than one item

These force serialization; items sharing a row are always in the same lane.

| File | Items |
|---|---|
| `bfs2/service/app.py` | C1, C12, C2, C5, N34, N35 |
| `pyproject.toml` | C17, C19, C20, C26, C29, C30 |
| `bfs2/postprocessing/omezarr_converter.py` | N15, N16, N17, N18, N19 |
| `bfs2/ui/streamlit_app/pages/visualize.py` | N20, N21, N22, N23 |
| `bfs2/analytics/query.py` | C3, C4 |
| `bfs2/segmentation/steps.py` | C15, N02 |
| `bfs2/segmentation/postprocessing.py` | N03, N04 |
| `bfs2/features/structure_features.py` | N06, N13 |
| `bfs2/features/cp_measure_gpu/measureobjectintensitydistribution.py` | N07, N08 |
| `bfs2/io/remote_file_utils.py` | C22, N14 |
| `bfs2/visualization/contact_sheet.py` | N24, N28 |
| `bfs2/training/labelfree_trainer.py` | N31, N33 |
| `bfs2/visualization/dask_loaders.py` | N25, N26 |
| `bfs2/cli.py` | C11, C33 |
| `tests/test_features/test_features_oom_phase3.py` | M01, M02 |

---

## 4. Lane map

Ordered by severity. `Verify`: `CI` provable in CI · `GPU` needs a local GPU run · `APP` needs
`/verify-app` or a napari launch.

| Lane | Branch | Scope | Items | Max sev | Verify |
|---|---|---|---|---|---|
| 01 | `fix/service-api-hardening` | api | C1, C12, C2, C5, N34, N35 | Critical | CI |
| 02 | `fix/tooling-config` | chore | C17, C19, C20, C26, C29, C30 | High | CI |
| 03 | `fix/omezarr-converter` | postprocessing | N15, N16, N17, N18, N19 | High | GPU |
| 04 | `fix/segmentation-steps-api` | segmentation | C15, N02 | High | CI |
| 05 | `fix/cli-exit-codes` | cli | N29 | High | CI |
| 06 | `fix/classifier-train-api` | api | C13 | High | CI |
| 07 | `fix/perf-object-scans` | features | C23 | High | **CONFIRMED (re-scoped)** | `bfs2/features/cp_measure_gpu/measurecolocalization.py:159` | Per-object `mask == id` full-volume scans. **The previously cited site is DEAD CODE** — see the lane-07 note below | Vectorise the *live* sites in `measurecolocalization.py` (3 fns, 4 callers each). |
| 08 | `fix/cross-cutting-c18` | chore | C18 | High | CI |
| 09 | `fix/visualize-export` | ui | N20, N21, N22, N23 | Medium | APP |
| 10 | `fix/sql-injection-guard` | api | C3, C4 | Critical | CI |
| 11 | `fix/seg-gpu-cpu-parity` | segmentation | N03, N04 | Medium | GPU |
| 12 | `fix/structure-features` | features | N06, N13 | Medium | CI |
| 13 | `fix/radial-3d-measures` | features | N07, N08 | Medium | GPU |
| 14 | `fix/remote-channel-mapping` | io | C22, N14 | Medium | CI |
| 15 | `fix/contact-sheet-memory` | visualization | N24, N28 | Medium | APP |
| 16 | `fix/labelfree-trainer` | training | N31, N33 | Medium | CI |
| 17 | `fix/norm3d-handling` | segmentation | N01 | Medium | GPU |
| 18 | `fix/outlier-splitter-z` | tracking | N12 | Medium | CI |
| 19 | `fix/overlay-alignment` | visualization | N27 | Medium | APP |
| 20 | `fix/tuner-success-detection` | tuning | N30 | Medium | CI |
| 21 | `fix/track-stats-roundtrips` | tracking | N09 | Medium | GPU |
| 22 | `fix/pickle-hardening` | classification | C6 | Medium | CI |
| 23 | `fix/pin-ci-actions` | chore | C8 | Medium | CI |
| 24 | `fix/ci-dependency-scanning` | chore | C9 | Medium | CI |
| 25 | `fix/provenance-timestamps` | chore | C24 | Medium | CI |
| 26 | `fix/library-print-logging` | preprocessing | C25 | Medium | CI |
| 27 | `fix/dashboard-complexity` | ui | C27 | Medium | APP |
| 28 | `fix/precommit-hooks` | chore | C28 | Medium | CI |
| 29 | `fix/cp-monkeypatch-guard` | features | C7 | Medium | CI |
| 30 | `fix/denoise-arity` | preprocessing | C14 | Medium | CI |
| 31 | `fix/subprocess-check` | chore | C21 | Medium | CI |
| 32 | `fix/dask-loader-shapes` | visualization | N25, N26 | Low | APP |
| 33 | `fix/cli-bind-and-noqa` | cli | C11, C33 | Low | CI |
| 34 | `fix/blackref-header-read` | preprocessing | N05 | Low | CI |
| 35 | `fix/hungarian-sync` | tracking | N10 | Low | GPU |
| 36 | `fix/features-skip-scan` | features | N11 | Low | CI |
| 37 | `fix/gpu-total-memory` | utils | N32 | Low | GPU |
| 38 | `fix/cache-key-hashes` | ui | C10 | Low | APP |
| 39 | `fix/unused-noqa` | chore | C32 | Low | CI |
| 40 | `fix/glcm-chunk-arrays` | features | M01, M02 | Low | GPU |

### Lane 02 is PARTIAL

`#608` lands C29 and mypy stage 13a only. Still open in that lane:

| Item | Why it did not land |
|---|---|
| C19 | Needs `# noqa` in `bfs2/service/app.py`, owned by lane 01 (#605). **Fold into #605**, do not do it in lane 02. |
| C20 | 96 sites, each a `strict=True` vs `strict=False` judgment call. |
| C30 | 41 unbounded deps — a policy decision, and needs `scripts/sync_deps.py` regeneration. |

### Suggested order

**Start with lane 05 (`fix/cli-exit-codes`).** It is the smallest high-severity change and every
wrapper that gates on an exit code depends on it — the tuner (lane 20), the `.bat` installers, CI
jobs, and the `process-datasets` watcher. Lane 20 (`N30`) is its first consumer and cannot be
correctly fixed before it.

Then **lane 10** — C3 is the only *confirmed* Critical in the register (the probe executed a real
`DROP TABLE` and a UNION exfiltration over HTTP), and it is a contained two-file change. Lane 01's
two Criticals are more severe in principle but are `not probed`, so reproduce them first.

Then lanes 01 (security), 03 and 06 (silent data corruption), 04 and 07.

**Known cross-lane dependency:** `N30` (lane 20) depends on `N29` (lane 05) — the tuner cannot
correctly detect failure until exit codes propagate. No other ordering constraints were identified.

**Adjacency warning:** lanes 23 (`C8`) and 24 (`C9`) both edit `.github/workflows/`, on different
files (`docker.yml` vs the Lint job). They are parallel-safe today, but if either grows to touch a
shared workflow file, merge them into one lane.

---

## 5. Work items by lane

### Lane 01 — `fix/service-api-hardening`

**PR title:** `fix(api): add auth, path confinement and job-cancellation to the REST service`  
**Files owned:** `bfs2/service/app.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C1 | Critical | **CONFIRMED** | `bfs2/service/app.py:586` | REST API has no authentication on any of 19 non-health routes | Add an `APIKeyHeader`/bearer dependency to `create_app` and attach it to every non-`/health` route. |
| C2 | Critical | **CONFIRMED** | `bfs2/service/app.py:123` | Unauthenticated arbitrary filesystem read/write via unconfined path fields | Apply the confinement pattern that already exists at `app.py:814-819` (`resolve()` + `relative_to(project_root)` → 403) to all six pipeline endpoints. |
| C12 | High | **CONFIRMED** | `bfs2/service/app.py:398` | `/api/v1/pipeline` is broken on every call (7 kwargs `PipelineRequest` does not accept) | Build the nested `preprocess`/`segmentation`/`tracking`/`features` sub-requests the dataclass actually declares. |
| C5 | Medium | **CONFIRMED** | `bfs2/service/app.py:543` | CORS allows all origins with credentials, with no production branch | Read allowed origins from config; default to `[]` outside development. |
| N34 | Medium | **CONFIRMED** | `bfs2/service/app.py:577` | `DELETE /api/v1/jobs/{id}` reports "cancelled" but the job keeps running and later overwrites its own status to COMPLETED | Wire `bfs2.utils.stop_flag` into the job handlers; guard the completion writes with `if job.status != CANCELLED`. |
| N35 | Low | **CONFIRMED** | `bfs2/service/app.py:419` | Pipeline job progress jumps to 1.0 then falls back to 0.1; tracking and features share one band | Sum the weights of stages strictly *before* the current one using an explicit ordered list. |

### Lane 02 — `fix/tooling-config`

**PR title:** `chore: re-enable suppressed lint/type rules and de-duplicate pytest config`  
**Files owned:** `pyproject.toml`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C19 | High | **CONFIRMED** | `pyproject.toml:409` | 967 blind `except Exception` handlers; `BLE001` not enabled in ruff config | Same: targeted narrowing, then enable `BLE` for `bfs2/service/` and `bfs2/segmentation/` first. |
| C20 | High | **CONFIRMED** | `pyproject.toml:416` | 96 `zip()` without `strict=`, explicitly ignored by config | Remove the `B905` ignore; fix the 96 sites (worst file is `preprocessing/channel_alignment.py`, 9). |
| C26 | High | **CONFIRMED** | `pyproject.toml:438` | mypy configured to a near-no-op: 18 error codes disabled, `disallow_untyped_defs = false` | Staged re-enable of **all 18** codes — see §4 phase 13. `call-arg` is 27 errors in 4 files, not 29 in 6. |
| C17 | Medium | **CONFIRMED** | `pyproject.toml:438` | **887** mypy errors suppressed by configuration (**94** files, 14 codes) — was reported as 612/78 | Same action as C26; this is the measurement, C26 is the cause. Full staged plan in §4 phase 13. |
| C29 | Medium | **CONFIRMED** | `pytest.ini:1` | `pytest.ini` and `pyproject.toml` both configure pytest; `pytest.ini` wins, so `[tool.pytest.ini_options]` is dead config and the two already disagree | Delete `pytest.ini`, port its `addopts`/markers into `pyproject.toml`. |
| C30 | Medium | **CONFIRMED** | `pyproject.toml:55` | Every core dependency is an unbounded `>=` floor (zero `<` in the block) | Add upper bounds for the ones that break on major bumps (`numpy`, `zarr`, `cellpose`). |

> ⚠️ **C19** — Descoped: no blanket S110/S112 sweep (201 sites).

### Lane 03 — `fix/omezarr-converter`

**PR title:** `fix(postprocessing): fail OME-Zarr conversion on unreadable TIFFs and thin-Z pyramids`  
**Files owned:** `bfs2/postprocessing/omezarr_converter.py`  
**Verify:** GPU

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N15 | High | **CONFIRMED** | `bfs2/postprocessing/omezarr_converter.py:722` | OME-Zarr: an unreadable TIFF is dropped, leaving an unwritten chunk that reads back as zeros while conversion reports success | Raise after the pipeline drains when `read_errors` is non-empty, matching `_mmap_store_direct:468-471`. |
| N16 | Medium | **CONFIRMED** | `bfs2/postprocessing/omezarr_converter.py:1167` | Pyramid generation crashes on thin-Z volumes (mean downsampler yields a zero-length Z axis) | Clamp the mean branch like the nearest branch — clamp the **trim** `zt`, not just the output length. |
| N18 | Medium | **CONFIRMED** | `bfs2/postprocessing/omezarr_converter.py:3592` | `post_sharding_enabled`/`post_shard_z_blocks` validated, threaded through five layers, then never applied — the feature is inert | Pass `shards=` to the three `create_zarr_array` calls and forward both kwargs to `_generate_pyramid_levels`; reject sharding for the raw-chunk direct-write paths. **`create_zarr_array` itself is also broken — see §3a.** |
| N17 | Low | **CONFIRMED** | `bfs2/postprocessing/omezarr_converter.py:1156` | `_generate_pyramid_levels` re-reads every source TIFF once per pyramid level | Invert the loop nesting: read each `(t,c)` once, derive level k+1 from level k. |
| N19 | Low | **CONFIRMED** | `bfs2/postprocessing/omezarr_converter.py:3546` | Mask dtype pre-scan reads every mask TIFF fully **twice over the mask set** just for min/max | Reduce page by page, cache for the writer, and early-exit once `global_max >= 2**16`. **I/O cost, not a RAM blow-up — see §3a.** |

### Lane 04 — `fix/segmentation-steps-api`

**PR title:** `fix(segmentation): repair wrong-arity calls in the public steps API`  
**Files owned:** `bfs2/segmentation/steps.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C15 | High | **CONFIRMED** | `bfs2/segmentation/steps.py:293` | Five wrong-arity **call sites** (17 bad kwargs) in the public `segmentation.steps` API; the ROI one is swallowed as "no ROI found" | Fix the keyword names; narrow the `except Exception` at `:325` so a `TypeError` is never disguised. |
| N02 | Low | **CONFIRMED** | `bfs2/segmentation/steps.py:578` | `filter_objects` relabels via connected components, fusing every pair of touching nuclei | Do not relabel; LUT the surviving original ids (pattern at `orchestrator.py:1494-1501`). Also preserves ids, which it currently does not. |

### Lane 05 — `fix/cli-exit-codes`

**PR title:** `fix(cli): propagate non-zero exit codes so failed runs stop reporting success`  
**Files owned:** `bfs2/cli_entry.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N29 | High | **CONFIRMED** | `bfs2/cli_entry.py:599` | `bfs batch` (and **17** other commands) always exit 0, even when every file failed | `rc = fire.Fire(BFS2Console); sys.exit(rc if isinstance(rc, int) else 0)`. |

### Lane 06 — `fix/classifier-train-api`

**PR title:** `fix(api): repair the classifier training entrypoint`  
**Files owned:** `bfs2/api.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C13 | High | **CONFIRMED** | `bfs2/api.py:2145` | Classifier training path always raises `TypeError`; `train()`/`save()` do not exist either | Construct `BatchClassifier(trainer=ClassifierTrainer(...))` and route training through `ClassifierTrainer`. |

### Lane 07 — `fix/perf-object-scans`

**PR title:** `perf(features): replace per-object full-volume mask scans`  
**Files owned:** `bfs2/features/cp_measure_gpu/measureobjectintensity.py`  
**Verify:** GPU

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C23 | High | **CONFIRMED** | `bfs2/features/cp_measure_gpu/measureobjectintensity.py:95` | Per-object `mask == id` full-volume scans at **20** sites (not 8) | Use the in-tree `bincount`/`gpu_label_reductions` path (`features/gpu_measurements.py:162`). **Re-scoped — see §3a.** |

> ⚠️ **C23** — Descoped: skip `postprocessing.py:276` and `:604` (CPU-fallback-only). ~20 real sites; measure before/after.

### Lane 08 — `fix/cross-cutting-c18`

**PR title:** `refactor: narrow blind exception handlers where they hide real failures`  
**Files owned:** _cross-cutting — see item notes_  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C18 | High | not probed | `—` | 201 handlers discard the exception entirely (186 `S110` + 15 `S112`); 111 in core data paths | Do not sweep blindly — narrow only where a finding proves harm; enable `S110`/`S112` on new code. |

> ⚠️ **C18** — Descoped: do NOT sweep all 967 handlers. Narrow where harm is shown; enable the rule for `bfs2/service/` + new code.

### Lane 09 — `fix/visualize-export`

**PR title:** `fix(ui): correct export paths, cache keys and projection params in Visualize`  
**Files owned:** `bfs2/ui/streamlit_app/pages/visualize.py`  
**Verify:** APP

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N20 | Medium | **FIXED** (#610) | `bfs2/ui/streamlit_app/pages/visualize.py:2646` | Streamlit cache-busting mtime token is named `_mtime_token`, so it never enters the cache key — stale tracking/feature data served | Rename to `mtime_token` in all four functions (`visualize.py:41,2646,2668`, `features.py:136`). |
| N21 | Medium | **FIXED** (#610) | `bfs2/ui/streamlit_app/pages/visualize.py:2825` | `run_export` always reports success; **5 of 6** export types emit `st.error` and `st.success` in the same run | `rglob` instead of `glob`; gate `st.success` on `output_file.exists()`. |
| N23 | Medium | **FIXED** (#610) | `bfs2/ui/streamlit_app/pages/visualize.py:2713` | `find_image_files` reads an unsorted `subdirs[0]`, one level deep — **zero** files under the real layout | Take the selected scene explicitly, `rglob`, filter to one channel, sort by parsed timepoint. |
| N22 | Low | **FIXED** (#610) | `bfs2/ui/streamlit_app/pages/visualize.py:2831` | Max-Projection export ignores every projection parameter the UI collects (mean/sum/std become max) | Dispatch on `params['proj_type']` and slice per `proj_z_range` — or delete the widgets. `proj_overlay_masks`/`proj_opacity` are ignored too. |

### Lane 10 — `fix/sql-injection-guard`

**PR title:** `fix(api): validate run_id and allowlist SQL identifiers in the analytics query builder`  
**Files owned:** `bfs2/analytics/query.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C3 | Critical | **CONFIRMED** | `bfs2/analytics/query.py:271` | SQL injection: `run_id` interpolated into a `FROM` clause at 10 sites, reachable from two routes | Validate `run_id` with the existing `_VALID_IDENTIFIER` (`query.py:56`) at every interpolation site. |
| C4 | Critical | **CONFIRMED** | `bfs2/analytics/query.py:42` | SQL guard is a denylist: 6 of 8 probe payloads passed, incl. `read_csv('/etc/passwd')` and `COPY … TO`. `where` is reachable at `app.py:679` and the service has no auth ⇒ **unauthenticated arbitrary file read/write** | Function **allowlist** + wider statement-keyword block; blank string literals first; exempt operators (`IN (`, `NOT (`) from the call check. |

### Lane 11 — `fix/seg-gpu-cpu-parity`

**PR title:** `fix(segmentation): align GPU and CPU fragment-fixer output and cut peak VRAM`  
**Files owned:** `bfs2/segmentation/postprocessing.py`  
**Verify:** GPU

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N03 | Medium | **CONFIRMED** | `bfs2/segmentation/postprocessing.py:497` | GPU fragment fixer reads the pre-modification host slice while writing the live device slice — GPU and CPU emit different masks | Mirror each reassignment into a host `result_np` **immediately after every write**; extend the parity test to two reassigned labels in one slice. |
| N04 | Low | **CONFIRMED** | `bfs2/segmentation/postprocessing.py:688` | Neighbour pre-filter issues 18 `cp.roll`s per call instead of 6 | Roll once on the single non-zero axis. **Bandwidth, not VRAM — see §3a.** |

### Lane 12 — `fix/structure-features`

**PR title:** `fix(features): stop falling back to another timepoint's compartment mask`  
**Files owned:** `bfs2/features/structure_features.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N06 | Medium | **CONFIRMED** | `bfs2/features/structure_features.py:76` | Structure features silently fall back to a different timepoint's compartment mask | Return `None` when no candidate matches `tp`; log the timepoint and skip. |
| N13 | Low | **CONFIRMED** | `bfs2/features/structure_features.py:247` | Structure-instance ownership builds a dense `(n_inst x n_comp)` int64 matrix with `np.add.at` | Sparse `np.unique(key, return_counts=True)` + segmented argmax. **A full-range `np.bincount` is equally dense — see §3a.** |

### Lane 13 — `fix/radial-3d-measures`

**PR title:** `fix(features): correct 3D axis handling in GPU radial measurements`  
**Files owned:** `bfs2/features/cp_measure_gpu/measureobjectintensitydistribution.py`  
**Verify:** GPU

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N07 | Medium | **CONFIRMED** | `bfs2/features/cp_measure_gpu/measureobjectintensitydistribution.py:302` | `get_radial_zernikes_gpu` reads Z and Y as the y/x axes on 3D masks — silently wrong Zernike values | Branch on `ndim`: use `coords[-2]`/`coords[-1]`, or raise `NotImplementedError` for 3D. |
| N08 | Low | **CONFIRMED** | `bfs2/features/cp_measure_gpu/measureobjectintensitydistribution.py:157` | `get_radial_distribution_gpu` builds a 2-axis mgrid and always raises on 3D; swallowed to a warning | Add a 3D path or raise `NotImplementedError` so the wrapper reports "unsupported", not "failed". |

### Lane 14 — `fix/remote-channel-mapping`

**PR title:** `fix(io): honour the channel-to-component map in RemoteND2Reader`  
**Files owned:** `bfs2/io/remote_file_utils.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C22 | Medium | not probed | `bfs2/io/remote_file_utils.py:677` | 10 `SIM115` sites — all have an explicit close path; stylistic only | Leave, or convert opportunistically. |
| N14 | Medium | not probed | `bfs2/io/remote_file_utils.py:2228` | `RemoteND2Reader.read_frame` ignores `_channel_to_component` — GUI preview shows a different channel than the pipeline reads | Factor the 4-line lookup from `:2787-2793` into `_component_for_channel(c)` and call it from all five sites. |

> ⚠️ **C22** — Descoped: all 10 sites have an explicit close path; EMFILE cannot occur. Lint-only — consider skipping entirely.

### Lane 15 — `fix/contact-sheet-memory`

**PR title:** `perf(visualization): bound the contact-sheet volume cache`  
**Files owned:** `bfs2/visualization/contact_sheet.py`  
**Verify:** APP

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N24 | Medium | **CONFIRMED** | `bfs2/visualization/contact_sheet.py:518` | Contact-sheet export caches every (scene, timepoint) volume in an unbounded dict | Sorting is **not** sufficient — add eviction (keep one entry, or `perf_helpers.lru_put`). |
| N28 | Low | not probed | `bfs2/visualization/contact_sheet.py:77` | Contact-sheet crop performs a full-volume `mask == object_id` scan per record | One `find_objects(mask)` per cached volume (as `plugin_spheroid_thickness.py:3517` already does). |

### Lane 16 — `fix/labelfree-trainer`

**PR title:** `fix(training): resolve label-free oversampling per dataset, not per project`  
**Files owned:** `bfs2/training/labelfree_trainer.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N31 | Medium | not probed | `bfs2/training/labelfree_trainer.py:1466` | Label-free oversampling resolves every stack's gold mask and predictions from one arbitrary project | Resolve per pair (`pair.dataset_dir`), as `labelfree_seg_eval.py:526-531` and `labelfree_trainer.py:1294,1337` already do. |
| N33 | Low | not probed | `bfs2/training/labelfree_trainer.py:1502` | Every training volume fully decoded and cast to float32 just to read `.shape` for a report table | Read the shape from the TIFF header. |

### Lane 17 — `fix/norm3d-handling`

**PR title:** `fix(segmentation): stop silently ignoring norm3D during percentile stretch`  
**Files owned:** `bfs2/segmentation/percentile_stretch.py`  
**Verify:** GPU

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N01 | Medium | **CONFIRMED** | `bfs2/segmentation/percentile_stretch.py:338` | `norm3D` (`seg_flow_norm3d`/`seg_stitch_norm3d`) silently ignored on every production segmentation preprocess | Honour `norm3D=False` in the `percentile_values is not None` branch (per-Z stretch), or reject the combination instead of dropping it. **Fix direction corrected — see §3a.** |

> ⚠️ **N01** — Descoped: NOT a per-Z stretch — the probe showed cellpose 4.2.1.1 behaves differently. Reject the combination or re-derive the fix.

### Lane 18 — `fix/outlier-splitter-z`

**PR title:** `fix(tracking): honour z anisotropy and split at every outlier`  
**Files owned:** `bfs2/tracking/outlier_splitter.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N12 | Medium | **CONFIRMED** | `bfs2/tracking/outlier_splitter.py:85` | Outlier-step splitter ignores z anisotropy and only ever splits at the first outlier | Add `z_scale` (as `plausibility_gates.py:75` does) and loop over all outlier indices. **Also use a robust scale (MAD) — see §3a.** |

### Lane 19 — `fix/overlay-alignment`

**PR title:** `fix(visualization): align plugin overlays to timepoints instead of position`  
**Files owned:** `bfs2/visualization/widgets.py`  
**Verify:** APP

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N27 | Medium | **CONFIRMED** | `bfs2/visualization/widgets.py:1361` | Plugin overlay TIFs stacked positionally with no timepoint alignment; the writer skips failed timepoints | Reuse `validate_file_alignment` (as `napari_viewer.py:742` does), or write zero volumes for skipped timepoints. |

### Lane 20 — `fix/tuner-success-detection`

**PR title:** `fix(tuning): stop scoring failed stage runs as successes`  
**Files owned:** `bfs2/tuning/runner.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N30 | Medium | **CONFIRMED** | `bfs2/tuning/runner.py:89` | Tuner scores a fully-failed stage run as a success (`"succeeded" in stdout` matches the *failure* summary) | `ok = proc.returncode == 0` (**only works after N29**), and `rmtree` each combo's scratch dir before `mkdir`. Also fix `--no-gpu` → `--gpu=False`. |

### Lane 21 — `fix/track-stats-roundtrips`

**PR title:** `perf(tracking): build track statistics on the host in one transfer`  
**Files owned:** `bfs2/tracking/tracking_statistics.py`  
**Verify:** GPU

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N09 | Medium | **CONFIRMED** | `bfs2/tracking/tracking_statistics.py:113` | Per-nucleus scalar writes into CuPy arrays make track-statistics O(N) device round-trips | Build the `(N,3)` array on the host, then one `xp.asarray`. **Measured 183x**; `use_gpu=True` is currently 103x slower than this function's own numpy path. |

### Lane 22 — `fix/pickle-hardening`

**PR title:** `chore(classification): harden model artifact loading`  
**Files owned:** `bfs2/classification/classifier.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C6 | Medium | not probed | `bfs2/classification/classifier.py:496` | Pickle deserialisation of model and diagnostic artifacts (3 sites) | Document the trust boundary; prefer a non-pickle format for the z-attenuation diagnostic blob. |

> ⚠️ **C6** — Descoped: models are pipeline-produced, not user-supplied. Cheap hardening only.

### Lane 23 — `fix/pin-ci-actions`

**PR title:** `chore: pin CI actions to immutable refs and add dependency scanning`  
**Files owned:** `github/workflows/docker.yml`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C8 | Medium | not probed | `.github/workflows/docker.yml:44` | CI: one mutable action ref (`@main`) plus ~10 tag-pinned third-party actions | Pin third-party actions to a commit SHA, starting with `jlumbroso/free-disk-space@main`. |

### Lane 24 — `fix/ci-dependency-scanning`

**PR title:** `chore: add dependency and vulnerability scanning to CI`  
**Files owned:** _cross-cutting — see item notes_  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C9 | Medium | not probed | `—` | No dependency or vulnerability scanning in any of the 20 workflows | Add `pip-audit` (or `dependency-review-action`) to the Lint job. |

### Lane 25 — `fix/provenance-timestamps`

**PR title:** `fix: use timezone-aware timestamps in provenance records`  
**Files owned:** `bfs2/utils/run_logger.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C24 | Medium | not probed | `bfs2/utils/run_logger.py:172` | Naive `datetime.now()` in provenance records (115 `DTZ005`, 0 tz-aware in run manifests) | `datetime.now(timezone.utc)` in `run_logger.py` and `io/manifest.py:473` at minimum. |

### Lane 26 — `fix/library-print-logging`

**PR title:** `refactor(preprocessing): route library prints through structured logging`  
**Files owned:** `bfs2/preprocessing/denoise_parallel.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C25 | Medium | not probed | `bfs2/preprocessing/denoise_parallel.py:862` | 198 `print()` calls in core packages bypass structured logging (148 in `preprocessing/`) | Convert non-subprocess-plumbing prints to `logger`; `segmentation/` is already clean. |

### Lane 27 — `fix/dashboard-complexity`

**PR title:** `refactor(ui): reduce dashboard builder complexity`  
**Files owned:** `bfs2/ui/dashboard/app.py`  
**Verify:** APP

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C27 | Medium | not probed | `bfs2/ui/dashboard/app.py:2611` | Functions of extreme size/complexity (peak: `build_dash_app`, complexity 210, 852 statements) | Do not big-bang refactor; extract only where a phase below already touches the function. |

> ⚠️ **C27** — Descoped: no standalone refactor PR. Extract only inside lanes already touching the function.

### Lane 28 — `fix/precommit-hooks`

**PR title:** `chore: re-enable the type-checker hook in pre-commit`  
**Files owned:** `.pre-commit-config.yaml`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C28 | Medium | not probed | `.pre-commit-config.yaml:38` | Pre-commit runs neither the type checker nor tests (both hooks commented out) | Re-enable the mypy hook once phase 13a-13b is green. |

### Lane 29 — `fix/cp-monkeypatch-guard`

**PR title:** `fix(features): guard the cp_measure monkeypatch behaviour`  
**Files owned:** `bfs2/features/cp_measure_wrapper.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C7 | Medium | not probed | `bfs2/features/cp_measure_wrapper.py:165` | `exec(compile(...))` monkeypatch gated on exact upstream source text | Leave the patch; make the pattern-miss path fail loudly instead of degrading to missing columns. |

### Lane 30 — `fix/denoise-arity`

**PR title:** `fix(preprocessing): correct the denoise statistics accumulator arity`  
**Files owned:** `bfs2/preprocessing/denoise_cp3_runner.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C14 | Medium | not probed | `bfs2/preprocessing/denoise_cp3_runner.py:2744` | Denoise statistics accumulator called with wrong arity (2 sites) | Pass `seen`. **Unreachability re-proved by probe** — `--threaded` is `store_true default=True`, argparse rejects every false spelling, nothing in the tree negates it. |

> ⚠️ **C14** — Descoped: one-line arity fix ONLY. Branch is unreachable (`--threaded` cannot be false) — do not add a negation flag.

### Lane 31 — `fix/subprocess-check`

**PR title:** `fix: check the subprocess return code in process_and_train`  
**Files owned:** `bfs2/tools/process_and_train.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C21 | Medium | not probed | `bfs2/tools/process_and_train.py:733` | `subprocess.run` without `check=` — 1 genuinely unchecked site of 9 | Check the return code of the beaker submit before `processed.append(project)`. |

> ⚠️ **C21** — Descoped: fix `tools/process_and_train.py:733` ONLY — the other 8 sites check `returncode`.

### Lane 32 — `fix/dask-loader-shapes`

**PR title:** `fix(visualization): declare true per-file shapes in lazy stacks`  
**Files owned:** `bfs2/visualization/dask_loaders.py`  
**Verify:** APP

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N25 | Low | **CONFIRMED** | `bfs2/visualization/dask_loaders.py:161` | `create_lazy_stack` declares the first file's shape for every timepoint; Dask does not validate | Read every file's header and declare each chunk's true shape, or skip/raise on mismatch. |
| N26 | Low | **CONFIRMED** | `bfs2/visualization/dask_loaders.py:119` | `get_tiff_metadata` returns a hardcoded fake `(101,1400,1640)/uint16` on any read failure | Re-raise or return `None`; never invent dimensions. Also route the warning through `logger`, not `print`. |

### Lane 33 — `fix/cli-bind-and-noqa`

**PR title:** `fix(cli): default the service bind to localhost`  
**Files owned:** `bfs2/cli.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C11 | Low | not probed | `bfs2/cli.py:3549` | Service binds `0.0.0.0` by default | Default to `127.0.0.1`. |
| C33 | Low | not probed | `bfs2/cli.py:4856` | 69 unused unpacked variables (`RUF059`, `bfs2/` scope) | `--fix` where safe. |

### Lane 34 — `fix/blackref-header-read`

**PR title:** `perf(preprocessing): read TIFF shape from the header instead of decoding`  
**Files owned:** `bfs2/preprocessing/black_reference.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N05 | Low | not probed | `bfs2/preprocessing/black_reference.py:1894` | Whole first raw TIFF decompressed just to read two shape integers, once per scene | `with tifffile.TiffFile(...) as tf: tf.series[0].shape`. |

### Lane 35 — `fix/hungarian-sync`

**PR title:** `perf(tracking): hoist the device transfer out of the Hungarian matching loop`  
**Files owned:** `bfs2/tracking/iou_matching.py`  
**Verify:** GPU

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N10 | Low | **CONFIRMED** | `bfs2/tracking/iou_matching.py:478` | `gpu_overlap_hungarian` syncs the device once per assignment inside the matching loop | Move the existing `cost_np = cp.asnumpy(cost_gpu)` (`:508`) above the loop. **Measured: 60% of the function's wall time.** |

### Lane 36 — `fix/features-skip-scan`

**PR title:** `perf(features): replace iterrows() in the skip-if-exists scan`  
**Files owned:** `bfs2/features/batch_processor.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N11 | Low | not probed | `bfs2/features/batch_processor.py:2448` | Skip-if-exists reads the whole features CSV with `DataFrame.iterrows()` | `drop_duplicates()` then `set(zip(...))`. |

### Lane 37 — `fix/gpu-total-memory`

**PR title:** `fix(utils): read total_memory in the detect_gpus torch fallback`  
**Files owned:** `bfs2/utils/gpu_scheduler.py`  
**Verify:** GPU

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| N32 | Low | **CONFIRMED** | `bfs2/utils/gpu_scheduler.py:133` | `detect_gpus()` torch fallback reads a nonexistent `total_mem`, so every GPU reports "CUDA Device N" / 0 bytes | `total_memory`; split the two calls so one failure does not discard the other's result. |

### Lane 38 — `fix/cache-key-hashes`

**PR title:** `chore(ui): strengthen cache-key hashes`  
**Files owned:** `bfs2/ui/streamlit_app/perf_helpers.py`  
**Verify:** APP

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C10 | Low | not probed | `bfs2/ui/streamlit_app/perf_helpers.py:139` | Weak hashes (`sha1`/`md5`) at 6 cache-key sites | Add `usedforsecurity=False` (silences the scanner; not a vulnerability). |

### Lane 39 — `fix/unused-noqa`

**PR title:** `chore: remove genuinely unused noqa directives`  
**Files owned:** `bfs2/preprocessing/channel_alignment.py`  
**Verify:** CI

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| C32 | Low | not probed | `bfs2/preprocessing/channel_alignment.py:1017` | Unused `noqa` directives — **12** under `--select ALL` (not 156; see §2) | `ruff check --select RUF100 --fix` under the full ruleset. |

> ⚠️ **C32** — Descoped: do the 12 genuinely-unused `noqa` under `--select ALL`; the '156' figure is unreproducible.

### Lane 40 — `fix/glcm-chunk-arrays`

**PR title:** `fix(features): repair the chunked GLCM path on GPU`  
**Files owned:** `bfs2/features/cp_measure_gpu/measuretexture.py`, `tests/test_features/test_features_oom_phase3.py`  
**Verify:** GPU

| ID | Sev | Evidence | Location | Defect | Fix direction |
|---|---|---|---|---|---|
| M01 | Low | **CONFIRMED (re-classified)** | `tests/test_features/test_features_oom_phase3.py:126` | **Test bug, not a production bug.** The fake-CuPy shim patches `module.cp` but not `to_gpu` (imported from `.backend`), so on a box with real CuPy a device array meets the NumPy shim | Redirect `to_gpu` in `_install_fake_cp`. Production chunking verified working on a real GPU. |
| M02 | Low | **CONFIRMED** | `tests/test_features/test_features_oom_phase3.py:463` | **Test bug, not a production bug.** `test_f5_bbox_cropped_edt_matches_full_volume[2]` and `[3]` call `np.asarray()` on the CuPy arrays returned by `_compute_radius_stats_gpu`, which raises. The traceback contains no `bfs2/` frame — production code is correct | Use `cp.asnumpy(...)` / `.get()` before `np.testing.assert_allclose`. Same `@pytest.mark.unit` → `@pytest.mark.gpu` question as M01. |

**Re-classified 2026-08-06 — this was filed wrong.**

M01 was originally recorded as **High, production-reachable**, on the reasoning
that the traceback pointed at `measuretexture.py:845` and `get_texture_gpu`
declares NumPy inputs. That inference was wrong.

The real cause is the test harness. `_make_fake_cp` builds a NumPy-backed CuPy
shim and patches `module.cp`, but `to_gpu` is imported from `.backend` and was
left alone. On a machine with real CuPy, `to_gpu` returns a genuine device array
while every `cp.*` call in the same function returns NumPy — mixing them raises
`Implicit conversion to a NumPy array is not allowed`. On CI (no CuPy) both are
NumPy, the types agree, and it passes.

**Production is fine.** Driving the real chunked path with real CuPy at
`_GLCM_CHUNK_SIZE` = 2 and 1000 succeeds and both agree. There is no missing
texture column, and no user-facing defect.

**The lesson:** a traceback frame inside production code does not mean the defect
is in production code. Reproducing standalone takes a minute and would have shown
this immediately. M02 is the same class and was classified correctly only because
its traceback contained no `bfs2/` frame at all.

---

## 6. Do not implement

| ID | Why |
|---|---|
| **C16** — "string method on a `Path` renames files" | **Not a bug, and was wrong when written.** `path_utils.py:573` coerces every element to `str` before the cited line. The mypy `call-arg` error that seeded it is a false positive. Suppress the diagnostic locally; do not change working code. |
| **C34** — 2 mutable class-attribute defaults | Both are read-only validation constants; nothing mutates them, so cross-instance sharing is intended. Pure lint conformance on 2 lines. |

Eleven further items are **narrowed rather than dropped** — see the ⚠️ notes in §5 (C6, C14,
C18, C19, C21, C22, C23, C27, C31, C32, N01). Implementing their original wording would be
churn, unreviewable, or a regression.

---

## 7. Mypy re-enablement (lane 02, staged)

The project disables **18** mypy error codes. Measured at `b515f91f`: **887 errors across 14
codes in 94 files**. Re-enabling a code means either fixing every site or scoping the enable.

| Stage | Codes | Errors | Recommendation |
|---|---|---|---|
| 13a | `no-any-return`, `truthy-function`, `valid-type`, `list-item` | ~4 | Fix all — free, do it today |
| 13b | `call-overload` 9, `return-value` 18, `no-redef` 24, `var-annotated` 24, `index` 26, `call-arg` 27 | 128 | Fix all; `call-arg` proves C12/C13/C15 fixed and stops recurrence |
| 13c | `union-attr` 65, `operator` 90, `misc` 94 | 249 | Fix all, one code per PR |
| 13d | `attr-defined` | 102 | **Per-module override**, not global — ~76 are dynamic numpy/cupy attributes |
| 13e | `assignment` 167, `arg-type` 237 | 404 | **Do not do as one PR.** Scope per package; heavily numpy-driven |

`annotation-unchecked` and `import-untyped` are **not** diagnostic about our code and stay off.

Re-enable `call-arg` before the security work (lane 01) so that lane lands on a tree where mypy
actually checks call sites. `path_utils.py:590` will still emit a false-positive `call-arg` —
narrow it with a targeted `# type: ignore[call-arg]` and a comment.

---

## 8. Intake — folding in other reviews

ID namespaces are reserved so parallel reviews never collide. **Existing IDs never renumber** —
in-flight worktrees reference them.

| Prefix | Source |
|---|---|
| `C##` | PR #577 consolidated audit (2026-07-25), re-triaged at HEAD |
| `N##` | Adversarial multi-agent sweep (2026-08-04/05) |
| `R##` | *Reserved* — CodeRabbit / GitHub review findings |
| `M##` | Manual review findings — **in use** (M01, M02) |
| `X##` | *Reserved* — external / user-reported |

**To add an item:** assign the next free ID in its namespace → fill every column including an
evidence status → check §3 for its file → place it in the lane that already owns that file,
creating a new lane only if none does. **Never split one file across two lanes.**

If an incoming review duplicates an existing item, keep the existing ID and add the new source as
corroboration — do not create a second entry.

---

## 9. Progress

| Lane | Branch | Status | PR | Owner |
|---|---|---|---|---|
| 01 | `fix/service-api-hardening` | ☑ implemented | #605 | — |
| 02 | `fix/tooling-config` | ◐ partial (C29 + mypy 13a) | #608 | — |
| 03 | `fix/omezarr-converter` | ☑ implemented | #606 | — |
| 04 | `fix/segmentation-steps-api` | ☐ not started | — | — |
| 05 | `fix/cli-exit-codes` | ☑ implemented | #602 | — |
| 06 | `fix/classifier-train-api` | ☑ implemented | #607 | — |
| 07 | `fix/perf-object-scans` | ☑ implemented (re-scoped) | #612 | — |
| 08 | `fix/cross-cutting-c18` | ☐ not started | — | — |
| 09 | `fix/visualize-export` | ☑ implemented | #610 | — |
| 10 | `fix/sql-injection-guard` | ☑ implemented | #604 | — |
| 11 | `fix/seg-gpu-cpu-parity` | ☐ not started | — | — |
| 12 | `fix/structure-features` | ☐ not started | — | — |
| 13 | `fix/radial-3d-measures` | ☐ not started | — | — |
| 14 | `fix/remote-channel-mapping` | ☐ not started | — | — |
| 15 | `fix/contact-sheet-memory` | ☐ not started | — | — |
| 16 | `fix/labelfree-trainer` | ☐ not started | — | — |
| 17 | `fix/norm3d-handling` | ☐ not started | — | — |
| 18 | `fix/outlier-splitter-z` | ☐ not started | — | — |
| 19 | `fix/overlay-alignment` | ☐ not started | — | — |
| 20 | `fix/tuner-success-detection` | ☐ not started | — | — |
| 21 | `fix/track-stats-roundtrips` | ☐ not started | — | — |
| 22 | `fix/pickle-hardening` | ☐ not started | — | — |
| 23 | `fix/pin-ci-actions` | ☐ not started | — | — |
| 24 | `fix/ci-dependency-scanning` | ☐ not started | — | — |
| 25 | `fix/provenance-timestamps` | ☐ not started | — | — |
| 26 | `fix/library-print-logging` | ☐ not started | — | — |
| 27 | `fix/dashboard-complexity` | ☐ not started | — | — |
| 28 | `fix/precommit-hooks` | ☐ not started | — | — |
| 29 | `fix/cp-monkeypatch-guard` | ☐ not started | — | — |
| 30 | `fix/denoise-arity` | ☐ not started | — | — |
| 31 | `fix/subprocess-check` | ☐ not started | — | — |
| 32 | `fix/dask-loader-shapes` | ☐ not started | — | — |
| 33 | `fix/cli-bind-and-noqa` | ☐ not started | — | — |
| 34 | `fix/blackref-header-read` | ☐ not started | — | — |
| 35 | `fix/hungarian-sync` | ☐ not started | — | — |
| 36 | `fix/features-skip-scan` | ☐ not started | — | — |
| 37 | `fix/gpu-total-memory` | ☐ not started | — | — |
| 38 | `fix/cache-key-hashes` | ☐ not started | — | — |
| 39 | `fix/unused-noqa` | ☐ not started | — | — |
| 40 | `fix/glcm-chunk-arrays` | ☑ implemented | #609 | — |

---

## 10. Implementation notes — traps found while working lanes

Recorded from lanes 01, 05 and 10. These generalise; read before touching a lane
that handles paths, validation, or GPU-adjacent tests.

- **Check git history before adding path handling.** Lane 01 reintroduced
  `cfc8005d` ("preserve cloud URLs in batch preprocess input — don't Path-mangle")
  by resolving client paths: `s3://bucket/x.nd2` became `<cwd>/s3:/bucket/x.nd2`
  and no reader could fetch it. `git log --grep` on the concept first.
- **Validate at the trust boundary, not in the worker.** Confining paths inside a
  background job returned 200 with a job id, so the caller only learned of the
  rejection by polling — and `HTTPException` raised there has no request context
  to render it. Validate in the endpoint; handlers take validated values.
- **An audit's suggested fix can be wrong.** C3 said to use `_VALID_IDENTIFIER`,
  which rejects hyphens that `catalog.register_run` explicitly accepts — it would
  have made hyphenated run_ids registerable but unqueryable. Check the fix
  direction against the code, not just the finding.
- **Test the legitimate input, not only the attack.** Two rounds of false
  positives on the SQL guard (`track_id IN (1,2)`, then `CAST`/`date_trunc`/
  `corr`). A guard that breaks ordinary queries is worse than the hole it closes.
- **A GPU test marked `@pytest.mark.unit` passes in CI via the CPU fallback** and
  fails on every GPU box (M01, M02). CI green is not evidence for GPU paths.
- **Severity in this register can be low.** C3 parsed to Medium from an arrow-form
  cell; C4 was Medium but is unauthenticated arbitrary file read/write. Re-rate
  from the probe, not the inherited row.
- **A fix that only half-lands can be worse than the bug.** C13 made classifier
  training reachable for the first time; the newly-reachable code then emitted
  *confidently wrong* class labels (every label shifted by one) with a CV
  accuracy of 1.000. Whenever a fix unblocks a path that never ran, treat
  everything downstream of it as unverified.
- **Test the change, not the code around it.** Four times across lanes 01/03/06
  a test passed while the new branch never executed: `factor=2` never reached
  the thin-axis branch, `use_gpu=False` never reached the GPU-mismatch branch,
  and asserting column names never checked label *values*. Vary every parameter
  the new logic keys on, and assert values rather than shapes.
- **A contract Literal is not a guarantee.** `ClassificationRequest.classifier_type`
  declares five values; three were not registered names, and one changes
  (`ridge` → `ridge_gpu`) depending on whether CuPy is installed.

---

## 11. Lane 07 (C23) — re-scoped after investigation

**The cited hot site is dead code.** `measureobjectintensity.py:95` sits inside
`_compute_quartiles_gpu`, which has **zero callers**, is not exported, and is not
in the `bulk.py` measurement registry. `backend.py:1172/1186`
(`process_objects_parallel`) is likewise uncalled. The plan's claim that the
former is "enabled by default" does not hold.

A vectorised replacement was written and measured on 2× RTX PRO 5000 Blackwell
before this was discovered — **3.0x / 12.3x / 28.1x / 85.5x / 207x** at
16/64/144/512/1200 labels, exact in float64 and within half a float32 eps. It was
**reverted**: optimising code that never runs is the same churn §5 rejects for the
CPU-fallback sites.

Two further corrections for whoever picks this up:

- **`bincount` cannot express the quartile loop.** Quartiles need each label's
  values *sorted*, not summed. The working approach is a single `lexsort` plus
  per-label offsets — a segmented sort, not a reduction.
- **Beware the warm/cold benchmark trap.** The first measured size showed the
  vectorised path 0.6x *slower*; that was kernel-compilation warmup. Warm both
  paths before comparing, or the conclusion inverts.

### Real targets, with ownership

| Site | Callers | Lane |
|---|---|---|
| `measurecolocalization.py:159,238,335` | 4 each | **unowned — start here** |
| `measureobjectintensitydistribution.py:164,193,296` | 4 each | **lane 13 (N07/N08)** — do it there, not here |
| `_compute_quartiles_gpu`, `process_objects_parallel` | 0 | dead; candidates for deletion, not optimisation |
- **A traceback frame in production code does not locate the defect.** M01 was
  filed High/production because the frame said `measuretexture.py:845`; the real
  cause was a test shim that patched `module.cp` but not `to_gpu`. Reproducing
  standalone takes a minute and settles it. Two of the three "production" GPU
  failures found this session were harness bugs.

---

## 12. Lane 07 outcome — C23 closed as re-scoped (#612)

Two commits, deliberately separable:

- **Dead code deleted** (106 lines). `_compute_quartiles_gpu` and
  `process_objects_parallel` had zero callers. C23's cited "hot, enabled by
  default" site was inside the first one and never ran.
- **Manders/RWC de-looped.** Numerically **exact** (0.000e+00), but with **no
  measured speedup** — see below. Costes keeps its loop; grouping measured slower
  because it is dominated by its per-label bisection.

### GPU benchmarking on this box is not currently reliable

Recorded because it cost several hours and will otherwise be repeated:

- Both GPUs carry 4.5 GB / 7.6 GB allocated by processes `nvidia-smi` cannot
  enumerate under WSL2. Wall-clock reflects that contention.
- A call whose body **profiles at 4 ms** measured **3.9 s** wall-clock.
- Concurrent benchmark jobs silently corrupt each other's numbers; every
  colocalization timing quoted before the final serialized run was wrong.
- The tool's 120 s foreground limit truncates GPU benchmarks — run them with
  `run_in_background`, and a 41-minute serialized attempt still could not finish
  one min-of-5 pass over the old code.

**Rule for the remaining GPU lanes (11, 13, 17, 21, 35, 37): verify exactness,
and do not claim a speedup from this machine.**
