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

## 2a. GPU verification status (2026-08-07)

Run with `scripts/gpu_ab_verify.py`; full method and caveats in
`docs/GPU_VERIFICATION_RUNBOOK_2026-08.md`. Each item ran both variants in separate
subprocesses with `bfs2` resolved from its own worktree (asserted, not assumed), with all
worktrees confirmed in-sync with their pushed branches.

Fourteen probes, all reporting PASS. **A PASS is not one kind of evidence.** `VERIFIED-GPU`
below means numbers were compared and behaved as the fix requires. `BEHAVIOUR-ONLY` means the
probe established that a code path now raises — which is *not* a correctness verdict and is
not sufficient to call the underlying measurement fixed.

| Item(s) | PR | Probe | Verdict | Evidence |
|---|---|---|---|---|
| N32 | #619 | `n32_detect_gpus` | **VERIFIED-GPU** | main `"CUDA Device 0"` / 0 bytes → branch real name / 51.3 GB |
| C23 | #612 | `c23_manders`, `c23_rwc`, `c23_costes` | **VERIFIED-GPU** | 140 objects, `max\|delta\| = 0` on all three |
| N03, N04 | #619 | `n0304_neighbor_labels` | **VERIFIED-GPU** | 47 labels, identical set |
| N09 | #619 | `n09_track_stats` | **VERIFIED-GPU** | 219 tracks x 6 fields = 1314 values, identical |
| N10 | #619 | `n10_hungarian` | **VERIFIED-GPU** | real data: 61236 cost values + 243+243 matched ids, identical |
| N15 | #606 | `n15_zarr_zero_chunks` | **VERIFIED-GPU** | real data: main published a zero-filled timepoint and reported `success=1 failed=0`; branch refuses (`success=0 failed=1`) |
| N16 | #606 | `n16_thin_z_pyramid` | **VERIFIED-GPU** | real data (derived): main returns Z=0 (sum 0); branch returns Z=1 (sum 89511) |
| N17, N19 | #606 | `n1719_io_counts`, `n19_mask_prescan_io` | **VERIFIED-GPU** | real data, **counted not timed**: 16 → 8 reads, 109.1 → 54.5 MB |
| N07 | #619 | `n07_radial_zernikes` | **BEHAVIOUR-ONLY — measure DISABLED** | main returns wrong numbers; branch raises `NotImplementedError`. The 3D Zernikes are not computed at all; the wrapper logs "skipped" at INFO and the columns are absent. **Not accepted as a correctness fix** — needs product sign-off on losing the measurement |
| N08 | #619 | `n08_radial_distribution` | **BEHAVIOUR-ONLY — measure DISABLED** | 3D refused on **both** sides; only the message improved (cryptic `IndexError` → legible `NotImplementedError`). No measurement gained. **Not a correctness fix** |
| N01 | #619 | `n01_norm3d` | **BEHAVIOUR-ONLY** | main silently accepts; branch raises on the contradictory 4D case. The guard is unreachable unless `percentile_values` is supplied |

**N07/N08 follow-up:** a real 3D implementation is attempted separately on
`fix/radial-3d-measures` (lane 13, **not started**). It may return *not feasible* —
`cp_measure` has no 3D definition for either measure, so there is no reference to validate a
3D result against. Until that lane lands, treat 3D radial distribution and 3D radial Zernikes
as **unavailable**, and do not count N07/N08 toward #619's correctness gate.

**Not verified — do not read absence as evidence:** M01/M02 (#609 — run the phase-3 tests on
a GPU box), `z_attenuation` (#608 — needs a >10 GB volume, though see the runbook: the actual
`strict=True` change is a list-length invariant testable with small files). An earlier
revision of this section also listed N10, N15, N16, N17 and N19 here; they were subsequently
covered on real data and are in the table above.

### UI verification (`/verify-app`, 2026-08-07, real data)

Both apps started clean against `F:\Test_AdversarialVerify_GPU` — no exceptions, 678/679
parameters hydrated, GPU detected.

| Item | PR | Status | Evidence |
|---|---|---|---|
| N23 scene discovery | #610 | **VERIFIED-APP** | "No TIF image directories found" cleared; Image/Mask Source selectors populated from the real nested layout |
| N22 projection params | #610 | **VERIFIED-APP** | same input exported twice: `mean` → float64, mean=21.48, max=97.4; `max` → uint16, mean=62.48, max=408 |
| N21 export success | #610 | **VERIFIED-APP** | reported success *and* the file was on disk |
| N26 fake TIFF metadata | #620 | **VERIFIED** | `main` returns hardcoded `(101, 1400, 1640)` uint16 for an unreadable file; #620 raises `OSError` |
| N25 lazy-stack shapes | #620 | **INCONCLUSIVE** | every mask in the dataset shares a shape, so the differing-shape path never executed — not a pass |
| N24 contact-sheet memory | #620 | **NOT VERIFIED** | behind a napari launch |
| N27 overlay alignment | #620 | **NOT VERIFIED** | behind a napari launch |

**#620's napari surface remains unverified.** napari 0.7.0 imports and `DISPLAY` is available
(WSLg), but a native Qt window cannot be driven through the browser tools. It needs a human
at the keyboard, and it is where N24 and N27 actually live.

Two new defects fell out of this run: **M07** (Format selector ignored) and **M08** (float64
projections). A third apparent finding — an absolute Export Directory being concatenated onto
the project root — was **operator error, not a defect**: the field is pre-seeded with
`default=str(project_root / "visualizations")` and the new value was typed without clearing it,
so it appended. Recorded here because a plausible-looking bug report that turns out to be a
mis-typed field is exactly the kind of thing that wastes a later reader's afternoon.

### Performance regressions are NOT verifiable on this machine

A null A/A run — `main` against **itself** — produced a median ratio of 1.041x with a range
of **0.974 to 3.309x** and **224% round-to-round spread**, while the contention canary read
clean at 0.4%. The machine reports `main` as up to 3.3x faster than `main`.

**Nothing below roughly a 2x effect is measurable here.** Every performance figure attached
to C23, N04, N09, N10, N17 and N19 in this register is therefore **unproven** — those items
are confirmed not to change results and are not confirmed to have made anything faster.
Establishing that needs a machine with exclusive GPU access.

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
| 07 | `fix/perf-object-scans` | features | C23 | High | GPU |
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

> **Lane 07 (C23) — re-scoped.** **CONFIRMED (re-scoped)** `bfs2/features/cp_measure_gpu/measurecolocalization.py:159` Per-object `mask == id` full-volume scans. **The previously cited site is DEAD CODE** — see the lane-07 note below Vectorise the *live* sites in `measurecolocalization.py` (3 fns, 4 callers each).

> **C8 — decision, not a lane.** **DECISION 2026-08-07** `.github/workflows/` **SHA pinning was tried on #617 and reverted.** CodeRabbit flagged it from repo *Learnings*: this repo uses tag-based action refs consistently and Dependabot bumps them weekly, so SHA-pinning one workflow leaves `docker.yml` on a different policy from every sibling (`actions/checkout@v7` etc.) and splits action maintenance. The register recommended SHA pinning without knowing that convention had already been settled. **What actually shipped:** the real defect C8 named — the MUTABLE BRANCH ref `jlumbroso/free-disk-space@main` — is now `@v1.3.1`, and the four SHA pins are back to `@v4`/`@v6`/`@v7`. The `test_third_party_actions_in_docker_workflow_are_sha_pinned` gate was deleted (it encoded the rejected policy as a permanent CI check); the mutable-branch guard stays, with its remedy text corrected to name a version tag. Adopting SHA pinning would need one repo-wide change including Dependabot config — not a per-PR decision.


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
| C26 | High | **CONFIRMED** | `pyproject.toml:438` | mypy configured to a near-no-op: **8** error codes disabled, all global (13a removed four of the original 18, 13b cleared six more and deleted every per-module override), `disallow_untyped_defs = false` | Staged re-enable — see **§7**. Stages 13a and 13b are done (10 of 18 codes now gated, no grandfathering); 13c/13d/13e remain. mypy is BLOCKING in CI as of #691. |
| C17 | Medium | **CONFIRMED** | `pyproject.toml:438` | **454** mypy errors suppressed by configuration (8 codes, 68 files) after stage 13b, measured under the flags CI actually passes; it was 560 before 13b, and is **1025 / 120 files** under mypy's stricter defaults. Against the strict-flag baselines (887/94 at `b515f91f`, 612/78 before that) the debt had been GROWING | Same action as C26; this is the measurement, C26 is the cause. Both flag sets and the per-stage split are in **§7** — a count without its flags is meaningless here. |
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
| N07 | Medium | **CONFIRMED** | `bfs2/features/cp_measure_gpu/measureobjectintensitydistribution.py:302` | `get_radial_zernikes_gpu` reads Z and Y as the y/x axes on 3D masks — silently wrong Zernike values | Branch on `ndim`: use `coords[-2]`/`coords[-1]`, or raise `NotImplementedError` for 3D. **Implemented: the refusal** (`cp_measure` has no 3D Zernike definition). **The 3D measure is DISABLED, not fixed** — `_require_2d` raises, the wrapper catches `NotImplementedError` and logs "skipped (unsupported input)" at INFO, and a 3D run finishes successfully with the radial-Zernike columns absent. **Not a correctness fix; needs product acceptance of the capability loss.** Probe evidence is `branch-refuses` behaviour only — see §2a. Real 3D implementation attempted separately on `fix/radial-3d-measures` (this lane); **not started**, and may return *not feasible* (no 3D reference exists in `cp_measure` to match against). |
| N08 | Low | **CONFIRMED** | `bfs2/features/cp_measure_gpu/measureobjectintensitydistribution.py:157` | `get_radial_distribution_gpu` builds a 2-axis mgrid and always raises on 3D; swallowed to a warning | Add a 3D path or raise `NotImplementedError` so the wrapper reports "unsupported", not "failed". **Implemented: the refusal** — a cryptic `IndexError` became a legible `NotImplementedError`, logged INFO "skipped" instead of WARNING "failed". **3D radial distribution remains DISABLED**; it never worked, and no measurement was gained. **Not a correctness fix.** Same follow-up and same *not feasible* risk as N07. |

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
| N01 | Medium | **CONFIRMED** | `bfs2/segmentation/percentile_stretch.py:338` | `norm3D` (`seg_flow_norm3d`/`seg_stitch_norm3d`) silently ignored on every production segmentation preprocess | Honour `norm3D=False` in the `percentile_values is not None` branch (per-Z stretch), or reject the combination instead of dropping it. **Fix direction corrected — see §3a.** **Implemented: the rejection.** Probing established there was nothing to honour on 3D: cellpose 4.2.1.1 `normalize_img` treats a 3D array as YXC and normalizes it as one block regardless of `norm3D`. The guard covers the contradictory case only (4D + `norm3D=False` + `percentile_values`) and is **unreachable unless `percentile_values` is supplied**. **VERIFIED-GPU 2026-08-07** (`n01_norm3d`). |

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
| C8 | Medium | not probed | `.github/workflows/docker.yml:44` | CI: one mutable action ref (`@main`) plus ~10 tag-pinned third-party actions | ~~Pin third-party actions to a commit SHA~~ **— REJECTED, see below.** Original wording: pin to a commit SHA, starting with `jlumbroso/free-disk-space@main`. |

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
| C28 | Low | **PARTIALLY RESOLVED** (2026-08-23) | `.pre-commit-config.yaml:55` | The mypy hook is **enabled** — a `local`/`system` hook with `pass_filenames: false`. Only `pytest-check` is still commented out (lines 65-67) | Remaining: decide whether pre-commit should run tests at all. A full-package mypy run already costs minutes, so pytest there may not be wanted. |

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
| N32 | Low | **CONFIRMED** | `bfs2/utils/gpu_scheduler.py:133` | `detect_gpus()` torch fallback reads a nonexistent `total_mem`, so every GPU reports "CUDA Device N" / 0 bytes | `total_memory`. **VERIFIED-GPU 2026-08-07** (`n32_detect_gpus`): main returned `"CUDA Device 0"` / **0 bytes**, branch returns the real device name and **51.3 GB**; split the two calls so one failure does not discard the other's result. |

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
| M07 | Medium | **FIXED (#610)** | `bfs2/ui/streamlit_app/pages/visualize.py:2836,2957` | **The Export "Format" selector is ignored — it sets only the file extension.** Line 2836 builds the name as `f"{export_name}.{export_format.lower()}"`, but every writer is `tifffile.imwrite`. Selecting **PNG** produces a file named `.png` that `file(1)` identifies as `TIFF image data`; `imageio.imread` refuses it outright. Observed on real data during `/verify-app` of #610. Pre-existing — `main` has the same four `tifffile.imwrite` calls — but #610 rewrote `export_max_projection`, so the hunk is in its diff. | **Fixed in #610.** Narrower than first filed: the feature-heatmap, montage and timepoint-series exporters *already* branch on `output_file.suffix`; only `export_max_projection` -- the function #610 rewrote -- wrote unconditionally. `_write_projection_image` now matches that existing pattern, min-max scales floats to uint16 for PNG/JPEG (TIFF keeps exact values), and raises a specific `ValueError` for SVG/PDF instead of emitting a TIFF under those extensions. Four tests; the PNG magic-number assertion is discriminating (the old `tifffile` path writes `II*\x00`). |
| M08 | Low | **FIXED (#610) — original premise WRONG** | `bfs2/ui/streamlit_app/pages/visualize.py:2955` | **`mean`/`std`/`sum` projections are written as 64-bit.** `max` is cast back to the source dtype; the others are left promoted. A direct consequence of #610 honouring `proj_type` (N22), since `main` only ever produced uint16 max projections. | **The filed rationale ("many viewers cannot open float64") was WRONG and is retracted.** Re-tested: with a correct `.tif` extension, both `imageio` and OpenCV read float64 TIFFs fine. The unreadable file observed during `/verify-app` was TIFF bytes under a `.png` extension — that is **M07**, not this. What survives is only a size/convention point: 64-bit doubles the file with no precision to gain from a uint16 source. **Fixed in #610** by narrowing to the 32-bit type of the same kind, guarded so a value that would not fit is left alone rather than silently wrapping. Note `sum` over an unsigned source promotes to **uint64**, not float64 — a float64-only narrowing missed it entirely, caught by parametrising the test over mean/std/sum. |
| M09 | Medium | **CONFIRMED (CodeRabbit CLI + GitHub, #610)** | `bfs2/ui/streamlit_app/pages/visualize.py:2937` | **The visualization export path passes untyped `params: dict` instead of the typed Request/Result contracts required by CLAUDE.md.** `run_export` dispatches to six exporters — `export_max_projection`, `export_zstack_movie`, `export_track_overlay`, `export_feature_heatmap`, `export_montage`, `export_timepoint_series` — all sharing the same untyped signature, and `bfs2/types/` has no export request type. Raised independently by the local CLI and the GitHub bot on #610. | Add the export Request (and Result) dataclasses to `bfs2/types/`, convert all six exporters and their call sites, update the UI and tests. **Deliberately NOT done in #610**: that PR is a bug-fix branch already carrying seven commits, and converting the whole export path would need its own review cycle — folding it in guarantees #610 does not merge. Own PR, `refactor(ui): typed contracts for the export path`. |
| M10 | High | **CONFIRMED (measured on GPU, #619 agent)** | `bfs2/features/cp_measure_gpu/measureobjectintensitydistribution.py` (`get_radial_zernikes_gpu`) | **The GPU radial Zernikes do not reproduce the cp_measure/centrosome reference numerically.** Found while attempting a CodeRabbit-requested assertion on #619 that the GPU values match the CPU reference: the agent measured on real hardware first and the assertion could not pass, because the values genuinely diverge (not a tolerance issue). The finding was therefore dismissed on #619 as un-implementable *as specified*, and the underlying divergence filed here. Note this is the **2D** path — the separate 3D case is N07, where the branch now refuses rather than returning wrong numbers. | Reproduce the divergence against cp_measure on a small known input, decide whether the GPU implementation or the reference is wrong, then either correct the GPU maths or document the deviation and stop advertising parity. **Owner: #612** (`fix/perf-object-scans`) owns `cp_measure_gpu/`; #619 correctly did not touch it. |
| M04 | Medium | **CONFIRMED (CodeRabbit, #608)** | `bfs2/classification/diagnostics.py:466` | **Binary ROC plots the positive-class curve twice, labelling one copy as the negative class.** `label_binarize` returns ONE column for two classes, so the `y_bin.shape[1] > 1` else-branch reuses `roc_curve(y_bin.ravel(), y_proba[:, 1])` for every class name. Pre-existing logic — #608 only added `strict=False` and reformatted this hunk, so it was dismissed there as out of scope. | Expand `y_bin` to two one-vs-rest columns, or plot only the positive-class curve. Needs a binary regression test. Owner: a classification lane, not a config PR. |
| M05 | Medium | **CONFIRMED (CodeRabbit, #608)** | `bfs2/classification/diagnostics.py:542` | **`prefix` is not validated before being used to build report paths**, so a path separator or an absolute path escapes `output_dir` — the plots and `open(summary_path, "w")` then write outside the selected directory. Pre-existing; #608 only touched the hunk mechanically. | Restrict `prefix` to a single filename component (reject separators, `..`, and absolute paths). Same confinement shape as `confine_path` in #605. |
| M06 | High | **CONFIRMED (CodeRabbit, #608)** | `bfs2/postprocessing/omezarr_converter.py:762` | **Raising inside `_compressor_stage` deadlocks the pipeline.** The compressor stops draining `read_q`; `_reader_stage` blocks forever on its "blocks when full" `read_q.put()` (:721); and `reader_thread.join()` (:856) runs BEFORE the `_thread_errors` check (:860), so the process hangs instead of reporting. Separately, the length check guards only the current batch — earlier batches may already be published, so a failed conversion can leave a usable-looking partial array. | Shared stop event + timeout-aware queue ops; write to a temporary store and publish only after all stages succeed. **Owner: #606** (`fix/omezarr-converter`), which owns this file. #608 reverted its change here to `strict=False` (main's exact behaviour) rather than ship the deadlock. **Verified 2026-08-07:** the deadlock is NOT present anywhere today — #606's own N15 raise sits at `:877`, *after* all three `join()` calls, so every stage has drained before it fires (confirmed by the `n15_zarr_zero_chunks` probe: clean `failed=1`, no hang). The deadlock half of M06 is therefore a **latent hazard** — any future `raise` inside a stage thread reintroduces it. The **atomicity half is live and observed**: that same probe found the partially-written `.zarr` still on disk containing the zero plane, and `status` still reads `'completed'` with `failed=1`. |
| M03 | Medium | **FIXED (#608)** | `bfs2/preprocessing/z_attenuation.py:2580` (main) / `:2588` (#608) | **Series-only time-fit reuse always crashes.** Passing `reuse_time_series` WITHOUT `reuse_time_params` raises `UnboundLocalError: cannot access local variable 'a'` at `"exp_a": float(a)` in the `diag[ch]` dict — `a`/`b` are bound only inside the `params_df is not None` branch, but the diagnostics dict reads them unconditionally. Reproduced with row counts deliberately MATCHING the file count, so this is not the M-series truncation guard. Present on `main` AND on `fix/tooling-config`, so no open PR fixes it. | **Fixed in #608** (same PR already touched this file): `a = b = 0.0` before the branch, matching the `psub.get("exp_a", ...)` default on the params path. `tlen` needed no default -- it is read only inside the branch that binds it. Regression test verified both ways. Found while writing the #608 length-invariant test: the first draft of that test appeared to pass because of THIS crash rather than the truncation it targeted. |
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

The project disables **8** mypy error codes, all globally (`[tool.mypy] disable_error_code`).
Stage 13a removed four of the original 18; stage 13b cleared the other six and deleted all 15
`[[tool.mypy.overrides]]` blocks with them, so **there is no per-module grandfathering left** —
every remaining suppression is repo-wide and visible in one list.

**Re-measured 2026-08-23**, every suppression stripped. Two numbers, because the flags matter:

| Measurement | Command | Before 13b | **After 13b (#695)** |
|---|---|---:|---:|
| **Gate** — what CI and `.pre-commit-config.yaml` actually run | `mypy bfs2/ --ignore-missing-imports --no-strict-optional` | 560 errors, 81 files | **454 errors, 68 files** |
| **Strict** — mypy's defaults | `mypy bfs2/` | 1025 errors, 120 files | not re-measured |

The strict column is the *before* state throughout this section: it is what the growth analysis
and the per-stage `Now (strict)` column below are keyed to, and re-taking it post-13b would
break that comparison. Every *current* number here is a Gate number.

`--no-strict-optional` alone hides **465 errors (45%)**. Never quote a mypy count for this
repo without the flags it was taken under. The `b515f91f` baseline of **887 / 94 files** and its
predecessor **612 / 78** were strict-flag measurements, so the growth column below is
strict-vs-strict and comparable; the *Gate* column is what a stage actually has to clear to be
un-grandfathered.

| Stage | Codes | Base (strict) | Now (strict) | **Now (gate)** | Recommendation |
|---|---|---:|---:|---:|---|
| 13a | `no-any-return`, `truthy-function`, `valid-type`, `list-item` | ~4 | **0** | **0** | DONE — clean under both flag sets, and deliberately absent from the disable list |
| 13b | `index`, `var-annotated`, `no-redef`, `return-value`, `call-overload`, `call-arg` | 128 | 107 | **0** | **DONE** (#695). All 79 fixed, all 15 override blocks deleted; these six are now gated |
| 13c | `union-attr` 21, `operator` 32, `misc` 28 | 249 | 204 | **81** | One code per PR. `misc` nearly halved as a side effect of 13b |
| 13d | `attr-defined` | 102 | 127 | **108** | **Per-module override**, not global — most are dynamic numpy/cupy attributes |
| 13e | `assignment` 83, `arg-type` 177 | 404 | 585 | **260** | **Do not do as one PR.** Scope per package; heavily numpy-driven |

Stage 13b was `index` 9, `var-annotated` 24, `no-redef` 24, `return-value` 14, `call-overload` 7,
`call-arg` 1 = 79, all now zero. Remaining Gate debt is 81 + 108 + 260 = 449, plus 5
`import-untyped` = **454**.

That is **not** 560 − 79. Subtracting would have given 481; the tree actually measures 454,
because the other codes moved too — annotating a container or de-shadowing a name lets mypy
resolve expressions it previously gave up on. Most moved down (`misc` 52 → 28, `assignment`
102 → 83, `operator` 35 → 32, `union-attr` 25 → 21), but **`attr-defined` rose 83 → 108**: with
concrete types in place mypy can finally see attribute accesses that were hiding behind
`object`. Those 25 are newly *visible*, not newly *introduced* — which is the same lesson as the
strict/gate split above. **Re-measure; do not compute.**

**What 13b actually found.** Four of the 79 were wrong code or a wrong contract, not annotation
noise: `create_annotation_widgets` declared a 3-tuple and returns 8; `parse_ome_sizes` declared
its DimensionOrder string as an int; `join_paths` rebound its `str | Path` vararg to `list[str]`,
so every `.replace(a, b)` in it resolved to one-argument `Path.replace` (this is the
`path_utils.py` "false positive" the old note below predicted — it was real); and seven modules
wrapped a first-party import in an `except ImportError` that shadowed `PerformanceTimer` with a
no-op. The rest were shadowed names and un-annotated empty containers.

`call-arg` fell **27 → 1** as predicted once C12/C13/C15 landed. Under strict flags the other
five are near-flat (`index` +2, `return-value` +3, the rest unchanged) — this stage is not
drifting.

**The growth is in the three ungated numpy-heavy codes** (strict-vs-strict): `arg-type` +124,
`assignment` +57, `attr-defined` +25 = **+206**, against −88 across the codes that shrank. Those
three are where a dtype or shape mismatch hides, and they grew *while nothing was checking them*
— the same dynamic that let #683's 25 findings accumulate behind a crashed checker (#682), two of
which were real defects. The growth is the signal here, not the total.

**Reproducing the measurement.** Copy `pyproject.toml`, empty `disable_error_code`, strip every
`[[tool.mypy.overrides]]` block, then run `mypy bfs2/ --config-file <copy>` **with the same flags
you intend to quote** — add `--ignore-missing-imports --no-strict-optional` for the *Gate* row,
omit them for *Strict*. **Verify the output ends in a `Found N errors` line before trusting it**:
reading a partially-written run is how an earlier attempt reported 99/23 and concluded the debt
had collapsed. It had not.

**This procedure removes configuration suppressions only.** The 79 inline `# type: ignore`
comments in `bfs2/` (70 of them code-qualified) are invisible to it and are not counted anywhere
above — they are a separate, smaller debt.

`annotation-unchecked` and `import-untyped` are **not** diagnostic about our code and stay off.

`call-arg` is enabled, so lane 01's security work lands on a tree where mypy checks call sites.
The predicted `path_utils.py` false positive was not one — see above — and needed no
`# type: ignore`. Stage 13b added **zero** new inline suppressions.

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
| 02 | `fix/tooling-config` | ◐ partial (C29; mypy 13a/13b/13c done) | #608, #691, #695, #698 | — |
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
| 28 | `fix/precommit-hooks` | ◐ partial (mypy hook enabled; only pytest-check left) | — | — |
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
