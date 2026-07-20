# BFS2 Code Review — Remediation Plan (validated against `main`)

**Source review:** `docs/CODE_REVIEW_MAIN_2026-06-10.md`
**Validated against:** `main` @ `70adbbdb` (after PR #440 merged)
**Method:** Every finding (F1-F30, P1-P33, T1-T17, S1-S13, I1-I35, U1-U32, SP1-SP25) re-checked against current source. Each classified FIXED / STILL-REAL / PARTIAL / FALSE-POSITIVE with file:line evidence.

## Validation outcome (headline)

- **0 false positives** across ~185 findings — the review is high quality.
- **Already fixed (by PR #438/#440, no action):** F8, P1, P4, T3, T6. **Partially fixed:** S5 (per-CC syncs batched; per-slice host ping-pong remains).
- **Everything else is STILL-REAL or PARTIAL.** IO (I1-I35) and Spheroid (SP1-SP25) were untouched by PR 440 and are all present.

Counts of still-actionable items by subsystem:

| Subsystem | Still-real/partial | High-severity correctness |
|-----------|--------------------|---------------------------|
| Features / GPU | 26 | F19, F20, F21, F22, F25, F27, F28 |
| Preprocessing | 29 | P8, P16, P22, P26, P27 (+P9, P17, P31) |
| Segmentation & tracking | 28 | S1, T1, T2, T4 (+T5, T7, T9, T10, S2, S3, S4, S12) |
| IO | 35 | I7, I6, I1, I2, I16, I15, I17, I3, I23, I26 |
| Streamlit UI | 28 | U1, U3 (+U7, U8, U9, U19, U20 state bugs) |
| Spheroid plugins | 25 | SP1 (+SP2, SP3, SP5) |

GPU-only (`cp.`) items cannot be verified on CPU CI; they need numerical-parity tests or a GPU runner and must preserve results.

## Guiding principle

Fix **silent-wrong-result correctness bugs first** (they corrupt science and are mostly 1-to-few-line fixes), then functional dead-paths, then OOM/throughput, then UI perf. Batch into reviewable PRs by subsystem + theme.

---

## Phase 1 — Correctness quick wins (silent wrong results, mostly S effort)

These produce wrong scientific output today and are small, low-risk, CPU-testable fixes. Recommended as the first 2-3 PRs.

### PR 1A — Tracking correctness (`bfs2/tracking/`, `bfs2/api.py`)
- **T2** wire `allow_division`/`track_allow_division` into `enable_mitosis` (`bfs2/tracking/orchestrator.py:331`, `bfs2/api.py:1062`).
- **T4** alias `hungarian`->overlap and map CSV `track_method`->`tracking_method`; reject unknown matchers at startup (`bfs2/tracking/nucleus_tracker.py:387-393`, `bfs2/tracking/orchestrator.py:383`).
- **T1** run gap closing on the local path (or auto-enable `global_window`) when `enable_gap_closing` (`bfs2/tracking/nucleus_tracker.py:367-393`).
- **T5** scale Z by `z_scale` in gap-closing distance (`bfs2/tracking/gap_closing.py:104-109`).
- **T7** use `sample_indices[i]` not loop index (`bfs2/tracking/auto_tuner.py:511-520`).
- **T8** fix refinement direction/rationale; **S12** apply `z_scale` to auto-tuner Z displacement stats; **S13** use `len(sample_indices)`.
- **S3** check `np.isfinite` before `.astype(int)` in merge bbox guard (`bfs2/segmentation/merge_detection.py:647-669`).

### PR 1B — Preprocessing correctness (`bfs2/preprocessing/`)
- **P8** `shutil.copy2` excluded channels to output in partial BR (`bfs2/preprocessing/black_reference.py:1606-1626`).
- **P16** skip-if-exists uses `range(start, end+1)` (`bfs2/preprocessing/raw_extraction.py:956-973`).
- **P22** resolve channel count from metadata instead of hardcoded `[0,1,2,3]` (`bfs2/preprocessing/denoise.py:900-902`).
- **P26** raise on invalid denoise channel instead of remap to C0 (`bfs2/preprocessing/denoise_cp3_runner.py:1643-1644`).
- **P27** fail fast when `--scene` requested and `set_scene` fails (`bfs2/preprocessing/denoise_cp3_runner.py:1591-1599`).
- **P24** strict completeness check for `denoise_cp3_batched`; **P9** raise pre-parallel on BR dim mismatch; **P12** map BR QC channel names to metadata indices.

### PR 1C — IO correctness (`bfs2/io/`)
- **I7** swap `safe_glob` args (`bfs2/io/metadata_extractor.py:312-313`).
- **I6** raise / propagate `None` instead of silent 1.0um voxel default (`bfs2/io/metadata_extractor.py:445-447`).
- **I16** re-raise instead of dummy `(1,1,1,512,512)` shape (`bfs2/io/metadata_extractor.py:602-610`).
- **I17** parse CZI Y voxel separately (`bfs2/io/czi_reader.py:147-155`).
- **I5** parse voxel sizes once (dedupe ND2 metadata reopen) (`bfs2/io/metadata_extractor.py:421-444`).

### PR 1D — Features + Spheroid + UI correctness
- **F22** dtype/range-aware normalization instead of fixed `/65535.0` (`bfs2/features/cp_measure_wrapper.py:901-902`).
- **F27** merge on `(timepoint, object_id)` before mask-only column copy (`bfs2/features/batch_processor.py:1731`).
- **SP1** maintain `times_per_frame` parallel to `sff_per_frame`; use it in all overlay/video `zip`s (`bfs2/plugins/plugin_spheroid_fluidization.py:2938, 4115`).
- **SP2** separate `min_lumen_voxels` param; **SP3** compute asymmetry on measured bins; **SP5** Kabsch `centres[1:]` for `pos_tp`.
- **U1** replace ROI `st.multiselect(max_selections=1)` with `st.selectbox` (both crop UIs) (`bfs2/ui/streamlit_app/pages/load_data.py:3533-3542, 4293-4302`).
- **U3** diff-before-write + batched save in file inspector (`bfs2/ui/streamlit_app/pages/load_data.py:6017-6033`).
- **U7/U8/U9** fix empty-selection semantics; **U20** prune stale zarr multiselect options.

## Phase 2 — Higher-effort correctness & dead production paths

- **S1** wire `detect_merged_nuclei_gpu` -> reseg -> `integrate_resegmented_results_gpu` into `run_segmentation` (currently dead despite full param plumbing). **L** (`bfs2/segmentation/orchestrator.py`, `bfs2/segmentation/merge_detection.py`).
- **F19/F20/F21** GPU correctness stubs — either compute correctly or rename outputs as explicit `*_proxy` columns so downstream isn't misled (euler_number hardcoded 1; convex_area=bbox proxy; non-standard Rand). **L**, GPU-only — needs parity tests vs `cp_measure` CPU reference.
- **T9** mutual-NN / second-pass filter for distance rescue; **T10** sync `timepoint_nuclei` after mitosis rewiring; **S2** reverse-map cyto->single best nucleus; **S4** return ROI mask instead of module global (concurrency). **M each.**
- **F25** serialize GPU per process or one stream per thread (concurrent CuPy from up to 4 channel threads); interim mitigation: default channel threads to 1. **S-M.**
- **F28** majority/overlap assignment for structure-instance -> compartment. **M.**
- **I1** route remote byte-range reads through fsspec/s3fs (S3 ND2 reads fail today); **I2** two-step header-then-exact ND2 chunk read; **I3** remote single-pass multichannel; **I15** apply `set_scene`/scene to metadata; **I23/I26** fsspec-aware OME-Zarr conversion. **M-L.**
- **P17/P31** per-channel BR in multi-channel extraction / ND2-CZI offset scene parsing (API-path bugs).

## Phase 3 — OOM / throughput (largest runtime wins)

- **Per-label `mask==id` -> bincount** conversions: F9, F10, F11, F15, T13, T17, SP6, SP7, SP17, SP22 (F8 already done).
- **Full-volume materialization / OOM:** F4 (GLCM batch tensor), F5 (per-label DT), P2/P3 (wire `zatt_stream_write`, scale `PipelinedTiffSaver`), P7/P13/P15/P20/P32, S5 (postprocessing CC ping-pong — PARTIAL), S7/S11 (merge profile dense matrix), SP9 (EDT band), SP10/SP23 (rasterization full `(Z,Y,X)` -> shell-bbox crop; top host-OOM risk), SP24.
- **Round-trips / syncs:** F1/F2/F3 (GPU array lifetime + relabel round-trip), F26 (dense forward map for sparse IDs), T11/T16, S9/S10, SP12/SP13/SP18/SP25.

## Phase 4 — IO resource leaks & UI performance

- **IO leaks/caches:** I8 (ND2 cache lock), I9 (clear CZI cache), I10/I14 (reader reuse), I11/I12 (close handles — FD leak), I19/I20/I27 (cache/scan), I31 (debug prints).
- **UI perf/cache (defer until after correctness):** U2 (preview load-gate), U4 (`cache_resource`+LRU for stacks), U5/U32 (lazy flat mask layer), U6 (streaming export), U10-U18, U21-U31.

---

## Sequencing & PR strategy

```mermaid
graph TD
    P1["Phase 1: correctness quick-wins (1A tracking, 1B preproc, 1C IO, 1D features/spheroid/UI)"] --> P2["Phase 2: dead paths + heavy correctness (S1, F19-21, IO remote)"]
    P2 --> P3["Phase 3: OOM/throughput (bincount conversions, streaming, shell crops)"]
    P3 --> P4["Phase 4: IO leaks + UI perf"]
```

- Phase 1 = ~4 small, CPU-testable PRs; highest scientific-correctness ROI; do first.
- Tag every GPU-only fix with a numerical-parity test (CPU reference vs GPU) so correctness is checkable without a GPU.
- Keep `F19/F20/F21` honest: if not computing the true metric this cycle, rename columns to `*_proxy` so downstream analysis is not silently misled.

## Task tracking (live, annotatable)

Implementation progress is tracked in `docs/remediation/` — see [`remediation/README.md`](remediation/README.md)
for the coordination protocol. Each parallel workstream owns one tracker file and annotates its
findings (`[x]` + status + evidence + test) as they complete:

- Phase 1: `remediation/phase1_1A_tracking.md`, `phase1_1B_preprocessing.md`, `phase1_1C_io.md`, `phase1_1D_features_spheroid_ui.md`
- Phases 2-4: tracker files are created when each phase starts (scopes enumerated in `remediation/README.md`).

## Notes
- Line numbers reflect `main` @ `70adbbdb` and will drift.
- Full per-finding evidence (status, severity, file:line quote, fix, effort) is captured in the validation pass and can be expanded into per-PR checklists on request.
