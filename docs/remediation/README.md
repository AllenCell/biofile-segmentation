# Code Review Remediation — Coordination & Task Tracker

Tracks implementation of the validated findings in
[`../CODE_REVIEW_MAIN_2026-06-10.md`](../CODE_REVIEW_MAIN_2026-06-10.md), per the plan in
[`../CODE_REVIEW_MAIN_2026-06-10_REMEDIATION_PLAN.md`](../CODE_REVIEW_MAIN_2026-06-10_REMEDIATION_PLAN.md).

**Branch:** `fix/code-review-main-remediation` (off `main` @ 70adbbdb, post PR #440).

## Why this exists
The chat session is near its token limit and will be compacted. ALL progress lives in these
files so any agent (or human) can resume after compaction by reading the tracker, with zero
reliance on chat history.

## Agent annotation protocol (IMPORTANT — avoid conflicts)
1. Each workstream has its OWN tracker file. An agent edits ONLY its assigned file (plus the
   source/test files for its findings). Never edit another workstream's tracker — this prevents
   concurrent-write clobbering.
2. When you finish a finding, change its checkbox `[ ]` -> `[x]` and fill the `Status`, `Commit/Evidence`,
   and `Test` cells in that finding's row. Use `[~]` for in-progress, `[-]` for skipped/deferred (explain).
3. Do NOT mark a finding done until its fix is implemented AND a test (or numerical-parity check for
   GPU-only code) passes. Record the exact test command + result.
4. Keep all work on branch `fix/code-review-main-remediation`. Do NOT commit/push or open PRs unless
   the coordinator instructs; the coordinator handles commits.
5. GPU-only (`cp.`) fixes: add a CPU-reachable parity/regression test where possible; if untestable on
   CI, note "GPU-only, parity-verified by inspection" and explain.

## Phase / workstream index

### Phase 1 — correctness quick wins (do first) — DONE (668 focused tests pass)
- [x] [1A — Tracking correctness](phase1_1A_tracking.md) — T1, T2, T4, T5, T7, T8, S3, S12, S13 (9/9)
- [x] [1B — Preprocessing correctness](phase1_1B_preprocessing.md) — P8, P9, P12, P16, P22, P24, P26, P27 (8/8)
- [x] [1C — IO correctness](phase1_1C_io.md) — I5, I6, I7, I16, I17 (5/5)
- [x] [1D — Features / Spheroid / UI correctness](phase1_1D_features_spheroid_ui.md) — F22, F27, SP1, SP2, SP3, SP5, U1, U3, U7, U9, U20 (11/12). **U8 deferred -> Phase 2** (needs `bfs2/preprocessing/` change: `_parse_channel_filter`/`raw_extraction`/`_cleanup_stale_channels` treat empty channel list as "all", so empty-UI must be disambiguated downstream, not just in UI).

### Phase 2 — dead paths + heavy correctness — DONE (542 focused tests pass)
- [x] 2A [Segmentation](phase2_2A_segmentation.md): S1 (merge-detection dead path now wired), S2, S4 (removed ROI module global)
- [x] 2B [Tracking](phase2_2B_tracking.md): T9 (mutual-NN rescue), T10 (mitosis orphan fix), T16-latent (gap_closing=False mask retention)
- [x] 2C [Features GPU](phase2_2C_features.md): F19/F20 (true 3D euler_number/convex_area/solidity on the GPU path, matching skimage), F21 (standard RI/ARI), F25 (per-process GPU lock), F28 (majority-overlap assignment)
- [x] 2D [IO](phase2_2D_io.md): I1/I2 (already landed Phase 1), I3 (single-pass remote multichannel), I15 (scene applied to metadata)
- [x] 2E [Preproc + U8](phase2_2E_preproc_ui.md): P17 (per-channel BR), P31 (offset scene parse), U8 (`"none"` sentinel end-to-end)

**Release notes from Phase 2:**
- 3D-GPU feature columns `EulerNumber/ConvexArea/Solidity` are now computed correctly (true 3D Euler characteristic via an xp-agnostic 2x2x2 voxel-configuration convolution matching `skimage.measure.euler_number(connectivity=3)`; true convex-hull volume via host-side skimage `area_convex` on bbox-cropped labels; solidity = volume/convex_area). Values now match the 2D/CPU paths regardless of GPU/CPU. (Supersedes the earlier interim `*_proxy` rename, which is fully reverted.)
- New `channels_to_process="none"` sentinel (explicit empty UI selection). Out-of-subsystem consumers that numerically parse `channels_to_process` must treat `"none"` as non-numeric.

**Deferred to Phase 3 (out of IO scope — live in `bfs2/postprocessing/omezarr_converter.py`):**
- [ ] **I23/I26**: fsspec-aware remote OME-Zarr conversion (use `bfs2.io.remote_file_utils.get_bioimage_kwargs` + remote-aware existence check).

### Phase 3 — OOM / throughput — DONE (1860 focused tests pass across all affected suites)
- [x] 3A [Features](phase3_3A_features.md): F9,F10,F11,F15 (per-label scan -> bincount), F1,F2,F3,F26 (GPU array lifetime + compact searchsorted relabel + on-device reuse), F4 (GLCM batch tensor -> object-chunked). **F5 deferred `[-]`** (already fixed on `main`: `_compute_radius_stats_gpu` already crops each label to its bbox before EDT).
- [x] 3B [Segmentation + Tracking](phase3_3B_seg_tracking.md): S5,S7,S10,S11,T11,T13,T17. **S9 deferred `[-]`** (chaining one GPU session would conflict with the established Issue #235 OOM-safety free for no numerical change; GPU-only orchestration).
- [x] 3C [Preprocessing](phase3_3C_preprocessing.md): P2 (zatt stream-write wiring), P3 (PipelinedTiffSaver byte-bounded backpressure), P7 (free full-volume GPU temporaries — and removed a per-worker `free_all_blocks()` race the aborted run had reintroduced), P13 (Z-chunked BR subtract+write — rewrote the aborted run's series-splitting writer to be read-back-identical), P15 (CZI median in Y-bands), P20 (TIFF-folder staging streams slices), P32 (exact CPU percentile above size threshold).
- [x] 3D [Spheroid plugins](phase3_3D_spheroid.md): SP6,SP7,SP10,SP12,SP13,SP17,SP18,SP22,SP23,SP25. **SP9 deferred `[-]`** (EDT already runs on the per-colony bbox crop; a narrow-band EDT would change inner-boundary distances). **SP24 partial `[~]`** (heavy per-colony compute now bbox-cropped via SP17; the residual host-spill + crop re-upload deferred — needs backend threading, GPU-only, regression-prone).
- [x] 3E [Postprocessing remote OME-Zarr](phase3_3E_postprocessing.md): I23, I26 (carried from Phase 2 IO; fsspec-aware remote conversion + remote-aware existence check).

**Numerical-identity strategy:** every perf/memory fix is paired with a CPU parity/regression test (numpy-backed cupy shim for GPU-only paths, or parity-by-construction vs a dense/full-volume reference). One pre-existing, unrelated flaky test (`test_channel_merger.py::test_merge_nuclei_channels_reuses_existing_when_not_overwrite`, a Windows mtime-granularity assertion on the untouched `channel_merger.py`) fails on the baseline and is excluded from the count.

### Phase 4 — IO leaks + UI perf — DONE
- [x] 4A [IO leaks](phase4_4A_io_leaks.md): I8 (ND2 metadata-cache lock), I10 (CZI reader pooling + worker cap vs cache budget), I11 (thread-local FD close in `finally`), I12 (`_initialize` releases parse handle; lazy reopen), I14 (per-file reader reuse + CZI handle close), I19 (root-marker `is_zarr_directory` + per-path cache), I20 (caller passes cached `df`; function-side support pre-existed), I27 (`_PrefetchCache` byte-bounded, tied to available RAM), I31 (`_extract_channel_names` diagnostics gated behind `logger.debug`). **9/9 done.** New tests: `tests/test_io_leaks_phase4.py` (24 passed).
- [x] 4B [UI perf](phase4_4B_ui_perf.md): **fully done (18):** I9, U2, U5, U12, U14, U15, U16, U18, U22, U24, U25, U26, U27, U29, U30, U32 (+ helpers). **partial/deferred `[~]` (9, with reason + tested helper where applicable):** U4 (`cache_resource` would share a mutable sliced array — correctness risk), U6 (frame cap added; full memmap streaming later), U10/U11 (histogram slice/metadata split), U13 (`paginate_dataframe` ready, wiring later), U17 (`@st.fragment` rewrap), U21 (downsample z-accuracy risk), U23 (result-contract change), U28 (~800-line crop-UI extract), U31 (`discover_mask_sources` helper ready, per-site wiring later). New tests: `tests/test_ui_perf_phase4.py` (41 passed). Streamlit-render-only changes validated by AST-parse + extracted-helper unit tests.

## Already resolved (PR #438/#440 — no action)
F8, P1, P4, T3, T6 fixed. S5 partial (per-CC syncs batched; per-slice host ping-pong remains -> fixed in Phase 3).

## Final status (all 4 phases)
- **Phase 1** `d8a27c09` — correctness quick wins (1A-1D). U8 carried to Phase 2.
- **Phase 2** `2ed32edf` — dead paths + heavy correctness (2A-2E). I23/I26 carried to Phase 3 (3E).
- **Phase 3** `1090d1f5` — OOM/throughput (3A-3E). 1860 focused tests pass across affected suites.
- **Phase 4** (this commit) — IO leaks (4A, 9/9) + UI perf (4B). 4A+4B new tests: 65 passed; touched IO/postprocessing/UI suites green (no new failures).

### Deferred / partial across all phases (with justification)
- **F5** `[-]` (3A): bbox-crop before EDT already present on `main`.
- **S9** `[-]` (3B): GPU-session chaining conflicts with the Issue #235 OOM-safety free; no numerical change; GPU-only orchestration.
- **SP9** `[-]` (3D): EDT already runs on the per-colony bbox crop; a narrow band would change inner-boundary distances.
- **SP24** `[~]` (3D): per-colony compute bbox-cropped via SP17; residual host-spill + crop re-upload deferred (needs backend threading; GPU-only; regression-prone).
- **4B UI `[~]`**: U4, U6, U10, U11, U13, U17, U21, U23, U28, U31 — each deferred/partial with a reason above; tested helpers landed where extractable.

### Known environment limitations (not regressions; verified on the stashed baseline)
- `_pylibCZIrw` has no wheel for this Python 3.14 free-threaded interpreter -> some CZI-dependent tests skip/fail identically on baseline (`test_preprocessing_tiff_folder.py`, `test_cli.py`, parts of `test_io_modules`). CuPy/torch/magicgui absent -> GPU/UI-widget tests skip.
- One pre-existing flaky `test_channel_merger.py` Windows mtime-granularity assertion fails on baseline (untouched module).

## Final verification (coordinator, after all phases)
- [x] Every finding row marked `[x]`, `[~]`, or `[-]` with justification across all 4 phase trackers.
- [x] Focused test suites green for every touched module (Phase 3: 1860 passed; Phase 4: 65 new + touched suites green; no new failures vs baseline).
- [x] Re-grepped fixed patterns (e.g. full-volume `glcm_batch=cp.zeros((nobjects,...))`, dense `forward_map_gpu[mask_gpu]`, unconditional `print()` in `_extract_channel_names`) — confirmed gone.
