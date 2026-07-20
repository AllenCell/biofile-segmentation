# BFS2 Code Review — `main` Branch

**Date:** 2026-06-10
**Scope:** Performance, GPU/host memory, and correctness review of the BFS2 pipeline (~161k LOC, 197 Python files).
**Method:** Static analysis of the hot-path subsystems — features/GPU, preprocessing, segmentation/tracking, IO, Streamlit UI, and spheroid plugins. No code was modified. A subset of high-severity findings was verified directly against source (marked **[verified]**).

> This is an analysis artifact. Line numbers refer to the state of `main` at review time and will drift as the code changes.

---

## Contents

- [Cross-cutting themes](#cross-cutting-themes)
- [Severity summary](#severity-summary)
- [1. Features / GPU subsystem](#1-features--gpu-subsystem)
- [2. Preprocessing subsystem](#2-preprocessing-subsystem)
- [3. Segmentation & tracking](#3-segmentation--tracking)
- [4. IO subsystem](#4-io-subsystem)
- [5. Streamlit UI](#5-streamlit-ui)
- [6. Spheroid plugins](#6-spheroid-plugins)
- [Recommended remediation priority](#recommended-remediation-priority)
- [Positive patterns worth preserving](#positive-patterns-worth-preserving)

---

## Cross-cutting themes

- **Eager full-volume materialization** is the dominant performance/OOM risk: many paths `imread` + `np.stack` entire Z/T series, or `cp.asarray` the whole volume before chunking. Recurs in preprocessing, IO, postprocessing, UI export, and plugin overlay rasterization.
- **Per-object Python loops with `mask == id` full-volume scans** instead of `bincount`/`regionprops` — O(n_objects x n_voxels). Recurs in features, tracking, segmentation, and both spheroid plugins, despite the correct bincount pattern existing elsewhere in the codebase.
- **Redundant CPU<->GPU round-trips** and **per-label `.get()` syncs** that negate the GPU benefit.
- **Sparse label-ID allocations:** several `bincount`/forward-map allocations are sized by `max(label_id)` rather than object count — large waste with Cellpose's sparse labels (max id ~40k).
- **Silent fallbacks that corrupt results** rather than failing fast (voxel size -> 1.0 um, channel/scene -> 0, dummy 512^3 shape).

---

## Severity summary

| Subsystem | High | Medium | Low |
|-----------|------|--------|-----|
| Features / GPU | 6 | 11 | 4 |
| Preprocessing | 11 | 18 | 2 |
| Segmentation & tracking | 6 | 13 | 3 |
| IO | 7 | 20 | 7 |
| Streamlit UI | 6 | 17 | 9 |
| Spheroid plugins | 6 | 14 | 4 |

Severity reflects impact on scientific correctness, OOM risk, or runtime on realistic (large/lattice) datasets — not effort to fix. Many of the highest-impact correctness bugs are one-to-few-line fixes.

---

## 1. Features / GPU subsystem

### GPU memory

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| F1 | `bfs2/features/cp_measure_wrapper.py:1026-1031, 1350-1351` | Medium | `mask_gpu`/`image_gpu` (full ZxYxX) stay live until return, so downstream `free_all_blocks()` cannot reclaim VRAM. | `del` GPU arrays in a `finally` block after measurements. |
| F2 | `bfs2/features/cp_measure_wrapper.py:919-931, 1025-1027` | Medium | GPU relabel does GPU->CPU->GPU round-trip (two full-volume H<->D copies per mask). | Keep relabeled mask on GPU; build only `inverse_map` on CPU. |
| F3 | `bfs2/features/cp_measure_gpu/backend.py:157-197, 459-490` | Medium | `BufferPool` retains up to 32 buffers per `(shape, dtype)`; `cleanup_gpu_resources()` clears the dict but not CuPy block ownership. | Drain/release pool before `free_all_blocks()`; stop pooling full-volume buffers. |
| F4 | `bfs2/features/cp_measure_gpu/measuretexture.py:761, 828` | **High** | GLCM batch tensor `cp.zeros((nobjects, gray_levels, gray_levels))` — e.g. 10k objects x 256^2 int32 ~= 2.6 GB -> OOM on large scenes. | Chunk objects (256-512/launch); lower `gray_levels` for 3D; stream per-object GLCMs. |
| F5 | `bfs2/features/cp_measure_gpu/measureobjectsizeshape.py:213-241` | **High** | `_compute_radius_stats_gpu` runs per-label 3D `distance_transform_edt` in a Python loop; VRAM scales with object count x ROI size. | Batch ROIs, cap concurrent DTs, or CPU radii for large `nobjects`. |
| F6 | `bfs2/features/cp_measure_gpu/measureobjectintensity.py:214-215` | Medium | `_find_boundaries_gpu` materializes a full-volume boolean boundary mask before chunked edge stats. | Fuse boundary detection into the same voxel chunks as the intensity pass. |
| F7 | `bfs2/features/cp_measure_gpu/multimask/measureobjectneighbors.py:117-134` | Medium | Full-size bool `touching_mask` OR'd across all offset shifts. | Accumulate per-label touch counts via bincount on boundary pixels only. |

### Performance

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| F8 | `bfs2/features/gpu_features.py:127-194` | **High** | `compute_gpu_metrics` scans the full volume per label (`mask_gpu == label`) with many `.get()` syncs; `gpu_label_reductions` already does this in one bincount pass. | Route through `gpu_label_reductions`. |
| F9 | `bfs2/features/cp_measure_gpu/backend.py:759-779, 1069-1072` | **High** | `compute_fused_label_stats` kernel grid scans the entire volume once per label. | Use `cp.bincount` / `cp.minimum.at` / `cp.maximum.at`. |
| F10 | `bfs2/features/cp_measure_gpu/measuregranularity.py:124-125, 174-206` | **High** | Eager `.copy()`, per-label `mask_gpu == label`, and iterative full-volume morphology loops. | Vectorized per-label means via bincount; avoid full-array copies. |
| F11 | `bfs2/features/cp_measure_gpu/measurecolocalization.py:81-113` | Medium | `get_correlation_pearson_gpu` per-object Python loop + boolean masks. | Masked bincount/covariance per label. |
| F12 | `bfs2/features/cp_measure_gpu/multimask/measureobjectneighbors.py:256-286` | Medium | `_compute_neighbors_expand_dt` per-object distance transforms. | Tile/batch labels; reuse DT buffers. |
| F13 | `bfs2/features/batch_processor.py:1594-1646` | Medium | Double `run_cp_measurements` per channel (main + sizeshape split) re-relabels and re-uploads. | Single call with internal staging, or cache relabeled mask + GPU arrays between splits. |
| F14 | `bfs2/features/cp_measure_gpu/measureobjectsizeshape.py:967-1010` | Medium | 2D sizeshape path does GPU work then full GPU->CPU transfer for CPU `regionprops_table`. | Extend 3D GPU patterns to 2D, or skip GPU upload when ending on CPU regionprops. |
| F15 | `bfs2/features/cp_measure_gpu/measureobjectsizeshape.py:701` | Medium | `_compute_sizeshape_3d_gpu` uses `cp.where(fg)` materializing O(n_fg) coordinate lists. | Use ravel + bincount coordinate decomposition (as the intensity path does). |
| F16 | `bfs2/features/cp_measure_gpu/measureobjectintensity.py:366-392` | Low-Med | Intensity quartile loop over `1..max_label`; MAD does per-label `partition` inside loop. | Fully vectorize; skip empty labels via `unique_labels`. |
| F17 | `bfs2/features/cp_measure_gpu/measureobjectintensity.py:94-111` | Low | `_compute_quartiles_gpu` legacy per-label `cp.sort` loop (dead/fallback). | Remove if unreachable. |
| F18 | `bfs2/features/batch_processor.py:66-100` | Low | `_cached_imread` is dead code; `_clear_image_cache()` never called — unbounded growth if wired. | Wire with eviction or delete. |

### Correctness

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| F19 | `bfs2/features/cp_measure_gpu/measureobjectsizeshape.py:802` | **High** **[verified]** | `euler_number = cp.ones_like(volume)` — hardcoded to 1. | Compute Euler characteristic (skimage on cropped ROIs or validated 3D GPU algorithm). |
| F20 | `bfs2/features/cp_measure_gpu/measureobjectsizeshape.py:799-800` | **High** **[verified]** | `convex_area = bbox_volume` proxy; solidity/extent semantics diverge from CellProfiler/skimage. | Label as proxy columns or compute true convex hull. |
| F21 | `bfs2/features/cp_measure_gpu/multimask/measureobjectoverlap.py:87-128` | **High** | `_compute_rand_index_gpu` uses random subsampling (<=10k px), a Python contingency loop, and a non-standard Rand formula. | Use standard pair-count/contingency Rand/ARI; test vs `cp_measure` CPU reference. |
| F22 | `bfs2/features/cp_measure_wrapper.py:898-906` | Medium | Fixed `/65535.0` normalization assumes uint16; fails for float32/8-bit/percentile-normalized inputs. | Detect dtype/range or honor reader normalization metadata. |
| F23 | `bfs2/features/gpu_measurements.py:308-314`; `batch_processor.py:411-424` | Low-Med | Inclusive vs exclusive bbox-max convention inconsistent across GPU fast path, CP 3D path, and `_postprocess_gpu_df`. | Align inclusive/exclusive semantics. |
| F24 | `bfs2/features/gpu_measurements.py:287-290`; `gpu_features.py:148-149` | Low | `int_std` uses population variance; CP/colocalization uses `ddof=1` in places. | Document or match CP's ddof convention. |
| F25 | `bfs2/features/measurement_pipeline.py:403-408, 374-390` | **High** | Up to 4 channel threads call CuPy on the same device without stream isolation — unsafe concurrent default-stream ops. | Serialize GPU work per process, or one stream per thread with sync. |
| F26 | `bfs2/features/cp_measure_wrapper.py:927-929` | Medium | GPU relabel forward map `zeros(max_label+1)` — huge for sparse/large track IDs. | Dense remap via `searchsorted` / compact GPU gather. |
| F27 | `bfs2/features/batch_processor.py:1721-1733` | Medium | Mask-only column copy uses positional `.values`, assuming aligned row order across channel DataFrames. | Merge on `(timepoint, object_id)` before copying. |
| F28 | `bfs2/features/structure_features.py:208-214` | Low-Med | Single-voxel centroid lookup assigns an entire structure instance to a compartment. | Use majority/overlap-fraction assignment. |
| F29 | `bfs2/features/cp_measure_gpu/multimask/measureobjectoverlap.py:151-152` | Medium | `_compute_emd_approximation_gpu` materializes all foreground coordinates via `column_stack(where(...))`. | Subsample before `where`, or stream sparse coords. |
| F30 | `bfs2/features/cp_measure_gpu/backend.py:1178-1194` | Medium | `process_objects_parallel` builds full-volume equality masks per object. | Prefer label-indexed ROI extraction / bincount APIs. |

---

## 2. Preprocessing subsystem

### z_attenuation.py

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| P1 | `bfs2/preprocessing/z_attenuation.py:381-392` | **High** | `_percentiles_multi_chunked` does `cp.asarray(arr3d)` on the entire volume before the Z-chunk loop (>10 GB OOM). | Upload only `arr3d[s:e]` per Z-chunk. |
| P2 | `bfs2/preprocessing/z_attenuation.py:1075-1097, 2356-2369` | **High** | Default apply path materializes a full corrected volume; `stream_write=False` default, never overridden by orchestrator. | Default `stream_write=True` above a size threshold; expose `zatt_stream_write`. |
| P3 | `bfs2/preprocessing/z_attenuation.py:137-156, 1183-1224` | **High** | `PipelinedTiffSaver(max_pending=4)` retains up to 4 full output arrays -> peak RAM ~= 4x volume. | Lower `max_pending` by volume size; stream-write inside saver. |
| P4 | `bfs2/preprocessing/z_attenuation.py:1266-1281` | **High** | `apply_and_write_oblique_full` allocates `out_np` + float32 copy -> ~2x host memory. | Write Z-slices directly via `TiffWriter`. |
| P5 | `bfs2/preprocessing/z_attenuation.py:2022-2044` | Medium | Time-model prepass opens every timepoint stack, then re-reads in apply pass (two full passes). | Cache prepass stats; fuse subsampled prepass into apply. |
| P6 | `bfs2/preprocessing/z_attenuation.py:21-30, 3438-3455` | Medium | `scene_workers x workers` GPU contention with no auto down-tuning. | Force `workers=1` and/or divide `slots_per_gpu` when `scene_workers > 1`. |
| P7 | `bfs2/preprocessing/z_attenuation.py:650-698` | Medium | `compute_oblique_z_gain` keeps full-volume GPU arrays through a 64-bin Python loop. | Histogram-based binning on CPU; free GPU arrays after extracting bin stats. |

### black_reference.py

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| P8 | `bfs2/preprocessing/black_reference.py:1603-1623` | **High** | Partial channel correction removes excluded-channel TIFFs from `raw_files` and never writes them to output. | `shutil.copy2` skipped channels input->output (mirror offset path at 2136-2147). |
| P9 | `bfs2/preprocessing/black_reference.py:1645-1650, 1327` | **High** | BR crop dim mismatch is logged but processing continues, then raises per-file in `subtract_black_reference_inplace`. | Raise before parallel processing on any failed dimension validation. |
| P10 | `bfs2/preprocessing/black_reference.py:1627-1632` | Medium | `tifffile.imread(raw_files[0])` loads the entire first Z-stack just to read `(Y, X)`. | Read one page / OME shape from headers only. |
| P11 | `bfs2/preprocessing/black_reference.py:1128-1134` | Medium | `load_br_all_channels` reads the same ND2 once per channel. | Single interleaved read or cache by `(path, scene)`. |
| P12 | `bfs2/preprocessing/black_reference.py:634-641` | Medium | `save_br_column_analysis` uses dict enumeration index as BioImage `C`, mis-mapping after fallback `C0/C1` keys. | Map channel names to metadata indices explicitly. |
| P13 | `bfs2/preprocessing/black_reference.py:1286-1327, 1749-1766` | Medium | Each worker loads a full Z-stack + output buffer -> peak RAM ~= `workers x 2 x stack`. | Reduce workers for large stacks; Z-chunked subtract+write; reuse buffer. |
| P14 | `bfs2/preprocessing/black_reference.py:65-95, 1570-1573` | Medium | `_BR_IMAGE_CACHE` never evicted -> unbounded host memory across datasets. | LRU/size cap, or `clear_br_cache()` at batch boundaries. |
| P15 | `bfs2/preprocessing/black_reference.py:992-1007` | Medium | `czi.read_mosaic(...)` materializes the full Z-stack before `np.median`. | Z-chunked online median / plane-by-plane read. |

### raw_extraction.py

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| P16 | `bfs2/preprocessing/raw_extraction.py:952-975` | **High** **[verified]** | Skip-if-exists checks `range(1, expected_tp_count+1)` instead of `range(start, end+1)`; `tp_range="5-10"` checks `T0001-T0006`. | Track `start`/`end` and glob `T{tp:04d}` for those indices. |
| P17 | `bfs2/preprocessing/raw_extraction.py:629-635, 481-647` | **High** | Single `br_image` applied to all channels in multi-channel batch. | Pass `dict[int, ndarray]` keyed by channel, or run BR after per-channel extraction. |
| P18 | `bfs2/preprocessing/raw_extraction.py:284-290` | Medium | BioImage fallback opens a new reader per worker task. | Thread/process-level handle per file; prefer format-specific readers. |
| P19 | `bfs2/preprocessing/raw_extraction.py:1070-1072, 1535-1546` | Medium | `extraction_write_buffer=12` x ~1.1 GB/stack ~= 13 GB queued plus read workers' stacks. | Tie buffer to `get_available_memory()` more conservatively. |
| P20 | `bfs2/preprocessing/raw_extraction.py:820-830` | Medium | TIFF-folder staging `imread` + `np.stack` all Z slices eagerly. | Stream slices into `TiffWriter` page-by-page. |
| P21 | `bfs2/preprocessing/raw_extraction.py:35-52` | Low | `_METADATA_CACHE` grows unbounded. | LRU cap or clear between batch files. |

### denoise.py / denoise_parallel.py / denoise_cp3_runner.py

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| P22 | `bfs2/preprocessing/denoise.py:900-902` | **High** | Constant-rescale `channels_spec=="all"` hardcodes `[0,1,2,3]`; >4-channel data mis-rescaled. | Resolve channel count from metadata/TIFF scan. |
| P23 | `bfs2/preprocessing/denoise.py:1035-1056` | Medium | Sequential subprocess `proc.wait()` has no timeout (parallel path does). | Add configurable timeout + output verification. |
| P24 | `bfs2/preprocessing/denoise.py:1637-1640` | Medium | `denoise_cp3_batched` skips on `any(glob("*.tif"))` — one partial file skips the scene. | Use strict completeness (`check_denoise_output_exists`). |
| P25 | `bfs2/preprocessing/denoise.py:1375-1378, 1557-1560` | Medium | Uses `gpu_workers` for file-level parallelism -> multiplied GPU memory/contention. | Separate `denoise_batch_workers`, default 1. |
| P26 | `bfs2/preprocessing/denoise_cp3_runner.py:1643-1644, 1674-1676` | **High** | Invalid channel silently remapped to `C0`. | Raise `ValueError` with channel count. |
| P27 | `bfs2/preprocessing/denoise_cp3_runner.py:1591-1599` | **High** | `set_scene` failure is non-fatal -> multi-scene data processed on wrong scene. | Fail fast when `--scene` requested and `set_scene` fails. |
| P28 | `bfs2/preprocessing/denoise_cp3_runner.py:22-49` | Low | `_fast_exit` uses `os._exit`, bypassing cleanup; may orphan partial state if mis-called. | Only after verified completion; document contract. |
| P29 | `bfs2/preprocessing/denoise_cp3_runner.py:108-140, 1690+` | Medium | PipelinedSaver memory bound is `max_pending x vol_size` of float32 stacks. | Tune `max_pending` by volume size; uint16 before queueing. |

### orchestrator.py / other

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| P30 | `bfs2/preprocessing/orchestrator.py:1915, 1876` | Medium | Parallel scene extraction without a global memory budget shared across stages. | Central memory budget across extraction/BR/z-att. |
| P31 | `bfs2/preprocessing/black_reference.py:1996-2006` (offset stage) | **High** | ND2/CZI offset path loads only `C=0, T=0, scene 0` despite filename encoding `_S{n}_C{c}_T{t}`. | Parse scene/channel/time, or delegate to `extract_scenes_to_tiff` first. |
| P32 | `bfs2/preprocessing/intensity_analysis.py:56-60` | Medium | GPU percentile uploads entire flattened volume. | Subsample / CPU path above a threshold. |
| P33 | `bfs2/preprocessing/denoise.py:699-704` | Low | `discover_preprocessed_scene_indices` re-globs `*.tif` per subdir (slow on network shares). | Single `iterdir` + suffix check. |

---

## 3. Segmentation & tracking

### Tracking — correctness

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| T1 | `bfs2/tracking/nucleus_tracker.py:334-340, 369-397, 518-536` | **High** | Gap closing only runs when `global_window > 0`; with default `global_window=0`, `enable_gap_closing=True` is a no-op. | Call `close_gaps_across_skip` from the local path, or default `global_window` when gap closing is on. |
| T2 | `bfs2/tracking/orchestrator.py:331`; `bfs2/api.py:1062` | **High** **[verified]** | API passes `allow_division`; orchestrator only reads `enable_mitosis` (default True). UI `track_allow_division=False` has no effect. | `enable_mitosis = params.get("enable_mitosis", params.get("allow_division", True))`. |
| T3 | `bfs2/tracking/mitosis_detection.py:171-174` vs `bfs2/tracking/plausibility_gates.py:74-75` | **High** | Mitosis divides `dz /= z_scale` while plausibility/cost multiply (`z_scale*dz`) -> inconsistent Z gate. | Use `deltas[:,0] *= z_scale` before the norm. |
| T4 | `bfs2/tracking/nucleus_tracker.py:391-397`; `bfs2/tracking/orchestrator.py:383` | **High** **[verified]** | Only `matcher=="overlap"` links frames; `hungarian` (documented CSV value) links nothing (`hybrid` is aliased, `hungarian` is not). | Alias `hungarian`/`hybrid` to overlap or implement; reject unknown methods at startup. |
| T5 | `bfs2/tracking/gap_closing.py:102-109` | Medium | Gap closing uses raw Euclidean `(z,y,x)` distance, ignoring `z_scale`. | Pass `z_scale` and scale the Z component. |
| T6 | `bfs2/tracking/nucleus_tracker.py:342` | Medium | `add_timepoint` resets `self.track_history = {}` every call -> never accumulates. | Remove reset or update incrementally. |
| T7 | `bfs2/tracking/auto_tuner.py:511-520` | Medium | First-pass uses loop index `i` as timepoint instead of `sample_indices[i]`. | Pass actual timepoint. |
| T8 | `bfs2/tracking/auto_tuner.py:1591-1603` | Medium | Refinement comment says "lower min_overlap to accept more" but suggests a higher value (0.10 > 0.05). | Lower the value or fix the rationale. |
| T9 | `bfs2/tracking/cost_functions.py:631-668` | Medium | `distance_rescue` uses greedy nearest-neighbor; two parents can claim the same daughter. | Second Hungarian / mutual-NN filter on rescue candidates. |
| T10 | `bfs2/tracking/mitosis_detection.py:214-237` | Medium | Volume-based mitosis can leave stale `track_id`/parent on single-frame remnants in `timepoint_nuclei`. | Sync `timepoint_nuclei` and prune orphans after rewiring. |

### Tracking — performance / GPU memory

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| T11 | `bfs2/tracking/cost_functions.py:228-236`; `iou_matching.py:346-352` | Medium | Dense `n_prev x n_curr` distance matrix + full Hungarian per frame pair. | Sparse candidate lists within `search_radius`; Hungarian on candidates only. |
| T12 | `bfs2/tracking/iou_matching.py:295-315, 331-342` | Medium | GPU path filters pairs via list comprehensions over `cp.asnumpy(...)` and per-pair motion-cost Python loop. | Keep filtering on GPU; vectorize motion cost. |
| T13 | `bfs2/tracking/nucleus_tracker.py:1214-1229` | Medium | Per-label `areas_gpu[lbl].get()` loop over `1..max_label` -> thousands of small syncs. | Transfer bincount arrays once; iterate present labels via `cp.nonzero`. |
| T14 | `bfs2/tracking/file_utils.py:349-387, 674-693` | Medium | `regionprops(mask)` on full 3D masks per sampled file. | Reuse `extract_nuclei_from_mask` / bincount+bbox. |
| T15 | `bfs2/tracking/nucleus_tracker.py:856-874` | Low | O(n^2) Python pairwise distance in unmatched-nuclei diagnostics. | Gate behind `debug_mode`; cap sample; vectorize. |
| T16 | `bfs2/tracking/nucleus_tracker.py:330-338` | Medium | Full uint16 masks retained for the gap window (multi-GB on lattice). | Store bboxes + cropped masks, or compress. |
| T17 | `bfs2/tracking/iou_matching.py:104-107` | Medium | Intersection bincount `minlength=(max_prev+1)*(max_curr+1)` sized by label-ID space. | Remap labels to contiguous indices per frame. |

### Segmentation — correctness

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| S1 | `bfs2/segmentation/orchestrator.py` (no call sites); `bfs2/api.py:681-694`; `bfs2/segmentation/merge_detection.py:548+` | **High** | `seg_enable_merged` + merge/reseg params flow through API/CLI/UI but `run_segmentation()` never calls `detect_merged_nuclei_gpu`/`integrate_resegmented_results_gpu` — dead in production. | Invoke merge detection + reseg + integration in the orchestrator. |
| S2 | `bfs2/segmentation/orchestrator.py:1157-1173` | Medium | `cell_by_nuclei` harmonization: `cyto_to_nuc_lut[best_cyto] = nuc_id` last-wins; one cyto can be mislabeled. | Assign each cyto to its single best nucleus (reverse mapping). |
| S3 | `bfs2/segmentation/merge_detection.py:664-687` | Low | Invalid bbox guard casts `.astype(int)` before checking `== np.inf`, so infinities become large ints and are never skipped. | Check finiteness on floats before cast. |
| S4 | `bfs2/segmentation/roi_detection.py:1622-1623, 1779-1780` | Medium | Module-global `_last_roi_mask_2d` shared/overwritten by parallel batch workers. | Return the mask from `detect_roi_gpu` instead of a global. |

### Segmentation — performance / GPU memory

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| S5 | `bfs2/segmentation/postprocessing.py:483-535` | **High** | Fragment-fixing does per-Z-slice GPU->CPU->GPU ping-pong (`cp.asnumpy` -> skimage `label` -> `cp.asarray`). | Batch slices / one CPU CC pass over the full stack / GPU CC. |
| S6 | `bfs2/segmentation/roi_detection.py:861-868, 976-979, 1807-1816` | Medium | ROI Otsu/histogram pipeline copies sample to CPU; repeated for `z_extra_volumes`. | Cache thresholds per channel; shared smaller sample. |
| S7 | `bfs2/segmentation/merge_detection.py:438-445` | Medium | `_batch_z_profiles` allocates `(max_label+1) x Z` dense matrix. | Compute profiles only for `candidate_ids` via compact remap. |
| S8 | `bfs2/segmentation/orchestrator.py:3051-3069, 3209-3211` | Low-Med | Dual-GPU `ThreadPoolExecutor` shuts down only on cyto success; leaks threads on early raise. | `try/finally` with `executor.shutdown(wait=True)`. |
| S9 | `bfs2/segmentation/orchestrator.py:1018-1045, 1195-1198` | Medium | Harmonize + overlap matrix upload both masks multiple times per timepoint. | Chain in one GPU session keeping `nuc_gpu`/`cyto_gpu` alive. |
| S10 | `bfs2/segmentation/merge_resegmentation.py:104-116` | Medium | Each merged object `.copy()` + `cp.asnumpy` for volume and mask. | Process sequentially with `del`/pool free; in-place/pinned memory. |
| S11 | `bfs2/segmentation/merge_detection.py:656-662` | Medium | Entire `(max_label+1, Z)` smoothed profile transferred to CPU though only ~10-50 candidates analyzed. | Transfer only `candidate_ids` rows. |

### Auto-tuner

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| S12 | `bfs2/tracking/auto_tuner.py:528-534, 557-559` | Medium | Displacement stats ignore `z_scale` while the tracker applies it -> miscalibrated `max_jump_factor`/`max_z_step`. | Apply the same `z_scale` weighting. |
| S13 | `bfs2/tracking/auto_tuner.py:1012-1016` | Low | `timepoints_processed` uses estimated sample count, not actual. | Use `len(sample_indices)`. |

---

## 4. IO subsystem

### High / critical

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| I1 | `bfs2/io/remote_file_utils.py:2915-3010, 200-204` | **High** | S3 ND2 `read_zstack` uses raw HTTP `requests.get` (Range), not fsspec — `s3://` reads fail at read time though metadata succeeds. | Route all byte-range reads through fsspec/s3fs or presigned HTTPS. |
| I2 | `bfs2/io/remote_file_utils.py:1354, 2401, 2579, 2673, 2979, 3007-3029` | **High** | Fixed `chunk_size_estimate` can truncate ND2 chunks (long names / compressed payloads) -> decode failures. | Read 16-byte header first to compute exact `16 + name_len + data_len`. |
| I3 | `bfs2/io/remote_file_utils.py:2143-2182` | **High** | Remote interleaved multichannel falls back to per-channel `read_zstack` -> ~Nx network I/O. | Implement remote single-pass multichannel (mirror local path). |
| I4 | `bfs2/io/czi_reader.py:80-88, 97-104` | **High** | `__init__` always `_open_reader()` before checking metadata cache; raw extraction opens one reader per T x C. | Check cache first; defer open to first read; reuse a long-lived reader. |
| I5 | `bfs2/io/metadata_extractor.py:416-447` | **High** | `_extract_metadata_remote_nd2` opens `RemoteND2Reader`, then `get_nd2_metadata_remote` reopens and reparses for voxel sizes. | Parse voxel sizes in `_parse_metadata` / read from cache. |
| I6 | `bfs2/io/metadata_extractor.py:444-447` | **High** | ND2 missing voxel sizes default to 1.0 um (BioImage path raises). | Raise or propagate `None` and force explicit override. |
| I7 | `bfs2/io/metadata_extractor.py:312-313` | **High** **[verified]** | `safe_glob(path, "*.nd2")` swaps args (signature is `safe_glob(pattern, root_dir)`); legacy directory branch never finds files. Fast path at 284 is correct. | `safe_glob("*.nd2", path)` / `safe_glob("*.czi", path)`. |

### Medium

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| I8 | `bfs2/io/remote_file_utils.py:28-29, 853-876`; `czi_reader.py:21-22, 175-176` | Medium | `_nd2_metadata_cache` has no lock (CZI cache does) -> race under ThreadPool init. | Guard with a lock / per-URL lock. |
| I9 | `bfs2/ui/streamlit_app/pages/load_data.py:1410-1416`; `czi_reader.py:60-62` | Medium | `clear_file_caches()` clears ND2 cache but not CZI cache. | Also call `clear_czi_metadata_cache()`. |
| I10 | `bfs2/io/czi_reader.py:302-325, 374-395` | Medium | CZI parallel reads open N+1 reader instances (64 MB subblock cache each). | Thread-local reader reuse; cap workers vs cache budget. |
| I11 | `bfs2/io/remote_file_utils.py:2416-2424, 2267-2274, 2787-2790` | Medium | Thread-local `open(self.url, "rb")` handles never closed -> FD leak. | Close in `finally` after executor shutdown. |
| I12 | `bfs2/io/remote_file_utils.py:821-882` | Medium | `_initialize` leaves fsspec `_file` open after metadata parse. | Close after caching (lazy reopen exists). |
| I13 | `bfs2/io/remote_file_utils.py:848-850, 1309-1366` | Medium | `_verify_channel_mapping` does a full frame download + 2nd fetch on every cache miss. | Cache verification result; skip on local fast path. |
| I14 | `bfs2/io/filelist_generator.py:404-420, 215-245` | Medium | New reader per scene for crop preview; CZI path uses `CziFile` that is never closed. | Reuse one reader per file; use `CZIReader` context manager. |
| I15 | `bfs2/io/metadata_extractor.py:277-279, 393-469, 535-610` | Medium | `scene=` ignored for ND2; BioImage path never `set_scene` before reading dims -> scene 0 only. | `bio.set_scene(scene)` before `_extract_dimensions`. |
| I16 | `bfs2/io/metadata_extractor.py:602-610` | Medium | `_extract_dimensions` silently returns dummy `(1,1,1,512,512)` on exception. | Re-raise / explicit error. |
| I17 | `bfs2/io/czi_reader.py:134-155` | Medium | CZI voxel: Y never parsed; X used for both axes. | Parse Y separately; expose `pixel_size_x/y_um`. |
| I18 | `bfs2/io/czi_channel_metadata.py:330-339` | Medium | Excitation/Emission wavelengths used as raw floats without unit normalization. | Read unit attrs or apply documented defaults. |
| I19 | `bfs2/io/metadata_extractor.py:44-77` | Medium | `is_zarr_directory` walks the entire tree on every check. | Check immediate `.zgroup`/`.zattrs`; cache per path. |
| I20 | `bfs2/io/tiff_folder.py:505-506, 280-342` | Medium | `load_zstack_from_tiff_folder` re-globs/re-parses via `scan_tiff_folder` per read when `df=None`. | Pass cached `df` from caller. |
| I21 | `bfs2/io/tiff_folder.py:525-536` | Medium | Per-slice `imread` + `np.stack` -> full 3D volume in RAM per load. | memmap/page-series read. |
| I22 | `bfs2/io/tiff_folder.py:387-391` | Medium | `tiff_folder_to_image_metadata` uses scene 0 only for T/C/Z counts. | Per-scene validation/metadata. |
| I23 | `bfs2/postprocessing/omezarr_converter.py:1227-1273, 2497-2500` | Medium | `convert_single_file` uses bare `BioImage(path)` (no `get_bioimage_kwargs`) -> remote misses config, eager-load fallback. | Pass `get_bioimage_kwargs` / route via remote readers. |
| I24 | `bfs2/postprocessing/omezarr_converter.py:3430-3452` | Medium | uint16 downcast `imread`s all mask files fully just to find `max(label)`. | Sample max from one plane / tifffile stats. |
| I25 | `bfs2/postprocessing/omezarr_converter.py:1109-1124` | Medium | Pyramid generation re-`imread`s every TIFF per level x timepoint. | Downsample from level-0 zarr. |
| I26 | `bfs2/postprocessing/omezarr_converter.py:1844-1846, 1867-1869` | Medium | `_load_source_acquisition_metadata` skips remote sources via `Path.exists()`. | Support fsspec / accept pre-extracted metadata. |
| I27 | `bfs2/postprocessing/omezarr_converter.py:192-211` | Medium | `_PrefetchCache` holds up to `ahead` full TIFF volumes; multiplied by parallel positions. | Prefetch bytes/mmap; tie `ahead` to RAM. |

### Low

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| I28 | `bfs2/postprocessing/omezarr_converter.py:610-614, 752-756` | Low | Write-fallback double-reads source on failure. | Retain volume in memory through retry. |
| I29 | `bfs2/io/remote_file_utils.py:200-204` | Low-Med | `_fetch_and_decode_chunk_mp` uses bare `requests.get` (no pooling, no S3). | Centralize range-read helper. |
| I30 | `bfs2/io/remote_file_utils.py:3106-3138` | Low | `to_dask()` builds a new reader per (T,C); output shape missing `S`. | Reader pool / single locked reader; add `S`. |
| I31 | `bfs2/io/metadata_extractor.py:616-714` | Low | Dozens of unconditional `print()` in `_extract_channel_names`. | Gate behind `logger.debug`. |
| I32 | `bfs2/io/remote_file_utils.py:360-373` | Low | `get_file_extension` `split(".")[-1]` breaks on dotted extensionless paths. | Use `Path(...).suffix`. |
| I33 | `bfs2/io/manifest.py:255-257, 326-327, 373` | Low | Bare `Path.exists()` on potential Windows UNC paths. | Use `safe_path_exists`. |
| I34 | `bfs2/visualization/zarr_loaders.py:629-637` | Low | `@lru_cache` on zarr groups by path string, never invalidated. | Cache on `(path, mtime)`. |
| I35 | `bfs2/io/czi_reader.py:236-237` | Low | `scene_spec = str(s)` 0-based; verify pylibczirw convention for `s>0`. | Confirm API; add `s>0` integration test. |

---

## 5. Streamlit UI

### High

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| U1 | `bfs2/ui/streamlit_app/pages/load_data.py:3533-3542, 4293-4302` | **High** | ROI channel uses `st.multiselect(max_selections=1)` (forbidden anti-pattern; empty-list state doesn't survive sync). | Replace with `st.selectbox`. |
| U2 | `bfs2/ui/streamlit_app/pages/load_data.py:5236-5293` | **High** | Preview auto-reloads full stacks on any timepoint/Z/channel/scene/file change with no debounce/load gate. | Load on explicit click or debounce via hash compare. |
| U3 | `bfs2/ui/streamlit_app/pages/load_data.py:6014-6033` | **High** | File inspector calls `set_param(..., save=True)` unconditionally every rerun -> CSV writes + spurious callbacks. | Compare before writing; batch only on actual change. |
| U4 | `bfs2/ui/streamlit_app/pages/load_data.py:860-863, 1315-1321` | **High** | Full 3D Z-stacks stored in `@st.cache_data`. | `@st.cache_resource` with LRU/size cap; scope + evict in `clear_file_caches()`. |
| U5 | `bfs2/visualization/widgets.py:1033-1049` | **High** | Flat plugin mask layers loaded eagerly (`imread` per file, `add_labels` without `cache=True`/Dask). | Use `create_lazy_stack` + `cache=True`. |
| U6 | `bfs2/ui/streamlit_app/pages/visualize.py:2755-2802, 2930-2936, 3068-3070` | **High** | Export (video/montage/series) reads every timepoint/full volumes into memory. | Stream one frame at a time; lazy/memmap; max-frame limits. |

### Medium

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| U7 | `bfs2/ui/streamlit_app/pages/load_data.py:3572-3593` | Medium | Z detection channels repopulate on empty -> cannot "clear all". | Allow empty with documented default. |
| U8 | `bfs2/ui/streamlit_app/pages/load_data.py:2406-2427` | Medium | Empty "Channels to Process" becomes `"all"`; can't express "none". | Treat empty as empty; only full selection -> `"all"`. |
| U9 | `bfs2/ui/streamlit_app/pages/load_data.py:2395-2401` | Medium | Multiselect mixes `default=` + dynamic `key=` (desync risk). | Use `sm.multiselect` or pre-seed and omit `default=`. |
| U10 | `bfs2/ui/streamlit_app/pages/load_data.py:2897-2914, 2974-2983` | Medium | Histogram slices stored in `session_state`. | Keep display metadata only; cache slices. |
| U11 | `bfs2/ui/streamlit_app/pages/load_data.py:3756-3782` | Medium | `_display_crop_histogram` (matplotlib) runs every rerun once data exists. | Gate behind button / cache figure bytes. |
| U12 | `bfs2/ui/streamlit_app/pages/load_data.py:5826, 2254-2260` | Medium | `_sync_metadata_to_all_files` runs every CSV-mode render. | Run once per CSV/file-table change via signature. |
| U13 | `bfs2/ui/streamlit_app/state.py:101`; `load_data.py:5917-5945` | Medium | Full editable file DataFrame in `session_state`, copied per rerun for `st.data_editor`. | Paginate; CSV as source of truth. |
| U14 | `bfs2/ui/streamlit_app/pages/features.py:168-199, 1258` | Medium | `_detect_channel_indices` `rglob`s all TIFFs every render (uncached). | `@st.cache_data(ttl=30)`. |
| U15 | `bfs2/ui/streamlit_app/pages/segment.py:251` | Medium | `any(rglob("*.tif"))` every render. | Cache / shared discovery helper. |
| U16 | `preprocessing.py:2431-2433, 258-260`; `postprocessing.py:1087-1089`; `track.py:2014-2016` | Medium | `detect_gpus()` (NVML) runs in main body every rerun. | `@st.cache_resource` with short TTL. |
| U17 | `bfs2/ui/streamlit_app/pages/visualize.py:521-537, 547-570` | Medium | All four tabs execute on every rerun. | `@st.fragment` per tab / lazy-render by active tab. |
| U18 | `bfs2/ui/streamlit_app/pages/visualize.py:602-616` | Medium | Network Zarr discovery uncached on every rerun. | Cache with TTL + "Rescan" button. |
| U19 | `bfs2/ui/streamlit_app/state_manager.py:464-494`; `visualize.py:676-680` | Medium | `sm.multiselect` hydrates from CSV when non-empty, overwriting widget state; `default=X or fallback` can re-select after clear. | Seed only when key missing; prefer session state. |
| U20 | `bfs2/ui/streamlit_app/pages/postprocessing.py:1283-1291` | Medium | Zarr multiselect seeds on first render but lacks stale-option prune -> `InvalidOptionValue` if options shrink. | Mirror TIFF-target pruning. |
| U21 | `bfs2/visualization/napari_viewer.py:242-249` | Medium | Mask-fallback track extraction reads full 3D masks eagerly at launch. | Prefer tracking JSON; else downsampled 2D max-proj. |
| U22 | `bfs2/ui/streamlit_app/pages/load_data.py:869-872, 1014` | Medium | `_lf_prediction_cache` / `_lf_predictor_cache` grow without eviction. | LRU; clear in `clear_file_caches()`. |
| U23 | `bfs2/ui/streamlit_app/pages/preprocessing.py:672-673, 735-736` | Medium | Intensity results held in `session_state` indefinitely. | Persist to disk; keep path + summary. |

### Low

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| U24 | `load_data.py:5362-5363, 5381-5390` | Low | `preview_image` PIL object kept in session. | Cache by param hash / regenerate. |
| U25 | `visualize.py:2418-2455` | Low | `load_feature_data` / `load_tracking_data` uncached. | `@st.cache_data` keyed on mtime. |
| U26 | `visualize.py:2365-2377, 1167` | Low | Quick Preview reads one file but hardcodes slider bounds (`max_value=200`). | Read metadata for bounds; load single 2D slice. |
| U27 | `load_data.py:5969-5990` | Low | `inspect_sel` stale-index guard deletes key without setting a valid default. | Set first valid option after prune. |
| U28 | `load_data.py:~3324 (render_crop_settings), ~4066 (render_crop_settings_csv)` | Low | ~800-line crop UI duplicated (ROI bug exists in both). | Extract shared builder with `key_prefix`. |
| U29 | `state_manager.py:464-477` | Low | `multiselect` re-reads CSV every render, ignoring widget-first semantics. | Prefer session state when key exists. |
| U30 | `load_data.py:507-527` | Low | `get_cached_metadata` reads `get_params()` inside `@st.cache_data` (stale until TTL). | Pass layout params as explicit cache-key args. |
| U31 | `track.py:140-154`; `features.py:362-401`; `visualize.py:339-412` | Low | Duplicated mask discovery `rglob` without shared cache. | Centralize `discover_mask_sources` with shared cache. |
| U32 | `widgets.py:1049` | Low | Flat mask `add_labels` missing `cache=True`. | Add `cache=True` for Dask / prefer lazy. |

---

## 6. Spheroid plugins

### Correctness

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| SP1 | `bfs2/plugins/plugin_spheroid_fluidization.py:2843-2860, 2887-2895, 2938, 4115-4120, 4283` | **High** | `pos_per_t`/`sff_per_frame` skip frames (<4 cells or failed sphere fit) but `times_for_frames` is built from the full `times` list -> `zip()` mis-pairs time/sphere with each flow field. | Maintain a parallel `times_per_frame` and use it everywhere. |
| SP2 | `bfs2/plugins/plugin_spheroid_thickness.py:1823, 4070-4075` | Medium | `max_gap_area` (2D px^2) reused as `min_lumen_voxels` (3D CC voxel count). | Add a separate `min_lumen_voxels` parameter. |
| SP3 | `bfs2/plugins/plugin_spheroid_thickness.py:3372, 3649-3657` | Medium | Top/bottom asymmetry computed from gap-filled heatmap (interpolated bins), not measured bins. | Compute from `cnt_map > 0` bins before nearest-fill. |
| SP4 | `bfs2/plugins/plugin_spheroid_fluidization.py:4004-4012` | Low | Vorticity overlay snaps to nearest coarse bin -> piecewise-constant curl + seam artefacts. | Periodic bilinear interpolation. |
| SP5 | `bfs2/plugins/plugin_spheroid_fluidization.py:1530-1532` | Low | Kabsch uses `centres[:-1]` for both frames; comment vs implementation mismatch; drift leaks if centre moves fast. | Center `pos_tp` with `centres[1:]` or document; subtract translational drift. |

### Performance

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| SP6 | `bfs2/plugins/plugin_spheroid_thickness.py:3669-3677` | **High** | Per-cell volume via `(cell_mask_local == cid).sum()` full-volume scan per ID. | Reuse `xp.bincount(cell_mask_local.ravel())`. |
| SP7 | `bfs2/plugins/plugin_spheroid_fluidization.py:2597-2614, 2179-2190` | **High** | Shape metrics: `lbl == lab` + erosion + `argwhere` per label per timepoint (O(T x L x nvox)). | One `regionprops`/bincount pass per frame; vectorized PCA on subsampled coords. |
| SP8 | `bfs2/plugins/plugin_spheroid_thickness.py:2613, 3560, 1800-1823, 4297-4313` | **High** | `_find_lumen` recomputed independently in metrics, interface classification, and classification-volume export. | Compute lumen once per colony and pass it through. |
| SP9 | `bfs2/plugins/plugin_spheroid_thickness.py:3341-3342` | **High** | Full 3D `distance_transform_edt(solid)` per colony, no caching. | EDT only in a narrow band around `inner_b`; reuse lumen/solid; CPU spill for huge crops. |
| SP10 | `bfs2/plugins/plugin_spheroid_fluidization.py:3921, 4056-4134, 2607-2608` | **High** | `_rasterize_*_volume` allocates `np.zeros(mask_shape)` (full 3D) per frame x overlay kind -> host OOM. | Rasterize into a tight shell bbox; write cropped TIF with offset metadata. |
| SP11 | `bfs2/plugins/_fluidization_kernels.py:180-206` | Medium | `g4_curve_and_xi` O(T x n^2) Python loop with pairwise tensors. | Chunk over cells; cap/subsample at large N. |
| SP12 | `bfs2/plugins/_fluidization_kernels.py:445-463` | Medium | Steinhardt `Q_l` copies `(T,N,K)` to CPU for `scipy.special.lpmv` per `m`, re-uploads. | Cache Legendre factors; stay on GPU; reduce K/T. |
| SP13 | `bfs2/plugins/_fluidization_kernels.py:361-367` | Medium | `pair_correlation_per_time` pulls full `(T,N,3)` to host for bbox normalization. | Compute extent on device. |
| SP14 | `bfs2/plugins/plugin_spheroid_fluidization.py:1784-1795, 1733-1766` | Medium | `_build_neighbour_tensor` brute-force O(N^2) kNN per frame. | Spatial index above a threshold; batch frames. |
| SP15 | `bfs2/plugins/plugin_spheroid_fluidization.py:3853-3892, 3920-3938` | Medium | Streamline overlay creates a matplotlib figure + per-point Python densify loops per frame. | NumPy integrator on lat/lon grid; cache segments. |
| SP16 | `bfs2/plugins/plugin_spheroid_fluidization.py:2887-2895` | Medium | `spherical_flow_field` recomputed per frame with `streamline_time_window > 1`. | Precompute per-frame bin accumulators; rolling sum. |
| SP17 | `bfs2/plugins/plugin_spheroid_thickness.py:3474-3481, 4226-4246` | Medium | Per-colony full-volume `colony_labels == label_id` on GPU. | Precompute per-label bboxes once. |
| SP18 | `bfs2/plugins/plugin_spheroid_thickness.py:3487, 3536, 3565-3569` | Medium | Repeated `int(mask.sum())`/`float(solid.sum())` device syncs per colony. | Batch reductions; sync once per stage. |
| SP19 | `bfs2/plugins/plugin_spheroid_fluidization.py:2768-2774` | Low | `df.loc[df["timepoint"]==t]` inside a loop (O(T x rows)). | Single `groupby`. |
| SP20 | `bfs2/plugins/_fluidization_kernels.py:512-530` | Low-Med | `neighbour_survival_curve` precomputes all `edges_per_t` + T x L inner loops. | Compute edges lazily; sparse structure. |
| SP21 | `bfs2/plugins/_fluidization_kernels.py:1159-1164` | Medium | `c_long_geodesic` allocates `(N,N,3)` tangent tensor per frame (~96 MB at N=2000). | Upper-triangle batches without full tensor. |
| SP22 | `bfs2/plugins/plugin_threshold_filter.py:279-281` | Low | `_remove_small_objects` loops components with `np.sum(labeled==i)`. | `np.bincount(labeled.ravel())`. |

### GPU / host memory

| # | File:Lines | Severity | Issue | Suggested fix |
|---|-----------|----------|-------|---------------|
| SP23 | `bfs2/plugins/plugin_spheroid_fluidization.py:3921, 4115-4134` | **High** | Three overlay kinds x T frames x full `(Z,Y,X)` float32+uint16 buffers -> host OOM (see SP10). | Shell-local cropping. |
| SP24 | `bfs2/plugins/plugin_spheroid_thickness.py:4087-4089, 4164-4226` | Medium | `colony_labels`/`cell_mask` kept on GPU through the whole file while colonies processed sequentially. | Spill to CPU after CC; keep only bbox crops on GPU. |
| SP25 | `bfs2/plugins/_fluidization_kernels.py:448-463` | Medium | Steinhardt `Y_host` complex `(2l+1, T*N*K)` allocated on host then copied back. | Process in (T,N) chunks; avoid round-trip. |

---

## Recommended remediation priority

1. **Correctness-first (silent wrong results):** T1-T4, S1, P8, P9, P16, P17, P22, P26, P27, P31, I6, I7, F19-F21, SP1. Mostly one-to-few-line fixes with outsized impact on scientific validity.
2. **GPU correctness stubs:** F19/F20/F21 — compute correctly or rename as explicit proxy columns so downstream analysis isn't misled.
3. **OOM / throughput:** F4, P1-P4, S5, SP6-SP10, SP23, I1-I5, and the per-label `bincount` conversions (F8-F10, T13, T17, SP7).
4. **UI:** U1-U6 (ROI selectbox, preview load-gate, stop unconditional `set_param`, bound/evict caches, lazy export/Napari).
5. **Concurrency:** F25, S4, I8, I11 (serialize GPU per process, return ROI mask instead of global, lock ND2 cache, close handles).

---

## Positive patterns worth preserving

- Default CuPy memory pool (no private `set_allocator`): `measurement_pipeline.py:75-96`, `gpu_measurements.py:23-26` (avoids the documented free-the-wrong-pool trap).
- Explicit `del` of relabel temporaries + `free_all_blocks()` before large transfer: `cp_measure_wrapper.py:936-939, 1020-1025`.
- Chunked intensity/COM to avoid multi-GB coordinate arrays: `measureobjectintensity.py:175-295`.
- Overlap counting via encoded `(label_a, label_b)` bincount (O(V)): `iou_matching.py`, `orchestrator.compute_overlap_matrix_gpu`.
- Per-GPU Cellpose model pooling: `orchestrator._borrow_model_from_pool`, `preload_segmentation_models`.
- Napari overlay images use `create_lazy_stack` + single-timepoint contrast sampling: `widgets.py:1070-1074, 1130-1134`; primary image/mask paths use Dask + `cache=True` (`napari_viewer.py:635, 867-874`).
- Thickness plugin mitigations: coordinate subsampling caps, CPU spill via `BFS2_SPHEROID_CPU_FALLBACK_VOXELS`, one-file-per-GPU, no cross-thread pool drains (`plugin_spheroid_thickness.py:3736-3739`).

---

*Generated as a static review; no benchmarks or tests were run. Verify line numbers against the current tree before acting.*
