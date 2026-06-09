# AllenCell Issue Resolutions — validation report

**Date:** 2026-06-09 · **Repo:** `derekthirstrup/BFS` @ `main` (all fixes merged) · **Mirror:** `AllenCell/biofile-segmentation`

Each section below is ready to paste into the corresponding AllenCell issue before closing it. Every fix is merged to `main`; each is backed by a unit/integration test that reproduces the original defect's condition and asserts the corrected behavior. Validation tests were run on a CUDA box (torch 2.12.0+cu132, cupy 14.1.1), so torch/GPU code paths were exercised — not just CPU.

> Run any command below from the repo root with `python -m pytest <path> -q`.

Legend: ✅ resolved & validated · ⚠️ resolved in-repo + validated, but a real-world (Windows/GPU/network) smoke test is still recommended before final closure · ❌ not closeable yet.

---

## #7 — CP3 Runner glob `*_C0_T<num>.tif` rejects single-channel OME-TIFFs

**Status:** ✅ Resolved (on `main`, PR #282).

**Resolution:** `denoise_cp3_runner.py` now falls back from the strict `*_C{ch}_T*.tif` glob to a permissive `*_T*.tif` when the strict pattern matches zero files, the timepoint regex is OME-aware (`_T(\d+)\.(?:ome\.)?tiff?$`), and a zero-discovery run hard-fails with `sys.exit(2)` instead of reporting "Completed 0/0 tasks".

**Validation:** `tests/test_preprocessing/test_denoise_cp3_runner_glob.py` → **3 passed**. Confirms the issue's exact filename (`..._T017.ome.tif`) is discovered via the fallback glob and OME-aware timepoint parse.

---

## #8 — Headless CLI dead-ends for OME-TIFF; `_source_to_folder` missing `AttenuationCorrected`

**Status:** ✅ Resolved (PR #282 for the resolver/segment paths; PR #423 for the standalone-preprocess gap).

**Resolution:** `_source_to_folder` gained the missing entries plus a literal-folder-name fallback; the segment sub-command channel/escape-hatch/default-injection dead-ends were fixed (PR #282). PR #423 made the standalone `preprocess --input_path <single>.ome.tif` path coerce a single `.tif/.tiff/.ome.tif/.ome.tiff` file to its parent dir and route it through TIFF-directory handling (mirroring the batch path), and the "Unsupported input type" message now lists individual TIFF/OME-TIFF files.

**Validation:** `tests/test_preprocess_single_ometiff.py tests/test_cli_source_to_folder.py` → **7 passed**. Confirms a single `.ome.tif` no longer raises "Unsupported input type" and `seg_nuclei_input_source=AttenuationCorrected` resolves.

---

## #234 — Streamlit UI drops `label_free_model_dir`; batch reports success for a skipped stage

**Status:** ✅ Resolved (PR #426).

**Resolution:** The preprocessing UI now forwards `label_free_model_dir` (and the other `label_free_*` fields, including in `pipeline_actions.run_preprocessing_stage`) into `PreprocessRequest`, so a user-configured model dir is honored instead of silently defaulting to `models/labelfree`. The batch-path return now compares the enabled stages against the stages that actually ran (`_batch_success`) and reports `success=False` + a clear error when an enabled stage (e.g. `label_free_prediction`) was skipped.

**Validation:** `tests/test_preprocessing/test_label_free_request_wiring.py` → **6 passed**. Confirms the configured model dir reaches the request, and that a skipped enabled stage yields `success=False`.

---

## #235 — CuPy runtime errors abort segmentation in `upsample_masks` / `compute_overlap_matrix_gpu`

**Status:** ✅ Resolved (PR #427).

**Resolution:** Both GPU fast-paths now catch any `Exception` (not just `ImportError`) and fall back to the CPU implementation with a warning, so a CuPy runtime error like "Failed to auto-detect CUDA root directory" no longer aborts the run. GPU buffers are freed in a `finally` (best-effort) so repeated failures don't ratchet VRAM.

**Validation:** `tests/test_segmentation/test_gpu_runtime_fallback.py` → **2 passed**. Each test injects a fake CuPy whose `asarray` raises `RuntimeError("Failed to auto-detect CUDA root directory")` and asserts the function returns the correct CPU result instead of propagating.

---

## #236 — GPU runtime wheels missing → "Failed to auto-detect CUDA root directory" ⚠️

**Status:** ⚠️ Mitigation merged (PR #428); see note below before closing.

**Resolution:** A startup probe in `bfs2/utils/xp.py` runs a cheap `cupy.asarray([1]).sum()`; if the CUDA runtime can't initialize it logs an actionable warning and degrades to CPU globally instead of crashing mid-run. (The standalone `nvidia-*-cu13` runtime wheels were intentionally **not** added — the supported stack is CUDA 13.2, backward-compatible with 13.0; `Failed to auto-detect CUDA root directory` is a library-discovery issue, not a version one.)

**Validation:** `tests/test_xp_cupy_probe.py` → **2 passed**. Confirms the probe returns the exception on a simulated broken runtime (→ CPU fallback) and `None` on success.

**Before closing:** confirm on a clean Windows machine **without** the CUDA Toolkit that `python -c "import cupy; print(cupy.asarray([1]).sum())"` works under the cu132 stack. If it still raises, reopen — the follow-up is a `CUDA_PATH`/`cuda-pathfinder` hint, not standalone wheels.

---

## #237 — Standalone installer label-free; silent zero-output success ⚠️

**Status:** ✅ Resolved (installer half by `1c234566`; silent-success half by PR #424). ⚠️ Windows/GPU LF smoke recommended.

**Resolution:** The installers already install the `[label-free]` extra (`1c234566`). PR #424 makes all three label-free preprocessing paths `raise` (via a shared actionable `_lf_empty_pool_error`) when the model pool is empty, and each aggregation site raises `RuntimeError` on any failed file — so the run surfaces as `success=False` instead of `(name, True, "")` silent success.

**Validation:** `tests/test_preprocessing/test_lf_empty_pool_failure.py` → **2 passed** (on this torch-equipped box; the TIFF-path test `importorskip("torch")`s on torch-less CI). Drives the real `_process_tiff_directory` with an empty pool and asserts `result["success"] is False` and the error names the `label-free` extra.

**Before closing:** a quick Windows/GPU run confirming a real empty/missing-extra pool now fails loudly is advisable.

---

## #238 — Empty `seg_model_nuc`/`seg_model_cyto` raises ValueError despite "empty = built-in"

**Status:** ✅ Resolved (PR #429).

**Resolution:** Empty (or whitespace-only) `seg_model_nuc`/`seg_model_cyto` now falls back to the built-in `cpsam` with a warning (`_model_or_builtin`), matching the batch wrappers and `preload_segmentation_models`. The contradictory `_default_params.py` doc string was reconciled to `cpsam`.

**Validation:** `tests/test_segmentation/test_seg_orchestrator.py -k "model_or_builtin or defaults_to_cpsam"` → **4 passed**. Confirms empty/whitespace resolves to `cpsam` (and is accepted by the resolver), while an explicit value is preserved.

---

## #239 — `run_segmentation_pipeline` hardcodes `channel_idx = 0`

**Status:** ✅ Resolved (PR #430).

**Resolution:** `run_segmentation_pipeline` now parses the integer from the `channel` argument (`re.fullmatch(r"[Cc]?(\d+)", ...)`) and passes it as `nuclei_channel`, defaulting to `0` only when `channel` is empty/unparseable.

**Validation:** `tests/test_segmentation/test_seg_orchestrator.py -k "channel"` → **4 passed**. Confirms `channel="2"` and `"C2"` reach segmentation as index `2`; `""` and garbage default to `0`.

---

## #240 — `seg_skip_if_exists=True` ignored in the GUI per-timepoint loop

**Status:** ✅ Resolved (on `main`, `f0ccb33b`).

**Resolution:** `_filter_skip_if_exists` in the segmentation orchestrator honors `seg_skip_if_exists`, filtering already-on-disk timepoints out of the per-timepoint work list before dispatch.

**Validation:** `tests/test_segmentation/test_skip_if_exists.py` → **8 passed**. Confirms existing-output timepoints are skipped and the pairing invariant holds.

---

## #241 — Segmentation re-validates config on every per-timepoint call (97× per scene)

**Status:** ✅ Resolved (PR #431).

**Resolution:** New `validate_segmentation_config(params, input_dir)` runs **once** before the per-timepoint dispatch and raises a single aggregated `ValueError` (models resolvable, input dir exists & contains TIFFs recursively, ROI channel plausible, LF model dir/variant present). Empty models are treated as built-in `cpsam` (consistent with #238), and `seg_run_cyto` defaults to `True` to match runtime parsing.

**Validation:** `tests/test_segmentation/test_validate_seg_config.py` → **9 passed**. Confirms a missing model path raises once with an actionable message, empty model is accepted (`cpsam`), and a missing input dir / no-TIFF dir raises.

---

## #242 — No Stop control during preprocessing; closing GUI orphans the launcher chain ⚠️

**Status:** ✅ Bug A resolved & validated (PR #432). ⚠️ Bug B (orphan-kill) implemented but needs a Windows GUI test.

**Resolution:**
- **Bug A (Stop):** the preprocessing orchestrator now polls `is_stop_requested(project_root)` at per-stage/per-scene checkpoints and aborts cleanly via `StopProcessing`; the UI/orchestrator now share the same `project_root` so the flag file location matches.
- **Bug B (orphans):** `streamlit_launcher.py` spawns the child in a new process group (POSIX) / Windows Job Object with `KILL_ON_JOB_CLOSE` (handle kept alive), with atexit/signal teardown.

**Validation:** `tests/test_streamlit_launcher.py` → **5 passed**. Confirms command build, new-session spawn kwargs, POSIX process-group termination, and that `main` registers teardown + propagates the child's return code.

**Before closing:** Bug B's actual orphan-kill behavior needs a real Windows packaged-GUI test (launch, close the window, confirm streamlit + worker processes all exit). The OS-specific branches are unit-validated by control flow but not by a live Windows run.

---

## #244 — Deselecting a scene in Load Data has no effect

**Status:** ✅ Resolved (on `main`, PRs #221/#222/#283/#400).

**Resolution:** Segment/track/features honor the filelist `selected` column; scene-selection handles Windows backslash paths on Linux, expands multi-scene files into per-scene rows, and matches OME-Zarr scene folders.

**Validation:** `tests/test_io_modules/test_filelist_selected_filtering.py tests/test_utils/test_scene_selection_user_scenario.py` → **11 passed**. Confirms deselected scenes are filtered out of downstream processing.

---

## #245 — Example CSV hardcoded `lf_*_channel_index` + "Label Free" typo corrupts cyto seg ⚠️

**Status:** ✅ In-repo fixes resolved & validated (PRs #204/#207 + #425). ⚠️ Network-share example CSV is out of repo.

**Resolution:** `lf_*_channel_index` defaults are empty and auto-derived from `channel_count` at runtime (so `channel_count=1` → 1/2, not 3/4); Label-Free source matching is now robust — `is_label_free_source` lowercases and strips all non-alphanumerics before comparing to `"labelfree"`, so `"Label Free"`, `"labelfree"`, `"Label_Free"`, `"LABEL-FREE"` all route correctly and cyto reads its own channel.

**Validation:** `tests/test_segment_page_lf_source.py` → **18 passed**. Confirms every spelling variant routes to label-free and brightfield/raw/empty do not.

**Before closing:** the shared example CSV on `\\allen\aics\lumenoid\...configs_example_20xLabelfree\` is outside this repo and should be regenerated with generic defaults + the corrected source string.

---

## #243 — Some path fields only accept Windows-style paths ❌ (not closeable)

**Status:** ❌ Cannot resolve/close yet — needs reporter input.

The issue is a self-described placeholder ("the failing field has not been narrowed to a specific UI input … please request the reporter narrow this down"). The repo already handles `C:\`, `C:/`, and `/mnt/c/...` via `path_utils.normalize_path` / `cli._looks_like_absolute_path`, with passing tests (`tests/test_utils/test_path_utils.py`). **Please ask the reporter for the exact field (GUI input or CSV column) and the exact error/traceback** before this can be reproduced and fixed.

---

### Summary

| Issue | Status | Resolving PR / commit | Validating test result |
|------:|--------|-----------------------|------------------------|
| #7 | ✅ | #282 | 3 passed |
| #8 | ✅ | #282, #423 | 7 passed |
| #234 | ✅ | #426 | 6 passed |
| #235 | ✅ | #427 | 2 passed |
| #236 | ⚠️ | #428 | 2 passed (Windows smoke pending) |
| #237 | ✅⚠️ | `1c234566`, #424 | 2 passed (Win/GPU smoke advised) |
| #238 | ✅ | #429 | 4 passed |
| #239 | ✅ | #430 | 4 passed |
| #240 | ✅ | `f0ccb33b` | 8 passed |
| #241 | ✅ | #431 | 9 passed |
| #242 | ✅⚠️ | #432 | 5 passed (Win orphan-kill pending) |
| #244 | ✅ | #221/#222/#283/#400 | 11 passed |
| #245 | ✅⚠️ | #204/#207, #425 | 18 passed (share CSV out of repo) |
| #243 | ❌ | — | needs reporter info |
