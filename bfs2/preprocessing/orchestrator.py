"""
Preprocessing orchestrator for BFS 2.0 pipeline.

Coordinates preprocessing stages:
1. Raw extraction from ND2/CZI/OME-ZARR via BioIO
2. Black reference subtraction / pixel offset correction
3. Z-attenuation and photobleaching correction
4. Cellpose 3 denoising

This module provides bridge functions for the new typed API.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from bfs2.io.metadata_extractor import get_zarr_parent_if_resolution_level, is_zarr_directory
from bfs2.preprocessing.black_reference import plan_inner_workers
from bfs2.preprocessing.label_free_temporal import (
    context_metadata,
    outputs_are_current,
    read_brightfield_input,
    temporal_context_paths,
    warn_window_edges,
)
from bfs2.preprocessing.label_free_z_resample import (
    lf_z_resampling_requested,
    params_with_rows_voxel_z_um,
    row_voxel_z_um,
)
from bfs2.utils.channel_naming import parse_channel_index
from bfs2.utils.gpu_scheduler import (
    GPUDeviceScheduler,
    autotune_gpu_slots_per_device,
    bind_gpu_device,
    format_gpu_runtime_summary,
    resolve_gpu_devices,
)
from bfs2.utils.path_utils import win_safe_path

logger = logging.getLogger(__name__)


def _check_preprocess_stop(params: dict[str, Any] | None) -> None:
    """Raise ``StopProcessing`` if the user requested a stop (issue #242).

    The Stop button in the preprocessing UI writes a flag file under
    ``project_root`` via :func:`bfs2.utils.stop_flag.request_stop`. The
    orchestrator stashes that same ``project_root`` in ``params['_project_root']``
    so this poll consults the *identical* flag location on both sides. Mirrors the
    segmentation orchestrator's ``is_stop_requested()`` checkpoint pattern.
    """
    if not params:
        return
    project_root = params.get("_project_root")
    from bfs2.utils.stop_flag import StopProcessing, is_stop_requested

    if is_stop_requested(project_root):
        logger.info("[STOP] Stop requested — aborting preprocessing")
        raise StopProcessing("Preprocessing stopped by user request")


def _commit_atomic_outputs(partials: list[tuple[Path, Path]]) -> None:
    """Atomically move each (partial_path, final_path) pair to its final name.

    Called only after every output in a batch has been written successfully.
    Uses ``Path.replace`` so the rename is atomic on POSIX and Windows and
    overwrites any stale final-named file left by a previous failed run.
    On failure, rolls back any files already committed so no half-paired
    outputs remain at their final paths.
    """
    committed: list[Path] = []
    try:
        for partial_path, final_path in partials:
            os.replace(win_safe_path(partial_path), win_safe_path(final_path))
            committed.append(final_path)
    except Exception:
        for final_path in committed:
            try:
                os.unlink(win_safe_path(final_path))
            except FileNotFoundError:
                pass
            except Exception as rollback_err:  # pragma: no cover - best-effort
                logger.warning(f"Failed to roll back committed LF output {final_path}: {rollback_err}")
        raise


def _cleanup_partial_outputs(partials: list[tuple[Path, Path]]) -> None:
    """Best-effort removal of partial files left behind by a failed batch.

    Silently tolerates files that never made it to disk. Warnings are logged
    if an unlink raises — the caller is already on an exception path, so the
    top-level error is what matters.
    """
    for partial_path, _final_path in partials:
        try:
            os.unlink(win_safe_path(partial_path))
        except FileNotFoundError:
            pass
        except Exception as cleanup_err:  # pragma: no cover - best-effort
            logger.warning(f"Failed to clean up partial LF output {partial_path}: {cleanup_err}")


def _release_label_free_resources(lf_model_pool: Any | None, lf_scheduler: GPUDeviceScheduler | None) -> None:
    """Close label-free predictors and flush CUDA state before downstream stages."""
    import gc

    used_devices: set[int] = set()
    if lf_scheduler is not None:
        try:
            used_devices.update(int(dev) for dev in getattr(lf_scheduler, "devices", []) if dev is not None)
        except Exception:
            pass

    if lf_model_pool is not None:
        try:
            from .label_free_prediction import close_lf_model_pool

            used_devices.update(close_lf_model_pool(lf_model_pool))
        except Exception as e:
            logger.warning(f"Failed to close label-free model pool cleanly: {e}")

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            if used_devices:
                for dev in sorted(used_devices):
                    with bind_gpu_device(dev):
                        torch.cuda.synchronize(dev)
                        torch.cuda.empty_cache()
            else:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception as e:
        logger.warning(f"Failed to fully flush CUDA state after label-free prediction: {e}")

    gc.collect()
    logger.info("Label-free model pool released, CUDA state flushed")


def _lf_empty_pool_error(model_name: str, dev: int | None) -> str:
    """Actionable message for an empty label-free model pool (Issue #237).

    Returned when ``borrow_lf_model`` yields ``None`` because every predictor
    build for ``model_name`` failed (commonly the 'label-free' extra is missing),
    so the caller fails loudly instead of reporting silent success.
    """
    return (
        f"Could not borrow '{model_name}' predictor for device {dev}: "
        f"label-free model pool is empty (every build failed). "
        f"A common cause is the missing 'label-free' extra — install with "
        f'`uv pip install -e ".[label-free]"`.'
    )


def _skipped_enabled_stages(expected: list[str], stages_run: list[str]) -> list[str]:
    """Return enabled stages that never executed (Issue #234).

    The batch path used to report ``success=True`` unconditionally; an enabled
    stage (notably ``label_free_prediction``) could be silently skipped while the
    return still claimed success. Comparing the expected enabled stages against
    the stages that actually ran surfaces that gap honestly.
    """
    ran = set(stages_run)
    return [stage for stage in expected if stage not in ran]


def _batch_success(stages_to_run: list[str], label_free_enabled: bool, stages_run: list[str]) -> tuple[bool, list[str]]:
    """(success, skipped_stages) for the batch path (Issue #234).

    ``success`` is False when any enabled stage (including ``label_free_prediction``
    when label-free is enabled) did not run, so a silently-skipped stage is no
    longer reported as a clean success.
    """
    expected = list(stages_to_run)
    if label_free_enabled:
        expected.append("label_free_prediction")
    skipped = _skipped_enabled_stages(expected, stages_run)
    return (not skipped), skipped


def _lf_selected_scene_names(df: pd.DataFrame, path_col: str) -> set[str]:
    """Scene-dir names (``{stem}_S{scene}``) selected by the filelist rows.

    Empty set means "no scene_index column / no usable rows" — the caller
    falls back to processing every scene dir (Issue #711: label-free in CSV
    batch mode must only process the selected scenes, not all extracted ones).
    """
    from bfs2.utils.path_utils import scene_stem

    selected: set[str] = set()
    if "scene_index" in df.columns:
        for _, row in df.iterrows():
            if bool(pd.notna(row.get("scene_index"))):
                stem = scene_stem(str(row[path_col]))
                selected.add(f"{stem}_S{int(row['scene_index'])}")
    return selected


def _filter_scene_subdirs(raw_input_dir: Path, selected_names: set[str]) -> list[Path]:
    """Scene subdirs to process: the selected ones, or all when none selected."""
    if selected_names:
        return sorted(d for d in raw_input_dir.iterdir() if d.is_dir() and d.name in selected_names)
    return sorted(d for d in raw_input_dir.iterdir() if d.is_dir())


#: Params key a CSV row sets after staging a raw TIFF folder: ``{"path": <the folder>, <its layout keys>}``.
#: The row's later stages read the staged copy, which holds only the tp_range window, so they ask
#: this source how many timepoints a scene has.
STAGED_SOURCE_KEY = "_staged_source"


def _lf_source_timepoints(source: str | Path | None, params: dict[str, Any]) -> Callable[[Path], int | None] | None:
    """``temporal_context_paths(source_timepoints=...)`` for scene folders (``..._S<n>``) staged from ``source``.

    A staged copy made by a CSV row (``STAGED_SOURCE_KEY``) is counted from the folder it was staged from.
    """
    staged = (params or {}).get(STAGED_SOURCE_KEY)
    if staged:
        source, params = staged["path"], {**params, **staged}
    if source is None:
        return None
    from .raw_extraction import source_timepoint_count

    def count(folder: Path) -> int | None:
        m = re.search(r"_S(\d+)$", folder.name)
        return source_timepoint_count(source, params, int(m.group(1)) if m else None)

    return count


def row_tp_range(row: Mapping[str, Any]) -> str | None:
    """``tp_range`` from a file-list row's ``tp_start`` and ``tp_end``, 1-based; ``None`` unless both are set.

    It replaces the project's ``tp_range`` for that row's run. A 0-based start is converted with a
    warning (``0``-``4`` becomes ``1-5``).
    """
    tp_start, tp_end = row.get("tp_start", ""), row.get("tp_end", "")
    if any(pd.isna(v) or not str(v).strip() for v in (tp_start, tp_end)):
        return None
    start, end = int(tp_start), int(tp_end)
    if start == 0:
        logger.warning(
            f"tp_start=0 detected - converting to 1-based indexing (tp_start=1, tp_end={end + 1}). "
            f"Timepoints should be 1-based (1 = first timepoint)."
        )
        start, end = 1, end + 1
    return f"{start}-{end}"


def _build_preprocess_stage_list(
    *,
    save_raw: bool,
    black_reference: bool,
    z_attenuation: bool,
    denoise: bool,
    align: bool,
) -> list[str]:
    """Ordered preprocessing stages for the stage-by-stage multi-scene path.

    ``align`` (post-denoise bead channel alignment) runs LAST so it warps the
    denoised FL TIFFs that both segmentation and features later read.
    """
    stages: list[str] = []
    if save_raw:
        stages.append("save_raw")
    stages.append("black_reference" if black_reference else "extraction")
    if z_attenuation:
        stages.append("z_attenuation")
    if denoise:
        stages.append("denoise")
    if align:
        stages.append("align")
    return stages


def _channel_name_to_index_map(params: dict) -> dict[str, int]:
    """Lower-cased channel-name -> ``_C{idx}_`` TIFF index, from the ``ch{i}_name`` params rows.

    Mirrors ``scripts/align_channels.read_roles_and_names`` so the post-denoise ``align`` stage
    resolves each moving channel in ``configs/channel_alignment.json`` to its TIFF index.
    """
    out: dict[str, int] = {}
    for key, val in params.items():
        m = re.fullmatch(r"ch(\d+)_name", str(key))
        if m and str(val).strip():
            out[str(val).strip().lower()] = int(m.group(1))
    return out


def is_raw_format(path: Path | str) -> bool:
    """True when ``path`` is read through a BioIO reader rather than as a TIFF folder.

    Delegates the extension question to :mod:`bfs2.io.formats`, the single source
    of truth. The hardcoded ``[".nd2", ".czi", ".zarr"]`` this replaces recognised
    3 of the 45 extensions BFS2 advertises, and the preprocessing dispatcher falls
    through to the TIFF-folder branch on a False:

    * ``.sldy`` is a DIRECTORY bundle, so ``input_path.is_dir()`` matched and a
      Slidebook dataset was scanned as though it were a folder of TIFFs.
    * ``.lif`` / ``.dv`` / ``.ims`` matched neither branch and raised ValueError,
      so two shipped readers could not preprocess at all.

    Every reader-backed input therefore reaches the same mature single-file path,
    and adding a reader does not silently create a second-class route.

    TIFFs are deliberately excluded: a folder of TIFFs (or a single TIFF) is a
    distinct input SHAPE with its own staging path, not a reader format. The
    ``.ome.tif`` family ends in ``.tif``, so it is excluded by suffix family
    rather than by set difference.
    """
    from ..io.formats import is_directory_format, is_supported_image_path

    path_str = str(path)

    # URLs are always raw format (OME-ZARR)
    if path_str.lower().startswith(("http://", "https://", "s3://", "gs://")):
        return True

    # Check for zarr directory (handles paths like .zarr/0 where suffix is not .zarr)
    if is_zarr_directory(path_str):
        return True

    # Directory-shaped reader formats (.zarr, .ome.zarr, .sldy) are reader inputs,
    # NOT TIFF folders — this test must precede any is_dir() routing.
    if is_directory_format(path_str):
        return True

    if not is_supported_image_path(path_str):
        return False
    return not path_str.lower().endswith((".ome.tif", ".ome.tiff", ".tif", ".tiff"))


def is_csv_file(path: Path | str) -> bool:
    """Check if path is a CSV file."""
    return str(path).lower().endswith(".csv")


def _is_tiff_file(path: Path | str) -> bool:
    """Check if path is an individual OME-TIFF/TIFF file (Issue #8)."""
    return str(path).lower().endswith((".tif", ".tiff"))


def _denoise_scene_complete(
    input_dir: Path,
    output_dir: Path,
    params: dict[str, Any],
) -> bool:
    """Check if ALL expected denoise output files exist for a scene.

    Counts input TIFF files per channel and verifies the output directory
    has a matching file for every one. Returns False if any are missing
    so the pipeline re-runs and processes only the missing timepoints.
    """
    if not output_dir.exists():
        return False

    # Count input files per channel from the input directory
    input_tifs = list(input_dir.glob("*.tif")) + list(input_dir.glob("*.tiff"))
    if not input_tifs:
        # Non-TIFF input (e.g. CZI/ND2) — can't do per-file check,
        # fall back to checking via timepoint range from params
        from .denoise import check_denoise_output_exists, parse_timepoint_range

        tp_range_str = str(params.get("tp_range", "")) if params else ""
        tp_range = parse_timepoint_range(tp_range_str)
        channels_str = str(params.get("denoise_channels", "all")) if params else "all"
        if tp_range:
            return check_denoise_output_exists(output_dir, channels_str, tp_range)
        # No input TIFFs and no tp_range — can't verify completeness
        return bool(any(output_dir.glob("*.tif")))

    # For TIFF directory input, check each input file has a corresponding output
    output_files = {f.name for f in output_dir.glob("*.tif")}
    for tif in input_tifs:
        if tif.name not in output_files:
            return False
    return True


#: Bounds how many rows may hold a GPU denoise subprocess group at once.
#: The multi-file path fans out across FILES, and each row's denoise claims every
#: visible GPU (``gpu_device=None`` -> ``denoise_cp3_parallel`` over all devices),
#: so N concurrent rows put N * workers CP3 models on the same cards. Sized to the
#: GPU count: denoise is the GPU-bound majority of preprocessing, so more
#: concurrent groups than devices buys nothing and risks the OOM that cost 13 of
#: 25 files when segmentation was fanned out the same way.
#: The stage-by-stage branch is unaffected — it schedules through
#: GPUDeviceScheduler and does not call this function.
_DENOISE_GPU_GATE: threading.Semaphore | None = None
_DENOISE_GPU_GATE_SIZE = 0
_DENOISE_GPU_GATE_LOCK = threading.Lock()


def _denoise_gpu_gate(params: dict[str, Any]) -> Any:
    """Serialise GPU denoise groups down to the number of devices."""
    if not _param_bool(params, "denoise_use_gpu", True):
        return contextlib.nullcontext()

    devices = resolve_gpu_devices(params.get("gpu_devices", params.get("gpu_device", "0")), fallback=0, use_gpu=True)
    capacity = max(1, len(devices))

    global _DENOISE_GPU_GATE, _DENOISE_GPU_GATE_SIZE
    with _DENOISE_GPU_GATE_LOCK:
        if _DENOISE_GPU_GATE is None:
            _DENOISE_GPU_GATE = threading.Semaphore(capacity)
            _DENOISE_GPU_GATE_SIZE = capacity
        elif capacity > _DENOISE_GPU_GATE_SIZE:
            # Grow in place, never replace: a thread holding a permit releases it
            # back to the object it acquired, so swapping in a new semaphore
            # would leak that permit and let the two gates exceed the device
            # count between them. Shrinking is skipped for the same reason —
            # the live permits cannot be recalled.
            for _ in range(capacity - _DENOISE_GPU_GATE_SIZE):
                _DENOISE_GPU_GATE.release()
            _DENOISE_GPU_GATE_SIZE = capacity
        return _DENOISE_GPU_GATE


def _run_checked_denoise(
    *,
    raw_path: Path | str,
    output_dir: Path,
    params: dict[str, Any],
    cp3_python: str | None,
    cp3_env_name: str,
    denoise_cp3_fn,
    debug_mode: bool = False,
    gpu_device: int | str | None = None,
) -> Path:
    """Run CP3 denoising and fail if the subprocess did not produce outputs."""
    with _denoise_gpu_gate(params):
        exit_code, denoised_dir = denoise_cp3_fn(
            raw_path=str(raw_path),
            output_dir=output_dir,
            params=params,
            scene_idx=None,
            cp3_python=cp3_python if cp3_python else None,
            cp3_env_name=cp3_env_name,
            debug_mode=debug_mode,
            gpu_device=gpu_device,
        )
    denoised_dir = Path(denoised_dir)
    has_outputs = any(denoised_dir.rglob("*.tif"))
    if exit_code != 0:
        if has_outputs:
            logger.warning(
                f"Denoising partially failed for {Path(raw_path).name} "
                f"(exit_code={exit_code}, output_dir={denoised_dir}) — some outputs were produced"
            )
        else:
            raise RuntimeError(
                f"Denoising failed for {Path(raw_path).name} (exit_code={exit_code}, output_dir={denoised_dir})"
            )
    elif not has_outputs:
        raise RuntimeError(
            f"Denoising reported success for {Path(raw_path).name} but produced no TIFF outputs in {denoised_dir}"
        )
    return denoised_dir


def _offset_crop_region(params: dict[str, Any] | None) -> dict[str, int] | None:
    """The crop region for the fixed-offset path, or ``None`` when none is configured.

    Tests PRESENCE, not truthiness. ``0`` is a legal bound -- the natural value for a crop
    that starts at the top or left edge -- and filtering on truthiness silently dropped it,
    leaving a PARTIAL region behind. That was harmless only by coincidence:
    :func:`_crop_stack_to_region` defaults the mins to 0 as well, so a discarded
    ``crop_y_min=0`` produced the same pixels. It stops being harmless the moment those
    defaults change, a consumer needs all four keys, or the params are normalised to ints
    upstream (a CSV string ``"0"`` is truthy and survives; an ``int`` 0 does not).

    A partial region is still returned ON PURPOSE: cropping Y and leaving X full is a
    supported configuration, and the consumer fills the missing bounds from the array
    extent. Requiring all four keys would break it.

    Blank cells and pandas ``NaN`` -- a missing file-list column -- both count as unset.
    """
    if not params:
        return None
    supplied: dict[str, int] = {}
    for key in ("crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"):
        value = params.get(key)
        if value is None or str(value).strip().lower() in ("", "nan"):
            continue
        supplied[key] = int(float(value))
    return supplied or None


def _get_scene_crop_region(
    scene_idx: int,
    params: dict[str, Any],
    file_path: str | Path,
    log: logging.Logger,
    output_dir: Path | None = None,
) -> dict[str, int] | None:
    """Return the crop_region dict for *one* scene, suitable for BR cropping.

    Tries per-scene crop coordinates from the file list CSV first (each scene
    occupies a different sensor region, so BR must be cropped to match).
    Falls back to the per-file coords in *params*, then to the auto-detected crop
    recorded in ``<project>/configs/detected_crops.csv``.

    The recorded-crop fallback closes a batch-mode gap: headless auto-crop leaves
    ``crop_*`` blank in the file list and only injects the computed coords into the
    in-memory ``params`` during extraction. On a re-run (extraction skipped because
    the cropped TIFFs already exist) that injection never happens, so ``params`` is
    empty even though the raw on disk was cropped. ``_record_detected_crop`` persists
    those exact coords on the first run, so reading them back keeps the BR cropped to
    the same region as the raw — the same coords the GUI path threads via the file list.
    """
    crop_keys = ["crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]

    # --- Try per-scene coords from the file list CSV ---
    file_list_csv = params.get("file_list_csv", "")
    if file_list_csv and Path(file_list_csv).exists():
        try:
            csv_path = Path(file_list_csv)
            log.info(f"Reading crop coords from file list: {csv_path.name} ({csv_path})")
            df = pd.read_csv(file_list_csv)
            file_path_str = str(file_path)
            file_rows = df[df["path"].astype(str) == file_path_str]

            if len(file_rows) > 0 and "crop_y_min" in file_rows.columns:
                for _, row in file_rows.iterrows():
                    _sv = row.get("scene_index", row.get("scene", 0))
                    row_scene = int(_sv) if pd.notna(_sv) else 0
                    if row_scene != scene_idx:
                        continue
                    y_min = row.get("crop_y_min")
                    y_max = row.get("crop_y_max")
                    x_min = row.get("crop_x_min")
                    x_max = row.get("crop_x_max")
                    if all(
                        v is not None and not (isinstance(v, float) and pd.isna(v))
                        for v in [y_min, y_max, x_min, x_max]
                    ):
                        region = {
                            "crop_y_min": int(y_min),
                            "crop_y_max": int(y_max),
                            "crop_x_min": int(x_min),
                            "crop_x_max": int(x_max),
                        }
                        log.info(
                            f"Scene S{scene_idx} BR crop region from {csv_path.name}: "
                            f"Y[{region['crop_y_min']}:{region['crop_y_max']}], "
                            f"X[{region['crop_x_min']}:{region['crop_x_max']}]"
                        )
                        return region
                log.warning(
                    f"Scene S{scene_idx}: no matching crop coords in {csv_path.name} "
                    f"(file_path={file_path_str}, {len(file_rows)} rows matched file, "
                    f"scene_index column values: {file_rows.get('scene_index', file_rows.get('scene', 'missing')).tolist()})"
                )
            elif len(file_rows) == 0:
                log.warning(f"Scene S{scene_idx}: no rows in {csv_path.name} matched path={file_path_str}")
            else:
                log.warning(f"Scene S{scene_idx}: {csv_path.name} has no crop_y_min column")
        except Exception as exc:
            log.warning(f"Failed to read per-scene crop coords from {file_list_csv}: {exc}")

    # --- Fallback: per-scene coords already in params (set from CSV row) ---
    # Skip None AND empty strings (0 is still a valid coordinate). A params CSV
    # with blank crop_* entries (headless auto-crop) yields "" here, and int("")
    # would raise ValueError.
    def _has_coord(v: Any) -> bool:
        return v is not None and str(v).strip() != ""

    if any(_has_coord(params.get(k)) for k in crop_keys):
        region = {}
        for k in crop_keys:
            v = params.get(k)
            if _has_coord(v):
                region[k] = int(v)
        if region:
            log.info(
                f"Scene S{scene_idx} BR crop region from params: "
                f"Y[{region.get('crop_y_min', '?')}:{region.get('crop_y_max', '?')}], "
                f"X[{region.get('crop_x_min', '?')}:{region.get('crop_x_max', '?')}]"
            )
            return region

    # --- Fallback: auto-detected crop persisted to detected_crops.csv ---
    # Batch re-runs skip extraction (cropped TIFFs already exist), so the coords
    # were never re-injected into params. Recover them from the durable record so
    # the BR is cropped to the exact same box the raw was.
    if output_dir is not None:
        d = Path(output_dir)
        project = d.parent if d.name == "preprocessed" else d
        detected_path = project / "configs" / "detected_crops.csv"
        if detected_path.exists():
            try:
                from bfs2.utils.path_utils import scene_stem

                # The TIFF route records the staged scene stem (``x.ome`` for x.ome.tif, a
                # folder's name); older records stripped ``.ome``. Accept either.
                stems = {Path(str(file_path)).stem.replace(".ome", ""), scene_stem(str(file_path))}
                if Path(str(file_path)).is_dir():
                    stems.add(Path(str(file_path)).name)
                ddf = pd.read_csv(detected_path)
                rows = ddf[ddf["file_stem"].astype(str).isin(stems)]
                if len(rows) > 0 and all(k in rows.columns for k in crop_keys):
                    row = rows.iloc[-1]  # appended per run: the last match is the newest record
                    if all(pd.notna(row.get(k)) for k in crop_keys):
                        region = {k: int(row[k]) for k in crop_keys}
                        log.info(
                            f"Scene S{scene_idx} BR crop region from {detected_path.name}: "
                            f"Y[{region['crop_y_min']}:{region['crop_y_max']}], "
                            f"X[{region['crop_x_min']}:{region['crop_x_max']}]"
                        )
                        return region
            except Exception as exc:
                log.warning(f"Failed to read crop coords from {detected_path}: {exc}")

    return None


def _record_detected_crop(output_dir: Path, file_stem: str, params: dict[str, Any]) -> None:
    """Append the auto-detected crop for one position to ``<project>/configs/detected_crops.csv``.

    Provenance record of the FL-processing settings: the input file list leaves
    ``crop_*`` blank (batch auto-computes), so this captures the box ACTUALLY used
    per position (one row per file_stem). Appends a fresh row each run (readers take
    the LAST row per file_stem), so a re-run with a changed crop algorithm updates the
    record instead of leaving a stale first-run value. Appending (not rewriting) keeps
    it race-free across the parallel scene workers that call this.

    ``output_dir`` is the preprocessing output dir (``<project>/preprocessed``); the
    record belongs at the project root so ``bfs train_labelfree`` finds it next to
    ``configs/processing_parameters.csv``.
    """
    keys = ("crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max")
    coords = {k: params.get(k) for k in keys}
    if not all(v not in (None, "") for v in coords.values()):
        return  # crop not computed (disabled or failed) — nothing to record
    import csv as _csv

    d = Path(output_dir)
    project = d.parent if d.name == "preprocessed" else d
    cfg = project / "configs"
    cfg.mkdir(parents=True, exist_ok=True)
    path = cfg / "detected_crops.csv"
    write_header = not path.exists()
    try:
        with open(path, "a", newline="") as fh:
            w = _csv.writer(fh)
            if write_header:
                w.writerow(["file_stem", *keys])
            w.writerow([file_stem, *(int(coords[k]) for k in keys)])
    except OSError as exc:  # provenance record is best-effort
        logger.warning(f"Could not write detected-crop record to {path}: {exc}")


#: Preprocessing output folder BASE names whose scene TIFFs must end up with the same dims as the
#: bead-aligned denoise output. The align stage crops each ``f"{base}{crop_suffix}"`` folder to the
#: same valid FOV, so matching on these (rather than on a literal ``_Crop`` suffix) keeps the
#: propagation working when ``crop_enabled=False`` and nothing carries that suffix.
ALIGN_SIBLING_BASES = (
    "Raw",
    "FixedOffsetCorrected",
    "BROffsetCorrected",
    "AttenuationCorrected",
    "Raw_AttenuationCorrected",
    "FixedOffsetCorrected_AttenuationCorrected",
    "BROffsetCorrected_AttenuationCorrected",
    "LabelFree",
)


def _align_sibling_dirs(output_dir: Path, denoise_dir: Path, params: dict[str, Any]) -> list[Path]:
    """Preprocessing output dirs (other than ``denoise_dir``) to crop to the bead-aligned FOV.

    Selects ``f"{base}{suffix}"`` for every base in :data:`ALIGN_SIBLING_BASES`, where ``suffix`` is
    the crop suffix this run is using (:func:`~bfs2.preprocessing.crop.get_crop_suffix`). Matching
    the suffix in use — instead of a hard-coded ``_Crop`` — is what keeps ``Raw`` /
    ``BROffsetCorrected`` / ``LabelFree`` in sync when cropping is disabled.
    """
    from .crop import get_crop_suffix

    suffix = get_crop_suffix(params)
    wanted = {f"{base}{suffix}" for base in ALIGN_SIBLING_BASES}
    if not Path(output_dir).is_dir():
        return []
    return [d for d in sorted(Path(output_dir).iterdir()) if d.is_dir() and d.name in wanted and d != denoise_dir]


def scene_crop_origins(
    params: dict[str, Any],
    output_dir: Path,
    scene_names: list[str],
    file_stem: str | None = None,
) -> dict[str, tuple[int, int, int]]:
    """``{scene folder name: (crop_z_min, crop_y_min, crop_x_min)}`` for the given scenes.

    A bead-alignment affine is fit in full-FOV coordinates, so applying it to a per-scene
    3D-bbox-cropped stack needs that scene's crop origin (see
    :func:`~bfs2.preprocessing.channel_alignment.rebase_affine_to_crop`). Resolution mirrors
    :func:`_get_scene_crop_region`'s precedence:

    1. the file list CSV, matched exactly by ``f"{scene_stem(path)}_S{scene_index}"``;
    2. the durable ``configs/detected_crops.csv`` record, matched by file-stem prefix (a batch
       re-run skips extraction, so the auto-detected coords were never re-injected into params);
    3. the per-row ``crop_*_min`` values already in ``params``, for scenes of ``file_stem``.

    ``crop_z_min`` is OPTIONAL and defaults to 0, mirroring the extractor: an XY-only crop
    (``crop_xy_only``) leaves Z blank and ``extract_scenes_to_tiff`` uses ``z_start=0``, so
    requiring Z here would turn a supported filelist shape into a hard alignment failure. Y and X
    are required — without them the row describes no crop at all.

    Returns only the scenes it could resolve — an uncropped project yields ``{}`` and needs no
    rebasing.
    """
    from bfs2.utils.path_utils import scene_stem

    required = ("crop_y_min", "crop_x_min")

    def _origin(row: Any) -> tuple[int, int, int] | None:
        """(z0, y0, x0) from a row, or None when the required Y/X coords are absent."""
        if not all(k in row and pd.notna(row.get(k)) and str(row.get(k)).strip() != "" for k in required):
            return None
        z = row.get("crop_z_min")
        z0 = 0 if z is None or pd.isna(z) or str(z).strip() == "" else int(z)
        return (z0, int(row["crop_y_min"]), int(row["crop_x_min"]))

    origins: dict[str, tuple[int, int, int]] = {}
    remaining = set(scene_names)

    file_list_csv = params.get("file_list_csv", "")
    if remaining and file_list_csv and Path(str(file_list_csv)).exists():
        try:
            df = pd.read_csv(file_list_csv)
            if "path" in df.columns:
                for _, row in df.iterrows():
                    origin = _origin(row)
                    if origin is None:
                        continue
                    scene_val = row.get("scene_index", row.get("scene", 0))
                    s_idx = int(scene_val) if pd.notna(scene_val) else 0
                    name = f"{scene_stem(str(row['path']))}_S{s_idx}"
                    if name in remaining:
                        origins[name] = origin
                        remaining.discard(name)
        except Exception as exc:  # noqa: BLE001 — fall through to the other sources
            logger.warning(f"Failed to read per-scene crop origins from {file_list_csv}: {exc}")

    if remaining:
        d = Path(output_dir)
        project = d.parent if d.name == "preprocessed" else d
        detected_path = project / "configs" / "detected_crops.csv"
        if detected_path.exists():
            try:
                ddf = pd.read_csv(detected_path)
                if "file_stem" in ddf.columns:
                    # Later rows win: _record_detected_crop appends a fresh row each run.
                    for _, row in ddf.iterrows():
                        origin = _origin(row)
                        if origin is None:
                            continue
                        prefix = f"{row['file_stem']}_S"
                        for name in [n for n in remaining if n.startswith(prefix)]:
                            origins[name] = origin
                    remaining -= set(origins)
            except Exception as exc:  # noqa: BLE001 — best-effort provenance record
                logger.warning(f"Failed to read crop origins from {detected_path}: {exc}")

    if remaining and file_stem:
        origin = _origin(params)
        if origin is not None:
            for name in [n for n in remaining if n.startswith(f"{file_stem}_S")]:
                origins[name] = origin

    return origins


def _custom_denoise_path(params: dict[str, Any] | None) -> str:
    """The directory ``denoise_input_source="custom"`` points at, under either accepted key."""
    p = params or {}
    return str(p.get("denoise_input_path", "") or p.get("denoise_custom_input_path", "") or "")


def _base_from_source(source: str | None, default: str, custom_path: str = "") -> str:
    """Map an input_source selection to the equivalent correction-chain base name.

    ``custom_path`` is required for ``source == "custom"``: the denoise stage names its output from
    the custom directory's own name (sniffed through the identical ladder below), so resolving
    "custom" through ``INPUT_SOURCE_TO_FOLDER`` — which has no such key — would silently fall back
    to the toggle-derived default and point the align stage at a folder denoise never wrote.
    """
    from bfs2.utils.folder_naming import INPUT_SOURCE_TO_FOLDER

    if not source or source == "auto":
        return default
    if source == "custom":
        folder = Path(str(custom_path)).name.lower() if custom_path else ""
    else:
        folder = INPUT_SOURCE_TO_FOLDER.get(source, "").lower()
    if "fixedoffsetcorrected_attenuationcorrected" in folder:
        return "FixedOffsetCorrected_AttenuationCorrected"
    if "broffsetcorrected_attenuationcorrected" in folder or "brcorrected_attenuationcorrected" in folder:
        return "BROffsetCorrected_AttenuationCorrected"
    if "raw_attenuationcorrected" in folder:
        return "Raw_AttenuationCorrected"
    if "fixedoffsetcorrected" in folder:
        return "FixedOffsetCorrected"
    if "broffsetcorrected" in folder or "brcorrected" in folder:
        return "BROffsetCorrected"
    if folder == "raw":
        return "Raw"
    return default


def _run_align_stage(
    output_dir: Path,
    file_params: dict[str, Any],
    *,
    z_attenuation: bool,
    black_reference: bool,
    black_reference_mode: str,
    file_stem: str | None = None,
) -> dict[str, Any] | None:
    """Warp the denoised FL TIFFs onto the reference and crop every output to the aligned dims.

    Shared by all three preprocessing entry paths (the stage-by-stage batch dispatch, the
    sequential per-file path, and the TIFF-directory path) so alignment is not silently skipped on
    two of them. We persist to the denoise dir (NOT a transient seg-time warp) so BOTH segmentation
    and feature extraction read the co-registered stacks off disk.

    Returns the apply summary, or ``None`` when there is nothing to do (no transforms file).
    """
    from bfs2.preprocessing.channel_alignment import apply_channel_alignment_to_denoise_dir

    from .crop import get_output_folder_name_with_crop

    # The transforms JSON is looked up relative to output_dir.parent, so a relative output_dir
    # would resolve it against the CWD and silently "skip alignment". The stage dispatch already
    # rejects a relative output_dir; the sequential path doesn't, so anchor it here.
    output_dir = Path(output_dir).resolve()

    # Resolve the denoise OUTPUT folder (same naming the denoise stage produces).
    if z_attenuation:
        if black_reference and black_reference_mode == "offset":
            align_input_base = "FixedOffsetCorrected_AttenuationCorrected"
        elif black_reference and black_reference_mode == "image":
            align_input_base = "BROffsetCorrected_AttenuationCorrected"
        else:
            align_input_base = "Raw_AttenuationCorrected"
    else:
        if black_reference and black_reference_mode == "offset":
            align_input_base = "FixedOffsetCorrected"
        elif black_reference and black_reference_mode == "image":
            align_input_base = "BROffsetCorrected"
        else:
            align_input_base = "Raw"
    # The denoise stage honours an explicit denoise_input_source override when naming its output, so
    # deriving from the toggles alone points at a folder it never wrote (and denoise_input_source
    # defaults to "raw", not "auto" — this diverges on the shipped config, not just an exotic one).
    align_input_base = _base_from_source(
        file_params.get("denoise_input_source", "auto"),
        align_input_base,
        custom_path=_custom_denoise_path(file_params),
    )
    dn_folder = get_output_folder_name_with_crop(f"{align_input_base}_Denoised", file_params)
    dn_output = output_dir / dn_folder

    # Per-barcode transforms JSON (canonical configs/channel_alignment.json). A relative path is
    # resolved against the project root (output_dir == <project_root>/preprocessed). A blank CSV
    # value would make Path("") == Path("."), which resolves to the project root — a directory that
    # exists, so it would sail past the check below and blow up on read_text(); treat it as unset.
    configured_path = str(file_params.get("align_transform_path", "") or "").strip()
    transform_path = Path(configured_path or "configs/channel_alignment.json")
    if not transform_path.is_absolute():
        transform_path = output_dir.parent / transform_path
    if not transform_path.is_file():
        logger.warning(f"[align] Transform file not found: {transform_path}; skipping alignment")
        return None
    transforms = json.loads(transform_path.read_text())

    # Only now that alignment is actually configured is a missing denoise dir an error rather than a
    # project that simply doesn't align.
    if not dn_output.is_dir():
        raise ValueError(
            f"[align] Denoise output not found: {dn_output}. Alignment reads the denoised TIFFs, so "
            f"denoise must have run with these settings (denoise_input_source="
            f"{file_params.get('denoise_input_source', 'auto')!r}, z_attenuation={z_attenuation}, "
            f"black_reference={black_reference}/{black_reference_mode!r})."
        )

    # channel-name -> _C{idx}_ TIFF index, from the ch{i}_name params rows. Every channel in the
    # JSON is warped onto the reference camera's frame, so all channels are co-registered for
    # downstream segmentation/features; the reference-camera channels are left untouched (they are
    # co-registered by construction, and one of them is the fit's fixed target).
    name_to_idx = _channel_name_to_index_map(file_params)
    # `or 1` because .get() returns its default only when the key is ABSENT — a hand-edited CSV row
    # left blank yields "", and int("") raises.
    interp_order = int(file_params.get("align_interp_order", 1) or 1)
    edge_crop = str(file_params.get("align_edge_crop", "True")).lower() in ("true", "1", "yes")

    # Propagate the bead-aligned edge-crop to the other preprocessing outputs (Raw,
    # BROffsetCorrected, AttenuationCorrected, LabelFree, ...) so every one shares the same dims.
    crop_siblings = str(file_params.get("align_crop_siblings", "True")).lower() in ("true", "1", "yes")
    sibling_crop_dirs = _align_sibling_dirs(output_dir, dn_output, file_params) if crop_siblings and edge_crop else []

    # An affine is fit in full-FOV coords, so each per-scene cropped stack needs its crop origin to
    # rebase the matrix into crop-local coordinates.
    scene_names = [p.name for p in dn_output.iterdir() if p.is_dir()] if dn_output.is_dir() else []
    scene_origins = scene_crop_origins(file_params, output_dir, scene_names, file_stem=file_stem)

    # Reference-camera channels for a LEGACY transforms JSON with no per-entry "reference" field;
    # a current file is self-describing and needs none of this.
    from bfs2.preprocessing.channel_alignment import parse_channel_list

    reference_channels = parse_channel_list(file_params.get("align_ref_camera_channels", "")) + parse_channel_list(
        file_params.get("align_ref_channel", "")
    )

    summary = apply_channel_alignment_to_denoise_dir(
        dn_output,
        transforms,
        name_to_idx,
        interp_order=interp_order,
        edge_crop=edge_crop,
        also_crop_dirs=sibling_crop_dirs,
        scene_origins=scene_origins,
        reference_channels=reference_channels,
    )
    logger.info(f"[align] Channel alignment applied to {dn_output}: {summary}")
    if summary.get("tifs_skipped_shape"):
        logger.warning(
            f"[align] {summary['tifs_skipped_shape']} TIFF(s) were left uncropped because their "
            f"shape did not match the aligned reference — those files keep different dims."
        )
    return summary


def _parse_channel_filter(params: dict[str, Any]) -> set[int] | None:
    """The `channels_to_process` param as a set of channel indices, ``None`` for all (see parse_channel_filter)."""
    from bfs2.config.params_io import parse_channel_filter

    return parse_channel_filter(params.get("channels_to_process", "all"))


def _parse_tp_count(params: dict[str, Any]) -> int:
    """Parse tp_range / timepoint_range into the expected timepoint count.

    Returns 1 for any input that can't be cleanly parsed, which matches the
    extraction default of processing a single timepoint.
    """
    tp_range = params.get("tp_range") or params.get("timepoint_range")
    if not tp_range:
        return 1
    # A list/tuple reaches here because timepoint_range accepts PreprocessRequest.
    # timepoints. str([1, 2, 3]) partitions to "[1, 2, 3]" and falls through to 1,
    # which would make the completeness check look for T0001 alone.
    if isinstance(tp_range, (list, tuple)):
        return len(tp_range) or 1
    try:
        s, _, e = str(tp_range).partition("-")
        start = int(s)
        end = int(e) if e else start
        return max(1, end - start + 1)
    except (ValueError, TypeError):
        return 1


def _params_for_staged_input(params: dict[str, Any], window: tuple[int, int] | None) -> dict[str, Any]:
    """Params for a stage that reads the staged copy, after staging/extraction applied ``tp_range``.

    ``window`` is ``staged_timepoint_window`` of the source: the staged files' own ``T``
    numbers. The returned copy carries it as ``tp_range`` plus ``TP_RANGE_STAGED_KEY`` so
    the stage selects exactly those files instead of counting the window 1..N a second
    time over a folder that already holds only the window. Unchanged when no window is
    set or the params already describe the staged copy.
    """
    from .denoise import TP_RANGE_STAGED_KEY

    if window is None or params.get(TP_RANGE_STAGED_KEY):
        return params
    return {**params, "tp_range": f"{window[0]}-{window[1]}", TP_RANGE_STAGED_KEY: True}


def _scene_preprocessing_complete(
    scene_dir: Path,
    channels: set[int] | None,
    tp_count: int = 1,
) -> tuple[bool, str]:
    """Return whether ``scene_dir`` has the expected TIFFs on disk, each a finished stack.

    When ``channels`` is None we fall back to the legacy "any *.tif" behaviour.
    Otherwise we verify that every (channel, timepoint) pair exists, which
    prevents false positives when a prior run only wrote a subset of channels.
    Either way every TIFF counted must pass
    :func:`~bfs2.utils.tiff_writer.incomplete_tiff_reason`: a write that died
    leaves a file that exists and opens, and skipping the stage over it would pass
    the partial stack downstream.
    """
    from bfs2.utils.tiff_writer import first_incomplete_tiff

    if not scene_dir.exists():
        return False, f"scene dir does not exist: {scene_dir}"
    tifs = sorted(scene_dir.glob("*.tif"))
    if not tifs:
        return False, f"scene dir has no *.tif files: {scene_dir}"
    if channels is None:
        bad = first_incomplete_tiff(tifs)
        if bad is not None:
            return False, f"{bad[0].name} {bad[1]}"
        return True, f"scene dir has {len(tifs)} *.tif file(s)"

    missing: list[str] = []
    present: list[Path] = []
    for ch in sorted(channels):
        for tp in range(1, tp_count + 1):
            matches = list(scene_dir.glob(f"*_S*_C{ch}_T{tp:04d}.tif"))
            present.extend(matches)
            if not matches:
                missing.append(f"C{ch}_T{tp:04d}")
                if len(missing) >= 3:
                    break
        if len(missing) >= 3:
            break
    if missing:
        return False, f"scene dir missing expected channel TIFFs ({', '.join(missing)}): {scene_dir}"
    bad = first_incomplete_tiff(present)
    if bad is not None:
        return False, f"{bad[0].name} {bad[1]}"
    return True, f"all expected channels present ({len(channels)} ch x {tp_count} tp)"


def _scene_output_present_and_complete(scene_out: Path) -> bool:
    """A scene output folder holding TIFFs, every one of them a finished stack."""
    from bfs2.utils.tiff_writer import first_incomplete_tiff

    tifs = sorted(scene_out.glob("*.tif")) if scene_out.exists() else []
    return bool(tifs) and first_incomplete_tiff(tifs) is None


def _evaluate_scene_skip(
    stage_label: str,
    output_dir: Path,
    file_stem: str,
    scenes: str | None,
    params: dict[str, Any],
    log: logging.Logger,
    expected_scene_indices: list[int] | None = None,
) -> bool:
    """Decide whether a stage can skip because its outputs already exist.

    When ``expected_scene_indices`` is supplied, every one of those indices must
    have a complete scene folder — protecting against false-skip when a prior
    partial run only produced a subset of the source scenes. Callers that cannot
    resolve the concrete scene list may omit it, in which case the helper falls
    back to enumerating existing ``*_S*`` folders for the ``"all"`` case.

    Logs the decision (with the absolute paths examined) at INFO level so
    users can diagnose skip-if-exists failures without enabling debug logging.
    """
    channels = _parse_channel_filter(params)
    tp_count = _parse_tp_count(params)
    abs_output = output_dir if output_dir.is_absolute() else output_dir.resolve()

    if expected_scene_indices is not None:
        if not expected_scene_indices:
            log.info(f"[{stage_label}] Skip check aborted for {file_stem}: expected_scene_indices is empty")
            return False
        if not output_dir.exists():
            log.info(
                f"[{stage_label}] Skip-if-exists NOT triggered for {file_stem}: output dir does not exist: {abs_output}"
            )
            return False
        for s_idx in expected_scene_indices:
            scene_dir = output_dir / f"{file_stem}_S{s_idx}"
            complete, reason = _scene_preprocessing_complete(scene_dir, channels, tp_count)
            if not complete:
                log.info(
                    f"[{stage_label}] Skip-if-exists NOT triggered for {file_stem} S{s_idx}: {reason} "
                    f"(checked under {abs_output})"
                )
                return False
        log.info(
            f"[{stage_label}] Skip-if-exists triggered for {file_stem}: "
            f"{len(expected_scene_indices)} expected scene folder(s) complete under {abs_output}"
        )
        return True

    if scenes and str(scenes).lower() != "all":
        try:
            scene_indices = [int(s.strip()) for s in str(scenes).split(",") if s.strip()]
        except (ValueError, AttributeError):
            log.info(f"[{stage_label}] Skip check aborted: cannot parse scenes={scenes!r}")
            return False
        for s_idx in scene_indices:
            scene_dir = output_dir / f"{file_stem}_S{s_idx}"
            complete, reason = _scene_preprocessing_complete(scene_dir, channels, tp_count)
            if not complete:
                log.info(
                    f"[{stage_label}] Skip-if-exists NOT triggered for {file_stem} S{s_idx}: {reason} "
                    f"(checked under {abs_output})"
                )
                return False
        log.info(
            f"[{stage_label}] Skip-if-exists triggered for {file_stem} scene(s) {scenes}: "
            f"outputs already exist under {abs_output}"
        )
        return True

    # scenes is None, "", or "all" -> check every existing scene folder
    if not output_dir.exists():
        log.info(
            f"[{stage_label}] Skip-if-exists NOT triggered for {file_stem}: output dir does not exist: {abs_output}"
        )
        return False
    scene_dirs = [d for d in output_dir.iterdir() if d.is_dir() and d.name.startswith(f"{file_stem}_S")]
    if not scene_dirs:
        log.info(
            f"[{stage_label}] Skip-if-exists NOT triggered for {file_stem}: "
            f"no scene folders matching '{file_stem}_S*' under {abs_output}"
        )
        return False
    for scene_dir in scene_dirs:
        complete, reason = _scene_preprocessing_complete(scene_dir, channels, tp_count)
        if not complete:
            log.info(
                f"[{stage_label}] Skip-if-exists NOT triggered for {file_stem}: {reason} (checked under {abs_output})"
            )
            return False
    log.info(
        f"[{stage_label}] Skip-if-exists triggered for {file_stem}: "
        f"{len(scene_dirs)} scene folder(s) complete under {abs_output}"
    )
    return True


def _resolve_expected_scene_indices(
    scenes: str | None,
    raw_path: str,
    log: logging.Logger,
) -> list[int] | None:
    """Resolve ``scenes`` into the concrete list of scene indices a file will produce.

    Returns ``None`` when the list cannot be determined reliably (e.g. cannot open
    source metadata), so the caller can fall back to the legacy on-disk enumeration.
    """
    scenes_str = str(scenes).strip() if scenes else "all"
    if scenes_str.lower() != "all":
        try:
            return [int(s.strip()) for s in scenes_str.split(",") if s.strip()]
        except ValueError:
            return None
    try:
        # extract_metadata, not BioImage: it reads ND2 through RemoteND2Reader,
        # so a file whose experiment record never finalized still reports its
        # scenes instead of falling through to on-disk enumeration.
        from bfs2.io.metadata_extractor import extract_metadata

        return list(range(extract_metadata(raw_path).n_scenes))
    except Exception as exc:
        log.debug(f"Could not resolve scene indices from {raw_path}: {exc}")
        return None


def _cleanup_stale_channels(
    raw_dir: Path,
    file_stem: str,
    params: dict[str, Any],
    scenes: str | None,
    log: logging.Logger,
) -> None:
    """Remove TIFF files for channels excluded by channels_to_process.

    When the user re-runs extraction with a reduced channel set, old files for
    the excluded channels remain on disk and confuse downstream steps (BR,
    z-attenuation, features) that glob ``*.tif`` in the scene directory.
    """
    ch_str = str(params.get("channels_to_process", "all")).strip().strip("[]")
    if ch_str.lower() == "none":
        # Explicit empty selection -> no channel is kept, so every extracted
        # channel file is stale. (Missing/"all" keeps everything: early return.)
        allowed: set[int] = set()
    elif not ch_str or ch_str.lower() == "all":
        return
    else:
        try:
            allowed = {int(c.strip()) for c in ch_str.split(",") if c.strip()}
        except ValueError:
            return

    if not raw_dir.exists():
        return

    # Resolve scene directories
    if scenes and scenes.lower() != "all":
        try:
            scene_indices = [int(s.strip()) for s in str(scenes).split(",") if s.strip()]
            scene_dirs = [raw_dir / f"{file_stem}_S{s}" for s in scene_indices]
        except (ValueError, AttributeError):
            return
    else:
        scene_dirs = [d for d in raw_dir.iterdir() if d.is_dir() and d.name.startswith(f"{file_stem}_S")]

    for scene_dir in scene_dirs:
        if not scene_dir.exists():
            continue
        for tif in scene_dir.glob("*.tif"):
            ch = parse_channel_index(tif.name)
            if ch is not None and ch not in allowed:
                log.info(f"[CLEANUP] Removing stale channel file: {tif.name}")
                tif.unlink()


def _is_single_z_scene(scene_dir: Path) -> bool:  # pragma: no cover — requires real TIFF I/O
    """Probe a scene directory to check if TIFFs are single Z-slice (2D).

    Returns True if a sample TIFF has Z<=1, False otherwise or on error.
    """
    sample_tifs = sorted(list(scene_dir.glob("*.tif")) + list(scene_dir.glob("*.tiff")))[:1]
    if not sample_tifs:
        return False
    try:
        import tifffile

        with tifffile.TiffFile(str(sample_tifs[0])) as tif:
            shape = tif.series[0].shape
        return len(shape) <= 2 or (len(shape) == 3 and shape[0] == 1)
    except Exception as e:
        logger.warning(f"Failed to probe Z-depth from {sample_tifs[0]}: {e}. Assuming 3D.")
        return False


def _run_z_attenuation_or_passthrough(  # pragma: no cover — requires full preprocessing pipeline
    scene_subdirs: list[Path],
    za_output: Path,
    stage: str,
    z_attenuation_model: str,
    file_params: dict,
    gpu_device: int | None,
) -> None:
    """Run z-attenuation correction, or pass-through copy for single-Z (2D) data.

    Checks each scene independently so mixed single-Z/multi-Z batches are handled correctly.
    """
    import shutil

    from .z_attenuation import run_z_attenuation_correction

    # Parse z-atten channel filter
    zatt_channels_to_process = None
    zatt_channels_str = file_params.get("zatt_channels", "all")
    if zatt_channels_str and str(zatt_channels_str).lower() != "all":
        try:
            channel_indices = [int(x.strip()) for x in str(zatt_channels_str).split(",") if x.strip()]
            zatt_channels_to_process = []
            for idx in channel_indices:
                ch_name = file_params.get(f"ch{idx}_name", "")
                if ch_name:
                    zatt_channels_to_process.append(ch_name)
        except (ValueError, TypeError):
            zatt_channels_to_process = None

    skip_if_exists = str(file_params.get("zatt_skip_if_exists", "True")).lower() in ("true", "1", "yes")

    # Inner (per-timepoint) worker count. This stage runs inside the stage-by-stage
    # executor whose outer width is ``parallel_scenes``, so split the cpu_workers
    # budget across it to keep total live threads ~= cpu_workers (matching the GUI
    # and avoiding the workers=2 default that made z-attenuation near-serial).
    zatt_workers = plan_inner_workers(
        int(file_params.get("parallel_scenes", 4)),
        int(file_params.get("cpu_workers", 8)),
    )

    for scene_dir in scene_subdirs:
        scene_out = za_output / scene_dir.name
        scene_out.mkdir(parents=True, exist_ok=True)

        if _is_single_z_scene(scene_dir):
            # Pass-through copy for 2D data
            for tif in sorted(list(scene_dir.glob("*.tif")) + list(scene_dir.glob("*.tiff"))):
                dst = scene_out / tif.name
                shutil.copy2(tif, dst)
            logger.info(f"[{stage}] Pass-through copy for 2D data: {scene_dir.name}")
        else:
            logger.info(f"[{stage}] Processing: {scene_dir.name}")
            # Pin inner scheduler to the single GPU already assigned by the outer
            # orchestrator. Without this, every concurrent scene spawns an inner
            # multi-GPU pool across all devices, causing cross-scene races on both
            # GPUs' memory pools and cudaErrorIllegalAddress under contention.
            inner_gpu_devices: list[int] | str = [int(gpu_device)] if gpu_device is not None else "auto"
            with bind_gpu_device(gpu_device):
                run_z_attenuation_correction(
                    input_dir=str(scene_dir),
                    output_dir=str(scene_out),
                    z_model=z_attenuation_model,
                    use_gpu=str(file_params.get("zatt_use_gpu", "True")).lower() in ("true", "1", "yes"),
                    workers=zatt_workers,
                    max_gain=float(file_params.get("zatt_max_gain", 10.0)),
                    skip_if_exists=skip_if_exists,
                    channels_to_process=zatt_channels_to_process,
                    save_plots=str(file_params.get("zatt_save_plots", "False")).lower() in ("true", "1", "yes"),
                    save_fits=str(file_params.get("zatt_save_fits", "False")).lower() in ("true", "1", "yes"),
                    debug_mode=str(file_params.get("debug_mode_preproc", "False")).lower() in ("true", "1", "yes"),
                    params_dict=file_params,
                    regenerate_plots_only=str(file_params.get("zatt_regenerate_plots_only", "False")).lower()
                    in ("true", "1", "yes"),
                    stream_write=str(file_params.get("zatt_stream_write", "True")).lower() in ("true", "1", "yes"),
                    gpu_devices=inner_gpu_devices,
                )


def run_preprocessing_pipeline(
    input_path: Path | str,
    output_dir: Path,
    channels: list[str] | None = None,
    scene: str | None = None,
    # PreprocessRequest.timepoints (1-based, contiguous); rendered once below as the
    # "start-end" tp_range string that every stage parses.
    timepoint_range: list[int] | None = None,
    # Output options
    save_raw: bool = False,
    # Black reference settings
    black_reference: bool = False,
    black_reference_mode: str = "image",
    black_reference_offset: int = 100,
    black_reference_path: Path | None = None,
    # Z-attenuation settings
    z_attenuation: bool = False,
    z_attenuation_model: str = "exp",
    # Denoise settings
    denoise: bool = True,
    denoise_model: str = "denoise_cyto3",
    # Cropping
    crop_enabled: bool = False,
    crop_percentage: int = 115,
    # Label-free prediction
    label_free_enabled: bool = False,
    label_free_backend: str = "tensorrt",
    label_free_model_dir: str = "models/labelfree",
    label_free_model_variant: str = "",
    # Callbacks
    progress_callback=None,
    # Full params dict from processing_parameters.csv (for channel metadata, etc.)
    extra_params: dict[str, Any] | None = None,
    # Project root for the Stop-flag poll (issue #242). Defaults to output_dir.parent
    # because the UI/API always pass output_dir == <project_root>/preprocessed.
    project_root: Path | str | None = None,
) -> dict[str, Any]:
    """
    Run the preprocessing pipeline.

    This orchestrates all preprocessing stages in sequence:
    1. Raw extraction (if input is ND2/CZI/OME-ZARR)
    2. Black reference subtraction (if enabled)
    3. Z-attenuation correction (if enabled)
    4. Denoising (if enabled)

    Parameters
    ----------
    input_path : Path
        Input file or directory path. Can be:
        - CSV file with list of paths
        - ND2/CZI/OME-ZARR file or URL
        - Directory of TIFFs
    output_dir : Path
        Output directory for preprocessed data
    channels : list[str], optional
        Channels to process (None = all)
    scene : str, optional
        Scene selection
    timepoint_range : str, optional
        Timepoint range (e.g., "1-10")
    black_reference : bool
        Enable black reference subtraction
    black_reference_mode : str
        Mode: "image" or "offset"
    black_reference_offset : int
        Pixel offset value (for offset mode)
    z_attenuation : bool
        Enable z-attenuation correction
    z_attenuation_model : str
        Model: "exp", "ma", or "none"
    denoise : bool
        Enable Cellpose 3 denoising
    denoise_model : str
        Denoise model name
    crop_enabled : bool
        Enable 3D bounding box cropping
    crop_percentage : int
        Crop percentage
    progress_callback : callable, optional
        Progress callback(stage, current, total, message)

    Returns
    -------
    dict
        Result dictionary with:
        - output_dir: Path to final output
        - stages_run: list of stages executed
        - channels_processed: list of channels
        - success: bool
    """
    from .raw_extraction import is_url_path

    # Don't convert URLs to Path (would mangle the URL on Windows)
    input_path_str = str(input_path)
    if not is_url_path(input_path_str):
        input_path = Path(input_path)
    else:
        input_path = input_path_str  # Keep URL as string
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Start with extra_params (full processing_parameters.csv content) if provided
    # This includes channel metadata (channel_count, ch0_name, etc.) needed by z-attenuation
    params = dict(extra_params) if extra_params else {}

    # Override with explicit function arguments (these take precedence)
    params.update(
        {
            "save_raw": str(save_raw).lower(),
            "blackref_enabled": str(black_reference),
            "blackref_mode": black_reference_mode,
            "blackref_pixel_offset": str(black_reference_offset),
            "zatt_enabled": str(z_attenuation),
            "zatt_z_model": z_attenuation_model,
            "denoise_enabled": str(denoise),
            "denoise_model": denoise_model,
            "crop_enabled": str(crop_enabled),
            "crop_percentage": str(crop_percentage),
            "label_free_enabled": str(label_free_enabled),
            "label_free_backend": label_free_backend,
            "label_free_model_dir": label_free_model_dir,
            "label_free_model_variant": label_free_model_variant,
        }
    )

    if channels:
        params["channels_to_process"] = ",".join(channels)
    if scene:
        params["scene"] = scene
    if timepoint_range:
        from .denoise import format_timepoint_range

        params["tp_range"] = format_timepoint_range(timepoint_range)

    # Stash project_root so per-scene / per-stage loops can poll the Stop flag at
    # the SAME location the UI writes it (issue #242). The UI always passes
    # output_dir == <project_root>/preprocessed, so output_dir.parent is the root.
    resolved_root = Path(project_root) if project_root is not None else output_dir.parent
    params["_project_root"] = str(resolved_root)

    from bfs2.utils.stop_flag import StopProcessing

    try:
        # Honor an already-requested stop before any heavy work begins (issue #242).
        _check_preprocess_stop(params)

        # Determine input type and get list of files to process
        if is_csv_file(input_path):
            # CSV mode: read file paths from CSV
            logger.info(f"Reading file paths from CSV: {input_path}")
            return _process_csv_batch(
                csv_path=Path(input_path),
                output_dir=output_dir,
                params=params,
                black_reference=black_reference,
                black_reference_mode=black_reference_mode,
                black_reference_offset=black_reference_offset,
                black_reference_path=black_reference_path,
                z_attenuation=z_attenuation,
                z_attenuation_model=z_attenuation_model,
                denoise=denoise,
                denoise_model=denoise_model,
                label_free_enabled=label_free_enabled,
                label_free_backend=label_free_backend,
                label_free_model_dir=label_free_model_dir,
                label_free_model_variant=label_free_model_variant,
                progress_callback=progress_callback,
            )
        elif is_raw_format(input_path) or str(input_path).startswith(("http://", "https://")):
            # Single raw file: extract and process
            logger.info(f"Processing raw format file: {input_path}")
            return _process_single_raw_file(
                raw_path=str(input_path),
                output_dir=output_dir,
                params=params,
                black_reference=black_reference,
                black_reference_mode=black_reference_mode,
                black_reference_offset=black_reference_offset,
                black_reference_path=black_reference_path,
                z_attenuation=z_attenuation,
                z_attenuation_model=z_attenuation_model,
                denoise=denoise,
                denoise_model=denoise_model,
                label_free_enabled=label_free_enabled,
                label_free_backend=label_free_backend,
                label_free_model_dir=label_free_model_dir,
                label_free_model_variant=label_free_model_variant,
                progress_callback=progress_callback,
            )
        elif isinstance(input_path, Path) and (input_path.is_dir() or _is_tiff_file(input_path)):
            # TIFF directory, or a single .tif/.tiff/.ome.tif/.ome.tiff file. A single
            # file is staged on its own, under its own stem: handing its folder over
            # staged every TIFF beside it under the folder's name, where bfs batch's
            # segment stage (which looks scenes up by the file's stem) found none.
            logger.info(f"Processing TIFF input: {input_path}")
            return _process_tiff_directory(
                tiff_dir=input_path,
                output_dir=output_dir,
                params=params,
                black_reference=black_reference,
                black_reference_mode=black_reference_mode,
                black_reference_offset=black_reference_offset,
                black_reference_path=black_reference_path,
                z_attenuation=z_attenuation,
                z_attenuation_model=z_attenuation_model,
                denoise=denoise,
                denoise_model=denoise_model,
                label_free_enabled=label_free_enabled,
                label_free_backend=label_free_backend,
                label_free_model_dir=label_free_model_dir,
                label_free_model_variant=label_free_model_variant,
                progress_callback=progress_callback,
            )
        else:
            raise ValueError(
                f"Unsupported input type: {input_path}. "
                f"Expected CSV file, raw format (ND2/CZI/OME-ZARR), "
                f"individual OME-TIFF/TIFF file (.tif/.tiff/.ome.tif/.ome.tiff), "
                f"or TIFF directory."
            )

    except StopProcessing:
        # User pressed Stop (issue #242) — surface as a clean stopped result, not
        # a hard error, and clear the flag so the next run starts fresh.
        from bfs2.utils.stop_flag import clear_stop

        clear_stop(params.get("_project_root"))
        logger.info("[STOP] Preprocessing stopped by user request")
        return {
            "output_dir": None,
            "stages_run": [],
            "channels_processed": [],
            "success": False,
            "stopped": True,
            "error": "Preprocessing stopped by user request",
        }
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        return {
            "output_dir": None,
            "stages_run": [],
            "channels_processed": [],
            "success": False,
            "error": str(e),
        }


def _param_bool(params: dict | None, name: str, default: bool) -> bool:
    """Read a boolean param, coercing the CSV's string values.

    Params loaded from ``processing_parameters.csv`` are all strings, so
    ``params.get(name, False)`` yields ``"False"`` -- truthy -- and the flag can
    never be switched off. ``get_param`` performs the documented coercion.
    """
    from bfs2.config.params_io import get_param

    if not params:
        return default
    return bool(get_param(params, name, default))


def _process_csv_row(
    row,
    path_col: str,
    output_dir: Path,
    params: dict,
    black_reference: bool,
    black_reference_mode: str,
    black_reference_offset: int,
    black_reference_path: Path | None,
    z_attenuation: bool,
    z_attenuation_model: str,
    denoise: bool,
    denoise_model: str,
    label_free_enabled: bool = False,
    label_free_backend: str = "tensorrt",
    label_free_model_dir: str = "models/labelfree",
    label_free_model_variant: str = "",
) -> dict[str, Any]:
    """Process a single CSV row (one file/scene combination) through ALL stages."""
    from bfs2.utils.path_utils import scene_stem

    file_path = row[path_col]

    # Get per-file settings from CSV columns
    # Support both 'scene' (singular) and 'scenes' (plural) column names
    file_scene = None
    if "scene_index" in row.index and bool(pd.notna(row.get("scene_index"))):
        file_scene = str(int(row["scene_index"]))  # Single scene index as string
    elif "scenes" in row.index and bool(pd.notna(row.get("scenes"))):
        file_scene = str(row["scenes"])  # Could be "all" or "0,1,2"

    file_tp_range = row_tp_range(row)
    if file_tp_range:
        logger.info(f"Per-file timepoint range: {file_tp_range}")

    # Get per-file channel selection if present
    file_channels = None
    if "channels" in row.index and bool(pd.notna(row.get("channels"))):
        file_channels = str(row["channels"]).strip("[] ")
        # Normalize list repr "[1, 2]" -> "1,2"
        if file_channels:
            file_channels = ",".join(c.strip() for c in file_channels.split(",") if c.strip())

    # Create per-file params with overrides
    file_params = dict(params)
    if file_tp_range:
        file_params["tp_range"] = file_tp_range
    if file_channels:
        file_params["channels_to_process"] = file_channels

    # Get per-file crop coordinates from CSV columns
    crop_cols = ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]
    has_crop_coords = False
    for col in crop_cols:
        if col in row.index and pd.notna(row[col]):
            file_params[col] = int(row[col])  # Ensure integer type
            has_crop_coords = True

    if has_crop_coords:
        logger.info(
            f"Per-file crop coords: Z[{file_params.get('crop_z_min', '?')}:{file_params.get('crop_z_max', '?')}], "
            f"Y[{file_params.get('crop_y_min', '?')}:{file_params.get('crop_y_max', '?')}], "
            f"X[{file_params.get('crop_x_min', '?')}:{file_params.get('crop_x_max', '?')}]"
        )

    # Also get crop_use_specific_timepoint and crop_timepoint if present
    if "crop_use_specific_timepoint" in row.index and pd.notna(row["crop_use_specific_timepoint"]):
        file_params["crop_use_specific_timepoint"] = row["crop_use_specific_timepoint"]
    if "crop_timepoint" in row.index and pd.notna(row["crop_timepoint"]):
        file_params["crop_timepoint"] = int(row["crop_timepoint"])

    # Get per-file br_path from CSV row (overrides global black_reference_path)
    file_br_path = black_reference_path
    if "br_path" in row.index and bool(pd.notna(row.get("br_path"))):
        row_br_path = str(row["br_path"]).strip()
        if row_br_path:
            file_br_path = Path(row_br_path)
            logger.info(f"Using per-file BR path from CSV: {file_br_path}")

    # Process this file
    if is_raw_format(file_path) or str(file_path).startswith(("http://", "https://")):
        result = _process_single_raw_file(
            raw_path=str(file_path),
            output_dir=output_dir,
            params=file_params,
            black_reference=black_reference,
            black_reference_mode=black_reference_mode,
            black_reference_offset=black_reference_offset,
            black_reference_path=file_br_path,
            z_attenuation=z_attenuation,
            z_attenuation_model=z_attenuation_model,
            denoise=denoise,
            denoise_model=denoise_model,
            label_free_enabled=label_free_enabled,
            label_free_backend=label_free_backend,
            label_free_model_dir=label_free_model_dir,
            label_free_model_variant=label_free_model_variant,
            scene_override=file_scene,
            progress_callback=None,
        )
        return _align_after_row(
            result,
            output_dir=output_dir,
            file_params=file_params,
            z_attenuation=z_attenuation,
            black_reference=black_reference,
            black_reference_mode=black_reference_mode,
            file_stem=scene_stem(str(file_path)),
        )
    else:
        # Assume TIFF path: a folder of TIFFs, or one TIFF file staged on its own.
        tiff_path = Path(file_path)
        # Scene folders are named {tiff_stem}_S{n}; capture it before the staging/narrowing below
        # reassigns tiff_path, so the align step can match this file's scenes.
        tiff_stem = scene_stem(str(tiff_path)) if tiff_path.is_file() else tiff_path.name
        # The label-free z resampling (lf_model_voxel_z_um) needs this row's own z spacing,
        # whether or not the folder has to be staged first.
        if lf_z_resampling_requested(file_params):
            row_voxel_z = row_voxel_z_um(row, where=f"path={file_path}")
            if row_voxel_z is not None:
                file_params["voxel_z_um"] = row_voxel_z

        # Detect raw acquisition folders (TIFs not yet in BFS2 canonical layout)
        # and stage them into output_dir/Raw/{stem}_S{n}/ first. The canonical
        # layout is what _process_tiff_directory and every downstream stage
        # expect; without staging, multi-scene folders are silently flattened.
        #
        # Two ways the input can already be canonical:
        #   1) tiff_path itself is a single scene dir (contains *_C*_T*.tif).
        #   2) tiff_path is a parent containing *_S* subdirs that each contain
        #      *_C*_T*.tif (multi-scene root).
        is_canonical_scene_dir = any(tiff_path.glob("*_C*_T*.tif"))
        canonical_children = [d for d in tiff_path.glob("*_S*") if d.is_dir() and any(d.glob("*_C*_T*.tif"))]
        is_canonical = is_canonical_scene_dir or bool(canonical_children)

        if not is_canonical:
            from .raw_extraction import stage_tiff_folder_to_canonical, staged_timepoint_window

            # Thread the per-row TIFF layout (tiff_layout_json) into staging params
            # so the staged scenes match what filelist generation parsed. Without
            # this, a non-default regex/layout from the CSV is silently ignored.
            staging_params = dict(file_params)
            row_layout_json = (
                row.get("tiff_layout_json")
                if "tiff_layout_json" in row.index and bool(pd.notna(row.get("tiff_layout_json")))
                else None
            )
            if row_layout_json:
                try:
                    layout_data = json.loads(str(row_layout_json))
                except (TypeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"Invalid tiff_layout_json for path={file_path}: {row_layout_json!r}") from exc
                for csv_key, layout_key in (
                    ("tiff_scene_layout", "kind"),
                    ("tiff_filename_regex", "regex"),
                    ("voxel_xy_um", "voxel_xy_um"),
                    ("voxel_z_um", "voxel_z_um"),
                ):
                    val = layout_data.get(layout_key)
                    if val is not None:
                        staging_params[csv_key] = val

            from .crop import get_crop_suffix

            # Same crop suffix the single-path route and ND2/CZI extraction use.
            # This CSV route hardcoded "Raw", so a cropped run wrote cropped data
            # into a folder named as if it were uncropped, and every downstream
            # f"Raw{suffix}" lookup missed it.
            staged_root = Path(output_dir) / f"Raw{get_crop_suffix(staging_params)}"
            stage_tiff_folder_to_canonical(
                raw_path=str(tiff_path),
                output_dir=staged_root,
                params=staging_params,
                scenes=file_scene,
            )
            # Staging computes a blank crop box into its COPY of the params; the
            # black-reference stages of this row must crop to that same box.
            for key in ("crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"):
                if staging_params.get(key) not in (None, ""):
                    file_params[key] = staging_params[key]
            # Staging applied the window; every later stage of this row reads the staged copy.
            file_params = _params_for_staged_input(
                file_params, staged_timepoint_window(tiff_path, staging_params, file_scene)
            )
            file_params[STAGED_SOURCE_KEY] = {
                "path": str(tiff_path),
                **{k: staging_params[k] for k in ("tiff_scene_layout", "tiff_filename_regex") if staging_params.get(k)},
            }
            # Pick the staged directory for this scene (or all-scene parent).
            stem = tiff_stem
            if file_scene and str(file_scene).strip().lower() not in ("", "all"):
                try:
                    s_idx = int(str(file_scene).split(",")[0])
                    tiff_path = staged_root / f"{stem}_S{s_idx}"
                except ValueError:
                    tiff_path = staged_root
            else:
                tiff_path = staged_root
        elif not is_canonical_scene_dir and file_scene and str(file_scene).strip().lower() not in ("", "all"):
            # Already-canonical parent + per-row scene selection: narrow to the
            # specific scene subdir so we don't process every *_S* child.
            try:
                s_idx = int(str(file_scene).split(",")[0])
            except ValueError:
                pass
            else:
                child = tiff_path / f"{tiff_path.name}_S{s_idx}"
                if child.is_dir():
                    tiff_path = child

        result = _process_tiff_directory(
            tiff_dir=tiff_path,
            output_dir=output_dir,
            params=file_params,
            black_reference=black_reference,
            black_reference_mode=black_reference_mode,
            black_reference_offset=black_reference_offset,
            black_reference_path=file_br_path,
            z_attenuation=z_attenuation,
            z_attenuation_model=z_attenuation_model,
            denoise=denoise,
            denoise_model=denoise_model,
            label_free_enabled=label_free_enabled,
            label_free_backend=label_free_backend,
            label_free_model_dir=label_free_model_dir,
            label_free_model_variant=label_free_model_variant,
            progress_callback=None,
        )
        return _align_after_row(
            result,
            output_dir=output_dir,
            file_params=file_params,
            z_attenuation=z_attenuation,
            black_reference=black_reference,
            black_reference_mode=black_reference_mode,
            file_stem=tiff_stem,
        )


def _align_after_row(
    result: dict[str, Any],
    *,
    output_dir: Path,
    file_params: dict[str, Any],
    z_attenuation: bool,
    black_reference: bool,
    black_reference_mode: str,
    file_stem: str | None,
) -> dict[str, Any]:
    """Run the post-denoise align step for a sequential (per-file) row, then return ``result``.

    The stage-by-stage batch path gets alignment as its own ``align`` stage; the sequential path
    processes a whole file end-to-end, so alignment is applied here instead. No-op when
    ``align_enabled`` is off or the row failed. An alignment failure is recorded on the row rather
    than raised, matching how the sequential loop reports per-file errors.
    """
    if not result.get("success"):
        return result
    if str(file_params.get("align_enabled", "False")).lower() not in ("true", "1", "yes"):
        return result
    try:
        _run_align_stage(
            output_dir,
            file_params,
            z_attenuation=z_attenuation,
            black_reference=black_reference,
            black_reference_mode=black_reference_mode,
            file_stem=file_stem,
        )
    except Exception as exc:  # noqa: BLE001 — surface on the row, don't abort the batch
        logger.error(f"[align] Channel alignment failed for {file_stem}: {exc}")
        return {**result, "success": False, "error": f"align: {exc}"}
    stages = list(result.get("stages_run", []))
    if "align" not in stages:
        stages.append("align")
    return {**result, "stages_run": stages}


def _process_single_stage(
    row,
    path_col: str,
    output_dir: Path,
    params: dict,
    stage: str,
    black_reference: bool,
    black_reference_mode: str,
    black_reference_offset: int,
    black_reference_path: Path | None,
    z_attenuation: bool,
    z_attenuation_model: str,
    denoise: bool,
    denoise_model: str,
    gpu_device: int | None = None,
) -> dict[str, Any]:
    """Process a SINGLE preprocessing stage for one CSV row.

    This function is used by stage-by-stage processing to ensure all scenes
    complete one stage before any scene starts the next stage.

    Parameters
    ----------
    row : pd.Series
        CSV row data
    path_col : str
        Name of the column containing file paths
    output_dir : Path
        Base output directory
    params : dict
        Processing parameters
    stage : str
        Stage to run: "save_raw", "extraction", "black_reference", "z_attenuation", "denoise"
    """
    from bfs2.utils.path_utils import scene_stem

    from .crop import get_crop_suffix, get_output_folder_name_with_crop
    from .raw_extraction import extract_scenes_to_tiff

    if not Path(output_dir).is_absolute():
        raise ValueError(
            f"_process_single_stage received relative output_dir={output_dir!r}. "
            f"Request construction must resolve output_dir against project_root before dispatch."
        )

    file_path = row[path_col]

    # Get per-file settings from CSV columns (support both new and legacy column names)
    file_scene = None
    if "scene_index" in row.index and bool(pd.notna(row.get("scene_index"))):
        file_scene = str(int(row["scene_index"]))
    elif "scenes" in row.index and bool(pd.notna(row.get("scenes"))):
        file_scene = str(row["scenes"])
    elif "scene" in row.index and bool(pd.notna(row.get("scene"))):
        file_scene = str(row["scene"])

    file_tp_range = row_tp_range(row)

    # Get per-file channel selection if present
    file_channels = None
    if "channels" in row.index and bool(pd.notna(row.get("channels"))):
        file_channels = str(row["channels"]).strip("[] ")
        if file_channels:
            file_channels = ",".join(c.strip() for c in file_channels.split(",") if c.strip())

    # Create per-file params with overrides
    file_params = dict(params)
    if file_tp_range:
        file_params["tp_range"] = file_tp_range
    if file_channels:
        file_params["channels_to_process"] = file_channels
    # Re-inject after the per-row channel override: this is the last writer of
    # channels_to_process on the stage-by-stage path, so a row selecting only the
    # primary nuclei channel would otherwise starve the dual-nuclei merge.
    _ensure_dual_nuclei_stage_channels(file_params)

    # Get per-file crop coordinates from CSV columns
    crop_cols = ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]
    for col in crop_cols:
        if col in row.index and pd.notna(row[col]):
            file_params[col] = int(row[col])

    # Get per-file br_path from CSV row (overrides global black_reference_path)
    file_br_path = black_reference_path
    if "br_path" in row.index and bool(pd.notna(row.get("br_path"))):
        row_br_path = str(row["br_path"]).strip()
        if row_br_path:
            file_br_path = Path(row_br_path)

    # Get file stem for identifying scene subdirectories (shared namer)
    file_stem = scene_stem(str(file_path))

    scenes = file_scene or params.get("scene", "all")
    suffix = get_crop_suffix(file_params)

    try:
        # === STAGE: save_raw ===
        if stage == "save_raw":
            raw_dir = output_dir / f"Raw{suffix}"
            raw_dir.mkdir(parents=True, exist_ok=True)

            # Clean up stale channel files if channels_to_process changed
            _cleanup_stale_channels(raw_dir, file_stem, file_params, scenes, logger)

            # Orchestrator-level skip check (avoids calling extract_scenes_to_tiff entirely).
            # Verifies that every expected channel TIFF already exists, and logs the decision
            # (with resolved absolute paths) so users can diagnose skip failures.
            skip_raw = str(file_params.get("raw_skip_if_exists", "True")).lower() in ("true", "1", "yes")
            if skip_raw and _evaluate_scene_skip("save_raw", raw_dir, file_stem, scenes, file_params, logger):
                return {"success": True, "stage": stage}

            logger.info(f"[{stage}] Extracting raw TIFFs: {file_stem} scene={file_scene}")
            extract_scenes_to_tiff(
                raw_path=str(file_path),
                output_dir=raw_dir,
                params=file_params,
                scenes=scenes,
                apply_offset=None,
                br_image=None,
            )
            return {"success": True, "stage": stage}

        # === STAGE: extraction (raw without correction) ===
        elif stage == "extraction":
            extract_dir = output_dir / f"Raw{suffix}"
            extract_dir.mkdir(parents=True, exist_ok=True)

            # Clean up stale channel files if channels_to_process changed
            _cleanup_stale_channels(extract_dir, file_stem, file_params, scenes, logger)

            # Orchestrator-level skip check. Logs absolute paths and per-channel presence so
            # skip failures are visible at INFO level.
            skip_extract = str(file_params.get("raw_skip_if_exists", "True")).lower() in (
                "true",
                "1",
                "yes",
            )
            if skip_extract and _evaluate_scene_skip("extraction", extract_dir, file_stem, scenes, file_params, logger):
                return {"success": True, "stage": stage}

            logger.info(f"[{stage}] Extracting: {file_stem} scene={file_scene}")
            extract_scenes_to_tiff(
                raw_path=str(file_path),
                output_dir=extract_dir,
                params=file_params,
                scenes=scenes,
                apply_offset=None,
                br_image=None,
            )
            return {"success": True, "stage": stage}

        # === STAGE: black_reference (extraction with offset or BR image) ===
        elif stage == "black_reference":
            if black_reference_mode == "offset":
                extract_dir = output_dir / f"FixedOffsetCorrected{suffix}"
            else:
                extract_dir = output_dir / f"BROffsetCorrected{suffix}"
            extract_dir.mkdir(parents=True, exist_ok=True)

            # Clean up stale channels in both the Raw input and BR output dirs
            raw_dir_br = output_dir / f"Raw{suffix}"
            _cleanup_stale_channels(raw_dir_br, file_stem, file_params, scenes, logger)
            _cleanup_stale_channels(extract_dir, file_stem, file_params, scenes, logger)

            # Skip if BR output already exists for this scene. Uses the same helper as save_raw
            # so the skip criterion is consistent and failure reasons are logged.
            # BR output naming mirrors the input channel list, so the same channel filter applies.
            skip_br = str(file_params.get("blackref_skip_if_exists", "True")).lower() in ("true", "1", "yes")
            if skip_br:
                br_skip_params = dict(file_params)
                br_channels_param = file_params.get("blackref_channels", "")
                if br_channels_param and str(br_channels_param).lower() != "all":
                    br_skip_params["channels_to_process"] = str(br_channels_param)
                if _evaluate_scene_skip("black_reference", extract_dir, file_stem, scenes, br_skip_params, logger):
                    return {"success": True, "stage": stage}

            # Check if we can reuse saved raw TIFFs
            raw_dir = output_dir / f"Raw{suffix}"
            raw_tiffs_exist = raw_dir.exists() and any(
                d.is_dir() and d.name.startswith(file_stem) and any(d.glob("*.tif"))
                for d in raw_dir.iterdir()
                if d.is_dir()
            )

            if black_reference_mode == "offset":
                if raw_tiffs_exist:
                    logger.info(f"[{stage}] Applying offset {black_reference_offset} to saved raw: {file_stem}")
                    from .black_reference import apply_fixed_offset_to_tiffs

                    # Parse channel selection
                    br_channels_to_correct = None
                    br_channels_str = file_params.get("blackref_channels", "all") if file_params else "all"
                    if br_channels_str and str(br_channels_str).lower() != "all":
                        try:
                            br_channels_to_correct = {
                                int(x.strip()) for x in str(br_channels_str).split(",") if x.strip()
                            }
                        except (ValueError, TypeError):
                            br_channels_to_correct = None

                    # Filter to only requested scenes to avoid processing stale folders
                    all_scene_dirs = [d for d in raw_dir.iterdir() if d.is_dir() and d.name.startswith(file_stem)]
                    if scenes and scenes.lower() != "all":
                        try:
                            requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                            scene_subdirs = [
                                d
                                for d in all_scene_dirs
                                if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                            ]
                        except ValueError:
                            scene_subdirs = all_scene_dirs
                    else:
                        scene_subdirs = all_scene_dirs

                    for scene_dir in scene_subdirs:
                        scene_out = extract_dir / scene_dir.name
                        scene_out.mkdir(parents=True, exist_ok=True)
                        apply_fixed_offset_to_tiffs(
                            in_path=str(scene_dir),
                            out_path=str(scene_out),
                            offset_value=black_reference_offset,
                            skip_if_exists=True,
                            channels_to_correct=br_channels_to_correct,
                            workers=_offset_workers(params),
                        )
                else:
                    logger.info(f"[{stage}] Extracting with offset {black_reference_offset}: {file_stem}")
                    extract_scenes_to_tiff(
                        raw_path=str(file_path),
                        output_dir=extract_dir,
                        params=file_params,
                        scenes=scenes,
                        apply_offset=black_reference_offset,
                        br_image=None,
                    )
            else:
                # BR image subtraction mode
                from .black_reference import run_black_reference_subtraction

                # Get input directory (raw or temp extracted)
                if raw_tiffs_exist:
                    input_dir = raw_dir
                else:
                    # Extract to temp
                    temp_dir = output_dir / f"Raw_temp{suffix}"
                    temp_dir.mkdir(parents=True, exist_ok=True)
                    extract_scenes_to_tiff(
                        raw_path=str(file_path),
                        output_dir=temp_dir,
                        params=file_params,
                        scenes=scenes,
                        apply_offset=None,
                        br_image=None,
                    )
                    input_dir = temp_dir

                # Filter to only requested scenes to avoid processing stale folders
                all_scene_dirs = [d for d in input_dir.iterdir() if d.is_dir() and d.name.startswith(file_stem)]
                if scenes and scenes.lower() != "all":
                    try:
                        requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                        scene_subdirs = [
                            d for d in all_scene_dirs if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                        ]
                    except ValueError:
                        scene_subdirs = all_scene_dirs
                else:
                    scene_subdirs = all_scene_dirs

                for scene_dir in scene_subdirs:
                    scene_out = extract_dir / scene_dir.name
                    scene_out.mkdir(parents=True, exist_ok=True)
                    # Use explicit BR path if provided, otherwise auto-detect
                    br_manual = None
                    br_auto = True
                    if file_br_path and file_br_path.exists():
                        # If br_path is a file, use it directly; if directory, search for BR files
                        if file_br_path.is_file():
                            br_manual = {"C0": str(file_br_path)}
                        else:
                            from .black_reference import find_black_reference_files

                            br_manual = {ch: str(p) for ch, p in find_black_reference_files(file_br_path).items()}
                        br_auto = False

                    # Extract scene_index from folder name for per-scene QC outputs
                    scene_match = re.search(r"_S(\d+)$", scene_dir.name)
                    scene_idx = int(scene_match.group(1)) if scene_match else 0

                    # Build per-scene crop_region.
                    # The BR image must be cropped to the SAME sensor region as the
                    # raw data because camera noise is position-dependent.
                    crop_region = _get_scene_crop_region(scene_idx, file_params, file_path, logger, output_dir)

                    # Parse channel_name_map for BR channel matching
                    channel_name_map = None
                    channel_name_map_str = file_params.get("channel_name_map", "") if file_params else ""
                    if channel_name_map_str:
                        try:
                            channel_name_map = json.loads(channel_name_map_str)
                        except (json.JSONDecodeError, TypeError):
                            channel_name_map = None

                    # Parse blackref_channels selection (same pattern as zatt_channels)
                    br_channels_to_correct = None
                    br_channels_str = file_params.get("blackref_channels", "all") if file_params else "all"
                    if br_channels_str and str(br_channels_str).lower() != "all":
                        try:
                            br_channels_to_correct = {
                                int(x.strip()) for x in str(br_channels_str).split(",") if x.strip()
                            }
                        except (ValueError, TypeError):
                            br_channels_to_correct = None

                    run_black_reference_subtraction(
                        in_path=str(scene_dir),
                        out_path=str(scene_out),
                        br_auto_detect=br_auto,
                        br_manual_paths=br_manual,
                        skip_if_exists=True,
                        save_br_projections=_param_bool(file_params, "blackref_save_projections", False),
                        qc_per_position=_param_bool(file_params, "blackref_qc_per_position", False),
                        # Stage-by-stage runs up to ``parallel_scenes`` scenes concurrently;
                        # split the cpu_workers budget so total live threads stay ~= cpu_workers
                        # instead of exploding to parallel_scenes * cpu_workers.
                        workers=plan_inner_workers(
                            int(file_params.get("parallel_scenes", 4)) if file_params else 1,
                            int(file_params.get("cpu_workers", 8)) if file_params else 8,
                        ),
                        scene_index=scene_idx,
                        crop_region=crop_region,
                        channel_name_map=channel_name_map,
                        channels_to_correct=br_channels_to_correct,
                        params_dict=file_params,
                    )

            return {"success": True, "stage": stage}

        # === STAGE: z_attenuation ===
        elif stage == "z_attenuation":
            from bfs2.utils.folder_naming import INPUT_SOURCE_TO_FOLDER

            # Auto-detect input from upstream stage toggles (default behavior).
            if black_reference and black_reference_mode == "offset":
                auto_input_folder = f"FixedOffsetCorrected{suffix}"
                auto_output_base = "FixedOffsetCorrected_AttenuationCorrected"
            elif black_reference and black_reference_mode == "image":
                auto_input_folder = f"BROffsetCorrected{suffix}"
                auto_output_base = "BROffsetCorrected_AttenuationCorrected"
            else:
                auto_input_folder = f"Raw{suffix}"
                auto_output_base = "Raw_AttenuationCorrected"

            input_base = output_dir / auto_input_folder
            output_base = auto_output_base

            # Honor explicit zatt_input_source override (matches _process_single_raw_file behavior).
            # Without this, users who run z_attenuation stand-alone cannot point it at an existing
            # BROffsetCorrected/FixedOffsetCorrected folder from a prior run.
            zatt_input_source = file_params.get("zatt_input_source", "auto")
            if zatt_input_source and zatt_input_source != "auto" and zatt_input_source in INPUT_SOURCE_TO_FOLDER:
                override_folder = f"{INPUT_SOURCE_TO_FOLDER[zatt_input_source]}{suffix}"
                override_path = output_dir / override_folder
                if override_path.exists():
                    input_base = override_path
                    # Derive output base from the selected input so folder naming stays consistent.
                    source_name = INPUT_SOURCE_TO_FOLDER[zatt_input_source].lower()
                    if "fixedoffsetcorrected" in source_name:
                        output_base = "FixedOffsetCorrected_AttenuationCorrected"
                    elif "broffsetcorrected" in source_name or "brcorrected" in source_name:
                        output_base = "BROffsetCorrected_AttenuationCorrected"
                    else:
                        output_base = "Raw_AttenuationCorrected"
                    logger.info(f"[{stage}] Input source override: {zatt_input_source} -> {override_path.name}")
                else:
                    logger.warning(
                        f"[{stage}] Input source '{zatt_input_source}' not found at {override_path}, "
                        f"falling back to auto-detected {input_base.name}"
                    )

            za_folder = get_output_folder_name_with_crop(output_base, file_params)
            za_output = output_dir / za_folder

            # Orchestrator-level skip check (mirrors save_raw/black_reference): if every
            # expected per-scene output already exists, skip the whole stage — including
            # the gain-fit prepass — instead of relying solely on the inner function's
            # check (which false-misses when the channel filter or naming diverges).
            skip_zatt = str(file_params.get("zatt_skip_if_exists", "True")).lower() in ("true", "1", "yes")
            if skip_zatt:
                zatt_skip_params = dict(file_params)
                zatt_channels_param = file_params.get("zatt_channels", "")
                if zatt_channels_param and str(zatt_channels_param).lower() != "all":
                    zatt_skip_params["channels_to_process"] = str(zatt_channels_param)
                if _evaluate_scene_skip("z_attenuation", za_output, file_stem, scenes, zatt_skip_params, logger):
                    return {"success": True, "stage": stage}

            za_output.mkdir(parents=True, exist_ok=True)

            # Filter to only requested scenes to avoid processing stale folders
            all_scene_dirs = [d for d in input_base.iterdir() if d.is_dir() and d.name.startswith(file_stem)]
            if scenes and scenes.lower() != "all":
                try:
                    requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                    scene_subdirs = [
                        d for d in all_scene_dirs if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                    ]
                except ValueError:
                    scene_subdirs = all_scene_dirs
            else:
                scene_subdirs = all_scene_dirs

            _run_z_attenuation_or_passthrough(
                scene_subdirs=scene_subdirs,
                za_output=za_output,
                stage=stage,
                z_attenuation_model=z_attenuation_model,
                file_params=file_params,
                gpu_device=gpu_device,
            )

            return {"success": True, "stage": stage}

        # === STAGE: denoise ===
        elif stage == "denoise":
            from bfs2.utils.folder_naming import INPUT_SOURCE_TO_FOLDER

            from .denoise import denoise_cp3_batched
            from .denoise_contrast import extract_row_const_ch

            # Auto-detect input from upstream stage toggles (default behavior).
            if z_attenuation:
                if black_reference and black_reference_mode == "offset":
                    input_base_name = "FixedOffsetCorrected_AttenuationCorrected"
                elif black_reference and black_reference_mode == "image":
                    input_base_name = "BROffsetCorrected_AttenuationCorrected"
                else:
                    input_base_name = "Raw_AttenuationCorrected"
                output_base = f"{input_base_name}_Denoised"
            else:
                if black_reference and black_reference_mode == "offset":
                    input_base_name = "FixedOffsetCorrected"
                elif black_reference and black_reference_mode == "image":
                    input_base_name = "BROffsetCorrected"
                else:
                    input_base_name = "Raw"
                output_base = f"{input_base_name}_Denoised"

            input_folder = get_output_folder_name_with_crop(input_base_name, file_params)
            input_base = output_dir / input_folder

            # Honor explicit denoise_input_source override (matches _process_single_raw_file behavior).
            denoise_input_source = file_params.get("denoise_input_source", "auto")
            if denoise_input_source and denoise_input_source != "auto":
                override_path = None
                if denoise_input_source in INPUT_SOURCE_TO_FOLDER:
                    override_folder = f"{INPUT_SOURCE_TO_FOLDER[denoise_input_source]}{suffix}"
                    override_path = output_dir / override_folder
                elif denoise_input_source == "custom":
                    custom_path = file_params.get("denoise_input_path", "") or file_params.get(
                        "denoise_custom_input_path", ""
                    )
                    if custom_path:
                        override_path = Path(custom_path)

                if override_path is not None and override_path.exists():
                    input_base = override_path
                    src = override_path.name.lower()
                    if "fixedoffsetcorrected_attenuationcorrected" in src:
                        input_base_name = "FixedOffsetCorrected_AttenuationCorrected"
                    elif "broffsetcorrected_attenuationcorrected" in src or "brcorrected_attenuationcorrected" in src:
                        input_base_name = "BROffsetCorrected_AttenuationCorrected"
                    elif "raw_attenuationcorrected" in src:
                        input_base_name = "Raw_AttenuationCorrected"
                    elif "fixedoffsetcorrected" in src:
                        input_base_name = "FixedOffsetCorrected"
                    elif "broffsetcorrected" in src or "brcorrected" in src:
                        input_base_name = "BROffsetCorrected"
                    else:
                        input_base_name = "Raw"
                    output_base = f"{input_base_name}_Denoised"
                    logger.info(f"[{stage}] Input source override: {denoise_input_source} -> {override_path.name}")
                else:
                    logger.warning(
                        f"[{stage}] Input source '{denoise_input_source}' not found at {override_path}, "
                        f"falling back to auto-detected {input_base.name}"
                    )

            dn_folder = get_output_folder_name_with_crop(output_base, file_params)
            dn_output = output_dir / dn_folder

            # Build denoise params. The extraction stage applied tp_range to the source;
            # this stage reads its output, so it selects by the staged files' numbering.
            from .raw_extraction import staged_timepoint_window

            denoise_params = _params_for_staged_input(
                dict(file_params), staged_timepoint_window(file_path, file_params, scenes)
            )
            denoise_params["denoise_model"] = denoise_model
            cp3_python = file_params.get("cp3_python", "")
            cp3_env_name = file_params.get("cp3_env_name", "bfs2-cp3")

            # Filter to only requested scenes to avoid processing stale folders
            all_scene_dirs = [d for d in input_base.iterdir() if d.is_dir() and d.name.startswith(file_stem)]
            if scenes and scenes.lower() != "all":
                try:
                    requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                    scene_subdirs = [
                        d for d in all_scene_dirs if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                    ]
                except ValueError:
                    scene_subdirs = all_scene_dirs
            else:
                scene_subdirs = all_scene_dirs

            # Batch all scenes into a single subprocess (one model load)
            # Carry this row's per-position const_ch columns (if any) so the
            # denoise runner resolves the recast per (file, scene) with precedence
            # per-row filelist -> params-csv -> default.
            row_const_ch = extract_row_const_ch(row)
            scene_entries = []
            for scene_dir in scene_subdirs:
                scene_match = re.search(r"_S(\d+)$", scene_dir.name)
                s_idx = int(scene_match.group(1)) if scene_match else None
                scene_entries.append(
                    {
                        "raw_path": str(scene_dir),
                        "output_dir": str(dn_output / scene_dir.name),
                        "scene_idx": s_idx,
                        "const_ch_row": row_const_ch,
                    }
                )

            # Nothing to denoise is a failure, not a no-op success: the batched
            # runner returns [] for empty input, so the loop below records no
            # failures and the pipeline would carry on with no denoised input.
            if not scene_entries:
                return {
                    "success": False,
                    "stage": stage,
                    "error": (
                        f"No scenes to denoise: no subdirectory of {input_base} starts with '{file_stem}'"
                        + (f" and matches scenes='{scenes}'" if scenes and scenes.lower() != "all" else "")
                        + ". Check that the upstream stage wrote its output and that the scene filter is correct."
                    ),
                }

            logger.info(f"[{stage}] Batched denoise: {len(scene_entries)} scene(s), gpu_device={gpu_device}")
            results = denoise_cp3_batched(
                scene_entries=scene_entries,
                params=denoise_params,
                cp3_python=cp3_python if cp3_python else None,
                cp3_env_name=cp3_env_name,
                gpu_device=gpu_device,
            )
            # Do NOT zip results with scene_subdirs: denoise_cp3_batched appends
            # skipped scenes before processed ones, so the two lists are the same
            # length but in different orders whenever a run is partially cached —
            # every error would then name the wrong scene. Each result carries its
            # own output directory, so use that.
            # Keep the full path and the reason: the folder name alone does not
            # tell the operator where to look or whether the subprocess exited
            # non-zero versus produced no TIFFs.
            failures: list[tuple[Path, str]] = []
            reported: set[Path] = set()
            for exit_code, denoised_dir in results:
                denoised_dir = Path(denoised_dir)
                reported.add(denoised_dir)
                if exit_code != 0:
                    logger.error(f"Denoising failed for {denoised_dir.name} (exit code {exit_code})")
                    failures.append((denoised_dir, f"exit code {exit_code}"))
                elif not any(denoised_dir.rglob("*.tif")):
                    logger.error(f"No denoised outputs for {denoised_dir.name}")
                    failures.append((denoised_dir, "no .tif output written"))

            # A scene the runner never reported on is not a success either: it was
            # dropped somewhere between the request and the result, so its output
            # does not exist and nothing above would have noticed.
            for entry in scene_entries:
                expected_dir = Path(str(entry["output_dir"]))
                if expected_dir not in reported:
                    logger.error(f"No denoise result returned for {expected_dir.name}")
                    failures.append((expected_dir, "no result returned by the denoise runner"))

            # These were logged and then discarded: the stage returned success
            # even when every scene failed, so the pipeline carried on with no
            # denoised input.
            if failures:
                return {
                    "success": False,
                    "stage": stage,
                    "error": (
                        f"Denoising failed for {len(failures)} of {len(scene_entries)} scene(s): "
                        + "; ".join(f"{d} ({why})" for d, why in failures[:5])
                        + (f" (+{len(failures) - 5} more)" if len(failures) > 5 else "")
                        + ". Inspect the denoise subprocess logs in each output directory."
                    ),
                }

            return {"success": True, "stage": stage}

        # === STAGE: align (post-denoise bead channel alignment) ===
        elif stage == "align":
            _run_align_stage(
                output_dir,
                file_params,
                z_attenuation=z_attenuation,
                black_reference=black_reference,
                black_reference_mode=black_reference_mode,
                file_stem=file_stem,
            )
            return {"success": True, "stage": stage}

        else:
            return {"success": False, "error": f"Unknown stage: {stage}"}

    except Exception as e:
        logger.error(f"[{stage}] Failed for {file_stem}: {e}")
        return {"success": False, "error": str(e), "stage": stage}


def _precalculate_crop_coords(
    df: pd.DataFrame,
    path_col: str,
    params: dict,
    csv_path: Path,
) -> pd.DataFrame:
    """Pre-calculate crop coordinates for CSV rows that don't have them.

    Iterates through each row, loads one timepoint of the ROI channel,
    runs ``calculate_test_crop_coords``, and writes the results back to
    the DataFrame and CSV.  This mirrors the UI's "Apply to All Files"
    button so headless batch runs get reproducible per-scene crop coords.

    Returns the (potentially updated) DataFrame.
    """
    from .crop import br_subtract_and_crop
    from .raw_extraction import RemoteND2Reader, _read_crop_volumes, get_bioimage_kwargs

    crop_cols = ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]

    # Ensure columns exist
    for col in crop_cols:
        if col not in df.columns:
            df[col] = None

    # Identify rows that still need crop calculation
    needs_calc = df[crop_cols[0]].isna() | (df[crop_cols[0]].astype(str).str.strip() == "")
    if not needs_calc.any():
        logger.info("All rows already have crop coordinates — skipping pre-calculation")
        return df

    crop_percentage = int(params.get("crop_percentage", 115))  # pragma: no cover
    crop_xy_only = str(params.get("crop_xy_only", "True")).lower() in ("true", "1", "yes")
    roi_channel = int(params.get("crop_roi_channel", 0))
    use_specific_tp = str(params.get("crop_use_specific_timepoint", "false")).lower() in ("true", "1", "yes")
    crop_tp = int(params.get("crop_timepoint", 0)) if use_specific_tp else 0

    # Extra channels combined with the ROI channel for Z-extent detection
    # (e.g. nuclei + membrane). Mirrors the UI crop path so batch runs also use
    # BOTH channels for the Z bounds. Empty (default) -> ROI channel only.
    z_detect_str = str(params.get("crop_z_detect_channels", "") or "").strip()
    if z_detect_str:
        z_detect_channels = [int(c.strip()) for c in z_detect_str.split(",") if c.strip()]
    else:
        z_detect_channels = [roi_channel]
    z_extra_channels = [c for c in z_detect_channels if c != roi_channel]

    rows_to_calc = df[needs_calc]
    logger.info(
        f"Pre-calculating crop coordinates for {len(rows_to_calc)}/{len(df)} rows "
        f"(percentage={crop_percentage}%, xy_only={crop_xy_only}, ch={roi_channel}, "
        f"z_detect_channels={z_detect_channels}, tp={crop_tp})"
    )

    success = 0
    for idx, row in rows_to_calc.iterrows():
        file_path = str(row[path_col])
        scene_idx = int(row.get("scene_index", 0)) if "scene_index" in row.index else 0
        file_stem = Path(file_path).stem

        try:
            # Determine reader type
            is_nd2 = file_path.lower().endswith(".nd2")
            is_czi = file_path.lower().endswith(".czi")

            # Read extra Z-detect channels (nuclei + membrane etc.); skip any
            # that fail so a bad extra channel never drops the primary crop. Track the channel IDs
            # that actually loaded PAIRED with their volumes — a failed earlier read must not shift
            # z_extra_vols out of sync with z_extra_channels (which would apply the wrong channel's
            # BR image to a later volume inside br_subtract_and_crop).
            with contextlib.ExitStack() as crop_readers:
                open_reader: Callable[[], Any] | None = None
                if is_nd2:
                    open_reader = functools.partial(RemoteND2Reader, file_path)
                elif is_czi:
                    from .raw_extraction import CZIReader

                    open_reader = functools.partial(CZIReader, file_path)

                def open_crop_bioimage(
                    stack: contextlib.ExitStack, path: str = file_path, scene: int = scene_idx
                ) -> Any:
                    from bioio import BioImage

                    # Not a context manager (bioio 3.5), and it holds no handle to close.
                    img: Any = BioImage(path, **get_bioimage_kwargs(path))
                    if scene > 0:
                        img.set_scene(scene)
                    return img

                ref_volume, z_extra_vols, loaded_z_extra_channels = _read_crop_volumes(
                    crop_readers,
                    open_reader=open_reader,
                    open_bioimage=open_crop_bioimage,
                    t=crop_tp,
                    roi_channel=roi_channel,
                    extra_channels=z_extra_channels,
                    scene=scene_idx,
                )

                # BR-subtract the ROI + Z-detect channels and detect on ALL of them (shared with the
                # extraction path so GUI and headless produce identical crops).
                _row_br = row.get("br_path") if "br_path" in row.index else None
                _br_path = str(_row_br).strip() if _row_br is not None and pd.notna(_row_br) else None
                if not _br_path:
                    _bp = params.get("black_reference_path") or params.get("br_path")
                    _br_path = str(_bp).strip() if _bp else None
                _max_ch = max([roi_channel, *z_detect_channels])
                _meta_channels = [str(params.get(f"ch{i}_name", f"C{i}")) for i in range(_max_ch + 1)]
                crop_coords, orig_dims, crop_dims = br_subtract_and_crop(
                    ref_volume,
                    z_extra_vols,
                    roi_channel,
                    loaded_z_extra_channels,
                    _br_path,
                    _meta_channels,
                    params,
                    crop_percentage,
                    crop_xy_only,
                    cache_dir=(Path(csv_path).parent.parent / "cache") if csv_path else None,
                )

            z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
            df.loc[idx, "crop_z_min"] = z_min
            df.loc[idx, "crop_z_max"] = z_max
            df.loc[idx, "crop_y_min"] = y_min
            df.loc[idx, "crop_y_max"] = y_max
            df.loc[idx, "crop_x_min"] = x_min
            df.loc[idx, "crop_x_max"] = x_max
            success += 1
            logger.info(
                f"  [{file_stem} S{scene_idx}] crop Z[{z_min}:{z_max}] Y[{y_min}:{y_max}] X[{x_min}:{x_max}] "
                f"({orig_dims} -> {crop_dims})"
            )

        except Exception as e:
            logger.error(f"  [{file_stem} S{scene_idx}] crop calculation failed: {e}")

    # Save updated DataFrame back to CSV
    if success > 0:
        try:
            df.to_csv(win_safe_path(csv_path), index=False)
            logger.info(f"Saved crop coordinates for {success}/{len(rows_to_calc)} rows to {csv_path.name}")
        except Exception as e:
            logger.warning(f"Failed to save updated CSV with crop coords: {e}")

    return df


def _process_csv_batch(
    csv_path: Path,
    output_dir: Path,
    params: dict,
    black_reference: bool,
    black_reference_mode: str,
    black_reference_offset: int,
    black_reference_path: Path | None,
    z_attenuation: bool,
    z_attenuation_model: str,
    denoise: bool,
    denoise_model: str,
    label_free_enabled: bool = False,
    label_free_backend: str = "tensorrt",
    label_free_model_dir: str = "models/labelfree",
    label_free_model_variant: str = "",
    progress_callback=None,
) -> dict[str, Any]:
    """Process batch of files from CSV.

    When multiple rows share the same source file (e.g., different scenes from same ND2),
    they are processed in parallel to maximize throughput.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from bfs2.utils.stop_flag import StopProcessing

    # Read CSV
    df = pd.read_csv(csv_path)

    # Find path column (handle various names)
    path_col = None
    for col in ["path", "Path", "file_path", "File Path", "filepath", "FilePath"]:
        if col in df.columns:
            path_col = col
            break

    if path_col is None:
        raise ValueError(f"CSV must have a path column. Found columns: {list(df.columns)}")

    # Filter to selected files if 'selected' column exists. Use coerce_bool_series
    # because Excel-round-tripped CSVs store bools as strings ("TRUE"/"FALSE"),
    # and bool("FALSE") is True in Python — naive .astype(bool) would silently
    # process every row.
    if "selected" in df.columns:
        from bfs2.utils.scene_selection import coerce_bool_series

        df = df.loc[coerce_bool_series(pd.Series(df["selected"]))].reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("No files selected for processing in CSV")

    logger.info(f"Processing {len(df)} files from CSV")

    # Dual nuclei auto-injection: both nuclei channels must appear in every
    # per-stage channel list before any stage runs, otherwise the merge below
    # has nothing to combine. Mirrors _process_single_raw_file.
    _ensure_dual_nuclei_stage_channels(params)

    # Pre-calculate crop coordinates for rows that don't have them yet
    crop_enabled = str(params.get("crop_enabled", "false")).lower() in ("true", "1", "yes")
    if crop_enabled:
        df = _precalculate_crop_coords(df, path_col, params, csv_path)

    stages_run = []
    all_outputs = []

    # Get parallel scene processing setting (default: 4 scenes in parallel)
    parallel_scenes = int(params.get("parallel_scenes", 4))

    # Default for the sequential per-row path (one extraction active at a time).
    # The threaded stage-by-stage branch below overrides this to the real fan-out so
    # extract_scenes_to_tiff can budget RAM and avoid headless MemoryErrors.
    params["concurrent_extractions"] = 1
    requested_gpu_slots = int(params.get("gpu_slots_per_device", 1) or 1)
    gpu_auto_tune = str(params.get("gpu_auto_tune", "True")).lower() in ("true", "1", "yes")
    _gpu_dev_raw = str(params.get("gpu_device", "0")).strip("[] ")
    _gpu_dev_fallback = int(_gpu_dev_raw.split(",")[0].strip()) if _gpu_dev_raw else 0
    gpu_devices = resolve_gpu_devices(
        params.get("gpu_devices", params.get("gpu_device", "0")),
        fallback=_gpu_dev_fallback,
        use_gpu=True,
    )
    if gpu_auto_tune and gpu_devices:
        tuned_slots = [
            autotune_gpu_slots_per_device(
                requested_slots=requested_gpu_slots,
                n_workers=parallel_scenes,
                device=dev,
            )
            for dev in gpu_devices
        ]
        gpu_slots_per_device = max(1, min(tuned_slots)) if tuned_slots else requested_gpu_slots
    else:
        gpu_slots_per_device = max(1, requested_gpu_slots)

    gpu_scheduler = GPUDeviceScheduler(
        devices=gpu_devices,
        slots_per_device=gpu_slots_per_device,
        use_gpu=True,
        label="preprocess",
    )

    # STAGE-BY-STAGE PROCESSING: Process ALL scenes through each stage before moving to next
    # This ensures all raw extractions complete before any offset corrections start, etc.
    # This is the correct approach for multi-scene files from same source.

    unique_files = df[path_col].nunique()
    if unique_files == 1 and len(df) > 1:
        # All rows are different scenes from same file - use stage-by-stage processing.
        # This path fans out up to `parallel_scenes` concurrent extract_scenes_to_tiff
        # calls, so advertise that fan-out for RAM budgeting in extract_scenes_to_tiff.
        params["concurrent_extractions"] = min(parallel_scenes, max(1, len(df)))
        logger.info(f"Processing {len(df)} scenes STAGE-BY-STAGE (all scenes complete each stage before next)")
        logger.info(f"  Using {parallel_scenes} parallel workers per stage")
        logger.info(
            "  "
            + format_gpu_runtime_summary(
                use_gpu=True,
                devices=gpu_scheduler.devices,
                slots_per_device=gpu_scheduler.slots_per_device if gpu_scheduler.enabled else None,
                auto_tune=gpu_auto_tune,
            )
        )

        # Collect all rows for batch processing
        all_rows = [(idx, row) for idx, row in df.iterrows()]

        # Define the stages to run
        save_raw = str(params.get("save_raw", "false")).lower() in ("true", "1", "yes")
        align_enabled = str(params.get("align_enabled", "False")).lower() in ("true", "1", "yes")
        stages_to_run = _build_preprocess_stage_list(
            save_raw=save_raw,
            black_reference=black_reference,
            z_attenuation=z_attenuation,
            denoise=denoise,
            align=align_enabled,
        )

        logger.info(f"  Stages to run: {stages_to_run}")

        # Process each stage for ALL scenes before moving to next stage
        for stage_name in stages_to_run:
            _check_preprocess_stop(params)  # issue #242
            logger.info(f"=== STAGE: {stage_name.upper()} - Processing all {len(df)} scenes ===")
            stage_use_gpu = False
            if stage_name == "z_attenuation":
                stage_use_gpu = str(params.get("zatt_use_gpu", "True")).lower() in ("true", "1", "yes")
            elif stage_name == "denoise" and len(df) > 1:
                # Multi-scene: assign each scene to a specific GPU via the
                # scheduler so scenes run on different devices in parallel.
                # Single-scene (timelapse): let the subprocess use ALL GPUs
                # for multi-timepoint parallelism internally.
                stage_use_gpu = True

            if progress_callback:
                progress_callback("preprocessing", 0, len(df), f"Stage: {stage_name}")

            def process_stage_for_row(row_data, current_stage, assigned_device: int | None):
                idx, row = row_data
                # Build per-row params with crop coordinates and channels from CSV row
                row_params = dict(params) if params else {}
                crop_cols = [
                    "crop_z_min",
                    "crop_z_max",
                    "crop_y_min",
                    "crop_y_max",
                    "crop_x_min",
                    "crop_x_max",
                ]
                for col in crop_cols:
                    if col in row.index and pd.notna(row[col]):
                        row_params[col] = int(row[col])

                # Per-row channel selection from CSV
                if "channels" in row.index and bool(pd.notna(row.get("channels"))):
                    ch_val = str(row["channels"]).strip("[] ")
                    if ch_val:
                        row_params["channels_to_process"] = ",".join(c.strip() for c in ch_val.split(",") if c.strip())

                return _process_single_stage(
                    row=row,
                    path_col=path_col,
                    output_dir=output_dir,
                    params=row_params,
                    stage=current_stage,
                    black_reference=black_reference,
                    black_reference_mode=black_reference_mode,
                    black_reference_offset=black_reference_offset,
                    black_reference_path=black_reference_path,
                    z_attenuation=z_attenuation,
                    z_attenuation_model=z_attenuation_model,
                    denoise=denoise,
                    denoise_model=denoise_model,
                    gpu_device=assigned_device,
                )

            # Denoise batching: group all scenes per GPU into single subprocess calls
            if stage_name == "denoise" and len(df) > 1:
                from bfs2.utils.path_utils import scene_stem

                from .crop import get_crop_suffix, get_output_folder_name_with_crop
                from .denoise import denoise_cp3_batched
                from .denoise_contrast import extract_row_const_ch

                # Collect all scene entries from all rows
                all_scene_entries: list[dict] = []
                for _, row in df.iterrows():
                    row_params_dn = dict(params) if params else {}
                    if "channels" in row.index and bool(pd.notna(row.get("channels"))):
                        ch_val = str(row["channels"]).strip("[] ")
                        if ch_val:
                            row_params_dn["channels_to_process"] = ",".join(
                                c.strip() for c in ch_val.split(",") if c.strip()
                            )
                    # Re-inject after this row's channel override so the batched
                    # denoise call still covers both nuclei channels.
                    _ensure_dual_nuclei_stage_channels(row_params_dn)

                    file_path_dn = row[path_col]
                    file_stem_dn = scene_stem(str(file_path_dn))

                    file_scene_dn = None
                    for col_name in ["scene_index", "scenes", "scene"]:
                        if col_name in row.index and bool(pd.notna(row.get(col_name))):
                            file_scene_dn = str(int(row[col_name]) if col_name == "scene_index" else row[col_name])
                            break

                    # Determine input/output dirs (same logic as _process_single_stage denoise)
                    from bfs2.utils.folder_naming import INPUT_SOURCE_TO_FOLDER as _IS_TO_F

                    suffix_dn = get_crop_suffix(row_params_dn)
                    if z_attenuation:
                        if black_reference and black_reference_mode == "offset":
                            dn_input_base = "FixedOffsetCorrected_AttenuationCorrected"
                        elif black_reference and black_reference_mode == "image":
                            dn_input_base = "BROffsetCorrected_AttenuationCorrected"
                        else:
                            dn_input_base = "Raw_AttenuationCorrected"
                    else:
                        if black_reference and black_reference_mode == "offset":
                            dn_input_base = "FixedOffsetCorrected"
                        elif black_reference and black_reference_mode == "image":
                            dn_input_base = "BROffsetCorrected"
                        else:
                            dn_input_base = "Raw"
                    dn_output_base = f"{dn_input_base}_Denoised"

                    input_folder_dn = get_output_folder_name_with_crop(dn_input_base, row_params_dn)
                    output_folder_dn = get_output_folder_name_with_crop(dn_output_base, row_params_dn)
                    input_dir_dn = output_dir / input_folder_dn
                    output_dir_dn = output_dir / output_folder_dn

                    # Honor explicit denoise_input_source override so multi-row
                    # CSV runs respect the user's selection and name the output
                    # folder after the actual input (not the auto-detected one).
                    dn_input_source = row_params_dn.get("denoise_input_source", "auto")
                    if dn_input_source and dn_input_source != "auto":
                        override_path = None
                        if dn_input_source in _IS_TO_F:
                            override_path = output_dir / f"{_IS_TO_F[dn_input_source]}{suffix_dn}"
                        elif dn_input_source == "custom":
                            custom_path = row_params_dn.get("denoise_input_path", "") or row_params_dn.get(
                                "denoise_custom_input_path", ""
                            )
                            if custom_path:
                                override_path = Path(custom_path)

                        if override_path is not None and override_path.exists():
                            input_dir_dn = override_path
                            src = override_path.name.lower()
                            if "fixedoffsetcorrected_attenuationcorrected" in src:
                                dn_input_base = "FixedOffsetCorrected_AttenuationCorrected"
                            elif (
                                "broffsetcorrected_attenuationcorrected" in src
                                or "brcorrected_attenuationcorrected" in src
                            ):
                                dn_input_base = "BROffsetCorrected_AttenuationCorrected"
                            elif "raw_attenuationcorrected" in src:
                                dn_input_base = "Raw_AttenuationCorrected"
                            elif "fixedoffsetcorrected" in src:
                                dn_input_base = "FixedOffsetCorrected"
                            elif "broffsetcorrected" in src or "brcorrected" in src:
                                dn_input_base = "BROffsetCorrected"
                            else:
                                dn_input_base = "Raw"
                            dn_output_base = f"{dn_input_base}_Denoised"
                            output_folder_dn = get_output_folder_name_with_crop(dn_output_base, row_params_dn)
                            output_dir_dn = output_dir / output_folder_dn
                            logger.info(
                                f"[denoise batch] Input source override: {dn_input_source} -> {override_path.name}"
                            )
                        else:
                            logger.warning(
                                f"[denoise batch] Input source '{dn_input_source}' not found at {override_path}, "
                                f"using auto-detected {input_dir_dn.name}"
                            )

                    # Find scene subdir
                    scene_idx_dn = int(file_scene_dn) if file_scene_dn else None
                    expected_suffix = f"_S{scene_idx_dn}" if scene_idx_dn is not None else ""
                    scene_dir_candidates = (
                        [
                            d
                            for d in input_dir_dn.iterdir()
                            if d.is_dir() and d.name.startswith(file_stem_dn) and d.name.endswith(expected_suffix)
                        ]
                        if input_dir_dn.exists()
                        else []
                    )

                    # Per-position const_ch columns for THIS row (empty in plate mode).
                    row_const_ch_dn = extract_row_const_ch(row)
                    for scene_dir_dn in scene_dir_candidates:
                        all_scene_entries.append(
                            {
                                "raw_path": str(scene_dir_dn),
                                "output_dir": str(output_dir_dn / scene_dir_dn.name),
                                "scene_idx": scene_idx_dn,
                                "const_ch_row": row_const_ch_dn,
                            }
                        )

                # Group scenes by GPU assignment (round-robin)
                from .raw_extraction import staged_timepoint_window

                # One source file for every row here (the stage-by-stage condition).
                denoise_params_batch = _params_for_staged_input(
                    dict(params) if params else {}, staged_timepoint_window(df[path_col].iloc[0], params or {})
                )
                denoise_params_batch["denoise_model"] = denoise_model
                cp3_python_batch = params.get("cp3_python", "")
                cp3_env_batch = params.get("cp3_env_name", "bfs2-cp3")

                if len(gpu_devices) >= 2:
                    # Split scenes across GPUs
                    per_gpu: dict[int, list[dict]] = {d: [] for d in gpu_devices}
                    for i, entry in enumerate(all_scene_entries):
                        dev = gpu_devices[i % len(gpu_devices)]
                        per_gpu[dev].append(entry)

                    logger.info(
                        f"[denoise batch] {len(all_scene_entries)} scenes across {len(gpu_devices)} GPUs: "
                        + ", ".join(f"GPU{d}={len(entries)}" for d, entries in per_gpu.items())
                    )

                    from concurrent.futures import ThreadPoolExecutor, as_completed

                    with ThreadPoolExecutor(max_workers=len(gpu_devices)) as ex:
                        batch_futures = {}
                        for dev, entries in per_gpu.items():
                            if entries:
                                batch_futures[
                                    ex.submit(
                                        denoise_cp3_batched,
                                        scene_entries=entries,
                                        params=denoise_params_batch,
                                        cp3_python=cp3_python_batch if cp3_python_batch else None,
                                        cp3_env_name=cp3_env_batch,
                                        gpu_device=dev,
                                    )
                                ] = dev
                        for fut in as_completed(batch_futures):
                            dev = batch_futures[fut]
                            try:
                                batch_results = fut.result()
                                for exit_code, out_dir in batch_results:
                                    if exit_code != 0:
                                        logger.error(f"Denoise failed on GPU {dev}: {out_dir}")
                            except Exception as e:
                                logger.error(f"Denoise batch exception on GPU {dev}: {e}")
                else:
                    # Single GPU: batch all scenes
                    denoise_cp3_batched(
                        scene_entries=all_scene_entries,
                        params=denoise_params_batch,
                        cp3_python=cp3_python_batch if cp3_python_batch else None,
                        cp3_env_name=cp3_env_batch,
                        gpu_device=gpu_devices[0] if gpu_devices else None,
                    )

                completed_stage = len(df)
                if progress_callback:
                    progress_callback("preprocessing", completed_stage, len(df), f"Stage {stage_name}: complete")
            else:
                # Non-denoise stages or single-scene denoise: use per-row dispatch
                completed_stage = 0
                with ThreadPoolExecutor(max_workers=parallel_scenes) as executor:
                    futures = {
                        executor.submit(
                            _run_stage_row,
                            process_stage_for_row,
                            row_data,
                            stage_name,
                            stage_use_gpu,
                            gpu_scheduler,
                        ): row_data[0]
                        for row_data in all_rows
                    }

                    for future in as_completed(futures):
                        completed_stage += 1
                        if progress_callback:
                            progress_callback(
                                "preprocessing",
                                completed_stage,
                                len(df),
                                f"Stage {stage_name}: {completed_stage}/{len(df)} scenes",
                            )

                        try:
                            result = future.result()
                            if not result.get("success"):
                                logger.error(f"Stage {stage_name} failed for scene: {result.get('error', 'unknown')}")
                        except Exception as e:
                            logger.error(f"Stage {stage_name} exception: {e}")

            logger.info(f"=== STAGE {stage_name.upper()} COMPLETE: All {len(df)} scenes finished ===")
            stages_run.append(stage_name)

        # Stage 1.5: Label-Free Prediction (runs on Raw extraction output)
        if label_free_enabled:
            import re as _lf_re
            from concurrent.futures import ThreadPoolExecutor, as_completed

            import tifffile

            from .crop import get_crop_suffix as _lf_crop_suffix
            from .label_free_prediction import (
                LabelFreeSettings,
                borrow_lf_model,
                parse_lf_tuning_params,
                preload_lf_models,
                return_lf_model,
            )
            from .label_free_prediction import discover_models as lf_discover_models
            from .label_free_prediction import select_models_to_run as lf_select_models  # pragma: no cover

            _lf_suffix = _lf_crop_suffix(params)

            lf_output = output_dir / f"LabelFree{_lf_suffix}"
            lf_output.mkdir(parents=True, exist_ok=True)

            # Every row here reads one source, so its TIFF layout's z spacing is the run's.
            lf_tuning = parse_lf_tuning_params(params_with_rows_voxel_z_um(params, (row for _, row in df.iterrows())))
            lf_settings = LabelFreeSettings(
                enabled=True,
                backend=label_free_backend,  # type: ignore[arg-type]
                model_dir=Path(label_free_model_dir),
                model_variant=label_free_model_variant,
                roi_size_override=lf_tuning.roi_size_override,
                sw_batch_size=lf_tuning.sw_batch_size,
                overlap=lf_tuning.overlap,
                z_resample_factor=lf_tuning.z_resample_factor,
                temporal_context=lf_tuning.temporal_context,
                tta=lf_tuning.tta,
            )

            lf_models = lf_discover_models(Path(label_free_model_dir), variant=label_free_model_variant)
            lf_selection = str(params.get("lf_models_to_run", "both")).strip().lower()  # pragma: no cover
            lf_models = lf_select_models(lf_models, lf_selection)  # pragma: no cover
            if lf_models:
                # Use the Raw extraction folder as input for label-free
                raw_input_dir = output_dir / f"Raw{_lf_suffix}"
                if not raw_input_dir.exists():
                    # Fallback: try Raw_Crop or just Raw
                    for candidate in [output_dir / "Raw_Crop", output_dir / "Raw"]:
                        if candidate.exists():
                            raw_input_dir = candidate
                            break

                # GPU scheduling setup
                from bfs2.utils.gpu_scheduler import (
                    GPUDeviceScheduler as _LF_GPUScheduler,
                )
                from bfs2.utils.gpu_scheduler import (
                    autotune_gpu_slots_per_device as _lf_autotune,
                )
                from bfs2.utils.gpu_scheduler import (
                    resolve_gpu_devices as _lf_resolve,
                )

                lf_use_gpu = str(params.get("use_gpu", params.get("gpu", "true"))).lower() in ("true", "1", "yes")
                lf_gpu_devices = _lf_resolve(
                    params.get(
                        "gpu_devices",
                        params.get("gpu_device", params.get("seg_gpu_devices", params.get("seg_gpu_device", "0"))),
                    ),
                    fallback=0,
                    use_gpu=lf_use_gpu,
                )
                lf_requested_slots = int(params.get("gpu_slots_per_device", params.get("seg_gpu_slots_per_device", 1)))
                lf_auto_tune = str(params.get("gpu_auto_tune", params.get("seg_gpu_auto_tune", "True"))).lower() in (
                    "true",
                    "1",
                    "yes",
                )

                lf_slots = lf_requested_slots
                if lf_auto_tune and lf_gpu_devices:
                    tuned = [
                        _lf_autotune(requested_slots=lf_requested_slots, n_workers=1, device=dev, vram_per_slot_gb=3.0)
                        for dev in lf_gpu_devices
                    ]
                    if tuned:
                        lf_slots = max(1, min(tuned))

                lf_scheduler = _LF_GPUScheduler(
                    devices=lf_gpu_devices,
                    slots_per_device=lf_slots,
                    use_gpu=lf_use_gpu,
                    label="label_free_prediction",
                )

                bf_channel_idx = _require_lf_bf_channel(params)
                lf_model_pool = preload_lf_models(
                    settings=lf_settings,
                    devices=lf_gpu_devices,
                    slots_per_device=lf_slots,
                    models_to_run=lf_selection,  # pragma: no cover
                )

                n_real_channels = int(params.get("channel_count", 1))
                LF_MODEL_INDEX = {"nuclei": 0, "cell": 1}
                lf_rescale_mode = str(params.get("lf_rescale_mode", "dynamic")).strip().lower()
                lf_const_thresholds: dict[int, tuple[float, float]] = {}
                if lf_rescale_mode == "constant":
                    for _mname, model_idx in LF_MODEL_INDEX.items():
                        out_min = float(params.get(f"lf_ch{model_idx}_out_min", 0.0))
                        out_max = float(params.get(f"lf_ch{model_idx}_out_max", 1.0))
                        lf_const_thresholds[model_idx] = (out_min, out_max)
                    logger.info(f"Label-free constant rescaling: {lf_const_thresholds}")

                # Discover scene dirs in raw input, filtered to selected scenes from CSV
                scene_subdirs = _filter_scene_subdirs(raw_input_dir, _lf_selected_scene_names(df, path_col))

                # Parse timepoint range for filtering. raw_input_dir is the staged copy, whose
                # files carry their source's own T numbers; map the window when there is one source.
                from .raw_extraction import staged_timepoint_window

                lf_window = (
                    staged_timepoint_window(df[path_col].iloc[0], params) if df[path_col].nunique() == 1 else None
                )
                lf_tp_range = _params_for_staged_input(params, lf_window).get("tp_range", "")
                lf_tp_min, lf_tp_max = None, None
                if lf_tp_range and str(lf_tp_range).strip():
                    try:
                        parts = str(lf_tp_range).split("-")
                        lf_tp_min = int(parts[0])
                        lf_tp_max = int(parts[1]) if len(parts) > 1 else lf_tp_min
                    except (ValueError, IndexError):
                        pass

                def _lf_tp_in_range(tiff_path: Path) -> bool:
                    """Check if a TIFF's timepoint is within the requested range."""
                    if lf_tp_min is None:
                        return True
                    m = _lf_re.search(r"_T(\d+)", tiff_path.name)
                    if not m:
                        return True
                    tp = int(m.group(1))
                    return lf_tp_min <= tp <= (lf_tp_max if lf_tp_max is not None else tp)

                lf_work_items: list[tuple[Path, Path, Path]] = []
                # Brightfield file -> the frames t-k..t+k it is predicted from (temporal context k > 0).
                lf_context: dict[Path, list[Path]] = {}
                from bfs2.utils.path_utils import scene_stem

                # Scene-folder stem -> its source, which says how many timepoints a windowed scene has.
                lf_sources = {scene_stem(str(p)): str(p) for p in df[path_col].dropna().unique()}
                for scene_dir in scene_subdirs:
                    scene_out = lf_output / scene_dir.name
                    scene_out.mkdir(parents=True, exist_ok=True)

                    bf_pattern = f"_C{bf_channel_idx}_"
                    bf_tiffs = sorted(f for f in scene_dir.glob("*.tif") if bf_pattern in f.name)
                    if not bf_tiffs:
                        bf_tiffs = sorted(scene_dir.glob(f"*C{bf_channel_idx}*.tif"))
                    scene_frames = bf_tiffs  # the whole series: whether it has one timepoint, and the frames to read

                    # Filter by timepoint range
                    if lf_tp_min is not None:
                        bf_tiffs = [f for f in bf_tiffs if _lf_tp_in_range(f)]

                    if bf_tiffs:
                        if lf_settings.temporal_context:
                            lf_context.update(
                                temporal_context_paths(
                                    bf_tiffs,
                                    lf_settings.temporal_context,
                                    scene_frames,
                                    window=None if lf_tp_min is None else (lf_tp_min, lf_tp_max or lf_tp_min),
                                    source_timepoints=_lf_source_timepoints(
                                        lf_sources.get(_SCENE_DIR_RE.sub("", scene_dir.name)), params
                                    ),
                                )
                            )
                            warn_window_edges(lf_tp_range, lf_settings.temporal_context)
                        for bf_tiff in bf_tiffs:
                            lf_work_items.append((scene_dir, scene_out, bf_tiff))
                    else:
                        logger.warning(
                            f"No brightfield TIFFs matching C{bf_channel_idx} in {scene_dir}. "
                            f"Verify bf_channel_index={bf_channel_idx} is correct."
                        )

                def _process_lf_file_batch(scene_dir: Path, scene_out: Path, bf_tiff: Path) -> tuple[str, bool, str]:
                    # Collect (partial_path, final_path) pairs so we can commit
                    # them atomically after every model succeeds, or delete
                    # them if any model fails. This guarantees the on-disk
                    # invariant that downstream segmentation relies on: for
                    # any timepoint, either every LF model output exists or
                    # none do — never a half-written pair that would desync
                    # the nuclei/cyto file lists.
                    partials: list[tuple[Path, Path]] = []
                    try:
                        # Skip if all expected outputs already exist
                        tp_match_pre = _lf_re.search(r"_T(\d+)", bf_tiff.name)
                        tp_str_pre = tp_match_pre.group(0) if tp_match_pre else "_T0001"
                        if outputs_are_current(
                            (
                                scene_out
                                / f"{scene_dir.name}_C{n_real_channels + LF_MODEL_INDEX.get(mn, 0)}{tp_str_pre}.tif"
                                for mn in lf_models
                            ),
                            lf_context.get(bf_tiff, ()),
                        ):
                            logger.info(f"Label-free outputs already exist for {bf_tiff.name}, skipping.")
                            return (bf_tiff.name, True, "")

                        bf_stack = read_brightfield_input(bf_tiff, lf_context, tifffile.imread)
                        logger.info(f"Label-free prediction on {bf_tiff.name}, shape={bf_stack.shape}")

                        tp_match = _lf_re.search(r"_T(\d+)", bf_tiff.name)
                        tp_str = tp_match.group(0) if tp_match else "_T0001"

                        use_float = lf_rescale_mode == "constant"
                        dev = lf_scheduler.next_device()
                        with lf_scheduler.acquire(dev):
                            for model_name in lf_models:
                                predictor = borrow_lf_model(lf_model_pool, model_name, dev)
                                if predictor is None:
                                    raise RuntimeError(_lf_empty_pool_error(model_name, dev))  # pragma: no cover
                                try:
                                    volume = predictor.predict(bf_stack, return_float=use_float)
                                finally:
                                    return_lf_model(lf_model_pool, model_name, dev, predictor)

                                lf_offset = LF_MODEL_INDEX.get(model_name, 0)

                                # Apply constant rescaling if enabled
                                if use_float and lf_offset in lf_const_thresholds:
                                    from bfs2.preprocessing.label_free_prediction import LabelFreePredictor

                                    out_min, out_max = lf_const_thresholds[lf_offset]
                                    volume = LabelFreePredictor.rescale_float_to_uint16(volume, out_min, out_max)

                                virtual_ch = n_real_channels + lf_offset
                                out_name = f"{scene_dir.name}_C{virtual_ch}{tp_str}.tif"
                                final_path = scene_out / out_name
                                partial_path = final_path.with_suffix(".partial.tif")
                                tifffile.imwrite(
                                    win_safe_path(partial_path),
                                    volume,
                                    bigtiff=True,
                                    compression="zstd",
                                    compressionargs={"level": 3},
                                    metadata={"axes": "ZYX", **context_metadata(lf_context.get(bf_tiff, ()))},
                                )
                                partials.append((partial_path, final_path))
                                logger.info(
                                    f"Wrote partial synthetic {model_name} (C{virtual_ch}): {partial_path.name}"
                                )

                        # All models succeeded — commit atomically.
                        _commit_atomic_outputs(partials)
                        for _, final_path in partials:
                            logger.info(f"Committed synthetic output: {final_path}")
                        return (bf_tiff.name, True, "")
                    except Exception as e:
                        # Any partial writes made before the failure are orphans;
                        # remove them so the scene directory never contains a
                        # half-written timepoint.
                        _cleanup_partial_outputs(partials)
                        logger.error(f"Label-free prediction failed for {bf_tiff.name}: {e}")
                        return (bf_tiff.name, False, str(e))

                n_gpus = len(lf_gpu_devices) if lf_use_gpu else 1
                n_workers = max(1, lf_slots * n_gpus) if len(lf_work_items) > 1 else 1
                lf_failed = []

                logger.info(
                    f"Label-free prediction: {len(lf_work_items)} file(s) with "
                    f"{n_workers} workers ({lf_slots} slots/GPU) on {n_gpus} GPU(s), input={raw_input_dir}"
                )

                if n_workers > 1 and len(lf_work_items) > 1:
                    with ThreadPoolExecutor(max_workers=n_workers) as executor:
                        futures = {
                            executor.submit(_process_lf_file_batch, sd, so, bf): bf.name for sd, so, bf in lf_work_items
                        }
                        for future in as_completed(futures):
                            fname, success, err = future.result()
                            if not success:
                                lf_failed.append((fname, err))
                else:
                    for sd, so, bf in lf_work_items:
                        fname, success, err = _process_lf_file_batch(sd, so, bf)
                        if not success:
                            lf_failed.append((fname, err))

                if lf_failed:  # pragma: no cover
                    for fname, err in lf_failed:
                        logger.error(f"Label-free prediction failed: {fname}: {err}")
                    raise RuntimeError(
                        f"Label-free prediction failed for {len(lf_failed)} file(s); first error: {lf_failed[0][1]}"
                    )

                if "nuclei" in lf_models:
                    params["lf_nuclei_channel_index"] = str(n_real_channels)
                if "cell" in lf_models:
                    params["lf_cell_channel_index"] = str(n_real_channels + 1)
                _release_label_free_resources(lf_model_pool, lf_scheduler)
                del lf_model_pool
                del lf_scheduler

                stages_run.append("label_free_prediction")
            else:
                raise FileNotFoundError(
                    f"Label-free prediction enabled but no models found in {label_free_model_dir}. "
                    f"Place config.yaml + model.ckpt in {label_free_model_dir}/nuclei/ "
                    f"and/or {label_free_model_dir}/cell/. "
                    f"If files exist but are symlinks, replace them with actual checkpoint files."
                )

        # Collect final outputs
        from .crop import get_crop_suffix, get_output_folder_name_with_crop

        suffix = get_crop_suffix(params)

        # Determine final output folder based on enabled stages.
        # When a user-provided input_source override was honored upstream, the
        # final folder must reflect that same chain (e.g. BROffsetCorrected_*)
        # or the pipeline reports Raw_* while the stage actually wrote elsewhere.
        if denoise:
            if z_attenuation:
                if black_reference and black_reference_mode == "offset":
                    auto_base = "FixedOffsetCorrected_AttenuationCorrected"
                elif black_reference and black_reference_mode == "image":
                    auto_base = "BROffsetCorrected_AttenuationCorrected"
                else:
                    auto_base = "Raw_AttenuationCorrected"
                # Denoise may override to a non-attenuation source; use that if set.
                dn_src = (params or {}).get("denoise_input_source", "auto")
                input_base = _base_from_source(dn_src, auto_base, _custom_denoise_path(params))
                base = f"{input_base}_Denoised"
            else:
                if black_reference and black_reference_mode == "offset":
                    auto_base = "FixedOffsetCorrected"
                elif black_reference and black_reference_mode == "image":
                    auto_base = "BROffsetCorrected"
                else:
                    auto_base = "Raw"
                dn_src = (params or {}).get("denoise_input_source", "auto")
                input_base = _base_from_source(dn_src, auto_base, _custom_denoise_path(params))
                base = f"{input_base}_Denoised"
            final_folder = get_output_folder_name_with_crop(base, params)
        elif z_attenuation:
            if black_reference and black_reference_mode == "offset":
                auto_base = "FixedOffsetCorrected_AttenuationCorrected"
            elif black_reference and black_reference_mode == "image":
                auto_base = "BROffsetCorrected_AttenuationCorrected"
            else:
                auto_base = "Raw_AttenuationCorrected"
            za_src = (params or {}).get("zatt_input_source", "auto")
            # zatt override names the upstream folder; append the attenuation suffix.
            upstream_base = _base_from_source(za_src, auto_base.replace("_AttenuationCorrected", ""))
            if za_src and za_src != "auto":
                base = f"{upstream_base}_AttenuationCorrected"
            else:
                base = auto_base
            final_folder = get_output_folder_name_with_crop(base, params)
        elif black_reference and black_reference_mode == "offset":
            final_folder = f"FixedOffsetCorrected{suffix}"
        elif black_reference and black_reference_mode == "image":
            final_folder = f"BROffsetCorrected{suffix}"
        else:
            final_folder = f"Raw{suffix}"

        final_output = output_dir / final_folder

        # Issue #234: don't claim success if an enabled stage never ran. The
        # batch path previously hard-coded success=True, so a silently-skipped
        # stage (notably label_free_prediction) was reported as a clean run.
        success, skipped = _batch_success(stages_to_run, label_free_enabled, stages_run)  # pragma: no cover
        if skipped:  # pragma: no cover - only on a real failing batch run
            logger.error(
                f"Preprocessing reported incomplete: enabled stage(s) {skipped} did not run "
                f"(stages_run={stages_run}). Check the logs above for the failing stage."
            )

        # Dual nuclei merge runs on the final stage output, after every scene
        # finished every stage (the stage-by-stage path never touches
        # _process_single_raw_file, so it must merge here itself).
        merged_idx, merge_method = _run_dual_nuclei_merge(final_output, params, stages_run)

        batch_result: dict[str, Any] = {
            "output_dir": final_output,
            "stages_run": stages_run,
            "channels_processed": [],
            "success": success,
            "files_processed": len(df),
        }
        if merged_idx is not None:
            batch_result["merged_nuclei_channel_index"] = merged_idx
            batch_result["nuclei_merge_method"] = merge_method
        return batch_result

    # Multi-file processing: each row is an independent source file, so one
    # file's failure (e.g. a missing CP3 denoise environment) must not abort the
    # remaining files. This mirrors the resilient stage-by-stage path above,
    # which already logs per-row errors and continues.
    #
    # `parallel_scenes` fans this loop out across FILES. It used to apply only to
    # the stage-by-stage branch above (`unique_files == 1`), so for the common
    # plate layout — many files, one scene each — the Performance-tab slider was
    # inert and every downstream autotuner saw one file's worth of work and sized
    # itself to 1: "Reduced gpu_slots 5 -> 1 (only 1 tasks per GPU across 1
    # scene(s))" and "devices=[0, 1] x 1 slot(s)/device". Widening the fan-out
    # here is what lets those autotuners scale, so no per-stage change is needed.
    failed_files: list[tuple[str, str]] = []
    row_merged_idx: int | None = None
    row_merge_method: str | None = None

    rows = list(df.iterrows())
    row_workers = max(1, min(int(params.get("parallel_scenes", 4) or 1), len(rows)))

    def _run_row(row_data: tuple[Any, Any]) -> tuple[Any, Any, dict[str, Any] | None, str | None]:
        """Process one row; return (idx, row, result, error) without raising."""
        run_idx, run_row = row_data
        try:
            # A private copy per row: these run concurrently and nothing may
            # observe another row's channel/crop overrides.
            row_params = dict(params) if params else {}
            if row_workers > 1:
                # Split the inner budget across the outer fan-out, so N rows do
                # not each claim the whole cpu_workers allowance and spawn
                # N * cpu_workers live threads. Same reasoning as the
                # stage-by-stage branch's plan_inner_workers call.
                row_params["concurrent_extractions"] = row_workers
                row_params["cpu_workers"] = str(
                    plan_inner_workers(row_workers, int(row_params.get("cpu_workers", 8) or 8))
                )
            return (
                run_idx,
                run_row,
                _process_csv_row(
                    row=run_row,
                    path_col=path_col,
                    output_dir=output_dir,
                    params=row_params,
                    black_reference=black_reference,
                    black_reference_mode=black_reference_mode,
                    black_reference_offset=black_reference_offset,
                    black_reference_path=black_reference_path,
                    z_attenuation=z_attenuation,
                    z_attenuation_model=z_attenuation_model,
                    denoise=denoise,
                    denoise_model=denoise_model,
                    label_free_enabled=label_free_enabled,
                    label_free_backend=label_free_backend,
                    label_free_model_dir=label_free_model_dir,
                    label_free_model_variant=label_free_model_variant,
                ),
                None,
            )
        except StopProcessing:
            # A stop is not a per-row failure. _process_csv_row polls
            # _check_preprocess_stop deep inside its stages, and swallowing that
            # here logged the abort as "File failed" for every running row while
            # the batch carried on until the outer poll noticed.
            raise
        except Exception as e:  # noqa: BLE001 — reported per row, never fatal
            return (run_idx, run_row, None, str(e))

    def _collect(idx: Any, done_row: Any, result: dict[str, Any] | None, error: str | None) -> None:
        """Fold one row's outcome into the batch totals (caller-serialized)."""
        nonlocal stages_run, row_merged_idx, row_merge_method
        file_path = done_row[path_col]
        if error is not None:
            logger.error(
                f"File failed, continuing with remaining files ({len(failed_files) + 1}/{len(rows)}): "
                f"{Path(str(file_path)).name}: {error}"
            )
            failed_files.append((str(file_path), error))
            return
        assert result is not None
        if result.get("success"):
            all_outputs.append(result.get("output_dir"))
            stages_run = result.get("stages_run", [])
            # Every row merges into the same synthetic channel index, so the last
            # successful row's value describes the whole batch.
            if result.get("merged_nuclei_channel_index") is not None:
                row_merged_idx = int(result["merged_nuclei_channel_index"])
                row_merge_method = result.get("nuclei_merge_method")
        else:
            failed_files.append((str(file_path), str(result.get("error", "unknown error"))))

    if row_workers > 1:
        logger.info(f"Processing {len(rows)} file(s) with {row_workers} parallel worker(s) (parallel_scenes)")
        from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

        stop_requested = False
        with ThreadPoolExecutor(max_workers=row_workers, thread_name_prefix="preprocess_row") as pool:
            futures = {pool.submit(_run_row, rd): rd for rd in rows}
            done_count = 0
            outstanding = set(futures)
            # Bounded waits rather than `for fut in as_completed(...)`: that call
            # blocks until a row finishes, so with long-running rows the stop
            # check below would not run for minutes at a time — issue #242's
            # Stop button was dead for the whole of a parallel preprocess. Polling
            # on a short timeout keeps it responsive without busy-waiting.
            while outstanding:
                finished, outstanding = wait(outstanding, timeout=2.0, return_when=FIRST_COMPLETED)
                # row_fut, not fut: the per-device batch loop earlier in this
                # function binds `fut` to a future returning list[tuple[int, Path]].
                for row_fut in finished:
                    # Annotated explicitly: mypy otherwise infers the element type
                    # from the iterrows() tuple and rejects the string column lookup.
                    done: tuple[Any, Any, dict[str, Any] | None, str | None] = row_fut.result()
                    res_idx, res_row, res_result, res_error = done
                    done_count += 1
                    if progress_callback:
                        progress_callback(
                            "preprocessing", done_count, len(rows), f"Processed {Path(str(res_row[path_col])).name}"
                        )
                    _collect(res_idx, res_row, res_result, res_error)
                if not stop_requested:
                    try:
                        _check_preprocess_stop(params)
                    except Exception:
                        # Rows already running finish; nothing queued is started.
                        stop_requested = True
                        for pending in outstanding:
                            pending.cancel()
                        raise
    else:
        for done_so_far, row_data in enumerate(rows, start=1):
            _check_preprocess_stop(params)  # issue #242 — abort before the next file
            seq_row = row_data[1]
            if progress_callback:
                progress_callback(
                    "preprocessing", done_so_far, len(rows), f"Processing {Path(str(seq_row[path_col])).name}"
                )
            _collect(*_run_row(row_data))

    if failed_files:
        logger.warning(f"{len(failed_files)} of {len(df)} file(s) failed during preprocessing:")
        for fp, err in failed_files:
            logger.warning(f"  {Path(fp).name}: {err}")

    seq_result: dict[str, Any] = {
        "output_dir": output_dir,
        "stages_run": stages_run,
        "channels_processed": [],
        "success": len(all_outputs) > 0,
        "files_processed": len(all_outputs),
        "failed_files": failed_files,
    }
    if row_merged_idx is not None:
        seq_result["merged_nuclei_channel_index"] = row_merged_idx
        seq_result["nuclei_merge_method"] = row_merge_method
    return seq_result


def _run_stage_row(
    stage_fn,
    row_data,
    stage_name: str,
    stage_use_gpu: bool,
    gpu_scheduler: GPUDeviceScheduler,
):
    """Execute one stage row with optional GPU slot + device assignment."""
    if stage_use_gpu and gpu_scheduler.enabled:
        assigned_device = gpu_scheduler.next_device()
        with gpu_scheduler.acquire(assigned_device) as active_device:
            return stage_fn(row_data, stage_name, active_device)
    return stage_fn(row_data, stage_name, None)


def _require_lf_bf_channel(params: dict | None) -> int:
    """Return ``bf_channel_index`` as an int, or raise if it is unset or negative.

    Called before the label-free models are pre-loaded: loading them can include a
    multi-minute TensorRT engine build, which a missing channel would otherwise waste.
    """
    raw = params.get("bf_channel_index") if params else None
    if raw is None or str(raw).strip() == "":
        raise ValueError(
            "Brightfield channel index (bf_channel_index) is not set. "
            "Please set it in Load Data → Channel Specification → Brightfield Channel "
            "before running label-free prediction."
        )
    channel = int(raw)
    if channel < 0:
        # A negative index would silently select a channel counted from the end.
        raise ValueError(
            f"Brightfield channel index (bf_channel_index) is {channel}; it must be 0 or greater. "
            "Set it in Load Data → Channel Specification → Brightfield Channel."
        )
    return channel


def _ensure_label_free_bf_channel(params: dict, label_free_enabled: bool) -> None:
    """Keep the brightfield channel in ``channels_to_process`` when label-free is on.

    Staging honors ``channels_to_process``, so a selection of only the
    fluorescence channels drops the brightfield TIFFs that label-free
    prediction reads — and the stage then fails with "no brightfield TIFFs
    found". Mirrors :func:`_ensure_dual_nuclei_stage_channels`. In place; no-op
    when label-free is off, the index is unset, or the list is empty/``all``.
    """
    if not label_free_enabled:
        return
    raw = params.get("bf_channel_index")
    if raw in (None, "", "None"):
        return
    try:
        bf_idx = int(raw)
    except (TypeError, ValueError):
        return
    if bf_idx < 0:
        return

    current = str(params.get("channels_to_process", "")).strip()
    if not current or current.lower() == "all":
        return
    try:
        existing = {int(x.strip()) for x in current.split(",") if x.strip()}
    except ValueError:
        # Unparseable — leave untouched, user edited manually.
        return
    if bf_idx in existing:
        return
    params["channels_to_process"] = ",".join(str(i) for i in sorted(existing | {bf_idx}))
    logger.info(
        f"[label-free] Auto-included brightfield channel {bf_idx} in channels_to_process "
        f"(was: {current}, now: {params['channels_to_process']})"
    )


def _ensure_dual_nuclei_stage_channels(params: dict) -> None:
    """When dual nuclei merge is enabled, force both nuclei channels into every
    channel list so neither is accidentally excluded from preprocessing.

    Covers ``channels_to_process`` (which gates raw extraction — a filelist row
    selecting only the primary channel would otherwise leave the merge with
    nothing to combine) as well as the per-stage lists. Must therefore run AFTER
    any per-row override of ``channels_to_process``, not only once per batch.

    Operates in place on ``params``. No-op unless ``dual_nuclei_channels`` reads
    two nuclei channels (the reading the merge and the preflight share), or when
    the list is empty / ``all`` / unparseable (notably the ``none`` sentinel,
    which means "process no channels"). Lists are read with extraction's rule
    (``parse_channel_filter``), which the preflight shares, so ``[0, 3]`` is
    expanded like ``0,3``.
    """
    from bfs2.config.params_io import dual_nuclei_channels, parse_channel_filter

    channels = dual_nuclei_channels(params)
    if channels is None:
        return

    required = set(channels)
    for key in ("channels_to_process", "blackref_channels", "zatt_channels", "denoise_channels"):
        current = str(params.get(key, "")).strip()
        existing = parse_channel_filter(current)
        # None is empty / all / unparseable (user edited manually), set() the "none" sentinel.
        if not existing:
            continue
        # A bracketed list is rewritten even when it holds both: the preflight reads "[0, 1]" as a
        # list, and the denoise parsers read only the bare form ("0,1").
        bracketed = "[" in current or "]" in current
        if required.issubset(existing) and not bracketed:
            continue
        merged = sorted(existing | required)
        params[key] = ",".join(str(i) for i in merged)
        if not required.issubset(existing):
            logger.info(
                f"[dual-nuclei] Auto-included nuclei channels {sorted(required)} "
                f"in {key} (was: {current}, now: {params[key]})"
            )


def _run_dual_nuclei_merge(
    final_output: Path,
    params: dict,
    stages_run: list[str],
) -> tuple[int | None, str | None]:
    """Merge both nuclei channels into a synthetic channel under ``final_output``.

    Runs after every other preprocessing stage so the merge combines fully
    corrected/denoised data. Appends ``"dual_nuclei_merge"`` to ``stages_run``
    when at least one scene produced merged TIFFs.

    Returns ``(merged_channel_index, method)``, or ``(None, None)`` when the
    feature is disabled, misconfigured, or nothing could be merged.
    """
    from bfs2.config.params_io import dual_nuclei_channels, get_param, resolve_merged_nuclei_channel_index

    if not get_param(params, "nuclei_merge_enabled", False):
        return None, None

    channels = dual_nuclei_channels(params)
    merged_idx = resolve_merged_nuclei_channel_index(params)
    if channels is None or merged_idx is None:
        logger.info(
            "[dual-nuclei] nuclei_merge_enabled but the nuclei channels are not two different channel indices "
            f"(primary={params.get('nuclei_channel_index')!r}, "
            f"secondary={params.get('nuclei_channel_index_secondary')!r}); skipping merge."
        )
        return None, None
    primary_nuc, secondary_nuc = channels

    from bfs2.preprocessing.channel_merger import (
        MergeMethod,
        iter_scene_dirs,
        merge_nuclei_channels,
    )

    valid_methods: dict[str, MergeMethod] = {"sum": "sum", "max": "max", "mean": "mean"}
    method_raw = str(params.get("nuclei_merge_method", "sum")).lower()
    if method_raw not in valid_methods:
        logger.warning(f"Unknown nuclei_merge_method '{method_raw}', falling back to 'sum'")
    method: MergeMethod = valid_methods.get(method_raw, "sum")

    logger.info(
        f"[dual-nuclei] Merging C{primary_nuc} + C{secondary_nuc} -> C{merged_idx} (method={method}) in {final_output}"
    )

    scene_dirs = iter_scene_dirs(final_output)
    if not scene_dirs:
        logger.warning(f"[dual-nuclei] No scene directories or TIFFs found in {final_output}; skipping merge.")
        return None, None

    merged_any = False
    for scene_dir in scene_dirs:
        try:
            written = merge_nuclei_channels(
                scene_dir=scene_dir,
                primary_channel_idx=primary_nuc,
                secondary_channel_idx=secondary_nuc,
                merged_channel_idx=merged_idx,
                method=method,
            )
            if written:
                merged_any = True
                logger.info(f"[dual-nuclei] Wrote {len(written)} merged TIFF(s) in {scene_dir.name}")
        except ValueError as e:
            logger.error(f"[dual-nuclei] Merge failed for scene {scene_dir.name}: {e}")

    if not merged_any:
        return None, None

    stages_run.append("dual_nuclei_merge")
    return merged_idx, method


def _process_single_raw_file(
    raw_path: str,
    output_dir: Path,
    params: dict,
    black_reference: bool,
    black_reference_mode: str,
    black_reference_offset: int,
    black_reference_path: Path | None,
    z_attenuation: bool,
    z_attenuation_model: str,
    denoise: bool,
    denoise_model: str,
    label_free_enabled: bool = False,
    label_free_backend: str = "tensorrt",
    label_free_model_dir: str = "models/labelfree",
    label_free_model_variant: str = "",
    scene_override: str | None = None,
    progress_callback=None,
) -> dict[str, Any]:
    """Process a single raw format file (ND2/CZI/OME-ZARR)."""
    from bfs2.utils.path_utils import scene_stem

    from .crop import get_crop_suffix
    from .raw_extraction import extract_scenes_to_tiff

    # Normalize zarr resolution-level paths (e.g., .zarr/0 → .zarr) for BioImage
    raw_path = get_zarr_parent_if_resolution_level(raw_path)

    stages_run = []

    # Dual nuclei auto-injection: when nuclei_merge_enabled and a secondary
    # nuclei channel is set, ensure BOTH primary and secondary channels appear
    # in every per-stage channel list (blackref/zatt/denoise). This guarantees
    # both channels are preprocessed independently before merging, without
    # requiring the user to manually tick both boxes in each stage's UI.
    _ensure_dual_nuclei_stage_channels(params)

    # Determine scene selection
    scenes = scene_override or params.get("scene", "all")

    # Get the file stem for this specific file - used to identify its scene subdirectories
    file_stem = scene_stem(raw_path)

    logger.debug(f"Processing file {file_stem} with scenes={scenes}")

    # Resolve scenes to a concrete list once so skip checks can validate every
    # expected scene folder rather than just those that happen to exist on disk
    # (which would false-skip after a partial prior run).
    expected_scenes = _resolve_expected_scene_indices(scenes, raw_path, logger)

    # Check if save_raw is enabled
    save_raw = str(params.get("save_raw", "false")).lower() in ("true", "1", "yes")
    suffix = get_crop_suffix(params)

    # Stage 0: Save raw TIFFs if requested (before any corrections)
    # This also serves as the input for subsequent steps to avoid re-downloading
    raw_tiffs_dir = None  # Track where raw TIFFs are saved for reuse
    if save_raw:
        raw_dir = output_dir / f"Raw{suffix}"
        raw_dir.mkdir(parents=True, exist_ok=True)

        # Clean up stale channel files if channels_to_process changed
        _cleanup_stale_channels(raw_dir, file_stem, params, scenes, logger)

        # Skip check verifies every expected (channel, timepoint) TIFF exists and logs the
        # decision (with absolute paths) at INFO level so users can diagnose skip failures.
        skip_raw = str(params.get("raw_skip_if_exists", "True")).lower() in ("true", "1", "yes")
        if skip_raw and _evaluate_scene_skip(
            "save_raw",
            raw_dir,
            file_stem,
            scenes,
            params,
            logger,
            expected_scene_indices=expected_scenes,
        ):
            raw_tiffs_dir = raw_dir  # Raw TIFFs exist, can reuse
        else:
            logger.info(f"Saving raw TIFFs (no correction): {raw_path}")
            extract_scenes_to_tiff(
                raw_path=raw_path,
                output_dir=raw_dir,
                params=params,
                scenes=scenes,
                apply_offset=None,
                br_image=None,
            )
            logger.info(f"Raw TIFFs saved to: {raw_dir}")
            raw_tiffs_dir = raw_dir  # Raw TIFFs now exist

        stages_run.append("save_raw")
        # Record the auto-detected crop box for this position (provenance record;
        # the input file list leaves crop_* blank for headless auto-crop).
        _record_detected_crop(output_dir, file_stem, params)

    # Stage 1: Extract with black reference correction
    if black_reference and black_reference_mode == "offset":
        # Extract with pixel offset subtraction
        extract_dir = output_dir / f"FixedOffsetCorrected{suffix}"
        extract_dir.mkdir(parents=True, exist_ok=True)

        # Skip check verifies every expected channel TIFF exists (using `blackref_channels`
        # if set) and logs the decision at INFO level with the resolved absolute path.
        skip_extract = str(params.get("blackref_skip_if_exists", "True")).lower() in ("true", "1", "yes")
        bp_skip_params = dict(params)
        br_channels_param = params.get("blackref_channels", "")
        if br_channels_param and str(br_channels_param).lower() != "all":
            bp_skip_params["channels_to_process"] = str(br_channels_param)
        ext_skip_triggered = skip_extract and _evaluate_scene_skip(
            "black_reference_offset",
            extract_dir,
            file_stem,
            scenes,
            bp_skip_params,
            logger,
            expected_scene_indices=expected_scenes,
        )

        if ext_skip_triggered:
            pass  # _evaluate_scene_skip already logged the skip
        elif raw_tiffs_dir is not None:
            # Reuse saved raw TIFFs - apply offset by reading and subtracting
            logger.info(f"Applying pixel offset {black_reference_offset} to saved raw TIFFs (avoiding re-download)")
            from .black_reference import apply_fixed_offset_to_tiffs

            # Parse channel selection
            br_channels_to_correct = None
            br_channels_str = params.get("blackref_channels", "all") if params else "all"
            if br_channels_str and str(br_channels_str).lower() != "all":
                try:
                    br_channels_to_correct = {int(x.strip()) for x in str(br_channels_str).split(",") if x.strip()}
                except (ValueError, TypeError):
                    br_channels_to_correct = None

            # Process each scene subfolder - filter to only requested scenes
            # to avoid processing stale folders from previous runs
            all_scene_dirs = [d for d in raw_tiffs_dir.iterdir() if d.is_dir() and d.name.startswith(file_stem)]

            # Filter to only scenes that were requested for processing
            if scenes and scenes.lower() != "all":
                # Parse scene indices from scenes string (e.g., "1" or "0,2,4")
                try:
                    requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                    scene_subdirs = [
                        d for d in all_scene_dirs if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                    ]
                    logger.debug(f"Filtered to {len(scene_subdirs)} scene(s) matching requested: {scenes}")
                except ValueError:
                    # Fall back to all scene dirs if parsing fails
                    scene_subdirs = all_scene_dirs
            else:
                scene_subdirs = all_scene_dirs

            for scene_dir in scene_subdirs:
                _check_preprocess_stop(params)  # issue #242
                scene_out = extract_dir / scene_dir.name
                scene_out.mkdir(parents=True, exist_ok=True)

                apply_fixed_offset_to_tiffs(
                    in_path=str(scene_dir),
                    out_path=str(scene_out),
                    offset_value=black_reference_offset,
                    skip_if_exists=skip_extract,
                    channels_to_correct=br_channels_to_correct,
                    workers=_offset_workers(params),
                )
        else:
            # No saved raw TIFFs - extract directly from source with offset
            logger.info(f"Extracting with pixel offset {black_reference_offset}: {raw_path}")

            extract_scenes_to_tiff(
                raw_path=raw_path,
                output_dir=extract_dir,
                params=params,
                scenes=scenes,
                apply_offset=black_reference_offset,
                br_image=None,
            )

        current_input = extract_dir
        stages_run.append("extraction_with_offset")
    elif black_reference and black_reference_mode == "image":
        # BR image subtraction mode
        br_output = output_dir / f"BROffsetCorrected{suffix}"

        # Skip check verifies every expected channel TIFF exists (using `blackref_channels`
        # if set) and logs the decision at INFO level with the resolved absolute path.
        skip_br = str(params.get("blackref_skip_if_exists", "True")).lower() in ("true", "1", "yes")
        br_skip_params = dict(params)
        br_channels_param = params.get("blackref_channels", "")
        if br_channels_param and str(br_channels_param).lower() != "all":
            br_skip_params["channels_to_process"] = str(br_channels_param)
        br_skip_triggered = skip_br and _evaluate_scene_skip(
            "black_reference_image",
            br_output,
            file_stem,
            scenes,
            br_skip_params,
            logger,
            expected_scene_indices=expected_scenes,
        )

        if br_skip_triggered:
            pass  # _evaluate_scene_skip already logged the skip
        else:
            # Determine input source: reuse saved raw TIFFs or extract new
            if raw_tiffs_dir is not None:
                # Reuse saved raw TIFFs (avoid re-downloading)
                extract_dir = raw_tiffs_dir
                logger.info(f"Using saved raw TIFFs for BR subtraction: {extract_dir}")
            else:
                # No saved raw TIFFs - extract to temp folder
                extract_dir = output_dir / f"Raw_temp{suffix}"
                extract_dir.mkdir(parents=True, exist_ok=True)
                logger.info(f"Extracting raw for BR image subtraction: {raw_path}")

                extract_scenes_to_tiff(
                    raw_path=raw_path,
                    output_dir=extract_dir,
                    params=params,
                    scenes=scenes,
                    apply_offset=None,
                    br_image=None,
                )

            # Apply black reference image subtraction
            from .black_reference import run_black_reference_subtraction

            br_output.mkdir(parents=True, exist_ok=True)

            # Process each scene subfolder for THIS file only
            # Filter to only requested scenes to avoid processing stale folders
            all_scene_dirs = [d for d in extract_dir.iterdir() if d.is_dir() and d.name.startswith(file_stem)]

            # Filter to only scenes that were requested for processing
            if scenes and scenes.lower() != "all":
                try:
                    requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                    scene_subdirs = [
                        d for d in all_scene_dirs if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                    ]
                except ValueError:
                    scene_subdirs = all_scene_dirs
            else:
                scene_subdirs = all_scene_dirs

            for scene_dir in scene_subdirs:
                _check_preprocess_stop(params)  # issue #242
                scene_out = br_output / scene_dir.name
                scene_out.mkdir(parents=True, exist_ok=True)

                # Use explicit BR path if provided, otherwise auto-detect. A remote
                # (http/s3) br_path is read in place by RemoteND2Reader (streamed +
                # median-projected, exactly like a local \\allen BR) — no download.
                # But Path() collapses the URL (https:// -> https:/) and .exists() is
                # False for remote, so un-mangle it and skip the local-file checks.
                from bfs2.io.remote_file_utils import is_remote_url, unmangle_url

                br_manual = None
                br_auto = True
                br_raw = str(black_reference_path) if black_reference_path else ""
                if params and str(params.get("br_path", "")).strip():
                    br_raw = str(params["br_path"]).strip()  # file-list value is never Path()-mangled
                br_raw = unmangle_url(br_raw)

                if br_raw and is_remote_url(br_raw):
                    br_manual = {"C0": br_raw}  # RemoteND2Reader handles the remote read
                    br_auto = False
                elif black_reference_path and black_reference_path.exists():
                    # Local BR: use the file directly, or search a directory for BR files
                    if black_reference_path.is_file():
                        br_manual = {"C0": str(black_reference_path)}
                    else:
                        from .black_reference import find_black_reference_files

                        br_manual = {ch: str(p) for ch, p in find_black_reference_files(black_reference_path).items()}
                    br_auto = False

                # Extract scene_index from folder name for per-scene QC outputs
                scene_match = re.search(r"_S(\d+)$", scene_dir.name)
                scene_idx = int(scene_match.group(1)) if scene_match else 0

                # Build per-scene crop_region from CSV or params
                crop_region = _get_scene_crop_region(scene_idx, params or {}, raw_path, logger, output_dir)

                # Parse channel_name_map for BR channel matching
                channel_name_map = None
                channel_name_map_str = params.get("channel_name_map", "") if params else ""
                if channel_name_map_str:
                    try:
                        channel_name_map = json.loads(channel_name_map_str)
                    except (json.JSONDecodeError, TypeError):
                        channel_name_map = None

                # Parse blackref_channels selection (same pattern as zatt_channels)
                br_channels_to_correct = None
                br_channels_str = params.get("blackref_channels", "all") if params else "all"
                if br_channels_str and str(br_channels_str).lower() != "all":
                    try:
                        br_channels_to_correct = {int(x.strip()) for x in str(br_channels_str).split(",") if x.strip()}
                    except (ValueError, TypeError):
                        br_channels_to_correct = None

                run_black_reference_subtraction(
                    in_path=str(scene_dir),
                    out_path=str(scene_out),
                    br_auto_detect=br_auto,
                    br_manual_paths=br_manual,
                    skip_if_exists=skip_br,
                    # get_param, not params.get: CSV values are strings, so a raw
                    # params.get("...", False) returns "False" -- a non-empty string,
                    # i.e. truthy. The BR QC checkbox has never been able to turn
                    # itself off through this path.
                    save_br_projections=_param_bool(params, "blackref_save_projections", False),
                    qc_per_position=_param_bool(params or {}, "blackref_qc_per_position", False),
                    debug_mode=params.get("debug_mode_preproc", False) if params else False,
                    workers=int(params.get("cpu_workers", 8)) if params else 8,
                    scene_index=scene_idx,
                    crop_region=crop_region,
                    channel_name_map=channel_name_map,
                    channels_to_correct=br_channels_to_correct,
                    params_dict=params,
                )

        current_input = br_output
        stages_run.append("black_reference")
    else:
        # No black reference - just extract raw
        extract_dir = output_dir / f"Raw{suffix}"

        # Skip check verifies every expected (channel, timepoint) TIFF exists and logs the
        # decision (with absolute paths) at INFO level so users can diagnose skip failures.
        # This branch writes Raw{suffix}, so the skip gate is driven by raw_skip_if_exists
        # to match _process_single_stage()'s "extraction" path.
        skip_extract = str(params.get("raw_skip_if_exists", "True")).lower() in ("true", "1", "yes")
        raw_ext_skip = skip_extract and _evaluate_scene_skip(
            "extraction",
            extract_dir,
            file_stem,
            scenes,
            params,
            logger,
            expected_scene_indices=expected_scenes,
        )

        if raw_ext_skip:
            pass  # _evaluate_scene_skip already logged the skip
        else:
            extract_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Extracting raw: {raw_path}")

            extract_scenes_to_tiff(
                raw_path=raw_path,
                output_dir=extract_dir,
                params=params,
                scenes=scenes,
                apply_offset=None,
                br_image=None,
            )
        current_input = extract_dir
        stages_run.append("extraction")

    # Stage 1.5: Label-Free Prediction (multi-GPU parallel)
    logger.info(
        f"Label-free check: enabled={label_free_enabled}, "
        f"type={type(label_free_enabled)}, model_dir={label_free_model_dir}"
    )
    if label_free_enabled:
        import re as _re
        from concurrent.futures import ThreadPoolExecutor, as_completed

        import tifffile

        from .crop import get_crop_suffix as _lf_get_crop_suffix2
        from .label_free_prediction import (
            LabelFreeSettings,
            borrow_lf_model,
            parse_lf_tuning_params,
            preload_lf_models,
            return_lf_model,
        )
        from .label_free_prediction import discover_models as lf_discover_models
        from .label_free_prediction import select_models_to_run as lf_select_models  # pragma: no cover

        _lf_suffix2 = _lf_get_crop_suffix2(params)
        lf_output = output_dir / f"LabelFree{_lf_suffix2}"
        lf_output.mkdir(parents=True, exist_ok=True)

        lf_tuning = parse_lf_tuning_params(params)
        lf_settings = LabelFreeSettings(
            enabled=True,
            backend=label_free_backend,  # type: ignore[arg-type]
            model_dir=Path(label_free_model_dir),
            model_variant=label_free_model_variant,
            roi_size_override=lf_tuning.roi_size_override,
            sw_batch_size=lf_tuning.sw_batch_size,
            overlap=lf_tuning.overlap,
            z_resample_factor=lf_tuning.z_resample_factor,
            temporal_context=lf_tuning.temporal_context,
            tta=lf_tuning.tta,
        )

        lf_models = lf_discover_models(Path(label_free_model_dir), variant=label_free_model_variant)
        lf_selection = str(params.get("lf_models_to_run", "both")).strip().lower()  # pragma: no cover
        lf_models = lf_select_models(lf_models, lf_selection)  # pragma: no cover
        if lf_models:
            # --- GPU scheduling setup (matches segmentation pattern) ---
            from bfs2.utils.gpu_scheduler import (
                GPUDeviceScheduler,
                autotune_gpu_slots_per_device,
                resolve_gpu_devices,
            )

            lf_use_gpu = bool(params.get("use_gpu", params.get("seg_use_gpu", True))) if params else True
            lf_gpu_devices = resolve_gpu_devices(
                params.get(
                    "gpu_devices",
                    params.get("gpu_device", params.get("seg_gpu_devices", params.get("seg_gpu_device", "0"))),
                )
                if params
                else "0",
                fallback=0,
                use_gpu=lf_use_gpu,
            )
            lf_requested_slots = (
                int(params.get("gpu_slots_per_device", params.get("seg_gpu_slots_per_device", 1))) if params else 1
            )
            lf_auto_tune = bool(params.get("gpu_auto_tune", params.get("seg_gpu_auto_tune", True))) if params else True

            lf_slots = lf_requested_slots
            if lf_use_gpu and lf_auto_tune and lf_gpu_devices:
                tuned = [
                    autotune_gpu_slots_per_device(
                        requested_slots=lf_requested_slots,
                        n_workers=1,
                        device=dev,
                        vram_per_slot_gb=3.0,
                    )
                    for dev in lf_gpu_devices
                ]
                if tuned:
                    lf_slots = max(1, min(tuned))

            lf_scheduler = GPUDeviceScheduler(
                devices=lf_gpu_devices,
                slots_per_device=lf_slots,
                use_gpu=lf_use_gpu,
                label="label_free_prediction",
            )

            # --- Pre-load model pool (slots_per_device copies per GPU) ---
            bf_channel_idx = _require_lf_bf_channel(params)
            lf_model_pool = preload_lf_models(
                settings=lf_settings,
                devices=lf_gpu_devices,
                slots_per_device=lf_slots,
                models_to_run=lf_selection,  # pragma: no cover
            )

            # --- Build work items (always use Raw extraction folder as input) ---
            from .crop import get_crop_suffix as _lf_get_crop_suffix

            _lf_suffix = _lf_get_crop_suffix(params)
            raw_input_for_lf = output_dir / f"Raw{_lf_suffix}"
            if not raw_input_for_lf.exists():
                # Fallback: try Raw_Crop or just Raw
                for candidate in [output_dir / "Raw_Crop", output_dir / "Raw"]:
                    if candidate.exists():
                        raw_input_for_lf = candidate
                        break

            logger.info(f"Label-free prediction using raw input: {raw_input_for_lf}")
            all_scene_dirs = [d for d in raw_input_for_lf.iterdir() if d.is_dir() and d.name.startswith(file_stem)]
            if scenes and scenes.lower() != "all":
                try:
                    requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                    scene_subdirs = [
                        d for d in all_scene_dirs if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                    ]
                except ValueError:
                    scene_subdirs = all_scene_dirs
            else:
                scene_subdirs = all_scene_dirs

            n_real_channels = int(params.get("channel_count", 1)) if params else 1
            LF_MODEL_INDEX = {"nuclei": 0, "cell": 1}
            lf_rescale_mode = str(params.get("lf_rescale_mode", "dynamic")).strip().lower() if params else "dynamic"
            lf_const_thresholds: dict[int, tuple[float, float]] = {}
            if lf_rescale_mode == "constant" and params:
                for _mn, _mi in LF_MODEL_INDEX.items():
                    _omin = float(params.get(f"lf_ch{_mi}_out_min", 0.0))
                    _omax = float(params.get(f"lf_ch{_mi}_out_max", 1.0))
                    lf_const_thresholds[_mi] = (_omin, _omax)
                logger.info(f"Label-free constant rescaling: {lf_const_thresholds}")

            # Parse timepoint range for filtering
            lf_tp_range = params.get("tp_range", "") if params else ""
            lf_tp_min, lf_tp_max = None, None
            if lf_tp_range and str(lf_tp_range).strip():
                try:
                    parts = str(lf_tp_range).split("-")
                    lf_tp_min = int(parts[0])
                    lf_tp_max = int(parts[1]) if len(parts) > 1 else lf_tp_min
                except (ValueError, IndexError):
                    pass

            def _lf_tp_in_range(tiff_path: Path) -> bool:
                if lf_tp_min is None:
                    return True
                m = _re.search(r"_T(\d+)", tiff_path.name)
                if not m:
                    return True
                tp = int(m.group(1))
                return lf_tp_min <= tp <= (lf_tp_max if lf_tp_max is not None else tp)

            # Flatten all (scene_dir, bf_tiff) pairs into work items
            lf_work_items: list[tuple[Path, Path, Path]] = []  # (scene_dir, scene_out, bf_tiff)
            # Brightfield file -> the frames t-k..t+k it is predicted from (temporal context k > 0).
            lf_context: dict[Path, list[Path]] = {}
            for scene_dir in scene_subdirs:
                scene_out = lf_output / scene_dir.name
                scene_out.mkdir(parents=True, exist_ok=True)

                bf_pattern = f"_C{bf_channel_idx}_"
                bf_tiffs = sorted(f for f in scene_dir.glob("*.tif") if bf_pattern in f.name)
                if not bf_tiffs:
                    bf_tiffs = sorted(scene_dir.glob(f"*C{bf_channel_idx}*.tif"))
                scene_frames = bf_tiffs  # the whole series: whether it has one timepoint, and the frames to read

                # Filter by timepoint range
                if lf_tp_min is not None:
                    bf_tiffs = [f for f in bf_tiffs if _lf_tp_in_range(f)]

                if bf_tiffs:
                    if lf_settings.temporal_context:
                        lf_context.update(
                            temporal_context_paths(
                                bf_tiffs,
                                lf_settings.temporal_context,
                                scene_frames,
                                window=None if lf_tp_min is None else (lf_tp_min, lf_tp_max or lf_tp_min),
                                source_timepoints=_lf_source_timepoints(raw_path, params),
                            )
                        )
                        warn_window_edges(lf_tp_range, lf_settings.temporal_context)
                    for bf_tiff in bf_tiffs:
                        lf_work_items.append((scene_dir, scene_out, bf_tiff))
                else:
                    logger.warning(
                        f"No brightfield TIFFs matching C{bf_channel_idx} found in {scene_dir}. "
                        f"Verify bf_channel_index={bf_channel_idx} is correct in "
                        f"Load Data → Brightfield Channel."
                    )

            # --- Worker function ---
            def _process_lf_file(scene_dir: Path, scene_out: Path, bf_tiff: Path) -> tuple[str, bool, str]:
                """Process one brightfield timepoint. Returns (filename, success, error)."""
                try:
                    tp_match = _re.search(r"_T(\d+)", bf_tiff.name)
                    tp_str = tp_match.group(0) if tp_match else "_T0001"

                    # Skip if all model outputs already exist (and, with temporal context, are newer than its frames)
                    if outputs_are_current(
                        (
                            scene_out / f"{scene_dir.name}_C{n_real_channels + LF_MODEL_INDEX.get(mn, 0)}{tp_str}.tif"
                            for mn in lf_models
                        ),
                        lf_context.get(bf_tiff, ()),
                    ):
                        return (bf_tiff.name, True, "skipped")

                    bf_stack = read_brightfield_input(bf_tiff, lf_context, tifffile.imread)
                    logger.info(f"Label-free prediction on {bf_tiff.name}, shape={bf_stack.shape}")

                    use_float = lf_rescale_mode == "constant"

                    # Run each model on a different GPU in parallel when possible.
                    # Each model acquires its own GPU slot independently.
                    def _run_single_model(model_name: str) -> None:
                        dev = lf_scheduler.next_device()
                        with lf_scheduler.acquire(dev):
                            predictor = borrow_lf_model(lf_model_pool, model_name, dev)
                            if predictor is None:
                                raise RuntimeError(_lf_empty_pool_error(model_name, dev))  # pragma: no cover
                            try:
                                vol = predictor.predict(bf_stack, return_float=use_float)
                            finally:
                                return_lf_model(lf_model_pool, model_name, dev, predictor)

                            lf_offset = LF_MODEL_INDEX.get(model_name, 0)

                            if use_float and lf_offset in lf_const_thresholds:
                                from bfs2.preprocessing.label_free_prediction import LabelFreePredictor

                                out_min, out_max = lf_const_thresholds[lf_offset]
                                vol = LabelFreePredictor.rescale_float_to_uint16(vol, out_min, out_max)
                            virtual_ch = n_real_channels + lf_offset
                            out_name = f"{scene_dir.name}_C{virtual_ch}{tp_str}.tif"
                            out_path = scene_out / out_name
                            # Written aside and renamed: a failed write must not leave a truncated file at the
                            # final name, which the next run would reuse.
                            partial_path = out_path.with_suffix(".partial.tif")
                            tifffile.imwrite(
                                win_safe_path(partial_path),
                                vol,
                                bigtiff=True,
                                compression="zstd",
                                compressionargs={"level": 3},
                                metadata={"axes": "ZYX", **context_metadata(lf_context.get(bf_tiff, ()))},
                            )
                            os.replace(win_safe_path(partial_path), win_safe_path(out_path))
                            logger.info(f"Saved synthetic {model_name} (C{virtual_ch}): {out_path}")

                    if len(lf_models) > 1 and n_gpus > 1:
                        # Multiple models + multiple GPUs: run in parallel
                        from concurrent.futures import ThreadPoolExecutor as _LFExecutor
                        from concurrent.futures import as_completed as _lf_as_completed

                        with _LFExecutor(max_workers=len(lf_models)) as model_executor:
                            model_futures = {model_executor.submit(_run_single_model, mn): mn for mn in lf_models}
                            for fut in _lf_as_completed(model_futures):
                                exc = fut.exception()
                                if exc:
                                    logger.error(f"LF model '{model_futures[fut]}' failed: {exc}")
                                    raise exc  # pragma: no cover
                    else:
                        for model_name in lf_models:
                            _run_single_model(model_name)

                    return (bf_tiff.name, True, "")
                except Exception as e:
                    logger.error(f"Label-free prediction failed for {bf_tiff.name}: {e}")
                    return (bf_tiff.name, False, str(e))

            # --- Execute with ThreadPoolExecutor ---
            n_gpus = len(lf_gpu_devices) if lf_use_gpu else 1
            n_workers = max(1, lf_slots * n_gpus) if len(lf_work_items) > 1 else 1
            lf_failed = []

            if n_workers > 1 and len(lf_work_items) > 1:
                logger.info(
                    f"Label-free prediction: {len(lf_work_items)} file(s) with {n_workers} workers on {n_gpus} GPU(s)"
                )
                with ThreadPoolExecutor(max_workers=n_workers) as executor:
                    futures = {executor.submit(_process_lf_file, sd, so, bf): bf.name for sd, so, bf in lf_work_items}
                    for future in as_completed(futures):
                        fname, success, err = future.result()
                        if not success:
                            lf_failed.append((fname, err))
            else:
                for sd, so, bf in lf_work_items:
                    fname, success, err = _process_lf_file(sd, so, bf)
                    if not success:
                        lf_failed.append((fname, err))

            if lf_failed:  # pragma: no cover
                for fname, err in lf_failed:
                    logger.error(f"Label-free prediction failed: {fname}: {err}")
                raise RuntimeError(
                    f"Label-free prediction failed for {len(lf_failed)} file(s); first error: {lf_failed[0][1]}"
                )

            # Store virtual channel indices in params for downstream use
            if params is not None:
                if "nuclei" in lf_models:
                    params["lf_nuclei_channel_index"] = str(n_real_channels)
                if "cell" in lf_models:
                    params["lf_cell_channel_index"] = str(n_real_channels + 1)

            _release_label_free_resources(lf_model_pool, lf_scheduler)
            del lf_model_pool
            del lf_scheduler

            stages_run.append("label_free_prediction")
        else:
            raise FileNotFoundError(
                f"Label-free prediction enabled but no models found in {label_free_model_dir}. "
                f"Place config.yaml + model.ckpt in {label_free_model_dir}/nuclei/ "
                f"and/or {label_free_model_dir}/cell/. "
                f"If files exist but are symlinks, replace them with actual checkpoint files."
            )

    # Stage 2: Z-Attenuation
    if z_attenuation:
        from .crop import get_crop_suffix, get_output_folder_name_with_crop
        from .z_attenuation import run_z_attenuation_correction

        # Determine z-attenuation input based on zatt_input_source parameter
        zatt_input_source = params.get("zatt_input_source", "auto") if params else "auto"
        zatt_input = current_input  # Default to output of previous stage

        if zatt_input_source and zatt_input_source != "auto":
            # User specified explicit input source - find that folder
            from bfs2.utils.folder_naming import INPUT_SOURCE_TO_FOLDER

            za_suffix = get_crop_suffix(params)
            candidate = None

            if zatt_input_source in INPUT_SOURCE_TO_FOLDER:
                candidate = output_dir / f"{INPUT_SOURCE_TO_FOLDER[zatt_input_source]}{za_suffix}"

            if candidate and candidate.exists():
                zatt_input = candidate
                logger.info(f"Z-attenuation input source override: {zatt_input_source} -> {zatt_input}")
            elif candidate:
                logger.warning(
                    f"Z-attenuation input source '{zatt_input_source}' not found at {candidate}, using {current_input}"
                )

        # Determine output folder name based on input source
        # Build folder name by preserving the full processing chain
        input_name = zatt_input.name.lower()

        # Determine base correction type from input folder name
        if "fixedoffsetcorrected" in input_name:
            base_correction = "FixedOffsetCorrected"
        elif "brcorrected" in input_name or "broffsetcorrected" in input_name:
            base_correction = "BROffsetCorrected"
        else:
            base_correction = "Raw"

        # Build the full folder name with attenuation suffix
        base_folder = f"{base_correction}_AttenuationCorrected"
        za_folder = get_output_folder_name_with_crop(base_folder, params)
        za_output = output_dir / za_folder
        za_output.mkdir(parents=True, exist_ok=True)

        logger.info(f"Z-attenuation: input={zatt_input.name}, output={za_folder}")

        # Parse zatt_channels to get list of channel names to process
        zatt_channels_to_process = None
        zatt_channels_str = params.get("zatt_channels", "all") if params else "all"
        if zatt_channels_str and str(zatt_channels_str).lower() != "all":
            # Convert channel indices to channel names
            try:
                channel_indices = [int(x.strip()) for x in str(zatt_channels_str).split(",") if x.strip()]
                int(params.get("channel_count", 0)) if params else 0
                zatt_channels_to_process = []
                for idx in channel_indices:
                    ch_name = params.get(f"ch{idx}_name", "") if params else ""
                    if ch_name:
                        zatt_channels_to_process.append(ch_name)
                if zatt_channels_to_process:
                    logger.info(f"Z-attenuation channel filter: {zatt_channels_to_process}")
            except (ValueError, TypeError) as e:
                logger.warning(f"Could not parse zatt_channels '{zatt_channels_str}': {e}, processing all channels")
                zatt_channels_to_process = None

        # Process scene subfolders for THIS file only (filter by file_stem)
        # Filter to only requested scenes to avoid processing stale folders
        all_scene_dirs = [d for d in zatt_input.iterdir() if d.is_dir() and d.name.startswith(file_stem)]

        # Filter to only scenes that were requested for processing
        if scenes and scenes.lower() != "all":
            try:
                requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                scene_subdirs = [
                    d for d in all_scene_dirs if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                ]
            except ValueError:
                scene_subdirs = all_scene_dirs
        else:
            scene_subdirs = all_scene_dirs

        if not scene_subdirs:
            logger.warning(f"No scene subdirectories found for {file_stem} in {zatt_input}")

        # Per-scene 2D detection and z-attenuation
        for scene_dir in scene_subdirs:  # pragma: no cover
            _check_preprocess_stop(params)  # issue #242
            scene_out = za_output / scene_dir.name
            scene_out.mkdir(parents=True, exist_ok=True)

            if _is_single_z_scene(scene_dir):  # pragma: no cover
                import shutil

                for tif in sorted(list(scene_dir.glob("*.tif")) + list(scene_dir.glob("*.tiff"))):
                    dst = scene_out / tif.name
                    shutil.copy2(tif, dst)
                logger.info(f"Pass-through copy for 2D data: {scene_dir.name}")
            else:
                skip_if_exists = (
                    str(params.get("zatt_skip_if_exists", "True")).lower() in ("true", "1", "yes") if params else True
                )
                if skip_if_exists and _scene_output_present_and_complete(scene_out):
                    logger.info(f"Skipping z-attenuation for {scene_dir.name} (output exists)")
                    continue

                run_z_attenuation_correction(
                    input_dir=str(scene_dir),
                    output_dir=str(scene_out),
                    z_model=z_attenuation_model,
                    use_gpu=str(params.get("zatt_use_gpu", "True")).lower() in ("true", "1", "yes") if params else True,
                    # Sequential per-file path (outer pool = 1): give the inner
                    # per-timepoint loop the full cpu_workers budget instead of the
                    # workers=2 default that made z-attenuation near-serial.
                    workers=int(params.get("cpu_workers", 8)) if params else 8,
                    slots_per_gpu=resolve_zatt_gpu_slots(params),
                    max_gain=float(params.get("zatt_max_gain", 10.0)) if params else 10.0,
                    skip_if_exists=skip_if_exists,
                    save_plots=str(params.get("zatt_save_plots", "False")).lower() in ("true", "1", "yes")
                    if params
                    else False,
                    save_fits=str(params.get("zatt_save_fits", "False")).lower() in ("true", "1", "yes")
                    if params
                    else False,
                    debug_mode=str(params.get("debug_mode_preproc", "False")).lower() in ("true", "1", "yes")
                    if params
                    else False,
                    channels_to_process=zatt_channels_to_process,
                    params_dict=params,
                    regenerate_plots_only=str(params.get("zatt_regenerate_plots_only", "False")).lower()
                    in ("true", "1", "yes")
                    if params
                    else False,
                    stream_write=str(params.get("zatt_stream_write", "True")).lower() in ("true", "1", "yes")
                    if params
                    else True,
                )

        current_input = za_output
        stages_run.append("z_attenuation")

    # Stage 3: Denoising
    if denoise:
        from .crop import get_crop_suffix, get_output_folder_name_with_crop
        from .denoise import denoise_cp3

        # Determine denoise input based on denoise_input_source parameter
        denoise_input_source = params.get("denoise_input_source", "auto") if params else "auto"
        denoise_input = current_input  # Default to output of previous stage

        if denoise_input_source and denoise_input_source != "auto":
            # User specified explicit input source - find that specific folder
            suffix = get_crop_suffix(params)
            candidate = None

            # Use centralized mapping from folder_naming
            from bfs2.utils.folder_naming import INPUT_SOURCE_TO_FOLDER

            if denoise_input_source in INPUT_SOURCE_TO_FOLDER:
                candidate = output_dir / f"{INPUT_SOURCE_TO_FOLDER[denoise_input_source]}{suffix}"
            elif denoise_input_source == "custom":
                custom_path = params.get("denoise_input_path", "") if params else ""
                candidate = Path(custom_path) if custom_path else current_input

            if candidate and candidate.exists():
                denoise_input = candidate
                logger.info(f"Denoise input source override: {denoise_input_source} -> {denoise_input}")
            elif candidate:
                logger.warning(
                    f"Denoise input source '{denoise_input_source}' not found at {candidate}, using {current_input}"
                )

        # Determine output folder name based on input source
        # Build folder name by preserving the full processing chain
        input_name = denoise_input.name.lower()

        # Determine base correction type
        if "fixedoffsetcorrected" in input_name:
            base_correction = "FixedOffsetCorrected"
        elif "brcorrected" in input_name or "broffsetcorrected" in input_name:
            base_correction = "BROffsetCorrected"
        else:
            base_correction = "Raw"

        # Check for attenuation correction in the chain
        has_attenuation = "attenuationcorrected" in input_name

        # Build the full folder name
        if has_attenuation:
            base_folder = f"{base_correction}_AttenuationCorrected_Denoised"
        else:
            base_folder = f"{base_correction}_Denoised"

        folder_name = get_output_folder_name_with_crop(base_folder, params)
        dn_output = output_dir / folder_name

        # Build params dict for denoise. Extraction applied tp_range; denoise reads its output.
        from .raw_extraction import staged_timepoint_window

        denoise_params = _params_for_staged_input(
            dict(params) if params else {}, staged_timepoint_window(raw_path, params or {})
        )
        denoise_params["denoise_model"] = denoise_model

        # Get CP3 environment settings from params
        cp3_python = params.get("cp3_python", "") if params else ""
        cp3_env_name = params.get("cp3_env_name", "bfs2-cp3") if params else "bfs2-cp3"

        # Filter scene subdirectories for THIS file only
        # Filter to only requested scenes to avoid processing stale folders
        all_scene_dirs = [d for d in denoise_input.iterdir() if d.is_dir() and d.name.startswith(file_stem)]

        # Filter to only scenes that were requested for processing
        if scenes and scenes.lower() != "all":
            try:
                requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                scene_subdirs = [
                    d for d in all_scene_dirs if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                ]
            except ValueError:
                scene_subdirs = all_scene_dirs
        else:
            scene_subdirs = all_scene_dirs

        # Get skip_if_exists setting
        denoise_skip = str(params.get("denoise_skip_if_exists", "True")).lower() in ("true", "1", "yes")

        if scene_subdirs:
            # Process each scene subdirectory separately.
            # Per-timepoint skip logic lives inside denoise_cp3_parallel —
            # it checks each output file and only processes missing ones.
            # We only skip here if ALL expected files are present.
            logger.info(f"Found {len(scene_subdirs)} scene subdirectory(s) for denoising (file: {file_stem})")
            for scene_dir in scene_subdirs:
                _check_preprocess_stop(params)  # issue #242
                scene_out = dn_output / scene_dir.name

                if denoise_skip and _denoise_scene_complete(scene_dir, scene_out, denoise_params):
                    logger.info(f"Skipping denoise for {scene_dir.name} (all outputs exist)")
                    continue

                scene_out.mkdir(parents=True, exist_ok=True)

                _run_checked_denoise(
                    raw_path=scene_dir,
                    output_dir=scene_out,
                    params=denoise_params,
                    cp3_python=cp3_python if cp3_python else None,
                    cp3_env_name=cp3_env_name,
                    denoise_cp3_fn=denoise_cp3,
                    debug_mode=params.get("debug_mode_preproc", False) if params else False,
                )
        else:
            # No scene subdirs - process current_input directly
            if not (denoise_skip and _denoise_scene_complete(current_input, dn_output, denoise_params)):
                _run_checked_denoise(
                    raw_path=current_input,
                    output_dir=dn_output,
                    params=denoise_params,
                    cp3_python=cp3_python if cp3_python else None,
                    cp3_env_name=cp3_env_name,
                    denoise_cp3_fn=denoise_cp3,
                    debug_mode=params.get("debug_mode_preproc", False) if params else False,
                )
            else:
                logger.info("Skipping denoise (all outputs exist)")

        current_input = dn_output
        stages_run.append("denoise")

    # --- Dual nuclei channel merge (runs after ALL preprocessing stages) ---
    merged_nuclei_channel_index, nuclei_merge_method = _run_dual_nuclei_merge(current_input, params, stages_run)

    logger.info(f"Preprocessing complete: {current_input}")

    result: dict[str, Any] = {
        "output_dir": current_input,
        "stages_run": stages_run,
        "channels_processed": [],
        "success": True,
    }
    if merged_nuclei_channel_index is not None:
        result["merged_nuclei_channel_index"] = merged_nuclei_channel_index
        result["nuclei_merge_method"] = nuclei_merge_method
    return result


#: Canonical per-scene directory suffix produced by staging/extraction: ``..._S<n>``.
_SCENE_DIR_RE = re.compile(r"_S\d+$")


def collect_brightfield_tiffs(root: Path, bf_channel_idx: int) -> list[Path]:
    """Brightfield TIFFs directly under ``root`` for ``bf_channel_idx``.

    Matches the canonical ``_C<idx>_`` token first, then falls back to a looser
    ``C<idx>`` search bounded so ``C1`` cannot also match ``C10``/``C12``.
    Extensions compare case-insensitively: ``Path.glob`` is case-sensitive on
    Linux and acquisitions use ``.tif`` / ``.tiff`` / ``.TIF``.
    """
    tiffs = [f for f in root.glob("*") if f.suffix.lower() in (".tif", ".tiff")]
    exact = sorted(f for f in tiffs if f"_C{bf_channel_idx}_" in f.name)
    if exact:
        return exact
    loose = re.compile(rf"C0*{bf_channel_idx}(?!\d)", re.IGNORECASE)
    return sorted(f for f in tiffs if loose.search(f.name))


def discover_brightfield_items(root: Path, bf_channel_idx: int, output_root: Path) -> list[tuple[Path, Path]]:
    """``(brightfield tiff, output directory)`` pairs for label-free prediction.

    Canonical staging writes one scene subdirectory per position
    (``Raw/<stem>_S<n>/...``), so the root itself often holds no TIFFs. Descend
    into the ``_S<n>`` scene dirs — and only those, not arbitrary siblings —
    carrying each file's scene through to its output directory so predictions
    land in the per-scene layout every other stage writes.
    """
    items: list[tuple[Path, Path]] = [(f, output_root) for f in collect_brightfield_tiffs(root, bf_channel_idx)]
    for scene_dir in sorted(d for d in root.iterdir() if d.is_dir() and _SCENE_DIR_RE.search(d.name)):
        items.extend((f, output_root / scene_dir.name) for f in collect_brightfield_tiffs(scene_dir, bf_channel_idx))
    return items


#: Canonical staged/extracted filename: ``..._C<channel>_T<timepoint>.tif``.
_CANONICAL_TIFF_RE = re.compile(r"_C\d+_T\d+", re.IGNORECASE)


def _is_canonical_tiff_layout(tiff_dir: Path) -> bool:
    """True when ``tiff_dir`` already holds BFS2-canonical ``*_C<c>_T<t>.tif``.

    Either the directory itself is one scene, or it is a multi-scene root whose
    ``*_S<n>`` subdirectories hold the canonical files.
    """

    def _has_canonical(d: Path) -> bool:
        # Path.glob is case-sensitive on Linux, so a literal "*.tif" pattern
        # misses .tiff and .TIF acquisitions entirely.
        return any(f.suffix.lower() in (".tif", ".tiff") and _CANONICAL_TIFF_RE.search(f.name) for f in d.glob("*"))

    if tiff_dir.is_file():
        return False  # a single TIFF is a source to stage, whatever its name
    if _has_canonical(tiff_dir):
        return True
    return any(d.is_dir() and _has_canonical(d) for d in tiff_dir.glob("*_S*"))


def _offset_workers(params: dict | None) -> int:
    """Files the fixed-offset stage processes concurrently.

    The TIFF-folder offset loop was serial and took no worker argument at all, so
    ``cpu_workers`` never reached it -- a 200-timepoint pass ran on one core at
    7-15% CPU while the ND2/CZI black-reference path beside it already used a
    ThreadPoolExecutor and saturated the machine.
    """
    raw = (params or {}).get("cpu_workers", 8)
    try:
        # float() first: a CSV cell reads back as "4.0", which int() rejects.
        return max(1, int(float(raw))) if str(raw).strip() else 8
    except (TypeError, ValueError):
        return 8


def _ensure_canonical_tiff_input(tiff_dir: Path, output_dir: Path, params: dict) -> Path:
    """Stage a raw acquisition TIFF folder into the canonical layout.

    Every preprocessing stage (black reference, z-attenuation, denoise) locates
    its inputs by the canonical ``*_C<c>_T<t>.tif`` naming; the CP3 denoise
    runner fails outright with "no input files were discovered" when handed a
    raw acquisition folder. ``_process_csv_row`` already stages such folders,
    but this single-path route (used by the API and ``bfs batch``) passed the
    raw directory straight through, so a folder-of-TIFs input could never be
    denoised. Returns the directory downstream stages should read.
    """
    if _is_canonical_tiff_layout(tiff_dir):
        return tiff_dir

    from .crop import get_crop_suffix
    from .raw_extraction import stage_tiff_folder_to_canonical

    # Match the ND2/CZI route, which writes ``Raw{suffix}`` and crops during
    # extraction: the crop box is fixed on the Load Data page, so it is known
    # here too. A bare "Raw" also missed every downstream ``f"Raw{suffix}"``
    # lookup, which then fell back to an earlier stage.
    staged_root = Path(output_dir) / f"Raw{get_crop_suffix(params or {})}"
    logger.info("Staging raw TIFF folder into canonical layout: %s -> %s", tiff_dir, staged_root)
    stage_tiff_folder_to_canonical(
        raw_path=str(tiff_dir),
        output_dir=staged_root,
        params=params,
        # "scene" (singular) is the key the rest of this module reads
        # (see _run_preprocessing_stage / _process_single_raw_file). Looking up
        # "scenes" always missed, so a per-scene request silently staged every
        # scene in the folder.
        scenes=params.get("scene", "all") if params else "all",
    )
    # Staging computes a blank crop box into ``params``; record it like ND2/CZI
    # extraction does, so a re-run's black-reference crop can recover it. Keyed on the
    # stem staging names the scene folders with, which scene_crop_origins and the CLI
    # file-list merge match against (``x.ome.tif`` -> ``x.ome``, a folder -> its name).
    from bfs2.utils.path_utils import scene_stem

    stage_stem = scene_stem(str(tiff_dir)) if Path(tiff_dir).is_file() else Path(tiff_dir).name
    _record_detected_crop(output_dir, stage_stem, params or {})
    return staged_root


def _iter_scene_dirs(input_dir: Path, output_dir: Path) -> list[tuple[Path, Path]]:
    """Yield ``(scene_in, scene_out)`` pairs for a staged raw directory.

    Staging lays out ``Raw/<stem>_S<idx>/*.tif``, so a stage that globs one
    directory non-recursively finds nothing when handed the parent. Returns the
    directory itself paired with the output when there are no scene
    subdirectories, so callers work for both layouts.

    The output subdirectory is created, because the per-scene structure has to
    survive into the next stage — z-attenuation and denoise both look for it.
    """
    # Scene directories are named ``<stem>_S<idx>``, so the trailing index is
    # what identifies one. A bare "_S" substring also matches a stage's own
    # sidecar folders — QC_Summary, QC_Diagnostics — which then get processed as
    # scenes and write garbage output dirs. All three stages use _SCENE_DIR_RE so
    # they cannot disagree about what a scene is.
    scene_dirs = (
        sorted(d for d in input_dir.iterdir() if d.is_dir() and _SCENE_DIR_RE.search(d.name))
        if input_dir.is_dir()
        else []
    )
    if scene_dirs:
        pairs = []
        for scene_dir in scene_dirs:
            scene_out = output_dir / scene_dir.name
            scene_out.mkdir(parents=True, exist_ok=True)
            pairs.append((scene_dir, scene_out))
        return pairs

    # No scene SUBDIRECTORIES -- but the scene may still be carried in the
    # FILENAME (``<stem>_S<idx>_C<c>_T<t>.tif`` sitting directly in the folder).
    # That is what an externally stitched series looks like once a stage has
    # written it flat, and returning ``[(input_dir, output_dir)]`` for it makes
    # the next stage write flat too, so one flat stage propagates to every stage
    # after it and the layout can never recover. Nest on the filename instead, so
    # the output is ``<output_dir>/<stem>_S<idx>/`` either way.
    from bfs2.utils.folder_naming import sole_scene_from_filenames

    scene_name = sole_scene_from_filenames(input_dir)
    if scene_name:
        scene_out = output_dir / scene_name
        scene_out.mkdir(parents=True, exist_ok=True)
        logger.info(
            f"No scene subdirectory in {input_dir.name}; scene '{scene_name}' taken from the filenames "
            f"-> writing {output_dir.name}/{scene_name}/"
        )
        return [(input_dir, scene_out)]
    return [(input_dir, output_dir)]


def resolve_zatt_gpu_slots(params: dict | None) -> int | None:
    """``zatt_gpu_slots`` as an int, or None for autotune.

    The apply step is GPU-scheduled, so ``cpu_workers`` does not govern it -- that
    controls the CPU prepass. Without this, ``slots_per_gpu`` was never passed from
    any call site and autotune's conservative answer (1 slot/device) could not be
    overridden from the CSV at all.
    """
    raw = str((params or {}).get("zatt_gpu_slots", "auto") or "auto").strip().lower()
    if raw in ("", "auto"):
        return None
    try:
        value = int(float(raw))
    except (TypeError, ValueError):
        logger.warning(f"zatt_gpu_slots={raw!r} is not an integer or 'auto'; falling back to autotune")
        return None
    return value if value > 0 else None


def resolve_zatt_input_override(output_dir: Path, current_input: Path, params: dict | None) -> Path:
    """Redirect z-attenuation's input folder per ``zatt_input_source``.

    Returns ``current_input`` unchanged for ``auto``, for an unrecognised source
    name, and when the named folder does not exist — a missing override warns and
    falls back rather than failing the run, because the previous stage's output is
    always a valid input.
    """
    source = str((params or {}).get("zatt_input_source", "auto") or "auto")
    if source == "auto":
        return current_input

    from bfs2.utils.folder_naming import INPUT_SOURCE_TO_FOLDER

    from .crop import get_output_folder_name_with_crop

    if source not in INPUT_SOURCE_TO_FOLDER:
        logger.warning(f"Z-attenuation input source '{source}' is not a known source, using {current_input}")
        return current_input

    candidate = output_dir / get_output_folder_name_with_crop(INPUT_SOURCE_TO_FOLDER[source], params or {})
    if candidate.exists():
        logger.info(f"Z-attenuation input source override: {source} -> {candidate}")
        return candidate
    logger.warning(f"Z-attenuation input source '{source}' not found at {candidate}, using {current_input}")
    return current_input


def _attenuation_base_name_for_input(zatt_input: Path, black_reference: bool, black_reference_mode: str) -> str:
    """Chain-qualified attenuation folder name, honouring an input-source override.

    When the user redirects z-attenuation at a specific folder, the chain is what
    that FOLDER's name says, not what the stage toggles imply — otherwise a run
    reading `Raw_Crop` would be labelled `FixedOffsetCorrected_AttenuationCorrected`
    purely because the black-reference toggle was on. Falls back to the toggles
    when the input name carries no correction token (the default, un-redirected
    case, where the input is the previous stage's output).
    """
    name = str(zatt_input.name).lower()
    if "fixedoffsetcorrected" in name:
        return "FixedOffsetCorrected_AttenuationCorrected"
    if "broffsetcorrected" in name or "brcorrected" in name:
        return "BROffsetCorrected_AttenuationCorrected"
    if name.startswith("raw"):
        return "Raw_AttenuationCorrected"
    return _attenuation_base_name(black_reference, black_reference_mode)


def _zatt_output_folder_name(
    output_dir: Path,
    current_input: Path,
    params: dict | None,
    black_reference: bool,
    black_reference_mode: str,
) -> str:
    """Folder the TIFF-folder z-attenuation stage writes, honouring ``zatt_input_source``.

    Resolves the input exactly as the stage does -- including its fallback to
    ``current_input`` for ``auto`` or a missing override -- so a later stage
    looking the folder up finds ``Raw_AttenuationCorrected`` when z-attenuation
    was pointed at ``Raw`` even though the black-reference toggle is on.
    """
    from .crop import get_output_folder_name_with_crop

    zatt_input = resolve_zatt_input_override(output_dir, current_input, params)
    return get_output_folder_name_with_crop(
        _attenuation_base_name_for_input(zatt_input, black_reference, black_reference_mode), params or {}
    )


def _attenuation_base_name(black_reference: bool, black_reference_mode: str) -> str:
    """Chain-qualified base folder name for the z-attenuation stage.

    Mirrors the CZI/ND2 path's ``auto_output_base``. Kept as one function so the
    two preprocessing implementations cannot drift: the TIFF-folder path used to
    hardcode ``"AttenuationCorrected"``, dropping the upstream correction from
    the name that every downstream stage parses to rebuild the chain.
    """
    if black_reference and black_reference_mode == "offset":
        return "FixedOffsetCorrected_AttenuationCorrected"
    if black_reference and black_reference_mode == "image":
        return "BROffsetCorrected_AttenuationCorrected"
    return "Raw_AttenuationCorrected"


def _process_tiff_directory(
    tiff_dir: Path,
    output_dir: Path,
    params: dict,
    black_reference: bool,
    black_reference_mode: str,
    black_reference_offset: int,
    black_reference_path: Path | None,
    z_attenuation: bool,
    z_attenuation_model: str,
    denoise: bool,
    denoise_model: str,
    label_free_enabled: bool = False,
    label_free_backend: str = "tensorrt",
    label_free_model_dir: str = "models/labelfree",
    label_free_model_variant: str = "",
    progress_callback=None,
) -> dict[str, Any]:
    """Process a directory of TIFF files."""
    from .black_reference import (
        apply_fixed_offset_to_tiffs,
        find_black_reference_files,
        run_black_reference_subtraction,
    )
    from .crop import get_crop_suffix, get_output_folder_name_with_crop
    from .denoise import denoise_cp3
    from .z_attenuation import run_z_attenuation_correction

    stages_run = []
    total_stages = sum([black_reference, z_attenuation, denoise])
    current_stage = 0

    # Both nuclei channels must survive every stage's channel filter so the
    # dual-nuclei merge below has two channels to combine.
    _ensure_dual_nuclei_stage_channels(params)
    # Must run BEFORE staging: staging applies channels_to_process, so the
    # brightfield channel has to be in the filter or it is never staged.
    _ensure_label_free_bf_channel(params, label_free_enabled)

    try:
        # Inside the try: staging raises ValueError for an unreadable folder or
        # one with no matching TIFFs, and this function's contract is to report
        # failure as {"success": False, "error": ...} rather than propagate.
        # Keep the staged raw directory: current_input advances to each stage's
        # output (BR -> z-atten -> denoise), but label-free prediction below
        # must read the uncorrected raw TIFFs.
        staged_raw_input = _ensure_canonical_tiff_input(tiff_dir, output_dir, params)
        current_input = staged_raw_input
        # Staging applied tp_range to the source; the stages below read the staged copy.
        # An input that was already canonical was not windowed here, so it keeps tp_range.
        if staged_raw_input != tiff_dir:
            from .raw_extraction import staged_timepoint_window

            staged_params = _params_for_staged_input(
                params, staged_timepoint_window(tiff_dir, params, params.get("scene", "all") if params else "all")
            )
        else:
            staged_params = params

        # Stage 1: Black Reference / Pixel Offset
        if black_reference:
            if progress_callback:
                progress_callback("preprocessing", current_stage, total_stages, "Black reference correction...")
            current_stage += 1

            if black_reference_mode == "offset":
                # Pixel offset subtraction. The folder carries the crop suffix
                # because the stage now crops: the input resolution below looks
                # for f"FixedOffsetCorrected{suffix}", so a bare name here was
                # never found and fell back to an earlier stage.
                br_output = output_dir / get_output_folder_name_with_crop("FixedOffsetCorrected", params or {})
                br_output.mkdir(parents=True, exist_ok=True)

                # Parse channel selection
                br_channels_to_correct = None
                br_channels_str = params.get("blackref_channels", "all") if params else "all"
                if br_channels_str and str(br_channels_str).lower() != "all":
                    try:
                        br_channels_to_correct = {int(x.strip()) for x in str(br_channels_str).split(",") if x.strip()}
                    except (ValueError, TypeError):
                        br_channels_to_correct = None

                # Staging writes one scene subdirectory per scene, and
                # apply_fixed_offset_to_tiffs globs a single directory
                # non-recursively. Passing the parent found no TIFFs, logged
                # "No TIFF files found in ...\\Raw", returned without writing,
                # and the next stage then failed on an empty directory. The two
                # other call sites already iterate scene dirs; do the same here
                # and mirror the structure into the output, which is what
                # z-attenuation and denoise expect downstream.
                # Crop here, as the BR-image path already does. Without it a
                # folder-of-TIFFs input produced full-frame data in directories
                # named *_Crop.
                # Only when cropping is on: stale crop_* values left in params with
                # crop_enabled off would otherwise crop into an unsuffixed folder.
                offset_crop_region = _offset_crop_region(params) if get_crop_suffix(params or {}) else None

                for scene_in, scene_out in _iter_scene_dirs(current_input, br_output):
                    apply_fixed_offset_to_tiffs(
                        in_path=str(scene_in),
                        out_path=str(scene_out),
                        offset_value=black_reference_offset,
                        skip_if_exists=_param_bool(params, "blackref_skip_if_exists", True),
                        channels_to_correct=br_channels_to_correct,
                        crop_region=offset_crop_region,
                        workers=_offset_workers(params),
                    )
                current_input = br_output
            else:
                # Black reference image subtraction
                br_output = output_dir / get_output_folder_name_with_crop("BROffsetCorrected", params or {})
                br_output.mkdir(parents=True, exist_ok=True)

                # Use explicit BR path if provided, otherwise auto-detect
                br_manual = None
                br_auto = True
                if black_reference_path and black_reference_path.exists():
                    # If br_path is a file, use it directly; if directory, search for BR files
                    if black_reference_path.is_file():
                        br_manual = {"C0": str(black_reference_path)}
                    else:
                        br_manual = {ch: str(p) for ch, p in find_black_reference_files(black_reference_path).items()}
                    br_auto = False

                # Build crop_region from params if present
                crop_region = None
                crop_keys = ["crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]
                if params and any(params.get(k) for k in crop_keys):
                    crop_region = {k: int(params.get(k, 0)) for k in crop_keys if params.get(k)}

                # Parse channel_name_map for BR channel matching
                channel_name_map = None
                channel_name_map_str = params.get("channel_name_map", "") if params else ""
                if channel_name_map_str:
                    try:
                        channel_name_map = json.loads(channel_name_map_str)
                    except (json.JSONDecodeError, TypeError):
                        channel_name_map = None

                # Parse blackref_channels selection
                br_channels_to_correct = None
                br_channels_str = params.get("blackref_channels", "all") if params else "all"
                if br_channels_str and str(br_channels_str).lower() != "all":
                    try:
                        br_channels_to_correct = {int(x.strip()) for x in str(br_channels_str).split(",") if x.strip()}
                    except (ValueError, TypeError):
                        br_channels_to_correct = None

                run_black_reference_subtraction(
                    in_path=str(current_input),
                    out_path=str(br_output),
                    br_auto_detect=br_auto,
                    br_manual_paths=br_manual,
                    skip_if_exists=params.get("blackref_skip_if_exists", True) if params else True,
                    # get_param, not params.get: CSV values are strings, so a raw
                    # params.get("...", False) returns "False" -- a non-empty string,
                    # i.e. truthy. The BR QC checkbox has never been able to turn
                    # itself off through this path.
                    save_br_projections=_param_bool(params, "blackref_save_projections", False),
                    qc_per_position=_param_bool(params or {}, "blackref_qc_per_position", False),
                    debug_mode=params.get("debug_mode_preproc", False) if params else False,
                    workers=int(params.get("cpu_workers", 8)) if params else 8,
                    crop_region=crop_region,
                    channel_name_map=channel_name_map,
                    channels_to_correct=br_channels_to_correct,
                    params_dict=params,
                )
                current_input = br_output

            stages_run.append("black_reference")
            logger.info(f"Black reference correction complete: {br_output}")

        # Stage 1.5: Label-Free Prediction (multi-GPU parallel)
        if label_free_enabled:
            import re as _re
            from concurrent.futures import ThreadPoolExecutor, as_completed

            import tifffile

            from .crop import get_crop_suffix as _lf_get_crop_suffix3
            from .label_free_prediction import (
                LabelFreeSettings,
                borrow_lf_model,
                parse_lf_tuning_params,
                preload_lf_models,
                return_lf_model,
            )
            from .label_free_prediction import discover_models as lf_discover_models
            from .label_free_prediction import select_models_to_run as lf_select_models  # pragma: no cover

            _lf_suffix3 = _lf_get_crop_suffix3(params)
            lf_output = output_dir / f"LabelFree{_lf_suffix3}"
            lf_output.mkdir(parents=True, exist_ok=True)

            lf_tuning = parse_lf_tuning_params(params)
            lf_settings = LabelFreeSettings(
                enabled=True,
                backend=label_free_backend,  # type: ignore[arg-type]
                model_dir=Path(label_free_model_dir),
                model_variant=label_free_model_variant,
                roi_size_override=lf_tuning.roi_size_override,
                sw_batch_size=lf_tuning.sw_batch_size,
                overlap=lf_tuning.overlap,
                z_resample_factor=lf_tuning.z_resample_factor,
                temporal_context=lf_tuning.temporal_context,
                tta=lf_tuning.tta,
            )
            lf_models = lf_discover_models(Path(label_free_model_dir), variant=label_free_model_variant)
            lf_selection = str(params.get("lf_models_to_run", "both")).strip().lower()  # pragma: no cover
            lf_models = lf_select_models(lf_models, lf_selection)  # pragma: no cover
            if lf_models:
                from bfs2.utils.gpu_scheduler import (
                    GPUDeviceScheduler,
                    autotune_gpu_slots_per_device,
                    resolve_gpu_devices,
                )

                lf_use_gpu = bool(params.get("use_gpu", params.get("seg_use_gpu", True))) if params else True
                lf_gpu_devices = resolve_gpu_devices(
                    params.get(
                        "gpu_devices",
                        params.get("gpu_device", params.get("seg_gpu_devices", params.get("seg_gpu_device", "0"))),
                    )
                    if params
                    else "0",
                    fallback=0,
                    use_gpu=lf_use_gpu,
                )
                lf_requested_slots = (
                    int(params.get("gpu_slots_per_device", params.get("seg_gpu_slots_per_device", 1))) if params else 1
                )
                lf_slots = lf_requested_slots
                if lf_use_gpu and lf_gpu_devices:
                    tuned = [
                        autotune_gpu_slots_per_device(
                            requested_slots=lf_requested_slots,
                            n_workers=1,
                            device=dev,
                            vram_per_slot_gb=3.0,
                        )
                        for dev in lf_gpu_devices
                    ]
                    if tuned:
                        lf_slots = max(1, min(tuned))

                lf_scheduler = GPUDeviceScheduler(
                    devices=lf_gpu_devices,
                    slots_per_device=lf_slots,
                    use_gpu=lf_use_gpu,
                    label="label_free_prediction",
                )
                bf_channel_idx = _require_lf_bf_channel(params)
                lf_model_pool = preload_lf_models(
                    settings=lf_settings,
                    devices=lf_gpu_devices,
                    slots_per_device=lf_slots,
                    models_to_run=lf_selection,  # pragma: no cover
                )

                n_real_channels = int(params.get("channel_count", 1)) if params else 1
                LF_MODEL_INDEX = {"nuclei": 0, "cell": 1}
                lf_rescale_mode = str(params.get("lf_rescale_mode", "dynamic")).strip().lower() if params else "dynamic"
                lf_const_thresholds: dict[int, tuple[float, float]] = {}
                if lf_rescale_mode == "constant" and params:
                    for _mn3, _mi3 in LF_MODEL_INDEX.items():
                        _omin = float(params.get(f"lf_ch{_mi3}_out_min", 0.0))
                        _omax = float(params.get(f"lf_ch{_mi3}_out_max", 1.0))
                        lf_const_thresholds[_mi3] = (_omin, _omax)
                    logger.info(f"Label-free constant rescaling: {lf_const_thresholds}")

                # Raw (uncorrected) input, but the STAGED copy: tiff_dir may be a
                # raw acquisition folder whose names carry no _C<c>_T<t> tokens,
                # so the brightfield glob below would match nothing there.
                lf_raw_input = staged_raw_input
                logger.info(f"Label-free prediction using raw input: {lf_raw_input}")

                # Parse timepoint range for filtering (the staged files' own T numbers)
                lf_tp_range = staged_params.get("tp_range", "") if staged_params else ""
                lf_tp_min, lf_tp_max = None, None
                if lf_tp_range and str(lf_tp_range).strip():
                    try:
                        parts = str(lf_tp_range).split("-")
                        lf_tp_min = int(parts[0])
                        lf_tp_max = int(parts[1]) if len(parts) > 1 else lf_tp_min
                    except (ValueError, IndexError):
                        pass

                bf_items = discover_brightfield_items(lf_raw_input, bf_channel_idx, lf_output)
                bf_tiffs = [f for f, _ in bf_items]
                bf_out_dirs = dict(bf_items)
                all_bf_tiffs = bf_tiffs  # the whole series: whether it has one timepoint, and the frames to read

                # Filter by timepoint range
                if lf_tp_min is not None:
                    bf_tiffs = [
                        f
                        for f in bf_tiffs
                        if (m := _re.search(r"_T(\d+)", f.name)) is None
                        or lf_tp_min <= int(m.group(1)) <= (lf_tp_max if lf_tp_max is not None else int(m.group(1)))  # type: ignore[operator]
                    ]

                if bf_tiffs:
                    # Brightfield file -> the frames t-k..t+k it is predicted from (temporal context k > 0).
                    lf_context = (
                        temporal_context_paths(
                            bf_tiffs,
                            lf_settings.temporal_context,
                            all_bf_tiffs,
                            window=None if lf_tp_min is None else (lf_tp_min, lf_tp_max or lf_tp_min),
                            source_timepoints=_lf_source_timepoints(tiff_dir, params),
                        )
                        if lf_settings.temporal_context
                        else {}
                    )
                    if lf_context:
                        warn_window_edges(lf_tp_range, lf_settings.temporal_context)

                    def _process_lf_tiff(bf_tiff: Path) -> tuple[str, bool, str]:
                        try:
                            bf_stack = read_brightfield_input(bf_tiff, lf_context, tifffile.imread)
                            logger.info(f"Label-free prediction on {bf_tiff.name}, shape={bf_stack.shape}")
                            tp_match = _re.search(r"_T(\d+)", bf_tiff.name)
                            tp_str = tp_match.group(0) if tp_match else "_T0001"
                            # Strip existing _C\d+ and _T\d+ tokens from stem to avoid duplication
                            base_stem = _re.sub(r"(_C\d+)|(_T\d+)", "", bf_tiff.stem)
                            use_float = lf_rescale_mode == "constant"
                            dev = lf_scheduler.next_device()
                            with lf_scheduler.acquire(dev):
                                for model_name in lf_models:
                                    predictor = borrow_lf_model(lf_model_pool, model_name, dev)
                                    if predictor is None:
                                        raise RuntimeError(_lf_empty_pool_error(model_name, dev))  # pragma: no cover
                                    try:
                                        volume = predictor.predict(bf_stack, return_float=use_float)
                                    finally:
                                        return_lf_model(lf_model_pool, model_name, dev, predictor)
                                    lf_offset = LF_MODEL_INDEX.get(model_name, 0)

                                    if use_float and lf_offset in lf_const_thresholds:
                                        from bfs2.preprocessing.label_free_prediction import LabelFreePredictor

                                        out_min, out_max = lf_const_thresholds[lf_offset]
                                        volume = LabelFreePredictor.rescale_float_to_uint16(volume, out_min, out_max)
                                    virtual_ch = n_real_channels + lf_offset
                                    out_name = f"{base_stem}_C{virtual_ch}{tp_str}.tif"
                                    out_dir = bf_out_dirs.get(bf_tiff, lf_output)
                                    out_dir.mkdir(parents=True, exist_ok=True)
                                    out_path = out_dir / out_name
                                    tifffile.imwrite(
                                        win_safe_path(out_path),
                                        volume,
                                        bigtiff=True,
                                        compression="zstd",
                                        compressionargs={"level": 3},
                                        metadata={"axes": "ZYX", **context_metadata(lf_context.get(bf_tiff, ()))},
                                    )
                                    logger.info(f"Saved synthetic {model_name} (C{virtual_ch}): {out_path}")
                            return (bf_tiff.name, True, "")
                        except Exception as e:
                            return (bf_tiff.name, False, str(e))

                    n_gpus = len(lf_gpu_devices) if lf_use_gpu else 1
                    n_workers = max(1, lf_slots * n_gpus) if len(bf_tiffs) > 1 else 1
                    lf_failed = []  # pragma: no cover
                    if n_workers > 1 and len(bf_tiffs) > 1:
                        with ThreadPoolExecutor(max_workers=n_workers) as executor:
                            futures = {executor.submit(_process_lf_tiff, bf): bf.name for bf in bf_tiffs}
                            for future in as_completed(futures):
                                fname, success, err = future.result()
                                if not success:  # pragma: no cover
                                    lf_failed.append((fname, err))
                    else:
                        for bf in bf_tiffs:
                            fname, success, err = _process_lf_tiff(bf)  # pragma: no cover
                            if not success:  # pragma: no cover
                                lf_failed.append((fname, err))

                    if lf_failed:  # pragma: no cover
                        for fname, err in lf_failed:
                            logger.error(f"Label-free failed: {fname}: {err}")
                        raise RuntimeError(
                            f"Label-free prediction failed for {len(lf_failed)} file(s); first error: {lf_failed[0][1]}"
                        )

                    # Store virtual channel indices
                    if params is not None:
                        if "nuclei" in lf_models:
                            params["lf_nuclei_channel_index"] = str(n_real_channels)
                        if "cell" in lf_models:
                            params["lf_cell_channel_index"] = str(n_real_channels + 1)
                else:
                    # Enabled, models present, but nothing to predict on. Marking
                    # the stage complete here would leave downstream stages
                    # expecting virtual channels that were never written.
                    _release_label_free_resources(lf_model_pool, lf_scheduler)
                    raise ValueError(
                        f"Label-free prediction is enabled but no brightfield TIFFs for channel "
                        f"{bf_channel_idx} were found in {lf_raw_input}. "
                        f"Expected files named *_C{bf_channel_idx}_T*.tif. Check the Brightfield "
                        f"Channel setting in Load Data → Channel Specification, and the timepoint range."
                    )

                _release_label_free_resources(lf_model_pool, lf_scheduler)
                del lf_model_pool
                del lf_scheduler

                stages_run.append("label_free_prediction")
            else:
                raise FileNotFoundError(
                    f"Label-free prediction enabled but no models found in {label_free_model_dir}. "
                    f"Place config.yaml + model.ckpt in {label_free_model_dir}/nuclei/ "
                    f"and/or {label_free_model_dir}/cell/. "
                    f"If files exist but are symlinks, replace them with actual checkpoint files."
                )

        # Stage 2: Z-Attenuation Correction
        if z_attenuation:
            if progress_callback:
                progress_callback("preprocessing", current_stage, total_stages, "Z-attenuation correction...")
            current_stage += 1

            # Compose the FULL processing chain into the folder name, exactly as the
            # CZI/ND2 path does (`auto_output_base` above). The name is not
            # cosmetic: every later stage reconstructs the chain by string-matching
            # its INPUT folder's name, so a bare "AttenuationCorrected" erases the
            # upstream correction and mislabels everything downstream — a
            # fixed-offset chain then denoised into "Raw_AttenuationCorrected_
            # Denoised_Crop", which reads as though the offset step never ran.
            # Honour zatt_input_source, as the single-file path does. Without it the
            # TIFF-folder path could only ever feed z-attenuation from the previous
            # stage, while it DID honour denoise_input_source — an asymmetry with no
            # reason behind it, and one that makes a mis-chained run impossible to
            # correct without re-running the earlier stages.
            current_input = resolve_zatt_input_override(output_dir, current_input, params)

            za_folder = get_output_folder_name_with_crop(
                _attenuation_base_name_for_input(current_input, black_reference, black_reference_mode), params
            )
            za_output = output_dir / za_folder
            za_output.mkdir(parents=True, exist_ok=True)

            # Parse zatt_channels to get list of channel names to process
            zatt_channels_to_process = None
            zatt_channels_str = params.get("zatt_channels", "all") if params else "all"
            if zatt_channels_str and str(zatt_channels_str).lower() != "all":
                # Convert channel indices to channel names
                try:
                    channel_indices = [int(x.strip()) for x in str(zatt_channels_str).split(",") if x.strip()]
                    zatt_channels_to_process = []
                    for idx in channel_indices:
                        ch_name = params.get(f"ch{idx}_name", "") if params else ""
                        if ch_name:
                            zatt_channels_to_process.append(ch_name)
                    if zatt_channels_to_process:
                        logger.info(f"Z-attenuation channel filter: {zatt_channels_to_process}")
                except (ValueError, TypeError) as e:
                    logger.warning(f"Could not parse zatt_channels '{zatt_channels_str}': {e}, processing all channels")
                    zatt_channels_to_process = None

            # Check if current_input has scene subdirectories or files directly
            # Scene subdirs are named like {stem}_S0, {stem}_S1, etc.
            scene_subdirs = [d for d in current_input.iterdir() if d.is_dir() and _SCENE_DIR_RE.search(d.name)]

            # Get skip_if_exists setting
            zatt_skip = str(params.get("zatt_skip_if_exists", "True")).lower() in ("true", "1", "yes")

            if scene_subdirs:
                # Process each scene subdirectory (per-scene 2D detection)
                logger.info(f"Found {len(scene_subdirs)} scene subdirectory(s) to process")
                for scene_dir in scene_subdirs:
                    _check_preprocess_stop(params)  # issue #242
                    scene_out = za_output / scene_dir.name
                    scene_out.mkdir(parents=True, exist_ok=True)

                    if _is_single_z_scene(scene_dir):  # pragma: no cover
                        import shutil

                        for tif in sorted(list(scene_dir.glob("*.tif")) + list(scene_dir.glob("*.tiff"))):
                            dst = scene_out / tif.name
                            shutil.copy2(tif, dst)
                        logger.info(f"Pass-through copy for 2D data: {scene_dir.name}")
                        continue

                    if zatt_skip and _scene_output_present_and_complete(scene_out):
                        logger.info(f"Skipping z-attenuation for {scene_dir.name} (output exists)")
                        continue

                    run_z_attenuation_correction(
                        # Match the single-file path: run_z_attenuation_correction defaults to
                        # workers=2, which is near-serial. The TIFF-folder path passed nothing and
                        # so silently ran at that default while the ND2/CZI path used cpu_workers.
                        workers=_offset_workers(params),
                        slots_per_gpu=resolve_zatt_gpu_slots(params),
                        input_dir=str(scene_dir),
                        output_dir=str(scene_out),
                        z_model=z_attenuation_model,
                        use_gpu=str(params.get("zatt_use_gpu", "True")).lower() in ("true", "1", "yes")
                        if params
                        else True,
                        max_gain=float(params.get("zatt_max_gain", 10.0)) if params else 10.0,
                        skip_if_exists=zatt_skip,
                        save_plots=str(params.get("zatt_save_plots", "False")).lower() in ("true", "1", "yes")
                        if params
                        else False,
                        save_fits=str(params.get("zatt_save_fits", "False")).lower() in ("true", "1", "yes")
                        if params
                        else False,
                        debug_mode=str(params.get("debug_mode_preproc", "False")).lower() in ("true", "1", "yes")
                        if params
                        else False,
                        channels_to_process=zatt_channels_to_process,
                        params_dict=params,
                        regenerate_plots_only=str(params.get("zatt_regenerate_plots_only", "False")).lower()
                        in ("true", "1", "yes")
                        if params
                        else False,
                        stream_write=str(params.get("zatt_stream_write", "True")).lower() in ("true", "1", "yes")
                        if params
                        else True,
                    )
            else:
                # No scene subdirs - files are directly in current_input
                if _is_single_z_scene(current_input):  # pragma: no cover
                    import shutil

                    za_output.mkdir(parents=True, exist_ok=True)
                    for tif in sorted(list(current_input.glob("*.tif")) + list(current_input.glob("*.tiff"))):
                        dst = za_output / tif.name
                        shutil.copy2(tif, dst)
                    logger.info(f"Pass-through copy for 2D data: {current_input.name}")
                else:
                    run_z_attenuation_correction(
                        # Match the single-file path: run_z_attenuation_correction defaults to
                        # workers=2, which is near-serial. The TIFF-folder path passed nothing and
                        # so silently ran at that default while the ND2/CZI path used cpu_workers.
                        workers=_offset_workers(params),
                        slots_per_gpu=resolve_zatt_gpu_slots(params),
                        input_dir=str(current_input),
                        output_dir=str(za_output),
                        z_model=z_attenuation_model,
                        use_gpu=str(params.get("zatt_use_gpu", "True")).lower() in ("true", "1", "yes")
                        if params
                        else True,
                        max_gain=float(params.get("zatt_max_gain", 10.0)) if params else 10.0,
                        skip_if_exists=str(params.get("zatt_skip_if_exists", "True")).lower() in ("true", "1", "yes")
                        if params
                        else True,
                        save_plots=str(params.get("zatt_save_plots", "False")).lower() in ("true", "1", "yes")
                        if params
                        else False,
                        save_fits=str(params.get("zatt_save_fits", "False")).lower() in ("true", "1", "yes")
                        if params
                        else False,
                        debug_mode=str(params.get("debug_mode_preproc", "False")).lower() in ("true", "1", "yes")
                        if params
                        else False,
                        channels_to_process=zatt_channels_to_process,
                        params_dict=params,
                        regenerate_plots_only=str(params.get("zatt_regenerate_plots_only", "False")).lower()
                        in ("true", "1", "yes")
                        if params
                        else False,
                        stream_write=str(params.get("zatt_stream_write", "True")).lower() in ("true", "1", "yes")
                        if params
                        else True,
                    )
            current_input = za_output
            stages_run.append("z_attenuation")
            logger.info(f"Z-attenuation correction complete: {za_output}")

        # Stage 3: Denoising
        if denoise:
            if progress_callback:
                progress_callback("preprocessing", current_stage, total_stages, "Denoising...")
            current_stage += 1

            from .crop import get_crop_suffix

            # Determine denoise input based on denoise_input_source parameter
            denoise_input_source = params.get("denoise_input_source", "auto") if params else "auto"
            denoise_input = current_input  # Default to output of previous stage

            if denoise_input_source and denoise_input_source != "auto":
                # User specified explicit input source - find that folder
                suffix = get_crop_suffix(params)

                if denoise_input_source == "raw":
                    candidate = output_dir / f"Raw{suffix}"
                elif denoise_input_source == "blackref_corrected":
                    candidate = output_dir / f"FixedOffsetCorrected{suffix}"
                    if not candidate.exists():
                        candidate = output_dir / f"BROffsetCorrected{suffix}"
                elif denoise_input_source == "zatt_corrected":
                    # Must match what the z-attenuation stage actually wrote — the
                    # name is chain-qualified. The bare "AttenuationCorrected" here
                    # would silently miss the folder and fall back to the previous
                    # stage's output. The legacy unqualified name is accepted as a
                    # fallback so projects preprocessed before this fix still resolve.
                    candidate = output_dir / _zatt_output_folder_name(
                        output_dir, current_input, params, black_reference, black_reference_mode
                    )
                    if not candidate.exists():
                        candidate = output_dir / f"AttenuationCorrected{suffix}"
                elif denoise_input_source == "custom":
                    custom_path = params.get("denoise_input_path", "") if params else ""
                    candidate = Path(custom_path) if custom_path else current_input
                else:
                    candidate = current_input

                if candidate.exists():
                    denoise_input = candidate
                    logger.info(f"Denoise input source override: {denoise_input_source} -> {denoise_input}")
                else:
                    logger.warning(
                        f"Denoise input source '{denoise_input_source}' not found at {candidate}, using {current_input}"
                    )

            # Determine output folder name based on input source
            # Build folder name by preserving the full processing chain
            input_name = denoise_input.name.lower()

            # Determine base correction type
            if "fixedoffsetcorrected" in input_name:
                base_correction = "FixedOffsetCorrected"
            elif "brcorrected" in input_name or "broffsetcorrected" in input_name:
                base_correction = "BROffsetCorrected"
            else:
                base_correction = "Raw"

            # Check for attenuation correction in the chain
            has_attenuation = "attenuationcorrected" in input_name

            # Build the full folder name
            if has_attenuation:
                base_folder = f"{base_correction}_AttenuationCorrected_Denoised"
            else:
                base_folder = f"{base_correction}_Denoised"

            folder_name = get_output_folder_name_with_crop(base_folder, params)
            dn_output = output_dir / folder_name

            # Build params dict for denoise if not provided
            denoise_params = dict(staged_params) if staged_params else {}
            denoise_params["denoise_model"] = denoise_model

            # Get CP3 environment settings from params
            cp3_python = params.get("cp3_python", "") if params else ""
            cp3_env_name = params.get("cp3_env_name", "bfs2-cp3") if params else "bfs2-cp3"

            # Check if denoise_input has scene subdirectories or files directly
            scene_subdirs = [d for d in denoise_input.iterdir() if d.is_dir() and _SCENE_DIR_RE.search(d.name)]

            # Get skip_if_exists setting
            denoise_skip = str(params.get("denoise_skip_if_exists", "True")).lower() in ("true", "1", "yes")

            if scene_subdirs:
                # Process each scene subdirectory separately.
                # Per-timepoint skip logic lives inside denoise_cp3_parallel —
                # only skip here if ALL expected files are present.
                logger.info(f"Found {len(scene_subdirs)} scene subdirectory(s) for denoising")
                for scene_dir in scene_subdirs:
                    _check_preprocess_stop(params)  # issue #242
                    scene_out = dn_output / scene_dir.name

                    if denoise_skip and _denoise_scene_complete(scene_dir, scene_out, denoise_params):
                        logger.info(f"Skipping denoise for {scene_dir.name} (all outputs exist)")
                        continue

                    scene_out.mkdir(parents=True, exist_ok=True)

                    _run_checked_denoise(
                        raw_path=scene_dir,
                        output_dir=scene_out,
                        params=denoise_params,
                        cp3_python=cp3_python if cp3_python else None,
                        cp3_env_name=cp3_env_name,
                        denoise_cp3_fn=denoise_cp3,
                        debug_mode=params.get("debug_mode_preproc", False) if params else False,
                    )
            else:
                # No scene subdirs - process denoise_input directly
                if not (denoise_skip and _denoise_scene_complete(denoise_input, dn_output, denoise_params)):
                    _run_checked_denoise(
                        raw_path=denoise_input,
                        output_dir=dn_output,
                        params=denoise_params,
                        cp3_python=cp3_python if cp3_python else None,
                        cp3_env_name=cp3_env_name,
                        denoise_cp3_fn=denoise_cp3,
                        debug_mode=params.get("debug_mode_preproc", False) if params else False,
                    )
                else:
                    logger.info("Skipping denoise (all outputs exist)")
            current_input = dn_output
            stages_run.append("denoise")
            logger.info(f"Denoising complete: {dn_output}")

        if progress_callback:
            progress_callback("preprocessing", total_stages, total_stages, "Preprocessing complete")

        merged_idx, merge_method = _run_dual_nuclei_merge(current_input, params, stages_run)

        tiff_result: dict[str, Any] = {
            "output_dir": current_input,
            "stages_run": stages_run,
            "channels_processed": [],
            "success": True,
        }
        if merged_idx is not None:
            tiff_result["merged_nuclei_channel_index"] = merged_idx
            tiff_result["nuclei_merge_method"] = merge_method
        return tiff_result

    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        return {
            "output_dir": None,
            "stages_run": stages_run,
            "channels_processed": [],
            "success": False,
            "error": str(e),
        }
