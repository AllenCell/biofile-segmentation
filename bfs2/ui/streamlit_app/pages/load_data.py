"""
Load Data Page for BFS2 Streamlit UI.

Handles file/directory selection, CSV batch processing, metadata display,
image preview with preloading, and crop settings.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import os
import sys
import threading
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import streamlit as st

from bfs2.config.param_resolution import (
    channel_metadata_updates,
    label_free_channel_indices,
    plane_count_method_updates,
    voxel_param_updates,
)
from bfs2.config.params_io import resolve_merged_nuclei_channel_index
from bfs2.config.voxel_sampling import (
    FILE_REPORTED_NO_VALUE,
    VOXEL_FILE_RECORD_SUFFIX,
    voxel_follows_file,
)
from bfs2.io.formats import (
    DIRECTORY_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    detect_file_type,
    missing_plugin_hint,
)
from bfs2.io.metadata_extractor import get_zarr_parent_if_resolution_level, is_zarr_directory
from bfs2.io.plate_metadata import PLATE_COLUMNS, file_plate_values
from bfs2.utils.path_utils import is_url_path, safe_is_dir, safe_path_exists, scene_stem
from bfs2.utils.scene_selection import coerce_bool_series
from bfs2.utils.xp import HAS_CUPY

from ..assistant_panel import apply_assistant_preview_scene, pressed_by_assistant
from ..params import (
    get_cached_params_csv_path,
    get_param,
    get_params,
    set_param,
    update_params_in_csv,
)
from ..perf_helpers import (
    coerce_channel_index,
    file_table_signature,
    lru_put,
    preview_param_signature,
    resolve_stale_selection,
    tiff_layout_signature,
)
from ..state import add_completed_stage, get_state, set_state
from ..state_manager import sm
from ..ui_kit import advanced_expander, media_frame, page_header, section

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from bfs2.io.tiff_folder import TiffFolderLayout

# Bound for the module-level label-free caches (U22): keeps the most-recent
# predictions/predictors and evicts the oldest so they no longer grow without
# limit during long sessions.
_LF_PREDICTION_CACHE_MAX = 8
_LF_PREDICTOR_CACHE_MAX = 4


def _bump_file_table_version() -> None:
    """Force the file table widget to rebuild from current dataset state."""
    set_state("file_table_version", get_state("file_table_version", 0) + 1)


def _scenes_need_metadata(scenes: pd.Series) -> bool:
    """True when a file's rows still need a metadata read to label their scenes.

    If every row already has a non-empty ``scenes`` value, the (I/O-bound) ND2
    metadata read can be skipped — the normalization can't improve an already-set
    label enough to justify opening a remote/UNC file. This is what lets an
    already-populated file list (skill-generated, or GUI-saved) load instantly.
    """
    if len(scenes) == 0:
        return False
    return not (scenes.notna().all() and (scenes.astype(str).str.strip() != "").all())


def _read_metadata_concurrent(paths: list, nd2_reader_mode: str) -> dict:
    """Read ``get_cached_metadata`` for several files concurrently.

    The per-file reads are I/O-bound (remote S3 stream / SMB), so a small thread
    pool cuts wall-clock roughly linearly vs the old sequential loop. Streamlit's
    ScriptRunContext is propagated to the workers so ``@st.cache_data`` behaves and
    reads are cached (and their console output is still captured). Returns
    ``{path: meta|None}``. Never raises — a per-file failure yields ``None`` for
    that path so the sync degrades gracefully.

    The TIFF-layout cache-key component is computed per path here rather than
    passed in, so this prefetch and the per-row ``get_cached_metadata`` reads
    that follow it cannot key differently. One signature for a mixed filelist
    warmed entries the reads then missed, which is the whole prefetch wasted.
    """
    if not paths:
        return {}
    import threading
    from concurrent.futures import ThreadPoolExecutor

    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

        ctx = get_script_run_ctx()
    except Exception:  # noqa: BLE001 — ctx propagation is best-effort
        add_script_run_ctx = None  # type: ignore[assignment]
        ctx = None

    def _init() -> None:
        if add_script_run_ctx is not None and ctx is not None:
            add_script_run_ctx(threading.current_thread(), ctx)

    def _read(path: str) -> tuple[str, dict | None]:
        try:
            return path, get_cached_metadata(path, nd2_reader_mode, _current_tiff_layout_sig(path))
        except Exception:  # noqa: BLE001 — one bad file must not fail the whole sync
            return path, None

    str_paths = [str(p) for p in paths]
    max_workers = min(8, len(str_paths))
    with ThreadPoolExecutor(max_workers=max_workers, initializer=_init) as ex:
        return dict(ex.map(_read, str_paths))


def _inspector_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Pick the rows the Load Data file-inspector should offer.

    Prefer files that passed the on-disk existence check (``valid``). If *none*
    are valid — a windows/UNC (``\\\\allen\\...``) file list opened where that
    share isn't mounted, a remote URL, or a moved file — fall back to the
    ``selected`` rows so the inspector (and its parameter widgets) still render
    instead of the whole config UI vanishing. Returns ``(rows, unverified)``
    where ``unverified`` is True when the fallback was used (caller warns).
    """
    if "valid" in df.columns:
        valid_df = df[df["valid"].fillna(False).astype(bool)]
    else:
        valid_df = df
    if len(valid_df) > 0:
        return valid_df, False
    if "selected" in df.columns:
        fallback = df[df["selected"].fillna(False).astype(bool)]
    else:
        fallback = df
    return fallback, len(fallback) > 0


def _sync_load_data_widget_params(*, save: bool = True, backup: bool = False) -> dict[str, str]:
    """Persist current load-data widget state and return a fresh params snapshot."""
    from ..params import batch_update_params
    from ..widget_collectors import collect_load_data_widgets

    widget_values = collect_load_data_widgets()
    batch_update_params(widget_values, save=save, backup=backup)
    return get_params()


def _seed_persisted_widget_value(widget_key: str, persisted_value) -> None:
    """Initialize a load-data widget from persisted state only when that source changes."""
    sync_key = f"{widget_key}__persisted_value"
    persisted_signature = repr(persisted_value)
    if widget_key not in st.session_state or st.session_state.get(sync_key) != persisted_signature:
        st.session_state[widget_key] = persisted_value
        st.session_state[sync_key] = persisted_signature


def _parse_timepoint_range_value(tp_range: str) -> tuple[pd._libs.missing.NAType | int, pd._libs.missing.NAType | int]:
    """Parse a timepoint range string into nullable start/end values."""
    tp_range = str(tp_range or "").strip()
    tp_start_val, tp_end_val = pd.NA, pd.NA
    if not tp_range:
        return tp_start_val, tp_end_val
    if "-" in tp_range:
        parts = tp_range.split("-")
        try:
            tp_start_val = int(parts[0].strip())
            tp_end_val = int(parts[1].strip()) if len(parts) > 1 else tp_start_val
        except ValueError:
            pass
    else:
        try:
            tp_start_val = int(tp_range)
            tp_end_val = tp_start_val
        except ValueError:
            pass
    return tp_start_val, tp_end_val


def _persist_load_data_timepoint_range(widget_key: str, file_path: str) -> None:
    """Persist the edited load-data timepoint range and refresh the file table."""
    tp_range = str(st.session_state.get(widget_key, "") or "").strip()

    tp_start_val, tp_end_val = _parse_timepoint_range_value(tp_range)
    if tp_range and pd.isna(tp_start_val):
        st.error(
            f"Invalid timepoint range '{tp_range}'. Use a single integer (e.g. '3') or start-end range (e.g. '1-5')."
        )
        return

    set_param("tp_range", tp_range, save=True)
    st.session_state["tp_range"] = tp_range

    if pd.notna(tp_start_val):
        set_param("tp_start", str(tp_start_val), save=True)
        set_param("tp_end", str(tp_end_val), save=True)
    else:
        set_param("tp_start", "", save=True)
        set_param("tp_end", "", save=True)

    dataset_df = get_state("dataset_paths")
    if dataset_df is not None and file_path:
        if "tp_start" in dataset_df.columns:
            dataset_df["tp_start"] = pd.to_numeric(dataset_df["tp_start"], errors="coerce").astype("Int64")
        if "tp_end" in dataset_df.columns:
            dataset_df["tp_end"] = pd.to_numeric(dataset_df["tp_end"], errors="coerce").astype("Int64")
        dataset_df.loc[dataset_df["path"] == file_path, "tp_start"] = tp_start_val
        dataset_df.loc[dataset_df["path"] == file_path, "tp_end"] = tp_end_val
        set_state("dataset_paths", dataset_df)
        _bump_file_table_version()
        csv_path = get_state("csv_filepath")
        if csv_path:
            dataset_df.to_csv(csv_path, index=False)


def _persist_load_data_crop_min_component_pct(widget_key: str) -> None:
    """Persist the edited minimum component percentage without reusing the canonical widget key."""
    min_component_pct = float(st.session_state.get(widget_key, 30.0))
    set_param("crop_min_component_pct", str(min_component_pct), save=True)
    # Mirror the value into legacy aliases so any downstream collectors/actions
    # see the same persisted number during the rerun after the edit.
    st.session_state["crop_min_component_pct"] = min_component_pct
    st.session_state["csv_crop_min_component_pct"] = min_component_pct


def _get_crop_parallel_workers(params: dict, default: int = 4) -> int:
    """Return crop scene workers from preprocessing performance settings."""
    for key in ("parallel_scenes", "io_workers"):
        try:
            value = int(get_param(params, key, default))
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return default


def _get_effective_crop_parallel_workers(
    requested_workers: int,
    *,
    crop_use_gpu: bool,
    crop_gpu_scheduler,
) -> int:
    """
    Clamp load-data crop concurrency to actual GPU slot capacity when GPU ROI is enabled.

    This prevents the load-data executor from reading many full 3D scene volumes ahead of
    the GPU stage, which is what drives the severe IO slowdown and GPU-to-CPU fallback.
    """
    effective_workers = max(1, int(requested_workers))
    if not crop_use_gpu:
        return effective_workers

    if crop_gpu_scheduler is not None and getattr(crop_gpu_scheduler, "enabled", False):
        total_slots = max(1, int(getattr(crop_gpu_scheduler, "total_slots", 0) or 0))
        if effective_workers > total_slots:
            print(f"[CROP] Limiting parallel crop workers to GPU slots: {effective_workers} -> {total_slots}")
            effective_workers = total_slots
        return effective_workers

    # GPU crop requested but no usable scheduler to serialize per device. Running
    # ROI detection on multiple worker threads would launch concurrent CuPy on one
    # shared CUDA context and race free_all_blocks() -> cudaErrorIllegalAddress.
    # Fall back to serial GPU rather than unguarded parallel GPU.
    if effective_workers > 1:
        print(f"[CROP] No GPU scheduler available; serializing crop workers: {effective_workers} -> 1")
        effective_workers = 1
    return effective_workers


def _build_crop_gpu_scheduler(params: dict, *, use_gpu: bool):
    """Create a shared GPU scheduler for crop ROI detection.

    Pinned to one slot per physical device: crop ROI detection fans out into
    several GPU sub-detectors (object-count Z-extent, 3D bbox, MIP+Otsu XY) that
    all share the process-global CuPy memory pool and each call free_all_blocks().
    Running more than one worker per device concurrently races those frees against
    another worker's in-flight kernels -> use-after-free -> cudaErrorIllegalAddress
    that poisons the whole CUDA context (every position then fails). One slot per
    device makes acquire_any() serialize same-device work; distinct devices (one
    worker each) stay safe because CuPy's current device is thread-local.
    """
    if not use_gpu:
        return None

    try:
        from bfs2.utils.gpu_scheduler import GPUDeviceScheduler, resolve_gpu_devices
    except ImportError:
        return None

    raw_devices = get_param(params, "gpu_devices", get_param(params, "gpu_device", "0"))
    gpu_devices = resolve_gpu_devices(raw_devices, fallback=0, use_gpu=True)

    scheduler = GPUDeviceScheduler(
        devices=gpu_devices,
        slots_per_device=1,
        use_gpu=True,
        label="crop_roi",
    )
    return scheduler if scheduler.enabled else None


def _scene_display_label(scene_name: str, estimated_well_id: str | None = None) -> str:
    """Return the scene label shown in the UI and persisted to file-list CSVs."""
    if estimated_well_id is None:
        return str(scene_name)
    well_text = str(estimated_well_id).strip()
    if not well_text or well_text.lower() == "nan":
        return str(scene_name)
    return f"{scene_name} [{well_text}]"


def _expand_paths_to_per_scene_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Expand a skeleton paths CSV (one row per file) into one row per scene.

    Matches the shape produced by ``render_single_file_mode`` and the CLI's
    ``filelist_generator._expand_single_file`` so the file table, crop UI, and
    downstream pipeline all see the per-scene contract. No-op if every row
    already has a populated ``scene_index`` (i.e. the CSV is already expanded).
    """
    if df is None or len(df) == 0:
        return df
    if "scene_index" in df.columns and df["scene_index"].notna().all():
        return df

    nd2_mode = get_state("nd2_reader_mode") or "nd2_direct"

    # Warm the get_cached_metadata cache for every real file CONCURRENTLY before the
    # per-row loop below reads them one at a time. The reads are I/O-bound (remote S3
    # stream / SMB), so a filelist of many distinct files (one ND2 per position) was
    # the slow load: each row blocked on its own sequential read. Prefetching with the
    # same (path, nd2_mode, tiff_sig) cache key means the loop hits warm entries.
    prefetch_paths: list[str] = []
    seen_paths: set[str] = set()
    for _, row in df.iterrows():
        p = str(row.get("path", "") or "").strip()
        if p and p not in seen_paths and (is_url_path(p) or safe_path_exists(p)):
            seen_paths.add(p)
            prefetch_paths.append(p)
    if prefetch_paths:
        _read_metadata_concurrent(prefetch_paths, nd2_mode)

    expanded: list[dict] = []
    for _, row in df.iterrows():
        file_path = str(row.get("path", "") or "").strip()
        if not file_path:
            continue

        meta = None
        if is_url_path(file_path) or safe_path_exists(file_path):
            try:
                meta = get_cached_metadata(file_path, nd2_mode, _current_tiff_layout_sig(file_path))
            except Exception:
                meta = None

        if meta:
            num_scenes = int(meta.get("num_scenes", 1) or 1)
            scene_names = meta.get("scene_names") or [f"Scene {i}" for i in range(num_scenes)]
            estimated_well_ids = meta.get("estimated_well_ids") or []
        else:
            num_scenes = 1
            scene_names = ["Scene 0"]
            estimated_well_ids = []

        file_selected = bool(row.get("selected", True)) if pd.notna(row.get("selected", True)) else True
        valid_flag = bool(row.get("valid", True)) if pd.notna(row.get("valid", True)) else True
        plate_values = file_plate_values(row.to_dict(), num_scenes, file_path)
        for scene_idx in range(num_scenes):
            scene_name = scene_names[scene_idx] if scene_idx < len(scene_names) else f"Scene {scene_idx}"
            well_id = estimated_well_ids[scene_idx] if scene_idx < len(estimated_well_ids) else None
            expanded.append(
                {
                    "path": file_path,
                    "br_path": row.get("br_path", "") if "br_path" in df.columns else "",
                    "bead_path": row.get("bead_path", "") if "bead_path" in df.columns else "",
                    "scene_index": scene_idx,
                    "valid": valid_flag,
                    "selected": file_selected,
                    "scenes": _scene_display_label(scene_name, well_id),
                    "tp_start": row.get("tp_start", "") if "tp_start" in df.columns else "",
                    "tp_end": row.get("tp_end", "") if "tp_end" in df.columns else "",
                    "channels": row.get("channels", "") if "channels" in df.columns else "",
                    "crop_z_min": pd.NA,
                    "crop_z_max": pd.NA,
                    "crop_y_min": pd.NA,
                    "crop_y_max": pd.NA,
                    "crop_x_min": pd.NA,
                    "crop_x_max": pd.NA,
                    **plate_values,
                }
            )

    if not expanded:
        return df
    return pd.DataFrame(expanded)


def _load_file_list_csv_into_state(csv_path: Path, *, show_feedback: bool = False) -> bool:
    """Load a saved file-list CSV into the current Streamlit dataset state."""
    try:
        # Plate columns as text: a barcode 0012345 read as a number loses its zeros.
        df = pd.read_csv(csv_path, dtype=dict.fromkeys(PLATE_COLUMNS, "string"))
    except Exception as exc:
        if show_feedback:
            st.error(f"Failed to load {csv_path.name}: {exc}")
        return False

    if "File Path" in df.columns:
        df = df.rename(columns={"File Path": "path"})
    if "path" not in df.columns:
        if show_feedback:
            st.error(
                f"Invalid file paths CSV. Must have 'path' or 'File Path' column. Found: {list(df.columns)[:5]}..."
            )
        return False

    for col, default in [
        ("selected", True),
        ("scenes", "all"),
        ("tp_start", ""),
        ("tp_end", ""),
        ("channels", ""),
    ]:
        if col not in df.columns:
            df[col] = default
    for bool_col in ("selected", "valid"):
        if bool_col in df.columns:
            df[bool_col] = coerce_bool_series(df[bool_col])
    if "valid" not in df.columns:
        df["valid"] = df["path"].apply(lambda p: is_url_path(str(p)) or safe_path_exists(str(p)))

    # Skeleton CSVs (one row per file, no scene_index) must be expanded into
    # one row per scene before the rest of the pipeline sees them. Already-
    # expanded CSVs (with populated scene_index) are passed through unchanged.
    needs_expansion = "scene_index" not in df.columns or df["scene_index"].isna().any()
    if needs_expansion:
        try:
            with st.spinner(f"Enumerating scenes for {len(df)} file(s)..."):
                expanded_df = _expand_paths_to_per_scene_rows(df)
        except ValueError as exc:  # e.g. one Metadata_Well given for a file holding several scenes
            logger.error("Could not load the file list %s: %s", csv_path, exc)
            if show_feedback:
                st.error(f"Could not load the file list {csv_path.name}: {exc}")
            return False
        if expanded_df is not df:
            df = expanded_df
            # Persist the expanded schema (scene_index + crop columns) even
            # when row count is unchanged — otherwise the on-disk CSV stays
            # in skeleton form and re-expands on every reload.
            try:
                df.to_csv(csv_path, index=False)
            except Exception:
                pass

    previous_csv = get_state("csv_filepath")
    if previous_csv != str(csv_path):
        clear_file_caches()
        clear_dataset_state()

    set_state("dataset_paths", df)
    # A new table needs a fresh editor: a keyed st.data_editor re-applies its pending edits by
    # row position, so an edit made to the previous list would land on the new one.
    _bump_file_table_version()
    set_state("csv_filepath", str(csv_path))
    set_param("input_mode", "CSV File of Paths")
    set_param("raw", str(csv_path))
    set_param("file_list_csv", str(csv_path))

    if "br_path" in df.columns and len(df) > 0:
        br_path_val = df["br_path"].iloc[0]
        if pd.notna(br_path_val) and str(br_path_val).strip():
            set_state("br_path_input", str(br_path_val))
            # Persist canonical br_path so the collector/runner pick it up.
            set_param("br_path", str(br_path_val))

    if "bead_path" in df.columns and len(df) > 0:
        bead_path_val = df["bead_path"].iloc[0]
        if pd.notna(bead_path_val) and str(bead_path_val).strip():
            set_state("bead_path_input", str(bead_path_val))
            # Persist canonical bead_path so the collector/runner pick it up.
            set_param("bead_path", str(bead_path_val))

    if show_feedback:
        st.success(f"Loaded {len(df)} paths from {csv_path.name}")
    return True


# Check for optional imports
try:
    from bioio import BioImage

    BIOIO_AVAILABLE = True
except Exception:
    BIOIO_AVAILABLE = False

try:
    from PIL import Image

    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False

# Check for CuPy availability for GPU max projection. HAS_CUPY (imported at the
# top) is the shared probe, not the import: the projection below calls
# cp.asarray without a try/except, so on a host with no usable device the
# preview raised instead of falling back -- and the sidebar still reported
# "(GPU available)".
try:
    import cupy as cp
except Exception:
    cp = None


def sync_metadata_to_params(*, include_voxels: bool = True, clear_unknown: bool = True) -> None:
    """Re-sync channel metadata from bio_metadata to params.

    Channel names from the current file's metadata overwrite stale values from
    previously loaded files. Voxel sizes do too unless they hold a user
    override; see :func:`voxel_param_updates`.
    """
    meta = get_state("bio_metadata")
    if not meta:
        return

    # Channel count, names and the C<i> -> name map BR matching reads.
    for key, value in channel_metadata_updates(meta).items():
        set_param(key, value)

    # Sync num_timepoints so features page has current value
    if "num_timepoints" in meta:
        set_param("num_timepoints", str(meta["num_timepoints"]))

    # Voxel sizes follow this file unless the user overrode them -- this used to
    # overwrite unconditionally, so Save reverted a corrected Z spacing (#792). A
    # legacy project with no provenance record keeps the old overwrite. A TIFF
    # folder's metadata echoes the voxel params back (render_tiff_folder_setup owns
    # them), so its caller passes include_voxels=False.
    updates = voxel_param_updates(
        meta, get_params(), include_voxels=include_voxels, clear_unknown=clear_unknown, legacy_follows=True
    )
    for key, value in updates.items():
        set_param(key, value)


def gpu_max_projection(volume: np.ndarray) -> np.ndarray:
    """
    Compute max projection along Z axis using GPU if available.

    Parameters
    ----------
    volume : np.ndarray
        3D array (Z, Y, X)

    Returns
    -------
    np.ndarray
        2D max projection (Y, X)
    """
    if HAS_CUPY and cp is not None:
        t_start = time.perf_counter()
        vol_gpu = cp.asarray(volume)
        max_proj_gpu = vol_gpu.max(axis=0)
        result = cp.asnumpy(max_proj_gpu)
        # Free GPU memory
        del vol_gpu, max_proj_gpu
        cp.get_default_memory_pool().free_all_blocks()
        t_elapsed = (time.perf_counter() - t_start) * 1000
        print(f"[GPU] Max projection computed in {t_elapsed:.1f}ms")
        return result
    else:
        print("[GPU] CuPy not available, falling back to CPU")
        return volume.max(axis=0)


@st.cache_resource(ttl=600, show_spinner=False)
def get_cached_bioimage(file_path: str, scene: int = 0):
    """Get cached BioImage reader."""
    if not BIOIO_AVAILABLE:
        return None
    try:
        reader = BioImage(file_path)
        if scene > 0:
            reader.set_scene(scene)
        return reader
    except Exception as e:
        print(f"Failed to load BioImage: {e}")
        return None


def _current_tiff_layout_sig(file_path: str | None = None) -> str:
    """Signature of the current TIFF-folder layout params (U30).

    Passed as an explicit cache-key argument to ``get_cached_metadata`` so the
    cached result is invalidated when the layout (regex / scene layout / voxel
    sizes) changes — these were previously read via ``get_params()`` *inside*
    the cached body, so they stayed stale until the TTL expired.

    Only TIFF folders get a real signature. Every other format reads its voxel
    sizes out of its own metadata, and loading that metadata writes them back
    into params (``sync_metadata_to_params``), so folding those params into the
    key made the cached call invalidate itself: load -> write voxel params ->
    new key -> miss -> full re-extraction on the next rerun. On a remote CZI
    that is a ~4.6s subblock-directory re-parse per interaction. Passing the
    path lets non-TIFF formats key on a constant and actually stay cached.
    """
    try:
        if file_path is not None and not _directory_is_tiff_folder(file_path):
            return ""
        params = get_params()
        regex = str(get_param(params, "tiff_filename_regex", "") or "").strip()
        kind = str(get_param(params, "tiff_scene_layout", "auto") or "auto")
        vxy = str(get_param(params, "voxel_xy_um", "") or "").strip()
        vz = str(get_param(params, "voxel_z_um", "") or "").strip()
        return tiff_layout_signature(regex, kind, vxy, vz)
    except Exception:  # noqa: BLE001
        return ""


@st.cache_data(ttl=600, show_spinner=False)
def get_cached_metadata(
    file_path: str,
    nd2_reader_mode: str = "nd2_direct",  # Cache key includes reader mode for proper invalidation
    tiff_layout_sig: str = "",  # Cache key includes TIFF-folder layout signature (U30)
) -> dict | None:
    """Get cached metadata from a bioimage file.

    For ND2 files with nd2_direct mode, uses RemoteND2Reader via extract_metadata()
    for accurate timepoint/scene parsing. For other cases, uses BioImage.

    Args:
        file_path: Path to the file
        nd2_reader_mode: ND2 reader mode ("nd2_direct" or "bioio") for cache key

    Note: Cache is cleared via clear_file_caches() when switching files.
    """
    import sys
    import traceback

    # This print only fires on cache MISS (full extraction).
    # @st.cache_data skips the function body entirely on cache hits.
    caller = traceback.extract_stack(limit=3)[0]
    sys.stderr.write(
        f"[metadata] CACHE MISS — full extraction for {Path(file_path).name} "
        f"(called from {caller.filename}:{caller.lineno})\n"
    )

    from bfs2.io.remote_file_utils import get_file_extension

    # TIFF-folder fast path — runs without bioio. Uses the same shared
    # predicate (_directory_is_tiff_folder) as the Load Data routing so
    # single-path and cached-metadata flows never disagree.
    if _directory_is_tiff_folder(file_path):
        try:
            from bfs2.io.metadata_extractor import extract_metadata

            # Reconstruct layout from session params (set by render_tiff_folder_setup).
            img_meta = extract_metadata(file_path, tiff_layout=tiff_layout_from_params(file_path))
            meta = {
                "dims": img_meta.dims,
                "shape": list(img_meta.shape),
                "num_scenes": img_meta.n_scenes,
                "scenes": img_meta.scene_names,
                "scene_names": img_meta.scene_names,
                "num_timepoints": img_meta.n_timepoints,
                "num_channels": img_meta.n_channels,
                "num_z": img_meta.shape[2] if len(img_meta.shape) > 2 else 1,
                "channels": img_meta.channel_names,
                "voxel_size_x_um": img_meta.voxel_size_x_um,
                "voxel_size_y_um": img_meta.voxel_size_y_um,
                "voxel_size_z_um": img_meta.voxel_size_z_um,
                "time_interval_ms": img_meta.time_interval_ms,
            }
            # Timepoint selections count 1..N; the filenames may number their
            # timepoints differently. Show both so "1-200" does not look wrong
            # next to files called TP100..TP299.
            labels = img_meta.timepoint_labels
            if labels:
                meta["timepoint_labels"] = f"TP{min(labels)}-TP{max(labels)}"
                meta["timepoint_selection_hint"] = (
                    f"tp_range counts 1-{len(labels)} (1 = TP{min(labels)}, {len(labels)} = TP{max(labels)})"
                )
            if img_meta.voxel_size_x_um and img_meta.voxel_size_z_um:
                meta["anisotropy_ratio"] = img_meta.voxel_size_z_um / img_meta.voxel_size_x_um
            return meta
        except Exception as e:  # noqa: BLE001
            print(f"TIFF-folder metadata extraction failed: {e}")
            return None

    # Use ND2Reader for ALL ND2 files (much faster than BioImage)
    if get_file_extension(file_path) == "nd2":
        try:
            from bfs2.io.metadata_extractor import extract_metadata
            from bfs2.io.remote_file_utils import RemoteND2Reader

            img_meta = extract_metadata(file_path)
            # Convert ImageMetadata to dict format expected by UI
            # scene_names is needed by render_crop_settings for scene selector
            # scene_names comes from _parse_position_arrays() which uses actual frame data
            scene_names_list = (
                img_meta.scene_names if img_meta.scene_names else [f"Scene {i}" for i in range(img_meta.n_scenes)]
            )
            num_scenes_actual = len(scene_names_list)
            meta = {
                "dims": img_meta.dims,
                "shape": list(img_meta.shape),
                "num_scenes": num_scenes_actual,
                "scenes": scene_names_list,
                "scene_names": scene_names_list,  # Also store as scene_names for crop settings
                "scene_positions": img_meta.scene_positions,  # XY positions in um
                "estimated_well_ids": img_meta.estimated_well_ids,  # Estimated well IDs
                "num_timepoints": img_meta.n_timepoints,
                "num_channels": img_meta.n_channels,
                "num_z": img_meta.shape[2] if len(img_meta.shape) > 2 else 1,  # Z from shape
                "channels": img_meta.channel_names,
                "voxel_size_x_um": img_meta.voxel_size_x_um,
                "voxel_size_y_um": img_meta.voxel_size_y_um,
                "voxel_size_z_um": img_meta.voxel_size_z_um,
                "time_interval_ms": img_meta.time_interval_ms,  # Time interval between TPs
            }
            if img_meta.voxel_size_x_um and img_meta.voxel_size_z_um:
                meta["anisotropy_ratio"] = img_meta.voxel_size_z_um / img_meta.voxel_size_x_um

            # Get channel_stats from RemoteND2Reader (includes mode, P99, P99.9)
            try:
                with RemoteND2Reader(file_path) as reader:
                    if hasattr(reader, "channel_stats") and reader.channel_stats:
                        meta["channel_stats"] = reader.channel_stats
            except Exception as e:
                print(f"Could not get channel_stats: {e}")

            return meta
        except Exception as e:
            print(f"Could not read metadata: {e}")
            return None

    # Use CZIReader (pylibczirw) for CZI files (metadata-only, no pixel loading)
    if get_file_extension(file_path) == "czi":
        try:
            from bfs2.io.czi_channel_metadata import parse_czi_scene_names, parse_czi_xml_metadata
            from bfs2.io.czi_reader import CZIReader

            print(f"[CZI] Fast metadata path for: {file_path}")
            with CZIReader(file_path) as czi:
                num_t = czi.num_timepoints
                num_c = czi.num_channels
                num_z = czi.num_z
                num_y, num_x = czi.scene_shape(0)
                # CZI scene indices are not always 0-based (split acquisitions
                # can start at S=65); CZIReader keeps the file's real indices.
                czi_scene_indices = czi.scene_indices
                num_scenes = czi.num_scenes
                voxel_x, voxel_y, voxel_z = czi.pixel_size_xy, czi.pixel_size_y, czi.pixel_size_z
                xml_str = czi.get_xml_metadata()

            # Matches the ``shape`` list built below, which is display-only.
            dims_str = "TCZYX"
            # Matches bioio-czi's naming (Scene.Name + Shape.Name), resolved
            # against the file's real scene indices so split files like (66).czi
            # line up.
            scene_names = parse_czi_scene_names(xml_str, czi_scene_indices)
            # Shared with _extract_metadata_czi so both CZI metadata paths report
            # the same channel names for a given file.
            channels = [ch.label for ch in parse_czi_xml_metadata(xml_str).channels]

            # Ensure channel count matches dims
            if len(channels) < num_c:
                channels = [f"Ch{i}" for i in range(num_c)]

            meta = {
                "dims": dims_str,
                "shape": [num_t, num_c, num_z, num_y, num_x],
                "num_scenes": num_scenes,
                "scenes": scene_names,
                "scene_names": scene_names,
                "num_timepoints": num_t,
                "num_channels": num_c,
                "num_z": num_z,
                "channels": channels[:num_c],
            }
            if voxel_x:
                meta["voxel_size_x_um"] = voxel_x
            if voxel_y:
                meta["voxel_size_y_um"] = voxel_y
            if voxel_z:
                meta["voxel_size_z_um"] = voxel_z
            if voxel_x and voxel_z:
                meta["anisotropy_ratio"] = voxel_z / voxel_x
            return meta
        except Exception as e:
            # Falling back to BioImage only helps where it can actually read the
            # file. libCZI streams local paths and http(s), and CZIReader
            # presigns s3:// to https, so for those the CZIReader failure above
            # IS the failure — BioImage would just re-fail on the missing GPL
            # plugin and bury the real cause behind "install the czi extra".
            # Only gs://-style schemes, which libCZI cannot stream, have
            # anything to gain from the fallback (#591).
            from bfs2.io.remote_file_utils import czi_url_needs_bioio_plugin

            if not czi_url_needs_bioio_plugin(file_path):
                print(f"CZI metadata read failed: {e}")
                return None
            print(f"CZI fast metadata failed, falling back to BioImage: {e}")

    # For local files and non-ND2/CZI remote files, use BioImage
    if not BIOIO_AVAILABLE:
        return None
    try:
        from bfs2.io.metadata_extractor import bioimage_channel_names, ngff_time_interval_ms
        from bfs2.io.remote_file_utils import get_bioimage_kwargs

        remote_kwargs = get_bioimage_kwargs(file_path)
        reader = BioImage(file_path, **remote_kwargs)
        num_scenes = len(reader.scenes) if hasattr(reader, "scenes") else 1
        scene_list = list(reader.scenes) if hasattr(reader, "scenes") else []
        num_channels = reader.dims.C if hasattr(reader.dims, "C") else 1
        # The names extract_metadata (and so Claude) reports: read raw, a TIFF's "Channel:0:0"
        # placeholder fought the assistant's "Channel_0" every time the input changed.
        local_tiff = None if is_url_path(file_path) else Path(file_path)
        if local_tiff is not None and not local_tiff.name.lower().endswith((".tif", ".tiff")):
            local_tiff = None
        meta = {
            "dims": str(reader.dims),
            "shape": list(reader.shape),
            "num_scenes": num_scenes,
            "scenes": scene_list,
            "scene_names": scene_list if scene_list else [f"Scene {i}" for i in range(num_scenes)],
            "num_timepoints": reader.dims.T if hasattr(reader.dims, "T") else 1,
            "num_channels": num_channels,
            "num_z": reader.dims.Z if hasattr(reader.dims, "Z") else 1,
            "channels": bioimage_channel_names(reader, num_channels, local_tiff),
        }
        if hasattr(reader, "physical_pixel_sizes"):
            pps = reader.physical_pixel_sizes
            if pps.X:
                meta["voxel_size_x_um"] = pps.X
            if pps.Y:
                meta["voxel_size_y_um"] = pps.Y
            if pps.Z:
                meta["voxel_size_z_um"] = pps.Z
            if pps.X and pps.Z:
                meta["anisotropy_ratio"] = pps.Z / pps.X
        if detect_file_type(file_path) in ("ome_zarr", "zarr"):
            # The rule extract_metadata (and so Claude) applies, so the interval widget agrees.
            meta["time_interval_ms"] = ngff_time_interval_ms(
                getattr(reader.metadata, "attributes", None), reader.current_scene_index
            )
        return meta
    except Exception as e:
        print(f"Could not read metadata: {e}")
        return None


# Layouts resolved on the main thread, keyed by input path. Batch crop fans
# scenes out to a ThreadPoolExecutor, and a worker thread has no Streamlit
# ScriptRunContext — ``st.session_state`` there is a fresh empty proxy, so
# ``get_params()`` would quietly return defaults and the layout would reparse
# filenames under the wrong regex/kind, remapping every scene index. Threads
# reuse the snapshot for THEIR OWN path: a bare global would let one Streamlit
# session's layout be applied to another session's data, since all sessions
# share this process.
_tiff_layout_snapshots: dict[str, TiffFolderLayout] = {}
_tiff_layout_lock = threading.Lock()


def _has_script_run_ctx() -> bool:
    """True when the caller can legitimately read ``st.session_state``."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:  # noqa: BLE001 — Streamlit internals moved; assume no ctx
        return False


def tiff_layout_from_params(file_path: str | None = None) -> TiffFolderLayout:
    """Rebuild the folder-of-TIFs layout from the persisted params.

    ``render_tiff_folder_setup`` writes ``tiff_scene_layout`` /
    ``tiff_filename_regex`` / ``voxel_*_um``; every consumer (metadata,
    preview, crop) must reconstruct the same layout or they disagree on scene
    count and filename parsing.

    Off the main thread the params are unreadable, so the layout most recently
    resolved with a live session context is reused instead.
    """
    from bfs2.io.tiff_folder import AUTO_REGEX, TiffFolderLayout

    key = str(file_path) if file_path is not None else ""

    if not _has_script_run_ctx():
        with _tiff_layout_lock:
            snapshot = _tiff_layout_snapshots.get(key)
        if snapshot is not None:
            return snapshot

    params = get_params()
    regex = str(get_param(params, "tiff_filename_regex", "") or "").strip()
    if not regex:
        # Blank means "work it out from the filenames", not "use the STC preset".
        # Resolving it to a fixed preset here kept AUTO_REGEX unreachable from
        # every UI consumer, which is why changing the dataclass default alone
        # did not fix a folder the presets do not match.
        regex = AUTO_REGEX
    kind = str(get_param(params, "tiff_scene_layout", "auto") or "auto")

    def _opt_float(key: str) -> float | None:
        val = str(get_param(params, key, "") or "").strip()
        if not val:
            return None
        try:
            return float(val)
        except ValueError:
            return None

    layout = TiffFolderLayout(
        kind=kind,  # type: ignore[arg-type]
        regex=regex,
        voxel_xy_um=_opt_float("voxel_xy_um"),
        voxel_z_um=_opt_float("voxel_z_um"),
    )
    with _tiff_layout_lock:
        _tiff_layout_snapshots[key] = layout
    return layout


@st.cache_data(ttl=600, show_spinner=False)
def _cached_tiff_folder_scan(file_path: str, kind: str, regex: str) -> pd.DataFrame:
    """Cache the folder walk + filename parse behind the layout that drives it.

    Every preview slice and crop volume needs this table; rescanning a folder
    of thousands of TIFs per channel per timepoint makes the preview crawl.
    Voxel overrides are not part of the key — they do not affect the scan.
    """
    from bfs2.io.tiff_folder import TiffFolderLayout, scan_tiff_folder

    return scan_tiff_folder(Path(file_path), TiffFolderLayout(kind=kind, regex=regex))  # type: ignore[arg-type]


def _load_tiff_folder_zstack(file_path: str, timepoint: int, channel: int, scene: int = 0) -> np.ndarray | None:
    """Load one (Z, Y, X) volume from a folder-of-TIFs input.

    ``timepoint`` is 0-based here (the preview/crop convention).
    ``load_zstack_from_tiff_folder`` matches the **absolute** ``T`` the filenames
    carry, which is not the same thing: a stitched series numbered TP100..TP299
    has no ``T=1``, so shifting to 1-based and passing it through matched nothing
    and the histogram reported "Could not load volume".
    """
    from bfs2.io.tiff_folder import load_zstack_from_tiff_folder, resolve_absolute_timepoint

    layout = tiff_layout_from_params(file_path)
    try:
        df = _cached_tiff_folder_scan(file_path, layout.kind, layout.regex)
        return load_zstack_from_tiff_folder(
            Path(file_path),
            scene_idx=scene,
            t=resolve_absolute_timepoint(df, scene, int(timepoint) + 1),
            c=int(channel),
            layout=layout,
            df=df,
        )
    except Exception as e:  # noqa: BLE001
        print(f"Failed to load TIFF-folder Z-stack (T={timepoint}, C={channel}, S={scene}): {e}")
        return None


def _load_zstack_for_crop_uncached(file_path: str, timepoint: int, channel: int, scene: int = 0) -> np.ndarray | None:
    """Load a Z-stack for crop calculation without using Streamlit cache.

    Handles both local files (via BioImage) and remote ND2 files (via RemoteND2Reader).

    Args:
        file_path: Path to the file (local or URL)
        timepoint: Timepoint index
        channel: Channel index
        scene: Scene index

    Returns:
        3D numpy array (Z, Y, X) or None on error

    This loader is used by batch crop mode so full scene volumes are released
    promptly instead of being retained in the 10 minute Streamlit cache.
    """
    from bfs2.io.remote_file_utils import get_file_extension

    print(f"[CROP] Requesting Z-stack: T={timepoint}, C={channel}, S={scene}")

    # Folder-of-TIFs — read through tiff_folder, which BioImage cannot open.
    if _directory_is_tiff_folder(file_path):
        return _load_tiff_folder_zstack(file_path, timepoint, channel, scene)

    # Use ND2Reader for all ND2 files (much faster than BioImage)
    if get_file_extension(file_path) == "nd2":
        try:
            from bfs2.io.remote_file_utils import RemoteND2Reader

            reader_type = "remote" if is_url_path(file_path) else "local"
            print(f"[CROP] Using ND2Reader ({reader_type}) for: {file_path[:80]}...")
            with RemoteND2Reader(file_path) as reader:
                print(f"[CROP] File has {reader.num_timepoints}T x {reader.num_channels}C x {reader.num_z}Z")
                vol = reader.read_zstack(t=timepoint, c=channel, s=scene)
                print(f"[CROP] Received volume shape: {vol.shape}, dtype: {vol.dtype}")
                return vol
        except Exception as e:
            print(f"Failed to get Z-stack for crop (ND2Reader): {e}")
            import traceback

            traceback.print_exc()
            return None

    # Use CZIReader (pylibczirw) for CZI files (fast, no BioImage dependency)
    if get_file_extension(file_path) == "czi":
        try:
            from bfs2.io.czi_reader import CZIReader

            print(f"[CROP] Using CZIReader for: {Path(file_path).name}")
            with CZIReader(file_path) as czi:
                data = czi.read_zstack(t=timepoint, c=channel, s=scene)
            print(f"[CROP] CZI volume shape: {data.shape}, dtype: {data.dtype}")
            return data
        except Exception as e:
            print(f"Failed to get Z-stack for crop (CZIReader): {e}")
            import traceback

            traceback.print_exc()
            return None

    # For non-ND2/CZI files, use BioImage
    try:
        bio = get_cached_bioimage(file_path, scene)
        if bio is None:
            return None
        lazy_vol = bio.get_image_dask_data("ZYX", T=timepoint, C=channel)
        return lazy_vol.compute()
    except Exception as e:
        print(f"Failed to get Z-stack for crop: {e}")
        return None


@st.cache_data(ttl=600, show_spinner=False)
def get_cached_zstack_for_crop(file_path: str, timepoint: int, channel: int, scene: int = 0) -> np.ndarray | None:
    """Get cached Z-stack for interactive crop calculation."""
    return _load_zstack_for_crop_uncached(file_path, timepoint, channel, scene)


# Module-level thread-safe caches for LF prediction used by threaded batch crop.
# Streamlit session_state is not accessible from background threads, so predictors
# and prediction results are stored here with a threading.Lock for safety.
_lf_predictor_cache: dict[str, dict] = {}
_lf_predictor_lock = threading.Lock()
_lf_prediction_cache: dict[str, dict] = {}
_lf_prediction_lock = threading.Lock()


def load_lf_preview_input(
    file_path: str,
    timepoint: int,
    bf_channel: int,
    scene: int,
    temporal_context: int,
    zstack_loader,
    window: tuple[int, int] | None = None,
) -> np.ndarray | None:
    """Brightfield input for a label-free preview: frame ``timepoint`` (0-based), or t-k..t+k stacked.

    With temporal context k the frames come from the same file and scene, the edge frame repeated
    at the file's first and last timepoint, or at ``window``'s (0-based, inclusive: a run's
    tp_range) as the preprocessing run does. ``None`` when a frame cannot be read, or the file's
    metadata does not give its timepoint count.
    """
    from bfs2.preprocessing.label_free_temporal import load_context_frames

    if not temporal_context:
        return zstack_loader(file_path, timepoint, bf_channel, scene)
    # Keyed like every other metadata lookup, so a changed TIFF-folder layout cannot reuse an old timepoint count.
    try:
        nd2_mode = get_state("nd2_reader_mode") or "nd2_direct"
    except Exception:  # noqa: BLE001 - no Streamlit session in a background crop thread
        nd2_mode = "nd2_direct"
    meta = get_cached_metadata(file_path, nd2_mode, _current_tiff_layout_sig(file_path)) or {}
    n_timepoints = int(meta.get("num_timepoints") or 0)
    if n_timepoints < 1:
        print(f"[CROP LF] lf_temporal_context={temporal_context} needs the timepoint count of {file_path}; none found")
        return None
    first, last = 0, n_timepoints - 1
    if window is not None:
        first, last = max(first, window[0]), min(last, window[1])
    return load_context_frames(
        lambda t: zstack_loader(file_path, t, bf_channel, scene), timepoint, temporal_context, first, last
    )


def _run_lf_prediction_cached(
    file_path: str,
    timepoint: int,
    scene: int,
    params: dict,
    zstack_loader=None,
) -> dict[str, np.ndarray] | None:
    """Run label-free prediction once and cache all model outputs.

    Loads the brightfield channel, runs ALL label-free models (nuclei + cell),
    and stores results in session state so subsequent requests for different
    virtual channels reuse the same prediction.

    Returns dict mapping model name -> predicted volume, or None on error.
    """
    from bfs2.preprocessing.label_free_temporal import resolve_lf_temporal_context
    from bfs2.preprocessing.label_free_z_resample import resolve_lf_z_resample_factor

    try:
        z_resample_factor = resolve_lf_z_resample_factor(params)
        temporal_context = resolve_lf_temporal_context(params)
    except ValueError as e:
        print(f"[CROP LF] {e}")
        return None

    # Check module-level cache first (thread-safe; session_state inaccessible from threads)
    cache_key = f"_lf_crop_cache_{file_path}_{timepoint}_{scene}_{z_resample_factor}"
    if temporal_context:
        cache_key += f"_tc{temporal_context}"
    lf_selection = str(get_param(params, "lf_models_to_run", "both")).strip().lower()
    if lf_selection not in ("both", "all"):
        cache_key += f"_{lf_selection}"
    with _lf_prediction_lock:
        cached = _lf_prediction_cache.get(cache_key)
    if cached is not None:
        print(f"[CROP LF] Using cached prediction (T={timepoint}, S={scene})")
        return cached

    from bfs2.preprocessing.label_free_prediction import (
        LabelFreePredictor,
        discover_models,
        select_models_to_run,
    )

    bf_ch = int(get_param(params, "bf_channel_index", -1))
    if bf_ch < 0:
        print("[CROP LF] Brightfield channel not set — cannot run label-free prediction")
        return None
    model_dir = get_param(params, "label_free_model_dir", "models/labelfree")
    variant = get_param(params, "lf_model_variant", "")
    backend = get_param(params, "label_free_backend", "tensorrt")

    # Load brightfield volume
    print(f"[CROP LF] Loading brightfield C={bf_ch}, T={timepoint}, S={scene}")
    loader = zstack_loader if zstack_loader is not None else get_cached_zstack_for_crop
    bf_vol = load_lf_preview_input(file_path, timepoint, bf_ch, scene, temporal_context, loader)
    if bf_vol is None:
        print("[CROP LF] Failed to load brightfield volume")
        return None

    try:
        # Resolve model dir path
        model_path = Path(model_dir)
        if not model_path.is_absolute() and not model_path.exists():
            # get_state accesses Streamlit session_state; guard against NoSessionContext
            # when called from a background thread during batch crop.
            try:
                project_root = Path(get_state("project_root", "project"))
            except Exception:
                project_root = Path("project")
            for candidate in [project_root / model_path, project_root.parent / model_path]:
                if candidate.exists():
                    model_path = candidate
                    break

        # Detect available GPUs for multi-GPU distribution
        import torch

        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        gpu_devices = list(range(n_gpus)) if n_gpus > 0 else []

        # Cache loaded predictors in module-level dict (thread-safe) to avoid reloading from disk
        _predictor_cache_key = (
            f"_lf_predictors_{model_path}_{variant}_{backend}_{n_gpus}_{z_resample_factor}_tc{temporal_context}"
            f"_{lf_selection}"
        )
        with _lf_predictor_lock:
            predictors = _lf_predictor_cache.get(_predictor_cache_key)
        if predictors is None:
            print(
                f"[CROP LF] Loading models from {model_path} (variant={variant}, backend={backend}, GPUs={gpu_devices})"
            )
            configs = discover_models(model_path, variant=variant)
            if not configs and not variant:
                # Auto-detect variant when none is set (e.g., models/labelfree/Nikon_40x_WI_case0/nuclei/)
                from bfs2.preprocessing.label_free_prediction import discover_model_variants

                detected = discover_model_variants(model_path)
                if detected:
                    variant = detected[0]
                    print(f"[CROP LF] Auto-detected variant: {variant}")
                    configs = discover_models(model_path, variant=variant)
            # Only the compartments the run predicts: a model trained with another temporal context
            # refuses to load, and one the run does not use must not take the preview down with it.
            configs = select_models_to_run(configs, lf_selection)
            if not configs:
                print(f"[CROP LF] No models found in {model_path}")
                return None

            # Load each model on a different GPU (round-robin)
            predictors = {}
            for i, (name, cfg) in enumerate(configs.items()):
                device = f"cuda:{gpu_devices[i % len(gpu_devices)]}" if gpu_devices else "cpu"
                print(f"[CROP LF] Loading '{name}' on {device}")
                predictors[name] = LabelFreePredictor(
                    config_path=cfg.config_path,
                    ckpt_path=cfg.ckpt_path,
                    device=device,
                    backend=backend,
                    overlap=0.25,
                    sw_batch_size=4,
                    z_resample_factor=z_resample_factor,
                    temporal_context=temporal_context,
                )
            with _lf_predictor_lock:
                lru_put(_lf_predictor_cache, _predictor_cache_key, predictors, _LF_PREDICTOR_CACHE_MAX)
        else:
            print(f"[CROP LF] Using cached predictors: {list(predictors.keys())}")

        # Run all models in parallel across GPUs
        import time as _lf_time

        _lf_start = _lf_time.perf_counter()
        results = {}
        model_names = list(predictors.keys())

        if len(model_names) > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            def _predict_one(name):
                t0 = _lf_time.perf_counter()
                result = predictors[name].predict(bf_vol)
                dt = _lf_time.perf_counter() - t0
                dev = predictors[name].device
                print(f"[CROP LF] '{name}' complete on {dev}: shape={result.shape} in {dt:.1f}s")
                return name, result

            with ThreadPoolExecutor(max_workers=len(model_names)) as executor:
                futures = {executor.submit(_predict_one, n): n for n in model_names}
                for future in as_completed(futures):
                    name, result = future.result()
                    results[name] = result
        else:
            for name in model_names:
                print(f"[CROP LF] Running '{name}' prediction on shape {bf_vol.shape}")
                results[name] = predictors[name].predict(bf_vol)
                print(f"[CROP LF] '{name}' complete: shape={results[name].shape}")

        _lf_elapsed = _lf_time.perf_counter() - _lf_start
        print(f"[CROP LF] All predictions complete in {_lf_elapsed:.1f}s (backend={backend}, GPUs={gpu_devices})")

        # Cache in module-level dict (thread-safe, LRU-bounded — U22)
        with _lf_prediction_lock:
            lru_put(_lf_prediction_cache, cache_key, results, _LF_PREDICTION_CACHE_MAX)
        return results
    except Exception as e:
        print(f"[CROP LF] Prediction failed: {e}")
        import traceback

        traceback.print_exc()
        return None


def _get_lf_zstack_for_crop(
    file_path: str,
    timepoint: int,
    lf_channel_idx: int,
    scene: int,
    params: dict,
    zstack_loader=None,
) -> np.ndarray | None:
    """Get a label-free predicted z-stack for a virtual channel.

    Uses cached prediction results — runs prediction only on first call
    for a given file/timepoint/scene combination.
    """
    n_real = int(get_param(params, "channel_count", 1))
    print(f"[CROP LF] lf_channel_idx={lf_channel_idx}, channel_count={n_real}")

    # Map virtual channel index to model name
    lf_offset = lf_channel_idx - n_real
    model_names = {0: "nuclei", 1: "cell"}
    target_model = model_names.get(lf_offset)
    if target_model is None:
        print(f"[CROP LF] Unknown LF channel offset {lf_offset} (lf_channel_idx={lf_channel_idx}, n_real={n_real})")
        return None

    # Get or run cached prediction
    predictions = _run_lf_prediction_cached(file_path, timepoint, scene, params, zstack_loader=zstack_loader)
    if predictions is None:
        return None

    if target_model not in predictions:
        print(f"[CROP LF] Model '{target_model}' not in predictions: {list(predictions.keys())}")
        return None

    return predictions[target_model]


@st.cache_data(ttl=600, show_spinner=False)
def _get_cached_br_channel_map(br_path: str, cache_dir: str = "") -> dict[str, np.ndarray]:
    """Load BR file and return per-channel median projections, cached by path.

    Always loads all channels — BR files only have 2-3 channels so filtering
    provides negligible benefit while causing cache key mismatches.
    Returns dict keyed by channel name (e.g. {"488": array, "640": array}).

    When cache_dir is provided, pre-computed median images are loaded from /
    saved to disk as .npz so the expensive full-volume read only happens once.
    """
    from bfs2.preprocessing.black_reference import load_br_all_channels

    print(f"[BR CACHE] Loading BR channels from: {Path(br_path).name}")
    disk_cache = Path(cache_dir) if cache_dir else None
    return load_br_all_channels(Path(br_path), cache_dir=disk_cache)


def _br_cache_dir() -> str:
    """Return the BR median cache directory under project root (as str for cache keys)."""
    project_root = get_state("project_root", "")
    if project_root:
        return str(Path(project_root) / "cache")
    return ""


def _get_br_for_channel(
    br_channel_map: dict[str, np.ndarray],
    channel_idx: int,
    meta_channels: list[str],
    vol_shape: tuple[int, int],
) -> np.ndarray | None:
    """Match a channel index to its BR image from the channel map.

    Tries exact channel name match first (e.g. "488"), then falls back to
    index-based matching ("C0"), then first available BR image.

    Parameters
    ----------
    br_channel_map : dict
        Channel name -> 2D BR image from load_br_all_channels()
    channel_idx : int
        Channel index in the raw data
    meta_channels : list
        Channel names from file metadata (e.g. ["488", "640"])
    vol_shape : tuple
        (Y, X) shape of the volume slices for center-cropping BR

    Returns
    -------
    np.ndarray or None
        2D BR image matched and cropped to vol_shape, or None if no match
    """
    # Try to find matching BR by channel name
    br_image = None
    ch_name = meta_channels[channel_idx] if channel_idx < len(meta_channels) else f"C{channel_idx}"

    # Exact match by channel name (e.g. "488" -> "488")
    if ch_name in br_channel_map:
        br_image = br_channel_map[ch_name]
    else:
        # Try partial match (e.g. channel name contains "488")
        for br_key, br_val in br_channel_map.items():
            if ch_name in br_key or br_key in ch_name:
                br_image = br_val
                break

    # Fallback: index-based (C0 -> first, C1 -> second)
    if br_image is None:
        idx_key = f"C{channel_idx}"
        if idx_key in br_channel_map:
            br_image = br_channel_map[idx_key]
        elif len(br_channel_map) == 1:
            # Single-channel BR file — use the only one available
            br_image = next(iter(br_channel_map.values()))

    if br_image is None:
        return None

    # Center-crop BR if sizes differ
    vol_y, vol_x = vol_shape
    br_y, br_x = br_image.shape[0], br_image.shape[1]
    if br_y != vol_y or br_x != vol_x:
        y_off = (br_y - vol_y) // 2
        x_off = (br_x - vol_x) // 2
        br_image = br_image[y_off : y_off + vol_y, x_off : x_off + vol_x]

    return br_image


@st.cache_data(ttl=600, show_spinner=False)
def get_cached_preview_slice(
    file_path: str,
    timepoint: int,
    channel: int,
    z_slice: int,
    scene: int = 0,
    nd2_reader_mode: str = "nd2_direct",  # Pass mode as param - threads can't access session state
) -> np.ndarray | None:
    """Get cached preview slice for instant repeated viewing.

    For remote ND2 files, uses RemoteND2Reader to stream frames via HTTP byte-range.
    For max projection (z_slice=-1), tries to reuse cached Z-stack from crop calculation.
    For GPU max projection (z_slice=-2), uses CuPy for GPU-accelerated computation.

    Args:
        nd2_reader_mode: ND2 reader mode ("nd2_direct" or "bioio"). Must be passed as param
                        since this function may be called from threads without Streamlit context.
    """
    from bfs2.io.remote_file_utils import get_file_extension

    # Determine if GPU max projection is requested
    use_gpu_max = z_slice == -2
    is_max_proj = z_slice == -1 or z_slice == -2

    # For max projection, reuse the Streamlit-cached Z-stack from crop calculation.
    if is_max_proj:
        try:
            cached_zstack = get_cached_zstack_for_crop(file_path, timepoint, channel, scene)
            if cached_zstack is not None:
                if use_gpu_max:
                    print(f"[PREVIEW] Using Z-stack cache for GPU max projection C={channel}")
                    return gpu_max_projection(cached_zstack)
                else:
                    print(f"[PREVIEW] Using Z-stack cache for max projection C={channel}")
                    return cached_zstack.max(axis=0)
        except Exception as e:
            print(f"[PREVIEW] Z-stack cache miss or error for C={channel}: {e}")

    # Folder-of-TIFs — BioImage cannot open the directory, so read the
    # requested (t, c) volume through tiff_folder and reduce it here.
    if _directory_is_tiff_folder(file_path):
        vol = _load_tiff_folder_zstack(file_path, timepoint, channel, scene)
        if vol is None:
            return None
        if use_gpu_max:
            return gpu_max_projection(vol)
        if is_max_proj:
            return vol.max(axis=0)
        if 0 <= z_slice < vol.shape[0]:
            return vol[z_slice]
        print(f"[PREVIEW] Z={z_slice} out of range for TIFF folder stack of {vol.shape[0]} slices")
        return None

    # Use ND2Reader for all ND2 files (much faster than BioImage)
    if get_file_extension(file_path) == "nd2":
        try:
            from bfs2.io.remote_file_utils import RemoteND2Reader

            with RemoteND2Reader(file_path) as reader:
                frame_idx = reader._get_frame_index(t=timepoint, c=channel, z=z_slice if z_slice >= 0 else 0, s=scene)
                print(f"[DEBUG] Preview: t={timepoint}, c={channel}, z={z_slice}, s={scene} -> frame_idx={frame_idx}")
                if is_max_proj:  # Max projection - read full Z-stack
                    z_stack = reader.read_zstack(t=timepoint, c=channel, s=scene)
                    if use_gpu_max:
                        return gpu_max_projection(z_stack)
                    else:
                        return z_stack.max(axis=0)
                else:
                    return reader.read_frame(t=timepoint, c=channel, z=z_slice, s=scene)
        except Exception as e:
            print(f"Failed to get preview slice (ND2Reader): {e}")
            return None

    # Use CZIReader (pylibczirw) for CZI files
    if get_file_extension(file_path) == "czi":
        try:
            from bfs2.io.czi_reader import CZIReader

            with CZIReader(file_path) as czi:
                if is_max_proj:
                    data = czi.read_zstack(t=timepoint, c=channel, s=scene)
                    if use_gpu_max:
                        return gpu_max_projection(data)
                    return data.max(axis=0)
                return czi.read_frame(t=timepoint, c=channel, z=z_slice, s=scene)
        except Exception as e:
            print(f"Failed to get preview slice (CZIReader): {e}")
            return None

    # For non-ND2/CZI files, use BioImage
    try:
        bio = get_cached_bioimage(file_path, scene)
        if bio is None:
            return None

        if is_max_proj:  # Max projection
            lazy_vol = bio.get_image_dask_data("ZYX", T=timepoint, C=channel)
            vol = lazy_vol.compute()
            if use_gpu_max:
                return gpu_max_projection(vol)
            else:
                return vol.max(axis=0)
        else:
            lazy_slice = bio.get_image_dask_data("YX", T=timepoint, C=channel, Z=z_slice)
            return lazy_slice.compute()
    except Exception as e:
        print(f"Failed to get preview slice: {e}")
        return None


def _preview_role_channels(params: dict, channel_options: list[int], num_real_channels: int) -> tuple[int, ...]:
    """Nuclei, secondary nuclei and cell channels configured on this page, in that order.

    Read from the saved params (the ``*_sel`` widget keys are cleared by
    ``sync_widget_state_from_params``). Label-free virtual channels are never
    included: each one checked triggers a prediction.
    """
    roles: list[int] = []
    for key in ("nuclei_channel_index", "nuclei_channel_index_secondary", "cyto_channel_index"):
        ch = coerce_channel_index(get_param(params, key, -1), -1)
        if ch in channel_options and ch < num_real_channels and ch not in roles:
            roles.append(ch)
    return tuple(roles)


def _get_preview_channel_labels(meta: dict, params: dict) -> tuple[list[int], dict[int, str], int]:
    """Build preview channel options including label-free virtual channels."""
    real_channel_names = meta.get("channels", [])
    num_real_channels = int(meta.get("num_channels", 1))
    channel_options = list(range(num_real_channels))
    channel_labels: dict[int, str] = {}

    for ch_idx in range(num_real_channels):
        if ch_idx < len(real_channel_names) and real_channel_names[ch_idx]:
            ch_name = real_channel_names[ch_idx]
        else:
            ch_name = get_param(params, f"ch{ch_idx}_name", f"Ch{ch_idx}")
        channel_labels[ch_idx] = ch_name

    lf_nuclei_ch = get_param(params, "lf_nuclei_channel_index", None)
    lf_cell_ch = get_param(params, "lf_cell_channel_index", None)
    if lf_nuclei_ch is not None or lf_cell_ch is not None:
        bf_idx = int(get_param(params, "bf_channel_index", 0))
        bf_name = get_param(params, f"ch{bf_idx}_name", "BF")
        if lf_nuclei_ch is not None:
            lf_nuc_idx = int(lf_nuclei_ch)
            if lf_nuc_idx not in channel_options:
                channel_options.append(lf_nuc_idx)
            channel_labels[lf_nuc_idx] = f"{bf_name}_nuclei (label-free)"
        if lf_cell_ch is not None:
            lf_cell_idx = int(lf_cell_ch)
            if lf_cell_idx not in channel_options:
                channel_options.append(lf_cell_idx)
            channel_labels[lf_cell_idx] = f"{bf_name}_cell (label-free)"

    return channel_options, channel_labels, num_real_channels


def _resolve_preview_channel_seed(
    persisted_selection: list[int] | None,
    last_selection: list[int] | None,
    channel_options: list[int],
    channel_labels: dict[int, str],
    num_real_channels: int,
    role_channels: Sequence[int] = (),
) -> list[int]:
    """Pick which preview channels to pre-check for the current image.

    Prefers this image's own remembered selection (recorded for the current
    nuclei/cell channels, so changing them discards it), then the configured
    nuclei/cell ``role_channels``, then the last selection used on any image (so
    switching which image is inspected keeps the same channels checked), each
    filtered to the current image's valid options. Falls back to
    fluorescence-channel defaults only when none yields a valid channel.
    """
    skip_names = {"dummy", "tl", "bf", "brightfield", "dic"}
    for candidate in (persisted_selection, role_channels, last_selection):
        if candidate:
            valid = [ch for ch in candidate if ch in channel_options]
            if valid:
                return valid
    return [
        ch_idx
        for ch_idx in channel_options
        if ch_idx < num_real_channels and channel_labels.get(ch_idx, f"Ch{ch_idx}").lower() not in skip_names
    ]


@st.cache_data(ttl=600, show_spinner=False)
def _get_nd2_preview_batch(
    file_path: str,
    timepoint: int,
    channels_tuple: tuple[int, ...],
    z_slice: int,
    scene: int = 0,
) -> dict[int, np.ndarray | None]:
    """Read multiple channel previews from a single RemoteND2Reader instance.

    Avoids creating one reader per channel — the ND2 metadata parse and
    scene enumeration only happen once for the whole batch.
    """
    from bfs2.io.remote_file_utils import RemoteND2Reader

    use_gpu_max = z_slice == -2
    is_max_proj = z_slice in (-1, -2)
    results: dict[int, np.ndarray | None] = {}

    # Every requested channel goes through the one batched read below.
    #
    # This used to probe get_cached_zstack_for_crop per channel first, described
    # as "check the warmed Z-stack cache". It is @st.cache_data: on a miss it
    # does not check, it LOADS a full crop-quality stack. So a two-channel
    # preview issued two separate full reads, drained pending_channels, and the
    # batched read never ran at all — the [CROP] lines in the trace were that
    # probe, not the preview. Streamlit exposes no way to ask "is this cached?"
    # without computing it, so the probe cannot be made safe; one batched read
    # for all channels is both cheaper on a miss and simpler.
    pending_channels = list(channels_tuple)

    try:
        with RemoteND2Reader(file_path) as reader:
            if is_max_proj:
                # One pass for every channel, not one read_zstack per channel.
                # An interleaved ND2 frame carries all components in a single
                # compressed chunk, so a per-channel loop re-downloads the same
                # bytes once per channel — two channels on a 4-component file
                # fetched 8x the data needed. read_zstack_multichannel fetches
                # each chunk once and splits it, applying the same
                # _channel_to_component mapping read_zstack does.
                try:
                    stacks = reader.read_zstack_multichannel(t=timepoint, channels=list(pending_channels), s=scene)
                except Exception as e:  # noqa: BLE001 - degrade per channel below
                    print(f"Batched ND2 preview read failed, falling back per channel: {e}")
                    stacks = {}
                for ch in pending_channels:
                    try:
                        z_stack = stacks.get(ch)
                        if z_stack is None:
                            # Only reached when the batch failed outright; one
                            # channel still beats a blank preview.
                            z_stack = reader.read_zstack(t=timepoint, c=ch, s=scene)
                        results[ch] = gpu_max_projection(z_stack) if use_gpu_max else z_stack.max(axis=0)
                    except Exception as e:  # noqa: BLE001 - one channel must not fail the batch
                        print(f"Failed to read ND2 preview C={ch}: {e}")
                        results[ch] = None
            else:
                for ch in pending_channels:
                    try:
                        print(
                            f"[DEBUG] Preview: t={timepoint}, c={ch}, z={z_slice}, s={scene} "
                            f"-> frame_idx={reader._get_frame_index(t=timepoint, c=ch, z=z_slice, s=scene)}"
                        )
                        results[ch] = reader.read_frame(t=timepoint, c=ch, z=z_slice, s=scene)
                    except Exception as e:  # noqa: BLE001 - one channel must not fail the batch
                        print(f"Failed to read ND2 preview C={ch}: {e}")
                        results[ch] = None
    except Exception as e:
        print(f"Failed to open ND2 for preview: {e}")
        for ch in pending_channels:
            results.setdefault(ch, None)
    return results


def get_preview_slices_parallel(
    file_path: str,
    timepoint: int,
    channels: list[int],
    z_slice: int,
    scene: int = 0,
    max_workers: int = 4,
    nd2_reader_mode: str = "nd2_direct",
) -> dict[int, np.ndarray | None]:
    """Load multiple channel preview slices.

    For ND2 files, uses a single reader for all channels to avoid redundant
    metadata parsing.  For other formats, loads channels individually.

    Args:
        file_path: Path to the file
        timepoint: Timepoint index
        channels: List of channel indices to load
        z_slice: Z-slice index (-1 for max projection)
        scene: Scene index
        max_workers: Unused, kept for API compatibility
        nd2_reader_mode: ND2 reader mode ("nd2_direct" or "bioio")

    Returns:
        Dict mapping channel index to image array (or None if failed)
    """
    from bfs2.io.remote_file_utils import get_file_extension

    # For ND2 files, batch all channels through a single reader
    if get_file_extension(file_path) == "nd2":
        return _get_nd2_preview_batch(file_path, timepoint, tuple(channels), z_slice, scene)

    results = {}
    for ch in channels:
        img = get_cached_preview_slice(file_path, timepoint, ch, z_slice, scene, nd2_reader_mode)
        results[ch] = img
    return results


def _metadata_debug(msg: str) -> None:
    """Write a metadata-cache trace line to stderr, but only under Debug Mode.

    These traces bracket ``get_cached_metadata`` from OUTSIDE the cached function, so
    they fire on every Streamlit rerun — widget change, preview refresh, progress tick —
    and a single crop run emits hundreds of them. That volume reads like repeated
    extraction when nothing is being extracted. The line that means real work is the
    ``CACHE MISS`` print inside the cached body, which stays unconditional.
    """
    from bfs2.ui.streamlit_app.app import console_debug_enabled

    if console_debug_enabled(st.session_state):
        sys.stderr.write(msg)


def clear_file_caches():
    """Clear all file-related Streamlit caches and session state.

    Call this when switching to a different file to ensure fresh metadata
    and image data is loaded. This is the proper way to invalidate caches
    instead of using cache version numbers.
    """
    import traceback

    caller = traceback.extract_stack(limit=3)[0]
    _metadata_debug(f"[metadata] clear_file_caches called from {caller.filename}:{caller.lineno}\n")

    # Clear Streamlit cached functions
    get_cached_metadata.clear()
    get_cached_zstack_for_crop.clear()
    get_cached_preview_slice.clear()
    get_cached_bioimage.clear()
    _cached_tiff_folder_scan.clear()
    _get_cached_br_channel_map.clear()
    _get_nd2_preview_batch.clear()

    # Clear the module-level ND2 metadata cache
    try:
        from bfs2.io.remote_file_utils import _nd2_metadata_cache

        _nd2_metadata_cache.clear()
    except (ImportError, AttributeError):
        pass

    # Clear the module-level CZI metadata cache (I9). clear_file_caches
    # previously dropped only the ND2 cache, so stale CZI metadata could be
    # served after switching files.
    try:
        from bfs2.io.czi_reader import clear_czi_metadata_cache

        clear_czi_metadata_cache()
    except (ImportError, AttributeError):
        pass

    # Evict the module-level label-free caches (U22). These are keyed by
    # file/timepoint/scene and grow without bound during a session; clear them
    # when switching files so they cannot leak large prediction volumes.
    with _lf_prediction_lock:
        _lf_prediction_cache.clear()
    with _lf_predictor_lock:
        _lf_predictor_cache.clear()

    # Clear session state variables related to per-file metadata/preview
    # NOTE: Do NOT clear dataset_paths here - that's the loaded file list for CSV mode
    # and should persist when switching between files within the list
    state_keys_to_clear = [
        "bio_metadata",
        "preview_image",
        "preview_info",
        # Clear per-file processing param widgets so they pick up new CSV row values
        "tp_range_input",
        "channels_to_process_input",
        # Note: csv_selected_path is intentionally NOT cleared - it tracks which file is selected
        # Clearing it would cause the selectbox to reset and trigger another clear_file_caches call
    ]
    for key in state_keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]

    # Per-file caches cleared (preserving dataset_paths)


def clear_dataset_state():
    """Clear stale channel/crop state when switching to a different dataset.

    Call this when loading a NEW file list or changing the input path, not when
    switching between files within the same list. Clears LF channel indices,
    crop channel selections, and related widget states that are dataset-specific.
    """
    # Clear stale params that depend on channel count
    p = get_params()
    for stale_param in (
        "lf_nuclei_channel_index",
        "lf_cell_channel_index",
        "channel_count",
    ):
        p.pop(stale_param, None)
    st.session_state["params"] = p

    # Clear widget states that cache channel indices
    for widget_key in (
        "crop_roi_channel",
        "csv_crop_roi_channel_sel",
        "crop_z_channels",
        "csv_crop_z_channels",
        "csv_selected_idx",
        "csv_selected_path",
        "csv_selected_scene",
    ):
        if widget_key in st.session_state:
            del st.session_state[widget_key]

    # Dataset-specific state cleared (channel indices, crop widgets)


def normalize_to_8bit(img: np.ndarray, modal_stretch: bool = False) -> np.ndarray:
    """Normalize image to 8-bit with contrast enhancement.

    Args:
        img: Input image array
        modal_stretch: If True, subtract the mode (camera offset) before normalizing.
                      This improves contrast for low-signal fluorescence images.

    Returns:
        8-bit normalized image
    """
    img_float = img.astype(np.float32)

    # Apply modal stretch: subtract camera offset (mode) for better contrast
    if modal_stretch:
        # Compute mode using histogram (most common intensity = camera offset)
        sample = img_float.ravel()[:: max(1, len(img_float.ravel()) // 100000)]
        hist, bin_edges = np.histogram(sample, bins=256)
        mode_idx = np.argmax(hist)
        mode_value = (bin_edges[mode_idx] + bin_edges[mode_idx + 1]) / 2
        # Subtract mode and clip to 0
        img_float = np.clip(img_float - mode_value, 0, None)

    p2, p98 = np.percentile(img_float, (2, 98))
    img_clipped = np.clip(img_float, p2, p98)
    img_norm = (img_clipped - img_clipped.min()) / (img_clipped.max() - img_clipped.min() + 1e-8) * 255
    return img_norm.astype(np.uint8)


# Columns every skeleton file-list carries. Kept as a constant so an empty
# scan still returns a correctly-shaped (0-row) frame instead of a column-less
# DataFrame that crashes the file table with KeyError: 'selected'.
_SCAN_SKELETON_COLUMNS = [
    "path",
    "valid",
    "selected",
    "scenes",
    "tp_start",
    "tp_end",
    "channels",
    "br_path",
    "bead_path",
]

# Every image extension BFS2 accepts, from the one curated registry in
# bfs2/io/formats.py. Directory-shaped formats (zarr stores, .sldy bundles) are
# handled by the directory branch of the walk below, not this file filter.
_SCAN_SUPPORTED_EXTENSIONS = tuple(ext for ext in SUPPORTED_EXTENSIONS if ext not in DIRECTORY_EXTENSIONS)


def scan_directory_for_files(directory: str) -> pd.DataFrame:
    """Scan directory for supported microscopy inputs.

    Discovers file-based inputs (ND2/CZI/TIFF) and directory-based zarr stores
    (OME-Zarr v2 and v3). A zarr store is itself an input, so the walk records
    it and does **not** descend into its chunk/level subdirectories. ``.geff``
    sidecars — Zarr-backed tracking-graph exports that sit next to image
    stores — are skipped entirely: they are graphs, not image data.

    Produces one row per scene (not per file) so multi-scene ND2/CZI files
    get fully enumerated up front — matching the contract that downstream
    pipeline stages and the file table both expect.
    """
    paths: list[str] = []
    for root, dirs, filenames in os.walk(directory):
        # Decide, per subdirectory, whether it is an input (zarr store), a
        # skip (.geff graph export), or a container to descend into. Prune
        # inputs/skips from `dirs` in place so os.walk never enters them —
        # avoids enumerating thousands of zarr chunk files and prevents a
        # chunk/graph from being mistaken for an input.
        descend = []
        for d in dirs:
            full = os.path.join(root, d)
            if d.lower().endswith(".geff"):
                continue  # graph export, not image data — skip and don't descend
            if d.lower().endswith(DIRECTORY_EXTENSIONS) or is_zarr_directory(full):
                # Directory-shaped input (zarr store, .sldy bundle): the
                # directory itself is the input, so record it and do not
                # descend into its chunk/frame files.
                paths.append(full)
                continue
            descend.append(d)
        dirs[:] = descend

        for name in filenames:
            if name.lower().endswith(_SCAN_SUPPORTED_EXTENSIONS):
                paths.append(os.path.join(root, name))

    data = [
        {
            "path": p,
            "valid": True,
            "selected": True,
            "scenes": "all",
            "tp_start": "",
            "tp_end": "",
            "channels": "",
            "br_path": "",
        }
        for p in sorted(set(paths))
    ]
    if not data:
        return pd.DataFrame(columns=_SCAN_SKELETON_COLUMNS)
    skeleton = pd.DataFrame(data)
    return _expand_paths_to_per_scene_rows(skeleton)


def _on_input_mode_radio_changed() -> None:
    """Persist a user's input-mode click; switching to Single Path clears a file-list path from raw."""
    if st.session_state.get("_widget_callbacks_paused", False):
        return
    input_mode = st.session_state.get("_ld_input_mode_radio", "Single Path")
    set_param("input_mode", input_mode)
    if input_mode == "Single Path":
        set_param("raw", "")


def render_load_data_page():
    """Render the Load Data page."""
    page_header("Load Data", "Choose the images to analyse, check their metadata and set the channels to process.")
    params = get_params()

    # Read input_mode from params (CSV is the source of truth).
    _input_mode_options = ["Single Path", "CSV File of Paths"]
    _csv_input_mode = get_param(params, "input_mode", "Single Path")
    if _csv_input_mode not in _input_mode_options:
        _csv_input_mode = "Single Path"

    # Use a separate widget key to avoid Streamlit's widget-state caching
    # fighting with our programmatic session_state updates.  The canonical
    # value lives in params["input_mode"], not in a widget key.
    # Mirror the saved mode (it can change elsewhere, e.g. from the Claude assistant); a user
    # click reaches the param through the callback. See render_single_path_mode.
    if st.session_state.get("_ld_input_mode_radio") != _csv_input_mode:
        st.session_state["_ld_input_mode_radio"] = _csv_input_mode
    input_mode = st.radio(
        "Input Mode",
        options=_input_mode_options,
        key="_ld_input_mode_radio",
        horizontal=True,
        on_change=_on_input_mode_radio_changed,
    )

    if input_mode == "CSV File of Paths":
        saved_csv_path = str(get_param(params, "file_list_csv", "") or "").strip()
        if not saved_csv_path:
            raw_param = str(get_param(params, "raw", "") or "").strip()
            if raw_param.lower().endswith(".csv"):
                saved_csv_path = raw_param
        current_csv_path = str(get_state("csv_filepath", "") or "").strip()
        if saved_csv_path and (get_state("dataset_paths") is None or current_csv_path != saved_csv_path):
            candidate_csv = Path(saved_csv_path)
            if candidate_csv.exists():
                _load_file_list_csv_into_state(candidate_csv, show_feedback=False)

    with advanced_expander():
        # Debug Mode (default on) drives terminal verbosity app-wide; the actual
        # console-level switch is applied in app.render_current_page so it holds on
        # every step page, not only here.
        sm.checkbox("Debug Mode", "debug_mode", default=True)

        current_reader = get_state("nd2_reader_mode") or "nd2_direct"
        reader_mode = st.radio(
            "ND2 Reader",
            options=["nd2_direct", "bioio"],
            index=0 if current_reader == "nd2_direct" else 1,
            key="nd2_reader_select",
            horizontal=True,
            help="nd2_direct: Faster, uses nd2 library directly. bioio: Uses bioio-nd2 plugin (slower but more compatible).",
        )
        if reader_mode != current_reader:
            set_state("nd2_reader_mode", reader_mode)
            st.rerun()

    # Main content
    if input_mode == "Single Path":
        render_single_path_mode(params)
    else:
        render_csv_mode(params)


def _on_raw_path_edited() -> None:
    """The user typed a new input path: save it and drop the previous file's caches."""
    if st.session_state.get("_widget_callbacks_paused", False):
        return
    set_param("raw", st.session_state.get("raw_path_input", ""))
    # Clear all caches and state when switching files - ensures fresh metadata/preview
    clear_file_caches()
    clear_dataset_state()


def render_single_path_mode(params: dict):
    """Render UI for single path input mode."""
    current_raw = get_param(params, "raw", "")
    # A file list is not an input image: clear it, and say why the box emptied.
    rejected_csv = ""
    if isinstance(current_raw, str) and current_raw.lower().endswith(".csv"):
        rejected_csv, current_raw = current_raw, ""
        if get_param(params, "raw", "") != "":
            set_param("raw", "")
    # The saved param is the source of truth and the box only mirrors it: a user edit reaches the
    # param through the callback (which runs before this), so any remaining difference is a change
    # made elsewhere (the Claude assistant, a loaded params CSV). Comparing the box with the param
    # and saving the box instead wrote a stale value back over such a change -- the browser resends
    # the old box value with every rerun, so deleting the key server-side cannot fix it.
    if st.session_state.get("raw_path_input") != current_raw:
        st.session_state["raw_path_input"] = current_raw
    raw_path = st.text_input(
        "Input Path (ND2/CZI/OME-TIFF file or directory)", key="raw_path_input", on_change=_on_raw_path_edited
    )

    # Black Reference Path input (required for BR correction)
    current_br = get_state("br_path_input", "")
    br_path = st.text_input(
        "Black Reference Path",
        value=current_br,
        key="br_path_text_input",
        help="Path to black reference file or directory. Required when BR correction is enabled. "
        "Can point to the same directory as input data if BR files are located there.",
    )
    if br_path != current_br:
        set_state("br_path_input", br_path)
        # Persist canonical br_path so the collector/runner pick it up.
        set_param("br_path", br_path)
        # Update br_path in dataset_paths if it exists
        dataset_df = get_state("dataset_paths")
        if dataset_df is not None and len(dataset_df) > 0:
            if "br_path" not in dataset_df.columns:
                dataset_df["br_path"] = ""
            dataset_df["br_path"] = br_path
            set_state("dataset_paths", dataset_df)
            # Save to CSV
            csv_path = get_state("csv_filepath")
            if csv_path:
                dataset_df.to_csv(csv_path, index=False)

    # Bead calibration stack (channel alignment). The file list has carried a
    # ``bead_path`` column and the preprocessing stage reads it, but nothing in
    # the UI ever wrote it — the only code setting ``bead_path_input`` was the
    # CSV *reader*, so the path could only be supplied by hand-editing the file
    # list. Without it the affine that aligns channels acquired on different
    # cameras cannot be built.
    current_bead = get_state("bead_path_input", "")
    bead_path = st.text_input(
        "Bead Calibration Path",
        value=current_bead,
        key="bead_path_text_input",
        help="Path to the bead stack used to compute the channel-alignment affine. "
        "Required when channels are acquired on different cameras; leave blank if "
        "every channel comes off the same sensor.",
    )
    if bead_path != current_bead:
        set_state("bead_path_input", bead_path)
        # Persist canonical bead_path so the collector/runner pick it up.
        set_param("bead_path", bead_path)
        dataset_df = get_state("dataset_paths")
        if dataset_df is not None and len(dataset_df) > 0:
            if "bead_path" not in dataset_df.columns:
                dataset_df["bead_path"] = ""
            dataset_df["bead_path"] = bead_path
            set_state("dataset_paths", dataset_df)
            csv_path = get_state("csv_filepath")
            if csv_path:
                dataset_df.to_csv(csv_path, index=False)

    if rejected_csv:
        st.warning(
            f"The path '{Path(rejected_csv).name}' is a CSV file. Switch to 'CSV File of Paths' mode to process "
            "file lists."
        )
        return
    if not raw_path:
        st.info("Enter a path to a microscopy file or directory above")
        return

    # Check for zarr directory first - treat as single dataset, not a directory to scan
    if safe_path_exists(raw_path) and safe_is_dir(raw_path) and is_zarr_directory(raw_path):
        zarr_path = get_zarr_parent_if_resolution_level(raw_path)
        render_single_file_mode(zarr_path, params)
    elif safe_path_exists(raw_path) and safe_is_dir(raw_path):
        # TIFF folder of raw acquisition data — route to dedicated setup UI
        # so the user can configure layout/regex/voxel sizes before scanning.
        # Falls back to legacy directory-scan when ND2 or CZI files are present.
        if _directory_is_tiff_folder(raw_path):
            if render_tiff_folder_setup(raw_path, params):
                render_single_file_mode(raw_path, params)
        else:
            render_directory_scan_mode(raw_path, params)
    elif safe_path_exists(raw_path) or is_url_path(raw_path):
        render_single_file_mode(raw_path, params)
    else:
        st.error(f"Path not found: {raw_path}")


def render_single_file_mode(file_path: str, params: dict):
    """Render UI for a single file with split layout."""
    st.success(f"File: {Path(file_path).name}")

    nd2_mode = get_state("nd2_reader_mode") or "nd2_direct"
    _metadata_debug(f"[metadata] render_single_file_mode calling get_cached_metadata for {Path(file_path).name}\n")
    meta = get_cached_metadata(file_path, nd2_mode, _current_tiff_layout_sig(file_path))
    if not meta:
        st.warning("Could not load metadata")
        return
    _metadata_debug(f"[metadata] render_single_file_mode got metadata ({meta.get('num_scenes', '?')} scenes)\n")

    set_state("bio_metadata", meta)

    # Ensure dataset_paths exists for single file mode (needed for crop coordinates)
    # Create one row per scene since each scene has different crop coordinates
    num_scenes = meta.get("num_scenes", 1)
    scene_names = meta.get("scene_names", [f"Scene {i}" for i in range(num_scenes)])
    estimated_well_ids = meta.get("estimated_well_ids") or []
    scene_labels = [
        _scene_display_label(
            scene_names[i] if i < len(scene_names) else f"Scene {i}",
            estimated_well_ids[i] if i < len(estimated_well_ids) else None,
        )
        for i in range(num_scenes)
    ]
    dataset_df = get_state("dataset_paths")

    # Get current processing params for defaults
    current_tp_range = get_param(params, "tp_range", "")
    current_channels = get_param(params, "channels_to_process", "all")

    # Check if we need to create/update the dataframe
    needs_update = False
    if dataset_df is None or len(dataset_df) == 0:
        needs_update = True
    elif "scene_index" not in dataset_df.columns or "scenes" not in dataset_df.columns:
        # Old format without scene column - need to recreate with per-scene rows
        needs_update = True
    else:
        # Check if all scenes are represented for this file with correct names
        file_rows = dataset_df[dataset_df["path"] == file_path]
        if len(file_rows) == 0:
            needs_update = True
        else:
            existing_scenes = file_rows["scene_index"].dropna().unique()
            if len(existing_scenes) != num_scenes:
                needs_update = True
            else:
                # Also check if scene names match (not just count)
                existing_names = file_rows.sort_values("scene_index")["scenes"].tolist()
                if existing_names != scene_labels[: len(existing_names)]:
                    needs_update = True

    if needs_update:
        # Create one row per scene for proper crop coordinate storage
        # Parse timepoint range for tp_start/tp_end (use int for proper DataFrame dtype)
        tp_start_val, tp_end_val = pd.NA, pd.NA
        if current_tp_range:
            if "-" in current_tp_range:
                parts = current_tp_range.split("-")
                try:
                    tp_start_val = int(parts[0].strip())
                    tp_end_val = int(parts[1].strip()) if len(parts) > 1 else tp_start_val
                except ValueError:
                    pass
            else:
                try:
                    tp_start_val = int(current_tp_range.strip())
                    tp_end_val = tp_start_val
                except ValueError:
                    pass

        # Get BR path from state (set by BR path widget in render_single_path_mode)
        br_path_value = get_state("br_path_input", "")
        # Bead calibration path (mirrors br_path; blank unless a filelist carried it)
        bead_path_value = get_state("bead_path_input", "")

        # Carry over crop coordinates already calculated for this file. This
        # rebuild runs on any rerun where the scene count or labels differ, and
        # it used to reset the crop columns to None and immediately auto-save
        # that to the file list — so a calculated crop showed in the panel
        # (which reads the in-memory table) while the CSV on disk held blanks,
        # and preprocessing then cropped nothing.
        _CROP_COLS = ("crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max")
        existing_crop: dict[int, dict[str, object]] = {}
        if dataset_df is not None and "crop_z_min" in dataset_df.columns and "scene_index" in dataset_df.columns:
            for _, prev in dataset_df[dataset_df["path"] == file_path].iterrows():
                if pd.isna(prev.get("scene_index")) or pd.isna(prev.get("crop_z_min")):
                    continue
                existing_crop[int(prev["scene_index"])] = {col: prev.get(col) for col in _CROP_COLS}
        if existing_crop:
            print(f"[CROP] Preserving crop coordinates for {len(existing_crop)} scene(s) across file-table rebuild")

        rows = []
        for scene_idx in range(num_scenes):
            # Get scene name, use index if name not available
            scene_name = scene_names[scene_idx] if scene_idx < len(scene_names) else f"Scene {scene_idx}"
            scene_label = scene_labels[scene_idx] if scene_idx < len(scene_labels) else scene_name
            rows.append(
                {
                    "path": file_path,
                    "br_path": br_path_value,  # Black reference path (same for all scenes)
                    "bead_path": bead_path_value,  # Bead calibration path (same for all scenes)
                    "scene_index": scene_idx,
                    "valid": True,
                    "selected": True,
                    "scenes": scene_label,  # Scene label shown in UI / file-list CSV
                    "tp_start": tp_start_val,
                    "tp_end": tp_end_val,
                    "channels": current_channels,
                    # Filled in by Calculate Crop; preserved across rebuilds.
                    **{col: existing_crop.get(scene_idx, {}).get(col) for col in _CROP_COLS},
                }
            )
        dataset_df = pd.DataFrame(rows)
        set_state("dataset_paths", dataset_df)

        # Auto-save to paths_csv folder
        csv_path = get_state("csv_filepath")
        if not csv_path:
            project_root = Path(get_state("project_root", "project"))
            paths_csv_dir = project_root / "paths_csv"
            paths_csv_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_path = str(paths_csv_dir / f"file_list_{timestamp}.csv")
            set_state("csv_filepath", csv_path)
        dataset_df.to_csv(csv_path, index=False)

    # Pre-warm BioImage cache (skip for ND2 files which use RemoteND2Reader,
    # and skip for TIFF folders which BioImage can't open as a path).
    from bfs2.io.remote_file_utils import get_file_extension

    is_tiff_folder_input = (
        safe_path_exists(file_path) and safe_is_dir(file_path) and _directory_is_tiff_folder(file_path)
    )
    if not is_url_path(file_path) and get_file_extension(file_path) != "nd2" and not is_tiff_folder_input:
        get_cached_bioimage(file_path, 0)

    # ==================== CROP DIMENSIONS TABLE ====================
    # Display crop dimensions for each scene (if calculated)
    render_crop_dimensions_table(file_path, meta)

    # ==================== SPLIT LAYOUT ====================
    # Left: Controls, Right: Preview
    left_col, right_col = st.columns([1, 1])

    with left_col:
        render_metadata_section(meta, params, file_path)
        render_processing_params(meta, params, file_path)
        render_crop_settings(file_path, params, meta)

    with right_col:
        render_image_preview(file_path, params, meta)

    # Save and complete button at bottom
    st.markdown("---")
    if st.button("Save & Mark Complete", key="mark_load_complete", type="primary") or pressed_by_assistant(
        "mark_load_complete"
    ):
        from ..params import batch_update_params
        from ..widget_collectors import collect_load_data_widgets

        # Re-sync channel metadata before saving
        sync_metadata_to_params(include_voxels=not is_tiff_folder_input)

        # Sync project_root from session state to params
        project_root = get_state("project_root", "project")
        set_param("project_root", str(project_root))

        # Do NOT hardcode input_mode — preserve whatever the user set in the CSV.

        # Collect widget values and save to processing_parameters.csv
        widget_values = collect_load_data_widgets()
        batch_update_params(widget_values, save=True, backup=True)

        # Now sync tp_range → tp_start/tp_end AFTER batch_update so we read
        # the final tp_range value (not stale session state).
        # Also update tp_start/tp_end in the dataset_paths filelist.
        _final_params = get_params()
        _tp_range = str(get_param(_final_params, "tp_range", "") or "")
        _tp_start_str, _tp_end_str = "", ""
        if _tp_range and "-" in _tp_range:
            _tp_parts = _tp_range.split("-")
            _tp_start_str = _tp_parts[0].strip()
            _tp_end_str = _tp_parts[1].strip() if len(_tp_parts) > 1 else _tp_start_str
        elif _tp_range:
            _tp_start_str = _tp_range.strip()
            _tp_end_str = _tp_start_str

        # Write to processing_parameters.csv
        if _tp_start_str:
            set_param("tp_range", _tp_range, save=True)

        # Update dataset_paths filelist tp_start/tp_end columns
        dataset_df = get_state("dataset_paths")
        if dataset_df is not None and _tp_start_str:
            try:
                _ts = int(_tp_start_str)
                _te = int(_tp_end_str)
                if "tp_start" in dataset_df.columns:
                    dataset_df["tp_start"] = dataset_df["tp_start"].astype("Int64")
                if "tp_end" in dataset_df.columns:
                    dataset_df["tp_end"] = dataset_df["tp_end"].astype("Int64")
                dataset_df["tp_start"] = _ts
                dataset_df["tp_end"] = _te
                set_state("dataset_paths", dataset_df)
                _bump_file_table_version()
            except ValueError:
                pass

        # Save dataset_paths (with crop coords and updated tp values) to CSV
        csv_path = get_state("csv_filepath")
        if dataset_df is not None and csv_path:
            dataset_df.to_csv(csv_path, index=False)
            set_param("file_list_csv", csv_path)

        add_completed_stage("load_data")
        st.success("Parameters saved and Load Data stage marked complete")


def interval_min_from_metadata(meta: dict | None) -> float | None:
    """Timelapse interval in minutes/frame from extracted metadata, or ``None``.

    ``time_interval_ms`` (extracted by :mod:`bfs2.io.metadata_extractor`) is
    normalized to minutes. Absent, unparseable or non-positive yields ``None``,
    **not** a fallback.

    The old ``1.0`` fallback was indistinguishable from a real one-minute
    acquisition: a file carrying no interval silently defined its own time axis
    as one minute per frame, and every velocity, rate and Time (min) axis
    downstream inherited it. An interval that was never measured has to stay
    empty until somebody types the real one.
    """
    if not meta:
        return None
    try:
        ms = float(meta.get("time_interval_ms"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return ms / 60000.0 if ms > 0 else None


def render_timelapse_interval_widget(meta: dict, params: dict) -> None:
    """Render the "Timelapse interval (min/frame)" widget and persist it.

    The value is ALWAYS in minutes and persists to ``frame_interval_min`` (shared
    with the spheroid-fluidization plugin and read by the Data Viewer, F32).

    The widget starts **empty** when neither the params nor the file metadata
    carry an interval, and an empty widget writes nothing. There is no default:
    see :func:`interval_min_from_metadata`.
    """
    saved = str(get_param(params, "frame_interval_min", "") or "").strip()
    current: float | None
    try:
        current = float(saved) if saved else None
    except ValueError:
        current = None
    if current is not None and current <= 0:
        current = None
    detected = interval_min_from_metadata(meta)
    saved_is_valid = current is not None
    if current is None:
        current = detected

    # The key is the widget's identity, so a changed ``value=`` alone does not reset it:
    # switching files would keep showing -- and then persist -- the previous file's
    # interval. Re-seed whenever the persisted/detected value changes.
    _seed_persisted_widget_value("frame_interval_min_input", current)
    value = st.number_input(
        "Timelapse interval (min/frame)",
        min_value=0.0,
        value=None,
        step=0.5,
        format="%.3f",
        key="frame_interval_min_input",
        placeholder="Required for physical time units — enter minutes per frame",
        help=(
            "Minutes between consecutive timepoints (always in MINUTES). Auto-filled from "
            "file metadata when the file carries one — OME-XML TimeIncrement, or ImageJ "
            "finterval. There is NO default: a blank field means frames are labelled by "
            "index, never that the interval is 1.0. Used by the Data Viewer to plot a "
            "Time (min) axis and report fit slopes in physical units."
        ),
    )
    if detected is not None:
        st.caption(f"Interval auto-detected from file metadata: {detected:.3f} min/frame — override above if needed.")
    else:
        st.caption(
            "No timelapse interval in the file metadata. Enter it manually for physical "
            "time units; leaving it blank labels frames by index."
        )
    # An empty widget clears the param rather than writing a number nobody chose.
    if value is None:
        if saved:
            set_param("frame_interval_min", "")
    elif not saved_is_valid or float(value) != current:
        # A blank saved value with an accepted auto-detected interval is persisted
        # too; otherwise every stage reading the CSV sees no interval at all.
        set_param("frame_interval_min", str(float(value)))


def dims_axis_order(dims: object) -> str:
    """Compact axis order such as ``"TCZYX"`` from a metadata ``dims`` value.

    bioio's ``str(Dimensions)`` is ``"<Dimensions [T: 3, C: 3, Z: 8, Y: 128, X: 128]>"``, which the
    metric card rendered verbatim as a large, truncated string. Any other value is shown as given.
    """
    text = str(dims).strip()
    if text.startswith("<Dimensions [") and text.endswith("]>"):
        parts = text[len("<Dimensions [") : -2].split(",")
        axes = [part.split(":")[0].strip() for part in parts]
        if axes and all(len(axis) == 1 for axis in axes):
            return "".join(axes)
    return text


def render_metadata_section(meta: dict, params: dict, file_path: str = ""):
    """Render metadata display."""
    section("Metadata")
    with st.container(border=True):
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Dimensions", dims_axis_order(meta.get("dims", "N/A")))
            st.metric("Timepoints", meta.get("num_timepoints", 1))
            st.metric("Scenes", meta.get("num_scenes", 1))
        with col2:
            st.metric("Channels", meta.get("num_channels", 0))
            st.metric("Z Slices", meta.get("num_z", 1))
            if "anisotropy_ratio" in meta:
                st.metric("Anisotropy", f"{meta['anisotropy_ratio']:.2f}")
            # Time interval display (if available from ND2 metadata) - show in minutes
            time_interval_ms = meta.get("time_interval_ms")
            if time_interval_ms is not None and time_interval_ms > 0:
                interval_min = time_interval_ms / 60000
                st.metric("Time Interval", f"{interval_min:.1f} min")

    # Timelapse interval widget (min/frame) — defaults from metadata, persists
    # to frame_interval_min for the Data Viewer / spheroid plugin (F32).
    render_timelapse_interval_widget(meta, params)

    # A TIFF folder gets its voxel values from render_tiff_folder_setup's own
    # widget, which persists on Apply; every other input auto-fills from the
    # file. The anisotropy ratio is recomputed either way — see
    # voxel_param_updates.
    is_tiff_folder = bool(
        file_path and safe_path_exists(file_path) and safe_is_dir(file_path) and _directory_is_tiff_folder(file_path)
    )
    for key, value in voxel_param_updates(meta, params, include_voxels=not is_tiff_folder).items():
        set_param(key, value)

    # Always update channel count and names from current file's metadata
    for key, value in channel_metadata_updates(meta).items():
        set_param(key, value)

    # A single-plane file segments with 2D+stitching. Only here, for the one file of
    # single-file mode: a 2-D row of a multi-file project must not switch its 3-D files,
    # which segmentation instead resolves per scene.
    for key, value in plane_count_method_updates(meta.get("num_z"), get_params()).items():
        set_param(key, value)

    # Pixel sizes
    voxel_x = meta.get("voxel_size_x_um")
    voxel_z = meta.get("voxel_size_z_um")
    if voxel_x is not None or voxel_z is not None:
        xy_str = f"{voxel_x:.3f}" if voxel_x is not None else "N/A"
        z_str = f"{voxel_z:.3f}" if voxel_z is not None else "N/A"
        st.caption(f"Pixel: XY={xy_str}µm, Z={z_str}µm")

    # Scene selector (if multiple scenes)
    n_scenes = meta.get("num_scenes", 1)
    if n_scenes > 1:
        render_scene_selector(meta, params, file_path)

    # Metadata buttons
    render_metadata_buttons(meta, params)


def render_scene_selector(meta: dict, params: dict, file_path: str, key_prefix: str = ""):
    """Render scene selection UI with checkboxes.

    Synchronizes with dataset_df 'selected' column so table and checkboxes match.
    """
    n_scenes = meta.get("num_scenes", 1)
    if n_scenes <= 1:
        return

    # Get dataset_df for synchronization
    dataset_df = get_state("dataset_paths")

    with st.expander(f"Scene Selection ({n_scenes} scenes available)", expanded=True):
        st.caption("Select which scenes to process")

        # Get scene names and estimated well IDs from metadata
        # Use scene_names key (normalized), fall back to scenes for backwards compat
        scene_names = meta.get("scene_names") or meta.get("scenes") or [f"Scene_{i}" for i in range(n_scenes)]
        if len(scene_names) < n_scenes:
            scene_names.extend([f"Scene_{i}" for i in range(len(scene_names), n_scenes)])

        estimated_well_ids = meta.get("estimated_well_ids") or []

        # Get current scene selection from dataset_df 'selected' column (primary source)
        selected_scenes = []
        if dataset_df is not None and "selected" in dataset_df.columns and "scene_index" in dataset_df.columns:
            file_rows = dataset_df[dataset_df["path"] == file_path]
            for idx in range(n_scenes):
                scene_row = file_rows[file_rows["scene_index"] == idx]
                if len(scene_row) > 0 and scene_row.iloc[0].get("selected", True):
                    selected_scenes.append(idx)
            if not selected_scenes and len(file_rows) > 0:
                # Fallback: if no scenes selected, select all
                selected_scenes = list(range(n_scenes))
        else:
            # Fallback to params if dataset_df not available
            current_scenes_str = get_param(params, "scene", "all")
            if current_scenes_str == "all" or current_scenes_str == "":
                selected_scenes = list(range(n_scenes))
            else:
                try:
                    selected_scenes = [int(x.strip()) for x in str(current_scenes_str).split(",") if x.strip()]
                except ValueError:
                    selected_scenes = list(range(n_scenes))

        # Create checkboxes for each scene (use scene names with estimated well IDs if available)
        scene_selections = []
        cols = st.columns(min(4, n_scenes))
        for idx in range(n_scenes):
            with cols[idx % len(cols)]:
                # Build scene label with estimated well ID if available
                scene_name = scene_names[idx] if idx < len(scene_names) else f"Scene_{idx}"
                scene_label = _scene_display_label(
                    scene_name,
                    estimated_well_ids[idx] if idx < len(estimated_well_ids) else None,
                )
                is_selected = st.checkbox(scene_label, value=idx in selected_scenes, key=f"{key_prefix}scene_sel_{idx}")
                if is_selected:
                    scene_selections.append(idx)

        # Quick actions
        bcol1, bcol2, bcol3 = st.columns(3)
        with bcol1:
            if st.button("Select All", key=f"{key_prefix}scene_sel_all") or pressed_by_assistant(
                f"{key_prefix}scene_sel_all"
            ):
                for idx in range(n_scenes):
                    st.session_state[f"{key_prefix}scene_sel_{idx}"] = True
                st.rerun()
        with bcol2:
            if st.button("Deselect All", key=f"{key_prefix}scene_desel_all") or pressed_by_assistant(
                f"{key_prefix}scene_desel_all"
            ):
                for idx in range(n_scenes):
                    st.session_state[f"{key_prefix}scene_sel_{idx}"] = False
                st.rerun()
        with bcol3:
            if st.button("Apply Selection", key=f"{key_prefix}apply_scene_sel") or pressed_by_assistant(
                f"{key_prefix}apply_scene_sel"
            ):
                if not scene_selections:
                    st.error("At least one scene must be selected")
                else:
                    # Update dataset_df 'selected' column for each scene row
                    if (
                        dataset_df is not None
                        and "selected" in dataset_df.columns
                        and "scene_index" in dataset_df.columns
                    ):
                        for idx in range(n_scenes):
                            mask = (dataset_df["path"] == file_path) & (dataset_df["scene_index"] == idx)
                            dataset_df.loc[mask, "selected"] = idx in scene_selections
                        set_state("dataset_paths", dataset_df)

                        # Also save to CSV
                        csv_path = get_state("csv_filepath")
                        if csv_path:
                            dataset_df.to_csv(csv_path, index=False)

                    # Update params for backwards compatibility
                    if len(scene_selections) == n_scenes:
                        set_param("scene", "all")
                        st.success("All scenes selected")
                    else:
                        new_scene_str = ",".join(map(str, scene_selections))
                        set_param("scene", new_scene_str)
                        st.success(f"Selected scenes: {new_scene_str}")

                    st.rerun()

        # Show current selection
        if scene_selections:
            if len(scene_selections) == n_scenes:
                st.info(f"Processing: All {n_scenes} scenes")
            else:
                st.info(
                    f"Processing: {len(scene_selections)}/{n_scenes} scenes ({','.join(map(str, scene_selections))})"
                )


def render_scene_selector_csv(df: pd.DataFrame, file_path: str, meta: dict, params: dict):
    """Render per-file scene selection for CSV mode.

    Synchronizes with dataset_df 'selected' column so table and checkboxes match.
    Each scene has its own row in df with 'scene_index' (index) and 'selected' (boolean) columns.
    """
    n_scenes = meta.get("num_scenes", 1)
    if n_scenes <= 1:
        return

    with st.expander(f"Scene Selection ({n_scenes} scenes available)", expanded=True):
        st.caption("Configure which scenes to process for this file")

        # Get scene names and estimated well IDs from metadata
        # Use scene_names key (normalized), fall back to scenes for backwards compat
        scene_names = meta.get("scene_names") or meta.get("scenes") or [f"Scene_{i}" for i in range(n_scenes)]
        if len(scene_names) < n_scenes:
            scene_names.extend([f"Scene_{i}" for i in range(len(scene_names), n_scenes)])

        estimated_well_ids = meta.get("estimated_well_ids") or []

        # Get current scene selection from 'selected' column (per-scene rows)
        selected_scenes = []
        file_rows = df[df["path"] == file_path]
        if "selected" in df.columns and "scene_index" in df.columns:
            for idx in range(n_scenes):
                scene_row = file_rows[file_rows["scene_index"] == idx]
                if len(scene_row) > 0 and scene_row.iloc[0].get("selected", True):
                    selected_scenes.append(idx)
            if not selected_scenes and len(file_rows) > 0:
                # Fallback: if no scenes selected, select all
                selected_scenes = list(range(n_scenes))
        else:
            selected_scenes = list(range(n_scenes))

        # Create checkboxes for each scene (use scene names with estimated well IDs if available)
        # Use hash of file_path for keys to avoid special characters (URLs, colons, slashes)
        path_hash = hash(file_path) % 10000000

        # Sync checkbox keys from data table ONLY when the data_editor was
        # the source of the change.  Without this guard, user checkbox clicks
        # are undone: the user unchecks Scene 5, but selected_scenes (from
        # the not-yet-updated df) still has it True, so the key is deleted
        # and the checkbox resets to True.
        _table_flag = get_state("_scene_selected_changed_by_table", False)
        if _table_flag:
            # Data table 'selected' was edited — pre-set ALL checkbox keys
            # for this file to match the dataframe BEFORE creating widgets.
            # Streamlit will use these session_state values when rendering.
            for idx in range(n_scenes):
                cb_key = f"csv_file_scene_{path_hash}_{idx}"
                try:
                    del st.session_state[cb_key]
                except KeyError:
                    pass
                st.session_state[cb_key] = idx in selected_scenes
            set_state("_scene_selected_changed_by_table", False)

        scene_selections = []
        cols = st.columns(min(4, n_scenes))
        for idx in range(n_scenes):
            with cols[idx % len(cols)]:
                # Build scene label with estimated well ID if available
                scene_name = scene_names[idx] if idx < len(scene_names) else f"Scene_{idx}"
                scene_label = _scene_display_label(
                    scene_name,
                    estimated_well_ids[idx] if idx < len(estimated_well_ids) else None,
                )
                is_selected = st.checkbox(
                    scene_label, value=idx in selected_scenes, key=f"csv_file_scene_{path_hash}_{idx}"
                )
                if is_selected:
                    scene_selections.append(idx)

        # Auto-sync checkbox state to dataframe — no "Apply" button needed
        # for the current file. Changes are written immediately so the data
        # table and "Save CSV" always reflect the latest checkbox state.
        if "selected" in df.columns and "scene_index" in df.columns:
            changed = False
            for idx in range(n_scenes):
                mask = (df["path"] == file_path) & (df["scene_index"] == idx)
                new_val = idx in scene_selections
                if mask.any() and bool(df.loc[mask, "selected"].iloc[0]) != new_val:
                    df.loc[mask, "selected"] = new_val
                    changed = True
            if changed:
                set_state("dataset_paths", df)
                _bump_file_table_version()
                csv_path = get_state("csv_filepath")
                if csv_path:
                    df.to_csv(csv_path, index=False)
                # Rerun so the data_editor (which rendered before this
                # scene selector) picks up the updated 'selected' column.
                st.rerun()

        # "Apply to All Files" — batch-applies this file's scene selection to all files
        if st.button("Apply to All Files", key=f"csv_apply_scene_all_{path_hash}") or pressed_by_assistant(
            f"csv_apply_scene_all_{path_hash}"
        ):
            if not scene_selections:
                st.error("At least one scene must be selected")
            else:
                if "selected" in df.columns and "scene_index" in df.columns:
                    for idx in range(n_scenes):
                        mask = df["scene_index"] == idx
                        df.loc[mask, "selected"] = idx in scene_selections
                    set_state("dataset_paths", df)
                    _bump_file_table_version()
                    csv_path = get_state("csv_filepath")
                    if csv_path:
                        df.to_csv(csv_path, index=False)
                    st.success(f"Applied to all files: {len(scene_selections)}/{n_scenes} scenes")
                    st.rerun()

        # Show current selection
        if scene_selections:
            if len(scene_selections) == n_scenes:
                st.info(f"This file: All {n_scenes} scenes")
            else:
                st.info(f"This file: {len(scene_selections)}/{n_scenes} scenes")


def render_metadata_buttons(meta: dict, params: dict):
    """Render full metadata expander.

    Note: Voxel sizes are auto-saved when metadata is first loaded in render_metadata_section(),
    so no manual save button is needed.
    """
    with st.expander("Full Metadata"):
        # Create display version of metadata with formatted values and proper ordering
        display_meta = {}
        # Basic info first
        for key in ["dims", "shape", "num_timepoints", "num_channels", "num_z", "num_scenes"]:
            if key in meta:
                display_meta[key] = meta[key]
        # Voxel sizes
        for key in ["voxel_size_x_um", "voxel_size_y_um", "voxel_size_z_um", "anisotropy_ratio"]:
            if key in meta:
                display_meta[key] = meta[key]
        # Time interval - convert to minutes for display
        if "time_interval_ms" in meta and meta["time_interval_ms"] is not None:
            display_meta["time_interval_min"] = round(meta["time_interval_ms"] / 60000, 2)
        # Channel and scene info
        for key in ["channels", "scenes", "scene_positions", "estimated_well_ids"]:
            if key in meta and meta[key]:
                display_meta[key] = meta[key]
        # Any remaining keys
        for key, value in meta.items():
            if key not in display_meta and key != "time_interval_ms":
                display_meta[key] = value
        st.json(display_meta)


def _sync_metadata_to_all_files(params: dict):
    """Sync metadata-derived values to the dataset_paths dataframe for ALL files.

    Populates scene_index, scenes, tp_start/tp_end, and channels columns
    from metadata and current widget values. Only writes if a value is
    missing (None/NaN). Called once per render, not per-file.
    """
    dataset_df = get_state("dataset_paths")
    if dataset_df is None or len(dataset_df) == 0:
        return

    # U12: this previously ran on every CSV-mode render. Skip the (recursive,
    # per-file) metadata scan when the file table is unchanged since the last
    # successful sync. The sync only mutates the table when a value is missing,
    # so re-running on an unchanged signature can never produce new writes.
    _sync_sig = file_table_signature(dataset_df)
    if st.session_state.get("_metadata_sync_signature") == _sync_sig:
        return

    changed = False
    nd2_mode = get_state("nd2_reader_mode") or "nd2_direct"

    # Ensure scene_index column exists and fill missing with 0
    if "scene_index" not in dataset_df.columns:
        dataset_df["scene_index"] = 0
        changed = True
    elif dataset_df["scene_index"].isna().any():
        dataset_df["scene_index"] = dataset_df["scene_index"].fillna(0).astype("Int64")
        changed = True

    # Ensure scenes column can hold strings
    if "scenes" in dataset_df.columns and dataset_df["scenes"].dtype != object:
        dataset_df["scenes"] = dataset_df["scenes"].astype(object)

    # Populate or normalize scenes from metadata for each unique file. Reading ND2
    # metadata is I/O-bound (remote S3 stream / SMB stat), so: (1) skip files whose
    # rows are already labeled — no read needed, which makes an already-populated
    # file list load instantly — and (2) read the remaining files CONCURRENTLY
    # instead of one-at-a-time. Reads happen off the main thread; the dataframe is
    # mutated here on the main thread from the collected results.
    if "scenes" in dataset_df.columns:
        paths_needing_meta = [
            fp
            for fp in dataset_df["path"].unique()
            if _scenes_need_metadata(dataset_df.loc[dataset_df["path"] == fp, "scenes"])
        ]
        metas = _read_metadata_concurrent(paths_needing_meta, nd2_mode)
        for file_path in paths_needing_meta:
            meta = metas.get(str(file_path))
            if not meta:
                continue
            file_rows = dataset_df.loc[dataset_df["path"] == file_path]
            scene_names = meta.get("scene_names", [])
            estimated_well_ids = meta.get("estimated_well_ids") or []
            if scene_names:
                for _, row in file_rows.iterrows():
                    si = int(row["scene_index"]) if pd.notna(row.get("scene_index")) else 0
                    if si < len(scene_names):
                        expected_label = _scene_display_label(
                            scene_names[si],
                            estimated_well_ids[si] if si < len(estimated_well_ids) else None,
                        )
                        cur = row.get("scenes")
                        if pd.isna(cur) or str(cur).strip() != expected_label:
                            dataset_df.loc[row.name, "scenes"] = expected_label
                            changed = True

    # Populate tp_start/tp_end from global tp_range param where missing
    if "tp_start" in dataset_df.columns and dataset_df["tp_start"].isna().any():
        tp_range = get_param(params, "tp_range", "")
        if tp_range:
            tp_s, tp_e = pd.NA, pd.NA
            if "-" in str(tp_range):
                parts = str(tp_range).split("-")
                try:
                    tp_s = int(parts[0].strip())
                    tp_e = int(parts[1].strip()) if len(parts) > 1 else tp_s
                except ValueError:
                    pass
            else:
                try:
                    tp_s = int(str(tp_range).strip())
                    tp_e = tp_s
                except ValueError:
                    pass
            if pd.notna(tp_s):
                dataset_df["tp_start"] = dataset_df["tp_start"].astype("Int64")
                dataset_df["tp_end"] = dataset_df["tp_end"].astype("Int64")
                dataset_df.loc[dataset_df["tp_start"].isna(), "tp_start"] = tp_s
                dataset_df.loc[dataset_df["tp_end"].isna(), "tp_end"] = tp_e
                changed = True

    # Populate channels from the channels_to_process widget where missing
    if "channels" in dataset_df.columns:
        ch_missing = dataset_df["channels"].isna() | (dataset_df["channels"].astype(str).str.strip() == "")
        if ch_missing.any():
            # Read from the widget's current session_state value
            ch_val = st.session_state.get("channels_to_process")
            if ch_val:
                # Convert list to comma-separated string (multiselect returns a list)
                if isinstance(ch_val, (list, tuple)):
                    ch_str = ",".join(str(c) for c in ch_val)
                else:
                    ch_str = str(ch_val).strip()
                if ch_str:
                    if dataset_df["channels"].dtype != object:
                        dataset_df["channels"] = dataset_df["channels"].astype(object)
                    dataset_df.loc[ch_missing, "channels"] = ch_str
                changed = True

    if changed:
        set_state("dataset_paths", dataset_df)
        # Bump table version so data_editor refreshes with new values
        set_state("file_table_version", get_state("file_table_version", 0) + 1)

    # Record the post-sync signature so an unchanged table is skipped next
    # render (U12). Recompute because a sync may have mutated the table.
    st.session_state["_metadata_sync_signature"] = file_table_signature(dataset_df)


def render_processing_params(meta: dict, params: dict, file_path: str = ""):
    """Render processing parameters section."""
    st.markdown("---")
    section("Processing Parameters")

    # Use file-specific widget keys to avoid Streamlit session state collisions
    # when switching between files in CSV mode
    file_key = hashlib.md5(file_path.encode(), usedforsecurity=False).hexdigest()[:8] if file_path else "default"

    # Look up per-file values from CSV row when in CSV mode
    csv_tp_range = ""
    csv_channels = ""
    dataset_df = get_state("dataset_paths")
    if dataset_df is not None and file_path:
        row_mask = dataset_df["path"] == file_path
        if row_mask.any():
            row = dataset_df.loc[row_mask].iloc[0]
            tp_start = str(row.get("tp_start", "")).strip() if pd.notna(row.get("tp_start", "")) else ""
            tp_end = str(row.get("tp_end", "")).strip() if pd.notna(row.get("tp_end", "")) else ""
            if tp_start and tp_end and tp_start != tp_end:
                csv_tp_range = f"{tp_start}-{tp_end}"
            elif tp_start:
                csv_tp_range = tp_start
            if "channels" in dataset_df.columns:
                ch_val = row.get("channels", "")
                csv_channels = str(ch_val).strip() if pd.notna(ch_val) else ""

    # Timepoint range uses a dedicated widget key so the global params->widget
    # sync pass cannot clear or overwrite the live per-file edit before this
    # page persists it.
    _tp_widget_key = f"load_data_tp_range_{file_key}"
    current_tp_saved = csv_tp_range if csv_tp_range else str(get_param(params, "tp_range", "") or "")
    _seed_persisted_widget_value(_tp_widget_key, current_tp_saved)
    num_tp = meta.get("num_timepoints", 0)
    tp_help = (
        f"1-based inclusive. This file has {num_tp} timepoints (1-{num_tp}). Leave empty for all."
        if num_tp > 0
        else "Leave empty for all timepoints"
    )
    st.text_input(
        "Timepoint Range (e.g., '1-100' or '5')",
        key=_tp_widget_key,
        help=tp_help,
        on_change=_persist_load_data_timepoint_range,
        args=(_tp_widget_key, file_path),
    )

    # Channels to process: multiselect with channel names (like ROI Detection Channel)
    num_channels = meta.get("num_channels", 1)
    meta_channels = meta.get("channels", [])
    proc_channel_names = []
    for i in range(num_channels):
        if i < len(meta_channels) and meta_channels[i]:
            proc_channel_names.append(f"{i}: {meta_channels[i]}")
        else:
            ch_name = get_param(params, f"ch{i}_name", f"Channel {i}")
            proc_channel_names.append(f"{i}: {ch_name}")

    # Parse current selection from CSV or params
    current_ch_str = csv_channels if csv_channels else get_param(params, "channels_to_process", "all")
    _current_ch_norm = str(current_ch_str).strip().lower()
    if _current_ch_norm == "none":
        # Explicit "process no channels" sentinel -> re-seed an empty selection
        # (distinct from "all"/missing, which select every channel).
        current_ch_indices = []
    elif _current_ch_norm == "all" or not _current_ch_norm:
        current_ch_indices = list(range(num_channels))
    else:
        try:
            current_ch_indices = [int(c.strip()) for c in str(current_ch_str).split(",") if c.strip()]
            current_ch_indices = [c for c in current_ch_indices if 0 <= c < num_channels]
        except ValueError:
            current_ch_indices = list(range(num_channels))

    # Pre-seed the widget's session_state once and omit ``default=``: mixing a
    # dynamic ``key=`` with ``default=`` desyncs (Streamlit ignores ``default``
    # whenever the key already exists, and warns). Pre-seeding also lets us
    # prune stale options if the channel count shrank for this file.
    _ch_key = f"channels_to_process_input_{file_key}"
    _ch_options = list(range(num_channels))
    if _ch_key in st.session_state:
        _existing = st.session_state[_ch_key]
        if isinstance(_existing, list):
            _pruned = [c for c in _existing if c in _ch_options]
            if _pruned != _existing:
                st.session_state[_ch_key] = _pruned
    else:
        st.session_state[_ch_key] = current_ch_indices
    channels_to_process_sel = st.multiselect(
        "Channels to Process",
        options=_ch_options,
        format_func=lambda x: proc_channel_names[x] if x < len(proc_channel_names) else f"Channel {x}",
        key=_ch_key,
        help="Select which channels to include in preprocessing. Deselect channels you don't need to save time.",
    )
    # Convert selection to string for storage.
    # Preserve original CSV string when selection hasn't changed to avoid
    # normalizing "0,1,2" → "all" on round-trip (user didn't change anything).
    if not channels_to_process_sel:
        # An explicit empty selection means "process NO channels" — emit the
        # "none" sentinel so preprocessing can distinguish it from a missing
        # value (which defaults to all). See orchestrator._parse_channel_filter.
        channels_to_process = "none"
    elif set(channels_to_process_sel) == set(current_ch_indices):
        # Selection matches what was loaded — preserve the original string
        channels_to_process = current_ch_str
    elif len(channels_to_process_sel) == num_channels:
        channels_to_process = "all"
    else:
        channels_to_process = ",".join(str(c) for c in sorted(channels_to_process_sel))
    if channels_to_process != current_ch_str:
        set_param("channels_to_process", channels_to_process)
        # Also set in session_state so widget_collectors can find it
        st.session_state["channels_to_process"] = channels_to_process
        # Also update dataset_df 'channels' column for this file
        dataset_df = get_state("dataset_paths")
        if dataset_df is not None and file_path and "channels" in dataset_df.columns:
            dataset_df.loc[dataset_df["path"] == file_path, "channels"] = channels_to_process
            set_state("dataset_paths", dataset_df)
            # Also save to CSV
            csv_path = get_state("csv_filepath")
            if csv_path:
                dataset_df.to_csv(csv_path, index=False)
    # Always sync session_state for widget collector (even if value didn't change this render)
    st.session_state["channels_to_process"] = channels_to_process

    st.markdown("**Channel Specification**")
    col1, col2 = st.columns(2)

    # Use selectbox (not multiselect) for channel selectors to avoid the
    # ambiguous empty-list state that multiselect produces when cleared.
    # Selectbox always has exactly one value, so "None" is an explicit option
    # that survives session-state resets from sync_widget_state_from_params.

    # Capture names in local vars so lambdas bind to the correct list
    _nuc_names = list(proc_channel_names)
    _n_ch = num_channels

    with col1:
        # -1 sentinel = "None" (no fluorescent nuclei channel). Required for
        # brightfield-only datasets where the nuclei channel is generated by
        # label-free prediction instead of being captured directly. Mirrors the
        # cyto/bf widgets below, which already allow -1 ("not set").
        # Coerce gracefully: stale CSV values may be "" (None sentinel from a
        # prior save) or missing entirely; default to -1 in either case.
        try:
            current_nuc = int(get_param(params, "nuclei_channel_index", -1))
        except (TypeError, ValueError):
            current_nuc = -1
        nuc_options = [-1] + list(range(_n_ch))
        nuc_default = current_nuc if current_nuc in nuc_options else -1
        if (
            "nuclei_channel_index_sel" not in st.session_state
            or st.session_state["nuclei_channel_index_sel"] not in nuc_options
        ):
            st.session_state["nuclei_channel_index_sel"] = nuc_default
        nuclei_ch = st.selectbox(
            "Nuclei FL Channel",
            options=nuc_options,
            format_func=lambda x, _names=_nuc_names, _nc=_n_ch: (
                "— None —" if x == -1 else (_names[x] if x < len(_names) else f"Channel {x}")
            ),
            key="nuclei_channel_index_sel",
            help=(
                "Fluorescent channel containing nuclei signal (e.g., H2B, DAPI). "
                "Select '— None —' for brightfield-only datasets where nuclei "
                "are generated via label-free prediction."
            ),
        )
        # Store "" when not set so downstream code gating on None/"" works correctly,
        # matching the cyto/bf widget convention.
        nuc_param = "" if nuclei_ch == -1 else nuclei_ch
        if nuclei_ch != current_nuc:
            set_param("nuclei_channel_index", nuc_param)
        # Keep session_state key for widget collector
        st.session_state["nuclei_channel_index"] = nuc_param
        set_state("nuclei_ch_idx", nuclei_ch)

        # Secondary nuclei channel for dual H2B experiments.
        # -1 (None) is the default — preserves single-channel behavior.
        # Uses selectbox (not multiselect) per CLAUDE.md to avoid stale empty-list state.
        current_nuc2 = int(get_param(params, "nuclei_channel_index_secondary", -1))
        # When the primary nuclei channel is None, a real secondary channel is
        # meaningless (downstream merge code requires a primary). Restrict the
        # options to None-only and disable the widget so stale selections don't
        # silently persist.
        if nuclei_ch == -1:
            nuc2_options = [-1]
        else:
            nuc2_options = [-1] + [i for i in range(_n_ch) if i != nuclei_ch]
        nuc2_default = current_nuc2 if current_nuc2 in nuc2_options else -1
        if (
            "nuclei_channel_index_secondary_sel" not in st.session_state
            or st.session_state["nuclei_channel_index_secondary_sel"] not in nuc2_options
        ):
            st.session_state["nuclei_channel_index_secondary_sel"] = nuc2_default
        nuclei_ch2 = st.selectbox(
            "Nuclei FL Channel 2 (dual H2B)",
            options=nuc2_options,
            format_func=lambda x, _names=_nuc_names, _nc=_n_ch: (
                "— None —" if x == -1 else (_names[x] if x < len(_names) else f"Channel {x}")
            ),
            key="nuclei_channel_index_secondary_sel",
            disabled=(nuclei_ch == -1),
            help=(
                "Optional second nuclei channel for dual H2B sorting experiments. "
                "Both channels are preprocessed independently, then summed into a "
                "merged channel used for segmentation/tracking. Per-channel "
                "intensities remain available for classification."
            ),
        )
        if nuclei_ch2 != current_nuc2:
            set_param("nuclei_channel_index_secondary", nuclei_ch2)
        st.session_state["nuclei_channel_index_secondary"] = nuclei_ch2
        set_state("nuclei_ch_idx_secondary", nuclei_ch2)

        if nuclei_ch != -1 and nuclei_ch2 != -1:
            # Resolve through the shared helper so Load Data, Preprocessing and
            # Segment all name the same merged channel. Resolve against the
            # pending widget selections — `params` may not carry them yet on this
            # rerun, and the merge flag is only set a few lines below.
            merged_idx = resolve_merged_nuclei_channel_index(
                {
                    **params,
                    "nuclei_merge_enabled": "True",
                    "nuclei_channel_index": str(nuclei_ch),
                    "nuclei_channel_index_secondary": str(nuclei_ch2),
                    "channel_count": str(get_param(params, "channel_count", _n_ch)),
                }
            )
            st.info(
                f"Dual nuclei mode active: C{nuclei_ch} + C{nuclei_ch2} will be "
                f"preprocessed independently and merged into C{merged_idx} "
                f"(nuclei_merged) for segmentation."
            )
            # Auto-enable the merge flag when a secondary channel is chosen.
            # get_param may return a string ("false"), so normalise to bool.
            _merge_already_on = str(get_param(params, "nuclei_merge_enabled", False)).strip().lower() in (
                "true",
                "1",
                "yes",
            )
            if not _merge_already_on:
                set_param("nuclei_merge_enabled", True)

    _cyto_names = ["None"] + list(proc_channel_names)

    with col2:
        current_cyto = int(get_param(params, "cyto_channel_index", -1))
        cyto_options = [-1] + list(range(_n_ch))
        cyto_default = current_cyto if current_cyto in cyto_options else -1
        if (
            "cyto_channel_index_sel" not in st.session_state
            or st.session_state["cyto_channel_index_sel"] not in cyto_options
        ):
            st.session_state["cyto_channel_index_sel"] = cyto_default
        cyto_ch = st.selectbox(
            "Cytoplasm FL Channel",
            options=cyto_options,
            format_func=lambda x, _names=_cyto_names, _nc=_n_ch: _names[x + 1] if -1 <= x < _nc else f"Channel {x}",
            key="cyto_channel_index_sel",
            help="Fluorescent channel containing cytoplasm signal (None = not set)",
        )
        # Store "" when not set so downstream code gating on None/"" works correctly
        cyto_param = "" if cyto_ch == -1 else cyto_ch
        if cyto_ch != current_cyto:
            set_param("cyto_channel_index", cyto_param)
        st.session_state["cyto_channel_index"] = cyto_param

    # Brightfield channel for label-free prediction
    _bf_names = ["None (not set)"] + list(proc_channel_names)

    current_bf = int(get_param(params, "bf_channel_index", -1))
    bf_options = [-1] + list(range(_n_ch))
    bf_default = current_bf if current_bf in bf_options else -1
    if "bf_channel_index_sel" not in st.session_state or st.session_state["bf_channel_index_sel"] not in bf_options:
        st.session_state["bf_channel_index_sel"] = bf_default
    bf_ch = st.selectbox(
        "Brightfield Channel",
        options=bf_options,
        format_func=lambda x, _names=_bf_names, _nc=_n_ch: _names[x + 1] if -1 <= x < _nc else f"Channel {x}",
        key="bf_channel_index_sel",
        help="Channel containing brightfield signal (required for label-free prediction)",
    )
    # Store "" when not set so downstream code gating on None/"" works correctly
    bf_param = "" if bf_ch == -1 else bf_ch
    if bf_ch != current_bf:
        set_param("bf_channel_index", bf_param)
    # Always sync session_state for widget collector (even if value didn't change this render)
    st.session_state["bf_channel_index"] = bf_param
    set_state("bf_ch_idx", bf_ch)


def render_crop_dimensions_table(file_path: str, meta: dict):
    """Render a table showing crop dimensions for each scene.

    This provides a quick overview of calculated ROI crop coordinates
    at the top of the page before the split layout. Uses the same format
    as the CSV file table (render_file_table) for consistency.

    Shows table immediately when file is loaded, with empty crop values
    that fill in as Calculate Crop is run for each scene.
    """
    dataset_df = get_state("dataset_paths")
    if dataset_df is None:
        return

    # Check if crop columns exist - if not, add them
    crop_cols = ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]
    if not all(col in dataset_df.columns for col in crop_cols):
        for col in crop_cols:
            if col not in dataset_df.columns:
                dataset_df[col] = None
        set_state("dataset_paths", dataset_df)

    # Get rows for this file
    file_rows = dataset_df[dataset_df["path"] == file_path].copy()
    if len(file_rows) == 0:
        return

    # Get original dimensions for header. Y/X come from the trailing two
    # entries of the TCZYX shape — no metadata path ever populated the
    # "height"/"width" keys this used to read, so the header always said 0x0.
    orig_z = meta.get("num_z", 0)
    shape = meta.get("shape") or []
    orig_y = int(shape[-2]) if len(shape) >= 2 else 0
    orig_x = int(shape[-1]) if len(shape) >= 2 else 0

    # Display columns in exact CSV order:
    # path, br_path, scene, valid, selected, scenes, tp_start, tp_end, channels, crop_*
    csv_column_order = [
        "path",
        "br_path",
        "scene_index",
        "valid",
        "selected",
        "scenes",
        "tp_start",
        "tp_end",
        "channels",
        "crop_z_min",
        "crop_z_max",
        "crop_y_min",
        "crop_y_max",
        "crop_x_min",
        "crop_x_max",
    ]
    display_cols = [c for c in csv_column_order if c in file_rows.columns]
    display_df = file_rows[display_cols].copy()

    # Show status: how many scenes have crop coords calculated
    num_calculated = display_df["crop_z_min"].notna().sum()
    total_scenes = len(display_df)
    status = f" ({num_calculated}/{total_scenes} calculated)" if total_scenes > 1 else ""

    section(f"ROI Crop Dimensions{status} (Original: {orig_z}x{orig_y}x{orig_x})")
    st.caption("`crop_*_max` values are stop-exclusive bounds, matching Python slicing.")
    st.dataframe(
        display_df,
        column_config={
            "crop_z_min": st.column_config.NumberColumn("crop_z_min"),
            "crop_z_max": st.column_config.NumberColumn("crop_z_stop", help="Stop-exclusive Z bound"),
            "crop_y_min": st.column_config.NumberColumn("crop_y_min"),
            "crop_y_max": st.column_config.NumberColumn("crop_y_stop", help="Stop-exclusive Y bound"),
            "crop_x_min": st.column_config.NumberColumn("crop_x_min"),
            "crop_x_max": st.column_config.NumberColumn("crop_x_stop", help="Stop-exclusive X bound"),
        },
        hide_index=True,
        width="stretch",
        height=min(180, 35 + 35 * len(display_df)),
    )

    # Save CSV button
    if st.button("Save CSV", key="single_path_save_csv_btn") or pressed_by_assistant("single_path_save_csv_btn"):
        project_root = Path(get_state("project_root", "project"))
        paths_csv_dir = project_root / "paths_csv"
        paths_csv_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = paths_csv_dir / f"file_list_{timestamp}.csv"
        dataset_df.to_csv(csv_path, index=False)
        set_state("csv_filepath", str(csv_path))
        # Keep processing_parameters.csv consistent with the current
        # project_root and newly-saved file list.
        from ..params import ensure_project_dir_synced

        ensure_project_dir_synced(project_root, file_list_csv=csv_path)
        st.success(f"Saved to {csv_path.name}")


def _resolve_crop_histogram_channels(
    roi_channel: int,
    params: dict,
    crop_use_lf: bool,
) -> tuple[int, int | None]:
    """Resolve primary (nuclei) and secondary (cell) channels for the crop ROI preview.

    The user's ROI Detection Channel selection (``roi_channel``) is authoritative
    for the primary display — the histogram preview must match the channel the
    crop calculation actually uses. The secondary overlay shows the *other* LF
    virtual channel (when LF crop is on) or the cyto channel (FL mode), if and
    only if it differs from ``roi_channel``.

    Returns
    -------
    (primary_ch, secondary_ch_or_None)
    """
    secondary: int | None = None
    if crop_use_lf:
        try:
            lf_cell = int(get_param(params, "lf_cell_channel_index", -1))
        except (TypeError, ValueError):
            lf_cell = -1
        try:
            lf_nuc = int(get_param(params, "lf_nuclei_channel_index", -1))
        except (TypeError, ValueError):
            lf_nuc = -1
        if lf_cell >= 0 and lf_cell != roi_channel:
            secondary = lf_cell
        elif lf_nuc >= 0 and lf_nuc != roi_channel:
            secondary = lf_nuc
    else:
        cyto_idx = int(get_param(params, "cyto_channel_index", -1))
        if cyto_idx > -1 and cyto_idx != roi_channel:
            secondary = cyto_idx
    return roi_channel, secondary


def _generate_single_channel_histogram(
    file_path: str,
    crop_tp: int,
    crop_ch: int,
    scene_idx: int,
    channel_names: list[str],
    apply_br: bool,
    meta_channels: list[str],
    log_prefix: str,
    params: dict | None,
    num_real_channels: int | None,
) -> dict | None:
    """Generate histogram data for a single channel. Returns dict or None on failure."""
    print(
        f"[{log_prefix}] Requesting C={crop_ch} ({channel_names[crop_ch] if crop_ch < len(channel_names) else crop_ch})"
    )

    try:
        # Use LF prediction for virtual channels
        _is_lf = (
            num_real_channels is not None
            and params is not None
            and crop_ch >= num_real_channels
            and get_param(params, "crop_use_label_free", False)
        )
        if _is_lf:
            vol = _get_lf_zstack_for_crop(file_path, crop_tp, crop_ch, scene_idx, params)
        else:
            vol = get_cached_zstack_for_crop(file_path, crop_tp, crop_ch, scene_idx)
        mode_str = f"{np.median(vol):.1f}" if vol is not None else "N/A"
        print(
            f"[{log_prefix}] Got volume for C={crop_ch}: shape={vol.shape if vol is not None else None}, "
            f"mode~{mode_str}"
        )
        if vol is None:
            return None

        # Apply BR subtraction if enabled
        is_br_subtracted = False
        if apply_br:
            br_path_val = get_state("br_path_input", "")
            if br_path_val:
                try:
                    from bfs2.preprocessing.black_reference import subtract_black_reference_inplace

                    br_map = _get_cached_br_channel_map(br_path_val, _br_cache_dir())
                    vol_shape = (vol.shape[1], vol.shape[2])
                    br_img = _get_br_for_channel(br_map, crop_ch, meta_channels, vol_shape)
                    if br_img is not None:
                        vol = subtract_black_reference_inplace(vol, br_img)
                        is_br_subtracted = True
                        print(f"[{log_prefix}] BR subtracted for C={crop_ch}")
                except Exception as e:
                    print(f"[{log_prefix}] BR subtraction failed: {e}")

        # Modal contrast stretch: subtract mode (camera offset / background)
        # so histogram and thresholds reflect actual signal above background.
        # This is critical for label-free channels where background can be high.
        sample_step = max(1, int(np.cbrt(vol.size / 100000)))
        raw_sample = vol[::sample_step, ::sample_step, ::sample_step].ravel().astype(np.float32)
        mode_value_hist = float(np.median(raw_sample))
        # Use mode (peak of histogram) instead of median for more accurate background
        try:
            _hist_quick, _edges_quick = np.histogram(raw_sample, bins=256)
            _peak_bin = np.argmax(_hist_quick)
            mode_value_hist = float((_edges_quick[_peak_bin] + _edges_quick[_peak_bin + 1]) / 2)
        except Exception:
            pass  # fallback to median

        # Apply modal stretch: subtract background mode, clip to 0
        sample = np.clip(raw_sample - mode_value_hist, 0, None)

        # Compute histogram on modal-stretched data
        hist_min = 0.0
        hist_max = float(np.percentile(sample, 99.9)) if np.any(sample > 0) else 1.0
        hist, bin_edges = np.histogram(sample, bins=100, range=(hist_min, max(hist_max, 1.0)))

        # Compute percentiles on stretched data
        percentiles = {
            "p50": float(np.percentile(sample, 50)),
            "p90": float(np.percentile(sample, 90)),
            "p95": float(np.percentile(sample, 95)),
            "p99": float(np.percentile(sample, 99)),
            "p99.9": float(np.percentile(sample, 99.9)),
        }

        # Compute auto threshold using robust algorithm
        auto_threshold = None
        auto_method = None
        otsu_threshold_display = None
        percentile_threshold_display = None
        binary_mask_slice = None
        raw_intensity_slice = None
        center_z = vol.shape[0] // 2
        try:
            from bfs2.segmentation.roi_detection import calculate_robust_threshold

            auto_thr, method_used, debug_info = calculate_robust_threshold(
                vol, verbose=True, br_subtracted=is_br_subtracted
            )
            auto_method = method_used

            # Convert absolute threshold to modal-stretched domain for histogram display
            mode_value = debug_info.get("modal_stretch_mode")
            stretch_threshold = debug_info.get("threshold_before_mode_add")
            # Use stretch_threshold (already in modal-stretched domain) for histogram
            if stretch_threshold is not None:
                auto_threshold = float(stretch_threshold)
            else:
                # Fallback: subtract our computed mode from absolute threshold
                auto_threshold = max(0.0, float(auto_thr) - mode_value_hist)

            otsu_threshold_display = None
            raw_otsu_threshold = debug_info.get("otsu_threshold")
            if raw_otsu_threshold is not None:
                if debug_info.get("modal_stretch_valid"):
                    otsu_threshold_display = float(raw_otsu_threshold)
                else:
                    otsu_threshold_display = max(0.0, float(raw_otsu_threshold) - mode_value_hist)

            percentile_threshold_display = None
            raw_percentile_threshold = debug_info.get("percentile_threshold")
            if raw_percentile_threshold is not None:
                if debug_info.get("modal_stretch_valid"):
                    percentile_threshold_display = float(raw_percentile_threshold)
                else:
                    percentile_threshold_display = max(0.0, float(raw_percentile_threshold) - mode_value_hist)

            # Use mid-Z from crop region if available (shows in-focus plane)
            center_z = vol.shape[0] // 2

            # Check dataframe for scene-specific crop coords
            hist_dataset_df = get_state("dataset_paths")
            if hist_dataset_df is not None and "crop_z_min" in hist_dataset_df.columns:
                hist_scene_row = hist_dataset_df[
                    (hist_dataset_df["path"] == file_path) & (hist_dataset_df["scene_index"] == scene_idx)
                ]
                if len(hist_scene_row) > 0 and pd.notna(hist_scene_row.iloc[0].get("crop_z_min")):
                    z_min = int(hist_scene_row.iloc[0]["crop_z_min"])
                    z_max = int(hist_scene_row.iloc[0]["crop_z_max"])
                    center_z = (z_min + z_max) // 2
                    print(f"[{log_prefix}] Using crop region mid-Z: {center_z} (from Z[{z_min}:{z_max}])")

            # Fallback to session state if scene matches
            if center_z == vol.shape[0] // 2 and get_state("crop_coords_calculated"):
                if get_state("crop_coords_scene", -1) == scene_idx:
                    crop_coords_hist = get_state("crop_coords")
                    if crop_coords_hist:
                        center_z = (crop_coords_hist[0] + crop_coords_hist[1]) // 2
                        print(f"[{log_prefix}] Using session state mid-Z: {center_z}")

            center_slice = vol[center_z].astype(np.float32)
            raw_intensity_slice = center_slice  # Keep for visualization
            print(f"[{log_prefix}] Binary mask using Z={center_z}")

            if mode_value is not None and stretch_threshold is not None:
                # Apply modal stretch like ROI detection does
                stretched = np.clip(center_slice - mode_value, 0, None)
                binary_mask_slice = (stretched > stretch_threshold).astype(np.uint8)
                print(
                    f"[{log_prefix}] Binary mask: stretch_thr={stretch_threshold:.1f}, mode={mode_value:.1f}, "
                    f"fg_pct={100 * binary_mask_slice.mean():.2f}%"
                )
            else:
                # Fallback: use absolute threshold on raw data
                binary_mask_slice = (center_slice > auto_thr).astype(np.uint8)
                print(
                    f"[{log_prefix}] Binary mask (no stretch): threshold={auto_thr:.1f}, "
                    f"fg_pct={100 * binary_mask_slice.mean():.2f}%"
                )
        except Exception as e:
            print(f"Could not compute auto threshold: {e}")
            import traceback

            traceback.print_exc()

        vol_median = float(np.median(vol))
        ch_name = channel_names[crop_ch] if crop_ch < len(channel_names) else f"Ch{crop_ch}"
        print(f"[{log_prefix}] Storing histogram for {ch_name}: median={vol_median:.1f}")

        return {
            "hist": hist,
            "bin_edges": bin_edges,
            "percentiles": percentiles,
            "channel": crop_ch,
            "channel_name": ch_name,
            "vol_median": vol_median,
            "mode_value": mode_value_hist,
            "auto_threshold": auto_threshold,
            "auto_method": auto_method,
            "otsu_threshold": otsu_threshold_display,
            "percentile_threshold": percentile_threshold_display,
            "binary_mask_slice": binary_mask_slice,
            "raw_intensity_slice": raw_intensity_slice,
            "binary_mask_z": center_z,
            "vol_z_size": vol.shape[0],
            "br_subtracted": is_br_subtracted,
            "scene_idx": scene_idx,
        }
    except Exception as e:
        print(f"[{log_prefix}] Failed to generate histogram for C={crop_ch}: {e}")
        return None


def _generate_crop_histogram_data(
    file_path: str,
    crop_tp: int,
    nuclei_ch: int,
    scene_idx: int,
    channel_names: list[str],
    apply_br: bool,
    meta_channels: list[str],
    state_key: str = "crop_histogram_data",
    log_prefix: str = "HISTOGRAM",
    params: dict | None = None,
    num_real_channels: int | None = None,
    cell_ch: int | None = None,
) -> None:
    """Generate histogram data for crop visualization. Stores result in session state.

    Loads the Z-stack volume for nuclei (and optionally cell) channel, applies BR
    subtraction, computes histogram, percentiles, auto threshold, and binary mask.
    Results stored in session state under the given key with sub-keys "nuclei" and
    optionally "cell" for display by _display_crop_histogram().
    """
    with st.spinner("Loading channel data for histogram..."):
        nuclei_data = _generate_single_channel_histogram(
            file_path=file_path,
            crop_tp=crop_tp,
            crop_ch=nuclei_ch,
            scene_idx=scene_idx,
            channel_names=channel_names,
            apply_br=apply_br,
            meta_channels=meta_channels,
            log_prefix=log_prefix,
            params=params,
            num_real_channels=num_real_channels,
        )
        if nuclei_data is None:
            st.error("Could not load volume for histogram")
            return

        cell_data = None
        if cell_ch is not None and cell_ch != nuclei_ch:
            cell_data = _generate_single_channel_histogram(
                file_path=file_path,
                crop_tp=crop_tp,
                crop_ch=cell_ch,
                scene_idx=scene_idx,
                channel_names=channel_names,
                apply_br=apply_br,
                meta_channels=meta_channels,
                log_prefix=log_prefix,
                params=params,
                num_real_channels=num_real_channels,
            )

        set_state(
            state_key,
            {
                "nuclei": nuclei_data,
                "cell": cell_data,
                "roi_channel": nuclei_ch,
                "scene_idx": scene_idx,
                # Keep top-level compat fields for scene_changed checks
                **{k: v for k, v in nuclei_data.items() if k in ("scene_idx",)},
            },
        )


def _style_figure_for_theme(fig) -> None:
    """Make a matplotlib figure readable on the app background in light and dark mode."""
    try:
        theme_type = st.context.theme.type
    except Exception:  # noqa: BLE001 - theme is unavailable outside a browser session
        theme_type = None
    color = "#E2E8F0" if theme_type == "dark" else "#0F172A"
    fig.patch.set_alpha(0)
    for ax in fig.axes:
        ax.patch.set_alpha(0)
        ax.tick_params(which="both", colors=color)
        for label in (ax.title, ax.xaxis.label, ax.yaxis.label):
            label.set_color(color)
        for spine in ax.spines.values():
            spine.set_color(color)
        legend = ax.get_legend()
        if legend is not None:
            legend.get_frame().set_facecolor("none")
            legend.get_frame().set_edgecolor(color)
            for text in legend.get_texts():
                text.set_color(color)


def _display_crop_histogram(
    state_key: str,
    channel_names: list[str],
    save_outputs: bool = False,
    save_base_name: str = "",
    project_root: Path | None = None,
) -> None:
    """Display histogram chart, threshold table, and binary mask from session state.

    Supports dual-channel display: nuclei (magenta) and cell (green) histograms
    overlaid on the same plot, with separate ROI visualization panels.
    """
    hist_data = get_state(state_key)
    if hist_data is None:
        return

    # Extract nuclei and cell sub-dicts from new multi-channel format
    nuc_data = hist_data.get("nuclei")
    cell_data = hist_data.get("cell")
    if nuc_data is None:
        return

    # Determine which threshold mode is chosen
    _params = get_params()
    _threshold_mode = get_param(_params, "crop_threshold_mode", "Auto (robust)")

    try:
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        # --- Dual-channel histogram plot ---
        fig_hist, ax = plt.subplots(figsize=(8, 4.5))

        # Nuclei histogram (magenta)
        nuc_bin_edges = nuc_data["bin_edges"]
        nuc_bin_centers = (nuc_bin_edges[:-1] + nuc_bin_edges[1:]) / 2
        nuc_width = (nuc_bin_edges[1] - nuc_bin_edges[0]) * 0.9
        ax.bar(
            nuc_bin_centers,
            nuc_data["hist"],
            width=nuc_width,
            color="magenta",
            alpha=0.5,
            label=f"Nuclei: {nuc_data['channel_name']}",
        )

        # Cell histogram (green) if available
        if cell_data is not None:
            cell_bin_edges = cell_data["bin_edges"]
            cell_bin_centers = (cell_bin_edges[:-1] + cell_bin_edges[1:]) / 2
            cell_width = (cell_bin_edges[1] - cell_bin_edges[0]) * 0.9
            ax.bar(
                cell_bin_centers,
                cell_data["hist"],
                width=cell_width,
                color="green",
                alpha=0.5,
                label=f"Cell: {cell_data['channel_name']}",
            )

        # Draw auto threshold lines for each channel in channel color
        nuc_auto = nuc_data.get("auto_threshold")
        nuc_method = nuc_data.get("auto_method", "auto")
        if nuc_auto is not None:
            ax.axvline(
                x=nuc_auto,
                linestyle="--",
                color="magenta",
                linewidth=1.5,
                alpha=0.8,
                label=f"Nuclei auto({nuc_method}): {nuc_auto:.0f}",
            )
        if cell_data is not None:
            cell_auto = cell_data.get("auto_threshold")
            cell_method = cell_data.get("auto_method", "auto")
            if cell_auto is not None:
                ax.axvline(
                    x=cell_auto,
                    linestyle="--",
                    color="green",
                    linewidth=1.5,
                    alpha=0.8,
                    label=f"Cell auto({cell_method}): {cell_auto:.0f}",
                )

        # Draw percentile lines for nuclei (lighter, dashed)
        nuc_pcts = nuc_data["percentiles"]
        pct_colors = {"p50": "gray", "p90": "orange", "p95": "salmon", "p99": "darkred", "p99.9": "purple"}
        for pname, pval in nuc_pcts.items():
            ax.axvline(x=pval, linestyle=":", color=pct_colors.get(pname, "black"), alpha=0.4, linewidth=0.8)

        # Draw the CHOSEN threshold as a RED dashed thick line
        # Determine chosen threshold value for the ROI channel (nuclei)
        chosen_thr = None
        chosen_label = ""
        if _threshold_mode == "Auto (robust)" and nuc_auto is not None:
            chosen_thr = nuc_auto
            chosen_label = f"Chosen (auto): {chosen_thr:.0f}"
        elif _threshold_mode == "Otsu":
            chosen_thr = nuc_data.get("otsu_threshold")
            if chosen_thr is not None:
                chosen_label = f"Chosen (otsu): {chosen_thr:.0f}"
        elif _threshold_mode == "Percentile":
            _pct_val = float(get_param(_params, "crop_threshold_percentile", 97.0))
            # Interpolate from nuclei percentiles
            if _pct_val >= 99.0:
                _p99 = nuc_pcts.get("p99", 0)
                _p999 = nuc_pcts.get("p99.9", 0)
                chosen_thr = _p99 + (_p999 - _p99) * (_pct_val - 99.0) / 0.9
            elif _pct_val >= 95.0:
                _p95 = nuc_pcts.get("p95", 0)
                _p99 = nuc_pcts.get("p99", 0)
                chosen_thr = _p95 + (_p99 - _p95) * (_pct_val - 95.0) / 4.0
            elif _pct_val >= 90.0:
                _p90 = nuc_pcts.get("p90", 0)
                _p95 = nuc_pcts.get("p95", 0)
                chosen_thr = _p90 + (_p95 - _p90) * (_pct_val - 90.0) / 5.0
            else:
                _p50 = nuc_pcts.get("p50", 0)
                _p90 = nuc_pcts.get("p90", 0)
                chosen_thr = _p50 + (_p90 - _p50) * (_pct_val - 50.0) / 40.0
            chosen_label = f"Chosen (p{_pct_val:.0f}): {chosen_thr:.0f}"
        elif _threshold_mode == "Manual Intensity":
            chosen_thr = float(get_param(_params, "crop_threshold_manual", 150.0))
            chosen_label = f"Chosen (manual): {chosen_thr:.0f}"

        if chosen_thr is not None:
            ax.axvline(x=chosen_thr, linestyle="--", color="red", linewidth=3, label=chosen_label)

        ax.set_yscale("log")
        ax.set_xlabel("Intensity")
        ax.set_ylabel("Count")
        br_label = " (BR-subtracted)" if nuc_data.get("br_subtracted") else ""
        ax.set_title(f"Intensity Histogram{br_label}")
        ax.legend(fontsize=8, loc="upper right")
        fig_hist.tight_layout()
        _style_figure_for_theme(fig_hist)
        with media_frame("load_crop_histogram", "S"):
            st.pyplot(fig_hist)
        plt.close(fig_hist)

        # --- Threshold summary table ---
        table_data = []
        # Auto thresholds
        if nuc_auto is not None:
            table_data.append(
                {"Channel": "Nuclei", "Threshold": f"AUTO ({nuc_method})", "Intensity": f"{nuc_auto:.1f}"}
            )
        if cell_data is not None and cell_data.get("auto_threshold") is not None:
            _ca = cell_data["auto_threshold"]
            _cm = cell_data.get("auto_method", "auto")
            table_data.append({"Channel": "Cell", "Threshold": f"AUTO ({_cm})", "Intensity": f"{_ca:.1f}"})
        # Percentiles for nuclei
        for k, v in nuc_pcts.items():
            table_data.append({"Channel": "Nuclei", "Threshold": k, "Intensity": f"{v:.1f}"})
        # Percentiles for cell
        if cell_data is not None:
            for k, v in cell_data["percentiles"].items():
                table_data.append({"Channel": "Cell", "Threshold": k, "Intensity": f"{v:.1f}"})
        if chosen_thr is not None:
            table_data.insert(0, {"Channel": "ROI", "Threshold": "CHOSEN", "Intensity": f"{chosen_thr:.1f}"})
        pct_df = pd.DataFrame(table_data)
        st.dataframe(pct_df, hide_index=True, width="stretch")

    except ImportError:
        st.warning("Matplotlib not available for histogram visualization")
        if nuc_data:
            nuc_auto = nuc_data.get("auto_threshold")
            nuc_method = nuc_data.get("auto_method", "auto")
            if nuc_auto is not None:
                st.write(f"**Nuclei AUTO ({nuc_method}):** {nuc_auto:.1f}")
            st.write("**Nuclei Percentiles:**", nuc_data.get("percentiles", {}))
        if cell_data:
            cell_auto = cell_data.get("auto_threshold")
            cell_method = cell_data.get("auto_method", "auto")
            if cell_auto is not None:
                st.write(f"**Cell AUTO ({cell_method}):** {cell_auto:.1f}")
            st.write("**Cell Percentiles:**", cell_data.get("percentiles", {}))

    # --- ROI Visualization panels ---
    # Collect panels: nuclei always, cell if available
    _panels = [("nuclei", nuc_data, [1, 0, 1, 0.3], "magenta")]
    if cell_data is not None and cell_data.get("binary_mask_slice") is not None:
        _panels.append(("cell", cell_data, [0, 1, 0, 0.3], "lime"))

    for _panel_name, _panel_data, _overlay_color, _rect_color in _panels:
        binary_mask_slice = _panel_data.get("binary_mask_slice")
        raw_intensity_slice = _panel_data.get("raw_intensity_slice")
        if binary_mask_slice is None:
            continue

        mask_z = _panel_data.get("binary_mask_z", "?")
        vol_z_size = _panel_data.get("vol_z_size", "?")
        ch_label = _panel_data.get("channel_name", _panel_name)
        fg_pct = 100.0 * binary_mask_slice.mean()
        st.markdown(f"**ROI Visualization - {ch_label} (Z={mask_z}/{vol_z_size}):**")
        st.caption(f"Foreground: {fg_pct:.2f}% of pixels | Using mid-Z from crop region if available")

        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(12, 5.25))

            # Panel 1: Raw intensity with contrast stretch
            if raw_intensity_slice is not None:
                vmin = float(np.percentile(raw_intensity_slice, 1))
                vmax = float(np.percentile(raw_intensity_slice, 99.5))
                axes[0].imshow(raw_intensity_slice, cmap="gray", vmin=vmin, vmax=vmax)
                axes[0].set_title(f"{_panel_name.title()} Intensity (fg={fg_pct:.2f}%)")
            else:
                axes[0].imshow(binary_mask_slice, cmap="gray", vmin=0, vmax=1)
                axes[0].set_title(f"{_panel_name.title()} Binary Mask (fg={fg_pct:.2f}%)")
            axes[0].set_xlabel("X")
            axes[0].set_ylabel("Y")
            axes[0].axis("on")

            # Panel 2: Raw intensity with binary mask overlay + crop bounds
            if raw_intensity_slice is not None:
                axes[1].imshow(raw_intensity_slice, cmap="gray", vmin=vmin, vmax=vmax)
                mask_overlay = np.zeros((*binary_mask_slice.shape, 4))
                mask_overlay[binary_mask_slice > 0] = _overlay_color
                axes[1].imshow(mask_overlay)
            else:
                axes[1].imshow(binary_mask_slice, cmap="gray", vmin=0, vmax=1)

            # Try to use actual crop coordinates if available
            actual_crop = None
            z_bounds = None
            crop_coords_state = get_state("crop_coords")
            if crop_coords_state is not None and len(crop_coords_state) == 6:
                z0, z1, y0, y1, x0, x1 = crop_coords_state
                actual_crop = (int(y0), int(y1), int(x0), int(x1))
                z_bounds = (int(z0), int(z1))

            if actual_crop:
                y0, y1, x0, x1 = actual_crop
                rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=_rect_color, linewidth=2)
                axes[1].add_patch(rect)
                z_str = f", Z[{z_bounds[0]}:{z_bounds[1]}]" if z_bounds else ""
                axes[1].set_title(f"Crop Bounds: Y[{y0}:{y1}], X[{x0}:{x1}]{z_str}")
            else:
                # Fallback: use morphological cleanup to remove scatter before computing 2D bounds
                from scipy.ndimage import binary_opening

                cleaned = binary_opening(binary_mask_slice, iterations=3)
                ys, xs = np.where(cleaned > 0)
                if len(ys) > 0:
                    y0, y1 = int(ys.min()), int(ys.max())
                    x0, x1 = int(xs.min()), int(xs.max())
                    rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=_rect_color, linewidth=2)
                    axes[1].add_patch(rect)

                    # Draw the padded box the crop will actually take. Showing
                    # only the raw ROI here made a configured crop_percentage
                    # look like it was being ignored.
                    from bfs2.preprocessing.crop import expand_bounds_to_percentage

                    try:
                        pct = float(str(get_param(get_params(), "crop_percentage", "100") or "100").strip())
                    except ValueError:
                        pct = 100.0
                    height, width = binary_mask_slice.shape[:2]
                    py0, py1 = expand_bounds_to_percentage(y0, y1, pct, height)
                    px0, px1 = expand_bounds_to_percentage(x0, x1, pct, width)
                    if pct != 100.0:
                        pad_rect = plt.Rectangle(
                            (px0, py0),
                            px1 - px0,
                            py1 - py0,
                            fill=False,
                            edgecolor=_rect_color,
                            linewidth=1.5,
                            linestyle="--",
                        )
                        axes[1].add_patch(pad_rect)
                        axes[1].set_title(
                            f"ROI X[{x0}:{x1}] Y[{y0}:{y1}] — crop {pct:g}% X[{px0}:{px1}] Y[{py0}:{py1}]"
                        )
                    else:
                        axes[1].set_title(f"2D ROI Bounds: X[{x0}:{x1}], Y[{y0}:{y1}] (crop 100%)")
                else:
                    axes[1].set_title("No foreground detected!")

            axes[1].set_xlabel("X")
            axes[1].set_ylabel("Y")
            axes[1].axis("on")

            plt.tight_layout()

            # Save before theming: the file keeps matplotlib's opaque defaults.
            saved_name = ""
            if save_outputs and project_root is not None and save_base_name:
                try:
                    bbox_dir = project_root / "LoadData" / "3DBoundingBox"
                    bbox_dir.mkdir(parents=True, exist_ok=True)
                    save_path = bbox_dir / f"{save_base_name}_{_panel_name}_roi.png"
                    fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
                    saved_name = save_path.name
                except Exception as _save_err:
                    print(f"[CROP] Failed to save ROI visualization: {_save_err}")

            _style_figure_for_theme(fig)
            with media_frame(f"load_roi_{_panel_name}", "S"):
                st.pyplot(fig)
            if saved_name:
                st.caption(f"Saved: {saved_name}")

            plt.close(fig)
        except ImportError:
            st.write(f"Binary mask shape: {binary_mask_slice.shape}")
            st.write(f"Foreground pixels: {binary_mask_slice.sum()}")

    # Save histogram stats if enabled
    if save_outputs and project_root is not None and save_base_name:
        try:
            import matplotlib.pyplot as plt

            stats_dir = project_root / "LoadData" / "3DBoundingBoxStats"
            stats_dir.mkdir(parents=True, exist_ok=True)

            # Save histogram plot for each channel
            for _sname, _sdata in [("nuclei", nuc_data), ("cell", cell_data)]:
                if _sdata is None:
                    continue
                percentiles = _sdata.get("percentiles", {})
                auto_threshold = _sdata.get("auto_threshold")
                auto_method = _sdata.get("auto_method", "auto")
                hist_vals = _sdata.get("hist")
                bin_edges = _sdata.get("bin_edges")
                if hist_vals is not None and bin_edges is not None:
                    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                    fig_h, ax_h = plt.subplots(figsize=(8, 4))
                    _bar_color = "magenta" if _sname == "nuclei" else "green"
                    ax_h.bar(
                        bin_centers,
                        hist_vals,
                        width=bin_centers[1] - bin_centers[0],
                        color=_bar_color,
                        alpha=0.7,
                    )
                    if auto_threshold is not None:
                        ax_h.axvline(
                            auto_threshold,
                            color="red",
                            linestyle="--",
                            label=f"AUTO ({auto_method}): {auto_threshold:.1f}",
                        )
                    for _pname, pval in percentiles.items():
                        ax_h.axvline(pval, color="orange", linestyle=":", alpha=0.5)
                    ax_h.set_xlabel("Intensity")
                    ax_h.set_ylabel("Count")
                    ch_name = _sdata.get("channel_name", f"C{_sdata.get('channel', '?')}")
                    ax_h.set_title(f"Histogram: {ch_name}")
                    ax_h.legend(fontsize=8)
                    fig_h.tight_layout()
                    hist_path = stats_dir / f"{save_base_name}_{_sname}_histogram.png"
                    fig_h.savefig(str(hist_path), dpi=150, bbox_inches="tight")
                    plt.close(fig_h)

                # Save stats CSV
                table_rows = [{"Metric": k, "Value": f"{v:.1f}"} for k, v in percentiles.items()]
                if auto_threshold is not None:
                    table_rows.insert(0, {"Metric": f"AUTO ({auto_method})", "Value": f"{auto_threshold:.1f}"})
                table_rows.append({"Metric": "median", "Value": f"{_sdata.get('vol_median', 0):.1f}"})
                stats_csv_path = stats_dir / f"{save_base_name}_{_sname}_stats.csv"
                pd.DataFrame(table_rows).to_csv(str(stats_csv_path), index=False)
            st.caption(f"Saved stats to {stats_dir.name}/")
        except Exception as _save_err:
            print(f"[CROP] Failed to save histogram stats: {_save_err}")


def render_crop_settings(file_path: str, params: dict, meta: dict):
    """Render crop settings UI."""
    st.markdown("---")
    section("3D Bounding Box Cropping")

    sm.checkbox("Enable 3D Bounding Box Cropping", "crop_enabled", default=False)
    crop_enabled = sm.get("crop_enabled")

    if not crop_enabled:
        return

    # Label-free prediction for crop ROI detection — shown prominently at top
    sm.checkbox(
        "Use Label-Free Prediction for Crop ROI",
        "crop_use_label_free",
        default=False,
        help=(
            "Run label-free prediction on the selected timepoint to generate "
            "synthetic fluorescence for 3D bounding box detection. "
            "Required when no fluorescent channels are available."
        ),
    )
    crop_use_lf = sm.get("crop_use_label_free")
    if crop_use_lf != get_param(params, "crop_use_label_free", False):
        # Auto-set dependent params when toggling LF crop
        if crop_use_lf:
            # Set ROI to LF nuclei virtual channel (prediction will run on BF internally)
            # and disable BR subtraction (not needed for predicted fluorescence)
            _lf_nuclei, _lf_cell = label_free_channel_indices(int(get_param(params, "channel_count", 1)))
            set_param("lf_nuclei_channel_index", str(_lf_nuclei), save=True)
            set_param("lf_cell_channel_index", str(_lf_cell), save=True)
            set_param("crop_roi_channel", str(_lf_nuclei))
            set_param("crop_z_detect_channels", str(_lf_nuclei))
            set_param("crop_apply_br", "false")
        else:
            # Restore FL defaults: nuclei channel for ROI, enable BR subtraction
            _nuc_ch = int(get_param(params, "nuclei_channel_index", 0))
            set_param("crop_roi_channel", str(_nuc_ch))
            set_param("crop_z_detect_channels", str(_nuc_ch))
            set_param("crop_apply_br", "true")
        # Clear histogram cache since channel changed
        set_state("crop_histogram_data", None)
        set_state("csv_crop_histogram_data", None)
        st.session_state["_params_widget_reload_required"] = True
        # Force rerun so widgets pick up new session state values
        st.rerun()

    # Ensure LF channel indices are set when LF crop is enabled
    # (they may have been cleared by clear_dataset_state on dataset switch)
    if crop_use_lf:
        _lf_nuclei, _lf_cell = label_free_channel_indices(int(get_param(params, "channel_count", 1)))
        if get_param(params, "lf_nuclei_channel_index", None) is None:
            set_param("lf_nuclei_channel_index", str(_lf_nuclei), save=True)
            set_param("lf_cell_channel_index", str(_lf_cell), save=True)
        if get_param(params, "crop_roi_channel", None) is None:
            set_param("crop_roi_channel", str(_lf_nuclei))

    col1, col2 = st.columns(2)
    with col1:
        sm.slider(
            "Crop %",
            "crop_percentage",
            default=115,
            min_value=5,
            max_value=200,
            step=1,
            help="<100% = shrink ROI, 100% = exact ROI, >100% = pad ROI (XY only)",
        )
        crop_percentage = sm.get("crop_percentage")

        sm.checkbox(
            "XY-only (keep full Z)",
            "crop_xy_only",
            default=False,
            help="Crop XY to percentage, keep all Z planes within ROI",
        )
        crop_xy_only = sm.get("crop_xy_only")

        # Use GPU for ROI detection
        sm.checkbox(
            "Use GPU for ROI",
            "crop_use_gpu",
            default=True,
            help="Use GPU-accelerated ROI detection (faster, requires CuPy)",
        )
        crop_use_gpu = sm.get("crop_use_gpu")

        # Min component size filter (filters out small debris)
        # Uses RELATIVE threshold: % of largest component size
        current_min_comp_saved = float(get_param(params, "crop_min_component_pct", 30.0))
        min_comp_widget_key = "load_data_crop_min_component_pct_slider"
        _seed_persisted_widget_value(min_comp_widget_key, current_min_comp_saved)
        st.slider(
            "Min Component Size (% of largest)",
            min_value=0.1,
            max_value=50.0,
            step=0.5,
            key=min_comp_widget_key,
            help="Keep components larger than this % of the largest component. "
            "E.g., 10% keeps components ≥10% the size of the largest. "
            "Lower values keep more small pieces, higher values keep only the main colony.",
            on_change=_persist_load_data_crop_min_component_pct,
            args=(min_comp_widget_key,),
        )

    with col2:
        # Remove zero-padded borders option
        sm.checkbox(
            "Remove Zero-Padded Borders",
            "crop_remove_zero_padding",
            default=False,
            help="Remove zero-padded voxels before calculating crop region. Improves ROI detection.",
        )
        remove_zero_padding = sm.get("crop_remove_zero_padding")

        # Apply BR subtraction before ROI detection
        sm.checkbox(
            "Apply BR Subtraction",
            "crop_apply_br",
            default=True,
            help="Subtract black reference image before ROI detection. Removes camera offset and fixed pattern noise for more accurate Z boundaries.",
        )
        apply_br = sm.get("crop_apply_br")

        # Use specific timepoint option
        sm.checkbox(
            "Use Specific Timepoint",
            "crop_use_specific_timepoint",
            default=False,
            help="Use a specific timepoint (e.g., end of timelapse when colony is largest)",
        )
        use_specific_tp = sm.get("crop_use_specific_timepoint")

    # Timepoint selector (shown when specific timepoint enabled)
    if use_specific_tp:
        crop_tp_max = max(1, meta.get("num_timepoints", 1))
        # Widget displays 1-based; canonical crop_timepoint is 0-based (+1 display / -1 persist).
        # Use a display-only key so the canonical "crop_timepoint" session key is never
        # polluted with the 1-based value (the generic collector would persist it un-converted).
        crop_tp_val = min(int(get_param(params, "crop_timepoint", 0)) + 1, crop_tp_max)
        # Clear stale session state that exceeds new max
        if "crop_tp_single" in st.session_state and st.session_state["crop_tp_single"] > crop_tp_max:
            st.session_state["crop_tp_single"] = crop_tp_val
        crop_tp_display = st.number_input("Crop Timepoint", 1, crop_tp_max, crop_tp_val, key="crop_tp_single")
        crop_tp = crop_tp_display - 1  # 0-based for internal use
        if crop_tp != get_param(params, "crop_timepoint", 0):
            set_param("crop_timepoint", crop_tp)
    else:
        crop_tp = 0

    # Channel selector for ROI detection
    num_channels = meta.get("num_channels", 1)
    meta_channels = meta.get("channels", [])
    channel_options = list(range(num_channels))
    channel_names = {}
    for i in range(num_channels):
        # Get channel name from metadata first, then params, then default
        if i < len(meta_channels) and meta_channels[i]:
            ch_name = meta_channels[i]
        else:
            ch_name = get_param(params, f"ch{i}_name", f"Channel {i}")
        channel_names[i] = f"{i}: {ch_name}"

    # Add label-free virtual channels to selectable options
    lf_nuclei_ch = get_param(params, "lf_nuclei_channel_index", None)
    lf_cell_ch = get_param(params, "lf_cell_channel_index", None)
    if crop_use_lf or lf_nuclei_ch is not None or lf_cell_ch is not None:
        # Use BF channel name for display (e.g., "TL" from Brightfield Channel widget)
        _bf_idx = int(get_param(params, "bf_channel_index", 0))
        _bf_name = get_param(params, f"ch{_bf_idx}_name", "BF")
        if lf_nuclei_ch is not None:
            lf_nuc_idx = int(lf_nuclei_ch)
            channel_options.append(lf_nuc_idx)
            channel_names[lf_nuc_idx] = f"{lf_nuc_idx}: {_bf_name}_nuclei (label-free)"
        if lf_cell_ch is not None:
            lf_cell_idx = int(lf_cell_ch)
            channel_options.append(lf_cell_idx)
            channel_names[lf_cell_idx] = f"{lf_cell_idx}: {_bf_name}_cell (label-free)"

    current_roi_ch = int(get_param(params, "crop_roi_channel", get_state("nuclei_ch_idx", 0)))
    if current_roi_ch not in channel_options:
        current_roi_ch = channel_options[0] if channel_options else 0

    # Resolve effective ROI selection: prefer widget session_state (user's
    # interactive choice), then fall back to CSV params value.  Delete the
    # key before creating the widget to avoid Streamlit's key/index
    # conflict (same pattern as sm.checkbox / sm.multiselect).
    #
    # A single-choice control must be a selectbox, not a
    # ``multiselect(max_selections=1)``: the multiselect can hold an empty
    # list whose state does not survive a Streamlit rerun, so the ROI channel
    # silently snaps back to the default.
    _roi_default = current_roi_ch
    if "crop_roi_channel" in st.session_state:
        _ss_val = st.session_state["crop_roi_channel"]
        if isinstance(_ss_val, list):
            # Migrate any stale multiselect state (list) to a scalar choice.
            _valid = [v for v in _ss_val if v in channel_options]
            if _valid:
                _roi_default = _valid[0]
        elif _ss_val in channel_options:
            _roi_default = _ss_val
        try:
            del st.session_state["crop_roi_channel"]
        except KeyError:
            pass

    # When LF crop is enabled, always use the LF channel from params
    if crop_use_lf:
        _param_roi = int(get_param(params, "crop_roi_channel", 0))
        if _param_roi >= num_channels:
            _roi_default = _param_roi

    _roi_index = channel_options.index(_roi_default) if _roi_default in channel_options else 0

    def _on_roi_channel_change():
        _ch = coerce_channel_index(st.session_state.get("crop_roi_channel"), current_roi_ch)
        if _ch != int(get_param(get_params(), "crop_roi_channel", 0)):
            set_param("crop_roi_channel", str(_ch))
            set_state("crop_histogram_data", None)

    roi_channel_sel = st.selectbox(
        "ROI Detection Channel",
        options=channel_options,
        index=_roi_index,
        format_func=lambda x: channel_names.get(x, f"Channel {x}"),
        key="crop_roi_channel",
        on_change=_on_roi_channel_change,
        help="Channel to use for XY bounding box detection (fluorescent or label-free channels)",
    )
    roi_channel = roi_channel_sel if roi_channel_sel is not None else current_roi_ch

    # Z Detection Channels — combine multiple channels for Z-extent detection
    # Load saved selection from CSV
    saved_z_chs_str = get_param(params, "crop_z_detect_channels", "")
    if saved_z_chs_str:
        try:
            saved_z_chs = [int(c.strip()) for c in str(saved_z_chs_str).split(",") if c.strip()]
            saved_z_chs = [c for c in saved_z_chs if c in channel_options]
        except (ValueError, TypeError):
            saved_z_chs = []
    else:
        saved_z_chs = []
    # An empty selection is allowed ("clear all"): the crop runner falls back to
    # the ROI channel at execution time, so we no longer force-seed the widget
    # with a default here (doing so made "clear all" impossible).

    # Resolve effective Z selection: prefer widget session_state, then CSV
    _z_sel = saved_z_chs
    if "crop_z_channels" in st.session_state:
        _ss_val = st.session_state["crop_z_channels"]
        if isinstance(_ss_val, list):
            _valid = [v for v in _ss_val if v in channel_options]
            if _valid:
                _z_sel = _valid
        try:
            del st.session_state["crop_z_channels"]
        except KeyError:
            pass

    def _on_z_channels_change():
        # Allow an empty selection to persist ("clear all"). We do NOT
        # repopulate a default here — the crop runner applies the ROI channel
        # fallback at execution time, so silently re-selecting it would make
        # clearing the field impossible.
        _raw = st.session_state.get("crop_z_channels") or []
        _sel = sorted({c for c in (coerce_channel_index(v, -1) for v in _raw) if c >= 0})
        _new_str = ",".join(str(c) for c in _sel)
        st.session_state["crop_z_detect_channels"] = _new_str
        _saved = str(get_param(get_params(), "crop_z_detect_channels", ""))
        if _new_str != _saved:
            set_param("crop_z_detect_channels", _new_str)

    z_detect_channels = st.multiselect(
        "Z Detection Channels",
        options=channel_options,
        default=_z_sel,
        format_func=lambda x: channel_names.get(x, f"Channel {x}"),
        key="crop_z_channels",
        on_change=_on_z_channels_change,
        help="Channels to combine for Z-extent detection. Use multiple channels if signal decays differently across Z. Label-free channels can be used. Leave empty to use the ROI detection channel.",
    )
    # Honor an empty selection ("clear all"); the crop runner falls back to the
    # ROI channel at execution time.
    z_detect_channels = sorted(dict.fromkeys(z_detect_channels))
    # Keep string mirror in sync for collectors
    new_z_str = ",".join(str(c) for c in z_detect_channels)
    st.session_state["crop_z_detect_channels"] = new_z_str

    # =========================================================================
    # Threshold Settings Section
    # =========================================================================
    st.markdown("---")
    st.markdown("**Threshold Settings**")

    # Threshold mode: auto, percentile, or manual
    threshold_modes = ["Auto (robust)", "Otsu", "Percentile", "Manual Intensity"]
    sm.radio(
        "Threshold Mode",
        "crop_threshold_mode",
        options=threshold_modes,
        default="Auto (robust)",
        horizontal=True,
        param_name="crop_threshold_mode",
        help="Auto: scores gap/otsu/background/percentile candidates. Otsu: use Otsu threshold directly. Percentile: use Nth percentile. Manual: fixed intensity value.",
    )
    threshold_mode = sm.get("crop_threshold_mode")

    # Show channel statistics from metadata if available
    channel_stats = meta.get("channel_stats", [])
    if channel_stats and roi_channel < len(channel_stats):
        stats = channel_stats[roi_channel]
        mode_val = stats.get("mode", 0)
        p99 = stats.get("p99", 0)
        p999 = stats.get("p99.9", 0)
        _ch_label = (
            channel_names[roi_channel]
            if isinstance(channel_names, list) and roi_channel < len(channel_names)
            else channel_names.get(roi_channel, f"Channel {roi_channel}")
            if isinstance(channel_names, dict)
            else f"Channel {roi_channel}"
        )
        st.info(f"**{_ch_label}** - Mode (offset): {mode_val:.0f}, P99: {p99:.0f}, P99.9: {p999:.0f}")

    # Percentile input
    if threshold_mode == "Otsu":
        hist_data = get_state("crop_histogram_data")
        _nuc_hist = hist_data.get("nuclei") if hist_data else None
        otsu_display = _nuc_hist.get("otsu_threshold") if _nuc_hist else None
        if otsu_display is not None:
            st.metric("Otsu Threshold", f"{float(otsu_display):.0f}")
        else:
            st.caption("Generate histogram to preview the Otsu threshold for the selected ROI channel.")

    elif threshold_mode == "Percentile":
        col_pct1, col_pct2 = st.columns([2, 1])
        with col_pct1:
            sm.slider(
                "Percentile",
                "crop_threshold_percentile",
                default=97.0,
                min_value=50.0,
                max_value=99.9,
                step=0.5,
                help="Pixels above this percentile are considered foreground",
            )
            threshold_percentile = sm.get("crop_threshold_percentile")
        with col_pct2:
            # Show estimated threshold from histogram data if available, else from metadata
            hist_data = get_state("crop_histogram_data")
            _nuc_hist = hist_data.get("nuclei") if hist_data else None
            if _nuc_hist and "percentiles" in _nuc_hist:
                # Use actual histogram percentiles for accurate estimate
                pcts = _nuc_hist["percentiles"]
                if threshold_percentile >= 99.0:
                    p99 = pcts.get("p99", 0)
                    p999 = pcts.get("p99.9", 0)
                    est_thr = p99 + (p999 - p99) * (threshold_percentile - 99.0) / 0.9
                elif threshold_percentile >= 95.0:
                    p95 = pcts.get("p95", 0)
                    p99 = pcts.get("p99", 0)
                    est_thr = p95 + (p99 - p95) * (threshold_percentile - 95.0) / 4.0
                elif threshold_percentile >= 90.0:
                    p90 = pcts.get("p90", 0)
                    p95 = pcts.get("p95", 0)
                    est_thr = p90 + (p95 - p90) * (threshold_percentile - 90.0) / 5.0
                else:
                    p50 = pcts.get("p50", 0)
                    p90 = pcts.get("p90", 0)
                    est_thr = p50 + (p90 - p50) * (threshold_percentile - 50.0) / 40.0
                st.metric("Est. Threshold", f"{est_thr:.0f}")
            elif channel_stats and roi_channel < len(channel_stats):
                # Fallback to metadata stats
                stats = channel_stats[roi_channel]
                p99 = stats.get("p99", 0)
                p999 = stats.get("p99.9", 0)
                if threshold_percentile >= 99.0:
                    est_thr = p99 + (p999 - p99) * (threshold_percentile - 99.0) / 0.9
                else:
                    est_thr = stats.get("mode", 0) + (p99 - stats.get("mode", 0)) * (threshold_percentile - 50) / 49
                st.metric(
                    "Est. Threshold", f"{est_thr:.0f}", help="From metadata (generate histogram for accurate value)"
                )

    # Manual intensity input
    elif threshold_mode == "Manual Intensity":
        col_man1, col_man2 = st.columns([2, 1])
        with col_man1:
            sm.number_input(
                "Threshold Intensity",
                "crop_threshold_manual",
                default=150.0,
                min_value=0.0,
                max_value=65535.0,
                step=10.0,
                help="Pixels above this intensity are considered foreground",
            )
        with col_man2:
            # Suggest values based on channel stats
            if channel_stats and roi_channel < len(channel_stats):
                stats = channel_stats[roi_channel]
                mode_val = stats.get("mode", 100)
                st.caption(f"Suggested: {mode_val + 30:.0f} to {mode_val + 100:.0f}")

    # Scene selector for multi-scene files (moved before histogram so crop_scene is available)
    num_scenes = meta.get("num_scenes", 1)
    if num_scenes > 1:
        scene_names = meta.get("scene_names", [f"Scene {i}" for i in range(num_scenes)])
        crop_scene = st.selectbox(
            "Scene to Crop",
            options=list(range(num_scenes)),
            format_func=lambda x: scene_names[x] if x < len(scene_names) else f"Scene {x}",
            index=0,
            key="crop_scene_select",
            help="Select which scene to calculate crop for and generate histogram",
        )
    else:
        crop_scene = 0

    # Save outputs checkbox
    sm.checkbox(
        "Save ROI visualization & histogram stats",
        "crop_save_outputs",
        default=False,
        help="Save bounding box overlay to LoadData/3DBoundingBox/ and histogram stats to LoadData/3DBoundingBoxStats/",
    )
    save_crop_outputs = sm.get("crop_save_outputs")

    # Histogram button and display
    st.markdown("---")
    hist_col1, hist_col2 = st.columns([1, 3])
    with hist_col1:
        show_histogram = st.button(
            "Show Histogram", key="show_crop_histogram", help="Generate intensity histogram for the selected channel"
        ) or pressed_by_assistant("show_crop_histogram")

    # Auto-regenerate when scene changes so ROI image stays in sync
    hist_data = get_state("crop_histogram_data")
    scene_changed = hist_data is not None and hist_data.get("scene_idx") != crop_scene

    # Build flat list for histogram functions (indexed by channel number)
    _max_ch = max(channel_names.keys()) + 1 if channel_names else num_channels
    channel_names_list = [channel_names.get(i, f"Channel {i}") for i in range(_max_ch)]

    _hist_nuclei_ch, _hist_cell_ch = _resolve_crop_histogram_channels(roi_channel, params, bool(crop_use_lf))

    if show_histogram or scene_changed or hist_data is not None:
        if show_histogram or scene_changed:
            _generate_crop_histogram_data(
                file_path=file_path,
                crop_tp=crop_tp,
                nuclei_ch=_hist_nuclei_ch,
                scene_idx=crop_scene,
                channel_names=channel_names_list,
                apply_br=apply_br,
                meta_channels=meta_channels,
                state_key="crop_histogram_data",
                log_prefix="HISTOGRAM",
                params=params,
                num_real_channels=num_channels,
                cell_ch=_hist_cell_ch,
            )
        # Build save base name: filename_S#_C#_T#
        _file_stem = Path(file_path).stem if file_path else "unknown"
        _save_name = f"{_file_stem}_S{crop_scene}_C{roi_channel}_T{crop_tp + 1}"
        _proj_root = Path(get_state("project_root", "project"))
        _display_crop_histogram(
            state_key="crop_histogram_data",
            channel_names=channel_names_list,
            save_outputs=save_crop_outputs,
            save_base_name=_save_name,
            project_root=_proj_root,
        )

    st.markdown("---")

    # Buttons for single scene and all scenes
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        calc_single = st.button("Calculate Crop (This Scene)", key="calc_crop_btn") or pressed_by_assistant(
            "calc_crop_btn"
        )
    with btn_col2:
        calc_all = (
            (
                st.button("Calculate All Scenes", key="calc_crop_all_btn", type="primary")
                or pressed_by_assistant("calc_crop_all_btn")
            )
            if num_scenes > 1
            else False
        )

    if calc_single or calc_all:
        action_params = _sync_load_data_widget_params(save=True)
        crop_percentage = int(get_param(action_params, "crop_percentage", crop_percentage))
        crop_xy_only = str(get_param(action_params, "crop_xy_only", crop_xy_only)).lower() == "true"
        remove_zero_padding = (
            str(get_param(action_params, "crop_remove_zero_padding", remove_zero_padding)).lower() == "true"
        )
        apply_br = str(get_param(action_params, "crop_apply_br", apply_br)).lower() in ("true", "1", "yes")
        crop_use_gpu = str(get_param(action_params, "crop_use_gpu", crop_use_gpu)).lower() == "true"
        roi_channel = int(get_param(action_params, "crop_roi_channel", roi_channel))
        use_specific_tp = (
            str(get_param(action_params, "crop_use_specific_timepoint", use_specific_tp)).lower() == "true"
        )
        crop_tp = int(get_param(action_params, "crop_timepoint", crop_tp)) if use_specific_tp else 0
        z_detect_channels_str = str(get_param(action_params, "crop_z_detect_channels", "") or "").strip()
        if z_detect_channels_str:
            z_detect_channels = [int(c.strip()) for c in z_detect_channels_str.split(",") if c.strip()]
        elif roi_channel is not None:
            z_detect_channels = [roi_channel]

        scenes_to_process = list(range(num_scenes)) if calc_all else [crop_scene]
        # Get scene names list for display and CSV
        scene_names_list = meta.get("scene_names", [f"Scene {i}" for i in range(num_scenes)])
        estimated_well_ids = meta.get("estimated_well_ids") or []

        # Get current processing params for new rows
        current_tp_range = get_param(action_params, "tp_range", "")
        current_channels = get_param(action_params, "channels_to_process", "all")
        tp_start_val, tp_end_val = "", ""
        if current_tp_range:
            if "-" in current_tp_range:
                parts = current_tp_range.split("-")
                tp_start_val = parts[0].strip()
                tp_end_val = parts[1].strip() if len(parts) > 1 else ""
            else:
                tp_start_val = current_tp_range.strip()
                tp_end_val = current_tp_range.strip()

        with st.spinner(f"Calculating crop for {len(scenes_to_process)} scene(s)..."):
            try:
                from concurrent.futures import ThreadPoolExecutor, as_completed

                crop_ch = roi_channel
                max_workers = _get_crop_parallel_workers(action_params, default=4) if calc_all else 1
                crop_gpu_scheduler = _build_crop_gpu_scheduler(
                    action_params,
                    use_gpu=bool(crop_use_gpu),
                )
                max_workers = _get_effective_crop_parallel_workers(
                    max_workers,
                    crop_use_gpu=bool(crop_use_gpu),
                    crop_gpu_scheduler=crop_gpu_scheduler,
                )

                dataset_df = get_state("dataset_paths")
                if dataset_df is None:
                    # Create rows for each scene with scene names
                    rows = []
                    for s in range(num_scenes):
                        scene_name = scene_names_list[s] if s < len(scene_names_list) else f"Scene {s}"
                        scene_label = _scene_display_label(
                            scene_name,
                            estimated_well_ids[s] if s < len(estimated_well_ids) else None,
                        )
                        rows.append(
                            {
                                "path": file_path,
                                "scene_index": s,
                                "valid": True,
                                "selected": True,
                                "scenes": scene_label,  # Scene label shown in UI / file-list CSV
                                "tp_start": tp_start_val,
                                "tp_end": tp_end_val,
                                "channels": current_channels,
                            }
                        )
                    dataset_df = pd.DataFrame(rows)

                # Ensure crop columns exist
                for col in ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]:
                    if col not in dataset_df.columns:
                        dataset_df[col] = None

                # Ensure scene column exists
                if "scene_index" not in dataset_df.columns:
                    dataset_df["scene_index"] = 0
                # Ensure scenes column has scene names (not just index)
                if "scenes" not in dataset_df.columns or dataset_df["scenes"].isna().all():
                    dataset_df["scenes"] = dataset_df["scene_index"].apply(
                        lambda x: _scene_display_label(
                            scene_names_list[int(x)] if int(x) < len(scene_names_list) else f"Scene {int(x)}",
                            estimated_well_ids[int(x)] if int(x) < len(estimated_well_ids) else None,
                        )
                    )

                progress_bar = st.progress(0)
                results_msgs = []
                crop_coords = None  # Initialize before loop
                crop_coords_scene_idx = None
                br_channel_map = None
                if apply_br:
                    br_path_val = get_state("br_path_input", "")
                    if br_path_val:
                        try:
                            br_channel_map = _get_cached_br_channel_map(br_path_val, _br_cache_dir())
                        except Exception as e:
                            st.warning(f"BR subtraction failed: {e}")
                    else:
                        st.warning("BR subtraction enabled but no BR path set.")

                scenes_pending = []
                completed_count = 0
                for scene_idx in scenes_to_process:
                    scene_name = (
                        scene_names_list[scene_idx] if scene_idx < len(scene_names_list) else f"Scene {scene_idx}"
                    )
                    scenes_pending.append((scene_idx, scene_name))

                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_to_scene = {
                        executor.submit(
                            _calculate_crop_for_file,
                            file_path,
                            crop_tp,
                            crop_ch,
                            crop_percentage,
                            crop_xy_only,
                            remove_zero_padding,
                            action_params,
                            scene_idx,
                            br_channel_map,
                            meta_channels,
                            z_detect_channels,
                            False,
                            crop_gpu_scheduler,
                        ): (scene_idx, scene_name)
                        for scene_idx, scene_name in scenes_pending
                    }

                    for future in as_completed(future_to_scene):
                        scene_idx, scene_name = future_to_scene[future]
                        completed_count += 1
                        progress_bar.progress(completed_count / len(scenes_to_process))
                        _, _, scene_crop_coords, error = future.result()
                        if error or scene_crop_coords is None:
                            results_msgs.append(f"{scene_name}: {error or 'Failed to calculate crop'}")
                            continue

                        crop_coords = scene_crop_coords
                        crop_coords_scene_idx = scene_idx
                        z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
                        z_dim, y_dim, x_dim = z_max - z_min, y_max - y_min, x_max - x_min
                        results_msgs.append(f"{scene_name}: Z[{z_min}:{z_max}) Y[{y_min}:{y_max}) X[{x_min}:{x_max})")
                        print(
                            f"[CROP] {scene_name}: ROI Z[{z_min}:{z_max}] Y[{y_min}:{y_max}] X[{x_min}:{x_max}] -> Size: {z_dim}x{y_dim}x{x_dim}"
                        )

                        mask = (dataset_df["path"] == file_path) & (
                            dataset_df["scene_index"].astype("Int64") == int(scene_idx)
                        )
                        if not mask.any():
                            scene_label = _scene_display_label(
                                scene_name,
                                estimated_well_ids[scene_idx] if scene_idx < len(estimated_well_ids) else None,
                            )
                            new_row = {
                                "path": file_path,
                                "scene_index": scene_idx,
                                "valid": True,
                                "selected": True,
                                "scenes": scene_label,
                                "tp_start": tp_start_val,
                                "tp_end": tp_end_val,
                                "channels": current_channels,
                                "crop_z_min": z_min,
                                "crop_z_max": z_max,
                                "crop_y_min": y_min,
                                "crop_y_max": y_max,
                                "crop_x_min": x_min,
                                "crop_x_max": x_max,
                            }
                            dataset_df = pd.concat([dataset_df, pd.DataFrame([new_row])], ignore_index=True)
                        else:
                            dataset_df.loc[mask, "crop_z_min"] = z_min
                            dataset_df.loc[mask, "crop_z_max"] = z_max
                            dataset_df.loc[mask, "crop_y_min"] = y_min
                            dataset_df.loc[mask, "crop_y_max"] = y_max
                            dataset_df.loc[mask, "crop_x_min"] = x_min
                            dataset_df.loc[mask, "crop_x_max"] = x_max

                set_state("dataset_paths", dataset_df)
                # Bump table version so data_editor refreshes with new crop data
                set_state("file_table_version", get_state("file_table_version", 0) + 1)
                if crop_coords is not None:
                    # Store last calculated crop coords and which scene it's for
                    last_scene = crop_coords_scene_idx if crop_coords_scene_idx is not None else crop_scene
                    set_state("crop_coords", crop_coords)
                    set_state("crop_coords_scene", last_scene)
                    set_state("crop_coords_calculated", True)

                    # Auto-generate histogram so it displays immediately after crop calc
                    _generate_crop_histogram_data(
                        file_path=file_path,
                        crop_tp=crop_tp,
                        nuclei_ch=_hist_nuclei_ch,
                        scene_idx=last_scene,
                        channel_names=channel_names_list,
                        apply_br=apply_br,
                        meta_channels=meta_channels,
                        state_key="crop_histogram_data",
                        log_prefix="HISTOGRAM-AUTO",
                        params=action_params,
                        num_real_channels=num_channels,
                        cell_ch=_hist_cell_ch,
                    )

                # Update processing_parameters.csv with settings only
                update_params_in_csv(
                    get_cached_params_csv_path(),
                    {
                        "crop_remove_zero_padding": str(remove_zero_padding).lower(),
                        "crop_roi_channel": str(roi_channel),
                        "crop_use_gpu": str(crop_use_gpu).lower(),
                    },
                )

                # Auto-save to CSV in paths_csv folder
                csv_path = get_state("csv_filepath")
                if not csv_path:
                    project_root = Path(get_state("project_root", "project"))
                    paths_csv_dir = project_root / "paths_csv"
                    paths_csv_dir.mkdir(parents=True, exist_ok=True)
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    csv_path = str(paths_csv_dir / f"file_list_{timestamp}.csv")
                    set_state("csv_filepath", csv_path)
                dataset_df.to_csv(csv_path, index=False)
                # Keep the persistent file_list_csv pointer in sync so detected
                # crop dims survive a reload, not just an explicit Save CSV.
                # Best-effort: the crop CSV is already written, so a sync failure
                # must not be reported as a crop failure by the outer handler.
                from ..params import ensure_project_dir_synced

                try:
                    ensure_project_dir_synced(Path(get_state("project_root", "project")), file_list_csv=csv_path)
                except Exception as sync_err:  # noqa: BLE001 — pointer sync is non-critical
                    st.warning(f"Could not update project file-list pointer: {sync_err}")

                for msg in results_msgs:
                    st.success(msg)
                st.info(f"Saved crop coords to {Path(csv_path).name}")

                # Free Z-stack cache to reduce memory (crop no longer needs them)
                get_cached_zstack_for_crop.clear()
            except Exception as e:
                st.error(f"Failed: {e}")

    # Display stored crop coordinates (from session or from CSV) per scene
    dataset_df = get_state("dataset_paths")
    if dataset_df is not None and "crop_z_min" in dataset_df.columns:
        file_rows = dataset_df[dataset_df["path"] == file_path]
        has_scene_col = "scene_index" in dataset_df.columns
        has_scenes_col = "scenes" in dataset_df.columns
        coords_msgs = []
        for _, row in file_rows.iterrows():
            if pd.notna(row.get("crop_z_min")):
                # Use scenes column if available, otherwise fall back to scene index
                if has_scenes_col and pd.notna(row.get("scenes")):
                    scene_label = str(row["scenes"])
                elif has_scene_col and pd.notna(row.get("scene_index")):
                    scene_label = f"Scene {int(row['scene_index'])}"
                else:
                    scene_label = "Scene 0"
                z_min, z_max = int(row["crop_z_min"]), int(row["crop_z_max"])
                y_min, y_max = int(row["crop_y_min"]), int(row["crop_y_max"])
                x_min, x_max = int(row["crop_x_min"]), int(row["crop_x_max"])
                coords_msgs.append(f"{scene_label}: Z[{z_min}:{z_max}) Y[{y_min}:{y_max}) X[{x_min}:{x_max})")
        if coords_msgs:
            st.info("Stored crop coordinates (stop-exclusive):\n" + "\n".join(coords_msgs))


def render_crop_settings_csv(file_path: str, params: dict, meta: dict, selected_scene: int = 0):
    """Render crop settings UI for CSV mode (with unique keys)."""
    st.markdown("---")
    section("3D Bounding Box Cropping")

    sm.checkbox("Enable 3D Bounding Box Cropping", "csv_crop_enabled_cb", default=False, param_name="crop_enabled")
    crop_enabled = sm.get("csv_crop_enabled_cb")

    if not crop_enabled:
        return

    # Label-free prediction for crop ROI detection
    sm.checkbox(
        "Use Label-Free Prediction for Crop ROI",
        "csv_crop_use_label_free",
        default=False,
        param_name="crop_use_label_free",
        help=(
            "Run label-free prediction on the selected timepoint to generate "
            "synthetic fluorescence for 3D bounding box detection. "
            "Required when no fluorescent channels are available."
        ),
    )
    crop_use_lf = sm.get("csv_crop_use_label_free")
    if crop_use_lf != get_param(params, "crop_use_label_free", False):
        # Auto-set dependent params when toggling LF crop
        if crop_use_lf:
            # Set ROI to LF nuclei virtual channel (prediction will run on BF internally)
            # and disable BR subtraction (not needed for predicted fluorescence)
            _lf_nuclei, _lf_cell = label_free_channel_indices(int(get_param(params, "channel_count", 1)))
            set_param("lf_nuclei_channel_index", str(_lf_nuclei), save=True)
            set_param("lf_cell_channel_index", str(_lf_cell), save=True)
            set_param("crop_roi_channel", str(_lf_nuclei))
            set_param("crop_z_detect_channels", str(_lf_nuclei))
            set_param("crop_apply_br", "false")
        else:
            _nuc_ch = int(get_param(params, "nuclei_channel_index", 0))
            set_param("crop_roi_channel", str(_nuc_ch))
            set_param("crop_z_detect_channels", str(_nuc_ch))
            set_param("crop_apply_br", "true")
        set_state("crop_histogram_data", None)
        set_state("csv_crop_histogram_data", None)
        st.session_state["_params_widget_reload_required"] = True
        st.rerun()

    # Ensure LF channel indices are set when LF crop is enabled
    # (they may have been cleared by clear_dataset_state on dataset switch)
    if crop_use_lf:
        _lf_nuclei, _lf_cell = label_free_channel_indices(int(get_param(params, "channel_count", 1)))
        if get_param(params, "lf_nuclei_channel_index", None) is None:
            set_param("lf_nuclei_channel_index", str(_lf_nuclei), save=True)
            set_param("lf_cell_channel_index", str(_lf_cell), save=True)
        if get_param(params, "crop_roi_channel", None) is None:
            set_param("crop_roi_channel", str(_lf_nuclei))

    col1, col2 = st.columns(2)
    with col1:
        sm.slider(
            "Crop %",
            "csv_crop_pct",
            default=115,
            min_value=5,
            max_value=200,
            step=1,
            param_name="crop_percentage",
            help="<100% = shrink ROI, 100% = exact ROI, >100% = pad ROI (XY only)",
        )
        crop_percentage = sm.get("csv_crop_pct")

        sm.checkbox(
            "XY-only (keep full Z)",
            "csv_crop_xy_only_cb",
            default=False,
            param_name="crop_xy_only",
            help="Crop XY to percentage, keep all Z planes within ROI",
        )
        crop_xy_only = sm.get("csv_crop_xy_only_cb")

        # Use GPU for ROI detection
        sm.checkbox(
            "Use GPU for ROI",
            "csv_crop_use_gpu_cb",
            default=True,
            param_name="crop_use_gpu",
            help="Use GPU-accelerated ROI detection (faster, requires CuPy)",
        )
        crop_use_gpu = sm.get("csv_crop_use_gpu_cb")

        # Min component size filter (filters out small debris)
        # Uses RELATIVE threshold: % of largest component size
        current_min_comp_saved = float(get_param(params, "crop_min_component_pct", 30.0))
        min_comp_widget_key = "load_data_csv_crop_min_component_pct_slider"
        _seed_persisted_widget_value(min_comp_widget_key, current_min_comp_saved)
        st.slider(
            "Min Component Size (% of largest)",
            min_value=0.1,
            max_value=50.0,
            step=0.5,
            key=min_comp_widget_key,
            help="Keep components larger than this % of the largest component. "
            "E.g., 10% keeps components ≥10% the size of the largest. "
            "Lower values keep more small pieces, higher values keep only the main colony.",
            on_change=_persist_load_data_crop_min_component_pct,
            args=(min_comp_widget_key,),
        )

    with col2:
        # Remove zero-padded borders option
        sm.checkbox(
            "Remove Zero-Padded Borders",
            "csv_crop_remove_zero_padding_cb",
            default=False,
            param_name="crop_remove_zero_padding",
            help="Remove zero-padded voxels before calculating crop region. Improves ROI detection.",
        )
        remove_zero_padding = sm.get("csv_crop_remove_zero_padding_cb")

        # Apply BR subtraction before ROI detection
        sm.checkbox(
            "Apply BR Subtraction",
            "csv_crop_apply_br_cb",
            default=True,
            param_name="crop_apply_br",
            help="Subtract black reference image before ROI detection. Removes camera offset and fixed pattern noise for more accurate Z boundaries.",
        )
        apply_br = sm.get("csv_crop_apply_br_cb")

        # Use specific timepoint option
        sm.checkbox(
            "Use Specific Timepoint",
            "csv_crop_use_specific_tp_cb",
            default=False,
            param_name="crop_use_specific_timepoint",
            help="Use a specific timepoint (e.g., end of timelapse when colony is largest)",
        )
        use_specific_tp = sm.get("csv_crop_use_specific_tp_cb")

    # Timepoint selector (shown when specific timepoint enabled)
    if use_specific_tp:
        crop_tp_max = max(1, meta.get("num_timepoints", 1))
        crop_tp_default = min(int(get_param(params, "crop_timepoint", 0)) + 1, crop_tp_max)
        # widget_sync may have hydrated this key from the CSV; preserve a
        # valid in-range value, then DELETE the key before creating the
        # widget. Passing value= while st.session_state[key] is also set
        # triggers Streamlit's "default value but also had its value set
        # via the Session State API" warning (matches the pattern used
        # for csv_crop_roi_channel_sel below).
        existing = st.session_state.pop("csv_crop_tp", None)
        if isinstance(existing, int) and 1 <= existing <= crop_tp_max:
            crop_tp_initial = existing
        else:
            crop_tp_initial = crop_tp_default
        crop_tp_display = st.number_input(
            "Crop Timepoint",
            min_value=1,
            max_value=crop_tp_max,
            value=crop_tp_initial,
            key="csv_crop_tp",
        )
        crop_tp = crop_tp_display - 1  # 0-based for internal use
        if crop_tp != get_param(params, "crop_timepoint", 0):
            set_param("crop_timepoint", crop_tp)
    else:
        crop_tp = 0

    # Channel selector for ROI detection
    num_channels = meta.get("num_channels", 1)
    meta_channels = meta.get("channels", [])
    channel_options = list(range(num_channels))
    channel_names = []
    for i in range(num_channels):
        # Get channel name from metadata first, then params, then default
        if i < len(meta_channels) and meta_channels[i]:
            ch_name = meta_channels[i]
        else:
            ch_name = get_param(params, f"ch{i}_name", f"Channel {i}")
        channel_names.append(f"{i}: {ch_name}")

    # Add label-free virtual channels when LF crop is enabled
    lf_nuclei_ch = get_param(params, "lf_nuclei_channel_index", None)
    lf_cell_ch = get_param(params, "lf_cell_channel_index", None)
    if crop_use_lf or lf_nuclei_ch is not None or lf_cell_ch is not None:
        _bf_idx = int(get_param(params, "bf_channel_index", 0))
        _bf_name = get_param(params, f"ch{_bf_idx}_name", "BF")
        if lf_nuclei_ch is not None:
            lf_nuc_idx = int(lf_nuclei_ch)
            channel_options.append(lf_nuc_idx)
            while len(channel_names) <= lf_nuc_idx:
                channel_names.append(f"{len(channel_names)}: Channel {len(channel_names)}")
            channel_names[lf_nuc_idx] = f"{lf_nuc_idx}: {_bf_name}_nuclei (label-free)"
        if lf_cell_ch is not None:
            lf_cell_idx = int(lf_cell_ch)
            channel_options.append(lf_cell_idx)
            while len(channel_names) <= lf_cell_idx:
                channel_names.append(f"{len(channel_names)}: Channel {len(channel_names)}")
            channel_names[lf_cell_idx] = f"{lf_cell_idx}: {_bf_name}_cell (label-free)"

    current_roi_ch = int(get_param(params, "crop_roi_channel", get_state("nuclei_ch_idx", 0)))
    if current_roi_ch not in channel_options:
        current_roi_ch = channel_options[0] if channel_options else 0

    # Resolve effective ROI selection: prefer widget session_state, then CSV.
    # A single-choice control must be a selectbox, not a
    # ``multiselect(max_selections=1)``: the multiselect can hold an empty
    # list whose state does not survive a Streamlit rerun, so the ROI channel
    # silently snaps back to the default.
    _roi_default = current_roi_ch
    if "csv_crop_roi_channel_sel" in st.session_state:
        _ss_val = st.session_state["csv_crop_roi_channel_sel"]
        if isinstance(_ss_val, list):
            # Migrate any stale multiselect state (list) to a scalar choice.
            _valid = [v for v in _ss_val if v in channel_options]
            if _valid:
                _roi_default = _valid[0]
        elif _ss_val in channel_options:
            _roi_default = _ss_val
        try:
            del st.session_state["csv_crop_roi_channel_sel"]
        except KeyError:
            pass

    # When LF crop is enabled, always use the LF channel from params
    if crop_use_lf:
        _param_roi = int(get_param(params, "crop_roi_channel", 0))
        if _param_roi >= num_channels:
            _roi_default = _param_roi

    _roi_index = channel_options.index(_roi_default) if _roi_default in channel_options else 0

    def _on_csv_roi_channel_change():
        _ch = coerce_channel_index(st.session_state.get("csv_crop_roi_channel_sel"), current_roi_ch)
        if _ch != int(get_param(get_params(), "crop_roi_channel", 0)):
            set_param("crop_roi_channel", str(_ch))
            set_state("csv_crop_histogram_data", None)

    roi_channel_sel = st.selectbox(
        "ROI Detection Channel",
        options=channel_options,
        index=_roi_index,
        format_func=lambda x: channel_names[x] if x < len(channel_names) else f"Channel {x}",
        key="csv_crop_roi_channel_sel",
        on_change=_on_csv_roi_channel_change,
        help="Channel to use for XY bounding box detection (fluorescent or label-free channels)",
    )
    roi_channel = roi_channel_sel if roi_channel_sel is not None else current_roi_ch

    # Z Detection Channels — combine multiple channels for Z-extent detection
    # Load saved selection from CSV
    csv_saved_z_chs_str = get_param(params, "crop_z_detect_channels", "")
    if csv_saved_z_chs_str:
        try:
            csv_saved_z_chs = [int(c.strip()) for c in str(csv_saved_z_chs_str).split(",") if c.strip()]
            csv_saved_z_chs = [c for c in csv_saved_z_chs if c in channel_options]
        except (ValueError, TypeError):
            csv_saved_z_chs = []
    else:
        csv_saved_z_chs = []
    # An empty selection is allowed ("clear all"): the crop runner falls back to
    # the ROI channel at execution time, so we no longer force-seed a default.

    # Resolve effective Z selection: prefer widget session_state, then CSV
    _z_sel = csv_saved_z_chs
    if "csv_crop_z_channels" in st.session_state:
        _ss_val = st.session_state["csv_crop_z_channels"]
        if isinstance(_ss_val, list):
            _valid = [v for v in _ss_val if v in channel_options]
            if _valid:
                _z_sel = _valid
        try:
            del st.session_state["csv_crop_z_channels"]
        except KeyError:
            pass

    def _on_csv_z_channels_change():
        # Allow an empty selection to persist ("clear all"); the crop runner
        # applies the ROI channel fallback at execution time.
        _raw = st.session_state.get("csv_crop_z_channels") or []
        _sel = sorted({c for c in (coerce_channel_index(v, -1) for v in _raw) if c >= 0})
        _new_str = ",".join(str(c) for c in _sel)
        st.session_state["crop_z_detect_channels"] = _new_str
        _saved = str(get_param(get_params(), "crop_z_detect_channels", ""))
        if _new_str != _saved:
            set_param("crop_z_detect_channels", _new_str)

    z_detect_channels = st.multiselect(
        "Z Detection Channels",
        options=channel_options,
        default=_z_sel,
        format_func=lambda x: channel_names[x] if x < len(channel_names) else f"Channel {x}",
        key="csv_crop_z_channels",
        on_change=_on_csv_z_channels_change,
        help="Channels to combine for Z-extent detection. Use multiple channels if signal decays differently across Z (e.g., 488 + 640/H2B). Leave empty to use the ROI detection channel.",
    )
    # Honor an empty selection ("clear all"); the crop runner falls back to the
    # ROI channel at execution time.
    z_detect_channels = sorted(dict.fromkeys(z_detect_channels))
    # Keep string mirror in sync for collectors
    csv_new_z_str = ",".join(str(c) for c in z_detect_channels)
    st.session_state["crop_z_detect_channels"] = csv_new_z_str

    # =========================================================================
    # Threshold Settings Section
    # =========================================================================
    st.markdown("---")
    st.markdown("**Threshold Settings**")

    # Threshold mode: auto, percentile, or manual
    threshold_modes = ["Auto (robust)", "Otsu", "Percentile", "Manual Intensity"]
    sm.radio(
        "Threshold Mode",
        "csv_crop_threshold_mode_radio",
        options=threshold_modes,
        default="Auto (robust)",
        horizontal=True,
        param_name="crop_threshold_mode",
        help="Auto: scores gap/otsu/background/percentile candidates. Otsu: use Otsu threshold directly. Percentile: use Nth percentile. Manual: fixed intensity value.",
    )
    threshold_mode = sm.get("csv_crop_threshold_mode_radio")

    # Show channel statistics from metadata if available
    channel_stats = meta.get("channel_stats", [])
    if channel_stats and roi_channel < len(channel_stats):
        stats = channel_stats[roi_channel]
        mode_val = stats.get("mode", 0)
        p99 = stats.get("p99", 0)
        p999 = stats.get("p99.9", 0)
        _ch_label = (
            channel_names[roi_channel]
            if isinstance(channel_names, list) and roi_channel < len(channel_names)
            else channel_names.get(roi_channel, f"Channel {roi_channel}")
            if isinstance(channel_names, dict)
            else f"Channel {roi_channel}"
        )
        st.info(f"**{_ch_label}** - Mode (offset): {mode_val:.0f}, P99: {p99:.0f}, P99.9: {p999:.0f}")

    # Percentile input
    if threshold_mode == "Otsu":
        hist_data = get_state("csv_crop_histogram_data")
        _nuc_hist = hist_data.get("nuclei") if hist_data else None
        otsu_display = _nuc_hist.get("otsu_threshold") if _nuc_hist else None
        if otsu_display is not None:
            st.metric("Otsu Threshold", f"{float(otsu_display):.0f}")
        else:
            st.caption("Generate histogram to preview the Otsu threshold for the selected ROI channel.")

    elif threshold_mode == "Percentile":
        col_pct1, col_pct2 = st.columns([2, 1])
        with col_pct1:
            sm.slider(
                "Percentile",
                "csv_crop_threshold_percentile_slider",
                default=97.0,
                min_value=50.0,
                max_value=99.9,
                step=0.5,
                param_name="crop_threshold_percentile",
                help="Pixels above this percentile are considered foreground",
            )
            threshold_percentile = sm.get("csv_crop_threshold_percentile_slider")
        with col_pct2:
            # Show estimated threshold from histogram data if available, else from metadata
            hist_data = get_state("csv_crop_histogram_data")
            _nuc_hist = hist_data.get("nuclei") if hist_data else None
            if _nuc_hist and "percentiles" in _nuc_hist:
                pcts = _nuc_hist["percentiles"]
                if threshold_percentile >= 99.0:
                    p99 = pcts.get("p99", 0)
                    p999 = pcts.get("p99.9", 0)
                    est_thr = p99 + (p999 - p99) * (threshold_percentile - 99.0) / 0.9
                elif threshold_percentile >= 95.0:
                    p95 = pcts.get("p95", 0)
                    p99 = pcts.get("p99", 0)
                    est_thr = p95 + (p99 - p95) * (threshold_percentile - 95.0) / 4.0
                elif threshold_percentile >= 90.0:
                    p90 = pcts.get("p90", 0)
                    p95 = pcts.get("p95", 0)
                    est_thr = p90 + (p95 - p90) * (threshold_percentile - 90.0) / 5.0
                else:
                    p50 = pcts.get("p50", 0)
                    p90 = pcts.get("p90", 0)
                    est_thr = p50 + (p90 - p50) * (threshold_percentile - 50.0) / 40.0
                st.metric("Est. Threshold", f"{est_thr:.0f}")
            elif channel_stats and roi_channel < len(channel_stats):
                stats = channel_stats[roi_channel]
                p99 = stats.get("p99", 0)
                p999 = stats.get("p99.9", 0)
                if threshold_percentile >= 99.0:
                    est_thr = p99 + (p999 - p99) * (threshold_percentile - 99.0) / 0.9
                else:
                    est_thr = stats.get("mode", 0) + (p99 - stats.get("mode", 0)) * (threshold_percentile - 50) / 49
                st.metric(
                    "Est. Threshold", f"{est_thr:.0f}", help="From metadata (generate histogram for accurate value)"
                )

    # Manual intensity input
    elif threshold_mode == "Manual Intensity":
        col_man1, col_man2 = st.columns([2, 1])
        with col_man1:
            sm.number_input(
                "Threshold Intensity",
                "csv_crop_threshold_manual_input",
                default=150.0,
                min_value=0.0,
                max_value=65535.0,
                step=10.0,
                param_name="crop_threshold_manual",
                help="Pixels above this intensity are considered foreground",
            )
        with col_man2:
            if channel_stats and roi_channel < len(channel_stats):
                stats = channel_stats[roi_channel]
                mode_val = stats.get("mode", 100)
                st.caption(f"Suggested: {mode_val + 30:.0f} to {mode_val + 100:.0f}")

    # Scene selector for multi-scene files (CSV mode)
    num_scenes = meta.get("num_scenes", 1)
    if num_scenes > 1:
        scene_names_list = meta.get("scene_names", [f"Scene {i}" for i in range(num_scenes)])
        csv_crop_scene = st.selectbox(
            "Scene to Crop",
            options=list(range(num_scenes)),
            format_func=lambda x: scene_names_list[x] if x < len(scene_names_list) else f"Scene {x}",
            index=min(selected_scene, num_scenes - 1),
            key="csv_crop_scene_select",
            help="Select which scene to calculate crop for and generate histogram",
        )
    else:
        csv_crop_scene = selected_scene

    # Save outputs checkbox
    sm.checkbox(
        "Save ROI visualization & histogram stats",
        "csv_crop_save_outputs",
        default=False,
        param_name="crop_save_outputs",
        help="Save bounding box overlay to LoadData/3DBoundingBox/ and histogram stats to LoadData/3DBoundingBoxStats/",
    )
    save_crop_outputs = sm.get("csv_crop_save_outputs")

    # Histogram button and display
    st.markdown("---")
    hist_col1, hist_col2 = st.columns([1, 3])
    with hist_col1:
        show_histogram = st.button(
            "Show Histogram",
            key="csv_show_crop_histogram",
            help="Generate intensity histogram for the selected channel",
        ) or pressed_by_assistant("csv_show_crop_histogram")

    _csv_hist_nuclei_ch, _csv_hist_cell_ch = _resolve_crop_histogram_channels(roi_channel, params, bool(crop_use_lf))

    # Auto-regenerate when scene changes so ROI image stays in sync
    csv_hist_data = get_state("csv_crop_histogram_data")
    csv_scene_changed = csv_hist_data is not None and csv_hist_data.get("scene_idx") != csv_crop_scene
    if show_histogram or csv_scene_changed or csv_hist_data is not None:
        if show_histogram or csv_scene_changed:
            _generate_crop_histogram_data(
                file_path=file_path,
                crop_tp=crop_tp,
                nuclei_ch=_csv_hist_nuclei_ch,
                scene_idx=csv_crop_scene,
                channel_names=channel_names,
                apply_br=apply_br,
                meta_channels=meta_channels,
                state_key="csv_crop_histogram_data",
                log_prefix="HISTOGRAM-CSV",
                params=params,
                num_real_channels=num_channels,
                cell_ch=_csv_hist_cell_ch,
            )
        _csv_file_stem = Path(file_path).stem if file_path else "unknown"
        _csv_save_name = f"{_csv_file_stem}_S{csv_crop_scene}_C{roi_channel}_T{crop_tp + 1}"
        _csv_proj_root = Path(get_state("project_root", "project"))
        _display_crop_histogram(
            state_key="csv_crop_histogram_data",
            channel_names=channel_names,
            save_outputs=save_crop_outputs,
            save_base_name=_csv_save_name,
            project_root=_csv_proj_root,
        )

    st.markdown("---")

    # Buttons row: Test on this file, Apply to all files
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        test_crop_clicked = st.button("Crop (This File)", key="csv_calc_crop_btn") or pressed_by_assistant(
            "csv_calc_crop_btn"
        )
    with btn_col2:
        apply_all_clicked = st.button(
            "Apply to All Files", key="csv_crop_all_btn", type="primary"
        ) or pressed_by_assistant("csv_crop_all_btn")

    if apply_all_clicked:
        action_params = _sync_load_data_widget_params(save=True)
        calculate_crop_for_all_files(action_params)
        st.rerun()

    if test_crop_clicked:
        with st.spinner("Calculating..."):
            try:
                from bfs2.preprocessing.crop import calculate_test_crop_coords, remove_zero_padded_borders

                action_params = _sync_load_data_widget_params(save=True)
                crop_ch = int(get_param(action_params, "crop_roi_channel", roi_channel))
                crop_percentage = int(get_param(action_params, "crop_percentage", crop_percentage))
                crop_xy_only = str(get_param(action_params, "crop_xy_only", crop_xy_only)).lower() == "true"
                remove_zero_padding = (
                    str(get_param(action_params, "crop_remove_zero_padding", remove_zero_padding)).lower() == "true"
                )
                apply_br = str(get_param(action_params, "crop_apply_br", apply_br)).lower() in ("true", "1", "yes")
                crop_use_lf = str(get_param(action_params, "crop_use_label_free", crop_use_lf)).lower() == "true"
                use_specific_tp = (
                    str(get_param(action_params, "crop_use_specific_timepoint", use_specific_tp)).lower() == "true"
                )
                crop_tp = int(get_param(action_params, "crop_timepoint", crop_tp)) if use_specific_tp else 0
                z_detect_channels_str = str(get_param(action_params, "crop_z_detect_channels", "") or "").strip()
                if z_detect_channels_str:
                    z_detect_channels = [int(c.strip()) for c in z_detect_channels_str.split(",") if c.strip()]
                else:
                    z_detect_channels = [crop_ch]

                # Load volume — use LF prediction for virtual channels
                _is_lf_ch = crop_ch >= num_channels
                if _is_lf_ch and crop_use_lf:
                    vol = _get_lf_zstack_for_crop(file_path, crop_tp, crop_ch, csv_crop_scene, action_params)
                else:
                    vol = get_cached_zstack_for_crop(file_path, crop_tp, crop_ch, csv_crop_scene)
                if vol is not None:
                    # Read additional channels for Z-extent detection
                    z_extra_vols = []
                    for z_ch in z_detect_channels:
                        if z_ch != crop_ch:
                            _is_z_lf = z_ch >= num_channels
                            if _is_z_lf and crop_use_lf:
                                z_vol = _get_lf_zstack_for_crop(file_path, crop_tp, z_ch, csv_crop_scene, action_params)
                            else:
                                z_vol = get_cached_zstack_for_crop(file_path, crop_tp, z_ch, csv_crop_scene)
                            if z_vol is not None:
                                z_extra_vols.append(z_vol)

                    # Remove zero-padded borders if enabled
                    zero_padding_offset = (0, 0, 0)
                    if remove_zero_padding:
                        vol, zero_padding_offset, _ = remove_zero_padded_borders(vol)
                        st.info(f"Removed zero-padding with offset: {zero_padding_offset}")
                        # Apply same border removal to extra Z volumes
                        trimmed = []
                        for zv in z_extra_vols:
                            zv_trimmed, _, _ = remove_zero_padded_borders(zv)
                            trimmed.append(zv_trimmed)
                        z_extra_vols = trimmed

                    # Apply per-channel BR subtraction if enabled
                    if apply_br:
                        br_path_val = get_state("br_path_input", "")
                        if br_path_val:
                            try:
                                from bfs2.preprocessing.black_reference import (
                                    subtract_black_reference_inplace,
                                )

                                br_map = _get_cached_br_channel_map(br_path_val, _br_cache_dir())
                                vol_shape = (vol.shape[1], vol.shape[2])

                                # Primary channel — matched by channel name
                                br_img = _get_br_for_channel(br_map, crop_ch, meta_channels, vol_shape)
                                if br_img is not None:
                                    vol = subtract_black_reference_inplace(vol, br_img)
                                    print(f"[CROP] BR subtracted for primary ch {crop_ch}")

                                # Extra Z-detection channels — each gets its own matched BR
                                extra_ch_indices = [zc for zc in z_detect_channels if zc != crop_ch]
                                for idx, zv in enumerate(z_extra_vols):
                                    z_ch_idx = extra_ch_indices[idx] if idx < len(extra_ch_indices) else crop_ch
                                    br_z = _get_br_for_channel(br_map, z_ch_idx, meta_channels, vol_shape)
                                    if br_z is not None:
                                        z_extra_vols[idx] = subtract_black_reference_inplace(zv, br_z)
                                        print(f"[CROP] BR subtracted for extra Z ch {z_ch_idx}")

                                print(
                                    f"[CROP] Per-channel BR from {Path(br_path_val).name} "
                                    f"(channels: {list(br_map.keys())})"
                                )
                            except Exception as e:
                                st.warning(f"BR subtraction failed: {e}")
                        else:
                            st.warning("BR subtraction enabled but no BR path set.")

                    crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
                        vol,
                        crop_percentage=crop_percentage,
                        crop_xy_only=crop_xy_only,
                        params=action_params,
                        z_extra_volumes=z_extra_vols or None,
                    )

                    # Adjust coords if zero-padding was removed
                    if remove_zero_padding:
                        crop_coords = (
                            crop_coords[0] + zero_padding_offset[0],
                            crop_coords[1] + zero_padding_offset[0],
                            crop_coords[2] + zero_padding_offset[1],
                            crop_coords[3] + zero_padding_offset[1],
                            crop_coords[4] + zero_padding_offset[2],
                            crop_coords[5] + zero_padding_offset[2],
                        )

                    set_state("crop_coords", crop_coords)
                    set_state("crop_coords_scene", csv_crop_scene)
                    set_state("crop_coords_calculated", True)
                    z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
                    st.success(f"Z[{z_min}:{z_max}] Y[{y_min}:{y_max}] X[{x_min}:{x_max}]")

                    # Auto-generate histogram so it displays immediately
                    _generate_crop_histogram_data(
                        file_path=file_path,
                        crop_tp=crop_tp,
                        nuclei_ch=_csv_hist_nuclei_ch,
                        scene_idx=csv_crop_scene,
                        channel_names=channel_names,
                        apply_br=apply_br,
                        meta_channels=meta_channels,
                        state_key="csv_crop_histogram_data",
                        log_prefix="HISTOGRAM-AUTO-CSV",
                        params=action_params,
                        num_real_channels=num_channels,
                        cell_ch=_csv_hist_cell_ch,
                    )

                    # Update processing_parameters.csv with settings only (not per-file coords)
                    update_params_in_csv(
                        get_cached_params_csv_path(),
                        {
                            "crop_remove_zero_padding": str(remove_zero_padding).lower(),
                            "crop_roi_channel": str(roi_channel),
                            "crop_use_gpu": str(crop_use_gpu).lower(),
                        },
                    )

                    # Update dataset_paths dataframe with crop dimensions (per-file, CSV mode)
                    dataset_df = get_state("dataset_paths")
                    if dataset_df is not None:
                        for col in ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]:
                            if col not in dataset_df.columns:
                                dataset_df[col] = None
                        scene_mask = (dataset_df["path"] == file_path) & (
                            dataset_df["scene_index"].astype("Int64") == csv_crop_scene
                        )
                        if not scene_mask.any():
                            # Fallback: match by path only if scene column missing or no match
                            scene_mask = dataset_df["path"] == file_path
                        dataset_df.loc[scene_mask, "crop_z_min"] = z_min
                        dataset_df.loc[scene_mask, "crop_z_max"] = z_max
                        dataset_df.loc[scene_mask, "crop_y_min"] = y_min
                        dataset_df.loc[scene_mask, "crop_y_max"] = y_max
                        dataset_df.loc[scene_mask, "crop_x_min"] = x_min
                        dataset_df.loc[scene_mask, "crop_x_max"] = x_max
                        set_state("dataset_paths", dataset_df)
                        # Bump table version so data_editor refreshes with new crop data
                        set_state("file_table_version", get_state("file_table_version", 0) + 1)

                        # Auto-save to CSV in paths_csv folder
                        csv_path = get_state("csv_filepath")
                        if csv_path:
                            dataset_df.to_csv(csv_path, index=False)
                            # Best-effort pointer sync: the crop CSV is already
                            # written, so a sync failure must not be reported as a
                            # crop failure by the outer handler.
                            from ..params import ensure_project_dir_synced

                            try:
                                ensure_project_dir_synced(
                                    Path(get_state("project_root", "project")),
                                    file_list_csv=csv_path,
                                )
                            except Exception as sync_err:  # noqa: BLE001 — pointer sync is non-critical
                                st.warning(f"Could not update project file-list pointer: {sync_err}")
                            st.info(f"Saved crop coords to {Path(csv_path).name}")
                        st.rerun()
                else:
                    st.error("Could not load volume for crop calculation")
            except Exception as e:
                st.error(f"Failed: {e}")

    # Display stored crop coordinates (from session or from CSV) per scene
    dataset_df = get_state("dataset_paths")
    if dataset_df is not None and "crop_z_min" in dataset_df.columns:
        file_rows = dataset_df[dataset_df["path"] == file_path]
        has_scene_col = "scene_index" in dataset_df.columns
        has_scenes_col = "scenes" in dataset_df.columns
        coords_msgs = []
        for _, row in file_rows.iterrows():
            if pd.notna(row.get("crop_z_min")):
                # Use scenes column if available, otherwise fall back to scene index
                if has_scenes_col and pd.notna(row.get("scenes")):
                    scene_label = str(row["scenes"])
                elif has_scene_col and pd.notna(row.get("scene_index")):
                    scene_label = f"Scene {int(row['scene_index'])}"
                else:
                    scene_label = "Scene 0"
                z_min, z_max = int(row["crop_z_min"]), int(row["crop_z_max"])
                y_min, y_max = int(row["crop_y_min"]), int(row["crop_y_max"])
                x_min, x_max = int(row["crop_x_min"]), int(row["crop_x_max"])
                coords_msgs.append(f"{scene_label}: Z[{z_min}:{z_max}] Y[{y_min}:{y_max}] X[{x_min}:{x_max}]")
        if coords_msgs:
            st.info("Stored crop coordinates:\n" + "\n".join(coords_msgs))


def _calculate_crop_for_file(
    file_path: str,
    crop_tp: int,
    roi_channel: int,
    crop_percentage: int,
    crop_xy_only: bool,
    remove_zero_padding: bool,
    params: dict,
    scene_idx: int = 0,
    br_channel_map: dict | None = None,
    meta_channels: list[str] | None = None,
    z_detect_channels: list[int] | None = None,
    use_cached_zstacks: bool = True,
    gpu_scheduler=None,
) -> tuple[str, int, tuple | None, str | None]:
    """Calculate crop for a single file/scene. Returns (file_path, row_idx, crop_coords, error).

    Handles both local files (via BioImage) and remote ND2 files (via RemoteND2Reader).

    Parameters
    ----------
    scene_idx : int
        Scene index to read from the file (default 0).
    br_channel_map : dict or None
        Pre-loaded BR channel map {name: 2D array} for BR subtraction.
    meta_channels : list or None
        Channel names from metadata for BR matching (e.g. ["488", "640"]).
    z_detect_channels : list or None
        Channel indices for Z-extent detection. Extra channels beyond roi_channel
        will be read and passed to the crop function.
    use_cached_zstacks : bool
        Use the interactive Streamlit Z-stack cache. Batch crop disables this
        so completed scenes can release their full 3D volumes promptly.
    gpu_scheduler : GPUDeviceScheduler or None
        Shared GPU scheduler for ROI detection. When provided, crop ROI work
        acquires a configured GPU slot and runs under that device context.
    """
    from bfs2.preprocessing.crop import calculate_test_crop_coords, remove_zero_padded_borders

    # Enables the env-gated object-count diagnostic dump (BFS_CROP_DIAG_DIR) for crops
    # started from the UI, not just from `bfs preprocess`. Same tag shape as the
    # extractor's so a UI crop and a batch crop of the same scene land on one .npz —
    # the Z-extent can then be replayed/tuned offline instead of re-reading the raw file.
    obj_diag_tag = f"{scene_stem(file_path)}_S{scene_idx}"

    vol = None
    z_extra_vols = []
    try:
        num_real_channels = int(get_param(params, "channel_count", 1))
        use_lf_crop = get_param(params, "crop_use_label_free", False)
        zstack_loader = get_cached_zstack_for_crop if use_cached_zstacks else _load_zstack_for_crop_uncached

        def _load_channel_vol(ch_idx: int) -> np.ndarray | None:
            """Load a channel volume, using LF prediction for virtual channels."""
            if ch_idx >= num_real_channels and use_lf_crop:
                return _get_lf_zstack_for_crop(
                    file_path, crop_tp, ch_idx, scene_idx, params, zstack_loader=zstack_loader
                )
            return zstack_loader(file_path, crop_tp, ch_idx, scene_idx)

        vol = _load_channel_vol(roi_channel)
        if vol is None:
            return (file_path, None, None, "Could not load file")

        # Read extra Z detection channels
        if z_detect_channels:
            for z_ch in z_detect_channels:
                if z_ch != roi_channel:
                    z_vol = _load_channel_vol(z_ch)
                    if z_vol is not None:
                        z_extra_vols.append(z_vol)

        # Remove zero-padded borders if enabled
        zero_padding_offset = (0, 0, 0)
        if remove_zero_padding:
            vol, zero_padding_offset, _ = remove_zero_padded_borders(vol)
            trimmed = []
            for zv in z_extra_vols:
                zv_trimmed, _, _ = remove_zero_padded_borders(zv)
                trimmed.append(zv_trimmed)
            z_extra_vols = trimmed

        # Apply BR subtraction if BR map provided
        if br_channel_map and meta_channels is not None:
            from bfs2.preprocessing.black_reference import subtract_black_reference_inplace

            vol_shape = (vol.shape[1], vol.shape[2])

            # Primary channel
            br_img = _get_br_for_channel(br_channel_map, roi_channel, meta_channels, vol_shape)
            if br_img is not None:
                vol = subtract_black_reference_inplace(vol, br_img)

            # Extra Z-detection channels
            extra_ch_indices = [zc for zc in (z_detect_channels or []) if zc != roi_channel]
            for idx, zv in enumerate(z_extra_vols):
                z_ch_idx = extra_ch_indices[idx] if idx < len(extra_ch_indices) else roi_channel
                br_z = _get_br_for_channel(br_channel_map, z_ch_idx, meta_channels, vol_shape)
                if br_z is not None:
                    z_extra_vols[idx] = subtract_black_reference_inplace(zv, br_z)

        crop_params = dict(params)
        crop_use_gpu = str(get_param(params, "crop_use_gpu", "true")).lower() == "true"
        if crop_use_gpu and gpu_scheduler is not None and getattr(gpu_scheduler, "enabled", False):
            with gpu_scheduler.acquire_any() as active_device:
                if active_device is not None:
                    crop_params["gpu_device"] = str(active_device)
                    crop_params["gpu_devices"] = str(active_device)
                crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
                    vol,
                    crop_percentage=crop_percentage,
                    crop_xy_only=crop_xy_only,
                    params=crop_params,
                    z_extra_volumes=z_extra_vols or None,
                    obj_diag_tag=obj_diag_tag,
                )
        else:
            crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
                vol,
                crop_percentage=crop_percentage,
                crop_xy_only=crop_xy_only,
                params=crop_params,
                z_extra_volumes=z_extra_vols or None,
                obj_diag_tag=obj_diag_tag,
            )

        # Adjust coords if zero-padding was removed
        if remove_zero_padding:
            crop_coords = (
                crop_coords[0] + zero_padding_offset[0],
                crop_coords[1] + zero_padding_offset[0],
                crop_coords[2] + zero_padding_offset[1],
                crop_coords[3] + zero_padding_offset[1],
                crop_coords[4] + zero_padding_offset[2],
                crop_coords[5] + zero_padding_offset[2],
            )

        return (file_path, None, crop_coords, None)

    except Exception as e:
        import traceback

        # Full traceback so the FIRST crop failure pinpoints the offending op.
        # cudaErrorIllegalAddress is sticky: once one GPU op corrupts the process
        # CUDA context, every later file reports the same message, so only the
        # earliest traceback identifies the real cause. Run the app with
        # CUDA_LAUNCH_BLOCKING=1 to make the reported location accurate (CUDA
        # kernels are otherwise async and errors surface at a later sync point).
        print(f"[CROP][ERROR] {Path(file_path).name} crop failed:\n{traceback.format_exc()}", flush=True)
        return (file_path, None, None, str(e))
    finally:
        z_extra_vols.clear()
        vol = None
        gc.collect()


def calculate_crop_for_all_files(params: dict, max_workers: int = 4) -> bool:
    """Calculate crop coordinates for all selected files in dataset_paths.

    Uses a bounded ThreadPoolExecutor and writes completed scene crop data to
    dataset state / CSV as each scene finishes.
    Returns True if all files were processed successfully.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    dataset_df = get_state("dataset_paths")
    if dataset_df is None or len(dataset_df) == 0:
        st.warning("No files loaded")
        return False

    # Get crop settings from params
    crop_enabled = str(get_param(params, "crop_enabled", "false")).lower() == "true"
    if not crop_enabled:
        st.info("Crop is not enabled")
        return False

    crop_percentage = int(get_param(params, "crop_percentage", 115))
    crop_xy_only = str(get_param(params, "crop_xy_only", "false")).lower() == "true"
    remove_zero_padding = str(get_param(params, "crop_remove_zero_padding", "false")).lower() == "true"
    roi_channel = int(get_param(params, "crop_roi_channel", get_state("nuclei_ch_idx", 0)))
    use_specific_tp = str(get_param(params, "crop_use_specific_timepoint", "false")).lower() == "true"
    crop_tp = int(get_param(params, "crop_timepoint", 0)) if use_specific_tp else 0
    crop_use_gpu = str(get_param(params, "crop_use_gpu", "true")).lower() == "true"

    # Per-row BR channel maps are resolved during files_to_process construction below.
    # We still pre-load a global map here for efficiency when all rows share the same BR path.
    apply_br = str(get_param(params, "crop_apply_br", "true")).lower() in ("true", "1", "yes")

    # Get channel names from params for BR matching
    num_channels = int(get_param(params, "channel_count", 1))
    meta_channels = []
    for i in range(num_channels):
        ch_name = get_param(params, f"ch{i}_name", f"C{i}")
        meta_channels.append(ch_name if ch_name else f"C{i}")

    # Get Z detection channels from params
    z_chs_str = get_param(params, "crop_z_detect_channels", "")
    z_detect_channels = None
    if z_chs_str:
        try:
            z_detect_channels = [int(c.strip()) for c in str(z_chs_str).split(",") if c.strip()]
        except (ValueError, TypeError):
            z_detect_channels = None

    # Ensure crop columns exist
    for col in ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]:
        if col not in dataset_df.columns:
            dataset_df[col] = None

    # Get selected files
    selected_df = dataset_df[dataset_df["selected"].fillna(False).astype(bool)]
    if len(selected_df) == 0:
        st.warning("No files selected")
        return False

    max_workers = max(1, _get_crop_parallel_workers(params, default=max_workers))
    crop_gpu_scheduler = _build_crop_gpu_scheduler(
        params,
        use_gpu=crop_use_gpu,
    )
    max_workers = _get_effective_crop_parallel_workers(
        max_workers,
        crop_use_gpu=crop_use_gpu,
        crop_gpu_scheduler=crop_gpu_scheduler,
    )

    total = len(selected_df)
    progress_bar = st.progress(0, text=f"Calculating crop coordinates (0/{total})...")
    status_placeholder = st.empty()

    # Build list of (row_idx, file_path, scene_idx, row_br_path) for processing.
    # Each row in dataset_df represents a unique file+scene combination.
    # Use per-row br_path so mixed-BR batches get the correct background reference.
    global_br_path = get_state("br_path_input", "") or get_param(params, "br_path", "")
    files_to_process = []
    for row_idx, row in selected_df.iterrows():
        file_path = row["path"]
        scene_idx = int(row["scene_index"]) if "scene_index" in row and pd.notna(row.get("scene_index")) else 0
        row_br_path = (
            str(row["br_path"])
            if "br_path" in row and pd.notna(row.get("br_path")) and str(row.get("br_path", "")).strip()
            else global_br_path
        )
        files_to_process.append((row_idx, file_path, scene_idx, row_br_path))

    success_count = 0
    completed = 0
    errors = []

    # Auto-save to CSV - create new file if none exists
    csv_path = get_state("csv_filepath")
    if not csv_path:
        project_root = Path(get_state("project_root", "project"))
        paths_csv_dir = project_root / "paths_csv"
        paths_csv_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = str(paths_csv_dir / f"file_list_{timestamp}.csv")
        set_state("csv_filepath", csv_path)

    # Pre-load unique BR channel maps before spawning threads (session_state safe here).
    br_map_cache: dict[str, dict | None] = {}
    if apply_br:
        for _, _, _, row_br_path in files_to_process:
            if row_br_path and row_br_path not in br_map_cache:
                try:
                    br_map_cache[row_br_path] = _get_cached_br_channel_map(row_br_path, _br_cache_dir())
                except Exception as e:
                    st.warning(f"Failed to load BR file '{Path(row_br_path).name}': {e}")
                    br_map_cache[row_br_path] = None

    # Resolve each TIFF-folder layout on the main thread too, for the same
    # reason: the workers below have no Streamlit ScriptRunContext, so
    # tiff_layout_from_params cannot read the params there and would fall back
    # to the default regex/scene-kind — remapping every scene index. Priming
    # the per-path snapshot here is what lets the workers reuse the real one.
    for _, _fp, _, _ in files_to_process:
        if _directory_is_tiff_folder(_fp):
            try:
                tiff_layout_from_params(_fp)
            except Exception as e:  # noqa: BLE001 — worker falls back and logs
                print(f"[CROP] Could not pre-resolve TIFF layout for {_fp}: {e}")

    # Process files in parallel using ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks, passing the per-row BR map resolved above
        future_to_row = {
            executor.submit(
                _calculate_crop_for_file,
                file_path,
                crop_tp,
                roi_channel,
                crop_percentage,
                crop_xy_only,
                remove_zero_padding,
                params,
                scene_idx,
                br_map_cache.get(row_br_path) if apply_br else None,
                meta_channels,
                z_detect_channels,
                False,
                crop_gpu_scheduler,
            ): (row_idx, file_path, scene_idx)
            for row_idx, file_path, scene_idx, row_br_path in files_to_process
        }

        # Collect results as they complete
        for future in as_completed(future_to_row):
            row_idx, submitted_path, scene_idx = future_to_row[future]
            completed += 1
            progress_bar.progress(completed / total, text=f"Calculating crop coordinates ({completed}/{total})...")

            try:
                file_path, _, crop_coords, error = future.result()

                if error:
                    errors.append(f"{Path(file_path).name}: {error}")
                elif crop_coords:
                    z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
                    dataset_df.loc[row_idx, "crop_z_min"] = z_min
                    dataset_df.loc[row_idx, "crop_z_max"] = z_max
                    dataset_df.loc[row_idx, "crop_y_min"] = y_min
                    dataset_df.loc[row_idx, "crop_y_max"] = y_max
                    dataset_df.loc[row_idx, "crop_x_min"] = x_min
                    dataset_df.loc[row_idx, "crop_x_max"] = x_max
                    success_count += 1

                    # Persist each completed scene immediately so long runs can
                    # be resumed and the file list reflects finished work.
                    set_state("dataset_paths", dataset_df)
                    _bump_file_table_version()
                    dataset_df.to_csv(csv_path, index=False)
                    status_placeholder.info(
                        f"Saved crop {completed}/{total}: {Path(submitted_path).name} scene {scene_idx}"
                    )

            except Exception as e:
                errors.append(f"Row {row_idx}: {e}")

    progress_bar.empty()
    status_placeholder.empty()
    set_state("dataset_paths", dataset_df)
    # Bump table version so data_editor refreshes with new crop data
    _bump_file_table_version()
    # Keep the persistent file_list_csv pointer in sync so detected crop dims
    # survive a reload, not just an explicit Save CSV. Best-effort: the per-file
    # crop CSV is already written in the loop, so a sync failure must not abort
    # the success summary / error display below.
    if success_count:
        from ..params import ensure_project_dir_synced

        try:
            ensure_project_dir_synced(Path(get_state("project_root", "project")), file_list_csv=csv_path)
        except Exception as e:  # noqa: BLE001 — pointer sync is non-critical
            st.warning(f"Could not update project file-list pointer: {e}")

    # Show any errors
    if errors:
        with st.expander(f"{len(errors)} files had errors", expanded=False):
            for err in errors:
                st.warning(err)

    dataset_df.to_csv(csv_path, index=False)
    st.success(f"Calculated crop for {success_count}/{total} files. Saved to {Path(csv_path).name}")

    return success_count == total


def render_image_preview(file_path: str, params: dict, meta: dict):
    """Render image preview with preloading for instant display."""
    if not PIL_AVAILABLE:
        st.info("Preview requires Pillow")
        return
    # Folder-of-TIFs reads through tifffile; every other input goes via BioImage.
    if not BIOIO_AVAILABLE and not _directory_is_tiff_folder(file_path):
        st.info("Preview requires bioio")
        return

    section("Image Preview")

    # Preview controls
    col1, col2 = st.columns(2)

    with col1:
        # Scene selector
        scenes = meta.get("scenes", [])
        if len(scenes) > 1:
            scene_opts = [f"{i}: {name}" for i, name in enumerate(scenes)]
            apply_assistant_preview_scene(scene_opts)
            scene_sel = st.selectbox("Scene", scene_opts, 0, key="preview_scene")
            preview_scene = int(scene_sel.split(":")[0])
        else:
            apply_assistant_preview_scene([])
            preview_scene = 0

        # Timepoint
        num_tp = meta.get("num_timepoints", 1)
        # Pre-set default only on first render to prevent button-click resets
        if "preview_tp" not in st.session_state:
            st.session_state["preview_tp"] = 1
        preview_tp_display = int(st.number_input("Timepoint", 1, max(1, num_tp), key="preview_tp"))
        preview_tp = preview_tp_display - 1  # 0-based for file reading

    with col2:
        # Z mode - includes GPU option for testing performance
        gpu_status = " (GPU available)" if HAS_CUPY else " (GPU unavailable)"
        z_mode = st.selectbox(
            "Z Display",
            ["Single Slice", "Max Projection", f"Max Projection (GPU){gpu_status}"],
            0,
            key="preview_z_mode",
            help="GPU option uses CuPy for GPU-accelerated max projection",
        )

        # Z slice - use mid-Z from crop region if available
        if z_mode == "Single Slice":
            num_z = meta.get("num_z", 1)

            # Calculate default Z: use crop region center if available
            default_z = num_z // 2
            crop_coords_for_z = None

            # First check dataset dataframe for scene-specific crop coords (most reliable)
            dataset_df = get_state("dataset_paths")
            if dataset_df is not None and "crop_z_min" in dataset_df.columns:
                scene_row = dataset_df[(dataset_df["path"] == file_path) & (dataset_df["scene_index"] == preview_scene)]
                if len(scene_row) > 0 and pd.notna(scene_row.iloc[0].get("crop_z_min")):
                    row = scene_row.iloc[0]
                    crop_coords_for_z = (
                        int(row["crop_z_min"]),
                        int(row["crop_z_max"]),
                        int(row["crop_y_min"]),
                        int(row["crop_y_max"]),
                        int(row["crop_x_min"]),
                        int(row["crop_x_max"]),
                    )

            # Fallback to session state only if it matches current scene
            if crop_coords_for_z is None and get_state("crop_coords_calculated"):
                if get_state("crop_coords_scene", -1) == preview_scene:
                    crop_coords_for_z = get_state("crop_coords")

            # Use crop region center Z if available
            if crop_coords_for_z:
                z_min, z_max = crop_coords_for_z[0], crop_coords_for_z[1]
                default_z = (z_min + z_max) // 2
                # Only auto-set when crop coords change (not on every rerun)
                if "preview_z" not in st.session_state or st.session_state.get("preview_z_auto_updated") != (
                    z_min,
                    z_max,
                ):
                    st.session_state["preview_z"] = default_z
                    st.session_state["preview_z_auto_updated"] = (z_min, z_max)

            # Initialize session state if not set, then let the widget use it.
            # Don't pass value= to number_input — a changing default_z causes
            # Streamlit to reset the widget on every rerun, discarding user edits.
            if "preview_z" not in st.session_state:
                st.session_state["preview_z"] = default_z
            # Clamp to valid range in case num_z changed (e.g., switched file/scene)
            max_z = max(0, num_z - 1)
            try:
                current_preview_z = int(st.session_state["preview_z"])
            except (TypeError, ValueError):
                current_preview_z = default_z
            st.session_state["preview_z"] = min(max(0, current_preview_z), max_z)

            preview_z = int(
                st.number_input(
                    "Z Slice",
                    min_value=0,
                    max_value=max_z,
                    key="preview_z",
                    help=f"Mid-Z from crop: {default_z}" if crop_coords_for_z else None,
                )
            )
        else:
            # Max projection modes: -1 for CPU, -2 for GPU
            preview_z = -2 if "GPU" in z_mode else -1

    # Channel checkboxes — use session state to persist across st.rerun()
    # Default: check fluorescence channels (skip Dummy/TL/BF)
    st.markdown("**Channels:**")
    channel_options, channel_labels, num_real_channels = _get_preview_channel_labels(meta, params)
    role_channels = _preview_role_channels(params, channel_options, num_real_channels)
    ch_cols = st.columns(min(max(len(channel_options), 1), 3))
    preview_channel_state_by_file = st.session_state.setdefault("preview_selected_channels_by_file", {})
    preview_channel_context = (file_path, tuple(channel_options), role_channels)
    persisted_selection = preview_channel_state_by_file.get((file_path, role_channels))
    last_selection = st.session_state.get("preview_selected_channels_last")

    if st.session_state.get("_preview_channel_widget_context") != preview_channel_context:
        default_selected_channels = _resolve_preview_channel_seed(
            persisted_selection, last_selection, channel_options, channel_labels, num_real_channels, role_channels
        )
        for ch_idx in channel_options:
            st.session_state[f"prev_ch_{ch_idx}"] = ch_idx in default_selected_channels
        st.session_state["_preview_channel_widget_context"] = preview_channel_context

    selected_channels = []
    for ch_idx in channel_options:
        cb_key = f"prev_ch_{ch_idx}"
        with ch_cols[channel_options.index(ch_idx) % 3]:
            ch_name = channel_labels.get(ch_idx, f"Ch{ch_idx}")
            if st.checkbox(ch_name, key=cb_key):
                selected_channels.append(ch_idx)

    preview_channel_state_by_file[(file_path, role_channels)] = list(selected_channels)
    if selected_channels:
        st.session_state["preview_selected_channels_last"] = list(selected_channels)

    if not selected_channels:
        st.warning("Select at least one channel")
        return

    # z_param: -1 for CPU max proj, -2 for GPU max proj, >= 0 for single slice
    z_param = preview_z  # preview_z is already set to -1 or -2 for max proj modes
    nd2_mode = get_state("nd2_reader_mode") or "nd2_direct"  # Get mode here - threads can't access session state

    # Button row
    btn_col1, btn_col2 = st.columns(2)

    with btn_col1:
        load_clicked = st.button("Load Preview", key="load_preview_btn", type="primary") or pressed_by_assistant(
            "load_preview_btn"
        )

    # Auto-update preview when parameters change (e.g., timepoint slider).
    # U2: debounce the (potentially full-stack) reload by comparing a single
    # parameter signature instead of regenerating on every rerun. The preview
    # is only reloaded on an explicit "Load Preview" click OR when the signature
    # actually changes, so toggling unrelated widgets no longer re-reads data.
    current_preview_sig = preview_param_signature(file_path, preview_tp, selected_channels, preview_z, preview_scene)
    stored_preview_sig = st.session_state.get("preview_signature")
    auto_update = "preview_image" in st.session_state and current_preview_sig != stored_preview_sig
    if auto_update:
        print(
            f"[PREVIEW] Auto-updating: T={preview_tp}, channels={selected_channels}, z={z_param}, scene={preview_scene}"
        )

    if load_clicked or auto_update:
        t_start = time.perf_counter()
        channel_images = []
        crop_enabled = str(get_param(params, "crop_enabled", "false")).lower() == "true"

        # Get crop coords for the CURRENT scene from dataframe first, then session state
        crop_coords = None
        crop_from_dataframe = False

        # First check dataframe for scene-specific crop coords (most reliable).
        # If the CSV already has pre-computed crop dimensions, show the cropped
        # region in preview regardless of the crop_enabled checkbox — the coords
        # themselves are the authoritative signal.
        dataset_df = get_state("dataset_paths")
        if dataset_df is not None and "crop_z_min" in dataset_df.columns:
            # Filter by BOTH path AND scene
            scene_row = dataset_df[(dataset_df["path"] == file_path) & (dataset_df["scene_index"] == preview_scene)]
            if len(scene_row) > 0 and pd.notna(scene_row.iloc[0].get("crop_z_min")):
                row = scene_row.iloc[0]
                crop_coords = (
                    int(row["crop_z_min"]),
                    int(row["crop_z_max"]),
                    int(row["crop_y_min"]),
                    int(row["crop_y_max"]),
                    int(row["crop_x_min"]),
                    int(row["crop_x_max"]),
                )
                crop_from_dataframe = True
                print(f"[PREVIEW] Using crop coords for scene {preview_scene}: Z[{crop_coords[0]}:{crop_coords[1]}]")

        # Fallback to session state only if it matches current scene
        if crop_coords is None and get_state("crop_coords_calculated"):
            # Check if session state crop is for current scene
            last_crop_scene = get_state("crop_coords_scene", -1)
            if last_crop_scene == preview_scene:
                crop_coords = get_state("crop_coords")
                print(f"[PREVIEW] Using session state crop coords for scene {preview_scene}")

        # Load all channels in parallel for better performance
        real_selected_channels = [ch for ch in selected_channels if ch < num_real_channels]
        channel_data = get_preview_slices_parallel(
            file_path, preview_tp, real_selected_channels, z_param, preview_scene, nd2_reader_mode=nd2_mode
        )

        for ch_idx in selected_channels:
            if ch_idx < num_real_channels:
                continue
            lf_zstack = _get_lf_zstack_for_crop(file_path, preview_tp, ch_idx, preview_scene, params)
            if lf_zstack is None:
                channel_data[ch_idx] = None
                continue
            if z_param == -2:
                channel_data[ch_idx] = gpu_max_projection(lf_zstack)
            elif z_param == -1:
                channel_data[ch_idx] = lf_zstack.max(axis=0)
            else:
                if z_param < 0 or z_param >= lf_zstack.shape[0]:
                    channel_data[ch_idx] = None
                else:
                    channel_data[ch_idx] = lf_zstack[z_param]

        # Apply per-channel BR subtraction to preview if enabled
        preview_apply_br = str(get_param(params, "crop_apply_br", "true")).lower() == "true"
        if preview_apply_br:
            br_path_val = get_state("br_path_input", "")
            if br_path_val:
                try:
                    import cv2

                    # Load all BR channels (no filter) — user may switch preview
                    # channels freely and BR file only has 2-3 channels anyway
                    br_map = _get_cached_br_channel_map(br_path_val, _br_cache_dir())
                    real_channel_names = meta.get("channels", [])
                    for ch_idx in list(channel_data.keys()):
                        if ch_idx >= num_real_channels:
                            continue
                        if channel_data[ch_idx] is not None:
                            slice_data = channel_data[ch_idx]
                            br_img = _get_br_for_channel(
                                br_map, ch_idx, real_channel_names, (slice_data.shape[0], slice_data.shape[1])
                            )
                            if br_img is not None:
                                channel_data[ch_idx] = cv2.subtract(slice_data, br_img)
                except Exception as e:
                    print(f"[PREVIEW] BR subtraction failed: {e}")

        for ch in selected_channels:
            img_2d = channel_data.get(ch)
            if img_2d is None:
                st.error(f"Failed to load channel {ch}")
                continue
            if crop_coords and (crop_enabled or crop_from_dataframe):
                z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
                img_2d = img_2d[y_min:y_max, x_min:x_max]
            channel_images.append(img_2d)

        if not channel_images:
            st.error("No images loaded")
            return

        # Create display image with modal stretch for better contrast
        # Modal stretch subtracts camera offset (mode) to enhance low-signal fluorescence
        if len(channel_images) == 1:
            pil_img = Image.fromarray(normalize_to_8bit(channel_images[0], modal_stretch=True), mode="L")
        else:
            h, w = channel_images[0].shape
            rgb_img = np.zeros((h, w, 3), dtype=np.uint8)
            for i, ch_img in enumerate(channel_images[:3]):
                rgb_img[:, :, i] = normalize_to_8bit(ch_img, modal_stretch=True)
            pil_img = Image.fromarray(rgb_img, mode="RGB")

        st.session_state["preview_image"] = pil_img
        st.session_state["preview_info"] = {
            "path": file_path,
            "tp": preview_tp,
            "channels": selected_channels,
            "z_mode": z_mode,
            "z": preview_z,
            "scene_index": preview_scene,
            "cropped": crop_enabled and crop_coords,
        }
        # U24: tag the cached preview with the param signature so the debounce
        # gate above knows the current image is up to date (no reload until the
        # signature changes again).
        st.session_state["preview_signature"] = current_preview_sig

        elapsed = (time.perf_counter() - t_start) * 1000
        crop_str = " (Cropped)" if crop_enabled and crop_coords else ""
        z_str = "MaxGPU" if "GPU" in z_mode else ("Max" if "Max" in z_mode else f"Z={preview_z}")
        with media_frame("load_preview", "L"):
            st.image(
                pil_img,
                caption=f"T={preview_tp_display}, {len(selected_channels)}ch, {z_str}{crop_str}",
                width="stretch",
            )
        st.caption(f"Loaded in {elapsed:.0f}ms")

    elif "preview_image" in st.session_state:
        info = st.session_state.get("preview_info", {})
        crop_str = " (Cropped)" if info.get("cropped") else ""
        z_mode_info = info.get("z_mode", "")
        z_str = "MaxGPU" if "GPU" in z_mode_info else ("Max" if "Max" in z_mode_info else f"Z={info.get('z', 0)}")
        with media_frame("load_preview", "L"):
            st.image(
                st.session_state["preview_image"],
                caption=f"T={info.get('tp', 0)}, {len(info.get('channels', []))}ch, {z_str}{crop_str}",
                width="stretch",
            )

    # Save preview and open in viewer
    if "preview_image" in st.session_state:
        with btn_col2:
            if st.button("Open in Viewer", key="open_preview_btn"):
                import os
                import platform
                import subprocess

                info = st.session_state.get("preview_info", {})
                # Get source filename
                source_path = info.get("path", "")
                source_name = Path(source_path).stem if source_path else "preview"
                # Build descriptive filename
                crop_str = "_cropped" if info.get("cropped") else ""
                z_mode_info = info.get("z_mode", "")
                z_str = (
                    "MaxProjGPU"
                    if "GPU" in z_mode_info
                    else ("MaxProj" if "Max" in z_mode_info else f"Z{info.get('z', 0)}")
                )
                filename = f"{source_name}_T{info.get('tp', 0)}_{z_str}{crop_str}.png"

                # Save to project previews folder
                project_root = Path(get_state("project_root", "project"))
                previews_dir = project_root / "previews"
                previews_dir.mkdir(parents=True, exist_ok=True)
                save_path = previews_dir / filename

                st.session_state["preview_image"].save(str(save_path), format="PNG")
                st.session_state["last_saved_preview"] = str(save_path)

                # Open with system default viewer
                try:
                    # sys.platform, not platform.system(): the checker treats the
                    # former as a platform guard, so os.startfile resolves.
                    if sys.platform == "win32":
                        os.startfile(str(save_path))
                    elif platform.system() == "Darwin":  # macOS
                        subprocess.run(["open", str(save_path)], check=True)
                    else:  # Linux
                        subprocess.run(["xdg-open", str(save_path)], check=True)
                    st.success(f"Opened: {filename}")
                except Exception as e:
                    st.warning(f"Saved to: {save_path}")
                    st.caption(f"Could not auto-open: {e}")


_TIFF_SUFFIXES = {".tif", ".tiff"}


def sample_tiff_names(directory: str | Path, limit: int = 200) -> list[str]:
    """Sorted names of the first ``limit`` TIFFs found under ``directory``.

    Stops walking once ``limit`` are found, so a folder of thousands of
    timepoints (often on a network share) is not traversed and sorted in full
    just to infer a filename pattern.

    An ``OSError`` mid-walk (a network share dropping) returns what was found so
    far instead of taking the whole setup panel down; the voxel probe beside the
    caller already degrades the same way.
    """
    names: list[str] = []
    try:
        for p in Path(directory).rglob("*"):
            if p.suffix.lower() in _TIFF_SUFFIXES and p.is_file():
                names.append(p.name)
                if len(names) >= limit:
                    break
    except OSError as exc:
        logger.warning("Could not list TIFFs under %s (%s); using the %d found so far", directory, exc, len(names))
    return sorted(names)


#: Human-readable labels for the TIFF filename-pattern selector. The bare preset
#: names ("named_groups_STC") say nothing about which filenames they match, which
#: is why the control was unusable; each label carries an example instead.
_REGEX_PRESET_LABELS = {
    "auto": "auto — detect from these filenames (recommended)",
    "named_groups_STC": "named_groups_STC — D9_1_T001_C0.tif",
    "micromanager": "micromanager — img_channel000_position000_time000000_z000.tif",
    "imagej_hyperstack": "imagej_hyperstack — SceneA_T001.tif",
    "TC_only": "TC_only — T001_C0.tif",
    "timepoint_per_file": "timepoint_per_file — stitched_TP100_stitched.ome.tif",
    "custom": "custom — write the regex yourself",
}
# Non-TIFF image files whose presence means a directory is NOT a folder-of-TIFFs.
# The OME-TIFF suffixes are excluded via endswith, not set membership: ".ome.tif"
# ends with ".tif", so a plain `not in _TIFF_SUFFIXES` check would leave it here
# and make a folder of OME-TIFFs stop registering as a TIFF folder.
# Kept as a tuple because it is passed straight to str.endswith once per file.
_RAW_SUFFIXES = tuple(
    ext for ext in SUPPORTED_EXTENSIONS if ext not in DIRECTORY_EXTENSIONS and not ext.endswith((".tif", ".tiff"))
)


def _directory_is_tiff_folder(directory: str) -> bool:
    """True when the directory holds TIFFs (and no ND2/CZI/zarr).

    All extension checks are case-insensitive so folders with ``.TIF`` /
    ``.CZI`` / ``.ND2`` files (common on Windows acquisition machines) are
    classified consistently.
    """
    if not safe_path_exists(directory) or not safe_is_dir(directory):
        return False
    if is_zarr_directory(directory):
        return False
    try:
        # Single pruned walk: descend the tree once, but never into zarr stores
        # or .geff graph exports. Those hold thousands of chunk files that are
        # never part of a TIFF folder — walking them (as the old rglob("*") did)
        # hangs for minutes on a directory of many zarr stores, especially over
        # a slow drvfs (/mnt/*) mount. A mixed tree with any ND2/CZI anywhere is
        # not a TIFF folder, so those short-circuit to False.
        found_tif = False
        for root_dir, dirs, filenames in os.walk(directory):
            dirs[:] = [
                d
                for d in dirs
                if not (d.lower().endswith((".zarr", ".geff")) or is_zarr_directory(os.path.join(root_dir, d)))
            ]
            for name in filenames:
                low = name.lower()
                if low.endswith(_RAW_SUFFIXES):
                    return False
                if low.endswith(tuple(_TIFF_SUFFIXES)):
                    found_tif = True
        return found_tif
    except Exception:
        return False


def render_embedded_metadata_table(tiff_path: Path | None, dir_key: str) -> None:
    """Show every field the TIFF's OME-XML carries, in an expandable table.

    The voxel caption above it names where the sampling came from but not what
    else is in the file. Channel names, objective, acquisition date, per-plane
    timing and the provenance annotation are all embedded metadata a user needs
    to be able to check against the acquisition — silently reading them and
    showing none of them is how a wrong value survives a whole run.
    """
    if tiff_path is None:
        return
    from bfs2.io.tiff_folder import read_tiff_ome_summary

    summary = read_tiff_ome_summary(tiff_path)
    if not summary:
        st.caption("No OME-XML metadata embedded in this file.")
        return

    with st.expander(f"Embedded OME metadata ({len(summary)} fields, from {tiff_path.name})"):
        st.dataframe(
            pd.DataFrame({"Field": list(summary.keys()), "Value": list(summary.values())}),
            width="stretch",
            hide_index=True,
            key=f"tiff_ome_summary_{dir_key}",
        )


def render_tiff_folder_setup(directory: str, params: dict) -> bool:
    """Render the TIFF-folder configuration block.

    Returns ``True`` once the user has clicked "Apply Configuration" (in
    which case the caller proceeds to ``render_single_file_mode``). Returns
    ``False`` while still being configured.
    """
    from bfs2.io.tiff_folder import (
        AUTO_REGEX,
        DEFAULT_REGEX_NAME,
        DEFAULT_REGEX_PRESETS,
        TiffFolderLayout,
        VoxelSizes,
        infer_timepoint_regex,
        parse_filename,
        read_tiff_voxel_sizes,
    )

    st.success(f"TIFF folder: {Path(directory).name}")
    st.caption(
        "BFS2 needs a few hints to interpret a folder of TIFs. Pick the layout, "
        "tune the filename pattern if needed, set voxel sizes, then click "
        "**Apply Configuration**."
    )

    dir_key = hashlib.md5(directory.encode(), usedforsecurity=False).hexdigest()[:8]
    applied_key = f"tiff_folder_applied_{dir_key}"
    if st.session_state.get(applied_key):
        col_r, col_v = st.columns([1, 1])
        with col_r:
            if st.button("Reconfigure TIFF folder", key=f"tiff_folder_reconfig_{dir_key}") or pressed_by_assistant(
                f"tiff_folder_reconfig_{dir_key}"
            ):
                st.session_state[applied_key] = False
                clear_file_caches()
                st.rerun()
        with col_v:
            # Without this escape hatch, once voxel_xy_um / voxel_z_um are
            # persisted there's no way back to "use autodetected per-file metadata"
            # short of editing params manually. Clearing both keys lets the next
            # render seed from autodetect again.
            if st.button("Reset voxel to autodetect", key=f"tiff_folder_reset_voxel_{dir_key}") or pressed_by_assistant(
                f"tiff_folder_reset_voxel_{dir_key}"
            ):
                for key in ("voxel_xy_um", "voxel_z_um"):
                    set_param(key, "")
                    set_param(key + VOXEL_FILE_RECORD_SUFFIX, "")
                st.session_state[applied_key] = False
                clear_file_caches()
                st.rerun()
        return True

    # -- Layout --
    layout_options = ["auto", "single_scene", "flat_multi_scene", "subdir_per_scene"]
    current_layout = str(get_param(params, "tiff_scene_layout", "auto") or "auto")
    if current_layout not in layout_options:
        current_layout = "auto"
    layout_choice = st.selectbox(
        "Scene layout",
        options=layout_options,
        index=layout_options.index(current_layout),
        key=f"tiff_layout_select_{dir_key}",
        help=(
            "auto: detect from directory structure. "
            "subdir_per_scene: one subfolder per scene. "
            "flat_multi_scene: all scenes in one folder, distinguished by filename. "
            "single_scene: every file belongs to one scene."
        ),
    )

    # -- Filename pattern: auto-detect, a named preset, or a hand-written regex --
    # The pattern says which part of a filename is the timepoint, channel, scene
    # or z-slice. Getting it wrong used to be silent: none of the presets matched
    # externally stitched exports, and 200 timepoints were reported as 1.
    sample_names = sample_tiff_names(directory)
    suggested = infer_timepoint_regex(sample_names)

    preset_options = [AUTO_REGEX, *DEFAULT_REGEX_PRESETS.keys(), "custom"]
    current_regex = str(get_param(params, "tiff_filename_regex", "") or "").strip()
    if not current_regex or current_regex == AUTO_REGEX:
        preset_default = AUTO_REGEX
    elif current_regex in DEFAULT_REGEX_PRESETS.values():
        preset_default = next(k for k, v in DEFAULT_REGEX_PRESETS.items() if v == current_regex)
    else:
        preset_default = "custom"
    # On preset change, clear the cached text-input value so the new preset's
    # regex appears in the box. Streamlit caches widget values by key after
    # first render and ignores the ``value=`` arg on subsequent reruns.
    _regex_input_key = f"tiff_regex_input_{dir_key}"

    def _clear_regex_input() -> None:
        st.session_state.pop(_regex_input_key, None)

    preset_choice = st.selectbox(
        "Filename pattern",
        options=preset_options,
        index=preset_options.index(preset_default),
        format_func=lambda name: _REGEX_PRESET_LABELS.get(name, name),
        key=f"tiff_regex_preset_{dir_key}",
        on_change=_clear_regex_input,
        help=(
            "How BFS2 reads the scene, timepoint, channel and z-slice out of each "
            "filename.\n\n"
            "**auto (recommended)** — works it out from the filenames in this folder. "
            "Pick a named preset only if auto gets it wrong.\n\n"
            "The named presets expect specific layouts:\n"
            "- **named_groups_STC** — `D9_1_T001_C0.tif` (well, timepoint, channel)\n"
            "- **micromanager** — `img_channel000_position000_time000000_z000.tif`\n"
            "- **imagej_hyperstack** — `SceneA_T001.tif` (one hyperstack per timepoint)\n"
            "- **TC_only** — `T001_C0.tif` (no scene token)\n"
            "- **timepoint_per_file** — `stitched_TP100_stitched.ome.tif` "
            "(one file per timepoint; channels and z live inside the file)\n\n"
            "**custom** lets you type a regex directly."
        ),
    )

    if preset_choice == AUTO_REGEX:
        if suggested:
            st.success(f"Auto-detected from {len(sample_names)} filenames: `{suggested}`")
        else:
            st.info(
                "Auto-detect could not read a timepoint from these filenames and will fall "
                f"back to the `{DEFAULT_REGEX_NAME}` preset. If this folder is a timelapse, "
                "pick a preset or write a custom pattern below."
            )
        regex_value = AUTO_REGEX
    else:
        default_regex_value = current_regex if preset_choice == "custom" else DEFAULT_REGEX_PRESETS[preset_choice]
        if preset_choice == "custom" and not default_regex_value and suggested:
            default_regex_value = suggested
        regex_value = st.text_input(
            "Filename regex (named groups S/T/C/Z)",
            value=default_regex_value,
            key=_regex_input_key,
            help=(
                "A Python regular expression with named groups: `?P<S>` scene, `?P<T>` "
                "timepoint, `?P<C>` channel, `?P<Z>` z-slice. Every group is optional — "
                "omit the ones your filenames do not carry. Example for "
                "`stitched_TP100_stitched.ome.tif`: "
                r"`^stitched_TP(?P<T>\d+)_stitched\.ome\.tif$`"
            ),
        )
        if (
            suggested
            and preset_choice != "custom"
            and not any(parse_filename(name, regex_value)["T"] is not None for name in sample_names[:20])
        ):
            st.warning(
                f"This preset matches none of the filenames here. Auto-detect suggests "
                f"`{suggested}` — switch the pattern to **auto**, or choose **custom** and paste it."
            )

    # -- Voxel size auto-detect with override --
    # VoxelSizes: the placeholder alone fixes the type at dict[str, None],
    # which read_tiff_voxel_sizes' result then cannot be assigned to.
    detected: VoxelSizes = {"x": None, "y": None, "z": None, "source": None}
    first_tif: Path | None = None
    try:
        # Case-insensitive TIFF probe — matches _directory_is_tiff_folder's
        # extension handling so .TIF / .TIFF acquisitions still get auto-detect.
        first_tif = next(
            (p for p in Path(directory).rglob("*") if p.is_file() and p.suffix.lower() in _TIFF_SUFFIXES),
            None,
        )
        if first_tif is not None:
            detected = read_tiff_voxel_sizes(first_tif)
    except Exception:
        pass

    persisted_xy = str(get_param(params, "voxel_xy_um", "") or "").strip()
    persisted_z = str(get_param(params, "voxel_z_um", "") or "").strip()

    def _seed(detected_val, persisted_val):
        """Resolve widget seed from explicit (persisted) value or autodetect.

        Returns ``None`` when no source has a positive value — callers should
        force the user to enter a value rather than fall back to a numeric
        default. Silent defaults corrupt Cellpose anisotropy / tracking
        z_scale, so this widget intentionally has no built-in fallback.
        """
        if persisted_val:
            try:
                value = float(persisted_val)
                if value > 0:
                    return value
            except ValueError:
                pass
        if detected_val is not None:
            try:
                value = float(detected_val)
                if value > 0:
                    return value
            except (TypeError, ValueError):
                pass
        return None

    detected_xy = detected.get("x") or detected.get("y")
    # A persisted value copied from an earlier folder's metadata is not an
    # override: this folder's own detected value wins over it (#792).
    if detected_xy is not None and voxel_follows_file(params, "voxel_xy_um"):
        persisted_xy = ""
    if detected.get("z") is not None and voxel_follows_file(params, "voxel_z_um"):
        persisted_z = ""
    seed_xy = _seed(detected_xy, persisted_xy)
    seed_z = _seed(detected.get("z"), persisted_z)

    col_xy, col_z = st.columns(2)
    with col_xy:
        voxel_xy = st.number_input(
            "Voxel XY (µm) — required",
            value=seed_xy if seed_xy is not None else None,
            min_value=0.001,
            max_value=100.0,
            step=0.001,
            format="%.4f",
            key=f"tiff_voxel_xy_{dir_key}",
            help=(
                "XY pixel size in micrometers. Required — downstream Cellpose anisotropy "
                "and tracking z_scale depend on accurate sampling. Auto-detected from "
                "OME-XML / ImageJ tags when present."
            ),
        )
    with col_z:
        voxel_z = st.number_input(
            "Voxel Z (µm) — required",
            value=seed_z if seed_z is not None else None,
            min_value=0.001,
            max_value=100.0,
            step=0.01,
            format="%.4f",
            key=f"tiff_voxel_z_{dir_key}",
            help=(
                "Z step in micrometers. Required — downstream Cellpose anisotropy "
                "and tracking z_scale depend on accurate sampling."
            ),
        )

    if detected.get("source"):
        st.caption(f"Voxel autodetected from {detected['source']} — override above if needed.")
    else:
        st.caption(
            "Voxel sizes not found in TIFF metadata. Enter XY and Z explicitly — "
            "values are required for accurate segmentation and tracking. There are "
            "no defaults: wrong sampling silently corrupts results."
        )

    # The caption above names the source but not the contents. Everything the
    # file actually carries — channels, objective, timing, provenance — goes in
    # the table, so it can be checked against the acquisition.
    render_embedded_metadata_table(first_tif, dir_key)

    # -- Preview parse --
    if st.button("Preview parse", key=f"tiff_preview_{dir_key}") or pressed_by_assistant(f"tiff_preview_{dir_key}"):
        from bfs2.io.tiff_folder import scan_tiff_folder

        try:
            preview_layout = TiffFolderLayout(
                kind=layout_choice,  # type: ignore[arg-type]
                regex=regex_value,
                voxel_xy_um=voxel_xy,
                voxel_z_um=voxel_z,
            )
            preview_df = scan_tiff_folder(Path(directory), preview_layout)
            summary = (
                preview_df.groupby("scene_key")
                .agg(n_files=("file_path", "count"), n_t=("t", "nunique"), n_c=("c", "nunique"))
                .reset_index()
            )
            st.dataframe(summary, use_container_width=True)
            st.caption(f"Detected {preview_df['scene_idx'].nunique()} scene(s), {len(preview_df)} TIF file(s).")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Parse preview failed: {exc}")

    if st.button("Apply Configuration", type="primary", key=f"tiff_apply_{dir_key}") or pressed_by_assistant(
        f"tiff_apply_{dir_key}"
    ):
        # Force users to supply pixel sampling — defaults were removed because
        # incorrect values silently corrupt Cellpose anisotropy and tracking
        # z_scale while making the pipeline appear to succeed.
        if voxel_xy is None or voxel_xy <= 0:
            st.error(
                "Voxel XY size is required. Enter the XY pixel size in micrometers "
                "before applying — there is no default."
            )
            st.stop()
        if voxel_z is None or voxel_z <= 0:
            st.error("Voxel Z size is required. Enter the Z step in micrometers before applying — there is no default.")
            st.stop()
        set_param("tiff_scene_layout", layout_choice)
        # Persist the effective regex string (not blank for built-in presets).
        # get_cached_metadata reconstructs the layout from this param alone, so
        # storing "" for non-default presets would silently revert to
        # DEFAULT_REGEX_NAME on the next page load.
        set_param("tiff_filename_regex", regex_value)
        # Persist whatever the widget shows, detected or typed. Keeping
        # auto-detected values "implicit" meant the page displayed 0.145 and
        # wrote nothing, so every stage went on reading whatever the CSV already
        # held — on a project seeded from the old packaged defaults, 0.16 / 0.5.
        # The folder's voxel size is a single value either way:
        # tiff_folder_to_image_metadata reads it from the first file and applies
        # it to the whole folder, so nothing is lost by writing it down.
        set_param("voxel_xy_um", str(voxel_xy))
        set_param("voxel_z_um", str(voxel_z))
        set_param("anisotropy_ratio", str(voxel_z / voxel_xy))
        # Record what the folder itself reported, so a typed value reads as an
        # override that later metadata never replaces.
        for key, detected_value in (("voxel_xy_um", detected_xy), ("voxel_z_um", detected.get("z"))):
            record = str(detected_value) if detected_value is not None else FILE_REPORTED_NO_VALUE
            set_param(key + VOXEL_FILE_RECORD_SUFFIX, record)
        st.session_state[applied_key] = True
        clear_file_caches()
        st.rerun()
    return False


def render_directory_scan_mode(directory: str, params: dict):
    """Render UI when a directory is selected."""
    cached_dir = get_state("scanned_directory")
    dataset_paths = get_state("dataset_paths")

    if cached_dir != directory or dataset_paths is None:
        if st.button("Scan Directory", key="scan_dir_btn", type="primary") or pressed_by_assistant("scan_dir_btn"):
            with st.spinner("Scanning..."):
                dataset_df = scan_directory_for_files(directory)
                set_state("dataset_paths", dataset_df)
                set_state("scanned_directory", directory)
                # Save to {project_root}/paths_csv/ with timestamp (use cached project root)
                project_root = Path(get_state("project_root", "project"))
                paths_csv_dir = project_root / "paths_csv"
                paths_csv_dir.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                csv_path = paths_csv_dir / f"file_list_{timestamp}.csv"
                dataset_df.to_csv(csv_path, index=False)
                set_state("csv_filepath", str(csv_path))
                st.success(f"Found {len(dataset_df)} files. Saved to {csv_path.name}")
                st.rerun()
        return

    st.success(f"Scanned: {len(dataset_paths)} files")
    if st.button("Rescan", key="rescan_btn") or pressed_by_assistant("rescan_btn"):
        set_state("scanned_directory", None)
        set_state("dataset_paths", None)
        st.rerun()

    if dataset_paths is None or len(dataset_paths) == 0:
        st.warning(
            "No supported image inputs found in this directory. Expected ND2, CZI, "
            "OME-TIFF, or zarr (OME-Zarr) stores. `.geff` graph exports are skipped."
        )
        return

    render_file_table(dataset_paths, params)


def _import_file_list_df(df: pd.DataFrame, paths_csv_dir: Path) -> tuple[int, Path]:
    """Normalize a file paths table, save a timestamped copy in ``paths_csv`` and load it.

    Returns (row count, saved CSV). Raises ValueError when the table has no path column.
    """
    # Validate this is a file paths CSV (must have path or File Path column)
    if "File Path" in df.columns:
        df = df.rename(columns={"File Path": "path"})
    if "path" not in df.columns:
        raise ValueError(
            f"Invalid file paths CSV. Must have 'path' or 'File Path' column. Found columns: {list(df.columns)[:5]}..."
        )
    for col, default in [
        ("selected", True),
        ("scenes", "all"),
        ("tp_start", ""),
        ("tp_end", ""),
        ("channels", ""),
    ]:
        if col not in df.columns:
            df[col] = default
    # Ensure boolean columns are proper bools after CSV round-trip. astype(bool) would read the
    # string "False" as True and re-select a file the CSV deselected.
    for bool_col in ("selected", "valid"):
        if bool_col in df.columns:
            df[bool_col] = coerce_bool_series(df[bool_col])
    if "valid" not in df.columns:
        df["valid"] = df["path"].apply(lambda p: is_url_path(str(p)) or safe_path_exists(str(p)))
    # Save into the project, then load via the shared helper (which handles cache
    # clearing, dataset_paths, and param updates).
    paths_csv_dir.mkdir(parents=True, exist_ok=True)
    stem = f"file_list_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    for attempt in range(1000):
        new_csv_path = paths_csv_dir / (f"{stem}.csv" if attempt == 0 else f"{stem}_{attempt}.csv")
        try:
            # Exclusive creation: a list saved in the same second must not be overwritten.
            with open(new_csv_path, "x", encoding="utf-8", newline="") as handle:
                df.to_csv(handle, index=False)
            break
        except FileExistsError:
            continue
    else:
        raise ValueError(f"Could not find a free file name for {stem}.csv in {paths_csv_dir}")
    _load_file_list_csv_into_state(new_csv_path, show_feedback=False)
    return len(df), new_csv_path


def render_csv_mode(params: dict):
    """Render UI for CSV batch processing mode."""
    # Get paths_csv directory from project root
    project_root = Path(get_state("project_root", "project"))
    paths_csv_dir = project_root / "paths_csv"

    # Option 1: Browse existing CSV files in paths_csv folder
    st.markdown("**Load from paths_csv folder:**")
    from ..native_dialog import native_dialogs_available, pick_file, start_folder

    if native_dialogs_available(st.context.ip_address) and st.button(
        "Browse…",
        key="browse_file_list_native",
        icon=":material/folder_open:",
        help=f"Choose a file paths CSV in your system's file dialog, starting in {paths_csv_dir}",
    ):
        chosen = pick_file(start_folder(paths_csv_dir, project_root), "Choose a BFS2 file paths CSV")
        if chosen is not None:
            if chosen.parent.resolve() == paths_csv_dir.resolve():
                if _load_file_list_csv_into_state(chosen, show_feedback=True):
                    st.rerun()
            else:
                imported = None
                try:
                    imported = _import_file_list_df(pd.read_csv(chosen), paths_csv_dir)
                except ValueError as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Failed: {e}")
                if imported is not None:
                    count, saved = imported
                    # A toast survives the rerun that shows the table and lists the saved copy.
                    st.toast(f"Loaded {count} paths from {chosen.name}. Saved to {saved.name}")
                    st.rerun()
    existing_csvs = []
    if paths_csv_dir.exists():
        existing_csvs = sorted(paths_csv_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)

    if existing_csvs:
        csv_options = ["(Select a file)"] + [f.name for f in existing_csvs]
        saved_csv_basename = ""
        saved_csv_path = str(get_param(params, "file_list_csv", "") or "").strip()
        if saved_csv_path:
            saved_csv_basename = Path(saved_csv_path).name
        elif get_state("csv_filepath"):
            saved_csv_basename = Path(str(get_state("csv_filepath"))).name
        default_csv_index = csv_options.index(saved_csv_basename) if saved_csv_basename in csv_options else 0
        selected_csv = st.selectbox(
            "Select existing file paths CSV",
            options=csv_options,
            index=default_csv_index,
            key="browse_paths_csv",
            help=f"CSV files from {paths_csv_dir}",
        )
        if selected_csv != "(Select a file)":
            selected_path = paths_csv_dir / selected_csv
            if st.button("Load Selected CSV", key="load_selected_csv_btn") or pressed_by_assistant(
                "load_selected_csv_btn"
            ):
                if _load_file_list_csv_into_state(selected_path, show_feedback=True):
                    st.rerun()
    else:
        st.caption(f"No CSV files found in {paths_csv_dir}")

    st.markdown("---")
    st.markdown("**Or upload a new file paths CSV:**")

    # Option 2: Upload new CSV
    csv_file = st.file_uploader(
        "Upload CSV with file paths",
        type=["csv"],
        key="csv_uploader",
        help="CSV must have 'path' or 'File Path' column containing file paths to process",
    )

    if csv_file:
        upload_key = f"csv_{csv_file.name}_{csv_file.size}"
        if not get_state(upload_key):
            try:
                count, saved = _import_file_list_df(pd.read_csv(csv_file), paths_csv_dir)
                set_state(upload_key, True)
                st.success(f"Loaded {count} paths. Saved to {saved.name}")
            except ValueError as e:
                st.error(str(e))
                return
            except Exception as e:
                st.error(f"Failed: {e}")
                return

    dataset_df = get_state("dataset_paths")
    if dataset_df is not None and len(dataset_df) > 0:
        # Sync metadata-derived values (scene_index, scenes, tp, channels) for all files
        _sync_metadata_to_all_files(params)
        # Re-read in case sync modified it
        dataset_df = get_state("dataset_paths")
        render_file_table(dataset_df, params)


def render_file_table(df: pd.DataFrame, params: dict):
    """Render editable file table."""
    st.markdown("**Files:**")

    btn_cols = st.columns([1, 1, 1, 1, 1, 1])
    with btn_cols[0]:
        if st.button("Select All", key="sel_all") or pressed_by_assistant("sel_all"):
            df["selected"] = True
            set_state("dataset_paths", df)
            set_state("_scene_selected_changed_by_table", True)
            _bump_file_table_version()
            st.rerun()
    with btn_cols[1]:
        if st.button("Deselect All", key="desel_all") or pressed_by_assistant("desel_all"):
            df["selected"] = False
            set_state("dataset_paths", df)
            set_state("_scene_selected_changed_by_table", True)
            _bump_file_table_version()
            st.rerun()
    with btn_cols[2]:
        if st.button("Validate", key="validate") or pressed_by_assistant("validate"):
            df["valid"] = df["path"].apply(lambda p: is_url_path(str(p)) or safe_path_exists(str(p)))
            set_state("dataset_paths", df)
            st.rerun()
    with btn_cols[3]:
        crop_enabled = str(get_param(params, "crop_enabled", "false")).lower() == "true"
        if st.button(
            "Crop All",
            key="crop_all_btn",
            disabled=not crop_enabled,
            help="Calculate crop coordinates for all selected files (enable crop first)",
        ) or pressed_by_assistant("crop_all_btn", disabled=not crop_enabled):
            action_params = _sync_load_data_widget_params(save=True)
            # Re-assert CSV mode after batch sync (mirror keys may be stale)
            set_param("input_mode", "CSV File of Paths")
            _csv_fp = get_state("csv_filepath", "")
            if _csv_fp:
                set_param("raw", _csv_fp)
                set_param("file_list_csv", _csv_fp)
            action_params = get_params()
            calculate_crop_for_all_files(action_params)
            st.rerun()
    with btn_cols[4]:
        if st.button("Save CSV", key="file_table_save_csv_btn") or pressed_by_assistant("file_table_save_csv_btn"):
            # Save to {project_root}/paths_csv/ with datetime stamp (use cached project root)
            project_root = Path(get_state("project_root", "project"))
            paths_csv_dir = project_root / "paths_csv"
            paths_csv_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_path = paths_csv_dir / f"file_list_{timestamp}.csv"
            df.to_csv(csv_path, index=False)
            set_state("csv_filepath", str(csv_path))
            # Keep processing_parameters.csv consistent with the current
            # project_root and newly-saved file list.
            from ..params import ensure_project_dir_synced

            ensure_project_dir_synced(project_root, file_list_csv=csv_path)
            st.success(f"Saved to {csv_path.name}")

    # Display columns - include scene, br_path, and crop dimensions if present
    display_cols = ["selected", "path"]
    # Add scene column if present (for per-scene rows)
    if "scene_index" in df.columns:
        display_cols.append("scene_index")
    display_cols.extend(["scenes", "tp_start", "tp_end", "channels"])
    # Add br_path if present (for black reference path per file)
    if "br_path" in df.columns:
        display_cols.append("br_path")
    crop_cols = ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]
    for crop_col in crop_cols:
        if crop_col in df.columns:
            display_cols.append(crop_col)
    if "valid" in df.columns:
        display_cols.append("valid")
    display_df = df[[c for c in display_cols if c in df.columns]].copy()

    # Columns that are programmatically updated (crop coords, metadata) must
    # not be overwritten by stale data_editor widget state after st.rerun().
    disabled_cols = {"path", "valid", "scene_index"} | {c for c in crop_cols if c in df.columns}

    # Use a version counter as key so the widget resets when the table shape
    # changes (rows added/removed, columns added) but NOT on every data change.
    _table_version = get_state("file_table_version", 0)
    _shape_key = f"{len(display_df)}_{len(display_df.columns)}"

    edited_df = st.data_editor(
        display_df,
        key=f"file_table_v{_table_version}_{_shape_key}",
        width="stretch",
        height=min(250, 50 + 35 * len(display_df)),
        disabled=list(disabled_cols),
        column_config={
            "crop_z_min": st.column_config.NumberColumn("crop_z_min"),
            "crop_z_max": st.column_config.NumberColumn("crop_z_stop", help="Stop-exclusive Z bound"),
            "crop_y_min": st.column_config.NumberColumn("crop_y_min"),
            "crop_y_max": st.column_config.NumberColumn("crop_y_stop", help="Stop-exclusive Y bound"),
            "crop_x_min": st.column_config.NumberColumn("crop_x_min"),
            "crop_x_max": st.column_config.NumberColumn("crop_x_stop", help="Stop-exclusive X bound"),
            "tp_start": st.column_config.NumberColumn("tp_start"),
            "tp_end": st.column_config.NumberColumn("tp_end"),
        },
        hide_index=True,
    )

    # Sync user edits back to the dataframe, but ONLY for editable columns.
    # Disabled columns (crop coords, path, etc.) are updated programmatically
    # and must not be reverted by stale widget state.
    _selected_changed = False
    for col in edited_df.columns:
        if col in disabled_cols:
            continue
        if col in df.columns and not df[col].equals(edited_df[col]):
            df[col] = edited_df[col]
            set_state("dataset_paths", df)
            if col == "selected":
                _selected_changed = True
    # When 'selected' was edited in the table, bump the table version and
    # flag the scene selector so checkboxes sync, then save + rerun.
    if _selected_changed:
        set_state("_scene_selected_changed_by_table", True)
        _bump_file_table_version()
        csv_path = get_state("csv_filepath")
        if csv_path:
            df.to_csv(csv_path, index=False)
        st.rerun()

    total = len(df)
    selected = int(df["selected"].fillna(False).astype(bool).sum())
    valid = int(df["valid"].fillna(False).astype(bool).sum()) if "valid" in df.columns else total
    st.caption(f"{total} files | {selected} selected | {valid} valid")

    # File inspector with preview
    if selected > 0:
        st.markdown("---")
        valid_df, inspector_unverified = _inspector_rows(df)
        if inspector_unverified:
            # No selected file passed the on-disk existence check — e.g. a windows/UNC
            # (\\allen\...) file list opened where that share isn't mounted, a remote URL,
            # or a moved file. We fall back to the selected rows so params can still be
            # viewed/edited; say why. File reads still happen on demand (and may fail).
            st.warning(
                "None of the selected files could be verified on disk (network share "
                "not mounted here, remote path, or moved). Showing them anyway so you "
                "can review parameters — file reads/preview happen on demand and may fail."
            )
        if len(valid_df) > 0:
            # Build unique labels including scene for multi-scene files
            inspect_options = list(valid_df.index)
            inspect_labels = {}
            for idx, row in valid_df.iterrows():
                label = Path(row["path"]).name
                if "scene_index" in valid_df.columns and pd.notna(row.get("scene_index")):
                    label = f"{label} (S{int(row['scene_index'])})"
                inspect_labels[idx] = label

            # Split layout for file inspection
            left, right = st.columns([1, 1])

            with left:
                previous_selected_idx = get_state("csv_selected_idx")
                # Guard against stale session state from a previous file load
                # that had different row indices — prevents InvalidOptionValue crash.
                # Rather than deleting the key (which left the widget unset, U27),
                # snap it to the first valid option so the selectbox keeps a
                # usable default after the option set changes.
                if "inspect_sel" in st.session_state:
                    _resolved_sel = resolve_stale_selection(st.session_state["inspect_sel"], inspect_options)
                    if _resolved_sel is None:
                        del st.session_state["inspect_sel"]
                    else:
                        st.session_state["inspect_sel"] = _resolved_sel
                selected_idx = st.selectbox(
                    "Inspect",
                    inspect_options,
                    format_func=lambda i: inspect_labels.get(i, str(i)),
                    key="inspect_sel",
                )
                selected_path = valid_df.loc[selected_idx, "path"]
                selected_scene = (
                    int(valid_df.loc[selected_idx, "scene_index"])
                    if "scene_index" in valid_df.columns and pd.notna(valid_df.loc[selected_idx].get("scene_index"))
                    else 0
                )
                if selected_idx != previous_selected_idx:
                    set_state("csv_selected_idx", selected_idx)
                    set_state("csv_selected_path", selected_path)
                    set_state("csv_selected_scene", selected_scene)
                    # Clear caches only when actually switching files (not on initial load
                    # where previous_selected_idx is None — metadata was just loaded).
                    if previous_selected_idx is not None:
                        clear_file_caches()

                nd2_mode = get_state("nd2_reader_mode") or "nd2_direct"
                _metadata_debug(f"[metadata] file_table calling get_cached_metadata for {Path(selected_path).name}\n")
                with st.spinner(f"Reading metadata from {Path(selected_path).name}..."):
                    meta = get_cached_metadata(selected_path, nd2_mode, _current_tiff_layout_sig(selected_path))
                if meta:
                    set_state("bio_metadata", meta)

                    # Collect channel/voxel params derived from this file's
                    # metadata, then persist only the ones that actually changed
                    # in a single batched CSV write. Previously every field
                    # called set_param(save=True), firing one CSV write each on
                    # *every* rerun even when nothing changed — redundant disk
                    # I/O plus spurious save callbacks.
                    meta_updates: dict[str, str] = channel_metadata_updates(meta)
                    # Label-free virtual channel indices follow the new channel count.
                    if meta_updates and get_param(params, "lf_nuclei_channel_index", None) is not None:
                        _lf_nuclei, _lf_cell = label_free_channel_indices(int(meta_updates["channel_count"]))
                        meta_updates["lf_nuclei_channel_index"] = str(_lf_nuclei)
                        meta_updates["lf_cell_channel_index"] = str(_lf_cell)

                    # Voxel sizes follow the inspected row unless overridden. A row
                    # with no Z (a 2-D file) leaves Z alone: the project's 3-D files
                    # still need it (#789, #792).
                    meta_updates.update(voxel_param_updates(meta, params, clear_unknown=False))

                    # Diff against current params; persist only genuine changes.
                    _current_params = get_params()
                    changed_meta = {k: v for k, v in meta_updates.items() if str(_current_params.get(k, "")) != str(v)}
                    if changed_meta:
                        from ..params import batch_update_params

                        # Update session_state (+ string mirrors) without per-key
                        # CSV writes, then write all changes in one CSV write.
                        for k, v in changed_meta.items():
                            set_param(k, v, save=False)
                        batch_update_params(changed_meta, save=True)

                    # Scene selector for this file (per-file scene selection)
                    n_scenes = meta.get("num_scenes", 1)
                    if n_scenes > 1:
                        render_scene_selector_csv(df, selected_path, meta, params)

                    with st.expander("Metadata"):
                        st.json(meta)
                    render_processing_params(meta, params, selected_path)

                    render_crop_settings_csv(selected_path, params, meta, selected_scene)
                else:
                    # Metadata couldn't be read (unreadable path, unmounted share, an
                    # unsupported/remote file in this runtime, or a format whose reader
                    # plugin is not installed). Say so instead of leaving the inspector
                    # silently empty — the per-file widgets need metadata. A missing
                    # plugin is knowable, so name the install command for that case
                    # rather than blaming the path.
                    plugin_hint = missing_plugin_hint(selected_path)
                    if plugin_hint:
                        st.error(f"Cannot read `{Path(selected_path).name}`. {plugin_hint}")
                    else:
                        st.warning(
                            f"Could not read metadata from `{Path(selected_path).name}`. "
                            "The file may be on an unmounted share, moved, or unreadable in this "
                            "environment. Verify the path resolves here (use the linux/local file-list "
                            "variant if the app runs where those paths are mounted)."
                        )

            with right:
                if meta:
                    render_image_preview(selected_path, params, meta)

    st.markdown("---")
    if st.button("Save & Mark Complete", key="mark_complete", type="primary") or pressed_by_assistant("mark_complete"):
        # Re-sync channel metadata before saving. bio_metadata is one file of a
        # multi-file project, so a 2-D one must not clear the others' Z spacing.
        sync_metadata_to_params(clear_unknown=False)

        # Sync project_root from session state to params
        project_root = get_state("project_root", "project")
        set_param("project_root", str(project_root))

        # Batch-sync all widget values first (may collect stale mirrors for
        # input_mode / raw / file_list_csv since those widgets don't render
        # in CSV mode under those canonical keys).
        final_params = _sync_load_data_widget_params(save=True, backup=True)

        # Override input_mode / raw / file_list_csv AFTER the batch update
        # so these authoritative values aren't clobbered by stale session
        # state mirrors that _collect_from_session may have picked up.
        set_param("input_mode", "CSV File of Paths")
        csv_filepath = get_state("csv_filepath", "")
        if csv_filepath:
            set_param("raw", csv_filepath)
            set_param("file_list_csv", csv_filepath)
        final_params = get_params()

        # Auto-calculate crop for all files if crop is enabled
        crop_enabled = str(get_param(final_params, "crop_enabled", "false")).lower() == "true"
        if crop_enabled:
            dataset_df = get_state("dataset_paths")
            if dataset_df is not None and len(dataset_df) > 0:
                # Check if any selected files are missing crop coordinates
                selected_df = dataset_df[dataset_df["selected"].fillna(False).astype(bool)]
                needs_crop = False
                if "crop_z_min" not in dataset_df.columns:
                    needs_crop = True
                elif selected_df["crop_z_min"].isna().any():
                    needs_crop = True

                if needs_crop:
                    with st.spinner("Calculating crop for all files..."):
                        calculate_crop_for_all_files(final_params)

        # Fill in missing per-file columns with global defaults before saving
        dataset_df = get_state("dataset_paths")
        if dataset_df is not None and len(dataset_df) > 0:
            # Fill tp_start/tp_end from global tp_range
            tp_range = get_param(final_params, "tp_range", "")
            if tp_range and "tp_start" in dataset_df.columns:
                tp_s, tp_e = pd.NA, pd.NA
                if "-" in str(tp_range):
                    parts = str(tp_range).split("-")
                    try:
                        tp_s = int(parts[0].strip())
                        tp_e = int(parts[1].strip()) if len(parts) > 1 else tp_s
                    except ValueError:
                        pass
                else:
                    try:
                        tp_s = int(str(tp_range).strip())
                        tp_e = tp_s
                    except ValueError:
                        pass
                if pd.notna(tp_s):
                    dataset_df["tp_start"] = dataset_df["tp_start"].astype("Int64")
                    dataset_df["tp_end"] = dataset_df["tp_end"].astype("Int64")
                    dataset_df.loc[dataset_df["tp_start"].isna(), "tp_start"] = tp_s
                    dataset_df.loc[dataset_df["tp_end"].isna(), "tp_end"] = tp_e
                    _bump_file_table_version()

            set_state("dataset_paths", dataset_df)

            # Save the file list CSV with all per-file/per-scene data
            csv_path = get_state("csv_filepath")
            if csv_path:
                dataset_df.to_csv(csv_path, index=False)

        add_completed_stage("load_data")
        st.success("Parameters saved and Load Data stage complete")
