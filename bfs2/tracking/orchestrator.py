"""Tracking orchestrator for BFS 2.0 pipeline.

Coordinates tracking execution with file discovery, tracker initialization,
mask loading, and output saving. Follows the same pattern as bfs2/segmentation/orchestrator.py.

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 2446-2740 (process_position_group), 3160-3557 (main entry point)
"""

import json
import logging
import re
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.utils.gpu_scheduler import (
    GPUDeviceScheduler,
    autotune_gpu_slots_per_device,
    bind_gpu_device,
    format_gpu_runtime_summary,
    resolve_gpu_devices,
)
from bfs2.utils.path_utils import win_safe_path

from .file_utils import estimate_search_radius, find_mask_files, group_files_by_position_and_channel, load_single_mask
from .geff_export import write_geff
from .nucleus_tracker import NucleusTracker, extract_nuclei_from_mask
from .track_postprocessing import run_post_filter

logger = logging.getLogger(__name__)


def _tracked_mask_dtype(max_track_id: int) -> type[np.uint16] | type[np.uint32]:
    """Smallest unsigned dtype that stores ``max_track_id`` without wrapping.

    Tracked masks carry *track* ids, which keep growing over a long series, while
    ``NucleusTracker.build_tracked_mask`` returns uint32. A blanket uint16 cast
    therefore wraps every id above 65535 (65536 -> 0, 65537 -> 1), dropping objects
    to background and aliasing others onto an existing track.
    """
    return np.uint16 if max_track_id <= np.iinfo(np.uint16).max else np.uint32


def _coerce_bool(raw: object, default: bool = False) -> bool:
    """Coerce a param value (bool, or CSV/UI string) to bool.

    Shared so tests exercise the same coercion the orchestrator applies to
    string-valued CSV/UI flags. A missing or present-but-blank value falls back
    to ``default``.
    """
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    s = str(raw).strip().lower()
    if s == "":
        return default
    return s in ("true", "1", "yes")


def _resolve_post_filter_config(params: dict) -> tuple[bool, dict]:
    """Resolve the trajectory post-filter enable flag and its parameters.

    ``post_filter`` arrives as a CSV string once registered, and ``"False"`` is
    truthy — coerce it, or every project would run the post-filter.
    """

    def _num(key, default, cast):
        # Blank CSV cells (Excel edits) must fall back, not abort tracking.
        v = params.get(key, default)
        try:
            return cast(v) if str(v).strip() != "" else default
        except (TypeError, ValueError):
            return default

    enabled = _coerce_bool(params.get("post_filter", False))
    filter_params = {
        "batch_size": _num("post_filter_batch_size", 1000, int),
        "min_track_length_later": _num("post_filter_min_track_len", 10, int),
        "early_timepoint_threshold": _num("post_filter_early_tp", 10, int),
        "max_displacement_per_frame": _num("post_filter_max_dpf", 50.0, float),
        "max_total_displacement": _num("post_filter_max_total", 300.0, float),
        "max_area_cv": _num("post_filter_max_area_cv", 0.5, float),
        "max_displacement_cv": _num("post_filter_max_disp_cv", 1.0, float),
    }
    return enabled, filter_params


def _resolve_mask_flags(params: dict) -> tuple[bool, bool, bool]:
    """Resolve ``(save_tracked_masks, save_merged_masks, save_mitosis_masks)``.

    The debug exports (``_save_debug_masks``) read the written ``*_tracked.tif`` files,
    so a requested merged/mitosis export forces tracked-mask writing on — otherwise the
    export finds no files and produces only a warning.
    """
    save_merged = _coerce_bool(params.get("save_merged_masks", False))
    save_mitosis = _coerce_bool(params.get("save_mitosis_masks", False))
    save_tracked = _coerce_bool(params.get("save_tracked_masks", True), default=True)
    if save_merged or save_mitosis:
        save_tracked = True
    return save_tracked, save_merged, save_mitosis


# Check GPU availability. HAS_CUPY is the shared probe: cupy imports fine on a
# host with no usable device, and reporting "GPU Status: ENABLED" there is
# actively misleading when diagnosing a CPU fallback.
try:
    import cupy as cp

    from bfs2.utils.xp import HAS_CUPY as GPU_AVAILABLE

    GPU_INFO = {"available": GPU_AVAILABLE, "version": cp.__version__, "device_name": None, "memory_total": None}
    try:
        device = cp.cuda.Device()
        GPU_INFO["device_name"] = device.name.decode("utf-8") if isinstance(device.name, bytes) else str(device.name)
        mem_info = device.mem_info
        GPU_INFO["memory_total"] = mem_info[1] / 1e9  # Convert to GB
    except Exception:
        pass
except ImportError:
    GPU_AVAILABLE = False
    GPU_INFO = {"available": False}
    cp = None

# Try to import tifffile
try:
    import tifffile
except ImportError:
    tifffile = None
    logger.warning("tifffile not available, mask saving will fail")

# Try to import tqdm for progress bars
try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm not available
    def tqdm(iterable, **kwargs):
        return iterable


def _save_debug_masks(
    position_output_dir: Path,
    tracker,
    frame_stats: dict,
    save_merged: bool = False,
    save_mitosis: bool = False,
    debug_mode: bool = False,
) -> None:
    """Save isolated masks for merged objects and/or mitosis detections.

    Loads the already-saved tracked mask TIFFs from disk and writes subfolders
    containing only the flagged labels, suitable for napari inspection.
    """
    import re

    logger.info(f"Generating debug masks in {position_output_dir}")

    # Build timepoint -> tracked mask path lookup (match .tif and .tiff)
    tp_to_tracked: dict[int, Path] = {}
    for tracked_path in sorted(position_output_dir.glob("*_tracked.tif*")):
        m = re.search(r"_T(\d+)", tracked_path.stem)
        if m:
            tp_to_tracked[int(m.group(1))] = tracked_path

    if not tp_to_tracked:
        logger.warning(
            f"No tracked mask files found in {position_output_dir} "
            f"(files present: {[f.name for f in position_output_dir.iterdir() if f.suffix in ('.tif', '.tiff')][:5]})"
        )
        return

    logger.info(f"Found {len(tp_to_tracked)} tracked mask files for debug mask generation")

    # Build label_id -> track_id mapping per timepoint (tracked masks use track IDs)
    def _label_to_track_ids(tp: int, label_ids: set[int]) -> set[int]:
        nuclei = tracker.timepoint_nuclei.get(tp, [])
        result = set()
        for n in nuclei:
            if n.track_id is None:
                continue
            lid = n.label_id
            if lid is not None and int(lid) in label_ids:
                result.add(n.track_id)
        return result

    # --- Merged object masks ---
    if save_merged:
        merged_dir = position_output_dir / "merged_masks"
        merged_dir.mkdir(exist_ok=True)
        merged_count = 0
        skipped_no_ids = 0
        skipped_no_track = 0

        if not frame_stats:
            logger.warning(
                "frame_stats is empty — merged mask export requires frame statistics. "
                "This may indicate that tracking statistics computation failed earlier."
            )
        else:
            total_merged_tps = sum(1 for s in frame_stats.values() if s.get("merged_object_ids", ""))
            logger.info(
                f"Merged mask export: {total_merged_tps} timepoints with merged objects "
                f"out of {len(frame_stats)} total frames"
            )

            for tp, stats in sorted(frame_stats.items()):
                merged_ids_str = stats.get("merged_object_ids", "")
                if not merged_ids_str:
                    continue
                merged_labels = {int(x) for x in merged_ids_str.split(";") if x.strip()}
                if not merged_labels:
                    continue

                tracked_path = tp_to_tracked.get(tp)
                if tracked_path is None:
                    skipped_no_ids += 1
                    continue

                track_ids = _label_to_track_ids(tp, merged_labels)
                if not track_ids:
                    skipped_no_track += 1
                    logger.debug(f"T{tp}: merged labels {merged_labels} could not be mapped to track IDs")
                    continue

                try:
                    mask = tifffile.imread(str(tracked_path))
                    merged_mask = np.where(np.isin(mask, list(track_ids)), mask, 0)
                    merged_mask = merged_mask.astype(_tracked_mask_dtype(int(merged_mask.max())))
                    out_path = merged_dir / f"T{tp:03d}_merged.tif"
                    tifffile.imwrite(win_safe_path(out_path), merged_mask, compression="lzw")
                    merged_count += 1
                except Exception as e:
                    logger.warning(f"Failed to write merged mask for T{tp}: {e}")

        if skipped_no_track > 0:
            logger.warning(
                f"Merged masks: {skipped_no_track} timepoints skipped — label IDs could not be mapped to track IDs"
            )
        logger.info(f"Saved {merged_count} merged object masks to {merged_dir}")

    # --- Mitosis detection masks ---
    if save_mitosis:
        mitosis_dir = position_output_dir / "mitosis_masks"
        mitosis_dir.mkdir(exist_ok=True)
        mitosis_count = 0

        # Collect mitosis track IDs per timepoint (tracked masks use track IDs):
        #   Parent: nucleus with children_ids set (in the frame before division)
        #   Daughters: nuclei with parent_id set (in the frame of division)
        mitosis_track_ids_by_tp: dict[int, set[int]] = {}

        for _track_id, nuclei_list in tracker.tracks.items():
            for n in nuclei_list:
                if n.track_id is None:
                    continue
                if n.parent_id is not None:
                    mitosis_track_ids_by_tp.setdefault(n.timepoint, set()).add(n.track_id)
                if n.children_ids:
                    mitosis_track_ids_by_tp.setdefault(n.timepoint, set()).add(n.track_id)

        if not mitosis_track_ids_by_tp:
            logger.info(
                f"Mitosis masks: no division events detected in tracking data ({len(tracker.tracks)} tracks examined)"
            )
        else:
            logger.info(
                f"Mitosis mask export: {len(mitosis_track_ids_by_tp)} timepoints with "
                f"division events, {sum(len(v) for v in mitosis_track_ids_by_tp.values())} "
                f"total mitotic track IDs"
            )

        for tp in sorted(mitosis_track_ids_by_tp.keys()):
            track_ids = mitosis_track_ids_by_tp[tp]
            tracked_path = tp_to_tracked.get(tp)
            if tracked_path is None:
                continue

            try:
                mask = tifffile.imread(str(tracked_path))
                mitosis_mask = np.where(np.isin(mask, list(track_ids)), mask, 0)
                mitosis_mask = mitosis_mask.astype(_tracked_mask_dtype(int(mitosis_mask.max())))
                out_path = mitosis_dir / f"T{tp:03d}_mitosis.tif"
                tifffile.imwrite(win_safe_path(out_path), mitosis_mask, compression="lzw")
                mitosis_count += 1
            except Exception as e:
                logger.warning(f"Failed to write mitosis mask for T{tp}: {e}")

        logger.info(f"Saved {mitosis_count} mitosis detection masks to {mitosis_dir}")


def _resolve_search_radius(
    search_radius: float | str | None,
    mask_files: Sequence[str | Path],
) -> float:
    """Resolve tracking search radius, estimating from masks when set to ``auto``."""
    if search_radius is None or (isinstance(search_radius, str) and search_radius.lower() == "auto"):
        return estimate_search_radius([str(path) for path in mask_files], sample_size=5)
    return float(search_radius)


def _export_position_geff(
    json_path: Path,
    geff_path: Path,
    *,
    voxel_xy_um: float | None,
    voxel_z_um: float | None,
) -> str | None:
    """Export a tracked position's ``tracking_data.json`` to a geff store.

    The caller has explicitly opted into geff export, so a failure here is
    surfaced — logged at ERROR level and returned as a message — rather than
    swallowed. It is *returned* instead of raised so that a failed opt-in
    side-export does not discard the position's already-saved tracking outputs
    (masks + ``tracking_data.json``).

    Returns
    -------
    str or None
        ``None`` on success, otherwise a human-readable error message that has
        already been logged at ERROR level.
    """
    try:
        if not json_path.exists():
            raise FileNotFoundError(f"{json_path} was not written, so there is nothing to export")
        tracking_data = json.loads(json_path.read_text())
        write_geff(tracking_data, geff_path, voxel_xy_um=voxel_xy_um, voxel_z_um=voxel_z_um)
        return None
    except ImportError as e:
        msg = (
            f"geff export to {geff_path} failed: the 'geff' package is not installed ({e}). "
            "Install it with `pip install geff`."
        )
        logger.error(msg)
        return msg
    except Exception as e:
        msg = f"geff export to {geff_path} failed: {e}"
        logger.error(msg)
        logger.debug(traceback.format_exc())
        return msg


def _relabel_tracked_masks(
    position_output_dir: Path,
    remap: dict[int, int],
    affected_timepoints: set[int] | None = None,
) -> None:
    """Apply a ``{old_track_id: new_track_id}`` remap to the written ``*_tracked.tif`` masks.

    Tracked masks use track ids as labels and are written during the tracking loop, so a
    post-tracking continuation merge must relabel them here to stay consistent with the JSON.
    Only the merged labels change (a small LUT); other labels pass through unchanged.

    Each file is written to a temp sibling and atomically renamed, so a mid-loop failure
    leaves the original mask intact (never a partially written file that would desync from
    ``tracking_data.json``). When ``affected_timepoints`` is provided, only files whose
    ``_T<nnn>`` timepoint is in that set are touched — a continuation merge is localized, so
    the rest of a long series would be a no-op read/write.
    """
    if not remap or tifffile is None:
        return
    for tracked_path in sorted(position_output_dir.glob("*_tracked.tif*")):
        if affected_timepoints is not None:
            m_tp = re.search(r"_T(\d+)", tracked_path.stem)
            if m_tp and int(m_tp.group(1)) not in affected_timepoints:
                continue
        tmp_path = tracked_path.with_name(tracked_path.name + ".relabel.tmp")
        try:
            mask = tifffile.imread(win_safe_path(tracked_path))
            m = int(mask.max())
            lut = np.arange(m + 1, dtype=np.int64)
            for old, new in remap.items():
                if 0 < old <= m:
                    lut[old] = new
            relabeled = lut[mask]
            tifffile.imwrite(
                win_safe_path(tmp_path),
                relabeled.astype(_tracked_mask_dtype(int(relabeled.max()))),
                compression="lzw",
            )
            tmp_path.replace(tracked_path)  # atomic; original stays intact if imwrite failed
        except Exception as e:
            tmp_path.unlink(missing_ok=True)
            logger.warning(f"Failed to relabel tracked mask {tracked_path}: {e}")


def process_position_group(
    position_key: tuple[str, str],
    file_list: list[tuple[str, int]],
    output_dir: Path,
    params: dict[str, Any],
    progress_callback: Callable | None = None,
    output_callback: Callable | None = None,
    gpu_device: int | None = None,
) -> dict[str, Any]:
    """Process tracking for a single position/channel group.

    Loads masks sequentially, runs tracking frame-by-frame, and saves outputs.

    Parameters
    ----------
    position_key : Tuple[str, str]
        (position, channel) identifier tuple.
    file_list : List[Tuple[str, int]]
        List of (file_path, timepoint) tuples sorted by timepoint.
    output_dir : Path
        Base output directory for tracked results.
    params : Dict[str, Any]
        Tracking parameters (search_radius, gap_closing, etc.).
    progress_callback : Optional[Callable], optional
        Progress callback: callback(current, total, message).
    output_callback : Optional[Callable], optional
        Output callback for logging: callback(message).

    Returns
    -------
    dict
        Result dictionary with 'position', 'channel', 'stats', 'files_processed'.

    Notes
    -----
    Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
    Lines: 2446-2740
    """
    position, channel = position_key
    logger.info(f"Processing position {position}, channel {channel} with {len(file_list)} files")

    if output_callback:
        try:
            output_callback(f"Processing {position}_{channel}: {len(file_list)} files")
        except Exception:
            pass

    # Extract parameters
    search_radius = _resolve_search_radius(params.get("search_radius", 20.0), [fp for fp, _ in file_list])
    params["search_radius"] = search_radius
    # Accept the CSV/UI spelling `track_method` as an alias for `tracking_method`
    # (T4): the CSV column is `track_method` while the orchestrator/tracker use
    # `tracking_method`, so an unmapped CSV value was silently ignored.
    tracking_method = params.get("tracking_method", params.get("track_method", "overlap"))
    # M-TRK4: the UI/CSV persist the prefixed keys `track_gap_closing` /
    # `track_max_gap`, while this consumer reads the un-prefixed `gap_closing` /
    # `max_gap_length`. Accept the prefixed UI spellings as aliases (after the
    # request-derived un-prefixed keys) so the UI toggle/value reaches the tracker.
    gap_closing_raw = params.get("gap_closing", params.get("track_gap_closing", True))
    gap_closing = (
        str(gap_closing_raw).strip().lower() in ("true", "1", "yes")
        if not isinstance(gap_closing_raw, bool)
        else gap_closing_raw
    )
    max_gap_length = int(params.get("max_gap_length", params.get("gap_frames", params.get("track_max_gap", 3))))
    global_window = int(params.get("global_window", 6))
    max_jump_factor = params.get("max_jump_factor", 1.8)
    max_z_step_raw = params.get("max_z_step", None)
    # Hard-require z_scale — wrong values silently corrupt tracking. Centralized
    # resolver raises ValueError with actionable text when sampling is undefined.
    from bfs2.config.voxel_sampling import resolve_anisotropy_ratio

    z_scale_raw = params.get("z_scale")
    if z_scale_raw not in (None, "", "None"):
        try:
            z_scale = float(z_scale_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid z_scale={z_scale_raw!r}. Set z_scale to a numeric value "
                "(= voxel_z_um / voxel_xy_um) in processing_parameters.csv."
            ) from exc
    else:
        z_scale = resolve_anisotropy_ratio(params)

    # Convert max_z_step from micrometers to voxels if voxel_z_um is available
    max_z_step = None
    if max_z_step_raw not in (None, ""):
        try:
            max_z_step_um = float(str(max_z_step_raw).strip())
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid max_z_step={max_z_step_raw!r}. Set track_max_z_step to a numeric value in µm."
            ) from exc

        voxel_z_um_raw = params.get("voxel_z_um", None)
        try:
            voxel_z_um = float(str(voxel_z_um_raw).strip()) if voxel_z_um_raw not in (None, "") else None
        except (TypeError, ValueError):
            voxel_z_um = None

        logger.info(f"max_z_step conversion: raw={max_z_step_raw}, voxel_z_um={voxel_z_um_raw!r}")
        if voxel_z_um is not None and voxel_z_um > 0:
            max_z_step = max_z_step_um / voxel_z_um
            logger.info(f"max_z_step: {max_z_step_raw}µm / {voxel_z_um}µm/voxel = {max_z_step:.1f} voxels")
        else:
            # Fallback: treat as voxels (legacy behavior)
            max_z_step = max_z_step_um
            logger.warning(
                f"max_z_step={max_z_step_raw} used as voxels (voxel_z_um not set or invalid). "
                "Set voxel_z_um for physical-units consistency."
            )
    dist_weight_in_cost = params.get("dist_weight_in_cost", 0.03)
    min_overlap_fraction = params.get("min_overlap_fraction", 0.05)
    size_weight = float(params.get("size_weight", 0.2))
    motion_weight = float(params.get("motion_weight", 0.0))
    # T2: the API/UI pass division control as `allow_division` (UI key
    # `track_allow_division`), but the orchestrator historically only read
    # `enable_mitosis`, so `track_allow_division=False` had no effect. Honor
    # `enable_mitosis` first, then fall back to the division-control aliases.
    enable_mitosis_raw = params.get("enable_mitosis")
    if enable_mitosis_raw in (None, ""):
        enable_mitosis_raw = params.get("allow_division", params.get("track_allow_division", True))
    # CSV/UI values arrive as strings, so "False"/"0" must not stay truthy.
    enable_mitosis = (
        str(enable_mitosis_raw).lower() in ("true", "1", "yes")
        if not isinstance(enable_mitosis_raw, bool)
        else enable_mitosis_raw
    )
    # The UI/CSV persist these as `track_mitosis_*` / `track_daughter_*` keys;
    # accept both like `track_gap_closing`/`track_max_gap` above so user-tuned
    # mitosis values don't silently fall back to defaults.
    mitosis_cost_threshold = float(
        params.get("mitosis_cost_threshold", params.get("track_mitosis_cost_threshold", 0.7))
    )
    mitosis_volume_percentile = float(
        params.get("mitosis_volume_percentile", params.get("track_mitosis_volume_percentile", 25.0))
    )
    daughter_max_distance_factor = float(
        params.get("daughter_max_distance_factor", params.get("track_daughter_max_distance_factor", 2.0))
    )
    daughter_volume_ratio_max = float(
        params.get("daughter_volume_ratio_max", params.get("track_daughter_volume_ratio_max", 3.0))
    )
    min_track_length_for_mitosis = int(
        params.get("min_track_length_for_mitosis", params.get("track_min_track_length_for_mitosis", 3))
    )
    min_volume_um3 = float(params.get("min_volume_um3", 0.0))

    # Optional per-link diagnostics dump (track_link_diagnostics.parquet). Off by
    # default; CSV/UI values arrive as strings, so coerce. No tracking behavior
    # change when False (the tracker never builds a collector).
    dump_diagnostics_raw = params.get("track_dump_diagnostics", params.get("dump_diagnostics", False))
    dump_diagnostics = (
        str(dump_diagnostics_raw).strip().lower() in ("true", "1", "yes")
        if not isinstance(dump_diagnostics_raw, bool)
        else dump_diagnostics_raw
    )

    # Build voxel_size tuple for volume conversion
    voxel_xy_raw = params.get("voxel_xy_um", None)
    voxel_z_raw_for_vol = params.get("voxel_z_um", None)
    if voxel_xy_raw is not None and voxel_z_raw_for_vol is not None:
        tracking_voxel_size = (float(voxel_z_raw_for_vol), float(voxel_xy_raw), float(voxel_xy_raw))
    else:
        tracking_voxel_size = (1.0, 1.0, 1.0)

    # Post-processing options. Registry defaults: split_on_outlier_step=True,
    # outlier_k_sigma=3.0 (api.py forwards the request fields under these keys).
    # CSV/UI values may arrive as strings ("True"/"3.0"), so coerce explicitly.
    split_on_outlier_raw = params.get("split_on_outlier_step", True)
    split_on_outlier = (
        str(split_on_outlier_raw).strip().lower() in ("true", "1", "yes")
        if not isinstance(split_on_outlier_raw, bool)
        else split_on_outlier_raw
    )
    outlier_k_sigma = float(params.get("outlier_k_sigma", 3.0))
    post_filter, post_filter_params = _resolve_post_filter_config(params)

    # WPS-H7 track quality post-filters (10 keys forwarded end-to-end but, until
    # now, dropped by every tracking consumer). Read empty-safe + coerced; each
    # gate is a NO-OP at its disabled sentinel (see filter_tracks_by_rules), so
    # with the registry defaults flipped to disabled the block leaves scientific
    # output unchanged unless a scientist opts in.
    def _flt_int(key: str, default: int) -> int:
        v = params.get(key, default)
        try:
            return int(v) if str(v).strip() != "" else default
        except (TypeError, ValueError):
            return default

    def _flt_float(key: str, default: float) -> float:
        v = params.get(key, default)
        try:
            return float(v) if str(v).strip() != "" else default
        except (TypeError, ValueError):
            return default

    def _flt_bool(key: str, default: bool) -> bool:
        v = params.get(key, default)
        if isinstance(v, bool):
            return v
        return str(v).strip().lower() in ("true", "1", "yes")

    flt_min_len = _flt_int("min_track_length", 1)
    flt_max_len = _flt_int("max_track_length", 0)
    flt_min_disp = _flt_float("min_displacement", 0.0)
    flt_max_disp = _flt_float("max_displacement_filter", 0.0)
    flt_start_before = _flt_int("must_start_before", 0)
    flt_end_after = _flt_int("must_end_after", 0)
    flt_gap_frac = _flt_float("max_gap_fraction", 1.0)
    flt_remove_edge = _flt_bool("remove_edge", False)
    flt_remove_incomplete = _flt_bool("remove_incomplete", False)
    flt_remove_div = _flt_bool("remove_division_artifacts", False)
    any_filter_enabled = (
        flt_min_len > 1
        or flt_max_len > 0
        or flt_min_disp > 0.0
        or flt_max_disp > 0.0
        or flt_start_before > 0
        or flt_end_after > 0
        or (0.0 <= flt_gap_frac < 1.0)
        or flt_remove_edge
        or flt_remove_incomplete
        or flt_remove_div
    )

    write_outputs = params.get("write_outputs", True)
    # Per-timepoint tracked-mask TIFFs are large (label volumes) and dominate I/O on
    # slow/networked filesystems. On by default (many downstream steps + the GUI need
    # them); set save_tracked_masks=False for fast param-tuning iterations where only
    # the lineage (tracking_data.json / geff) is needed.
    # Resolve mask-output flags before the tracking loop that writes the *_tracked.tif
    # files. A requested merged/mitosis debug export forces tracked-mask writing on (the
    # debug export reads those files), else it would silently produce nothing.
    save_tracked_masks, save_merged_masks, save_mitosis_masks = _resolve_mask_flags(params)
    # M-TRK3: the UI persists `track_debug` (canonical UI key) but this consumer
    # reads `debug_mode`. Accept `track_debug` as an alias so the UI toggle reaches
    # the orchestrator. CSV values arrive as strings, so coerce "False"/"0".
    debug_mode = _coerce_bool(params.get("debug_mode", params.get("track_debug", False)))

    if gpu_device is None:
        use_gpu = bool(params.get("use_gpu", True))
        resolved = resolve_gpu_devices(
            params.get("gpu_devices", params.get("gpu_device", "0")),
            fallback=int(params.get("gpu_device", 0)),
            use_gpu=use_gpu,
        )
        gpu_device = resolved[0] if use_gpu and resolved else None

    logger.info(f"Tracking group {position}_{channel} assigned gpu_device={gpu_device}")

    # Initialize tracker
    with bind_gpu_device(gpu_device):
        # Opt-in orthogonal phenotype validation of divisions (WS1 Tier 1): load the
        # classifier predictions into a (timepoint, label_id)->(class, conf) lookup so a
        # candidate parent's pre-division phenotype can soften/tighten the mitosis volume
        # gates. Off (or no predictions) → None → detect_mitosis_by_volume is unchanged.
        predictions_by_obj = None
        if str(params.get("mitosis_phenotype_validation", False)).strip().lower() in ("true", "1", "yes"):
            pred_path = params.get("mitosis_phenotype_predictions") or params.get("phenotype_split_predictions")
            if pred_path:
                try:
                    from .phenotype_gate import predictions_by_obj_from_dataframe
                    from .phenotype_splitter import load_predictions

                    predictions_by_obj = predictions_by_obj_from_dataframe(load_predictions(pred_path)) or None
                    if predictions_by_obj:
                        logger.info(
                            f"Mitosis phenotype validation: loaded {len(predictions_by_obj)} phenotype predictions"
                        )
                except Exception as e:
                    logger.warning(
                        f"Mitosis phenotype validation: could not load predictions ({e}); using volume-only gates"
                    )
            else:
                logger.warning("mitosis_phenotype_validation enabled but no predictions path provided")

        tracker = NucleusTracker(
            search_radius=search_radius,
            cost_weights=[0.7, 0.2, 0.1],  # Default weights
            enable_mitosis=enable_mitosis,
            enable_gap_closing=gap_closing,
            max_gap_length=max_gap_length,
            matcher=tracking_method,
            global_window=global_window,
            max_jump_factor=max_jump_factor,
            max_z_step=max_z_step,
            z_scale=z_scale,
            dist_weight_in_cost=dist_weight_in_cost,
            min_overlap_fraction=min_overlap_fraction,
            size_weight=size_weight,
            motion_weight=motion_weight,
            mitosis_cost_threshold=mitosis_cost_threshold,
            mitosis_volume_percentile=mitosis_volume_percentile,
            daughter_max_distance_factor=daughter_max_distance_factor,
            daughter_volume_ratio_max=daughter_volume_ratio_max,
            min_track_length_for_mitosis=min_track_length_for_mitosis,
            dump_diagnostics=dump_diagnostics,
            predictions_by_obj=predictions_by_obj,
        )

    # Determine output directory structure
    # Check if we should use single-channel mode (omit _C# suffix)
    single_channel = params.get("single_channel", False)

    import re

    # Check if output_dir already contains scene identifier (_S#)
    has_scene_id = re.search(r"_S\d+", output_dir.name) is not None

    if has_scene_id:
        # output_dir already has scene info (e.g., .../3500006256_S0_tracked)
        # Write directly to it without creating another subdirectory
        position_output_dir = output_dir
    elif single_channel:
        # Single channel mode: use position only (no channel suffix)
        position_output_dir = output_dir / position
    else:
        # Multi-channel mode: create position_channel subdirectory
        position_output_dir = output_dir / f"{position}_{channel}"

    if write_outputs:
        position_output_dir.mkdir(parents=True, exist_ok=True)

    # Process files in timepoint order
    total_files = len(file_list)
    saved_timepoints = set()  # Track which timepoints have been saved

    # Async tracked-mask writer: the per-timepoint label masks are large and their
    # compress+write dominates wall-time. Writing them on a background thread pool
    # overlaps the write with the next frame's tracking compute (different frames
    # written concurrently). Drained + errors surfaced right after the loop, before
    # any step reads the masks back (debug masks / geff). None when masks are skipped.
    mask_writer = None
    if write_outputs and save_tracked_masks and tifffile is not None:
        from bfs2.utils.tiff_writer import AsyncTiffWriter

        mask_writer = AsyncTiffWriter(
            max_workers=int(params.get("mask_writer_workers", 4)),
            compression=str(params.get("mask_compression", "zstd")),
        )
    mask_writer_failed = False

    def _submit_tracked_mask(path, arr, tp_commit: int) -> None:
        """Queue a tracked-mask write, handling a writer failure at the batch level.

        ``AsyncTiffWriter.write`` re-raises a *prior* background error on the next
        call, so a single failed mask would otherwise repeat as a misleading
        per-timepoint warning for every remaining frame. On the first failure,
        surface it once and stop submitting; ``close()`` still drains the rest.
        """
        nonlocal mask_writer_failed
        if mask_writer is None or mask_writer_failed:
            return
        try:
            mask_writer.write(path, arr)
            saved_timepoints.add(tp_commit)
            if debug_mode:
                logger.debug(f"Queued tracked mask: {path}")
        except Exception as e:
            mask_writer_failed = True
            logger.error(
                f"Async tracked-mask writer failed for {position}_{channel}; "
                f"stopping further mask writes for this position: {e}"
            )

    # Timepoints whose processing raised. A per-timepoint failure must not be
    # invisible: it silently drops that frame's nuclei from the whole result
    # while the position still reported every file as processed.
    failed_timepoints: list[int] = []

    for i, (file_path, timepoint) in enumerate(file_list):
        if progress_callback:
            try:
                progress_callback(i + 1, total_files, f"{position}_{channel}_T{timepoint:03d}")
            except Exception:
                pass

        try:
            # Load mask
            mask = load_single_mask(file_path, debug_mode=debug_mode)
            if mask is None:
                # Counts as a failed timepoint: its nuclei are missing from the
                # result exactly as if processing had raised.
                failed_timepoints.append(timepoint)
                logger.warning(f"Skipping timepoint {timepoint}: failed to load mask")
                continue

            # Extract nuclei, then run tracker operations on the assigned GPU.
            nuclei = extract_nuclei_from_mask(
                mask, timepoint, voxel_size=tracking_voxel_size, min_volume_um3=min_volume_um3
            )
            with bind_gpu_device(gpu_device):
                tracker.add_timepoint(timepoint, nuclei, mask)
                committed_tps = tracker.track_timepoint(timepoint)

            # Save committed frames
            for tp_commit in committed_tps:
                # Get committed mask from tracker cache or reload
                commit_mask = tracker.timepoint_masks.get(tp_commit, None)
                if commit_mask is None:
                    if tp_commit == timepoint:
                        commit_mask = mask
                    else:
                        try:
                            commit_path = next(fp for fp, tp in file_list if tp == tp_commit)
                            commit_mask = load_single_mask(commit_path)
                        except Exception:
                            commit_mask = mask

                # Build tracked mask with track IDs
                if commit_mask is not None:
                    with bind_gpu_device(gpu_device):
                        tracked_mask = tracker.build_tracked_mask(tp_commit, commit_mask)

                    if write_outputs and save_tracked_masks and tracked_mask is not None and tifffile is not None:
                        # Generate output filename
                        try:
                            commit_path = next(fp for fp, tp in file_list if tp == tp_commit)
                        except Exception:
                            commit_path = file_path

                        base_name = Path(commit_path).stem
                        # Remove _cp_masks suffix and add _tracked
                        if base_name.endswith("_cp_masks"):
                            tracked_base_name = base_name[:-9] + "_tracked"
                        else:
                            tracked_base_name = base_name + "_tracked"

                        tracked_mask_path = position_output_dir / f"{tracked_base_name}.tif"

                        # Save tracked mask (async: submitted to the background writer)
                        _submit_tracked_mask(
                            win_safe_path(tracked_mask_path),
                            tracked_mask.astype(_tracked_mask_dtype(int(tracked_mask.max()))),
                            tp_commit,
                        )

            # Clean up mask to save memory
            del mask

        except Exception as exc:
            failed_timepoints.append(timepoint)
            logger.error(
                f"Exception while processing timepoint {timepoint} for {position}_{channel}: "
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            )

    # Flush any remaining uncommitted frames (global window mode only)
    if global_window > 0 and hasattr(tracker, "window_timepoints"):
        try:
            while len(tracker.window_timepoints) > 0:
                if len(tracker.window_timepoints) >= 2:
                    with bind_gpu_device(gpu_device):
                        committed_tps = tracker._optimize_window_and_commit_first()
                else:
                    # Final frame: just commit it
                    last_tp = tracker.window_timepoints.popleft()
                    committed_tps = [last_tp]

                for tp_commit in committed_tps:
                    try:
                        commit_path = next(fp for fp, tp in file_list if tp == tp_commit)
                        commit_mask = load_single_mask(commit_path)
                    except Exception:
                        commit_path = file_list[0][0]
                        commit_mask = load_single_mask(commit_path)

                    if commit_mask is not None:
                        with bind_gpu_device(gpu_device):
                            tracked_mask = tracker.build_tracked_mask(tp_commit, commit_mask)

                        if write_outputs and save_tracked_masks and tracked_mask is not None and tifffile is not None:
                            base_name = Path(commit_path).stem
                            if base_name.endswith("_cp_masks"):
                                tracked_base_name = base_name[:-9] + "_tracked"
                            else:
                                tracked_base_name = base_name + "_tracked"

                            tracked_mask_path = position_output_dir / f"{tracked_base_name}.tif"

                            _submit_tracked_mask(
                                win_safe_path(tracked_mask_path),
                                tracked_mask.astype(_tracked_mask_dtype(int(tracked_mask.max()))),
                                tp_commit,
                            )
        except Exception as e:
            # Anything still queued in the window was never committed or
            # written. Record it, or those trailing frames are silently absent
            # from the result while the position reports complete.
            remaining = list(getattr(tracker, "window_timepoints", None) or [])
            failed_timepoints.extend(tp for tp in remaining if tp not in failed_timepoints)
            logger.warning(
                f"Error while flushing global window: {e}"
                + (f" ({len(remaining)} un-flushed timepoint(s) recorded as failed)" if remaining else "")
            )
            if debug_mode:
                logger.debug(traceback.format_exc())

    # Drain the async tracked-mask writer: all per-timepoint masks have been
    # submitted, so block until they are on disk before any step reads them back
    # (continuation relabel, debug-mask export). close() re-raises the first
    # background write failure. If a write failed mid-loop or draining fails, the
    # *_tracked.tif series is partial — record that so the steps that read the masks
    # back can skip rather than operate on incomplete data. (The loop and flush are
    # each fully try-guarded, so this drain always runs and the writer never leaks.)
    tracked_masks_complete = not mask_writer_failed
    if mask_writer is not None:
        try:
            mask_writer.close()
        except Exception as e:
            tracked_masks_complete = False
            logger.error(f"Tracked-mask writing failed while draining the writer: {e}")

    # Optional: write the per-link diagnostics dump (track_link_diagnostics.parquet)
    # alongside the tracked masks. No-op unless track_dump_diagnostics is on; it
    # captures the raw tracking-phase link decisions (before post-processing).
    if write_outputs and dump_diagnostics:
        try:
            tracker.write_diagnostics_dump(position_output_dir)
        except Exception as e:
            logger.warning(f"Failed to write tracking diagnostics dump: {e}")
            if debug_mode:
                logger.debug(traceback.format_exc())

    # NOTE: tracking data (JSON/pickle) is saved AFTER statistics computation
    # so that trajectory fields are populated (not null)

    # Optional post-processing: split on outlier steps
    if write_outputs and split_on_outlier:
        try:
            num_splits = tracker.split_on_outlier_step(k_sigma=outlier_k_sigma)
            if num_splits > 0:
                logger.info(f"Outlier splitting created {num_splits} new track segments")
        except Exception as e:
            logger.warning(f"Outlier splitting failed: {e}")
            if debug_mode:
                logger.debug(traceback.format_exc())

    # Optional post-processing: split on phenotype transitions
    phenotype_split = params.get("phenotype_split", False)
    if write_outputs and phenotype_split:
        try:
            import pandas as pd

            from .phenotype_splitter import load_predictions

            pred_path = params.get("phenotype_split_predictions", None)
            if pred_path:
                predictions_df = load_predictions(pred_path)
                transitions_str = params.get("phenotype_split_transitions", "")
                split_transitions = _parse_transition_string(transitions_str) if transitions_str else None
                min_conf = float(params.get("phenotype_split_confidence", 0.5))

                num_splits = tracker.split_on_phenotype(
                    predictions_df=predictions_df,
                    split_transitions=split_transitions,
                    min_confidence=min_conf,
                    scene_id=position_output_dir.name,
                )
                if num_splits > 0:
                    logger.info(f"Phenotype split {num_splits} tracks")
            else:
                logger.warning("phenotype_split enabled but no predictions path provided")
        except Exception as e:
            logger.warning(f"Phenotype splitting failed: {e}")
            if debug_mode:
                logger.debug(traceback.format_exc())

    # Post-tracking mitosis cleanup
    if enable_mitosis:
        try:
            from .track_postprocessing import clean_mitotic_lineages

            cleanup_stats = clean_mitotic_lineages(
                tracks_dict=tracker.tracks,
                min_daughter_track_length=int(params.get("min_daughter_track_length", 2)),
                max_daughters_per_parent=2,
                min_daughter_volume_um3=min_volume_um3,
            )
            if any(v > 0 for v in cleanup_stats.values()):
                logger.info(f"Mitosis cleanup: {cleanup_stats}")
        except Exception as e:
            logger.warning(f"Mitosis cleanup failed: {e}")
            if debug_mode:
                logger.debug(traceback.format_exc())

    # WPS-H7: track quality post-filters. Runs AFTER mitosis cleanup (so the
    # division-artifact gate sees the cleaned lineage) and BEFORE statistics are
    # computed (so stats/tracking_data.json reflect the filtered set). NOTE: the
    # per-timepoint tracked-mask TIFFs were already written earlier in this loop,
    # so they are NOT retroactively filtered — this affects analysis tables only.
    # The whole block is skipped unless at least one gate is enabled, so it is a
    # true no-op at disabled defaults.
    if write_outputs and any_filter_enabled and tracker.tracks:
        try:
            from .track_postprocessing import filter_tracks_by_rules

            try:
                _probe = load_single_mask(file_list[0][0], debug_mode=debug_mode)
                image_shape = tuple(_probe.shape) if _probe is not None else (1, 1, 1)
                del _probe
            except Exception:
                image_shape = (1, 1, 1)
            n_timepoints = len({tp for _, tp in file_list})
            before_n = len(tracker.tracks)
            kept, removed_counts = filter_tracks_by_rules(
                tracker.tracks,
                image_shape=image_shape,
                min_track_length=flt_min_len,
                max_track_length=flt_max_len,
                min_displacement=flt_min_disp,
                max_displacement=flt_max_disp,
                must_start_before=flt_start_before,
                must_end_after=flt_end_after,
                max_gap_fraction=flt_gap_frac,
                remove_edge=flt_remove_edge,
                remove_incomplete=flt_remove_incomplete,
                remove_division_artifacts=flt_remove_div,
                n_timepoints=n_timepoints,
            )
            tracker.tracks = kept
            logger.info(f"Track post-filter: kept {len(kept)}/{before_n} tracks; removed={removed_counts}")
        except Exception as e:
            logger.warning(f"Track post-filter failed: {e}")
            if debug_mode:
                logger.debug(traceback.format_exc())

    # Get statistics
    stats = tracker.get_tracking_statistics()

    # Compute and save CellProfiler-compatible tracking statistics (GPU-optimized)
    frame_stats: dict = {}
    if write_outputs:
        try:
            import pandas as pd

            from .tracking_statistics import (
                compute_frame_statistics_gpu,
                compute_track_statistics_gpu,
                generate_statistics_dataframe,
            )

            # Determine voxel spacing for statistics
            physical_units = params.get("physical_units", False)
            if isinstance(physical_units, str):
                physical_units = physical_units.lower() in ("true", "1", "yes")
            if physical_units:
                voxel_xy_raw = params.get("voxel_xy_um", None)
                voxel_z_raw = params.get("voxel_z_um", None)
                if voxel_xy_raw is not None and voxel_z_raw is not None:
                    voxel_xy = float(voxel_xy_raw)
                    voxel_z = float(voxel_z_raw)
                    spacing_zyx = (voxel_z, voxel_xy, voxel_xy)
                    stats_units = "um"
                else:
                    logger.warning("physical_units=True but voxel spacing not set — falling back to voxel units")
                    spacing_zyx = (1.0, 1.0, 1.0)
                    stats_units = "voxel"
            else:
                spacing_zyx = (1.0, 1.0, 1.0)
                stats_units = "voxel"

            # GPU-optimized batch computation
            with bind_gpu_device(gpu_device):
                track_stats = compute_track_statistics_gpu(tracker.tracks, use_gpu=True, spacing_zyx=spacing_zyx)
                frame_stats = compute_frame_statistics_gpu(tracker.tracks, tracker.timepoint_nuclei, use_gpu=True)

            # Generate DataFrames
            position_key_str = f"{position}_{channel}"
            tracking_df = generate_statistics_dataframe(track_stats, position_id=position_key_str, units=stats_units)

            if not tracking_df.empty:
                stats_path = position_output_dir / "tracking_statistics.csv"
                tracking_df.to_csv(win_safe_path(stats_path), index=False)
                logger.info(f"Saved tracking statistics ({len(tracking_df)} rows): {stats_path}")

            # Frame statistics
            if frame_stats:
                # Strip internal-only fields before writing CSV
                frame_rows = []
                for v in frame_stats.values():
                    row = {k: val for k, val in v.items() if k != "merged_object_ratios"}
                    row["position"] = position_key_str
                    frame_rows.append(row)
                frame_df = pd.DataFrame(frame_rows)
                frame_path = position_output_dir / "frame_statistics.csv"
                frame_df.to_csv(win_safe_path(frame_path), index=False)
                logger.info(f"Saved frame statistics: {frame_path}")

        except Exception as e:
            logger.warning(f"Failed to compute tracking statistics: {e}")
            logger.debug(traceback.format_exc())

    # Optional continuation-relabel merge: collapse the single-child track relabels the
    # division detector emitted (fragmentation) back into one track, then relabel the
    # already-written *_tracked.tif masks so JSON, masks, and geff stay consistent. Runs
    # before the debug masks + save_tracking_data below.
    merge_cont_raw = params.get("track_merge_continuations", False)
    merge_continuations = (
        str(merge_cont_raw).strip().lower() in ("true", "1", "yes")
        if not isinstance(merge_cont_raw, bool)
        else merge_cont_raw
    )
    if merge_continuations:
        try:
            remap = tracker.merge_continuation_relabels(
                max_gap=int(params.get("track_continuation_max_gap", 2)),
                ratio_lo=float(params.get("track_continuation_ratio_lo", 0.7)),
                ratio_hi=float(params.get("track_continuation_ratio_hi", 1.4)),
                max_dist_um=float(params.get("track_continuation_max_dist_um", 15.0)),
                voxel_um=float(voxel_xy_raw) if voxel_xy_raw not in (None, "") else 0.145,
                voxel_z_um=(float(params.get("voxel_z_um")) if params.get("voxel_z_um") not in (None, "") else None),
            )
            if remap and write_outputs and tifffile is not None:
                if tracked_masks_complete:
                    _relabel_tracked_masks(
                        position_output_dir, remap, affected_timepoints=tracker.last_continuation_timepoints
                    )
                else:
                    logger.warning(
                        "Skipping continuation-relabel of tracked masks: the *_tracked.tif "
                        "series is incomplete (async writer reported a failure)."
                    )
        except Exception as e:
            logger.warning(f"Continuation-relabel merge failed: {e}")
            logger.debug(traceback.format_exc())

    # Optional: save debug masks for merged objects and mitosis detections.
    # save_merged_masks / save_mitosis_masks were resolved (and forced tracked-mask
    # writing) earlier, before the tracking loop.
    logger.info(
        f"Debug masks: save_merged={save_merged_masks}, save_mitosis={save_mitosis_masks}, "
        f"write_outputs={write_outputs}, frame_stats_keys={len(frame_stats)}, "
        f"tifffile={'yes' if tifffile is not None else 'no'}"
    )
    if write_outputs and (save_merged_masks or save_mitosis_masks) and tifffile is not None and tracked_masks_complete:
        try:
            _save_debug_masks(
                position_output_dir=position_output_dir,
                tracker=tracker,
                frame_stats=frame_stats,
                save_merged=save_merged_masks,
                save_mitosis=save_mitosis_masks,
                debug_mode=debug_mode,
            )
        except Exception as e:
            logger.warning(f"Failed to save debug masks: {e}")
            logger.debug(traceback.format_exc())
    elif (save_merged_masks or save_mitosis_masks) and not tracked_masks_complete:
        logger.warning(
            "Debug mask export skipped: the *_tracked.tif series is incomplete "
            "(async writer reported a failure), so the export would be partial."
        )
    elif save_merged_masks or save_mitosis_masks:
        logger.warning(
            f"Debug mask saving skipped: write_outputs={write_outputs}, "
            f"tifffile={'available' if tifffile is not None else 'MISSING'}"
        )

    # Save tracking data (JSON, pickle) AFTER statistics so trajectories are populated
    if write_outputs:
        try:
            if position_output_dir == output_dir:
                tracker.save_tracking_data(str(output_dir.parent), output_dir.name)
            else:
                tracker.save_tracking_data(str(output_dir), position_output_dir.name)
        except Exception as e:
            logger.warning(f"Failed to save tracking data: {e}")

    # Optional geff export (reads the JSON written just above). CSV/UI values may
    # arrive as strings ("True"/"0.5"), so coerce like the other tracking params.
    export_geff_raw = params.get("export_geff", False)
    export_geff = (
        str(export_geff_raw).strip().lower() in ("true", "1", "yes")
        if not isinstance(export_geff_raw, bool)
        else export_geff_raw
    )
    geff_voxel_xy_um = float(voxel_xy_raw) if voxel_xy_raw not in (None, "") else None
    geff_voxel_z_um = float(voxel_z_raw_for_vol) if voxel_z_raw_for_vol not in (None, "") else None
    geff_export_error: str | None = None
    if write_outputs and export_geff:
        geff_export_error = _export_position_geff(
            position_output_dir / "tracking_data.json",
            position_output_dir / "tracking_graph.geff",
            voxel_xy_um=geff_voxel_xy_um,
            voxel_z_um=geff_voxel_z_um,
        )

    # Optional post-filtering (reads from saved JSON)
    if write_outputs and post_filter:
        try:
            json_path = position_output_dir / "tracking_data.json"
            if json_path.exists():
                filtered_path = position_output_dir / "tracking_data_filtered.json"
                with bind_gpu_device(gpu_device):
                    run_post_filter(
                        input_path=str(json_path), output_path=str(filtered_path), use_gpu=True, **post_filter_params
                    )
                logger.info(f"Post-filtered tracking JSON written to {filtered_path}")
        except Exception as e:
            logger.warning(f"Post-filter step failed: {e}")
            if debug_mode:
                logger.debug(traceback.format_exc())

    if failed_timepoints:
        logger.error(
            f"Position {position}_{channel} INCOMPLETE: {len(failed_timepoints)} of {len(file_list)} "
            f"timepoint(s) failed and are missing from the result "
            f"(timepoints: {', '.join(str(t) for t in failed_timepoints)}). "
            f"Track counts below cover only the timepoints that succeeded."
        )

    logger.info(
        f"Position {position}_{channel} completed: {stats.get('total_tracks', 0)} tracks, "
        f"{stats.get('total_nuclei', 0)} nuclei"
    )

    if output_callback:
        try:
            if failed_timepoints:
                output_callback(
                    f"INCOMPLETE {position}_{channel}: {stats.get('total_tracks', 0)} tracks from "
                    f"{len(file_list) - len(failed_timepoints)}/{len(file_list)} timepoints "
                    f"({len(failed_timepoints)} failed)"
                )
            else:
                output_callback(f"Completed {position}_{channel}: {stats.get('total_tracks', 0)} tracks")
        except Exception:
            pass

    return {
        "position": position,
        "channel": channel,
        "stats": stats,
        # Count only timepoints that actually completed — the run summary sums
        # this, so reporting len(file_list) hid dropped frames entirely.
        "files_processed": len(file_list) - len(failed_timepoints),
        "failed_timepoints": failed_timepoints,
        "tracker": tracker,
        "geff_export_error": geff_export_error,
    }


def run_tracking(
    input_dir: Path,
    output_dir: Path,
    params: dict[str, Any],
    progress_callback: Callable | None = None,
    output_callback: Callable | None = None,
) -> dict[str, Any]:
    """Main tracking orchestration function.

    Discovers mask files, groups by position/channel, and runs tracking for each group.

    Parameters
    ----------
    input_dir : Path
        Directory containing segmentation mask files (*_cp_masks.tif*).
    output_dir : Path
        Output directory for tracked masks and data.
    params : Dict[str, Any]
        Tracking parameters including:
        - search_radius: float or 'auto' (default: 'auto')
        - tracking_method: str (default: 'overlap')
        - gap_closing: bool (default: True)
        - max_gap_length: int (default: 3)
        - max_workers: int (default: 1) - for parallel position processing
        - And many more (see process_position_group)
    progress_callback : Optional[Callable], optional
        Progress callback: callback(current, total, message).
    output_callback : Optional[Callable], optional
        Output callback for logging: callback(message).

    Returns
    -------
    dict
        Summary statistics with keys:
        - total_positions: int
        - total_files: int
        - total_tracks: int
        - total_nuclei: int
        - processing_time: float
        - position_results: List[dict]

    Notes
    -----
    Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
    Lines: 3160-3557 (main function)

    Examples
    --------
    >>> from pathlib import Path
    >>> params = {'search_radius': 'auto', 'gap_closing': True}
    >>> result = run_tracking(
    ...     input_dir=Path("segment_output"),
    ...     output_dir=Path("track_output"),
    ...     params=params
    ... )
    >>> print(f"Tracked {result['total_tracks']} tracks")
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    logger.info("=" * 80)
    logger.info("BFS 2.0 Nucleus Tracking (Refactored)")
    logger.info("=" * 80)
    logger.info(f"Input: {input_dir}")
    logger.info(f"Output: {output_dir}")

    # Log GPU status
    if GPU_AVAILABLE:
        gpu_msg = f"GPU Status: ENABLED (CuPy {GPU_INFO['version']})"
        if GPU_INFO["device_name"]:
            gpu_msg += f" - {GPU_INFO['device_name']}"
        if GPU_INFO["memory_total"]:
            gpu_msg += f" [{GPU_INFO['memory_total']:.1f} GB]"
        logger.info(gpu_msg)
    else:
        logger.info("GPU Status: DISABLED (CuPy not found, using CPU fallback)")

    logger.info(f"Matcher: {params.get('tracking_method', 'overlap')}")
    logger.info("=" * 80)

    if output_callback:
        try:
            output_callback(f"Starting tracking: {input_dir} -> {output_dir}")
            if GPU_AVAILABLE:
                gpu_status = "GPU ENABLED"
                if GPU_INFO["device_name"]:
                    gpu_status += f" ({GPU_INFO['device_name']})"
            else:
                gpu_status = "GPU DISABLED (using CPU)"
            output_callback(f"GPU Status: {gpu_status}")
        except Exception:
            pass

    # Validate input directory
    if not input_dir.exists():
        error_msg = f"Input directory does not exist: {input_dir}"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)

    if not input_dir.is_dir():
        error_msg = f"Input path is not a directory: {input_dir}"
        logger.error(error_msg)
        raise NotADirectoryError(error_msg)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find mask files
    logger.info("Scanning for mask files...")
    mask_files = find_mask_files(input_dir, pattern="*_cp_masks.tif*")

    if not mask_files:
        error_msg = f"No mask files found in {input_dir}"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)

    logger.info(f"Found {len(mask_files)} mask files")

    if output_callback:
        try:
            output_callback(f"Found {len(mask_files)} mask files")
        except Exception:
            pass

    # Estimate search radius if set to 'auto'
    search_radius = params.get("search_radius", "auto")
    if search_radius is None or (isinstance(search_radius, str) and search_radius.lower() == "auto"):
        logger.info("Estimating search radius from data...")
        if output_callback:
            try:
                output_callback("Estimating search radius...")
            except Exception:
                pass
    search_radius = _resolve_search_radius(search_radius, mask_files)
    params["search_radius"] = search_radius

    logger.info(f"Search radius: {search_radius:.2f} pixels")

    # Group files by position and channel
    logger.info("Grouping files by position and channel...")
    mask_file_paths = [str(f) for f in mask_files]
    grouped_files = group_files_by_position_and_channel(mask_file_paths)

    if not grouped_files:
        error_msg = "No valid file groups found"
        logger.error(error_msg)
        raise ValueError(error_msg)

    logger.info(f"Found {len(grouped_files)} position/channel groups:")
    for (position, channel), file_list in grouped_files.items():
        logger.info(f"  {position}_{channel}: {len(file_list)} files")

    # Filelist scene selection: drop any position group whose full_position
    # isn't in the selected set. ``full_position`` follows the same
    # ``{file_stem}_S{scene_index}`` convention as the scene folder names
    # produced by preprocessing/segmentation.
    selected_scene_keys = params.get("selected_scene_keys")
    if selected_scene_keys:
        selected_set = set(selected_scene_keys)
        before = len(grouped_files)
        grouped_files = {key: files for key, files in grouped_files.items() if key[0] in selected_set}
        dropped = before - len(grouped_files)
        if dropped:
            logger.info(
                f"Filelist selection: kept {len(grouped_files)} of {before} "
                f"position group(s) ({dropped} not in selected scene set)"
            )
        if not grouped_files:
            raise ValueError(
                "No mask files match the filelist 'selected' scene set "
                f"({sorted(selected_set)}). "
                "Mark at least one row selected, or run preprocessing/segmentation "
                "for one of the selected scenes first."
            )

    # Apply timepoint range filtering if specified
    start_timepoint = params.get("start_timepoint", None)
    end_timepoint = params.get("end_timepoint", None)

    if start_timepoint is not None or end_timepoint is not None:
        logger.info("Applying timepoint range filtering...")
        start_tp = start_timepoint if start_timepoint is not None else 1
        end_tp = end_timepoint if end_timepoint is not None else float("inf")

        filtered_grouped_files = {}
        for (position, channel), file_list in grouped_files.items():
            filtered_file_list = [(fp, tp) for fp, tp in file_list if start_tp <= tp <= end_tp]
            if filtered_file_list:
                filtered_grouped_files[(position, channel)] = filtered_file_list

        grouped_files = filtered_grouped_files
        logger.info(f"After filtering: {len(grouped_files)} groups")

    # Skip-if-exists pre-filtering: remove position groups that already have tracking output
    skip_if_exists = str(params.get("track_skip_existing", params.get("track_skip_if_exists", "False"))).lower() in (
        "true",
        "1",
        "yes",
    )
    single_channel = params.get("single_channel", False)
    if skip_if_exists:
        original_count = len(grouped_files)
        filtered_grouped_files = {}
        skipped_groups = []

        for (position, channel), file_list in grouped_files.items():
            # Check if tracking output already exists for this position/channel
            # Use same directory logic as process_position_group
            if single_channel:
                position_output_dir = output_dir / position
            else:
                position_output_dir = output_dir / f"{position}_{channel}"
            tracking_json = position_output_dir / "tracking_data.json"
            tracking_csv = position_output_dir / "object_id_to_track_id.csv"

            # Skip if both tracking outputs exist
            if tracking_json.exists() and tracking_csv.exists():
                skipped_groups.append(position_output_dir.name)
                continue
            filtered_grouped_files[(position, channel)] = file_list

        grouped_files = filtered_grouped_files
        if skipped_groups:
            logger.info(
                f"[SKIP] Pre-filtered {len(skipped_groups)}/{original_count} position groups (tracking output exists)"
            )

        if not grouped_files:
            logger.info(f"[COMPLETE] All {original_count} tracking outputs already exist - nothing to track")
            return {
                "total_positions": 0,
                "total_files": 0,
                "total_tracks": 0,
                "total_nuclei": 0,
                "processing_time": 0,
                "position_results": [],
                "params": params,
                "skipped": original_count,
            }

    # Process each position group
    max_workers = int(params.get("max_workers", 1))
    use_gpu_raw = params.get("use_gpu", True)
    if isinstance(use_gpu_raw, str):
        use_gpu = use_gpu_raw.lower() in ("true", "1", "yes")
    else:
        use_gpu = bool(use_gpu_raw)

    gpu_devices = resolve_gpu_devices(
        params.get("gpu_devices", params.get("gpu_device", "0")),
        fallback=int(params.get("gpu_device", 0)),
        use_gpu=use_gpu,
    )
    auto_tune = str(params.get("gpu_auto_tune", "True")).lower() in ("true", "1", "yes")
    slots_raw = params.get("gpu_slots_per_device", 1)
    try:
        requested_slots = max(1, int(slots_raw))
    except Exception:
        requested_slots = 1

    if use_gpu and auto_tune and gpu_devices:
        tuned = [
            autotune_gpu_slots_per_device(
                requested_slots=requested_slots,
                n_workers=max_workers,
                device=dev,
            )
            for dev in gpu_devices
        ]
        slots_per_device = max(1, min(tuned)) if tuned else requested_slots
    else:
        slots_per_device = requested_slots

    scheduler = GPUDeviceScheduler(
        devices=gpu_devices,
        slots_per_device=slots_per_device,
        use_gpu=use_gpu,
        label="tracking",
    )

    logger.info(
        f"Starting position processing (max_workers={max_workers}) | "
        + format_gpu_runtime_summary(
            use_gpu=use_gpu,
            devices=scheduler.devices,
            slots_per_device=scheduler.slots_per_device if scheduler.enabled else None,
            auto_tune=auto_tune,
        )
    )

    if output_callback:
        try:
            output_callback(f"Processing {len(grouped_files)} position groups...")
        except Exception:
            pass

    start_time = time.time()
    all_results = []
    # Position groups whose processing raised; see the aggregate summary below.
    failed_positions: list[tuple[str, str]] = []

    def _run_group(position_key: tuple[str, str], file_list: list[tuple[str, int]], assigned_device: int | None):
        with scheduler.acquire(assigned_device) as active_device:
            return process_position_group(
                position_key,
                file_list,
                output_dir,
                params,
                progress_callback,
                output_callback,
                gpu_device=active_device,
            )

    if max_workers > 1:
        # Parallel processing
        logger.info(f"Using {max_workers} parallel workers for position processing")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for position_key, file_list in grouped_files.items():
                assigned_device = scheduler.next_device() if scheduler.enabled else None
                future = executor.submit(
                    _run_group,
                    position_key,
                    file_list,
                    assigned_device,
                )
                futures[future] = position_key

            for future in as_completed(futures):
                position_key = futures[future]
                try:
                    result = future.result()
                    all_results.append(result)
                except Exception as e:
                    # A group that raises contributes no result, so its
                    # timepoints cannot show up in total_failed_tps. Record the
                    # position itself or the summary reports a clean run.
                    failed_positions.append(position_key)
                    logger.error(f"Failed to process {position_key}: {e}")
                    logger.debug(traceback.format_exc())
    else:
        # Sequential processing
        for position_key, file_list in grouped_files.items():
            try:
                assigned_device = scheduler.next_device() if scheduler.enabled else None
                result = _run_group(position_key, file_list, assigned_device)
                all_results.append(result)
            except Exception as e:
                failed_positions.append(position_key)
                logger.error(f"Failed to process {position_key}: {e}")
                logger.debug(traceback.format_exc())

    end_time = time.time()
    processing_time = end_time - start_time

    # Aggregate statistics
    total_tracks = sum(r["stats"].get("total_tracks", 0) for r in all_results)
    total_nuclei = sum(r["stats"].get("total_nuclei", 0) for r in all_results)
    total_files = sum(r["files_processed"] for r in all_results)

    logger.info("=" * 80)
    logger.info("TRACKING COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Positions processed: {len(all_results)}")
    logger.info(f"Files processed: {total_files}")
    logger.info(f"Total tracks: {total_tracks}")
    logger.info(f"Total nuclei: {total_nuclei}")
    logger.info(f"Processing time: {processing_time:.2f} seconds")
    logger.info("=" * 80)

    total_failed_tps = sum(len(r.get("failed_timepoints") or []) for r in all_results)
    incomplete = bool(total_failed_tps or failed_positions)
    if incomplete:
        detail = []
        if total_failed_tps:
            detail.append(
                f"{total_failed_tps} timepoint(s) across "
                f"{sum(1 for r in all_results if r.get('failed_timepoints'))} position(s)"
            )
        if failed_positions:
            detail.append(f"{len(failed_positions)} position group(s) ({', '.join(map(str, failed_positions))})")
        logger.error(f"TRACKING INCOMPLETE: {' and '.join(detail)} failed and are missing from the totals above.")

    if output_callback:
        try:
            if incomplete:
                output_callback(
                    f"Tracking INCOMPLETE: {total_tracks} tracks, {total_nuclei} nuclei "
                    f"({total_failed_tps} timepoint(s), {len(failed_positions)} position(s) failed)"
                )
            else:
                output_callback(f"Tracking complete: {total_tracks} tracks, {total_nuclei} nuclei")
        except Exception:
            pass

    # Save summary
    summary = {
        "total_positions": len(all_results),
        "total_files": total_files,
        "total_tracks": total_tracks,
        "total_nuclei": total_nuclei,
        "processing_time": processing_time,
        "position_results": all_results,
        "params": params,
    }

    # Write summary to file
    summary_path = output_dir / "tracking_summary.json"
    try:
        with open(summary_path, "w") as f:
            # Convert non-serializable objects
            serializable_summary = {
                k: v
                for k, v in summary.items()
                if k != "position_results"  # Exclude tracker objects
            }
            serializable_summary["position_results"] = [
                {k: v for k, v in r.items() if k != "tracker"} for r in all_results
            ]
            json.dump(serializable_summary, f, indent=2)
        logger.info(f"Summary saved to: {summary_path}")
    except Exception as e:
        logger.warning(f"Failed to save summary: {e}")

    return summary


def _parse_transition_string(transitions_str: str) -> list[tuple[str, str]]:
    """Parse a transition specification string into a list of (from, to) tuples.

    Format: ``"from1:to1,from2:to2"`` e.g. ``"mitotic:interphase,telophase:interphase"``

    Parameters
    ----------
    transitions_str : str
        Comma-separated ``from:to`` pairs.

    Returns
    -------
    list[tuple[str, str]]
        Parsed transition pairs.
    """
    transitions = []
    for pair in transitions_str.split(","):
        pair = pair.strip()
        if ":" in pair:
            parts = pair.split(":", maxsplit=1)
            from_label = parts[0].strip()
            to_label = parts[1].strip()
            if from_label and to_label:
                transitions.append((from_label, to_label))
    return transitions
