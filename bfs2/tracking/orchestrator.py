"""Tracking orchestrator for BFS 2.0 pipeline.

Coordinates tracking execution with file discovery, tracker initialization,
mask loading, and output saving. Follows the same pattern as bfs2/segmentation/orchestrator.py.

Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
Lines: 2446-2740 (process_position_group), 3160-3557 (main entry point)
"""

import io
import json
import logging
import math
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
from bfs2.utils.path_utils import atomic_replace, win_safe_path
from bfs2.utils.tiff_writer import STREAM_FILE_BUFFER_BYTES, needs_bigtiff

from .file_utils import (
    STREAM_GROUP_BYTES,
    estimate_search_radius,
    find_mask_files,
    group_files_by_position_and_channel,
    iter_plane_blocks,
    load_single_mask,
    read_tiff_volume,
    strip_stack,
)
from .frame_stream import (
    FrameRead,
    RelabelledStack,
    RowRelabelledStack,
    SparsePlanes,
    corrected_foreground,
    gather_image,
    read_frame,
    write_tiff,
)
from .geff_export import write_geff
from .nucleus_tracker import NucleusTracker, extract_nuclei_from_sparse, sparse_background
from .ooc_frames import DEFAULT_RAM_GB as OOC_DEFAULT_RAM_GB
from .ooc_frames import DEFAULT_WORKERS as OOC_DEFAULT_WORKERS
from .ooc_frames import (
    FrameTables,
    LazyLabels,
    StreamedPlanes,
    background_level,
    footprint_correlations,
    label_percentiles_from_hist,
    nuclei_from_scan,
    scan_frame,
)
from .sparse_labels import as_sparse
from .track_postprocessing import run_post_filter

logger = logging.getLogger(__name__)


#: Cached-but-free device bytes above which the CuPy pool is released between the steps of a
#: frame; every frame ends with a full release (see process_position_group).
DEVICE_CACHE_RELEASE_BYTES = 1 << 30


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
                    tifffile.imwrite(
                        win_safe_path(out_path),
                        merged_mask,
                        compression="lzw",
                        bigtiff=needs_bigtiff(merged_mask.nbytes),
                    )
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
                tifffile.imwrite(
                    win_safe_path(out_path), mitosis_mask, compression="lzw", bigtiff=needs_bigtiff(mitosis_mask.nbytes)
                )
                mitosis_count += 1
            except Exception as e:
                logger.warning(f"Failed to write mitosis mask for T{tp}: {e}")

        logger.info(f"Saved {mitosis_count} mitosis detection masks to {mitosis_dir}")


def _resolve_search_radius(
    search_radius: float | str | None,
    mask_files: Sequence[str | Path],
    params: dict[str, Any] | None = None,
    ooc_params: dict[str, Any] | None = None,
) -> float:
    """Resolve tracking search radius, estimating from masks when set to ``auto``.

    ``params`` supplies the z scale that marker spacing is measured with (see
    ``estimate_search_radius``); without it that spacing is measured isotropically.
    ``ooc_params`` (default ``params``) supplies ``track_ooc`` / ``track_ooc_ram_gb``.
    """
    if search_radius is None or (isinstance(search_radius, str) and search_radius.lower() == "auto"):
        # Out of core, each sampled mask is measured a z-slab at a time (the same props).
        ooc: dict[str, Any] = {}
        ooc_src = params if ooc_params is None else ooc_params
        if ooc_src is not None and _coerce_bool(ooc_src.get("track_ooc", False)):
            ooc = {"out_of_core": True, "ram_bytes": _ooc_ram_bytes(ooc_src)}
        return estimate_search_radius(
            [str(path) for path in mask_files],
            sample_size=5,
            z_scale=_resolve_z_scale(params) if params is not None else None,
            **ooc,
        )
    return float(search_radius)


def _ooc_ram_bytes(params: dict[str, Any]) -> float:
    """``track_ooc_ram_gb`` in bytes; a blank, non-numeric, non-finite or non-positive value takes the default."""
    raw = params.get("track_ooc_ram_gb", OOC_DEFAULT_RAM_GB)
    try:
        gb = float(raw)
    except (TypeError, ValueError):
        gb = float("nan")
    if not (math.isfinite(gb) and gb > 0):
        if str(raw).strip() != "":
            logger.warning(
                f"track_ooc_ram_gb={raw!r} is not a positive number of GiB; using the default "
                f"{OOC_DEFAULT_RAM_GB:g} GiB. Set it to a positive number in the tracking parameters."
            )
        gb = float(OOC_DEFAULT_RAM_GB)
    return gb * 2**30


def _resolve_z_scale(params: dict[str, Any]) -> float:
    """``z_scale`` from params, else voxel_z / voxel_xy. Hard-required: a wrong value silently corrupts tracking,
    so the centralized resolver raises ValueError with actionable text when sampling is undefined."""
    from bfs2.config.voxel_sampling import resolve_anisotropy_ratio

    z_scale_raw = params.get("z_scale")
    if z_scale_raw in (None, "", "None"):
        return resolve_anisotropy_ratio(params)
    try:
        return float(z_scale_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid z_scale={z_scale_raw!r}. Set z_scale to a numeric value "
            "(= voxel_z_um / voxel_xy_um) in processing_parameters.csv."
        ) from exc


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


def compact_track_ids(tracks: dict) -> dict[int, int]:
    """Renumber tracks to a contiguous 1..N, returning ``{old_id: new_id}``.

    Track ids are handed out monotonically and then tracks are DELETED -- by
    mitosis rewiring, by fragment correction, by the continuation merge, by the
    quality filters -- and nothing ever compacts what is left. On the annotated
    lattice series that produced 388 tracks numbered 1..565 with **177 holes**,
    so the tracked masks carry a sparse label space: "how many nuclei" cannot be
    read off a mask, and any consumer sizing a LUT or a colour table by
    ``labels.max()`` allocates for 565 to hold 388.

    Order is by first appearance, then by id, so a lower number still means an
    earlier track and the numbering is stable across reruns.

    Returns only the ids that actually MOVE, so the caller can skip the mask
    rewrite when the result is already contiguous.
    """
    if not tracks:
        return {}
    ordered = sorted(tracks, key=lambda tid: (min(n.timepoint for n in tracks[tid]), tid))
    remap = {old: new for new, old in enumerate(ordered, start=1) if old != new}
    return remap


def apply_track_id_remap(tracks: dict, remap: dict[int, int]) -> dict:
    """Rewrite ``tracks`` (and every nucleus's id/parent/children) under ``remap``."""
    if not remap:
        return tracks
    out = {}
    for old, nuclei in tracks.items():
        new = remap.get(old, old)
        for n in nuclei:
            n.track_id = new
            if n.parent_id is not None:
                n.parent_id = remap.get(n.parent_id, n.parent_id)
            if n.children_ids:
                n.children_ids = [remap.get(c, c) for c in n.children_ids]
        out[new] = nuclei
    return out


#: Threads that decode one tracked mask while it is relabelled; files are relabelled side by side.
RELABEL_READ_WORKERS = 2


def _relabel_workers(max_workers: int, n_jobs: int) -> int:
    """Files relabelled at once: ``max_workers``, fewer when free memory cannot hold that many sweeps.

    A streamed relabel holds a few blocks of planes (``RELABEL_READ_WORKERS`` + 1 in flight, each
    decoded, relabelled and cast), not the frame, so this bound does not move with the frame size.
    """
    try:
        from bfs2.utils.memory import available_ram_bytes

        available = available_ram_bytes()
    except Exception:  # noqa: BLE001 - no reading, no bound beyond max_workers
        return max(1, min(int(max_workers), n_jobs))
    per_worker = (RELABEL_READ_WORKERS + 1) * STREAM_GROUP_BYTES * 3
    return max(1, min(int(max_workers), n_jobs, available // 2 // per_worker))


def _relabel_tracked_masks(
    position_output_dir: Path,
    remap: dict[int, int],
    affected_timepoints: set[int] | None = None,
    keep_old_ids: set[int] | None = None,
    orphan_floor: int = 0,
    max_workers: int = 6,
    labels_by_tp: dict[int, np.ndarray] | None = None,
    stream_to_file: bool = False,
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

    ``keep_old_ids`` + ``orphan_floor`` make a COMPACTING remap safe. The quality
    filters drop tracks from the JSON but leave their labels in the already-written
    masks, so after survivors are renumbered into 1..N a filtered label keeps its old
    id -- which can equal a survivor's NEW id and silently fuse two objects under one
    label. Every present label that is not a surviving track's old id is moved to
    ``orphan_floor + label`` instead: still visible, never colliding (> N, and old ids
    are unique).

    ``labels_by_tp``: the labels each frame's file holds, when the caller knows them (it wrote
    them); updated in place. A file without an entry is read once more to list them.
    ``stream_to_file``: write each file straight to its temp sibling instead of encoding it in memory
    first (out-of-core tracking, whose compressed frames can exceed the memory budget).
    """
    if not remap or tifffile is None:
        return
    jobs = []
    for tracked_path in sorted(position_output_dir.glob("*_tracked.tif*")):
        m_tp = re.search(r"_T(\d+)", tracked_path.stem)
        if affected_timepoints is not None:
            if m_tp and int(m_tp.group(1)) not in affected_timepoints:
                continue
        jobs.append((tracked_path, remap, int(m_tp.group(1)) if m_tp else None))
    _run_relabel_jobs(jobs, keep_old_ids, orphan_floor, max_workers, labels_by_tp, stream_to_file)


def _run_relabel_jobs(
    jobs, keep_old_ids, orphan_floor, max_workers: int, labels_by_tp, stream_to_file: bool = False
) -> None:
    """Relabel ``(path, remap, timepoint)`` jobs side by side, keeping ``labels_by_tp`` current."""

    def one(job) -> None:
        path, remap, tp = job
        known = None if labels_by_tp is None or tp is None else labels_by_tp.get(tp)
        after = _relabel_one_tracked_mask(
            path, remap, keep_old_ids, orphan_floor, labels=known, stream_to_file=stream_to_file
        )
        if after is None:
            if labels_by_tp is not None and tp is not None:
                labels_by_tp.pop(tp, None)
            raise RuntimeError(f"Failed to relabel tracked mask {path}; final export aborted")
        if labels_by_tp is not None and tp is not None:
            labels_by_tp[tp] = after

    # Files are independent, and decode / LUT / zstd each release the GIL for most of
    # their time, so they run side by side. Measured on the AICS61 series the sequential
    # sweep cost 3.9 s per 1.4 GB mask.
    workers = _relabel_workers(max_workers, len(jobs))
    if workers <= 1:
        for job in jobs:
            one(job)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, jobs))


def _tracked_labels(stack) -> np.ndarray:
    """The non-zero labels in a tracked mask, ascending, read a block of planes at a time."""
    seen = np.zeros(1 << 16, dtype=bool) if stack.dtype.itemsize <= 2 else None
    wide: list[np.ndarray] = []
    for _, block in iter_plane_blocks(stack, workers=RELABEL_READ_WORKERS):
        values = block[block != 0]
        if seen is not None:
            seen[values] = True
        elif values.size:
            wide.append(np.unique(values))
    if seen is not None:
        return np.flatnonzero(seen).astype(stack.dtype)
    return np.unique(np.concatenate(wide)) if wide else np.zeros(0, dtype=stack.dtype)


def _relabel_one_tracked_mask(
    tracked_path, remap, keep_old_ids, orphan_floor, labels=None, stream_to_file: bool = False
) -> np.ndarray | None:
    """Relabel one ``*_tracked.tif`` in place (temp file + atomic rename).

    The file is read, relabelled and written a block of planes at a time; ``labels`` (its
    non-zero labels, when the caller knows them) saves a reading pass. Returns the labels the
    file holds afterwards, or None when it could not be relabelled.
    """
    tmp_path = tracked_path.with_name(tracked_path.name + ".relabel.tmp")
    try:
        # Keep the source codec. The tracking loop writes these with `mask_compression`
        # (zstd by default); rewriting them as LZW tripled every relabeled file, 3.2 MB
        # to 10.2 MB, so a merge silently doubled the size of the mask series on disk.
        with tifffile.TiffFile(win_safe_path(tracked_path)) as _tf:
            source_compression = _tf.series[0].pages[0].compression
        stack = strip_stack(win_safe_path(tracked_path))
        if stack is None:
            return _relabel_one_dense(tracked_path, tmp_path, source_compression, remap, keep_old_ids, orphan_floor)
        present = _tracked_labels(stack) if labels is None else np.asarray(labels)
        m = int(present.max()) if present.size else 0
        compacting = keep_old_ids is not None
        # Cheap skip for the merge path: comparing against the frame's largest label is exact
        # for "can any remapped id be here at all".
        if not compacting and not any(0 < old <= m for old in remap):
            return present
        lut = _relabel_lut(m, present, remap, keep_old_ids, orphan_floor)
        if lut is None:
            return present
        out_dtype = _tracked_mask_dtype(int(lut.max()))
        # Encode in memory and write the finished file in ONE call. imwrite straight to
        # the path issues ~5,600 small strip writes, which over the WSL drvfs mount cost
        # ~1.3 s per file against ~0.4 s for the same bytes written at once.
        source = (RowRelabelledStack if stream_to_file else RelabelledStack)(stack, lambda block: lut[block], out_dtype)
        if stream_to_file:  # the same bytes, through a large write buffer instead of a whole-file one
            with open(win_safe_path(tmp_path), "wb", buffering=STREAM_FILE_BUFFER_BYTES) as fh:
                write_tiff(fh, source, compression=source_compression, workers=RELABEL_READ_WORKERS)
        else:
            buf = io.BytesIO()
            write_tiff(buf, source, compression=source_compression, workers=RELABEL_READ_WORKERS)
            with buf.getbuffer() as view:  # released before buf can be collected
                Path(win_safe_path(tmp_path)).write_bytes(view)
        # atomic, and the original stays intact if the write failed. Not Path.replace: on Windows the rename fails
        # with WinError 5 while anything (a virus scanner, a viewer) holds the destination open.
        atomic_replace(tmp_path, tracked_path)
        after = np.unique(lut[present])
        return after[after != 0]
    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        logger.warning(f"Failed to relabel tracked mask {tracked_path}: {e}")
        return None


def _relabel_lut(m: int, present, remap, keep_old_ids, orphan_floor) -> np.ndarray | None:
    """The relabel LUT over labels 0..``m``, or None when a compaction would change nothing.

    Built in the narrowest dtype that can hold every value it may emit. It used to be int64,
    so `lut[mask]` turned a 1.4 GB uint16 volume into a 5.5 GB int64 one.
    """
    compacting = keep_old_ids is not None
    lut_max = max([m, *(int(v) for v in remap.values())])
    if compacting:
        lut_max = max(lut_max, int(orphan_floor) + m)
    lut = np.arange(m + 1, dtype=_tracked_mask_dtype(lut_max))
    for old, new in remap.items():
        if 0 < old <= m:
            lut[old] = new
    if compacting:
        present = np.asarray(present)
        orphans = present[~np.isin(present, list(keep_old_ids))]
        if orphans.size:
            lut[orphans] = orphans.astype(lut.dtype) + int(orphan_floor)
        if not np.isin(present, list(remap)).any() and not orphans.size:
            return None
    return lut


def _relabel_one_dense(tracked_path, tmp_path, source_compression, remap, keep_old_ids, orphan_floor):
    """``_relabel_one_tracked_mask`` for a file that is not a plain strip stack: read and written whole."""
    mask = read_tiff_volume(win_safe_path(tracked_path))
    present = np.unique(mask)
    present = present[present > 0]
    m = int(mask.max())
    if keep_old_ids is None and not any(0 < old <= m for old in remap):
        return present
    lut = _relabel_lut(m, present, remap, keep_old_ids, orphan_floor)
    if lut is None:
        return present
    relabeled = lut[mask].astype(_tracked_mask_dtype(int(lut.max())), copy=False)
    buf = io.BytesIO()
    tifffile.imwrite(buf, relabeled, compression=source_compression, bigtiff=needs_bigtiff(relabeled.nbytes))
    with buf.getbuffer() as view:
        Path(win_safe_path(tmp_path)).write_bytes(view)
    atomic_replace(tmp_path, tracked_path)
    after = np.unique(lut[present])
    return after[after != 0]


def _apply_tracked_mask_corrections(
    position_output_dir: Path,
    corrections: dict[int, dict[int, int]],
    max_workers: int = 6,
    labels_by_tp: dict[int, np.ndarray] | None = None,
    stream_to_file: bool = False,
) -> int:
    """Relabel each ``*_tracked.tif`` named in ``corrections`` with that frame's own remap.

    ``corrections`` comes from ``NucleusTracker.tracked_mask_corrections``: one
    ``{written label: current track id}`` per frame, because a rename reaching back into a
    committed frame is local to the nuclei it moved. Returns the number of files queued.
    """
    if not corrections or tifffile is None:
        return 0
    jobs = []
    for tracked_path in sorted(position_output_dir.glob("*_tracked.tif*")):
        m_tp = re.search(r"_T(\d+)", tracked_path.stem)
        if m_tp and int(m_tp.group(1)) in corrections:
            jobs.append((tracked_path, corrections[int(m_tp.group(1))], int(m_tp.group(1))))
    _run_relabel_jobs(jobs, None, 0, max_workers, labels_by_tp, stream_to_file)
    return len(jobs)


def _reconcile_final_masks(
    directory, tracks, written_labels, file_list, complete, *, stream_to_file=False, failed_timepoints=()
):
    """Remove excluded IDs and reject missing observations before publishing metadata."""
    (directory / "tracking_mask_consistency.json").unlink(missing_ok=True)
    if not complete:
        raise RuntimeError("Cannot export consistent tracking: tracked-mask series is incomplete")
    expected = {int(tp): set() for _, tp in file_list if tp not in failed_timepoints}
    for tid, points in tracks.items():
        for n in points:
            expected.setdefault(int(n.timepoint), set()).add(int(tid))
    paths = {}
    for path in directory.glob("*_tracked.tif*"):
        match = re.search(r"_T(\d+)", path.stem)
        if match:
            paths[int(match.group(1))] = path
    corrections = {}
    audit = []
    for tp, ids in expected.items():
        if tp not in paths:
            raise RuntimeError(f"Missing tracked mask at T{tp}")
        present = written_labels.get(tp)
        if present is None:
            stack = strip_stack(paths[tp])
            present = _tracked_labels(stack) if stack is not None else np.unique(read_tiff_volume(paths[tp]))
        present = set(map(int, present)) - {0}
        missing = ids - present
        if missing:
            raise RuntimeError(f"Tracked-mask/JSON mismatch at T{tp}: missing IDs {sorted(missing)}")
        excluded = present - ids
        if excluded:
            corrections[tp] = dict.fromkeys(excluded, 0)
            audit.append({"timepoint": tp, "excluded_track_ids": sorted(excluded)})
    if corrections:
        _apply_tracked_mask_corrections(
            directory, corrections, labels_by_tp=written_labels, stream_to_file=stream_to_file
        )
        for tp in corrections:
            actual = written_labels.get(tp)
            if actual is None or set(map(int, actual)) != expected[tp]:
                raise RuntimeError(f"Tracked-mask reconciliation failed at T{tp}")
    (directory / "tracking_mask_consistency.json").write_text(
        json.dumps(
            {
                "status": "incomplete" if failed_timepoints else "verified",
                "labels_consistent": True,
                "failed_timepoints": list(failed_timepoints),
                "frames": len(expected),
                "excluded_labels": audit,
            },
            indent=2,
        )
    )


def _compose_remaps(base: dict[int, int], extra: dict[int, int]) -> dict[int, int]:
    """Fold a second ``{old: new}`` track remap into a first so both apply in ONE mask pass.

    ``extra`` is computed after ``base`` has already been applied to the tracks, so its keys
    are ids that survived that first merge -- including ids ``base`` mapped *to*. Chaining is
    the whole point: with ``base = {B: A}`` and ``extra = {A: Z}`` the masks must end up
    sending B to Z, not to a stale A that no longer exists.

    Identity entries are dropped, so a label that ends up back where it started does not
    force a needless rewrite.
    """
    out = {int(old): int(extra.get(new, new)) for old, new in base.items()}
    for old, new in extra.items():
        out.setdefault(int(old), int(new))
    return {old: new for old, new in out.items() if old != new}


def _compose_frame_remaps(pending: dict[int, dict[int, int]], remap: dict[int, int], timepoints) -> None:
    """Fold ``remap`` into each of ``timepoints``' pending ``{label: label}`` remap, in place.

    Applying the composed remap once gives each tracked mask exactly the labels that applying
    the remaps one after the other would (``_relabel_one_tracked_mask`` maps each voxel through
    a LUT, and a label at or below 0 is never remapped, so such keys are left out here too).
    A frame whose composition comes back to the identity is dropped.
    """
    step = {int(old): int(new) for old, new in remap.items() if int(old) > 0}
    for tp in timepoints:
        composed = _compose_remaps(pending.get(int(tp), {}), step)
        if composed:
            pending[int(tp)] = composed
        else:
            pending.pop(int(tp), None)


def _apply_lineage_override(
    tracker,
    path: str,
    scene_id: str,
    position_output_dir: Path,
    *,
    masks_written: bool,
    masks_complete: bool,
    written_labels: dict[int, np.ndarray],
    stream_to_file: bool,
) -> dict[str, Any]:
    """Replace this position's tracks with a curated lineage; relabel the written masks to it.

    Returns the report recorded in the run's provenance (``status`` ``applied`` or
    ``refused: <reason>``). A refusal keeps the run's own result and is logged at ERROR.
    """
    from .lineage_override import LineageOverrideRefused, apply_lineage_override, read_lineage_override

    try:
        if masks_written and not masks_complete:
            raise LineageOverrideRefused(
                "the *_tracked.tif series is incomplete (the async writer reported a failure), so the masks "
                "could not be relabelled to match"
            )
        override = read_lineage_override(path, scene_id)
        run_ids_by_tp: dict[int, set[int]] = {}
        for tid, nuclei in tracker.tracks.items():
            for n in nuclei:
                run_ids_by_tp.setdefault(int(n.timepoint), set()).add(int(tid))
        new_tracks, remaps, report = apply_lineage_override(tracker.tracks, override)
    except LineageOverrideRefused as exc:
        logger.error("[lineage-override] %s: refused, the run's own tracking is kept: %s", path, exc)
        return {"status": f"refused: {exc}"}
    for warning in report["warnings"]:
        logger.warning("[lineage-override] %s", warning)
    strays = 0
    if masks_written:
        # A label in a written mask that no track holds (one the run dropped from its tracks) must
        # not be merged into an override track that now takes its number.
        for tp, frame in remaps.items():
            known = written_labels.get(tp)
            if known is None:
                continue
            hit = (set(np.asarray(known).tolist()) - run_ids_by_tp.get(tp, set())) & set(frame.values())
            for label in hit:
                frame[int(label)] = 0
            strays += len(hit)
        n_files = _apply_tracked_mask_corrections(
            position_output_dir, remaps, labels_by_tp=written_labels, stream_to_file=stream_to_file
        )
        report["masks_relabelled"] = n_files
    report["stray_labels_cleared"] = strays
    tracker.tracks = new_tracks
    tracker.next_track_id = max([int(getattr(tracker, "next_track_id", 1)), *(int(t) + 1 for t in new_tracks)])
    report["status"] = "applied"
    logger.info(
        "[lineage-override] applied %s: %d row(s) over %d track(s); %d run detection(s) the override does not "
        "cover kept in %d renumbered track(s); %d track(s) rewritten, %d frame(s) relabelled, %d stray label(s) "
        "cleared",
        path,
        report["override_rows"],
        report["override_tracks"],
        report["uncovered_detections"],
        report["renumbered_tracks"],
        report["tracks_rewritten"],
        report["frames_relabelled"],
        strays,
    )
    return report


def corrected_mask_path(file_path: str | Path) -> Path:
    """Where ``track_write_corrected_masks`` writes a frame: beside its segmentation folder, with ``_corrected``.

    ``segmented/<folder>/<position>/<stem>_cp_masks.tif`` -> ``segmented/<folder>_corrected/<position>/<same name>``,
    so the original Cellpose masks are never overwritten and the copy can be picked like any mask set.
    """
    path = Path(file_path)
    folder = path.parent.parent
    return folder.with_name(f"{folder.name}_corrected") / path.parent.name / path.name


def process_position_group(
    position_key: tuple[str, str],
    file_list: list[tuple[str, int]],
    output_dir: Path,
    params: dict[str, Any],
    progress_callback: Callable | None = None,
    output_callback: Callable | None = None,
    gpu_device: int | None = None,
    fragment_targets: dict[int, set[int]] | None = None,
    bead_targets: dict[int, set[int]] | None = None,
    rejoin_targets: dict[int, set[int]] | None = None,
    split_targets: dict[int, dict[int, list[int]]] | None = None,
    mitotic_targets: dict[int, list[Any]] | None = None,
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
    # Same alias pattern as `tracking_method`/`gap_closing` below: the CSV and UI
    # persist `track_*` keys while this consumer reads the un-prefixed ones. Without
    # the fallbacks a caller handing run_tracking a CSV params dict silently got the
    # DEFAULTS -- e.g. size_weight 0.2 instead of the CSV's 0.0, which measurably
    # suppresses division detection because a daughter is half its parent.
    fragment_union_max_voxels = _fragment_union_max_voxels(params) if fragment_targets else None
    if fragment_targets and fragment_union_max_voxels is None:
        logger.warning(
            "Fragment correction skipped for %s_%s: the union cap is in um^3 and the voxel size is "
            "unknown (set voxel_xy_um and voxel_z_um), so it cannot be converted to voxels.",
            position,
            channel,
        )
    search_radius = _resolve_search_radius(params.get("search_radius", 20.0), [fp for fp, _ in file_list], params)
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
    global_window = int(params.get("global_window", params.get("track_global_window", 6)))
    max_jump_factor = params.get("max_jump_factor", params.get("track_max_jump_factor", 1.5))
    max_z_step_raw = params.get("max_z_step", None)
    z_scale = _resolve_z_scale(params)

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
    dist_weight_in_cost = params.get("dist_weight_in_cost", params.get("track_dist_weight_in_cost", 0.10))
    min_overlap_fraction = params.get("min_overlap_fraction", params.get("track_min_overlap_fraction", 0.03))
    size_weight = float(params.get("size_weight", params.get("track_size_weight", 0.3)))
    motion_weight = float(params.get("motion_weight", params.get("track_motion_weight", 0.0)))
    appearance_weight = float(params.get("appearance_weight", params.get("track_appearance_weight", 0.03)))
    # Intensity volume per mask path, resolved once per run by api.run_tracking. A frame
    # without one gets no intensity statistics, which switches the appearance term off
    # for that frame pair only.
    intensity_images: dict[str, Any] = params.get("intensity_images") or {}
    if intensity_images and appearance_weight > 0:
        n_matched = sum(str(fp) in intensity_images for fp, _ in file_list)
        logger.info(
            f"Appearance term (weight {appearance_weight:g}): intensity images for {n_matched}/{len(file_list)} "
            f"frames of {position}_{channel}"
        )
    else:
        intensity_images = {}

    # Out-of-core tracking (track_ooc): frames held as object tables, read a z-slab at a time, so host
    # memory is bounded by track_ooc_ram_gb plus tables the size of the object count.
    track_ooc = _coerce_bool(params.get("track_ooc", False))
    ooc_ram_bytes = _ooc_ram_bytes(params) if track_ooc else OOC_DEFAULT_RAM_GB * 2**30
    ooc_workers = OOC_DEFAULT_WORKERS
    if track_ooc:
        logger.info(f"Out-of-core tracking for {position}_{channel}: {ooc_ram_bytes / 2**30:g} GiB of slabs")

    def _read_frame(path: str, prev_idx=None) -> FrameRead | None:
        """The frame's mask foreground and its image there, read a block of planes at a time.

        ``prev_idx``: the previous frame's foreground, where this frame's image is also wanted
        (its division evidence correlates the two). None when the mask cannot be read, which
        costs the timepoint, as a failed ``load_single_mask`` did.
        """
        image_path = intensity_images.get(str(path)) if tifffile is not None else None
        try:
            return read_frame(
                path,
                image_path,
                prev_idx,
                debug_mode=debug_mode,
                device=gpu_device,
            )
        except Exception as e:
            logger.error(f"ERROR loading {path}: {e}")
            return None

    def _submit_frame(pool, path: str, prev_idx=None):
        """Start reading a frame while the one before it is tracked (its mask and image in lock step)."""
        return pool.submit(_read_frame, path, prev_idx)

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

    # The CSV/UI spelling is `track_min_length`; without the fallback a params
    # dict straight from the CSV kept every 1- and 2-frame track, which is a
    # large fraction of the spurious ones.
    flt_min_len = (
        _flt_int("min_track_length", 0)
        if str(params.get("min_track_length", "")).strip() != ""
        else _flt_int("track_min_length", 1)
    )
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
            appearance_weight=appearance_weight,
            link_model=params.get("link_model", params.get("track_link_model", "default")),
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
    # One flag for every step that exists only to produce *_tracked.tif: pass 1 of a
    # corrective run turns it off, because pass 2 rewrites every one of those files and
    # nothing reads pass 1's copies. Building, writing and relabeling them cost ~13 min
    # of a 72 min two-pass run on the AICS61 lattice series.
    writes_tracked_masks = bool(write_outputs and save_tracked_masks and tifffile is not None)
    if writes_tracked_masks:
        from bfs2.utils.tiff_writer import AsyncTiffWriter

        mask_writer = AsyncTiffWriter(
            max_workers=int(params.get("mask_writer_workers", 4)),
            compression=str(params.get("mask_compression", "zstd")),
        )
    mask_writer_failed = False

    written_labels: dict[int, np.ndarray] = {}

    def _tracked_planes(tp_commit: int, commit_mask) -> SparsePlanes | StreamedPlanes:
        """The frame's tracked mask (track ids) as planes for the writer, in the dtype it is saved in.

        An out-of-core frame (``FrameTables``) is relabelled from its file a slab at a time (``StreamedPlanes``).
        A frame with no tracked nuclei is still written, all zero: the series must hold one file per timepoint.
        """
        lut = tracker.tracked_mask_lut(tp_commit, commit_mask)
        if lut is None:
            lut = np.zeros(int(commit_mask.max()) + 1, dtype=np.uint16)
        planes: Any = StreamedPlanes if isinstance(commit_mask, FrameTables) else SparsePlanes
        sparse = commit_mask if isinstance(commit_mask, FrameTables) else as_sparse(commit_mask)
        if lut.dtype == np.uint16:  # every id the frame can hold fits, so the frame is saved as uint16
            return planes(sparse, lut)
        # A uint32 LUT may carry ids of nuclei absent from this frame; the file's dtype is its own largest id's.
        return planes(sparse, lut, dtype=_tracked_mask_dtype(planes(sparse, lut).max()))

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
            # The labels the file holds, so a relabel sweep need not read it to list them.
            written_labels[tp_commit] = arr.labels()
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

    # Beads are erased before anything else reasons about the frame: a bead is not an
    # over-segmented piece, and leaving it in lets it be rejoined into a nucleus as a shard.
    bead_remover = None
    if bead_targets:
        from bfs2.tracking.bead_filter import BeadRemover

        bead_remover = BeadRemover(bead_targets)

    # Mitotic re-splitting keeps the frame before each event (its footprints) and reads the
    # image of every event frame, so it is built once per position too.
    mitotic_resplitter = None
    if mitotic_targets:
        from bfs2.tracking.mitotic_resplit import MitoticResplitter

        # The event frames' images and the voxel volume are resolved once per run in
        # api._mitotic_targets_for_group and travel in params, like the rejoin's volumes.
        mitotic_resplitter = MitoticResplitter(
            mitotic_targets,
            images=params.get("_mitotic_images") or {},
            voxel_volume_um3=float(params.get("_voxel_volume_um3", 0.0) or 0.0),
        )

    # Rejoining is stateful too: it needs the PREVIOUS frame's mask to tell a shatter
    # (volume lost) from a division (volume conserved), so it is built once per position.
    rejoiner = None
    if rejoin_targets:
        from bfs2.tracking.fragment_rejoin import FragmentRejoiner

        # The previous-frame volumes and the population median are computed once per run
        # in api._rejoin_targets_for_group and travel in params, like the piece floor below.
        rejoiner = FragmentRejoiner(
            rejoin_targets,
            previous_volumes=params.get("_rejoin_previous_volumes", {}),
            voxel_volume_um3=float(params.get("_voxel_volume_um3", 0.0) or 0.0),
            median_volume_um3=float(params.get("_rejoin_median_volume_um3", 0.0) or 0.0),
            unions=params.get("_rejoin_unions") or {},
        )

    # Merge splitting is stateful across frames -- each split feeds the next frame's
    # seeds -- so the splitter is built once per position, not per timepoint.
    splitter = None
    if split_targets:
        from bfs2.tracking.merge_split import MergeSplitter

        # The piece floor is computed once per run in api._split_targets_for_group (it needs the
        # population median) and travels in params rather than through another signature.
        splitter = MergeSplitter(
            split_targets,
            min_piece_voxels=int(params.get("_merge_split_min_piece_voxels", 0) or 0),
            min_seed_voxels=int(params.get("_merge_split_min_seed_voxels", 0) or 0),
            next_seeds=params.get("_merge_split_next_seeds") or None,
            backward_seeds=params.get("_merge_split_backward_seeds") or None,
            clean_cut=_coerce_bool(params.get("track_merge_split_clean_cut", False)),
            use_gpu=gpu_device is not None,
        )

    # The bead planner's per-label intensity percentiles, taken from each frame while it is in
    # memory (pass 1 of a run with the bead filter, which corrects nothing): reading the boxes
    # back from the files afterwards was 6.7 min of the AICS61 run. With the files each frame
    # came from, so the planner uses them only for the files it would have read.
    label_percentiles: dict[int, dict[int, float]] | None = (
        {}
        if params.get("_record_label_percentiles") and not (bead_targets or rejoin_targets or split_targets)
        else None
    )
    percentile_sources: dict[int, tuple[str, str]] = {}
    # The mitotic planner's brightness: each label's p95 image signal above the frame's
    # background, from pass 1 (which corrects nothing), with the image each frame came from.
    # Dense frames only: the mitotic resplit refuses out-of-core runs.
    label_p95: dict[int, dict[int, float]] | None = (
        {}
        if params.get("_record_label_p95")
        and not track_ooc
        and not (fragment_targets or bead_targets or rejoin_targets or split_targets or mitotic_targets)
        else None
    )
    label_p95_sources: dict[int, str] = {}

    def _release_device_pools(above: int = 0) -> None:
        """Hand the CuPy pool's cached blocks back to the device once they exceed ``above`` bytes.

        The device holds a frame's foreground, whose size changes every frame and between the
        steps of one frame (extraction, image evidence, matching), so a freed block is rarely
        large enough for the next request: without this the cache grew to the whole 48 GB card
        on the AICS61 lattice, for a working set of ~3 GB, and the run slowed ~3x once it did.
        Between steps only a large cache is released, since every block given back is
        allocated again. The page-locked pool (host RAM) is emptied with the device's.
        """
        if gpu_device is not None and GPU_AVAILABLE:
            with bind_gpu_device(gpu_device):
                pool = cp.get_default_memory_pool()
                if pool.free_bytes() > above:
                    pool.free_all_blocks()
                    cp.get_default_pinned_memory_pool().free_all_blocks()

    # Read the NEXT frame while this one is tracked. A 1.4 GB lattice mask costs ~1.0 s to read
    # and decode, paid serially on every frame of both passes; the reads release the GIL, so the
    # read overlaps the tracking. One frame ahead, not a queue. The frame comes back as its
    # foreground and the image there, read a block of planes at a time (frame_stream), and the
    # image is also gathered on this frame's foreground, which its division evidence needs.
    prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="frame-prefetch")
    prefetched: dict[int, Any] = {}
    if file_list and not track_ooc:
        prefetched[0] = _submit_frame(prefetch_pool, file_list[0][0])
    # The frame the next read gathers its image on (timepoint, and where that frame's corrected
    # foreground lies in the foreground it was read as; None when the two are the same).
    gathered_on: tuple[int, np.ndarray | None] | None = None
    needs_dense = (
        bead_remover is not None
        or mitotic_resplitter is not None
        or rejoiner is not None
        or splitter is not None
        or bool(fragment_targets)
    )

    # The segmentation masks after the corrections, in segmentation ids, beside the originals
    # (track_write_corrected_masks): segmented/<folder>_corrected/<position>/<stem>_cp_masks.tif.
    corrected_writer = None
    corrected_written = 0
    corrected_dirs: set[Path] = set()
    corrected_errors: list[str] = []
    corrected_sources: set[str] = set()  # frames handed to the corrected writer
    if _coerce_bool(params.get("track_write_corrected_masks", False)) and needs_dense and write_outputs:
        if track_ooc:
            logger.warning("track_write_corrected_masks: not written by the out-of-core tracker; skipping")
        else:
            from bfs2.utils.tiff_writer import AsyncTiffWriter

            corrected_writer = AsyncTiffWriter(max_workers=2, compression=str(params.get("mask_compression", "zstd")))

    def _write_corrected(file_path: str, mask) -> None:
        # An optional export: a failure here is recorded (INCOMPLETE.txt below) and must not fail the frame.
        nonlocal corrected_written
        if corrected_writer is None:
            return
        target = corrected_mask_path(file_path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            corrected_dirs.add(target.parent)
            # minisblack: a stack of <= 4 planes would otherwise be saved as one RGB(A) page
            corrected_writer.write(target, np.asarray(mask), photometric="minisblack")
            corrected_written += 1
            corrected_sources.add(file_path)
        except Exception as e:
            logger.error(f"Corrected-mask export failed for {target.name}: {e}")
            corrected_errors.append(f"{target.name}: {e}")

    def _frame_array(mask):
        return mask if isinstance(mask, LazyLabels) else np.asarray(mask)

    def _correct(mask, timepoint: int, next_frame=None, frame_ahead=None):
        """The corrective passes on one frame, in order: bead erase, mitotic resplit, fragment merge, rejoin,
        merge split.

        ``mask`` is the dense frame, or out of core a ``LazyLabels`` one; each pass returns a new frame
        when it changes it, so an unchanged frame is the object it was given. ``next_frame`` returns the
        following frame's mask as read, for merge splits seeded by the next frame, and ``frame_ahead(k)`` the
        mask k frames on, for its backward splits (both None out of core).
        """
        # Fiducial beads, erased IN MEMORY before anything else looks at the frame.
        # Only whole tracks that stayed bright and small are listed; see
        # bfs2.tracking.bead_filter for why one frame cannot decide it.
        # With both passes on, the frame is indexed once (ndi.find_objects) for the bead erase,
        # the rejoin and the speck pass alike; see FragmentRejoiner.apply.
        frame_index: dict | None = {} if bead_remover is not None and rejoiner is not None else None
        if bead_remover is not None:
            mask = bead_remover.apply(_frame_array(mask), timepoint, index=frame_index)

        # Mitotic chromatin handed back from the neighbour that took it. Right after the
        # beads and before anything else rewrites the frame, so it sees the raw labels its
        # plan was keyed on; merge-split targets on the labels it rewrites were dropped
        # at planning (api._apply_corrective_passes).
        if mitotic_resplitter is not None:
            mask = mitotic_resplitter.apply(_frame_array(mask), timepoint)

        # Fragment correction, applied IN MEMORY. Writing corrected masks to
        # disk and re-reading them cost a full extra read+write of every
        # volume (~10 min on a 200 x 1.4 GB series) for no benefit: the second
        # pass is the only consumer, and its tracked masks are the artifact.
        if fragment_targets and fragment_union_max_voxels is not None:
            wanted = fragment_targets.get(timepoint)
            if wanted:
                from bfs2.segmentation.tracker_merge_correction import merge_fragment_labels

                # Bound to this group's device, and kept on the CPU in CPU mode.
                with bind_gpu_device(gpu_device):
                    mask, _merged, _skipped = merge_fragment_labels(
                        mask,
                        wanted,
                        union_max_voxels=fragment_union_max_voxels,
                        xp=np if gpu_device is None else None,
                    )
                if hasattr(mask, "get"):  # cupy -> host
                    mask = mask.get()

        # Prophase shards, rejoined in memory in the same place. Like fragment
        # correction this puts pieces back on their nucleus, so it runs before
        # merge splitting asks which nuclei a merged object contains. It is
        # called on EVERY frame, not just planned ones: it holds the previous
        # frame's mask, which is the evidence a shatter is judged against.
        if rejoiner is not None:
            mask = rejoiner.apply(_frame_array(mask), timepoint, index=frame_index)

        # Merge splitting, also in memory and in the same place, so a frame is
        # read once. It runs AFTER fragment correction: pieces belong back on
        # their nucleus before we ask which nuclei a merged object contains.
        if splitter is not None:
            with bind_gpu_device(gpu_device):
                mask = splitter.apply(_frame_array(mask), timepoint, next_frame=next_frame, frame_ahead=frame_ahead)
        return mask

    # The last frame the tracker took, as (timepoint, FrameTables): the next frame is scanned with it.
    ooc_last: tuple[int, FrameTables] | None = None

    def _ooc_scan(path: str, prev: tuple[int, FrameTables] | None, source=None, raw: bool = False):
        """``(scan, previous timepoint)`` of a frame with the frame before it, or ``(None, ...)`` when it cannot be read.

        ``source``: the frame as corrected (``LazyLabels.view()``) in place of its file. ``raw``: the mask
        alone, the frame the corrective passes start from.
        """
        image_path = intensity_images.get(str(path)) if tifffile is not None and not raw else None
        prev = None if raw else prev
        prev_t = None if prev is None else prev[0]
        try:
            scan = scan_frame(
                path if source is None else source,
                image_path,
                None if prev is None else prev[1],
                ram_bytes=ooc_ram_bytes,
                workers=ooc_workers,
                want_percentiles=label_percentiles is not None and not fragment_targets,
            )
        except NotImplementedError:
            raise
        except Exception as e:
            logger.error(f"ERROR loading {path}: {e}")
            return None, prev_t
        if debug_mode:
            logger.info(
                f"Scanned mask {path} out of core: shape={scan.tables.shape}, {scan.tables.n_foreground} "
                f"foreground voxels, {len(scan.border)} border labels"
            )
        return scan, prev_t

    def _track_ooc_frame(i: int, file_path: str, timepoint: int) -> list[int] | None:
        """Scan, extract, add and track one frame out of core; the committed timepoints, None if unreadable.

        The next frame's scan starts once this one's tables exist, while this one is tracked.
        """
        nonlocal ooc_last
        pending = prefetched.pop(i, None)
        if needs_dense:
            # The corrective passes need the frame before this one corrected, so only the mask-only
            # scan they start from is read ahead; the pair scan follows the corrections.
            raw, _ = pending.result() if pending is not None else _ooc_scan(file_path, None, raw=True)
            if i + 1 < len(file_list):
                prefetched[i + 1] = prefetch_pool.submit(_ooc_scan, file_list[i + 1][0], None, None, True)
            if raw is None:
                return None
            read_as = LazyLabels(raw)
            mask = _correct(read_as, timepoint)
            source = raw.tables.source if mask is read_as else mask.view()
            del raw, read_as, mask
            scan, prev_t = _ooc_scan(file_path, ooc_last, source=source)
        else:
            scan, prev_t = pending.result() if pending is not None else _ooc_scan(file_path, ooc_last)
            if prev_t != (None if ooc_last is None else ooc_last[0]):
                # Scanned against a frame the tracker never took (its processing failed): scan again.
                scan, prev_t = _ooc_scan(file_path, ooc_last)
            if i + 1 < len(file_list):
                following = ooc_last if scan is None else (timepoint, scan.tables)
                prefetched[i + 1] = prefetch_pool.submit(_ooc_scan, file_list[i + 1][0], following)
        if scan is None:
            return None
        _release_device_pools(DEVICE_CACHE_RELEASE_BYTES)
        with bind_gpu_device(gpu_device):
            nuclei = nuclei_from_scan(
                scan, timepoint, tracking_voxel_size, min_volume_um3, background=background_level(scan)
            )
            if label_percentiles is not None and not fragment_targets and scan.has_image:
                label_percentiles[timepoint] = label_percentiles_from_hist(scan)
                percentile_sources[timepoint] = (str(file_path), str(intensity_images[str(file_path)]))
            frame = {
                "prev_timepoint": prev_t,
                "overlaps": scan.overlaps,
                "footprint_r": footprint_correlations(scan),
            }
            tracker.add_timepoint(timepoint, nuclei, scan.tables, frame=frame)
            ooc_last = (timepoint, scan.tables)
            del frame, scan
            _release_device_pools(DEVICE_CACHE_RELEASE_BYTES)
            return tracker.track_timepoint(timepoint)

    def _reread_mask(path: str):
        """A committed frame the tracker no longer holds, read again from its file."""
        return (
            scan_frame(path, ram_bytes=ooc_ram_bytes, workers=ooc_workers).tables
            if track_ooc
            else read_frame(path).sparse
        )

    file_index = {int(tp): j for j, (_, tp) in enumerate(file_list)}
    for i, (file_path, timepoint) in enumerate(file_list):
        if progress_callback:
            try:
                progress_callback(i + 1, total_files, f"{position}_{channel}_T{timepoint:03d}")
            except Exception:
                pass

        try:
            if track_ooc:
                # Out of core: the frame as object tables, scanned in z-slabs with the frame before it.
                committed_tps = _track_ooc_frame(i, file_path, timepoint)
                if committed_tps is None:
                    failed_timepoints.append(timepoint)
                    logger.warning(f"Skipping timepoint {timepoint}: failed to load mask")
                    continue
                sparse = mask = None
            else:
                # This frame (prefetched on the previous iteration), then start the next one.
                pending = prefetched.pop(i, None)
                fr = pending.result() if pending is not None else _read_frame(file_path)
                read_on, gathered_on = gathered_on, None
                if i + 1 < len(file_list):
                    prev_idx = fr.sparse.idx if fr is not None and fr.has_image else None
                    prefetched[i + 1] = _submit_frame(prefetch_pool, file_list[i + 1][0], prev_idx)
                if fr is None:
                    # Counts as a failed timepoint: its nuclei are missing from the
                    # result exactly as if processing had raised.
                    failed_timepoints.append(timepoint)
                    logger.warning(f"Skipping timepoint {timepoint}: failed to load mask")
                    continue

                sparse, values, border, values_hist = fr.sparse, fr.values, fr.border, fr.values_hist
                mask = None
                if needs_dense:
                    # The corrective passes work on the dense frame. It is built on zeros, so only
                    # the pages holding foreground are ever written (SparseLabels.dense).
                    mask = read_as = fr.sparse.dense()

                    def _next_frame(i=i):
                        following = prefetched.get(i + 1)
                        read = following.result() if following is not None else None
                        return read.sparse.dense() if read is not None else None

                    def _frame_ahead(k, i=i, timepoint=timepoint):
                        # The mask as read k frames on, for the merge split's backward seeds. Found by
                        # timepoint, not list position, so a gap in the series cannot hand over another frame.
                        j = file_index.get(timepoint + k)
                        if j is None:
                            return None
                        if j == i + 1:
                            return _next_frame()
                        read = _read_frame(file_list[j][0])
                        return read.sparse.dense() if read is not None else None

                    mask = _correct(mask, timepoint, next_frame=_next_frame, frame_ahead=_frame_ahead)
                    _write_corrected(file_path, mask)

                    # Each pass copies the frame before it changes it, so a frame they left alone is
                    # still the array it was read as, and its foreground is the one read.
                    if mask is not read_as:
                        sparse, border, positions, values = corrected_foreground(fr, mask)
                        if positions is not None:  # voxels were erased: the image on the rest is counted again
                            values_hist = None
                            gathered_on = (timepoint, positions)
                    del read_as
                if gathered_on is None:
                    gathered_on = (timepoint, None)
                if not fr.has_image:
                    gathered_on = None

                # Extract nuclei, then run tracker operations on the assigned GPU.
                _release_device_pools(DEVICE_CACHE_RELEASE_BYTES)
                frame: dict[str, Any] = {"sparse": sparse, "values": values}
                background = None
                if values is not None:
                    background = sparse_background(
                        sparse.idx, values, fr.image_size, fr.image_dtype, fr.image_hist, fr.image, values_hist
                    )
                with bind_gpu_device(gpu_device):
                    nuclei = extract_nuclei_from_sparse(
                        sparse,
                        timepoint,
                        voxel_size=tracking_voxel_size,
                        min_volume_um3=min_volume_um3,
                        values=values,
                        background=background,
                        border=border,
                    )
                    if label_percentiles is not None and not fragment_targets and values is not None:
                        from bfs2.tracking.bead_filter import foreground_percentiles

                        _release_device_pools(DEVICE_CACHE_RELEASE_BYTES)
                        label_percentiles[timepoint] = foreground_percentiles(sparse.labels, values)
                        percentile_sources[timepoint] = (str(file_path), str(intensity_images[str(file_path)]))
                    if label_p95 is not None and values is not None and background is not None:
                        from bfs2.tracking.bead_filter import foreground_percentiles

                        _release_device_pools(DEVICE_CACHE_RELEASE_BYTES)
                        label_p95[timepoint] = {
                            k: v - float(background)
                            for k, v in foreground_percentiles(sparse.labels, values, 95.0).items()
                        }
                        label_p95_sources[timepoint] = str(intensity_images[str(file_path)])
                    # The image on the previous frame's foreground, for the division evidence of the
                    # pair: gathered while this frame was read, on the foreground that frame was read as.
                    if values is not None and tracker.footprint_timepoint is not None:
                        if read_on is not None and read_on[0] == tracker.footprint_timepoint and fr.at_prev is not None:
                            frame["at_prev"] = fr.at_prev if read_on[1] is None else fr.at_prev[read_on[1]]
                        else:  # the previous frame was not the one read before this one (it failed)
                            at_prev = gather_image(
                                intensity_images[str(file_path)], tracker.footprint_idx, sparse.shape
                            )
                            if at_prev is None:  # the pair loses its image evidence; the frame keeps its nuclei
                                tracker.forget_footprints()
                            else:
                                frame["at_prev"] = at_prev
                    # Each step's blocks are sized to its own arrays, so what extraction (or the
                    # percentiles) left cached is not what the image evidence asks for: released,
                    # the frame's device peak is one step's working set, not the sum of all three.
                    _release_device_pools(DEVICE_CACHE_RELEASE_BYTES)
                    tracker.add_timepoint(timepoint, nuclei, sparse, intensity=fr.image, frame=frame)
                    # The tracker keeps the frame's foreground and the image on it; the rest of the
                    # read (a dense image that could not be streamed, the histogram) goes now.
                    del frame, fr, values
                    _release_device_pools(DEVICE_CACHE_RELEASE_BYTES)
                    committed_tps = tracker.track_timepoint(timepoint)

            # Save committed frames
            for tp_commit in committed_tps if writes_tracked_masks else ():
                # Get committed mask from tracker cache or reload
                commit_mask = tracker.timepoint_masks.get(tp_commit, None)
                if commit_mask is None:
                    if tp_commit == timepoint and sparse is not None:
                        commit_mask = sparse
                    else:
                        try:
                            commit_path = next(fp for fp, tp in file_list if tp == tp_commit)
                            commit_mask = _reread_mask(commit_path)
                        except Exception:
                            commit_mask = sparse

                # Tracked mask with track ids, written a plane at a time
                if commit_mask is not None:
                    tracked_planes = _tracked_planes(tp_commit, commit_mask)

                    if write_outputs and save_tracked_masks and tifffile is not None:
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
                        _submit_tracked_mask(win_safe_path(tracked_mask_path), tracked_planes, tp_commit)

            # Clean up mask to save memory
            del mask
            _release_device_pools()

        except Exception as exc:
            if track_ooc and isinstance(exc, NotImplementedError):
                # An input out-of-core tracking cannot take: the run fails, not one frame. The prefetched
                # scan is stopped and the queued tracked-mask writes drained before the error leaves.
                prefetch_pool.shutdown(wait=True, cancel_futures=True)
                for writer in (mask_writer, corrected_writer):
                    if writer is not None:
                        try:
                            writer.close()
                        except Exception as close_exc:
                            logger.error(f"Mask writing failed while draining the writer: {close_exc}")
                raise
            failed_timepoints.append(timepoint)
            logger.error(
                f"Exception while processing timepoint {timepoint} for {position}_{channel}: "
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            )

    prefetch_pool.shutdown(wait=True, cancel_futures=True)
    prefetched.clear()

    # Each corrective gate tallies what it applied and what it skipped, and nothing ever
    # printed those tallies: three summary() methods were computed and discarded. That is
    # how ten planned splits disappeared across a 200-frame run without leaving a number
    # anywhere to notice them by. One line per active gate, per position, outside the
    # timepoint loop. Logged as whole dicts on purpose -- the three do not share keys
    # (BeadRemover reports no "skipped"), so reaching for one would raise on a real run.
    for gate_name, gate in (
        ("bead-filter", bead_remover),
        ("mitotic-resplit", mitotic_resplitter),
        ("fragment-rejoin", rejoiner),
        ("merge-split", splitter),
    ):
        if gate is not None:
            logger.info("[%s] %s", gate_name, gate.summary())

    # Flush any remaining uncommitted frames (global window mode only)
    if global_window > 0 and hasattr(tracker, "window_timepoints"):
        try:
            while len(tracker.window_timepoints) > 0:
                # The flush links the window's last frames back to back; released per frame
                # as in the loop above, or their cached blocks set the run's device peak.
                _release_device_pools()
                if len(tracker.window_timepoints) >= 2:
                    with bind_gpu_device(gpu_device):
                        committed_tps = tracker._optimize_window_and_commit_first()
                else:
                    # Final frame: just commit it
                    last_tp = tracker.window_timepoints.popleft()
                    committed_tps = [last_tp]

                for tp_commit in committed_tps if writes_tracked_masks else ():
                    try:
                        commit_path = next(fp for fp, tp in file_list if tp == tp_commit)
                    except StopIteration:
                        commit_path = file_list[0][0]
                    # The tracker still holds the mask it tracked this frame on, AFTER the
                    # in-memory corrections (beads erased, shards rejoined, merges split).
                    # Re-reading the file here returned the RAW segmentation, so the last
                    # window's worth of tracked masks in a corrective pass disagreed with
                    # tracking_data.json wherever a correction touched those frames.
                    commit_mask = tracker.timepoint_masks.get(tp_commit)
                    if commit_mask is None:
                        commit_mask = _reread_mask(commit_path)

                    if commit_mask is not None:
                        tracked_planes = _tracked_planes(tp_commit, commit_mask)

                        if write_outputs and save_tracked_masks and tifffile is not None:
                            base_name = Path(commit_path).stem
                            if base_name.endswith("_cp_masks"):
                                tracked_base_name = base_name[:-9] + "_tracked"
                            else:
                                tracked_base_name = base_name + "_tracked"

                            tracked_mask_path = position_output_dir / f"{tracked_base_name}.tif"

                            _submit_tracked_mask(win_safe_path(tracked_mask_path), tracked_planes, tp_commit)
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

    _release_device_pools()

    # Drain the async tracked-mask writer: all per-timepoint masks have been
    # submitted, so block until they are on disk before any step reads them back
    # (continuation relabel, debug-mask export). close() re-raises the first
    # background write failure. If a write failed mid-loop or draining fails, the
    # *_tracked.tif series is partial — record that so the steps that read the masks
    # back can skip rather than operate on incomplete data. (The loop and flush are
    # each fully try-guarded, so this drain always runs and the writer never leaks.)
    if corrected_writer is not None:
        try:
            corrected_writer.close()
            logger.info(f"Wrote {corrected_written} corrected segmentation mask(s) (track_write_corrected_masks)")
        except Exception as e:
            logger.error(f"Corrected-mask writing failed while draining the writer: {e}")
            corrected_errors.append(f"writer: {e}")
        # A frame that failed before export never reached the corrected writer.
        corrected_missing = corrected_errors + [
            f"T{tp}: frame failed before export" for path, tp in file_list if path not in corrected_sources
        ]
        if corrected_missing:
            # Leave a marker so nothing downstream reads a partial corrected series as complete.
            for folder in corrected_dirs:
                try:
                    (folder / "INCOMPLETE.txt").write_text(
                        "track_write_corrected_masks did not finish; this folder is missing frames:\n"
                        + "\n".join(corrected_missing[:50])
                        + "\n",
                        encoding="utf-8",
                    )
                except OSError as e:
                    logger.error(f"Could not mark {folder} as incomplete: {e}")
        else:
            # A complete rerun into the same folder must not keep an earlier run's marker.
            for folder in corrected_dirs:
                try:
                    (folder / "INCOMPLETE.txt").unlink(missing_ok=True)
                except OSError as e:
                    logger.error(f"Could not clear the stale incomplete marker in {folder}: {e}")
    tracked_masks_complete = not mask_writer_failed
    if mask_writer is not None:
        try:
            mask_writer.close()
        except Exception as e:
            tracked_masks_complete = False
            logger.error(f"Tracked-mask writing failed while draining the writer: {e}")
    if not tracked_masks_complete:
        written_labels.clear()  # a relabel sweep lists what each file really holds
    # Every frame is committed and written: nothing below reads the tracker's masks, and on a
    # lattice series the window still holds ~10 GB of them while the relabel workers run.
    tracker.release_frames()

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

    # Post-tracking division recovery: link a parent track that simply ENDED to the
    # two orphan tracks that are its daughters. Runs BEFORE the mitosis cleanup below
    # so the links it writes face the same daughter-length and multi-way gates as the
    # ones the per-frame detectors wrote.
    recovery_raw = params.get("track_division_recovery", False)
    recovery_on = (
        recovery_raw if isinstance(recovery_raw, bool) else str(recovery_raw).strip().lower() in ("true", "1", "yes")
    )
    if enable_mitosis and recovery_on:
        try:
            from .mitosis_detection import recover_missed_divisions

            # Its gates are in micrometres, so an unknown voxel size must skip the
            # pass, not silently substitute a plausible number for a measured one.
            recovery_voxel_xy = float(voxel_xy_raw) if voxel_xy_raw not in (None, "") else None
            if recovery_voxel_xy is None or recovery_voxel_xy <= 0:
                logger.warning(
                    "Division recovery skipped: voxel_xy_um is not set and every gate in that pass "
                    "is expressed in micrometres. Set voxel_xy_um on the Load Data page."
                )
            else:
                recovered = recover_missed_divisions(
                    tracker.tracks,
                    voxel_xy_um=recovery_voxel_xy,
                    voxel_z_um=(
                        float(params.get("voxel_z_um")) if params.get("voxel_z_um") not in (None, "") else None
                    ),
                    max_daughter_dist_um=float(params.get("track_division_recovery_max_dist_um", 11.0)),
                    conservation_min=float(params.get("track_division_recovery_conservation_lo", 0.60)),
                    conservation_max=float(params.get("track_division_recovery_conservation_hi", 1.25)),
                    daughter_ratio_max=float(params.get("track_division_recovery_ratio_max", 1.5)),
                )
                if recovered:
                    logger.info(f"Division recovery: linked {recovered} division(s) that had no lineage link")
        except Exception as e:
            logger.warning(f"Division recovery failed: {e}")
            if debug_mode:
                logger.debug(traceback.format_exc())

    # Divisions planned in pass 1 as a nucleus shedding a bead: detach the bead child and
    # absorb the nucleus child into the parent. Then the lineage a bead hid: a nucleus whose
    # track followed the bead off it, and divisions whose second daughter fused with a bead.
    # Then sisters crossed between two neighbouring divisions. All move labels between
    # tracks, so the written masks follow; with an incomplete series that relabel cannot be
    # done, so the moves are not made (the detach still is).
    can_move = tracked_masks_complete or not writes_tracked_masks
    track_moves: list[tuple[int, int, int]] = []
    # Every rename below that the written masks must follow -- bead lineage moves, merge-hidden
    # rejoins, renames after a frame was written, the continuation merge -- is composed here per
    # frame and applied in ONE sweep after the continuation merge. Each used to rewrite its own
    # frames as it ran, so a frame several of them touched was read, relabelled and written once
    # per step: 15 min of relabelling at the end of the AICS61 run where one sweep takes ~5.
    pending_relabels: dict[int, dict[int, int]] = {}

    def _defer_relabel(remap: dict[int, int], timepoints) -> None:
        _compose_frame_remaps(pending_relabels, remap, timepoints)

    if params.get("_bead_split_children"):
        try:
            from .bead_filter import detach_bead_children

            detach_bead_children(
                tracker.tracks, params["_bead_split_children"], moves=track_moves if can_move else None
            )
        except Exception as e:
            logger.warning(f"Bead-split detach failed: {e}")
            logger.debug(traceback.format_exc())
    if params.get("_bead_hidden_lineage") and can_move:
        try:
            from .bead_filter import apply_bead_hidden_lineage

            next_id = max([int(getattr(tracker, "next_track_id", 1)), *(int(t) + 1 for t in tracker.tracks)])
            track_moves.extend(apply_bead_hidden_lineage(tracker.tracks, params["_bead_hidden_lineage"], next_id))
            tracker.next_track_id = max([next_id, *(int(t) + 1 for t in tracker.tracks)])
        except Exception as e:
            logger.warning(f"Bead-hidden lineage failed: {e}")
            logger.debug(traceback.format_exc())
    # Two neighbours dividing in the same frame with their daughters crossed.
    if can_move and voxel_xy_raw not in (None, ""):
        try:
            from .mitosis_detection import repair_crossed_sisters

            next_id = max([int(getattr(tracker, "next_track_id", 1)), *(int(t) + 1 for t in tracker.tracks)])
            track_moves.extend(
                repair_crossed_sisters(
                    tracker.tracks,
                    voxel_xy_um=float(voxel_xy_raw),
                    voxel_z_um=(
                        float(params.get("voxel_z_um")) if params.get("voxel_z_um") not in (None, "") else None
                    ),
                    next_track_id=next_id,
                    reclaim_from_continuing=_flt_bool("track_reclaim_stolen_daughters", False),
                    lag_frames=_flt_int("track_reclaim_lag_frames", 0),
                )
            )
            tracker.next_track_id = max([next_id, *(int(t) + 1 for t in tracker.tracks)])
        except Exception as e:
            logger.warning(f"Crossed-sister repair failed: {e}")
            logger.debug(traceback.format_exc())
    # A "division" whose daughter carries on as a neighbour that ended the same frame.
    if can_move and voxel_xy_raw not in (None, ""):
        try:
            from .false_division import detach_neighbour_pieces, return_daughters_to_ended_neighbours

            vz_um = float(params.get("voxel_z_um")) if params.get("voxel_z_um") not in (None, "") else None
            track_moves.extend(
                return_daughters_to_ended_neighbours(tracker.tracks, voxel_xy_um=float(voxel_xy_raw), voxel_z_um=vz_um)
            )
            track_moves.extend(
                detach_neighbour_pieces(tracker.tracks, voxel_xy_um=float(voxel_xy_raw), voxel_z_um=vz_um)
            )
        except Exception as e:
            logger.warning(f"False-division repair failed: {e}")
            logger.debug(traceback.format_exc())
    if track_moves and writes_tracked_masks:
        try:
            from .bead_filter import split_remaps

            start = min(tp for _old, _new, tp in track_moves)
            involved = {t for old, new, _tp in track_moves for t in (old, new)}
            moved = {int(n.timepoint) for t in involved for n in tracker.tracks.get(t, ()) if int(n.timepoint) >= start}
            by_remap: dict[tuple, set[int]] = {}
            for tp, remap in split_remaps(track_moves, moved).items():
                by_remap.setdefault(tuple(sorted(remap.items())), set()).add(tp)
            for remap_items, tps in by_remap.items():
                _defer_relabel(dict(remap_items), tps)
        except Exception as e:
            logger.warning(f"Relabeling masks after bead lineage moves failed: {e}")
            logger.debug(traceback.format_exc())

    # A track that ends and the one newborn that must be its continuation (a centroid jump
    # past the search radius). Only written when the continuation merge will fold it --
    # after division recovery, so a division claims its two newborns first.
    if str(params.get("track_merge_continuations", False)).strip().lower() in ("true", "1", "yes"):
        try:
            from .mitosis_detection import link_unique_breaks

            relink_voxel_xy = float(voxel_xy_raw) if voxel_xy_raw not in (None, "") else None
            if relink_voxel_xy and relink_voxel_xy > 0:
                link_unique_breaks(
                    tracker.tracks,
                    voxel_xy_um=relink_voxel_xy,
                    voxel_z_um=(
                        float(params.get("voxel_z_um")) if params.get("voxel_z_um") not in (None, "") else None
                    ),
                )
        except Exception as e:
            logger.warning(f"Break relinking failed: {e}")
            logger.debug(traceback.format_exc())

        # A nucleus fused into a neighbour for a frame or two comes back under a new id; give
        # it the old one. Moves whole tracks, so the written masks follow. Not in a planning
        # pass: pass 2's merge-split plans from exactly these ends and births, and splits them.
        if not params.get("_planning_pass") and (tracked_masks_complete or not writes_tracked_masks):
            try:
                from .mitosis_detection import rejoin_merge_hidden_tracks

                rejoin_voxel_xy = float(voxel_xy_raw) if voxel_xy_raw not in (None, "") else None
                if rejoin_voxel_xy and rejoin_voxel_xy > 0:
                    rejoin_moved: set[int] = set()
                    rejoined = rejoin_merge_hidden_tracks(
                        tracker.tracks,
                        voxel_xy_um=rejoin_voxel_xy,
                        voxel_z_um=(
                            float(params.get("voxel_z_um")) if params.get("voxel_z_um") not in (None, "") else None
                        ),
                        moved_timepoints=rejoin_moved,
                        max_frames=_flt_int("track_merge_hidden_max_frames", 2),
                        newborn_daughters=_flt_bool("track_merge_hidden_newborn_daughters", False),
                    )
                    if rejoined and writes_tracked_masks:
                        _defer_relabel(rejoined, rejoin_moved)
            except Exception as e:
                logger.warning(f"Merge-hidden rejoin failed: {e}")
                logger.debug(traceback.format_exc())

    # A short observation can end because segmentation fused it into a neighbour.
    # Preserve evidence before either length-based cleanup can erase that history.
    from .terminal_merge import find_terminal_merges

    merge_min_length = max(flt_min_len, _flt_int("min_daughter_track_length", 2) if enable_mitosis else 1)
    evidence_files = [(path, tp) for path, tp in file_list if tp not in failed_timepoints]
    terminal_merges = {}
    if write_outputs:
        try:
            terminal_merges = find_terminal_merges(tracker.tracks, evidence_files, merge_min_length)
        except Exception as e:
            logger.warning(f"Terminal-merge detection failed; no short tracks are protected from cleanup: {e}")
            logger.debug(traceback.format_exc())
    for tid, evidence in terminal_merges.items():
        max(tracker.tracks[tid], key=lambda n: n.timepoint).terminal_merge = evidence

    if enable_mitosis and terminal_merges:
        from .mitosis_detection import repair_terminal_merge_daughters

        # Optional: a failed repair keeps the detected evidence, so cleanup still protects those daughters.
        try:
            repair_terminal_merge_daughters(
                tracker.tracks,
                set(terminal_merges),
                search_radius=tracker.search_radius,
                z_scale=tracker.z_scale,
            )
        except Exception as e:
            logger.warning(f"Terminal-merge daughter repair failed; detected merge evidence is kept: {e}")
            logger.debug(traceback.format_exc())

    # A daughter that fuses back into its own sister within a few frames was half of its
    # mother, cut in two by segmentation. The one-frame case is in the evidence above.
    sister_refusions = {}
    refusion_max_frames = _flt_int("track_sister_refusion_max_frames", 1)
    if enable_mitosis and write_outputs and refusion_max_frames > 1:
        from .terminal_merge import find_sister_refusions

        try:
            sister_refusions = find_sister_refusions(tracker.tracks, evidence_files, refusion_max_frames)
        except Exception as e:
            logger.warning(f"Sister re-fusion detection failed; no multi-frame daughter is detached for it: {e}")
            logger.debug(traceback.format_exc())

    # Post-tracking mitosis cleanup
    if enable_mitosis:
        try:
            from .track_postprocessing import clean_mitotic_lineages

            birth_order_raw = params.get("track_division_birth_order", False)
            cleanup_stats = clean_mitotic_lineages(
                tracks_dict=tracker.tracks,
                terminal_merge_candidates=set(terminal_merges),
                sister_refusions=sister_refusions,
                min_daughter_track_length=int(params.get("min_daughter_track_length", 2)),
                max_daughters_per_parent=2,
                min_daughter_volume_um3=min_volume_um3,
                drop_daughters_born_early=(
                    birth_order_raw
                    if isinstance(birth_order_raw, bool)
                    else str(birth_order_raw).strip().lower() in ("true", "1", "yes")
                ),
            )
            if any(v > 0 for v in cleanup_stats.values()):
                logger.info(f"Mitosis cleanup: {cleanup_stats}")
        except Exception as e:
            logger.warning(f"Mitosis cleanup failed: {e}")
            if debug_mode:
                logger.debug(traceback.format_exc())

    # Bring the written masks in line with every rename made after their frame was
    # committed -- a fold inside a later frame's match, outlier splitting, mitosis cleanup.
    # The continuation merge and id compaction below relabel the masks themselves, so they
    # need the masks and tracker.tracks to agree first.
    if writes_tracked_masks and tracked_masks_complete:
        corrections = tracker.tracked_mask_corrections()
        # The corrections are the whole diff between the written labels and the tracks, so they
        # already hold every rename deferred above (bead lineage moves, merge-hidden rejoins).
        # Composing both applied a chain twice: a handoff's {1: 7, 2: 1} became {1: 7, 2: 7}.
        pending_relabels.clear()
        if corrections:
            for tp, remap in corrections.items():
                _defer_relabel(remap, (tp,))
            logger.info(
                "%d tracked mask(s) hold nuclei that changed track after the frame was written (%d nuclei)",
                len(corrections),
                sum(len(r) for r in corrections.values()),
            )

    # Continuation-relabel merge, deliberately BEFORE the quality post-filter below.
    #
    # The order used to be the other way round and it cost whole nuclei. The filter
    # deletes short tracks, so a continuation child that lived only a frame or two was
    # already gone by the time this ran and could never be folded into its parent; the
    # parent then ended early, and the filter's deletion left a dangling children_ids
    # entry behind it. A reviewed run lost a nucleus off its final two frames exactly
    # that way -- track 98 named child 525 at T298, and 525 was filtered as too short.
    #
    # Running first also means the statistics computed further down count the merged
    # tracks. Computed after the merge, they reported 384 tracks for a tracking_data.json
    # that held 380 -- two artifacts of one run disagreeing about its own track count.
    # It runs TWICE, once either side of the filter, because neither position alone is
    # enough and the two catch different things.
    #
    # Before: the filter deletes short tracks, so a continuation child that lived a frame
    # or two would be gone before it could be folded in.
    #
    # After: a parent the division detector linked to two daughters is a DIVISION, not a
    # single-child relabel, so this pass skips it. When the filter then deletes the short
    # second daughter, what remains IS a single-child relabel -- but the first pass has
    # already run. Track 301 -> 435 (ratio 0.683, recovering to 0.940) was accepted by a
    # replay of the planner on the finished data yet never merged in the run, for exactly
    # that reason, and a reviewer had flagged it by hand.
    #
    # Calling it again is cheap and safe: it rebuilds its graph, spans and volumes from
    # tracker.tracks each time and holds no state between calls, and a second call with
    # nothing left to merge returns an empty remap.
    #
    # The two passes ACCUMULATE their remaps and the masks are relabeled once, after both.
    # Relabeling per pass cost 7.7 min then a further 4.7 for the second, because the second
    # pass's children sit inside frames the first had already rewritten -- the same files
    # read, LUT'd and written twice. One composed pass touches each file at most once.
    merge_cont_raw = params.get("track_merge_continuations", False)
    merge_continuations = (
        str(merge_cont_raw).strip().lower() in ("true", "1", "yes")
        if not isinstance(merge_cont_raw, bool)
        else merge_cont_raw
    )
    continuation_remap: dict[int, int] = {}
    continuation_tps: set[int] = set()

    def _merge_continuation_relabels(when: str) -> None:
        nonlocal continuation_remap
        try:
            remap = tracker.merge_continuation_relabels(
                max_gap=int(params.get("track_continuation_max_gap", 2)),
                ratio_lo=float(params.get("track_continuation_ratio_lo", 0.7)),
                ratio_hi=float(params.get("track_continuation_ratio_hi", 1.4)),
                max_dist_um=float(params.get("track_continuation_max_dist_um", 15.0)),
                voxel_um=float(voxel_xy_raw) if voxel_xy_raw not in (None, "") else 0.145,
                voxel_z_um=(float(params.get("voxel_z_um")) if params.get("voxel_z_um") not in (None, "") else None),
            )
            if remap:
                logger.info("Continuation merge (%s the quality filter): folded %d track(s)", when, len(remap))
                continuation_remap = _compose_remaps(continuation_remap, remap)
                # .update(), not |=. On a bare name `x |= y` is `x = x | y`, an ASSIGNMENT,
                # which makes continuation_tps local to this closure and unbound -- so the
                # first merge would raise UnboundLocalError, the except below would swallow
                # it as a "merge failed", and every mask relabel would be silently skipped.
                # ruff F823 caught it; no test did, because nothing exercises this closure.
                continuation_tps.update(tracker.last_continuation_timepoints)
        except Exception as e:
            logger.warning(f"Continuation-relabel merge ({when} the quality filter) failed: {e}")
            logger.debug(traceback.format_exc())

    if merge_continuations:
        _merge_continuation_relabels("before")

    # WPS-H7: track quality post-filters. Runs AFTER mitosis cleanup (so the
    # division-artifact gate sees the cleaned lineage) and BEFORE statistics are
    # computed (so stats/tracking_data.json reflect the filtered set). The final
    # export reconciliation below removes excluded labels from the written masks.
    # The whole block is skipped unless at least one gate is enabled, so it is a
    # true no-op at disabled defaults.
    if write_outputs and any_filter_enabled and tracker.tracks:
        try:
            from .track_postprocessing import filter_tracks_by_rules

            try:
                _stack = strip_stack(file_list[0][0])
                if _stack is not None:
                    image_shape = tuple(_stack.shape)
                else:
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
                terminal_merge_candidates=set(terminal_merges),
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
                series_bounds=(min(tp for _, tp in file_list), max(tp for _, tp in file_list)) if file_list else None,
            )
            tracker.tracks = kept
            logger.info(f"Track post-filter: kept {len(kept)}/{before_n} tracks; removed={removed_counts}")
        except Exception as e:
            logger.warning(f"Track post-filter failed: {e}")
            if debug_mode:
                logger.debug(traceback.format_exc())

    # Second continuation pass, now that the filter has pruned the lineage. A parent whose
    # short second daughter was just deleted is no longer a division; it is a single-child
    # relabel the first pass could not see. Runs before the statistics below so they count
    # the merged set.
    if merge_continuations:
        _merge_continuation_relabels("after")

        # Now apply BOTH passes to the written masks in a single sweep. Must happen before
        # the id compaction further down, which relabels the same files and has to see the
        # merged label space.
        if continuation_remap and writes_tracked_masks:
            if tracked_masks_complete:
                logger.info(
                    "Continuation merge: relabeling %d timepoint(s) for %d folded track(s)",
                    len(continuation_tps),
                    len(continuation_remap),
                )
                _defer_relabel(continuation_remap, continuation_tps)
            else:
                logger.warning(
                    "Skipping continuation-relabel of tracked masks: the *_tracked.tif "
                    "series is incomplete (async writer reported a failure)."
                )

    if pending_relabels:
        n_files = _apply_tracked_mask_corrections(
            position_output_dir, pending_relabels, labels_by_tp=written_labels, stream_to_file=track_ooc
        )
        logger.info("Relabeled %d tracked mask(s) for every rename made after their frame was written", n_files)

    # Compact the ids once every deletion has happened -- mitosis rewiring,
    # fragment correction, the continuation merge and the quality filters all
    # remove tracks and leave holes behind -- and BEFORE the statistics, fiducial
    # and debug-mask outputs below, which all carry track ids and must agree with
    # tracking_data.json and the tracked masks. Gated so an existing project's
    # label space does not shift underneath saved annotations without being asked.
    if str(params.get("track_compact_ids", False)).strip().lower() in ("true", "1", "yes"):
        try:
            survivor_old_ids = {int(t) for t in tracker.tracks}
            id_remap = compact_track_ids(tracker.tracks)
            if id_remap and writes_tracked_masks and not tracked_masks_complete:
                # Renumbering the JSON while the masks keep their old ids would make the two
                # disagree, so leave both as they are rather than apply and then undo.
                logger.warning(
                    "Skipping track-id compaction: the *_tracked.tif series is incomplete, so the "
                    "JSON and the masks would disagree. The JSON keeps the original ids."
                )
                id_remap = {}
            if id_remap:
                tracker.tracks = apply_track_id_remap(tracker.tracks, id_remap)
                logger.info(
                    "Compacted track ids: %d tracks renumbered to a contiguous 1..%d (%d ids moved)",
                    len(tracker.tracks),
                    len(tracker.tracks),
                    len(id_remap),
                )
                if writes_tracked_masks:
                    if tracked_masks_complete:
                        _relabel_tracked_masks(
                            position_output_dir,
                            id_remap,
                            keep_old_ids=survivor_old_ids,
                            orphan_floor=len(tracker.tracks),
                            labels_by_tp=written_labels,
                            stream_to_file=track_ooc,
                        )
                    else:
                        logger.warning(
                            "Skipping track-id compaction of the tracked masks: the "
                            "*_tracked.tif series is incomplete, so the JSON and the masks "
                            "would disagree. The JSON keeps the original ids."
                        )
                        tracker.tracks = apply_track_id_remap(tracker.tracks, {v: k for k, v in id_remap.items()})
        except Exception as e:
            raise RuntimeError("Track-id compaction failed; final export aborted") from e

    # A curated lineage replaces the tracker's, last of all, so every output below -- statistics,
    # tracking_data.json, the LUT and the GEFF -- is written from it by the usual writers. Never on
    # a planning pass: that one only feeds the corrective planners.
    lineage_override: dict[str, Any] | None = None
    override_path = str(params.get("track_lineage_override_csv") or "").strip()
    if override_path and not params.get("_planning_pass"):
        lineage_override = _apply_lineage_override(
            tracker,
            override_path,
            position_output_dir.name,
            position_output_dir,
            masks_written=writes_tracked_masks,
            masks_complete=tracked_masks_complete,
            written_labels=written_labels,
            stream_to_file=track_ooc,
        )

    # Reconcile after every rename/override, before publishing final metadata.
    if writes_tracked_masks:
        _reconcile_final_masks(
            position_output_dir,
            tracker.tracks,
            written_labels,
            file_list,
            tracked_masks_complete,
            stream_to_file=track_ooc,
            failed_timepoints=failed_timepoints,
        )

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

            # Fiducial beads are deliberately KEPT in the masks so stage-drift correction has
            # fixed references, but they are not nuclei: leaving them in the nuclei statistics
            # skews every population measure. They are excluded by (timepoint, label id) --
            # retention works by leaving those detections to be tracked afresh, so their track
            # ids are reassigned each pass and only the segmentation label still identifies
            # them. The tracked masks and tracking_data.json keep them; only these CSVs do not.
            stats_tracks, stats_frames = _exclude_fiducials(
                tracker.tracks, tracker.timepoint_nuclei, params.get("_bead_fiducial_labels") or {}
            )

            # GPU-optimized batch computation
            with bind_gpu_device(gpu_device):
                track_stats = compute_track_statistics_gpu(stats_tracks, use_gpu=True, spacing_zyx=spacing_zyx)
                frame_stats = compute_frame_statistics_gpu(stats_tracks, stats_frames, use_gpu=True)

            # Generate DataFrames
            position_key_str = f"{position}_{channel}"
            try:
                voxel_volume_um3 = float(params.get("voxel_xy_um")) ** 2 * float(params.get("voxel_z_um"))
            except (TypeError, ValueError):  # absent or blank voxel sizes: no volume_um3 column
                voxel_volume_um3 = None
            tracking_df = generate_statistics_dataframe(
                track_stats, position_id=position_key_str, units=stats_units, voxel_volume_um3=voxel_volume_um3
            )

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

        # Deliberately OUTSIDE the try above. A failure here is not a statistics failure and
        # must not be reported as one, and the drift references still have to be recorded
        # when the statistics computation is what failed.
        _write_fiducials_csv(
            position_output_dir,
            f"{position}_{channel}",
            tracker.timepoint_nuclei,
            params.get("_bead_fiducial_labels") or {},
        )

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
        # The folder this group's tracking_data.json was written to. The corrective-pass
        # planners read it back from HERE, never from a guessed layout.
        "position_output_dir": str(position_output_dir),
        "label_percentiles": label_percentiles or {},
        "percentile_sources": percentile_sources,
        "label_p95": label_p95 or {},
        "label_p95_sources": label_p95_sources,
        "lineage_override": lineage_override,
    }


def _fragment_union_max_voxels(params: dict[str, Any]) -> int | None:
    """The fragment-union cap in voxels, or None when the voxel volume is unknown.

    The cap is configured in um^3. ``_voxel_volume_um3`` is set by the api planner; a
    direct caller may only pass ``voxel_xy_um``/``voxel_z_um``. Dividing by a stand-in
    of 1.0 would read um^3 as voxels -- a cap ~300x too small on a 0.145 um lattice.
    """
    cap_um3 = float(params.get("fragment_union_max_um3", params.get("track_fragment_union_max_um3", 1600.0)))
    try:
        voxel_um3 = float(params.get("_voxel_volume_um3") or 0.0)
        if not voxel_um3 > 0:
            xy = float(params.get("voxel_xy_um") or 0.0)
            z = float(params.get("voxel_z_um") or 0.0)
            voxel_um3 = xy * xy * z
    except (TypeError, ValueError):
        return None
    if not (voxel_um3 > 0 and np.isfinite(voxel_um3)):
        return None
    return int(round(cap_um3 / voxel_um3))


def _exclude_fiducials(
    tracks: dict[int, list[Any]],
    timepoint_nuclei: dict[int, list[Any]],
    fiducial_labels: dict[int, set[int]],
) -> tuple[dict[int, list[Any]], dict[int, list[Any]]]:
    """Nuclei-only views of ``tracks`` and ``timepoint_nuclei`` for the statistics writers.

    Fiducial beads are deliberately KEPT in the masks so stage-drift correction has fixed
    references, but they are not nuclei: reporting them alongside nuclei skews every
    population measure. Both views are filtered -- excluding them from the per-track
    statistics alone would leave them counted in the per-frame object totals.

    Keyed by ``(timepoint, label id)``, never by track id: retention works by leaving those
    detections in the mask to be tracked afresh, so their track ids are reassigned on every
    pass and only the segmentation label still identifies them.

    Returns the inputs unchanged when nothing is retained, and never mutates them -- the
    fiducials must survive in the tracked masks and tracking_data.json.
    """
    if not fiducial_labels:
        return tracks, timepoint_nuclei

    def keep(nuclei: list) -> list:
        return [n for n in nuclei if int(n.label_id) not in fiducial_labels.get(int(n.timepoint), ())]

    kept_tracks = {tid: remaining for tid, nuclei in tracks.items() if (remaining := keep(nuclei))}
    kept_frames = {tp: keep(nuclei) for tp, nuclei in timepoint_nuclei.items()}
    logger.info(
        "Statistics exclude %d fiducial detection(s) over %d frame(s): %d of %d tracks reported as nuclei",
        sum(len(v) for v in fiducial_labels.values()),
        len(fiducial_labels),
        len(kept_tracks),
        len(tracks),
    )
    return kept_tracks, kept_frames


def _write_fiducials_csv(
    position_output_dir: Path,
    position_id: str,
    timepoint_nuclei: dict[int, list[Any]],
    fiducial_labels: dict[int, set[int]],
) -> int:
    """Record which detections are the retained drift fiducials. Returns rows written.

    Retention on its own is not usable downstream. The beads are deliberately left in the
    masks, but their track ids are reassigned on every pass, so nothing in the output said
    WHICH objects are the fixed references -- a drift correction had to re-derive them by
    guessing at "small and barely moving", which is exactly the classification this stage
    already performed and then discarded.

    Nothing is written when no fiducial was retained: an empty file reads as "beads were
    kept and none qualified", which is a different statement from "none were kept", and a
    consumer cannot tell those apart.
    """
    if not fiducial_labels:
        return 0

    import pandas as pd

    rows = []
    for timepoint in sorted(timepoint_nuclei):
        wanted = fiducial_labels.get(int(timepoint)) or ()
        for n in timepoint_nuclei[timepoint]:
            if int(n.label_id) not in wanted:
                continue
            centroid = tuple(n.centroid) if n.centroid is not None else (None, None, None)
            rows.append(
                {
                    "position": position_id,
                    "timepoint": int(n.timepoint),
                    "track_id": n.track_id,
                    "label_id": int(n.label_id),
                    "centroid_z": centroid[0],
                    "centroid_y": centroid[1],
                    "centroid_x": centroid[2],
                    "volume_um3": n.volume_um3,
                }
            )
    if not rows:
        return 0
    path = position_output_dir / "fiducials.csv"
    pd.DataFrame(rows).to_csv(win_safe_path(path), index=False)
    logger.info("Saved %d fiducial detection(s) for drift correction: %s", len(rows), path)
    return len(rows)


def _summary_for_disk(summary: dict[str, Any], all_results: list[dict[str, Any]]) -> dict[str, Any]:
    """The tracking summary as it is written to ``tracking_summary.json``.

    Drops the tracker objects, which are not serializable, and drops internal plumbing
    keys from ``params``. One of those is huge: a corrective pass hands the next one its
    per-timepoint, per-label volume map through params, which serialized to 955 KB and
    blew this artifact up 537x (2 KB -> 1.2 MB) on a real 200-frame run. Only the WRITTEN
    copy is filtered -- the in-memory dict is what the nested pass reads.
    """
    out = {k: v for k, v in summary.items() if k != "position_results"}
    out["position_results"] = [{k: v for k, v in r.items() if k != "tracker"} for r in all_results]
    if isinstance(out.get("params"), dict):
        out["params"] = {k: v for k, v in out["params"].items() if not k.startswith("_")}
    return out


def run_tracking(
    input_dir: Path,
    output_dir: Path,
    params: dict[str, Any],
    progress_callback: Callable | None = None,
    output_callback: Callable | None = None,
    fragment_targets: dict[int, set[int]] | None = None,
    bead_targets: dict[int, set[int]] | None = None,
    rejoin_targets: dict[int, set[int]] | None = None,
    split_targets: dict[int, dict[int, list[int]]] | None = None,
    mitotic_targets: dict[int, list[Any]] | None = None,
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
    try:
        radius_params: dict[str, Any] | None = {"z_scale": _resolve_z_scale(params)}
    except ValueError:
        # Undefined voxel sampling fails each position group with its own name, as before;
        # the estimate here then measures marker spacing isotropically.
        radius_params = None
    search_radius = _resolve_search_radius(search_radius, mask_files, radius_params, ooc_params=params)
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
                fragment_targets=fragment_targets,
                bead_targets=bead_targets,
                rejoin_targets=rejoin_targets,
                split_targets=split_targets,
                mitotic_targets=mitotic_targets,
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
            json.dump(_summary_for_disk(summary, all_results), f, indent=2)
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
