"""Tracker-driven merge correction (WS3).

The tracker records, per timepoint, the segmentation labels it believes are
**under-segmented merges** (two nuclei fused into one) in
``frame_statistics.csv``'s ``merged_object_ids`` — a temporal-continuity signal
that catches merges the per-frame segmentation detector misses (a merge shows up
as a *lost* neighbour track). This module feeds those flagged labels back into the
existing targeted 3D-flow re-segmentation to split them, producing corrected masks
that can be re-tracked.

Unlike the in-segmentation merge path (which runs on the cropped/pre-upsample
volume), this operates in the **saved ``_cp_masks.tif`` label space** — the same
space ``merged_object_ids`` live in — using the matching preprocessed intensity
volume (the segmentation input, ``preprocessed/<variant>/`` where the segmented
folder is ``<variant>_3d_flows``). The pure helpers (variant resolution, bbox,
target parsing) are unit-testable; the re-segmentation itself needs a Cellpose
model + GPU.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.tracking.sparse_labels import as_mask_labels

logger = logging.getLogger(__name__)


def intensity_variant_from_segmented(segmented_variant: str) -> str:
    """Map a segmented folder name to its preprocessed intensity variant.

    Segmentation writes masks under ``segmented/<variant>_3d_flows`` (or
    ``_2d_stitched``); the matching intensity volume the model saw is
    ``preprocessed/<variant>``. Strips the known segmentation-method suffix.
    """
    for suffix in ("_3d_flows", "_2d_stitched"):
        if segmented_variant.endswith(suffix):
            return segmented_variant[: -len(suffix)]
    return segmented_variant


def merged_targets_from_frame_stats(frame_rows: list[dict]) -> dict[int, list[int]]:
    """Parse ``{timepoint: [merged label ids]}`` from ``frame_statistics.csv`` rows.

    Reads the ``merged_object_ids`` column (``";"``-separated mask labels). Rows
    with no merges are omitted.
    """
    out: dict[int, list[int]] = {}
    for row in frame_rows or []:
        ids_str = str(row.get("merged_object_ids", "") or "").strip()
        if not ids_str:
            continue
        try:
            tp = int(float(str(row.get("timepoint")).strip()))
        except (TypeError, ValueError):
            continue
        labels = [int(x) for x in ids_str.split(";") if x.strip().lstrip("-").isdigit()]
        labels = [x for x in labels if x > 0]
        if labels:
            out[tp] = labels
    return out


def bbox_from_label(mask: np.ndarray, label: int) -> tuple[int, int, int, int, int, int] | None:
    """Return ``(z0, y0, x0, z1, y1, x1)`` (half-open) around ``label`` in a 3D mask.

    ``None`` when the label is absent. This is the ``bbox`` the re-segmentation crop
    helpers expect (max indices are exclusive, matching the in-pipeline detector).
    """
    coords = np.where(mask == label)
    if coords[0].size == 0:
        return None
    z0, y0, x0 = (int(c.min()) for c in coords)
    z1, y1, x1 = (int(c.max()) + 1 for c in coords)
    return (z0, y0, x0, z1, y1, x1)


def correct_merged_mask(
    mask: np.ndarray,
    volume: np.ndarray,
    merged_labels: list[int],
    model: Any,
    *,
    anisotropy: float,
    gpu_device: int | None = None,
    padding: tuple[int, int, int] = (1, 1, 1),
    min_overlap_ratio: float = 0.5,
    reseg_batch_size: int = 16,
    crop_preprocess_kwargs: dict | None = None,
    eval_kwargs: dict | None = None,
) -> tuple[np.ndarray, int, list[int]]:  # pragma: no cover - requires cellpose + GPU
    """Split the given merged ``label`` ids in ``mask`` via targeted re-segmentation.

    Reuses the same low-level re-seg functions as the in-segmentation path; each
    flagged label is cropped from the (matching) intensity ``volume``, re-segmented
    with the nuclei model, and its fragments written back over the label's footprint.

    ``eval_kwargs`` overrides the cellpose eval settings — ``flow_threshold``,
    ``cellprob_threshold``, ``min_size``, ``flow3D_smooth``. Retrying an object
    with different values is the whole point of an interactive re-segmentation:
    the defaults are what already failed to split it.

    Returns ``(corrected_mask, n_labels_split, new_object_ids)``. The ids are
    returned rather than discarded because a caller showing the result needs to
    select one to display, and re-deriving them from the mask afterwards means
    guessing which labels are new.
    """
    from .cellpose_wrapper import eval_3d_flows_for_resegmentation
    from .merge_resegmentation import create_merged_nucleus_crop_gpu, integrate_resegmented_results_gpu
    from .percentile_stretch import preprocess_merged_nucleus_crop

    if mask.shape != volume.shape:
        raise ValueError(
            f"mask shape {mask.shape} != intensity volume shape {volume.shape}; "
            "the intensity volume must be in the same (saved-mask) coordinate space."
        )

    n_split = 0
    all_new_ids: list[int] = []
    new_id_start = int(mask.max()) + 1
    for label in merged_labels:
        bbox = bbox_from_label(mask, int(label))
        if bbox is None:
            logger.warning(f"Label {label} is not in the mask; nothing to re-segment")
            continue
        merged_info = {"obj_id": int(label), "bbox": bbox}
        crop, _binary, coords = create_merged_nucleus_crop_gpu(volume, mask, merged_info, padding=padding)
        if crop is None or coords is None:
            # create_merged_nucleus_crop_gpu swallows every error, including a
            # missing CuPy, and returns None — so this is a failure to report,
            # not a label that turned out not to need splitting.
            logger.warning(f"Could not crop label {label} for re-segmentation (is CuPy available?)")
            continue
        if crop_preprocess_kwargs:
            crop = preprocess_merged_nucleus_crop(crop, **crop_preprocess_kwargs)
        reseg, _, _ = eval_3d_flows_for_resegmentation(
            model,
            crop,
            batch_size=reseg_batch_size,
            anisotropy=anisotropy,
            gpu_device=gpu_device,
            **(eval_kwargs or {}),
        )
        if reseg is None:
            logger.warning(f"Re-segmentation of label {label} returned nothing")
            continue
        mask, new_ids = integrate_resegmented_results_gpu(
            mask, reseg, coords, int(label), new_id_start, merged_min_overlap_ratio=min_overlap_ratio
        )
        new_id_start = int(mask.max()) + 1
        if new_ids:
            n_split += 1
            all_new_ids.extend(int(i) for i in new_ids)
    return mask, n_split, all_new_ids


def _find_frame_file(directory: Path, timepoint: int, suffix: str, channel_token: str = "") -> Path | None:
    """Locate the ``*_T{timepoint:04d}{suffix}`` file in ``directory``.

    ``channel_token`` (``"_C1_"``, from ``channel_utils.channel_token``) picks
    one channel when several are present. Nuclei and cell masks are both
    ``*_cp_masks.tif`` in the same scene directory, differing only by that
    token, so without it this returns whichever sorts first -- the cell mask, by
    ``_C0_`` -- no matter which role the caller asked for. The same is true of
    the per-channel intensity volumes beside them.

    Left empty it keeps the original first-match behaviour, which is what the
    batch merge-correction path has always done.
    """
    if not directory.is_dir():
        return None
    token = f"_T{int(timepoint):04d}"
    for f in sorted(directory.glob(f"*{suffix}")):
        if token in f.name and (not channel_token or channel_token in f.name):
            return f
    return None


def run_merge_correction(
    project_root: str | Path,
    scene_folder: str,
    segmented_variant: str,
    *,
    model: Any,
    anisotropy: float,
    gpu_device: int | None = 0,
    output_suffix: str = "_mergecorrected",
    mask_suffix: str = "_cp_masks.tif",
    padding: tuple[int, int, int] = (1, 1, 1),
    min_overlap_ratio: float = 0.5,
    crop_preprocess_kwargs: dict | None = None,
    write: bool = True,
) -> dict:  # pragma: no cover - requires cellpose + GPU + real project layout
    """Split tracker-flagged merged masks for one scene and write corrected masks.

    Reads ``frame_statistics.csv`` (under ``tracked/<segmented_variant>_tracked/<scene>``),
    and for each timepoint with ``merged_object_ids`` loads the saved mask
    (``segmented/<segmented_variant>/<scene>``) + matching intensity volume
    (``preprocessed/<intensity_variant>/<scene>``), splits the flagged labels, and
    writes the corrected mask to ``segmented/<segmented_variant>{output_suffix}/<scene>``.
    Returns a summary dict (timepoints processed, labels split, output dir).
    """
    import csv

    import tifffile

    from .tracker_merge_correction import correct_merged_mask as _correct  # self, keeps GPU import lazy

    root = Path(project_root)
    intensity_variant = intensity_variant_from_segmented(segmented_variant)
    mask_dir = root / "segmented" / segmented_variant / scene_folder
    vol_dir = root / "preprocessed" / intensity_variant / scene_folder
    out_dir = root / "segmented" / (segmented_variant + output_suffix) / scene_folder
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)

    # frame_statistics.csv sits beside the tracked lineage for this scene.
    fs_path = root / "tracked" / f"{segmented_variant}_tracked" / scene_folder / "frame_statistics.csv"
    frame_rows: list[dict] = []
    if fs_path.is_file():
        with open(fs_path, newline="", encoding="utf-8") as fh:
            frame_rows = list(csv.DictReader(fh))
    else:
        logger.warning("Merge correction: no frame_statistics.csv at %s", fs_path)
    targets = merged_targets_from_frame_stats(frame_rows)
    logger.info("Merge correction: %d timepoints flagged with merges in %s", len(targets), scene_folder)

    total_split = 0
    tps_done = 0
    for tp in sorted(targets):
        mask_path = _find_frame_file(mask_dir, tp, mask_suffix)
        vol_path = _find_frame_file(vol_dir, tp, ".tif")
        if mask_path is None or vol_path is None:
            logger.warning("Merge correction T%d: missing mask (%s) or volume (%s); skipping", tp, mask_path, vol_path)
            continue
        mask = tifffile.imread(str(mask_path))
        volume = tifffile.imread(str(vol_path))
        corrected, n_split, _new_ids = _correct(
            mask,
            volume,
            targets[tp],
            model,
            anisotropy=anisotropy,
            gpu_device=gpu_device,
            padding=padding,
            min_overlap_ratio=min_overlap_ratio,
            crop_preprocess_kwargs=crop_preprocess_kwargs,
        )
        total_split += n_split
        tps_done += 1
        if write:
            # uint16 while every id fits, else uint32: a uint16 cast wrapped a new piece's id above 65,535.
            written = as_mask_labels(corrected, mask_path)
            tifffile.imwrite(str(out_dir / mask_path.name), written, compression="lzw")
        logger.info("Merge correction T%d: split %d/%d flagged labels", tp, n_split, len(targets[tp]))

    return {
        "scene": scene_folder,
        "timepoints_flagged": len(targets),
        "timepoints_processed": tps_done,
        "labels_split": total_split,
        "output_dir": str(out_dir),
    }


# ---------------------------------------------------------------------------
# Fragment correction (the mirror of the merge correction above)
#
# The merge correction splits labels the tracker flags as UNDER-segmented. This
# splits nothing -- it MERGES labels the tracker reveals as OVER-segmented, using
# the one piece of evidence a per-frame merger cannot have: how long the object
# survived as a track.
#
# Volume alone cannot separate an over-segmented piece from a real mitotic
# nucleus; both occupy 150-600 um3. Duration can. At a ~5 min cadence a real
# mitotic figure persists roughly 9-12 frames (45-60 min of prophase through
# telophase), so a sub-interphase object whose track lives only a few frames is
# not one -- it is a piece of the nucleus beside it.
# ---------------------------------------------------------------------------

FRAGMENT_MAX_FRAMES = 5
FRAGMENT_MAX_UM3 = 600.0
FRAGMENT_UNION_MAX_UM3 = 1600.0


def fragment_targets_from_tracks(
    tracks: dict,
    *,
    max_frames: int = FRAGMENT_MAX_FRAMES,
    max_volume_um3: float = FRAGMENT_MAX_UM3,
    first_timepoint: int | None = None,
    last_timepoint: int | None = None,
) -> dict[int, set[int]]:
    """Map timepoint -> SEGMENTATION label ids that look like over-segmented pieces.

    The ids are ``label_id`` (the label in the mask the tracker read), NOT the
    track id. The correction re-reads those same segmentation masks, where track
    ids do not exist -- keying on them matched nothing and every target was
    skipped in silence, leaving the second pass byte-identical to the first.

    A track qualifies when it is short (``<= max_frames``), sub-interphase
    (median volume ``< max_volume_um3``) and does not touch either end of the
    series. The series-end guard matters: a daughter born three frames before the
    last timepoint is legitimately short, and merging it away would delete a real
    nucleus at exactly the moment it appears.
    """
    targets: dict[int, set[int]] = {}
    for entries in tracks.values():
        if not entries or len(entries) > max_frames:
            continue
        times = [int(e["timepoint"]) for e in entries]
        if first_timepoint is not None and min(times) <= first_timepoint:
            continue
        if last_timepoint is not None and max(times) >= last_timepoint:
            continue
        volumes = [float(e.get("volume_um3", 0.0)) for e in entries]
        if not volumes:
            continue
        median_volume = float(sorted(volumes)[len(volumes) // 2])
        if median_volume >= max_volume_um3:
            continue
        for entry in entries:
            label_id = entry.get("label_id")
            if label_id is None:
                continue
            targets.setdefault(int(entry["timepoint"]), set()).add(int(label_id))
    return targets


def merge_fragment_labels(
    mask,
    target_labels,
    *,
    union_max_voxels: int,
    xp=None,
) -> tuple[Any, int, int]:
    """Merge each target label into its largest-contact LARGER neighbour.

    Largest contact, not nearest or biggest: a piece sheared off a nucleus shares
    a broad interface with the parent it came from, while an unrelated nucleus it
    merely abuts touches over a few voxels. ``union_max_voxels`` keeps the result
    inside the interphase range so a target cannot be glued onto a nucleus that is
    already whole. Returns ``(mask, merged, skipped)``.
    """
    if xp is None:
        from bfs2.utils.xp import HAS_CUPY, get_array_module

        xp = get_array_module("cupy" if HAS_CUPY else "numpy")

    wanted = {int(t) for t in target_labels}
    if not wanted:
        return mask, 0, 0
    from bfs2.tracking.ooc_frames import LazyLabels

    if isinstance(mask, LazyLabels):
        return _merge_fragment_labels_lazy(mask, wanted, union_max_voxels)

    if getattr(xp, "__name__", "") == "cupy":
        from bfs2.utils.xp import to_device_pinned

        m = to_device_pinned(mask)
    else:
        m = xp.asarray(mask)
    n_lab = int(m.max()) + 1
    sizes = xp.bincount(m.ravel(), minlength=n_lab)
    keys = []
    # Every axis of the mask: a single-plane (2D) mask has two, and asking for a third raised
    # and dropped the whole frame from the re-track.
    for axis in range(m.ndim):
        a = xp.swapaxes(m, 0, axis)
        lo, hi = a[:-1], a[1:]
        both = (lo != hi) & (lo != 0) & (hi != 0)
        if bool(both.any()):
            x = lo[both].astype(xp.int64)
            y = hi[both].astype(xp.int64)
            keys.append(xp.minimum(x, y) * n_lab + xp.maximum(x, y))

    neighbours: dict[int, list[tuple[int, int]]] = {}
    if keys:
        uniq, counts = xp.unique(xp.concatenate(keys), return_counts=True)
        uniq = xp.asnumpy(uniq) if hasattr(xp, "asnumpy") else uniq
        counts = xp.asnumpy(counts) if hasattr(xp, "asnumpy") else counts
        for key, count in zip(uniq, counts, strict=False):
            a_, b_ = divmod(int(key), n_lab)
            neighbours.setdefault(a_, []).append((int(count), b_))
            neighbours.setdefault(b_, []).append((int(count), a_))

    size_host = xp.asnumpy(sizes) if hasattr(xp, "asnumpy") else sizes
    # Running size of each parent: two pieces merged into one nucleus must fit the cap
    # TOGETHER, not each on its own against the parent's original size.
    grown = {int(i): int(v) for i, v in enumerate(size_host) if v}
    lut = xp.arange(n_lab, dtype=m.dtype)

    def first_voxels(labels) -> dict[int, int]:
        """Each label's first voxel (flat C-order index): where it lies, whatever its number."""
        flat = m.ravel()
        present = sorted(int(lab) for lab in labels if 0 < int(lab) < n_lab)
        idx = xp.flatnonzero(xp.isin(flat, xp.asarray(present, dtype=m.dtype)))
        found, where = xp.unique(flat[idx], return_index=True)
        first = idx[where]
        if hasattr(xp, "asnumpy"):
            found, first = xp.asnumpy(found), xp.asnumpy(first)
        return dict(zip(found.tolist(), first.tolist(), strict=True))

    # Pieces in the order they lie in the frame, not by label: two pieces of one nucleus share
    # its cap, so the first one merged can leave no room for the second.
    place = first_voxels(wanted)
    merged = skipped = 0
    for label in sorted(wanted, key=lambda lab: place.get(lab, -1)):
        if label >= n_lab or size_host[label] == 0:
            continue
        own = int(size_host[label])
        candidates = [
            (contact, other)
            for contact, other in neighbours.get(label, [])
            if other not in wanted and size_host[other] > own and grown[other] + own <= union_max_voxels
        ]
        if not candidates:
            skipped += 1
            continue
        best = max(contact for contact, _ in candidates)
        tied = [other for contact, other in candidates if contact == best]
        parent = tied[0] if len(tied) == 1 else min(tied, key=first_voxels(tied).__getitem__)
        lut[label] = parent
        grown[parent] += own
        merged += 1
    return lut[m], merged, skipped


def _merge_fragment_labels_lazy(mask, wanted: set[int], union_max_voxels: int) -> tuple[Any, int, int]:
    """``merge_fragment_labels`` of an out-of-core frame (``ooc_frames.LazyLabels``): the same merges.

    Its sizes, first voxels and face contacts come from the frame's tables and one slab-streamed
    count of the contacts that involve a target, which are the only ones the merges read.
    """
    n_lab = mask.max() + 1
    neighbours: dict[int, list[tuple[int, int]]] = {}
    for (a_, b_), count in sorted(mask.adjacency(wanted).items()):
        neighbours.setdefault(a_, []).append((int(count), b_))
        neighbours.setdefault(b_, []).append((int(count), a_))
    size_host = mask.areas[:n_lab]
    grown = {int(i): int(v) for i, v in enumerate(size_host) if v}
    place = mask.first_voxels(wanted)
    mapping: dict[int, int] = {}
    merged = skipped = 0
    for label in sorted(wanted, key=lambda lab: place.get(lab, -1)):
        if label >= n_lab or size_host[label] == 0:
            continue
        own = int(size_host[label])
        candidates = [
            (contact, other)
            for contact, other in neighbours.get(label, [])
            if other not in wanted and size_host[other] > own and grown[other] + own <= union_max_voxels
        ]
        if not candidates:
            skipped += 1
            continue
        best = max(contact for contact, _ in candidates)
        tied = [other for contact, other in candidates if contact == best]
        parent = tied[0] if len(tied) == 1 else min(tied, key=mask.first_voxels(tied).__getitem__)
        mapping[label] = parent
        grown[parent] += own
        merged += 1
    out = mask.copy()
    out.relabel(mapping)
    return out, merged, skipped


def run_fragment_correction(
    tracked_dir: str | Path,
    out_dir: str | Path,
    *,
    voxel_volume_um3: float,
    max_frames: int = FRAGMENT_MAX_FRAMES,
    max_volume_um3: float = FRAGMENT_MAX_UM3,
    union_max_um3: float = FRAGMENT_UNION_MAX_UM3,
    mask_glob: str = "*_tracked.tif",
    out_suffix: str = "_cp_masks.tif",
) -> dict:
    """Rewrite tracked masks with short-lived sub-interphase pieces merged away.

    Reads ``tracking_data.json`` under ``tracked_dir`` to decide WHICH labels are
    pieces (duration + volume), then merges each into its largest-contact larger
    neighbour frame by frame. Output is written with a segmentation-style suffix
    so the result can be fed straight back into tracking -- the corrected masks
    are re-tracked, which is the whole point: the identities that the pieces were
    stealing get returned to the nuclei they belong to.

    Returns a summary dict; does not re-track (the caller decides).
    """
    import json as _json

    import numpy as _np
    import tifffile as _tiff

    tracked_dir = Path(tracked_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_paths = sorted(tracked_dir.rglob("tracking_data.json"))
    if not json_paths:
        raise FileNotFoundError(f"No tracking_data.json under {tracked_dir}")
    if len(json_paths) > 1:
        raise ValueError(
            f"{len(json_paths)} tracking_data.json files under {tracked_dir}. Targets are keyed on "
            "one position's (timepoint, label), so applying them to every position's masks would "
            "merge unrelated labels. Call run_fragment_correction once per position directory."
        )
    tracks = _json.loads(json_paths[0].read_text())["tracks"]

    all_tps = [int(e["timepoint"]) for entries in tracks.values() for e in entries]
    first_tp, last_tp = (min(all_tps), max(all_tps)) if all_tps else (None, None)
    targets = fragment_targets_from_tracks(
        tracks,
        max_frames=max_frames,
        max_volume_um3=max_volume_um3,
        first_timepoint=first_tp,
        last_timepoint=last_tp,
    )
    union_max_voxels = int(round(union_max_um3 / voxel_volume_um3))

    files = sorted(tracked_dir.rglob(mask_glob))
    merged = skipped = 0
    for path in files:
        stem = path.name
        # The whole digit run: a fixed 4-digit slice reads T12345 as timepoint 1234.
        tp_match = re.match(r"\d+", stem.split("_T")[-1])
        tp = int(tp_match.group()) if tp_match else -1
        mask = _tiff.imread(str(path))
        wanted = targets.get(tp, set())
        if wanted:
            mask, n_merged, n_skipped = merge_fragment_labels(mask, wanted, union_max_voxels=union_max_voxels)
            if hasattr(mask, "get"):  # cupy -> host
                mask = mask.get()
            merged += n_merged
            skipped += n_skipped
        out_name = stem.replace("_tracked.tif", out_suffix)
        _tiff.imwrite(str(out_dir / out_name), _np.asarray(mask), compression="zstd")

    summary = {
        "timepoints": len(files),
        "tracks_flagged": sum(1 for v in tracks.values() if v and len(v) <= max_frames),
        "targets": sum(len(v) for v in targets.values()),
        "merged": merged,
        "skipped_no_parent": skipped,
        "output_dir": str(out_dir),
    }
    logger.info(
        f"[fragment-correction] {summary['targets']} piece detections over {len(files)} timepoints: "
        f"{merged} merged, {skipped} had no valid parent -> {out_dir}"
    )
    return summary
