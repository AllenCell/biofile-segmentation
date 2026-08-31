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
from pathlib import Path
from typing import Any

import numpy as np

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
            tifffile.imwrite(str(out_dir / mask_path.name), corrected.astype(np.uint16), compression="lzw")
        logger.info("Merge correction T%d: split %d/%d flagged labels", tp, n_split, len(targets[tp]))

    return {
        "scene": scene_folder,
        "timepoints_flagged": len(targets),
        "timepoints_processed": tps_done,
        "labels_split": total_split,
        "output_dir": str(out_dir),
    }
