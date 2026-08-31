"""Carry a training set across a re-segmentation.

Changing segmentation parameters renumbers every object, so a training set built
against the old masks points at labels that no longer mean anything — and
``FeatureLoader.get_training_data`` inner-joins on ``object_id``, so the
annotations do not error, they just silently stop matching. Re-annotating
hundreds of cells to change one threshold is what stops people changing it.

Matching is by voxel overlap at the same ``(scene, timepoint)``. That is a much
easier problem than the frame-to-frame matching this borrows from: the two masks
describe the same instant on the same voxel grid, so there is no motion to model
and a real correspondence is a near-total overlap.

Only unambiguous matches transfer. A split, a merge or a loss is written to a
worklist instead, because each is a judgement a machine cannot make: a merged
blob that split into two nuclei may be two interphase cells or an interphase and
a metaphase, and guessing puts a wrong label into the training set — the exact
thing this whole feature exists to remove.

Pure numpy/pandas. The overlap itself runs on the GPU when CuPy is there.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Below this the correspondence is not clean enough to transfer unreviewed.
DEFAULT_MIN_IOU = 0.5
# A new label covering less of the old object than this is not one of its parts.
DEFAULT_MIN_FRACTION = 0.2

KIND_ONE_TO_ONE = "one_to_one"
KIND_SPLIT = "split"
KIND_MERGE = "merge"
KIND_LOST = "lost"


@dataclass(frozen=True)
class LabelMatch:
    """What became of one old label in the new mask."""

    old_id: int
    new_ids: tuple[int, ...]
    iou: float
    covered: float  # fraction of the old object claimed by new_ids
    kind: str

    @property
    def transferable(self) -> bool:
        return self.kind == KIND_ONE_TO_ONE


def label_intersections(old_mask: np.ndarray, new_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """``(old_labels, new_labels, counts)`` for every overlapping pair, or None.

    GPU first. The masks are full-resolution volumes and a training set spans
    many of them, so this is exactly the workload the sparse GPU variant was
    written for — one ``cp.unique`` over the encoded pairs instead of a host-side
    pass per volume.

    Falling through to CPU is safe *because* the GPU variant returns None for
    three different reasons — no CuPy, an internal error, or genuinely no overlap
    — and on the third the CPU path short-circuits on ``np.any(valid)`` and
    returns None too. So the fallback costs nothing when there is nothing to find
    and rescues the other two cases.
    """
    from bfs2.tracking.iou_matching import (
        compute_intersection_counts_sparse_cpu,
        compute_intersection_counts_sparse_gpu,
    )

    result = compute_intersection_counts_sparse_gpu(old_mask, new_mask)
    if result is not None:
        return result
    return compute_intersection_counts_sparse_cpu(old_mask, new_mask)


def match_labels(
    old_mask: np.ndarray,
    new_mask: np.ndarray,
    old_ids: list[int] | None = None,
    *,
    min_iou: float = DEFAULT_MIN_IOU,
    min_fraction: float = DEFAULT_MIN_FRACTION,
) -> dict[int, LabelMatch]:
    """Map each old label to what replaced it.

    ``old_ids`` restricts the work to the labels that carry annotations, which is
    a tiny fraction of a mask — there is no reason to classify 600 objects to
    move 12 labels.

    The classification:

    * ``one_to_one`` — one new label with IoU >= ``min_iou``. Transferable.
    * ``split`` — two or more new labels each claiming ``min_fraction`` of the
      old object. Usually a merged object that the new settings separated, which
      is the point of re-segmenting, and exactly when the class may no longer
      apply to both halves.
    * ``merge`` — the best new label is bigger than the old one and swallows it,
      so the old object is now part of something else.
    * ``lost`` — nothing overlaps enough. Deleted, or moved out of the mask.
    """
    old_arr = np.asarray(old_mask)
    new_arr = np.asarray(new_mask)
    if old_arr.shape != new_arr.shape:
        raise ValueError(
            f"Old mask {old_arr.shape} and new mask {new_arr.shape} differ in shape; "
            "annotation transfer compares the same voxel grid at the same timepoint."
        )

    wanted = {int(i) for i in old_ids} if old_ids is not None else None
    intersections = label_intersections(old_arr, new_arr)
    old_areas = np.bincount(old_arr.ravel().astype(np.int64, copy=False))
    new_areas = np.bincount(new_arr.ravel().astype(np.int64, copy=False))

    pairs: dict[int, list[tuple[int, int]]] = {}
    if intersections is not None:
        old_labels, new_labels, counts = intersections
        for old_label, new_label, count in zip(old_labels, new_labels, counts, strict=True):
            old_label = int(old_label)
            if wanted is not None and old_label not in wanted:
                continue
            pairs.setdefault(old_label, []).append((int(new_label), int(count)))

    targets = sorted(wanted) if wanted is not None else [int(i) for i in np.unique(old_arr) if i]
    matches: dict[int, LabelMatch] = {}
    for old_label in targets:
        old_area = int(old_areas[old_label]) if old_label < len(old_areas) else 0
        overlaps = sorted(pairs.get(old_label, []), key=lambda pair: pair[1], reverse=True)
        if old_area == 0 or not overlaps:
            matches[old_label] = LabelMatch(old_label, (), 0.0, 0.0, KIND_LOST)
            continue

        parts = [(new_label, count) for new_label, count in overlaps if count / old_area >= min_fraction]
        covered = sum(count for _, count in parts) / old_area if parts else 0.0

        best_label, best_count = overlaps[0]
        new_area = int(new_areas[best_label]) if best_label < len(new_areas) else 0
        union = old_area + new_area - best_count
        iou = (best_count / union) if union else 0.0

        if len(parts) > 1:
            kind = KIND_SPLIT
            new_ids = tuple(label for label, _ in parts)
        elif iou >= min_iou:
            kind = KIND_ONE_TO_ONE
            new_ids = (best_label,)
        elif parts:
            # The old object is mostly inside one new label that is much larger:
            # it was absorbed rather than replaced.
            kind = KIND_MERGE
            new_ids = (best_label,)
        else:
            kind = KIND_LOST
            new_ids = ()
        matches[old_label] = LabelMatch(old_label, new_ids, float(iou), float(covered), kind)
    return matches


@dataclass
class TransferReport:
    """What happened to a whole annotation set."""

    transferred: int = 0
    rows: list[dict[str, Any]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.rows is None:
            self.rows = []

    def count(self, kind: str) -> int:
        return sum(1 for row in self.rows if row["kind"] == kind)

    @property
    def needs_review(self) -> int:
        return sum(1 for row in self.rows if row["kind"] != KIND_ONE_TO_ONE)

    def to_frame(self) -> pd.DataFrame:
        """The worklist, in contact-sheet index shape.

        Same columns as an export's index CSV so the review window opens it
        directly: adjudicating an ambiguous transfer is the same job as reviewing
        a disagreement, and reuses the whole window rather than a second one.
        """
        return pd.DataFrame(
            self.rows,
            columns=[
                "scene_id",
                "object_id",
                "track_id",
                "timepoint",
                "annotation_class",
                "prediction_class",
                "probability",
                "kind",
                "old_object_id",
                "new_object_ids",
                "iou",
                "covered",
            ],
        )

    def summary(self) -> str:
        return (
            f"{self.transferred} transferred; "
            f"{self.count(KIND_SPLIT)} split, {self.count(KIND_MERGE)} merged, "
            f"{self.count(KIND_LOST)} lost — {self.needs_review} need review"
        )


def transfer_annotations(
    manager: Any,
    mask_pair_for: Callable[[str, int], tuple[np.ndarray, np.ndarray] | None],
    *,
    min_iou: float = DEFAULT_MIN_IOU,
    min_fraction: float = DEFAULT_MIN_FRACTION,
) -> tuple[Any, TransferReport]:
    """Rewrite an annotation set's object ids against a new segmentation.

    ``mask_pair_for(scene, storage_timepoint)`` returns ``(old_mask, new_mask)``
    or None. Only the ``(scene, timepoint)`` pairs that carry annotations are
    asked for — annotations are sparse, so this reads a handful of volumes rather
    than the dataset.

    Returns a NEW manager plus the report; the input is not modified.

    ``track_id`` is dropped from every transferred annotation. Tracking runs on
    the masks, so after a re-segmentation the old track ids refer to a lineage
    that no longer exists, and carrying them would look like valid provenance.
    """
    from bfs2.classification.annotations import AnnotationManager

    annotations = manager.get_all_annotations()
    transferred = AnnotationManager(template=manager.template)
    report = TransferReport()

    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for annotation in annotations:
        scene = str(annotation.get("scene_id", "") or "")
        timepoint = int(annotation.get("timepoint", 0) or 0)
        grouped.setdefault((scene, timepoint), []).append(annotation)

    for (scene, timepoint), group in sorted(grouped.items()):
        masks = mask_pair_for(scene, timepoint)
        if masks is None:
            logger.warning(f"No mask pair for {scene} t{timepoint}; {len(group)} annotation(s) not transferred")
            for annotation in group:
                report.rows.append(_row(annotation, LabelMatch(int(annotation["object_id"]), (), 0.0, 0.0, KIND_LOST)))
            continue

        old_mask, new_mask = masks
        old_ids = [int(a["object_id"]) for a in group]
        matches = match_labels(old_mask, new_mask, old_ids, min_iou=min_iou, min_fraction=min_fraction)

        for annotation in group:
            old_id = int(annotation["object_id"])
            match = matches.get(old_id, LabelMatch(old_id, (), 0.0, 0.0, KIND_LOST))
            if not match.transferable:
                report.rows.append(_row(annotation, match))
                continue
            transferred.add_annotation(
                object_id=int(match.new_ids[0]),
                timepoint=timepoint,
                label=str(annotation.get("label", "")),
                scene_id=scene,
                dataset_id=str(annotation.get("dataset_id", "") or ""),
                # track_id deliberately not carried: tracking has not been re-run
                # against these masks, so the old lineage no longer exists.
                notes=str(annotation.get("notes", "") or ""),
                annotator="transfer",
            )
            report.transferred += 1

    logger.info(f"Annotation transfer: {report.summary()}")
    return transferred, report


def _row(annotation: dict[str, Any], match: LabelMatch) -> dict[str, Any]:
    """One worklist row, in contact-sheet index shape."""
    return {
        "scene_id": str(annotation.get("scene_id", "") or ""),
        # The NEW id when there is a single candidate, so the review window can
        # render the object that actually exists now; the old id is kept beside it.
        "object_id": int(match.new_ids[0]) if len(match.new_ids) == 1 else int(annotation["object_id"]),
        "track_id": None,
        "timepoint": int(annotation.get("timepoint", 0) or 0),
        "annotation_class": str(annotation.get("label", "")),
        "prediction_class": "",
        "probability": None,
        "kind": match.kind,
        "old_object_id": int(match.old_id),
        "new_object_ids": ",".join(str(i) for i in match.new_ids),
        "iou": round(float(match.iou), 4),
        "covered": round(float(match.covered), 4),
    }


def write_worklist(report: TransferReport, path: str | Path) -> Path:
    """Write the ambiguous cases where the review window can open them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = report.to_frame()
    frame[frame["kind"] != KIND_ONE_TO_ONE].to_csv(path, index=False)
    logger.info(f"Wrote {report.needs_review} case(s) needing review to {path}")
    return path
