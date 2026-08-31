"""Reviewing an exported contact sheet: step, correct, flag, and write back.

The whole feature's logic lives here, deliberately free of Qt and napari so it
can be tested without a display and driven headlessly. The window in
``sheet_review_app`` is a thin shell over a :class:`ReviewSession`.

Three flavours of export feed in and are handled the same way — an annotation
sheet, a predictions sheet, and a disagreements sheet — differing only in which
column seeds the class (see :func:`detect_sheet_flavour`).

Two kinds of correction are recorded, and they are deliberately kept apart:

* **The class** is a training label. It round-trips through ``AnnotationManager``
  like any other annotation, so a corrected set is just another training set.
* **The mask QC flag** is not a label at all — "this nucleus mask is missing" is
  a statement about the segmentation, not about the cell's phase. Putting it in
  the class list would teach the classifier a bogus class, and putting it in the
  annotation schema would see it dropped at four separate layers (CellAnnotation
  has no such field, apply_rows_to_manager never reads it, CellAnnotationManager
  discards it, and FeatureLoader.get_training_data selects only the label
  columns). So the flags live in a sidecar CSV this module owns, which is also
  the re-segmentation worklist.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from bfs2.classification.annotation_versioning import destamp_stem

# Imported from the exporter so the threshold the sheet was measured against
# and the one the review suggests against are the same number.
from bfs2.visualization.contact_sheet import DEFAULT_MIN_CNR

logger = logging.getLogger(__name__)

INDEX_FILENAME = "contact_sheet_index.csv"

# --------------------------------------------------------------------------- #
# Mask QC vocabulary
# --------------------------------------------------------------------------- #
MASK_QC_NONE = ""  # not assessed
MASK_QC_OK = "ok"  # looked at; the mask is fine
MASK_QC_MISSING_NUCLEUS = "missing_nucleus"
MASK_QC_PARTIAL_NUCLEUS = "partial_nucleus"
MASK_QC_BAD_MASK = "bad_mask"  # merged / split / wrong outline -> re-segmentation target
MASK_QC_RESEGMENTED = "resegmented"  # a corrected mask was written for this object
MASK_QC_LOW_CNR = "low_cnr"  # too little contrast to be distinguishable from its surroundings

MASK_QC_VALUES: tuple[str, ...] = (
    MASK_QC_NONE,
    MASK_QC_OK,
    MASK_QC_MISSING_NUCLEUS,
    MASK_QC_PARTIAL_NUCLEUS,
    MASK_QC_BAD_MASK,
    MASK_QC_RESEGMENTED,
    MASK_QC_LOW_CNR,
)

# Held out of an appended training set unless the reviewer asks for them.
# `resegmented` is in here on purpose: the mask changed but the feature row did
# not, so training on it would train on features measured from the very mask that
# was just rejected. It leaves the set once features are re-extracted.
QC_EXCLUDED_FROM_TRAINING: frozenset[str] = frozenset(
    {
        MASK_QC_MISSING_NUCLEUS,
        MASK_QC_PARTIAL_NUCLEUS,
        MASK_QC_BAD_MASK,
        MASK_QC_RESEGMENTED,
        # An object the intensity cannot distinguish from its surroundings has
        # shape features measured off noise, whatever class it is labelled.
        MASK_QC_LOW_CNR,
    }
)

# Objects worth re-segmenting, in the order a reviewer would work through them.
QC_RESEGMENTATION_TARGETS: tuple[str, ...] = (MASK_QC_BAD_MASK, MASK_QC_PARTIAL_NUCLEUS)

REVIEW_SIDECAR_COLUMNS: tuple[str, ...] = (
    "dataset_id",
    "scene_id",
    "object_id",
    "timepoint",
    "mask_qc",
    "reviewed",
    "reviewed_at",
    "reviewer",
    "notes",
)

# A nucleus this much smaller than the typical one in its stack is *suggested* as
# partially segmented. Prophase nuclei condense but do not shrink to a third, so
# well below any real phase change; still only a suggestion a human confirms.
PARTIAL_NUCLEUS_RATIO = 0.4

# Sheet flavours.
FLAVOUR_ANNOTATIONS = "annotations"
FLAVOUR_PREDICTIONS = "predictions"
FLAVOUR_DISAGREEMENTS = "disagreements"


@dataclass
class ReviewItem:
    """One tile: its identity, where it sits on a sheet, and what a human said."""

    # Identity — the AnnotationManager key, plus track_id for navigation.
    scene_id: str
    object_id: int
    timepoint: int  # 1-based storage timepoint, as everywhere else in the CSV
    track_id: int | None = None
    dataset_id: str = ""

    # Placement on the exported sheets.
    sheet_class: str = ""
    sheet_file: str = ""
    sheet_page: int = 0
    tile_row: int = 0
    tile_col: int = 0

    # Class state. `original_class` is what the export carried, so a correction
    # is always distinguishable from an unchanged row.
    original_class: str = ""
    class_label: str = ""
    prediction_class: str = ""
    probability: float | None = None

    # Review state.
    mask_qc: str = MASK_QC_NONE
    reviewed: bool = False
    notes: str = ""

    # Measurements carried through for the QC suggestions and the info panel.
    n_voxels: int | None = None
    n_voxels_overlay: int | None = None
    n_voxels_nucleus: int | None = None
    relative_nucleus_volume: float | None = None
    nucleus_side: str = ""
    # Local contrast-to-noise per compartment, carried from the index CSV. In
    # the corrections output too: the reviewer's labels beside these numbers are
    # what a defensible QC threshold is chosen from.
    nucleus_cnr: float | None = None
    cell_cnr: float | None = None
    # N/C, read from the index rather than recomputed: the exporter decides
    # which side holds the nuclei, and recomputing here from n_voxels would
    # invert the ratio whenever the nuclei are the primary volume.
    nucleus_cell_volume_ratio: float | None = None

    @property
    def key(self) -> tuple[str, str, int, int]:
        """``(dataset_id, scene_id, object_id, timepoint)`` — the manager's key."""
        return (self.dataset_id, self.scene_id, int(self.object_id), int(self.timepoint))

    @property
    def class_changed(self) -> bool:
        return (self.class_label or "").strip() != (self.original_class or "").strip()

    @property
    def is_dirty(self) -> bool:
        """Anything a human did to this tile, so nothing is lost unsaved."""
        return self.class_changed or bool(self.mask_qc) or self.reviewed or bool(self.notes)

    @property
    def excluded_from_training(self) -> bool:
        return self.mask_qc in QC_EXCLUDED_FROM_TRAINING


def _as_int(value: Any) -> int | None:
    """Int from a spreadsheet round-trip's floats and blanks, or None."""
    try:
        if value is None or pd.isna(value):
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_str(value: Any) -> str:
    """String, treating every pandas null as empty.

    ``str(float('nan'))`` is the literal ``"nan"``, which as a scene_id would
    never match anything and as a class would be imported as a real label.
    """
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _non_blank(series: pd.Series) -> int:
    values = series.astype("string").str.strip()
    return int((values.notna() & (values != "")).sum())


def detect_sheet_flavour(df: pd.DataFrame) -> str:
    """Which export produced this index CSV.

    Decided from content, because all three carry the same columns. A predictions
    sheet is the one whose ``annotation_class`` is blank throughout — that is
    also why its labels have to be read from ``prediction_class`` instead.
    """
    has_annotation = "annotation_class" in df.columns and _non_blank(df["annotation_class"])
    has_prediction = "prediction_class" in df.columns and _non_blank(df["prediction_class"])
    if not has_annotation:
        return FLAVOUR_PREDICTIONS if has_prediction else FLAVOUR_ANNOTATIONS
    if not has_prediction:
        return FLAVOUR_ANNOTATIONS
    both = df["annotation_class"].astype("string").str.strip().str.lower()
    other = df["prediction_class"].astype("string").str.strip().str.lower()
    paired = both.notna() & (both != "") & other.notna() & (other != "")
    if paired.any() and bool((both[paired] != other[paired]).all()):
        return FLAVOUR_DISAGREEMENTS
    return FLAVOUR_ANNOTATIONS


def index_class_column(df: pd.DataFrame) -> str:
    """Which column seeds the editable class for this sheet.

    ``annotation_class`` whenever it holds anything — the human's label outranks
    the model's — and ``prediction_class`` only for a predictions sheet, where
    the alternative is starting every tile blank.
    """
    if "annotation_class" in df.columns and _non_blank(df["annotation_class"]):
        return "annotation_class"
    if "prediction_class" in df.columns and _non_blank(df["prediction_class"]):
        return "prediction_class"
    return "annotation_class"


def items_from_index(df: pd.DataFrame) -> list[ReviewItem]:
    """Build review items from a ``contact_sheet_index.csv`` frame."""
    class_col = index_class_column(df)
    items: list[ReviewItem] = []
    for row in df.to_dict(orient="records"):
        object_id = _as_int(row.get("object_id"))
        timepoint = _as_int(row.get("timepoint"))
        if object_id is None or timepoint is None:
            # Without both there is no annotation key; nothing could be written
            # back for this row, so carrying it would only mislead.
            continue
        seed = _as_str(row.get(class_col))
        items.append(
            ReviewItem(
                scene_id=_as_str(row.get("scene_id")),
                object_id=object_id,
                timepoint=timepoint,
                track_id=_as_int(row.get("track_id")),
                dataset_id=_as_str(row.get("dataset_id")),
                sheet_class=_as_str(row.get("sheet_class")),
                sheet_file=_as_str(row.get("sheet_file")),
                sheet_page=_as_int(row.get("sheet_page")) or 0,
                tile_row=_as_int(row.get("tile_row")) or 0,
                tile_col=_as_int(row.get("tile_col")) or 0,
                original_class=seed,
                class_label=seed,
                prediction_class=_as_str(row.get("prediction_class")),
                probability=_as_float(row.get("probability")),
                n_voxels=_as_int(row.get("n_voxels")),
                n_voxels_overlay=_as_int(row.get("n_voxels_overlay")),
                n_voxels_nucleus=_as_int(row.get("n_voxels_nucleus")),
                relative_nucleus_volume=_as_float(row.get("relative_nucleus_volume")),
                nucleus_side=_as_str(row.get("nucleus_side")),
                nucleus_cnr=_as_float(row.get("nucleus_cnr")),
                cell_cnr=_as_float(row.get("cell_cnr")),
                nucleus_cell_volume_ratio=_as_float(row.get("nucleus_cell_volume_ratio")),
            )
        )
    return items


def suggest_mask_qc(
    item: ReviewItem,
    partial_ratio: float = PARTIAL_NUCLEUS_RATIO,
    min_cnr: float = DEFAULT_MIN_CNR,
) -> str:
    """A QC flag worth *offering* for this tile, or ``MASK_QC_NONE``.

    A pre-highlight so a reviewer's eye lands on the likely cases, never an
    automatic flag: both signals have honest false positives, and a flag decides
    whether an object trains.

    "Missing nucleus" needs ``nucleus_side`` to be sound. A blank nucleus count
    means "no nucleus" only when the nuclei are the overlay volume; when the
    primary volume holds them it means the *cell* is missing, which is a
    different problem. Without a recorded side, nothing is suggested.
    """
    if item.nucleus_side == "overlay" and item.n_voxels_nucleus is None and item.n_voxels is not None:
        return MASK_QC_MISSING_NUCLEUS
    if item.relative_nucleus_volume is not None and item.relative_nucleus_volume < partial_ratio:
        return MASK_QC_PARTIAL_NUCLEUS
    # Lowest of the two compartments: if either is indistinguishable from its
    # surroundings the object is not a safe training example. Suggested, not
    # applied -- the right cut-off is dataset-dependent, and finding it from the
    # labels is exactly why the numbers are in the corrections CSV.
    measured = [c for c in (item.nucleus_cnr, item.cell_cnr) if c is not None]
    if measured and min(measured) < float(min_cnr):
        return MASK_QC_LOW_CNR
    return MASK_QC_NONE


def review_sidecar_path(annotations_path: str | Path) -> Path:
    """Where this annotation set's review state lives.

    Derived from the **destamped** stem. Every save writes a new
    ``annotations_<stamp>.json``, so a sidecar named after the current file would
    be orphaned by the very save that recorded the corrections — the flags would
    silently vanish on the next open.
    """
    path = Path(annotations_path)
    return path.parent / f"{destamp_stem(path.stem)}_review.csv"


@dataclass
class ReviewSession:
    """An open contact-sheet export, plus everything a reviewer has done to it."""

    version_dir: Path
    items: list[ReviewItem]
    flavour: str = FLAVOUR_ANNOTATIONS
    index: int = 0
    _page_files: list[str] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.version_dir = Path(self.version_dir)
        # Reading order, so stepping follows the eye across the sheet. The export
        # already sorts this way; re-sorting defensively keeps a hand-edited or
        # concatenated CSV usable.
        self.items.sort(key=lambda i: (i.sheet_class, i.sheet_page, i.tile_row, i.tile_col))
        seen: dict[str, None] = {}
        for item in self.items:
            seen.setdefault(item.sheet_file, None)
        self._page_files = list(seen)
        self.index = 0

    # -- construction ----------------------------------------------------- #
    @classmethod
    def from_index_csv(cls, csv_path: str | Path) -> ReviewSession:
        path = Path(csv_path)
        df = pd.read_csv(path)
        return cls(version_dir=path.parent, items=items_from_index(df), flavour=detect_sheet_flavour(df))

    # -- navigation ------------------------------------------------------- #
    @property
    def current(self) -> ReviewItem | None:
        if not self.items:
            return None
        return self.items[self.index]

    def select(self, index: int) -> ReviewItem | None:
        """Clamped, never wrapped: an arrow key at the end should stop, not jump."""
        if not self.items:
            return None
        self.index = max(0, min(int(index), len(self.items) - 1))
        return self.current

    def step(self, delta: int) -> ReviewItem | None:
        return self.select(self.index + int(delta))

    def step_row(self, delta: int, cols: int) -> ReviewItem | None:
        """Up/down a visual row. ``cols`` comes from the sheet geometry.

        Moves by whole rows through the reading order, so it crosses a page
        boundary the same way the eye does rather than stopping at it.
        """
        return self.select(self.index + int(delta) * max(1, int(cols)))

    def step_page(self, delta: int) -> ReviewItem | None:
        """First tile of the next/previous sheet PNG."""
        current = self.current
        if current is None or not self._page_files:
            return None
        try:
            page_index = self._page_files.index(current.sheet_file)
        except ValueError:
            page_index = 0
        target = max(0, min(page_index + int(delta), len(self._page_files) - 1))
        wanted = self._page_files[target]
        for i, item in enumerate(self.items):
            if item.sheet_file == wanted:
                return self.select(i)
        return self.current

    def select_tile(self, sheet_file: str, row: int, col: int) -> ReviewItem | None:
        """The item at a clicked tile, or None when that cell is empty.

        A partly-filled last page has real cells with no tile in them; returning
        None keeps the selection where it was rather than jumping somewhere the
        user did not click.
        """
        for i, item in enumerate(self.items):
            if item.sheet_file == sheet_file and item.tile_row == int(row) and item.tile_col == int(col):
                return self.select(i)
        return None

    def page_files(self) -> list[str]:
        return list(self._page_files)

    def page_items(self, sheet_file: str) -> list[ReviewItem]:
        return [i for i in self.items if i.sheet_file == sheet_file]

    # -- edits ------------------------------------------------------------ #
    def _target(self, index: int | None) -> ReviewItem:
        item = self.items[self.index if index is None else int(index)]
        return item

    def set_class(self, label: str, index: int | None = None) -> ReviewItem:
        """Assign a class. Marks the tile reviewed: deciding it *is* reviewing it."""
        item = self._target(index)
        item.class_label = str(label).strip()
        item.reviewed = True
        return item

    def set_mask_qc(self, qc: str, index: int | None = None) -> ReviewItem:
        value = str(qc).strip()
        if value not in MASK_QC_VALUES:
            raise ValueError(f"Unknown mask QC value {qc!r}. Valid values: {list(MASK_QC_VALUES)}")
        item = self._target(index)
        item.mask_qc = value
        item.reviewed = True
        return item

    def clear_mask_qc(self, index: int | None = None) -> ReviewItem:
        item = self._target(index)
        item.mask_qc = MASK_QC_NONE
        return item

    def mark_reviewed(self, index: int | None = None, reviewed: bool = True) -> ReviewItem:
        item = self._target(index)
        item.reviewed = bool(reviewed)
        return item

    def set_notes(self, notes: str, index: int | None = None) -> ReviewItem:
        item = self._target(index)
        item.notes = str(notes)
        return item

    def revert(self, index: int | None = None) -> ReviewItem:
        """Undo every change to one tile, back to what the export carried."""
        item = self._target(index)
        item.class_label = item.original_class
        item.mask_qc = MASK_QC_NONE
        item.reviewed = False
        item.notes = ""
        return item

    # -- state ------------------------------------------------------------ #
    @property
    def dirty_items(self) -> list[ReviewItem]:
        return [i for i in self.items if i.is_dirty]

    @property
    def n_changed(self) -> int:
        return sum(1 for i in self.items if i.class_changed)

    @property
    def n_flagged(self) -> int:
        return sum(1 for i in self.items if i.mask_qc not in ("", MASK_QC_OK))

    @property
    def n_reviewed(self) -> int:
        return sum(1 for i in self.items if i.reviewed)

    def resegmentation_targets(self) -> list[ReviewItem]:
        """Objects flagged as worth re-segmenting, in reading order."""
        return [i for i in self.items if i.mask_qc in QC_RESEGMENTATION_TARGETS]

    # -- output ----------------------------------------------------------- #
    def to_corrections_frame(self, include_qc_flagged: bool = False) -> pd.DataFrame:
        """The rows to write back as annotations.

        Always emits ``class_label`` — first in ``annotation_csv.CLASS_COLUMNS``,
        so this file is never subject to the column ambiguity that makes a
        predictions sheet unreadable.

        Only tiles a human touched are emitted. Re-writing every row would
        restate the model's own predictions as if they were human labels on a
        predictions sheet, which is how an unreviewed guess becomes training data.
        """
        rows = []
        for item in self.items:
            if not item.reviewed or not item.class_label:
                continue
            # Flagged rows are WRITTEN, marked, rather than dropped. Dropping
            # them made the file a record of the corrections that changed a
            # label and nothing else -- 3 rows out of 42 reviewed, with the 39
            # rejections invisible. They are also the informative half of any
            # QC-threshold analysis: the metrics of the examples you threw out
            # are what tell you where the cut-off belongs.
            excluded = item.excluded_from_training and not include_qc_flagged
            rows.append(
                {
                    "exclude_from_training": excluded,
                    "dataset_id": item.dataset_id,
                    "scene_id": item.scene_id,
                    "object_id": item.object_id,
                    "timepoint": item.timepoint,
                    "track_id": item.track_id,
                    "class_label": item.class_label,
                    "mask_qc": item.mask_qc,
                    # Carried alongside the label, not because appending needs
                    # them -- annotation_csv ignores extra columns -- but
                    # because a QC threshold is only defensible if it was
                    # chosen from these numbers against the labels a human
                    # actually assigned. Recovering them later would mean
                    # re-joining to the index CSV by hand.
                    "relative_nucleus_volume": item.relative_nucleus_volume,
                    "nucleus_cell_volume_ratio": item.nucleus_cell_volume_ratio,
                    "nucleus_cnr": item.nucleus_cnr,
                    "cell_cnr": item.cell_cnr,
                }
            )
        return pd.DataFrame(
            rows,
            columns=[
                "exclude_from_training",
                "dataset_id",
                "scene_id",
                "object_id",
                "timepoint",
                "track_id",
                "class_label",
                "mask_qc",
                "relative_nucleus_volume",
                "nucleus_cell_volume_ratio",
                "nucleus_cnr",
                "cell_cnr",
            ],
        )

    def to_sidecar_frame(self, reviewer: str = "", when: datetime | None = None) -> pd.DataFrame:
        """Review state for every touched tile, for the sidecar CSV."""
        stamp = (when or datetime.now()).isoformat(timespec="seconds")
        rows = [
            {
                "dataset_id": item.dataset_id,
                "scene_id": item.scene_id,
                "object_id": item.object_id,
                "timepoint": item.timepoint,
                "mask_qc": item.mask_qc,
                "reviewed": bool(item.reviewed),
                "reviewed_at": stamp,
                "reviewer": reviewer,
                "notes": item.notes,
            }
            for item in self.items
            if item.is_dirty
        ]
        return pd.DataFrame(rows, columns=list(REVIEW_SIDECAR_COLUMNS))

    def apply_sidecar(self, df: pd.DataFrame) -> int:
        """Restore saved review state onto the loaded items. Returns how many matched.

        Keyed on the annotation key, not on row order, so a sidecar written from
        one export applies to any other export containing the same objects — which
        is what lets a disagreements sheet and the full sheet share review state.
        """
        by_key = {item.key: item for item in self.items}
        applied = 0
        for row in df.to_dict(orient="records"):
            object_id = _as_int(row.get("object_id"))
            timepoint = _as_int(row.get("timepoint"))
            if object_id is None or timepoint is None:
                continue
            key = (_as_str(row.get("dataset_id")), _as_str(row.get("scene_id")), object_id, timepoint)
            item = by_key.get(key)
            if item is None:
                continue
            qc = _as_str(row.get("mask_qc"))
            if qc in MASK_QC_VALUES:
                item.mask_qc = qc
            elif qc:
                logger.debug(f"Ignoring unknown mask_qc {qc!r} for object {object_id} t{timepoint}")
            # Normalised through _as_str first: a pandas null is truthy as a
            # bool and stringifies to "nan", so a blank cell restored as
            # reviewed and quietly marked an untouched object as decided.
            reviewed = _as_str(row.get("reviewed")).lower()
            item.reviewed = reviewed not in ("", "false", "0", "0.0", "no", "nan")
            item.notes = _as_str(row.get("notes"))
            applied += 1
        return applied


def save_review_sidecar(
    session: ReviewSession,
    annotations_path: str | Path,
    reviewer: str = "",
    when: datetime | None = None,
) -> Path:
    """Write the session's review state beside the annotations file."""
    path = review_sidecar_path(annotations_path)
    session.to_sidecar_frame(reviewer=reviewer, when=when).to_csv(path, index=False)
    logger.info(f"Wrote review state for {len(session.dirty_items)} object(s) to {path}")
    return path


def load_review_sidecar(session: ReviewSession, annotations_path: str | Path) -> int:
    """Restore review state onto ``session``. Returns how many items matched."""
    path = review_sidecar_path(annotations_path)
    if not path.exists():
        return 0
    try:
        df = pd.read_csv(path)
    except (OSError, ValueError) as exc:
        logger.warning(f"Could not read the review sidecar {path}: {exc}")
        return 0
    applied = session.apply_sidecar(df)
    logger.info(f"Restored review state for {applied} object(s) from {path}")
    return applied


def append_corrections_to_annotations(
    session: ReviewSession,
    annotations_path: str | Path,
    *,
    include_qc_flagged: bool = False,
    add_missing_classes: bool = False,
    reviewer: str = "sheet-review",
    when: datetime | None = None,
) -> dict[str, Any]:
    """Write the corrections into a NEW datetime-stamped annotation file.

    The original is never modified: the point of a stamped file is that the set a
    model was trained on stays recoverable.

    ``add_missing_classes`` defaults to False. ``FeatureLoader.get_training_data``
    inner-joins annotations to features but computes the class-name list *before*
    the join, so a class with no matching feature row misaligns every class id —
    a hard error in ``api.py`` and a silent off-by-one in Streamlit. A spreadsheet
    typo would land exactly there, so unknown labels are rejected and reported
    rather than quietly widening the template.
    """
    from bfs2.classification.annotation_csv import apply_rows_to_manager
    from bfs2.classification.annotation_versioning import save_annotations_stamped
    from bfs2.classification.annotations import AnnotationManager

    annotations_path = Path(annotations_path)
    rows = session.to_corrections_frame(include_qc_flagged=include_qc_flagged)
    n_excluded = sum(1 for i in session.items if i.reviewed and i.class_label and i.excluded_from_training)
    if include_qc_flagged:
        n_excluded = 0

    manager = AnnotationManager.load(annotations_path)
    # apply_rows_to_manager finishes by saving to manager.save_path, which
    # AnnotationManager.load set to the file we were asked not to touch.
    manager.save_path = None
    result = apply_rows_to_manager(manager, rows, add_missing_classes=add_missing_classes)

    # Flagged objects are REMOVED, not merely left out of the corrections.
    # Omitting them only means "do not update this one", so an object already
    # in the set keeps its old label and goes on training the classifier --
    # which is the opposite of what flagging a bad mask is for. The original
    # file is untouched either way; this only shapes the new stamped one.
    removed: list[tuple[str, int, int]] = []
    if not include_qc_flagged:
        for item in session.items:
            if not item.excluded_from_training:
                continue
            if manager.remove_annotation(
                object_id=item.object_id,
                timepoint=item.timepoint,
                scene_id=item.scene_id or None,
                dataset_id=item.dataset_id or None,
            ):
                removed.append((item.scene_id, item.object_id, item.timepoint))

    json_path, csv_path = save_annotations_stamped(manager, annotations_path, when=when, repoint=False)
    sidecar_path = save_review_sidecar(session, annotations_path, reviewer=reviewer, when=when)

    logger.info(
        f"Appended {result['applied']} correction(s) to {json_path.name} "
        f"({n_excluded} held out as QC-flagged, {len(removed)} QC-flagged example(s) "
        f"removed from the set, {result['skipped']} skipped)"
    )
    return {
        "json_path": json_path,
        "csv_path": csv_path,
        "sidecar_path": sidecar_path,
        "n_rows": int(len(rows)),
        "n_excluded_qc": n_excluded,
        "n_removed_qc": len(removed),
        "removed": removed,
        **result,
    }


def describe_session(session: ReviewSession) -> str:
    """One line for the status bar and the log."""
    total = len(session.items)
    position = f"{session.index + 1}/{total}" if total else "0/0"
    return (
        f"{session.flavour} sheet, tile {position}; "
        f"{session.n_changed} class change(s), {session.n_flagged} flagged, "
        f"{session.n_reviewed} reviewed"
    )


def load_session(csv_path: str | Path, annotations_path: str | Path | None = None) -> tuple[ReviewSession, int]:
    """Open an export and restore any review state saved against it."""
    session = ReviewSession.from_index_csv(csv_path)
    restored = load_review_sidecar(session, annotations_path) if annotations_path else 0
    return session, restored


def suggest_all(session: ReviewSession, partial_ratio: float = PARTIAL_NUCLEUS_RATIO) -> dict[str, int]:
    """Counts of the QC flags that *would* be suggested, for the summary line."""
    counts: dict[str, int] = {}
    for item in session.items:
        suggestion = suggest_mask_qc(item, partial_ratio=partial_ratio)
        if suggestion:
            counts[suggestion] = counts.get(suggestion, 0) + 1
    return counts


def iter_unreviewed(session: ReviewSession) -> Iterable[ReviewItem]:
    """Tiles nobody has decided yet — what "next unreviewed" steps through."""
    return (item for item in session.items if not item.reviewed)
