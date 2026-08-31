"""
Per-object orthogonal-projection contact sheets for annotation/prediction QC.

For every requested object this builds a small panel with xy / xz / yz
max-projections (intensity, with the object's mask contour drawn) and tiles
those panels into 10x10 (configurable) PNG "contact sheets", grouped into
subfolders by class. A companion CSV records the per-object metadata
(scene id, timepoint, object/track id, annotation class, prediction class,
class probability).

Design:
- The rendering/montage/filter/CSV logic here is pure ``numpy``/``pandas`` so it
  is fully unit-testable without a GPU, napari, or a display. (This is CPU
  display code operating on host arrays; ``cv2``/``imageio`` are numpy-only, so
  the ``get_array_module`` abstraction used by the processing pipeline does not
  apply here — mirroring the rest of ``bfs2/visualization``.)
- Text overlay (``cv2.putText``) and PNG writing (``imageio``) are lazy-imported
  and degrade gracefully when unavailable, so a missing optional dep never
  crashes an export (the sheet is still written, just without text labels).
- Volume access is an injected ``volume_provider`` callable, so the orchestrator
  can be driven by real on-disk loaders in the app and by fakes in tests.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# A provider maps (scene_id, storage_timepoint) -> (intensity_zyx, mask_zyx).
# Either array may be None when that scene/timepoint cannot be loaded.
VolumeProvider = Callable[[str, int], "tuple[np.ndarray | None, np.ndarray | None]"]


@dataclass
class ObjectRecord:
    """Metadata for one object to render onto a contact sheet."""

    scene_id: str
    object_id: int
    timepoint: int  # 1-based storage timepoint
    annotation_class: str = ""
    prediction_class: str = ""
    probability: float | None = None
    track_id: int | None = None

    def group_key(self, group_by: str) -> str:
        """Class label used to choose the object's subfolder."""
        if group_by == "prediction":
            return self.prediction_class or "unclassified"
        return self.annotation_class or "unlabeled"


# --------------------------------------------------------------------------- #
# Pure-numpy rendering helpers
# --------------------------------------------------------------------------- #
# ``find_objects`` sizes its output by the mask's *largest label value*, not by
# the number of objects present: it allocates one slot per label in 1..max, so a
# mask holding a handful of objects with very large ids (track-relabelled masks
# carry ids that grow with the movie) allocates proportionally to that maximum —
# ~56 bytes per label for a 3D mask (8 in the returned list, 48 in SciPy's C
# bookkeeping). Above this cap the per-object scan is used instead, which costs
# time but bounded memory. Real nucleus masks hold far fewer labels than this.
MAX_FIND_OBJECTS_LABEL = 1_000_000


def object_bounding_boxes(mask: np.ndarray) -> dict[int, tuple[slice, ...]] | None:
    """Bounding box of every label in ``mask``, from a single pass.

    ``crop_to_object`` locates its object with a full-volume ``mask ==
    object_id`` comparison. Rendering *n* objects out of one volume therefore
    costs *n* full scans of it (N28) — 4.5 ms per object on a (16, 512, 512)
    mask, and a contact-sheet export routinely renders hundreds. One
    ``scipy.ndimage.find_objects`` call yields every label's box from one pass,
    which the caller reuses for every object in that volume.

    Returns ``{label: slices}`` (labels absent from the mask are absent from the
    dict), or ``None`` when the boxes cannot be computed — a non-integer mask,
    which ``find_objects`` cannot label, or a sparse mask whose largest label
    exceeds :data:`MAX_FIND_OBJECTS_LABEL`. ``None`` means "fall back to the
    per-object scan", which is not the same as "no objects".
    """
    from scipy.ndimage import find_objects

    mask = np.asarray(mask)
    if not np.issubdtype(mask.dtype, np.integer):
        logger.debug(f"object_bounding_boxes: mask dtype {mask.dtype} is not integer; per-object scans will be used")
        return None
    max_label = int(mask.max(initial=0))
    if max_label > MAX_FIND_OBJECTS_LABEL:
        logger.debug(
            f"object_bounding_boxes: max label {max_label} exceeds {MAX_FIND_OBJECTS_LABEL}; "
            "per-object scans will be used"
        )
        return None
    return {label: sl for label, sl in enumerate(find_objects(mask), start=1) if sl is not None}


def crop_to_object(
    intensity: np.ndarray | None,
    mask: np.ndarray,
    object_id: int,
    pad: int = 2,
    bbox: tuple[slice, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Crop the intensity + boolean object mask to the object's 3D bounding box.

    Returns ``(intensity_crop, mask_bool_crop)`` or ``None`` when the object is
    absent from the mask. ``intensity`` may be ``None`` (a zero crop is returned
    so mask-only rendering still works).

    ``bbox`` is the object's un-padded bounding box (as returned by
    :func:`object_bounding_boxes`). When given, the full-volume scan that would
    otherwise locate the object is skipped and only the padded box is compared.
    """
    mask = np.asarray(mask)
    if bbox is None:
        obj = mask == object_id
        if not obj.any():
            return None
        coords = np.where(obj)
        mins = [int(c.min()) for c in coords]
        maxs = [int(c.max()) + 1 for c in coords]
    else:
        obj = None
        mins = [int(s.start) for s in bbox]
        maxs = [int(s.stop) for s in bbox]

    lo = [max(0, m - pad) for m in mins]
    hi = [min(dim, m + pad) for m, dim in zip(maxs, mask.shape, strict=False)]
    sl = tuple(slice(a, b) for a, b in zip(lo, hi, strict=False))

    if obj is None:
        mask_crop = mask[sl] == object_id
        if not mask_crop.any():
            return None
    else:
        mask_crop = obj[sl]
    if intensity is None:
        intensity_crop = np.zeros(mask_crop.shape, dtype=np.float32)
    else:
        intensity_crop = np.asarray(intensity)[sl].astype(np.float32, copy=False)
    return intensity_crop, mask_crop


def orthogonal_max_projections(volume: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (xy, xz, yz) max-projections of a (Z, Y, X) volume.

    - xy: max over Z -> (Y, X)
    - xz: max over Y -> (Z, X)
    - yz: max over X -> (Z, Y)
    """
    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D (Z, Y, X) volume, got shape {volume.shape}")
    xy = volume.max(axis=0)
    xz = volume.max(axis=1)
    yz = volume.max(axis=2)
    return xy, xz, yz


def normalize_to_uint8(img: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0) -> np.ndarray:
    """Percentile-stretch a 2D array to uint8 (handles flat/empty images)."""
    img = np.asarray(img, dtype=np.float32)
    if img.size == 0:
        return np.zeros(img.shape, dtype=np.uint8)
    lo = float(np.percentile(img, low_pct))
    hi = float(np.percentile(img, high_pct))
    if hi <= lo:
        lo, hi = float(img.min()), float(img.max())
    if hi <= lo:
        return np.zeros(img.shape, dtype=np.uint8)
    scaled = (img - lo) / (hi - lo)
    return (np.clip(scaled, 0.0, 1.0) * 255.0).astype(np.uint8)


def boundary_mask_2d(mask2d: np.ndarray) -> np.ndarray:
    """Boolean edge pixels of a 2D mask (object pixels adjacent to background)."""
    m = np.asarray(mask2d).astype(bool)
    if m.size == 0:
        return m
    edge = np.zeros_like(m)
    edge[:-1, :] |= m[:-1, :] != m[1:, :]
    edge[1:, :] |= m[1:, :] != m[:-1, :]
    edge[:, :-1] |= m[:, :-1] != m[:, 1:]
    edge[:, 1:] |= m[:, 1:] != m[:, :-1]
    return edge & m


def resize_nearest(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Nearest-neighbor resize of a 2D (gray) or 3D (H, W, C) image."""
    img = np.asarray(img)
    in_h, in_w = img.shape[:2]
    if in_h == 0 or in_w == 0:
        shape = (out_h, out_w) + img.shape[2:]
        return np.zeros(shape, dtype=img.dtype)
    ys = (np.arange(out_h) * in_h // out_h).clip(0, in_h - 1)
    xs = (np.arange(out_w) * in_w // out_w).clip(0, in_w - 1)
    return img[ys][:, xs]


def _projection_to_rgb(
    intensity_proj: np.ndarray,
    mask_proj: np.ndarray,
    thumb: int,
    contour_rgb: tuple[int, int, int],
) -> np.ndarray:
    """One projection -> (thumb, thumb, 3) uint8 RGB with mask contour drawn."""
    gray = normalize_to_uint8(intensity_proj)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    edge = boundary_mask_2d(mask_proj)
    if edge.any():
        rgb[edge] = np.array(contour_rgb, dtype=np.uint8)
    return resize_nearest(rgb, thumb, thumb)


def build_object_panel(
    intensity_crop: np.ndarray,
    mask_crop: np.ndarray,
    thumb: int = 96,
    gap: int = 2,
    contour_rgb: tuple[int, int, int] = (255, 255, 0),
) -> np.ndarray:
    """Render xy|xz|yz projections of one object into a single RGB strip.

    Returns a ``(thumb, 3*thumb + 2*gap, 3)`` uint8 image.
    """
    i_xy, i_xz, i_yz = orthogonal_max_projections(intensity_crop)
    m_xy, m_xz, m_yz = orthogonal_max_projections(np.asarray(mask_crop).astype(np.uint8))
    panels = [
        _projection_to_rgb(i_xy, m_xy, thumb, contour_rgb),
        _projection_to_rgb(i_xz, m_xz, thumb, contour_rgb),
        _projection_to_rgb(i_yz, m_yz, thumb, contour_rgb),
    ]
    sep = np.zeros((thumb, gap, 3), dtype=np.uint8)
    out: list[np.ndarray] = []
    for idx, p in enumerate(panels):
        out.append(p)
        if idx < len(panels) - 1:
            out.append(sep)
    return np.concatenate(out, axis=1)


def assemble_grid(
    tiles: Sequence[np.ndarray],
    rows: int = 10,
    cols: int = 10,
    gap: int = 4,
    bg: int = 16,
) -> list[np.ndarray]:
    """Tile equal-sized RGB ``tiles`` into ``rows x cols`` pages.

    Returns a list of page images (one per up-to ``rows*cols`` tiles).
    """
    if not tiles:
        return []
    th, tw = tiles[0].shape[:2]
    per_page = rows * cols
    page_h = rows * th + (rows + 1) * gap
    page_w = cols * tw + (cols + 1) * gap
    pages: list[np.ndarray] = []
    for start in range(0, len(tiles), per_page):
        chunk = tiles[start : start + per_page]
        page = np.full((page_h, page_w, 3), bg, dtype=np.uint8)
        for i, tile in enumerate(chunk):
            r, c = divmod(i, cols)
            y = gap + r * (th + gap)
            x = gap + c * (tw + gap)
            page[y : y + th, x : x + tw] = tile[:th, :tw]
        pages.append(page)
    return pages


# --------------------------------------------------------------------------- #
# Selection / metadata helpers (pure pandas)
# --------------------------------------------------------------------------- #
def filter_prediction_rows(
    df: pd.DataFrame,
    prob_min: float = 0.0,
    prob_max: float = 1.0,
    max_count: int | None = None,
    prob_column: str = "confidence",
) -> pd.DataFrame:
    """Select prediction rows within a probability range, lowest-confidence first.

    Returns at most ``max_count`` rows whose ``prob_column`` is in
    ``[prob_min, prob_max]``, sorted ascending so the least-confident objects
    (best annotation candidates) come first.
    """
    if df is None or len(df) == 0 or prob_column not in df.columns:
        return df.iloc[0:0] if df is not None else pd.DataFrame()
    probs = pd.to_numeric(df[prob_column], errors="coerce")
    sel = df[(probs >= prob_min) & (probs <= prob_max)].copy()
    sel = sel.assign(_p=pd.to_numeric(sel[prob_column], errors="coerce")).sort_values("_p").drop(columns="_p")
    if max_count is not None and max_count >= 0:
        sel = sel.head(max_count)
    return sel


def records_to_dataframe(records: Iterable[ObjectRecord]) -> pd.DataFrame:
    """Build the export CSV table from object records."""
    rows = [
        {
            "scene_id": r.scene_id,
            "object_id": r.object_id,
            "track_id": r.track_id,
            "timepoint": r.timepoint,
            "annotation_class": r.annotation_class,
            "prediction_class": r.prediction_class,
            "probability": r.probability,
        }
        for r in records
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "scene_id",
            "object_id",
            "track_id",
            "timepoint",
            "annotation_class",
            "prediction_class",
            "probability",
        ],
    )


def sanitize_name(name: str, fallback: str = "unnamed") -> str:
    """Make a string safe to use as a folder/file name."""
    cleaned = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(name).strip())
    cleaned = cleaned.strip("._")
    return cleaned or fallback


def tile_caption(record: ObjectRecord) -> list[str]:
    """Short per-tile label lines for the text overlay."""
    prob = "" if record.probability is None else f"{float(record.probability):.2f}"
    return [
        f"{record.scene_id} t{record.timepoint} o{record.object_id}",
        f"A:{record.annotation_class or '-'}",
        f"P:{record.prediction_class or '-'} {prob}".rstrip(),
    ]


# --------------------------------------------------------------------------- #
# Record building (join annotations <-> predictions); pure pandas
# --------------------------------------------------------------------------- #
def _scene_column(df: pd.DataFrame) -> str | None:
    """Name of the scene/position column in a predictions frame, if any."""
    for cand in ("scene_id", "position", "scene"):
        if cand in df.columns:
            return cand
    return None


def ensure_confidence_column(df: pd.DataFrame, prob_prefix: str = "prob_") -> tuple[pd.DataFrame, str | None]:
    """Guarantee a single confidence column, deriving it from per-class probs.

    Returns ``(df, column_name)``. If neither ``confidence`` nor any
    ``prob_<class>`` column exists, ``column_name`` is ``None``.
    """
    if "confidence" in df.columns:
        return df, "confidence"
    prob_cols = [c for c in df.columns if c.startswith(prob_prefix)]
    if prob_cols:
        df = df.copy()
        df["confidence"] = df[prob_cols].max(axis=1)
        return df, "confidence"
    return df, None


def _coerce_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def build_prediction_lookup(
    predictions_df: pd.DataFrame | None,
) -> dict[tuple[str, int, int], tuple[str, float | None]]:
    """Map (scene_id, object_id, timepoint) -> (predicted_class, probability)."""
    if predictions_df is None or len(predictions_df) == 0:
        return {}
    df, prob_col = ensure_confidence_column(predictions_df)
    scene_col = _scene_column(df)
    lookup: dict[tuple[str, int, int], tuple[str, float | None]] = {}
    for row in df.itertuples(index=False):
        d = row._asdict()
        obj = _coerce_int(d.get("object_id"))
        tp = _coerce_int(d.get("timepoint"))
        if obj is None or tp is None:
            continue
        scene = str(d.get(scene_col, "")) if scene_col else ""
        pred = str(d.get("predicted_class", "") or "")
        prob = d.get(prob_col) if prob_col else None
        try:
            prob = None if prob is None else float(prob)
        except (TypeError, ValueError):
            prob = None
        lookup[(scene, obj, tp)] = (pred, prob)
    return lookup


def annotation_records(
    annotations: Sequence[dict[str, Any]],
    predictions_df: pd.DataFrame | None = None,
) -> list[ObjectRecord]:
    """Build ObjectRecords from annotation dicts, joining prediction class/prob.

    ``annotations`` are dicts from ``AnnotationManager.get_all_annotations()``
    (keys: object_id, timepoint, scene_id, track_id, label). Prediction class and
    probability are looked up from ``predictions_df`` by (scene, object, timepoint)
    when available.
    """
    lookup = build_prediction_lookup(predictions_df)
    records: list[ObjectRecord] = []
    for ann in annotations:
        obj = _coerce_int(ann.get("object_id"))
        tp = _coerce_int(ann.get("timepoint"))
        if obj is None or tp is None:
            continue
        scene = str(ann.get("scene_id", "") or "")
        pred, prob = lookup.get((scene, obj, tp), ("", None))
        records.append(
            ObjectRecord(
                scene_id=scene,
                object_id=obj,
                timepoint=tp,
                annotation_class=str(ann.get("label", "") or ""),
                prediction_class=pred,
                probability=prob,
                track_id=_coerce_int(ann.get("track_id")),
            )
        )
    return records


def prediction_records(
    predictions_df: pd.DataFrame | None,
    prob_min: float = 0.0,
    prob_max: float = 1.0,
    max_count: int | None = None,
    annotations: Sequence[dict[str, Any]] | None = None,
) -> list[ObjectRecord]:
    """Build ObjectRecords from predictions, filtered by probability range/count.

    Rows are restricted to ``[prob_min, prob_max]`` and the lowest-confidence
    ``max_count`` are kept (best candidates to add to the training set). Any
    existing annotation class is joined in by (scene, object, timepoint).
    """
    if predictions_df is None or len(predictions_df) == 0:
        return []
    df, prob_col = ensure_confidence_column(predictions_df)
    if prob_col is None:
        return []
    scene_col = _scene_column(df)
    filtered = filter_prediction_rows(df, prob_min, prob_max, max_count, prob_column=prob_col)

    anno_lookup: dict[tuple[str, int, int], str] = {}
    for ann in annotations or []:
        obj = _coerce_int(ann.get("object_id"))
        tp = _coerce_int(ann.get("timepoint"))
        if obj is None or tp is None:
            continue
        anno_lookup[(str(ann.get("scene_id", "") or ""), obj, tp)] = str(ann.get("label", "") or "")

    records: list[ObjectRecord] = []
    for row in filtered.itertuples(index=False):
        d = row._asdict()
        obj = _coerce_int(d.get("object_id"))
        tp = _coerce_int(d.get("timepoint"))
        if obj is None or tp is None:
            continue
        scene = str(d.get(scene_col, "")) if scene_col else ""
        try:
            prob = float(d.get(prob_col))
        except (TypeError, ValueError):
            prob = None
        records.append(
            ObjectRecord(
                scene_id=scene,
                object_id=obj,
                timepoint=tp,
                annotation_class=anno_lookup.get((scene, obj, tp), ""),
                prediction_class=str(d.get("predicted_class", "") or ""),
                probability=prob,
                track_id=_coerce_int(d.get("track_id")),
            )
        )
    return records


# --------------------------------------------------------------------------- #
# Lazy / optional text + PNG IO
# --------------------------------------------------------------------------- #
def draw_caption(tile: np.ndarray, lines: Sequence[str], strip_h: int = 34) -> np.ndarray:
    """Append a caption strip beneath a tile (uses cv2 if available).

    Always returns a valid image: if ``cv2`` is missing the strip is blank, so
    an export never fails just because the text backend is unavailable.
    """
    tw = tile.shape[1]
    strip = np.zeros((strip_h, tw, 3), dtype=np.uint8)
    try:  # pragma: no cover - exercised only when cv2 is installed
        import cv2

        for i, line in enumerate(lines[:3]):
            y = 11 + i * 11
            cv2.putText(strip, str(line), (2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (235, 235, 235), 1, cv2.LINE_AA)
    except Exception as exc:  # pragma: no cover
        logger.debug(f"caption text unavailable (cv2 missing?): {exc}")
    return np.concatenate([tile, strip], axis=0)


def write_png(path: Path, image: np.ndarray) -> bool:
    """Write an RGB uint8 image to PNG via imageio, then cv2, else fail soft."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v3 as iio

        iio.imwrite(path, np.asarray(image, dtype=np.uint8))
        return True
    except Exception as exc:  # pragma: no cover - depends on optional dep
        logger.debug(f"imageio PNG write failed ({exc}); trying cv2")
    try:  # pragma: no cover
        import cv2

        cv2.imwrite(str(path), np.asarray(image, dtype=np.uint8)[:, :, ::-1])
        return True
    except Exception as exc:  # pragma: no cover
        logger.error(f"Could not write PNG {path}: {exc}")
        return False


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def export_contact_sheets(
    records: Sequence[ObjectRecord],
    volume_provider: VolumeProvider,
    output_dir: str | Path,
    version_name: str,
    *,
    group_by: str = "annotation",
    thumb: int = 96,
    grid: tuple[int, int] = (10, 10),
    draw_text: bool = True,
    png_writer: Callable[[Path, np.ndarray], bool] = write_png,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Render contact sheets + CSV for ``records`` into ``output_dir/version_name``.

    For each record the matching scene/timepoint volume is fetched via
    ``volume_provider``, the object is cropped and rendered to a panel, panels
    are grouped by class and tiled into pages, and one PNG per page is written
    under ``<output_dir>/<version_name>/<class>/``. A
    ``contact_sheet_index.csv`` with every record is written at the version root.

    Records are *processed* grouped by (scene, timepoint) so only one volume
    pair is held at a time, but panels are emitted in the caller's original
    record order, so page layout and the index CSV are unaffected.

    Returns a summary dict: ``{"version_dir", "csv_path", "n_objects",
    "n_skipped", "pages_per_class"}``.
    """
    rows, cols = grid
    version_dir = Path(output_dir) / sanitize_name(version_name)
    version_dir.mkdir(parents=True, exist_ok=True)

    tiles_by_class: dict[str, list[np.ndarray]] = {}
    rendered: list[ObjectRecord] = []
    n_skipped = 0
    total = len(records)

    # N24: the fetched volumes used to accumulate in a dict that was never
    # evicted, so an export spanning S scenes x T timepoints held every
    # intensity+mask pair simultaneously (~1.5 GB per key at (60, 2048, 2048)).
    # Visiting the records grouped by key makes a single-entry cache sufficient:
    # each volume is fetched once and released as soon as its group is done.
    # Sorting the *iteration* only — the render order below is the original one.
    order = sorted(range(total), key=lambda i: (records[i].scene_id, records[i].timepoint))
    panels: list[tuple[int, np.ndarray]] = []  # (original record index, panel)

    cached_key: tuple[str, int] | None = None
    intensity: np.ndarray | None = None
    mask: np.ndarray | None = None
    boxes: dict[int, tuple[slice, ...]] | None = None

    for done, idx in enumerate(order):
        rec = records[idx]
        if progress is not None:
            progress(done, total)
        key = (rec.scene_id, rec.timepoint)
        if key != cached_key:
            # Drop the previous pair *before* fetching the next one, so peak
            # memory holds one volume pair rather than two.
            intensity = mask = None
            boxes = None
            cached_key = key
            try:
                intensity, mask = volume_provider(rec.scene_id, rec.timepoint)
            except Exception as exc:
                logger.warning(f"volume_provider failed for {key}: {exc}")
                intensity, mask = None, None
            if mask is not None:
                # N28: one find_objects pass per volume instead of one
                # full-volume `mask == object_id` scan per record.
                boxes = object_bounding_boxes(mask)
        if mask is None:
            n_skipped += 1
            continue
        bbox = None
        if boxes is not None:
            bbox = boxes.get(rec.object_id)
            if bbox is None:  # label absent from this volume
                n_skipped += 1
                continue
        crop = crop_to_object(intensity, mask, rec.object_id, bbox=bbox)
        if crop is None:
            n_skipped += 1
            continue
        panel = build_object_panel(crop[0], crop[1], thumb=thumb)
        # The intensity crop can be a *view* into the fetched volume (when the
        # volume is already float32), which would keep it alive past the next
        # fetch and defeat the single-entry cache. The panel is a fresh array.
        del crop
        if draw_text:
            panel = draw_caption(panel, tile_caption(rec))
        panels.append((idx, panel))

    # Restore the caller's record order before tiling.
    for idx, panel in sorted(panels, key=lambda t: t[0]):
        rec = records[idx]
        tiles_by_class.setdefault(sanitize_name(rec.group_key(group_by)), []).append(panel)
        rendered.append(rec)

    pages_per_class: dict[str, int] = {}
    for class_name, tiles in tiles_by_class.items():
        pages = assemble_grid(tiles, rows=rows, cols=cols)
        class_dir = version_dir / class_name
        written_pages = 0
        for page_idx, page in enumerate(pages):
            out_path = class_dir / f"{class_name}_sheet_{page_idx:03d}.png"
            if png_writer(out_path, page):
                written_pages += 1
            else:
                logger.error(f"Failed to write contact sheet page: {out_path}")
        pages_per_class[class_name] = written_pages

    csv_path = version_dir / "contact_sheet_index.csv"
    records_to_dataframe(rendered).to_csv(csv_path, index=False)

    if progress is not None:
        progress(total, total)

    return {
        "version_dir": version_dir,
        "csv_path": csv_path,
        "n_objects": len(rendered),
        "n_skipped": n_skipped,
        "pages_per_class": pages_per_class,
    }
