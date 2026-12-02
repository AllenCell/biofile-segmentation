"""
Dataset traits: the facts about a merged Data Viewer table that decide its view mode.

The Data Viewer used to judge "is this a tracking project?" from the scene it
opened on, which is the lexicographically first one, and keyed everything else
(the header, the rail, the default panels) on that one boolean. This module
replaces that with a small, frozen :class:`DatasetTraits` record built from the
table's column names plus a handful of summary counts, aggregated over EVERY
scene (see :func:`build_dataset_traits`).

Everything here is pure: no DuckDB, no Dash, no numpy. The store computes the
inputs (one ``GROUP BY scene_key`` pass) and the mode registry in
:mod:`bfs2.ui.dashboard.modes` consumes the result.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "AREA_COLUMN_TOKEN",
    "SCENE_KEY_COLUMN",
    "VOLUME_COLUMN_TOKEN",
    "Z_COLUMN_PREFIXES",
    "DatasetTraits",
    "SceneSummary",
    "build_dataset_traits",
    "class_columns_from_schema",
    "group_columns_from_schema",
    "is_3d_from_schema",
    "natural_sort_key",
    "size_column_from_schema",
    "well_column_from_schema",
]

# Substrings that identify the per-object size column. A 3-D table carries
# ``gpu_volume_um3_C<n>...``; a single-plane table carries ``gpu_area_um2_C<n>...``
# instead (bfs2/features/batch_processor.py drops the voxel count for it).
VOLUME_COLUMN_TOKEN = "gpu_volume_um3"
AREA_COLUMN_TOKEN = "gpu_area_um2"

# Column-name prefixes that only a 3-D table has: feature extraction drops every
# Z centroid / Z bounding-box column when there is no Z step.
Z_COLUMN_PREFIXES = ("gpu_centroid_z", "gpu_bbox_z")

# The store's normalized scene column (always present in the merged view).
SCENE_KEY_COLUMN = "scene_key"

_METADATA_PREFIX = "metadata_"
_WELL_SUFFIX = "well"
_PLATE_BATCH_SUFFIXES = ("plate", "batch")
_CONDITION_TOKENS = ("compound", "treatment", "condition", "pert", "drug", "dose", "concentration")
_STRING_TYPE_PREFIXES = ("VARCHAR", "TEXT", "STRING", "CHAR", "BPCHAR", "ENUM", "OBJECT", "CATEGORY")
_PREDICTED_CLASS_COLUMN = "predicted_class"
_PER_RUN_CLASS_PREFIX = "class__"

# Grouping tiers, best first (see group_columns_from_schema).
_TIER_WELL, _TIER_CONDITION, _TIER_PLATE_BATCH, _TIER_OTHER_METADATA, _TIER_SCENE = range(5)

_DIGIT_RUN = re.compile(r"(\d+)")


@dataclass(frozen=True)
class SceneSummary:
    """Counts for ONE scene, as the store's single ``GROUP BY scene_key`` pass returns them.

    ``n_tracks`` is the number of distinct non-NULL ``track_id`` values in the
    scene; ``0`` means the scene has no tracking results.
    """

    scene: str
    n_objects: int
    n_timepoints: int
    n_tracks: int = 0


@dataclass(frozen=True)
class DatasetTraits:
    """The facts about a merged table that decide how the Data Viewer presents it.

    Built by :func:`build_dataset_traits`; every count is taken over ALL scenes.

    Attributes
    ----------
    n_objects : int
        Rows (objects) in the merged table.
    n_scenes : int
        Scenes holding at least one object. A table with no scene column counts as
        one scene.
    max_timepoints : int
        Largest number of distinct timepoints in any one scene.
    tracked_scenes : int
        Scenes with at least one non-NULL ``track_id``.
    n_tracks : int
        Distinct tracks summed over scenes (track ids repeat across scenes).
    has_lineage : bool
        At least one track has a parent (``parent_id >= 0``).
    has_predictions : bool
        A classifier run drives ``predicted_class``. The column itself always
        exists (all NULL without a run), so this must come from the sources.
    has_confidence : bool
        The predictions carry a confidence value.
    is_3d : bool
        ``False`` only for a single-plane table (see :func:`is_3d_from_schema`).
    size_col : str | None
        Per-object size column: the µm³ volume, else the µm² area, else ``None``.
    well_col : str | None
        ``Metadata_Well`` when present.
    group_cols : tuple[str, ...]
        Grouping candidates, best first (see :func:`group_columns_from_schema`).
    class_cols : tuple[str, ...]
        Categorical class columns: ``predicted_class`` (only with a classifier
        run), then every per-run ``class__<run>`` column.
    n_datasets : int
        Number of projects merged into the table. Always 1 today; reserved for the
        multi-project viewer, which unions projects under a ``dataset_id``.
    """

    n_objects: int
    n_scenes: int
    max_timepoints: int
    tracked_scenes: int
    n_tracks: int
    has_lineage: bool
    has_predictions: bool
    has_confidence: bool
    is_3d: bool
    size_col: str | None
    well_col: str | None
    group_cols: tuple[str, ...]
    class_cols: tuple[str, ...] = ()
    n_datasets: int = 1

    @property
    def dims(self) -> str:
        """``"3d"`` or ``"2d"``."""
        return "3d" if self.is_3d else "2d"

    @property
    def is_timelapse(self) -> bool:
        """At least one scene has more than one timepoint."""
        return self.max_timepoints > 1

    @property
    def class_col(self) -> str | None:
        """The preferred class column, or ``None`` when there is none."""
        return self.class_cols[0] if self.class_cols else None

    @property
    def is_multi_dataset(self) -> bool:
        """More than one project is merged into the table."""
        return self.n_datasets > 1


def natural_sort_key(value: object) -> tuple:
    """Sort key that orders embedded numbers numerically: ``S2`` before ``S10``.

    Text runs compare case-insensitively and digit runs as integers, so
    ``sorted(["S10", "S2", "S1", "S0"], key=natural_sort_key)`` gives
    ``["S0", "S1", "S2", "S10"]``. ``None`` sorts first. The raw string breaks
    ties (``S01`` vs ``S1``), so the order is total and deterministic.
    """
    text = "" if value is None else str(value)
    # re.split with a capturing group puts the digit runs at the odd indices.
    parts = tuple((0, int(tok)) if i % 2 else (1, tok.lower()) for i, tok in enumerate(_DIGIT_RUN.split(text)) if tok)
    return (parts, text)


def _is_string_type(type_name: str | None) -> bool:
    return str(type_name or "").upper().startswith(_STRING_TYPE_PREFIXES)


def _metadata_suffix(column: str) -> str | None:
    low = column.lower()
    return low[len(_METADATA_PREFIX) :] if low.startswith(_METADATA_PREFIX) else None


def well_column_from_schema(columns: Sequence[str]) -> str | None:
    """Return the ``Metadata_Well`` column (any capitalisation), or ``None``."""
    return next((c for c in columns if _metadata_suffix(c) == _WELL_SUFFIX), None)


def _group_tier(column: str, column_types: Mapping[str, str] | None) -> int | None:
    if column == SCENE_KEY_COLUMN:
        return _TIER_SCENE
    suffix = _metadata_suffix(column)
    if suffix is None:
        return None
    if suffix == _WELL_SUFFIX:
        return _TIER_WELL
    if column_types is not None and not _is_string_type(column_types.get(column)):
        return None
    if any(tok in suffix for tok in _CONDITION_TOKENS):
        return _TIER_CONDITION
    if suffix.startswith(_PLATE_BATCH_SUFFIXES):
        return _TIER_PLATE_BATCH
    return _TIER_OTHER_METADATA


def group_columns_from_schema(
    columns: Sequence[str],
    column_types: Mapping[str, str] | None = None,
    distinct_counts: Mapping[str, int] | None = None,
) -> tuple[str, ...]:
    """Rank the columns the viewer can group objects by, best first.

    Order: ``Metadata_Well``; condition-like ``Metadata_*`` columns (Compound,
    Treatment, Condition, Dose, Concentration, Drug, ``pert_*``); ``Metadata_Plate*``
    / ``Metadata_Batch*``; any other ``Metadata_*`` column; then ``scene_key``.
    Within a tier the schema order is kept.

    With ``column_types`` given, a ``Metadata_*`` column other than the well must
    be a string type to qualify (a numeric dose is a measurement axis until the
    plate map casts it). With ``distinct_counts`` given, a column holding a single
    value groups nothing and moves to the end. No cardinality cap applies: a
    96-scene plate still groups by ``scene_key``.
    """
    ranked: list[tuple[int, int, int, str]] = []
    for pos, col in enumerate(columns):
        tier = _group_tier(col, column_types)
        if tier is None:
            continue
        constant = distinct_counts is not None and col in distinct_counts and distinct_counts[col] <= 1
        ranked.append((int(constant), tier, pos, col))
    return tuple(col for *_, col in sorted(ranked))


def class_columns_from_schema(columns: Sequence[str], has_predictions: bool) -> tuple[str, ...]:
    """Return the categorical class columns: ``predicted_class`` then ``class__<run>``.

    ``predicted_class`` is listed only when ``has_predictions``: the merged view
    always carries it, as an all-NULL column when no classifier has run.
    """
    out = [_PREDICTED_CLASS_COLUMN] if has_predictions and _PREDICTED_CLASS_COLUMN in columns else []
    out.extend(c for c in columns if c.startswith(_PER_RUN_CLASS_PREFIX))
    return tuple(out)


def size_column_from_schema(columns: Sequence[str]) -> str | None:
    """Return the per-object size column: the first µm³ volume, else the first µm² area."""
    for token in (VOLUME_COLUMN_TOKEN, AREA_COLUMN_TOKEN):
        found = next((c for c in columns if token in c.lower()), None)
        if found is not None:
            return found
    return None


def is_3d_from_schema(columns: Sequence[str]) -> bool:
    """Decide the 2-D | 3-D flag from column names alone.

    A table is 2-D when it has no ``gpu_centroid_z*`` / ``gpu_bbox_z*`` column, no
    ``gpu_volume_um3`` column, and a ``gpu_area_um2`` column: exactly what feature
    extraction writes for a single-plane image. Every other table is 3-D,
    including one that carries none of these columns.
    """
    lowered = [c.lower() for c in columns]
    has_z = any(c.startswith(Z_COLUMN_PREFIXES) for c in lowered)
    has_volume = any(VOLUME_COLUMN_TOKEN in c for c in lowered)
    has_area = any(AREA_COLUMN_TOKEN in c for c in lowered)
    return has_z or has_volume or not has_area


def build_dataset_traits(
    columns: Sequence[str],
    scenes: Sequence[SceneSummary],
    *,
    column_types: Mapping[str, str] | None = None,
    distinct_counts: Mapping[str, int] | None = None,
    has_lineage: bool = False,
    has_predictions: bool = False,
    has_confidence: bool = False,
    n_datasets: int = 1,
) -> DatasetTraits:
    """Build :class:`DatasetTraits` from column names plus per-scene counts (pure).

    ``scenes`` holds one :class:`SceneSummary` per scene; the counts are
    aggregated over all of them, so a project tracked only in its third scene is
    still a tracked project. Scenes with no objects are ignored. ``column_types``
    and ``distinct_counts`` refine the grouping columns
    (:func:`group_columns_from_schema`); ``has_confidence`` only counts with
    ``has_predictions``.
    """
    populated = [s for s in scenes if s.n_objects > 0]
    columns = list(columns)
    return DatasetTraits(
        n_objects=sum(int(s.n_objects) for s in populated),
        n_scenes=len(populated),
        max_timepoints=max((int(s.n_timepoints) for s in populated), default=0),
        tracked_scenes=sum(1 for s in populated if s.n_tracks > 0),
        n_tracks=sum(int(s.n_tracks) for s in populated),
        has_lineage=bool(has_lineage),
        has_predictions=bool(has_predictions),
        has_confidence=bool(has_predictions and has_confidence),
        is_3d=is_3d_from_schema(columns),
        size_col=size_column_from_schema(columns),
        well_col=well_column_from_schema(columns),
        group_cols=group_columns_from_schema(columns, column_types, distinct_counts),
        class_cols=class_columns_from_schema(columns, has_predictions),
        n_datasets=max(1, int(n_datasets)),
    )
