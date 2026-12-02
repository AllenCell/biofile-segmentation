"""What the plate layout lets a batch analysis conclude.

A shift between batches is either technical (laser, exposure, black
reference, preprocessing chain) or a real difference between the samples
each batch happened to image (plating density, treatment, plate position).
Unpaired metrics cannot tell the two apart. On the laser set the feature they
all called most severe -- neighbour distance, eps2 0.58 -- was plating
density between wells: imaged twice, the same well differed by eps2
0.007/0.001.

So the design is measured before anything is graded:

- **bridge units** (:func:`find_bridge_units`): a well, a control label or a
  stage position imaged in two or more batches. Within a bridge the biology
  is the same, so what is left (:func:`bridge_residuals`) is technical.
- **confounding** (:func:`confounding`): Cramér's V of batch against each
  biology column, plus levels confined to one batch. When batch and biology
  coincide, no correction can remove one without the other.
- **controls** (:func:`controls_in_every_batch`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats.contingency import association

from bfs2.analytics.batch_qc.metrics import batch_labels, epsilon_squared, numeric_values, ordered_batches
from bfs2.analytics.batch_qc.types import (
    BridgeStat,
    BridgeUnit,
    ConfoundingStat,
    DesignInfo,
    SeverityRubric,
)
from bfs2.analytics.explore.describe import plate_column
from bfs2.classification.batch_normalization import MIN_ROWS_FOR_BATCH_STATS

CONTROL_COLUMN_PREFIX = "control:"


def _plate_labels(frame: pd.DataFrame, unit_column: str) -> np.ndarray | None:
    """Each row's plate when the table has one (``Metadata_Plate`` in any case), else None.

    Every plate has an A01: a well label is one physical well only within its plate, so two plates'
    A01 must not become one bridge.
    """
    plate = plate_column(frame.columns)
    if plate is None or unit_column == plate:
        return None
    return batch_labels(frame, plate)


def _unit_masks(
    frame: pd.DataFrame,
    unit_columns: Sequence[str],
    control: tuple[str, str] | None,
) -> list[tuple[str, str, str | None, np.ndarray]]:
    """(column, value, plate, row mask) for every candidate unit."""
    masks: list[tuple[str, str, str | None, np.ndarray]] = []
    for column in unit_columns:
        if column not in frame.columns:
            continue
        values = batch_labels(frame, column)
        plates = _plate_labels(frame, column)
        for value in ordered_batches(values):
            mask = values == value
            if plates is None:
                masks.append((column, value, None, mask))
                continue
            for plate in pd.unique(plates[mask]):
                # A row with no plate is no known physical well: two unlabelled plates' A01 are not one unit.
                if plate is not None:
                    masks.append((column, value, plate, mask & (plates == plate)))
    if control is not None:
        column, label = control
        if column in frame.columns:
            values = batch_labels(frame, column)
            masks.append((CONTROL_COLUMN_PREFIX + column, str(label), None, values == str(label)))
    return masks


def find_bridge_units(
    frame: pd.DataFrame,
    batch_column: str,
    unit_columns: Sequence[str] = ("Metadata_Well",),
    *,
    control: tuple[str, str] | None = None,
    min_cells: int = MIN_ROWS_FOR_BATCH_STATS,
) -> tuple[BridgeUnit, ...]:
    """Units present in two or more batches with at least ``min_cells`` cells in each.

    ``unit_columns`` are columns whose values identify the same physical
    sample across batches (``Metadata_Well``, a shared ``Metadata_StageXY``).
    With a ``Metadata_Plate`` column a unit is also keyed by its plate, so the
    same well label on two plates is two units, and a row with no plate is in
    no unit (it names no known physical well). ``control=(column, label)``
    adds the control rows as one more unit. A batch with fewer than
    ``min_cells`` cells of a unit does not count: a median from a handful of
    cells is noise, not a bridge.
    """
    labels = batch_labels(frame, batch_column)
    batches = ordered_batches(labels)
    bridges: list[BridgeUnit] = []
    for column, value, plate, mask in _unit_masks(frame, unit_columns, control):
        counts = [(b, int(np.sum(mask & (labels == b)))) for b in batches]
        present = [(b, n) for b, n in counts if n >= min_cells]
        if len(present) >= 2:
            bridges.append(
                BridgeUnit(
                    column=column,
                    value=value,
                    batches=tuple(b for b, _ in present),
                    n_cells=tuple(n for _, n in present),
                    plate=plate,
                )
            )
    return tuple(bridges)


def _bridge_mask(frame: pd.DataFrame, bridge: BridgeUnit) -> np.ndarray:
    column = bridge.column.removeprefix(CONTROL_COLUMN_PREFIX)
    mask = batch_labels(frame, column) == bridge.value
    plates = None if bridge.column.startswith(CONTROL_COLUMN_PREFIX) else _plate_labels(frame, column)
    return mask if plates is None else mask & (plates == bridge.plate)


def bridge_residuals(
    frame: pd.DataFrame,
    groups: Mapping[str, Sequence[str]],
    batch_column: str,
    bridges: Iterable[BridgeUnit],
    *,
    max_cells_per_side: int = 3000,
    min_cells: int = MIN_ROWS_FOR_BATCH_STATS,
    seed: int = 0,
) -> tuple[BridgeStat, ...]:
    """Median eps2 per group between each pair of batches within each bridge unit.

    Same well, two batches: biology is held fixed, so a residual here is the
    technical part of the batch effect. Each side is capped at
    ``max_cells_per_side`` cells (seeded). A feature with fewer than
    ``min_cells`` finite values on either side is left out of the median.
    """
    labels = batch_labels(frame, batch_column)
    rng = np.random.default_rng(seed)
    values = {c: numeric_values(frame, c) for cols in groups.values() for c in cols if c in frame.columns}
    results: list[BridgeStat] = []
    for bridge in bridges:
        in_unit = _bridge_mask(frame, bridge)
        rows: dict[str, np.ndarray] = {}
        for batch in bridge.batches:
            idx = np.flatnonzero(in_unit & (labels == batch))
            if idx.size > max_cells_per_side:
                idx = np.sort(rng.choice(idx, max_cells_per_side, replace=False))
            rows[batch] = idx
        for batch_a, batch_b in combinations(bridge.batches, 2):
            for group, group_columns in groups.items():
                eps: list[float] = []
                for column in group_columns:
                    if column not in values:
                        continue
                    side_a = values[column][rows[batch_a]]
                    side_b = values[column][rows[batch_b]]
                    side_a, side_b = side_a[np.isfinite(side_a)], side_b[np.isfinite(side_b)]
                    if side_a.size < min_cells or side_b.size < min_cells:
                        continue
                    e = epsilon_squared(side_a, side_b)
                    if e is not None:
                        eps.append(e)
                results.append(
                    BridgeStat(
                        group=group,
                        column=bridge.column,
                        unit=bridge.label,
                        batch_a=batch_a,
                        batch_b=batch_b,
                        n_a=int(rows[batch_a].size),
                        n_b=int(rows[batch_b].size),
                        n_features=len(eps),
                        eps2_median=float(np.median(eps)) if eps else None,
                    )
                )
    return tuple(results)


def confounding(
    frame: pd.DataFrame,
    batch_column: str,
    biology_columns: Iterable[str],
    *,
    min_level_cells: int = MIN_ROWS_FOR_BATCH_STATS,
) -> tuple[ConfoundingStat, ...]:
    """Cramér's V of batch against each biology column, and levels seen in one batch only.

    V is 0 when every batch has the same mix of the biology column and 1 when
    the biology column identifies the batch. ``confined_levels`` lists levels
    with at least ``min_level_cells`` rows that occur in a single batch (a
    treatment imaged on one scope only). Columns not in the table are skipped;
    rows with a missing value in either column are ignored.
    """
    labels = batch_labels(frame, batch_column)
    results: list[ConfoundingStat] = []
    for column in biology_columns:
        if column not in frame.columns or column == batch_column:
            continue
        biology = batch_labels(frame, column)
        ok = np.array([b is not None and v is not None for b, v in zip(labels, biology, strict=True)], dtype=bool)
        table = pd.crosstab(pd.Series(biology[ok], name=column), pd.Series(labels[ok], name=batch_column))
        if table.empty:
            continue
        cramers_v = None
        if table.shape[0] >= 2 and table.shape[1] >= 2:
            cramers_v = float(association(table.to_numpy(), method="cramer", correction=False))
        confined: list[str] = []
        if table.shape[1] >= 2:
            for level, row in table.iterrows():
                if row.sum() >= min_level_cells and int((row > 0).sum()) == 1:
                    confined.append(str(level))
        results.append(
            ConfoundingStat(
                column=column, cramers_v=cramers_v, n_levels=int(table.shape[0]), confined_levels=tuple(confined)
            )
        )
    return tuple(results)


def controls_in_every_batch(
    frame: pd.DataFrame,
    batch_column: str,
    control_column: str,
    control_label: str,
    *,
    min_cells: int = MIN_ROWS_FOR_BATCH_STATS,
) -> tuple[bool, tuple[str, ...]]:
    """Whether every batch has at least ``min_cells`` control rows; the batches that do not."""
    if control_column not in frame.columns:
        raise KeyError(
            f"Control column {control_column!r} is not in the table. "
            f"Available Metadata_* columns: {sorted(c for c in frame.columns if str(c).startswith('Metadata_'))}"
        )
    labels = batch_labels(frame, batch_column)
    is_control = batch_labels(frame, control_column) == str(control_label)
    missing = tuple(b for b in ordered_batches(labels) if int(np.sum(is_control & (labels == b))) < min_cells)
    return not missing, missing


def detect_design(
    frame: pd.DataFrame,
    batch_column: str,
    *,
    bridge_columns: Sequence[str] = ("Metadata_Well",),
    biology_columns: Sequence[str] = ("predicted_class",),
    control: tuple[str, str] | None = None,
    min_cells: int = MIN_ROWS_FOR_BATCH_STATS,
    rubric: SeverityRubric | None = None,
) -> DesignInfo:
    """Bridges, confounding and controls in one :class:`DesignInfo`, with plain warnings."""
    rubric = rubric or SeverityRubric()
    batches = tuple(ordered_batches(batch_labels(frame, batch_column)))
    warnings: list[str] = []

    bridges = find_bridge_units(frame, batch_column, bridge_columns, control=control, min_cells=min_cells)
    present_bridge_columns = [c for c in bridge_columns if c in frame.columns]
    if not bridges:
        where = ", ".join(present_bridge_columns) if present_bridge_columns else "no bridge column in the table"
        warnings.append(
            f"No unit ({where}) was imaged in two batches with >= {min_cells} cells each, so technical and "
            "biological differences between batches cannot be separated. Image one control or reference well "
            "in every batch to make them separable."
        )

    missing_biology = [c for c in biology_columns if c not in frame.columns]
    if missing_biology:
        warnings.append(f"Biology column(s) not in the table, confounding not checked for: {missing_biology}")
    stats = confounding(frame, batch_column, biology_columns, min_level_cells=min_cells)
    for stat in stats:
        if stat.cramers_v is not None and stat.cramers_v >= rubric.confounding_v_high:
            warnings.append(
                f"Batch is confounded with {stat.column} (Cramér's V {stat.cramers_v:.2f} >= "
                f"{rubric.confounding_v_high}): a correction would remove the {stat.column} difference too."
            )
        elif stat.cramers_v is not None and stat.cramers_v >= rubric.confounding_v_low:
            warnings.append(
                f"Batch is partly confounded with {stat.column} (Cramér's V {stat.cramers_v:.2f} >= "
                f"{rubric.confounding_v_low})."
            )
        if stat.confined_levels:
            shown = ", ".join(stat.confined_levels[:5]) + (" ..." if len(stat.confined_levels) > 5 else "")
            warnings.append(
                f"{len(stat.confined_levels)} of {stat.n_levels} levels of {stat.column} appear in only one batch "
                f"({shown}); their difference from other batches cannot be told apart from the batch effect."
            )

    control_column: str | None = None
    control_label: str | None = None
    without: tuple[str, ...] = ()
    if control is not None:
        control_column, control_label = control[0], str(control[1])
        if control_column in frame.columns:
            _, without = controls_in_every_batch(
                frame, batch_column, control_column, control_label, min_cells=min_cells
            )
            if without:
                warnings.append(f"Batches without >= {min_cells} '{control_label}' control rows: {list(without)}")
        else:
            warnings.append(f"Control column {control_column!r} is not in the table.")
            without = batches

    return DesignInfo(
        batch_column=batch_column,
        batches=batches,
        bridges=bridges,
        confounding=stats,
        control_column=control_column,
        control_label=control_label,
        batches_without_controls=without,
        warnings=tuple(warnings),
    )


__all__ = [
    "bridge_residuals",
    "confounding",
    "controls_in_every_batch",
    "detect_design",
    "find_bridge_units",
]
