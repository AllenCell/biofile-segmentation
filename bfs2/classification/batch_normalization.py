"""Per-batch robust z-score, for pooling plates that do not already agree.

Stage 3 of ``docs/plans/multi-project-training-sets.md``. Build on it only if
:mod:`bfs2.classification.cross_validation` says the batch effect is real —
the plan is explicit that this is gated on a measurement, not assumed.

**Why the existing scaler is not this.** ``cls_normalize`` fits ONE
StandardScaler/RobustScaler over the whole loaded table. Pooling N plates and
z-scoring the union centres the *mixture*; it does not remove per-plate
offsets. Whatever that setting is, it is not batch correction.

**Median and MAD, not mean and standard deviation.** A plate with a handful of
saturated or mis-segmented cells would drag a mean; the median does not move.

**The asymmetry that makes this a contract, not a parameter.** Classifying a
*new* plate requires that plate's own median and MAD, computed from the plate
being predicted — never from the training plates. Using training statistics
would reintroduce exactly the offset this removes. So a model normalised this
way cannot be handed a single row and asked to predict: it needs enough
unlabelled cells from the new plate to estimate from (in practice a plate has
thousands). :func:`normalize_new_batch` enforces that rather than letting an
undersized batch produce quietly wrong numbers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Scale factor making MAD a consistent estimator of the standard deviation for
# normally distributed data, so these values stay comparable to a z-score.
MAD_TO_SIGMA = 1.4826

# Below this, a plate's median/MAD are too noisy to correct with: the
# "correction" would be dominated by which cells happen to be in the sample,
# and silently shifting a batch by a bad estimate is worse than not shifting.
MIN_ROWS_FOR_BATCH_STATS = 30


@dataclass
class BatchStats:
    """Per-feature centre and scale for one batch."""

    dataset_id: str
    n_rows: int
    median: dict[str, float]
    scale: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "n_rows": self.n_rows,
            "median": self.median,
            "scale": self.scale,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BatchStats:
        return cls(
            dataset_id=data["dataset_id"],
            n_rows=int(data["n_rows"]),
            median=dict(data["median"]),
            scale=dict(data["scale"]),
        )


def compute_batch_stats(frame: pd.DataFrame, feature_columns: list[str], dataset_id: str = "") -> BatchStats:
    """Median and MAD-derived scale for one batch.

    A zero MAD (a constant feature within this plate) becomes a scale of 1.0:
    dividing by it would produce inf/NaN, and a feature with no spread carries
    no information to rescale anyway.
    """
    median: dict[str, float] = {}
    scale: dict[str, float] = {}
    for column in feature_columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            median[column] = 0.0
            scale[column] = 1.0
            continue
        centre = float(np.median(values))
        mad = float(np.median(np.abs(values - centre))) * MAD_TO_SIGMA
        median[column] = centre
        scale[column] = mad if mad > 0 else 1.0
    return BatchStats(dataset_id=str(dataset_id), n_rows=int(len(frame)), median=median, scale=scale)


def apply_batch_stats(frame: pd.DataFrame, feature_columns: list[str], stats: BatchStats) -> pd.DataFrame:
    """Return a copy of ``frame`` with ``feature_columns`` robust z-scored."""
    out = frame.copy()
    for column in feature_columns:
        centre = stats.median.get(column, 0.0)
        spread = stats.scale.get(column, 1.0) or 1.0
        # astype(float) first: an integer-typed feature column receiving a
        # float z-score through .loc raises a pandas incompatible-dtype
        # warning today and is slated to become an error.
        out[column] = (pd.to_numeric(out[column], errors="coerce").astype(float) - centre) / spread
    return out


def normalize_per_batch(
    frame: pd.DataFrame,
    feature_columns: list[str],
    batch_column: str = "dataset_id",
    population: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, BatchStats], dict[str, Any]]:
    """Robust z-score each batch against **its own** statistics.

    Returns ``(normalized, stats_per_batch, report)``. The stats are returned
    so they can be persisted for inspection, NOT so they can be applied to a
    new plate — see the module docstring.

    ``population`` is the set of rows each batch's median and MAD are estimated
    from; ``frame`` is what gets transformed. They differ whenever ``frame``
    holds only the labelled rows of a plate, and then they must be given
    separately: :func:`normalize_new_batch` estimates from the whole plate at
    prediction time, so estimating here from whichever cells an annotator
    happened to label trains the model in coordinates no prediction run
    reproduces. Omitted, the statistics come from ``frame`` itself, which is
    only the same contract when ``frame`` already is the whole population.

    A batch with too few rows to estimate from is left untouched and named in
    the report, because a correction computed from 4 cells is not a
    correction.
    """
    if batch_column not in frame.columns:
        raise ValueError(
            f"No {batch_column!r} column; per-batch normalisation needs to know which plate each row "
            "came from. Assemble the table through training_manifest.assemble_training_table, which "
            "tags every row."
        )
    if population is not None and batch_column not in population.columns:
        raise ValueError(
            f"No {batch_column!r} column in the population frame; it has to say which plate each row "
            "came from or its statistics cannot be matched to the rows being transformed. Load it "
            "through training_manifest.load_population_frames, which tags every row."
        )

    out = frame.copy()
    # Same reason as apply_batch_stats: these columns receive float z-scores
    # through .loc below, and an integer column would warn (and eventually
    # raise) on the assignment.
    for column in feature_columns:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce").astype(float)
    stats_groups: dict[str, pd.DataFrame] | None = None
    if population is not None:
        stats_groups = {str(name): rows for name, rows in population.groupby(batch_column, sort=False)}

    stats: dict[str, BatchStats] = {}
    too_small: dict[str, int] = {}
    stats_rows_per_batch: dict[str, int] = {}
    for dataset_id, group in frame.groupby(batch_column, sort=False):
        name = str(dataset_id)
        if stats_groups is None:
            stats_rows = group
        else:
            from_population = stats_groups.get(name)
            if from_population is None:
                raise ValueError(
                    f"Batch {name!r} has rows to normalise but none in the population frame, so its "
                    f"median and MAD cannot be estimated. The population must cover every batch in the "
                    f"table; it holds {sorted(stats_groups)}."
                )
            stats_rows = from_population
        stats_rows_per_batch[name] = int(len(stats_rows))
        if len(stats_rows) < MIN_ROWS_FOR_BATCH_STATS:
            too_small[name] = int(len(stats_rows))
            continue
        batch_stats = compute_batch_stats(stats_rows, feature_columns, dataset_id=name)
        stats[name] = batch_stats
        out.loc[group.index, feature_columns] = apply_batch_stats(group, feature_columns, batch_stats)[
            feature_columns
        ].to_numpy()

    report: dict[str, Any] = {
        "batches_normalized": sorted(stats),
        "batches_left_alone": too_small,
        "stats_rows_per_batch": stats_rows_per_batch,
        "n_features": len(feature_columns),
    }
    if too_small:
        logger.warning(
            f"Left {len(too_small)} batch(es) un-normalised, too few rows to estimate from "
            f"(< {MIN_ROWS_FOR_BATCH_STATS}): {too_small}"
        )
    logger.info(f"Per-batch normalised {len(stats)} batch(es) over {len(feature_columns)} features")
    return out, stats, report


def normalize_new_batch(
    frame: pd.DataFrame,
    feature_columns: list[str],
    dataset_id: str = "",
) -> tuple[pd.DataFrame, BatchStats]:
    """Normalise a plate being predicted, using that plate's own statistics.

    This is the inference half of the contract, and the part that is easy to
    get quietly wrong: applying the *training* plates' statistics here would
    reintroduce the offset the training-time normalisation removed, and
    nothing would fail — the numbers would just be shifted, and the
    predictions wrong in a way that looks like a mediocre model.

    Raises when the batch is too small to estimate from, rather than
    returning numbers that cannot mean anything.
    """
    if len(frame) < MIN_ROWS_FOR_BATCH_STATS:
        raise ValueError(
            f"Only {len(frame)} rows for dataset {dataset_id!r}; per-batch normalisation needs at least "
            f"{MIN_ROWS_FOR_BATCH_STATS} to estimate a median and MAD. Predict the whole plate at once "
            "rather than a subset, or use a model trained without per-batch normalisation."
        )
    stats = compute_batch_stats(frame, feature_columns, dataset_id=dataset_id)
    return apply_batch_stats(frame, feature_columns, stats), stats
