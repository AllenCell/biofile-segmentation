"""Univariate, unit-level and data-completeness batch metrics.

Effect sizes only, never p-values: with tens of thousands of cells every
difference is "significant", so a p-value says nothing about whether a batch
effect matters. The measured basis for each choice (laser-power set, design
doc ``batch.md`` section 0):

- **eps2** (Kruskal-Wallis ``H / (n - 1)``) is rank based and near-redundant
  with eta2 (Spearman 0.96), so it is the headline cell-level number.
- **rSMD** (range of batch medians in pooled MAD-sigma units) and **KS**
  against the pooled sample add interpretable units and shape.
- **log2 median ratio** is the multiplicative-gain signature of a laser or
  exposure change.
- **unit omega2** compares batch against the unit-to-unit (scene/well)
  variation inside each batch, which is what separates a plating-density
  difference from an imaging one when there is no bridge well.

Cell-level metrics run on a seeded per-batch sample (:func:`sample_per_batch`,
3000 cells per batch by default); unit medians and completeness use every row.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from bfs2.analytics.batch_qc.types import (
    BridgeStat,
    CompletenessStat,
    FeatureStat,
    GroupStat,
    MixingStat,
    SegmentationDrift,
    SeverityRubric,
    UnitOutlier,
    UnitStat,
)
from bfs2.classification.batch_normalization import MAD_TO_SIGMA, MIN_ROWS_FOR_BATCH_STATS
from bfs2.classification.multi_project import INTENSITY_MARKERS

# CellProfiler's Haralick texture names (cp_Contrast_3_00_64_C0_nuclei, ...)
# carry no "texture" token, so the shared intensity markers miss all thirteen.
TEXTURE_MARKERS = INTENSITY_MARKERS + (
    "angularsecondmoment",
    "contrast",
    "entropy",
    "infomeas",
    "inversedifferencemoment",
    "sumaverage",
    "variance",
)
DENSITY_MARKERS = ("closestdistance", "neighbor", "neighbour", "percenttouching")

# Identifiers, positions and annotations: never measurements. "label" also
# catches cp_NeighborLabelIDs; "angle"/"orientation" are pose, not shape.
_EXCLUDED_RE = re.compile(
    r"^(metadata_|class__|conf__)"
    r"|^(object_id|timepoint|track_id|parent_id|scene_key|scene_id|scene|position|label_id|confidence"
    r"|predicted_class|dataset_id)$"
    r"|^trk_.*_number$"
    r"|centroid|bbox|boundingbox|center_|location|number_object|_voxel_|orientation|angle|label",
    re.IGNORECASE,
)
_CHANNEL_RE = re.compile(r"_C(\d+)(?=_|$)")
_CHANNEL_SETTING_RE = re.compile(r"^Metadata_Ch(\d+)_(.+)$")


# ---------------------------------------------------------------------------- grouping


def feature_kind(column: str) -> str:
    """``excluded``, ``density``, ``intensity``, ``tracking`` or ``morphology``.

    Name based, so a heuristic: groups always list their columns so the split
    can be checked rather than trusted (same stance as
    :func:`bfs2.classification.multi_project.split_feature_groups`).
    """
    lowered = str(column).lower()
    if _EXCLUDED_RE.search(lowered):
        return "excluded"
    if any(m in lowered for m in DENSITY_MARKERS):
        return "density"
    if any(m in lowered for m in TEXTURE_MARKERS):
        return "intensity"
    if lowered.startswith("trk_"):
        return "tracking"
    return "morphology"


def feature_channel(column: str) -> str | None:
    """``"C0"`` for ``gpu_int_mean_C0_nuclei``; None when the name has no channel."""
    match = _CHANNEL_RE.search(str(column))
    return f"C{match.group(1)}" if match else None


def group_name(column: str) -> str | None:
    """Group key: ``intensity:C<n>`` (per channel), ``morphology``, ``density``, ``tracking``.

    None for an excluded (identifier/position) column. Intensity is split by
    channel because one channel's laser can change while another's does not.
    """
    kind = feature_kind(column)
    if kind == "excluded":
        return None
    if kind == "intensity":
        channel = feature_channel(column)
        return f"intensity:{channel}" if channel else "intensity"
    return kind


def group_kind(group: str) -> str:
    """``intensity`` for ``intensity:C0``."""
    return group.split(":", 1)[0]


def group_channel(group: str) -> str | None:
    """``C0`` for ``intensity:C0``; None for a group without a channel."""
    return group.split(":", 1)[1] if ":" in group else None


def feature_groups(columns: Iterable[str]) -> dict[str, list[str]]:
    """Columns by group, groups in first-seen order; excluded columns are dropped."""
    groups: dict[str, list[str]] = {}
    for column in columns:
        name = group_name(column)
        if name is not None:
            groups.setdefault(name, []).append(column)
    return groups


# ---------------------------------------------------------------------------- selection and sampling


def batch_labels(frame: pd.DataFrame, batch_column: str) -> np.ndarray:
    """Batch label per row as ``str``, or None where the batch is missing.

    ``astype(str)`` is not used: pandas 3 leaves NaN as a float there.
    """
    if batch_column not in frame.columns:
        raise KeyError(
            f"Batch column {batch_column!r} is not in the table. "
            f"Available Metadata_* columns: {sorted(c for c in frame.columns if str(c).startswith('Metadata_'))}"
        )
    values = frame[batch_column].to_numpy(dtype=object)
    missing = pd.isna(values)
    labels = np.array([str(v) for v in values], dtype=object)
    labels[missing] = None
    return labels


def ordered_batches(labels: np.ndarray) -> list[str]:
    """Distinct non-missing batch labels in order of first appearance."""
    return [b for b in pd.unique(labels) if b is not None]


def _require_batches(batches: Sequence[str], what: str) -> None:
    if len(batches) < 2:
        raise ValueError(
            f"{what} needs at least two batches, found {len(batches)} ({list(batches)}). "
            "Load more than one project or choose a batch column with two or more values."
        )


def select_qc_features(
    frame: pd.DataFrame,
    columns: Iterable[str] | None = None,
    *,
    min_non_null: float = 0.8,
) -> tuple[list[str], dict[str, str]]:
    """Numeric, mostly present, non-constant measurement columns.

    Returns ``(selected, dropped)`` where ``dropped`` maps each rejected column
    to the reason, so a UI can show what was left out instead of hiding it.
    """
    selected: list[str] = []
    dropped: dict[str, str] = {}
    for column in frame.columns if columns is None else columns:
        if column not in frame.columns:
            dropped[column] = "not in the table"
            continue
        if group_name(column) is None:
            dropped[column] = "identifier, position or metadata column"
            continue
        series = frame[column]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            dropped[column] = f"not numeric ({series.dtype})"
            continue
        values = series.to_numpy(dtype=float, na_value=np.nan)
        finite = np.isfinite(values)
        if not finite.any():
            dropped[column] = "no finite values"
            continue
        fraction = float(finite.mean())
        if fraction < min_non_null:
            dropped[column] = f"{fraction:.0%} finite values (< {min_non_null:.0%})"
            continue
        if np.ptp(values[finite]) == 0:
            dropped[column] = "constant"
            continue
        selected.append(column)
    return selected, dropped


def sample_per_batch(
    frame: pd.DataFrame,
    batch_column: str,
    max_per_batch: int = 3000,
    *,
    seed: int = 0,
) -> pd.DataFrame:
    """At most ``max_per_batch`` rows of each batch, without replacement.

    Each batch draws from its own generator seeded by ``(seed, crc32(batch))``,
    so a batch's sample does not change when another batch is added. Rows with
    a missing batch are dropped. Row order of the input is preserved.
    """
    if max_per_batch < 1:
        raise ValueError(f"max_per_batch must be >= 1, got {max_per_batch}.")
    labels = batch_labels(frame, batch_column)
    keep: list[np.ndarray] = []
    for batch in ordered_batches(labels):
        rows = np.flatnonzero(labels == batch)
        if rows.size > max_per_batch:
            rng = np.random.default_rng([seed, zlib.crc32(batch.encode("utf-8"))])
            rows = rng.choice(rows, max_per_batch, replace=False)
        keep.append(rows)
    positions = np.sort(np.concatenate(keep)) if keep else np.array([], dtype=int)
    return frame.iloc[positions]


def numeric_values(frame: pd.DataFrame, column: str) -> np.ndarray:
    """A column as float64, with anything non-numeric (text, NA) as NaN."""
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


# ---------------------------------------------------------------------------- univariate


def mad_sigma(values: np.ndarray) -> float:
    """Median absolute deviation scaled to a normal SD (``MAD_TO_SIGMA``)."""
    return float(MAD_TO_SIGMA * np.median(np.abs(values - np.median(values))))


def epsilon_squared(*samples: np.ndarray) -> float | None:
    """Kruskal-Wallis epsilon-squared ``H / (n - 1)``; None when undefined.

    Undefined for fewer than two non-empty samples or when every value is
    identical (H has no variance to rank).
    """
    groups = [np.asarray(s, dtype=float) for s in samples]
    groups = [g[np.isfinite(g)] for g in groups]
    groups = [g for g in groups if g.size]
    if len(groups) < 2:
        return None
    pooled = np.concatenate(groups)
    if pooled.size < 3 or np.ptp(pooled) == 0:
        return None
    h_stat = stats.kruskal(*groups).statistic
    return float(h_stat / (pooled.size - 1))


def _ks_against(sample_sorted: np.ndarray, pooled_sorted: np.ndarray) -> float:
    """Two-sample KS statistic of a sample against a pool that contains it.

    Every point of the sample is in the pool, so the supremum is attained at a
    pooled value and both empirical CDFs can be evaluated there exactly.
    """
    cdf_sample = np.searchsorted(sample_sorted, pooled_sorted, side="right") / sample_sorted.size
    cdf_pool = np.searchsorted(pooled_sorted, pooled_sorted, side="right") / pooled_sorted.size
    return float(np.max(np.abs(cdf_sample - cdf_pool)))


def _ratio(numerator: float, denominator: float) -> float | None:
    """``numerator / denominator``, or None when undefined or not finite.

    A subnormal median (seen on real CellProfiler columns) overflows a plain
    division to inf, which JSON cannot store and a table would show as a number.
    """
    if not denominator > 0:
        return None
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        value = float(np.float64(numerator) / np.float64(denominator))
    return value if np.isfinite(value) else None


def _feature_stat(
    column: str,
    per_batch: dict[str, np.ndarray],
    rubric: SeverityRubric,
) -> FeatureStat:
    batches = list(per_batch)
    arrays = [per_batch[b] for b in batches]
    pooled = np.concatenate(arrays)
    medians = np.array([np.median(a) for a in arrays])
    mads = np.array([mad_sigma(a) for a in arrays])
    flags: list[str] = []

    eps2 = epsilon_squared(*arrays)
    rsmd = _ratio(medians.max() - medians.min(), float(np.sqrt(np.mean(mads**2))))
    pooled_sorted = np.sort(pooled)
    ks_max = max(_ks_against(np.sort(a), pooled_sorted) for a in arrays)
    gain = _ratio(medians.max(), medians.min()) if (medians > 0).all() else None
    log2_ratio = float(np.log2(gain)) if gain is not None else None

    shift = _ratio(float(np.max(np.abs(medians - np.median(pooled)))), mad_sigma(pooled))
    if shift is not None and shift > rubric.processing_shift_mad:
        flags.append("extreme_shift")
    zero_scale = [b for b, m in zip(batches, mads, strict=True) if m == 0]
    flags.extend(f"zero_scale_in:{b}" for b in zero_scale)
    scale_ratio = _ratio(mads.max(), mads.min())

    multiplicative = False
    if len(batches) >= 3 and (pooled > 0).all() and np.ptp(medians) > 0 and np.ptp(mads) > 0:
        with np.errstate(all="ignore"):
            corr = float(np.corrcoef(medians, mads)[0, 1])
        multiplicative = bool(np.isfinite(corr) and corr > rubric.multiplicative_corr)

    return FeatureStat(
        feature=column,
        group=group_name(column) or "other",
        n=int(pooled.size),
        eps2=eps2,
        rsmd=rsmd,
        ks_max=ks_max,
        log2_median_ratio=log2_ratio,
        median_shift_mad=shift,
        scale_ratio=scale_ratio,
        multiplicative=multiplicative,
        batch_n={b: int(a.size) for b, a in zip(batches, arrays, strict=True)},
        batch_median={b: float(m) for b, m in zip(batches, medians, strict=True)},
        batch_mad={b: float(m) for b, m in zip(batches, mads, strict=True)},
        flags=tuple(flags),
    )


def univariate_stats(
    frame: pd.DataFrame,
    columns: Sequence[str],
    batch_column: str,
    *,
    max_cells_per_batch: int | None = 3000,
    seed: int = 0,
    min_cells: int = MIN_ROWS_FOR_BATCH_STATS,
    rubric: SeverityRubric | None = None,
) -> tuple[tuple[FeatureStat, ...], dict[str, str]]:
    """Cell-level eps2, rSMD, KS, log2 median ratio per feature.

    Runs on a seeded sample of at most ``max_cells_per_batch`` cells per batch
    (None uses every row). A feature with fewer than ``min_cells`` finite values
    in any batch is skipped, with the reason in the returned dict: a median or
    MAD from a handful of cells is noise.
    """
    rubric = rubric or SeverityRubric()
    sample = (
        frame if max_cells_per_batch is None else sample_per_batch(frame, batch_column, max_cells_per_batch, seed=seed)
    )
    labels = batch_labels(sample, batch_column)
    batches = ordered_batches(labels)
    _require_batches(batches, "univariate_stats")
    rows = {b: np.flatnonzero(labels == b) for b in batches}

    results: list[FeatureStat] = []
    skipped: dict[str, str] = {}
    for column in columns:
        if column not in sample.columns:
            skipped[column] = "not in the table"
            continue
        values = numeric_values(sample, column)
        per_batch: dict[str, np.ndarray] = {}
        for batch in batches:
            v = values[rows[batch]]
            per_batch[batch] = v[np.isfinite(v)]
        short = {b: a.size for b, a in per_batch.items() if a.size < min_cells}
        if short:
            skipped[column] = "too few finite values: " + ", ".join(f"{b}={n}" for b, n in short.items())
            continue
        if np.ptp(np.concatenate(list(per_batch.values()))) == 0:
            skipped[column] = "constant in the sample"
            continue
        results.append(_feature_stat(column, per_batch, rubric))
    return tuple(results), skipped


# ---------------------------------------------------------------------------- unit level


def unit_profiles(
    frame: pd.DataFrame,
    columns: Sequence[str],
    batch_column: str,
    unit_column: str,
) -> pd.DataFrame:
    """Median of each column per (batch, unit), indexed by ``[batch_column, unit_column]``.

    Units are always nested in batches, so ``S0`` of two projects stays two
    units. A ``__n_objects`` column carries the row count of each unit.
    Non-finite values are ignored, as in the cell-level metrics.
    """
    if unit_column not in frame.columns:
        raise KeyError(f"Unit column {unit_column!r} is not in the table; use 'scene_key' or a Metadata_Well column.")
    keys = pd.DataFrame(
        {batch_column: batch_labels(frame, batch_column), unit_column: batch_labels(frame, unit_column)},
        index=frame.index,
    )
    measured = pd.DataFrame({c: numeric_values(frame, c) for c in columns}, index=frame.index)
    data = pd.concat([keys, measured.where(np.isfinite(measured))], axis=1)
    data = data[keys[batch_column].notna().to_numpy() & keys[unit_column].notna().to_numpy()]
    grouped = data.groupby([batch_column, unit_column], sort=False)
    profiles = grouped[list(columns)].median()
    profiles["__n_objects"] = grouped.size()
    return profiles


def numeric_batch_covariates(
    frame: pd.DataFrame,
    batch_column: str,
    columns: Iterable[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Numeric per-batch settings (laser power, date order) usable as covariates.

    A column qualifies when it holds one numeric value per batch and at least
    two batches differ. Defaults to every ``Metadata_*`` column.
    """
    labels = batch_labels(frame, batch_column)
    batches = ordered_batches(labels)
    candidates = [c for c in frame.columns if str(c).startswith("Metadata_")] if columns is None else list(columns)
    found: dict[str, dict[str, float]] = {}
    for column in candidates:
        if column == batch_column or column not in frame.columns:
            continue
        values = numeric_values(frame, column)
        per_batch: dict[str, float] = {}
        for batch in batches:
            v = values[labels == batch]
            v = v[np.isfinite(v)]
            if v.size == 0 or np.ptp(v) != 0:
                break
            per_batch[batch] = float(v[0])
        else:
            if len(set(per_batch.values())) > 1:
                found[column] = per_batch
    return found


def channels_with_differing_settings(
    frame: pd.DataFrame,
    batch_column: str,
    *,
    rel_tolerance: float = 0.05,
) -> dict[str, tuple[str, ...]]:
    """Channels whose acquisition setting differs between batches.

    Reads ``Metadata_Ch<i>_<Setting>`` columns and maps channel ``i`` to the
    feature-name token ``C<i>``. Numeric settings within ``rel_tolerance`` of
    each other count as equal (40.6 % and 40.7 % laser power are one setting).
    This is how a varied 488 nm laser marks ``intensity:C0`` as
    acquisition-sensitive while a fixed 640 nm laser leaves ``C1`` alone.
    """
    labels = batch_labels(frame, batch_column)
    batches = ordered_batches(labels)
    differing: dict[str, list[str]] = {}
    for column in frame.columns:
        match = _CHANNEL_SETTING_RE.match(str(column))
        if not match:
            continue
        channel, setting = f"C{match.group(1)}", match.group(2)
        numeric = numeric_values(frame, column)
        raw = frame[column].to_numpy(dtype=object)
        if np.isfinite(numeric).any():
            medians = [np.nanmedian(numeric[labels == b]) for b in batches if np.isfinite(numeric[labels == b]).any()]
            # Values only on rows without a batch label leave no batch to compare.
            low, high = (min(medians), max(medians)) if medians else (0.0, 0.0)
            differs = (high - low) > rel_tolerance * max(abs(low), abs(high)) if high != low else False
        else:
            texts = {str(v) for v in raw[~pd.isna(raw)]}
            differs = len(texts) > 1
        if differs:
            differing.setdefault(channel, []).append(setting)
    return {channel: tuple(settings) for channel, settings in differing.items()}


def unit_stats(
    frame: pd.DataFrame,
    columns: Sequence[str],
    batch_column: str,
    unit_column: str,
    *,
    covariates: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[UnitStat, ...]:
    """omega2 of batch on unit medians, and Spearman rho with numeric covariates.

    ``omega2 = (SSB - (k - 1) MSW) / (SST + MSW)`` over unit (scene/well)
    medians, clipped at 0: how much of the unit-to-unit variance batch explains
    beyond what the within-batch unit-to-unit variance would produce by itself.
    ``covariates`` maps a name to ``{batch: value}`` (see
    :func:`numeric_batch_covariates`).
    """
    profiles = unit_profiles(frame, columns, batch_column, unit_column)
    unit_batches = profiles.index.get_level_values(0).to_numpy(dtype=object)
    batches = ordered_batches(unit_batches)
    _require_batches(batches, "unit_stats")
    medians = profiles[list(columns)]

    counts = medians.notna().groupby(unit_batches, sort=False).sum()
    means = medians.groupby(unit_batches, sort=False).mean()
    grand = medians.mean()
    ssb = (counts * (means - grand) ** 2).sum()
    sst = ((medians - grand) ** 2).sum()
    n_units = counts.sum()
    k = (counts > 0).sum()

    results: list[UnitStat] = []
    for column in columns:
        n, groups = int(n_units[column]), int(k[column])
        omega2: float | None = None
        if groups >= 2 and n > groups:
            total = float(sst[column])
            between = float(ssb[column])
            msw = (total - between) / (n - groups)
            omega2 = max(0.0, (between - (groups - 1) * msw) / (total + msw)) if total > 0 else 0.0
        rho: dict[str, float | None] = {}
        for name, mapping in (covariates or {}).items():
            cov = np.array([mapping.get(b, np.nan) for b in unit_batches], dtype=float)
            y = medians[column].to_numpy(dtype=float)
            ok = np.isfinite(cov) & np.isfinite(y)
            if ok.sum() < 3 or np.ptp(cov[ok]) == 0 or np.ptp(y[ok]) == 0:
                rho[name] = None
            else:
                rho[name] = float(stats.spearmanr(cov[ok], y[ok]).statistic)
        results.append(
            UnitStat(
                feature=column,
                group=group_name(column) or "other",
                n_units=n,
                omega2=omega2,
                units_per_batch={b: int(counts.at[b, column]) for b in batches if b in counts.index},
                covariate_rho=rho,
            )
        )
    return tuple(results)


# ---------------------------------------------------------------------------- completeness and segmentation


def completeness(
    frame: pd.DataFrame,
    columns: Iterable[str],
    batch_column: str,
    *,
    rubric: SeverityRubric | None = None,
) -> tuple[CompletenessStat, ...]:
    """Missing, zero and constant values per batch, on every row.

    Flags (``<kind>:<batch>``): ``missing_in`` (no finite value in that batch
    while another batch has some), ``all_zero_in``, ``constant_in``,
    ``high_nan_in`` (NaN rate above ``rubric.nan_rate``), and ``zero_inflated``
    (zero rates differ across batches by more than
    ``rubric.zero_inflation_delta``). The first three are pipeline defects --
    a column missing from one project's schema, a compartment that failed --
    and must never be "corrected" as a batch effect.
    """
    rubric = rubric or SeverityRubric()
    labels = batch_labels(frame, batch_column)
    batches = ordered_batches(labels)
    rows = {b: np.flatnonzero(labels == b) for b in batches}
    results: list[CompletenessStat] = []
    for column in columns:
        if column not in frame.columns:
            continue
        values = numeric_values(frame, column)
        nan_rate: dict[str, float] = {}
        zero_rate: dict[str, float] = {}
        constants: dict[str, float] = {}
        present: list[str] = []
        for batch in batches:
            v = values[rows[batch]]
            finite = v[np.isfinite(v)]
            nan_rate[batch] = 1.0 - finite.size / v.size if v.size else 1.0
            zero_rate[batch] = float(np.mean(finite == 0)) if finite.size else 0.0
            if finite.size:
                present.append(batch)
                if finite.size > 1 and np.ptp(finite) == 0:
                    constants[batch] = float(finite[0])
        flags: list[str] = []
        if present:
            flags.extend(f"missing_in:{b}" for b in batches if b not in present)
        globally_constant = len(constants) == len(present) and len(set(constants.values())) <= 1
        constant_in: tuple[str, ...] = ()
        if not globally_constant:
            flags.extend(f"all_zero_in:{b}" for b, c in constants.items() if c == 0)
            constant_in = tuple(b for b, c in constants.items() if c != 0)
            flags.extend(f"constant_in:{b}" for b in constant_in)
        flags.extend(f"high_nan_in:{b}" for b in present if rubric.nan_rate < nan_rate[b] < 1.0)
        rates = [zero_rate[b] for b in present]
        if len(rates) >= 2 and max(rates) - min(rates) > rubric.zero_inflation_delta:
            flags.append("zero_inflated")
        results.append(
            CompletenessStat(
                feature=column, nan_rate=nan_rate, zero_rate=zero_rate, constant_in=constant_in, flags=tuple(flags)
            )
        )
    return tuple(results)


def processing_suspects(
    completeness_stats: Iterable[CompletenessStat],
    feature_stats: Iterable[FeatureStat] = (),
) -> dict[str, tuple[str, ...]]:
    """Features whose batch difference looks like a pipeline defect, with the flags why.

    A column missing, all-zero or constant in some batch, a batch with zero
    spread, or a median shift beyond ``rubric.processing_shift_mad`` pooled
    MADs: re-extract or exclude these, never normalise them.
    """
    suspects: dict[str, list[str]] = {}
    for stat in completeness_stats:
        hits = [f for f in stat.flags if f.split(":", 1)[0] in ("missing_in", "all_zero_in", "constant_in")]
        if hits:
            suspects.setdefault(stat.feature, []).extend(hits)
    for feature_stat in feature_stats:
        hits = [f for f in feature_stat.flags if f == "extreme_shift" or f.startswith("zero_scale_in:")]
        if hits:
            suspects.setdefault(feature_stat.feature, []).extend(hits)
    return {feature: tuple(flags) for feature, flags in suspects.items()}


def segmentation_drift(
    frame: pd.DataFrame,
    batch_column: str,
    unit_column: str,
    *,
    volume_column: str | None = None,
    rubric: SeverityRubric | None = None,
) -> SegmentationDrift:
    """Objects per unit by batch, unit-count outliers, and object volume by batch.

    A count difference alone does not mean segmentation drifted -- plating
    density differs between wells. Judge it on bridge units (same well, two
    batches) before acting on it. Outliers use a pooled robust z of the unit
    counts (``|z| > rubric.unit_count_z``).
    """
    rubric = rubric or SeverityRubric()
    labels = batch_labels(frame, batch_column)
    units = batch_labels(frame, unit_column)
    ok = np.array([b is not None and u is not None for b, u in zip(labels, units, strict=True)], dtype=bool)
    counts = (
        pd.Series(1, index=pd.MultiIndex.from_arrays([labels[ok], units[ok]])).groupby(level=[0, 1], sort=False).size()
    )
    batches = ordered_batches(labels)
    per_batch = {b: counts.xs(b, level=0).to_numpy() for b in batches if b in counts.index.get_level_values(0)}

    count_eps2 = epsilon_squared(*per_batch.values()) if len(per_batch) >= 2 else None
    outliers: list[UnitOutlier] = []
    all_counts = counts.to_numpy(dtype=float)
    scale = mad_sigma(all_counts) if all_counts.size else 0.0
    if scale > 0:
        centre = float(np.median(all_counts))
        for (batch, unit), n in counts.items():
            z = (float(n) - centre) / scale
            if abs(z) > rubric.unit_count_z:
                outliers.append(UnitOutlier(batch=str(batch), unit=str(unit), n_objects=int(n), robust_z=float(z)))

    median_volume: dict[str, float | None] = {}
    missing_volume: dict[str, float] = {}
    if volume_column is not None and volume_column in frame.columns:
        volumes = numeric_values(frame, volume_column)
        for batch in batches:
            v = volumes[labels == batch]
            finite = v[np.isfinite(v)]
            median_volume[batch] = float(np.median(finite)) if finite.size else None
            missing_volume[batch] = 1.0 - finite.size / v.size if v.size else 1.0

    return SegmentationDrift(
        unit_column=unit_column,
        batch_units={b: int(c.size) for b, c in per_batch.items()},
        batch_median_count={b: float(np.median(c)) for b, c in per_batch.items()},
        count_eps2=count_eps2,
        outliers=tuple(outliers),
        volume_column=volume_column if volume_column in frame.columns else None,
        batch_median_volume=median_volume,
        batch_volume_missing_rate=missing_volume,
    )


# ---------------------------------------------------------------------------- groups


def _median_or_none(values: Iterable[float | None]) -> float | None:
    finite = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(finite)) if finite else None


def summarize_groups(
    feature_stats: Iterable[FeatureStat],
    unit_stats: Iterable[UnitStat] = (),
    *,
    bridge_stats: Iterable[BridgeStat] = (),
    mixing: Iterable[MixingStat] = (),
    sensitive_channels: Iterable[str] = (),
) -> tuple[GroupStat, ...]:
    """Per-group medians of the feature metrics, plus bridge and mixing numbers.

    The bridge residual of a group is the median, over bridge pairs, of each
    pair's median eps2; the per-pair values stay in ``GroupStat.bridges``.
    Groups come back ungraded (``grade="n/a"``); grade them with
    :func:`bfs2.analytics.batch_qc.severity.assess_groups`.
    """
    by_group: dict[str, list[FeatureStat]] = {}
    for stat in feature_stats:
        by_group.setdefault(stat.group, []).append(stat)
    omega_by_group: dict[str, list[float | None]] = {}
    for unit in unit_stats:
        omega_by_group.setdefault(unit.group, []).append(unit.omega2)
    bridges_by_group: dict[str, list[BridgeStat]] = {}
    for bridge in bridge_stats:
        bridges_by_group.setdefault(bridge.group, []).append(bridge)
    mixing_by_group: dict[tuple[str, str], float | None] = {(m.group, m.metric): m.value for m in mixing}
    sensitive = set(sensitive_channels)

    groups: list[GroupStat] = []
    for name, members in by_group.items():
        bridges = tuple(bridges_by_group.get(name, ()))
        log2 = [abs(s.log2_median_ratio) if s.log2_median_ratio is not None else None for s in members]
        groups.append(
            GroupStat(
                group=name,
                kind=group_kind(name),
                channel=group_channel(name),
                n_features=len(members),
                features=tuple(s.feature for s in members),
                eps2_median=_median_or_none(s.eps2 for s in members),
                rsmd_median=_median_or_none(s.rsmd for s in members),
                ks_median=_median_or_none(s.ks_max for s in members),
                abs_log2_ratio_median=_median_or_none(log2),
                unit_omega2_median=_median_or_none(omega_by_group.get(name, ())),
                bridge_residual=_median_or_none(b.eps2_median for b in bridges),
                bridges=bridges,
                classifier_skill=mixing_by_group.get((name, "classifier_skill")),
                ilisi=mixing_by_group.get((name, "ilisi")),
                acquisition_sensitive=group_channel(name) in sensitive,
            )
        )
    return tuple(groups)


__all__ = [
    "DENSITY_MARKERS",
    "TEXTURE_MARKERS",
    "batch_labels",
    "channels_with_differing_settings",
    "completeness",
    "epsilon_squared",
    "feature_channel",
    "feature_groups",
    "feature_kind",
    "group_channel",
    "group_kind",
    "group_name",
    "mad_sigma",
    "numeric_values",
    "numeric_batch_covariates",
    "ordered_batches",
    "processing_suspects",
    "sample_per_batch",
    "segmentation_drift",
    "select_qc_features",
    "summarize_groups",
    "unit_profiles",
    "unit_stats",
    "univariate_stats",
]
