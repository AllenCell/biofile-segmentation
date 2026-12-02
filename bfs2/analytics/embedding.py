"""Embedding compute core for the Data Viewer: feature matrix preparation and PCA / UMAP / PaCMAP / t-SNE.

Pure numpy / pandas / scikit-learn, no Dash and no DuckDB. Rows arrive as a DataFrame (one row per
object, track or site, as the store query produced them); :func:`compute_embedding` turns them into
2-D coordinates plus the report the panel's Features, Variance and Loadings tabs show.

The defaults come from measurements on real BFS tables:

- **Missing values are structured.** On the 25-scene plate every nuclei-compartment column is
  missing for the same 15.8% of objects, so a per-column rule alone drops every nuclei feature.
  ``auto`` keeps columns with at most ``max_nan_frac`` missing, then drops the incomplete rows when
  that loses at most :data:`AUTO_MAX_ROW_LOSS` of them and median-imputes otherwise; the report
  counts the lost rows per compartment block.
- **Robust z clipped to +/-5.** (x - median) / (1.4826 * MAD). Clipping at +/-10 still let 27
  heavy-tailed columns dominate the first components.
- **|r| > 0.9 pruning** on at most :data:`CORR_SAMPLE_ROWS` rows (0.1 s at 80k objects).
- **Category balancing.** Each column is weighted by 1/sqrt(columns in its category), so the 84+
  Zernike moments count like one category; unweighted, PC1 and PC2 were entirely Zernike.
- **Nonlinear methods get PCA to 50 dimensions first.** UMAP's ``random_state`` is set only when
  ``deterministic``, because seeding makes its layout single-threaded (about 9x slower).
- **The first UMAP or PaCMAP in a process pays a numba compile** (20-28 s for UMAP). It runs as an
  explicit warm-up on synthetic data, reported as its own stage, so the layout timing is honest.

``EmbeddingConfig`` mirrors the field names of ``bfs2.types.requests.EmbeddingRequest`` (defined by
the typed-contracts package); :func:`as_config` accepts either, so callers can pass the request as
soon as it exists.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd

from bfs2.types.requests import as_literal
from bfs2.utils.feature_families import select_feature_families

logger = logging.getLogger(__name__)

EmbeddingMethod = Literal["pca", "umap", "pacmap", "tsne"]
EMBEDDING_METHODS: tuple[EmbeddingMethod, ...] = get_args(EmbeddingMethod)
EmbeddingUnit = Literal["object", "track", "site"]
EMBEDDING_UNITS: tuple[EmbeddingUnit, ...] = get_args(EmbeddingUnit)
EmbeddingNanPolicy = Literal["auto", "drop_rows", "drop_columns", "impute_median"]
EMBEDDING_NAN_POLICIES: tuple[EmbeddingNanPolicy, ...] = get_args(EmbeddingNanPolicy)
EmbeddingScaling = Literal["robust_z", "zscore", "none"]
EMBEDDING_SCALINGS: tuple[EmbeddingScaling, ...] = get_args(EmbeddingScaling)

#: Points embedded per method: (default cap, hard maximum or None). Measured on a 64-core box:
#: PCA < 2 s at 323k; UMAP 3.2 s at 80k warm; PaCMAP 60 s at 117k; t-SNE 34 s at 30k. Expect
#: 4-8x longer on a laptop.
EMBEDDING_OBJECT_CAPS: dict[str, tuple[int, int | None]] = {
    "pca": (1_000_000, None),
    "umap": (100_000, 500_000),
    "pacmap": (50_000, 200_000),
    "tsne": (20_000, 50_000),
}

#: Bump whenever the preparation or the cached layout changes, so old cache entries stop matching.
EMBEDDING_CACHE_VERSION = 1

MAD_TO_SIGMA = 1.4826
#: ``auto`` drops incomplete rows when that loses at most this fraction, and imputes otherwise.
AUTO_MAX_ROW_LOSS = 0.25
#: Rows the correlation matrix is estimated from.
CORR_SAMPLE_ROWS = 20_000
#: Every stratum keeps at least min(its size, this) rows when the table is sampled.
STRATUM_FLOOR = 200
#: Fewest points an embedding is computed for.
MIN_POINTS = 4
#: Columns whose robust statistics are computed at once, and the threads computing chunks.
_STAT_CHUNK = 32
_STAT_THREADS = 8

#: Above pynndescent's 4,096-row brute-force cutoff, so the warm-up compiles NN-descent too.
WARMUP_SHAPE = (4_500, 10)
WARMUP_EPOCHS = 20

STAGE_LOADING = "loading features"
STAGE_PCA = "PCA"
STAGE_LAYOUT = "layout"
STAGE_WRITING = "writing cache"

METHOD_LABELS = {"pca": "PCA", "umap": "UMAP", "pacmap": "PaCMAP", "tsne": "t-SNE"}
# method -> (import name, distribution, pip extra or None for a core dependency)
_METHOD_PACKAGES: dict[str, tuple[str, str, str | None]] = {
    "pca": ("sklearn", "scikit-learn", None),
    "tsne": ("sklearn", "scikit-learn", None),
    "umap": ("umap", "umap-learn", "analytics"),
    "pacmap": ("pacmap", "pacmap", "pacmap"),
}
# Methods whose kernels numba compiles on the first call in a process.
_NUMBA_METHODS = frozenset({"umap", "pacmap"})

# Columns that identify a row rather than measure it, and the columns carried into coords.parquet.
_ID_COLUMNS = frozenset(
    {
        "object_id",
        "timepoint",
        "track_id",
        "parent_id",
        "scene_key",
        "scene_id",
        "label_id",
        "dataset_id",
        "sample_rank",
        "confidence",
        "predicted_class",
    }
)
_ID_PREFIXES = ("Metadata_", "conf__", "class__", "prob_")
_ID_PATTERN = re.compile(r"ObjectNumber|^cp_Number_Object|NeighborLabelIDs")
#: Columns carried into coords.parquet; their hash also orders the sample, so it ignores row order.
KEY_COLUMNS = ("dataset_id", "scene_key", "scene_id", "timepoint", "object_id", "track_id")

# ``gpu_<measure>_C<n>_<compartment>[_<chain>]`` and ``cp_<Measure>_C<n>[xC<m>]_<compartment>``
# (the grammar ``bfs2/features`` writes; ``.+?`` takes the FIRST channel token).
_CHANNEL_GRAMMAR = re.compile(
    r"^(?P<source>gpu|cp)_(?P<measure>.+?)_(?P<ch>C\d+)(?:xC\d+)?"
    r"(?:_(?P<comp>[A-Za-z][A-Za-z0-9]*)(?:_(?P<chain>.+))?)?$"
)
_DUAL_RATIO = re.compile(r"^(?P<comp>[A-Za-z]+)_(?P<ch>C\d+)_C\d+_(?:ratio|normdiff|log2ratio)$")
_UNIT_TAG = re.compile(r"_(?:voxels?|um[23]?|unitless)$")
_POSITION = re.compile(r"centroid|bbox|location_|center_[xyz]|boundingbox(?:minimum|maximum)", re.IGNORECASE)
# Haralick texture is ``<Measure>_<scale>_<angle>[_<levels>]``: ``Correlation_3_00_64`` is texture,
# ``Correlation_Pearson`` is colocalization.
_TEXTURE = re.compile(
    r"^(?:Texture_.+|(?:AngularSecondMoment|Contrast|Correlation|Variance|InverseDifferenceMoment|SumAverage"
    r"|SumVariance|SumEntropy|Entropy|DifferenceVariance|DifferenceEntropy|InfoMeas[12])_\d+_\d+(?:_\d+)?)$"
)
_SIZE = re.compile(
    r"^(?:AreaShape_)?(?:Area|Volume|ConvexArea|ConvexVolume|FilledArea|FilledVolume|SurfaceArea"
    r"|BoundingBox(?:Area|Volume)|EquivalentDiameter|MajorAxisLength|MinorAxisLength|Perimeter(?:Crofton)?"
    r"|(?:Min|Max)FeretDiameter(?:_[XYZ]{2})?|(?:Maximum|Median|Mean)Radius)$"
)
_SHAPE = re.compile(
    r"^(?:AreaShape_)?(?:Extent|Solidity|EulerNumber|Sphericity|Eccentricity|FormFactor|Compactness|Orientation"
    r"|(?:Central|Normalized|Spatial)Moment_.+|HuMoment_.+|InertiaTensor.*)$"
)
_NEIGHBORS = re.compile(
    r"^(?:Neighbors_.+|NumberOfNeighbors|PercentTouching|FirstClosestDistance|SecondClosestDistance"
    r"|AngleBetweenNeighbors)$"
)

FEATURE_CATEGORIES = (
    "Intensity",
    "Texture",
    "Zernike",
    "Size",
    "Shape",
    "Neighbors",
    "Granularity",
    "Radial",
    "Colocalization",
    "Embedding",
    "Motility",
    "Position",
    "Other",
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddingConfig:
    """What to embed and how. Field names and defaults match ``EmbeddingRequest`` one to one.

    ``filter_spec`` is the viewer's ``FilterSpec``; it is only part of the result (and of the cache
    key) when ``filtered_only`` is set, because otherwise filters only grey points out.
    """

    method: EmbeddingMethod = "pca"
    unit: EmbeddingUnit = "object"
    scene: str | None = None
    feature_families: tuple[str, ...] = ("all",)
    categories: tuple[str, ...] = ()
    channels: tuple[str, ...] = ()
    compartments: tuple[str, ...] = ()
    exclude_position: bool = True
    nan_policy: EmbeddingNanPolicy = "auto"
    max_nan_frac: float = 0.2
    corr_threshold: float = 0.9
    scaling: EmbeddingScaling = "robust_z"
    clip: float = 5.0
    balance_categories: bool = True
    batch_column: str | None = None
    max_objects: int | None = None
    stratify_by: tuple[str, ...] = ("scene_key",)
    filtered_only: bool = False
    filter_spec: Any = None
    n_neighbors: int = 15
    min_dist: float = 0.1
    perplexity: float = 30.0
    pca_components: int = 50
    deterministic: bool = False
    seed: int = 0

    def __post_init__(self) -> None:
        def put(name: str, value: Any) -> None:
            object.__setattr__(self, name, value)

        put("method", as_literal(self.method, EMBEDDING_METHODS, field="method"))
        put("unit", as_literal(self.unit, EMBEDDING_UNITS, field="unit"))
        put("nan_policy", as_literal(self.nan_policy, EMBEDDING_NAN_POLICIES, field="nan_policy"))
        put("scaling", as_literal(self.scaling, EMBEDDING_SCALINGS, field="scaling"))
        for name in ("feature_families", "categories", "channels", "compartments", "stratify_by"):
            value = getattr(self, name)
            put(name, (value,) if isinstance(value, str) else tuple(value or ()))
        put("scene", self.scene or None)
        put("batch_column", self.batch_column or None)
        if not 0.0 <= self.max_nan_frac <= 1.0:
            raise ValueError(f"max_nan_frac={self.max_nan_frac} is a fraction of rows; use a value from 0 to 1.")
        if not 0.0 < self.corr_threshold <= 1.0:
            raise ValueError(
                f"corr_threshold={self.corr_threshold} is an |r| cut-off; use a value above 0 and at most 1 "
                f"(1.0 turns correlation pruning off)."
            )
        if self.clip <= 0:
            raise ValueError(f"clip={self.clip} must be positive (scaled values are clipped to +/- clip).")
        if self.n_neighbors < 2 or self.pca_components < 2:
            raise ValueError(
                f"n_neighbors={self.n_neighbors} and pca_components={self.pca_components} must both be at least 2."
            )
        if self.max_objects is not None:
            hard_max = EMBEDDING_OBJECT_CAPS[self.method][1]
            if self.max_objects < 1:
                raise ValueError(
                    f"max_objects={self.max_objects:,} must be at least 1 (or None for the {self.method} default)."
                )
            if hard_max is not None and self.max_objects > hard_max:
                raise ValueError(
                    f"max_objects={self.max_objects:,} is above the {self.method} limit of {hard_max:,} objects. "
                    f"Lower max_objects, or use PCA, which has no limit."
                )
        if self.filtered_only and self.filter_spec is None:
            raise ValueError(
                "filtered_only=True embeds only the objects the viewer's filters keep, but no filter_spec was "
                "given. Pass the viewer's FilterSpec, or set filtered_only=False."
            )


def as_config(obj: Any) -> EmbeddingConfig:
    """``obj`` as an :class:`EmbeddingConfig`: itself, or the fields of an ``EmbeddingRequest`` (or any
    object or mapping carrying them; missing ones keep their defaults)."""
    if isinstance(obj, EmbeddingConfig):
        return obj
    names = [f.name for f in fields(EmbeddingConfig)]
    if isinstance(obj, Mapping):
        return EmbeddingConfig(**{n: obj[n] for n in names if n in obj})
    return EmbeddingConfig(**{n: getattr(obj, n) for n in names if hasattr(obj, n)})


def object_cap(config: EmbeddingConfig) -> int:
    """Points to embed: ``max_objects`` or the method's default cap."""
    return config.max_objects or EMBEDDING_OBJECT_CAPS[config.method][0]


# ---------------------------------------------------------------------------
# Column taxonomy (local until bfs2.analytics.feature_semantics lands)
# ---------------------------------------------------------------------------


def _parse(column: str) -> tuple[str | None, str, str | None, str | None]:
    """(source, core measure without unit tag, channel, compartment) of a feature column name."""
    match = _CHANNEL_GRAMMAR.match(column)
    if match:
        core = match.group("measure")
        stripped = _UNIT_TAG.sub("", core)
        return match.group("source"), stripped or core, match.group("ch"), match.group("comp")
    ratio = _DUAL_RATIO.match(column)
    if ratio:
        return None, "ratio", ratio.group("ch"), ratio.group("comp")
    return None, column, None, None


def is_position_feature(column: str) -> bool:
    """Where an object sits (centroid, bounding-box corners, CellProfiler Location/Center), not what it is."""
    return bool(_POSITION.search(column))


def feature_category(column: str) -> str:
    """The balancing category of a feature column (one of :data:`FEATURE_CATEGORIES`)."""
    if column.startswith("emb_"):
        return "Embedding"
    if column.startswith("trk_"):
        return "Motility"
    if is_position_feature(column):
        return "Position"
    source, core, _, _ = _parse(column)
    if source == "gpu":
        if core.startswith("int_") or core in ("min", "max"):
            return "Intensity"
        if core.startswith(("volume", "area", "voxels")):
            return "Size"
        return "Other"
    if core == "ratio":
        return "Intensity"
    if source != "cp":
        return "Other"
    if _TEXTURE.match(core):
        return "Texture"
    if core.startswith("Granularity_"):
        return "Granularity"
    if core.startswith("RadialDistribution_"):
        return "Radial"
    if core.startswith("Correlation_"):
        return "Colocalization"
    if core.startswith("Intensity_"):
        return "Intensity"
    if core.startswith(("Zernike_", "AreaShape_Zernike_")):
        return "Zernike"
    if _NEIGHBORS.match(core):
        return "Neighbors"
    if _SIZE.match(core):
        return "Size"
    if _SHAPE.match(core):
        return "Shape"
    return "Other"


def feature_channel(column: str) -> str | None:
    """``C0``, ``C1``, ... for a channel-bearing feature column, else None."""
    return _parse(column)[2]


def feature_compartment(column: str) -> str | None:
    """``nuclei`` / ``cell`` / ``cytoplasm`` (whatever follows the channel token), else None."""
    return _parse(column)[3]


def _is_identifier(column: str) -> bool:
    if column in _ID_COLUMNS or column.startswith(_ID_PREFIXES) or _ID_PATTERN.search(column):
        return True
    return column.startswith("trk_") and column.endswith("_number")


def numeric_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Numeric, non-boolean columns of ``frame`` in table order (the embedding candidates)."""
    return [
        str(c)
        for c in frame.columns
        if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])
    ]


def select_embedding_columns(columns: Sequence[str], config: EmbeddingConfig) -> tuple[list[str], dict[str, list[str]]]:
    """Candidate feature columns for ``config`` and the columns left out, by reason.

    Reasons: ``identifier`` (keys, labels, classifier outputs, Metadata_*), ``tracking`` (``trk_*``
    motility stats, kept only for the ``track`` unit), ``family`` (outside ``feature_families``),
    ``position``, ``category``, ``channel``, ``compartment``. Raises ``ValueError`` when a named
    feature family matches nothing (see :func:`select_feature_families`).
    """
    dropped: dict[str, list[str]] = {}
    in_family = set(select_feature_families(list(columns), list(config.feature_families)))
    wanted_categories = {c.lower() for c in config.categories}
    wanted_channels = set(config.channels)
    wanted_compartments = {c.lower() for c in config.compartments}
    kept: list[str] = []
    for column in columns:
        if _is_identifier(column):
            reason = "identifier"
        elif column.startswith("trk_") and config.unit != "track":
            reason = "tracking"
        elif column not in in_family:
            reason = "family"
        elif config.exclude_position and is_position_feature(column):
            reason = "position"
        elif wanted_categories and feature_category(column).lower() not in wanted_categories:
            reason = "category"
        elif wanted_channels and feature_channel(column) not in wanted_channels:
            reason = "channel"
        elif wanted_compartments and (feature_compartment(column) or "").lower() not in wanted_compartments:
            reason = "compartment"
        else:
            kept.append(column)
            continue
        dropped.setdefault(reason, []).append(column)
    return kept, dropped


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def stratified_quota(counts: Mapping[Hashable, int], cap: int, floor: int = STRATUM_FLOOR) -> dict[Hashable, int]:
    """Rows to keep per stratum so the total is ``cap``: each keeps min(size, floor), the rest is shared
    in proportion to what is left of each stratum (largest remainder). Under the cap, everything."""
    sizes = {k: max(int(v), 0) for k, v in counts.items()}
    if sum(sizes.values()) <= cap:
        return dict(sizes)
    floors = {k: min(n, floor) for k, n in sizes.items()}
    if sum(floors.values()) >= cap:
        # Even the floors do not fit: an equal share each, small strata kept whole (water-filling).
        return _water_fill(floors, cap)
    extra = _largest_remainder({k: sizes[k] - floors[k] for k in sizes}, cap - sum(floors.values()))
    return {k: floors[k] + extra[k] for k in sizes}


def _water_fill(sizes: Mapping[Hashable, int], total: int) -> dict[Hashable, int]:
    """min(size, level) per stratum, with the level raised until the shares sum to ``total``."""
    out = dict.fromkeys(sizes, 0)
    remaining, open_keys = total, sorted(sizes, key=lambda k: sizes[k])
    while open_keys and remaining > 0:
        level = remaining // len(open_keys)
        smallest = open_keys[0]
        if sizes[smallest] <= level:
            out[smallest] = sizes[smallest]
            remaining -= sizes[smallest]
            open_keys.pop(0)
            continue
        for i, key in enumerate(open_keys):
            out[key] = level + (1 if i < remaining - level * len(open_keys) else 0)
        break
    return out


def _largest_remainder(weights: Mapping[Hashable, int], total: int) -> dict[Hashable, int]:
    """Split ``total`` over ``weights`` proportionally, never above a weight, summing to ``total``."""
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        return dict.fromkeys(weights, 0)
    exact = {k: total * w / weight_sum for k, w in weights.items()}
    out = {k: min(int(v), weights[k]) for k, v in exact.items()}
    short = total - sum(out.values())
    for k in sorted(weights, key=lambda k: exact[k] - out[k], reverse=True):
        if short <= 0:
            break
        if out[k] < weights[k]:
            out[k] += 1
            short -= 1
    return out


def sample_ranks(frame: pd.DataFrame, seed: int) -> np.ndarray:
    """A seeded order of the rows (0 = first to keep), taken from a hash of the row's key columns so it
    does not depend on row order; nested by construction (a smaller sample is a prefix of a larger one)."""
    keys = [c for c in KEY_COLUMNS if c in frame.columns]
    if keys:
        hashed = pd.util.hash_pandas_object(frame[keys].assign(__seed=seed), index=False).to_numpy()
    else:
        hashed = np.random.default_rng(seed).permutation(len(frame))
    ranks = np.empty(len(frame), dtype=np.int64)
    ranks[np.argsort(hashed, kind="stable")] = np.arange(len(frame), dtype=np.int64)
    return ranks


def stratified_sample(
    frame: pd.DataFrame, cap: int, strata: Sequence[str], ranks: np.ndarray, floor: int = STRATUM_FLOOR
) -> np.ndarray:
    """Positions (ascending) of at most ``cap`` rows, kept per stratum by :func:`stratified_quota` and
    picked by ``ranks`` within each stratum. Strata columns missing from ``frame`` are ignored."""
    n = len(frame)
    if n <= cap:
        return np.arange(n)
    present = [c for c in strata if c in frame.columns]
    if not present:
        return np.sort(np.argsort(ranks, kind="stable")[:cap])
    # Sorted, missing last (the store's SQL sample orders its strata so too): the quota gives
    # a tied extra row to the first stratum, which must not depend on the order of the rows.
    groups = frame.groupby(present, sort=True, dropna=False).indices
    quota = stratified_quota({k: len(v) for k, v in groups.items()}, cap, floor)
    chosen = [pos[np.argsort(ranks[pos], kind="stable")[: quota[k]]] for k, pos in groups.items()]
    return np.sort(np.concatenate(chosen))


# ---------------------------------------------------------------------------
# Matrix preparation
# ---------------------------------------------------------------------------


@dataclass
class FeatureReport:
    """What preparation kept and dropped, for the panel's Features tab and the cache's meta.json."""

    n_candidates: int
    kept: list[str]
    category_counts: dict[str, int]
    dropped: dict[str, list[str]]
    correlated_with: dict[str, str]
    rows_total: int
    rows_kept: int
    rows_dropped: int
    rows_imputed: int
    nan_action: str
    rows_missing_by_block: dict[str, int]
    batch: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass
class PreparedMatrix:
    """``X`` (float32, rows x features) scaled, clipped and weighted; ``rows`` are the positions of its
    rows in the input frame."""

    X: np.ndarray
    features: list[str]
    categories: list[str]
    weights: np.ndarray
    rows: np.ndarray
    report: FeatureReport


def _block_of(column: str) -> str:
    return feature_compartment(column) or feature_category(column)


def prepare_matrix(
    frame: pd.DataFrame,
    features: Sequence[str],
    config: EmbeddingConfig,
    *,
    dropped: Mapping[str, Sequence[str]] | None = None,
) -> PreparedMatrix:
    """Missing values, constant columns, scaling, clipping, |r| pruning and category balancing.

    ``dropped`` carries the reasons from :func:`select_embedding_columns` into the report. Raises
    ``ValueError`` with the reason when no column or too few rows survive.
    """
    report_dropped: dict[str, list[str]] = {k: list(v) for k, v in (dropped or {}).items()}
    names = list(features)
    n_total = len(frame)
    if not names:
        raise ValueError(
            "No feature columns to embed: every numeric column is an identifier, a position or outside the "
            f"selected families/categories/channels/compartments ({_summarize(report_dropped)})."
        )
    values = frame[names].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
    values[~np.isfinite(values)] = np.nan
    missing = np.isnan(values)

    col_frac = missing.mean(axis=0) if n_total else np.zeros(len(names))
    if config.nan_policy == "drop_columns":
        keep_col = col_frac == 0
    else:
        keep_col = (col_frac <= config.max_nan_frac) & (col_frac < 1.0)
    for col in np.flatnonzero(~keep_col):
        report_dropped.setdefault("missing_values", []).append(names[col])
    names = [n for n, k in zip(names, keep_col, strict=True) if k]
    if not names:
        raise ValueError(
            f"No feature columns left: every candidate is missing in more than {config.max_nan_frac:.0%} of "
            f"rows. Raise max_nan_frac, or choose features measured for these objects."
        )
    values = values[:, keep_col]
    missing = missing[:, keep_col]

    by_block: dict[str, list[int]] = {}
    for j, name in enumerate(names):
        by_block.setdefault(_block_of(name), []).append(j)
    rows_missing_by_block = {b: int(missing[:, idx].any(axis=1).sum()) for b, idx in by_block.items()}
    rows_missing_by_block = {b: n for b, n in rows_missing_by_block.items() if n}

    incomplete = missing.any(axis=1)
    n_incomplete = int(incomplete.sum())
    rows = np.arange(n_total)
    nan_action, rows_imputed = "none", 0
    if n_incomplete:
        drop = config.nan_policy == "drop_rows" or (
            config.nan_policy == "auto" and n_incomplete <= AUTO_MAX_ROW_LOSS * n_total
        )
        if drop:
            nan_action = "dropped_rows"
            rows = rows[~incomplete]
            values = values[~incomplete]
        else:
            nan_action = "imputed"
            rows_imputed = n_incomplete
            medians = np.nanmedian(values, axis=0)
            fill_r, fill_c = np.nonzero(missing)
            values[fill_r, fill_c] = medians[fill_c]
    if len(rows) < MIN_POINTS:
        raise ValueError(
            f"Only {len(rows)} of {n_total:,} rows have every selected feature; an embedding needs at least "
            f"{MIN_POINTS}. Use nan_policy='impute_median', or drop the features with missing values."
        )

    batch_report = None
    if config.batch_column:
        values, batch_report = _normalize_batches(frame, rows, names, values, config.batch_column)

    center, scale, constant = _column_stats(values, config.scaling)
    for col in np.flatnonzero(constant):
        report_dropped.setdefault("constant", []).append(names[col])
    keep = ~constant
    if not keep.any():
        raise ValueError("Every selected feature is constant over these rows; there is nothing to embed.")
    names = [n for n, k in zip(names, keep, strict=True) if k]
    X = np.ascontiguousarray(values[:, keep])
    del values
    if config.scaling != "none":
        X -= center[keep]
        X /= scale[keep]
        np.clip(X, -config.clip, config.clip, out=X)

    correlated_with: dict[str, str] = {}
    if config.corr_threshold < 1.0 and X.shape[1] > 1:
        kept_idx, partners = _prune_correlated(X, config.corr_threshold, config.seed)
        for j, i in partners.items():
            report_dropped.setdefault("correlated", []).append(names[j])
            correlated_with[names[j]] = names[i]
        X = np.ascontiguousarray(X[:, kept_idx])
        names = [names[j] for j in kept_idx]

    categories = [feature_category(n) for n in names]
    counts: dict[str, int] = {}
    for category in categories:
        counts[category] = counts.get(category, 0) + 1
    if config.balance_categories:
        weights = np.array([1.0 / np.sqrt(counts[c]) for c in categories], dtype=np.float32)
        X *= weights
    else:
        weights = np.ones(len(names), dtype=np.float32)

    report = FeatureReport(
        n_candidates=len(features),
        kept=list(names),
        category_counts=counts,
        dropped=report_dropped,
        correlated_with=correlated_with,
        rows_total=n_total,
        rows_kept=len(rows),
        rows_dropped=n_total - len(rows),
        rows_imputed=rows_imputed,
        nan_action=nan_action,
        rows_missing_by_block=rows_missing_by_block,
        batch=batch_report,
    )
    return PreparedMatrix(X=X, features=names, categories=categories, weights=weights, rows=rows, report=report)


def _summarize(dropped: Mapping[str, Sequence[str]]) -> str:
    return ", ".join(f"{len(v)} {k}" for k, v in dropped.items()) or "no columns"


def _normalize_batches(
    frame: pd.DataFrame, rows: np.ndarray, names: list[str], values: np.ndarray, batch_column: str
) -> tuple[np.ndarray, dict[str, Any]]:
    """Robust z per batch (``classification.batch_normalization.normalize_per_batch``)."""
    if batch_column not in frame.columns:
        raise ValueError(
            f"batch_column={batch_column!r} is not a column of the embedded rows; choose one of the "
            f"categorical columns (e.g. Metadata_Plate), or leave it empty."
        )
    from bfs2.classification.batch_normalization import normalize_per_batch

    table = pd.DataFrame(values, columns=names)
    table[batch_column] = frame[batch_column].to_numpy()[rows]
    normalized, _, report = normalize_per_batch(table, names, batch_column=batch_column)
    return normalized[names].to_numpy(dtype=np.float32), report


def _column_stats(values: np.ndarray, scaling: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(center, scale, constant) per column.

    Robust z: median and 1.4826 * MAD; a column whose MAD is 0 but whose IQR is not (zero-inflated)
    falls back to its standard deviation, and one whose MAD and IQR are both 0 is constant. Column
    chunks run on a few threads (numpy releases the GIL while partitioning), and the quartiles and
    median come from one partition.
    """
    d = values.shape[1]
    center = np.zeros(d, dtype=np.float32)
    scale = np.ones(d, dtype=np.float32)
    constant = np.zeros(d, dtype=bool)

    def chunk(start: int) -> None:
        block = values[:, start : start + _STAT_CHUNK]
        sl = slice(start, start + block.shape[1])
        std = block.std(axis=0, dtype=np.float64)
        flat = std == 0
        if scaling == "robust_z":
            q25, med, q75 = np.percentile(block, [25, 50, 75], axis=0)
            mad = np.median(np.abs(block - med.astype(np.float32)), axis=0) * MAD_TO_SIGMA
            flat |= (mad == 0) & (q75 == q25)
            center[sl] = med
            scale[sl] = np.where(mad > 0, mad, np.where(std > 0, std, 1.0))
        elif scaling == "zscore":
            center[sl] = block.mean(axis=0, dtype=np.float64)
            scale[sl] = np.where(std > 0, std, 1.0)
        constant[sl] = flat

    starts = range(0, d, _STAT_CHUNK)
    workers = min(_STAT_THREADS, len(starts), os.cpu_count() or 1)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="bfs2-embedding-stats") as pool:
            list(pool.map(chunk, starts))
    else:
        for start in starts:
            chunk(start)
    return center, scale, constant


def _prune_correlated(X: np.ndarray, threshold: float, seed: int) -> tuple[list[int], dict[int, int]]:
    """Greedy, in column order: a column is dropped when |r| with an already-kept one exceeds
    ``threshold``. Returns (kept indices, {dropped: the kept column it duplicated})."""
    n = X.shape[0]
    if n > CORR_SAMPLE_ROWS:
        sample = X[np.sort(np.random.default_rng(seed).choice(n, CORR_SAMPLE_ROWS, replace=False))]
    else:
        sample = X
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.abs(np.corrcoef(sample, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0)
    kept: list[int] = []
    partners: dict[int, int] = {}
    for j in range(X.shape[1]):
        if kept:
            r = corr[j, kept]
            best = int(np.argmax(r))
            if r[best] > threshold:
                partners[j] = kept[best]
                continue
        kept.append(j)
    return kept, partners


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------


def install_hint(method: str) -> str:
    """What to install for ``method``, e.g. ``UMAP needs umap-learn: pip install "bfs2[analytics]"``."""
    _, dist, extra = _METHOD_PACKAGES[method]
    target = f'"bfs2[{extra}]"' if extra else dist
    return f"{METHOD_LABELS[method]} needs {dist}: pip install {target}"


def method_available(method: str) -> tuple[bool, str]:
    """(True, "") when ``method``'s library can be imported, else (False, the install hint). Imports nothing."""
    module = _METHOD_PACKAGES[method][0]
    try:
        found = importlib.util.find_spec(module) is not None
    except ValueError:  # a module object without a __spec__ (e.g. a stand-in in sys.modules)
        found = sys.modules.get(module) is not None
    return (True, "") if found else (False, install_hint(method))


def _import_method(method: str) -> Any:
    try:
        return importlib.import_module(_METHOD_PACKAGES[method][0])
    except ImportError as exc:
        raise ImportError(install_hint(method)) from exc


_WARM: set[tuple[str, bool]] = set()
_WARM_LOCK = threading.Lock()


def is_warm(method: str, deterministic: bool = False) -> bool:
    """True when ``method`` needs no numba compile in this process (always, for PCA and t-SNE)."""
    return method not in _NUMBA_METHODS or (method, bool(deterministic)) in _WARM


def warm_up(method: str, deterministic: bool = False) -> float:
    """Compile ``method``'s numba kernels on synthetic data; seconds spent (0.0 when already warm).

    Idempotent and thread-safe. ``deterministic`` matters: UMAP's seeded layout is a different
    (single-threaded) kernel from the parallel one.
    """
    if is_warm(method, deterministic):
        return 0.0
    with _WARM_LOCK:
        if is_warm(method, deterministic):
            return 0.0
        module = _import_method(method)
        data = np.random.default_rng(0).standard_normal(WARMUP_SHAPE).astype(np.float32)
        seed: dict[str, Any] = {"random_state": 0} if deterministic else {}
        start = time.perf_counter()
        if method == "umap":
            module.UMAP(n_components=2, n_neighbors=15, low_memory=True, n_epochs=WARMUP_EPOCHS, **seed).fit_transform(
                data
            )
        else:
            module.PaCMAP(n_components=2, num_iters=WARMUP_EPOCHS, **seed).fit_transform(data, init="pca")
        _WARM.add((method, bool(deterministic)))
        elapsed = time.perf_counter() - start
        logger.info(f"Compiled {METHOD_LABELS[method]} kernels in {elapsed:.1f} s (first run in this process)")
        return elapsed


def compiling_stage(method: str) -> str:
    return f"compiling {METHOD_LABELS[method]} (first run this session)"


@dataclass
class EmbeddingOutput:
    """2-D coordinates plus the PCA that fed them (scree and loadings)."""

    coords: np.ndarray
    explained_variance_ratio: list[float]
    components: np.ndarray
    timings: dict[str, float]
    params: dict[str, Any]


def run_pca(X: np.ndarray, config: EmbeddingConfig) -> tuple[np.ndarray, list[float], np.ndarray]:
    """(scores, explained-variance ratio, components) of a seeded PCA to ``min(pca_components, n-1, d)``."""
    n, d = X.shape
    if n < MIN_POINTS:
        raise ValueError(f"An embedding needs at least {MIN_POINTS} points, got {n}.")
    if d < 2:
        raise ValueError(f"An embedding needs at least 2 features after cleaning, got {d}.")
    from sklearn.decomposition import PCA

    pca = PCA(n_components=min(config.pca_components, n - 1, d), random_state=config.seed)
    pcs = np.ascontiguousarray(pca.fit_transform(X), dtype=np.float32)
    return pcs, [float(v) for v in pca.explained_variance_ratio_], pca.components_.astype(np.float32)


def run_layout(
    pcs: np.ndarray, config: EmbeddingConfig, *, progress: Callable[[str], None] | None = None
) -> tuple[np.ndarray, dict[str, float], dict[str, Any]]:
    """(2-D coordinates, timings, parameters used) for ``config.method`` from PCA scores.

    PCA is PC1/PC2. A numba method compiles first (its own stage) when it has not run in this process.
    """
    if config.method == "pca":
        return np.ascontiguousarray(pcs[:, :2]), {}, {}
    emit = progress or _no_progress
    module = _import_method(config.method)
    timings: dict[str, float] = {}
    if not is_warm(config.method, config.deterministic):
        emit(compiling_stage(config.method))
        timings["compile"] = warm_up(config.method, config.deterministic)
    emit(STAGE_LAYOUT)
    start = time.perf_counter()
    coords, params = _layout(module, pcs, config)
    timings["layout"] = time.perf_counter() - start
    return np.ascontiguousarray(coords, dtype=np.float32), timings, params


def run_embedding(
    X: np.ndarray, config: EmbeddingConfig, *, progress: Callable[[str], None] | None = None
) -> EmbeddingOutput:
    """PCA (seeded) to ``pca_components``; the map is PC1/PC2 for ``pca`` and the nonlinear method's
    layout of the PCs otherwise. Raises ``ImportError`` naming the extra for a missing library before
    doing any work."""
    emit = progress or _no_progress
    if config.method != "pca":
        _import_method(config.method)
    emit(STAGE_PCA)
    start = time.perf_counter()
    pcs, evr, components = run_pca(X, config)
    timings = {"pca": time.perf_counter() - start}
    coords, layout_timings, params = run_layout(pcs, config, progress=emit)
    timings.update(layout_timings)
    return EmbeddingOutput(
        coords=coords,
        explained_variance_ratio=evr,
        components=components,
        timings=timings,
        params={"pca_components": components.shape[0], **params},
    )


def _layout(module: Any, pcs: np.ndarray, config: EmbeddingConfig) -> tuple[np.ndarray, dict[str, Any]]:
    n = pcs.shape[0]
    seed: dict[str, Any] = {"random_state": config.seed} if config.deterministic else {}
    if config.method == "umap":
        params = {"n_neighbors": min(config.n_neighbors, n - 1), "min_dist": config.min_dist, "low_memory": True}
        coords = module.UMAP(n_components=2, **params, **seed).fit_transform(pcs)
    elif config.method == "pacmap":
        params = {"init": "pca"}
        coords = module.PaCMAP(n_components=2, **seed).fit_transform(pcs, init="pca")
    else:
        from sklearn.manifold import TSNE

        # Seeding t-SNE costs nothing (it does not change threading), so it is always reproducible.
        params = {"perplexity": min(config.perplexity, (n - 1) / 3), "init": "pca"}
        coords = TSNE(n_components=2, random_state=config.seed, **params).fit_transform(pcs)
    return np.asarray(coords), {**params, "deterministic": config.deterministic}


def _no_progress(stage: str) -> None:
    return None


# ---------------------------------------------------------------------------
# Whole pipeline
# ---------------------------------------------------------------------------


@dataclass
class EmbeddingOutcome:
    """One computed map: ``coords`` holds the key columns present in the input plus x, y, sample_rank."""

    config: EmbeddingConfig
    coords: pd.DataFrame
    features: list[str]
    categories: list[str]
    weights: list[float]
    report: FeatureReport
    explained_variance_ratio: list[float]
    components: np.ndarray
    n_total: int
    sampled: bool
    timings: dict[str, float]
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreparedInput:
    """Everything up to and including the PCA, reusable for any layout of the same rows and features.

    ``keys`` holds the key columns of the embedded rows; ``sample_rank`` their seeded sample order.
    """

    keys: pd.DataFrame
    sample_rank: np.ndarray
    features: list[str]
    categories: list[str]
    weights: list[float]
    report: FeatureReport
    pcs: np.ndarray
    explained_variance_ratio: list[float]
    components: np.ndarray
    n_total: int
    sampled: bool
    cap: int
    timings: dict[str, float]


def prepared_input_fits(prepared: PreparedInput, config: EmbeddingConfig) -> bool:
    """True when ``config`` would embed exactly ``prepared``'s rows: the same object cap, or every
    available row under both caps (switching PCA, cap 1M, to UMAP, cap 100k, on 80k objects)."""
    cap = object_cap(config)
    return cap == prepared.cap or (not prepared.sampled and cap >= prepared.n_total)


def prepare_input(
    frame: pd.DataFrame,
    config: EmbeddingConfig,
    *,
    n_total: int | None = None,
    columns: Sequence[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> PreparedInput:
    """Sample (stratified, capped), select columns, prepare the matrix and run the PCA.

    ``n_total`` is the number of rows available before the caller sampled (a store query may already
    have sampled in SQL); ``columns`` restricts the candidates (default: every numeric column). Fails
    early with the install hint when the method's library is missing.
    """
    emit = progress or _no_progress
    if config.method != "pca":
        _import_method(config.method)
    start = time.perf_counter()
    available = max(n_total or 0, len(frame))
    ranks = sample_ranks(frame, config.seed)
    positions = stratified_sample(frame, object_cap(config), config.stratify_by, ranks)
    sub = frame if len(positions) == len(frame) else frame.iloc[positions]
    candidates = list(columns) if columns is not None else numeric_feature_columns(sub)
    features, dropped = select_embedding_columns(candidates, config)
    emit(f"preparing {len(sub):,} x {len(features)}")
    prepared = prepare_matrix(sub, features, config, dropped=dropped)
    timings = {"preparing": time.perf_counter() - start}

    emit(STAGE_PCA)
    start = time.perf_counter()
    pcs, evr, components = run_pca(prepared.X, config)
    timings["pca"] = time.perf_counter() - start
    key_columns = [c for c in KEY_COLUMNS if c in sub.columns]
    return PreparedInput(
        keys=sub.iloc[prepared.rows][key_columns].reset_index(drop=True),
        sample_rank=ranks[positions][prepared.rows],
        features=prepared.features,
        categories=prepared.categories,
        weights=[float(w) for w in prepared.weights],
        report=prepared.report,
        pcs=pcs,
        explained_variance_ratio=evr,
        components=components,
        n_total=available,
        sampled=len(sub) < available,
        cap=object_cap(config),
        timings=timings,
    )


def embed_prepared(
    prepared: PreparedInput, config: EmbeddingConfig, *, progress: Callable[[str], None] | None = None
) -> EmbeddingOutcome:
    """Lay out ``prepared`` with ``config.method``; ``coords`` = key columns, x, y, sample_rank."""
    coords_xy, layout_timings, params = run_layout(prepared.pcs, config, progress=progress)
    coords = prepared.keys.copy()
    coords["x"] = coords_xy[:, 0]
    coords["y"] = coords_xy[:, 1]
    coords["sample_rank"] = prepared.sample_rank
    return EmbeddingOutcome(
        config=config,
        coords=coords,
        features=prepared.features,
        categories=prepared.categories,
        weights=prepared.weights,
        report=prepared.report,
        explained_variance_ratio=prepared.explained_variance_ratio,
        components=prepared.components,
        n_total=prepared.n_total,
        sampled=prepared.sampled,
        timings={**prepared.timings, **layout_timings},
        params={"pca_components": prepared.components.shape[0], **params},
    )


def compute_embedding(
    frame: pd.DataFrame,
    config: EmbeddingConfig,
    *,
    n_total: int | None = None,
    columns: Sequence[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> EmbeddingOutcome:
    """:func:`prepare_input` then :func:`embed_prepared`."""
    prepared = prepare_input(frame, config, n_total=n_total, columns=columns, progress=progress)
    return embed_prepared(prepared, config, progress=progress)


# ---------------------------------------------------------------------------
# Cache key
# ---------------------------------------------------------------------------


def library_versions(method: str) -> dict[str, str | None]:
    """Versions of the libraries that shape ``method``'s result (numpy, scikit-learn, and umap/pacmap)."""
    dists = ["numpy", "scikit-learn"]
    if method in ("umap", "pacmap"):
        dists.append(_METHOD_PACKAGES[method][1])
    out: dict[str, str | None] = {}
    for dist in dists:
        try:
            out[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            out[dist] = None
    return out


def jsonable(value: Any) -> Any:
    """``value`` as plain JSON types (dataclasses as sorted dicts, tuples and sets as lists, paths as str)."""
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: jsonable(getattr(value, f.name)) for f in sorted(fields(value), key=lambda f: f.name)}
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (set, frozenset)):
        return sorted((jsonable(v) for v in value), key=repr)
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def config_to_dict(config: EmbeddingConfig) -> dict[str, Any]:
    """The fields that change the result, as JSON types; ``filter_spec`` only when ``filtered_only``."""
    out = {f.name: jsonable(getattr(config, f.name)) for f in fields(config) if f.name != "filter_spec"}
    out["filter_spec"] = jsonable(config.filter_spec) if config.filtered_only else None
    return out


#: Fields that only change the layout of the PCA scores: a change to any of them reuses a prepared input.
LAYOUT_ONLY_FIELDS = frozenset({"method", "max_objects", "n_neighbors", "min_dist", "perplexity", "deterministic"})


def preparation_key(signature: Any, config: EmbeddingConfig, *, columns: Sequence[str] | None = None) -> str:
    """sha256 (hex) of what shapes a :class:`PreparedInput`: the input, the explicit columns and every
    non-layout field. Two configs with the same key share PCA scores when :func:`prepared_input_fits`
    also holds (the object cap decides which rows are sampled)."""
    settings = {k: v for k, v in config_to_dict(config).items() if k not in LAYOUT_ONLY_FIELDS}
    payload = {
        "version": EMBEDDING_CACHE_VERSION,
        "signature": jsonable(signature),
        "columns": list(columns) if columns is not None else None,
        "config": settings,
        "versions": library_versions("pca"),
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=repr)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def embedding_cache_key(
    signature: Any,
    config: EmbeddingConfig,
    *,
    columns: Sequence[str] | None = None,
    versions: Mapping[str, str | None] | None = None,
) -> str:
    """sha256 (hex) of the input signature (e.g. ``DataSources.mtime_signature``), the explicit columns,
    the result-changing config fields (filters only when ``filtered_only``), the library versions and
    :data:`EMBEDDING_CACHE_VERSION`."""
    payload = {
        "version": EMBEDDING_CACHE_VERSION,
        "signature": jsonable(signature),
        "columns": list(columns) if columns is not None else None,
        "config": config_to_dict(config),
        "versions": jsonable(dict(versions if versions is not None else library_versions(config.method))),
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=repr)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
