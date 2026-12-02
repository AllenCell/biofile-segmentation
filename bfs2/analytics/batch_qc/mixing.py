"""Multivariate batch-mixing metrics for one feature group.

Per-feature effect sizes miss a batch that differs along a combination of
features, and they can look fine after a correction that made the batches
*more* separable: on the laser set's denoised chain, per-batch robust z
removed every per-feature shift while iLISI fell 0.51 -> 0.17 and
batch-classifier skill rose 0.41 -> 0.57. So every correction is re-measured
here as well.

All metrics share one embedding: cells sampled per batch (seeded), NaNs
imputed with the pooled median, pooled robust z (MAD, falling back to SD),
clipped to +-10, then PCA.

- :func:`pca_batch_variance` -- R2 of batch on each PC, weighted by explained
  variance. Reported, not graded: biology dominates the PCs (0.03-0.15 on the
  laser set even where the batch effect was obvious).
- :func:`ilisi_scaled` -- kNN inverse Simpson index of batch labels, scaled so
  0 is "every neighbour from the same batch" and 1 is "neighbours drawn from
  every batch at equal rates".
- :func:`batch_classifier_skill` -- 5-fold balanced accuracy of a logistic
  regression predicting batch from the top PCs, rescaled so chance is 0 and
  perfect is 1 whatever the number of batches.
- :func:`silhouette_profiles` -- for unit (well) profiles only. At cell level
  the silhouette by batch sat near 0 (-0.06 to 0.02) even where classifier
  skill was 0.77, so it is not offered there.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from bfs2.analytics.batch_qc.metrics import batch_labels, ordered_batches, sample_per_batch
from bfs2.analytics.batch_qc.types import MixingStat
from bfs2.classification.batch_normalization import MAD_TO_SIGMA

MAX_PCS = 20
TOP_PCS = 10
CLIP_Z = 10.0


def robust_pooled_z(values: np.ndarray, clip: float = CLIP_Z) -> np.ndarray:
    """Impute NaN with the column median, robust-z each column, clip to ``+-clip``.

    Scale is the MAD-sigma; a column whose MAD is 0 (zero-inflated) falls back
    to its SD, and a constant column to 1, so no column is divided by zero or
    blown up to the clip limit by a degenerate scale.
    """
    x = np.array(values, dtype=float, copy=True)
    if x.ndim != 2:
        raise ValueError(f"robust_pooled_z expects a 2-D cells x features array, got shape {x.shape}.")
    finite = np.isfinite(x)
    with np.errstate(all="ignore"):
        centre = np.nanmedian(np.where(finite, x, np.nan), axis=0)
    centre = np.where(np.isfinite(centre), centre, 0.0)
    x = np.where(finite, x, centre)
    scale = MAD_TO_SIGMA * np.median(np.abs(x - centre), axis=0)
    sd = x.std(axis=0)
    scale = np.where(scale > 0, scale, np.where(sd > 0, sd, 1.0))
    return np.clip((x - centre) / scale, -clip, clip)


@dataclass(frozen=True)
class _Embedding:
    components: np.ndarray
    variance_ratio: np.ndarray
    labels: np.ndarray
    batches: list[str]
    n_features: int
    seconds: float
    note: str


def _embed(
    frame: pd.DataFrame,
    columns: Sequence[str],
    batch_column: str,
    *,
    max_cells_per_batch: int | None,
    seed: int,
) -> _Embedding:
    start = time.perf_counter()
    if not columns:
        raise ValueError("Mixing metrics need at least one feature column; the group is empty.")
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise KeyError(f"Feature columns not in the table: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    sample = (
        frame if max_cells_per_batch is None else sample_per_batch(frame, batch_column, max_cells_per_batch, seed=seed)
    )
    labels = batch_labels(sample, batch_column)
    keep = np.array([label is not None for label in labels], dtype=bool)
    labels = labels[keep]
    batches = ordered_batches(labels)
    if len(batches) < 2:
        raise ValueError(
            f"Mixing metrics need at least two batches, found {len(batches)} ({batches}). "
            "Load more than one project or choose a batch column with two or more values."
        )
    values = sample.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)[keep]
    z = robust_pooled_z(values)
    n_components = min(MAX_PCS, z.shape[1], z.shape[0] - 1)
    note = ""
    if n_components < MAX_PCS:
        note = f"{n_components} principal components (limited by {z.shape[1]} features / {z.shape[0]} cells)"
    pca = PCA(n_components=n_components, random_state=seed)
    components = pca.fit_transform(z)
    return _Embedding(
        components=components,
        variance_ratio=pca.explained_variance_ratio_,
        labels=labels,
        batches=batches,
        n_features=len(columns),
        seconds=time.perf_counter() - start,
        note=note,
    )


def _stat(
    emb: _Embedding, group: str, metric: str, value: float | None, start: float, **details: float | None
) -> MixingStat:
    return MixingStat(
        group=group,
        metric=metric,
        value=value,
        n_cells=int(emb.labels.size),
        n_features=emb.n_features,
        seconds=float(time.perf_counter() - start),
        details={"embed_seconds": float(emb.seconds), "n_components": float(emb.components.shape[1]), **details},
        note=emb.note,
    )


def _pca_batch_r2(emb: _Embedding, group: str) -> MixingStat:
    start = time.perf_counter()
    pcs = emb.components
    centred = pcs - pcs.mean(axis=0)
    total = (centred**2).sum(axis=0)
    between = np.zeros(pcs.shape[1])
    for batch in emb.batches:
        rows = emb.labels == batch
        between += rows.sum() * (pcs[rows].mean(axis=0) - pcs.mean(axis=0)) ** 2
    r2 = np.divide(between, total, out=np.zeros_like(between), where=total > 0)
    weights = emb.variance_ratio
    value = float((r2 * weights).sum() / weights.sum()) if weights.sum() > 0 else None
    return _stat(emb, group, "pca_batch_r2", value, start, pc1_r2=float(r2[0]))


def _ilisi(emb: _Embedding, group: str, k: int, n_pcs: int) -> MixingStat:
    start = time.perf_counter()
    space = emb.components[:, : min(n_pcs, emb.components.shape[1])]
    neighbours = min(k, space.shape[0] - 1)
    index = NearestNeighbors(n_neighbors=neighbours + 1).fit(space).kneighbors(space, return_distance=False)
    neighbour_labels = emb.labels[index[:, 1:]]
    simpson = np.zeros(space.shape[0])
    for batch in emb.batches:
        simpson += (neighbour_labels == batch).mean(axis=1) ** 2
    scaled = (1.0 / simpson - 1.0) / (len(emb.batches) - 1)
    return _stat(emb, group, "ilisi", float(scaled.mean()), start, k=float(neighbours))


def _classifier_skill(emb: _Embedding, group: str, n_pcs: int, folds: int, seed: int) -> MixingStat:
    start = time.perf_counter()
    space = StandardScaler().fit_transform(emb.components[:, : min(n_pcs, emb.components.shape[1])])
    smallest = min(int((emb.labels == b).sum()) for b in emb.batches)
    n_splits = min(folds, smallest)
    chance = 1.0 / len(emb.batches)
    if n_splits < 2:
        stat = _stat(emb, group, "classifier_skill", None, start, chance=chance)
        return replace(stat, note=f"a batch has {smallest} cell(s); cross-validation needs 2")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    predicted = cross_val_predict(LogisticRegression(max_iter=2000), space, emb.labels.astype(str), cv=cv)
    balanced = float(balanced_accuracy_score(emb.labels.astype(str), predicted))
    skill = (balanced - chance) / (1.0 - chance)
    return _stat(
        emb,
        group,
        "classifier_skill",
        float(skill),
        start,
        balanced_accuracy=balanced,
        chance=chance,
        folds=float(n_splits),
    )


def pca_batch_variance(
    frame: pd.DataFrame,
    columns: Sequence[str],
    batch_column: str,
    *,
    group: str = "all",
    max_cells_per_batch: int | None = 1500,
    seed: int = 0,
) -> MixingStat:
    """Variance-weighted R2 of batch on up to 20 PCs (0 = no batch structure)."""
    emb = _embed(frame, columns, batch_column, max_cells_per_batch=max_cells_per_batch, seed=seed)
    return _pca_batch_r2(emb, group)


def ilisi_scaled(
    frame: pd.DataFrame,
    columns: Sequence[str],
    batch_column: str,
    *,
    group: str = "all",
    k: int = 30,
    n_pcs: int = TOP_PCS,
    max_cells_per_batch: int | None = 1500,
    seed: int = 0,
) -> MixingStat:
    """Mean kNN inverse Simpson index of batch, scaled 0 (segregated) .. 1 (mixed)."""
    emb = _embed(frame, columns, batch_column, max_cells_per_batch=max_cells_per_batch, seed=seed)
    return _ilisi(emb, group, k, n_pcs)


def batch_classifier_skill(
    frame: pd.DataFrame,
    columns: Sequence[str],
    batch_column: str,
    *,
    group: str = "all",
    n_pcs: int = TOP_PCS,
    folds: int = 5,
    max_cells_per_batch: int | None = 1500,
    seed: int = 0,
) -> MixingStat:
    """Chance-rescaled balanced accuracy of predicting batch: 0 = chance, 1 = perfect.

    ``(balanced_accuracy - 1/B) / (1 - 1/B)``, so 0.4 means the same thing for
    two batches as for four. Stratified, shuffled ``folds``-fold
    cross-validation of a logistic regression on standardized top PCs.
    """
    emb = _embed(frame, columns, batch_column, max_cells_per_batch=max_cells_per_batch, seed=seed)
    return _classifier_skill(emb, group, n_pcs, folds, seed)


def mixing_metrics(
    frame: pd.DataFrame,
    columns: Sequence[str],
    batch_column: str,
    *,
    group: str = "all",
    k: int = 30,
    n_pcs: int = TOP_PCS,
    folds: int = 5,
    max_cells_per_batch: int | None = 1500,
    seed: int = 0,
) -> tuple[MixingStat, ...]:
    """PCA batch R2, iLISI and classifier skill from one shared embedding."""
    emb = _embed(frame, columns, batch_column, max_cells_per_batch=max_cells_per_batch, seed=seed)
    return (
        _pca_batch_r2(emb, group),
        _ilisi(emb, group, k, n_pcs),
        _classifier_skill(emb, group, n_pcs, folds, seed),
    )


def silhouette_profiles(
    profiles: pd.DataFrame,
    columns: Sequence[str],
    batch_column: str,
    *,
    group: str = "all",
    n_pcs: int = TOP_PCS,
    seed: int = 0,
) -> MixingStat:
    """Silhouette of batch on unit (well) profiles, one row per unit.

    Pass unit medians (:func:`bfs2.analytics.batch_qc.metrics.unit_profiles`
    with the index reset), not cells. Needs at least two batches and more
    units than batches.
    """
    frame = profiles.reset_index() if batch_column not in profiles.columns else profiles
    emb = _embed(frame, columns, batch_column, max_cells_per_batch=None, seed=seed)
    start = time.perf_counter()
    if emb.labels.size <= len(emb.batches):
        stat = _stat(emb, group, "silhouette", None, start)
        return replace(stat, note=f"{emb.labels.size} units for {len(emb.batches)} batches; need more units")
    space = emb.components[:, : min(n_pcs, emb.components.shape[1])]
    value = float(silhouette_score(space, emb.labels.astype(str)))
    return _stat(emb, group, "silhouette", value, start)


__all__ = [
    "batch_classifier_skill",
    "ilisi_scaled",
    "mixing_metrics",
    "pca_batch_variance",
    "robust_pooled_z",
    "silhouette_profiles",
]
