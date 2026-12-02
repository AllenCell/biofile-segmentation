# Vendored from DeepCellMorpho `profiling/postprocess.py` (Derek Thirstrup's fork of the Abdelmoula et al. code,
# commit fc8715c, Apache-2.0). BFS imports `deepcellmorpho.profiling` when it is installed and falls
# back to this copy; tests/test_profiling/test_vendored_parity.py checks the two agree.
# Edit only to keep BFS's ruff/mypy gates green -- behaviour must stay identical to the fork.
"""Batch-effect post-processing of well-level profiles (Abdelmoula et al., Methods).

SSL embeddings: sphering fit on negative-control (DMSO) wells -> per-plate robust MAD ->
Harmony over experimental batches. CellProfiler features: per-plate robust MAD ->
pycytominer feature selection -> sphering -> Harmony.

Each step reads and writes the published schema (feature columns containing ``RAW_VALUE``
unless ``features`` is given) and leaves metadata untouched. Harmony is run on the
full-rank principal components of its input, so its output columns are PC coordinates
(sorted by variance) rather than the input feature axes; per-well cosine is unchanged
by that rotation only up to the centring PCA applies.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .retrieval import BATCH_COL, FEATURE_KEY, feature_columns

PLATE_COL = "Metadata_Plate"
CONTROL_COL = "control_type"
NEGCON = "negcon"
CP_SELECTION_OPS = (
    "drop_na_columns",
    "drop_outliers",
    "variance_threshold",
    "correlation_threshold",
    "blocklist",
)


@dataclass(frozen=True)
class PostprocessConfig:
    sphering: bool = True
    sphering_method: str = "ZCA"
    # "reg 1" in the paper's description of pycytominer's sphering
    sphering_epsilon: float = 1.0
    mad: bool = True
    mad_by: str = PLATE_COL
    harmony: bool = True
    harmony_batch: str = BATCH_COL
    seed: int = 0


def negcon_mask(df: pd.DataFrame, control_col: str = CONTROL_COL, value: str = NEGCON) -> np.ndarray:
    if control_col not in df.columns:
        raise KeyError(f"Need {control_col!r} to find the {value!r} wells sphering is fit on")
    mask = (df[control_col] == value).to_numpy()
    if not mask.any():
        raise ValueError(f"No {control_col} == {value!r} wells; sphering needs DMSO wells to fit on")
    return mask


def _features(df: pd.DataFrame, features: Sequence[str] | None) -> list[str]:
    return list(features) if features is not None else feature_columns(df, FEATURE_KEY)


def _with_values(df: pd.DataFrame, features: list[str], values: np.ndarray) -> pd.DataFrame:
    out = df.copy()
    out[features] = values
    return out


@dataclass(frozen=True)
class SphereTransform:
    mean: np.ndarray
    whitening: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) - self.mean) @ self.whitening


def fit_spherize(
    reference: pd.DataFrame,
    features: Sequence[str] | None = None,
    method: str = "ZCA",
    epsilon: float = 1.0,
) -> SphereTransform:
    """pycytominer ``Spherize(center=True)`` fit on ``reference`` rows (normally DMSO wells).

    Same whitening matrix as pycytominer 1.7 (``epsilon`` is added to the singular values of
    the centred reference), computed with an economy SVD: pycytominer asks numpy for the full
    n x n left singular vectors, ~110 GB for the 117k-well JUMP DMSO set.
    """
    if method not in ("ZCA", "PCA"):
        raise ValueError(f"method must be 'ZCA' or 'PCA', got {method!r}")
    feats = _features(reference, features)
    x = reference[feats].to_numpy(dtype=np.float64)
    n, d = x.shape
    if n <= d:
        raise ValueError(f"Sphering needs more reference wells than features: {n} wells, {d} features")
    mean = x.mean(axis=0)
    _, sigma, vt = np.linalg.svd(x - mean, full_matrices=False)
    w = (vt / (sigma + epsilon)[:, None]).T * np.sqrt(n - 1)
    if method == "ZCA":
        w = w @ vt
    return SphereTransform(mean=mean, whitening=w)


def spherize(
    df: pd.DataFrame,
    reference: pd.DataFrame | None = None,
    features: Sequence[str] | None = None,
    method: str = "ZCA",
    epsilon: float = 1.0,
) -> pd.DataFrame:
    """Whiten ``df`` with a transform fit on ``reference`` (default: the DMSO wells of ``df``)."""
    feats = _features(df, features)
    if reference is None:
        reference = df[negcon_mask(df)]
    transform = fit_spherize(reference, feats, method, epsilon)
    return _with_values(df, feats, transform.transform(df[feats].to_numpy()))


def robust_mad(df: pd.DataFrame, features: Sequence[str] | None = None, by: str = PLATE_COL) -> pd.DataFrame:
    """Per-``by`` robust z-score, ``(x - median) / (1.4826 * MAD)``, over all wells of the group
    (pycytominer ``mad_robustize`` with ``samples="all"``)."""
    from pycytominer.operations.transform import RobustMAD

    feats = _features(df, features)
    values = df[feats].to_numpy(dtype=np.float64, copy=True)
    for idx in df.groupby(by, sort=False, dropna=False).indices.values():
        block = pd.DataFrame(values[idx], columns=feats)
        values[idx] = RobustMAD().fit(block).transform(block).to_numpy()
    return _with_values(df, feats, values)


def principal_components(values: np.ndarray) -> np.ndarray:
    """Full-rank PCA scores (centred, components sorted by variance)."""
    centred = values - values.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return centred @ vt.T


def harmony(
    df: pd.DataFrame,
    features: Sequence[str] | None = None,
    batch_col: str = BATCH_COL,
    seed: int = 0,
) -> pd.DataFrame:
    """harmonypy on the full-rank PCs of ``df`` with ``batch_col`` as the integration variable."""
    import harmonypy

    feats = _features(df, features)
    if df[batch_col].isna().any():
        raise ValueError(f"{batch_col} has missing values; Harmony needs a batch for every well")
    pcs = principal_components(df[feats].to_numpy(dtype=np.float64))
    if pcs.shape[1] < len(feats):
        raise ValueError(f"Harmony needs at least {len(feats)} wells for full-rank PCs, got {len(df)}")
    ho = harmonypy.run_harmony(
        pcs,
        df[[batch_col]].reset_index(drop=True),
        [batch_col],
        random_state=seed,
        verbose=False,
    )
    corrected = np.asarray(ho.Z_corr)
    if corrected.shape != pcs.shape:
        corrected = corrected.T
    return _with_values(df, feats, corrected)


def postprocess_ssl(
    df: pd.DataFrame,
    config: PostprocessConfig | None = None,
    reference: pd.DataFrame | None = None,
    features: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Sphering (fit on ``reference``, default the DMSO wells of ``df``) -> MAD -> Harmony."""
    config = config or PostprocessConfig()
    feats = _features(df, features)
    out = df
    if config.sphering:
        out = spherize(out, reference, feats, config.sphering_method, config.sphering_epsilon)
    if config.mad:
        out = robust_mad(out, feats, config.mad_by)
    if config.harmony:
        out = harmony(out, feats, config.harmony_batch, config.seed)
    return out


def select_features(
    df: pd.DataFrame,
    features: Sequence[str],
    operations: Sequence[str] = CP_SELECTION_OPS,
) -> list[str]:
    """pycytominer ``feature_select``; returns the feature names it keeps."""
    from pycytominer import feature_select

    kept = feature_select(df[list(features)], features=list(features), operation=list(operations))
    return [c for c in features if c in kept.columns]


def postprocess_cellprofiler(
    df: pd.DataFrame,
    features: Sequence[str],
    config: PostprocessConfig | None = None,
    operations: Sequence[str] = CP_SELECTION_OPS,
) -> tuple[pd.DataFrame, list[str]]:
    """MAD -> feature selection -> sphering -> Harmony; returns the table and kept features."""
    config = config or PostprocessConfig()
    out = robust_mad(df, features, config.mad_by) if config.mad else df
    kept = select_features(out, features, operations)
    dropped = [c for c in features if c not in kept]
    out = out.drop(columns=dropped)
    if config.sphering:
        out = spherize(out, None, kept, config.sphering_method, config.sphering_epsilon)
    if config.harmony:
        out = harmony(out, kept, config.harmony_batch, config.seed)
    return out, kept


def per_well_cosine(
    ours: pd.DataFrame,
    published: pd.DataFrame,
    keys: Sequence[str] = (PLATE_COL, "Metadata_Well"),
    align: bool = True,
) -> pd.Series:
    """Cosine between matching wells of two tables.

    With ``align`` both are centred and ``ours`` is rotated onto ``published`` by orthogonal
    Procrustes first, which removes the arbitrary PC basis (and per-component signs) of a
    Harmony output and nothing else.
    """
    from scipy.linalg import orthogonal_procrustes

    keys = list(keys)
    feats = feature_columns(published)
    m = ours[keys + feats].merge(published[keys + feats], on=keys, suffixes=("_o", "_p"), validate="one_to_one")
    a = m[[f + "_o" for f in feats]].to_numpy(np.float64)
    b = m[[f + "_p" for f in feats]].to_numpy(np.float64)
    if align:
        a = a - a.mean(axis=0)
        b = b - b.mean(axis=0)
        rotation, _ = orthogonal_procrustes(a, b)
        a = a @ rotation
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return pd.Series(cos, index=pd.MultiIndex.from_frame(m[keys]), name="cosine")
