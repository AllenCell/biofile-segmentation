"""
Derived features for dual nuclei channel experiments.

In a dual H2B sorting assay, each nucleus carries both fluorophore signals
to varying degrees. The *relative* intensity of the two channels is a more
robust classifier input than absolute means, because it's invariant to
exposure, bleaching, and depth-dependent attenuation.

This module appends three derived columns to a features DataFrame when both
nuclei channels have intensity measurements present:

* ``nuclei_C{a}_C{b}_ratio``    in [0, 1]   — mean_a / (mean_a + mean_b)
* ``nuclei_C{a}_C{b}_normdiff`` in [-1, 1]  — (mean_a - mean_b) / (mean_a + mean_b)
* ``nuclei_C{a}_C{b}_log2ratio`` unbounded  — log2((mean_a + 1) / (mean_b + 1))
"""

from __future__ import annotations

import logging

import pandas as pd

from bfs2.utils.xp import get_array_module

logger = logging.getLogger(__name__)

_EPS = 1e-6


def _find_intensity_column(df: pd.DataFrame, channel_idx: int) -> str | None:
    """Locate the nuclei intensity-mean column for a given channel index.

    Looks for ``gpu_int_mean_C{idx}_nuclei`` first (preferred), then falls
    back to any column ending with ``int_mean_C{idx}_nuclei``.
    """
    preferred = f"gpu_int_mean_C{channel_idx}_nuclei"
    if preferred in df.columns:
        return preferred
    suffix = f"int_mean_C{channel_idx}_nuclei"
    for col in df.columns:
        if col.endswith(suffix):
            return col
    return None


def append_dual_nuclei_ratio_features(
    df: pd.DataFrame,
    primary_channel_idx: int,
    secondary_channel_idx: int,
) -> pd.DataFrame:
    """Append ratio/normdiff/log2ratio columns for a dual nuclei experiment.

    Operates in place on ``df`` and also returns it. If either intensity
    column is missing, a warning is logged and ``df`` is returned unchanged.

    Parameters
    ----------
    df : pd.DataFrame
        Features table with at least one row per (object_id, timepoint).
    primary_channel_idx : int
        Index of the primary nuclei channel (cell line A marker).
    secondary_channel_idx : int
        Index of the secondary nuclei channel (cell line B marker).

    Returns
    -------
    pd.DataFrame
        The same DataFrame, with up to three new columns added.
    """
    if df is None or len(df) == 0:
        return df
    if primary_channel_idx == secondary_channel_idx:
        logger.warning(
            "append_dual_nuclei_ratio_features: primary and secondary channel "
            f"indices are identical ({primary_channel_idx}); skipping."
        )
        return df

    col_a = _find_intensity_column(df, primary_channel_idx)
    col_b = _find_intensity_column(df, secondary_channel_idx)
    if col_a is None or col_b is None:
        logger.warning(
            "append_dual_nuclei_ratio_features: missing intensity column(s) "
            f"for C{primary_channel_idx} (found={col_a}) or "
            f"C{secondary_channel_idx} (found={col_b}); skipping derived features."
        )
        return df

    xp = get_array_module()
    a = pd.to_numeric(df[col_a], errors="coerce").to_numpy(dtype=xp.float64)
    b = pd.to_numeric(df[col_b], errors="coerce").to_numpy(dtype=xp.float64)

    denom = a + b + _EPS
    ratio = a / denom
    normdiff = (a - b) / denom
    log2ratio = xp.log2((a + 1.0) / (b + 1.0))

    prefix = f"nuclei_C{primary_channel_idx}_C{secondary_channel_idx}"
    df[f"{prefix}_ratio"] = ratio
    df[f"{prefix}_normdiff"] = normdiff
    df[f"{prefix}_log2ratio"] = log2ratio

    logger.info(
        f"append_dual_nuclei_ratio_features: added {prefix}_ratio, "
        f"{prefix}_normdiff, {prefix}_log2ratio (from {col_a}, {col_b})"
    )
    return df
