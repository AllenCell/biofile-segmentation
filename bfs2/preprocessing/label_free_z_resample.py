"""Run a label-free model at the z spacing it was trained at.

A label-free model learns the brightfield defocus pattern per z plane, so it only sees the
structure it was trained on when the stack has the training z spacing. ``lf_model_voxel_z_um``
names that spacing: the brightfield stack is resampled along z onto the model's grid, predicted,
and the prediction is resampled back to the stack's own planes, so every later stage sees the
native grid.

Measured on plate 3500008052 (Nikon 40x, 1.0 um z, nuclei model trained at 0.5 um): 3D AP@0.5
against the H2B reference rose from a mean 0.295 to 0.701 over 5 frames with resampling.

Kept free of torch so the math and the parameter checks run in CI.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from bfs2.config.voxel_sampling import _PARAM_VOXEL_Z_KEYS, _first_positive

logger = logging.getLogger(__name__)


def lf_z_resampling_requested(params: Mapping[str, Any]) -> bool:
    """Whether ``lf_model_voxel_z_um`` is set; blank (the default) leaves label-free on the native grid."""
    raw = params.get("lf_model_voxel_z_um")
    text = "" if raw is None else str(raw).strip()
    return bool(text) and text.lower() != "none"


def resolve_lf_z_resample_factor(params: dict[str, Any]) -> float | None:
    """``voxel_z_um / lf_model_voxel_z_um``, or ``None`` when no z resampling runs.

    ``None`` when ``lf_model_voxel_z_um`` is blank (the default) or equals the stack's
    ``voxel_z_um``. A factor above 1 adds planes (the model was trained at a finer z spacing).

    Raises
    ------
    ValueError
        When ``lf_model_voxel_z_um`` is set but not a finite positive number, or when it is set
        and the stack's ``voxel_z_um`` is unknown.
    """
    if not lf_z_resampling_requested(params):
        return None
    raw = params.get("lf_model_voxel_z_um")
    text = str(raw).strip()
    try:
        model_z = float(text)
    except ValueError:
        model_z = math.nan
    if not math.isfinite(model_z) or model_z <= 0:
        raise ValueError(
            f"lf_model_voxel_z_um={raw!r} is not a positive number. Set it to the z spacing in um "
            f"the label-free model was trained at (e.g. 0.5), or leave it blank to run the model at "
            f"the stack's own z spacing."
        )
    voxel_z = _first_positive(params, _PARAM_VOXEL_Z_KEYS)
    if voxel_z is None:
        raise ValueError(
            f"lf_model_voxel_z_um={model_z:g} resamples the brightfield stack to the model's z spacing, "
            f"but the stack's z spacing is unknown (voxel_z_um is blank or invalid). Set voxel_z_um "
            f"(um per z plane) in processing_parameters.csv or on the Load Data page, or clear "
            f"lf_model_voxel_z_um."
        )
    factor = voxel_z / model_z
    if math.isclose(factor, 1.0, rel_tol=1e-6):
        logger.info(
            "Label-free model z spacing lf_model_voxel_z_um=%g um equals voxel_z_um=%g um; no z resampling.",
            model_z,
            voxel_z,
        )
        return None
    logger.info(
        "Label-free z resampling: voxel_z_um=%g um, lf_model_voxel_z_um=%g um, factor %g "
        "(brightfield resampled onto the model's z grid, prediction resampled back to the stack's planes)",
        voxel_z,
        model_z,
        factor,
    )
    return factor


def resample_z(volume: np.ndarray, n_z: int) -> np.ndarray:
    """Linearly resample axis 0 of ``volume`` to ``n_z`` planes, as float32; other axes untouched."""
    vol = np.asarray(volume, dtype=np.float32)
    if vol.shape[0] == n_z:
        return vol
    zoom = (n_z / vol.shape[0],) + (1.0,) * (vol.ndim - 1)
    return ndi.zoom(vol, zoom, order=1, mode="nearest", grid_mode=True)


def to_model_z_grid(volume: np.ndarray, factor: float) -> np.ndarray:
    """Resample ``volume`` along z by ``factor`` (2.0 turns 1.0 um planes into 0.5 um planes)."""
    return resample_z(volume, max(1, round(volume.shape[0] * factor)))


def pad_z_to(volume: np.ndarray, n_z: int) -> tuple[np.ndarray, slice]:
    """Zero-pad axis 0 evenly to ``n_z`` planes; return the padded volume and the slice of its own planes.

    A stack resampled onto a coarser model grid can end up shallower than the model's patch, and
    the sliding window does not pad: the network then gets a depth its z downsampling cannot
    halve evenly. This pads the way MONAI's ``sliding_window_inference`` pads a volume smaller
    than its ROI (zeros -- the mean of the z-scored input -- split before and after).
    """
    short = n_z - volume.shape[0]
    if short <= 0:
        return volume, slice(None)
    before = short // 2
    padded = np.pad(volume, [(before, short - before)] + [(0, 0)] * (volume.ndim - 1))
    return padded, slice(before, before + volume.shape[0])


def row_voxel_z_um(row: Mapping[str, Any], where: str = "") -> float | None:
    """The ``voxel_z_um`` a file-list row's ``tiff_layout_json`` carries, or ``None``.

    A TIFF-folder row records its own voxel sizes there; it overrides the project's
    ``voxel_z_um`` for that row, so the label-free z factor must be computed from it.
    """
    raw = row.get("tiff_layout_json")
    if raw is None or (not isinstance(raw, str) and pd.isna(raw)) or not str(raw).strip():
        return None
    try:
        layout = json.loads(str(raw))
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid tiff_layout_json{f' for {where}' if where else ''}: {raw!r}") from exc
    value = layout.get("voxel_z_um") if isinstance(layout, dict) else None
    return None if value is None else float(value)


def params_with_rows_voxel_z_um(params: dict[str, Any], rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """``params`` with the one ``voxel_z_um`` the rows' TIFF layouts carry, for a shared label-free pool.

    Only when ``lf_model_voxel_z_um`` is set: without z resampling the rows' spacing plays no part in
    label-free prediction, so ``params`` comes back untouched and the rows are not read.

    Raises ``ValueError`` when the rows carry different spacings: one pool runs one z factor.
    """
    if not lf_z_resampling_requested(params):
        return params
    spacings = {z for z in (row_voxel_z_um(row) for row in rows) if z is not None}
    if not spacings:
        return params
    if len(spacings) > 1:
        raise ValueError(
            f"The rows of this run carry different voxel_z_um in tiff_layout_json ({sorted(spacings)}), and "
            f"label-free prediction for one source runs at one z spacing. Fix the file list so the rows agree, "
            f"or run the rows separately."
        )
    return {**params, "voxel_z_um": spacings.pop()}
