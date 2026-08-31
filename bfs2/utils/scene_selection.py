"""Helpers for filtering pipeline stages by the filelist `selected` column.

The Streamlit Load Data page persists per-row selection state in the
`dataset_paths` dataframe. Every downstream stage needs the same logic to
turn that dataframe into a set of scene-folder keys.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from bfs2.utils.path_utils import scene_stem

_TRUTHY_STRINGS = frozenset(("true", "1", "yes", "t", "y"))


def _path_stem(path_str: Any) -> str:
    """Scene-folder stem for a file-list ``path``, matching the extractor exactly.

    Delegates to :func:`bfs2.utils.path_utils.scene_stem`, the single source of
    truth shared with the preprocessing namer so "name the folder" and "predict
    the folder" can never drift.

    The scene-folder convention keeps the OME infix for LOCAL inputs:
    ``fused.ome.zarr`` extracts to ``fused.ome_S0`` (``Path.stem`` removes only
    the final ``.zarr``/``.tif`` suffix). URL inputs strip ``.ome`` to match the
    URL branch of ``raw_extraction.extract_scenes_to_tiff``. An earlier version
    stripped ``.ome`` unconditionally here, so local OME-Zarr/OME-TIFF rows
    produced keys like ``fused_S0`` that never matched the actual
    ``fused.ome_S0`` folders — every selected row was dropped and
    segmentation/tracking/features refused to run.
    """
    return scene_stem(path_str)


def coerce_bool_series(series: pd.Series) -> pd.Series:
    """Return ``series`` as bool dtype, parsing string values like
    ``"True"`` / ``"FALSE"`` / ``"yes"`` / ``"1"``.

    The naive ``series.fillna(False).astype(bool)`` idiom is wrong for
    string columns because ``bool("FALSE")`` is ``True`` in Python — every
    non-empty string is truthy. Externally-edited filelist CSVs exposed this
    by silently round-tripping every row to True after load.
    """
    if series.dtype == bool:
        return series.fillna(False)

    def _to_bool(v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if v is None:
            return False
        if isinstance(v, float) and pd.isna(v):
            return False
        if isinstance(v, (int, float)):
            return bool(v)
        return str(v).strip().lower() in _TRUTHY_STRINGS

    return series.map(_to_bool).astype(bool)


def get_selected_scene_keys(dataset_df: pd.DataFrame | None) -> set[str] | None:
    """Return scene-folder keys for rows where ``selected`` is truthy.

    The folder convention used across preprocessing/segmentation/tracking/
    features is ``{file_stem}_S{scene_index}`` — for example
    ``"3500007355_20250509_20X_Timelapse_S8"``, or ``"fused.ome_S0"`` for a
    local OME-Zarr (the ``.ome`` infix is retained for local inputs; see
    :func:`bfs2.utils.path_utils.scene_stem`). Both ``path`` and
    ``scene_index`` are required to disambiguate single-scene-per-file
    datasets (varied path, same scene_index) from multi-scene-per-file
    datasets (same path, varied scene_index).

    Returns
    -------
    set[str] | None
        ``None`` — filtering should be skipped (df is missing or doesn't
        carry the required columns); callers should process every scene.
        ``set()`` (empty) — the user explicitly deselected every row;
        callers should treat this as a hard stop, not "process all".
        non-empty set — the scene folder names to keep.
    """
    if dataset_df is None or len(dataset_df) == 0:
        return None
    required = {"path", "scene_index", "selected"}
    if not required.issubset(dataset_df.columns):
        return None

    selected_col = pd.Series(dataset_df["selected"])
    sel_mask = coerce_bool_series(selected_col)
    selected = dataset_df.loc[sel_mask]

    keys: set[str] = set()
    for _, row in selected.iterrows():
        path = row.get("path")
        si = row.get("scene_index")
        if path is None or (isinstance(path, float) and pd.isna(path)):
            continue
        if si is None or (isinstance(si, float) and pd.isna(si)):
            continue
        try:
            scene_index = int(si)
        except (TypeError, ValueError):
            continue
        stem = _path_stem(path)
        keys.add(f"{stem}_S{scene_index}")
    return keys


def persist_selection_to_csv(dataset_df: pd.DataFrame | None, csv_path: str | Path) -> bool:
    """Flush the in-memory selection dataframe to the file-list CSV.

    Preprocessing delegates per-scene filtering to the on-disk file-list CSV's
    ``selected`` column. The live ``dataset_paths`` table (updated by the Load
    Data checkboxes) is the source of truth, so it must be written to disk
    before a preprocessing run; otherwise an unsaved selection change is
    ignored and every scene is processed.

    Returns ``True`` if the CSV was written, ``False`` if the dataframe is
    missing/empty, lacks the required ``path``/``selected`` columns, or the
    write failed.
    """
    if dataset_df is None or len(dataset_df) == 0:
        return False
    if "selected" not in dataset_df.columns or "path" not in dataset_df.columns:
        return False
    try:
        dataset_df.to_csv(Path(csv_path), index=False)
        return True
    except OSError:
        return False


# Path column names a BFS file list or an FMS manifest may use, in the order
# `bfs batch` and the pipeline page resolve them (both carry their own inline
# copy of this order; this is the shared one for new callers).
PATH_COLUMN_CANDIDATES = ("scene_path", "path", "file_path", "input_path")


# Columns holding the VAST mount path (``/allen/...``). Preferred over any
# remote column: reading off the share beats streaming the same file from S3.
# ``File Path (Local VAST)`` is the FMS manifest's spelling of it, ``local_path``
# the one ``bfs2.tools.fms_barcode_filelist.PositionFile`` uses.
LOCAL_PATH_COLUMN_CANDIDATES = ("File Path (Local VAST)", "local_path")

# Remote-only column names, tried after the conventional ones. ``cloud_path`` is
# ``PositionFile``'s https:// URL.
REMOTE_PATH_COLUMN_CANDIDATES = ("cloud_path",)


def resolve_path_columns(columns: Any, override: str = "") -> list[str]:
    """Columns to read a row's input path from, fastest source first.

    An FMS manifest carries the same file twice: the VAST mount path and an S3
    URL. The share is far faster to read, but FMS leaves the local path empty for
    files whose content-store leaf never materialized on ``/allen``, so the
    choice belongs to the row, not the file -- the caller walks this list and
    takes the first value that row actually has. This mirrors
    ``fms_barcode_filelist``, which reads ``(local_path, cloud_path)`` in that
    same order.

    Args:
        columns: The frame's column names.
        override: A single column to use, bypassing the preference order, for
            pinning a run to one source regardless of what else is present.

    Returns:
        Every candidate column present, local ones first.

    Raises:
        ValueError: If ``override`` is absent, or no candidate column is.
    """
    available = list(columns)
    if override:
        if override not in available:
            raise ValueError(f"Column {override!r} not in the CSV. Found: {available}")
        return [override]

    ordered = [
        candidate
        for group in (LOCAL_PATH_COLUMN_CANDIDATES, PATH_COLUMN_CANDIDATES, REMOTE_PATH_COLUMN_CANDIDATES)
        for candidate in group
        if candidate in available
    ]
    if not ordered:
        every = (*LOCAL_PATH_COLUMN_CANDIDATES, *PATH_COLUMN_CANDIDATES, *REMOTE_PATH_COLUMN_CANDIDATES)
        raise ValueError(f"No path column found. Expected one of: {', '.join(every)}. Found: {available}")
    return ordered
