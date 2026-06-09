"""Helpers for filtering pipeline stages by the filelist `selected` column.

The Streamlit Load Data page persists per-row selection state in the
`dataset_paths` dataframe. Every downstream stage needs the same logic to
turn that dataframe into a set of scene-folder keys.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

_TRUTHY_STRINGS = frozenset(("true", "1", "yes", "t", "y"))


def _path_stem(path_str: Any) -> str:
    """Cross-platform file stem extraction matching preprocessing's folder naming.

    The filelist may come from Windows (UNC paths like
    ``\\\\allen\\programs\\...\\file.czi``) but be loaded on Linux/WSL,
    where ``pathlib.Path`` treats backslashes as part of the filename.
    Normalize both separators before stripping directories + extension.

    Double extensions need the OME infix stripped too: ``Path.stem`` of
    ``X.ome.zarr`` / ``X.ome.tif`` is ``X.ome`` (only the last suffix is
    removed), but preprocessing names scene folders ``{stem}_S{n}`` with the
    OME infix stripped (``raw_extraction`` uses ``get_path_stem(...).replace(
    ".ome", "")``). Without this, OME-Zarr/OME-TIFF rows produce keys like
    ``X.ome_S0`` that never match the actual ``X_S0`` scene folders, so every
    selected row is dropped and segmentation/tracking/features refuse to run.
    """
    stem = Path(str(path_str).replace("\\", "/")).stem
    return stem.replace(".ome", "")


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
    ``"3500007355_20250509_20X_Timelapse_S8"``. Both ``path`` and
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
