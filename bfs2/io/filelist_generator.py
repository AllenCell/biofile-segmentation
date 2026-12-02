"""Headless filelist CSV generation from raw inputs.

Provides two entry points for ``bfs run``:

* :func:`generate_filelist_from_single_path` — start from one multi-scene
  CZI/ND2 file; emit one row per scene.
* :func:`generate_filelist_from_paths_csv` — start from a sparse "skeleton"
  CSV listing one or more files in a ``path`` column; expand each file into
  its per-scene rows. Any non-empty cells in the input CSV are honored;
  everything else is filled in.

Both modes optionally compute 3D bounding-box crop coordinates per selected
scene (when ``crop_params.crop_enabled`` is True), mirroring what the
Streamlit GUI does on the "Load Data" page so the resulting CSV is
byte-compatible with what ``bfs batch`` already consumes.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfs2.config.parameter_schema import CropParameters
from bfs2.io.metadata_extractor import extract_metadata
from bfs2.io.plate_metadata import PLATE_COLUMNS, file_plate_values
from bfs2.io.scene_resolver import resolve_selected_scenes
from bfs2.preprocessing.crop import calculate_test_crop_coords
from bfs2.utils.path_utils import win_safe_path

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public schema (must match bfs2/ui/streamlit_app/pages/load_data.py:2440)
# ---------------------------------------------------------------------------

CSV_COLUMN_ORDER: list[str] = [
    "path",
    "br_path",
    "scene_index",
    "valid",
    "selected",
    "scenes",
    "tp_start",
    "tp_end",
    "channels",
    "crop_z_min",
    "crop_z_max",
    "crop_y_min",
    "crop_y_max",
    "crop_x_min",
    "crop_x_max",
    # Per-row override for folder-of-TIFs inputs: JSON-serialized TiffFolderLayout.
    # Blank for ND2/CZI/zarr rows.
    "tiff_layout_json",
    # Per-row bead calibration stack path (channel-alignment source); blank when
    # the dataset has no beads block.
    "bead_path",
    # Plate position of the scene (bfs2.io.plate_metadata); blank outside plate screens.
    *PLATE_COLUMNS,
]

_CROP_COLUMNS: tuple[str, ...] = (
    "crop_z_min",
    "crop_z_max",
    "crop_y_min",
    "crop_y_max",
    "crop_x_min",
    "crop_x_max",
)


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


@dataclass
class FilelistInputRow:
    """One row of the input skeleton CSV (or a single synthesized row in --path mode).

    Cells from the input CSV that were empty (``""`` / ``NaN`` / missing column)
    map to ``None`` here. Downstream resolution falls back to CLI flags before
    using built-in defaults.
    """

    path: str
    br_path: str | None = None
    tp_start: int | None = None
    tp_end: int | None = None
    channels: str | None = None
    pre_selected: bool | None = None
    crop_coords: tuple[int, int, int, int, int, int] | None = None
    tiff_layout_json: str | None = None  # serialized TiffFolderLayout for folder-of-TIFs rows
    # Metadata_* plate columns given in the skeleton; copied onto every scene row of the file.
    plate_metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class FilelistGenerationResult:
    csv_path: Path
    dataframe: pd.DataFrame
    n_input_files: int
    n_total_scenes: int
    n_selected_scenes: int
    n_crop_computed: int
    n_crop_failed: int
    crop_errors: list[tuple[str, int, str]] = field(default_factory=list)


ProgressCallback = Callable[[int, int, str], None]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _is_blank(value: Any) -> bool:
    """True for ``None``, ``NaN``, ``pd.NA`` (a blank ``string``-dtype cell), or empty/whitespace-only strings."""
    if value is None or value is pd.NA:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _coerce_int_or_none(value: Any) -> int | None:
    if _is_blank(value):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _coerce_str_or_none(value: Any) -> str | None:
    """Stringify a CSV cell.

    Mirrors the per-row coercion in ``BFS2CLI.batch`` (cli.py:1677): integer-valued
    floats become ``"5"`` rather than ``"5.0"`` since pandas reads numeric columns
    as float64 by default.
    """
    if _is_blank(value):
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _coerce_bool_or_none(value: Any) -> bool | None:
    if _is_blank(value):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ("true", "1", "yes", "t", "y")


def _coerce_crop_coords(row: dict[str, Any]) -> tuple[int, int, int, int, int, int] | None:
    """Return the 6-tuple if every crop column has a valid value, else None."""
    coords: list[int] = []
    for col in _CROP_COLUMNS:
        val = row.get(col)
        if _is_blank(val) or val is None:
            return None
        try:
            coords.append(int(float(val)))
        except (TypeError, ValueError):
            return None
    return (coords[0], coords[1], coords[2], coords[3], coords[4], coords[5])


def _close_scene_loader_cache(cache: dict[str, Any]) -> None:
    """Close any readers/handles cached by :func:`_load_zstack_for_scene` (I14)."""
    reader = cache.pop("nd2_reader", None)
    if reader is not None:
        try:
            reader.close()
        except Exception:  # noqa: BLE001
            pass
    czi = cache.pop("czi_reader", None)
    if czi is not None:
        try:
            czi.close()
        except Exception:  # noqa: BLE001
            pass
    cache.pop("tiff_df", None)


def _load_zstack_for_scene(
    file_path: str,
    scene_idx: int,
    *,
    timepoint: int,
    channel: int,
    tiff_layout: Any = None,
    cache: dict[str, Any] | None = None,
) -> np.ndarray | None:
    """Load a 3D Z-stack (Z, Y, X) for crop computation. Returns ``None`` on error.

    Routes by input type:
      * ``.nd2``  → ``RemoteND2Reader.read_zstack``
      * ``.czi``  → ``czi_reader.CZIReader`` (handles non-zero scene indices)
      * folder of TIFs → ``tiff_folder.load_zstack_from_tiff_folder``
      * other files → ``bioio.BioImage`` with ``get_image_dask_data("ZYX", T=, C=)``

    When ``cache`` is provided (one dict per input file), the reader / folder
    scan is created once and reused for every scene of that file instead of
    being rebuilt per scene, and the CZI file handle is closed when the caller
    invokes :func:`_close_scene_loader_cache` (code-review findings I14/I20).
    """
    from bfs2.io.remote_file_utils import get_file_extension

    # TIFF folder branch first — no bioio import required.
    if Path(file_path).is_dir():
        from bfs2.io.tiff_folder import (
            TiffFolderLayout,
            load_zstack_from_tiff_folder,
            resolve_absolute_timepoint,
            scan_tiff_folder,
        )

        layout = tiff_layout if tiff_layout is not None else TiffFolderLayout()
        # ``timepoint`` is 0-based here (crop_params.crop_timepoint defaults to
        # 0). It used to be passed straight through as the absolute filename
        # ``T``, which only lines up when the filenames themselves start at 0:
        # a ``T001..`` folder looked for a non-existent T=0, and a stitched
        # ``TP100..TP299`` series matched nothing at all. Map it instead.
        try:
            df = cache.get("tiff_df") if cache is not None else None
            if df is None:
                # Scan the folder once per file and reuse for every scene (I20).
                df = scan_tiff_folder(Path(file_path), layout)
                if cache is not None:
                    cache["tiff_df"] = df
            return load_zstack_from_tiff_folder(
                Path(file_path),
                scene_idx=scene_idx,
                t=resolve_absolute_timepoint(df, scene_idx, int(timepoint) + 1),
                c=channel,
                layout=layout,
                df=df,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("TIFF-folder z-stack load failed (%s scene %d): %s", file_path, scene_idx, exc)
            return None

    ext = get_file_extension(file_path)

    if ext == "nd2":
        try:
            from bfs2.io.remote_file_utils import RemoteND2Reader

            if cache is not None:
                # One reader per file, reused across scenes; closed by
                # _close_scene_loader_cache (I14).
                reader = cache.get("nd2_reader")
                if reader is None:
                    reader = RemoteND2Reader(file_path)
                    cache["nd2_reader"] = reader
                return reader.read_zstack(t=timepoint, c=channel, s=scene_idx)
            with RemoteND2Reader(file_path) as reader:
                return reader.read_zstack(t=timepoint, c=channel, s=scene_idx)
        except Exception as exc:  # noqa: BLE001 — surface any reader error as None
            logger.warning("ND2 z-stack load failed (%s scene %d): %s", file_path, scene_idx, exc)
            return None

    if ext == "czi":
        try:
            from bfs2.io.czi_reader import CZIReader

            czi = cache.get("czi_reader") if cache is not None else None
            if czi is not None:
                return czi.read_zstack(t=timepoint, c=channel, s=scene_idx)
            if cache is not None:
                # One reader per file, reused across scenes; closed by
                # _close_scene_loader_cache (I14).
                czi = CZIReader(file_path)
                cache["czi_reader"] = czi
                return czi.read_zstack(t=timepoint, c=channel, s=scene_idx)
            with CZIReader(file_path) as czi:
                return czi.read_zstack(t=timepoint, c=channel, s=scene_idx)
        except Exception as exc:  # noqa: BLE001
            logger.warning("CZI z-stack load failed (%s scene %d): %s", file_path, scene_idx, exc)
            return None

    try:
        from bioio import BioImage

        bio = BioImage(file_path)
        if scene_idx > 0:
            bio.set_scene(scene_idx)
        return bio.get_image_dask_data("ZYX", T=timepoint, C=channel).compute()
    except Exception as exc:  # noqa: BLE001
        logger.warning("BioImage z-stack load failed (%s scene %d): %s", file_path, scene_idx, exc)
        return None


def _compute_crop_for_scene(
    volume: np.ndarray,
    crop_params: CropParameters,
) -> tuple[int, int, int, int, int, int]:
    """Thin wrapper that converts ``CropParameters`` → legacy dict and computes coords.

    Returns the stop-exclusive 6-tuple ``(z_min, z_max, y_min, y_max, x_min, x_max)``.
    """
    result = calculate_test_crop_coords(
        volume,
        crop_percentage=crop_params.crop_percentage,
        crop_xy_only=crop_params.crop_xy_only,
        params=crop_params.to_legacy_dict(),
    )
    coords = result[0]
    return (
        int(coords[0]),
        int(coords[1]),
        int(coords[2]),
        int(coords[3]),
        int(coords[4]),
        int(coords[5]),
    )


def _layout_to_json(layout: Any) -> str | None:
    """Serialize a ``TiffFolderLayout`` to JSON for the CSV column."""
    if layout is None:
        return None
    import json
    from dataclasses import asdict

    return json.dumps(asdict(layout))


def _layout_from_json(value: Any) -> Any:
    """Inverse of :func:`_layout_to_json`. Returns ``None`` for blank cells.

    Raises ``ValueError`` when ``value`` is non-blank but cannot be parsed —
    silently falling back to a default layout would let preprocessing
    interpret the same TIFF folder under a different regex/layout than the
    filelist was generated for.
    """
    if _is_blank(value):
        return None
    import json

    from bfs2.io.tiff_folder import TiffFolderLayout

    try:
        data = json.loads(str(value))
        return TiffFolderLayout(**data)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Invalid value in column 'tiff_layout_json': {value!r}. "
            "Fix the JSON for this row or leave the column blank to use the CLI default."
        ) from exc


def _read_skeleton_csv(paths_csv: Path) -> list[FilelistInputRow]:
    """Parse a sparse skeleton CSV into ``FilelistInputRow`` instances.

    Required column: ``path``. Other columns optional; empty cells map to ``None``.
    """
    # Plate columns as text: a barcode 0012345 read as a number loses its zeros.
    df = pd.read_csv(paths_csv, dtype=dict.fromkeys(PLATE_COLUMNS, "string"))
    if "path" not in df.columns:
        raise ValueError(
            f"Skeleton CSV {paths_csv} is missing required 'path' column. Found columns: {list(df.columns)}"
        )

    rows: list[FilelistInputRow] = []
    for _, raw in df.iterrows():
        path = _coerce_str_or_none(raw.get("path"))
        if path is None:
            continue
        rows.append(
            FilelistInputRow(
                path=path,
                br_path=_coerce_str_or_none(raw.get("br_path")),
                tp_start=_coerce_int_or_none(raw.get("tp_start")),
                tp_end=_coerce_int_or_none(raw.get("tp_end")),
                channels=_coerce_str_or_none(raw.get("channels")),
                pre_selected=_coerce_bool_or_none(raw.get("selected")),
                crop_coords=_coerce_crop_coords(raw.to_dict()),
                tiff_layout_json=_coerce_str_or_none(raw.get("tiff_layout_json")),
                plate_metadata={
                    col: value for col in PLATE_COLUMNS if (value := _coerce_str_or_none(raw.get(col))) is not None
                },
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Core expander
# ---------------------------------------------------------------------------


def _expand_single_file(
    file_row: FilelistInputRow,
    *,
    selected: str | Iterable[str | int] | None,
    crop_params: CropParameters | None,
    cli_br_path: str | None,
    cli_tp_start: int | None,
    cli_tp_end: int | None,
    cli_channels: str,
    progress_callback: ProgressCallback | None = None,
    tiff_layout: Any = None,
) -> tuple[list[dict[str, Any]], list[tuple[str, int, str]]]:
    """Expand one input file row into per-scene row dicts.

    Resolution order for each field is: input row value → CLI fallback → built-in default.
    Crop is computed only when (a) ``crop_params.crop_enabled`` is True, (b) the scene
    is selected, and (c) the input row didn't already supply all 6 ``crop_*`` values.
    """
    file_path = file_row.path
    if not Path(file_path).exists() and "://" not in file_path:
        raise FileNotFoundError(f"Input file not found: {file_path}")

    # Per-row layout overrides the caller-supplied default.
    row_layout = _layout_from_json(file_row.tiff_layout_json)
    effective_layout = row_layout if row_layout is not None else tiff_layout

    meta = extract_metadata(file_path, tiff_layout=effective_layout)
    n_scenes = meta.n_scenes
    scene_names = list(meta.scene_names) if meta.scene_names else [f"Scene {i}" for i in range(n_scenes)]

    # A skeleton CSV row marked selected=False short-circuits scene selection
    # for that file regardless of --selected. Default (None) is "selected".
    # Skip resolve_selected_scenes entirely for deselected files so --selected
    # name tokens that don't appear in this file's scene_names don't error.
    file_selected = True if file_row.pre_selected is None else file_row.pre_selected
    selected_indices = (
        set(resolve_selected_scenes(selected, n_scenes=n_scenes, scene_names=scene_names)) if file_selected else set()
    )

    br_path_value = file_row.br_path if file_row.br_path is not None else (cli_br_path or "")
    tp_start_value = file_row.tp_start if file_row.tp_start is not None else cli_tp_start
    tp_end_value = file_row.tp_end if file_row.tp_end is not None else cli_tp_end
    channels_value = file_row.channels if file_row.channels is not None else cli_channels

    crop_enabled = bool(crop_params and crop_params.crop_enabled)
    pre_supplied_coords = file_row.crop_coords

    rows: list[dict[str, Any]] = []
    crop_errors: list[tuple[str, int, str]] = []
    plate_values = file_plate_values(file_row.plate_metadata, n_scenes, file_path)

    # One reader / folder scan per file, shared across all scenes (I14/I20).
    loader_cache: dict[str, Any] = {}
    try:
        for scene_idx in range(n_scenes):
            scene_label = scene_names[scene_idx] if scene_idx < len(scene_names) else f"Scene {scene_idx}"
            is_selected = file_selected and scene_idx in selected_indices

            coords: tuple[int, int, int, int, int, int] | None = None
            if pre_supplied_coords is not None:
                coords = pre_supplied_coords
            elif crop_enabled and is_selected and crop_params is not None:
                if progress_callback is not None:
                    progress_callback(scene_idx, n_scenes, f"Computing crop for {scene_label}")
                volume = _load_zstack_for_scene(
                    file_path,
                    scene_idx,
                    timepoint=int(crop_params.crop_timepoint or 0),
                    channel=int(crop_params.crop_roi_channel or 0),
                    tiff_layout=effective_layout,
                    cache=loader_cache,
                )
                if volume is None:
                    crop_errors.append((file_path, scene_idx, "z-stack load failed"))
                else:
                    try:
                        coords = _compute_crop_for_scene(volume, crop_params)
                    except Exception as exc:  # noqa: BLE001
                        crop_errors.append((file_path, scene_idx, str(exc)))

            rows.append(
                {
                    "path": file_path,
                    "br_path": br_path_value,
                    "scene_index": scene_idx,
                    "valid": True,
                    "selected": is_selected,
                    "scenes": scene_label,
                    "tp_start": tp_start_value if tp_start_value is not None else "",
                    "tp_end": tp_end_value if tp_end_value is not None else "",
                    "channels": channels_value,
                    "crop_z_min": coords[0] if coords else pd.NA,
                    "crop_z_max": coords[1] if coords else pd.NA,
                    "crop_y_min": coords[2] if coords else pd.NA,
                    "crop_y_max": coords[3] if coords else pd.NA,
                    "crop_x_min": coords[4] if coords else pd.NA,
                    "crop_x_max": coords[5] if coords else pd.NA,
                    "tiff_layout_json": _layout_to_json(effective_layout),
                    **plate_values,
                }
            )
    finally:
        _close_scene_loader_cache(loader_cache)

    return rows, crop_errors


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _build_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    # Ensure GUI column order; missing columns get added with NA.
    df = df.reindex(columns=list(CSV_COLUMN_ORDER))
    for col in (*_CROP_COLUMNS, "scene_index"):
        df[col] = df[col].astype("Int64")
    return df


def _resolve_output_path(output_dir: str | Path, csv_filename: str | None) -> Path:
    paths_csv_dir = Path(output_dir) / "paths_csv"
    paths_csv_dir.mkdir(parents=True, exist_ok=True)
    if csv_filename:
        return paths_csv_dir / csv_filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return paths_csv_dir / f"file_list_{timestamp}.csv"


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def generate_filelist_from_single_path(
    *,
    path: str | Path,
    output_dir: str | Path,
    selected: str | Iterable[str | int] | None = None,
    br_path: str | Path | None = None,
    crop_params: CropParameters | None = None,
    tp_start: int | None = None,
    tp_end: int | None = None,
    channels: str = "all",
    csv_filename: str | None = None,
    progress_callback: ProgressCallback | None = None,
    tiff_layout: Any = None,
) -> FilelistGenerationResult:
    """Build a GUI-compatible filelist CSV from one multi-scene file.

    Mode A. See module docstring for the broader picture.

    Parameters
    ----------
    tiff_layout : TiffFolderLayout, optional
        Layout override used when ``path`` is a folder of TIFs. See
        ``bfs2.io.tiff_folder``. Ignored for ND2/CZI/zarr inputs.
    """
    path_str = str(path)
    if not Path(path_str).exists() and "://" not in path_str:
        raise FileNotFoundError(f"Input file not found: {path_str}")

    file_row = FilelistInputRow(
        path=path_str,
        br_path=str(br_path) if br_path else None,
        tiff_layout_json=_layout_to_json(tiff_layout),
    )
    rows, crop_errors = _expand_single_file(
        file_row,
        selected=selected,
        crop_params=crop_params,
        cli_br_path=str(br_path) if br_path else None,
        cli_tp_start=tp_start,
        cli_tp_end=tp_end,
        cli_channels=channels,
        progress_callback=progress_callback,
        tiff_layout=tiff_layout,
    )

    df = _build_dataframe(rows)
    csv_path = _resolve_output_path(output_dir, csv_filename)
    df.to_csv(win_safe_path(csv_path), index=False)

    return FilelistGenerationResult(
        csv_path=csv_path,
        dataframe=df,
        n_input_files=1,
        n_total_scenes=len(rows),
        n_selected_scenes=int(df["selected"].sum()),
        n_crop_computed=int(df["crop_z_min"].notna().sum()),
        n_crop_failed=len(crop_errors),
        crop_errors=crop_errors,
    )


def generate_filelist_from_paths_csv(
    *,
    paths_csv: str | Path,
    output_dir: str | Path,
    selected: str | Iterable[str | int] | None = None,
    br_path: str | Path | None = None,
    crop_params: CropParameters | None = None,
    tp_start: int | None = None,
    tp_end: int | None = None,
    channels: str = "all",
    csv_filename: str | None = None,
    progress_callback: ProgressCallback | None = None,
    tiff_layout: Any = None,
) -> FilelistGenerationResult:
    """Read sparse skeleton CSV; for each path expand into per-scene rows.

    Mode B. See module docstring. Per-row values from the input CSV take precedence
    over CLI fallbacks; pre-supplied 6-tuple ``crop_*`` values short-circuit crop
    recomputation for that file.
    """
    skeleton_path = Path(paths_csv)
    if not skeleton_path.exists():
        raise FileNotFoundError(f"Skeleton CSV not found: {paths_csv}")

    input_rows = _read_skeleton_csv(skeleton_path)
    if not input_rows:
        raise ValueError(f"Skeleton CSV {paths_csv} has no usable rows (empty 'path' column?)")

    cli_br = str(br_path) if br_path else None

    all_rows: list[dict[str, Any]] = []
    all_errors: list[tuple[str, int, str]] = []
    skipped_files: list[str] = []

    for file_row in input_rows:
        try:
            rows, errors = _expand_single_file(
                file_row,
                selected=selected,
                crop_params=crop_params,
                cli_br_path=cli_br,
                cli_tp_start=tp_start,
                cli_tp_end=tp_end,
                cli_channels=channels,
                progress_callback=progress_callback,
                tiff_layout=tiff_layout,
            )
        except FileNotFoundError as exc:
            logger.warning("Skipping missing input: %s", exc)
            skipped_files.append(file_row.path)
            continue

        all_rows.extend(rows)
        all_errors.extend(errors)

    if not all_rows:
        raise ValueError(f"All files in skeleton CSV were skipped (none readable). Missing: {skipped_files}")

    df = _build_dataframe(all_rows)
    csv_path = _resolve_output_path(output_dir, csv_filename)
    df.to_csv(win_safe_path(csv_path), index=False)

    return FilelistGenerationResult(
        csv_path=csv_path,
        dataframe=df,
        n_input_files=len(input_rows) - len(skipped_files),
        n_total_scenes=len(all_rows),
        n_selected_scenes=int(df["selected"].sum()),
        n_crop_computed=int(df["crop_z_min"].notna().sum()),
        n_crop_failed=len(all_errors),
        crop_errors=all_errors,
    )
