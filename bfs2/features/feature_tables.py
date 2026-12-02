"""Feature tables on disk: per-timepoint Parquet parts and the final tables, written in one pass.

``run_feature_extraction_pipeline`` held every fast-feature frame of every scene in memory
until the end, concatenated all scenes into one DataFrame to sort and write the final CSV,
then read that CSV back once per derived output (per-scene split, per-compartment
sidecars, the row count, and the API's CSV-to-Parquet conversion).

* :class:`FeaturePartStore` writes each timepoint's frame as soon as it arrives, through
  :class:`~bfs2.io.feature_writer.ParquetDatasetWriter`, partitioned by scene, compartment
  and timepoint. Parquet keeps dtypes and values exactly, so the per-scene assembly sees
  the frames it used to hold in memory.
* :func:`stream_final_tables` reads each per-scene CSV once and writes every requested
  output scene by scene, holding one scene at a time. It reproduces the old outputs
  exactly, including the value changes of their CSV round trips: pandas' default CSV float
  parser is not exact (about one value in five comes back one ulp off), so the final table
  is formatted from the re-read per-scene CSVs, and the split files, sidecars and Parquet
  output from a re-read of the final CSV text, as before. Column order and dtypes are the
  ones ``pd.concat`` of all scenes would give, computed from one probe row per scene.

The old final re-read inferred each column's type over the whole file; the streamed
re-read parses chunks, so text columns (any non-numeric value in any scene) are read with
``dtype=str`` and the other columns are cast to the whole-table dtype, which gives the
same types.
"""

from __future__ import annotations

import io
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from ..io.feature_writer import ParquetDatasetWriter
from ..utils.path_utils import safe_path_exists, win_safe_path

# Rows formatted and re-read at a time when writing the final tables.
_FINAL_CHUNK_ROWS = 100_000


class FeaturePartStore:
    """Per-timepoint feature frames as Parquet parts under ``root``.

    ``root`` is emptied on construction (parts of an interrupted run are stale) and
    removed by :meth:`close`.
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        if self.root.exists():
            shutil.rmtree(self.root)
        self._writer = ParquetDatasetWriter(self.root, partition_cols=["scene", "compartment", "timepoint"])
        self._parts: dict[tuple[int, str], list[tuple[int, Path | pd.DataFrame]]] = {}

    def add(self, scene_idx: int, scene_id: str, comp_label: str, timepoint: int, df: pd.DataFrame) -> None:
        """Store one task's frame (an empty frame stays in memory: Parquet would drop it)."""
        part: Path | pd.DataFrame = df
        if not df.empty:
            part = self._writer.write_chunk(
                df, {"scene": scene_id, "compartment": comp_label, "timepoint": int(timepoint)}
            )
        self._parts.setdefault((scene_idx, comp_label), []).append((int(timepoint), part))

    def frames(self, scene_idx: int, comp_label: str) -> list[pd.DataFrame]:
        """The stored frames of one scene and compartment, in timepoint order."""
        parts = sorted(self._parts.get((scene_idx, comp_label), []), key=lambda item: item[0])
        return [part if isinstance(part, pd.DataFrame) else pd.read_parquet(part) for _, part in parts]

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


class FinalTables(NamedTuple):
    """What :func:`stream_final_tables` wrote."""

    output_path: Path
    total_rows: int
    columns: list[str]
    per_scene_files: list[Path]
    per_compartment_files: list[Path]


def _probe_row(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column's first non-null value (NaN when all-null), dtypes kept.

    ``pd.concat`` decides the result's columns and dtypes from the inputs' dtypes and
    whether each input column is all-NA, so concatenating these probes gives the column
    order and dtypes of concatenating the full frames.
    """
    probe = df.iloc[:1].copy()
    for j, col in enumerate(df.columns):
        first = df[col].first_valid_index()
        if first is not None and pd.isna(probe[col].iloc[0]):
            probe.iat[0, j] = df[col].loc[first]  # in place: keeps the column's dtype
    return probe


def _text_columns(probes: pd.DataFrame) -> list[str]:
    """Columns a re-read of the final CSV keeps as text.

    ``read_csv`` infers a column's type over the whole file, so one non-numeric value
    anywhere makes every value in the column text; this checks every scene's probe.
    """
    cols = []
    for col in probes.columns:
        dtype = probes[col].dtype
        if not (pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)):
            continue
        if any(isinstance(v, str) for v in probes[col].dropna()):
            cols.append(col)
    return cols


def _csv_text(df: pd.DataFrame, header: bool) -> str:
    """``_write_feature_csv``'s formatting (non-finite values blanked, LF line endings)."""
    buf = io.StringIO()
    df.replace([np.inf, -np.inf], np.nan).to_csv(buf, index=False, header=header, lineterminator="\n")
    return buf.getvalue()


def _append_csv(df: pd.DataFrame, path: Path, started: bool) -> None:
    df.replace([np.inf, -np.inf], np.nan).to_csv(
        win_safe_path(path), index=False, header=not started, mode="a" if started else "w", lineterminator="\n"
    )


def stream_final_tables(
    scene_csvs: list[tuple[int, Path]],
    output_file: Path,
    *,
    on_lost_scenes: Callable[[list[str], list[str], int, int], None],
    cache_dir: Path,
    split_by_scene: bool,
    compartment_labels: list[str] | None,
    dual_nuclei: tuple[int, int] | None,
    output_format: str,
) -> FinalTables | None:
    """Write the final feature table and its derived outputs, one scene at a time.

    Parameters
    ----------
    scene_csvs : list of (scene_idx, path)
        The per-scene CSVs (rows of one scene each).
    on_lost_scenes : callable
        Called with ``(missing, unreadable, n_scenes, n_read)`` when any per-scene CSV is
        missing or unreadable; must raise (the refuse-to-ship-a-partial-table check).
    cache_dir : Path
        Scratch directory for the re-read scenes (removed afterwards).
    split_by_scene : bool
        Also write ``<stem>_<scene>.csv`` per scene.
    compartment_labels : list of str or None
        Also write ``<stem>_<label>.csv`` with each compartment's columns.
    dual_nuclei : (primary, secondary) channel indices or None
        Append the dual-nuclei ratio columns.
    output_format : str
        ``"parquet"`` writes ``<stem>.parquet`` (the content of ``pd.read_csv`` of the
        final CSV, as the API's conversion produced) instead of the CSV.

    Returns
    -------
    FinalTables, or None when two scenes share a scene id (their rows would interleave in
    the sort; the caller then combines in memory as before).
    """
    cache_dir = Path(cache_dir)
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True)
    try:
        # Pass 1: re-read every scene CSV once (the old round trip) and cache it exactly.
        cached: list[Path] = []
        probes: list[pd.DataFrame] = []
        missing: list[str] = []
        unreadable: list[str] = []
        for _, csv_path in sorted(scene_csvs, key=lambda item: item[0]):
            if not safe_path_exists(csv_path):
                missing.append(str(csv_path))
                continue
            try:
                df = pd.read_csv(win_safe_path(csv_path))
            except Exception as exc:  # noqa: BLE001 - reported below as a lost scene
                unreadable.append(f"{csv_path}: {type(exc).__name__}: {exc}")
                continue
            for col in ("object_id", "timepoint"):
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            path = cache_dir / f"scene_{len(cached):05d}.parquet"
            df.to_parquet(path, index=False)
            cached.append(path)
            probes.append(_probe_row(df))
            del df
        if missing or unreadable:
            on_lost_scenes(missing, unreadable, len(scene_csvs), len(cached))
        if not cached:
            return None
        merged = pd.concat(probes, ignore_index=True)
        columns = list(merged.columns)
        dtypes = merged.dtypes
        if "scene_id" not in columns or merged["scene_id"].duplicated().any():
            return None
        order = merged.sort_values("scene_id", kind="mergesort").index.tolist()
        sort_cols = [c for c in ("timepoint", "object_id") if c in columns]

        # A re-read of the final CSV text gives numeric and bool columns back as
        # themselves and text columns as text (blank everywhere: float64).
        text_cols = _text_columns(merged)
        stem = output_file.stem
        parquet_out = output_file.with_suffix(".parquet")
        write_csv = output_format != "parquet"
        if not write_csv and safe_path_exists(output_file):
            # The API's conversion overwrote and then deleted the CSV: none is left either way.
            Path(win_safe_path(output_file)).unlink()
        reread = split_by_scene or bool(compartment_labels) or not write_csv
        id_cols = [c for c in ("scene_id", "timepoint", "object_id", "track_id") if c in columns]
        per_scene_files: list[Path] = []
        sidecars: dict[str, tuple[Path, list[str]]] = {}
        sidecar_started: set[str] = set()
        parquet_writer = None
        header_line = ""
        final_columns: list[str] = columns
        total_rows = 0
        first_chunk = True

        try:
            for i in order:
                scene = pd.read_parquet(cached[i]).reindex(columns=columns).astype(dtypes)
                if sort_cols:
                    scene = scene.sort_values(sort_cols, ignore_index=True)
                if dual_nuclei is not None:
                    try:
                        from .dual_nuclei import append_dual_nuclei_ratio_features

                        append_dual_nuclei_ratio_features(scene, dual_nuclei[0], dual_nuclei[1])
                    except Exception as err:  # noqa: BLE001 - same handling as the in-memory path
                        sys.stderr.write(f"[warn] Dual nuclei derived features failed: {err}\n")
                final_columns = list(scene.columns)
                scene_name = None
                scene_path = None
                for start in range(0, len(scene), _FINAL_CHUNK_ROWS):
                    chunk = scene.iloc[start : start + _FINAL_CHUNK_ROWS]
                    has_header = first_chunk
                    text = _csv_text(chunk, header=has_header)
                    if has_header:
                        header_line = text.split("\n", 1)[0] + "\n"
                    if write_csv:
                        with open(win_safe_path(output_file), "w" if has_header else "a", newline="") as f:
                            f.write(text)
                    first_chunk = False
                    total_rows += len(chunk)
                    if not reread:
                        continue
                    back = pd.read_csv(
                        io.StringIO(text if has_header else header_line + text),
                        dtype={c: str for c in text_cols if c in final_columns},
                    )
                    for col in back.columns:
                        if col in dtypes.index and col not in text_cols and not _matches(back[col], dtypes[col]):
                            back[col] = back[col].astype(dtypes[col]) if not merged[col].isna().all() else back[col]
                    if not write_csv:
                        parquet_writer = _write_parquet(parquet_writer, back, parquet_out)
                    if split_by_scene:
                        if scene_name is None:
                            scene_name = back["scene_id"].iloc[0]
                            safe = re.sub(r'[<>:"/\\|?*]+', "_", str(scene_name)).strip(" .") or "scene"
                            scene_path = output_file.with_name(f"{stem}_{safe}.csv")
                            per_scene_files.append(scene_path)
                        _append_csv(back, scene_path, started=start > 0)
                    for label in compartment_labels or []:
                        if label not in sidecars:
                            comp_cols = [
                                c
                                for c in back.columns
                                if c not in id_cols and (c.endswith(f"_{label}") or f"_{label}_" in c)
                            ]
                            sidecars[label] = (output_file.with_name(f"{stem}_{label}.csv"), comp_cols)
                        path, comp_cols = sidecars[label]
                        if comp_cols:
                            _append_csv(back[id_cols + comp_cols], path, started=label in sidecar_started)
                            sidecar_started.add(label)
                if split_by_scene and scene_path is not None:
                    sys.stderr.write(f"[info] Split scene '{scene_name}': {len(scene)} rows -> {scene_path.name}\n")
                del scene
        finally:
            if parquet_writer is not None:
                parquet_writer.close()

        per_compartment_files = []
        for label in sorted(compartment_labels or []):
            if label in sidecar_started:
                path, comp_cols = sidecars[label]
                per_compartment_files.append(path)
                sys.stderr.write(
                    f"[info] Separate compartment table '{label}': {len(comp_cols)} feature cols -> {path.name}\n"
                )
        return FinalTables(
            output_path=output_file if write_csv else parquet_out,
            total_rows=total_rows,
            columns=final_columns,
            per_scene_files=per_scene_files,
            per_compartment_files=per_compartment_files,
        )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def _matches(series: pd.Series, dtype) -> bool:
    return series.dtype == dtype


def _write_parquet(writer, frame: pd.DataFrame, path: Path):
    """Append ``frame`` to the Parquet file at ``path`` (opened on the first call)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(frame, preserve_index=False)
    if writer is None:
        # A column blank throughout the first chunk has Arrow type null; widen it so
        # later chunks with values can be appended.
        fields = [pa.field(f.name, pa.string() if f.type == pa.null() else f.type, nullable=True) for f in table.schema]
        schema = pa.schema(fields, metadata=table.schema.metadata)
        writer = pq.ParquetWriter(win_safe_path(path), schema)
    writer.write_table(table.cast(writer.schema))
    return writer
