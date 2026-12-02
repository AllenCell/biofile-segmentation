"""What a run produced, read for the assistant: track counts, plugin results and any table.

``bfs_summarize_outputs`` counts the tracks in each ``tracking_data.json`` and reports each plugin's
``manifest.json`` with its tables; ``bfs_read_table`` reads one table in the project. Everything here
only reads, and bounds what it returns: a lineage JSON can be tens of MB and a table millions of rows.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

#: tracking_data.json files counted per summary; a lattice one is tens of MB and takes about a second.
MAX_TRACKING_FILES = 10
#: Tables summarized per plugin; a plugin writing one table per scene can list hundreds.
MAX_PLUGIN_TABLES = 10
#: The largest plugin table a summary loads; bfs_read_table reads bigger ones on request.
MAX_SUMMARY_TABLE_BYTES = 64 * 1024 * 1024
#: The largest table bfs_read_table loads.
MAX_TABLE_BYTES = 256 * 1024 * 1024
#: A text column with at most this many distinct values gets its value counts (predicted_class, say).
MAX_DISTINCT_VALUES = 10
#: Columns given value counts per table, and the JSON characters one column's counts may take (a column
#: of a few long texts is left out, named in value_counts_omitted, rather than cut and merged).
MAX_COUNTED_COLUMNS = 20
MAX_COUNTS_CHARS = 1000
#: A plugin summary longer than this (JSON characters) keeps only the single values that fit, and the
#: names of the entries left out within the last OMITTED_NAMES_CHARS of it; value_counts_omitted names
#: the columns it leaves out within OMITTED_NAMES_CHARS too. Each says how many more names there are.
MAX_PLUGIN_SUMMARY_CHARS = 4000
OMITTED_NAMES_CHARS = 600
#: Most rows and column names bfs_read_table returns, and the JSON characters its rows may take.
MAX_READ_ROWS = 200
MAX_LISTED_COLUMNS = 300
MAX_ROWS_CHARS = 12000
TABLE_SUFFIXES = (".csv", ".tsv", ".parquet")


def tracking_counts(path: Path) -> dict[str, int]:
    """Count one ``tracking_data.json``: tracks, distinct timepoints (frames), tracks present at every
    one of them, tracks with a parent (a detection with a ``parent_id``: daughters of a division) and
    dividing tracks (a detection with ``children_ids``)."""
    with open(path, encoding="utf-8") as fh:
        tracks = json.load(fh).get("tracks") or {}
    times: list[set[int]] = []
    with_parent = dividing = 0
    for detections in tracks.values():
        times.append({int(d["timepoint"]) for d in detections if d.get("timepoint") is not None})
        with_parent += any(d.get("parent_id") is not None for d in detections)
        dividing += any(d.get("children_ids") for d in detections)
    frames = set().union(*times)
    return {
        "tracks": len(tracks),
        "frames": len(frames),
        "spanning_all_frames": sum(1 for t in times if frames and len(t) == len(frames)),
        "with_parent": with_parent,
        "dividing": dividing,
    }


def tracking_summary(root: Path) -> dict[str, Any]:
    """Counts of each ``tracking_data.json`` under ``root/tracked`` (the first :data:`MAX_TRACKING_FILES`
    by path), each with its path relative to ``root``, plus a note when some were not counted."""
    tracked = root / "tracked"
    files = sorted(tracked.rglob("tracking_data.json")) if tracked.is_dir() else []
    runs = []
    for path in files[:MAX_TRACKING_FILES]:
        entry: dict[str, Any] = {"path": path.relative_to(root).as_posix()}
        try:
            entry.update(tracking_counts(path))
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
        runs.append(entry)
    summary: dict[str, Any] = {"tracking": runs}
    if len(files) > MAX_TRACKING_FILES:
        summary["tracking_note"] = (
            f"{len(files)} tracking_data.json files; counted the first {MAX_TRACKING_FILES} by path, the other "
            f"{len(files) - MAX_TRACKING_FILES} are not counted here."
        )
    return summary


def load_table(path: Path) -> pd.DataFrame:
    """A CSV, TSV or Parquet table, refused by suffix before anything is read."""
    suffix = path.suffix.lower()
    if suffix not in TABLE_SUFFIXES:
        raise ValueError(f"{path.name} is not a table this reads; use a {', '.join(TABLE_SUFFIXES)} file.")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",", low_memory=False)


def value_counts(table: pd.DataFrame) -> tuple[dict[str, dict[str, int]], dict[str, int], list[str]]:
    """Per text (or true/false) column with at most :data:`MAX_DISTINCT_VALUES` distinct values, each
    value's row count; at most :data:`MAX_COUNTED_COLUMNS` columns. Also each counted column's missing
    values, counted apart because no key could tell them from a text such as ``"<missing>"``, and the
    columns left out because their counts would take over :data:`MAX_COUNTS_CHARS`."""
    counts: dict[str, dict[str, int]] = {}
    missing: dict[str, int] = {}
    omitted: list[str] = []
    for name in table.columns:
        column = table[name]
        if pd.api.types.is_datetime64_any_dtype(column) or (
            pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
        ):
            continue
        if column.nunique(dropna=True) > MAX_DISTINCT_VALUES:
            continue
        column_counts = {str(value): int(n) for value, n in column.value_counts(dropna=True).items()}
        if len(json.dumps(column_counts)) > MAX_COUNTS_CHARS:
            omitted.append(str(name))
            continue
        counts[str(name)] = column_counts
        if n_missing := int(column.isna().sum()):
            missing[str(name)] = n_missing
        if len(counts) == MAX_COUNTED_COLUMNS:
            break
    return counts, missing, omitted


def _names_within(names: list[str], chars: int) -> tuple[list[str], int]:
    """The first of ``names`` whose JSON list fits in ``chars`` characters, and how many are left out."""
    kept: list[str] = []
    for name in names:
        if len(json.dumps([*kept, name])) > chars:
            break
        kept.append(name)
    return kept, len(names) - len(kept)


def _with_counts(entry: dict[str, Any], table: pd.DataFrame) -> dict[str, Any]:
    counts, missing, omitted = value_counts(table)
    out = {**entry, "value_counts": counts}
    if missing:
        out["missing_value_counts"] = missing
    if omitted:
        out["value_counts_omitted"], more = _names_within(omitted, OMITTED_NAMES_CHARS)
        if more:
            out["value_counts_omitted_more"] = more
    return out


def _plugin_table(root: Path, plugin_dir: Path, artifact: dict[str, Any]) -> dict[str, Any]:
    listed = str(artifact.get("path", ""))
    path = (plugin_dir / listed).resolve()
    if not path.is_relative_to(plugin_dir.resolve()):
        return {"path": listed, "error": "listed outside the plugin's folder; not read."}
    entry: dict[str, Any] = {"path": (plugin_dir.relative_to(root) / path.relative_to(plugin_dir.resolve())).as_posix()}
    if not path.is_file():
        return {**entry, "error": "listed in the manifest but missing on disk."}
    size = path.stat().st_size
    if path.suffix.lower() not in TABLE_SUFFIXES:
        return {**entry, "size_bytes": size, "note": f"not a {', '.join(TABLE_SUFFIXES)} table; not read."}
    if size > MAX_SUMMARY_TABLE_BYTES:
        return {**entry, "size_bytes": size, "note": "too large to count here; read it with bfs_read_table."}
    try:
        table = load_table(path)
    except (OSError, ValueError, ImportError) as exc:
        return {**entry, "error": f"{type(exc).__name__}: {exc}"}
    return _with_counts({**entry, "rows": len(table), "columns": len(table.columns)}, table)


def _bounded_summary(summary: Any) -> Any:
    """A plugin's ``summary`` as written or, when longer than :data:`MAX_PLUGIN_SUMMARY_CHARS`, the
    single values that fit in it, with the names of the entries left out (as many as fit in
    :data:`OMITTED_NAMES_CHARS`, and how many more there are)."""
    size = len(json.dumps(summary, default=str))
    if size <= MAX_PLUGIN_SUMMARY_CHARS:
        return summary
    if not isinstance(summary, dict):
        return {"omitted": [f"a {type(summary).__name__} of {size} characters"]}
    kept: dict[str, Any] = {}
    omitted: list[str] = []
    used = 2
    for key, value in summary.items():
        cost = len(json.dumps({key: value}, default=str))
        if isinstance(value, (dict, list)) or used + cost > MAX_PLUGIN_SUMMARY_CHARS - OMITTED_NAMES_CHARS:
            omitted.append(str(key))
            continue
        kept[key] = value
        used += cost
    # The 60 characters held back cover the keys and the omitted_more count.
    names, more = _names_within(omitted, OMITTED_NAMES_CHARS - 60)
    bounded = {**kept, "omitted": names}
    if more:
        bounded["omitted_more"] = more
    return bounded


def _manifest_tables(manifest: Any) -> list[dict[str, Any]]:
    """A plugin manifest's ``artifacts.tables``; a ValueError when the JSON is not shaped as a plugin
    writes it, so that plugin is reported as unreadable instead of the error ending the whole summary."""
    if not isinstance(manifest, dict):
        raise ValueError(f"the manifest holds a {type(manifest).__name__}, not a JSON object.")
    artifacts = manifest.get("artifacts") or {}
    tables = (artifacts.get("tables") or []) if isinstance(artifacts, dict) else None
    if not isinstance(tables, list) or not all(isinstance(t, dict) for t in tables):
        raise ValueError('the manifest\'s "artifacts" is not {"tables": [{"path": ...}, ...]}, as a plugin writes it.')
    return tables


def plugin_summaries(root: Path) -> list[dict[str, Any]]:
    """Each ``root/plugin_output/<plugin>/manifest.json``: plugin_id, success, error_message, its summary
    and its tables (the first :data:`MAX_PLUGIN_TABLES`) with row and column counts and value counts."""
    base = root / "plugin_output"
    plugins = []
    for manifest_path in sorted(base.glob("*/manifest.json")) if base.is_dir() else []:
        entry: dict[str, Any] = {"manifest": manifest_path.relative_to(root).as_posix()}
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            tables = _manifest_tables(manifest)
        except (OSError, ValueError) as exc:
            plugins.append({**entry, "error": f"{type(exc).__name__}: {exc}"})
            continue
        entry.update(
            plugin_id=manifest.get("plugin_id", manifest_path.parent.name),
            success=manifest.get("success"),
            error_message=manifest.get("error_message"),
            summary=_bounded_summary(manifest.get("summary") or {}),
            tables=[_plugin_table(root, manifest_path.parent, t) for t in tables[:MAX_PLUGIN_TABLES]],
        )
        if len(tables) > MAX_PLUGIN_TABLES:
            entry["tables_note"] = (
                f"{len(tables)} tables; summarized the first {MAX_PLUGIN_TABLES}. Read the others with "
                "bfs_read_table (they are under the plugin's tables/ folder)."
            )
        plugins.append(entry)
    return plugins


def read_table(path: Path, *, shown: str, max_rows: int, columns: Sequence[str]) -> dict[str, Any]:
    """``path``'s total rows, column names, first ``max_rows`` rows of ``columns`` (all when empty) and
    the value counts of those columns, bounded to fit a tool result."""
    if not path.is_file():
        raise FileNotFoundError(f"{shown} does not exist.")
    size = path.stat().st_size
    if size > MAX_TABLE_BYTES:
        raise ValueError(
            f"{shown} is {size / 1e6:.0f} MB; this reads tables up to {MAX_TABLE_BYTES / 1e6:.0f} MB. "
            "For a merged feature table use bfs_query_features."
        )
    table = load_table(path)
    names = [str(c) for c in table.columns]
    if columns:
        unknown = [c for c in columns if c not in names]
        if unknown:
            raise ValueError(f"No column {', '.join(map(repr, unknown))} in {shown}. Its columns: {', '.join(names)}")
        table = table[list(columns)]
    n = max(0, min(int(max_rows), MAX_READ_ROWS))
    head = table.head(n)
    rows = json.loads(head.to_json(orient="records", date_format="iso", double_precision=15))
    # to_json writes at most 15 significant digits (0.1 + 0.2 comes back 0.3), and Claude quotes numbers
    # as returned, so each float cell is the shortest text that reads back to the value in the column's
    # own precision (a float32 0.1 is 0.1). NaN and infinities stay null, as to_json writes them.
    for name, column in head.items():
        if pd.api.types.is_float_dtype(column.dtype):
            dtype = getattr(column.dtype, "numpy_dtype", column.dtype)  # Float64 holds float64
            for row, value in zip(rows, column.to_numpy(dtype=dtype, na_value=math.nan), strict=True):
                row[str(name)] = float(str(value)) if math.isfinite(value) else None
    shown_rows: list[dict[str, Any]] = []
    used = 2
    for row in rows:
        used += len(json.dumps(row)) + 2
        if used > MAX_ROWS_CHARS:
            break
        shown_rows.append(row)
    result = _with_counts(
        {
            "ok": True,
            "path": shown,
            "rows": len(table),
            "n_columns": len(names),
            "columns": names[:MAX_LISTED_COLUMNS],
            "first_rows": shown_rows,
        },
        table,
    )
    notes = []
    if len(names) > MAX_LISTED_COLUMNS:
        notes.append(f"listed the first {MAX_LISTED_COLUMNS} of {len(names)} columns")
    if len(shown_rows) < len(rows):
        notes.append(f"kept {len(shown_rows)} of {len(rows)} rows to fit the result; pass columns to read fewer")
    if notes:
        result["note"] = "; ".join(notes) + "."
    return result


__all__ = [
    "MAX_TRACKING_FILES",
    "load_table",
    "plugin_summaries",
    "read_table",
    "tracking_counts",
    "tracking_summary",
    "value_counts",
]
