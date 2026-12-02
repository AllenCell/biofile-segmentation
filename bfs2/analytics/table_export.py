"""Server-side Data Viewer table exports: every filtered row, per-group summaries, class fractions.

The viewer's table panel shows at most a few hundred rows and its client-side CSV
holds only the columns on screen. These exports run in DuckDB over the rows a
:class:`~bfs2.analytics.store_filters.FilterSpec` selects, with no row cap:

- :func:`export_relation` / :func:`export_filtered` stream ``COPY (SELECT ...) TO``
  a CSV (LF line endings, header) or Parquet file -- every column by default;
- :func:`summarize_groups` is one row per group (well, condition or scene) with the
  object count and per-feature statistics, matching pandas' ``median`` / ``mean`` /
  ``std`` / ``quantile`` (linear) over the finite values;
- :func:`class_fractions_table` is one row per group with each class's count and
  share of the group's classified objects (the immunostain "% positive" readout);
- :func:`write_frame` writes either table, and :func:`download_allowed` is the
  browser-download size guard (``dcc.send_file`` base64-encodes the whole file in
  memory, so a larger file is saved to disk and only its path is reported).

Files are written next to their final name and renamed into place, so a reader
never sees a partial export. Nothing here imports Dash.
"""

from __future__ import annotations

import os
import re
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from bfs2.types.requests import as_literal

__all__ = [
    "EXPORT_DOWNLOAD_MAX_BYTES",
    "EXPORT_FORMATS",
    "SUMMARY_STATS",
    "ExportedTable",
    "class_fractions_table",
    "download_allowed",
    "export_filtered",
    "export_relation",
    "format_bytes",
    "summarize_groups",
    "summary_group_columns",
    "write_frame",
]

ExportFormat = Literal["csv", "parquet"]
EXPORT_FORMATS: tuple[ExportFormat, ...] = ("csv", "parquet")

#: Largest file the viewer hands to the browser; above it the file stays on disk
#: and the viewer reports its path (``dcc.send_file`` holds it base64 in memory).
EXPORT_DOWNLOAD_MAX_BYTES = 200 * 1024 * 1024

SummaryStat = Literal["count", "median", "mean", "std", "min", "max", "q25", "q75"]
#: Per-feature statistics :func:`summarize_groups` knows, in output order.
SUMMARY_STATS: tuple[SummaryStat, ...] = ("count", "median", "mean", "std", "min", "max", "q25", "q75")
_DEFAULT_SUMMARY_STATS: tuple[SummaryStat, ...] = ("median", "mean", "std", "q25", "q75")

# Aggregate terms per SELECT: one SELECT over hundreds of them overflowed DuckDB's
# stack on Windows (the same budget as store_filters / store_queries).
_MAX_EXPRS_PER_SELECT = 50

_SCENE_KEY = "scene_key"
_DATASET = "dataset_id"


@dataclass(frozen=True)
class ExportedTable:
    """A written export: where it is, its shape and its size on disk."""

    path: Path
    n_rows: int
    n_cols: int
    n_bytes: int
    fmt: str


def _q(name: str) -> str:
    """Quote a column name as a DuckDB identifier."""
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError(f"Invalid column name {name!r}: expected a non-empty string.")
    return '"' + name.replace('"', '""') + '"'


def _sql_path(path: Path) -> str:
    """``path`` as a single-quoted SQL string literal."""
    return "'" + str(path).replace("'", "''") + "'"


def _pick_columns(available: Sequence[str], columns: Sequence[str] | None) -> list[str]:
    """``columns`` (every available column when ``None``), refusing unknown or repeated names."""
    if columns is None:
        return list(available)
    wanted = list(dict.fromkeys(columns))
    unknown = [c for c in wanted if c not in set(available)]
    if unknown:
        raise ValueError(
            f"Unknown export column(s) {unknown}. Pick from the project's columns "
            f"(e.g. {list(available)[:5]}), or pass columns=None for all of them."
        )
    if not wanted:
        raise ValueError("No columns to export: pass at least one column, or columns=None for all of them.")
    return wanted


def _replace_into(tmp: Path, path: Path) -> None:
    os.replace(tmp, path)


def _partial(path: Path) -> Path:
    """A temporary name beside ``path`` of this export's own, so no other export writes, renames or removes it."""
    return path.with_name(f"{path.name}.{secrets.token_hex(4)}.partial")


def export_relation(
    rel: Any, path: str | Path, *, columns: Sequence[str] | None = None, fmt: str = "csv"
) -> ExportedTable:
    """Write every row of ``rel`` (a :class:`~bfs2.analytics.viewer_kpis.FilteredRelation`) to ``path``.

    ``columns`` defaults to every column of the relation. ``fmt`` is ``"csv"`` (with
    a header, LF line endings) or ``"parquet"`` (zstd). DuckDB streams the rows, so
    there is no row cap and the table is never held in Python memory. The file is
    written beside ``path`` and renamed into place.
    """
    kind = as_literal(str(fmt).lower(), EXPORT_FORMATS, field="fmt")
    cols = _pick_columns(rel.columns(), columns)
    select, params = rel.select(", ".join(_q(c) for c in cols))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _partial(target)
    options = "FORMAT CSV, HEADER" if kind == "csv" else "FORMAT PARQUET, COMPRESSION ZSTD"
    try:
        row = rel.con.execute(f"COPY ({select}) TO {_sql_path(tmp)} ({options})", params).fetchone()
        _replace_into(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    n_rows = int(row[0]) if row and row[0] is not None else 0
    return ExportedTable(target, n_rows, len(cols), target.stat().st_size, kind)


def export_filtered(
    store: Any,
    path: str | Path,
    *,
    spec: Any = None,
    columns: Sequence[str] | None = None,
    fmt: str = "csv",
) -> ExportedTable:
    """Export the rows ``spec`` selects from ``store`` (its ``run_filtered`` relation), every column by default."""
    return export_relation(store.run_filtered(spec), path, columns=columns, fmt=fmt)


def summary_group_columns(columns: Sequence[str], *, multi_dataset: bool = False) -> list[str]:
    """The columns a per-group summary groups by: the well when there is one, else the scene.

    A ``Metadata_Well`` column is paired with ``Metadata_Plate`` when present (wells
    repeat across plates); the project column leads in a multi-project store, since
    scene and well names repeat across projects.
    """
    by_lower = {c.lower(): c for c in columns}
    keys = [_DATASET] if multi_dataset and _DATASET in columns else []
    well = by_lower.get("metadata_well")
    if well:
        plate = by_lower.get("metadata_plate")
        keys += [plate, well] if plate else [well]
    elif _SCENE_KEY in columns:
        keys.append(_SCENE_KEY)
    return keys


def _natural(value: Any) -> tuple:
    """Sort key: ``S2`` before ``S10``; missing values last."""
    if value is None or (isinstance(value, float) and value != value):
        return (2, ())
    if isinstance(value, (int, float)):
        return (0, (float(value),))
    parts = re.split(r"(\d+)", str(value))
    return (1, tuple((0, int(p), "") if p.isdigit() else (1, 0, p.lower()) for p in parts if p))


def _natural_sort(frame: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    if frame.empty or not keys:
        return frame.reset_index(drop=True)
    order = sorted(range(len(frame)), key=lambda i: tuple(_natural(frame[k].iloc[i]) for k in keys))
    return frame.iloc[order].reset_index(drop=True)


def _stat_sql(feature: str, stat: str) -> str:
    num = f"TRY_CAST({_q(feature)} AS DOUBLE)"
    finite = f"FILTER (WHERE isfinite({num}))"
    term = {
        "count": f"COUNT({num}) {finite}",
        "median": f"median({num}) {finite}",
        "mean": f"avg({num}) {finite}",
        "std": f"stddev_samp({num}) {finite}",
        "min": f"min({num}) {finite}",
        "max": f"max({num}) {finite}",
        "q25": f"quantile_cont({num}, 0.25) {finite}",
        "q75": f"quantile_cont({num}, 0.75) {finite}",
    }[stat]
    return f"{term} AS {_q(f'{feature}_{stat}')}"


def summarize_groups(
    rel: Any,
    group_cols: Sequence[str],
    features: Sequence[str],
    stats: Sequence[str] = _DEFAULT_SUMMARY_STATS,
) -> pd.DataFrame:
    """One row per group of ``rel``'s shown rows: ``n_objects`` and ``<feature>_<stat>`` columns.

    ``group_cols`` are the grouping columns (``[]`` gives one row for every shown
    object); a NULL group is kept as its own row. Statistics are over each
    feature's finite values: ``count`` (non-missing), ``median``, ``mean``, ``std``
    (sample), ``min``, ``max``, ``q25`` and ``q75`` (linear interpolation, as
    pandas). A grouping by well also reports ``n_scenes`` when the scene column
    exists. Rows are in natural group order (``S2`` before ``S10``).
    """
    keys = list(dict.fromkeys(group_cols))
    columns = set(rel.columns())
    missing = [c for c in [*keys, *features] if c not in columns]
    if missing:
        raise ValueError(f"Unknown summary column(s) {missing}. Pick columns of this project.")
    picked = [as_literal(str(s), SUMMARY_STATS, field="stats") for s in dict.fromkeys(stats)]
    feats = list(dict.fromkeys(features))
    key_sql = ", ".join(_q(k) for k in keys)
    base = ["COUNT(*) AS n_objects"]
    if keys and _SCENE_KEY in columns and _SCENE_KEY not in keys:
        base.append(f"COUNT(DISTINCT {_q(_SCENE_KEY)}) AS n_scenes")
    terms = [_stat_sql(f, s) for f in feats for s in picked]
    chunks = [base] + [terms[i : i + _MAX_EXPRS_PER_SELECT] for i in range(0, len(terms), _MAX_EXPRS_PER_SELECT)]
    inner, params = rel.select("*")
    group = f" GROUP BY {key_sql} ORDER BY {key_sql} NULLS LAST" if keys else ""
    frames: list[pd.DataFrame] = []
    for chunk in chunks:
        head = f"{key_sql}, " if keys else ""
        frame = rel.fetch_df(f"SELECT {head}{', '.join(chunk)} FROM ({inner}){group}", params)
        frames.append(frame if not frames else frame.drop(columns=keys))
    out = pd.concat([f.reset_index(drop=True) for f in frames], axis=1)
    return _natural_sort(out, keys)


def class_fractions_table(rel: Any, group_cols: Sequence[str], class_col: str) -> pd.DataFrame:
    """One row per group: ``n_classified``, then ``<class>_n`` and ``<class>_fraction`` per class.

    Fractions are over the group's classified objects (rows with no class, e.g.
    objects the classifier never saw, are left out); each group's fractions sum to
    1. A class absent from a group reads 0. Rows are in natural group order.
    """
    from bfs2.analytics.viewer_kpis import class_fractions_by_group

    keys = list(dict.fromkeys(group_cols))
    if class_col not in set(rel.columns()):
        raise ValueError(f"Class column {class_col!r} is not in this project; run or select a classifier first.")
    long = class_fractions_by_group(rel, class_col, keys)
    classes = sorted({str(c) for c in long["class"]}, key=_natural)
    if long.empty:
        return pd.DataFrame(columns=[*keys, "n_classified"])
    index_keys = keys or ["__all__"]
    if not keys:
        long = long.assign(__all__="all")
    # NaN group keys would drop out of a pivot; stand them in with a sentinel and restore them.
    sentinel = "\x00missing"
    work = long.copy()
    for k in index_keys:
        work[k] = work[k].astype(object).where(work[k].notna(), sentinel)
    counts = work.pivot_table(index=index_keys, columns="class", values="n", aggfunc="sum", fill_value=0)
    fracs = work.pivot_table(index=index_keys, columns="class", values="fraction", aggfunc="sum", fill_value=0.0)
    totals = work.groupby(index_keys, dropna=False)["n_classified"].first()
    out = pd.DataFrame({"n_classified": totals.astype("int64")})
    for cls in classes:
        out[f"{cls}_n"] = counts[cls].astype("int64") if cls in counts else 0
        out[f"{cls}_fraction"] = fracs[cls].astype(float) if cls in fracs else 0.0
    out = out.reset_index()
    for k in index_keys:
        out[k] = out[k].where(out[k] != sentinel, None)
    if not keys:
        out = out.drop(columns=["__all__"])
    return _natural_sort(out, keys)


def write_frame(frame: pd.DataFrame, path: str | Path, fmt: str = "csv") -> ExportedTable:
    """Write a summary table as CSV (LF line endings) or Parquet, renamed into place."""
    kind = as_literal(str(fmt).lower(), EXPORT_FORMATS, field="fmt")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _partial(target)
    try:
        if kind == "csv":
            frame.to_csv(tmp, index=False, lineterminator="\n")
        else:
            frame.to_parquet(tmp, index=False)
        _replace_into(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return ExportedTable(target, len(frame), len(frame.columns), target.stat().st_size, kind)


def download_allowed(n_bytes: int, limit: int = EXPORT_DOWNLOAD_MAX_BYTES) -> bool:
    """Whether a file of ``n_bytes`` may be sent to the browser (at most ``limit``)."""
    return 0 <= int(n_bytes) <= int(limit)


def format_bytes(n_bytes: int) -> str:
    """``812 B``, ``4.2 KiB``, ``312.0 MiB``, ``1.3 GiB``."""
    size = float(n_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{int(size)} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GiB"  # pragma: no cover - the loop always returns
