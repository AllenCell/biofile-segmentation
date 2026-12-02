"""Plate metadata for multi-well screens: the site table and the perturbation join.

A feature table is keyed ``(scene_id, timepoint, object_id)``. For a plate, each
scene is one imaged site, and the site table maps ``scene_id`` to the standard
Cell Painting / pycytominer columns in :data:`PLATE_COLUMNS`. A perturbation
annotation table (one row per well, e.g. the JUMP compound map) is joined onto
the sites by plate and well, so every object row carries its plate position and
its treatment.

Every column the join adds starts with ``Metadata_``, which is how downstream
profiling tells metadata from features. The existing BFS names map onto these:
the FMS plate barcode is ``Metadata_Plate``, its ``well_label`` is
``Metadata_Well`` and its position is ``Metadata_Site``.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from ..utils.path_utils import scene_stem, win_safe_path

logger = logging.getLogger(__name__)

PLATE_COLUMNS: tuple[str, ...] = (
    "Metadata_Source",
    "Metadata_Batch",
    "Metadata_Plate",
    "Metadata_Well",
    "Metadata_Site",
)

# Keys a perturbation annotation may be joined on, outermost first. Plate and
# well are required; source and batch are used when both tables carry them.
ANNOTATION_KEYS: tuple[str, ...] = ("Metadata_Source", "Metadata_Batch", "Metadata_Plate", "Metadata_Well")
_REQUIRED_ANNOTATION_KEYS = ("Metadata_Plate", "Metadata_Well")

# Columns of the feature table the plate columns are placed after.
_ID_COLUMNS = ("scene_id", "timepoint", "object_id", "track_id")

# Every column the plate join adds starts with this; nothing else in a feature table does.
METADATA_PREFIX = "Metadata_"

# Rows per chunk when rewriting a feature table.
_CHUNK_ROWS = 100_000

_WELL_RE = re.compile(r"^\s*([A-Za-z]{1,2})\s*0*(\d{1,3})\s*$")


def normalize_well(well: object) -> str:
    """Return ``well`` as row letters plus a two-digit column (``a1`` -> ``A01``).

    Plate maps write ``A01`` while BFS's estimated well ids and FMS well labels
    write ``A1``; both sides of a join are normalized so they meet. A value that
    is not a well name is returned stripped, unchanged.
    """
    text = "" if well is None or (pd.api.types.is_scalar(well) and pd.isna(well)) else str(well).strip()
    m = _WELL_RE.match(text)
    if not m:
        return text
    return f"{m.group(1).upper()}{int(m.group(2)):02d}"


def file_plate_values(values: Mapping[str, object], n_scenes: int, path: str) -> dict[str, str]:
    """The plate cells of one filelist file row, to copy onto each of its ``n_scenes`` scene rows.

    Blank cells are dropped and the well is normalized. Plate, source and batch belong
    to the file; a well or site does not when the file holds several scenes (a
    multi-well ND2 or CZI), so copying it would label every scene with one well.
    """
    out = {
        col: str(values[col]).strip()
        for col in PLATE_COLUMNS
        if col in values
        and not (pd.api.types.is_scalar(values[col]) and pd.isna(values[col]))
        and str(values[col]).strip()
    }
    per_scene = [c for c in ("Metadata_Well", "Metadata_Site") if c in out]
    if per_scene and n_scenes > 1:
        raise ValueError(
            f"{path} holds {n_scenes} scenes but its filelist row gives one {' and '.join(per_scene)} for all "
            "of them. Give each scene its own row (scene_index) with its own well and site, or leave them blank."
        )
    if "Metadata_Well" in out:
        out["Metadata_Well"] = normalize_well(out["Metadata_Well"])
    return out


def site_scene_id(plate: str, well: str, site: object) -> str:
    """Scene id BFS gives one imaged site: ``<plate>_<well>_site<site>_S0``.

    It follows the ``{stem}_S{n}`` folder convention every stage resolves
    (``bfs2.utils.path_utils.scene_stem``), with the site as a one-scene file.
    """
    return f"{plate}_{normalize_well(well)}_site{site}_S0"


def _read_table(path: Path) -> pd.DataFrame:
    """Read a CSV or Parquet table with every column as text."""
    if not path.exists():
        raise FileNotFoundError(f"Plate metadata table not found: {path}")
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(win_safe_path(path))
        # Text everywhere, as the CSV branch reads it: a plate barcode such as
        # 110000293081 must not join as an integer against a string. A whole-number
        # float column (an integer column with a gap) goes through Int64 first, or
        # the barcode would read "110000293081.0". Bool columns too: a well with no
        # annotation left them object with missing values, which the attach could not
        # write ("Invalid null value"), and the CSV branch writes them as text anyway.
        for c in df.columns:
            if pd.api.types.is_float_dtype(df[c]) and (df[c].dropna() % 1 == 0).all():
                df[c] = df[c].astype("Int64")
        return df.astype("string")
    return pd.read_csv(win_safe_path(path), dtype="string", keep_default_na=False, na_values=[""])


def read_plate_sites(path: str | Path) -> pd.DataFrame:
    """Read a site table: one row per scene with ``scene_id`` and the plate columns.

    Accepts either the ``plate_sites.csv`` written by
    :func:`bfs2.io.cellpainting_plates.write_plate_scenes` (a ``scene_id`` column) or
    a BFS filelist with ``path`` and ``scene_index`` columns, whose scene ids are
    derived as ``{scene_stem(path)}_S{scene_index}`` exactly as preprocessing names
    the scene folders. Columns of :data:`PLATE_COLUMNS` that are absent are left out;
    ``Metadata_Plate`` and ``Metadata_Well`` are required.
    """
    path = Path(path)
    df = _read_table(path)
    if "scene_id" not in df.columns:
        if not {"path", "scene_index"} <= set(df.columns):
            raise ValueError(
                f"{path} has neither a 'scene_id' column nor 'path' + 'scene_index' columns, so its rows "
                f"cannot be matched to feature-table scenes. Found columns: {list(df.columns)}"
            )
        df = df[df["path"].notna()].copy()
        df["scene_id"] = [
            f"{scene_stem(p)}_S{int(float(i))}" for p, i in zip(df["path"], df["scene_index"], strict=True)
        ]
    missing = [c for c in _REQUIRED_ANNOTATION_KEYS if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path} is missing {', '.join(missing)}; a site table needs at least Metadata_Plate and "
            f"Metadata_Well per scene. Found columns: {list(df.columns)}"
        )
    keep = ["scene_id", *[c for c in df.columns if c.startswith("Metadata_")]]
    sites = df[keep].copy()
    sites["Metadata_Well"] = sites["Metadata_Well"].map(normalize_well, na_action="ignore").astype("string")
    sites = sites.drop_duplicates()
    dup = sites["scene_id"].duplicated(keep=False)
    if dup.any():
        examples = sorted(sites.loc[dup, "scene_id"].unique())[:5]
        raise ValueError(
            f"{path} gives conflicting plate metadata for {dup.sum()} rows sharing a scene_id "
            f"(e.g. {examples}). Each scene must map to one plate/well/site."
        )
    return sites.reset_index(drop=True)


def read_perturbation_annotations(path: str | Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Read a per-well annotation table (CSV or Parquet) keyed by plate and well.

    ``columns`` selects the annotation columns to carry (blank or ``None`` = every
    non-key column). Columns without the ``Metadata_`` prefix get it, so the feature
    table's metadata stays distinguishable from its features. Exact duplicate rows
    are dropped; two different rows for one well raise.
    """
    path = Path(path)
    df = _read_table(path)
    missing = [c for c in _REQUIRED_ANNOTATION_KEYS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Perturbation annotations {path} are missing {', '.join(missing)}; the join needs "
            f"Metadata_Plate and Metadata_Well per row. Found columns: {list(df.columns)}"
        )
    keys = [k for k in ANNOTATION_KEYS if k in df.columns]
    wanted = [c.strip() for c in (columns or []) if c and c.strip()]
    if wanted:
        unknown = [c for c in wanted if c not in df.columns]
        if unknown:
            raise ValueError(
                f"Annotation columns {unknown} are not in {path}. Available: {[c for c in df.columns if c not in keys]}"
            )
        values = [c for c in wanted if c not in keys]
    else:
        values = [c for c in df.columns if c not in keys and c not in PLATE_COLUMNS]
    out = df[keys + values].copy()
    out["Metadata_Well"] = out["Metadata_Well"].map(normalize_well, na_action="ignore").astype("string")
    out = out.rename(columns={c: f"Metadata_{c}" for c in values if not c.startswith("Metadata_")})
    out = out.drop_duplicates()
    dup = out.duplicated(subset=keys, keep=False)
    if dup.any():
        examples = out.loc[dup, keys].drop_duplicates().head(3).to_dict("records")
        raise ValueError(
            f"Perturbation annotations {path} hold different rows for the same well "
            f"({int(dup.sum())} rows, e.g. {examples}); keep one annotation per well."
        )
    return out.reset_index(drop=True)


def plate_metadata_frame(sites: pd.DataFrame, annotations: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per scene: the site columns plus the annotation joined by plate and well."""
    if annotations is None:
        return sites
    keys = [k for k in ANNOTATION_KEYS if k in sites.columns and k in annotations.columns]
    # Source/batch join only when the sites actually carry them: a blank batch
    # column in a site table would otherwise match nothing.
    keys = [k for k in keys if k in _REQUIRED_ANNOTATION_KEYS or sites[k].notna().all()]
    carried = [c for c in annotations.columns if c not in keys and c not in sites.columns]
    merged = sites.merge(annotations[keys + carried], on=keys, how="left", validate="many_to_one")
    unmatched = merged[carried].isna().all(axis=1) if carried else pd.Series(False, index=merged.index)
    if carried and unmatched.all():
        raise ValueError(
            f"No scene's well matched the perturbation annotations on {keys}: sites have e.g. "
            f"{sites[keys].head(3).to_dict('records')}, annotations have e.g. "
            f"{annotations[keys].head(3).to_dict('records')}. Check plate barcodes and well names."
        )
    if unmatched.any():
        logger.warning(
            "Perturbation annotations: %d of %d scenes have no annotation for their well (e.g. %s)",
            int(unmatched.sum()),
            len(merged),
            merged.loc[unmatched, "scene_id"].head(3).tolist(),
        )
    return merged


def load_plate_metadata(
    sites_path: str | Path,
    annotations_path: str | Path | None = None,
    annotation_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Read the site table and, when given, join the perturbation annotations onto it."""
    sites = read_plate_sites(sites_path)
    annotations = read_perturbation_annotations(annotations_path, annotation_columns) if annotations_path else None
    return plate_metadata_frame(sites, annotations)


def metadata_csv_dtypes(path: str | Path) -> dict[str, str]:
    """``read_csv`` dtypes that keep a feature CSV's ``Metadata_*`` columns text.

    Left to infer, pandas reads a barcode ``0012345`` as the integer 12345 and a site
    as int64, so the same table would carry different types depending on whether it
    went through CSV.
    """
    header = pd.read_csv(win_safe_path(path), nrows=0).columns
    return {c: "string" for c in header if c.startswith(METADATA_PREFIX)}


def _column_order(columns: Sequence[str], added: Sequence[str]) -> list[str]:
    """``columns`` without any ``Metadata_*`` column, with ``added`` inserted after the id columns."""
    base = [c for c in columns if not c.startswith(METADATA_PREFIX)]
    ids = [c for c in _ID_COLUMNS if c in base]
    return ids + list(added) + [c for c in base if c not in ids]


def attach_plate_metadata(table_path: str | Path, plate: pd.DataFrame) -> int:
    """Add the plate columns of ``plate`` (see :func:`load_plate_metadata`) to a feature table in place.

    The table is CSV or Parquet and must have a ``scene_id`` column. It is rewritten
    in chunks, never held whole (a plate is millions of object rows), and replaced only
    once every chunk is written. The join owns the ``Metadata_`` prefix: columns of a
    previous attach are dropped first, so a rerun with other annotation columns leaves
    none behind. Returns the number of object rows that received plate metadata; raises
    when none did, since a site table that matches nothing is a configuration error,
    not an empty plate.
    """
    table_path = Path(table_path)
    added = [c for c in plate.columns if c != "scene_id"]
    by_scene = plate.set_index("scene_id")[added]
    tmp = table_path.with_name(f"{table_path.name}.plate.tmp")
    total = matched = 0
    unmatched_scenes: list[str] = []
    seen_scenes: list[str] = []

    def plate_rows(scene_ids: pd.Series) -> pd.DataFrame:
        nonlocal total, matched
        rows = by_scene.reindex(scene_ids.astype("string").to_numpy()).reset_index(drop=True)
        hit = rows["Metadata_Plate"].notna()
        total += len(rows)
        matched += int(hit.sum())
        for sc in scene_ids[~hit.to_numpy()].unique()[:3]:
            if len(unmatched_scenes) < 3 and sc not in unmatched_scenes:
                unmatched_scenes.append(str(sc))
        if len(seen_scenes) < 3:
            seen_scenes.extend(str(sc) for sc in scene_ids.unique()[: 3 - len(seen_scenes)])
        return rows

    try:
        if table_path.suffix.lower() == ".parquet":
            import pyarrow as pa
            import pyarrow.parquet as pq

            source = pq.ParquetFile(win_safe_path(table_path))
            writer = None
            try:  # both handles closed before the replace: Windows cannot replace an open file
                if "scene_id" not in source.schema_arrow.names:
                    raise ValueError(f"{table_path} has no scene_id column, so plate metadata cannot be attached.")
                order = _column_order(source.schema_arrow.names, added)
                meta_schema = pa.Schema.from_pandas(plate[added].iloc[:0], preserve_index=False)
                for batch in source.iter_batches(batch_size=_CHUNK_ROWS):
                    table = pa.Table.from_batches([batch])
                    rows = plate_rows(table.column("scene_id").to_pandas())
                    meta = pa.Table.from_pandas(rows, schema=meta_schema, preserve_index=False)
                    columns = {name: table.column(name) for name in table.column_names}
                    columns.update({name: meta.column(name) for name in added})
                    out = pa.table({name: columns[name] for name in order})
                    if writer is None:
                        writer = pq.ParquetWriter(win_safe_path(tmp), out.schema)
                    writer.write_table(out.cast(writer.schema))
            finally:
                if writer is not None:
                    writer.close()
                source.close()
        else:
            dtypes = {**metadata_csv_dtypes(table_path), "scene_id": "string"}
            if "scene_id" not in pd.read_csv(win_safe_path(table_path), nrows=0).columns:
                raise ValueError(f"{table_path} has no scene_id column, so plate metadata cannot be attached.")
            first = True
            for chunk in pd.read_csv(win_safe_path(table_path), dtype=dtypes, chunksize=_CHUNK_ROWS):
                rows = plate_rows(chunk["scene_id"])
                chunk = chunk.reset_index(drop=True).drop(
                    columns=[c for c in chunk.columns if c.startswith(METADATA_PREFIX)]
                )
                out = pd.concat([chunk, rows], axis=1)[_column_order(chunk.columns, added)]
                out.to_csv(
                    win_safe_path(tmp), mode="w" if first else "a", header=first, index=False, lineterminator="\n"
                )
                first = False
        if total and not matched:
            raise ValueError(
                f"None of the scenes in {table_path.name} (e.g. {seen_scenes}) is in the site table "
                f"(e.g. {plate['scene_id'].head(3).tolist()}). Point feat_plate_metadata_csv at the table "
                "written for these scenes."
            )
        if matched < total:
            logger.warning(
                "Plate metadata: %d of %d object rows have no site-table entry (scenes e.g. %s)",
                total - matched,
                total,
                unmatched_scenes,
            )
        if Path(win_safe_path(tmp)).exists():
            os.replace(win_safe_path(tmp), win_safe_path(table_path))
    finally:
        Path(win_safe_path(tmp)).unlink(missing_ok=True)
    return matched
