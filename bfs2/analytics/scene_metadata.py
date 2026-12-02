"""Per-scene metadata joined onto the Data Viewer's ``merged`` table.

``merged`` holds one row per object, but what was done to a scene and how it was
acquired is a property of the whole scene. This module assembles those facts as one
row per **raw** ``scene_id`` -- the features table's own value, never the viewer's
``scene_key``, whose ``S<n>`` normalization collapses scenes of different files --
and :class:`~bfs2.analytics.track_data.TrackDataStore` writes them onto every object
of the scene. Three sources, lowest precedence first:

1. **Harvested facts** (:mod:`bfs2.io.batch_metadata`, without reading CZI/ND2
   headers): plate, well and site, instrument, objective, acquisition date, black
   reference and source tag, from the project's file lists under ``paths_csv/``, its
   run manifests, OME-Zarr provenance and the AICS source stem, plus any
   ``Metadata_*`` cell a file list states. When the features stage wrote
   ``features/batch_metadata.csv`` (``feat_write_batch_metadata``, headers included)
   for this table's chain and every scene, that file is read instead. Per-file
   identifiers, the processing provenance, the voxel size and the per-channel settings
   are not joined (see :data:`HARVEST_NOT_JOINED`); batch QC reads them from the
   harvester's own frame.
2. **The plate map** ``<project>/.data_viewer/plate_map.csv``
   (:mod:`bfs2.analytics.plate_map`): the treatment of each scene.
3. **Overrides** ``<project>/.data_viewer/metadata_overrides.csv``: one row per
   correction with columns ``scene_id, column, value``. A blank ``scene_id`` applies
   the row to every scene (a scene-specific row wins over it), and a blank ``value``
   clears the cell. Values are joined exactly as written.

A ``Metadata_*`` column the features table already has (a features run given
``feat_plate_metadata_csv``) ranks between the harvest and the plate map: a value the
plate map or an override states replaces it, a harvested value only fills its blanks.
DuckDB column names ignore case, so a table column spelled differently
(``metadata_plate`` for ``Metadata_Plate``) is that column too: the metadata joins
into it under the table's own name (:func:`case_variants`), and the sources' own
spellings of one name are one column (the first source's spelling).

Every ``Metadata_*`` column of ``merged`` is VARCHAR whatever its source (decision
D6): a CSV features table reads a numeric dose as DOUBLE and a parquet one as text,
so typing them by source made the same column a category in one project and an axis
in the next. Order such values with :func:`bfs2.analytics.plate_map.metadata_sort_key`
(numbers by value, then text in natural order), not as plain strings.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..io.batch_metadata import BATCH_METADATA_CSV, SOURCE_PREFIX, harvest_batch_metadata
from ..utils.folder_naming import is_main_features_table
from ..utils.path_utils import win_safe_path
from .plate_map import metadata_sort_key, plate_map_path, read_plate_map
from .presets import PRESETS_DIRNAME

logger = logging.getLogger(__name__)

__all__ = [
    "HARVEST_NOT_JOINED",
    "METADATA_OVERRIDES_FILENAME",
    "OVERRIDE_COLUMNS",
    "MetadataInputs",
    "SceneMetadata",
    "batch_metadata_path",
    "build_scene_metadata",
    "case_variants",
    "harvested_metadata",
    "load_scene_metadata",
    "merged_select_sql",
    "metadata_inputs",
    "metadata_overrides_path",
    "metadata_update_sql",
    "metadata_values_sql",
    "needs_text_cast",
    "read_metadata_overrides",
]

METADATA_OVERRIDES_FILENAME = "metadata_overrides.csv"

#: Columns of a metadata overrides file.
OVERRIDE_COLUMNS: tuple[str, ...] = ("scene_id", "column", "value")

#: Harvested columns that are not joined: the project and its processing provenance,
#: per-file and per-position identifiers, and the voxel size, none of which groups the
#: scenes of one project. Per-channel settings (``Metadata_Ch<i>_*``) are not joined
#: either. Batch QC reads all of them from the harvester's frame.
HARVEST_NOT_JOINED: frozenset[str] = frozenset(
    {
        "Metadata_Project",
        "Metadata_FeatureChain",
        "Metadata_BFSVersion",
        "Metadata_ConfigHash",
        "Metadata_StageXY",
        "Metadata_SourceFile",
        "Metadata_SceneIndex",
        "Metadata_VoxelXY_um",
        "Metadata_VoxelZ_um",
    }
)
_CHANNEL_COLUMN_RE = re.compile(r"^Metadata_Ch\d+_")

# A joinable column: the viewer's queries accept only plain identifiers, and a
# second underscore after the prefix is the harvester's Metadata__source_* provenance.
_METADATA_COLUMN_RE = re.compile(r"^Metadata_[A-Za-z0-9][A-Za-z0-9_]*$")

# Where the harvester reads a project's file lists (bfs2.io.batch_metadata).
_FILELIST_DIR = "paths_csv"

# The batch_metadata.csv column naming the features table it was harvested for.
_TABLE_SOURCE = f"{SOURCE_PREFIX}FeatureChain"

# Examples shown in a log line about unmatched scenes or columns.
_MAX_EXAMPLES = 5


@dataclass(frozen=True)
class MetadataInputs:
    """The files the per-scene metadata of one project is read from.

    ``plate_map``, ``overrides`` and ``batch_metadata`` (the features stage's
    ``features/batch_metadata.csv``) are ``None`` when the project has none;
    ``filelists`` are the ``paths_csv/*.csv`` file lists the harvest reads.
    """

    plate_map: Path | None = None
    overrides: Path | None = None
    filelists: tuple[Path, ...] = ()
    batch_metadata: Path | None = None

    @property
    def files(self) -> tuple[Path, ...]:
        """Every existing input file, for change detection and the store-cache key."""
        named = tuple(p for p in (self.plate_map, self.overrides, self.batch_metadata) if p is not None)
        return (*named, *self.filelists)


@dataclass(frozen=True, eq=False)
class SceneMetadata:
    """Per-scene metadata ready to join: one row per scene that has any value.

    ``frame`` has ``scene_id`` then the ``Metadata_*`` columns, all text (pandas
    ``string``), rows in natural scene order. ``stated`` has the same rows and
    metadata columns as booleans: ``True`` where the plate map or an override set the
    cell (possibly to blank), which beats the features table's own column; ``False``
    where the value, if any, was harvested.
    """

    frame: pd.DataFrame
    stated: pd.DataFrame

    @property
    def columns(self) -> list[str]:
        """The ``Metadata_*`` columns, in join order."""
        return [c for c in self.frame.columns if c != "scene_id"]

    @property
    def empty(self) -> bool:
        return self.frame.empty or not self.columns

    def relation(self) -> pd.DataFrame:
        """The frame as the store's join relation: ``scene_id``, then ``v<i>`` / ``s<i>`` per column.

        ``v<i>`` is the value of :attr:`columns` ``[i]`` and ``s<i>`` its
        :attr:`stated` flag. Positional names keep arbitrary column names out of
        the relation; :func:`merged_select_sql` maps them back.
        """
        out = pd.DataFrame({"scene_id": self.frame["scene_id"].astype("string")})
        for i, col in enumerate(self.columns):
            out[f"v{i}"] = self.frame[col].astype("string")
            out[f"s{i}"] = self.stated[col].astype(bool)
        return out


def metadata_overrides_path(project_root: str | os.PathLike[str]) -> Path:
    """``<project_root>/.data_viewer/metadata_overrides.csv``. Nothing is created here."""
    return Path(project_root) / PRESETS_DIRNAME / METADATA_OVERRIDES_FILENAME


def batch_metadata_path(project_root: str | os.PathLike[str]) -> Path:
    """``<project_root>/features/batch_metadata.csv``, which the features stage writes when asked to."""
    return Path(project_root) / "features" / BATCH_METADATA_CSV


def metadata_inputs(project_root: str | os.PathLike[str]) -> MetadataInputs:
    """The metadata files of a project that exist now (a few stats and one directory listing)."""
    root = Path(project_root)
    plate = plate_map_path(root)
    overrides = metadata_overrides_path(root)
    batch = batch_metadata_path(root)
    try:
        filelists = tuple(sorted(p for p in (root / _FILELIST_DIR).glob("*.csv") if p.is_file()))
    except OSError:
        filelists = ()
    return MetadataInputs(
        plate_map=plate if plate.is_file() else None,
        overrides=overrides if overrides.is_file() else None,
        filelists=filelists,
        batch_metadata=batch if batch.is_file() else None,
    )


def _is_metadata_column(name: object) -> bool:
    return isinstance(name, str) and bool(_METADATA_COLUMN_RE.match(name))


def _examples(items: Sequence[object]) -> str:
    shown = ", ".join(str(i) for i in items[:_MAX_EXAMPLES])
    return f"{shown}, ... ({len(items)} in all)" if len(items) > _MAX_EXAMPLES else shown


def read_metadata_overrides(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Read a metadata overrides file: ``scene_id``, ``column``, ``value`` as text, blanks as NA.

    Other columns are ignored. Raises ``ValueError`` naming the fix when a required
    column is missing or a row overrides something other than a ``Metadata_<name>``
    column (letters, digits and underscores; not the harvester's
    ``Metadata__source_*`` provenance), and ``OSError`` when the file cannot be read.
    """
    path = Path(path)
    df = pd.read_csv(win_safe_path(path), dtype="string", keep_default_na=False, na_values=[""])
    df = df.rename(columns=lambda c: str(c).strip())
    missing = [c for c in OVERRIDE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path} is missing column(s) {missing}; a metadata overrides file has one row per change with "
            f"columns {list(OVERRIDE_COLUMNS)} (a blank scene_id applies the row to every scene, a blank value "
            f"clears the cell). Found columns: {list(df.columns)}"
        )
    out = df[list(OVERRIDE_COLUMNS)].copy()
    for col in OVERRIDE_COLUMNS:
        out[col] = out[col].str.strip()
        out[col] = out[col].mask(out[col] == "")
    bad = sorted({str(c) for c in out["column"] if not _is_metadata_column(c)})
    if bad:
        raise ValueError(
            f"{path} overrides {bad}; only Metadata_<name> columns can be overridden, with a name of letters, "
            "digits and underscores (not the Metadata__source_* provenance columns). Write e.g. 'Metadata_Batch', "
            "not 'Batch' or 'Metadata_Batch name'."
        )
    return out.reset_index(drop=True)


def _chain_named(features_file: str | None) -> str | None:
    """``features_file`` when its name encodes the preprocessing chain (``<chain>_features*``), else ``None``.

    The harvester derives the chain's black-reference mode from that name and warns
    when it cannot; a plain ``features.parquet`` or a glob names no chain to look for.
    """
    if not features_file or any(ch in features_file for ch in "*?["):
        return None
    name = Path(features_file).name
    return features_file if is_main_features_table(name) and not name.startswith("features") else None


def _written_for(frame: pd.DataFrame, features_file: str | None, path: Path) -> bool:
    """True when ``path`` (a ``batch_metadata.csv``, read as ``frame``) was harvested for the table ``features_file``.

    The black reference a harvest records depends on the chain, and a features run asked
    to rewrites the file for the table it wrote, which ``Metadata__source_FeatureChain``
    names (``features_file:<name>``). A later run that rewrote the same table without
    rewriting the file (the switch off, or its harvest failed) leaves the file older than
    the table it no longer describes.
    """
    named = _chain_named(features_file)
    chains = set(frame["Metadata_FeatureChain"].dropna()) if "Metadata_FeatureChain" in frame else set()
    if named is None or len(chains) != 1:
        return False
    stem, chain = Path(named).stem, chains.pop()
    if not (stem == f"{chain}_features" or stem.startswith(f"{chain}_features_")):
        return False
    tables = set(frame[_TABLE_SOURCE].dropna()) if _TABLE_SOURCE in frame else set()
    if tables != {f"features_file:{Path(named).name}"}:
        return False
    try:
        return os.stat(win_safe_path(path)).st_mtime_ns >= os.stat(win_safe_path(named)).st_mtime_ns
    except OSError:
        return False


def _features_stage_metadata(
    project_root: str | os.PathLike[str], scene_ids: Sequence[str], features_file: str | None
) -> pd.DataFrame | None:
    """The ``scene_ids`` rows of ``features/batch_metadata.csv``, or ``None`` to harvest instead.

    ``None`` when the file is absent, and (logged) when it is unreadable, was not written
    for this table (:func:`_written_for`) or lacks one of the scenes.
    """
    path = batch_metadata_path(project_root)
    if not path.is_file():
        return None
    try:
        frame = pd.read_csv(win_safe_path(path), dtype="string", keep_default_na=False, na_values=[""])
    except (OSError, ValueError) as exc:
        logger.warning("%s was not read (%s); harvesting the scene metadata instead.", path, exc)
        return None
    if "scene_id" not in frame.columns or not _written_for(frame, features_file, path):
        logger.info(
            "%s was not written for %s (another table, or a features run rewrote the table since); "
            "harvesting the scene metadata instead.",
            path,
            features_file,
        )
        return None
    missing = sorted(set(scene_ids) - set(frame["scene_id"].dropna()), key=metadata_sort_key)
    if missing:
        logger.info("%s has no row for scene(s) %s; harvesting the scene metadata instead.", path, _examples(missing))
        return None
    return frame[frame["scene_id"].isin(set(scene_ids))].reset_index(drop=True)


def harvested_metadata(
    project_root: str | os.PathLike[str],
    scene_ids: Iterable[str],
    *,
    features_file: str | None = None,
) -> pd.DataFrame:
    """Harvested per-scene facts to join: ``scene_id`` plus the joinable ``Metadata_*`` columns.

    Reads ``features/batch_metadata.csv`` when the features stage wrote it for this
    table's chain and scenes (that harvest read the CZI/ND2 headers); otherwise runs
    :func:`bfs2.io.batch_metadata.harvest_batch_metadata` without header reads (a
    store build must not wait on network CZI/ND2 files). Keeps the columns that
    describe a scene's place on the plate and its acquisition batch: every harvested
    ``Metadata_*`` column except :data:`HARVEST_NOT_JOINED`, the per-channel settings
    and columns no scene has a value for.
    """
    scenes = list(scene_ids)
    frame = _features_stage_metadata(project_root, scenes, features_file)
    if frame is None:
        frame = harvest_batch_metadata(
            Path(project_root), scenes, features_file=_chain_named(features_file), read_headers=False
        )
    keep = [
        c
        for c in frame.columns
        if _is_metadata_column(c)
        and c not in HARVEST_NOT_JOINED
        and not _CHANNEL_COLUMN_RE.match(c)
        and frame[c].notna().any()
    ]
    return frame[["scene_id", *keep]].reset_index(drop=True)


def _source_rows(frame: pd.DataFrame, known: set[str], label: str) -> pd.DataFrame:
    """``frame`` indexed by scene, limited to ``known`` scenes and joinable columns (each dropped part logged)."""
    if "scene_id" not in frame.columns:
        raise ValueError(f"The {label} has no scene_id column; found {list(frame.columns)[:10]}.")
    rows = frame[frame["scene_id"].notna()].copy()
    rows["scene_id"] = rows["scene_id"].astype("string")
    duplicated = sorted(set(rows.loc[rows["scene_id"].duplicated(), "scene_id"]), key=metadata_sort_key)
    if duplicated:
        raise ValueError(f"The {label} has more than one row for scene(s) {_examples(duplicated)}; keep one per scene.")
    unknown = sorted(set(rows["scene_id"]) - known, key=metadata_sort_key)
    if unknown:
        sample = sorted(known, key=metadata_sort_key)[:3]
        logger.warning(
            "The %s names %d scene(s) the features table does not have, which get no rows: %s. Its scene_id "
            "must be the features table's scene_id exactly (this project's look like %s).",
            label,
            len(unknown),
            _examples(unknown),
            _examples(sample) or "nothing: the table has no scenes",
        )
    columns = [c for c in rows.columns if c != "scene_id"]
    bad = [c for c in columns if not _is_metadata_column(c)]
    if bad:
        logger.warning(
            "The %s's column(s) %s are not joined: a Data Viewer column is Metadata_<name> with a name of "
            "letters, digits and underscores. Rename them (e.g. 'Metadata_Cell_line').",
            label,
            bad,
        )
    good = [c for c in columns if c not in bad]
    return rows[rows["scene_id"].isin(known)].set_index("scene_id")[good].astype("string")


def build_scene_metadata(
    scene_ids: Iterable[object],
    *,
    harvested: pd.DataFrame | None = None,
    plate_map: pd.DataFrame | None = None,
    overrides: pd.DataFrame | None = None,
) -> SceneMetadata:
    """Combine the three sources into one row per scene of ``scene_ids`` (see the module docstring).

    Each source is a frame with a ``scene_id`` column (``overrides``:
    :func:`read_metadata_overrides`'s three columns). Rows for scenes not in
    ``scene_ids`` and columns that are not ``Metadata_<identifier>`` are dropped and
    logged. Precedence per cell: override > plate map > harvested; a blank plate-map
    cell states nothing, a blank override clears the cell. Scenes and columns left
    with no value and no statement are dropped. Names that differ only in case are one
    column, under the spelling seen first: DuckDB could not hold both.
    """
    scenes = sorted({str(s) for s in scene_ids if s is not None and not pd.isna(s)}, key=metadata_sort_key)
    known = set(scenes)
    index = pd.Index(scenes, name="scene_id", dtype="string")
    values: dict[str, pd.Series] = {}
    stated: dict[str, pd.Series] = {}
    spelling: dict[str, str] = {}
    folded: dict[str, str] = {}

    def column(name: str) -> str:
        key = spelling.setdefault(name.casefold(), name)
        if key != name:
            folded[name] = key
        if key not in values:
            values[key] = pd.Series(pd.NA, index=index, dtype="string")
            stated[key] = pd.Series(False, index=index, dtype=bool)
        return key

    if harvested is not None:
        rows = _source_rows(harvested, known, "harvested metadata")
        for col in rows.columns:
            # Only non-null cells: a case variant's blank must not erase the value another spelling harvested.
            present = rows.index[rows[col].notna()]
            key = column(col)
            values[key].loc[present] = rows.loc[present, col]
    if plate_map is not None:
        rows = _source_rows(plate_map, known, "plate map")
        for col in rows.columns:
            given = rows.index[rows[col].notna()]
            key = column(col)
            values[key].loc[given] = rows.loc[given, col]
            stated[key].loc[given] = True
    if overrides is not None:
        unmatched: list[str] = []
        everywhere = overrides["scene_id"].isna()
        # Rows for every scene first, so a row for one scene wins over them.
        for record in pd.concat([overrides[everywhere], overrides[~everywhere]]).to_dict("records"):
            col, scene, value = str(record["column"]), record["scene_id"], record["value"]
            if not _is_metadata_column(col):
                raise ValueError(f"Override column {col!r} is not Metadata_<letters, digits, underscores>.")
            if isinstance(scene, str) and scene not in known:
                unmatched.append(scene)
                continue
            targets = index if not isinstance(scene, str) else [scene]
            key = column(col)
            values[key].loc[targets] = value if isinstance(value, str) else pd.NA
            stated[key].loc[targets] = True
        if unmatched:
            logger.warning(
                "%d metadata override(s) name scenes the features table does not have and were not applied: %s",
                len(unmatched),
                _examples(sorted(set(unmatched), key=metadata_sort_key)),
            )

    if folded:
        logger.info(
            "Per-scene metadata columns joined under another spelling (names ignore case): %s",
            [f"{name} as {key}" for name, key in folded.items()],
        )
    kept = [c for c in values if values[c].notna().any() or stated[c].any()]
    frame = pd.DataFrame({c: values[c] for c in kept}, index=index)
    flags = pd.DataFrame({c: stated[c] for c in kept}, index=index, dtype=bool)
    has_any = (frame.notna() | flags).any(axis=1) if kept else pd.Series(False, index=index)
    frame, flags = frame[has_any], flags[has_any]
    return SceneMetadata(frame=frame.reset_index(), stated=flags.reset_index(drop=True))


def load_scene_metadata(
    scene_ids: Iterable[object],
    *,
    project_root: str | os.PathLike[str] | None = None,
    features_file: str | None = None,
    plate_map: str | os.PathLike[str] | None = None,
    overrides: str | os.PathLike[str] | None = None,
) -> SceneMetadata:
    """Read every source a project has and combine them with :func:`build_scene_metadata`.

    ``project_root`` turns the harvest on; ``plate_map`` / ``overrides`` are the
    sidecar files (``None`` when absent). A source that cannot be read is logged at
    WARNING with the reason and left out: the metadata enriches the viewer and must
    never stop it from opening.
    """
    scenes = [str(s) for s in scene_ids if s is not None and not pd.isna(s)]
    harvested = None
    if project_root is not None:
        try:
            harvested = harvested_metadata(project_root, scenes, features_file=features_file)
        except Exception as exc:  # noqa: BLE001 - best effort over many project files; see the docstring
            logger.warning(
                "Harvested scene metadata of %s was not joined: %s: %s", project_root, type(exc).__name__, exc
            )
    plate = None
    if plate_map is not None:
        try:
            plate = read_plate_map(plate_map)
        except (OSError, ValueError) as exc:  # PlateMapError is a ValueError
            logger.warning("Plate map %s was not applied: %s", plate_map, exc)
    changes = None
    if overrides is not None:
        try:
            changes = read_metadata_overrides(overrides)
        except (OSError, ValueError) as exc:
            logger.warning("Metadata overrides %s were not applied: %s", overrides, exc)
    return build_scene_metadata(scenes, harvested=harvested, plate_map=plate, overrides=changes)


def needs_text_cast(column_types: Mapping[str, str]) -> bool:
    """True when a ``Metadata_*`` column of ``column_types`` (name -> DuckDB type) is not VARCHAR."""
    return any(c.startswith("Metadata_") and not t.upper().startswith("VARCHAR") for c, t in column_types.items())


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _literal(value: object) -> str:
    if value is None or pd.isna(value):
        return "NULL"
    return "'" + str(value).replace("'", "''") + "'"


def metadata_values_sql(meta: SceneMetadata) -> str:
    """:meth:`SceneMetadata.relation` as a self-contained subquery over an inline ``VALUES`` list.

    Only for a statement that runs on another connection (the multi-project store
    runs each project's recorded SELECT on its own): DuckDB binds a ``VALUES`` list
    again on every query that reads it, about 35 ms for 465 scenes.
    """
    rel = meta.relation()
    names = list(rel.columns)
    flags = {n for n in names if rel[n].dtype == bool}
    rows = [
        "("
        + ", ".join(("true" if v else "false") if n in flags else _literal(v) for n, v in zip(names, row, strict=True))
        + ")"
        for row in rel.itertuples(index=False, name=None)
    ]
    typed = ", ".join(f"CAST({n} AS {'BOOLEAN' if n in flags else 'VARCHAR'}) AS {n}" for n in names)
    return f"(SELECT {typed} FROM (VALUES {', '.join(rows)}) AS t({', '.join(names)}))"


def _value_term(i: int, base_value: str | None) -> str:
    """Column ``i`` of the metadata relation ``m``: a stated value, else ``base_value``, else the harvested one."""
    if base_value is None:
        return f"m.v{i}"
    return f"CASE WHEN m.s{i} THEN m.v{i} ELSE COALESCE(CAST({base_value} AS VARCHAR), m.v{i}) END"


def case_variants(metadata_columns: Iterable[str], base_columns: Iterable[str]) -> dict[str, str]:
    """``{metadata column: the base table's own name}`` for each name the base spells otherwise.

    DuckDB column names ignore case, so ``Metadata_Plate`` cannot be added beside a
    features table's ``metadata_plate``: it IS that column, and the join writes into it
    under the table's spelling with the own-column precedence.
    """
    own = {str(c).casefold(): str(c) for c in base_columns}
    return {c: own[c.casefold()] for c in metadata_columns if own.get(c.casefold(), c) != c}


def _metadata_index(
    metadata_table: str | None, metadata_columns: Sequence[str], scene_column: str, base_columns: Iterable[str]
) -> dict[str, int]:
    """Relation column ``i`` by the name it is written to (the base's own spelling, see :func:`case_variants`)."""
    if not metadata_table:
        return {}
    if not scene_column:
        raise ValueError("Per-scene metadata needs the features table's scene column to join on.")
    renamed = case_variants(metadata_columns, base_columns)
    return {renamed.get(c, c): i for i, c in enumerate(metadata_columns)}


def merged_select_sql(
    base: str,
    base_columns: Sequence[str],
    *,
    metadata_table: str | None = None,
    metadata_columns: Sequence[str] = (),
    scene_column: str = "",
) -> str:
    """One SELECT giving ``base`` the per-scene metadata (what :func:`metadata_update_sql` does in place).

    ``base`` and ``metadata_table`` are table names or parenthesized subqueries
    (:func:`metadata_values_sql`); the metadata relation has the layout of
    :meth:`SceneMetadata.relation`, with ``metadata_columns`` naming its columns in
    order. ``base_columns`` keep their order. A ``Metadata_*`` column becomes VARCHAR;
    when the relation also has it (under any spelling, :func:`case_variants`), a
    stated value wins, else the base value, else the harvested one. Relation columns
    the base lacks are appended. The relation joins on
    ``CAST(base.<scene_column> AS VARCHAR) = scene_id``, one row per scene, so the
    row count is the base's.
    """
    index = _metadata_index(metadata_table, metadata_columns, scene_column, base_columns)
    terms: list[str] = []
    for col in base_columns:
        q = _ident(col)
        if col in index:
            terms.append(f"{_value_term(index[col], f'b.{q}')} AS {q}")
        elif col.startswith("Metadata_"):
            terms.append(f"CAST(b.{q} AS VARCHAR) AS {q}")
        else:
            terms.append(f"b.{q}")
    base_set = set(base_columns)
    terms += [f"{_value_term(i, None)} AS {_ident(c)}" for c, i in index.items() if c not in base_set]
    sql = f"SELECT {', '.join(terms)} FROM {base} b"
    if index:
        sql += f" LEFT JOIN {metadata_table} m ON CAST(b.{_ident(scene_column)} AS VARCHAR) = m.scene_id"
    return sql


def metadata_update_sql(
    table: str,
    column_types: Mapping[str, str],
    *,
    metadata_table: str | None = None,
    metadata_columns: Sequence[str] = (),
    scene_column: str = "",
) -> list[str]:
    """Statements giving ``table`` in place the columns :func:`merged_select_sql` would select.

    ``column_types`` maps the table's columns to their DuckDB types. Each
    ``Metadata_*`` column (and each column the metadata writes into) that is not
    VARCHAR is altered to VARCHAR, the relation's new columns are added, and one
    ``UPDATE ... FROM`` writes the per-scene values, so the table keeps its rows and
    the order of its columns. A table stays a table: a view over a wide one costs
    DuckDB about 15 ms to bind on every query (920 columns), a table under 2 ms.
    """
    index = _metadata_index(metadata_table, metadata_columns, scene_column, column_types)
    statements = [
        f"ALTER TABLE {table} ALTER COLUMN {_ident(c)} SET DATA TYPE VARCHAR"
        for c, t in column_types.items()
        if (c.startswith("Metadata_") or c in index) and not t.upper().startswith("VARCHAR")
    ]
    statements += [f"ALTER TABLE {table} ADD COLUMN {_ident(c)} VARCHAR" for c in index if c not in column_types]
    if index:
        sets = ", ".join(
            f"{_ident(c)} = {_value_term(i, f'{table}.{_ident(c)}' if c in column_types else None)}"
            for c, i in index.items()
        )
        statements.append(
            f"UPDATE {table} SET {sets} FROM {metadata_table} m "
            f"WHERE CAST({table}.{_ident(scene_column)} AS VARCHAR) = m.scene_id"
        )
    return statements
