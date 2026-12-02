"""Several BFS projects as ONE Data Viewer store (one ``merged`` relation).

:class:`MultiProjectDataStore` is a :class:`~bfs2.analytics.track_data.TrackDataStore`
whose ``merged`` relation is the ``UNION ALL BY NAME`` of one SELECT per project,
so every existing store query (distributions, tables, KPIs) works across projects
unchanged and the viewer only has to learn the new columns:

- ``dataset_id`` / ``dataset_name``: which project a row came from (the
  :class:`~bfs2.analytics.workspace.ProjectEntry` id and its display label);
- ``Metadata_FeatureChain``: the preprocessing chain the project's features
  table was measured on;
- any per-project or per-scene ``Metadata_*`` columns passed as a DataFrame
  (the batch-metadata harvester's output), always VARCHAR (decision D6).

**Per-project SELECT.** Each project's SELECT is exactly what the single-project
viewer builds: its features table is resolved by
:func:`~bfs2.analytics.track_data.discover_sources` (or, when a chain is asked
for, the ``features/<chain>_features*`` table chosen the same way), and the
LUT / tracking-statistics / prediction joins come from
``TrackDataStore._build_view`` itself (:func:`project_select_sql`). A tracked and
an untracked project therefore mix: ``track_id`` is NULL for the untracked one.

**One tracking run per scene.** Unioning every run's ``object_id_to_track_id.csv``
joins each object once per run (the lattice copy merged 645,080 rows for 80,023
objects). Each project keeps ONE run per scene, the newest
(:func:`one_tracking_run_per_scene`), whatever ``discover_sources`` returned.

**Chain canonicalization.** ``gpu_*`` columns carry the chain as a suffix
(``gpu_int_mean_C0_nuclei_BROffsetCorrected_Crop``), so the same measurement on
two projects has two names. Each project's own chain suffix is stripped
(``gpu_int_mean_C0_nuclei``) unless the stripped name already exists in that
table, in which case both full names are kept and the collision is reported.
The chain is a property of the whole table -- ``cp_*`` intensity columns carry no
suffix at all -- so projects measured on DIFFERENT chains are refused when they
hold intensity-derived features (decision D13: the 640 nm channel shifts between
the laser projects only on the denoised chain); ``allow_mixed_chains=True``
aligns them anyway and the chain stays visible as ``Metadata_FeatureChain``.
Canonical names differ from the single-project names, so a preset saved against
full names does not apply to a multi-project store.

**Size.** When every features table is parquet the union stays a VIEW unless it
is small (``cells_budget`` rows x columns), because materializing a wide union is
slow in DuckDB 2.0: the four laser projects (46,094 rows, 1,838 columns) took
10-17 s inserted project by project and 61 s as one ``CREATE TABLE ... UNION ALL
BY NAME``, against about 1.3 s for the VIEW, whose queries then read only the
columns they name (about 0.2 s each there). A union with any CSV table is
always a TABLE: a VIEW over CSV re-parses the CSV on every query. ``merged``
itself is a VIEW over that relation plus the metadata join, so
:meth:`MultiProjectDataStore.set_metadata` can swap metadata without a rebuild.

Nothing here writes to a project: CSV-to-parquet caching is the caller's
``features_resolver`` (``feature_cache.cached_parquet``), which keeps its files
outside ``features/``.
"""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import pandas as pd

from bfs2.utils.folder_naming import is_main_features_table

from .query import _validate_column_names
from .track_data import (
    DataSources,
    TrackDataStore,
    _glob_signature,
    _read_expr,
    _select_tracking_runs,
    discover_sources,
    tracking_runs_from_files,
)
from .workspace import SCENE_SEPARATOR, ProjectEntry, ViewerWorkspace

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_CELLS_BUDGET",
    "FEATURE_CHAIN_COLUMN",
    "ChainMismatchError",
    "MultiProjectDataStore",
    "ResolvedProject",
    "SchemaReport",
    "available_chains",
    "build_schema_report",
    "canonical_column_names",
    "dataset_clause",
    "decode_scene",
    "encode_scene",
    "features_chain",
    "infer_chain",
    "is_intensity_derived",
    "load_feature_frame",
    "one_tracking_run_per_scene",
    "project_select_sql",
    "resolve_project",
    "viewer_cache_root",
    "viewer_features_resolver",
]

#: rows x columns up to which an all-parquet union is materialized as a TABLE
#: (about a second of DuckDB work; see "Size" in the module docstring).
DEFAULT_CELLS_BUDGET = 20_000_000
#: Column recording the chain a row's features table was measured on.
FEATURE_CHAIN_COLUMN = "Metadata_FeatureChain"
_STRUCTURAL_COLUMNS = ("dataset_id", "dataset_name", FEATURE_CHAIN_COLUMN)
_SCENE_COLUMNS = ("scene_id", "scene", "position")
_UNION = "__dv_union"
_METADATA = "__dv_metadata"

# <chain>_features[_<YYYYMMDD_HHMMSS>]: the name batch_processor gives the main table.
_FEATURES_STEM_RE = re.compile(r"^(?P<chain>.+)_features(?:_\d{8}_\d{6})?$")
# gpu_<metric>_C<n>_<compartment>_<chain>: the suffix batch_processor appends (same
# grammar as feature_semantics; the chain is everything after the compartment).
_GPU_CHAIN_RE = re.compile(r"^gpu_.+?_C\d+_[A-Za-z][A-Za-z0-9]*_(?P<chain>.+)$")
# Intensity-derived = changes with the image the features were measured on:
# intensities, radial distribution, colocalization, Haralick/granularity texture,
# the dual-channel ratios. Mirrors feature_semantics' intensity + texture families.
_INTENSITY_DERIVED_RE = re.compile(
    r"^(?:gpu_(?:int_|min_C|max_C)"
    r"|cp_(?:Intensity_|RadialDistribution_|Correlation_|Texture_|Granularity_"
    r"|(?:AngularSecondMoment|Contrast|Variance|InverseDifferenceMoment|SumAverage|SumVariance"
    r"|SumEntropy|Entropy|DifferenceVariance|DifferenceEntropy|InfoMeas[12])_\d)"
    r"|[A-Za-z]+_C\d+_C\d+_(?:ratio|normdiff|log2ratio)$)"
)
_SCENE_TOKEN_RE = re.compile(r"(?:^|[^A-Za-z0-9])(S\d+)(?=$|[^A-Za-z0-9])")
_SCENE_ANY_RE = re.compile(r"S\d+")
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")
_MEMORY_LIMIT_RE = re.compile(r"^\d+(?:\.\d+)?\s*(?:[KMGT]i?B|B)$", re.IGNORECASE)
# The statement TrackDataStore._build_view ends with; project_select_sql keeps its SELECT.
_MERGED_DDL_RE = re.compile(
    r"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+)?(?:TABLE|VIEW)\s+merged\s+AS\s+(?P<select>.+)$",
    re.IGNORECASE | re.DOTALL,
)


class ChainMismatchError(ValueError):
    """Projects measured intensity features on different preprocessing chains (decision D13)."""


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _lit(value: str | None) -> str:
    return "NULL" if value is None else "'" + value.replace("'", "''") + "'"


def _natural_key(value: str) -> tuple[tuple[int | str, ...], str]:
    """``S2`` before ``S10``. Same rule as the store hotfix's ``track_data._natural_key``."""
    parts = _NATURAL_SPLIT_RE.split(value)
    return tuple(int(p) if i % 2 else p.lower() for i, p in enumerate(parts)), value


def _scene_token(name: str) -> str:
    """The LAST delimited ``S<n>`` token of a folder name (``Lattice_AICS61_H2B_S3`` -> ``S3``)."""
    tokens = _SCENE_TOKEN_RE.findall(name) or _SCENE_ANY_RE.findall(name)
    return tokens[-1] if tokens else name


def viewer_cache_root() -> Path:
    """Per-user folder for parquet copies of the CSV features tables a comparison reads.

    Never inside a project: comparing projects must not write into them. It is the
    folder ``bfs qc_report`` uses, so the viewer, the batch-QC drawer and the CLI
    convert each CSV once. Pass it as ``cache_root`` to ``feature_cache.cached_parquet``.
    """
    from .feature_cache import USER_CACHE_HOME

    return USER_CACHE_HOME / "batch_qc"


def viewer_features_resolver(cache_root: str | Path | None = None) -> Callable[[Path], Path]:
    """A ``features_resolver`` that keeps the parquet copies under ``cache_root`` (default :func:`viewer_cache_root`)."""
    from .feature_cache import cached_parquet

    root = Path(cache_root) if cache_root is not None else viewer_cache_root()

    def _resolve(csv: Path) -> Path:
        return cached_parquet(csv, cache_root=root)

    return _resolve


def encode_scene(dataset_id: str, scene_key: str) -> str:
    """Composite scene value ``<dataset_id>::<scene_key>`` (a scene is only unique within its project)."""
    return f"{dataset_id}{SCENE_SEPARATOR}{scene_key}"


def decode_scene(value: str) -> tuple[str | None, str]:
    """Split a composite scene value; a plain ``S0`` decodes to ``(None, "S0")``."""
    dataset_id, sep, scene_key = value.partition(SCENE_SEPARATOR)
    return (dataset_id, scene_key) if sep else (None, value)


def dataset_clause(datasets: Iterable[str], column: str = "dataset_id") -> tuple[str, list[object]]:
    """``("dataset_id IN (?, ?)", [..])`` for a WHERE; ``("", [])`` when no dataset is selected.

    The fragment ``FilterSpec.datasets`` turns into once the FilterSpec v2 fields land.
    """
    values = list(dict.fromkeys(datasets))
    if not values:
        return "", []
    _validate_column_names([column])
    return f"{_ident(column)} IN ({', '.join('?' for _ in values)})", list(values)


def features_chain(path: str | Path) -> str | None:
    """The chain a main features table's NAME encodes (``<chain>_features[_<ts>]``), else ``None``."""
    p = Path(path)
    if not is_main_features_table(p):
        return None
    match = _FEATURES_STEM_RE.match(p.stem)
    return match.group("chain") if match else None


def infer_chain(columns: Iterable[str]) -> str | None:
    """The chain suffix most ``gpu_*`` columns carry (at least two must share it), else ``None``."""
    counts = Counter(m.group("chain") for c in columns if (m := _GPU_CHAIN_RE.match(c)))
    if not counts:
        return None
    chain, n = counts.most_common(1)[0]
    return chain if n >= 2 else None


def is_intensity_derived(column: str) -> bool:
    """True when a column's value depends on the image chain (intensity, texture, ratios)."""
    return bool(_INTENSITY_DERIVED_RE.match(column))


def canonical_column_names(columns: Sequence[str], chain: str | None) -> tuple[dict[str, str], tuple[str, ...]]:
    """Map each column ending in ``_<chain>`` to its name without it.

    Returns ``(renames, collisions)``. A column whose stripped name already
    exists in ``columns`` is not renamed (both full names stay) and is listed in
    ``collisions``: renaming it would silently replace a different column.
    """
    if not chain:
        return {}, ()
    suffix = f"_{chain}"
    present = set(columns)
    renames: dict[str, str] = {}
    collisions: list[str] = []
    for col in columns:
        if not col.endswith(suffix) or len(col) == len(suffix):
            continue
        base = col[: -len(suffix)]
        if base in present:
            collisions.append(col)
        else:
            renames[col] = base
    return renames, tuple(collisions)


# ---------------------------------------------------------------------------
# Project resolution
# ---------------------------------------------------------------------------


def _main_tables(project_root: Path) -> list[Path]:
    fdir = project_root / "features"
    if not fdir.is_dir():
        return []
    return [p for ext in ("parquet", "csv") for p in fdir.glob(f"*features*.{ext}") if is_main_features_table(p)]


def available_chains(project_root: str | Path) -> list[str]:
    """The chains a project has a main features table for, from the table names (sorted)."""
    return sorted({c for p in _main_tables(Path(project_root)) if (c := features_chain(p))})


def _chain_features(project_root: Path, chain: str) -> tuple[str, bool, Path]:
    """The ``features/<chain>_features*`` table: parquet before CSV, then newest (as ``_resolve_features``)."""
    tables = [p for p in _main_tables(project_root) if features_chain(p) == chain]
    for suffix in (".parquet", ".csv"):
        same = [p for p in tables if p.suffix == suffix]
        if same:
            newest = max(same, key=lambda p: p.stat().st_mtime)
            return newest.as_posix(), suffix == ".parquet", newest
    raise FileNotFoundError(
        f"Project {project_root} has no features table for chain {chain!r} "
        f"(looked for features/{chain}_features*.parquet|csv). Chains it has: {available_chains(project_root)}."
    )


def one_tracking_run_per_scene(sources: DataSources) -> tuple[DataSources, int]:
    """Keep ONE tracking run per scene: the folder of the scene's newest LUT (decision D4).

    The single-project store's own rule (``track_data._runs_per_scene``): the statistics
    come only from that same folder, so a scene whose LUT folder has none gets none
    rather than another run's (logged), and a folder named ``<pos>_C1`` with no ``S<n>``
    token belongs to the scene its LUT names. Returns the narrowed sources and how many
    files were dropped. A ``discover_sources`` that already selects one run per scene
    passes through unchanged.
    """
    tracked = Path(sources.project_root) / "tracked" if sources.project_root else None
    runs = tracking_runs_from_files(sources.lut_globs, sources.tracking_stats_globs, tracked)
    luts, stats = _select_tracking_runs(runs, None)
    narrowed = replace(sources, lut_globs=luts, tracking_stats_globs=stats)
    dropped = (
        len(sources.lut_globs)
        + len(sources.tracking_stats_globs)
        - len(narrowed.lut_globs)
        - len(narrowed.tracking_stats_globs)
    )
    return narrowed, dropped


@dataclass(frozen=True)
class ResolvedProject:
    """A workspace project with its artifacts located.

    ``sources`` is what the project's SELECT reads (its features table may be a
    parquet cache copy); ``features_file`` is the project's own table, the one
    whose name gives ``chain`` and whose mtime decides staleness.
    """

    entry: ProjectEntry
    sources: DataSources
    features_file: str
    chain: str | None
    dropped_tracking_files: int = 0

    @property
    def signature(self) -> tuple[tuple[str, int], ...]:
        s = self.sources
        files = [self.features_file, *s.lut_globs, *s.tracking_stats_globs, *s.predictions_globs]
        files += [g for src in s.extra_predictions for g in src.globs]
        return _glob_signature([Path(f) for f in files if f and "*" not in f])


def resolve_project(
    entry: ProjectEntry,
    *,
    chain: str | None = None,
    features_resolver: Callable[[Path], Path] | None = None,
) -> ResolvedProject:
    """Locate one project's tables the way the single-project viewer does.

    ``entry.chain`` (else ``chain``) selects ``features/<chain>_features*``;
    with neither, the table ``discover_sources`` picks. ``features_resolver``
    maps a features CSV to a readable parquet copy (``feature_cache.cached_parquet``);
    it is not called for a table that is already parquet.
    """
    root = Path(entry.root)
    sources = discover_sources(root, predictions_name=entry.predictions_name)
    wanted = entry.chain or chain
    if wanted:
        glob, is_parquet, _ = _chain_features(root, wanted)
        sources = replace(sources, features_glob=glob, features_is_parquet=is_parquet)
    if not sources.has_features:
        raise FileNotFoundError(
            f"Project {entry.dataset_id!r} ({root}) has no features table. Run feature extraction there, "
            "or remove it from the workspace."
        )
    features_file = sources.features_glob
    if features_resolver is not None and not sources.features_is_parquet:
        cached = Path(features_resolver(Path(features_file)))
        sources = replace(sources, features_glob=cached.as_posix(), features_is_parquet=True)
    sources, dropped = one_tracking_run_per_scene(sources)
    table_chain = wanted or (features_chain(features_file) if "*" not in features_file else None)
    return ResolvedProject(
        entry=entry,
        sources=sources,
        features_file=features_file,
        chain=table_chain,
        dropped_tracking_files=dropped,
    )


# ---------------------------------------------------------------------------
# Per-project SELECT
# ---------------------------------------------------------------------------


class _RecordingConnection:
    """A DuckDB connection that runs everything except the statement creating ``merged``, which it records."""

    def __init__(self, con: Any) -> None:
        self._con = con
        self.select_sql: str | None = None

    def execute(self, sql: str, *args: Any) -> Any:
        match = _MERGED_DDL_RE.match(sql)
        if match is None:
            return self._con.execute(sql, *args)
        self.select_sql = match.group("select").strip()
        return self

    def __getattr__(self, name: str) -> Any:
        return getattr(self._con, name)


class _ProjectSelect(TrackDataStore):
    """Runs ``TrackDataStore._build_view`` for one project and keeps its SELECT instead of a table.

    Never caches: a cache hit would skip ``_build_view`` (no SELECT to record), and
    a miss would start a background write of ``<project>/.data_viewer/cache`` --
    a write into a project the viewer only compares.
    """

    select_sql: str = ""

    def __init__(self, sources: DataSources) -> None:
        super().__init__(sources, use_cache=False)

    def _build_view(self) -> None:
        real = self._con
        recorder = _RecordingConnection(real)
        self._con = cast(Any, recorder)
        try:
            super()._build_view()
        finally:
            self._con = real
        if recorder.select_sql is None:
            raise RuntimeError(
                "TrackDataStore._build_view no longer ends with 'CREATE ... merged AS SELECT ...', so the "
                "multi-project store cannot reuse its per-project SELECT. Point multi_store.project_select_sql "
                "at the store's own select builder."
            )
        self.select_sql = recorder.select_sql


def project_select_sql(sources: DataSources) -> str:
    """The SELECT the single-project Data Viewer materializes as ``merged`` for ``sources``.

    It is recorded from ``TrackDataStore._build_view`` rather than rebuilt here,
    so the LUT, tracking-statistics and prediction joins stay the store's own.
    The store's merged-table cache stays off: a cache hit skips ``_build_view``
    (no SELECT to record), and a miss would write ``<root>/.data_viewer/cache``
    from a ``merged`` table the recorder never created.
    """
    recorder = _ProjectSelect(sources)
    try:
        return recorder.select_sql
    finally:
        recorder.close()


# ---------------------------------------------------------------------------
# Schema report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SchemaReport:
    """Which columns each dataset has after canonicalization, and how complete they are.

    ``partial`` maps a column present in only some datasets to the datasets that
    have it. ``type_conflicts`` maps a column to its per-dataset DuckDB types when
    they differ (the union holds their common supertype). ``high_null`` maps a
    dataset to its columns whose NULL fraction exceeds ``null_threshold``
    (only columns the dataset has; a column it lacks is ``partial``, not NULL).
    """

    datasets: tuple[str, ...]
    shared: tuple[str, ...]
    partial: dict[str, tuple[str, ...]]
    type_conflicts: dict[str, dict[str, str]]
    chains: dict[str, str | None]
    renamed: dict[str, int]
    collisions: dict[str, tuple[str, ...]]
    high_null: dict[str, dict[str, float]] = field(default_factory=dict)
    null_threshold: float | None = None

    @property
    def mixed_chains(self) -> bool:
        """True when two datasets name different (known) chains -- a batch factor in itself."""
        return len({c for c in self.chains.values() if c}) > 1

    def missing(self, dataset_id: str) -> tuple[str, ...]:
        """Columns other datasets have and ``dataset_id`` lacks."""
        return tuple(c for c, have in self.partial.items() if dataset_id not in have)

    def to_dict(self) -> dict[str, Any]:
        return {
            "datasets": list(self.datasets),
            "n_shared": len(self.shared),
            "shared": list(self.shared),
            "partial": {c: list(d) for c, d in self.partial.items()},
            "missing": {d: list(self.missing(d)) for d in self.datasets},
            "type_conflicts": self.type_conflicts,
            "chains": self.chains,
            "mixed_chains": self.mixed_chains,
            "renamed": self.renamed,
            "collisions": {d: list(c) for d, c in self.collisions.items()},
            "high_null": self.high_null,
            "null_threshold": self.null_threshold,
        }


def build_schema_report(
    types_by_dataset: Mapping[str, Mapping[str, str]],
    *,
    chains: Mapping[str, str | None] | None = None,
    renamed: Mapping[str, int] | None = None,
    collisions: Mapping[str, Sequence[str]] | None = None,
    null_fractions: Mapping[str, Mapping[str, float]] | None = None,
    null_threshold: float | None = None,
) -> SchemaReport:
    """Build a :class:`SchemaReport` from each dataset's ``{column: type}`` (canonical names)."""
    datasets = tuple(types_by_dataset)
    order: dict[str, None] = {}
    for types in types_by_dataset.values():
        order.update(dict.fromkeys(types))
    shared: list[str] = []
    partial: dict[str, tuple[str, ...]] = {}
    conflicts: dict[str, dict[str, str]] = {}
    for col in order:
        have = tuple(d for d in datasets if col in types_by_dataset[d])
        if len(have) == len(datasets):
            shared.append(col)
        else:
            partial[col] = have
        kinds = {d: str(types_by_dataset[d][col]) for d in have}
        if len(set(kinds.values())) > 1:
            conflicts[col] = kinds
    high_null: dict[str, dict[str, float]] = {}
    if null_fractions is not None and null_threshold is not None:
        for d, fractions in null_fractions.items():
            over = {c: round(f, 4) for c, f in fractions.items() if f > null_threshold}
            if over:
                high_null[d] = over
    return SchemaReport(
        datasets=datasets,
        shared=tuple(shared),
        partial=partial,
        type_conflicts=conflicts,
        chains=dict(chains or {}),
        renamed=dict(renamed or {}),
        collisions={d: tuple(c) for d, c in (collisions or {}).items() if c},
        high_null=high_null,
        null_threshold=null_threshold,
    )


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ProjectPlan:
    project: ResolvedProject
    chain: str | None
    renames: dict[str, str]
    collisions: tuple[str, ...]
    types: dict[str, str]  # canonical name -> type, structural columns excluded
    sql: str


class MultiProjectDataStore(TrackDataStore):
    """A Data Viewer store over several projects (see the module docstring).

    Args:
        projects: The workspace entries, in display order (``dataset_id`` unique).
        chain: Chain for every entry that does not name its own; ``None`` takes
            each project's default table.
        allow_mixed_chains: Align projects measured on different chains anyway.
        canonicalize_chains: Strip each table's own chain suffix from column names.
        metadata: Per-project or per-scene ``Metadata_*`` columns (see :meth:`set_metadata`).
        features_resolver: Maps a features CSV to a parquet copy (``feature_cache.cached_parquet``).
        materialize: Force the union to a TABLE (True) or VIEW (False); ``None`` makes it
            a TABLE when any features table is CSV or the union is within ``cells_budget``.
        cells_budget: rows x columns up to which an all-parquet union becomes a TABLE.
        memory_limit: DuckDB ``memory_limit`` (``"16GB"``); ``None`` keeps DuckDB's default.
        temp_directory: DuckDB spill directory; ``None`` keeps DuckDB's default.
    """

    def __init__(
        self,
        projects: Sequence[ProjectEntry],
        *,
        chain: str | None = None,
        allow_mixed_chains: bool = False,
        canonicalize_chains: bool = True,
        metadata: pd.DataFrame | None = None,
        features_resolver: Callable[[Path], Path] | None = None,
        materialize: bool | None = None,
        cells_budget: int = DEFAULT_CELLS_BUDGET,
        memory_limit: str | None = None,
        temp_directory: str | Path | None = None,
    ) -> None:
        if not projects:
            raise ValueError("A multi-project store needs at least one project.")
        ids = [p.dataset_id for p in projects]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"dataset_id(s) {dupes} are used by more than one project; each needs its own.")
        if memory_limit is not None and not _MEMORY_LIMIT_RE.match(memory_limit.strip()):
            raise ValueError(f"memory_limit {memory_limit!r} is not a DuckDB size such as '16GB' or '512MiB'.")
        started = time.perf_counter()
        self.entries: tuple[ProjectEntry, ...] = tuple(projects)
        self.projects: tuple[ResolvedProject, ...] = tuple(
            resolve_project(p, chain=chain, features_resolver=features_resolver) for p in projects
        )
        for project in self.projects:
            if project.dropped_tracking_files:
                logger.warning(
                    "Project %s: kept one tracking run per scene and dropped %d older run file(s); "
                    "joining every run's LUT repeats each object once per run.",
                    project.entry.dataset_id,
                    project.dropped_tracking_files,
                )
        self._chain = chain
        self._allow_mixed_chains = allow_mixed_chains
        self._canonicalize = canonicalize_chains
        self._materialize_request = materialize
        self._cells_budget = cells_budget
        self._memory_limit = memory_limit
        self._temp_directory = None if temp_directory is None else Path(temp_directory)
        self._signatures = tuple(p.signature for p in self.projects)
        self._plans: tuple[_ProjectPlan, ...] = ()
        self.materialized = True
        self.metadata_frame: pd.DataFrame | None = None
        self.ignored_metadata_columns: tuple[str, ...] = ()
        # TrackDataStore reads ``sources`` for "has a classifier" checks; give it the
        # union of every project's primary predictions on top of the first project.
        first = self.projects[0].sources
        combined = replace(
            first,
            predictions_globs=[g for p in self.projects for g in p.sources.predictions_globs],
            predictions_name=next(
                (p.sources.predictions_name for p in self.projects if p.sources.predictions_name), None
            ),
            project_root="",
        )
        super().__init__(combined, use_cache=False)
        if metadata is not None:
            self.set_metadata(metadata)
        n_rows = sum(self.dataset_row_counts().values())
        logger.info(
            "Built multi-project store: %d projects, %d rows, %d columns as a %s in %.2f s",
            len(self.projects),
            n_rows,
            len(self.all_columns()),
            "TABLE" if self.materialized else "VIEW",
            time.perf_counter() - started,
        )

    @classmethod
    def from_workspace(cls, workspace: ViewerWorkspace, **kwargs: Any) -> MultiProjectDataStore:
        """A store over ``workspace.projects`` with its chain policy (``kwargs`` win)."""
        kwargs.setdefault("chain", workspace.chain)
        kwargs.setdefault("allow_mixed_chains", workspace.allow_mixed_chains)
        return cls(workspace.projects, **kwargs)

    # ------------------------------------------------------------------ build
    def _build_view(self) -> None:
        con = self._con
        if self._memory_limit is not None:
            con.execute(f"SET memory_limit = {_lit(self._memory_limit.strip())}")
        if self._temp_directory is not None:
            con.execute(f"SET temp_directory = {_lit(self._temp_directory.as_posix())}")
        self._plans = tuple(self._plan(i, project) for i, project in enumerate(self.projects))
        self._check_chains(self._plans)
        union_sql = " UNION ALL BY NAME ".join(f"({plan.sql})" for plan in self._plans)
        self.materialized = self._should_materialize(self._plans)
        kind = "TABLE" if self.materialized else "VIEW"
        con.execute(f"CREATE OR REPLACE {kind} {_UNION} AS {union_sql}")
        scene_cols = [c for c in _SCENE_COLUMNS if any(c in plan.types for plan in self._plans)]
        self._scene_col = scene_cols[0] if scene_cols else ""
        self._create_merged()

    def _plan(self, index: int, project: ResolvedProject) -> _ProjectPlan:
        inner = project_select_sql(project.sources)
        raw = {r[0]: str(r[1]) for r in self._con.execute(f"DESCRIBE {inner}").fetchall()}
        dropped = [c for c in raw if c in _STRUCTURAL_COLUMNS]
        if dropped:
            logger.warning(
                "Project %s: its features table has column(s) %s, which the multi-project store sets itself; "
                "the table's own values are not shown.",
                project.entry.dataset_id,
                dropped,
            )
        columns = [c for c in raw if c not in _STRUCTURAL_COLUMNS]
        chain = project.chain or infer_chain(columns)
        renames, collisions = canonical_column_names(columns, chain) if self._canonicalize else ({}, ())
        if collisions:
            logger.warning(
                "Project %s: %d column(s) keep their full chain-suffixed names because the stripped name "
                "already exists in the table: %s",
                project.entry.dataset_id,
                len(collisions),
                list(collisions)[:5],
            )
        select = ", ".join(f"{_ident(c)} AS {_ident(renames[c])}" if c in renames else _ident(c) for c in columns)
        sql = (
            f"SELECT {select}, {_lit(project.entry.dataset_id)} AS dataset_id, "
            f"{_lit(project.entry.label)} AS dataset_name, "
            f"CAST({_lit(chain)} AS VARCHAR) AS {_ident(FEATURE_CHAIN_COLUMN)} "
            f"FROM ({inner}) AS __p{index}"
        )
        types = {renames.get(c, c): raw[c] for c in columns}
        return _ProjectPlan(project, chain, renames, collisions, types, sql)

    def _check_chains(self, plans: Sequence[_ProjectPlan]) -> None:
        chains = {p.project.entry.dataset_id: p.chain for p in plans}
        known = {c for c in chains.values() if c}
        if len(known) <= 1:
            unknown = [d for d, c in chains.items() if not c]
            if unknown and known:
                logger.warning(
                    "Could not tell the preprocessing chain of %s; it is assumed to match %s.", unknown, known.pop()
                )
            return
        if not any(is_intensity_derived(c) for p in plans for c in p.types):
            return
        if self._allow_mixed_chains:
            logger.warning(
                "Aligning projects measured on different preprocessing chains %s; intensity features are not "
                "comparable across chains (see %s).",
                chains,
                FEATURE_CHAIN_COLUMN,
            )
            return
        common = set.intersection(*(set(available_chains(p.project.entry.root)) for p in plans))
        hint = (
            f"Pick a chain every project has: chain={sorted(common)[0]!r} (all shared: {sorted(common)})"
            if common
            else "No chain is available in every project"
        )
        raise ChainMismatchError(
            f"Projects measured their features on different preprocessing chains: {chains}. Intensity and "
            f"texture features from different chains are not comparable (decision D13). {hint}, "
            "or pass allow_mixed_chains=True to align them anyway (the chain is kept in "
            f"{FEATURE_CHAIN_COLUMN})."
        )

    def _should_materialize(self, plans: Sequence[_ProjectPlan]) -> bool:
        if self._materialize_request is not None:
            return self._materialize_request
        if any(not p.project.sources.features_is_parquet for p in plans):
            return True
        n_columns = len({c for p in plans for c in p.types}) + len(_STRUCTURAL_COLUMNS)
        rows = 0
        for p in plans:
            glob = p.project.sources.features_glob.replace("'", "''")
            row = self._con.execute(f"SELECT COUNT(*) FROM read_parquet('{glob}', union_by_name=true)").fetchone()
            rows += int(row[0]) if row else 0
        return rows * n_columns <= self._cells_budget

    def _create_merged(self) -> None:
        con = self._con
        frame = self.metadata_frame
        if frame is None:
            con.execute(f"CREATE OR REPLACE VIEW merged AS SELECT * FROM {_UNION}")
            return
        keys = [k for k in ("scene_id", "scene_key") if k in frame.columns]
        values = [c for c in frame.columns if c not in ("dataset_id", *keys) and not str(c).startswith("Metadata__")]
        con.register("__dv_metadata_df", frame)
        try:
            con.execute(f"CREATE OR REPLACE TABLE {_METADATA} AS SELECT * FROM __dv_metadata_df")
        finally:
            con.unregister("__dv_metadata_df")
        on = "u.dataset_id = m.dataset_id"
        if "scene_id" in keys:
            union_cols = set(self._union_types())
            raw = [f"CAST(u.{_ident(c)} AS VARCHAR)" for c in _SCENE_COLUMNS if c in union_cols]
            if not raw:
                raise ValueError(
                    "Metadata is keyed on scene_id, but no project's features table has a scene column "
                    f"({list(_SCENE_COLUMNS)}). Pass dataset-level metadata (no scene_id column) instead."
                )
            on += f" AND COALESCE({', '.join(raw)}) = m.scene_id"
        elif "scene_key" in keys:
            on += " AND u.scene_key = m.scene_key"
        picked = ", ".join(f"CAST(m.{_ident(c)} AS VARCHAR) AS {_ident(c)}" for c in values)
        con.execute(
            f"CREATE OR REPLACE VIEW merged AS SELECT u.*{', ' + picked if picked else ''} "
            f"FROM {_UNION} u LEFT JOIN {_METADATA} m ON {on}"
        )

    def _union_types(self) -> dict[str, str]:
        return {r[0]: str(r[1]) for r in self._con.execute(f"DESCRIBE {_UNION}").fetchall()}

    # --------------------------------------------------------------- metadata
    def set_metadata(self, frame: pd.DataFrame | None) -> None:
        """Join per-project or per-scene metadata columns onto every row (``None`` removes them).

        ``frame`` needs ``dataset_id`` (or the harvester's ``Metadata_Project``) and
        optionally ``scene_id`` (the raw scene name, as in the features table) or
        ``scene_key``; without either it applies to the whole dataset. Its other
        columns are joined as VARCHAR. ``Metadata__source_*`` provenance columns are
        not joined (they stay on :attr:`metadata_frame`), and a column the store
        already has is ignored with a warning. Keys must be unique -- a duplicate
        would repeat rows.
        """
        if frame is None:
            self.metadata_frame = None
            self.ignored_metadata_columns = ()
        else:
            self.metadata_frame, self.ignored_metadata_columns = _prepare_metadata(
                frame, set(self._union_types()), self.datasets()
            )
        self._create_merged()
        self._query_cache.clear()

    # ----------------------------------------------------------------- queries
    def datasets(self) -> list[str]:
        """The dataset ids, in workspace order."""
        return [p.entry.dataset_id for p in self.projects]

    def dataset_labels(self) -> dict[str, str]:
        """``{dataset_id: display name}``."""
        return {p.entry.dataset_id: p.entry.label for p in self.projects}

    @property
    def chains(self) -> dict[str, str | None]:
        """``{dataset_id: chain}`` of the tables the store read (inferred from columns when unnamed)."""
        return {p.project.entry.dataset_id: p.chain for p in self._plans}

    def project(self, dataset_id: str) -> ProjectEntry:
        """The workspace entry of ``dataset_id`` (napari routing looks a click's project up here)."""
        for entry in self.entries:
            if entry.dataset_id == dataset_id:
                return entry
        raise KeyError(f"No project with dataset_id {dataset_id!r}; the store has {self.datasets()}.")

    def dataset_row_counts(self) -> dict[str, int]:
        """Rows per dataset (every dataset listed, 0 when it contributed none)."""
        rows = self._con.execute(f"SELECT dataset_id, COUNT(*) FROM {_UNION} GROUP BY dataset_id").fetchall()
        counts = {str(r[0]): int(r[1]) for r in rows}
        return {d: counts.get(d, 0) for d in self.datasets()}

    def dataset_scenes(self) -> list[tuple[str, str]]:
        """Every ``(dataset_id, scene_key)``: datasets in workspace order, scenes in natural order."""
        rows = self._con.execute(f"SELECT DISTINCT dataset_id, scene_key FROM {_UNION}").fetchall()
        order = {d: i for i, d in enumerate(self.datasets())}
        pairs = [(str(d), str(s)) for d, s in rows if s]
        return sorted(pairs, key=lambda p: (order.get(p[0], len(order)), _natural_key(p[1])))

    def scenes(self) -> list[str]:
        """Every scene as a composite ``<dataset_id>::<scene_key>``, in :meth:`dataset_scenes` order.

        A scene key is only unique within its project, so the viewer's scene
        picker, and every store method a picked scene is passed back to, use the
        composite value (:func:`encode_scene`).
        """
        return [encode_scene(d, s) for d, s in self.dataset_scenes()]

    def scene_labels(self) -> dict[str, str]:
        """``{composite scene: "<display name> :: <scene_key>"}`` for the scene picker."""
        labels = self.dataset_labels()
        return {encode_scene(d, s): f"{labels.get(d, d)} :: {s}" for d, s in self.dataset_scenes()}

    def _ordinary_parts(self, spec: Any) -> list[tuple[str, str, list[object]]]:
        """The store's filter clauses, with a composite ``FilterSpec.scene`` narrowed to its own project.

        Every scene-scoped query reads its scene clause from here, the track-only ones
        (``track_ids``, ``short_tracks``, ``get_track_centroids``, the lineage frame) too,
        so a composite scene never reaches a plain ``scene_key = ?``.
        """
        scene = getattr(spec, "scene", None)
        dataset, key = decode_scene(str(scene)) if scene else (None, "")
        if dataset is None:
            return super()._ordinary_parts(spec)
        parts = super()._ordinary_parts(replace(spec, scene=None))
        params: list[object] = [dataset, _scene_token(key)]
        return [("scene", "(dataset_id = ? AND scene_key = ?)", params), *parts]

    def scene_ids_by_dataset(self) -> dict[str, list[str]]:
        """Raw scene names per dataset (what the batch-metadata harvester takes), natural order."""
        if not self._scene_col:
            return {d: [] for d in self.datasets()}
        union_cols = set(self._union_types())
        raw = ", ".join(f"CAST({_ident(c)} AS VARCHAR)" for c in _SCENE_COLUMNS if c in union_cols)
        rows = self._con.execute(f"SELECT DISTINCT dataset_id, COALESCE({raw}) FROM {_UNION}").fetchall()
        out: dict[str, list[str]] = {d: [] for d in self.datasets()}
        for d, s in rows:
            if s is not None:
                out.setdefault(str(d), []).append(str(s))
        return {d: sorted(v, key=_natural_key) for d, v in out.items()}

    def schema_report(self, *, null_threshold: float | None = 0.05) -> SchemaReport:
        """Shared / partial columns, type conflicts, chains and (optionally) high-NULL columns.

        ``null_threshold=None`` skips the NULL scan (one aggregate pass over the union).
        """
        types_by_dataset = {p.project.entry.dataset_id: p.types for p in self._plans}
        fractions = self._null_fractions() if null_threshold is not None else None
        return build_schema_report(
            types_by_dataset,
            chains=self.chains,
            renamed={p.project.entry.dataset_id: len(p.renames) for p in self._plans},
            collisions={p.project.entry.dataset_id: p.collisions for p in self._plans},
            null_fractions=fractions,
            null_threshold=null_threshold,
        )

    def _null_fractions(self) -> dict[str, dict[str, float]]:
        """NULL fraction of each dataset's own columns.

        The wide feature columns are counted straight from the project's features
        table (6-10x faster on the laser set than through the joined SELECT); only
        the few join-derived columns (``scene_key``, ``track_id``, classes) go
        through the project's SELECT. Neither scan touches the wide union.
        """
        out: dict[str, dict[str, float]] = {}
        for plan in self._plans:
            src = plan.project.sources
            table = _read_expr(src.features_glob, src.features_is_parquet)
            raw = [r[0] for r in self._con.execute(f"DESCRIBE SELECT * FROM {table}").fetchall()]
            from_table = {c: plan.renames.get(c, c) for c in raw if plan.renames.get(c, c) in plan.types}
            derived = [c for c in plan.types if c not in set(from_table.values())]
            fractions = {from_table[c]: f for c, f in self._null_share(table, list(from_table)).items()}
            fractions.update(self._null_share(f"({plan.sql})", derived))
            out[plan.project.entry.dataset_id] = fractions
        return out

    def _null_share(self, source: str, columns: Sequence[str]) -> dict[str, float]:
        if not columns:
            return {}
        counts = ", ".join(f"COUNT({_ident(c)})" for c in columns)
        row = self._con.execute(f"SELECT COUNT(*), {counts} FROM {source}").fetchone()
        total = int(row[0]) if row else 0
        if not total:
            return {}
        return {c: 1.0 - int(n) / total for c, n in zip(columns, row[1:], strict=True)}

    def is_stale(self) -> bool:
        """True when any project's tables changed (or new ones appeared) since the build."""
        for project, signature in zip(self.projects, self._signatures, strict=True):
            try:
                current = resolve_project(project.entry, chain=self._chain)
            except FileNotFoundError:
                return True  # the table (or the project) is gone
            if current.signature != signature:
                return True
        return False


def _prepare_metadata(
    frame: pd.DataFrame, store_columns: set[str], datasets: Sequence[str]
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Validate and normalize a metadata frame for :meth:`MultiProjectDataStore.set_metadata`."""
    df = frame.copy()
    if "dataset_id" not in df.columns:
        if "Metadata_Project" not in df.columns:
            raise ValueError(
                "Metadata needs a dataset_id column (or the harvester's Metadata_Project) naming the project "
                f"of each row; found columns {list(df.columns)[:10]}."
            )
        df["dataset_id"] = df["Metadata_Project"]
    keys = ["dataset_id"] + [k for k in ("scene_id", "scene_key") if k in df.columns][:1]
    provenance = [c for c in df.columns if str(c).startswith("Metadata__")]
    candidates = [c for c in df.columns if c not in keys and c not in provenance and c not in ("scene_id", "scene_key")]
    ignored = tuple(c for c in candidates if c in store_columns and c != FEATURE_CHAIN_COLUMN)
    if ignored:
        logger.warning("Metadata column(s) %s already exist in the store; the supplied values are ignored.", ignored)
    values = [c for c in candidates if c not in store_columns]
    df = df[keys + values + provenance].astype("string")
    dupes = df[df.duplicated(keys, keep=False)]
    if not dupes.empty:
        raise ValueError(
            f"Metadata has {len(dupes)} rows with a repeated {keys} key (first: "
            f"{dupes[keys].head(3).to_dict('records')}); joining it would repeat feature rows. "
            "Keep one row per key."
        )
    unknown = sorted(set(df["dataset_id"].dropna()) - set(datasets))
    if unknown:
        logger.warning("Metadata rows for dataset_id(s) %s match no project in the store.", unknown)
    return df.reset_index(drop=True), ignored


def load_feature_frame(
    store: MultiProjectDataStore,
    columns: Sequence[str],
    *,
    group_column: str = "dataset_id",
    max_rows_per_group: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Read ``columns`` (plus ``dataset_id``, ``scene_key`` and ``group_column``) from ``store``.

    With ``max_rows_per_group``, keeps at most that many rows per group, chosen by
    a seeded hash of each row's key so the sample is the same for the same seed.
    Projection is explicit: batch QC never needs ``SELECT *`` over a wide union. Any name the
    store has is read, quoted (``Metadata_Compound Name`` included); others raise ``KeyError``.
    """
    available = set(store.all_columns())
    wanted = list(dict.fromkeys(["dataset_id", "scene_key", group_column, *columns]))
    missing = [c for c in wanted if c not in available]
    if missing:
        raise KeyError(f"Column(s) {missing} are not in the store; it has {len(available)} columns.")
    select = ", ".join(_ident(c) for c in wanted)
    sql = f"SELECT {select} FROM merged"
    params: list[object] = []
    if max_rows_per_group is not None:
        if max_rows_per_group < 1:
            raise ValueError(f"max_rows_per_group must be a positive integer, got {max_rows_per_group!r}.")
        key_cols = [c for c in ("dataset_id", "scene_key", "scene_id", "timepoint", "object_id") if c in available]
        key = ", ".join(_ident(c) for c in key_cols)
        sql += (
            f" QUALIFY ROW_NUMBER() OVER (PARTITION BY {_ident(group_column)} "
            f"ORDER BY hash({key}, ?::BIGINT), {key}) <= ?"
        )
        params = [int(seed), int(max_rows_per_group)]
    return store._con.execute(sql, params).fetch_df()
