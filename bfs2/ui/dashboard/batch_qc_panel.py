"""Batch QC drawer for the Data Viewer (roadmap P3-12).

A drawer, opened from a header button, that compares several projects for batch
effects with :func:`bfs2.analytics.batch_qc.engine.run_batch_qc` and explains the
result in plain language:

- **Comparison**: the projects (the current one plus any others), the feature
  table's preprocessing chain (one chain for every project, decision D13, a
  non-denoised chain preferred), saved and reopened as a
  :class:`~bfs2.analytics.workspace.ViewerWorkspace`.
- **Batches** (decision D11): harvested instrument + acquisition date by
  default, falling back to one project = one batch (and to one scene = one batch
  for a single project); or one project = one batch; or any ``Metadata_*``
  columns. Biology and control columns to protect.
- **Results**: the overall grade, each feature group's grade with the rubric
  cut-off that produced it printed beside it, its attribution (a technical
  effect confirmed by bridge wells, a difference between wells, ...), the
  mixing metrics, the batch/biology confounding verdict, the recommendations in
  plain language with the exact transform, and before/after numbers for every
  correction the engine evaluated.
- **Outputs**: the offline HTML report (:mod:`bfs2.analytics.batch_qc.report`)
  to a chosen folder, plus a zip to download; a corrected table
  (:mod:`bfs2.analytics.batch_qc.corrections`) under the workspace directory,
  never under a ``features/`` folder.

Loading, QC, export and correction run on a worker thread (:class:`JobRegistry`)
polled by a ``dcc.Interval``, so no Dash callback blocks for more than a moment.

**Nothing is written into a compared project.** Feature tables are read through
the store's own per-project SELECT (``multi_store.project_select_sql``) with the
project root cleared, which turns off the merged-table cache that a store would
otherwise write under ``<project>/.data_viewer/cache/``; a CSV table is read
through a parquet copy (``feature_cache.cached_parquet``) kept under
``cache_root`` when one is given. Reports and corrected tables go under the
workspace directory unless the user picks another report folder.

**Seam contract** (roadmap 2.2): :func:`components` returns the header button
first, then the drawer and its non-visual stores; :func:`register` adds the
callbacks. Everything read from the rest of the app goes through
:func:`drawer_env`, the one adapter. Every id starts with ``bq-``; the per-
recommendation "Write corrected table" buttons use the pattern id
``{"type": "bq-apply", "index": <recommendation id>}``. No callback takes an
Input or State from an id this module does not create.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from bfs2.analytics.batch_qc.types import GRADES, BatchQCReport, GroupStat, Recommendation, SeverityRubric
from bfs2.analytics.workspace import (
    WORKSPACE_FILENAME,
    ViewerWorkspace,
    list_workspaces,
    project_entries,
    workspaces_home,
)

if TYPE_CHECKING:
    from bfs2.analytics.batch_qc.corrections import InputFile
    from bfs2.analytics.workspace import BatchOverride, ProjectEntry

logger = logging.getLogger(__name__)

__all__ = [
    "BATCH_MODES",
    "IDS",
    "BatchDefinition",
    "DrawerEnv",
    "Job",
    "JobRegistry",
    "LoadedComparison",
    "QCRun",
    "RunSettings",
    "attribution_text",
    "available_metadata_columns",
    "batch_column_options",
    "common_chains",
    "components",
    "confounding_rows",
    "correction_targets",
    "default_cache_root",
    "discover_projects",
    "drawer_components",
    "drawer_env",
    "evaluation_rows",
    "export_qc_report",
    "grade_rule",
    "group_rows",
    "has_features_table",
    "header_button",
    "load_comparison",
    "mixing_rows",
    "parse_thresholds",
    "preferred_chain",
    "progress_view",
    "project_options",
    "register",
    "resolve_batch",
    "run_comparison_qc",
    "saved_batch_mode",
    "settings_from_form",
    "workspace_dir",
    "write_correction",
]


# ---------------------------------------------------------------------------- adapter


@dataclass(frozen=True)
class DrawerEnv:
    """What the drawer needs from the rest of the Data Viewer.

    ``current_roots`` are the projects the viewer shows now; ``workspaces_root``
    is the folder holding saved workspaces (``None``: ``~/.bfs2/data_viewer/workspaces``);
    ``cache_root`` keeps parquet copies of CSV feature tables and the source-header
    cache (``None``: each project's ``.data_viewer/cache``, or the per-user fallback;
    :func:`drawer_env` always sets it, to :func:`default_cache_root` unless the app
    names one, so the drawer never writes into a compared project);
    ``search_dirs`` are folders whose project subfolders are offered as candidates.
    """

    current_roots: tuple[Path, ...] = ()
    workspaces_root: Path | None = None
    cache_root: Path | None = None
    search_dirs: tuple[Path, ...] = ()


def drawer_env(ctx: Any) -> DrawerEnv:
    """THE adapter: everything the drawer reads from the app's ``ctx``.

    Reads ``ctx.store`` (a ``MultiProjectDataStore``'s ``entries``, else the store's
    ``sources.project_root``) and ``ctx.cfg.project_root``. Optional extras, all with
    defaults: ``ctx.batch_qc_workspaces_root``, ``ctx.batch_qc_cache_root`` (default
    :func:`default_cache_root`, the per-user folder ``bfs qc_report`` uses) and
    ``ctx.batch_qc_search_dirs`` (default: the parent folder of each current project).
    """
    store = getattr(ctx, "store", None)
    entries = getattr(store, "entries", None)
    if entries:
        roots = [Path(e.root) for e in entries]
    else:
        cfg_root = getattr(getattr(ctx, "cfg", None), "project_root", "") or ""
        store_root = getattr(getattr(store, "sources", None), "project_root", "") or ""
        roots = [Path(r) for r in (cfg_root or store_root,) if r]

    def optional_path(name: str) -> Path | None:
        value = getattr(ctx, name, None)
        return Path(value) if value else None

    search = getattr(ctx, "batch_qc_search_dirs", None)
    search_dirs = tuple(Path(p) for p in search) if search else tuple(dict.fromkeys(r.parent for r in roots))
    return DrawerEnv(
        current_roots=tuple(roots),
        workspaces_root=optional_path("batch_qc_workspaces_root"),
        cache_root=optional_path("batch_qc_cache_root") or default_cache_root(),
        search_dirs=search_dirs,
    )


def default_cache_root() -> Path:
    """The per-user folder for parquet copies of CSV feature tables: never inside a project.

    The folder ``bfs qc_report`` and the multi-project viewer store use too, so a
    project's CSV is converted once for all three.
    """
    from bfs2.analytics.multi_store import viewer_cache_root

    return viewer_cache_root()


# ---------------------------------------------------------------------------- ids


class IDS:
    """Component ids, all prefixed ``bq-``."""

    open = "bq-open"
    drawer = "bq-drawer"
    ws_select = "bq-ws-select"
    ws_name = "bq-ws-name"
    ws_save = "bq-ws-save"
    ws_status = "bq-ws-status"
    projects = "bq-projects"
    add_path = "bq-add-path"
    add = "bq-add"
    chain = "bq-chain"
    chain_pref = "bq-chain-pref"
    batch_mode = "bq-batch-mode"
    batch_columns = "bq-batch-columns"
    biology = "bq-biology"
    control_column = "bq-control-column"
    control_label = "bq-control-label"
    headers = "bq-headers"
    rubric_eps2 = "bq-rubric-eps2"
    rubric_omega = "bq-rubric-omega"
    rubric_skill = "bq-rubric-skill"
    run = "bq-run"
    start_msg = "bq-start-msg"
    progress = "bq-progress"
    progress_text = "bq-progress-text"
    results = "bq-results"
    export_dir = "bq-export-dir"
    export = "bq-export"
    download = "bq-download"
    export_status = "bq-export-status"
    correct_status = "bq-correct-status"
    job = "bq-job"
    result = "bq-result"
    current = "bq-current"  # the window's projects the drawer last preselected
    interval = "bq-interval"
    dl = "bq-dl"
    apply = "bq-apply"  # pattern id type: {"type": "bq-apply", "index": <recommendation id>}


# ---------------------------------------------------------------------------- projects and chains

#: Batch definitions: D11's default, one project per batch, or chosen metadata columns.
BATCH_MODES = {
    "auto": "Instrument + date",
    "project": "One project = one batch",
    "columns": "Metadata columns",
}
#: The harvested columns D11 defines a batch by.
DEFAULT_BATCH_COLUMNS = ("Metadata_Instrument", "Metadata_AcquisitionDate")
#: Suggestions for the batch-column picker (any Metadata_* column can be typed).
SUGGESTED_BATCH_COLUMNS = (
    "Metadata_Instrument",
    "Metadata_AcquisitionDate",
    "Metadata_Plate",
    "Metadata_BlackReference",
    "Metadata_Objective",
    "Metadata_FeatureChain",
    "Metadata_Batch",
    "Metadata_Operator",
)
DEFAULT_WORKSPACE_NAME = "batch-qc"
_SCENE_COLUMNS = ("scene_id", "scene", "position")
_ID_COLUMNS = ("scene_key", "timepoint", "object_id", "track_id")
_NUMERIC_TYPES = ("DOUBLE", "FLOAT", "REAL", "DECIMAL", "BIGINT", "INTEGER", "SMALLINT", "TINYINT", "HUGEINT", "UB")
_UI_DIGITS = 3


def _posix(path: str | Path) -> str:
    return Path(path).expanduser().resolve().as_posix()


def has_features_table(root: str | Path) -> bool:
    """True when ``root/features`` holds a main features table (CSV or parquet)."""
    from bfs2.utils.folder_naming import is_main_features_table

    fdir = Path(root) / "features"
    try:
        if not fdir.is_dir():
            return False
        return any(is_main_features_table(p) for ext in ("csv", "parquet") for p in fdir.glob(f"*features*.{ext}"))
    except OSError:
        return False


def discover_projects(dirs: Iterable[str | Path], *, limit: int = 300, budget_s: float = 1.5) -> list[str]:
    """Project folders (with a features table) directly inside ``dirs``, as resolved posix paths.

    Stops after ``limit`` folders or ``budget_s`` seconds per directory, so a large
    network share cannot stall the drawer.
    """
    found: list[str] = []
    for directory in dirs:
        started = time.perf_counter()
        try:
            children = sorted(Path(directory).iterdir())[:limit]
        except OSError:
            continue
        for child in children:
            if time.perf_counter() - started > budget_s:
                logger.info("Batch QC: stopped scanning %s for projects after %.1f s", directory, budget_s)
                break
            try:
                if child.is_dir() and not child.name.startswith(".") and has_features_table(child):
                    found.append(_posix(child))
            except OSError:
                continue
    return list(dict.fromkeys(found))


def project_options(roots: Iterable[str], current: Iterable[str] = ()) -> list[dict[str, str]]:
    """MultiSelect options: the folder name (parent added when two share it), ``(current)`` marked."""
    paths = list(dict.fromkeys(roots))
    names = [Path(p).name for p in paths]
    current_set = set(current)
    options = []
    for path, name in zip(paths, names, strict=True):
        label = name if names.count(name) == 1 else f"{Path(path).parent.name}/{name}"
        options.append({"value": path, "label": f"{label} (current)" if path in current_set else label})
    return options


def common_chains(roots: Iterable[str | Path]) -> tuple[list[str], dict[str, list[str]]]:
    """Chains every project has a main features table for, and each project's own chains."""
    from bfs2.analytics.multi_store import available_chains

    per_root = {str(r): available_chains(r) for r in roots}
    if not per_root:
        return [], {}
    shared = set.intersection(*(set(v) for v in per_root.values()))
    return sorted(shared), per_root


def preferred_chain(chains: Sequence[str]) -> str | None:
    """The chain to compare intensities on: non-denoised first (D13), then the shortest chain."""
    if not chains:
        return None
    return min(chains, key=lambda c: ("Denoised" in c, c.count("_"), c))


def workspace_dir(name: str, workspaces_root: str | Path | None = None) -> Path:
    """The directory of workspace ``name``: ``<workspaces_root or ~/.bfs2/data_viewer/workspaces>/<name>``."""
    return (Path(workspaces_root) if workspaces_root is not None else workspaces_home()) / name


def _entries(roots: Sequence[str], chain: str | None) -> list[ProjectEntry]:
    return project_entries([Path(r) for r in roots], chain=chain or None)


def _overrides_for(workspace: ViewerWorkspace, entries: Sequence[ProjectEntry]) -> list[BatchOverride]:
    """The workspace's batch overrides for ``entries``, matched by project folder and renamed to its current id.

    A dataset_id is only the folder name (``Proj_A``, ``Proj_A_2`` in pick order), so an
    override saved for one folder must not reach another folder of the same name, and
    picking two same-named folders in the other order swaps their ids: the folder is
    what an override belongs to.
    """
    current = {_posix(e.root): e.dataset_id for e in entries}
    renamed = {p.dataset_id: current[_posix(p.root)] for p in workspace.projects if _posix(p.root) in current}
    return [replace(o, dataset_id=renamed[o.dataset_id]) for o in workspace.batch_overrides if o.dataset_id in renamed]


# ---------------------------------------------------------------------------- settings


def parse_thresholds(text: str | None, default: tuple[float, float, float]) -> tuple[float, float, float]:
    """``"0.01, 0.06, 0.14"`` -> three increasing cut-offs; blank keeps ``default``."""
    if text is None or not str(text).strip():
        return default
    parts = [p for p in re.split(r"[,;\s]+", str(text).strip()) if p]
    try:
        values = tuple(float(p) for p in parts)
    except ValueError as exc:
        raise ValueError(f"Thresholds {text!r} are not numbers. Type three cut-offs, e.g. 0.01, 0.06, 0.14.") from exc
    if len(values) != 3 or not (0 <= values[0] < values[1] < values[2]):
        raise ValueError(
            f"Thresholds {text!r} must be three increasing non-negative cut-offs (mild, moderate, severe), "
            "e.g. 0.01, 0.06, 0.14."
        )
    return (values[0], values[1], values[2])


@dataclass(frozen=True)
class RunSettings:
    """One batch-QC run as the drawer's form describes it."""

    roots: tuple[str, ...]
    chain: str | None = None
    batch_mode: str = "auto"
    batch_columns: tuple[str, ...] = ()
    biology_columns: tuple[str, ...] = ("predicted_class",)
    control_column: str | None = None
    control_label: str | None = None
    read_headers: bool = False
    rubric: SeverityRubric = field(default_factory=SeverityRubric)
    workspace_name: str = DEFAULT_WORKSPACE_NAME


def settings_from_form(
    *,
    roots: Sequence[str] | None,
    chain: str | None,
    batch_mode: str | None,
    batch_columns: Sequence[str] | None,
    biology: Sequence[str] | None,
    control_column: str | None,
    control_label: str | None,
    read_headers: bool | None,
    eps2: str | None,
    omega: str | None,
    skill: str | None,
    workspace_name: str | None,
) -> RunSettings:
    """Validate the drawer's form into :class:`RunSettings`; raises ``ValueError`` with what to fix."""
    picked = tuple(dict.fromkeys(str(r) for r in (roots or ()) if r))
    if not picked:
        raise ValueError("Pick at least one project to compare.")
    mode = batch_mode or "auto"
    if mode not in BATCH_MODES:
        raise ValueError(f"Unknown batch definition {mode!r}; choose one of {list(BATCH_MODES)}.")
    columns = tuple(dict.fromkeys(str(c).strip() for c in (batch_columns or ()) if str(c).strip()))
    if mode == "columns" and not columns:
        raise ValueError("Type at least one Metadata_* column that defines the batches, or pick another definition.")
    if mode == "project" and len(picked) < 2:
        raise ValueError("One project = one batch needs two or more projects; add another project.")
    default = SeverityRubric()
    rubric = replace(
        default,
        eps2=parse_thresholds(eps2, default.eps2),
        unit_omega2=parse_thresholds(omega, default.unit_omega2),
        classifier_skill=parse_thresholds(skill, default.classifier_skill),
    )
    control = (control_column or "").strip() or None
    label = (control_label or "").strip() or None
    if (control is None) != (label is None):
        raise ValueError("Give both the control column and the control label, or neither.")
    name = (workspace_name or "").strip() or DEFAULT_WORKSPACE_NAME
    ViewerWorkspace(name=name, projects=[])  # validates the name as a folder name
    return RunSettings(
        roots=picked,
        chain=chain or None,
        batch_mode=mode,
        batch_columns=columns,
        biology_columns=tuple(dict.fromkeys(str(c).strip() for c in (biology or ()) if str(c).strip())),
        control_column=control,
        control_label=label,
        read_headers=bool(read_headers),
        rubric=rubric,
        workspace_name=name,
    )


# ---------------------------------------------------------------------------- loading


@dataclass
class LoadedComparison:
    """The cell table of every compared project, one row per object.

    ``feature_columns`` are the numeric measurements present in every project
    (canonical names, chain suffix stripped); ``partial_columns`` the ones some
    project lacks, left out of the QC.
    """

    frame: pd.DataFrame
    entries: tuple[ProjectEntry, ...]
    inputs: tuple[InputFile, ...]
    chains: dict[str, str | None]
    feature_columns: list[str]
    partial_columns: list[str]
    metadata: pd.DataFrame
    warnings: list[str] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)


def _is_numeric(duck_type: str) -> bool:
    return duck_type.upper().startswith(_NUMERIC_TYPES)


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _sql_text(value: str | None) -> str:
    return "NULL" if value is None else "'" + value.replace("'", "''") + "'"


Progress = Callable[[float, str], None]


def _no_progress(_fraction: float, _message: str) -> None:
    return None


def load_comparison(
    entries: Sequence[ProjectEntry],
    *,
    chain: str | None = None,
    cache_root: str | Path | None = None,
    read_headers: bool = False,
    header_timeout_s: float = 10.0,
    overrides: pd.DataFrame | None = None,
    max_rows_per_project: int | None = 250_000,
    seed: int = 0,
    progress: Progress = _no_progress,
) -> LoadedComparison:
    """Read every project's features (one chain), join harvested batch metadata.

    Each project goes through the store's own per-project SELECT (LUT, tracking
    and prediction joins included) with the project root cleared, so no
    merged-table cache is written into the project. CSV tables are read from a
    parquet copy under ``cache_root``. ``Metadata_*`` columns harvested from the
    project's file lists and manifests (``bfs2.io.batch_metadata``) are joined on
    ``(dataset_id, scene_id)``; ``overrides`` (workspace overrides) apply on top.
    Projects measured on different chains are refused (decision D13).
    """
    import duckdb

    from bfs2.analytics.batch_qc.corrections import InputFile
    from bfs2.analytics.batch_qc.metrics import group_name
    from bfs2.analytics.feature_cache import cached_parquet
    from bfs2.analytics.multi_store import (
        canonical_column_names,
        infer_chain,
        project_select_sql,
        resolve_project,
    )
    from bfs2.io.batch_metadata import apply_overrides, harvest_project_metadata

    if not entries:
        raise ValueError("No project to load.")
    seconds: dict[str, float] = {}
    warnings: list[str] = []
    started = time.perf_counter()

    def resolver(path: Path) -> Path:
        return cached_parquet(path, cache_root=cache_root)

    plans: list[tuple[ProjectEntry, Any, str, dict[str, str], dict[str, str]]] = []
    inputs: list[InputFile] = []
    chains: dict[str, str | None] = {}
    con = duckdb.connect()
    try:
        for index, entry in enumerate(entries):
            progress(0.25 * index / len(entries), f"Reading {entry.label} (a CSV is converted to parquet once)")
            resolved = resolve_project(entry, chain=chain, features_resolver=resolver)
            inputs.append(
                InputFile.from_path(resolved.features_file, chain=resolved.chain, dataset_id=entry.dataset_id)
            )
            inner = project_select_sql(replace(resolved.sources, project_root=""))
            types = {str(r[0]): str(r[1]) for r in con.execute(f"DESCRIBE {inner}").fetchall()}
            table_chain = resolved.chain or infer_chain(types)
            renames, collisions = canonical_column_names(list(types), table_chain)
            if collisions:
                warnings.append(
                    f"{entry.label}: {len(collisions)} column(s) keep their chain suffix because the short name "
                    f"already exists (e.g. {list(collisions)[:3]})."
                )
            chains[entry.dataset_id] = table_chain
            plans.append((entry, resolved, inner, types, renames))
        seconds["resolve"] = time.perf_counter() - started

        known = {c for c in chains.values() if c}
        if len(known) > 1:
            raise ValueError(
                f"The projects' feature tables were measured on different preprocessing chains ({chains}); "
                "intensity features from different chains are not comparable (decision D13). Pick one chain "
                "every project has in the Feature table field."
            )

        def canonical(plan: tuple[Any, ...]) -> dict[str, str]:
            _entry, _resolved, _inner, types, renames = plan
            return {renames.get(c, c): t for c, t in types.items()}

        per_project = [canonical(p) for p in plans]
        measurements = [
            {c for c, t in cols.items() if _is_numeric(t) and group_name(c) is not None} for cols in per_project
        ]
        shared = set.intersection(*measurements)
        partial = sorted(set.union(*measurements) - shared)
        order = [c for c in per_project[0] if c in shared]
        if partial:
            warnings.append(
                f"{len(partial)} measurement column(s) are not in every project's table and are left out of the QC "
                f"(e.g. {partial[:3]})."
            )
        if not order:
            raise ValueError(
                "The projects share no numeric measurement column. Check that every project's features were "
                "extracted on the same chain with the same settings."
            )

        t_read = time.perf_counter()
        frames = []
        for index, (plan, cols) in enumerate(zip(plans, per_project, strict=True)):
            entry, _resolved, inner, _types, renames = plan
            progress(0.25 + 0.15 * index / len(plans), f"Loading {len(order)} features of {entry.label}")
            back = {v: k for k, v in renames.items()}
            keep = [c for c in cols if c in _SCENE_COLUMNS or c in _ID_COLUMNS or c in shared]
            keep += [c for c in cols if c not in keep and (c.startswith("Metadata_") or not _is_numeric(cols[c]))]
            select = ", ".join(
                f"{_ident(back.get(c, c))} AS {_ident(c)}" if back.get(c, c) != c else _ident(c) for c in keep
            )
            sql = (
                f"SELECT {select}, {_sql_text(entry.dataset_id)} AS dataset_id, "
                f"{_sql_text(entry.label)} AS dataset_name, "
                f"CAST({_sql_text(chains[entry.dataset_id])} AS VARCHAR) AS Metadata_FeatureChain "
                f"FROM ({inner}) AS p"
            )
            params: list[object] = []
            key = ", ".join(_ident(c) for c in keep if c in (*_SCENE_COLUMNS, "timepoint", "object_id"))
            if max_rows_per_project is not None and key:
                # Sample only when needed: a window over every wide row costs seconds.
                counted = con.execute(f"SELECT COUNT(*) FROM ({inner}) AS c").fetchone()
                if counted is not None and int(counted[0]) > max_rows_per_project:
                    sql += f" QUALIFY ROW_NUMBER() OVER (ORDER BY hash({key}, ?::BIGINT)) <= ?"
                    params = [int(seed), int(max_rows_per_project)]
                    warnings.append(
                        f"{entry.label}: {int(counted[0]):,} objects; a seeded sample of {max_rows_per_project:,} "
                        "is compared."
                    )
            if key:
                # The joins do not keep row order, and the QC samples by position: fix the order.
                sql += f" ORDER BY {key}"
            frames.append(con.execute(sql, params).fetch_df())
        seconds["read"] = time.perf_counter() - t_read
    finally:
        con.close()

    frame = pd.concat(frames, ignore_index=True, sort=False).copy()  # one block per dtype
    t_meta = time.perf_counter()
    scene_col = next((c for c in _SCENE_COLUMNS if c in frame.columns), None)
    metadata = pd.DataFrame()
    if scene_col is None:
        warnings.append("No scene column in the feature tables: batch metadata (instrument, date, well) not harvested.")
    else:
        harvested = []
        for index, (entry, plan) in enumerate(zip(entries, plans, strict=True)):
            progress(0.4 + 0.1 * index / len(entries), f"Harvesting batch metadata of {entry.label}")
            values = frame.loc[frame["dataset_id"] == entry.dataset_id, scene_col].dropna().unique()
            meta = harvest_project_metadata(
                entry.root,
                [str(v) for v in values],
                dataset_id=entry.dataset_id,
                features_file=plan[1].features_file,
                read_headers=read_headers,
                header_timeout_s=header_timeout_s,
                header_cache=Path(cache_root) / "batch_qc_headers.json" if cache_root is not None else None,
            )
            warnings.extend(f"{entry.label}: {w}" for w in meta.warnings)
            harvested.append(meta.to_frame())
        metadata = pd.concat(harvested, ignore_index=True, sort=False)
        if overrides is not None and not overrides.empty:
            metadata = apply_overrides(metadata, overrides)
        joinable = [
            c
            for c in metadata.columns
            if c.startswith("Metadata_")
            and not c.startswith("Metadata__")
            and c not in frame.columns
            and c != "Metadata_Project"
        ]
        right = metadata[["Metadata_Project", "scene_id", *joinable]].rename(
            columns={"Metadata_Project": "dataset_id", "scene_id": "__scene_raw"}
        )
        right = right.drop_duplicates(["dataset_id", "__scene_raw"])
        right = right.astype({"dataset_id": object, "__scene_raw": object})
        frame["dataset_id"] = frame["dataset_id"].astype(object)
        frame["__scene_raw"] = pd.Series([None if pd.isna(v) else str(v) for v in frame[scene_col]], dtype=object)
        frame = frame.merge(right, on=["dataset_id", "__scene_raw"], how="left", validate="many_to_one")
        frame = frame.drop(columns="__scene_raw")
    seconds["metadata"] = time.perf_counter() - t_meta
    seconds["total"] = time.perf_counter() - started
    progress(0.5, f"Loaded {len(frame):,} objects from {len(entries)} project(s)")
    return LoadedComparison(
        frame=frame,
        entries=tuple(entries),
        inputs=tuple(inputs),
        chains=chains,
        feature_columns=order,
        partial_columns=partial,
        metadata=metadata,
        warnings=warnings,
        seconds=seconds,
    )


# ---------------------------------------------------------------------------- batches


@dataclass(frozen=True)
class BatchDefinition:
    """The column the QC compares, how it was chosen, and the unit nested in it."""

    column: str
    source_columns: tuple[str, ...]
    label: str
    reason: str
    unit_column: str | None = "scene_key"


def _distinct(frame: pd.DataFrame, column: str) -> list[str]:
    return sorted({str(v) for v in frame[column].dropna().unique()})


def _composite(frame: pd.DataFrame, columns: Sequence[str]) -> tuple[pd.DataFrame, str]:
    if len(columns) == 1:
        return frame, columns[0]
    name = "+".join(columns)
    parts = frame[list(columns)]
    missing = parts.isna().any(axis=1).to_numpy()
    joined = [" | ".join(str(v) for v in row) for row in parts.itertuples(index=False)]
    out = frame.copy()
    out[name] = pd.Series([None if m else j for m, j in zip(missing, joined, strict=True)], index=frame.index)
    return out, name


def resolve_batch(frame: pd.DataFrame, mode: str, columns: Sequence[str] = ()) -> tuple[pd.DataFrame, BatchDefinition]:
    """Pick the batch column (decision D11) and return the frame carrying it.

    ``auto``: harvested instrument + acquisition date when every object has both
    and they give two or more batches; else one project = one batch; else (one
    project) one scene = one batch, with no unit nested in it. ``project``:
    ``dataset_name``. ``columns``: the given columns, joined with ``" | "`` when
    there are several.
    """
    n_projects = int(frame["dataset_id"].nunique()) if "dataset_id" in frame.columns else 0
    project_column = "dataset_name" if "dataset_name" in frame.columns else "dataset_id"
    if mode == "project":
        if n_projects < 2:
            raise ValueError("One project = one batch needs two or more projects; add another project.")
        return frame, BatchDefinition(project_column, ("dataset_id",), "One project = one batch", "Chosen in the form.")
    if mode == "columns":
        missing = [c for c in columns if c not in frame.columns]
        if missing:
            known = sorted(
                c for c in frame.columns if str(c).startswith("Metadata_") and not c.startswith("Metadata__")
            )
            raise ValueError(f"Batch column(s) {missing} are not in the loaded table. Columns available: {known}.")
        out, name = _composite(frame, columns)
        values = _distinct(out, name)
        if len(values) < 2:
            raise ValueError(
                f"{' + '.join(columns)} has {len(values)} value(s) ({values}); batch QC needs two or more batches."
            )
        return out, BatchDefinition(name, tuple(columns), " + ".join(columns), "Chosen in the form.")
    if mode != "auto":
        raise ValueError(f"Unknown batch definition {mode!r}; choose one of {list(BATCH_MODES)}.")
    present = [c for c in DEFAULT_BATCH_COLUMNS if c in frame.columns and frame[c].notna().any()]
    if len(present) == len(DEFAULT_BATCH_COLUMNS):
        out, name = _composite(frame, present)
        values = _distinct(out, name)
        unrecorded = int(out[name].isna().sum())
        if len(values) >= 2 and not unrecorded:
            return out, BatchDefinition(
                name, tuple(present), "Instrument + acquisition date", f"Harvested: {len(values)} distinct values."
            )
        if unrecorded:
            # As bfs qc_report (D11): batching by them would leave those objects, often a whole project, out.
            why = (
                f"Instrument and acquisition date are not recorded for every object ({unrecorded:,} object(s) without)"
            )
        else:
            seen = f"every project has {values[0]}" if values else "no project records them"
            why = f"Instrument and acquisition date do not separate the projects ({seen})"
    else:
        why = "Instrument and acquisition date were not harvested"
    if n_projects >= 2:
        return frame, BatchDefinition(project_column, ("dataset_id",), "One project = one batch", f"{why}.")
    if "scene_key" in frame.columns and frame["scene_key"].nunique() >= 2:
        return frame, BatchDefinition(
            "scene_key",
            ("scene_key",),
            "One scene = one batch (single project)",
            f"{why}, and one project was picked: each scene is compared with the others.",
            unit_column=None,
        )
    raise ValueError(f"{why}, and there is only one project with one scene: nothing to compare.")


def available_metadata_columns(columns: Iterable[object] | None) -> list[str]:
    """Batch-column suggestions: the defaults, then every other ``Metadata_*`` name in ``columns``."""
    names = [] if columns is None else [str(c) for c in columns]
    extra = [c for c in names if c.startswith("Metadata_") and not c.startswith("Metadata__")]
    return list(dict.fromkeys([*SUGGESTED_BATCH_COLUMNS, *extra]))


def batch_column_options(ctx: Any) -> list[str]:
    """The batch-column picker's options for the viewer's store now (it is swapped in place on a reload)."""
    store = getattr(ctx, "store", None)
    return available_metadata_columns(store.all_columns() if hasattr(store, "all_columns") else None)


def saved_batch_mode(workspace: ViewerWorkspace) -> str:
    """The batch definition a saved comparison reopens in: its own, else (an older file) the one its columns imply."""
    mode = workspace.batch_mode
    if mode is not None and mode in BATCH_MODES:
        return mode
    return "columns" if workspace.batch_columns else "auto"


# ---------------------------------------------------------------------------- run


@dataclass
class QCRun:
    """A finished batch-QC run with everything the export and correction steps need."""

    settings: RunSettings
    report: BatchQCReport
    frame: pd.DataFrame
    inputs: tuple[InputFile, ...]
    entries: tuple[ProjectEntry, ...]
    batch: BatchDefinition
    home: Path
    feature_columns: list[str]
    partial_columns: list[str]
    warnings: list[str]
    seconds: dict[str, float]


def run_comparison_qc(settings: RunSettings, env: DrawerEnv, progress: Progress = _no_progress) -> QCRun:
    """Load the projects, resolve the batches and run :func:`run_batch_qc` (the worker-thread body)."""
    from bfs2.analytics.batch_qc.engine import run_batch_qc
    from bfs2.analytics.multi_store import encode_scene

    started = time.perf_counter()
    home = workspace_dir(settings.workspace_name, env.workspaces_root)
    entries = _entries(settings.roots, settings.chain)
    overrides = None
    saved = home / "workspace.json"
    if saved.is_file():
        try:
            workspace = ViewerWorkspace.load(saved)
            kept = _overrides_for(workspace, entries)
            overrides = replace(workspace, projects=list(entries), batch_overrides=kept).overrides_frame()
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Batch QC: workspace %s overrides not applied: %s", saved, exc)
    loaded = load_comparison(
        entries,
        chain=settings.chain,
        cache_root=env.cache_root,
        read_headers=settings.read_headers,
        overrides=overrides,
        progress=progress,
    )
    frame, batch = resolve_batch(loaded.frame, settings.batch_mode, settings.batch_columns)
    warnings = list(loaded.warnings)
    biology = []
    for column in settings.biology_columns:
        if column == batch.column:
            warnings.append(f"Biology column {column!r} is the batch column; confounding not checked.")
            continue
        if column not in frame.columns or frame[column].isna().all():
            warnings.append(f"Biology column {column!r} has no values in the loaded table; confounding not checked.")
            continue
        biology.append(column)
    control = None
    if settings.control_column and settings.control_label:
        if settings.control_column not in frame.columns:
            raise ValueError(f"Control column {settings.control_column!r} is not in the loaded table.")
        control = (settings.control_column, settings.control_label)
    bridges = [c for c in ("Metadata_Well",) if c in frame.columns and c != batch.column]
    base = 0.5

    def engine_progress(_stage: str, current: int, total: int, message: str) -> None:
        progress(base + 0.5 * (current / max(total, 1)), message)

    qc_frame = frame
    unit_is_scene = batch.unit_column == "scene_key" and batch.column != "scene_key"
    if unit_is_scene and "scene_key" in frame.columns and frame["dataset_id"].nunique() > 1:
        # Units are grouped by (batch, scene_key) and scene names repeat across projects, so two
        # projects in one batch (same scope, same day) would merge their S0s into one unit.
        qc_frame = frame.copy(deep=False)
        qc_frame["scene_key"] = [
            None if pd.isna(scene) else encode_scene(str(dataset), str(scene))
            for dataset, scene in zip(frame["dataset_id"], frame["scene_key"], strict=True)
        ]

    t_qc = time.perf_counter()
    report = run_batch_qc(
        qc_frame,
        batch_column=batch.column,
        feature_columns=loaded.feature_columns,
        unit_column=batch.unit_column if batch.unit_column in frame.columns else None,
        bridge_columns=bridges,
        biology_columns=biology,
        control=control,
        rubric=settings.rubric,
        projects=[str(Path(r)) for r in settings.roots],
        progress_callback=engine_progress,
    )
    seconds = {**{f"load_{k}": v for k, v in loaded.seconds.items()}, "qc": time.perf_counter() - t_qc}
    seconds["total"] = time.perf_counter() - started
    return QCRun(
        settings=settings,
        report=report,
        frame=frame,
        inputs=loaded.inputs,
        entries=loaded.entries,
        batch=batch,
        home=home,
        feature_columns=loaded.feature_columns,
        partial_columns=loaded.partial_columns,
        warnings=warnings,
        seconds=seconds,
    )


# ---------------------------------------------------------------------------- outputs


def _refuse_features_dir(path: Path) -> None:
    if "features" in {p.lower() for p in path.resolve().parts}:
        raise ValueError(
            f"Refusing to write into {path}: it is under a 'features' folder, which the Data Viewer and later "
            "stages read as feature tables. Pick a folder outside it."
        )


def export_qc_report(run: QCRun, out_dir: str | Path) -> tuple[Path, Path]:
    """Write the HTML/JSON/CSV report into the NEW folder ``out_dir`` and zip it beside; returns (html, zip)."""
    from bfs2.analytics.batch_qc.report import export_report, zip_report

    target = Path(out_dir)
    _refuse_features_dir(target)
    title = f"Batch QC: {len(run.report.batches)} batches ({run.batch.label})"
    exported = export_report(run.report, target, frame=run.frame, inputs=run.inputs, title=title)
    if exported.html is None:
        raise RuntimeError(f"The report in {target} has no HTML file; formats skipped: {exported.skipped}.")
    return exported.html, zip_report(target)


def correction_targets(report: BatchQCReport) -> list[Recommendation]:
    """Recommendations a corrected table can be written for (``action_kind == "correct"``)."""
    return [r for r in report.recommendations if r.action_kind == "correct" and r.method and r.params.get("columns")]


def write_correction(run: QCRun, recommendation_id: str, *, now: datetime | None = None) -> Path:
    """Apply one recommended correction to every row the QC compared and write it under the workspace.

    Rows without a batch value and batches too small to score are left out of the QC,
    and so of the corrected table (a note in the provenance says how many).
    Writes ``<workspace>/batch_corrected/<stamp>_<method>/features_corrected.parquet``
    plus ``provenance.json``; never under a ``features/`` folder, never over an
    existing directory. Refuses anything but a ``correct`` recommendation, so a
    confounded or unattributable design (which yields none) is never corrected.
    """
    from bfs2.analytics.batch_qc.corrections import (
        DEFAULT_ID_COLUMNS,
        CorrectionProvenance,
        correct,
        default_corrected_dir,
        write_corrected_table,
    )
    from bfs2.analytics.batch_qc.metrics import batch_labels

    rec = next((r for r in correction_targets(run.report) if r.id == recommendation_id), None)
    if rec is None or rec.method is None:
        raise ValueError(
            f"Recommendation {recommendation_id!r} is not a feature correction; only 'correct' recommendations "
            "(a technical effect the engine could attribute) can be written as a corrected table."
        )
    params = rec.params
    batch_column = str(params["batch_column"])
    left_out = set(run.report.params.get("batches_left_out") or {})
    compared = [b is not None and b not in left_out for b in batch_labels(run.frame, batch_column)]
    frame = run.frame if all(compared) else run.frame[compared]
    control_mask = None
    if params.get("control_column"):
        # As the engine matched them: the column's values as text against the label.
        control_mask = batch_labels(frame, params["control_column"]) == str(params.get("control_label"))
    outcome = correct(
        frame,
        list(params["columns"]),
        rec.method,
        batch_column,
        control_mask=control_mask,
        covariates=tuple(params.get("covariates") or ()),
    )
    evaluations = [e for e in rec.evidence.get("evaluations", []) or [] if e.get("method") == rec.method]
    best = evaluations[0] if evaluations else {}
    notes: tuple[str, ...] = (
        f"Written from the Data Viewer batch-QC drawer for recommendation {rec.id!r}.",
        "metrics_before/metrics_after were measured on the QC sample, not the whole table.",
    )
    if not all(compared):
        notes += (
            f"{compared.count(False)} row(s) without a {batch_column} value or in a batch too small to score "
            "were left out, as in the QC.",
        )
    provenance = CorrectionProvenance(
        inputs=run.inputs,
        batch_columns=run.batch.source_columns,
        metrics_before=dict(best.get("before") or {}),
        metrics_after=dict(best.get("after") or {}),
        rubric=run.report.rubric,
        notes=notes,
    )
    ids = [c for c in DEFAULT_ID_COLUMNS if c in run.frame.columns]
    out_dir = default_corrected_dir(run.home, rec.method, now=now)
    return write_corrected_table(outcome, ids, out_dir, provenance)


# ---------------------------------------------------------------------------- jobs


@dataclass
class Job:
    """One background job (run, export or correct) and its live state."""

    id: str
    kind: str
    status: str = "running"
    progress: float = 0.0
    message: str = ""
    started: float = field(default_factory=time.monotonic)
    finished: float | None = None
    result: Any = None
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class JobRegistry:
    """Worker threads for the drawer's slow steps, polled by the page.

    One job runs at a time. The newest finished run is kept until a newer run
    finishes, however many exports and corrections follow it (they need it); an
    older run is dropped then, since each holds its whole loaded table. Of the
    other finished jobs the newest ``keep`` are kept.
    """

    def __init__(self, keep: int = 6) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._keep = keep

    def start(
        self,
        kind: str,
        work: Callable[[Progress], Any],
        *,
        message: str = "Starting",
        meta: Mapping[str, Any] | None = None,
        background: bool = True,
    ) -> str:
        """Run ``work(progress)`` on a daemon thread (inline with ``background=False``); returns the job id."""
        with self._lock:
            busy = next((j for j in self._jobs.values() if j.status == "running"), None)
            if busy is not None:
                raise RuntimeError(f"A {busy.kind} job is still running; wait for it to finish.")
            job = Job(id=uuid.uuid4().hex[:12], kind=kind, message=message, meta=dict(meta or {}))
            self._jobs[job.id] = job

        def progress(fraction: float, text: str) -> None:
            with self._lock:
                job.progress = min(max(float(fraction), 0.0), 1.0)
                job.message = text

        def target() -> None:
            try:
                result = work(progress)
            except Exception as exc:  # noqa: BLE001 - a job failure is shown on the page; the traceback is logged
                logger.exception("Batch QC %s job failed", kind)
                with self._lock:
                    job.status, job.error, job.finished = "error", f"{type(exc).__name__}: {exc}", time.monotonic()
            else:
                with self._lock:
                    job.status, job.result, job.progress, job.finished = "done", result, 1.0, time.monotonic()
            self._evict()

        if background:
            threading.Thread(target=target, name=f"bfs-batch-qc-{kind}", daemon=True).start()
        else:
            target()
        return job.id

    def _evict(self) -> None:
        with self._lock:
            finished = sorted((j for j in self._jobs.values() if j.status != "running"), key=lambda j: j.started)
            runs = [j for j in finished if j.kind == "run" and j.status == "done"]
            others = [j for j in finished if not (j.kind == "run" and j.status == "done")]
            for job in [*runs[:-1], *others[: max(len(others) - self._keep, 0)]]:
                del self._jobs[job.id]

    def get(self, job_id: str | None) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id) if job_id else None

    def snapshot(self, job_id: str | None) -> dict[str, Any] | None:
        """A JSON-safe copy of the job's state, or None for an unknown id."""
        with self._lock:
            job = self._jobs.get(job_id) if job_id else None
            if job is None:
                return None
            end = job.finished if job.finished is not None else time.monotonic()
            return {
                "id": job.id,
                "kind": job.kind,
                "status": job.status,
                "progress": job.progress,
                "message": job.message,
                "elapsed": end - job.started,
                "error": job.error,
            }


def progress_view(snapshot: Mapping[str, Any] | None) -> tuple[int, str, bool]:
    """``(percent, text, finished)`` for the progress bar of a job snapshot."""
    if snapshot is None:
        return 0, "", True
    elapsed = f"{snapshot.get('elapsed', 0.0):.0f} s"
    if snapshot["status"] == "error":
        return 100, f"Failed after {elapsed}: {snapshot.get('error')}", True
    if snapshot["status"] == "done":
        return 100, f"Done in {elapsed}.", True
    return int(round(100 * float(snapshot.get("progress") or 0.0))), f"{snapshot.get('message')} ({elapsed})", False


# ---------------------------------------------------------------------------- report view models

_GRADE_COLOR = {"none": "green", "mild": "blue", "moderate": "yellow", "severe": "red", "n/a": "gray"}
_ATTRIBUTION_COLOR = {
    "technical-confirmed": "red",
    "technical-likely": "orange",
    "between-unit": "teal",
    "unattributable": "grape",
    "none": "green",
}
_ACTION_COLOR = {"correct": "blue", "reprocess": "orange", "design": "red", "none": "green"}
_MIXING_LABELS = {
    "pca_batch_r2": "PCA batch R2",
    "ilisi": "iLISI (1 = mixed)",
    "classifier_skill": "Batch-classifier skill",
}


def _fmt(value: float | None, digits: int = _UI_DIGITS) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def grade_rule(value: float | None, thresholds: tuple[float, float, float], name: str) -> str:
    """The value, its grade and the cut-off band that produced it: ``median eps2 0.150: severe (>= 0.14)``."""
    if value is None:
        return f"{name} n/a"
    a, b, c = thresholds
    if value < a:
        band = f"none (< {a:g})"
    elif value < b:
        band = f"mild ({a:g} to {b:g})"
    elif value < c:
        band = f"moderate ({b:g} to {c:g})"
    else:
        band = f"severe (>= {c:g})"
    return f"{name} {_fmt(value)}: {band}"


def _channel_names(report: BatchQCReport) -> dict[str, str]:
    """``{"C0": "488"}`` from the per-batch ``Metadata_Ch<i>_Name`` values, when every batch agrees."""
    names: dict[str, str] = {}
    for column, per_batch in (report.params.get("batch_metadata") or {}).items():
        match = re.fullmatch(r"Metadata_Ch(\d+)_Name", str(column))
        values = {v for v in (per_batch or {}).values() if v}
        if match and len(values) == 1:
            names[f"C{match.group(1)}"] = str(values.pop())
    return names


def group_title(group: GroupStat, channel_names: Mapping[str, str]) -> str:
    """``channel C0 intensity (488)``; intensity groups include their texture features."""
    from bfs2.analytics.batch_qc.recommend import group_label

    label = group_label(group.group)
    if group.kind == "intensity":
        label += " + texture"
    name = channel_names.get(group.channel or "")
    return f"{label} ({name})" if name else label


def _bridge_units(group: GroupStat) -> str:
    units = sorted({b.unit for b in group.bridges if b.eps2_median is not None})
    column = next((b.column for b in group.bridges), "")
    noun = "well" if column == "Metadata_Well" else "unit"
    return f"{noun}{'s' if len(units) != 1 else ''} {', '.join(units)}" if units else "units"


def attribution_text(group: GroupStat) -> str:
    """Plain-language attribution of one group."""
    units = _bridge_units(group)
    return {
        "technical-confirmed": f"Technical batch effect, confirmed by bridge {units}",
        "technical-likely": "Likely technical: no bridge well, and batch is not confounded with biology",
        "between-unit": f"Between wells, not technical: the bridge {units} agree across batches",
        "unattributable": "Cannot be attributed: no bridge well, and batch goes with biology",
        "none": "No batch effect",
    }.get(group.attribution, group.attribution)


def group_rows(report: BatchQCReport) -> list[dict[str, Any]]:
    """One row per feature group, worst first, with every number next to its cut-off."""
    rubric = report.rubric
    names = _channel_names(report)
    groups = sorted(report.groups, key=lambda g: (-(GRADES.index(g.grade) if g.grade in GRADES else -1), g.group))
    rows = []
    for g in groups:
        rows.append(
            {
                "group": g.group,
                "title": group_title(g, names),
                "n_features": g.n_features,
                "grade": g.grade,
                "grade_color": _GRADE_COLOR.get(g.grade, "gray"),
                "attribution": g.attribution,
                "attribution_text": attribution_text(g),
                "attribution_color": _ATTRIBUTION_COLOR.get(g.attribution, "gray"),
                "eps2": grade_rule(g.eps2_median, rubric.eps2, "median eps2"),
                "bridge": grade_rule(g.bridge_residual, rubric.eps2, "bridge eps2")
                if g.bridge_residual is not None
                else "no bridge",
                "skill": grade_rule(g.classifier_skill, rubric.classifier_skill, "classifier skill"),
                "omega2": grade_rule(g.unit_omega2_median, rubric.unit_omega2, "unit omega2"),
                "acquisition_sensitive": g.acquisition_sensitive,
                "reasons": list(g.reasons),
            }
        )
    return rows


def mixing_rows(report: BatchQCReport) -> list[dict[str, str]]:
    """Per group: PCA batch R2, iLISI and classifier skill (with its cut-offs)."""
    by = {(m.group, m.metric): m for m in report.mixing}
    names = _channel_names(report)
    rows = []
    for g in report.groups:
        cells = {"group": group_title(g, names)}
        for metric, label in _MIXING_LABELS.items():
            stat = by.get((g.group, metric))
            value = None if stat is None else stat.value
            cells[label] = (
                grade_rule(value, report.rubric.classifier_skill, "")
                if metric == "classifier_skill"
                else _fmt(value, 2).strip()
            ).strip()
        rows.append(cells)
    return rows


def confounding_rows(report: BatchQCReport) -> list[dict[str, str]]:
    """The batch/biology confounding verdict per biology column, in plain language."""
    design = report.design
    rubric = report.rubric
    if design is None or not design.confounding:
        return [
            {
                "column": "(none)",
                "value": "n/a",
                "verdict": "No biology column with values in two or more batches; confounding not checked.",
                "color": "gray",
            }
        ]
    rows = []
    for stat in design.confounding:
        v = stat.cramers_v
        if v is None:
            verdict, color = "Could not be measured (too few cells per level).", "gray"
        elif v >= rubric.confounding_v_high:
            verdict, color = (
                f"Confounded (V >= {rubric.confounding_v_high:g}): batch and {stat.column} go together, so no "
                "correction is applied automatically.",
                "red",
            )
        elif v >= rubric.confounding_v_low:
            verdict, color = (
                f"Partly confounded ({rubric.confounding_v_low:g} <= V < {rubric.confounding_v_high:g}): corrections "
                f"must protect {stat.column}.",
                "yellow",
            )
        else:
            verdict, color = f"Not confounded (V < {rubric.confounding_v_low:g}).", "green"
        if stat.confined_levels:
            verdict += f" Levels in one batch only: {', '.join(stat.confined_levels[:6])}."
        rows.append({"column": stat.column, "value": _fmt(v, 2), "verdict": verdict, "color": color})
    return rows


def evaluation_rows(report: BatchQCReport) -> dict[str, list[dict[str, Any]]]:
    """Before -> after numbers of every evaluated correction candidate, by group (rank 1 first)."""
    out: dict[str, list[dict[str, Any]]] = {}
    for rec in report.recommendations:
        for e in rec.evidence.get("evaluations", []) or []:
            before, after = e.get("before") or {}, e.get("after") or {}
            residual = str(e.get("residual_metric") or "bridge_residual")

            def change(metric: str, b: Mapping[str, Any] = before, a: Mapping[str, Any] = after) -> str:
                return f"{_fmt(b.get(metric))} -> {_fmt(a.get(metric))}"

            out.setdefault(str(e.get("group")), []).append(
                {
                    "rank": e.get("rank"),
                    "method": e.get("method"),
                    "n_columns": len(e.get("columns") or ()),
                    "residual_name": "bridge eps2" if residual == "bridge_residual" else "median eps2",
                    "residual": change(residual),
                    "skill": change("classifier_skill"),
                    "ilisi": change("ilisi"),
                    "biology": change("biology_eps2"),
                    "resolved": bool(e.get("resolved")),
                    "harms": "; ".join(e.get("harms") or ()) or (e.get("error") or ""),
                }
            )
    for rows in out.values():
        rows.sort(key=lambda r: (r["rank"] is None, r["rank"] or 0))
    return out


def _evaluations_by_group(report: BatchQCReport) -> dict[str, list[dict[str, Any]]]:
    found: dict[str, list[dict[str, Any]]] = {}
    for rec in report.recommendations:
        for e in rec.evidence.get("evaluations", []) or []:
            found.setdefault(str(e.get("group")), []).append(e)
    return found


def _dark_figure(
    figure: Mapping[str, Any], height: int = 300, labels: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """A report figure restyled for the viewer: transparent background, neutral text, fixed height.

    ``labels`` renames x categories (``intensity:C0`` -> ``channel C0 intensity + texture (488)``).
    """
    data = [
        {**trace, "x": [labels.get(x, x) for x in trace["x"]]} if labels and isinstance(trace.get("x"), list) else trace
        for trace in figure.get("data") or []
    ]
    layout = dict(figure.get("layout") or {})
    axis = {"gridcolor": "rgba(134,142,150,0.25)", "zerolinecolor": "rgba(134,142,150,0.4)"}
    layout.update(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#909296", "size": 11},
        height=height,
        xaxis={**axis, **(layout.get("xaxis") or {})},
        yaxis={**axis, **(layout.get("yaxis") or {})},
    )
    return {"data": data, "layout": layout}


# ---------------------------------------------------------------------------- dash layout


def _table(dmc: Any, html: Any, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> Any:
    return dmc.Table(
        [
            html.Thead(html.Tr([html.Th(h) for h in header])),
            html.Tbody([html.Tr([html.Td(c) for c in row]) for row in rows]),
        ],
        striped=True,
        highlightOnHover=True,
        withTableBorder=True,
        style={"fontSize": 12},
    )


def _section(dmc: Any, title: str, *children: Any) -> Any:
    return dmc.Stack([dmc.Title(title, order=5), *children], gap=6)


def render_results(run: QCRun) -> list[Any]:
    """The results panel of a finished run (Dash components)."""
    import dash_mantine_components as dmc
    from dash import dcc, html

    from bfs2.analytics.batch_qc.recommend import command_shell_label
    from bfs2.analytics.batch_qc.report import _python_call, evaluation_figure, group_eps2_figure

    report = run.report
    names = _channel_names(report)
    worst = next((g for g in report.groups if g.group == report.overall_group), None)
    headline = (
        f"{group_title(worst, names)}: {report.overall_grade}. {attribution_text(worst)}."
        if worst is not None
        else f"Overall {report.overall_grade}: {report.overall_reason}."
    )
    n_rows = {b: report.batch_n.get(b, 0) for b in report.batches}
    metadata = report.params.get("batch_metadata") or {}
    shown_meta = [
        c
        for c in (
            "Metadata_FeatureChain",
            "Metadata_Instrument",
            "Metadata_AcquisitionDate",
            "Metadata_BlackReference",
            "Metadata_Plate",
        )
        if c in metadata
    ]
    out: list[Any] = [
        dmc.Alert(
            [
                dmc.Text(headline, size="sm", fw=600),
                dmc.Text(f"Why: {report.overall_reason}.", size="xs"),
            ],
            title=dmc.Group(
                [
                    dmc.Text("Overall grade", fw=700),
                    dmc.Badge(report.overall_grade, color=_GRADE_COLOR.get(report.overall_grade, "gray")),
                ],
                gap=8,
            ),
            color=_GRADE_COLOR.get(report.overall_grade, "gray"),
            id="bq-overall",
        ),
        _section(
            dmc,
            "Batches",
            dmc.Text(f"{run.batch.label} ({report.batch_column}). {run.batch.reason}", size="xs", c="dimmed"),
            _table(
                dmc,
                html,
                ["Batch", "Objects", *[c.removeprefix("Metadata_") for c in shown_meta]],
                [[b, f"{n_rows[b]:,}", *[str(metadata[c].get(b) or "") for c in shown_meta]] for b in report.batches],
            ),
        ),
    ]
    rows = group_rows(report)
    out.append(
        _section(
            dmc,
            "Severity by feature group",
            dmc.Text(
                "A group's grade is the worse of its median eps2 and its batch-classifier skill. Each number is "
                "printed with the cut-off band that graded it (edit the cut-offs under Thresholds).",
                size="xs",
                c="dimmed",
            ),
            _table(
                dmc,
                html,
                ["Feature group", "Grade", "What it means", "Numbers and cut-offs"],
                [
                    [
                        dmc.Stack(
                            [
                                dmc.Text(r["title"], size="sm", fw=600),
                                dmc.Text(f"{r['n_features']} features", size="xs", c="dimmed"),
                            ],
                            gap=0,
                        ),
                        dmc.Badge(
                            r["grade"],
                            color=r["grade_color"],
                            id={"type": "bq-grade", "index": r["group"]},
                            style={"minWidth": 84},
                        ),
                        dmc.Text(r["attribution_text"], size="xs", fw=600, c=r["attribution_color"]),
                        dmc.Stack(
                            [dmc.Text(t, size="xs") for t in (r["eps2"], r["bridge"], r["skill"], r["omega2"])],
                            gap=0,
                        ),
                    ]
                    for r in rows
                ],
            ),
            dcc.Graph(
                figure=_dark_figure(
                    group_eps2_figure(report),
                    labels={
                        g.group: g.group.replace(":", " ") + (f" ({names[g.channel]})" if g.channel in names else "")
                        for g in report.groups
                    },
                ),
                config={"displaylogo": False},
                style={"height": 300},
            ),
        )
    )
    mixing = mixing_rows(report)
    if mixing:
        labels = list(_MIXING_LABELS.values())
        out.append(
            _section(
                dmc,
                "Batch mixing",
                dmc.Text(
                    "How separable the batches are from many features at once: PCA batch R2 (share of variance "
                    "batch explains), iLISI (1 = batches fully mixed among neighbours), batch-classifier skill "
                    "(0 = chance).",
                    size="xs",
                    c="dimmed",
                ),
                _table(dmc, html, ["Feature group", *labels], [[r["group"], *[r[k] for k in labels]] for r in mixing]),
            )
        )
    design = report.design
    bridges = (
        [
            f"{b.label}: {', '.join(f'{x} ({n:,} cells)' for x, n in zip(b.batches, b.n_cells, strict=False))}"
            for b in design.bridges
        ]
        if design is not None
        else []
    )
    out.append(
        _section(
            dmc,
            "Design: bridges and confounding",
            dmc.Text(
                ("Bridge units (the same well imaged in two batches): " + "; ".join(bridges))
                if bridges
                else "No well was imaged in two batches, so technical and biological differences cannot be separated.",
                size="sm",
            ),
            _table(
                dmc,
                html,
                ["Biology column", "Cramér's V", "Verdict"],
                [
                    [r["column"], r["value"], dmc.Text(r["verdict"], size="xs", c=r["color"])]
                    for r in confounding_rows(report)
                ],
            ),
        )
    )
    targets = {r.id for r in correction_targets(report)}
    cards = []
    for number, rec in enumerate(report.recommendations, 1):
        body: list[Any] = [
            dmc.Group(
                [
                    dmc.Text(f"{number}. {rec.title}", fw=600, size="sm"),
                    dmc.Badge(rec.action_kind, color=_ACTION_COLOR.get(rec.action_kind, "gray"), variant="light"),
                ],
                gap=8,
            ),
            dmc.Text(rec.plain_text, size="sm"),
        ]
        if rec.method:
            columns = rec.params.get("columns") or []
            body.append(
                dmc.Text(
                    f"Transform: {rec.method} on {len(columns)} column(s), batch column {rec.params.get('batch_column')}",
                    size="xs",
                    fw=600,
                )
            )
        call = _python_call(rec)
        if call:
            body.append(dmc.Code(call, block=True))
        if rec.cli:
            shell = command_shell_label(rec.cli)  # Windows: PowerShell quoting, which cmd.exe reads differently
            if shell:
                body.append(dmc.Text(f"{shell}:", size="xs", c="dimmed"))
            body.append(dmc.Code(rec.cli, block=True))
        body.extend(dmc.Text(f"Caveat: {c}", size="xs", c="dimmed") for c in rec.caveats)
        if rec.id in targets:
            body.append(
                dmc.Button(
                    "Write corrected table",
                    id={"type": IDS.apply, "index": rec.id},
                    size="xs",
                    variant="light",
                    style={"alignSelf": "flex-start"},
                )
            )
        cards.append(dmc.Paper(dmc.Stack(body, gap=6), withBorder=True, p="sm", radius="md"))
    out.append(
        _section(
            dmc,
            "Recommendations",
            dmc.Text("In order: upstream fixes first, a feature-level correction last.", size="xs", c="dimmed"),
            *(cards or [dmc.Text("Nothing needs attention under the current cut-offs.", size="sm")]),
        )
    )
    evaluations = evaluation_rows(report)
    raw = _evaluations_by_group(report)
    if evaluations:
        blocks: list[Any] = [
            dmc.Text(
                "Each candidate correction was applied to the QC sample and the group measured again "
                "(before -> after). Rank 1 is the one recommended; a candidate with harms is not ranked.",
                size="xs",
                c="dimmed",
            )
        ]
        for group, rows_ in evaluations.items():
            stat = next((g for g in report.groups if g.group == group), None)
            blocks.append(dmc.Text(group_title(stat, names) if stat else group, fw=600, size="sm"))
            blocks.append(
                _table(
                    dmc,
                    html,
                    [
                        "Rank",
                        "Method",
                        "Features",
                        rows_[0]["residual_name"],
                        "Classifier skill",
                        "iLISI",
                        "Biology eps2",
                        "Resolved",
                        "Harms",
                    ],
                    [
                        [
                            r["rank"] or "-",
                            r["method"],
                            r["n_columns"],
                            r["residual"],
                            r["skill"],
                            r["ilisi"],
                            r["biology"],
                            "yes" if r["resolved"] else "no",
                            r["harms"],
                        ]
                        for r in rows_
                    ],
                )
            )
            figure = evaluation_figure(group, raw.get(group, []))
            if figure is not None:
                blocks.append(
                    dcc.Graph(figure=_dark_figure(figure, 280), config={"displaylogo": False}, style={"height": 280})
                )
        out.append(_section(dmc, "Corrections: before and after", *blocks))
    notes = [*run.warnings, *report.warnings]
    if run.partial_columns:
        notes.append(f"{len(run.partial_columns)} column(s) not in every project were left out.")
    load_s = run.seconds.get("load_total", 0.0)
    footer = (
        f"{sum(report.batch_n.values()):,} objects, {len(run.feature_columns)} shared measurement columns, "
        f"{len(report.features)} scored. Loaded in {load_s:.1f} s, QC in {run.seconds.get('qc', 0.0):.1f} s."
    )
    out.append(dmc.Text(footer, size="xs", c="dimmed", id="bq-footer"))
    if notes:
        out.append(
            dmc.Accordion(
                dmc.AccordionItem(
                    [
                        dmc.AccordionControl(f"Notes and warnings ({len(notes)})"),
                        dmc.AccordionPanel(dmc.Stack([dmc.Text(n, size="xs") for n in notes], gap=4)),
                    ],
                    value="notes",
                ),
                variant="contained",
            )
        )
    return out


def components(ctx: Any) -> list[Any]:
    """The header button (first), then the drawer and its stores/interval/download."""
    return [header_button(), *drawer_components(ctx)]


def header_button() -> Any:
    """The "Batch QC" button that opens the drawer (the header's right-hand group holds it)."""
    import dash_mantine_components as dmc

    return dmc.Button("Batch QC", id=IDS.open, variant="light", size="xs")


def drawer_components(ctx: Any) -> list[Any]:
    """The drawer, its stores, its interval and its download, for the app layout beside the context menu.

    The interval sits outside the drawer on purpose: a closed Drawer unmounts its
    children, and an interval inside it would stop ticking.
    """
    import dash_mantine_components as dmc
    from dash import dcc, html

    env = drawer_env(ctx)
    current = [_posix(r) for r in env.current_roots]
    rubric = SeverityRubric()

    def cuts(values: tuple[float, float, float]) -> str:
        return ", ".join(f"{v:g}" for v in values)

    form = dmc.Stack(
        [
            dmc.Text(
                "Compare projects for batch effects: which feature groups shift between batches, whether imaging "
                "or the wells cause it, and what to do about it. Nothing is written into the projects.",
                size="xs",
                c="dimmed",
            ),
            dmc.Group(
                [
                    dmc.Select(
                        id=IDS.ws_select,
                        label="Saved comparison",
                        placeholder="Open a saved set of projects",
                        data=[],
                        clearable=True,
                        searchable=True,
                        style={"flex": 1},
                    ),
                    dmc.TextInput(id=IDS.ws_name, label="Name", value=DEFAULT_WORKSPACE_NAME, style={"flex": 1}),
                    dmc.Button("Save", id=IDS.ws_save, variant="light", size="sm"),
                ],
                align="flex-end",
                gap=8,
            ),
            dmc.Text(id=IDS.ws_status, size="xs", c="dimmed"),
            dmc.MultiSelect(
                id=IDS.projects,
                label="Projects",
                description="The current project and any others with a features table.",
                data=project_options(current, current),
                value=current,
                searchable=True,
                clearable=True,
            ),
            dmc.Group(
                [
                    dmc.TextInput(
                        id=IDS.add_path,
                        placeholder="Add a project folder (paste its path)",
                        style={"flex": 1},
                    ),
                    dmc.Button("Add", id=IDS.add, variant="default", size="sm"),
                ],
                gap=8,
                align="flex-start",
            ),
            dmc.Select(
                id=IDS.chain,
                label="Feature table (preprocessing chain)",
                description="One chain for every project; a non-denoised chain is preferred for intensities.",
                data=[],
                value=None,
                allowDeselect=False,
            ),
            dmc.Text("Batches", size="sm", fw=600),
            dmc.SegmentedControl(
                id=IDS.batch_mode,
                data=[{"value": k, "label": v} for k, v in BATCH_MODES.items()],
                value="auto",
                size="xs",
                fullWidth=True,
            ),
            dmc.TagsInput(
                id=IDS.batch_columns,
                label="Batch columns",
                description="Metadata_* columns whose values define a batch (several are combined).",
                data=list(SUGGESTED_BATCH_COLUMNS),
                value=[],
                disabled=True,
            ),
            dmc.TagsInput(
                id=IDS.biology,
                label="Biology columns to protect",
                description="Checked for confounding with batch and kept by corrections.",
                data=["predicted_class", "Metadata_Treatment", "Metadata_Well"],
                value=["predicted_class"],
            ),
            dmc.Group(
                [
                    dmc.TextInput(
                        id=IDS.control_column, label="Control column", placeholder="optional", style={"flex": 1}
                    ),
                    dmc.TextInput(
                        id=IDS.control_label, label="Control label", placeholder="optional", style={"flex": 1}
                    ),
                ],
                gap=8,
            ),
            dmc.Checkbox(
                id=IDS.headers,
                label="Read instrument and channel settings from the source files (slow over the network)",
                checked=False,
                size="xs",
            ),
            dmc.Accordion(
                dmc.AccordionItem(
                    [
                        dmc.AccordionControl("Thresholds (mild, moderate, severe)"),
                        dmc.AccordionPanel(
                            dmc.Group(
                                [
                                    dmc.TextInput(
                                        id=IDS.rubric_eps2, label="eps2", value=cuts(rubric.eps2), style={"flex": 1}
                                    ),
                                    dmc.TextInput(
                                        id=IDS.rubric_omega,
                                        label="unit omega2",
                                        value=cuts(rubric.unit_omega2),
                                        style={"flex": 1},
                                    ),
                                    dmc.TextInput(
                                        id=IDS.rubric_skill,
                                        label="classifier skill",
                                        value=cuts(rubric.classifier_skill),
                                        style={"flex": 1},
                                    ),
                                ],
                                gap=8,
                            )
                        ),
                    ],
                    value="rubric",
                ),
                variant="contained",
            ),
            dmc.Group(
                [
                    dmc.Button("Run batch QC", id=IDS.run, size="sm"),
                    dmc.Text(id=IDS.start_msg, size="xs", c="red", style={"flex": 1}),
                ],
                gap=8,
            ),
            dmc.Progress(id=IDS.progress, value=0, size="sm"),
            dmc.Text(id=IDS.progress_text, size="xs", c="dimmed"),
        ],
        gap=8,
    )
    outputs = dmc.Stack(
        [
            dmc.Divider(),
            dmc.Text("Report and corrected table", size="sm", fw=600),
            dmc.Group(
                [
                    dmc.TextInput(
                        id=IDS.export_dir,
                        label="Report folder (a new folder; the zip is written beside it)",
                        placeholder="Run batch QC first",
                        style={"flex": 1},
                    ),
                    dmc.Button("Export HTML report", id=IDS.export, size="sm", variant="light", disabled=True),
                    dmc.Button("Download .zip", id=IDS.download, size="sm", variant="default", disabled=True),
                ],
                align="flex-end",
                gap=8,
            ),
            dmc.Text(id=IDS.export_status, size="xs"),
            dmc.Text(
                "Corrected tables are written to the comparison's folder (never into a project's features/); use "
                "the Write corrected table button of a correction recommendation.",
                size="xs",
                c="dimmed",
            ),
            dmc.Text(id=IDS.correct_status, size="xs"),
        ],
        gap=8,
    )
    drawer = dmc.Drawer(
        id=IDS.drawer,
        title=dmc.Text("Batch QC", fw=700),
        opened=False,
        position="right",
        size=880,
        padding="md",
        children=dmc.Stack([form, html.Div(id=IDS.results), outputs], gap=12),
    )
    # The stores that start empty have no ``data`` at all: a dcc.Store mounted with
    # data=None writes it back on mount, which ran _chains (a features-table scan of
    # every project) on each page load.
    return [
        drawer,
        dcc.Store(id=IDS.chain_pref),
        dcc.Store(id=IDS.job),
        dcc.Store(id=IDS.result),
        dcc.Store(id=IDS.current, data=current),
        dcc.Interval(id=IDS.interval, interval=500, disabled=True),
        dcc.Download(id=IDS.dl),
    ]


# ---------------------------------------------------------------------------- dash callbacks


def _default_report_dir(home: str | Path) -> str:
    from bfs2.analytics.batch_qc.report import default_report_dir

    return default_report_dir(home).as_posix()


def register(app: Any, ctx: Any, *, registry: JobRegistry | None = None) -> None:
    """Register the drawer's callbacks on ``app`` (ids from :func:`components`)."""
    from dash import ALL, Input, Output, State, dcc, no_update
    from dash import ctx as dash_ctx

    env = drawer_env(ctx)
    jobs = registry or JobRegistry()
    # The zips this drawer wrote: bq-result lives in the browser, so its path is only a key here.
    written_zips: set[str] = set()

    def current_roots() -> list[str]:
        # Read on every call, never once here: the launcher swaps the store in place
        # ("Update comparison"), and the drawer must offer the window's projects NOW.
        return [_posix(r) for r in drawer_env(ctx).current_roots]

    @app.callback(Output(IDS.drawer, "opened"), Input(IDS.open, "n_clicks"), prevent_initial_call=True)
    def _open(n_clicks: int | None) -> bool:
        return bool(n_clicks)

    @app.callback(
        Output(IDS.projects, "data"),
        Output(IDS.projects, "value"),
        Output(IDS.add_path, "value"),
        Output(IDS.add_path, "error"),
        Output(IDS.ws_name, "value"),
        Output(IDS.chain_pref, "data"),
        Output(IDS.batch_mode, "value"),
        Output(IDS.batch_columns, "value"),
        Output(IDS.current, "data"),
        Output(IDS.batch_columns, "data"),
        Input(IDS.drawer, "opened"),
        Input(IDS.add, "n_clicks"),
        Input(IDS.ws_select, "value"),
        State(IDS.add_path, "value"),
        State(IDS.projects, "value"),
        State(IDS.projects, "data"),
        State(IDS.current, "data"),
        prevent_initial_call=True,
    )
    def _projects(opened, _add, ws_value, add_path, value, data, seen):
        trigger = dash_ctx.triggered_id
        known = [str(o["value"]) for o in (data or []) if isinstance(o, dict) and o.get("value")]
        selected = [str(v) for v in (value or [])]
        keep = (no_update,) * 10
        if trigger == IDS.drawer:
            if not opened:
                return keep
            fresh = drawer_env(ctx)
            current = [_posix(r) for r in fresh.current_roots]
            saved_roots = []
            for name in list_workspaces(env.workspaces_root):
                # The saved file itself: a name such as ``plate.json`` would otherwise load a
                # file of that name in the working directory (an explicit file wins in load).
                saved = workspace_dir(name, env.workspaces_root) / WORKSPACE_FILENAME
                try:
                    saved_roots += [_posix(p.root) for p in ViewerWorkspace.load(saved).projects]
                except (OSError, ValueError, KeyError):
                    continue
            roots = [*current, *known, *selected, *discover_projects(fresh.search_dirs), *saved_roots]
            # The window's projects changed since the drawer last preselected them (a
            # live store swap): preselect the new ones; otherwise keep the user's pick.
            # The value is written either way, which fills the chain list on open.
            picked = current if current != list(seen or []) else selected
            # The batch columns follow the store too: a reload or a plate-map save changes its Metadata_*.
            return (project_options(roots, current), picked, *keep[2:8], current, batch_column_options(ctx))
        if trigger == IDS.add:
            path = (add_path or "").strip().strip('"')
            if not path:
                return (*keep[:3], "Paste a project folder path first.", *keep[4:])
            folder = os.path.expanduser(path)  # as _posix does; this one never raises
            if not Path(folder).is_dir() or not has_features_table(folder):
                return (*keep[:3], f"{path} is not a project folder with a features table.", *keep[4:])
            root = _posix(folder)
            current = current_roots()
            roots = [*current, *known, *selected, root]
            return (project_options(roots, current), list(dict.fromkeys([*selected, root])), "", None, *keep[4:])
        if trigger == IDS.ws_select and ws_value:
            try:
                workspace = ViewerWorkspace.load(workspace_dir(ws_value, env.workspaces_root) / WORKSPACE_FILENAME)
            except (OSError, ValueError, KeyError) as exc:
                return (*keep[:3], f"Could not open {ws_value}: {exc}", *keep[4:])
            roots = [_posix(p.root) for p in workspace.projects]
            current = current_roots()
            return (
                project_options([*current, *known, *roots], current),
                roots,
                no_update,
                None,
                workspace.name,
                {"chain": workspace.chain or ""},
                saved_batch_mode(workspace),
                list(workspace.batch_columns),
                no_update,
                no_update,
            )
        return keep

    @app.callback(
        Output(IDS.ws_select, "data"),
        Output(IDS.ws_status, "children"),
        Input(IDS.drawer, "opened"),
        Input(IDS.ws_save, "n_clicks"),
        State(IDS.ws_name, "value"),
        State(IDS.projects, "value"),
        State(IDS.chain, "value"),
        State(IDS.batch_mode, "value"),
        State(IDS.batch_columns, "value"),
        prevent_initial_call=True,
    )
    def _workspaces(opened, _save, name, roots, chain, mode, columns):
        status: Any = no_update
        if dash_ctx.triggered_id == IDS.ws_save:
            name = (name or "").strip()
            try:
                entries = _entries([str(r) for r in (roots or [])], chain)
                target = workspace_dir(name, env.workspaces_root)
                saved = target / WORKSPACE_FILENAME
                existing = ViewerWorkspace.load(saved) if saved.is_file() else None
                overrides = _overrides_for(existing, entries) if existing else []
                workspace = ViewerWorkspace(
                    name=name,
                    projects=entries,
                    chain=chain or None,
                    batch_columns=list(columns or []) if mode == "columns" else [],
                    batch_overrides=overrides,
                    batch_mode=mode or None,
                )
                path = workspace.save(target)
                status = f"Saved {len(entries)} project(s) to {path}"
            except (OSError, ValueError, KeyError) as exc:  # KeyError: a workspace.json missing a field
                status = f"Not saved: {exc}"
        elif not opened:
            return no_update, no_update
        return list_workspaces(env.workspaces_root), status

    @app.callback(
        Output(IDS.chain, "data"),
        Output(IDS.chain, "value"),
        Output(IDS.chain, "error"),
        Input(IDS.projects, "value"),
        Input(IDS.chain_pref, "data"),
        State(IDS.chain, "value"),
        State(IDS.chain, "data"),
        # Opening the drawer writes the projects (and so runs this), so the chains of
        # every project are read when the drawer opens, never at page load.
        prevent_initial_call=True,
    )
    def _chains(roots, pref, value, previous):
        roots = [str(r) for r in (roots or [])]
        shared, per_root = common_chains(roots)
        options = [{"value": c, "label": c} for c in shared]
        options.append({"value": "", "label": "Each project's own default table"})
        values = {o["value"] for o in options}
        # Opening a saved comparison writes its projects and its chain in one update, and the
        # renderer lists bq-projects first: triggered_id alone would drop the saved chain.
        if f"{IDS.chain_pref}.data" in dash_ctx.triggered_prop_ids:
            wanted = (pref or {}).get("chain")
        else:
            # Keep a chain the user picked; a value that was only the previous default follows the new projects.
            before = [str(o["value"]) for o in (previous or []) if isinstance(o, dict) and o.get("value")]
            wanted = None if value == (preferred_chain(before) or "") else value
        choice = wanted if wanted is not None and wanted in values else preferred_chain(shared) or ""
        error = None
        if roots and not shared and any(per_root.values()):
            error = "These projects share no chain-named feature table; each will use its own default table."
        return options, choice, error

    # The layout already disables the columns for the default mode; see _chains on page load.
    @app.callback(Output(IDS.batch_columns, "disabled"), Input(IDS.batch_mode, "value"), prevent_initial_call=True)
    def _batch_mode(mode):
        return mode != "columns"

    @app.callback(
        Output(IDS.job, "data"),
        Output(IDS.interval, "disabled", allow_duplicate=True),
        Output(IDS.start_msg, "children"),
        Input(IDS.run, "n_clicks"),
        Input(IDS.export, "n_clicks"),
        Input({"type": IDS.apply, "index": ALL}, "n_clicks"),
        State(IDS.projects, "value"),
        State(IDS.chain, "value"),
        State(IDS.batch_mode, "value"),
        State(IDS.batch_columns, "value"),
        State(IDS.biology, "value"),
        State(IDS.control_column, "value"),
        State(IDS.control_label, "value"),
        State(IDS.headers, "checked"),
        State(IDS.rubric_eps2, "value"),
        State(IDS.rubric_omega, "value"),
        State(IDS.rubric_skill, "value"),
        State(IDS.ws_name, "value"),
        State(IDS.export_dir, "value"),
        State(IDS.result, "data"),
        prevent_initial_call=True,
    )
    def _start(
        _run,
        _export,
        _apply,
        roots,
        chain,
        mode,
        columns,
        biology,
        control_col,
        control_label,
        headers,
        eps2,
        omega,
        skill,
        ws_name,
        export_dir,
        result,
    ):
        trigger = dash_ctx.triggered_id
        if not dash_ctx.triggered or not dash_ctx.triggered[0].get("value"):
            return no_update, no_update, no_update
        run_id = (result or {}).get("run_id")
        try:
            if trigger == IDS.run:
                settings = settings_from_form(
                    roots=roots,
                    chain=chain,
                    batch_mode=mode,
                    batch_columns=columns,
                    biology=biology,
                    control_column=control_col,
                    control_label=control_label,
                    read_headers=headers,
                    eps2=eps2,
                    omega=omega,
                    skill=skill,
                    workspace_name=ws_name,
                )
                job_id = jobs.start(
                    "run", lambda progress: run_comparison_qc(settings, env, progress), message="Loading"
                )
                return {"id": job_id, "kind": "run"}, False, ""
            run_job = jobs.get(run_id)
            run = run_job.result if run_job is not None and isinstance(run_job.result, QCRun) else None
            if run is None:
                return no_update, no_update, "Run batch QC first; its results are no longer in memory."
            if trigger == IDS.export:
                folder = (export_dir or "").strip() or _default_report_dir(run.home)

                def export(progress: Progress) -> tuple[Path, Path]:
                    progress(0.1, f"Writing the report to {folder}")
                    return export_qc_report(run, folder)

                job_id = jobs.start("export", export, message="Writing the report", meta={"run_id": run_id})
                return {"id": job_id, "kind": "export", "run_id": run_id}, False, ""
            if isinstance(trigger, Mapping) and trigger.get("type") == IDS.apply:
                rec_id = str(trigger.get("index"))

                def write(progress: Progress) -> Path:
                    progress(0.1, f"Correcting {len(run.frame):,} objects ({rec_id})")
                    return write_correction(run, rec_id)

                job_id = jobs.start("correct", write, message="Writing the corrected table", meta={"run_id": run_id})
                return {"id": job_id, "kind": "correct", "run_id": run_id}, False, ""
        except (ValueError, RuntimeError) as exc:
            return no_update, no_update, str(exc)
        return no_update, no_update, no_update

    @app.callback(
        Output(IDS.progress, "value"),
        Output(IDS.progress_text, "children"),
        Output(IDS.interval, "disabled"),
        Output(IDS.run, "disabled"),
        Output(IDS.results, "children"),
        Output(IDS.result, "data"),
        Output(IDS.export_dir, "value"),
        Output(IDS.export, "disabled"),
        Output(IDS.download, "disabled"),
        Output(IDS.export_status, "children"),
        Output(IDS.correct_status, "children"),
        Input(IDS.interval, "n_intervals"),
        State(IDS.job, "data"),
        State(IDS.result, "data"),
        State(IDS.export_dir, "value"),
        prevent_initial_call=True,
    )
    def _poll(_n, job, result, export_dir):
        snapshot = jobs.snapshot((job or {}).get("id"))
        percent, text, finished = progress_view(snapshot)
        keep = [no_update] * 7
        if snapshot is None:
            return 0, "", True, False, *keep
        if not finished:
            return percent, text, False, True, *keep
        kind = snapshot["kind"]
        finished_job = jobs.get(snapshot["id"])
        outcome = finished_job.result if finished_job is not None else None
        base = [percent, text, True, False]
        if kind == "run":
            if snapshot["status"] != "done" or not isinstance(outcome, QCRun):
                # The page keeps the report it shows, and the registry keeps that run until a newer
                # run finishes: its Export and Download stay usable unless no such run is left.
                shown = jobs.get((result or {}).get("run_id"))
                zip_path = (result or {}).get("zip")
                no_run = shown is None or not isinstance(shown.result, QCRun)
                no_zip = no_run or zip_path not in written_zips or not os.path.isfile(zip_path)
                return (*base, no_update, no_update, no_update, no_run, no_zip, no_update, no_update)
            return (
                *base,
                render_results(outcome),
                {"run_id": snapshot["id"], "home": outcome.home.as_posix(), "zip": None},
                _default_report_dir(outcome.home),
                False,
                True,
                "",
                "",
            )
        if kind == "export":
            if snapshot["status"] != "done":
                return (
                    *base,
                    no_update,
                    no_update,
                    no_update,
                    False,
                    no_update,
                    f"Export failed: {snapshot['error']}",
                    no_update,
                )
            html_path, zip_path = outcome
            home = (result or {}).get("home") or Path(html_path).parent.as_posix()
            written_zips.add(Path(zip_path).as_posix())
            return (
                *base,
                no_update,
                {**(result or {}), "zip": Path(zip_path).as_posix()},
                _default_report_dir(home),
                False,
                False,
                f"Report written: {Path(html_path).as_posix()} (zip: {Path(zip_path).as_posix()})",
                no_update,
            )
        status = (
            f"Corrected table written: {Path(outcome).as_posix()} (with provenance.json beside it)"
            if snapshot["status"] == "done"
            else f"Correction failed: {snapshot['error']}"
        )
        return (*base, no_update, no_update, no_update, no_update, no_update, no_update, status)

    @app.callback(
        Output(IDS.dl, "data"), Input(IDS.download, "n_clicks"), State(IDS.result, "data"), prevent_initial_call=True
    )
    def _download(n_clicks, result):
        zip_path = (result or {}).get("zip")
        if not n_clicks or zip_path not in written_zips or not os.path.isfile(zip_path):
            return no_update
        return dcc.send_file(zip_path)
