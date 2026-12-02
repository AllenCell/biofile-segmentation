"""Tools that measure batch effects across projects, explain the recommended normalization and export the QC report.

A mixin of ``AssistantTools`` (see ``tool_base``). Three tools:

- ``bfs_batch_effect_report`` pools this project and the projects the user named into one
  multi-project store (``multi_store``: one preprocessing chain, the columns every project shares, a
  seeded sample per batch), joins the harvested per-scene metadata plus the batch facts the user
  stated, runs the batch-QC engine (``batch_qc.engine.run_batch_qc``) and compares the settings that
  produced each table (``provenance_diff``). It answers with a compact summary under a ``report_id``:
  the severity of each feature group in plain words, how batch goes with wells and biology, the
  processing settings that differ and the ranked recommendations.
- ``bfs_recommend_normalization`` explains a report's recommendations: the exact transform and its
  parameters, the effect measured when it was applied to the report's cell sample, the risks, and
  how to apply it.
- ``bfs_export_qc_report`` writes the offline HTML report (``batch_qc.report.export_report``) to a
  folder the user names. Writing files is the user's decision, like opening a window: the tool writes
  only when the user's message names the folder, or when Claude passes ``confirm_write`` after asking.

The engine runs inside the tool call: seconds on the four 12k-object laser projects, plus a one-off
CSV-to-parquet cache per project (``feature_cache``, outside ``features/``). Each report is kept under
``.bfs_assistant/reports/<report_id>/`` (the engine's ``report.json`` and ``provenance.json``, plus
``context.json``, and ``batch_map.csv`` when the batches come from stated facts: the ``project,batch`` map
the report's ``bfs batch_correct`` / ``bfs qc_report`` commands read, since no table holds those facts).
Nothing is ever written into a project's ``features/`` folder.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import logging
import re
import shlex
import shutil
import time
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel, Field

from .tool_base import ToolMixin, structured_errors

if TYPE_CHECKING:
    import pandas as pd

    from bfs2.analytics.batch_qc.types import BatchQCReport, Recommendation

logger = logging.getLogger(__name__)

ReportFormat = Literal["html", "json", "csv", "md", "png"]
RecommendationKind = Literal["all", "correct", "reprocess", "design", "none"]

#: Batch label meaning "one batch per project" (the store's ``dataset_id`` column).
PROJECT_BATCH = "project"
REPORTS_DIRNAME = "reports"
CONTEXT_JSON = "context.json"
#: The ``project,batch`` CSV kept beside a report whose batches come from stated batch facts.
BATCH_MAP_CSV = "batch_map.csv"
#: Reports kept under ``.bfs_assistant/reports``; older ones are deleted when a new one is saved.
KEEP_REPORTS = 20
#: Cell samples kept in memory, for the PCA views of an export (newest reports only).
KEEP_FRAMES = 2
DEFAULT_EXPORT_FORMATS: tuple[ReportFormat, ...] = ("html", "csv")
#: Cells per batch the engine samples: below ~300 its effect sizes are noise, above 10k it only gets slower.
MIN_CELLS_PER_BATCH = 300
MAX_CELLS_PER_BATCH = 10_000
MAX_EXPLAINED = 12

# Output caps, so one result stays a few KB.
MAX_EXAMPLES = 3
TOP_FEATURES = 2
MAX_FINDINGS = 3
MAX_SETTINGS = 8
MAX_WARNINGS = 6
MAX_RISKS = 5
MAX_TEXT = 700

_REPORT_ID_RE = re.compile(r"^bqc_\d{8}_\d{6}_[0-9a-f]{4}$")
_FACT_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_PERCENT_RE = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*%\s*$")
_UNIT_COLUMN = "dataset_scene"
_CONTROL_COLUMN = "control_well"
_CONTROL_LABEL = "control"
_WELL_COLUMN = "Metadata_Well"
_CATEGORY_ORDER = ("intensities", "acquisition", "features", "masks")
_TECHNICAL = ("technical-confirmed", "technical-likely")

_ATTRIBUTION_TEXT = {
    "technical-confirmed": "caused by imaging: the same well imaged in two batches still differs (bridge eps2 {bridge})",
    "technical-likely": "probably caused by imaging: no well was imaged in two batches to confirm it, and batch does "
    "not go with the biology",
    "between-unit": "but the same well imaged in two batches agrees (bridge eps2 {bridge}): the wells each batch "
    "imaged differ (plating density, plate position), not the imaging",
    "unattributable": "and it cannot be attributed: no well was imaged in two batches and batch goes with the biology",
}

#: What each correction computes, and what real signal it can remove.
_METHODS: dict[str, tuple[str, str]] = {
    "robust_z": (
        "x' = (x - batch median) / (1.4826 * batch MAD), per feature and batch",
        "removes each batch's median and spread, including any real difference between the samples the batches "
        "imaged; values become robust z units, no longer intensities",
    ),
    "control_robust_z": (
        "x' = (x - median of the batch's controls) / (1.4826 * MAD of the batch's controls)",
        "only as good as the controls: it needs enough control cells in every batch and assumes the controls "
        "respond to the batch like every other cell",
    ),
    "ratio_median": (
        "x' = x / batch median, per feature and batch (a shift in log space)",
        "assumes a pure gain; it divides out any real difference between the batches' medians, so batches that "
        "imaged different samples are pulled together",
    ),
    "ratio_control": (
        "x' = x / median of the batch's controls",
        "assumes the controls see the same gain as every other cell; needs control cells in every batch",
    ),
    "quantile": (
        "each batch's values are mapped by rank onto one common distribution (the mean of the batches' quantile "
        "functions)",
        "forces every batch onto the same distribution, so a real difference in distribution between batches "
        "(different wells, different biology) is removed too; non-linear, so ratios between cells change",
    ),
    "combat": (
        "empirical-Bayes location/scale adjustment per feature and batch (ComBat, Johnson et al. 2007)",
        "protects only the covariates given; anything else that differs by batch is removed",
    ),
    "sphering": (
        "ZCA whitening of the group's features on the control cells (epsilon 1)",
        "needs more control cells than features, and mixes features, so a single feature loses its meaning",
    ),
    "harmony": (
        "Harmony integration of an embedding (harmonypy, GPL-3.0 opt-in extra)",
        "works on an embedding, not on the features; not installed with BFS2",
    ),
}


class BatchProject(BaseModel):
    """One project to compare, with the batch facts the user stated about it."""

    path: str = Field(description="The project folder, a full path as the user named it")
    label: str | None = Field(
        default=None, description="Short name for results; default: the part of the folder name that differs"
    )
    facts: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Batch facts the user stated for this project, e.g. {'Ch0_LaserPower': '3.15', 'Instrument': 'Nikon1'}. "
            "Ch<i>_<Setting> is channel Ci's acquisition setting (C0, C1 as in feature names); each becomes a "
            "Metadata_<name> column"
        ),
    )


# ---------------------------------------------------------------------------- small helpers


def sig(value: Any, digits: int = 4) -> Any:
    """``value`` rounded to ``digits`` significant digits when it is a float (None for NaN/inf); else unchanged."""
    if isinstance(value, bool) or not isinstance(value, float):
        return value
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return float(f"{value:.{digits}g}")


def _clip(text: Any, limit: int = MAX_TEXT) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def fact_columns(facts: Mapping[str, str]) -> dict[str, str]:
    """``{Metadata_<name>: value}`` for the batch facts the user stated (``3.15%`` is kept as ``3.15``).

    Raises ValueError for a name that cannot be a column name.
    """
    columns: dict[str, str] = {}
    for key, value in facts.items():
        name = str(key).strip().removeprefix("Metadata_")
        if not _FACT_KEY_RE.match(name):
            raise ValueError(
                f"Batch fact name {key!r} is not usable as a column name: use letters, digits and _ starting with a "
                "letter, e.g. Ch0_LaserPower or Instrument."
            )
        text = str(value).strip()
        percent = _PERCENT_RE.match(text)
        columns[f"Metadata_{name}"] = percent.group(1) if percent else text
    return columns


def choose_chain(roots: Sequence[Path], requested: str = "auto") -> tuple[str | None, str]:
    """The preprocessing chain every project is read on, and why.

    ``auto`` takes a chain every project has a main features table for, preferring a non-denoised one
    with the fewest steps: batch QC compares acquisition, and denoising can create a shift of its own
    (on the laser set the fixed 640 nm channel moved only on the denoised chain). Projects whose
    tables name no chain are read on their default table.
    """
    from bfs2.analytics.multi_store import available_chains

    chains = {Path(root): available_chains(root) for root in roots}
    listing = "; ".join(f"{root.name}: {', '.join(have) or 'none named'}" for root, have in chains.items())
    if requested and requested != "auto":
        lacking = [root.name for root, have in chains.items() if requested not in have]
        if lacking:
            raise ValueError(f"Chain {requested!r} has no features table in {lacking}. Chains per project: {listing}.")
        return requested, "the chain asked for"
    if not any(chains.values()):
        return None, "no project names its features table by chain, so each project's main table is read"
    if not all(chains.values()):
        raise ValueError(
            f"Some projects name their features table by chain and some do not ({listing}), so one chain cannot be "
            "chosen for all of them. Pass chain= one every project has, or re-extract features on one chain."
        )
    common = set.intersection(*(set(have) for have in chains.values()))
    if not common:
        raise ValueError(
            f"No preprocessing chain has a features table in every project ({listing}). Intensity features differ "
            "by chain alone, so measure every project on one chain (feat_input_source) first."
        )
    chosen = min(common, key=lambda c: ("Denoised" in c, c.count("_"), c))
    why = (
        "the least-processed chain every project has that is not denoised (denoising can shift intensities by itself)"
        if "Denoised" not in chosen
        else "the only chain every project has; it is denoised, which can shift intensities by itself"
    )
    others = sorted(common - {chosen})
    return chosen, why + (f"; also in every project: {', '.join(others)}" if others else "")


def resolve_batch_column(batch_by: str, columns: Sequence[str]) -> str:
    """The store column that defines a batch: ``dataset_id`` for ``project``, else a ``Metadata_`` column.

    Accepts the column name or a batch fact's name (``Instrument`` for ``Metadata_Instrument``), any case.
    Raises ValueError listing the batch facts the table has.
    """
    wanted = batch_by.strip()
    if wanted.lower() == PROJECT_BATCH:
        return "dataset_id"
    metadata = [c for c in columns if c.startswith("Metadata_") and not c.startswith("Metadata__")]
    by_name = {c.lower(): c for c in metadata} | {c.removeprefix("Metadata_").lower(): c for c in metadata}
    found = by_name.get(wanted.lower()) or by_name.get(wanted.removeprefix("Metadata_").lower())
    if found is None:
        listed = ", ".join(c.removeprefix("Metadata_") for c in metadata[:25]) or "none"
        raise ValueError(
            f"batch_by={batch_by!r} is neither 'project' nor a batch fact of these projects. Batch facts available: "
            f"{listed}. Add one with a project's facts (e.g. {{'Instrument': 'Nikon1'}})."
        )
    return found


def pick_biology(frame: pd.DataFrame, batch_column: str, requested: Sequence[str] | None) -> list[str]:
    """Biology columns whose confounding with batch the engine checks: those with values in two or more batches.

    ``None`` checks ``predicted_class`` when it has. A requested column that is not in the table raises.
    """
    from pandas.api.types import is_numeric_dtype

    candidates = ["predicted_class"] if requested is None else list(requested)
    missing = [c for c in candidates if c not in frame.columns] if requested is not None else []
    if missing:
        text = [str(c) for c in frame.columns if not is_numeric_dtype(frame[c])]
        raise ValueError(
            f"Biology column(s) {missing} are not in the table. Text columns available: {', '.join(text[:20])}."
        )
    used = []
    for column in candidates:
        if column not in frame.columns:
            continue
        present = frame.loc[frame[column].notna(), batch_column].nunique()
        if present >= 2:
            used.append(column)
    return used


def _wells(values: Sequence[Any]) -> list[str]:
    from bfs2.io.plate_metadata import normalize_well

    return [normalize_well(v) for v in values]


def add_control_wells(frame: pd.DataFrame, wells: Sequence[str]) -> tuple[str, str]:
    """Mark the cells of ``wells`` as controls (column ``control_well``); return the engine's ``control`` pair.

    Raises ValueError when the table has no well column or none of the wells.
    """
    if _WELL_COLUMN not in frame.columns:
        raise ValueError(
            "control_wells needs each scene's well, and these projects record none (no [C10]-style scene labels in "
            "paths_csv). Pass control_column/control_label instead."
        )
    present = _wells(frame[_WELL_COLUMN].tolist())
    wanted = set(_wells(wells))
    if not wanted & set(present):
        listed = sorted({w for w in present if w})
        raise ValueError(f"None of the control wells {sorted(wanted)} is in these projects. Wells present: {listed}.")
    frame[_CONTROL_COLUMN] = [_CONTROL_LABEL if w in wanted else "other" for w in present]
    return _CONTROL_COLUMN, _CONTROL_LABEL


def named_in_message(folder: str, text: str) -> bool:
    """True when the user's message names ``folder`` as a whole path (separators and case ignored).

    The path must start where a word starts (after a space, a quote or a bracket) and end
    there too: ``shared/reports`` inside ``/mnt/shared/reports`` names another folder.
    """

    def norm(value: str) -> str:
        return value.replace("\\", "/").strip().strip("'\"").rstrip("/").lower()

    wanted = norm(folder)
    if "/" not in wanted:
        return False  # a bare word is not a folder the user named
    pattern = r"(?:^|(?<=[\s'\"`(\[<]))" + re.escape(wanted) + r"/?(?=$|[\s'\"`)\]>,;!?])"
    return re.search(pattern, norm(text)) is not None


def inside_features_folder(target: Path, roots: Sequence[Path]) -> bool:
    """True when ``target`` is or lies in a project's ``features/`` folder (which the viewer would read)."""
    resolved = target.resolve()
    for root in roots:
        features = (Path(root) / "features").resolve()
        if resolved == features or features in resolved.parents:
            return True
    return any(p.name.lower() == "features" and (p.parent / "configs").is_dir() for p in (resolved, *resolved.parents))


def export_target(folder: str | None, project_root: Path, *, now: datetime | None = None) -> Path:
    """Where an export goes: ``folder`` if new or empty, else a new ``batch_qc_<time>`` folder inside it.

    No folder: ``<project>/qc_reports/batch_qc_<time>``. A relative folder is taken from the project.
    """
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    if not folder or not folder.strip():
        return Path(project_root) / "qc_reports" / f"batch_qc_{stamp}"
    base = Path(folder.strip()).expanduser()
    if not base.is_absolute():
        base = Path(project_root) / base
    if base.exists() and not base.is_dir():
        raise ValueError(f"{base} is a file, not a folder. Name a folder for the report.")
    if base.is_dir() and any(base.iterdir()):
        return base / f"batch_qc_{stamp}"
    return base


def command_available(cli: str | None) -> bool:
    """True when the ``bfs`` command of ``cli`` (``bfs batch_correct --...``) is routed in this build.

    Fire routes only what the console class defines itself (``CSVParityBFS2CLI``); a method reachable
    only through ``__getattr__`` fails with ``Could not consume arg``.
    """
    parts = (cli or "").split()
    if len(parts) < 2 or parts[0] != "bfs":
        return False
    from bfs2.cli_parity import CSVParityBFS2CLI

    return callable(vars(CSVParityBFS2CLI).get(parts[1]))


def project_batches(frame: pd.DataFrame, batch_column: str, roots: Mapping[str, Path]) -> dict[str, str] | None:
    """``{project root: batch}`` when every row of each project (``roots``: label -> root) has one batch; else None.

    That is the ``project,batch`` map ``bfs batch_correct --batch_map`` and ``bfs qc_report --qc_batch_map``
    read, which rebuilds a batch the projects' tables do not hold (a batch fact stated in the conversation).
    """
    rows: dict[str, str] = {}
    for label, root in roots.items():
        values = frame.loc[frame["dataset_id"] == label, batch_column]
        distinct = values.dropna().astype(str).unique()
        if values.isna().any() or len(distinct) != 1:
            return None
        rows[str(Path(root).resolve())] = str(distinct[0])
    return rows


def write_batch_map(path: Path, rows: Mapping[str, str]) -> Path:
    """Write ``rows`` as the ``project,batch`` CSV (project = full path), as the Visualize page's QC report does."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["project", "batch"])
        writer.writerows(rows.items())
    return path


def command_blocker(cli: str | None, blockers: Mapping[str, str]) -> str | None:
    """Why ``cli`` cannot run as printed: the sentences of the ``blockers`` columns it names; None when it can run.

    ``blockers`` maps a column only this report built (from the conversation) to why no command can select it.
    """
    if not cli or not blockers:
        return None
    named = {part.strip("\"'") for token in shlex.split(cli, posix=False) for part in token.split(",")}
    reasons = [why for column, why in blockers.items() if column in named]
    return " ".join(reasons) or None


def command_inputs(
    frame: pd.DataFrame,
    batch_column: str,
    projects: Sequence[tuple[Path, str, Mapping[str, str]]],
    control_wells: Sequence[str] | None,
) -> tuple[dict[str, str] | None, dict[str, str]]:
    """What the report's ``bfs`` commands need for the columns built from the conversation.

    Returns ``(batch map, blockers)``. A batch from stated facts (``Metadata_<fact>``) is no column of
    the projects' tables, so the commands read it from a ``project,batch`` map (:func:`project_batches`)
    when it is one value per project, and are blocked otherwise; controls marked from ``control_wells``
    (``control_well``) block any command that names them. ``blockers`` maps such a column to why.
    """
    stated = {column for _, _, facts in projects for column in fact_columns(facts)}
    batch_map = None
    blockers: dict[str, str] = {}
    if batch_column in stated:
        batch_map = project_batches(frame, batch_column, {label: root for root, label, _ in projects})
        if batch_map is None:
            blockers[batch_column] = (
                f"No command is given: the batches come from {batch_column}, a batch fact stated in this "
                "conversation that is not one value per project, so neither bfs batch_correct nor bfs qc_report can "
                "rebuild them. State it for every project, one value each, and run bfs_batch_effect_report again."
            )
    if control_wells:
        blockers[_CONTROL_COLUMN] = (
            f"No command is given: the controls are the wells named in this conversation ({', '.join(control_wells)}), "
            f"marked in a {_CONTROL_COLUMN} column the projects' tables do not have, so bfs batch_correct and bfs "
            "qc_report cannot select them. For one control well, run bfs_batch_effect_report again with "
            "control_column=Metadata_Well and control_label=<the well>."
        )
    return batch_map, blockers


# ---------------------------------------------------------------------------- loading


def load_batch_frame(
    projects: Sequence[tuple[Path, str, Mapping[str, str]]],
    *,
    chain: str | None,
    batch_by: str,
    max_cells_per_batch: int,
    read_headers: bool = False,
    header_cache: Path | None = None,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """A seeded per-batch sample of the projects' shared measurement columns, with their batch metadata.

    Builds a :class:`~bfs2.analytics.multi_store.MultiProjectDataStore` (``dataset_id`` = each label) on
    ``chain``, joins the harvested per-scene metadata with the user's facts on top, and reads the columns
    every project has, at most ``max_cells_per_batch`` rows per batch, rows in project order. Returns the
    frame and what was read (batch column, objects and features file per project, columns not shared).
    """
    import pandas as pd

    from bfs2.analytics.batch_qc.metrics import group_name
    from bfs2.analytics.feature_cache import cached_parquet
    from bfs2.analytics.multi_store import MultiProjectDataStore, load_feature_frame
    from bfs2.analytics.workspace import ProjectEntry
    from bfs2.io.batch_metadata import SOURCE_PREFIX, harvest_project_metadata

    entries = [ProjectEntry(root=root, dataset_id=label, chain=chain) for root, label, _ in projects]
    store = MultiProjectDataStore(entries, chain=chain, features_resolver=cached_parquet)
    try:
        scenes = store.scene_ids_by_dataset()
        metadata = []
        for resolved, (_, label, facts) in zip(store.projects, projects, strict=True):
            meta = harvest_project_metadata(
                resolved.entry.root,
                scenes.get(label, []),
                dataset_id=label,
                features_file=resolved.features_file,
                read_headers=read_headers,
                header_cache=header_cache,
            ).to_frame()
            for column, value in fact_columns(facts).items():
                meta[column] = value
                meta[SOURCE_PREFIX + column.removeprefix("Metadata_")] = "user"
            metadata.append(meta)
        store.set_metadata(pd.concat(metadata, ignore_index=True))
        columns = store.all_columns()
        batch_column = resolve_batch_column(batch_by, columns)
        schema = store.schema_report(null_threshold=None)
        features = [c for c in schema.shared if not c.startswith("Metadata_") and group_name(c) is not None]
        if not features:
            raise ValueError(
                "These projects share no measurement column (after removing each table's chain suffix), so they "
                "cannot be compared. Re-extract features with the same feature settings."
            )
        meta_columns = [c for c in columns if c.startswith("Metadata_") and not c.startswith("Metadata__")]
        extra = [c for c in ("predicted_class",) if c in columns]
        frame = load_feature_frame(
            store,
            [*features, *meta_columns, *extra],
            group_column=batch_column,
            max_rows_per_group=max_cells_per_batch,
            seed=seed,
        )
        objects = store.dataset_row_counts()
        not_shared = [c for c in schema.partial if group_name(c) is not None and not c.startswith("Metadata_")]
        info: dict[str, Any] = {
            "batch_column": batch_column,
            "projects": [
                {
                    "label": label,
                    "root": str(root),
                    "objects": objects.get(label, 0),
                    "features_file": resolved.features_file,
                    "chain": store.chains.get(label),
                }
                for resolved, (root, label, _) in zip(store.projects, projects, strict=True)
            ],
            "n_features_shared": len(features),
            "columns_not_shared": {"count": len(not_shared), "examples": not_shared[:MAX_EXAMPLES]},
        }
    finally:
        store.close()
    order = {label: i for i, (_, label, _) in enumerate(projects)}
    frame = frame.sort_values("dataset_id", key=lambda s: s.map(order), kind="stable", ignore_index=True)
    return frame, info


# ---------------------------------------------------------------------------- summaries


def _batch_and_well(frame: pd.DataFrame, batch: str) -> pd.DataFrame:
    """Each row's batch and physical well as text, missing where the table has no value.

    With a plate column (``Metadata_Plate`` in any case) the well is ``<plate> <well>``: every plate
    has an A01, so two plates' A01 are two wells, as for the report's bridge units. A row with no plate
    has no known well: two unlabelled plates' A01 must not become one well shared by their batches.
    """
    import pandas as pd

    from bfs2.analytics.batch_qc.metrics import batch_labels
    from bfs2.analytics.explore.describe import plate_column

    wells = list(batch_labels(frame, _WELL_COLUMN))
    plate = plate_column(frame.columns)
    if plate is not None:
        plates = batch_labels(frame, plate)
        wells = [None if p is None or w is None else f"{p} {w}" for p, w in zip(plates, wells, strict=True)]
    return pd.DataFrame({batch: batch_labels(frame, batch), _WELL_COLUMN: wells}, index=frame.index)


def design_summary(
    frame: pd.DataFrame,
    report: BatchQCReport,
    *,
    biology_checked: Sequence[str],
) -> dict[str, Any]:
    """The plate design in plain words: shared wells, how batch goes with wells and biology, controls.

    ``summary`` says it all; ``correction_caveat`` is the part that limits a per-batch correction (how
    batch goes with wells and biology, and the controls), which every correction's risks repeat.
    """
    from bfs2.analytics.batch_qc.design import confounding

    design = report.design
    rubric = report.rubric
    batch = report.batch_column
    bridges = design.bridges if design is not None else ()
    out: dict[str, Any] = {
        "shared_units": [
            (f"well {b.label}" if b.column == _WELL_COLUMN else f"{b.label} cells of {b.column.split(':')[-1]}")
            + f" ({', '.join(b.batches)})"
            for b in bridges[:10]
        ]
    }
    if bridges:
        first = (
            f"{len(bridges)} shared unit(s) were imaged in two or more batches ({'; '.join(out['shared_units'][:5])}). "
            "Within them the sample is the same, so whatever still differs there is imaging."
        )
    else:
        first = (
            "No well or control was imaged in two batches, so a shift from imaging cannot be told apart from a "
            "difference between the samples each batch imaged."
        )
    caveat: list[str] = []
    if _WELL_COLUMN in frame.columns and batch in frame.columns:
        pairs = _batch_and_well(frame, batch).dropna()
        batches_per_well = pairs.groupby(_WELL_COLUMN)[batch].nunique()
        stat = next(iter(confounding(pairs, batch, [_WELL_COLUMN])), None)
        v = stat.cramers_v if stat is not None else None
        in_one = int((batches_per_well == 1).sum())
        out["wells"] = {
            "total": int(len(batches_per_well)),
            "in_one_batch_only": in_one,
            "cramers_v_batch_vs_well": sig(v),
        }
        if in_one and len(batches_per_well) > 1:
            caveat.append(
                f"{in_one} of {len(batches_per_well)} wells were imaged in one batch only"
                + (f" (Cramér's V of batch vs well {v:.2f})" if v is not None else "")
                + ", so batch goes with plate position. A per-batch correction assumes every batch holds the same mix "
                "of samples; here it would also remove real differences between the wells each batch imaged."
            )
    stats = design.confounding if design is not None else ()
    out["biology"] = [
        {"column": c.column, "cramers_v": sig(c.cramers_v), "levels_in_one_batch": list(c.confined_levels[:5])}
        for c in stats
    ]
    if not biology_checked:
        caveat.append(
            "No biology column (classes, treatment) has values in two or more batches, so whether batch goes with "
            "the biology was not checked."
        )
    for c in stats:
        if c.cramers_v is None:
            continue
        if c.cramers_v >= rubric.confounding_v_high:
            caveat.append(
                f"Batch is confounded with {c.column} (Cramér's V {c.cramers_v:.2f} >= {rubric.confounding_v_high:g}): "
                "no correction can remove one without the other."
            )
        elif c.cramers_v >= rubric.confounding_v_low:
            caveat.append(
                f"Batch partly goes with {c.column} (Cramér's V {c.cramers_v:.2f} >= {rubric.confounding_v_low:g}): a "
                f"correction would also remove part of the {c.column} difference."
            )
        else:
            caveat.append(
                f"Batch does not go with {c.column} (Cramér's V {c.cramers_v:.2f} < {rubric.confounding_v_low:g})."
            )
    if design is not None and design.control_column:
        missing = list(design.batches_without_controls)
        out["controls"] = {"column": design.control_column, "label": design.control_label, "batches_without": missing}
        caveat.append(
            f"Controls ({design.control_column} = {design.control_label}) are missing in {', '.join(missing)}."
            if missing
            else f"Controls ({design.control_column} = {design.control_label}) are in every batch, so they can anchor "
            "a controls-based normalization."
        )
    else:
        out["controls"] = None
        caveat.append(
            "No controls were named. Controls-based normalization (control_robust_z, ratio_control) keeps real "
            "differences between the samples of different batches but needs control wells in every batch: give them "
            "with control_wells or control_column/control_label."
        )
    out["summary"] = " ".join([first, *caveat])
    out["correction_caveat"] = " ".join(caveat)
    return out


def _channel_names(metadata: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """``{"C0": "488"}`` from the per-batch ``Metadata_Ch<i>_Name`` values, when every batch agrees."""
    names: dict[str, str] = {}
    for column, per_batch in metadata.items():
        match = re.fullmatch(r"Metadata_Ch(\d+)_Name", column)
        values = {str(v) for v in per_batch.values() if v is not None}
        if match and len(values) == 1:
            names[f"C{match.group(1)}"] = values.pop()
    return names


def group_summaries(report: BatchQCReport) -> list[dict[str, Any]]:
    """Each feature group's grade, attribution and numbers in one plain sentence, worst first."""
    from bfs2.analytics.batch_qc.recommend import group_label
    from bfs2.analytics.batch_qc.severity import grade_rank

    metadata = report.params.get("batch_metadata", {}) or {}
    sensitive = report.params.get("sensitive_channels", {}) or {}
    names = _channel_names(metadata)
    cuts = "/".join(f"{t:g}" for t in report.rubric.eps2)
    by_group: dict[str, list[Any]] = {}
    for stat in report.features:
        by_group.setdefault(stat.group, []).append(stat)
    out = []
    for g in sorted(report.groups, key=lambda g: (-grade_rank(g.grade), -(g.eps2_median or 0.0))):
        name = group_label(g.group)
        if g.channel and g.channel in names:
            name = name.replace(f"channel {g.channel}", f"channel {g.channel} ({names[g.channel]})")
        eps2 = "n/a" if g.eps2_median is None else f"{g.eps2_median:.3f}"
        if g.grade == "n/a":
            sentence = f"{name[0].upper()}{name[1:]}: not graded (no effect size could be computed)."
        elif g.grade == "none":
            sentence = f"{name[0].upper()}{name[1:]}: no batch effect (median eps2 {eps2}; cut-offs {cuts})."
        else:
            bridge = "n/a" if g.bridge_residual is None else f"{g.bridge_residual:.3f}"
            why = _ATTRIBUTION_TEXT.get(g.attribution, g.attribution).format(bridge=bridge)
            sentence = (
                f"{name[0].upper()}{name[1:]}: {g.grade} batch effect (median eps2 {eps2}; cut-offs {cuts}), {why}."
            )
        if g.channel and g.channel in sensitive:
            shown = "; ".join(
                f"{setting} "
                + ", ".join(
                    f"{v} ({b})"
                    for b, v in metadata.get(f"Metadata_Ch{g.channel[1:]}_{setting}", {}).items()
                    if v is not None
                )
                for setting in sensitive[g.channel]
            )
            sentence += f" The batches used different settings for this channel ({shown})."
        entry: dict[str, Any] = {
            "group": g.group,
            "grade": g.grade,
            "attribution": g.attribution,
            "n_features": g.n_features,
            "eps2_median": sig(g.eps2_median),
            "bridge_eps2": sig(g.bridge_residual),
            "classifier_skill": sig(g.classifier_skill),
            "summary": sentence,
        }
        if grade_rank(g.grade) >= grade_rank("mild") and g.attribution in _TECHNICAL:
            top = sorted(by_group.get(g.group, []), key=lambda f: -(f.eps2 or 0.0))[:TOP_FEATURES]
            entry["top_features"] = [
                {
                    "feature": f.feature,
                    "eps2": sig(f.eps2),
                    "median_by_batch": {b: sig(v) for b, v in f.batch_median.items()},
                }
                for f in top
            ]
        out.append(entry)
    return out


def differing_settings(diff: Mapping[str, Any], limit: int = MAX_SETTINGS) -> list[str]:
    """The settings that differ in a way that can change the features, from ``ProvenanceDiff.to_dict()``.

    One line each, ``key [category]: value (projects); value (projects)``, intensity settings first and,
    within a category, those that do not rest on an unverified snapshot first.
    """
    labels = [p["label"] for p in diff["projects"]]
    material = [d for d in diff["differences"] if d["material"]]
    ordered = sorted(
        material,
        key=lambda d: (
            _CATEGORY_ORDER.index(d["category"]) if d["category"] in _CATEGORY_ORDER else len(_CATEGORY_ORDER),
            d["only_unverified"],
        ),
    )
    lines = []
    for d in ordered[:limit]:
        by_value: dict[str, list[str]] = {}
        for label, value in zip(labels, d["values"], strict=True):
            by_value.setdefault(_clip(value, 50), []).append(label)
        shown = "; ".join(f"{value} ({', '.join(names)})" for value, names in by_value.items())
        unverified = f" [unverified in {', '.join(d['unverified'])}]" if d["unverified"] else ""
        lines.append(f"{d['key']} [{d['category']}]: {shown}{unverified}")
    return lines


def processing_summary(diff: Mapping[str, Any]) -> dict[str, Any]:
    """How the processing behind the projects' tables differs: counts, the main findings, the settings."""
    material = [d for d in diff["differences"] if d["material"]]
    shown = differing_settings(diff)
    return {
        "settings_compared": diff["n_settings_compared"],
        "differ_in_measurements": len(material),
        "by_category": {c: sum(d["category"] == c for d in material) for c in _CATEGORY_ORDER},
        "chain_mismatch": diff["chain_mismatch"],
        "findings": [_clip(f, 300) for f in diff["findings"][:MAX_FINDINGS]],
        "differing_settings": shown,
        "more_settings": len(material) - len(shown),
    }


def summarize(report_id: str, report: BatchQCReport, context: Mapping[str, Any]) -> dict[str, Any]:
    """The compact result of ``bfs_batch_effect_report``."""
    rubric = report.rubric
    names = _channel_names(report.params.get("batch_metadata", {}) or {})
    warnings = [_clip(w, 300) for w in report.warnings]
    result: dict[str, Any] = {
        "ok": True,
        "report_id": report_id,
        "projects": [
            {"label": p["label"], "folder": Path(p["root"]).name, "objects": p["objects"]} for p in context["projects"]
        ],
        "batch_by": context["batch_by"],
        "batch_column": report.batch_column,
        "cells_sampled_per_batch": dict(report.batch_n),
        "chain": context["chain"],
        "channels": names,
        "headline": f"Overall {report.overall_grade}"
        + (f" ({report.overall_group})" if report.overall_group else "")
        + (f": {report.overall_reason}" if report.overall_reason else "."),
        "cut_offs": (
            f"eps2 (share of a feature's variance explained by batch) mild/moderate/severe at "
            f"{'/'.join(f'{t:g}' for t in rubric.eps2)}; batch-classifier skill (0 chance, 1 perfect) at "
            f"{'/'.join(f'{t:g}' for t in rubric.classifier_skill)}; bridge eps2 is eps2 within wells imaged in "
            "two batches"
        ),
        "groups": group_summaries(report),
        "design": {k: v for k, v in context["design"].items() if k != "correction_caveat"},
        "recommendations": [
            {"rank": i, "kind": r.action_kind, "title": _clip(r.title, 120)}
            for i, r in enumerate(report.recommendations[:MAX_EXPLAINED], 1)
        ],
        "not_assessed": {
            "columns_not_shared": context["columns_not_shared"],
            "features_dropped": len(report.dropped_features),
        },
        "warnings": warnings[:MAX_WARNINGS],
        "seconds": context["seconds"],
        "next": "bfs_recommend_normalization explains each recommendation (transform, measured effect, risks); "
        "bfs_export_qc_report writes the HTML report to a folder the user names.",
    }
    if context.get("processing") is not None:
        result["processing"] = processing_summary(context["processing"])
    if len(warnings) > MAX_WARNINGS:
        result["more_warnings"] = len(warnings) - MAX_WARNINGS
    return result


def measured_effect(rec: Recommendation, rubric_eps2: tuple[float, float, float]) -> dict[str, Any] | None:
    """What the recommended correction did when it was applied to the report's sample, or None if not measured."""
    from bfs2.analytics.batch_qc.severity import grade

    evaluations = [e for e in rec.evidence.get("evaluations", []) or [] if e.get("method") == rec.method]
    if not evaluations:
        return None
    best = next((e for e in evaluations if e.get("rank") == 1), evaluations[0])
    before, after = best.get("before", {}), best.get("after", {})
    metric = best.get("residual_metric", "bridge_residual")
    effect: dict[str, Any] = {
        "measured_on": "the report's cell sample",
        "residual": {
            "metric": "bridge eps2" if metric == "bridge_residual" else "median eps2",
            "before": sig(before.get(metric)),
            "after": sig(after.get(metric)),
            "grade_after": grade(after.get(metric), rubric_eps2),
        },
        "batch_classifier_skill": {
            "before": sig(before.get("classifier_skill")),
            "after": sig(after.get("classifier_skill")),
        },
        "ilisi": {"before": sig(before.get("ilisi")), "after": sig(after.get("ilisi"))},
        "resolved": bool(best.get("resolved")),
    }
    if before.get("biology_eps2") is not None:
        effect["biology_within_batch_eps2"] = {
            "before": sig(before.get("biology_eps2")),
            "after": sig(after.get("biology_eps2")),
        }
    if best.get("worsened_features"):
        effect["features_made_worse"] = len(best["worsened_features"])
    return effect


def _alternatives(rec: Recommendation) -> list[dict[str, Any]]:
    out = []
    for e in rec.evidence.get("evaluations", []) or []:
        if e.get("method") == rec.method:
            continue
        metric = e.get("residual_metric", "bridge_residual")
        item: dict[str, Any] = {"method": e.get("method"), "residual_after": sig((e.get("after") or {}).get(metric))}
        if e.get("harms"):
            item["harms"] = [_clip(h, 160) for h in e["harms"]]
        if e.get("error"):
            item["error"] = _clip(e["error"], 200)
        if not e.get("improved") and not e.get("error"):
            item["did_not_reduce_the_residual"] = True
        out.append(item)
    return out[:4]


def _command(cli: str) -> dict[str, str]:
    """``cli`` as the assistant hands it on: with ``command_shell`` on Windows, where it is quoted for PowerShell."""
    from bfs2.analytics.batch_qc.recommend import command_shell_label

    shell = command_shell_label(cli)
    return {"command": cli, **({"command_shell": shell} if shell else {})}


def _apply(rec: Recommendation, context: Mapping[str, Any]) -> dict[str, Any]:
    """How to act on a recommendation in BFS2."""
    blocked = command_blocker(rec.cli, context.get("command_blockers") or {})
    if rec.action_kind == "correct":
        available = command_available(rec.cli)
        how = (
            "Writes a corrected copy of the features for the Data Viewer and reports; the measured tables and the "
            "projects' settings are not changed."
        )
        if blocked:
            how += " " + blocked
        elif not available:
            how += (
                " This BFS2 build has no command to apply it yet, so it cannot be applied from BFS2; the exported "
                "report records the exact transform."
            )
        if rec.cli and available and not blocked:
            return {"how": how, **_command(rec.cli)}
        return {"how": how, "command": None}
    if rec.action_kind == "reprocess":
        apply: dict[str, Any] = {
            "how": "Fix it upstream, re-run the affected stages, then run bfs_batch_effect_report again. Settings "
            "changes for this project go through bfs_propose_params."
        }
        processing = context.get("processing")
        if rec.id == "processing:differs" and processing is not None:
            apply["differing_settings"] = differing_settings(processing)
        if blocked:
            apply["no_command"] = blocked
        elif rec.cli and command_available(rec.cli):
            apply.update(_command(rec.cli))
        return apply
    if rec.action_kind == "design":
        return {"how": "Change the plate layout of the next acquisition; nothing can be applied to these data."}
    return {"how": "No action: do not correct these features."}


def explain(rec: Recommendation, rank: int, report: BatchQCReport, context: Mapping[str, Any]) -> dict[str, Any]:
    """One recommendation: what to do, the exact transform, the measured effect, risks and how to apply it."""
    item: dict[str, Any] = {
        "rank": rank,
        "id": rec.id,
        "title": _clip(rec.title, 200),
        "kind": rec.action_kind,
        "what": _clip(rec.plain_text),
    }
    risks: list[str] = []
    if rec.method:
        params = rec.params or {}
        columns = list(params.get("columns") or [])
        formula, risk = _METHODS.get(rec.method, (rec.method, ""))
        transform: dict[str, Any] = {
            "method": rec.method,
            "computes": formula,
            "group": params.get("group"),
            "batch_column": params.get("batch_column"),
            "n_features": len(columns),
            "features_example": columns[:MAX_EXAMPLES],
        }
        if params.get("covariates"):
            transform["protects"] = params["covariates"]
        if params.get("control_column"):
            transform["controls"] = f"{params['control_column']} == {params['control_label']}"
        if params.get("excluded_features"):
            transform["left_uncorrected"] = len(params["excluded_features"])
        item["transform"] = transform
        effect = measured_effect(rec, report.rubric.eps2)
        item["expected_effect"] = effect or {
            "measured": False,
            "note": "not applied to the sample; re-measure after applying",
        }
        alternatives = _alternatives(rec)
        if alternatives:
            item["alternatives_tried"] = alternatives
        if risk:
            risks.append(f"{rec.method} {risk}.")
        if rec.action_kind == "correct" and context["design"].get("correction_caveat"):
            risks.append(_clip(context["design"]["correction_caveat"], 600))
    risks += [_clip(c, 300) for c in rec.caveats]
    item["risks"] = risks[:MAX_RISKS]
    item["apply"] = _apply(rec, context)
    return item


# ---------------------------------------------------------------------------- storage


def _reports_dir(state_dir: Path) -> Path:
    return Path(state_dir) / REPORTS_DIRNAME


def saved_report_ids(state_dir: Path) -> list[str]:
    """The kept report ids, oldest first (ids start with their time)."""
    folder = _reports_dir(state_dir)
    if not folder.is_dir():
        return []
    return sorted(p.name for p in folder.iterdir() if p.is_dir() and _REPORT_ID_RE.match(p.name))


def new_report_id(now: datetime | None = None) -> str:
    """A new ``bqc_<date>_<time>_<code>`` report id."""
    return f"bqc_{(now or datetime.now()).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"


def batch_map_path(state_dir: Path, report_id: str) -> Path:
    """Where :func:`save_report` keeps the report's ``project,batch`` map."""
    return _reports_dir(state_dir) / report_id / BATCH_MAP_CSV


def save_report(
    report: BatchQCReport,
    context: Mapping[str, Any],
    state_dir: Path,
    *,
    now: datetime | None = None,
    report_id: str | None = None,
) -> str:
    """Keep ``report`` and ``context`` under ``<state_dir>/reports/<report_id>/``; return the id.

    ``context["inputs"]`` holds the features tables read, as ``InputFile.to_dict()`` records;
    ``context["batch_map"]`` (``{project root: batch}``), when present, is written to
    :func:`batch_map_path` for the report's commands. ``report_id`` defaults to a new one. Only the
    newest :data:`KEEP_REPORTS` reports are kept.
    """
    from bfs2.analytics.batch_qc.corrections import InputFile
    from bfs2.analytics.batch_qc.report import export_report

    report_id = report_id or new_report_id(now)
    folder = _reports_dir(state_dir) / report_id
    inputs = [InputFile.from_dict(item) for item in context.get("inputs", [])]
    export_report(report, folder, ("json",), inputs=inputs, hash_inputs="none")
    (folder / CONTEXT_JSON).write_text(
        json.dumps(context, indent=1, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    if context.get("batch_map"):
        write_batch_map(batch_map_path(state_dir, report_id), context["batch_map"])
    for old in saved_report_ids(state_dir)[:-KEEP_REPORTS]:
        shutil.rmtree(_reports_dir(state_dir) / old, ignore_errors=True)
    return report_id


def load_saved(state_dir: Path, report_id: str | None) -> tuple[str, BatchQCReport, dict[str, Any]]:
    """``(report_id, report, context)`` of a kept report; ``None`` is the newest."""
    from bfs2.analytics.batch_qc.report import load_report

    kept = saved_report_ids(state_dir)
    if report_id is None or not report_id.strip():
        if not kept:
            raise FileNotFoundError("No batch QC report yet: run bfs_batch_effect_report first.")
        report_id = kept[-1]
    report_id = report_id.strip()
    if not _REPORT_ID_RE.match(report_id):
        raise ValueError(
            f"{report_id!r} is not a report_id; use the bqc_<date>_<time>_<code> bfs_batch_effect_report returned."
        )
    if report_id not in kept:
        raise FileNotFoundError(
            f"No report {report_id}. Kept reports: {', '.join(kept[-5:]) or 'none'}; run bfs_batch_effect_report again."
        )
    folder = _reports_dir(state_dir) / report_id
    context = json.loads((folder / CONTEXT_JSON).read_text(encoding="utf-8"))
    return report_id, load_report(folder), context


# ---------------------------------------------------------------------------- tools


class BatchTools(ToolMixin):
    """Tools for batch-effect QC."""

    TOOL_NAMES: ClassVar[tuple[str, ...]] = (
        "bfs_batch_effect_report",
        "bfs_recommend_normalization",
        "bfs_export_qc_report",
    )

    @structured_errors
    def bfs_batch_effect_report(
        self,
        projects: list[BatchProject] | None = None,
        include_current: bool = True,
        batch_by: str = PROJECT_BATCH,
        chain: str = "auto",
        biology_columns: list[str] | None = None,
        control_wells: list[str] | None = None,
        control_column: str | None = None,
        control_label: str | None = None,
        read_headers: bool = False,
        max_cells_per_batch: int = 3000,
    ) -> dict[str, Any]:
        """Measure batch effects between this project and the projects the user named (path, label, and the batch facts the user stated, e.g. {"Ch0_LaserPower": "3.15"}: Ch<i>_<Setting> is channel Ci's setting). batch_by is project or a batch fact. Every project is read on one chain (auto: the least-processed non-denoised one they share) and the columns they share. Returns per feature group the severity with its cut-offs and whether it is imaging (wells imaged in two batches still differ) or the wells; how batch goes with wells and biology; differing processing settings; ranked recommendations; and a report_id. control_wells or control_column/control_label let it test controls-based normalization. Takes seconds to a minute; writes only caches and .bfs_assistant/reports."""
        from bfs2.analytics.batch_qc.corrections import InputFile
        from bfs2.analytics.batch_qc.engine import run_batch_qc
        from bfs2.analytics.provenance_diff import ProjectRef, diff_projects

        started = time.perf_counter()
        if (control_column is None) != (control_label is None):
            raise ValueError("Give control_column and control_label together (the column and its control value).")
        if control_wells and control_column:
            raise ValueError("Give control_wells or control_column/control_label, not both.")
        refs = self._batch_projects(projects or [], include_current)
        if len(refs) < 2 and batch_by.strip().lower() == PROJECT_BATCH:
            raise ValueError(
                "Batch QC by project needs two or more projects: name the other projects in projects, or pass "
                "batch_by=<a batch fact whose value differs between this project's scenes>."
            )
        chosen, why = choose_chain([root for root, _, _ in refs], chain)
        cells = max(MIN_CELLS_PER_BATCH, min(int(max_cells_per_batch), MAX_CELLS_PER_BATCH))
        frame, loaded = load_batch_frame(
            refs,
            chain=chosen,
            batch_by=batch_by,
            max_cells_per_batch=cells,
            read_headers=read_headers,
            header_cache=self.session.state_dir / "cache" / "batch_headers.json",
        )
        batch_column = loaded["batch_column"]
        unit_column = "scene_key"
        if batch_column != "dataset_id":  # a batch spans projects, whose scene names repeat
            frame[_UNIT_COLUMN] = frame["dataset_id"].astype(str) + "::" + frame["scene_key"].astype(str)
            unit_column = _UNIT_COLUMN
        control: tuple[str, str] | None = None
        if control_wells:
            control = add_control_wells(frame, control_wells)
        elif control_column is not None and control_label is not None:
            if control_column not in frame.columns:
                listed = [c for c in frame.columns if str(c).startswith("Metadata_")]
                raise ValueError(
                    f"Control column {control_column!r} is not in these projects. Metadata columns: {listed[:20]}; "
                    "or name control wells with control_wells."
                )
            control = (control_column, control_label)
        biology = pick_biology(frame, batch_column, biology_columns)
        report_id = new_report_id()
        batch_map, blockers = command_inputs(frame, batch_column, refs, control_wells)
        report = run_batch_qc(
            frame,
            batch_column=batch_column,
            unit_column=unit_column,
            bridge_columns=(_WELL_COLUMN,),
            biology_columns=tuple(biology),
            control=control,
            max_cells_per_batch=cells,
            projects=[str(root) for root, _, _ in refs],
            # A batch from stated facts is rebuilt from the project,batch map kept beside the report.
            batch_map=str(batch_map_path(self.session.state_dir, report_id)) if batch_map else None,
        )
        provenance = None
        if len(refs) >= 2:
            provenance = diff_projects(
                [ProjectRef(root=root, label=label, chain=chosen) for root, label, _ in refs]
            ).to_dict()
        context: dict[str, Any] = {
            "created": datetime.now().isoformat(timespec="seconds"),
            "projects": [{k: p[k] for k in ("label", "root", "objects", "chain")} for p in loaded["projects"]],
            "facts": {label: dict(facts) for _, label, facts in refs if facts},
            "batch_by": batch_by,
            "chain": {"name": chosen, "why": why},
            "biology_columns": biology,
            "control": list(control) if control else None,
            "design": design_summary(frame, report, biology_checked=biology),
            "processing": provenance,
            "columns_not_shared": loaded["columns_not_shared"],
            "inputs": [
                InputFile.from_path(p["features_file"], chain=p["chain"], dataset_id=p["label"]).to_dict()
                for p in loaded["projects"]
                if "*" not in p["features_file"]  # a glob over several tables names no single file
            ],
            "title": "Batch QC: " + ", ".join(label for _, label, _ in refs),
            "batch_map": batch_map,
            "command_blockers": blockers,
        }
        context["seconds"] = round(time.perf_counter() - started, 1)
        save_report(report, context, self.session.state_dir, report_id=report_id)
        frames = self._batch_frames()
        frames[report_id] = frame
        for old in list(frames)[:-KEEP_FRAMES]:
            del frames[old]
        logger.info("Assistant batch QC %s: %s in %.1f s", report_id, report.overall_grade, context["seconds"])
        return summarize(report_id, report, context)

    @structured_errors
    def bfs_recommend_normalization(
        self, report_id: str | None = None, kind: RecommendationKind = "all", top: int = 5
    ) -> dict[str, Any]:
        """Explain the ranked recommendations of a batch QC report (report_id from bfs_batch_effect_report; default the newest), upstream fixes first. For each: what to do in plain words, the exact transform and its parameters, the effect measured when it was applied to the report's cell sample (residual before and after, batch-classifier skill, iLISI, biology kept), the alternatives tried, the risks (what real differences it can remove, how batch goes with wells and biology) and how to apply it in BFS2. kind keeps only correct, reprocess, design or none recommendations; top caps how many are explained (at most 12). Changes nothing."""
        report_id, report, context = load_saved(self.session.state_dir, report_id)
        top = max(1, min(int(top), MAX_EXPLAINED))
        chosen = [r for r in report.recommendations if kind == "all" or r.action_kind == kind]
        shown = chosen[:top]
        result: dict[str, Any] = {
            "ok": True,
            "report_id": report_id,
            "batch_column": report.batch_column,
            "recommendations": [explain(r, i, report, context) for i, r in enumerate(shown, 1)],
            "total": len(chosen),
            "note": "Nothing was changed. Corrections are measured on a sample and never rewrite the measured tables.",
        }
        if len(chosen) > len(shown):
            result["not_shown"] = [_clip(r.title, 120) for r in chosen[len(shown) : len(shown) + 8]]
        return result

    @structured_errors
    def bfs_export_qc_report(
        self,
        report_id: str | None = None,
        folder: str | None = None,
        formats: list[ReportFormat] | None = None,
        confirm_write: bool = False,
    ) -> dict[str, Any]:
        """Write a batch QC report from bfs_batch_effect_report (default the newest) as one HTML page that opens offline (tables, figures, recommendations with their measured effect, methods and cut-offs), plus the formats asked for (html, json, csv, md, png; default html and csv). folder is the folder the user named; without one, <this project>/qc_reports/batch_qc_<time>. Writing files is the user's decision: unless the user's message names the folder, this returns needs_approval with the exact folder; ask the user, then call again with confirm_write=True. Never overwrites (a folder that is not empty gets a new batch_qc_<time> folder inside it) and never writes into a project's features folder. Returns the files written."""
        from bfs2.analytics.batch_qc.corrections import InputFile
        from bfs2.analytics.batch_qc.report import export_report
        from bfs2.types.requests import as_literal

        report_id, report, context = load_saved(self.session.state_dir, report_id)
        allowed: tuple[ReportFormat, ...] = ("html", "json", "csv", "md", "png")
        chosen = [as_literal(f, allowed, field="formats") for f in dict.fromkeys(formats or DEFAULT_EXPORT_FORMATS)]
        target = export_target(folder, self.project_root)
        roots = [Path(p["root"]) for p in context["projects"]] + [self.project_root]
        if inside_features_folder(target, roots):
            raise ValueError(
                f"{target} is inside a project's features folder, which BFS2 reads as feature tables. Name a folder "
                "outside features/ (for example <project>/qc_reports)."
            )
        if not confirm_write and not (folder and named_in_message(folder, self._request_text())):
            return {
                "ok": False,
                "status": "needs_approval",
                "report_id": report_id,
                "would_write": str(target),
                "formats": chosen,
                "error": (
                    f"Not written: writing files is the user's decision. Tell the user the report would be written to "
                    f"{target} and ask; call again with confirm_write=True once they agree (or with the folder they "
                    "name instead)."
                ),
            }
        frame = self._batch_frames().get(report_id)
        # A command that names a column only this conversation built cannot run as printed (see _apply).
        blockers = context.get("command_blockers") or {}
        report = dataclasses.replace(
            report,
            recommendations=tuple(
                dataclasses.replace(rec, cli=None, caveats=(*rec.caveats, why))
                if (why := command_blocker(rec.cli, blockers))
                else rec
                for rec in report.recommendations
            ),
        )
        exported = export_report(
            report,
            target,
            chosen,
            frame=frame,
            inputs=[InputFile.from_dict(item) for item in context.get("inputs", [])],
            title=context.get("title"),
        )
        files = {k: str(v) for k, v in exported.files.items() if not k.startswith("png:")}
        result: dict[str, Any] = {
            "ok": True,
            "status": "written",
            "report_id": report_id,
            "folder": str(exported.directory),
            "files": files,
        }
        pngs = sum(k.startswith("png:") for k in exported.files)
        if pngs:
            result["png_figures"] = pngs
        if exported.skipped:
            result["skipped"] = {k: _clip(v, 300) for k, v in exported.skipped.items()}
        if frame is None and "html" in chosen:
            result["note"] = (
                "The report's PCA views are left out: its cell sample is no longer in memory. Run "
                "bfs_batch_effect_report again and export that report to include them."
            )
        return result

    # ------------------------------------------------------------------ helpers
    def _batch_projects(
        self, projects: Sequence[BatchProject], include_current: bool
    ) -> list[tuple[Path, str, dict[str, str]]]:
        """``(root, label, facts)`` per project, this project first when included; labels unique."""
        from bfs2.analytics.workspace import default_display_names, unique_dataset_ids

        items: list[tuple[Path, str | None, dict[str, str]]] = []
        for project in projects:
            root = Path(project.path.strip()).expanduser()
            if not root.is_absolute():
                raise ValueError(f"Project path {project.path!r} is not a full path; give the whole folder path.")
            items.append((root, project.label, dict(project.facts)))
        current = self.project_root.resolve()
        if include_current and all(root.resolve() != current for root, _, _ in items):
            items.insert(0, (self.project_root, None, {}))
        resolved = [root.resolve() for root, _, _ in items]
        repeated = sorted({str(r) for r in resolved if resolved.count(r) > 1})
        if repeated:
            raise ValueError(f"Project(s) listed twice: {repeated}. List each project once.")
        missing = [str(root) for root, _, _ in items if not root.is_dir()]
        if missing:
            raise FileNotFoundError(f"Project folder(s) {missing} do not exist. Check the paths with the user.")
        if not items:
            raise ValueError("No project to compare: name projects, or keep include_current=True.")
        defaults = default_display_names(unique_dataset_ids([root for root, _, _ in items]))
        labels = [(label or "").strip() or default for (_, label, _), default in zip(items, defaults, strict=True)]
        dupes = sorted({label for label in labels if labels.count(label) > 1})
        if dupes:
            raise ValueError(f"Label(s) {dupes} name more than one project; give each project its own label.")
        return [(root, label, facts) for (root, _, facts), label in zip(items, labels, strict=True)]

    def _batch_frames(self) -> dict[str, pd.DataFrame]:
        """The cell samples of the newest reports, by report_id (kept in memory for the export's PCA views)."""
        frames = self.__dict__.get("_batch_qc_frames")
        if frames is None:
            frames = self.__dict__["_batch_qc_frames"] = {}
        return frames

    def _request_text(self) -> str:
        """The text of the user message Claude is answering ("" outside a request)."""
        request_id = self.request_id()
        if request_id is None:
            return ""
        for request in self.session.snapshot()["requests"]:
            if request.get("id") == request_id:
                return str(request.get("text") or "")
        return ""


__all__ = [
    "PROJECT_BATCH",
    "BatchProject",
    "BatchTools",
    "add_control_wells",
    "batch_map_path",
    "choose_chain",
    "command_available",
    "command_blocker",
    "command_inputs",
    "design_summary",
    "differing_settings",
    "explain",
    "export_target",
    "fact_columns",
    "group_summaries",
    "inside_features_folder",
    "load_batch_frame",
    "load_saved",
    "measured_effect",
    "named_in_message",
    "new_report_id",
    "pick_biology",
    "processing_summary",
    "project_batches",
    "resolve_batch_column",
    "save_report",
    "saved_report_ids",
    "sig",
    "summarize",
    "write_batch_map",
]
