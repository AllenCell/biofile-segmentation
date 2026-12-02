"""Processing provenance across projects: which settings produced each features table, and how they differ.

Before a difference between projects is called a batch effect, the projects must have been processed the
same way. This module reads, per project, the parameter snapshot the features stage copied next to its
table (``features/processing_parameters_<YYYYMMDD_HHMMSS>.csv``, see
``batch_processor._copy_latest_params_csv``) rather than ``configs/processing_parameters.csv``: the live
config keeps changing after a run, and one real project's config was found pointing at another project's
file list.

A features-time snapshot is still only as good as the moment it was taken. It records the features
settings exactly, but its preprocessing and segmentation rows are whatever the GUI held when features ran,
which can be long after those stages did. One of the four laser-power projects on F: carries a snapshot
whose upstream rows could not have produced its own table (black reference, z-attenuation, denoise and
crop all off, 2D masks, beside a ``BROffsetCorrected_AttenuationCorrected_Denoised_Crop`` table measured
on 3D masks; the data themselves predate every snapshot in the project). So each snapshot is checked
against the chain in its table's file name and the masks named in ``feat_masks_selected``, and a project
that fails has its preprocessing and segmentation values marked *unverified*. The check honours reuse: a
stage that read an existing folder through ``denoise_input_source``/``zatt_input_source`` does not need the
earlier steps switched on, which is how another of the four was really made, and a table on an
intermediate of a mask chain the settings explain is explained with it. No replacement
snapshot is guessed: the newest earlier snapshot that passes the check was tried, and on these projects it
named settings older than the data or older than the run that produced them. Values of a reused step are
the ones recorded at features time, which may postdate the run that wrote that step's output.

Differences are then classified by what they can change -- see :data:`CATEGORY_DESCRIPTIONS` -- after
normalising cosmetic spelling (``True``/``true``, ``0.20``/``0.2``, ``0,1``/``0, 1``, a path's folder).
Acquisition facts that are not settings (raw file names, the black reference image, and optionally the
raw header) are compared alongside.
"""

from __future__ import annotations

import csv
import logging
import re
import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any, Literal

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import CHANGED_DEFAULTS, load_params_csv
from bfs2.utils.folder_naming import INPUT_SOURCE_TO_FOLDER, PREPROC_BASE_FOLDERS, prefer_main_features_tables

logger = logging.getLogger(__name__)

Category = Literal["intensities", "masks", "features", "acquisition", "downstream", "cosmetic"]
SnapshotSource = Literal["features_snapshot", "configs_backup", "configs_live", "missing"]
UpstreamStatus = Literal["verified", "unverified", "unchecked"]

#: What a differing setting in each category can change. The first four change the features table itself.
CATEGORY_DESCRIPTIONS: dict[Category, str] = {
    "intensities": "changes the pixel values intensity and texture features are measured on",
    "masks": "changes the object masks, so morphology and every per-object measurement",
    "features": "changes which features are computed, or how",
    "acquisition": "changes the physical calibration or the identity of a channel",
    "downstream": "changes tracks, classes or profiles built from the features, not the features",
    "cosmetic": "changes no measurement in these tables: runtime, logging, output, paths, or an unused step",
}
MEASUREMENT_CATEGORIES: tuple[Category, ...] = ("intensities", "masks", "features", "acquisition")
#: Categories whose stage runs before features, so a features-time snapshot may no longer describe them.
UPSTREAM_CATEGORIES: frozenset[Category] = frozenset({"intensities", "masks"})

ABSENT = "<absent>"
_UNSET = "\0unset"
SNAPSHOT_RE = re.compile(r"^processing_parameters_(\d{8}_\d{6})\.csv$")

_STAGE_CATEGORY: dict[str, Category] = {
    "preprocessing": "intensities",
    "denoise": "intensities",
    "load_data": "masks",
    "segment": "masks",
    "features": "features",
    "metadata": "acquisition",
    "track": "downstream",
    "classification": "downstream",
    "profiling": "downstream",
}
_KEY_CATEGORY: dict[str, Category] = {
    # io-stage rows that decide what is preprocessed, segmented or calibrated
    "nuclei_channel_index": "masks",
    "nuclei_channel_index_secondary": "masks",
    "cyto_channel_index": "masks",
    "bf_channel_index": "masks",
    "channels_to_process": "intensities",
    "br_path": "intensities",
    "bead_path": "intensities",
    "channel_name_map": "acquisition",
    "channel_count": "acquisition",
    # Accelerator knobs that change numbers: reduced-precision engines move borderline nuclei, and the
    # GPU tiler is not bit-identical to Cellpose's (CLAUDE.md). The runtime rule below would call them cosmetic.
    "seg_use_tensorrt": "masks",
    "seg_tensorrt_exact": "masks",
    "seg_use_bfloat16": "masks",
    "denoise_use_tensorrt": "intensities",
    "denoise_use_bfloat16": "intensities",
    "denoise_gpu_tiler": "intensities",
    # Enables the gpu_* measurement family, not a device.
    "feat_gpu_basic_enabled": "features",
}
_CHANNEL_NAME_RE = re.compile(r"^ch\d+_name$")
_RUNTIME_RE = re.compile(
    r"(?:^|_)(?:gpu|cpu|device|devices|workers|slots|threads|prefetch|cache|debug|verbose|logging|logs|timing|"
    r"overwrite|auto_tune|memory_limit|chunk_size|stream_write|memmap|compress|compression|async|performance|"
    r"env|batch_size|save|skip_if_exists|plots?|output|split_tp|split_scene|compile|queue_depth|sharding)(?:_|$)"
)
#: Rows the table's chain already answers: which steps ran (a step switched off after a later step reused
#: its output reads as a false difference) and which chains a run measured. Compared through the chain
#: whenever every project's chain is known.
_CHAIN_ANSWERED_KEYS = frozenset(
    {"blackref_enabled", "blackref_mode", "zatt_enabled", "denoise_enabled", "crop_enabled", "feat_input_source"}
)

_REGISTRY_STAGE = {row["Parameter"]: row["Stage"] for row in DEFAULT_PARAMS}
_REGISTRY_DEFAULT = {row["Parameter"]: row["Value"] for row in DEFAULT_PARAMS}


def _dominant_prefix_stages() -> dict[str, str]:
    """First name token -> stage, when at least 90% of registered rows with that token share the stage."""
    by_prefix: dict[str, Counter[str]] = {}
    for name, stage in _REGISTRY_STAGE.items():
        by_prefix.setdefault(name.split("_", 1)[0], Counter())[stage] += 1
    out: dict[str, str] = {}
    for prefix, counts in by_prefix.items():
        stage, n = counts.most_common(1)[0]
        if n >= 0.9 * sum(counts.values()):
            out[prefix] = stage
    return out


_PREFIX_STAGE = _dominant_prefix_stages()


def classify_param(name: str) -> tuple[str, Category]:
    """``(stage, category)`` for a parameter row.

    The stage is the registry's, else the stage most rows sharing the name's first token belong to
    (unregistered rows such as ``seg_cell_2d_invert`` are still segmentation), else ``"<unregistered>"``.
    """
    stage = _REGISTRY_STAGE.get(name) or _PREFIX_STAGE.get(name.split("_", 1)[0], "<unregistered>")
    if name in _KEY_CATEGORY:
        return stage, _KEY_CATEGORY[name]
    if _CHANNEL_NAME_RE.match(name):
        return stage, "acquisition"
    if _RUNTIME_RE.search(name):
        return stage, "cosmetic"
    return stage, _STAGE_CATEGORY.get(stage, "cosmetic")


# --------------------------------------------------------------------------------------------- values

_BOOL_WORDS = {"true": "true", "yes": "true", "false": "false", "no": "false"}
_NUMBER_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")


def is_path_like(value: str) -> bool:
    """True when the value holds a file-system path (any separator), which is compared by name only."""
    return "/" in value or "\\" in value


def normalize_value(value: str) -> str:
    """The comparison form of a CSV cell: spelling that cannot change a run is folded away.

    Booleans fold case (``True``/``true``), numbers compare as floats (``0.20`` == ``0.2``), comma and
    pipe lists are normalised element by element, and a path keeps only its lower-cased file name, so a
    model or a folder at another install location compares equal.
    """
    text = value.strip()
    if not text.startswith(("{", "[")):
        for sep in ("|", ","):
            if sep in text:
                return sep.join(normalize_value(part) for part in text.split(sep))
    low = text.lower()
    if low in _BOOL_WORDS:
        return _BOOL_WORDS[low]
    if _NUMBER_RE.match(text):
        return repr(float(text))
    if is_path_like(text):
        return PureWindowsPath(text).name.lower()
    return text


def _effective(value: str | None) -> str:
    return _UNSET if value is None or not value.strip() else normalize_value(value)


def _enabled(params: Mapping[str, str], key: str) -> bool:
    return str(params.get(key) or "").strip().lower() in ("true", "1", "yes")


def _shown(params: Mapping[str, str], key: str) -> str:
    value = params.get(key)
    return ABSENT if value is None else (value.strip() or "blank")


# ------------------------------------------------------------------------------------- data classes


@dataclass(frozen=True)
class ProjectRef:
    """One project to compare.

    ``features_path`` names the table explicitly; otherwise ``chain`` picks ``<chain>_features.*``; with
    neither, the table the Data Viewer opens (the newest main table) is used.
    """

    root: Path
    label: str = ""
    chain: str | None = None
    features_path: Path | None = None


@dataclass(frozen=True)
class ParamsSnapshot:
    """One parameter CSV and where it came from."""

    path: Path | None
    source: SnapshotSource
    timestamp: datetime | None
    params: Mapping[str, str] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path) if self.path else None,
            "source": self.source,
            "timestamp": self.timestamp.isoformat(sep=" ") if self.timestamp else None,
            "n_settings": len(self.params),
        }


@dataclass(frozen=True)
class AcquisitionFacts:
    """Facts about how the data were acquired that are not processing settings, each with its source."""

    values: Mapping[str, str] = field(default_factory=dict)
    sources: Mapping[str, str] = field(default_factory=dict)
    header_status: str = "not read"

    def to_dict(self) -> dict[str, Any]:
        return {"values": dict(self.values), "sources": dict(self.sources), "header_status": self.header_status}


@dataclass(frozen=True)
class ProjectProvenance:
    """The table a project contributes and the settings that produced it.

    ``upstream_status`` says whether the snapshot's preprocessing and segmentation rows can have produced
    the table: ``verified``, ``unverified`` (``conflicts`` says why), or ``unchecked`` when neither the
    table's chain nor its masks could be read.
    """

    label: str
    root: Path
    features_table: Path | None
    chain: str | None
    available_chains: tuple[str, ...]
    snapshot: ParamsSnapshot
    upstream_status: UpstreamStatus
    conflicts: tuple[str, ...]
    acquisition: AcquisitionFacts

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "root": str(self.root),
            "features_table": str(self.features_table) if self.features_table else None,
            "chain": self.chain,
            "available_chains": list(self.available_chains),
            "snapshot": self.snapshot.to_dict(),
            "upstream_status": self.upstream_status,
            "conflicts": list(self.conflicts),
            "acquisition": self.acquisition.to_dict(),
        }


@dataclass(frozen=True)
class SettingDifference:
    """A setting whose effective value differs between projects.

    ``values`` are the raw cells per project (:data:`ABSENT` for a missing row). ``default_only`` means the
    only difference is a blank or missing row against today's registry default, which is no difference
    at run time. ``unverified`` names the projects whose preprocessing or segmentation value comes from a
    snapshot that fails the consistency check; ``only_unverified`` is True when the verified projects agree,
    so the difference rests on those values alone.
    """

    key: str
    stage: str
    category: Category
    values: tuple[str, ...]
    registered: bool
    path_like: bool = False
    default_only: bool = False
    unverified: tuple[str, ...] = ()
    only_unverified: bool = False

    @property
    def material(self) -> bool:
        """True when the difference can change the features table."""
        return self.category in MEASUREMENT_CATEGORIES and not self.default_only

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "stage": self.stage,
            "category": self.category,
            "values": list(self.values),
            "registered": self.registered,
            "path_like": self.path_like,
            "default_only": self.default_only,
            "material": self.material,
            "unverified": list(self.unverified),
            "only_unverified": self.only_unverified,
        }


@dataclass(frozen=True)
class FactDifference:
    """An acquisition fact that differs between projects, with the source of each value."""

    name: str
    values: tuple[str, ...]
    sources: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "values": list(self.values), "sources": list(self.sources)}


@dataclass(frozen=True)
class ProvenanceDiff:
    """How the processing behind several projects' features tables differs."""

    projects: tuple[ProjectProvenance, ...]
    differences: tuple[SettingDifference, ...]
    fact_differences: tuple[FactDifference, ...]
    n_settings_compared: int
    n_equal_after_normalization: int

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(p.label for p in self.projects)

    @property
    def chain_mismatch(self) -> bool:
        """True when the tables were measured on different preprocessing chains (unknown chains excluded)."""
        return len({p.chain for p in self.projects if p.chain}) > 1

    @property
    def common_chains(self) -> tuple[str, ...]:
        """Chains every project has a table for."""
        sets = [set(p.available_chains) for p in self.projects]
        return tuple(sorted(set.intersection(*sets))) if sets else ()

    @property
    def material(self) -> tuple[SettingDifference, ...]:
        return tuple(d for d in self.differences if d.material)

    def by_category(self) -> dict[Category, list[SettingDifference]]:
        out: dict[Category, list[SettingDifference]] = {c: [] for c in CATEGORY_DESCRIPTIONS}
        for d in self.differences:
            out[d.category].append(d)
        return out

    def findings(self) -> list[str]:
        """Plain-language findings, most consequential first, each carrying its numbers."""
        lines: list[str] = []
        if self.chain_mismatch:
            chains = "; ".join(f"{p.label}: {p.chain or 'unknown'}" for p in self.projects)
            common = ", ".join(self.common_chains) or "none"
            lines.append(
                f"Chain mismatch: the tables were measured on different preprocessing chains ({chains}). "
                f"Intensity and texture features differ by chain alone; measure every project on one chain "
                f"(feat_input_source). Chains present in every project: {common}."
            )
        for p in self.projects:
            if p.snapshot.source != "features_snapshot":
                what = {
                    "configs_backup": "the dated configs backup nearest before the table",
                    "configs_live": "the live configs/processing_parameters.csv, which may describe a later run",
                    "missing": "nothing: no parameter CSV was found",
                }[p.snapshot.source]
                lines.append(f"{p.label}: no features-time snapshot; settings come from {what}.")
            if p.upstream_status == "unverified":
                snap = p.snapshot.path.name if p.snapshot.path else "the snapshot"
                lines.append(
                    f"{p.label}: {snap} cannot have produced its table ({'; '.join(p.conflicts)}); the settings "
                    f"were changed after those stages ran, so {p.label}'s preprocessing and segmentation values "
                    "are unverified and are not evidence of a processing difference."
                )
        groups = self.by_category()
        counts = ", ".join(f"{c} {sum(not d.default_only for d in groups[c])}" for c in MEASUREMENT_CATEGORIES)
        downstream = sum(not d.default_only for d in groups["downstream"])
        cosmetic = len(self.differences) - len(self.material) - downstream
        resting = sum(d.only_unverified for d in self.material)
        lines.append(
            f"{len(self.material)} of {self.n_settings_compared} settings differ in a way that can change the "
            f"features ({counts})"
            + (f", {resting} of them only through unverified values" if resting else "")
            + f"; {downstream} more change only tracks, classes or profiles, and {cosmetic} are cosmetic. "
            f"{self.n_equal_after_normalization} more differ only in spelling (case, number format, path folder)."
        )
        for fact in self.fact_differences:
            pairs = "; ".join(f"{label}: {value}" for label, value in zip(self.labels, fact.values, strict=True))
            lines.append(f"Acquisition fact {fact.name} differs ({pairs}).")
        return lines

    def report_lines(self, max_per_category: int = 20) -> list[str]:
        """Findings followed by the differing settings per category, values in project order."""
        lines = [*self.findings(), "", "Projects: " + " | ".join(self.labels)]
        for category, diffs in self.by_category().items():
            if not diffs:
                continue
            lines.append(f"[{category}] {len(diffs)} differ -- {CATEGORY_DESCRIPTIONS[category]}")
            for d in diffs[:max_per_category]:
                moved = d.category != classify_param(d.key)[1]
                notes = [
                    *(["registry default only"] if d.default_only else []),
                    *(
                        [f"step reaches these tables {'only via masks' if d.category == 'masks' else 'not at all'}"]
                        if moved
                        else []
                    ),
                    *(["compared by file name"] if d.path_like else []),
                    *([f"unverified: {', '.join(d.unverified)}"] if d.unverified else []),
                    *(["verified projects agree"] if d.only_unverified else []),
                ]
                shown = " | ".join(v if len(v) <= 60 else v[:57] + "..." for v in d.values)
                lines.append(f"  {d.key}: {shown}" + (f"  ({'; '.join(notes)})" if notes else ""))
            if len(diffs) > max_per_category:
                lines.append(f"  ... {len(diffs) - max_per_category} more")
        return lines

    def to_dict(self) -> dict[str, Any]:
        return {
            "projects": [p.to_dict() for p in self.projects],
            "chain_mismatch": self.chain_mismatch,
            "common_chains": list(self.common_chains),
            "n_settings_compared": self.n_settings_compared,
            "n_equal_after_normalization": self.n_equal_after_normalization,
            "n_material": len(self.material),
            "differences": [d.to_dict() for d in self.differences],
            "fact_differences": [f.to_dict() for f in self.fact_differences],
            "findings": self.findings(),
        }


# ------------------------------------------------------------------------------- tables and snapshots


def snapshot_timestamp(path: Path) -> datetime | None:
    """The ``<YYYYMMDD_HHMMSS>`` in a dated parameter CSV's name, or None for any other name."""
    m = SNAPSHOT_RE.match(path.name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def select_snapshot(candidates: Sequence[Path], reference: datetime) -> Path | None:
    """The newest dated snapshot taken no later than ``reference``; snapshots from later runs are ignored."""
    dated = [(ts, p) for p in candidates if (ts := snapshot_timestamp(p)) is not None and ts <= reference]
    return max(dated, key=lambda item: item[0])[1] if dated else None


def table_chain(path: Path) -> str | None:
    """The input chain a features table was measured on, from ``<chain>_features[_<ts>].<ext>``."""
    stem = path.stem
    m = re.match(r"^(.+?)_features(?:_\d{8}_\d{6})?$", stem)
    return m.group(1) if m else None


def features_tables(project_root: Path) -> list[Path]:
    """The project's main features tables (parquet or CSV), excluding sidecars and ``cp_features_*``."""
    fdir = project_root / "features"
    if not fdir.is_dir():
        return []
    found = [
        p
        for pattern in ("*features*.parquet", "*features*.csv")
        for p in fdir.glob(pattern)
        if not p.name.startswith("cp_features")
    ]
    return prefer_main_features_tables(found)


def resolve_features_table(project_root: Path, chain: str | None = None) -> Path | None:
    """The table to compare: the newest for ``chain``, else the one the Data Viewer opens.

    The viewer prefers ``features.parquet``/``features.csv``, then the newest parquet, then the newest CSV.
    """
    tables = features_tables(project_root)
    if chain is not None:
        tables = [p for p in tables if table_chain(p) == chain]
    else:
        for name in ("features.parquet", "features.csv"):
            literal = project_root / "features" / name
            if literal in tables:
                return literal
    for suffix in (".parquet", ".csv"):
        of_kind = [p for p in tables if p.suffix == suffix]
        if of_kind:
            return max(of_kind, key=lambda p: p.stat().st_mtime)
    return None


def _snapshot_from(path: Path, source: SnapshotSource) -> ParamsSnapshot:
    return ParamsSnapshot(path=path, source=source, timestamp=snapshot_timestamp(path), params=load_params_csv(path))


def _dated_csvs(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return [p for p in directory.glob("processing_parameters_*.csv") if snapshot_timestamp(p)]


def find_features_snapshot(project_root: Path, reference: datetime) -> ParamsSnapshot:
    """The settings in force when a table finished at ``reference`` was made.

    In order: the features-time snapshot (``features/processing_parameters_<ts>.csv``, newest not after
    ``reference``); the dated ``configs/`` backup the features stage would have copied; the live
    ``configs/processing_parameters.csv``; nothing.
    """
    dated: tuple[tuple[Path, SnapshotSource], ...] = (
        (project_root / "features", "features_snapshot"),
        (project_root / "configs", "configs_backup"),
    )
    for directory, source in dated:
        chosen = select_snapshot(_dated_csvs(directory), reference)
        if chosen is not None:
            return _snapshot_from(chosen, source)
    live = project_root / "configs" / "processing_parameters.csv"
    if live.is_file():
        return _snapshot_from(live, "configs_live")
    return ParamsSnapshot(path=None, source="missing", timestamp=None)


# --------------------------------------------------------------------------------------- consistency

_CHAIN_BASES = {folder: mode for mode, folder in PREPROC_BASE_FOLDERS.items()}
_CHAIN_STEPS = {"AttenuationCorrected": "zatt_enabled", "Denoised": "denoise_enabled", "Crop": "crop_enabled"}
#: The step that reads an earlier step's folder, and the row naming that folder (INPUT_SOURCE_TO_FOLDER keys).
_STEP_INPUT_KEYS = {"Denoised": "denoise_input_source", "AttenuationCorrected": "zatt_input_source"}
_MASK_LABEL_RE = re.compile(r"^(Nuclei|Cell) Segmentation - (3D|2D Stitched)( \(Cropped\))? \[(.*)\]$")


def _reused_steps(tokens: Sequence[str], params: Mapping[str, str]) -> set[str] | None:
    """Chain tokens an enabled step read from an existing folder instead of recomputing; None = cannot tell.

    ``denoise_input_source=br_attenuationcorrected`` reads ``BROffsetCorrected_AttenuationCorrected``, so the
    black reference and z-attenuation need not be switched on in the same snapshot. ``auto`` and ``custom``
    pick a folder at run time, so nothing can be said about what they read.
    """
    reused: set[str] = set()
    for step, key in _STEP_INPUT_KEYS.items():
        if step not in tokens or not _enabled(params, _CHAIN_STEPS[step]):
            continue
        source = str(params.get(key) or _REGISTRY_DEFAULT.get(key, "")).strip().lower()
        folder = INPUT_SOURCE_TO_FOLDER.get(source)
        if folder is None:
            return None
        reused.update(folder.split("_"))
    return reused


def chain_conflicts(chain: str, params: Mapping[str, str]) -> list[str] | None:
    """The settings in ``params`` that could not have produced data on ``chain``.

    Only what the chain's name requires is checked -- a ``_Denoised`` chain needs ``denoise_enabled`` --
    because a chain without a step may be an intermediate the enabled pipeline also writes. A step that a
    later enabled step read from disk (:func:`_reused_steps`) needs no switch. Returns None when the chain
    uses names outside the preprocessing vocabulary (label-free, custom folders).
    """
    tokens = chain.split("_")
    if tokens[0] not in _CHAIN_BASES or any(t not in _CHAIN_STEPS for t in tokens[1:]):
        return None
    reused = _reused_steps(tokens, params)
    out: list[str] = []
    mode = _CHAIN_BASES[tokens[0]]
    if mode != "none" and (reused is not None and tokens[0] not in reused):
        if not _enabled(params, "blackref_enabled"):
            out.append(f"{tokens[0]} needs blackref_enabled, which is {_shown(params, 'blackref_enabled')}")
        elif str(params.get("blackref_mode") or "offset").strip().lower() != mode:
            out.append(f"{tokens[0]} needs blackref_mode={mode}, which is {_shown(params, 'blackref_mode')}")
    for token in tokens[1:]:
        key = _CHAIN_STEPS[token]
        satisfied_by_reuse = token != "Crop" and (reused is None or token in reused)
        if not _enabled(params, key) and not satisfied_by_reuse:
            out.append(f"{token} needs {key}, which is {_shown(params, key)}")
    return out


def mask_sources(params: Mapping[str, str]) -> list[tuple[str, str, str]]:
    """``(compartment, seg method, chain)`` of each mask a features run measured, from ``feat_masks_selected``.

    The Features page labels a mask ``Nuclei Segmentation - 3D (Cropped) [BROffsetCorrected Denoised]``;
    ``nuclei``/``cell``, ``3d_flows``/``2d_stitched`` and ``BROffsetCorrected_Denoised_Crop`` come back.
    Labels in any other form are skipped.
    """
    out: list[tuple[str, str, str]] = []
    for label in str(params.get("feat_masks_selected") or "").split("|"):
        m = _MASK_LABEL_RE.match(label.strip())
        if m:
            compartment, method, cropped, words = m.groups()
            chain = "_".join(words.split() or ["Raw"]) + ("_Crop" if cropped else "")
            out.append((compartment.lower(), "3d_flows" if method == "3D" else "2d_stitched", chain))
    return out


def _step_of(key: str, stage: str) -> str | None:
    """The preprocessing step an intensity setting configures, as a chain token (``blackref`` for the base)."""
    if stage == "denoise":
        return "Denoised"
    if key.startswith("zatt_"):
        return "AttenuationCorrected"
    if key.startswith("blackref_") or key == "br_path":
        return "blackref"
    return None


def _chain_has(chain: str, step: str) -> bool:
    tokens = chain.split("_")
    return tokens[0] in ("BROffsetCorrected", "FixedOffsetCorrected") if step == "blackref" else step in tokens


def check_snapshot(params: Mapping[str, str], chain: str | None) -> tuple[UpstreamStatus, tuple[str, ...]]:
    """Whether a snapshot's preprocessing and segmentation rows can have produced a table on ``chain``.

    Every mask named in the snapshot's own ``feat_masks_selected`` (the masks that run measured) is checked:
    its label carries the method (``3D`` / ``2D Stitched``), which must match ``seg_<compartment>_method``,
    and the chain the masks were segmented on. Then the table's chain, unless its steps are a subset of a
    mask chain the settings explain: the features stage reads intermediates that same pipeline wrote, and
    a switch turned off after a later step reused its output says nothing about them. ``unchecked`` when
    neither the chain nor any mask label could be read.
    """
    mask_conflicts: list[str] = []
    explained: list[set[str]] = []
    checked = False
    for compartment, method, mask_chain in mask_sources(params):
        checked = True
        key = f"seg_{compartment}_method"
        have = str(params.get(key) or "").strip()
        if have and have != method:
            mask_conflicts.append(f"{compartment} masks are {method} but {key} is {have}")
        found = chain_conflicts(mask_chain, params)
        mask_conflicts.extend(found or [])
        if found == []:
            explained.append(set(mask_chain.split("_")))
    table_conflicts: list[str] = []
    if chain and not any(set(chain.split("_")) <= steps for steps in explained):
        found = chain_conflicts(chain, params)
        if found is not None:
            checked = True
            table_conflicts = found
    elif chain:
        checked = True
    if not checked:
        return "unchecked", ()
    unique = tuple(dict.fromkeys(table_conflicts + mask_conflicts))
    return ("unverified" if unique else "verified"), unique


# ------------------------------------------------------------------------------------ acquisition

_DATE_TOKEN_RE = re.compile(r"^(?:19|20)\d{6}$")


def stem_tokens(stem: str) -> dict[str, str]:
    """Acquisition facts encoded in a raw file name such as ``3500008161_20251118_Nikon1_3.15_40.6``.

    A 10-digit barcode, a ``YYYYMMDD`` date, the instrument token right after the date, and the remaining
    tokens joined (often laser powers). Facts not present are left out.
    """
    facts: dict[str, str] = {}
    rest: list[str] = []
    for part in (p for p in re.split(r"[_\s]+", stem) if p):
        if "barcode" not in facts and re.fullmatch(r"\d{10}", part):
            facts["barcode"] = part
        elif "date" not in facts and _DATE_TOKEN_RE.match(part) and _is_date(part):
            facts["date"] = f"{part[:4]}-{part[4:6]}-{part[6:]}"
        elif "date" in facts and "instrument" not in facts and re.fullmatch(r"[A-Za-z]+\d*", part):
            facts["instrument"] = part
        else:
            rest.append(part)
    if rest:
        facts["name_tokens"] = "_".join(rest)
    return facts


def _is_date(token: str) -> bool:
    try:
        datetime.strptime(token, "%Y%m%d")
    except ValueError:
        return False
    return True


def _within(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except OSError:
        return False


def _file_list_for(project_root: Path, params: Mapping[str, str]) -> Path | None:
    """The file list the run used: the snapshot's ``file_list_csv`` when it lives in this project, else the
    project's own newest ``paths_csv/file_list_*.csv`` (a config can point at another project's list)."""
    named = str(params.get("file_list_csv") or "").strip()
    if named:
        path = Path(named)
        if path.is_file() and _within(path, project_root):
            return path
    pdir = project_root / "paths_csv"
    if not pdir.is_dir():
        return None
    lists = list(pdir.glob("file_list_*.csv")) or list(pdir.glob("*.csv"))
    return max(lists, key=lambda p: p.stat().st_mtime) if lists else None


def _read_file_list(path: Path) -> tuple[list[str], list[str]]:
    """Distinct raw paths and black-reference paths of the selected rows, in file order."""
    raw: dict[str, None] = {}
    blackref: dict[str, None] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if "selected" in row and str(row["selected"]).strip().lower() not in ("true", "1", "yes"):
                continue
            if (row.get("path") or "").strip():
                raw[row["path"].strip()] = None
            blackref[(row.get("br_path") or "").strip()] = None
    return list(raw), list(blackref)


def _flatten_header(header: Mapping[str, Any]) -> dict[str, str]:
    out = {f"header_{k}": str(v) for k, v in header.items() if k != "channels" and v not in (None, "")}
    for i, channel in enumerate(header.get("channels") or []):
        for key, value in channel.items():
            out[f"header_ch{i}_{key}"] = str(value)
    return out


def _default_header_reader(path: str) -> Mapping[str, Any]:
    low = path.lower()
    if low.endswith(".nd2"):
        from bfs2.io.nd2_channel_metadata import extract_nd2_metadata

        return extract_nd2_metadata(path).to_dict()
    if low.endswith(".czi"):
        from bfs2.io.czi_channel_metadata import extract_czi_metadata

        return extract_czi_metadata(path).to_dict()
    raise ValueError(f"no header reader for {PureWindowsPath(path).suffix or 'this file'}")


def read_raw_header(
    path: str, timeout_s: float = 5.0, reader: Callable[[str], Mapping[str, Any]] | None = None
) -> tuple[dict[str, str], str]:
    """``(facts, status)`` from one raw file's header, waiting at most ``timeout_s``.

    Raw files usually sit on a network share, so the read runs on a daemon thread and is abandoned at the
    deadline (the thread cannot be cancelled, but nothing waits for it). Status is ``ok``, ``empty``,
    ``timed out after N s`` or ``failed: <reason>``.
    """
    read = reader or _default_header_reader
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            if not Path(path).exists():  # inside the thread: a stat on a dead share can hang too
                raise FileNotFoundError("file not reachable")
            box["header"] = read(path)
        except Exception as exc:  # noqa: BLE001 -- any reader failure is reported, never raised
            box["error"] = exc

    worker = threading.Thread(target=run, name="provenance-header", daemon=True)
    worker.start()
    worker.join(timeout_s)
    if worker.is_alive():
        return {}, f"timed out after {timeout_s:g} s"
    if "error" in box:
        return {}, f"failed: {box['error']}"
    facts = _flatten_header(box.get("header") or {})
    return facts, "ok" if facts else "empty"


def acquisition_facts(
    project_root: Path,
    params: Mapping[str, str],
    *,
    read_headers: bool = False,
    header_timeout_s: float = 5.0,
    header_reader: Callable[[str], Mapping[str, Any]] | None = None,
) -> AcquisitionFacts:
    """Raw file names, name tokens, the black reference and, on request, one raw header, with sources."""
    values: dict[str, str] = {}
    sources: dict[str, str] = {}
    file_list = _file_list_for(project_root, params)
    if file_list is None:
        return AcquisitionFacts(header_status="not read: no file list")
    try:
        raw, blackref = _read_file_list(file_list)
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        logger.warning("Could not read file list %s: %s", file_list, exc)
        return AcquisitionFacts(header_status=f"not read: file list unreadable ({exc})")
    source = f"file list {file_list.name}"
    names = [PureWindowsPath(p).name for p in raw]
    if names:
        values["raw_files"] = "; ".join(names)
        sources["raw_files"] = source
    values["black_reference"] = "; ".join(PureWindowsPath(p).name if p else "(none)" for p in blackref) or "(none)"
    sources["black_reference"] = source
    per_file = [stem_tokens(PureWindowsPath(name).stem.removesuffix(".ome")) for name in names]
    for fact in ("barcode", "date", "instrument", "name_tokens"):
        found = list(dict.fromkeys(t[fact] for t in per_file if fact in t))
        if found:
            values[fact] = "; ".join(found)
            sources[fact] = "raw file name"
    status = "not read"
    if read_headers and raw:
        header, status = read_raw_header(raw[0], header_timeout_s, header_reader)
        values.update(header)
        sources.update(dict.fromkeys(header, f"raw header of {names[0]}"))
    return AcquisitionFacts(values=values, sources=sources, header_status=status)


# ----------------------------------------------------------------------------------------- diffing


def load_project_provenance(
    ref: ProjectRef,
    *,
    read_headers: bool = False,
    header_timeout_s: float = 5.0,
    header_reader: Callable[[str], Mapping[str, Any]] | None = None,
) -> ProjectProvenance:
    """Locate a project's table, its features-time snapshot, the snapshot's consistency and acquisition facts."""
    root = Path(ref.root)
    table = Path(ref.features_path) if ref.features_path else resolve_features_table(root, ref.chain)
    reference = datetime.fromtimestamp(table.stat().st_mtime) if table and table.exists() else datetime.now()
    snapshot = find_features_snapshot(root, reference)
    chain = table_chain(table) if table else None
    status, conflicts = check_snapshot(snapshot.params, chain)
    chains = tuple(sorted({c for p in features_tables(root) if (c := table_chain(p))}))
    facts = acquisition_facts(
        root, snapshot.params, read_headers=read_headers, header_timeout_s=header_timeout_s, header_reader=header_reader
    )
    return ProjectProvenance(
        label=ref.label or root.name,
        root=root,
        features_table=table,
        chain=chain,
        available_chains=chains,
        snapshot=snapshot,
        upstream_status=status,
        conflicts=conflicts,
        acquisition=facts,
    )


def diff_provenances(projects: Sequence[ProjectProvenance]) -> ProvenanceDiff:
    """Compare already-loaded projects; pure, so it is what tests and callers with their own loading use."""
    projects = tuple(projects)
    chains_known = all(p.chain for p in projects)
    keys: set[str] = set()
    for p in projects:
        keys |= p.snapshot.params.keys()
    differences: list[SettingDifference] = []
    n_compared = 0
    n_spelling = 0
    for key in sorted(keys):
        if chains_known and key in _CHAIN_ANSWERED_KEYS:
            continue
        stage, category = classify_param(key)
        if category == "intensities" and chains_known and (step := _step_of(key, stage)):
            category = _step_category(step, projects)
        raw = [p.snapshot.params.get(key) for p in projects]
        n_compared += 1
        effective = [_effective(v) for v in raw]
        if len(set(effective)) == 1:
            if len({(v or "").strip() for v in raw}) > 1:
                n_spelling += 1
            continue
        explicit = {e for e in effective if e != _UNSET}
        default = _REGISTRY_DEFAULT.get(key)
        default_only = (
            key in _REGISTRY_DEFAULT
            and key not in CHANGED_DEFAULTS
            and len(explicit) == 1
            and explicit == {_effective(default)}
        )
        unverified = [category in UPSTREAM_CATEGORIES and p.upstream_status == "unverified" for p in projects]
        verified_values = {e for e, bad in zip(effective, unverified, strict=True) if not bad}
        differences.append(
            SettingDifference(
                key=key,
                stage=stage,
                category=category,
                values=tuple(ABSENT if v is None else v for v in raw),
                registered=key in _REGISTRY_STAGE,
                path_like=any(v is not None and is_path_like(v) for v in raw),
                default_only=default_only,
                unverified=tuple(p.label for p, bad in zip(projects, unverified, strict=True) if bad),
                only_unverified=any(unverified) and len(verified_values) <= 1,
            )
        )
    return ProvenanceDiff(
        projects=projects,
        differences=tuple(differences),
        fact_differences=_fact_differences(projects),
        n_settings_compared=n_compared,
        n_equal_after_normalization=n_spelling,
    )


def _step_category(step: str, projects: Sequence[ProjectProvenance]) -> Category:
    """Where a preprocessing step's settings reach these tables: the measured pixels, only the masks, or nowhere.

    On a ``BROffsetCorrected_Crop`` table the denoise settings cannot change an intensity; they reach it only
    through masks segmented on a denoised chain, and not at all when the masks skip denoising too.
    """
    if any(p.chain and _chain_has(p.chain, step) for p in projects):
        return "intensities"
    mask_chains = [[chain for _, _, chain in mask_sources(p.snapshot.params)] for p in projects]
    if all(mask_chains) and not any(_chain_has(chain, step) for chains in mask_chains for chain in chains):
        return "cosmetic"
    return "masks"


def _fact_differences(projects: Sequence[ProjectProvenance]) -> tuple[FactDifference, ...]:
    names: set[str] = set()
    for p in projects:
        names |= p.acquisition.values.keys()
    out: list[FactDifference] = []
    for name in sorted(names):
        if name == "raw_files":  # every project has its own raw file; the tokens below carry the facts
            continue
        values = tuple(p.acquisition.values.get(name, ABSENT) for p in projects)
        if len(set(values)) > 1:
            sources = tuple(p.acquisition.sources.get(name, "") for p in projects)
            out.append(FactDifference(name=name, values=values, sources=sources))
    return tuple(out)


def diff_projects(
    refs: Sequence[ProjectRef | str | Path],
    *,
    read_headers: bool = False,
    header_timeout_s: float = 5.0,
    header_reader: Callable[[str], Mapping[str, Any]] | None = None,
) -> ProvenanceDiff:
    """Compare how several projects' features tables were produced. Reads only; writes nothing.

    ``read_headers`` opens one raw file per project (often on a network share), bounded by
    ``header_timeout_s``; off by default.
    """
    if len(refs) < 2:
        raise ValueError(f"Comparing provenance needs at least two projects; got {len(refs)}.")
    loaded: list[ProjectProvenance] = []
    seen: Counter[str] = Counter()
    for item in refs:
        ref = item if isinstance(item, ProjectRef) else ProjectRef(root=Path(item))
        project = load_project_provenance(
            ref, read_headers=read_headers, header_timeout_s=header_timeout_s, header_reader=header_reader
        )
        seen[project.label] += 1
        if seen[project.label] > 1:
            project = replace(project, label=f"{project.label} #{seen[project.label]}")
        loaded.append(project)
    return diff_provenances(loaded)
