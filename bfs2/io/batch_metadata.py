"""Per-scene batch metadata, harvested from what a BFS project already records.

Batch QC needs to know, for every scene of a features table, which plate, well,
microscope, objective, acquisition date, black reference and voxel size it came
from. BFS records most of this already, but never in the features table:

- the file lists under ``paths_csv/`` (source file, scene index, black reference,
  the scene label ``Scene_0 (X=-28551, Y=-15074) [C10]`` and any ``Metadata_*`` cells);
- the run manifests under ``performance_reports/provenance_run/`` (the black
  reference a preprocessing run actually subtracted; the voxel size, BFS version
  and config hash of the feature run that produced a chain);
- ``configs/processing_parameters.csv`` (channel names, voxel size);
- OME-Zarr provenance under ``ZarrOut/preprocessed/<chain>/<scene>.zarr``;
- the AICS source stem ``<barcode>_<YYYYMMDD>_<instrument>_...``;
- the CZI/ND2 header, read without touching pixel data, with a timeout per file.

Every value carries the source it came from (``Metadata__source_<name>``), and a
value no source records stays missing. Nothing is defaulted: an empty ``br_path``
in a file list means "use the run's global setting", not "no black reference" --
the 3.15% laser project's newest file list has an empty ``br_path`` while both of
its preprocessing manifests record ``br_20251119`` being subtracted.

Two traps in the sources, both seen on real projects, are avoided by construction:

- ``processing_parameters.csv``'s ``raw`` / ``file_list_csv`` can name ANOTHER
  project's file list (the 12.6% laser project points at the 25% one). They are
  never read here.
- The newest file list can describe a different dataset (the lattice project's
  newest list is a stitched TIFF folder from another acquisition, and the 25% laser
  project holds lists for two other plates). Each scene is matched to the newest
  list that contains its own scene id, never to the newest list as a whole.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import posixpath
import re
import tempfile
import threading
import time
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..config.params_io import load_params_csv
from ..utils.folder_naming import PREPROC_BASE_FOLDERS, is_main_features_table
from ..utils.path_utils import atomic_replace, is_url_path, scene_stem, win_safe_path
from .czi_channel_metadata import extract_czi_metadata
from .nd2_channel_metadata import extract_nd2_metadata
from .plate_metadata import normalize_well

logger = logging.getLogger(__name__)

__all__ = [
    "BATCH_METADATA_CSV",
    "OVERRIDE_COLUMNS",
    "SOURCE_PREFIX",
    "AicsStem",
    "ChannelBatchMetadata",
    "ProjectBatchMetadata",
    "SceneBatchMetadata",
    "apply_overrides",
    "harvest_batch_metadata",
    "harvest_project_metadata",
    "parse_aics_stem",
    "parse_scene_label",
    "read_overrides",
]

#: Prefix of the provenance column paired with every ``Metadata_<name>`` column.
SOURCE_PREFIX = "Metadata__source_"

#: Per-scene batch metadata the features stage writes beside its table (opt-in, ``feat_write_batch_metadata``).
#: It must not look like a features table: the Data Viewer adopts any main features table in features/.
BATCH_METADATA_CSV = "batch_metadata.csv"

#: Columns of a viewer overrides file (``batch_metadata_overrides.csv``).
OVERRIDE_COLUMNS: tuple[str, ...] = ("dataset_id", "scene_id", "column", "value")

#: Scene-level columns, in frame order, with the :class:`SceneBatchMetadata` field each holds.
_SCENE_FIELDS: tuple[tuple[str, str], ...] = (
    ("Metadata_Plate", "plate"),
    ("Metadata_Well", "well"),
    ("Metadata_Site", "site"),
    ("Metadata_StageXY", "stage_xy"),
    ("Metadata_Instrument", "instrument"),
    ("Metadata_Objective", "objective"),
    ("Metadata_AcquisitionDate", "acquisition_date"),
    ("Metadata_SourceTag", "source_tag"),
    ("Metadata_BlackReference", "black_reference"),
    ("Metadata_VoxelXY_um", "voxel_xy_um"),
    ("Metadata_VoxelZ_um", "voxel_z_um"),
    ("Metadata_SourceFile", "source_file"),
    ("Metadata_SceneIndex", "scene_index"),
)
_SCENE_COLUMNS = {column for column, _ in _SCENE_FIELDS}

#: Project-level columns, in frame order, with the :class:`ProjectBatchMetadata` field each holds.
_PROJECT_FIELDS: tuple[tuple[str, str], ...] = (
    ("Metadata_Project", "dataset_id"),
    ("Metadata_FeatureChain", "feature_chain"),
    ("Metadata_BFSVersion", "bfs_version"),
    ("Metadata_ConfigHash", "config_hash"),
)

#: Per-channel column suffixes, with the :class:`ChannelBatchMetadata` field each holds.
_CHANNEL_FIELDS: tuple[tuple[str, str], ...] = (
    ("Name", "name"),
    ("ExcitationNm", "excitation_nm"),
    ("EmissionNm", "emission_nm"),
    ("ExposureMs", "exposure_ms"),
    ("LaserPower", "laser_power"),
    ("DetectorGain", "detector_gain"),
)
_CHANNEL_COLUMN_RE = re.compile(r"^Metadata_Ch(\d+)_([A-Za-z]+)$")

# <10-digit barcode>_<YYYYMMDD>[_<instrument>][_<anything else>]; the instrument is
# letters then digits (Nikon1, ZSD3, LLS). Anchored at both ends so a stem that merely
# contains ten digits somewhere yields no barcode.
_AICS_STEM_RE = re.compile(
    r"^(?P<plate>\d{10})_(?P<date>\d{8})(?:_(?P<instrument>[A-Za-z]+\d*)(?=_|$))?(?:_(?P<tag>.+))?$"
)
_SCENE_SUFFIX_RE = re.compile(r"_S(\d+)$")
# ND2 scene labels end in the well RemoteND2Reader estimated from stage XY: "[C10]".
_BRACKET_WELL_RE = re.compile(r"\[\s*([A-Za-z]{1,2}\s*\d{1,3})\s*\]")
# CZI scene labels end in ZEN's well shape name: "P15-B9" (parse_czi_scene_names).
_SHAPE_WELL_RE = re.compile(r"^.+-([A-Z]{1,2}\d{1,3})$")
_STAGE_XY_RE = re.compile(r"X\s*=\s*(-?\d+(?:\.\d+)?)\s*,\s*Y\s*=\s*(-?\d+(?:\.\d+)?)")
_FEATURES_SUFFIX_RE = re.compile(r"_?features(?:_\d{8}_\d{6})?$")
_FEATURES_STAMP_RE = re.compile(r"features_(\d{8}_\d{6})$")
_CHANNEL_NAME_PARAM_RE = re.compile(r"^ch(\d+)_name$")
_ISO_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
# A drive-letter or UNC path, once its separators are "/": its filesystem ignores case.
_WINDOWS_PATH_RE = re.compile(r"^(?:[A-Za-z]:|//)")

#: Black-reference mode a chain's first token was produced with: BROffsetCorrected -> image, ...
_CHAIN_BR_MODE = {folder: mode for mode, folder in PREPROC_BASE_FOLDERS.items()}

#: Source of a black reference left unknown because the runs that may have written the outputs disagree.
_BR_CONFLICT = "conflict:"

_HEADER_CACHE_VERSION = 1


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChannelBatchMetadata:
    """One acquisition channel's settings; every field is ``None`` when nothing records it."""

    index: int
    name: str | None = None
    excitation_nm: float | None = None
    emission_nm: float | None = None
    exposure_ms: float | None = None
    laser_power: float | None = None
    detector_gain: float | None = None


@dataclass(frozen=True)
class SceneBatchMetadata:
    """Batch metadata of one scene; ``sources`` maps each filled ``Metadata_*`` column to its source."""

    scene_id: str
    plate: str | None = None
    well: str | None = None
    site: str | None = None
    stage_xy: str | None = None
    instrument: str | None = None
    objective: str | None = None
    acquisition_date: str | None = None
    source_tag: str | None = None
    black_reference: str | None = None
    voxel_xy_um: float | None = None
    voxel_z_um: float | None = None
    source_file: str | None = None
    scene_index: int | None = None
    channels: tuple[ChannelBatchMetadata, ...] = ()
    extra: Mapping[str, str] = field(default_factory=dict)
    sources: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ProjectBatchMetadata:
    """Batch metadata of one project: project-level facts plus one record per scene."""

    dataset_id: str
    project_root: Path
    scenes: tuple[SceneBatchMetadata, ...]
    feature_chain: str | None = None
    bfs_version: str | None = None
    config_hash: str | None = None
    sources: Mapping[str, str] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def to_frame(self) -> pd.DataFrame:
        """One row per scene: ``scene_id``, the ``Metadata_*`` columns, then ``Metadata__source_*``.

        Every metadata column is text (``string`` dtype) so the viewer treats it as a
        categorical; a value nothing recorded is ``<NA>``. The fixed columns are always
        present; channel and extra filelist columns appear only when some scene has them.
        """
        channel_ids = sorted({ch.index for scene in self.scenes for ch in scene.channels})
        fixed_columns = [
            *(c for c, _ in _PROJECT_FIELDS),
            *(c for c, _ in _SCENE_FIELDS),
            *(f"Metadata_Ch{i}_{suffix}" for i in channel_ids for suffix, _ in _CHANNEL_FIELDS),
        ]
        extra_columns = sorted({c for scene in self.scenes for c in scene.extra} - set(fixed_columns))
        metadata_columns = [*fixed_columns, *extra_columns]
        rows = []
        for scene in self.scenes:
            row: dict[str, Any] = {"scene_id": scene.scene_id}
            for column, attr in _PROJECT_FIELDS:
                row[column] = _text(getattr(self, attr))
                row[_source_column(column)] = self.sources.get(column)
            for column, attr in _SCENE_FIELDS:
                row[column] = _text(getattr(scene, attr))
            for ch in scene.channels:
                for suffix, attr in _CHANNEL_FIELDS:
                    row[f"Metadata_Ch{ch.index}_{suffix}"] = _text(getattr(ch, attr))
            row.update(scene.extra)
            for column, source in scene.sources.items():
                row[_source_column(column)] = source
            rows.append(row)
        columns = ["scene_id", *metadata_columns, *(_source_column(c) for c in metadata_columns)]
        return pd.DataFrame(rows, columns=columns).astype("string")


@dataclass(frozen=True)
class AicsStem:
    """What an AICS source stem ``<barcode>_<YYYYMMDD>_<instrument>_<tag>`` encodes."""

    plate: str
    acquisition_date: str
    instrument: str | None = None
    tag: str | None = None


# ---------------------------------------------------------------------------
# Small parsers
# ---------------------------------------------------------------------------


def parse_aics_stem(stem: str) -> AicsStem | None:
    """Parse an AICS source stem, or return ``None`` when ``stem`` is not one.

    ``3500008161_20251118_Nikon1_3.15_40.6`` gives plate ``3500008161``, date
    ``2025-11-18``, instrument ``Nikon1`` and tag ``3.15_40.6`` (kept verbatim: what
    the trailing tokens mean is lab convention, here the two laser powers). A trailing
    ``_S<n>`` scene suffix is ignored. The date must be a real calendar date, so ten
    digits followed by eight arbitrary digits is not mistaken for a barcode.
    """
    m = _AICS_STEM_RE.match(_SCENE_SUFFIX_RE.sub("", stem.strip()))
    if m is None:
        return None
    try:
        date = datetime.strptime(m.group("date"), "%Y%m%d").date().isoformat()
    except ValueError:
        return None
    return AicsStem(plate=m.group("plate"), acquisition_date=date, instrument=m.group("instrument"), tag=m.group("tag"))


def parse_scene_label(label: str) -> tuple[str | None, str | None]:
    """The well and stage position a file list's ``scenes`` label carries, ``(well, "X=.., Y=..")``.

    ND2 labels read ``Scene_0 (X=-28551, Y=-15074) [C10]``, where the well is the one
    BFS estimated from the stage position; CZI labels read ``P15-B9``, where the well
    is ZEN's shape name. Either part is ``None`` when the label does not carry it.
    """
    text = str(label).strip()
    well: str | None = None
    m = _BRACKET_WELL_RE.search(text)
    if m:
        well = normalize_well(m.group(1).replace(" ", ""))
    else:
        m = _SHAPE_WELL_RE.match(text)
        if m:
            well = normalize_well(m.group(1))
    xy = _STAGE_XY_RE.search(text)
    stage_xy = f"X={xy.group(1)}, Y={xy.group(2)}" if xy else None
    return well, stage_xy


def _feature_chain(features_file: str | Path) -> str | None:
    """The preprocessing chain a main features table's name encodes, ``<chain>_features[_<ts>]``, or ``None``."""
    if not is_main_features_table(features_file):
        return None
    return _FEATURES_SUFFIX_RE.sub("", Path(features_file).stem) or None


def _basename(path: str) -> str:
    """Last component of a local, UNC or Windows path, whatever the current platform."""
    return path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _as_int(value: Any) -> int | None:
    number = _as_float(value)
    return int(number) if number is not None and number.is_integer() else None


def _is_true(value: Any) -> bool:
    return value is True or (isinstance(value, str) and value.strip().lower() == "true")


def _iso_date(text: str) -> str:
    """``YYYY-MM-DD`` for an ISO timestamp; any other format is kept verbatim, since
    ``11/12/2025`` cannot be told apart from ``12/11/2025``."""
    m = _ISO_DATE_RE.match(text.strip())
    return m.group(1) if m else text.strip()


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def _source_column(column: str) -> str:
    return SOURCE_PREFIX + column.removeprefix("Metadata_")


def _mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


class _Fields:
    """First-offered-wins column values with the source of each."""

    def __init__(self) -> None:
        self.values: dict[str, Any] = {}
        self.sources: dict[str, str] = {}

    def offer(self, column: str, value: Any, source: str) -> None:
        if column in self.values or value is None:
            return
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return
        if isinstance(value, float) and not math.isfinite(value):
            return
        self.values[column] = value
        self.sources[column] = source

    def unknown(self, column: str, reason: str) -> None:
        """Record why ``column`` has no value, unless a source already gave it one."""
        if column not in self.values:
            self.sources.setdefault(column, reason)


# ---------------------------------------------------------------------------
# Project sources
# ---------------------------------------------------------------------------


def _read_filelists(root: Path, warnings: list[str]) -> list[tuple[str, dict[str, dict[str, str]]]]:
    """Each ``paths_csv/*.csv``, newest first, as ``(file name, {scene_id: non-empty cells})``.

    Scene ids are derived exactly as preprocessing names scene folders,
    ``{scene_stem(path)}_S{scene_index}``.
    """
    folder = root / "paths_csv"
    try:
        files = [p for p in folder.glob("*.csv") if p.is_file()]
    except OSError:
        return []
    files.sort(key=lambda p: (_mtime_ns(p), p.name), reverse=True)
    out: list[tuple[str, dict[str, dict[str, str]]]] = []
    for path in files:
        try:
            df = pd.read_csv(win_safe_path(path), dtype="string", keep_default_na=False, na_values=[""])
        except (OSError, ValueError) as exc:  # pandas' ParserError is a ValueError
            warnings.append(f"Could not read file list {path}: {exc}")
            continue
        if not {"path", "scene_index"} <= set(df.columns):
            warnings.append(
                f"File list {path} has no 'path' and 'scene_index' columns, so its rows cannot be "
                f"matched to scenes; it was skipped. Found columns: {list(df.columns)}"
            )
            continue
        rows: dict[str, dict[str, str]] = {}
        for record in df.to_dict("records"):
            cells = {str(k): v.strip() for k, v in record.items() if isinstance(v, str) and v.strip()}
            index = _as_int(cells.get("scene_index"))
            if "path" not in cells or index is None:
                continue
            rows.setdefault(f"{scene_stem(cells['path'])}_S{index}", cells)
        out.append((path.name, rows))
    return out


def _read_manifests(root: Path) -> list[tuple[str, dict[str, Any]]]:
    """Successful preprocess and feature run manifests, newest first, as ``(file name, manifest)``."""
    folder = root / "performance_reports" / "provenance_run"
    if not folder.is_dir():
        return []
    out: list[tuple[str, dict[str, Any]]] = []
    for path in folder.rglob("provenance_*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.debug("Skipping unreadable run manifest %s: %s", path, exc)
            continue
        if isinstance(data, dict) and data.get("success") is True and data.get("stage") in ("preprocess", "feature"):
            out.append((path.name, data))
    out.sort(key=lambda item: (str(item[1].get("started_at") or ""), item[0]), reverse=True)
    return out


def _feature_manifest(
    manifests: list[tuple[str, dict[str, Any]]], chain: str, features_name: str
) -> tuple[str, dict[str, Any]] | None:
    """The feature run of ``preprocessed/<chain>`` that wrote the table ``features_name``, or ``None``.

    Several runs can measure one chain, and a manifest does not name its table. A
    ``<chain>_features_<YYYYMMDD_HHMMSS>`` table was written by the run whose start and
    completion bracket that time; a plain ``<chain>_features`` table by the newest run
    without ``add_timestamp``, since each such run overwrote it.
    """
    stamp: str | None = None
    stamp_match = _FEATURES_STAMP_RE.search(Path(features_name).stem)
    if stamp_match:
        try:
            stamp = datetime.strptime(stamp_match.group(1), "%Y%m%d_%H%M%S").isoformat(timespec="seconds")
        except ValueError:
            return None  # not a time: no run can be matched to it
    for name, data in manifests:
        params = data.get("request_params") or {}
        raw_dir = params.get("raw_dir")
        if data.get("stage") != "feature" or not isinstance(raw_dir, str) or _basename(raw_dir) != chain:
            continue
        if stamp is None:
            if not _is_true(params.get("add_timestamp")):
                return name, data
            continue
        # ISO timestamps compare as text; the table's is whole seconds, so compare the start's seconds.
        started = str(data.get("started_at") or "")[:19]
        completed = str(data.get("completed_at") or "")
        stamped = _is_true(params.get("add_timestamp", True))
        if stamped and started and started <= stamp and (not completed or stamp <= completed):
            return name, data
    return None


def _preprocess_runs(
    manifests: list[tuple[str, dict[str, Any]]], scene_id: str, filelists_with_scene: Collection[str]
) -> list[tuple[str, dict[str, Any]]]:
    """The preprocess runs that covered a scene, newest first.

    A run covered it when its input is one of this project's file lists that holds the
    scene, with the scene among the list rows the run recorded processing
    (``summary_metrics.selected_scene_keys``; every row of the list when it recorded none:
    a list without a ``selected`` column, or a run from before runs recorded them), or
    the scene's source file with the scene's index among the run's ``scenes`` (every
    scene when it recorded none). A run whose input list has since been deleted cannot
    be tied to any scene and is not used.
    """
    source_stem = _SCENE_SUFFIX_RE.sub("", scene_id)
    index_match = _SCENE_SUFFIX_RE.search(scene_id)
    index = int(index_match.group(1)) if index_match else None
    runs = []
    for name, data in manifests:
        params = data.get("request_params") or {}
        input_path = params.get("input_path")
        if data.get("stage") != "preprocess" or not isinstance(input_path, str) or not input_path.strip():
            continue
        input_name = _basename(input_path)
        if input_name.lower().endswith(".csv"):
            processed = (data.get("summary_metrics") or {}).get("selected_scene_keys")
            if input_name in filelists_with_scene and (not isinstance(processed, list) or scene_id in processed):
                runs.append((name, data))
        elif scene_stem(input_path) == source_stem:
            scenes = params.get("scenes")
            if not isinstance(scenes, list) or not scenes or index in {_as_int(s) for s in scenes}:
                runs.append((name, data))
    return runs


def _channel_names(params: Mapping[str, Any]) -> dict[int, str]:
    """``{index: name}`` from the ``ch<i>_name`` entries of a parameter mapping."""
    return {
        int(m.group(1)): value.strip()
        for key, value in params.items()
        if (m := _CHANNEL_NAME_PARAM_RE.match(str(key))) and isinstance(value, str) and value.strip()
    }


def _run_channel_names(runs: list[tuple[str, dict[str, Any]]]) -> tuple[dict[int, str], str] | None:
    """``(names, manifest name)`` from the newest covering run that recorded channel names."""
    for name, data in runs:
        extra = (data.get("request_params") or {}).get("extra_params")
        names = _channel_names(extra) if isinstance(extra, dict) else {}
        if names:
            return names, name
    return None


def _reference_identity(path: str) -> str:
    """The identity runs compare a black reference image by: its path, with only the spelling normalized.

    Its display name is the file stem, and one name in two folders (``day1/dark.nd2``,
    ``day2/dark.nd2``) is two different images. Separators and ``.``/``..`` segments are
    normalized, and a drive-letter or UNC path compares case-insensitively, as its
    filesystem does. Nothing is resolved on disk: a manifest can name a share, a drive or
    a working directory this machine does not have.
    """
    text = path.strip()
    if is_url_path(text):
        return text
    text = posixpath.normpath(text.replace("\\", "/"))
    return text.casefold() if _WINDOWS_PATH_RE.match(text) else text


def _subtracted(
    name: str, params: Mapping[str, Any], mode: str, list_rows: Mapping[str, Mapping[str, str]]
) -> tuple[str, str, str] | None:
    """``(value, source, identity)`` of the black reference one run subtracted, or ``None`` when it records none.

    ``value`` names the reference for display; ``identity`` (:func:`_reference_identity`)
    is what tells two runs' references apart.
    """
    if mode == "offset":
        offset = _as_float(params.get("black_reference_offset"))
        if offset is None:
            return None
        label = f"offset {offset:g}"
        return label, f"provenance:{name}", label
    list_name = _basename(str(params.get("input_path") or ""))
    row_br = (list_rows.get(list_name) or {}).get("br_path")
    if row_br:
        return scene_stem(row_br), f"provenance:{name}+filelist:{list_name}", _reference_identity(row_br)
    br_path = params.get("black_reference_path")
    if isinstance(br_path, str) and br_path.strip():
        return scene_stem(br_path.strip()), f"provenance:{name}", _reference_identity(br_path)
    return None


def _may_have_kept_outputs(params: Mapping[str, Any]) -> bool:
    """True when a preprocess run kept a scene's existing black-reference outputs instead of rewriting them.

    ``blackref_skip_if_exists`` is on unless the run's parameters turned it off, as in
    preprocessing, and it skips a scene whose corrected output already exists.
    """
    extra = params.get("extra_params")
    value = extra.get("blackref_skip_if_exists", "True") if isinstance(extra, dict) else "True"
    return str(value).strip().lower() in ("true", "1", "yes")


def _run_black_reference(
    runs: list[tuple[str, dict[str, Any]]], wanted_mode: str | None, list_rows: Mapping[str, Mapping[str, str]]
) -> tuple[str | None, str] | None:
    """``(value, source)`` of the black reference the scene's outputs were corrected with; ``None`` when no run records one.

    ``wanted_mode`` (``image``/``offset``) restricts to runs that produced the features'
    chain; ``None`` accepts either. An image reference is named by its file stem
    (``br_20251119_Nikon1``), a fixed offset as ``offset <n>``. A run over a file list
    subtracted the scene's row ``br_path`` when it is set (``list_rows``: list name ->
    the scene's row), as preprocessing does, and its own ``black_reference_path`` otherwise.

    The newest covering run is credited, but a run with ``blackref_skip_if_exists`` on
    (:func:`_may_have_kept_outputs`) may have kept the outputs an older run wrote. So the
    older runs of its mode count too, back to one that rewrote the outputs: when they all
    subtracted the same reference (by path, not by the stem it is displayed as) it is the
    value, and otherwise the value is ``None`` with the runs that disagree as the source
    (prefixed ``conflict:``).
    """
    found: list[tuple[str, str, str, str]] = []
    found_mode: str | None = None
    for name, data in runs:
        params = data.get("request_params") or {}
        if not _is_true(params.get("black_reference")):
            continue
        mode = str(params.get("black_reference_mode") or "image").strip().lower()
        if (wanted_mode is not None and mode != wanted_mode) or found_mode not in (None, mode):
            continue
        subtracted = _subtracted(name, params, mode, list_rows)
        if subtracted is None:
            continue
        found.append((*subtracted, name))
        found_mode = mode
        if not _may_have_kept_outputs(params):
            break
    if not found:
        return None
    if len({identity for _, _, identity, _ in found}) == 1:
        return found[0][0], found[0][1]
    return None, _BR_CONFLICT + ",".join(f"provenance:{name}" for *_, name in found)


def _omezarr_stores(root: Path) -> list[Path]:
    folder = root / "ZarrOut" / "preprocessed"
    try:
        return sorted(p for p in folder.iterdir() if p.is_dir())
    except OSError:
        return []


def _read_omezarr_attrs(chain_dirs: list[Path], chain: str | None, scene_id: str) -> tuple[str, dict[str, Any]] | None:
    """``(source tag, ome attributes)`` of the scene's preprocessed OME-Zarr, the features' chain first."""
    ordered = sorted(chain_dirs, key=lambda d: d.name != chain)
    for chain_dir in ordered:
        store = chain_dir / f"{scene_id}.zarr"
        for meta_name in ("zarr.json", ".zattrs"):
            meta = store / meta_name
            if not meta.is_file():
                continue
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.debug("Skipping unreadable OME-Zarr metadata %s: %s", meta, exc)
                continue
            if not isinstance(data, dict):
                continue
            # NGFF 0.5 (zarr v3) nests everything under attributes.ome; 0.4 keeps it top level.
            attrs = (data.get("attributes") or {}).get("ome") if meta_name == "zarr.json" else data
            if isinstance(attrs, dict):
                return f"omezarr:{chain_dir.name}/{store.name}", attrs
    return None


def _omezarr_voxel_um(attrs: dict[str, Any]) -> tuple[float | None, float | None]:
    """``(xy, z)`` voxel size of the full-resolution level, when its axes are in micrometers."""
    try:
        multiscale = attrs["multiscales"][0]
        axes = multiscale["axes"]
        transforms = multiscale["datasets"][0]["coordinateTransformations"]
        scale = next(t["scale"] for t in transforms if t.get("type") == "scale")
    except (KeyError, IndexError, TypeError, StopIteration):
        return None, None
    by_axis = {
        axis.get("name"): _as_float(value)
        for axis, value in zip(axes, scale, strict=False)
        if isinstance(axis, dict) and axis.get("unit") == "micrometer"
    }
    return by_axis.get("x"), by_axis.get("z")


# ---------------------------------------------------------------------------
# Source headers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Header:
    instrument: str | None = None
    objective: str | None = None
    acquisition_date: str | None = None
    channels: tuple[ChannelBatchMetadata, ...] = ()

    def is_empty(self) -> bool:
        return not (self.instrument or self.objective or self.acquisition_date or self.channels)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> _Header:
        return cls(
            instrument=data.get("instrument"),
            objective=data.get("objective"),
            acquisition_date=data.get("acquisition_date"),
            channels=tuple(ChannelBatchMetadata(**ch) for ch in data.get("channels") or ()),
        )


def _header_from_acquisition(acq: Any) -> _Header:
    """A parsed CZI/ND2 acquisition record as a :class:`_Header`.

    Both parsers label an unnamed channel ``C<index>``; that is their placeholder, not
    something the file records, so it is dropped.
    """
    channels = []
    for ch in getattr(acq, "channels", None) or ():
        label = getattr(ch, "label", None)
        name = label.strip() if isinstance(label, str) and label.strip() != f"C{ch.index}" else None
        channels.append(
            ChannelBatchMetadata(
                index=int(ch.index),
                name=name or None,
                excitation_nm=_as_float(getattr(ch, "excitation_wavelength", None)),
                emission_nm=_as_float(getattr(ch, "emission_wavelength", None)),
                exposure_ms=_as_float(getattr(ch, "exposure_time_ms", None)),
                laser_power=_as_float(getattr(ch, "laser_power", None)),
                detector_gain=_as_float(getattr(ch, "detector_gain", None)),
            )
        )
    return _Header(
        instrument=getattr(acq, "instrument", None) or None,
        objective=getattr(acq, "objective", None) or None,
        acquisition_date=getattr(acq, "acquisition_date", None) or None,
        channels=tuple(channels),
    )


def _extractor(path: str) -> Callable[[str], Any] | None:
    suffix = Path(_basename(path)).suffix.lower()
    if suffix == ".czi":
        return extract_czi_metadata
    if suffix == ".nd2":
        return extract_nd2_metadata
    return None


class _HeaderCache:
    """Parsed headers in a JSON file, keyed by source path, size and mtime."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.entries: dict[str, dict[str, Any]] = {}
        self.dirty = False
        if path is None or not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable header cache %s (%s); headers will be read again.", path, exc)
            return
        if isinstance(data, dict) and data.get("version") == _HEADER_CACHE_VERSION:
            self.entries = dict(data.get("headers") or {})

    def get(self, key: str) -> _Header | None:
        entry = self.entries.get(key)
        return _Header.from_json(entry) if isinstance(entry, dict) else None

    def put(self, key: str, header: _Header) -> None:
        self.entries[key] = header.to_json()
        self.dirty = True

    def save(self) -> None:
        if self.path is None or not self.dirty:
            return
        payload = json.dumps({"version": _HEADER_CACHE_VERSION, "headers": self.entries}, indent=1)
        tmp_name: str | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=win_safe_path(self.path.parent))
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
            atomic_replace(tmp_name, self.path)
            tmp_name = None
            self.dirty = False
        except OSError as exc:
            logger.warning("Could not write header cache %s: %s", self.path, exc)
        finally:
            if tmp_name is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)


def _read_header(path: str, timeout_s: float, cache: _HeaderCache) -> tuple[_Header | None, str | None]:
    """``(header, None)`` or ``(None, reason)`` for one CZI/ND2 source.

    The stat and the read both run on a daemon thread joined with ``timeout_s``: a
    source on an unreachable share can block an ``open`` for minutes, and the
    harvest must degrade to its other sources instead. An abandoned read keeps
    running in the background and its result is discarded. Only a non-empty parse is
    cached, so a header that failed for a transient reason (a missing reader library,
    a dropped share) is read again next time.
    """
    extract = _extractor(path)
    if extract is None:
        return None, "not a CZI or ND2 file"
    result: dict[str, Any] = {}

    def work() -> None:
        try:
            st = os.stat(win_safe_path(path))
            key = f"{path}|{st.st_size}|{st.st_mtime_ns}"
            result["key"] = key
            cached = cache.get(key)
            if cached is not None:
                result["header"], result["cached"] = cached, True
                return
            result["header"] = _header_from_acquisition(extract(path))
        except Exception as exc:  # noqa: BLE001 - any failure degrades to the other sources
            result["error"] = f"{type(exc).__name__}: {exc}"

    worker = threading.Thread(target=work, name="bfs2-batch-metadata-header", daemon=True)
    worker.start()
    worker.join(timeout_s)
    if worker.is_alive():
        return None, f"timed out after {timeout_s:g} s"
    if "error" in result:
        return None, result["error"]
    header: _Header = result["header"]
    if header.is_empty():
        return None, "the header records no instrument, objective, date or channel"
    if not result.get("cached"):
        cache.put(result["key"], header)
    return header, None


# ---------------------------------------------------------------------------
# Harvest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ProjectSources:
    """Everything a project records that is read once and shared by its scenes."""

    filelists: list[tuple[str, dict[str, dict[str, str]]]]
    manifests: list[tuple[str, dict[str, Any]]]
    params: dict[str, str]
    chain: str | None
    features_name: str | None
    feature_run: tuple[str, dict[str, Any]] | None
    chain_dirs: list[Path]


def harvest_project_metadata(
    project_root: str | Path,
    scene_ids: Iterable[str],
    *,
    dataset_id: str | None = None,
    features_file: str | Path | None = None,
    read_headers: bool = True,
    header_timeout_s: float = 10.0,
    header_cache: str | Path | None = None,
) -> ProjectBatchMetadata:
    """Harvest batch metadata for ``scene_ids`` (a features table's ``scene_id`` values).

    Precedence per column, first source with a value wins:

    - any ``Metadata_*`` cell of the scene's file-list row (an explicit statement);
    - SourceFile / SceneIndex: the file-list row. Well / StageXY: its ``scenes`` label.
    - Instrument / Objective / AcquisitionDate: the CZI/ND2 header, then OME-Zarr
      provenance, then the AICS stem (instrument and date only). Plate / SourceTag: the stem.
    - BlackReference: ``(none)`` for a ``Raw*`` chain; else the newest preprocess
      manifest covering the scene in the chain's mode (``br_<...>`` file stem, or
      ``offset <n>``; for a run over a file list, the scene's row ``br_path`` wins over
      the run's setting, as in preprocessing); else the file-list row's ``br_path``.
      Missing otherwise, and missing with the runs as its source (``conflict:...``) when
      a newer run with ``blackref_skip_if_exists`` on may have kept an older run's
      outputs and the two subtracted different references (:func:`_run_black_reference`).
    - VoxelXY_um / VoxelZ_um: the manifest of the feature run that wrote the table, then
      ``processing_parameters.csv``, then the OME-Zarr scale.
    - Ch<i>_Name, all from ONE of: the header, the newest covering preprocess
      manifest, ``ch<i>_name`` in ``processing_parameters.csv``. The other channel
      settings: the header, then OME-Zarr ``omero.channels``.
    - FeatureChain: ``features_file``'s name. BFSVersion / ConfigHash: the manifest of
      the feature run that wrote ``features_file`` (see :func:`_feature_manifest`);
      missing when no manifest matches it.

    Nothing reads pixel data. ``read_headers=False`` skips the CZI/ND2 headers; with
    it on, each source file is read once, on a thread abandoned after
    ``header_timeout_s``, and cached in ``header_cache`` (a JSON file) when given.
    ``processing_parameters.csv``'s ``raw`` and ``file_list_csv`` are never used.
    """
    started = time.perf_counter()
    root = Path(project_root)
    dataset = dataset_id or root.name
    warnings: list[str] = []

    chain = _feature_chain(features_file) if features_file is not None else None
    features_name = Path(features_file).name if features_file is not None else None
    if features_name is not None and chain is None:
        warnings.append(
            f"{features_name} is not named <chain>_features[_<timestamp>], so the preprocessing chain, "
            "BFS version and config hash are unknown."
        )
    manifests = _read_manifests(root)
    sources = _ProjectSources(
        filelists=_read_filelists(root, warnings),
        manifests=manifests,
        params=load_params_csv(root / "configs" / "processing_parameters.csv"),
        chain=chain,
        features_name=features_name,
        feature_run=_feature_manifest(manifests, chain, features_name) if chain and features_name else None,
        chain_dirs=_omezarr_stores(root),
    )

    project = _Fields()
    project.offer("Metadata_Project", dataset, "dataset_id" if dataset_id else "project_dir")
    project.offer("Metadata_FeatureChain", chain, f"features_file:{features_name}")
    if sources.feature_run is not None:
        run_name, run = sources.feature_run
        project.offer("Metadata_BFSVersion", run.get("bfs2_version"), f"provenance:{run_name}")
        project.offer("Metadata_ConfigHash", run.get("config_hash"), f"provenance:{run_name}")

    cache = _HeaderCache(Path(header_cache) if header_cache is not None else None)
    headers: dict[str, _Header | None] = {}

    def header_for(source_file: str) -> _Header | None:
        if source_file not in headers:
            header, reason = _read_header(source_file, header_timeout_s, cache)
            headers[source_file] = header
            if reason is not None:
                warnings.append(
                    f"Could not read the header of {source_file}: {reason}. Instrument, objective and "
                    "date fall back to OME-Zarr provenance and the file stem."
                )
        return headers[source_file]

    wanted = list(dict.fromkeys(s.strip() for s in scene_ids if isinstance(s, str) and s.strip()))
    scenes = [_scene_record(sid, _harvest_scene(sid, sources, header_for if read_headers else None)) for sid in wanted]
    cache.save()

    unmatched = [scene.scene_id for scene in scenes if scene.source_file is None]
    if unmatched:
        warnings.append(
            f"{len(unmatched)} of {len(wanted)} scenes have no row in {root / 'paths_csv'} "
            f"(e.g. {unmatched[:3]}); their source file, well and black reference are unknown."
        )
    conflicting = [
        scene.scene_id
        for scene in scenes
        if str(scene.sources.get("Metadata_BlackReference") or "").startswith(_BR_CONFLICT)
    ]
    if conflicting:
        warnings.append(
            f"{len(conflicting)} of {len(wanted)} scenes have no black reference (e.g. {conflicting[:3]}): preprocess "
            "runs that covered them subtracted different ones, and a newer run had blackref_skip_if_exists on, so it "
            "may have kept the outputs an older run wrote. The runs are in the Metadata__source_BlackReference "
            "column. Rerun preprocessing with blackref_skip_if_exists off, or state the value in an override."
        )
    for message in warnings:
        logger.warning("Batch metadata for %s: %s", dataset, message)
    logger.info(
        "Harvested batch metadata for %d scenes of %s in %.2f s", len(scenes), dataset, time.perf_counter() - started
    )
    return ProjectBatchMetadata(
        dataset_id=dataset,
        project_root=root,
        scenes=tuple(scenes),
        feature_chain=chain,
        bfs_version=_text(project.values.get("Metadata_BFSVersion")),
        config_hash=_text(project.values.get("Metadata_ConfigHash")),
        sources=dict(project.sources),
        warnings=tuple(warnings),
    )


def _harvest_scene(
    scene_id: str, sources: _ProjectSources, header_for: Callable[[str], _Header | None] | None
) -> _Fields:
    """One scene's ``Metadata_*`` values, offered in precedence order (see :func:`harvest_project_metadata`)."""
    f = _Fields()
    source_stem = _SCENE_SUFFIX_RE.sub("", scene_id)
    holding = [(name, rows[scene_id]) for name, rows in sources.filelists if scene_id in rows]
    row_name, row = holding[0] if holding else (None, None)

    if row is not None:
        tag = f"filelist:{row_name}"
        for column, value in row.items():
            if column.startswith("Metadata_") and not column.startswith(SOURCE_PREFIX):
                f.offer(column, normalize_well(value) if column == "Metadata_Well" else value, tag)
        f.offer("Metadata_SourceFile", row["path"], tag)
        f.offer("Metadata_SceneIndex", _as_int(row["scene_index"]), tag)
        well, stage_xy = parse_scene_label(row.get("scenes", ""))
        f.offer("Metadata_Well", well, f"{tag}:scenes")
        f.offer("Metadata_StageXY", stage_xy, f"{tag}:scenes")

        source_file = row["path"]
        if header_for is not None and not is_url_path(source_file) and _extractor(source_file) is not None:
            header = header_for(source_file)
            if header is not None:
                h_tag = f"header:{_basename(source_file)}"
                f.offer("Metadata_Instrument", header.instrument, h_tag)
                f.offer("Metadata_Objective", header.objective, h_tag)
                f.offer("Metadata_AcquisitionDate", _iso_date(header.acquisition_date or ""), h_tag)
                for ch in header.channels:
                    for suffix, attr in _CHANNEL_FIELDS:
                        f.offer(f"Metadata_Ch{ch.index}_{suffix}", getattr(ch, attr), h_tag)

    zarr = _read_omezarr_attrs(sources.chain_dirs, sources.chain, scene_id) if sources.chain_dirs else None
    if zarr is not None:
        _offer_omezarr(f, *zarr)

    stem = parse_aics_stem(source_stem)
    if stem is not None:
        f.offer("Metadata_Plate", stem.plate, "stem")
        f.offer("Metadata_Instrument", stem.instrument, "stem")
        f.offer("Metadata_AcquisitionDate", stem.acquisition_date, "stem")
        f.offer("Metadata_SourceTag", stem.tag, "stem")

    list_rows = dict(holding)
    runs = _preprocess_runs(sources.manifests, scene_id, list_rows)
    br_mode = _CHAIN_BR_MODE.get(sources.chain.split("_", 1)[0]) if sources.chain else None
    if br_mode == "none":
        f.offer("Metadata_BlackReference", "(none)", f"features_file:{sources.features_name}")
    else:
        found = _run_black_reference(runs, br_mode, list_rows)
        if found is not None:
            value, source = found
            if value is None:
                f.unknown("Metadata_BlackReference", source)
            else:
                f.offer("Metadata_BlackReference", value, source)
        elif br_mode != "offset" and row is not None and row.get("br_path"):
            f.offer("Metadata_BlackReference", scene_stem(row["br_path"]), f"filelist:{row_name}")

    if sources.feature_run is not None:
        run_name, run = sources.feature_run
        run_params = run.get("request_params") or {}
        f.offer("Metadata_VoxelXY_um", _as_float(run_params.get("voxel_xy_um")), f"provenance:{run_name}")
        f.offer("Metadata_VoxelZ_um", _as_float(run_params.get("voxel_z_um")), f"provenance:{run_name}")
    f.offer("Metadata_VoxelXY_um", _as_float(sources.params.get("voxel_xy_um")), "processing_parameters")
    f.offer("Metadata_VoxelZ_um", _as_float(sources.params.get("voxel_z_um")), "processing_parameters")
    if zarr is not None:
        xy_um, z_um = _omezarr_voxel_um(zarr[1])
        f.offer("Metadata_VoxelXY_um", xy_um, zarr[0])
        f.offer("Metadata_VoxelZ_um", z_um, zarr[0])

    # Channel names come from ONE source: a project folder reused for another
    # acquisition keeps that acquisition's ch<i>_name rows (the lattice project's
    # parameters name four channels of a later dataset), so topping a header or run
    # record up from the current parameters would invent channels.
    if not any(_CHANNEL_COLUMN_RE.match(c) and c.endswith("_Name") for c in f.values):
        named = _run_channel_names(runs)
        names, names_tag = (
            (named[0], f"provenance:{named[1]}") if named else (_channel_names(sources.params), "processing_parameters")
        )
        for index, name in names.items():
            f.offer(f"Metadata_Ch{index}_Name", name, names_tag)
    return f


def _offer_omezarr(f: _Fields, tag: str, attrs: dict[str, Any]) -> None:
    """Offer what an OME-Zarr's ``bfs`` provenance block and ``omero.channels`` record.

    Channel labels are not taken: the converter prefixes them with the layer name
    (``FixedOffsetCorrected_Crop_LLS2_EGFP``).
    """
    bfs = attrs.get("bfs") if isinstance(attrs.get("bfs"), dict) else {}
    f.offer("Metadata_Instrument", bfs.get("instrument"), tag)
    f.offer("Metadata_Objective", bfs.get("objective"), tag)
    f.offer("Metadata_AcquisitionDate", _iso_date(str(bfs.get("acquisition_date") or "")), tag)
    omero = attrs.get("omero") if isinstance(attrs.get("omero"), dict) else {}
    for position, ch in enumerate(omero.get("channels") or ()):
        if not isinstance(ch, dict):
            continue
        index = _as_int(ch.get("index"))
        index = position if index is None else index
        for suffix, key in (
            ("ExcitationNm", "excitation_wavelength"),
            ("EmissionNm", "emission_wavelength"),
            ("ExposureMs", "exposure_time_ms"),
            ("LaserPower", "laser_power"),
            ("DetectorGain", "detector_gain"),
        ):
            f.offer(f"Metadata_Ch{index}_{suffix}", _as_float(ch.get(key)), tag)


def _scene_record(scene_id: str, f: _Fields) -> SceneBatchMetadata:
    channels: dict[int, dict[str, Any]] = {}
    extra: dict[str, str] = {}
    for column, value in f.values.items():
        m = _CHANNEL_COLUMN_RE.match(column)
        attr = dict(_CHANNEL_FIELDS).get(m.group(2)) if m else None
        if m and attr:
            channels.setdefault(int(m.group(1)), {})[attr] = value
        elif column not in _SCENE_COLUMNS:
            extra[column] = str(value)
    scalars = {attr: f.values.get(column) for column, attr in _SCENE_FIELDS}
    return SceneBatchMetadata(
        scene_id=scene_id,
        **scalars,
        channels=tuple(ChannelBatchMetadata(index=i, **channels[i]) for i in sorted(channels)),
        extra=extra,
        sources=dict(f.sources),
    )


def harvest_batch_metadata(
    project_root: str | Path,
    scene_ids: Iterable[str],
    **kwargs: Any,
) -> pd.DataFrame:
    """:func:`harvest_project_metadata` as a frame (see :meth:`ProjectBatchMetadata.to_frame`)."""
    return harvest_project_metadata(project_root, scene_ids, **kwargs).to_frame()


# ---------------------------------------------------------------------------
# Overrides
# ---------------------------------------------------------------------------


def read_overrides(path: str | Path) -> pd.DataFrame:
    """Read a ``batch_metadata_overrides.csv``: columns ``dataset_id, scene_id, column, value``.

    A blank ``scene_id`` applies the row to every scene of the dataset; a blank
    ``value`` clears the harvested value. A missing file is an empty table.
    """
    path = Path(path)
    if not path.is_file():
        return pd.DataFrame({c: pd.Series(dtype="string") for c in OVERRIDE_COLUMNS})
    df = pd.read_csv(win_safe_path(path), dtype="string", keep_default_na=False, na_values=[""])
    missing = [c for c in OVERRIDE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path} is missing column(s) {missing}; a batch metadata overrides file needs "
            f"{list(OVERRIDE_COLUMNS)}. Found columns: {list(df.columns)}"
        )
    df = df[list(OVERRIDE_COLUMNS)]
    bad = sorted(
        {
            str(c)
            for c in df["column"]
            if not isinstance(c, str) or not c.startswith("Metadata_") or c.startswith(SOURCE_PREFIX)
        }
    )
    if bad:
        raise ValueError(
            f"{path} overrides {bad}; only Metadata_* columns can be overridden (and not the "
            f"{SOURCE_PREFIX}* provenance columns). Rename the column, e.g. 'Batch' -> 'Metadata_Batch'."
        )
    if df["dataset_id"].isna().any():
        raise ValueError(f"{path} has rows with no dataset_id; every override must name the dataset it applies to.")
    return df.reset_index(drop=True)


def apply_overrides(frame: pd.DataFrame, overrides: pd.DataFrame, *, source: str = "override") -> pd.DataFrame:
    """Return ``frame`` (from :meth:`ProjectBatchMetadata.to_frame`) with ``overrides`` applied on top.

    Dataset-wide rows (blank ``scene_id``) apply first, so a scene-specific row wins.
    Each overridden cell's ``Metadata__source_*`` becomes ``source``. Columns an
    override introduces (``Metadata_Batch``, ``Metadata_Operator``) are added.
    """
    out = frame.copy()
    # Rows select scenes by the harvested dataset, so an override of Metadata_Project itself
    # cannot make the rows after it miss their dataset.
    dataset = frame["Metadata_Project"]
    specific = overrides["scene_id"].notna()
    unmatched = 0
    for record in pd.concat([overrides[~specific], overrides[specific]]).to_dict("records"):
        column = str(record["column"])
        for col in (column, _source_column(column)):
            if col not in out.columns:
                out[col] = pd.Series(pd.NA, index=out.index, dtype="string")
        mask = dataset == record["dataset_id"]
        if isinstance(record["scene_id"], str):
            mask &= out["scene_id"] == record["scene_id"]
        mask = mask.fillna(False).astype(bool)
        if not mask.any():
            unmatched += 1
            continue
        out.loc[mask, column] = record["value"]
        out.loc[mask, _source_column(column)] = source
    if unmatched:
        logger.warning("%d batch metadata override(s) matched no scene in the harvested table", unmatched)
    return out
