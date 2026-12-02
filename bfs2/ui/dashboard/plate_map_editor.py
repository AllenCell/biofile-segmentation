"""Plate-map editor for the Data Viewer: a modal that writes ``<project>/.data_viewer/plate_map.csv``.

The modal holds one grid row per scene of the project, keyed on the raw ``scene_id``.
Ticked rows can be given a compound, a concentration (typed in nM, uM or mM; stored
in µM), a role and a replicate group at once, or filled with a serial dilution. A
plate map can be uploaded or downloaded as CSV. Save validates and writes the file
with :mod:`bfs2.analytics.plate_map`, the same module the store join and a features
run (``feat_plate_metadata_csv``) read it with, then bumps :data:`REV_STORE_ID` so
the viewer can rebuild its store with the new ``Metadata_*`` columns.

Roles are stored in ``Metadata_control_type`` as short codes: ``vehicle``, ``negcon``
(negative control), ``poscon`` (positive control) and ``trt`` (sample). ``negcon`` and
``poscon`` are the labels dose-response and profiling read by default. A vehicle well
is dose 0, so assigning Vehicle writes concentration 0, which is how dose-response
recognises it without a label.

Seam contract (ROADMAP 2.2): :func:`components` returns the button, the modal and the
stores; :func:`register` adds the callbacks to ``app``. Both read only ``ctx.store``
and ``ctx.cfg``, through :func:`wiring_from_ctx`, and every callback takes its Inputs
and States from ids this module creates (all prefixed ``dv-pme-``).
"""

from __future__ import annotations

import base64
import binascii
import logging
import math
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from bfs2.analytics.plate_map import (
    CONCENTRATION_COLUMN,
    CONCENTRATION_UNIT,
    CONCENTRATION_UNIT_COLUMN,
    TEMPLATE_COLUMNS,
    PlateMapError,
    concentration_to_um,
    dilution_series,
    fill_dilution_series,
    metadata_sort_key,
    plate_map_path,
    template_from_scenes,
    validate_plate_map,
    write_plate_map,
)
from bfs2.io.plate_metadata import METADATA_PREFIX, read_plate_sites

__all__ = [
    "CONCENTRATION_UNITS",
    "REV_STORE_ID",
    "ROLE_COLUMN",
    "ROLE_LABELS",
    "ActionResult",
    "EditorWiring",
    "assign_values",
    "clear_values",
    "column_defs",
    "components",
    "editor_problems",
    "fill_series",
    "frame_to_rows",
    "handle_action",
    "load_editor_frame",
    "merge_with_template",
    "parse_upload",
    "plate_map_csv_text",
    "register",
    "rows_to_frame",
    "save_editor_frame",
    "scene_prefix",
    "selected_scene_ids",
    "selection_summary",
    "store_scene_ids",
    "wiring_from_ctx",
]

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ wiring adapter
@dataclass(frozen=True)
class EditorWiring:
    """What this module needs from the rest of the viewer.

    ``project_root`` is where the plate map is saved (blank: no saving). ``scene_ids``
    lists the project's raw scene ids, or returns ``None`` when the store cannot say,
    in which case scenes are not checked against the project.
    """

    project_root: str = ""
    scene_ids: Callable[[], list[str] | None] = field(default=lambda: None)


def wiring_from_ctx(ctx: object) -> EditorWiring:
    """The only place this module reads the viewer context (``ctx.cfg``, ``ctx.store``).

    The project root is ``ctx.cfg.project_root``, else the store's
    ``sources.project_root``. Scenes are listed on every call, so a store swapped in
    place (``_StoreProxy.swap``) is seen at once.
    """
    store = getattr(ctx, "store", None)
    root = getattr(getattr(ctx, "cfg", None), "project_root", "") or ""
    if not root:
        root = getattr(getattr(store, "sources", None), "project_root", "") or ""
    return EditorWiring(project_root=str(root), scene_ids=lambda: store_scene_ids(store))


def store_scene_ids(store: Any) -> list[str] | None:
    """The store's distinct raw scene ids in natural order; ``None`` without a scene column.

    A plate map is keyed on the raw ``scene_id`` (never the normalized ``scene_key``),
    which the merged table keeps under the feature table's own name.
    """
    if store is None:
        return None
    columns = set(store.all_columns())
    for col in ("scene_id", "scene", "position"):
        if col in columns:
            return sorted(store.category_values(col), key=metadata_sort_key)
    return None


# ------------------------------------------------------------------ vocabulary
ROLE_COLUMN = "Metadata_control_type"
REPLICATE_COLUMN = "Metadata_Replicate"
COMPOUND_COLUMN = "Metadata_Compound"
PLATE_COLUMN = "Metadata_Plate"

#: Stored ``Metadata_control_type`` code -> label shown in the editor.
ROLE_LABELS: dict[str, str] = {
    "vehicle": "Vehicle",
    "negcon": "Negative control",
    "poscon": "Positive control",
    "trt": "Sample",
}
#: Units a concentration may be typed in; every one is stored as µM.
CONCENTRATION_UNITS: tuple[str, ...] = ("nM", "uM", "mM")

# Columns that place a scene on the plate; Clear keeps them.
_LAYOUT_COLUMNS = frozenset({"Metadata_Source", "Metadata_Batch", PLATE_COLUMN, "Metadata_Well", "Metadata_Site"})
_HEADERS = {
    PLATE_COLUMN: "Plate",
    "Metadata_Well": "Well",
    "Metadata_Site": "Site",
    COMPOUND_COLUMN: "Compound",
    CONCENTRATION_COLUMN: "Conc.",
    CONCENTRATION_UNIT_COLUMN: "Unit",
    ROLE_COLUMN: "Role",
    "Metadata_CellLine": "Cell line",
    REPLICATE_COLUMN: "Replicate group",
}
_TOOLTIPS = {
    CONCENTRATION_COLUMN: "A number in the Unit column's unit, or with its own unit (100 nM). Stored in µM.",
    CONCENTRATION_UNIT_COLUMN: "Unit of the Conc. value: nM, uM or mM. Every concentration is converted to µM.",
    ROLE_COLUMN: "Vehicle (vehicle), Negative control (negcon), Positive control (poscon) or Sample (trt).",
}
# (flex, minWidth) per column, default (1, 80): short codes narrow, names and doses wide,
# so the ten template columns fit a 1366 px window without a horizontal scroll.
_WIDTHS = {
    PLATE_COLUMN: (0.8, 64),
    "Metadata_Well": (0.6, 60),
    "Metadata_Site": (0.5, 56),
    CONCENTRATION_UNIT_COLUMN: (0.5, 60),
    COMPOUND_COLUMN: (1.6, 110),
    CONCENTRATION_COLUMN: (1.2, 96),
    ROLE_COLUMN: (1.3, 130),
    REPLICATE_COLUMN: (1.2, 96),
}
_SHOWN_SCENES = 4


def _blank(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if value is pd.NA:
        return True
    return not str(value).strip()


def _scene_list(scenes: Sequence[str]) -> str:
    shown = ", ".join(scenes[:_SHOWN_SCENES])
    return f"{shown}, ... ({len(scenes)} in all)" if len(scenes) > _SHOWN_SCENES else shown


# ------------------------------------------------------------------ grid <-> frame
def _ordered_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Add any missing template column (blank) and order ``scene_id``, template, then the rest."""
    frame = frame.copy()
    for col in TEMPLATE_COLUMNS:
        if col not in frame.columns:
            frame[col] = pd.array([None] * len(frame), dtype="string")
    rest = [c for c in frame.columns if c != "scene_id" and c not in TEMPLATE_COLUMNS]
    return frame[["scene_id", *TEMPLATE_COLUMNS, *rest]].reset_index(drop=True)


def rows_to_frame(rows: Iterable[Mapping[str, object]] | None) -> pd.DataFrame:
    """Grid rows -> a plate-map frame: text columns, blanks as NA, every template column present."""
    frame = pd.DataFrame.from_records(list(rows or []))
    if "scene_id" not in frame.columns:
        frame["scene_id"] = pd.array([None] * len(frame), dtype="string")
    for col in frame.columns:
        text = frame[col].astype("string").str.strip()
        frame[col] = text.mask(text == "")
    return _ordered_columns(frame)


def frame_to_rows(frame: pd.DataFrame) -> list[dict[str, str | None]]:
    """A plate-map frame -> JSON-safe grid rows (blank cells as ``None``)."""
    return [{str(c): None if _blank(v) else str(v) for c, v in rec.items()} for rec in frame.to_dict("records")]


def scene_prefix(scene_ids: Iterable[object]) -> str:
    """The prefix every scene id shares, up to and including its last ``_`` ("" for fewer than two scenes).

    Scene ids of one file differ only at the end (``..._S0``, ``..._S1``), so the grid
    shows them without this prefix rather than as identical truncated strings.
    """
    scenes = [str(s) for s in scene_ids if not _blank(s)]
    if len(scenes) < 2:
        return ""
    common = os.path.commonprefix(scenes)
    return common[: common.rfind("_") + 1]


def column_defs(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """AG Grid column definitions for ``frame``: scene read-only, Unit and Role as dropdowns."""
    prefix = scene_prefix(frame["scene_id"])
    longest = max((len(str(s)) - len(prefix) for s in frame["scene_id"].dropna()), default=8)
    scene: dict[str, Any] = {
        "field": "scene_id",
        "headerName": "Scene",
        "editable": False,
        "pinned": "left",
        "width": min(360, max(90, 28 + 8 * longest)),
        "tooltipField": "scene_id",
        "headerTooltip": f"Raw scene_id; the shared prefix {prefix!r} is not shown." if prefix else "Raw scene_id.",
    }
    if prefix:
        scene["valueFormatter"] = {
            "function": f"params.value ? params.value.slice({len(prefix)}) : params.value",
        }
    defs: list[dict[str, Any]] = [scene]
    for col in frame.columns:
        if col == "scene_id":
            continue
        spec: dict[str, Any] = {
            "field": col,
            "headerName": _HEADERS.get(col, col.removeprefix(METADATA_PREFIX)),
            "headerTooltip": _TOOLTIPS.get(col, col),
            "tooltipField": col,
        }
        spec["flex"], spec["minWidth"] = _WIDTHS.get(col, (1, 80))
        if col == CONCENTRATION_UNIT_COLUMN:
            spec["cellEditor"] = "agSelectCellEditor"
            spec["cellEditorParams"] = {"values": ["", *CONCENTRATION_UNITS]}
        elif col == ROLE_COLUMN:
            present = [str(v) for v in frame[col].dropna().unique() if str(v) not in ROLE_LABELS]
            labels = {"": "(blank)", **ROLE_LABELS, **{v: v for v in present}}
            spec["cellEditor"] = "agSelectCellEditor"
            spec["cellEditorParams"] = {"values": list(labels)}
            spec["refData"] = labels
        defs.append(spec)
    return defs


def merge_with_template(frame: pd.DataFrame, known_scenes: Iterable[str] | None) -> pd.DataFrame:
    """``frame`` plus a blank row for every project scene it lacks, in natural scene order."""
    frame = rows_to_frame(frame_to_rows(frame))
    if known_scenes is not None:
        missing = sorted(set(known_scenes) - set(frame["scene_id"].dropna()), key=metadata_sort_key)
        if missing:
            frame = pd.concat([frame, template_from_scenes(missing)], ignore_index=True)
    order = sorted(range(len(frame)), key=lambda i: metadata_sort_key(frame["scene_id"].iat[i]))
    return _ordered_columns(frame.iloc[order])


def _display_frame(frame: pd.DataFrame, known_scenes: Iterable[str] | None) -> pd.DataFrame:
    """The canonical form for the grid (concentrations in µM, wells as A01), template columns kept."""
    return _ordered_columns(validate_plate_map(frame, known_scenes).frame)


# ------------------------------------------------------------------ actions on a frame
def load_editor_frame(project_root: str, known_scenes: list[str] | None) -> tuple[pd.DataFrame, str, str]:
    """The grid for the modal: the saved plate map merged with every project scene.

    Returns ``(frame, message, color)``. Without a saved file the frame is the empty
    template; a saved file the features parser rejects is reported and the template shown.
    """
    template = template_from_scenes(known_scenes or [])
    if not project_root:
        return _ordered_columns(template), "This viewer has no project folder, so a plate map cannot be saved.", "red"
    path = plate_map_path(project_root)
    if not path.exists():
        return (
            _ordered_columns(template),
            f"No plate map yet for these {len(template)} scenes. Save writes {path}.",
            "blue",
        )
    try:
        sites = read_plate_sites(path)
    except ValueError as exc:
        return _ordered_columns(template), f"{path} could not be read, so an empty map is shown: {exc}", "red"
    frame = _display_frame(merge_with_template(sites, known_scenes), known_scenes)
    return frame, f"Loaded {path} ({int(sites['scene_id'].notna().sum())} scenes).", "blue"


def _target_mask(frame: pd.DataFrame, scene_ids: Iterable[str] | None) -> pd.Series:
    wanted = {str(s) for s in scene_ids or [] if not _blank(s)}
    if not wanted:
        raise ValueError("Tick the scenes to change first (shift-click a second box to tick a range).")
    return frame["scene_id"].isin(wanted)


def assign_values(
    frame: pd.DataFrame,
    scene_ids: Iterable[str] | None,
    *,
    compound: object = None,
    concentration: object = None,
    unit: object = CONCENTRATION_UNIT,
    role: object = None,
    replicate: object = None,
    plate: object = None,
) -> tuple[pd.DataFrame, str]:
    """Set every non-blank field on the selected scenes; blank fields leave the cells unchanged.

    The concentration is checked as typed (number plus nM/uM/mM) and converted to µM
    when the frame is next validated. Vehicle writes concentration 0, so giving a
    vehicle a concentration raises.
    """
    frame = rows_to_frame(frame_to_rows(frame))
    mask = _target_mask(frame, scene_ids)
    unit_text = CONCENTRATION_UNIT if _blank(unit) else str(unit).strip()
    role_text = None if _blank(role) else str(role).strip()
    has_conc = not _blank(concentration)
    # Raises an actionable message for a value or unit plate_map cannot read.
    dose = concentration_to_um(concentration, unit_text) if has_conc else None
    if role_text == "vehicle" and dose:
        raise ValueError(
            "A vehicle well is dose 0: leave Conc. blank when assigning Vehicle (it writes 0), or choose Sample."
        )
    updates: dict[str, str] = {}
    for col, value in (
        (COMPOUND_COLUMN, compound),
        (REPLICATE_COLUMN, replicate),
        (PLATE_COLUMN, plate),
    ):
        if not _blank(value):
            updates[col] = str(value).strip()
    if has_conc:
        updates[CONCENTRATION_COLUMN] = str(concentration).strip()
        updates[CONCENTRATION_UNIT_COLUMN] = unit_text
    if role_text:
        updates[ROLE_COLUMN] = role_text
        if role_text == "vehicle":
            updates[CONCENTRATION_COLUMN] = "0"
            updates[CONCENTRATION_UNIT_COLUMN] = CONCENTRATION_UNIT
    if not updates:
        raise ValueError("Nothing to assign: fill at least one of Compound, Conc., Role, Replicate group or Plate.")
    for col, value in updates.items():
        frame.loc[mask, col] = value
    names = [_HEADERS.get(c, c).lower() for c in updates if c != CONCENTRATION_UNIT_COLUMN]
    return frame, f"Set {', '.join(names)} on {int(mask.sum())} scene(s)."


def clear_values(frame: pd.DataFrame, scene_ids: Iterable[str] | None) -> tuple[pd.DataFrame, str]:
    """Blank every treatment column of the selected scenes; plate, well and site are kept."""
    frame = rows_to_frame(frame_to_rows(frame))
    mask = _target_mask(frame, scene_ids)
    cleared = [c for c in frame.columns if c != "scene_id" and c not in _LAYOUT_COLUMNS]
    frame.loc[mask, cleared] = pd.NA
    return frame, f"Cleared the treatment of {int(mask.sum())} scene(s); plate, well and site were kept."


def fill_series(
    frame: pd.DataFrame,
    scene_ids: Iterable[str] | None,
    *,
    top: object,
    unit: object = CONCENTRATION_UNIT,
    factor: object = 3,
    steps: object = None,
    direction: str = "scene",
    ascending: bool = False,
    compound: object = None,
) -> tuple[pd.DataFrame, str]:
    """Fill a serial dilution into the selected scenes with :func:`plate_map.fill_dilution_series`.

    ``direction`` is ``scene`` (natural scene order), ``row`` (along plate rows) or
    ``column`` (down plate columns). Blank ``steps`` with ``scene`` makes one series
    over the whole selection. ``ascending`` puts the lowest concentration first.
    Filled scenes without a role become Sample.
    """
    frame = rows_to_frame(frame_to_rows(frame))
    mask = _target_mask(frame, scene_ids)
    scenes = list(frame.loc[mask, "scene_id"])
    if _blank(top):
        raise ValueError("Enter the top (highest) concentration of the series.")
    if _blank(factor):
        raise ValueError("Enter the dilution factor (3 for a 3-fold series).")
    if _blank(steps):
        if direction != "scene":
            raise ValueError(f"Enter Steps: the number of selected wells in each plate {direction}.")
        n_steps = len(scenes)
    else:
        n_steps = int(float(str(steps)))
    unit_text = CONCENTRATION_UNIT if _blank(unit) else str(unit).strip()
    factor_value = float(str(factor))
    filled = fill_dilution_series(
        frame,
        top=float(str(top)),
        factor=factor_value,
        steps=n_steps,
        unit=unit_text,
        direction=direction,  # type: ignore[arg-type]  # validated by fill_dilution_series
        scenes=scenes,
        compound=None if _blank(compound) else str(compound).strip(),
    )
    series = dilution_series(float(str(top)), factor_value, n_steps, unit_text)
    if ascending:
        reverse = dict(zip(series, reversed(series), strict=True))
        filled.loc[mask, CONCENTRATION_COLUMN] = filled.loc[mask, CONCENTRATION_COLUMN].map(reverse)
    if ROLE_COLUMN not in filled.columns:
        filled[ROLE_COLUMN] = pd.array([None] * len(filled), dtype="string")
    filled.loc[mask & filled[ROLE_COLUMN].isna(), ROLE_COLUMN] = "trt"
    first, last = (series[-1], series[0]) if ascending else (series[0], series[-1])
    return _ordered_columns(filled), (
        f"Filled {len(scenes)} scene(s) with a {n_steps}-step {factor_value:g}-fold series, "
        f"{float(first):.4g} to {float(last):.4g} µM; scenes without a role became Sample."
    )


def _role_problems(frame: pd.DataFrame, errors: list[str], warnings: list[str]) -> None:
    """Vehicle wells that are not dose 0, and role values the viewer does not know."""
    if ROLE_COLUMN not in frame.columns:
        return
    units = frame[CONCENTRATION_UNIT_COLUMN] if CONCENTRATION_UNIT_COLUMN in frame.columns else None
    dosed: list[str] = []
    undosed: list[str] = []
    unknown: dict[str, list[str]] = {}
    for i, role in enumerate(frame[ROLE_COLUMN]):
        if _blank(role):
            continue
        scene = str(frame["scene_id"].iat[i])
        if str(role) not in ROLE_LABELS:
            unknown.setdefault(str(role), []).append(scene)
            continue
        if str(role) != "vehicle" or CONCENTRATION_COLUMN not in frame.columns:
            continue
        try:
            dose = concentration_to_um(frame[CONCENTRATION_COLUMN].iat[i], None if units is None else units.iat[i])
        except ValueError:
            continue  # the unreadable concentration is reported by validate_plate_map
        if dose is None:
            undosed.append(scene)
        elif dose != 0:
            dosed.append(scene)
    if dosed:
        errors.append(
            f"Scene(s) {_scene_list(dosed)} are Vehicle but have a concentration above 0; a vehicle well is "
            "dose 0. Set Conc. to 0, or change the role to Sample."
        )
    if undosed:
        warnings.append(
            f"Scene(s) {_scene_list(undosed)} are Vehicle with no Conc.; dose-response reads a vehicle well as "
            "dose 0 only when Conc. is 0 (assigning Vehicle writes it)."
        )
    for value, scenes in unknown.items():
        known = ", ".join(f"{label} ({code})" for code, label in ROLE_LABELS.items())
        warnings.append(
            f"Role {value!r} (scene(s) {_scene_list(scenes)}) is not one of {known}; dose-response treats it as "
            "a sample."
        )


def editor_problems(frame: pd.DataFrame, known_scenes: Iterable[str] | None) -> tuple[list[str], list[str]]:
    """Every error and warning :func:`plate_map.validate_plate_map` and the role rules find."""
    check = validate_plate_map(frame, known_scenes)
    errors, warnings = list(check.errors), list(check.warnings)
    _role_problems(check.frame, errors, warnings)
    return errors, warnings


def _has_assignments(frame: pd.DataFrame) -> bool:
    values = frame[[c for c in frame.columns if c != "scene_id"]]
    return bool(values.notna().to_numpy().any())


def save_editor_frame(
    project_root: str, frame: pd.DataFrame, known_scenes: list[str] | None
) -> tuple[Path | None, list[str], list[str]]:
    """Validate and write the plate map; returns ``(path or None, errors, warnings)``.

    Nothing is written when there are errors, when no cell is filled, or when the
    project folder cannot be written (the error says to download the CSV instead).
    """
    if not project_root:
        return None, ["This viewer has no project folder to save into; download the CSV instead."], []
    errors, warnings = editor_problems(frame, known_scenes)
    if not _has_assignments(rows_to_frame(frame_to_rows(frame))):
        errors.append(
            "Nothing to save: every cell is blank. Assign a compound, concentration, role or replicate group "
            "first, or close without saving."
        )
    if errors:
        return None, errors, warnings
    path = plate_map_path(project_root)
    try:
        write_plate_map(path, frame, known_scenes)
    except PlateMapError as exc:
        return None, list(exc.errors), warnings
    except OSError as exc:
        return (
            None,
            [
                f"Could not write {path}: {exc}. The project folder must be writable; download the CSV and give it "
                "to a features run as feat_plate_metadata_csv instead."
            ],
            warnings,
        )
    logger.info("Saved plate map %s (%d scenes)", path, len(frame))
    return path, [], warnings


def plate_map_csv_text(frame: pd.DataFrame, known_scenes: Iterable[str] | None) -> str:
    """The grid as the CSV :func:`plate_map.write_plate_map` writes (canonical, LF line endings)."""
    return validate_plate_map(frame, known_scenes).frame.to_csv(index=False, lineterminator="\n")


@dataclass(frozen=True)
class UploadResult:
    """A parsed upload: ``frame`` is ``None`` when the upload was rejected."""

    frame: pd.DataFrame | None
    errors: tuple[str, ...] = ()
    message: str = ""


def _read_header(path: Path) -> list[str]:
    if path.suffix == ".parquet":
        return [str(c) for c in pd.read_parquet(path).columns]
    return [str(c) for c in pd.read_csv(path, nrows=0).columns]


def parse_upload(contents: str, filename: str, known_scenes: list[str] | None) -> UploadResult:
    """Read an uploaded plate map exactly as a features run reads ``feat_plate_metadata_csv``.

    ``contents`` is the ``dcc.Upload`` data URL. The file goes through
    :func:`bfs2.io.plate_metadata.read_plate_sites`; an unreadable file, or one naming
    scenes this project does not have, is rejected with the reason. Anything else
    loads, with the project scenes it lacks added blank, and its problems are listed
    by the editor for fixing in the grid.
    """
    name = Path(filename or "upload.csv").name
    suffix = Path(name).suffix.lower()
    if suffix not in (".csv", ".parquet"):
        return UploadResult(None, (f"{name} is not a .csv or .parquet file; upload the plate map as CSV.",))
    try:
        data = base64.b64decode(str(contents).split(",", 1)[1], validate=True)
    except (IndexError, binascii.Error):
        return UploadResult(None, (f"{name} did not arrive as a readable upload; try uploading it again.",))
    with tempfile.TemporaryDirectory(prefix="bfs_plate_map_") as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(data)
        try:
            sites = read_plate_sites(path)
            header = _read_header(path)
        except (ValueError, OSError, KeyError) as exc:
            reason = str(exc).replace(str(path), name)
            return UploadResult(None, (f"{name} is not a plate map BFS can read: {reason}",))
    check = validate_plate_map(sites, known_scenes)
    if known_scenes is not None and set(check.frame["scene_id"].dropna()) - set(known_scenes):
        return UploadResult(None, (f"{name} was not loaded.", *check.errors))
    ignored = [c for c in header if c not in ("scene_id", "path", "scene_index") and not c.startswith(METADATA_PREFIX)]
    frame = _display_frame(merge_with_template(sites, known_scenes), known_scenes)
    added = len(frame) - int(sites["scene_id"].notna().sum())
    parts = [f"Loaded {name} into the grid ({int(sites['scene_id'].notna().sum())} scene rows)."]
    if added > 0:
        parts.append(f"{added} project scene(s) it does not list were added blank.")
    if ignored:
        parts.append(
            f"Columns {ignored} were ignored: a plate map keeps scene_id and Metadata_* columns "
            f"(rename e.g. {ignored[0]!r} to 'Metadata_{ignored[0]}')."
        )
    return UploadResult(frame, (), " ".join(parts))


def selected_scene_ids(selected: object) -> list[str]:
    """Scene ids of the grid's ``selectedRows``: row objects, or ``{"ids": [...]}`` as set from code."""
    if isinstance(selected, Mapping):
        return [str(s) for s in selected.get("ids") or [] if not _blank(s)]
    rows = selected if isinstance(selected, Sequence) and not isinstance(selected, str) else []
    return [str(r["scene_id"]) for r in rows if isinstance(r, Mapping) and not _blank(r.get("scene_id"))]


def selection_summary(selected: object) -> str:
    """The text above the grid for the ticked rows."""
    n = len(selected_scene_ids(selected))
    if not n:
        return "No scenes ticked. Tick rows (shift-click a second box for a range) to assign or fill them."
    return f"{n} scene(s) ticked."


# ------------------------------------------------------------------ Dash ids
PREFIX = "dv-pme"
OPEN_ID = f"{PREFIX}-open"
MODAL_ID = f"{PREFIX}-modal"
GRID_ID = f"{PREFIX}-grid"
#: Metadata revision, bumped after every successful Save. Wire a store rebuild to it.
REV_STORE_ID = f"{PREFIX}-rev"
UPLOAD_ID = f"{PREFIX}-upload"
DOWNLOAD_BUTTON_ID = f"{PREFIX}-download-button"
DOWNLOAD_ID = f"{PREFIX}-download"
SAVE_ID = f"{PREFIX}-save"
CLOSE_ID = f"{PREFIX}-close"
MESSAGE_ID = f"{PREFIX}-message"
PROBLEMS_ID = f"{PREFIX}-problems"
SELECTION_ID = f"{PREFIX}-selection"
ASSIGN_ID = f"{PREFIX}-assign"
CLEAR_ID = f"{PREFIX}-clear"
FILL_ID = f"{PREFIX}-fill"
A_COMPOUND_ID = f"{PREFIX}-a-compound"
A_CONC_ID = f"{PREFIX}-a-conc"
A_UNIT_ID = f"{PREFIX}-a-unit"
A_ROLE_ID = f"{PREFIX}-a-role"
A_REPLICATE_ID = f"{PREFIX}-a-replicate"
A_PLATE_ID = f"{PREFIX}-a-plate"
F_TOP_ID = f"{PREFIX}-f-top"
F_UNIT_ID = f"{PREFIX}-f-unit"
F_FACTOR_ID = f"{PREFIX}-f-factor"
F_STEPS_ID = f"{PREFIX}-f-steps"
F_DIRECTION_ID = f"{PREFIX}-f-direction"
F_ORDER_ID = f"{PREFIX}-f-order"
F_COMPOUND_ID = f"{PREFIX}-f-compound"

# dash-ag-grid evaluates this with AG Grid's themeQuartz in scope.
_GRID_THEME = (
    "themeQuartz.withParams({"
    "backgroundColor: 'var(--mantine-color-body)', "
    "foregroundColor: 'var(--mantine-color-text)', "
    "accentColor: 'var(--mantine-primary-color-filled)', "
    "borderColor: 'var(--mantine-color-default-border)', "
    "fontFamily: 'inherit', fontSize: 13, rowHeight: 32, headerHeight: 34})"
)

# Each control that fires the editor's one action callback -> the action it runs.
_TRIGGERS: dict[str, str] = {
    OPEN_ID: "open",
    CLOSE_ID: "close",
    ASSIGN_ID: "assign",
    CLEAR_ID: "clear",
    FILL_ID: "fill",
    UPLOAD_ID: "upload",
    SAVE_ID: "save",
}


@dataclass(frozen=True)
class ActionResult:
    """What one editor action changes; ``None`` fields are left as they are."""

    opened: bool | None = None
    frame: pd.DataFrame | None = None
    clear_selection: bool = False
    message: str | None = None
    color: str = "blue"
    details: tuple[str, ...] = ()
    bump_rev: bool = False


def handle_action(trigger: str, values: Mapping[str, Any], wiring: EditorWiring) -> ActionResult:
    """Run one editor action (``open``, ``close``, ``assign``, ``clear``, ``fill``, ``upload`` or ``save``)."""
    if trigger == "close":
        return ActionResult(opened=False)
    known = wiring.scene_ids()
    if trigger == "open":
        frame, message, color = load_editor_frame(wiring.project_root, known)
        return ActionResult(opened=True, frame=frame, clear_selection=True, message=message, color=color)
    if trigger == "upload":
        if not values.get("upload"):
            return ActionResult()
        result = parse_upload(values["upload"], values.get("filename") or "", known)
        if result.frame is None:
            return ActionResult(message=result.errors[0], color="red", details=result.errors[1:])
        return ActionResult(frame=result.frame, clear_selection=True, message=result.message)
    frame = rows_to_frame(values.get("row_data"))
    selected = selected_scene_ids(values.get("selected"))
    if trigger == "save":
        path, errors, warnings = save_editor_frame(wiring.project_root, frame, known)
        if path is None:
            return ActionResult(message="Not saved.", color="red", details=tuple(errors))
        return ActionResult(
            frame=_display_frame(frame, known),
            message=f"Saved {path}. The viewer reloads its data with the new metadata.",
            color="green",
            details=tuple(warnings),
            bump_rev=True,
        )
    try:
        if trigger == "assign":
            frame, message = assign_values(
                frame,
                selected,
                compound=values.get("a_compound"),
                concentration=values.get("a_conc"),
                unit=values.get("a_unit"),
                role=values.get("a_role"),
                replicate=values.get("a_replicate"),
                plate=values.get("a_plate"),
            )
        elif trigger == "clear":
            frame, message = clear_values(frame, selected)
        elif trigger == "fill":
            frame, message = fill_series(
                frame,
                selected,
                top=values.get("f_top"),
                unit=values.get("f_unit"),
                factor=values.get("f_factor"),
                steps=values.get("f_steps"),
                direction=values.get("f_direction") or "scene",
                ascending=values.get("f_order") == "ascending",
                compound=values.get("f_compound"),
            )
        else:
            raise ValueError(f"Unknown plate-map editor action {trigger!r}.")
    except ValueError as exc:
        return ActionResult(message=str(exc), color="red")
    return ActionResult(frame=_display_frame(frame, known), message=message)


# ------------------------------------------------------------------ layout
def _message(text: str | None, color: str, details: Sequence[str] = ()) -> Any:
    import dash_mantine_components as dmc

    if not text:
        return None
    body: list[Any] = [dmc.Text(text, size="sm")]
    if details:
        body.append(dmc.List([dmc.ListItem(d) for d in details], size="sm", spacing=2, mt=4))
    return dmc.Alert(body, color=color, variant="light", p="xs")


def _problems(errors: Sequence[str], warnings: Sequence[str]) -> Any:
    import dash_mantine_components as dmc

    if not errors and not warnings:
        return dmc.Text("No problems found.", size="xs", c="dimmed")
    blocks = []
    if errors:
        blocks.append(_message(f"{len(errors)} problem(s) to fix before saving:", "red", errors))
    if warnings:
        blocks.append(_message(f"{len(warnings)} note(s):", "yellow", warnings))
    return dmc.Stack(blocks, gap=4)


def components(ctx: object) -> list:
    """The "Edit plate map" button, the editor modal, the revision store and the download."""
    import dash_ag_grid as dag
    import dash_mantine_components as dmc
    from dash import dcc, html
    from dash_iconify import DashIconify

    wiring = wiring_from_ctx(ctx)
    target = str(plate_map_path(wiring.project_root)) if wiring.project_root else "(no project folder)"
    unit_data = [{"value": u, "label": u} for u in CONCENTRATION_UNITS]
    role_data = [{"value": code, "label": label} for code, label in ROLE_LABELS.items()]

    grid = dag.AgGrid(
        id=GRID_ID,
        rowData=[],
        columnDefs=[],
        getRowId="params.data.scene_id",
        # No column filters: every action reads all of rowData, and a filtered-out row
        # must not look like a row that is not there.
        defaultColDef={"editable": True, "resizable": True, "sortable": True, "filter": False},
        dashGridOptions={
            # AG Grid 33+ ignores the legacy ag-theme-* class names; colour the theme from
            # Mantine's variables so the grid follows the viewer's light/dark scheme.
            "theme": {"function": _GRID_THEME},
            "rowSelection": {"mode": "multiRow", "checkboxes": True, "headerCheckbox": True},
            "selectionColumnDef": {"pinned": "left", "width": 48, "maxWidth": 48},
            "stopEditingWhenCellsLoseFocus": True,
            "undoRedoCellEditing": True,
            "animateRows": False,
            "tooltipShowDelay": 300,
        },
        style={"height": 420, "width": "100%"},
    )
    assign = dmc.Fieldset(
        legend="Assign to ticked scenes",
        children=dmc.Stack(
            [
                dmc.SimpleGrid(
                    cols=2,
                    spacing="xs",
                    children=[
                        dmc.TextInput(id=A_COMPOUND_ID, label="Compound", placeholder="unchanged", size="xs"),
                        dmc.Group(
                            [
                                dmc.NumberInput(
                                    id=A_CONC_ID, label="Conc.", placeholder="unchanged", min=0, size="xs", flex=1
                                ),
                                dmc.Select(id=A_UNIT_ID, label="Unit", data=unit_data, value="uM", size="xs", w=80),
                            ],
                            gap=4,
                            wrap="nowrap",
                            align="flex-end",
                        ),
                        dmc.Select(
                            id=A_ROLE_ID,
                            label="Role",
                            data=role_data,
                            placeholder="unchanged",
                            clearable=True,
                            size="xs",
                        ),
                        dmc.TextInput(id=A_REPLICATE_ID, label="Replicate group", placeholder="unchanged", size="xs"),
                        dmc.TextInput(id=A_PLATE_ID, label="Plate", placeholder="unchanged", size="xs"),
                    ],
                ),
                dmc.Group(
                    [
                        dmc.Button("Apply to ticked", id=ASSIGN_ID, size="xs", disabled=True),
                        dmc.Button(
                            "Clear ticked", id=CLEAR_ID, size="xs", variant="subtle", color="red", disabled=True
                        ),
                    ],
                    gap="xs",
                ),
            ],
            gap="xs",
        ),
    )
    fill = dmc.Fieldset(
        legend="Dilution series",
        children=dmc.Stack(
            [
                dmc.SimpleGrid(
                    cols=2,
                    spacing="xs",
                    children=[
                        dmc.Group(
                            [
                                dmc.NumberInput(id=F_TOP_ID, label="Top conc.", min=0, size="xs", flex=1),
                                dmc.Select(id=F_UNIT_ID, label="Unit", data=unit_data, value="uM", size="xs", w=80),
                            ],
                            gap=4,
                            wrap="nowrap",
                            align="flex-end",
                        ),
                        dmc.NumberInput(
                            id=F_FACTOR_ID, label="Fold dilution", value=3, min=1, decimalScale=3, size="xs"
                        ),
                        dmc.NumberInput(
                            id=F_STEPS_ID,
                            label="Steps",
                            placeholder="all ticked scenes",
                            min=1,
                            allowDecimal=False,
                            size="xs",
                        ),
                        dmc.TextInput(id=F_COMPOUND_ID, label="Compound", placeholder="unchanged", size="xs"),
                    ],
                ),
                dmc.Group(
                    [
                        dmc.SegmentedControl(
                            id=F_DIRECTION_ID,
                            value="scene",
                            size="xs",
                            data=[
                                {"value": "scene", "label": "Scene order"},
                                {"value": "row", "label": "Along plate rows"},
                                {"value": "column", "label": "Down plate columns"},
                            ],
                        ),
                        dmc.SegmentedControl(
                            id=F_ORDER_ID,
                            value="descending",
                            size="xs",
                            data=[
                                {"value": "descending", "label": "High → low"},
                                {"value": "ascending", "label": "Low → high"},
                            ],
                        ),
                    ],
                    gap="xs",
                ),
                dmc.Button("Fill ticked", id=FILL_ID, size="xs", disabled=True, w="fit-content"),
            ],
            gap="xs",
        ),
    )
    modal = dmc.Modal(
        id=MODAL_ID,
        title="Plate map",
        opened=False,
        size="90%",
        # Not keepMounted: a grid kept mounted across a close/reopen stopped reporting
        # virtualRowData, cellValueChanged and selectedRows to Dash (seen on DMC 3).
        keepMounted=False,
        children=dmc.Stack(
            [
                dmc.Text(
                    f"One row per scene. Saved to {target}, which a features run also reads as "
                    "feat_plate_metadata_csv. Concentrations are stored in µM.",
                    size="xs",
                    c="dimmed",
                ),
                dmc.Group(
                    [
                        dmc.Text(selection_summary([]), id=SELECTION_ID, size="sm"),
                        dmc.Group(
                            [
                                dcc.Upload(
                                    id=UPLOAD_ID,
                                    accept=".csv,.parquet",
                                    children=dmc.Button(
                                        "Upload CSV",
                                        size="xs",
                                        variant="subtle",
                                        leftSection=DashIconify(icon="tabler:upload", width=12),
                                    ),
                                ),
                                dmc.Button(
                                    "Download CSV",
                                    id=DOWNLOAD_BUTTON_ID,
                                    size="xs",
                                    variant="subtle",
                                    leftSection=DashIconify(icon="tabler:download", width=12),
                                ),
                            ],
                            gap="xs",
                        ),
                    ],
                    justify="space-between",
                ),
                grid,
                dmc.SimpleGrid(cols={"base": 1, "md": 2}, spacing="sm", children=[assign, fill]),
                html.Div(id=MESSAGE_ID),
                html.Div(id=PROBLEMS_ID),
                dmc.Group(
                    [
                        dmc.Button("Close", id=CLOSE_ID, size="sm", variant="default"),
                        dmc.Button(
                            "Save",
                            id=SAVE_ID,
                            size="sm",
                            leftSection=DashIconify(icon="tabler:device-floppy", width=14),
                        ),
                    ],
                    justify="flex-end",
                ),
            ],
            gap="sm",
        ),
    )
    return [
        dmc.Button(
            "Edit plate map…",
            id=OPEN_ID,
            size="xs",
            variant="light",
            leftSection=DashIconify(icon="tabler:grid-dots", width=14),
        ),
        modal,
        dcc.Store(id=REV_STORE_ID, data=0),
        dcc.Download(id=DOWNLOAD_ID),
    ]


# ------------------------------------------------------------------ callbacks
def register(app: Any, ctx: object) -> None:
    """Add the editor's callbacks to ``app``; every id they use comes from :func:`components`."""
    from dash import Input, Output, State, dcc, no_update
    from dash import ctx as dash_ctx

    wiring = wiring_from_ctx(ctx)

    @app.callback(
        output={
            "opened": Output(MODAL_ID, "opened"),
            "row_data": Output(GRID_ID, "rowData"),
            "column_defs": Output(GRID_ID, "columnDefs"),
            "selected": Output(GRID_ID, "selectedRows"),
            "message": Output(MESSAGE_ID, "children"),
            "rev": Output(REV_STORE_ID, "data"),
            "upload": Output(UPLOAD_ID, "contents"),
        },
        inputs={
            action: Input(id_, "contents" if id_ == UPLOAD_ID else "n_clicks") for id_, action in _TRIGGERS.items()
        },
        state={
            "filename": State(UPLOAD_ID, "filename"),
            "row_data_state": State(GRID_ID, "rowData"),
            "selected_state": State(GRID_ID, "selectedRows"),
            "rev_state": State(REV_STORE_ID, "data"),
            "a_compound": State(A_COMPOUND_ID, "value"),
            "a_conc": State(A_CONC_ID, "value"),
            "a_unit": State(A_UNIT_ID, "value"),
            "a_role": State(A_ROLE_ID, "value"),
            "a_replicate": State(A_REPLICATE_ID, "value"),
            "a_plate": State(A_PLATE_ID, "value"),
            "f_top": State(F_TOP_ID, "value"),
            "f_unit": State(F_UNIT_ID, "value"),
            "f_factor": State(F_FACTOR_ID, "value"),
            "f_steps": State(F_STEPS_ID, "value"),
            "f_direction": State(F_DIRECTION_ID, "value"),
            "f_order": State(F_ORDER_ID, "value"),
            "f_compound": State(F_COMPOUND_ID, "value"),
        },
        prevent_initial_call=True,
    )
    def _on_action(**kwargs):
        trigger = _TRIGGERS[dash_ctx.triggered_id]
        values = dict(kwargs, row_data=kwargs["row_data_state"], selected=kwargs["selected_state"])
        result = handle_action(trigger, values, wiring)
        return {
            "opened": no_update if result.opened is None else result.opened,
            "row_data": no_update if result.frame is None else frame_to_rows(result.frame),
            "column_defs": no_update if result.frame is None else column_defs(result.frame),
            "selected": [] if result.clear_selection else no_update,
            "message": no_update if result.message is None else _message(result.message, result.color, result.details),
            "rev": int(kwargs["rev_state"] or 0) + 1 if result.bump_rev else no_update,
            "upload": None if trigger == "upload" else no_update,
        }

    # The grid edits the row objects of rowData in place, so rowData always holds the
    # edits but an edit never fires a rowData Input; cellValueChanged is what an edit fires.
    @app.callback(
        Output(PROBLEMS_ID, "children"),
        Input(GRID_ID, "rowData"),
        Input(GRID_ID, "cellValueChanged"),
        prevent_initial_call=True,
    )
    def _on_rows(row_data, _changed):
        if not row_data:
            return None
        errors, warnings = editor_problems(rows_to_frame(row_data), wiring.scene_ids())
        return _problems(errors, warnings)

    @app.callback(
        Output(SELECTION_ID, "children"),
        Output(ASSIGN_ID, "disabled"),
        Output(CLEAR_ID, "disabled"),
        Output(FILL_ID, "disabled"),
        Input(GRID_ID, "selectedRows"),
        prevent_initial_call=True,
    )
    def _on_selection(selected):
        none = not selected_scene_ids(selected)
        return selection_summary(selected), none, none, none

    @app.callback(
        Output(DOWNLOAD_ID, "data"),
        Input(DOWNLOAD_BUTTON_ID, "n_clicks"),
        State(GRID_ID, "rowData"),
        prevent_initial_call=True,
    )
    def _on_download(_n, row_data):
        text = plate_map_csv_text(rows_to_frame(row_data), wiring.scene_ids())
        return dcc.send_string(text, "plate_map.csv", type="text/csv")
