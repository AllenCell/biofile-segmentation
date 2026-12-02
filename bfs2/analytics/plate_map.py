"""Plate-map sidecar for the Data Viewer: ``<project>/.data_viewer/plate_map.csv``.

A plate map says what was done to each imaged scene: its plate and well, and the
treatment (compound, concentration, control type, ...). It has one row per scene,
keyed on the **raw** ``scene_id`` of the feature table, never on the viewer's
normalized ``scene_key``, which collapses ``S<n>`` tokens across files.

The file is written in the format :func:`bfs2.io.plate_metadata.load_plate_metadata`
reads, so the same file can be given to a features run as ``feat_plate_metadata_csv``
and every object row gets the same ``Metadata_*`` columns. Reading goes through that
module's own parser (:func:`~bfs2.io.plate_metadata.read_plate_sites`), so whatever the
viewer accepts, the features stage accepts too.

On top of that parser this module checks what a plate map needs and a site table does
not: scenes the project does not have, two scenes claiming one well, sites of one well
with different treatments, and concentrations. Concentrations are stored in µM: a
``Metadata_Concentration`` written as ``100 nM``, or as ``100`` with
``Metadata_ConcentrationUnit`` ``nM``, becomes ``0.1`` with unit ``uM``.

Every ``Metadata_*`` value is text (VARCHAR), whatever the input types were;
:func:`metadata_sort_key` orders such values numerically when they parse as numbers
and naturally otherwise (``S2`` before ``S10``).
"""

from __future__ import annotations

import logging
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal

import pandas as pd

from ..io.plate_metadata import METADATA_PREFIX, PLATE_COLUMNS, normalize_well, read_plate_sites
from ..utils.path_utils import win_safe_path
from .presets import PRESETS_DIRNAME

__all__ = [
    "CONCENTRATION_COLUMN",
    "CONCENTRATION_UNIT",
    "CONCENTRATION_UNIT_COLUMN",
    "PLATE_MAP_FILENAME",
    "TEMPLATE_COLUMNS",
    "PlateMapCheck",
    "PlateMapError",
    "concentration_to_um",
    "dilution_series",
    "fill_dilution_series",
    "metadata_sort_key",
    "plate_map_path",
    "read_plate_map",
    "template_from_scenes",
    "validate_plate_map",
    "write_plate_map",
]

logger = logging.getLogger(__name__)

PLATE_MAP_FILENAME = "plate_map.csv"

CONCENTRATION_COLUMN = "Metadata_Concentration"
CONCENTRATION_UNIT_COLUMN = "Metadata_ConcentrationUnit"
# Every concentration in a plate map is stored in this unit (ASCII, so the CSV
# reads the same in any editor's codepage).
CONCENTRATION_UNIT = "uM"

# Columns of a fresh plate map, after scene_id.
TEMPLATE_COLUMNS: tuple[str, ...] = (
    "Metadata_Plate",
    "Metadata_Well",
    "Metadata_Site",
    "Metadata_Compound",
    CONCENTRATION_COLUMN,
    CONCENTRATION_UNIT_COLUMN,
    "Metadata_control_type",
    "Metadata_CellLine",
    "Metadata_Replicate",
)

# Non-metadata columns a BFS site table or filelist carries
# (bfs2.io.cellpainting_plates.write_plate_scenes). They locate the scene's files
# rather than describe its treatment, so an imported table drops them instead of
# prefixing them into Metadata_path and the like.
_SITE_TABLE_COLUMNS = ("path", "scene_index", "selected", "channel_names")

# The keys of a site. Every other Metadata_* column describes the well, so the
# sites of one well must agree on it.
_WELL_KEY_COLUMNS = ("Metadata_Plate", "Metadata_Well", "Metadata_Site")

# Molar units -> factor to µM, exact. Two-letter units match case-insensitively
# ("nm" in a concentration column can only mean nM); molar itself must be "M".
_MOLAR_TO_UM = {"pm": Decimal("1e-6"), "nm": Decimal("1e-3"), "um": Decimal(1), "mm": Decimal(1000)}
_MOLAR = Decimal(10**6)
_ACCEPTED_UNITS = "pM, nM, uM (or µM), mM or M"
# A number, then optionally a unit that starts with a letter or % (so "1,000 nM" is unreadable, not unit ",000 nM").
_CONCENTRATION_RE = re.compile(r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*((?:[^\W\d_]|%).*)?$")
_WELL_PARTS_RE = re.compile(r"^([A-Z]{1,2})(\d{2,3})$")
_DIGIT_RUNS_RE = re.compile(r"(\d+)")
# Problems shown in a PlateMapError message; PlateMapError.errors keeps them all.
_MAX_ERRORS_SHOWN = 10


class PlateMapError(ValueError):
    """A plate map that cannot be used; ``errors`` lists every problem found."""

    def __init__(self, source: object, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        shown = "\n".join(f"- {e}" for e in self.errors[:_MAX_ERRORS_SHOWN])
        hidden = len(self.errors) - _MAX_ERRORS_SHOWN
        more = f"\n- ... and {hidden} more" if hidden > 0 else ""
        super().__init__(f"Plate map {source} has {len(self.errors)} problem(s):\n{shown}{more}")


@dataclass(frozen=True, eq=False)
class PlateMapCheck:
    """Result of :func:`validate_plate_map`.

    ``frame`` is the canonical plate map (prefixed columns, text values, wells
    normalized, concentrations in µM, rows in natural scene order); write or join it
    only when ``errors`` is empty. ``warnings`` are allowed but probably unintended.
    """

    frame: pd.DataFrame
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def plate_map_path(project_root: str | os.PathLike[str]) -> Path:
    """``<project_root>/.data_viewer/plate_map.csv``. Nothing is created here."""
    return Path(project_root) / PRESETS_DIRNAME / PLATE_MAP_FILENAME


def _is_blank(value: object) -> bool:
    if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)):
        return True
    return not str(value).strip()


def metadata_sort_key(value: object) -> tuple[object, ...]:
    """Sort key for ``Metadata_*`` text: numbers by value, then text in natural order, blanks last.

    ``sorted(['10', '3', '0.1', '1'], key=metadata_sort_key)`` gives
    ``['0.1', '1', '3', '10']``, and scene ids sort ``..._S2`` before ``..._S10``.
    Any mix of values compares without raising.
    """
    if _is_blank(value):
        return (2, (), "")
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        number = math.nan
    if math.isfinite(number):
        return (0, number, text)
    # re.split with one capture group puts the digit runs at the odd indices.
    parts = tuple(
        (0, int(part), "") if i % 2 else (1, 0, part.casefold())
        for i, part in enumerate(_DIGIT_RUNS_RE.split(text))
        if part
    )
    return (1, parts, text)


def _molar_factor(unit: str) -> Decimal | None:
    """Factor converting ``unit`` to µM, or None when ``unit`` is not molar."""
    text = unit.strip().replace("µ", "u").replace("μ", "u")  # micro sign and Greek mu
    if text == "M":
        return _MOLAR
    return _MOLAR_TO_UM.get(text.casefold()) if len(text) == 2 else None


def _format_um(value: float) -> str:
    """A µM value as text with up to 12 significant digits (0.3 nM reads 0.0003, without float noise)."""
    return "0" if value == 0 else format(value, ".12g")


def concentration_to_um(value: object, unit: object = None) -> float | None:
    """Parse one concentration into µM; ``None`` for a blank value.

    ``value`` is a number with an optional molar unit (``10 uM``, ``10 µM``, ``100nM``,
    ``1e-6 M``); ``unit`` is the ``Metadata_ConcentrationUnit`` cell, used when the
    value carries none. Zero needs no unit. Raises ``ValueError`` saying what to write
    instead for a value that is not a number, a missing or non-molar unit, a unit that
    contradicts the unit column, or a negative or non-finite number.
    """
    if _is_blank(value):
        return None
    text = str(value).strip()
    match = _CONCENTRATION_RE.match(text)
    if not match:
        raise ValueError(
            f"cannot read {text!r} as a concentration: write a number with a molar unit, such as "
            "'10 uM', '100 nM' or '1 mM'. For vehicle wells put the vehicle in Metadata_Compound "
            "and 0 here."
        )
    number = Decimal(match.group(1))
    if not number.is_finite() or number < 0 or not math.isfinite(float(number)):
        raise ValueError(f"concentration {text!r} must be zero or a positive number.")
    value_unit = (match.group(2) or "").strip()
    column_unit = "" if _is_blank(unit) else str(unit).strip()
    for written in (value_unit, column_unit):
        if written and _molar_factor(written) is None:
            raise ValueError(
                f"concentration {text!r} has unit {written!r}, which is not a molar unit; use "
                f"{_ACCEPTED_UNITS}. Mass and percent units are not supported in a plate map."
            )
    if value_unit and column_unit and _molar_factor(value_unit) != _molar_factor(column_unit):
        raise ValueError(
            f"concentration {text!r} says {value_unit} but {CONCENTRATION_UNIT_COLUMN} says {column_unit}; "
            "keep the unit in one place or make the two agree."
        )
    chosen = value_unit or column_unit
    factor = _molar_factor(chosen) if chosen else None
    if factor is None:
        if number == 0:
            return 0.0
        raise ValueError(
            f"concentration {text!r} has no unit: write it into the value ('{text} uM') or fill "
            f"{CONCENTRATION_UNIT_COLUMN} ({_ACCEPTED_UNITS})."
        )
    return float(number * factor) + 0.0  # + 0.0 turns -0.0 into 0.0


def _examples(items: Sequence[object], limit: int = 5) -> str:
    shown = ", ".join(str(i) for i in items[:limit])
    return f"{shown}, ... ({len(items)} in all)" if len(items) > limit else shown


def _as_text(frame: pd.DataFrame) -> pd.DataFrame:
    """Every column as stripped text with blanks as NA (a whole-number float reads ``1``, not ``1.0``)."""
    out = frame.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]) and (out[col].dropna() % 1 == 0).all():
            out[col] = out[col].astype("Int64")
        out[col] = out[col].astype("string").str.strip()
        out[col] = out[col].mask(out[col] == "")
    return out


def _canonical_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    """Prefix the metadata columns and drop site-table bookkeeping; ``(None, error)`` when that fails."""
    frame = frame.rename(columns=lambda c: str(c).strip())
    if "scene_id" not in frame.columns:
        return None, (
            f"There is no scene_id column (found {list(frame.columns)}); a plate map has one row per scene, "
            "keyed on the scene_id of the feature table."
        )
    frame = frame.drop(columns=[c for c in _SITE_TABLE_COLUMNS if c in frame.columns])
    renamed = {c: c if c == "scene_id" or c.startswith(METADATA_PREFIX) else f"{METADATA_PREFIX}{c}" for c in frame}
    clashes = sorted(new for new, n in Counter(renamed.values()).items() if n > 1)
    if clashes:
        return None, (
            f"Columns {clashes} appear twice once the {METADATA_PREFIX} prefix is added (e.g. 'Compound' and "
            f"'Metadata_Compound'); keep one of each."
        )
    frame = frame.rename(columns=renamed)
    for col in ("Metadata_Plate", "Metadata_Well"):  # read_plate_sites requires both columns
        if col not in frame.columns:
            frame[col] = pd.NA
    out = _as_text(frame)
    out["Metadata_Well"] = out["Metadata_Well"].map(normalize_well, na_action="ignore").astype("string")
    return out, None


def _check_scenes(
    frame: pd.DataFrame, known_scenes: Iterable[object] | None, errors: list[str], warnings: list[str]
) -> None:
    """Rows without a scene, conflicting rows for one scene, and scenes the project does not have."""
    blank = frame["scene_id"].isna()
    if blank.any():
        errors.append(f"{int(blank.sum())} row(s) have no scene_id; fill it in or delete those rows.")
    scenes = frame.loc[~blank, "scene_id"]
    duplicated = sorted(set(scenes[scenes.duplicated()]), key=metadata_sort_key)
    if duplicated:
        errors.append(
            f"Scene(s) {_examples(duplicated)} have more than one row, with different values; give each scene one row."
        )
    if known_scenes is None:
        return
    known = {str(s).strip() for s in known_scenes if not _is_blank(s)}
    unknown = sorted(set(scenes) - known, key=metadata_sort_key)
    if unknown:
        hint = ""
        if all(any(k.endswith(f"_{u}") for k in known) for u in unknown):
            full = min((k for k in known if k.endswith(f"_{unknown[0]}")), key=metadata_sort_key)
            hint = f" They look like short scene names: write the full scene_id ({unknown[0]!r} is {full!r})."
        errors.append(
            f"{len(unknown)} scene(s) are not scenes of this project: {_examples(unknown)}. Remove those rows "
            f"or correct their scene_id; this project's scenes look like "
            f"{_examples(sorted(known, key=metadata_sort_key), 3)}.{hint}"
        )
    missing = sorted(known - set(scenes), key=metadata_sort_key)
    if missing:
        warnings.append(
            f"{len(missing)} of {len(known)} scenes of this project have no row (e.g. {_examples(missing, 3)}); "
            "their objects get no plate-map values."
        )


def _canonical_concentrations(frame: pd.DataFrame, errors: list[str]) -> None:
    """Rewrite the concentrations in µM in place, with one error per distinct unreadable value.

    When any value fails, both columns are left exactly as written: a frame with some
    values in µM next to units still reading nM would be re-read as nM once fixed.
    """
    if CONCENTRATION_COLUMN not in frame.columns:
        return
    units = frame[CONCENTRATION_UNIT_COLUMN] if CONCENTRATION_UNIT_COLUMN in frame.columns else None
    parsed: dict[tuple[object, object], str | None] = {}
    failed: dict[tuple[object, object], tuple[str, dict[str, None]]] = {}
    keys: list[tuple[object, object]] = []
    for i, value in enumerate(frame[CONCENTRATION_COLUMN]):
        unit = None if units is None else units.iat[i]
        key = (None if _is_blank(value) else value, None if _is_blank(unit) else unit)
        keys.append(key)
        if key not in parsed and key not in failed:
            try:
                um = concentration_to_um(value, unit)
            except ValueError as exc:
                failed[key] = (str(exc), {})
            else:
                parsed[key] = None if um is None else _format_um(um)
        if key in failed:
            failed[key][1][str(frame["scene_id"].iat[i])] = None
    for message, scenes in failed.values():
        errors.append(f"{CONCENTRATION_COLUMN} of scene(s) {_examples(list(scenes), 3)}: {message}")
    if failed:
        return
    out = [parsed[key] for key in keys]
    frame[CONCENTRATION_COLUMN] = pd.array(out, dtype="string")
    frame[CONCENTRATION_UNIT_COLUMN] = pd.array(
        [None if v is None else CONCENTRATION_UNIT for v in out], dtype="string"
    )


def _check_wells(frame: pd.DataFrame, errors: list[str]) -> None:
    """Two scenes on one site of a well, and sites of one well with different treatments."""
    site_col = frame["Metadata_Site"] if "Metadata_Site" in frame.columns else None
    # The unit column follows the concentration, so a conflict there is reported once, on the concentration.
    skip = (*_WELL_KEY_COLUMNS, CONCENTRATION_UNIT_COLUMN)
    per_well = [c for c in frame.columns if c.startswith(METADATA_PREFIX) and c not in skip]
    wells: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, (plate, well) in enumerate(zip(frame["Metadata_Plate"], frame["Metadata_Well"], strict=True)):
        if not _is_blank(well):
            wells[("" if _is_blank(plate) else str(plate), str(well))].append(i)
    for (plate, well), rows in wells.items():
        if len(rows) < 2:
            continue
        label = f"well {well} of plate {plate}" if plate else f"well {well}"
        sites = [None if site_col is None or _is_blank(site_col.iat[i]) else str(site_col.iat[i]) for i in rows]
        for site, n in Counter(sites).items():
            if n < 2:
                continue
            scenes = [str(frame["scene_id"].iat[i]) for i, s in zip(rows, sites, strict=True) if s == site]
            if site is None:
                errors.append(
                    f"Scenes {_examples(scenes, 3)} are all {label} with no Metadata_Site: if they are sites of "
                    "one well, number them in Metadata_Site (1, 2, ...); otherwise correct the well."
                )
            else:
                errors.append(
                    f"Scenes {_examples(scenes, 3)} are all site {site} of {label}; each site is one scene, so "
                    "correct the well or the site."
                )
        for col in per_well:
            values = [(str(frame["scene_id"].iat[i]), frame[col].iat[i]) for i in rows]
            if len({None if _is_blank(v) else str(v) for _, v in values}) > 1:
                shown = [f"{scene}: {'(blank)' if _is_blank(v) else v}" for scene, v in values]
                errors.append(
                    f"{label[0].upper()}{label[1:]} has different {col} values across its scenes "
                    f"({_examples(shown, 3)}); a well has one treatment, so give all its sites the same {col}."
                )


def validate_plate_map(frame: pd.DataFrame, known_scenes: Iterable[object] | None = None) -> PlateMapCheck:
    """Check a plate map and return its canonical form with every problem found.

    Columns other than ``scene_id`` get the ``Metadata_`` prefix (the site-table
    bookkeeping columns ``path``/``scene_index``/``selected``/``channel_names`` are
    dropped), values become text, wells are normalized (``a1`` -> ``A01``),
    concentrations are rewritten in µM, exact duplicate rows are dropped and the rows
    sorted in natural scene order. ``known_scenes`` (the project's raw scene ids),
    when given, makes a scene the project does not have an error and a project scene
    without a row a warning.
    """
    out, error = _canonical_columns(frame)
    if out is None:
        return PlateMapCheck(frame=frame.copy(), errors=(str(error),), warnings=())
    errors: list[str] = []
    warnings: list[str] = []
    if out.empty:
        errors.append("There are no rows; a plate map has one row per scene.")
    _canonical_concentrations(out, errors)
    out = out.drop_duplicates().reset_index(drop=True)
    _check_scenes(out, known_scenes, errors, warnings)
    _check_wells(out, errors)
    blank_plate = int(out["Metadata_Plate"].isna().sum())
    if blank_plate:
        warnings.append(
            f"Metadata_Plate is blank for {blank_plate} scene(s): the Data Viewer can use this plate map, but a "
            "features run given it as feat_plate_metadata_csv attaches values only to scenes with a plate."
        )
    order = sorted(range(len(out)), key=lambda i: metadata_sort_key(out["scene_id"].iat[i]))
    columns = ["scene_id", *[c for c in PLATE_COLUMNS if c in out.columns]]
    columns += [c for c in out.columns if c not in columns]
    return PlateMapCheck(
        frame=out.iloc[order][columns].reset_index(drop=True), errors=tuple(errors), warnings=tuple(warnings)
    )


def read_plate_map(path: str | os.PathLike[str], known_scenes: Iterable[object] | None = None) -> pd.DataFrame:
    """Read a plate map with the features stage's own parser, then validate it.

    The file is parsed by :func:`bfs2.io.plate_metadata.read_plate_sites`, exactly as a
    features run reads ``feat_plate_metadata_csv``: it needs a ``scene_id`` column (or a
    filelist's ``path`` + ``scene_index``) and ``Metadata_Plate`` and ``Metadata_Well``
    columns, and only ``Metadata_*`` columns are kept. Raises ``FileNotFoundError`` for a
    missing file, ``ValueError`` for what that parser rejects and :class:`PlateMapError`
    for what :func:`validate_plate_map` rejects. Warnings are logged.
    """
    path = Path(path)
    check = validate_plate_map(read_plate_sites(path), known_scenes)
    if check.errors:
        raise PlateMapError(path, check.errors)
    for warning in check.warnings:
        logger.info("Plate map %s: %s", path, warning)
    return check.frame


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` as UTF-8 with LF endings, replacing it only once fully written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(win_safe_path(tmp_name), win_safe_path(path))
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def write_plate_map(
    path: str | os.PathLike[str],
    frame: pd.DataFrame,
    known_scenes: Iterable[object] | None = None,
) -> Path:
    """Validate ``frame`` and write it to ``path`` (normally :func:`plate_map_path`).

    The canonical form from :func:`validate_plate_map` is written atomically as UTF-8
    with LF line endings and blanks as empty cells, so :func:`read_plate_map` and
    ``load_plate_metadata`` read it back unchanged. Raises :class:`PlateMapError` and
    leaves an existing file untouched when there are errors.
    """
    path = Path(path)
    check = validate_plate_map(frame, known_scenes)
    if check.errors:
        raise PlateMapError(path, check.errors)
    for warning in check.warnings:
        logger.info("Plate map %s: %s", path, warning)
    _atomic_write_text(path, check.frame.to_csv(index=False, lineterminator="\n"))
    return path


def template_from_scenes(scene_ids: Iterable[object], plate: str | None = None) -> pd.DataFrame:
    """An empty plate map: one row per distinct scene in natural order, :data:`TEMPLATE_COLUMNS` blank.

    ``plate`` fills ``Metadata_Plate`` for every scene, which a features run needs
    before it can attach the file as ``feat_plate_metadata_csv``.
    """
    scenes = sorted({str(s).strip() for s in scene_ids if not _is_blank(s)}, key=metadata_sort_key)
    frame = pd.DataFrame({"scene_id": pd.array(scenes, dtype="string")})
    for col in TEMPLATE_COLUMNS:
        frame[col] = pd.array([None] * len(scenes), dtype="string")
    if not _is_blank(plate):
        frame["Metadata_Plate"] = pd.array([str(plate).strip()] * len(scenes), dtype="string")
    return frame


def dilution_series(top: float | str, factor: float, steps: int, unit: str = CONCENTRATION_UNIT) -> list[str]:
    """Concentrations of a serial dilution as µM text, highest first: ``top``, ``top/factor``, ...

    ``top`` is in ``unit`` unless it carries its own (``'10 uM'``); a 3-fold series has
    ``factor`` 3.
    """
    match = _CONCENTRATION_RE.match(str(top).strip())
    top_um = concentration_to_um(top, None if match and match.group(2) else unit)
    if top_um is None or top_um <= 0:
        raise ValueError(f"A dilution series needs a top concentration above zero, got {top!r}.")
    if not math.isfinite(factor) or factor <= 1:
        raise ValueError(f"The dilution factor must be above 1 (a 3-fold series has factor 3), got {factor!r}.")
    if int(steps) != steps or steps < 1:
        raise ValueError(f"A dilution series needs a whole number of steps, at least 1; got {steps!r}.")
    return [_format_um(top_um / factor**i) for i in range(int(steps))]


def _row_number(letters: str) -> int:
    """Plate row in plate order: A=1 .. Z=26, then AA=27 .. AF=32 (1536-well)."""
    number = 0
    for ch in letters:
        number = number * 26 + ord(ch) - ord("A") + 1
    return number


def _steps_along_wells(frame: pd.DataFrame, rows: list[int], steps: int, direction: str) -> dict[int, int]:
    """Step of each selected row when the series runs along plate rows or down plate columns."""
    plates = ["" if _is_blank(p) else str(p) for p in frame["Metadata_Plate"]]
    parts: dict[int, tuple[str, int]] = {}
    for i in rows:
        match = _WELL_PARTS_RE.match(str(frame["Metadata_Well"].iat[i]))
        if match:
            parts[i] = (match.group(1), int(match.group(2)))
    no_well = [str(frame["scene_id"].iat[i]) for i in rows if i not in parts]
    if no_well:
        raise ValueError(
            f"Scene(s) {_examples(no_well, 3)} have no well such as A01, so a series along plate {direction}s "
            "cannot place them; fill Metadata_Well first, or fill along scenes (direction='scene')."
        )
    # One line per plate row (or column); each well's position along it.
    lines: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    for i, (letters, column) in parts.items():
        well = str(frame["Metadata_Well"].iat[i])
        if direction == "row":
            lines[(plates[i], f"row {letters}")][well] = column
        else:
            lines[(plates[i], f"column {column}")][well] = _row_number(letters)
    step_of_well: dict[tuple[str, str], int] = {}
    wrong: list[str] = []
    for (plate, line), positions in lines.items():
        ordered = sorted(positions, key=positions.__getitem__)
        if len(ordered) != steps:
            wrong.append(f"{line}{f' of plate {plate}' if plate else ''} has {len(ordered)}")
        step_of_well.update({(plate, well): step for step, well in enumerate(ordered)})
    if wrong:
        raise ValueError(
            f"A {steps}-step series needs {steps} selected wells in each plate {direction}, but "
            f"{_examples(wrong, 3)}; select {steps} wells per {direction} or change the number of steps."
        )
    return {i: step_of_well[(plates[i], str(frame["Metadata_Well"].iat[i]))] for i in rows}


def fill_dilution_series(
    plate_map: pd.DataFrame,
    *,
    top: float | str,
    factor: float,
    steps: int,
    unit: str = CONCENTRATION_UNIT,
    direction: Literal["row", "column", "scene"] = "row",
    scenes: Iterable[object] | None = None,
    compound: str | None = None,
) -> pd.DataFrame:
    """Return a copy of ``plate_map`` with a serial dilution filled into the selected scenes.

    ``scenes`` selects the rows to fill (default: all). ``direction`` lays the series
    out, highest concentration first:

    * ``"row"``: along each plate row by column number; each plate row must hold
      exactly ``steps`` selected wells. Sites of one well get the same dose.
    * ``"column"``: down each plate column by row letter, likewise.
    * ``"scene"``: for scenes without wells, each consecutive run of ``steps`` scenes
      in natural order is one series; the count must be a multiple of ``steps``.

    Concentrations are written as µM (see :func:`dilution_series`) with unit ``uM``;
    ``compound`` also fills ``Metadata_Compound``. The copy has its columns named and
    its values as text as :func:`validate_plate_map` gives them. Raises ``ValueError``
    naming the scenes, rows or columns that do not fit the layout.
    """
    if direction not in ("row", "column", "scene"):
        raise ValueError(f"direction must be 'row', 'column' or 'scene', got {direction!r}.")
    series = dilution_series(top, factor, steps, unit)
    frame, error = _canonical_columns(plate_map.reset_index(drop=True))
    if frame is None:
        raise ValueError(f"Cannot fill a dilution series: {error}")
    if scenes is None:
        rows = list(range(len(frame)))
    else:
        wanted = {str(s).strip() for s in scenes if not _is_blank(s)}
        absent = sorted(wanted - set(frame["scene_id"].dropna()), key=metadata_sort_key)
        if absent:
            raise ValueError(f"Scene(s) {_examples(absent, 3)} are not in the plate map; add their rows first.")
        rows = [i for i, s in enumerate(frame["scene_id"]) if s in wanted]
    if direction == "scene":
        ordered = sorted(rows, key=lambda i: metadata_sort_key(frame["scene_id"].iat[i]))
        if len(ordered) % len(series):
            raise ValueError(
                f"{len(ordered)} scenes do not split into {len(series)}-step series; select a multiple of "
                f"{len(series)} scenes or change the number of steps."
            )
        step_of = {row: n % len(series) for n, row in enumerate(ordered)}
    else:
        step_of = _steps_along_wells(frame, rows, len(series), direction)
    filled = [CONCENTRATION_COLUMN, CONCENTRATION_UNIT_COLUMN] + (["Metadata_Compound"] if compound else [])
    for col in filled:
        if col not in frame.columns:
            frame[col] = pd.array([None] * len(frame), dtype="string")
    targets = list(step_of)
    frame.loc[targets, CONCENTRATION_COLUMN] = [series[step_of[row]] for row in targets]
    frame.loc[targets, CONCENTRATION_UNIT_COLUMN] = CONCENTRATION_UNIT
    if compound:
        frame.loc[targets, "Metadata_Compound"] = str(compound).strip()
    return frame
