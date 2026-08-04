#!/usr/bin/env python3
"""Query FMS by plate barcode and emit BFS filelist CSVs (one per position).

Standalone authoring/automation tool for the ``/process-datasets`` skill. It is
**not** part of the ``bfs2`` package and must never be imported by it: depending
on the internal ``aicsfiles`` client would make BFS itself un-installable for
external users (the public AllenCell mirror), so the ``aicsfiles`` import is
deferred into :func:`get_fms` and guarded there. The pure parsing / rendering /
CSV helpers below import nothing internal and are unit-tested without
``aicsfiles`` present.

What it produces
----------------
For a barcode it queries FMS (``fms.find({"Plate Barcode": barcode})``), which
returns **one single-scene ND2 per imaging position** (``Number of Scenes == 1``),
and writes a full BFS filelist -- the exact ``CSV_COLUMN_ORDER`` schema
``bfs batch`` consumes -- with one row per position:

* ``path``        the position file, rendered for the chosen run target (variant)
* ``br_path``     the issue's black reference, rendered for the same variant
* ``scene_index`` ``0`` -- these are single-scene files; ``bfs batch`` uses
  ``scene_index`` as a *physical* read index, so anything other than 0 would
  silently extract nothing.
* ``selected`` / ``valid``  ``True``
* ``scenes``      the position number parsed from the filename (a label; ignored
  by ``bfs batch``, used by the GUI / ``bfs run``)
* ``crop_*``      left blank -- with ``crop_enabled=True`` in the params CSV,
  ``bfs batch`` auto-computes the 3D bounding box at runtime.

Three run-target *variants* (written to separate folders so a headless run can be
repointed per platform):

* ``windows`` -- ``\\\\allen\\...`` UNC paths for a Windows local ``bfs batch``
* ``linux``   -- ``/allen/...`` paths for a Linux local ``bfs batch``
* ``beaker``  -- ``s3://production.files.allencell.org/...`` paths (Beaker only
  sees the S3 cloud copies); the black reference is resolved to S3 via its FMS id.

Runtime prerequisites for a live query (not needed for parsing/rendering tests):
  * ``aicsfiles`` installed, e.g. ``pip install -e /path/to/aicsfiles-python``
  * Allen internal network reachable + a prior LabKey login (http://aics/labkey)

Example::

    python -m bfs2.tools.fms_barcode_filelist \
        --issue-title '3500008771' --issue-body "$(...)" \
        --output-dir filelists/3500008771 --variants windows,linux,beaker
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# Channel-role classification is the canonical registration-alignment vocabulary; it lives in
# bfs2 (single source of truth) and is re-imported here so this tool and the pipeline never diverge.
from bfs2.preprocessing.channel_alignment import CHANNEL_ROLE_SETS, classify_channel

# ---------------------------------------------------------------------------
# Filelist schema -- must stay in sync with
# bfs2/io/filelist_generator.py:CSV_COLUMN_ORDER (asserted by a unit test).
# ---------------------------------------------------------------------------

CSV_COLUMN_ORDER: list[str] = [
    "path",
    "br_path",
    "scene_index",
    "valid",
    "selected",
    "scenes",
    "tp_start",
    "tp_end",
    "channels",
    "crop_z_min",
    "crop_z_max",
    "crop_y_min",
    "crop_y_max",
    "crop_x_min",
    "crop_x_max",
    "tiff_layout_json",
    "bead_path",
]

VARIANTS: tuple[str, ...] = ("windows", "linux", "beaker")

# S3 bucket that fronts the FMS storage keys in FMSFile.path.
_S3_SCHEME = "s3://"


# ---------------------------------------------------------------------------
# Data contracts
# ---------------------------------------------------------------------------


@dataclass
class IssueDataset:
    """Everything the skill needs from one dataset issue.

    ``barcode`` is the plate barcode (the issue title). ``br_vast_path_raw`` is
    the black-reference path exactly as the issue body wrote it (any of the
    ``\\\\allen`` / ``\\allen`` / ``//allen`` leading forms); rendering to a
    variant happens later. ``br_fms_id`` is the black reference's FMS file id,
    used to resolve its S3 path for the beaker variant.
    """

    barcode: str
    br_vast_path_raw: str
    br_fms_id: str | None = None
    beads_vast_path_raw: str | None = None
    beads_fms_id: str | None = None


@dataclass
class PositionFile:
    """One FMS file (a single-scene position) returned for a barcode query."""

    name: str
    local_path: str  # /allen/... VAST mount (FMSFile.local_path)
    fms_path: str  # production.files.allencell.org/... storage key (FMSFile.path)
    cloud_path: str = ""  # https://s3... URL (FMSFile.cloud_path), for remote metadata reads
    well_label: str | None = None
    position: str | None = None  # parsed from the filename's trailing number


@dataclass
class GenerationResult:
    barcode: str
    n_positions: int
    written: dict[str, Path] = field(default_factory=dict)  # variant -> csv path


PathStyle = str  # "unc" | "posix" | "preserve"


# ---------------------------------------------------------------------------
# Pure parsing / normalization (no aicsfiles, fully unit-tested)
# ---------------------------------------------------------------------------

_FMS_ID_RE = re.compile(r"FMS\s*file\s*ID\s*:\s*([0-9a-fA-F]{32})", re.IGNORECASE)
_VAST_PATH_RE = re.compile(r"VAST\s*file\s*path\s*:\s*(\S.*?)\s*$", re.IGNORECASE | re.MULTILINE)
_BARCODE_RE = re.compile(r"\d{6,}")
# Position = the trailing number of the filename stem (after the last - or _).
_POSITION_RE = re.compile(r"[-_](\d+)\.[A-Za-z0-9]+$")


def extract_barcode(title: str) -> str:
    """Return the plate barcode from an issue title (the longest >=6-digit run)."""
    matches = _BARCODE_RE.findall(title or "")
    if not matches:
        raise ValueError(
            f"No barcode (>=6-digit run) found in issue title {title!r}. "
            "The issue title must be the plate barcode, e.g. '3500008771'."
        )
    return max(matches, key=len)


def parse_position_from_name(name: str) -> str | None:
    """Extract the position label = the filename's trailing number.

    ``3500008771_20260603_E9-124.nd2`` -> ``"124"``;
    ``178_3500008811_20260623_D4_178.nd2`` -> ``"178"``;
    ``094_3500008847_20260630_D7_96.nd2`` -> ``"96"`` (trailing token; note some
    barcodes prefix a separate sequence number that differs from the trailing one).
    Returns ``None`` when no trailing number is present.
    """
    m = _POSITION_RE.search(name or "")
    return m.group(1) if m else None


def scene_sort_key(pos: PositionFile) -> tuple[int, int, str]:
    """Sort key ordering positions by scene (position number) smallest -> largest.

    Numeric positions sort first, ascending by value; non-numeric labels sort next
    (alphabetically); positions with no parsed number sort last. Keeps the filelist
    row order deterministic and scene-ordered (so ``--select-first N`` picks the N
    lowest scenes, and ``bfs batch`` processes positions in order).
    """
    p = "" if pos.position is None else str(pos.position).strip()
    if p and p.lstrip("-").isdigit():
        return (0, int(p), "")
    if p:
        return (1, 0, p)
    return (2, 0, "")


def normalize_vast_path(raw: str, style: PathStyle = "unc") -> str:
    r"""Normalize a VAST/UNC path's leading form and separators.

    Handles ``\\allen`` (proper UNC), a single ``\allen`` (malformed), and
    ``//allen`` / ``/allen`` (forward-slash mount), plus mixed separators.

    ``style``:
      * ``"unc"``     -> ``\\allen\programs\...`` (Windows share form)
      * ``"posix"``   -> ``/allen/programs/...`` (single leading slash, matches
        ``FMSFile.local_path``)
      * ``"preserve"``-> keep the given separators; only repair a malformed single
        leading backslash to a double one.
    """
    if raw is None:
        raise ValueError("Cannot normalize a None path.")
    s = raw.strip()
    if not s:
        raise ValueError("Cannot normalize an empty path.")

    m = re.match(r"^([\\/]*)(.*)$", s)
    assert m is not None
    remainder = m.group(2)

    if style == "preserve":
        lead = m.group(1)
        if lead == "\\":
            lead = "\\\\"
        return lead + remainder
    if style == "posix":
        return "/" + remainder.replace("\\", "/")
    # unc
    return "\\\\" + remainder.replace("/", "\\")


def looks_like_vast_path(path: str) -> bool:
    r"""True for an ``\\allen`` / ``\allen`` / ``//allen`` / ``/allen`` share path."""
    return bool(re.match(r"^[\\/]{1,2}allen[\\/]", (path or "").strip(), re.IGNORECASE))


# Section headers in the issue body. The FMS-id / VAST-path regexes are section-agnostic
# (grab the first match), so when a body has BOTH a "Black reference" and a "Beads image"
# block we scope each parser to its own section to avoid cross-contamination.
_SECTION_RE = re.compile(r"^\s*(black\s*reference|beads?\s*image)\b", re.IGNORECASE | re.MULTILINE)


def _section_text(body: str, header_re: re.Pattern[str]) -> str | None:
    """The text of the section whose heading matches ``header_re``, up to the next known
    section heading (or end). Returns None if the heading is absent."""
    m = header_re.search(body or "")
    if not m:
        return None
    rest = (body or "")[m.end() :]
    nxt = _SECTION_RE.search(rest)
    return rest[: nxt.start()] if nxt else rest


_BLACKREF_HDR = re.compile(r"^\s*black\s*reference\b", re.IGNORECASE | re.MULTILINE)
_BEADS_HDR = re.compile(r"^\s*beads?\s*image\b", re.IGNORECASE | re.MULTILINE)


def _extract_fms_and_path(text: str) -> tuple[str | None, str | None]:
    """``(raw_vast_path, fms_id)`` from a chunk of text (either may be None)."""
    pm = _VAST_PATH_RE.search(text or "")
    im = _FMS_ID_RE.search(text or "")
    return (pm.group(1).strip() if pm else None, im.group(1).strip() if im else None)


def extract_black_reference(body: str) -> tuple[str, str | None]:
    """Extract ``(raw_vast_path, fms_id)`` for the black reference.

    Scoped to the ``Black reference`` section when present (so a ``Beads image`` block in
    the same body isn't mistaken for it); falls back to the whole body for older issues
    without the heading. Raises ``ValueError`` when no ``VAST file path:`` is found.
    """
    scope = _section_text(body, _BLACKREF_HDR)
    raw_path, fms_id = _extract_fms_and_path(scope if scope is not None else body)
    if not raw_path:
        raise ValueError(
            "No 'VAST file path:' line found for the black reference. The black-reference "
            "path is required to fill the filelist's br_path column."
        )
    return raw_path, fms_id


def extract_beads(body: str) -> tuple[str | None, str | None]:
    """``(raw_vast_path, fms_id)`` for the beads calibration image, scoped to the
    ``Beads image`` section. Returns ``(None, None)`` when the issue has no beads block."""
    scope = _section_text(body, _BEADS_HDR)
    if scope is None:
        return None, None
    return _extract_fms_and_path(scope)


def parse_issue(title: str, body: str) -> IssueDataset:
    """Parse an issue's title + body into an :class:`IssueDataset` (with optional beads)."""
    barcode = extract_barcode(title)
    raw_path, fms_id = extract_black_reference(body)
    beads_path, beads_id = extract_beads(body)
    return IssueDataset(
        barcode=barcode,
        br_vast_path_raw=raw_path,
        br_fms_id=fms_id,
        beads_vast_path_raw=beads_path,
        beads_fms_id=beads_id,
    )


# ---------------------------------------------------------------------------
# Channel selection (exclude empty channels by name)
# ---------------------------------------------------------------------------


def select_channel_indices(channel_names: list[str], exclude_names: list[str]) -> str:
    """Return the ``channels`` column value = original indices to keep.

    Keeps every channel whose name is **not** in ``exclude_names`` (matched
    case-insensitively, whitespace-trimmed) and returns their **original** 0-based
    indices comma-joined -- e.g. ``["488","640","EM B525/50","TL"]`` excluding
    ``"EM B525/50"`` -> ``"0,1,3"``. Keeping original indices means the params
    CSV's ``*_channel_index`` values still point at the same channels (no shift).

    Returns ``"all"`` when nothing is excluded. Raises ``ValueError`` if the
    exclusion would drop every channel.
    """
    excl = {e.strip().lower() for e in exclude_names if e.strip()}
    if not excl:
        return "all"
    keep = [i for i, name in enumerate(channel_names) if (name or "").strip().lower() not in excl]
    if not keep:
        raise ValueError(
            f"Excluding {sorted(excl)} would drop every channel of {channel_names}. Nothing left to process."
        )
    if len(keep) == len(channel_names):
        return "all"
    return ",".join(str(i) for i in keep)


def list_channels(pos: PositionFile) -> list[str]:
    """Read the channel names of a position by opening the file (local or S3).

    Uses BFS's ``extract_metadata`` (which routes ND2 -- local or remote -- through
    ``RemoteND2Reader``). Tries the local VAST path first, then the S3/cloud URL, so
    it works both on a workstation (``/allen`` mounted) and off it (S3 reachable).
    Import is deferred so the pure helpers above don't require bioio installed.
    """
    try:
        from bfs2.io.metadata_extractor import extract_metadata  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Channel enumeration needs bfs2/bioio installed to open the file. Underlying error: {exc}"
        ) from exc

    candidates = [p for p in (pos.local_path, pos.cloud_path) if p]
    last_err: Exception | None = None
    for path in candidates:
        try:
            meta = extract_metadata(path)
            return list(meta.channel_names) if meta.channel_names else [f"Channel_{i}" for i in range(meta.n_channels)]
        except Exception as exc:  # noqa: BLE001 - try the next candidate path
            last_err = exc
    raise RuntimeError(f"Could not read channels from {candidates}. Underlying error: {last_err}")


# ---------------------------------------------------------------------------
# Per-barcode params CSV (remap channel-index params to the barcode's layout)
# ---------------------------------------------------------------------------


def default_empty_channel_names() -> str:
    """Comma list of channel names classified as empty (the default exclusion set)."""
    return ",".join(sorted(CHANNEL_ROLE_SETS["empty"]))


def build_channel_index_remap(
    base_names: list[str], target_names: list[str], role_sets: dict[str, set[str]] = CHANNEL_ROLE_SETS
) -> dict[int, int]:
    """Map each base channel index to the target index playing the same role.

    Raises ``ValueError`` if a role present in ``base_names`` is missing from
    ``target_names`` (e.g. the base has a brightfield channel but the target plate
    doesn't) -- that barcode needs a hand-built config, not an auto-remap.
    """
    target_by_role: dict[str, int] = {}
    for i, name in enumerate(target_names):
        target_by_role.setdefault(classify_channel(name, role_sets), i)
    remap: dict[int, int] = {}
    for i, name in enumerate(base_names):
        role = classify_channel(name, role_sets)
        if role not in target_by_role:
            raise ValueError(
                f"Base channel {i} ({name!r}, role {role!r}) has no counterpart in the target layout "
                f"{target_names}. This barcode needs a manually built params CSV."
            )
        remap[i] = target_by_role[role]
    return remap


def _is_single_channel_index_key(key: str) -> bool:
    # ``*_channel_index`` and ``*_channel_index_secondary`` (real params, e.g. the
    # dual-nuclei ``nuclei_channel_index_secondary``) are channel indices and must be
    # remapped by the plate's layout. ``crop_roi_channel`` / ``preview_channel`` are
    # single channel indices too. ``*_channel_index_axis`` is a dim axis, not a channel.
    return (
        key.endswith("_channel_index")
        or key.endswith("_channel_index_secondary")
        or key in ("crop_roi_channel", "preview_channel")
    ) and not key.endswith("_axis")


def _is_channel_list_key(key: str) -> bool:
    # ``*_channels`` and ``*_channel_indices`` (e.g. ``feat_selected_channel_indices``,
    # ``post_selected_channel_indices``) are comma index lists that must track the layout.
    return key.endswith("_channels") or key.endswith("_channel_indices") or key == "channels_to_process"


def _remap_index_value(value: str, remap: dict[int, int]) -> str:
    """Remap a single index; pass through blanks, ``all``, and negatives (disabled)."""
    v = value.strip()
    if v == "" or v.lower() == "all":
        return value
    try:
        idx = int(v)
    except ValueError:
        return value
    if idx < 0:  # e.g. -1 = disabled
        return value
    return str(remap.get(idx, idx))


def _remap_list_value(value: str, remap: dict[int, int]) -> str:
    """Remap a comma index list; pass through blanks and ``all``/``none``."""
    v = value.strip().strip("[]")
    if v == "" or v.lower() in ("all", "none"):
        return value
    out: list[str] = []
    for tok in v.split(","):
        t = tok.strip()
        if not t:
            continue
        try:
            out.append(str(remap[int(t)]))
        except (ValueError, KeyError):
            out.append(t)
    return ",".join(sorted(out, key=lambda s: (not s.lstrip("-").isdigit(), int(s) if s.lstrip("-").isdigit() else s)))


# channels_to_process policies: which roles get processed downstream (seg/features).
# 'fl+bf' = every non-empty channel; 'fl' = fluorescent only (nuclei+cyto), so a
# label-free run segments/measures only the fluorescence while the brightfield stays
# available via Raw_Crop + bf_channel_index as the label-free input.
CHANNELS_SCOPE_ROLES: dict[str, tuple[str, ...]] = {
    "fl+bf": ("nuclei", "cyto", "brightfield"),
    "fl": ("nuclei", "cyto"),
}


def channels_to_process_by_role(
    target_names: list[str], channels_scope: str = "fl+bf", role_sets: dict[str, set[str]] = CHANNEL_ROLE_SETS
) -> str:
    """The ``channels_to_process`` value for a plate: target indices whose role is in the scope."""
    roles = CHANNELS_SCOPE_ROLES.get(channels_scope, CHANNELS_SCOPE_ROLES["fl+bf"])
    keep = [i for i, name in enumerate(target_names) if classify_channel(name, role_sets) in roles]
    return ",".join(str(i) for i in keep)


# Per-step preprocessing corrections that apply to the FLUORESCENT channels only
# (never the brightfield/empty), so they are always set from the target layout's FL set.
_FL_CORRECTION_CHANNEL_KEYS = ("blackref_channels", "zatt_channels", "denoise_channels")


def channel_name_map_json(target_names: list[str]) -> str:
    """The ``channel_name_map`` blob for this plate: ``{"C0": name0, "C1": name1, ...}``.

    bfs uses this map for black-reference channel matching, so it must track the
    target layout — a stale map (from a differently-named base plate) mis-matches BR.
    """
    return json.dumps({f"C{i}": name for i, name in enumerate(target_names)})


def assign_channel_params_from_target(
    rows: list[list[str]],
    target_names: list[str],
    role_sets: dict[str, set[str]] = CHANNEL_ROLE_SETS,
    channels_scope: str = "fl+bf",
) -> list[list[str]]:
    """Set channel params directly from the target plate's layout, by role.

    Used when the base params CSV has no usable channel layout to remap *from*
    (e.g. the stock template with blank ``ch*_name``): the plate's own channel
    names determine ``nuclei/cyto/bf_channel_index``, ``channels_to_process``
    (``channels_scope`` roles, ``fl+bf`` default), ``crop_roi_channel``, ``ch*_name``
    and ``channel_count``. The per-step preprocessing channel lists
    (``blackref_channels`` / ``zatt_channels`` / ``denoise_channels``) are set to the
    **fluorescent** channels only — those corrections apply to FL, not brightfield.
    Every other row is returned unchanged (the base's defaults, ready for GUI tuning).
    """
    role_idx: dict[str, int] = {}
    for i, name in enumerate(target_names):
        role_idx.setdefault(classify_channel(name, role_sets), i)
    non_empty = [i for i, name in enumerate(target_names) if classify_channel(name, role_sets) != "empty"]
    nuclei, cyto, bf = role_idx.get("nuclei"), role_idx.get("cyto"), role_idx.get("brightfield")
    roi = nuclei if nuclei is not None else (non_empty[0] if non_empty else 0)
    fl = channels_to_process_by_role(target_names, "fl", role_sets)  # black ref / z-att / denoise = FL only
    assigned: dict[str, str] = {
        "channel_count": str(len(target_names)),
        "channels_to_process": channels_to_process_by_role(target_names, channels_scope, role_sets),
        "nuclei_channel_index": "" if nuclei is None else str(nuclei),
        "cyto_channel_index": "" if cyto is None else str(cyto),
        "bf_channel_index": "" if bf is None else str(bf),
        "crop_roi_channel": str(roi),
        "blackref_channels": fl,
        "zatt_channels": fl,
        "denoise_channels": fl,
    }

    out_rows: list[list[str]] = []
    for r in rows:
        if len(r) < 2:
            out_rows.append(r)
            continue
        key = r[0].strip()
        new = list(r)
        m = re.fullmatch(r"ch(\d+)_name", key)
        if m:
            i = int(m.group(1))
            new[1] = target_names[i] if i < len(target_names) else ""
        elif key == "channel_name_map":
            new[1] = channel_name_map_json(target_names)
        elif key in assigned:
            new[1] = assigned[key]
        out_rows.append(new)
    return out_rows


def _base_channel_layout(rows: list[list[str]]) -> list[str]:
    """The base CSV's own channel names from its ``ch{i}_name`` rows (ordered by index)."""
    base_by_index: dict[int, str] = {}
    for r in rows:
        if len(r) >= 2 and re.fullmatch(r"ch(\d+)_name", r[0].strip()):
            base_by_index[int(re.findall(r"ch(\d+)_name", r[0].strip())[0])] = r[1].strip()
    return [base_by_index[i] for i in sorted(base_by_index)]


def remap_params_rows(
    rows: list[list[str]],
    target_names: list[str],
    role_sets: dict[str, set[str]] = CHANNEL_ROLE_SETS,
    channels_scope: str = "fl+bf",
) -> list[list[str]]:
    """Return a copy of parsed params rows (``[Parameter, Value, Stage, Description]``)
    with channel-index params matched to ``target_names`` and ``ch*_name`` / ``channel_count`` refreshed.

    If the base config carries a real channel layout (its ``ch{i}_name`` rows name
    recognizable roles), each channel-index param is **remapped** from the base's
    layout to the target's, name-preserving. If the base has **no usable layout**
    (e.g. the stock template with blank ``ch*_name``), the channel params are
    **assigned** straight from the target plate's own layout by role. ``channels_scope``
    (``fl+bf`` default, or ``fl``) picks which roles are kept in ``channels_to_process``.
    Non-channel rows are returned byte-identical either way.
    """
    base_names = _base_channel_layout(rows)
    known = ("nuclei", "cyto", "brightfield")
    if not any(classify_channel(n, role_sets) in known for n in base_names):
        # Nothing to remap FROM — derive the channel params from the target layout.
        return assign_channel_params_from_target(rows, target_names, role_sets, channels_scope)
    remap = build_channel_index_remap(base_names, target_names, role_sets)

    out_rows: list[list[str]] = []
    for r in rows:
        if len(r) < 2:
            out_rows.append(r)
            continue
        key, val = r[0].strip(), r[1]
        new = list(r)
        m = re.fullmatch(r"ch(\d+)_name", key)
        if m:
            i = int(m.group(1))
            new[1] = target_names[i] if i < len(target_names) else ""
        elif key == "channel_count":
            new[1] = str(len(target_names))
        elif key == "channel_name_map":
            new[1] = channel_name_map_json(target_names)
        elif key in _FL_CORRECTION_CHANNEL_KEYS:
            # Black ref / z-att / denoise correct the FLUORESCENT channels of THIS plate,
            # regardless of what the base CSV listed (a same-layout base would otherwise
            # keep a mis-set value like Dummy+TL under an identity remap).
            new[1] = channels_to_process_by_role(target_names, "fl", role_sets)
        elif key == "channels_to_process" and channels_scope != "fl+bf":
            # Restrict downstream processing to the scoped roles (e.g. FL-only for label-free).
            new[1] = channels_to_process_by_role(target_names, channels_scope, role_sets)
        elif _is_single_channel_index_key(key):
            new[1] = _remap_index_value(val, remap)
        elif _is_channel_list_key(key):
            new[1] = _remap_list_value(val, remap)
        out_rows.append(new)
    return out_rows


def write_channel_map_csv(
    channel_names: list[str], out_path: str | Path, role_sets: dict[str, set[str]] = CHANNEL_ROLE_SETS
) -> Path:
    """Write a per-barcode ``index,name,role`` CSV so the channel name resolution can be
    double-checked against the raw files. ``role`` is the classified role (nuclei/cyto/
    brightfield/empty, or ``other:<name>``)."""
    import csv

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "name", "role"])
        for i, name in enumerate(channel_names):
            w.writerow([i, name, classify_channel(name, role_sets)])
    return out


def write_barcode_params_csv(
    base_csv: str | Path, target_names: list[str], out_path: str | Path, channels_scope: str = "fl+bf"
) -> Path:
    """Read a base params CSV, remap its channel params to ``target_names``, write it.

    Preserves row order / descriptions; only channel-index and ``ch*_name`` /
    ``channel_count`` values change. ``channels_scope`` (``fl+bf`` or ``fl``) picks
    which roles stay in ``channels_to_process``. Raises ``ValueError`` if a role can't be mapped.
    """
    import csv

    with open(base_csv, newline="") as fh:
        rows = list(csv.reader(fh))
    remapped = remap_params_rows(rows, target_names, channels_scope=channels_scope)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        csv.writer(fh, quoting=csv.QUOTE_MINIMAL).writerows(remapped)
    return out


# ---------------------------------------------------------------------------
# Path rendering per run-target variant
# ---------------------------------------------------------------------------


def _to_s3(fms_path: str) -> str:
    """Turn an FMS storage key (bucket/key) into an ``s3://bucket/key`` URI."""
    return _S3_SCHEME + fms_path.lstrip("/")


def render_position_path(pos: PositionFile, variant: str) -> str:
    """Render a position's path for a run target.

    ``windows`` -> ``\\\\allen\\...`` ; ``linux`` -> ``/allen/...`` ;
    ``beaker`` -> ``s3://.../<name>.nd2``.

    When FMS reports **no** VAST ``local_path`` (``FMSFile.local_path is None`` — the
    file lives only in S3, its content-store leaf never materialized on ``/allen``),
    a windows/linux path can't resolve. Rather than emit the bare storage key (which
    resolves nowhere), fall back to the streamable ``https`` URL — ``bfs batch`` reads
    it via ``RemoteND2Reader``. Use :func:`position_has_local_path` to warn about these
    rows at generation time.
    """
    if variant == "beaker":
        return _to_s3(pos.fms_path)
    style = "unc" if variant == "windows" else "posix"
    if pos.local_path and looks_like_vast_path(pos.local_path):
        return normalize_vast_path(pos.local_path, style)
    # S3-only file: no resolvable local path -> stream from the cloud URL.
    return pos.cloud_path or _to_s3(pos.fms_path)


def position_has_local_path(pos: PositionFile) -> bool:
    """True when the position has a VAST ``local_path`` (so windows/linux resolve locally).

    False for S3-only files (``FMSFile.local_path is None``); the caller warns that
    those rows fall back to a streamed https/s3 path in the windows/linux variants.
    """
    return bool(pos.local_path and looks_like_vast_path(pos.local_path))


def render_br_path(issue: IssueDataset, variant: str, br_s3: str | None) -> str:
    """Render the black-reference path for a run target.

    For ``beaker`` this needs the S3 path (``br_s3``, resolved from the FMS id);
    if it could not be resolved, returns ``""`` (the caller warns).
    """
    if variant == "beaker":
        return br_s3 or ""
    style = "unc" if variant == "windows" else "posix"
    return normalize_vast_path(issue.br_vast_path_raw, style)


def render_bead_path(issue: IssueDataset, variant: str, beads_s3: str | None) -> str:
    """Render the bead calibration stack path for a run target.

    For ``beaker`` this needs the S3 path (``beads_s3``, resolved from the FMS id);
    if the dataset has no beads block (or S3 could not be resolved), returns ``""``.
    Mirrors :func:`render_br_path` but the beads block is optional, so an absent
    ``beads_vast_path_raw`` yields ``""`` for the windows/linux variants too.
    """
    raw = issue.beads_vast_path_raw or ""
    if variant == "beaker":
        return beads_s3 or ""
    if not raw:
        return ""
    style = "unc" if variant == "windows" else "posix"
    return normalize_vast_path(raw, style)


def write_beads_source_json(dataset: IssueDataset, out_path: str | Path, beads_s3: str | None = None) -> Path | None:
    """Write ``<barcode>.beads_source.json`` (fms id + windows/linux/s3 paths) so the
    channel-alignment tool can load this barcode's bead calibration image. Returns None
    if the issue had no beads block."""
    if not (dataset.beads_vast_path_raw or dataset.beads_fms_id):
        return None
    raw = dataset.beads_vast_path_raw or ""
    data = {
        "fms_id": dataset.beads_fms_id,
        "vast_path_raw": raw,
        "windows": normalize_vast_path(raw, "unc") if raw else "",
        "linux": normalize_vast_path(raw, "posix") if raw else "",
        "s3": beads_s3 or "",
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2))
    return out


# ---------------------------------------------------------------------------
# Filelist CSV (full CSV_COLUMN_ORDER schema)
# ---------------------------------------------------------------------------


def build_filelist_dataframe(
    positions: list[PositionFile],
    *,
    variant: str,
    br_path: str,
    bead_path: str = "",
    channels: str = "all",
    tp_start: int = 1,
    tp_end: int = 1,
    n_selected: int | None = None,
) -> pd.DataFrame:
    """Build a full-schema filelist DataFrame, one row per position.

    ``scene_index`` is 0 (single-scene files); ``crop_*`` are blank so
    ``bfs batch`` auto-computes them when ``crop_enabled`` is set. ``channels`` is
    the ``channels_to_process`` value written to every row. ``tp_start``/``tp_end``
    are the 1-based timepoint range (these plates are single-timepoint, so both
    default to 1). ``n_selected`` marks only the first N rows ``selected=True``
    (``None`` = all selected) -- handy for a small end-to-end test run.
    """
    if not positions:
        raise ValueError("Refusing to build an empty filelist (no positions for this barcode).")

    # Order rows by scene (position number) smallest -> largest so the filelist is
    # deterministic and --select-first picks the lowest scenes.
    positions = sorted(positions, key=scene_sort_key)
    rows = []
    for i, pos in enumerate(positions):
        row = dict.fromkeys(CSV_COLUMN_ORDER, "")
        row["path"] = render_position_path(pos, variant)
        row["br_path"] = br_path
        row["bead_path"] = bead_path
        row["scene_index"] = 0  # single-scene files; physical read index
        row["valid"] = True
        row["selected"] = True if n_selected is None else (i < n_selected)
        row["scenes"] = pos.position or ""
        row["tp_start"] = tp_start
        row["tp_end"] = tp_end
        row["channels"] = channels
        rows.append(row)
    return pd.DataFrame(rows, columns=CSV_COLUMN_ORDER)


def write_filelist_csv(
    positions: list[PositionFile],
    *,
    variant: str,
    br_path: str,
    bead_path: str = "",
    out_path: str | Path,
    channels: str = "all",
    tp_start: int = 1,
    tp_end: int = 1,
    n_selected: int | None = None,
) -> Path:
    """Render + write one variant's filelist CSV. Returns the path written."""
    df = build_filelist_dataframe(
        positions,
        variant=variant,
        br_path=br_path,
        bead_path=bead_path,
        channels=channels,
        tp_start=tp_start,
        tp_end=tp_end,
        n_selected=n_selected,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


# ---------------------------------------------------------------------------
# FMS access (guarded aicsfiles import lives here)
# ---------------------------------------------------------------------------


_AICSFILES_HINT = (
    "The internal 'aicsfiles' client is required for FMS queries but could not be "
    "imported/initialized.\n"
    "  * Install it:  pip install -e /path/to/aicsfiles-python\n"
    "  * Connect to the Allen internal network and log in to LabKey (http://aics/labkey)\n"
    "Parsing an issue and rendering paths do not need aicsfiles; only the live query does."
)


def get_fms(env: str = "prod"):  # type: ignore[no-untyped-def]
    """Return a live ``FileManagementSystem`` for ``env`` (guarded import)."""
    try:
        from aicsfiles import FileManagementSystem  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"{_AICSFILES_HINT}\n\nUnderlying error: {exc}") from exc
    try:
        return FileManagementSystem.from_env(env=env)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Could not connect to FMS (env={env!r}). {_AICSFILES_HINT}\n\nUnderlying error: {exc}"
        ) from exc


def _first_annotation(fms_file: object, name: str) -> str | None:
    try:
        values = list(fms_file.get_annotation(name))  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        return None
    return str(values[0]) if values else None


def query_positions(
    barcode: str,
    fms: object,
    *,
    limit: int | None = None,
    file_types: list[str] | None = None,
) -> list[PositionFile]:
    """Query FMS for all files of a plate ``barcode`` and return them as positions.

    ``file_types`` restricts to given extensions (default None keeps all); matched
    case-insensitively against the file name so processed/derived files stored under
    the same barcode are not swept in. Raises ``ValueError`` if nothing matches.
    """
    try:
        results = list(fms.find(annotations={"Plate Barcode": barcode}, limit=limit))  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"FMS query for barcode {barcode!r} failed. {_AICSFILES_HINT}\n\nUnderlying error: {exc}"
        ) from exc

    exts = {e.lower().lstrip(".") for e in file_types} if file_types else None

    positions: list[PositionFile] = []
    for f in results:
        name = str(getattr(f, "name", "") or "")
        if exts is not None:
            ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
            if ext not in exts:
                continue
        local_path = getattr(f, "local_path", None) or ""
        fms_path = getattr(f, "path", None) or ""
        cloud_path = getattr(f, "cloud_path", None) or ""
        positions.append(
            PositionFile(
                name=name,
                local_path=str(local_path),
                fms_path=str(fms_path),
                cloud_path=str(cloud_path),
                well_label=_first_annotation(f, "Well Label"),
                position=parse_position_from_name(name),
            )
        )

    if not positions:
        suffix = f" matching file types {sorted(exts)}" if exts else ""
        raise ValueError(
            f"FMS returned no files for barcode {barcode!r}{suffix}. Check the barcode, "
            f"the env, and (if filtering) --file-type / --all."
        )
    return positions


def resolve_black_reference_s3(fms_id: str, fms: object) -> str | None:
    """Resolve a black reference's S3 URI from its FMS file id (for the beaker variant)."""
    if not fms_id:
        return None
    try:
        matches = list(fms.find(annotations={"file_id": fms_id}, limit=1))  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        return None
    if not matches:
        return None
    fms_path = getattr(matches[0], "path", None)
    return _to_s3(str(fms_path)) if fms_path else None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Query FMS by plate barcode and write BFS filelist CSVs (windows/linux/beaker variants).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_argument_group("input (either explicit, or a raw issue)")
    src.add_argument("--barcode", default="", help="Plate barcode (issue title).")
    src.add_argument("--br-path", default="", help="Black-reference VAST path from the issue body.")
    src.add_argument("--br-fms-id", default="", help="Black-reference FMS file id (for the beaker S3 path).")
    src.add_argument("--issue-title", default="", help="Raw issue title; parsed to a barcode.")
    src.add_argument("--issue-body", default="", help="Raw issue body; parsed for the black reference.")

    p.add_argument("--output-dir", default="", help="Base dir; writes <dir>/<variant>/<barcode>.csv.")
    p.add_argument(
        "--variants",
        default="windows,linux,beaker",
        help="Comma list of run targets to emit (any of windows,linux,beaker).",
    )
    p.add_argument("--env", default="prod", choices=["prod", "stg", "dev"], help="FMS environment.")
    p.add_argument("--limit", type=int, default=None, help="Max files to return from FMS.")
    p.add_argument(
        "--file-type",
        default="nd2,czi",
        help="Comma list of extensions to keep (default 'nd2,czi'); with --all keeps everything.",
    )
    p.add_argument("--all", action="store_true", help="Keep all file types (ignore --file-type).")
    p.add_argument("--tp-start", type=int, default=1, help="1-based start timepoint written to every row (default 1).")
    p.add_argument("--tp-end", type=int, default=1, help="1-based end timepoint written to every row (default 1).")
    p.add_argument(
        "--select-first",
        type=int,
        default=None,
        help="Mark only the first N rows selected=True (rest False); omit to select all. Handy for a small test run.",
    )
    ch = p.add_argument_group("channels (written to the channels_to_process column)")
    ch.add_argument(
        "--exclude-channel-names",
        default=default_empty_channel_names(),
        help="Comma list of channel NAMES to skip as empty (default = the 'empty' role set: "
        f"{default_empty_channel_names()}); the tool reads the first position's channel names and "
        "writes the kept original indices (e.g. '0,1,3').",
    )
    ch.add_argument(
        "--channels",
        default="",
        help="Explicit channels value ('all' or '0,1,3'); overrides --exclude-channel-names and skips the metadata read.",
    )
    ch.add_argument(
        "--base-params",
        default="",
        help="Tuned processing_parameters.csv to remap for THIS barcode's channel layout "
        "(nuclei=640/cyto=488/bf=TL by name); writes <output-dir>/<barcode>.processing_parameters.csv. "
        "This is what bfs batch actually reads (the filelist 'channels' column is ignored headlessly).",
    )
    ch.add_argument(
        "--channels-scope",
        default="fl+bf",
        choices=["fl+bf", "fl"],
        help="Which roles land in the params CSV's channels_to_process: 'fl+bf' (all non-empty) or "
        "'fl' (fluorescent only — label-free segments/measures only FL; brightfield stays in Raw_Crop).",
    )
    p.add_argument(
        "--dry-run-count",
        action="store_true",
        help="Query FMS and print the position count + sample paths without writing CSVs.",
    )
    p.add_argument(
        "--python",
        default="",
        help="Re-run under this external Python (Windows/pyenv with FMS + \\allen access) — for WSL2. "
        "Also read from $BFS_WIN_PYTHON.",
    )
    return p


def _resolve_dataset(args: argparse.Namespace) -> IssueDataset:
    if args.issue_title or args.issue_body:
        if not (args.issue_title and args.issue_body):
            raise SystemExit("--issue-title and --issue-body must be given together.")
        return parse_issue(args.issue_title, args.issue_body)
    if args.barcode and args.br_path:
        return IssueDataset(
            barcode=extract_barcode(args.barcode),
            br_vast_path_raw=args.br_path,
            br_fms_id=args.br_fms_id or None,
        )
    raise SystemExit("Provide either --issue-title/--issue-body or --barcode/--br-path.")


def _selected_variants(spec: str) -> list[str]:
    chosen = [v.strip().lower() for v in spec.split(",") if v.strip()]
    bad = [v for v in chosen if v not in VARIANTS]
    if bad:
        raise SystemExit(f"Unknown variant(s) {bad}; valid: {list(VARIANTS)}.")
    return chosen


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    from bfs2.tools._winpy import maybe_reexec

    maybe_reexec(__file__, args.python)  # hand off to the FMS-capable Python if configured
    dataset = _resolve_dataset(args)
    variants = _selected_variants(args.variants)

    fms = get_fms(args.env)
    file_types = None if args.all else [t for t in args.file_type.split(",") if t.strip()]
    positions = query_positions(dataset.barcode, fms, limit=args.limit, file_types=file_types)

    print(f"Barcode {dataset.barcode}: {len(positions)} position(s) from FMS ({args.env}).")
    for p in positions[:5]:
        print(f"  - {p.local_path or p.fms_path}  [{p.well_label or '?'} pos {p.position or '?'}]")
    if len(positions) > 5:
        print(f"  ... and {len(positions) - 5} more")

    # Warn about S3-only positions: FMS gives no VAST local_path, so the windows/linux
    # variants can't use a \\allen path and fall back to the streamed https URL.
    n_s3_only = sum(1 for p in positions if not position_has_local_path(p))
    if n_s3_only:
        print(
            f"  NOTE: {n_s3_only}/{len(positions)} position(s) have no VAST local_path (S3-only). "
            "The windows/linux file lists will point these rows at the https URL (streamed by "
            "bfs batch). Use the beaker/remote variant, or process on a box that has the file mirrored to /allen."
        )

    # Read the first position's channel names once (needed for both the filelist
    # channels column and the per-barcode params remap).
    channel_names: list[str] = []
    if not args.channels.strip() or args.base_params:
        try:
            channel_names = list_channels(positions[0])
            print(f"  channels of first position: [{', '.join(f'{i}:{n}' for i, n in enumerate(channel_names))}]")
        except RuntimeError as exc:
            print(f"  WARNING: could not read channels ({exc}).")

    # Resolve the filelist 'channels' column (GUI/bfs-run honor it; bfs batch does NOT --
    # for batch, channels_to_process in the params CSV below is authoritative).
    if args.channels.strip():
        channels = args.channels.strip()
        print(f"  channels (explicit): {channels}")
    else:
        exclude = [n for n in args.exclude_channel_names.split(",") if n.strip()]
        channels = select_channel_indices(channel_names, exclude) if (exclude and channel_names) else "all"
        if exclude:
            print(f"  excluding names {exclude} -> channels_to_process='{channels}'")

    if args.dry_run_count:
        return 0
    if not args.output_dir:
        raise SystemExit("--output-dir is required unless --dry-run-count is set.")

    # Resolve the black reference S3 path once, only if a beaker variant is requested.
    br_s3 = resolve_black_reference_s3(dataset.br_fms_id, fms) if "beaker" in variants and dataset.br_fms_id else None
    if "beaker" in variants and not br_s3:
        print(
            "  WARNING: could not resolve the black reference to an S3 path (missing/!found FMS id); beaker br_path will be blank."
        )

    # Resolve the bead calibration S3 path once, only if a beaker variant is requested.
    beads_s3 = (
        resolve_black_reference_s3(dataset.beads_fms_id, fms)
        if ("beaker" in variants and dataset.beads_fms_id)
        else None
    )

    base = Path(args.output_dir)
    if channel_names:
        cmap = write_channel_map_csv(channel_names, base / f"{dataset.barcode}.channel_map.csv")
        print(f"  [channels] wrote {cmap}  (index,name,role — verify against the raw files)")
    if dataset.beads_vast_path_raw or dataset.beads_fms_id:
        bj = write_beads_source_json(dataset, base / f"{dataset.barcode}.beads_source.json", beads_s3)
        if bj:
            print(f"  [beads] wrote {bj}  (channel-alignment calibration source)")
    for variant in variants:
        br_path = render_br_path(dataset, variant, br_s3)
        bead_path = render_bead_path(dataset, variant, beads_s3)
        out = write_filelist_csv(
            positions,
            variant=variant,
            br_path=br_path,
            bead_path=bead_path,
            out_path=base / variant / f"{dataset.barcode}.csv",
            channels=channels,
            tp_start=args.tp_start,
            tp_end=args.tp_end,
            n_selected=args.select_first,
        )
        print(f"  [{variant}] wrote {out}  (path e.g. {render_position_path(positions[0], variant)})")

    # Per-barcode params CSV: remap the tuned config's channel-index params to this
    # barcode's actual channel layout (what bfs batch reads).
    if args.base_params:
        if not channel_names:
            print("  WARNING: no channel names read; skipping per-barcode params CSV.")
        else:
            try:
                out = write_barcode_params_csv(
                    args.base_params,
                    channel_names,
                    base / f"{dataset.barcode}.processing_parameters.csv",
                    channels_scope=args.channels_scope,
                )
                print(f"  [params] wrote {out}  (channels set for {channel_names}, scope={args.channels_scope})")
            except ValueError as exc:
                print(f"  WARNING: could not remap params for this layout -> needs a manual config: {exc}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
