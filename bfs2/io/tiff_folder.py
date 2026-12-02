"""Folder-of-TIFs input support for the BFS2 pipeline.

This module turns an arbitrary folder of TIFFs into a first-class input on par
with ND2 / CZI / OME-Zarr files. It centralizes three concerns:

1. Filename parsing — apply a user-tunable regex with named groups (S/T/C/Z)
   to extract scene, timepoint, channel, and optional z-slice indices from
   each TIFF file name.
2. Voxel-size discovery — read OME-XML, ImageJ, or baseline TIFF tags so
   downstream stages get authoritative physical pixel sizes whenever the
   acquisition software wrote them, and let the user supply overrides when
   it didn't.
3. Layout normalization — return an :class:`~bfs2.io.metadata_extractor.ImageMetadata`
   that downstream code (filelist generator, preprocess, segmentation) can
   consume as if the folder were a multi-scene ND2.

The two common acquisition layouts are both supported:

* ``subdir_per_scene`` — one subdirectory per scene/well, each containing
  per-timepoint / per-channel TIFFs.
* ``flat_multi_scene`` — all scenes live in a single directory and are
  distinguished by an ``S``/``Pos``/``Well`` token in the filename.

``auto`` picks one based on directory structure.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast

import numpy as np
import pandas as pd

from bfs2.utils.path_utils import win_safe_path

if TYPE_CHECKING:
    from bfs2.io.metadata_extractor import ImageMetadata

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

LayoutKind = Literal["auto", "single_scene", "flat_multi_scene", "subdir_per_scene"]

#: Named regex presets keyed by short name. All presets use named groups
#: ``S`` (scene/position), ``T`` (timepoint), ``C`` (channel), and optionally
#: ``Z`` (z-slice). Missing groups are tolerated — see :func:`parse_filename`.
DEFAULT_REGEX_PRESETS: dict[str, str] = {
    # Captures wells like "D9_1", "E10_1", or bare integer positions. Channels
    # and timepoints expected as zero-padded tokens.
    "named_groups_STC": (
        r"^(?P<S>[A-Za-z]\d+(?:_\d+)?|Pos\d+|S\d+|Scene\d+|Well[A-Z]\d+)?"
        r"[-_]?T(?P<T>\d+)[-_]?C(?P<C>\d+)(?:[-_]?Z(?P<Z>\d+))?\.tiff?$"
    ),
    # MicroManager: img_channel000_position000_time000000_z000.tif
    "micromanager": (
        r"^img(?:_channel(?P<C>\d+))?(?:_position(?P<S>\d+))?"
        r"(?:_time(?P<T>\d+))?(?:_z(?P<Z>\d+))?\.tiff?$"
    ),
    # ImageJ-style single hyperstack per scene: only S+T placeholders.
    "imagej_hyperstack": r"^(?P<S>[^_/]+)?_?T(?P<T>\d+)\.tiff?$",
    # T###_C# layout with no scene token — single-scene folders / per-scene subdirs.
    "TC_only": r"^T(?P<T>\d+)[-_]?C(?P<C>\d+)(?:[-_]?Z(?P<Z>\d+))?\.tiff?$",
    # One file per timepoint, channels and Z inside the file. Matches a TP/T/t
    # token anywhere in the name, which is what externally stitched lattice
    # exports look like (``stitched_TP100_stitched.ome.tif``).
    "timepoint_per_file": r"(?:^|[-_])[Tt][Pp]?(?P<T>\d+)(?:[-_.]|$)",
}

DEFAULT_REGEX_NAME = "named_groups_STC"

#: Sentinel for ``TiffFolderLayout.regex``: infer the pattern from the filenames
#: actually present instead of guessing a preset. This is the default because a
#: preset that does not match fails *silently* — ``scan_tiff_folder`` keeps the
#: unmatched files under ``single_scene`` with ``t=None``, and a 200-timepoint
#: folder is then reported as one timepoint with no error anywhere.
AUTO_REGEX = "auto"

#: Digit runs preceded by one of these are the timepoint when several runs vary.
_TIMEPOINT_HINTS = ("timepoint", "time", "tp", "t")

#: Digit runs preceded by one of these name a *different* axis, so they are never
#: the timepoint. Without this, a per-z-slice folder (``T001_C0_Z00.tif`` ...,
#: where only the Z run varies) infers Z as the time axis and turns one z-stack
#: into a time series.
_NON_TIME_HINTS = ("z", "slice", "c", "ch", "channel", "s", "pos", "position", "scene", "well")


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


@dataclass
class TiffFolderLayout:
    """User-tunable settings for interpreting a folder of TIFFs.

    Parameters
    ----------
    kind : LayoutKind
        How files are organized into scenes. ``"auto"`` chooses based on
        directory structure.
    regex : str
        Compiled with :func:`re.search` against each filename to extract
        S/T/C/Z groups. Defaults to :data:`AUTO_REGEX`, which infers the pattern
        from the filenames actually present (:func:`infer_timepoint_regex`) and
        falls back to the ``named_groups_STC`` preset when it cannot.
    voxel_xy_um, voxel_z_um : float | None
        Explicit overrides. When ``None``, :func:`read_tiff_voxel_sizes` is
        consulted; when that also fails, :func:`tiff_folder_to_image_metadata`
        raises rather than substituting a default — wrong sampling silently
        corrupts Cellpose anisotropy and tracking z_scale.
    """

    kind: LayoutKind = "auto"
    regex: str = AUTO_REGEX
    voxel_xy_um: float | None = None
    voxel_z_um: float | None = None


# Sentinel returned when a filename doesn't match the regex at all.
_PARSE_MISS = {"S": None, "T": None, "C": None, "Z": None}


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def _split_digit_runs(name: str) -> list[str]:
    """Split ``name`` into alternating literal and digit runs.

    ``"stitched_TP100_stitched.ome.tif"`` becomes
    ``["stitched_TP", "100", "_stitched.ome.tif"]``. Digit runs sit at odd
    indices when the name starts with a literal, so callers compare structure by
    comparing the literal parts.
    """
    return [part for part in re.split(r"(\d+)", name) if part != ""]


def infer_timepoint_regex(names: Sequence[str]) -> str | None:
    """Build a regex capturing the timepoint index from a folder's filenames.

    Returns ``None`` when the names cannot be read as one-file-per-timepoint —
    they differ in structure, no digit run varies, or several vary with nothing
    to say which is time. Refusing is the point: a guessed time axis is worse
    than an explicit failure, because nothing downstream can detect it.

    The rules, in order:

    1. Every name must share the same literal skeleton (same non-digit parts in
       the same places). Mixed naming means the folder is not a plain series.
    2. Exactly one digit run must take a different value on every file. If
       several do, the one preceded by a ``timepoint``/``time``/``tp``/``t``
       token wins; without such a hint the folder is ambiguous and yields
       ``None``.
    3. The winning run becomes ``(?P<T>\\d+)``; every other digit run becomes
       ``\\d+`` so files that vary a second number (a stage offset, say) still
       match.

    Examples
    --------
    >>> infer_timepoint_regex(["stitched_TP100_x.ome.tif", "stitched_TP101_x.ome.tif"])
    '^stitched_TP(?P<T>\\\\d+)_x\\\\.ome\\\\.tif$'
    """
    unique = sorted(set(names))
    if len(unique) < 2:
        return None

    split = [_split_digit_runs(name) for name in unique]
    skeletons = {tuple(part for part in parts if not part.isdigit()) for parts in split}
    if len(skeletons) != 1:
        return None
    if len({len(parts) for parts in split}) != 1:
        return None

    digit_positions = [i for i, part in enumerate(split[0]) if part.isdigit()]
    if not digit_positions:
        return None

    varying = [pos for pos in digit_positions if len({parts[pos] for parts in split}) == len(split)]
    # A run the filename labels as another axis is never the timepoint, even when
    # it is the only thing varying: a per-z-slice folder varies only Z.
    varying = [pos for pos in varying if not _has_hint(split[0], pos, _NON_TIME_HINTS)]
    if not varying:
        return None

    chosen = varying[0]
    if len(varying) > 1:
        hinted = _position_with_timepoint_hint(split[0], varying)
        if hinted is None:
            logger.debug("infer_timepoint_regex: %d digit runs vary with no time hint", len(varying))
            return None
        chosen = hinted

    pattern = "".join(
        "(?P<T>\\d+)" if i == chosen else (r"\d+" if part.isdigit() else re.escape(part))
        for i, part in enumerate(split[0])
    )
    return f"^{pattern}$"


def _position_with_timepoint_hint(parts: list[str], candidates: list[int]) -> int | None:
    """Return the candidate digit run whose preceding literal names time.

    ``None`` when no candidate is preceded by such a token, or when more than one
    is — both mean the caller cannot tell which number is the timepoint.
    """
    hinted = [pos for pos in candidates if _has_hint(parts, pos, _TIMEPOINT_HINTS)]
    return hinted[0] if len(hinted) == 1 else None


def _has_hint(parts: list[str], position: int, hints: tuple[str, ...]) -> bool:
    """Whether the axis token preceding digit run ``position`` is one of ``hints``.

    The token is the whole alphabetic run before the number (``"stitched_TP"`` ->
    ``tp``), or its camel-case tail (``"stackZ"`` -> ``z``). A bare suffix match is
    wrong for one-letter hints: ``frames_0001`` would read as the scene token ``s``.
    """
    if position == 0:
        return False
    match = re.search(r"[A-Za-z]+$", parts[position - 1].rstrip("_-."))
    if match is None:
        return False
    token = match.group(0)
    tokens = {token.lower()}
    camel = re.search(r"(?<=[a-z])[A-Z]+$", token)
    if camel is not None:
        tokens.add(camel.group(0).lower())
    return any(t in hints for t in tokens)


def resolve_regex(regex: str, names: Sequence[str]) -> str:
    """Resolve :data:`AUTO_REGEX` against real filenames; pass anything else through.

    Falls back to the :data:`DEFAULT_REGEX_NAME` preset when inference declines,
    so ``auto`` is never worse than the old fixed default.
    """
    if regex != AUTO_REGEX:
        return regex
    inferred = infer_timepoint_regex(names)
    if inferred is None:
        return DEFAULT_REGEX_PRESETS[DEFAULT_REGEX_NAME]
    logger.info("tiff_folder: inferred filename pattern %s from %d files", inferred, len(names))
    return inferred


def parse_filename(name: str, regex: str) -> dict[str, int | str | None]:
    """Apply ``regex`` to ``name`` and return the S/T/C/Z named groups.

    ``S`` is returned as ``str`` (well names like ``"D9_1"`` aren't integers);
    ``T``, ``C``, ``Z`` are coerced to ``int`` when present and digit-only.
    Missing or non-digit groups yield ``None``.

    Returns a dict with keys ``S``, ``T``, ``C``, ``Z`` (always present).
    Returns all-``None`` when the regex doesn't match.
    """
    m = re.search(regex, name)
    if m is None:
        return dict(_PARSE_MISS)
    groups = m.groupdict()

    def _as_int(key: str) -> int | None:
        val = groups.get(key)
        if val is None or val == "":
            return None
        try:
            return int(val)
        except ValueError:
            return None

    s_val = groups.get("S") or None  # empty string → None
    return {
        "S": s_val,
        "T": _as_int("T"),
        "C": _as_int("C"),
        "Z": _as_int("Z"),
    }


#: Length units that may appear in OME-XML ``PhysicalSize*Unit`` or ImageJ's
#: ``unit`` field, mapped to micrometers.
_LENGTH_UNIT_TO_UM: dict[str, float] = {
    "m": 1e6,
    "meter": 1e6,
    "meters": 1e6,
    "cm": 1e4,
    "centimeter": 1e4,
    "centimeters": 1e4,
    "mm": 1e3,
    "millimeter": 1e3,
    "millimeters": 1e3,
    "um": 1.0,
    "µm": 1.0,  # U+00B5 micro sign
    "μm": 1.0,  # U+03BC greek small mu
    "micron": 1.0,
    "microns": 1.0,
    "micrometer": 1.0,
    "micrometers": 1.0,
    "nm": 1e-3,
    "nanometer": 1e-3,
    "nanometers": 1e-3,
    "inch": 25400.0,
    "in": 25400.0,
    "pixel": 0.0,  # uncalibrated — treated as "no physical size"
    "pixels": 0.0,
}

#: Time units that may appear in OME-XML ``TimeIncrementUnit``, in milliseconds.
_TIME_UNIT_TO_MS: dict[str, float] = {
    "ms": 1.0,
    "millisecond": 1.0,
    "milliseconds": 1.0,
    "s": 1000.0,
    "sec": 1000.0,
    "second": 1000.0,
    "seconds": 1000.0,
    "min": 60_000.0,
    "minute": 60_000.0,
    "minutes": 60_000.0,
    "h": 3_600_000.0,
    "hr": 3_600_000.0,
    "hour": 3_600_000.0,
    "hours": 3_600_000.0,
    "us": 1e-3,
    "µs": 1e-3,  # U+00B5 micro sign
    "μs": 1e-3,  # U+03BC greek small mu
    "microsecond": 1e-3,
    "microseconds": 1e-3,
}


def _length_to_um(value: float, unit: str | None) -> float | None:
    """Convert ``value`` in ``unit`` to micrometers; ``None`` if uncalibrated.

    An unrecognized unit is assumed to be micrometers — both ImageJ and OME
    default to µm, and guessing wrong by a factor of 1000 is worse than
    trusting the overwhelmingly common case.
    """
    factor = _LENGTH_UNIT_TO_UM.get((unit or "").strip().lower(), 1.0)
    if factor == 0.0:
        return None
    return value * factor


def _ome_pixels_element(tif: Any) -> Any:
    """Return the OME-XML ``Pixels`` element of the first image, or ``None``.

    Reads ``ImageDescription`` directly rather than relying on ``tif.is_ome``:
    writers occasionally emit OME-XML without the header tifffile keys off.
    """
    import xml.etree.ElementTree as ET

    xml = getattr(tif, "ome_metadata", None)
    if not xml:
        page = tif.pages[0] if tif.pages else None
        desc = getattr(page.tags.get("ImageDescription"), "value", None) if page else None
        if not isinstance(desc, str) or "<OME" not in desc:
            return None
        xml = desc
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        logger.debug("_ome_pixels_element: OME-XML parse failed: %s", exc)
        return None
    for elem in root.iter():
        if elem.tag.rsplit("}", 1)[-1] == "Pixels":
            return elem
    return None


def _ome_pixels_attrib(tif: Any) -> dict[str, str]:
    """Return the OME-XML ``Pixels`` attributes of the first image, or ``{}``."""
    elem = _ome_pixels_element(tif)
    return dict(elem.attrib) if elem is not None else {}


#: Bio-Formats flattens vendor metadata into ``key = value`` lines inside the
#: ImageJ ``Info`` block. ZEN/CZI exports carry per-channel names as
#: ``Information|Image|Channel|Name #1 = mCher-T3`` (the ``#N`` suffix is absent
#: for single-channel files). Anchored so the unrelated, single-valued
#: ``DisplaySetting|Channel|Name`` key cannot match.
_INFO_CHANNEL_NAME_RE = re.compile(
    r"^Information\|Image\|Channel\|Name(?:\s*#(?P<idx>\d+))?\s*=\s*(?P<name>.+?)\s*$",
    re.MULTILINE,
)


def read_tiff_channel_names(path: Path, n_channels: int) -> list[str] | None:
    """Return per-channel names embedded in one TIFF, or ``None``.

    Sources, in order: OME-XML ``<Channel Name=...>`` elements, then the
    Bio-Formats ``Info`` block that ImageJ exports carry (see
    :data:`_INFO_CHANNEL_NAME_RE`).

    Returns ``None`` when no source yields a usable name, so callers keep their
    ``Channel_N`` fallback. A partial hit is padded with ``Channel_N`` rather
    than dropped, and the result is always ``n_channels`` long so it lines up
    with the channel axis.
    """
    import tifffile

    if n_channels <= 0:
        return None

    names: dict[int, str] = {}
    try:
        with tifffile.TiffFile(str(path)) as tif:
            pixels = _ome_pixels_element(tif)
            if pixels is not None:
                channels = [e for e in pixels if e.tag.rsplit("}", 1)[-1] == "Channel"]
                for i, elem in enumerate(channels):
                    name = (elem.attrib.get("Name") or "").strip()
                    if name:
                        names[i] = name

            if not names:
                info = (getattr(tif, "imagej_metadata", None) or {}).get("Info")
                if isinstance(info, str):
                    for order, match in enumerate(_INFO_CHANNEL_NAME_RE.finditer(info)):
                        raw_idx = match.group("idx")
                        # The "#N" suffix is 1-based; a bare key means channel 0.
                        idx = int(raw_idx) - 1 if raw_idx else order
                        name = match.group("name").strip()
                        if name and 0 <= idx < n_channels:
                            names.setdefault(idx, name)
    except Exception as exc:  # noqa: BLE001 — best-effort metadata read
        logger.debug("read_tiff_channel_names(%s) failed: %s", path, exc)
        return None

    if not names:
        return None
    return [names.get(i, f"Channel_{i}") for i in range(n_channels)]


class VoxelSizes(TypedDict):
    """What :func:`read_tiff_voxel_sizes` returns.

    A TypedDict, not ``dict[str, float | tuple[str, float] | None]``: that union
    named a tuple variant this function never produces, and it made every
    consumer's ``detected["x"]`` a union it then had to re-narrow. The three
    axes are µm floats; ``source`` names which metadata block they came from.
    """

    x: float | None
    y: float | None
    z: float | None
    source: str | None


def read_tiff_voxel_sizes(path: Path) -> VoxelSizes:
    """Peek at one TIFF and return whatever physical pixel sizes we can find.

    Tries three sources in order:

    1. OME-XML embedded in ``ImageDescription`` — ``PhysicalSizeX/Y/Z``, each
       converted from its ``PhysicalSize*Unit`` (OME defaults to µm).
    2. ImageJ TIFF: ``imagej_metadata['spacing']`` for Z and the
       ``XResolution`` / ``YResolution`` tags for XY, both interpreted in the
       ``imagej_metadata['unit']`` unit. ImageJ writes ``ResolutionUnit=1``
       ("none") and carries the real unit in its own metadata block, so the
       resolution tags must be read through that unit rather than skipped.
    3. Plain TIFF resolution tags with an explicit inch/cm ``ResolutionUnit``
       (``XResolution`` = pixels per unit; pixel size = unit / value).

    Returns a dict with keys ``x``, ``y``, ``z`` (in µm) plus a ``source``
    string. Missing axes are ``None``. Returns all-``None`` when reading
    fails entirely.
    """
    import tifffile

    # Built as a plain dict because the OME and TIFF-tag branches assign
    # through a loop variable, and a TypedDict requires literal keys. The
    # cast at each return is where the dynamic construction meets the
    # static contract; the keys written are exactly VoxelSizes'.
    result: dict[str, Any] = {"x": None, "y": None, "z": None, "source": None}

    try:
        with tifffile.TiffFile(str(path)) as tif:
            # 1) OME-XML
            pixels = _ome_pixels_attrib(tif)
            if pixels:
                for field, key in (("PhysicalSizeX", "x"), ("PhysicalSizeY", "y"), ("PhysicalSizeZ", "z")):
                    raw = pixels.get(field)
                    if raw is None:
                        continue
                    try:
                        result[key] = _length_to_um(float(raw), pixels.get(f"{field}Unit"))
                    except ValueError:
                        pass
                if any(result[k] is not None for k in ("x", "y", "z")):
                    result["source"] = "ome_xml"
                    return cast(VoxelSizes, result)

            # 2) ImageJ metadata. ``unit`` applies to spacing AND to the
            # XResolution/YResolution tags (ImageJ leaves ResolutionUnit=none).
            ij_meta = getattr(tif, "imagej_metadata", None) or {}
            ij_unit = str(ij_meta.get("unit") or "") if ij_meta else ""
            if ij_meta:
                spacing = ij_meta.get("spacing")
                if spacing is not None:
                    try:
                        result["z"] = _length_to_um(abs(float(spacing)), ij_unit)
                    except (TypeError, ValueError):
                        pass

            # 3) XResolution / YResolution tags. The unit comes from the ImageJ
            # block when present, else from an explicit inch (2) / cm (3)
            # ResolutionUnit — TIFF writers often emit XResolution=(1,1) with
            # ResolutionUnit=none, which would otherwise give a bogus reading.
            page = tif.pages[0] if tif.pages else None
            if page is not None:
                unit_value = getattr(page.tags.get("ResolutionUnit"), "value", None)
                if ij_unit:
                    unit_to_um = _LENGTH_UNIT_TO_UM.get(ij_unit.strip().lower(), 1.0)
                else:
                    unit_to_um = {2: 25400.0, 3: 10000.0}.get(int(unit_value or 0), 0.0)
                if unit_to_um:
                    for tag_name, key in (("XResolution", "x"), ("YResolution", "y")):
                        tag = page.tags.get(tag_name)
                        if tag is None or result[key] is not None:
                            continue
                        try:
                            num, den = tag.value
                            if num and den:
                                pixels_per_unit = float(num) / float(den)
                                size_um = unit_to_um / pixels_per_unit
                                # Reject uncalibrated defaults (XResolution=1/1
                                # with an assumed unit) and absurd readings.
                                if 1e-4 < size_um < 1e4:
                                    result[key] = size_um
                        except (TypeError, ValueError, ZeroDivisionError):
                            pass

            if any(result[k] is not None for k in ("x", "y", "z")):
                result["source"] = result["source"] or ("imagej" if ij_meta else "tiff_tags")
    except Exception as exc:  # noqa: BLE001 — best-effort metadata read
        logger.debug("read_tiff_voxel_sizes(%s) failed: %s", path, exc)

    return cast(VoxelSizes, result)


def read_tiff_time_interval_ms(path: Path) -> float | None:
    """Return the interval between timepoints in milliseconds, or ``None``.

    Sources, in order: OME-XML ``TimeIncrement`` (converted from
    ``TimeIncrementUnit``, which OME defaults to seconds), then ImageJ's
    ``finterval`` (always seconds) or its reciprocal ``fps``.
    """
    import tifffile

    try:
        with tifffile.TiffFile(str(path)) as tif:
            pixels = _ome_pixels_attrib(tif)
            raw = pixels.get("TimeIncrement")
            if raw is not None:
                try:
                    unit = (pixels.get("TimeIncrementUnit") or "s").strip().lower()
                    interval = float(raw) * _TIME_UNIT_TO_MS.get(unit, 1000.0)
                    if interval > 0:
                        return interval
                except ValueError:
                    pass

            ij_meta = getattr(tif, "imagej_metadata", None) or {}
            finterval = ij_meta.get("finterval")
            if finterval is not None:
                try:
                    interval = float(finterval) * 1000.0
                    if interval > 0:
                        return interval
                except (TypeError, ValueError):
                    pass
            fps = ij_meta.get("fps")
            if fps:
                try:
                    return 1000.0 / float(fps)
                except (TypeError, ValueError, ZeroDivisionError):
                    pass
    except Exception as exc:  # noqa: BLE001 — best-effort metadata read
        logger.debug("read_tiff_time_interval_ms(%s) failed: %s", path, exc)

    return None


def _ome_xml_string(tif: Any) -> str | None:
    """Return a TIFF's OME-XML text, or ``None``.

    Reads ``ImageDescription`` directly rather than trusting ``tif.is_ome``:
    writers occasionally emit OME-XML without the header tifffile keys off.
    """
    xml = getattr(tif, "ome_metadata", None)
    if xml:
        return str(xml)
    page = tif.pages[0] if tif.pages else None
    desc = getattr(page.tags.get("ImageDescription"), "value", None) if page else None
    return desc if isinstance(desc, str) and "<OME" in desc else None


def read_tiff_ome_summary(path: Path) -> dict[str, str]:
    """Return a flat ``label -> value`` summary of a TIFF's OME-XML.

    Exists so the Load Data page can show *everything* the file carries rather
    than a single "voxel autodetected from ome_xml" caption. A caption that names
    its source but not its contents cannot be checked against the acquisition:
    the point of embedding channel names, objective, timing and provenance is
    that somebody can read them back.

    Returns an empty dict when the file carries no OME-XML.
    """
    import tifffile

    try:
        with tifffile.TiffFile(str(path)) as tif:
            xml = _ome_xml_string(tif)
    except Exception as exc:  # noqa: BLE001 — best-effort metadata read
        logger.debug("read_tiff_ome_summary(%s) failed: %s", path, exc)
        return {}
    return summarize_ome_xml(xml) if xml else {}


def summarize_ome_xml(xml: str) -> dict[str, str]:
    """Flatten an OME-XML document into readable ``label -> value`` pairs.

    Values are strings because the table is for reading, not for computing with.
    Unparseable XML yields an empty dict rather than raising — this feeds a
    display panel, and a malformed description must not take the page down.
    """
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        logger.debug("summarize_ome_xml: parse failed: %s", exc)
        return {}

    def local(element: Any) -> str:
        return str(element.tag).rsplit("}", 1)[-1]

    summary: dict[str, str] = {}
    if root.attrib.get("Creator"):
        summary["Creator"] = root.attrib["Creator"]

    plane_index = 0
    channel_index = 0
    for element in root.iter():
        name = local(element)
        attrib = element.attrib
        if name == "Pixels":
            for label, key in (("Dimension order", "DimensionOrder"), ("Pixel type", "Type")):
                if attrib.get(key):
                    summary[label] = attrib[key]
            sizes = [f"{axis}={attrib[f'Size{axis}']}" for axis in "XYZCT" if attrib.get(f"Size{axis}")]
            if sizes:
                summary["Size"] = ", ".join(sizes)
            for axis in ("X", "Y", "Z"):
                if attrib.get(f"PhysicalSize{axis}"):
                    unit = attrib.get(f"PhysicalSize{axis}Unit", "\u00b5m")
                    summary[f"Voxel {axis}"] = f"{attrib[f'PhysicalSize{axis}']} {unit}"
            if attrib.get("TimeIncrement"):
                summary["Time increment"] = f"{attrib['TimeIncrement']} {attrib.get('TimeIncrementUnit', 's')}"
        elif name == "Channel":
            parts = [
                f"{key}={attrib[key]}"
                for key in ("Name", "Fluor", "ExcitationWavelength", "EmissionWavelength", "AcquisitionMode")
                if attrib.get(key)
            ]
            if parts:
                summary[f"Channel {channel_index}"] = ", ".join(parts)
            channel_index += 1
        elif name == "Plane":
            parts = [f"{key}={attrib[key]}" for key in ("DeltaT", "ExposureTime") if attrib.get(key)]
            if parts:
                summary[f"Plane C{attrib.get('TheC', plane_index)}"] = ", ".join(parts)
            plane_index += 1
        elif name == "AcquisitionDate" and (element.text or "").strip():
            summary["Acquisition date"] = element.text.strip()
        elif name == "Objective":
            parts = [
                f"{key}={attrib[key]}"
                for key in ("Model", "NominalMagnification", "LensNA", "Immersion")
                if attrib.get(key)
            ]
            if parts:
                summary["Objective"] = ", ".join(parts)
        elif name == "Microscope" and attrib.get("Model"):
            summary["Microscope"] = attrib["Model"]
        elif name == "ObjectiveSettings" and attrib.get("RefractiveIndex"):
            summary["Refractive index"] = attrib["RefractiveIndex"]
        elif name == "M" and attrib.get("K"):
            # MapAnnotation entries — the provenance the embedding script writes.
            summary[str(attrib["K"])] = (element.text or "").strip()
    return summary


def read_tiff_axis_sizes(path: Path) -> dict[str, int]:
    """Return the per-axis sizes a single TIFF file declares.

    Keys are the axis letters tifffile reports for the first series (``T``,
    ``C``, ``Z``, ``Y``, ``X``, ...) mapped to their length. Axes the file does
    not carry are absent.

    This exists because the trailing dimensions of a hyperstack are *not*
    ZYX: an ImageJ ``TZCYX`` stack ends in ``CYX``, so slicing off the last
    three dimensions reports the channel count as the z-depth. Reading the
    declared axis string instead keeps T/C/Z attached to the right axis.
    """
    import tifffile

    try:
        with tifffile.TiffFile(str(path)) as tif:
            series = tif.series[0] if tif.series else None
            if series is None:
                return {}
            axes = str(series.axes)
            shape = tuple(int(s) for s in series.shape)
            if len(axes) != len(shape):
                logger.debug("read_tiff_axis_sizes(%s): axes %r vs shape %r mismatch", path, axes, shape)
                return {}
            return dict(zip(axes, shape, strict=True))
    except Exception as exc:  # noqa: BLE001 — best-effort metadata read
        logger.debug("read_tiff_axis_sizes(%s) failed: %s", path, exc)
        return {}


_TIFF_SUFFIXES = {".tif", ".tiff"}


def _list_tiffs(root: Path, recursive: bool) -> list[Path]:
    """Return TIFF files under ``root``, sorted. Case-insensitive on suffix."""
    iterator = root.rglob("*") if recursive else root.glob("*")
    files = [p for p in iterator if p.is_file() and p.suffix.lower() in _TIFF_SUFFIXES]
    # Skip files inside hidden directories (e.g. .ipynb_checkpoints).
    files = [f for f in files if not any(part.startswith(".") for part in f.relative_to(root).parts[:-1])]
    return sorted(files)


def _detect_kind(root: Path, regex: str) -> LayoutKind:
    """Auto-detect the layout kind by inspecting ``root``.

    Heuristic:
      * If TIFs exist in immediate subdirectories of ``root`` (not in root
        itself) → ``subdir_per_scene``.
      * Else if the regex ``S`` group resolves to ≥2 distinct values across
        files in ``root`` → ``flat_multi_scene``.
      * Else → ``single_scene``.
    """
    top_level = _list_tiffs(root, recursive=False)
    nested = [p for p in _list_tiffs(root, recursive=True) if p.parent != root]
    if nested and not top_level:
        return "subdir_per_scene"

    s_keys: set[str] = set()
    for f in top_level:
        parsed = parse_filename(f.name, regex)
        if parsed["S"] is not None:
            s_keys.add(str(parsed["S"]))
    if len(s_keys) >= 2:
        return "flat_multi_scene"
    return "single_scene"


def scan_tiff_folder(path: Path, layout: TiffFolderLayout) -> pd.DataFrame:
    """Walk ``path`` and return one row per TIFF with parsed indices.

    Columns: ``file_path``, ``scene_key`` (str), ``scene_idx`` (int),
    ``t`` (int | None), ``c`` (int | None), ``z`` (int | None).

    Scene index is assigned by sorting ``scene_key`` lexicographically.

    Raises
    ------
    ValueError
        If no TIFFs are found, or if ``kind == "flat_multi_scene"`` and the
        regex never captures the ``S`` group.
    """
    path = Path(path)
    if not path.is_dir():
        raise ValueError(f"Not a directory: {path}")

    # Resolve the filename pattern before the layout, because layout detection
    # asks the regex for scene keys. A subdir-per-scene folder has no top-level
    # TIFFs, so inference falls back to the recursive listing.
    regex = layout.regex
    if regex == AUTO_REGEX:
        candidates = _list_tiffs(path, recursive=False) or _list_tiffs(path, recursive=True)
        regex = resolve_regex(regex, [f.name for f in candidates])

    kind = layout.kind
    if kind == "auto":
        kind = _detect_kind(path, regex)
        logger.info("scan_tiff_folder: auto-detected layout=%s for %s", kind, path)

    recursive = kind == "subdir_per_scene"
    files = _list_tiffs(path, recursive=recursive)
    if not files:
        raise ValueError(f"No TIFF files found under {path} (recursive={recursive})")

    rows: list[dict[str, Any]] = []
    for f in files:
        parsed = parse_filename(f.name, regex)
        if kind == "single_scene":
            scene_key: str = ""
        elif kind == "subdir_per_scene":
            rel_parent = f.parent.relative_to(path)
            scene_key = str(rel_parent) if str(rel_parent) != "." else ""
        elif kind == "flat_multi_scene":
            if parsed["S"] is None:
                logger.warning("scan_tiff_folder: filename %s did not match S group; skipping", f.name)
                continue
            scene_key = str(parsed["S"])
        else:
            raise ValueError(f"Unknown layout kind: {kind}")

        rows.append(
            {
                "file_path": str(f),
                "scene_key": scene_key,
                "t": parsed["T"],
                "c": parsed["C"],
                "z": parsed["Z"],
            }
        )

    if not rows:
        raise ValueError(f"No TIFF files in {path} matched layout={kind} with regex={regex!r}")

    df = pd.DataFrame(rows)
    unique_keys = sorted(df["scene_key"].unique())
    key_to_idx = {k: i for i, k in enumerate(unique_keys)}
    df["scene_idx"] = df["scene_key"].map(key_to_idx).astype(int)
    df = df.sort_values(["scene_idx", "t", "c", "z"], na_position="last").reset_index(drop=True)
    # Expose the CONCRETE pattern, not the "auto" sentinel. Callers surface it in
    # errors, and `auto` is not something a user can inspect or correct.
    df.attrs["resolved_regex"] = regex
    return df


def _summarize_scene(df_scene: pd.DataFrame) -> dict[str, Any]:
    """Compute per-scene T/C/Z stats for an ``ImageMetadata`` payload."""
    t_vals = sorted(v for v in df_scene["t"].dropna().unique())
    c_vals = sorted(v for v in df_scene["c"].dropna().unique())
    z_vals = sorted(v for v in df_scene["z"].dropna().unique())
    return {
        "n_timepoints": len(t_vals) or 1,
        "n_channels": len(c_vals) or 1,
        "n_z_per_file": len(z_vals) or None,  # None ⇒ each file is already a Z-stack
        "t_values": t_vals,
        "c_values": c_vals,
        "z_values": z_vals,
    }


def _reject_collapsed_timelapse(
    path: Path,
    df_scene: pd.DataFrame,
    regex: str,
    n_timepoints: int,
    stats: dict[str, Any],
) -> None:
    """Raise when many files were folded into a single timepoint.

    A scene holding several files that resolved no ``T``, ``C`` or ``Z`` from
    their names, whose files carry no time axis of their own, is a time series
    the filename pattern failed to read. The old behaviour was to report one
    timepoint and continue: a 200-timepoint lattice acquisition became a
    single-frame dataset with nothing logged, and segmentation, tracking and
    every downstream export inherited it.

    The message carries the pattern inference's own suggestion, so the fix is a
    copy-and-paste rather than a regex-writing exercise.
    """
    n_files = len(df_scene)
    if n_files < 2 or n_timepoints > 1:
        return
    if stats["t_values"] or stats["c_values"] or stats["z_values"]:
        return

    names = [Path(p).name for p in df_scene["file_path"]]
    suggestion = infer_timepoint_regex(names)
    hint = (
        f"This pattern matches them: {suggestion!r}"
        if suggestion
        else "No pattern could be inferred from the filenames; supply one explicitly."
    )
    raise ValueError(
        f"{n_files} TIFF files in {path} resolved to a single timepoint: the filename "
        f"pattern {regex!r} captured no T, C or Z from any of them, and the files carry "
        f"no time axis of their own.\n"
        f"  Example names: {', '.join(names[:3])}\n"
        f"  {hint}\n"
        f"Set the TIFF filename pattern on the Load Data page (or tiff_filename_regex in "
        f"processing_parameters.csv). Continuing would report {n_files} timepoints as 1."
    )


def tiff_folder_to_image_metadata(
    path: Path,
    layout: TiffFolderLayout | None = None,
) -> ImageMetadata:
    """Build an :class:`ImageMetadata` for a folder of TIFFs.

    Voxel size resolution order: ``layout.voxel_*_um`` override →
    :func:`read_tiff_voxel_sizes` on the first file → :class:`ValueError`.

    Silent default voxel sizes were removed deliberately: incorrect
    sampling corrupts Cellpose anisotropy and tracking z_scale while
    making the pipeline appear to succeed. Provide explicit overrides
    via :class:`TiffFolderLayout` or embed PhysicalSizeX/Z in OME-XML
    metadata in the source TIFFs.
    """
    from bfs2.io.metadata_extractor import ImageMetadata

    path = Path(path)
    layout = layout or TiffFolderLayout()

    df = scan_tiff_folder(path, layout)

    # Aggregate scene info.
    scene_keys = sorted(df["scene_key"].unique())
    n_scenes = len(scene_keys)
    scene_names = [k if k else "Scene_0" for k in scene_keys]

    # Use the first scene's stats as the representative T/C/Z counts.
    first_scene = df[df["scene_idx"] == 0]
    stats = _summarize_scene(first_scene)
    n_timepoints = stats["n_timepoints"]
    n_channels = stats["n_channels"]

    # Probe shape from the first file. Axis sizes come from the declared axis
    # string, not from trailing dimensions: a hyperstack written as TZCYX ends
    # in CYX, so shape[-3] is the channel count, not the z-depth.
    first_file = Path(first_scene.iloc[0]["file_path"])
    axis_sizes = read_tiff_axis_sizes(first_file)
    y_size = axis_sizes.get("Y", 1)
    x_size = axis_sizes.get("X", 1)

    if stats["n_z_per_file"] is not None:
        # The regex carried a Z group, so each file is a single slice and the
        # file count is authoritative for z-depth.
        z_size = stats["n_z_per_file"]
    else:
        z_size = axis_sizes.get("Z", 1)
        if "Z" not in axis_sizes and len(axis_sizes) == 3:
            # Bare 3D stack whose depth axis carries no meaningful label
            # (tifffile reports 'QYX'/'IYX'/'SYX'). T and C are excluded: a
            # 'CYX' or 'TYX' file has depth 1, and treating its channel/time
            # axis as z would also double-count it as n_channels below.
            z_size = next(
                (v for k, v in axis_sizes.items() if k not in ("Z", "Y", "X", "T", "C")),
                1,
            )

    # T and C come from the filenames when the regex resolved them (one file
    # per timepoint/channel); otherwise the file carries those axes itself.
    if not stats["t_values"]:
        n_timepoints = axis_sizes.get("T", n_timepoints)
    if not stats["c_values"]:
        n_channels = axis_sizes.get("C", n_channels)

    _reject_collapsed_timelapse(path, first_scene, df.attrs.get("resolved_regex", layout.regex), n_timepoints, stats)

    # Voxel sizes — override → autodetect → fail. Pixel sampling drives
    # Cellpose anisotropy and tracking z_scale; silent defaults silently
    # corrupt segmentation/tracking results. Force the user to supply
    # values or embed them in OME-XML.
    voxel_xy: float | None = layout.voxel_xy_um
    voxel_z: float | None = layout.voxel_z_um
    if voxel_xy is None or voxel_z is None:
        detected = read_tiff_voxel_sizes(first_file)
        if voxel_xy is None:
            detected_xy = detected.get("x") or detected.get("y")
            voxel_xy = float(detected_xy) if isinstance(detected_xy, (int, float)) else None
        if voxel_z is None:
            detected_z = detected.get("z")
            voxel_z = float(detected_z) if isinstance(detected_z, (int, float)) else None

    if voxel_xy is None or voxel_z is None:
        raise ValueError(
            f"Voxel sampling could not be determined for TIFF folder {path}.\n"
            f"  - voxel_xy_um: {voxel_xy if voxel_xy is not None else 'unknown'}\n"
            f"  - voxel_z_um:  {voxel_z if voxel_z is not None else 'unknown'}\n"
            "Provide explicit voxel_xy_um and voxel_z_um in TiffFolderLayout "
            "(or processing_parameters.csv), or embed PhysicalSizeX/Y/Z in "
            "OME-XML in the source TIFFs."
        )

    return ImageMetadata(
        voxel_size_x_um=float(voxel_xy),
        voxel_size_y_um=float(voxel_xy),
        voxel_size_z_um=float(voxel_z),
        shape=(n_timepoints, n_channels, z_size, y_size, x_size),
        dims="TCZYX",
        n_timepoints=n_timepoints,
        n_channels=n_channels,
        n_scenes=n_scenes,
        channel_names=(read_tiff_channel_names(first_file, n_channels) or [f"Channel_{i}" for i in range(n_channels)]),
        scene_names=scene_names,
        time_interval_ms=read_tiff_time_interval_ms(first_file),
        timepoint_labels=[int(v) for v in stats["t_values"]] or None,
        file_type="tiff_folder",
    )


def _load_plain_tiff_zyx_local(path: str) -> np.ndarray:
    """Inline copy of :func:`bfs2.features.image_utils.load_plain_tiff_zyx`.

    Kept local so this module doesn't pull in ``bfs2.features.image_utils``,
    which imports bioio at module load — a heavy dependency we don't need
    for metadata-only operations.
    """
    import tifffile

    data = tifffile.imread(win_safe_path(path))
    if isinstance(data, (list, tuple)):
        if len(data) == 1:
            data = data[0]
        else:
            data = np.stack(data, axis=0)
    if hasattr(data, "dtype") and data.dtype == object:
        if len(data) > 0 and hasattr(data.flat[0], "dtype"):
            data = np.asarray(data, dtype=data.flat[0].dtype)
        else:
            data = np.asarray(data)
    while data.ndim > 3 and data.shape[0] == 1:
        data = data[0]
    if data.ndim == 2:
        data = data[np.newaxis, :, :]
    return data


#: Sentinel: the file carries no in-file T/C axes, so the caller should fall
#: back to reading it as a plain Z-stack. Distinct from ``None``, which means
#: "this IS a hyperstack but the requested (t, c) does not exist in it".
_NOT_HYPERSTACK: Any = object()


def _load_zyx_from_hyperstack(file_path: str, *, t: int, c: int, z_range: tuple[int, int] | None = None) -> Any:
    """Read the (Z, Y, X) volume for one ``(t, c)`` out of a hyperstack file.

    Returns the volume, ``None`` when the file is a hyperstack but ``(t, c)``
    is outside its T/C extent, or :data:`_NOT_HYPERSTACK` when the file carries
    neither axis (a plain Z-stack) or holds dimensions this cannot address.

    Out-of-range must NOT be clamped: the sibling multi-file path returns
    ``None`` when no file matches a requested ``(t, c)``, and clamping here
    would instead hand back the nearest existing frame. A ``tp_range`` that
    overshoots the file would then silently yield the last timepoint repeated,
    with no warning anywhere.

    ``t`` follows the filelist's 1-based timepoint convention; ``c`` is a
    0-based channel index. Only the requested pages are read, so a
    multi-gigabyte time series never lands in memory whole.
    """
    import tifffile

    # Bound BEFORE the try: the handler reads it for every failure, including
    # ones raised by TiffFile() itself on an unreadable file. Assigning it only
    # after the axis checks left the handler raising UnboundLocalError, so the
    # function never returned and staging failed with that instead of the
    # actionable ValueError from stage_tiff_folder_to_canonical.
    confirmed_hyperstack = False

    try:
        with tifffile.TiffFile(win_safe_path(file_path)) as tif:
            series = tif.series[0] if tif.series else None
            if series is None:
                # No series at all: not a hyperstack, so let the caller try the
                # plain reader rather than reporting "no data for this (t, c)".
                return _NOT_HYPERSTACK
            axes = str(series.axes)
            shape = tuple(int(v) for v in series.shape)
            if len(axes) != len(shape) or len(axes) < 3:
                return _NOT_HYPERSTACK
            # Page selection below treats every axis before the last two as a
            # page index, which only holds when those last two ARE the in-page
            # dimensions. Anything else (e.g. a trailing sample axis) would be
            # indexed as if it were a page.
            if axes[-2:] != "YX":
                logger.debug("_load_zyx_from_hyperstack(%s): trailing axes %r are not YX", file_path, axes[-2:])
                return _NOT_HYPERSTACK
            page_axes, page_shape = axes[:-2], shape[:-2]
            if not set(page_axes) & {"T", "C"}:
                return _NOT_HYPERSTACK  # plain Z-stack — nothing to index
            if set(page_axes) - {"T", "C", "Z"}:
                logger.debug("_load_zyx_from_hyperstack(%s): unhandled axes %r", file_path, axes)
                return _NOT_HYPERSTACK

            confirmed_hyperstack = True

            index = [0] * len(page_axes)
            for letter, value in (("T", int(t) - 1), ("C", int(c))):
                pos = page_axes.find(letter)
                if pos < 0:
                    continue
                if not 0 <= value < page_shape[pos]:
                    logger.warning(
                        "_load_zyx_from_hyperstack(%s): %s index %d out of range (file has %d); "
                        "no data for this request",
                        file_path,
                        letter,
                        value,
                        page_shape[pos],
                    )
                    return None
                index[pos] = value

            z_pos = page_axes.find("Z")
            if z_pos >= 0:
                # Decode only the requested Z pages. Reading the whole stack and
                # slicing afterwards decompressed every plane the caller was
                # about to discard -- on a 951-plane volume cropped to 702, that
                # is a quarter of the read thrown away, and the read is ~80% of
                # a staging file's cost.
                z_start, z_stop = 0, page_shape[z_pos]
                if z_range is not None:
                    z_start = max(0, min(int(z_range[0]), page_shape[z_pos]))
                    z_stop = max(z_start, min(int(z_range[1]), page_shape[z_pos]))
                keys = []
                for z in range(z_start, z_stop):
                    index[z_pos] = z
                    keys.append(int(np.ravel_multi_index(tuple(index), page_shape)))
                if not keys:
                    logger.warning(
                        "_load_zyx_from_hyperstack(%s): z_range %r selects no planes of %d",
                        file_path,
                        z_range,
                        page_shape[z_pos],
                    )
                    return None
            else:
                keys = [int(np.ravel_multi_index(tuple(index), page_shape))]

            vol = np.asarray(series.asarray(key=keys))
    except Exception as exc:  # noqa: BLE001 — best-effort read
        logger.warning("_load_zyx_from_hyperstack(%s) failed: %s", file_path, exc)
        # Confirmed hyperstack -> report "no data"; otherwise let the caller try
        # the plain reader, which is the correct path for a simple Z-stack.
        return None if confirmed_hyperstack else _NOT_HYPERSTACK

    if vol.ndim == 2:
        vol = vol[np.newaxis, :, :]
    return vol


def resolve_absolute_timepoint(df: pd.DataFrame, scene_idx: int, logical_t: int) -> int:
    """Map a 1-based logical timepoint to the ``T`` value the filenames carry.

    The preview, crop and filelist paths count timepoints 1..N. Filenames need
    not: an externally stitched series runs ``stitched_TP100`` ..
    ``stitched_TP299``, so logical 1 is ``T=100``. Both callers previously passed
    the logical index straight through on the assumption that "TIF filenames
    typically encode the same convention", and every lookup missed —
    ``load_zstack_from_tiff_folder`` logged "no files match scene=0 t=1 c=1" and
    the histogram reported "Could not load volume".

    ``load_zstack_from_tiff_folder`` itself keeps taking the **absolute** value,
    because staging groups by the parsed ``(t, c)`` and already passes it.

    Returns ``logical_t`` unchanged when the scene's filenames carry no ``T`` at
    all — the file then holds the time axis internally and the hyperstack reader
    applies its own 1-based convention.
    """
    scene_rows = df[df["scene_idx"] == scene_idx]
    values = sorted(int(v) for v in scene_rows["t"].dropna().unique())
    if not values:
        return logical_t
    index = int(logical_t) - 1
    if not 0 <= index < len(values):
        # Out of range: hand back something that cannot match, so the caller
        # reports "no volume" rather than silently clamping to the last frame.
        return values[-1] + len(values) + 1
    return values[index]


def load_zstack_from_tiff_folder(
    path: Path,
    scene_idx: int,
    t: int,
    c: int,
    layout: TiffFolderLayout | None = None,
    df: pd.DataFrame | None = None,
    z_range: tuple[int, int] | None = None,
    require_channel_select: bool = False,
) -> np.ndarray | None:
    """Load a 3D Z-stack (Z, Y, X) for one (scene, t, c) tuple.

    ``z_range`` is a half-open ``(start, stop)`` in the file's own Z indexing.
    When given, only those planes are decoded -- the caller gets a volume that is
    already Z-cropped and must not slice Z again.

    If the parsed table has a ``Z`` group, multiple files for the tuple are
    stacked. Otherwise the single file is loaded as a multi-page TIFF.

    ``require_channel_select`` refuses the plain-TIFF fallback. That fallback
    reads the file WHOLE: it honours neither ``c`` nor ``z_range``. For a caller
    that already knows the file declares several channels, the returned array is
    then every channel concatenated and the full Z extent -- silently wrong in two
    ways, and indistinguishable from a correct single-channel stack downstream.
    Such a caller passes ``True`` and gets ``None``, which it reports as a read
    failure naming the file.

    Returns ``None`` when no file matches the requested tuple.
    """
    layout = layout or TiffFolderLayout()
    if df is None:
        df = scan_tiff_folder(Path(path), layout)

    subset = df[df["scene_idx"] == scene_idx]
    # The CSV that BFS2 uses elsewhere is 1-based for tp_start but the regex
    # captures whatever the filenames use — match on the raw parsed value.
    if "t" in subset.columns and subset["t"].notna().any():
        subset = subset[subset["t"] == t]
    if "c" in subset.columns and subset["c"].notna().any():
        subset = subset[subset["c"] == c]
    if subset.empty:
        logger.warning(
            "load_zstack_from_tiff_folder: no files match scene=%d t=%d c=%d in %s",
            scene_idx,
            t,
            c,
            path,
        )
        return None

    z_present = subset["z"].notna().any()
    if z_present:
        ordered = subset.sort_values("z")
        if z_range is not None:
            ordered = ordered.iloc[max(0, int(z_range[0])) : max(0, int(z_range[1]))]
            if ordered.empty:
                logger.warning("load_zstack_from_tiff_folder: z_range %r selects no files", z_range)
                return None
        slices = []
        import tifffile

        for f in ordered["file_path"]:
            arr = tifffile.imread(win_safe_path(f))
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            slices.append(np.asarray(arr))
        return np.stack(slices, axis=0)

    # Single file: either a plain Z-stack, or a hyperstack that carries the
    # T/C axes internally (the filenames then hold no T/C tokens to match on).
    file_path = subset.iloc[0]["file_path"]
    hyperstack = _load_zyx_from_hyperstack(file_path, t=t, c=c, z_range=z_range)
    if hyperstack is not _NOT_HYPERSTACK:
        # An ndarray, or None when this file has no such (t, c) — matching the
        # multi-file branch above, which returns None on no match.
        return hyperstack
    if require_channel_select:
        logger.warning(
            "load_zstack_from_tiff_folder: %s declares multiple channels but its axes are not a "
            "recognised hyperstack, so C=%d cannot be selected and z_range cannot be applied. "
            "Refusing the whole-file fallback.",
            Path(file_path).name,
            c,
        )
        return None
    return _load_plain_tiff_zyx_local(file_path)
