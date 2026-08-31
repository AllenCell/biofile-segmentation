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
}

DEFAULT_REGEX_NAME = "named_groups_STC"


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
        S/T/C/Z groups. Defaults to :data:`DEFAULT_REGEX_PRESETS`
        ``named_groups_STC``.
    voxel_xy_um, voxel_z_um : float | None
        Explicit overrides. When ``None``, :func:`read_tiff_voxel_sizes`
        is consulted; when that also fails the BFS2 defaults (0.16 / 0.5)
        apply.
    """

    kind: LayoutKind = "auto"
    regex: str = DEFAULT_REGEX_PRESETS[DEFAULT_REGEX_NAME]
    voxel_xy_um: float | None = None
    voxel_z_um: float | None = None


# Sentinel returned when a filename doesn't match the regex at all.
_PARSE_MISS = {"S": None, "T": None, "C": None, "Z": None}


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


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

    kind = layout.kind
    if kind == "auto":
        kind = _detect_kind(path, layout.regex)
        logger.info("scan_tiff_folder: auto-detected layout=%s for %s", kind, path)

    recursive = kind == "subdir_per_scene"
    files = _list_tiffs(path, recursive=recursive)
    if not files:
        raise ValueError(f"No TIFF files found under {path} (recursive={recursive})")

    rows: list[dict[str, Any]] = []
    for f in files:
        parsed = parse_filename(f.name, layout.regex)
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
        raise ValueError(f"No TIFF files in {path} matched layout={kind} with regex={layout.regex!r}")

    df = pd.DataFrame(rows)
    unique_keys = sorted(df["scene_key"].unique())
    key_to_idx = {k: i for i, k in enumerate(unique_keys)}
    df["scene_idx"] = df["scene_key"].map(key_to_idx).astype(int)
    df = df.sort_values(["scene_idx", "t", "c", "z"], na_position="last").reset_index(drop=True)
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


def _load_zyx_from_hyperstack(file_path: str, *, t: int, c: int) -> Any:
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
                keys = []
                for z in range(page_shape[z_pos]):
                    index[z_pos] = z
                    keys.append(int(np.ravel_multi_index(tuple(index), page_shape)))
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


def load_zstack_from_tiff_folder(
    path: Path,
    scene_idx: int,
    t: int,
    c: int,
    layout: TiffFolderLayout | None = None,
    df: pd.DataFrame | None = None,
) -> np.ndarray | None:
    """Load a 3D Z-stack (Z, Y, X) for one (scene, t, c) tuple.

    If the parsed table has a ``Z`` group, multiple files for the tuple are
    stacked. Otherwise the single file is loaded as a multi-page TIFF.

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
    hyperstack = _load_zyx_from_hyperstack(file_path, t=t, c=c)
    if hyperstack is not _NOT_HYPERSTACK:
        # An ndarray, or None when this file has no such (t, c) — matching the
        # multi-file branch above, which returns None on no match.
        return hyperstack
    return _load_plain_tiff_zyx_local(file_path)
