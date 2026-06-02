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
from typing import TYPE_CHECKING, Any, Literal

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


def read_tiff_voxel_sizes(path: Path) -> dict[str, float | tuple[str, float] | None]:
    """Peek at one TIFF and return whatever physical pixel sizes we can find.

    Tries three sources in order:

    1. OME-XML embedded in ``ImageDescription`` — ``PhysicalSizeX/Y/Z``
       (matches the layout :func:`bfs2.segmentation.nellie_wrapper._describe_tiff`
       reads).
    2. ImageJ TIFF: ``imagej_metadata['spacing']`` for Z; ``XResolution`` /
       ``YResolution`` for XY (after unit normalization).
    3. Plain TIFF resolution tags (``XResolution`` = pixels per unit; pixel
       size = unit / value).

    Returns a dict with keys ``x``, ``y``, ``z`` (in µm) plus a ``source``
    string. Missing axes are ``None``. Returns all-``None`` when reading
    fails entirely.
    """
    import tifffile

    result: dict[str, Any] = {"x": None, "y": None, "z": None, "source": None}

    try:
        with tifffile.TiffFile(str(path)) as tif:
            # 1) OME-XML
            if tif.is_ome and tif.ome_metadata:
                ome_xml = tif.ome_metadata
                for field, key in (("PhysicalSizeX", "x"), ("PhysicalSizeY", "y"), ("PhysicalSizeZ", "z")):
                    marker = f'{field}="'
                    idx = ome_xml.find(marker)
                    if idx == -1:
                        continue
                    start = idx + len(marker)
                    end = ome_xml.find('"', start)
                    if end == -1:
                        continue
                    try:
                        result[key] = float(ome_xml[start:end])
                    except ValueError:
                        pass
                if any(result[k] is not None for k in ("x", "y", "z")):
                    result["source"] = "ome_xml"
                    return result

            # 2) ImageJ metadata
            ij_meta = getattr(tif, "imagej_metadata", None) or {}
            if ij_meta:
                spacing = ij_meta.get("spacing")
                unit = (ij_meta.get("unit") or "").lower()
                if spacing is not None:
                    try:
                        z = float(spacing)
                        # Convert common units to µm.
                        if unit in ("micron", "µm", "um", "micrometer", "micrometers"):
                            result["z"] = z
                        elif unit in ("nm", "nanometer", "nanometers"):
                            result["z"] = z / 1000.0
                        elif unit in ("mm", "millimeter", "millimeters"):
                            result["z"] = z * 1000.0
                        else:
                            result["z"] = z  # assume µm if unknown
                    except (TypeError, ValueError):
                        pass

            # 3) XResolution / YResolution tags. Only trust them when
            # ResolutionUnit is explicitly inch (2) or cm (3) — TIFF writers
            # often emit XResolution=(1,1) with no meaningful unit, which
            # would otherwise give a bogus 10000 µm/pixel reading.
            page = tif.pages[0] if tif.pages else None
            if page is not None:
                rcm = page.tags.get("ResolutionUnit")
                unit_value = getattr(rcm, "value", None) if rcm else None
                unit_to_um = {2: 25400.0, 3: 10000.0}.get(unit_value)
                if unit_to_um is not None:
                    xres = page.tags.get("XResolution")
                    yres = page.tags.get("YResolution")
                    for tag, key in ((xres, "x"), (yres, "y")):
                        if tag is None or result[key] is not None:
                            continue
                        try:
                            num, den = tag.value
                            if num and den:
                                pixels_per_unit = float(num) / float(den)
                                if pixels_per_unit > 1.0:  # >1 px/unit = sub-unit pixel size
                                    result[key] = unit_to_um / pixels_per_unit
                        except (TypeError, ValueError, ZeroDivisionError):
                            pass

            if any(result[k] is not None for k in ("x", "y", "z")):
                result["source"] = result["source"] or "tiff_tags"
    except Exception as exc:  # noqa: BLE001 — best-effort metadata read
        logger.debug("read_tiff_voxel_sizes(%s) failed: %s", path, exc)

    return result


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

    # Probe shape from first file (Z, Y, X) so the ImageMetadata.shape tuple is real.
    first_file = Path(first_scene.iloc[0]["file_path"])
    z_size = 1
    y_size = 1
    x_size = 1
    try:
        import tifffile

        with tifffile.TiffFile(str(first_file)) as tif:
            series = tif.series[0] if tif.series else None
            shape = list(series.shape) if series is not None else list(tif.pages[0].shape)
            # If the regex carried a Z group then each file is one slice; else file is a Z-stack.
            if stats["n_z_per_file"] is not None:
                z_size = stats["n_z_per_file"]
                # XY come from any 2D plane.
                if len(shape) >= 2:
                    y_size, x_size = shape[-2], shape[-1]
            else:
                if len(shape) == 3:
                    z_size, y_size, x_size = shape
                elif len(shape) == 2:
                    z_size = 1
                    y_size, x_size = shape
                elif len(shape) >= 4:
                    # Take trailing ZYX.
                    z_size, y_size, x_size = shape[-3], shape[-2], shape[-1]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not probe shape from %s: %s", first_file, exc)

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
        channel_names=[f"Channel_{i}" for i in range(n_channels)],
        scene_names=scene_names,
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

    # Single file is the full Z-stack.
    file_path = subset.iloc[0]["file_path"]
    return _load_plain_tiff_zyx_local(file_path)
