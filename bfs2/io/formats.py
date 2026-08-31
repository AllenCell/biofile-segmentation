"""Supported input formats for BFS2.

Single source of truth for which paths are image inputs, which reader backs
each one, and what to tell the user when a format needs a plugin they have not
installed.

BFS2 reads ND2 and local/http(s) CZI through its own readers
(``bfs2.io.remote_file_utils.RemoteND2Reader``, ``bfs2.io.czi_reader.CZIReader``);
everything else goes through ``bioio.BioImage`` and whichever reader plugin is
installed. The extension lists here are **curated by hand**, never derived from
the installed plugin set — see ``NEVER_IMAGE_EXTENSIONS``.
"""

from __future__ import annotations

import os

from ..utils.path_utils import is_url_path
from .remote_file_utils import get_file_extension

# Data and config files that must never be treated as image inputs, whatever a
# reader plugin claims. bioio-bioformats declares .csv/.txt/.xml/.cfg/.dat among
# its 162 extensions, and several of these are BFS2's OWN outputs
# (processing_parameters.csv, manifest.json, feature tables) which sit inside
# directories a user may point a scan at.
NEVER_IMAGE_EXTENSIONS = frozenset(
    {
        ".csv",
        ".txt",
        ".xml",
        ".cfg",
        ".dat",
        ".html",
        ".json",
        ".yaml",
        ".yml",
        ".log",
        ".md",
        ".parquet",
    }
)

# Read without any bioio reader plugin: ND2 and CZI have in-house readers, and
# TIFF/OME-TIFF are covered by bioio-tifffile / bioio-ome-tiff, which are core
# dependencies.
NATIVE_EXTENSIONS: tuple[str, ...] = (
    ".ome.tif",
    ".ome.tiff",
    ".nd2",
    ".czi",
    ".tif",
    ".tiff",
    # Zeiss LSM is a TIFF variant; core bioio-tifffile declares it.
    ".lsm",
)

# Directory-shaped inputs: the store/bundle itself is the input, so a scan must
# record it and must not descend into it.
DIRECTORY_EXTENSIONS: tuple[str, ...] = (".ome.zarr", ".zarr", ".sldy")

# Extension -> the pip target that provides a reader for it. Values are what we
# print in an error, so they are install targets, not import names.
PLUGIN_EXTENSIONS: dict[str, str] = {
    # Shipped by default (core dependency) — listed so a broken install still
    # produces an actionable message rather than a bare "no reader found".
    ".dv": "bioio-dv",
    ".r3d": "bioio-dv",
    # Opt-in: Leica LIF. bioio-lif is MIT but requires GPLv3 readlif.
    ".lif": "bfs2[lif]",
    # Opt-in: 3i Slidebook.
    ".sldy": "bfs2[sldy]",
    # Opt-in: Bio-Formats. A curated microscope-only subset of the 162
    # extensions bioio-bioformats declares. Formats BFS2 reads natively (.nd2,
    # .czi, .tif) and non-image types are deliberately absent.
    ".oir": "bfs2[bioformats]",
    ".oib": "bfs2[bioformats]",
    ".oif": "bfs2[bioformats]",
    ".vsi": "bfs2[bioformats]",
    ".zvi": "bfs2[bioformats]",
    ".ims": "bfs2[bioformats]",
    ".sld": "bfs2[bioformats]",
    ".stk": "bfs2[bioformats]",
    ".nd": "bfs2[bioformats]",
    ".lei": "bfs2[bioformats]",
    ".scn": "bfs2[bioformats]",
    ".ndpi": "bfs2[bioformats]",
    ".ndpis": "bfs2[bioformats]",
    ".flex": "bfs2[bioformats]",
    ".qptiff": "bfs2[bioformats]",
    ".svs": "bfs2[bioformats]",
    ".pic": "bfs2[bioformats]",
    ".1sc": "bfs2[bioformats]",
    ".dm3": "bfs2[bioformats]",
    ".dm4": "bfs2[bioformats]",
    ".ics": "bfs2[bioformats]",
    ".ids": "bfs2[bioformats]",
    ".sif": "bfs2[bioformats]",
    ".spe": "bfs2[bioformats]",
    ".seq": "bfs2[bioformats]",
    ".cxd": "bfs2[bioformats]",
    ".msr": "bfs2[bioformats]",
    ".obf": "bfs2[bioformats]",
    ".im3": "bfs2[bioformats]",
    ".mvd2": "bfs2[bioformats]",
    ".xdce": "bfs2[bioformats]",
    ".rcpnl": "bfs2[bioformats]",
}

# Every extension BFS2 accepts as an image input, longest-suffix first so
# ".ome.tiff" is matched before ".tiff". Used by directory scans and globs.
SUPPORTED_EXTENSIONS: tuple[str, ...] = tuple(
    sorted(
        set(NATIVE_EXTENSIONS) | set(DIRECTORY_EXTENSIONS) | set(PLUGIN_EXTENSIONS),
        key=lambda ext: (-len(ext), ext),
    )
)

# Extensions a stock install can actually read: native formats plus the reader
# plugins that ship as core dependencies.
_DEFAULT_INSTALL_EXTENSIONS: tuple[str, ...] = NATIVE_EXTENSIONS + (".dv", ".r3d")

# Glob patterns for batch/CLI discovery of file-shaped inputs.
#
# Scoped to what a default install can read, NOT to every registered extension.
# Callers glob once per pattern (and, for position discovery, once per pattern
# per subdirectory), so expanding this to all ~36 registered extensions would
# multiply directory-discovery cost — painful on the network mounts this project
# runs against — while adding patterns for readers that are not installed.
# Users of the opt-in extras pass an explicit pattern (e.g. `--patterns '*.oir'`).
# Directory-shaped formats are found by the directory walk, not by globbing.
DEFAULT_INPUT_PATTERNS: tuple[str, ...] = tuple(
    f"*{ext}" for ext in _DEFAULT_INSTALL_EXTENSIONS if ext not in DIRECTORY_EXTENSIONS
)

# Comma-joined form for CLI/API arguments that take a pattern string.
DEFAULT_INPUT_PATTERN_STR: str = ",".join(DEFAULT_INPUT_PATTERNS)


def _lower_name(path: str) -> str:
    """Lowercased path with any URL query string stripped."""
    return str(path).split("?")[0].lower()


def matched_extension(path: str) -> str | None:
    """Return the supported extension ``path`` ends with, or None.

    Longest match wins, so ``foo.ome.tiff`` returns ``".ome.tiff"`` rather than
    ``".tiff"``.
    """
    name = _lower_name(path)
    for ext in SUPPORTED_EXTENSIONS:
        if name.endswith(ext):
            return ext
    return None


def is_never_image(path: str) -> bool:
    """True if ``path`` is a data/config file that is never an image input."""
    return f".{get_file_extension(path)}" in NEVER_IMAGE_EXTENSIONS


def is_supported_image_path(path: str) -> bool:
    """True if BFS2 accepts ``path`` as an image input based on its name."""
    if is_never_image(path):
        return False
    return matched_extension(path) is not None


def is_directory_format(path: str) -> bool:
    """True if ``path`` names a directory-shaped input (zarr store, .sldy)."""
    return _lower_name(path).endswith(DIRECTORY_EXTENSIONS)


def detect_file_type(path: str) -> str:
    """Classify ``path`` into a coarse file type used for logging and config.

    Returns one of ``nd2``, ``czi``, ``ome_zarr``, ``zarr``, ``ome_tiff``,
    ``tiff``, ``sldy``, ``lif``, ``dv``, ``bioformats``, or ``unknown``.
    """
    if is_never_image(path):
        return "unknown"

    name = _lower_name(path)
    if name.endswith(".nd2"):
        return "nd2"
    if name.endswith(".czi"):
        return "czi"
    # Substring, not endswith, unlike every other branch here: a caller may pass
    # a path *inside* a store (a resolution level such as `img.ome.zarr/0`), and
    # that is still OME-Zarr. Preserved from the original _detect_file_type.
    if ".ome.zarr" in name:
        return "ome_zarr"
    if name.endswith(".zarr"):
        return "zarr"
    if name.endswith((".ome.tif", ".ome.tiff")):
        return "ome_tiff"
    if name.endswith((".tif", ".tiff", ".lsm")):
        return "tiff"
    if name.endswith(".sldy"):
        return "sldy"
    if name.endswith(".lif"):
        return "lif"
    if name.endswith((".dv", ".r3d")):
        return "dv"
    if matched_extension(path) is not None:
        return "bioformats"

    # A zarr store need not carry a .zarr suffix. Only meaningful for local
    # paths; is_zarr_directory does filesystem work.
    if not is_url_path(path):
        from .metadata_extractor import is_zarr_directory

        if is_zarr_directory(path):
            return "zarr"
    return "unknown"


def missing_plugin_hint(path: str) -> str | None:
    """Return an actionable install message for ``path``, or None.

    None means the path needs no extra plugin — either BFS2 reads it natively or
    it is not a recognised image at all. The message never echoes ``path``:
    presigned URLs carry credentials in their query string.
    """
    ext = matched_extension(path)
    if ext is None:
        return None
    target = PLUGIN_EXTENSIONS.get(ext)
    if target is None:
        return None
    if _reader_installed(ext):
        return None
    return f"No installed bioio reader supports '{ext}' files. Install one with: pip install '{target}'"


def _reader_installed(ext: str) -> bool:
    """True if some installed bioio plugin declares support for ``ext``."""
    try:
        from bioio import plugins
    except ImportError:
        return False
    try:
        return ext in plugins.get_plugins(use_cache=True)
    # Plugin discovery imports third-party entry points, so a broken plugin can
    # raise anything. Never let that turn a helpful hint into a crash.
    except Exception:  # noqa: BLE001  # pragma: no cover - depends on installed plugins
        return False


def describe_installed_plugins() -> list[tuple[str, str, tuple[str, ...]]]:
    """Return ``(name, version, extensions)`` for each installed bioio plugin.

    Empty when bioio is unavailable. Used by ``bfs formats``; never used to
    build :data:`SUPPORTED_EXTENSIONS`.
    """
    try:
        from bioio import plugins
    except ImportError:
        return []
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as pkg_version

    # The iteration is inside the guard too: a third-party plugin entry with an
    # unexpected shape (no .entrypoint, or no .name on it) would otherwise raise
    # AttributeError straight out of `bfs formats`.
    try:
        registry = plugins.get_plugins(use_cache=True)
        found: dict[str, set[str]] = {}
        for ext, entries in registry.items():
            for entry in entries:
                found.setdefault(entry.entrypoint.name, set()).add(ext)
    except Exception:  # noqa: BLE001  # pragma: no cover - depends on installed plugins
        return []

    described = []
    for name, exts in sorted(found.items()):
        try:
            ver = pkg_version(name)
        except PackageNotFoundError:  # pragma: no cover - odd install layouts
            ver = ""
        described.append((name, ver, tuple(sorted(exts))))
    return described


def iter_supported_files(directory: str) -> list[str]:
    """List file-shaped supported inputs directly inside ``directory``."""
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    return sorted(
        os.path.join(directory, name)
        for name in names
        if is_supported_image_path(name) and not is_directory_format(name)
    )
