"""
Cross-Platform Path Utilities for BFS2.

Provides consistent path handling across Windows, Linux, and macOS.
Handles UNC paths, network shares, URL paths, and path normalization.

Usage:
    from bfs2.utils.path_utils import (
        normalize_path,
        safe_path_exists,
        safe_is_dir,
        safe_is_file,
        safe_glob,
        path_to_str,
        get_path_stem,
        get_path_name,
        join_paths,
    )
"""

from __future__ import annotations

import glob as glob_module
import os
import platform
import re
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from urllib.parse import urlparse

# ============================================================================
# Path Detection Functions
# ============================================================================


def is_windows() -> bool:
    """Check if running on Windows."""
    return platform.system() == "Windows"


def atomic_replace(src: str | Path, dst: str | Path, *, attempts: int = 100, delay: float = 0.02) -> None:
    r"""``os.replace`` with a bounded retry, for Windows.

    POSIX rename-over is unconditional. Windows ``MoveFileEx`` instead fails with
    ``PermissionError`` (WinError 5) while any other handle has the destination
    open -- which is precisely the concurrent-reader case an atomic write exists
    to serve. A reader holding ``processing_parameters.csv`` open for a few
    milliseconds is enough to break the swap, so the replace is retried briefly
    rather than surfacing as a hard failure mid-run.

    Both paths go through :func:`win_safe_path`, since ``configs/`` and
    ``cache/`` can sit past ``MAX_PATH``. Raises the last ``PermissionError`` if
    the destination stays locked for the whole window (~2s by default).
    """
    safe_src = win_safe_path(src)
    safe_dst = win_safe_path(dst)
    for attempt in range(attempts):
        try:
            os.replace(safe_src, safe_dst)
            return
        except PermissionError:
            # Windows-only: a reader still holds the destination. Retry.
            if os.name != "nt" or attempt == attempts - 1:
                raise
            time.sleep(delay)


def win_safe_path(p: str | Path) -> str:
    r"""Return a string path with Windows extended-length prefix (``\\?\``) when needed.

    Windows ``MAX_PATH`` is 260 characters. ``tifffile`` / ``open`` /
    ``CreateFileW`` fail with ``ENOENT`` for longer paths unless the
    ``\\?\`` prefix is applied, which routes through the Unicode Win32 API
    and lifts the limit to ~32767. The threshold is 250 (not 260) to leave
    headroom and to match the previous guard in
    ``bfs2.segmentation.orchestrator``. No-op on non-Windows platforms and
    on paths already prefixed.

    The length check is performed on the *absolute* path so short relative
    paths that resolve past ``MAX_PATH`` are still caught. UNC inputs (e.g.
    ``\\server\share\file``) take the ``\\?\UNC\server\share\file`` form —
    naively prefixing ``\\?\`` to a UNC path yields ``\\?\\\server\...``
    which the Win32 file namespace rejects.
    """
    s = str(p)
    if os.name != "nt" or s.startswith("\\\\?\\"):
        return s
    abs_s = os.path.abspath(s)
    if len(abs_s) <= 250:
        return s
    if abs_s.startswith("\\\\"):
        return "\\\\?\\UNC\\" + abs_s.lstrip("\\")
    return "\\\\?\\" + abs_s


# OME-Zarr conversions build into a dot-prefixed sibling directory carrying this
# marker and publish with a single rename (bfs2/postprocessing/omezarr_converter.py).
# A tree left behind by a hard kill therefore names itself as unpublished — but the
# dot prefix does NOT hide the `<name>.zarr` store nested inside it from a
# ``**/*.zarr`` glob, so anything scanning for finished stores must test for this.
ZARR_STAGING_MARKER = ".zarr.incomplete-"

# Match the whole staging directory name, not the marker as a substring: a published
# store is free to have the token somewhere in its own name and must not be hidden.
_ZARR_STAGING_DIR_RE = re.compile(r"^\..+\.zarr\.incomplete-[0-9a-f]{8}$")


def is_zarr_staging_path(path: str | Path) -> bool:
    """True when ``path`` is, or lives inside, an unpublished OME-Zarr staging directory."""
    return any(_ZARR_STAGING_DIR_RE.match(part) for part in Path(path).parts)


def is_unc_path(path: str | Path) -> bool:
    """
    Detect UNC paths (Windows network shares).

    Examples:
        \\\\server\\share\\file.txt
        //server/share/file.txt
    """
    path_str = str(path)
    return path_str.startswith(r"\\") or path_str.startswith("//")


def is_windows_path(path: str | Path) -> bool:
    """
    Detect Windows-style paths (drive letters or UNC).

    Examples:
        C:\\Users\\file.txt
        D:/Documents/file.txt
        \\\\server\\share
    """
    path_str = str(path)

    # Check for UNC path
    if is_unc_path(path_str):
        return True

    # Check for drive letter (C:, D:, etc.)
    if len(path_str) >= 2 and path_str[1] == ":":
        return path_str[0].isalpha()

    return False


def is_url_path(path: str | Path) -> bool:
    """
    Check if path is a URL (http, https, s3, gs, etc.).

    Examples:
        http://example.com/file.txt
        s3://bucket/key
        gs://bucket/object
    """
    path_str = str(path)
    return bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", path_str))


def is_absolute_path(path: str | Path) -> bool:
    """
    Check if path is absolute (works cross-platform).

    Handles:
        - Unix absolute paths (/home/user)
        - Windows absolute paths (C:\\Users)
        - UNC paths (\\\\server\\share)
        - URL paths (http://...)
    """
    path_str = str(path)

    if is_url_path(path_str):
        return True

    if is_windows_path(path_str):
        return True

    # Unix-style absolute path
    if path_str.startswith("/"):
        return True

    return Path(path_str).is_absolute()


# ============================================================================
# Path Normalization Functions
# ============================================================================


def normalize_path(path: str | Path, to_posix: bool = False) -> str:
    """
    Normalize a path for the current platform or to POSIX style.

    Args:
        path: Path string or Path object
        to_posix: If True, always return POSIX-style path (forward slashes)

    Returns:
        Normalized path string

    Examples:
        normalize_path("C:\\Users\\file.txt") -> "C:\\Users\\file.txt" (Windows)
        normalize_path("C:\\Users\\file.txt") -> "C:/Users/file.txt" (Linux/Mac)
        normalize_path("/home/user/file.txt", to_posix=True) -> "/home/user/file.txt"
    """
    if not path:
        return ""

    path_str = str(path)

    # Handle URL paths - don't modify
    if is_url_path(path_str):
        return path_str

    # Handle UNC paths specially
    if is_unc_path(path_str):
        # Normalize UNC path separators
        if to_posix or not is_windows():
            # Convert to forward slashes but preserve leading //
            normalized = path_str.replace("\\", "/")
            if not normalized.startswith("//"):
                normalized = "//" + normalized.lstrip("/")
            return normalized
        else:
            # Keep Windows-style UNC path
            normalized = path_str.replace("/", "\\")
            if not normalized.startswith("\\\\"):
                normalized = "\\\\" + normalized.lstrip("\\")
            return normalized

    # Handle Windows paths on non-Windows systems
    if is_windows_path(path_str) and (to_posix or not is_windows()):
        # Convert backslashes to forward slashes
        return path_str.replace("\\", "/")

    # Handle Unix paths on Windows
    if not is_windows_path(path_str) and is_windows() and not to_posix:
        # Keep forward slashes on Windows for Unix-style paths
        # This allows WSL paths to work
        return path_str

    # Use pathlib for standard normalization
    try:
        return str(Path(path_str))
    except Exception:
        return path_str


def to_posix_path(path: str | Path) -> str:
    """
    Convert any path to POSIX style (forward slashes).

    Useful for:
        - Storing paths in CSV/JSON (consistent format)
        - Cross-platform path comparison
        - URL construction
    """
    return normalize_path(path, to_posix=True)


def to_native_path(path: str | Path) -> str:
    """
    Convert path to native OS format.

    Windows: backslashes
    Linux/Mac: forward slashes
    """
    if not path:
        return ""

    path_str = str(path)

    # Handle URLs
    if is_url_path(path_str):
        return path_str

    # Use the native path separator
    if is_windows():
        # Convert to Windows-style
        if is_unc_path(path_str):
            return path_str.replace("/", "\\")
        return str(Path(path_str))
    else:
        # Convert to POSIX-style
        return path_str.replace("\\", "/")


# ============================================================================
# Safe Path Operations (Handle UNC paths and edge cases)
# ============================================================================


def safe_path_exists(path: str | Path) -> bool:
    r"""
    Check if path exists, handling UNC paths, long Windows paths, and edge cases.

    Works correctly with:
        - Regular paths
        - UNC paths (\\server\share)
        - Windows paths longer than MAX_PATH (260 chars) via the ``\\?\`` prefix
        - Paths with special characters
    """
    if not path:
        return False

    path_str = str(path)

    # Don't check URL paths
    if is_url_path(path_str):
        return False  # Can't verify URL existence locally

    try:
        # Route through win_safe_path so Windows long paths (>MAX_PATH) and UNC
        # paths get the correct extended-length prefix. No-op on POSIX.
        return os.path.exists(win_safe_path(path_str))
    except (OSError, ValueError, PermissionError):
        return False


def safe_is_dir(path: str | Path) -> bool:
    """
    Check if path is a directory, handling UNC paths and long Windows paths.
    """
    if not path:
        return False

    path_str = str(path)

    if is_url_path(path_str):
        return False

    try:
        return os.path.isdir(win_safe_path(path_str))
    except (OSError, ValueError, PermissionError):
        return False


def safe_is_file(path: str | Path) -> bool:
    """
    Check if path is a file, handling UNC paths and long Windows paths.
    """
    if not path:
        return False

    path_str = str(path)

    if is_url_path(path_str):
        return False

    try:
        return os.path.isfile(win_safe_path(path_str))
    except (OSError, ValueError, PermissionError):
        return False


def safe_mkdir(path: str | Path, parents: bool = True, exist_ok: bool = True) -> bool:
    """
    Safely create a directory, handling UNC paths.

    Returns:
        True if directory exists or was created, False on error
    """
    if not path:
        return False

    path_str = str(path)

    try:
        if is_unc_path(path_str):
            os.makedirs(path_str, exist_ok=exist_ok)
        else:
            Path(path_str).mkdir(parents=parents, exist_ok=exist_ok)
        return True
    except (OSError, ValueError, PermissionError):
        return False


# ============================================================================
# Glob Operations with Cross-Platform Support
# ============================================================================


def safe_glob(
    pattern: str,
    root_dir: str | Path | None = None,
    recursive: bool = False,
) -> list[str]:
    """
    Cross-platform glob that works with all path types.

    Args:
        pattern: Glob pattern (e.g., "*.txt", "**/*.py")
        root_dir: Base directory for relative patterns
        recursive: Enable recursive globbing (** patterns)

    Returns:
        List of matching paths as strings

    Note:
        - Normalizes pattern separators to forward slashes for glob
        - Returns paths in native OS format
    """
    # Normalize pattern to forward slashes (glob expects this)
    pattern = pattern.replace("\\", "/")

    if root_dir:
        root_str = str(root_dir).replace("\\", "/")
        # Ensure no double slashes
        if not root_str.endswith("/"):
            root_str += "/"
        full_pattern = root_str + pattern.lstrip("/")
    else:
        full_pattern = pattern

    try:
        matches = glob_module.glob(full_pattern, recursive=recursive)
        # Convert to native path format
        return [to_native_path(m) for m in sorted(matches)]
    except Exception:
        return []


def safe_iglob(
    pattern: str,
    root_dir: str | Path | None = None,
    recursive: bool = False,
) -> Iterator[str]:
    """
    Iterator version of safe_glob for memory efficiency with large directories.
    """
    pattern = pattern.replace("\\", "/")

    if root_dir:
        root_str = str(root_dir).replace("\\", "/")
        if not root_str.endswith("/"):
            root_str += "/"
        full_pattern = root_str + pattern.lstrip("/")
    else:
        full_pattern = pattern

    try:
        for match in glob_module.iglob(full_pattern, recursive=recursive):
            yield to_native_path(match)
    except Exception:
        return


# ============================================================================
# Path Component Extraction
# ============================================================================


def get_path_stem(path: str | Path) -> str:
    """
    Get the stem (filename without extension) from a path.

    Works with Windows, Unix, and URL paths.

    Examples:
        get_path_stem("/home/user/file.txt") -> "file"
        get_path_stem("C:\\Users\\file.tar.gz") -> "file.tar"
    """
    if not path:
        return ""

    path_str = str(path)

    if is_url_path(path_str):
        # Parse URL and get filename
        parsed = urlparse(path_str)
        path_str = parsed.path

    # Handle both separators
    name = path_str.rstrip("/\\").rsplit("/", 1)[-1].rsplit("\\", 1)[-1]

    # Remove extension
    if "." in name:
        return name.rsplit(".", 1)[0]
    return name


def scene_stem(path: str | Path) -> str:
    """Canonical file stem used to name AND predict scene folders (``{stem}_S{n}``).

    Preprocessing (the producer, ``raw_extraction.extract_scenes_to_tiff``) and
    every consumer that re-derives a scene-folder name from a file-list ``path``
    (segmentation/tracking/features selection, ``bfs batch``) MUST route through
    this single function. When the namer and a predictor use different logic
    they silently drift and selected rows stop matching their extracted folders.

    The rule mirrors the extractor exactly:

    - URL inputs (``http(s)://``, ``s3://``, …): parse the filename via
      ``get_path_stem`` and drop a TRAILING ``.ome`` infix — an OME-Zarr served
      over the network extracts to ``{stem}_S{n}`` with ``.ome`` stripped
      (``fused.ome.zarr`` → ``fused``).
    - Local inputs: ``Path.stem`` with the OME infix RETAINED — e.g.
      ``fused.ome.zarr`` → ``fused.ome`` → folder ``fused.ome_S0``.

    Both branches strip only the final suffix, never a mid-name ``.ome`` token
    (``my.ome.experiment.zarr`` keeps ``my.ome.experiment`` either way), so URL
    and local stay symmetric.

    Backslashes are normalized before the local ``Path`` parse so a Windows
    filelist loaded on POSIX (where ``pathlib`` treats ``\\`` as a filename
    character) still resolves to the same stem.
    """
    raw = str(path)
    if is_url_path(raw):
        stem = get_path_stem(raw)
        return stem[: -len(".ome")] if stem.endswith(".ome") else stem
    return Path(raw.replace("\\", "/")).stem


def get_path_name(path: str | Path) -> str:
    """
    Get the filename (with extension) from a path.

    Works with Windows, Unix, and URL paths.
    """
    if not path:
        return ""

    path_str = str(path)

    if is_url_path(path_str):
        parsed = urlparse(path_str)
        path_str = parsed.path

    # Handle both separators
    return path_str.rstrip("/\\").rsplit("/", 1)[-1].rsplit("\\", 1)[-1]


def get_path_parent(path: str | Path) -> str:
    """
    Get the parent directory of a path.

    Works with Windows, Unix, and UNC paths.
    """
    if not path:
        return ""

    path_str = str(path)

    if is_url_path(path_str):
        parsed = urlparse(path_str)
        parent = parsed.path.rsplit("/", 1)[0]
        return f"{parsed.scheme}://{parsed.netloc}{parent}"

    # Normalize to handle mixed separators
    normalized = path_str.replace("\\", "/")

    # Handle UNC paths
    if normalized.startswith("//"):
        parts = normalized.split("/")
        if len(parts) > 4:
            parent = "/".join(parts[:-1])
        else:
            parent = normalized  # Can't go above share level
    else:
        parent = normalized.rsplit("/", 1)[0] if "/" in normalized else ""

    return to_native_path(parent) if parent else ""


def get_path_extension(path: str | Path) -> str:
    """
    Get the file extension (including dot) from a path.

    Examples:
        get_path_extension("/home/user/file.txt") -> ".txt"
        get_path_extension("file.tar.gz") -> ".gz"
    """
    name = get_path_name(path)
    if "." in name:
        return "." + name.rsplit(".", 1)[1]
    return ""


def get_path_extensions(path: str | Path) -> str:
    """
    Get all extensions from a path (for compound extensions).

    Examples:
        get_path_extensions("/home/user/file.tar.gz") -> ".tar.gz"
        get_path_extensions("file.ome.tiff") -> ".ome.tiff"
    """
    name = get_path_name(path)
    stem = name.split(".")[0] if "." in name else name
    if stem != name:
        return name[len(stem) :]
    return ""


# ============================================================================
# Path Construction
# ============================================================================


def join_paths(*parts: str | Path) -> str:
    """
    Join path components in a cross-platform way.

    Handles:
        - Mixed separators
        - UNC paths
        - URL paths (limited support)

    Examples:
        join_paths("C:\\Users", "Documents", "file.txt")
        join_paths("/home/user", "docs/file.txt")
    """
    if not parts:
        return ""

    # Filter out empty parts. A NEW name, not `parts`: rebinding the vararg
    # leaves its declared `str | Path` in force, so every `.replace(a, b)`
    # below resolved to Path.replace (one argument) instead of str.replace.
    str_parts = [str(p) for p in parts if p]
    if not str_parts:
        return ""

    # Check if first part is URL
    if is_url_path(str_parts[0]):
        base = str_parts[0].rstrip("/")
        rest = "/".join(p.strip("/\\").replace("\\", "/") for p in str_parts[1:])
        return f"{base}/{rest}" if rest else base

    # Check if first part is UNC or Windows path
    if is_windows_path(str_parts[0]) or is_unc_path(str_parts[0]):
        if is_windows():
            # Use native Path joining on Windows
            return str(Path(str_parts[0]).joinpath(*str_parts[1:]))
        else:
            # On non-Windows, normalize to forward slashes
            base = str_parts[0].replace("\\", "/").rstrip("/")
            rest = "/".join(p.strip("/\\").replace("\\", "/") for p in str_parts[1:])
            return f"{base}/{rest}" if rest else base

    # Standard path joining
    return str(Path(str_parts[0]).joinpath(*str_parts[1:]))


def path_relative_to(path: str | Path, base: str | Path) -> str:
    """
    Get the relative path from base to path.

    Returns the path relative to base, or the original path if not relative.
    """
    try:
        path_str = normalize_path(path, to_posix=True)
        base_str = normalize_path(base, to_posix=True).rstrip("/")

        if path_str.startswith(base_str):
            relative = path_str[len(base_str) :].lstrip("/")
            return relative if relative else "."

        return Path(path_str).relative_to(base_str).as_posix()
    except (ValueError, TypeError):
        return str(path)


# ============================================================================
# Path Conversion Utilities
# ============================================================================


def path_to_str(path: str | Path | None) -> str:
    """
    Convert a path to string, handling None and empty values.
    """
    if path is None:
        return ""
    return str(path)


def str_to_path(path: str | None) -> Path | None:
    """
    Convert a string to Path, handling None and empty values.
    """
    if not path:
        return None
    return Path(path)


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename by removing/replacing invalid characters.

    Works for Windows, Linux, and Mac.
    """
    # Characters invalid on any platform
    invalid_chars = '<>:"/\\|?*'

    result = filename
    for char in invalid_chars:
        result = result.replace(char, "_")

    # Remove control characters
    result = re.sub(r"[\x00-\x1f\x7f]", "", result)

    # Remove leading/trailing spaces and dots (Windows issue)
    result = result.strip(". ")

    # Ensure not empty
    if not result:
        result = "_"

    return result


# ============================================================================
# Convenience Functions for Common Patterns
# ============================================================================


def ensure_path_exists(path: str | Path) -> Path:
    """
    Ensure a directory path exists, creating it if necessary.

    Returns:
        Path object for the directory

    Raises:
        OSError if directory cannot be created
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def find_files(
    directory: str | Path,
    pattern: str = "*",
    recursive: bool = False,
) -> list[Path]:
    """
    Find files matching a pattern in a directory.

    Args:
        directory: Base directory to search
        pattern: Glob pattern to match
        recursive: Search subdirectories

    Returns:
        List of Path objects for matching files
    """
    matches = safe_glob(
        pattern if not recursive else f"**/{pattern}",
        root_dir=directory,
        recursive=recursive,
    )
    return [Path(m) for m in matches if safe_is_file(m)]


def get_common_path_prefix(paths: Sequence[str | Path]) -> str:
    """
    Find the longest common path prefix among a list of paths.
    """
    if not paths:
        return ""

    if len(paths) == 1:
        return get_path_parent(str(paths[0]))

    # Normalize all paths to POSIX for comparison
    normalized = [normalize_path(p, to_posix=True) for p in paths]

    # Split into components
    split_paths = [p.split("/") for p in normalized]

    # Find common prefix
    common = []
    for components in zip(*split_paths, strict=False):
        if len(set(components)) == 1:
            common.append(components[0])
        else:
            break

    result = "/".join(common)
    return to_native_path(result)


PathStyle = str  # "unc" | "posix" | "preserve"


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
