"""Pure, framework-free helpers for UI performance / memory remediation.

This module intentionally avoids importing Streamlit (or any heavy UI
dependency) so the logic can be unit-tested in isolation.  The Streamlit
pages import these helpers and wrap them in ``@st.cache_data`` /
``@st.cache_resource`` decorators where caching is required; the *behaviour*
(signatures, eviction order, bounds, discovery) lives here where it can be
exercised directly.

Phase 4 workstream 4B (UI performance / memory).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Hashable
from pathlib import Path
from typing import Any

__all__ = [
    "directory_has_tifs",
    "scan_channel_indices",
    "preview_param_signature",
    "preview_needs_reload",
    "file_table_signature",
    "resolve_stale_selection",
    "lru_put",
    "quick_preview_bounds",
    "export_frame_indices",
    "paginate_dataframe",
    "tiff_layout_signature",
    "dir_mtime_token",
    "discover_mask_sources",
]


# --------------------------------------------------------------------------- #
# Filesystem discovery (U14 / U15 / U18 / U31)
# --------------------------------------------------------------------------- #
def directory_has_tifs(directory: str | Path) -> bool:
    """Return True if ``directory`` (recursively) contains any TIFF file.

    Pure predicate used behind a short-TTL Streamlit cache so the recursive
    ``rglob`` does not run on every rerun (U15).
    """
    base = Path(directory)
    if not base.exists() or not base.is_dir():
        return False
    for pattern in ("*.tif", "*.tiff", "*.TIF", "*.TIFF"):
        if next(base.rglob(pattern), None) is not None:
            return True
    return False


def scan_channel_indices(source_dir: str | Path, channel_re: re.Pattern[str]) -> set[int]:
    """Scan ``source_dir`` for TIFFs and return the set of channel indices.

    ``channel_re`` must capture the channel number in group 1.  Pure
    extraction of the per-directory ``rglob`` scan in ``features._detect_channel_indices``
    so it can be cached on (dir, mtime) (U14).
    """
    base = Path(source_dir)
    found: set[int] = set()
    if not base.exists() or not base.is_dir():
        return found
    for pattern in ("*.tif", "*.tiff", "*.TIF", "*.TIFF"):
        for tif_file in base.rglob(pattern):
            match = channel_re.search(tif_file.name)
            if match:
                found.add(int(match.group(1)))
    return found


def dir_mtime_token(directory: str | Path) -> int:
    """Cheap change-token for a directory: max(mtime_ns) of its direct entries.

    Used as an explicit cache-key argument so an ``@st.cache_data`` wrapper
    re-runs when the directory contents change but is otherwise a cache hit.
    """
    base = Path(directory)
    if not base.exists():
        return 0
    token = 0
    try:
        token = base.stat().st_mtime_ns
        for child in base.iterdir():
            try:
                token = max(token, child.stat().st_mtime_ns)
            except OSError:
                continue
    except OSError:
        return token
    return token


def discover_mask_sources(
    root: str | Path,
    patterns: tuple[str, ...] = ("*.tif", "*.tiff", "*.TIF", "*.TIFF"),
) -> list[str]:
    """Return a sorted list of mask file paths under ``root``.

    Centralised discovery helper (U31) so callers share one cached scan
    instead of each page issuing its own uncached ``rglob``.
    """
    base = Path(root)
    if not base.exists() or not base.is_dir():
        return []
    results: set[str] = set()
    for pattern in patterns:
        for match in base.rglob(pattern):
            if match.is_file():
                results.add(str(match))
    return sorted(results)


# --------------------------------------------------------------------------- #
# Debounce / reload gating (U2 / U24)
# --------------------------------------------------------------------------- #
def preview_param_signature(
    file_path: str,
    timepoint: int,
    channels: Any,
    z: int,
    scene: int,
) -> str:
    """Stable signature for the preview-render parameters.

    Used to debounce auto-reload of full stacks: the preview is only
    regenerated when this signature changes (U2), and the cached PIL image is
    keyed by it (U24).  ``channels`` may be any iterable; it is normalised so
    order does not matter.
    """
    try:
        ch_norm = tuple(sorted(int(c) for c in channels))
    except TypeError:
        ch_norm = (int(channels),)
    payload = f"{file_path}|{int(timepoint)}|{ch_norm}|{int(z)}|{int(scene)}"
    return hashlib.sha1(payload.encode("utf-8"), usedforsecurity=False).hexdigest()


def preview_needs_reload(stored_signature: str | None, current_signature: str) -> bool:
    """True when the preview must be regenerated (signature changed/absent)."""
    return stored_signature != current_signature


# --------------------------------------------------------------------------- #
# File-table signature (U12)
# --------------------------------------------------------------------------- #
def file_table_signature(df: Any) -> str:
    """Signature of the columns that ``_sync_metadata_to_all_files`` reads.

    Lets the (otherwise per-render) sync run only when the file table actually
    changes (U12).  Accepts a pandas DataFrame; missing columns are ignored.
    """
    if df is None:
        return "none"
    relevant = ["path", "scene_index", "scenes", "tp_start", "tp_end", "channels"]
    parts: list[str] = [str(len(df))]
    columns = getattr(df, "columns", [])
    for col in relevant:
        if col in columns:
            try:
                parts.append(f"{col}={list(df[col].astype(str))}")
            except Exception:
                parts.append(f"{col}=?")
    payload = "||".join(parts)
    return hashlib.sha1(payload.encode("utf-8"), usedforsecurity=False).hexdigest()


# --------------------------------------------------------------------------- #
# Stale-selection guard (U27)
# --------------------------------------------------------------------------- #
def resolve_stale_selection(current: Any, options: list[Any]) -> Any:
    """Resolve a selectbox value against the current options.

    Returns ``current`` when it is still valid; otherwise the first option
    (so the widget gets a valid default instead of being left unset), or
    ``None`` when there are no options (U27).
    """
    if not options:
        return None
    if current in options:
        return current
    return options[0]


def coerce_channel_index(value: Any, fallback: int) -> int:
    """Coerce a channel widget value to an int channel index.

    Streamlit hands a selectbox/multiselect value back as the raw *formatted*
    label string whenever that label is no longer one of the widget's current
    options -- which happens on the rerun that loads a file whose channel names
    differ from the previous file's (the browser still submits the old label).
    ``on_change`` callbacks run before the page can validate widget state, so
    they see e.g. ``"0: 488"`` where an int index is expected.

    The channel labels are ``"<idx>: <name>"``, so recover the leading index
    when it is there and fall back to ``fallback`` otherwise.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        head = str(value).split(":", 1)[0].strip()
        return int(head) if head.isdigit() else fallback


# --------------------------------------------------------------------------- #
# Bounded LRU cache (U22 / U4 support)
# --------------------------------------------------------------------------- #
def lru_put(
    cache: dict[Hashable, Any],
    key: Hashable,
    value: Any,
    maxsize: int,
) -> None:
    """Insert ``key`` into an insertion-ordered ``dict`` with LRU eviction.

    ``cache`` is a plain ``dict`` (insertion-ordered on CPython >= 3.7).  The
    most recently inserted/updated key is treated as most-recently-used; once
    the size exceeds ``maxsize`` the oldest entries are evicted.  Used to bound
    the module-level label-free prediction/predictor caches (U22).
    """
    if maxsize <= 0:
        cache.clear()
        return
    # Re-insert to move to the most-recent position.
    cache.pop(key, None)
    cache[key] = value
    while len(cache) > maxsize:
        oldest = next(iter(cache))
        cache.pop(oldest, None)


# --------------------------------------------------------------------------- #
# Quick-preview slider bounds (U26)
# --------------------------------------------------------------------------- #
def quick_preview_bounds(shape: tuple[int, ...] | None) -> dict[str, int]:
    """Derive Z/C/T slider maxima from an image array shape.

    Replaces the hardcoded ``max_value=200`` Z bound (U26).  Interprets the
    shape by ndim using the canonical orderings used elsewhere in the page:

    * 2D -> (Y, X)
    * 3D -> (Z, Y, X)
    * 4D -> (C, Z, Y, X)
    * 5D -> (T, C, Z, Y, X)

    Returns 0-based maxima (count - 1, floored at 0).
    """
    bounds = {"z_max": 0, "c_max": 0, "t_max": 0}
    if not shape:
        return bounds
    ndim = len(shape)
    if ndim == 3:
        bounds["z_max"] = max(0, int(shape[0]) - 1)
    elif ndim == 4:
        bounds["c_max"] = max(0, int(shape[0]) - 1)
        bounds["z_max"] = max(0, int(shape[1]) - 1)
    elif ndim == 5:
        bounds["t_max"] = max(0, int(shape[0]) - 1)
        bounds["c_max"] = max(0, int(shape[1]) - 1)
        bounds["z_max"] = max(0, int(shape[2]) - 1)
    return bounds


# --------------------------------------------------------------------------- #
# Export frame bounds (U6) and pagination (U13)
# --------------------------------------------------------------------------- #
def export_frame_indices(n_timepoints: int, max_frames: int | None) -> list[int]:
    """Return the (capped) frame indices to export.

    Streaming exports must not read every timepoint into memory without
    bound (U6).  When ``max_frames`` is set and smaller than ``n_timepoints``,
    only the first ``max_frames`` indices are returned.
    """
    n = max(0, int(n_timepoints))
    if max_frames is not None and max_frames >= 0:
        n = min(n, int(max_frames))
    return list(range(n))


def paginate_dataframe(df: Any, page: int, page_size: int) -> tuple[Any, int]:
    """Return ``(page_slice, n_pages)`` for a DataFrame.

    Pure pagination math for the editable file table (U13).  ``page`` is
    0-based and clamped into range; ``page_size`` <= 0 disables pagination
    (returns the whole frame as a single page).
    """
    total = len(df)
    if page_size is None or page_size <= 0:
        return df, 1
    n_pages = max(1, (total + page_size - 1) // page_size)
    page = max(0, min(int(page), n_pages - 1))
    start = page * page_size
    end = start + page_size
    return df.iloc[start:end], n_pages


# --------------------------------------------------------------------------- #
# TIFF-folder layout signature (U30)
# --------------------------------------------------------------------------- #
def tiff_layout_signature(
    regex: str | None,
    kind: str | None,
    voxel_xy_um: Any = None,
    voxel_z_um: Any = None,
) -> str:
    """Signature of the TIFF-folder layout params used by metadata extraction.

    ``get_cached_metadata`` previously read these from ``get_params()`` *inside*
    the ``@st.cache_data`` body, so cached results went stale when the layout
    changed but the file path did not (U30).  Passing this signature as an
    explicit cache-key argument fixes the staleness.
    """
    payload = f"{regex or ''}|{kind or ''}|{voxel_xy_um}|{voxel_z_um}"
    return hashlib.sha1(payload.encode("utf-8"), usedforsecurity=False).hexdigest()
