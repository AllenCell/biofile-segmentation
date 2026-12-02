"""
Filter / chart presets and full view configs for the Data Viewer (F12 / F24 / F69).

A *preset* is a JSON-serializable dict. Originally (F12) it captured only the
filter/chart control values; as of F24 a preset is a full, shareable **view
config** that also captures the panel layout. As of F69 each panel entry in
that layout carries its FULL per-panel chart config (type, x, y, color_by,
x_bin, y_bin, classifier) in addition to its grid position/size, so a
configured dashboard round-trips exactly — every panel's own axes, colour, and
binning included — when handed to a collaborator.

Save/Load vs. Export/Import
---------------------------
Two distinct pairs of operations, intentionally kept separate:

* **Save / Load** = *named* presets that **stay inside the project**. They are
  persisted together in a single store at
  ``<project_root>/.data_viewer/presets.json`` (a ``{name: config}`` mapping)
  and picked by name. Use :func:`save_preset` / :func:`load_presets` /
  :func:`delete_preset`; :func:`presets_store_path` returns that store's path so
  the UI can show the user exactly where named presets live.
* **Export / Import** = a **single** view config written to / read from a
  *standalone* ``.json`` file for **sharing** with a collaborator. Exported
  files live under ``<project_root>/.data_viewer/exports/`` (see
  :func:`exports_dir`). Use :func:`export_preset` / :func:`import_preset`.

View-config schema
------------------
A view config is a plain JSON object. Two keys are recognised, both optional so
older (F12) presets that are just a flat dict of controls still round-trip::

    {
      # (a) the panel LAYOUT: an ordered list of panels. Each panel carries its
      #     grid position/size (x, y, w, h) AND its full per-panel chart config.
      #     Older {id, type, x, y, w, h} layout-only entries still load (the
      #     per-panel chart fields are simply absent / defaulted by the app).
      "layout": [
        {
          "i": "p1",             # panel id (the app serializes it as "i")
          "type": "scatter",     # chart type (PANEL_TYPES: chart kinds + "lineage"/"table")
          "x": 0, "y": 0,        # grid position (columns/rows)
          "w": 6, "h": 8,        # grid size (columns/rows)
          # --- F69 per-panel chart config (PER-PANEL, not global). NOTE the
          #     "cfg_" prefix distinguishes the chart AXES from the grid x/y above ---
          "cfg_x": "timepoint",              # this panel's X feature
          "cfg_y": "gpu_volume_um3_C1",      # this panel's Y feature
          "cfg_color_by": "track_id",        # this panel's colour-by column
          "x_bin": {"mode": "none"},                       # X binning
          "y_bin": {"mode": "percentile", "value": 5},     # Y binning
          "cfg_classifier": "my_classifier", # this panel's classifier (precedent)
        },
        {"i": "p2", "type": "lineage", "x": 6, "y": 0, "w": 6, "h": 8},
        ...
      ],
      # (b) GLOBAL filter / control settings (the F12 control values), e.g.
      "filters": {
        "x": "timepoint", "y": ["gpu_volume_um3_C1"], "color": "track_id",
        "tracks": [1, 2, 3], "ranges": {"area": [10.0, 999.0]}, ...
      },
      # Any additional top-level keys are preserved verbatim on round-trip.
    }

Binning sub-config (``x_bin`` / ``y_bin``) is itself a dict
``{"mode": "none"|"percentile"|"absolute", "value": <n quantiles or width>}``;
``{"mode": "none"}`` (or an absent key) means unbinned.

Persistence
-----------
Named presets are stored in a single JSON file at
``<project_root>/.data_viewer/presets.json`` (see :func:`presets_store_path`).
Writes are atomic (write to a temp file in the same directory, then
``os.replace``) and always use LF line endings. A missing or corrupt presets
file is tolerated and treated as an empty preset collection.

Sharing (F24 / F69)
-------------------
:func:`export_preset` writes a single named config to a self-describing JSON
file under ``<project_root>/.data_viewer/exports/`` (see :func:`exports_dir`)
that can be handed to a collaborator; :func:`import_preset` reads such a file
(tolerating malformed input) back into the on-disk presets store under a
sanitized name. The full per-panel chart config travels with the config in
both directions — presets and configs store arbitrary nested dicts verbatim.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from bfs2.utils.path_utils import atomic_replace

__all__ = [
    "EXPORTS_DIRNAME",
    "PRESET_FILE_KIND",
    "PRESETS_DIRNAME",
    "PRESETS_FILENAME",
    "VIEWER_SETTINGS_FILENAME",
    "delete_preset",
    "exports_dir",
    "export_preset",
    "import_preset",
    "load_presets",
    "load_viewer_settings",
    "presets_path",
    "presets_store_path",
    "sanitize_preset_name",
    "save_preset",
    "save_viewer_settings",
    "viewer_settings_path",
]

PRESETS_DIRNAME = ".data_viewer"
PRESETS_FILENAME = "presets.json"
# Per-project viewer settings that are not part of any view, e.g. the view-mode
# override ({"mode": "plate"}) the header's mode Select persists.
VIEWER_SETTINGS_FILENAME = "viewer_settings.json"
# Sub-directory of PRESETS_DIRNAME holding individually-exported, shareable configs.
EXPORTS_DIRNAME = "exports"
# Marker stored in exported files so import can recognise (and unwrap) them.
PRESET_FILE_KIND = "bfs2.data_viewer.preset"

# Characters that must never appear in a preset name (path separators / traversal).
_INVALID_NAME_CHARS = re.compile(r"[\\/]")


def presets_store_path(project_root: str | os.PathLike[str]) -> Path:
    """Return the on-disk path of the named-presets store for ``project_root``.

    This is ``<project_root>/.data_viewer/presets.json`` — the single file in
    which **Save/Load** named presets live (a ``{name: config}`` mapping). The
    app shows this path so the user knows where in-project presets are kept.
    The file is *not* created here; :func:`save_preset` creates it on demand.
    """
    return Path(project_root) / PRESETS_DIRNAME / PRESETS_FILENAME


# Backwards-compatible alias for the named-presets store path.
presets_path = presets_store_path


def exports_dir(project_root: str | os.PathLike[str]) -> Path:
    """Return the directory for individually-exported, shareable preset files.

    This is ``<project_root>/.data_viewer/exports/``. The directory is *not*
    created here; :func:`export_preset` creates it on demand.
    """
    return Path(project_root) / PRESETS_DIRNAME / EXPORTS_DIRNAME


def sanitize_preset_name(name: str) -> str:
    """Validate and normalize a preset name.

    Rejects path separators and path-traversal so a preset name can never be
    used to escape the presets file. Surrounding whitespace is stripped.

    Raises:
        ValueError: if the name is empty/whitespace-only after stripping, or
            contains a path separator (``/`` or ``\\``) or is a path-traversal
            token (``.`` / ``..``).
    """
    if not isinstance(name, str):
        raise ValueError(f"Preset name must be a string, got {type(name).__name__}.")
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Preset name must not be empty or whitespace-only.")
    if _INVALID_NAME_CHARS.search(cleaned):
        raise ValueError(f"Preset name {name!r} must not contain path separators ('/' or '\\').")
    if cleaned in (".", ".."):
        raise ValueError(f"Preset name {name!r} is not allowed (path traversal).")
    return cleaned


def load_presets(project_root: str | os.PathLike[str]) -> dict[str, Any]:
    """Load all presets for ``project_root`` as a ``{name: config}`` mapping.

    A missing or corrupt/unreadable presets file is tolerated and returns an
    empty dict.
    """
    path = presets_path(project_root)
    try:
        text = path.read_text(encoding="utf-8")
    except (FileNotFoundError, NotADirectoryError, OSError):
        return {}
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    # Only keep string-keyed entries (defensive against hand-edited files).
    return {str(k): v for k, v in data.items()}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` as JSON to ``path`` atomically with LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        # not os.replace: on Windows it fails with WinError 5 while a reader has the file open
        atomic_replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def viewer_settings_path(project_root: str | os.PathLike[str]) -> Path:
    """Return ``<project_root>/.data_viewer/viewer_settings.json`` (not created here)."""
    return Path(project_root) / PRESETS_DIRNAME / VIEWER_SETTINGS_FILENAME


def load_viewer_settings(project_root: str | os.PathLike[str]) -> dict[str, Any]:
    """Load the project's viewer settings; a missing, corrupt or non-object file gives ``{}``."""
    try:
        data = json.loads(viewer_settings_path(project_root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): v for k, v in data.items()} if isinstance(data, dict) else {}


def save_viewer_settings(project_root: str | os.PathLike[str], settings: dict[str, Any]) -> Path | None:
    """Write the project's viewer settings atomically (LF) and return the path.

    Empty ``settings`` delete the file instead (returning ``None``), so clearing the
    last override (the mode Select back on Auto) leaves no settings file behind.
    """
    path = viewer_settings_path(project_root)
    if not settings:
        path.unlink(missing_ok=True)
        return None
    _atomic_write_json(path, dict(settings))
    return path


def save_preset(project_root: str | os.PathLike[str], name: str, config: dict[str, Any]) -> str:
    """Save (or overwrite) a named preset and return the sanitized name.

    ``config`` is the JSON-serializable dict of current filter/chart control
    values. An existing preset with the same name is overwritten. The presets
    file is created (with parent dirs) if absent.
    """
    safe_name = sanitize_preset_name(name)
    if not isinstance(config, dict):
        raise ValueError(f"Preset config must be a dict, got {type(config).__name__}.")
    presets = load_presets(project_root)
    presets[safe_name] = config
    _atomic_write_json(presets_path(project_root), presets)
    return safe_name


def delete_preset(project_root: str | os.PathLike[str], name: str) -> bool:
    """Delete a named preset.

    Returns ``True`` if a preset was removed, ``False`` if no preset by that
    name existed. The name is sanitized first.
    """
    safe_name = sanitize_preset_name(name)
    presets = load_presets(project_root)
    if safe_name not in presets:
        return False
    del presets[safe_name]
    _atomic_write_json(presets_path(project_root), presets)
    return True


def _safe_filename(name: str) -> str:
    """Turn a (sanitized) preset name into a filesystem-safe file stem.

    The name is already free of path separators; this additionally replaces any
    character that is not alphanumeric, dash, underscore or dot with ``_`` so
    the exported file name is portable across platforms.
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "preset"


def export_preset(project_root: str | os.PathLike[str], name: str) -> Path:
    """Export a single named preset to a shareable JSON file and return its path.

    The file is written under ``<project_root>/.data_viewer/exports/`` as
    ``<safe-name>.json`` and is self-describing: a small wrapper records the
    preset ``name`` and the full view ``config`` so :func:`import_preset` can
    recover both. The write is atomic and uses LF line endings.

    Raises:
        ValueError: if the name is invalid (see :func:`sanitize_preset_name`).
        KeyError: if no preset by that name exists for ``project_root``.
    """
    safe_name = sanitize_preset_name(name)
    presets = load_presets(project_root)
    if safe_name not in presets:
        raise KeyError(f"No preset named {safe_name!r} to export.")
    payload: dict[str, Any] = {
        "kind": PRESET_FILE_KIND,
        "version": 1,
        "name": safe_name,
        "config": presets[safe_name],
    }
    out_path = exports_dir(project_root) / f"{_safe_filename(safe_name)}.json"
    _atomic_write_json(out_path, payload)
    return out_path


def import_preset(project_root: str | os.PathLike[str], path: str | os.PathLike[str]) -> str:
    """Import a preset from an exported JSON file into the presets store.

    Accepts either a wrapped file written by :func:`export_preset` (``{"kind",
    "name", "config"}``) or a bare config object (treated as the config, named
    after the file stem). The stored name is always sanitized. The imported
    preset is saved into ``<project_root>/.data_viewer/presets.json`` (creating
    or overwriting an entry by that name) and the stored name is returned.

    A malformed file (missing, unreadable, not JSON, or not a JSON object) is
    tolerated by raising a clear :class:`ValueError` rather than a low-level
    exception, so callers (UI upload handlers) can surface one message.

    Raises:
        ValueError: if the file cannot be read or does not contain a usable
            JSON object.
    """
    src = Path(path)
    try:
        text = src.read_text(encoding="utf-8")
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError, OSError) as exc:
        raise ValueError(f"Could not read preset file {src}: {exc}") from exc
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Preset file {src} is not valid JSON.") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Preset file {src} must contain a JSON object, got {type(data).__name__}.")

    if data.get("kind") == PRESET_FILE_KIND and isinstance(data.get("config"), dict):
        config = data["config"]
        raw_name = data.get("name") or src.stem
    else:
        # Bare config object: use the whole dict as the config, name it after the file.
        config = data
        raw_name = src.stem

    try:
        safe_name = sanitize_preset_name(str(raw_name))
    except ValueError:
        # A bad embedded/stem name shouldn't sink an otherwise-valid config.
        safe_name = _safe_filename(str(raw_name))
        safe_name = sanitize_preset_name(safe_name)

    return save_preset(project_root, safe_name, config)
