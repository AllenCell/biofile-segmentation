"""
Parameter management for BFS2 Streamlit UI.

Handles loading, saving, and updating processing_parameters.csv files.
This is the single source of truth for all pipeline parameters.

The pure-CSV helpers (``load_params_csv``, ``save_params_csv``,
``migrate_params_csv``, …) live in :mod:`bfs2.config.params_io` so that
``bfs2.api`` and ``bfs2.cli`` can use them without importing through
``bfs2.ui``. They are re-exported here unchanged for back-compat.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import streamlit as st

from bfs2.config.params_io import (
    DEFAULT_PARAMS,
    PARAMS_COLUMNS,
    ensure_default_params,
    get_param,
    load_params_csv,
    migrate_params_csv,
    save_params_csv,
    update_params_in_csv,
)

# Re-exported names — pages and tests import these from this module.
__all__ = [
    "DEFAULT_PARAMS",
    "PARAMS_COLUMNS",
    "batch_update_params",
    "ensure_default_params",
    "ensure_project_dir_synced",
    "get_cached_params_csv_path",
    "get_param",
    "get_params",
    "get_params_csv_path",
    "get_params_project_root",
    "init_params",
    "load_params_csv",
    "load_params_csv_simple",
    "migrate_params_csv",
    "project_root_changed",
    "reload_params_from_csv",
    "save_params_csv",
    "save_params_csv_simple",
    "set_param",
    "update_params_in_csv",
]

logger = logging.getLogger(__name__)


def get_params_csv_path() -> Path:
    """Get the current params CSV path based on current project_root.

    WARNING: This reads project_root dynamically from session state.
    For save operations, prefer get_cached_params_csv_path() to avoid
    saving to wrong location if project_root changed.
    """
    project_root = Path(st.session_state.get("project_root", "project"))
    return project_root / "configs" / "processing_parameters.csv"


def get_cached_params_csv_path() -> Path:
    """Get the cached params CSV path from when params were initialized.

    Use this for save operations to ensure consistency even if project_root
    changes during the session.
    """
    if "params_csv_path" in st.session_state:
        return Path(st.session_state["params_csv_path"])
    # Fallback to dynamic path if not cached yet
    return get_params_csv_path()


def get_params_project_root() -> Path:
    """Get the project root that was active when params were initialized."""
    if "params_project_root" in st.session_state:
        return Path(st.session_state["params_project_root"])
    return Path(st.session_state.get("project_root", "project"))


def project_root_changed() -> bool:
    """Check if project_root has changed since params were initialized."""
    if "params_project_root" not in st.session_state:
        return False
    current = Path(st.session_state.get("project_root", "project"))
    cached = Path(st.session_state["params_project_root"])
    return current != cached


def init_params() -> dict[str, str]:
    """Initialize parameters from CSV or defaults."""
    csv_path = get_params_csv_path()
    project_root = Path(st.session_state.get("project_root", "project"))
    ensure_default_params(csv_path)
    # Same healing the sidebar Load button runs: a CSV carrying a legacy display
    # label (post_zarr_format "v3") otherwise reaches the widget unmatched, which
    # falls back to its first option and silently converts as v2. A failed
    # migration must not keep the project from opening; the CSV is loaded as is.
    try:
        migrate_params_csv(csv_path)
    except Exception:  # noqa: BLE001 - reported, then the unmigrated CSV is used
        logger.exception("Parameter CSV migration failed for %s; loading it unmigrated", csv_path)
    params = load_params_csv(csv_path)

    st.session_state["params"] = params
    st.session_state["params_csv_path"] = csv_path
    st.session_state["params_project_root"] = str(project_root)
    st.session_state["_params_widget_reload_required"] = True
    # Pause widget on_change writes for the upcoming render: spurious callbacks
    # fired during the post-reload re-render must not overwrite the freshly
    # loaded CSV. Cleared at the end of app.main().
    st.session_state["_widget_callbacks_paused"] = True
    return params


def ensure_project_dir_synced(
    project_root: str | Path,
    *,
    file_list_csv: str | Path | None = None,
) -> Path:
    """Ensure the project's processing_parameters.csv exists and reflects the
    current project_root (and optionally file_list_csv).

    Mirrors the "Create Project Dir" sidebar button so callers don't have to
    click it manually. Idempotent: safe to invoke on every project_root or
    file-list change. Returns the CSV path.
    """
    project_path = Path(project_root)
    configs_path = project_path / "configs"
    configs_path.mkdir(parents=True, exist_ok=True)
    csv_path = configs_path / "processing_parameters.csv"
    ensure_default_params(csv_path)
    updates: dict[str, str] = {"project_root": str(project_root)}
    if file_list_csv is not None:
        updates["file_list_csv"] = str(file_list_csv)
    update_params_in_csv(csv_path, updates, stage_hint="io")
    return csv_path


def get_params() -> dict[str, str]:
    """Get current parameters from session state."""
    if "params" not in st.session_state or project_root_changed():
        return init_params()
    return st.session_state["params"]


def reload_params_from_csv() -> dict[str, str]:
    """Force reload parameters from CSV file, updating session state.

    Reads the *cached* path — the same file ``set_param`` / ``batch_update_params``
    write to. The stage actions call this right after saving their widgets, so
    reading the project-root-derived path instead would re-read a different file
    whenever the two diverge (an imported params CSV, or debug auto-reload), and
    silently discard everything the page had just saved. A genuine project switch
    still re-initialises, which is what re-points the cached path.
    """
    if project_root_changed():
        return init_params()
    csv_path = get_cached_params_csv_path()
    project_root = Path(st.session_state.get("project_root", "project"))
    params = load_params_csv(csv_path)
    st.session_state["params"] = params
    st.session_state["params_csv_path"] = csv_path
    st.session_state["params_project_root"] = str(project_root)
    st.session_state["_params_widget_reload_required"] = True
    # Pause widget on_change writes for the upcoming render — see init_params.
    st.session_state["_widget_callbacks_paused"] = True
    return params


def set_param(name: str, value: Any, save: bool = True) -> None:
    """Set a parameter value and optionally save to CSV."""
    params = get_params()
    str_value = str(value)
    params[name] = str_value
    st.session_state["params"] = params

    # Keep the top-level session_state mirror in sync for non-widget keys.
    # Widget collectors (collect_preprocess_widgets, etc.) read from
    # st.session_state[name] which is only hydrated once by the global sync.
    # Without this update, collectors read stale values and overwrite the
    # correct params dict value during batch_update_params.
    # Only update string-valued mirrors (set by sync_widget_state_from_params).
    # Skip bool/int/float keys which are widget-owned.
    # try/except catches string-keyed widgets (selectbox, text_input) that
    # Streamlit also stores as strings but still owns after rendering.
    if name in st.session_state and name != "params":
        existing = st.session_state[name]
        if isinstance(existing, str):
            try:
                st.session_state[name] = str_value
            except Exception:
                pass  # Widget owns this key in the current run

    if save:
        csv_path = get_cached_params_csv_path()
        update_params_in_csv(csv_path, {name: str_value})


def batch_update_params(updates: dict[str, Any], save: bool = True, backup: bool = False) -> dict[str, str]:
    """Update multiple parameters atomically.

    This function collects all widget values and saves them in a single CSV write,
    avoiding race conditions from per-widget saves. Use this before running any
    processing action to ensure all widget values are persisted.

    Args:
        updates: Dictionary mapping parameter names to values.
        save: If True, write to CSV file. If False, only update session_state.
        backup: If True, create a timestamped backup of the params CSV.

    Returns:
        Updated params dictionary.
    """
    params = get_params()

    # Convert all values to strings appropriately
    for key, value in updates.items():
        if isinstance(value, bool):
            params[key] = str(value).lower()
        elif isinstance(value, list):
            params[key] = ",".join(str(v) for v in value)
        elif value is None:
            params[key] = ""
        else:
            params[key] = str(value)

    st.session_state["params"] = params
    # Do not force a global CSV -> widget resync for ordinary batch writes.
    # Callers that intentionally loaded a different params file should use
    # init_params()/reload_params_from_csv()/load_params_csv_simple(), which do
    # request a full widget reload.

    if save:
        csv_path = get_cached_params_csv_path()
        # Single CSV write with all updates — reuse already-converted params values
        string_updates = {}
        for k, v in updates.items():
            if isinstance(v, bool):
                string_updates[k] = str(v).lower()
            elif isinstance(v, list):
                string_updates[k] = ",".join(str(item) for item in v)
            elif v is None:
                string_updates[k] = ""
            else:
                string_updates[k] = str(v)
        update_params_in_csv(csv_path, string_updates, backup=backup)

    return params


# Convenience wrappers for app.py sidebar
def load_params_csv_simple(csv_path: str | Path) -> dict[str, str]:
    """Load parameters from CSV and store in session state.

    Also runs migration to update old defaults (e.g., skip_if_exists -> True).
    """
    path = Path(csv_path)
    # Run migration to update old defaults before loading
    if path.exists():
        migrate_params_csv(path)
    params = load_params_csv(path)
    st.session_state["params"] = params
    st.session_state["params_csv_path"] = path
    st.session_state["_params_widget_reload_required"] = True
    # Pause widget on_change writes for the upcoming render — see init_params.
    st.session_state["_widget_callbacks_paused"] = True
    return params


def save_params_csv_simple(csv_path: str | Path | None = None) -> None:
    """Save current params dict to CSV.

    The params dict is maintained by set_param() — every widget change calls
    set_param which updates the dict.  This function simply writes it to disk
    in DEFAULT_PARAMS order.  No session_state merge is needed because
    set_param already keeps the dict current.
    """
    if csv_path is None:
        # The cached path, like every other write — see reload_params_from_csv.
        csv_path = get_cached_params_csv_path()
    else:
        csv_path = Path(csv_path)

    params = get_params()

    # Save in DEFAULT_PARAMS order ONLY - no custom params appended
    params_rows = []
    for param_def in DEFAULT_PARAMS:
        name = param_def["Parameter"]
        params_rows.append(
            {
                "Parameter": name,
                "Value": params.get(name, param_def.get("Value", "")),
                "Stage": param_def.get("Stage", "general"),
                "Description": param_def.get("Description", ""),
            }
        )

    # Preserve plugin_* parameter rows (written by plugin UI via set_param).
    # These must survive re-saves so CLI headless mode can read them.
    default_keys = {p["Parameter"] for p in DEFAULT_PARAMS}
    for key, value in sorted(params.items()):
        if key.startswith("plugin_") and key not in default_keys:
            params_rows.append(
                {
                    "Parameter": key,
                    "Value": value,
                    "Stage": "plugins",
                    "Description": "",
                }
            )

    st.session_state["params"] = params
    save_params_csv(csv_path, params_rows)
