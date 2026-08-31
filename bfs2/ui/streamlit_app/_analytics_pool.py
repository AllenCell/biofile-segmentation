"""Pure helpers for pooling registered runs into a single training DataFrame.

Extracted from the Streamlit classification page so the logic is testable
without Streamlit/dask/etc. imports.
"""

from __future__ import annotations

from typing import Any


def safe_multiselect_default(options: list[str], default: list[str] | None) -> list[str]:
    """Filter a multiselect default to entries present in options.

    Preserves original order. Guards against Streamlit's InvalidOptionValue
    crash when catalog state is stale.
    """
    if not default:
        return []
    option_set = set(options)
    return [d for d in default if d in option_set]


def prune_stale_selection(key: str, options: list[str]) -> None:
    """Drop a stored selectbox value that is no longer among ``options``.

    Streamlit restores ``st.session_state[key]`` before rendering and raises
    InvalidOptionValue if it is not in the current options. File-backed pickers
    hit this whenever a file is deleted, renamed or written by another run
    between reruns — the page then crashes on load rather than falling back.

    Deletes the key instead of overwriting it, so the widget re-seeds from its
    own default rather than being pinned to a value the caller guessed.
    """
    import streamlit as st

    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]


def open_global_catalog() -> tuple[Any | None, str | None]:
    """Return (catalog, error_message). catalog is None on failure."""
    try:
        from bfs2.analytics.catalog import HAS_DUCKDB, FeatureCatalog
    except ImportError as e:
        return None, (
            "Analytics module is unavailable. Install BFS2 analytics dependencies "
            "(`pip install duckdb`) and verify PYTHONPATH includes bfs2. "
            f"Import error: {e}"
        )

    if not HAS_DUCKDB:
        return None, "DuckDB not installed. Install with: pip install duckdb"

    try:
        return FeatureCatalog.from_global(), None
    except Exception as e:
        return None, (
            "Failed to open the global feature catalog. Verify the catalog directory "
            "(explicit path, CSV analytics_catalog_dir, BFS2_CATALOG_DIR env var, or "
            "~/.bfs2/catalog) exists and is writable, then retry. "
            f"Error: {e}"
        )


def load_pooled_features(catalog: Any, run_ids: list[str], union_mode: str = "by_name"):
    """Pool features from selected runs into a single DataFrame.

    Returns a DataFrame containing the union of the runs' rows with a
    synthetic ``_run_id`` column identifying the source run.
    """
    rel = catalog.get_all_features(run_ids, union_mode=union_mode)
    return rel.df() if hasattr(rel, "df") else rel
