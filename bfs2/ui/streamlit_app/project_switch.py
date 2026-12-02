"""Open another project folder in this session: the one path the sidebar and the assistant both use.

Typing a Project Root, pressing Browse's "Select This", and Claude's ``bfs_set_project`` all
end here, so a project opened by Claude is set up exactly like one the user picked: the
last-project file, the project's params CSV (created with defaults if new), the cleared
per-project state and the completed stages read from disk.
"""

from __future__ import annotations

import streamlit as st

from .params import ensure_project_dir_synced, init_params, set_param
from .state import get_state, reset_project_state, restore_completed_stages_from_disk, save_last_project_root, set_state


def open_project(project_root: str) -> None:
    """Make ``project_root`` this session's project (the caller reruns or renders next)."""
    set_state("project_root", project_root)
    save_last_project_root(project_root)
    st.session_state.pop("_missing_last_project_root", None)
    # Capture the loaded file list BEFORE reset_project_state() clears csv_filepath. Reading
    # it afterwards always yields None, so the new project's CSV was written with an empty
    # file_list_csv and Load Data -- which only auto-loads when that value is set -- came up
    # blank even though a file list was open a moment earlier.
    carried_file_list = get_state("csv_filepath")
    reset_project_state()
    # Ensure the new project's CSV exists and has the correct project_root BEFORE
    # init_params() reads it, so a stale project_root row in a copied CSV cannot mislead the app.
    ensure_project_dir_synced(project_root, file_list_csv=carried_file_list)
    init_params()
    set_param("project_root", project_root, save=True)
    restore_completed_stages_from_disk(project_root)


__all__ = ["open_project"]
