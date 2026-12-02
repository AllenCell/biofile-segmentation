"""Open another project folder in this session: the one path the sidebar and the assistant both use.

Typing a Project Root, pressing Browse's "Select This", and Claude's ``bfs_set_project`` all
end here, so a project opened by Claude is set up exactly like one the user picked: the
last-project file, the project's params CSV (created with defaults if new), the cleared
per-project state and the completed stages read from disk.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from .params import FALLBACK_PROJECT_ROOT, ensure_project_dir_synced, init_params, set_param
from .state import get_state, reset_project_state, restore_completed_stages_from_disk, save_last_project_root, set_state


def file_list_to_carry(file_list: str | None, previous_root: str, project_root: str) -> str | None:
    """Return the session's open file list if the project at ``project_root`` keeps it, else None.

    The open list is the previous project's input (Load Data keeps every list in that project's
    ``paths_csv/``), so it goes along only when no project was chosen yet -- data loaded in BFS2's
    default folder, the project picked after -- and only into a folder without a parameters file,
    as ``bfs_set_project`` moves it; a folder with one opens as it was saved. A list kept in the
    default folder is copied into the new project, so the project never points into another folder.
    """
    if not file_list:
        return None
    # imported here, like every other app use of the assistant: a project switch must not depend on it
    from bfs2.ui.assistant.project import PARAMS_RELPATH, carry_file_list, project_unchosen

    if (Path(project_root) / PARAMS_RELPATH).is_file() or not project_unchosen(previous_root):
        return None
    copied = carry_file_list(file_list, Path(previous_root.strip() or FALLBACK_PROJECT_ROOT), Path(project_root))
    if copied is not None:
        return copied
    return file_list if Path(file_list).is_file() else None


def open_project(project_root: str) -> None:
    """Make ``project_root`` this session's project (the caller reruns or renders next)."""
    previous_root = str(get_state("project_root", "") or "")
    set_state("project_root", project_root)
    save_last_project_root(project_root)
    st.session_state.pop("_missing_last_project_root", None)
    # Capture the loaded file list BEFORE reset_project_state() clears csv_filepath. Reading
    # it afterwards always yields None, so the new project's CSV was written with an empty
    # file_list_csv and Load Data -- which only auto-loads when that value is set -- came up
    # blank even though a file list was open a moment earlier.
    carried_file_list = file_list_to_carry(get_state("csv_filepath"), previous_root, project_root)
    reset_project_state()
    # Ensure the new project's CSV exists and has the correct project_root BEFORE
    # init_params() reads it, so a stale project_root row in a copied CSV cannot mislead the app.
    ensure_project_dir_synced(project_root, file_list_csv=carried_file_list)
    init_params()
    set_param("project_root", project_root, save=True)
    restore_completed_stages_from_disk(project_root)


__all__ = ["file_list_to_carry", "open_project"]
