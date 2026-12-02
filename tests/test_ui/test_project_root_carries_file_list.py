"""Switching project root must not discard the loaded file list.

Reported from a real run: point the app at a new project root and Load Data
comes up empty even though a file list was open. The project's
``processing_parameters.csv`` showed ``input_mode = CSV File of Paths`` with
``file_list_csv`` blank, and Load Data only auto-loads when that value is set.

The cause is ordering: ``reset_project_state()`` clears ``csv_filepath``, and
the very next call read it back to seed the new project's CSV, so it always
saw ``None``.

Which projects keep the open list (only a new folder opened from BFS2's default
folder) is tested in ``test_project_switch_file_list.py``.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest


def _sidebar_source() -> str:
    """The sidebar plus ``_select_project_folder``, which its Browse dialog and "Select This" share."""
    from bfs2.ui.streamlit_app import app

    return inspect.getsource(app.render_sidebar) + inspect.getsource(app._select_project_folder)


def _switch_source() -> str:
    """The one project-switch body both sidebar paths (and Claude's bfs_set_project) run."""
    from bfs2.ui.streamlit_app import project_switch

    return inspect.getsource(project_switch.open_project)


def _statement_lines(source: str, needle: str) -> list[int]:
    """Every line number where ``needle`` appears as code, not in a comment."""
    lines: list[int] = []
    for lineno, line in enumerate(inspect.cleandoc(source).splitlines(), start=1):
        # Strip comments: the explanatory comment above the capture names
        # reset_project_state(), and matching it would invert the apparent order.
        code = line.split("#", 1)[0]
        if needle in code:
            lines.append(lineno)
    return lines


@pytest.mark.unit
def test_both_sidebar_switch_paths_go_through_the_one_switch_function():
    """The typed Project Root input and the folder pickers each open the project the same way.

    The Browse… dialog and "Select This" share ``_select_project_folder``, so the typed path and
    that helper are the two call sites.

    They used to carry two copies of the switch body, checked pairwise here because a fix landed in
    one copy only. Now both call ``open_project``, which the next tests check once.
    """
    source = _sidebar_source()
    assert len(_statement_lines(source, "open_project(")) == 2
    assert _statement_lines(source, "reset_project_state()") == []


@pytest.mark.unit
def test_file_list_is_captured_before_the_project_reset_clears_it():
    """The switch captures csv_filepath before reset_project_state() clears it."""
    source = _switch_source()
    captures = _statement_lines(source, 'get_state("csv_filepath")')
    resets = _statement_lines(source, "reset_project_state()")
    assert len(resets) == 1 and len(captures) == 1, (captures, resets)
    assert captures[0] < resets[0], (
        f"The capture at line {captures[0]} must come BEFORE reset_project_state() at line {resets[0]}, "
        "which clears csv_filepath. Reading it afterwards always yields None."
    )


@pytest.mark.unit
def test_no_project_switch_reads_csv_filepath_after_the_reset():
    """The switch passes the captured file list, never a live get_state(...) read after the reset."""
    tree = ast.parse(_switch_source())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "ensure_project_dir_synced"
    ]
    assert len(calls) == 1
    (keyword,) = [kw for kw in calls[0].keywords if kw.arg == "file_list_csv"]
    assert isinstance(keyword.value, ast.Name) and keyword.value.id == "carried_file_list", (
        "The switch must pass the captured file list to ensure_project_dir_synced. Passing a live "
        "get_state('csv_filepath') there reads None, because the reset just cleared it."
    )


@pytest.mark.unit
def test_ensure_project_dir_synced_persists_the_file_list(tmp_path: Path, monkeypatch):
    """Test that a carried-over file list is actually written to the new CSV."""
    import bfs2.ui.streamlit_app.params as params_mod

    csv_path = params_mod.ensure_project_dir_synced(tmp_path, file_list_csv=r"F:\proj\file_paths_20260805.csv")
    body = Path(csv_path).read_text(encoding="utf-8")
    assert "file_paths_20260805.csv" in body, (
        f"ensure_project_dir_synced must persist file_list_csv into the project's "
        f"processing_parameters.csv; {csv_path} does not contain it. Load Data reads "
        f"that value to restore the open file list."
    )
