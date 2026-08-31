"""Switching project root must not discard the loaded file list.

Reported from a real run: point the app at a new project root and Load Data
comes up empty even though a file list was open. The project's
``processing_parameters.csv`` showed ``input_mode = CSV File of Paths`` with
``file_list_csv`` blank, and Load Data only auto-loads when that value is set.

The cause is ordering: ``reset_project_state()`` clears ``csv_filepath``, and
the very next call read it back to seed the new project's CSV, so it always
saw ``None``.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest


def _sidebar_source() -> str:
    from bfs2.ui.streamlit_app import app

    return inspect.getsource(app.render_sidebar)


def _statement_lines(source: str, needle: str) -> list[int]:
    """Every line number where ``needle`` appears as code, not in a comment.

    All occurrences, not just the first: the sidebar has two project-switch
    paths (typed input and Browse "Select This") and each must be checked on its
    own. Recording only the first occurrence let the typed path satisfy the
    assertion for both, so a regression in the browse path would pass unnoticed.
    """
    lines: list[int] = []
    for lineno, line in enumerate(inspect.cleandoc(source).splitlines(), start=1):
        # Strip comments: the explanatory comment above the capture names
        # reset_project_state(), and matching it would invert the apparent order.
        code = line.split("#", 1)[0]
        if needle in code:
            lines.append(lineno)
    return lines


@pytest.mark.unit
def test_file_list_is_captured_before_the_project_reset_clears_it():
    """Test that BOTH project-switch paths capture csv_filepath before the reset.

    The sidebar switches project root in two places -- the typed Project Root
    input and the Browse "Select This" button -- and each clears project state.
    Both are checked, pairwise, so a regression in either one fails.
    """
    source = _sidebar_source()
    captures = _statement_lines(source, 'carried_file_list = get_state("csv_filepath")')
    resets = _statement_lines(source, "reset_project_state()")

    assert len(resets) == 2, (
        f"Expected exactly two project-switch paths calling reset_project_state() "
        f"(typed input and Browse 'Select This'); found {len(resets)} at lines "
        f"{resets}. If a path was added or removed, this test must be updated to "
        f"cover it -- an unchecked switch path is how the original bug shipped."
    )
    assert len(captures) == len(resets), (
        f"Every project-switch path must capture the open file list before "
        f"resetting: found {len(captures)} captures at {captures} for "
        f"{len(resets)} resets at {resets}. A path without one writes an empty "
        f"file_list_csv into the new project's CSV and Load Data comes up blank."
    )
    for index, (capture, reset) in enumerate(zip(captures, resets, strict=True)):
        assert capture < reset, (
            f"Switch path {index + 1}: the capture at line {capture} must come "
            f"BEFORE reset_project_state() at line {reset}, which clears "
            f"csv_filepath. Reading it afterwards always yields None."
        )


@pytest.mark.unit
def test_no_project_switch_reads_csv_filepath_after_the_reset():
    """Test that neither project-switch path re-reads csv_filepath post-reset.

    The 'Create Project Dir' button also calls ensure_project_dir_synced, but it
    is not preceded by a reset, so reading the live value there is correct. Only
    the two switch paths must use the captured value.
    """
    source = inspect.cleandoc(_sidebar_source())
    tree = ast.parse("if True:\n" + "\n".join("    " + ln for ln in source.splitlines()[1:]))

    offenders: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if getattr(node.func, "id", None) != "ensure_project_dir_synced":
            continue
        for kw in node.keywords:
            if kw.arg != "file_list_csv":
                continue
            # A live get_state(...) call is only acceptable where no reset precedes it.
            if isinstance(kw.value, ast.Call) and getattr(kw.value.func, "id", "") == "get_state":
                offenders.append(node.lineno)

    carried = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if getattr(node.func, "id", None) != "ensure_project_dir_synced":
            continue
        for kw in node.keywords:
            if kw.arg == "file_list_csv" and isinstance(kw.value, ast.Name):
                if kw.value.id == "carried_file_list":
                    carried += 1

    assert carried == 2, (
        f"Both project-switch paths must pass the captured file list to "
        f"ensure_project_dir_synced; found {carried} doing so. Passing a live "
        f"get_state('csv_filepath') there reads None, because the reset just "
        f"cleared it."
    )
    assert len(offenders) <= 1, (
        f"At most one ensure_project_dir_synced call (the Create Project Dir button, "
        f"which has no preceding reset) may read csv_filepath live; found "
        f"{len(offenders)} at lines {offenders}. The project-switch paths must pass "
        f"the value captured before reset_project_state()."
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
