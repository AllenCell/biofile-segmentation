"""An action with nothing left to do says so; one that turns its inputs down returns without a word.

A pipeline run tells the two apart by that word (``run_full_pipeline``): both return early without
starting a job, and the stage's marker from an earlier run used to let both pass. The skip marks
nothing: whether the stage is complete stays what its marker says, as before. Parsed, not grepped:
the call must stand in the same block as the skip message, ahead of its ``return``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import bfs2

pytestmark = pytest.mark.unit

PAGES = Path(bfs2.__file__).parent / "ui" / "streamlit_app" / "pages"


def _blocks_showing(module: str, action: str, text: str) -> list[list[ast.stmt]]:
    """The statement blocks of ``action`` that show a message containing ``text``."""
    tree = ast.parse((PAGES / module).read_text(encoding="utf-8"))
    function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == action)
    found = []
    for node in ast.walk(function):
        for body in (getattr(node, "body", None), getattr(node, "orelse", None)):
            if not isinstance(body, list):
                continue
            for statement in body:
                shown = isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                if shown and text in ast.unparse(statement.value):
                    found.append(body)
    return found


def _calls(block: list[ast.stmt]) -> list[str]:
    return [ast.unparse(s.value) for s in block if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)]


@pytest.mark.parametrize(
    "module,action,text,stage",
    [
        ("segment.py", "run_segmentation_action", "were skipped because their output exists", "segmentation"),
        ("features.py", "run_features_action", "already have feature outputs", "features"),
        ("track.py", "run_tracking_action", "Tracking output exists", "tracking"),
    ],
)
def test_a_skip_of_everything_says_so_before_it_returns_and_marks_nothing(module, action, text, stage):
    (block,) = _blocks_showing(module, action, text)
    calls = _calls(block)
    assert f"note_stage_skipped('{stage}')" in calls
    assert isinstance(block[-1], ast.Return)
    assert not [call for call in calls if call.startswith("add_completed_stage(")]


@pytest.mark.parametrize(
    "module,action,text",
    [
        ("segment.py", "run_segmentation_action", "No segmentation inputs found"),
        ("segment.py", "run_segmentation_action", "No channels configured for segmentation"),
        ("features.py", "run_features_action", "No rows are marked selected"),
        ("features.py", "run_features_action", "No preprocessing output found"),
        ("track.py", "run_tracking_action", "No rows are marked selected"),
    ],
)
def test_a_refusal_returns_without_a_word(module, action, text):
    blocks = _blocks_showing(module, action, text)
    assert blocks
    for block in blocks:
        assert not [c for c in _calls(block) if c.startswith(("note_stage_skipped(", "add_completed_stage("))]
