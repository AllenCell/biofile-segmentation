"""Structure masks are still made when every Cellpose file of a run is skipped.

Structure segmentation (Nellie, MegaSeg, SubCellSeg) has no skip check of its own and only runs as
the last step of a segmentation job. With "Skip if exists" on and every Cellpose mask present, no
job started, so structure masks that were missing (structure turned on later, or a run stopped
before it reached them) were never made, and the stage was reported as having nothing left to do.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import bfs2
from bfs2.segmentation.structure_segmentation import structure_masks_missing, structure_output_dirs

pytestmark = pytest.mark.unit


def _scene(tmp_path: Path, channels=(1, 2), timepoints=(1, 2)) -> Path:
    scene = tmp_path / "preprocessed" / "Raw" / "plate_S0"
    scene.mkdir(parents=True)
    for channel in channels:
        for timepoint in timepoints:
            (scene / f"plate_S0_C{channel}_T{timepoint:04d}.tif").touch()
    return scene


def _write_masks(scene: Path, method: str, channel: int, timepoints) -> None:
    for kind, folder in structure_output_dirs(scene, method).items():
        folder.mkdir(parents=True, exist_ok=True)
        for timepoint in timepoints:
            (folder / f"plate_S0_C{channel}_T{timepoint:04d}_{kind}_masks.tif").touch()


def test_structure_masks_missing_counts_one_mask_per_input_file_and_kind(tmp_path):
    scene = _scene(tmp_path)
    assert structure_masks_missing(scene, "megaseg", [2]) == 2  # two timepoints, one kind
    assert structure_masks_missing(scene, "nellie", [2]) == 4  # organelle and branch masks
    assert structure_masks_missing(scene, "megaseg", [1, 2]) == 4
    assert structure_masks_missing(scene, "megaseg", [7]) == 0  # no input for that channel: nothing to make

    _write_masks(scene, "megaseg", 2, (1,))
    assert structure_masks_missing(scene, "megaseg", [2]) == 1
    _write_masks(scene, "megaseg", 2, (2,))
    assert structure_masks_missing(scene, "megaseg", [2]) == 0
    assert structure_masks_missing(scene, "megaseg", [1, 2]) == 2  # channel 1 still has none
    assert structure_masks_missing(scene, "nellie", [2]) == 4  # another engine's masks do not count


def test_structure_masks_missing_looks_where_the_engine_writes(tmp_path):
    """The names and folders the check expects are the ones the batch itself reports for a scene."""
    scene = _scene(tmp_path, channels=(2,), timepoints=(1,))
    _write_masks(scene, "nellie", 2, (1,))
    organelle = (
        tmp_path / "segmented" / "Raw_nellie_organelle" / "plate_S0" / "plate_S0_C2_T0001_nellie_organelle_masks.tif"
    )
    branch = tmp_path / "segmented" / "Raw_nellie_branch" / "plate_S0" / "plate_S0_C2_T0001_nellie_branch_masks.tif"
    assert organelle.is_file() and branch.is_file()
    assert structure_masks_missing(scene, "nellie", [2]) == 0
    branch.unlink()
    assert structure_masks_missing(scene, "nellie", [2]) == 1


def _action() -> ast.FunctionDef:
    page = Path(bfs2.__file__).parent / "ui" / "streamlit_app" / "pages" / "segment.py"
    tree = ast.parse(page.read_text(encoding="utf-8"))
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run_segmentation_action")


def test_the_page_reports_nothing_left_to_do_only_when_no_structure_masks_are_missing():
    """The binding, not a mention: "nothing to segment" stands under ``if not structure_jobs``, and
    ``structure_jobs`` was narrowed just before it to the scenes ``structure_masks_missing`` names."""
    action = _action()
    (skip,) = [
        node
        for node in ast.walk(action)
        if isinstance(node, ast.If)
        and any(isinstance(s, ast.Expr) and "note_stage_skipped('segmentation')" in ast.unparse(s) for s in node.body)
    ]
    assert ast.unparse(skip.test) == "not structure_jobs"
    assert isinstance(skip.body[-1], ast.Return)

    (branch,) = [node for node in ast.walk(action) if isinstance(node, ast.If) and skip in node.body]
    assert ast.unparse(branch.test) == "not all_work_items"
    before = branch.body[: branch.body.index(skip)]
    narrowed = [
        ast.unparse(node)
        for statement in before
        for node in ast.walk(statement)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "structure_jobs"
    ]
    assert any(
        "structure_masks_missing(scene_dir, seg_structure_model, structure_channels)" in text for text in narrowed
    )
    # And the job is started after that branch: the scenes kept are the ones the job below runs.
    later = action.body[action.body.index(branch) + 1 :]
    assert any("start_or_attach(" in ast.unparse(statement) for statement in later)


def test_the_job_without_cellpose_files_loads_no_cellpose_model_and_fails_unless_every_structure_mask_was_made():
    action = _action()
    (worker,) = [
        n for n in ast.walk(action) if isinstance(n, ast.FunctionDef) and n.name == "_segmentation_worker_body"
    ]
    (preload,) = [
        node
        for node in ast.walk(worker)
        if isinstance(node, ast.If) and any("_preload_model_cache(" in ast.unparse(s) for s in node.body)
    ]
    assert ast.unparse(preload.test) == "all_work_items"
    (failure,) = [
        node
        for node in ast.walk(worker)
        if isinstance(node, ast.If)
        and any(isinstance(s, ast.Raise) for s in node.body)
        and "structure_masks" in ast.unparse(node.test)
    ]
    # Any structure failure fails a job that had only structure masks to make: reporting it done
    # would leave the scene that failed without its masks and the stage marked complete.
    assert ast.unparse(failure.test) == (
        "not all_work_items and (not stopped) and (structure_failures or not structure_masks)"
    )
    counted = [
        ast.unparse(node)
        for node in ast.walk(worker)
        if isinstance(node, ast.AugAssign) and ast.unparse(node.target) == "structure_failures"
    ]
    assert sorted(counted) == ["structure_failures += 1", "structure_failures += _sres['failed']"]


def test_the_summary_of_a_job_that_only_made_structure_masks_says_so(monkeypatch):
    from bfs2.ui.streamlit_app.pages import segment

    def _summary(result: dict) -> str:
        fake_st = MagicMock()
        monkeypatch.setattr(segment, "st", fake_st)
        segment._render_segmentation_summary(SimpleNamespace(status="completed", result=result))
        return fake_st.success.call_args.args[0]

    only_structure = {"num_files": 0, "num_scenes": 2, "total_objects": 0, "structure_masks": 6, "notes": []}
    assert _summary(only_structure) == (
        "Structure segmentation complete: 6 mask(s). Every Cellpose file was skipped because its masks exist."
    )
    with_cellpose = {"num_files": 4, "num_scenes": 2, "total_objects": 120, "structure_masks": 6, "notes": []}
    assert _summary(with_cellpose) == "Segmentation complete! Found 120 total objects across 2 scene(s)"
