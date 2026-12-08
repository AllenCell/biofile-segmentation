"""Unit tests for completed-stage detection against a project's output tree.

A parameters CSV is reused across projects — that is the point of it — so the
stages it names cannot be trusted to describe the project currently selected.
Reusing a CSV against a new output path used to carry the previous project's
completed stages across, and the merged list was written back to the CSV, which
made the false state permanent.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

import bfs2.ui.streamlit_app.state as state_mod


def _run_restore(project: Path, csv_value: str) -> tuple[list[str], dict, list[bool]]:
    """Drive restore_completed_stages_from_disk with a params CSV in hand.

    Returns the detected stages, the params dict, and every ``save`` flag
    set_param was called with. The flag matters: ``save=False`` updates the
    in-memory parameters but never writes the CSV, so a change to
    ``save=False`` would leave the stale value on disk while every assertion
    about ``params`` still passed.
    """
    params = {"stages_completed": csv_value}
    saves: list[bool] = []
    session: dict = {"project_root": str(project)}

    def _set_param(key, value, save=False):
        saves.append(save)
        params[key] = value

    with (
        patch.object(state_mod, "get_state", lambda k, d=None: session.get(k, d)),
        patch.object(state_mod, "set_state", lambda k, v: session.__setitem__(k, v)),
        patch("bfs2.ui.streamlit_app.params.get_params", lambda: params),
        patch("bfs2.ui.streamlit_app.params.get_param", lambda p, k, d="": p.get(k, d)),
        patch("bfs2.ui.streamlit_app.params.set_param", _set_param),
    ):
        return state_mod.restore_completed_stages_from_disk(project), params, saves


@pytest.mark.unit
def test_a_reused_csv_does_not_mark_stages_done_in_an_empty_project(tmp_path):
    """Test that a CSV from another project cannot claim stages for this one."""
    project_b = tmp_path / "project_B"
    project_b.mkdir()  # brand new: nothing has run here

    completed, params, saves = _run_restore(project_b, "preprocessing,segmentation,tracking")

    assert completed == [], f"stale stages inherited from the reused CSV: {completed}"
    assert params["stages_completed"] == "", (
        "the CSV must be cleared, or the false state survives the reset it was meant to get"
    )
    assert saves == [True], f"the clear must be PERSISTED, not just in-memory: save flags {saves}"


@pytest.mark.unit
def test_stages_the_output_tree_corroborates_are_still_reported(tmp_path):
    """Test that the fix does not throw away genuinely completed work."""
    project = tmp_path / "project_A"
    (project / "preprocessed" / "s_S0").mkdir(parents=True)
    (project / "preprocessed" / "s_S0" / "s_C0_T0001.tif").write_bytes(b"")

    completed, params, saves = _run_restore(project, "")

    assert "preprocessing" in completed
    assert "load_data" in completed
    assert "segmentation" not in completed, "nothing segmented here"
    assert "preprocessing" in params["stages_completed"]
    assert saves == [True], f"detection must be persisted: save flags {saves}"


@pytest.mark.unit
def test_the_csv_cannot_add_a_stage_the_tree_does_not_show(tmp_path):
    """Test the mixed case: real preprocessing, CSV also claiming segmentation."""
    project = tmp_path / "project_C"
    (project / "preprocessed" / "s_S0").mkdir(parents=True)
    (project / "preprocessed" / "s_S0" / "s_C0_T0001.tif").write_bytes(b"")

    completed, params, saves = _run_restore(project, "preprocessing,segmentation,tracking")

    assert "preprocessing" in completed
    assert "segmentation" not in completed, "CSV claimed a stage this tree does not corroborate"
    assert "tracking" not in completed
    # The overwritten CSV must name exactly what the tree shows -- not a merge.
    assert params["stages_completed"] == "preprocessing,load_data", params["stages_completed"]
    assert saves == [True]


def _tracked_position(project: Path, folder: str, position: str) -> Path:
    position_dir = project / "tracked" / folder / position
    position_dir.mkdir(parents=True)
    (position_dir / "tracking_data.json").write_text("{}", encoding="utf-8")
    return position_dir


@pytest.mark.unit
def test_tracking_is_detected_where_tracking_writes_it(tmp_path):
    """Tracking writes under tracked/, not segmented/: looked for there, a reopened project was never tracked."""
    assert "tracking" not in state_mod.auto_detect_completed_stages(tmp_path)
    (tmp_path / "tracked" / "nuc_3d_flows_tracked").mkdir(parents=True)  # the folder alone is not output
    assert "tracking" not in state_mod.auto_detect_completed_stages(tmp_path)
    _tracked_position(tmp_path, "nuc_3d_flows_tracked", "plate_S0")
    assert "tracking" in state_mod.auto_detect_completed_stages(tmp_path)


@pytest.mark.unit
def test_tracking_with_a_position_stopped_part_way_is_not_detected_as_done(tmp_path):
    from bfs2.tracking.file_utils import mark_tracking_finished, mark_tracking_started

    _tracked_position(tmp_path, "nuc_3d_flows_tracked", "plate_S0")
    stopped = _tracked_position(tmp_path, "nuc_3d_flows_tracked", "plate_S1")
    mark_tracking_started(stopped)
    assert "tracking" not in state_mod.auto_detect_completed_stages(tmp_path)
    mark_tracking_finished(stopped)
    assert "tracking" in state_mod.auto_detect_completed_stages(tmp_path)


@pytest.mark.unit
def test_structure_tracking_does_not_stand_in_for_nuclei_tracking(tmp_path):
    """tracked/<masks>_<kind>_tracked/ is the structure stage's output."""
    _tracked_position(tmp_path, "Raw_nellie_organelle_tracked", "plate_S0_C2")
    assert "tracking" not in state_mod.auto_detect_completed_stages(tmp_path)
    _tracked_position(tmp_path, "nuc_3d_flows_tracked", "plate_S0")
    assert "tracking" in state_mod.auto_detect_completed_stages(tmp_path)
