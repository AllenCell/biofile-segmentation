"""The standalone Run Structure Segmentation button: its input folder and its background job.

Its private source->folder map lacked every "+ Attenuation" option, so
"Black Ref + Attenuation + Denoised" silently fell back to ``Raw_Crop``. The scene loop
runs as the ``structure_segmentation`` background job, so leaving the page does not stop it.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest


@pytest.mark.unit
def test_run_structure_segmentation_action_attenuation_source_resolves_folder(tmp_path, monkeypatch):
    from bfs2.ui.streamlit_app.pages import segment

    scene = tmp_path / "preprocessed" / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop" / "S0"
    scene.mkdir(parents=True)
    (tmp_path / "preprocessed" / "Raw_Crop" / "S0").mkdir(parents=True)
    params = {
        "seg_structure_input_source": "Black Ref + Attenuation + Denoised",
        "seg_structure_channels": "0",
        "crop_enabled": "true",
        "seg_structure_model": "megaseg",
    }
    monkeypatch.setattr(segment, "get_params", lambda: params)
    monkeypatch.setattr(segment, "get_state", lambda key, default=None: str(tmp_path))
    fake_st = MagicMock()
    fake_st.error.side_effect = pytest.fail
    monkeypatch.setattr(segment, "st", fake_st)

    seen: list = []

    def fake_batch(*, structure_input_dir, **_kwargs):
        seen.append(structure_input_dir)
        return {"processed": 1, "failed": 0}

    import bfs2.segmentation.structure_segmentation as structure_segmentation

    monkeypatch.setattr(structure_segmentation, "run_structure_segmentation_batch", fake_batch)
    started: list = []
    monkeypatch.setattr(segment, "start_or_attach", _run_job_inline(started))

    segment.run_structure_segmentation_action(params)

    assert seen == [scene]
    assert started == [(segment.STRUCTURE_JOB, {"processed": 1, "failed": 0})]


def _run_job_inline(started: list):
    """A ``start_or_attach`` stand-in that runs the job's target on this thread."""
    from bfs2.ui.streamlit_app.background_jobs import JobState

    def _start_or_attach(stage, project_root, target, **_kwargs):
        job = JobState(key=stage, stage=stage, project_root=project_root)
        started.append((stage, target(job)))
        return job

    return _start_or_attach


def _job():
    from bfs2.ui.streamlit_app.background_jobs import JobState

    return JobState(key="k", stage="structure_segmentation", project_root=Path("."))


def _worker_kwargs(tmp_path):
    return {
        "project_root": tmp_path,
        "method": "subcellseg",
        "channels": [1],
        "params": {},
        "gpu_devices": [0],
        "slots": 1,
        "use_gpu": False,
        "megaseg_model_path": "models/megaseg",
    }


@pytest.mark.unit
def test_structure_worker_logs_a_failed_scene_and_goes_on(tmp_path, monkeypatch):
    from bfs2.segmentation import structure_segmentation
    from bfs2.ui.streamlit_app.pages import segment

    def fake_batch(*, structure_input_dir, **_kwargs):
        if structure_input_dir.name == "S0":
            raise RuntimeError("no weights")
        return {"processed": 3, "failed": 1}

    monkeypatch.setattr(structure_segmentation, "run_structure_segmentation_batch", fake_batch)
    scenes = [(tmp_path / "S0", [tmp_path / "out"], "p/S0"), (tmp_path / "S1", [tmp_path / "out"], "p/S1")]
    job = _job()

    result = segment._structure_segmentation_worker(job, scenes, **_worker_kwargs(tmp_path))

    assert result == {"processed": 3, "failed": 2}
    assert (job.completed, job.total) == (2, 2)
    assert any(m.level == "warning" and "Failed: p/S0: no weights" in m.text for m in job.messages())


@pytest.mark.unit
def test_structure_job_in_which_every_scene_failed_ends_failed(tmp_path, monkeypatch):
    from bfs2.segmentation import structure_segmentation
    from bfs2.ui.streamlit_app import background_jobs
    from bfs2.ui.streamlit_app.pages import segment

    def fake_batch(**_kwargs):
        raise RuntimeError("no weights")

    monkeypatch.setattr(structure_segmentation, "run_structure_segmentation_batch", fake_batch)
    scenes = [(tmp_path / "S0", [tmp_path / "out"], "p/S0")]
    job = _job()

    background_jobs._run(
        job, lambda j: segment._structure_segmentation_worker(j, scenes, **_worker_kwargs(tmp_path)), ()
    )

    assert job.status == "failed" and "all 1 item(s) failed" in job.error


@pytest.mark.unit
def test_segmentation_action_refuses_while_structure_segmentation_runs(tmp_path, monkeypatch):
    # The Pipeline page calls run_segmentation_action directly, past the Segment page's button guard.
    from bfs2.ui.streamlit_app.pages import segment

    monkeypatch.setattr(segment, "get_state", lambda key, default=None: str(tmp_path))
    monkeypatch.setattr(segment, "active_job", lambda stage, root: object() if stage == segment.STRUCTURE_JOB else None)
    monkeypatch.setattr(segment, "start_or_attach", lambda *a, **k: pytest.fail("must not start"))
    fake_st = MagicMock()
    monkeypatch.setattr(segment, "st", fake_st)
    import bfs2.ui.streamlit_app.widget_collectors as collectors

    monkeypatch.setattr(collectors, "collect_segment_widgets", lambda: pytest.fail("must not save widgets"))

    segment.run_segmentation_action({})

    assert "Structure segmentation is running" in fake_st.warning.call_args.args[0]


@pytest.mark.unit
def test_structure_worker_stops_between_scenes(tmp_path, monkeypatch):
    from bfs2.segmentation import structure_segmentation
    from bfs2.ui.streamlit_app.pages import segment
    from bfs2.utils.stop_flag import request_stop

    ran: list = []

    def fake_batch(*, structure_input_dir, **_kwargs):
        ran.append(structure_input_dir.name)
        request_stop(tmp_path)  # Stop Processing pressed while S0 runs
        return {"processed": 1, "failed": 0}

    monkeypatch.setattr(structure_segmentation, "run_structure_segmentation_batch", fake_batch)
    scenes = [(tmp_path / f"S{i}", [tmp_path / "out"], f"p/S{i}") for i in range(3)]

    result = segment._structure_segmentation_worker(_job(), scenes, **_worker_kwargs(tmp_path))

    assert ran == ["S0"] and result == {"processed": 1, "failed": 0, "stopped": True}


@pytest.mark.unit
def test_structure_action_refuses_while_segmentation_runs(tmp_path, monkeypatch):
    # Both would run on the same GPUs: the button must not start a second job beside Cellpose.
    from bfs2.ui.streamlit_app.pages import segment

    (tmp_path / "preprocessed" / "Raw" / "S0").mkdir(parents=True)
    params = {"seg_structure_channels": "0", "seg_structure_model": "subcellseg"}
    monkeypatch.setattr(segment, "get_params", lambda: params)
    monkeypatch.setattr(segment, "get_state", lambda key, default=None: str(tmp_path))
    monkeypatch.setattr(segment, "active_job", lambda stage, root: object() if stage == "segmentation" else None)
    monkeypatch.setattr(segment, "start_or_attach", lambda *a, **k: pytest.fail("must not start"))
    fake_st = MagicMock()
    monkeypatch.setattr(segment, "st", fake_st)

    segment.run_structure_segmentation_action(params)

    assert "Segmentation is running" in fake_st.warning.call_args.args[0]


@pytest.mark.unit
def test_structure_job_is_listed_on_the_segment_page():
    from bfs2.ui.streamlit_app.pages import segment
    from bfs2.ui.streamlit_app.stage_jobs import JOB_PAGES

    assert JOB_PAGES[segment.STRUCTURE_JOB] == ("segmentation", "Structure segmentation")
