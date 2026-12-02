"""Segment page: the scene loop runs as a background job the page observes.

Regression for the silent stop on a 465-position job (Sept 2026): every stall
followed a browser page load by a few minutes and landed on the first
``st.progress``/``st.caption`` write after the in-flight scene finished. The
loop now runs on a job thread with no ``st.*`` calls, so a reload only loses
the progress widget; the page re-attaches and applies the completion side
effects itself.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from bfs2.ui.streamlit_app import background_jobs as bj  # noqa: E402
from bfs2.ui.streamlit_app.pages import segment  # noqa: E402


def _job(tmp_path: Path) -> bj.JobState:
    return bj.JobState(key="k", stage="segmentation", project_root=tmp_path)


def _items(n: int, tmp_path: Path) -> list[tuple]:
    return [
        (f"scene{i}", i, tmp_path / f"scene{i}_C0_T0001.tif", None, None, tmp_path / f"scene{i}", tmp_path / "out")
        for i in range(n)
    ]


def _process_ok(file_idx, nuc, cyto, struct, pp, sod):
    return (file_idx, nuc.name, True, 10 + file_idx, "")


def _process_fail_odd(file_idx, nuc, cyto, struct, pp, sod):
    if file_idx % 2:
        return (file_idx, nuc.name, False, 0, "boom")
    return (file_idx, nuc.name, True, 5, "")


@pytest.mark.unit
class TestRunSegmentationWorkItems:
    def test_sequential_reports_progress_and_counts(self, tmp_path):
        job = _job(tmp_path)
        processed, objects, failed, stopped = segment._run_segmentation_work_items(
            job, _items(3, tmp_path), _process_ok, 1, should_stop=lambda: False
        )
        assert (processed, objects, failed, stopped) == (3, 33, [], False)
        assert job.completed == 3
        assert job.current.startswith("Processed 3/3")
        assert [m.level for m in job.messages()] == ["info"] * 3

    def test_failures_are_collected_not_raised(self, tmp_path):
        job = _job(tmp_path)
        processed, objects, failed, stopped = segment._run_segmentation_work_items(
            job, _items(4, tmp_path), _process_fail_odd, 1, should_stop=lambda: False
        )
        assert (processed, objects, stopped) == (2, 10, False)
        assert failed == [("scene1/scene1_C0_T0001.tif", "boom"), ("scene3/scene3_C0_T0001.tif", "boom")]
        assert [m.level for m in job.messages() if m.level == "warning"] == ["warning", "warning"]
        assert job.completed == 4  # failures count as done for the progress bar

    def test_sequential_stop_is_honoured_between_items(self, tmp_path):
        job = _job(tmp_path)
        calls: list[int] = []

        def process(file_idx, *a):
            calls.append(file_idx)
            return (file_idx, "f", True, 1, "")

        processed, _, _, stopped = segment._run_segmentation_work_items(
            job, _items(5, tmp_path), process, 1, should_stop=lambda: len(calls) >= 2
        )
        assert stopped is True
        assert calls == [0, 1]
        assert processed == 2

    def test_parallel_path_uses_the_pool_and_reports_every_item(self, tmp_path):
        job = _job(tmp_path)
        processed, objects, failed, stopped = segment._run_segmentation_work_items(
            job, _items(6, tmp_path), _process_ok, 3, should_stop=lambda: False
        )
        assert (processed, failed, stopped) == (6, [], False)
        assert objects == sum(10 + i for i in range(6))
        assert job.completed == 6

    def test_parallel_stop_cancels_pending_items(self, tmp_path):
        """Two workers, four items: item 0 finishes first and trips the stop;
        item 1 is in flight and finishes; items 2 and 3 never start."""
        import threading

        job = _job(tmp_path)
        gates = [threading.Event() for _ in range(4)]
        started: list[int] = []

        def process(file_idx, *a):
            started.append(file_idx)
            gates[file_idx].wait(5)
            return (file_idx, "f", True, 1, "")

        gates[0].set()
        # Items 1 (in flight) and 2 (possibly handed to the worker item 0
        # freed) are released only once the coordinator has reached its stop
        # check, so the cancellation of the pending future for item 3 always
        # precedes any worker becoming free.
        stop_checked = threading.Event()

        def should_stop() -> bool:
            stop_checked.set()
            return True

        def release_after_stop() -> None:
            stop_checked.wait(5)
            gates[1].set()
            gates[2].set()

        threading.Thread(target=release_after_stop, daemon=True).start()
        processed, _, _, stopped = segment._run_segmentation_work_items(
            job, _items(4, tmp_path), process, 2, should_stop=should_stop
        )
        assert stopped is True
        assert 3 not in started
        assert processed == len(started)


@pytest.mark.unit
class TestSegmentationOnComplete:
    def _finished(self, tmp_path, status="completed", **result):
        job = _job(tmp_path)
        job.on_complete = segment._segmentation_on_complete
        job._finish(
            status, result={"seg_output_folder": "Seg_3d_flows", "failed_scenes": [], "total_objects": 5, **result}
        )
        return job

    def test_applied_exactly_once_through_stage_jobs(self, tmp_path, monkeypatch):
        from bfs2.ui.streamlit_app import stage_jobs

        calls: list[tuple] = []
        monkeypatch.setattr(segment, "set_param", lambda k, v: calls.append(("param", k, v)))
        monkeypatch.setattr(segment, "set_state", lambda k, v: calls.append(("state", k, v)))
        monkeypatch.setattr(segment, "add_completed_stage", lambda s: calls.append(("stage", s)))
        job = self._finished(tmp_path)
        assert stage_jobs.apply_completion(job) is True
        assert stage_jobs.apply_completion(job) is False
        assert calls == [
            ("param", "seg_output_folder", "Seg_3d_flows"),
            ("state", "seg_output_folder", "Seg_3d_flows"),
            ("stage", "segmentation"),
        ]

    def test_all_scenes_failed_does_not_mark_stage_complete(self, tmp_path, monkeypatch):
        calls: list = []
        monkeypatch.setattr(segment, "add_completed_stage", lambda s: calls.append(s))
        job = self._finished(tmp_path, failed_scenes=[("s", "e")], total_objects=0)
        segment._segmentation_on_complete(job)
        assert calls == []

    def test_stopped_run_does_not_mark_stage_complete(self, tmp_path, monkeypatch):
        calls: list = []
        monkeypatch.setattr(segment, "add_completed_stage", lambda s: calls.append(s))
        job = self._finished(tmp_path, status="stopped")
        segment._segmentation_on_complete(job)
        assert calls == []


@pytest.mark.unit
def test_script_control_exceptions_cover_both_stop_and_rerun():
    from streamlit.runtime.scriptrunner_utils.exceptions import RerunException, StopException

    from bfs2.ui.streamlit_app.script_control import SCRIPT_CONTROL_EXCEPTIONS, is_rerun

    assert isinstance(StopException(), SCRIPT_CONTROL_EXCEPTIONS)
    assert isinstance(RerunException(None), SCRIPT_CONTROL_EXCEPTIONS)
    assert not issubclass(SCRIPT_CONTROL_EXCEPTIONS[0], Exception)
    assert is_rerun(RerunException(None)) and not is_rerun(StopException())
