"""
Tests for run_logger.py - RunLogger singleton and tracking methods.
"""

from __future__ import annotations

import json
import threading

import pytest

from bfs2.utils.run_logger import FileRunInfo, RunLog, RunLogger, StepRunInfo


@pytest.fixture(autouse=True)
def reset_run_logger():
    """Reset the RunLogger singleton state between tests."""
    logger = RunLogger()
    logger._current_run = None
    logger._log_dir = None
    yield
    logger._current_run = None
    logger._log_dir = None


@pytest.mark.unit
class TestFileRunInfo:
    """Tests for FileRunInfo dataclass lifecycle methods."""

    def test_start_sets_status_running(self):
        """Test that start() sets status to running."""
        f = FileRunInfo(filename="foo.tif")
        f.start()
        assert f.status == "running"
        assert f.start_time > 0

    def test_complete_sets_status_and_duration(self):
        """Test that complete() sets status completed and calculates duration."""
        f = FileRunInfo(filename="foo.tif")
        f.start()
        f.complete({"key": "val"})
        assert f.status == "completed"
        assert f.duration_seconds >= 0
        assert f.metadata == {"key": "val"}

    def test_fail_sets_status_and_error(self):
        """Test that fail() sets status failed with error message."""
        f = FileRunInfo(filename="foo.tif")
        f.start()
        f.fail("disk full")
        assert f.status == "failed"
        assert f.error_message == "disk full"
        assert f.duration_seconds >= 0


@pytest.mark.unit
class TestStepRunInfo:
    """Tests for StepRunInfo dataclass lifecycle methods."""

    def test_add_file_run_returns_file_run_info(self):
        """Test that add_file_run creates and returns a FileRunInfo."""
        step = StepRunInfo(step_name="segmentation")
        fr = step.add_file_run("img.tif")
        assert isinstance(fr, FileRunInfo)
        assert fr.filename == "img.tif"
        assert len(step.file_runs) == 1

    def test_complete_step_sets_status(self):
        """Test that complete() sets step status to completed."""
        step = StepRunInfo(step_name="segmentation")
        step.start()
        step.complete({"n_cells": 42})
        assert step.status == "completed"
        assert step.metadata.get("n_cells") == 42
        assert step.duration_seconds >= 0

    def test_fail_step_sets_error(self):
        """Test that fail() records error message."""
        step = StepRunInfo(step_name="segmentation")
        step.start()
        step.fail("OOM")
        assert step.status == "failed"
        assert step.error_message == "OOM"

    def test_get_average_file_time_no_files(self):
        """Test that get_average_file_time returns 0 when no files processed."""
        step = StepRunInfo(step_name="segmentation")
        assert step.get_average_file_time() == 0.0


@pytest.mark.unit
class TestRunLog:
    """Tests for RunLog dataclass."""

    def test_add_step_and_retrieve(self):
        """Test that add_step creates and get_step retrieves it."""
        from datetime import datetime

        run = RunLog(
            run_id="r1",
            analysis_id="a1",
            start_time=datetime.now().isoformat(),
        )
        step = run.add_step("denoise")
        assert step.step_name == "denoise"
        retrieved = run.get_step("denoise")
        assert retrieved is step

    def test_get_step_missing_returns_none(self):
        """Test that get_step returns None for unknown step name."""
        from datetime import datetime

        run = RunLog(run_id="r1", analysis_id="a1", start_time=datetime.now().isoformat())
        assert run.get_step("nonexistent") is None

    def test_to_dict_includes_steps(self):
        """Test that to_dict serialises steps correctly."""
        from datetime import datetime

        run = RunLog(run_id="r1", analysis_id="a1", start_time=datetime.now().isoformat())
        run.add_step("track")
        d = run.to_dict()
        assert "steps" in d
        assert d["steps"][0]["step_name"] == "track"

    def test_complete_sets_status(self):
        """Test that RunLog.complete() marks status completed."""
        from datetime import datetime

        run = RunLog(run_id="r1", analysis_id="a1", start_time=datetime.now().isoformat())
        run.complete()
        assert run.status == "completed"
        assert run.total_duration_seconds >= 0

    def test_fail_sets_status_and_error(self):
        """Test that RunLog.fail() marks status failed with message."""
        from datetime import datetime

        run = RunLog(run_id="r1", analysis_id="a1", start_time=datetime.now().isoformat())
        run.fail("pipeline crash")
        assert run.status == "failed"
        assert run.error_message == "pipeline crash"


@pytest.mark.unit
class TestRunLoggerMethods:
    """Tests for RunLogger tracking methods."""

    def test_start_run_creates_run_log(self, tmp_path):
        """Test that start_run initialises _current_run and _log_dir."""
        rl = RunLogger()
        run = rl.start_run(
            run_id="run1",
            analysis_id="exp_001",
            output_dir=tmp_path,
            input_file="sample_S0.tif",
        )
        assert run.run_id == "run1"
        assert rl._current_run is run
        assert rl._log_dir is not None
        assert rl.has_active_run()

    def test_start_step_returns_step(self, tmp_path):
        """Test that start_step creates and returns a StepRunInfo."""
        rl = RunLogger()
        rl.start_run(run_id="r", analysis_id="a", output_dir=tmp_path)
        step = rl.start_step("segmentation")
        assert step is not None
        assert step.step_name == "segmentation"
        assert step.status == "running"

    def test_complete_step_updates_status(self, tmp_path):
        """Test that complete_step marks the step as completed."""
        rl = RunLogger()
        rl.start_run(run_id="r", analysis_id="a", output_dir=tmp_path)
        rl.start_step("tracking")
        rl.complete_step("tracking", {"matches": 5})
        step = rl._current_run.get_step("tracking")
        assert step.status == "completed"
        assert step.metadata.get("matches") == 5

    def test_fail_step_updates_status(self, tmp_path):
        """Test that fail_step marks the step as failed."""
        rl = RunLogger()
        rl.start_run(run_id="r", analysis_id="a", output_dir=tmp_path)
        rl.start_step("features")
        rl.fail_step("features", "GPU OOM")
        step = rl._current_run.get_step("features")
        assert step.status == "failed"
        assert step.error_message == "GPU OOM"

    def test_start_file_returns_file_run(self, tmp_path):
        """Test that start_file creates a FileRunInfo when step exists."""
        rl = RunLogger()
        rl.start_run(run_id="r", analysis_id="a", output_dir=tmp_path)
        rl.start_step("segmentation")
        fr = rl.start_file("segmentation", "img001.tif")
        assert fr is not None
        assert fr.filename == "img001.tif"
        assert fr.status == "running"

    def test_start_file_missing_step_returns_none(self, tmp_path):
        """Test that start_file returns None when step does not exist."""
        rl = RunLogger()
        rl.start_run(run_id="r", analysis_id="a", output_dir=tmp_path)
        result = rl.start_file("nonexistent_step", "img.tif")
        assert result is None

    def test_complete_file_marks_completed(self, tmp_path):
        """Test that complete_file marks the correct file as completed."""
        rl = RunLogger()
        rl.start_run(run_id="r", analysis_id="a", output_dir=tmp_path)
        rl.start_step("segmentation")
        rl.start_file("segmentation", "img001.tif")
        rl.complete_file("segmentation", "img001.tif", {"n_cells": 10})
        step = rl._current_run.get_step("segmentation")
        assert step.file_runs[0].status == "completed"
        assert step.file_runs[0].metadata.get("n_cells") == 10

    def test_fail_file_marks_failed(self, tmp_path):
        """Test that fail_file marks the correct file as failed."""
        rl = RunLogger()
        rl.start_run(run_id="r", analysis_id="a", output_dir=tmp_path)
        rl.start_step("segmentation")
        rl.start_file("segmentation", "bad.tif")
        rl.fail_file("segmentation", "bad.tif", "read error")
        step = rl._current_run.get_step("segmentation")
        assert step.file_runs[0].status == "failed"
        assert step.file_runs[0].error_message == "read error"

    def test_complete_run_sets_status(self, tmp_path):
        """Test that complete_run marks run as completed."""
        rl = RunLogger()
        rl.start_run(run_id="r", analysis_id="a", output_dir=tmp_path)
        rl.complete_run()
        assert rl._current_run.status == "completed"

    def test_fail_run_sets_status(self, tmp_path):
        """Test that fail_run marks run as failed."""
        rl = RunLogger()
        rl.start_run(run_id="r", analysis_id="a", output_dir=tmp_path)
        rl.fail_run("fatal error")
        assert rl._current_run.status == "failed"
        assert rl._current_run.error_message == "fatal error"

    def test_save_log_writes_json_file(self, tmp_path):
        """Test that _save_log persists run data as JSON."""
        rl = RunLogger()
        rl.start_run(run_id="r", analysis_id="a", output_dir=tmp_path)
        rl.start_step("denoise")
        rl.complete_step("denoise")
        rl.complete_run()

        log_files = list(rl._log_dir.glob("timing*.json"))
        assert len(log_files) == 1
        data = json.loads(log_files[0].read_text())
        assert data["run_id"] == "r"

    def test_methods_noop_without_active_run(self):
        """Test that all state-mutating methods are no-ops when no run is active."""
        rl = RunLogger()
        # These should not raise when _current_run is None
        assert rl.start_step("x") is None
        rl.complete_step("x")
        rl.fail_step("x", "err")
        assert rl.start_file("x", "f.tif") is None
        rl.complete_file("x", "f.tif")
        rl.fail_file("x", "f.tif", "err")
        rl.complete_run()
        rl.fail_run("err")

    def test_start_file_thread_safety(self, tmp_path):
        """Test that start_file is thread-safe under concurrent calls."""
        rl = RunLogger()
        rl.start_run(run_id="r", analysis_id="a", output_dir=tmp_path)
        rl.start_step("segmentation")

        results = []
        errors = []

        def add_file(name):
            try:
                fr = rl.start_file("segmentation", name)
                results.append(fr)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=add_file, args=(f"img{i}.tif",)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert len(results) == 20
        step = rl._current_run.get_step("segmentation")
        assert len(step.file_runs) == 20

    def test_scene_name_extracted_from_input_file(self, tmp_path):
        """Test that scene name is derived from input_file stem."""
        rl = RunLogger()
        rl.start_run(
            run_id="r",
            analysis_id="a",
            output_dir=tmp_path,
            input_file="experiment_S2.tif",
        )
        assert "experiment_S2" in str(rl._log_dir)

    def test_timepoint_tag_in_log_filename(self, tmp_path):
        """Test that _T tag from input_file appears in log filenames."""
        rl = RunLogger()
        rl.start_run(
            run_id="r",
            analysis_id="a",
            output_dir=tmp_path,
            input_file="sample_S0_T3.tif",
        )
        rl.complete_run()
        log_files = list(rl._log_dir.glob("timing_T3_*.json"))
        assert len(log_files) == 1


@pytest.mark.unit
def test_find_project_root_survives_unreadable_ancestor(tmp_path, monkeypatch):
    """Walking up an output dir on a Windows drive can reach the drive root whose
    listing includes locked system files (DumpStack.log.tmp / $RECYCLE.BIN). The
    resulting PermissionError must not crash the project-root search (regression)."""
    import pathlib

    from bfs2.utils.run_logger import _find_project_root

    out = tmp_path / "proj" / "3500008771"
    out.mkdir(parents=True)

    def boom(self):
        raise PermissionError(f"[Errno 13] Permission denied: '{self}/DumpStack.log.tmp'")

    monkeypatch.setattr(pathlib.Path, "iterdir", boom)
    # Must not raise; with no discoverable marker it falls back to the output dir.
    assert _find_project_root(out) == out


@pytest.mark.unit
def test_find_project_root_survives_unreadable_is_dir(tmp_path, monkeypatch):
    """The configs/ probe uses Path.is_dir(), which can ALSO raise PermissionError
    on an unreadable ancestor — it must be guarded too, not just iterdir()."""
    import pathlib

    from bfs2.utils.run_logger import _find_project_root

    out = tmp_path / "proj" / "3500008771"
    out.mkdir(parents=True)

    def boom(self):
        raise PermissionError(f"[Errno 13] Permission denied: '{self}'")

    monkeypatch.setattr(pathlib.Path, "is_dir", boom)
    assert _find_project_root(out) == out  # must not raise
