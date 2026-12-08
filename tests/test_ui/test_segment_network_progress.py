"""Segment job panel: the text keeps moving through the network passes of one volume.

Regression for a one-scene, one-timepoint run (Dec 2026). The only counter was items done, 0/1 until
the end, and the panel's text stood at "nuclei: Cellpose 3D inference" for the 12 minutes the two
networks took, so the page read as hung while the job worked. The worker now mirrors how many tiles
are through each network into ``job.current``.
"""

from __future__ import annotations

import ast
import inspect
import logging
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from bfs2.segmentation import network_progress  # noqa: E402
from bfs2.segmentation.network_progress import NetworkProgress  # noqa: E402
from bfs2.ui.streamlit_app import background_jobs as bj  # noqa: E402
from bfs2.ui.streamlit_app import stage_jobs  # noqa: E402
from bfs2.ui.streamlit_app.pages import segment  # noqa: E402
from tests.test_ui.test_segment_job_navigation import _PanelSt  # noqa: E402

pytestmark = pytest.mark.unit

FILE = "Segmenting S0/a_C0_T0001.tif"


def _job(tmp_path: Path) -> bj.JobState:
    job = bj.JobState(key="k", stage="segmentation", project_root=tmp_path)
    job.update(total=1, completed=0, current=FILE)
    return job


@pytest.fixture(autouse=True)
def _no_listener_left_behind():
    yield
    with network_progress._listeners_lock:
        network_progress._listeners.clear()


class TestNetworkStatusText:
    def test_one_compartment_names_its_share_of_tiles(self):
        assert segment.network_status_text([NetworkProgress("nuclei", 1824, 5876)]) == (
            "nuclei: network 31% (1,824 of 5,876 tiles)"
        )

    def test_nuclei_and_cells_in_parallel_are_each_reported_nuclei_first(self):
        runs = [NetworkProgress("cells", 705, 5876), NetworkProgress("nuclei", 1824, 5876)]
        assert segment.network_status_text(runs) == (
            "nuclei: network 31% (1,824 of 5,876 tiles); cells: network 11% (705 of 5,876 tiles)"
        )

    def test_a_network_that_is_through_is_building_its_masks(self):
        """Flow following runs for a minute or more after the last tile: "100%" would read as finished."""
        runs = [NetworkProgress("nuclei", 5876, 5876), NetworkProgress("cells", 5600, 5876)]
        assert segment.network_status_text(runs) == (
            "nuclei: building masks; cells: network 95% (5,600 of 5,876 tiles)"
        )

    def test_parallel_timepoints_of_one_compartment_are_added_up(self):
        runs = [
            NetworkProgress("nuclei", 100, 400),
            NetworkProgress("nuclei", 300, 400),
            NetworkProgress("nuclei", 4, 4),
        ]
        assert segment.network_status_text(runs) == "nuclei: network 50% (400 of 800 tiles, 2 volumes)"

    def test_nothing_in_flight_is_an_empty_line(self):
        assert segment.network_status_text([]) == ""


class TestMirrorNetworkProgress:
    def test_progress_follows_the_file_and_replaces_the_milestone(self, tmp_path):
        job = _job(tmp_path)
        mirror = segment._SegmentationPhaseMirror(job)
        mirror.emit(
            logging.LogRecord(
                "bfs2.segmentation.x", logging.INFO, __file__, 1, "Running nuclei segmentation", None, None
            )
        )
        assert job.current == f"{FILE} — nuclei: Cellpose 3D inference"
        key = object()
        mirror.network_progress(key, NetworkProgress("nuclei", 0, 5876))
        assert job.current == f"{FILE} — nuclei: network 0% (0 of 5,876 tiles)"
        mirror.network_progress(key, NetworkProgress("nuclei", 1824, 5876))
        assert job.current == f"{FILE} — nuclei: network 31% (1,824 of 5,876 tiles)"

    def test_two_evaluations_share_the_line_and_each_leaves_it_when_it_ends(self, tmp_path):
        job = _job(tmp_path)
        mirror = segment._SegmentationPhaseMirror(job)
        nuclei, cells = object(), object()
        mirror.network_progress(nuclei, NetworkProgress("nuclei", 5876, 5876))
        mirror.network_progress(cells, NetworkProgress("cells", 2938, 5876))
        assert job.current == f"{FILE} — nuclei: building masks; cells: network 50% (2,938 of 5,876 tiles)"
        mirror.network_progress(nuclei, None)
        assert job.current == f"{FILE} — cells: network 50% (2,938 of 5,876 tiles)"
        mirror.network_progress(cells, None)
        assert job.current == FILE, "nothing in flight: the file alone, until the next milestone"

    def test_an_evaluation_that_reported_no_network_pass_leaves_the_milestone_on_show(self, tmp_path):
        """Cellpose's own tile grid (``seg_tile_grid`` = cellpose) runs no tracker; its scope still ends."""
        job = _job(tmp_path)
        job.update(current=f"{FILE} — nuclei: Cellpose 3D inference")
        segment._SegmentationPhaseMirror(job).network_progress(object(), None)
        assert job.current == f"{FILE} — nuclei: Cellpose 3D inference"

    def test_a_report_counts_as_progress_for_the_stalled_job_warning(self, tmp_path):
        job = _job(tmp_path)
        job.last_progress_at -= stage_jobs.STALLED_JOB_SECONDS + 60
        segment._SegmentationPhaseMirror(job).network_progress(object(), NetworkProgress("nuclei", 32, 5876))
        assert job.seconds_since_progress() < 5

    def test_two_jobs_running_at_once_leave_each_other_alone(self, tmp_path):
        """A network pass names no job, so a second project's progress must not land on this one."""
        jobs = [_job(tmp_path / "a"), _job(tmp_path / "b")]
        mirrors = [segment._SegmentationPhaseMirror(j) for j in jobs]
        seg_logger = logging.getLogger("bfs2.segmentation")
        for m in mirrors:
            seg_logger.addHandler(m)
        try:
            for m in mirrors:
                m.network_progress(object(), NetworkProgress("nuclei", 32, 5876))
        finally:
            for m in mirrors:
                seg_logger.removeHandler(m)
        assert [j.current for j in jobs] == [FILE, FILE]

    def test_an_evaluation_that_ended_while_two_jobs_ran_is_gone_once_this_job_is_alone_again(self, tmp_path):
        job, other = _job(tmp_path / "a"), _job(tmp_path / "b")
        mirror, second = segment._SegmentationPhaseMirror(job), segment._SegmentationPhaseMirror(other)
        seg_logger = logging.getLogger("bfs2.segmentation")
        seg_logger.addHandler(mirror)
        nuclei, cells = object(), object()
        try:
            mirror.network_progress(nuclei, NetworkProgress("nuclei", 32, 5876))
            seg_logger.addHandler(second)  # a second project starts segmenting
            try:
                mirror.network_progress(nuclei, None)
                mirror.network_progress(cells, NetworkProgress("cells", 64, 5876))
                assert job.current == f"{FILE} — nuclei: network 0% (32 of 5,876 tiles)", "nothing shown meanwhile"
            finally:
                seg_logger.removeHandler(second)
            mirror.network_progress(cells, NetworkProgress("cells", 96, 5876))
        finally:
            seg_logger.removeHandler(mirror)
        assert job.current == f"{FILE} — cells: network 1% (96 of 5,876 tiles)"


def test_the_mirror_changes_the_text_in_one_step_so_a_file_finished_meanwhile_is_kept(tmp_path, monkeypatch):
    """With parallel files, ``Processed 2/3`` can land between a read of the text and a write built on it."""
    job = _job(tmp_path)
    mirror = segment._SegmentationPhaseMirror(job)
    job.update(completed=1, current="Processed 1/3: S0/a_C0_T0001.tif")

    def _no_write_from_an_earlier_read(**fields):
        raise AssertionError(f"update({fields}) would write a text built from an earlier read")

    monkeypatch.setattr(job, "update", _no_write_from_an_earlier_read)
    mirror.network_progress("n", NetworkProgress("nuclei", 32, 64))
    assert (
        job.current == f"Processed 1/3: S0/a_C0_T0001.tif{segment._PHASE_SEPARATOR}nuclei: network 50% (32 of 64 tiles)"
    )
    mirror.emit(
        logging.LogRecord("bfs2.segmentation", logging.INFO, "", 0, segment._SEGMENTATION_PHASES[0][0], None, None)
    )
    assert job.current.endswith(segment._SEGMENTATION_PHASES[0][1])


class _TextPanelSt(_PanelSt):
    """``_PanelSt`` that also keeps the text the progress bar is drawn with."""

    def progress(self, value, text=""):
        self.calls.append(("progress", f"{value:.2f} {text}"))


def test_the_panel_text_advances_while_the_item_counter_stays_at_0_of_1(tmp_path, monkeypatch):
    """What the user watches: one volume, so "0/1 done" for the whole run, and a text that moves.

    The engine's tracker reports through the module's listeners, as it does on the inference threads;
    the panel is redrawn after each report, as its ``run_every`` fragment does every two seconds.
    """
    monkeypatch.setattr(network_progress, "NOTIFY_INTERVAL_S", 0.0)
    job = _job(tmp_path)
    network_progress.add_listener(segment._SegmentationPhaseMirror(job).network_progress)
    monkeypatch.setattr(stage_jobs, "get_job", lambda *_a: job)
    drawn: list[tuple[str, str]] = []

    def draw() -> None:
        rec = _TextPanelSt()
        monkeypatch.setattr(stage_jobs, "st", rec)
        stage_jobs.render_job_panel("segmentation", tmp_path, label="segmentation")
        counter = next(m for k, m in rec.calls if k == "info")
        bar = next(m for k, m in rec.calls if k == "progress")
        drawn.append((counter[counter.index("(") + 1 : counter.index(",")], bar))

    with network_progress.scope("nuclei"):
        tracker = network_progress.Tracker(96)
        draw()
        for _batch in range(3):
            tracker.advance(32)
            draw()
    draw()

    assert drawn == [
        ("0/1 done", f"0.00 {FILE} — nuclei: network 0% (0 of 96 tiles)"),
        ("0/1 done", f"0.00 {FILE} — nuclei: network 33% (32 of 96 tiles)"),
        ("0/1 done", f"0.00 {FILE} — nuclei: network 66% (64 of 96 tiles)"),
        ("0/1 done", f"0.00 {FILE} — nuclei: building masks"),
        ("0/1 done", f"0.00 {FILE}"),
    ]


def test_the_worker_listens_for_network_progress_only_while_it_runs():
    """Registered on the job thread next to the log mirror, and removed in the same ``finally``."""
    fn = ast.parse(inspect.getsource(segment.run_segmentation_action)).body[0]
    assert isinstance(fn, ast.FunctionDef)
    worker = next(n for n in fn.body if isinstance(n, ast.FunctionDef) and n.name == "_segmentation_worker")
    guarded = next(n for n in worker.body if isinstance(n, ast.Try))
    before = [ast.unparse(n) for n in worker.body[: worker.body.index(guarded)]]
    assert "network_progress.add_listener(phase_mirror.network_progress)" in before
    assert "network_progress.remove_listener(phase_mirror.network_progress)" in [
        ast.unparse(n) for n in guarded.finalbody
    ]
    assert "return _segmentation_worker_body(job)" in [ast.unparse(n) for n in guarded.body]
