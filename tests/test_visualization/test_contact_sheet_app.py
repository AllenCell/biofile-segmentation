"""Tests for the app-side contact-sheet glue (pure helpers + early returns).

The heavy volume-loading path needs napari/dask and is not exercised here; the
rendering/selection logic is covered in test_contact_sheet.py.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bfs2.visualization import contact_sheet_app as app


@pytest.mark.unit
class TestToNumpyTimepoint:
    def test_indexes_4d_array(self):
        vol = np.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5)
        frame = app._to_numpy_timepoint(vol, 1)
        assert frame.shape == (3, 4, 5)
        assert np.array_equal(frame, vol[1])

    def test_multiscale_list_uses_level0(self):
        vol = np.zeros((2, 2, 2, 2))
        frame = app._to_numpy_timepoint([vol, vol], 0)
        assert frame.shape == (2, 2, 2)

    def test_out_of_range_returns_none(self):
        assert app._to_numpy_timepoint(np.zeros((2, 1, 1, 1)), 5) is None

    def test_none_inputs(self):
        assert app._to_numpy_timepoint(None, 0) is None
        assert app._to_numpy_timepoint([], 0) is None


@pytest.mark.unit
class TestDefaultOutputRoot:
    def test_prefers_state_save_path(self):
        state = SimpleNamespace(save_path="/a/b/annotations.json", annotation_manager=None)
        out = app.default_output_root(None, state)
        assert out == Path("/a/b/contact_sheets")

    def test_falls_back_to_manager_save_path(self):
        state = SimpleNamespace(save_path=None, annotation_manager=SimpleNamespace(save_path="/x/y/anns.json"))
        out = app.default_output_root(None, state)
        assert out == Path("/x/y/contact_sheets")

    def test_falls_back_to_mask_dir(self):
        state = SimpleNamespace(save_path=None, annotation_manager=None)
        vis = SimpleNamespace(mask_dir="/data/masks")
        assert app.default_output_root(vis, state) == Path("/data/contact_sheets")

    def test_falls_back_to_cwd(self):
        state = SimpleNamespace(save_path=None, annotation_manager=None)
        assert app.default_output_root(SimpleNamespace(mask_dir=None), state) == Path.cwd() / "contact_sheets"


@pytest.mark.unit
class TestExportEarlyReturns:
    def test_export_annotations_no_annotations(self):
        mgr = SimpleNamespace(get_all_annotations=lambda: [], save_path=None, template=None)
        state = SimpleNamespace(annotation_manager=mgr, _visualization_state=None, template=None, save_path=None)
        summary = app.export_annotations(state)
        assert summary["n_objects"] == 0

    def test_export_annotations_requires_manager(self):
        state = SimpleNamespace(annotation_manager=None, _visualization_state=None)
        with pytest.raises(ValueError):
            app.export_annotations(state)

    def test_export_predictions_no_predictions(self):
        state = SimpleNamespace(_predictions_df=pd.DataFrame(), _visualization_state=None, annotation_manager=None)
        summary = app.export_predictions(state)
        assert summary["n_objects"] == 0

    def test_template_version_name(self):
        template = SimpleNamespace(name="mitotic_stages", version="2.0")
        state = SimpleNamespace(template=template)
        assert app._template_version_name(state, None) == "mitotic_stages_v2.0"


@pytest.mark.unit
class TestExportDisagreements:
    """The confusion matrix's off-diagonal, exported for human review."""

    def _state(self, annotations, predictions_df):
        mgr = SimpleNamespace(get_all_annotations=lambda: annotations, save_path=None, template=None)
        return SimpleNamespace(
            annotation_manager=mgr,
            _predictions_df=predictions_df,
            _visualization_state=None,
            template=None,
            save_path=None,
        )

    def _annotations(self):
        return [
            {"object_id": 1, "timepoint": 1, "scene_id": "P", "label": "interphase"},
            {"object_id": 2, "timepoint": 1, "scene_id": "P", "label": "metaphase"},
        ]

    def _predictions(self, second_class):
        return pd.DataFrame(
            {
                "scene_id": ["P", "P"],
                "object_id": [1, 2],
                "timepoint": [1, 1],
                "predicted_class": ["interphase", second_class],
                "confidence": [0.9, 0.8],
            }
        )

    def _fake_volumes(self, monkeypatch):
        """A provider whose every timepoint holds objects 1 and 2."""
        mask = np.zeros((3, 12, 12), dtype=np.int32)
        mask[1, 2:5, 2:5] = 1
        mask[1, 7:10, 7:10] = 2
        intensity = np.zeros((3, 12, 12), dtype=np.float32)
        monkeypatch.setattr(app, "make_volume_provider", lambda _vis: lambda s, t: (intensity, mask))

    def test_only_the_mismatched_objects_are_exported(self, tmp_path, monkeypatch):
        """Object 1 agrees and object 2 does not, so exactly one tile."""
        self._fake_volumes(monkeypatch)
        state = self._state(self._annotations(), self._predictions("anaphase"))
        state._visualization_state = SimpleNamespace()
        summary = app.export_disagreements(state, output_root=tmp_path)
        assert summary["n_objects"] == 1
        df = pd.read_csv(Path(summary["version_dir"]) / "contact_sheet_index.csv")
        assert list(df["object_id"]) == [2]
        # Both labels travel with the row: the human needs to see what the model
        # said to decide which of the two is wrong.
        assert list(df["annotation_class"]) == ["metaphase"]
        assert list(df["prediction_class"]) == ["anaphase"]

    def test_full_agreement_writes_nothing(self, tmp_path):
        state = self._state(self._annotations(), self._predictions("metaphase"))
        summary = app.export_disagreements(state, output_root=tmp_path)
        assert summary["n_objects"] == 0
        assert summary["pages_per_class"] == {}

    def test_without_predictions_it_reports_zero_rather_than_everything(self, tmp_path):
        """No predictions means nothing to disagree with, not "all of them"."""
        state = self._state(self._annotations(), pd.DataFrame())
        assert app.export_disagreements(state, output_root=tmp_path)["n_objects"] == 0

    def test_no_annotations_is_not_an_error(self, tmp_path):
        state = self._state([], self._predictions("anaphase"))
        assert app.export_disagreements(state, output_root=tmp_path)["n_objects"] == 0

    def test_requires_a_manager(self):
        state = SimpleNamespace(annotation_manager=None, _visualization_state=None)
        with pytest.raises(ValueError):
            app.export_disagreements(state)

    def test_the_folder_is_named_apart_from_the_full_export(self, tmp_path):
        mgr = SimpleNamespace(get_all_annotations=self._annotations, save_path=tmp_path / "my_set.json", template=None)
        state = SimpleNamespace(
            annotation_manager=mgr,
            _predictions_df=self._predictions("anaphase"),
            _visualization_state=None,
            template=None,
            save_path=None,
        )
        summary = app.export_disagreements(state, output_root=tmp_path)
        assert Path(summary["version_dir"]).name == "my_set_disagreements"


class _Signal:
    def __init__(self):
        self.slots = []

    def connect(self, slot):
        self.slots.append(slot)

    def emit(self, *args):
        for slot in self.slots:
            slot(*args)


class _FakeWorker:
    """napari's FunctionWorker, run synchronously when started."""

    def __init__(self, fn):
        self._fn = fn
        self.returned, self.errored, self.finished = _Signal(), _Signal(), _Signal()
        self.button_enabled_while_running = None

    def start(self):
        self.button_enabled_while_running = self.button.enabled
        try:
            self.returned.emit(self._fn())
        except Exception as exc:  # noqa: BLE001 - napari's worker reports any failure
            self.errored.emit(exc)
        self.finished.emit()


@pytest.mark.unit
class TestStartExportWorker:
    """The export runs on a worker so napari stays responsive while it does."""

    @pytest.fixture(autouse=True)
    def _no_export_running(self, monkeypatch):
        monkeypatch.setattr(app, "_running_export", None)

    def _start(self, export):
        button = SimpleNamespace(enabled=True)
        done = []
        created = []

        def create_worker(fn):
            worker = _FakeWorker(fn)
            worker.button = button
            created.append(worker)
            return worker

        app.start_export_worker(export, button, "Annotation contact-sheet", done.append, create_worker=create_worker)
        return button, done, created[0]

    def test_the_summary_reaches_the_callback_and_the_button_comes_back(self):
        button, done, worker = self._start(lambda: {"n_objects": 3})
        assert done == [{"n_objects": 3}]
        assert worker.button_enabled_while_running is False
        assert button.enabled is True

    def test_a_failure_is_reported_and_the_button_still_comes_back(self, capsys):
        def export():
            raise RuntimeError("disk full")

        button, done, _worker = self._start(export)
        assert done == []
        assert button.enabled is True
        assert "[ERROR] Annotation contact-sheet export failed: disk full" in capsys.readouterr().out

    def test_a_second_export_waits_for_the_first_whichever_button_starts_it(self, capsys):
        """Two at once would each size their volume pool against the same free RAM."""
        running = []

        def create_worker(fn):
            worker = _FakeWorker(fn)
            worker.start = lambda: None  # still running until finished is emitted
            running.append(worker)
            return worker

        first, second = SimpleNamespace(enabled=True), SimpleNamespace(enabled=True)
        assert app.start_export_worker(dict, first, "Annotation", print, create_worker=create_worker) is not None
        assert app.start_export_worker(dict, second, "Prediction", print, create_worker=create_worker) is None
        assert second.enabled is True
        assert "still running" in capsys.readouterr().out

        running[0].finished.emit()
        assert app.start_export_worker(dict, second, "Prediction", print, create_worker=create_worker) is not None

    def test_a_worker_that_fails_to_start_does_not_block_the_next_export(self):
        def create_worker(fn):
            worker = _FakeWorker(fn)

            def start():
                raise RuntimeError("no thread")

            worker.start = start
            return worker

        button = SimpleNamespace(enabled=True)
        with pytest.raises(RuntimeError):
            app.start_export_worker(dict, button, "Annotation", print, create_worker=create_worker)
        assert button.enabled is True
        assert app._running_export is None


@pytest.mark.unit
class TestAnnotationSnapshot:
    """An annotation set read on the napari thread is used instead of the live one."""

    def _state(self):
        def live():
            raise AssertionError("the export iterated the live annotation set")

        mgr = SimpleNamespace(get_all_annotations=live, save_path=None, template=None)
        return SimpleNamespace(annotation_manager=mgr, _visualization_state=None, template=None, save_path=None)

    def test_export_annotations_uses_the_snapshot(self):
        assert app.export_annotations(self._state(), annotations=[])["n_objects"] == 0

    def test_export_disagreements_uses_the_snapshot(self):
        assert app.export_disagreements(self._state(), annotations=[])["n_objects"] == 0

    def test_export_predictions_uses_the_snapshot(self, tmp_path):
        state = self._state()
        state._predictions_df = pd.DataFrame(
            {"scene_id": ["S"], "label": [1], "timepoint": [1], "predicted_class": ["a"], "prob_a": [0.5]}
        )
        summary = app.export_predictions(state, annotations=[], output_root=tmp_path)
        assert summary["n_objects"] == 0  # no vis_state, so nothing loads; the snapshot is what was read
