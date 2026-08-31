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
