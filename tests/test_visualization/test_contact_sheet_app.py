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
