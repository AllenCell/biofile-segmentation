"""Naming the prediction contact-sheet folder after the classifier.

Every prediction export landed in one ``predictions/`` folder, so two runs of
different models — or the same model retrained — overwrote each other's sheets
with nothing recording which classifier produced which.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from bfs2.visualization.contact_sheet_app import prediction_set_name


@pytest.mark.unit
def test_an_explicit_name_wins():
    state = SimpleNamespace(_predictions_path=Path("/p/reports/rf_20260814/predictions.csv"))
    assert prediction_set_name(state, None, "my_model_v3") == "my_model_v3"


@pytest.mark.unit
def test_a_model_column_in_the_predictions_table_is_used():
    state = SimpleNamespace(
        _predictions_df=pd.DataFrame({"object_id": [1, 2], "model_name": ["rf_v2", "rf_v2"]}),
        _predictions_path=Path("/p/predictions.csv"),
    )
    assert prediction_set_name(state, None) == "rf_v2"


@pytest.mark.unit
def test_several_models_in_one_table_cannot_name_the_folder():
    """Falls through to the file, rather than picking one arbitrarily."""
    state = SimpleNamespace(
        _predictions_df=pd.DataFrame({"model_name": ["rf_v2", "svm_v1"]}),
        _predictions_path=Path("/p/reports/rf_20260814_084058/predictions.csv"),
    )
    assert prediction_set_name(state, None) == "rf_20260814_084058"


@pytest.mark.unit
def test_a_generic_filename_defers_to_its_report_directory():
    state = SimpleNamespace(_predictions_path=Path("/p/reports/random_forest_classifier_20260814_084058/results.csv"))
    assert prediction_set_name(state, None) == "random_forest_classifier_20260814_084058"


@pytest.mark.unit
def test_a_specific_filename_is_used_as_is():
    state = SimpleNamespace(_predictions_path=Path("/p/out/rf_sweep_run7.csv"))
    assert prediction_set_name(state, None) == "rf_sweep_run7"


@pytest.mark.unit
def test_the_vis_state_is_consulted_when_the_annotation_state_has_nothing():
    vis_state = SimpleNamespace(_predictions_path=Path("/p/xgboost_v4.csv"))
    assert prediction_set_name(SimpleNamespace(), vis_state) == "xgboost_v4"


@pytest.mark.unit
def test_it_falls_back_to_predictions_when_nothing_identifies_the_model():
    assert prediction_set_name(SimpleNamespace(), None) == "predictions"


@pytest.mark.unit
def test_the_name_is_filesystem_safe():
    state = SimpleNamespace(_predictions_path=Path("/p/model v2/results.csv"))
    assert prediction_set_name(state, None) == "model_v2"
