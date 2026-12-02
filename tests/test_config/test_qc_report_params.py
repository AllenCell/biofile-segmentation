"""The qc_* params agree at every layer: registry, BFS2Configuration, QCReportRequest, adapter.

A layer that drops or re-defaults one writes a different report from the CSV the user saved (GUI
Save keeps only registered rows; ``bfs qc_report`` and REST both go through the adapter). The
features-stage ``feat_write_batch_metadata`` switch is pinned here too: off at every layer.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest

from bfs2.adapters.params_adapter import params_to_qc_report_request
from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.parameter_schema import BFS2Configuration
from bfs2.types.requests import BaseRequest, QCReportRequest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parent / "qc_project"


def _names(text: str) -> tuple[str, ...]:
    return tuple(p.strip() for p in text.split(",") if p.strip())


def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(p) for p in _names(text))


# CSV key -> (QCReportRequest field, CSV text -> request value)
QC_PARAMS = {
    "qc_chain": ("chain", str),
    "qc_predictions_name": ("predictions_name", str),
    "qc_batch_columns": ("batch_columns", _names),
    "qc_batch_map": ("batch_map", lambda text: ROOT / text if text else None),
    "qc_biology_columns": ("biology_columns", _names),
    "qc_control_column": ("control_column", str),
    "qc_control_label": ("control_label", str),
    "qc_unit_column": ("unit_column", str),
    "qc_bridge_column": ("bridge_column", str),
    "qc_feature_families": ("feature_families", _names),
    "qc_max_cells_per_batch": ("max_cells_per_batch", int),
    "qc_eps2_thresholds": ("eps2_thresholds", _floats),
    "qc_unit_omega2_thresholds": ("unit_omega2_thresholds", _floats),
    "qc_classifier_skill_thresholds": ("classifier_skill_thresholds", _floats),
    "qc_embedding_methods": ("embedding_methods", _names),
    "qc_candidate_corrections": ("candidate_corrections", _names),
    "qc_run_classifier_gap": ("run_classifier_gap", lambda text: text.lower() == "true"),
    "qc_hash_inputs": ("hash_inputs", str),
    "qc_report_formats": ("formats", _names),
    "qc_seed": ("seed", int),
    "qc_title": ("title", str),
}
NON_DEFAULT = {
    "qc_chain": "BROffsetCorrected_Crop",
    "qc_predictions_name": "classifier_predictions/random_forest_classifier_20260414_133003",
    "qc_batch_columns": "Metadata_Instrument,Metadata_AcquisitionDate",
    "qc_batch_map": "configs/batches.csv",
    "qc_biology_columns": "Metadata_treatment,predicted_class",
    "qc_control_column": "Metadata_treatment",
    "qc_control_label": "DMSO",
    "qc_unit_column": "Metadata_Well",
    "qc_bridge_column": "Metadata_Site",
    "qc_feature_families": "gpu,cp",
    "qc_max_cells_per_batch": "500",
    "qc_eps2_thresholds": "0.02,0.07,0.2",
    "qc_unit_omega2_thresholds": "0.2,0.3,0.6",
    "qc_classifier_skill_thresholds": "0.2,0.4,0.7",
    "qc_embedding_methods": "pca,umap",
    "qc_candidate_corrections": "robust_z,quantile",
    "qc_run_classifier_gap": "False",
    "qc_hash_inputs": "full",
    "qc_report_formats": "html,pdf",
    "qc_seed": "7",
    "qc_title": "Laser power set",
}
# A batch map and named batch columns both define the batch, so a request takes one or the other.
_WITH_COLUMNS = {k: v for k, v in NON_DEFAULT.items() if k != "qc_batch_map"}
_WITH_MAP = {k: v for k, v in NON_DEFAULT.items() if k != "qc_batch_columns"}


def _registry() -> dict[str, dict[str, str]]:
    return {r["Parameter"]: r for r in DEFAULT_PARAMS if r["Parameter"].startswith("qc_")}


def test_every_qc_param_is_covered_and_every_request_field_has_a_param():
    assert set(_registry()) == set(QC_PARAMS) == set(NON_DEFAULT)
    mapped = {f for f, _ in QC_PARAMS.values()}
    # Only the project roots (an argument of the command) and BaseRequest's fields have no qc_* row.
    assert {f.name for f in fields(QCReportRequest)} - mapped == {f.name for f in fields(BaseRequest)} | {
        "project_roots"
    }


def test_defaults_agree_at_every_layer():
    registry = _registry()
    config = BFS2Configuration().qc
    request_defaults = QCReportRequest(project_roots=[ROOT])
    from_registry = params_to_qc_report_request({k: r["Value"] for k, r in registry.items()}, [ROOT])
    from_nothing = params_to_qc_report_request({}, [ROOT])
    assert {f.name for f in fields(config)} == set(QC_PARAMS)
    for key, (attr, parse) in QC_PARAMS.items():
        row = registry[key]
        assert row["Stage"] == "qc", key
        assert str(getattr(config, key)) == row["Value"], key
        assert parse(row["Value"]) == getattr(request_defaults, attr), key
        assert getattr(from_registry, attr) == getattr(request_defaults, attr), key
        assert getattr(from_nothing, attr) == getattr(request_defaults, attr), key
    assert from_nothing.output_dir == ROOT / "qc_reports"


def test_the_fixture_sets_every_param_to_a_non_default_value():
    registry = _registry()
    for key, value in NON_DEFAULT.items():
        assert value != registry[key]["Value"], key


@pytest.mark.parametrize("params", [_WITH_COLUMNS, _WITH_MAP], ids=["batch-columns", "batch-map"])
def test_adapter_forwards_every_param(tmp_path, params):
    request = params_to_qc_report_request(params, [ROOT], tmp_path)
    assert request.output_dir == tmp_path
    for key, (attr, parse) in QC_PARAMS.items():
        if key in params:
            assert getattr(request, attr) == parse(params[key]), key


def test_blank_cells(tmp_path):
    request = params_to_qc_report_request(dict.fromkeys(QC_PARAMS, ""), [ROOT], tmp_path)
    # Lists of things to do: blank means none.
    assert request.biology_columns == request.embedding_methods == request.candidate_corrections == ()
    # Things a report cannot be without: blank reads the default.
    assert request.batch_columns == ("auto",)
    assert request.feature_families == ("all",)
    assert request.formats == ("html", "json", "csv")
    assert request.max_cells_per_batch == 3000 and request.run_classifier_gap is True
    assert request.unit_column == "scene_key" and request.bridge_column == "Metadata_Well"
    assert params_to_qc_report_request({"qc_candidate_corrections": "none"}, [ROOT]).candidate_corrections == ()


def test_spreadsheet_integers_parse_and_absolute_batch_map_is_kept(tmp_path):
    request = params_to_qc_report_request(
        {"qc_max_cells_per_batch": "3000.0", "qc_seed": "2.0", "qc_batch_map": str(tmp_path / "m.csv")}, [ROOT]
    )
    assert request.max_cells_per_batch == 3000 and request.seed == 2
    assert request.batch_map == tmp_path / "m.csv"


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("qc_hash_inputs", "slow", "qc_hash_inputs"),
        ("qc_eps2_thresholds", "0.01,abc,0.2", "qc_eps2_thresholds"),
        ("qc_unit_omega2_thresholds", "0.1,0.2", "qc_unit_omega2_thresholds"),
        ("qc_eps2_thresholds", "0.3,0.2,0.1", "eps2_thresholds"),
        ("qc_max_cells_per_batch", "3000.5", "qc_max_cells_per_batch"),
        ("qc_max_cells_per_batch", "lots", "qc_max_cells_per_batch"),
        ("qc_max_cells_per_batch", "50", "max_cells_per_batch"),
        ("qc_report_formats", "html,docx", "formats"),
        ("qc_candidate_corrections", "robust_z,ratio_control", "control_column"),
        ("qc_feature_families", "texture", "texture"),
    ],
)
def test_invalid_values_raise_naming_the_param(key, value, match):
    with pytest.raises(ValueError, match=match):
        params_to_qc_report_request({key: value}, [ROOT])


def test_qc_section_round_trips_through_the_parameter_manager(tmp_path):
    from bfs2.config.parameter_manager import ParameterManager

    config = BFS2Configuration()
    config.qc.qc_chain = "Raw_Crop"
    config.qc.qc_max_cells_per_batch = 1234
    config.qc.qc_run_classifier_gap = False
    path = tmp_path / "params.csv"
    ParameterManager(config).save_csv(str(path))
    loaded = ParameterManager.load_csv(path)
    assert loaded.qc.qc_chain == "Raw_Crop"
    assert loaded.qc.qc_max_cells_per_batch == 1234
    assert loaded.qc.qc_run_classifier_gap is False


def _run_features_with_a_table(request) -> list:
    """Run ``run_features`` over a stand-in pipeline that writes a features table; the batch-metadata hook calls."""
    from unittest.mock import patch

    import pandas as pd

    from bfs2.api import run_features

    def pipeline(**kwargs):
        out = Path(kwargs["output_dir"]) / "Raw_features.csv"
        pd.DataFrame({"scene_id": ["plate_S0"], "object_id": [1]}).to_csv(out, index=False)
        return {"num_objects": 1, "num_features": 1, "feature_names": ["object_id"], "output_path": out}

    request.use_gpu = False
    request.output_format = "csv"
    with (
        patch("bfs2.features.batch_processor.run_feature_extraction_pipeline", side_effect=pipeline),
        patch("bfs2.features.batch_processor.write_batch_metadata_table") as hook,
        patch("bfs2.api._auto_register_features"),
    ):
        assert run_features(request).success
    return [call.args for call in hook.call_args_list]


def test_write_batch_metadata_is_off_at_every_layer(tmp_path):
    from bfs2.adapters.params_adapter import params_to_feature_request

    row = next(r for r in DEFAULT_PARAMS if r["Parameter"] == "feat_write_batch_metadata")
    assert row["Value"] == "False" and row["Stage"] == "features"
    assert BFS2Configuration().features.feat_write_batch_metadata is False

    (tmp_path / "masks").mkdir()
    (tmp_path / "raw").mkdir()
    request = params_to_feature_request({}, tmp_path / "masks", tmp_path / "raw", tmp_path, ["0"])
    assert request.write_batch_metadata is False
    assert _run_features_with_a_table(request) == []


def test_write_batch_metadata_reaches_the_features_stage_when_on(tmp_path):
    from bfs2.adapters.params_adapter import params_to_feature_request

    (tmp_path / "masks").mkdir()
    (tmp_path / "raw").mkdir()
    request = params_to_feature_request(
        {"feat_write_batch_metadata": "True"}, tmp_path / "masks", tmp_path / "raw", tmp_path, ["0"]
    )
    assert request.write_batch_metadata is True
    assert _run_features_with_a_table(request) == [(tmp_path / "features" / "Raw_features.csv",)]
