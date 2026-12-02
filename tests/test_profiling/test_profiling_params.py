"""The prof_* params agree at every layer: registry, BFS2Configuration, ProfilingRequest, adapter.

A layer that drops or re-defaults one runs a different profile from the CSV the user saved (GUI
Save keeps only registered rows; ``bfs profile``/``bfs batch``/REST all go through the adapter).
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest

from bfs2.adapters.params_adapter import params_to_profiling_request
from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.parameter_schema import BFS2Configuration
from bfs2.types.requests import ProfilingRequest

pytestmark = pytest.mark.unit

# CSV key -> (ProfilingRequest field, CSV text -> request value)
_LIST = lambda text: tuple(p.strip() for p in text.split(",") if p.strip())  # noqa: E731
PROF_PARAMS = {
    "prof_feature_table": ("feature_table", lambda text: Path(text) if text else None),
    "prof_feature_families": ("feature_families", _LIST),
    "prof_aggregation_level": ("aggregation_level", str),
    "prof_aggregation_statistic": ("aggregation_statistic", str),
    "prof_corrections": ("corrections", _LIST),
    "prof_feature_selection": ("feature_selection", lambda text: text.lower() == "true"),
    "prof_batch_column": ("batch_column", str),
    "prof_control_column": ("control_column", str),
    "prof_control_label": ("control_label", str),
    "prof_perturbation_column": ("perturbation_columns", _LIST),
    "prof_annotation_column": ("annotation_column", str),
    "prof_tasks": ("tasks", _LIST),
    "prof_null_size": ("null_size", int),
    "prof_fdr_threshold": ("fdr_threshold", float),
    "prof_map_thresholds": ("map_thresholds", lambda text: tuple(float(t) for t in _LIST(text))),
    "prof_engine": ("engine", str),
    "prof_embedding_methods": ("embedding_methods", _LIST),
    "prof_seed": ("seed", int),
}
NON_DEFAULT = {
    "prof_feature_table": str(Path(__file__).resolve().parent / "plates" / "features.parquet"),
    "prof_feature_families": "cp,emb",
    "prof_aggregation_level": "site",
    "prof_aggregation_statistic": "mean",
    "prof_corrections": "sphering,mad,harmony",
    "prof_feature_selection": "False",
    "prof_batch_column": "Metadata_batch_id",
    "prof_control_column": "Metadata_pert_type",
    "prof_control_label": "control",
    "prof_perturbation_column": "Metadata_compoundNumber,Metadata_broad_sample",
    "prof_annotation_column": "Metadata_target",
    "prof_tasks": "PNSB",
    "prof_null_size": "5000",
    "prof_fdr_threshold": "0.1",
    "prof_map_thresholds": "0.5",
    "prof_engine": "copairs",
    "prof_embedding_methods": "tsne",
    "prof_seed": "7",
}
_REQUEST_ONLY = {f.name for f in fields(ProfilingRequest)} - {f for f, _ in PROF_PARAMS.values()}


def _registry() -> dict[str, dict[str, str]]:
    return {r["Parameter"]: r for r in DEFAULT_PARAMS if r["Parameter"].startswith("prof_")}


def test_every_prof_param_is_covered_and_every_request_field_has_a_param():
    assert set(_registry()) == set(PROF_PARAMS) == set(NON_DEFAULT)
    # the only ProfilingRequest fields without a prof_* row are BaseRequest's
    from bfs2.types.requests import BaseRequest

    assert {f.name for f in fields(BaseRequest)} == _REQUEST_ONLY


def test_defaults_agree_at_every_layer(tmp_path):
    registry = _registry()
    config = BFS2Configuration().profiling
    request_defaults = ProfilingRequest(output_dir=tmp_path)
    from_registry = params_to_profiling_request({k: r["Value"] for k, r in registry.items()}, tmp_path)
    from_nothing = params_to_profiling_request({}, tmp_path)
    for key, (attr, parse) in PROF_PARAMS.items():
        row = registry[key]
        assert row["Stage"] == "profiling", key
        assert str(getattr(config, key)) == row["Value"] or getattr(config, key) == parse(row["Value"]), key
        assert parse(row["Value"]) == getattr(request_defaults, attr), key
        assert getattr(from_registry, attr) == getattr(request_defaults, attr), key
        assert getattr(from_nothing, attr) == getattr(request_defaults, attr), key


def test_the_fixture_sets_every_param_to_a_non_default_value():
    registry = _registry()
    for key, value in NON_DEFAULT.items():
        assert value != registry[key]["Value"], key


def test_adapter_forwards_every_param(tmp_path):
    request = params_to_profiling_request(NON_DEFAULT, tmp_path)
    for key, (attr, parse) in PROF_PARAMS.items():
        assert getattr(request, attr) == parse(NON_DEFAULT[key]), key


def test_blank_lists_mean_none_and_blank_columns_mean_the_default(tmp_path):
    blank = dict.fromkeys(PROF_PARAMS, "")
    request = params_to_profiling_request(blank, tmp_path)
    assert request.corrections == request.tasks == request.embedding_methods == ()
    assert request.feature_families == ("all",)
    assert request.batch_column == "Metadata_Batch"
    assert request.perturbation_columns == ("Metadata_broad_sample",)
    assert request.feature_table is None
    assert params_to_profiling_request({"prof_corrections": "none"}, tmp_path).corrections == ()


def test_relative_feature_table_is_under_the_project(tmp_path):
    request = params_to_profiling_request({"prof_feature_table": "features/other.parquet"}, tmp_path)
    assert request.feature_table == tmp_path / "features" / "other.parquet"


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("prof_aggregation_level", "plate", "prof_aggregation_level"),
        ("prof_engine", "fast", "prof_engine"),
        ("prof_corrections", "mad,combat", "prof_corrections"),
        ("prof_tasks", "PNSB,MAP", "prof_tasks"),
        ("prof_feature_families", "texture", "prof_feature_families"),
        ("prof_embedding_methods", "pca", "prof_embedding_methods"),
        ("prof_null_size", "lots", "prof_null_size"),
        ("prof_null_size", "0", "prof_null_size"),
        ("prof_fdr_threshold", "2", "prof_fdr_threshold"),
    ],
)
def test_invalid_values_raise_naming_the_param(tmp_path, key, value, match):
    with pytest.raises(ValueError, match=match):
        params_to_profiling_request({key: value}, tmp_path)


def test_request_rejects_an_empty_perturbation_list(tmp_path):
    with pytest.raises(ValueError, match="prof_perturbation_column"):
        ProfilingRequest(output_dir=tmp_path, perturbation_columns=())
    with pytest.raises(ValueError, match="prof_feature_families"):
        ProfilingRequest(output_dir=tmp_path, feature_families=())


def test_profiling_section_round_trips_through_the_parameter_manager(tmp_path):
    from bfs2.config.parameter_manager import ParameterManager

    config = BFS2Configuration()
    config.profiling.prof_corrections = "sphering,mad"
    config.profiling.prof_null_size = 5000
    path = tmp_path / "params.csv"
    ParameterManager(config).save_csv(path)
    loaded = ParameterManager.load_csv(path).profiling
    assert loaded.prof_corrections == "sphering,mad"
    assert loaded.prof_null_size == 5000
