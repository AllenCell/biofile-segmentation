"""Unit tests for the Data Viewer request/result contracts.

EmbeddingRequest/Result, QCReportRequest/Result and BatchCorrectionRequest/Result:
defaults that encode the viewer's design decisions, Literal validation,
path coercion and the guards that keep outputs out of a project's features/.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import bfs2.types as types_pkg
from bfs2.types import requests as req
from bfs2.types import results as res
from bfs2.types.requests import (
    CONTROL_CORRECTIONS,
    CORRECTION_METHODS,
    EMBEDDING_METHODS,
    EMBEDDING_OBJECT_CAPS,
    BatchCorrectionRequest,
    EmbeddingRequest,
    QCReportRequest,
)
from bfs2.types.results import BatchCorrectionResult, EmbeddingResult, QCReportResult


@dataclass(frozen=True)
class _Spec:
    """Stand-in for track_data.FilterSpec (a frozen dataclass) without importing duckdb."""

    scene: str | None = None


def _embedding(tmp_path: Path, **overrides: Any) -> EmbeddingRequest:
    kwargs: dict[str, Any] = {"project_root": tmp_path / "proj"}
    kwargs.update(overrides)
    return EmbeddingRequest(**kwargs)


def _qc(tmp_path: Path, **overrides: Any) -> QCReportRequest:
    kwargs: dict[str, Any] = {"project_roots": [tmp_path / "plate_a", tmp_path / "plate_b"]}
    kwargs.update(overrides)
    return QCReportRequest(**kwargs)


def _correction(tmp_path: Path, **overrides: Any) -> BatchCorrectionRequest:
    kwargs: dict[str, Any] = {"project_roots": [tmp_path / "plate_a"], "output_dir": tmp_path / "corrected"}
    kwargs.update(overrides)
    return BatchCorrectionRequest(**kwargs)


# --- module helpers ----------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, ()),
        ("pca", ("pca",)),
        (" pca, umap ,", ("pca", "umap")),
        (["pca", " tsne "], ("pca", "tsne")),
        (("a", "", "b"), ("a", "b")),
    ],
)
def test_str_tuple_splits_csv_cells_and_normalises_sequences(value, expected):
    """A bare string is split on commas, never iterated character by character."""
    assert req._str_tuple(value) == expected


@pytest.mark.unit
def test_whole_number_accepts_integral_values():
    assert req._whole_number(3, field="n", minimum=1) == 3


@pytest.mark.unit
@pytest.mark.parametrize("value", [True, 2.5, "3", None])
def test_whole_number_rejects_bools_fractions_and_strings(value):
    with pytest.raises(ValueError, match="must be a whole number"):
        req._whole_number(value, field="n", minimum=1)


@pytest.mark.unit
def test_whole_number_rejects_values_below_the_minimum():
    with pytest.raises(ValueError, match="n=0 must be 1 or greater"):
        req._whole_number(0, field="n", minimum=1)


@pytest.mark.unit
def test_real_accepts_ints_floats_and_infinity():
    assert req._real(2, field="x") == 2.0
    assert req._real(math.inf, field="x") == math.inf


@pytest.mark.unit
@pytest.mark.parametrize("value", [True, "0.5", None, math.nan])
def test_real_rejects_bools_strings_none_and_nan(value):
    with pytest.raises(ValueError, match="must be a number"):
        req._real(value, field="x")


@pytest.mark.unit
def test_severity_cutoffs_returns_a_float_triple():
    assert req._severity_cutoffs([0, 0.5, 1], field="t") == (0.0, 0.5, 1.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    "value",
    [(0.06, 0.01, 0.14), (0.01, 0.01, 0.14), (0.1, 0.5, 1.5), (-0.1, 0.5, 0.9), (0.1, 0.2), "0.1,0.2,0.3", 5],
)
def test_severity_cutoffs_rejects_anything_but_three_increasing_values_in_unit_range(value):
    with pytest.raises(ValueError, match="three increasing cut-offs"):
        req._severity_cutoffs(value, field="t")


@pytest.mark.unit
def test_project_roots_accepts_one_path_or_string(tmp_path):
    assert req._project_roots(str(tmp_path), request="R") == [tmp_path]
    assert req._project_roots(tmp_path, request="R") == [tmp_path]


@pytest.mark.unit
def test_project_roots_rejects_empty_relative_and_duplicate_roots(tmp_path):
    with pytest.raises(ValueError, match="at least one project root"):
        req._project_roots([], request="R")
    with pytest.raises(ValueError, match="relative paths"):
        req._project_roots(["plate_a"], request="R")
    with pytest.raises(ValueError, match="more than once"):
        req._project_roots([tmp_path / "a", tmp_path / "a"], request="R")


@pytest.mark.unit
def test_refuse_features_dir_allows_siblings_and_refuses_features_and_below(tmp_path):
    root = tmp_path / "proj"
    req._refuse_features_dir(root / "qc_reports", [root], request="R")
    req._refuse_features_dir(root / "features_old", [root], request="R")
    with pytest.raises(ValueError, match="inside"):
        req._refuse_features_dir(root / "features", [root], request="R")
    with pytest.raises(ValueError, match="inside"):
        req._refuse_features_dir(root / "features" / "corrected", [root], request="R")
    with pytest.raises(ValueError, match="inside"):
        req._refuse_features_dir(root / "x" / ".." / "features", [root], request="R")


@pytest.mark.unit
def test_require_control_pair_needs_both_or_neither():
    req._require_control_pair("", "", request="R")
    req._require_control_pair("Metadata_control_type", "negcon", request="R")
    with pytest.raises(ValueError, match="must be set together"):
        req._require_control_pair("Metadata_control_type", "", request="R")
    with pytest.raises(ValueError, match="must be set together"):
        req._require_control_pair("", "negcon", request="R")


@pytest.mark.unit
def test_require_controls_for_refuses_control_methods_without_controls():
    req._require_controls_for(("robust_z", "combat"), "", field="m")
    req._require_controls_for(CONTROL_CORRECTIONS, "Metadata_control_type", field="m")
    with pytest.raises(ValueError, match="negative-control rows"):
        req._require_controls_for(("robust_z", "sphering"), "", field="m")


@pytest.mark.unit
def test_batch_columns_accepts_auto_or_names_and_refuses_empty_or_mixed():
    assert req._batch_columns(("auto",), request="R") == ("auto",)
    assert req._batch_columns("Metadata_Instrument, Metadata_AcquisitionDate", request="R") == (
        "Metadata_Instrument",
        "Metadata_AcquisitionDate",
    )
    with pytest.raises(ValueError, match="is empty"):
        req._batch_columns((), request="R")
    with pytest.raises(ValueError, match="mixes 'auto'"):
        req._batch_columns(("auto", "Metadata_Plate"), request="R")


# --- EmbeddingRequest --------------------------------------------------------


@pytest.mark.unit
def test_embedding_request_defaults_embed_the_whole_plate_balanced_and_fast(tmp_path):
    """PCA on the whole plate, category-balanced, fast (unseeded) layout."""
    request = _embedding(tmp_path)

    assert request.method == "pca"
    assert request.unit == "object"
    assert request.scene is None
    assert request.balance_categories is True
    assert request.deterministic is False
    assert request.feature_families == ("all",)
    assert request.exclude_position is True
    assert request.nan_policy == "auto"
    assert request.max_nan_frac == 0.2
    assert request.corr_threshold == 0.9
    assert request.scaling == "robust_z"
    assert request.clip == 5.0
    assert request.max_objects is None
    assert request.stratify_by == ("scene_key",)
    assert request.filtered_only is False
    assert request.filter_spec is None
    assert (request.n_neighbors, request.min_dist, request.perplexity, request.pca_components) == (15, 0.1, 30.0, 50)
    assert request.seed == 0


@pytest.mark.unit
def test_embedding_request_output_dir_defaults_to_the_viewer_cache(tmp_path):
    request = _embedding(tmp_path)
    assert request.output_dir == tmp_path / "proj" / ".data_viewer" / "embeddings"


@pytest.mark.unit
def test_embedding_request_keeps_an_explicit_output_dir(tmp_path):
    request = EmbeddingRequest(output_dir=str(tmp_path / "maps"))
    assert request.output_dir == tmp_path / "maps"


@pytest.mark.unit
def test_embedding_request_without_project_root_or_output_dir_names_the_fix():
    with pytest.raises(ValueError, match="needs project_root"):
        EmbeddingRequest()


@pytest.mark.unit
def test_embedding_request_refuses_an_output_dir_inside_features(tmp_path):
    """coords.parquet under features/ would be adopted as the features table."""
    with pytest.raises(ValueError, match="inside"):
        _embedding(tmp_path, output_dir=tmp_path / "proj" / "features" / "emb")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("field_name", "value"),
    [("method", "umapp"), ("unit", "cell"), ("nan_policy", "drop"), ("scaling", "minmax")],
)
def test_embedding_request_rejects_unknown_literals_naming_the_options(tmp_path, field_name, value):
    with pytest.raises(ValueError, match=rf"{field_name}='{value}' is not a recognised value. Expected one of"):
        _embedding(tmp_path, **{field_name: value})


@pytest.mark.unit
@pytest.mark.parametrize("method", EMBEDDING_METHODS)
def test_embedding_request_accepts_every_method(tmp_path, method):
    assert _embedding(tmp_path, method=method).method == method


@pytest.mark.unit
def test_embedding_request_blank_scene_and_batch_column_mean_none(tmp_path):
    request = _embedding(tmp_path, scene="", batch_column="")
    assert request.scene is None
    assert request.batch_column is None
    assert _embedding(tmp_path, scene="S3").scene == "S3"


@pytest.mark.unit
def test_embedding_request_normalises_tuple_fields_from_csv_and_lists(tmp_path):
    request = _embedding(
        tmp_path,
        feature_families="gpu, emb:celldino3d",
        categories=["Intensity", "Size"],
        channels="C0,C2",
        compartments="nuclei",
        stratify_by=["scene_key", "predicted_class"],
    )

    assert request.feature_families == ("gpu", "emb:celldino3d")
    assert request.categories == ("Intensity", "Size")
    assert request.channels == ("C0", "C2")
    assert request.compartments == ("nuclei",)
    assert request.stratify_by == ("scene_key", "predicted_class")


@pytest.mark.unit
def test_embedding_request_rejects_an_unknown_feature_family(tmp_path):
    with pytest.raises(ValueError, match="Unknown feature family 'zernike'"):
        _embedding(tmp_path, feature_families=("zernike",))


@pytest.mark.unit
@pytest.mark.parametrize("channel", ["c0", "0", "C", "C1a", "C²"])
def test_embedding_request_rejects_malformed_channel_names(tmp_path, channel):
    with pytest.raises(ValueError, match="name channels as they appear in columns"):
        _embedding(tmp_path, channels=(channel,))


@pytest.mark.unit
@pytest.mark.parametrize(
    "mask_dir",
    ["segmented/Raw_nuclei", "segmented/Raw_cyto", "segmented/Raw_cells", "segmented/x_mergenucleiexpandcells"],
)
def test_embedding_request_accepts_every_compartment_the_features_stage_names(tmp_path, mask_dir):
    """The column suffix the features stage writes for a mask folder is a compartment an embedding can select."""
    from bfs2.features.batch_processor import _derive_compartment_label

    label = _derive_compartment_label(mask_dir)
    assert _embedding(tmp_path, compartments=(label,)).compartments == (label,)


@pytest.mark.unit
def test_embedding_request_rejects_an_unknown_compartment(tmp_path):
    with pytest.raises(ValueError, match="compartments has unrecognised values"):
        _embedding(tmp_path, compartments=("nucleus",))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("max_nan_frac", 1.2, "fraction of rows"),
        ("max_nan_frac", -0.1, "fraction of rows"),
        ("corr_threshold", 0.0, "|r| cut-off"),
        ("corr_threshold", 1.5, "|r| cut-off"),
        ("clip", 0.0, "must be positive"),
        ("clip", math.nan, "must be a number"),
        ("min_dist", -0.1, "min_dist"),
        ("min_dist", 1.5, "min_dist"),
        ("perplexity", 0.0, "positive, finite"),
        ("perplexity", math.inf, "positive, finite"),
        ("n_neighbors", 1, "2 or greater"),
        ("n_neighbors", True, "whole number"),
        ("n_neighbors", 2.5, "whole number"),
        ("pca_components", 1, "2 or greater"),
        ("seed", -1, "0 or greater"),
        ("max_objects", 0, "1 or greater"),
    ],
)
def test_embedding_request_rejects_out_of_range_numbers(tmp_path, field_name, value, message):
    with pytest.raises(ValueError, match=message):
        _embedding(tmp_path, **{field_name: value})


@pytest.mark.unit
def test_embedding_request_accepts_boundary_values(tmp_path):
    request = _embedding(tmp_path, max_nan_frac=0, corr_threshold=1, clip=math.inf, min_dist=0, n_neighbors=2)
    assert (request.max_nan_frac, request.corr_threshold, request.clip, request.min_dist) == (0.0, 1.0, math.inf, 0.0)


@pytest.mark.unit
@pytest.mark.parametrize("method", ["umap", "pacmap", "tsne"])
def test_embedding_request_refuses_more_objects_than_the_method_maximum(tmp_path, method):
    hard_max = EMBEDDING_OBJECT_CAPS[method][1]
    assert hard_max is not None
    assert _embedding(tmp_path, method=method, max_objects=hard_max).max_objects == hard_max
    with pytest.raises(ValueError, match=f"above the {method} limit"):
        _embedding(tmp_path, method=method, max_objects=hard_max + 1)


@pytest.mark.unit
def test_embedding_request_pca_has_no_object_maximum(tmp_path):
    assert _embedding(tmp_path, method="pca", max_objects=5_000_000).max_objects == 5_000_000


@pytest.mark.unit
def test_embedding_object_caps_cover_every_method_with_defaults_below_the_maximum():
    assert set(EMBEDDING_OBJECT_CAPS) == set(EMBEDDING_METHODS)
    for default, hard_max in EMBEDDING_OBJECT_CAPS.values():
        assert default >= 1
        assert hard_max is None or default <= hard_max


@pytest.mark.unit
def test_embedding_request_filtered_only_needs_a_filter_spec(tmp_path):
    with pytest.raises(ValueError, match="no filter_spec was given"):
        _embedding(tmp_path, filtered_only=True)
    spec = _Spec(scene="S0")
    assert _embedding(tmp_path, filtered_only=True, filter_spec=spec).filter_spec is spec


@pytest.mark.unit
@pytest.mark.parametrize("spec", [{"scene": "S0"}, _Spec])
def test_embedding_request_refuses_a_filter_spec_that_is_not_a_dataclass_instance(tmp_path, spec):
    with pytest.raises(TypeError, match="filter_spec must be a FilterSpec instance"):
        _embedding(tmp_path, filter_spec=spec)


@pytest.mark.unit
def test_embedding_request_accepts_the_real_filter_spec(tmp_path):
    pytest.importorskip("duckdb")
    from bfs2.analytics.track_data import FilterSpec

    spec = FilterSpec(scene="S0", classes=("interphase",))
    assert _embedding(tmp_path, filtered_only=True, filter_spec=spec).filter_spec == spec


# --- QCReportRequest ---------------------------------------------------------


@pytest.mark.unit
def test_qc_report_request_defaults_auto_batch_conventional_rubric_and_report_folder(tmp_path):
    request = _qc(tmp_path)

    assert request.project_roots == [tmp_path / "plate_a", tmp_path / "plate_b"]
    assert request.output_dir == tmp_path / "plate_a" / "qc_reports"
    assert request.batch_columns == ("auto",)
    assert request.batch_map is None
    assert request.biology_columns == ("auto",)
    assert request.chain == ""
    assert request.unit_column == "scene_key"
    assert request.bridge_column == "Metadata_Well"
    assert request.feature_families == ("all",)
    assert request.max_cells_per_batch == 3000
    assert request.eps2_thresholds == (0.01, 0.06, 0.14)
    assert request.unit_omega2_thresholds == (0.10, 0.25, 0.50)
    assert request.classifier_skill_thresholds == (0.10, 0.30, 0.60)
    assert request.embedding_methods == ("pca",)
    assert request.candidate_corrections == ("robust_z", "ratio_median", "quantile", "combat")
    assert request.run_classifier_gap is True
    assert request.hash_inputs == "fast"
    assert request.formats == ("html", "json", "csv")
    assert request.seed == 0


@pytest.mark.unit
def test_qc_report_request_default_candidates_need_no_controls_and_no_gpl_package(tmp_path):
    candidates = _qc(tmp_path).candidate_corrections
    assert not set(candidates) & set(CONTROL_CORRECTIONS)
    assert "harmony" not in candidates


@pytest.mark.unit
def test_qc_report_request_accepts_a_single_project(tmp_path):
    request = QCReportRequest(project_roots=str(tmp_path / "plate_a"))
    assert request.project_roots == [tmp_path / "plate_a"]


@pytest.mark.unit
def test_qc_report_request_coerces_string_roots_and_batch_map(tmp_path):
    request = _qc(tmp_path, project_roots=[str(tmp_path / "plate_a")], batch_map=str(tmp_path / "batches.csv"))
    assert request.project_roots == [tmp_path / "plate_a"]
    assert request.batch_map == tmp_path / "batches.csv"
    assert _qc(tmp_path, batch_map="").batch_map is None


@pytest.mark.unit
def test_qc_report_request_keeps_an_explicit_output_dir(tmp_path):
    assert _qc(tmp_path, output_dir=tmp_path / "reports").output_dir == tmp_path / "reports"


@pytest.mark.unit
def test_qc_report_request_refuses_empty_relative_and_duplicate_roots(tmp_path):
    with pytest.raises(ValueError, match="at least one project root"):
        QCReportRequest()
    with pytest.raises(ValueError, match="relative paths"):
        QCReportRequest(project_roots=["plate_a"], output_dir=tmp_path / "out")
    with pytest.raises(ValueError, match="more than once"):
        _qc(tmp_path, project_roots=[tmp_path / "plate_a", tmp_path / "plate_a"])


@pytest.mark.unit
def test_qc_report_request_refuses_an_output_dir_inside_any_features_folder(tmp_path):
    with pytest.raises(ValueError, match="inside"):
        _qc(tmp_path, output_dir=tmp_path / "plate_b" / "features" / "qc")


@pytest.mark.unit
def test_qc_report_request_parses_batch_columns_from_a_csv_cell(tmp_path):
    request = _qc(tmp_path, batch_columns="Metadata_Instrument,Metadata_AcquisitionDate")
    assert request.batch_columns == ("Metadata_Instrument", "Metadata_AcquisitionDate")


@pytest.mark.unit
def test_qc_report_request_refuses_empty_or_mixed_batch_columns(tmp_path):
    with pytest.raises(ValueError, match="batch_columns is empty"):
        _qc(tmp_path, batch_columns=())
    with pytest.raises(ValueError, match="mixes 'auto'"):
        _qc(tmp_path, batch_columns=("auto", "Metadata_Plate"))


@pytest.mark.unit
def test_qc_report_request_refuses_a_batch_map_beside_explicit_batch_columns(tmp_path):
    assert _qc(tmp_path, batch_map=tmp_path / "batches.csv").batch_columns == ("auto",)
    with pytest.raises(ValueError, match="both define the batch"):
        _qc(tmp_path, batch_map=tmp_path / "batches.csv", batch_columns=("Metadata_Plate",))


@pytest.mark.unit
def test_qc_report_request_biology_columns_auto_names_or_none(tmp_path):
    assert _qc(tmp_path, biology_columns=()).biology_columns == ()
    assert _qc(tmp_path, biology_columns="predicted_class").biology_columns == ("predicted_class",)
    with pytest.raises(ValueError, match="mixes 'auto'"):
        _qc(tmp_path, biology_columns=("auto", "predicted_class"))


@pytest.mark.unit
def test_qc_report_request_needs_both_control_fields_or_neither(tmp_path):
    with pytest.raises(ValueError, match="must be set together"):
        _qc(tmp_path, control_column="Metadata_control_type")


@pytest.mark.unit
def test_qc_report_request_validates_candidate_corrections(tmp_path):
    with pytest.raises(ValueError, match="candidate_corrections has unrecognised values"):
        _qc(tmp_path, candidate_corrections=("median_center",))
    with pytest.raises(ValueError, match="negative-control rows"):
        _qc(tmp_path, candidate_corrections=("control_robust_z",))
    request = _qc(
        tmp_path,
        candidate_corrections="control_robust_z,sphering",
        control_column="Metadata_control_type",
        control_label="negcon",
    )
    assert request.candidate_corrections == ("control_robust_z", "sphering")
    assert _qc(tmp_path, candidate_corrections=()).candidate_corrections == ()


@pytest.mark.unit
def test_qc_report_request_validates_embedding_methods(tmp_path):
    assert _qc(tmp_path, embedding_methods="pca,umap").embedding_methods == ("pca", "umap")
    with pytest.raises(ValueError, match="embedding_methods has unrecognised values"):
        _qc(tmp_path, embedding_methods=("phate",))


@pytest.mark.unit
def test_qc_report_request_validates_formats(tmp_path):
    assert _qc(tmp_path, formats=("html", "pdf")).formats == ("html", "pdf")
    with pytest.raises(ValueError, match="formats has unrecognised values"):
        _qc(tmp_path, formats=("docx",))
    with pytest.raises(ValueError, match="would write nothing"):
        _qc(tmp_path, formats=())
    with pytest.raises(ValueError, match="printed from the HTML"):
        _qc(tmp_path, formats=("json", "pdf"))


@pytest.mark.unit
def test_qc_report_request_rejects_an_unknown_hash_mode(tmp_path):
    with pytest.raises(ValueError, match="hash_inputs='md5' is not a recognised value"):
        _qc(tmp_path, hash_inputs="md5")


@pytest.mark.unit
@pytest.mark.parametrize("field_name", ["eps2_thresholds", "unit_omega2_thresholds", "classifier_skill_thresholds"])
def test_qc_report_request_validates_every_severity_rubric(tmp_path, field_name):
    assert getattr(_qc(tmp_path, **{field_name: [0.2, 0.4, 0.8]}), field_name) == (0.2, 0.4, 0.8)
    with pytest.raises(ValueError, match=f"{field_name}=.*three increasing cut-offs"):
        _qc(tmp_path, **{field_name: (0.4, 0.2, 0.8)})


@pytest.mark.unit
def test_qc_report_request_refuses_too_small_a_sample(tmp_path):
    assert _qc(tmp_path, max_cells_per_batch=100).max_cells_per_batch == 100
    with pytest.raises(ValueError, match="max_cells_per_batch=99 must be 100 or greater"):
        _qc(tmp_path, max_cells_per_batch=99)


@pytest.mark.unit
def test_qc_report_request_rejects_an_unknown_feature_family(tmp_path):
    with pytest.raises(ValueError, match="Unknown feature family"):
        _qc(tmp_path, feature_families="haralick")


# --- BatchCorrectionRequest --------------------------------------------------


@pytest.mark.unit
def test_batch_correction_request_defaults_write_to_the_viewer_workspace(tmp_path, monkeypatch):
    """Corrected tables go to the viewer workspace, never into the project."""
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    request = BatchCorrectionRequest(project_roots=[tmp_path / "plate_a"])

    assert request.method == "robust_z"
    assert request.workspace == "default"
    assert request.output_dir == (
        tmp_path / "home" / ".bfs2" / "data_viewer" / "workspaces" / "default" / "batch_corrected"
    )
    assert request.batch_columns == ("auto",)
    assert request.feature_families == ("all",)
    assert request.covariates == ()
    assert request.reference_batch == ""


@pytest.mark.unit
def test_batch_correction_request_output_dir_follows_the_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    request = BatchCorrectionRequest(project_roots=[tmp_path / "plate_a"], workspace="laser_set")
    assert request.output_dir.parent.name == "laser_set"


@pytest.mark.unit
def test_batch_correction_request_keeps_an_explicit_output_dir(tmp_path):
    assert _correction(tmp_path).output_dir == tmp_path / "corrected"


@pytest.mark.unit
def test_batch_correction_request_refuses_an_output_dir_inside_features(tmp_path):
    with pytest.raises(ValueError, match="inside"):
        _correction(tmp_path, output_dir=tmp_path / "plate_a" / "features")


@pytest.mark.unit
@pytest.mark.parametrize("workspace", ["", ".", "..", "a/b", "../escape"])
def test_batch_correction_request_refuses_a_workspace_that_is_not_a_folder_name(tmp_path, workspace):
    with pytest.raises(ValueError, match="plain folder name"):
        _correction(tmp_path, workspace=workspace)


@pytest.mark.unit
def test_batch_correction_request_rejects_an_unknown_method_naming_the_options(tmp_path):
    with pytest.raises(ValueError, match="method='zscore' is not a recognised value. Expected one of: robust_z"):
        _correction(tmp_path, method="zscore")


@pytest.mark.unit
@pytest.mark.parametrize("method", [m for m in CORRECTION_METHODS if m not in CONTROL_CORRECTIONS])
def test_batch_correction_request_accepts_methods_that_need_no_controls(tmp_path, method):
    assert _correction(tmp_path, method=method).method == method


@pytest.mark.unit
@pytest.mark.parametrize("method", CONTROL_CORRECTIONS)
def test_batch_correction_request_control_methods_need_controls(tmp_path, method):
    with pytest.raises(ValueError, match="negative-control rows"):
        _correction(tmp_path, method=method)
    request = _correction(tmp_path, method=method, control_column="Metadata_control_type", control_label="negcon")
    assert request.method == method


@pytest.mark.unit
def test_batch_correction_request_covariates_only_with_combat(tmp_path):
    assert _correction(tmp_path, method="combat", covariates="predicted_class").covariates == ("predicted_class",)
    with pytest.raises(ValueError, match="protected only by ComBat"):
        _correction(tmp_path, method="robust_z", covariates=("predicted_class",))


@pytest.mark.unit
def test_batch_correction_request_refuses_a_batch_map_beside_explicit_batch_columns(tmp_path):
    with pytest.raises(ValueError, match="both define the batch"):
        _correction(tmp_path, batch_map=str(tmp_path / "b.csv"), batch_columns="Metadata_Plate")


@pytest.mark.unit
def test_batch_correction_request_refuses_empty_roots(tmp_path):
    with pytest.raises(ValueError, match="at least one project root"):
        BatchCorrectionRequest(output_dir=tmp_path / "corrected")


@pytest.mark.unit
def test_batch_correction_request_needs_both_control_fields_or_neither(tmp_path):
    with pytest.raises(ValueError, match="must be set together"):
        _correction(tmp_path, control_label="negcon")


# --- Results -----------------------------------------------------------------


@pytest.mark.unit
def test_embedding_result_to_dict_stringifies_paths(tmp_path):
    result = EmbeddingResult(
        coords_path=tmp_path / "coords.parquet",
        n_embedded=100,
        n_total=250,
        sampled=True,
        features_used=["gpu_volume_um3_C0_nuclei"],
        dropped={"position": ["cp_Center_X_C0_cell"]},
        rows_dropped=4,
        explained_variance_ratio=[0.3, 0.1],
        cache_key="abc",
        cache_hit=True,
        timings={"PCA": 0.2},
    )

    data = result.to_dict()

    assert data["coords_path"] == str(tmp_path / "coords.parquet")
    assert data["n_embedded"] == 100
    assert data["sampled"] is True
    assert data["dropped"] == {"position": ["cp_Center_X_C0_cell"]}
    assert data["explained_variance_ratio"] == [0.3, 0.1]
    assert data["cache_hit"] is True
    assert data["success"] is True


@pytest.mark.unit
def test_embedding_result_defaults_serialise_without_paths():
    data = EmbeddingResult().to_dict()
    assert data["coords_path"] is None
    assert data["features_used"] == []
    assert data["cache_key"] == ""


@pytest.mark.unit
def test_qc_report_result_to_dict_stringifies_every_path(tmp_path):
    result = QCReportResult(
        output_dir=tmp_path,
        html_path=tmp_path / "qc_report.html",
        json_path=tmp_path / "qc_report.json",
        csv_paths={"feature_batch_severity": tmp_path / "feature_batch_severity.csv"},
        n_batches=4,
        overall_grade="severe",
        overall_group="intensity_C1",
        severity_counts={"severe": 1, "none": 5},
        batch_classifier_balanced_accuracy=0.57,
        chance_accuracy=0.25,
        recommendations=[{"id": "robust_z", "title": "Per-batch robust z"}],
        skipped_sections={"umap": "umap-learn is not installed"},
    )

    data = result.to_dict()

    assert data["output_dir"] == str(tmp_path)
    assert data["html_path"] == str(tmp_path / "qc_report.html")
    assert data["pdf_path"] is None
    assert data["csv_paths"] == {"feature_batch_severity": str(tmp_path / "feature_batch_severity.csv")}
    assert data["overall_grade"] == "severe"
    assert data["overall_group"] == "intensity_C1"
    assert data["severity_counts"] == {"severe": 1, "none": 5}
    assert data["batch_classifier_balanced_accuracy"] == 0.57
    assert data["recommendations"][0]["id"] == "robust_z"
    assert data["skipped_sections"] == {"umap": "umap-learn is not installed"}


@pytest.mark.unit
def test_qc_report_result_defaults_to_an_ungraded_report():
    data = QCReportResult().to_dict()
    assert data["overall_grade"] == "n/a"
    assert data["overall_group"] is None
    assert data["batch_classifier_balanced_accuracy"] is None
    assert data["csv_paths"] == {}


@pytest.mark.unit
def test_batch_correction_result_to_dict_stringifies_paths(tmp_path):
    result = BatchCorrectionResult(
        corrected_path=tmp_path / "features_corrected.parquet",
        provenance_path=tmp_path / "provenance.json",
        method="combat",
        n_rows=46_094,
        n_features_corrected=306,
        metrics_before={"ilisi": 0.17},
        metrics_after={"ilisi": 0.51},
        warnings=["batch b3 has 12 rows; left uncorrected"],
    )

    data = result.to_dict()

    assert data["corrected_path"] == str(tmp_path / "features_corrected.parquet")
    assert data["provenance_path"] == str(tmp_path / "provenance.json")
    assert data["method"] == "combat"
    assert data["n_features_corrected"] == 306
    assert data["metrics_after"] == {"ilisi": 0.51}
    assert data["warnings"] == ["batch b3 has 12 rows; left uncorrected"]


@pytest.mark.unit
def test_batch_correction_result_failure_is_not_success():
    result = BatchCorrectionResult(success=False, error_message="no features table")
    assert result.is_success() is False
    assert result.to_dict()["corrected_path"] is None


# --- Exports -----------------------------------------------------------------

_NEW_REQUESTS = ("EmbeddingRequest", "QCReportRequest", "BatchCorrectionRequest")
_NEW_RESULTS = ("EmbeddingResult", "QCReportResult", "BatchCorrectionResult")


@pytest.mark.unit
@pytest.mark.parametrize("name", _NEW_REQUESTS + _NEW_RESULTS)
def test_bfs2_types_exports_each_viewer_contract(name):
    module = req if name in _NEW_REQUESTS else res
    assert getattr(types_pkg, name) is getattr(module, name)
    assert name in types_pkg.__all__
    assert name in dir(types_pkg)
    assert name in module.__all__


@pytest.mark.unit
@pytest.mark.parametrize("request_cls", [EmbeddingRequest, QCReportRequest, BatchCorrectionRequest])
def test_viewer_requests_extend_base_request(request_cls):
    assert issubclass(request_cls, req.BaseRequest)


@pytest.mark.unit
@pytest.mark.parametrize("result_cls", [EmbeddingResult, QCReportResult, BatchCorrectionResult])
def test_viewer_results_extend_base_result(result_cls):
    assert issubclass(result_cls, res.BaseResult)
