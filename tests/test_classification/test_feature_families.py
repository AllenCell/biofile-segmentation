"""The feature-family column filter: one selector shared by the classifier, the benchmark and the GUI picker.

``FeatureLoader`` took every numeric column, so once the embedding phase wrote ``emb_*`` next to
``gpu_*`` and ``cp_*`` a classifier could not be trained on embeddings alone, or on BFS features
alone, from any entry point. The filter lives in the loader so the CLI, the API, the GUI and the
benchmark all read the same names (``gpu``, ``cp``, ``emb``, ``emb:<model>``, unions).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from bfs2.classification.feature_loader import (  # noqa: E402
    FeatureLoader,
    StreamingFeatureLoader,
    embedding_model_families,
    feature_family_columns,
    parse_feature_families,
    select_feature_families,
)

pytestmark = pytest.mark.unit

COLUMNS = [
    "scene_id",
    "timepoint",
    "object_id",
    "gpu_volume_um3_C0_nuclei",
    "gpu_int_mean_C1_nuclei",
    "cp_AreaShape_Solidity_C0_nuclei",
    "emb_celldino3d_mitotic_v1_0",
    "emb_celldino3d_mitotic_v1_1",
    "emb_dinov2_0",
    "Metadata_Well",
]


def _table(n: int = 24) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({c: rng.normal(size=n) for c in COLUMNS if c not in ("scene_id", "timepoint", "object_id")})
    frame.insert(0, "object_id", np.arange(1, n + 1))
    frame.insert(0, "timepoint", 1)
    frame.insert(0, "scene_id", "S0")
    frame["Metadata_Well"] = "A01"
    return frame


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", []),
        (None, []),
        ("gpu", ["gpu"]),
        ("gpu, cp", ["gpu", "cp"]),
        ("gpu+cp", ["gpu", "cp"]),
        (["emb:celldino3d_mitotic_v1", "gpu"], ["emb:celldino3d_mitotic_v1", "gpu"]),
    ],
)
def test_parse_feature_families_accepts_commas_unions_and_lists(value, expected):
    assert parse_feature_families(value) == expected


def test_feature_family_columns_by_prefix_model_and_all():
    assert feature_family_columns(COLUMNS, "gpu") == ["gpu_volume_um3_C0_nuclei", "gpu_int_mean_C1_nuclei"]
    assert feature_family_columns(COLUMNS, "cp") == ["cp_AreaShape_Solidity_C0_nuclei"]
    assert feature_family_columns(COLUMNS, "emb") == [
        "emb_celldino3d_mitotic_v1_0",
        "emb_celldino3d_mitotic_v1_1",
        "emb_dinov2_0",
    ]
    assert feature_family_columns(COLUMNS, "emb:celldino3d_mitotic_v1") == [
        "emb_celldino3d_mitotic_v1_0",
        "emb_celldino3d_mitotic_v1_1",
    ]
    assert feature_family_columns(COLUMNS, "all") == COLUMNS
    with pytest.raises(ValueError, match="Unknown feature family 'texture'"):
        feature_family_columns(COLUMNS, "texture")
    with pytest.raises(ValueError, match="Unknown feature family"):
        feature_family_columns(COLUMNS, "emb:")


def test_select_feature_families_is_a_union_in_table_order_and_blank_keeps_everything():
    assert select_feature_families(COLUMNS, "") == COLUMNS
    assert select_feature_families(COLUMNS, "cp,gpu") == [
        "gpu_volume_um3_C0_nuclei",
        "gpu_int_mean_C1_nuclei",
        "cp_AreaShape_Solidity_C0_nuclei",
    ]
    assert select_feature_families(COLUMNS, "emb:dinov2+emb:celldino3d_mitotic_v1") == [
        "emb_celldino3d_mitotic_v1_0",
        "emb_celldino3d_mitotic_v1_1",
        "emb_dinov2_0",
    ]


def test_select_feature_families_refuses_a_family_with_no_column():
    """Training on zero columns must be a refusal that names what the table does hold."""
    with pytest.raises(
        ValueError,
        match=r"'emb:other' matches no feature column.*Families present.*embedding models: emb:celldino3d_mitotic_v1, emb:dinov2",
    ):
        select_feature_families(COLUMNS, "gpu,emb:other")


def test_validate_feature_families_checks_names_without_a_table():
    from bfs2.classification.feature_loader import validate_feature_families

    assert validate_feature_families("gpu+emb:x, all") == ["gpu", "emb:x", "all"]
    assert validate_feature_families("") == []
    with pytest.raises(ValueError, match="Unknown feature family 'gpux'"):
        validate_feature_families("gpux")


def test_classification_request_refuses_an_unknown_family_at_construction(tmp_path):
    """A CSV string becomes a checked field, like every other CSV enum."""
    from bfs2.types.requests import ClassificationRequest

    assert (
        ClassificationRequest(
            features_path=tmp_path / "f.parquet", output_dir=tmp_path, feature_families="emb:m"
        ).feature_families
        == "emb:m"
    )
    with pytest.raises(ValueError, match="Unknown feature family 'texture'"):
        ClassificationRequest(features_path=tmp_path / "f.parquet", output_dir=tmp_path, feature_families="texture")


def test_embedding_model_families_lists_each_model_once_in_first_seen_order():
    assert embedding_model_families(COLUMNS) == ["emb:celldino3d_mitotic_v1", "emb:dinov2"]
    assert embedding_model_families(["gpu_a", "cp_b"]) == []


def test_feature_loader_filters_detected_columns_by_family():
    loader = FeatureLoader(_table(), feature_families="emb")
    assert loader.feature_columns == ["emb_celldino3d_mitotic_v1_0", "emb_celldino3d_mitotic_v1_1", "emb_dinov2_0"]
    assert FeatureLoader(_table()).feature_columns[:2] == ["gpu_volume_um3_C0_nuclei", "gpu_int_mean_C1_nuclei"]
    with pytest.raises(ValueError, match="matches no feature column"):
        FeatureLoader(_table().drop(columns=["cp_AreaShape_Solidity_C0_nuclei"]), feature_families="cp")


def test_feature_loader_filter_applies_to_explicit_columns_too():
    loader = FeatureLoader(_table(), feature_columns=["gpu_int_mean_C1_nuclei", "emb_dinov2_0"], feature_families="gpu")
    assert loader.feature_columns == ["gpu_int_mean_C1_nuclei"]


def test_streaming_loader_filters_like_the_in_memory_loader(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "features.parquet"
    _table().to_parquet(path, index=False)
    streaming = StreamingFeatureLoader(path, feature_families="gpu+emb:dinov2")
    whole = FeatureLoader(_table(), feature_families="gpu+emb:dinov2")
    assert (
        streaming.feature_columns
        == whole.feature_columns
        == [
            "gpu_volume_um3_C0_nuclei",
            "gpu_int_mean_C1_nuclei",
            "emb_dinov2_0",
        ]
    )


def test_streaming_loader_detects_only_within_the_requested_families(tmp_path, monkeypatch):
    """The text-column scan is the expensive part of detection; a filtered loader must not read the
    columns it is about to drop."""
    pytest.importorskip("pyarrow")
    from bfs2.classification import feature_table

    table = _table()
    table["cp_Texture_text"] = ["1.0"] * len(table)  # a text column cp detection would have to scan
    path = tmp_path / "features.parquet"
    table.to_parquet(path, index=False)
    scanned: list[list[str]] = []
    original = feature_table.FeatureTable.iter_frames

    def recording(self, columns=None, *args, **kwargs):
        scanned.append(list(columns) if columns is not None else [])
        return original(self, columns, *args, **kwargs)

    monkeypatch.setattr(feature_table.FeatureTable, "iter_frames", recording)
    loader = StreamingFeatureLoader(path, feature_families="emb")
    assert loader.feature_columns == ["emb_celldino3d_mitotic_v1_0", "emb_celldino3d_mitotic_v1_1", "emb_dinov2_0"]
    assert not any("cp_Texture_text" in cols for cols in scanned), scanned
    assert StreamingFeatureLoader(path).feature_columns[-1] == "cp_Texture_text", (
        "unfiltered detection still coerces it"
    )


def test_run_classification_trains_only_on_the_requested_families(tmp_path):
    """``ClassificationRequest.feature_families`` reaches the loader: the saved model knows only gpu_* names."""
    pytest.importorskip("pyarrow")
    from bfs2.api import run_classification
    from bfs2.classification.annotation_manager import CellAnnotationManager
    from bfs2.classification.classifier_trainer import ClassifierTrainer
    from bfs2.types.requests import ClassificationRequest

    table = _table(60)
    table["gpu_volume_um3_C0_nuclei"] = (
        np.where(table["object_id"] <= 30, 1.0, 5.0) + table["gpu_int_mean_C1_nuclei"] * 0.1
    )
    features_path = tmp_path / "features.parquet"
    table.to_parquet(features_path, index=False)
    manager = CellAnnotationManager()
    for i in range(1, 41):
        manager.annotate(object_id=i, timepoint=1, class_label="A" if i <= 30 else "B")
    annotations_path = tmp_path / "annotations.json"
    manager.save(annotations_path)

    result = run_classification(
        ClassificationRequest(
            features_path=features_path,
            output_dir=tmp_path / "out",
            annotations_path=annotations_path,
            classifier_type="random_forest",
            use_gpu=False,
            cross_validation_folds=2,
            feature_families="gpu",
        )
    )
    assert result.success, result.error_message
    model_path = tmp_path / "out" / "classification" / "model.pkl"
    trainer = ClassifierTrainer.load(model_path)
    assert trainer.feature_names == ["gpu_volume_um3_C0_nuclei", "gpu_int_mean_C1_nuclei"]

    # Prediction with that model ignores the families: the model names its own columns, and a filter
    # that excluded them ("emb" here) would otherwise make the table look as if it lacked them.
    predicted = run_classification(
        ClassificationRequest(
            features_path=features_path,
            output_dir=tmp_path / "out2",
            model_path=model_path,
            use_gpu=False,
            feature_families="emb",
        )
    )
    assert predicted.success, predicted.error_message
