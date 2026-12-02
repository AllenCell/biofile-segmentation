"""Unit tests for bfs2.analytics.dataset_traits (pure dataset facts for the Data Viewer)."""

from __future__ import annotations

import pytest

from bfs2.analytics.dataset_traits import (
    DatasetTraits,
    SceneSummary,
    build_dataset_traits,
    class_columns_from_schema,
    group_columns_from_schema,
    is_3d_from_schema,
    natural_sort_key,
    size_column_from_schema,
    well_column_from_schema,
)

pytestmark = pytest.mark.unit

VOLUME = "gpu_volume_um3_C1_nuclei_Denoised"
AREA = "gpu_area_um2_C1_nuclei_Denoised"
Z_CENTROID = "gpu_centroid_z_um_C1_nuclei_Denoised"
BASE_3D = ["scene_key", "object_id", "timepoint", "track_id", "parent_id", "predicted_class", VOLUME, Z_CENTROID]


def test_natural_sort_key_orders_scene_numbers_numerically():
    scenes = ["S10", "S2", "S1", "S0", "S11", "S20"]
    assert sorted(scenes, key=natural_sort_key) == ["S0", "S1", "S2", "S10", "S11", "S20"]


def test_natural_sort_key_handles_prefixes_case_and_none():
    values = ["Position_S10", "position_S2", None, "A1", "a01"]
    ordered = sorted(values, key=natural_sort_key)
    assert ordered[0] is None
    assert ordered.index("position_S2") < ordered.index("Position_S10")
    # A1 and a01 compare equal by their parts; the raw string breaks the tie deterministically.
    assert ordered.index("A1") < ordered.index("a01")


def test_natural_sort_key_never_compares_numbers_with_text():
    # Digit runs and text runs at the same position must not raise a TypeError.
    values = ["10", "S1", "1S", "x", "2²", ""]
    assert sorted(values, key=natural_sort_key)[0] == ""


def test_group_columns_from_schema_priority_order():
    cols = ["Metadata_Site", "Metadata_Plate", "scene_key", "Metadata_Compound", "Metadata_Well", "gpu_x"]
    assert group_columns_from_schema(cols) == (
        "Metadata_Well",
        "Metadata_Compound",
        "Metadata_Plate",
        "Metadata_Site",
        "scene_key",
    )


def test_group_columns_from_schema_condition_tokens_include_pert_and_dose():
    cols = ["Metadata_Batch", "Metadata_pert_iname", "Metadata_Treatment", "Metadata_DoseLabel"]
    assert group_columns_from_schema(cols) == (
        "Metadata_pert_iname",
        "Metadata_Treatment",
        "Metadata_DoseLabel",
        "Metadata_Batch",
    )


def test_group_columns_from_schema_types_exclude_numeric_metadata_but_keep_the_well():
    cols = ["Metadata_Well", "Metadata_Dose", "Metadata_Compound", "scene_key"]
    types = {"Metadata_Well": "BIGINT", "Metadata_Dose": "DOUBLE", "Metadata_Compound": "VARCHAR"}
    assert group_columns_from_schema(cols, types) == ("Metadata_Well", "Metadata_Compound", "scene_key")


def test_group_columns_from_schema_moves_single_valued_columns_last():
    cols = ["Metadata_Plate", "scene_key"]
    assert group_columns_from_schema(cols, distinct_counts={"Metadata_Plate": 1, "scene_key": 90}) == (
        "scene_key",
        "Metadata_Plate",
    )


def test_group_columns_from_schema_has_no_cardinality_cap():
    # The old categorical_columns() dropped scene_key above 50 scenes.
    assert group_columns_from_schema(["scene_key"], distinct_counts={"scene_key": 960}) == ("scene_key",)


def test_well_column_from_schema_is_case_insensitive():
    assert well_column_from_schema(["x", "metadata_well"]) == "metadata_well"
    assert well_column_from_schema(["Metadata_WellRow"]) is None


def test_class_columns_from_schema_needs_predictions_for_predicted_class():
    cols = ["predicted_class", "class__runB", "confidence"]
    assert class_columns_from_schema(cols, has_predictions=False) == ("class__runB",)
    assert class_columns_from_schema(cols, has_predictions=True) == ("predicted_class", "class__runB")


def test_size_column_from_schema_prefers_volume_then_area():
    assert size_column_from_schema([AREA, VOLUME]) == VOLUME
    assert size_column_from_schema(["x", AREA]) == AREA
    assert size_column_from_schema(["x"]) is None


@pytest.mark.parametrize(
    ("columns", "expected"),
    [
        ([VOLUME, Z_CENTROID], True),
        ([AREA, "gpu_centroid_y_um_C1"], False),
        ([AREA, "gpu_bbox_zmin_um_C1"], True),
        ([AREA, VOLUME], True),
        (["cp_AreaShape_Area"], True),
    ],
)
def test_is_3d_from_schema(columns, expected):
    assert is_3d_from_schema(columns) is expected


def test_build_dataset_traits_aggregates_every_scene_not_the_first():
    scenes = [
        SceneSummary("S0", n_objects=100, n_timepoints=1),
        SceneSummary("S1", n_objects=80, n_timepoints=1),
        SceneSummary("S10", n_objects=50, n_timepoints=12, n_tracks=7),
    ]
    t = build_dataset_traits(BASE_3D, scenes, has_lineage=True)
    assert (t.n_objects, t.n_scenes, t.max_timepoints, t.tracked_scenes, t.n_tracks) == (230, 3, 12, 1, 7)
    assert t.has_lineage is True
    assert t.is_timelapse is True


def test_build_dataset_traits_ignores_empty_scenes_and_counts_a_sceneless_table_once():
    t = build_dataset_traits(BASE_3D, [SceneSummary("", 40, 1), SceneSummary("S9", 0, 0)])
    assert (t.n_scenes, t.n_objects, t.max_timepoints) == (1, 40, 1)
    empty = build_dataset_traits(BASE_3D, [])
    assert (empty.n_scenes, empty.n_objects, empty.max_timepoints) == (0, 0, 0)


def test_build_dataset_traits_schema_fields():
    cols = [*BASE_3D, "confidence", "class__runB", "Metadata_Well", "Metadata_Compound"]
    t = build_dataset_traits(cols, [SceneSummary("S0", 5, 1)], has_predictions=True, has_confidence=True)
    assert t.size_col == VOLUME
    assert t.is_3d is True and t.dims == "3d"
    assert t.well_col == "Metadata_Well"
    assert t.group_cols == ("Metadata_Well", "Metadata_Compound", "scene_key")
    assert t.class_cols == ("predicted_class", "class__runB")
    assert t.class_col == "predicted_class"
    assert t.has_confidence is True


def test_build_dataset_traits_confidence_needs_predictions():
    t = build_dataset_traits(BASE_3D, [SceneSummary("S0", 5, 1)], has_predictions=False, has_confidence=True)
    assert t.has_predictions is False
    assert t.has_confidence is False
    assert t.class_col is None


def test_build_dataset_traits_2d_table():
    cols = ["scene_key", "timepoint", AREA, "gpu_centroid_x_um_C1", "gpu_centroid_y_um_C1"]
    t = build_dataset_traits(cols, [SceneSummary("S0", 5, 1)])
    assert t.is_3d is False and t.dims == "2d"
    assert t.size_col == AREA


def test_build_dataset_traits_dataset_count_defaults_to_one():
    t = build_dataset_traits(BASE_3D, [SceneSummary("S0", 5, 1)])
    assert t.n_datasets == 1 and t.is_multi_dataset is False
    multi = build_dataset_traits(BASE_3D, [SceneSummary("S0", 5, 1)], n_datasets=3)
    assert multi.is_multi_dataset is True
    assert build_dataset_traits(BASE_3D, [], n_datasets=0).n_datasets == 1


def test_dataset_traits_is_frozen():
    t = build_dataset_traits(BASE_3D, [SceneSummary("S0", 5, 1)])
    assert isinstance(t, DatasetTraits)
    with pytest.raises(AttributeError):
        t.n_objects = 1  # type: ignore[misc]
