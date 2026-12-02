"""Unit tests for bfs2.analytics.feature_semantics.

Column names are the real ones from the test projects: the 25-scene plate (gpu columns carry the
``_BROffsetCorrected_AttenuationCorrected_Denoised_Crop`` chain), the lattice timelapse (cp
Haralick texture), the 90-scene mitotic plate (cp names without unit tags, gpu centroids in
voxels), the tracked lls lumenoid and the 2-D stand-in (``gpu_area_um2``).
"""

from __future__ import annotations

import json

import pytest

from bfs2.analytics.feature_semantics import (
    DATA_TYPES,
    FAMILIES,
    PROFILE_FAMILIES,
    ColumnResolutionError,
    SceneTokens,
    classify_column,
    common_suffix,
    group_features,
    grouped_select_data,
    infer_data_type,
    measurement_columns,
    plottable_columns,
    resolve_column,
    scene_tokens,
    search_features,
)

CHAIN = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
_GPU_METRICS = (
    "int_mean",
    "int_std",
    "volume_um3",
    "centroid_z_um",
    "centroid_y_um",
    "centroid_x_um",
    "bbox_zmin_um",
    "bbox_zmax_um",
    "bbox_ymin_um",
    "bbox_ymax_um",
    "bbox_xmin_um",
    "bbox_xmax_um",
)
_CP_MEASURES = (
    "Intensity_IntegratedIntensity",
    "Intensity_MeanIntensity",
    "Intensity_MeanIntensityEdge",
    "Intensity_MassDisplacement",
    "Intensity_MADIntensity",
    "Location_CenterMassIntensity_X",
    "Location_MaxIntensity_Z",
    "Zernike_3_1_XY",
    "Zernike_9_9_XZ",
    "MinFeretDiameter_XY",
    "MaxFeretDiameter_YZ",
    "NumberOfNeighbors",
    "PercentTouching",
    "NeighborLabelIDs",
    "FirstClosestDistance",
    "AngleBetweenNeighbors",
    "Volume_voxel",
    "BoundingBoxVolume_voxel",
    "ConvexArea",
    "EquivalentDiameter",
    "Solidity",
    "Center_X_voxel",
    "BoundingBoxMinimum_X_voxel",
    "SurfaceArea_um2",
    "Sphericity_unitless",
    "Center_X_um",
    "Volume_um3",
    "BoundingBoxVolume_um3",
)


def _plate_columns() -> list[str]:
    """The 25-scene plate's schema shape: ids, chained gpu columns, then cp columns."""
    cols = ["scene_id", "timepoint", "object_id"]
    for comp in ("nuclei", "cell"):
        for metric in _GPU_METRICS:
            for ch in (0, 1):
                cols.append(f"gpu_{metric}_C{ch}_{comp}_{CHAIN}")
    for comp in ("nuclei", "cell"):
        for ch in (0, 1):
            cols.extend(f"cp_{m}_C{ch}_{comp}" for m in _CP_MEASURES)
    return cols


LLS_COLUMNS = [
    "scene_id",
    "timepoint",
    "object_id",
    "gpu_int_mean_C0_nuclei",
    "gpu_int_std_C0_nuclei",
    "gpu_int_mean_C1_nuclei",
    "gpu_volume_um3_C0_nuclei",
    "gpu_volume_um3_C1_nuclei",
    "gpu_centroid_z_um_C0_nuclei",
    "gpu_bbox_xmax_um_C1_nuclei",
    "track_id",
    "parent_id",
    "scene_key",
    "predicted_class",
    "confidence",
    "trk_displacement",
    "trk_final_age",
    "trk_volume_ratio_to_median",
    "trk_parent_object_number",
]

LATTICE_TEXTURE = [
    f"cp_{m}_3_0{a}_64_C1_nuclei"
    for m in (
        "AngularSecondMoment",
        "Contrast",
        "Correlation",
        "Variance",
        "InverseDifferenceMoment",
        "SumAverage",
        "SumVariance",
        "SumEntropy",
        "Entropy",
        "DifferenceVariance",
        "DifferenceEntropy",
        "InfoMeas1",
        "InfoMeas2",
    )
    for a in range(4)
]


# --------------------------------------------------------------------------- classify_column


@pytest.mark.unit
@pytest.mark.parametrize(
    ("column", "source", "family", "channel", "compartment", "unit", "numeric_hint"),
    [
        (f"gpu_volume_um3_C0_nuclei_{CHAIN}", "gpu", "morphology", "C0", "nuclei", "µm³", True),
        (f"gpu_int_mean_C1_cell_{CHAIN}", "gpu", "intensity", "C1", "cell", None, True),
        (f"gpu_area_um2_C0_nuclei_{CHAIN}", "gpu", "morphology", "C0", "nuclei", "µm²", True),
        ("gpu_centroid_z_um_C0_nuclei", "gpu", "location", "C0", "nuclei", "µm", True),
        ("gpu_centroid_z_C2_nuclei", "gpu", "location", "C2", "nuclei", None, True),
        ("gpu_voxels_C0_nuclei", "gpu", "morphology", "C0", "nuclei", "voxel", True),
        ("cp_Contrast_3_00_64_C1_nuclei", "cp", "texture", "C1", "nuclei", None, True),
        ("cp_Entropy_3_03_64_C2_nuclei", "cp", "texture", "C2", "nuclei", None, True),
        ("cp_Correlation_3_00_64_C1_nuclei", "cp", "texture", "C1", "nuclei", None, True),
        ("cp_Granularity_3_C0_cell", "cp", "texture", "C0", "cell", None, True),
        ("cp_Correlation_Pearson_C0xC1_nuclei", "cp", "intensity", "C0xC1", "nuclei", None, True),
        ("cp_Location_CenterMassIntensity_X_C1_nuclei", "cp", "location", "C1", "nuclei", None, True),
        ("cp_Intensity_MeanIntensity_C0_nuclei", "cp", "intensity", "C0", "nuclei", None, True),
        ("cp_RadialDistribution_ZernikeMagnitude_0_0_C1_nuclei", "cp", "intensity", "C1", "nuclei", None, True),
        ("cp_NeighborLabelIDs_C0_nuclei", "cp", "neighbors", "C0", "nuclei", None, False),
        ("cp_NumberOfNeighbors_C0_nuclei", "cp", "neighbors", "C0", "nuclei", None, True),
        ("cp_Volume_um3_C0_nuclei", "cp", "morphology", "C0", "nuclei", "µm³", True),
        ("cp_Volume_C0_nuclei", "cp", "morphology", "C0", "nuclei", None, True),
        ("cp_Sphericity_unitless_C0_nuclei", "cp", "morphology", "C0", "nuclei", None, True),
        ("cp_Center_X_voxel_C0_nuclei", "cp", "location", "C0", "nuclei", "voxel", True),
        ("cp_Center_Z_C2_cell", "cp", "location", "C2", "cell", None, True),
        ("cp_BoundingBoxMinimum_X_voxel_C0_cell", "cp", "location", "C0", "cell", "voxel", True),
        ("cp_BoundingBoxVolume_um3_C0_cell", "cp", "morphology", "C0", "cell", "µm³", True),
        ("cp_Zernike_3_1_XY_C0_nuclei", "cp", "morphology", "C0", "nuclei", None, True),
        ("cp_MaxFeretDiameter_XZ_C1_cell", "cp", "morphology", "C1", "cell", None, True),
        ("cp_FirstClosestObjectNumber_C0_nuclei", "cp", "id", "C0", "nuclei", None, True),
        ("nuclei_C0_C1_log2ratio", "other", "intensity", "C0xC1", "nuclei", None, True),
        ("trk_final_age", "other", "tracking", None, None, None, True),
        ("trk_parent_object_number", "other", "id", None, None, None, True),
        ("class__x", "other", "classifier", None, None, None, False),
        ("conf__x", "other", "classifier", None, None, None, True),
        ("predicted_class", "other", "classifier", None, None, None, False),
        ("predicted_class_id", "other", "classifier", None, None, None, False),
        ("confidence", "other", "classifier", None, None, None, True),
        ("prob_apoptotic", "other", "classifier", None, None, None, True),
        ("emb_0", "emb", "embedding", None, None, None, True),
        ("emb_dinov2_12", "emb", "embedding", None, None, None, True),
        ("scene_id", "other", "id", None, None, None, False),
        ("scene_key", "other", "id", None, None, None, False),
        ("object_id", "other", "id", None, None, None, True),
        ("timepoint", "other", "id", None, None, None, True),
        ("track_id", "other", "id", None, None, None, True),
        ("Metadata_Well", "other", "metadata", None, None, None, None),
        ("dataset_id", "other", "metadata", None, None, None, False),
        ("Unnamed: 0", "other", "other", None, None, None, None),
    ],
)
def test_classify_column_real_names(column, source, family, channel, compartment, unit, numeric_hint):
    info = classify_column(column)
    assert (info.source, info.family, info.channel, info.compartment, info.unit, info.numeric_hint) == (
        source,
        family,
        channel,
        compartment,
        unit,
        numeric_hint,
    )


@pytest.mark.unit
def test_parse_gpu_feature_with_image_chain():
    info = classify_column(f"gpu_int_mean_C0_nuclei_{CHAIN}")
    assert info.image_chain == CHAIN
    assert info.stem == "gpu_int_mean_C0_nuclei"
    assert info.measurement == "Mean intensity"
    assert info.group == "GPU › Intensity › C0 nuclei"


@pytest.mark.unit
def test_parse_cp_feature_with_unit():
    info = classify_column("cp_SurfaceArea_um2_C1_cell")
    assert (info.family, info.measurement, info.unit) == ("morphology", "Surface Area", "µm²")
    assert info.image_chain is None
    assert info.stem == "cp_SurfaceArea_um2_C1_cell"


@pytest.mark.unit
def test_short_label_drops_image_chain():
    info = classify_column(f"gpu_volume_um3_C0_nuclei_{CHAIN}")
    assert info.short_label == "Volume · µm³ · C0 nuclei"
    assert "Corrected" not in info.short_label


@pytest.mark.unit
def test_short_label_humanizes_cp_names():
    assert classify_column("cp_Intensity_MADIntensity_C0_nuclei").short_label == "MAD Intensity · C0 nuclei"
    assert (
        classify_column("cp_RadialDistribution_ZernikeMagnitude_0_0_C1_nuclei").short_label
        == "Radial Zernike Magnitude 0 0 · C1 nuclei"
    )
    assert classify_column("trk_final_age").short_label == "Final age"
    assert classify_column("Metadata_Well").short_label == "Well"


@pytest.mark.unit
def test_unparseable_name_falls_back_to_raw():
    info = classify_column("my custom column")
    assert (info.family, info.source, info.short_label, info.group) == ("other", "other", "my custom column", "Other")
    assert info.numeric_hint is None
    assert not info.is_measurement


@pytest.mark.unit
def test_unknown_cp_measure_is_other_not_morphology():
    """split_feature_groups files every unmatched name under morphology; this parser must not."""
    info = classify_column("cp_SomeFutureMeasure_C0_nuclei")
    assert (info.source, info.family, info.channel) == ("cp", "other", "C0")


@pytest.mark.unit
def test_haralick_texture_never_lands_in_morphology():
    families = {classify_column(c).family for c in LATTICE_TEXTURE}
    assert families == {"texture"}


@pytest.mark.unit
def test_classify_column_accepts_non_string_names():
    assert classify_column(3).column == "3"
    assert classify_column(3).family == "other"


@pytest.mark.unit
def test_column_info_to_dict_is_json_serializable_and_flags_measurements():
    info = classify_column(f"gpu_volume_um3_C0_nuclei_{CHAIN}")
    payload = info.to_dict()
    assert json.loads(json.dumps(payload))["family"] == "morphology"
    assert info.is_measurement
    assert not classify_column("cp_NeighborLabelIDs_C0_nuclei").is_measurement
    assert not classify_column("object_id").is_measurement


@pytest.mark.unit
def test_prefix_constants_mirror_track_data():
    """The mirrored prefixes must match track_data's (this module cannot import it: pandas)."""
    from bfs2.analytics import feature_semantics as fs
    from bfs2.analytics import track_data

    assert fs._PER_RUN_CLASS_PREFIX == track_data.PER_RUN_CLASS_PREFIX
    assert fs._PER_RUN_CONF_PREFIX == track_data.PER_RUN_CONF_PREFIX
    assert fs._TRACKING_STAT_PREFIX == track_data.TRACKING_STAT_PREFIX


# --------------------------------------------------------------------------- common_suffix / resolve_column


@pytest.mark.unit
def test_common_suffix_finds_the_chain_on_plate_names():
    assert common_suffix(_plate_columns()) == "_BROffsetCorrected_AttenuationCorrected_Denoised_Crop"


@pytest.mark.unit
def test_common_suffix_empty_without_a_repeated_chain():
    assert common_suffix(LLS_COLUMNS) == ""
    assert common_suffix([f"gpu_int_mean_C0_nuclei_{CHAIN}", "cp_Volume_C0_nuclei"]) == ""


@pytest.mark.unit
def test_common_suffix_picks_the_more_common_chain():
    cols = [f"gpu_int_mean_C{c}_nuclei_A_Crop" for c in range(3)] + [f"gpu_int_std_C{c}_nuclei_B" for c in range(2)]
    assert common_suffix(cols) == "_A_Crop"


@pytest.mark.unit
def test_resolve_column_exact_and_unique_stem():
    cols = _plate_columns()
    assert resolve_column("cp_Volume_um3_C0_nuclei", cols) == "cp_Volume_um3_C0_nuclei"
    assert resolve_column("gpu_volume_um3_C0_nuclei", cols) == f"gpu_volume_um3_C0_nuclei_{CHAIN}"
    assert resolve_column("  GPU_VOLUME_UM3_C0_NUCLEI ", cols) == f"gpu_volume_um3_C0_nuclei_{CHAIN}"


@pytest.mark.unit
def test_resolve_column_unique_prefix_and_exact_beats_prefix():
    assert resolve_column("gpu_int_std_C0", LLS_COLUMNS) == "gpu_int_std_C0_nuclei"
    cols = ["gpu_int_mean_C0_nuclei_Raw", "gpu_int_mean_C0_nuclei_Raw_Crop"]
    assert resolve_column("gpu_int_mean_C0_nuclei_Raw", cols) == "gpu_int_mean_C0_nuclei_Raw"
    # A prefix must end on a "_" boundary: "gpu_int_me" is not a stem of anything.
    with pytest.raises(ColumnResolutionError, match="Unknown column"):
        resolve_column("gpu_int_me", LLS_COLUMNS)


@pytest.mark.unit
def test_resolve_column_ambiguous_stem_lists_candidates():
    cols = _plate_columns()
    with pytest.raises(ColumnResolutionError, match="ambiguous") as excinfo:
        resolve_column("gpu_volume_um3_C0", cols)
    assert set(excinfo.value.candidates) == {
        f"gpu_volume_um3_C0_nuclei_{CHAIN}",
        f"gpu_volume_um3_C0_cell_{CHAIN}",
    }
    two_chains = ["gpu_int_mean_C0_nuclei_A", "gpu_int_mean_C0_nuclei_B"]
    with pytest.raises(ColumnResolutionError) as excinfo:
        resolve_column("gpu_int_mean_C0_nuclei", two_chains)
    assert excinfo.value.candidates == tuple(two_chains)


@pytest.mark.unit
def test_resolve_column_unknown_suggests_close_matches():
    with pytest.raises(ColumnResolutionError, match="Did you mean") as excinfo:
        resolve_column("gpu_volume_um3_C0_nucleus", _plate_columns())
    assert "gpu_volume_um3_C0_nuclei" in excinfo.value.suggestions
    with pytest.raises(ColumnResolutionError, match="No close match") as excinfo:
        resolve_column("zzzz", ["object_id"])
    assert excinfo.value.suggestions == ()
    assert isinstance(excinfo.value, ValueError)


# --------------------------------------------------------------------------- grouping, labels, search


@pytest.mark.unit
def test_grouped_select_data_groups_by_family_channel_compartment():
    data = grouped_select_data(_plate_columns())
    groups = [g["group"] for g in data]
    assert groups[0] == "GPU › Morphology › C0 nuclei"
    assert "CP › Texture › C0 nuclei" not in groups
    assert groups.index("GPU › Intensity › C0 nuclei") < groups.index("CP › Morphology › C0 nuclei")
    assert groups.index("CP › Morphology › C0 nuclei") < groups.index("CP › Intensity › C0 nuclei")
    assert groups[-1] == "Identifiers"
    by_group = {g["group"]: g["items"] for g in data}
    assert {"value": f"gpu_int_mean_C0_nuclei_{CHAIN}", "label": "Mean intensity · C0 nuclei"} in by_group[
        "GPU › Intensity › C0 nuclei"
    ]
    values = [item["value"] for g in data for item in g["items"]]
    assert sorted(values) == sorted(_plate_columns())


@pytest.mark.unit
def test_grouped_select_data_labels_are_unique():
    cols = [
        f"gpu_volume_um3_C0_nuclei_{CHAIN}",
        "cp_Volume_um3_C0_nuclei",
        "gpu_int_mean_C0_nuclei_A",
        "gpu_int_mean_C0_nuclei_B",
    ]
    labels = {item["value"]: item["label"] for g in grouped_select_data(cols) for item in g["items"]}
    assert labels[f"gpu_volume_um3_C0_nuclei_{CHAIN}"] == "Volume · µm³ · C0 nuclei · GPU"
    assert labels["cp_Volume_um3_C0_nuclei"] == "Volume · µm³ · C0 nuclei · CP"
    assert labels["gpu_int_mean_C0_nuclei_A"] == "Mean intensity · C0 nuclei · GPU · A"
    assert labels["gpu_int_mean_C0_nuclei_B"] == "Mean intensity · C0 nuclei · GPU · B"


@pytest.mark.unit
def test_group_features_counts_and_dedupes():
    groups = group_features([*LLS_COLUMNS, "object_id"])
    assert [i.column for i in groups["Identifiers"]] == [
        "scene_id",
        "timepoint",
        "object_id",
        "track_id",
        "parent_id",
        "scene_key",
        "trk_parent_object_number",
    ]
    assert len(groups["Tracking"]) == 3
    assert len(groups["GPU › Morphology › C0 nuclei"]) == 1
    assert list(groups)[-1] == "Identifiers"


@pytest.mark.unit
def test_search_multiword_tokens_match():
    cols = _plate_columns()
    hits = [i.column for i in search_features("C0 nuclei mean", cols)]
    assert hits[0] == f"gpu_int_mean_C0_nuclei_{CHAIN}"
    assert "cp_Intensity_MeanIntensity_C0_nuclei" in hits
    assert all("_C0_nuclei" in c for c in hits)
    assert not any("_cell" in c or "_C1_" in c for c in hits)


@pytest.mark.unit
def test_search_ranks_field_matches_above_substrings():
    cols = ["cp_Intensity_MeanIntensity_C1_nuclei", "cp_Location_CenterMassIntensity_X_C1_nuclei"]
    assert [i.column for i in search_features("intensity", cols)] == cols
    assert [i.column for i in search_features("location", reversed(cols))][0] == cols[1]


@pytest.mark.unit
def test_search_empty_query_limit_and_exact_name():
    cols = _plate_columns()
    assert [i.column for i in search_features("  ", cols)] == cols
    assert len(search_features("", cols, limit=5)) == 5
    assert len(search_features("volume", cols, limit=2)) == 2
    assert search_features("object_id", cols)[0].column == "object_id"
    assert search_features("no such thing", cols) == []


# --------------------------------------------------------------------------- column sets


@pytest.mark.unit
def test_plottable_columns_excludes_list_and_all_null():
    cols = ["cp_NeighborLabelIDs_C0_nuclei", "cp_Volume_um3_C0_nuclei", "confidence", "Metadata_Plate", "timepoint"]
    kept = plottable_columns(
        cols,
        non_null_counts={"confidence": 0, "cp_Volume_um3_C0_nuclei": 9815},
        distinct_counts={"Metadata_Plate": 1, "cp_Volume_um3_C0_nuclei": 9000},
    )
    assert kept == ["cp_Volume_um3_C0_nuclei", "timepoint"]
    assert plottable_columns(cols) == [c for c in cols if "NeighborLabelIDs" not in c]


@pytest.mark.unit
def test_measurement_columns_default_profile_set():
    cols = _plate_columns() + LLS_COLUMNS[10:] + ["emb_dinov2_0", "Metadata_Well"]
    picked = measurement_columns(cols)
    families = {classify_column(c).family for c in picked}
    assert families == {"morphology", "intensity", "neighbors"}
    assert "cp_NeighborLabelIDs_C0_nuclei" not in picked
    assert f"gpu_centroid_x_um_C0_nuclei_{CHAIN}" not in picked
    assert f"gpu_volume_um3_C0_nuclei_{CHAIN}" in picked
    assert set(PROFILE_FAMILIES) <= set(FAMILIES)


@pytest.mark.unit
def test_measurement_columns_custom_families_and_validation():
    cols = LLS_COLUMNS + ["emb_dinov2_0", "emb_dinov2_1"]
    assert measurement_columns(cols, families=["embedding"]) == ["emb_dinov2_0", "emb_dinov2_1"]
    assert measurement_columns(cols, families=("tracking",)) == [
        "trk_displacement",
        "trk_final_age",
        "trk_volume_ratio_to_median",
    ]
    with pytest.raises(ValueError, match="Unknown feature families \\['shape'\\]"):
        measurement_columns(cols, families=["morphology", "shape"])


@pytest.mark.unit
def test_two_d_area_names_classify_as_morphology():
    cols = [f"gpu_area_um2_C{c}_{comp}_{CHAIN}" for c in (0, 1) for comp in ("nuclei", "cell")]
    infos = [classify_column(c) for c in cols]
    assert {i.family for i in infos} == {"morphology"}
    assert infos[0].short_label == "Area · µm² · C0 nuclei"


# --------------------------------------------------------------------------- scenes and data type


@pytest.mark.unit
@pytest.mark.parametrize(
    ("scene_id", "expected"),
    [
        (
            "3500008161_20251118_Nikon1_25.23_40.6_S12",
            SceneTokens("3500008161", "20251118", "Nikon1", "S12", ("25.23", "40.6")),
        ),
        (
            "3500008437_20260217_Nikon0_1stpass_S0",
            SceneTokens("3500008437", "20260217", "Nikon0", "S0", ("1stpass",)),
        ),
        (
            "20260220_H2B lumenoid_concatenated_4 stacks_5min_tp100-399_S0",
            SceneTokens(
                None, "20260220", None, "S0", ("H2B lumenoid", "concatenated", "4 stacks", "5min", "tp100-399")
            ),
        ),
        ("3500008161_20251399_Nikon1_S3", SceneTokens("3500008161", None, "Nikon1", "S3", ("20251399",))),
        ("Position_S3", SceneTokens(None, None, None, "S3", ("Position",))),
        ("plate_B02_tp100_Zeiss2_S1", SceneTokens(None, None, "Zeiss2", "S1", ("plate", "B02", "tp100"))),
        ("S1_S2", SceneTokens(None, None, None, "S2", ("S1",))),
        ("", SceneTokens(None, None, None, None, ())),
        (None, SceneTokens(None, None, None, None, ())),
    ],
)
def test_scene_tokens(scene_id, expected):
    tokens = scene_tokens(scene_id)
    assert tokens == expected
    assert tokens.source == "parsed"
    assert json.loads(json.dumps(tokens.to_dict()))["scene"] == expected.scene


@pytest.mark.unit
def test_scene_tokens_rejects_implausible_years():
    assert scene_tokens("10000101_S0").date is None
    assert scene_tokens("19891231_S0").date is None
    assert scene_tokens("19900101_S0").date == "19900101"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("n_timepoints", "n_tracked_rows", "n_scenes", "has_well_ids", "expected"),
    [
        (200, 4962, 1, False, "timelapse_tracked"),
        (200, 4962, 3, True, "timelapse_tracked"),
        (200, 0, 1, False, "timelapse_untracked"),
        (2, 0, 90, True, "timelapse_untracked"),
        (1, 0, 25, True, "plate"),
        (1, 0, 1, True, "plate"),
        (1, 0, 25, False, "single_timepoint_multiscene"),
        (1, 0, 1, False, "single_timepoint"),
        (1, 50, 1, False, "single_timepoint"),
        (0, 0, 0, False, "single_timepoint"),
    ],
)
def test_infer_data_type_truth_table(n_timepoints, n_tracked_rows, n_scenes, has_well_ids, expected):
    result = infer_data_type(n_timepoints, n_tracked_rows, n_scenes, has_well_ids)
    assert result == expected
    assert result in DATA_TYPES
