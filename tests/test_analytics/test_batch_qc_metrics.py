"""Unit tests for bfs2.analytics.batch_qc.metrics and the shared contracts in .types."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from batch_qc_synth import DENSITY, INTENSITY_C0, INTENSITY_C1, MORPHOLOGY, make_batches
from scipy import stats

from bfs2.analytics.batch_qc import metrics
from bfs2.analytics.batch_qc.types import (
    BatchQCReport,
    BridgeStat,
    CompletenessStat,
    CorrectionOutcome,
    DesignInfo,
    FeatureStat,
    MixingStat,
    Recommendation,
    SeverityRubric,
)

pytestmark = pytest.mark.unit


def _eps2(frame: pd.DataFrame, feature: str) -> float:
    (stat,), _ = metrics.univariate_stats(frame, [feature], "batch")
    assert stat.eps2 is not None
    return stat.eps2


def test_package_re_exports_resolve_lazily():
    import bfs2.analytics.batch_qc as batch_qc

    for name in batch_qc.__all__:
        assert getattr(batch_qc, name) is not None
    assert batch_qc.SeverityRubric is SeverityRubric
    assert batch_qc.univariate_stats is metrics.univariate_stats
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        _ = batch_qc.nope


# ---------------------------------------------------------------------------- grouping


def test_feature_groups_splits_intensity_by_channel_and_excludes_positions():
    columns = [
        "gpu_int_mean_C0_nuclei",
        "cp_Intensity_MeanIntensity_C1_cell",
        "cp_Contrast_3_00_64_C1_nuclei",  # Haralick: no "texture" token in the name
        "gpu_volume_um3_C0_nuclei",
        "cp_Solidity_C0_nuclei",
        "cp_FirstClosestDistance_C0_nuclei",
        "cp_NumberOfNeighbors_C0_cell",
        "cp_PercentTouching_C0_cell",
        "gpu_centroid_z_C0_nuclei",
        "gpu_bbox_min_z_C0_nuclei",
        "cp_BoundingBoxMaximum_X_C0_nuclei",
        "cp_Center_X_C0_nuclei",
        "cp_Location_Center_X",
        "gpu_volume_voxel_count_C0_nuclei",
        "size_voxel_",
        "cp_AngleBetweenNeighbors_C0_cell",
        "cp_NeighborLabelIDs_C0_cell",
        "object_id",
        "timepoint",
        "Metadata_Well",
        "trk_parent_object_number",
        "trk_speed_um_per_min",
    ]
    groups = metrics.feature_groups(columns)
    assert groups == {
        "intensity:C0": ["gpu_int_mean_C0_nuclei"],
        "intensity:C1": ["cp_Intensity_MeanIntensity_C1_cell", "cp_Contrast_3_00_64_C1_nuclei"],
        "morphology": ["gpu_volume_um3_C0_nuclei", "cp_Solidity_C0_nuclei"],
        "density": ["cp_FirstClosestDistance_C0_nuclei", "cp_NumberOfNeighbors_C0_cell", "cp_PercentTouching_C0_cell"],
        "tracking": ["trk_speed_um_per_min"],
    }


def test_feature_kind_and_channel_helpers():
    assert metrics.feature_kind("cp_Center_X_C0_nuclei") == "excluded"
    assert metrics.feature_channel("gpu_int_mean_C12_nuclei") == "C12"
    assert metrics.feature_channel("gpu_volume_um3") is None
    assert metrics.group_name("int_mean") == "intensity"
    assert metrics.group_kind("intensity:C0") == "intensity"
    assert metrics.group_channel("intensity:C0") == "C0"
    assert metrics.group_channel("morphology") is None


# ---------------------------------------------------------------------------- selection and sampling


def test_select_qc_features_skips_nan_constant_and_text_columns_with_reasons():
    frame = make_batches(n_batches=2, units_per_batch=2, cells_per_unit=50)
    frame["mostly_nan_C0_nuclei"] = np.where(np.arange(len(frame)) % 2 == 0, np.nan, 1.0 + np.arange(len(frame)))
    frame["constant_volume"] = 5.0
    frame["text_area"] = "x"
    frame["flag_bool"] = True
    selected, dropped = metrics.select_qc_features(frame)
    assert set(selected) == set(INTENSITY_C0 + INTENSITY_C1 + MORPHOLOGY + DENSITY)
    assert "finite values" in dropped["mostly_nan_C0_nuclei"]
    assert dropped["constant_volume"] == "constant"
    assert dropped["text_area"].startswith("not numeric")
    assert dropped["flag_bool"].startswith("not numeric")
    assert dropped["object_id"] == "identifier, position or metadata column"
    assert metrics.select_qc_features(frame, ["nope"])[1] == {"nope": "not in the table"}


def test_select_qc_features_with_zero_threshold_and_no_finite_values():
    frame = pd.DataFrame({"batch": ["a", "b"], "int_mean_C0": [np.nan, np.nan]})
    selected, dropped = metrics.select_qc_features(frame, ["int_mean_C0"], min_non_null=0.0)
    assert selected == []
    assert dropped == {"int_mean_C0": "no finite values"}


def test_sample_per_batch_caps_each_batch_and_is_deterministic_per_seed():
    frame = make_batches(n_batches=3, units_per_batch=2, cells_per_unit=100)
    first = metrics.sample_per_batch(frame, "batch", 50, seed=1)
    again = metrics.sample_per_batch(frame, "batch", 50, seed=1)
    other = metrics.sample_per_batch(frame, "batch", 50, seed=2)
    assert first.groupby("batch").size().to_dict() == {"B0": 50, "B1": 50, "B2": 50}
    assert first.index.equals(again.index)
    assert not first.index.equals(other.index)
    assert first.index.is_monotonic_increasing
    # A batch's sample does not depend on which other batches are present.
    only_b1 = metrics.sample_per_batch(frame[frame["batch"] == "B1"], "batch", 50, seed=1)
    assert only_b1.index.equals(first[first["batch"] == "B1"].index)
    # Small batches are kept whole.
    assert len(metrics.sample_per_batch(frame, "batch", 10_000)) == len(frame)


def test_sample_per_batch_drops_missing_batches_and_rejects_bad_cap():
    frame = pd.DataFrame({"batch": ["a", None, "b", np.nan], "x": [1.0, 2.0, 3.0, 4.0]})
    assert metrics.sample_per_batch(frame, "batch", 5)["x"].tolist() == [1.0, 3.0]
    with pytest.raises(ValueError, match="max_per_batch"):
        metrics.sample_per_batch(frame, "batch", 0)


def test_batch_labels_keeps_missing_as_none_and_names_metadata_on_a_bad_column():
    frame = pd.DataFrame({"batch": ["a", np.nan, 3], "Metadata_Plate": [1, 2, 3]})
    assert metrics.batch_labels(frame, "batch").tolist() == ["a", None, "3"]
    assert metrics.ordered_batches(metrics.batch_labels(frame, "batch")) == ["a", "3"]
    with pytest.raises(KeyError, match="Metadata_Plate"):
        metrics.batch_labels(frame, "Metadata_Batch")


def test_numeric_values_coerces_text_to_nan():
    frame = pd.DataFrame({"x": ["1.5", "abc", None]})
    values = metrics.numeric_values(frame, "x")
    assert values[0] == 1.5 and np.isnan(values[1:]).all()


# ---------------------------------------------------------------------------- univariate


def test_eps2_is_about_zero_for_identical_batches():
    frame = make_batches(n_batches=2, units_per_batch=4, cells_per_unit=750, seed=3)
    assert _eps2(frame, INTENSITY_C0[0]) < 0.005


def test_eps2_reaches_severe_for_a_one_sd_shift_at_3000_cells():
    frame = make_batches(n_batches=2, units_per_batch=4, cells_per_unit=750, shift=1.0, seed=3)
    assert _eps2(frame, INTENSITY_C0[0]) >= 0.14
    # Morphology is untouched by the technical shift.
    assert _eps2(frame, MORPHOLOGY[0]) < 0.005


def test_rsmd_equals_the_injected_shift_in_mad_units():
    frame = make_batches(n_batches=2, units_per_batch=4, cells_per_unit=750, shift=1.5, seed=4)
    (stat,), _ = metrics.univariate_stats(frame, [INTENSITY_C0[0]], "batch")
    assert stat.rsmd == pytest.approx(1.5, abs=0.1)


def test_log2_median_ratio_recovers_a_twofold_gain():
    frame = make_batches(n_batches=2, units_per_batch=4, cells_per_unit=750, gain=2.0, seed=5)
    (stat,), _ = metrics.univariate_stats(frame, [INTENSITY_C0[0]], "batch")
    assert stat.log2_median_ratio == pytest.approx(1.0, abs=0.05)


def test_multiplicative_flag_needs_spread_that_tracks_the_median():
    gain = make_batches(n_batches=3, units_per_batch=2, cells_per_unit=500, gain=1.6, seed=6)
    (stat,), _ = metrics.univariate_stats(gain, [INTENSITY_C0[0]], "batch")
    assert stat.multiplicative is True
    additive = make_batches(n_batches=3, units_per_batch=2, cells_per_unit=500, shift=1.0, seed=6)
    (stat,), _ = metrics.univariate_stats(additive, [INTENSITY_C0[0]], "batch")
    assert stat.multiplicative is False


def test_ks_max_matches_scipy_two_sample_ks_against_the_pool():
    frame = make_batches(n_batches=3, units_per_batch=2, cells_per_unit=300, shape=True, seed=7)
    feature = INTENSITY_C0[0]
    (stat,), _ = metrics.univariate_stats(frame, [feature], "batch", max_cells_per_batch=None)
    pooled = frame[feature].to_numpy()
    expected = max(
        stats.ks_2samp(frame.loc[frame.batch == b, feature].to_numpy(), pooled).statistic for b in ("B0", "B1", "B2")
    )
    assert stat.ks_max == pytest.approx(expected, abs=1e-12)
    # A shape change (bimodal around the same centre) is what KS is there for.
    assert stat.ks_max > 0.15


def test_univariate_stats_skips_features_with_too_few_values_in_a_batch():
    frame = make_batches(n_batches=2, units_per_batch=2, cells_per_unit=100)
    frame.loc[frame["batch"] == "B1", "gpu_volume_um3_C0_nuclei"] = np.nan
    frame["flat"] = 1.0
    stats_, skipped = metrics.univariate_stats(
        frame, ["gpu_volume_um3_C0_nuclei", "flat", "absent", MORPHOLOGY[1]], "batch"
    )
    assert [s.feature for s in stats_] == [MORPHOLOGY[1]]
    assert skipped["gpu_volume_um3_C0_nuclei"] == "too few finite values: B1=0"
    assert skipped["flat"] == "constant in the sample"
    assert skipped["absent"] == "not in the table"


def test_univariate_stats_needs_two_batches():
    frame = make_batches(n_batches=1, units_per_batch=2, cells_per_unit=50)
    with pytest.raises(ValueError, match="at least two batches"):
        metrics.univariate_stats(frame, [INTENSITY_C0[0]], "batch")


def test_univariate_ratios_are_none_not_inf_when_a_median_is_subnormal():
    """Regression: a median near 1e-310 overflowed the ratio to inf, which JSON stores as null."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "batch": ["a"] * 100 + ["b"] * 100,
            "int_mean_C0": np.concatenate([1e-310 * (1 + rng.random(100)), 1.0 + rng.random(100)]),
        }
    )
    (stat,), _ = metrics.univariate_stats(frame, ["int_mean_C0"], "batch")
    for value in (stat.rsmd, stat.log2_median_ratio, stat.median_shift_mad, stat.scale_ratio):
        assert value is None or math.isfinite(value)
    assert FeatureStat.from_dict(json.loads(json.dumps(stat.to_dict()))) == stat


def test_univariate_flags_extreme_shift_and_zero_scale():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "batch": ["a"] * 200 + ["b"] * 200 + ["c"] * 200,
            "cp_SurfaceArea_um2_C0_nuclei": np.concatenate(
                [
                    9000 + 500 * rng.standard_normal(200),
                    9200 + 500 * rng.standard_normal(200),
                    550 + 50 * rng.standard_normal(200),
                ]
            ),
            "cp_FirstClosestDistance_C0_cell": np.concatenate([40 + rng.standard_normal(400), np.zeros(200)]),
        }
    )
    stats_, _ = metrics.univariate_stats(frame, list(frame.columns[1:]), "batch")
    by_name = {s.feature: s for s in stats_}
    assert "extreme_shift" in by_name["cp_SurfaceArea_um2_C0_nuclei"].flags
    assert "zero_scale_in:c" in by_name["cp_FirstClosestDistance_C0_cell"].flags
    assert by_name["cp_FirstClosestDistance_C0_cell"].scale_ratio is None


def test_epsilon_squared_is_none_when_undefined():
    assert metrics.epsilon_squared(np.ones(10)) is None
    assert metrics.epsilon_squared(np.ones(10), np.ones(10)) is None
    assert metrics.epsilon_squared(np.array([1.0]), np.array([np.nan])) is None
    assert metrics.epsilon_squared(np.arange(10.0), np.arange(10.0) + 100) == pytest.approx(
        stats.kruskal(np.arange(10.0), np.arange(10.0) + 100).statistic / 19
    )


def test_mad_sigma_matches_sd_for_normal_data():
    assert metrics.mad_sigma(np.random.default_rng(0).standard_normal(20000)) == pytest.approx(1.0, abs=0.03)


# ---------------------------------------------------------------------------- unit level


def test_unit_omega2_is_about_zero_when_only_units_differ():
    frame = make_batches(n_batches=3, units_per_batch=20, cells_per_unit=40, unit_sd=1.0, seed=8)
    (stat,) = metrics.unit_stats(frame, [INTENSITY_C0[0]], "batch", "scene_key")
    assert stat.omega2 is not None and stat.omega2 < 0.1
    assert stat.n_units == 60
    assert stat.units_per_batch == {"B0": 20, "B1": 20, "B2": 20}


def test_unit_omega2_is_large_when_batch_dominates_unit_noise():
    frame = make_batches(n_batches=3, units_per_batch=6, cells_per_unit=40, unit_sd=0.3, shift=3.0, seed=8)
    (stat,) = metrics.unit_stats(frame, [INTENSITY_C0[0]], "batch", "scene_key")
    assert stat.omega2 > 0.5


def test_unit_stats_spearman_with_a_numeric_batch_covariate():
    frame = make_batches(n_batches=4, units_per_batch=5, cells_per_unit=30, unit_sd=0.2, shift=1.0, seed=9)
    covariates = {
        "laser": {"B0": 3.15, "B1": 6.3, "B2": 12.6, "B3": 25.0},
        "flat": {"B0": 1.0, "B1": 1.0, "B2": 1.0, "B3": 1.0},
    }
    (shifted, untouched) = metrics.unit_stats(
        frame, [INTENSITY_C0[0], MORPHOLOGY[0]], "batch", "scene_key", covariates=covariates
    )
    assert shifted.covariate_rho["laser"] > 0.8
    assert abs(untouched.covariate_rho["laser"]) < 0.5
    assert shifted.covariate_rho["flat"] is None


def test_unit_stats_ignores_infinite_values_like_the_cell_level_metrics():
    frame = make_batches(n_batches=3, units_per_batch=6, cells_per_unit=40, unit_sd=0.3, shift=3.0, seed=8)
    column = INTENSITY_C0[0]
    (clean,) = metrics.unit_stats(frame, [column], "batch", "scene_key")
    # One unit entirely +inf and one cell of another -inf: an infinite unit median made SST NaN, and
    # omega2 came back 0.0 ("no unit-level effect") with the infinite unit counted as observed.
    frame.loc[((frame["batch"] == "B0") & (frame["scene_key"] == "S0")).to_numpy(), column] = np.inf
    frame.loc[frame.index[(frame["batch"] == "B1").to_numpy()][0], column] = -np.inf
    (stat,) = metrics.unit_stats(frame, [column], "batch", "scene_key")
    assert stat.n_units == clean.n_units - 1 and stat.units_per_batch == {"B0": 5, "B1": 6, "B2": 6}
    assert stat.omega2 > 0.5
    profiles = metrics.unit_profiles(frame, [column], "batch", "scene_key")
    assert np.isnan(profiles.loc[("B0", "S0"), column]) and np.isfinite(profiles[column].dropna()).all()


def test_unit_stats_omega2_none_with_one_unit_per_batch():
    frame = make_batches(n_batches=2, units_per_batch=1, cells_per_unit=50)
    (stat,) = metrics.unit_stats(frame, [INTENSITY_C0[0]], "batch", "scene_key")
    assert stat.omega2 is None


def test_unit_profiles_nests_units_in_batches_and_counts_objects():
    frame = make_batches(n_batches=2, units_per_batch=2, cells_per_unit=30)
    profiles = metrics.unit_profiles(frame, [INTENSITY_C0[0]], "batch", "scene_key")
    assert list(profiles.index) == [("B0", "S0"), ("B0", "S1"), ("B1", "S0"), ("B1", "S1")]
    assert profiles["__n_objects"].tolist() == [30, 30, 30, 30]
    with pytest.raises(KeyError, match="scene_key"):
        metrics.unit_profiles(frame, [INTENSITY_C0[0]], "batch", "Metadata_Site")


def test_numeric_batch_covariates_keeps_only_per_batch_constants_that_differ():
    frame = make_batches(n_batches=3, units_per_batch=1, cells_per_unit=10)
    frame["Metadata_LaserPower"] = frame["batch"].map({"B0": 3.15, "B1": 6.3, "B2": 25.0})
    frame["Metadata_Same"] = 1.0
    frame["Metadata_Varies"] = np.arange(len(frame), dtype=float)
    frame["Metadata_Text"] = "abc"
    found = metrics.numeric_batch_covariates(frame, "batch")
    assert found == {"Metadata_LaserPower": {"B0": 3.15, "B1": 6.3, "B2": 25.0}}


def test_channels_with_differing_settings_respects_the_tolerance():
    frame = make_batches(n_batches=4, units_per_batch=1, cells_per_unit=5)
    frame["Metadata_Ch0_LaserPower"] = frame["batch"].map({"B0": 3.15, "B1": 6.3, "B2": 12.6, "B3": 25.0})
    frame["Metadata_Ch1_LaserPower"] = frame["batch"].map({"B0": 40.7, "B1": 40.7, "B2": 40.7, "B3": 40.6})
    frame["Metadata_Ch1_Name"] = "640"
    frame["Metadata_Ch2_Filter"] = frame["batch"].map({"B0": "GFP", "B1": "GFP", "B2": "mNeon", "B3": "GFP"})
    assert metrics.channels_with_differing_settings(frame, "batch") == {"C0": ("LaserPower",), "C2": ("Filter",)}
    assert metrics.channels_with_differing_settings(frame, "batch", rel_tolerance=0.0) == {
        "C0": ("LaserPower",),
        "C1": ("LaserPower",),
        "C2": ("Filter",),
    }


def test_channel_settings_present_only_on_rows_without_a_batch_compare_nothing():
    frame = make_batches(n_batches=2, units_per_batch=1, cells_per_unit=20)
    frame["Metadata_Ch0_LaserPower"] = np.nan
    # The only project whose header gave a laser power is also the one without a batch label.
    frame.loc[frame.index[:5], ["batch", "Metadata_Ch0_LaserPower"]] = [None, 5.0]
    assert metrics.channels_with_differing_settings(frame, "batch") == {}


# ---------------------------------------------------------------------------- completeness and segmentation


def test_completeness_flags_schema_gaps_zeros_constants_and_nan():
    n = 100
    frame = pd.DataFrame(
        {
            "batch": ["a"] * n + ["b"] * n + ["c"] * n,
            "haralick_C0": np.concatenate([np.arange(n), np.arange(n), np.full(n, np.nan)]),
            "closest_C0": np.concatenate([np.arange(n) + 1.0, np.arange(n) + 1.0, np.zeros(n)]),
            "euler": np.concatenate([np.arange(n), np.arange(n), np.full(n, 7.0)]),
            "eqdiam": np.concatenate(
                [np.where(np.arange(n) < 30, 0.0, 1.0 + np.arange(n)), np.arange(n) + 1.0, np.arange(n) + 1.0]
            ),
            "patchy": np.concatenate(
                [np.where(np.arange(n) < 10, np.nan, 1.0 + np.arange(n)), np.arange(n), np.arange(n)]
            ),
            "everywhere_one": np.ones(3 * n),
        }
    )
    stats_ = {s.feature: s for s in metrics.completeness(frame, list(frame.columns[1:]) + ["missing"], "batch")}
    assert "missing" not in stats_
    assert stats_["haralick_C0"].flags == ("missing_in:c",)
    assert stats_["haralick_C0"].nan_rate == {"a": 0.0, "b": 0.0, "c": 1.0}
    assert "all_zero_in:c" in stats_["closest_C0"].flags and "zero_inflated" in stats_["closest_C0"].flags
    assert stats_["euler"].constant_in == ("c",) and stats_["euler"].flags == ("constant_in:c",)
    assert stats_["eqdiam"].flags == ("zero_inflated",)
    assert stats_["eqdiam"].zero_rate["a"] == pytest.approx(0.3)
    assert stats_["patchy"].flags == ("high_nan_in:a",)
    assert stats_["everywhere_one"].flags == ()
    assert stats_["haralick_C0"].processing_suspect and stats_["euler"].processing_suspect
    assert not stats_["eqdiam"].processing_suspect


def test_processing_suspects_merges_completeness_and_univariate_flags():
    comp = (
        CompletenessStat(feature="x", nan_rate={}, zero_rate={}, flags=("missing_in:c", "zero_inflated")),
        CompletenessStat(feature="y", nan_rate={}, zero_rate={}, flags=("high_nan_in:a",)),
    )
    feature = FeatureStat(
        feature="z", group="morphology", n=10, eps2=0.1, rsmd=None, ks_max=None, log2_median_ratio=None,
        median_shift_mad=9.0, scale_ratio=None, multiplicative=False, flags=("extreme_shift", "zero_scale_in:b"),
    )  # fmt: skip
    assert metrics.processing_suspects(comp, [feature]) == {
        "x": ("missing_in:c",),
        "z": ("extreme_shift", "zero_scale_in:b"),
    }


def _counts_frame(counts: dict[tuple[str, str], int]) -> pd.DataFrame:
    rows = [(batch, unit) for (batch, unit), n in counts.items() for _ in range(n)]
    return pd.DataFrame(rows, columns=["batch", "scene_key"])


def test_segmentation_drift_counts_objects_per_unit_and_flags_outliers():
    counts = {("B0", f"S{i}"): n for i, n in enumerate([38, 40, 42, 39, 41, 43])}
    counts |= {("B1", f"S{i}"): n for i, n in enumerate([40, 37, 400, 44, 41, 39])}
    frame = _counts_frame(counts)
    frame["gpu_volume_um3_C0_nuclei"] = 100.0
    in_b1 = (frame["batch"] == "B1").to_numpy()
    frame.loc[in_b1, "gpu_volume_um3_C0_nuclei"] = np.where(np.arange(in_b1.sum()) % 4 == 0, np.nan, 80.0)
    drift = metrics.segmentation_drift(frame, "batch", "scene_key", volume_column="gpu_volume_um3_C0_nuclei")
    assert drift.batch_units == {"B0": 6, "B1": 6}
    assert drift.batch_median_count == {"B0": 40.5, "B1": 40.5}
    assert [(o.batch, o.unit, o.n_objects) for o in drift.outliers] == [("B1", "S2", 400)]
    assert drift.outliers[0].robust_z > 3.5
    assert drift.batch_median_volume == {"B0": 100.0, "B1": 80.0}
    assert drift.batch_volume_missing_rate["B1"] == pytest.approx(0.25, abs=0.01)
    assert drift.batch_volume_missing_rate["B0"] == 0.0
    assert drift.count_eps2 is not None


def test_segmentation_drift_has_no_outliers_when_every_unit_count_is_equal():
    """MAD 0: a robust z is undefined, so nothing is called an outlier."""
    frame = make_batches(n_batches=2, units_per_batch=3, cells_per_unit=20)
    drift = metrics.segmentation_drift(frame, "batch", "scene_key", volume_column="nope")
    assert drift.outliers == () and drift.count_eps2 is None
    assert drift.volume_column is None and drift.batch_median_volume == {}


# ---------------------------------------------------------------------------- groups


def test_summarize_groups_takes_medians_bridges_mixing_and_sensitivity():
    frame = make_batches(n_batches=2, units_per_batch=3, cells_per_unit=100, shift=1.0, seed=11)
    columns = list(INTENSITY_C0 + MORPHOLOGY)
    fstats, _ = metrics.univariate_stats(frame, columns, "batch")
    ustats = metrics.unit_stats(frame, columns, "batch", "scene_key")
    bridges = (
        BridgeStat("intensity:C0", "Metadata_Well", "F10", "B0", "B1", 100, 100, 3, 0.30),
        BridgeStat("intensity:C0", "Metadata_Well", "C10", "B0", "B1", 100, 100, 3, 0.10),
        BridgeStat("intensity:C0", "Metadata_Well", "D10", "B0", "B1", 100, 100, 0, None),
    )
    mixing = (
        MixingStat("intensity:C0", "classifier_skill", 0.7, 200, 3, 0.1),
        MixingStat("intensity:C0", "ilisi", 0.2, 200, 3, 0.1),
    )
    groups = {
        g.group: g
        for g in metrics.summarize_groups(
            fstats, ustats, bridge_stats=bridges, mixing=mixing, sensitive_channels=["C0"]
        )
    }
    intensity = groups["intensity:C0"]
    assert intensity.features == INTENSITY_C0
    assert intensity.eps2_median == pytest.approx(np.median([s.eps2 for s in fstats if s.group == "intensity:C0"]))
    assert intensity.bridge_residual == pytest.approx(0.20)
    assert intensity.classifier_skill == 0.7 and intensity.ilisi == 0.2
    assert intensity.acquisition_sensitive and intensity.kind == "intensity" and intensity.channel == "C0"
    assert intensity.unit_omega2_median is not None
    assert intensity.grade == "n/a"
    morphology = groups["morphology"]
    assert morphology.bridge_residual is None and morphology.classifier_skill is None
    assert not morphology.acquisition_sensitive


# ---------------------------------------------------------------------------- contracts


def test_batch_qc_report_round_trips_through_json():
    frame = make_batches(n_batches=2, units_per_batch=2, cells_per_unit=60, shift=0.5)
    fstats, _ = metrics.univariate_stats(frame, list(INTENSITY_C0), "batch")
    ustats = metrics.unit_stats(
        frame, list(INTENSITY_C0), "batch", "scene_key", covariates={"c": {"B0": 1.0, "B1": 2.0}}
    )
    groups = metrics.summarize_groups(fstats, ustats)
    report = BatchQCReport(
        batch_column="batch",
        batches=("B0", "B1"),
        rubric=SeverityRubric(eps2=(0.02, 0.07, 0.2)),
        overall_grade="severe",
        overall_group="intensity:C0",
        batch_n={"B0": 120, "B1": 120},
        groups=groups,
        features=fstats,
        units=ustats,
        completeness=metrics.completeness(frame, list(INTENSITY_C0), "batch"),
        design=DesignInfo(batch_column="batch", batches=("B0", "B1"), warnings=("w",)),
        segmentation=metrics.segmentation_drift(frame, "batch", "scene_key"),
        recommendations=(Recommendation("r1", "Title", "text", "correct", params={"k": [1, 2]}, caveats=("c",)),),
        corrections=(CorrectionOutcome("robust_z", "batch", ("a",), per_batch_stats={"B0": {"n": 1}}),),
        dropped_features={"x": "constant"},
        params={"seed": 0},
        timings={"univariate": 0.1},
    )
    restored = BatchQCReport.from_dict(json.loads(json.dumps(report.to_dict())))
    assert restored == report  # applied corrections included: their frame is neither serialized nor compared
    assert restored.to_dict() == report.to_dict()
    assert restored.groups == report.groups and restored.features == report.features
    assert restored.rubric == report.rubric and restored.design == report.design
    assert isinstance(restored.groups[0].features, tuple)


def test_correction_outcome_does_not_serialize_its_frame():
    outcome = CorrectionOutcome("quantile", "batch", ("a",), frame=pd.DataFrame({"a": [1.0]}))
    data = outcome.to_dict()
    assert "frame" not in data
    assert CorrectionOutcome.from_dict(data).frame is None
    assert CorrectionOutcome.from_dict(data) == outcome  # the frame is not compared either


def test_from_dict_rejects_unknown_keys_and_fills_defaults():
    with pytest.raises(ValueError, match="unknown keys"):
        SeverityRubric.from_dict({"eps": (0.1, 0.2, 0.3)})
    rubric = SeverityRubric.from_dict({"eps2": [0.02, 0.07, 0.2]})
    assert rubric.eps2 == (0.02, 0.07, 0.2)
    assert rubric.classifier_skill == SeverityRubric().classifier_skill


def test_to_dict_turns_non_finite_numbers_into_none():
    stat = MixingStat("g", "ilisi", float("nan"), 1, 1, 0.0, details={"x": float("inf"), "y": np.float32(2.0)})
    assert stat.to_dict()["value"] is None
    assert stat.to_dict()["details"] == {"x": None, "y": 2.0}


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"eps2": (0.1, 0.05, 0.2)}, "three increasing"),
        ({"classifier_skill": (0.1, 0.2)}, "three increasing"),
        ({"confounding_v_low": 0.9, "confounding_v_high": 0.3}, "confounding_v_low"),
        ({"nan_rate": 1.5}, "fraction"),
        ({"unit_count_z": 0.0}, "positive"),
        ({"multiplicative_corr": 2.0}, "correlation"),
    ],
)
def test_severity_rubric_rejects_inconsistent_thresholds(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SeverityRubric(**kwargs)
