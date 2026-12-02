"""Unit tests for the Data Viewer DuckDB merge layer (bfs2.analytics.track_data)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.track_data import (
    PER_RUN_CLASS_PREFIX,
    PER_RUN_CONF_PREFIX,
    TRACKING_STAT_PREFIX,
    VOLUME_SENTINEL,
    DataSources,
    FilterSpec,
    TrackDataStore,
    discover_sources,
    list_prediction_sources,
    norm_scene_value,
    sanitize_run_suffix,
    scene_to_napari_position,
)


def _make_project(
    root: Path,
    *,
    features_parquet: bool = True,
    lut_scene: str = "Position_S0",
    with_predictions: bool = True,
    with_tracking_stats: bool = False,
    second_classifier: bool = False,
    with_division: bool = False,
    null_boundary_volumes: bool = False,
) -> Path:
    """Build a tiny project with features + tracking LUT + predictions.

    When ``with_tracking_stats`` is set, also writes a realistic
    ``tracking_statistics.csv`` beside the LUT (the tracker writes both into the
    run's folder, and the store joins statistics only from the LUT's own run)
    carrying the per-(track, timepoint) tracking feature columns the Data Viewer
    exposes (F22).

    When ``second_classifier`` is set, writes a SECOND
    ``classifier_predictions/<run>/predictions.csv`` with a newer mtime and
    DIFFERENT ``predicted_class`` values, so the newest-first ordering and the
    per-run comparison columns (F39/F40) can be exercised. The two runs are named
    ``classifier_predictions/random_forest_classifier_20260101`` (older) and
    ``classifier_predictions/random_forest_classifier_20260202`` (newer).

    When ``with_division`` is set, adds a µm³ volume column
    (``gpu_volume_um3_C1_nuclei_Crop``) and a small DIVISION: parent track 500
    (2 timepoints, volumes 80 then 100 -> LAST = 100) splits into daughters 600
    (volume 60 at its FIRST timepoint) and 700 (volume 50 at its FIRST
    timepoint), so the conservation ratio is (60 + 50) / 100 = 1.1 (F50/F51).
    The base tracks 100/200 stay non-dividing (no parents/daughters).

    When ``null_boundary_volumes`` is also set, two boundary volumes go NULL while
    the timepoint next to each keeps a real one: parent 500's LAST timepoint (the
    ``arg_max`` side) and non-dividing track 100's FIRST timepoint (the ``arg_min``
    side). Both lookups therefore have to report "unknown" rather than substituting
    the neighbouring interior value (#701).
    """
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    features = pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "volume": [10.0, 11.0, 20.0, 21.0],
            "label_id": [1, 1, 2, 2],
        }
    )
    lut = pd.DataFrame(
        {
            "scene_id": [lut_scene] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "track_id": [100, 100, 200, 200],
            "parent_id": [-1, -1, -1, -1],
        }
    )

    if with_division:
        # Parent 500 at t0,t1 (last vol = 100); daughters 600 (first vol 60) and
        # 700 (first vol 50) appear at t2. Unique object_ids so they LEFT-JOIN to
        # their own LUT rows. The base 'volume' column is NaN for these rows.
        div_features = pd.DataFrame(
            {
                "scene_id": ["S0"] * 4,
                "timepoint": [0, 1, 2, 2],
                "object_id": [10, 10, 11, 12],
                "volume": [None, None, None, None],
                "label_id": [10, 10, 11, 12],
            }
        )
        features = pd.concat([features, div_features], ignore_index=True)
        # µm³ volume column: NaN for the base rows, the division volumes for 500/600/700.
        features["gpu_volume_um3_C1_nuclei_Crop"] = [
            None,
            None,
            None,
            None,  # base tracks 100/200
            80.0,
            100.0,  # parent 500: t0=80, t1=100 (LAST timepoint => 100)
            60.0,  # daughter 600 first (only) timepoint
            50.0,  # daughter 700 first (only) timepoint
        ]
        if null_boundary_volumes:
            # arg_max side: ONLY the parent's LAST timepoint loses its volume; both
            # daughters keep theirs. That isolates the bug -- arg_max SKIPS the NULL
            # row and hands back the interior t0=80, so the conservation ratio still
            # gets emitted as (60 + 50) / 80 = 1.375, a plausible number built from
            # the wrong timepoint. Blanking a daughter too would make the ratio drop
            # out for an unrelated reason and the test would pass either way.
            features.loc[features.index[-3], "gpu_volume_um3_C1_nuclei_Crop"] = None
            # arg_min side, on non-dividing track 100 so the conservation fixture is
            # untouched: t0 stays NULL and t1 gets a real volume, so arg_min skips
            # the NULL and reports the interior t1=95 as the FIRST-timepoint volume.
            features.loc[features.index[1], "gpu_volume_um3_C1_nuclei_Crop"] = 95.0
        div_lut = pd.DataFrame(
            {
                "scene_id": [lut_scene] * 4,
                "timepoint": [0, 1, 2, 2],
                "object_id": [10, 10, 11, 12],
                "track_id": [500, 500, 600, 700],
                "parent_id": [-1, -1, 500, 500],
            }
        )
        lut = pd.concat([lut, div_lut], ignore_index=True)

    if features_parquet:
        features.to_parquet(feat / "features.parquet")
    else:
        features.to_csv(feat / "features.csv", index=False)

    trk = root / "tracked" / lut_scene
    trk.mkdir(parents=True, exist_ok=True)
    lut.to_csv(trk / "object_id_to_track_id.csv", index=False)

    if with_tracking_stats:
        # Beside the LUT, as the orchestrator writes it; scene column is
        # "position" (e.g. "S0_C1").
        stats_dir = trk
        pd.DataFrame(
            {
                "position": ["S0_C1"] * 4,
                "timepoint": [0, 1, 0, 1],
                "object_id": [1, 1, 2, 2],
                "track_id": [100, 100, 200, 200],
                "centroid_z": [0.0, 0.0, 5.0, 5.0],
                "centroid_y": [1.0, 1.0, 6.0, 6.0],
                "centroid_x": [2.0, 3.0, 7.0, 8.0],
                "area": [50, 55, 60, 65],
                "volume_ratio_to_median": [1.0, 1.1, 1.2, 1.3],
                "lifetime": [1, 2, 1, 2],
                "final_age": [None, 2, None, 2],
                "integrated_distance": [0.0, 1.5, 0.0, 2.5],
                "displacement": [0.0, 1.0, 0.0, 1.4],
                "linearity": [1.0, 0.67, 1.0, 0.56],
                "trajectory_x": [0.0, 1.0, 0.0, 1.0],
                "trajectory_y": [0.0, 0.0, 0.0, 0.0],
                "trajectory_z": [0.0, 0.0, 0.0, 0.0],
                "distance_traveled": [0.0, 1.0, 0.0, 1.0],
                "parent_object_number": [1, 1, 2, 2],
                "parent_image_number": [None, None, None, None],
                "units": ["um"] * 4,
            }
        ).to_csv(stats_dir / "tracking_statistics.csv", index=False)

    if with_predictions and not second_classifier:
        cls = root / "classifier_predictions" / "m1"
        cls.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "scene_id": ["S0"] * 4,
                "timepoint": [0, 1, 0, 1],
                "object_id": [1, 1, 2, 2],
                "predicted_class": ["G1", "S", "G1", "M"],
                "confidence": [0.9, 0.8, 0.7, 0.95],
            }
        ).to_csv(cls / "predictions.csv", index=False)

    if second_classifier:
        # Two runs with controlled mtimes (B newer than A) and DIFFERENT classes.
        run_a = root / "classifier_predictions" / "random_forest_classifier_20260101"
        run_b = root / "classifier_predictions" / "random_forest_classifier_20260202"
        run_a.mkdir(parents=True, exist_ok=True)
        run_b.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "scene_id": ["S0"] * 4,
                "timepoint": [0, 1, 0, 1],
                "object_id": [1, 1, 2, 2],
                "predicted_class": ["G1", "S", "G1", "M"],
                "confidence": [0.9, 0.8, 0.7, 0.95],
            }
        ).to_csv(run_a / "predictions.csv", index=False)
        pd.DataFrame(
            {
                "scene_id": ["S0"] * 4,
                "timepoint": [0, 1, 0, 1],
                "object_id": [1, 1, 2, 2],
                "predicted_class": ["M", "G2", "S", "G1"],
                "confidence": [0.5, 0.6, 0.7, 0.8],
            }
        ).to_csv(run_b / "predictions.csv", index=False)
        # Force B (run_b) to be the newest so it is the default primary source.
        import os

        a_csv = run_a / "predictions.csv"
        b_csv = run_b / "predictions.csv"
        os.utime(a_csv, (1_000_000, 1_000_000))
        os.utime(b_csv, (2_000_000, 2_000_000))
    return root


@pytest.mark.unit
def test_norm_scene_value_extracts_token():
    assert norm_scene_value("Position_S0") == "S0"
    assert norm_scene_value("S12") == "S12"
    assert norm_scene_value("weird_name") == "weird_name"
    assert norm_scene_value(None) == ""


@pytest.mark.unit
def test_norm_scene_value_keeps_the_dataset_of_a_composite_scene():
    # The query memo keys on this value: two projects' S0 must not share an entry.
    assert norm_scene_value("L3::Position_S0") == "L3::S0"
    assert norm_scene_value("L3::S0") != norm_scene_value("L25::S0")
    assert norm_scene_value("Lattice_AICS61_H2B_S3") == "S3"


@pytest.mark.unit
def test_scene_to_napari_position_maps_by_source():
    assert scene_to_napari_position("S0", "zarr") == "Position_S0"
    assert scene_to_napari_position("Position_S0", "zarr") == "Position_S0"
    assert scene_to_napari_position("S0", "tif") == "S0"


@pytest.mark.unit
def test_discover_sources_prefers_parquet(tmp_path):
    _make_project(tmp_path)
    src = discover_sources(tmp_path)
    assert src.features_is_parquet is True
    assert src.features_glob.endswith("features.parquet")
    assert len(src.lut_globs) == 1
    assert len(src.predictions_globs) == 1
    assert src.has_features


@pytest.mark.unit
def test_discover_sources_csv_fallback(tmp_path):
    _make_project(tmp_path, features_parquet=False)
    src = discover_sources(tmp_path)
    assert src.features_is_parquet is False
    assert src.features_glob.endswith("features.csv")


@pytest.mark.unit
def test_discover_sources_timestamped_csv(tmp_path):
    """A prefixed/timestamped batch-output CSV is discovered as the features table."""
    fdir = tmp_path / "features"
    fdir.mkdir()
    (fdir / "Denoised_Crop_features_20260613_205538.csv").write_text("object_id,timepoint\n1,0\n")
    src = discover_sources(tmp_path)
    assert src.has_features
    assert src.features_is_parquet is False
    assert src.features_glob.endswith("Denoised_Crop_features_20260613_205538.csv")


@pytest.mark.unit
def test_discover_sources_ignores_cp_features(tmp_path):
    """Per-scene cp_measure outputs must not be picked as the main features table."""
    fdir = tmp_path / "features"
    fdir.mkdir()
    (fdir / "cp_features_S0.csv").write_text("object_id,timepoint\n1,0\n")
    (fdir / "Crop_features_20260613_205538.csv").write_text("object_id,timepoint\n1,0\n")
    src = discover_sources(tmp_path)
    assert src.features_glob.endswith("Crop_features_20260613_205538.csv")


@pytest.mark.unit
def test_discover_sources_only_cp_features_finds_nothing(tmp_path):
    """A features dir containing only cp_features_* yields no main table."""
    fdir = tmp_path / "features"
    fdir.mkdir()
    (fdir / "cp_features_S0.csv").write_text("object_id,timepoint\n1,0\n")
    src = discover_sources(tmp_path)
    assert not src.has_features


@pytest.mark.unit
def test_store_merges_track_and_class(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    assert store.scenes() == ["S0"]
    assert store.track_ids() == [100, 200]
    df = store.get_track_timeseries([100, 200], ["volume", "predicted_class"])
    assert len(df) == 4
    row = df[(df.track_id == 100) & (df.timepoint == 1)].iloc[0]
    assert row["volume"] == 11.0
    assert row["predicted_class"] == "S"


@pytest.mark.unit
def test_get_object_rows_without_tracking_returns_untracked_objects(tmp_path):
    import shutil

    root = _make_project(tmp_path)
    shutil.rmtree(root / "tracked")
    store = TrackDataStore(discover_sources(root))
    assert store.track_ids() == []
    df = store.get_object_rows(["volume", "predicted_class"], scene="S0")
    assert len(df) == 4
    assert df["track_id"].isna().all()
    assert {"timepoint", "object_id", "volume", "predicted_class"}.issubset(df.columns)
    assert len(store.get_object_rows(["volume"], limit=2)) == 2
    g1 = store.get_object_rows(["predicted_class"], spec=FilterSpec(classes=("G1",)))
    assert set(g1["predicted_class"]) == {"G1"}


@pytest.mark.unit
def test_store_scene_name_normalization_joins(tmp_path):
    """features scene_id=S0 must join LUT scene_id=Position_S0."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, lut_scene="Position_S0")))
    df = store.get_track_timeseries([100], ["volume"])
    assert set(df["track_id"]) == {100}


@pytest.mark.unit
def test_store_missing_predictions_yields_null_class(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_predictions=False)))
    df = store.get_track_timeseries([100, 200], ["volume", "predicted_class"])
    assert df["predicted_class"].isna().all()
    assert store.track_ids() == [100, 200]


@pytest.mark.unit
def test_predictions_do_not_bleed_across_scenes(tmp_path):
    """Two scenes sharing (object_id, timepoint) must keep their own classes."""
    feat = tmp_path / "features"
    feat.mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["S0", "S0", "S1", "S1"],
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 1, 1],  # identical object_id/timepoint across scenes
            "volume": [10.0, 11.0, 50.0, 51.0],
        }
    ).to_parquet(feat / "features.parquet")

    for scene, track in (("S0", 100), ("S1", 300)):
        trk = tmp_path / "tracked" / scene
        trk.mkdir(parents=True)
        pd.DataFrame(
            {
                "scene_id": [scene, scene],
                "timepoint": [0, 1],
                "object_id": [1, 1],
                "track_id": [track, track],
                "parent_id": [-1, -1],
            }
        ).to_csv(trk / "object_id_to_track_id.csv", index=False)

    cls = tmp_path / "classifier_predictions" / "m1"
    cls.mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["S0", "S0", "S1", "S1"],
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 1, 1],
            "predicted_class": ["G1", "S", "M", "G2"],
            "confidence": [0.9, 0.8, 0.7, 0.6],
        }
    ).to_csv(cls / "predictions.csv", index=False)

    store = TrackDataStore(discover_sources(tmp_path))
    s0 = store.get_track_timeseries([100], ["predicted_class"], scene="S0")
    s1 = store.get_track_timeseries([300], ["predicted_class"], scene="S1")
    # No fan-out (one row per timepoint) and each scene keeps its own labels.
    assert len(s0) == 2 and len(s1) == 2
    assert set(s0["predicted_class"]) == {"G1", "S"}
    assert set(s1["predicted_class"]) == {"M", "G2"}


@pytest.mark.unit
def test_is_stale_detects_newly_added_lut_file(tmp_path):
    """A LUT file added after construction must flip is_stale() to True."""
    _make_project(tmp_path)
    store = TrackDataStore(discover_sources(tmp_path))
    assert store.is_stale() is False
    new_lut = tmp_path / "tracked" / "Position_S9"
    new_lut.mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S9"],
            "timepoint": [0],
            "object_id": [1],
            "track_id": [999],
            "parent_id": [-1],
        }
    ).to_csv(new_lut / "object_id_to_track_id.csv", index=False)
    assert store.is_stale() is True


@pytest.mark.unit
def test_plate_metadata_is_never_a_numeric_feature(tmp_path):
    """Metadata_* columns (plate position, dose) are annotation, not plottable features."""
    root = _make_project(tmp_path)
    path = root / "features" / "features.parquet"
    features = pd.read_parquet(path)
    features["Metadata_Site"] = 1
    features["Metadata_dose"] = 0.5
    features.to_parquet(path)
    numeric = TrackDataStore(discover_sources(root)).numeric_feature_columns()
    assert "volume" in numeric
    assert not [c for c in numeric if c.startswith("Metadata_")]


@pytest.mark.unit
def test_column_classification(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    assert "volume" in store.numeric_feature_columns()
    assert "object_id" not in store.numeric_feature_columns()
    assert "predicted_class" in store.categorical_columns()
    assert "volume" in store.all_columns()


@pytest.mark.unit
def test_query_cache_memoizes_and_is_copy_safe(tmp_path):
    # PERF: repeated read-only queries (the Data Viewer re-fires every panel's figure
    # on a panel add) hit a per-instance cache instead of re-querying DuckDB. The
    # cached value is COPY-returned so a caller mutating it can't corrupt the cache.
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    first = store.track_ids()
    assert store._query_cache, "a memoized query should populate the cache"
    # Mutating the returned list must not affect a subsequent cached read.
    first.append(-999)
    second = store.track_ids()
    assert -999 not in second
    assert second == sorted(second)  # still the real ids

    # DataFrame results are copy-returned too (mutation-safe).
    df1 = store.get_class_proportions()
    df1.loc[:, "fraction"] = -1.0
    df2 = store.get_class_proportions()
    assert (df2["fraction"] != -1.0).any()


@pytest.mark.unit
def test_query_cache_is_per_store_instance(tmp_path):
    # The cache lives on the store instance, so a fresh store (e.g. after a classifier
    # rebuild, which constructs a new TrackDataStore) starts empty and never serves
    # stale data across a re-merge.
    sources = discover_sources(_make_project(tmp_path))
    s1 = TrackDataStore(sources)
    s1.track_ids()
    assert s1._query_cache
    s2 = TrackDataStore(sources)
    assert s2._query_cache == {}


@pytest.mark.unit
def test_class_proportions_sum_to_one(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    cp = store.get_class_proportions()
    sums = cp.groupby("x")["fraction"].sum()
    assert pytest.approx(1.0, abs=1e-6) == sums.loc[0]
    assert pytest.approx(1.0, abs=1e-6) == sums.loc[1]


@pytest.mark.unit
def test_feature_distribution_filters(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    dist = store.get_feature_distribution("volume", track_ids=[100])
    assert set(dist["track_id"]) == {100}
    assert len(dist) == 2


@pytest.mark.unit
def test_empty_track_ids_returns_empty(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    df = store.get_track_timeseries([], ["volume"])
    assert df.empty


@pytest.mark.unit
def test_store_requires_features():
    with pytest.raises(FileNotFoundError):
        TrackDataStore(DataSources(features_glob="", features_is_parquet=True))


@pytest.mark.unit
def test_where_empty_spec_returns_no_filter(tmp_path):
    """An all-default FilterSpec must produce an empty fragment and no params."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    where, params = store._where(FilterSpec())
    assert where == ""
    assert params == []


@pytest.mark.unit
def test_where_scene_uses_normalized_scene_key(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    where, params = store._where(FilterSpec(scene="Position_S0"))
    assert where == "scene_key = ?"
    assert params == ["S0"]


@pytest.mark.unit
def test_where_track_ids_in_clause(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    where, params = store._where(FilterSpec(track_ids=(100, 200)))
    assert where == "track_id IN (?, ?)"
    assert params == [100, 200]


@pytest.mark.unit
def test_where_classes_in_clause(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    where, params = store._where(FilterSpec(classes=("G1", "S")))
    assert where == '"predicted_class" IN (?, ?)'
    assert params == ["G1", "S"]


@pytest.mark.unit
def test_where_timepoint_range_between(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    where, params = store._where(FilterSpec(timepoint_range=(0.0, 1.0)))
    assert where == "timepoint BETWEEN ? AND ?"
    assert params == [0.0, 1.0]


@pytest.mark.unit
def test_where_numeric_range_quotes_validated_column(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    where, params = store._where(FilterSpec(numeric_ranges=(("volume", 5.0, 15.0),)))
    assert where == '"volume" BETWEEN ? AND ?'
    assert params == [5.0, 15.0]


@pytest.mark.unit
def test_where_confidence_range_bound_params(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    where, params = store._where(FilterSpec(confidence_range=(0.85, 0.95)))
    assert where == "confidence BETWEEN ? AND ?"
    assert params == [0.85, 0.95]


@pytest.mark.unit
def test_where_composes_all_filters_with_and(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    spec = FilterSpec(
        scene="S0",
        track_ids=(100,),
        classes=("G1",),
        timepoint_range=(0.0, 1.0),
        numeric_ranges=(("volume", 5.0, 15.0),),
        confidence_range=(0.5, 1.0),
    )
    where, params = store._where(spec)
    assert where == (
        'scene_key = ? AND track_id IN (?) AND "predicted_class" IN (?) '
        'AND timepoint BETWEEN ? AND ? AND "volume" BETWEEN ? AND ? AND confidence BETWEEN ? AND ?'
    )
    assert params == ["S0", 100, "G1", 0.0, 1.0, 5.0, 15.0, 0.5, 1.0]


@pytest.mark.unit
def test_where_rejects_injection_column_name(tmp_path):
    """A malicious numeric-range column name must be rejected, not interpolated."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    with pytest.raises(ValueError):
        store._where(FilterSpec(numeric_ranges=(('volume"; DROP TABLE merged;--', 0.0, 1.0),)))


@pytest.mark.unit
def test_column_range_returns_min_max(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    assert store.column_range("volume") == (10.0, 21.0)


@pytest.mark.unit
def test_column_range_all_null_returns_zero_pair(tmp_path):
    """A column with no non-null values yields (0.0, 0.0) for slider bounds."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_predictions=False)))
    assert store.column_range("confidence") == (0.0, 0.0)


@pytest.mark.unit
def test_column_range_rejects_injection_column(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    with pytest.raises(ValueError):
        store.column_range('volume"; DROP TABLE merged;--')


@pytest.mark.unit
def test_summary_stats_unfiltered(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    stats = store.summary_stats("volume")
    assert stats["n_objects"] == 4
    assert stats["n_tracks"] == 2
    assert stats["n_timepoints"] == 2
    assert stats["mean"] == pytest.approx(15.5)
    assert stats["median"] == pytest.approx(15.5)


@pytest.mark.unit
def test_summary_stats_respects_filter(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    stats = store.summary_stats("volume", FilterSpec(track_ids=(100,)))
    assert stats["n_objects"] == 2
    assert stats["n_tracks"] == 1
    assert stats["mean"] == pytest.approx(10.5)


@pytest.mark.unit
def test_get_table_page_columns_and_limit(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    page = store.get_table_page(["track_id", "timepoint", "volume"], limit=2, offset=0, order_by="volume")
    assert list(page.columns) == ["track_id", "timepoint", "volume"]
    assert len(page) == 2
    assert list(page["volume"]) == [10.0, 11.0]


@pytest.mark.unit
def test_get_table_page_offset(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    page = store.get_table_page(["volume"], limit=2, offset=2, order_by="volume")
    assert list(page["volume"]) == [20.0, 21.0]


@pytest.mark.unit
def test_get_table_page_respects_filter(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    page = store.get_table_page(["volume"], spec=FilterSpec(track_ids=(200,)))
    assert sorted(page["volume"]) == [20.0, 21.0]


@pytest.mark.unit
def test_get_table_page_rejects_injection_order_by(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    with pytest.raises(ValueError):
        store.get_table_page(["volume"], order_by="volume; DROP TABLE merged;--")


@pytest.mark.unit
def test_query_methods_accept_spec(tmp_path):
    """Existing query methods AND a passed FilterSpec into their WHERE."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    df = store.get_track_timeseries([100, 200], ["volume"], spec=FilterSpec(track_ids=(100,)))
    # The narrower spec.track_ids combine with the positional track_ids kwarg;
    # the kwarg overrides spec.track_ids so all requested tracks return.
    assert set(df["track_id"]) == {100, 200}

    dist = store.get_feature_distribution("volume", spec=FilterSpec(classes=("G1",)))
    assert len(dist) == 2  # only G1-classified objects

    cp = store.get_class_proportions(spec=FilterSpec(classes=("G1",)))
    assert set(cp["category"]) == {"G1"}


def _make_centroid_project(root: Path) -> Path:
    """Project with 3D centroid columns (real-style names) + a categorical column.

    Two tracks at distinct spatial positions, two timepoints each, with the
    centroid drifting over time so per-track MEAN differs from any single
    timepoint. Track 100 sits near the origin; track 200 is far away.
    """
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "volume": [10.0, 11.0, 20.0, 21.0],
            # Real-project naming: gpu_centroid_<axis>_um_<suffix>.
            "gpu_centroid_x_um_C1": [0.0, 2.0, 100.0, 102.0],
            "gpu_centroid_y_um_C1": [0.0, 0.0, 100.0, 100.0],
            "gpu_centroid_z_um_C1": [0.0, 0.0, 50.0, 50.0],
            "cell_type": ["alpha", "alpha", "beta", "beta"],
        }
    ).to_parquet(feat / "features.parquet")

    trk = root / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "track_id": [100, 100, 200, 200],
            "parent_id": [-1, -1, -1, -1],
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    return root


@pytest.mark.unit
def test_get_track_centroids_3d_mean_across_timepoints(tmp_path):
    store = TrackDataStore(discover_sources(_make_centroid_project(tmp_path)))
    df = store.get_track_centroids_3d()
    # No scene: a track is its id within its scene (ids repeat across scenes), so scene_key leads.
    assert set(df.columns) == {"scene_key", "track_id", "centroid_x", "centroid_y", "centroid_z"}
    assert set(store.get_track_centroids_3d(scene="S0").columns) == {
        "track_id",
        "centroid_x",
        "centroid_y",
        "centroid_z",
    }
    assert sorted(df["track_id"]) == [100, 200]
    t100 = df[df["track_id"] == 100].iloc[0]
    # MEAN of x over t0/t1: (0+2)/2 = 1.0
    assert t100["centroid_x"] == pytest.approx(1.0)
    assert t100["centroid_y"] == pytest.approx(0.0)
    assert t100["centroid_z"] == pytest.approx(0.0)


@pytest.mark.unit
def test_get_unselected_centroids_3d_excludes_selected(tmp_path):
    # The grey-overlay complement returns every track EXCEPT the selected ids.
    store = TrackDataStore(discover_sources(_make_centroid_project(tmp_path)))
    df = store.get_unselected_centroids_3d([100])
    assert sorted(df["track_id"]) == [200]
    # Excluding nothing returns all tracks (same as get_track_centroids_3d).
    assert sorted(store.get_unselected_centroids_3d([])["track_id"]) == [100, 200]


@pytest.mark.unit
def test_get_unselected_centroids_3d_empty_exclude_respects_filter(tmp_path):
    # Regression for the "Grey context dots" no-op: with an empty exclude list
    # (no explicit dv-tracks isolation) the complement must still respect the
    # active non-id filter and ignore spec.track_ids — proving the callback can
    # fire the overlay whenever the toggle is on, not only when ids are isolated.
    store = TrackDataStore(discover_sources(_make_centroid_project(tmp_path)))
    # An active timepoint filter (t1 only) plus a spec.track_ids that the
    # complement must DROP (it isolates only track 100). Empty exclude_ids.
    spec = FilterSpec(track_ids=(100,), timepoint_range=(1, 1))
    df = store.get_unselected_centroids_3d([], spec=spec, at_timepoint=1)
    # spec.track_ids is ignored (both tracks present), the timepoint filter holds
    # (x of track 100 at t1 is 2.0, not the 1.0 mean), and nothing is excluded.
    assert sorted(df["track_id"]) == [100, 200]
    t100 = df[df["track_id"] == 100].iloc[0]
    assert t100["centroid_x"] == pytest.approx(2.0)


@pytest.mark.unit
def test_get_track_centroids_3d_at_timepoint(tmp_path):
    store = TrackDataStore(discover_sources(_make_centroid_project(tmp_path)))
    df = store.get_track_centroids_3d(at_timepoint=1)
    t100 = df[df["track_id"] == 100].iloc[0]
    # At t1 the x centroid is 2.0 (not the 1.0 mean).
    assert t100["centroid_x"] == pytest.approx(2.0)
    assert len(df) == 2  # one row per track at that timepoint


@pytest.mark.unit
def test_get_track_centroids_3d_respects_spec(tmp_path):
    store = TrackDataStore(discover_sources(_make_centroid_project(tmp_path)))
    df = store.get_track_centroids_3d(spec=FilterSpec(track_ids=(100,)))
    assert list(df["track_id"]) == [100]


@pytest.mark.unit
def test_get_track_centroids_3d_no_centroid_columns(tmp_path):
    """A project without centroid columns yields an empty (track_id-only) frame."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    df = store.get_track_centroids_3d()
    assert df.empty
    assert list(df.columns) == ["track_id"]


@pytest.mark.unit
def test_nearest_neighbor_tracks_orders_by_distance(tmp_path):
    store = TrackDataStore(discover_sources(_make_centroid_project(tmp_path)))
    # Only two tracks; 200 is the sole other track and must be returned.
    nn = store.nearest_neighbor_tracks(100, k=5)
    assert nn == [200]
    # The query track is never its own neighbour.
    assert 100 not in nn


@pytest.mark.unit
def test_nearest_neighbor_tracks_k_orders_nearest_first(tmp_path):
    """With several tracks the result is ordered nearest-first and excludes self."""
    feat = tmp_path / "features"
    feat.mkdir(parents=True)
    # Tracks at x = 0, 1, 5, 100 (all same y/z); query from track at x=0.
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 0, 0, 0],
            "object_id": [1, 2, 3, 4],
            "gpu_centroid_x_um": [0.0, 1.0, 5.0, 100.0],
            "gpu_centroid_y_um": [0.0, 0.0, 0.0, 0.0],
            "gpu_centroid_z_um": [0.0, 0.0, 0.0, 0.0],
        }
    ).to_parquet(feat / "features.parquet")
    trk = tmp_path / "tracked" / "Position_S0"
    trk.mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * 4,
            "timepoint": [0, 0, 0, 0],
            "object_id": [1, 2, 3, 4],
            "track_id": [10, 20, 30, 40],
            "parent_id": [-1, -1, -1, -1],
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)

    store = TrackDataStore(discover_sources(tmp_path))
    nn = store.nearest_neighbor_tracks(10, k=2)
    assert nn == [20, 30]  # nearest first, self excluded, far track dropped at k=2


@pytest.mark.unit
def test_nearest_neighbor_tracks_unknown_track_returns_empty(tmp_path):
    store = TrackDataStore(discover_sources(_make_centroid_project(tmp_path)))
    assert store.nearest_neighbor_tracks(99999) == []


@pytest.mark.unit
def test_categorical_filter_on_arbitrary_column(tmp_path):
    """classes/classes_column filters any low-cardinality string column."""
    store = TrackDataStore(discover_sources(_make_centroid_project(tmp_path)))
    spec = FilterSpec(classes=("beta",), classes_column="cell_type")
    where, params = store._where(spec)
    assert where == '"cell_type" IN (?)'
    assert params == ["beta"]
    page = store.get_table_page(["track_id", "cell_type", "volume"], spec=spec)
    assert set(page["cell_type"]) == {"beta"}
    assert set(page["track_id"]) == {200}


@pytest.mark.unit
def test_categorical_filter_rejects_injection_column(tmp_path):
    store = TrackDataStore(discover_sources(_make_centroid_project(tmp_path)))
    with pytest.raises(ValueError):
        store._where(FilterSpec(classes=("x",), classes_column='cell_type"; DROP TABLE merged;--'))


@pytest.mark.unit
def test_is_stale_detects_changes(tmp_path):
    _make_project(tmp_path)
    src = discover_sources(tmp_path)
    store = TrackDataStore(src)
    assert store.is_stale() is False
    # Touch the LUT with new mtime + content.
    lut = Path(src.lut_globs[0])
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"],
            "timepoint": [0],
            "object_id": [1],
            "track_id": [999],
            "parent_id": [-1],
        }
    ).to_csv(lut, index=False)
    assert store.is_stale() is True


# --------------------------------------------------------------------- QC / F14-F17


def _make_qc_project(root: Path) -> Path:
    """Project for QC / outlier / zone tests (F14-F17).

    Three tracks of differing length, a large-volume outlier object, the µm³
    volume discriminator column (``gpu_volume_um3_*``), 3D centroids, and
    predictions (mostly one class per track). Object ids are unique per row so
    every LUT row has a matching feature row (the merge is a LEFT JOIN FROM
    features, so LUT-only rows are dropped):

    - Track 100: 4 timepoints, centroid at the origin, class mostly G1.
    - Track 200: 4 timepoints; one timepoint is a large-volume outlier (1000),
      centroid far away, class mostly S.
    - Track 300: 1 timepoint (short track), centroid far from the origin.

    Volume values (9 rows): [10, 10, 30, 30, 20, 1000, 40, 40, 25] -> sorted
    [10, 10, 20, 25, 30, 30, 40, 40, 1000], median = 30.0. So 2.5 x median = 75
    flags only 1000 (above); median / 2 = 15 flags the two 10.0 rows (below).
    """
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 9,
            "timepoint": [0, 1, 2, 3, 0, 1, 2, 3, 0],
            "object_id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "gpu_volume_um3_C1_nuclei_Crop": [10.0, 10.0, 30.0, 30.0, 20.0, 1000.0, 40.0, 40.0, 25.0],
            "gpu_centroid_x_um_C1": [0.0, 0.0, 0.0, 0.0, 100.0, 100.0, 100.0, 100.0, 200.0],
            "gpu_centroid_y_um_C1": [0.0, 0.0, 0.0, 0.0, 100.0, 100.0, 100.0, 100.0, 200.0],
            "gpu_centroid_z_um_C1": [0.0, 0.0, 0.0, 0.0, 50.0, 50.0, 50.0, 50.0, 100.0],
        }
    ).to_parquet(feat / "features.parquet")

    trk = root / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * 9,
            "timepoint": [0, 1, 2, 3, 0, 1, 2, 3, 0],
            "object_id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "track_id": [100, 100, 100, 100, 200, 200, 200, 200, 300],
            "parent_id": [-1] * 9,
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)

    cls = root / "classifier_predictions" / "m1"
    cls.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 9,
            "timepoint": [0, 1, 2, 3, 0, 1, 2, 3, 0],
            "object_id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            # Track 100 modal class G1 (3x G1, 1x M at t3); track 200 modal class S.
            "predicted_class": ["G1", "G1", "G1", "M", "S", "S", "M", "S", "G2"],
            "confidence": [0.9] * 9,
        }
    ).to_csv(cls / "predictions.csv", index=False)
    return root


@pytest.mark.unit
def test_column_median_unfiltered(tmp_path):
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    vol = store.volume_column()
    assert vol is not None
    # Values sorted [10, 10, 20, 25, 30, 30, 40, 40, 1000] -> median 30.0.
    assert store.column_median(vol) == pytest.approx(30.0)


@pytest.mark.unit
def test_column_median_respects_filter(tmp_path):
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    vol = store.volume_column()
    # Track 100 only: [10, 10, 30, 30] -> median 20.0.
    assert store.column_median(vol, FilterSpec(track_ids=(100,))) == pytest.approx(20.0)


@pytest.mark.unit
def test_column_median_rejects_injection_column(tmp_path):
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    with pytest.raises(ValueError):
        store.column_median('volume"; DROP TABLE merged;--')


@pytest.mark.unit
def test_outlier_filter_above_selects_large_volume(tmp_path):
    """The above-rule flags only the 1000-volume outlier row ('Show only flagged')."""
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    spec = FilterSpec(outlier_col=VOLUME_SENTINEL, outlier_factor=2.5, outlier_direction="above", qc_invert=True)
    vol = store.volume_column()
    page = store.get_table_page(["track_id", "timepoint", vol], spec=spec)
    assert len(page) == 1
    assert list(page[vol]) == [1000.0]
    assert list(page["track_id"]) == [200]


@pytest.mark.unit
def test_outlier_filter_below_selects_small_volume(tmp_path):
    """The below-rule (col < median / N) flags rows well under the median."""
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    # median 30.0; below with factor 2.0 -> col < 15.0 -> only the two 10.0 rows.
    spec = FilterSpec(outlier_col=VOLUME_SENTINEL, outlier_factor=2.0, outlier_direction="below", qc_invert=True)
    vol = store.volume_column()
    page = store.get_table_page([vol], spec=spec)
    assert sorted(page[vol]) == [10.0, 10.0]


@pytest.mark.unit
def test_outlier_filter_both_selects_high_and_low(tmp_path):
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    # both: col > 75.0 OR col < 12.0 -> {1000.0} U {10.0, 10.0}.
    spec = FilterSpec(outlier_col=VOLUME_SENTINEL, outlier_factor=2.5, outlier_direction="both", qc_invert=True)
    vol = store.volume_column()
    page = store.get_table_page([vol], spec=spec)
    assert sorted(page[vol]) == [10.0, 10.0, 1000.0]


@pytest.mark.unit
def test_outlier_filter_invalid_direction_raises(tmp_path):
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    spec = FilterSpec(outlier_col=VOLUME_SENTINEL, outlier_factor=2.5, outlier_direction="sideways")
    with pytest.raises(ValueError):
        store._where(spec)


@pytest.mark.unit
def test_min_track_length_keeps_long_tracks(tmp_path):
    """min_track_length excludes the 1-timepoint track 300, keeps the 4-long ones."""
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    spec = FilterSpec(min_track_length=4)
    page = store.get_table_page(["track_id"], spec=spec, limit=1000)
    assert set(page["track_id"]) == {100, 200}
    assert 300 not in set(page["track_id"])


@pytest.mark.unit
def test_min_track_length_composes_with_scene(tmp_path):
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    spec = FilterSpec(scene="S0", min_track_length=2)
    where, params = store._where(spec)
    # Scene predicate AND NOT(short-track flag). The subquery reuses the same
    # ordinary-filter WHERE (here just scene), ignores untracked rows and counts
    # DISTINCT timepoints so a predictions-join fan-out can't inflate the length.
    assert where == (
        "scene_key = ? AND NOT (COALESCE((scene_key, track_id) IN (SELECT scene_key, track_id FROM merged "
        "WHERE scene_key = ? AND track_id IS NOT NULL GROUP BY scene_key, track_id "
        "HAVING COUNT(DISTINCT timepoint) < ?), FALSE))"
    )
    assert params == ["S0", "S0", 2]


@pytest.mark.unit
def test_qc_invert_flips_membership(tmp_path):
    """qc_invert turns 'hide flagged' (the default) into 'show only flagged'."""
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    vol = store.volume_column()
    excl = FilterSpec(outlier_col=VOLUME_SENTINEL, outlier_factor=2.5, outlier_direction="above")
    flag = FilterSpec(outlier_col=VOLUME_SENTINEL, outlier_factor=2.5, outlier_direction="above", qc_invert=True)
    flagged = store.get_table_page([vol], spec=flag, limit=1000)
    kept = store.get_table_page([vol], spec=excl, limit=1000)
    assert list(flagged[vol]) == [1000.0]
    # The default set is everything except the flagged row (9 - 1 = 8 rows).
    assert 1000.0 not in list(kept[vol])
    assert len(kept) == 8


@pytest.mark.unit
def test_outlier_median_reflects_ordinary_filters(tmp_path):
    """The outlier median subquery must include the active ordinary filters, not
    just scene — otherwise 'volume > N x median' uses a median from outside the
    on-screen (e.g. class-filtered) selection."""
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    spec = FilterSpec(
        scene="S0", classes=("interphase",), outlier_col=VOLUME_SENTINEL, outlier_factor=2.5, outlier_direction="above"
    )
    where, _ = store._where(spec)
    # The median subquery carries the SAME predicates as the rows (scene + class),
    # so it is the median of the filtered set.
    assert '"predicted_class" IN' in where
    assert 'FROM merged WHERE scene_key = ? AND "predicted_class" IN' in where


@pytest.mark.unit
def test_qc_invert_only_affects_qc_predicates(tmp_path):
    """The QC mode wraps ONLY the QC predicate, leaving ordinary filters intact."""
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    hide = FilterSpec(track_ids=(200,), min_track_length=4)
    where, _ = store._where(hide)
    # track_ids clause stays un-negated; only the short-track flag is NOT(...).
    assert where.startswith("track_id IN (?) AND NOT (")
    show = FilterSpec(track_ids=(200,), min_track_length=4, qc_invert=True)
    where, _ = store._where(show)
    assert where.startswith("track_id IN (?) AND (COALESCE(")


@pytest.mark.unit
def test_export_outlier_rows_contents(tmp_path):
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    df = store.export_outlier_rows(VOLUME_SENTINEL, 2.5, "above")
    assert list(df.columns) == ["track_id", "timepoint", "object_id", "scene_key", "value"]
    assert len(df) == 1
    row = df.iloc[0]
    assert row["track_id"] == 200
    assert row["timepoint"] == 1
    assert row["value"] == pytest.approx(1000.0)
    assert row["scene_key"] == "S0"


@pytest.mark.unit
def test_short_tracks_contents(tmp_path):
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    df = store.short_tracks(min_len=2)
    # Only track 300 (length 1) is shorter than 2.
    assert list(df["track_id"]) == [300]
    assert list(df["length"]) == [1]


@pytest.mark.unit
def test_short_tracks_none_when_all_long(tmp_path):
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    df = store.short_tracks(min_len=1)
    assert df.empty


@pytest.mark.unit
def test_short_tracks_keys_a_track_on_its_scene(tmp_path):
    """Each scene's tracker numbers its tracks from 1, so S1's one-frame track 1 is short
    although S0 also has a (three-frame) track 1. Grouped on the id alone the two read as
    one four-frame track: the All-scenes export missed it while the min-track-length
    filter flagged it."""
    feat = tmp_path / "features"
    feat.mkdir()
    pd.DataFrame(
        {"scene_id": ["S0", "S0", "S0", "S1"], "timepoint": [0, 1, 2, 0], "object_id": 1, "volume": 1.0}
    ).to_parquet(feat / "features.parquet")
    for scene, timepoints in (("S0", [0, 1, 2]), ("S1", [0])):
        run = tmp_path / "tracked" / f"plate_{scene}"
        run.mkdir(parents=True)
        pd.DataFrame(
            {"scene_id": scene, "timepoint": timepoints, "object_id": 1, "track_id": 1, "parent_id": -1}
        ).to_csv(run / "object_id_to_track_id.csv", index=False)
    store = TrackDataStore(discover_sources(tmp_path), use_cache=False)
    try:
        short = store.short_tracks(2)
        assert short["track_id"].tolist() == [1] and short["length"].tolist() == [1]
        assert short["scene_key"].tolist() == ["S1"]  # which scene's track 1 it is
        flagged = store.get_table_page(["scene_key", "track_id"], spec=FilterSpec(min_track_length=2, qc_invert=True))
        assert flagged.values.tolist() == [["S1", 1]]
        assert store.short_tracks(2, scene="S0").empty
    finally:
        store.close()


def _two_tracked_projects(tmp_path):
    """Two projects with the same scene and track ids; only project "a" has a large object."""
    from bfs2.analytics.multi_store import MultiProjectDataStore
    from bfs2.analytics.workspace import ProjectEntry

    entries = []
    for name, volumes in (("a", [10.0, 10.0, 100.0]), ("b", [10.0, 10.0, 10.0])):
        root = tmp_path / name
        (root / "features").mkdir(parents=True)
        keys = {"scene_id": "S0", "timepoint": [0, 1, 0], "object_id": [1, 1, 2]}
        pd.DataFrame({**keys, "gpu_volume_um3": volumes}).to_parquet(root / "features" / "features.parquet")
        run = root / "tracked" / "plate_S0"
        run.mkdir(parents=True)
        pd.DataFrame({**keys, "track_id": [1, 1, 2], "parent_id": -1}).to_csv(
            run / "object_id_to_track_id.csv", index=False
        )
        entries.append(ProjectEntry(root=root, dataset_id=name))
    return MultiProjectDataStore(entries)


@pytest.mark.unit
def test_qc_exports_name_the_project_of_each_row(tmp_path):
    """A comparison of two projects: their scene keys and track ids repeat, so an export row
    is only identified with its dataset_id. Grouped on the id alone, each project's one-frame
    track 2 and two-frame track 1 merged into tracks of 2 and 4 frames and no short track was
    exported; the outlier rows did not say which project the large object belongs to."""
    store = _two_tracked_projects(tmp_path)
    try:
        short = store.short_tracks(2)
        assert short[["dataset_id", "scene_key", "track_id", "length"]].values.tolist() == [
            ["a", "S0", 2, 1],
            ["b", "S0", 2, 1],
        ]
        rows = store.export_outlier_rows(VOLUME_SENTINEL, 2.0)
        assert rows[["dataset_id", "scene_key", "track_id", "value"]].values.tolist() == [["a", "S0", 2, 100.0]]
    finally:
        store.close()


@pytest.mark.unit
def test_tracks_in_zone_tuple_bounds(tmp_path):
    """Only the near-origin track (100) falls inside the zone around the origin."""
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    # Zone covering the origin but not the far track at (100,100,50).
    zone = store.tracks_in_zone((-1.0, 10.0, -1.0, 10.0, -1.0, 10.0))
    assert zone == [100]


@pytest.mark.unit
def test_tracks_in_zone_dict_bounds_includes_far_track(tmp_path):
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    bounds = {"xmin": 90.0, "xmax": 110.0, "ymin": 90.0, "ymax": 110.0, "zmin": 40.0, "zmax": 60.0}
    zone = store.tracks_in_zone(bounds)
    assert zone == [200]


@pytest.mark.unit
def test_tracks_in_zone_unbounded_sides(tmp_path):
    """None bounds are unbounded; an all-None zone returns every track with a centroid."""
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    zone = store.tracks_in_zone((None, None, None, None, None, None))
    assert sorted(zone) == [100, 200, 300]


@pytest.mark.unit
def test_tracks_in_zone_no_centroids_returns_empty(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    assert store.tracks_in_zone((0.0, 1.0, 0.0, 1.0, 0.0, 1.0)) == []


@pytest.mark.unit
def test_get_table_page_desc_returns_largest_first(tmp_path):
    """desc=True must emit ORDER BY ... DESC so the page holds the true largest rows."""
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    vol = store.volume_column()
    page = store.get_table_page([vol], limit=2, offset=0, order_by=vol, desc=True)
    # The two LARGEST volumes (1000, 40) — not the smallest-two ASC page reversed.
    assert list(page[vol]) == [1000.0, 40.0]


@pytest.mark.unit
def test_get_track_centroids_3d_carries_modal_class(tmp_path):
    """get_track_centroids_3d returns the per-track modal predicted_class."""
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    df = store.get_track_centroids_3d()
    assert "predicted_class" in df.columns
    assert df[df["track_id"] == 100].iloc[0]["predicted_class"] == "G1"
    assert df[df["track_id"] == 200].iloc[0]["predicted_class"] == "S"


@pytest.mark.unit
def test_get_track_centroids_3d_no_class_without_predictions(tmp_path):
    """No predicted_class column when the project has no predictions."""
    store = TrackDataStore(discover_sources(_make_centroid_project(tmp_path)))
    df = store.get_track_centroids_3d()
    assert "predicted_class" not in df.columns


@pytest.mark.unit
def test_get_track_centroids_3d_at_timepoint_carries_class(tmp_path):
    """At a single timepoint the per-row predicted_class is returned."""
    store = TrackDataStore(discover_sources(_make_qc_project(tmp_path)))
    df = store.get_track_centroids_3d(at_timepoint=3)
    assert df[df["track_id"] == 100].iloc[0]["predicted_class"] == "M"


# --------------------------------------------------------------------- F22 tracking stats


@pytest.mark.unit
def test_discover_sources_finds_tracking_statistics(tmp_path):
    """tracking_statistics.csv in the scene's tracking-run folder is discovered."""
    _make_project(tmp_path, with_tracking_stats=True)
    src = discover_sources(tmp_path)
    assert len(src.tracking_stats_globs) == 1
    assert src.tracking_stats_globs[0].endswith("tracking_statistics.csv")


@pytest.mark.unit
def test_tracking_stats_absent_yields_no_globs(tmp_path):
    """A project without tracking_statistics.csv exposes no tracking-stat globs."""
    _make_project(tmp_path)
    src = discover_sources(tmp_path)
    assert src.tracking_stats_globs == []


@pytest.mark.unit
def test_tracking_stat_columns_appear_in_numeric_features(tmp_path):
    """Exposed tracking-stat columns show up (prefixed) in numeric_feature_columns."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_tracking_stats=True)))
    numeric = store.numeric_feature_columns()
    for name in ("displacement", "integrated_distance", "linearity", "lifetime", "area", "volume_ratio_to_median"):
        assert f"{TRACKING_STAT_PREFIX}{name}" in numeric
    # The prefix avoids collision with the feature table's own columns / LUT ids.
    assert "track_id" not in numeric
    assert f"{TRACKING_STAT_PREFIX}displacement" in store.all_columns()


@pytest.mark.unit
def test_parent_object_number_excluded_from_numeric_features(tmp_path):
    """trk_*_number id columns are not plottable; real tracking features are (LOW6)."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_tracking_stats=True)))
    numeric = store.numeric_feature_columns()
    # Identifier column: present in the merged table but excluded from the picker.
    assert f"{TRACKING_STAT_PREFIX}parent_object_number" in store.all_columns()
    assert f"{TRACKING_STAT_PREFIX}parent_object_number" not in numeric
    # A genuine tracking measurement remains selectable.
    assert f"{TRACKING_STAT_PREFIX}displacement" in numeric


@pytest.mark.unit
def test_tracking_stat_columns_queryable_via_timeseries(tmp_path):
    """The merged trk_* columns carry the joined per-(track, timepoint) values."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_tracking_stats=True)))
    df = store.get_track_timeseries([100, 200], ["trk_displacement", "trk_linearity"])
    assert len(df) == 4
    row = df[(df.track_id == 100) & (df.timepoint == 1)].iloc[0]
    assert row["trk_displacement"] == pytest.approx(1.0)
    assert row["trk_linearity"] == pytest.approx(0.67)


@pytest.mark.unit
def test_tracking_stats_join_does_not_fan_out(tmp_path):
    """The LEFT JOIN on (scene, object_id, timepoint) keeps one row per feature row."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_tracking_stats=True)))
    # 4 feature rows in, 4 rows out — no duplication from the tracking-stats join.
    page = store.get_table_page(["track_id", "timepoint", "trk_area"], limit=1000)
    assert len(page) == 4


@pytest.mark.unit
def test_tracking_stats_no_collision_with_feature_columns(tmp_path):
    """trk_-prefixed columns coexist with same-named feature/LUT columns."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_tracking_stats=True)))
    cols = store.all_columns()
    # The feature table's own column survives un-prefixed; the tracking-stat
    # area is exposed separately as trk_area.
    assert "volume" in cols
    assert "trk_area" in cols
    assert "track_id" in cols  # from the LUT, not shadowed by the stats join


@pytest.mark.unit
def test_tracking_stats_scene_match_no_cross_scene_bleed(tmp_path):
    """tracking_statistics rows only join their own scene (object_id/tp repeat)."""
    feat = tmp_path / "features"
    feat.mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["S0", "S0", "S1", "S1"],
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 1, 1],  # identical object_id/timepoint across scenes
            "volume": [10.0, 11.0, 50.0, 51.0],
        }
    ).to_parquet(feat / "features.parquet")

    for scene, track, disp in (("S0", 100, 5.0), ("S1", 300, 99.0)):
        lut = tmp_path / "tracked" / scene
        lut.mkdir(parents=True)
        pd.DataFrame(
            {
                "scene_id": [scene, scene],
                "timepoint": [0, 1],
                "object_id": [1, 1],
                "track_id": [track, track],
                "parent_id": [-1, -1],
            }
        ).to_csv(lut / "object_id_to_track_id.csv", index=False)
        stats = lut  # one tracking run per scene: its statistics sit beside its LUT
        pd.DataFrame(
            {
                "position": [scene, scene],
                "timepoint": [0, 1],
                "object_id": [1, 1],
                "track_id": [track, track],
                "displacement": [0.0, disp],
                "linearity": [1.0, 0.5],
            }
        ).to_csv(stats / "tracking_statistics.csv", index=False)

    store = TrackDataStore(discover_sources(tmp_path))
    s0 = store.get_track_timeseries([100], ["trk_displacement"], scene="S0")
    s1 = store.get_track_timeseries([300], ["trk_displacement"], scene="S1")
    assert sorted(s0["trk_displacement"].dropna()) == [0.0, 5.0]
    assert sorted(s1["trk_displacement"].dropna()) == [0.0, 99.0]


# --------------------------------------------------------------------- F23 backend


@pytest.mark.unit
def test_get_track_centroids_3d_detects_gpu_um_columns(tmp_path):
    """Realistic gpu_centroid_<axis>_um_<suffix> columns feed the 3D scatter (F23).

    Regression: the 3D view rendered nothing when the centroid query returned no
    rows. With the real schema the per-axis columns are auto-detected and each
    returned track carries track_id + centroid x/y/z.
    """
    store = TrackDataStore(discover_sources(_make_centroid_project(tmp_path)))
    df = store.get_track_centroids_3d()
    assert {"track_id", "centroid_x", "centroid_y", "centroid_z"} <= set(df.columns)
    assert sorted(df["track_id"]) == [100, 200]
    # Every returned track has finite x/y/z (no all-NULL axis -> empty view).
    assert df[["centroid_x", "centroid_y", "centroid_z"]].notna().all().all()


@pytest.mark.unit
def test_get_track_centroids_3d_trajectory_mode_one_row_per_timepoint(tmp_path):
    """Trajectory mode returns the timepoint column, multiple rows per track,
    ordered by timepoint — the frame build_scatter3d needs for per-track paths (F26/HIGH1).
    """
    store = TrackDataStore(discover_sources(_make_centroid_project(tmp_path)))
    df = store.get_track_centroids_3d(trajectory=True)

    # The timepoint column is present (mean/at-timepoint modes omit it).
    assert "timepoint" in df.columns
    assert {"track_id", "centroid_x", "centroid_y", "centroid_z"} <= set(df.columns)

    # One row per (track, timepoint): 2 tracks x 2 timepoints = 4 rows (no GROUP BY).
    assert len(df) == 4
    t100 = df[df["track_id"] == 100]
    assert len(t100) == 2
    # Ordered by timepoint within a track, and carries the raw per-frame centroid
    # (NOT the per-track mean: x drifts 0 -> 2 over t0 -> t1).
    assert list(t100["timepoint"]) == [0, 1]
    assert list(t100["centroid_x"]) == pytest.approx([0.0, 2.0])


# --------------------------------------------------------------- F39/F40 classifiers


@pytest.mark.unit
def test_sanitize_run_suffix_makes_safe_identifier():
    """Run names become valid SQL identifier fragments (letters/digits/underscore)."""
    from bfs2.analytics.query import _VALID_IDENTIFIER

    assert sanitize_run_suffix("random_forest_classifier_20260613") == "random_forest_classifier_20260613"
    # Path-separators / dashes / dots collapse to underscores.
    assert sanitize_run_suffix("classifier_predictions/rf-run.v2") == "classifier_predictions_rf_run_v2"
    # A leading digit gets an underscore prefix so it is a valid identifier.
    assert sanitize_run_suffix("2025_run") == "_2025_run"
    # All-symbol / empty names fall back to a usable default.
    assert sanitize_run_suffix("///") == "run"
    assert sanitize_run_suffix("") == "run"
    # The class__<suffix> column name is itself a valid SQL identifier.
    assert _VALID_IDENTIFIER.match(f"{PER_RUN_CLASS_PREFIX}{sanitize_run_suffix('rf-run.v2')}")


@pytest.mark.unit
def test_list_prediction_sources_newest_first(tmp_path):
    """Both classifier runs are listed, newest (run_b) first (F39)."""
    _make_project(tmp_path, second_classifier=True)
    sources = list_prediction_sources(tmp_path)
    names = [name for name, _ in sources]
    assert names == [
        "classifier_predictions/random_forest_classifier_20260202",
        "classifier_predictions/random_forest_classifier_20260101",
    ]
    # Each entry's path is the run directory and exists on disk.
    for _, path in sources:
        assert (Path(path) / "predictions.csv").exists()


@pytest.mark.unit
def test_list_prediction_sources_empty_without_predictions(tmp_path):
    _make_project(tmp_path, with_predictions=False)
    assert list_prediction_sources(tmp_path) == []


@pytest.mark.unit
def test_discover_sources_defaults_to_newest_classifier(tmp_path):
    """With no explicit name, discovery picks the newest run as the primary (F39)."""
    _make_project(tmp_path, second_classifier=True)
    src = discover_sources(tmp_path)
    assert src.predictions_name == "classifier_predictions/random_forest_classifier_20260202"
    store = TrackDataStore(src)
    df = store.get_track_timeseries([100, 200], ["predicted_class"])
    # run_b classes drive predicted_class: object_id 1 -> M then G2, object_id 2 -> S then G1.
    row = df[(df.track_id == 100) & (df.timepoint == 0)].iloc[0]
    assert row["predicted_class"] == "M"


@pytest.mark.unit
def test_discover_sources_selects_classifier_by_name(tmp_path):
    """Selecting the older run by name drives predicted_class from THAT run (F39)."""
    _make_project(tmp_path, second_classifier=True)
    src = discover_sources(
        tmp_path,
        predictions_name="classifier_predictions/random_forest_classifier_20260101",
    )
    assert src.predictions_name == "classifier_predictions/random_forest_classifier_20260101"
    store = TrackDataStore(src)
    df = store.get_track_timeseries([100, 200], ["predicted_class"])
    # run_a classes: object_id 1 -> G1 then S.
    row = df[(df.track_id == 100) & (df.timepoint == 0)].iloc[0]
    assert row["predicted_class"] == "G1"


@pytest.mark.unit
def test_discover_sources_unknown_name_falls_back_to_newest(tmp_path):
    _make_project(tmp_path, second_classifier=True)
    src = discover_sources(tmp_path, predictions_name="does_not_exist")
    assert src.predictions_name == "classifier_predictions/random_forest_classifier_20260202"


@pytest.mark.unit
def test_merge_multiple_classifiers_per_run_columns(tmp_path):
    """Merging two runs yields class__<runA> and class__<runB> with correct values (F40)."""
    _make_project(tmp_path, second_classifier=True)
    name_a = "classifier_predictions/random_forest_classifier_20260101"
    name_b = "classifier_predictions/random_forest_classifier_20260202"
    suffix_a = sanitize_run_suffix(name_a)
    # Primary = run_b (newest); compare against run_a as an extra per-run column.
    src = discover_sources(tmp_path, extra_predictions_names=[name_a])
    assert src.predictions_name == name_b
    assert [s.name for s in src.extra_predictions] == [name_a]

    store = TrackDataStore(src)
    class_a = f"{PER_RUN_CLASS_PREFIX}{suffix_a}"
    conf_a = f"{PER_RUN_CONF_PREFIX}{suffix_a}"
    cols = store.all_columns()
    assert class_a in cols
    assert conf_a in cols
    # The primary still drives predicted_class (run_b); the per-run column carries run_a.
    df = store.get_track_timeseries([100, 200], ["predicted_class", class_a, conf_a])
    row = df[(df.track_id == 100) & (df.timepoint == 0)].iloc[0]
    assert row["predicted_class"] == "M"  # run_b
    assert row[class_a] == "G1"  # run_a
    assert row[conf_a] == pytest.approx(0.9)  # run_a confidence


@pytest.mark.unit
def test_merge_multiple_classifiers_no_row_fan_out(tmp_path):
    """Per-run join must not duplicate feature rows (F40 fan-out guard)."""
    _make_project(tmp_path, second_classifier=True)
    name_a = "classifier_predictions/random_forest_classifier_20260101"
    src = discover_sources(tmp_path, extra_predictions_names=[name_a])
    store = TrackDataStore(src)
    # 4 feature rows in, 4 rows out — the extra-classifier join doesn't fan out.
    page = store.get_table_page(["track_id", "timepoint"], limit=1000)
    assert len(page) == 4


@pytest.mark.unit
def test_merge_multiple_classifiers_dedups_duplicate_keys(tmp_path):
    """A duplicated (scene, object_id, timepoint) key in the extra run can't fan out."""
    _make_project(tmp_path, second_classifier=True)
    # Append a duplicate row for object_id=1/timepoint=0 to run_a's CSV.
    import os

    name_a = "classifier_predictions/random_forest_classifier_20260101"
    dup_csv = tmp_path / name_a / "predictions.csv"
    df_a = pd.read_csv(dup_csv)
    dup = df_a[(df_a.object_id == 1) & (df_a.timepoint == 0)].copy()
    dup["confidence"] = 0.1  # lower confidence; the original (0.9) should win
    pd.concat([df_a, dup], ignore_index=True).to_csv(dup_csv, index=False)
    # Restore run_a's old mtime so run_b stays the newest (primary) run; the
    # rewrite above would otherwise make run_a the newest and shift the primary.
    os.utime(dup_csv, (1_000_000, 1_000_000))

    src = discover_sources(tmp_path, extra_predictions_names=[name_a])
    store = TrackDataStore(src)
    page = store.get_table_page(["track_id", "timepoint"], limit=1000)
    assert len(page) == 4  # still no fan-out despite the duplicate key
    suffix_a = sanitize_run_suffix(name_a)
    conf_a = f"{PER_RUN_CONF_PREFIX}{suffix_a}"
    df = store.get_track_timeseries([100], [conf_a])
    row = df[df.timepoint == 0].iloc[0]
    assert row[conf_a] == pytest.approx(0.9)  # highest-confidence row kept


@pytest.mark.unit
def test_per_run_class_columns_in_categorical_columns(tmp_path):
    """The per-run class column is offered as a categorical (color/facet) option (F40)."""
    _make_project(tmp_path, second_classifier=True)
    name_a = "classifier_predictions/random_forest_classifier_20260101"
    src = discover_sources(tmp_path, extra_predictions_names=[name_a])
    store = TrackDataStore(src)
    class_a = f"{PER_RUN_CLASS_PREFIX}{sanitize_run_suffix(name_a)}"
    cats = store.categorical_columns()
    assert "predicted_class" in cats
    assert class_a in cats
    # The DOUBLE conf__ column is NOT a categorical option.
    assert f"{PER_RUN_CONF_PREFIX}{sanitize_run_suffix(name_a)}" not in cats


@pytest.mark.unit
def test_extra_predictions_skips_primary_run(tmp_path):
    """Requesting the primary run as an extra is a no-op (no duplicate column)."""
    _make_project(tmp_path, second_classifier=True)
    name_b = "classifier_predictions/random_forest_classifier_20260202"
    # name_b is the newest -> the primary. Asking for it as an extra is dropped.
    src = discover_sources(tmp_path, extra_predictions_names=[name_b])
    assert src.extra_predictions == ()


@pytest.mark.unit
def test_primary_predictions_join_no_fan_out_on_duplicate_keys(tmp_path):
    """REVIEW-M1: a duplicate (scene, object_id, timepoint) key in the PRIMARY
    classifier run must not fan out the feature rows (highest confidence wins)."""
    feat = tmp_path / "features"
    feat.mkdir(parents=True)
    pd.DataFrame(
        {"scene_id": ["S0", "S0"], "timepoint": [0, 1], "object_id": [1, 1], "volume": [10.0, 11.0]}
    ).to_parquet(feat / "features.parquet")
    trk = tmp_path / "tracked" / "Position_S0"
    trk.mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * 2,
            "timepoint": [0, 1],
            "object_id": [1, 1],
            "track_id": [100, 100],
            "parent_id": [-1, -1],
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    cls = tmp_path / "classifier_predictions" / "run1"
    cls.mkdir(parents=True)
    # Duplicate (S0, obj 1, t 1) row; the higher-confidence ("B", 0.8) must win.
    pd.DataFrame(
        {
            "scene_id": ["S0", "S0", "S0"],
            "timepoint": [0, 1, 1],
            "object_id": [1, 1, 1],
            "predicted_class": ["A", "B", "C"],
            "confidence": [0.9, 0.8, 0.3],
        }
    ).to_csv(cls / "predictions.csv", index=False)
    store = TrackDataStore(discover_sources(tmp_path))
    df = store.get_track_timeseries([100], ["volume", "predicted_class"])
    assert len(df) == 2  # no fan-out
    assert set(df["predicted_class"]) == {"A", "B"}


@pytest.mark.unit
def test_primary_predictions_without_class_column_does_not_crash(tmp_path):
    """REVIEW-M3: a predictions CSV lacking predicted_class is skipped, not a build error."""
    feat = tmp_path / "features"
    feat.mkdir(parents=True)
    pd.DataFrame({"scene_id": ["S0"], "timepoint": [0], "object_id": [1], "volume": [10.0]}).to_parquet(
        feat / "features.parquet"
    )
    cls = tmp_path / "classifier_predictions" / "run1"
    cls.mkdir(parents=True)
    # No predicted_class column.
    pd.DataFrame({"scene_id": ["S0"], "timepoint": [0], "object_id": [1], "confidence": [0.9]}).to_csv(
        cls / "predictions.csv", index=False
    )
    store = TrackDataStore(discover_sources(tmp_path))  # must not raise
    df = store.get_feature_distribution("volume")
    assert len(df) == 1


# ----------------------------------------------------------- F50/F51 volume helpers


@pytest.mark.unit
def test_track_volumes_returns_per_track_mean(tmp_path):
    """track_volumes returns the per-track MEAN of the µm³ volume column (F50)."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_division=True)))
    vols = store.track_volumes()
    # Parent 500: mean(80, 100) = 90.0; daughters are single-timepoint.
    assert vols[500] == pytest.approx(90.0)
    assert vols[600] == pytest.approx(60.0)
    assert vols[700] == pytest.approx(50.0)
    # Base tracks 100/200 have NULL µm³ volume -> excluded from the map.
    assert 100 not in vols
    assert 200 not in vols


@pytest.mark.unit
def test_track_volumes_respects_spec(tmp_path):
    """track_volumes honors a FilterSpec (only the requested track is returned)."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_division=True)))
    vols = store.track_volumes(spec=FilterSpec(track_ids=(500,)))
    assert set(vols) == {500}
    assert vols[500] == pytest.approx(90.0)


@pytest.mark.unit
def test_track_volumes_no_volume_column_returns_empty(tmp_path):
    """No gpu_volume_um3 column -> track_volumes returns an empty dict (F50)."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    assert store.volume_column() is None
    assert store.track_volumes() == {}


@pytest.mark.unit
def test_division_volume_conservation_ratio(tmp_path):
    """The dividing parent's ratio is (d1_first + d2_first) / parent_last (F51)."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_division=True)))
    # Lineage graph child -> [parents]: 600 and 700 both have parent 500.
    graph = {600: [500], 700: [500]}
    ratios = store.division_volume_conservation(graph)
    # (daughter600_first + daughter700_first) / parent500_last = (60 + 50) / 100 = 1.1
    assert ratios[500] == pytest.approx(1.1)


@pytest.mark.unit
def test_track_first_last_volumes_reports_null_boundary_as_unknown(tmp_path):
    """A NULL volume at a boundary timepoint must not fall back to an interior one (#701).

    `arg_min`/`arg_max` SKIP rows whose value is NULL, so parent 500 -- whose LAST
    timepoint has no volume -- came back with its t0 volume (80.0) presented as the
    last one, and track 100 -- whose FIRST timepoint has no volume -- came back with
    its t1 volume (95.0) presented as the first one. `arg_min_null`/`arg_max_null`
    report NULL instead, and the public accessor drops the track rather than
    publishing a wrong number.
    """
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_division=True, null_boundary_volumes=True)))
    first_vol, last_vol = store.track_first_last_volumes()

    # arg_max side: parent 500's last timepoint is NULL -> absent, NOT the interior 80.0.
    assert 500 not in last_vol
    assert last_vol.get(500) != pytest.approx(80.0)
    # arg_min side: track 100's first timepoint is NULL -> absent, NOT the interior 95.0.
    assert 100 not in first_vol
    assert first_vol.get(100) != pytest.approx(95.0)
    # Its own LAST timepoint is a real value and is still reported.
    assert last_vol[100] == pytest.approx(95.0)
    # Both daughters are untouched and still report their real first volumes.
    assert first_vol[600] == pytest.approx(60.0)
    assert first_vol[700] == pytest.approx(50.0)


@pytest.mark.unit
def test_division_volume_conservation_skips_null_boundary_volume(tmp_path):
    """A division with a NULL boundary volume is skipped, not given a bogus ratio (#701).

    Both daughters have real volumes here, so the ONLY reason to skip is the
    parent's unknown last volume. Before the fix `arg_max` skipped the NULL row and
    returned the parent's t0=80, and this emitted (60 + 50) / 80 = 1.375 -- a
    plausible number built from the wrong timepoint, undetectable downstream.
    """
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_division=True, null_boundary_volumes=True)))
    ratios = store.division_volume_conservation({600: [500], 700: [500]})
    assert 500 not in ratios
    assert ratios == {}


@pytest.mark.unit
def test_division_volume_conservation_omits_non_dividing(tmp_path):
    """Parents with <2 daughters are omitted from the conservation map (F51)."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_division=True)))
    # 500 divides (2 daughters); 100 is a lone child of nothing -> not a parent.
    graph = {600: [500], 700: [500], 100: [200]}  # 200 has a single daughter (100)
    ratios = store.division_volume_conservation(graph)
    assert set(ratios) == {500}
    assert 200 not in ratios  # single daughter -> not a division


@pytest.mark.unit
def test_division_volume_conservation_no_volume_column_returns_empty(tmp_path):
    """No volume column -> empty conservation map even with a division graph (F51)."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    assert store.division_volume_conservation({600: [500], 700: [500]}) == {}


@pytest.mark.unit
def test_division_volume_conservation_empty_graph_returns_empty(tmp_path):
    """An empty lineage graph yields no conservation ratios (F51)."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_division=True)))
    assert store.division_volume_conservation({}) == {}


@pytest.mark.unit
def test_track_first_last_volumes_returns_float_maps(tmp_path):
    """The public accessor returns {track_id: float} first/last volume maps (lineage QC)."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_division=True)))
    first_vol, last_vol = store.track_first_last_volumes()
    # Consistent with the conservation ratio (60 + 50) / 100 = 1.1.
    assert first_vol[600] == pytest.approx(60.0)
    assert first_vol[700] == pytest.approx(50.0)
    assert last_vol[500] == pytest.approx(100.0)
    assert all(isinstance(v, float) for v in first_vol.values())
    assert all(isinstance(v, float) for v in last_vol.values())


def _colliding_track_ids_project(root: Path) -> Path:
    """Two scenes whose trackers both numbered a track 1, with different volumes.

    S0: parent 1 (80 then 100 um3) divides into 2 (60) and 3 (50) at t2. S1: its own
    track 1 (500 then 700) and track 9 (9).
    """
    feat = root / "features"
    feat.mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4 + ["S1"] * 3,
            "timepoint": [0, 1, 2, 2, 0, 1, 0],
            "object_id": [1, 1, 2, 3, 1, 1, 4],
            "gpu_volume_um3_C1": [80.0, 100.0, 60.0, 50.0, 500.0, 700.0, 9.0],
        }
    ).to_parquet(feat / "features.parquet")
    for scene, rows in (
        ("S0", [(0, 1, 1), (1, 1, 1), (2, 2, 2), (2, 3, 3)]),
        ("S1", [(0, 1, 1), (1, 1, 1), (0, 4, 9)]),
    ):
        trk = root / "tracked" / scene
        trk.mkdir(parents=True)
        pd.DataFrame(
            {
                "scene_id": [scene] * len(rows),
                "timepoint": [t for t, _, _ in rows],
                "object_id": [o for _, o, _ in rows],
                "track_id": [k for _, _, k in rows],
                "parent_id": [-1] * len(rows),
            }
        ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    return root


@pytest.mark.unit
def test_volume_helpers_over_every_scene_leave_out_a_track_id_two_scenes_share(tmp_path):
    """Follow-up 3: with no scene the helpers grouped on ``track_id`` alone.

    S0's track 1 and S1's track 1 were one group, so its first/last volumes and the
    division ratio of S0's parent 1 mixed the two scenes' objects. Like ``track_volumes``,
    an id naming tracks in two scenes has no single value and is left out.
    """
    store = TrackDataStore(discover_sources(_colliding_track_ids_project(tmp_path)), use_cache=False)
    graph = {2: [1], 3: [1]}

    first, last = store.track_first_last_volumes()
    assert first == {2: 60.0, 3: 50.0, 9: 9.0}
    assert last == {2: 60.0, 3: 50.0, 9: 9.0}
    assert store.division_volume_conservation(graph) == {}
    assert store.parent_predivision_volumes(graph) == {}

    # One scene still names one track per id.
    assert store.track_first_last_volumes("S1") == ({1: 500.0, 9: 9.0}, {1: 700.0, 9: 9.0})
    assert store.division_volume_conservation(graph, "S0") == {1: pytest.approx(1.1)}
    assert store.parent_predivision_volumes(graph, "S0") == {1: 100.0}


@pytest.mark.unit
def test_track_first_last_volumes_no_volume_column_returns_empty(tmp_path):
    """No volume column -> both maps empty (lineage QC)."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    assert store.track_first_last_volumes() == ({}, {})


# ----------------------------------------------------------- F59 parent pre-division volume


@pytest.mark.unit
def test_parent_predivision_volumes_returns_parent_last_frame_volume(tmp_path):
    """The dividing parent's pre-division volume is its LAST-timepoint volume (F59)."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_division=True)))
    # Lineage graph child -> [parents]: 600 and 700 both have parent 500.
    graph = {600: [500], 700: [500]}
    predivision = store.parent_predivision_volumes(graph)
    # Parent 500: t0=80, t1=100 -> LAST timepoint volume = 100.
    assert predivision[500] == pytest.approx(100.0)


@pytest.mark.unit
def test_parent_predivision_volumes_omits_non_dividing(tmp_path):
    """Tracks that do not divide (<2 daughters) are omitted from the map (F59)."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_division=True)))
    # 500 divides (2 daughters); 200 has a single daughter -> not a division.
    graph = {600: [500], 700: [500], 100: [200]}
    predivision = store.parent_predivision_volumes(graph)
    assert set(predivision) == {500}
    # Single-daughter "parent" 200 and the daughters themselves are not parents.
    assert 200 not in predivision
    assert 600 not in predivision
    assert 700 not in predivision


@pytest.mark.unit
def test_parent_predivision_volumes_no_volume_column_returns_empty(tmp_path):
    """No volume column -> empty map even with a division graph (F59)."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    assert store.parent_predivision_volumes({600: [500], 700: [500]}) == {}


@pytest.mark.unit
def test_parent_predivision_volumes_empty_graph_returns_empty(tmp_path):
    """An empty lineage graph yields no pre-division volumes (F59)."""
    store = TrackDataStore(discover_sources(_make_project(tmp_path, with_division=True)))
    assert store.parent_predivision_volumes({}) == {}


# --------------------------------------------------------------------------- #
# get_instance_diagnostics_frame (lineage-QC instance diagnostics feed, §5.7)  #
# --------------------------------------------------------------------------- #
def _make_instance_diag_project(root: Path) -> Path:
    """Project with centroid + µm³ volume + predictions + tracking stats columns.

    Two tracks across two timepoints: track 100 (object 1) near the origin,
    track 200 (object 2) far away, each with a gpu_volume_um3 column, predicted
    classes, and a tracking_statistics.csv carrying trk_displacement — every
    column :meth:`TrackDataStore.get_instance_diagnostics_frame` aliases.
    """
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "gpu_centroid_x_um_C1": [0.0, 2.0, 100.0, 102.0],
            "gpu_centroid_y_um_C1": [0.0, 0.0, 100.0, 100.0],
            "gpu_centroid_z_um_C1": [0.0, 0.0, 50.0, 50.0],
            "gpu_volume_um3_C1_nuclei_Crop": [10.0, 11.0, 20.0, 21.0],
        }
    ).to_parquet(feat / "features.parquet")

    trk = root / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "track_id": [100, 100, 200, 200],
            "parent_id": [-1, -1, -1, -1],
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)

    stats_dir = trk  # beside the LUT: the store joins statistics only from the LUT's own run
    pd.DataFrame(
        {
            "position": ["S0_C1"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "track_id": [100, 100, 200, 200],
            "displacement": [0.0, 2.0, 0.0, 2.0],
            "lifetime": [1, 2, 1, 2],
        }
    ).to_csv(stats_dir / "tracking_statistics.csv", index=False)

    cls = root / "classifier_predictions" / "m1"
    cls.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "predicted_class": ["G1", "S", "G1", "M"],
            "confidence": [0.9, 0.8, 0.7, 0.95],
        }
    ).to_csv(cls / "predictions.csv", index=False)
    return root


@pytest.mark.unit
def test_get_instance_diagnostics_frame_columns_and_aliases(tmp_path):
    """Frame exposes the exact aliased columns build_instance_diagnostics consumes."""
    store = TrackDataStore(discover_sources(_make_instance_diag_project(tmp_path)))
    df = store.get_instance_diagnostics_frame()
    expected = {
        "track_id",
        "parent_id",
        "timepoint",
        "object_id",
        "predicted_class",
        "confidence",
        "centroid_x",
        "centroid_y",
        "centroid_z",
        "volume_um3",
        "trk_displacement",
    }
    assert expected.issubset(set(df.columns))
    assert len(df) == 4
    row = df[(df.track_id == 100) & (df.timepoint == 1)].iloc[0]
    assert row["centroid_x"] == pytest.approx(2.0)
    assert row["volume_um3"] == pytest.approx(11.0)
    assert row["predicted_class"] == "S"
    assert row["trk_displacement"] == pytest.approx(2.0)


@pytest.mark.unit
def test_get_instance_diagnostics_frame_ordered_by_track_then_timepoint(tmp_path):
    """Rows are ordered by track_id then timepoint (the diagnostics builder relies on it)."""
    store = TrackDataStore(discover_sources(_make_instance_diag_project(tmp_path)))
    df = store.get_instance_diagnostics_frame()
    ordered = list(zip(df["track_id"].tolist(), df["timepoint"].tolist(), strict=True))
    assert ordered == sorted(ordered)
    assert ordered == [(100, 0), (100, 1), (200, 0), (200, 1)]


@pytest.mark.unit
def test_get_instance_diagnostics_frame_scene_filter(tmp_path):
    """The scene argument scopes rows to a single normalized scene."""
    store = TrackDataStore(discover_sources(_make_instance_diag_project(tmp_path)))
    assert len(store.get_instance_diagnostics_frame(scene="S0")) == 4
    assert len(store.get_instance_diagnostics_frame(scene="S99")) == 0


@pytest.mark.unit
def test_get_instance_diagnostics_frame_nulls_missing_columns(tmp_path):
    """Absent centroid/volume/predictions/trk columns are NULL-aliased, not dropped."""
    # _make_project (no centroids, no µm³ volume, no tracking stats) base fixture.
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    df = store.get_instance_diagnostics_frame()
    for col in ("centroid_x", "centroid_y", "centroid_z", "volume_um3", "trk_displacement"):
        assert col in df.columns
        assert df[col].isna().all()
    # Identity + class columns are still present and populated.
    assert sorted(df["track_id"].unique()) == [100, 200]


@pytest.mark.unit
def test_a_2d_area_column_is_not_reported_as_a_volume(tmp_path):
    """A single-plane project reports gpu_area_um2; volume-only outputs stay empty for it."""
    root = _make_project(tmp_path, with_division=True)
    path = next(root.rglob("features*.parquet"))
    pd.read_parquet(path).rename(columns={"gpu_volume_um3_C1_nuclei_Crop": "gpu_area_um2_C1_nuclei_Crop"}).to_parquet(
        path
    )
    store = TrackDataStore(discover_sources(root))
    assert store.volume_column() is None
    assert store.track_volumes() == {}


# ---------------------------------------------------------------------------
# Persistent merged-table cache (bfs2.analytics.store_cache) and query memo keys
# ---------------------------------------------------------------------------


def _aged_project(root: Path, **kwargs) -> Path:
    """``_make_project`` with every input at least an hour old.

    Inputs written within the last two seconds are never cached (their mtime cannot
    tell two versions apart), which is why every other test in this file builds
    without a cache. Mtimes already older (the second-classifier fixture's) are kept,
    so the newest-run order does not change.
    """
    import os
    import time

    _make_project(root, **kwargs)
    hour_ago = time.time() - 3600
    for p in root.rglob("*"):
        if p.is_file():
            when = min(p.stat().st_mtime, hour_ago)
            os.utime(p, (when, when))
    return root


def _sorted_merged(store) -> pd.DataFrame:
    df = store._con.execute("SELECT * FROM merged").fetch_df()
    return df.sort_values(list(df.columns)).reset_index(drop=True)


def _merged_kind(store) -> str:
    row = store._con.execute("SELECT table_type FROM information_schema.tables WHERE table_name = 'merged'").fetchone()
    return row[0]


def _first_and_cached(root: Path, **kwargs):
    """Open once (cache miss, background write joined), then again (cache hit)."""
    first = TrackDataStore(discover_sources(root, **kwargs))
    assert first._cache_writer is not None, "an aged project should be written to the cache"
    first._cache_writer.join()
    second = TrackDataStore(discover_sources(root, **kwargs))
    return first, second


@pytest.mark.unit
def test_store_cache_second_open_is_a_view_with_identical_content(tmp_path):
    root = _aged_project(tmp_path, with_tracking_stats=True, with_division=True, second_classifier=True)
    selection = {
        "predictions_name": "classifier_predictions/random_forest_classifier_20260202",
        "extra_predictions_names": ["classifier_predictions/random_forest_classifier_20260101"],
    }
    first, cached = _first_and_cached(root, **selection)
    uncached = TrackDataStore(discover_sources(root, **selection), use_cache=False)
    assert _merged_kind(first) == "BASE TABLE"
    assert _merged_kind(cached) == "VIEW"
    assert _merged_kind(uncached) == "BASE TABLE"

    # Same rows, columns and dtypes as the table that wrote it AND as a fresh build.
    pd.testing.assert_frame_equal(_sorted_merged(cached), _sorted_merged(first), check_exact=True)
    pd.testing.assert_frame_equal(_sorted_merged(cached), _sorted_merged(uncached), check_exact=True)
    assert any(c.startswith(PER_RUN_CLASS_PREFIX) for c in cached.all_columns())
    assert any(c.startswith(TRACKING_STAT_PREFIX) for c in cached.all_columns())

    graph = {600: [500], 700: [500]}
    for name, query in {
        "all_columns": lambda s: s.all_columns(),
        "numeric_feature_columns": lambda s: s.numeric_feature_columns(),
        "categorical_columns": lambda s: s.categorical_columns(),
        "scenes": lambda s: s.scenes(),
        "track_ids": lambda s: s.track_ids("S0"),
        "summary_stats": lambda s: s.summary_stats("volume", spec=FilterSpec(scene="S0")),
        "track_volumes": lambda s: s.track_volumes("S0"),
        "conservation": lambda s: s.division_volume_conservation(graph),
        "timeseries": lambda s: s.get_track_timeseries([100, 200], ["volume", "predicted_class"]).to_dict("list"),
        "class_proportions": lambda s: s.get_class_proportions().to_dict("list"),
    }.items():
        assert query(cached) == query(uncached), name
    for store in (first, cached, uncached):
        store.close()


@pytest.mark.unit
def test_store_cache_rebuilds_and_replaces_the_entry_when_an_input_changes(tmp_path):
    import os

    root = _aged_project(tmp_path)
    first, cached = _first_and_cached(root)
    old_file = next((root / ".data_viewer" / "cache").glob("*.parquet"))
    first.close()
    cached.close()

    # Same size, new content and a new (still old enough) mtime.
    pred = root / "classifier_predictions" / "m1" / "predictions.csv"
    pred.write_text(pred.read_text(encoding="utf-8").replace("G1", "G2"), encoding="utf-8")
    st = pred.stat()
    os.utime(pred, (st.st_mtime - 3000, st.st_mtime - 3000))

    rebuilt = TrackDataStore(discover_sources(root))
    assert _merged_kind(rebuilt) == "BASE TABLE", "a changed input must miss the cache"
    assert "G1" not in rebuilt.category_values("predicted_class")
    rebuilt._cache_writer.join()
    files = list((root / ".data_viewer" / "cache").glob("*.parquet"))
    assert len(files) == 1 and files[0] != old_file, "the stale entry is replaced, not kept"
    hit = TrackDataStore(discover_sources(root))
    assert _merged_kind(hit) == "VIEW"
    assert "G1" not in hit.category_values("predicted_class")
    rebuilt.close()
    hit.close()


@pytest.mark.unit
def test_store_cache_is_not_written_for_freshly_written_inputs(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    assert store._cache_writer is None
    assert not (tmp_path / ".data_viewer").exists()
    store.close()


@pytest.mark.unit
def test_store_cache_use_cache_false_never_touches_disk(tmp_path):
    root = _aged_project(tmp_path)
    store = TrackDataStore(discover_sources(root), use_cache=False)
    assert store._cache_writer is None
    assert _merged_kind(store) == "BASE TABLE"
    assert not (root / ".data_viewer").exists()
    store.close()


@pytest.mark.unit
def test_store_cache_unreadable_entry_falls_back_to_a_build(tmp_path):
    root = _aged_project(tmp_path)
    first, cached = _first_and_cached(root)
    expected = _sorted_merged(first)
    first.close()
    cached.close()
    next((root / ".data_viewer" / "cache").glob("*.parquet")).write_bytes(b"truncated")

    store = TrackDataStore(discover_sources(root))
    assert _merged_kind(store) == "BASE TABLE"
    pd.testing.assert_frame_equal(_sorted_merged(store), expected, check_exact=True)
    store._cache_writer.join()  # and the broken entry is rewritten
    again = TrackDataStore(discover_sources(root))
    assert _merged_kind(again) == "VIEW"
    store.close()
    again.close()


@pytest.mark.unit
def test_store_close_during_a_cache_write_defers_closing_the_connection(tmp_path, monkeypatch):
    import threading

    import duckdb

    from bfs2.analytics import store_cache

    gate = threading.Event()
    real_write = store_cache.write_cache

    def slow_write(con, entry, **kwargs):
        gate.wait(10)
        return real_write(con, entry, **kwargs)

    monkeypatch.setattr(store_cache, "write_cache", slow_write)
    store = TrackDataStore(discover_sources(_aged_project(tmp_path)))
    assert store._cache_writer.is_alive()
    store.close()
    # The write still owns the connection: closing now would kill it mid-file.
    assert store._con.execute("SELECT COUNT(*) FROM merged").fetchone() == (4,)
    gate.set()
    store._cache_writer.join()
    assert next((tmp_path / ".data_viewer" / "cache").glob("*.parquet")).is_file()
    with pytest.raises(duckdb.ConnectionException):
        store._con.execute("SELECT 1")


@pytest.mark.unit
def test_store_close_releases_its_cache_file(tmp_path):
    from bfs2.analytics import store_cache

    first, cached = _first_and_cached(_aged_project(tmp_path))
    path = next((tmp_path / ".data_viewer" / "cache").glob("*.parquet"))
    assert store_cache._is_live(path)
    cached.close()
    assert not store_cache._is_live(path)
    cached.close()  # closing twice is harmless
    first.close()


class _CountingCon:
    """Forwards to a DuckDB connection, counting ``execute`` calls (memo hits run none)."""

    def __init__(self, con):
        self._inner = con
        self.calls = 0

    def execute(self, *args, **kwargs):
        self.calls += 1
        return self._inner.execute(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _counting_store(root: Path) -> tuple[TrackDataStore, _CountingCon]:
    store = TrackDataStore(discover_sources(root), use_cache=False)
    counter = _CountingCon(store._con)
    store._con = counter
    return store, counter


@pytest.mark.unit
def test_query_memo_shares_one_result_across_equivalent_spellings(tmp_path):
    store, con = _counting_store(_make_project(tmp_path))
    # The column list is memoized on its first use (a one-off DESCRIBE); warm it so the
    # counts below measure only the memo sharing between spellings.
    store.all_columns()

    def runs(call):
        before = con.calls
        call()
        return con.calls - before

    # Filter spelled differently: Position_S0 vs S0, track order, duplicates.
    assert runs(lambda: store.summary_stats("volume", spec=FilterSpec(scene="Position_S0", track_ids=(200, 100)))) == 1
    assert runs(lambda: store.summary_stats("volume", FilterSpec(scene="S0", track_ids=(100, 200, 100)))) == 0
    # spec=None is the empty spec; positional == keyword.
    assert runs(lambda: store.summary_stats("volume")) == 1
    assert runs(lambda: store.summary_stats(y="volume", spec=FilterSpec())) == 0
    # A scene kwarg folds into the spec the method merges it into.
    assert runs(lambda: store.get_feature_distribution("volume", scene="S0")) == 1
    assert runs(lambda: store.get_feature_distribution("volume", spec=FilterSpec(scene="Position_S0"))) == 0
    assert runs(lambda: store.get_feature_distribution("volume", "S0", None, None)) == 0
    assert runs(lambda: store.track_ids("Position_S0")) == 1
    assert runs(lambda: store.track_ids(scene="S0")) == 0
    # The table page is memoized (and copy-returned) too.
    assert runs(lambda: store.get_table_page(["track_id", "volume"], spec=FilterSpec(classes=("S", "G1")))) == 1
    page = store.get_table_page(["track_id", "volume"], spec=FilterSpec(classes=("G1", "S", "G1")))
    page.loc[:, "volume"] = -1.0
    again = store.get_table_page(["track_id", "volume"], spec=FilterSpec(classes=("G1", "S")))
    assert (again["volume"] != -1.0).all()
    store.close()


@pytest.mark.unit
def test_query_memo_keeps_calls_with_different_results_apart(tmp_path):
    store, _ = _counting_store(_make_project(tmp_path))
    only_100 = FilterSpec(track_ids=(100,))
    # track_ids=[] overrides the spec's track filter (all rows); None keeps it.
    assert len(store.get_feature_distribution("volume", track_ids=[], spec=only_100)) == 4
    assert len(store.get_feature_distribution("volume", spec=only_100)) == 2
    # get_track_timeseries returns nothing for an empty id list, whatever the spec.
    assert store.get_track_timeseries([], ["volume"], spec=only_100).empty
    assert len(store.get_track_timeseries([100], ["volume"])) == 2
    assert store.track_ids("S0") == [100, 200]
    assert store.track_ids("S1") == []
    assert store.summary_stats("volume", spec=FilterSpec(scene="S0"))["n_objects"] == 4
    assert store.summary_stats("volume", spec=FilterSpec(scene="S1"))["n_objects"] == 0
    store.close()


@pytest.mark.unit
def test_normalize_spec_canonicalizes_only_order_and_spelling():
    from bfs2.analytics.track_data import _normalize_spec

    a = FilterSpec(
        scene="Position_S3",
        track_ids=(5, 2, 5),
        classes=("b", "a"),
        numeric_ranges=(("y", 2.0, 3.0), ("x", 0, 1)),
        timepoint_range=(0, 10),
    )
    b = FilterSpec(
        scene="S3",
        track_ids=(2, 5),
        classes=("a", "b", "a"),
        numeric_ranges=(("x", 0.0, 1.0), ("y", 2, 3), ("x", 0, 1)),
        timepoint_range=(0.0, 10.0),
    )
    assert _normalize_spec(a) == _normalize_spec(b)
    assert _normalize_spec(None) == _normalize_spec(FilterSpec(scene="")) == FilterSpec()
    assert _normalize_spec(FilterSpec(confidence_range=(0.5, 1.0))) != _normalize_spec(
        FilterSpec(confidence_range=(0.6, 1.0))
    )
    # A list range (as the UI sends it) normalizes to the same key as the tuple.
    assert _normalize_spec(FilterSpec(confidence_range=[0.5, 1.0])) == _normalize_spec(  # type: ignore[arg-type]
        FilterSpec(confidence_range=(0.5, 1.0))
    )
    assert _normalize_spec(FilterSpec(scene="S1")) != _normalize_spec(FilterSpec(scene="S10"))
    with pytest.raises(ValueError):
        _normalize_spec(FilterSpec(numeric_ranges=(("x", "low", 1.0),)))


@pytest.mark.unit
def test_query_memo_runs_a_malformed_call_uncached(tmp_path):
    store, con = _counting_store(_make_project(tmp_path))
    # A list where the spec expects a tuple: unhashable, so the query runs every time
    # (and still answers correctly) instead of raising from the memo.
    spec = FilterSpec(numeric_ranges=(["volume", 10.5, 100.0],))  # type: ignore[arg-type]
    store.all_columns()  # the column list is memoized on its first use (a one-off DESCRIBE)
    before = con.calls
    first = store.summary_stats("volume", spec=spec)
    second = store.summary_stats("volume", spec=spec)
    assert con.calls - before == 2
    assert first == second and first["n_objects"] == 3
    store.close()


@pytest.mark.unit
def test_memoize_query_rejects_a_fold_the_method_cannot_take():
    from bfs2.analytics.track_data import _memoize_query

    def no_spec(self, scene=None):
        return scene

    with pytest.raises(TypeError, match="fold"):
        _memoize_query(fold=("scene",))(no_spec)


@pytest.mark.unit
def test_merge_code_fingerprint_is_stable():
    from bfs2.analytics.track_data import _merge_code_fingerprint

    fp = _merge_code_fingerprint()
    assert fp == _merge_code_fingerprint()
    assert len(fp) == 16 and int(fp, 16) >= 0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("owner", "name", "value"),
    [
        ("module", "_SCENE_TOKEN_SQL", "^.*(S[0-9]+)"),
        ("module", "_SCENE_ANY_SQL", "(S[0-9]+)"),
        ("store", "_timepoint_key", lambda self, columns, alias: ("CAST(NULL AS BIGINT)", "")),
    ],
)
def test_merge_code_fingerprint_covers_the_scene_regexes_and_the_timepoint_key(monkeypatch, owner, name, value):
    """The persisted merged-table cache is keyed on this fingerprint, so every piece of the
    merge SQL must move it: ``_norm_scene_sql`` interpolates the scene regexes by name and
    ``_build_view`` keys the predictions joins through ``_timepoint_key``. A change to either
    alone left the fingerprint unchanged, so a viewer would reopen a cache the old code built."""
    from bfs2.analytics import track_data

    before = track_data._merge_code_fingerprint.__wrapped__()
    monkeypatch.setattr(track_data if owner == "module" else track_data.TrackDataStore, name, value)
    assert track_data._merge_code_fingerprint.__wrapped__() != before
