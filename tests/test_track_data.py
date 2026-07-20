"""Unit tests for the Data Viewer DuckDB merge layer (bfs2.analytics.track_data)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.track_data import (
    DataSources,
    TrackDataStore,
    discover_sources,
    norm_scene_value,
    scene_to_napari_position,
)


def _make_project(
    root: Path,
    *,
    features_parquet: bool = True,
    lut_scene: str = "Position_S0",
    with_predictions: bool = True,
) -> Path:
    """Build a tiny project with features + tracking LUT + predictions."""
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
    if features_parquet:
        features.to_parquet(feat / "features.parquet")
    else:
        features.to_csv(feat / "features.csv", index=False)

    trk = root / "tracked" / lut_scene
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": [lut_scene] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "track_id": [100, 100, 200, 200],
            "parent_id": [-1, -1, -1, -1],
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)

    if with_predictions:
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
def test_norm_scene_value_extracts_token():
    assert norm_scene_value("Position_S0") == "S0"
    assert norm_scene_value("S12") == "S12"
    assert norm_scene_value("weird_name") == "weird_name"
    assert norm_scene_value(None) == ""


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
def test_column_classification(tmp_path):
    store = TrackDataStore(discover_sources(_make_project(tmp_path)))
    assert "volume" in store.numeric_feature_columns()
    assert "object_id" not in store.numeric_feature_columns()
    assert "predicted_class" in store.categorical_columns()
    assert "volume" in store.all_columns()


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
