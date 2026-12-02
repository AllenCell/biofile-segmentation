"""The store's joins on a features table or a prediction source without a ``timepoint`` column.

A single-timepoint plate (Cell Painting) often has no ``timepoint`` column. Its predictions
join on ``(scene, object_id)`` alone; with a timepoint on both sides the key stays
``(scene, object_id, timepoint)``. Before this, a features table without the column made
every store with predictions (and so ``ViewCache.get``) raise
``Table "f" does not have a column named "timepoint"``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.explore.views import ViewCache
from bfs2.analytics.track_data import FilterSpec, TrackDataStore, discover_sources

pytestmark = pytest.mark.unit

pytest.importorskip("duckdb")

SCENES = ["S0", "S0", "S1", "S1"]
OBJECTS = [1, 2, 1, 2]
CLASSES = ["a", "b", "c", "d"]


def _project(
    root: Path,
    *,
    features_timepoint: bool,
    predictions_timepoint: bool,
    extra_run: bool = False,
    tracked: bool = False,
) -> Path:
    (root / "features").mkdir(parents=True)
    features = {"scene_id": SCENES, "object_id": OBJECTS, "gpu_area_um2": [10.0, 20.0, 30.0, 40.0]}
    if features_timepoint:
        features["timepoint"] = [0] * 4
    pd.DataFrame(features).to_parquet(root / "features" / "features.parquet")
    runs = [("rf_old", CLASSES[::-1]), ("rf_new", CLASSES)] if extra_run else [("rf_new", CLASSES)]
    for name, classes in runs:
        run = root / "classifier_predictions" / name
        run.mkdir(parents=True)
        preds = {"scene_id": SCENES, "object_id": OBJECTS, "predicted_class": classes, "confidence": [0.9] * 4}
        if predictions_timepoint:
            preds["timepoint"] = [0] * 4
        pd.DataFrame(preds).to_csv(run / "predictions.csv", index=False)
    if tracked:
        lut = root / "tracked" / "S0"
        lut.mkdir(parents=True)
        pd.DataFrame(
            {"scene_id": ["S0"] * 4, "timepoint": [0, 1, 0, 1], "object_id": [1, 1, 2, 2], "track_id": [7, 7, 8, 8]}
        ).assign(parent_id=-1).to_csv(lut / "object_id_to_track_id.csv", index=False)
    return root


def _classes(store: TrackDataStore, column: str = "predicted_class") -> list[tuple]:
    return store._con.execute(f'SELECT scene_key, object_id, "{column}" FROM merged ORDER BY 1, 2').fetchall()


EXPECTED = [("S0", 1, "a"), ("S0", 2, "b"), ("S1", 1, "c"), ("S1", 2, "d")]


@pytest.mark.parametrize(
    ("features_timepoint", "predictions_timepoint"),
    [(False, True), (False, False), (True, False), (True, True)],
    ids=["features-without", "neither", "predictions-without", "both"],
)
def test_predictions_join_on_the_keys_both_tables_have(tmp_path, features_timepoint, predictions_timepoint):
    root = _project(tmp_path, features_timepoint=features_timepoint, predictions_timepoint=predictions_timepoint)
    store = TrackDataStore(discover_sources(root), use_cache=False)
    try:
        assert _classes(store) == EXPECTED
    finally:
        store.close()
    # The assistant's data tools open the same store through the view cache.
    views = ViewCache(cache_root=tmp_path / "cache")
    try:
        assert not views.get(root).closed
    finally:
        views.close()


def test_both_timepoints_label_each_frame_of_an_object_on_its_own(tmp_path):
    """With a timepoint on both sides, one (scene, object_id) at two frames gets each frame's label, once."""
    (tmp_path / "features").mkdir()
    keys = {"scene_id": ["S0", "S0"], "object_id": [1, 1], "timepoint": [0, 1]}
    pd.DataFrame({**keys, "gpu_area_um2": [10.0, 20.0]}).to_parquet(tmp_path / "features" / "features.parquet")
    for name, classes in (("rf_new", ["early", "late"]), ("rf_old", ["late", "early"])):
        run = tmp_path / "classifier_predictions" / name
        run.mkdir(parents=True)
        preds = pd.DataFrame({**keys, "predicted_class": classes, "confidence": [0.9, 0.9]})
        preds.to_csv(run / "predictions.csv", index=False)
    sources = discover_sources(
        tmp_path,
        predictions_name="classifier_predictions/rf_new",
        extra_predictions_names=["classifier_predictions/rf_old"],
    )
    store = TrackDataStore(sources, use_cache=False)
    try:
        extra = next(c for c in store.all_columns() if c.startswith("class__"))
        rows = store._con.execute(f'SELECT timepoint, predicted_class, "{extra}" FROM merged ORDER BY 1').fetchall()
        assert rows == [(0, "early", "late"), (1, "late", "early")]
    finally:
        store.close()


def test_a_comparison_run_joins_without_a_timepoint(tmp_path):
    root = _project(tmp_path, features_timepoint=False, predictions_timepoint=True, extra_run=True)
    sources = discover_sources(
        root,
        predictions_name="classifier_predictions/rf_new",
        extra_predictions_names=["classifier_predictions/rf_old"],
    )
    store = TrackDataStore(sources, use_cache=False)
    try:
        extra = next(c for c in store.all_columns() if c.startswith("class__"))
        assert _classes(store) == EXPECTED
        assert [row[2] for row in _classes(store, extra)] == CLASSES[::-1]
    finally:
        store.close()


def test_predictions_without_a_timepoint_keep_one_row_per_object(tmp_path):
    """With no timepoint to match, a source listing an object twice still labels it once."""
    root = _project(tmp_path, features_timepoint=False, predictions_timepoint=True)
    csv = root / "classifier_predictions" / "rf_new" / "predictions.csv"
    preds = pd.read_csv(csv)
    again = preds.assign(timepoint=1, predicted_class="z", confidence=0.1)
    pd.concat([preds, again]).to_csv(csv, index=False)
    store = TrackDataStore(discover_sources(root), use_cache=False)
    try:
        assert _classes(store) == EXPECTED
    finally:
        store.close()


def test_tracking_is_not_joined_without_a_features_timepoint(tmp_path, caplog):
    """A LUT row is per frame: joined on object id alone it would repeat each feature row per frame."""
    root = _project(tmp_path, features_timepoint=False, predictions_timepoint=True, tracked=True)
    with caplog.at_level(logging.WARNING, logger="bfs2.analytics.track_data"):
        store = TrackDataStore(discover_sources(root), use_cache=False)
    try:
        assert store._con.execute("SELECT COUNT(*), COUNT(track_id) FROM merged").fetchone() == (4, 0)
        assert _classes(store) == EXPECTED
    finally:
        store.close()
    assert "no timepoint column, so the tracking results (1 LUT" in caplog.text


def test_timepoint_key_matches_on_timepoint_only_when_both_sides_have_it(tmp_path):
    root = _project(tmp_path, features_timepoint=True, predictions_timepoint=True)
    store = TrackDataStore(discover_sources(root), use_cache=False)
    try:
        assert store._timepoint_key(["timepoint"], "p") == (
            "TRY_CAST(timepoint AS BIGINT)",
            "AND TRY_CAST(f.timepoint AS BIGINT) = p.__timepoint ",
        )
        assert store._timepoint_key(["object_id"], "p") == ("CAST(NULL AS BIGINT)", "")
        store._has_timepoint = False
        assert store._timepoint_key(["timepoint"], "pe0") == ("CAST(NULL AS BIGINT)", "")
    finally:
        store.close()


def _untimed_plate(root: Path) -> Path:
    """A features table with no ``timepoint`` column, with 3D centroids, and predictions."""
    _project(root, features_timepoint=False, predictions_timepoint=False)
    features = pd.read_parquet(root / "features" / "features.parquet")
    features["gpu_centroid_x_um_C1"] = [1.0, 2.0, 3.0, 4.0]
    features["gpu_centroid_y_um_C1"] = [5.0, 6.0, 7.0, 8.0]
    features["gpu_centroid_z_um_C1"] = 1.0
    features.to_parquet(root / "features" / "features.parquet")
    return root


def test_merged_has_a_null_timepoint_when_the_features_table_has_none(tmp_path):
    """Every store query may name ``timepoint``, like ``track_id`` and ``predicted_class``.

    Without the column, ``dataset_traits`` (the view-mode decision the Data Viewer makes
    at app build), the untracked object rows and 3D centroids, the outlier export and the
    minimum-track-length filter all raised ``Referenced column "timepoint" not found``.
    """
    store = TrackDataStore(discover_sources(_untimed_plate(tmp_path)), use_cache=False)
    try:
        assert store._con.execute("SELECT COUNT(*), COUNT(timepoint) FROM merged").fetchone() == (4, 0)
        assert _classes(store) == EXPECTED
        assert store.dataset_traits().max_timepoints == 0
        assert len(store.get_object_rows(["gpu_area_um2", "timepoint"])) == 4
        assert store.get_object_centroids_3d(scene="S1")["centroid_x"].tolist() == [3.0, 4.0]
        assert len(store.get_track_centroids_3d(trajectory=True)) == 4
        assert store.summary_stats("gpu_area_um2")["n_objects"] == 4
        # Area median 25: only the 40 um2 object is above 1.5x.
        assert store.export_outlier_rows("__volume__", 1.5)["value"].tolist() == [40.0]
        assert len(store.get_table_page(["object_id"], spec=FilterSpec(min_track_length=2))) == 4
    finally:
        store.close()


def test_the_data_viewer_opens_a_features_table_without_a_timepoint(tmp_path):
    """Regression: building the viewer raised in ``dataset_traits`` on such a project."""
    for module in ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout"):
        pytest.importorskip(module)
    from bfs2.analytics.track_plots import ChartSpec
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.chart_spec import query_for_spec
    from bfs2.ui.dashboard.context import DashboardConfig

    root = _untimed_plate(tmp_path)
    store = TrackDataStore(discover_sources(root), use_cache=False)
    try:
        build_dash_app(store, DashboardConfig(project_root=str(root), session_id="s"))
        frame = query_for_spec(store, ChartSpec(chart_type="scatter", x="object_id", y="gpu_area_um2"), None, None)
        assert sorted(frame["gpu_area_um2"]) == [10.0, 20.0, 30.0, 40.0]
    finally:
        store.close()
