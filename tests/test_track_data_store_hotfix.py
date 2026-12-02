"""Regression tests for the Data Viewer store hotfix (roadmap P0-01, store half).

Covers: one tracking run per scene (no LUT fan-out), ``has_predictions``, the
distribution frame's grouping columns, object-level 3D centroids for untracked
data, natural scene order, the trailing scene token, and uncapped scene /
``Metadata_*`` grouping columns.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.track_data import (
    FilterSpec,
    TrackDataStore,
    TrackingRun,
    _natural_key,
    _norm_scene_sql,
    discover_sources,
    list_tracking_runs,
    norm_scene_value,
)

_STEM = "20260220_H2B lumenoid_concatenated_4 stacks_5min_tp100-399"

# --------------------------------------------------------------------- fixtures


def _write_features(root: Path, frame: pd.DataFrame) -> None:
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(feat / "features.parquet")


def _write_run(folder: Path, scene_id: str, track_ids: list[int], mtime: int, *, stats: bool = True) -> None:
    """One tracking output folder: a LUT (and a tracking_statistics.csv) for 2 objects x 2 timepoints."""
    folder.mkdir(parents=True, exist_ok=True)
    lut = folder / "object_id_to_track_id.csv"
    pd.DataFrame(
        {
            "scene_id": [scene_id] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "track_id": [track_ids[0], track_ids[0], track_ids[1], track_ids[1]],
            "parent_id": [None] * 4,
        }
    ).to_csv(lut, index=False)
    written = [lut]
    if stats:
        trk = folder / "tracking_statistics.csv"
        pd.DataFrame(
            {
                "position": [f"{scene_id}_C1"] * 4,
                "timepoint": [0, 1, 0, 1],
                "object_id": [1, 1, 2, 2],
                "track_id": [track_ids[0], track_ids[0], track_ids[1], track_ids[1]],
                "displacement": [float(track_ids[0])] * 4,
            }
        ).to_csv(trk, index=False)
        written.append(trk)
    for p in written:
        os.utime(p, (mtime, mtime))


def _multi_run_project(root: Path) -> Path:
    """Scene S0 tracked three times (like the lattice copy), scene S1 once.

    Runs for S0 (newest first): ``<stem>_S0`` (tracks 1/2, the newest),
    ``<stem>_S0_BASELINE_r25`` (tracks 11/12) and the nested sweep
    ``sweep/<stem>_S0`` (tracks 21/22, the oldest).
    """
    _write_features(
        root,
        pd.DataFrame(
            {
                "scene_id": [f"{_STEM}_S0"] * 4 + [f"{_STEM}_S1"] * 4,
                "timepoint": [0, 1, 0, 1] * 2,
                "object_id": [1, 1, 2, 2] * 2,
                "volume": [10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0],
            }
        ),
    )
    chain = root / "tracked" / "Raw_3d_flows_tracked"
    _write_run(chain / f"{_STEM}_S0", f"{_STEM}_S0", [1, 2], mtime=3_000_000)
    _write_run(chain / f"{_STEM}_S0_BASELINE_r25", f"{_STEM}_S0", [11, 12], mtime=2_000_000)
    _write_run(chain / "sweep" / f"{_STEM}_S0", f"{_STEM}_S0", [21, 22], mtime=1_000_000)
    _write_run(chain / f"{_STEM}_S1", f"{_STEM}_S1", [31, 32], mtime=1_500_000)
    return root


def _untracked_plate(root: Path, n_scenes: int = 2, *, predictions: bool = True) -> Path:
    """Single-timepoint plate: 3 objects per scene, 3D centroids, no tracked/ folder."""
    rows = []
    for s in range(n_scenes):
        for obj in (1, 2, 3):
            rows.append(
                {
                    "scene_id": f"3500008161_20251118_Nikon1_25.23_40.6_S{s}",
                    "timepoint": 1,
                    "object_id": obj,
                    "gpu_volume_um3_C1": 100.0 * obj,
                    "gpu_centroid_x_um_C1": float(obj),
                    "gpu_centroid_y_um_C1": float(obj + s),
                    "gpu_centroid_z_um_C1": 2.0,
                }
            )
    _write_features(root, pd.DataFrame(rows))
    if predictions:
        cls = root / "classifier_predictions" / "run1"
        cls.mkdir(parents=True)
        pred = pd.DataFrame(rows)[["scene_id", "timepoint", "object_id"]]
        pred["predicted_class"] = ["interphase", "mitotic", "interphase"] * n_scenes
        pred["confidence"] = 0.9
        pred.to_csv(cls / "predictions.csv", index=False)
    return root


# ------------------------------------------------------------------ scene tokens

_SCENE_CASES = [
    ("Lattice_AICS61_H2B_S3", "S3"),
    ("3500008161_20251118_Nikon1_25.23_40.6_S0", "S0"),
    (f"{_STEM}_S0", "S0"),
    (f"{_STEM}_S0_C1", "S0"),
    (f"{_STEM}_S0_BASELINE_r25", "S0"),
    ("Lattice_S3_AICS61_C1", "S3"),
    ("Position_S12", "S12"),
    ("S7", "S7"),
    ("S1_S2", "S2"),
    ("sample_S4.ome", "S4"),
    ("AICS61", "S61"),
    ("weird_name", "weird_name"),
]


@pytest.mark.unit
@pytest.mark.parametrize(("raw", "expected"), _SCENE_CASES)
def test_norm_scene_value_takes_the_trailing_scene_token(raw, expected):
    assert norm_scene_value(raw) == expected


@pytest.mark.unit
def test_norm_scene_value_none_is_empty():
    assert norm_scene_value(None) == ""


@pytest.mark.unit
def test_norm_scene_sql_matches_norm_scene_value():
    """The SQL normalizer must agree with the Python one, or joins and filters disagree."""
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    con.execute("CREATE TABLE t (s VARCHAR)")
    con.executemany("INSERT INTO t VALUES (?)", [[raw] for raw, _ in _SCENE_CASES])
    rows = con.execute(f"SELECT s, {_norm_scene_sql('s')} FROM t").fetchall()
    assert dict(rows) == {raw: norm_scene_value(raw) for raw, _ in _SCENE_CASES}


@pytest.mark.unit
def test_store_scene_key_uses_trailing_token(tmp_path):
    _write_features(
        tmp_path,
        pd.DataFrame({"scene_id": ["Lattice_AICS61_H2B_S3"] * 2, "timepoint": [0, 0], "object_id": [1, 2]}),
    )
    store = TrackDataStore(discover_sources(tmp_path))
    assert store.scenes() == ["S3"]
    assert store.summary_stats("object_id", FilterSpec(scene="Lattice_AICS61_H2B_S3"))["n_objects"] == 2


# --------------------------------------------------------------- natural order


@pytest.mark.unit
def test_natural_key_orders_numbers_by_value():
    assert sorted(["S10", "S2", "S1", "S0", "S11"], key=_natural_key) == ["S0", "S1", "S2", "S10", "S11"]
    assert sorted(["b2", "a10", "a9"], key=_natural_key) == ["a9", "a10", "b2"]


@pytest.mark.unit
def test_scenes_are_naturally_ordered(tmp_path):
    order = [11, 2, 10, 0, 1, 3, 9]
    _write_features(
        tmp_path,
        pd.DataFrame({"scene_id": [f"plate_S{i}" for i in order], "timepoint": 0, "object_id": 1}),
    )
    store = TrackDataStore(discover_sources(tmp_path))
    assert store.scenes() == ["S0", "S1", "S2", "S3", "S9", "S10", "S11"]


# ---------------------------------------------------------- grouping columns


@pytest.mark.unit
def test_scene_and_metadata_columns_are_categorical_above_the_cap(tmp_path):
    """A 60-scene plate can still colour/facet by scene and well; other columns keep the cap."""
    n = 60
    _write_features(
        tmp_path,
        pd.DataFrame(
            {
                "scene_id": [f"plate_S{i}" for i in range(n)],
                "timepoint": 0,
                "object_id": 1,
                "Metadata_Well": [f"A{i:02d}" for i in range(n)],
                "free_text": [f"note {i}" for i in range(n)],
                "phase": ["G1", "S"] * (n // 2),
            }
        ),
    )
    cats = TrackDataStore(discover_sources(tmp_path)).categorical_columns()
    assert {"scene_id", "scene_key", "Metadata_Well", "phase"} <= set(cats)
    assert "free_text" not in cats


@pytest.mark.unit
def test_categorical_columns_judges_every_text_column_in_one_statement(tmp_path):
    """One pass over merged, not a COUNT per column.

    A multi-project store's merged is a VIEW over its projects, so each statement
    re-reads all of them: 15 per-column counts were 4.4 s of the four laser
    projects' 11 s app build.
    """
    n = 60
    _write_features(
        tmp_path,
        pd.DataFrame(
            {
                "scene_id": [f"plate_S{i}" for i in range(n)],
                "timepoint": 0,
                "object_id": 1,
                "Metadata_Well": [f"A{i:02d}" for i in range(n)],
                "free_text": [f"note {i}" for i in range(n)],  # over the cap
                "phase": ["G1", "S"] * (n // 2),
                "batch": ["b1", "b2", "b3"] * (n // 3),
                "empty": pd.Series([None] * n, dtype="string"),  # all NULL: nothing to group by
            }
        ),
    )
    store = TrackDataStore(discover_sources(tmp_path))

    class _Counting:
        def __init__(self, con):
            self.con, self.sql = con, []

        def execute(self, sql, *args, **kwargs):
            self.sql.append(sql)
            return self.con.execute(sql, *args, **kwargs)

    counting = _Counting(store._con)
    store._con = counting
    try:
        cats = store.categorical_columns()
    finally:
        store._con = counting.con
    assert {"scene_id", "scene_key", "Metadata_Well", "phase", "batch"} <= set(cats)
    assert not {"free_text", "empty"} & set(cats)
    assert sum("COUNT(DISTINCT" in sql for sql in counting.sql) == 1


@pytest.mark.unit
def test_all_null_predicted_class_is_not_a_categorical(tmp_path):
    """No classifier: predicted_class exists as a NULL column but is not offered for grouping."""
    store = TrackDataStore(discover_sources(_untracked_plate(tmp_path, predictions=False)))
    assert "predicted_class" in store.all_columns()
    assert "predicted_class" not in store.categorical_columns()


# --------------------------------------------------------------- has_predictions


@pytest.mark.unit
def test_has_predictions_false_without_a_prediction_source(tmp_path):
    store = TrackDataStore(discover_sources(_untracked_plate(tmp_path, predictions=False)))
    assert store.sources.predictions_name is None
    assert store.has_predictions is False


@pytest.mark.unit
def test_has_predictions_true_with_a_prediction_source(tmp_path):
    store = TrackDataStore(discover_sources(_untracked_plate(tmp_path)))
    assert store.has_predictions is True
    assert "predicted_class" in store.categorical_columns()


@pytest.mark.unit
def test_has_predictions_false_when_the_source_labels_nothing(tmp_path):
    """A resolved run whose CSV has no predicted_class column leaves every class NULL."""
    root = _untracked_plate(tmp_path, predictions=False)
    cls = root / "classifier_predictions" / "run1"
    cls.mkdir(parents=True)
    pd.DataFrame({"scene_id": ["S0"], "timepoint": [1], "object_id": [1], "confidence": [0.9]}).to_csv(
        cls / "predictions.csv", index=False
    )
    store = TrackDataStore(discover_sources(root))
    assert store.sources.predictions_name == "classifier_predictions/run1"
    assert store.has_predictions is False


# ------------------------------------------------------- distribution columns


@pytest.mark.unit
def test_feature_distribution_carries_scene_key(tmp_path):
    store = TrackDataStore(discover_sources(_untracked_plate(tmp_path)))
    dist = store.get_feature_distribution("gpu_volume_um3_C1")
    assert {"gpu_volume_um3_C1", "predicted_class", "track_id", "scene_key"} <= set(dist.columns)
    assert set(dist["scene_key"]) == {"S0", "S1"}


@pytest.mark.unit
def test_feature_distribution_passes_extra_columns_through(tmp_path):
    store = TrackDataStore(discover_sources(_untracked_plate(tmp_path)))
    dist = store.get_feature_distribution(
        "gpu_volume_um3_C1", scene="S1", extra_cols=("scene_id", None, "gpu_volume_um3_C1", "no_such_column")
    )
    assert list(dist.columns) == ["gpu_volume_um3_C1", "predicted_class", "track_id", "scene_key", "scene_id"]
    assert len(dist) == 3
    assert set(dist["scene_id"]) == {"3500008161_20251118_Nikon1_25.23_40.6_S1"}


@pytest.mark.unit
def test_feature_distribution_refuses_an_injected_column_name(tmp_path):
    store = TrackDataStore(discover_sources(_untracked_plate(tmp_path)))
    injected = 'x"; DROP TABLE merged; --'
    # Not a merged column: a colour column is skipped like any stale one, a feature raises.
    dist = store.get_feature_distribution("gpu_volume_um3_C1", extra_cols=(injected,))
    assert injected not in dist.columns and len(dist) == 6
    with pytest.raises(ValueError, match="not in the merged table"):
        store.get_feature_distribution(injected)
    # Nothing ran: the table is still there.
    assert store._con.execute("SELECT COUNT(*) FROM merged").fetchone()[0] == 6


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["box", "violin", "histogram"])
def test_distribution_chart_coloured_by_scene_key_builds(tmp_path, chart_type):
    """Regression: box/violin/histogram coloured by scene_key raised (HTTP 500 in the viewer)."""
    pytest.importorskip("plotly")
    from bfs2.analytics.track_plots import ChartSpec, build_figure

    store = TrackDataStore(discover_sources(_untracked_plate(tmp_path)))
    dist = store.get_feature_distribution("gpu_volume_um3_C1")
    fig = build_figure(dist, ChartSpec(chart_type=chart_type, y="gpu_volume_um3_C1", color_by="scene_key"))
    assert {trace.name for trace in fig.data} == {"S0", "S1"}


# ------------------------------------------------------------ 3D centroids


@pytest.mark.unit
def test_object_centroids_3d_returns_untracked_objects(tmp_path):
    store = TrackDataStore(discover_sources(_untracked_plate(tmp_path)))
    df = store.get_object_centroids_3d(scene="S0")
    assert len(df) == 3
    assert "track_id" not in df.columns
    assert {"scene_key", "object_id", "timepoint", "centroid_x", "centroid_y", "centroid_z", "predicted_class"} <= set(
        df.columns
    )
    assert df["centroid_x"].tolist() == [1.0, 2.0, 3.0]


@pytest.mark.unit
def test_object_centroids_3d_respects_spec_timepoint_and_limit(tmp_path):
    store = TrackDataStore(discover_sources(_untracked_plate(tmp_path)))
    assert len(store.get_object_centroids_3d()) == 6
    assert set(store.get_object_centroids_3d(spec=FilterSpec(classes=("mitotic",)))["object_id"]) == {2}
    assert len(store.get_object_centroids_3d(at_timepoint=1)) == 6
    assert store.get_object_centroids_3d(at_timepoint=2).empty
    assert len(store.get_object_centroids_3d(limit=4)) == 4


@pytest.mark.unit
def test_object_centroids_3d_without_centroid_columns(tmp_path):
    _write_features(tmp_path, pd.DataFrame({"scene_id": ["S0"], "timepoint": [0], "object_id": [1]}))
    df = TrackDataStore(discover_sources(tmp_path)).get_object_centroids_3d()
    assert df.empty
    assert not [c for c in df.columns if c.startswith("centroid_")]


@pytest.mark.unit
def test_object_centroids_3d_omits_class_without_predictions(tmp_path):
    store = TrackDataStore(discover_sources(_untracked_plate(tmp_path, predictions=False)))
    assert "predicted_class" not in store.get_object_centroids_3d().columns


@pytest.mark.unit
@pytest.mark.parametrize(("trajectory", "at_timepoint"), [(True, None), (False, 1)])
def test_track_centroids_3d_falls_back_to_objects_on_untracked_scenes(tmp_path, trajectory, at_timepoint):
    """Regression: scatter3d on an untracked plate scene drew 0 markers."""
    store = TrackDataStore(discover_sources(_untracked_plate(tmp_path)))
    df = store.get_track_centroids_3d(scene="S1", trajectory=trajectory, at_timepoint=at_timepoint)
    assert len(df) == 3
    assert set(df["scene_key"]) == {"S1"}


@pytest.mark.unit
def test_scatter3d_figure_draws_one_marker_per_untracked_object(tmp_path):
    pytest.importorskip("plotly")
    from bfs2.analytics.track_plots import ChartSpec, build_figure

    store = TrackDataStore(discover_sources(_untracked_plate(tmp_path)))
    df = store.get_track_centroids_3d(scene="S0", trajectory=True)
    fig = build_figure(df, ChartSpec(chart_type="scatter3d", y="gpu_volume_um3_C1", color_by="predicted_class"))
    assert sum(len(t.x) for t in fig.data if t.x is not None and t.mode == "markers") == 3


@pytest.mark.unit
def test_track_mean_centroids_stay_track_only_on_untracked_scenes(tmp_path):
    """The per-track mean (and the zone / neighbour helpers built on it) need tracks."""
    store = TrackDataStore(discover_sources(_untracked_plate(tmp_path)))
    assert store.get_track_centroids_3d(scene="S0").empty
    assert store.tracks_in_zone((None, None, None, None, None, None), scene="S0") == []
    assert store.nearest_neighbor_tracks(1, scene="S0") == []


@pytest.mark.unit
def test_tracked_scene_keeps_track_trajectories(tmp_path):
    root = _multi_run_project(tmp_path)
    _write_features(
        root,
        pd.read_parquet(root / "features" / "features.parquet").assign(
            gpu_centroid_x_um=1.0, gpu_centroid_y_um=2.0, gpu_centroid_z_um=3.0
        ),
    )
    df = TrackDataStore(discover_sources(root)).get_track_centroids_3d(scene="S0", trajectory=True)
    assert set(df["track_id"]) == {1, 2}
    assert "scene_key" not in df.columns


# ------------------------------------------------------------- tracking runs


@pytest.mark.unit
def test_list_tracking_runs_groups_folders_by_scene_newest_first(tmp_path):
    root = _multi_run_project(tmp_path)
    organelle = root / "tracked" / "Raw_Crop_nellie_organelle_tracked" / f"{_STEM}_S0_C1"
    _write_run(organelle, f"{_STEM}_S0", [91, 92], mtime=9_000_000)
    runs = list_tracking_runs(root)
    assert [(r.scene_key, r.name) for r in runs] == [
        ("S0", f"Raw_3d_flows_tracked/{_STEM}_S0"),
        ("S0", f"Raw_3d_flows_tracked/{_STEM}_S0_BASELINE_r25"),
        ("S0", f"Raw_3d_flows_tracked/sweep/{_STEM}_S0"),
        ("S1", f"Raw_3d_flows_tracked/{_STEM}_S1"),
    ]
    first = runs[0]
    assert isinstance(first, TrackingRun)
    assert first.lut is not None and first.lut.endswith(f"{_STEM}_S0/object_id_to_track_id.csv")
    assert first.stats is not None and first.stats.endswith(f"{_STEM}_S0/tracking_statistics.csv")
    assert first.mtime == pytest.approx(3_000_000)


@pytest.mark.unit
def test_list_tracking_runs_without_tracked_folder(tmp_path):
    assert list_tracking_runs(tmp_path) == []


@pytest.mark.unit
def test_discover_sources_keeps_one_tracking_run_per_scene(tmp_path):
    src = discover_sources(_multi_run_project(tmp_path))
    assert [Path(p).parent.name for p in src.lut_globs] == [f"{_STEM}_S0", f"{_STEM}_S1"]
    assert [Path(p).parent.name for p in src.tracking_stats_globs] == [f"{_STEM}_S0", f"{_STEM}_S1"]
    assert "sweep" not in "".join(src.lut_globs)
    assert len(src.tracking_runs) == 4
    assert src.tracking_run is None
    assert src.active_tracking_runs == (f"Raw_3d_flows_tracked/{_STEM}_S0", f"Raw_3d_flows_tracked/{_STEM}_S1")


@pytest.mark.unit
def test_several_tracking_runs_do_not_fan_out_merged_rows(tmp_path):
    """Regression: unioning every run's LUT gave one merged row per (object, run)."""
    store = TrackDataStore(discover_sources(_multi_run_project(tmp_path)))
    n_rows, n_objects = store._con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT (scene_key, timepoint, object_id)) FROM merged"
    ).fetchone()
    assert n_rows == n_objects == 8
    assert store.track_ids("S0") == [1, 2]
    assert store.track_ids("S1") == [31, 32]
    trk = store.get_track_timeseries([1], ["trk_displacement"])
    assert trk["trk_displacement"].tolist() == [1.0, 1.0]


@pytest.mark.unit
def test_tracking_run_selection_by_folder(tmp_path):
    root = _multi_run_project(tmp_path)
    src = discover_sources(root, tracking_run=f"Raw_3d_flows_tracked/{_STEM}_S0_BASELINE_r25")
    store = TrackDataStore(src)
    assert store.track_ids("S0") == [11, 12]
    assert store.track_ids("S1") == [31, 32]
    assert src.active_tracking_runs[0] == f"Raw_3d_flows_tracked/{_STEM}_S0_BASELINE_r25"
    assert Path(src.tracking_stats_globs[0]).parent.name == f"{_STEM}_S0_BASELINE_r25"


@pytest.mark.unit
def test_tracking_run_selection_by_parent_folder(tmp_path):
    src = discover_sources(_multi_run_project(tmp_path), tracking_run="Raw_3d_flows_tracked/sweep")
    assert TrackDataStore(src).track_ids("S0") == [21, 22]


@pytest.mark.unit
def test_unknown_tracking_run_falls_back_to_newest(tmp_path):
    src = discover_sources(_multi_run_project(tmp_path), tracking_run="no/such/run")
    assert TrackDataStore(src).track_ids("S0") == [1, 2]


@pytest.mark.unit
def test_stale_check_reuses_the_tracking_run_selection(tmp_path):
    root = _multi_run_project(tmp_path)
    store = TrackDataStore(discover_sources(root, tracking_run="Raw_3d_flows_tracked/sweep"))
    assert not store.is_stale()
    default = TrackDataStore(discover_sources(root))
    assert not default.is_stale()
    _write_run(root / "tracked" / "rerun_tracked" / f"{_STEM}_S0", f"{_STEM}_S0", [41, 42], mtime=4_000_000)
    assert default.is_stale()
    assert not store.is_stale()


@pytest.mark.unit
def test_statistics_never_come_from_another_run_than_the_joined_lut(tmp_path, caplog):
    """Follow-up 13: a joined LUT whose folder has no statistics must not borrow another run's trk_* values.

    The rerun's tracks (41/42) are not the tracks the older run's statistics describe (1/2),
    so its rows keep empty trk_* columns and the reason is logged.
    """
    root = _multi_run_project(tmp_path)
    chain = root / "tracked" / "Raw_3d_flows_tracked"
    _write_run(chain / f"{_STEM}_S0_rerun", f"{_STEM}_S0", [41, 42], mtime=4_000_000, stats=False)
    with caplog.at_level("WARNING", logger="bfs2.analytics.track_data"):
        src = discover_sources(root)
    assert [Path(p).parent.name for p in src.lut_globs] == [f"{_STEM}_S0_rerun", f"{_STEM}_S1"]
    assert [Path(p).parent.name for p in src.tracking_stats_globs] == [f"{_STEM}_S1"]
    assert f"'Raw_3d_flows_tracked/{_STEM}_S0_rerun'" in caplog.text
    assert f"'Raw_3d_flows_tracked/{_STEM}_S0'" in caplog.text  # the run whose statistics were refused
    store = TrackDataStore(src, use_cache=False)
    rows = store._con.execute(
        "SELECT scene_key, track_id, trk_displacement FROM merged ORDER BY scene_key, track_id"
    ).fetchall()
    assert {(s, t) for s, t, _ in rows} == {("S0", 41), ("S0", 42), ("S1", 31), ("S1", 32)}
    assert all(d is None for s, _, d in rows if s == "S0")
    assert {t: d for s, t, d in rows if s == "S1"} == {31: 31.0, 32: 31.0}


@pytest.mark.unit
def test_statistics_only_scene_keeps_its_one_run(tmp_path):
    """A scene no run gave a LUT still takes the newest statistics: there is no joined LUT to contradict."""
    _write_features(tmp_path, pd.DataFrame({"scene_id": [f"{_STEM}_S0"] * 2, "timepoint": [0, 1], "object_id": [1, 1]}))
    folder = tmp_path / "tracked" / "Raw_tracked" / f"{_STEM}_S0"
    _write_run(folder, f"{_STEM}_S0", [1, 2], mtime=1_000_000)
    (folder / "object_id_to_track_id.csv").unlink()
    src = discover_sources(tmp_path)
    assert src.lut_globs == []
    assert [Path(p).parent.name for p in src.tracking_stats_globs] == [f"{_STEM}_S0"]


def _positions_without_scene_token(root: Path) -> Path:
    """Positions named ``Pos1``/``Pos2`` (no ``S<n>``), tracked per channel: ``Pos1_C1`` (older) and ``Pos1_C2``."""
    _write_features(
        root,
        pd.DataFrame(
            {
                "scene_id": ["Pos1"] * 4 + ["Pos2"] * 4,
                "timepoint": [0, 1, 0, 1] * 2,
                "object_id": [1, 1, 2, 2] * 2,
                "volume": [10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0],
            }
        ),
    )
    chain = root / "tracked" / "Raw_tracked"
    _write_run(chain / "Pos1_C1", "Pos1", [1, 2], mtime=1_000_000)
    _write_run(chain / "Pos1_C2", "Pos1", [5, 6], mtime=2_000_000)
    _write_run(chain / "Pos2_C1", "Pos2", [7, 8], mtime=1_000_000)
    return root


@pytest.mark.unit
def test_positions_without_a_scene_token_join_one_run(tmp_path):
    """Follow-up 15: ``<pos>_C1`` and ``<pos>_C2`` are two runs of one position, so only the newest joins."""
    root = _positions_without_scene_token(tmp_path)
    runs = list_tracking_runs(root)
    assert [(r.scene_key, r.name) for r in runs] == [
        ("Pos1", "Raw_tracked/Pos1_C2"),
        ("Pos1", "Raw_tracked/Pos1_C1"),
        ("Pos2", "Raw_tracked/Pos2_C1"),
    ]
    src = discover_sources(root)
    assert src.active_tracking_runs == ("Raw_tracked/Pos1_C2", "Raw_tracked/Pos2_C1")
    store = TrackDataStore(src, use_cache=False)
    n_rows, n_objects = store._con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT (scene_key, timepoint, object_id)) FROM merged"
    ).fetchone()
    assert n_rows == n_objects == 8
    tracks = store._con.execute("SELECT DISTINCT scene_key, track_id FROM merged ORDER BY 1, 2").fetchall()
    assert tracks == [("Pos1", 5), ("Pos1", 6), ("Pos2", 7), ("Pos2", 8)]


@pytest.mark.unit
def test_positions_without_a_scene_token_get_their_tracking_statistics(tmp_path):
    """Follow-up 4: the tracker names a position's statistics ``<pos>_<channel>`` (``Pos1_C1``).

    With no ``S<n>`` token that name never equalled the feature scene ``Pos1``, so every
    ``trk_*`` value of such a position stayed empty. A run's statistics belong to the scene its
    LUT names; the ``Pos1_C2`` run's file says ``Pos1_C1`` and still joins ``Pos1``.
    """
    store = TrackDataStore(discover_sources(_positions_without_scene_token(tmp_path)), use_cache=False)
    rows = store._con.execute("SELECT scene_key, track_id, trk_displacement FROM merged").fetchall()
    assert len(rows) == 8
    assert sorted(set(rows)) == [("Pos1", 5, 5.0), ("Pos1", 6, 5.0), ("Pos2", 7, 7.0), ("Pos2", 8, 7.0)]


@pytest.mark.unit
def test_stats_run_scene_matches_rows_on_their_run_only_when_a_run_is_known(tmp_path):
    """Without a discovered run behind the statistics, rows keep their own normalized scene."""
    root = _positions_without_scene_token(tmp_path)
    src = discover_sources(root)
    store = TrackDataStore(src, use_cache=False)

    expr, term = store._stats_run_scene("SCAN", "position")
    assert term == "t.__trk_scene"
    assert "filename='__trk_file'" in expr and "'Pos1')" in expr and "'Pos2')" in expr

    store.sources = replace(src, tracking_runs=())
    expr, term = store._stats_run_scene("SCAN", "position")
    assert expr == "SCAN"
    assert term == _norm_scene_sql('t."position"')


@pytest.mark.unit
def test_read_csv_list_names_a_file_column_on_request():
    from bfs2.analytics.track_data import _read_csv_list

    assert _read_csv_list(["a.csv"]) == "read_csv_auto(['a.csv'], union_by_name=true)"
    assert (
        _read_csv_list(["o'k.csv"], filename="__f") == "read_csv_auto(['o''k.csv'], union_by_name=true, filename='__f')"
    )


@pytest.mark.unit
def test_store_tracking_runs_records_the_latest_store_over_a_project(tmp_path):
    """Follow-up 6: the lineage and true-IoU masks follow the runs the latest store joined."""
    from bfs2.analytics.track_data import joined_runs_per_scene, store_tracking_runs

    root = _multi_run_project(tmp_path)
    assert store_tracking_runs(root) is None
    # No store yet: the runs on disk with no selection, the newest per scene.
    assert joined_runs_per_scene(root)["S0"].lut.name == f"Raw_3d_flows_tracked/{_STEM}_S0"

    baseline = f"Raw_3d_flows_tracked/{_STEM}_S0_BASELINE_r25"
    src = discover_sources(root, tracking_run=baseline)
    TrackDataStore(src, use_cache=False).close()
    # Keyed on the normalized folder, whatever its spelling.
    assert store_tracking_runs(os.path.join(root, ".")) == (src.tracking_runs, baseline)
    assert joined_runs_per_scene(root.as_posix())["S0"].lut.name == baseline
    assert joined_runs_per_scene(root)["S1"].lut.name == f"Raw_3d_flows_tracked/{_STEM}_S1"

    # A store with no tracking run forgets the project's runs rather than keep the old ones.
    TrackDataStore(replace(src, tracking_runs=(), lut_globs=[], tracking_stats_globs=[]), use_cache=False).close()
    assert store_tracking_runs(root) is None


@pytest.mark.unit
def test_statistics_rows_naming_another_scene_keep_their_own_scene(tmp_path):
    """A statistics file holding another position's rows does not hand them to its run's scene.

    ``Pos1_C1``'s file also carries ``Pos2_C1`` rows with the same object ids and timepoints;
    relabelling them ``Pos1`` would join two statistics rows to each ``Pos1`` object (fan-out).
    """
    root = _positions_without_scene_token(tmp_path)
    for run in ("Pos1_C2", "Pos2_C1"):
        (root / "tracked" / "Raw_tracked" / run / "tracking_statistics.csv").unlink()
    stats = root / "tracked" / "Raw_tracked" / "Pos1_C2" / "tracking_statistics.csv"
    pd.DataFrame(
        {
            "position": ["Pos1_C2"] * 2 + ["Pos2_C1"] * 2,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 1, 1],
            "displacement": [1.0, 1.0, 2.0, 2.0],
        }
    ).to_csv(stats, index=False)
    store = TrackDataStore(discover_sources(root), use_cache=False)
    rows = store._con.execute("SELECT scene_key, object_id, trk_displacement FROM merged").fetchall()
    assert len(rows) == 8
    assert sorted({(s, o, d) for s, o, d in rows if d is not None}) == [("Pos1", 1, 1.0)]


def _csv(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path.as_posix()


@pytest.mark.unit
def test_run_scene_key_reads_a_file_only_without_a_scene_token(tmp_path):
    """The folder's ``S<n>`` token wins; without one, the LUT's scene, then the statistics', then the name."""
    from bfs2.analytics.track_data import _run_scene_key

    named = tmp_path / f"{_STEM}_S3_BASELINE_r25"
    lut = _csv(named / "object_id_to_track_id.csv", "scene_id,timepoint\nother_S9,0\n")
    assert _run_scene_key(named, lut, None) == "S3"
    folder = tmp_path / "Pos1_C2"
    lut = _csv(folder / "object_id_to_track_id.csv", "scene_id,timepoint\nPos1,0\n")
    stats = _csv(folder / "tracking_statistics.csv", "position,timepoint\nPos1_C2,0\n")
    assert _run_scene_key(folder, lut, stats) == "Pos1"  # the LUT's scene: what the store joins it on
    assert _run_scene_key(folder, None, stats) == "Pos1_C2"
    headless = _csv(tmp_path / "Pos3_C1" / "object_id_to_track_id.csv", "timepoint,object_id\n0,1\n")
    assert _run_scene_key(tmp_path / "Pos3_C1", headless, None) == "Pos3_C1"
    empty = _csv(tmp_path / "Pos4_C1" / "object_id_to_track_id.csv", "scene_id,timepoint\n")
    assert _run_scene_key(tmp_path / "Pos4_C1", empty, None) == "Pos4_C1"
    assert _run_scene_key(tmp_path / "Pos5_C1", (tmp_path / "missing.csv").as_posix(), None) == "Pos5_C1"


@pytest.mark.unit
def test_tracking_runs_from_files_keeps_paths_and_names(tmp_path):
    from bfs2.analytics.track_data import tracking_runs_from_files

    tracked = tmp_path / "tracked"
    lut = _csv(tracked / "a" / f"{_STEM}_S0" / "object_id_to_track_id.csv", "scene_id\nx\n")
    stats = _csv(tracked / "a" / f"{_STEM}_S0" / "tracking_statistics.csv", "position\nx\n")
    outside = _csv(tmp_path / "elsewhere" / "Pos1_C1" / "object_id_to_track_id.csv", "scene_id\nPos1\n")
    runs = tracking_runs_from_files([lut, Path(outside)], [stats], tracked)
    # Natural scene order (Pos1 before S0); a folder outside tracked/ is named by its full path.
    assert [(r.name, r.scene_key, r.lut, r.stats) for r in runs] == [
        (Path(outside).parent.as_posix(), "Pos1", outside, None),
        (f"a/{_STEM}_S0", "S0", lut, stats),
    ]
    assert tracking_runs_from_files([lut], [], None)[0].name == Path(lut).parent.as_posix()
