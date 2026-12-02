"""Per-track queries and the 3D scatter over several scenes, whose trackers all number from 1.

On a tracked multi-scene project the timelapse "All scenes" view (no scene) used to group
the per-track queries on ``track_id`` alone, so scene S0's track 1 and scene S1's track 1
were one track: averaged into one mean centroid, drawn as one zigzag path, measured
against each other for nearest neighbours and given one volume.
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("plotly")

from bfs2.analytics import fast_traces  # noqa: E402
from bfs2.analytics.track_data import TrackDataStore, discover_sources  # noqa: E402
from bfs2.analytics.track_plots import (  # noqa: E402
    ChartSpec,
    build_scatter3d,
    drop_shown_tracks,
    track_keys,
)

pytestmark = pytest.mark.unit

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
needs_dash = pytest.mark.skipif(
    not all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS), reason="dash/dmc/ag-grid not installed"
)

X = "gpu_centroid_x_um"
VOL = "gpu_volume_um3_C0"
# (scene, track) -> (x at t0, x at t1, volume). Both scenes have tracks 1 and 2; S1 also has 3.
TRACKS = {
    ("S0", 1): (0.0, 2.0, 10.0),
    ("S0", 2): (10.0, 10.0, 20.0),
    ("S1", 1): (100.0, 102.0, 30.0),
    ("S1", 2): (90.0, 90.0, 40.0),
    ("S1", 3): (96.0, 96.0, 50.0),
}


def _project(root: Path) -> Path:
    features, luts = [], {}
    for (scene, track), (x0, x1, volume) in TRACKS.items():
        for t, x in ((0, x0), (1, x1)):
            features.append(
                {
                    "scene_id": scene,
                    "timepoint": t,
                    "object_id": track,
                    VOL: volume,
                    X: x,
                    "gpu_centroid_y_um": 0.0,
                    "gpu_centroid_z_um": 0.0,
                }
            )
            luts.setdefault(scene, []).append(
                {
                    "scene_id": f"Position_{scene}",
                    "timepoint": t,
                    "object_id": track,
                    "track_id": track,
                    "parent_id": -1,
                }
            )
    (root / "features").mkdir(parents=True)
    pd.DataFrame(features).to_parquet(root / "features" / "features.parquet")
    for scene, rows in luts.items():
        lut_dir = root / "tracked" / f"Position_{scene}"
        lut_dir.mkdir(parents=True)
        pd.DataFrame(rows).to_csv(lut_dir / "object_id_to_track_id.csv", index=False)
    return root


@pytest.fixture
def store(tmp_path):
    s = TrackDataStore(discover_sources(_project(tmp_path)), use_cache=False)
    yield s
    s.close()


def _by_track(df: pd.DataFrame) -> dict[tuple[str, int], float]:
    return {(r.scene_key, int(r.track_id)): float(r.centroid_x) for r in df.itertuples()}


# ------------------------------------------------------------------ store queries


def test_mean_centroids_over_several_scenes_are_per_scene_tracks(store):
    df = store.get_track_centroids_3d()
    assert list(df.columns[:2]) == ["scene_key", "track_id"]
    assert _by_track(df) == {
        ("S0", 1): 1.0,
        ("S0", 2): 10.0,
        ("S1", 1): 101.0,
        ("S1", 2): 90.0,
        ("S1", 3): 96.0,
    }


def test_centroids_of_one_scene_keep_the_track_id_shape(store):
    df = store.get_track_centroids_3d(scene="S1")
    assert list(df.columns) == ["track_id", "centroid_x", "centroid_y", "centroid_z"]
    assert df["centroid_x"].tolist() == [101.0, 90.0, 96.0]


def test_trajectory_rows_carry_their_scene(store):
    df = store.get_track_centroids_3d(trajectory=True)
    assert list(df.columns[:3]) == ["scene_key", "track_id", "timepoint"]
    track_one = df[df["track_id"] == 1]
    assert track_one[["scene_key", "timepoint", "centroid_x"]].values.tolist() == [
        ["S0", 0, 0.0],
        ["S0", 1, 2.0],
        ["S1", 0, 100.0],
        ["S1", 1, 102.0],
    ]


def test_tracks_in_zone_uses_each_scenes_own_mean(store):
    assert store.tracks_in_zone((-1.0, 5.0, None, None, None, None)) == [1]
    # Around the old cross-scene means (track 1: 51, track 2: 50) there is no track at all.
    assert store.tracks_in_zone((45.0, 55.0, None, None, None, None)) == []
    assert store.tracks_in_zone((None, None, None, None, None, None)) == [1, 2, 3]


def test_nearest_neighbours_stay_in_the_seed_tracks_scene(store):
    # S1's track 3 is 5 from S1's track 1; S0's track 2 is 9 from S0's track 1.
    assert store.nearest_neighbor_tracks(1, k=1) == [3]
    assert store.nearest_neighbor_tracks(1, k=5) == [3, 2]
    assert store.nearest_neighbor_tracks(3, k=5) == [1, 2]  # only S1 has track 3
    assert store.nearest_neighbor_tracks(1, k=5, scene="S0") == [2]


def test_track_volumes_over_several_scenes_leave_out_shared_ids(store, caplog):
    with caplog.at_level("INFO", logger="bfs2.analytics.track_data"):
        assert store.track_volumes() == {3: 50.0}
    assert "2 track id(s)" in caplog.text
    assert store.track_volumes("S1") == {1: 30.0, 2: 40.0, 3: 50.0}
    assert store.track_volumes("S0") == {1: 10.0, 2: 20.0}


def test_single_scene_project_without_scene_keeps_its_neighbours_and_volumes(tmp_path):
    root = tmp_path / "one"
    _project(root)
    feats = pd.read_parquet(root / "features" / "features.parquet")
    feats[feats["scene_id"] == "S1"].to_parquet(root / "features" / "features.parquet")
    store = TrackDataStore(discover_sources(root), use_cache=False)
    try:
        assert store.nearest_neighbor_tracks(1, k=5) == [3, 2]
        assert store.track_volumes() == {1: 30.0, 2: 40.0, 3: 50.0}
        assert store.tracks_in_zone((95.0, 110.0, None, None, None, None)) == [1, 3]
    finally:
        store.close()


# ------------------------------------------------------------------ plot helpers


def test_track_keys_is_the_track_column_without_scene_columns():
    df = pd.DataFrame({"track_id": [1, 1, 2]})
    assert track_keys(df, "track_id") is not None
    pd.testing.assert_series_equal(track_keys(df, "track_id"), df["track_id"])


def test_track_keys_tell_scenes_and_projects_apart():
    df = pd.DataFrame(
        {
            "dataset_id": ["a", "a", "a", "b", "a"],
            "scene_key": ["S0", "S0", "S1", "S0", "S1"],
            "track_id": [1, 1, 1, 1, np.nan],
        }
    )
    keys = track_keys(df, "track_id")
    assert keys.tolist()[:4] == [0, 0, 1, 2]
    assert np.isnan(keys.iloc[4])  # no track id: dropped by a groupby
    assert df.groupby(keys).ngroups == 3


def test_drop_shown_tracks_matches_on_scene_and_id():
    context = pd.DataFrame({"scene_key": ["S0", "S0", "S1", "S1"], "track_id": [1, 2, 1, 2], "v": range(4)})
    shown = pd.DataFrame({"scene_key": ["S0", "S0"], "track_id": [1, 1]})
    assert drop_shown_tracks(context, shown, "track_id")["v"].tolist() == [1, 2, 3]


def test_drop_shown_tracks_by_id_alone_without_scene_columns():
    context = pd.DataFrame({"scene_key": ["S0", "S1"], "track_id": [1, 1]})
    assert drop_shown_tracks(context, pd.DataFrame({"track_id": [1]}), "track_id").empty
    assert drop_shown_tracks(context, None, "track_id") is context
    assert drop_shown_tracks(None, context, "track_id") is None
    assert drop_shown_tracks(context, pd.DataFrame({"x": [1]}), "track_id") is context


def _gap(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


def _paths(xs) -> list[list[float]]:
    """The x values of each gap-separated path of a trace."""
    paths: list[list[float]] = [[]]
    for v in xs:
        if _gap(v):
            paths.append([])
        else:
            paths[-1].append(float(v))
    return [p for p in paths if p]


@pytest.mark.parametrize("builder", [build_scatter3d, fast_traces.build_scatter3d], ids=["plotly", "fast"])
def test_scatter3d_builders_split_a_track_id_two_scenes_share(builder):
    df = pd.DataFrame(
        {
            "scene_key": ["S0", "S0", "S1", "S1"],
            "track_id": [1, 1, 1, 1],
            "timepoint": [0, 1, 0, 1],
            "centroid_x": [0.0, 2.0, 100.0, 102.0],
            "centroid_y": [0.0] * 4,
            "centroid_z": [0.0] * 4,
        }
    )
    spec = ChartSpec(chart_type="scatter3d")
    spec.unselected_df = df
    fig = builder(df, spec)
    grey = next(t for t in fig.data if t.name == "unselected")
    traces = [t for t in fig.data if t.name != "unselected" and t.mode == "lines+markers"]
    # The old builders drew one path 0 -> 100 -> 2 -> 102 (ordered by timepoint across both scenes).
    assert [p for t in traces for p in _paths(t.x)] == [[0.0, 2.0], [100.0, 102.0]]
    assert _paths(grey.x) == [[0.0, 2.0], [100.0, 102.0]]


@pytest.mark.parametrize("builder", [build_scatter3d, fast_traces.build_scatter3d], ids=["plotly", "fast"])
def test_scatter3d_draws_one_path_per_scene_track(store, builder):
    df = store.get_track_centroids_3d(trajectory=True)
    spec = ChartSpec(chart_type="scatter3d")
    spec.unselected_df = df
    fig = builder(df, spec)
    grey = next(t for t in fig.data if t.name == "unselected")
    traces = [t for t in fig.data if t.name != "unselected" and t.mode == "lines+markers"]
    expected = sorted(sorted([x0, x1]) for x0, x1, _ in TRACKS.values())
    # One path per (scene, track): no line joins S0's track 1 to S1's track 1.
    assert sorted(sorted(p) for t in traces for p in _paths(t.x)) == expected
    assert sorted(sorted(p) for p in _paths(grey.x)) == expected


# ------------------------------------------------------------------ main chart callback


@needs_dash
def test_extra_scatter3d_panel_grey_context_keeps_other_scenes_tracks(store, tmp_path):
    from bfs2.analytics.track_data import FilterSpec
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.context import DashboardConfig

    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    fig = app._bfs_panel_figure(
        "scatter3d",
        scene=None,
        x=None,
        y=[VOL],
        color_by=None,
        facet_by=None,
        fspec=FilterSpec(numeric_ranges=((X, -1.0, 5.0),)),  # S0's track 1 only
        track_ids=[],
        cap=50,
        marker_size=6,
        trellis_cols=None,
        show_unselected=True,
    )
    grey = next(t for t in fig.data if t.name == "unselected")
    assert sorted(sorted(p) for p in _paths(grey.x)) == [[10.0, 10.0], [90.0, 90.0], [96.0, 96.0], [100.0, 102.0]]


@needs_dash
def test_main_chart_all_scenes_grey_context_keeps_other_scenes_tracks(store, tmp_path):
    from dash._callback import GLOBAL_CALLBACK_MAP
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.context import DashboardConfig
    from bfs2.ui.dashboard.filter_state import FilterState
    from bfs2.ui.dashboard.modes import ALL_SCENES

    build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    key, fn = next(
        (k, e["callback"].__wrapped__)
        for k, e in reversed(list(GLOBAL_CALLBACK_MAP.items()))
        if "callback" in e and "dv-chart.figure" in k
    )
    # A feature filter that keeps only S0's track 1 (x in [-1, 5]).
    state = FilterState.from_controls(
        scene=ALL_SCENES, conf=[0.0, 1.0], qc_mode="exclude", numeric=[{"column": X, "lo": -1.0, "hi": 5.0}]
    )
    values = {
        "filter_data": state.to_store(),
        "chart_type": "scatter3d",
        "y": [VOL],
        "color_by": "(none)",
        "facet_by": "(none)",
        "max_tracks": 50,
        "marker_size": 6,
        "fits": [],
        "three_d_mode": "trajectory",
        "show_unselected": True,
        "unselected_opacity": 0.3,
        "x_units": "frames",
        "_store_rev": 0,
    }
    kwargs = {name: values.get(name) for name in inspect.signature(fn).parameters}
    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": "dv-chart-type.value", "value": 1}]))
    try:
        out = fn(**kwargs)
    finally:
        context_value.reset(token)
    names = [part.split("@")[0] for part in key.strip(".").split("...")]
    fig = out[names.index("dv-chart.figure")]
    grey = next(t for t in fig.data if t.name == "unselected")
    grey_x = [v for v in grey.x if v is not None]
    # S1's track 1 is not plotted, so it stays in the grey context; S0's track 1 is plotted.
    assert {100.0, 102.0} <= set(grey_x)
    assert not {0.0, 2.0} & set(grey_x)
    assert sum(1 for v in grey.x if v is None) == len(TRACKS) - 1
