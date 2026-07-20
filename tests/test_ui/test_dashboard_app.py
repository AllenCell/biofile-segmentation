"""Unit tests for the Data Viewer Dash app (pure helpers + layout build)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.analytics.track_plots import ChartSpec
from bfs2.ui.dashboard.app import (
    DashboardConfig,
    _single_track,
    build_chart_spec,
    build_dash_app,
    make_color_map,
    query_for_spec,
)
from bfs2.ui.dashboard.launch import build_config, find_free_port, parse_args


def _make_store(root: Path) -> TrackDataStore:
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "volume": [10.0, 11.0, 20.0, 21.0],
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
    return TrackDataStore(discover_sources(root))


@pytest.mark.unit
def test_make_color_map_stable():
    cmap = make_color_map(["G1", "S", "M"])
    assert set(cmap) == {"G1", "S", "M"}
    assert make_color_map(["G1", "S", "M"]) == cmap  # deterministic


@pytest.mark.unit
def test_build_chart_spec_normalizes_none():
    spec = build_chart_spec("line", "", "volume", "(none)", "(none)")
    assert spec.x == "timepoint"
    assert spec.color_by is None
    assert spec.facet_by is None


@pytest.mark.unit
def test_query_for_spec_timeseries(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("line", "timepoint", "volume", "predicted_class", "track_id")
    df = query_for_spec(store, spec, "S0", [100])
    assert set(df["track_id"]) == {100}
    assert "volume" in df.columns


@pytest.mark.unit
def test_query_for_spec_distribution(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("histogram", "timepoint", "volume", "(none)", "(none)")
    df = query_for_spec(store, spec, "S0", None)
    assert "volume" in df.columns


@pytest.mark.unit
def test_query_for_spec_stacked_area(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("stacked_area", "timepoint", "volume", "predicted_class", "(none)")
    df = query_for_spec(store, spec, "S0", None)
    assert {"x", "category", "fraction"}.issubset(df.columns)


@pytest.mark.unit
def test_query_for_spec_defaults_to_all_tracks(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("line", "timepoint", "volume", "(none)", "track_id")
    df = query_for_spec(store, spec, "S0", None)
    assert set(df["track_id"]) == {100, 200}


@pytest.mark.unit
def test_build_dash_app_builds_layout(tmp_path):
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    assert app.layout is not None
    # The color map for predicted_class was built.
    assert isinstance(app._bfs_color_map, dict)


@pytest.mark.unit
def test_parse_args_and_build_config():
    args = parse_args(["--project-root", "/p", "--mask-dirs", "/m", "--source-type", "zarr", "--session-id", "abc"])
    cfg = build_config(args)
    assert cfg.project_root == "/p"
    assert cfg.source_type == "zarr"
    assert cfg.session_id == "abc"
    assert cfg.mask_dirs == ["/m"]


@pytest.mark.unit
def test_find_free_port_returns_int():
    port = find_free_port()
    assert isinstance(port, int)
    assert port > 0


@pytest.mark.unit
def test_single_track_selection():
    assert _single_track([5]) == 5
    assert _single_track([]) is None
    assert _single_track(["1", "2"]) is None
    assert _single_track(None) is None
