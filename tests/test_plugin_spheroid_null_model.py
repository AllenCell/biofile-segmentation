"""Unit tests for the Spheroid Migration Null Model plugin."""

from __future__ import annotations

import json

import numpy as np
import pytest

from bfs2.plugins._null_model_core import fibonacci_sphere
from bfs2.plugins.discovery import validate_plugin
from bfs2.plugins.plugin_spheroid_null_model import (
    SpheroidNullModelPlugin,
    _discover_tracking_json_options,
    _msd_alpha,
    _resolve_backend,
    _seed_acquisition_overrides,
)


@pytest.fixture
def plugin():
    return SpheroidNullModelPlugin()


@pytest.mark.unit
def test_plugin_validates_with_unique_widget_keys(plugin):
    assert validate_plugin(SpheroidNullModelPlugin) == []
    keys = [w.key for w in plugin.get_widgets()]
    assert len(keys) == len(set(keys))


@pytest.mark.unit
def test_resolve_backend_off_returns_numpy():
    xp, label = _resolve_backend("off")
    assert xp is np
    assert label == "numpy"


@pytest.mark.unit
def test_msd_alpha_superdiffusive_for_ballistic_motion():
    """Straight-line (ballistic) motion has MSD ~ t^2 -> alpha ~ 2."""
    t = np.arange(30)
    traj = np.zeros((30, 1, 3))
    traj[:, 0, 0] = t * 2.0  # constant velocity along z
    alpha, mean_speed = _msd_alpha(traj)
    assert alpha == pytest.approx(2.0, abs=0.05)
    assert mean_speed == pytest.approx(2.0, abs=1e-6)


@pytest.mark.unit
def test_seed_acquisition_overrides_reads_csv(tmp_path):
    csv = tmp_path / "processing_parameters.csv"
    csv.write_text(
        "Parameter,Value,Stage,Description\n"
        "voxel_xy_um,0.25,acquisition,xy\n"
        "voxel_z_um,0.5,acquisition,z\n"
        "frame_interval_min,15,acquisition,dt\n"
    )
    overrides = _seed_acquisition_overrides(tmp_path)
    assert overrides["voxel_xy_um"] == pytest.approx(0.25)
    assert overrides["voxel_z_um"] == pytest.approx(0.5)
    assert overrides["frame_interval_min"] == pytest.approx(15.0)


@pytest.mark.unit
def test_get_widgets_for_render_populates_track_options(tmp_path, plugin):
    scene = tmp_path / "tracked" / "scene_S0"
    scene.mkdir(parents=True)
    (scene / "tracking_data.json").write_text(json.dumps({"tracks": {}}))
    widgets = {w.key: w for w in plugin.get_widgets_for_render(tmp_path)}
    opts = widgets["fit_from_tracks_path"].options
    assert "" in opts
    assert any("tracking_data.json" in o for o in opts)


@pytest.mark.unit
def test_discover_tracking_json_options_empty_when_no_tracked(tmp_path):
    assert _discover_tracking_json_options(tmp_path) == []


@pytest.mark.unit
def test_run_writes_trajectory_and_metrics(tmp_path, plugin):
    params = {
        "n_particles": 25,
        "radius_um": 20.0,
        "seeding": "fibonacci",
        "v0_um_per_min": 1.0,
        "tau_min": 5.0,
        "sigma_um": 6.0,
        "k_rep": 40.0,
        "morse_depth": 0.5,
        "morse_range_um": 2.0,
        "morse_r_e_um": 6.0,
        "dt_min": 0.05,
        "n_steps": 20,
        "record_stride": 4,
        "seed": 3,
        "write_simularium": False,
        "use_gpu": "off",
    }
    result = plugin.run(params, tmp_path, {})
    assert result.success, result.error_message

    traj_path = result.output_paths["trajectory"]
    traj = np.load(traj_path)
    assert traj.shape == (20 // 4, 25, 3)

    # tracks.csv and tracking_data.json are emitted for scoring
    assert result.output_paths["tracks_csv"].exists()
    tracks_json = result.output_paths["tracks_json"]
    assert tracks_json.exists()
    data = json.loads(tracks_json.read_text())
    assert len(data["tracks"]) == 25

    # summary carries fluidization-style readouts
    assert result.summary["n_particles"] == 25
    assert "msd_alpha" in result.summary
    assert result.summary["backend"] == "numpy"


@pytest.mark.unit
def test_run_output_feeds_fluidization_kernel(tmp_path, plugin):
    """The (T, N, 3) output is directly consumable by the fluidization metrics."""
    params = {
        "n_particles": 20,
        "radius_um": 15.0,
        "n_steps": 20,
        "record_stride": 2,
        "write_simularium": False,
        "use_gpu": "off",
    }
    result = plugin.run(params, tmp_path, {})
    assert result.success
    traj = np.load(result.output_paths["trajectory"])

    from bfs2.plugins._fluidization_kernels import fs_curve

    n_t = traj.shape[0]
    mask = np.ones(traj.shape[:2], dtype=bool)
    lags = np.arange(1, n_t)
    fs = fs_curve(traj, mask, lags, q_star=1.0, xp=np)
    assert fs.shape == (len(lags),)
    assert np.isfinite(fs).any()


@pytest.mark.unit
def test_run_fit_from_tracks(tmp_path, plugin):
    """Fitting geometry from a tracking JSON drives the sphere radius/centre."""
    centre = np.array([5.0, 6.0, 7.0])
    radius = 18.0
    pts = fibonacci_sphere(30, radius, centre, np)
    tracks = {
        str(i): [{"timepoint": 0, "track_id": i, "centroid": [float(z), float(y), float(x)]}]
        for i, (z, y, x) in enumerate(pts)
    }
    tp = tmp_path / "tracked" / "s0"
    tp.mkdir(parents=True)
    (tp / "tracking_data.json").write_text(json.dumps({"tracks": tracks}))

    params = {
        "fit_from_tracks_path": str(tp / "tracking_data.json"),
        "n_steps": 10,
        "record_stride": 2,
        "write_simularium": False,
        "use_gpu": "off",
    }
    result = plugin.run(params, tmp_path, {})
    assert result.success, result.error_message
    assert result.summary["fit_from_tracks"] is True
    assert result.summary["radius_um"] == pytest.approx(radius, rel=1e-2)
    # median cell count (30) becomes the particle count when left at default
    assert result.summary["n_particles"] == 30
