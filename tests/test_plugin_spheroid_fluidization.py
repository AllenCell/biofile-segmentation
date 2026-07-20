"""Tests for the Spheroid Fluidization plugin.

Synthetic-only test suite. Each fixture builds an in-memory
``tracking_data.json`` with known physics and asserts that the vectorized
metric kernels recover the analytic value:

  - static cluster -> MSD = 0, polarization = 0, T1 rate = 0, Q(a, dt) = 1
  - ballistic flow -> MSD slope alpha ~ 2, vac C_v(tau) = 1, polarization ~ 1
  - random walk    -> MSD slope alpha ~ 1, alpha2 ~ 0
  - rotation       -> tangential speed > radial, polarization > 0
  - cluster swap   -> T1 rate spikes at the swap frame
  - voxel scaling  -> scales (z, y, x) columns by the configured spacing
  - axis order     -> centroid (z=10, y=0, x=0) lands in z column, not x

Tests follow the marker discipline declared in ``CLAUDE.md``:
``@pytest.mark.unit`` for synthetic-only kernels and ``@pytest.mark.gpu``
for the optional CPU-vs-GPU parity check.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bfs2.plugins.plugin_spheroid_fluidization import (
    SpheroidFluidizationPlugin,
    _apply_drift_removal,
    _build_neighbour_tensor,
    _build_position_tensor,
    _cell_shape_metrics_from_labels,
    _coerce_positive_float,
    _compute_velocities,
    _csv_seed_overrides,
    _discover_mask_dir_and_template,
    _discover_prediction_classes,
    _discover_predictions_csv_options,
    _discover_tracking_json,
    _discover_tracking_json_options,
    _find_processing_params_csv,
    _knn_indices,
    _load_tracks_json,
    _logspace_lags,
    _msd_curve,
    _non_gaussian_curve,
    _parse_timepoint_range,
    _polarization_per_time,
    _q_chi4_curves,
    _remove_rigid_body_motion,
    _resolve_backend,
    _resolve_tracks_json,
    _robust_polyfit_loglog,
    _run_fluidization_analysis,
    _scan_timepoint_range,
    _spatial_velocity_correlation_per_time,
    _spherical_decompose,
    _t1_rate_per_time,
    _vac_curve,
    _write_overlay_tifs,
)
from bfs2.utils.xp import HAS_CUPY


@pytest.mark.unit
class TestOverlayTifChannelToken:
    """Overlay TIFs must carry the nuclei channel token so the OME-Zarr
    converter's channel filter keeps them (label-free masks have none)."""

    def _run(self, tmp_path, monkeypatch, scene, template, channel_filter):
        import tifffile

        import bfs2.plugins.plugin_spheroid_fluidization as mod
        from bfs2.plugins import PluginOutputLayout

        mask_shape = (4, 8, 8)
        # Stub the heavy rasterizers with a cheap finite volume so the encode
        # step runs, and stub the writer so the test exercises naming without
        # depending on the optional zstd TIFF codec.
        stub = lambda *a, **k: np.ones(mask_shape, dtype=np.float32)  # noqa: E731
        monkeypatch.setattr(mod, "_rasterize_streamlines_volume", stub)
        monkeypatch.setattr(mod, "_rasterize_arrows_volume", stub)
        monkeypatch.setattr(mod, "_rasterize_vorticity_volume", stub)
        monkeypatch.setattr(tifffile, "imwrite", lambda p, *a, **k: Path(p).write_bytes(b""))

        layout = PluginOutputLayout(tmp_path / "out")
        sphere = {"timepoint": 1, "radius": 3.0, "centre_z": 2.0, "centre_y": 4.0, "centre_x": 4.0}
        _write_overlay_tifs(
            sff_per_frame=[{}],
            sphere_per_time=[sphere],
            times_for_frames=[1],
            voxel_zyx=(1.0, 1.0, 1.0),
            mask_shape=mask_shape,
            layout=layout,
            scene=scene,
            name_template=template,
            kinds=("vorticity",),
            channel_filter=channel_filter,
        )
        return sorted((layout.images / "vorticity" / scene).glob("*.tif"))

    def test_injects_nuclei_channel_when_missing(self, tmp_path, monkeypatch):
        import re

        files = self._run(tmp_path, monkeypatch, "exp_S0", "exp_S0_T{t:03d}.tif", "_C3_")
        assert files, "expected an overlay tif to be written"
        for f in files:
            # The injected token must be matchable by the converter's _C(\d+)_ regex.
            match = re.search(r"_C(\d+)_", f.name)
            assert match is not None, f"channel token not found in {f.name}"
            assert match.group(1) == "3", f.name

    def test_preserves_existing_channel_token(self, tmp_path, monkeypatch):
        files = self._run(tmp_path, monkeypatch, "exp_S0", "h2b_C1_T{t:03d}.tif", "_C3_")
        assert files
        for f in files:
            assert "_C1_" in f.name and "_C3_" not in f.name, f.name


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _write_tracks_json(
    path: Path,
    positions_zyx: np.ndarray,
    timepoints: np.ndarray | None = None,
) -> Path:
    """Serialize a (T, N, 3) array of (z, y, x) positions to tracking JSON.

    Mirrors the schema written by
    ``bfs2/tracking/nucleus_tracker.py:save_tracking_data`` so the plugin
    loader exercises the real centroid-axis convention (centroid = z, y, x).
    """
    T, N, _ = positions_zyx.shape
    if timepoints is None:
        timepoints = np.arange(T, dtype=int)
    tracks: dict[str, list[dict[str, Any]]] = {}
    for i in range(N):
        rows = []
        for ti, t in enumerate(timepoints):
            cz, cy, cx = positions_zyx[ti, i]
            if not np.isfinite(cz):
                continue
            rows.append(
                {
                    "timepoint": int(t),
                    "object_id": i + 1,
                    "label_id": i + 1,
                    "centroid": [float(cz), float(cy), float(cx)],
                    "area": 100.0,
                    "track_id": i,
                    "parent_id": None,
                    "children_ids": [],
                    "track_length": int(T),
                }
            )
        tracks[str(i)] = rows
    payload = {"tracks": tracks, "next_track_id": N}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _ballistic_positions(T: int = 30, N: int = 40, vel: float = 1.0, seed: int = 1) -> np.ndarray:
    """Each cell has a constant but per-cell-randomized velocity.

    Per-cell velocities are drawn from a unit Gaussian (then scaled by
    ``vel``). With independent velocities the per-frame mean cancels out
    after rigid-body-drift removal, so the downstream MSD genuinely shows
    ballistic alpha ~ 2 rather than collapsing to a static fixture.
    """
    rng = np.random.default_rng(seed)
    starts = rng.uniform(-5, 5, size=(N, 3))
    velocities = rng.normal(scale=vel, size=(N, 3))
    pos = np.empty((T, N, 3), dtype=float)
    times = np.arange(T, dtype=float)[:, None, None]
    pos = starts[None, :, :] + velocities[None, :, :] * times
    return pos


def _random_walk_positions(T: int = 60, N: int = 80, step: float = 1.0, seed: int = 7) -> np.ndarray:
    """Independent isotropic Gaussian random walks."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(scale=step, size=(T - 1, N, 3))
    pos = np.zeros((T, N, 3), dtype=float)
    pos[0] = rng.uniform(-1, 1, size=(N, 3))
    pos[1:] = pos[0] + np.cumsum(steps, axis=0)
    return pos


def _static_positions(T: int = 20, N: int = 50, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.uniform(-3, 3, size=(N, 3))
    return np.broadcast_to(base[None, :, :], (T, N, 3)).copy()


def _rotating_positions(T: int = 40, N: int = 60, omega: float = 0.1, seed: int = 9) -> np.ndarray:
    """Rigid rotation about the z axis."""
    rng = np.random.default_rng(seed)
    base_xy = rng.uniform(-3, 3, size=(N, 2))
    base_z = rng.uniform(-3, 3, size=(N, 1))
    pos = np.empty((T, N, 3), dtype=float)
    for t in range(T):
        c, s = np.cos(omega * t), np.sin(omega * t)
        x = base_xy[:, 0] * c - base_xy[:, 1] * s
        y = base_xy[:, 0] * s + base_xy[:, 1] * c
        pos[t, :, 0] = base_z[:, 0]
        pos[t, :, 1] = y
        pos[t, :, 2] = x
    return pos


# ---------------------------------------------------------------------------
# Backend resolver
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestResolveBackend:
    def test_off_returns_numpy(self):
        xp, label = _resolve_backend("off")
        assert label == "numpy"
        assert xp is np

    def test_false_returns_numpy(self):
        xp, label = _resolve_backend(False)
        assert label == "numpy"
        assert xp is np

    def test_auto_without_cupy_returns_numpy(self, monkeypatch):
        import bfs2.plugins.plugin_spheroid_fluidization as plugin_mod

        monkeypatch.setattr(plugin_mod, "HAS_CUPY", False, raising=False)
        xp, label = plugin_mod._resolve_backend("auto")
        assert label == "numpy"
        assert xp is np

    def test_on_without_cupy_falls_back(self, monkeypatch, caplog):
        import logging

        import bfs2.plugins.plugin_spheroid_fluidization as plugin_mod

        monkeypatch.setattr(plugin_mod, "HAS_CUPY", False, raising=False)

        def _raise(_backend):
            raise ImportError("cupy not installed")

        monkeypatch.setattr(plugin_mod, "get_array_module", _raise)
        with caplog.at_level(logging.WARNING, logger="bfs2.plugins.plugin_spheroid_fluidization"):
            xp, label = plugin_mod._resolve_backend("on")
        assert label == "numpy"
        assert xp is np
        assert any("CuPy" in rec.message or "cupy" in rec.message.lower() for rec in caplog.records)

    def test_empty_string_is_auto(self, monkeypatch):
        import bfs2.plugins.plugin_spheroid_fluidization as plugin_mod

        monkeypatch.setattr(plugin_mod, "HAS_CUPY", False, raising=False)
        _, label = plugin_mod._resolve_backend("")
        assert label == "numpy"


@pytest.mark.unit
class TestUseGpuWidgetDefault:
    def test_use_gpu_widget_exists_with_auto_default(self):
        plugin = SpheroidFluidizationPlugin()
        widgets = {w.key: w for w in plugin.get_widgets()}
        assert "use_gpu" in widgets
        w = widgets["use_gpu"]
        assert w.widget_type == "selectbox"
        assert w.default == "auto"
        assert w.options == ["auto", "on", "off"]


# ---------------------------------------------------------------------------
# Data ingestion (regression for the centroid axis bug)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestLoadTracksJson:
    def test_centroid_axis_order_z_y_x(self, tmp_path):
        """Centroid (z=10, y=0, x=0) must land in the z column, not x.

        Regression for the bug where the loader assumed (x, y, z) ordering
        but the tracker writes (z, y, x).
        """
        pos = np.zeros((1, 1, 3), dtype=float)
        pos[0, 0, :] = (10.0, 0.0, 0.0)  # z=10 only
        path = _write_tracks_json(tmp_path / "tracks.json", pos)
        df = _load_tracks_json(path)
        assert df["z"].iloc[0] == pytest.approx(10.0)
        assert df["y"].iloc[0] == pytest.approx(0.0)
        assert df["x"].iloc[0] == pytest.approx(0.0)

    def test_voxel_scaling_applied(self, tmp_path):
        pos = np.zeros((1, 1, 3), dtype=float)
        pos[0, 0, :] = (1.0, 1.0, 1.0)
        path = _write_tracks_json(tmp_path / "tracks.json", pos)
        df = _load_tracks_json(path, voxel_zyx=(0.4, 0.108, 0.108))
        assert df["z"].iloc[0] == pytest.approx(0.4)
        assert df["y"].iloc[0] == pytest.approx(0.108)
        assert df["x"].iloc[0] == pytest.approx(0.108)

    def test_handles_empty_tracks(self, tmp_path):
        path = tmp_path / "tracks.json"
        path.write_text(json.dumps({"tracks": {}, "next_track_id": 0}))
        df = _load_tracks_json(path)
        assert len(df) == 0
        assert {"z", "y", "x", "timepoint", "track_id", "volume_um3"}.issubset(df.columns)

    def test_volume_um3_scales_voxel_count(self, tmp_path):
        """``area`` stays a raw voxel count; ``volume_um3`` is area x voxel volume."""
        pos = np.zeros((1, 1, 3), dtype=float)
        path = _write_tracks_json(tmp_path / "tracks.json", pos)  # helper writes area=100
        df = _load_tracks_json(path, voxel_zyx=(0.4, 0.108, 0.108))
        assert df["area"].iloc[0] == pytest.approx(100.0)
        assert df["volume_um3"].iloc[0] == pytest.approx(100.0 * 0.4 * 0.108 * 0.108)


@pytest.mark.unit
class TestResolveTracksJson:
    def test_passes_through_a_file(self, tmp_path):
        f = tmp_path / "tracking_data.json"
        f.write_text("{}")
        assert _resolve_tracks_json(f) == f

    def test_finds_json_in_scene_directory(self, tmp_path):
        """A scene output directory resolves to its tracking_data.json.

        Regression for the [Errno 13] Permission denied crash where the
        scene folder was opened as a file.
        """
        scene = tmp_path / "FixedOffsetCorrected_3d_flows_tracked" / "spheroid_S0"
        scene.mkdir(parents=True)
        json_path = scene / "tracking_data.json"
        json_path.write_text("{}")
        assert _resolve_tracks_json(scene) == json_path

    def test_prefers_filtered_variant(self, tmp_path):
        (tmp_path / "tracking_data.json").write_text("{}")
        filtered = tmp_path / "tracking_data_filtered.json"
        filtered.write_text("{}")
        assert _resolve_tracks_json(tmp_path) == filtered

    def test_finds_nested_json_from_stage_root(self, tmp_path):
        scene = tmp_path / "masks_tracked" / "scene_S0"
        scene.mkdir(parents=True)
        json_path = scene / "tracking_data.json"
        json_path.write_text("{}")
        assert _resolve_tracks_json(tmp_path) == json_path

    def test_directory_without_json_returns_dir(self, tmp_path):
        assert _resolve_tracks_json(tmp_path) == tmp_path


@pytest.mark.unit
class TestDiscoverTrackingJson:
    def _make_scene(self, tracked, masks, scene, filtered=False):
        leaf = tracked / masks / scene
        leaf.mkdir(parents=True)
        (leaf / "tracking_data.json").write_text("{}")
        if filtered:
            (leaf / "tracking_data_filtered.json").write_text("{}")
        return leaf

    def test_missing_root_returns_none(self, tmp_path):
        assert _discover_tracking_json(tmp_path / "nope") is None

    def test_finds_nested_scene_json(self, tmp_path):
        tracked = tmp_path / "tracked"
        leaf = self._make_scene(tracked, "Crop_3d_flows_tracked", "spheroid_S0")
        assert _discover_tracking_json(tracked) == leaf / "tracking_data.json"

    def test_prefers_filtered_variant(self, tmp_path):
        tracked = tmp_path / "tracked"
        leaf = self._make_scene(tracked, "masks_tracked", "scene_S0", filtered=True)
        assert _discover_tracking_json(tracked) == leaf / "tracking_data_filtered.json"

    def test_empty_returns_none(self, tmp_path):
        tracked = tmp_path / "tracked"
        tracked.mkdir()
        assert _discover_tracking_json(tracked) is None


@pytest.mark.unit
class TestValidateInputsAutoDetect:
    def test_blank_with_discoverable_json_is_valid(self, tmp_path):
        tracked = tmp_path / "tracked" / "masks_tracked" / "scene_S0"
        tracked.mkdir(parents=True)
        (tracked / "tracking_data.json").write_text("{}")
        plugin = SpheroidFluidizationPlugin()
        err = plugin.validate_inputs({"tracks_json": ""}, {"tracked": tmp_path / "tracked"})
        assert err is None

    def test_blank_without_tracked_returns_error(self, tmp_path):
        plugin = SpheroidFluidizationPlugin()
        err = plugin.validate_inputs({"tracks_json": ""}, {"tracked": tmp_path / "tracked"})
        assert err is not None
        assert "auto-detected" in err

    def test_explicit_path_is_valid(self):
        plugin = SpheroidFluidizationPlugin()
        assert plugin.validate_inputs({"tracks_json": "/some/path.json"}, {}) is None

    def test_widget_seeds_discovered_tracks_json(self, tmp_path):
        tracked = tmp_path / "tracked" / "masks_tracked" / "scene_S0"
        tracked.mkdir(parents=True)
        (tracked / "tracking_data.json").write_text("{}")
        widgets = {w.key: w for w in SpheroidFluidizationPlugin().get_widgets_for_render(tmp_path)}
        w = widgets["tracks_json"]
        # Selectbox of project-relative discovered paths, defaulting to the file.
        rel = str(Path("tracked") / "masks_tracked" / "scene_S0" / "tracking_data.json")
        assert w.widget_type == "selectbox"
        assert w.default == rel
        assert rel in w.options


@pytest.mark.unit
class TestCoercePositiveFloat:
    def test_valid(self):
        assert _coerce_positive_float("0.108") == pytest.approx(0.108)

    @pytest.mark.parametrize("bad", [None, "", "abc", "0", "-1", "0.0"])
    def test_invalid_or_nonpositive_returns_none(self, bad):
        assert _coerce_positive_float(bad) is None


@pytest.mark.unit
class TestCsvSeedOverrides:
    def test_voxel_xy_seeds_both_x_and_y(self):
        overrides = _csv_seed_overrides({"voxel_size_xy_um": "0.108", "voxel_size_z_um": "0.4"})
        assert overrides["voxel_size_x"] == pytest.approx(0.108)
        assert overrides["voxel_size_y"] == pytest.approx(0.108)
        assert overrides["voxel_size_z"] == pytest.approx(0.4)

    def test_ui_voxel_keys_are_read(self):
        """The UI persists spacing under ``voxel_xy_um`` / ``voxel_z_um``."""
        overrides = _csv_seed_overrides({"voxel_xy_um": "0.145", "voxel_z_um": "0.5"})
        assert overrides["voxel_size_x"] == pytest.approx(0.145)
        assert overrides["voxel_size_y"] == pytest.approx(0.145)
        assert overrides["voxel_size_z"] == pytest.approx(0.5)

    def test_ui_voxel_keys_take_precedence_over_schema_keys(self):
        overrides = _csv_seed_overrides({"voxel_xy_um": "0.145", "voxel_size_xy_um": "0.108", "voxel_z_um": "0.5"})
        assert overrides["voxel_size_x"] == pytest.approx(0.145)
        assert overrides["voxel_size_z"] == pytest.approx(0.5)

    def test_frame_interval_ms_converted_to_min(self):
        overrides = _csv_seed_overrides({"time_interval_ms": "300000"})
        assert overrides["frame_interval_min"] == pytest.approx(5.0)

    def test_explicit_minutes_key_preferred(self):
        overrides = _csv_seed_overrides({"frame_interval_min": "5", "time_interval_ms": "999"})
        assert overrides["frame_interval_min"] == pytest.approx(5.0)

    def test_missing_keys_yield_no_overrides(self):
        assert _csv_seed_overrides({"unrelated": "1"}) == {}


@pytest.mark.unit
class TestFindProcessingParamsCsv:
    def test_prefers_configs_dir(self, tmp_path):
        configs = tmp_path / "configs"
        configs.mkdir()
        target = configs / "processing_parameters.csv"
        target.write_text("Parameter,Value,Stage,Description\n")
        (tmp_path / "processing_parameters.csv").write_text("Parameter,Value,Stage,Description\n")
        assert _find_processing_params_csv(tmp_path) == target

    def test_falls_back_to_root(self, tmp_path):
        target = tmp_path / "processing_parameters.csv"
        target.write_text("Parameter,Value,Stage,Description\n")
        assert _find_processing_params_csv(tmp_path) == target

    def test_missing_returns_none(self, tmp_path):
        assert _find_processing_params_csv(tmp_path) is None


@pytest.mark.unit
class TestVoxelAutoSeedWidgets:
    def _write_csv(self, path, rows):
        import pandas as pd

        pd.DataFrame(
            [{"Parameter": k, "Value": v, "Stage": "input", "Description": ""} for k, v in rows.items()]
        ).to_csv(path, index=False)

    def test_widgets_seeded_from_csv(self, tmp_path):
        configs = tmp_path / "configs"
        configs.mkdir()
        self._write_csv(
            configs / "processing_parameters.csv",
            {"voxel_size_xy_um": "0.108", "voxel_size_z_um": "0.4", "time_interval_ms": "300000"},
        )
        widgets = {w.key: w for w in SpheroidFluidizationPlugin().get_widgets_for_render(tmp_path)}
        assert widgets["voxel_size_x"].default == pytest.approx(0.108)
        assert widgets["voxel_size_y"].default == pytest.approx(0.108)
        assert widgets["voxel_size_z"].default == pytest.approx(0.4)
        assert widgets["frame_interval_min"].default == pytest.approx(5.0)

    def test_defaults_unchanged_without_csv(self, tmp_path):
        widgets = {w.key: w for w in SpheroidFluidizationPlugin().get_widgets_for_render(tmp_path)}
        assert widgets["voxel_size_x"].default == pytest.approx(1.0)
        assert widgets["frame_interval_min"].default == pytest.approx(1.0)

    def test_no_project_root_returns_defaults(self):
        widgets = {w.key: w for w in SpheroidFluidizationPlugin().get_widgets_for_render(None)}
        assert widgets["voxel_size_z"].default == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Drift removal and spherical decomposition
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRemoveRigidBodyMotion:
    def test_per_frame_mean_is_zero(self):
        rng = np.random.default_rng(0)
        n = 50
        T = 5
        rows = []
        for t in range(T):
            for i in range(n):
                rows.append(
                    {
                        "timepoint": t,
                        "track_id": i,
                        "z": rng.uniform(-5, 5) + 100.0 * t,  # uniform drift
                        "y": rng.uniform(-5, 5),
                        "x": rng.uniform(-5, 5),
                    }
                )
        import pandas as pd

        df = pd.DataFrame(rows)
        out = _remove_rigid_body_motion(df)
        for t in range(T):
            sub = out[out["timepoint"] == t]
            assert sub[["z_corr", "y_corr", "x_corr"]].mean().abs().max() < 1e-9

    def test_handles_empty_df(self):
        import pandas as pd

        df = pd.DataFrame(columns=["timepoint", "track_id", "z", "y", "x"])
        out = _remove_rigid_body_motion(df)
        assert {"z_corr", "y_corr", "x_corr"}.issubset(out.columns)
        assert len(out) == 0


@pytest.mark.unit
class TestSphericalDecompose:
    def test_radial_unit_vector_normalised(self):
        import pandas as pd

        df = pd.DataFrame(
            {
                "timepoint": [0, 0, 0],
                "track_id": [0, 1, 2],
                "z_corr": [1.0, 0.0, -2.0],
                "y_corr": [0.0, 3.0, 0.0],
                "x_corr": [0.0, 0.0, 0.0],
            }
        )
        out = _spherical_decompose(df, center=np.array([0.0, 0.0, 0.0]))
        assert (out["r"] > 0).all()
        norms = np.linalg.norm(out[["erz", "ery", "erx"]].values, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-9)


# ---------------------------------------------------------------------------
# Tensor builder
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestBuildPositionTensor:
    def test_pivot_dense_with_mask(self):
        import pandas as pd

        df = pd.DataFrame(
            {
                "timepoint": [0, 1, 2, 0, 2],
                "track_id": [0, 0, 0, 1, 1],
                "z_corr": [0.0, 1.0, 2.0, 10.0, 12.0],
                "y_corr": [0.0, 0.0, 0.0, 0.0, 0.0],
                "x_corr": [0.0, 0.0, 0.0, 0.0, 0.0],
            }
        )
        times, tids, pos, mask = _build_position_tensor(df)
        assert times.tolist() == [0, 1, 2]
        assert tids.tolist() == [0, 1]
        assert pos.shape == (3, 2, 3)
        assert mask.tolist() == [[True, True], [True, False], [True, True]]
        assert pos[0, 0, 0] == 0.0
        assert pos[2, 1, 0] == 12.0
        assert np.isnan(pos[1, 1, 0])

    def test_empty_df(self):
        import pandas as pd

        df = pd.DataFrame(columns=["timepoint", "track_id", "z_corr", "y_corr", "x_corr"])
        times, tids, pos, mask = _build_position_tensor(df)
        assert times.size == 0
        assert tids.size == 0
        assert pos.shape == (0, 0, 3)
        assert mask.shape == (0, 0)


# ---------------------------------------------------------------------------
# Velocity computation
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestComputeVelocities:
    def test_constant_velocity_recovered(self):
        import pandas as pd

        T = 8
        rows = []
        for t in range(T):
            rows.append(
                {
                    "timepoint": t,
                    "track_id": 0,
                    "z_corr": 0.0,
                    "y_corr": 0.0,
                    "x_corr": float(t) * 2.0,
                    "erz": 0.0,
                    "ery": 0.0,
                    "erx": 1.0,
                }
            )
        df = pd.DataFrame(rows)
        out = _compute_velocities(df, dt=1.0)
        # Centred difference at interior points: vx = ((t+1) - (t-1)) / 2 * 2 = 2.0
        assert np.allclose(out["vx"].iloc[1:-1].values, 2.0)
        assert np.allclose(out["v"].iloc[1:-1].values, 2.0)

    def test_frame_interval_scales_to_um_per_min(self):
        """dt = minutes/frame divides displacement so v is in um/min."""
        import pandas as pd

        T = 8
        rows = [
            {
                "timepoint": t,
                "track_id": 0,
                "z_corr": 0.0,
                "y_corr": 0.0,
                "x_corr": float(t) * 2.0,
                "erz": 0.0,
                "ery": 0.0,
                "erx": 1.0,
            }
            for t in range(T)
        ]
        df = pd.DataFrame(rows)
        # 2 um/frame at a 5 min/frame interval -> 0.4 um/min.
        out = _compute_velocities(df, dt=5.0)
        assert np.allclose(out["vx"].iloc[1:-1].values, 0.4)
        assert np.allclose(out["v"].iloc[1:-1].values, 0.4)


# ---------------------------------------------------------------------------
# kNN
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestKnnIndices:
    def test_known_neighbours(self):
        X = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        idx, d2 = _knn_indices(X, k=2, xp=np)
        assert idx.shape == (3, 2)
        # Nearest of point 0 is point 1 (d=1), then point 2 (d=3).
        assert idx[0].tolist() == [1, 2]
        assert d2[0].tolist() == [1.0, 9.0]

    def test_singleton(self):
        X = np.array([[0.0, 0.0, 0.0]])
        idx, d2 = _knn_indices(X, k=2, xp=np)
        assert idx.shape == (1, 0)
        assert d2.shape == (1, 0)


# ---------------------------------------------------------------------------
# MSD
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMSDStaticCluster:
    def test_msd_zero_for_static(self):
        pos = _static_positions(T=10, N=20)
        mask = np.ones(pos.shape[:2], dtype=bool)
        lags = np.array([1, 2, 5])
        out = _msd_curve(pos, mask, lags, np)
        assert np.allclose(out, 0.0)


@pytest.mark.unit
class TestMSDBallistic:
    def test_msd_slope_about_two(self):
        pos = _ballistic_positions(T=40, N=30, vel=1.0)
        mask = np.ones(pos.shape[:2], dtype=bool)
        lags = _logspace_lags(20, n=10)
        msd = _msd_curve(pos, mask, lags, np)
        slope, _ = _robust_polyfit_loglog(lags.astype(float), msd)
        assert slope == pytest.approx(2.0, abs=0.05)


@pytest.mark.unit
class TestMSDRandomWalk:
    def test_msd_slope_about_one(self):
        pos = _random_walk_positions(T=200, N=200, step=1.0)
        mask = np.ones(pos.shape[:2], dtype=bool)
        lags = _logspace_lags(80, n=15)
        msd = _msd_curve(pos, mask, lags, np)
        slope, _ = _robust_polyfit_loglog(lags.astype(float), msd)
        assert slope == pytest.approx(1.0, abs=0.1)


@pytest.mark.unit
class TestMSDCageRelativeStaticNeighbours:
    def test_cage_relative_zero_for_static(self):
        pos = _static_positions(T=10, N=20)
        mask = np.ones(pos.shape[:2], dtype=bool)
        nbr_idx, nbr_valid = _build_neighbour_tensor(pos, mask, k=4, xp=np)
        lags = np.array([1, 2, 5])
        out = _msd_curve(pos, mask, lags, np, nbr_idx=nbr_idx, nbr_valid=nbr_valid)
        assert np.allclose(out, 0.0)


# ---------------------------------------------------------------------------
# Non-Gaussian parameter
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestNonGaussianParameter:
    def test_random_walk_alpha2_near_zero(self):
        pos = _random_walk_positions(T=300, N=300, step=1.0)
        mask = np.ones(pos.shape[:2], dtype=bool)
        out = _non_gaussian_curve(pos, mask, np.array([1, 5, 10]))
        for v in out.values():
            # Pure Gaussian increments are slightly off because dr^2 sums 3
            # gaussians; test allows generous tolerance for finite samples.
            assert -0.1 <= v <= 0.1


# ---------------------------------------------------------------------------
# Velocity autocorrelation
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestVelocityAutocorr:
    def test_constant_velocity_vac_one(self):
        T, N = 10, 5
        vel = np.ones((T, N, 3), dtype=float)
        mask = np.ones((T, N), dtype=bool)
        lags, out = _vac_curve(vel, mask, max_lag=4)
        assert lags.tolist() == [0, 1, 2, 3, 4]
        assert np.allclose(out, 1.0)

    def test_zero_velocity_vac_nan(self):
        vel = np.zeros((6, 4, 3), dtype=float)
        mask = np.ones((6, 4), dtype=bool)
        _, out = _vac_curve(vel, mask, max_lag=2)
        assert np.all(np.isnan(out))

    def test_growing_speed_stays_bounded_by_one(self):
        """Accelerating but perfectly-aligned motion must give |C_v| <= 1.

        A plain <|v(t)|^2> denominator would push C_v(tau) above 1 here (the
        lagged origin is faster); the Cauchy-Schwarz normalisation prevents it.
        """
        T = 10
        vel = np.zeros((T, 1, 3), dtype=float)
        vel[:, 0, 2] = np.arange(1, T + 1, dtype=float)  # speed grows: 1..T, +x
        mask = np.ones((T, 1), dtype=bool)
        _, out = _vac_curve(vel, mask, max_lag=5)
        finite = out[np.isfinite(out)]
        assert np.all(finite <= 1.0 + 1e-9)
        assert out[0] == pytest.approx(1.0)
        # Aligned motion stays strongly positive (near, but not above, 1).
        assert out[1] > 0.9


# ---------------------------------------------------------------------------
# Polarization
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPolarization:
    def test_coherent_flow_one(self):
        T, N = 4, 10
        vel = np.zeros((T, N, 3), dtype=float)
        vel[..., 2] = 1.0  # all moving +x
        mask = np.ones((T, N), dtype=bool)
        out = _polarization_per_time(vel, mask, np)
        assert np.allclose(out, 1.0)

    def test_isotropic_zero(self):
        rng = np.random.default_rng(2)
        T, N = 1, 5000
        v = rng.normal(size=(T, N, 3))
        mask = np.ones((T, N), dtype=bool)
        out = _polarization_per_time(v, mask, np)
        # Random vectors should produce small polarization scaling as 1/sqrt(N).
        assert abs(out[0]) < 0.05

    def test_partial_movers_normalises_by_present_count(self):
        """Polarization denominator is the count of *moving* cells.

        Five of ten cells move coherently in +x and the other five sit
        still. Under the v2 fix, the denominator is the moving-cell count
        (i.e. the size of the ``speed > 0`` subset), so partial coherent
        motion gives P = 1 rather than 0.5.
        """
        T, N = 1, 10
        vel = np.zeros((T, N, 3), dtype=float)
        # Half of the cells have velocity zero (static); the other half move
        # coherently in +x. With the corrected denominator (movers only),
        # polarization should be 1, not 0.5.
        vel[0, :5, 2] = 1.0
        mask = np.ones((T, N), dtype=bool)
        out = _polarization_per_time(vel, mask, np)
        assert out[0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Spatial velocity correlation
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSpatialVelocityCorrelation:
    def test_uniform_flow_correlation_near_one(self):
        T, N = 1, 30
        rng = np.random.default_rng(11)
        pos = rng.uniform(0, 10, size=(T, N, 3))
        vel = np.zeros((T, N, 3), dtype=float)
        vel[..., 2] = 1.0  # uniform +x
        mask = np.ones((T, N), dtype=bool)
        bins = np.linspace(0, 20, 11)
        out = _spatial_velocity_correlation_per_time(pos, vel, mask, bins, np)
        finite = out[np.isfinite(out)]
        assert finite.size > 0
        assert np.allclose(finite, 1.0)


# ---------------------------------------------------------------------------
# T1 rate
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestT1Rate:
    def test_zero_for_static(self):
        pos = _static_positions(T=5, N=20)
        mask = np.ones(pos.shape[:2], dtype=bool)
        nbr_idx, nbr_valid = _build_neighbour_tensor(pos, mask, k=4, xp=np)
        out = _t1_rate_per_time(nbr_idx, nbr_valid, mask, np)
        assert np.allclose(out, 0.0)

    def test_swap_event_spikes(self):
        """Single-cell swap between two well-separated clusters.

        Frames 0-2: cells 0..4 occupy cluster A (x in [0,4]); cells 5..9
        occupy cluster B (x in [100,104]). At frame 3 cell 0 and cell 5
        exchange physical positions. Their k-NN neighbour set therefore
        flips entirely (cluster-mates change), and the encoded edge graph
        loses 8 edges and gains 8 edges (symmetric difference = 16, divided
        by N=10 cells gives a rate of 1.6).
        """
        T = 6
        N = 10
        pos = np.zeros((T, N, 3), dtype=float)
        a_pos = np.stack([np.zeros(5), np.zeros(5), np.arange(5, dtype=float)], axis=1)
        b_pos = np.stack([np.zeros(5), np.zeros(5), np.arange(5, dtype=float) + 100.0], axis=1)
        for t in range(3):
            pos[t, 0:5] = a_pos
            pos[t, 5:10] = b_pos
        for t in range(3, T):
            # Cell 0 moves to where cell 5 was; cell 5 moves to where cell 0 was.
            pos[t, 0] = b_pos[0]
            pos[t, 5] = a_pos[0]
            # All other cells stay in place.
            pos[t, 1:5] = a_pos[1:]
            pos[t, 6:10] = b_pos[1:]
        mask = np.ones(pos.shape[:2], dtype=bool)
        nbr_idx, nbr_valid = _build_neighbour_tensor(pos, mask, k=4, xp=np)
        out = _t1_rate_per_time(nbr_idx, nbr_valid, mask, np)
        # No rearrangement before the swap...
        assert out[0] == pytest.approx(0.0)
        assert out[1] == pytest.approx(0.0)
        # ...spike at the swap frame...
        assert out[2] > 1.0
        # ...zero again afterwards.
        assert out[3] == pytest.approx(0.0)
        assert out[4] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Q and chi4
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestQandChi4:
    def test_q_one_for_static(self):
        pos = _static_positions(T=5, N=10)
        mask = np.ones(pos.shape[:2], dtype=bool)
        Q, _ = _q_chi4_curves(pos, mask, a=1.0, lags=np.array([1, 2]))
        assert Q[1] == pytest.approx(1.0)
        assert Q[2] == pytest.approx(1.0)

    def test_q_zero_for_large_displacements(self):
        pos = _ballistic_positions(T=10, N=10, vel=10.0)
        mask = np.ones(pos.shape[:2], dtype=bool)
        Q, Chi4 = _q_chi4_curves(pos, mask, a=0.5, lags=np.array([1, 5]))
        assert Q[1] == pytest.approx(0.0)
        assert Q[5] == pytest.approx(0.0)
        # When all q are identical (0 or 1), chi4 = 0.
        assert Chi4[1] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Cell shape index
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCellShapeMetrics:
    def test_voxel_size_propagates_to_volume(self):
        # Single 3x3x3 cube of label 1; volume = 27 voxels.
        lbl = np.zeros((5, 5, 5), dtype=np.int32)
        lbl[1:4, 1:4, 1:4] = 1
        df = _cell_shape_metrics_from_labels(lbl, voxel_size=(2.0, 0.5, 0.5))
        assert len(df) == 1
        # 27 voxels * (2.0 * 0.5 * 0.5) = 13.5
        assert df["volume"].iloc[0] == pytest.approx(13.5)
        assert df["surface_area"].iloc[0] > 0
        assert df["shape_index"].iloc[0] > 0


# ---------------------------------------------------------------------------
# End-to-end pipeline (integration via _run_fluidization_analysis)
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestEndToEndAnalysis:
    def _run(self, pos, tmp_path, **overrides):
        path = _write_tracks_json(tmp_path / "tracks.json", pos)
        tables = tmp_path / "tables"
        meta = tmp_path / "meta"
        tables.mkdir()
        meta.mkdir()
        params = {
            "tracks_path": path,
            "nuclei_dir": None,
            "nuclei_template": None,
            "cells_dir": None,
            "cells_template": None,
            "t_start": 0,
            "t_end": None,
            "k_neighbors": 6,
            "a_fraction": 0.3,
            "voxel_zyx": (1.0, 1.0, 1.0),
            "tables_dir": tables,
            "metadata_dir": meta,
            "xp": np,
            # Synthetic fixtures aren't spherical; disable outlier filter.
            "max_off_sphere": 0.0,
        }
        params.update(overrides)
        return _run_fluidization_analysis(**params)

    def test_static_fixture_produces_finite_summary(self, tmp_path):
        pos = _static_positions(T=10, N=20)
        out = self._run(pos, tmp_path)
        s = out["summary"]
        assert s["timepoints_analyzed"] == 10
        assert s["total_tracks"] == 20

    def test_ballistic_alpha_about_two(self, tmp_path):
        pos = _ballistic_positions(T=40, N=30, vel=1.0)
        out = self._run(pos, tmp_path)
        assert out["summary"]["alpha_from_MSD"] == pytest.approx(2.0, abs=0.1)

    def test_random_walk_alpha_about_one(self, tmp_path):
        pos = _random_walk_positions(T=120, N=120, step=1.0)
        out = self._run(pos, tmp_path)
        assert out["summary"]["alpha_from_MSD"] == pytest.approx(1.0, abs=0.15)

    def test_frame_interval_units_and_scaling(self, tmp_path):
        """Velocity scales 1/dt while persistence_length stays physical (um)."""
        pos = _ballistic_positions(T=40, N=30, vel=1.0)
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        dir_a.mkdir()
        dir_b.mkdir()
        base = self._run(pos, dir_a, frame_interval_min=1.0)
        scaled = self._run(pos, dir_b, frame_interval_min=5.0)

        # Velocities are always um/min: positions are scaled to um and divided
        # by dt (= frame_interval_min, in minutes), including the 1-minute case.
        assert base["summary"]["velocity_units"] == "um/min"
        assert base["summary"]["time_units"] == "min"
        assert scaled["summary"]["velocity_units"] == "um/min"
        assert scaled["summary"]["time_units"] == "min"

        # Speed is divided by dt: 5 min/frame -> 1/5 the um/min value.
        assert scaled["summary"]["mean_speed"] == pytest.approx(base["summary"]["mean_speed"] / 5.0, rel=1e-6)
        # Persistence length is a physical distance: invariant to the interval.
        if np.isfinite(base["summary"]["persistence_length"]):
            assert scaled["summary"]["persistence_length"] == pytest.approx(
                base["summary"]["persistence_length"], rel=1e-6
            )

    def test_rotation_tangential_dominates_radial(self, tmp_path):
        """For rigid rotation the tangential velocity should exceed radial.

        Polarization (mean unit-velocity vector) does NOT spike for rigid
        rotation because tangential vectors cancel by symmetry; the right
        signature is vt >> vr.
        """
        pos = _rotating_positions(T=40, N=60, omega=0.1)
        path = _write_tracks_json(tmp_path / "tracks.json", pos)
        tables = tmp_path / "tables"
        meta = tmp_path / "meta"
        tables.mkdir()
        meta.mkdir()
        _ = _run_fluidization_analysis(
            tracks_path=path,
            nuclei_dir=None,
            nuclei_template=None,
            cells_dir=None,
            cells_template=None,
            t_start=0,
            t_end=None,
            k_neighbors=6,
            a_fraction=0.3,
            voxel_zyx=(1.0, 1.0, 1.0),
            tables_dir=tables,
            metadata_dir=meta,
            xp=np,
            max_off_sphere=0.0,
        )
        import pandas as pd

        tracks_csv = tables / "tracks_corrected_with_velocities.csv"
        df = pd.read_csv(tracks_csv)
        # Drop boundary rows where centred-difference velocity is undefined
        # (vt may be 0 there).
        mid = df[(df["timepoint"] > 0) & (df["timepoint"] < 39)]
        assert mid["vt"].mean() > mid["vr"].abs().mean() * 5

    def test_voxel_scaling_changes_msd(self, tmp_path):
        pos = _ballistic_positions(T=20, N=10, vel=1.0)
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        out_unit = self._run(pos, tmp_path / "a", voxel_zyx=(1.0, 1.0, 1.0))
        out_scaled = self._run(pos, tmp_path / "b", voxel_zyx=(1.0, 1.0, 2.0))
        m_u = out_unit["msd_vals"]
        m_s = out_scaled["msd_vals"]
        # Doubling x-scale quadruples the x-component of ballistic MSD.
        # The x-component contributes a fraction of total MSD set by the
        # ballistic velocity distribution (isotropic Gaussian in this
        # fixture), so MSD ratio sits between 1 (z, y unchanged) and 4
        # (x quadrupled). Assert it lies in (1.5, 4.0).
        ratio = m_s[m_u > 0] / m_u[m_u > 0]
        assert (ratio > 1.5).all() and (ratio <= 4.0 + 1e-6).all()


# ---------------------------------------------------------------------------
# Plugin run() smoke test
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestPluginRunSmoke:
    def test_plugin_run_completes_with_csv_only(self, tmp_path):
        pos = _ballistic_positions(T=20, N=15, vel=1.0)
        json_path = _write_tracks_json(tmp_path / "tracks.json", pos)
        plugin = SpheroidFluidizationPlugin()
        params = {
            "tracks_json": str(json_path),
            "nuclei_dir": "",
            "nuclei_template": "",
            "cells_dir": "",
            "cells_template": "",
            "t_start": 0,
            "t_end": 0,  # 0 => all
            "voxel_size_z": 1.0,
            "voxel_size_y": 1.0,
            "voxel_size_x": 1.0,
            "k_neighbors": 6,
            "a_fraction": 0.3,
            "use_gpu": "off",
            "output_mode": "CSV Only",
            "figure_dpi": "72",
        }
        result = plugin.run(params, project_root=tmp_path, input_images={})
        assert result.success, result.error_message
        assert "tracks_csv" in result.output_paths
        assert "summary_json" in result.output_paths
        assert Path(result.output_paths["summary_json"]).exists()
        assert result.summary["backend"] == "numpy"
        assert result.summary["alpha_from_MSD"] == pytest.approx(2.0, abs=0.1)


# ---------------------------------------------------------------------------
# CPU vs GPU parity
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUPY, reason="CuPy not installed")
class TestBackendParity:
    def test_msd_matches_cpu(self):
        import cupy as cp

        pos = _random_walk_positions(T=40, N=40, step=1.0)
        mask = np.ones(pos.shape[:2], dtype=bool)
        lags = _logspace_lags(20, n=10)
        cpu = _msd_curve(pos, mask, lags, np)
        gpu = _msd_curve(cp.asarray(pos), cp.asarray(mask), lags, cp)
        assert np.allclose(cpu, gpu, rtol=1e-6, atol=1e-9, equal_nan=True)

    def test_polarization_matches_cpu(self):
        import cupy as cp

        rng = np.random.default_rng(0)
        T, N = 8, 30
        vel = rng.normal(size=(T, N, 3))
        mask = np.ones((T, N), dtype=bool)
        cpu = _polarization_per_time(vel, mask, np)
        gpu = _polarization_per_time(cp.asarray(vel), cp.asarray(mask), cp)
        assert np.allclose(cpu, gpu, rtol=1e-6, atol=1e-9, equal_nan=True)


# ---------------------------------------------------------------------------
# Tests for new metric kernels (added in v3.0.0)
# ---------------------------------------------------------------------------

# Intentional mid-file imports: the symbols below were introduced in the
# v3.0.0 metric expansion and are grouped here next to their tests so the
# version boundary stays visible. The trailing noqa directive on each
# import line suppresses the top-of-file import lint.
from bfs2.plugins._fluidization_kernels import (  # noqa: E402
    P0_3D_THRESHOLD,
    cell_axes_from_label,
    crossing_lag,
    d_eff_from_msd,
    fs_curve,
    g4_curve_and_xi,
    local_density_per_time,
    neighbour_survival_curve,
    nematic_order_from_axes,
    pair_correlation_per_time,
    persistence_from_vac,
    shape_index_summary,
    steinhardt_ql_per_cell,
    tau_cage_from_msd,
    van_hove_histogram,
    velocity_gradient_per_cell,
)
from bfs2.plugins._fluidization_metrics_registry import (  # noqa: E402
    METRIC_DEFINITIONS,
    REFERENCES,
)
from bfs2.plugins.plugin_spheroid_fluidization import (  # noqa: E402
    _build_neighbour_tensor as _bnt,
)


@pytest.mark.unit
class TestFsCurve:
    def test_fs_zero_at_lag_zero_excluded(self):
        # Static cluster: F_s should equal 1 at every lag (no displacement -> cos(0) = 1).
        pos = _static_positions(T=10, N=20)
        mask = np.ones(pos.shape[:2], dtype=bool)
        out = fs_curve(pos, mask, np.array([1, 3, 5]), q_star=1.0, xp=np)
        assert np.allclose(out, 1.0)

    def test_fs_decays_for_random_walk(self):
        # 3D Brownian: F_s(q, t) = exp(-q^2 * t / 6) with step variance = 1.
        # q* = 2*pi / 10 gives F_s(1) ~ 0.94 and F_s(50) ~ 0.04.
        pos = _random_walk_positions(T=80, N=200, step=1.0)
        mask = np.ones(pos.shape[:2], dtype=bool)
        out = fs_curve(pos, mask, np.array([1, 5, 20, 50]), q_star=2 * np.pi / 10.0, xp=np)
        assert out[0] > 0.7
        assert out[-1] < 0.3
        assert out[0] > out[-1]


@pytest.mark.unit
class TestCrossingLag:
    def test_linear_interpolation(self):
        lags = np.array([1.0, 2.0, 3.0, 4.0])
        vals = np.array([1.0, 0.5, 0.4, 0.1])
        # Threshold 0.45 falls between idx 1 (0.5) and idx 2 (0.4): interp at lag 2.5.
        assert crossing_lag(lags, vals, 0.45) == pytest.approx(2.5)

    def test_no_crossing_returns_nan(self):
        out = crossing_lag(np.array([1.0, 2.0]), np.array([0.9, 0.8]), 0.5)
        assert np.isnan(out)

    def test_immediate_crossing(self):
        # First sample is already below.
        out = crossing_lag(np.array([1.0, 2.0]), np.array([0.1, 0.05]), 0.5)
        assert out == pytest.approx(1.0)


@pytest.mark.unit
class TestVanHove:
    def test_static_concentrated_at_zero(self):
        pos = _static_positions(T=10, N=30)
        mask = np.ones(pos.shape[:2], dtype=bool)
        bins = np.linspace(0, 5, 11)
        counts = van_hove_histogram(pos, mask, lag=1, bins=bins)
        # All mass in the first bin.
        assert counts[0] > 0
        assert counts[1:].sum() == 0


@pytest.mark.unit
class TestG4AndXi:
    def test_g4_static_returns_zero_pair_products(self):
        # Static => no rearrangement => Theta(a - 0) = 1 for all => delta q = 0 => G4 = 0.
        pos = _static_positions(T=8, N=30)
        mask = np.ones(pos.shape[:2], dtype=bool)
        bins = np.linspace(0, 10, 11)
        g4, xi4 = g4_curve_and_xi(pos, mask, lag=2, a=1.0, bins=bins, xp=np)
        finite = g4[np.isfinite(g4)]
        assert finite.size > 0
        assert np.allclose(finite, 0.0, atol=1e-9)
        assert np.isnan(xi4)


@pytest.mark.unit
class TestDEffFromMSD:
    def test_diffusive_msd_recovers_d(self):
        # MSD(t) = 6 * D * t with D = 0.5
        lags = np.arange(1, 21, dtype=float)
        msd = 6.0 * 0.5 * lags
        D = d_eff_from_msd(lags, msd, tau_cage=1.0)
        assert D == pytest.approx(0.5, rel=0.01)

    def test_returns_nan_when_negative_slope(self):
        lags = np.arange(1, 11, dtype=float)
        msd = -lags
        assert np.isnan(d_eff_from_msd(lags, msd, tau_cage=float("nan")))


@pytest.mark.unit
class TestTauCageFromMSD:
    def test_pure_ballistic_no_cage(self):
        # MSD(t) ~ t^2, slope = 2 always -> never drops below 1.5.
        lags = np.array([1, 2, 4, 8, 16], dtype=float)
        msd = lags**2
        assert np.isnan(tau_cage_from_msd(lags, msd))

    def test_pure_diffusive_immediately_caged(self):
        lags = np.array([1, 2, 4, 8, 16], dtype=float)
        msd = lags  # slope = 1 in log-log -> below 1.5 immediately
        out = tau_cage_from_msd(lags, msd)
        assert np.isfinite(out)
        assert out <= 4.0


@pytest.mark.unit
class TestPersistenceFromVAC:
    def test_constant_vac_one_gives_full_integral(self):
        lags = np.arange(0, 11, dtype=float)
        vac = np.ones_like(lags)
        tau, L = persistence_from_vac(lags, vac, mean_speed=2.0)
        assert tau == pytest.approx(10.0)
        assert L == pytest.approx(20.0)

    def test_zero_crossing_truncates(self):
        lags = np.arange(0, 6, dtype=float)
        vac = np.array([1.0, 0.5, 0.2, -0.1, -0.2, -0.3])
        # Integration runs over indices 0..2 (vac[3] is the first negative).
        tau, _ = persistence_from_vac(lags, vac, mean_speed=1.0)
        # Trapz integral over (1, 0.5, 0.2): 0.5*(1+0.5) + 0.5*(0.5+0.2) = 0.75 + 0.35 = 1.1
        assert tau == pytest.approx(1.1)


@pytest.mark.unit
class TestPairCorrelation:
    def test_g_of_r_runs_without_error(self):
        pos = _static_positions(T=2, N=30)
        mask = np.ones(pos.shape[:2], dtype=bool)
        bins = np.linspace(0.1, 10, 11)
        g = pair_correlation_per_time(pos, mask, bins, np)
        # Just check it returned a finite curve (no normalization assertion;
        # the bounding-box volume estimate makes absolute g sensitive to
        # cluster shape).
        assert g.shape == (10,)


@pytest.mark.unit
class TestSteinhardtQl:
    def test_random_isotropic_cluster_low_q6(self):
        rng = np.random.default_rng(0)
        T, N = 1, 50
        pos = rng.uniform(-5, 5, size=(T, N, 3))
        mask = np.ones((T, N), dtype=bool)
        nbr_idx, nbr_valid = _bnt(pos, mask, k=8, xp=np)
        q6 = steinhardt_ql_per_cell(pos, mask, nbr_idx, nbr_valid, ell=6, xp=np)
        finite = q6[np.isfinite(q6)]
        assert finite.size > 0
        # Random isotropic should give Q_6 << 0.5.
        assert finite.mean() < 0.4

    def test_returns_per_cell_array_shape(self):
        pos = _static_positions(T=2, N=10)
        mask = np.ones(pos.shape[:2], dtype=bool)
        nbr_idx, nbr_valid = _bnt(pos, mask, k=4, xp=np)
        q4 = steinhardt_ql_per_cell(pos, mask, nbr_idx, nbr_valid, ell=4, xp=np)
        assert q4.shape == (10,)


@pytest.mark.unit
class TestNeighbourSurvival:
    def test_static_survival_one(self):
        pos = _static_positions(T=6, N=20)
        mask = np.ones(pos.shape[:2], dtype=bool)
        nbr_idx, nbr_valid = _bnt(pos, mask, k=4, xp=np)
        out = neighbour_survival_curve(nbr_idx, nbr_valid, mask, np.array([1, 3]), np)
        assert np.allclose(out, 1.0)


@pytest.mark.unit
class TestLocalDensity:
    def test_uniform_cluster_returns_finite(self):
        rng = np.random.default_rng(1)
        T, N = 1, 30
        pos = rng.uniform(0, 10, size=(T, N, 3))
        mask = np.ones((T, N), dtype=bool)
        rho = local_density_per_time(pos, mask, k=4, xp=np)
        assert rho.shape == (N,)
        finite = rho[np.isfinite(rho)]
        assert finite.size > 0
        assert (finite > 0).all()


@pytest.mark.unit
class TestVelocityGradient:
    def test_uniform_extension_recovers_divergence(self):
        # v(r) = epsilon * r => L = epsilon * I => divergence = 3 * epsilon.
        rng = np.random.default_rng(2)
        N = 30
        epsilon = 0.05
        T = 1
        pos = np.zeros((T, N, 3))
        vel = np.zeros((T, N, 3))
        pos[0] = rng.uniform(-5, 5, size=(N, 3))
        vel[0] = epsilon * pos[0]
        mask = np.ones((T, N), dtype=bool)
        nbr_idx, nbr_valid = _bnt(pos, mask, k=8, xp=np)
        out = velocity_gradient_per_cell(pos, vel, mask, nbr_idx, nbr_valid, xp=np)
        div = out["divergence_per_cell"][0]
        finite = div[np.isfinite(div)]
        assert finite.size > 0
        assert np.allclose(finite, 3.0 * epsilon, atol=1e-6)

    def test_pure_rotation_gives_vorticity(self):
        # v(r) = omega x r with omega = (omega_z, 0, 0) (axes are z, y, x).
        # In our axis convention, rotation about z means:
        #   v_y =  omega * x,  v_x = -omega * y, v_z = 0
        # vorticity_z = dv_y/dx - dv_x/dy = omega - (-omega) = 2*omega.
        rng = np.random.default_rng(3)
        N = 30
        omega = 0.1
        T = 1
        pos = np.zeros((T, N, 3))
        vel = np.zeros((T, N, 3))
        pos[0] = rng.uniform(-5, 5, size=(N, 3))
        vel[0, :, 1] = omega * pos[0, :, 2]  # v_y = omega * x
        vel[0, :, 2] = -omega * pos[0, :, 1]  # v_x = -omega * y
        mask = np.ones((T, N), dtype=bool)
        nbr_idx, nbr_valid = _bnt(pos, mask, k=8, xp=np)
        out = velocity_gradient_per_cell(pos, vel, mask, nbr_idx, nbr_valid, xp=np)
        vz = out["vorticity_z_per_cell"][0]
        finite = vz[np.isfinite(vz)]
        assert finite.size > 0
        assert np.allclose(finite, 2.0 * omega, atol=1e-6)
        # Divergence should be ~zero for rigid rotation.
        div = out["divergence_per_cell"][0]
        assert np.allclose(div[np.isfinite(div)], 0.0, atol=1e-6)


@pytest.mark.unit
class TestCellAxesAndNematic:
    def test_cell_axes_returns_normalised_unit_vector(self):
        # 1x1x6 cube along x: long axis = x.
        lbl = np.zeros((10, 10, 10), dtype=np.int32)
        lbl[4:5, 4:5, 2:8] = 1
        u, ar = cell_axes_from_label(lbl, label_id=1, voxel_size=(1.0, 1.0, 1.0))
        assert ar > 1.5
        # |u| ~ 1; dominant component should be x (axis 2).
        assert abs(np.linalg.norm(u) - 1.0) < 1e-6
        assert abs(u[2]) > 0.9

    def test_nematic_order_aligned_axes_high_S(self):
        u = np.tile(np.array([0.0, 0.0, 1.0]), (50, 1))
        S = nematic_order_from_axes(u)
        # Perfectly aligned uniaxial: S = 2/3.
        assert S == pytest.approx(2 / 3, abs=1e-6)

    def test_nematic_order_isotropic_low_S(self):
        rng = np.random.default_rng(4)
        u = rng.normal(size=(2000, 3))
        S = nematic_order_from_axes(u)
        # Random isotropic: S small.
        assert S < 0.1


@pytest.mark.unit
class TestShapeIndexSummary:
    def test_jamming_classification_fluid_when_above(self):
        import pandas as pd

        df = pd.DataFrame(
            {
                "shape_index": [P0_3D_THRESHOLD + 0.1, P0_3D_THRESHOLD + 0.2, P0_3D_THRESHOLD + 0.3],
                "timepoint": [0, 0, 0],
            }
        )
        out = shape_index_summary(df)
        assert out["jamming_classification"] == "fluid"
        assert out["fraction_above_p0"] == pytest.approx(1.0)

    def test_jamming_classification_solid_when_below(self):
        import pandas as pd

        df = pd.DataFrame(
            {
                "shape_index": [P0_3D_THRESHOLD - 0.5, P0_3D_THRESHOLD - 0.3, P0_3D_THRESHOLD - 0.1],
                "timepoint": [0, 0, 0],
            }
        )
        out = shape_index_summary(df)
        assert out["jamming_classification"] == "solid"
        assert out["fraction_above_p0"] == pytest.approx(0.0)

    def test_handles_empty(self):
        out = shape_index_summary(None)
        assert out["jamming_classification"] is None


# ---------------------------------------------------------------------------
# Registry consistency
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMetricRegistry:
    # Pipeline-metadata / derived entries that inherit citations from their parents.
    _NO_CITATION_OK: frozenset[str] = frozenset(
        {
            "timepoint",
            "track_id",
            "z, y, x",
            "z_corr, y_corr, x_corr",
            "r",
            "erz, ery, erx",
            "vz, vy, vx",
            "v",
            "vr",
            "vt",
            "area",
            "volume_um3",
            "voxel_size_zyx_um",
            "backend",
            "median_nn_distance",
            "a_length_for_Q",
            "timepoints_analyzed",
            "total_tracks",
            "metrics_to_compute",
            # Derived scalars whose parent metric carries the citation.
            "alpha_from_MSD",
            "c_from_MSD",
            "tau_alpha_from_Q",
            "persistence_length",
            "vorticity_z_per_cell",
            "shape_index_iqr_per_time",
            "fraction_above_p0",
            "jamming_classification",
            # v3.1 geometry / pipeline-config keys (no canonical citation).
            "sphere_centre_zyx",
            "distance_to_sphere",
            "max_off_sphere_um",
            "drift_removal_mode",
            "reference_track_ids",
            "predictions_csv",
            "reference_classes",
            "vac_min_track_length",
            "use_geodesic",
        }
    )

    @staticmethod
    def _citation_keys(text: str) -> list[str]:
        """Extract citation keys [Word+YYYY] / [WordYYYY], ignoring math brackets."""
        import re

        out: list[str] = []
        for cite in re.findall(r"\[([^\]]+)\]", text):
            for sub in cite.split(","):
                sub = sub.strip()
                # A citation key is alphanumerics, possibly with '+', and
                # contains at least one digit (the year). Bracketed math like
                # ``[r, r+dr]`` or ``[0]`` lacks letters or has only digits.
                if re.fullmatch(r"[A-Za-z][A-Za-z0-9+]*\d{4}", sub):
                    out.append(sub)
        return out

    def test_every_definition_has_citation_or_is_pipeline_metadata(self):
        missing = []
        for k, v in METRIC_DEFINITIONS.items():
            if k in self._NO_CITATION_OK:
                continue
            if not self._citation_keys(v):
                missing.append(k)
        assert not missing, f"Metrics missing citations: {missing}"

    def test_every_citation_key_resolves_to_a_reference(self):
        import re

        ref_keys = set()
        for r in REFERENCES:
            m = re.match(r"\[([^\]]+)\]", r)
            if m:
                ref_keys.add(m.group(1))
        missing = []
        for k, v in METRIC_DEFINITIONS.items():
            for sub in self._citation_keys(v):
                if sub not in ref_keys:
                    missing.append((k, sub))
        assert not missing, f"Citations not in REFERENCES: {missing}"

    def test_plugin_exposes_metric_definitions(self):
        from bfs2.plugins.plugin_spheroid_fluidization import SpheroidFluidizationPlugin

        plugin = SpheroidFluidizationPlugin()
        assert plugin.metric_definitions is METRIC_DEFINITIONS


# ---------------------------------------------------------------------------
# End-to-end integration: every new metric runs without error
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestEndToEndAllNewMetrics:
    def test_pipeline_emits_all_new_summary_keys(self, tmp_path):
        from bfs2.plugins.plugin_spheroid_fluidization import (
            _run_fluidization_analysis,
        )

        pos = _ballistic_positions(T=30, N=30, vel=1.0)
        path = _write_tracks_json(tmp_path / "tracks.json", pos)
        tables = tmp_path / "tables"
        meta = tmp_path / "meta"
        tables.mkdir()
        meta.mkdir()
        out = _run_fluidization_analysis(
            tracks_path=path,
            nuclei_dir=None,
            nuclei_template=None,
            cells_dir=None,
            cells_template=None,
            t_start=0,
            t_end=None,
            k_neighbors=6,
            a_fraction=0.3,
            voxel_zyx=(1.0, 1.0, 1.0),
            tables_dir=tables,
            metadata_dir=meta,
            xp=np,
            max_off_sphere=0.0,
        )
        s = out["summary"]
        # New summary keys present.
        for key in (
            "D_eff",
            "tau_cage",
            "tau_alpha_from_Fs",
            "tau_alpha_from_Q",
            "fs_qstar",
            "persistence_time",
            "persistence_length",
            "mean_speed",
            "mean_divergence",
            "mean_shear_rate",
            "mean_vorticity_magnitude",
            "mean_vorticity_z",
            "mean_local_density",
            "mean_Q4",
            "mean_Q6",
            "p0_threshold",
            "metric_families_computed",
        ):
            assert key in s, f"Missing summary key: {key}"
        # Ballistic fixture: alpha ~ 2, fs decays, D_eff finite.
        assert s["alpha_from_MSD"] == pytest.approx(2.0, abs=0.1)
        # CSVs written.
        assert (tables / "fs_curve.csv").exists()
        assert (tables / "neighbour_survival.csv").exists()
        assert (tables / "g_of_r.csv").exists()


@pytest.mark.unit
class TestDocsConsistency:
    """Catch drift between code (METRIC_DEFINITIONS) and docs."""

    DOCS_PATH = Path(__file__).resolve().parents[1] / "docs" / "plugins" / "spheroid_fluidization_metrics.md"

    def test_docs_file_exists(self):
        assert self.DOCS_PATH.exists(), f"Missing docs file: {self.DOCS_PATH}"

    def test_every_reference_appears_in_docs(self):
        text = self.DOCS_PATH.read_text(encoding="utf-8")
        import re

        ref_keys = set()
        for r in REFERENCES:
            m = re.match(r"\[([^\]]+)\]", r)
            if m:
                ref_keys.add(m.group(1))
        missing = sorted(k for k in ref_keys if f"[{k}]" not in text)
        assert not missing, f"References missing from docs: {missing}"

    def test_every_metric_family_section_present(self):
        text = self.DOCS_PATH.read_text(encoding="utf-8")
        for header in (
            "## Kinematics",
            "## Glassy dynamics",
            "## Velocity field & collective motion",
            "## Rearrangement",
            "## Vertex / shape physics",
            "## Structural / packing",
            "## Output files",
            "## References",
        ):
            assert header in text, f"Docs missing section: {header!r}"


# =========================================================================
# v3.1 collab additions: sphere geometry, drift modes, geodesic, extras
# =========================================================================

# Intentional mid-file imports: the symbols below were introduced in the
# v3.1 collaborator-driven additions and are grouped here next to their
# tests so the version boundary stays visible.
from bfs2.plugins._fluidization_geometry import (  # noqa: E402
    cartesian_to_latlon,
    fit_sphere,
    geodesic_distance_matrix,
    helmholtz_decompose_latlon,
    kabsch_rotation,
    project_to_tangent,
    rigid_body_rotation_drift,
    tangent_basis,
)
from bfs2.plugins._fluidization_kernels import (  # noqa: E402
    apparent_drift_fraction_per_time,
    cumulative_matched_translation,
    spherical_flow_field,
    spheroid_eccentricity_per_time,
    velocity_orientation_correlation,
    velocity_pdf,
)


def _spherical_shell_positions(
    T: int = 5, N: int = 80, radius: float = 20.0, centre=(0.0, 0.0, 0.0), seed: int = 0
) -> np.ndarray:
    """Random points uniformly distributed on a sphere of given radius."""
    rng = np.random.default_rng(seed)
    pos = np.empty((T, N, 3), dtype=float)
    for t in range(T):
        # Sample uniformly on sphere via 3D Gaussian + normalize.
        v = rng.normal(size=(N, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        pos[t] = centre + radius * v
    return pos


@pytest.mark.unit
class TestFitSphere:
    def test_recovers_known_radius(self):
        rng = np.random.default_rng(0)
        R_true = 17.5
        centre_true = np.array([1.0, -2.0, 3.0])
        v = rng.normal(size=(200, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        pts = centre_true + R_true * v
        centre, R, residuals = fit_sphere(pts)
        assert R == pytest.approx(R_true, rel=0.01)
        assert np.allclose(centre, centre_true, atol=0.1)
        assert np.allclose(residuals, 0.0, atol=1e-6)

    def test_too_few_points_returns_nan(self):
        centre, R, residuals = fit_sphere(np.zeros((3, 3)))
        assert np.isnan(R)


@pytest.mark.unit
class TestLatLonCoverageFrame:
    """Regression for the 'all points in one corner' lat/lon bug.

    The geodesic section projects DRIFT-CORRECTED positions (centred near the
    origin). If the projection centre comes from a sphere fit in the RAW frame
    (offset by hundreds of px), ``pos - centre`` points almost entirely one way
    and lat/lon collapse to a tiny patch. Fitting the sphere on the SAME
    (corrected) positions restores full-surface coverage.
    """

    def _shell(self, n=400, R=20.0, seed=0):
        rng = np.random.default_rng(seed)
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return R * v  # spherical shell centred at the origin (corrected frame)

    def test_raw_frame_centre_collapses_coverage(self):
        pts = self._shell()
        raw_centre = np.array([500.0, -300.0, 400.0])  # raw-frame offset (the bug)
        lat, lon = cartesian_to_latlon(pts, raw_centre)
        assert (lon.max() - lon.min()) < 90.0  # collapses to a small patch

    def test_corrected_frame_centre_spans_surface(self):
        pts = self._shell()
        centre, radius, _ = fit_sphere(pts)  # fit in the SAME frame as the points
        assert radius == pytest.approx(20.0, rel=0.05)
        lat, lon = cartesian_to_latlon(pts, centre)
        assert (lon.max() - lon.min()) > 300.0  # ~full ±180
        assert (lat.max() - lat.min()) > 150.0  # ~full ±90


@pytest.mark.unit
class TestLatLonAndTangent:
    def test_round_trip_north_pole(self):
        # Point at +z relative to origin: lat = 90, undefined lon -> arctan2(0, 0) = 0.
        lat, lon = cartesian_to_latlon(np.array([[1.0, 0.0, 0.0]]), np.zeros(3))
        assert lat[0] == pytest.approx(90.0, abs=1e-6)

    def test_tangent_basis_orthonormal(self):
        rng = np.random.default_rng(0)
        v = rng.normal(size=(20, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        pts = 10.0 * v
        e_lat, e_lon = tangent_basis(pts, np.zeros(3))
        # Both should be unit vectors at non-pole points.
        norms_lat = np.linalg.norm(e_lat, axis=1)
        norms_lon = np.linalg.norm(e_lon, axis=1)
        # Drop poles where r_xy = 0 (e_lat / e_lon zeroed out).
        nonzero = (norms_lat > 0.5) & (norms_lon > 0.5)
        assert nonzero.sum() > 10
        assert np.allclose(norms_lat[nonzero], 1.0, atol=1e-6)
        assert np.allclose(norms_lon[nonzero], 1.0, atol=1e-6)
        # Orthogonal.
        dots = (e_lat * e_lon).sum(axis=1)
        assert np.allclose(dots[nonzero], 0.0, atol=1e-6)


@pytest.mark.unit
class TestGeodesicDistance:
    def test_antipodal_distance(self):
        R = 10.0
        pts = np.array([[R, 0, 0], [-R, 0, 0]])
        D = geodesic_distance_matrix(pts, np.zeros(3), R)
        # Antipodal points: s = pi * R.
        assert D[0, 1] == pytest.approx(np.pi * R, abs=1e-6)
        assert D[0, 0] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.unit
class TestKabschAndRigidBodyDrift:
    def test_kabsch_recovers_rotation(self):
        rng = np.random.default_rng(0)
        P = rng.normal(size=(20, 3))
        # Apply a known rotation about z by 30 degrees.
        theta = np.pi / 6
        R_true = np.array([[1, 0, 0], [0, np.cos(theta), -np.sin(theta)], [0, np.sin(theta), np.cos(theta)]])
        Q = (R_true @ P.T).T
        R_fit = kabsch_rotation(P, Q)
        assert np.allclose(R_fit, R_true, atol=1e-6)

    def test_rigid_body_drift_zero_for_pure_rotation(self):
        rng = np.random.default_rng(1)
        P = rng.normal(size=(20, 3))
        theta = np.pi / 6
        R = np.array([[1, 0, 0], [0, np.cos(theta), -np.sin(theta)], [0, np.sin(theta), np.cos(theta)]])
        Q = (R @ P.T).T
        # The rotation drift IS the entire displacement; subtracting it
        # leaves zero residual.
        rot_disp = rigid_body_rotation_drift(P, Q, np.zeros(3))
        actual_disp = Q - P
        residual = actual_disp - rot_disp
        assert np.allclose(residual, 0.0, atol=1e-6)


@pytest.mark.unit
class TestHelmholtz:
    def test_uniform_flow_zero_divergence_curl(self):
        # Uniform tangent flow around the equator: v_lon = const, v_lat = 0.
        # Both div and curl should be ~zero (small numerical residuals).
        n_lat, n_lon = 18, 36
        lats = np.linspace(-90 + 5, 90 - 5, n_lat)
        lons = np.linspace(-180 + 5, 180 - 5, n_lon)
        v_lat = np.zeros((n_lat, n_lon))
        v_lon = np.ones((n_lat, n_lon))
        div, curl = helmholtz_decompose_latlon(v_lat, v_lon, lats, lons, radius=10.0)
        # v_lon constant -> dv_lon/dlon = 0; dv_lat/dlat = 0; tan(lat)*v_lat = 0.
        # Div should be zero.
        assert np.nanmax(np.abs(div)) < 1e-6
        # Curl from constant flow on a sphere isn't strictly zero (geometric
        # term), but central differences over a constant give zero.
        assert np.nanmax(np.abs(curl)) < 1e-6


@pytest.mark.unit
class TestVelocityPDFKernel:
    def test_returns_density_normalised(self):
        import pandas as pd

        df = pd.DataFrame({"v": np.array([0.5, 1.0, 1.5, 2.0, 2.5])})
        bins = np.linspace(0, 3, 7)
        centres, density = velocity_pdf(df, bins)
        assert centres.shape == (6,)
        # density-normalised: sum(density * dx) ~ 1
        dx = bins[1] - bins[0]
        assert (density * dx).sum() == pytest.approx(1.0, abs=1e-6)


@pytest.mark.unit
class TestCumulativeMatchedTranslation:
    def test_uniform_drift_recovered(self):
        T, N = 5, 10
        pos = np.zeros((T, N, 3), dtype=float)
        # Drift +1 in x per frame.
        for t in range(T):
            pos[t, :, 2] = float(t)
        mask = np.ones((T, N), dtype=bool)
        cum = cumulative_matched_translation(pos, mask)
        # Each frame mean displacement = (0, 0, 1); cumulative at t=4 = (0,0,4).
        assert cum[-1, 2] == pytest.approx(4.0)
        assert cum[-1, 0] == pytest.approx(0.0)


@pytest.mark.unit
class TestApparentDriftFraction:
    def test_coherent_translation_one(self):
        T, N = 3, 8
        vel = np.zeros((T, N, 3), dtype=float)
        vel[..., 2] = 1.0
        mask = np.ones((T, N), dtype=bool)
        out = apparent_drift_fraction_per_time(vel, mask, np)
        assert np.allclose(out, 1.0)

    def test_isotropic_low(self):
        rng = np.random.default_rng(2)
        T, N = 1, 1000
        v = rng.normal(size=(T, N, 3))
        mask = np.ones((T, N), dtype=bool)
        out = apparent_drift_fraction_per_time(v, mask, np)
        assert out[0] < 0.1


@pytest.mark.unit
class TestSpheroidEccentricity:
    def test_sphere_low_eccentricity(self):
        # Need many points: sqrt(1 - lambda3/lambda1) is sensitive to
        # small per-axis fluctuations, so a thin shell needs N >> 1000.
        pos = _spherical_shell_positions(T=2, N=2000, radius=10.0)
        mask = np.ones(pos.shape[:2], dtype=bool)
        out = spheroid_eccentricity_per_time(pos, mask)
        ecc = out[:, 3]
        assert np.all(np.isfinite(ecc))
        assert np.max(ecc) < 0.3


@pytest.mark.unit
class TestSphericalFlowField:
    def test_uniform_eastward_flow(self):
        pos = _spherical_shell_positions(T=1, N=300, radius=10.0)
        # Build velocity = e_lon at each point (uniform eastward flow).
        from bfs2.plugins._fluidization_geometry import tangent_basis as tb

        _, e_lon = tb(pos[0], np.zeros(3))
        vel = e_lon[None, :, :]
        sff = spherical_flow_field([pos[0]], [vel[0]], [np.zeros(3)], n_lat=12, n_lon=24)
        # v_lon should average to ~1, v_lat to ~0 in well-populated bins.
        finite = np.isfinite(sff["v_lon_mean"])
        if finite.any():
            assert np.nanmean(sff["v_lon_mean"]) > 0.5
            assert abs(np.nanmean(sff["v_lat_mean"])) < 0.3


@pytest.mark.unit
class TestVelocityOrientationCorrelation:
    def test_aligned_flow_high_correlation(self):
        rng = np.random.default_rng(3)
        T, N = 1, 30
        pos = rng.uniform(0, 10, size=(T, N, 3))
        vel = np.zeros((T, N, 3))
        vel[..., 2] = 1.0
        mask = np.ones((T, N), dtype=bool)
        bins = np.linspace(0, 20, 11)
        out = velocity_orientation_correlation(pos, vel, mask, bins, np)
        finite = out[np.isfinite(out)]
        assert finite.size > 0
        assert np.allclose(finite, 1.0, atol=1e-6)


@pytest.mark.unit
class TestPluginV31Widgets:
    def test_new_widgets_present(self):
        plugin = SpheroidFluidizationPlugin()
        keys = {w.key for w in plugin.get_widgets()}
        for k in (
            "fit_sphere",
            "max_off_sphere_um",
            "drift_removal_mode",
            "reference_track_ids",
            "vac_min_track_length",
        ):
            assert k in keys, f"Missing widget: {k}"


@pytest.mark.integration
class TestPerFrameTimeAlignment:
    """SP1: ``times_for_frames`` must stay parallel to the per-frame flow
    fields. Frames with <4 cells (or a failed sphere fit) are skipped when
    building ``sff_per_frame``; the old code derived ``times_for_frames`` from
    the full sphere-fit timeline (which has an entry for every timepoint),
    over-counting and mis-pairing time/sphere with each flow field.
    """

    def test_times_for_frames_excludes_skipped_frames(self, tmp_path):
        from bfs2.plugins.plugin_spheroid_fluidization import _run_fluidization_analysis

        pos = _spherical_shell_positions(T=8, N=80, radius=15.0)
        # Timepoint 3 has only 3 present cells (< 4) -> skipped for the spherical
        # flow field, but it still appears in the full sphere-fit timeline.
        pos[3, 3:, :] = np.nan

        path = _write_tracks_json(tmp_path / "tracks.json", pos)
        tables = tmp_path / "tables"
        meta = tmp_path / "meta"
        tables.mkdir()
        meta.mkdir()
        out = _run_fluidization_analysis(
            tracks_path=path,
            nuclei_dir=None,
            nuclei_template=None,
            cells_dir=None,
            cells_template=None,
            t_start=0,
            t_end=None,
            k_neighbors=6,
            a_fraction=0.3,
            voxel_zyx=(1.0, 1.0, 1.0),
            tables_dir=tables,
            metadata_dir=meta,
            xp=np,
            fit_sphere_flag=True,
            max_off_sphere=0.0,
        )
        geo = out["geodesic_results"]
        assert geo, "spherical metrics should have produced geodesic results"
        times_for_frames = geo["times_for_frames"]
        sff_per_frame = geo["spherical_flow_field_per_frame"]
        # The core SP1 invariant: one true timepoint per flow field.
        assert len(times_for_frames) == len(sff_per_frame)
        # The skipped (<4 cell) frame must not appear.
        assert 3 not in times_for_frames
        assert sorted(times_for_frames) == [0, 1, 2, 4, 5, 6, 7]

    def test_pipeline_writes_new_csvs(self, tmp_path):
        from bfs2.plugins.plugin_spheroid_fluidization import _run_fluidization_analysis

        # Use a real spherical shell so geodesic / spherical metrics fire.
        pos = _spherical_shell_positions(T=8, N=80, radius=15.0)
        # Add small per-cell tangential drift over time.
        pos = pos + 0.1 * np.arange(8, dtype=float)[:, None, None] * np.array([0, 1, 0])
        path = _write_tracks_json(tmp_path / "tracks.json", pos)
        tables = tmp_path / "tables"
        meta = tmp_path / "meta"
        tables.mkdir()
        meta.mkdir()
        out = _run_fluidization_analysis(
            tracks_path=path,
            nuclei_dir=None,
            nuclei_template=None,
            cells_dir=None,
            cells_template=None,
            t_start=0,
            t_end=None,
            k_neighbors=6,
            a_fraction=0.3,
            voxel_zyx=(1.0, 1.0, 1.0),
            tables_dir=tables,
            metadata_dir=meta,
            xp=np,
            fit_sphere_flag=True,
            max_off_sphere=0.0,  # don't drop on this synthetic shell
        )
        # Sphere fit + diagnostics CSVs.
        for name in (
            "sphere_fit_per_time.csv",
            "velocity_pdf.csv",
            "cumulative_translation.csv",
            "apparent_drift_fraction.csv",
            "spheroid_eccentricity_per_time.csv",
            "vac_variants.csv",
            "Cvv_geodesic.csv",
            "g_of_r_geodesic.csv",
            "C_long_geodesic.csv",
            "spherical_flow_field.csv",
            "helmholtz_decomposition.csv",
            "velocity_orientation_correlation.csv",
        ):
            assert (tables / name).exists(), f"Missing output: {name}"
        # Summary should report sphere geometry.
        s = out["summary"]
        assert s["fit_sphere"] is True
        assert s["mean_sphere_radius"] is not None
        assert s["mean_sphere_radius"] == pytest.approx(15.0, abs=1.0)


@pytest.mark.integration
class TestDriftRemovalReferenceTracks:
    def test_reference_tracks_subtract_known_drift(self, tmp_path):
        # Build cells with per-frame drift = (0, 0, 0.5) and one reference
        # track that has *only* the drift. After reference-track removal
        # the per-frame mean position of the non-reference cells should
        # equal their initial mean.
        rng = np.random.default_rng(0)
        T, N = 6, 12
        starts = rng.uniform(-2, 2, size=(N, 3))
        drift = np.array([0.0, 0.0, 0.5])
        pos = np.empty((T, N, 3), dtype=float)
        for t in range(T):
            pos[t] = starts + t * drift
        # Mark cell 0 as the reference (it has only drift -- which is true
        # of all cells in this construction).
        path = _write_tracks_json(tmp_path / "tracks.json", pos)
        tables = tmp_path / "tables"
        meta = tmp_path / "meta"
        tables.mkdir()
        meta.mkdir()
        from bfs2.plugins.plugin_spheroid_fluidization import _run_fluidization_analysis

        _ = _run_fluidization_analysis(
            tracks_path=path,
            nuclei_dir=None,
            nuclei_template=None,
            cells_dir=None,
            cells_template=None,
            t_start=0,
            t_end=None,
            k_neighbors=4,
            a_fraction=0.3,
            voxel_zyx=(1.0, 1.0, 1.0),
            tables_dir=tables,
            metadata_dir=meta,
            xp=np,
            drift_mode="reference_tracks",
            reference_track_ids=[0],
            max_off_sphere=0.0,
        )
        import pandas as pd

        df = pd.read_csv(tables / "tracks_corrected_with_velocities.csv")
        # After removing drift via the reference track, *_corr should be
        # frame-independent (each cell's drift-corrected position equals
        # its starting position).
        for tid in df["track_id"].unique():
            sub = df[df["track_id"] == tid].sort_values("timepoint")
            # Each axis should be near-constant across time.
            for col in ("z_corr", "y_corr", "x_corr"):
                std = sub[col].std()
                assert std < 1e-6, f"track {tid}, col {col}: std = {std}"


# ---------------------------------------------------------------------------
# Memory-bounded chunking of the batched (T, N, N) pairwise kernels
# ---------------------------------------------------------------------------

from bfs2.plugins import _fluidization_kernels as _fk  # noqa: E402
from bfs2.plugins._fluidization_kernels import (  # noqa: E402
    _t_chunk_size,
    local_density_per_time,
    pair_correlation_per_time,
    velocity_orientation_correlation,
)


@pytest.mark.unit
class TestPairwiseKernelChunking:
    """Time-axis chunking must bound memory without changing results.

    Regression for the CuPy OOM where the full (T, N, N, 3) difference tensor
    overflowed GPU memory at large N. Forcing chunk size 1 (tiny budget) must
    reproduce the single-batch result exactly.
    """

    def _data(self, T=7, N=12, seed=0):
        rng = np.random.default_rng(seed)
        pos = rng.normal(size=(T, N, 3)) * 5.0
        vel = rng.normal(size=(T, N, 3))
        mask = rng.random((T, N)) > 0.2
        return pos, vel, mask

    def test_t_chunk_size_shrinks_with_n(self):
        assert _t_chunk_size(10) > _t_chunk_size(10_000)
        assert _t_chunk_size(10_000_000) >= 1  # never zero

    def test_pair_correlation_chunked_matches_full(self, monkeypatch):
        pos, _vel, mask = self._data()
        bins = np.linspace(0.0, 20.0, 11)
        full = pair_correlation_per_time(pos, mask, bins, np)
        monkeypatch.setattr(_fk, "_PAIRWISE_TENSOR_BUDGET_BYTES", 1)  # force chunk=1
        chunked = pair_correlation_per_time(pos, mask, bins, np)
        np.testing.assert_allclose(np.nan_to_num(full), np.nan_to_num(chunked), rtol=1e-10)

    def test_local_density_chunked_matches_full(self, monkeypatch):
        pos, _vel, mask = self._data()
        full = local_density_per_time(pos, mask, k=3, xp=np)
        monkeypatch.setattr(_fk, "_PAIRWISE_TENSOR_BUDGET_BYTES", 1)
        chunked = local_density_per_time(pos, mask, k=3, xp=np)
        np.testing.assert_allclose(np.nan_to_num(full), np.nan_to_num(chunked), rtol=1e-10)

    def test_orientation_correlation_chunked_matches_full(self, monkeypatch):
        pos, vel, mask = self._data()
        bins = np.linspace(0.0, 20.0, 9)
        full = velocity_orientation_correlation(pos, vel, mask, bins, np)
        monkeypatch.setattr(_fk, "_PAIRWISE_TENSOR_BUDGET_BYTES", 1)
        chunked = velocity_orientation_correlation(pos, vel, mask, bins, np)
        np.testing.assert_allclose(np.nan_to_num(full), np.nan_to_num(chunked), rtol=1e-10)


@pytest.mark.unit
class TestHeadlessPluginParamConsistency:
    """Headless CLI param extraction must match the GUI's auto-seeded defaults."""

    def _write_csv(self, tmp_path, rows):
        import pandas as pd

        (tmp_path / "configs").mkdir()
        pd.DataFrame(
            [{"Parameter": k, "Value": v, "Stage": "input", "Description": ""} for k, v in rows.items()]
        ).to_csv(tmp_path / "configs" / "processing_parameters.csv", index=False)

    def test_voxel_seeded_from_csv_when_plugin_key_unset(self, tmp_path):
        from bfs2.cli import _extract_plugin_params

        self._write_csv(tmp_path, {"voxel_xy_um": "0.145", "voxel_z_um": "0.5"})
        plugin = SpheroidFluidizationPlugin()
        # No plugin_<id>_voxel_size_* keys saved -> headless should fall back to
        # the context-aware (CSV-seeded) defaults, matching the GUI.
        wp = _extract_plugin_params(plugin, {}, tmp_path)
        assert wp["voxel_size_x"] == pytest.approx(0.145)
        assert wp["voxel_size_y"] == pytest.approx(0.145)
        assert wp["voxel_size_z"] == pytest.approx(0.5)

    def test_saved_plugin_value_overrides_seed(self, tmp_path):
        from bfs2.cli import _extract_plugin_params

        self._write_csv(tmp_path, {"voxel_xy_um": "0.145", "voxel_z_um": "0.5"})
        plugin = SpheroidFluidizationPlugin()
        params = {plugin.csv_key("voxel_size_z"): "0.9"}  # user-set value wins
        wp = _extract_plugin_params(plugin, params, tmp_path)
        assert wp["voxel_size_z"] == pytest.approx(0.9)


@pytest.mark.unit
class TestResilientWrites:
    """Output writes survive transient Windows file locks and report clearly."""

    def test_safe_to_csv_writes_normally(self, tmp_path):
        import pandas as pd

        from bfs2.plugins.plugin_spheroid_fluidization import _safe_to_csv

        path = tmp_path / "out.csv"
        _safe_to_csv(pd.DataFrame({"a": [1, 2]}), path, index=False)
        assert path.exists()
        assert "a" in path.read_text()

    def test_retry_recovers_from_transient_lock(self, tmp_path, monkeypatch):
        from bfs2.plugins import plugin_spheroid_fluidization as mod

        monkeypatch.setattr(mod.time, "sleep", lambda *_: None)
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise PermissionError(13, "locked")

        mod._retry_write(flaky, tmp_path / "x.csv")
        assert calls["n"] == 3  # failed twice, succeeded on the third

    def test_persistent_lock_raises_clear_message(self, tmp_path, monkeypatch):
        from bfs2.plugins import plugin_spheroid_fluidization as mod

        monkeypatch.setattr(mod.time, "sleep", lambda *_: None)

        def always_locked():
            raise PermissionError(13, "locked")

        with pytest.raises(PermissionError, match="open in another program"):
            mod._retry_write(always_locked, tmp_path / "x.csv")


@pytest.mark.unit
class TestGpuDeviceSelection:
    """GPU device selector + round-robin (Fix E)."""

    def test_cpu_backend_returns_none(self):
        from bfs2.plugins.plugin_spheroid_fluidization import _select_gpu_device

        assert _select_gpu_device("0,1", on_gpu=False) is None

    def test_round_robins_across_listed_devices(self, monkeypatch):
        from bfs2.plugins import plugin_spheroid_fluidization as mod

        monkeypatch.setattr("bfs2.utils.gpu_scheduler.resolve_gpu_devices", lambda *a, **k: [0, 1])
        mod._GPU_RR_STATE["i"] = 0
        picks = [mod._select_gpu_device("0,1", on_gpu=True) for _ in range(4)]
        assert picks == [0, 1, 0, 1]

    def test_no_devices_returns_none(self, monkeypatch):
        from bfs2.plugins import plugin_spheroid_fluidization as mod

        monkeypatch.setattr("bfs2.utils.gpu_scheduler.resolve_gpu_devices", lambda *a, **k: [])
        assert mod._select_gpu_device("auto", on_gpu=True) is None

    def test_gpu_devices_widget_present(self):
        keys = {w.key for w in SpheroidFluidizationPlugin().get_widgets()}
        assert "gpu_devices" in keys


@pytest.mark.unit
class TestReportInterpretations:
    """Every generated plot must have a report interpretation (Fix D)."""

    def test_every_generated_plot_has_interpretation(self):
        import re
        from pathlib import Path

        from bfs2.plugins.plugin_spheroid_fluidization import _PLOT_INTERPRETATIONS

        src = Path(__file__).resolve().parents[1] / "bfs2" / "plugins" / "plugin_spheroid_fluidization.py"
        generated = set(re.findall(r'"([A-Za-z0-9_]+\.png)"', src.read_text()))
        missing = sorted(g for g in generated if g not in _PLOT_INTERPRETATIONS)
        assert not missing, f"Plots without a report interpretation: {missing}"

    def test_interpretations_nonempty(self):
        from bfs2.plugins.plugin_spheroid_fluidization import _PLOT_INTERPRETATIONS

        assert _PLOT_INTERPRETATIONS
        for name, text in _PLOT_INTERPRETATIONS.items():
            assert text.strip(), name

    def test_report_html_embeds_interpretation(self, tmp_path):
        from bfs2.plugins.plugin_spheroid_fluidization import _PLOT_INTERPRETATIONS, _generate_reports

        (tmp_path / "msd.png").write_bytes(b"\x89PNG\r\nfake-bytes")
        out = _generate_reports(tmp_path)
        html = out["report_html"].read_text()
        assert _PLOT_INTERPRETATIONS["msd.png"][:40] in html


@pytest.mark.unit
class TestMetricReferenceCoverage:
    """Every metric in the reference must be implemented + fully documented.

    Guards against the registry advertising metrics the plugin never produces
    (regression for ``rigid_body_rotation_axis``, which was documented but never
    exported) and against stub/empty interpretations.
    """

    # Registry keys that are user INPUTS (widget params / config), not computed
    # outputs -- documented for guidance.
    _INPUT_PARAMS = {
        "drift_removal_mode",
        "reference_track_ids",
        "predictions_csv",
        "reference_classes",
        "max_off_sphere_um",
        "vac_min_track_length",
        "use_geodesic",
        "metrics_to_compute",
    }

    # Display-name registry keys -> a literal token that appears in the source
    # where the metric is actually produced (column name, file stem, or kernel).
    _PRODUCER_TOKEN = {
        "C_long(s)": "C_long",
        "C_v(tau)": "vel_autocorr",
        "Cvv(r)": "spatial_vel_corr",
        "Cvv_geodesic(s)": "Cvv_geodesic",
        "F_s(q*, lag)": "fs_curve",
        "G4(r, lag)": "g4",
        "MSD(lag)": "msd",
        "Q(a, lag)": "Q_curve",
        "Van_Hove(dr, lag)": "van_hove",
        "alpha2(lag)": "alpha2",
        "chi4(lag)": "chi4",
        "crMSD(lag)": "crmsd",
        "g(r)": "g_of_r",
        "g_geodesic(s)": "g_of_r_geodesic",
        "neighbour_survival(lag)": "neighbour_survival",
        "erz, ery, erx": "erz",
        "vz, vy, vx": '"vz"',
        "z, y, x": '"z"',
        "z_corr, y_corr, x_corr": "z_corr",
        "sphere_centre_zyx": "centre_z",
        "sphere_radius": "radius",
        "surface_density_per_time": "surface_density",
        "volume_density_per_time": "volume_density",
        "shape_index_std_per_time": "shape_index_std",
        "shape_index_iqr_per_time": "shape_index_iqr",
        "nematic_order_S": "nematic_S_per_time",
        "Q4_per_cell": "q4_per_cell",
        "Q6_per_cell": "q6_per_cell",
        "tangent_divergence": "helmholtz_div",
        "tangent_curl": "helmholtz_curl",
        "r": '"r"',
        "v": '"v"',
        "vr": '"vr"',
        "vt": '"vt"',
        "area": '"area"',
    }

    def _sources(self) -> str:
        from pathlib import Path

        base = Path(__file__).resolve().parents[1] / "bfs2" / "plugins"
        return (base / "plugin_spheroid_fluidization.py").read_text() + (base / "_fluidization_kernels.py").read_text()

    def test_every_metric_is_produced_or_input(self):
        from bfs2.plugins._fluidization_metrics_registry import METRIC_DEFINITIONS

        src = self._sources()
        missing = []
        for key in METRIC_DEFINITIONS:
            if key in self._INPUT_PARAMS:
                continue
            token = self._PRODUCER_TOKEN.get(key, key)
            if token not in src:
                missing.append((key, token))
        assert not missing, f"Registry metrics with no producer in source: {missing}"

    def test_every_interpretation_is_complete(self):
        from bfs2.plugins._fluidization_metrics_registry import METRIC_DEFINITIONS

        thin = [k for k, v in METRIC_DEFINITIONS.items() if not isinstance(v, str) or len(v.strip()) < 30]
        assert not thin, f"Metric definitions too short/empty to be useful: {thin}"

    def test_rigid_body_rotation_recovers_angle_with_drifting_centre(self):
        """SP5: each frame must be centred on its OWN sphere centre (frame t+1
        uses centres[1:]). A known rotation about a *drifting* sphere centre,
        with the cloud mean offset from that centre, must recover the true
        rotation angle. The previous code centred frame t+1 on centres[:-1],
        leaking the centre drift into the Kabsch fit and corrupting the angle.
        """
        import pandas as pd

        theta = np.deg2rad(15.0)
        ct, stt = np.cos(theta), np.sin(theta)
        # Rotation about the z-axis in (z, y, x) coordinates.
        R = np.array([[1.0, 0.0, 0.0], [0.0, ct, -stt], [0.0, stt, ct]])

        c0 = np.array([0.0, 10.0, 10.0])  # frame-0 sphere centre (z, y, x)
        drift = np.array([0.0, 3.0, 4.0])
        c1 = c0 + drift

        # Asymmetric arc so the cloud mean is NOT the sphere centre — this is
        # what makes the buggy centring leak drift into the rotation.
        arc = np.deg2rad(np.array([0.0, 20.0, 40.0, 60.0, 80.0, 100.0]))
        radius = 8.0
        rel = np.stack([np.zeros_like(arc), radius * np.sin(arc), radius * np.cos(arc)], axis=1)
        p0 = c0 + rel
        p1 = c1 + (R @ rel.T).T  # rotate about the frame-1 centre

        n = len(arc)
        df = pd.DataFrame(
            {
                "timepoint": [0] * n + [1] * n,
                "track_id": list(range(n)) * 2,
                "z": list(p0[:, 0]) + list(p1[:, 0]),
                "y": list(p0[:, 1]) + list(p1[:, 1]),
                "x": list(p0[:, 2]) + list(p1[:, 2]),
            }
        )
        sphere_per_time = [
            {"timepoint": 0, "centre_z": c0[0], "centre_y": c0[1], "centre_x": c0[2]},
            {"timepoint": 1, "centre_z": c1[0], "centre_y": c1[1], "centre_x": c1[2]},
        ]

        diag: dict[str, Any] = {}
        _apply_drift_removal(df, "rigid_body_rotation", [], sphere_per_time, xp=np, diag_out=diag)

        axis = diag["rigid_body_rotation_axis"]
        assert axis["angle_deg"][0] == pytest.approx(15.0, abs=0.5)
        # Pure z-axis rotation -> unit axis along z.
        assert abs(axis["axis_z"][0]) == pytest.approx(1.0, abs=1e-3)

    def test_rigid_body_rotation_axis_exported(self, tmp_path):
        path = _write_tracks_json(tmp_path / "tracks.json", _rotating_positions(T=20, N=60, omega=0.12))
        tables = tmp_path / "t"
        meta = tmp_path / "m"
        tables.mkdir()
        meta.mkdir()
        _run_fluidization_analysis(
            tracks_path=path,
            nuclei_dir=None,
            nuclei_template=None,
            cells_dir=None,
            cells_template=None,
            t_start=0,
            t_end=None,
            k_neighbors=6,
            a_fraction=0.3,
            voxel_zyx=(1.0, 1.0, 1.0),
            tables_dir=tables,
            metadata_dir=meta,
            xp=np,
            drift_mode="rigid_body_rotation",
            max_off_sphere=0.0,
        )
        import pandas as pd

        csv = tables / "rigid_body_rotation_axis.csv"
        assert csv.exists()
        d = pd.read_csv(csv)
        assert list(d.columns) == ["timepoint", "angle_deg", "axis_z", "axis_y", "axis_x"]
        assert d["angle_deg"].mean() > 0  # genuine rotation detected


def _fake_sff(scale: float = 0.2, n_lat: int = 9, n_lon: int = 18, seed: int = 0):
    """Build a per-frame spherical_flow_field dict with some empty (NaN) bins.

    Mimics the output of ``spherical_flow_field`` for a single timepoint so the
    render/gap-fill helpers can be exercised without a full pipeline run.

    Args:
        scale: Mean of the (Gaussian) tangent velocity components.
        n_lat: Number of latitude bins (grid rows).
        n_lon: Number of longitude bins (grid columns).
        seed: Seed for the random generator (deterministic output).

    Returns:
        dict with numpy.ndarray values:
          * ``lats``: shape ``(n_lat,)``, latitude bin centres in degrees.
          * ``lons``: shape ``(n_lon,)``, longitude bin centres in degrees.
          * ``v_lat_mean`` / ``v_lon_mean``: shape ``(n_lat, n_lon)`` tangent
            velocity components; the top two latitude rows are NaN to mimic
            sparse polar coverage.
          * ``magnitude``: shape ``(n_lat, n_lon)``, speed (NaN where the
            components are NaN).
          * ``angle_rad``: shape ``(n_lat, n_lon)``, flow direction in radians
            in ``[0, 2*pi)``.
    """
    rng = np.random.default_rng(seed)
    lats = np.linspace(-80.0, 80.0, n_lat)
    lons = np.linspace(-170.0, 170.0, n_lon)
    v_lat = rng.normal(scale, 0.1, (n_lat, n_lon))
    v_lon = rng.normal(scale, 0.1, (n_lat, n_lon))
    # Empty top two latitude rows to mimic sparse polar coverage.
    v_lat[:2, :] = np.nan
    v_lon[:2, :] = np.nan
    mag = np.sqrt(np.nan_to_num(v_lat) ** 2 + np.nan_to_num(v_lon) ** 2)
    mag = np.where(np.isfinite(v_lat), mag, np.nan)
    angle = np.arctan2(v_lat, v_lon) % (2 * np.pi)
    return {
        "lats": lats,
        "lons": lons,
        "v_lat_mean": v_lat,
        "v_lon_mean": v_lon,
        "magnitude": mag,
        "angle_rad": angle,
    }


@pytest.mark.unit
class TestFillLatLonGaps:
    """Gap-filling makes sparse per-frame fields continuous (Fix: blocky streamlines)."""

    def test_fills_interior_holes(self):
        """Sparse holes get filled so no NaNs remain when finite data exists."""
        from bfs2.plugins.plugin_spheroid_fluidization import _fill_latlon_gaps

        f = np.full((4, 6), np.nan)
        f[0, 0] = 1.0
        f[3, 5] = 2.0
        out = _fill_latlon_gaps(f)
        assert np.isfinite(out).all()

    def test_all_nan_preserved(self):
        """An all-NaN field (no cells anywhere) is returned untouched."""
        from bfs2.plugins.plugin_spheroid_fluidization import _fill_latlon_gaps

        out = _fill_latlon_gaps(np.full((3, 3), np.nan))
        assert not np.isfinite(out).any()

    def test_no_holes_unchanged(self):
        """A field with no NaNs is returned unchanged."""
        from bfs2.plugins.plugin_spheroid_fluidization import _fill_latlon_gaps

        f = np.arange(12, dtype=float).reshape(3, 4)
        np.testing.assert_array_equal(_fill_latlon_gaps(f), f)

    def test_longitude_wraps(self):
        """A finite value diffuses across the periodic longitude seam."""
        from bfs2.plugins.plugin_spheroid_fluidization import _fill_latlon_gaps

        # A single finite value should diffuse across the lon seam (axis 1).
        f = np.full((1, 4), np.nan)
        f[0, 0] = 5.0
        out = _fill_latlon_gaps(f)
        assert np.isfinite(out[0, -1])  # wrapped neighbour got filled

    def test_filled_flow_for_render_recomputes_magnitude(self):
        """Filled components have no polar gaps and magnitude is recomputed from them."""
        from bfs2.plugins.plugin_spheroid_fluidization import _filled_flow_for_render

        sff = _fake_sff()
        u, v, mag = _filled_flow_for_render(sff)
        assert u.shape == sff["v_lon_mean"].shape
        # Previously-empty polar rows are now finite.
        assert np.isfinite(mag[:2, :]).all()
        np.testing.assert_allclose(mag, np.sqrt(np.nan_to_num(u) ** 2 + np.nan_to_num(v) ** 2))


@pytest.mark.unit
class TestDataDrivenInterpretation:
    """Report interprets the actual numbers, not just plot descriptions (Fix D)."""

    _SUMMARY = {
        "alpha_from_MSD": 1.4,
        "mean_speed": 0.25,
        "velocity_units": "um/min",
        "time_units": "min",
        "xi_v_correlation_length": 30.0,
        "median_nn_distance": 10.0,
        "persistence_time": 5.0,
        "persistence_length": 2.0,
        "mean_shape_index": 3.9,
        "p0_threshold": 3.81,
        "jamming_classification": "fluid",
        "mean_apparent_drift_fraction": 0.7,
        "tangent_curl_rms": 0.5,
        "tangent_divergence_rms": 0.2,
        "mean_eccentricity": 0.4,
        "representative_alpha2": {"lag1": 0.6},
    }

    def test_classify_alpha_regimes(self):
        """MSD exponent maps to the expected motion-regime phrases."""
        from bfs2.plugins.plugin_spheroid_fluidization import _classify_alpha

        assert "jammed" in _classify_alpha(0.5)
        assert "fluid" in _classify_alpha(1.0)
        assert "directed" in _classify_alpha(1.5)
        assert "ballistic" in _classify_alpha(2.0)
        assert _classify_alpha(None) == "indeterminate"

    def test_build_findings_uses_numbers(self):
        """Findings quote the run's actual metric values."""
        from bfs2.plugins.plugin_spheroid_fluidization import _build_findings

        findings = _build_findings(self._SUMMARY)
        text = " ".join(findings)
        assert "1.40" in text  # actual alpha value
        assert "0.25 um/min" in text  # actual speed
        assert "fluid" in text  # jamming verdict
        assert len(findings) >= 6

    def test_build_findings_skips_missing(self):
        """An empty summary yields no fabricated findings."""
        from bfs2.plugins.plugin_spheroid_fluidization import _build_findings

        # Empty summary -> no fabricated conclusions.
        assert _build_findings({}) == []

    def test_dynamic_notes_keyed_by_figure(self):
        """Per-figure notes are keyed by filename and quote the numbers."""
        from bfs2.plugins.plugin_spheroid_fluidization import _dynamic_plot_notes

        notes = _dynamic_plot_notes(self._SUMMARY)
        assert "1.40" in notes["msd.png"]
        assert "0.25" in notes["velocity_pdf.png"]
        assert "helmholtz_decomposition.png" in notes

    def test_report_html_embeds_findings(self, tmp_path):
        """The HTML report embeds the Key Findings section."""
        import json

        from bfs2.plugins.plugin_spheroid_fluidization import _generate_reports

        (tmp_path / "msd.png").write_bytes(b"\x89PNG\r\nfake")
        (tmp_path / "metrics_summary.json").write_text(json.dumps(self._SUMMARY))
        out = _generate_reports(tmp_path)
        html = out["report_html"].read_text()
        assert "Key Findings" in html
        assert "alpha = 1.40" in html


@pytest.mark.integration
class TestStreamlineAndPdfAnimations:
    """New animations render to GIF (Fixes: flow-field gif, sphere arrows, velocity gif)."""

    def test_flow_field_animation_writes_gif(self, tmp_path):
        """The per-timepoint flow field renders to spherical_flow_field.gif."""
        from bfs2.plugins.plugin_spheroid_fluidization import _render_flow_field_animation

        frames = [_fake_sff(0.2, seed=0), _fake_sff(0.3, seed=1)]
        out = _render_flow_field_animation(frames, [0, 1], tmp_path)
        assert out is not None and out.name == "spherical_flow_field.gif"
        assert out.exists() and out.stat().st_size > 0

    def test_streamline_videos_emit_flow_and_sphere(self, tmp_path):
        """Streamline rendering emits the streamline, flow-field, and sphere outputs."""
        from bfs2.plugins.plugin_spheroid_fluidization import _render_streamline_videos

        frames = [_fake_sff(0.2, seed=0), _fake_sff(0.3, seed=1), _fake_sff(0.25, seed=2)]
        paths = _render_streamline_videos(
            frames, [0, 1, 2], tmp_path, want_gif=True, want_mp4=False, want_sphere3d=True
        )
        assert (tmp_path / "streamlines.gif").exists()
        assert (tmp_path / "spherical_flow_field.gif").exists()
        assert any("sphere" in k for k in paths)

    def test_velocity_pdf_animation_writes_gif(self, tmp_path):
        """Per-timepoint speed distributions render to velocity_pdf.gif."""
        import pandas as pd

        from bfs2.plugins.plugin_spheroid_fluidization import _render_velocity_pdf_animation

        rng = np.random.default_rng(1)
        rows = []
        for t in range(4):
            for n in range(40):
                rows.append({"timepoint": t, "track_id": n, "v": abs(rng.normal(0.2 + 0.05 * t, 0.1))})
        csv = tmp_path / "tracks_corrected_with_velocities.csv"
        pd.DataFrame(rows).to_csv(csv, index=False)
        out = _render_velocity_pdf_animation(csv, tmp_path, units="um/min")
        assert out is not None and out.name == "velocity_pdf.gif"
        assert out.exists() and out.stat().st_size > 0

    def test_velocity_pdf_animation_missing_csv_returns_none(self, tmp_path):
        """A missing tracks CSV yields no animation (returns None)."""
        from bfs2.plugins.plugin_spheroid_fluidization import _render_velocity_pdf_animation

        assert _render_velocity_pdf_animation(tmp_path / "nope.csv", tmp_path) is None


@pytest.mark.unit
class TestNucleiVolumeAndCountDiagnostics:
    """Per-timepoint nucleus volume + raw/tracked count helpers (count-dip diagnosis)."""

    def test_count_positive_labels_ignores_background(self):
        """Distinct positive labels are counted; background (0) is ignored."""
        from bfs2.plugins.plugin_spheroid_fluidization import _count_positive_labels

        lbl = np.array([[0, 1, 1], [2, 2, 0], [0, 3, 3]])
        assert _count_positive_labels(lbl) == 3
        assert _count_positive_labels(np.zeros((4, 4))) == 0

    def test_nuclei_volume_per_time_means_and_counts(self):
        """Mean/median volume and cell count are computed per timepoint."""
        import pandas as pd

        from bfs2.plugins.plugin_spheroid_fluidization import _nuclei_volume_per_time

        df = pd.DataFrame({"timepoint": [0, 0, 1, 1, 1], "volume_um3": [100.0, 200.0, 50.0, 60.0, np.nan]})
        out = _nuclei_volume_per_time(df)
        assert [d["timepoint"] for d in out] == [0, 1]
        assert out[0]["mean_volume_um3"] == 150.0
        assert out[0]["n_cells"] == 2
        # NaN volume is excluded from the t=1 count.
        assert out[1]["n_cells"] == 2

    def test_nuclei_volume_per_time_missing_columns_returns_empty(self):
        """No volume column -> no fabricated rows."""
        import pandas as pd

        from bfs2.plugins.plugin_spheroid_fluidization import _nuclei_volume_per_time

        assert _nuclei_volume_per_time(pd.DataFrame({"timepoint": [0, 1]})) == []
        assert _nuclei_volume_per_time(pd.DataFrame()) == []


@pytest.mark.integration
class TestSphereAndCountFigures:
    """Sphere diameter + nucleus-volume + raw/tracked figures render."""

    def _minimal_results(self):
        import pandas as pd

        sphere = [{"timepoint": t, "radius": 80.0 + 4 * t, "n_cells": 200 + 10 * t} for t in range(6)]
        nvol = [
            {"timepoint": t, "mean_volume_um3": 120.0, "median_volume_um3": 110.0, "n_cells": 200} for t in range(6)
        ]
        rvt = [{"timepoint": t, "raw_label_count": 220 + t, "tracked_count": 200 + t} for t in range(6)]
        return {
            "msd_lags": np.array([]),
            "msd_vals": np.array([]),
            "crmsd_vals": np.array([]),
            "alpha2_vals": {},
            "vac_lags": np.array([]),
            "vac": np.array([]),
            "rs": np.array([]),
            "C_mean": np.array([]),
            "times_sorted": [],
            "pol_list": [],
            "t1_list": [],
            "Q_curve": {},
            "Chi4_curve": {},
            "shape_metrics": pd.DataFrame(),
            "fs_lags": np.array([]),
            "fs_vals": np.array([]),
            "van_hove_per_lag": {},
            "g4_per_lag": {},
            "xi4_per_lag": {},
            "neighbour_survival": (np.array([]), np.array([])),
            "g_of_r": np.array([]),
            "g_of_r_bins": np.array([]),
            "q4_per_cell": np.array([]),
            "q6_per_cell": np.array([]),
            "local_density": np.array([]),
            "grad_results": {},
            "nematic_S_per_time": [],
            "sphere_per_time": sphere,
            "nuclei_volume_per_time": nvol,
            "nuclei_count_raw_vs_tracked": rvt,
            "cumulative_translation": np.empty((0, 3)),
            "drift_fraction": np.array([]),
            "eccentricity": np.array([]),
            "vac_variants": {},
            "orient_corr": np.array([]),
            "orient_bins": np.array([]),
            "geodesic_results": {},
            "summary": {},
        }

    def test_three_diagnostic_figures_written(self, tmp_path):
        """sphere/diameter, nucleus-volume, and raw-vs-tracked PNGs are produced."""
        from bfs2.plugins.plugin_spheroid_fluidization import _generate_all_figures

        plots = tmp_path / "plots"
        plots.mkdir()
        (tmp_path / "tables").mkdir()
        _generate_all_figures(
            self._minimal_results(),
            dpi=70,
            output_dir=plots,
            video_options={"gif": False, "mp4": False, "sphere3d": False},
        )
        for f in ("sphere_radius_vs_N.png", "nuclei_volume_over_time.png", "cell_count_raw_vs_tracked.png"):
            assert (plots / f).exists(), f

    def test_raw_vs_tracked_skipped_when_absent(self, tmp_path):
        """No raw/tracked data -> that figure is simply not produced."""
        from bfs2.plugins.plugin_spheroid_fluidization import _generate_all_figures

        res = self._minimal_results()
        res["nuclei_count_raw_vs_tracked"] = []
        plots = tmp_path / "plots"
        plots.mkdir()
        (tmp_path / "tables").mkdir()
        _generate_all_figures(
            res, dpi=70, output_dir=plots, video_options={"gif": False, "mp4": False, "sphere3d": False}
        )
        assert not (plots / "cell_count_raw_vs_tracked.png").exists()


def _swirl_sff(scale: float = 0.2, n_lat: int = 9, n_lon: int = 18, seed: int = 0):
    """Per-frame sff dict with a coherent swirl (non-trivial curl)."""
    rng = np.random.default_rng(seed)
    lats = np.linspace(-80.0, 80.0, n_lat)
    lons = np.linspace(-170.0, 170.0, n_lon)
    LON, LAT = np.meshgrid(np.radians(lons), np.radians(lats))
    v_lon = np.cos(LAT) * scale + rng.normal(0, 0.02, (n_lat, n_lon))
    v_lat = np.sin(LON) * scale + rng.normal(0, 0.02, (n_lat, n_lon))
    mag = np.sqrt(v_lat**2 + v_lon**2)
    return {
        "lats": lats,
        "lons": lons,
        "v_lat_mean": v_lat,
        "v_lon_mean": v_lon,
        "magnitude": mag,
        "angle_rad": np.arctan2(v_lat, v_lon) % (2 * np.pi),
    }


@pytest.mark.unit
class TestShellRasterization:
    """Tangent flow rasterised onto the shell in voxel space (3D overlay TIFs)."""

    CENTRE = np.array([60.0, 60.0, 60.0])
    R = 40.0
    VOXEL = (1.0, 1.0, 1.0)
    SHAPE = (120, 120, 120)

    def test_shell_point_lands_at_radius(self):
        """A (lat, lon) shell point sits at distance R from the centre."""
        from bfs2.plugins.plugin_spheroid_fluidization import _shell_point_um

        for lat, lon in [(0, 0), (45, 90), (-30, -120), (80, 170)]:
            p = _shell_point_um(lat, lon, self.CENTRE, self.R)
            assert np.linalg.norm(p - self.CENTRE) == pytest.approx(self.R, abs=1e-9)

    def test_tangent_dir_is_unit_and_perpendicular(self):
        """Tangent direction is a unit vector orthogonal to the radial direction."""
        from bfs2.plugins.plugin_spheroid_fluidization import _shell_point_um, _tangent_dir_zyx

        lat, lon = 30.0, 40.0
        d = _tangent_dir_zyx(lat, lon, 0.3, -0.1)
        radial = _shell_point_um(lat, lon, np.zeros(3), 1.0)
        assert np.linalg.norm(d) == pytest.approx(1.0, abs=1e-9)
        assert abs(float(np.dot(d, radial))) < 1e-9

    def test_streamlines_hug_the_shell(self):
        """Rasterised streamline voxels sit on the shell (radius ~ R)."""
        from bfs2.plugins.plugin_spheroid_fluidization import _rasterize_streamlines_volume

        vol = _rasterize_streamlines_volume(_swirl_sff(), self.CENTRE, self.R, self.VOXEL, self.SHAPE, density=1.5)
        zz, yy, xx = np.where(vol > 0)
        assert zz.size > 0
        d = np.sqrt((zz - 60) ** 2 + (yy - 60) ** 2 + (xx - 60) ** 2)
        assert abs(d.mean() - self.R) < 1.5

    def test_arrows_carry_physical_speed(self):
        """Arrows are a float speed (um/min) volume, not direction labels."""
        from bfs2.plugins.plugin_spheroid_fluidization import _rasterize_arrows_volume

        vol = _rasterize_arrows_volume(_swirl_sff(), self.CENTRE, self.R, self.VOXEL, self.SHAPE, stride=1)
        assert vol.dtype == np.float32
        assert (vol > 0).sum() > 0
        assert float(vol.max()) > 0.0  # physical speed, not a 1..N label

    def test_arrow_stride_reduces_arrows(self):
        """A larger stride produces fewer arrow voxels."""
        from bfs2.plugins.plugin_spheroid_fluidization import _rasterize_arrows_volume

        dense = _rasterize_arrows_volume(_swirl_sff(), self.CENTRE, self.R, self.VOXEL, self.SHAPE, stride=1)
        sparse = _rasterize_arrows_volume(_swirl_sff(), self.CENTRE, self.R, self.VOXEL, self.SHAPE, stride=3)
        assert (sparse > 0).sum() < (dense > 0).sum()

    def test_streamline_thickness_dilates(self):
        """A larger thickness yields more (thicker) streamline voxels."""
        from bfs2.plugins.plugin_spheroid_fluidization import _rasterize_streamlines_volume

        thin = _rasterize_streamlines_volume(_swirl_sff(), self.CENTRE, self.R, self.VOXEL, self.SHAPE, thickness=0)
        thick = _rasterize_streamlines_volume(_swirl_sff(), self.CENTRE, self.R, self.VOXEL, self.SHAPE, thickness=2)
        assert (thick > 0).sum() > (thin > 0).sum()

    def test_streamlines_cross_longitude_seam(self):
        """A purely zonal (east-west) flow streams continuously across the
        +/-180 deg seam, so the seam meridian gets coverage with no wedge gap."""
        from bfs2.plugins.plugin_spheroid_fluidization import _rasterize_streamlines_volume

        n_lat, n_lon = 9, 18
        lats = np.linspace(-80.0, 80.0, n_lat)
        lons = np.linspace(-170.0, 170.0, n_lon)
        zonal = {
            "lats": lats,
            "lons": lons,
            "v_lon_mean": np.full((n_lat, n_lon), 0.3),  # eastward everywhere
            "v_lat_mean": np.zeros((n_lat, n_lon)),
            "magnitude": np.full((n_lat, n_lon), 0.3),
            "speed_mean": np.full((n_lat, n_lon), 0.3),
            "angle_rad": np.zeros((n_lat, n_lon)),
        }
        vol = _rasterize_streamlines_volume(zonal, self.CENTRE, self.R, self.VOXEL, self.SHAPE, density=1.5)
        zz, yy, xx = np.where(vol > 0)
        assert zz.size > 0
        # Seam meridian (lon ~ +/-180) projects to the -x side near the equator.
        cz, cy, cx = self.CENTRE
        seam = (xx < cx - 0.5 * self.R) & (np.abs(zz - cz) < 0.3 * self.R)
        assert seam.sum() > 0, "no coverage at the +/-180 deg seam -> wedge gap"

    def test_streamlines_have_no_voxel_holes(self):
        """Dense sub-voxel sampling leaves no single-voxel gaps: with 26-connectivity
        each streamline is one continuous run, so isolated speckle is negligible."""
        from scipy.ndimage import generate_binary_structure, label

        from bfs2.plugins.plugin_spheroid_fluidization import _rasterize_streamlines_volume

        vol = _rasterize_streamlines_volume(
            _swirl_sff(), self.CENTRE, self.R, self.VOXEL, self.SHAPE, density=1.0, thickness=0
        )
        mask = vol > 0
        assert mask.sum() > 0
        # 26-connectivity: consecutive sub-voxel samples land in adjacent voxels, so
        # a continuous streamline is one component. Speckle (size-1 islands left by
        # voxelization holes) should be a small fraction of all voxels.
        labelled, n_components = label(mask, structure=generate_binary_structure(3, 3))
        sizes = np.bincount(labelled.ravel())[1:]
        speckle = int(sizes[sizes == 1].sum())
        assert speckle < 0.05 * mask.sum(), f"too much streamline speckle ({speckle}/{mask.sum()})"

    def test_vorticity_is_signed_curl(self):
        """Vorticity is a signed float curl (CCW > 0, CW < 0); off-shell is NaN."""
        from bfs2.plugins.plugin_spheroid_fluidization import _rasterize_vorticity_volume

        vol = _rasterize_vorticity_volume(_swirl_sff(), self.CENTRE, self.R, self.VOXEL, self.SHAPE)
        finite = vol[np.isfinite(vol)]
        assert finite.size > 0
        assert float(finite.min()) < 0.0 < float(finite.max())  # both rotation senses
        assert np.isnan(vol).any()  # off-shell background

    def test_export_driver_writes_named_tifs(self, tmp_path):
        """The driver writes 3 kinds x N timepoints, named from the template, mask-shaped."""
        import tifffile

        from bfs2.plugins.plugin_spheroid_fluidization import _export_overlay_tifs_from_results

        class _Layout:
            def kind_scene_dir(self, artifact, kind, scene):
                p = tmp_path / artifact / kind / scene
                p.mkdir(parents=True, exist_ok=True)
                return p

        sphere = [
            {"timepoint": t, "centre_z": 60.0, "centre_y": 60.0, "centre_x": 60.0, "radius": 40.0} for t in range(3)
        ]
        results = {
            "geodesic_results": {
                "spherical_flow_field_per_frame": [_swirl_sff(seed=i) for i in range(3)],
                "times_for_frames": [0, 1, 2],
            },
            "sphere_per_time": sphere,
            "mask_shape": (120, 120, 120),
        }
        out = _export_overlay_tifs_from_results(
            results,
            _Layout(),
            tracks_path=Path("/x/myscene_S0/tracking_data.json"),
            nuclei_template="nuc_T{t:03d}.tif",
            cells_template=None,
            voxel_zyx=(1.0, 1.0, 1.0),
        )
        assert set(out) == {"overlay_streamlines", "overlay_flow_arrows", "overlay_vorticity"}
        for d in out.values():
            assert "/images/" in str(d).replace("\\", "/")  # images/, not labels/
            tifs = sorted(Path(d).glob("*.tif"))
            assert [t.name for t in tifs] == ["nuc_T000.tif", "nuc_T001.tif", "nuc_T002.tif"]
            with tifffile.TiffFile(tifs[0]) as tf:
                page = tf.pages[0]
                assert page.dtype == np.uint16  # uint16 like the rest of BFS2
                assert int(page.compression) != 1  # compressed (zstd), not raw
            assert tifffile.imread(tifs[0]).shape == (120, 120, 120)
            assert (Path(d) / "overlay_render.json").exists()  # colormap sidecar

    def test_export_driver_no_frames_returns_empty(self):
        """No per-frame flow / sphere data -> nothing written."""
        from bfs2.plugins.plugin_spheroid_fluidization import _export_overlay_tifs_from_results

        out = _export_overlay_tifs_from_results(
            {"geodesic_results": {}, "sphere_per_time": []},
            object(),
            tracks_path=Path("/x/s/tracking_data.json"),
            nuclei_template=None,
            cells_template=None,
            voxel_zyx=(1.0, 1.0, 1.0),
        )
        assert out == {}


@pytest.mark.unit
class TestMp4Writer:
    """MP4 writer surfaces success/failure instead of failing silently."""

    def _frames(self, figsize=(3, 3), dpi=77):
        import matplotlib

        matplotlib.use("Agg")
        from io import BytesIO

        import matplotlib.pyplot as plt

        out = []
        for i in range(4):
            fig, ax = plt.subplots(figsize=figsize)
            ax.plot([0, 1], [0, i])
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=dpi)
            plt.close(fig)
            out.append(buf.getvalue())
        return out

    def test_writes_mp4_and_returns_none(self, tmp_path):
        """Odd-dimension RGBA frames still encode (padded to even, RGB).

        Needs the optional MP4 backend (imageio-ffmpeg), which is excluded from
        the lightweight CI requirements; skip where it isn't installed.
        """
        pytest.importorskip("imageio_ffmpeg")
        from bfs2.plugins.plugin_spheroid_fluidization import _write_mp4_frames

        mp4 = tmp_path / "out.mp4"
        err = _write_mp4_frames(self._frames(), mp4)
        assert err is None
        assert mp4.exists() and mp4.stat().st_size > 0

    def test_write_mp4_surfaces_error_on_failure(self, tmp_path, monkeypatch):
        """A failed encode returns a descriptive error string (so the caller can
        report *why* no MP4 was produced) instead of raising. Runs everywhere --
        the encode backend is mocked to fail -- so the error branch is covered
        even where imageio-ffmpeg is absent (e.g. CI)."""
        import imageio.v3 as iio

        from bfs2.plugins.plugin_spheroid_fluidization import _write_mp4_frames

        def _boom(*args, **kwargs):
            raise RuntimeError("ffmpeg unavailable")

        monkeypatch.setattr(iio, "imwrite", _boom)
        err = _write_mp4_frames(self._frames(), tmp_path / "x.mp4")
        assert err is not None
        assert "ffmpeg unavailable" in err


@pytest.mark.unit
class TestFreeGpuPools:
    """GPU memory is handed back to the driver after a run (no stuck-at-max)."""

    def test_numpy_backend_is_noop(self):
        """On the numpy backend the helper does nothing and never imports cupy."""
        from bfs2.plugins.plugin_spheroid_fluidization import _free_gpu_pools

        _free_gpu_pools("numpy")  # must not raise or require cupy

    def test_cupy_backend_frees_device_and_pinned_pools(self, monkeypatch):
        """On the cupy backend both the device and pinned memory pools are freed."""
        import sys
        import types

        from bfs2.plugins.plugin_spheroid_fluidization import _free_gpu_pools

        freed: list[str] = []

        class _Pool:
            def __init__(self, name: str) -> None:
                self._name = name

            def free_all_blocks(self) -> None:
                freed.append(self._name)

        fake_cupy = types.SimpleNamespace(
            get_default_memory_pool=lambda: _Pool("device"),
            get_default_pinned_memory_pool=lambda: _Pool("pinned"),
        )
        monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
        _free_gpu_pools("cupy")
        assert freed == ["device", "pinned"]

    def test_cupy_errors_are_swallowed(self, monkeypatch):
        """A CuPy/driver error during cleanup is logged, not raised."""
        import sys
        import types

        from bfs2.plugins.plugin_spheroid_fluidization import _free_gpu_pools

        def _boom():
            raise RuntimeError("no GPU")

        monkeypatch.setitem(
            sys.modules,
            "cupy",
            types.SimpleNamespace(get_default_memory_pool=_boom, get_default_pinned_memory_pool=_boom),
        )
        _free_gpu_pools("cupy")  # must not raise


@pytest.mark.unit
class TestSpeedAndFixedPointEncoding:
    """Mean tracked speed colouring + uint16 fixed-point overlay encoding."""

    def test_speed_mean_ge_coherent_magnitude(self):
        """speed_mean (mean |v_t|) >= magnitude (|mean v_t|) by the triangle
        inequality, and both are returned by the kernel."""
        from bfs2.plugins._fluidization_kernels import spherical_flow_field

        def _cell(lat, lon, R=40.0):
            la, lo = np.radians(lat), np.radians(lon)
            return np.array([R * np.sin(la), R * np.cos(la) * np.sin(lo), R * np.cos(la) * np.cos(lo)])

        # Two cells in the same bin with opposing tangential velocities: the mean
        # vector cancels (small magnitude) but the mean speed stays large.
        pos = np.array([_cell(1.0, 1.0), _cell(1.0, 1.0)])
        vel = np.array([[0.0, 0.3, 0.0], [0.0, -0.3, 0.0]])
        sff = spherical_flow_field([pos], [vel], [np.zeros(3)], n_lat=18, n_lon=36)
        assert "speed_mean" in sff
        m = np.nan_to_num(sff["magnitude"])
        s = np.nan_to_num(sff["speed_mean"])
        assert np.all(s >= m - 1e-9)
        assert float(s.max()) > float(m.max()) + 1e-6  # cancellation reduced |mean vec|

    def test_speed_mean_in_empty_return(self):
        """The empty-input path still returns a speed_mean field."""
        from bfs2.plugins._fluidization_kernels import spherical_flow_field

        assert "speed_mean" in spherical_flow_field([], [], [], n_lat=4, n_lon=8)

    def test_encode_speed_uint16_is_physical_nm_per_min(self):
        """uint16 pixel = speed[um/min] * 1000 (nm/min); recover by /1000."""
        from bfs2.plugins.plugin_spheroid_fluidization import _encode_speed_uint16

        vol = np.array([[[0.0, 0.25, 0.5]]], dtype=np.float32)
        enc = _encode_speed_uint16(vol)
        assert enc.dtype == np.uint16
        np.testing.assert_array_equal(enc.ravel(), [0, 250, 500])  # 0.25 um/min -> 250 nm/min

    def test_encode_speed_uint16_clips_at_ceiling(self):
        """Speeds above the 65.535 um/min ceiling clip, not wrap."""
        from bfs2.plugins.plugin_spheroid_fluidization import _encode_speed_uint16

        assert int(_encode_speed_uint16(np.array([[[100.0]]], dtype=np.float32)).ravel()[0]) == 65535

    def test_encode_curl_uint16_signed_affine_with_background(self):
        """Off-shell (NaN) -> 0; shell -> round(curl*scale)+offset (midpoint = 0 curl)."""
        from bfs2.plugins.plugin_spheroid_fluidization import (
            _OVERLAY_CURL_OFFSET,
            _OVERLAY_CURL_SCALE,
            _encode_curl_uint16,
        )

        vol = np.array([[[np.nan, 0.0, 1e-5, -1e-5]]], dtype=np.float32)
        enc = _encode_curl_uint16(vol)
        assert int(enc.ravel()[0]) == 0  # background
        assert int(enc.ravel()[1]) == _OVERLAY_CURL_OFFSET  # zero curl -> midpoint
        # physical recovery: (pixel - offset) / scale
        assert (int(enc.ravel()[2]) - _OVERLAY_CURL_OFFSET) / _OVERLAY_CURL_SCALE == pytest.approx(1e-5, abs=2e-6)
        assert enc.ravel()[3] < _OVERLAY_CURL_OFFSET  # negative curl below midpoint

    def test_robust_vmax_ignores_outliers(self):
        """vmax uses the ~99th percentile of speed_mean, not the max outlier."""
        from bfs2.plugins.plugin_spheroid_fluidization import _robust_speed_vmax

        base = np.full((20, 20), 0.25, dtype=float)
        base[0, :3] = 100.0  # a few fast outliers among 400 cells
        vmax = _robust_speed_vmax([{"speed_mean": base, "magnitude": base}])
        assert vmax < 10.0  # ~99th percentile excludes the outliers -> stays near 0.25

    def test_time_window_pools_more_cells(self):
        """Pooling several timepoints fills more bins than a single frame."""
        from bfs2.plugins._fluidization_kernels import spherical_flow_field

        rng = np.random.default_rng(0)

        def _frame():
            lat = rng.uniform(-60, 60, 8)
            lon = rng.uniform(-150, 150, 8)
            la, lo = np.radians(lat), np.radians(lon)
            pos = np.stack([40 * np.sin(la), 40 * np.cos(la) * np.sin(lo), 40 * np.cos(la) * np.cos(lo)], axis=1)
            return pos, rng.normal(0, 0.2, (8, 3))

        frames = [_frame() for _ in range(5)]
        pos_list = [p for p, _ in frames]
        vel_list = [v for _, v in frames]
        c = [np.zeros(3)] * 5
        single = spherical_flow_field([pos_list[2]], [vel_list[2]], [c[2]], n_lat=9, n_lon=18)
        window = spherical_flow_field(pos_list[:5], vel_list[:5], c[:5], n_lat=9, n_lon=18)
        n_single = int(np.isfinite(single["speed_mean"]).sum())
        n_window = int(np.isfinite(window["speed_mean"]).sum())
        assert n_window >= n_single


@pytest.mark.unit
class TestColormapWidget:
    """The magnitude colormap + time-window widgets are exposed."""

    def test_colormap_and_window_widgets_present(self):
        from bfs2.plugins.plugin_spheroid_fluidization import SpheroidFluidizationPlugin

        keys = {w.key for w in SpheroidFluidizationPlugin().get_widgets()}
        assert {"magnitude_colormap", "streamline_time_window", "overlay_thickness"} <= keys


# ---------------------------------------------------------------------------
# Auto-discovery helpers (UI: tracking JSON, timepoints, masks, predictions)
# ---------------------------------------------------------------------------


def _write_min_tracks_json(path: Path, timepoints: list[int]) -> Path:
    """Write a minimal tracking JSON spanning ``timepoints`` for one track."""
    pts = [{"timepoint": int(t), "object_id": 1, "track_id": 1, "centroid": [0.0, 0.0, 0.0]} for t in timepoints]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"tracks": {"1": pts}}))
    return path


@pytest.mark.unit
class TestDiscoverTrackingJsonOptions:
    def test_returns_project_relative_paths(self, tmp_path):
        scene = tmp_path / "tracked" / "masks_tracked" / "scene_S0"
        scene.mkdir(parents=True)
        (scene / "tracking_data.json").write_text("{}")
        opts = _discover_tracking_json_options(tmp_path / "tracked", tmp_path)
        assert opts == [str(Path("tracked") / "masks_tracked" / "scene_S0" / "tracking_data.json")]

    def test_prefers_filtered_variant_per_scene(self, tmp_path):
        scene = tmp_path / "tracked" / "scene_S0"
        scene.mkdir(parents=True)
        (scene / "tracking_data.json").write_text("{}")
        (scene / "tracking_data_filtered.json").write_text("{}")
        opts = _discover_tracking_json_options(tmp_path / "tracked", tmp_path)
        assert opts == [str(Path("tracked") / "scene_S0" / "tracking_data_filtered.json")]

    def test_most_recent_first(self, tmp_path):
        old = tmp_path / "tracked" / "a_S0"
        new = tmp_path / "tracked" / "b_S0"
        old.mkdir(parents=True)
        new.mkdir(parents=True)
        old_json = old / "tracking_data.json"
        new_json = new / "tracking_data.json"
        old_json.write_text("{}")
        new_json.write_text("{}")
        os.utime(old_json, (1, 1))
        os.utime(new_json, (2, 2))
        opts = _discover_tracking_json_options(tmp_path / "tracked", tmp_path)
        assert opts[0].endswith(str(Path("b_S0") / "tracking_data.json"))

    def test_missing_root_returns_empty(self, tmp_path):
        assert _discover_tracking_json_options(tmp_path / "nope", tmp_path) == []


@pytest.mark.unit
class TestScanTimepointRange:
    def test_min_max_from_json(self, tmp_path):
        path = _write_min_tracks_json(tmp_path / "t.json", [2, 5, 9])
        assert _scan_timepoint_range(path) == (2, 9)

    def test_single_timepoint_widens_to_two_handles(self, tmp_path):
        path = _write_min_tracks_json(tmp_path / "t.json", [4])
        assert _scan_timepoint_range(path) == (4, 5)

    def test_none_or_missing_returns_default(self, tmp_path):
        assert _scan_timepoint_range(None) == (0, 1)
        assert _scan_timepoint_range(tmp_path / "missing.json") == (0, 1)

    def test_empty_tracks_returns_default(self, tmp_path):
        path = tmp_path / "t.json"
        path.write_text(json.dumps({"tracks": {}}))
        assert _scan_timepoint_range(path) == (0, 1)


@pytest.mark.unit
class TestParseTimepointRange:
    def test_tuple(self):
        assert _parse_timepoint_range((3, 8)) == (3, 8)

    def test_csv_string(self):
        assert _parse_timepoint_range("3,8") == (3, 8)

    def test_orders_low_high(self):
        assert _parse_timepoint_range("8,3") == (3, 8)

    @pytest.mark.parametrize("bad", [None, "", "5", "a,b", []])
    def test_unparseable_returns_none(self, bad):
        assert _parse_timepoint_range(bad) is None


@pytest.mark.unit
class TestDiscoverPredictionsCsvOptions:
    def test_lists_predictions_relative(self, tmp_path):
        model = tmp_path / "classifier_predictions" / "rf_model"
        model.mkdir(parents=True)
        (model / "predictions.csv").write_text("object_id,predicted_class\n1,live\n")
        opts = _discover_predictions_csv_options(tmp_path)
        assert opts == [str(Path("classifier_predictions") / "rf_model" / "predictions.csv")]

    def test_missing_dir_returns_empty(self, tmp_path):
        assert _discover_predictions_csv_options(tmp_path) == []


@pytest.mark.unit
class TestDiscoverPredictionClasses:
    def test_union_excludes_uncertain(self, tmp_path):
        a = tmp_path / "a.csv"
        b = tmp_path / "b.csv"
        a.write_text("object_id,predicted_class\n1,live\n2,apoptotic\n3,uncertain\n")
        b.write_text("object_id,predicted_class\n1,debris\n2,live\n")
        assert _discover_prediction_classes([a, b]) == ["apoptotic", "debris", "live"]

    def test_unreadable_skipped(self, tmp_path):
        good = tmp_path / "g.csv"
        good.write_text("object_id,predicted_class\n1,live\n")
        assert _discover_prediction_classes([tmp_path / "missing.csv", good]) == ["live"]


@pytest.mark.unit
class TestDiscoverMaskDirAndTemplate:
    def test_builds_template_with_detected_padding(self, tmp_path):
        scene = tmp_path / "scene_S0"
        scene.mkdir()
        tracks = scene / "tracking_data.json"
        tracks.write_text("{}")
        for t in range(3):
            (scene / f"H2B_S0_P0_C1_T{t:03d}_tracked.tif").write_text("x")
        mask_dir, template = _discover_mask_dir_and_template(tracks)
        assert mask_dir == str(scene)
        assert template == "H2B_S0_P0_C1_T{t:03d}_tracked.tif"
        assert template.format(t=2) == "H2B_S0_P0_C1_T002_tracked.tif"

    def test_no_tracked_tifs_returns_none(self, tmp_path):
        scene = tmp_path / "scene_S0"
        scene.mkdir()
        tracks = scene / "tracking_data.json"
        tracks.write_text("{}")
        assert _discover_mask_dir_and_template(tracks) == (None, None)

    def test_skips_non_digit_token_files(self, tmp_path):
        scene = tmp_path / "scene_S0"
        scene.mkdir()
        tracks = scene / "tracking_data.json"
        tracks.write_text("{}")
        # A non-digit _T* file sorts first but must not abort discovery.
        (scene / "H2B_Tmax_tracked.tif").write_text("x")
        (scene / "H2B_T000_tracked.tif").write_text("x")
        mask_dir, template = _discover_mask_dir_and_template(tracks)
        assert mask_dir == str(scene)
        assert template == "H2B_T{t:03d}_tracked.tif"


@pytest.mark.unit
class TestGetWidgetsForRenderAutoDiscovery:
    def test_seeds_range_predictions_and_classes(self, tmp_path):
        scene = tmp_path / "tracked" / "masks_tracked" / "scene_S0"
        scene.mkdir(parents=True)
        _write_min_tracks_json(scene / "tracking_data.json", [0, 1, 2, 7])
        model = tmp_path / "classifier_predictions" / "rf"
        model.mkdir(parents=True)
        (model / "predictions.csv").write_text("object_id,predicted_class\n1,live\n2,apoptotic\n")

        widgets = {w.key: w for w in SpheroidFluidizationPlugin().get_widgets_for_render(tmp_path)}

        rng = widgets["timepoint_range"]
        assert rng.widget_type == "range_slider"
        assert (rng.min_value, rng.max_value) == (0, 7)
        assert rng.default == (0, 7)

        preds = widgets["predictions_csv"]
        assert preds.widget_type == "selectbox"
        assert "" in preds.options
        assert str(Path("classifier_predictions") / "rf" / "predictions.csv") in preds.options

        ref = widgets["reference_classes"]
        assert ref.widget_type == "multiselect"
        assert ref.options == ["apoptotic", "live"]

    def test_gpu_and_voxel_widget_shapes(self):
        widgets = {w.key: w for w in SpheroidFluidizationPlugin().get_widgets()}
        assert widgets["gpu_devices"].widget_type == "gpu_multiselect"
        assert widgets["voxel_size_z"].step == 0.001
        assert widgets["voxel_size_z"].format == "%.3f"
        # Legacy mask widgets removed in favour of auto-discovery.
        for gone in ("nuclei_dir", "nuclei_template", "cells_dir", "cells_template", "t_start", "t_end"):
            assert gone not in widgets
