"""Feature extraction and tracking must receive the segmentation VARIANT dir.

The segment stage hands downstream stages a per-scene dir because tracking used to run
per file. Feature extraction's `_detect_scenes` intersects SUBDIRECTORY names under
masks_dir and raw_dir, so a flat per-scene masks dir against a nested
`preprocessed/{variant}` raw dir yields zero scenes — `run_features` then reports
success with 0 objects (`bfs2/api.py`), which is why the failure was silent. Tracking
has the mirror problem: `_resolve_tracking_masks_dir` returns the hint verbatim, so a
scene dir would track one position.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from bfs2.cli import BFS2CLI, _segmentation_variant_dir


def _segmented_tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    """project, variant masks dir, per-scene masks dir."""
    project = tmp_path / "project"
    variant = project / "segmented" / "Raw_Denoised_3d_flows"
    scene = variant / "plate_S0"
    scene.mkdir(parents=True)
    (scene / "plate_S0_C0_T0000_cp_masks.tif").write_bytes(b"")
    raw_scene = project / "preprocessed" / "Raw_Denoised" / "plate_S0"
    raw_scene.mkdir(parents=True)
    (raw_scene / "plate_S0_C0_T0000.tif").write_bytes(b"")
    return project, variant, scene


def _track_params(tmp_path: Path) -> dict[str, str]:
    """Full registered defaults — tracking has many require_param keys."""
    from bfs2.config.params_io import ensure_default_params, load_params_csv

    csv_path = tmp_path / "p.csv"
    ensure_default_params(csv_path)
    params = load_params_csv(csv_path)
    params["voxel_xy_um"] = "0.1"
    params["voxel_z_um"] = "0.3"
    return params


@pytest.mark.unit
def test_variant_dir_walks_a_scene_dir_up_to_its_variant(tmp_path):
    project, variant, scene = _segmented_tree(tmp_path)
    assert _segmentation_variant_dir(project, scene) == variant


@pytest.mark.unit
def test_variant_dir_is_identity_for_a_variant_dir(tmp_path):
    project, variant, _ = _segmented_tree(tmp_path)
    assert _segmentation_variant_dir(project, variant) == variant


@pytest.mark.unit
def test_variant_dir_is_identity_outside_segmented(tmp_path):
    """Tracked masks and absolute user paths must pass through untouched."""
    project = tmp_path / "project"
    tracked = project / "tracked" / "Raw_Denoised_tracked"
    tracked.mkdir(parents=True)
    assert _segmentation_variant_dir(project, tracked) == tracked

    elsewhere = tmp_path / "elsewhere" / "masks"
    elsewhere.mkdir(parents=True)
    assert _segmentation_variant_dir(project, elsewhere) == elsewhere


@pytest.mark.unit
@patch("bfs2.cli.run_features")
def test_features_narrows_a_scene_hint_to_the_variant(mock_run_features, tmp_path):
    project, variant, scene = _segmented_tree(tmp_path)
    captured: dict = {}

    def _capture(request, *args, **kwargs):
        captured["masks_dir"] = request.masks_dir
        captured["raw_dir"] = request.raw_dir
        return MagicMock(success=True, features_path=project / "features" / "f.parquet", num_objects=1, num_features=1)

    mock_run_features.side_effect = _capture

    BFS2CLI()._run_batch_pipeline(
        input_path="",
        output_dir=str(project),
        stages=["features"],
        params={"feature_output_format": "parquet"},
        gpu=False,
        verbose=False,
        masks_path_hint=scene,
    )

    assert captured["masks_dir"] == variant
    assert captured["raw_dir"] == project / "preprocessed" / "Raw_Denoised"


@pytest.mark.unit
@patch("bfs2.cli.run_tracking")
def test_tracking_narrows_a_scene_hint_to_the_variant(mock_run_tracking, tmp_path):
    """_resolve_tracking_masks_dir returns the hint verbatim, so narrowing must happen
    at the call site or tracking covers a single position."""
    project, variant, scene = _segmented_tree(tmp_path)
    captured: dict = {}

    def _capture(request, *args, **kwargs):
        captured["masks_dir"] = request.masks_dir
        return MagicMock(success=True, num_tracks=0)

    mock_run_tracking.side_effect = _capture

    BFS2CLI()._run_batch_pipeline(
        input_path="",
        output_dir=str(project),
        stages=["track"],
        params=_track_params(tmp_path),
        gpu=False,
        verbose=False,
        masks_path_hint=scene,
    )

    assert captured["masks_dir"] == variant


@pytest.mark.unit
@patch("bfs2.cli.run_features")
def test_selected_scene_keys_reach_the_feature_request(mock_run_features, tmp_path):
    project, _variant, scene = _segmented_tree(tmp_path)
    captured: dict = {}

    def _capture(request, *args, **kwargs):
        captured["keys"] = request.selected_scene_keys
        return MagicMock(success=True, features_path=project / "features" / "f.parquet", num_objects=1, num_features=1)

    mock_run_features.side_effect = _capture

    BFS2CLI()._run_batch_pipeline(
        input_path="",
        output_dir=str(project),
        stages=["features"],
        params={"feature_output_format": "parquet"},
        gpu=False,
        verbose=False,
        masks_path_hint=scene,
        selected_scene_keys=["plate_S0"],
    )

    assert captured["keys"] == ["plate_S0"]


@pytest.mark.unit
@patch("bfs2.cli.run_tracking")
def test_selected_scene_keys_reach_the_tracking_request(mock_run_tracking, tmp_path):
    project, _variant, scene = _segmented_tree(tmp_path)
    captured: dict = {}

    def _capture(request, *args, **kwargs):
        captured["keys"] = request.selected_scene_keys
        return MagicMock(success=True, num_tracks=0)

    mock_run_tracking.side_effect = _capture

    BFS2CLI()._run_batch_pipeline(
        input_path="",
        output_dir=str(project),
        stages=["track"],
        params=_track_params(tmp_path),
        gpu=False,
        verbose=False,
        masks_path_hint=scene,
        selected_scene_keys=["plate_S0"],
    )

    assert captured["keys"] == ["plate_S0"]


@pytest.mark.unit
def test_tracking_auto_discovers_the_segmentation_variant(tmp_path):
    """With no artifact hint and no folder recorded in the CSV, tracking used to resolve
    to a bare `masks/` that no stage writes, so `bfs batch --stages track` failed.
    Feature extraction already auto-discovered under segmented/; tracking now matches."""
    from bfs2.cli import _resolve_tracking_masks_dir

    project, variant, _scene = _segmented_tree(tmp_path)
    assert _resolve_tracking_masks_dir(project, {}, None) == variant


@pytest.mark.unit
def test_tracking_auto_discovery_yields_to_a_configured_folder(tmp_path):
    from bfs2.cli import _resolve_tracking_masks_dir

    project, _variant, _scene = _segmented_tree(tmp_path)
    params = {"track_masks_folder": "segmented/Explicit_3d_flows"}
    assert _resolve_tracking_masks_dir(project, params, None) == project / "segmented" / "Explicit_3d_flows"


@pytest.mark.unit
def test_tracking_falls_back_to_masks_when_nothing_is_segmented(tmp_path):
    from bfs2.cli import _resolve_tracking_masks_dir

    project = tmp_path / "empty_project"
    project.mkdir()
    assert _resolve_tracking_masks_dir(project, {}, None) == project / "masks"
