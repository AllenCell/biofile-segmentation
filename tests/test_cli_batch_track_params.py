"""Headless tracking must read the CSV the way the GUI track page does.

Four asymmetries broke `bfs batch --stages track` on projects the GUI tracks fine:

- the mask channel filter ignored `lf_nuclei_channel_index`, so label-free masks
  (written as `_C{n_real_channels}_cp_masks.tif`) were filtered on the fluorescence
  index and `run_tracking` found no masks at all;
- blank `track_max_gap_dist` / `track_max_gap_dist_um` / `track_search_radius_um`
  cells raised instead of falling back to the `TrackingRequest` default;
- `track_physical_units` must keep requiring `voxel_xy_um` while tolerating a blank
  `voxel_z_um`, matching the GUI — requiring both aborted configs the GUI runs fine,
  and `request.voxel_z_um` is left as `None`;
- the `optional_param_*(..., default=X) or X` idiom rewrote an explicit 0 to X.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from bfs2.cli import BFS2CLI


def _segmented_tree(tmp_path: Path, seg_folder: str) -> tuple[Path, Path]:
    """project root, variant masks dir."""
    project = tmp_path / "project"
    variant = project / "segmented" / seg_folder
    scene = variant / "plate_S0"
    scene.mkdir(parents=True)
    (scene / "plate_S0_C2_T0000_cp_masks.tif").write_bytes(b"")
    return project, variant


def _track_params(tmp_path: Path, **overrides: str) -> dict[str, str]:
    """Full registered defaults — tracking has many require_param keys."""
    from bfs2.config.params_io import ensure_default_params, load_params_csv

    csv_path = tmp_path / "p.csv"
    ensure_default_params(csv_path)
    params = load_params_csv(csv_path)
    params["voxel_xy_um"] = "0.1"
    params["voxel_z_um"] = "0.3"
    params.update(overrides)
    return params


def _run_track(project: Path, variant: Path, params: dict[str, str]) -> dict:
    captured: dict = {}

    def _capture(request, *args, **kwargs):
        captured["request"] = request
        return MagicMock(success=True, num_tracks=0)

    with patch("bfs2.cli.run_tracking", side_effect=_capture):
        BFS2CLI()._run_batch_pipeline(
            input_path="",
            output_dir=str(project),
            stages=["track"],
            params=params,
            gpu=False,
            verbose=False,
            masks_path_hint=variant,
        )
    return captured


@pytest.mark.unit
def test_label_free_masks_track_on_the_lf_nuclei_channel(tmp_path):
    project, variant = _segmented_tree(tmp_path, "LabelFree_3d_flows")
    params = _track_params(tmp_path, nuclei_channel_index="1", lf_nuclei_channel_index="2")

    captured = _run_track(project, variant, params)

    assert captured["request"].nuclei_channel_index == 2


@pytest.mark.unit
def test_fluorescence_masks_track_on_the_nuclei_channel(tmp_path):
    project, variant = _segmented_tree(tmp_path, "Raw_Denoised_3d_flows")
    params = _track_params(tmp_path, nuclei_channel_index="1", lf_nuclei_channel_index="2")

    captured = _run_track(project, variant, params)

    assert captured["request"].nuclei_channel_index == 1


@pytest.mark.unit
def test_explicit_track_mask_channel_index_wins_over_label_free(tmp_path):
    project, variant = _segmented_tree(tmp_path, "LabelFree_3d_flows")
    params = _track_params(
        tmp_path,
        track_mask_channel_index="0",
        nuclei_channel_index="1",
        lf_nuclei_channel_index="2",
    )

    captured = _run_track(project, variant, params)

    assert captured["request"].nuclei_channel_index == 0


@pytest.mark.unit
def test_blank_track_max_gap_dist_falls_back_to_the_request_default(tmp_path):
    from bfs2.types.requests import TrackingRequest

    project, variant = _segmented_tree(tmp_path, "Raw_Denoised_3d_flows")
    params = _track_params(tmp_path, track_max_gap_dist="")

    captured = _run_track(project, variant, params)

    assert captured["request"].max_gap_distance == TrackingRequest(output_dir=project).max_gap_distance


@pytest.mark.unit
def test_blank_physical_unit_distances_fall_back_to_the_gui_defaults(tmp_path):
    """Blank µm cells use the GUI's 25/50 µm, not the pixel-domain request defaults."""
    project, variant = _segmented_tree(tmp_path, "Raw_Denoised_3d_flows")
    params = _track_params(
        tmp_path,
        track_physical_units="True",
        track_search_radius_um="",
        track_max_gap_dist_um="",
    )

    captured = _run_track(project, variant, params)

    # pages/track.py falls back to 25.0 µm / 50.0 µm; voxel_xy_um is 0.1 here.
    assert captured["request"].search_radius == pytest.approx(25.0 / 0.1)
    assert captured["request"].max_gap_distance == pytest.approx(50.0 / 0.1)


@pytest.mark.unit
def test_physical_units_without_voxel_z_um_matches_the_gui(tmp_path):
    """A blank voxel_z_um must not abort headless — the GUI runs this config fine."""
    project, variant = _segmented_tree(tmp_path, "Raw_Denoised_3d_flows")
    params = _track_params(tmp_path, track_physical_units="True", voxel_z_um="", anisotropy_ratio="3.0")

    captured = _run_track(project, variant, params)

    assert captured["request"].voxel_z_um is None


@pytest.mark.unit
def test_explicit_zero_weights_survive_into_the_request(tmp_path):
    project, variant = _segmented_tree(tmp_path, "Raw_Denoised_3d_flows")
    params = _track_params(
        tmp_path,
        track_size_weight="0",
        track_max_gap_frac="0",
        track_global_window="0",
    )

    captured = _run_track(project, variant, params)

    assert captured["request"].size_weight == 0.0
    assert captured["request"].max_gap_fraction == 0.0
    assert captured["request"].global_window == 0
