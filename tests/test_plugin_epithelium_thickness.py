"""Analytic geometry and file-contract checks for epithelial thickness."""

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.plugins.plugin_epithelium_thickness import EpitheliumThicknessPlugin, measure_axial_thickness


def test_slab_has_calibrated_thickness_and_volume():
    labels = np.zeros((8, 4, 5), dtype=np.uint16)
    labels[2:6, 1:3, 1:4] = 1
    thickness, flags, stats = measure_axial_thickness(labels, 0.5, 2.0)
    assert np.all(thickness[flags == 1] == 8.0)
    assert np.isnan(thickness[flags == 0]).all()
    assert stats["foreground_volume_um3"] == 12.0
    assert stats["projected_area_um2"] == 1.5
    assert stats["measured_columns"] == 6


def test_adjacent_cell_ids_form_continuous_tissue():
    labels = np.zeros((8, 1, 1), dtype=np.uint16)
    labels[2:4] = 1
    labels[4:6] = 7
    thickness, _, _ = measure_axial_thickness(labels, 1, 0.5)
    assert thickness.item() == 2


def test_clipped_and_gapped_columns_are_excluded():
    labels = np.zeros((8, 1, 4), dtype=np.uint16)
    labels[0:4, 0, 0] = 1
    labels[2:6, 0, 1] = 1
    labels[3, 0, 1] = 0
    labels[:, 0, 2] = 1
    labels[3, 0, 2] = 0
    labels[2:6, 0, 3] = 1
    thickness, flags, stats = measure_axial_thickness(labels, 1, 1)
    assert flags.tolist() == [[2, 3, 4, 1]]
    assert np.isnan(thickness[0, :3]).all()
    assert stats["thickness_mean_um"] == 4
    assert stats["clipped_columns"] == 2
    assert stats["discontinuous_columns"] == 2


def test_empty_mask_reports_no_measurable_tissue():
    thickness, flags, stats = measure_axial_thickness(np.zeros((3, 2, 2), dtype=bool), 1, 1)
    assert np.isnan(thickness).all()
    assert not flags.any()
    assert stats["measured_columns"] == 0
    assert np.isnan(stats["thickness_mean_um"])


@pytest.mark.parametrize(
    "labels",
    [np.zeros((2, 2)), np.zeros((2, 2, 2, 2)), np.zeros((3, 2, 2), dtype=float), -np.ones((3, 2, 2), dtype=int)],
)
def test_rejects_non_label_inputs(labels):
    with pytest.raises(ValueError):
        measure_axial_thickness(labels, 1, 1)


@pytest.mark.parametrize("spacing", [0, -1, float("nan"), float("inf")])
def test_rejects_invalid_calibration(spacing):
    with pytest.raises(ValueError, match="Voxel sizes"):
        measure_axial_thickness(np.zeros((3, 2, 2), dtype=bool), 1, spacing)


def test_plugin_writes_maps_and_per_volume_table(tmp_path):
    labels = np.zeros((6, 4, 5), dtype=np.uint16)
    labels[1:4] = 1
    source = tmp_path / "labels"
    source.mkdir()
    tifffile.imwrite(source / "scene0_tp1_cp_masks.tif", labels, photometric="minisblack")
    plugin = EpitheliumThicknessPlugin()
    params = {**plugin.get_default_params(), "labels_path": "labels", "voxel_xy_um": 0.5, "voxel_z_um": 2}
    result = plugin.run(params, tmp_path, {})
    assert result.success, result.error_message
    table = pd.read_csv(result.output_paths["metrics_csv"])
    assert table.loc[0, "thickness_mean_um"] == 6
    assert all(a.path.exists() for a in result.artifacts)
    assert {a.kind for a in result.artifacts} == {"arrays", "labels", "tables"}


def test_plugin_requires_calibration_and_matching_files(tmp_path):
    plugin = EpitheliumThicknessPlugin()
    params = plugin.get_default_params()
    assert not plugin.run(params, tmp_path, {}).success
    params.update(labels_path="missing", voxel_xy_um=1, voxel_z_um=1)
    result = plugin.run(params, tmp_path, {})
    assert not result.success
    assert "No label TIFFs" in result.error_message


def test_plugin_runs_through_public_api_and_writes_manifest(tmp_path):
    import json

    from bfs2.api import run_plugins
    from bfs2.types.requests import PluginsRequest

    labels = np.zeros((6, 4, 5), dtype=np.uint16)
    labels[1:4] = 1
    tifffile.imwrite(tmp_path / "tissue.tif", labels, photometric="minisblack")
    plugin = EpitheliumThicknessPlugin()
    result = run_plugins(
        PluginsRequest(
            output_dir=tmp_path,
            plugin_names=[plugin.name],
            plugin_params={plugin.plugin_id: {"labels_path": "tissue.tif", "voxel_xy_um": 0.5, "voxel_z_um": 2.0}},
        )
    )
    assert result.success, result.error_message
    assert result.plugins_run == [plugin.name]
    manifest = json.loads(result.manifests_written[0].read_text(encoding="utf-8"))
    assert manifest
    assert result.artifacts is not None
    assert any("tables" in key for key in result.artifacts.outputs)
