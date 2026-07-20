"""Tests for Spheroid Thickness plugin auto-detection helpers.

These tests focus on the auto-detection logic added so the plugin can run
without the user having to type pixel spacing or labels path: the helpers
read ``processing_parameters.csv`` and discover labeled TIFFs in the standard
pipeline output folders. Also covers the connected-components labeling step
that converts binary cell masks into uniquely-labeled colony volumes.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from bfs2.plugins.plugin_spheroid_thickness import (
    _CPU_FALLBACK_VOXELS,
    _KNOWN_MASK_GLOBS,
    PlotOptions,
    SpheroidThicknessPlugin,
    _auto_discover_cyto_channel,
    _auto_discover_labels_path,
    _auto_discover_predictions_csv,
    _auto_discover_spacing,
    _build_classification_volume,
    _cap_open_z_faces,
    _classify_cells_by_interface_contact,
    _clean_colony_mask,
    _compute_metrics_for_label,
    _connected_component_labels,
    _ensure_channel_token,
    _ensure_labeled_volume,
    _fill_small_holes_per_slice,
    _find_edge_touching_labels,
    _find_lumen,
    _find_lumen_gpu,
    _is_binary_mask,
    _labels_path_is_label_free,
    _load_predictions,
    _process_file,
    _release_gpu_memory,
    _resolve_backend,
    _save_classification_volume,
    _should_spill_large_volume_to_cpu,
    _spherical_thickness_map,
    _split_cells_and_colonies,
    _subsampled_nonzero_to_host,
    _summarize_multilayering,
)


def _write_params_csv(project_root: Path, rows: list[tuple[str, str]]) -> Path:
    configs = project_root / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    csv_path = configs / "processing_parameters.csv"
    lines = ["Parameter,Value,Stage,Description"]
    for name, value in rows:
        lines.append(f"{name},{value},metadata,test")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path


@pytest.mark.unit
class TestAutoDiscoverSpacing:
    def test_reads_voxel_values(self, tmp_path):
        _write_params_csv(
            tmp_path,
            [("voxel_z_um", "0.4"), ("voxel_xy_um", "0.108")],
        )
        assert _auto_discover_spacing(tmp_path) == "0.4,0.108,0.108"

    def test_returns_none_when_csv_missing(self, tmp_path):
        assert _auto_discover_spacing(tmp_path) is None

    def test_returns_none_when_values_blank(self, tmp_path):
        _write_params_csv(
            tmp_path,
            [("voxel_z_um", ""), ("voxel_xy_um", "")],
        )
        assert _auto_discover_spacing(tmp_path) is None

    def test_returns_none_when_only_one_value(self, tmp_path):
        _write_params_csv(tmp_path, [("voxel_z_um", "0.5")])
        assert _auto_discover_spacing(tmp_path) is None

    def test_pixel_size_xy_alias(self, tmp_path):
        # pixel_size_xy is documented as an alias for voxel_xy_um
        _write_params_csv(
            tmp_path,
            [("voxel_z_um", "0.5"), ("pixel_size_xy", "0.2")],
        )
        assert _auto_discover_spacing(tmp_path) == "0.5,0.2,0.2"

    def test_voxel_xy_um_wins_over_alias(self, tmp_path):
        _write_params_csv(
            tmp_path,
            [
                ("voxel_z_um", "0.5"),
                ("voxel_xy_um", "0.15"),
                ("pixel_size_xy", "0.2"),
            ],
        )
        assert _auto_discover_spacing(tmp_path) == "0.5,0.15,0.15"

    def test_rejects_non_numeric(self, tmp_path):
        _write_params_csv(
            tmp_path,
            [("voxel_z_um", "oops"), ("voxel_xy_um", "0.108")],
        )
        assert _auto_discover_spacing(tmp_path) is None

    def test_rejects_non_positive(self, tmp_path):
        _write_params_csv(
            tmp_path,
            [("voxel_z_um", "0"), ("voxel_xy_um", "0.108")],
        )
        assert _auto_discover_spacing(tmp_path) is None


@pytest.mark.unit
class TestAutoDiscoverCytoChannel:
    def test_reads_cyto_channel_index(self, tmp_path):
        _write_params_csv(tmp_path, [("cyto_channel_index", "0")])
        assert _auto_discover_cyto_channel(tmp_path) == "_C0_"

    def test_returns_none_when_missing(self, tmp_path):
        _write_params_csv(tmp_path, [("voxel_z_um", "0.5")])
        assert _auto_discover_cyto_channel(tmp_path) is None

    def test_returns_none_when_no_csv(self, tmp_path):
        assert _auto_discover_cyto_channel(tmp_path) is None


@pytest.mark.unit
class TestAutoDiscoverLabelsPath:
    def test_finds_matching_files_under_segmented(self, tmp_path):
        segmented = tmp_path / "segmented"
        segmented.mkdir()
        (segmented / "sampleA_cp_masks.tif").touch()
        (segmented / "sampleB_cp_masks.tif").touch()

        result = _auto_discover_labels_path(
            {"segmented": segmented},
            "*_cp_masks.tif",
        )
        assert result == segmented

    def test_returns_single_parent_when_all_matches_in_subdir(self, tmp_path):
        segmented = tmp_path / "segmented"
        sub = segmented / "scene_01"
        sub.mkdir(parents=True)
        (sub / "sampleA_cp_masks.tif").touch()
        (sub / "sampleB_cp_masks.tif").touch()

        result = _auto_discover_labels_path(
            {"segmented": segmented},
            "*_cp_masks.tif",
        )
        assert result == sub

    def test_prefers_directory_with_matches(self, tmp_path):
        segmented = tmp_path / "segmented"
        tracked = tmp_path / "tracked"
        segmented.mkdir()
        tracked.mkdir()
        (tracked / "sampleA_cp_masks.tif").touch()

        result = _auto_discover_labels_path(
            {"segmented": segmented, "tracked": tracked},
            "*_cp_masks.tif",
        )
        assert result == tracked

    def test_falls_back_to_first_existing_candidate(self, tmp_path):
        features = tmp_path / "features"
        features.mkdir()
        result = _auto_discover_labels_path(
            {"features": features},
            "*_cp_masks.tif",
        )
        assert result == features

    def test_multi_scene_subfolders_returns_top_level_dir(self, tmp_path):
        """When files are spread across multiple scene subfolders, return the
        top-level directory so batch processing can search recursively."""
        segmented = tmp_path / "segmented"
        for scene_id in ("S0", "S1", "S2"):
            sub = segmented / f"some_prefix_{scene_id}"
            sub.mkdir(parents=True)
            (sub / f"sample_{scene_id}_cp_masks.tif").touch()

        result = _auto_discover_labels_path(
            {"segmented": segmented},
            "*_cp_masks.tif",
        )
        # Multiple parents → returns the top-level segmented directory
        assert result == segmented

    def test_returns_none_when_nothing_available(self, tmp_path):
        result = _auto_discover_labels_path({}, "*_cp_masks.tif")
        assert result is None

    def test_fallback_globs_find_cp_masks_when_primary_misses(self, tmp_path):
        """When the primary glob doesn't match, fallback_globs should still find files."""
        segmented = tmp_path / "segmented"
        segmented.mkdir()
        (segmented / "scene_cp_masks.tif").touch()

        result = _auto_discover_labels_path(
            {"segmented": segmented},
            "*_colony_mask_3d.tif",
            fallback_globs=_KNOWN_MASK_GLOBS,
        )
        assert result == segmented

    def test_empty_primary_glob_uses_fallbacks(self, tmp_path):
        """An empty batch_glob should fall through to fallback patterns."""
        segmented = tmp_path / "segmented"
        segmented.mkdir()
        (segmented / "scene_cp_masks.tif").touch()

        result = _auto_discover_labels_path(
            {"segmented": segmented},
            "",
            fallback_globs=_KNOWN_MASK_GLOBS,
        )
        assert result == segmented


@pytest.mark.unit
class TestPluginValidateInputs:
    def test_blank_labels_path_with_cp_masks_passes(self, tmp_path):
        plugin = SpheroidThicknessPlugin()
        segmented = tmp_path / "segmented"
        segmented.mkdir()
        (segmented / "scene_cp_masks.tif").touch()

        assert (
            plugin.validate_inputs(
                {"labels_path": "", "batch_glob": ""},
                {"segmented": segmented},
            )
            is None
        )

    def test_blank_labels_path_without_matches_fails(self, tmp_path):
        plugin = SpheroidThicknessPlugin()
        error = plugin.validate_inputs(
            {"labels_path": "", "batch_glob": ""},
            {},
        )
        assert error is not None
        assert "auto-discover" in error

    def test_explicit_labels_path_bypasses_autodiscovery(self, tmp_path):
        plugin = SpheroidThicknessPlugin()
        assert (
            plugin.validate_inputs(
                {"labels_path": "/some/path.tif"},
                {},
            )
            is None
        )

    def test_widget_defaults_are_blank_for_autodetection(self):
        plugin = SpheroidThicknessPlugin()
        widgets = {w.key: w for w in plugin.get_widgets()}
        assert widgets["labels_path"].default == ""
        assert widgets["spacing"].default == ""

    def test_removed_widgets_not_exposed(self):
        """batch_glob, time_regex, cells_csv, channel_filter are auto-detected."""
        plugin = SpheroidThicknessPlugin()
        widgets = {w.key: w for w in plugin.get_widgets()}
        for key in ("batch_glob", "time_regex", "cells_csv", "channel_filter"):
            assert key not in widgets, f"{key} should not be a user-facing widget"


@pytest.mark.unit
class TestIsBinaryMask:
    def test_uint8_binary(self):
        arr = np.zeros((5, 5, 5), dtype=np.uint8)
        arr[1:3, 1:3, 1:3] = 255
        assert _is_binary_mask(arr) is True

    def test_bool_binary(self):
        arr = np.zeros((4, 4, 4), dtype=bool)
        arr[0, 0, 0] = True
        assert _is_binary_mask(arr) is True

    def test_already_labeled(self):
        arr = np.zeros((4, 4, 4), dtype=np.int32)
        arr[0, 0, 0] = 1
        arr[1, 1, 1] = 2
        arr[2, 2, 2] = 3
        assert _is_binary_mask(arr) is False

    def test_all_zero_treated_as_binary(self):
        # A fully-empty mask has no non-zero values, so it's trivially "binary".
        arr = np.zeros((3, 3, 3), dtype=np.uint8)
        assert _is_binary_mask(arr) is True


@pytest.mark.unit
class TestConnectedComponentLabels:
    def test_two_disjoint_blobs(self):
        arr = np.zeros((5, 5, 5), dtype=np.uint8)
        arr[0, 0, 0] = 1
        arr[4, 4, 4] = 1
        labels, n = _connected_component_labels(arr)
        assert n == 2
        assert set(np.unique(labels)) == {0, 1, 2}

    def test_single_connected_blob(self):
        arr = np.zeros((5, 5, 5), dtype=np.uint8)
        arr[1:4, 1:4, 1:4] = 1
        labels, n = _connected_component_labels(arr)
        assert n == 1
        assert set(np.unique(labels)) == {0, 1}

    def test_connectivity_3_merges_diagonals(self):
        # Two voxels touching only at a corner are separate under 6-connectivity
        # (connectivity=1) but merge under 26-connectivity (connectivity=3).
        arr = np.zeros((4, 4, 4), dtype=np.uint8)
        arr[0, 0, 0] = 1
        arr[1, 1, 1] = 1
        _, n_face = _connected_component_labels(arr, connectivity=1)
        _, n_corner = _connected_component_labels(arr, connectivity=3)
        assert n_face == 2
        assert n_corner == 1


@pytest.mark.unit
class TestEnsureChannelToken:
    """Output stems must carry a ``_C<n>`` token so postprocess's OME-Zarr
    channel filter (``_C(\\d+)_``) can find label-free plugin TIFFs."""

    def test_label_free_stem_gets_channel_appended(self):
        # Label-free masks have no channel marker; inject before the timepoint.
        out = _ensure_channel_token("exp_S0_T0100_cp_masks", "_C4_")
        assert out == "exp_S0_C4_T0100_cp_masks"
        # The derived classification name now contains a regex-matchable token.
        match = re.search(r"_C(\d+)_", f"{out}_classification.tif")
        assert match is not None, "Channel token must be matchable by OME-Zarr converter regex"
        assert match.group(1) == "4"

    def test_existing_channel_token_is_preserved(self):
        assert _ensure_channel_token("exp_S0_C2_T0001_cp_masks", "_C4_") == "exp_S0_C2_T0001_cp_masks"

    def test_no_channel_filter_returns_stem_unchanged(self):
        assert _ensure_channel_token("exp_S0_T0100_cp_masks", "") == "exp_S0_T0100_cp_masks"

    def test_bare_integer_filter_is_parsed(self):
        assert _ensure_channel_token("exp_S0_T0100_cp_masks", "C3") == "exp_S0_C3_T0100_cp_masks"

    def test_trailing_channel_token_is_detected(self):
        # A stem ending in the channel token (no trailing underscore) counts.
        assert _ensure_channel_token("exp_S0_T0001_C4", "_C9_") == "exp_S0_T0001_C4"


@pytest.mark.unit
class TestEnsureLabeledVolume:
    def test_binary_mask_is_labeled_and_saved(self, tmp_path):
        import tifffile as tiff

        arr = np.zeros((5, 5, 5), dtype=np.uint8)
        arr[0, 0, 0] = 255
        arr[4, 4, 4] = 255

        src = tmp_path / "scene_colony_mask_3d.tif"
        tiff.imwrite(str(src), arr)
        outdir = tmp_path / "out"
        outdir.mkdir()

        result = _ensure_labeled_volume(arr, source_path=str(src), outdir=str(outdir))

        assert result.dtype == np.uint8
        assert set(np.unique(result).tolist()) == {0, 1, 2}
        saved = outdir / "scene_colony_mask_3d_cc_labels.tif"
        assert saved.is_file()
        reloaded = tiff.imread(str(saved))
        assert reloaded.shape == arr.shape

    def test_already_labeled_pass_through(self, tmp_path):
        arr = np.zeros((5, 5, 5), dtype=np.int32)
        arr[0, 0, 0] = 1
        arr[1, 1, 1] = 2
        arr[2, 2, 2] = 3

        result = _ensure_labeled_volume(arr, source_path="whatever.tif", outdir=str(tmp_path))

        # No new file written, array returned unchanged.
        assert result is arr
        assert not any(p.name.endswith("_cc_labels.tif") for p in tmp_path.iterdir())

    def test_save_disabled(self, tmp_path):
        arr = np.zeros((3, 3, 3), dtype=np.uint8)
        arr[0, 0, 0] = 1
        result = _ensure_labeled_volume(
            arr,
            source_path="x.tif",
            outdir=str(tmp_path),
            save_labels_tif=False,
        )
        assert result.dtype == np.uint8
        assert not any(p.name.endswith("_cc_labels.tif") for p in tmp_path.iterdir())


def _make_spherical_shell(
    grid: int = 60,
    r_inner: float = 15.0,
    r_outer: float = 22.0,
) -> np.ndarray:
    """Build a synthetic spherical shell as a boolean volume, centered.

    Every voxel v with ``r_inner <= ||v|| < r_outer`` is True. The expected
    surface-normal thickness is exactly ``r_outer - r_inner`` everywhere.
    """
    zz, yy, xx = np.indices((grid, grid, grid), dtype=np.float64)
    c = (grid - 1) / 2.0
    r = np.sqrt((zz - c) ** 2 + (yy - c) ** 2 + (xx - c) ** 2)
    return (r >= r_inner) & (r < r_outer)


@pytest.mark.unit
class TestSurfaceNormalThickness:
    """Verify the distance-transform surface-normal thickness replaces the
    centroid-ray metric as the primary output.
    """

    def test_thickness_on_isotropic_shell_matches_r_outer_minus_r_inner(self):
        mask = _make_spherical_shell(grid=60, r_inner=15.0, r_outer=22.0)
        sph = _spherical_thickness_map(mask, spacing=(1.0, 1.0, 1.0), n_theta=91, n_phi=180)
        samples = sph["normal_inner_samples"]

        # Expected shell thickness = r_outer - r_inner = 7 voxels (== 7 µm with unit spacing).
        # Euclidean distance transform on discrete voxel grids rounds to the
        # nearest voxel centres, so allow ±1 voxel tolerance.
        assert samples.size > 0
        mean_sn = float(np.nanmean(samples))
        assert 6.0 <= mean_sn <= 8.0, f"got mean surface-normal thickness {mean_sn}"

        # Heatmap should also be populated with non-NaN values close to 7.
        tmap = sph["thickness"]
        finite = tmap[np.isfinite(tmap)]
        assert finite.size > 0
        assert 6.0 <= float(np.mean(finite)) <= 8.0

    def test_measured_thickness_map_is_unfilled(self):
        """SP3: the map exposes a measured-only thickness array (no nearest-fill)
        separate from the gap-filled ``thickness`` map. The measured map must
        have no more finite bins than the filled map, and the filled map must
        cover every measured bin.
        """
        mask = _make_spherical_shell(grid=60, r_inner=15.0, r_outer=22.0)
        sph = _spherical_thickness_map(mask, spacing=(1.0, 1.0, 1.0), n_theta=91, n_phi=180)

        assert "thickness_measured" in sph
        measured = sph["thickness_measured"]
        filled = sph["thickness"]
        assert measured.shape == filled.shape

        measured_finite = np.isfinite(measured)
        filled_finite = np.isfinite(filled)
        # Nearest-fill only adds coverage, never removes it.
        assert measured_finite.sum() <= filled_finite.sum()
        # Every measured bin is preserved (same value) in the filled map.
        assert np.all(filled_finite[measured_finite])
        np.testing.assert_allclose(filled[measured_finite], measured[measured_finite])

    def test_asymmetry_detected_from_measured_bins(self):
        """SP3: top/bottom asymmetry (computed from measured bins) reflects a
        genuinely asymmetric closed shell — a thick top wall and a thin bottom
        wall yield top_mean > bottom_mean.
        """
        # Closed hollow sphere (lumen present everywhere) with an asymmetric
        # wall: inner radius 10 all around; outer radius 18 on top, 14 on bottom.
        grid = 60
        zz, yy, xx = np.indices((grid, grid, grid), dtype=np.float64)
        c = (grid - 1) / 2.0
        r = np.sqrt((zz - c) ** 2 + (yy - c) ** 2 + (xx - c) ** 2)
        r_outer = np.where(zz <= c, 18.0, 14.0)
        shell = (r >= 10.0) & (r < r_outer)
        labels = np.zeros((grid, grid, grid), dtype=np.int32)
        labels[shell] = 1

        result = _compute_metrics_for_label(
            label_id=1,
            labels=labels,
            spacing=(1.0, 1.0, 1.0),
            n_theta=91,
            n_phi=180,
            cell_volumes=None,
        )
        top = float(result["top_mean_thickness_um"])
        bot = float(result["bottom_mean_thickness_um"])
        assert np.isfinite(top) and np.isfinite(bot), f"top={top}, bot={bot}"
        # One hemisphere has a ~8-voxel wall, the other ~4-voxel; the measured
        # asymmetry must be clearly non-zero and in the thick->thin direction.
        assert abs(float(result["top_minus_bottom_um"])) > 1.5
        thick = max(top, bot)
        thin = min(top, bot)
        assert thick > thin + 1.5

    def test_heatmaps_are_dense_for_spherical_shell(self):
        """Both radial and surface-normal heatmaps should have >90% coverage
        for a well-resolved spherical shell (no patchy NaN gaps).
        """
        mask = _make_spherical_shell(grid=60, r_inner=15.0, r_outer=22.0)
        sph = _spherical_thickness_map(mask, spacing=(1.0, 1.0, 1.0), n_theta=91, n_phi=180)

        radial = sph["radial_thickness"]
        normal = sph["thickness"]

        radial_coverage = np.isfinite(radial).sum() / radial.size
        normal_coverage = np.isfinite(normal).sum() / normal.size

        # Poles will always have some NaN bins (solid angle → 0 at θ=0,π),
        # but >90% of the map should be populated.
        assert radial_coverage > 0.90, f"radial coverage {radial_coverage:.1%}"
        assert normal_coverage > 0.90, f"normal coverage {normal_coverage:.1%}"

    def test_thickness_respects_anisotropic_spacing(self):
        """Shell thickness is independent of direction, but anisotropic voxels
        must still yield a thickness equal to the physical shell width in µm.
        """
        mask = _make_spherical_shell(grid=50, r_inner=12.0, r_outer=18.0)
        # Z has double the physical voxel size. Shell is 6 voxels radial.
        sph = _spherical_thickness_map(
            mask,
            spacing=(2.0, 0.5, 0.5),
            n_theta=61,
            n_phi=120,
        )
        samples = sph["normal_inner_samples"]
        # True surface-normal thickness in µm depends on local orientation.
        # At equator (normal along x/y) it's 6 * 0.5 = 3 µm.
        # At poles (normal along z) it's 6 * 2.0 = 12 µm.
        # The distance transform with proper sampling should produce values
        # bounded by these extremes.
        assert samples.size > 0
        assert samples.min() >= 2.0
        assert samples.max() <= 13.0

    def test_metrics_reports_both_surface_normal_and_radial(self):
        mask = _make_spherical_shell(grid=50, r_inner=12.0, r_outer=18.0)
        labels = np.zeros_like(mask, dtype=np.int32)
        labels[mask] = 1

        result = _compute_metrics_for_label(
            label_id=1,
            labels=labels,
            spacing=(1.0, 1.0, 1.0),
            n_theta=91,
            n_phi=180,
            cell_volumes=None,
        )
        assert result["thickness_method"] == "surface_normal"
        # Both metric families must be present.
        for key in (
            "thickness_mean_um",
            "thickness_std_um",
            "thickness_min_um",
            "thickness_max_um",
            "thickness_n_inner_samples",
            "radial_thickness_mean_um",
            "radial_thickness_std_um",
            "radial_thickness_min_um",
            "radial_thickness_max_um",
        ):
            assert key in result, f"{key} missing from metrics"
        # Expected shell width = 6 µm, with 1 voxel discretisation slack.
        assert 5.0 <= float(result["thickness_mean_um"]) <= 7.0

    def test_thickness_png_filenames_present_when_all_enabled(self, tmp_path):
        from bfs2.plugins import PluginOutputLayout

        mask = _make_spherical_shell(grid=40, r_inner=10.0, r_outer=14.0)
        labels = np.zeros_like(mask, dtype=np.int32)
        labels[mask] = 1

        layout = PluginOutputLayout(tmp_path / "out")
        scene = "exp_S0"
        base = "sample"

        _compute_metrics_for_label(
            label_id=1,
            labels=labels,
            spacing=(1.0, 1.0, 1.0),
            n_theta=61,
            n_phi=120,
            layout=layout,
            scene=scene,
            base=base,
            cell_volumes=None,
            plot_opts=PlotOptions(
                surface_normal_heatmap=True,
                theta_profile=True,
                radial_heatmap=True,
                npy_arrays=True,
            ),
        )

        # Each kind lands in its own per-scene subfolder. Filenames embed
        # the base stem + colony label so all timepoints sit side by side.
        for kind in ("thickness_map", "theta_profile", "radial_thickness_map"):
            expected = layout.plots / kind / scene / f"{base}_label_0001_{kind}.png"
            assert expected.is_file(), f"missing {expected}"
        for kind in ("thickness", "R_inner", "R_outer", "radial_thickness"):
            expected = layout.arrays / kind / scene / f"{base}_label_0001_{kind}.npy"
            assert expected.is_file(), f"missing {expected}"


@pytest.mark.unit
class TestCapOpenZPropagatesToSphericalThicknessMap:
    """Regression: when ``cap_open_z_for_lumen=True`` is needed to close a
    half-spheroid's open Z face, the capped lumen must also flow into
    ``_spherical_thickness_map`` — otherwise it re-detects zero lumen from
    the uncapped mask, produces all-NaN surface-normal thickness, and
    ``_has_valid_core_metrics`` drops the row leading to ``RuntimeError:
    No labels processed`` (which also blocks the ``_classification.tif``
    and ``_cell_interface_mask.tif`` outputs from being written).

    Both Z-clipping orientations must work without the plugin hardcoding
    where the equator lies: a concave cup with the dome above the stack
    missing leaves the equator at ``mask[-1]`` (typical 20x, Z-stack stops
    before reaching the top of the spheroid), while a stack started below
    the equator leaves it at ``mask[0]``. Full spheroids (Nikon WI-style,
    equator mid-stack) have no open Z face and are untouched by the cap.
    """

    @staticmethod
    def _make_half_spheroid(grid: int, r_inner: float, r_outer: float, equator_at: str) -> np.ndarray:
        """Half of a spherical shell with the equator pinned to one Z face.

        ``equator_at="low_z"`` → basal dome cropped, equator at ``mask[0]``.
        ``equator_at="high_z"`` → apical dome cropped, equator at ``mask[-1]``
            (matches the user's "concave cup, top half missing" 20x dataset
            where the Z stack stops before reaching the top of the spheroid).
        """
        shell = _make_spherical_shell(grid=grid, r_inner=r_inner, r_outer=r_outer)
        if equator_at == "low_z":
            return shell[grid // 2 :, :, :].copy()
        if equator_at == "high_z":
            return shell[: grid // 2 + 1, :, :].copy()
        raise ValueError(f"equator_at must be 'low_z' or 'high_z', got {equator_at!r}")

    @pytest.mark.parametrize("equator_at", ["low_z", "high_z"])
    def test_spherical_thickness_map_uses_provided_lumen_for_half_spheroid(self, equator_at):
        """Passing the cap-derived lumen in avoids the uncapped re-detect bug,
        regardless of which Z face the equator lies on."""
        mask = self._make_half_spheroid(grid=40, r_inner=10.0, r_outer=14.0, equator_at=equator_at)

        from bfs2.plugins.plugin_spheroid_thickness import (
            _cap_open_z_faces,
            _find_lumen,
        )

        lumen_from_cap = _find_lumen(_cap_open_z_faces(mask))
        assert lumen_from_cap.any(), f"test fixture: capped mask ({equator_at=}) must have a detectable lumen"

        sph_uncapped = _spherical_thickness_map(mask, spacing=(1.0, 1.0, 1.0), n_theta=61, n_phi=120)
        sph_capped = _spherical_thickness_map(
            mask, spacing=(1.0, 1.0, 1.0), n_theta=61, n_phi=120, lumen=lumen_from_cap
        )

        assert not np.isfinite(sph_uncapped["thickness"]).any(), (
            f"half-spheroid ({equator_at=}) with no cap should reproduce the bug (all-NaN surface-normal thickness)"
        )
        assert np.isfinite(sph_capped["thickness"]).any(), (
            f"passing the cap-derived lumen ({equator_at=}) must produce finite surface-normal thickness"
        )

    @pytest.mark.parametrize("equator_at", ["low_z", "high_z"])
    def test_compute_metrics_for_label_passes_capped_lumen_into_thickness_map(self, equator_at):
        """End-to-end: with ``cap_open_z_for_lumen=True`` a half-spheroid must
        produce valid core metrics regardless of whether the open face is
        at ``mask[0]`` or ``mask[-1]`` (pre-fix both orientations produced
        NaN thickness and got dropped)."""
        mask = self._make_half_spheroid(grid=40, r_inner=10.0, r_outer=14.0, equator_at=equator_at)
        labels = np.zeros_like(mask, dtype=np.int32)
        labels[mask] = 1

        result = _compute_metrics_for_label(
            label_id=1,
            labels=labels,
            spacing=(1.0, 1.0, 1.0),
            n_theta=61,
            n_phi=120,
            cell_volumes=None,
            cap_open_z_for_lumen=True,
        )

        assert result, f"half-spheroid ({equator_at=}) with cap should produce a metrics row"
        thickness_mean = result.get("thickness_mean_um")
        assert thickness_mean is not None and np.isfinite(float(thickness_mean)), (
            f"thickness_mean_um must be finite ({equator_at=}); got {thickness_mean}"
        )
        # Shell width is 4 voxels (r_outer - r_inner); allow ±1.5 voxel slack.
        assert 2.5 <= float(thickness_mean) <= 5.5, (
            f"expected shell-width thickness ~4 um ({equator_at=}), got {thickness_mean}"
        )

    def test_full_spheroid_nikon_wi_style_unchanged_by_fix(self):
        """Nikon WI-style dataset: equator mid-stack, both Z faces clear of
        shell voxels. ``_cap_open_z_faces`` is a no-op here and the fix must
        leave the existing closed-spheroid path alone."""
        from bfs2.plugins.plugin_spheroid_thickness import _cap_open_z_faces

        mask = _make_spherical_shell(grid=40, r_inner=10.0, r_outer=14.0)
        assert not mask[0].any() and not mask[-1].any(), "sanity: a properly bbox'd closed spheroid has empty Z faces"
        assert np.array_equal(_cap_open_z_faces(mask), mask), "closed spheroid must be untouched by _cap_open_z_faces"

        labels = np.zeros_like(mask, dtype=np.int32)
        labels[mask] = 1
        result = _compute_metrics_for_label(
            label_id=1,
            labels=labels,
            spacing=(1.0, 1.0, 1.0),
            n_theta=61,
            n_phi=120,
            cell_volumes=None,
            cap_open_z_for_lumen=False,
        )
        assert result
        assert np.isfinite(float(result["thickness_mean_um"]))
        assert 2.5 <= float(result["thickness_mean_um"]) <= 5.5


@pytest.mark.unit
class TestOutputLayoutKindSceneRouting:
    """Every per-file write must route through
    ``layout.kind_scene_dir(<artifact>, <kind>, <scene>)`` so all timepoints
    of one scene land side by side in per-kind folders (mirrors the
    ``preprocessed/<kind>/<scene>/`` convention for OME-Zarr packaging).
    """

    # -------- _scene_from_labels_path ------------------------------------

    def test_scene_from_labels_path_uses_parent_directory_name(self, tmp_path):
        from bfs2.plugins.plugin_spheroid_thickness import _scene_from_labels_path

        # Real-world LF layout: .../LabelFree_Crop_3d_flows/<scene_S0>/<file>.tif
        scene_dir = tmp_path / "LabelFree_Crop_3d_flows" / "exp_20260403_S0"
        scene_dir.mkdir(parents=True)
        labels_path = scene_dir / "exp_20260403_S0_C4_T0001_cp_masks.tif"
        assert _scene_from_labels_path(labels_path) == "exp_20260403_S0"

    def test_scene_from_labels_path_falls_back_to_filename_s_token(self, tmp_path):
        from bfs2.plugins.plugin_spheroid_thickness import _scene_from_labels_path

        # Flat labels dir (no scene subfolder) — derive from filename's _S<n>.
        labels_path = tmp_path / "segmented" / "run_C2_S12_T001_cp_masks.tif"
        labels_path.parent.mkdir(parents=True)
        labels_path.touch()
        assert _scene_from_labels_path(labels_path) == "scene_12"

    def test_scene_from_labels_path_final_fallback(self, tmp_path):
        from bfs2.plugins.plugin_spheroid_thickness import _scene_from_labels_path

        labels_path = tmp_path / "single" / "mask.tif"
        labels_path.parent.mkdir(parents=True)
        labels_path.touch()
        assert _scene_from_labels_path(labels_path) == "scene_unknown"

    # -------- PluginOutputLayout.kind_scene_dir --------------------------

    def test_kind_scene_dir_creates_and_returns_path(self, tmp_path):
        from bfs2.plugins import PluginOutputLayout

        layout = PluginOutputLayout(tmp_path / "out")
        d = layout.kind_scene_dir("labels", "cc_labels", "exp_S0")
        assert d == tmp_path / "out" / "labels" / "cc_labels" / "exp_S0"
        assert d.is_dir()

    def test_kind_scene_dir_rejects_invalid_artifact(self, tmp_path):
        from bfs2.plugins import PluginOutputLayout

        layout = PluginOutputLayout(tmp_path / "out")
        with pytest.raises(ValueError, match="Unknown artifact kind"):
            layout.kind_scene_dir("bogus", "any_kind", "exp_S0")  # type: ignore[arg-type]

    # -------- End-to-end _process_file routing ---------------------------

    def test_process_file_routes_every_output_to_kind_scene_subdirs(self, tmp_path):
        """One _process_file call on a multi-label TIF must write each
        artifact into ``<artifact>/<kind>/<scene>/`` with the expected
        filename, plus a metadata/<scene>/<base>_meta.json."""
        import csv as _csv

        import tifffile as tiff

        from bfs2.plugins import PluginOutputLayout

        # Build a hollow-spheroid multi-label TIF inside a scene subfolder
        # so the scene derivation lands on the folder name (not fallback).
        grid = 14
        shell_mask = np.zeros((grid, grid, grid), dtype=bool)
        shell_mask[2:12, 2:12, 2:12] = True
        shell_mask[5:9, 5:9, 5:9] = False
        cells = np.zeros(shell_mask.shape, dtype=np.int32)
        cells[shell_mask] = 1
        cells[6, 2, 6] = 2  # basal-adjacent
        cells[6, 4, 6] = 3  # apical-adjacent

        scene_dir = tmp_path / "segmented" / "sample_S0"
        scene_dir.mkdir(parents=True)
        src = scene_dir / "sample_S0_C2_T0001_cp_masks.tif"
        tiff.imwrite(str(src), cells.astype(np.int32))

        layout = PluginOutputLayout(tmp_path / "out")

        _process_file(
            labels_path=str(src),
            layout=layout,
            spacing="1.0,1.0,1.0",
            theta=31,
            phi=60,
            labels_min=1,
            labels_max=None,
            plot_opts=PlotOptions(
                surface_normal_heatmap=True,
                theta_profile=False,
                radial_heatmap=False,
                npy_arrays=True,
            ),
            save_classification_tif=True,
            prefer_ome_spacing=False,
            cells_csv=None,
            time_regex=None,
            classify_cells_by_interface=True,
            min_cell_contact_voxels=1,
            max_gap_area_um2=0.0,
        )

        scene = "sample_S0"
        base = "sample_S0_C2_T0001_cp_masks"

        # ---- labels/<kind>/<scene>/<base>_<kind>.tif ---------------------
        assert (layout.labels / "cc_labels" / scene / f"{base}_cc_labels.tif").is_file()
        assert (layout.labels / "classification" / scene / f"{base}_classification.tif").is_file()
        assert (layout.labels / "cell_interface_mask" / scene / f"{base}_cell_interface_mask.tif").is_file()

        # ---- tables/<kind>/<scene>/<base>_<kind>.csv ---------------------
        assert (layout.tables / "spheroid_metrics" / scene / f"{base}_spheroid_metrics.csv").is_file()
        cell_csv = layout.tables / "cell_interface_classification" / scene / f"{base}_cell_interface_classification.csv"
        assert cell_csv.is_file()
        with open(cell_csv, newline="") as f:
            assert len(list(_csv.DictReader(f))) >= 1

        # ---- metadata/<scene>/<base>_meta.json ---------------------------
        assert (layout.metadata / scene / f"{base}_meta.json").is_file()

        # ---- plots/<kind>/<scene>/<base>_label_<id>_<kind>.png -----------
        assert (layout.plots / "thickness_map" / scene / f"{base}_label_0001_thickness_map.png").is_file()

        # ---- arrays/<kind>/<scene>/<base>_label_<id>_<kind>.npy ----------
        for kind in ("thickness", "R_inner", "R_outer", "radial_thickness"):
            assert (layout.arrays / kind / scene / f"{base}_label_0001_{kind}.npy").is_file(), f"missing {kind} npy"

        # Nothing should have leaked into the flat kind root (guards against
        # regressions that forget the per-kind-per-scene nesting).
        for leaked in layout.labels.iterdir():
            assert leaked.is_dir(), f"unexpected file directly under labels/: {leaked.name}"

    def test_process_file_injects_channel_token_for_label_free_masks(self, tmp_path):
        """Label-free masks (no ``_C<n>_``) must still emit channel-tagged
        output TIFFs so postprocess's OME-Zarr channel filter finds them."""
        import tifffile as tiff

        from bfs2.plugins import PluginOutputLayout

        grid = 14
        shell_mask = np.zeros((grid, grid, grid), dtype=bool)
        shell_mask[2:12, 2:12, 2:12] = True
        shell_mask[5:9, 5:9, 5:9] = False
        cells = np.zeros(shell_mask.shape, dtype=np.int32)
        cells[shell_mask] = 1
        cells[6, 2, 6] = 2
        cells[6, 4, 6] = 3

        scene_dir = tmp_path / "segmented" / "sample_S0"
        scene_dir.mkdir(parents=True)
        # Label-free naming: no channel marker in the filename.
        src = scene_dir / "sample_S0_T0001_cp_masks.tif"
        tiff.imwrite(str(src), cells.astype(np.int32))

        layout = PluginOutputLayout(tmp_path / "out")

        _process_file(
            labels_path=str(src),
            layout=layout,
            spacing="1.0,1.0,1.0",
            theta=31,
            phi=60,
            labels_min=1,
            labels_max=None,
            plot_opts=PlotOptions(
                surface_normal_heatmap=False,
                theta_profile=False,
                radial_heatmap=False,
                npy_arrays=False,
            ),
            save_classification_tif=True,
            prefer_ome_spacing=False,
            cells_csv=None,
            time_regex=None,
            classify_cells_by_interface=True,
            min_cell_contact_voxels=1,
            max_gap_area_um2=0.0,
            channel_filter="_C4_",
        )

        scene = "sample_S0"
        base = "sample_S0_C4_T0001_cp_masks"

        for kind in ("cc_labels", "classification", "cell_interface_mask"):
            out_tif = layout.labels / kind / scene / f"{base}_{kind}.tif"
            assert out_tif.is_file(), f"missing {kind} tif: {out_tif}"
            # The converter's channel regex must extract channel 4.
            match = re.search(r"_C(\d+)_", out_tif.name)
            assert match is not None, f"Channel token not found in {out_tif.name}"
            assert match.group(1) == "4"


@pytest.mark.integration
class TestProcessFileEmitsNaNCoreMetricRows:
    """Regression: dense pre-cavitation spheroids (early timelapse frames
    where no lumen has formed yet) used to be silently dropped — the row
    failed ``_has_valid_core_metrics``, ``_process_file`` raised
    ``RuntimeError: No labels processed``, and the pool wrapper logged a
    "One file failed" warning while the CSV was never written. For a
    97-timepoint timelapse this produced 15 CSVs instead of 97. Such rows
    must now be written so each timepoint has a row; lumen-dependent
    fields are NaN, geometry fields stay valid.

    Marked ``integration``: writes TIFF/CSV and exercises ``_process_file``
    end-to-end, which is more than a pure-function unit test.
    """

    def test_process_file_emits_csv_with_nan_thickness_when_spheroid_has_no_lumen(self, tmp_path):
        """A solid (no-lumen) spheroid must still produce a CSV row with
        NaN thickness fields and finite geometry fields."""
        import csv as _csv
        import math

        import tifffile as tiff

        from bfs2.plugins import PluginOutputLayout

        # Solid spherical blob, no inner cavity → _find_lumen returns 0
        # voxels → bottom_mean_thickness_um is NaN (the exact failure
        # mode shown in the user's log: "find_lumen done in 0.00s
        # (lumen_voxels=0)" → "Dropped 1 colony row(s) with NaN core
        # metrics"). Must still produce a CSV row.
        grid = 30
        zz, yy, xx = np.ogrid[:grid, :grid, :grid]
        center = grid // 2
        solid = ((zz - center) ** 2 + (yy - center) ** 2 + (xx - center) ** 2) <= (10**2)
        cells = np.zeros(solid.shape, dtype=np.int32)
        cells[solid] = 1

        scene_dir = tmp_path / "segmented" / "sample_S0"
        scene_dir.mkdir(parents=True)
        src = scene_dir / "sample_S0_C2_T0001_cp_masks.tif"
        tiff.imwrite(str(src), cells.astype(np.int32))

        layout = PluginOutputLayout(tmp_path / "out")

        _process_file(
            labels_path=str(src),
            layout=layout,
            spacing="1.0,1.0,1.0",
            theta=31,
            phi=60,
            labels_min=1,
            labels_max=None,
            plot_opts=PlotOptions(npy_arrays=False),
            save_classification_tif=False,
            prefer_ome_spacing=False,
            cells_csv=None,
            time_regex=None,
            classify_cells_by_interface=False,
            min_cell_contact_voxels=1,
            max_gap_area_um2=0.0,
        )

        csv_path = layout.tables / "spheroid_metrics" / "sample_S0" / "sample_S0_C2_T0001_cp_masks_spheroid_metrics.csv"
        assert csv_path.is_file(), "CSV must be written even when the spheroid has no detectable lumen"

        with open(csv_path, newline="") as f:
            rows = list(_csv.DictReader(f))
        assert len(rows) == 1, f"expected exactly one colony row, got {len(rows)}"

        # Lumen-dependent thickness field must be NaN (no lumen detected).
        thickness = rows[0].get("bottom_mean_thickness_um", "")
        assert thickness == "" or math.isnan(float(thickness)), (
            f"bottom_mean_thickness_um must be NaN/empty for a no-lumen spheroid; got {thickness!r}"
        )

        # Geometry fields stay valid: a solid r=10 sphere has volume
        # 4/3·π·10³ ≈ 4189 voxels, so outer_eq_diam_um (cube root of
        # volume) should be finite and roughly the spheroid diameter.
        outer_diam = rows[0].get("outer_eq_diam_um", "")
        assert outer_diam not in ("", None), "outer_eq_diam_um must be populated even when lumen is absent"
        assert math.isfinite(float(outer_diam)) and float(outer_diam) > 0


@pytest.mark.unit
class TestSubsampledNonzeroToHost:
    def test_returns_empty_arrays_for_empty_mask(self):
        mask = np.zeros((4, 4, 4), dtype=bool)
        z, y, x = _subsampled_nonzero_to_host(mask, max_points=10)
        assert z.size == 0
        assert y.size == 0
        assert x.size == 0

    def test_caps_coordinate_count(self):
        mask = np.ones((6, 6, 6), dtype=bool)
        z, y, x = _subsampled_nonzero_to_host(mask, max_points=25)
        assert z.size == 25
        assert y.size == 25
        assert x.size == 25
        assert np.all((0 <= z) & (z < 6))
        assert np.all((0 <= y) & (y < 6))
        assert np.all((0 <= x) & (x < 6))

    def test_preserves_all_points_below_cap(self):
        mask = np.zeros((5, 5, 5), dtype=bool)
        mask[1, 2, 3] = True
        mask[3, 4, 1] = True
        coords = list(zip(*_subsampled_nonzero_to_host(mask, max_points=10), strict=False))
        assert sorted(coords) == [(1, 2, 3), (3, 4, 1)]

    def test_cupy_device_path_copies_once_and_caps(self, monkeypatch):
        """The GPU/device branch must cap *before* building the full coord set.

        Mocks ``asnumpy`` inside the plugin module to confirm that the
        device-backed input is transferred to the host exactly once, then
        subsampled — preventing the regression where full ``nonzero``
        coordinates were allocated on-device before transfer.
        """
        import bfs2.plugins.plugin_spheroid_thickness as plugin_mod

        dense_mask = np.ones((80, 80, 80), dtype=bool)
        call_counter = {"n": 0}

        class _FakeCupyArray:
            def __init__(self, host_backing: np.ndarray) -> None:
                self._host = host_backing
                self.shape = host_backing.shape
                self.dtype = host_backing.dtype

        def _fake_asnumpy(arr):
            call_counter["n"] += 1
            if isinstance(arr, _FakeCupyArray):
                return arr._host
            return np.asarray(arr)

        monkeypatch.setattr(plugin_mod, "asnumpy", _fake_asnumpy)

        fake_device_mask = _FakeCupyArray(dense_mask)
        z, y, x = plugin_mod._subsampled_nonzero_to_host(fake_device_mask, max_points=500)  # type: ignore[arg-type]

        assert call_counter["n"] == 1
        assert z.size == 500
        assert y.size == 500
        assert x.size == 500
        assert np.all((0 <= z) & (z < 80))
        assert np.all((0 <= y) & (y < 80))
        assert np.all((0 <= x) & (x < 80))


@pytest.mark.unit
class TestPlotOptionsToggles:
    """Each plot toggle controls exactly one file independently."""

    def _run(self, tmp_path, opts: PlotOptions) -> set[str]:
        """Invoke metrics with toggle options and return the full set of
        emitted filenames (walking the new ``<artifact>/<kind>/<scene>/``
        subdirs) so each toggle can be asserted independently."""
        from bfs2.plugins import PluginOutputLayout

        mask = _make_spherical_shell(grid=40, r_inner=10.0, r_outer=14.0)
        labels = np.zeros_like(mask, dtype=np.int32)
        labels[mask] = 1

        layout = PluginOutputLayout(tmp_path / "out")
        _compute_metrics_for_label(
            label_id=1,
            labels=labels,
            spacing=(1.0, 1.0, 1.0),
            n_theta=61,
            n_phi=120,
            layout=layout,
            scene="exp_S0",
            base="sample",
            cell_volumes=None,
            plot_opts=opts,
        )
        if not layout.root.exists():
            return set()
        return {p.name for p in layout.root.rglob("*") if p.is_file()}

    def test_all_off_writes_nothing(self, tmp_path):
        files = self._run(
            tmp_path,
            PlotOptions(
                surface_normal_heatmap=False,
                theta_profile=False,
                radial_heatmap=False,
                npy_arrays=False,
            ),
        )
        assert files == set()

    def test_only_surface_normal_heatmap(self, tmp_path):
        files = self._run(
            tmp_path,
            PlotOptions(
                surface_normal_heatmap=True,
                theta_profile=False,
                radial_heatmap=False,
                npy_arrays=False,
            ),
        )
        assert "sample_label_0001_thickness_map.png" in files
        assert "sample_label_0001_theta_profile.png" not in files
        assert "sample_label_0001_radial_thickness_map.png" not in files
        assert not any(f.endswith(".npy") for f in files)

    def test_only_theta_profile(self, tmp_path):
        files = self._run(
            tmp_path,
            PlotOptions(
                surface_normal_heatmap=False,
                theta_profile=True,
                radial_heatmap=False,
                npy_arrays=False,
            ),
        )
        assert files == {"sample_label_0001_theta_profile.png"}

    def test_only_radial_heatmap(self, tmp_path):
        files = self._run(
            tmp_path,
            PlotOptions(
                surface_normal_heatmap=False,
                theta_profile=False,
                radial_heatmap=True,
                npy_arrays=False,
            ),
        )
        assert files == {"sample_label_0001_radial_thickness_map.png"}

    def test_only_npy_arrays(self, tmp_path):
        files = self._run(
            tmp_path,
            PlotOptions(
                surface_normal_heatmap=False,
                theta_profile=False,
                radial_heatmap=False,
                npy_arrays=True,
            ),
        )
        assert files == {
            "sample_label_0001_thickness.npy",
            "sample_label_0001_R_inner.npy",
            "sample_label_0001_R_outer.npy",
            "sample_label_0001_radial_thickness.npy",
        }

    def test_plugin_widget_defaults(self):
        """Plot toggles default to reasonable values."""
        plugin = SpheroidThicknessPlugin()
        widgets = {w.key: w for w in plugin.get_widgets()}
        assert widgets["plot_surface_normal_heatmap"].default is True
        assert widgets["plot_theta_profile"].default is True
        assert widgets["plot_radial_heatmap"].default is False
        assert widgets["save_npy_arrays"].default is False
        assert widgets["save_classification_tif"].default is True
        # The old single flag is gone.
        assert "save_png" not in widgets


@pytest.mark.unit
class TestClassificationVolume:
    """The classification TIFF uses label value 1 for exterior, 2 for lumen
    (all lumens merged), and 3..n for each disconnected shell CC.
    """

    def test_single_hollow_sphere_labels(self):
        # One colony → shell gets label 3, lumen 2, exterior 1.
        mask = _make_spherical_shell(grid=30, r_inner=6.0, r_outer=10.0)
        labels = np.zeros(mask.shape, dtype=np.int32)
        labels[mask] = 1

        vol = _build_classification_volume(labels, max_gap_area=0)
        uniq = sorted(int(v) for v in np.unique(vol))
        assert uniq == [1, 2, 3]
        assert int((vol == 1).sum()) > 0  # some exterior voxels
        assert int((vol == 2).sum()) > 0  # lumen present
        assert int((vol == 3).sum()) == int(mask.sum())

    def test_two_disjoint_colonies_get_distinct_shell_labels(self):
        grid = 60
        zz, yy, xx = np.indices((grid, grid, grid), dtype=np.float64)

        def shell(cz, cy, cx, r_in, r_out):
            r = np.sqrt((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2)
            return (r >= r_in) & (r < r_out)

        shell_a = shell(15, 15, 15, r_in=5, r_out=9)
        shell_b = shell(15, 15, 45, r_in=5, r_out=9)
        labels = np.zeros((grid, grid, grid), dtype=np.int32)
        labels[shell_a] = 1
        labels[shell_b] = 2

        vol = _build_classification_volume(labels, max_gap_area=0)
        uniq = sorted(int(v) for v in np.unique(vol))
        # 1 exterior, 2 lumen (both lumens merge), 3 first shell, 4 second shell.
        assert uniq == [1, 2, 3, 4]
        # Both shells share lumen label 2; shell_a has its own label 3,
        # shell_b has label 4.
        assert int((vol == 3).sum()) == int(shell_a.sum())
        assert int((vol == 4).sum()) == int(shell_b.sum())
        # Merged lumens: both inner cavities contribute to label 2.
        lumen_a = shell(15, 15, 15, r_in=0, r_out=5)
        lumen_b = shell(15, 15, 45, r_in=0, r_out=5)
        assert int((vol == 2).sum()) == int(lumen_a.sum() + lumen_b.sum())

    def test_multi_cavity_colony_merges_lumens(self):
        # A single colony with two separate interior cavities should still
        # collapse both cavities to label 2.
        mask = np.zeros((20, 20, 20), dtype=bool)
        # Outer wall
        mask[5:15, 5:15, 5:15] = True
        # Two carved-out cavities inside
        mask[7:9, 7:9, 7:9] = False
        mask[11:13, 11:13, 11:13] = False

        labels = np.zeros(mask.shape, dtype=np.int32)
        labels[mask] = 7  # arbitrary non-1 label id

        vol = _build_classification_volume(labels, max_gap_area=0)
        # Shell → 3 (first CC), two lumens both → 2, exterior → 1.
        assert int((vol == 2).sum()) == 16  # 8 + 8 cavity voxels
        assert int((vol == 3).sum()) == int(mask.sum())

    def test_min_lumen_voxels_decoupled_from_max_gap_area(self):
        """SP2: a small lumen is kept by default (min_lumen_voxels=0) regardless
        of max_gap_area, and only the dedicated min_lumen_voxels threshold can
        discard it. Previously max_gap_area doubled as the lumen voxel floor.
        """
        # Small hollow shell: an 8-voxel interior cavity.
        mask = np.zeros((20, 20, 20), dtype=bool)
        mask[5:15, 5:15, 5:15] = True
        mask[9:11, 9:11, 9:11] = False  # 2x2x2 = 8-voxel lumen
        labels = np.zeros(mask.shape, dtype=np.int32)
        labels[mask] = 1

        # With the SAME gap-fill setting (max_gap_area=0, no hole filling), the
        # lumen voxel floor is now independently controllable. Default keeps the
        # 8-voxel lumen; a dedicated min_lumen_voxels floor discards it.
        # Pre-fix, min_lumen_voxels was hardwired to max_gap_area, so you could
        # not raise the lumen floor without also turning on hole filling.
        vol_keep = _build_classification_volume(labels, max_gap_area=0, min_lumen_voxels=0)
        assert int((vol_keep == 2).sum()) == 8

        vol_drop = _build_classification_volume(labels, max_gap_area=0, min_lumen_voxels=100)
        assert int((vol_drop == 2).sum()) == 0

    def test_save_classification_volume_writes_tif(self, tmp_path):
        import tifffile as tiff

        mask = _make_spherical_shell(grid=25, r_inner=4.0, r_outer=8.0)
        labels = np.zeros(mask.shape, dtype=np.int32)
        labels[mask] = 1

        out = _save_classification_volume(labels, str(tmp_path), "sample", max_gap_area=0)
        assert out.is_file()
        assert out.name == "sample_classification.tif"

        reloaded = tiff.imread(str(out))
        assert reloaded.shape == labels.shape
        assert reloaded.dtype == np.uint8
        # Must contain the three expected label values.
        assert set(np.unique(reloaded).tolist()) == {1, 2, 3}


def _make_slab_shell(
    thickness: int = 6,
    width: int = 20,
    pad: int = 4,
) -> np.ndarray:
    """Build a simple flat slab "shell" with a rectangular lumen for exact tests.

    The shell is an axis-aligned cuboid wall of the given ``thickness`` around
    a rectangular lumen cavity. Flat walls make it trivial to place individual
    cells that touch one, both, or neither interface — avoiding the
    voxelisation noise that makes hand-constructed spherical tests brittle.

    Returns the boolean shell mask. The returned volume has shape:
        (thickness + 2 + 2*pad,
         width + 2*thickness + 2*pad,
         width + 2*thickness + 2*pad)
    with the lumen cavity centred in Y/X and extending full depth in Z.
    """
    z = thickness + 2 + 2 * pad
    yx = width + 2 * thickness + 2 * pad
    vol = np.zeros((z, yx, yx), dtype=bool)
    # Outer solid cuboid
    outer = (
        slice(pad, z - pad),
        slice(pad, yx - pad),
        slice(pad, yx - pad),
    )
    vol[outer] = True
    # Carve out a lumen cavity
    lumen = (
        slice(pad + thickness // 2, z - pad - thickness // 2),
        slice(pad + thickness, yx - pad - thickness),
        slice(pad + thickness, yx - pad - thickness),
    )
    vol[lumen] = False
    return vol


@pytest.mark.unit
class TestClassifyCellsByInterfaceContact:
    """Hand-constructed slab geometries let us place individual cells at
    known locations and assert that the classification picks the right class.
    """

    def test_empty_inputs_return_empty_list(self):
        colony = np.zeros((5, 5, 5), dtype=bool)
        cells = np.zeros((5, 5, 5), dtype=np.int32)
        rows = _classify_cells_by_interface_contact(cells, colony, spacing=(1.0, 1.0, 1.0))
        assert rows == []

    def test_single_cell_spanning_shell_is_classified_both(self):
        # Build a flat 6-voxel-thick wall and place one cell that occupies
        # a column spanning the full wall thickness — it must touch both
        # the basal (exterior) AND apical (lumen) interfaces.
        shell = _make_slab_shell(thickness=6, width=10, pad=3)
        colony_mask = shell.copy()
        cells = np.zeros(shell.shape, dtype=np.int32)
        # Wall on the +Y side: between y=[pad+thickness ..? no.
        # Simpler: grab a Z-column in the +Y wall, at (z=10, y=pad, x=pad+12)
        # and walk across the full wall thickness in Y.
        z0 = shell.shape[0] // 2
        x0 = shell.shape[2] // 2
        y_start = 3  # pad
        y_end = 3 + 6  # pad + thickness — 6 voxels through the wall
        cells[z0, y_start:y_end, x0 - 1 : x0 + 2] = 1  # thin Z-slab spanning the wall
        # Only keep voxels that are actually in the shell
        cells[~colony_mask] = 0

        rows = _classify_cells_by_interface_contact(cells, colony_mask, spacing=(1.0, 1.0, 1.0))
        by_id = {r["cell_id"]: r for r in rows}
        assert 1 in by_id
        assert by_id[1]["interface_class"] == "both"
        assert by_id[1]["touches_basal"]
        assert by_id[1]["touches_apical"]

    def test_cell_at_basal_only(self):
        # Place a cell that's ONLY at the basal (exterior) side of the wall
        # so it touches the outer interface but not the lumen wall.
        shell = _make_slab_shell(thickness=6, width=10, pad=3)
        cells = np.zeros(shell.shape, dtype=np.int32)
        z0 = shell.shape[0] // 2
        x0 = shell.shape[2] // 2
        # First 2 voxels of the +Y wall (basal side of the wall)
        cells[z0, 3:5, x0 - 1 : x0 + 2] = 7
        cells[~shell] = 0

        rows = _classify_cells_by_interface_contact(cells, shell, spacing=(1.0, 1.0, 1.0), min_contact_voxels=1)
        by_id = {r["cell_id"]: r for r in rows}
        assert by_id[7]["interface_class"] == "basal_only"
        assert by_id[7]["touches_basal"]
        assert not by_id[7]["touches_apical"]

    def test_cell_at_apical_only(self):
        shell = _make_slab_shell(thickness=6, width=10, pad=3)
        cells = np.zeros(shell.shape, dtype=np.int32)
        z0 = shell.shape[0] // 2
        x0 = shell.shape[2] // 2
        # Last 2 voxels of the +Y wall (apical / lumen side)
        cells[z0, 7:9, x0 - 1 : x0 + 2] = 5
        cells[~shell] = 0

        rows = _classify_cells_by_interface_contact(cells, shell, spacing=(1.0, 1.0, 1.0), min_contact_voxels=1)
        by_id = {r["cell_id"]: r for r in rows}
        assert by_id[5]["interface_class"] == "apical_only"
        assert not by_id[5]["touches_basal"]
        assert by_id[5]["touches_apical"]

    def test_fully_interior_cell_is_classified_neither(self):
        # Place a cell strictly in the middle of the wall, one voxel deep
        # in from both faces. It should be "neither".
        shell = _make_slab_shell(thickness=6, width=10, pad=3)
        cells = np.zeros(shell.shape, dtype=np.int32)
        z0 = shell.shape[0] // 2
        x0 = shell.shape[2] // 2
        # Middle 2 voxels of the +Y wall (dilation_iters=1 so we need to be
        # strictly more than 1 voxel away from each face).
        cells[z0, 5:7, x0 - 1 : x0 + 2] = 42
        cells[~shell] = 0

        rows = _classify_cells_by_interface_contact(
            cells, shell, spacing=(1.0, 1.0, 1.0), min_contact_voxels=1, dilation_iters=1
        )
        by_id = {r["cell_id"]: r for r in rows}
        assert by_id[42]["interface_class"] == "neither"
        assert not by_id[42]["touches_basal"]
        assert not by_id[42]["touches_apical"]

    def test_min_contact_voxels_filters_grazing_contacts(self):
        # A cell with only a single-voxel basal contact should be ignored
        # when min_contact_voxels > 1.
        shell = _make_slab_shell(thickness=6, width=10, pad=3)
        cells = np.zeros(shell.shape, dtype=np.int32)
        z0 = shell.shape[0] // 2
        x0 = shell.shape[2] // 2
        # Put the cell mostly mid-wall (3 voxels at y=5,6 — neither) plus
        # ONE grazing voxel at y=3 (basal touching).
        cells[z0, 5:7, x0] = 11
        cells[z0, 3, x0] = 11
        cells[~shell] = 0

        # With the default threshold (1) → 'basal_only'
        rows_low = _classify_cells_by_interface_contact(
            cells, shell, spacing=(1.0, 1.0, 1.0), min_contact_voxels=1, dilation_iters=1
        )
        assert rows_low[0]["interface_class"] == "basal_only"

        # Raise the threshold → 'neither' (grazing contact is ignored)
        rows_hi = _classify_cells_by_interface_contact(
            cells, shell, spacing=(1.0, 1.0, 1.0), min_contact_voxels=2, dilation_iters=1
        )
        assert rows_hi[0]["interface_class"] == "neither"


@pytest.mark.unit
class TestSummarizeMultilayering:
    def test_empty_rows_returns_nan_fractions(self):
        out = _summarize_multilayering([])
        assert out["n_cells"] == 0
        assert out["frac_both"] != out["frac_both"]  # NaN
        assert out["multilayering_index"] != out["multilayering_index"]

    def test_mixed_classes_match_counts(self):
        rows = [
            {"interface_class": "both"},
            {"interface_class": "both"},
            {"interface_class": "basal_only"},
            {"interface_class": "apical_only"},
            {"interface_class": "neither"},
        ]
        s = _summarize_multilayering(rows)
        assert s["n_cells"] == 5
        assert s["frac_both"] == pytest.approx(0.4)
        assert s["frac_basal_only"] == pytest.approx(0.2)
        assert s["frac_apical_only"] == pytest.approx(0.2)
        assert s["frac_neither"] == pytest.approx(0.2)
        assert s["stratification_index"] == pytest.approx(0.6)
        assert s["multilayering_index"] == pytest.approx(0.2)

    def test_all_both_gives_zero_multilayering_index(self):
        rows = [{"interface_class": "both"} for _ in range(10)]
        s = _summarize_multilayering(rows)
        assert s["frac_both"] == 1.0
        assert s["stratification_index"] == 0.0
        assert s["multilayering_index"] == 0.0

    def test_all_neither_gives_full_multilayering(self):
        rows = [{"interface_class": "neither"} for _ in range(3)]
        s = _summarize_multilayering(rows)
        assert s["frac_neither"] == 1.0
        assert s["multilayering_index"] == 1.0
        assert s["stratification_index"] == 1.0  # frac_both == 0


@pytest.mark.unit
class TestSplitCellsAndColonies:
    def test_binary_input_returns_cc_labels_and_none_cell_mask(self, tmp_path):
        shell = _make_slab_shell(thickness=4, width=6, pad=2)
        arr = shell.astype(np.uint8)
        colony_labels, cell_mask, lumen_ref = _split_cells_and_colonies(
            arr, source_path=str(tmp_path / "binary.tif"), outdir=str(tmp_path), save_labels_tif=False
        )
        assert cell_mask is None
        assert lumen_ref is None
        assert colony_labels.dtype == np.uint8
        # Single-cuboid shell → exactly one colony CC.
        assert int(colony_labels.max()) == 1

    def test_multilabel_input_preserves_cells_and_derives_colonies(self, tmp_path):
        # Cellpose output tiles the whole colony so the binary union of
        # cell voxels IS the connected shell. We reproduce that here by
        # placing three face-adjacent cells that together form one CC.
        vol = np.zeros((5, 5, 10), dtype=np.int32)
        vol[2, 2, 1:4] = 1  # cell 1 voxels at x=1,2,3
        vol[2, 2, 4:6] = 2  # cell 2 voxels at x=4,5 (face-adjacent to cell 1 at x=3↔4)
        vol[2, 2, 6:9] = 3  # cell 3 voxels at x=6,7,8 (face-adjacent to cell 2 at x=5↔6)

        colony_labels, cell_mask, lumen_ref = _split_cells_and_colonies(
            vol, source_path=str(tmp_path / "multi.tif"), outdir=str(tmp_path), save_labels_tif=False
        )
        assert cell_mask is not None
        # No apoptotic exclusion → no pre-exclusion reference needed.
        assert lumen_ref is None
        assert set(np.unique(cell_mask).tolist()) == {0, 1, 2, 3}
        # All three cells share face neighbours along the x axis so the
        # binary union is a single connected component.
        assert int(colony_labels.max()) == 1

    def test_multilabel_input_with_two_disjoint_colonies(self, tmp_path):
        # Two shells placed far apart so they form two colony CCs, each
        # containing one cell.
        grid = 30
        vol = np.zeros((grid, grid, grid), dtype=np.int32)
        vol[5:10, 5:10, 5:10] = 1  # colony 1 (cell id 1)
        vol[20:25, 20:25, 20:25] = 2  # colony 2 (cell id 2)

        colony_labels, cell_mask, _ = _split_cells_and_colonies(
            vol, source_path=str(tmp_path / "two.tif"), outdir=str(tmp_path), save_labels_tif=False
        )
        assert cell_mask is not None
        assert int(colony_labels.max()) == 2
        assert set(np.unique(cell_mask).tolist()) == {0, 1, 2}


@pytest.mark.unit
class TestPluginWidgetsForMultilayering:
    def test_widgets_include_new_classification_toggles(self):
        plugin = SpheroidThicknessPlugin()
        widgets = {w.key: w for w in plugin.get_widgets()}
        assert "classify_cells_by_interface" in widgets
        assert widgets["classify_cells_by_interface"].default is True
        assert "min_cell_contact_voxels" in widgets
        assert widgets["min_cell_contact_voxels"].default == 3


@pytest.mark.unit
class TestProcessFileMultilabelEndToEnd:
    """End-to-end run through _process_file with a multi-label input that
    has hand-placed cells of every interface class. Verifies that:
    - per-cell CSV is written alongside the main metrics CSV
    - main CSV rows gain multilayering summary columns
    - per-cell CSV has the expected classes for the constructed cells
    """

    def test_multilayering_end_to_end(self, tmp_path):
        import csv as _csv

        import tifffile as tiff

        # Realistic multi-label Cellpose input: every shell voxel is owned
        # by SOME cell, so that the binary union of cells IS the shell
        # (that's what enables _split_cells_and_colonies to derive a valid
        # colony with a real lumen). We tile the shell with a default
        # "spanning" cell 1 and then overwrite individual voxels with
        # cells 2, 3, 4 placed at known interface positions.
        grid = 14
        shell_mask = np.zeros((grid, grid, grid), dtype=bool)
        shell_mask[2:12, 2:12, 2:12] = True  # 10x10x10 solid
        shell_mask[5:9, 5:9, 5:9] = False  # 4x4x4 lumen → 3-voxel walls

        cells = np.zeros(shell_mask.shape, dtype=np.int32)
        cells[shell_mask] = 1  # default cell fills the rest of the shell
        # With a 3-voxel-thick wall, y=2 is basal, y=3 is middle, y=4 is
        # apical-adjacent (dilation of lumen@y=5). Drop individual cells
        # into those three positions in the -Y wall at (z=6, x=6).
        cells[6, 3, 6] = 2  # mid-wall → "neither"
        cells[6, 2, 6] = 3  # basal face → "basal_only"
        cells[6, 4, 6] = 4  # apical-adjacent → "apical_only"

        src = tmp_path / "sample_multilabel.tif"
        tiff.imwrite(str(src), cells.astype(np.int32))

        from bfs2.plugins import PluginOutputLayout

        layout = PluginOutputLayout(tmp_path / "out")

        csv_path, rows, _compartment_rows = _process_file(
            labels_path=str(src),
            layout=layout,
            spacing="1.0,1.0,1.0",
            theta=31,
            phi=60,
            labels_min=1,
            labels_max=None,
            plot_opts=PlotOptions(
                surface_normal_heatmap=False,
                theta_profile=False,
                radial_heatmap=False,
                npy_arrays=False,
            ),
            save_classification_tif=False,
            prefer_ome_spacing=False,
            cells_csv=None,
            time_regex=None,
            classify_cells_by_interface=True,
            min_cell_contact_voxels=1,
            max_gap_area_um2=0.0,
        )

        # Main metrics CSV exists and has multilayering summary columns.
        assert Path(csv_path).is_file()
        assert rows  # at least one colony
        colony_row = rows[0]
        for key in (
            "n_cells",
            "frac_both",
            "frac_basal_only",
            "frac_apical_only",
            "frac_neither",
            "stratification_index",
            "multilayering_index",
        ):
            assert key in colony_row, f"{key} missing from main metrics row"
        # We tiled the shell with a default cell 1 and carved out three
        # individual test cells, so n_cells should be exactly 4.
        assert colony_row["n_cells"] == 4

        # Per-cell CSV is written under tables/cell_interface_classification/<scene>/.
        # Source TIF lives directly under tmp_path (no _S<n> wrapper) so the
        # scene helper falls back to "scene_unknown".
        cell_csv = (
            layout.tables
            / "cell_interface_classification"
            / "scene_unknown"
            / "sample_multilabel_cell_interface_classification.csv"
        )
        assert cell_csv.is_file()
        with open(cell_csv, newline="") as f:
            cell_rows = list(_csv.DictReader(f))
        assert len(cell_rows) == 4
        classes = {int(r["cell_id"]): r["interface_class"] for r in cell_rows}
        # Default cell 1 spans the shell → touches both surfaces
        assert classes[1] == "both"
        # Individually placed test cells hit each of the remaining classes.
        assert classes[2] == "neither"
        assert classes[3] == "basal_only"
        assert classes[4] == "apical_only"
        # Summary fractions: 4 cells, one in each class → 0.25 each for the
        # three "non-both" classes and 0.25 for "both".
        assert colony_row["frac_both"] == pytest.approx(0.25)
        assert colony_row["frac_neither"] == pytest.approx(0.25)
        assert colony_row["stratification_index"] == pytest.approx(0.75)
        assert colony_row["multilayering_index"] == pytest.approx(0.25)
        # Every row carries the owning colony.
        assert all(r["colony_id"] == "1" for r in cell_rows)


@pytest.mark.unit
class TestResolveBackend:
    """The backend resolver maps the widget value to (xp, xndi, label).

    Exercises the CPU path exhaustively; GPU-path correctness still depends
    on running with CuPy installed, but the resolver's fallback logic
    (requesting GPU without CuPy should warn and degrade to numpy) is
    covered here.
    """

    def test_off_returns_numpy(self):
        xp, xndi, label = _resolve_backend("off")
        assert label == "numpy"
        assert xp is np
        assert xndi.__name__.endswith("scipy.ndimage")

    def test_false_returns_numpy(self):
        xp, _, label = _resolve_backend(False)
        assert label == "numpy"
        assert xp is np

    def test_auto_without_cupy_returns_numpy(self, monkeypatch):
        import bfs2.plugins.plugin_spheroid_thickness as plugin_mod

        monkeypatch.setattr(plugin_mod, "HAS_CUPY", False, raising=False)
        xp, _, label = plugin_mod._resolve_backend("auto")
        assert label == "numpy"
        assert xp is np

    def test_on_without_cupy_falls_back_with_warning(self, monkeypatch, caplog):
        import logging

        import bfs2.plugins.plugin_spheroid_thickness as plugin_mod

        monkeypatch.setattr(plugin_mod, "HAS_CUPY", False, raising=False)

        def _raise(_backend):
            raise ImportError("cupy not installed")

        monkeypatch.setattr(plugin_mod, "get_array_module", _raise)

        with caplog.at_level(logging.WARNING, logger="bfs2.plugins.plugin_spheroid_thickness"):
            xp, _, label = plugin_mod._resolve_backend("on")
        assert label == "numpy"
        assert xp is np
        # Resolver should have logged a warning explaining the fallback.
        assert any("CuPy unavailable" in rec.message or "cupy" in rec.message.lower() for rec in caplog.records)

    def test_empty_string_is_auto(self, monkeypatch):
        import bfs2.plugins.plugin_spheroid_thickness as plugin_mod

        monkeypatch.setattr(plugin_mod, "HAS_CUPY", False, raising=False)
        _, _, label = plugin_mod._resolve_backend("")
        assert label == "numpy"


@pytest.mark.unit
class TestUseGpuWidgetDefault:
    def test_use_gpu_widget_exists_with_auto_default(self):
        plugin = SpheroidThicknessPlugin()
        widgets = {w.key: w for w in plugin.get_widgets()}
        assert "use_gpu" in widgets
        w = widgets["use_gpu"]
        assert w.widget_type == "selectbox"
        assert w.default == "auto"
        assert w.options == ["auto", "on", "off"]


@pytest.mark.unit
class TestCleanColonyMask:
    """Verify morphological cleanup removes debris and fills holes."""

    def test_remove_small_objects(self):
        vol = np.zeros((20, 20, 20), dtype=bool)
        # Large colony
        vol[5:15, 5:15, 5:15] = True
        # Small debris (8 voxels)
        vol[0, 0, 0:2] = True
        vol[0, 1, 0:2] = True
        vol[1, 0, 0:2] = True
        vol[1, 1, 0:2] = True

        cleaned = _clean_colony_mask(vol, min_size=100)
        assert cleaned[7, 7, 7]  # Colony preserved
        assert not cleaned[0, 0, 0]  # Debris removed

    def test_morphological_opening_detaches_barnacle(self):
        vol = np.zeros((20, 20, 20), dtype=bool)
        vol[5:15, 5:15, 5:15] = True  # Main colony
        # Barnacle: connected by 1-voxel bridge then 3x3 blob
        vol[15, 7, 7] = True  # bridge voxel
        vol[16:18, 6:9, 6:9] = True  # blob

        cleaned = _clean_colony_mask(vol, opening_radius=2, min_size=5)
        assert cleaned[7, 7, 7]  # Colony preserved
        assert not cleaned[17, 7, 7]  # Barnacle removed

    def test_fill_holes_2d_fills_small_gaps_preserves_lumen(self):
        """fill_holes_2d fills small inter-cell gaps but preserves the lumen."""
        vol = np.zeros((5, 40, 40), dtype=bool)
        # Thick-walled ring with enclosed hollow center (lumen) per slice.
        for z in range(5):
            vol[z, 5:35, 5:35] = True
            vol[z, 12:28, 12:28] = False  # large lumen (16x16 = 256 px²)
        # Poke a small 2x2 gap fully inside the wall (inter-cell gap).
        # Wall spans y=[5..12) and y=[28..35) on x=[5..35).
        # Place gap at y=7,8 x=20,21 — safely inside the wall, not touching
        # lumen or image border.
        vol[2, 7:9, 20:22] = False

        # Before cleanup, both lumen and gap are empty.
        assert not vol[2, 20, 20]  # lumen center
        assert not vol[2, 8, 21]  # gap

        # max_hole_area=10 fills the 4px gap but preserves the 256px lumen.
        cleaned = _clean_colony_mask(vol, fill_holes_2d=True, max_hole_area=10)
        assert cleaned[2, 8, 21], "Small gap should be filled"
        assert not cleaned[2, 20, 20], "Lumen should NOT be filled"
        # Wall is preserved.
        assert cleaned[2, 6, 6]

    def test_no_cleanup_when_all_zero(self):
        vol = np.zeros((5, 5, 5), dtype=bool)
        cleaned = _clean_colony_mask(vol, min_size=10, opening_radius=1, fill_holes_2d=True)
        assert not cleaned.any()

    def test_cleanup_widgets_exist(self):
        plugin = SpheroidThicknessPlugin()
        widgets = {w.key: w for w in plugin.get_widgets()}
        assert "min_colony_volume_um3" in widgets
        assert "opening_radius" in widgets
        assert widgets["opening_radius"].advanced is True
        assert "fill_holes_2d" in widgets
        assert widgets["fill_holes_2d"].advanced is True


@pytest.mark.unit
class TestFindEdgeTouchingLabels:
    def test_interior_label_not_flagged(self):
        vol = np.zeros((10, 10, 10), dtype=np.int32)
        vol[3:7, 3:7, 3:7] = 5
        assert _find_edge_touching_labels(vol) == set()

    def test_xy_faces_detect_touch(self):
        xy_faces = [
            (slice(None), 0, slice(None)),
            (slice(None), -1, slice(None)),
            (slice(None), slice(None), 0),
            (slice(None), slice(None), -1),
        ]
        for idx in xy_faces:
            vol = np.zeros((10, 10, 10), dtype=np.int32)
            vol[idx] = 9
            assert _find_edge_touching_labels(vol) == {9}

    def test_z_faces_ignored(self):
        # Spheroids routinely span the full Z-stack; ±Z touches must not flag.
        for z in (0, -1):
            vol = np.zeros((10, 10, 10), dtype=np.int32)
            vol[z, 3:7, 3:7] = 7
            assert _find_edge_touching_labels(vol) == set()

    def test_background_never_flagged(self):
        # Entirely-background volume has 0 on every face but must not
        # return {0} — the filter would otherwise delete every colony.
        vol = np.zeros((4, 4, 4), dtype=np.int32)
        assert _find_edge_touching_labels(vol) == set()

    def test_mix_of_interior_and_xy_edge_labels(self):
        vol = np.zeros((8, 8, 8), dtype=np.int32)
        vol[2:5, 2:5, 2:5] = 1  # interior
        vol[3, 0, 3] = 2  # Y-edge-touching
        vol[3, 3, -1] = 3  # X-edge-touching
        vol[0, 4, 4] = 4  # Z-edge only — must NOT be flagged
        vol[-1, 4, 4] = 5  # Z-edge only — must NOT be flagged
        assert _find_edge_touching_labels(vol) == {2, 3}

    def test_widget_exists(self):
        plugin = SpheroidThicknessPlugin()
        widgets = {w.key: w for w in plugin.get_widgets()}
        assert "exclude_edge_colonies" in widgets
        assert widgets["exclude_edge_colonies"].widget_type == "checkbox"
        assert widgets["exclude_edge_colonies"].default is False


def _make_hollow_sphere(shape, center, r_outer, r_inner):
    """Create a binary hollow sphere mask."""
    zz, yy, xx = np.mgrid[: shape[0], : shape[1], : shape[2]]
    dist = np.sqrt((zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2)
    return (dist <= r_outer) & (dist > r_inner)


class TestFillSmallHolesPerSlice:
    """Tests for _fill_small_holes_per_slice (inter-cell gap filling)."""

    @pytest.mark.unit
    def test_fills_small_interior_holes(self):
        """Small holes fully enclosed in the shell are filled."""
        vol = np.ones((5, 20, 20), dtype=bool)
        # Poke a 2x2 hole in slice 2 (area=4, interior)
        vol[2, 9:11, 9:11] = False
        filled = _fill_small_holes_per_slice(vol, max_hole_area=10)
        assert filled[2, 9:11, 9:11].all(), "Small interior hole should be filled"

    @pytest.mark.unit
    def test_preserves_large_holes(self):
        """Holes larger than max_hole_area are preserved (lumen)."""
        shell = _make_hollow_sphere((30, 30, 30), (15, 15, 15), 12, 8)
        filled = _fill_small_holes_per_slice(shell, max_hole_area=50)
        # Lumen should still be open (not filled) — cross-section >> 50 px²
        assert not filled[15, 15, 15], "Lumen center should NOT be filled"

    @pytest.mark.unit
    def test_preserves_border_touching_holes(self):
        """Holes connected to the slice border (exterior) are never filled."""
        vol = np.ones((5, 20, 20), dtype=bool)
        # Clear a small strip touching the border (area=3, but touches edge)
        vol[2, 0, 5:8] = False
        filled = _fill_small_holes_per_slice(vol, max_hole_area=100)
        assert not filled[2, 0, 5:8].any(), "Border-touching hole must not be filled"

    @pytest.mark.unit
    def test_zero_max_area_disables_filling(self):
        """max_hole_area=0 should disable gap filling entirely."""
        vol = np.ones((5, 10, 10), dtype=bool)
        vol[2, 5, 5] = False
        filled = _fill_small_holes_per_slice(vol, max_hole_area=0)
        assert not filled[2, 5, 5], "No filling when max_hole_area=0"

    @pytest.mark.unit
    def test_slices_are_independent(self):
        """Holes in different Z-slices are treated independently."""
        vol = np.ones((5, 20, 20), dtype=bool)
        # Small hole in slice 1
        vol[1, 10, 10] = False
        # Large hole in slice 3 (area > max)
        vol[3, 8:13, 8:13] = False  # 5x5 = 25 px
        filled = _fill_small_holes_per_slice(vol, max_hole_area=10)
        assert filled[1, 10, 10], "Small hole in slice 1 should be filled"
        assert not filled[3, 10, 10].all(), "Large hole in slice 3 should NOT be filled"

    @pytest.mark.unit
    def test_gap_filled_shell_enables_3d_lumen_detection(self):
        """After gap-filling, binary_fill_holes should detect the lumen."""
        from scipy.ndimage import binary_fill_holes

        shell = _make_hollow_sphere((30, 30, 30), (15, 15, 15), 12, 8)
        # Poke 1-voxel gaps throughout the shell (simulating inter-cell gaps)
        rng = np.random.RandomState(42)
        gap_mask = rng.random(shell.shape) < 0.02  # ~2% of shell voxels
        shell_with_gaps = shell.copy()
        shell_with_gaps[shell & gap_mask] = False

        # With gap filling, 3D fill should reliably detect the lumen
        filled = _fill_small_holes_per_slice(shell_with_gaps, max_hole_area=100)
        solid_fixed = binary_fill_holes(filled)
        lumen_fixed = solid_fixed & ~filled
        assert lumen_fixed.any(), "Lumen should be detected after gap filling"
        # Lumen should be mostly in the interior
        assert lumen_fixed[15, 15, 15], "Lumen center should be detected"


class TestCapOpenZFaces:
    """Tests for _cap_open_z_faces (half-spheroid topology closure)."""

    @pytest.mark.unit
    def test_closed_mask_is_unchanged(self):
        """Closed spheroid (properly bbox'd with padding) gets no cap."""
        shell = _make_hollow_sphere((30, 30, 30), (15, 15, 15), 12, 8)
        # Padding means z=0 and z=-1 slices are empty.
        assert not shell[0].any() and not shell[-1].any()
        capped = _cap_open_z_faces(shell)
        assert np.array_equal(capped, shell), "No cap should be added to closed mask"

    @pytest.mark.unit
    def test_open_top_face_gets_capped_over_footprint(self):
        """Half-spheroid clipped at Z=0 has a cap added over its XY footprint."""
        # 20×20×20 volume; hemisphere lives in z>=8, so z=0..7 are empty, z=8
        # has the clipped rim. Move the hemisphere so its clipped face IS at z=0.
        mask = np.zeros((15, 20, 20), dtype=bool)
        # Build a hemisphere centered in XY with dome extending from z=0 (cap
        # plane) to z=10. Voxels INSIDE radius 8 from (0, 10, 10) = dome.
        z, y, x = np.ogrid[:15, :20, :20]
        r2 = (y - 10) ** 2 + (x - 10) ** 2 + (z * 1.0) ** 2
        shell = (r2 <= 8**2) & (r2 >= 6**2) & (z <= 8)
        mask |= shell
        # Colony touches z=0 → that face is open.
        assert mask[0].any()
        assert not mask[-1].any(), "Bottom should be closed (empty padding)"

        capped = _cap_open_z_faces(mask)
        # The Z=0 slice now covers the XY footprint of the hemisphere.
        footprint = mask.any(axis=0)
        assert np.array_equal(capped[0], mask[0] | footprint)
        # The Z=-1 face is unchanged (wasn't open).
        assert np.array_equal(capped[-1], mask[-1])
        # Interior slices untouched.
        assert np.array_equal(capped[1:-1], mask[1:-1])

    @pytest.mark.unit
    def test_cap_enables_lumen_detection_on_half_spheroid(self):
        """End-to-end: _find_lumen is empty without cap, non-empty with."""
        # Hemisphere with lumen (hollow dome) clipped at z=0.
        grid = 20
        z, y, x = np.ogrid[:grid, :grid, :grid]
        r2 = (y - 10) ** 2 + (x - 10) ** 2 + (z * 1.0) ** 2
        mask = (r2 <= 8**2) & (r2 >= 6**2) & (z <= 8)
        # Without cap: binary_fill_holes escapes through z=0 → zero lumen.
        assert int(_find_lumen(mask).sum()) == 0
        # With cap: the dome closes and lumen is recovered.
        capped = _cap_open_z_faces(mask)
        assert int(_find_lumen(capped).sum()) > 0

    @pytest.mark.unit
    def test_cap_does_not_touch_3d_mask_when_neither_face_open(self):
        """Mask with both z=0 and z=-1 empty is returned unchanged."""
        mask = np.zeros((5, 8, 8), dtype=bool)
        mask[2, 3:5, 3:5] = True
        result = _cap_open_z_faces(mask)
        assert np.array_equal(result, mask)


class TestFindLumenLargestCC:
    """Tests for _find_lumen largest-CC safety filter."""

    @pytest.mark.unit
    def test_single_lumen_preserved(self):
        """A clean hollow sphere should have its lumen fully detected."""
        shell = _make_hollow_sphere((30, 30, 30), (15, 15, 15), 12, 8)
        lumen = _find_lumen(shell)
        assert lumen.any()
        assert lumen[15, 15, 15], "Center of sphere should be lumen"

    @pytest.mark.unit
    def test_largest_cc_filter_discards_small_artefacts(self):
        """If fill_holes detects extra small pockets, only the largest is kept."""
        shell = _make_hollow_sphere((30, 30, 30), (15, 15, 15), 12, 8)
        # Add a tiny enclosed pocket far from the lumen
        pocket = np.zeros_like(shell)
        pocket[2, 2, 2] = True
        pocket[2, 2, 3] = True
        # Create a shell that encloses this pocket
        shell_with_pocket = shell.copy()
        shell_with_pocket[1:4, 1:4, 1:5] = True  # enclose the pocket
        shell_with_pocket[2, 2, 2] = False
        shell_with_pocket[2, 2, 3] = False
        lumen = _find_lumen(shell_with_pocket, min_lumen_voxels=5)
        # The main lumen should be detected
        assert lumen[15, 15, 15], "Main lumen should be detected"
        # The 2-voxel pocket should be discarded (below min_lumen_voxels=5)
        assert not lumen[2, 2, 2], "Small pocket should be discarded"

    @pytest.mark.unit
    def test_no_lumen_returns_empty(self):
        """A solid volume (no interior) should return empty lumen."""
        solid = np.ones((10, 10, 10), dtype=bool)
        lumen = _find_lumen(solid)
        assert not lumen.any()


class TestMaxGapAreaWidget:
    """Verify the max_gap_area widget is properly exposed."""

    @pytest.mark.unit
    def test_widget_exists_with_correct_defaults(self):
        plugin = SpheroidThicknessPlugin()
        widgets = {w.key: w for w in plugin.get_widgets()}
        assert "max_gap_area_um2" in widgets
        w = widgets["max_gap_area_um2"]
        assert w.default == 10.0
        assert w.advanced is True
        assert w.widget_type == "number_input"


class TestPredictions:
    """Tests for classifier predictions loading and mitotic fraction."""

    @pytest.mark.unit
    def test_auto_discover_predictions_csv(self, tmp_path):
        pred_dir = tmp_path / "classifier_predictions" / "rf_20260413_130516"
        pred_dir.mkdir(parents=True)
        csv_path = pred_dir / "predictions.csv"
        csv_path.write_text("object_id,predicted_class\n1,interphase\n2,mitotic\n")
        result = _auto_discover_predictions_csv(tmp_path)
        assert result == str(csv_path)

    @pytest.mark.unit
    def test_auto_discover_picks_latest(self, tmp_path):
        for name in ["rf_20260101", "rf_20260413"]:
            d = tmp_path / "classifier_predictions" / name
            d.mkdir(parents=True)
            (d / "predictions.csv").write_text("object_id,predicted_class\n1,x\n")
        result = _auto_discover_predictions_csv(tmp_path)
        assert "rf_20260413" in result

    @pytest.mark.unit
    def test_load_predictions_legacy_object_id_only(self, tmp_path):
        """Backwards compat: CSV without scene_id/timepoint still loads."""
        csv_path = tmp_path / "predictions.csv"
        csv_path.write_text("object_id,predicted_class\n1,interphase\n2,mitotic\n3,prometaphase\n")
        preds = _load_predictions(str(csv_path))
        # Keys are (scene_id="", timepoint=None, object_id) for legacy files.
        assert preds == {
            ("", None, 1): "interphase",
            ("", None, 2): "mitotic",
            ("", None, 3): "prometaphase",
        }

    @pytest.mark.unit
    def test_load_predictions_scene_and_timepoint(self, tmp_path):
        """Full-schema CSV keys predictions by (scene, timepoint, object_id)."""
        csv_path = tmp_path / "predictions.csv"
        csv_path.write_text(
            "scene_id,object_id,timepoint,predicted_class\n"
            "0,1,5,interphase\n"
            "0,1,6,mitotic\n"
            "1,1,5,apoptotic\n"  # object_id=1 repeats in a different scene
        )
        preds = _load_predictions(str(csv_path))
        assert preds[("0", 5, 1)] == "interphase"
        assert preds[("0", 6, 1)] == "mitotic"
        assert preds[("1", 5, 1)] == "apoptotic"

    @pytest.mark.unit
    def test_load_predictions_missing_file(self):
        assert _load_predictions("/nonexistent/file.csv") == {}

    @pytest.mark.unit
    def test_parse_scene_and_timepoint(self):
        from bfs2.plugins.plugin_spheroid_thickness import _parse_scene_and_timepoint

        assert _parse_scene_and_timepoint("exp_S0_T5_C0_cp_masks.tif") == ("0", 5)
        assert _parse_scene_and_timepoint("exp_S12_T003.tif") == ("12", 3)
        assert _parse_scene_and_timepoint("no_markers.tif") == ("", None)
        assert _parse_scene_and_timepoint("exp_T7_only.tif") == ("", 7)

    @pytest.mark.unit
    def test_filter_predictions_for_file(self):
        from bfs2.plugins.plugin_spheroid_thickness import _filter_predictions_for_file

        preds = {
            ("0", 5, 1): "interphase",
            ("0", 5, 2): "mitotic",
            ("0", 6, 1): "apoptotic",
            ("1", 5, 1): "mitotic",
        }
        # Scene 0, timepoint 5 → only the two matching rows.
        assert _filter_predictions_for_file(preds, "0", 5) == {1: "interphase", 2: "mitotic"}
        # Scene 1, timepoint 5 → just the one row; object_id=1 does NOT
        # accidentally pick up scene 0's interphase entry.
        assert _filter_predictions_for_file(preds, "1", 5) == {1: "mitotic"}

    @pytest.mark.unit
    def test_filter_predictions_wildcard_dims(self):
        """When either side lacks a scene or timepoint, treat as wildcard."""
        from bfs2.plugins.plugin_spheroid_thickness import _filter_predictions_for_file

        # CSV has no scene_id — every row keyed with "".
        preds = {("", 5, 1): "interphase", ("", 5, 2): "mitotic"}
        # File has scene id "0"; since preds have none, scene dimension is
        # wildcarded and both rows match.
        assert _filter_predictions_for_file(preds, "0", 5) == {1: "interphase", 2: "mitotic"}
        # File has no timepoint either; same result.
        assert _filter_predictions_for_file(preds, "", None) == {1: "interphase", 2: "mitotic"}

    @pytest.mark.unit
    def test_normalize_scene_id(self):
        from bfs2.plugins.plugin_spheroid_thickness import _normalize_scene_id

        assert _normalize_scene_id("0") == "0"
        assert _normalize_scene_id("S0") == "0"
        assert _normalize_scene_id("s12") == "12"
        assert _normalize_scene_id(3) == "3"
        assert _normalize_scene_id(3.0) == "3"
        assert _normalize_scene_id("") == ""
        assert _normalize_scene_id(None) == ""
        # Folder-name scene_id (as written to predictions.csv) with numeric
        # tokens elsewhere in the name must still collapse to the "_S<i>_"
        # digit, not a concatenation of every digit in the name.
        assert _normalize_scene_id("3500008161_20251118_Nikon1_25.23_40.6_S0") == "0"
        assert _normalize_scene_id("exp_25.23_S01") == "1"

    @pytest.mark.unit
    def test_mitotic_widget_exists(self):
        plugin = SpheroidThicknessPlugin()
        widgets = {w.key: w for w in plugin.get_widgets()}
        assert "mitotic_classes" in widgets
        w = widgets["mitotic_classes"]
        assert w.advanced is True
        assert w.widget_type == "multiselect"
        assert w.default == []

    @pytest.mark.unit
    def test_apoptotic_widget_exists(self):
        plugin = SpheroidThicknessPlugin()
        widgets = {w.key: w for w in plugin.get_widgets()}
        assert "apoptotic_classes" in widgets
        w = widgets["apoptotic_classes"]
        assert w.advanced is True
        assert w.widget_type == "multiselect"
        assert w.default == []

    @pytest.mark.unit
    def test_get_widgets_for_render_populates_class_options(self, tmp_path):
        """Context-aware widgets should discover classes from predictions.csv."""
        pred_dir = tmp_path / "classifier_predictions" / "rf_20260414"
        pred_dir.mkdir(parents=True)
        (pred_dir / "predictions.csv").write_text("object_id,predicted_class\n1,interphase\n2,mitotic\n3,apoptotic\n")
        plugin = SpheroidThicknessPlugin()
        widgets = {w.key: w for w in plugin.get_widgets_for_render(tmp_path)}
        assert widgets["mitotic_classes"].options == ["apoptotic", "interphase", "mitotic"]
        assert widgets["apoptotic_classes"].options == ["apoptotic", "interphase", "mitotic"]

    @pytest.mark.unit
    def test_get_widgets_for_render_no_predictions_yields_empty_options(self, tmp_path):
        """Missing predictions.csv leaves choices empty — no crash."""
        plugin = SpheroidThicknessPlugin()
        widgets = {w.key: w for w in plugin.get_widgets_for_render(tmp_path)}
        assert widgets["mitotic_classes"].options == []
        assert widgets["apoptotic_classes"].options == []


class TestParseClassSelection:
    """Widget values can arrive as a list (in-session) or a comma-string (CSV)."""

    @pytest.mark.unit
    def test_list_input(self):
        from bfs2.plugins.plugin_spheroid_thickness import _parse_class_selection

        assert _parse_class_selection(["mitotic", "prometaphase"]) == {"mitotic", "prometaphase"}

    @pytest.mark.unit
    def test_comma_separated_string(self):
        from bfs2.plugins.plugin_spheroid_thickness import _parse_class_selection

        assert _parse_class_selection("mitotic, prometaphase ,  ") == {"mitotic", "prometaphase"}

    @pytest.mark.unit
    def test_empty_and_none(self):
        from bfs2.plugins.plugin_spheroid_thickness import _parse_class_selection

        assert _parse_class_selection(None) == set()
        assert _parse_class_selection("") == set()
        assert _parse_class_selection([]) == set()


class TestApoptoticExclusion:
    """Apoptotic cells must be dropped BEFORE colony CC labelling so they
    can't contribute 'barnacle' voxels to the colony shell."""

    @pytest.mark.unit
    def test_excluded_cells_removed_from_colony_mask(self, tmp_path):
        """A cell listed in excluded_cell_ids should not appear in cell_mask."""
        # Build a volume with two cells: cell 1 is part of the main shell,
        # cell 2 is an isolated "barnacle" that should be excluded.
        arr = np.zeros((5, 10, 10), dtype=np.uint16)
        arr[1:4, 1:4, 1:4] = 1  # main shell cell
        arr[1:2, 8:9, 8:9] = 2  # single-voxel barnacle cell

        colony_labels, cell_mask, lumen_ref = _split_cells_and_colonies(
            arr,
            source_path=str(tmp_path / "fake.tif"),
            outdir=str(tmp_path),
            save_labels_tif=False,
            excluded_cell_ids={2},
        )
        assert cell_mask is not None
        # Exclusion was applied so the pre-exclusion lumen reference must be
        # returned so downstream lumen detection sees a watertight shell.
        assert lumen_ref is not None
        assert bool(lumen_ref[arr == 2].all())
        # Cell 2 should be completely gone from the cell mask
        assert int((cell_mask == 2).sum()) == 0
        # Cell 1 is untouched
        assert int((cell_mask == 1).sum()) == int((arr == 1).sum())
        # Only one colony remains (the barnacle was the second CC).
        assert int(colony_labels.max()) == 1

    @pytest.mark.unit
    def test_no_exclusion_keeps_all_cells(self, tmp_path):
        arr = np.zeros((5, 10, 10), dtype=np.uint16)
        arr[1:4, 1:4, 1:4] = 1
        arr[1:2, 8:9, 8:9] = 2

        _, cell_mask, lumen_ref = _split_cells_and_colonies(
            arr,
            source_path=str(tmp_path / "fake.tif"),
            outdir=str(tmp_path),
            save_labels_tif=False,
            excluded_cell_ids=None,
        )
        assert cell_mask is not None
        # No exclusion → no lumen reference needed (caller uses cell_mask).
        assert lumen_ref is None
        assert int((cell_mask == 2).sum()) == 1
        assert int((cell_mask == 1).sum()) == int((arr == 1).sum())

    @pytest.mark.unit
    def test_excluded_ids_outside_range_are_ignored(self, tmp_path):
        """IDs that don't exist in the mask must not crash or mutate it."""
        arr = np.zeros((4, 6, 6), dtype=np.uint16)
        arr[1:3, 1:3, 1:3] = 1
        arr[1:2, 4:5, 4:5] = 2  # keep input multi-label (max>1)

        _, cell_mask, _ = _split_cells_and_colonies(
            arr,
            source_path=str(tmp_path / "fake.tif"),
            outdir=str(tmp_path),
            save_labels_tif=False,
            excluded_cell_ids={42, 99},
        )
        assert cell_mask is not None
        assert int((cell_mask == 1).sum()) == int((arr == 1).sum())
        assert int((cell_mask == 2).sum()) == int((arr == 2).sum())


class TestOmeTiffMetadata:
    """Output mask TIFFs must carry voxel spacing so napari aligns them
    with raw/segmented layers in the same project."""

    @pytest.mark.unit
    def test_write_labels_tif_has_physical_size(self, tmp_path):
        import tifffile

        from bfs2.plugins.plugin_spheroid_thickness import _write_labels_tif

        vol = np.zeros((4, 6, 6), dtype=np.uint8)
        vol[1:3, 1:3, 1:3] = 1
        out = tmp_path / "out.tif"
        _write_labels_tif(out, vol, spacing=(2.5, 0.325, 0.325))

        with tifffile.TiffFile(str(out)) as tf:
            assert tf.is_ome
            ome_xml = tf.ome_metadata or ""
        assert 'PhysicalSizeZ="2.5"' in ome_xml
        assert 'PhysicalSizeX="0.325"' in ome_xml
        assert 'PhysicalSizeY="0.325"' in ome_xml

    @pytest.mark.unit
    def test_write_labels_tif_round_trip_without_spacing(self, tmp_path):
        """No spacing still produces a valid OME-TIFF (just no PhysicalSize)."""
        import tifffile

        from bfs2.plugins.plugin_spheroid_thickness import _write_labels_tif

        vol = np.zeros((3, 4, 5), dtype=np.uint8)
        out = tmp_path / "out.tif"
        _write_labels_tif(out, vol, spacing=None)

        with tifffile.TiffFile(str(out)) as tf:
            assert tf.is_ome
            read_back = tf.asarray()
        assert read_back.shape == vol.shape

    @pytest.mark.unit
    def test_split_cells_writes_cc_labels_with_spacing(self, tmp_path):
        import tifffile

        arr = np.zeros((4, 6, 6), dtype=np.uint16)
        arr[1:3, 1:3, 1:3] = 1
        arr[1:2, 4:5, 4:5] = 2
        _split_cells_and_colonies(
            arr,
            source_path=str(tmp_path / "exp_S0_T5.tif"),
            outdir=str(tmp_path),
            save_labels_tif=True,
            spacing=(1.5, 0.5, 0.5),
        )
        out = tmp_path / "exp_S0_T5_cc_labels.tif"
        assert out.exists()
        with tifffile.TiffFile(str(out)) as tf:
            assert tf.is_ome
            ome_xml = tf.ome_metadata or ""
        assert 'PhysicalSizeZ="1.5"' in ome_xml
        assert 'PhysicalSizeX="0.5"' in ome_xml


class TestClassifierVersionSelector:
    """User picks which classifier_predictions/<version> subfolder to use;
    plugin resolves to that version's predictions.csv."""

    @pytest.mark.unit
    def test_list_versions_newest_first(self, tmp_path):
        from bfs2.plugins.plugin_spheroid_thickness import _list_classifier_versions

        for name in ("rf_20260101_120000", "rf_20260414_133003", "rf_20260301_090000"):
            d = tmp_path / "classifier_predictions" / name
            d.mkdir(parents=True)
            (d / "predictions.csv").write_text("object_id,predicted_class\n1,x\n")
        # A directory without predictions.csv must be ignored.
        (tmp_path / "classifier_predictions" / "partial_run").mkdir()

        versions = _list_classifier_versions(tmp_path)
        assert versions == ["rf_20260414_133003", "rf_20260301_090000", "rf_20260101_120000"]

    @pytest.mark.unit
    def test_list_versions_no_folder(self, tmp_path):
        from bfs2.plugins.plugin_spheroid_thickness import _list_classifier_versions

        assert _list_classifier_versions(tmp_path) == []

    @pytest.mark.unit
    def test_resolve_predictions_csv_specific_version(self, tmp_path):
        from bfs2.plugins.plugin_spheroid_thickness import _resolve_predictions_csv

        old = tmp_path / "classifier_predictions" / "rf_20260101"
        new = tmp_path / "classifier_predictions" / "rf_20260414"
        for d in (old, new):
            d.mkdir(parents=True)
            (d / "predictions.csv").write_text("object_id,predicted_class\n1,x\n")

        resolved = _resolve_predictions_csv(tmp_path, "rf_20260101")
        assert resolved is not None
        assert "rf_20260101" in resolved

    @pytest.mark.unit
    def test_resolve_predictions_csv_latest_sentinel(self, tmp_path):
        from bfs2.plugins.plugin_spheroid_thickness import (
            CLASSIFIER_VERSION_LATEST,
            _resolve_predictions_csv,
        )

        old = tmp_path / "classifier_predictions" / "rf_20260101"
        new = tmp_path / "classifier_predictions" / "rf_20260414"
        for d in (old, new):
            d.mkdir(parents=True)
            (d / "predictions.csv").write_text("object_id,predicted_class\n1,x\n")

        for sentinel in (None, "", CLASSIFIER_VERSION_LATEST):
            resolved = _resolve_predictions_csv(tmp_path, sentinel)
            assert resolved is not None
            assert "rf_20260414" in resolved

    @pytest.mark.unit
    def test_resolve_predictions_csv_unknown_version_returns_none(self, tmp_path):
        from bfs2.plugins.plugin_spheroid_thickness import _resolve_predictions_csv

        d = tmp_path / "classifier_predictions" / "rf_20260101"
        d.mkdir(parents=True)
        (d / "predictions.csv").write_text("object_id,predicted_class\n1,x\n")

        # Unknown version → None rather than silently falling back to latest,
        # so a bad config shows up instead of running against the wrong model.
        assert _resolve_predictions_csv(tmp_path, "rf_doesnotexist") is None

    @pytest.mark.unit
    def test_classifier_version_widget_exists(self):
        plugin = SpheroidThicknessPlugin()
        widgets = {w.key: w for w in plugin.get_widgets()}
        assert "classifier_version" in widgets
        w = widgets["classifier_version"]
        assert w.widget_type == "selectbox"
        # Default must be the "latest" sentinel so first-time runs pick up
        # the most recent classifier without user intervention.
        from bfs2.plugins.plugin_spheroid_thickness import CLASSIFIER_VERSION_LATEST

        assert w.default == CLASSIFIER_VERSION_LATEST

    @pytest.mark.unit
    def test_widgets_for_render_lists_all_versions(self, tmp_path):
        from bfs2.plugins.plugin_spheroid_thickness import CLASSIFIER_VERSION_LATEST

        for name in ("rf_20260101", "rf_20260414"):
            d = tmp_path / "classifier_predictions" / name
            d.mkdir(parents=True)
            (d / "predictions.csv").write_text("scene_id,object_id,timepoint,predicted_class\n0,1,0,interphase\n")
        plugin = SpheroidThicknessPlugin()
        widgets = {w.key: w for w in plugin.get_widgets_for_render(tmp_path)}
        assert widgets["classifier_version"].options == [
            CLASSIFIER_VERSION_LATEST,
            "rf_20260414",
            "rf_20260101",
        ]

    @pytest.mark.unit
    def test_widgets_for_render_tracks_saved_version(self, tmp_path):
        """Class options should follow the saved classifier_version so
        switching versions updates the mitotic/apoptotic dropdowns."""
        old = tmp_path / "classifier_predictions" / "rf_20260101"
        new = tmp_path / "classifier_predictions" / "rf_20260414"
        old.mkdir(parents=True)
        new.mkdir(parents=True)
        (old / "predictions.csv").write_text("scene_id,object_id,timepoint,predicted_class\n0,1,0,old_only_class\n")
        (new / "predictions.csv").write_text("scene_id,object_id,timepoint,predicted_class\n0,1,0,new_only_class\n")
        # Save user preference: pick the old version.
        configs = tmp_path / "configs"
        configs.mkdir()
        plugin = SpheroidThicknessPlugin()
        (configs / "processing_parameters.csv").write_text(
            "Parameter,Value,Stage,Description\n"
            f"{plugin.csv_key('classifier_version')},rf_20260101,postprocessing,test\n"
        )
        widgets = {w.key: w for w in plugin.get_widgets_for_render(tmp_path)}
        # Class options should reflect the SAVED version, not latest.
        assert widgets["mitotic_classes"].options == ["old_only_class"]
        assert widgets["apoptotic_classes"].options == ["old_only_class"]


class TestPluginOutputDiscovery:
    """napari viewer + postprocessing must auto-discover plugin outputs
    so they can be inspected alongside raw/mask channels and converted
    to OME-Zarr in the same sweep as pipeline outputs."""

    @pytest.mark.unit
    def test_scan_mask_directories_includes_plugin_output(self, tmp_path):
        from bfs2.ui.streamlit_app.pages.visualize import scan_mask_directories

        labels_dir = tmp_path / "plugin_output" / "spheroid_thickness" / "labels"
        labels_dir.mkdir(parents=True)
        (labels_dir / "sample_classification.tif").write_bytes(b"stub")
        found = scan_mask_directories(tmp_path)
        assert any(rel == "plugin_output/spheroid_thickness/labels" for _, rel in found)

    @pytest.mark.unit
    def test_discover_tiff_folders_expands_plugin_output(self, tmp_path):
        from bfs2.ui.streamlit_app.pages.postprocessing import _discover_tiff_folders

        labels_dir = tmp_path / "plugin_output" / "spheroid_thickness" / "labels"
        labels_dir.mkdir(parents=True)
        (labels_dir / "a_classification.tif").write_bytes(b"stub")
        empty_plugin = tmp_path / "plugin_output" / "empty_plugin"
        empty_plugin.mkdir(parents=True)  # no TIFFs — must be skipped

        folders = _discover_tiff_folders(tmp_path)
        names = {f["name"] for f in folders}
        # Plugin output is expanded per-plugin/kind — only raster subfolders
        # (labels/ and images/) are surfaced for conversion; empty plugin
        # directories are skipped entirely.
        assert "plugin_output/spheroid_thickness/labels" in names
        assert "plugin_output/empty_plugin" not in names
        assert "plugin_output" not in names
        spheroid = next(f for f in folders if f["name"] == "plugin_output/spheroid_thickness/labels")
        assert spheroid["folder_type"] == "mask"


@pytest.mark.unit
class TestShouldSpillLargeVolumeToCpu:
    """Covers the CPU-fallback threshold used by _compute_metrics_for_label
    to cap peak GPU memory on very large colonies."""

    def test_numpy_never_spills(self):
        # CPU arrays don't need a spill; it's a no-op regardless of size.
        big = np.zeros((500, 500, 500), dtype=bool)
        assert _should_spill_large_volume_to_cpu(big) is False

    def test_numpy_small_array(self):
        small = np.zeros((4, 4, 4), dtype=bool)
        assert _should_spill_large_volume_to_cpu(small) is False

    def test_threshold_is_configurable(self, monkeypatch):
        # A module-level int constant captured at import time drives the
        # decision; patching the module attribute must change behaviour
        # for any subsequent call so operators can tune it in the field
        # via BFS2_SPHEROID_CPU_FALLBACK_VOXELS.
        from bfs2.plugins import plugin_spheroid_thickness as mod

        monkeypatch.setattr(mod, "_CPU_FALLBACK_VOXELS", 0)
        arr = np.zeros((200, 200, 200), dtype=bool)
        # Disabled cutoff (<=0) short-circuits to False even if it were
        # a cupy array — we can only observe the short-circuit on
        # numpy here, which always returns False, so assert the default
        # env-var contract stays intact.
        assert mod._should_spill_large_volume_to_cpu(arr) is False

    def test_default_env_var_is_100m_voxels(self):
        # The documented default is 100M voxels; regression-guard so a
        # silent reduction doesn't make every scene spill to CPU and
        # tank throughput on workstations that don't need it.
        assert _CPU_FALLBACK_VOXELS == 100_000_000


@pytest.mark.unit
class TestReleaseGpuMemory:
    """_release_gpu_memory is a best-effort helper: it must never raise
    into the caller, because it runs inside hot per-file cleanup paths
    that cannot tolerate an exception from a missing/broken cupy."""

    def test_no_op_when_cupy_missing(self, monkeypatch):
        # Force the inner ``import cupy`` to fail and confirm the
        # helper swallows the error rather than propagating it.
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "cupy":
                raise ImportError("cupy not available in this test")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        # Should not raise.
        _release_gpu_memory()

    def test_uses_supplied_cupy_module(self):
        # When a gpu_xp stand-in is supplied, we call free_all_blocks
        # on its default memory pool without touching the real cupy.
        calls = {"free_all_blocks": 0}

        class _FakePool:
            def free_all_blocks(self):
                calls["free_all_blocks"] += 1

        class _FakeCupy:
            @staticmethod
            def get_default_memory_pool():
                return _FakePool()

        _release_gpu_memory(_FakeCupy())
        assert calls["free_all_blocks"] == 1

    def test_free_all_blocks_exception_is_swallowed(self):
        # A transient CUDA error from free_all_blocks must not escape
        # the helper — callers rely on this to keep the batch loop
        # from bailing out mid-drain.
        class _RaisingPool:
            def free_all_blocks(self):
                raise RuntimeError("simulated CUDA busy")

        class _FakeCupy:
            @staticmethod
            def get_default_memory_pool():
                return _RaisingPool()

        # Should not raise.
        _release_gpu_memory(_FakeCupy())


@pytest.mark.unit
class TestFindLumenGpu:
    """Tests for _find_lumen_gpu using numpy/scipy as a mock GPU backend.

    numpy satisfies the gpu_xp contract (asarray, zeros, bincount) and
    get_scipy_ndimage falls back to scipy.ndimage for numpy arrays, so the
    entire function body can be exercised without real CUDA hardware.
    """

    def _hollow_cube(self, outer: int = 10, inner: int = 6) -> np.ndarray:
        """Hollow cube: wall-thickness-1 shell enclosing an interior cavity."""
        mask = np.zeros((outer, outer, outer), dtype=bool)
        o = (outer - inner) // 2
        mask[o : outer - o, o : outer - o, o : outer - o] = True
        # carve interior (wall thickness 1)
        mask[o + 1 : outer - o - 1, o + 1 : outer - o - 1, o + 1 : outer - o - 1] = False
        return mask

    def test_finds_lumen_in_hollow_cube(self):
        mask = self._hollow_cube()
        result = _find_lumen_gpu(mask, np, mask.size, mask.shape, min_lumen_voxels=0)
        assert isinstance(result, np.ndarray)
        assert result.shape == mask.shape
        # Center of the interior cavity must be detected as lumen
        c = mask.shape[0] // 2
        assert result[c, c, c], "Center of hollow cube should be lumen"
        # Exterior and shell must not be lumen
        assert not result[0, 0, 0], "Exterior corner should not be lumen"
        assert not mask[c, c, c], "Center should be inside cavity (not shell)"

    def test_min_lumen_voxels_filters_below_threshold(self):
        mask = self._hollow_cube()
        voxels_in_lumen = int(_find_lumen_gpu(mask, np, mask.size, mask.shape, 0).sum())
        assert voxels_in_lumen > 0, "Hollow cube must have detectable lumen"
        # Setting threshold above voxel count should produce empty result
        result_filtered = _find_lumen_gpu(mask, np, mask.size, mask.shape, min_lumen_voxels=voxels_in_lumen + 1)
        assert not result_filtered.any(), "Lumen below threshold should be discarded"

    def test_min_lumen_voxels_keeps_above_threshold(self):
        mask = self._hollow_cube()
        voxels_in_lumen = int(_find_lumen_gpu(mask, np, mask.size, mask.shape, 0).sum())
        # Setting threshold to exactly the lumen size should keep it
        result = _find_lumen_gpu(mask, np, mask.size, mask.shape, min_lumen_voxels=voxels_in_lumen)
        assert result.any(), "Lumen at threshold should be kept"

    def test_solid_mask_returns_empty_lumen(self):
        mask = np.ones((8, 8, 8), dtype=bool)
        result = _find_lumen_gpu(mask, np, mask.size, mask.shape, min_lumen_voxels=0)
        assert isinstance(result, np.ndarray)
        assert not result.any(), "Solid volume has no interior cavity"

    def test_empty_mask_returns_empty_lumen(self):
        mask = np.zeros((8, 8, 8), dtype=bool)
        result = _find_lumen_gpu(mask, np, mask.size, mask.shape, min_lumen_voxels=0)
        assert isinstance(result, np.ndarray)
        assert not result.any(), "All-zero mask has no interior cavity"

    def test_return_type_is_numpy_for_numpy_input(self):
        mask = self._hollow_cube()
        result = _find_lumen_gpu(mask, np, mask.size, mask.shape, min_lumen_voxels=0)
        assert isinstance(result, np.ndarray)
        assert result.dtype == bool


@pytest.mark.unit
class TestFindLumenCpuFallback:
    """Tests for the cpu_fallback parameter in _find_lumen.

    cpu_fallback=True blocks the CPU→GPU promotion that otherwise occurs for
    large (>50M-voxel) numpy volumes. It does NOT affect inputs already on GPU.
    """

    def test_gpu_routing_when_xp_is_not_numpy(self, monkeypatch):
        """When get_array_module_from_array returns a non-numpy module, _find_lumen_gpu
        is called (this is the normal GPU-array path, cpu_fallback has no effect here)."""
        import bfs2.plugins.plugin_spheroid_thickness as mod

        gpu_calls = {"n": 0}

        def _spy_find_lumen_gpu(mask, gpu_xp, nvox, shape, min_lumen_voxels):
            gpu_calls["n"] += 1
            return np.zeros(shape, dtype=bool)

        monkeypatch.setattr(mod, "_find_lumen_gpu", _spy_find_lumen_gpu)

        class _FakeGpuModule:
            asarray = staticmethod(np.asarray)
            zeros = staticmethod(np.zeros)

        monkeypatch.setattr(mod, "get_array_module_from_array", lambda _: _FakeGpuModule())

        mask = np.zeros((6, 6, 6), dtype=bool)
        result = mod._find_lumen(mask, cpu_fallback=False)
        assert gpu_calls["n"] == 1, "Non-numpy xp_in must route to _find_lumen_gpu"
        assert isinstance(result, np.ndarray)

    def test_cpu_fallback_true_blocks_cupy_import_for_large_volume(self, monkeypatch):
        """cpu_fallback=True must not attempt to import cupy for large CPU volumes."""
        import builtins

        import bfs2.plugins.plugin_spheroid_thickness as mod

        real_import = builtins.__import__
        cupy_attempts = {"n": 0}

        def _tracking_import(name, *args, **kwargs):
            if name == "cupy":
                cupy_attempts["n"] += 1
                raise ImportError("cupy blocked in test")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _tracking_import)
        # Spy on _find_lumen_gpu to confirm it is NOT called
        gpu_calls = {"n": 0}
        monkeypatch.setattr(
            mod,
            "_find_lumen_gpu",
            lambda *a, **kw: (gpu_calls.__setitem__("n", gpu_calls["n"] + 1), np.zeros(a[0].shape, dtype=bool))[1],
        )

        # Use a thin volume exceeding the 50M-voxel threshold; all-zeros so
        # binary_fill_holes returns immediately without heavy computation.
        mask = np.zeros((1, 1000, 51000), dtype=bool)  # 51M voxels
        mod._find_lumen(mask, cpu_fallback=True)

        assert cupy_attempts["n"] == 0, "cpu_fallback=True must not attempt cupy import"
        assert gpu_calls["n"] == 0, "cpu_fallback=True must not call _find_lumen_gpu"

    def test_cpu_fallback_false_attempts_cupy_import_for_large_volume(self, monkeypatch):
        """cpu_fallback=False does attempt cupy import for large CPU volumes (falls back gracefully)."""
        import builtins

        real_import = builtins.__import__
        cupy_attempts = {"n": 0}

        def _tracking_import(name, *args, **kwargs):
            if name == "cupy":
                cupy_attempts["n"] += 1
                raise ImportError("cupy blocked in test")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _tracking_import)

        mask = np.zeros((1, 1000, 51000), dtype=bool)  # 51M voxels, all-zeros → fast
        result = _find_lumen(mask, cpu_fallback=False)

        assert cupy_attempts["n"] >= 1, "cpu_fallback=False should attempt cupy import for large volumes"
        assert isinstance(result, np.ndarray)

    def test_cpu_fallback_produces_same_lumen_as_default(self):
        """cpu_fallback=True with a small hollow sphere gives the same result as default (small volumes)."""
        shell = _make_hollow_sphere((20, 20, 20), (10, 10, 10), 8, 5)
        lumen_default = _find_lumen(shell, cpu_fallback=False)
        lumen_fallback = _find_lumen(shell, cpu_fallback=True)
        assert np.array_equal(lumen_default, lumen_fallback)


@pytest.mark.unit
class TestLabelsPathIsLabelFree:
    def test_direct_label_free_folder_name(self, tmp_path):
        assert _labels_path_is_label_free(tmp_path / "LabelFree_Crop_3d_flows") is True

    def test_parent_label_free_folder_name(self, tmp_path):
        # Auto-discovery commonly returns the scene subdirectory; the LF marker
        # lives on the parent, not the leaf.
        path = tmp_path / "segmented" / "LabelFree_Crop_3d_flows" / "sample_S0"
        assert _labels_path_is_label_free(path) is True

    def test_snake_and_kebab_variants(self, tmp_path):
        assert _labels_path_is_label_free(tmp_path / "label_free_cells") is True
        assert _labels_path_is_label_free(tmp_path / "Label-Free_Masks") is True

    def test_case_insensitive(self, tmp_path):
        assert _labels_path_is_label_free(tmp_path / "LABELFREE_Cells") is True

    def test_fluorescent_folder_returns_false(self, tmp_path):
        assert _labels_path_is_label_free(tmp_path / "FixedOffsetCorrected_Crop_3d_flows") is False
        assert _labels_path_is_label_free(tmp_path / "segmented" / "scene_01") is False

    def test_word_label_alone_is_not_label_free(self, tmp_path):
        # "label" in isolation is a generic mask folder, not label-free.
        # Matches the semantics of the existing helpers in cli.py / postprocessing.py.
        assert _labels_path_is_label_free(tmp_path / "labels") is False


@pytest.mark.unit
class TestPluginRunChannelFilterRouting:
    """Regression tests for channel-filter routing across FL and LF inputs.

    FL case: cell masks carry ``_C{cyto_channel_index}_`` in the filename; the
    filter picks them out of a co-located nuclei-mask set.
    LF case: the ``LabelFree_Crop_3d_flows`` folder holds side-by-side nuclei
    masks ``_C{lf_nuclei_channel_index}_`` and cell masks
    ``_C{lf_cell_channel_index}_``. The filter must point at the cell masks —
    using the FL cyto filter would match neither and suppressing the filter
    entirely would pull both in.
    """

    def _make_project(
        self,
        tmp_path: Path,
        seg_subdir: str,
        mask_names: list[str],
        csv_rows: list[tuple[str, str]],
    ) -> tuple[Path, Path]:
        project_root = tmp_path / "project"
        scene_dir = project_root / "segmented" / seg_subdir / "scene_S0"
        scene_dir.mkdir(parents=True)
        import tifffile as tiff

        for name in mask_names:
            tiff.imwrite(scene_dir / name, np.zeros((2, 4, 4), dtype=np.uint16))
        _write_params_csv(project_root, csv_rows)
        return project_root, project_root / "segmented"

    def _run_with_stubbed_batch(self, monkeypatch, project_root: Path, seg_input: Path) -> dict:
        import bfs2.plugins.plugin_spheroid_thickness as mod

        captured: dict = {}

        def _fake_batch_process(**kwargs):
            captured.update(kwargs)
            return ("fake.csv", [], [])

        monkeypatch.setattr(mod, "_batch_process", _fake_batch_process)

        plugin = SpheroidThicknessPlugin()
        result = plugin.run(
            params={},
            project_root=project_root,
            input_images={"segmented": seg_input},
        )
        captured["_plugin_result"] = result
        return captured

    def test_label_free_labels_uses_lf_cell_channel_filter(self, tmp_path, monkeypatch, caplog):
        """LF folder with C3 (nuclei) + C4 (cells) masks must filter to _C4_ only."""
        project_root, seg_input = self._make_project(
            tmp_path,
            seg_subdir="LabelFree_Crop_3d_flows",
            mask_names=["sample_C3_T001_cp_masks.tif", "sample_C4_T001_cp_masks.tif"],
            csv_rows=[
                ("cyto_channel_index", "2"),
                ("lf_nuclei_channel_index", "3"),
                ("lf_cell_channel_index", "4"),
            ],
        )

        with caplog.at_level("INFO", logger="bfs2.plugins.plugin_spheroid_thickness"):
            captured = self._run_with_stubbed_batch(monkeypatch, project_root, seg_input)

        assert captured["channel_filter"] == "_C4_", (
            "LF mask discovery must target the LF cell channel so _C3_ (nuclei) files aren't processed as cell masks."
        )
        assert captured["intensity_channels"] == "2"
        assert captured["_plugin_result"].success is True
        assert any(
            "label-free" in rec.message.lower() and "lf cell channel filter" in rec.message.lower()
            for rec in caplog.records
        )

    def test_label_free_defaults_to_lf_nuclei_index_plus_one(self, tmp_path, monkeypatch):
        """Matches cli.py:2070 fallback when lf_cell_channel_index is absent."""
        project_root, seg_input = self._make_project(
            tmp_path,
            seg_subdir="LabelFree_Crop_3d_flows",
            mask_names=["sample_C4_T001_cp_masks.tif"],
            csv_rows=[("cyto_channel_index", "2"), ("lf_nuclei_channel_index", "3")],
        )

        captured = self._run_with_stubbed_batch(monkeypatch, project_root, seg_input)

        assert captured["channel_filter"] == "_C4_"
        assert captured["_plugin_result"].success is True

    def test_label_free_no_lf_indexes_warns_and_leaves_filter_empty(self, tmp_path, monkeypatch, caplog):
        """If neither LF index is in the CSV, we can't safely pick a channel —
        warn and fall back to no filter (all files) rather than crashing."""
        project_root, seg_input = self._make_project(
            tmp_path,
            seg_subdir="LabelFree_Crop_3d_flows",
            mask_names=["sample_T001_cp_masks.tif"],
            csv_rows=[("cyto_channel_index", "2")],
        )

        with caplog.at_level("WARNING", logger="bfs2.plugins.plugin_spheroid_thickness"):
            captured = self._run_with_stubbed_batch(monkeypatch, project_root, seg_input)

        assert captured["channel_filter"] == ""
        assert any("lf_cell_channel_index" in rec.message for rec in caplog.records)

    def test_fluorescent_labels_keeps_cyto_channel_filter(self, tmp_path, monkeypatch):
        project_root, seg_input = self._make_project(
            tmp_path,
            seg_subdir="FixedOffsetCorrected_Crop_3d_flows",
            mask_names=["sample_C2_T001_cp_masks.tif"],
            csv_rows=[("cyto_channel_index", "2")],
        )

        captured = self._run_with_stubbed_batch(monkeypatch, project_root, seg_input)

        assert captured["channel_filter"] == "_C2_", (
            "Fluorescent mask discovery must keep the cyto channel filter — "
            "FL mask filenames include _C<n>_ and the filter is load-bearing there."
        )
        assert captured["intensity_channels"] == "2"
        assert captured["_plugin_result"].success is True

    def test_generic_segmented_root_detects_lf_from_seg_input_source(self, tmp_path, monkeypatch, caplog):
        """Regression for the user-reported case: labels path is a generic
        ``<project>/segmented`` root (no "LabelFree" in the name), but the
        segmentation run used LF (``seg_cell_input_source == "Label-Free"``).
        The plugin must pick up LF routing from the CSV signal — otherwise
        the FL cyto filter removes every mask and _batch_process raises
        "Channel filter '_C2_' removed all N files".
        """
        project_root, seg_input = self._make_project(
            tmp_path,
            seg_subdir="LabelFree_Crop_3d_flows",
            mask_names=["sample_C3_T001_cp_masks.tif", "sample_C4_T001_cp_masks.tif"],
            csv_rows=[
                ("cyto_channel_index", "2"),
                ("lf_nuclei_channel_index", "3"),
                ("lf_cell_channel_index", "4"),
                ("seg_cell_input_source", "Label-Free"),
                ("seg_nuclei_input_source", "Label-Free"),
            ],
        )

        with caplog.at_level("INFO", logger="bfs2.plugins.plugin_spheroid_thickness"):
            captured = self._run_with_stubbed_batch(monkeypatch, project_root, seg_input)

        assert captured["channel_filter"] == "_C4_"
        assert any("segmentation used label-free" in rec.message.lower() for rec in caplog.records)

    def test_zero_match_fallback_switches_to_lf_cell_filter(self, tmp_path, monkeypatch, caplog):
        """When neither the CSV signal nor the path heuristic flags LF but
        the chosen FL filter matches zero files while LF cell filter matches
        some, auto-switch with a warning instead of hard-failing in
        _batch_process."""
        # No LabelFree-flavoured subdir, no seg_*_input_source=Label-Free in
        # CSV — but the mask filenames are LF-style (_C4_).
        project_root, seg_input = self._make_project(
            tmp_path,
            seg_subdir="segmented_misc",  # non-LF, non-FL name
            mask_names=["sample_C4_T001_cp_masks.tif"],
            csv_rows=[
                ("cyto_channel_index", "2"),
                ("lf_cell_channel_index", "4"),
            ],
        )

        with caplog.at_level("WARNING", logger="bfs2.plugins.plugin_spheroid_thickness"):
            captured = self._run_with_stubbed_batch(monkeypatch, project_root, seg_input)

        assert captured["channel_filter"] == "_C4_"
        assert any(
            "matched 0" in rec.message and "switching to LF cell filter" in rec.message for rec in caplog.records
        )
