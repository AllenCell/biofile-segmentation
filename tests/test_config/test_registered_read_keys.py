"""Keys read by the pipeline must be registered, with defaults matching the code.

save_params_csv_simple writes only registered rows, so an unregistered key a
consumer reads can never be carried by a project CSV — the run silently falls
back to a hardcoded default, and a hand-added row is deleted on the next GUI
save. Each entry pins (key, registry default, stage) to the default at its
read site, so registry and code cannot drift apart.
"""

from __future__ import annotations

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.features.batch_processor import _resolve_timepoint_range
from bfs2.preprocessing.denoise import _normalize_cuda_visible_devices
from bfs2.segmentation.orchestrator import (
    _canonical_stretch_method,
    _stretch_extra_kwargs,
    select_compartment_preproc_prefix,
    validate_segmentation_config,
)
from bfs2.tracking.orchestrator import _resolve_post_filter_config

_BY_NAME = {p["Parameter"]: p for p in DEFAULT_PARAMS}

#: (key, default at the read site, stage). Read sites: cli.py track request
#: builder, tracking orchestrator post-filter block, params_adapter,
#: batch_features, track page, denoise_parallel/denoise watchdog,
#: black_reference writer, crop ROI detection.
_REGISTERED_READ_KEYS = (
    ("track_appearance_weight", "0.03", "track"),
    ("track_intensity_image_folder", "", "track"),
    ("track_min_division_separation", "5", "track"),
    ("track_output_folder", "", "track"),
    ("post_filter", "False", "track"),
    ("post_filter_batch_size", "1000", "track"),
    ("post_filter_min_track_len", "10", "track"),
    ("post_filter_early_tp", "10", "track"),
    ("post_filter_max_dpf", "50.0", "track"),
    ("post_filter_max_total", "300.0", "track"),
    ("post_filter_max_area_cv", "0.5", "track"),
    ("post_filter_max_disp_cv", "1.0", "track"),
    ("track_input_source", "", "features"),
    ("denoise_max_runtime_s", "0", "denoise"),
    ("denoise_stall_timeout_s", "1800", "denoise"),
    ("denoise_vram_per_slot_gb", "8.0", "denoise"),
    ("denoise_cuda_visible_devices", "", "denoise"),
    ("denoise_recast_use_tile_levels", "False", "denoise"),
    ("blackref_glob", "*.tif*", "preprocessing"),
    ("blackref_compression", "zlib", "preprocessing"),
    ("blackref_compresslevel", "6", "preprocessing"),
    ("crop_min_roi_x", "256", "load_data"),
    ("crop_min_roi_y", "256", "load_data"),
    ("crop_min_roi_z", "10", "load_data"),
    ("feat_shape_basic", "", "features"),
    ("feat_shape_advanced", "", "features"),
    ("feat_percentiles", "", "features"),
    ("feat_cp_areashape", "", "features"),
    ("feat_cp_intensity", "", "features"),
    ("feat_cp_texture", "", "features"),
    ("feat_cp_neighbors", "", "features"),
    ("feat_neighbors", "False", "features"),
    ("feat_n_neighbors", "5", "features"),
    ("feat_n_rings", "5", "features"),
    ("feat_radial", "False", "features"),
    ("cp_granularity_image_sample", "0.25", "features"),
    ("cp_radial_max_radius", "100", "features"),
    ("cp_timing_logs", "True", "features"),
    ("label_free_models", "", "features"),
    ("pipeline_use_gpu", "True", "pipeline"),
    ("pipeline_continue_on_error", "False", "pipeline"),
    ("viz_selected_annotation_file", "", "visualization"),
    ("dist_features", "", "visualization"),
    ("track_metrics", "track_length,velocity", "visualization"),
    ("seg_brightfield_channel", "0", "segment"),
    ("seg_use_denoised", "True", "segment"),
    ("seg_use_raw", "False", "segment"),
    ("seg_model_type", "cpsam", "segment"),
    ("seg_stitch_noise_floor_scale", "2.0", "segment"),
    ("seg_stitch_noise_floor_min", "0", "segment"),
    ("seg_stitch_smooth_radius", "0", "segment"),
    ("seg_stitch_sharpen_radius", "0", "segment"),
    ("seg_flow_noise_floor_scale", "2.0", "segment"),
    ("seg_flow_noise_floor_min", "0", "segment"),
    ("seg_flow_smooth_radius", "0", "segment"),
    ("seg_flow_sharpen_radius", "0", "segment"),
    ("seg_cell_stitch_noise_floor_scale", "2.0", "segment"),
    ("seg_cell_stitch_noise_floor_min", "0", "segment"),
    ("seg_cell_stitch_smooth_radius", "0", "segment"),
    ("seg_cell_stitch_sharpen_radius", "0", "segment"),
    ("seg_cell_flow_noise_floor_scale", "2.0", "segment"),
    ("seg_cell_flow_noise_floor_min", "0", "segment"),
    ("seg_cell_flow_smooth_radius", "0", "segment"),
    ("seg_cell_flow_sharpen_radius", "0", "segment"),
    ("seg_stitch_minmax_auto", "True", "segment"),
    ("seg_stitch_minmax_min", "0", "segment"),
    ("seg_stitch_minmax_max", "65535", "segment"),
    ("seg_stitch_tile_norm_blocksize", "0", "segment"),
    ("seg_stitch_tile_norm_smooth3d", "0", "segment"),
    ("seg_flow_minmax_auto", "True", "segment"),
    ("seg_flow_minmax_min", "0", "segment"),
    ("seg_flow_minmax_max", "65535", "segment"),
    ("seg_flow_tile_norm_blocksize", "0", "segment"),
    ("seg_flow_tile_norm_smooth3d", "0", "segment"),
    ("seg_cell_stitch_minmax_auto", "True", "segment"),
    ("seg_cell_stitch_minmax_min", "0", "segment"),
    ("seg_cell_stitch_minmax_max", "65535", "segment"),
    ("seg_cell_stitch_tile_norm_blocksize", "0", "segment"),
    ("seg_cell_stitch_tile_norm_smooth3d", "0", "segment"),
    ("seg_cell_flow_minmax_auto", "True", "segment"),
    ("seg_cell_flow_minmax_min", "0", "segment"),
    ("seg_cell_flow_minmax_max", "65535", "segment"),
    ("seg_cell_flow_tile_norm_blocksize", "0", "segment"),
    ("seg_cell_flow_tile_norm_smooth3d", "0", "segment"),
    # Segment page model discovery (read sites: pages/segment.py
    # render_input_model_settings). Unregistered, save_params_csv_simple deleted
    # both rows on every GUI save, so a project pointing at a models tree outside
    # the default folder lost that setting the first time anything saved.
    ("cellpose_model_dir", "models/segmentation_models", "segment"),
    ("cellpose_variant", "", "segment"),
)


@pytest.mark.unit
@pytest.mark.parametrize(("key", "default", "stage"), _REGISTERED_READ_KEYS)
def test_read_key_registered_with_matching_default(key, default, stage):
    assert key in _BY_NAME, f"{key} is read by the pipeline but no CSV can carry it"
    assert str(_BY_NAME[key]["Value"]) == default, f"{key} registry default drifted from its read-site default"
    assert _BY_NAME[key]["Stage"] == stage


@pytest.mark.unit
def test_post_filter_string_false_disables_filter():
    """CSV rows deliver strings; a truthy 'False' would enable the filter everywhere."""
    enabled, _ = _resolve_post_filter_config({"post_filter": "False"})
    assert enabled is False
    enabled, _ = _resolve_post_filter_config({})
    assert enabled is False


@pytest.mark.unit
def test_post_filter_string_params_coerced():
    enabled, cfg = _resolve_post_filter_config(
        {"post_filter": "True", "post_filter_batch_size": "500", "post_filter_max_dpf": "25.5"}
    )
    assert enabled is True
    assert cfg["batch_size"] == 500
    assert cfg["max_displacement_per_frame"] == 25.5
    assert cfg["max_area_cv"] == 0.5


@pytest.mark.unit
def test_post_filter_blank_numeric_falls_back_instead_of_raising():
    """A blank CSV cell (Excel edit) must not abort tracking."""
    enabled, cfg = _resolve_post_filter_config(
        {"post_filter": "False", "post_filter_batch_size": "", "post_filter_max_dpf": " "}
    )
    assert enabled is False
    assert cfg["batch_size"] == 1000
    assert cfg["max_displacement_per_frame"] == 50.0
    # unparsable garbage (a mangled Excel cell) also falls back, not raises
    _, cfg = _resolve_post_filter_config({"post_filter_max_total": "abc", "post_filter_early_tp": "3.5"})
    assert cfg["max_total_displacement"] == 300.0
    assert cfg["early_timepoint_threshold"] == 10


@pytest.mark.unit
def test_cuda_visible_devices_blank_is_unset_but_gpu_zero_survives():
    assert _normalize_cuda_visible_devices(None) is None
    assert _normalize_cuda_visible_devices("") is None
    assert _normalize_cuda_visible_devices("  ") is None
    assert _normalize_cuda_visible_devices("0") == "0"
    assert _normalize_cuda_visible_devices(0) == "0"
    assert _normalize_cuda_visible_devices("0,1") == "0,1"


@pytest.mark.unit
def test_timepoint_range_reads_registered_csv_keys_first():
    """batch_processor previously looked only for never-written feat_t_* synonyms."""
    assert _resolve_timepoint_range({"feat_all_timepoints": "False", "feat_start_tp": "3", "feat_end_tp": "9"}) == (
        3,
        9,
    )
    assert _resolve_timepoint_range({"all_timepoints": "False", "start_timepoint": 2, "end_timepoint": 7}) == (2, 7)
    assert _resolve_timepoint_range({}) == (0, None)


@pytest.mark.unit
def test_timepoint_range_blank_and_sentinel_values_fall_back():
    assert _resolve_timepoint_range({"feat_all_timepoints": "False", "feat_start_tp": "", "feat_end_tp": "-1"}) == (
        0,
        None,
    )
    assert _resolve_timepoint_range(
        {"feat_all_timepoints": "False", "feat_start_tp": "abc", "feat_end_tp": "auto"}
    ) == (0, None)
    assert _resolve_timepoint_range({"feat_all_timepoints": "False", "feat_end_tp": "x"}) == (0, None)


@pytest.mark.unit
def test_lf_variant_preflight_reads_registered_csv_key(tmp_path):
    """The variant check previously read only the request-path name, so a CSV's
    lf_model_variant never triggered it."""
    (tmp_path / "img.tif").write_bytes(b"II*\x00")
    params = {
        "seg_run_nuclei": "True",
        "label_free_enabled": "True",
        "label_free_model_dir": str(tmp_path),
        "lf_model_variant": "no_such_variant",
    }
    with pytest.raises(ValueError, match="no_such_variant"):
        validate_segmentation_config(params, tmp_path)
    # existing variant passes the check
    (tmp_path / "v2").mkdir()
    params["lf_model_variant"] = "v2"
    validate_segmentation_config(params, tmp_path)


@pytest.mark.unit
def test_cp_metric_list_defaults_stay_empty():
    """batch_processor auto-enables CellProfiler from non-empty metric lists
    (needs_cp_sizeshape / needs_cp_intensity), so populated registry defaults
    would force CP on for every project regardless of feat_cp_enabled."""
    by_name = {p["Parameter"]: p for p in DEFAULT_PARAMS}
    for key in (
        "feat_shape_basic",
        "feat_shape_advanced",
        "feat_percentiles",
        "feat_cp_areashape",
        "feat_cp_intensity",
    ):
        assert by_name[key]["Value"] == "", f"{key} default must stay empty (opt-in)"


@pytest.mark.unit
def test_timepoint_range_tolerates_whitespace_padding():
    assert _resolve_timepoint_range({"feat_all_timepoints": " true "}) == (0, None)
    assert _resolve_timepoint_range(
        {"feat_all_timepoints": "False", "feat_start_tp": " 3 ", "feat_end_tp": " -1 "}
    ) == (3, None)


@pytest.mark.unit
def test_lf_variant_blank_registered_key_falls_back_to_legacy_name(tmp_path):
    (tmp_path / "img.tif").write_bytes(b"II*\x00")
    params = {
        "seg_run_nuclei": "True",
        "label_free_enabled": "True",
        "label_free_model_dir": str(tmp_path),
        "lf_model_variant": "",
        "label_free_model_variant": "legacy_missing",
    }
    with pytest.raises(ValueError, match="legacy_missing"):
        validate_segmentation_config(params, tmp_path)


@pytest.mark.unit
def test_nuclei_prefix_selection_reads_canonical_method_key():
    """seg_method is migrate-deleted; a migrated CSV only carries seg_nuclei_method."""
    method, prefix = select_compartment_preproc_prefix({"seg_nuclei_method": "3d_flows"}, "nuclei")
    assert (method, prefix) == ("3d_flows", "seg_flow_")
    # legacy fallback still honored
    method, prefix = select_compartment_preproc_prefix({"seg_method": "3d_flows"}, "nuclei")
    assert (method, prefix) == ("3d_flows", "seg_flow_")
    assert select_compartment_preproc_prefix({}, "nuclei") == ("2d_stitched", "seg_stitch_")


@pytest.mark.unit
def test_migrate_heals_legacy_seg_preproc_rows(tmp_path):
    """The unreachable 2d/3d generation and noise_floor_value rows are removed on migrate."""
    from bfs2.config.params_io import load_params_csv, migrate_params_csv, save_params_csv

    csv_path = tmp_path / "old.csv"
    save_params_csv(
        csv_path,
        [
            {"Parameter": "seg_nuclei_3d_invert", "Value": "True", "Stage": "segment", "Description": ""},
            {"Parameter": "seg_stitch_noise_floor_value", "Value": "0.05", "Stage": "segment", "Description": ""},
        ],
        backup=False,
    )
    migrate_params_csv(csv_path)
    params = load_params_csv(csv_path)
    assert "seg_nuclei_3d_invert" not in params
    assert "seg_stitch_noise_floor_value" not in params
    # the live replacements are seeded from defaults
    assert params["seg_stitch_noise_floor_scale"] == "2.0"


@pytest.mark.unit
def test_canonical_stretch_method_maps_display_strings():
    """The radio stores display strings; the dispatch compares against 'minmax'."""
    assert _canonical_stretch_method("Min/Max Stretch") == "minmax"
    assert _canonical_stretch_method("minmax") == "minmax"
    assert _canonical_stretch_method("Percentile Stretch") == "percentile"
    assert _canonical_stretch_method("percentile") == "percentile"
    assert _canonical_stretch_method("") == "percentile"
    assert _canonical_stretch_method(None) == "percentile"


@pytest.mark.unit
def test_stretch_extra_kwargs_reads_registered_keys():
    params = {
        "seg_stitch_minmax_auto": "False",
        "seg_stitch_minmax_min": "100",
        "seg_stitch_minmax_max": "5000",
        "seg_stitch_tile_norm_blocksize": "64",
        "seg_stitch_tile_norm_smooth3d": "2",
    }
    kw = _stretch_extra_kwargs(params, "seg_stitch_")
    assert kw == {
        "minmax_auto": False,
        "minmax_min": 100.0,
        "minmax_max": 5000.0,
        "tile_norm_blocksize": 64.0,
        "tile_norm_smooth3D": 2.0,
    }


@pytest.mark.unit
def test_stretch_extra_kwargs_defaults_and_blanks():
    """Missing/blank/garbage cells fall back; auto defaults to per-timepoint bounds."""
    kw = _stretch_extra_kwargs({"seg_flow_minmax_min": "", "seg_flow_minmax_max": "abc"}, "seg_flow_")
    assert kw["minmax_auto"] is True
    assert kw["minmax_min"] == 0.0
    assert kw["minmax_max"] == 65535.0
    assert kw["tile_norm_blocksize"] == 0.0


@pytest.mark.unit
def test_stretch_extra_kwargs_rejects_non_finite_bounds():
    """float('nan')/float('inf') parse fine but a nan bound NaNs the whole volume."""
    kw = _stretch_extra_kwargs(
        {"seg_stitch_minmax_min": "nan", "seg_stitch_minmax_max": "inf", "seg_stitch_tile_norm_blocksize": "-inf"},
        "seg_stitch_",
    )
    assert kw["minmax_min"] == 0.0
    assert kw["minmax_max"] == 65535.0
    assert kw["tile_norm_blocksize"] == 0.0


@pytest.mark.unit
def test_stretch_extra_kwargs_cell_falls_back_to_nuclei():
    """H4 convention: an unset cell value inherits the matching nuclei value."""
    params = {"seg_stitch_tile_norm_blocksize": "32", "seg_cell_stitch_minmax_auto": "False"}
    kw = _stretch_extra_kwargs(params, "seg_cell_stitch_", "seg_stitch_")
    assert kw["tile_norm_blocksize"] == 32.0
    assert kw["minmax_auto"] is False


@pytest.mark.unit
def test_migrate_heals_dead_registered_rows(tmp_path):
    """Audit B1/B2 dead keys are removed from existing CSVs on migrate."""
    from bfs2.config.params_io import load_params_csv, migrate_params_csv, save_params_csv

    dead = [
        "crop_mode",
        "pipeline_run_visualize",
        "pipeline_scenes",
        "seg_lf_nuclei",
        "seg_lf_cell",
        "seg_multi_roi_min_gap_vox",
        "seg_save_individual_slices",
        "seg_save_3d_masks",
        "pipeline_checkpoints",
        "feat_mask_type",
        "seg_custom_input_path",
    ]
    live = {"Parameter": "pipeline_selected_scenes", "Value": "scene-1", "Stage": "pipeline", "Description": ""}
    csv_path = tmp_path / "old.csv"
    save_params_csv(
        csv_path,
        [{"Parameter": k, "Value": "stale", "Stage": "pipeline", "Description": ""} for k in dead] + [live],
        backup=False,
    )
    migrate_params_csv(csv_path)
    params = load_params_csv(csv_path)
    for key in dead:
        assert key not in params, f"{key} survived migration"
    # the live canonical sibling survives migration with its value intact
    assert params["pipeline_selected_scenes"] == "scene-1"


@pytest.mark.unit
def test_migrate_drops_the_dead_gap_distance_rows(tmp_path):
    """track_max_gap_dist / track_max_gap_dist_um reached no tracking code (gap closing gates
    on the search radius), so an old project CSV loses both rows on migrate."""
    from bfs2.config.params_io import load_params_csv, migrate_params_csv, save_params_csv

    csv_path = tmp_path / "old.csv"
    save_params_csv(
        csv_path,
        [
            {"Parameter": "track_max_gap_dist", "Value": "100.0", "Stage": "track", "Description": ""},
            {"Parameter": "track_max_gap_dist_um", "Value": "50.0", "Stage": "track", "Description": ""},
            {"Parameter": "track_max_gap_frac", "Value": "0.4", "Stage": "track", "Description": ""},
        ],
        backup=False,
    )
    migrate_params_csv(csv_path)
    params = load_params_csv(csv_path)
    assert "track_max_gap_dist" not in params
    assert "track_max_gap_dist_um" not in params
    # the live row beside them keeps its value
    assert params["track_max_gap_frac"] == "0.4"
