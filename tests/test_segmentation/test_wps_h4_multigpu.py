"""Tests for WPS-H4: multi-GPU cyto path follows seg_cell_method / cell_* prefix.

The cyto/cell compartment must use its OWN segmentation method (``seg_cell_method``)
and its OWN preprocessing prefix (``seg_cell_stitch_*`` / ``seg_cell_flow_*``) in the
parallel multi-GPU inference path, NOT the nuclei ``seg_method`` / ``seg_stitch_*`` /
``seg_flow_*`` values. At defaults the cell method falls back to the nuclei method so
behavior is unchanged; it diverges only when the user sets a different ``seg_cell_method``.
"""

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import load_params_csv, save_params_csv
from bfs2.segmentation.orchestrator import select_compartment_preproc_prefix

# The cell-preprocessing keys registered for H4.
CELL_PREPROC_KEYS = [
    "seg_cell_stitch_percentile_low",
    "seg_cell_stitch_percentile_high",
    "seg_cell_stitch_norm3d",
    "seg_cell_stitch_invert",
    "seg_cell_stitch_stretch_method",
    "seg_cell_stitch_enable_percentile_stretch",
    "seg_cell_stitch_noise_floor_enable",
    "seg_cell_stitch_noise_floor_scale",
    "seg_cell_stitch_noise_floor_min",
    "seg_cell_stitch_smooth_radius",
    "seg_cell_stitch_sharpen_radius",
    "seg_cell_stitch_minmax_auto",
    "seg_cell_stitch_minmax_min",
    "seg_cell_stitch_minmax_max",
    "seg_cell_stitch_tile_norm_blocksize",
    "seg_cell_stitch_tile_norm_smooth3d",
    "seg_cell_flow_percentile_low",
    "seg_cell_flow_percentile_high",
    "seg_cell_flow_norm3d",
    "seg_cell_flow_invert",
    "seg_cell_flow_stretch_method",
    "seg_cell_flow_enable_percentile_stretch",
    "seg_cell_flow_noise_floor_enable",
    "seg_cell_flow_noise_floor_scale",
    "seg_cell_flow_noise_floor_min",
    "seg_cell_flow_smooth_radius",
    "seg_cell_flow_sharpen_radius",
    "seg_cell_flow_minmax_auto",
    "seg_cell_flow_minmax_min",
    "seg_cell_flow_minmax_max",
    "seg_cell_flow_tile_norm_blocksize",
    "seg_cell_flow_tile_norm_smooth3d",
]


@pytest.mark.unit
def test_select_compartment_preproc_prefix_cell_diverges_from_nuclei():
    """Cell prefix/method follows seg_cell_method, independent of nuclei seg_method."""
    # Nuclei on 3d_flows, cell on 2d_stitched -> they must NOT share a prefix.
    params = {"seg_method": "3d_flows", "seg_cell_method": "2d_stitched"}

    nuc_method, nuc_prefix = select_compartment_preproc_prefix(params, "nuclei")
    cell_method, cell_prefix = select_compartment_preproc_prefix(params, "cell")

    assert nuc_method == "3d_flows"
    assert nuc_prefix == "seg_flow_"
    assert cell_method == "2d_stitched"
    assert cell_prefix == "seg_cell_stitch_"
    assert cell_method != nuc_method
    assert cell_prefix != nuc_prefix


@pytest.mark.unit
def test_select_compartment_preproc_prefix_cell_3d_flows():
    """Cell on 3d_flows resolves to the seg_cell_flow_ prefix."""
    params = {"seg_method": "2d_stitched", "seg_cell_method": "3d_flows"}

    cell_method, cell_prefix = select_compartment_preproc_prefix(params, "cell")

    assert cell_method == "3d_flows"
    assert cell_prefix == "seg_cell_flow_"


@pytest.mark.unit
def test_select_compartment_preproc_prefix_cyto_alias_matches_cell():
    """'cyto' is an alias of 'cell' and resolves to the same method/prefix."""
    params = {"seg_method": "2d_stitched", "seg_cell_method": "3d_flows"}

    assert select_compartment_preproc_prefix(params, "cyto") == select_compartment_preproc_prefix(params, "cell")


@pytest.mark.unit
def test_select_compartment_preproc_prefix_default_matches_nuclei():
    """At defaults (no seg_cell_method) the cell method falls back to nuclei method."""
    # Empty params: both default to 2d_stitched.
    params: dict[str, str] = {}
    nuc_method, _ = select_compartment_preproc_prefix(params, "nuclei")
    cell_method, cell_prefix = select_compartment_preproc_prefix(params, "cell")

    assert cell_method == nuc_method == "2d_stitched"
    # Cell still uses its own prefix namespace even when the method matches.
    assert cell_prefix == "seg_cell_stitch_"


@pytest.mark.unit
def test_cell_preproc_keys_registered_in_default_params():
    """All 16 cell-preproc keys are present in DEFAULT_PARAMS with stage 'segment'."""
    by_name = {row["Parameter"]: row for row in DEFAULT_PARAMS}
    for key in CELL_PREPROC_KEYS:
        assert key in by_name, f"{key} missing from DEFAULT_PARAMS"
        assert by_name[key]["Stage"] == "segment"


@pytest.mark.unit
def test_cell_preproc_defaults_mirror_nuclei_values():
    """Cell-preproc defaults verbatim-mirror the matching nuclei seg_stitch_*/seg_flow_* rows."""
    by_name = {row["Parameter"]: row["Value"] for row in DEFAULT_PARAMS}
    # (cell_key, nuclei_key) pairs that must share the same default value.
    pairs = [
        ("seg_cell_stitch_percentile_low", "seg_stitch_percentile_low"),
        ("seg_cell_stitch_percentile_high", "seg_stitch_percentile_high"),
        ("seg_cell_stitch_norm3d", "seg_stitch_norm3d"),
        ("seg_cell_stitch_invert", "seg_stitch_invert"),
        ("seg_cell_stitch_stretch_method", "seg_stitch_stretch_method"),
        ("seg_cell_stitch_enable_percentile_stretch", "seg_stitch_enable_percentile_stretch"),
        ("seg_cell_stitch_noise_floor_enable", "seg_stitch_noise_floor_enable"),
        ("seg_cell_stitch_noise_floor_scale", "seg_stitch_noise_floor_scale"),
        ("seg_cell_stitch_noise_floor_min", "seg_stitch_noise_floor_min"),
        ("seg_cell_stitch_smooth_radius", "seg_stitch_smooth_radius"),
        ("seg_cell_stitch_sharpen_radius", "seg_stitch_sharpen_radius"),
        ("seg_cell_stitch_minmax_auto", "seg_stitch_minmax_auto"),
        ("seg_cell_stitch_minmax_min", "seg_stitch_minmax_min"),
        ("seg_cell_stitch_minmax_max", "seg_stitch_minmax_max"),
        ("seg_cell_stitch_tile_norm_blocksize", "seg_stitch_tile_norm_blocksize"),
        ("seg_cell_stitch_tile_norm_smooth3d", "seg_stitch_tile_norm_smooth3d"),
        ("seg_cell_flow_percentile_low", "seg_flow_percentile_low"),
        ("seg_cell_flow_percentile_high", "seg_flow_percentile_high"),
        ("seg_cell_flow_norm3d", "seg_flow_norm3d"),
        ("seg_cell_flow_invert", "seg_flow_invert"),
        ("seg_cell_flow_stretch_method", "seg_flow_stretch_method"),
        ("seg_cell_flow_enable_percentile_stretch", "seg_flow_enable_percentile_stretch"),
        ("seg_cell_flow_noise_floor_enable", "seg_flow_noise_floor_enable"),
        ("seg_cell_flow_noise_floor_scale", "seg_flow_noise_floor_scale"),
        ("seg_cell_flow_noise_floor_min", "seg_flow_noise_floor_min"),
        ("seg_cell_flow_smooth_radius", "seg_flow_smooth_radius"),
        ("seg_cell_flow_sharpen_radius", "seg_flow_sharpen_radius"),
        ("seg_cell_flow_minmax_auto", "seg_flow_minmax_auto"),
        ("seg_cell_flow_minmax_min", "seg_flow_minmax_min"),
        ("seg_cell_flow_minmax_max", "seg_flow_minmax_max"),
        ("seg_cell_flow_tile_norm_blocksize", "seg_flow_tile_norm_blocksize"),
        ("seg_cell_flow_tile_norm_smooth3d", "seg_flow_tile_norm_smooth3d"),
    ]
    for cell_key, nuc_key in pairs:
        assert by_name[cell_key] == by_name[nuc_key], (
            f"{cell_key} default ({by_name[cell_key]!r}) must mirror {nuc_key} ({by_name[nuc_key]!r})"
        )


@pytest.mark.unit
def test_cell_preproc_keys_roundtrip_gui_to_csv_to_reload(tmp_path):
    """The cell-preproc keys persist GUI->CSV->reload via params_io."""
    # Simulate GUI-edited values distinct from defaults.
    edited = {
        "seg_cell_stitch_percentile_low": "2.5",
        "seg_cell_stitch_percentile_high": "97.5",
        "seg_cell_stitch_norm3d": "False",
        "seg_cell_stitch_invert": "True",
        "seg_cell_stitch_stretch_method": "Min/Max",
        "seg_cell_stitch_enable_percentile_stretch": "False",
        "seg_cell_stitch_noise_floor_enable": "True",
        "seg_cell_stitch_noise_floor_scale": "2.5",
        "seg_cell_stitch_noise_floor_min": "0.05",
        "seg_cell_flow_percentile_low": "3.0",
        "seg_cell_flow_percentile_high": "95.0",
        "seg_cell_flow_norm3d": "False",
        "seg_cell_flow_invert": "True",
        "seg_cell_flow_stretch_method": "Min/Max",
        "seg_cell_flow_enable_percentile_stretch": "False",
        "seg_cell_flow_noise_floor_enable": "True",
        "seg_cell_flow_noise_floor_scale": "3.0",
        "seg_cell_flow_noise_floor_min": "0.07",
    }
    rows = [{"Parameter": k, "Value": v, "Stage": "segment", "Description": ""} for k, v in edited.items()]

    csv_path = tmp_path / "params.csv"
    save_params_csv(csv_path, rows, backup=False)
    reloaded = load_params_csv(csv_path)

    for key, value in edited.items():
        assert reloaded[key] == value, f"{key} did not round-trip"
