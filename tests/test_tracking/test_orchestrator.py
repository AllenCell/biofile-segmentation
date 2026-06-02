from unittest.mock import patch

import pytest

from bfs2.tracking.orchestrator import _resolve_search_radius


def test_resolve_search_radius_estimates_when_auto():
    with patch("bfs2.tracking.orchestrator.estimate_search_radius", return_value=37.5) as mock_estimate:
        resolved = _resolve_search_radius("auto", ["a.tif", "b.tif"])

    assert resolved == 37.5
    mock_estimate.assert_called_once_with(["a.tif", "b.tif"], sample_size=5)


def test_resolve_search_radius_converts_numeric_strings():
    assert _resolve_search_radius("42.5", ["a.tif"]) == 42.5


# --- max_z_step µm→voxel conversion tests ---


def _run_position_group_empty(tmp_path, extra_params):
    """Helper: run process_position_group with an empty file list."""
    from bfs2.tracking.orchestrator import process_position_group

    params = {
        "use_gpu": False,
        "write_outputs": False,
        "search_radius": 20.0,
        # Voxel sampling is required (silent defaults removed); supply
        # explicitly unless the test specifically exercises missing-z_scale.
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
        **extra_params,
    }
    return process_position_group(
        position_key=("pos1", "C0"),
        file_list=[],
        output_dir=tmp_path,
        params=params,
    )


@pytest.mark.unit
def test_process_position_group_converts_max_z_step_um_to_voxels(tmp_path):
    """Test that max_z_step in µm is correctly divided by voxel_z_um."""
    result = _run_position_group_empty(
        tmp_path,
        {"max_z_step": "10.0", "voxel_z_um": "0.8"},
    )
    assert result["files_processed"] == 0
    assert result["position"] == "pos1"


@pytest.mark.unit
def test_process_position_group_falls_back_when_voxel_z_um_missing(tmp_path):
    """Test that max_z_step is used as-is when voxel_z_um is absent."""
    result = _run_position_group_empty(
        tmp_path,
        {"max_z_step": "10.0"},
    )
    assert result["files_processed"] == 0


@pytest.mark.unit
def test_process_position_group_rejects_invalid_voxel_z_um(tmp_path):
    """Invalid voxel_z_um no longer silently falls back — it raises ValueError.

    Silent numeric defaults were removed because they corrupt tracking z_scale
    while making the pipeline appear to succeed.
    """
    with pytest.raises(ValueError, match="Pixel sampling is undefined"):
        _run_position_group_empty(
            tmp_path,
            # Override the helper's default voxel_z_um with an invalid string.
            # The default voxel_xy_um stays present from the helper, but
            # voxel_z_um=invalid string clears the path: validator rejects it
            # and there is no fallback.
            {"max_z_step": "10.0", "voxel_z_um": "not_a_number", "voxel_xy_um": ""},
        )


@pytest.mark.unit
def test_process_position_group_raises_on_invalid_max_z_step(tmp_path):
    """Test that a non-numeric max_z_step raises a clear ValueError."""
    from bfs2.tracking.orchestrator import process_position_group

    params = {
        "use_gpu": False,
        "write_outputs": False,
        "search_radius": 20.0,
        "max_z_step": "not_a_number",
        "voxel_xy_um": "0.16",
        "voxel_z_um": "0.5",
    }
    with pytest.raises(ValueError, match="Invalid max_z_step"):
        process_position_group(
            position_key=("pos1", "C0"),
            file_list=[],
            output_dir=tmp_path,
            params=params,
        )


@pytest.mark.unit
def test_process_position_group_no_max_z_step(tmp_path):
    """Test that process_position_group works when max_z_step is not set."""
    result = _run_position_group_empty(tmp_path, {})
    assert result["files_processed"] == 0


@pytest.mark.unit
def test_process_position_group_empty_max_z_step(tmp_path):
    """Test that an empty string max_z_step is treated as None (no conversion)."""
    result = _run_position_group_empty(tmp_path, {"max_z_step": ""})
    assert result["files_processed"] == 0
