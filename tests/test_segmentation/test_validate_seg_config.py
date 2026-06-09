"""Tests for validate_segmentation_config (Issue #241).

Static segmentation config is validated ONCE before the per-timepoint
dispatch, aggregating all problems into a single ValueError instead of
re-raising the same error ~97x per scene.
"""

import pytest

from bfs2.segmentation.orchestrator import validate_segmentation_config


def _make_tiff_dir(tmp_path):
    """Create an input dir containing one TIFF and return it."""
    d = tmp_path / "preprocessed"
    d.mkdir()
    (d / "T0000.tif").write_bytes(b"II*\x00")  # minimal stub bytes
    return d


@pytest.mark.unit
def test_validate_segmentation_config_missing_model_path_raises_once(tmp_path):
    """A model path that does not exist on disk raises one actionable error."""
    in_dir = _make_tiff_dir(tmp_path)
    params = {
        "seg_run_nuclei": "True",
        "seg_run_cyto": "False",
        "seg_model_nuc": str(tmp_path / "does_not_exist" / "weights.pth"),
        "seg_roi_enable": "False",
    }
    with pytest.raises(ValueError) as excinfo:
        validate_segmentation_config(params, in_dir)
    msg = str(excinfo.value)
    assert "model not found" in msg
    assert "weights.pth" in msg


@pytest.mark.unit
def test_validate_segmentation_config_empty_model_ok_cpsam(tmp_path):
    """Empty seg_model_* collapses to built-in cpsam and validates cleanly."""
    in_dir = _make_tiff_dir(tmp_path)
    params = {
        "seg_run_nuclei": "True",
        "seg_run_cyto": "True",
        "seg_model_nuc": "",
        "seg_model_cyto": "   ",
        "seg_roi_enable": "False",
    }
    # Should not raise.
    validate_segmentation_config(params, in_dir)


@pytest.mark.unit
def test_validate_segmentation_config_builtin_name_ok(tmp_path):
    """A bare built-in id (cpsam/nuclei) is accepted without a path."""
    in_dir = _make_tiff_dir(tmp_path)
    params = {
        "seg_run_nuclei": "True",
        "seg_run_cyto": "False",
        "seg_model_nuc": "cpsam",
        "seg_roi_enable": "False",
    }
    validate_segmentation_config(params, in_dir)


@pytest.mark.unit
def test_validate_segmentation_config_missing_input_dir_raises(tmp_path):
    """A non-existent input directory raises."""
    params = {
        "seg_run_nuclei": "True",
        "seg_run_cyto": "False",
        "seg_model_nuc": "",
        "seg_roi_enable": "False",
    }
    missing = tmp_path / "nope"
    with pytest.raises(ValueError) as excinfo:
        validate_segmentation_config(params, missing)
    assert "Input directory not found" in str(excinfo.value)


@pytest.mark.unit
def test_validate_segmentation_config_input_dir_no_tiffs_raises(tmp_path):
    """An existing input dir with no TIFFs raises."""
    empty = tmp_path / "empty"
    empty.mkdir()
    params = {
        "seg_run_nuclei": "True",
        "seg_model_nuc": "",
        "seg_roi_enable": "False",
    }
    with pytest.raises(ValueError) as excinfo:
        validate_segmentation_config(params, empty)
    assert "No TIFF images found" in str(excinfo.value)


@pytest.mark.unit
def test_validate_segmentation_config_aggregates_multiple_problems(tmp_path):
    """Multiple problems are reported together in a single raise."""
    params = {
        "seg_run_nuclei": "True",
        "seg_model_nuc": str(tmp_path / "missing.pth"),
        "seg_roi_enable": "True",
        "seg_roi_source": "channel",
        "seg_roi_source_channel_index": "-1",
    }
    with pytest.raises(ValueError) as excinfo:
        validate_segmentation_config(params, tmp_path / "nope")
    msg = str(excinfo.value)
    assert "model not found" in msg
    assert "Input directory not found" in msg
    assert "channel index must be >= 0" in msg


@pytest.mark.unit
def test_validate_segmentation_config_bad_roi_channel_index_raises(tmp_path):
    """A non-integer ROI channel index raises."""
    in_dir = _make_tiff_dir(tmp_path)
    params = {
        "seg_run_nuclei": "True",
        "seg_model_nuc": "",
        "seg_roi_enable": "True",
        "seg_roi_source": "channel",
        "seg_roi_source_channel_index": "abc",
    }
    with pytest.raises(ValueError) as excinfo:
        validate_segmentation_config(params, in_dir)
    assert "channel index must be an integer" in str(excinfo.value)


@pytest.mark.unit
def test_validate_segmentation_config_no_target_enabled_raises(tmp_path):
    """Neither nuclei nor cyto enabled is a config error."""
    in_dir = _make_tiff_dir(tmp_path)
    params = {
        "seg_run_nuclei": "False",
        "seg_run_cyto": "False",
        "seg_roi_enable": "False",
    }
    with pytest.raises(ValueError) as excinfo:
        validate_segmentation_config(params, in_dir)
    assert "No segmentation target enabled" in str(excinfo.value)


@pytest.mark.unit
def test_validate_segmentation_config_label_free_missing_dir_raises(tmp_path):
    """Label-free enabled with a missing model dir raises."""
    in_dir = _make_tiff_dir(tmp_path)
    params = {
        "seg_run_nuclei": "True",
        "seg_model_nuc": "",
        "seg_roi_enable": "False",
        "label_free_enabled": "True",
        "label_free_model_dir": str(tmp_path / "no_lf_dir"),
    }
    with pytest.raises(ValueError) as excinfo:
        validate_segmentation_config(params, in_dir)
    assert "Label-free model directory not found" in str(excinfo.value)
