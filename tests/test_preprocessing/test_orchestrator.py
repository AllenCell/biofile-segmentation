from pathlib import Path
from unittest.mock import patch

import pytest

from bfs2.preprocessing.orchestrator import _denoise_scene_complete, run_preprocessing_pipeline


def test_run_preprocessing_pipeline_fails_when_denoise_returns_nonzero(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "sample_C0_T0001.tif").touch()
    output_dir = tmp_path / "output"

    with patch("bfs2.preprocessing.denoise.denoise_cp3", return_value=(1, output_dir / "Raw_Denoised")):
        result = run_preprocessing_pipeline(
            input_path=input_dir,
            output_dir=output_dir,
            denoise=True,
            black_reference=False,
            z_attenuation=False,
        )

    assert result["success"] is False
    assert "Denoising failed" in result["error"]


def test_run_preprocessing_pipeline_fails_when_denoise_produces_no_tiffs(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "sample_C0_T0001.tif").touch()
    output_dir = tmp_path / "output"
    denoised_dir = output_dir / "Raw_Denoised"
    denoised_dir.mkdir(parents=True, exist_ok=True)

    with patch("bfs2.preprocessing.denoise.denoise_cp3", return_value=(0, denoised_dir)):
        result = run_preprocessing_pipeline(
            input_path=input_dir,
            output_dir=output_dir,
            denoise=True,
            black_reference=False,
            z_attenuation=False,
        )

    assert result["success"] is False
    assert "produced no TIFF outputs" in result["error"]


# --- _denoise_scene_complete tests ---


@pytest.mark.unit
def test_denoise_scene_complete_false_when_output_dir_missing(tmp_path):
    """Test that _denoise_scene_complete returns False when output_dir does not exist."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "C0_T0001.tif").write_bytes(b"")
    output_dir = tmp_path / "nonexistent_output"

    assert _denoise_scene_complete(input_dir, output_dir, {}) is False


@pytest.mark.unit
def test_denoise_scene_complete_true_when_all_outputs_exist(tmp_path):
    """Test that _denoise_scene_complete returns True when every input tif has an output."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    for name in ["C0_T0001.tif", "C0_T0002.tif"]:
        (input_dir / name).write_bytes(b"")
        (output_dir / name).write_bytes(b"")

    assert _denoise_scene_complete(input_dir, output_dir, {}) is True


@pytest.mark.unit
def test_denoise_scene_complete_false_when_output_incomplete(tmp_path):
    """Test that _denoise_scene_complete returns False when any input tif is missing from output."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    (input_dir / "C0_T0001.tif").write_bytes(b"")
    (input_dir / "C0_T0002.tif").write_bytes(b"")
    (output_dir / "C0_T0001.tif").write_bytes(b"")  # Only first output exists

    assert _denoise_scene_complete(input_dir, output_dir, {}) is False


@pytest.mark.unit
def test_denoise_scene_complete_no_input_tifs_no_tp_range(tmp_path):
    """Test fallback for non-TIFF input with no tp_range — checks for any output .tif."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    # No .tif files in input (e.g. .nd2 or .czi)
    (input_dir / "sample.nd2").write_bytes(b"")

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "C0_T0001.tif").write_bytes(b"")

    assert _denoise_scene_complete(input_dir, output_dir, {}) is True


@pytest.mark.unit
def test_denoise_scene_complete_no_input_tifs_empty_output(tmp_path):
    """Test fallback for non-TIFF input with empty output dir returns False."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    # No output tifs

    assert _denoise_scene_complete(input_dir, output_dir, {}) is False


@pytest.mark.unit
def test_denoise_scene_complete_tiff_input_returns_false_for_empty_output(tmp_path):
    """Test that TIFF input with missing outputs returns False."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    (input_dir / "C0_T0001.tif").write_bytes(b"")
    # No corresponding output

    assert _denoise_scene_complete(input_dir, output_dir, {}) is False
