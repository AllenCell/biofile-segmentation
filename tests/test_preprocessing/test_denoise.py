"""Tests for bfs2/preprocessing/denoise.py module.

Tests the Cellpose 3 denoising wrapper functionality including:
- Command building for Dynamic and Constant rescaling modes
- Parameter parsing (timepoints, channels)
- Output file checking
- Subprocess execution (mocked)
"""

import inspect
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pandas as pd
import pytest


def _finished_tiff(path) -> None:
    """Write a tiny finished TIFF stack: skip-if-exists now opens an existing output before trusting it."""
    import numpy as np
    import tifffile

    tifffile.imwrite(path, np.zeros((2, 4, 4), dtype=np.uint16))


@pytest.mark.unit
def test_parse_timepoint_range_single():
    """Test parsing single timepoint."""
    from bfs2.preprocessing.denoise import parse_timepoint_range

    result = parse_timepoint_range("5")
    assert result == (5, 5), "Single timepoint should return (tp, tp)"


@pytest.mark.unit
def test_parse_timepoint_range_range():
    """Test parsing timepoint range."""
    from bfs2.preprocessing.denoise import parse_timepoint_range

    result = parse_timepoint_range("1-10")
    assert result == (1, 10), "Range should return (start, end)"

    result = parse_timepoint_range("5-20")
    assert result == (5, 20)


@pytest.mark.unit
def test_parse_timepoint_range_list_inputs():
    """Test parsing contiguous list-style timepoint selections."""
    from bfs2.preprocessing.denoise import parse_timepoint_range

    assert parse_timepoint_range([1, 2]) == (1, 2)
    assert parse_timepoint_range((3, 4, 5)) == (3, 5)
    assert parse_timepoint_range("[6, 7]") == (6, 7)


@pytest.mark.unit
def test_parse_timepoint_range_empty():
    """Test parsing empty timepoint string."""
    from bfs2.preprocessing.denoise import parse_timepoint_range

    assert parse_timepoint_range("") is None
    assert parse_timepoint_range(None) is None
    assert parse_timepoint_range("   ") is None


@pytest.mark.unit
def test_parse_timepoint_range_invalid():
    """Test invalid timepoint strings raise ValueError."""
    from bfs2.preprocessing.denoise import parse_timepoint_range

    # Invalid formats should raise ValueError
    with pytest.raises(ValueError):
        parse_timepoint_range("abc")

    with pytest.raises(ValueError):
        parse_timepoint_range("1-")

    with pytest.raises(ValueError):
        parse_timepoint_range("-5")

    with pytest.raises(ValueError):
        parse_timepoint_range("a-b")

    with pytest.raises(ValueError):
        parse_timepoint_range([1, 3])


@pytest.mark.unit
def test_parse_channel_selection_single():
    """Test parsing single channel."""
    from bfs2.preprocessing.denoise import parse_channel_selection

    result = parse_channel_selection("0")
    assert result == [0]

    result = parse_channel_selection("1")
    assert result == [1]


@pytest.mark.unit
def test_parse_channel_selection_multiple():
    """Test parsing multiple channels."""
    from bfs2.preprocessing.denoise import parse_channel_selection

    result = parse_channel_selection("0,1")
    assert result == [0, 1]

    result = parse_channel_selection("0,1,2")
    assert result == [0, 1, 2]

    # With spaces
    result = parse_channel_selection("0, 1, 2")
    assert result == [0, 1, 2]


@pytest.mark.unit
def test_parse_channel_selection_all():
    """Test parsing 'all' channels."""
    from bfs2.preprocessing.denoise import parse_channel_selection

    result = parse_channel_selection("all")
    assert result == ["all"]

    result = parse_channel_selection("ALL")
    assert result == ["all"]


@pytest.mark.unit
def test_parse_channel_selection_empty():
    """Test empty channel selection defaults to [0]."""
    from bfs2.preprocessing.denoise import parse_channel_selection

    result = parse_channel_selection("")
    assert result == [0]

    result = parse_channel_selection(None)
    assert result == [0]


@pytest.mark.unit
def test_check_denoise_output_exists_no_dir(temp_output_dir):
    """Test output check when directory doesn't exist."""
    from bfs2.preprocessing.denoise import check_denoise_output_exists

    nonexistent = temp_output_dir / "nonexistent"
    result = check_denoise_output_exists(nonexistent, "0", None)
    assert result is False


@pytest.mark.unit
def test_check_denoise_output_exists_empty_dir(temp_output_dir):
    """Test output check with empty directory."""
    from bfs2.preprocessing.denoise import check_denoise_output_exists

    # Create empty Denoised directory
    denoised_dir = temp_output_dir / "Denoised"
    denoised_dir.mkdir(parents=True)

    result = check_denoise_output_exists(temp_output_dir, "0", None)
    assert result is False


@pytest.mark.unit
def test_check_denoise_output_exists_with_files(temp_output_dir):
    """Test output check with existing denoised files."""
    from bfs2.preprocessing.denoise import check_denoise_output_exists

    # Create Denoised directory with files
    denoised_dir = temp_output_dir / "Denoised"
    denoised_dir.mkdir(parents=True)

    # Create mock output file
    _finished_tiff(denoised_dir / "test_C0_T0001.tif")

    result = check_denoise_output_exists(temp_output_dir, "0", None)
    assert result is True


@pytest.mark.unit
def test_check_denoise_output_exists_with_timepoint_range(temp_output_dir):
    """Test output check with specific timepoint range."""
    from bfs2.preprocessing.denoise import check_denoise_output_exists

    denoised_dir = temp_output_dir / "Denoised"
    denoised_dir.mkdir(parents=True)

    # Create files for timepoints 1-3, channel 0
    for tp in range(1, 4):
        _finished_tiff(denoised_dir / f"test_C0_T{tp:04d}.tif")

    # Check for complete range (should pass)
    result = check_denoise_output_exists(temp_output_dir, "0", (1, 3))
    assert result is True

    # Check for incomplete range (should fail - missing T0004)
    result = check_denoise_output_exists(temp_output_dir, "0", (1, 4))
    assert result is False


@pytest.mark.unit
def test_check_denoise_output_exists_multichannel(temp_output_dir):
    """Test output check with multiple channels."""
    from bfs2.preprocessing.denoise import check_denoise_output_exists

    denoised_dir = temp_output_dir / "Denoised"
    denoised_dir.mkdir(parents=True)

    # Create files for 2 channels, 2 timepoints
    for ch in [0, 1]:
        for tp in [1, 2]:
            _finished_tiff(denoised_dir / f"test_C{ch}_T{tp:04d}.tif")

    # Check for both channels (should pass)
    result = check_denoise_output_exists(temp_output_dir, "0,1", (1, 2))
    assert result is True

    # Check with missing channel (should fail)
    result = check_denoise_output_exists(temp_output_dir, "0,1,2", (1, 2))
    assert result is False


@pytest.mark.unit
def test_enumerate_existing_denoise_outputs_empty_dir(temp_output_dir):
    """Empty directory returns empty set."""
    from bfs2.preprocessing.denoise import enumerate_existing_denoise_outputs

    assert enumerate_existing_denoise_outputs(temp_output_dir, [0, 1]) == set()


@pytest.mark.unit
def test_enumerate_existing_denoise_outputs_no_channels_requested(temp_output_dir):
    """No requested channels -> empty set even if files exist."""
    from bfs2.preprocessing.denoise import enumerate_existing_denoise_outputs

    _finished_tiff(temp_output_dir / "foo_C0_T0001.tif")
    assert enumerate_existing_denoise_outputs(temp_output_dir, []) == set()


@pytest.mark.unit
def test_enumerate_existing_denoise_outputs_filters_to_requested(temp_output_dir):
    """Files for un-requested channels are excluded from the returned set."""
    from bfs2.preprocessing.denoise import enumerate_existing_denoise_outputs

    _finished_tiff(temp_output_dir / "foo_C0_T0001.tif")
    _finished_tiff(temp_output_dir / "foo_C1_T0001.tif")
    _finished_tiff(temp_output_dir / "foo_C1_T0002.tif")
    _finished_tiff(temp_output_dir / "foo_C2_T0099.tif")

    assert enumerate_existing_denoise_outputs(temp_output_dir, [1]) == {(1, 1), (1, 2)}
    assert enumerate_existing_denoise_outputs(temp_output_dir, [0, 1]) == {
        (0, 1),
        (1, 1),
        (1, 2),
    }


@pytest.mark.unit
def test_enumerate_existing_denoise_outputs_scans_denoised_subdir(temp_output_dir):
    """Both the output_dir root and output_dir/Denoised are scanned."""
    from bfs2.preprocessing.denoise import enumerate_existing_denoise_outputs

    _finished_tiff(temp_output_dir / "root_C0_T0001.tif")
    sub = temp_output_dir / "Denoised"
    sub.mkdir()
    _finished_tiff(sub / "child_C0_T0007.tif")

    assert enumerate_existing_denoise_outputs(temp_output_dir, [0]) == {(0, 1), (0, 7)}


@pytest.mark.unit
def test_enumerate_existing_denoise_outputs_handles_ome_tiff(temp_output_dir):
    """Single-channel OME-TIFF naming (_C<ch>_T<tp>.ome.tif) is parsed."""
    from bfs2.preprocessing.denoise import enumerate_existing_denoise_outputs

    _finished_tiff(temp_output_dir / "scene_C1_T0042.ome.tif")
    _finished_tiff(temp_output_dir / "scene_C1_T0043.tiff")

    assert enumerate_existing_denoise_outputs(temp_output_dir, [1]) == {(1, 42), (1, 43)}


@pytest.mark.unit
def test_enumerate_existing_denoise_outputs_ignores_unparseable(temp_output_dir):
    """Filenames without _C<ch>_T<tp> pattern are silently skipped."""
    from bfs2.preprocessing.denoise import enumerate_existing_denoise_outputs

    (temp_output_dir / "stats.json").touch()
    _finished_tiff(temp_output_dir / "no_pattern.tif")
    _finished_tiff(temp_output_dir / "good_C0_T0001.tif")

    assert enumerate_existing_denoise_outputs(temp_output_dir, [0]) == {(0, 1)}


@pytest.mark.unit
def test_build_denoise_command_dynamic_mode(temp_output_dir, tmp_path):
    """Test command building for Dynamic rescaling mode."""
    from bfs2.preprocessing.denoise import build_denoise_command

    # Create a fake raw file
    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    # Create fake runner script
    runner_script = Path(__file__).parent.parent.parent / "original_scripts" / "denoise_cp3_runner.py"
    runner_script.parent.mkdir(parents=True, exist_ok=True)
    if not runner_script.exists():
        runner_script.touch()

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_norm": "percentile",
        "denoise_p_low": 1.0,
        "denoise_p_high": 99.0,
        "denoise_channels": "0",
        "gpu_workers": 4,
        "io_workers": 2,
        "denoise_eval_mode": "slice",
        "cp3_env_type": "conda",
        "save_raw": "False",
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file), output_dir=temp_output_dir, params=params, cp3_env_name="cellpose3"
    )

    assert cmd is not None
    assert "conda" in cmd
    assert "run" in cmd
    assert "-n" in cmd
    assert "cellpose3" in cmd
    assert "--mode" in cmd
    assert "dynamic" in cmd
    assert "--norm" in cmd
    assert "percentile" in cmd


@pytest.mark.unit
def test_build_denoise_command_constant_mode(temp_output_dir, tmp_path):
    """Test command building for Constant rescaling mode."""
    from bfs2.preprocessing.denoise import build_denoise_command

    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    # Ensure runner script exists
    runner_script = Path(__file__).parent.parent.parent / "original_scripts" / "denoise_cp3_runner.py"
    runner_script.parent.mkdir(parents=True, exist_ok=True)
    if not runner_script.exists():
        runner_script.touch()

    params = {
        "denoise_method": "Constant Rescaling",
        "denoise_channels": "0",
        "gpu_workers": 4,
        "io_workers": 2,
        "denoise_eval_mode": "slice",
        "save_raw": "False",
        "const_ch0_raw_max": 2000,
        "const_ch0_p99": 8000,
        "const_ch0_out_min": 0,
        "const_ch0_out_max": 65535,
        "cp3_env_type": "conda",
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file), output_dir=temp_output_dir, params=params, cp3_env_name="cellpose3"
    )

    assert cmd is not None
    assert "--mode" in cmd
    assert "constant" in cmd
    # Channel-specific flags (--ch0_raw_max instead of --raw_max)
    assert "--ch0_raw_max" in cmd
    assert "2000" in cmd
    assert "--ch0_out_min" in cmd
    assert "0" in cmd or "0.0" in cmd
    assert "--ch0_out_max" in cmd
    assert "65535" in cmd or "65535.0" in cmd


@pytest.mark.unit
def test_build_denoise_command_with_timepoint_range(temp_output_dir, tmp_path):
    """Test command building with timepoint range."""
    from bfs2.preprocessing.denoise import build_denoise_command

    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    runner_script = Path(__file__).parent.parent.parent / "original_scripts" / "denoise_cp3_runner.py"
    runner_script.parent.mkdir(parents=True, exist_ok=True)
    if not runner_script.exists():
        runner_script.touch()

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
        "gpu_workers": 4,
        "tp_range": "1-10",  # Timepoint range
        "cp3_env_type": "conda",
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file), output_dir=temp_output_dir, params=params, cp3_env_name="cellpose3"
    )

    assert cmd is not None
    assert "--tp_start" in cmd
    assert "1" in cmd
    assert "--tp_end" in cmd
    assert "10" in cmd


@pytest.mark.unit
def test_build_denoise_command_with_scene(temp_output_dir, tmp_path):
    """Test command building with scene index."""
    from bfs2.preprocessing.denoise import build_denoise_command

    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    runner_script = Path(__file__).parent.parent.parent / "original_scripts" / "denoise_cp3_runner.py"
    runner_script.parent.mkdir(parents=True, exist_ok=True)
    if not runner_script.exists():
        runner_script.touch()

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
        "gpu_workers": 4,
        "cp3_env_type": "conda",
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file),
        output_dir=temp_output_dir,
        params=params,
        scene_idx=2,  # Scene index
        cp3_env_name="cellpose3",
    )

    assert cmd is not None
    assert "--scene" in cmd
    assert "2" in cmd


@pytest.mark.unit
def test_build_denoise_command_with_cp3_python(temp_output_dir, tmp_path):
    """Test command building with explicit CP3 Python path."""
    from bfs2.preprocessing.denoise import build_denoise_command

    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    # Create fake python executable
    fake_python = tmp_path / "python.exe"
    fake_python.touch()

    runner_script = Path(__file__).parent.parent.parent / "original_scripts" / "denoise_cp3_runner.py"
    runner_script.parent.mkdir(parents=True, exist_ok=True)
    if not runner_script.exists():
        runner_script.touch()

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
        "gpu_workers": 4,
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file), output_dir=temp_output_dir, params=params, cp3_python=str(fake_python)
    )

    assert cmd is not None
    assert str(fake_python) in cmd
    # Should NOT use conda run when explicit python provided
    assert "conda" not in cmd


@pytest.mark.unit
@pytest.mark.skip(reason="Cannot test missing runner script without affecting other tests")
def test_build_denoise_command_missing_runner_script(temp_output_dir, tmp_path):
    """Test command building fails when runner script missing.

    TODO: This test should verify that build_denoise_command returns None
    or raises an error when the runner script doesn't exist. However,
    testing this would require deleting/moving the script which could
    affect other tests running in parallel.
    """
    pass


@pytest.mark.unit
def test_build_denoise_command_save_raw_flag(temp_output_dir, tmp_path):
    """Test that save_raw is NOT passed to denoise command.

    Note: save_raw is only used for Raw Extraction step, NOT denoise.
    The denoise command should NOT include --save_raw flag.
    """
    from bfs2.preprocessing.denoise import build_denoise_command

    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    runner_script = Path(__file__).parent.parent.parent / "original_scripts" / "denoise_cp3_runner.py"
    runner_script.parent.mkdir(parents=True, exist_ok=True)
    if not runner_script.exists():
        runner_script.touch()

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
        "save_raw": "True",  # This should NOT affect denoise command
        "cp3_env_type": "conda",
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file), output_dir=temp_output_dir, params=params, cp3_env_name="cellpose3"
    )

    assert cmd is not None
    # save_raw is NOT used by denoise - only for Raw Extraction
    assert "--save_raw" not in cmd


@pytest.mark.unit
def test_run_denoise_subprocess_mock():
    """Test subprocess execution with mocking."""
    from bfs2.preprocessing.denoise import run_denoise_subprocess

    # Mock subprocess to avoid actual execution
    with patch("subprocess.Popen") as mock_popen:
        # Setup mock process
        mock_process = MagicMock()
        mock_process.stdout = ["Line 1\n", "Line 2\n", "Line 3\n"]
        mock_process.wait.return_value = 0
        mock_popen.return_value = mock_process

        cmd = ["python", "script.py", "--arg", "value"]
        exit_code, output_lines = run_denoise_subprocess(cmd)

        assert exit_code == 0
        assert len(output_lines) == 3
        assert output_lines[0] == "Line 1"
        assert output_lines[1] == "Line 2"
        assert output_lines[2] == "Line 3"


@pytest.mark.unit
def test_run_denoise_subprocess_with_callback():
    """Test subprocess execution with output callback."""
    from bfs2.preprocessing.denoise import run_denoise_subprocess

    callback_lines = []

    def mock_callback(line):
        callback_lines.append(line)

    with patch("subprocess.Popen") as mock_popen:
        mock_process = MagicMock()
        mock_process.stdout = ["Output line 1\n", "Output line 2\n"]
        mock_process.wait.return_value = 0
        mock_popen.return_value = mock_process

        cmd = ["python", "test.py"]
        exit_code, output_lines = run_denoise_subprocess(cmd, output_callback=mock_callback)

        assert exit_code == 0
        assert len(callback_lines) == 2
        assert callback_lines[0] == "Output line 1"
        assert callback_lines[1] == "Output line 2"


@pytest.mark.unit
def test_run_denoise_subprocess_error():
    """Test subprocess execution error handling."""
    from bfs2.preprocessing.denoise import run_denoise_subprocess

    with patch("subprocess.Popen") as mock_popen:
        # Simulate subprocess failure
        mock_popen.side_effect = Exception("Subprocess failed")

        cmd = ["invalid", "command"]
        exit_code, output_lines = run_denoise_subprocess(cmd)

        assert exit_code == 1
        assert len(output_lines) == 1
        assert "Subprocess error" in output_lines[0]


@pytest.mark.unit
def test_denoise_cp3_missing_input_file(temp_output_dir):
    """Test denoise_cp3 with missing input file."""
    from bfs2.preprocessing.denoise import denoise_cp3

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
    }

    with pytest.raises(FileNotFoundError):
        denoise_cp3(raw_path="nonexistent.nd2", output_dir=temp_output_dir, params=params, cp3_env_name="cellpose3")


@pytest.mark.unit
def test_denoise_cp3_skip_if_exists(temp_output_dir, tmp_path):
    """Test denoise_cp3 with skip_if_exists enabled."""
    from bfs2.preprocessing.denoise import denoise_cp3

    # Create fake input file
    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    # Create existing output
    denoised_dir = temp_output_dir / "Denoised"
    denoised_dir.mkdir(parents=True)
    _finished_tiff(denoised_dir / "test_C0_T0001.tif")

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
        "denoise_skip_if_exists": "True",  # Skip if exists
    }

    # Should skip and return exit_code=0
    exit_code, output_dir = denoise_cp3(
        raw_path=str(raw_file), output_dir=temp_output_dir, params=params, cp3_env_name="cellpose3"
    )

    assert exit_code == 0
    assert output_dir == temp_output_dir


@pytest.mark.unit
def test_denoise_cp3_skip_if_exists_passes_channel_count(temp_output_dir, tmp_path, monkeypatch):
    """denoise_cp3 must pass params['channel_count'] through as expected_channel_count
    so channels_spec='all' triggers the strict per-channel skip check."""
    from bfs2.preprocessing import denoise as denoise_mod

    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    captured: dict = {}

    def fake_check(output_dir, channels_spec, tp_range, *, expected_channel_count=None):
        captured["output_dir"] = output_dir
        captured["channels_spec"] = channels_spec
        captured["tp_range"] = tp_range
        captured["expected_channel_count"] = expected_channel_count
        # Return True so denoise_cp3 short-circuits after the skip check.
        return True

    monkeypatch.setattr(denoise_mod, "check_denoise_output_exists", fake_check)

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "all",
        "denoise_skip_if_exists": "True",
        "channel_count": "3",
        # With a range: without one, the parallel runner checks each (channel, timepoint) itself.
        "tp_range": "1-2",
    }

    exit_code, _ = denoise_mod.denoise_cp3(
        raw_path=str(raw_file), output_dir=temp_output_dir, params=params, cp3_env_name="cellpose3"
    )

    assert exit_code == 0
    assert captured["expected_channel_count"] == 3
    assert captured["channels_spec"] == "all"


@pytest.mark.unit
def test_denoise_cp3_invalid_command_config(temp_output_dir, tmp_path):
    """Test denoise_cp3 with invalid command configuration."""
    from bfs2.preprocessing.denoise import denoise_cp3

    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
    }

    # No cp3_python or cp3_env_name provided: should raise a ValueError whose
    # message includes the env-type/name/path context so users can diagnose.
    with pytest.raises(ValueError, match="CP3 environment not found"):
        denoise_cp3(
            raw_path=str(raw_file),
            output_dir=temp_output_dir,
            params=params,
            cp3_python=None,
            cp3_env_name=None,  # Invalid: no environment specified
        )


@pytest.mark.unit
def test_denoise_batch_from_csv_mock(temp_output_dir, tmp_path):
    """Test batch denoising from CSV with mocking."""
    from bfs2.preprocessing.denoise import denoise_batch_from_csv

    # Create mock CSV with file paths
    csv_data = pd.DataFrame({"path": [str(tmp_path / "file1.nd2"), str(tmp_path / "file2.nd2")], "valid": [True, True]})

    # Create fake files
    (tmp_path / "file1.nd2").touch()
    (tmp_path / "file2.nd2").touch()

    # Create expected directory structure with TIFF files so resolve_denoise_input works
    for fname in ["file1", "file2"]:
        raw_dir = temp_output_dir / "Raw" / f"{fname}_S0"
        raw_dir.mkdir(parents=True, exist_ok=True)
        _finished_tiff(raw_dir / "test_C0_T0001.tif")

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
        "gpu_workers": 2,
    }

    # Mock both denoise_cp3 and resolve_denoise_input_path
    with (
        patch("bfs2.preprocessing.denoise.denoise_cp3") as mock_denoise,
        patch("bfs2.preprocessing.denoise.resolve_denoise_input_path") as mock_resolve,
    ):
        mock_denoise.return_value = (0, temp_output_dir)
        mock_resolve.return_value = temp_output_dir / "Raw" / "file1_S0"

        logger = denoise_batch_from_csv(
            dataset_paths=csv_data, output_base_dir=temp_output_dir, params=params, cp3_env_name="cellpose3"
        )

        # Should have called denoise (exact count depends on implementation)
        assert logger is not None
        summary = logger.get_summary()
        assert summary is not None


@pytest.mark.unit
def test_denoise_batch_error_handling(temp_output_dir, tmp_path):
    """Test batch denoising error handling."""
    from bfs2.preprocessing.denoise import denoise_batch_from_csv

    csv_data = pd.DataFrame({"path": [str(tmp_path / "file1.nd2"), str(tmp_path / "file2.nd2")], "valid": [True, True]})

    # Create both files
    (tmp_path / "file1.nd2").touch()
    (tmp_path / "file2.nd2").touch()

    # Create expected directory structure
    for fname in ["file1", "file2"]:
        raw_dir = temp_output_dir / "Raw" / f"{fname}_S0"
        raw_dir.mkdir(parents=True, exist_ok=True)
        _finished_tiff(raw_dir / "test_C0_T0001.tif")

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
    }

    # Mock denoise_cp3 and resolve path: first succeeds, second fails
    with (
        patch("bfs2.preprocessing.denoise.denoise_cp3") as mock_denoise,
        patch("bfs2.preprocessing.denoise.resolve_denoise_input_path") as mock_resolve,
    ):
        mock_denoise.side_effect = [
            (0, temp_output_dir),  # First call succeeds
            FileNotFoundError("File not found"),  # Second call fails
        ]
        mock_resolve.return_value = temp_output_dir / "Raw" / "file1_S0"

        logger = denoise_batch_from_csv(
            dataset_paths=csv_data, output_base_dir=temp_output_dir, params=params, cp3_env_name="cellpose3"
        )

        # Logger should exist and have records
        assert logger is not None
        summary = logger.get_summary()
        assert "success" in summary.lower() or "failed" in summary.lower()


@pytest.mark.unit
def test_denoise_command_worker_configuration(temp_output_dir, tmp_path):
    """Test worker configuration in denoise command."""
    from bfs2.preprocessing.denoise import build_denoise_command

    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    runner_script = Path(__file__).parent.parent.parent / "original_scripts" / "denoise_cp3_runner.py"
    runner_script.parent.mkdir(parents=True, exist_ok=True)
    if not runner_script.exists():
        runner_script.touch()

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
        "gpu_workers": 8,  # Custom worker count
        "io_workers": 4,  # Custom file workers
        "cp3_env_type": "conda",
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file), output_dir=temp_output_dir, params=params, cp3_env_name="cellpose3"
    )

    assert cmd is not None
    assert "--max_workers" in cmd
    assert "8" in cmd
    assert "--file_workers" in cmd
    assert "4" in cmd


@pytest.mark.unit
def test_denoise_eval_mode_configuration(temp_output_dir, tmp_path):
    """Test eval_mode configuration (slice vs 3d)."""
    from bfs2.preprocessing.denoise import build_denoise_command

    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    runner_script = Path(__file__).parent.parent.parent / "original_scripts" / "denoise_cp3_runner.py"
    runner_script.parent.mkdir(parents=True, exist_ok=True)
    if not runner_script.exists():
        runner_script.touch()

    # Test slice mode
    params_slice = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
        "denoise_eval_mode": "slice",
        "cp3_env_type": "conda",
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file), output_dir=temp_output_dir, params=params_slice, cp3_env_name="cellpose3"
    )

    assert "--eval_mode" in cmd
    assert "slice" in cmd

    # Test 3d mode
    params_3d = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
        "denoise_eval_mode": "3d",
        "cp3_env_type": "conda",
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file), output_dir=temp_output_dir, params=params_3d, cp3_env_name="cellpose3"
    )

    assert "3d" in cmd


# --- check_denoise_output_exists: per-channel + diagnostic logging tests ---


@pytest.mark.unit
def test_check_denoise_output_exists_logs_missing_dir(tmp_path, caplog):
    """No output dir at all: should log NOT triggered with absolute path."""
    import logging as _logging

    from bfs2.preprocessing.denoise import check_denoise_output_exists

    missing = tmp_path / "ghost"
    with caplog.at_level(_logging.INFO, logger="bfs2.preprocessing.denoise"):
        result = check_denoise_output_exists(missing, "0", None)
    assert result is False
    assert "output dir does not exist" in caplog.text


@pytest.mark.unit
def test_check_denoise_output_exists_specific_channel_no_tp_range_requires_per_channel(tmp_path, caplog):
    """When tp_range is None, every requested channel must have at least one TIFF."""
    import logging as _logging

    from bfs2.preprocessing.denoise import check_denoise_output_exists

    denoised = tmp_path / "Denoised"
    denoised.mkdir(parents=True)
    # Only C0 exists; we request C0 + C1.
    _finished_tiff(denoised / "sample_C0_T0001.tif")

    with caplog.at_level(_logging.INFO, logger="bfs2.preprocessing.denoise"):
        result = check_denoise_output_exists(tmp_path, "0,1", None)
    assert result is False
    assert "missing TIFFs" in caplog.text
    assert "C1" in caplog.text


@pytest.mark.unit
def test_check_denoise_output_exists_specific_channel_no_tp_range_pass(tmp_path):
    """When every requested channel has at least one TIFF (any TP), skip triggers."""
    from bfs2.preprocessing.denoise import check_denoise_output_exists

    denoised = tmp_path / "Denoised"
    denoised.mkdir(parents=True)
    # User's data starts at T0002 — should still skip when both channels are present.
    _finished_tiff(denoised / "sample_C0_T0002.tif")
    _finished_tiff(denoised / "sample_C1_T0002.tif")

    assert check_denoise_output_exists(tmp_path, "0,1", None) is True


@pytest.mark.unit
def test_check_denoise_output_exists_all_without_count_falls_back_to_any_tif(tmp_path, caplog):
    """channels_spec='all' with no expected_channel_count uses non-strict any-TIFF check."""
    import logging as _logging

    from bfs2.preprocessing.denoise import check_denoise_output_exists

    denoised = tmp_path / "Denoised"
    denoised.mkdir(parents=True)
    _finished_tiff(denoised / "sample_C0_T0001.tif")

    with caplog.at_level(_logging.WARNING, logger="bfs2.preprocessing.denoise"):
        result = check_denoise_output_exists(tmp_path, "all", None)
    assert result is True
    assert "expected_channel_count not provided" in caplog.text


@pytest.mark.unit
def test_check_denoise_output_exists_all_with_count_requires_every_channel(tmp_path):
    """channels_spec='all' + expected_channel_count enumerates and verifies every channel."""
    from bfs2.preprocessing.denoise import check_denoise_output_exists

    denoised = tmp_path / "Denoised"
    denoised.mkdir(parents=True)
    # Only C0 and C1 present, but caller expects 4 channels.
    _finished_tiff(denoised / "sample_C0_T0001.tif")
    _finished_tiff(denoised / "sample_C1_T0001.tif")

    assert check_denoise_output_exists(tmp_path, "all", (1, 1), expected_channel_count=4) is False

    # Add C2 and C3 → should now trigger skip.
    _finished_tiff(denoised / "sample_C2_T0001.tif")
    _finished_tiff(denoised / "sample_C3_T0001.tif")
    assert check_denoise_output_exists(tmp_path, "all", (1, 1), expected_channel_count=4) is True


@pytest.mark.unit
def test_check_denoise_output_exists_logs_absolute_path(tmp_path, caplog):
    """Diagnostic log should include the absolute resolved output path."""
    import logging as _logging

    from bfs2.preprocessing.denoise import check_denoise_output_exists

    denoised = tmp_path / "Denoised"
    denoised.mkdir(parents=True)

    with caplog.at_level(_logging.INFO, logger="bfs2.preprocessing.denoise"):
        check_denoise_output_exists(tmp_path, "0", (1, 1))

    abs_path = str(tmp_path.resolve())
    assert abs_path in caplog.text or str(tmp_path) in caplog.text


@pytest.mark.unit
def test_check_denoise_output_exists_all_with_tp_range_requires_count(tmp_path, caplog):
    """channels_spec='all' + timepoint_range but no expected_channel_count must NOT vacuously skip."""
    import logging as _logging

    from bfs2.preprocessing.denoise import check_denoise_output_exists

    denoised = tmp_path / "Denoised"
    denoised.mkdir(parents=True)
    # A random TIFF exists — prior buggy code would short-circuit to True here.
    _finished_tiff(denoised / "sample_C0_T0001.tif")

    with caplog.at_level(_logging.INFO, logger="bfs2.preprocessing.denoise"):
        result = check_denoise_output_exists(tmp_path, "all", (1, 3))
    assert result is False
    assert "requires expected_channel_count" in caplog.text


@pytest.mark.unit
def test_check_denoise_output_exists_empty_channels_spec_returns_false(tmp_path, caplog):
    """channels_spec that parses to an empty channel list must NOT vacuously skip."""
    import logging as _logging

    from bfs2.preprocessing.denoise import check_denoise_output_exists

    _finished_tiff(tmp_path / "any_C0_T0001.tif")

    with caplog.at_level(_logging.WARNING, logger="bfs2.preprocessing.denoise"):
        # Empty string parses to [].
        assert check_denoise_output_exists(tmp_path, "", None) is False
        # Lone comma parses to [].
        assert check_denoise_output_exists(tmp_path, ",", None) is False
    assert "no valid channels parsed" in caplog.text


def _make_fake_venv(root: Path, name: str) -> Path:
    """Create a directory that looks like a venv (Windows + POSIX)."""
    venv = root / name
    (venv / "Scripts").mkdir(parents=True, exist_ok=True)
    (venv / "bin").mkdir(parents=True, exist_ok=True)
    (venv / "Scripts" / "python.exe").write_text("")
    (venv / "bin" / "python").write_text("")
    return venv


@pytest.mark.unit
def test_resolve_cp3_python_explicit_path_wins(tmp_path):
    """Explicit cp3_python arg takes priority over params."""
    from bfs2.preprocessing.denoise import resolve_cp3_python_from_params

    venv = _make_fake_venv(tmp_path, "explicit_env")
    explicit = venv / "Scripts" / "python.exe"

    python_exe, _env_name = resolve_cp3_python_from_params(
        {"cp3_env_type": "venv", "cp3_env_name": "ignored"},
        cp3_python=str(explicit),
    )
    assert python_exe == str(explicit)


@pytest.mark.unit
def test_resolve_cp3_python_accepts_venv_directory(tmp_path):
    """cp3_python pointing at a venv *directory* resolves the interpreter inside."""
    from bfs2.preprocessing.denoise import resolve_cp3_python_from_params

    venv = _make_fake_venv(tmp_path, "cp3_env")
    python_exe, _ = resolve_cp3_python_from_params(
        {"cp3_env_type": "direct"},
        cp3_python=str(venv),  # a directory, not python.exe
    )
    assert python_exe is not None
    assert Path(python_exe).parent.parent == venv


@pytest.mark.unit
def test_resolve_cp3_python_accepts_conda_env_directory(tmp_path):
    """cp3_python pointing at a conda env *directory* (python.exe at the root)
    resolves the interpreter — matches what the UI 'direct' picker yields."""
    from bfs2.preprocessing.denoise import resolve_cp3_python_from_params

    conda_env = tmp_path / ".conda" / "envs" / "cp3_3.13"
    conda_env.mkdir(parents=True)
    (conda_env / "python.exe").write_text("")  # conda layout: python.exe at root

    python_exe, _ = resolve_cp3_python_from_params(
        {"cp3_env_type": "direct", "cp3_env_path": str(tmp_path / "stale_venv")},
        cp3_python=str(conda_env),
    )
    assert python_exe == str(conda_env / "python.exe")


@pytest.mark.unit
def test_resolve_cp3_python_from_env_path(tmp_path):
    """cp3_env_path resolves to venv python."""
    from bfs2.preprocessing.denoise import resolve_cp3_python_from_params

    venv = _make_fake_venv(tmp_path, "my-cp3")
    params = {
        "cp3_env_type": "venv",
        "cp3_env_path": str(venv),
        "cp3_env_name": "my-cp3",
    }
    python_exe, env_name = resolve_cp3_python_from_params(params)
    assert python_exe is not None
    assert Path(python_exe).parent.parent == venv
    assert env_name == "my-cp3"


@pytest.mark.unit
def test_resolve_cp3_python_auto_detect_by_env_name(tmp_path, monkeypatch):
    """When cp3_env_path is empty, search BFS root candidates using cp3_env_name."""
    from bfs2.preprocessing import denoise as denoise_mod

    venv = _make_fake_venv(tmp_path, "cp3_3.13")
    monkeypatch.setattr(denoise_mod, "_find_bfs_root_candidates", lambda: [tmp_path])

    params = {"cp3_env_type": "venv", "cp3_env_name": "cp3_3.13"}
    python_exe, env_name = denoise_mod.resolve_cp3_python_from_params(params)
    assert python_exe is not None
    assert Path(python_exe).parent.parent == venv
    assert env_name == "cp3_3.13"


@pytest.mark.unit
def test_resolve_cp3_python_legacy_dot_venv_cp3(tmp_path, monkeypatch):
    """Falls back to .venv-cp3 when cp3_env_name directory isn't found."""
    from bfs2.preprocessing import denoise as denoise_mod

    venv = _make_fake_venv(tmp_path, ".venv-cp3")
    monkeypatch.setattr(denoise_mod, "_find_bfs_root_candidates", lambda: [tmp_path])

    params = {"cp3_env_type": "venv", "cp3_env_name": "missing-env"}
    python_exe, _ = denoise_mod.resolve_cp3_python_from_params(params)
    assert python_exe is not None
    assert Path(python_exe).parent.parent == venv


@pytest.mark.unit
def test_resolve_cp3_python_conda_returns_none_python(tmp_path, monkeypatch):
    """Conda env type: no python path resolved locally; returns None to signal conda fallback."""
    from bfs2.preprocessing import denoise as denoise_mod

    monkeypatch.setattr(denoise_mod, "_find_bfs_root_candidates", lambda: [tmp_path])
    params = {"cp3_env_type": "conda", "cp3_env_name": "bfs2-cp3"}

    python_exe, env_name = denoise_mod.resolve_cp3_python_from_params(params)
    assert python_exe is None
    assert env_name == "bfs2-cp3"


@pytest.mark.unit
def test_resolve_cp3_python_conda_ignores_stale_venv_path(tmp_path, monkeypatch):
    """Conda env type must NOT resolve a venv interpreter from a stale
    cp3_env_path — selecting conda should use the named conda env even when an
    old venv path is still present in the config."""
    from bfs2.preprocessing import denoise as denoise_mod

    # A real, resolvable venv directory left over from a prior venv install.
    stale_venv = _make_fake_venv(tmp_path, ".venv-cp3")
    monkeypatch.setattr(denoise_mod, "_find_bfs_root_candidates", lambda: [tmp_path])

    params = {
        "cp3_env_type": "conda",
        "cp3_env_name": "cp3_3.13",
        "cp3_env_path": str(stale_venv),
    }
    python_exe, env_name = denoise_mod.resolve_cp3_python_from_params(params)
    assert python_exe is None, "conda mode must not resolve the stale venv python"
    assert env_name == "cp3_3.13"


@pytest.mark.unit
def test_resolve_cp3_python_conda_explicit_python_still_wins(tmp_path):
    """An explicit, on-disk cp3_python overrides conda env_type."""
    from bfs2.preprocessing.denoise import resolve_cp3_python_from_params

    venv = _make_fake_venv(tmp_path, "explicit_env")
    explicit = venv / "Scripts" / "python.exe"

    python_exe, _env_name = resolve_cp3_python_from_params(
        {"cp3_env_type": "conda", "cp3_env_name": "cp3_3.13"},
        cp3_python=str(explicit),
    )
    assert python_exe == str(explicit)


@pytest.mark.unit
def test_resolve_cp3_python_venv_missing_returns_none(tmp_path, monkeypatch):
    """venv type with no matching directory returns (None, env_name)."""
    from bfs2.preprocessing import denoise as denoise_mod

    monkeypatch.setattr(denoise_mod, "_find_bfs_root_candidates", lambda: [tmp_path])
    params = {"cp3_env_type": "venv", "cp3_env_name": "does_not_exist"}

    python_exe, env_name = denoise_mod.resolve_cp3_python_from_params(params)
    assert python_exe is None
    assert env_name == "does_not_exist"


@pytest.mark.unit
def test_resolve_cp3_python_rejects_directory_for_explicit_path(tmp_path, monkeypatch):
    """cp3_python pointing at a directory must not silently pass — require a file."""
    from bfs2.preprocessing import denoise as denoise_mod

    # Keep auto-detection from picking something up in cwd.
    monkeypatch.setattr(denoise_mod, "_find_bfs_root_candidates", lambda: [])

    bogus_dir = tmp_path / "not_an_interpreter"
    bogus_dir.mkdir()

    python_exe, _ = denoise_mod.resolve_cp3_python_from_params(
        {"cp3_env_type": "venv"},
        cp3_python=str(bogus_dir),
    )
    assert python_exe is None


@pytest.mark.unit
def test_resolve_cp3_python_rejects_directory_for_params_python(tmp_path, monkeypatch):
    """params['cp3_python'] pointing at a directory must not silently pass."""
    from bfs2.preprocessing import denoise as denoise_mod

    monkeypatch.setattr(denoise_mod, "_find_bfs_root_candidates", lambda: [])

    bogus_dir = tmp_path / "also_a_dir"
    bogus_dir.mkdir()

    python_exe, _ = denoise_mod.resolve_cp3_python_from_params(
        {"cp3_env_type": "venv", "cp3_python": str(bogus_dir)},
    )
    assert python_exe is None


@pytest.mark.unit
def test_find_bfs_root_candidates_prefers_package_root_over_cwd(tmp_path, monkeypatch):
    """Package-derived candidates must come before Path.cwd() so the launch
    directory can't override the install root when both contain a same-named env.
    """
    from bfs2.preprocessing import denoise as denoise_mod

    fake_cwd = tmp_path / "launch_dir"
    fake_cwd.mkdir()
    (fake_cwd / "BFS.py").touch()  # make cwd a plausible BFS root

    monkeypatch.chdir(fake_cwd)
    candidates = denoise_mod._find_bfs_root_candidates()

    # The real package root (where denoise.py actually lives) should appear in
    # the list before cwd — callers iterate in order.
    here = Path(denoise_mod.__file__).resolve()
    package_roots = [p for p in here.parents if (p / "pyproject.toml").exists()]
    if package_roots:
        pkg_root = package_roots[0]
        assert pkg_root in candidates
        assert candidates.index(pkg_root) < candidates.index(fake_cwd.resolve()), (
            f"cwd {fake_cwd} should not precede package root {pkg_root}: {candidates}"
        )


# ---------------------------------------------------------------------------
# Scene reconciliation / missing-scene visibility helpers
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_denoise_source_folders_auto_returns_priority_list():
    """Auto source returns the ordered preprocessed-folder preference list."""
    from bfs2.preprocessing.denoise import _denoise_source_folders

    folders = _denoise_source_folders("Auto (use preprocessing chain)")
    assert folders is not None
    # Most-processed first, Raw last.
    assert folders[0] == "FixedOffsetCorrected_AttenuationCorrected"
    assert folders[-1] == "Raw"


@pytest.mark.unit
def test_denoise_source_folders_explicit_param_maps_to_single_folder():
    """A specific param value maps to exactly one folder."""
    from bfs2.preprocessing.denoise import _denoise_source_folders

    assert _denoise_source_folders("br_attenuationcorrected") == ["BROffsetCorrected_AttenuationCorrected"]


@pytest.mark.unit
def test_denoise_source_folders_unknown_returns_none():
    """An unrecognized source returns None so callers can reject it."""
    from bfs2.preprocessing.denoise import _denoise_source_folders

    assert _denoise_source_folders("not-a-real-source") is None


@pytest.mark.unit
def test_denoise_filename_stem_strips_known_extensions():
    """Known image extensions are stripped from the raw filename."""
    from bfs2.preprocessing.denoise import _denoise_filename_stem

    assert _denoise_filename_stem("C:/data/file.nd2") == "file"
    assert _denoise_filename_stem("/data/sample.ome.zarr") == "sample"


@pytest.mark.unit
def test_denoise_filename_stem_preserves_decimal_coordinates():
    """Inner dots (decimal stage coordinates) must be preserved."""
    from bfs2.preprocessing.denoise import _denoise_filename_stem

    name = "3500008161_20251118_Nikon1_25.23_40.6.nd2"
    assert _denoise_filename_stem(name) == "3500008161_20251118_Nikon1_25.23_40.6"


@pytest.mark.unit
def test_discover_preprocessed_scene_indices_finds_noncontiguous(tmp_path):
    """Discovery returns the scene numbers of folders that contain TIFFs."""
    from bfs2.preprocessing.denoise import discover_preprocessed_scene_indices

    stem = "exp_25.23_40.6"
    base = tmp_path / "FixedOffsetCorrected_AttenuationCorrected"
    for s in (0, 1, 3, 9):
        d = base / f"{stem}_S{s}"
        d.mkdir(parents=True)
        _finished_tiff(d / "x_C0_T0001.tif")

    result = discover_preprocessed_scene_indices(f"/raw/{stem}.nd2", tmp_path, "Auto (use preprocessing chain)", {})
    assert result == [0, 1, 3, 9]


@pytest.mark.unit
def test_discover_preprocessed_scene_indices_ignores_folders_without_tiffs(tmp_path):
    """Scene folders with no TIFFs are not counted as available input."""
    from bfs2.preprocessing.denoise import discover_preprocessed_scene_indices

    stem = "exp"
    base = tmp_path / "FixedOffsetCorrected_AttenuationCorrected"
    good = base / f"{stem}_S0"
    good.mkdir(parents=True)
    _finished_tiff(good / "x_C0_T0001.tif")
    (base / f"{stem}_S1").mkdir()  # empty, should be ignored

    assert discover_preprocessed_scene_indices(f"/raw/{stem}.nd2", tmp_path, "auto", {}) == [0]


@pytest.mark.unit
def test_discover_preprocessed_scene_indices_empty_when_none(tmp_path):
    """No matching folders yields an empty list (no crash)."""
    from bfs2.preprocessing.denoise import discover_preprocessed_scene_indices

    assert discover_preprocessed_scene_indices("/raw/missing.nd2", tmp_path, "auto", {}) == []


@pytest.mark.unit
def test_discover_preprocessed_scene_indices_unknown_source(tmp_path):
    """An unknown source short-circuits to an empty list."""
    from bfs2.preprocessing.denoise import discover_preprocessed_scene_indices

    assert discover_preprocessed_scene_indices("/raw/x.nd2", tmp_path, "bogus", {}) == []


@pytest.mark.unit
def test_summarize_missing_scenes_empty_when_all_success():
    """All-success outcomes produce no summary."""
    from bfs2.preprocessing.denoise import summarize_missing_scenes

    outcomes = [("/raw/a.nd2", 0, "success", ""), ("/raw/a.nd2", 1, "success", "")]
    assert summarize_missing_scenes(outcomes) == ""


@pytest.mark.unit
def test_summarize_missing_scenes_lists_failures_with_reason():
    """Non-success scenes are listed with their status and reason."""
    from bfs2.preprocessing.denoise import summarize_missing_scenes

    outcomes = [
        ("/raw/a.nd2", 0, "success", ""),
        ("/raw/a.nd2", 1, "missing_input", "no preprocessed input found"),
        ("/raw/b.nd2", 2, "failed", "exit code 1"),
    ]
    summary = summarize_missing_scenes(outcomes)
    assert "2 scene(s) produced no denoised output" in summary
    assert "a.nd2 scene S1: missing_input (no preprocessed input found)" in summary
    assert "b.nd2 scene S2: failed (exit code 1)" in summary
    # Successful scene must not appear.
    assert "scene S0" not in summary


@pytest.mark.unit
def test_discover_preprocessed_scene_indices_aggregates_across_folders(tmp_path):
    """Scenes living only in a lower-priority source folder are still found."""
    from bfs2.preprocessing.denoise import discover_preprocessed_scene_indices

    stem = "exp"
    # S0 only in the top-priority folder; S1 only in a lower-priority one.
    top = tmp_path / "FixedOffsetCorrected_AttenuationCorrected" / f"{stem}_S0"
    top.mkdir(parents=True)
    _finished_tiff(top / "x_C0_T0001.tif")
    low = tmp_path / "FixedOffsetCorrected" / f"{stem}_S1"
    low.mkdir(parents=True)
    _finished_tiff(low / "x_C0_T0001.tif")

    assert discover_preprocessed_scene_indices(f"/raw/{stem}.nd2", tmp_path, "auto", {}) == [0, 1]


@pytest.mark.unit
def test_discover_preprocessed_scene_indices_unreadable_folder_does_not_abort(tmp_path, monkeypatch):
    """An OSError while scanning a folder is logged and skipped, not raised."""
    from bfs2.preprocessing.denoise import discover_preprocessed_scene_indices

    stem = "exp"
    base = tmp_path / "FixedOffsetCorrected_AttenuationCorrected"
    base.mkdir(parents=True)

    real_iterdir = Path.iterdir

    def fake_iterdir(self):
        if self == base:
            raise OSError("permission denied")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", fake_iterdir)

    # Must not propagate the OSError; no other folder has scenes -> empty.
    assert discover_preprocessed_scene_indices(f"/raw/{stem}.nd2", tmp_path, "auto", {}) == []


# ---------------------------------------------------------------------------
# P22: constant-mode channels="all" must resolve the real channel count
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_resolve_all_channel_indices_uses_channel_count_param():
    """P22: an explicit channel_count param wins (no hardcoded 4-channel guess)."""
    from bfs2.preprocessing.denoise import _resolve_all_channel_indices

    assert _resolve_all_channel_indices("ignored", {"channel_count": 6}) == [0, 1, 2, 3, 4, 5]
    assert _resolve_all_channel_indices("ignored", {"channel_count": "2"}) == [0, 1]


@pytest.mark.unit
def test_resolve_all_channel_indices_scans_tiff_folder(tmp_path):
    """P22: when given a folder of extracted TIFFs, the channel indices are
    discovered from the filenames, not assumed to be [0, 1, 2, 3]."""
    from bfs2.preprocessing.denoise import _resolve_all_channel_indices

    for ch in (0, 1, 2, 3, 4, 5):
        _finished_tiff(tmp_path / f"sample_S0_C{ch}_T0001.tif")

    assert _resolve_all_channel_indices(str(tmp_path), {}) == [0, 1, 2, 3, 4, 5]


@pytest.mark.unit
def test_build_denoise_command_constant_all_channels_not_hardcoded(tmp_path):
    """P22 regression: constant mode + channels='all' over a 6-channel dataset
    must emit per-channel flags for all 6 channels (ch4/ch5 included), instead
    of silently truncating to the old hardcoded [0, 1, 2, 3]."""
    from bfs2.preprocessing.denoise import build_denoise_command

    raw_dir = tmp_path / "raw_tiffs"
    raw_dir.mkdir()
    for ch in range(6):
        _finished_tiff(raw_dir / f"sample_S0_C{ch}_T0001.tif")

    cmd = build_denoise_command(
        raw_path=str(raw_dir),
        output_dir=tmp_path / "out",
        params={
            "denoise_method": "Constant Rescaling",
            "denoise_channels": "all",
            "cp3_env_type": "conda",
        },
        cp3_env_name="cellpose3",
    )

    assert cmd is not None
    # The previously-dropped channels must now have per-channel flags.
    assert "--ch4_raw_max" in cmd
    assert "--ch5_raw_max" in cmd


# ---------------------------------------------------------------------------
# P24: denoise_cp3_batched must use a strict per-(channel,timepoint) skip check
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_denoise_cp3_batched_does_not_skip_partial_scene(tmp_path, monkeypatch):
    """P24: a scene with only a partial output set must NOT be skipped. The old
    'any *.tif exists' check would skip it; the strict check reprocesses it."""
    import bfs2.preprocessing.denoise as denoise_mod
    from bfs2.preprocessing.denoise import denoise_cp3_batched

    complete = tmp_path / "scene_complete"
    complete.mkdir()
    _finished_tiff(complete / "x_C0_T0001.tif")
    _finished_tiff(complete / "x_C1_T0001.tif")

    partial = tmp_path / "scene_partial"
    partial.mkdir()
    _finished_tiff(partial / "x_C0_T0001.tif")  # missing C1 → incomplete

    processed: list[str] = []

    def fake_denoise_cp3(*, raw_path, output_dir, **kwargs):
        processed.append(str(output_dir))
        return 0, Path(output_dir)

    monkeypatch.setattr(denoise_mod, "denoise_cp3", fake_denoise_cp3)

    scene_entries = [
        {"raw_path": "/raw/x.nd2", "output_dir": str(complete), "scene_idx": 0},
        {"raw_path": "/raw/x.nd2", "output_dir": str(partial), "scene_idx": 1},
    ]

    denoise_cp3_batched(
        scene_entries,
        params={
            "denoise_skip_if_exists": "True",
            "denoise_channels": "0,1",
            "tp_range": "1",
            "denoise_use_gpu": False,
        },
    )

    # Complete scene skipped (not reprocessed); partial scene reprocessed.
    assert str(complete) not in processed, "complete scene should have been skipped"
    assert str(partial) in processed, "partial scene was wrongly skipped (P24 regression)"


@pytest.mark.unit
def test_denoise_cp3_batched_skips_only_when_complete(tmp_path):
    """P24: when every scene's full (channel, timepoint) set exists, all scenes
    are skipped and nothing is processed."""
    from bfs2.preprocessing.denoise import denoise_cp3_batched

    results = []
    for name in ("a", "b"):
        d = tmp_path / f"scene_{name}"
        d.mkdir()
        _finished_tiff(d / "x_C0_T0001.tif")
        _finished_tiff(d / "x_C1_T0001.tif")
        results.append(d)

    out = denoise_cp3_batched(
        [{"raw_path": "/raw/x.nd2", "output_dir": str(d), "scene_idx": i} for i, d in enumerate(results)],
        params={
            "denoise_skip_if_exists": "True",
            "denoise_channels": "0,1",
            "tp_range": "1",
            "denoise_use_gpu": False,
        },
    )

    # Both scenes skipped → returned with exit code 0, no subprocess run.
    assert {str(p) for _, p in out} == {str(p) for p in results}
    assert all(code == 0 for code, _ in out)


class TestDenoiseTimepointMapping:
    """``tp_range`` counts 1..N; staged filenames carry the acquisition's numbering.

    A series staged as ``T0100``..``T0299`` met a ``tp_range`` window of 1-200, so
    only ``T0100``..``T0200`` passed the filter — 101 of 200 files — and the
    runner then reported "Completed 101/101 tasks" because 101 was all it had
    been handed. The stage returned success with half the dataset missing.
    """

    @staticmethod
    def _staged(tmp_path, first: int, count: int, ch: int = 1):
        d = tmp_path / "AttenuationCorrected_Crop" / "scene_S0"
        d.mkdir(parents=True)
        for t in range(first, first + count):
            _finished_tiff(d / f"stack_S0_C{ch}_T{t:04d}.tif")
        return d.parent

    @pytest.mark.unit
    def test_logical_range_maps_onto_the_filenames_on_disk(self, tmp_path):
        """Test that 1-200 selects all 200 files of a T0100..T0299 series."""
        from bfs2.preprocessing.denoise_parallel import resolve_timepoints_for_range

        staged = self._staged(tmp_path, first=100, count=200)

        tps = resolve_timepoints_for_range(staged, (1, 200))

        assert len(tps) == 200
        assert min(tps) == 100 and max(tps) == 299

    @pytest.mark.unit
    def test_a_subrange_selects_the_right_slice(self, tmp_path):
        """Test that 1-3 picks the first three timepoints, whatever they are numbered."""
        from bfs2.preprocessing.denoise_parallel import resolve_timepoints_for_range

        staged = self._staged(tmp_path, first=100, count=10)

        assert resolve_timepoints_for_range(staged, (1, 3)) == [100, 101, 102]

    @pytest.mark.unit
    def test_filenames_already_starting_at_one_are_unchanged(self, tmp_path):
        """Test that the conventional T0001.. layout behaves exactly as before."""
        from bfs2.preprocessing.denoise_parallel import resolve_timepoints_for_range

        staged = self._staged(tmp_path, first=1, count=5)

        assert resolve_timepoints_for_range(staged, (1, 5)) == [1, 2, 3, 4, 5]

    @pytest.mark.unit
    def test_a_non_directory_input_falls_back_to_the_literal_range(self, tmp_path):
        """Test that ND2/CZI inputs (not a staged directory) keep the old behaviour."""
        from bfs2.preprocessing.denoise_parallel import resolve_timepoints_for_range

        nd2 = tmp_path / "movie.nd2"
        nd2.touch()

        assert resolve_timepoints_for_range(nd2, (1, 4)) == [1, 2, 3, 4]

    @pytest.mark.unit
    def test_an_empty_directory_falls_back_to_the_literal_range(self, tmp_path):
        """Test that a directory with no parseable timepoints does not select nothing."""
        from bfs2.preprocessing.denoise_parallel import resolve_timepoints_for_range

        empty = tmp_path / "empty"
        empty.mkdir()

        assert resolve_timepoints_for_range(empty, (1, 3)) == [1, 2, 3]

    @pytest.mark.unit
    def test_a_range_past_the_end_is_truncated_not_extended(self, tmp_path):
        """Test that asking for more timepoints than exist yields only what exists."""
        from bfs2.preprocessing.denoise_parallel import resolve_timepoints_for_range

        staged = self._staged(tmp_path, first=100, count=5)

        assert resolve_timepoints_for_range(staged, (1, 50)) == [100, 101, 102, 103, 104]

    @pytest.mark.unit
    def test_forwarded_range_uses_filename_numbering_not_the_logical_window(self, tmp_path, monkeypatch):
        """Test that --tp_start/--tp_end carry the on-disk T values, not 1..N.

        The runner re-applies the forwarded range as a filter against the T
        parsed out of each filename, so forwarding the logical 1-200 for a
        series staged as T0100..T0299 matched nothing and the run aborted with
        "no input files were discovered".
        """
        from bfs2.preprocessing import denoise_parallel as dp

        staged = self._staged(tmp_path, first=100, count=200)
        captured: dict[str, object] = {}

        def _fake_task(**kwargs):
            captured.update(kwargs)
            return 0, "done", len(kwargs.get("channel_tasks") or {})

        monkeypatch.setattr(dp, "denoise_all_channels_task", _fake_task)

        exit_code, _ = dp.denoise_cp3_parallel(
            raw_path=str(staged),
            output_dir=str(tmp_path / "out"),
            params={
                "tp_range": "1-200",
                "denoise_channels": "1",
                "cp3_env_type": "venv",
                "cp3_python": sys.executable,
            },
            scene_idx=0,
            cp3_python=sys.executable,
        )

        assert exit_code == 0
        assert (captured["tp_start"], captured["tp_end"]) == (100, 299)


class TestDenoiseGpuTilerForwarding:
    """``denoise_gpu_tiler`` has to survive params -> task kwargs -> subprocess argv.

    The tiler batches ``trt_batch_size`` tiles per forward, so a TensorRT engine
    built with the default profile of 8 would reject it at execute time. Both
    values therefore have to travel together.
    """

    @pytest.mark.unit
    def test_flag_and_batch_reach_the_subprocess_argv(self):
        """Test that --gpu_tiler and a matching --trt_batch_size are emitted."""
        from bfs2.preprocessing.denoise_parallel import denoise_all_channels_task

        src = inspect.getsource(denoise_all_channels_task)

        assert '"--gpu_tiler"' in src
        assert '"--trt_batch_size", str(int(trt_batch_size))' in src

    @pytest.mark.unit
    def test_params_are_read_and_forwarded_by_the_parent(self):
        """Test that denoise_cp3_parallel reads the params and puts them in the kwargs."""
        from bfs2.preprocessing.denoise_parallel import denoise_cp3_parallel

        src = inspect.getsource(denoise_cp3_parallel)

        assert 'params.get("denoise_gpu_tiler"' in src
        assert 'params.get("denoise_trt_batch_size"' in src
        assert '"gpu_tiler": gpu_tiler,' in src
        assert '"trt_batch_size": trt_batch_size,' in src

    @pytest.mark.unit
    def test_the_runner_only_takes_the_fast_path_on_pre_normalized_input(self):
        """Test that the GPU tiler is gated on normalization already being off.

        ``run_net_tiled_gpu`` performs no normalization, so taking it when
        Cellpose was asked to normalize would silently skip that step.
        """
        from bfs2.preprocessing import denoise_cp3_runner

        src = inspect.getsource(denoise_cp3_runner.ThreadedDenoiser)

        assert "if pre_normalized and self.gpu_tiler_batch > 0:" in src

    @pytest.mark.unit
    def test_defaults_keep_the_tiler_off(self):
        """Test that the registered default does not change existing runs' output."""
        from bfs2.config._default_params import DEFAULT_PARAMS

        rows = {p["Parameter"]: p["Value"] for p in DEFAULT_PARAMS}

        assert rows["denoise_gpu_tiler"] == "False"
        assert int(rows["denoise_trt_batch_size"]) >= 36


# ---------------------------------------------------------------------------
# denoise_cp3's subprocess CUDA_VISIBLE_DEVICES must be relative to our own
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("params", "gpu_device", "inherited", "expected"),
    [
        ({}, 1, None, "1"),
        ({}, 0, "1", "1"),
        ({}, 1, "2,3", "3"),
        ({}, None, "2,3", None),
        ({"denoise_use_gpu": "false"}, 1, "2,3", None),
        ({"denoise_cuda_visible_devices": "5"}, 1, "2,3", "5"),
        ({"denoise_cuda_visible_devices": ""}, 1, "2,3", "3"),
    ],
    ids=[
        "unrestricted",
        "single-gpu-parent",
        "multi-gpu-parent",
        "no-device",
        "gpu-off",
        "explicit-wins",
        "blank-override",
    ],
)
def test_subprocess_cuda_visible_devices_maps_gpu_device_through_ours(
    monkeypatch, params, gpu_device, inherited, expected
):
    """Test gpu_device is mapped through the parent's CUDA_VISIBLE_DEVICES, never used as a physical id."""
    from bfs2.preprocessing.denoise import _subprocess_cuda_visible_devices

    if inherited is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", inherited)
    assert _subprocess_cuda_visible_devices(params, gpu_device) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("gpu_device", "expected"),
    [(1, {"CUDA_VISIBLE_DEVICES": "3"}), (None, {})],
    ids=["pinned-through-parent", "no-device-inherits"],
)
def test_denoise_cp3_sequential_subprocess_env_follows_the_parent_restriction(
    temp_output_dir, tmp_path, monkeypatch, gpu_device, expected
):
    """Test the single-channel path hands its subprocess the physical GPU, or nothing to inherit ours."""
    import bfs2.preprocessing.denoise as denoise_mod

    raw_file = tmp_path / "test.nd2"
    raw_file.touch()
    captured: dict = {}

    def fake_run(cmd, output_callback=None, debug_mode=False, env_overrides=None):
        captured["env_overrides"] = env_overrides
        return 0, []

    monkeypatch.setattr(denoise_mod, "build_denoise_command", lambda **kwargs: ["python", "runner.py"])
    monkeypatch.setattr(denoise_mod, "run_denoise_subprocess", fake_run)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")

    exit_code, _ = denoise_mod.denoise_cp3(
        raw_path=str(raw_file),
        output_dir=temp_output_dir,
        params={"denoise_method": "Dynamic Rescaling", "denoise_channels": "0", "tp_range": "1"},
        gpu_device=gpu_device,
    )

    assert exit_code == 0
    assert captured["env_overrides"] == expected
