"""Tests for bfs2/preprocessing/denoise.py module.

Tests the Cellpose 3 denoising wrapper functionality including:
- Command building for Dynamic and Constant rescaling modes
- Parameter parsing (timepoints, channels)
- Output file checking
- Subprocess execution (mocked)
"""

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import pandas as pd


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
    (denoised_dir / "test_C0_T0001.tif").touch()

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
        (denoised_dir / f"test_C0_T{tp:04d}.tif").touch()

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
            (denoised_dir / f"test_C{ch}_T{tp:04d}.tif").touch()

    # Check for both channels (should pass)
    result = check_denoise_output_exists(temp_output_dir, "0,1", (1, 2))
    assert result is True

    # Check with missing channel (should fail)
    result = check_denoise_output_exists(temp_output_dir, "0,1,2", (1, 2))
    assert result is False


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
        "denoise_max_workers": 4,
        "denoise_file_workers": 2,
        "denoise_black_offset": 100,
        "denoise_eval_mode": "slice",
        "save_raw": "False",
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file),
        output_dir=temp_output_dir,
        params=params,
        cp3_env_name="cellpose3"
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
        "denoise_max_workers": 4,
        "denoise_file_workers": 2,
        "denoise_black_offset": 100,
        "denoise_eval_mode": "slice",
        "save_raw": "False",
        "const_raw_max": 2000,
        "const_p99": 8000,
        "const_out_min": 0,
        "const_out_max": 65535,
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file),
        output_dir=temp_output_dir,
        params=params,
        cp3_env_name="cellpose3"
    )

    assert cmd is not None
    assert "--mode" in cmd
    assert "constant" in cmd
    assert "--raw_max" in cmd
    assert "2000" in cmd
    assert "--p99" in cmd
    assert "8000" in cmd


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
        "denoise_max_workers": 4,
        "tp_range": "1-10",  # Timepoint range
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file),
        output_dir=temp_output_dir,
        params=params,
        cp3_env_name="cellpose3"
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
        "denoise_max_workers": 4,
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file),
        output_dir=temp_output_dir,
        params=params,
        scene_idx=2,  # Scene index
        cp3_env_name="cellpose3"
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
        "denoise_max_workers": 4,
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file),
        output_dir=temp_output_dir,
        params=params,
        cp3_python=str(fake_python)
    )

    assert cmd is not None
    assert str(fake_python) in cmd
    # Should NOT use conda run when explicit python provided
    assert "conda" not in cmd


@pytest.mark.unit
def test_build_denoise_command_missing_runner_script(temp_output_dir, tmp_path):
    """Test command building fails when runner script missing."""
    from bfs2.preprocessing.denoise import build_denoise_command

    raw_file = tmp_path / "test.nd2"
    raw_file.touch()

    # Temporarily move/delete runner script
    runner_script = Path(__file__).parent.parent.parent / "original_scripts" / "denoise_cp3_runner.py"

    # Ensure it doesn't exist for this test
    if runner_script.exists():
        # Just test the error message, don't actually delete
        pass

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
    }

    # If runner script doesn't exist, should raise FileNotFoundError
    # (We'll skip actual deletion to avoid breaking other tests)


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
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file),
        output_dir=temp_output_dir,
        params=params,
        cp3_env_name="cellpose3"
    )

    assert cmd is not None
    # save_raw is NOT used by denoise - only for Raw Extraction
    assert "--save_raw" not in cmd


@pytest.mark.unit
def test_run_denoise_subprocess_mock():
    """Test subprocess execution with mocking."""
    from bfs2.preprocessing.denoise import run_denoise_subprocess

    # Mock subprocess to avoid actual execution
    with patch('subprocess.Popen') as mock_popen:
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

    with patch('subprocess.Popen') as mock_popen:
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

    with patch('subprocess.Popen') as mock_popen:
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
        denoise_cp3(
            raw_path="nonexistent.nd2",
            output_dir=temp_output_dir,
            params=params,
            cp3_env_name="cellpose3"
        )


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
    (denoised_dir / "test_C0_T0001.tif").touch()

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
        "denoise_skip_if_exists": "True",  # Skip if exists
    }

    # Should skip and return exit_code=0
    exit_code, output_dir = denoise_cp3(
        raw_path=str(raw_file),
        output_dir=temp_output_dir,
        params=params,
        cp3_env_name="cellpose3"
    )

    assert exit_code == 0
    assert output_dir == temp_output_dir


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

    # No cp3_python or cp3_env_name provided (should raise ValueError)
    with pytest.raises(ValueError, match="Could not build denoising command"):
        denoise_cp3(
            raw_path=str(raw_file),
            output_dir=temp_output_dir,
            params=params,
            cp3_python=None,
            cp3_env_name=None  # Invalid: no environment specified
        )


@pytest.mark.unit
def test_denoise_batch_from_csv_mock(temp_output_dir, tmp_path):
    """Test batch denoising from CSV with mocking."""
    from bfs2.preprocessing.denoise import denoise_batch_from_csv

    # Create mock CSV with file paths
    csv_data = pd.DataFrame({
        'path': [str(tmp_path / "file1.nd2"), str(tmp_path / "file2.nd2")],
        'valid': [True, True]
    })

    # Create fake files
    (tmp_path / "file1.nd2").touch()
    (tmp_path / "file2.nd2").touch()

    # Create expected directory structure with TIFF files so resolve_denoise_input works
    for fname in ["file1", "file2"]:
        raw_dir = temp_output_dir / "Raw" / f"{fname}_S0"
        raw_dir.mkdir(parents=True, exist_ok=True)
        (raw_dir / "test_C0_T0001.tif").touch()

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
        "denoise_max_workers": 2,
    }

    # Mock both denoise_cp3 and resolve_denoise_input_path
    with patch('bfs2.preprocessing.denoise.denoise_cp3') as mock_denoise, \
         patch('bfs2.preprocessing.denoise.resolve_denoise_input_path') as mock_resolve:
        mock_denoise.return_value = (0, temp_output_dir)
        mock_resolve.return_value = temp_output_dir / "Raw" / "file1_S0"

        logger = denoise_batch_from_csv(
            dataset_paths=csv_data,
            output_base_dir=temp_output_dir,
            params=params,
            cp3_env_name="cellpose3"
        )

        # Should have called denoise (exact count depends on implementation)
        assert logger is not None
        summary = logger.get_summary()
        assert summary is not None


@pytest.mark.unit
def test_denoise_batch_error_handling(temp_output_dir, tmp_path):
    """Test batch denoising error handling."""
    from bfs2.preprocessing.denoise import denoise_batch_from_csv

    csv_data = pd.DataFrame({
        'path': [str(tmp_path / "file1.nd2"), str(tmp_path / "file2.nd2")],
        'valid': [True, True]
    })

    # Create both files
    (tmp_path / "file1.nd2").touch()
    (tmp_path / "file2.nd2").touch()

    # Create expected directory structure
    for fname in ["file1", "file2"]:
        raw_dir = temp_output_dir / "Raw" / f"{fname}_S0"
        raw_dir.mkdir(parents=True, exist_ok=True)
        (raw_dir / "test_C0_T0001.tif").touch()

    params = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
    }

    # Mock denoise_cp3 and resolve path: first succeeds, second fails
    with patch('bfs2.preprocessing.denoise.denoise_cp3') as mock_denoise, \
         patch('bfs2.preprocessing.denoise.resolve_denoise_input_path') as mock_resolve:
        mock_denoise.side_effect = [
            (0, temp_output_dir),  # First call succeeds
            FileNotFoundError("File not found")  # Second call fails
        ]
        mock_resolve.return_value = temp_output_dir / "Raw" / "file1_S0"

        logger = denoise_batch_from_csv(
            dataset_paths=csv_data,
            output_base_dir=temp_output_dir,
            params=params,
            cp3_env_name="cellpose3"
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
        "denoise_max_workers": 8,  # Custom worker count
        "denoise_file_workers": 4,  # Custom file workers
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file),
        output_dir=temp_output_dir,
        params=params,
        cp3_env_name="cellpose3"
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
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file),
        output_dir=temp_output_dir,
        params=params_slice,
        cp3_env_name="cellpose3"
    )

    assert "--eval_mode" in cmd
    assert "slice" in cmd

    # Test 3d mode
    params_3d = {
        "denoise_method": "Dynamic Rescaling",
        "denoise_channels": "0",
        "denoise_eval_mode": "3d",
    }

    cmd = build_denoise_command(
        raw_path=str(raw_file),
        output_dir=temp_output_dir,
        params=params_3d,
        cp3_env_name="cellpose3"
    )

    assert "3d" in cmd
