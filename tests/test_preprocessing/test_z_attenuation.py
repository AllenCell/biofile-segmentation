"""Tests for bfs2/preprocessing/z_attenuation.py module.

Tests the z-attenuation and photobleaching correction wrapper including:
- Parameter routing to internal z-normalization function
- QC diagnostics directory creation
- Batch processing
"""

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
def test_run_z_attenuation_correction_creates_qc_dir(temp_output_dir, tmp_path):
    """Test that QC_Diagnostics directory is created."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    output_dir = temp_output_dir / "output"

    # Mock the internal z-normalization function
    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None

        result = run_z_attenuation_correction(input_dir=str(input_dir), output_dir=str(output_dir), use_gpu=False)

        # QC_Diagnostics should be created
        qc_dir = output_dir / "QC_Diagnostics"
        assert qc_dir.exists()
        assert Path(result).samefile(output_dir)


@pytest.mark.unit
def test_run_z_attenuation_correction_parameter_routing(temp_output_dir):
    """Test that parameters are correctly routed to z-norm function."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None

        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            pattern="*_T*.tif",
            use_gpu=True,
            z_model="exp",
            time_model="auto",
            max_gain=10.0,
            workers=4,
        )

        # Check that _run_z_normalization was called with correct parameters
        mock_run.assert_called_once()
        call_args = mock_run.call_args[1]

        assert call_args["input_dir"] == str(input_dir.resolve())
        assert call_args["output_dir"] == str(output_dir.resolve())
        assert call_args["pattern"] == "*_T*.tif"
        assert call_args["use_gpu"] is True
        assert call_args["z_model"] == "exp"
        assert call_args["time_model"] == "auto"
        assert call_args["max_gain"] == 10.0
        assert call_args["workers"] == 4


@pytest.mark.unit
def test_run_z_attenuation_correction_diagnostic_paths(temp_output_dir):
    """Test that diagnostic output paths are correctly set."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None

        run_z_attenuation_correction(
            input_dir=str(input_dir), output_dir=str(output_dir), save_plots=True, save_fits=True, save_z_fits=True
        )

        call_args = mock_run.call_args[1]
        qc_dir = output_dir.resolve() / "QC_Diagnostics"

        # Check diagnostic paths
        assert call_args["plots_pdf_name"] == str(qc_dir / "Normalization_QC.pdf")
        assert call_args["time_params_csv"] == str(qc_dir / "time_model_params.csv")
        assert call_args["time_series_csv"] == str(qc_dir / "time_model_series.csv")
        assert call_args["z_fits_csv"] == str(qc_dir / "z_fit_params.csv")
        assert call_args["csv_name"] == str(qc_dir / "z_time_gains.csv")


@pytest.mark.unit
def test_run_z_attenuation_correction_default_parameters(temp_output_dir):
    """Test default parameter values."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None

        # Call with minimal parameters
        run_z_attenuation_correction(input_dir=str(input_dir), output_dir=str(output_dir))

        call_args = mock_run.call_args[1]

        # Check defaults
        assert call_args["pattern"] == "*_T*.tif"
        assert call_args["use_gpu"] is True
        assert call_args["apply_gain"] is True
        assert call_args["z_model"] == "exp"
        assert call_args["time_model"] == "auto"
        assert call_args["max_gain"] == 10.0
        assert call_args["boost_only_z"] is True
        # Default switched from True to "auto" so the time correction direction
        # is detected from the stats trend rather than silently clipped at 1.0.
        assert call_args["boost_only_t"] == "auto"
        assert call_args["target_percentile"] == 60.0
        assert call_args["workers"] == 2


@pytest.mark.unit
def test_run_z_attenuation_correction_z_model_options(temp_output_dir):
    """Test different z_model options."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None

        # Test exp model
        run_z_attenuation_correction(input_dir=str(input_dir), output_dir=str(output_dir), z_model="exp")
        assert mock_run.call_args[1]["z_model"] == "exp"

        # Test ma model
        run_z_attenuation_correction(input_dir=str(input_dir), output_dir=str(output_dir), z_model="ma")
        assert mock_run.call_args[1]["z_model"] == "ma"

        # Test none
        run_z_attenuation_correction(input_dir=str(input_dir), output_dir=str(output_dir), z_model="none")
        assert mock_run.call_args[1]["z_model"] == "none"


@pytest.mark.unit
def test_run_z_attenuation_correction_time_model_options(temp_output_dir):
    """Test different time_model options."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None

        # Test auto
        run_z_attenuation_correction(input_dir=str(input_dir), output_dir=str(output_dir), time_model="auto")
        assert mock_run.call_args[1]["time_model"] == "auto"

        # Test exp
        run_z_attenuation_correction(input_dir=str(input_dir), output_dir=str(output_dir), time_model="exp")
        assert mock_run.call_args[1]["time_model"] == "exp"

        # Test ma
        run_z_attenuation_correction(input_dir=str(input_dir), output_dir=str(output_dir), time_model="ma")
        assert mock_run.call_args[1]["time_model"] == "ma"

        # Test none
        run_z_attenuation_correction(input_dir=str(input_dir), output_dir=str(output_dir), time_model="none")
        assert mock_run.call_args[1]["time_model"] == "none"


@pytest.mark.unit
def test_run_z_attenuation_correction_gpu_usage(temp_output_dir):
    """Test GPU enable/disable."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None

        # GPU enabled
        run_z_attenuation_correction(input_dir=str(input_dir), output_dir=str(output_dir), use_gpu=True)
        assert mock_run.call_args[1]["use_gpu"] is True

        # GPU disabled
        run_z_attenuation_correction(input_dir=str(input_dir), output_dir=str(output_dir), use_gpu=False)
        assert mock_run.call_args[1]["use_gpu"] is False


@pytest.mark.unit
def test_run_z_attenuation_correction_kwargs_passthrough(temp_output_dir):
    """Test that additional kwargs are passed through."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None

        # Pass custom kwargs
        run_z_attenuation_correction(
            input_dir=str(input_dir), output_dir=str(output_dir), custom_param1="value1", custom_param2=42
        )

        call_args = mock_run.call_args[1]
        assert call_args["custom_param1"] == "value1"
        assert call_args["custom_param2"] == 42


@pytest.mark.unit
def test_run_z_attenuation_correction_error_handling(temp_output_dir):
    """Test error handling when z-norm function fails."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.side_effect = RuntimeError("Z-norm failed")

        # Should raise RuntimeError
        with pytest.raises(RuntimeError, match="Z-attenuation correction failed"):
            run_z_attenuation_correction(input_dir=str(input_dir), output_dir=str(output_dir))


@pytest.mark.unit
def test_run_z_attenuation_correction_exception_propagation(temp_output_dir):
    """Test handling when internal function raises exception."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.side_effect = ValueError("Invalid parameter")

        # Should raise RuntimeError wrapping the original exception
        with pytest.raises(RuntimeError, match="Z-attenuation correction failed"):
            run_z_attenuation_correction(input_dir=str(input_dir), output_dir=str(output_dir))


@pytest.mark.unit
def test_run_z_attenuation_correction_advanced_params(temp_output_dir):
    """Test advanced parameter configuration."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None

        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            z_fit_auto="max_stat",
            z_boost_min_auto="max_hi",
            time_window=5,
            time_edge_trim=2,
            time_auto_exp_margin=0.95,
            z_chunk=64,
            prepass_fast=False,
            xy_stride=8,
        )

        call_args = mock_run.call_args[1]
        assert call_args["z_fit_auto"] == "max_stat"
        assert call_args["z_boost_min_auto"] == "max_hi"
        assert call_args["time_window"] == 5
        assert call_args["time_edge_trim"] == 2
        assert call_args["time_auto_exp_margin"] == 0.95
        assert call_args["z_chunk"] == 64
        assert call_args["prepass_fast"] is False
        assert call_args["xy_stride"] == 8


@pytest.mark.unit
def test_run_z_attenuation_correction_boost_only_flags(temp_output_dir):
    """Test boost_only flags for Z and time."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None

        # Test with boost_only disabled
        run_z_attenuation_correction(
            input_dir=str(input_dir), output_dir=str(output_dir), boost_only_z=False, boost_only_t=False
        )

        call_args = mock_run.call_args[1]
        assert call_args["boost_only_z"] is False
        assert call_args["boost_only_t"] is False


@pytest.mark.unit
def test_z_atten_batch_from_csv_mock(temp_output_dir):
    """Test batch z-attenuation from CSV with mocking."""
    from bfs2.preprocessing.z_attenuation import z_atten_batch_from_csv

    # Create mock CSV data - filenames without extension become subdirectory names
    csv_data = pd.DataFrame(
        {"path": [str(temp_output_dir / "file1.nd2"), str(temp_output_dir / "file2.nd2")], "valid": [True, True]}
    )

    params = {
        "zatt_use_gpu": False,
        "zatt_z_model": "exp",
        "zatt_time_model": "auto",
        "cpu_workers": 2,
        "blackref_enabled": False,  # Use Raw folder as input
    }

    # Create output_base_dir as sibling to Raw
    project_dir = temp_output_dir / "project"
    output_base_dir = project_dir / "AttenuationCorrected"
    raw_dir = project_dir / "Raw"

    # Create the expected input directories (Raw/file1, Raw/file2)
    # The batch function looks for input in: input_base / sanitize_dirname(filepath)
    (raw_dir / "file1").mkdir(parents=True, exist_ok=True)
    (raw_dir / "file2").mkdir(parents=True, exist_ok=True)

    # Mock the run function
    with patch("bfs2.preprocessing.z_attenuation.run_z_attenuation_correction") as mock_run:
        mock_run.return_value = str(output_base_dir)

        logger = z_atten_batch_from_csv(dataset_paths=csv_data, output_base_dir=output_base_dir, params=params)

        # Should have processed 2 files
        assert mock_run.call_count == 2

        # Check logger summary includes count
        summary = logger.get_summary()
        assert "2" in summary or "success" in summary.lower()


@pytest.mark.unit
def test_z_atten_batch_error_handling(temp_output_dir):
    """Test batch z-attenuation error handling."""
    from bfs2.preprocessing.z_attenuation import z_atten_batch_from_csv

    csv_data = pd.DataFrame(
        {"path": [str(temp_output_dir / "file1.nd2"), str(temp_output_dir / "file2.nd2")], "valid": [True, True]}
    )

    params = {
        "zatt_use_gpu": False,
        "blackref_enabled": False,  # Use Raw folder as input
    }

    # Create project structure
    project_dir = temp_output_dir / "project"
    output_base_dir = project_dir / "AttenuationCorrected"
    raw_dir = project_dir / "Raw"

    # Create the expected input directories
    (raw_dir / "file1").mkdir(parents=True, exist_ok=True)
    (raw_dir / "file2").mkdir(parents=True, exist_ok=True)

    # Mock: first succeeds, second fails
    with patch("bfs2.preprocessing.z_attenuation.run_z_attenuation_correction") as mock_run:
        mock_run.side_effect = [
            str(output_base_dir),  # Success
            RuntimeError("Processing failed"),  # Failure
        ]

        logger = z_atten_batch_from_csv(dataset_paths=csv_data, output_base_dir=output_base_dir, params=params)

        # Should have attempted 2 files
        assert mock_run.call_count == 2

        # Logger should have both success and failure
        summary = logger.get_summary()
        assert "success" in summary.lower() or "failed" in summary.lower()


@pytest.mark.unit
def test_z_atten_batch_input_dir_detection(temp_output_dir):
    """Test batch processing input directory detection based on BR enabled."""
    from bfs2.preprocessing.z_attenuation import z_atten_batch_from_csv

    csv_data = pd.DataFrame({"path": [str(temp_output_dir / "file1.nd2")], "valid": [True]})

    output_base_dir = temp_output_dir / "output"

    # Mock run function
    with patch("bfs2.preprocessing.z_attenuation.run_z_attenuation_correction") as mock_run:
        mock_run.return_value = str(output_base_dir)

        # Test with BR enabled
        params_br = {"blackref_enabled": True}
        z_atten_batch_from_csv(dataset_paths=csv_data, output_base_dir=output_base_dir, params=params_br)

        # Should use BlackRefSubtracted as input
        # (input_base would be constructed in the function)

        # Test with BR disabled
        params_no_br = {"blackref_enabled": False}
        z_atten_batch_from_csv(dataset_paths=csv_data, output_base_dir=output_base_dir, params=params_no_br)

        # Should use Raw as input


@pytest.mark.unit
def test_z_atten_batch_missing_input_dir(temp_output_dir):
    """Test batch processing when input directory missing."""
    from bfs2.preprocessing.z_attenuation import z_atten_batch_from_csv

    csv_data = pd.DataFrame({"path": [str(temp_output_dir / "file1.nd2")], "valid": [True]})

    params = {"blackref_enabled": False}
    output_base_dir = temp_output_dir / "output"

    # Don't create the input directory - should fail
    logger = z_atten_batch_from_csv(dataset_paths=csv_data, output_base_dir=output_base_dir, params=params)

    # Should have failed
    summary = logger.get_summary()
    assert "failed" in summary.lower() or "error" in summary.lower()


@pytest.mark.unit
def test_z_atten_batch_fallback_forwards_lattice_params(temp_output_dir):
    """The non-scene fallback path must forward dataset_modality + lattice params.

    Regression: the direct (no scene subfolders) call site dropped
    dataset_modality, the nuclei_* range controls, time_fit_auto and
    lattice_n_t_bins, so lattice data on a flat folder layout was silently
    processed as epifluorescence (and boost_only_t was forced True, not auto).
    """
    from bfs2.preprocessing.z_attenuation import z_atten_batch_from_csv

    fp = temp_output_dir / "file1.nd2"
    csv_data = pd.DataFrame({"path": [str(fp)], "valid": [True]})
    output_base_dir = temp_output_dir / "AttenuationCorrected"
    # Build the direct (no-scene) input layout so the fallback branch is taken.
    # The batch helper sanitizes the dir name by stripping all extensions.
    input_dir = output_base_dir.parent / "Raw" / "file1"
    input_dir.mkdir(parents=True, exist_ok=True)

    params = {
        "blackref_enabled": False,
        "dataset_modality": "lattice_lightsheet",
        "zatt_lattice_n_t_bins": 32,
        "zatt_nuclei_hi_frac": 0.4,
        "zatt_time_fit_auto": "median",
        # String "False" must parse to a real bool (CSV params are strings).
        "zatt_nuclei_zrange_auto": "False",
    }
    with patch("bfs2.preprocessing.z_attenuation.run_z_attenuation_correction") as mock_run:
        mock_run.return_value = str(output_base_dir)
        z_atten_batch_from_csv(dataset_paths=csv_data, output_base_dir=output_base_dir, params=params)

    assert mock_run.called
    kwargs = mock_run.call_args.kwargs
    assert kwargs["dataset_modality"] == "lattice_lightsheet"
    assert kwargs["lattice_n_t_bins"] == 32
    assert kwargs["nuclei_hi_frac"] == 0.4
    assert kwargs["boost_only_t"] == "auto"
    assert kwargs["time_fit_auto"] == "median"
    assert kwargs["nuclei_zrange_auto"] is False


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "default", "expected"),
    [
        ("False", True, False),
        ("false", True, False),
        ("0", True, False),
        ("no", True, False),
        ("True", False, True),
        ("1", False, True),
        ("yes", False, True),
        (True, False, True),
        (False, True, False),
        (None, True, True),
        (None, False, False),
        ("", True, True),  # blank falls back to default
        ("maybe", False, False),  # unrecognized falls back to default
    ],
)
def test_parse_bool_param_string_and_default(value, default, expected):
    """_parse_bool_param converts CSV/string cells to bool without bool('False')==True."""
    from bfs2.preprocessing.z_attenuation import _parse_bool_param

    assert _parse_bool_param(value, default) is expected


@pytest.mark.unit
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
def test_fixed_noise_floor_normal_empty_and_all_nan():
    """_fixed_noise_floor returns the clipped median, or 1.0 for empty/all-NaN."""
    from bfs2.preprocessing.z_attenuation import _fixed_noise_floor

    assert _fixed_noise_floor(np.array([2.0, 4.0, 6.0], dtype=np.float32)) == 4.0
    # Values below the clip floor are lifted to 1e-6, never zero/negative.
    assert _fixed_noise_floor(np.array([0.0, -5.0, 0.0], dtype=np.float32)) == pytest.approx(1e-6)
    # Degenerate inputs fall back to 1.0 rather than NaN.
    assert _fixed_noise_floor(np.array([], dtype=np.float32)) == 1.0
    assert _fixed_noise_floor(np.array([np.nan, np.nan], dtype=np.float32)) == 1.0


@pytest.mark.unit
def test_run_z_attenuation_correction_diagnostic_flags(temp_output_dir):
    """Test diagnostic save flags."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None

        # Disable diagnostics
        run_z_attenuation_correction(
            input_dir=str(input_dir), output_dir=str(output_dir), save_plots=False, save_fits=False, save_z_fits=False
        )

        call_args = mock_run.call_args[1]
        assert call_args["save_plots"] is False
        assert call_args["save_fits"] is False
        assert call_args["save_z_fits"] is False


@pytest.mark.unit
def test_run_z_attenuation_correction_skip_if_exists_flag(temp_output_dir):
    """Test skip_if_exists flag (inverted as overwrite internally)."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None

        # Test skip_if_exists=False (overwrite=True)
        run_z_attenuation_correction(input_dir=str(input_dir), output_dir=str(output_dir), skip_if_exists=False)
        assert mock_run.call_args[1]["overwrite"] is True
        assert mock_run.call_args[1]["skip_if_exists"] is False

        # Test skip_if_exists=True (overwrite=False)
        run_z_attenuation_correction(input_dir=str(input_dir), output_dir=str(output_dir), skip_if_exists=True)
        assert mock_run.call_args[1]["overwrite"] is False
        assert mock_run.call_args[1]["skip_if_exists"] is True


# --------------------------------------------------------------------------- #
# Regression: relative paths are rejected (prior silent resolve hid path bugs)
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_run_z_attenuation_correction_relative_paths_raises_value_error(temp_output_dir, monkeypatch):
    """Regression: the wrapper used to silently Path.resolve() relative inputs
    against CWD, which masked the bug where upstream callers (UI/orchestrator)
    forgot to anchor on project_root. Now the contract is absolute-only.
    """
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    monkeypatch.chdir(temp_output_dir)
    (temp_output_dir / "rel_in").mkdir()
    with pytest.raises(ValueError, match="received relative paths"):
        run_z_attenuation_correction(input_dir="rel_in", output_dir="rel_out", use_gpu=False)


@pytest.mark.unit
def test_run_z_attenuation_correction_absolute_paths_propagates_qc_without_duplication(temp_output_dir):
    """When callers follow the contract (absolute paths), downstream joins don't
    duplicate the prefix (<out>/<out>/QC_Diagnostics/...).
    """
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    (temp_output_dir / "abs_in").mkdir()
    abs_in = (temp_output_dir / "abs_in").resolve()
    abs_out = (temp_output_dir / "abs_out").resolve()

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None
        run_z_attenuation_correction(input_dir=str(abs_in), output_dir=str(abs_out), use_gpu=False)

        call_args = mock_run.call_args[1]
        expected_qc = abs_out / "QC_Diagnostics"
        assert call_args["output_dir"] == str(abs_out)
        for key in ("plots_pdf_name", "time_params_csv", "time_series_csv", "z_fits_csv", "csv_name"):
            val = call_args[key]
            assert val.startswith(str(expected_qc)), f"{key} = {val}"
            assert val.count(str(expected_qc)) == 1, f"{key} duplicated: {val}"


@pytest.mark.unit
def test_run_z_attenuation_correction_skip_fires_when_outputs_exist(temp_output_dir):
    """Skip-if-exists returns early without calling _run_z_normalization when all
    output files already exist."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = (temp_output_dir / "input").resolve()
    output_dir = (temp_output_dir / "output").resolve()
    input_dir.mkdir(parents=True)
    output_dir.mkdir(parents=True)

    # Create input files
    _finished_tiff(input_dir / "sample_C0_T0001.tif")
    _finished_tiff(input_dir / "sample_C0_T0002.tif")

    # Create matching output files (same names, no suffix override)
    _finished_tiff(output_dir / "sample_C0_T0001.tif")
    _finished_tiff(output_dir / "sample_C0_T0002.tif")

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        result = run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            skip_if_exists=True,
            save_plots=False,  # no plots required — skip can fire immediately
        )

    # Should skip without calling the normalization function
    mock_run.assert_not_called()
    assert result == str(output_dir)


@pytest.mark.unit
def test_run_z_attenuation_correction_skip_not_fired_when_outputs_missing(temp_output_dir):
    """Skip-if-exists does NOT return early when output files are missing."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = (temp_output_dir / "input").resolve()
    output_dir = (temp_output_dir / "output").resolve()
    input_dir.mkdir(parents=True)
    # output_dir intentionally not created — no outputs exist

    _finished_tiff(input_dir / "sample_C0_T0001.tif")

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            skip_if_exists=True,
            save_plots=False,
        )

    mock_run.assert_called_once()


# --------------------------------------------------------------------------- #
# Bug B: multi-GPU scheduler wiring
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_new_gpu_scheduler_parameters_exposed():
    """Wrapper exposes gpu_devices / slots_per_gpu / vram_per_slot_gb and
    forwards them to the internal ``_run_z_normalization`` impl."""
    import inspect

    from bfs2.preprocessing.z_attenuation import _run_z_normalization, run_z_attenuation_correction

    for fn in (run_z_attenuation_correction, _run_z_normalization):
        params = inspect.signature(fn).parameters
        for p in ("gpu_devices", "slots_per_gpu", "vram_per_slot_gb"):
            assert p in params, f"{fn.__name__} missing {p}"


@pytest.mark.unit
def test_run_z_attenuation_forwards_gpu_scheduler_args(temp_output_dir):
    """Explicit gpu_devices / slots_per_gpu values must land in the impl call."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch("bfs2.preprocessing.z_attenuation._run_z_normalization") as mock_run:
        mock_run.return_value = None
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            gpu_devices=[0, 1],
            slots_per_gpu=2,
            vram_per_slot_gb=4.5,
        )
        call_args = mock_run.call_args[1]
        assert call_args["gpu_devices"] == [0, 1]
        assert call_args["slots_per_gpu"] == 2
        assert call_args["vram_per_slot_gb"] == 4.5


@pytest.mark.unit
def test_no_per_worker_free_all_blocks_calls():
    """Bug B guardrail: the racy per-worker ``free_all_blocks()`` sites must
    stay deleted so concurrent slots-per-device don't trample each other.

    There must be exactly ONE ``cp.get_default_memory_pool().free_all_blocks()``
    site left — the single post-loop cleanup under ``bind_gpu_device(dev)``.
    """
    from pathlib import Path

    src = Path(__file__).resolve().parents[2] / "bfs2" / "preprocessing" / "z_attenuation.py"
    text = src.read_text()
    assert text.count("cp.get_default_memory_pool().free_all_blocks()") == 1, (
        "Per-worker pool frees reintroduced — this is the exact race that produced "
        "cudaErrorIllegalAddress; keep only the single post-loop cleanup."
    )
    assert text.count("cp.get_default_pinned_memory_pool().free_all_blocks()") == 1


# --------------------------------------------------------------------------- #
# Direct tests for the extracted dispatch + cleanup helpers
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_dispatch_apply_loop_serial_path():
    """workers <= 1 → serial loop; consume called once per file in order."""
    from bfs2.preprocessing.z_attenuation import _dispatch_apply_loop

    files = ["a", "b", "c"]
    seen = []

    def process(p):
        return ([{"f": p}], (p, 0, None, False, 1.0))

    def consume(r, it):
        seen.append((r[0]["f"], it[0]))

    devices = _dispatch_apply_loop(
        files=files,
        process_file=process,
        consume=consume,
        workers=1,
        use_gpu=True,
        gpu_devices="auto",
        slots_per_gpu=None,
        vram_per_slot_gb=3.0,
    )
    assert devices == []
    assert [s[0] for s in seen] == files


@pytest.mark.unit
def test_dispatch_apply_loop_cpu_fallback_uses_threadpool():
    """When use_gpu=False the helper takes the CPU ThreadPoolExecutor branch
    and never builds a GPUDeviceScheduler."""
    from bfs2.preprocessing import z_attenuation as zatt

    files = ["a", "b", "c", "d"]
    consumed = []

    def process(p):
        return ([{"f": p}], (p, 0, None, False, 1.0))

    def consume(r, it):
        consumed.append(r[0]["f"])

    with patch.object(zatt, "GPUDeviceScheduler") as mock_sched:
        devices = zatt._dispatch_apply_loop(
            files=files,
            process_file=process,
            consume=consume,
            workers=2,
            use_gpu=False,
            gpu_devices="auto",
            slots_per_gpu=None,
            vram_per_slot_gb=3.0,
        )

    assert devices == []
    mock_sched.assert_not_called()
    assert sorted(consumed) == sorted(files)


@pytest.mark.unit
def test_dispatch_apply_loop_multi_gpu_round_robin():
    """With use_gpu=True and N detected GPUs, files dispatch through
    GPUDeviceScheduler.acquire_any() and every device sees work."""
    from contextlib import contextmanager

    from bfs2.preprocessing import z_attenuation as zatt

    files = ["a", "b", "c", "d"]
    seen_devices: list[int] = []
    consumed = []

    def process(p):
        return ([{"f": p}], (p, 0, None, False, 1.0))

    def consume(r, it):
        consumed.append(r[0]["f"])

    fake_scheduler = MagicMock()
    fake_scheduler.total_slots = 4

    @contextmanager
    def _acquire_any():
        # Round-robin device id derived from how many calls have been made.
        seen_devices.append(len(seen_devices) % 2)
        yield seen_devices[-1]

    fake_scheduler.acquire_any.side_effect = _acquire_any

    with (
        patch.object(zatt, "_HAVE_CUPY", True),
        patch.object(zatt, "resolve_gpu_devices", return_value=[0, 1]),
        patch.object(zatt, "autotune_gpu_slots_per_device", return_value=2),
        patch.object(zatt, "GPUDeviceScheduler", return_value=fake_scheduler),
    ):
        devices = zatt._dispatch_apply_loop(
            files=files,
            process_file=process,
            consume=consume,
            workers=2,
            use_gpu=True,
            gpu_devices="auto",
            slots_per_gpu=None,
            vram_per_slot_gb=3.0,
        )

    assert devices == [0, 1]
    assert set(seen_devices) == {0, 1}, "both GPUs must receive at least one file"
    assert sorted(consumed) == sorted(files)
    # ThreadPoolExecutor should be sized to the scheduler's total slots
    assert fake_scheduler.acquire_any.call_count == len(files)


@pytest.mark.unit
def test_dispatch_apply_loop_explicit_slots_per_gpu_skips_autotune():
    """When slots_per_gpu is provided, autotune_gpu_slots_per_device is not called."""
    from contextlib import contextmanager

    from bfs2.preprocessing import z_attenuation as zatt

    fake_scheduler = MagicMock()
    fake_scheduler.total_slots = 6

    @contextmanager
    def _acq():
        yield 0

    fake_scheduler.acquire_any.side_effect = _acq

    def process(p):
        return ([], (p, 0, None, False, 1.0))

    def consume(r, it):
        pass

    with (
        patch.object(zatt, "_HAVE_CUPY", True),
        patch.object(zatt, "resolve_gpu_devices", return_value=[0, 1, 2]),
        patch.object(zatt, "autotune_gpu_slots_per_device") as auto,
        patch.object(zatt, "GPUDeviceScheduler", return_value=fake_scheduler) as sched_ctor,
    ):
        zatt._dispatch_apply_loop(
            files=["x"],
            process_file=process,
            consume=consume,
            workers=2,
            use_gpu=True,
            gpu_devices=[0, 1, 2],
            slots_per_gpu=2,
            vram_per_slot_gb=3.0,
        )

    auto.assert_not_called()
    sched_ctor.assert_called_once()
    assert sched_ctor.call_args.kwargs["slots_per_device"] == 2


@pytest.mark.unit
def test_release_gpu_pools_no_devices_is_noop():
    """Empty device list (CPU/serial mode) must skip cleanup entirely."""
    from bfs2.preprocessing import z_attenuation as zatt

    with patch.object(zatt, "bind_gpu_device") as mock_bind:
        zatt._release_gpu_pools([])
    mock_bind.assert_not_called()


@pytest.mark.unit
def test_release_gpu_pools_runs_once_per_device():
    """Cleanup binds each device exactly once and frees both pools under that
    bind context."""
    from contextlib import contextmanager

    from bfs2.preprocessing import z_attenuation as zatt

    bound_devices: list[int] = []

    @contextmanager
    def fake_bind(dev):
        bound_devices.append(dev)
        yield dev

    fake_cp = MagicMock()
    with (
        patch.object(zatt, "_HAVE_CUPY", True),
        patch.object(zatt, "bind_gpu_device", side_effect=fake_bind),
        patch.object(zatt, "cp", fake_cp),
    ):
        zatt._release_gpu_pools([0, 1])

    assert bound_devices == [0, 1]
    assert fake_cp.get_default_memory_pool.return_value.free_all_blocks.call_count == 2
    assert fake_cp.get_default_pinned_memory_pool.return_value.free_all_blocks.call_count == 2


@pytest.mark.unit
def test_release_gpu_pools_swallows_cupy_errors():
    """A CuPy error during cleanup must not propagate (best-effort drain)."""
    from contextlib import contextmanager

    from bfs2.preprocessing import z_attenuation as zatt

    @contextmanager
    def fake_bind(dev):
        yield dev

    fake_cp = MagicMock()
    fake_cp.get_default_memory_pool.return_value.free_all_blocks.side_effect = RuntimeError("boom")

    with (
        patch.object(zatt, "_HAVE_CUPY", True),
        patch.object(zatt, "bind_gpu_device", side_effect=fake_bind),
        patch.object(zatt, "cp", fake_cp),
    ):
        zatt._release_gpu_pools([0])  # must not raise


# ---------------------------------------------------------------------------
# z_fit_end auto-detection + SNR taper (stop boosting out-of-focus upper slices)
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_compute_z_fit_end_occupancy_tracks_object_extent():
    """z_fit_end lands at the object boundary; dim (low-signal) but populated
    slices are kept, unlike an SNR/percentile level which trips early."""
    from bfs2.preprocessing.z_attenuation import compute_z_fit_end

    Z = 100
    occ = np.zeros(Z, np.float32)
    occ[:80] = 0.02  # objects present (even if dim) through z=79
    occ[70:80] = 0.001  # dim, sparsely populated but still above the floor
    occ[80:] = 0.0  # truly empty above
    stat = occ * 1000.0
    snr = np.ones(Z, np.float32)  # deliberately flat: occupancy must decide, not SNR
    end = compute_z_fit_end(
        stat, snr, z_fit_start=0, z_peak=0, method="occupancy", occupancy=occ, occ_floor=0.0005, debounce=3
    )
    assert 78 <= end <= 82  # cut at the object boundary, keeping the dim populated slices


@pytest.mark.unit
def test_compute_z_fit_end_snr_stops_at_noise_tail():
    """The 'snr' method still stops at the start of the noise tail."""
    from bfs2.preprocessing.z_attenuation import compute_z_fit_end

    Z = 100
    z = np.arange(Z)
    # gentle decay that stays well above the floor until z=70, then a noise tail
    stat = (200.0 * np.exp(-0.01 * z)).astype(np.float32)
    stat[70:] = 3.0  # noise floor plateau
    snr = stat / 5.0  # SNR proportional to signal here (>=20 before the tail, 0.6 after)
    end = compute_z_fit_end(stat, snr, z_fit_start=0, z_peak=0, method="snr", snr_end=2.0, debounce=3)
    assert 68 <= end <= 74  # stopped at the tail onset, not extrapolating to the end


@pytest.mark.unit
def test_compute_z_fit_end_none_returns_last_index():
    """method='none' disables the cutoff (fit spans the whole stack)."""
    from bfs2.preprocessing.z_attenuation import compute_z_fit_end

    stat = np.linspace(100, 10, 50).astype(np.float32)
    snr = stat / 5.0
    assert compute_z_fit_end(stat, snr, 0, 0, method="none") == 49


@pytest.mark.unit
def test_compute_z_fit_end_all_signal_returns_last_index():
    """When SNR never falls below the floor, nothing is cut (z_fit_end = Z-1)."""
    from bfs2.preprocessing.z_attenuation import compute_z_fit_end

    stat = np.full(40, 100.0, np.float32)
    snr = np.full(40, 10.0, np.float32)
    assert compute_z_fit_end(stat, snr, 0, 0, method="snr", snr_end=2.0) == 39


@pytest.mark.unit
def test_apply_boundary_taper_keeps_object_range_eases_boundary():
    """Full gain through the object range; only the last `width` slices below
    z_fit_end ease to 1, and everything above z_fit_end is 1."""
    from bfs2.preprocessing.z_attenuation import apply_boundary_taper

    gain = np.full(20, 3.0, np.float32)
    out, w = apply_boundary_taper(gain, z_fit_end=15, width=4)
    assert np.all(out[:11] == pytest.approx(3.0, abs=1e-3))  # deep in the object range: untouched
    assert out[15] == pytest.approx(1.0, abs=1e-3)  # at the boundary: eased to 1
    assert np.all(out[16:] == pytest.approx(1.0, abs=1e-3))  # above the boundary: identity
    assert 1.0 < out[13] < 3.0  # inside the taper band: rolling
    assert w[10] == pytest.approx(1.0)


@pytest.mark.unit
def test_apply_boundary_taper_never_below_one():
    """Boost-only safety: tapered gain stays >= 1 everywhere."""
    from bfs2.preprocessing.z_attenuation import apply_boundary_taper

    gain = np.array([1.0, 2.5, 5.0, 3.0, 2.0], np.float32)
    out, _ = apply_boundary_taper(gain, z_fit_end=3, width=2)
    assert np.all(out >= 1.0 - 1e-6)


@pytest.mark.unit
def test_trust_crop_z_fit_end_object_z_cropped_returns_last_index():
    """Object-count Z-cropped input trusts the crop extent -> z_fit_end = Z-1."""
    from bfs2.preprocessing.z_attenuation import _trust_crop_z_fit_end

    params = {"crop_enabled": "true", "crop_xy_only": "false", "crop_z_obj_count": "true"}
    assert _trust_crop_z_fit_end(params, z_len=305, manual_index=None, nuclei_z_hi=None) == 304


@pytest.mark.unit
def test_trust_crop_z_fit_end_crop_disabled_returns_none():
    """Default uncropped run (crop_enabled=False) must NOT force Z-1 -- occupancy
    detection stays on so the out-of-focus top is not boosted."""
    from bfs2.preprocessing.z_attenuation import _trust_crop_z_fit_end

    # crop_z_obj_count defaults True, so gating on it alone would wrongly fire here.
    params = {"crop_enabled": "false", "crop_z_obj_count": "true"}
    assert _trust_crop_z_fit_end(params, z_len=305, manual_index=None, nuclei_z_hi=None) is None
    # Empty params (no crop keys) is the same uncropped case.
    assert _trust_crop_z_fit_end({}, z_len=305, manual_index=None, nuclei_z_hi=None) is None


@pytest.mark.unit
def test_trust_crop_z_fit_end_xy_only_crop_returns_none():
    """crop_xy_only leaves Z uncropped -> not the object extent, defer to auto."""
    from bfs2.preprocessing.z_attenuation import _trust_crop_z_fit_end

    params = {"crop_enabled": "true", "crop_xy_only": "true", "crop_z_obj_count": "true"}
    assert _trust_crop_z_fit_end(params, z_len=305, manual_index=None, nuclei_z_hi=None) is None


@pytest.mark.unit
def test_trust_crop_z_fit_end_non_object_count_method_returns_none():
    """A Z-crop that did not use the object-count method is not trusted."""
    from bfs2.preprocessing.z_attenuation import _trust_crop_z_fit_end

    params = {"crop_enabled": "true", "crop_xy_only": "false", "crop_z_obj_count": "false"}
    assert _trust_crop_z_fit_end(params, z_len=200, manual_index=None, nuclei_z_hi=None) is None


@pytest.mark.unit
def test_trust_crop_z_fit_end_disabled_flag_returns_none():
    """zatt_trust_crop_extent=False keeps occupancy auto-detection (returns None)."""
    from bfs2.preprocessing.z_attenuation import _trust_crop_z_fit_end

    params = {
        "crop_enabled": "true",
        "crop_xy_only": "false",
        "crop_z_obj_count": "true",
        "zatt_trust_crop_extent": "false",
    }
    assert _trust_crop_z_fit_end(params, z_len=305, manual_index=None, nuclei_z_hi=None) is None


@pytest.mark.unit
def test_trust_crop_z_fit_end_defers_to_manual_or_lls_overrides():
    """A manual z_fit_end index or a nuclei z-range (LLS) takes precedence."""
    from bfs2.preprocessing.z_attenuation import _trust_crop_z_fit_end

    params = {"crop_enabled": "true", "crop_xy_only": "false", "crop_z_obj_count": "true"}
    assert _trust_crop_z_fit_end(params, 305, manual_index=180, nuclei_z_hi=None) is None
    assert _trust_crop_z_fit_end(params, 305, manual_index=None, nuclei_z_hi=150) is None


# ---------------------------------------------------------------------------
# Per-slice apoptotic/mitotic OBJECT masking from the exp-fit signal
# ---------------------------------------------------------------------------
def _put_square(img, cy, cx, half, val):
    img[max(0, cy - half) : cy + half, max(0, cx - half) : cx + half] = val


def _blob_volume(Z=60, YX=96, base=600.0, decay=0.03, bg=100.0, seed=0, apopt_slices=(), n_apopt=6, apopt_val=6000.0):
    """Exp-attenuating stack of LARGE interphase nuclei (12x12 blobs) plus optional
    SMALL very-bright apoptotic/mitotic blobs (4x4) in ``apopt_slices``. The large
    interphase blobs exceed the compact-area cutoff (kept); the small apoptotic blobs
    fall under it (masked)."""
    rng = np.random.default_rng(seed)
    vol = np.full((Z, YX, YX), bg, np.float32)
    for z in range(Z):
        sig = bg + base * float(np.exp(-decay * z))
        for _ in range(6):  # interphase nuclei: 12x12 = 144 px (> area_max)
            cy, cx = rng.integers(8, YX - 8, 2)
            _put_square(vol[z], int(cy), int(cx), 6, sig)
        if z in set(apopt_slices):
            for _ in range(n_apopt):  # apoptotic/mitotic: 4x4 = 16 px (<= area_max), very bright
                cy, cx = rng.integers(3, YX - 3, 2)
                _put_square(vol[z], int(cy), int(cx), 2, apopt_val)
    return vol


@pytest.mark.unit
def test_apoptotic_masked_hi_drops_compact_bright_keeps_interphase():
    """Compact very-bright blobs are masked (signal drops to the interphase level);
    large interphase blobs are kept."""
    from bfs2.preprocessing.z_attenuation import _apoptotic_masked_hi

    vol = _blob_volume(Z=3, apopt_slices=(1,))  # apoptotic only on slice 1
    flat = vol.reshape(3, -1)
    bg = np.percentile(flat, 10, axis=1)
    p90 = np.percentile(flat, 90, axis=1)
    hi_plain = np.percentile(flat, 99.5, axis=1)
    hi = _apoptotic_masked_hi(vol, bg, p90, 99.5, bright_k=2.0, area_max=60, hi_fallback=hi_plain)

    # slice 1 carried apoptotic blobs -> plain p99.5 catches them; masked drops well below.
    assert hi_plain[1] > 2000
    assert hi[1] < 0.5 * hi_plain[1]
    # slices 0/2 (no apoptotic) are unchanged.
    assert hi[0] == pytest.approx(hi_plain[0])
    assert hi[2] == pytest.approx(hi_plain[2])


@pytest.mark.unit
def test_apoptotic_masked_hi_keeps_large_bright_objects():
    """A large bright object (interphase nucleus) exceeds the compact-area cutoff and
    is NOT masked."""
    from bfs2.preprocessing.z_attenuation import _apoptotic_masked_hi

    vol = _blob_volume(Z=2, apopt_slices=())  # no apoptotic anywhere
    flat = vol.reshape(2, -1)
    bg = np.percentile(flat, 10, axis=1)
    p90 = np.percentile(flat, 90, axis=1)
    hi_plain = np.percentile(flat, 99.5, axis=1)
    hi = _apoptotic_masked_hi(vol, bg, p90, 99.5, bright_k=2.0, area_max=60, hi_fallback=hi_plain)
    assert np.allclose(hi, hi_plain)


@pytest.mark.unit
def test_debris_mask_recovers_fit_slope_on_deep_apoptotic():
    """Small bright apoptotic blobs in the deep (dim) slices flatten the OLS tail
    (under-boosting the deep slices); object masking pulls the slope back toward the
    clean (apoptotic-free) fit."""
    from bfs2.preprocessing.z_attenuation import compute_z_gain

    clean = _blob_volume(apopt_slices=())
    debris = _blob_volume(apopt_slices=range(40, 55))  # apoptotic in the deep, dim slices

    kw = {"q_bg": 10.0, "q_hi": 99.5, "z_model": "exp", "max_gain": 8.0, "use_gpu": False}
    b_clean = compute_z_gain(clean, **kw, debris_mask=False)[0]["z_exp_b"]
    b_off = compute_z_gain(debris, **kw, debris_mask=False)[0]["z_exp_b"]
    b_on = compute_z_gain(debris, **kw, debris_mask=True)[0]["z_exp_b"]

    # deep apoptotic flattens the decay (slope less negative); masking steepens it back.
    assert b_off > b_clean  # flattened
    assert abs(b_on - b_clean) < abs(b_off - b_clean)  # masking recovers toward clean


@pytest.mark.unit
def test_debris_mask_noop_on_clean_signal():
    """With no apoptotic objects the mask must not change the fit."""
    from bfs2.preprocessing.z_attenuation import compute_z_gain

    clean = _blob_volume(apopt_slices=())
    kw = {"q_bg": 10.0, "q_hi": 99.5, "z_model": "exp", "max_gain": 8.0, "use_gpu": False}
    off = compute_z_gain(clean, **kw, debris_mask=False)[0]
    on = compute_z_gain(clean, **kw, debris_mask=True)[0]
    assert on["z_exp_b"] == pytest.approx(off["z_exp_b"], rel=1e-5)


# ---------------------------------------------------------------------------
# Channel-token parsing (plate well name must not be read as the channel)
# ---------------------------------------------------------------------------

_PLATE_CHANNELS = ["488", "640", "EM B525/50", "TL"]


@pytest.mark.unit
@pytest.mark.parametrize("well", ["C1", "C2", "C3", "C4", "C9", "C10", "C11", "C12"])
@pytest.mark.parametrize(("ch_idx", "expected"), [(0, "488"), (1, "640"), (3, "TL")])
def test_extract_channel_from_filename_row_c_well_returns_channel_not_well(well, ch_idx, expected):
    """Test that a row-C well name is not mistaken for the channel token."""
    from bfs2.preprocessing.z_attenuation import _extract_channel_from_filename

    fname = f"049_3500008817_20260622_{well}_49_S0_C{ch_idx}_T0001.tif"
    assert _extract_channel_from_filename(fname, _PLATE_CHANNELS) == expected


@pytest.mark.unit
@pytest.mark.parametrize("well", ["B11", "A5", "D7", "H12"])
def test_extract_channel_from_filename_non_c_rows_unaffected(well):
    """Test that wells outside row C still resolve the channel correctly."""
    from bfs2.preprocessing.z_attenuation import _extract_channel_from_filename

    fname = f"049_3500008817_20260622_{well}_49_S0_C1_T0001.tif"
    assert _extract_channel_from_filename(fname, _PLATE_CHANNELS) == "640"


@pytest.mark.unit
def test_extract_channel_from_filename_falls_back_to_direct_name_match():
    """Test that a filename carrying the channel name resolves without a _C token."""
    from bfs2.preprocessing.z_attenuation import _extract_channel_from_filename

    assert _extract_channel_from_filename("sample_mEGFP_T001.tif", ["Brightfield", "mEGFP"]) == "mEGFP"
    assert _extract_channel_from_filename("sample_C0_T001.tif", ["Brightfield", "mEGFP"]) == "Brightfield"


@pytest.mark.unit
def test_extract_channel_from_filename_out_of_range_index_returns_none():
    """Test that a channel index beyond the channel list yields no match."""
    from bfs2.preprocessing.z_attenuation import _extract_channel_from_filename

    assert _extract_channel_from_filename("s_C11_49_S0_C7_T0001.tif", _PLATE_CHANNELS) is None


@pytest.mark.unit
def test_get_channel_names_autodetect_ignores_row_c_well_name(tmp_path):
    """Test that channel_count auto-detection counts channels, not the well name."""
    from bfs2.preprocessing.z_attenuation import _get_channel_names_from_files

    files = [tmp_path / f"049_3500008817_20260622_C11_49_S0_C{c}_T0001.tif" for c in (0, 1)]
    params = {"channel_count": 0}

    assert _get_channel_names_from_files(files, params) == ["C0", "C1"]
    assert params["channel_count"] == "2"


@pytest.mark.unit
def test_reused_time_fit_shorter_than_file_list_raises(tmp_path):
    """Test that a short reused time-gain fit is rejected instead of truncating.

    The reuse path derives one time gain per row of the cached series, then zips
    those gains against the file list. With fewer rows than files, `zip` silently
    stops at the shorter one: the trailing files never receive a time gain, fall
    back to 1.0, and are written out UNCORRECTED while the run reports success.

    Both cached CSVs are supplied deliberately. Series-only reuse crashes earlier
    with an UnboundLocalError, which would make this test pass against a
    truncating implementation for the wrong reason.
    """
    import numpy as np
    import pandas as pd
    import tifffile

    from bfs2.preprocessing.z_attenuation import _run_z_normalization

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    for t in range(1, 5):  # four timepoints on one channel
        tifffile.imwrite(in_dir / f"sample_C0_T{t:04d}.tif", np.full((4, 8, 8), 100, np.uint16))

    # ...but only two rows of cached fit for that channel.
    pd.DataFrame(
        {
            "channel": ["C0", "C0"],
            "time_index": [0, 1],
            "stats_model": [100.0, 98.0],
            "time_model_used": ["ma", "ma"],
            "baseline": [100.0, 100.0],
        }
    ).to_csv(tmp_path / "series.csv", index=False)
    pd.DataFrame(
        {
            "channel": ["C0"],
            "time_model_used": ["ma"],
            "baseline": [100.0],
            "exp_a": [0.0],
            "exp_b": [0.0],
            "n_timepoints": [2],
        }
    ).to_csv(tmp_path / "params.csv", index=False)

    with pytest.raises(ValueError, match=r"produced 2 values for 4 files in channel C0"):
        _run_z_normalization(
            input_dir=str(in_dir),
            output_dir=str(tmp_path / "out"),
            use_gpu=False,
            write_images=False,
            reuse_time_params=str(tmp_path / "params.csv"),
            reuse_time_series=str(tmp_path / "series.csv"),
            params_dict={"channel_count": "1", "ch0_name": "C0"},
        )


@pytest.mark.unit
def test_reused_time_series_without_params_does_not_raise(tmp_path):
    """Test that series-only time-fit reuse completes (M03).

    The exponential coefficients `a`/`b` are bound only inside the params-CSV
    branch, but the per-channel diagnostics dict reads them unconditionally via
    `"exp_a": float(a)`. Passing `reuse_time_series` without `reuse_time_params`
    therefore raised `UnboundLocalError` before any real work happened. Row count
    matches the file count here, so this exercises the unbound-variable path and
    not the length guard above.
    """
    import numpy as np
    import pandas as pd
    import tifffile

    from bfs2.preprocessing.z_attenuation import _run_z_normalization

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    for t in range(1, 5):
        tifffile.imwrite(in_dir / f"sample_C0_T{t:04d}.tif", np.full((4, 8, 8), 100, np.uint16))

    pd.DataFrame(
        {
            "channel": ["C0"] * 4,
            "time_index": [0, 1, 2, 3],
            "stats_model": [100.0, 99.0, 98.0, 97.0],
            "time_model_used": ["ma"] * 4,
            "baseline": [100.0] * 4,
        }
    ).to_csv(tmp_path / "series.csv", index=False)

    _run_z_normalization(
        input_dir=str(in_dir),
        output_dir=str(tmp_path / "out"),
        use_gpu=False,
        write_images=False,
        reuse_time_series=str(tmp_path / "series.csv"),
        params_dict={"channel_count": "1", "ch0_name": "C0"},
    )
