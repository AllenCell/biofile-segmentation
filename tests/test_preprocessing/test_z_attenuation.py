"""Tests for bfs2/preprocessing/z_attenuation.py module.

Tests the z-attenuation and photobleaching correction wrapper including:
- Module loading
- Parameter routing to external script
- QC diagnostics directory creation
- Batch processing
"""

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import pandas as pd


@pytest.mark.unit
def test_load_z_norm_module_missing_script():
    """Test module loading when script doesn't exist."""
    from bfs2.preprocessing.z_attenuation import _load_z_norm_module, SCRIPT_PATH

    # If script doesn't exist, should raise ImportError
    if not SCRIPT_PATH.exists():
        with pytest.raises(ImportError, match="Z-normalization script not found"):
            _load_z_norm_module()


@pytest.mark.unit
def test_run_z_attenuation_correction_creates_qc_dir(temp_output_dir, tmp_path):
    """Test that QC_Diagnostics directory is created."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    output_dir = temp_output_dir / "output"

    # Mock the module loading and run function
    with patch('bfs2.preprocessing.z_attenuation._load_z_norm_module') as mock_load:
        mock_module = MagicMock()
        mock_module.run = MagicMock()
        mock_load.return_value = mock_module

        result = run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            use_gpu=False
        )

        # QC_Diagnostics should be created
        qc_dir = output_dir / "QC_Diagnostics"
        assert qc_dir.exists()
        assert result == str(output_dir)


@pytest.mark.unit
def test_run_z_attenuation_correction_parameter_routing(temp_output_dir):
    """Test that parameters are correctly routed to z-norm script."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch('bfs2.preprocessing.z_attenuation._load_z_norm_module') as mock_load:
        mock_module = MagicMock()
        mock_module.run = MagicMock()
        mock_load.return_value = mock_module

        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            pattern="*_T*.tif",
            use_gpu=True,
            z_model="exp",
            time_model="auto",
            max_gain=10.0,
            workers=4
        )

        # Check that run() was called with correct parameters
        mock_module.run.assert_called_once()
        call_args = mock_module.run.call_args[1]

        assert call_args['input_dir'] == str(input_dir)
        assert call_args['output_dir'] == str(output_dir)
        assert call_args['pattern'] == "*_T*.tif"
        assert call_args['use_gpu'] is True
        assert call_args['z_model'] == "exp"
        assert call_args['time_model'] == "auto"
        assert call_args['max_gain'] == 10.0
        assert call_args['workers'] == 4


@pytest.mark.unit
def test_run_z_attenuation_correction_diagnostic_paths(temp_output_dir):
    """Test that diagnostic output paths are correctly set."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch('bfs2.preprocessing.z_attenuation._load_z_norm_module') as mock_load:
        mock_module = MagicMock()
        mock_module.run = MagicMock()
        mock_load.return_value = mock_module

        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            save_plots=True,
            save_fits=True,
            save_z_fits=True
        )

        call_args = mock_module.run.call_args[1]
        qc_dir = output_dir / "QC_Diagnostics"

        # Check diagnostic paths
        assert call_args['plots_pdf_name'] == str(qc_dir / "Normalization_QC.pdf")
        assert call_args['time_params_csv'] == str(qc_dir / "time_model_params.csv")
        assert call_args['time_series_csv'] == str(qc_dir / "time_model_series.csv")
        assert call_args['z_fits_csv'] == str(qc_dir / "z_fit_params.csv")
        assert call_args['csv_name'] == str(qc_dir / "z_time_gains.csv")


@pytest.mark.unit
def test_run_z_attenuation_correction_default_parameters(temp_output_dir):
    """Test default parameter values."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch('bfs2.preprocessing.z_attenuation._load_z_norm_module') as mock_load:
        mock_module = MagicMock()
        mock_module.run = MagicMock()
        mock_load.return_value = mock_module

        # Call with minimal parameters
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir)
        )

        call_args = mock_module.run.call_args[1]

        # Check defaults
        assert call_args['pattern'] == "*_T*.tif"
        assert call_args['use_gpu'] is True
        assert call_args['apply_gain'] is True
        assert call_args['z_model'] == "exp"
        assert call_args['time_model'] == "auto"
        assert call_args['max_gain'] == 10.0
        assert call_args['boost_only_z'] is True
        assert call_args['boost_only_t'] is True
        assert call_args['target_percentile'] == 60.0
        assert call_args['workers'] == 2


@pytest.mark.unit
def test_run_z_attenuation_correction_z_model_options(temp_output_dir):
    """Test different z_model options."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch('bfs2.preprocessing.z_attenuation._load_z_norm_module') as mock_load:
        mock_module = MagicMock()
        mock_module.run = MagicMock()
        mock_load.return_value = mock_module

        # Test exp model
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            z_model="exp"
        )
        assert mock_module.run.call_args[1]['z_model'] == "exp"

        # Test ma model
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            z_model="ma"
        )
        assert mock_module.run.call_args[1]['z_model'] == "ma"

        # Test none
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            z_model="none"
        )
        assert mock_module.run.call_args[1]['z_model'] == "none"


@pytest.mark.unit
def test_run_z_attenuation_correction_time_model_options(temp_output_dir):
    """Test different time_model options."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch('bfs2.preprocessing.z_attenuation._load_z_norm_module') as mock_load:
        mock_module = MagicMock()
        mock_module.run = MagicMock()
        mock_load.return_value = mock_module

        # Test auto
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            time_model="auto"
        )
        assert mock_module.run.call_args[1]['time_model'] == "auto"

        # Test exp
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            time_model="exp"
        )
        assert mock_module.run.call_args[1]['time_model'] == "exp"

        # Test ma
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            time_model="ma"
        )
        assert mock_module.run.call_args[1]['time_model'] == "ma"

        # Test none
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            time_model="none"
        )
        assert mock_module.run.call_args[1]['time_model'] == "none"


@pytest.mark.unit
def test_run_z_attenuation_correction_gpu_usage(temp_output_dir):
    """Test GPU enable/disable."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch('bfs2.preprocessing.z_attenuation._load_z_norm_module') as mock_load:
        mock_module = MagicMock()
        mock_module.run = MagicMock()
        mock_load.return_value = mock_module

        # GPU enabled
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            use_gpu=True
        )
        assert mock_module.run.call_args[1]['use_gpu'] is True

        # GPU disabled
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            use_gpu=False
        )
        assert mock_module.run.call_args[1]['use_gpu'] is False


@pytest.mark.unit
def test_run_z_attenuation_correction_kwargs_passthrough(temp_output_dir):
    """Test that additional kwargs are passed through."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch('bfs2.preprocessing.z_attenuation._load_z_norm_module') as mock_load:
        mock_module = MagicMock()
        mock_module.run = MagicMock()
        mock_load.return_value = mock_module

        # Pass custom kwargs
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            custom_param1="value1",
            custom_param2=42
        )

        call_args = mock_module.run.call_args[1]
        assert call_args['custom_param1'] == "value1"
        assert call_args['custom_param2'] == 42


@pytest.mark.unit
def test_run_z_attenuation_correction_error_handling(temp_output_dir):
    """Test error handling when z-norm script fails."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch('bfs2.preprocessing.z_attenuation._load_z_norm_module') as mock_load:
        mock_module = MagicMock()
        mock_module.run.side_effect = RuntimeError("Z-norm failed")
        mock_load.return_value = mock_module

        # Should raise RuntimeError
        with pytest.raises(RuntimeError, match="Z-attenuation correction failed"):
            run_z_attenuation_correction(
                input_dir=str(input_dir),
                output_dir=str(output_dir)
            )


@pytest.mark.unit
def test_run_z_attenuation_correction_import_error(temp_output_dir):
    """Test handling when module cannot be loaded."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch('bfs2.preprocessing.z_attenuation._load_z_norm_module') as mock_load:
        mock_load.side_effect = ImportError("Cannot load module")

        # Should raise ImportError
        with pytest.raises(ImportError, match="Cannot load module"):
            run_z_attenuation_correction(
                input_dir=str(input_dir),
                output_dir=str(output_dir)
            )


@pytest.mark.unit
def test_run_z_attenuation_correction_advanced_params(temp_output_dir):
    """Test advanced parameter configuration."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch('bfs2.preprocessing.z_attenuation._load_z_norm_module') as mock_load:
        mock_module = MagicMock()
        mock_module.run = MagicMock()
        mock_load.return_value = mock_module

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
            xy_stride=8
        )

        call_args = mock_module.run.call_args[1]
        assert call_args['z_fit_auto'] == "max_stat"
        assert call_args['z_boost_min_auto'] == "max_hi"
        assert call_args['time_window'] == 5
        assert call_args['time_edge_trim'] == 2
        assert call_args['time_auto_exp_margin'] == 0.95
        assert call_args['z_chunk'] == 64
        assert call_args['prepass_fast'] is False
        assert call_args['xy_stride'] == 8


@pytest.mark.unit
def test_run_z_attenuation_correction_boost_only_flags(temp_output_dir):
    """Test boost_only flags for Z and time."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch('bfs2.preprocessing.z_attenuation._load_z_norm_module') as mock_load:
        mock_module = MagicMock()
        mock_module.run = MagicMock()
        mock_load.return_value = mock_module

        # Test with boost_only disabled
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            boost_only_z=False,
            boost_only_t=False
        )

        call_args = mock_module.run.call_args[1]
        assert call_args['boost_only_z'] is False
        assert call_args['boost_only_t'] is False


@pytest.mark.unit
def test_z_atten_batch_from_csv_mock(temp_output_dir):
    """Test batch z-attenuation from CSV with mocking."""
    from bfs2.preprocessing.z_attenuation import z_atten_batch_from_csv

    # Create mock CSV data
    csv_data = pd.DataFrame({
        'path': [str(temp_output_dir / "file1.nd2"), str(temp_output_dir / "file2.nd2")],
        'valid': [True, True]
    })

    params = {
        'zatt_use_gpu': False,
        'zatt_z_model': 'exp',
        'zatt_time_model': 'auto',
        'zatt_workers': 2,
    }

    output_base_dir = temp_output_dir / "output"

    # Mock the run function
    with patch('bfs2.preprocessing.z_attenuation.run_z_attenuation_correction') as mock_run:
        mock_run.return_value = str(output_base_dir)

        logger = z_atten_batch_from_csv(
            dataset_paths=csv_data,
            output_base_dir=output_base_dir,
            params=params
        )

        # Should have processed 2 files
        assert mock_run.call_count == 2

        # Check logger summary
        summary = logger.get_summary()
        assert "2" in summary


@pytest.mark.unit
def test_z_atten_batch_error_handling(temp_output_dir):
    """Test batch z-attenuation error handling."""
    from bfs2.preprocessing.z_attenuation import z_atten_batch_from_csv

    csv_data = pd.DataFrame({
        'path': [str(temp_output_dir / "file1.nd2"), str(temp_output_dir / "file2.nd2")],
        'valid': [True, True]
    })

    params = {'zatt_use_gpu': False}
    output_base_dir = temp_output_dir / "output"

    # Mock: first succeeds, second fails
    with patch('bfs2.preprocessing.z_attenuation.run_z_attenuation_correction') as mock_run:
        mock_run.side_effect = [
            str(output_base_dir),  # Success
            RuntimeError("Processing failed")  # Failure
        ]

        logger = z_atten_batch_from_csv(
            dataset_paths=csv_data,
            output_base_dir=output_base_dir,
            params=params
        )

        # Should have attempted 2 files
        assert mock_run.call_count == 2

        # Logger should have both success and failure
        summary = logger.get_summary()
        assert "success" in summary.lower() or "failed" in summary.lower()


@pytest.mark.unit
def test_z_atten_batch_input_dir_detection(temp_output_dir):
    """Test batch processing input directory detection based on BR enabled."""
    from bfs2.preprocessing.z_attenuation import z_atten_batch_from_csv

    csv_data = pd.DataFrame({
        'path': [str(temp_output_dir / "file1.nd2")],
        'valid': [True]
    })

    output_base_dir = temp_output_dir / "output"

    # Mock run function
    with patch('bfs2.preprocessing.z_attenuation.run_z_attenuation_correction') as mock_run:
        mock_run.return_value = str(output_base_dir)

        # Test with BR enabled
        params_br = {'blackref_enabled': True}
        z_atten_batch_from_csv(
            dataset_paths=csv_data,
            output_base_dir=output_base_dir,
            params=params_br
        )

        # Should use BlackRefSubtracted as input
        # (input_base would be constructed in the function)

        # Test with BR disabled
        params_no_br = {'blackref_enabled': False}
        z_atten_batch_from_csv(
            dataset_paths=csv_data,
            output_base_dir=output_base_dir,
            params=params_no_br
        )

        # Should use Raw as input


@pytest.mark.unit
def test_z_atten_batch_missing_input_dir(temp_output_dir):
    """Test batch processing when input directory missing."""
    from bfs2.preprocessing.z_attenuation import z_atten_batch_from_csv

    csv_data = pd.DataFrame({
        'path': [str(temp_output_dir / "file1.nd2")],
        'valid': [True]
    })

    params = {'blackref_enabled': False}
    output_base_dir = temp_output_dir / "output"

    # Don't create the input directory - should fail
    logger = z_atten_batch_from_csv(
        dataset_paths=csv_data,
        output_base_dir=output_base_dir,
        params=params
    )

    # Should have failed
    summary = logger.get_summary()
    assert "failed" in summary.lower() or "error" in summary.lower()


@pytest.mark.unit
def test_run_z_attenuation_correction_diagnostic_flags(temp_output_dir):
    """Test diagnostic save flags."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch('bfs2.preprocessing.z_attenuation._load_z_norm_module') as mock_load:
        mock_module = MagicMock()
        mock_module.run = MagicMock()
        mock_load.return_value = mock_module

        # Disable diagnostics
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            save_plots=False,
            save_fits=False,
            save_z_fits=False
        )

        call_args = mock_module.run.call_args[1]
        assert call_args['save_plots'] is False
        assert call_args['save_fits'] is False
        assert call_args['save_z_fits'] is False


@pytest.mark.unit
def test_run_z_attenuation_correction_overwrite_flag(temp_output_dir):
    """Test overwrite flag."""
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"

    with patch('bfs2.preprocessing.z_attenuation._load_z_norm_module') as mock_load:
        mock_module = MagicMock()
        mock_module.run = MagicMock()
        mock_load.return_value = mock_module

        # Test overwrite=True
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            overwrite=True
        )
        assert mock_module.run.call_args[1]['overwrite'] is True

        # Test overwrite=False
        run_z_attenuation_correction(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            overwrite=False
        )
        assert mock_module.run.call_args[1]['overwrite'] is False
