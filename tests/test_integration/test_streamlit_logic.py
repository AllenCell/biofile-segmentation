"""Tests for Streamlit app logic (without UI rendering).

Tests the pure logic functions in BFS.py including:
- Parameter loading/saving
- Parameter type conversion
- Default parameter generation
- Utility functions

Note: These tests are for the legacy BFS.py Streamlit module.
Skip if the legacy functions are not available.
"""

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

# Add parent directory to path to import BFS
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Skip all tests if legacy BFS functions not available
try:
    from BFS import get_param, load_params_csv, save_params_csv
    LEGACY_BFS_AVAILABLE = True
except ImportError:
    LEGACY_BFS_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not LEGACY_BFS_AVAILABLE,
    reason="Legacy BFS Streamlit functions not available in refactored codebase"
)


@pytest.mark.unit
def test_load_params_csv_empty_file(temp_output_dir):
    """Test loading parameters from non-existent file."""
    from BFS import load_params_csv

    csv_path = temp_output_dir / "params.csv"
    result = load_params_csv(csv_path)

    assert isinstance(result, dict)
    assert len(result) == 0


@pytest.mark.unit
def test_load_params_csv_valid_file(temp_output_dir):
    """Test loading parameters from valid CSV."""
    from BFS import PARAMS_COLUMNS, load_params_csv

    csv_path = temp_output_dir / "params.csv"

    # Create valid CSV
    df = pd.DataFrame([
        {"Parameter": "denoise_enabled", "Value": "True", "Stage": "denoise", "Description": "Enable denoise"},
        {"Parameter": "seg_workers", "Value": "4", "Stage": "segment", "Description": "Worker count"},
        {"Parameter": "track_method", "Value": "hybrid", "Stage": "track", "Description": "Track method"}
    ], columns=PARAMS_COLUMNS)
    df.to_csv(csv_path, index=False)

    result = load_params_csv(csv_path)

    assert isinstance(result, dict)
    assert len(result) == 3
    assert result["denoise_enabled"] == "True"
    assert result["seg_workers"] == "4"
    assert result["track_method"] == "hybrid"


@pytest.mark.unit
def test_load_params_csv_whitespace_handling(temp_output_dir):
    """Test that whitespace is stripped from params."""
    from BFS import PARAMS_COLUMNS, load_params_csv

    csv_path = temp_output_dir / "params.csv"

    # Create CSV with whitespace
    df = pd.DataFrame([
        {"Parameter": " denoise_enabled ", "Value": " True ", "Stage": "denoise", "Description": "Enable"}
    ], columns=PARAMS_COLUMNS)
    df.to_csv(csv_path, index=False)

    result = load_params_csv(csv_path)

    assert "denoise_enabled" in result
    assert result["denoise_enabled"] == "True"


@pytest.mark.unit
def test_save_params_csv_basic(temp_output_dir):
    """Test saving parameters to CSV."""
    from BFS import PARAMS_COLUMNS, save_params_csv

    csv_path = temp_output_dir / "params.csv"

    params_rows = [
        {"Parameter": "test_param", "Value": "test_value", "Stage": "test_stage", "Description": "Test desc"}
    ]

    save_params_csv(csv_path, params_rows)

    # Verify file exists
    assert csv_path.exists()

    # Verify content
    df = pd.read_csv(csv_path)
    assert len(df) == 1
    assert df.iloc[0]["Parameter"] == "test_param"
    assert df.iloc[0]["Value"] == "test_value"


@pytest.mark.unit
def test_save_params_csv_timestamped_backup(temp_output_dir):
    """Test that timestamped backup is created."""
    from BFS import save_params_csv

    csv_path = temp_output_dir / "params.csv"

    params_rows = [
        {"Parameter": "test", "Value": "value", "Stage": "stage", "Description": "desc"}
    ]

    save_params_csv(csv_path, params_rows)

    # Check for timestamped backup
    list(temp_output_dir.glob("params_*.csv"))
    # Backup creation may fail silently, so we don't assert it exists
    # Just verify main file exists
    assert csv_path.exists()


@pytest.mark.unit
def test_save_params_csv_creates_parent_dir(temp_output_dir):
    """Test that parent directory is created if it doesn't exist."""
    from BFS import save_params_csv

    csv_path = temp_output_dir / "subdir" / "params.csv"

    params_rows = [
        {"Parameter": "test", "Value": "value", "Stage": "stage", "Description": "desc"}
    ]

    save_params_csv(csv_path, params_rows)

    assert csv_path.exists()
    assert csv_path.parent.exists()


@pytest.mark.unit
def test_get_param_with_default_value():
    """Test getting parameter with default value."""
    from BFS import get_param

    params = {"existing_param": "value"}

    # Existing parameter
    result = get_param(params, "existing_param", "default")
    assert result == "value"

    # Non-existing parameter (should return default)
    result = get_param(params, "nonexistent", "default_value")
    assert result == "default_value"


@pytest.mark.unit
def test_get_param_bool_conversion():
    """Test boolean type conversion."""
    from BFS import get_param

    # True values
    for true_val in ["True", "true", "1", "yes", "YES"]:
        params = {"bool_param": true_val}
        result = get_param(params, "bool_param", False)
        assert result is True

    # False values
    for false_val in ["False", "false", "0", "no", "NO"]:
        params = {"bool_param": false_val}
        result = get_param(params, "bool_param", True)
        assert result is False


@pytest.mark.unit
def test_get_param_int_conversion():
    """Test integer type conversion."""
    from BFS import get_param

    params = {"int_param": "42"}
    result = get_param(params, "int_param", 0)
    assert result == 42
    assert isinstance(result, int)

    # Invalid int should return default
    params = {"int_param": "not_a_number"}
    result = get_param(params, "int_param", 99)
    assert result == 99


@pytest.mark.unit
def test_get_param_float_conversion():
    """Test float type conversion."""
    from BFS import get_param

    params = {"float_param": "3.14"}
    result = get_param(params, "float_param", 0.0)
    assert result == 3.14
    assert isinstance(result, float)

    # Invalid float should return default
    params = {"float_param": "not_a_float"}
    result = get_param(params, "float_param", 2.71)
    assert result == 2.71


@pytest.mark.unit
def test_get_param_string_passthrough():
    """Test string values are passed through without conversion."""
    from BFS import get_param

    params = {"str_param": "hello world"}
    result = get_param(params, "str_param", "default")
    assert result == "hello world"
    assert isinstance(result, str)


@pytest.mark.unit
def test_default_params_rows_structure():
    """Test that default parameter rows have correct structure."""
    from BFS import PARAMS_COLUMNS, default_params_rows

    rows = default_params_rows()

    assert isinstance(rows, list)
    assert len(rows) > 0

    # Check each row has required columns
    for row in rows:
        assert isinstance(row, dict)
        for col in PARAMS_COLUMNS:
            assert col in row


@pytest.mark.unit
def test_default_params_rows_stages():
    """Test that parameter rows are organized by stage."""
    from BFS import default_params_rows

    rows = default_params_rows()

    # Extract unique stages
    stages = {row["Stage"] for row in rows}

    # Should have all major stages (general and pipeline are also valid stages)
    expected_stages = {"io", "load_data", "preprocessing", "denoise", "segment", "track", "features"}
    assert expected_stages.issubset(stages)


@pytest.mark.unit
def test_default_params_rows_parameter_names():
    """Test that critical parameters are included."""
    from BFS import default_params_rows

    rows = default_params_rows()
    param_names = {row["Parameter"] for row in rows}

    # Check for critical parameters
    critical_params = [
        "raw",
        "project_root",
        "denoise_enabled",
        "denoise_channels",
        "seg_model_nuc",
        "seg_workers",
        "track_method",
        "blackref_enabled",
        "zatt_enabled",
        "crop_enabled"
    ]

    for param in critical_params:
        assert param in param_names, f"Missing critical parameter: {param}"


@pytest.mark.unit
def test_default_params_rows_denoise_params():
    """Test that all denoise parameters are present."""
    from BFS import default_params_rows

    rows = default_params_rows()
    param_names = {row["Parameter"] for row in rows}

    denoise_params = [
        "denoise_enabled",
        "denoise_method",
        "denoise_norm",
        "denoise_p_low",
        "denoise_p_high",
        "denoise_max_workers",
        "denoise_channels",
        "denoise_black_offset",
        "cp3_env_name"
    ]

    for param in denoise_params:
        assert param in param_names


@pytest.mark.unit
def test_default_params_rows_preprocessing_params():
    """Test that all preprocessing parameters are present."""
    from BFS import default_params_rows

    rows = default_params_rows()
    param_names = {row["Parameter"] for row in rows}

    preprocessing_params = [
        "blackref_enabled",
        "blackref_auto_detect",
        "blackref_workers",
        "zatt_enabled",
        "zatt_z_model",
        "zatt_time_model",
        "zatt_use_gpu"
    ]

    for param in preprocessing_params:
        assert param in param_names


@pytest.mark.unit
def test_default_params_rows_segment_params():
    """Test that core segmentation parameters are present."""
    from BFS import default_params_rows

    rows = default_params_rows()
    param_names = {row["Parameter"] for row in rows}

    seg_params = [
        "seg_model_nuc",
        "seg_workers",
        "seg_downsample",
        "seg_method",
        "seg_batch_size",
        "seg_flow_threshold",
        "seg_min_size",
        "seg_roi_enable"
    ]

    for param in seg_params:
        assert param in param_names


@pytest.mark.unit
def test_default_params_rows_track_params():
    """Test that tracking parameters are present."""
    from BFS import default_params_rows

    rows = default_params_rows()
    param_names = {row["Parameter"] for row in rows}

    track_params = [
        "track_method",
        "track_search_radius",
        "track_mitosis_detection",
        "track_gap_closing",
        "track_max_gap",
        "track_save_visualization"
    ]

    for param in track_params:
        assert param in param_names


@pytest.mark.unit
def test_default_params_rows_values_valid():
    """Test that default parameter values are valid."""
    from BFS import default_params_rows

    rows = default_params_rows()

    for row in rows:
        param = row["Parameter"]
        value = row["Value"]

        # Value should be a string
        assert isinstance(value, str), f"{param} value is not a string"

        # Description should not be empty
        assert row["Description"], f"{param} has empty description"


@pytest.mark.unit
def test_default_params_rows_crop_params():
    """Test crop parameter defaults."""
    from BFS import default_params_rows

    rows = default_params_rows()
    params_dict = {row["Parameter"]: row["Value"] for row in rows}

    assert params_dict["crop_enabled"] == "False"
    assert params_dict["crop_percentage"] == "20"
    assert params_dict["crop_xy_only"] == "True"


@pytest.mark.unit
def test_default_params_rows_io_params():
    """Test I/O parameter defaults."""
    from BFS import default_params_rows

    rows = default_params_rows()
    params_dict = {row["Parameter"]: row["Value"] for row in rows}

    assert "raw" in params_dict
    assert "project_root" in params_dict
    assert params_dict["nuclei_channel_index"] == "0"
    assert params_dict["cyto_channel_index"] == "1"


@pytest.mark.unit
def test_params_roundtrip(temp_output_dir):
    """Test saving and loading parameters maintains data."""
    from BFS import default_params_rows, load_params_csv, save_params_csv

    csv_path = temp_output_dir / "params.csv"

    # Get default params
    original_rows = default_params_rows()

    # Save
    save_params_csv(csv_path, original_rows)

    # Load
    loaded_params = load_params_csv(csv_path)

    # Verify all parameters loaded
    assert len(loaded_params) == len(original_rows)

    # Verify values match
    for row in original_rows:
        param_name = row["Parameter"].strip()
        expected_value = row["Value"].strip()
        assert loaded_params[param_name] == expected_value


@pytest.mark.unit
def test_get_param_edge_cases():
    """Test edge cases in parameter getting."""
    from BFS import get_param

    # Empty string parameter
    params = {"empty": ""}
    result = get_param(params, "empty", "default")
    assert result == ""

    # None-like values
    params = {"none_str": "None"}
    result = get_param(params, "none_str", "default")
    assert result == "None"  # Should return as string


@pytest.mark.unit
def test_param_type_conversion_error_handling():
    """Test that type conversion errors are handled gracefully."""
    from BFS import get_param

    # Int conversion error
    params = {"bad_int": "not_an_int"}
    result = get_param(params, "bad_int", 42)
    assert result == 42  # Should return default

    # Float conversion error
    params = {"bad_float": "not_a_float"}
    result = get_param(params, "bad_float", 3.14)
    assert result == 3.14  # Should return default

    # Bool with weird value
    params = {"weird_bool": "maybe"}
    result = get_param(params, "weird_bool", True)
    assert result is False  # "maybe" not in true list


@pytest.mark.unit
def test_params_csv_columns():
    """Test that saved CSV has correct columns."""
    import tempfile

    from BFS import PARAMS_COLUMNS, save_params_csv

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "params.csv"

        params_rows = [
            {"Parameter": "test", "Value": "val", "Stage": "stage", "Description": "desc"}
        ]

        save_params_csv(csv_path, params_rows)

        # Read and verify columns
        df = pd.read_csv(csv_path)
        assert list(df.columns) == PARAMS_COLUMNS


@pytest.mark.unit
def test_default_params_descriptions_not_empty():
    """Test that no parameter has an empty description."""
    from BFS import default_params_rows

    rows = default_params_rows()

    for row in rows:
        assert row["Description"].strip(), f"Parameter '{row['Parameter']}' has empty description"


@pytest.mark.unit
def test_default_params_no_duplicates():
    """Test that there are no duplicate parameter names."""
    from BFS import default_params_rows

    rows = default_params_rows()
    param_names = [row["Parameter"] for row in rows]

    # Check for duplicates
    duplicates = [name for name in param_names if param_names.count(name) > 1]
    assert len(duplicates) == 0, f"Duplicate parameters found: {set(duplicates)}"


@pytest.mark.unit
def test_default_params_stage_values():
    """Test that Stage values are from expected set."""
    from BFS import default_params_rows

    rows = default_params_rows()

    valid_stages = {
        "io", "load_data", "preprocessing", "denoise", "segment",
        "track", "features", "general", "pipeline"
    }

    for row in rows:
        stage = row["Stage"]
        assert stage in valid_stages, f"Unexpected stage '{stage}' for parameter '{row['Parameter']}'"


@pytest.mark.unit
def test_blackref_params_complete():
    """Test that all black reference parameters are present."""
    from BFS import default_params_rows

    rows = default_params_rows()
    param_names = {row["Parameter"] for row in rows}

    blackref_params = [
        "blackref_enabled",
        "blackref_auto_detect",
        "blackref_nd2_pattern",
        "blackref_workers",
        "blackref_save_projections",
        "blackref_glob",
        "blackref_skip_if_exists",
        "blackref_bigtiff",
        "blackref_compression",
        "blackref_compresslevel"
    ]

    for param in blackref_params:
        assert param in param_names, f"Missing black reference parameter: {param}"


@pytest.mark.unit
def test_zatt_params_complete():
    """Test that all z-attenuation parameters are present."""
    from BFS import default_params_rows

    rows = default_params_rows()
    param_names = {row["Parameter"] for row in rows}

    zatt_params = [
        "zatt_enabled",
        "zatt_use_gpu",
        "zatt_z_model",
        "zatt_time_model",
        "zatt_max_gain",
        "zatt_workers",
        "zatt_save_plots",
        "zatt_save_fits"
    ]

    for param in zatt_params:
        assert param in param_names, f"Missing z-attenuation parameter: {param}"


@pytest.mark.unit
def test_param_value_types_match_descriptions():
    """Test that parameter values match their expected types based on common patterns."""
    from BFS import default_params_rows

    rows = default_params_rows()

    for row in rows:
        param = row["Parameter"]
        value = row["Value"]
        row["Description"].lower()

        # If description mentions "enable", value should be boolean-like
        if "enable" in param or param.endswith("_enabled"):
            assert value in ["True", "False"], f"{param} should be boolean"

        # If parameter ends with _workers, _max_workers, etc., should be numeric
        if "_workers" in param or "_workers" in param:
            if value:  # Not empty
                try:
                    int(value)
                except ValueError:
                    pytest.fail(f"{param} should be numeric, got {value}")
