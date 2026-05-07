# Test Examples

Comprehensive examples of tests in BFS2, serving as templates for writing new tests.

## Table of Contents

- [Unit Test Examples](#unit-test-examples)
- [Integration Test Examples](#integration-test-examples)
- [GUI Test Examples](#gui-test-examples)
- [GPU Test Examples](#gpu-test-examples)
- [Parametrized Test Examples](#parametrized-test-examples)
- [Fixture Usage Examples](#fixture-usage-examples)
- [Mock and Patch Examples](#mock-and-patch-examples)

---

## Unit Test Examples

### Example 1: Simple Function Test

```python
import pytest
import numpy as np
from bfs2.preprocessing.crop import calculate_crop_coords

@pytest.mark.unit
def test_calculate_crop_coords_basic():
    """
    Test basic crop coordinate calculation.

    Tests that:
    - Function returns dictionary
    - Dictionary contains expected keys
    - Coordinates are within volume bounds
    """
    # Arrange
    volume_shape = (10, 512, 512)  # Z, Y, X
    mode = "xy_only"

    # Act
    coords = calculate_crop_coords(volume_shape, mode=mode)

    # Assert structure
    assert isinstance(coords, dict)
    assert "X" in coords
    assert "Y" in coords
    assert "Z" not in coords  # xy_only mode doesn't crop Z

    # Assert values are valid
    x_start, x_end = coords["X"]
    y_start, y_end = coords["Y"]

    assert 0 <= x_start < x_end <= 512
    assert 0 <= y_start < y_end <= 512

    # Assert crop actually reduces size
    assert (x_end - x_start) < 512
    assert (y_end - y_start) < 512
```

---

### Example 2: Edge Case Testing

```python
import pytest
from bfs2.preprocessing.denoise import parse_timepoint_range

@pytest.mark.unit
class TestTimepointParsing:
    """Comprehensive tests for timepoint parsing."""

    def test_single_timepoint(self):
        """Test parsing single timepoint."""
        result = parse_timepoint_range("5", max_t=100)
        assert result == [5]

    def test_range_ascending(self):
        """Test parsing ascending range."""
        result = parse_timepoint_range("0-4", max_t=100)
        assert result == [0, 1, 2, 3, 4]

    def test_comma_separated(self):
        """Test parsing comma-separated list."""
        result = parse_timepoint_range("1,3,5", max_t=100)
        assert result == [1, 3, 5]

    def test_mixed_format(self):
        """Test parsing mixed format."""
        result = parse_timepoint_range("0-2,5,8-9", max_t=100)
        assert result == [0, 1, 2, 5, 8, 9]

    def test_all_keyword(self):
        """Test 'all' keyword."""
        result = parse_timepoint_range("all", max_t=5)
        assert result == [0, 1, 2, 3, 4]

    def test_empty_string_raises_error(self):
        """Test empty string raises ValueError."""
        with pytest.raises(ValueError, match="Empty timepoint"):
            parse_timepoint_range("", max_t=100)

    def test_negative_timepoint_raises_error(self):
        """Test negative timepoint raises ValueError."""
        with pytest.raises(ValueError, match="Negative timepoint"):
            parse_timepoint_range("-1", max_t=100)

    def test_out_of_range_raises_error(self):
        """Test out-of-range timepoint raises ValueError."""
        with pytest.raises(ValueError, match="exceeds maximum"):
            parse_timepoint_range("150", max_t=100)

    def test_invalid_format_raises_error(self):
        """Test invalid format raises ValueError."""
        with pytest.raises(ValueError, match="Invalid timepoint"):
            parse_timepoint_range("abc", max_t=100)
```

---

### Example 3: NumPy Array Testing

```python
import pytest
import numpy as np
from bfs2.preprocessing.crop import crop_volume

@pytest.mark.unit
def test_crop_volume_shape_and_values():
    """
    Test volume cropping produces correct output.

    Tests:
    - Output shape is smaller than input
    - Output is valid numpy array
    - Output dtype matches input
    - Output values are subset of input
    """
    # Arrange
    input_volume = np.random.randint(0, 255, size=(10, 512, 512), dtype=np.uint8)
    crop_coords = {
        "X": (100, 412),
        "Y": (100, 412),
    }

    # Act
    output_volume = crop_volume(input_volume, crop_coords)

    # Assert type and shape
    assert isinstance(output_volume, np.ndarray)
    assert output_volume.ndim == 3
    assert output_volume.shape == (10, 312, 312)  # Z unchanged, Y/X cropped

    # Assert dtype preserved
    assert output_volume.dtype == input_volume.dtype

    # Assert values are from input (spot check)
    np.testing.assert_array_equal(
        output_volume[0, 0, :],
        input_volume[0, 100, 100:412]
    )
```

---

## Integration Test Examples

### Example 4: File I/O Integration Test

```python
import pytest
import numpy as np
from pathlib import Path
import tifffile
from bfs2.preprocessing.crop import run_crop
from bfs2.utils.io import load_parameters

@pytest.mark.integration
def test_crop_workflow_with_file_io(tmp_path):
    """
    Test complete crop workflow: read input → process → write output.

    Tests:
    - Input file is read correctly
    - Processing executes without error
    - Output file is created
    - Output file contains valid data
    - Output dimensions are correct
    """
    # Arrange: Create input file
    input_file = tmp_path / "input.tif"
    input_data = np.random.randint(0, 255, size=(5, 10, 512, 512), dtype=np.uint8)
    tifffile.imwrite(input_file, input_data)

    # Create output directory
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    # Create parameters
    params = {
        "raw_path": str(input_file),
        "project_path": str(output_dir),
        "crop_enabled": "True",
        "crop_mode": "xy_only",
        "crop_test_mode": "True",  # Use test coordinates
    }

    # Act: Run crop workflow
    run_crop(params)

    # Assert: Output exists
    cropped_dir = output_dir / "Cropped"
    assert cropped_dir.exists()

    output_files = list(cropped_dir.glob("*.tif"))
    assert len(output_files) == 1

    # Assert: Output is valid
    output_file = output_files[0]
    output_data = tifffile.imread(output_file)

    assert output_data.shape[0] == input_data.shape[0]  # T preserved
    assert output_data.shape[1] == input_data.shape[1]  # Z preserved
    assert output_data.shape[2] < input_data.shape[2]   # Y cropped
    assert output_data.shape[3] < input_data.shape[3]   # X cropped
    assert output_data.dtype == input_data.dtype
```

---

### Example 5: Multi-Step Pipeline Test

```python
import pytest
import numpy as np
import tifffile
from bfs2.workflows.run_pipeline import run_pipeline

@pytest.mark.integration
@pytest.mark.slow
def test_pipeline_crop_to_segmentation(tmp_path):
    """
    Test pipeline from crop through segmentation.

    Tests:
    - Multiple pipeline steps execute in sequence
    - Each step produces expected outputs
    - Data flows correctly between steps
    - No errors occur during processing
    """
    # Arrange: Create synthetic 4D volume
    input_file = tmp_path / "input.tif"
    volume = np.random.randint(0, 255, size=(3, 10, 256, 256), dtype=np.uint8)
    tifffile.imwrite(input_file, volume)

    # Create complete parameters
    params = {
        "raw_path": str(input_file),
        "project_path": str(tmp_path),

        # Crop step
        "crop_enabled": "True",
        "crop_mode": "xy_only",
        "crop_test_mode": "True",

        # Segmentation step
        "seg_enabled": "True",
        "seg_method": "2d",
        "seg_channels": "0",
        "seg_diameter": 20.0,
    }

    # Act: Run pipeline
    run_pipeline(params)

    # Assert: Crop output exists
    crop_dir = tmp_path / "Cropped"
    assert crop_dir.exists()
    crop_files = list(crop_dir.glob("*.tif"))
    assert len(crop_files) > 0

    # Assert: Segmentation output exists
    seg_dir = tmp_path / "SEG"
    assert seg_dir.exists()
    seg_files = list(seg_dir.glob("*.tif"))
    assert len(seg_files) > 0

    # Assert: Segmentation output is valid mask
    seg_data = tifffile.imread(seg_files[0])
    assert seg_data.ndim in (3, 4)  # 3D or 4D
    assert seg_data.dtype in (np.uint8, np.uint16, np.uint32)
    assert seg_data.min() == 0  # Background
    # Note: May not find cells in random data, so don't assert max > 0
```

---

### Example 6: Parameter Roundtrip Test

```python
import pytest
import pandas as pd
from pathlib import Path
from bfs2.utils.io import save_parameters, load_parameters

@pytest.mark.integration
def test_parameter_save_load_roundtrip(tmp_path):
    """
    Test saving and loading parameters preserves types and values.

    Tests:
    - Parameters can be saved to CSV
    - Parameters can be loaded from CSV
    - Types are preserved (str, int, float, bool)
    - Values are identical after roundtrip
    """
    # Arrange: Create parameters dictionary
    original_params = {
        # String booleans
        "crop_enabled": "True",
        "seg_enabled": "False",

        # String numbers
        "seg_diameter": "30.5",
        "seg_workers": "8",

        # String paths
        "raw_path": "/path/to/data.nd2",
        "project_path": "/path/to/output",

        # String lists
        "denoise_channels": "0,1,2",
    }

    params_file = tmp_path / "parameters.csv"

    # Act: Save and load
    save_parameters(original_params, params_file)
    loaded_params = load_parameters(params_file)

    # Assert: File was created
    assert params_file.exists()

    # Assert: All keys present
    assert set(loaded_params.keys()) == set(original_params.keys())

    # Assert: Values match exactly
    for key in original_params:
        assert loaded_params[key] == original_params[key], \
            f"Parameter '{key}' mismatch: {loaded_params[key]} != {original_params[key]}"

    # Assert: Types are preserved as strings
    assert isinstance(loaded_params["crop_enabled"], str)
    assert isinstance(loaded_params["seg_diameter"], str)
    assert isinstance(loaded_params["seg_workers"], str)
```

---

## GUI Test Examples

### Example 7: Streamlit AppTest

```python
import pytest
from streamlit.testing.v1 import AppTest

@pytest.mark.gui
def test_streamlit_parameter_form():
    """
    Test Streamlit parameter form with AppTest.

    Tests:
    - App loads without errors
    - Widgets can be interacted with
    - Session state updates correctly
    - Form submission works
    """
    # Arrange: Load app
    at = AppTest.from_file("BFS.py")
    at.run()

    # Assert: App loaded successfully
    assert not at.exception, f"App raised exception: {at.exception}"

    # Act: Fill form fields
    at.text_input("raw_path").set_value("/test/path/data.nd2")
    at.number_input("seg_diameter").set_value(30.0)
    at.selectbox("seg_method").select("2d_stitched")
    at.checkbox("seg_enabled").check()

    # Act: Submit form
    at.button("Save Parameters").click()
    at.run()

    # Assert: Session state updated
    assert at.session_state.raw_path == "/test/path/data.nd2"
    assert at.session_state.seg_diameter == 30.0
    assert at.session_state.seg_method == "2d_stitched"
    assert at.session_state.seg_enabled is True

    # Assert: No errors
    assert len(at.error) == 0
    assert not at.exception
```

---

### Example 8: Selenium Browser Test

```python
import pytest
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

@pytest.mark.gui
@pytest.mark.slow
def test_browser_parameter_workflow(streamlit_server, browser):
    """
    Test complete parameter workflow in real browser.

    Tests:
    - Page loads in browser
    - Form can be filled
    - Button can be clicked
    - Success message appears
    """
    # Arrange: Navigate to app
    browser.get(streamlit_server)

    # Wait for page to load
    WebDriverWait(browser, 10).until(
        EC.presence_of_element_located((By.TAG_NAME, "input"))
    )

    # Act: Fill text input
    raw_path_input = browser.find_element(
        By.CSS_SELECTOR,
        "input[aria-label='raw_path']"
    )
    raw_path_input.clear()
    raw_path_input.send_keys("/test/path/data.nd2")

    # Act: Fill number input
    diameter_input = browser.find_element(
        By.CSS_SELECTOR,
        "input[aria-label='seg_diameter']"
    )
    diameter_input.clear()
    diameter_input.send_keys("30")

    # Act: Click save button
    save_button = browser.find_element(
        By.XPATH,
        "//button[contains(text(), 'Save Parameters')]"
    )
    save_button.click()

    # Assert: Success message appears
    WebDriverWait(browser, 10).until(
        EC.presence_of_element_located((By.CLASS_NAME, "success"))
    )

    success_msg = browser.find_element(By.CLASS_NAME, "success")
    assert "saved" in success_msg.text.lower()
```

---

## GPU Test Examples

### Example 9: GPU Availability Test

```python
import pytest
import torch

@pytest.mark.gpu
def test_gpu_available():
    """
    Test GPU is available and accessible.

    Tests:
    - CUDA is available
    - At least one GPU is detected
    - GPU name can be retrieved
    """
    # Assert: CUDA available
    assert torch.cuda.is_available(), "CUDA not available"

    # Assert: At least one GPU
    n_gpus = torch.cuda.device_count()
    assert n_gpus > 0, f"No GPUs detected (found {n_gpus})"

    # Print GPU info
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}")

    # Assert: Can allocate tensor on GPU
    x = torch.tensor([1.0, 2.0, 3.0]).cuda()
    assert x.is_cuda
```

---

### Example 10: GPU vs CPU Comparison

```python
import pytest
import numpy as np
import torch
import time

@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_cpu_performance_comparison():
    """
    Compare GPU vs CPU performance for segmentation.

    Tests:
    - Both modes produce similar results
    - GPU is faster than CPU
    - Results are deterministic
    """
    # Arrange: Create test volume
    volume = np.random.randint(0, 255, size=(20, 512, 512), dtype=np.uint8)

    # Act: Segment with CPU
    start = time.time()
    masks_cpu = segment_volume(volume, use_gpu=False)
    time_cpu = time.time() - start

    # Act: Segment with GPU
    torch.cuda.empty_cache()  # Clear GPU memory
    start = time.time()
    masks_gpu = segment_volume(volume, use_gpu=True)
    time_gpu = time.time() - start

    # Assert: Results are similar (may have minor differences)
    # Use IoU to compare masks
    intersection = np.logical_and(masks_cpu > 0, masks_gpu > 0).sum()
    union = np.logical_or(masks_cpu > 0, masks_gpu > 0).sum()
    iou = intersection / union if union > 0 else 0

    assert iou > 0.95, f"CPU and GPU results differ too much (IoU: {iou:.3f})"

    # Assert: GPU is faster
    speedup = time_cpu / time_gpu
    print(f"CPU time: {time_cpu:.2f}s")
    print(f"GPU time: {time_gpu:.2f}s")
    print(f"Speedup: {speedup:.2f}x")

    assert speedup > 3.0, f"GPU speedup too low: {speedup:.2f}x"
```

---

## Parametrized Test Examples

### Example 11: Multiple Input Formats

```python
import pytest

@pytest.mark.unit
@pytest.mark.parametrize("input_str,expected", [
    ("5", [5]),
    ("0-4", [0, 1, 2, 3, 4]),
    ("2,5,8", [2, 5, 8]),
    ("0-2,5", [0, 1, 2, 5]),
    ("all", list(range(10))),
])
def test_parse_timepoint_range_formats(input_str, expected):
    """Test various timepoint range formats."""
    result = parse_timepoint_range(input_str, max_t=10)
    assert result == expected
```

---

### Example 12: Multiple Crop Modes

```python
import pytest
import numpy as np

@pytest.mark.unit
@pytest.mark.parametrize("mode,expected_dims", [
    ("xy_only", ["X", "Y"]),
    ("all_dimensions", ["X", "Y", "Z"]),
])
def test_calculate_crop_coords_modes(mode, expected_dims):
    """Test different crop modes produce correct dimensions."""
    volume_shape = (10, 512, 512)
    coords = calculate_crop_coords(volume_shape, mode=mode)

    # Assert expected dimensions present
    for dim in expected_dims:
        assert dim in coords

    # Assert unexpected dimensions absent
    all_dims = {"X", "Y", "Z"}
    unexpected_dims = all_dims - set(expected_dims)
    for dim in unexpected_dims:
        assert dim not in coords
```

---

### Example 13: Error Cases

```python
import pytest

@pytest.mark.unit
@pytest.mark.parametrize("invalid_input,error_match", [
    ("", "Empty timepoint"),
    ("-1", "Negative timepoint"),
    ("abc", "Invalid timepoint"),
    ("999", "exceeds maximum"),
])
def test_parse_timepoint_range_errors(invalid_input, error_match):
    """Test invalid inputs raise appropriate errors."""
    with pytest.raises(ValueError, match=error_match):
        parse_timepoint_range(invalid_input, max_t=100)
```

---

## Fixture Usage Examples

### Example 14: Using Multiple Fixtures

```python
import pytest
import tifffile

@pytest.mark.integration
def test_with_multiple_fixtures(
    tmp_path,
    synthetic_4d_volume,
    default_parameters
):
    """
    Test using multiple fixtures together.

    Fixtures:
    - tmp_path: Temporary directory
    - synthetic_4d_volume: Test data
    - default_parameters: Parameter dictionary
    """
    # Arrange: Save synthetic volume
    input_file = tmp_path / "input.tif"
    tifffile.imwrite(input_file, synthetic_4d_volume)

    # Update parameters with paths
    params = default_parameters.copy()
    params["raw_path"] = str(input_file)
    params["project_path"] = str(tmp_path)

    # Act: Run processing
    run_pipeline(params)

    # Assert: Output exists
    assert (tmp_path / "SEG").exists()
```

---

### Example 15: Custom Fixture

```python
import pytest
import numpy as np

@pytest.fixture
def volume_with_cells():
    """
    Create synthetic volume with simulated cells.

    Returns volume with bright spots representing cells.
    """
    volume = np.zeros((10, 128, 128), dtype=np.uint8)

    # Add "cells" as bright spots
    for i in range(10):
        y = np.random.randint(10, 118)
        x = np.random.randint(10, 118)
        # Create blob
        yy, xx = np.ogrid[-5:6, -5:6]
        mask = (yy**2 + xx**2) <= 25
        volume[:, y-5:y+6, x-5:x+6][mask] = 200

    return volume

@pytest.mark.unit
def test_cell_detection(volume_with_cells):
    """Test cell detection on volume with known cells."""
    n_cells = count_cells(volume_with_cells)
    assert n_cells >= 8  # Should detect most cells
    assert n_cells <= 12  # Shouldn't hallucinate too many
```

---

## Mock and Patch Examples

### Example 16: Mocking Subprocess

```python
import pytest
from unittest.mock import patch, Mock
from bfs2.preprocessing.denoise import run_denoise

@pytest.mark.unit
@patch('bfs2.preprocessing.denoise.subprocess.run')
def test_denoise_command_construction(mock_subprocess):
    """
    Test denoise constructs correct command without actually running it.

    Tests:
    - Command is built correctly
    - Subprocess is called once
    - Arguments are in correct order
    """
    # Arrange: Configure mock
    mock_subprocess.return_value = Mock(returncode=0)

    params = {
        "raw_path": "/test/input.tif",
        "project_path": "/test/output",
        "denoise_method": "Dynamic",
        "denoise_channels": "0,1",
    }

    # Act: Run denoise
    run_denoise(params)

    # Assert: Subprocess was called
    mock_subprocess.assert_called_once()

    # Assert: Command arguments correct
    args = mock_subprocess.call_args[0][0]
    assert "python" in args
    assert "-m" in args
    assert "cellpose" in args
    assert "--denoise" in args
    assert "--dir" in args
```

---

### Example 17: Mocking File I/O

```python
import pytest
from unittest.mock import patch, mock_open, MagicMock

@pytest.mark.unit
@patch('builtins.open', new_callable=mock_open, read_data='{"param": "value"}')
def test_load_config_from_file(mock_file):
    """
    Test loading configuration without actual file.

    Tests:
    - File is opened correctly
    - JSON is parsed
    - Configuration is returned
    """
    # Act: Load config
    config = load_config("config.json")

    # Assert: File was opened
    mock_file.assert_called_once_with("config.json", "r")

    # Assert: Config loaded
    assert "param" in config
    assert config["param"] == "value"
```

---

### Example 18: Monkeypatching

```python
import pytest

@pytest.mark.unit
def test_with_monkeypatch(monkeypatch):
    """
    Test using monkeypatch to override functions.

    Tests:
    - Temporary function override
    - Original function restored after test
    """
    # Arrange: Define mock function
    def mock_expensive_function():
        return "mocked result"

    # Act: Patch function
    monkeypatch.setattr(
        "bfs2.module.expensive_function",
        mock_expensive_function
    )

    # Test code that uses expensive_function
    result = function_that_calls_expensive_function()

    # Assert: Mock was used
    assert result == "mocked result"
```

---

## Complete Test Module Example

### Example 19: Full Test Module

```python
"""
Tests for crop functionality.

This module contains unit and integration tests for the crop module,
including coordinate calculation and volume cropping operations.
"""

import pytest
import numpy as np
from pathlib import Path
import tifffile

from bfs2.preprocessing.crop import (
    calculate_crop_coords,
    crop_volume,
    run_crop
)

# Unit Tests

@pytest.mark.unit
class TestCropCoordinates:
    """Unit tests for crop coordinate calculation."""

    def test_xy_only_mode(self):
        """Test XY-only cropping mode."""
        coords = calculate_crop_coords((10, 512, 512), mode="xy_only")
        assert "X" in coords
        assert "Y" in coords
        assert "Z" not in coords

    def test_all_dimensions_mode(self):
        """Test all-dimensions cropping mode."""
        coords = calculate_crop_coords((10, 512, 512), mode="all_dimensions")
        assert "X" in coords
        assert "Y" in coords
        assert "Z" in coords

    def test_coordinates_within_bounds(self):
        """Test coordinates are within volume bounds."""
        shape = (10, 512, 512)
        coords = calculate_crop_coords(shape, mode="xy_only")

        x_start, x_end = coords["X"]
        y_start, y_end = coords["Y"]

        assert 0 <= x_start < x_end <= shape[2]
        assert 0 <= y_start < y_end <= shape[1]

    def test_invalid_mode_raises_error(self):
        """Test invalid mode raises ValueError."""
        with pytest.raises(ValueError, match="Invalid crop mode"):
            calculate_crop_coords((10, 512, 512), mode="invalid")


@pytest.mark.unit
class TestCropVolume:
    """Unit tests for volume cropping."""

    def test_crop_reduces_size(self, synthetic_3d_volume):
        """Test cropping reduces volume size."""
        original_shape = synthetic_3d_volume.shape
        coords = {"X": (50, 100), "Y": (50, 100)}

        cropped = crop_volume(synthetic_3d_volume, coords)

        assert cropped.shape[0] == original_shape[0]  # Z unchanged
        assert cropped.shape[1] == 50  # Y cropped
        assert cropped.shape[2] == 50  # X cropped

    def test_crop_preserves_dtype(self, synthetic_3d_volume):
        """Test cropping preserves data type."""
        coords = {"X": (50, 100), "Y": (50, 100)}
        cropped = crop_volume(synthetic_3d_volume, coords)
        assert cropped.dtype == synthetic_3d_volume.dtype


# Integration Tests

@pytest.mark.integration
def test_crop_workflow_end_to_end(tmp_path, synthetic_4d_volume):
    """
    Test complete crop workflow.

    Tests:
    - Input file is read
    - Crop parameters are applied
    - Output file is written
    - Output is valid
    """
    # Arrange
    input_file = tmp_path / "input.tif"
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    tifffile.imwrite(input_file, synthetic_4d_volume)

    params = {
        "raw_path": str(input_file),
        "project_path": str(output_dir),
        "crop_enabled": "True",
        "crop_mode": "xy_only",
        "crop_test_mode": "True",
    }

    # Act
    run_crop(params)

    # Assert
    cropped_dir = output_dir / "Cropped"
    assert cropped_dir.exists()

    output_files = list(cropped_dir.glob("*.tif"))
    assert len(output_files) == 1

    output_data = tifffile.imread(output_files[0])
    assert output_data.shape[0] == synthetic_4d_volume.shape[0]  # T preserved
    assert output_data.shape[2] < synthetic_4d_volume.shape[2]   # Y cropped


# Parametrized Tests

@pytest.mark.unit
@pytest.mark.parametrize("input_shape,mode,expected_keys", [
    ((10, 512, 512), "xy_only", {"X", "Y"}),
    ((10, 512, 512), "all_dimensions", {"X", "Y", "Z"}),
])
def test_crop_modes_produce_correct_keys(input_shape, mode, expected_keys):
    """Test different modes produce expected coordinate keys."""
    coords = calculate_crop_coords(input_shape, mode=mode)
    assert set(coords.keys()) == expected_keys
```

---

## See Also

- [Writing Tests](writing-tests.md) - Guidelines for writing tests
- [Test Types](test-types.md) - Understanding test categories
- [Test Fixtures](test-fixtures.md) - Fixture reference
- [Running Tests](running-tests.md) - Executing tests
