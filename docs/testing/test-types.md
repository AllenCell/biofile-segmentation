# Test Types

Understanding the different categories of tests in BFS2 and when to use each type.

## Overview

BFS2 uses **pytest markers** to categorize tests into different types. Each type serves a specific purpose and has different execution characteristics.

```mermaid
graph TD
    A[BFS2 Tests] --> B[Unit Tests]
    A --> C[Integration Tests]
    A --> D[GUI Tests]
    A --> E[GPU Tests]

    B --> B1[Fast<br/>~400ms avg]
    C --> C1[Medium<br/>~2s avg]
    D --> D1[Slow<br/>~8s avg]
    E --> E1[Requires GPU<br/>~5s avg]

    B --> B2[83 tests<br/>55%]
    C --> C2[43 tests<br/>28%]
    D --> D2[20 tests<br/>13%]
    E --> E2[5 tests<br/>3%]

    style B fill:#90EE90
    style C fill:#FFD700
    style D fill:#87CEEB
    style E fill:#FF69B4
```

---

## Test Markers

### Available Markers

| Marker | Count | Purpose | Avg Time | Skip Condition |
|--------|-------|---------|----------|----------------|
| `@pytest.mark.unit` | 83 | Isolated function tests | 400ms | Never |
| `@pytest.mark.integration` | 43 | Multi-component tests | 2s | Never |
| `@pytest.mark.gui` | 20 | GUI/Streamlit tests | 8s | CI without browser |
| `@pytest.mark.gpu` | 5 | GPU-required tests | 5s | No GPU/CuPy |
| `@pytest.mark.slow` | 15 | Tests > 5 seconds | 15s+ | Fast iteration |
| `@pytest.mark.requires_cellpose` | 8 | Needs CP models | varies | No models |
| `@pytest.mark.requires_data` | 3 | Needs external data | varies | No data files |

### Usage

```python
import pytest

@pytest.mark.unit
def test_function():
    """Unit test - fast and isolated."""
    pass

@pytest.mark.integration
def test_workflow():
    """Integration test - tests multiple components."""
    pass

@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_segmentation():
    """GPU test that is also slow."""
    pass
```

---

## Unit Tests

### Characteristics

- ✅ **Fast:** < 1 second each
- ✅ **Isolated:** No external dependencies
- ✅ **Focused:** Test single functions/methods
- ✅ **Deterministic:** Always produce same result
- ✅ **No I/O:** Use mocked or synthetic data

### When to Use

- Testing pure functions
- Parameter validation
- Edge case handling
- Math operations
- String parsing
- Data structure manipulation

### Example: Parameter Parsing

```python
import pytest
from bfs2.preprocessing.denoise import parse_timepoint_range

@pytest.mark.unit
def test_parse_timepoint_range_single():
    """Test parsing single timepoint."""
    result = parse_timepoint_range("5", max_t=100)
    assert result == [5]

@pytest.mark.unit
def test_parse_timepoint_range_invalid():
    """Test invalid input raises error."""
    with pytest.raises(ValueError, match="Invalid timepoint"):
        parse_timepoint_range("invalid", max_t=100)

@pytest.mark.unit
@pytest.mark.parametrize("input_str,expected", [
    ("0-4", [0, 1, 2, 3, 4]),
    ("2,5,8", [2, 5, 8]),
    ("0-2,5", [0, 1, 2, 5]),
])
def test_parse_timepoint_range_parametrized(input_str, expected):
    """Test various input formats."""
    result = parse_timepoint_range(input_str, max_t=100)
    assert result == expected
```

### Example: Coordinate Calculation

```python
import pytest
import numpy as np
from bfs2.preprocessing.crop import calculate_crop_coords

@pytest.mark.unit
def test_calculate_crop_coords_basic():
    """Test basic crop coordinate calculation."""
    volume_shape = (10, 512, 512)  # Z, Y, X
    coords = calculate_crop_coords(volume_shape, mode="xy_only")

    # Check structure
    assert "X" in coords
    assert "Y" in coords
    assert "Z" not in coords  # xy_only mode

    # Check values are within bounds
    x_start, x_end = coords["X"]
    assert 0 <= x_start < x_end <= 512

@pytest.mark.unit
def test_calculate_crop_coords_invalid_mode():
    """Test invalid mode raises error."""
    with pytest.raises(ValueError, match="Invalid crop mode"):
        calculate_crop_coords((10, 512, 512), mode="invalid")
```

### Best Practices for Unit Tests

✅ **DO:**
- Use descriptive test names
- Test one thing per test
- Use parametrize for multiple inputs
- Mock external dependencies
- Use synthetic data

❌ **DON'T:**
- Access real files
- Make network requests
- Depend on other tests
- Use time.sleep()
- Test implementation details

---

## Integration Tests

### Characteristics

- ⚠️ **Moderate Speed:** 1-5 seconds each
- 🔗 **Multi-Component:** Test interactions
- 💾 **May Use I/O:** Read/write temporary files
- 🎯 **Workflow-Focused:** Test realistic scenarios
- 🔄 **End-to-End:** Test complete pipelines

### When to Use

- Testing multi-step workflows
- File I/O operations
- Parameter loading/saving
- Pipeline integration
- Command-line interfaces

### Example: End-to-End Crop

```python
import pytest
from pathlib import Path
from bfs2.preprocessing.crop import run_crop
from bfs2.utils.io import load_parameters

@pytest.mark.integration
def test_crop_workflow_complete(tmp_path, synthetic_4d_volume):
    """Test complete crop workflow from parameters to output."""
    # Setup
    input_path = tmp_path / "input.tif"
    output_path = tmp_path / "output"
    output_path.mkdir()

    # Save synthetic volume
    tifffile.imwrite(input_path, synthetic_4d_volume)

    # Create parameters
    params = {
        "raw_path": str(input_path),
        "project_path": str(output_path),
        "crop_enabled": "True",
        "crop_mode": "xy_only",
    }

    # Run crop
    run_crop(params)

    # Verify output exists
    cropped_files = list(output_path.glob("Cropped/*.tif"))
    assert len(cropped_files) == 1

    # Verify output shape
    cropped = tifffile.imread(cropped_files[0])
    assert cropped.shape[2:] < synthetic_4d_volume.shape[2:]  # XY cropped
```

### Example: Parameter Roundtrip

```python
import pytest
import pandas as pd
from bfs2.utils.io import save_parameters, load_parameters

@pytest.mark.integration
def test_parameter_roundtrip(tmp_path):
    """Test saving and loading parameters preserves types."""
    params_file = tmp_path / "params.csv"

    # Original parameters
    original = {
        "crop_enabled": "True",  # String bool
        "seg_diameter": "30.5",  # String float
        "seg_workers": "8",      # String int
        "raw_path": "/path/to/data.nd2",  # String
    }

    # Save
    save_parameters(original, params_file)

    # Load
    loaded = load_parameters(params_file)

    # Verify preservation
    assert loaded["crop_enabled"] == "True"
    assert loaded["seg_diameter"] == "30.5"
    assert loaded["seg_workers"] == "8"
    assert loaded["raw_path"] == "/path/to/data.nd2"
```

### Example: Multi-Step Pipeline

```python
import pytest
from bfs2.workflows.run_pipeline import run_pipeline

@pytest.mark.integration
@pytest.mark.slow
def test_pipeline_crop_to_segment(tmp_path, synthetic_4d_volume):
    """Test pipeline from crop through segmentation."""
    # Setup input
    input_path = tmp_path / "input.tif"
    tifffile.imwrite(input_path, synthetic_4d_volume)

    # Parameters for crop + segment
    params = {
        "raw_path": str(input_path),
        "project_path": str(tmp_path),
        "crop_enabled": "True",
        "seg_enabled": "True",
        "seg_method": "2d",
        "seg_channels": "0",
    }

    # Run pipeline
    run_pipeline(params)

    # Verify crop output
    assert (tmp_path / "Cropped").exists()

    # Verify segmentation output
    assert (tmp_path / "SEG").exists()
    seg_files = list((tmp_path / "SEG").glob("*.tif"))
    assert len(seg_files) > 0
```

### Best Practices for Integration Tests

✅ **DO:**
- Use tmp_path for file operations
- Clean up resources
- Test realistic workflows
- Verify intermediate outputs
- Test error propagation

❌ **DON'T:**
- Hardcode file paths
- Leave temp files
- Test too many steps at once
- Depend on external services
- Use production data

---

## GUI Tests

### Characteristics

- 🐌 **Slow:** 5-30 seconds each
- 🖥️ **UI-Focused:** Test interface behavior
- 🎭 **Two Tools:** AppTest (fast) + Selenium (comprehensive)
- 👤 **User-Centric:** Test user workflows
- 📸 **May Capture Screenshots:** For visual regression

### When to Use

- Testing Streamlit interface
- Widget interactions
- Form submissions
- Parameter updates
- User workflows

### Example: AppTest (Fast)

```python
import pytest
from streamlit.testing.v1 import AppTest

@pytest.mark.gui
def test_parameter_form_apptest():
    """Test parameter form with AppTest (fast)."""
    at = AppTest.from_file("BFS.py")
    at.run()

    # Fill form
    at.text_input("raw_path").set_value("/path/to/data.nd2")
    at.number_input("seg_diameter").set_value(30.0)
    at.selectbox("seg_method").select("2d_stitched")

    # Submit
    at.button("Save Parameters").click()
    at.run()

    # Verify session state
    assert at.session_state.raw_path == "/path/to/data.nd2"
    assert at.session_state.seg_diameter == 30.0
    assert at.session_state.seg_method == "2d_stitched"
```

### Example: Selenium (Comprehensive)

```python
import pytest
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

@pytest.mark.gui
@pytest.mark.slow
def test_file_upload_selenium(streamlit_server, browser, tmp_path):
    """Test file upload with Selenium (comprehensive)."""
    browser.get(streamlit_server)

    # Create test file
    test_file = tmp_path / "test.nd2"
    test_file.write_bytes(b"test data")

    # Upload file
    file_input = browser.find_element(By.CSS_SELECTOR, "input[type='file']")
    file_input.send_keys(str(test_file.absolute()))

    # Wait for upload confirmation
    WebDriverWait(browser, 10).until(
        EC.presence_of_element_located((By.CLASS_NAME, "success"))
    )

    # Verify filename displayed
    filename_elem = browser.find_element(By.CLASS_NAME, "uploaded-filename")
    assert "test.nd2" in filename_elem.text
```

See [gui-testing.md](gui-testing.md) for complete GUI testing guide.

---

## GPU Tests

### Characteristics

- 🎮 **Requires GPU:** Skip if no CUDA/CuPy
- ⚡ **Fast (with GPU):** ~5 seconds
- 🐢 **Would be slow (CPU):** 30+ seconds
- 🎯 **Hardware-Specific:** Test GPU acceleration
- ✅ **Auto-Skipped:** When GPU unavailable

### When to Use

- Testing GPU-accelerated operations
- CuPy array operations
- PyTorch CUDA operations
- Cellpose GPU mode
- Performance comparisons

### Example: GPU Detection

```python
import pytest
import torch

@pytest.mark.gpu
def test_gpu_available():
    """Test GPU is detected."""
    assert torch.cuda.is_available(), "GPU not detected"
    assert torch.cuda.device_count() > 0
    print(f"GPU: {torch.cuda.get_device_name(0)}")

@pytest.mark.gpu
def test_cupy_array_on_gpu():
    """Test CuPy array operations on GPU."""
    import cupy as cp

    # Create array on GPU
    x = cp.array([1, 2, 3, 4, 5])

    # Verify on GPU
    assert x.device.id >= 0

    # Perform GPU operation
    y = cp.sum(x ** 2)
    assert y.get() == 55  # Transfer to CPU and verify
```

### Example: Cellpose GPU Mode

```python
import pytest
from cellpose import core, models

@pytest.mark.gpu
@pytest.mark.slow
def test_cellpose_gpu_segmentation(synthetic_3d_volume):
    """Test Cellpose GPU segmentation."""
    # Verify GPU is used
    assert core.use_gpu(), "Cellpose not using GPU"

    # Create model
    model = models.Cellpose(model_type='cyto3', gpu=True)

    # Run segmentation
    masks, flows, _ = model.eval(
        synthetic_3d_volume,
        diameter=30.0,
        channels=[0, 0]
    )

    # Verify output
    assert masks.shape == synthetic_3d_volume.shape[:3]
    assert masks.max() > 0  # At least one cell detected
```

### Auto-Skip Configuration

```python
# conftest.py
import pytest
import torch

def pytest_configure(config):
    """Add GPU skip marker."""
    config.addinivalue_line(
        "markers",
        "gpu: tests requiring GPU (skipped if no GPU available)"
    )

def pytest_collection_modifyitems(config, items):
    """Auto-skip GPU tests if no GPU."""
    skip_gpu = pytest.mark.skip(reason="GPU not available")

    for item in items:
        if "gpu" in item.keywords:
            if not torch.cuda.is_available():
                item.add_marker(skip_gpu)
```

---

## Slow Tests

### Characteristics

- 🐌 **Long Runtime:** > 5 seconds
- 🔄 **Complex Operations:** Multiple steps
- 💾 **Large Data:** Process significant volumes
- 🎯 **Comprehensive:** End-to-end scenarios
- ⏭️ **Often Skipped:** During fast iteration

### When to Use

- End-to-end pipeline tests
- Large volume processing
- Performance benchmarks
- Real-world scenarios
- Pre-release validation

### Example: Full Pipeline

```python
import pytest
from bfs2.workflows.run_pipeline import run_pipeline

@pytest.mark.integration
@pytest.mark.slow
def test_full_pipeline_4d_volume(tmp_path, synthetic_4d_volume):
    """Test complete pipeline on 4D volume (slow)."""
    # This test takes ~30 seconds

    # Setup
    input_path = tmp_path / "input.tif"
    tifffile.imwrite(input_path, synthetic_4d_volume)

    # Full pipeline parameters
    params = {
        "raw_path": str(input_path),
        "project_path": str(tmp_path),
        "crop_enabled": "True",
        "seg_enabled": "True",
        "seg_method": "2d_stitched",
        "track_enabled": "True",
        "features_enabled": "True",
    }

    # Run complete pipeline
    run_pipeline(params)

    # Verify all outputs
    assert (tmp_path / "Cropped").exists()
    assert (tmp_path / "SEG").exists()
    assert (tmp_path / "TRACK").exists()
    assert (tmp_path / "FEATURES").exists()
```

### Skipping Slow Tests

```bash
# Skip during development
pytest -m "not slow"

# Run only slow tests before release
pytest -m slow
```

---

## Special Markers

### requires_cellpose

Tests that need Cellpose models downloaded.

```python
@pytest.mark.requires_cellpose
def test_cellpose_model_loading():
    """Test requires Cellpose models."""
    from cellpose import models
    model = models.Cellpose(model_type='cyto3')
    assert model is not None
```

### requires_data

Tests that need external data files not in repository.

```python
@pytest.mark.requires_data
def test_with_real_data():
    """Test requires external data file."""
    data_path = Path("/external/data/real_experiment.nd2")
    if not data_path.exists():
        pytest.skip("External data not available")

    # Test with real data
    img = BioImage(data_path)
    assert img.shape[0] > 0
```

---

## Combining Markers

### Multiple Markers

```python
@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.gpu
def test_gpu_pipeline_e2e():
    """Integration test that is slow and requires GPU."""
    pass
```

### Conditional Skip

```python
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="GPU not available"
)
def test_needs_gpu():
    """Test skipped if no GPU."""
    pass
```

---

## Test Selection Examples

### Development Workflow

```bash
# Fast iteration: unit tests only
pytest -m unit

# Quick validation: unit + fast integration
pytest -m "unit or (integration and not slow)"

# Pre-commit: everything except slow and GPU
pytest -m "not slow and not gpu"
```

### CI/CD Workflow

```bash
# CPU CI: skip GPU tests
pytest -m "not gpu"

# GPU CI: include GPU tests
pytest -m "not requires_data"

# Nightly: all tests
pytest
```

### Debugging

```bash
# Single test with verbose output
pytest tests/test_preprocessing/test_crop.py::test_function -vv -s

# All tests in module
pytest tests/test_preprocessing/test_crop.py -v

# Tests matching keyword
pytest -k "crop and coordinate"
```

---

## Summary

| Type | Speed | Use Case | Run Frequency |
|------|-------|----------|---------------|
| Unit | Fast (< 1s) | Function logic | Every save |
| Integration | Medium (1-5s) | Workflows | Pre-commit |
| GUI | Slow (5-30s) | UI testing | Pre-PR |
| GPU | Fast (5s) | GPU features | CI with GPU |
| Slow | Very slow (> 5s) | E2E scenarios | Pre-release |

---

## Next Steps

- See [writing-tests.md](writing-tests.md) for contribution guidelines
- Check [running-tests.md](running-tests.md) for execution commands
- Review [test-fixtures.md](test-fixtures.md) for shared test data
- Read [examples.md](examples.md) for more test templates
