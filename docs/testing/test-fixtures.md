# Test Fixtures Reference

Complete reference for all shared test fixtures available in BFS2.

## What are Fixtures?

Pytest fixtures are reusable test components that provide:
- Test data (synthetic volumes, parameters)
- Test infrastructure (temporary directories, mock objects)
- Setup and teardown logic
- Dependency injection for tests

**Benefits:**
- Reduce code duplication
- Ensure consistency
- Simplify test maintenance
- Improve readability

---

## Available Fixtures

### Data Fixtures

#### synthetic_3d_volume

Creates a synthetic 3D volume for testing.

```python
@pytest.fixture
def synthetic_3d_volume() -> np.ndarray:
    """
    Create synthetic 3D volume (Z, Y, X).

    Returns
    -------
    np.ndarray
        Shape: (10, 128, 128), dtype: uint8
        Random intensities: 0-255
    """
```

**Usage:**
```python
@pytest.mark.unit
def test_volume_processing(synthetic_3d_volume):
    """Test processing 3D volume."""
    assert synthetic_3d_volume.shape == (10, 128, 128)
    result = process_volume(synthetic_3d_volume)
    assert result.shape == synthetic_3d_volume.shape
```

---

#### synthetic_4d_volume

Creates a synthetic 4D time-lapse volume.

```python
@pytest.fixture
def synthetic_4d_volume() -> np.ndarray:
    """
    Create synthetic 4D volume (T, Z, Y, X).

    Returns
    -------
    np.ndarray
        Shape: (5, 10, 128, 128), dtype: uint8
        5 timepoints × 10 Z-slices × 128x128 pixels
    """
```

**Usage:**
```python
@pytest.mark.integration
def test_timelapse_processing(synthetic_4d_volume):
    """Test processing time-lapse data."""
    assert synthetic_4d_volume.shape == (5, 10, 128, 128)

    for t in range(synthetic_4d_volume.shape[0]):
        timepoint = synthetic_4d_volume[t]
        result = process_timepoint(timepoint)
        assert result is not None
```

---

#### synthetic_multichannel_volume

Creates a synthetic multi-channel 3D volume.

```python
@pytest.fixture
def synthetic_multichannel_volume() -> np.ndarray:
    """
    Create synthetic multi-channel 3D volume (C, Z, Y, X).

    Returns
    -------
    np.ndarray
        Shape: (3, 10, 128, 128), dtype: uint8
        3 channels with different intensity distributions
    """
```

**Usage:**
```python
@pytest.mark.unit
def test_channel_processing(synthetic_multichannel_volume):
    """Test processing multi-channel data."""
    assert synthetic_multichannel_volume.shape[0] == 3  # 3 channels

    # Process each channel
    for c in range(3):
        channel_data = synthetic_multichannel_volume[c]
        result = process_channel(channel_data)
        assert result.shape == channel_data.shape
```

---

#### synthetic_segmentation_mask

Creates a synthetic segmentation mask with labeled cells.

```python
@pytest.fixture
def synthetic_segmentation_mask() -> np.ndarray:
    """
    Create synthetic segmentation mask with labeled cells.

    Returns
    -------
    np.ndarray
        Shape: (10, 128, 128), dtype: uint16
        Contains ~50 labeled cells (1-50)
        Background is 0
    """
```

**Usage:**
```python
@pytest.mark.unit
def test_cell_counting(synthetic_segmentation_mask):
    """Test counting cells in segmentation mask."""
    n_cells = count_cells(synthetic_segmentation_mask)
    assert n_cells > 0
    assert n_cells < 100
```

---

### File System Fixtures

#### tmp_path

Built-in pytest fixture providing temporary directory.

```python
# Provided by pytest automatically
@pytest.fixture
def tmp_path() -> Path:
    """
    Provide temporary directory path.

    Automatically cleaned up after test.
    """
```

**Usage:**
```python
@pytest.mark.integration
def test_file_output(tmp_path):
    """Test file output to temporary directory."""
    output_file = tmp_path / "output.tif"

    # Write file
    save_data(data, output_file)

    # Verify
    assert output_file.exists()
    assert output_file.stat().st_size > 0
```

---

#### temp_output_dir

Creates structured temporary output directory matching BFS2 layout.

```python
@pytest.fixture
def temp_output_dir(tmp_path) -> Path:
    """
    Create temporary output directory with BFS2 structure.

    Returns
    -------
    Path
        Directory containing:
        - Cropped/
        - Denoised/
        - SEG/
        - TRACK/
        - FEATURES/
        - QC/
    """
```

**Usage:**
```python
@pytest.mark.integration
def test_pipeline_output_structure(temp_output_dir):
    """Test pipeline creates correct output structure."""
    run_pipeline(project_path=temp_output_dir)

    # Verify directories exist
    assert (temp_output_dir / "Cropped").exists()
    assert (temp_output_dir / "SEG").exists()
    assert (temp_output_dir / "TRACK").exists()
```

---

#### sample_nd2_file

Creates a temporary ND2-format file for testing.

```python
@pytest.fixture
def sample_nd2_file(tmp_path, synthetic_3d_volume) -> Path:
    """
    Create temporary ND2 file.

    Returns
    -------
    Path
        Path to temporary ND2 file containing synthetic_3d_volume
    """
```

**Usage:**
```python
@pytest.mark.integration
def test_nd2_reading(sample_nd2_file):
    """Test reading ND2 file."""
    from bioio import BioImage

    img = BioImage(sample_nd2_file)
    assert img.shape[0] > 0
    assert img.dims.order == "ZYX"
```

---

### Parameter Fixtures

#### default_parameters

Provides default BFS2 parameters dictionary.

```python
@pytest.fixture
def default_parameters() -> dict:
    """
    Provide default BFS2 parameters.

    Returns
    -------
    dict
        Complete parameter dictionary with default values
    """
```

**Usage:**
```python
@pytest.mark.unit
def test_parameter_validation(default_parameters):
    """Test parameter validation with defaults."""
    # Modify specific parameters
    params = default_parameters.copy()
    params["seg_diameter"] = 30.0

    # Validate
    assert validate_parameters(params) is True
```

---

#### minimal_parameters

Provides minimal required parameters.

```python
@pytest.fixture
def minimal_parameters(tmp_path) -> dict:
    """
    Provide minimal required parameters.

    Returns
    -------
    dict
        Minimal parameters needed to run pipeline
    """
```

**Usage:**
```python
@pytest.mark.integration
def test_pipeline_with_minimal_params(minimal_parameters):
    """Test pipeline runs with minimal parameters."""
    result = run_pipeline(minimal_parameters)
    assert result is not None
```

---

#### parameters_csv_file

Creates a temporary parameters CSV file.

```python
@pytest.fixture
def parameters_csv_file(tmp_path, default_parameters) -> Path:
    """
    Create temporary parameters CSV file.

    Returns
    -------
    Path
        Path to CSV file containing default parameters
    """
```

**Usage:**
```python
@pytest.mark.integration
def test_load_parameters_from_csv(parameters_csv_file):
    """Test loading parameters from CSV."""
    params = load_parameters(parameters_csv_file)

    assert "crop_enabled" in params
    assert params["crop_enabled"] in ("True", "False")
```

---

### GPU Fixtures

#### gpu_available

Checks if GPU is available and provides device info.

```python
@pytest.fixture
def gpu_available() -> bool:
    """
    Check if GPU is available.

    Returns
    -------
    bool
        True if CUDA-capable GPU is detected
    """
```

**Usage:**
```python
@pytest.mark.gpu
def test_gpu_acceleration(gpu_available):
    """Test GPU-accelerated processing."""
    if not gpu_available:
        pytest.skip("GPU not available")

    result = process_with_gpu(data)
    assert result is not None
```

---

#### skip_if_no_gpu

Automatically skips test if no GPU available.

```python
@pytest.fixture
def skip_if_no_gpu():
    """Skip test if GPU not available."""
    if not torch.cuda.is_available():
        pytest.skip("GPU not available")
```

**Usage:**
```python
@pytest.mark.gpu
def test_requires_gpu(skip_if_no_gpu):
    """Test that requires GPU (auto-skipped if unavailable)."""
    # Test will be skipped if no GPU
    result = cuda_operation()
    assert result is not None
```

---

### Mock Fixtures

#### mock_cellpose_model

Provides a mocked Cellpose model for testing without actual model inference.

```python
@pytest.fixture
def mock_cellpose_model(monkeypatch):
    """
    Mock Cellpose model to avoid actual inference.

    Returns mocked model that produces fake segmentation.
    """
```

**Usage:**
```python
@pytest.mark.unit
def test_segmentation_logic(mock_cellpose_model, synthetic_3d_volume):
    """Test segmentation logic without actual Cellpose."""
    # Uses mocked model automatically
    result = run_segmentation(synthetic_3d_volume)

    # Verify logic works (not actual segmentation quality)
    assert result.shape == synthetic_3d_volume.shape
    assert result.max() > 0
```

---

#### mock_subprocess

Mocks subprocess calls for testing command execution.

```python
@pytest.fixture
def mock_subprocess(monkeypatch):
    """
    Mock subprocess.run to avoid actual command execution.

    Returns mock that captures called commands.
    """
```

**Usage:**
```python
@pytest.mark.unit
def test_denoise_command(mock_subprocess):
    """Test denoise builds correct command."""
    run_denoise(params)

    # Verify command was built correctly
    assert mock_subprocess.call_count == 1
    args = mock_subprocess.call_args[0][0]
    assert "cellpose" in args
```

---

### GUI Fixtures

#### bfs_app

Provides Streamlit AppTest instance for BFS.py.

```python
@pytest.fixture
def bfs_app():
    """
    Provide Streamlit AppTest instance for BFS.py.

    Returns
    -------
    AppTest
        Streamlit app test instance
    """
```

**Usage:**
```python
@pytest.mark.gui
def test_app_loads(bfs_app):
    """Test Streamlit app loads without errors."""
    bfs_app.run()
    assert not bfs_app.exception
```

---

#### streamlit_server

Starts Streamlit server for Selenium tests.

```python
@pytest.fixture(scope="module")
def streamlit_server():
    """
    Start Streamlit server for browser tests.

    Yields
    ------
    str
        URL of running Streamlit server (http://localhost:8501)

    Note
    ----
    Server is stopped after all tests in module complete.
    """
```

**Usage:**
```python
@pytest.mark.gui
@pytest.mark.slow
def test_browser_interaction(streamlit_server, browser):
    """Test interaction with Streamlit in browser."""
    browser.get(streamlit_server)
    # Interact with page
```

---

#### browser

Provides Selenium WebDriver instance.

```python
@pytest.fixture
def browser():
    """
    Provide Selenium WebDriver instance.

    Yields
    ------
    webdriver.Chrome
        Chrome WebDriver in headless mode

    Note
    ----
    Browser is closed after test completes.
    """
```

**Usage:**
```python
@pytest.mark.gui
@pytest.mark.slow
def test_with_browser(browser, streamlit_server):
    """Test with real browser."""
    browser.get(streamlit_server)

    # Find element
    button = browser.find_element(By.ID, "submit")
    button.click()

    # Verify
    assert "Success" in browser.page_source
```

---

## Fixture Scopes

### Function Scope (Default)

Fixture is created/destroyed for each test function.

```python
@pytest.fixture  # scope="function" is default
def data():
    """Created for each test."""
    return create_data()
```

### Module Scope

Fixture is created once per test module, shared by all tests.

```python
@pytest.fixture(scope="module")
def expensive_data():
    """Created once per module."""
    print("Setup expensive data")
    data = load_large_dataset()
    yield data
    print("Teardown expensive data")
```

### Session Scope

Fixture is created once for entire test session.

```python
@pytest.fixture(scope="session")
def database_connection():
    """Created once for all tests."""
    conn = connect_to_database()
    yield conn
    conn.close()
```

---

## Creating Custom Fixtures

### In Test File

```python
# tests/test_preprocessing/test_crop.py

@pytest.fixture
def crop_parameters():
    """Provide crop-specific parameters."""
    return {
        "crop_enabled": "True",
        "crop_mode": "xy_only",
        "crop_test_mode": "True",
    }

@pytest.mark.unit
def test_crop_with_custom_fixture(crop_parameters):
    """Test using custom fixture."""
    result = validate_crop_params(crop_parameters)
    assert result is True
```

### In conftest.py

Share fixtures across multiple test files:

```python
# tests/test_preprocessing/conftest.py

@pytest.fixture
def preprocessing_output_dir(tmp_path):
    """Create output directory for preprocessing tests."""
    output = tmp_path / "preprocessing"
    output.mkdir()
    (output / "Cropped").mkdir()
    (output / "Denoised").mkdir()
    return output
```

Now available to all tests in `test_preprocessing/`:

```python
# tests/test_preprocessing/test_crop.py

@pytest.mark.integration
def test_crop_output(preprocessing_output_dir):
    """Test crop writes to correct directory."""
    run_crop(project_path=preprocessing_output_dir)
    assert (preprocessing_output_dir / "Cropped").exists()
```

---

## Fixture Composition

Fixtures can use other fixtures:

```python
@pytest.fixture
def synthetic_3d_volume():
    """Create 3D volume."""
    return np.random.rand(10, 128, 128)

@pytest.fixture
def saved_volume_file(tmp_path, synthetic_3d_volume):
    """Save volume to temporary file."""
    file_path = tmp_path / "volume.tif"
    tifffile.imwrite(file_path, synthetic_3d_volume)
    return file_path

@pytest.mark.integration
def test_load_volume(saved_volume_file):
    """Test loading volume from file."""
    # Uses both tmp_path and synthetic_3d_volume indirectly
    data = load_image(saved_volume_file)
    assert data.shape == (10, 128, 128)
```

---

## Parametrized Fixtures

Create fixtures with multiple parameter sets:

```python
@pytest.fixture(params=["xy_only", "all_dimensions"])
def crop_mode(request):
    """Provide different crop modes."""
    return request.param

@pytest.mark.unit
def test_crop_all_modes(crop_mode):
    """Test runs twice: once for each crop mode."""
    result = calculate_crop_coords(shape=(10, 512, 512), mode=crop_mode)
    assert result is not None
```

---

## Fixture Cleanup

### Using yield

```python
@pytest.fixture
def database_connection():
    """Fixture with cleanup."""
    # Setup
    conn = create_connection()
    print("Database connected")

    # Provide to test
    yield conn

    # Cleanup (always runs, even if test fails)
    conn.close()
    print("Database disconnected")
```

### Using finalizer

```python
@pytest.fixture
def resource(request):
    """Fixture with finalizer cleanup."""
    # Setup
    res = allocate_resource()

    # Register cleanup
    def cleanup():
        res.deallocate()
        print("Resource deallocated")

    request.addfinalizer(cleanup)

    return res
```

---

## Fixture Best Practices

### DO:

✅ **Use descriptive names**
```python
@pytest.fixture
def synthetic_4d_timelapse_volume():  # Clear
    pass
```

✅ **Document fixture purpose and returns**
```python
@pytest.fixture
def default_parameters() -> dict:
    """
    Provide default BFS2 parameters.

    Returns
    -------
    dict
        Complete parameter dictionary with sensible defaults
    """
```

✅ **Keep fixtures focused**
```python
@pytest.fixture
def temp_output_dir(tmp_path):
    """Single responsibility: create output directory."""
    output = tmp_path / "output"
    output.mkdir()
    return output
```

✅ **Use appropriate scope**
```python
@pytest.fixture(scope="module")  # Expensive, shared
def large_dataset():
    return load_large_data()

@pytest.fixture  # Cheap, isolated
def small_array():
    return np.zeros((10, 10))
```

### DON'T:

❌ **Create fixtures that do too much**
```python
@pytest.fixture
def everything():  # Too broad
    # Creates data, files, mocks, parameters...
    pass
```

❌ **Use module scope for mutable data**
```python
@pytest.fixture(scope="module")
def shared_list():  # Tests might interfere!
    return []
```

❌ **Forget cleanup**
```python
@pytest.fixture
def temp_file():
    f = create_file()
    return f  # Missing cleanup!
```

❌ **Hardcode paths**
```python
@pytest.fixture
def output_dir():
    return "/tmp/mytest"  # Use tmp_path instead!
```

---

## Finding Available Fixtures

### List all fixtures

```bash
pytest --fixtures
```

### List fixtures in specific file

```bash
pytest tests/test_preprocessing/test_crop.py --fixtures
```

### Search for specific fixture

```bash
pytest --fixtures | grep "synthetic"
```

---

## Examples

### Complete Example: Testing File Processing

```python
import pytest
import numpy as np
from pathlib import Path

# Fixture: Create test data
@pytest.fixture
def test_volume():
    """Create synthetic volume for testing."""
    return np.random.rand(10, 128, 128).astype(np.float32)

# Fixture: Create temporary input file
@pytest.fixture
def input_file(tmp_path, test_volume):
    """Save volume to temporary input file."""
    file_path = tmp_path / "input.tif"
    tifffile.imwrite(file_path, test_volume)
    return file_path

# Fixture: Create output directory
@pytest.fixture
def output_dir(tmp_path):
    """Create temporary output directory."""
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    return out_dir

# Test using all fixtures
@pytest.mark.integration
def test_process_file(input_file, output_dir, test_volume):
    """Test processing file from input to output."""
    # Run processing
    output_file = output_dir / "processed.tif"
    process_image_file(input_file, output_file)

    # Verify output
    assert output_file.exists()

    # Load and verify data
    result = tifffile.imread(output_file)
    assert result.shape == test_volume.shape
```

---

## See Also

- [Writing Tests](writing-tests.md) - How to write tests using fixtures
- [Test Types](test-types.md) - Understanding test categories
- [Examples](examples.md) - Complete test examples with fixtures
