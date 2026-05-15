# Writing Tests

Guidelines for contributing tests to BFS2.

## Table of Contents

- [Getting Started](#getting-started)
- [Test Structure](#test-structure)
- [Naming Conventions](#naming-conventions)
- [Writing Unit Tests](#writing-unit-tests)
- [Writing Integration Tests](#writing-integration-tests)
- [Writing GUI Tests](#writing-gui-tests)
- [Using Fixtures](#using-fixtures)
- [Assertions and Validation](#assertions-and-validation)
- [Mocking and Patching](#mocking-and-patching)
- [Documentation](#documentation)
- [Code Review Checklist](#code-review-checklist)

---

## Getting Started

### Prerequisites

```bash
# Install development dependencies
conda activate BFS
pip install uv  # Fast package installer
uv pip install --system -r install/requirements/requirements-dev.txt

# Install BFS2 in editable mode
uv pip install --system -e .

# Verify setup
pytest --version
```

### Development Workflow

```bash
# 1. Create feature branch
git checkout -b feature/your-feature

# 2. Write code and tests
# ...

# 3. Run tests locally
pytest -m "unit and not slow" -v

# 4. Check coverage
pytest --cov=BFS --cov-report=html

# 5. Format and lint
black BFS/ tests/
ruff check --fix BFS/ tests/

# 6. Commit and push
git add .
git commit -m "Add feature with tests"
git push origin feature/your-feature
```

---

## Test Structure

### Directory Layout

```
tests/
├── conftest.py                    # Shared fixtures
├── __init__.py
│
├── test_preprocessing/            # Preprocessing tests
│   ├── __init__.py
│   ├── test_crop.py              # Unit + integration tests for crop
│   ├── test_denoise.py           # Denoise tests
│   ├── test_black_reference.py   # Black reference tests
│   └── test_z_attenuation.py     # Z-attenuation tests
│
├── test_segmentation/             # Segmentation tests
│   ├── __init__.py
│   └── test_segment.py
│
├── test_tracking/                 # Tracking tests
│   ├── __init__.py
│   └── test_track.py
│
├── test_features/                 # Feature extraction tests
│   ├── __init__.py
│   └── test_extract.py
│
├── test_integration/              # Integration tests
│   ├── __init__.py
│   ├── test_pipeline_e2e.py      # End-to-end pipeline tests
│   └── test_streamlit_logic.py   # Streamlit logic tests
│
├── test_gui/                      # GUI tests
│   ├── __init__.py
│   ├── test_widgets_apptest.py   # AppTest widget tests
│   └── test_workflow_selenium.py # Selenium workflow tests
│
└── data/                          # Test data
    ├── small_3d.tif
    └── small_4d.tif
```

### File Organization

Each test file should mirror the source code structure:

```
BFS/preprocessing/crop.py  →  tests/test_preprocessing/test_crop.py
BFS/segmentation/segment.py  →  tests/test_segmentation/test_segment.py
```

---

## Naming Conventions

### Test Files

```
test_<module_name>.py

Examples:
test_crop.py
test_denoise.py
test_segment.py
```

### Test Functions

```python
def test_<function_name>_<scenario>():
    """Test <what is being tested>."""
    pass
```

**Pattern:** `test_<what>_<condition>_<expected>`

**Examples:**
```python
# Good
def test_parse_timepoint_range_single_returns_list():
    """Test parsing single timepoint returns list."""

def test_calculate_crop_coords_invalid_mode_raises_error():
    """Test invalid crop mode raises ValueError."""

def test_run_segmentation_with_gpu_uses_cuda():
    """Test segmentation uses CUDA when GPU available."""

# Bad
def test_function1():  # Too generic
def test_parse():      # Unclear what's being tested
def test_bug_fix():    # No context
```

### Test Classes (Optional)

Use classes to group related tests:

```python
class TestCropCoordinates:
    """Tests for crop coordinate calculation."""

    def test_xy_only_mode(self):
        """Test XY-only cropping mode."""
        pass

    def test_all_dimensions_mode(self):
        """Test all-dimensions cropping mode."""
        pass

    def test_invalid_mode(self):
        """Test invalid mode raises error."""
        pass
```

---

## Writing Unit Tests

### Basic Structure

```python
import pytest
import numpy as np
from BFS.module import function_to_test

@pytest.mark.unit
def test_function_basic_case():
    """Test function with basic valid input."""
    # Arrange
    input_data = create_test_input()

    # Act
    result = function_to_test(input_data)

    # Assert
    assert result == expected_value
    assert isinstance(result, ExpectedType)
```

### Using Arrange-Act-Assert Pattern

```python
@pytest.mark.unit
def test_parse_channel_string():
    """Test channel string parsing."""
    # Arrange - Set up test data
    channel_string = "0,2,4"
    expected = [0, 2, 4]

    # Act - Call function
    result = parse_channels(channel_string)

    # Assert - Verify results
    assert result == expected
    assert all(isinstance(c, int) for c in result)
```

### Testing Edge Cases

```python
@pytest.mark.unit
class TestTimepo intParsing:
    """Tests for timepoint range parsing."""

    def test_single_timepoint(self):
        """Test single timepoint."""
        assert parse_timepoint_range("5", 100) == [5]

    def test_range(self):
        """Test range of timepoints."""
        assert parse_timepoint_range("0-4", 100) == [0, 1, 2, 3, 4]

    def test_comma_separated(self):
        """Test comma-separated timepoints."""
        assert parse_timepoint_range("1,3,5", 100) == [1, 3, 5]

    def test_mixed_format(self):
        """Test mixed format."""
        assert parse_timepoint_range("0-2,5,8-9", 100) == [0, 1, 2, 5, 8, 9]

    def test_empty_string(self):
        """Test empty string raises error."""
        with pytest.raises(ValueError, match="Empty timepoint string"):
            parse_timepoint_range("", 100)

    def test_negative_timepoint(self):
        """Test negative timepoint raises error."""
        with pytest.raises(ValueError, match="Negative timepoint"):
            parse_timepoint_range("-1", 100)

    def test_out_of_range(self):
        """Test out-of-range timepoint raises error."""
        with pytest.raises(ValueError, match="exceeds maximum"):
            parse_timepoint_range("150", 100)
```

### Parametrized Tests

Use `@pytest.mark.parametrize` for testing multiple inputs:

```python
@pytest.mark.unit
@pytest.mark.parametrize("input_str,max_t,expected", [
    ("5", 100, [5]),
    ("0-4", 100, [0, 1, 2, 3, 4]),
    ("2,5,8", 100, [2, 5, 8]),
    ("0-2,5", 100, [0, 1, 2, 5]),
    ("all", 10, list(range(10))),
])
def test_parse_timepoint_range_valid_inputs(input_str, max_t, expected):
    """Test various valid input formats."""
    result = parse_timepoint_range(input_str, max_t)
    assert result == expected
```

### Testing Exceptions

```python
@pytest.mark.unit
def test_function_raises_value_error():
    """Test function raises ValueError on invalid input."""
    with pytest.raises(ValueError, match="Invalid input"):
        function_to_test("invalid")

@pytest.mark.unit
def test_function_raises_specific_message():
    """Test exact error message."""
    with pytest.raises(ValueError) as exc_info:
        function_to_test("invalid")

    assert "Expected specific message" in str(exc_info.value)
```

### Testing with NumPy Arrays

```python
@pytest.mark.unit
def test_array_processing():
    """Test array processing function."""
    # Create test array
    input_array = np.random.rand(10, 512, 512)

    # Process
    result = process_volume(input_array)

    # Assert shape
    assert result.shape == input_array.shape

    # Assert dtype
    assert result.dtype == np.float32

    # Assert values
    np.testing.assert_array_almost_equal(result, expected)

    # Assert properties
    assert result.min() >= 0
    assert result.max() <= 1
```

---

## Writing Integration Tests

### File I/O Tests

```python
import pytest
from pathlib import Path
from BFS.preprocessing.crop import run_crop

@pytest.mark.integration
def test_crop_reads_and_writes_file(tmp_path, synthetic_4d_volume):
    """Test crop reads input and writes output."""
    # Setup
    input_file = tmp_path / "input.tif"
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    # Write test input
    import tifffile
    tifffile.imwrite(input_file, synthetic_4d_volume)

    # Run crop
    params = {
        "raw_path": str(input_file),
        "project_path": str(output_dir),
        "crop_enabled": "True",
        "crop_mode": "xy_only",
    }
    run_crop(params)

    # Verify output exists
    output_files = list((output_dir / "Cropped").glob("*.tif"))
    assert len(output_files) == 1

    # Verify output is valid
    output_data = tifffile.imread(output_files[0])
    assert output_data.shape[0] == synthetic_4d_volume.shape[0]  # T preserved
    assert output_data.shape[1] == synthetic_4d_volume.shape[1]  # Z preserved
    assert output_data.shape[2] < synthetic_4d_volume.shape[2]   # Y cropped
    assert output_data.shape[3] < synthetic_4d_volume.shape[3]   # X cropped
```

### Pipeline Tests

```python
@pytest.mark.integration
@pytest.mark.slow
def test_pipeline_multiple_steps(tmp_path, synthetic_4d_volume):
    """Test pipeline with multiple processing steps."""
    # Setup
    input_path = tmp_path / "input.tif"
    tifffile.imwrite(input_path, synthetic_4d_volume)

    # Parameters for multi-step pipeline
    params = {
        "raw_path": str(input_path),
        "project_path": str(tmp_path),
        "crop_enabled": "True",
        "crop_mode": "xy_only",
        "seg_enabled": "True",
        "seg_method": "2d",
        "seg_channels": "0",
        "track_enabled": "True",
    }

    # Run pipeline
    from BFS.workflows.run_pipeline import run_pipeline
    run_pipeline(params)

    # Verify each step's output
    assert (tmp_path / "Cropped").exists()
    assert len(list((tmp_path / "Cropped").glob("*.tif"))) > 0

    assert (tmp_path / "SEG").exists()
    assert len(list((tmp_path / "SEG").glob("*.tif"))) > 0

    assert (tmp_path / "TRACK").exists()
    assert len(list((tmp_path / "TRACK").glob("*.tif"))) > 0
```

### Testing Error Propagation

```python
@pytest.mark.integration
def test_pipeline_fails_with_missing_input(tmp_path):
    """Test pipeline fails gracefully with missing input."""
    params = {
        "raw_path": str(tmp_path / "nonexistent.tif"),
        "project_path": str(tmp_path),
        "seg_enabled": "True",
    }

    with pytest.raises(FileNotFoundError):
        run_pipeline(params)
```

---

## Writing GUI Tests

### Streamlit AppTest

```python
import pytest
from streamlit.testing.v1 import AppTest

@pytest.mark.gui
def test_parameter_form_submission():
    """Test parameter form submission updates session state."""
    # Load app
    at = AppTest.from_file("BFS.py")
    at.run()

    # Interact with widgets
    at.text_input("raw_path").set_value("/path/to/data.nd2")
    at.number_input("seg_diameter").set_value(30.0)
    at.checkbox("seg_enabled").check()

    # Submit form
    at.button("Save Parameters").click()
    at.run()

    # Verify session state
    assert at.session_state.raw_path == "/path/to/data.nd2"
    assert at.session_state.seg_diameter == 30.0
    assert at.session_state.seg_enabled is True

    # Verify no errors
    assert not at.exception
    assert len(at.error) == 0
```

### Selenium Tests

```python
import pytest
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

@pytest.mark.gui
@pytest.mark.slow
def test_parameter_workflow_selenium(streamlit_server, browser):
    """Test complete parameter workflow in browser."""
    # Navigate to app
    browser.get(streamlit_server)

    # Wait for page load
    WebDriverWait(browser, 10).until(
        EC.presence_of_element_located((By.TAG_NAME, "input"))
    )

    # Fill form
    raw_path_input = browser.find_element(
        By.CSS_SELECTOR,
        "input[aria-label='raw_path']"
    )
    raw_path_input.clear()
    raw_path_input.send_keys("/path/to/data.nd2")

    # Click button
    save_button = browser.find_element(
        By.XPATH,
        "//button[contains(text(), 'Save Parameters')]"
    )
    save_button.click()

    # Wait for success message
    WebDriverWait(browser, 10).until(
        EC.presence_of_element_located((By.CLASS_NAME, "success"))
    )
```

See [gui-testing.md](gui-testing.md) for more details.

---

## Using Fixtures

### Shared Fixtures (conftest.py)

```python
# tests/conftest.py
import pytest
import numpy as np
from pathlib import Path

@pytest.fixture
def synthetic_3d_volume():
    """Create synthetic 3D volume for testing."""
    return np.random.randint(0, 255, size=(10, 128, 128), dtype=np.uint8)

@pytest.fixture
def tmp_output_dir(tmp_path):
    """Create temporary output directory structure."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "Cropped").mkdir()
    (output_dir / "SEG").mkdir()
    return output_dir
```

### Using Fixtures in Tests

```python
@pytest.mark.unit
def test_with_synthetic_data(synthetic_3d_volume):
    """Test using shared fixture."""
    assert synthetic_3d_volume.shape == (10, 128, 128)
    result = process_volume(synthetic_3d_volume)
    assert result.shape == synthetic_3d_volume.shape

@pytest.mark.integration
def test_with_temp_directory(tmp_output_dir):
    """Test using shared fixture."""
    assert tmp_output_dir.exists()
    assert (tmp_output_dir / "Cropped").exists()
```

### Custom Fixtures

```python
# In test file
@pytest.fixture
def mock_cellpose_model(monkeypatch):
    """Mock Cellpose model for testing."""
    class MockModel:
        def eval(self, *args, **kwargs):
            # Return fake segmentation
            return np.ones((10, 128, 128), dtype=np.uint16), None, None

    def mock_cellpose(*args, **kwargs):
        return MockModel()

    monkeypatch.setattr("cellpose.models.Cellpose", mock_cellpose)

@pytest.mark.unit
def test_with_mock_model(mock_cellpose_model, synthetic_3d_volume):
    """Test using mocked Cellpose model."""
    from BFS.segmentation.segment import run_segmentation
    # Test without actual Cellpose execution
```

See [test-fixtures.md](test-fixtures.md) for complete fixture reference.

---

## Assertions and Validation

### Basic Assertions

```python
# Equality
assert result == expected
assert result != unexpected

# Type checking
assert isinstance(result, list)
assert isinstance(value, (int, float))

# Membership
assert item in collection
assert key in dictionary

# Boolean
assert condition is True
assert condition is False
assert value is None
```

### NumPy Array Assertions

```python
import numpy as np

# Array equality
np.testing.assert_array_equal(result, expected)

# Array equality with tolerance
np.testing.assert_array_almost_equal(result, expected, decimal=5)

# Array properties
assert result.shape == (10, 512, 512)
assert result.dtype == np.uint16
assert result.min() >= 0
assert result.max() <= 65535
```

### File and Path Assertions

```python
from pathlib import Path

# Existence
assert path.exists()
assert not path.exists()

# Type
assert path.is_file()
assert path.is_dir()

# Properties
assert path.suffix == ".tif"
assert path.stat().st_size > 1000  # File not empty
```

### Custom Assertions

```python
def assert_valid_segmentation_mask(mask):
    """Assert mask is valid segmentation."""
    assert isinstance(mask, np.ndarray)
    assert mask.ndim in (2, 3, 4)  # 2D, 3D, or 4D
    assert mask.dtype in (np.uint8, np.uint16, np.uint32)
    assert mask.min() == 0  # Background is 0
    assert mask.max() > 0   # At least one cell

# Use in tests
def test_segmentation_output(synthetic_3d_volume):
    """Test segmentation produces valid mask."""
    mask = segment_volume(synthetic_3d_volume)
    assert_valid_segmentation_mask(mask)
```

---

## Mocking and Patching

### Using unittest.mock

```python
from unittest.mock import Mock, patch, MagicMock

@pytest.mark.unit
def test_with_mock():
    """Test using mock object."""
    # Create mock
    mock_func = Mock(return_value=42)

    # Use mock
    result = mock_func("arg")

    # Verify
    assert result == 42
    mock_func.assert_called_once_with("arg")
```

### Patching Functions

```python
@pytest.mark.unit
@patch('BFS.preprocessing.denoise.subprocess.run')
def test_denoise_command_execution(mock_subprocess):
    """Test denoise executes correct command."""
    # Configure mock
    mock_subprocess.return_value = Mock(returncode=0)

    # Run function that calls subprocess
    run_denoise(params)

    # Verify subprocess was called correctly
    mock_subprocess.assert_called_once()
    args = mock_subprocess.call_args[0][0]
    assert "python" in args
    assert "-m" in args
    assert "cellpose" in args
```

### Monkeypatching with pytest

```python
@pytest.mark.unit
def test_with_monkeypatch(monkeypatch):
    """Test using pytest monkeypatch."""
    # Patch environment variable
    monkeypatch.setenv("BFS2_DATA_PATH", "/test/path")

    # Patch function
    monkeypatch.setattr(
        "BFS.utils.io.load_image",
        lambda path: np.zeros((10, 128, 128))
    )

    # Run test
    result = function_that_uses_patched_items()
    assert result is not None
```

---

## Documentation

### Docstring Format

```python
@pytest.mark.unit
def test_function_with_good_docstring():
    """
    Test that function handles edge case correctly.

    This test verifies that the function:
    1. Accepts input in the correct format
    2. Processes it according to specification
    3. Returns output in expected format

    Related to issue #123.
    """
    # Test implementation
    pass
```

### Inline Comments

```python
@pytest.mark.integration
def test_complex_workflow():
    """Test complex workflow with multiple steps."""
    # Arrange: Set up test data and parameters
    input_data = create_test_volume()
    params = create_test_parameters()

    # Act: Run first processing step
    intermediate = step_1(input_data, params)

    # Assert: Verify intermediate result is valid
    assert intermediate.shape[0] > 0

    # Act: Run second processing step
    final = step_2(intermediate, params)

    # Assert: Verify final result
    assert final.max() > 0
    assert_valid_output(final)
```

---

## Code Review Checklist

Before submitting tests for review:

### Functionality
- [ ] Tests cover the feature/bug fix
- [ ] Tests cover edge cases
- [ ] Tests cover error conditions
- [ ] Tests are deterministic (no random failures)

### Organization
- [ ] Tests are in correct directory
- [ ] Test file name matches source file
- [ ] Test names are descriptive
- [ ] Related tests are grouped

### Markers
- [ ] Appropriate markers applied (`@pytest.mark.unit`, etc.)
- [ ] GPU tests marked with `@pytest.mark.gpu`
- [ ] Slow tests marked with `@pytest.mark.slow`

### Quality
- [ ] Tests are independent (no dependencies between tests)
- [ ] Tests use fixtures appropriately
- [ ] No hardcoded paths
- [ ] Temporary files cleaned up
- [ ] Tests run successfully locally

### Documentation
- [ ] Docstrings present and descriptive
- [ ] Complex logic has inline comments
- [ ] Related issues referenced

### Coverage
- [ ] New code has >80% coverage
- [ ] Coverage report reviewed

### Performance
- [ ] Unit tests complete in <1 second
- [ ] Integration tests complete in <5 seconds
- [ ] Slow tests marked appropriately

---

## Examples

See [examples.md](examples.md) for complete test examples and templates.

---

## Getting Help

- Review existing tests in `tests/` directory
- Check [test-types.md](test-types.md) for marker guidelines
- See [test-fixtures.md](test-fixtures.md) for fixture reference
- Ask in [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)
