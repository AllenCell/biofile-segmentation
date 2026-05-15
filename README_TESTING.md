# BFS2 Testing Guide

This document describes how to run and write tests for the BFS2 project.

## Quick Start

### Install Test Dependencies

```bash
# Install uv for fast package management
pip install uv

# Install pytest and coverage tools
uv pip install --system pytest pytest-cov pytest-xdist pytest-timeout

# Or install all development dependencies
uv pip install --system -r requirements.txt
```

### Run Tests

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=bfs2 --cov-report=html

# Run in parallel (faster)
pytest -n auto

# Run only unit tests (fast)
pytest -m unit

# Run specific module
pytest tests/test_preprocessing/

# Run verbose with detailed output
pytest -v -s
```

## Test Organization

```
tests/
├── conftest.py                      # Shared fixtures and utilities
├── fixtures/
│   └── generate_test_data.py       # Synthetic data generation
├── data/
│   ├── synthetic/                   # Generated test data (<50MB)
│   └── expected_outputs/            # Known-good outputs
├── test_preprocessing/              # Preprocessing module tests
│   ├── test_denoise.py
│   ├── test_crop.py
│   ├── test_black_reference.py
│   └── test_z_attenuation.py
├── test_segmentation/               # Segmentation tests
│   ├── test_basic.py
│   ├── test_roi_detection.py
│   └── test_orchestrator.py
├── test_tracking/                   # Tracking tests
│   └── test_nucleus_tracker.py
├── test_features/                   # Feature extraction tests
│   └── test_image_utils.py
├── test_visualization/              # Visualization tests
│   ├── test_dask_loaders.py
│   ├── test_napari_viewer.py
│   ├── test_track_coloring.py
│   └── test_widgets.py
└── integration/                     # Integration tests
    ├── test_pipeline_e2e.py
    └── test_streamlit_logic.py
```

## Test Markers

Tests are organized using pytest markers:

- `@pytest.mark.unit` - Fast unit tests, no external dependencies
- `@pytest.mark.integration` - Integration tests, may use files/processes
- `@pytest.mark.gpu` - Requires GPU/CuPy (skipped if not available)
- `@pytest.mark.slow` - Tests taking >5 seconds
- `@pytest.mark.gui` - Tests for Napari/Streamlit components
- `@pytest.mark.requires_cellpose` - Needs Cellpose models
- `@pytest.mark.requires_data` - Needs sample data files

### Running Tests by Marker

```bash
# Run only fast unit tests
pytest -m unit

# Run integration tests only
pytest -m integration

# Skip slow tests
pytest -m "not slow"

# Skip GPU tests (for CI/CD without GPU)
pytest -m "not gpu"

# Run specific combination
pytest -m "unit and not slow"
```

## Writing Tests

### Basic Test Example

```python
import pytest
import numpy as np

@pytest.mark.unit
def test_basic_function():
    """Test a simple function."""
    result = my_function(input_data)
    assert result == expected_output
```

### Using Fixtures

```python
@pytest.mark.unit
def test_with_fixtures(synthetic_3d_volume, temp_output_dir):
    """Test using shared fixtures from conftest.py."""
    # synthetic_3d_volume is a pre-generated numpy array
    # temp_output_dir is a temporary directory (auto-cleaned)

    assert synthetic_3d_volume.shape == (10, 100, 100)
    output_file = temp_output_dir / "result.tif"
    # ... test code ...
```

### Available Fixtures

From `tests/conftest.py`:

**Synthetic Data:**
- `synthetic_3d_volume` - 3D array (10, 100, 100)
- `synthetic_4d_volume` - 4D array (10, 2, 100, 100) with channels
- `synthetic_nuclei_mask` - Labeled mask with 2 nuclei
- `synthetic_time_series` - 5-timepoint series
- `synthetic_nuclei_series` - Moving nuclei with images and masks

**File System:**
- `temp_output_dir` - Temporary directory (auto-cleaned)
- `temp_tiff_file` - Temporary TIFF file with synthetic data
- `temp_tiff_series` - Time series as separate TIFF files
- `test_data_dir` - Path to `tests/data/`

**Parameters:**
- `sample_parameters` - Full BFS2 parameter dictionary
- `minimal_parameters` - Minimal test parameters

**GPU:**
- `gpu_available` - Boolean, True if CuPy/GPU works
- `skip_if_no_gpu` - Auto-skip test if no GPU

### Testing GPU Functions

```python
@pytest.mark.gpu
def test_gpu_function(skip_if_no_gpu):
    """Test requiring GPU."""
    import cupy as cp

    # Test will be skipped if GPU not available
    result = my_gpu_function(data)
    assert result.shape == expected_shape
```

### Testing with Files

```python
@pytest.mark.unit
def test_file_processing(temp_output_dir):
    """Test file I/O."""
    input_file = temp_output_dir / "input.tif"
    output_file = temp_output_dir / "output.tif"

    # Create test file
    tifffile.imwrite(input_file, test_data)

    # Run function
    process_file(input_file, output_file)

    # Verify output
    assert output_file.exists()
    result = tifffile.imread(output_file)
    assert result.shape == expected_shape
```

### Integration Test Example

```python
@pytest.mark.integration
def test_full_pipeline(temp_output_dir, sample_parameters):
    """Test end-to-end pipeline."""
    # This test may take longer and use real file I/O

    output = run_full_pipeline(
        input_dir=test_data_dir,
        output_dir=temp_output_dir,
        params=sample_parameters
    )

    # Verify outputs exist
    assert (temp_output_dir / "segmentation").exists()
    assert (temp_output_dir / "tracking").exists()
```

## Test Data

### Synthetic Data (In-Memory)

For unit tests, use fixtures that generate data in-memory:

```python
def test_with_synthetic(synthetic_3d_volume):
    # Fast, no file I/O
    result = process_volume(synthetic_3d_volume)
    assert result.shape == synthetic_3d_volume.shape
```

### Generated Test Files

Generate small test files for integration tests:

```bash
# Generate test data (run once)
python tests/fixtures/generate_test_data.py
```

This creates:
- `tests/data/synthetic/simple_3d_stack.tif` (256×256×20, ~2.6MB)
- `tests/data/synthetic/small_3d_stack.tif` (128×128×10, ~640KB)
- `tests/data/synthetic/time_series_T*.tif` (5 timepoints)
- `tests/data/synthetic/multichannel_stack.tif` (2 channels)

**Note:** Test data is gitignored to keep repo size small. Regenerate when needed.

## Continuous Integration

Tests run automatically on GitHub Actions for every push/PR:

- **Unit tests**: Run on all commits
- **Integration tests**: Run on PR to main
- **Coverage**: Reported to codecov.io
- **GPU tests**: Skipped (no GPU on CI)

See `.github/workflows/test.yml` for configuration.

## Coverage Reports

### Generate Coverage Report

```bash
# HTML report (opens in browser)
pytest --cov=bfs2 --cov-report=html
open htmlcov/index.html  # macOS/Linux
start htmlcov/index.html  # Windows

# Terminal report
pytest --cov=bfs2 --cov-report=term-missing

# XML report (for CI/CD)
pytest --cov=bfs2 --cov-report=xml
```

### Coverage Goals

- **Core modules** (preprocessing, segmentation, tracking, features): 80%+
- **Utilities** (io, config, visualization): 60%+
- **Scripts**: 40%+
- **Overall**: 70%+

## Debugging Failed Tests

### Run Single Test with Verbose Output

```bash
pytest tests/test_preprocessing/test_denoise.py::test_specific_function -v -s
```

### Use pytest Debugger

```python
def test_something():
    result = complex_function()
    import pdb; pdb.set_trace()  # Breakpoint
    assert result == expected
```

Or use pytest's built-in debugger:

```bash
pytest --pdb  # Drop into debugger on failure
pytest --trace  # Start debugger at beginning of test
```

### Print Debug Output

```bash
# Show print statements
pytest -s

# Show logging output
pytest --log-cli-level=DEBUG
```

## Best Practices

### 1. Test Independence

Tests should not depend on each other:

```python
# Good - each test is independent
def test_function_a():
    assert function_a() == expected

def test_function_b():
    assert function_b() == expected

# Bad - test_b depends on test_a
def test_a():
    global result
    result = function_a()

def test_b():
    assert result == expected  # Fails if test_a skipped
```

### 2. Use Fixtures for Setup

```python
# Good - use fixture
@pytest.fixture
def setup_data():
    return create_test_data()

def test_with_fixture(setup_data):
    assert process(setup_data) == expected

# Bad - setup in each test
def test_without_fixture():
    data = create_test_data()
    assert process(data) == expected
```

### 3. Test One Thing

```python
# Good - focused test
def test_volume_shape():
    result = create_volume()
    assert result.shape == (10, 100, 100)

def test_volume_dtype():
    result = create_volume()
    assert result.dtype == np.uint16

# Bad - testing multiple things
def test_volume():
    result = create_volume()
    assert result.shape == (10, 100, 100)  # If this fails, we never test dtype
    assert result.dtype == np.uint16
    assert result.max() < 1000
```

### 4. Descriptive Test Names

```python
# Good
def test_denoise_preserves_shape():
    ...

def test_denoise_raises_error_for_invalid_input():
    ...

# Bad
def test_denoise():
    ...

def test_1():
    ...
```

### 5. Test Edge Cases

```python
def test_function_with_empty_input():
    assert function([]) == []

def test_function_with_single_element():
    assert function([1]) == [1]

def test_function_with_none():
    with pytest.raises(ValueError):
        function(None)

def test_function_with_large_input():
    large_input = np.random.rand(10000, 10000)
    result = function(large_input)
    assert result.shape == large_input.shape
```

## Troubleshooting

### Import Errors

```bash
# Make sure BFS2 package is importable
python -c "import bfs2; print(bfs2.__file__)"

# If not found, install in development mode
uv pip install --system -e .
```

### Fixture Not Found

```bash
# Check fixture is defined in conftest.py
pytest --fixtures  # List all available fixtures
```

### Slow Tests

```bash
# Profile test execution time
pytest --durations=10  # Show 10 slowest tests

# Run in parallel
pytest -n auto

# Skip slow tests during development
pytest -m "not slow"
```

### GPU Tests Failing

```bash
# Check if GPU is available
python -c "import cupy as cp; print(cp.cuda.Device())"

# Skip GPU tests
pytest -m "not gpu"
```

## Additional Resources

- [pytest documentation](https://docs.pytest.org/)
- [pytest-cov documentation](https://pytest-cov.readthedocs.io/)
- [Testing Best Practices](https://docs.python-guide.org/writing/tests/)

## Questions?

For testing questions or issues:
- Check existing tests in `tests/` for examples
- See test fixtures in `tests/conftest.py`
- Open an issue on GitHub

---

**Last Updated:** 2025-11-01
