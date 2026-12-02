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
conda activate bfs2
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
pytest --cov=bfs2 --cov-report=html

# 5. Format and lint
ruff format bfs2/ tests/
ruff check --fix bfs2/ tests/

# 6. Commit and push
git add .
git commit -m "Add feature with tests"
git push origin feature/your-feature
```

---

## Test Structure

### Directory Layout

`tests/` mixes per-package subdirectories with a large number of top-level
`test_*.py` modules (CLI, installer, plugins, I/O readers, workflow hygiene).
The subdirectories are where new stage tests normally go:

```
tests/
├── conftest.py                    # Shared fixtures (see test-fixtures.md)
├── __init__.py
├── fixtures/generate_test_data.py # Helper for generating synthetic inputs
│
├── test_preprocessing/            # Crop, denoise, black reference, alignment
│   ├── conftest.py
│   ├── test_crop.py
│   ├── test_denoise.py
│   └── test_black_reference.py
│
├── test_segmentation/             # Cellpose wrapper, orchestrator, merge logic
├── test_tracking/                 # Cost functions, matching, mitosis, GEFF export
├── test_features/                 # Measurement pipeline, cp_measure wrapper
├── test_classification/           # Annotation + classifier tests
├── test_postprocessing/           # OME-Zarr conversion, nvCOMP codec
├── test_visualization/            # Napari / Qt widget tests
├── test_ui/                       # Streamlit UI tests (see gui-testing.md)
├── test_io_modules/               # Readers and metadata extraction
├── test_config/  test_types/  test_utils/  test_tools/
│
└── test_integration/              # Multi-stage workflows
    ├── test_pipeline_e2e.py
    └── test_end_to_end_workflows.py
```

Some of these packages carry an `__init__.py` and some do not — both are
collected. If you add one, follow whatever the directory already does.

There is no `tests/data/` directory: tests generate their inputs from the
synthetic fixtures in `tests/conftest.py` instead of reading checked-in images.

### File Organization

Each test file should mirror the source code structure:

```
bfs2/preprocessing/crop.py       →  tests/test_preprocessing/test_crop.py
bfs2/segmentation/orchestrator.py →  tests/test_segmentation/test_seg_orchestrator.py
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

```text
def test_<function_name>_<scenario>():
    """Test <what is being tested>."""
    pass
```

**Pattern:** `test_<what>_<condition>_<expected>`

**Examples:**
```python
# Good
def test_parse_timepoint_range_single_returns_tuple():
    """Test parsing single timepoint returns (tp, tp)."""

def test_parse_timepoint_range_zero_based_raises_error():
    """Test a 0-based range raises ValueError."""

def test_apply_crop_to_volume_preserves_dtype():
    """Test cropping does not change the volume dtype."""

# Bad
def test_function1(): ...  # Too generic
def test_parse(): ...      # Unclear what's being tested
def test_bug_fix(): ...    # No context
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

The skeleton below is a template -- `your_module` and `function_to_test` are
placeholders, not real imports. Every other Python example on this page is real
code you can run.

```python
import pytest
import numpy as np
from bfs2.your_module import function_to_test  # placeholder: the code under test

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
    from bfs2.features.batch_processor import parse_channels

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

`bfs2.preprocessing.denoise.parse_timepoint_range` takes a single argument and
returns a **1-based inclusive** `(start, end)` tuple, `None` for an empty
selection, or raises `ValueError`. It is a good shape to copy for edge-case
coverage (the real tests live in `tests/test_preprocessing/test_denoise.py`):

```python
from bfs2.preprocessing.denoise import parse_timepoint_range

@pytest.mark.unit
class TestTimepointRangeParsing:
    """Tests for timepoint range parsing."""

    def test_single_timepoint(self):
        """Test a single timepoint becomes a degenerate range."""
        assert parse_timepoint_range("5") == (5, 5)

    def test_range(self):
        """Test a hyphenated range."""
        assert parse_timepoint_range("1-10") == (1, 10)

    def test_contiguous_list(self):
        """Test a contiguous list collapses to its endpoints."""
        assert parse_timepoint_range([1, 2]) == (1, 2)
        assert parse_timepoint_range("[6, 7]") == (6, 7)

    def test_empty_selection(self):
        """Test empty inputs return None rather than raising."""
        assert parse_timepoint_range("") is None
        assert parse_timepoint_range(None) is None

    def test_zero_based_range_raises(self):
        """Test a 0-based range is rejected."""
        with pytest.raises(ValueError, match="1-based"):
            parse_timepoint_range("0-4")

    def test_non_contiguous_list_raises(self):
        """Test a gap in a list selection is rejected."""
        with pytest.raises(ValueError, match="Non-contiguous"):
            parse_timepoint_range([1, 3])
```

### Parametrized Tests

Use `@pytest.mark.parametrize` for testing multiple inputs:

```python
@pytest.mark.unit
@pytest.mark.parametrize("value,expected", [
    ("5", (5, 5)),
    ("1-10", (1, 10)),
    ((3, 4, 5), (3, 5)),
    ("[6, 7]", (6, 7)),
    ("", None),
    (None, None),
])
def test_parse_timepoint_range_valid_inputs(value, expected):
    """Test various valid input formats."""
    assert parse_timepoint_range(value) == expected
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
import numpy as np
import pytest
import tifffile

from bfs2.preprocessing.black_reference import subtract_black_reference

@pytest.mark.integration
def test_black_reference_round_trips_through_a_tiff(temp_output_dir):
    """Test the corrected stack survives a write/read round trip."""
    raw_stack = np.full((10, 100, 100), 1000, dtype=np.uint16)
    br_image = np.full((100, 100), 100, dtype=np.uint16)

    corrected = subtract_black_reference(raw_stack, br_image)

    output_file = temp_output_dir / "br_subtracted.tif"
    tifffile.imwrite(str(output_file), corrected)

    loaded = tifffile.imread(str(output_file))
    np.testing.assert_array_equal(loaded, corrected)
    assert loaded.dtype == raw_stack.dtype
```

### Chained-Stage Tests

Chain the real stage functions rather than a single "run everything" entry
point — that is how `tests/test_integration/test_pipeline_e2e.py` is written:

```python
from unittest.mock import patch
@pytest.mark.integration
def test_preprocessing_chain_crop(synthetic_3d_volume):
    """Test crop coordinate detection feeds the crop application."""
    from bfs2.preprocessing.crop import apply_crop_to_volume, calculate_test_crop_coords

    z, y, x = synthetic_3d_volume.shape[-3:]
    mock_roi = (int(z * 0.1), int(z * 0.9), int(y * 0.1), int(y * 0.9), int(x * 0.1), int(x * 0.9))
    # Pin ROI detection, exactly as tests/test_preprocessing/test_crop.py does.
    # Do NOT wrap this in try/except: a detector failure is a real failure.
    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        result = calculate_test_crop_coords(
        volume=synthetic_3d_volume, crop_percentage=25, crop_xy_only=True
    )

    crop_coords, _orig_dims, _crop_dims = result
    assert len(crop_coords) == 6

    cropped = apply_crop_to_volume(synthetic_3d_volume, crop_coords)
    assert cropped.shape[1] < synthetic_3d_volume.shape[1]  # Y shrank
    assert cropped.shape[2] < synthetic_3d_volume.shape[2]  # X shrank
    assert cropped.dtype == synthetic_3d_volume.dtype
```

The typed whole-pipeline entry point is `bfs2.api.run_pipeline(request)`, which
takes a `PipelineRequest` (not a params dict) and returns a `PipelineResult`.
It runs real segmentation, so it is not a unit-test target — exercise the stage
functions directly and reserve `run_pipeline` for manual/GPU runs.

### Testing Error Propagation

Assert that a bad input *raises* rather than being swallowed into a default —
a silently-degraded run is far harder to notice than a failed one:

```python
@pytest.mark.unit
def test_unparseable_timepoint_selection_raises():
    """Test an unparseable selection raises instead of returning None."""
    from bfs2.preprocessing.denoise import parse_timepoint_range

    with pytest.raises(ValueError):
        parse_timepoint_range("abc")
```

---

## Writing GUI Tests

### Streamlit AppTest

Drive a **single page render function** with `AppTest.from_string`, seeding
`session_state` yourself. Do not load `BFS.py`: it is the multi-page launcher,
so its home page carries almost none of the widgets you want to assert on.

```python
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

@pytest.mark.integration
def test_examples_page_renders_every_guide(tmp_path):
    """Test the Learn & Examples page lists its guides without errors."""
    at = AppTest.from_string(
        "from bfs2.ui.streamlit_app.examples import render_examples_page\n"
        "render_examples_page()"
    )
    at.session_state["params"] = {"voxel_xy_um": "0.1625"}
    at.session_state["project_root"] = str(tmp_path)
    at.run()

    assert not at.exception
    assert at.subheader  # one per guide card
```

### Unit-Testing UI Helpers

Most UI tests in `tests/test_ui/` never start Streamlit at all — they import
the helper directly and patch what it reads:

```python
import pytest

pytest.importorskip("streamlit")
from bfs2.ui.streamlit_app import stage_jobs

@pytest.mark.unit
def test_completion_hook_runs_once(tmp_path):
    """Test a finished job's completion hook is applied exactly once."""
    job = make_finished_job(tmp_path, stage="tracking")
    assert stage_jobs.apply_completion(job) is True
    assert stage_jobs.apply_completion(job) is False
```

`pytest.importorskip("streamlit")` is required at module scope: the UI page
modules import Streamlit at import time, and CI installs it but other
environments may not.

See [gui-testing.md](gui-testing.md) for more details.

---

## Using Fixtures

### Shared Fixtures (conftest.py)

`tests/conftest.py` provides the shared synthetic data and directory fixtures.
Two of them, as actually defined:

These already exist in `tests/conftest.py` -- request them by name, do not
redefine them. Signatures and what they hand you:

```text
synthetic_3d_volume() -> np.ndarray
    (Z, Y, X) = (20, 100, 100), uint16, seeded, with a bright central blob.

temp_output_dir() -> Path
    An empty tempfile.TemporaryDirectory. Takes no arguments and creates no
    subdirectories; it is removed when the test ends.
```

See [test-fixtures.md](test-fixtures.md) for the full catalogue with bodies.

### Using Fixtures in Tests

```python
@pytest.mark.unit
def test_with_synthetic_data(synthetic_3d_volume):
    """Test using shared fixture."""
    assert synthetic_3d_volume.shape == (20, 100, 100)
    assert synthetic_3d_volume.dtype == np.uint16

@pytest.mark.integration
def test_with_temp_directory(temp_output_dir):
    """Test using shared fixture."""
    assert temp_output_dir.exists()
    # temp_output_dir starts EMPTY -- create any layout the test needs.
    (temp_output_dir / "preprocessed").mkdir()
```

### Custom Fixtures

`bfs2/segmentation/orchestrator.py` constructs models as
`models.CellposeModel(...)`, so patching the attribute on `cellpose.models`
reaches it. Cellpose 4 has no `Cellpose` class — only `CellposeModel`:

```python
# In test file
@pytest.fixture
def mock_cellpose_model(monkeypatch):
    """Mock Cellpose model for testing."""
    class MockModel:
        pretrained_model = "cpsam"

        def eval(self, *args, **kwargs):
            # Return fake segmentation
            return np.ones((20, 100, 100), dtype=np.uint16), None, None

    monkeypatch.setattr("cellpose.models.CellposeModel", lambda *a, **k: MockModel())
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
@patch('bfs2.preprocessing.denoise.subprocess.run')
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

    # Patch an attribute where the CONSUMER looks it up, not where it is defined
    monkeypatch.setattr(
        "bfs2.preprocessing.denoise.subprocess.run",
        lambda *a, **k: Mock(returncode=0)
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
- [ ] New code is covered (Codecov's patch target is 50%; the project status tracks the base commit with a 2% threshold -- see `.codecov.yml`)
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
