# Test Fixtures Reference

Reference for the shared test fixtures defined in `tests/conftest.py`.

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

The authoritative list is `tests/conftest.py` — this page mirrors it. Run
`pytest --fixtures` to see it alongside pytest's own built-ins.

---

## Available Fixtures

Every fixture below is function-scoped unless stated otherwise.

### Synthetic Data Fixtures

#### synthetic_3d_volume

```python
@pytest.fixture
def synthetic_3d_volume() -> np.ndarray:
    """3D volume (Z, Y, X) of shape (20, 100, 100), dtype uint16.

    Background is uniform noise in [50, 150). A bright blob (~5000-6000)
    centred at (z=10, y=50, x=50) makes ROI detection meaningful.
    Seeded with np.random.seed(42), so it is deterministic.
    """
```

**Usage:**
```python
@pytest.mark.unit
def test_volume_properties(synthetic_3d_volume):
    """Test the fixture's shape and dtype."""
    assert synthetic_3d_volume.shape == (20, 100, 100)
    assert synthetic_3d_volume.dtype == np.uint16
    assert synthetic_3d_volume.max() > 1000  # the blob
```

---

#### synthetic_4d_volume

```python
@pytest.fixture
def synthetic_4d_volume() -> np.ndarray:
    """4D volume in (Z, C, Y, X) order, shape (20, 2, 100, 100), uint16.

    NOT a time series -- the second axis is CHANNEL. Both channels carry the
    same bright central blob. Use synthetic_time_series for (T, Z, Y, X).
    """
```

**Usage:**
```python
@pytest.mark.unit
def test_channel_split(synthetic_4d_volume):
    """Test per-channel extraction from a (Z, C, Y, X) stack."""
    assert synthetic_4d_volume.shape == (20, 2, 100, 100)
    nuclei = synthetic_4d_volume[:, 0]
    assert nuclei.shape == (20, 100, 100)
```

---

#### synthetic_nuclei_mask

```python
@pytest.fixture
def synthetic_nuclei_mask() -> np.ndarray:
    """Labeled mask (Z, Y, X) of shape (10, 100, 100), uint16.

    Exactly two cuboidal labels: 1 at z 3:7, y 25:45, x 25:45 and
    2 at z 3:7, y 55:75, x 55:75. Everything else is 0.
    """
```

**Usage:**
```python
@pytest.mark.unit
def test_label_count(synthetic_nuclei_mask):
    """Test the mask carries exactly two objects."""
    assert set(np.unique(synthetic_nuclei_mask)) == {0, 1, 2}
```

---

#### synthetic_time_series

```python
@pytest.fixture
def synthetic_time_series() -> np.ndarray:
    """Intensity time series (T, Z, Y, X) of shape (5, 10, 100, 100), uint16.

    Noise only -- no objects. Each timepoint's intensity range is shifted by
    20 counts, so the timepoints are distinguishable. Seeded.
    """
```

**Usage:**
```python
@pytest.mark.unit
def test_per_timepoint_iteration(synthetic_time_series):
    """Test iterating a (T, Z, Y, X) stack."""
    assert synthetic_time_series.shape == (5, 10, 100, 100)
    for frame in synthetic_time_series:
        assert frame.shape == (10, 100, 100)
```

---

#### synthetic_nuclei_series

```python
@pytest.fixture
def synthetic_nuclei_series() -> tuple[np.ndarray, np.ndarray]:
    """(images, masks), both (T, Z, Y, X) of shape (3, 10, 100, 100), uint16.

    Two labeled nuclei across 3 timepoints: label 1 moves +10 px in x per
    timepoint, label 2 stays put. The matching image has +500 counts wherever
    a nucleus is. This is the tracking fixture.
    """
```

**Usage:**
```python
@pytest.mark.unit
def test_tracking_input(synthetic_nuclei_series):
    """Test the series unpacks into matching image and mask stacks."""
    images, masks = synthetic_nuclei_series
    assert images.shape == masks.shape == (3, 10, 100, 100)
```

---

### File System Fixtures

#### tmp_path

Built-in pytest fixture providing a per-test temporary directory (a `Path`,
cleaned up automatically). Prefer it for anything you lay out yourself.

**Usage:**
```python
@pytest.mark.integration
def test_file_output(tmp_path):
    """Test file output to temporary directory."""
    output_file = tmp_path / "output.tif"
    tifffile.imwrite(output_file, data)
    assert output_file.exists()
```

---

#### temp_output_dir

```python
@pytest.fixture
def temp_output_dir():
    """Yield a Path to an EMPTY tempfile.TemporaryDirectory.

    Takes no arguments and creates no subdirectories -- it does not mirror the
    BFS2 project layout. Create whatever the test needs.
    """
```

**Usage:**
```python
@pytest.mark.integration
def test_writes_into_the_temp_dir(temp_output_dir):
    """Test the stage creates its own output folder."""
    out = temp_output_dir / "preprocessed"
    out.mkdir()
    assert out.exists()
```

---

#### temp_tiff_file

```python
@pytest.fixture
def temp_tiff_file(temp_output_dir, synthetic_3d_volume) -> Path:
    """Write synthetic_3d_volume to <temp_output_dir>/test_volume.tif.

    Returns the Path to that file.
    """
```

**Usage:**
```python
@pytest.mark.integration
def test_reads_a_tiff(temp_tiff_file):
    """Test reading the fixture TIFF back."""
    data = tifffile.imread(temp_tiff_file)
    assert data.shape == (20, 100, 100)
```

---

#### temp_tiff_series

```python
@pytest.fixture
def temp_tiff_series(temp_output_dir, synthetic_time_series) -> list[Path]:
    """Write each timepoint of synthetic_time_series to its own TIFF.

    Files are named test_T000.tif .. test_T004.tif in temp_output_dir.
    Returns the list of 5 Paths, in timepoint order.
    """
```

**Usage:**
```python
@pytest.mark.integration
def test_discovers_every_timepoint(temp_tiff_series):
    """Test a folder scan finds all five timepoints."""
    assert len(temp_tiff_series) == 5
    assert temp_tiff_series[0].name == "test_T000.tif"
```

---

#### test_data_dir

```python
@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    """Return Path(tests/data)."""
```

**That directory does not exist in the repository.** The fixture returns the
path unconditionally without creating or checking it, so a test that uses it
must create the directory itself or skip when it is missing. New tests should
generate their inputs from the synthetic fixtures instead.

---

### Parameter Fixtures

#### sample_parameters

```python
@pytest.fixture
def sample_parameters() -> dict[str, Any]:
    """Representative BFS2 parameters, with NATIVE Python types.

    Not the full default set and not CSV-shaped (the CSV stores strings).
    Keys cover tracking (track_max_distance, track_z_scale, track_gap_frames,
    track_min_track_length), segmentation (seg_flow_threshold,
    seg_cellprob_threshold, seg_min_size, anisotropy_ratio), cropping
    (crop_percentage, crop_xy_only), the preprocessing enable flags
    (denoise_enabled, blackref_enabled, zatt_enabled) and paths
    (project_root, nuclei_channel_index, cyto_channel_index).
    """
```

**Usage:**
```python
@pytest.mark.unit
def test_parameter_override(sample_parameters):
    """Test overriding one parameter leaves the rest intact."""
    params = dict(sample_parameters)
    params["seg_min_size"] = 400
    assert params["track_max_distance"] == 50.0
```

---

#### minimal_parameters

```python
@pytest.fixture
def minimal_parameters() -> dict[str, str]:
    """Three string entries, for tests that only need *a* params dict.

    Exactly: {"Parameter": "Value", "project_root": "test_project",
              "crop_enabled": "False"}

    The literal "Parameter": "Value" entry is the CSV header row. This is NOT
    enough to run a pipeline stage; it takes no arguments and knows nothing
    about tmp_path.
    """
```

**Usage:**
```python
@pytest.mark.unit
def test_reader_tolerates_a_sparse_params_dict(minimal_parameters):
    """Test a missing key falls back to its default."""
    assert minimal_parameters.get("seg_min_size", "200") == "200"
```

---

### Mock Fixtures

#### mock_streamlit_session

```python
@pytest.fixture
def mock_streamlit_session() -> dict:
    """A plain dict standing in for st.session_state.

    Exactly: {"parameters": {}, "selected_file": None,
              "processing_stage": "load_data"}

    It is a dict, not a Streamlit object -- attribute access does not work.
    """
```

**Usage:**
```python
@pytest.mark.unit
def test_stage_advances(mock_streamlit_session):
    """Test a helper updates the session dict."""
    mock_streamlit_session["processing_stage"] = "preprocessing"
    assert mock_streamlit_session["processing_stage"] == "preprocessing"
```

---

### Assertion-Helper Fixtures

These return *functions*, so a test calls the fixture value.

#### assert_volume

```python
@pytest.fixture
def assert_volume():
    """Return assert_volume_properties(volume, expected_shape, expected_dtype)."""
```

**Usage:**
```python
@pytest.mark.unit
def test_shape_and_dtype(assert_volume, synthetic_3d_volume):
    """Test the helper validates shape and dtype together."""
    assert_volume(synthetic_3d_volume, (20, 100, 100), np.uint16)
```

---

#### assert_labels

```python
@pytest.fixture
def assert_labels():
    """Return assert_labels_valid(mask).

    Checks the mask has no negative labels, that every value survives a cast
    to uint16, and that the smallest non-zero label is > 0.
    """
```

**Usage:**
```python
@pytest.mark.unit
def test_mask_is_valid(assert_labels, synthetic_nuclei_mask):
    """Test the fixture mask passes label validation."""
    assert_labels(synthetic_nuclei_mask)
```

`tests/conftest.py` also defines a module-level `assert_files_exist(file_paths)`
helper, which is imported directly rather than requested as a fixture.

---

### GPU Fixtures

#### gpu_available

```python
@pytest.fixture
def gpu_available() -> bool:
    """True if CuPy imports AND a small device allocation succeeds.

    Probes CuPy, not torch. Any exception is swallowed and reported as False.
    """
```

**Usage:**
```python
@pytest.mark.gpu
def test_branches_on_gpu(gpu_available):
    """Test the CPU fallback when no GPU is present."""
    if not gpu_available:
        pytest.skip("GPU not available")
```

---

#### skip_if_no_gpu

```python
@pytest.fixture
def skip_if_no_gpu(gpu_available):
    """Skip the test when gpu_available is False."""
```

**Usage:**
```python
@pytest.mark.gpu
def test_requires_gpu(skip_if_no_gpu):
    """Test that requires GPU (auto-skipped if unavailable)."""
    import cupy as cp
    assert cp.zeros((10, 10)).sum() == 0
```

---

### Collection Behaviour

`tests/conftest.py` also installs a `pytest_collection_modifyitems` hook that
skips every test marked `personal_repo_only` when the checkout looks like the
AllenCell mirror (detected by the absence of a never-synced workflow file).
That is not a fixture, but it explains skips that only appear on the mirror.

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
        "crop_xy_only": "True",
        "crop_test_mode": "True",
    }

@pytest.mark.unit
def test_crop_suffix_from_custom_fixture(crop_parameters):
    """Test using custom fixture."""
    from bfs2.preprocessing.crop import get_crop_suffix

    assert isinstance(get_crop_suffix(crop_parameters), str)
```

### In conftest.py

A `conftest.py` inside a test package is shared by every test in it.

```python
# tests/test_preprocessing/conftest.py

@pytest.fixture
def preprocessing_output_dir(tmp_path):
    """Create output directory for preprocessing tests."""
    output = tmp_path / "preprocessed"
    output.mkdir()
    return output
```

Now available to all tests in `test_preprocessing/`:

```python
# tests/test_preprocessing/test_crop.py

@pytest.mark.integration
def test_crop_output(preprocessing_output_dir):
    """Test the directory fixture is usable as an output root."""
    assert preprocessing_output_dir.is_dir()
```

The real `tests/test_preprocessing/conftest.py` does something different and
worth knowing about: it installs minimal `cv2` and `_pylibCZIrw` stand-ins when
the genuine modules are unavailable, because several preprocessing modules
import them at module load time and CI has no wheels for them. Package
`conftest.py` files are the right place for that kind of environment shim.

---

## Fixture Composition

Fixtures can use other fixtures:

`temp_tiff_file` in `tests/conftest.py` is built exactly this way — it composes
`temp_output_dir` and `synthetic_3d_volume`:

```python
# This is temp_tiff_file from tests/conftest.py, verbatim.
@pytest.fixture
def temp_tiff_file(temp_output_dir, synthetic_3d_volume):
    """Create temporary TIFF file with synthetic data."""
    tiff_path = temp_output_dir / "test_volume.tif"
    tifffile.imwrite(tiff_path, synthetic_3d_volume)
    return tiff_path

@pytest.mark.integration
def test_load_volume(temp_tiff_file):
    """Test loading volume from file."""
    # Uses both tmp_path and synthetic_3d_volume indirectly
    data = tifffile.imread(temp_tiff_file)
    assert data.shape == (20, 100, 100)
```

---

## Parametrized Fixtures

Create fixtures with multiple parameter sets:

```python
@pytest.fixture(params=[True, False])
def crop_xy_only(request):
    """Provide both crop modes. `crop_xy_only` is a bool, not a mode string."""
    return request.param

@pytest.mark.unit
def test_crop_all_modes(synthetic_3d_volume, crop_xy_only):
    """Test runs twice: once for each crop mode."""
    coords, orig_dims, crop_dims = calculate_test_crop_coords(
        volume=synthetic_3d_volume,
        crop_percentage=115,
        crop_xy_only=crop_xy_only,
    )
    assert len(coords) == 6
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

 **Use descriptive names**
```python
@pytest.fixture
def synthetic_4d_timelapse_volume():  # Clear
    pass
```

 **Document fixture purpose and returns**
```python
@pytest.fixture
def tracking_parameters() -> dict:
    """
    Provide tracking parameters for these tests.

    Returns
    -------
    dict
        Parameter dictionary with sensible defaults
    """
```

 **Keep fixtures focused**
```python
@pytest.fixture
def segmentation_output_dir(tmp_path):
    """Single responsibility: create output directory."""
    output = tmp_path / "output"
    output.mkdir()
    return output
```

 **Use appropriate scope**
```python
@pytest.fixture(scope="module")  # Expensive, shared
def large_dataset():
    return load_large_data()

@pytest.fixture  # Cheap, isolated
def small_array():
    return np.zeros((10, 10))
```

### DON'T:

 **Create fixtures that do too much**
```python
@pytest.fixture
def everything():  # Too broad
    # Creates data, files, mocks, parameters...
    pass
```

 **Use module scope for mutable data**
```python
@pytest.fixture(scope="module")
def shared_list():  # Tests might interfere!
    return []
```

 **Forget cleanup**
```python
@pytest.fixture
def temp_file():
    f = create_file()
    return f  # Missing cleanup!
```

 **Hardcode paths**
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
import numpy as np
import pytest
import tifffile

from bfs2.preprocessing.black_reference import subtract_black_reference

# Fixture: Create temporary input file from the shared synthetic volume
@pytest.fixture
def input_file(tmp_path, synthetic_3d_volume):
    """Save the shared synthetic volume to a temporary input file."""
    file_path = tmp_path / "input.tif"
    tifffile.imwrite(file_path, synthetic_3d_volume)
    return file_path

# Fixture: Create output directory
@pytest.fixture
def output_dir(tmp_path):
    """Create temporary output directory."""
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    return out_dir

# Test using all three fixtures
@pytest.mark.integration
def test_process_file(input_file, output_dir, synthetic_3d_volume):
    """Test processing a file from input to output."""
    raw = tifffile.imread(input_file)
    br_image = np.full(raw.shape[1:], 50, dtype=raw.dtype)

    output_file = output_dir / "processed.tif"
    tifffile.imwrite(output_file, subtract_black_reference(raw, br_image))

    assert output_file.exists()
    result = tifffile.imread(output_file)
    assert result.shape == synthetic_3d_volume.shape
    assert result.dtype == synthetic_3d_volume.dtype
```

---

## See Also

- [Writing Tests](writing-tests.md) - How to write tests using fixtures
- [Test Types](test-types.md) - Understanding test categories
- [Examples](examples.md) - Complete test examples with fixtures
