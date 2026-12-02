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

    B --> B2[11,048 tests]
    C --> C2[104 tests]
    D --> D2[75 tests]
    E --> E2[50 tests]

    style B fill:#90EE90
    style C fill:#FFD700
    style D fill:#87CEEB
    style E fill:#FF69B4
```

---

## Test Markers

### Available Markers

Counts measured 2026-09-25 with `pytest --co -q -m <marker>`.

| Marker | Count | Purpose | Skip Condition |
|--------|-------|---------|----------------|
| `@pytest.mark.unit` | 11,048 | Isolated function tests | Never |
| `@pytest.mark.integration` | 104 | Multi-component tests | Never |
| `@pytest.mark.gui` | 75 | Streamlit / napari GUI components | Excluded by CI's marker filter |
| `@pytest.mark.gpu` | 50 | GPU-required tests | The `skip_if_no_gpu` fixture, when CuPy is unavailable |
| `@pytest.mark.personal_repo_only` | 16 | Reads a NEVER_SYNC path | Auto-skipped on the AllenCell mirror |
| `@pytest.mark.slow` | 3 | Tests > 5 seconds | Never automatically; excluded by CI's filter and by `-m "not slow"` |
| `@pytest.mark.requires_cellpose` | 0 | Registered, currently unused | - |
| `@pytest.mark.requires_data` | 0 | Registered, currently unused | - |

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

-  **Fast:** < 1 second each
-  **Isolated:** No external dependencies
-  **Focused:** Test single functions/methods
-  **Deterministic:** Always produce same result
-  **No I/O:** Use mocked or synthetic data

### When to Use

- Testing pure functions
- Parameter validation
- Edge case handling
- Math operations
- String parsing
- Data structure manipulation

### Example: Parameter Parsing

Adapted from `tests/test_preprocessing/test_denoise.py`.
`parse_timepoint_range` takes a single argument and returns a **1-based,
inclusive `(start, end)` tuple** — or `None` for an empty selection.

```python
import pytest

@pytest.mark.unit
def test_parse_timepoint_range_single():
    """Test parsing single timepoint."""
    from bfs2.preprocessing.denoise import parse_timepoint_range

    assert parse_timepoint_range("5") == (5, 5)

@pytest.mark.unit
def test_parse_timepoint_range_empty():
    """Test empty selections return None."""
    from bfs2.preprocessing.denoise import parse_timepoint_range

    assert parse_timepoint_range("") is None
    assert parse_timepoint_range(None) is None

@pytest.mark.unit
@pytest.mark.parametrize(("tp_str", "expected"), [
    ("1-10", (1, 10)),
    ("5-20", (5, 20)),
    ([1, 2], (1, 2)),
    ("[6, 7]", (6, 7)),
])
def test_parse_timepoint_range_parametrized(tp_str, expected):
    """Test the accepted input forms."""
    from bfs2.preprocessing.denoise import parse_timepoint_range

    assert parse_timepoint_range(tp_str) == expected
```

### Example: Coordinate Calculation

Adapted from `tests/test_preprocessing/test_crop.py`. The function is
`calculate_test_crop_coords`; it takes the volume itself (not a shape), calls
GPU ROI detection, and returns
`(crop_coords, original_dims, cropped_dims)` where `crop_coords` is the
six-tuple `(z_min, z_max, y_min, y_max, x_min, x_max)`.

```python
from unittest.mock import patch

import pytest

@pytest.mark.unit
def test_calculate_test_crop_coords_basic(synthetic_3d_volume):
    """Test basic crop coordinate calculation."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    z, y, x = synthetic_3d_volume.shape
    mock_roi = (int(z * 0.1), int(z * 0.9), int(y * 0.1), int(y * 0.9), int(x * 0.1), int(x * 0.9))

    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            volume=synthetic_3d_volume, crop_percentage=50, crop_xy_only=True
        )

    assert len(crop_coords) == 6
    assert orig_dims == synthetic_3d_volume.shape
    assert crop_dims[1] < orig_dims[1]  # Y cropped
    assert crop_dims[2] < orig_dims[2]  # X cropped
```

`synthetic_3d_volume` is a shared fixture from `tests/conftest.py` — see
[test-fixtures.md](test-fixtures.md).

### Best Practices for Unit Tests

 **DO:**
- Use descriptive test names
- Test one thing per test
- Use parametrize for multiple inputs
- Mock external dependencies
- Use synthetic data

 **DON'T:**
- Access real files
- Make network requests
- Depend on other tests
- Use time.sleep()
- Test implementation details

---

## Integration Tests

### Characteristics

-  **Moderate Speed:** 1-5 seconds each
-  **Multi-Component:** Test interactions
-  **May Use I/O:** Read/write temporary files
-  **Workflow-Focused:** Test realistic scenarios
-  **End-to-End:** Test complete pipelines

### When to Use

- Testing multi-step workflows
- File I/O operations
- Parameter loading/saving
- Pipeline integration
- Command-line interfaces

### Example: Chained Preprocessing Steps

From `tests/test_integration/test_pipeline_e2e.py`. Integration tests here chain
real module functions together rather than invoking a monolithic entry point.

```python
from unittest.mock import patch
import numpy as np
import pytest

@pytest.mark.integration
def test_pipeline_preprocessing_chain_basic(temp_output_dir):
    """Test basic preprocessing chain: crop -> output."""
    from bfs2.preprocessing.crop import apply_crop_to_volume, calculate_test_crop_coords

    volume = np.zeros((20, 200, 200), dtype=np.uint16)
    volume[5:15, 50:150, 50:150] = 1000  # bright region for ROI detection

    z, y, x = volume.shape[-3:]
    mock_roi = (int(z * 0.1), int(z * 0.9), int(y * 0.1), int(y * 0.9), int(x * 0.1), int(x * 0.9))
    # Pin ROI detection, exactly as tests/test_preprocessing/test_crop.py does.
    # Do NOT wrap this in try/except: a detector failure is a real failure.
    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        result = calculate_test_crop_coords(volume=volume, crop_percentage=25, crop_xy_only=True)

    crop_coords, _orig_dims, _crop_dims = result
    cropped_volume = apply_crop_to_volume(volume, crop_coords)

    assert cropped_volume.shape[1] < volume.shape[1]
    assert cropped_volume.shape[2] < volume.shape[2]
    assert cropped_volume.dtype == volume.dtype
```

### Example: Write and Read Back

```python
import numpy as np
import pytest
import tifffile

@pytest.mark.integration
def test_pipeline_black_ref_roundtrip(temp_output_dir):
    """Black reference subtraction, then a TIFF round-trip."""
    from bfs2.preprocessing.black_reference import subtract_black_reference

    raw_stack = np.full((10, 100, 100), 1000, dtype=np.uint16)
    br_image = np.full((100, 100), 100, dtype=np.uint16)

    br_subtracted = subtract_black_reference(raw_stack, br_image)
    assert np.all(br_subtracted == 900)

    output_file = temp_output_dir / "br_subtracted.tif"
    tifffile.imwrite(str(output_file), br_subtracted)
    np.testing.assert_array_equal(tifffile.imread(str(output_file)), br_subtracted)
```

### Example: The Pipeline Entry Point

There is no `bfs2.workflows` package and no function that takes a bare params
dict. The full pipeline is `bfs2.api.run_pipeline`, which takes a
`PipelineRequest` and returns a `PipelineResult` — the typed request/result
contract used everywhere in BFS2:

```python
from bfs2.api import run_pipeline
from bfs2.types.requests import PipelineRequest

result = run_pipeline(PipelineRequest(...))
```

Parameters themselves are CSV-backed and go through
`bfs2/config/parameter_manager.py`; the registered keys and their defaults live
in `bfs2/config/_default_params.py`.

### Best Practices for Integration Tests

 **DO:**
- Use tmp_path for file operations
- Clean up resources
- Test realistic workflows
- Verify intermediate outputs
- Test error propagation

 **DON'T:**
- Hardcode file paths
- Leave temp files
- Test too many steps at once
- Depend on external services
- Use production data

---

## GUI Tests

### Characteristics

-  **UI-Focused:** Test interface behavior
-  **Headless:** Streamlit via `streamlit.testing.v1.AppTest`; napari/Qt widgets
   under `QT_QPA_PLATFORM=offscreen`
-  **No browser automation:** no test imports Selenium. It is an unused optional
   `[gui]` extra in `pyproject.toml`
-  **Excluded from the CPU CI job** by the `not gui` marker filter

### When to Use

- Testing Streamlit interface
- Widget interactions
- Form submissions
- Parameter updates
- User workflows

### Example: Streamlit AppTest

From `tests/test_ui/test_home_examples.py`, the one file in the suite that uses
`AppTest`. It runs a small driver script with `AppTest.from_string` against a
page render function, rather than booting `BFS.py`:

```python
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

HOME_APP = """
from unittest.mock import patch
import streamlit as st
from bfs2.ui.streamlit_app.app import render_home_page
with patch("bfs2.ui.streamlit_app.app.get_params", return_value=st.session_state["params"]):
    render_home_page()
"""

@pytest.fixture
def home(tmp_path):
    at = AppTest.from_string(HOME_APP)
    at.session_state["project_root"] = str(tmp_path)
    at.session_state["params"] = {"raw": "sample.nd2", "voxel_xy_um": "0.1625"}
    at.session_state["stages_completed"] = ["load_data", "preprocessing"]
    return at.run()

def test_home_actions_only_navigate(home):
    params = home.session_state["params"].copy()
    home.button(key="home_pipeline").click().run()

    assert not home.exception
    assert home.session_state["current_page"] == "pipeline"
    assert home.session_state["params"] == params  # navigation must not touch settings
```

`pytest.importorskip("streamlit")` matters: CI installs the lightweight
`install/requirements/requirements-ci.txt`, so optional dependencies are absent.

See [gui-testing.md](gui-testing.md) for complete GUI testing guide.

---

## GPU Tests

### Characteristics

-  **Requires GPU:** request the `skip_if_no_gpu` fixture so the test skips
   when CuPy cannot allocate
-  **Hardware-Specific:** Test GPU acceleration
-  **Not run by the CPU CI job:** excluded by `-m "not gpu"`; they run in
   `.github/workflows/gpu-tests.yml`

### When to Use

- Testing GPU-accelerated operations
- CuPy array operations
- PyTorch CUDA operations
- Cellpose GPU mode
- Performance comparisons

### Example: CuPy Operations

Adapted from `tests/test_features/test_gpu_transfer_stream_ordering.py`. The
marker selects the test; the `skip_if_no_gpu` fixture is what actually skips it.

```python
import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from bfs2.features.cp_measure_gpu import backend

@pytest.mark.gpu
def test_ensure_numpy_waits_for_the_compute_stream(skip_if_no_gpu):
    """A transfer must not overtake the compute that fills the array."""
    size = 1 << 20
    source = cp.zeros(size, dtype=cp.float64)
    for _ in range(30):
        source += cp.arange(size, dtype=cp.float64) * 1e-6

    out = backend.ensure_numpy({"value": source})["value"]

    assert isinstance(out, np.ndarray)
    np.testing.assert_allclose(out, np.arange(size, dtype=np.float64) * 1e-6 * 30, rtol=1e-9)
```

### Cellpose 4 models

`models.Cellpose` and the `model_type=` keyword were removed in Cellpose 4, and
`cyto3` is a Cellpose 3 model name. The current constructor is:

```python
from cellpose import models

model = models.CellposeModel(pretrained_model="cpsam", gpu=True)
```

Built-in names and custom weights paths both go through `pretrained_model=`.
Cellpose silently substitutes its default for a name it does not recognise, so
`bfs2/segmentation/orchestrator.py` re-checks `model.pretrained_model` after
construction (`_assert_loaded_model_matches`).

### Skip Configuration

There is no GPU auto-skip hook. The only `pytest_collection_modifyitems` in the
suite is `tests/conftest.py`, and it skips `personal_repo_only` tests on the
AllenCell mirror:

```python
# tests/conftest.py
def pytest_collection_modifyitems(config, items):
    """Skip personal_repo_only tests when running on the AllenCell mirror."""
    if not IS_ALLENCELL_MIRROR:
        return
    skip = pytest.mark.skip(reason="asserts on a NEVER_SYNC path that is stripped from the AllenCell mirror")
    for item in items:
        if "personal_repo_only" in item.keywords:
            item.add_marker(skip)
```

GPU gating is two separate mechanisms: the `gpu_available` / `skip_if_no_gpu`
fixtures at runtime, and the `-m "not gpu"` filter in CI.

---

## Slow Tests

### Characteristics

-  **Long Runtime:** > 5 seconds
-  **Complex Operations:** Multiple steps
-  **Large Data:** Process significant volumes
-  **Comprehensive:** End-to-end scenarios
-  **Often Skipped:** During fast iteration

### When to Use

- End-to-end pipeline tests
- Large volume processing
- Performance benchmarks
- Real-world scenarios
- Pre-release validation

### Example: Many-File Stress Test

From `tests/test_integration/test_pipeline_e2e.py` — one of the three
`slow`-marked tests in the suite.

```python
import numpy as np
import pytest
import tifffile

@pytest.mark.integration
@pytest.mark.slow
def test_pipeline_stress_many_files(temp_output_dir):
    """Stress test with many files (20+)."""
    from bfs2.preprocessing.black_reference import process_single_file

    input_dir = temp_output_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir = temp_output_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    num_files = 20
    for i in range(num_files):
        tifffile.imwrite(
            str(input_dir / f"test_C0_T{i:04d}.tif"),
            np.full((10, 100, 100), 1000, dtype=np.uint16),
        )

    br_channel_map = {"C0": np.full((100, 100), 100, dtype=np.uint16)}
    for i in range(num_files):
        status, _ = process_single_file(
            raw_file=input_dir / f"test_C0_T{i:04d}.tif",
            output_dir=output_dir,
            in_path=input_dir,
            br_channel_map=br_channel_map,
            skip_if_exists=False,
        )
        assert status == "success"

    assert len(list(output_dir.glob("*.tif"))) == num_files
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

### personal_repo_only

Marks a test that reads a path the AllenCell mirror sync strips out. The hook in
`tests/conftest.py` skips these automatically when the marker file
`.github/workflows/sync-pr-to-allencell.yml` is absent, i.e. on the mirror.

### requires_cellpose and requires_data

Both are registered in `pytest.ini` and excluded by CI's marker filters, but no
test currently carries either marker. Tests that need an optional dependency use
`pytest.importorskip(...)` instead, and tests that need external data skip
themselves on a missing path.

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
# CPU job (.github/workflows/test.yml)
pytest tests/ -m "not slow and not gpu and not requires_cellpose and not gui"

# GPU job (.github/workflows/gpu-tests.yml) — a separate workflow
pytest tests/ -m "(gpu or requires_cellpose) and not gui"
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

| Type | Use Case | Where it runs |
|------|----------|---------------|
| Unit | Function logic | Every save; CPU CI job |
| Integration | Multi-module workflows | Pre-commit; CPU CI job |
| GUI | Streamlit pages, napari widgets | Locally; excluded from the CPU CI job |
| GPU | CuPy / CUDA code paths | `gpu-tests.yml` on a GPU runner |
| Slow | > 5 seconds | Locally on demand; excluded from the CPU CI job |

---

## Next Steps

- See [writing-tests.md](writing-tests.md) for contribution guidelines
- Check [running-tests.md](running-tests.md) for execution commands
- Review [test-fixtures.md](test-fixtures.md) for shared test data
- Read [examples.md](examples.md) for more test templates
