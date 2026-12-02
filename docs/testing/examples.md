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

Adapted from `tests/test_preprocessing/test_crop.py`.

```python
from unittest.mock import patch

import pytest


@pytest.mark.unit
def test_calculate_test_crop_coords_basic(synthetic_3d_volume):
    """
    Test basic crop coordinate calculation.

    Tests that:
    - Function returns (crop_coords, orig_dims, crop_dims)
    - crop_coords is a 6-tuple (z_min, z_max, y_min, y_max, x_min, x_max)
    - The crop is smaller than the input in Y and X
    """
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    # Arrange: ROI detection needs real signal, so mock it with a known ROI
    z, y, x = synthetic_3d_volume.shape
    mock_roi = (int(z * 0.1), int(z * 0.9), int(y * 0.1), int(y * 0.9), int(x * 0.1), int(x * 0.9))

    # Act
    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
            volume=synthetic_3d_volume, crop_percentage=50, crop_xy_only=True
        )

    # Assert structure
    assert len(crop_coords) == 6  # (z_min, z_max, y_min, y_max, x_min, x_max)
    assert orig_dims == synthetic_3d_volume.shape

    # Assert the crop actually reduces size
    assert crop_dims[1] < orig_dims[1], "Cropped Y should be smaller"
    assert crop_dims[2] < orig_dims[2], "Cropped X should be smaller"
```

!!! tip "`synthetic_3d_volume` is a shared fixture"
    It comes from `tests/conftest.py`. See [Test Fixtures](test-fixtures.md) for
    the full list.

---

### Example 2: Edge Case Testing

`parse_timepoint_range(tp_str)` takes one argument and returns a **1-based,
inclusive `(start, end)` tuple** — or `None` for an empty selection. It does not
take a `max_t`, does not return a list, and does not accept `"all"` or a
non-contiguous comma list. Adapted from `tests/test_preprocessing/test_denoise.py`.

```python
import pytest

from bfs2.preprocessing.denoise import parse_timepoint_range


@pytest.mark.unit
class TestTimepointParsing:
    """Comprehensive tests for timepoint parsing."""

    def test_single_timepoint(self):
        """A bare number becomes a one-element inclusive range."""
        assert parse_timepoint_range("5") == (5, 5)

    def test_range(self):
        """A dashed range becomes (start, end), 1-based inclusive."""
        assert parse_timepoint_range("1-10") == (1, 10)
        assert parse_timepoint_range("5-20") == (5, 20)

    def test_contiguous_list_inputs(self):
        """Contiguous list/tuple/bracketed-string forms collapse to a range."""
        assert parse_timepoint_range([1, 2]) == (1, 2)
        assert parse_timepoint_range((3, 4, 5)) == (3, 5)
        assert parse_timepoint_range("[6, 7]") == (6, 7)

    def test_empty_selection_returns_none(self):
        """Empty/None input means 'no selection', not an error."""
        assert parse_timepoint_range("") is None
        assert parse_timepoint_range(None) is None
        assert parse_timepoint_range("   ") is None

    @pytest.mark.parametrize("bad", ["abc", "1-", "-5", "a-b"])
    def test_invalid_strings_raise(self, bad):
        """Unparseable strings raise ValueError."""
        with pytest.raises(ValueError):
            parse_timepoint_range(bad)

    def test_zero_based_range_raises(self):
        """Timepoints are 1-based; 0 is rejected with an actionable message."""
        with pytest.raises(ValueError, match="1-based"):
            parse_timepoint_range("0-4")

    def test_non_contiguous_list_raises(self):
        """A gap in a list selection is rejected rather than silently filled."""
        with pytest.raises(ValueError, match="Non-contiguous"):
            parse_timepoint_range([1, 3])
```

---

### Example 3: NumPy Array Testing

`apply_crop_to_volume` takes the same 6-tuple
`(z_min, z_max, y_min, y_max, x_min, x_max)` that `calculate_test_crop_coords`
returns.

```python
import numpy as np
import pytest

from bfs2.preprocessing.crop import apply_crop_to_volume


@pytest.mark.unit
def test_apply_crop_to_volume_shape_and_values():
    """
    Test volume cropping produces correct output.

    Tests:
    - Output shape is smaller than input
    - Output is a valid numpy array
    - Output dtype matches input
    - Output values are a subset of the input
    """
    # Arrange
    input_volume = np.random.randint(0, 255, size=(10, 512, 512), dtype=np.uint8)
    crop_coords = (0, 10, 100, 412, 100, 412)

    # Act
    output_volume = apply_crop_to_volume(input_volume, crop_coords)

    # Assert type and shape
    assert isinstance(output_volume, np.ndarray)
    assert output_volume.ndim == 3
    assert output_volume.shape == (10, 312, 312)  # Z unchanged, Y/X cropped

    # Assert dtype preserved
    assert output_volume.dtype == input_volume.dtype

    # Assert values are from input (spot check)
    np.testing.assert_array_equal(
        output_volume[0, 0, :],
        input_volume[0, 100, 100:412],
    )
```

!!! warning "4-D inputs need `axis_order`"
    For a 4-D volume whose second axis is shorter than 10, `(Z, C, Y, X)` and
    `(T, Z, Y, X)` are indistinguishable, so `apply_crop_to_volume` raises rather
    than guessing. Pass `axis_order="TZYX"` or `axis_order="ZCYX"` explicitly.

---

## Integration Test Examples

### Example 4: File I/O Integration Test

Read input → process → write output. Adapted from
`tests/test_integration/test_pipeline_e2e.py`.

```python
from unittest.mock import patch
import numpy as np
import pytest
import tifffile


@pytest.mark.integration
def test_preprocessing_workflow_with_file_io(tmp_path):
    """
    Test a preprocessing workflow that round-trips through disk.

    Tests:
    - Intermediate file is written and read back
    - Processing executes without error
    - Output file is created
    - Output dimensions and dtype are correct
    """
    from bfs2.preprocessing.black_reference import subtract_black_reference
    from bfs2.preprocessing.crop import apply_crop_to_volume, calculate_test_crop_coords

    # Arrange: raw stack with a bright central region so ROI detection has signal
    raw_stack = np.zeros((15, 150, 150), dtype=np.uint16)
    raw_stack[:, 30:120, 30:120] = 2000
    br_image = np.full((150, 150), 100, dtype=np.uint16)

    # Act 1: black reference subtraction, then persist the intermediate
    br_subtracted = subtract_black_reference(raw_stack, br_image)
    intermediate = tmp_path / "intermediate" / "br_subtracted.tif"
    intermediate.parent.mkdir(parents=True)
    tifffile.imwrite(str(intermediate), br_subtracted)

    # Act 2: read it back and crop
    loaded = tifffile.imread(str(intermediate))
    z, y, x = loaded.shape[-3:]
    mock_roi = (int(z * 0.1), int(z * 0.9), int(y * 0.1), int(y * 0.9), int(x * 0.1), int(x * 0.9))
    # Pin ROI detection, exactly as tests/test_preprocessing/test_crop.py does.
    # Do NOT wrap this in try/except: a detector failure is a real failure.
    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        result = calculate_test_crop_coords(volume=loaded, crop_percentage=30, crop_xy_only=True)

    crop_coords, _orig_dims, _crop_dims = result
    cropped = apply_crop_to_volume(loaded, crop_coords)

    # Act 3: write the final output
    output_file = tmp_path / "output" / "final.tif"
    output_file.parent.mkdir(parents=True)
    tifffile.imwrite(str(output_file), cropped)

    # Assert
    assert output_file.exists()
    assert cropped.dtype == np.uint16
    assert cropped.shape[1] < raw_stack.shape[1]
    assert cropped.shape[2] < raw_stack.shape[2]
```

!!! note "Real pipelines take typed requests, not parameter dicts"
    There is no `run_crop(params)` entrypoint. Whole-stage runs go through
    `bfs2.api` with a dataclass request (`PreprocessRequest`, `SegmentationRequest`,
    …); the module-level functions above are what those requests eventually call,
    and they are what an integration test should exercise directly.

---

### Example 5: Multi-Step Pipeline Test

A chain of real preprocessing steps. Adapted from
`tests/test_integration/test_pipeline_e2e.py`.

```python
from unittest.mock import patch
import numpy as np
import pytest


@pytest.mark.integration
def test_pipeline_preprocessing_chain_basic():
    """
    Test crop coordinates → crop, run in sequence.

    Tests:
    - Multiple steps execute in order
    - Data flows correctly between steps
    - No errors occur during processing
    """
    from bfs2.preprocessing.crop import apply_crop_to_volume, calculate_test_crop_coords

    # Arrange: synthetic volume with a bright region for ROI detection
    volume = np.zeros((20, 200, 200), dtype=np.uint16)
    volume[5:15, 50:150, 50:150] = 1000

    # Step 1: calculate crop
    z, y, x = volume.shape[-3:]
    mock_roi = (int(z * 0.1), int(z * 0.9), int(y * 0.1), int(y * 0.9), int(x * 0.1), int(x * 0.9))
    # Pin ROI detection, exactly as tests/test_preprocessing/test_crop.py does.
    # Do NOT wrap this in try/except: a detector failure is a real failure.
    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        result = calculate_test_crop_coords(volume=volume, crop_percentage=25, crop_xy_only=True)


    crop_coords, _orig_dims, _crop_dims = result
    assert len(crop_coords) == 6

    # Step 2: apply crop
    cropped = apply_crop_to_volume(volume, crop_coords)

    # Assert dimensions reduced, dtype preserved
    assert cropped.shape[0] <= volume.shape[0]  # Z may be same or smaller
    assert cropped.shape[1] < volume.shape[1]
    assert cropped.shape[2] < volume.shape[2]
    assert cropped.dtype == volume.dtype
```

---

### Example 6: Parameter Roundtrip Test

BFS2 persists configuration as a `Parameter, Value, Stage, Description` CSV via
`ParameterManager`. Adapted from `tests/test_config/test_parameter_manager.py`.

```python
import csv

import pytest

from bfs2.config.parameter_manager import ParameterManager
from bfs2.config.parameter_schema import BFS2Configuration


@pytest.mark.unit
def test_parameter_save_load_roundtrip(tmp_path):
    """
    Test saving and loading a configuration preserves values.

    Tests:
    - save_csv writes a file
    - load_csv returns a BFS2Configuration
    - Values survive the roundtrip
    """
    # Arrange
    config = BFS2Configuration.from_defaults("standard")
    config.input.input_path = "/path/to/input.nd2"
    config.input.voxel_size_xy_um = 0.163
    config.segmentation.diameter = 35.0

    csv_path = tmp_path / "processing_parameters.csv"

    # Act
    ParameterManager(config).save_csv(str(csv_path))
    loaded = ParameterManager.load_csv(str(csv_path))

    # Assert
    assert csv_path.exists()
    assert isinstance(loaded, BFS2Configuration)
    assert loaded.input.input_path == "/path/to/input.nd2"
    assert loaded.input.voxel_size_xy_um == 0.163
    assert loaded.segmentation.diameter == 35.0


@pytest.mark.unit
def test_load_csv_parses_types_from_a_hand_written_file(tmp_path):
    """Values are converted to the dataclass field's type, not left as strings."""
    csv_path = tmp_path / "test_params.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Parameter", "Value", "Stage", "Description"])
        writer.writerow(["input_path", "/path/to/input.nd2", "input", ""])
        writer.writerow(["voxel_size_xy_um", "0.163", "input", ""])

    loaded = ParameterManager.load_csv(str(csv_path))
    assert loaded.input.input_path == "/path/to/input.nd2"
    assert loaded.input.voxel_size_xy_um == 0.163


@pytest.mark.unit
def test_load_csv_missing_file_raises():
    """A missing parameters file raises rather than returning defaults."""
    with pytest.raises(FileNotFoundError):
        ParameterManager.load_csv("/nonexistent/path/params.csv")
```

---

## GUI Test Examples

### Example 7: Streamlit AppTest

Streamlit's `AppTest` runs a page headlessly. The suite drives one page renderer
at a time with `AppTest.from_string` and seeds `session_state` before the first
`run()` — adapted from `tests/test_ui/test_home_examples.py`.

```python
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


@pytest.mark.integration
def test_examples_page_filters_without_changing_the_project(tmp_path):
    """
    Test the Examples page selectbox with AppTest.

    Tests:
    - Page renders without raising
    - A widget can be interacted with
    - Session state the page must not touch is left alone
    """
    from bfs2.ui.streamlit_app.examples import WORKFLOW_GUIDES

    # Arrange: two-line driver that renders exactly the page under test
    at = AppTest.from_string(
        "from bfs2.ui.streamlit_app.examples import render_examples_page\n"
        "render_examples_page()"
    )
    params = {"voxel_xy_um": "0.1625", "seg_model_nuc": "custom-checkpoint"}
    at.session_state["params"] = params.copy()
    at.session_state["project_root"] = str(tmp_path)
    at.run()

    # Act: select an audience; .run() re-executes the script after the change
    at.selectbox(key="examples_audience").select("Run pretrained models").run()

    # Assert: no exception, and the filter did what it says
    assert not at.exception
    expected = [g.title for g in WORKFLOW_GUIDES if g.audience == "Run pretrained models"]
    assert [heading.value for heading in at.subheader] == expected

    # Assert: the page did not mutate the project
    assert at.session_state["params"] == params
    assert at.session_state["project_root"] == str(tmp_path)
```

!!! tip "Guard the import"
    `streamlit` is not installed in every environment CI builds, so start any
    AppTest module with `pytest.importorskip("streamlit")` before importing
    `streamlit.testing.v1`.

!!! note "There are no browser-driver tests"
    BFS2 has no Selenium/Playwright suite and no `streamlit_server` or `browser`
    fixture — `selenium` is not a dependency. GUI coverage is `AppTest` for
    Streamlit plus offscreen Qt (`QT_QPA_PLATFORM=offscreen`) for the napari
    widgets. See [GUI Testing](gui-testing.md).

---

## GPU Test Examples

!!! note "`segment_volume` below is a placeholder"
    The examples in this section and in [Mocking File I/O](#example-16-mocking-file-io)
    / [Monkeypatching](#example-17-monkeypatching) use stand-in names
    (`segment_volume`, `load_config`, `bfs2.module.expensive_function`) to keep the
    pattern in focus. They are not BFS2 APIs — substitute the function you are
    actually testing.

### Example 8: GPU Availability Test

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

### Example 9: GPU vs CPU Comparison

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

### Example 10: Multiple Input Formats

```python
import pytest

from bfs2.preprocessing.denoise import parse_timepoint_range


@pytest.mark.unit
@pytest.mark.parametrize(
    "value,expected",
    [
        ("5", (5, 5)),
        ("1-10", (1, 10)),
        ([1, 2], (1, 2)),
        ((3, 4, 5), (3, 5)),
        ("[6, 7]", (6, 7)),
        ("", None),
        (None, None),
    ],
)
def test_parse_timepoint_range_formats(value, expected):
    """Test the accepted timepoint selection forms."""
    assert parse_timepoint_range(value) == expected
```

---

### Example 11: Multiple Crop Modes

Crop mode is the boolean `crop_xy_only`, not a mode string: `True` keeps the full
Z range, `False` narrows Z to the detected ROI.

```python
from unittest.mock import patch

import pytest


@pytest.mark.unit
@pytest.mark.parametrize("crop_xy_only", [True, False])
def test_calculate_test_crop_coords_modes(synthetic_3d_volume, crop_xy_only):
    """XY-only keeps the full Z range; all-dimensions narrows Z to the ROI."""
    from bfs2.preprocessing.crop import calculate_test_crop_coords

    z, y, x = synthetic_3d_volume.shape
    mock_roi = (int(z * 0.1), int(z * 0.9), int(y * 0.1), int(y * 0.9), int(x * 0.1), int(x * 0.9))

    with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
        crop_coords, orig_dims, _crop_dims = calculate_test_crop_coords(
            volume=synthetic_3d_volume, crop_percentage=30, crop_xy_only=crop_xy_only
        )

    z_min, z_max, y_min, y_max, x_min, x_max = crop_coords

    # XY is always cropped
    assert (y_max - y_min) < orig_dims[1]
    assert (x_max - x_min) < orig_dims[2]

    if crop_xy_only:
        # Full volume Z range is kept
        assert (z_min, z_max) == (0, orig_dims[0])
    else:
        # Z is narrowed to the signal-bearing slices
        assert (z_max - z_min) < orig_dims[0]
```

!!! warning "Mocking `detect_roi_gpu` is not enough to pin Z exactly"
    A second feature — the object-count Z-extent override — computes its own
    bounds from the volume and bypasses the mocked ROI, so `z_min`/`z_max` will
    not equal the mock's. `tests/test_preprocessing/test_crop.py` disables it with
    an autouse fixture when it needs to assert exact Z values:

    ```python
    @pytest.fixture(autouse=True)
    def _disable_object_count_zbounds(monkeypatch):
        monkeypatch.setattr(
            "bfs2.segmentation.roi_detection._object_count_z_bounds",
            lambda *a, **k: None,
            raising=False,
        )
    ```

---

### Example 12: Error Cases

```python
import pytest

from bfs2.preprocessing.denoise import parse_timepoint_range


@pytest.mark.unit
@pytest.mark.parametrize(
    "invalid_input,error_match",
    [
        ("0-4", "1-based"),
        ("0", "1-based"),
        ("5-2", "must be >= start"),
        ([1, 3], "Non-contiguous"),
    ],
)
def test_parse_timepoint_range_errors(invalid_input, error_match):
    """Test invalid inputs raise ValueError with an actionable message."""
    with pytest.raises(ValueError, match=error_match):
        parse_timepoint_range(invalid_input)


@pytest.mark.unit
@pytest.mark.parametrize("invalid_input", ["abc", "1-", "-5", "a-b"])
def test_parse_timepoint_range_unparseable(invalid_input):
    """Unparseable strings raise ValueError (message comes from int())."""
    with pytest.raises(ValueError):
        parse_timepoint_range(invalid_input)
```

---

## Fixture Usage Examples

### Example 13: Using Multiple Fixtures

The shared parameter fixtures in `tests/conftest.py` are **`sample_parameters`**
and **`minimal_parameters`** (there is no `default_parameters`).

```python
import pytest
import tifffile


@pytest.mark.integration
def test_with_multiple_fixtures(tmp_path, synthetic_4d_volume, sample_parameters):
    """
    Test using multiple fixtures together.

    Fixtures:
    - tmp_path: Temporary directory (pytest builtin)
    - synthetic_4d_volume: Test data (tests/conftest.py)
    - sample_parameters: Parameter dictionary (tests/conftest.py)
    """
    from bfs2.preprocessing.crop import apply_crop_to_volume

    # Arrange: save the synthetic volume, then copy the fixture dict before
    # mutating it - fixtures are shared within a test, not across tests
    input_file = tmp_path / "input.tif"
    tifffile.imwrite(str(input_file), synthetic_4d_volume)

    params = dict(sample_parameters)
    params["project_root"] = str(tmp_path)

    # Act: synthetic_4d_volume is (Z, C, Y, X), so say so explicitly
    loaded = tifffile.imread(str(input_file))
    z, c, y, x = loaded.shape
    cropped = apply_crop_to_volume(loaded, (0, z, 10, y - 10, 10, x - 10), axis_order="ZCYX")

    # Assert
    assert params["crop_xy_only"] is True
    assert cropped.shape[:2] == (z, c)  # Z and channel axes untouched
    assert cropped.shape[2] == y - 20
    assert cropped.shape[3] == x - 20
```

---

### Example 14: Custom Fixture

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

### Example 15: Mocking Subprocess

Denoising runs Cellpose 3 in a separate conda environment via a subprocess. The
entrypoint is **`run_denoise_subprocess(cmd, output_callback=None)`**, which
returns `(exit_code, output_lines)` — there is no `run_denoise`. Adapted from
`tests/test_preprocessing/test_denoise.py`.

```python
from unittest.mock import MagicMock, patch

import pytest

from bfs2.preprocessing.denoise import run_denoise_subprocess


@pytest.mark.unit
def test_run_denoise_subprocess_streams_output():
    """
    Test subprocess execution without actually launching Cellpose 3.

    Tests:
    - Exit code is propagated
    - stdout lines are collected and stripped
    """
    with patch("subprocess.Popen") as mock_popen:
        mock_process = MagicMock()
        mock_process.stdout = ["Line 1\n", "Line 2\n", "Line 3\n"]
        mock_process.wait.return_value = 0
        mock_popen.return_value = mock_process

        exit_code, output_lines = run_denoise_subprocess(["python", "script.py"])

    assert exit_code == 0
    assert output_lines == ["Line 1", "Line 2", "Line 3"]


@pytest.mark.unit
def test_run_denoise_subprocess_invokes_callback_per_line():
    """Each stdout line is handed to output_callback as it arrives."""
    callback_lines = []

    with patch("subprocess.Popen") as mock_popen:
        mock_process = MagicMock()
        mock_process.stdout = ["Output line 1\n", "Output line 2\n"]
        mock_process.wait.return_value = 0
        mock_popen.return_value = mock_process

        exit_code, _ = run_denoise_subprocess(
            ["python", "test.py"], output_callback=callback_lines.append
        )

    assert exit_code == 0
    assert callback_lines == ["Output line 1", "Output line 2"]


@pytest.mark.unit
def test_run_denoise_subprocess_reports_launch_failure():
    """A failure to launch becomes exit code 1 plus an explanatory line."""
    with patch("subprocess.Popen", side_effect=Exception("Subprocess failed")):
        exit_code, output_lines = run_denoise_subprocess(["invalid", "command"])

    assert exit_code == 1
    assert "Subprocess error" in output_lines[0]
```

---

### Example 16: Mocking File I/O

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

### Example 17: Monkeypatching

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

### Example 18: Full Test Module

Put together, a module looks like this. Compare with the real
`tests/test_preprocessing/test_crop.py`.

```python
"""
Tests for crop functionality.

This module contains unit and integration tests for the crop module,
including coordinate calculation and applying coordinates to a volume.
"""

from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from bfs2.preprocessing.crop import (
    apply_crop_to_volume,
    calculate_test_crop_coords,
    get_crop_suffix,
)


@pytest.fixture(autouse=True)
def _disable_object_count_zbounds(monkeypatch):
    """Pin Z to the mocked ROI by disabling the object-count Z-extent override."""
    monkeypatch.setattr(
        "bfs2.segmentation.roi_detection._object_count_z_bounds",
        lambda *a, **k: None,
        raising=False,
    )


def _mock_roi_for_volume(volume):
    """Return a mock ROI covering the central 80% of the volume."""
    z, y, x = volume.shape
    return (
        int(z * 0.1), int(z * 0.9),
        int(y * 0.1), int(y * 0.9),
        int(x * 0.1), int(x * 0.9),
    )


# Unit Tests

@pytest.mark.unit
class TestCropCoordinates:
    """Unit tests for crop coordinate calculation."""

    def test_xy_only_keeps_full_z(self, synthetic_3d_volume):
        """XY-only cropping leaves the Z range untouched."""
        with patch(
            "bfs2.segmentation.roi_detection.detect_roi_gpu",
            return_value=_mock_roi_for_volume(synthetic_3d_volume),
        ):
            crop_coords, orig_dims, _ = calculate_test_crop_coords(
                volume=synthetic_3d_volume, crop_percentage=20, crop_xy_only=True
            )

        z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
        assert (z_min, z_max) == (0, orig_dims[0])
        assert (y_max - y_min) < orig_dims[1]
        assert (x_max - x_min) < orig_dims[2]

    def test_all_dimensions_uses_full_roi_z(self, synthetic_3d_volume):
        """All-dimensions cropping takes Z from the detected ROI."""
        mock_roi = _mock_roi_for_volume(synthetic_3d_volume)
        with patch("bfs2.segmentation.roi_detection.detect_roi_gpu", return_value=mock_roi):
            crop_coords, orig_dims, _ = calculate_test_crop_coords(
                volume=synthetic_3d_volume, crop_percentage=30, crop_xy_only=False
            )

        z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
        assert (z_max - z_min) == (mock_roi[1] - mock_roi[0])
        assert (y_max - y_min) < orig_dims[1]
        assert (x_max - x_min) < orig_dims[2]


@pytest.mark.unit
class TestApplyCrop:
    """Unit tests for applying crop coordinates."""

    def test_crop_reduces_size(self, synthetic_3d_volume):
        """Cropping reduces the Y/X extent and leaves Z alone."""
        z = synthetic_3d_volume.shape[0]
        cropped = apply_crop_to_volume(synthetic_3d_volume, (0, z, 50, 100, 50, 100))

        assert cropped.shape == (z, 50, 50)

    def test_crop_preserves_dtype(self, synthetic_3d_volume):
        """Cropping preserves the data type."""
        z = synthetic_3d_volume.shape[0]
        cropped = apply_crop_to_volume(synthetic_3d_volume, (0, z, 50, 100, 50, 100))

        assert cropped.dtype == synthetic_3d_volume.dtype


# Integration Test

@pytest.mark.integration
def test_crop_workflow_end_to_end(tmp_path, synthetic_3d_volume):
    """
    Test the crop workflow through disk.

    Tests:
    - Input file is read
    - Crop coordinates are applied
    - Output file is written and is valid
    """
    # Arrange
    input_file = tmp_path / "input.tif"
    tifffile.imwrite(str(input_file), synthetic_3d_volume)

    # Act
    loaded = tifffile.imread(str(input_file))
    with patch(
        "bfs2.segmentation.roi_detection.detect_roi_gpu",
        return_value=_mock_roi_for_volume(loaded),
    ):
        crop_coords, _, _ = calculate_test_crop_coords(
            volume=loaded, crop_percentage=30, crop_xy_only=True
        )
    cropped = apply_crop_to_volume(loaded, crop_coords)

    output_file = tmp_path / f"cropped{get_crop_suffix({'crop_enabled': 'True'})}.tif"
    tifffile.imwrite(str(output_file), cropped)

    # Assert
    assert output_file.name == "cropped_Crop.tif"
    assert output_file.exists()
    written = tifffile.imread(str(output_file))
    np.testing.assert_array_equal(written, cropped)
    assert written.shape[1] < synthetic_3d_volume.shape[1]
    assert written.shape[2] < synthetic_3d_volume.shape[2]


# Parametrized Test

@pytest.mark.unit
@pytest.mark.parametrize(
    "params,expected",
    [
        ({"crop_enabled": "True"}, "_Crop"),
        ({"crop_enabled": "true"}, "_Crop"),
        ({"crop_enabled": "False"}, ""),
        ({}, ""),
    ],
)
def test_get_crop_suffix(params, expected):
    """The output folder suffix reflects the crop_enabled flag."""
    assert get_crop_suffix(params) == expected
```

---

## See Also

- [Writing Tests](writing-tests.md) - Guidelines for writing tests
- [Test Types](test-types.md) - Understanding test categories
- [Test Fixtures](test-fixtures.md) - Fixture reference
- [Running Tests](running-tests.md) - Executing tests
