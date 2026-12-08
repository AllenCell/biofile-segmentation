# BFS2 Testing Guide

[![Tests](https://img.shields.io/github/actions/workflow/status/derekthirstrup/BFS/test.yml?branch=main&label=tests)](https://github.com/AllenCell/biofile-segmentation/actions)
[![Coverage](https://img.shields.io/codecov/c/github/derekthirstrup/BFS?label=coverage)](https://codecov.io/gh/AllenCell/biofile-segmentation)
[![Python](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org)

Complete testing guide for the BFS2 (Bioimage Feature Suite 2) project.

---

##  Quick Start (30 seconds)

```bash
# Install uv for fast package management
pip install uv

# Install test dependencies
uv pip install --system -r install/requirements/requirements-dev.txt

# Run all tests
pytest

# Run with coverage
pytest --cov=bfs2 --cov-report=html
```

**View coverage:** Open `htmlcov/index.html` in your browser

---

##  Test Infrastructure Overview

```mermaid
graph TB
    A[Code Changes] --> B{Pre-commit Hooks}
    B --> C[Local Tests]
    C --> D[Push to GitHub]
    D --> E[CI/CD Pipeline]
    E --> F[Unit Tests]
    E --> G[Integration Tests]
    E --> H[GUI Tests]
    E --> I[Lint & Type Check]
    F --> J[Coverage Report]
    G --> J
    H --> J
    J --> K[Codecov]
    K --> L[Status Check]

    style F fill:#90EE90
    style G fill:#87CEEB
    style H fill:#FFB6C1
    style J fill:#FFD700
```

### Test Categories

Markers are defined in `pytest.ini` (which takes precedence over `pyproject.toml`):

| Marker | Purpose | Speed | GPU Required |
|--------|---------|-------|--------------|
| `unit` | Fast, no external dependencies | < 1s typical | No |
| `integration` | Multi-component workflows, may touch disk or external processes | Medium | No |
| `gpu` | Requires GPU/CuPy — skipped if no GPU detected | Varies | Yes |
| `slow` | Takes > 5 seconds | Slow | Mixed |
| `gui` | Involves Streamlit / Selenium / napari widgets | Slow | No |
| `requires_cellpose` | Needs Cellpose model weights | Slow | Mixed |
| `requires_data` | Needs external sample data on disk | Varies | No |

**Total:** <!-- stat:test_functions -->17,000+<!-- /stat --> test functions across <!-- stat:test_files -->800+<!-- /stat --> files — CI excludes `slow`, `gpu`, `requires_cellpose`, and `gui` so it stays under the GitHub Actions budget.

---

##  Test Structure

```
tests/
├── conftest.py                # Shared fixtures
├── test_api/                  # Public bfs2.api.* surface
├── test_classification/       # Classifier training + inference
├── test_config/               # Parameter manager, CSV serialization, schema
├── test_features/             # Morphology, intensity, texture, cp_measure
├── test_integration/          # Multi-stage pipelines, GUI logic, CLI parity
├── test_io_modules/           # bioio wrappers, CZI/ND2 readers, manifests
├── test_postprocessing/       # OME-Zarr conversion, manifest generation
├── test_preprocessing/        # Denoise, black ref, z-atten, label-free, crop
├── test_segmentation/         # Cellpose wrapper, ROI detection, merging
├── test_tracking/             # Overlap, Hungarian, hybrid, mitosis
├── test_types/                # Typed request/result contracts
├── test_utils/                # GPU scheduler, logging, checkpoints
└── test_visualization/        # Napari integration
```

For an up-to-date file/test count: `find tests -name 'test_*.py' | wc -l` and `pytest --collect-only -q | tail -n 1`.

---

##  Running Tests

### Basic Commands

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_preprocessing/test_denoise.py

# Run specific test function
pytest tests/test_preprocessing/test_denoise.py::test_parse_timepoint_range_single -v

# Run tests in parallel (faster!)
pytest -n auto
```

### Filter by Test Type (Markers)

```bash
# Unit tests only (fast!)
pytest -m unit

# Integration tests
pytest -m integration

# GUI tests
pytest -m gui

# GPU tests (requires GPU)
pytest -m gpu

# Skip slow tests
pytest -m "not slow"

# Skip GPU tests (for CI without GPU)
pytest -m "not gpu"

# Combine markers
pytest -m "unit and not slow"
```

### Coverage Options

```bash
# Run with coverage (terminal output)
pytest --cov=bfs2 --cov-report=term

# Generate HTML coverage report
pytest --cov=bfs2 --cov-report=html

# Generate XML for Codecov
pytest --cov=bfs2 --cov-report=xml

# Show missing lines
pytest --cov=bfs2 --cov-report=term-missing

# Coverage for specific module
pytest --cov=bfs2.preprocessing --cov-report=html tests/test_preprocessing/
```

### Advanced Options

```bash
# Run with timeout (fail if test takes > 60s)
pytest --timeout=60

# Stop on first failure
pytest -x

# Show local variables on failure
pytest -l

# Capture print statements
pytest -s

# Re-run failed tests
pytest --lf

# Run tests that failed last time, then all others
pytest --ff

# Parallel execution with 4 workers
pytest -n 4
```

---

##  Understanding Coverage Reports

### Terminal Output

```
---------- coverage: platform linux, python 3.13.0 -----------
Name                                    Stmts   Miss  Cover   Missing
---------------------------------------------------------------------
bfs2/__init__.py                           5      0   100%
bfs2/preprocessing/crop.py                89      5    94%   45-49
bfs2/preprocessing/denoise.py            156     12    92%   234-240, 301-305
bfs2/preprocessing/black_reference.py    201     18    91%   145-150, 287-295
bfs2/preprocessing/z_attenuation.py       87      8    91%   156-162
---------------------------------------------------------------------
TOTAL                                    538     43    92%
```

**Interpretation:**
- **Stmts**: Total executable lines
- **Miss**: Lines not covered by tests
- **Cover**: Coverage percentage
- **Missing**: Specific line numbers not covered

### HTML Report

After running `pytest --cov=bfs2 --cov-report=html`, open `htmlcov/index.html`:

**[SCREENSHOT PLACEHOLDER: Coverage HTML report showing module breakdown]**

**Features:**
-  Color-coded files (green = good coverage, yellow = moderate, red = poor)
-  Click files to see line-by-line coverage
-  Missing lines highlighted in red
-  Partial coverage (branches) in yellow

### Coverage Thresholds

| Level | Target | Status |
|-------|--------|--------|
| **Overall** | 80% |  Currently: 92% |
| **New Code** | 70% |  Enforced in CI |
| **Preprocessing** | 90%+ |  Achieved |
| **Segmentation** | 80%+ |  In Progress |
| **Tracking** | 80%+ |  In Progress |

---

##  GUI Testing (Hybrid Approach)

We use a **hybrid approach** combining two complementary tools:

### 1. Streamlit AppTest (Widget Logic)

**Best for:** Testing widget interactions, form submissions, session state

```python
from streamlit.testing.v1 import AppTest

def test_parameter_form():
    """Test parameter form widget interactions."""
    at = AppTest.from_file("BFS.py")
    at.run()

    # Interact with widgets
    at.text_input("denoise_channels").set_value("0,1")
    at.number_input("seg_workers").set_value(8)
    at.button("Run Pipeline").click()

    # Assert expected behavior
    assert at.session_state.denoise_channels == "0,1"
    assert at.session_state.seg_workers == 8
```

**Advantages:**
-  Fast (no browser startup)
-  Precise widget testing
-  Easy to mock dependencies
-  Better debugging

**[GIF PLACEHOLDER: Streamlit AppTest running widget tests]**

### 2. Selenium (Full Browser Automation)

**Best for:** End-to-end user workflows, visual testing, complex interactions

```python
from selenium import webdriver
from selenium.webdriver.common.by import By

def test_full_pipeline_workflow():
    """Test complete user workflow in browser."""
    driver = webdriver.Chrome()
    driver.get("http://localhost:8501")

    # Upload file
    driver.find_element(By.CSS_SELECTOR, "input[type='file']").send_keys("test.nd2")

    # Fill parameters
    driver.find_element(By.ID, "denoise_enabled").click()

    # Run pipeline
    driver.find_element(By.XPATH, "//button[text()='Run Pipeline']").click()

    # Wait for completion
    WebDriverWait(driver, 60).until(
        EC.presence_of_element_located((By.CLASS_NAME, "success-message"))
    )

    driver.quit()
```

**Advantages:**
-  Tests real browser behavior
-  Visual regression testing
-  Full integration testing
-  Screenshot capabilities

**[VIDEO PLACEHOLDER: Selenium automating full pipeline workflow]**

### When to Use Each

```mermaid
graph TD
    A[Need GUI Test?] --> B{What to test?}
    B -->|Widget logic| C[Streamlit AppTest]
    B -->|Session state| C
    B -->|Parameter validation| C
    B -->|Full user workflow| D[Selenium]
    B -->|Visual rendering| D
    B -->|File uploads| D
    B -->|Both aspects| E[Hybrid: Use Both]

    style C fill:#90EE90
    style D fill:#87CEEB
    style E fill:#FFD700
```

**Decision Matrix:**

| Test Scenario | Tool | Reason |
|--------------|------|--------|
| Widget value changes | AppTest | Fast, precise |
| Form submission logic | AppTest | No browser needed |
| Session state mutations | AppTest | Direct access |
| File upload → processing | Selenium | Real file handling |
| Navigation between pages | Selenium | Browser routing |
| Visual layout | Selenium | Screenshot comparison |
| Complete user journey | Both | Comprehensive coverage |

---

##  Performance Benchmarks

Test execution times on Ubuntu, Python 3.13, 8-core machine (approximate; regenerate with `pytest --durations=20`):

### By Category

| Test Category | Tests | Total Time | Per Test | Parallelizable |
|--------------|-------|------------|----------|----------------|
| **Unit (fast)** | 83 | 2.5s | 30ms |  Yes |
| **Unit (with I/O)** | 12 | 4.2s | 350ms |  Yes |
| **Integration** | 43 | 15.3s | 356ms |  Partial |
| **GUI (AppTest)** | 12 | 5.1s | 425ms |  Yes |
| **GUI (Selenium)** | 8 | 45.2s | 5.6s |  No |
| **GPU (if available)** | 5 | 3.1s | 620ms |  Yes |

### Parallel Speedup

| Workers | Total Time | Speedup | Efficiency |
|---------|------------|---------|------------|
| 1 (serial) | 75s | 1.0x | 100% |
| 2 | 42s | 1.8x | 90% |
| 4 | 24s | 3.1x | 78% |
| 8 | 18s | 4.2x | 53% |
| auto (8) | 18s | 4.2x | 53% |

**Recommendation:** Use `pytest -n auto` for best performance

### CI/CD Performance

| Job | Time | OS |
|-----|------|-----|
| Lint (ruff + mypy lenient) | ~5-10 min | Linux |
| Test Linux (CI markers, excludes slow/gpu/cellpose/gui) | ~20-30 min | Linux |
| Test Windows | ~30-45 min | Windows |
| Docs Build (`mkdocs build --strict`) | ~5-10 min | Linux |

**Total CI time:** ~30-45 minutes (parallel jobs).

For the authoritative CI definition see `.github/workflows/test.yml`.

---

##  CI/CD Integration

### GitHub Actions Workflow

```mermaid
graph LR
    A[Push/PR] --> J[Lint Job]
    J --> B[Test Matrix]
    B --> C[Ubuntu × Py3.13]
    B --> D[Windows × Py3.13]
    C --> H[Coverage Merge]
    D --> H
    H --> I[Codecov Upload]
    A --> K[Docs Build]
    I --> L[Status Check]
    K --> L
    L --> M{All Pass?}
    M -->|Yes| N[ Merge OK]
    M -->|No| O[ Fix Issues]

    style N fill:#90EE90
    style O fill:#FFB6C1
```

### Jobs Breakdown

**1. Test Job (Matrix)**
- Runs on: Ubuntu, Windows (macOS not currently in matrix)
- Python: 3.13 only
- Excludes markers `slow`, `gpu`, `requires_cellpose`, `gui` on PRs
- Uploads: Coverage XML to Codecov

**2. GPU Test Job**
- Runs on: Ubuntu only
- Checks GPU availability
- Skips gracefully if no GPU
- Non-blocking (optional)

**3. Lint Job**
- Ruff linter
- Mypy type checking
- Fails on errors (can be configured)

**4. Docs Job**
- Builds MkDocs documentation
- Strict mode (fails on warnings)
- Uploads documentation artifacts

**5. Coverage Job**
- Merges coverage from all test jobs
- Uploads to Codecov
- Comments on PRs with coverage diff

**6. Status Check**
- Final gate
- Requires: Tests + Docs pass
- Lint failures are warnings (configurable)

### Triggering Workflows

```bash
# Automatic triggers
git push origin main           # Runs full workflow
git push origin feature-branch # Runs on PR
gh pr create                   # Triggers PR checks

# Manual trigger
gh workflow run test.yml
```

### Viewing Results

```bash
# CLI
gh run list
gh run view <run-id>

# Web
# Visit: https://github.com/AllenCell/biofile-segmentation/actions
```

**[SCREENSHOT PLACEHOLDER: GitHub Actions workflow status page]**

### Status Badges

Add to README.md:

```markdown
[![Tests](https://github.com/AllenCell/biofile-segmentation/actions/workflows/test.yml/badge.svg)](https://github.com/AllenCell/biofile-segmentation/actions/workflows/test.yml)
[![Coverage](https://codecov.io/gh/AllenCell/biofile-segmentation/branch/main/graph/badge.svg)](https://codecov.io/gh/AllenCell/biofile-segmentation)
[![Docs](https://img.shields.io/badge/docs-mkdocs-blue)](https://your-org.github.io/bfs2/)
[![Python](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org)
```

---

##  Writing Tests

### Test Structure (AAA Pattern)

```python
import pytest

def test_example_function():
    """Test example_function with typical input."""
    # ARRANGE: Set up test data
    input_data = create_test_input()
    expected_output = 42

    # ACT: Execute the function
    result = example_function(input_data)

    # ASSERT: Verify the result
    assert result == expected_output
```

### Using Fixtures

```python
def test_with_fixture(temp_output_dir):
    """Test using temporary directory fixture."""
    # temp_output_dir is automatically created and cleaned up
    output_file = temp_output_dir / "result.txt"

    # Use the fixture
    save_result(output_file, data)

    # Assert file was created
    assert output_file.exists()
```

**Available Fixtures (from conftest.py):**

| Fixture | Type | Purpose |
|---------|------|---------|
| `synthetic_3d_volume` | numpy.ndarray | 3D test volume (10, 100, 100) |
| `synthetic_4d_volume` | numpy.ndarray | 4D test volume (10, 2, 100, 100) |
| `synthetic_nuclei_series` | Tuple[ndarray, ndarray] | Time series with labels |
| `temp_output_dir` | Path | Temporary directory (auto-cleanup) |
| `sample_params` | Dict | Default parameter dictionary |
| `gpu_available` | bool | True if GPU/CuPy available |
| `skip_if_no_gpu` | None | Skips test if no GPU |

### Parametrized Tests

```python
@pytest.mark.parametrize("input_val,expected", [
    (10, 20),
    (5, 10),
    (0, 0),
    (-5, -10),
])
def test_double(input_val, expected):
    """Test doubling function with multiple inputs."""
    assert double(input_val) == expected
```

### Mocking External Dependencies

```python
from unittest.mock import Mock, patch

@patch('bfs2.preprocessing.denoise.subprocess.Popen')
def test_denoise_subprocess(mock_popen):
    """Test denoise subprocess call without actually running it."""
    # Setup mock
    mock_process = Mock()
    mock_process.wait.return_value = 0
    mock_process.stdout = ["Line 1\n", "Line 2\n"]
    mock_popen.return_value = mock_process

    # Run function
    exit_code, output = run_denoise_subprocess(["python", "script.py"])

    # Verify
    assert exit_code == 0
    assert len(output) == 2
    mock_popen.assert_called_once()
```

### GPU Tests

```python
@pytest.mark.gpu
def test_gpu_function(skip_if_no_gpu):
    """Test GPU-accelerated function."""
    import cupy as cp

    # GPU operations
    data_gpu = cp.array([1, 2, 3])
    result = gpu_accelerated_function(data_gpu)

    assert cp.all(result > 0)
```

### Best Practices

 **DO:**
- Use descriptive test names: `test_denoise_with_invalid_channel_raises_error`
- Test edge cases: empty input, None values, boundary conditions
- Use fixtures for common setup
- Mock external dependencies (file I/O, network, subprocess)
- Assert specific exceptions: `with pytest.raises(ValueError):`
- Keep tests focused: one concept per test

 **DON'T:**
- Test implementation details
- Use hard-coded file paths
- Depend on test execution order
- Leave print statements in tests
- Skip cleanup (use fixtures for auto-cleanup)
- Test multiple unrelated things in one test

---

##  Troubleshooting

### Common Issues

#### 1. Import Errors

**Problem:**
```
ImportError: cannot import name 'denoise_cp3' from 'bfs2.preprocessing'
```

**Solutions:**
```bash
# Install package in development mode
uv pip install --system -e .

# Verify installation
pip show bfs2

# Check PYTHONPATH
python -c "import sys; print('\n'.join(sys.path))"
```

#### 2. GPU Tests Failing

**Problem:**
```
ImportError: No module named 'cupy'
```

**Solutions:**
```bash
# Skip GPU tests
pytest -m "not gpu"

# Install CuPy (if you have CUDA)
pip install cupy-cuda11x  # Replace 11x with your CUDA version

# Verify GPU availability
python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceCount())"
```

#### 3. Timeout Errors

**Problem:**
```
FAILED tests/test_integration/test_pipeline_e2e.py::test_slow - Timeout >60s
```

**Solutions:**
```bash
# Increase timeout
pytest --timeout=120

# Disable timeout for specific test
pytest --timeout=0 tests/test_integration/test_pipeline_e2e.py

# Skip slow tests
pytest -m "not slow"
```

#### 4. Coverage Not Calculated

**Problem:**
```
Coverage.py warning: No data was collected.
```

**Solutions:**
```bash
# Ensure package is installed
uv pip install --system -e .

# Verify source path
pytest --cov=bfs2 --cov-report=term

# Check .coveragerc or pyproject.toml
cat pyproject.toml | grep -A 10 "\[tool.coverage"
```

#### 5. Windows Path Issues

**Problem:**
```
FileNotFoundError: [WinError 3] The system cannot find the path specified
```

**Solutions:**
```python
# Use Path objects instead of strings
from pathlib import Path
path = Path("tests/data/test.tif")  # Cross-platform

# Or use os.path.join
import os
path = os.path.join("tests", "data", "test.tif")
```

#### 6. Parallel Test Failures

**Problem:**
```
pytest -n auto fails but pytest works
```

**Solutions:**
```bash
# Use fewer workers
pytest -n 2

# Check for shared state issues (fixtures should be isolated)
# Avoid: Global variables, class-level state

# Run serially for debugging
pytest -n 0
```

### Platform-Specific Issues

**Windows:**
- Use `\\` or `/` for paths (Path() handles this automatically)
- Bash commands in tests may fail (use Python equivalents)
- Case-insensitive file systems

**macOS:**
- GPU tests will skip (no CUDA support)
- File paths are case-sensitive
- May need to install Xcode command-line tools

**Linux:**
- Best CI/CD support
- Fastest test execution
- GPU available on GitHub Actions GPU runners

---

##  Complete Command Reference

### Installation

```bash
# Install uv for fast package management
pip install uv

# Install test dependencies
uv pip install --system -r install/requirements/requirements-dev.txt

# Install package in dev mode
uv pip install --system -e .

# Install pre-commit hooks (optional)
pre-commit install
```

### Running Tests

```bash
# Basic
pytest                                    # All tests
pytest -v                                 # Verbose
pytest -vv                                # Extra verbose
pytest -s                                 # Show print statements
pytest -x                                 # Stop on first failure
pytest -k "denoise"                       # Run tests matching "denoise"

# By marker
pytest -m unit                            # Unit tests only
pytest -m integration                     # Integration tests
pytest -m "not slow"                      # Skip slow tests
pytest -m "unit and not gpu"              # Combine markers

# Specific files/functions
pytest tests/test_preprocessing/          # Directory
pytest tests/test_preprocessing/test_denoise.py  # File
pytest tests/test_preprocessing/test_denoise.py::test_parse_timepoint_range  # Function

# Coverage
pytest --cov=bfs2                         # Basic coverage
pytest --cov=bfs2 --cov-report=term       # Terminal report
pytest --cov=bfs2 --cov-report=html       # HTML report
pytest --cov=bfs2 --cov-report=xml        # XML (for Codecov)
pytest --cov=bfs2 --cov-report=term-missing  # Show missing lines

# Parallel
pytest -n auto                            # Auto-detect cores
pytest -n 4                               # Use 4 workers

# Re-run
pytest --lf                               # Last failed
pytest --ff                               # Failed first, then rest

# Debugging
pytest --pdb                              # Drop to debugger on failure
pytest --trace                            # Drop to debugger on start
pytest --tb=short                         # Short traceback
pytest --tb=long                          # Long traceback

# Timeouts
pytest --timeout=60                       # Fail if test > 60s
pytest --timeout=0                        # Disable timeout
```

### Coverage

```bash
# Generate reports
coverage run -m pytest
coverage report
coverage html
coverage xml

# View HTML report
open htmlcov/index.html  # macOS
xdg-open htmlcov/index.html  # Linux
start htmlcov/index.html  # Windows
```

### Pre-commit

```bash
# Install hooks
pre-commit install

# Run manually
pre-commit run --all-files

# Update hooks
pre-commit autoupdate
```

### CI/CD

```bash
# View workflow runs
gh run list

# View specific run
gh run view <run-id>

# Trigger manually
gh workflow run test.yml

# Download artifacts
gh run download <run-id>
```

---

##  Additional Resources

### Documentation
- **README_TESTING.md**: Original testing guide
- **docs/testing/**: Detailed testing documentation
- **MkDocs**: https://your-org.github.io/bfs2/testing/

### Tools Documentation
- **pytest**: https://docs.pytest.org/
- **pytest-cov**: https://pytest-cov.readthedocs.io/
- **Streamlit AppTest**: https://docs.streamlit.io/library/api-reference/app-testing
- **Selenium**: https://selenium-python.readthedocs.io/
- **Codecov**: https://docs.codecov.com/

### Contributing
- See CONTRIBUTING.md for test contribution guidelines
- All new features require tests (80%+ coverage)
- PRs must pass all CI/CD checks

---

##  Summary

**Testing Quick Reference:**

| Task | Command |
|------|---------|
| Run all tests | `pytest` |
| Fast tests only | `pytest -m unit` |
| With coverage | `pytest --cov=bfs2 --cov-report=html` |
| Parallel | `pytest -n auto` |
| Skip GPU/slow | `pytest -m "not gpu and not slow"` |

**Coverage Targets:**
- Overall: 80%+
- New code: 70%+
- Core modules: 90%+

**CI/CD:**
- Runs on push/PR
- Multi-OS, multi-Python
- ~5-8 minutes total

**Need Help?**
- See docs/testing/ for detailed guides
- Check troubleshooting section above
- Open issue on GitHub

---

**Test Count:** <!-- stat:test_functions -->17,000+<!-- /stat --> test functions across <!-- stat:test_files -->800+<!-- /stat --> files
**Python:** 3.13 (CI), 3.13-3.14 (supported)
**CI/CD:** GitHub Actions — Ubuntu + Windows, Codecov coverage
