# Running Tests

Complete guide to executing tests in the BFS2 project.

## Basic Commands

### Run All Tests

```bash
# Simple run
pytest

# With verbose output
pytest -v

# Extra verbose (show individual assertions)
pytest -vv
```

**Expected output:**
```
============================= test session starts ==============================
platform win32 -- Python 3.12.0, pytest-8.3.4, pluggy-1.5.0
rootdir: C:\Users\derek\bfs2_refactor
plugins: cov-6.0.0, xdist-3.5.0, timeout-2.3.1
collected 1452 items

tests/test_preprocessing/ ................................................ [  3%]
tests/test_segmentation/ ................................................. [ 10%]
tests/test_tracking/ ..................................................... [ 18%]
tests/test_features/ ..................................................... [ 31%]
tests/test_integration/ .................................................. [ 33%]
tests/test_io/ ........................................................... [ 44%]
tests/test_postprocessing/ ............................................... [ 50%]
tests/test_ui/ ........................................................... [ 58%]
tests/test_utils/ ........................................................ [ 75%]
tests/ .................................................................. [100%]

============================ 1452 passed in 45.12s =============================
```

### Run Specific Tests

```bash
# Specific file
pytest tests/test_preprocessing/test_denoise.py

# Specific directory
pytest tests/test_preprocessing/

# Specific test function
pytest tests/test_preprocessing/test_denoise.py::test_parse_timepoint_range_single

# Multiple specific tests
pytest tests/test_preprocessing/test_denoise.py::test_parse_timepoint_range_single \
       tests/test_preprocessing/test_crop.py::test_calculate_test_crop_coords_basic
```

### Filter by Name Pattern

```bash
# Tests matching keyword
pytest -k "denoise"

# Tests matching multiple keywords (OR)
pytest -k "denoise or crop"

# Tests matching multiple keywords (AND)
pytest -k "denoise and parse"

# Tests NOT matching keyword
pytest -k "not slow"
```

## Test Markers

### Available Markers

| Marker | Purpose | Count | Skip Condition |
|--------|---------|-------|----------------|
| `unit` | Fast, isolated tests | 83 | - |
| `integration` | Multi-component tests | 43 | - |
| `gui` | GUI/browser tests | 20 | - |
| `gpu` | GPU-required tests | 5 | No CuPy/GPU |
| `slow` | Tests >5 seconds | 15 | - |
| `requires_cellpose` | Needs Cellpose models | 8 | No models |
| `requires_data` | Needs external data | 3 | No data |

### Using Markers

```bash
# Run unit tests only
pytest -m unit

# Run integration tests
pytest -m integration

# Run GUI tests
pytest -m gui

# Skip GPU tests (for CI without GPU)
pytest -m "not gpu"

# Skip slow tests
pytest -m "not slow"

# Combine markers (AND)
pytest -m "unit and not slow"

# Combine markers (OR)
pytest -m "unit or integration"

# Complex combination
pytest -m "unit and not (gpu or slow)"
```

### Marker Examples

**Fast development cycle:**
```bash
# Only fast unit tests
pytest -m "unit and not slow"
```

**Pre-commit check:**
```bash
# All tests except GPU and slow
pytest -m "not gpu and not slow"
```

**Full local test:**
```bash
# Everything including slow tests
pytest -m "not requires_data"
```

## Coverage Options

### Basic Coverage

```bash
# Run with coverage (terminal report)
pytest --cov=bfs2

# Specify coverage source
pytest --cov=bfs2.preprocessing

# Multiple sources
pytest --cov=bfs2.preprocessing --cov=bfs2.segmentation
```

**Expected output:**
```
---------- coverage: platform win32, python 3.12.0 -----------
Name                                    Stmts   Miss  Cover
-------------------------------------------------------------
bfs2/__init__.py                           5      0   100%
bfs2/preprocessing/crop.py                89      5    94%
bfs2/preprocessing/denoise.py            156     12    92%
-------------------------------------------------------------
TOTAL                                    538     43    92%
```

### Coverage Report Formats

```bash
# Terminal report with missing lines
pytest --cov=bfs2 --cov-report=term-missing

# HTML report (detailed, interactive)
pytest --cov=bfs2 --cov-report=html

# XML report (for Codecov/CI)
pytest --cov=bfs2 --cov-report=xml

# Multiple formats
pytest --cov=bfs2 --cov-report=term --cov-report=html --cov-report=xml

# No terminal output (only files)
pytest --cov=bfs2 --cov-report=html --cov-report=term:skip
```

### Viewing HTML Reports

After running with `--cov-report=html`:

```bash
# macOS
open htmlcov/index.html

# Linux
xdg-open htmlcov/index.html

# Windows
start htmlcov/index.html

# Or just navigate to: file:///path/to/bfs2_refactor/htmlcov/index.html
```

### Coverage for Specific Modules

```bash
# Only preprocessing module
pytest --cov=bfs2.preprocessing --cov-report=html tests/test_preprocessing/

# Only denoise submodule
pytest --cov=bfs2.preprocessing.denoise tests/test_preprocessing/test_denoise.py

# Exclude certain files
pytest --cov=bfs2 --cov-config=pyproject.toml
```

## Parallel Execution

### Auto-Detect CPU Cores

```bash
# Automatically use all available cores
pytest -n auto

# Faster execution for large test suites
# Example: 1,400+ tests in 45s (serial) → 12s (parallel on 8 cores)
```

### Specify Worker Count

```bash
# Use 2 workers
pytest -n 2

# Use 4 workers
pytest -n 4

# Use 8 workers
pytest -n 8

# Serial execution (useful for debugging)
pytest -n 0
```

### Parallel + Coverage

```bash
# Combine parallel execution with coverage
pytest -n auto --cov=bfs2 --cov-report=html
```

**Performance Comparison:**

| Workers | Time | Speedup |
|---------|------|---------|
| 1 | 75s | 1.0x |
| 2 | 42s | 1.8x |
| 4 | 24s | 3.1x |
| auto (8) | 18s | 4.2x |

## Output Control

### Verbosity

```bash
# Normal output
pytest

# Verbose (show test names)
pytest -v

# Extra verbose (show parameters, fixtures)
pytest -vv

# Quiet (minimal output)
pytest -q

# Show local variables on failure
pytest -l

# Show captured stdout/stderr
pytest -s
```

### Progress Display

```bash
# Percentage progress
pytest --tb=short

# Show dots for each test
pytest -v --tb=line

# Show full tracebacks
pytest --tb=long

# No traceback
pytest --tb=no
```

## Failure Handling

### Stop on Failure

```bash
# Stop after first failure
pytest -x

# Stop after 3 failures
pytest --maxfail=3
```

### Re-run Failed Tests

```bash
# Run only tests that failed last time
pytest --lf  # --last-failed

# Run failed tests first, then all others
pytest --ff  # --failed-first

# Clear cache and run all
pytest --cache-clear
```

### Debugging

```bash
# Drop to debugger (pdb) on failure
pytest --pdb

# Drop to debugger on test start
pytest --trace

# Show full diff on assertion errors
pytest -vv
```

## Timeout Configuration

### Global Timeout

```bash
# Fail if any test takes > 60 seconds
pytest --timeout=60

# Disable timeout
pytest --timeout=0
```

### Per-Test Timeout

In test file:
```python
@pytest.mark.timeout(30)
def test_slow_operation():
    """This test must complete in 30 seconds."""
    # ...
```

## Selection and Filtering

### By Collection

```bash
# Collect tests without running
pytest --collect-only

# Show fixture setup
pytest --setup-show

# Show fixture dependencies
pytest --fixtures
```

### By Status

```bash
# Only run tests marked as @pytest.mark.skip
pytest --runxfail

# Don't skip any tests
pytest --no-skip
```

## Practical Examples

### Development Workflow

```bash
# Quick iteration: fast tests only
pytest -m "unit and not slow" -x

# Check your changes: specific module
pytest tests/test_preprocessing/test_denoise.py -v

# Before commit: all fast tests with coverage
pytest -m "not slow" --cov=bfs2 --cov-report=term-missing
```

### Pre-Commit Checks

```bash
# Fast, comprehensive check
pytest -n auto -m "not gpu and not slow" --cov=bfs2 --cov-report=term
```

### Full Test Suite

```bash
# Everything, with coverage, parallel
pytest -n auto --cov=bfs2 --cov-report=html --cov-report=term-missing

# View results
open htmlcov/index.html
```

### CI/CD Simulation

```bash
# Simulate Ubuntu CI
pytest -n auto -m "not requires_data" --cov=bfs2 --cov-report=xml

# Simulate Windows CI  (without GPU)
pytest -m "not gpu and not requires_data" --cov=bfs2 --cov-report=xml
```

### Debugging Specific Failure

```bash
# Run single test with full output and debugger
pytest tests/test_preprocessing/test_denoise.py::test_specific_function -vv -s --pdb
```

## Environment Variables

```bash
# Set pytest options via environment
export PYTEST_ADDOPTS="-v --tb=short"
pytest  # Uses verbose mode and short tracebacks

# Disable pytest plugins
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

# Set coverage options
export COV_CORE_SOURCE=bfs2
```

## Configuration Files

### pytest.ini

Located at project root:
```ini
[pytest]
testpaths = tests
python_files = test_*.py
markers =
    unit: Unit tests
    integration: Integration tests
    gpu: GPU tests
```

### pyproject.toml

Coverage configuration:
```toml
[tool.coverage.run]
source = ["bfs2"]
omit = ["*/tests/*"]

[tool.coverage.report]
precision = 2
show_missing = true
```

## Tips and Tricks

### Speed Up Test Runs

1. **Use parallel execution:** `pytest -n auto`
2. **Skip slow tests during development:** `pytest -m "not slow"`
3. **Use `--lf` to re-run only failed tests**
4. **Cache fixtures:** Use `scope="session"` for expensive fixtures

### Better Output

1. **Use `-v` for test names:** `pytest -v`
2. **Use `-s` to see print statements:** `pytest -s`
3. **Use `-l` to show local variables on failure:** `pytest -l`
4. **Use `--tb=short` for concise tracebacks**

### Coverage Tips

1. **Focus on changed modules:** `pytest --cov=bfs2.preprocessing tests/test_preprocessing/`
2. **Check missing lines:** `--cov-report=term-missing`
3. **Interactive exploration:** Use HTML report
4. **Set thresholds:** Configure in `pyproject.toml`

## Common Command Combinations

```bash
# Development: Fast iteration
pytest -m unit -x -v

# Pre-commit: Quick validation
pytest -n auto -m "not slow and not gpu" --cov=bfs2 --cov-report=term

# Full local test: Everything
pytest -n auto --cov=bfs2 --cov-report=html

# Debug single test: Maximum detail
pytest path/to/test::test_function -vv -s --pdb

# CI simulation: What CI will run
pytest -n auto -m "not requires_data" --cov=bfs2 --cov-report=xml --cov-report=term

# Re-run failed: After fixing bugs
pytest --lf -v
```

## Next Steps

- See [Test Types](test-types.md) to understand different test categories
- Read [Coverage Reports](coverage-reports.md) for interpreting results
- Check [Troubleshooting](troubleshooting.md) if you encounter issues
- Review [Writing Tests](writing-tests.md) to contribute new tests
