# Running Tests

Complete guide to executing tests in the BFS2 project.

## Basic Commands

### Run All Tests

`pytest.ini` already sets `addopts = -v --strict-markers --tb=short
--strict-config -ra --color=yes --showlocals`, so a bare `pytest` is already
verbose with short tracebacks and locals shown. Adding `-v`, `-l` or
`--tb=short` on the command line changes nothing.

```bash
# Simple run (verbose, per pytest.ini)
pytest

# Extra verbose (show full assertion diffs)
pytest -vv

# Quiet, overriding the configured -v
pytest -q
```

Collection alone is a quick sanity check that the environment is complete:

```bash
$ pytest --collect-only -q | tail -1
11605 tests collected in 22.16s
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

Counts measured 2026-09-25 with `pytest --co -q -m <marker>`; re-measure rather
than trusting them.

| Marker | Purpose | Count | Skip Condition |
|--------|---------|-------|----------------|
| `unit` | Fast, isolated tests | 11,048 | - |
| `integration` | Multi-component tests | 104 | - |
| `gui` | Streamlit / napari GUI components | 75 | Excluded by CI's marker filter |
| `gpu` | GPU-required tests | 50 | The `skip_if_no_gpu` fixture, when CuPy is unavailable |
| `personal_repo_only` | Reads a NEVER_SYNC path | 16 | Auto-skipped on the AllenCell mirror |
| `slow` | Tests >5 seconds | 3 | - |
| `requires_cellpose` | Needs Cellpose models | 0 | - |
| `requires_data` | Needs external data | 0 | - |

`requires_cellpose` and `requires_data` are registered in `pytest.ini` but no
test currently carries either one.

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
# Everything, including slow and GPU tests
pytest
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
---------- coverage: platform linux, python 3.13.0 -----------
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
```

Passing `--cov-report=html` alone already suppresses the terminal report.
There is no `term:skip` specifier — pytest-cov rejects it.

### Viewing HTML Reports

After running with `--cov-report=html`:

```bash
# macOS
open htmlcov/index.html

# Linux
xdg-open htmlcov/index.html

# Windows
start htmlcov/index.html

# Or just navigate to: file:///path/to/BFS/htmlcov/index.html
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

### Detect CPU Cores

```bash
# One worker per logical CPU (what CI uses)
pytest -n logical
```

Prefer `-n logical` over `-n auto`. `psutil` is installed, and xdist's `auto`
then resolves to `psutil.cpu_count(logical=False)` — *physical* cores. A hosted
2-vCPU runner reports 1 physical core, so `auto` spawns a single worker: all of
xdist's IPC overhead with none of the parallelism. `.github/workflows/test.yml`
says so in a comment and deliberately does not use `auto`.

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
pytest -n logical --cov=bfs2 --cov-report=html
```

`--dist loadfile` (what CI pairs with `-n logical`) keeps every test from one
file on one worker, so module-level state and monkeypatched globals behave as
they do serially.

## Output Control

### Verbosity

`pytest.ini`'s `addopts` already supplies `-v`, `--tb=short` and
`--showlocals`, so those three flags are no-ops on the command line. What still
changes the output:

```bash
# Extra verbose (full assertion diffs)
pytest -vv

# Quiet (overrides the configured -v)
pytest -q

# Show captured stdout/stderr
pytest -s
```

### Progress Display

`--tb=short` is the configured default; pass one of these to override it.

```bash
# One line per failure
pytest --tb=line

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
# Report xfail results as if the tests were not marked xfail
pytest --runxfail
```

There is no `--no-skip` option; pytest rejects it. A test skipped by
`pytest.skip()` or `skipif` can only be forced to run by changing its condition.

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
pytest -n logical -m "not gpu and not slow" --cov=bfs2 --cov-report=term
```

### Full Test Suite

```bash
# Everything, with coverage, parallel
pytest -n logical --cov=bfs2 --cov-report=html --cov-report=term-missing

# View results
open htmlcov/index.html
```

### CI/CD Simulation

The CPU job in `.github/workflows/test.yml` runs exactly this:

```bash
pytest tests/ -m "not slow and not gpu and not requires_cellpose and not gui" \
  -n logical --dist loadfile \
  --cov=bfs2 --cov-report=xml --cov-report=term \
  --junitxml=junit.xml \
  --ignore=tests/test_segmentation/test_cellpose_wrapper.py \
  --maxfail=5
```

The GPU tests live in a separate workflow, `.github/workflows/gpu-tests.yml`:

```bash
pytest tests/ -m "(gpu or requires_cellpose) and not gui"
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

```

## Configuration Files

### pytest.ini

Located at the project root. It registers all eight markers, and its `addopts`
is why a bare `pytest` is already verbose:

```ini
[pytest]
testpaths = tests
python_files = test_*.py

addopts =
    -v
    --strict-markers
    --tb=short
    --strict-config
    -ra
    --color=yes
    --showlocals

markers =
    unit: Unit tests (fast, no external dependencies)
    integration: Integration tests (may require files or external processes)
    gpu: Tests requiring GPU/CuPy (skipped if GPU not available)
    slow: Tests taking > 5 seconds to run
    gui: Tests for Napari/Streamlit GUI components
    requires_cellpose: Tests that need Cellpose models downloaded
    requires_data: Tests that need sample data files
    personal_repo_only: Reads a NEVER_SYNC path; skipped on the AllenCell mirror
```

`--strict-markers` means an unregistered marker is an error, so a new marker has
to be added here first.

### pyproject.toml

Coverage configuration:
```toml
[tool.coverage.run]
source = ["bfs2"]
omit = [
    "*/tests/*",
    "*/test_*.py",
    "*/__pycache__/*",
    "*/site-packages/*",
]

[tool.coverage.report]
precision = 2
show_missing = true
skip_covered = false
```

The Codecov gates live in `.codecov.yml`: patch target 50%, project target
`auto` with a 2% threshold, plus an `ignore` list that excludes `bfs2/ui/`,
`bfs2/visualization/` and the GPU-only modules.

## Tips and Tricks

### Speed Up Test Runs

1. **Use parallel execution:** `pytest -n logical`
2. **Skip slow tests during development:** `pytest -m "not slow"`
3. **Use `--lf` to re-run only failed tests**
4. **Cache fixtures:** Use `scope="session"` for expensive fixtures

### Better Output

1. **Use `-s` to see print statements:** `pytest -s`
2. **Use `-vv` for full assertion diffs:** `pytest -vv`
3. **Use `--tb=long` when `--tb=short` hides the frame you need**

(`-v`, `-l` and `--tb=short` are already in `pytest.ini`'s `addopts`.)

### Coverage Tips

1. **Focus on changed modules:** `pytest --cov=bfs2.preprocessing tests/test_preprocessing/`
2. **Check missing lines:** `--cov-report=term-missing`
3. **Interactive exploration:** Use HTML report
4. **Thresholds:** the pass/fail gates are in `.codecov.yml`, not `pyproject.toml`

## Common Command Combinations

```bash
# Development: Fast iteration
pytest -m unit -x -v

# Pre-commit: Quick validation
pytest -n logical -m "not slow and not gpu" --cov=bfs2 --cov-report=term

# Full local test: Everything
pytest -n logical --cov=bfs2 --cov-report=html

# Debug single test: Maximum detail
pytest path/to/test::test_function -vv -s --pdb

# CI simulation: what the CPU job runs (see "CI/CD Simulation" above)
pytest tests/ -m "not slow and not gpu and not requires_cellpose and not gui" -n logical --dist loadfile

# Re-run failed: After fixing bugs
pytest --lf -v
```

## Next Steps

- See [Test Types](test-types.md) to understand different test categories
- Read [Coverage Reports](coverage-reports.md) for interpreting results
- Check [Troubleshooting](troubleshooting.md) if you encounter issues
- Review [Writing Tests](writing-tests.md) to contribute new tests
