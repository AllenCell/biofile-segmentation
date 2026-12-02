# Testing Troubleshooting

Solutions to common testing issues and problems.

## Table of Contents

- [Test Discovery Issues](#test-discovery-issues)
- [Test Execution Failures](#test-execution-failures)
- [Fixture Issues](#fixture-issues)
- [Marker Issues](#marker-issues)
- [Import and Module Issues](#import-and-module-issues)
- [Parallel Execution Issues](#parallel-execution-issues)
- [Coverage Issues](#coverage-issues)
- [GUI Testing Issues](#gui-testing-issues)
- [Performance Issues](#performance-issues)

---

## Test Discovery Issues

### No Tests Collected

**Symptom:**
```bash
$ pytest
collected 0 items
```

**Possible Causes & Solutions:**

**1. File naming issue**
```bash
# Bad naming (not discovered)
tests/crop_test.py       # Wrong: must start with 'test_'
tests/my_tests.py        # Wrong: must start with 'test_'

# Good naming (discovered)
tests/test_crop.py       # 
tests/test_my_feature.py # 
```

**2. Function naming issue**
```python
# Bad naming (not discovered)
def crop_test():          # Wrong: must start with 'test_'
def verify_crop():        # Wrong: must start with 'test_'

# Good naming (discovered)
def test_crop():          # 
def test_crop_coordinates():  # 
```

**3. Wrong directory**
```bash
# Check current directory
pwd

# Tests must be in 'tests/' directory
pytest tests/
```

**4. pytest.ini configuration issue**
```ini
# Check pytest.ini
[pytest]
testpaths = tests     # Must point to test directory
python_files = test_*.py
python_functions = test_*
```

---

### Tests Not in Expected Location

**Symptom:**
```bash
$ pytest tests/test_preprocessing/test_crop.py
ERROR: file or directory not found
```

**Solutions:**

**1. Check file exists**
```bash
ls tests/test_preprocessing/test_crop.py
```

**2. Use correct relative path**
```bash
# From project root
pytest tests/test_preprocessing/test_crop.py

# From tests directory
cd tests
pytest test_preprocessing/test_crop.py
```

**3. Use absolute path**
```bash
pytest /full/path/to/BFS/tests/test_preprocessing/test_crop.py
```

---

## Test Execution Failures

### Import Error in Tests

**Symptom:**
```python
ImportError: cannot import name 'apply_crop_to_volume' from 'bfs2.preprocessing.crop'
```

**Solution 1: Install package in editable mode**
```bash
# Ensure you're in the repo root (the directory holding pyproject.toml)
cd /path/to/BFS

# Install in editable mode
uv pip install --system -e .

# Verify installation - and verify WHICH checkout it resolved to
python -c "import bfs2; print(bfs2.__file__)"
```

!!! warning "The editable install may point at a different clone"
    `bfs2` is installed editable, and its `.pth` points at whichever clone was
    last `pip install -e`'d. Running from anywhere outside this repo can import
    a *different* checkout, so a test appears to pass against code you never
    changed. Always run `pytest` / `python -c` from the repo root (cwd wins on
    `sys.path`) and check `bfs2.__file__` before trusting a result.

    Note there is no importable `BFS` package — `BFS.py` at the repo root is the
    Streamlit entrypoint script, and `import BFS` executes it.

**Solution 2: Check PYTHONPATH**
```bash
# Add project root to PYTHONPATH
export PYTHONPATH="/path/to/BFS:$PYTHONPATH"

# Verify
python -c "import sys; print(sys.path)"
```

**Solution 3: Check you're in correct environment**
```bash
# Verify environment
which python
conda info --envs

# Activate correct environment
conda activate bfs2     # main env; bfs2-cp3 is the Cellpose 3 denoise env
```

---

### Assertion Failures

**Symptom:**
```python
AssertionError: assert [0] == [5]
```

**Debugging Steps:**

**1. Add verbose output**
```bash
pytest -vv test_file.py::test_function
```

**2. Use pytest -s to see print statements**
```python
def test_function():
    result = function()
    print(f"DEBUG: result = {result}")  # Will be shown with -s
    assert result == expected
```

```bash
pytest -s test_file.py::test_function
```

**3. Use -l to show local variables**
```bash
pytest -l test_file.py::test_function
```

**4. Use --pdb to drop into debugger**
```bash
pytest --pdb test_file.py::test_function
```

When test fails, you'll be in pdb:
```python
(Pdb) p result      # Print variable
(Pdb) p expected    # Print expected
(Pdb) c             # Continue
```

---

### Flaky Tests

**Symptom:**
Tests pass sometimes, fail other times (non-deterministic).

**Common Causes:**

**1. Timing issues**
```python
# Bad: Race condition
def test_async_operation():
    start_operation()
    result = get_result()  # May not be ready yet!
    assert result is not None
```

**Fix with timeout:**
```python
import time

def test_async_operation():
    start_operation()

    # Wait with timeout
    for _ in range(10):
        result = get_result()
        if result is not None:
            break
        time.sleep(0.1)

    assert result is not None
```

**2. Random data without seed**
```python
# Bad: Different random data each run
def test_with_random_data():
    data = np.random.rand(100)
    result = process(data)
    assert result > 0.5  # May fail sometimes!
```

**Fix with seed:**
```python
def test_with_random_data():
    np.random.seed(42)  # Reproducible
    data = np.random.rand(100)
    result = process(data)
    assert result > 0.5
```

**3. Test interdependence**
```python
# Bad: Tests affect each other
shared_data = []

def test_first():
    shared_data.append(1)
    assert len(shared_data) == 1

def test_second():
    # Fails if test_first ran first!
    assert len(shared_data) == 0
```

**Fix with fixtures:**
```python
@pytest.fixture
def fresh_data():
    """Each test gets fresh data."""
    return []

def test_first(fresh_data):
    fresh_data.append(1)
    assert len(fresh_data) == 1

def test_second(fresh_data):
    # Always gets empty list
    assert len(fresh_data) == 0
```

---

## Fixture Issues

### Fixture Not Found

**Symptom:**
```python
E       fixture 'synthetic_3d_volume' not found
```

**Solutions:**

**1. Check fixture is defined in conftest.py**
```bash
# Check conftest.py contains fixture
grep "def synthetic_3d_volume" tests/conftest.py
```

**2. Check conftest.py location**
```
tests/
├── conftest.py              #  Found by all tests
├── test_preprocessing/
│   ├── conftest.py          #  Found by test_preprocessing tests
│   └── test_crop.py
```

**3. Check import in conftest.py**
```python
# tests/conftest.py
import pytest
import numpy as np

@pytest.fixture
def synthetic_3d_volume():
    return np.zeros((10, 128, 128))
```

---

### Fixture Scope Issues

**Symptom:**
Fixture is recreated too often or shared unexpectedly.

**Understanding Scopes:**
- `function` (default): New fixture for each test
- `module`: Shared by all tests in module
- `session`: Shared by all tests

**Problem: Expensive fixture recreated many times**
```python
@pytest.fixture  # Default: function scope
def expensive_data():
    return load_large_dataset()  # Loads for EVERY test!
```

**Fix: Use module scope**
```python
@pytest.fixture(scope="module")
def expensive_data():
    return load_large_dataset()  # Loads once per module
```

**Problem: Mutable fixture shared between tests**
```python
@pytest.fixture(scope="module")
def shared_list():
    return []  # Tests will interfere with each other!

def test_1(shared_list):
    shared_list.append(1)
    assert len(shared_list) == 1

def test_2(shared_list):
    # Fails! list already has item from test_1
    assert len(shared_list) == 0
```

**Fix: Use function scope for mutable objects**
```python
@pytest.fixture  # Function scope (default)
def fresh_list():
    return []  # New list for each test
```

---

## Marker Issues

### Unknown Marker Warning

**Symptom:**
```
PytestUnknownMarkWarning: Unknown pytest.mark.mymarker
```

**Solution: Register marker in pytest.ini**
```ini
# pytest.ini
[pytest]
markers =
    unit: Unit tests
    integration: Integration tests
    gpu: GPU tests
    slow: Slow tests
    mymarker: My custom marker  # Add custom markers here
```

---

### Tests Not Skipped by Marker

**Symptom:**
```bash
$ pytest -m "not gpu"
# GPU tests still run!
```

**Solutions:**

**1. Check marker syntax**
```python
# Correct
@pytest.mark.gpu
def test_function():
    pass
```

**2. Check pytest command**
```bash
# Correct
pytest -m "not gpu"

# Wrong
pytest --skip gpu  # This doesn't work!
```

**3. Check marker is registered**
```bash
pytest --markers | grep gpu
```

---

## Import and Module Issues

### ModuleNotFoundError

**Symptom:**
```python
ModuleNotFoundError: No module named 'bfs2'
```

**Solution:**
```bash
# Install in editable mode (from the repo root)
uv pip install --system -e .

# Or add the repo root to PYTHONPATH
export PYTHONPATH="$(pwd):$PYTHONPATH"

# Verify - and confirm it resolved to THIS checkout
python -c "import bfs2; print(bfs2.__file__)"
```

---

### Circular Import

**Symptom:**
```python
ImportError: cannot import name 'X' from partially initialized module 'Y'
```

**Cause:**
```python
# module_a.py
from module_b import function_b

# module_b.py
from module_a import function_a  # Circular!
```

**Solution: Reorganize imports**
```python
# Move import inside function
def function_that_needs_b():
    from module_b import function_b  # Import only when needed
    function_b()
```

---

## Parallel Execution Issues

### Tests Fail with -n auto

**Symptom:**
Tests pass serially but fail with `pytest -n auto`

**Common Causes:**

**1. Shared file access**
```python
# Bad: Multiple workers write to same file
def test_output(tmp_path):
    output_file = Path("/tmp/output.txt")  # Fixed path!
    write_output(output_file)
    assert output_file.exists()
```

**Fix: Use tmp_path**
```python
def test_output(tmp_path):
    output_file = tmp_path / "output.txt"  # Unique per worker
    write_output(output_file)
    assert output_file.exists()
```

**2. Port conflicts**
```python
# Bad: All workers try to use port 8501
def test_server():
    start_server(port=8501)  # Conflict!
```

**Fix: Use random ports**
```python
import socket

def test_server():
    # Get random available port
    with socket.socket() as s:
        s.bind(('', 0))
        port = s.getsockname()[1]

    start_server(port=port)
```

**3. Global state**
```python
# Bad: Tests modify global state
global_var = 0

def test_1():
    global global_var
    global_var = 1
    assert global_var == 1

def test_2():
    # May fail if test_1 runs in parallel!
    assert global_var == 0
```

**Fix: Avoid global state, use fixtures**

---

## Coverage Issues

### Coverage Report Shows 0% (or no report at all)

**Symptom:**
```
CoverageWarning: Module BFS was never imported. (module-not-imported)
CoverageWarning: No data was collected. (no-data-collected)
CovReportWarning: Failed to generate report: No data to report.
```

**Cause:** the `--cov` argument names something that is never imported. The most
common mistake is `--cov=BFS`: there is no importable `BFS` package. The package
is **`bfs2`**; `BFS.py` at the repo root is the Streamlit entrypoint script.

**Solution:**
```bash
pytest --cov=bfs2 --cov-report=term-missing
```

**Other causes:**

**1. Wrong working directory** — run from the repo root so `bfs2` resolves to this
checkout:
```bash
cd /path/to/BFS
python -c "import bfs2; print(bfs2.__file__)"   # must print this repo's path
pytest --cov=bfs2
```

**2. Package not installed**
```bash
uv pip install --system -e .
```

**3. Stale `.coverage` data** — `rm -rf .coverage htmlcov/` and re-run. See
[Missing Coverage Data](coverage-reports.md#missing-coverage-data).

!!! danger "`--cov-source` is not a pytest-cov option"
    `pytest --cov=bfs2 --cov-source=bfs2` exits immediately with
    `error: unrecognized arguments: --cov-source=bfs2`. The source is the value of
    `--cov` itself; `[tool.coverage.run] source` in `pyproject.toml` sets the
    default.

---

### Coverage Report Missing Lines

**Symptom:**
Lines are showing as not covered, but you wrote tests for them.

**Debugging:**

**1. Verify test actually runs**
```python
def test_function():
    print("TEST RUNNING")  # Add print
    result = function()
    print(f"Result: {result}")  # Check output
    assert result is not None
```

```bash
pytest -s test_file.py::test_function
```

**2. Check coverage with -v to see which tests run**
```bash
pytest --cov=bfs2 --cov-report=term-missing -v
```

**3. Check HTML report for details**
```bash
pytest --cov=bfs2 --cov-report=html
open htmlcov/index.html
```

---

## GUI Testing Issues

### Streamlit AppTest Issues

**Symptom:**
```python
AttributeError: 'AppTest' object has no attribute 'text_input'
```

**Solutions:**

**1. Check Streamlit version**

`pyproject.toml` requires `streamlit>=1.62`. Quote the specifier — unquoted, `>=`
is a shell redirect that creates a file named `=1.62` and installs plain
`streamlit`:

```bash
uv pip install --system -U "streamlit>=1.62"
python -c "import streamlit; print(streamlit.__version__)"
```

**2. Call at.run() after widget interaction**
```python
at = AppTest.from_string(
    "from bfs2.ui.streamlit_app.examples import render_examples_page\n"
    "render_examples_page()"
)
at.run()  # Must run first

at.selectbox(key="examples_audience").select("Run pretrained models").run()
```

`AppTest.from_string` with a two-line driver that calls one page renderer is the
pattern the suite uses (`tests/test_ui/test_home_examples.py`) — it keeps each
test to the page under test and lets you seed `at.session_state` first.

**3. Check widget key/label**
```python
# Widget must exist in the page being rendered; prefer key= over label
at.selectbox(key="examples_audience")
```

---

## Performance Issues

### Tests Take Too Long

**Solutions:**

**1. Skip slow tests during development**
```bash
pytest -m "not slow"
```

**2. Run in parallel**
```bash
pytest -n auto
```

**3. Run subset of tests**
```bash
# Only unit tests
pytest -m unit

# Only one file
pytest tests/test_preprocessing/test_crop.py

# Only one test
pytest tests/test_preprocessing/test_crop.py::test_specific_function
```

**4. Use --lf to run only failed tests**
```bash
pytest --lf  # Last failed
```

---

### Out of Memory

**Symptom:**
```
MemoryError: Unable to allocate array
```

**Solutions:**

**1. Use smaller test data**
```python
# Instead of
volume = np.zeros((1000, 1024, 1024))  # Too large!

# Use
volume = np.zeros((10, 128, 128))  # Reasonable for testing
```

**2. Clean up after tests**
```python
@pytest.fixture
def large_data():
    data = allocate_large_data()
    yield data
    del data  # Clean up
    gc.collect()
```

**3. Run fewer tests in parallel**
```bash
pytest -n 2  # Instead of -n auto
```

---

## Debugging Tips

### General Debugging Strategy

1. **Isolate the failing test**
   ```bash
   pytest path/to/test_file.py::test_function -v
   ```

2. **Add verbose output**
   ```bash
   pytest -vv -s test_file.py::test_function
   ```

3. **Show local variables**
   ```bash
   pytest -l test_file.py::test_function
   ```

4. **Drop into debugger**
   ```bash
   pytest --pdb test_file.py::test_function
   ```

5. **Add breakpoint in code**
   ```python
   def test_function():
       result = function()
       breakpoint()  # Python 3.7+
       assert result == expected
   ```

---

### Using pdb

When in pdb debugger:
```python
(Pdb) p variable      # Print variable
(Pdb) pp variable     # Pretty-print variable
(Pdb) l               # List source code
(Pdb) n               # Next line
(Pdb) s               # Step into function
(Pdb) c               # Continue execution
(Pdb) q               # Quit
```

---

## Getting Help

If you're still stuck:

1. **Check existing issues:**
   - [GitHub Issues](https://github.com/AllenCell/biofile-segmentation/issues)

2. **Search pytest documentation:**
   - [Pytest docs](https://docs.pytest.org/)

3. **Ask in discussions:**
   - [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)

4. **Provide minimal reproducible example:**
   ```python
   import pytest
   import numpy as np

   def test_minimal_example():
       """Minimal example that reproduces issue."""
       data = np.zeros((10, 10))
       result = process(data)
       assert result is not None  # Fails here
   ```

5. **Include environment info:**
   ```bash
   pytest --version
   python --version
   pip list
   ```

---

## See Also

- [Running Tests](running-tests.md) - Test execution commands
- [Writing Tests](writing-tests.md) - Test writing guidelines
- [Test Fixtures](test-fixtures.md) - Fixture reference
- [Examples](examples.md) - Working test examples
