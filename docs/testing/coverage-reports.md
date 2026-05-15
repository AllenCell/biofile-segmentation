# Coverage Reports

Understanding and interpreting test coverage metrics for BFS2.

## What is Coverage?

**Code coverage** measures which lines of code are executed during test runs. It helps identify:
- ✅ Well-tested code
- ⚠️ Partially tested code
- ❌ Untested code

## Coverage Targets

| Level | Target | Current | Status |
|-------|--------|---------|--------|
| **Overall Project** | 80% | 92% | ✅ Exceeds |
| **New Code (PRs)** | 70% | - | ✅ Enforced |
| **Preprocessing** | 90% | 94% | ✅ Exceeds |
| **Segmentation** | 80% | 76% | 🔄 In Progress |
| **Tracking** | 80% | 72% | 🔄 In Progress |
| **Features** | 80% | 68% | ⚠️ Needs Work |

## Generating Coverage Reports

### Quick Start

```bash
# Run tests with coverage
pytest --cov=bfs2 --cov-report=html

# View HTML report
open htmlcov/index.html  # macOS
xdg-open htmlcov/index.html  # Linux
start htmlcov/index.html  # Windows
```

### Report Formats

```bash
# Terminal report (quick overview)
pytest --cov=bfs2 --cov-report=term

# Terminal with missing lines
pytest --cov=bfs2 --cov-report=term-missing

# HTML report (detailed, interactive)
pytest --cov=bfs2 --cov-report=html

# XML report (for Codecov, CI)
pytest --cov=bfs2 --cov-report=xml

# All formats
pytest --cov=bfs2 --cov-report=term --cov-report=html --cov-report=xml
```

## Terminal Output

### Basic Terminal Report

```bash
$ pytest --cov=bfs2 --cov-report=term
```

**Output:**
```
---------- coverage: platform win32, python 3.11.0 -----------
Name                                    Stmts   Miss  Cover
-------------------------------------------------------------
bfs2/__init__.py                           5      0   100%
bfs2/preprocessing/__init__.py             8      0   100%
bfs2/preprocessing/crop.py                89      5    94%
bfs2/preprocessing/denoise.py            156     12    92%
bfs2/preprocessing/black_reference.py    201     18    91%
bfs2/preprocessing/z_attenuation.py       87      8    91%
bfs2/segmentation/__init__.py             12      2    83%
bfs2/segmentation/cellpose_wrapper.py    234     45    81%
bfs2/tracking/__init__.py                  9      1    89%
bfs2/tracking/nucleus_tracker.py         312     68    78%
-------------------------------------------------------------
TOTAL                                   1113    159    86%
```

**Column Meanings:**

| Column | Meaning | Interpretation |
|--------|---------|----------------|
| **Name** | Module/file path | Location of code |
| **Stmts** | Total executable statements | Lines that can be tested |
| **Miss** | Missed statements | Lines not covered by tests |
| **Cover** | Coverage percentage | (Stmts - Miss) / Stmts × 100% |

### Terminal Report with Missing Lines

```bash
$ pytest --cov=bfs2 --cov-report=term-missing
```

**Output:**
```
Name                                    Stmts   Miss  Cover   Missing
-----------------------------------------------------------------------
bfs2/preprocessing/crop.py                89      5    94%   45-49
bfs2/preprocessing/denoise.py            156     12    92%   234-240, 301-305
bfs2/preprocessing/black_reference.py    201     18    91%   145-150, 287-295
-----------------------------------------------------------------------
```

**Missing column** shows specific line numbers not covered by tests.

## HTML Coverage Report

### Overview Page

**[SCREENSHOT PLACEHOLDER: Coverage HTML report index page]**

**Key sections:**

1. **Coverage Summary**
   - Total coverage percentage
   - Number of statements/missing
   - Module breakdown

2. **Module List**
   - Each file with color coding:
     - 🟢 Green (≥90%): Excellent coverage
     - 🟡 Yellow (70-89%): Good coverage
     - 🔴 Red (<70%): Needs attention

3. **Search**
   - Filter modules by name
   - Quick navigation

### Detailed File View

Click any module to see line-by-line coverage:

**[SCREENSHOT PLACEHOLDER: Detailed file coverage view]**

**Color coding:**
- 🟢 **Green lines**: Covered by tests
- 🔴 **Red lines**: Not covered
- 🟡 **Yellow lines**: Partially covered (branches)

**Example:**
```python
45  def calculate_crop(volume, percentage):  # GREEN
46      if percentage < 10:                # YELLOW (one branch not tested)
47          raise ValueError()              # RED (not covered)
48      return crop_volume(volume)         # GREEN
```

### Interpreting the Report

#### High Coverage (≥90%)

```
bfs2/preprocessing/crop.py: 94%
```

**What it means:**
- ✅ Well-tested module
- ✅ Most code paths covered
- ✅ Low risk of bugs

**Action:** Maintain coverage in new changes

#### Moderate Coverage (70-89%)

```
bfs2/segmentation/cellpose_wrapper.py: 81%
```

**What it means:**
- ⚠️ Some untested code
- ⚠️ Risk of edge case bugs
- ⚠️ May need more tests

**Action:** Add tests for missing lines

#### Low Coverage (<70%)

```
bfs2/features/measurements.py: 65%
```

**What it means:**
- ❌ Significant untested code
- ❌ High risk of bugs
- ❌ Needs attention

**Action:** Priority for new tests

## Codecov Dashboard

### Web Interface

After pushing to GitHub, view coverage on Codecov:

**URL:** `https://codecov.io/gh/your-org/bfs2`

**[SCREENSHOT PLACEHOLDER: Codecov dashboard]**

**Features:**
- Coverage trends over time
- PR coverage diff
- File tree view
- Commit history
- Branch comparison

### PR Comments

Codecov automatically comments on PRs:

```markdown
## Codecov Report
Coverage: 86.2% (-0.3%) compared to main

| Files Changed | Coverage Δ |
|---------------|-----------|
| bfs2/preprocessing/denoise.py | 92.1% (+2.1%) |
| bfs2/segmentation/roi.py | 78.4% (-5.2%) |

ℹ️ View full report at codecov.io
```

### Coverage Diff

Shows which lines are covered/uncovered in your PR:

**[SCREENSHOT PLACEHOLDER: Codecov diff view]**

- 🟢 New covered lines
- 🔴 New uncovered lines
- ⚪ Unchanged lines

## Branch Coverage

### What are Branches?

**Branches** are decision points in code:

```python
if condition:  # Branch point
    do_something()  # Branch 1
else:
    do_other()     # Branch 2
```

### Viewing Branch Coverage

```bash
pytest --cov=bfs2 --cov-report=term --cov-branch
```

**Output:**
```
Name                    Stmts   Miss Branch BrPart  Cover
----------------------------------------------------------
bfs2/preprocessing/crop.py    89      5     24      3    92%
```

**New columns:**
- **Branch**: Total branch points
- **BrPart**: Partially covered branches (one path not tested)

### Improving Branch Coverage

**Problem:**
```python
def process(data, mode="auto"):
    if mode == "auto":         # ✅ Tested
        return auto_process()
    elif mode == "manual":     # ❌ Not tested
        return manual_process()
    else:
        raise ValueError()     # ❌ Not tested
```

**Coverage:** 66% (2/3 branches)

**Solution:** Add tests for all branches:
```python
def test_process_auto():
    assert process(data, "auto") == expected

def test_process_manual():
    assert process(data, "manual") == expected

def test_process_invalid():
    with pytest.raises(ValueError):
        process(data, "invalid")
```

**New Coverage:** 100% (3/3 branches)

## Analyzing Coverage Gaps

### Finding Untested Code

1. **Generate HTML report:**
   ```bash
   pytest --cov=bfs2 --cov-report=html
   open htmlcov/index.html
   ```

2. **Sort by coverage** (click "Cover" column header)

3. **Click low-coverage files** to see missing lines

4. **Add tests for critical paths**

### Prioritizing Coverage Work

**High Priority:**
1. Error handling code
2. Data validation
3. Edge cases
4. Security-critical code

**Medium Priority:**
1. Common code paths
2. API interfaces
3. Configuration handling

**Low Priority:**
1. Debug logging
2. Print statements
3. Documentation examples

### Example Analysis

```python
# Low coverage: 45%
def load_image(path, validate=True):
    """Load image from file."""
    # Lines 10-15: ✅ Covered (basic loading)
    img = imread(path)

    # Lines 17-25: ❌ Not covered (validation)
    if validate:
        if img.ndim != 3:
            raise ValueError("Expected 3D image")
        if img.dtype != np.uint16:
            raise ValueError("Expected uint16")

    # Lines 27-30: ❌ Not covered (error handling)
    except FileNotFoundError:
        logger.error(f"File not found: {path}")
        raise

    return img
```

**Coverage gaps:**
- ❌ Validation logic (lines 17-25)
- ❌ Error handling (lines 27-30)

**Fix:** Add tests:
```python
def test_load_image_basic():
    """Test basic image loading."""
    img = load_image("test.tif")
    assert img is not None

def test_load_image_invalid_dims():
    """Test validation: wrong dimensions."""
    with pytest.raises(ValueError, match="Expected 3D"):
        load_image("2d_image.tif", validate=True)

def test_load_image_invalid_dtype():
    """Test validation: wrong dtype."""
    with pytest.raises(ValueError, match="Expected uint16"):
        load_image("uint8_image.tif", validate=True)

def test_load_image_not_found():
    """Test file not found error."""
    with pytest.raises(FileNotFoundError):
        load_image("nonexistent.tif")
```

**New coverage:** 95%

## Coverage Configuration

### pyproject.toml

```toml
[tool.coverage.run]
source = ["bfs2"]
omit = [
    "*/tests/*",
    "*/test_*.py",
    "*/__pycache__/*",
]

[tool.coverage.report]
precision = 2
show_missing = true
skip_covered = false
exclude_lines = [
    "pragma: no cover",
    "def __repr__",
    "raise AssertionError",
    "raise NotImplementedError",
    "if __name__ == .__main__.:",
    "if TYPE_CHECKING:",
    "@abstractmethod",
]

[tool.coverage.html]
directory = "htmlcov"
```

### Excluding Code from Coverage

**Temporary exclusion:**
```python
def debug_function():  # pragma: no cover
    """Debug only, not covered by tests."""
    print("Debug info")
```

**Type checking code:**
```python
if TYPE_CHECKING:
    # This block is excluded automatically
    from typing import Protocol
```

**Abstract methods:**
```python
from abc import abstractmethod

@abstractmethod
def process(self):  # Excluded automatically
    """Subclasses must implement."""
```

## Best Practices

### DO

✅ **Aim for 80%+ overall coverage**
✅ **Focus on critical code paths**
✅ **Test edge cases and errors**
✅ **Use coverage to find gaps**
✅ **Review coverage in PRs**

### DON'T

❌ **Don't aim for 100% blindly**
❌ **Don't test for test's sake**
❌ **Don't ignore low-coverage warnings**
❌ **Don't exclude large code blocks**
❌ **Don't skip error handling tests**

### Coverage ≠ Quality

**High coverage doesn't guarantee:**
- Correct behavior
- Good test design
- Bug-free code
- Complete requirements coverage

**Good tests should:**
- Test behavior, not implementation
- Cover edge cases
- Be maintainable
- Run fast
- Be deterministic

## Troubleshooting

### Coverage Not Calculated

**Problem:**
```
Coverage.py warning: No data was collected.
```

**Solutions:**
```bash
# Ensure package installed
pip install -e .

# Verify source path
pytest --cov=bfs2 --cov-report=term-missing

# Check configuration
cat pyproject.toml
```

### Missing Coverage Data

**Problem:** Some modules show 0% coverage incorrectly

**Solution:**
```bash
# Clear coverage cache
rm -rf .coverage htmlcov/

# Re-run with clean slate
pytest --cov=bfs2 --cov-report=html
```

### HTML Report Not Generated

**Problem:** `htmlcov/` directory empty

**Solution:**
```bash
# Ensure pytest-cov installed
pip install pytest-cov

# Generate report explicitly
pytest --cov=bfs2 --cov-report=html

# Check for errors in output
```

## Next Steps

- See [Running Tests](running-tests.md) for execution commands
- Read [Writing Tests](writing-tests.md) to improve coverage
- Check [Troubleshooting](troubleshooting.md) for common issues
- Review [CI/CD](ci-cd.md) for automated coverage checks
