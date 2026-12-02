# CI/CD Integration

Guide to continuous integration and deployment for BFS2 testing infrastructure.

## Overview

BFS2 uses **GitHub Actions** for continuous integration, running automated tests on every push and pull request to ensure code quality and prevent regressions.

```mermaid
graph LR
    A[Push/PR] --> B[GitHub Actions]
    B --> C[Unit Tests]
    B --> D[Integration Tests]
    B --> E[Linting]
    B --> F[Type Check]
    B --> G[Build Docs]

    C --> H{All Pass?}
    D --> H
    E --> H
    F --> H
    G --> H

    H -->|Yes| I[ Merge OK]
    H -->|No| J[ Fix Required]

    style I fill:#90EE90
    style J fill:#FFB6C1
```

---

## GitHub Actions Workflow

### Configuration File

Located at [.github/workflows/test.yml](https://github.com/AllenCell/biofile-segmentation/blob/main/.github/workflows/test.yml)

### Workflow Triggers

```yaml
on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main, develop]
  schedule:
    - cron: '0 0 * * 0'  # Weekly on Sunday
```

**Triggers:**
-  Every push to `main` or `develop`
-  Every pull request to `main` or `develop`
-  Weekly scheduled run (catch external dependency issues)
-  Manual workflow dispatch

---

## Test Matrix

### Platform × Python Version Matrix

```yaml
# Two parallel test jobs (lint runs first as a gate)
test-linux:
  runs-on: ubuntu-latest
  needs: lint
  steps:
    - uses: actions/setup-python@v5
      with:
        python-version: '3.13'

test-windows:
  runs-on: windows-latest
  needs: lint
  steps:
    - uses: actions/setup-python@v5
      with:
        python-version: '3.13'
```

**Runs 2 parallel test jobs after lint:**
-  Ubuntu latest × Python 3.13
-  Windows latest × Python 3.13

> macOS isn't currently in the CI matrix, but is supported locally.

### Why Matrix Testing?

- **Cross-Platform:** Catch platform-specific issues (path separators, line endings, GPU detection)
- **Python Versions:** Pinned to 3.13 in CI; the package supports 3.13 - 3.14
- **Dependency Variations:** Different platforms may have different dependency versions

---

## CI Jobs

### Job 1: Unit & Integration Tests

**What it does:**
- Runs unit tests (fast, isolated)
- Runs integration tests (multi-component)
- Skips GPU tests (no GPU in CI)
- Skips slow tests (for speed)

**Steps:**
```yaml
- name: Checkout code
  uses: actions/checkout@v3

- name: Set up Python
  uses: actions/setup-python@v4
  with:
    python-version: ${{ matrix.python-version }}

- name: Install dependencies
  run: |
- name: Install CI dependencies (lightweight, no GPU packages)
  run: |
    uv pip install -r install/requirements/requirements-ci.txt
    uv pip install -r install/requirements/requirements-dev.txt

- name: Install package in development mode
  run: uv pip install -e . --no-deps

- name: Run tests
  run: |
    pytest tests/ -m "not slow and not gpu and not requires_cellpose and not gui" \
      -n logical --dist loadfile \
      --cov=bfs2 --cov-report=xml --cov-report=term \
      --junitxml=junit.xml \
      --ignore=tests/test_segmentation/test_cellpose_wrapper.py \
      --maxfail=5
```

Note `requirements-ci.txt`, not `requirements.txt`: the CI job deliberately
installs a lightweight set without torch, cupy or napari, then installs the
package itself with `--no-deps`.

**Duration:** ~3-5 minutes

---

### GPU Tests (a separate workflow)

GPU tests are **not** part of `test.yml`. They live in
[.github/workflows/gpu-tests.yml](https://github.com/AllenCell/biofile-segmentation/blob/main/.github/workflows/gpu-tests.yml),
which defines two self-hosted jobs -- `gpu-linux` ("GPU Tests (WSL)") and
`gpu-windows` ("GPU Tests (Windows)"). They report as separate checks on a PR and
skip when no GPU runner is available.

---

### Job 2: Linting

**What it does:**
- Checks code style with ruff
- Verifies the generated dependency files are in sync
- Type-checks with mypy (blocking; it runs inside this job, not a separate one)

**Steps:**
```yaml
- name: Run ruff linter
  run: ruff check bfs2/ --output-format=github

- name: Verify dependency files are in sync
  run: python scripts/sync_deps.py --check --skip-locks

- name: Run mypy
  run: mypy bfs2/ --ignore-missing-imports --no-strict-optional
```

There is no separate formatting step: `ruff format` runs in pre-commit and in the
PostToolUse hook, so CI checks lint and types rather than re-formatting.

**Duration:** ~30 seconds

**Fail Conditions:**
-  ruff finds linting issues
-  `scripts/sync_deps.py --check` finds dependency drift
-  mypy reports a type error

---

### Job 3: Documentation Build

**What it does:**
- Builds MkDocs documentation
- Ensures documentation is valid
- Catches broken links

**Steps:**
```yaml
- name: Install MkDocs
  run: pip install mkdocs mkdocs-material

- name: Build docs
  run: mkdocs build --strict
```

**Duration:** ~30 seconds

---

### Job 4: Dependency Audit

**What it does:**
- Runs `pip-audit` over the pinned requirement sets for known CVEs

**Duration:** ~1 minute

---

### Job 5: All Checks Passed

**What it does:**
- The aggregate gate branch protection requires (`needs: [lint, test-linux, test-windows, docs]`)
- Treats `skipped` as acceptable -- the test jobs are conditional -- while `failure`
  and `cancelled` fail the gate

**Duration:** seconds

---

### Coverage upload (a step, not a job)

Codecov is **not** a separate job: `test-linux` and `test-windows` each upload at
the end of their own run.

**Steps:**
```yaml
- name: Upload coverage to Codecov
  uses: codecov/codecov-action@v7
  with:
    files: ./coverage.xml
    name: codecov-linux
    fail_ci_if_error: false
```

**Coverage Targets:**
-  Overall: 80%
-  New code: 70%
-  Critical paths: 100%

---

## Local CI Simulation

### Run Same Tests as CI

```bash
# Activate environment
conda activate bfs2

# Run the tests CI runs (see .github/workflows/test.yml)
pytest tests/ -m "not slow and not gpu and not requires_cellpose and not gui" \
  -n logical --dist loadfile --cov=bfs2 --cov-report=xml --cov-report=term \
  --ignore=tests/test_segmentation/test_cellpose_wrapper.py

# The --ignore is not redundant: those tests are marked `unit`, so no marker
# filter excludes them. CI installs no cellpose, so collecting them fails there.
# Locally, with cellpose installed, you can drop it.

# Check linting
ruff check bfs2/ tests/

# Check formatting
ruff format --check bfs2/ tests/

# Type check
mypy bfs2/ --ignore-missing-imports --no-strict-optional

# Build docs
mkdocs build --strict
```

### Pre-Commit Hook

Install pre-commit hook to run checks automatically:

```bash
# Install pre-commit
pip install pre-commit

# Install git hooks
pre-commit install

# Run on all files
pre-commit run --all-files
```

**`.pre-commit-config.yaml`:**
```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.15.0
    hooks:
      - id: ruff
        args: [--fix, --exit-non-zero-on-fix]
      - id: ruff-format
```

`ruff-format` is a **separate hook** from `ruff`; listing only `id: ruff` lints
without formatting. See the repository's own `.pre-commit-config.yaml` for the
authoritative list -- it also carries the parameter-guide drift check and a local
mypy hook running the exact flags CI uses.

---

## Pull Request Workflow

### 1. Create Feature Branch

```bash
git checkout -b feature/your-feature
```

### 2. Make Changes

Write code and tests:
```bash
# Edit files
vim bfs2/preprocessing/new_feature.py
vim tests/test_preprocessing/test_new_feature.py
```

### 3. Run Tests Locally

```bash
# Quick check
pytest -m "unit and not slow" -v

# Full check (before push)
pytest -m "not gpu" --cov=bfs2 --cov-report=html
```

### 4. Format and Lint

```bash
ruff format bfs2/ tests/
ruff check --fix bfs2/ tests/
```

### 5. Commit and Push

```bash
git add .
git commit -m "Add new feature with tests"
git push origin feature/your-feature
```

### 6. Create Pull Request

- Go to GitHub repository
- Click "New Pull Request"
- Select your branch
- Fill out PR template

### 7. CI Runs Automatically

GitHub Actions will:
1.  Run tests on all platforms
2.  Check linting (`ruff check`) -- formatting is enforced by pre-commit, not CI
3.  Run type checking
4.  Build documentation
5.  Upload coverage report

### 8. Review CI Results

Check the "Checks" tab on your PR:

```
 lint
 test-linux (ubuntu-latest, 3.13)
 test-windows (windows-latest, 3.13)
 docs-build
 codecov/patch
```

### 9. Fix Failures

If CI fails:
```bash
# Pull latest CI feedback
git pull origin feature/your-feature

# Fix issues
# ...

# Run tests again
pytest -m "not gpu" -v

# Push fixes
git add .
git commit -m "Fix CI failures"
git push
```

### 10. Merge

Once all checks pass:
- Request review from maintainers
- Address review comments
- Merge when approved 

---

## CI Configuration Details

### Ubuntu Runner

**Specifications:**
- OS: Ubuntu 22.04 LTS
- CPU: 2-core x86_64
- RAM: 7 GB
- Disk: 14 GB SSD

**Pre-installed:**
- Python 3.13 (set up via `actions/setup-python@v5`)
- Git
- Docker
- Common build tools

**Test Characteristics:**
-  Fastest runner (~20-30 min for full CI test set)
-  Best for unit/integration tests
-  No GPU support — `gpu` and `requires_cellpose` markers are excluded

### Windows Runner

**Specifications:**
- OS: Windows latest (Server 2022)
- CPU: 2-core x86_64
- RAM: 7 GB
- Disk: 14 GB SSD

**Pre-installed:**
- Python 3.13
- Visual Studio Build Tools
- Git for Windows

**Test Characteristics:**
-  Slower than Ubuntu (~30-45 min)
-  Catches Windows-specific issues (path separators, line endings, file locking)

### macOS

Not currently in CI matrix, but supported locally on Apple Silicon and Intel — the dependency tree resolves with Python 3.13.

---

## Troubleshooting CI Failures

### Test Failures

**Symptom:** Tests pass locally but fail in CI

**Possible Causes:**
1. **Platform differences**
   ```python
   # Bad: Hardcoded path separator
   path = "data/file.txt"  # Fails on Windows

   # Good: Use Path
   from pathlib import Path
   path = Path("data") / "file.txt"
   ```

2. **Missing dependencies**
   ```yaml
   # Add to install/requirements/requirements-dev.txt
   pytest-xdist>=3.3.1
   pytest-timeout>=2.1.0
   ```

3. **Timing issues**
   ```python
   # Bad: Assumes instant operation
   assert file.exists()

   # Good: Wait with timeout
   import time
   for _ in range(10):
       if file.exists():
           break
       time.sleep(0.1)
   assert file.exists()
   ```

### Linting Failures

**Symptom:** Ruff reports issues

**Fix:**
```bash
# Auto-fix issues
ruff check --fix bfs2/ tests/

# Verify
ruff check bfs2/ tests/
```

### Formatting Failures

**Symptom:** `ruff format --check` reports formatting issues

**Fix:**
```bash
# Auto-format
ruff format bfs2/ tests/

# Verify
ruff format --check bfs2/ tests/
```

### Coverage Decrease

**Symptom:** Codecov reports coverage dropped

**Fix:**
```bash
# Check what's not covered
pytest --cov=bfs2 --cov-report=html
open htmlcov/index.html

# Add tests for uncovered lines
# ...

# Verify coverage improved
pytest --cov=bfs2 --cov-report=term
```

### Documentation Build Failure

**Symptom:** MkDocs build fails

**Possible Causes:**
1. **Broken links**
   ```markdown
   <!-- Bad -->
   [See guide](nonexistent.md)

   <!-- Good -->
   [See guide](installation.md)
   ```

2. **Invalid YAML in front matter**
   ```markdown
   ---
   title: Valid Title
   ---
   ```

3. **Missing files referenced in nav**
   ```yaml
   # mkdocs.yml
   nav:
     - Home: index.md
     - Guide: guide.md  # Must exist!
   ```

---

## Advanced CI Workflows

### Nightly Builds

Run comprehensive tests nightly:

```yaml
name: Nightly Tests

on:
  schedule:
    - cron: '0 2 * * *'  # 2 AM daily

jobs:
  comprehensive-tests:
    runs-on: ubuntu-latest
    steps:
      - name: Run all tests (including slow)
        run: pytest -v  # No marker filtering

      - name: Performance benchmarks
        run: pytest -m performance --benchmark-only
```

### Release Workflow

Automated release process:

```yaml
name: Release

on:
  push:
    tags:
      - 'v*'

jobs:
  release:
    runs-on: ubuntu-latest
    steps:
      - name: Build package
        run: python -m build

      - name: Publish to PyPI
        uses: pypa/gh-action-pypi-publish@release/v1
        with:
          password: ${{ secrets.PYPI_API_TOKEN }}
```

### Dependency Updates

Auto-update dependencies with Dependabot:

```yaml
# .github/dependabot.yml
version: 2
updates:
  - package-ecosystem: "pip"
    directory: "/"
    schedule:
      interval: "weekly"
    open-pull-requests-limit: 5
```

---

## CI Badges

Add badges to README.md:

### Tests Badge

```markdown
![Tests](https://github.com/AllenCell/biofile-segmentation/actions/workflows/test.yml/badge.svg)
```

### Coverage Badge

```markdown
[![codecov](https://codecov.io/gh/AllenCell/biofile-segmentation/branch/main/graph/badge.svg)](https://codecov.io/gh/AllenCell/biofile-segmentation)
```

### Documentation Badge

```markdown
[![Documentation Status](https://readthedocs.org/projects/BFS/badge/?version=latest)](https://BFS.readthedocs.io/en/latest/)
```

---

## Self-Hosted Runners

### Why Self-Hosted?

-  GPU testing (GitHub-hosted runners have no GPU)
-  Large datasets (more disk space)
-  Custom software (pre-installed tools)
-  Faster builds (persistent caching)

### Setting Up GPU Runner

1. **Prepare machine:**
   - Linux machine with NVIDIA GPU
   - CUDA 13.x drivers installed
   - Docker installed

2. **Register runner:**
   ```bash
   # On your GPU machine
   mkdir actions-runner && cd actions-runner
   curl -o actions-runner-linux-x64-2.309.0.tar.gz -L \
     https://github.com/actions/runner/releases/download/v2.309.0/actions-runner-linux-x64-2.309.0.tar.gz
   tar xzf ./actions-runner-linux-x64-2.309.0.tar.gz
   ./config.sh --url https://github.com/AllenCell/biofile-segmentation --token YOUR_TOKEN
   ./run.sh
   ```

3. **Add labels:**
   - Label: `self-hosted`, `linux`, `gpu`

4. **Use in workflow:**
   ```yaml
   gpu-tests:
     runs-on: [self-hosted, linux, gpu]
   ```

---

## Best Practices

### DO:

 **Run tests locally before pushing**
```bash
pytest -m "not gpu" -v
```

 **Keep CI runs fast** (< 10 minutes)
```yaml
# Skip slow tests in CI
pytest -m "not slow and not gpu"
```

 **Use caching**
```yaml
- name: Cache pip
  uses: actions/cache@v3
  with:
    path: ~/.cache/pip
    key: ${{ runner.os }}-pip-${{ hashFiles('install/requirements/requirements.txt') }}
```

 **Fail fast** when appropriate
```yaml
strategy:
  fail-fast: true  # Stop all jobs if one fails
```

### DON'T:

 **Commit without running tests**

 **Ignore CI failures**
"It works on my machine" is not acceptable

 **Push repeatedly to fix CI**
Fix and test locally first

 **Skip required checks**
All checks must pass before merge

---

## Monitoring CI Performance

### CI Dashboard

View CI performance:
- Go to "Actions" tab
- Check workflow run times
- Identify slow jobs

### Optimization Strategies

1. **Parallelize tests:**
   ```yaml
   pytest -n logical  # One worker per logical core (`auto` counts physical cores)
   ```

2. **Cache dependencies:**
   ```yaml
   uses: actions/cache@v3
   ```

3. **Skip redundant jobs:**
   ```yaml
   if: github.event_name == 'pull_request'
   ```

4. **Use job dependencies:**
   ```yaml
   needs: [lint, test]  # Run after these jobs
   ```

---

## See Also

- [Running Tests](running-tests.md) - Local test execution
- [Coverage Reports](coverage-reports.md) - Understanding coverage
- [Troubleshooting](troubleshooting.md) - Fixing test failures
- [GitHub Actions Docs](https://docs.github.com/en/actions)
