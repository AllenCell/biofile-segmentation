# Testing Documentation

Welcome to the BFS2 testing documentation. This guide covers everything you need to know about testing the Bioimage Feature Suite 2.

## Quick Start

`requirements-dev.txt` holds only the test tooling (pytest and friends, ruff,
mypy) — it does not install `bfs2` or its runtime dependencies, so collection
fails on its own. Install the package too.

```bash
# Install uv for fast package management
pip install uv

# Full local install (GPU stack included)
uv pip install --system -e ".[dev]"

# Run the tests CI runs
pytest -m "not slow and not gpu and not requires_cellpose and not gui"

# Run with coverage
pytest --cov=bfs2 --cov-report=html
```

To reproduce CI's lightweight environment instead (no torch, cupy or napari),
mirror what `.github/workflows/test.yml` does:

```bash
uv pip install -r install/requirements/requirements-ci.txt
uv pip install -r install/requirements/requirements-dev.txt
uv pip install -e . --no-deps
```

## Test Infrastructure Overview

BFS2 uses a comprehensive testing strategy combining multiple test types:

```mermaid
graph TB
    A[BFS2 Codebase] --> B[Unit / Integration]
    A --> C[GPU]
    A --> D[GUI]
    B --> E[11,600+ tests]
    C --> F[skipped without CuPy]
    D --> G[Streamlit AppTest / napari widgets]
    E --> H[Coverage Report]
    H --> I[Codecov]

    style B fill:#90EE90
    style C fill:#FFD700
    style D fill:#FFB6C1
```

### Test Statistics

Measured 2026-09-25 with `pytest --co -q` and `find tests -name 'test_*.py' | wc -l`:

| Metric | Value |
|--------|-------|
| **Total collected tests** | 11,605 across 483 files |
| **Selected by the CI marker filter** | 11,463 |
| **Minimum Python** | 3.13 (`requires-python = ">=3.13"`) |
| **CI Python** | 3.13 |
| **Supported OS (CI)** | Ubuntu, Windows |

### Test Categories

Markers come from `pytest.ini` (which takes precedence over `pyproject.toml`). CI excludes `slow`, `gpu`, `requires_cellpose`, and `gui`.

Counts measured 2026-09-25 with `pytest --co -q -m <marker>`.

| Marker | Purpose | Count |
|--------|---------|-------|
| `unit` | Fast, no external deps | 11,048 |
| `integration` | Multi-component workflows | 104 |
| `gui` | Streamlit / napari GUI components | 75 |
| `gpu` | Requires CuPy/GPU | 50 |
| `personal_repo_only` | Reads a NEVER_SYNC path; skipped on the AllenCell mirror | 16 |
| `slow` | > 5 seconds | 3 |
| `requires_cellpose` | Needs Cellpose model weights | 0 |
| `requires_data` | Needs external sample data | 0 |

`requires_cellpose` and `requires_data` are registered in `pytest.ini` but are
currently applied to no test.

## Documentation Structure

This testing documentation is organized into focused guides:

###  Core Guides

- **[Running Tests](running-tests.md)** - Complete command reference and usage patterns
- **[Test Types](test-types.md)** - Understanding unit, integration, and GUI tests
- **[Coverage Reports](coverage-reports.md)** - Interpreting coverage metrics

###  GUI Testing

- **[GUI Testing Guide](gui-testing.md)** - Testing Streamlit pages and napari widgets

  The suite drives Streamlit with `streamlit.testing.v1.AppTest`
  (`tests/test_ui/test_home_examples.py`). No test imports Selenium; it exists
  only as an unused optional `[gui]` extra in `pyproject.toml`.

###  Contributing

- **[Writing Tests](writing-tests.md)** - Guide for test authors
- **[Test Fixtures](test-fixtures.md)** - Using shared test fixtures
- **[Examples](examples.md)** - Annotated test examples

###  Advanced Topics

- **[CI/CD Integration](ci-cd.md)** - GitHub Actions workflows
- **[Performance](performance.md)** - Benchmarks and optimization
- **[Troubleshooting](troubleshooting.md)** - Common issues and solutions

## Quick Reference

### Run Tests by Type

```bash
pytest -m unit              # Unit tests only
pytest -m integration       # Integration tests
pytest -m gui               # GUI tests
pytest -m "not slow"        # Skip slow tests
```

### Get Coverage

```bash
pytest --cov=bfs2 --cov-report=html
open htmlcov/index.html
```

### Run in Parallel

```bash
pytest -n logical
```

CI uses `-n logical`, not `-n auto`: with `psutil` installed, xdist's `auto`
resolves to *physical* cores, which is 1 on a 2-vCPU runner.

## Status Badges

[![Tests](https://img.shields.io/github/actions/workflow/status/derekthirstrup/BFS/test.yml?branch=main&label=tests)](https://github.com/AllenCell/biofile-segmentation/actions)
[![Coverage](https://img.shields.io/codecov/c/github/derekthirstrup/BFS?label=coverage)](https://codecov.io/gh/AllenCell/biofile-segmentation)
[![Python](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org)

## Need Help?

- Check the [Troubleshooting Guide](troubleshooting.md)
- See [Examples](examples.md) for code templates
- Review [Test Fixtures](test-fixtures.md) for available test helpers
- Read the [Testing Reference](../TESTING.md) for the condensed guide

## Contributing

All contributions require tests:

- New code: Codecov's patch gate targets **50%** (`.codecov.yml`); the project
  gate is `auto` with a 2% drop allowed
- Bug fixes: Regression test required
- Documentation: Usage examples appreciated

See [Writing Tests](writing-tests.md) for guidelines.

---

**Quick Links:**
[Running Tests](running-tests.md) | [GUI Testing](gui-testing.md) | [Coverage](coverage-reports.md) | [Troubleshooting](troubleshooting.md)
