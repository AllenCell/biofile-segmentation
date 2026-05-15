# Testing Documentation

Welcome to the BFS2 testing documentation. This guide covers everything you need to know about testing the Bioimage Feature Suite 2.

## Quick Start

```bash
# Install uv for fast package management
pip install uv

# Install dependencies
uv pip install --system -r install/requirements/requirements-dev.txt

# Run all tests
pytest

# Run with coverage
pytest --cov=bfs2 --cov-report=html
```

## Test Infrastructure Overview

BFS2 uses a comprehensive testing strategy combining multiple test types:

```mermaid
graph TB
    A[BFS2 Codebase] --> B[Unit Tests]
    A --> C[Integration Tests]
    A --> D[GUI Tests]
    B --> E[83 tests]
    C --> F[43 tests]
    D --> G[20 tests]
    E --> H[Coverage Report]
    F --> H
    G --> H
    H --> I[92% Coverage]

    style B fill:#90EE90
    style C fill:#87CEEB
    style D fill:#FFB6C1
    style I fill:#FFD700
```

### Test Statistics

| Metric | Value |
|--------|-------|
| **Total Tests** | 151 |
| **Coverage** | 92% |
| **CI/CD Time** | ~5-8 minutes |
| **Supported Python** | 3.12 |
| **Supported OS** | Ubuntu, Windows, macOS |

### Test Categories

| Type | Count | Purpose | Speed |
|------|-------|---------|-------|
| Unit | 83 | Fast, isolated function tests |  2.5s |
| Integration | 43 | Multi-component workflows |  15s |
| GUI (AppTest) | 12 | Streamlit widget logic |  5s |
| GUI (Selenium) | 8 | Full browser automation |  45s |
| GPU | 5 | GPU-accelerated functions |  3s |

## Documentation Structure

This testing documentation is organized into focused guides:

###  Core Guides

- **[Running Tests](running-tests.md)** - Complete command reference and usage patterns
- **[Test Types](test-types.md)** - Understanding unit, integration, and GUI tests
- **[Coverage Reports](coverage-reports.md)** - Interpreting coverage metrics

###  GUI Testing

- **[GUI Testing Guide](gui-testing.md)** - Hybrid AppTest + Selenium approach
  - Streamlit AppTest for widget logic
  - Selenium for browser automation
  - When to use each tool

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
pytest -n auto
```

## Status Badges

[![Tests](https://img.shields.io/github/actions/workflow/status/derekthirstrup/BFS/test.yml?branch=main&label=tests)](https://github.com/AllenCell/biofile-segmentation/actions)
[![Coverage](https://img.shields.io/codecov/c/github/derekthirstrup/BFS?label=coverage)](https://codecov.io/gh/AllenCell/biofile-segmentation)
[![Python](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org)

## Need Help?

- Check the [Troubleshooting Guide](troubleshooting.md)
- See [Examples](examples.md) for code templates
- Review [Test Fixtures](test-fixtures.md) for available test helpers
- Read the root [TESTING.md](https://github.com/AllenCell/biofile-segmentation/blob/main/TESTING.md) for comprehensive guide

## Contributing

All contributions require tests:

- New features: 80%+ coverage required
- Bug fixes: Regression test required
- Documentation: Usage examples appreciated

See [Writing Tests](writing-tests.md) for guidelines.

---

**Quick Links:**
[Running Tests](running-tests.md) | [GUI Testing](gui-testing.md) | [Coverage](coverage-reports.md) | [Troubleshooting](troubleshooting.md)
