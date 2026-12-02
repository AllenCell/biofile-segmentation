# Contributing to BFS2

Thank you for your interest in contributing to BFS2! This document provides guidelines and instructions for contributing to the project.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Workflow](#development-workflow)
- [Testing Guidelines](#testing-guidelines)
- [Code Style](#code-style)
- [Submitting Changes](#submitting-changes)
- [Reporting Bugs](#reporting-bugs)
- [Requesting Features](#requesting-features)

## Code of Conduct

We are committed to providing a welcoming and inclusive environment for all contributors. Please be respectful and constructive in all interactions.

## Getting Started

### 1. Fork the Repository

Fork the BFS2 repository to your GitHub account and clone it locally:

```bash
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS
```

### 2. Set Up Development Environments

BFS2 uses a dual-environment architecture:

| Environment | Purpose | Required? | When to Activate |
|-------------|---------|-----------|------------------|
| **bfs2** or **bfs2-gpu** | Main development environment (Cellpose 4, all processing) | **Always** | Your working environment for all development |
| **bfs2-cp3** | Cellpose 3 for denoising only | Optional | **Never manually** - called as subprocess |

**Important:** You always work in the `bfs2`/`bfs2-gpu` environment. The `bfs2-cp3` environment is only needed if you use denoising, and BFS2 calls it automatically as a subprocess - you never need to activate it manually.

**Main BFS2 environment (for development):**
```bash
# CPU-only
conda env create -f install/environments/environment-bfs2.yml
conda activate bfs2

# OR GPU-enabled (recommended for segmentation)
conda env create -f install/environments/environment-bfs2-gpu.yml
conda activate bfs2-gpu
```

**Cellpose 3 environment (optional, for denoising only):**
```bash
# Only needed if using denoising feature
conda env create -f install/environments/environment-cp3.yml
# Do NOT activate - BFS2 calls it as a subprocess
```

### 3. Install Development Dependencies

```bash
conda activate bfs2  # or: conda activate bfs2-gpu
pip install uv  # Fast package installer
uv pip install --system -r install/requirements/requirements-dev.txt
```

### 4. Verify Installation

```bash
# Run tests to ensure setup is correct
pytest -m "unit and not slow"

# Check code style
ruff check .

# Run type checking
mypy BFS/
```

## Development Workflow

### Branch Strategy

1. Create a feature branch from `main`:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes in logical commits:
   ```bash
   git commit -m "Add feature: description of changes"
   ```

3. Keep your branch up to date:
   ```bash
   git fetch origin
   git rebase origin/main
   ```

### Commit Messages

Follow these guidelines for commit messages:

- Use present tense ("Add feature" not "Added feature")
- Use imperative mood ("Move cursor to..." not "Moves cursor to...")
- First line should be 50 characters or less
- Reference issues and pull requests when relevant

**Good examples:**
```
Add z-attenuation correction for time-series data
Fix memory leak in black reference subtraction
Update segmentation parameters documentation (#123)
```

## Testing Guidelines

### Running Tests

```bash
# Run all tests
pytest

# Run specific test categories
pytest -m unit           # Unit tests only
pytest -m integration    # Integration tests
pytest -m "not slow"     # Skip slow tests

# Run with coverage
pytest --cov=bfs2 --cov-report=html
```

### Writing Tests

All new code should include tests. Follow these principles:

1. **Unit tests** for individual functions:
   ```python
   @pytest.mark.unit
   def test_parse_timepoint_range_single():
       """Test parsing single timepoint."""
       result = parse_timepoint_range("5", max_t=100)
       assert result == [5]
   ```

2. **Integration tests** for workflows:
   ```python
   @pytest.mark.integration
   def test_denoise_pipeline_end_to_end(tmp_path):
       """Test complete denoising workflow."""
       # Test full workflow with real data
   ```

3. **Use fixtures** for common test data:
   ```python
   def test_crop_volume(synthetic_3d_volume):
       """Use shared fixture for test data."""
       cropped = crop_volume(synthetic_3d_volume, ...)
   ```

4. **Add markers** for special requirements:
   ```python
   @pytest.mark.gpu
   @pytest.mark.slow
   def test_gpu_segmentation():
       """Test requiring GPU and taking >5 seconds."""
   ```

### Test Coverage

- Aim for >80% coverage for new code
- 100% coverage for critical functions (data I/O, parameter validation)
- Use `pytest --cov-report=html` to identify gaps

See [TESTING.md](TESTING.md) for comprehensive testing documentation.

## Code Style

### Python Style

We use **Ruff** for both linting and formatting, and **mypy** for type checking
(blocking in CI):

```bash
# Format code
ruff format bfs2/ tests/

# Lint code
ruff check bfs2/ tests/

# Auto-fix issues
ruff check --fix bfs2/ tests/

# Type check
mypy bfs2/
```

### Style Guidelines

- Follow PEP 8
- Maximum line length: 120 characters (`[tool.ruff] line-length`)
- Use type hints for function signatures:
  ```python
  def process_volume(
      volume: np.ndarray,
      channels: list[int],
      output_path: Path
  ) -> np.ndarray:
      """Process 3D volume."""
  ```

- Document functions with docstrings:
  ```python
  def calculate_crop_coords(
      volume_shape: tuple[int, ...],
      crop_mode: str
  ) -> dict[str, tuple[int, int]]:
      """
      Calculate crop coordinates for volume.

      Parameters
      ----------
      volume_shape : tuple of int
          Shape of input volume (Z, Y, X) or (T, Z, Y, X)
      crop_mode : str
          Cropping mode ('xy_only' or 'all_dimensions')

      Returns
      -------
      dict
          Dictionary with crop coordinates for each dimension

      Examples
      --------
      >>> coords = calculate_crop_coords((10, 512, 512), 'xy_only')
      >>> coords['X']
      (100, 412)
      """
  ```

### Import Organization

Organize imports in this order:
1. Standard library
2. Third-party packages
3. Local modules

```python
# Standard library
import os
from pathlib import Path
from typing import Optional

# Third-party
import numpy as np
import pandas as pd
from bioio import BioImage

# Local
from BFS.preprocessing.crop import calculate_crop_coords
from BFS.utils.io import load_parameters
```

## Submitting Changes

### Pull Request Process

1. **Ensure tests pass:**
   ```bash
   pytest -n auto
   ```

2. **Update documentation** if needed:
   - Add docstrings to new functions
   - Update relevant .md files
   - Add examples if applicable

3. **Update CHANGELOG.md** with your changes:
   ```markdown
   ### Added
   - New feature for z-attenuation correction (#123)

   ### Fixed
   - Memory leak in black reference subtraction (#124)
   ```

4. **Create pull request:**
   - Use a clear, descriptive title
   - Reference related issues
   - Describe what changes were made and why
   - Include screenshots for GUI changes

5. **Address review feedback:**
   - Respond to all comments
   - Make requested changes
   - Update PR description if scope changes

### Pull Request Template

When creating a PR, include:

```markdown
## Description
Brief description of changes

## Related Issues
Fixes #123
Related to #456

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Performance improvement
- [ ] Code refactoring

## Testing
- [ ] Unit tests added/updated
- [ ] Integration tests added/updated
- [ ] All tests passing
- [ ] Coverage maintained/improved

## Checklist
- [ ] Code follows style guidelines
- [ ] Documentation updated
- [ ] CHANGELOG.md updated
- [ ] Tests added for new functionality
```

## Reporting Bugs

### Before Submitting

1. Check existing [issues](https://github.com/AllenCell/biofile-segmentation/issues)
2. Try to reproduce with minimal example
3. Gather system information:
   ```bash
   python --version
   conda list | grep cellpose
   nvidia-smi  # if GPU-related
   ```

### Bug Report Template

```markdown
## Bug Description
Clear description of the bug

## To Reproduce
Steps to reproduce:
1. Load data from '...'
2. Run segmentation with '...'
3. See error

## Expected Behavior
What you expected to happen

## Environment
- OS: [e.g., Windows 10, Ubuntu 22.04]
- Python version: [e.g., 3.13.7]
- BFS2 version: [e.g., 2.0.0]
- Cellpose version: [e.g., 4.0.7]
- GPU: [Yes/No, model if applicable]

## Additional Context
- Error messages/stack traces
- Screenshots if applicable
- Sample data if possible
```

## Requesting Features

We welcome feature requests! Please include:

1. **Use case:** Describe the problem you're trying to solve
2. **Proposed solution:** How you envision the feature working
3. **Alternatives:** Other solutions you've considered
4. **Impact:** Who would benefit from this feature

### Feature Request Template

```markdown
## Feature Description
Clear description of the proposed feature

## Use Case
Why is this feature needed?

## Proposed Implementation
How should this work?

## Alternatives
What alternatives have you considered?

## Additional Context
Screenshots, mockups, or examples
```

## Documentation

### Updating Documentation

Documentation is located in:
- `docs/` - Main documentation (MkDocs)
- `TESTING.md` - Testing guide
- `README.md` - Project overview

When adding features:
1. Add docstrings to all public functions
2. Update relevant documentation files
3. Add examples to demonstrate usage
4. Update parameter guide if applicable

### Building Documentation Locally

```bash
# Install the docs toolchain
pip install -r install/requirements/requirements-docs.txt

# Serve locally
mkdocs serve

# Build static site
mkdocs build
```

## Questions?

If you have questions about contributing:
- Open a [Discussion](https://github.com/AllenCell/biofile-segmentation/discussions)
- Tag maintainers in an issue
- Email the development team

## License

By contributing to BFS2, you agree that your contributions will be licensed under the BSD 3-Clause License.

---

Thank you for contributing to BFS2!
