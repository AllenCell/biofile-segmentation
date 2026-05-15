# nd2 Fsspec Reader - PR Files

This directory contains files for a pull request to add fsspec-based remote/streaming support to the [nd2](https://github.com/tlambert03/nd2) package.

## Directory Structure

```
nd2-fsspec-pr/
├── README.md                    # This file
├── PR_DESCRIPTION.md            # Full PR description (copy to GitHub)
│
├── src/nd2/
│   ├── _fsspec.py               # Main implementation (ADD to nd2 repo)
│   └── __init__.py.patch        # Changes needed for __init__.py
│
├── tests/
│   ├── conftest.py              # Pytest fixtures (ADD to nd2 repo)
│   └── test_fsspec.py           # Test suite (ADD to nd2 repo)
│
├── examples/
│   ├── remote_reading.py        # Usage examples
│   └── benchmark.py             # Performance benchmark script
│
└── pyproject.toml.patch         # Optional dependency additions
```

## How to Create the PR

### 1. Fork and clone the nd2 repository

```bash
git clone https://github.com/YOUR_USERNAME/nd2.git
cd nd2
git checkout -b feature/fsspec-reader
```

### 2. Copy the implementation files

```bash
# Copy main implementation
cp /path/to/nd2-fsspec-pr/src/nd2/_fsspec.py src/nd2/

# Copy tests
cp /path/to/nd2-fsspec-pr/tests/test_fsspec.py tests/
cp /path/to/nd2-fsspec-pr/tests/conftest.py tests/  # Merge with existing if needed

# Copy examples (optional)
cp -r /path/to/nd2-fsspec-pr/examples/ examples/fsspec/
```

### 3. Update `src/nd2/__init__.py`

Add these imports:

```python
from nd2._fsspec import ND2FsspecReader, read_fsspec

__all__ = [
    # ... existing exports ...
    "ND2FsspecReader",
    "read_fsspec",
]
```

### 4. Update `pyproject.toml` (optional)

Add optional dependencies for cloud storage (see `pyproject.toml.patch`).

### 5. Run tests

```bash
# Install in development mode
pip install -e ".[dev]"

# Run tests
pytest tests/test_fsspec.py -v

# Run with a real ND2 file
pytest tests/test_fsspec.py -v -m integration --nd2-file=/path/to/test.nd2
```

### 6. Create PR

Use the content from `PR_DESCRIPTION.md` as your PR description.

## Testing Locally

Before submitting the PR, test with a real ND2 file:

```bash
# Run benchmark
python examples/benchmark.py /path/to/large_file.nd2

# Test remote reading (if you have an HTTP-accessible file)
python examples/benchmark.py https://example.com/file.nd2 --skip-nd2file
```

## Key Features

- **Streaming access**: Only downloads frames you request
- **Parallel I/O**: 2x+ speedup with ThreadPoolExecutor
- **Cloud support**: S3, GCS, Azure via fsspec
- **Dask integration**: Lazy loading for huge files
- **ND2File compatible**: Similar API surface

## Benchmark Results

From testing with 35GB ND2 files:

| Configuration | Throughput |
|--------------|------------|
| nd2.ND2File | 0.5 Gbit/s |
| ND2FsspecReader (1 worker) | 0.5 Gbit/s |
| ND2FsspecReader (4 workers) | 1.0 Gbit/s |
| ND2FsspecReader (8 workers) | 1.3 Gbit/s |

## Contact

Derek Lai - Allen Institute for Cell Science

## License

BSD-3-Clause (same as nd2 package)
