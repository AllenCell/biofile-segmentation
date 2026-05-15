# Add fsspec-based remote/streaming ND2 reader

## Summary

This PR adds `ND2FsspecReader`, a new reader class that enables streaming access to ND2 files via [fsspec](https://filesystem-spec.readthedocs.io/). This allows reading ND2 files from:

- **HTTP/HTTPS URLs** with byte-range requests
- **S3** (via s3fs)
- **GCS** (via gcsfs)
- **Azure Blob** (via adlfs)
- **Local files** with optimized parallel I/O

Key benefits:
- **No full download required**: Only fetches the frames you request
- **2x+ faster**: Parallel I/O saturates network bandwidth
- **Large file support**: Tested with 1TB+ files
- **Cloud-native**: Works directly with cloud storage

## Motivation

Many microscopy workflows now store data in cloud storage (S3, GCS, etc.). The current `nd2.ND2File` requires local file access, forcing users to download entire files before processing. For large timelapse datasets (100GB-1TB+), this is impractical.

This implementation was developed and tested at the Allen Institute for Cell Science for processing large-scale microscopy datasets stored on network and cloud storage.

## Benchmarks

Tested with a 35GB ND2 file (150 Z-slices per timepoint, 2048x2048 pixels):

| Configuration | Throughput | Notes |
|--------------|------------|-------|
| `nd2.ND2File` (sequential) | ~0.5 Gbit/s | Baseline |
| `ND2FsspecReader` (1 worker) | ~0.5 Gbit/s | Same as baseline |
| `ND2FsspecReader` (4 workers) | ~1.0 Gbit/s | 2x speedup |
| `ND2FsspecReader` (8 workers) | ~1.3 Gbit/s | 2.6x speedup |

For network storage and S3, the parallel I/O approach is essential to saturate available bandwidth.

## Usage

```python
from nd2 import ND2FsspecReader

# Read from HTTP URL
with ND2FsspecReader("https://example.com/file.nd2") as reader:
    print(reader.shape)  # (T, C, Z, Y, X)
    zstack = reader.read_zstack(t=0, c=0, max_workers=16)

# Read from S3 (requires s3fs)
with ND2FsspecReader("s3://bucket/file.nd2") as reader:
    zstack = reader.read_zstack(t=0, c=0)

# Local file with parallel I/O
with ND2FsspecReader("/path/to/file.nd2") as reader:
    zstack = reader.read_zstack(t=0, c=0, max_workers=8)

# Lazy dask array for very large files
with ND2FsspecReader("s3://bucket/huge.nd2") as reader:
    darr = reader.to_dask()  # No data loaded yet
    subset = darr[0, 0, :10].compute()  # Only loads what's needed
```

## API

### `ND2FsspecReader`

```python
class ND2FsspecReader:
    def __init__(
        self,
        path: str,
        *,
        block_size: int = 8 * 1024 * 1024,
        validate_frames: bool = False,
    ) -> None: ...

    # Properties (compatible with ND2File where possible)
    @property
    def shape(self) -> tuple[int, int, int, int, int]: ...  # (T, C, Z, Y, X)
    @property
    def sizes(self) -> dict[str, int]: ...  # {"T": ..., "C": ..., ...}
    @property
    def channels(self) -> list[str]: ...
    @property
    def dtype(self) -> np.dtype: ...

    # Reading methods
    def read_frame(self, t=0, c=0, z=0, s=0) -> np.ndarray: ...  # (Y, X)
    def read_zstack(self, t=0, c=0, s=0, *, max_workers=8) -> np.ndarray: ...  # (Z, Y, X)
    def to_dask(self, *, chunks=None) -> dask.array.Array: ...
    def asarray(self, *, max_workers=8) -> np.ndarray: ...  # Full dataset
```

### Convenience function

```python
def read_fsspec(path: str, *, dask: bool = False, **kwargs) -> np.ndarray | dask.array.Array:
    """Read an ND2 file via fsspec."""
```

## Implementation Details

### How it works

1. **Metadata parsing**: Uses nd2's existing `get_chunkmap()` and metadata parsing, which only reads a few KB from the file header/footer

2. **Frame reading**: Each frame is read via byte-range request (HTTP `Range` header) or parallel file seeks (local)

3. **Parallel I/O**: `read_zstack()` uses `ThreadPoolExecutor` with connection pooling to fetch all Z-slices in parallel

4. **Compression**: Handles both zlib and LZ4 compressed frame data

### Key design decisions

- **Reuses nd2 parsing code**: All metadata parsing uses existing `nd2._parse` modules
- **Thread-safe**: Uses thread-local file handles for parallel reads
- **Lazy initialization**: File is not read until first access
- **Connection pooling**: HTTP sessions are reused for remote files

## Files Changed

```
src/nd2/
├── _fsspec.py          # NEW: Main implementation (~700 lines)
└── __init__.py         # Export ND2FsspecReader, read_fsspec

tests/
├── test_fsspec.py      # NEW: Comprehensive test suite
└── conftest.py         # Test fixtures

examples/
└── remote_reading.py   # NEW: Usage examples
```

## Dependencies

**Required:**
- `fsspec` (already an indirect dependency via dask)
- `numpy` (existing)

**Optional:**
- `requests` (for HTTP reading, common dependency)
- `s3fs` (for S3 support)
- `gcsfs` (for GCS support)
- `lz4` (for LZ4-compressed files)

## Testing

```bash
# Run unit tests
pytest tests/test_fsspec.py -v

# Run integration tests (requires ND2 test file)
pytest tests/test_fsspec.py -v -m integration

# Run with real remote file
ND2_TEST_URL=https://example.com/test.nd2 pytest tests/test_fsspec.py -v -m integration
```

## Checklist

- [x] Code follows nd2 style conventions
- [x] All tests pass
- [x] Documentation updated
- [x] Type hints added
- [x] Backward compatible (new feature, no breaking changes)

## Related Issues

- Addresses need for cloud storage support
- Improves performance for network-attached storage

## Future Work

- Add `write` support for cloud storage
- Consider making this the default backend when URLs are detected
- Add async support for even higher throughput
