#!/usr/bin/env python
"""Example: Reading ND2 files from remote URLs and cloud storage.

This example demonstrates how to use ND2FsspecReader to access ND2 files
from various sources without downloading the entire file.
"""

from __future__ import annotations

import time

import numpy as np


def example_http_reading() -> None:
    """Read ND2 file from HTTP URL."""
    from nd2._fsspec import ND2FsspecReader

    url = "https://example.com/path/to/file.nd2"

    print("=" * 60)
    print("Example: Reading from HTTP URL")
    print("=" * 60)

    with ND2FsspecReader(url) as reader:
        print(f"File: {reader.path}")
        print(f"Shape: {reader.shape} (T, C, Z, Y, X)")
        print(f"Channels: {reader.channels}")
        print(f"Dtype: {reader.dtype}")
        print()

        # Read a single Z-stack
        print("Reading Z-stack (t=0, c=0)...")
        start = time.perf_counter()
        zstack = reader.read_zstack(t=0, c=0, max_workers=16)
        elapsed = time.perf_counter() - start

        print(f"  Shape: {zstack.shape}")
        print(f"  Time: {elapsed:.2f}s")
        print(f"  Throughput: {zstack.nbytes / elapsed / 1e6:.1f} MB/s")


def example_s3_reading() -> None:
    """Read ND2 file from S3 bucket."""
    from nd2._fsspec import ND2FsspecReader

    # Requires: pip install s3fs
    # And AWS credentials configured
    s3_path = "s3://my-bucket/data/experiment.nd2"

    print("=" * 60)
    print("Example: Reading from S3")
    print("=" * 60)

    with ND2FsspecReader(s3_path) as reader:
        print(f"File: {reader.path}")
        print(f"Dimensions: {reader.sizes}")
        print()

        # Read with high parallelism for cloud storage
        zstack = reader.read_zstack(t=0, c=0, max_workers=32)
        print(f"Z-stack shape: {zstack.shape}")


def example_local_optimized() -> None:
    """Optimized reading from local/network files."""
    from nd2._fsspec import ND2FsspecReader

    # Also works with UNC paths: r"\\server\share\file.nd2"
    local_path = "/path/to/local/file.nd2"

    print("=" * 60)
    print("Example: Optimized Local Reading")
    print("=" * 60)

    with ND2FsspecReader(local_path) as reader:
        print(f"Dimensions: T={reader.sizes['T']}, C={reader.sizes['C']}, "
              f"Z={reader.sizes['Z']}")
        print()

        # Benchmark different worker counts
        for workers in [1, 4, 8]:
            start = time.perf_counter()
            zstack = reader.read_zstack(t=0, c=0, max_workers=workers)
            elapsed = time.perf_counter() - start

            throughput = zstack.nbytes / elapsed / 1e6
            print(f"  {workers} workers: {elapsed:.2f}s ({throughput:.1f} MB/s)")


def example_dask_lazy_loading() -> None:
    """Lazy loading with dask for large datasets."""
    import dask.array as da

    from nd2._fsspec import ND2FsspecReader

    path = "/path/to/large/file.nd2"

    print("=" * 60)
    print("Example: Lazy Loading with Dask")
    print("=" * 60)

    with ND2FsspecReader(path) as reader:
        # Create lazy dask array
        darr = reader.to_dask()

        print(f"Dask array shape: {darr.shape}")
        print(f"Dask array chunks: {darr.chunks}")
        print()

        # Only compute what you need
        print("Computing max projection of first timepoint, channel 0...")
        max_proj = darr[0, 0].max(axis=0).compute()
        print(f"Max projection shape: {max_proj.shape}")


def example_batch_processing() -> None:
    """Process multiple timepoints/channels efficiently."""
    from nd2._fsspec import ND2FsspecReader

    path = "/path/to/timelapse.nd2"

    print("=" * 60)
    print("Example: Batch Processing")
    print("=" * 60)

    with ND2FsspecReader(path) as reader:
        results = []

        for t in range(min(5, reader.sizes["T"])):
            zstack = reader.read_zstack(t=t, c=0, max_workers=8)

            # Example: compute mean intensity per timepoint
            mean_intensity = float(np.mean(zstack))
            results.append((t, mean_intensity))

            print(f"  T={t}: mean intensity = {mean_intensity:.1f}")

        print(f"\nProcessed {len(results)} timepoints")


def example_compare_performance() -> None:
    """Compare ND2FsspecReader with nd2.ND2File."""
    import nd2

    from nd2._fsspec import ND2FsspecReader

    path = "/path/to/file.nd2"

    print("=" * 60)
    print("Example: Performance Comparison")
    print("=" * 60)

    # Benchmark ND2FsspecReader
    with ND2FsspecReader(path) as reader:
        start = time.perf_counter()
        for _ in range(3):
            _ = reader.read_zstack(t=0, c=0, max_workers=8)
        fsspec_time = (time.perf_counter() - start) / 3

    # Benchmark nd2.ND2File
    with nd2.ND2File(path) as nd2_file:
        start = time.perf_counter()
        for _ in range(3):
            _ = nd2_file.asarray()
        nd2file_time = (time.perf_counter() - start) / 3

    print(f"ND2FsspecReader (8 workers): {fsspec_time:.2f}s")
    print(f"nd2.ND2File: {nd2file_time:.2f}s")
    print(f"Speedup: {nd2file_time / fsspec_time:.1f}x")


if __name__ == "__main__":
    print("ND2 Fsspec Reader Examples")
    print("=" * 60)
    print()
    print("These examples demonstrate usage patterns.")
    print("Update the file paths before running.")
    print()

    # Uncomment to run specific examples:
    # example_http_reading()
    # example_s3_reading()
    # example_local_optimized()
    # example_dask_lazy_loading()
    # example_batch_processing()
    # example_compare_performance()
