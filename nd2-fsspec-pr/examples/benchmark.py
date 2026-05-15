#!/usr/bin/env python
"""Benchmark ND2FsspecReader vs nd2.ND2File.

Usage:
    python benchmark.py /path/to/file.nd2
    python benchmark.py https://example.com/file.nd2
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Callable

import numpy as np


def benchmark(func: Callable[[], np.ndarray], name: str, iterations: int = 3) -> float:
    """Run benchmark and return average time."""
    times = []
    for i in range(iterations):
        start = time.perf_counter()
        result = func()
        elapsed = time.perf_counter() - start
        times.append(elapsed)

        size_mb = result.nbytes / 1024 / 1024
        throughput = size_mb / elapsed

        if i == 0:
            print(f"  Shape: {result.shape}, Size: {size_mb:.1f} MB")

        print(f"  Run {i+1}: {elapsed:.2f}s ({throughput:.1f} MB/s)")

    avg = sum(times) / len(times)
    print(f"  Average: {avg:.2f}s")
    return avg


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ND2 readers")
    parser.add_argument("path", help="Path or URL to ND2 file")
    parser.add_argument(
        "--workers",
        type=int,
        nargs="+",
        default=[1, 4, 8],
        help="Worker counts to test (default: 1 4 8)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=3,
        help="Number of iterations per test (default: 3)",
    )
    parser.add_argument(
        "--skip-nd2file",
        action="store_true",
        help="Skip nd2.ND2File benchmark (useful for remote files)",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("ND2 Reader Benchmark")
    print("=" * 70)
    print(f"File: {args.path}")
    print(f"Iterations: {args.iterations}")
    print()

    results = {}

    # Import here to get meaningful error messages
    try:
        from nd2._fsspec import ND2FsspecReader
    except ImportError:
        print("ERROR: nd2._fsspec not found. Make sure the PR code is installed.")
        sys.exit(1)

    # Get file info
    with ND2FsspecReader(args.path) as reader:
        print(f"Dimensions: {reader.sizes}")
        print(f"Channels: {reader.channels}")
        print(f"Is remote: {reader.is_remote}")
        print()

    # Benchmark ND2FsspecReader with different worker counts
    for workers in args.workers:
        print(f"ND2FsspecReader (max_workers={workers})")
        print("-" * 40)

        def read_zstack(w: int = workers) -> np.ndarray:
            with ND2FsspecReader(args.path) as reader:
                return reader.read_zstack(t=0, c=0, max_workers=w)

        avg_time = benchmark(read_zstack, f"fsspec_{workers}w", args.iterations)
        results[f"ND2FsspecReader ({workers}w)"] = avg_time
        print()

    # Benchmark nd2.ND2File (if not remote and not skipped)
    if not args.skip_nd2file:
        try:
            import nd2

            # Check if file is local
            is_remote = any(
                args.path.startswith(p)
                for p in ("http://", "https://", "s3://", "gs://")
            )

            if is_remote:
                print("Skipping nd2.ND2File (remote file)")
                print()
            else:
                print("nd2.ND2File (baseline)")
                print("-" * 40)

                def read_nd2file() -> np.ndarray:
                    with nd2.ND2File(args.path) as f:
                        return f.asarray()

                avg_time = benchmark(read_nd2file, "nd2file", args.iterations)
                results["nd2.ND2File"] = avg_time
                print()

        except ImportError:
            print("Skipping nd2.ND2File (not installed)")
            print()

    # Summary
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print()
    print(f"{'Reader':<30} {'Time (s)':<12} {'Relative':<12}")
    print("-" * 54)

    baseline = min(results.values())
    for name, time_s in sorted(results.items(), key=lambda x: x[1]):
        relative = time_s / baseline
        marker = " (fastest)" if time_s == baseline else ""
        print(f"{name:<30} {time_s:<12.2f} {relative:<12.2f}x{marker}")

    # Recommendations
    print()
    print("Recommendations:")
    best_fsspec = min(
        (k, v) for k, v in results.items() if "FsspecReader" in k
    )
    print(f"  Best fsspec config: {best_fsspec[0]}")

    if "nd2.ND2File" in results:
        speedup = results["nd2.ND2File"] / best_fsspec[1]
        print(f"  Speedup vs ND2File: {speedup:.1f}x")


if __name__ == "__main__":
    main()
