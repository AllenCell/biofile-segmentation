#!/usr/bin/env python
"""Test the standalone _fsspec.py with a real ND2 file."""

import sys
import time

# Add the PR directory to path so we can import _fsspec
sys.path.insert(0, r"D:\dev\BFS-refactor_fix_s3-czi-nd2-metadata\BFS\nd2-fsspec-pr\src")

import numpy as np

# Test file
ND2_PATH = r"\\allen\programs\allencell\data\proj0\1ec\c24\341\f2b\c8a\3a9\e45\760\02a\524\76\3500008049_20251125_NIKON1_3.1_5.1.nd2"


def main():
    from nd2._fsspec import ND2FsspecReader

    print("=" * 70)
    print("Testing ND2FsspecReader (standalone)")
    print("=" * 70)
    print(f"File: {ND2_PATH}")
    print()

    # Open and get metadata
    print("Opening file...")
    start = time.perf_counter()
    reader = ND2FsspecReader(ND2_PATH)
    init_time = time.perf_counter() - start
    print(f"Initialization time: {init_time:.2f}s")
    print()

    # Print metadata
    print("Metadata:")
    print(f"  Shape (TCZYX): {reader.shape}")
    print(f"  Sizes: {reader.sizes}")
    print(f"  Channels: {reader.channels}")
    print(f"  Dtype: {reader.dtype}")
    print(f"  Is remote: {reader.is_remote}")
    print()

    # Test reading a single frame
    print("Reading single frame (t=0, c=0, z=0)...")
    start = time.perf_counter()
    frame = reader.read_frame(t=0, c=0, z=0, s=0)
    frame_time = time.perf_counter() - start
    print(f"  Shape: {frame.shape}")
    print(f"  Dtype: {frame.dtype}")
    print(f"  Min/Max/Mean: {frame.min()}/{frame.max()}/{frame.mean():.1f}")
    print(f"  Time: {frame_time:.3f}s")
    print()

    # Test reading Z-stack with different worker counts
    print("Reading Z-stack (t=0, c=0) with different parallelism:")
    print("-" * 50)

    results = []
    for workers in [1, 4, 8]:
        start = time.perf_counter()
        zstack = reader.read_zstack(t=0, c=0, s=0, max_workers=workers)
        elapsed = time.perf_counter() - start

        size_mb = zstack.nbytes / (1024 * 1024)
        throughput_mbps = size_mb / elapsed
        throughput_gbps = (size_mb * 8) / (elapsed * 1000)

        results.append((workers, elapsed, throughput_gbps))

        print(f"  {workers} workers: {elapsed:.1f}s, {throughput_mbps:.1f} MB/s ({throughput_gbps:.2f} Gbit/s)")
        print(f"    Shape: {zstack.shape}, Mean: {zstack.mean():.1f}")

    print()

    # Summary
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    best = max(results, key=lambda x: x[2])
    print(f"Best config: {best[0]} workers = {best[2]:.2f} Gbit/s")

    # Test multiple channels if available
    if reader.sizes["C"] > 1:
        print()
        print("Testing all channels (t=0, 4 workers):")
        print("-" * 50)
        for c in range(min(4, reader.sizes["C"])):
            ch_name = reader.channels[c] if c < len(reader.channels) else f"Ch{c}"
            start = time.perf_counter()
            zstack = reader.read_zstack(t=0, c=c, s=0, max_workers=4)
            elapsed = time.perf_counter() - start
            print(f"  C={c} ({ch_name}): mean={zstack.mean():.1f}, time={elapsed:.1f}s")

    # Close
    reader.close()
    print()
    print("Done!")


if __name__ == "__main__":
    main()
