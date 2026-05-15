#!/usr/bin/env python
"""Benchmark ND2 extraction with different parallelism levels.

Quick test: 8 timepoints, key configurations only (~5-8 min total).
"""

import shutil
import time
from pathlib import Path

from bfs2.preprocessing.raw_extraction import extract_scenes_to_tiff

# =============================================================================
# CONFIGURATION
# =============================================================================

INPUT_PATH = r"\\allen\programs\allencell\data\proj0\1ec\c24\341\f2b\c8a\3a9\e45\760\02a\524\76\3500008049_20251125_NIKON1_3.1_5.1.nd2"
OUTPUT_DIR = Path("test_extraction_output")
SCENES = "0"

# 8 timepoints = ~8.8 GB - enough to test parallelism, fast enough to complete
NUM_TIMEPOINTS = 8
MB_PER_TIMEPOINT = 1097.4

# Key configurations to test (reduced from full matrix)
# Format: (workers, threads) for optimized, just workers for BioIO
OPTIMIZED_CONFIGS = [
    (2, 8),   # 16 threads - low parallelism baseline
    (4, 4),   # 16 threads
    (4, 8),   # 32 threads - previous best
    (4, 16),  # 64 threads
    (8, 4),   # 32 threads
    (8, 8),   # 64 threads
]
BIOIO_CONFIGS = [1, 4, 8]  # Sequential and parallel


def clean_output_dir(subdir: str):
    """Clean output directory before test."""
    path = OUTPUT_DIR / subdir
    if path.exists():
        shutil.rmtree(path)


def run_extraction(use_nd2_reader: bool, raw_workers: int, nd2_reader_threads: int, label: str) -> tuple[float, float]:
    """Run extraction and return (elapsed_time, throughput_gbps)."""
    params = {
        "tp_range": f"1-{NUM_TIMEPOINTS}",
        "channels_to_process": "0",
        "crop_enabled": "False",
        "raw_workers": raw_workers,
        "nd2_reader_threads": nd2_reader_threads,
        "use_nd2_reader_local": "True" if use_nd2_reader else "False",
        "debug_mode": "False",
        "raw_skip_if_exists": "False",
    }

    subdir = f"bench_{label}"
    clean_output_dir(subdir)

    start = time.time()
    extract_scenes_to_tiff(INPUT_PATH, OUTPUT_DIR / subdir, params, scenes=SCENES)
    elapsed = time.time() - start

    total_mb = NUM_TIMEPOINTS * MB_PER_TIMEPOINT
    throughput_gbps = (total_mb * 8) / (elapsed * 1000)

    return elapsed, throughput_gbps


def main():
    total_mb = NUM_TIMEPOINTS * MB_PER_TIMEPOINT
    total_gb = total_mb / 1024

    print()
    print("ND2 Extraction Parallelism Benchmark (Quick Mode)")
    print(f"Input: {INPUT_PATH}")
    print(f"Data: {NUM_TIMEPOINTS} timepoints x {MB_PER_TIMEPOINT:.1f} MB = {total_gb:.1f} GB")
    print()

    all_results = []

    # Benchmark optimized reader
    print("=" * 70)
    print("BENCHMARK: Optimized ND2 Reader (RemoteND2Reader)")
    print("=" * 70)
    print()
    print(f"{'Workers':<10} {'Threads':<10} {'Total':<10} {'Time (s)':<12} {'Gbit/s':<10}")
    print("-" * 60)

    for workers, threads in OPTIMIZED_CONFIGS:
        total_threads = workers * threads
        label = f"opt_w{workers}_t{threads}"

        try:
            elapsed, gbps = run_extraction(True, workers, threads, label)
            print(f"{workers:<10} {threads:<10} {total_threads:<10} {elapsed:<12.1f} {gbps:<10.2f}")
            all_results.append(("Optimized", f"{workers}w x {threads}t", total_threads, elapsed, gbps))
        except Exception as e:
            print(f"{workers:<10} {threads:<10} {total_threads:<10} {'ERROR':<12} {str(e)[:20]}")

    print()

    # Benchmark BioIO reader
    print("=" * 70)
    print("BENCHMARK: BioIO Reader")
    print("=" * 70)
    print()
    print(f"{'Workers':<10} {'Time (s)':<12} {'Gbit/s':<10}")
    print("-" * 40)

    for workers in BIOIO_CONFIGS:
        label = f"bio_w{workers}"

        try:
            elapsed, gbps = run_extraction(False, workers, 8, label)
            print(f"{workers:<10} {elapsed:<12.1f} {gbps:<10.2f}")
            all_results.append(("BioIO", f"{workers}w", workers, elapsed, gbps))
        except Exception as e:
            print(f"{workers:<10} {'ERROR':<12} {str(e)[:30]}")

    print()

    # Summary - sorted by throughput
    print("=" * 70)
    print("RESULTS (sorted by throughput)")
    print("=" * 70)
    print()

    all_results.sort(key=lambda x: x[4], reverse=True)

    print(f"{'Rank':<6} {'Reader':<12} {'Config':<12} {'Threads':<10} {'Time (s)':<12} {'Gbit/s':<10}")
    print("-" * 70)
    for i, (reader, config, threads, elapsed, gbps) in enumerate(all_results, 1):
        print(f"{i:<6} {reader:<12} {config:<12} {threads:<10} {elapsed:<12.1f} {gbps:<10.2f}")

    # Best of each
    print()
    best_opt = next((r for r in all_results if r[0] == "Optimized"), None)
    best_bio = next((r for r in all_results if r[0] == "BioIO"), None)

    if best_opt and best_bio:
        speedup = best_opt[4] / best_bio[4]
        print(f"Best Optimized: {best_opt[1]} = {best_opt[4]:.2f} Gbit/s")
        print(f"Best BioIO:     {best_bio[1]} = {best_bio[4]:.2f} Gbit/s")
        print(f"Speedup: {speedup:.1f}x")


if __name__ == "__main__":
    main()
