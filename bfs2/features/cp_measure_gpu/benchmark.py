"""
Benchmarking utilities for GPU vs CPU performance comparison.

This module provides tools to measure and compare the performance of
GPU-accelerated vs CPU-based measurement functions.
"""

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from .backend import GPU_AVAILABLE


def generate_test_data(
    size: int = 512, n_objects: int = 50, ndim: int = 2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic test data for benchmarking.

    Parameters
    ----------
    size : int
        Image size (size x size for 2D, size x size x size//4 for 3D)
    n_objects : int
        Number of objects to generate
    ndim : int
        Number of dimensions (2 or 3)
    seed : int
        Random seed for reproducibility

    Returns
    -------
    tuple
        (masks, pixels) arrays
    """
    np.random.seed(seed)

    # Declared before the branch: without it the 2-D arm fixes the type at
    # tuple[int, int] and every shape[2] below reads as out of range.
    shape: tuple[int, ...]
    if ndim == 2:
        shape = (size, size)
    else:
        shape = (size // 4, size, size)

    # Generate random blobs as objects
    masks = np.zeros(shape, dtype=np.int32)
    pixels = np.random.rand(*shape).astype(np.float32)

    # Create circular/spherical objects
    for label in range(1, n_objects + 1):
        # Random center
        center = [np.random.randint(20, s - 20) for s in shape]
        radius = np.random.randint(5, min(shape) // 10)

        # Create coordinate grids, dimension-agnostically. The 2-D/3-D branches
        # this replaces indexed shape[2], which is unverifiable: `shape` narrows
        # to `tuple[int, int] | tuple[int, int, int]` and nothing ties the
        # `ndim == 2` test to its length. Numerically identical for both ranks.
        grids = np.ogrid[tuple(slice(None, s) for s in shape)]
        dist = np.sqrt(sum((g - c) ** 2 for g, c in zip(grids, center, strict=True)))

        mask = dist <= radius
        # Only label if not overlapping
        if np.all(masks[mask] == 0):
            masks[mask] = label

    # Add some intensity variation within objects
    for label in range(1, n_objects + 1):
        obj_mask = masks == label
        if np.any(obj_mask):
            pixels[obj_mask] += np.random.rand() * 0.5

    # Normalize
    pixels = (pixels - pixels.min()) / (pixels.max() - pixels.min())

    return masks, pixels


def time_function(func: Callable, *args, n_warmup: int = 2, n_runs: int = 5, **kwargs) -> tuple[float, float, Any]:
    """
    Time a function with warmup runs.

    Parameters
    ----------
    func : callable
        Function to time
    *args : positional arguments
        Arguments to pass to function
    n_warmup : int
        Number of warmup runs (not timed)
    n_runs : int
        Number of timed runs
    **kwargs : keyword arguments
        Keyword arguments to pass to function

    Returns
    -------
    tuple
        (mean_time, std_time, result)
    """
    # Warmup
    for _ in range(n_warmup):
        result = func(*args, **kwargs)

    # Timed runs
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        times.append(end - start)

    return np.mean(times), np.std(times), result


def benchmark_measurement(
    measurement_name: str, sizes: list[int] | None = None, n_objects: int = 100, n_runs: int = 5, verbose: bool = True
) -> dict:
    """
    Benchmark a specific measurement function comparing GPU vs CPU.

    Parameters
    ----------
    measurement_name : str
        Name of measurement (e.g., "intensity", "texture", "sizeshape")
    sizes : list
        List of image sizes to test
    n_objects : int
        Number of objects per image
    n_runs : int
        Number of runs per size
    verbose : bool
        Print results

    Returns
    -------
    dict
        Benchmark results with timings and speedups
    """
    from cp_measure.bulk import get_core_measurements

    from .bulk import get_core_measurements_gpu

    if sizes is None:
        sizes = [256, 512, 1024, 2048]
    cpu_funcs = get_core_measurements()
    gpu_funcs = get_core_measurements_gpu(use_gpu=True) if GPU_AVAILABLE else {}

    if measurement_name not in cpu_funcs:
        raise ValueError(f"Unknown measurement: {measurement_name}")

    cpu_func = cpu_funcs[measurement_name]
    gpu_func = gpu_funcs.get(measurement_name)

    results: dict[str, Any] = {
        "measurement": measurement_name,
        "sizes": sizes,
        "n_objects": n_objects,
        "cpu_times": [],
        "gpu_times": [],
        "speedups": [],
        "gpu_available": GPU_AVAILABLE,
    }

    for size in sizes:
        masks, pixels = generate_test_data(size=size, n_objects=n_objects)

        # CPU timing
        cpu_mean, cpu_std, _ = time_function(cpu_func, masks, pixels, n_runs=n_runs)
        results["cpu_times"].append((cpu_mean, cpu_std))

        if verbose:
            print(f"{measurement_name} @ {size}x{size}: CPU = {cpu_mean:.4f}s ± {cpu_std:.4f}s", end="")

        # GPU timing (if available)
        if gpu_func and GPU_AVAILABLE:
            gpu_mean, gpu_std, _ = time_function(gpu_func, masks, pixels, use_gpu=True, n_runs=n_runs)
            results["gpu_times"].append((gpu_mean, gpu_std))

            speedup = cpu_mean / gpu_mean if gpu_mean > 0 else float("inf")
            results["speedups"].append(speedup)

            if verbose:
                print(f", GPU = {gpu_mean:.4f}s ± {gpu_std:.4f}s, Speedup = {speedup:.1f}x")
        else:
            results["gpu_times"].append((None, None))
            results["speedups"].append(None)
            if verbose:
                print(" (GPU not available)")

    return results


def benchmark_all_measurements(
    sizes: list[int] | None = None, n_objects: int = 50, n_runs: int = 3, verbose: bool = True
) -> dict[str, dict]:
    """
    Benchmark all measurement functions.

    Parameters
    ----------
    sizes : list
        List of image sizes to test
    n_objects : int
        Number of objects per image
    n_runs : int
        Number of runs per measurement
    verbose : bool
        Print results

    Returns
    -------
    dict
        Dictionary of benchmark results for each measurement
    """
    if sizes is None:
        sizes = [256, 512, 1024]
    measurements = [
        "intensity",
        "texture",
        "sizeshape",
        "zernike",
        "granularity",
        "radial_distribution",
        "radial_zernikes",
    ]

    results = {}
    for name in measurements:
        if verbose:
            print(f"\n=== Benchmarking {name} ===")
        try:
            results[name] = benchmark_measurement(
                name, sizes=sizes, n_objects=n_objects, n_runs=n_runs, verbose=verbose
            )
        except Exception as e:
            if verbose:
                print(f"Error benchmarking {name}: {e}")
            results[name] = {"error": str(e)}

    return results


def print_benchmark_summary(results: dict[str, dict]):
    """
    Print a formatted summary of benchmark results.

    Parameters
    ----------
    results : dict
        Results from benchmark_all_measurements
    """
    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)

    print(f"\nGPU Available: {GPU_AVAILABLE}")

    if GPU_AVAILABLE:
        import cupy as cp

        device = cp.cuda.Device()
        print(f"GPU Device: {device.id}")
        try:
            props = cp.cuda.runtime.getDeviceProperties(device.id)
            print(f"GPU Name: {props['name'].decode()}")
        except Exception:
            pass

    print("\n" + "-" * 70)
    print(f"{'Measurement':<25} {'Size':>8} {'CPU (s)':>12} {'GPU (s)':>12} {'Speedup':>10}")
    print("-" * 70)

    for name, data in results.items():
        if "error" in data:
            print(f"{name:<25} ERROR: {data['error']}")
            continue

        for i, size in enumerate(data.get("sizes", [])):
            cpu_time = data["cpu_times"][i][0] if data["cpu_times"] else None
            gpu_time = data["gpu_times"][i][0] if data["gpu_times"] and data["gpu_times"][i][0] else None
            speedup = data["speedups"][i] if data["speedups"] else None

            cpu_str = f"{cpu_time:.4f}" if cpu_time else "N/A"
            gpu_str = f"{gpu_time:.4f}" if gpu_time else "N/A"
            speedup_str = f"{speedup:.1f}x" if speedup else "N/A"

            print(f"{name:<25} {size:>8} {cpu_str:>12} {gpu_str:>12} {speedup_str:>10}")

    print("-" * 70)


def verify_gpu_cpu_consistency(
    measurement_name: str, rtol: float = 1e-4, atol: float = 1e-6, size: int = 256, n_objects: int = 20
) -> bool:
    """
    Verify that GPU and CPU implementations produce consistent results.

    Parameters
    ----------
    measurement_name : str
        Name of measurement to verify
    rtol : float
        Relative tolerance
    atol : float
        Absolute tolerance
    size : int
        Test image size
    n_objects : int
        Number of objects

    Returns
    -------
    bool
        True if results are consistent
    """
    if not GPU_AVAILABLE:
        print(f"GPU not available, skipping consistency check for {measurement_name}")
        return True

    from cp_measure.bulk import get_core_measurements

    from .bulk import get_core_measurements_gpu

    cpu_funcs = get_core_measurements()
    gpu_funcs = get_core_measurements_gpu(use_gpu=True)

    if measurement_name not in cpu_funcs:
        raise ValueError(f"Unknown measurement: {measurement_name}")

    masks, pixels = generate_test_data(size=size, n_objects=n_objects)

    cpu_result = cpu_funcs[measurement_name](masks, pixels)
    gpu_result = gpu_funcs[measurement_name](masks, pixels, use_gpu=True)

    all_match = True
    for key in cpu_result:
        if key not in gpu_result:
            print(f"  {key}: Missing in GPU result")
            all_match = False
            continue

        cpu_val = np.asarray(cpu_result[key])
        gpu_val = np.asarray(gpu_result[key])

        if cpu_val.shape != gpu_val.shape:
            print(f"  {key}: Shape mismatch {cpu_val.shape} vs {gpu_val.shape}")
            all_match = False
            continue

        if not np.allclose(cpu_val, gpu_val, rtol=rtol, atol=atol, equal_nan=True):
            max_diff = np.max(np.abs(cpu_val - gpu_val))
            print(f"  {key}: Value mismatch (max diff: {max_diff:.6f})")
            all_match = False

    if all_match:
        print(f"  {measurement_name}: All values match within tolerance")

    return all_match


if __name__ == "__main__":
    # Run benchmarks when executed directly
    print("Running GPU vs CPU benchmarks for cp_measure...")
    results = benchmark_all_measurements(sizes=[256, 512, 1024], n_objects=50, n_runs=3)
    print_benchmark_summary(results)
