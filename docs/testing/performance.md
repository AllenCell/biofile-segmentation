# Performance Testing

Guide to performance testing, benchmarking, and optimization in BFS2.

## Overview

Performance testing ensures BFS2:
-  Processes data efficiently
-  Scales to large datasets
-  Uses resources appropriately
-  Doesn't regress over time

```mermaid
graph LR
    A[Performance Testing] --> B[Execution Time]
    A --> C[Memory Usage]
    A --> D[Throughput]
    A --> E[Scalability]

    B --> F[Benchmarks]
    C --> F
    D --> F
    E --> F

    F --> G[Optimization]

    style F fill:#FFD700
    style G fill:#90EE90
```

---

## Test Execution Times

The suite is large and grows every week, so this page deliberately publishes **no
timing table** — any number written here is wrong within a month. Measure the tree
you actually have:

```bash
# How many tests are there right now?
pytest --collect-only -q | tail -1

# Per-category counts
pytest -m unit --collect-only -q | tail -1
pytest -m "integration and not slow" --collect-only -q | tail -1

# Slowest 25 tests in a run
pytest -m "not slow and not gpu" --durations=25

# Wall-clock, serial vs parallel
time pytest -m unit
time pytest -m unit -n logical
```

For scale: as of this writing `pytest --collect-only -q` reports ~11,600 tests
across 483 `test_*.py` files. Use `-n logical` (pytest-xdist) for anything beyond a
single directory -- CI uses `-n logical`, not `-n auto`, because `auto` counts
physical cores and drops to one worker on a 2-vCPU runner (see the comment at
`.github/workflows/test.yml:327`).

---

## Measuring Performance

### Basic Timing

```python
import time
import pytest

@pytest.mark.unit
def test_function_performance():
    """Measure execution time."""
    start = time.time()

    result = expensive_function()

    elapsed = time.time() - start

    # Assert completes in reasonable time
    assert elapsed < 1.0, f"Function took {elapsed:.2f}s (expected < 1s)"
    assert result is not None
```

### Using pytest-benchmark

`pytest-benchmark>=5.2` is already a dev dependency (`pyproject.toml` `[dev]` and
`install/requirements/requirements-dev.txt`), so `uv pip install --system -e ".[dev]"`
gets you the `benchmark` fixture and the `--benchmark-*` flags.

!!! warning "There are currently no benchmark tests in this repo"
    No test in `tests/` requests the `benchmark` fixture, so
    `pytest --benchmark-only` runs nothing and `pytest -m benchmark` collects
    nothing. The commands below are the recipe for adding the first one, not a
    description of an existing suite.

Usage:
```python
import numpy as np
import pytest

from bfs2.preprocessing.crop import apply_crop_to_volume


@pytest.mark.benchmark
def test_apply_crop_to_volume_benchmark(benchmark):
    """Benchmark applying fixed crop coordinates to a volume."""
    volume = np.random.randint(0, 255, size=(10, 512, 512), dtype=np.uint8)
    crop_coords = (0, 10, 100, 412, 100, 412)

    result = benchmark(apply_crop_to_volume, volume, crop_coords)

    assert result.shape == (10, 312, 312)
```

`benchmark` is registered by the pytest-benchmark plugin itself, so it passes
`--strict-markers`.

Run benchmarks:
```bash
# Run only tests that use the benchmark fixture
pytest --benchmark-only

# Save a baseline, then compare a later run against it
pytest --benchmark-only --benchmark-save=baseline
pytest --benchmark-only --benchmark-compare=baseline
```

---

## Performance Markers

!!! danger "`@pytest.mark.performance` does not exist"
    `pytest.ini` sets `--strict-markers`, and the markers it declares are
    `unit`, `integration`, `gpu`, `slow`, `gui`, `requires_cellpose`,
    `requires_data`, `personal_repo_only`. Installed plugins may register more --
    `pytest-benchmark` registers `benchmark`, which is why the `benchmark`
    examples below satisfy `--strict-markers`. A marker that nothing registers is
    a hard **collection error**:

    ```
    Failed: 'performance' not found in `markers` configuration option
    ```

    Mark a timing test `@pytest.mark.slow` (plus `@pytest.mark.gpu` if it needs a
    GPU). If you genuinely want a separate category, register it in `pytest.ini`
    first.

### Creating Performance Tests

```python
import time

import numpy as np
import pytest


@pytest.mark.slow
def test_segmentation_throughput():
    """Test segmentation throughput on a large volume."""
    # 100 MB volume
    volume = np.random.randint(0, 255, size=(50, 512, 512), dtype=np.uint8)

    start = time.time()
    masks = segment_volume(volume)
    elapsed = time.time() - start

    # Calculate throughput
    mb_per_sec = (volume.nbytes / 1e6) / elapsed

    print(f"Throughput: {mb_per_sec:.2f} MB/s")
    assert mb_per_sec > 10.0, f"Throughput too low: {mb_per_sec:.2f} MB/s"
```

Run them:
```bash
pytest -m slow -v -s
```

---

## Memory Profiling

### Using memory_profiler

Install:
```bash
pip install memory-profiler
```

Profile function:
```python
from memory_profiler import profile

@profile
def process_large_volume():
    """Function to profile memory usage."""
    volume = np.random.rand(100, 1024, 1024)  # ~800 MB
    result = expensive_operation(volume)
    return result
```

Run with profiler:
```bash
python -m memory_profiler script.py
```

**Output:**
```
Line    Mem usage    Increment   Line Contents
================================================
   5   150.0 MiB   150.0 MiB   @profile
   6                           def process_large_volume():
   7   950.2 MiB   800.2 MiB       volume = np.random.rand(100, 1024, 1024)
   8  1750.5 MiB   800.3 MiB       result = expensive_operation(volume)
   9  1750.5 MiB     0.0 MiB       return result
```

### Memory Tracking in Tests

```python
import pytest
import tracemalloc

@pytest.mark.slow
def test_memory_usage():
    """Test memory usage stays within limits."""
    # Start tracking
    tracemalloc.start()

    # Run operation
    volume = np.zeros((100, 1024, 1024), dtype=np.float32)
    result = process_volume(volume)

    # Get memory usage
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Assert memory usage is reasonable
    peak_mb = peak / 1e6
    print(f"Peak memory: {peak_mb:.2f} MB")
    assert peak_mb < 2000, f"Peak memory too high: {peak_mb:.2f} MB"
```

---

## Profiling

### cProfile

Profile test execution:
```bash
python -m cProfile -o profile.stats -m pytest tests/test_preprocessing/test_crop.py
```

Analyze results:
```python
import pstats

p = pstats.Stats('profile.stats')
p.sort_stats('cumulative')
p.print_stats(20)  # Top 20 functions
```

**Output:**
```
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
      100    0.050    0.001    2.500    0.025 crop.py:45(crop_volume)
      100    1.200    0.012    1.200    0.012 {numpy.core._methods.ndarray}
      100    0.800    0.008    0.800    0.008 {numpy.asarray}
```

### Line Profiler

Install:
```bash
pip install line-profiler
```

Profile specific function:
```python
from line_profiler import LineProfiler

def profile_function():
    lp = LineProfiler()
    lp.add_function(expensive_function)
    lp.enable()

    result = expensive_function()

    lp.disable()
    lp.print_stats()

    return result
```

---

## Parallel Execution Performance

### Speedup Measurement

Test serial vs parallel execution:

```python
import pytest
import time
from concurrent.futures import ProcessPoolExecutor

@pytest.mark.slow
def test_parallel_speedup():
    """Measure parallel processing speedup."""
    volumes = [np.random.rand(10, 512, 512) for _ in range(8)]

    # Serial execution
    start = time.time()
    results_serial = [process_volume(v) for v in volumes]
    time_serial = time.time() - start

    # Parallel execution
    start = time.time()
    with ProcessPoolExecutor(max_workers=4) as executor:
        results_parallel = list(executor.map(process_volume, volumes))
    time_parallel = time.time() - start

    # Calculate speedup
    speedup = time_serial / time_parallel

    print(f"Serial: {time_serial:.2f}s")
    print(f"Parallel: {time_parallel:.2f}s")
    print(f"Speedup: {speedup:.2f}x")

    assert speedup > 2.0, f"Parallel speedup too low: {speedup:.2f}x"
```

### pytest-xdist Performance

Compare serial vs parallel pytest execution:

```bash
# Serial
time pytest tests/

# Parallel (2 workers)
time pytest -n 2 tests/

# Parallel (auto)
time pytest -n auto tests/
```

Speedup is machine- and selection-dependent, so measure it on the subset you
actually run rather than trusting a published table. Tests that share global
state or a GPU do not scale.

---

## GPU Performance

### GPU vs CPU Comparison

```python
import pytest
import torch

@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_vs_cpu_performance():
    """Compare GPU vs CPU segmentation performance."""
    volume = np.random.randint(0, 255, size=(50, 512, 512), dtype=np.uint8)

    # CPU mode
    start = time.time()
    masks_cpu = segment_volume(volume, use_gpu=False)
    time_cpu = time.time() - start

    # GPU mode
    torch.cuda.empty_cache()  # Clear GPU memory
    start = time.time()
    masks_gpu = segment_volume(volume, use_gpu=True)
    time_gpu = time.time() - start

    # Calculate speedup
    speedup = time_cpu / time_gpu

    print(f"CPU: {time_cpu:.2f}s")
    print(f"GPU: {time_gpu:.2f}s")
    print(f"Speedup: {speedup:.2f}x")

    assert speedup > 3.0, f"GPU speedup too low: {speedup:.2f}x"
    np.testing.assert_array_equal(masks_cpu, masks_gpu)
```

GPU speedup depends on the card, the volume shape and how much of the run is I/O,
so assert a conservative floor (as above) rather than a specific figure.

---

## Regression Testing

### Tracking Performance Over Time

Create baseline:
```bash
# Run benchmarks and save results
pytest --benchmark-only --benchmark-save=baseline
```

Compare with baseline:
```bash
# Compare current performance with baseline
pytest --benchmark-only --benchmark-compare=baseline
```

Both are no-ops until at least one test uses the `benchmark` fixture — see
[Using pytest-benchmark](#using-pytest-benchmark).

### Continuous Performance Monitoring

!!! note "Nothing in CI runs benchmarks today"
    There is no `.github/workflows/performance.yml` in this repo, and no CI job
    measures or gates performance. The workflow below is a **sketch** of what one
    could look like if benchmark tests are ever added — it is not describing
    something that runs.

```yaml
# .github/workflows/performance.yml  (DOES NOT EXIST - illustrative only)
name: Performance Tests

on:
  pull_request:
    branches: [main]

jobs:
  benchmark:
    runs-on: ubuntu-latest
    steps:
      - name: Run benchmarks
        run: pytest --benchmark-only --benchmark-json=output.json

      - name: Compare with main
        run: |
          git fetch origin main
          git checkout origin/main
          pytest --benchmark-only --benchmark-json=baseline.json
          python -c "
          import json, sys
          with open('baseline.json') as f: baseline = json.load(f)
          with open('output.json') as f: current = json.load(f)
          has_regression = False
          # Compare benchmark results
          for bench in current.get('benchmarks', []):
              name = bench['name']
              base = next((b for b in baseline.get('benchmarks', []) if b['name'] == name), None)
              if base:
                  ratio = bench['stats']['mean'] / base['stats']['mean']
                  status = 'REGRESSION' if ratio > 1.1 else 'OK'
                  print(f'{name}: {ratio:.2f}x ({status})')
                  if ratio > 1.1:
                      has_regression = True
          if has_regression:
              sys.exit(1)
          "
```

---

## Optimization Strategies

### 1. Vectorization

**Bad (Slow):**
```python
def process_volume_slow(volume):
    """Process volume with Python loops."""
    result = np.zeros_like(volume)
    for z in range(volume.shape[0]):
        for y in range(volume.shape[1]):
            for x in range(volume.shape[2]):
                result[z, y, x] = volume[z, y, x] * 2 + 10
    return result
```

**Good (Fast):**
```python
def process_volume_fast(volume):
    """Process volume with NumPy vectorization."""
    return volume * 2 + 10
```

**Speedup:** ~100-1000x

### 2. Parallel Processing

**Bad (Serial):**
```python
def process_timepoints_serial(volume_4d):
    """Process timepoints serially."""
    results = []
    for t in range(volume_4d.shape[0]):
        result = segment_volume(volume_4d[t])
        results.append(result)
    return np.stack(results)
```

**Good (Parallel):**
```python
from concurrent.futures import ProcessPoolExecutor

def process_timepoints_parallel(volume_4d):
    """Process timepoints in parallel."""
    with ProcessPoolExecutor() as executor:
        results = list(executor.map(segment_volume, volume_4d))
    return np.stack(results)
```

**Speedup:** ~4x (on 4-core machine)

### 3. Lazy Loading

**Bad (Eager Loading):**
```python
def process_file(file_path):
    """Load entire file into memory."""
    data = tifffile.imread(file_path)  # Loads all ~10GB
    result = process_first_slice(data[0])
    return result
```

**Good (Lazy Loading):**
```python
def process_file(file_path):
    """Load only what's needed."""
    from bioio import BioImage
    img = BioImage(file_path)
    data = img.get_image_dask_data("ZYX")
    result = process_first_slice(data[0].compute())
    return result
```

**Memory Reduction:** ~100x

### 4. Caching

**Bad (Repeated Computation):**
```python
def get_parameters():
    """Load parameters every time."""
    return load_parameters_from_csv("params.csv")  # Slow I/O

# Called 100 times
for i in range(100):
    params = get_parameters()
    process(data, params)
```

**Good (Cached):**
```python
from functools import lru_cache

@lru_cache(maxsize=1)
def get_parameters():
    """Load parameters once, cache result."""
    return load_parameters_from_csv("params.csv")

# Only loaded once
for i in range(100):
    params = get_parameters()
    process(data, params)
```

**Speedup:** ~100x for cached calls

---

## Performance Testing Best Practices

### DO:

 **Set realistic thresholds**
```python
# Account for CI variability
assert time < 2.0  # Not 1.234567
```

 **Use relative measurements**
```python
# Compare relative performance
speedup = time_baseline / time_optimized
assert speedup > 1.5
```

 **Warm up before benchmarking**
```python
# First run may be slower (JIT, caching, etc.)
for _ in range(3):
    function()  # Warm up

# Now benchmark
start = time.time()
function()
elapsed = time.time() - start
```

 **Multiple iterations**
```python
times = []
for _ in range(10):
    start = time.time()
    function()
    times.append(time.time() - start)

mean_time = np.mean(times)
std_time = np.std(times)
```

### DON'T:

 **Use absolute times**
```python
# Bad: CI machine may be slower
assert time < 0.5  # May fail on slow CI
```

 **Single measurement**
```python
# Bad: One measurement is noisy
time = measure_once()
```

 **Ignore warmup**
```python
# Bad: First run may be slow
time = measure_first_run()  # JIT not compiled yet
```

---

## Performance Regression Detection

### Automated Alerts

```python
import pytest

@pytest.mark.slow
def test_performance_regression():
    """Alert if performance degrades > 10%."""
    baseline_time = 2.5  # seconds (from previous benchmark)
    tolerance = 0.10  # 10%

    # Measure current performance
    start = time.time()
    result = expensive_function()
    current_time = time.time() - start

    # Calculate regression
    regression = (current_time - baseline_time) / baseline_time

    # Alert if regression > threshold
    if regression > tolerance:
        pytest.fail(
            f"Performance regression detected: "
            f"{regression*100:.1f}% slower than baseline "
            f"({current_time:.2f}s vs {baseline_time:.2f}s)"
        )
```

---

## Resource Monitoring

### System Resource Usage

```python
import psutil
import pytest

@pytest.mark.slow
def test_resource_usage():
    """Monitor CPU and memory during processing."""
    process = psutil.Process()

    # Baseline
    cpu_before = process.cpu_percent()
    mem_before = process.memory_info().rss / 1e6  # MB

    # Run operation
    result = expensive_operation()

    # Measure resources
    cpu_after = process.cpu_percent()
    mem_after = process.memory_info().rss / 1e6

    cpu_used = cpu_after - cpu_before
    mem_used = mem_after - mem_before

    print(f"CPU: {cpu_used:.1f}%")
    print(f"Memory: {mem_used:.1f} MB")

    # Assert reasonable usage
    assert cpu_used < 200, f"CPU usage too high: {cpu_used}%"
    assert mem_used < 1000, f"Memory usage too high: {mem_used} MB"
```

---

## See Also

- [Running Tests](running-tests.md) - Test execution commands
- [CI/CD Integration](ci-cd.md) - What CI actually runs (no performance gate today)
- [Troubleshooting](troubleshooting.md) - Performance issues
- [Examples](examples.md) - Performance test examples
