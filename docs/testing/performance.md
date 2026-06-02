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

### Current Performance

**Unit Tests:**
**Overall (current):**
- Total Tests: 3,000+ across 147 files
- Run `pytest --collect-only -q` for exact current counts by category
- Use `pytest -n auto` for parallel execution

> **Note:** The per-category timing benchmarks below are from v2.0.0 (151 tests).
> Average times per test remain representative; total counts have grown significantly.

| Category | Count | Total Time | Avg Time/Test |
|----------|-------|------------|---------------|
| Crop | 11 | 2.8s | 255ms |
| Denoise | 25 | 8.5s | 340ms |
| Black Ref | 27 | 9.2s | 341ms |
| Z-Atten | 20 | 7.8s | 390ms |
| **Total Unit** | **83** | **28.3s** | **341ms** |

**Integration Tests:**
| Category | Count | Total Time | Avg Time/Test |
|----------|-------|------------|---------------|
| Pipeline | 15 | 45s | 3.0s |
| Streamlit | 28 | 38s | 1.4s |
| **Total Integration** | **43** | **83s** | **1.9s** |

**GUI Tests:**
| Type | Count | Total Time | Avg Time/Test |
|------|-------|------------|---------------|
| AppTest | 12 | 18s | 1.5s |
| Selenium | 8 | 96s | 12s |
| **Total GUI** | **20** | **114s** | **5.7s** |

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

Install:
```bash
pip install pytest-benchmark
```

Usage:
```python
import pytest

@pytest.mark.benchmark
def test_crop_performance(benchmark):
    """Benchmark crop operation."""
    volume = np.random.rand(10, 512, 512)

    # Benchmark the function
    result = benchmark(crop_volume, volume, mode="xy_only")

    assert result.shape[2] < volume.shape[2]
```

Run benchmarks:
```bash
# Run benchmark tests
pytest -m benchmark --benchmark-only

# Compare with previous run
pytest -m benchmark --benchmark-compare
```

**Output:**
```
--------------------- benchmark: 1 tests --------------------
Name                         Min      Max     Mean    StdDev
--------------------------------------------------------------
test_crop_performance     234ms    256ms    242ms     8.2ms
--------------------------------------------------------------
```

---

## Performance Markers

### Creating Performance Tests

```python
import pytest

@pytest.mark.performance
@pytest.mark.slow
def test_segmentation_throughput():
    """Test segmentation throughput on large volume."""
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

Run performance tests:
```bash
pytest -m performance -v -s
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

@pytest.mark.performance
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

@pytest.mark.performance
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

**Results:**
| Workers | Time | Speedup |
|---------|------|---------|
| 1 (serial) | 225s | 1.0x |
| 2 | 125s | 1.8x |
| 4 | 75s | 3.0x |
| auto (8) | 58s | 3.9x |

---

## GPU Performance

### GPU vs CPU Comparison

```python
import pytest
import torch

@pytest.mark.gpu
@pytest.mark.performance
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

**Expected Results:**
| Volume Size | CPU Time | GPU Time | Speedup |
|-------------|----------|----------|---------|
| 10 × 512² | 15s | 3s | 5.0x |
| 40 × 512² | 180s | 25s | 7.2x |
| 100 × 1024² | 850s | 95s | 8.9x |

---

## Regression Testing

### Tracking Performance Over Time

Create baseline:
```bash
# Run benchmarks and save results
pytest -m benchmark --benchmark-save=baseline
```

Compare with baseline:
```bash
# Compare current performance with baseline
pytest -m benchmark --benchmark-compare=baseline
```

**Output:**
```
----------------------- benchmark: 2 tests ------------------------
Name                    Min (baseline)   Min (current)   Change
-------------------------------------------------------------------
test_crop_performance        234ms            238ms      +1.7%
test_segment_performance     2.45s            2.38s      -2.9%
-------------------------------------------------------------------
```

### Continuous Performance Monitoring

Add to CI:
```yaml
# .github/workflows/performance.yml
name: Performance Tests

on:
  pull_request:
    branches: [main]

jobs:
  benchmark:
    runs-on: ubuntu-latest
    steps:
      - name: Run benchmarks
        run: pytest -m benchmark --benchmark-json=output.json

      - name: Compare with main
        run: |
          git fetch origin main
          git checkout origin/main
          pytest -m benchmark --benchmark-json=baseline.json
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

@pytest.mark.performance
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

@pytest.mark.performance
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
- [CI/CD Integration](ci-cd.md) - Automated performance testing
- [Troubleshooting](troubleshooting.md) - Performance issues
- [Examples](examples.md) - Performance test examples
