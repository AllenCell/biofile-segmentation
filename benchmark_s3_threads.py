#!/usr/bin/env python
"""Benchmark ND2 read throughput: Local vs S3, BioIO vs RemoteND2Reader."""

import time
import argparse
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# Default test paths
S3_URL = "https://s3.us-west-2.amazonaws.com/production.files.allencell.org/1ec/c24/341/f2b/c8a/3a9/e45/760/02a/524/76/3500008049_20251125_NIKON1_3.1_5.1.nd2"
LOCAL_PATH = r"\\allen\programs\allencell\data\proj0\1ec\c24\341\f2b\c8a\3a9\e45\760\02a\524\76\3500008049_20251125_NIKON1_3.1_5.1.nd2"

# Connection counts to test
THREAD_COUNTS = [32, 64, 96, 128]

# Number of parallel Z-stack jobs to run (to saturate bandwidth)
PARALLEL_JOBS = 4

# Extended parallel job counts to test
PARALLEL_JOB_COUNTS = [4, 8, 16]

# Number of Z-stacks to read per test
NUM_ZSTACKS = 2


def timestamp():
    """Get current timestamp string."""
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def benchmark_io_vs_decode(path: str, max_workers: int = 32) -> dict:
    """Benchmark to separate I/O time from decompression time."""
    import zlib
    import struct
    import threading
    import concurrent.futures

    print(f"\n  [{timestamp()}] I/O vs Decode benchmark @ {max_workers} threads...")

    # First, get chunk info from reader
    from bfs2.io.remote_file_utils import RemoteND2Reader
    reader = RemoteND2Reader(path)

    # Get chunk offsets for T=0, C=0
    chunk_info = []
    for z in range(reader.num_z):
        frame_idx = reader._get_frame_index(0, 0, z, 0)
        chunk_key = f'ImageDataSeq|{frame_idx}!'.encode()
        if chunk_key in reader._chunkmap:
            offset, _ = reader._chunkmap[chunk_key]
            chunk_info.append((z, offset))

    frame_bytes = reader.height * reader.width * reader.dtype.itemsize * reader.component_count
    chunk_size_estimate = 16 + 8192 + frame_bytes + 1024

    # Phase 1: Read all chunks (I/O only, no decompression)
    print(f"    [{timestamp()}] Phase 1: Reading {len(chunk_info)} chunks (I/O only)...")
    thread_local = threading.local()
    raw_chunks = {}
    total_raw_bytes = [0]

    def get_file():
        if not hasattr(thread_local, 'f'):
            thread_local.f = open(path, 'rb')
        return thread_local.f

    def read_chunk(z_offset):
        z_idx, offset = z_offset
        f = get_file()
        f.seek(offset)
        data = f.read(chunk_size_estimate)
        total_raw_bytes[0] += len(data)
        return z_idx, data

    io_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        for z_idx, data in executor.map(read_chunk, chunk_info):
            raw_chunks[z_idx] = data
    io_time = time.perf_counter() - io_start
    io_gbps = (total_raw_bytes[0] * 8 / 1e9) / io_time

    print(f"    [{timestamp()}] I/O complete: {total_raw_bytes[0]/1024/1024:.1f} MB in {io_time:.2f}s = {io_gbps:.2f} Gbit/s RAW")

    # Phase 2: Decompress all chunks (CPU only)
    print(f"    [{timestamp()}] Phase 2: Decompressing {len(raw_chunks)} chunks...")
    total_decompressed = [0]

    def decompress_chunk(z_idx):
        chunk_bytes = raw_chunks[z_idx]
        name_length = struct.unpack('<I', chunk_bytes[4:8])[0]
        data_length = struct.unpack('<Q', chunk_bytes[8:16])[0]
        data_start = 16 + name_length
        raw_bytes = chunk_bytes[data_start:data_start + data_length]

        # Skip 8-byte header and decompress
        if len(raw_bytes) > 8 and raw_bytes[8] == 0x78:
            decompressed = zlib.decompress(raw_bytes[8:])
        else:
            decompressed = raw_bytes[8:]
        total_decompressed[0] += len(decompressed)
        return z_idx, len(decompressed)

    decode_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        list(executor.map(decompress_chunk, raw_chunks.keys()))
    decode_time = time.perf_counter() - decode_start
    decode_gbps = (total_decompressed[0] * 8 / 1e9) / decode_time

    print(f"    [{timestamp()}] Decode complete: {total_decompressed[0]/1024/1024:.1f} MB in {decode_time:.2f}s = {decode_gbps:.2f} Gbit/s")

    compression_ratio = total_decompressed[0] / total_raw_bytes[0]
    print(f"    [{timestamp()}] Compression ratio: {compression_ratio:.2f}x")
    print(f"    [{timestamp()}] I/O: {io_time:.2f}s ({io_time/(io_time+decode_time)*100:.0f}%), Decode: {decode_time:.2f}s ({decode_time/(io_time+decode_time)*100:.0f}%)")

    reader.close()

    return {
        'reader': 'I/O vs Decode',
        'mode': 'analysis',
        'io_time': io_time,
        'io_gbps': io_gbps,
        'decode_time': decode_time,
        'decode_gbps': decode_gbps,
        'compression_ratio': compression_ratio,
        'raw_bytes': total_raw_bytes[0],
        'decompressed_bytes': total_decompressed[0],
    }


def benchmark_nd2_reader_multiprocessing(path: str, max_workers: int, num_reads: int = 2) -> dict:
    """Benchmark ND2Reader with ProcessPoolExecutor for true parallel decompression."""
    from bfs2.io.remote_file_utils import RemoteND2Reader

    print(f"\n  [{timestamp()}] ND2Reader (multiprocessing) @ {max_workers} processes...")

    print(f"    [{timestamp()}] Creating reader...")
    t0 = time.perf_counter()
    reader = RemoteND2Reader(path)
    print(f"    [{timestamp()}] Reader created in {time.perf_counter()-t0:.2f}s")

    total_bytes = 0
    total_time = 0

    for i in range(num_reads):
        t_idx = i
        c_idx = 0
        s_idx = 0

        print(f"    [{timestamp()}] Starting read T={t_idx} C={c_idx} (multiprocessing)...")
        start = time.perf_counter()
        zstack = reader.read_zstack(t=t_idx, c=c_idx, s=s_idx, max_workers=max_workers, use_multiprocessing=True)
        elapsed = time.perf_counter() - start

        bytes_read = zstack.nbytes
        throughput_mbps = (bytes_read / 1024 / 1024) / elapsed
        throughput_gbps = (bytes_read * 8 / 1e9) / elapsed

        total_bytes += bytes_read
        total_time += elapsed

        print(f"    [{timestamp()}] T={t_idx}: {bytes_read/1024/1024:.1f} MB in {elapsed:.1f}s = {throughput_mbps:.1f} MB/s ({throughput_gbps:.2f} Gbit/s)")

    reader.close()

    avg_throughput_mbps = (total_bytes / 1024 / 1024) / total_time
    avg_throughput_gbps = (total_bytes * 8 / 1e9) / total_time

    return {
        'reader': 'ND2Reader (MP)',
        'mode': 'sequential',
        'max_workers': max_workers,
        'num_reads': num_reads,
        'total_bytes': total_bytes,
        'total_time': total_time,
        'avg_throughput_MBps': avg_throughput_mbps,
        'avg_throughput_Gbps': avg_throughput_gbps,
    }


def benchmark_nd2_reader_pipeline(path: str, io_workers: int, decode_workers: int, num_reads: int = 2) -> dict:
    """Benchmark ND2Reader with decoupled I/O + decode pipeline."""
    from bfs2.io.remote_file_utils import RemoteND2Reader

    print(f"\n  [{timestamp()}] ND2Reader (pipeline) @ {io_workers} I/O threads + {decode_workers} decode processes...")

    print(f"    [{timestamp()}] Creating reader...")
    t0 = time.perf_counter()
    reader = RemoteND2Reader(path)
    print(f"    [{timestamp()}] Reader created in {time.perf_counter()-t0:.2f}s")

    total_bytes = 0
    total_time = 0

    for i in range(num_reads):
        t_idx = i
        c_idx = 0
        s_idx = 0

        print(f"    [{timestamp()}] Starting read T={t_idx} C={c_idx} (pipeline)...")
        start = time.perf_counter()
        zstack = reader.read_zstack(
            t=t_idx, c=c_idx, s=s_idx,
            use_pipeline=True, io_workers=io_workers, decode_workers=decode_workers
        )
        elapsed = time.perf_counter() - start

        bytes_read = zstack.nbytes
        throughput_mbps = (bytes_read / 1024 / 1024) / elapsed
        throughput_gbps = (bytes_read * 8 / 1e9) / elapsed

        total_bytes += bytes_read
        total_time += elapsed

        print(f"    [{timestamp()}] T={t_idx}: {bytes_read/1024/1024:.1f} MB in {elapsed:.1f}s = {throughput_mbps:.1f} MB/s ({throughput_gbps:.2f} Gbit/s)")

    reader.close()

    avg_throughput_mbps = (total_bytes / 1024 / 1024) / total_time
    avg_throughput_gbps = (total_bytes * 8 / 1e9) / total_time

    return {
        'reader': 'ND2Reader (pipeline)',
        'mode': 'pipeline',
        'max_workers': f'{io_workers}io+{decode_workers}dec',
        'num_reads': num_reads,
        'total_bytes': total_bytes,
        'total_time': total_time,
        'avg_throughput_MBps': avg_throughput_mbps,
        'avg_throughput_Gbps': avg_throughput_gbps,
    }


def benchmark_remote_nd2_reader_sequential(path: str, max_workers: int, num_reads: int = 2) -> dict:
    """Benchmark RemoteND2Reader with sequential reads."""
    from bfs2.io.remote_file_utils import RemoteND2Reader

    print(f"\n  [{timestamp()}] RemoteND2Reader (sequential) @ {max_workers} threads...")

    print(f"    [{timestamp()}] Creating reader...")
    t0 = time.perf_counter()
    reader = RemoteND2Reader(path)
    print(f"    [{timestamp()}] Reader created in {time.perf_counter()-t0:.2f}s")

    total_bytes = 0
    total_time = 0

    for i in range(num_reads):
        t_idx = i
        c_idx = 0
        s_idx = 0

        print(f"    [{timestamp()}] Starting read T={t_idx} C={c_idx}...")
        start = time.perf_counter()
        zstack = reader.read_zstack(t=t_idx, c=c_idx, s=s_idx, max_workers=max_workers)
        elapsed = time.perf_counter() - start

        bytes_read = zstack.nbytes
        throughput_mbps = (bytes_read / 1024 / 1024) / elapsed
        throughput_gbps = (bytes_read * 8 / 1e9) / elapsed

        total_bytes += bytes_read
        total_time += elapsed

        print(f"    [{timestamp()}] T={t_idx}: {bytes_read/1024/1024:.1f} MB in {elapsed:.1f}s = {throughput_mbps:.1f} MB/s ({throughput_gbps:.2f} Gbit/s)")

    reader.close()

    avg_throughput_mbps = (total_bytes / 1024 / 1024) / total_time
    avg_throughput_gbps = (total_bytes * 8 / 1e9) / total_time

    return {
        'reader': 'RemoteND2Reader',
        'mode': 'sequential',
        'max_workers': max_workers,
        'num_reads': num_reads,
        'total_bytes': total_bytes,
        'total_time': total_time,
        'avg_throughput_MBps': avg_throughput_mbps,
        'avg_throughput_Gbps': avg_throughput_gbps,
    }


def benchmark_remote_nd2_reader_parallel(path: str, threads_per_job: int, parallel_jobs: int = 4) -> dict:
    """Benchmark RemoteND2Reader with parallel jobs to saturate bandwidth."""
    from bfs2.io.remote_file_utils import RemoteND2Reader

    total_threads = threads_per_job * parallel_jobs
    print(f"\n  [{timestamp()}] RemoteND2Reader (parallel x{parallel_jobs}) @ {threads_per_job} threads/job ({total_threads} total)...")

    # Create jobs: different T/C combinations
    jobs = []
    for t in range(min(parallel_jobs, 4)):
        for c in range(min(2, parallel_jobs - len(jobs))):
            if len(jobs) < parallel_jobs:
                jobs.append((t, c, 0))

    def read_zstack(job_args):
        t_idx, c_idx, s_idx = job_args
        print(f"      [{timestamp()}] Job T={t_idx} C={c_idx}: Creating reader...")
        reader = RemoteND2Reader(path)
        print(f"      [{timestamp()}] Job T={t_idx} C={c_idx}: Starting download...")
        start = time.perf_counter()
        zstack = reader.read_zstack(t=t_idx, c=c_idx, s=s_idx, max_workers=threads_per_job)
        elapsed = time.perf_counter() - start
        reader.close()
        print(f"      [{timestamp()}] Job T={t_idx} C={c_idx}: Done in {elapsed:.1f}s")
        return zstack.nbytes, elapsed, t_idx, c_idx

    total_bytes = 0
    print(f"    [{timestamp()}] Starting {parallel_jobs} parallel jobs...")
    start_all = time.perf_counter()

    with ThreadPoolExecutor(max_workers=parallel_jobs) as executor:
        futures = [executor.submit(read_zstack, job) for job in jobs]

        for future in as_completed(futures):
            bytes_read, elapsed, t_idx, c_idx = future.result()
            total_bytes += bytes_read
            throughput_gbps = (bytes_read * 8 / 1e9) / elapsed
            print(f"    [{timestamp()}] T={t_idx} C={c_idx}: {bytes_read/1024/1024:.1f} MB in {elapsed:.1f}s = {throughput_gbps:.2f} Gbit/s")

    total_time = time.perf_counter() - start_all

    agg_throughput_mbps = (total_bytes / 1024 / 1024) / total_time
    agg_throughput_gbps = (total_bytes * 8 / 1e9) / total_time

    print(f"    [{timestamp()}] AGGREGATE: {total_bytes/1024/1024:.1f} MB in {total_time:.1f}s = {agg_throughput_gbps:.2f} Gbit/s")

    return {
        'reader': 'RemoteND2Reader',
        'mode': f'parallel_x{parallel_jobs}',
        'max_workers': f'{threads_per_job}x{parallel_jobs}',
        'num_reads': parallel_jobs,
        'total_bytes': total_bytes,
        'total_time': total_time,
        'avg_throughput_MBps': agg_throughput_mbps,
        'avg_throughput_Gbps': agg_throughput_gbps,
    }


def benchmark_bioio_dask(path: str, num_reads: int = 2) -> dict:
    """Benchmark BioIO reader using dask delayed loading (local paths only)."""
    from bioio import BioImage

    print(f"\n  [{timestamp()}] BioIO (dask delayed)...")

    print(f"    [{timestamp()}] Creating BioImage...")
    t0 = time.perf_counter()
    img = BioImage(path)
    print(f"    [{timestamp()}] BioImage created in {time.perf_counter()-t0:.2f}s")

    print(f"    [{timestamp()}] Accessing dask_data...")
    t0 = time.perf_counter()
    dask_arr = img.dask_data
    print(f"    [{timestamp()}] dask_data accessed in {time.perf_counter()-t0:.2f}s, shape={dask_arr.shape}")

    total_bytes = 0
    total_time = 0

    for i in range(num_reads):
        t_idx = i
        c_idx = 0

        print(f"    [{timestamp()}] Starting compute T={t_idx} C={c_idx}...")
        start = time.perf_counter()
        zstack = dask_arr[t_idx, c_idx, :, :, :].compute()
        elapsed = time.perf_counter() - start

        bytes_read = zstack.nbytes
        throughput_mbps = (bytes_read / 1024 / 1024) / elapsed
        throughput_gbps = (bytes_read * 8 / 1e9) / elapsed

        total_bytes += bytes_read
        total_time += elapsed

        print(f"    [{timestamp()}] T={t_idx}: {bytes_read/1024/1024:.1f} MB in {elapsed:.1f}s = {throughput_mbps:.1f} MB/s ({throughput_gbps:.2f} Gbit/s)")

    del img

    avg_throughput_mbps = (total_bytes / 1024 / 1024) / total_time
    avg_throughput_gbps = (total_bytes * 8 / 1e9) / total_time

    return {
        'reader': 'BioIO (dask)',
        'mode': 'sequential',
        'max_workers': 'N/A',
        'num_reads': num_reads,
        'total_bytes': total_bytes,
        'total_time': total_time,
        'avg_throughput_MBps': avg_throughput_mbps,
        'avg_throughput_Gbps': avg_throughput_gbps,
    }


def benchmark_bioio_parallel(path: str, parallel_jobs: int = 4) -> dict:
    """Benchmark BioIO with parallel dask reads."""
    from bioio import BioImage

    print(f"\n  [{timestamp()}] BioIO (parallel x{parallel_jobs})...")

    # Create jobs
    jobs = []
    for t in range(min(parallel_jobs, 4)):
        for c in range(min(2, parallel_jobs - len(jobs))):
            if len(jobs) < parallel_jobs:
                jobs.append((t, c))

    def read_zstack(job_args):
        t_idx, c_idx = job_args
        print(f"      [{timestamp()}] Job T={t_idx} C={c_idx}: Creating BioImage...")
        img = BioImage(path)
        print(f"      [{timestamp()}] Job T={t_idx} C={c_idx}: Starting compute...")
        start = time.perf_counter()
        zstack = img.dask_data[t_idx, c_idx, :, :, :].compute()
        elapsed = time.perf_counter() - start
        del img
        print(f"      [{timestamp()}] Job T={t_idx} C={c_idx}: Done in {elapsed:.1f}s")
        return zstack.nbytes, elapsed, t_idx, c_idx

    total_bytes = 0
    print(f"    [{timestamp()}] Starting {parallel_jobs} parallel jobs...")
    start_all = time.perf_counter()

    with ThreadPoolExecutor(max_workers=parallel_jobs) as executor:
        futures = [executor.submit(read_zstack, job) for job in jobs]

        for future in as_completed(futures):
            bytes_read, elapsed, t_idx, c_idx = future.result()
            total_bytes += bytes_read
            throughput_gbps = (bytes_read * 8 / 1e9) / elapsed
            print(f"    [{timestamp()}] T={t_idx} C={c_idx}: {bytes_read/1024/1024:.1f} MB in {elapsed:.1f}s = {throughput_gbps:.2f} Gbit/s")

    total_time = time.perf_counter() - start_all

    agg_throughput_mbps = (total_bytes / 1024 / 1024) / total_time
    agg_throughput_gbps = (total_bytes * 8 / 1e9) / total_time

    print(f"    [{timestamp()}] AGGREGATE: {total_bytes/1024/1024:.1f} MB in {total_time:.1f}s = {agg_throughput_gbps:.2f} Gbit/s")

    return {
        'reader': 'BioIO (dask)',
        'mode': f'parallel_x{parallel_jobs}',
        'max_workers': 'N/A',
        'num_reads': parallel_jobs,
        'total_bytes': total_bytes,
        'total_time': total_time,
        'avg_throughput_MBps': agg_throughput_mbps,
        'avg_throughput_Gbps': agg_throughput_gbps,
    }


def run_local_benchmarks(local_path: str, thread_counts: list, num_reads: int, parallel_jobs: int) -> list:
    """Run all benchmarks on local network path."""
    print("\n" + "=" * 70)
    print(f"[{timestamp()}] LOCAL NETWORK PATH BENCHMARKS")
    print("=" * 70)
    print(f"Path: {local_path}")

    if not Path(local_path).exists():
        print(f"ERROR: Local path does not exist: {local_path}")
        return []

    results = []

    # Test BioIO with dask (sequential)
    print(f"\n[{timestamp()}] --- BioIO (dask delayed) ---")
    try:
        result = benchmark_bioio_dask(local_path, num_reads)
        result['source'] = 'LOCAL'
        results.append(result)
    except Exception as e:
        print(f"  ERROR: {e}")
        results.append({'reader': 'BioIO (dask)', 'mode': 'sequential', 'source': 'LOCAL', 'error': str(e)})

    # Test BioIO with parallel jobs
    print(f"\n[{timestamp()}] --- BioIO (parallel) ---")
    try:
        result = benchmark_bioio_parallel(local_path, parallel_jobs)
        result['source'] = 'LOCAL'
        results.append(result)
    except Exception as e:
        print(f"  ERROR: {e}")
        results.append({'reader': 'BioIO (dask)', 'mode': f'parallel_x{parallel_jobs}', 'source': 'LOCAL', 'error': str(e)})

    # Test RemoteND2Reader with local path (for comparison with same decoder as S3)
    print(f"\n[{timestamp()}] --- RemoteND2Reader (local file) ---")
    for thread_count in thread_counts:
        try:
            result = benchmark_remote_nd2_reader_sequential(local_path, thread_count, num_reads)
            result['source'] = 'LOCAL'
            result['reader'] = 'ND2Reader'  # Shorter name for local
            results.append(result)
        except Exception as e:
            print(f"  ERROR at {thread_count} threads: {e}")
            results.append({
                'reader': 'ND2Reader',
                'mode': 'sequential',
                'source': 'LOCAL',
                'max_workers': thread_count,
                'error': str(e),
            })

    # Test RemoteND2Reader parallel with local path
    print(f"\n[{timestamp()}] --- RemoteND2Reader parallel (local file) ---")
    for threads_per_job in [8, 16, 32]:
        try:
            result = benchmark_remote_nd2_reader_parallel(local_path, threads_per_job, parallel_jobs)
            result['source'] = 'LOCAL'
            result['reader'] = 'ND2Reader'  # Shorter name for local
            results.append(result)
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({
                'reader': 'ND2Reader',
                'mode': f'parallel_x{parallel_jobs}',
                'source': 'LOCAL',
                'max_workers': f'{threads_per_job}x{parallel_jobs}',
                'error': str(e),
            })

    return results


def run_local_mp_benchmarks(local_path: str, num_reads: int) -> list:
    """Run multiprocessing benchmarks on local network path."""
    print("\n" + "=" * 70)
    print(f"[{timestamp()}] MULTIPROCESSING BENCHMARKS (bypassing GIL)")
    print("=" * 70)
    print(f"Path: {local_path}")

    if not Path(local_path).exists():
        print(f"ERROR: Local path does not exist: {local_path}")
        return []

    results = []

    # Test multiprocessing with different worker counts
    # Windows has a limit of 61 workers for ProcessPoolExecutor
    import os
    import sys
    cpu_count = os.cpu_count() or 8
    max_allowed = 61 if sys.platform == 'win32' else 256
    worker_counts = [min(cpu_count // 2, max_allowed), min(cpu_count, max_allowed), min(cpu_count * 2, max_allowed)]
    # Remove duplicates while preserving order
    worker_counts = list(dict.fromkeys(worker_counts))

    for workers in worker_counts:
        print(f"\n[{timestamp()}] --- ND2Reader (multiprocessing) @ {workers} processes ---")
        try:
            result = benchmark_nd2_reader_multiprocessing(local_path, workers, num_reads)
            result['source'] = 'LOCAL'
            results.append(result)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                'reader': 'ND2Reader (MP)',
                'mode': 'sequential',
                'source': 'LOCAL',
                'max_workers': workers,
                'error': str(e),
            })

    return results


def run_s3_mp_benchmarks(s3_url: str, num_reads: int) -> list:
    """Run multiprocessing benchmarks on S3 path."""
    print("\n" + "=" * 70)
    print(f"[{timestamp()}] S3 MULTIPROCESSING BENCHMARKS (bypassing GIL)")
    print("=" * 70)
    print(f"URL: {s3_url[:80]}...")

    results = []

    # Test multiprocessing with different worker counts
    # Windows has a limit of 61 workers for ProcessPoolExecutor
    import os
    import sys
    cpu_count = os.cpu_count() or 8
    max_allowed = 61 if sys.platform == 'win32' else 256
    worker_counts = [min(cpu_count // 2, max_allowed), min(cpu_count, max_allowed), min(cpu_count * 2, max_allowed)]
    # Remove duplicates while preserving order
    worker_counts = list(dict.fromkeys(worker_counts))

    for workers in worker_counts:
        print(f"\n[{timestamp()}] --- ND2Reader S3 (multiprocessing) @ {workers} processes ---")
        try:
            result = benchmark_nd2_reader_multiprocessing(s3_url, workers, num_reads)
            result['source'] = 'S3'
            result['reader'] = 'ND2Reader S3 (MP)'
            results.append(result)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                'reader': 'ND2Reader S3 (MP)',
                'mode': 'sequential',
                'source': 'S3',
                'max_workers': workers,
                'error': str(e),
            })

    return results


def run_pipeline_benchmarks(path: str, num_reads: int, source: str = 'LOCAL') -> list:
    """Run pipeline benchmarks (decoupled I/O + decode)."""
    import os
    import sys

    print("\n" + "=" * 70)
    print(f"[{timestamp()}] PIPELINE BENCHMARKS (decoupled I/O + decode)")
    print("=" * 70)
    if source == 'LOCAL':
        print(f"Path: {path}")
        if not Path(path).exists():
            print(f"ERROR: Local path does not exist: {path}")
            return []
    else:
        print(f"URL: {path[:80]}...")

    results = []
    cpu_count = os.cpu_count() or 8
    # Windows has a limit of 61 workers for ProcessPoolExecutor
    max_decode = 61 if sys.platform == 'win32' else cpu_count * 2

    # Test different I/O and decode worker combinations
    # Goal: find optimal balance between I/O threads and decode processes
    configs = [
        (32, min(cpu_count, max_decode)),          # Standard: 32 I/O, cpu_count decode
        (64, min(cpu_count, max_decode)),          # More I/O threads
        (128, min(cpu_count, max_decode)),         # Even more I/O threads
        (64, min(cpu_count * 2, max_decode)),      # More decode processes
        (128, min(cpu_count * 2, max_decode)),     # Both maxed out
    ]
    # Remove duplicate configs
    configs = list(dict.fromkeys(configs))

    for io_workers, decode_workers in configs:
        print(f"\n[{timestamp()}] --- Pipeline: {io_workers} I/O + {decode_workers} decode ---")
        try:
            result = benchmark_nd2_reader_pipeline(path, io_workers, decode_workers, num_reads)
            result['source'] = source
            results.append(result)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                'reader': 'ND2Reader (pipeline)',
                'mode': 'pipeline',
                'source': source,
                'max_workers': f'{io_workers}io+{decode_workers}dec',
                'error': str(e),
            })

    return results


def run_s3_benchmarks(s3_url: str, thread_counts: list, num_reads: int, parallel_jobs: int, extended_parallel: bool = False) -> list:
    """Run benchmarks on S3 path (RemoteND2Reader only)."""
    print("\n" + "=" * 70)
    print(f"[{timestamp()}] S3 REMOTE PATH BENCHMARKS")
    print("=" * 70)
    print(f"URL: {s3_url[:80]}...")

    results = []

    # Sequential tests at different thread counts
    print(f"\n[{timestamp()}] --- RemoteND2Reader (sequential) ---")
    for thread_count in thread_counts:
        try:
            result = benchmark_remote_nd2_reader_sequential(s3_url, thread_count, num_reads)
            result['source'] = 'S3'
            results.append(result)
        except Exception as e:
            print(f"  ERROR at {thread_count} threads: {e}")
            results.append({
                'reader': 'RemoteND2Reader',
                'mode': 'sequential',
                'source': 'S3',
                'max_workers': thread_count,
                'error': str(e),
            })

    # Parallel tests with different thread-per-job counts
    # Total connections = threads_per_job * parallel_jobs
    # Test: 8x4=32, 16x4=64, 32x4=128 total connections
    print(f"\n[{timestamp()}] --- RemoteND2Reader (parallel jobs) ---")
    for threads_per_job in [8, 16, 32]:
        try:
            result = benchmark_remote_nd2_reader_parallel(s3_url, threads_per_job, parallel_jobs)
            result['source'] = 'S3'
            results.append(result)
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({
                'reader': 'RemoteND2Reader',
                'mode': f'parallel_x{parallel_jobs}',
                'source': 'S3',
                'max_workers': f'{threads_per_job}x{parallel_jobs}',
                'error': str(e),
            })

    # Extended parallel tests with more jobs (to test if more parallelism helps S3)
    if extended_parallel:
        for job_count in [8, 16]:
            print(f"\n[{timestamp()}] --- RemoteND2Reader (parallel x{job_count} jobs) ---")
            # Use 8 threads per job to avoid overwhelming S3
            try:
                result = benchmark_remote_nd2_reader_parallel(s3_url, 8, job_count)
                result['source'] = 'S3'
                results.append(result)
            except Exception as e:
                print(f"  ERROR: {e}")
                results.append({
                    'reader': 'RemoteND2Reader',
                    'mode': f'parallel_x{job_count}',
                    'source': 'S3',
                    'max_workers': f'8x{job_count}',
                    'error': str(e),
                })

    return results


def format_summary(all_results: list) -> str:
    """Format comparison summary as string."""
    lines = []
    lines.append("\n" + "=" * 70)
    lines.append("SUMMARY COMPARISON")
    lines.append("=" * 70)
    lines.append(f"{'Source':<8} {'Reader':<16} {'Mode':<14} {'Threads':<10} {'Gbit/s':<10}")
    lines.append("-" * 70)

    local_results = [r for r in all_results if r.get('source') == 'LOCAL']
    s3_results = [r for r in all_results if r.get('source') == 'S3']

    best_local = None
    best_local_throughput = 0
    best_s3 = None
    best_s3_throughput = 0

    for result in local_results:
        if 'error' in result:
            lines.append(f"{'LOCAL':<8} {result.get('reader', 'N/A'):<16} {result.get('mode', 'N/A'):<14} {'N/A':<10} {'ERROR':<10}")
        else:
            threads = str(result.get('max_workers', 'N/A'))
            gbps = result['avg_throughput_Gbps']
            lines.append(f"{'LOCAL':<8} {result['reader']:<16} {result['mode']:<14} {threads:<10} {gbps:<10.2f}")

            if gbps > best_local_throughput:
                best_local_throughput = gbps
                best_local = result

    lines.append("-" * 70)

    for result in s3_results:
        if 'error' in result:
            lines.append(f"{'S3':<8} {result.get('reader', 'N/A'):<16} {result.get('mode', 'N/A'):<14} {'N/A':<10} {'ERROR':<10}")
        else:
            threads = str(result.get('max_workers', 'N/A'))
            gbps = result['avg_throughput_Gbps']
            lines.append(f"{'S3':<8} {result['reader']:<16} {result['mode']:<14} {threads:<10} {gbps:<10.2f}")

            if gbps > best_s3_throughput:
                best_s3_throughput = gbps
                best_s3 = result

    lines.append("=" * 70)
    lines.append("\nBEST RESULTS:")
    if best_local:
        lines.append(f"  LOCAL: {best_local['reader']} ({best_local['mode']}) = {best_local_throughput:.2f} Gbit/s")
    if best_s3:
        lines.append(f"  S3:    {best_s3['reader']} ({best_s3['mode']}) = {best_s3_throughput:.2f} Gbit/s")

    if best_local and best_s3 and best_s3_throughput > 0:
        ratio = best_local_throughput / best_s3_throughput
        lines.append(f"\n  Local is {ratio:.1f}x faster than S3")

    lines.append("\nNOTE: Throughput = decompressed_bytes / total_time (includes decode overhead).")
    lines.append("      Raw network throughput is ~3-5x higher (data is zlib compressed).")
    lines.append("      Task Manager shows raw bytes; this benchmark shows effective throughput.")

    return "\n".join(lines)


def print_summary(all_results: list):
    """Print comparison summary."""
    print(format_summary(all_results))


def save_results_to_file(all_results: list, output_path: str, config: dict):
    """Save benchmark results to a text file."""
    with open(output_path, 'w') as f:
        f.write("ND2 Read Throughput Benchmark Results\n")
        f.write("=" * 70 + "\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Thread counts: {config['thread_counts']}\n")
        f.write(f"Sequential reads: {config['num_reads']}\n")
        f.write(f"Parallel jobs: {config['parallel_jobs']}\n")
        if config.get('local_path'):
            f.write(f"Local path: {config['local_path']}\n")
        if config.get('s3_url'):
            f.write(f"S3 URL: {config['s3_url']}\n")
        f.write("\n")

        # Detailed results
        f.write("DETAILED RESULTS\n")
        f.write("-" * 70 + "\n")
        for result in all_results:
            f.write(f"\n{result.get('source', 'N/A')} - {result.get('reader', 'N/A')} ({result.get('mode', 'N/A')})\n")
            if 'error' in result:
                f.write(f"  ERROR: {result['error']}\n")
            else:
                f.write(f"  Threads: {result.get('max_workers', 'N/A')}\n")
                f.write(f"  Reads: {result.get('num_reads', 'N/A')}\n")
                f.write(f"  Total bytes: {result.get('total_bytes', 0) / 1024 / 1024:.1f} MB\n")
                f.write(f"  Total time: {result.get('total_time', 0):.2f} s\n")
                f.write(f"  Throughput: {result.get('avg_throughput_MBps', 0):.1f} MB/s ({result.get('avg_throughput_Gbps', 0):.2f} Gbit/s)\n")

        # Summary
        f.write(format_summary(all_results))
        f.write("\n")

    print(f"\n[{timestamp()}] Results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark ND2 read throughput")
    parser.add_argument("--local", type=str, default=LOCAL_PATH,
                        help="Local network path to ND2 file")
    parser.add_argument("--s3", type=str, default=S3_URL,
                        help="S3 URL to ND2 file")
    parser.add_argument("--threads", type=str, default="32,64,96,128",
                        help="Comma-separated thread counts to test")
    parser.add_argument("--reads", type=int, default=NUM_ZSTACKS,
                        help="Number of Z-stacks for sequential tests")
    parser.add_argument("--parallel", type=int, default=PARALLEL_JOBS,
                        help="Number of parallel jobs for parallel tests")
    parser.add_argument("--local-only", action="store_true",
                        help="Only run local benchmarks")
    parser.add_argument("--s3-only", action="store_true",
                        help="Only run S3 benchmarks")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output file path for results (default: benchmark_results_YYYYMMDD_HHMMSS.txt)")
    parser.add_argument("--extended-parallel", action="store_true",
                        help="Test extended parallel job counts (8, 16) for S3 to find saturation point")
    parser.add_argument("--analyze", action="store_true",
                        help="Run I/O vs decode analysis to identify bottleneck (local only)")
    parser.add_argument("--mp", action="store_true",
                        help="Test multiprocessing (ProcessPoolExecutor) to bypass GIL for both local and S3")
    parser.add_argument("--pipeline", action="store_true",
                        help="Test decoupled I/O + decode pipeline (keeps both network and CPU saturated)")

    args = parser.parse_args()

    thread_counts = [int(x.strip()) for x in args.threads.split(",")]

    # Generate default output filename if not provided
    if args.output:
        output_file = args.output
    else:
        output_file = f"benchmark_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

    print(f"[{timestamp()}] ND2 Read Throughput Benchmark")
    print("=" * 70)
    print(f"Thread counts: {thread_counts}")
    print(f"Sequential reads: {args.reads}")
    print(f"Parallel jobs: {args.parallel}")
    print(f"Output file: {output_file}")

    all_results = []

    # Run I/O vs decode analysis if requested
    if args.analyze and not args.s3_only:
        print("\n" + "=" * 70)
        print(f"[{timestamp()}] I/O vs DECODE ANALYSIS (identifying bottleneck)")
        print("=" * 70)
        if Path(args.local).exists():
            analysis = benchmark_io_vs_decode(args.local, max_workers=32)
            print(f"\n  RESULT: I/O={analysis['io_gbps']:.2f} Gbit/s, Decode={analysis['decode_gbps']:.2f} Gbit/s")
            print(f"  Compression ratio: {analysis['compression_ratio']:.2f}x")
            if analysis['decode_time'] > analysis['io_time']:
                print(f"  BOTTLENECK: CPU (zlib decompression) - {analysis['decode_time']/(analysis['io_time']+analysis['decode_time'])*100:.0f}% of time")
            else:
                print(f"  BOTTLENECK: I/O - {analysis['io_time']/(analysis['io_time']+analysis['decode_time'])*100:.0f}% of time")
        else:
            print(f"  ERROR: Local path does not exist: {args.local}")

    # Run local benchmarks (BioIO only - works with network paths)
    if not args.s3_only:
        local_results = run_local_benchmarks(args.local, thread_counts, args.reads, args.parallel)
        all_results.extend(local_results)

    # Run multiprocessing benchmarks if requested
    if args.mp and not args.s3_only:
        mp_results = run_local_mp_benchmarks(args.local, args.reads)
        all_results.extend(mp_results)

    # Run S3 benchmarks (RemoteND2Reader only)
    if not args.local_only:
        s3_results = run_s3_benchmarks(args.s3, thread_counts, args.reads, args.parallel, args.extended_parallel)
        all_results.extend(s3_results)

    # Run S3 multiprocessing benchmarks if requested
    if args.mp and not args.local_only:
        s3_mp_results = run_s3_mp_benchmarks(args.s3, args.reads)
        all_results.extend(s3_mp_results)

    # Run pipeline benchmarks if requested (decoupled I/O + decode)
    if args.pipeline:
        if not args.s3_only:
            pipeline_local_results = run_pipeline_benchmarks(args.local, args.reads, source='LOCAL')
            all_results.extend(pipeline_local_results)
        if not args.local_only:
            pipeline_s3_results = run_pipeline_benchmarks(args.s3, args.reads, source='S3')
            all_results.extend(pipeline_s3_results)

    # Print summary
    print_summary(all_results)

    # Save results to file
    config = {
        'thread_counts': thread_counts,
        'num_reads': args.reads,
        'parallel_jobs': args.parallel,
        'local_path': args.local if not args.s3_only else None,
        's3_url': args.s3 if not args.local_only else None,
    }
    save_results_to_file(all_results, output_file, config)


if __name__ == "__main__":
    main()
