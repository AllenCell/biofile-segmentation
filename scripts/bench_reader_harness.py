#!/usr/bin/env python3
"""Shared benchmark harness for the remote readers (CZI and ND2).

This file holds the phases and the plumbing; it is not a CLI. Run
``scripts/bench_czi_reader.py`` or ``scripts/bench_nd2_reader.py`` — both are
thin wrappers that build a :class:`ReaderAdapter` and hand it to :func:`run`,
so the two formats are measured by exactly the same code and their numbers are
directly comparable.

Remote reads are bounded by how many range requests are in flight — not by
bandwidth, and not by decode. Several obvious-looking measurements get this
wrong, so this harness encodes the traps that cost us a day:

* **Never clear the reader pool between rows** unless cold cost is the thing
  being measured. Opening a CZI reader over curl re-parses the whole subblock
  directory (~5.5s on a 155k-subblock file), so a table that re-primes each row
  measures opens rather than throughput.
* **Read a different timepoint every row.** Repeating one stack lets the
  format's cache serve it and flatters the result by ~5x.
* **Hold ``cache_size_mb`` fixed unless it is the variable.** The CZI
  parked-reader pool is keyed by ``(path, cache_size_mb)``, so changing it
  silently starts an empty pool and re-pays every open.
* **Repeat and take the best.** Run-to-run spread against S3 was 4x, enough to
  invent scaling curves that are not there.
* **Always measure the raw-HTTP baseline.** Without it there is no way to tell
  "the reader is slow" from "the link is slow".
* **Scale the work with the stream width.** A fixed byte span caps concurrency:
  512 MB of 16 MB chunks is 32 tasks, so a streams=64 row had only 32 to run and
  could never exceed 32-way. The apparent plateau past 32 was this bug.
* **Watch CPU.** Near 100% of one core with many threads running means they are
  blocked on I/O, not decoding — which rules out the fixes people reach for
  first.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import statistics
import sys
import threading
import time
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RAW_CHUNK_BYTES = 16 << 20
RAW_TOTAL_BYTES = 512 << 20
# Chunks handed to each stream. A fixed total span silently caps concurrency:
# 512 MB / 16 MB is 32 tasks, so a streams=64 row had only 32 to run and could
# never exceed 32-way — the "plateau" past 32 was the harness, not the link.
# Scaling the work with the width keeps every row genuinely saturated.
RAW_CHUNKS_PER_STREAM = 2


def object_size(url: str) -> int:
    """Content-Length for *url*, or 0 when it cannot be determined.

    Ranges past the end return 416, which aborts a phase with a traceback
    instead of a measurement, so every chunk plan is clamped to this.
    """
    try:
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head, timeout=30) as resp:
            return int(resp.headers.get("Content-Length") or 0)
    except Exception:  # noqa: BLE001 - callers fall back to the fixed span
        return 0


def chunk_plan(streams: Sequence[int], size: int) -> dict[int, int]:
    """Chunks to fetch at each stream width, clamped to the object.

    Returns ``{width: n_chunks}``. Widths whose plan is smaller than the width
    itself cannot be saturated on this object; :func:`saturation_warning` says
    so rather than letting the row read as a real plateau.
    """
    floor = RAW_TOTAL_BYTES // RAW_CHUNK_BYTES
    plan = {}
    for width in streams:
        want = max(floor, width * RAW_CHUNKS_PER_STREAM)
        if size:
            # Clamp on `size`, not on the chunk count: an object smaller than one
            # chunk floors to 0, which is falsy, and skipping the clamp there
            # would plan a full span of ranges past the end — the 416 this
            # exists to avoid.
            want = min(want, max(1, size // RAW_CHUNK_BYTES))
        plan[width] = max(1, want)
    return plan


def saturation_warning(plan: dict[int, int]) -> str | None:
    """Name the widths the object is too small to actually exercise."""
    starved = [w for w, n in plan.items() if n < w]
    if not starved:
        return None
    return (
        f"  WARNING: object too small to saturate streams={starved}; those rows run fewer "
        "requests than threads and will look like a plateau. Compare only the rows below them."
    )


def ensure_bfs2_importable() -> bool:
    """Put the repo root on ``sys.path`` when ``bfs2`` is not already importable.

    Running this from ``scripts/`` — the natural thing to do — otherwise fails
    with ``ModuleNotFoundError: No module named 'bfs2'``, because only the
    script's own directory lands on ``sys.path``. An installed ``bfs2`` always
    wins; the checkout is a fallback, so this never shadows the environment the
    caller meant to measure.

    Returns True when the checkout was added.
    """
    if importlib.util.find_spec("bfs2") is not None:
        return False
    root = Path(__file__).resolve().parent.parent
    if not (root / "bfs2" / "__init__.py").exists():
        return False
    sys.path.insert(0, str(root))
    return True


def is_remote(path: str) -> bool:
    """True when *path* is a URL the curl stream handles (and raw HTTP can probe)."""
    return str(path).startswith(("http://", "https://"))


def stack_megabytes(num_z: int, height: int, width: int, itemsize: int) -> float:
    """Decoded size of one Z-stack in MB (decimal, to match MB/s and Gbit/s)."""
    return num_z * height * width * itemsize / 1e6


def rates(megabytes: float, seconds: float) -> tuple[float, float]:
    """Return ``(MB/s, Gbit/s)`` for *megabytes* transferred in *seconds*."""
    if seconds <= 0:
        return 0.0, 0.0
    mbps = megabytes / seconds
    return mbps, mbps * 8 / 1000


def best_of(fn: Callable[[], float], repeats: int) -> tuple[float, float]:
    """Run *fn* *repeats* times, returning ``(best, median)`` seconds.

    Best is the headline: it is the run least perturbed by competing traffic.
    Median comes along so a wide gap between them flags an unstable link, which
    is the signal to stop drawing conclusions from single measurements.
    """
    samples = [fn() for _ in range(max(1, repeats))]
    return min(samples), statistics.median(samples)


class CpuSampler:
    """Sample process-wide CPU while a block runs, as a multiple of one core.

    Returns ``None`` when psutil is unavailable rather than failing the run —
    the timings are the point and CPU is corroboration.
    """

    def __init__(self, interval: float = 0.1):
        self._interval = interval
        self._samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            import psutil

            self._proc = psutil.Process(os.getpid())
        except Exception:  # noqa: BLE001 - psutil is optional
            self._proc = None

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self._samples.append(self._proc.cpu_percent(None) / 100.0)
            except Exception:  # noqa: BLE001
                return

    def __enter__(self) -> CpuSampler:
        if self._proc is not None:
            self._proc.cpu_percent(None)  # prime; the first call always reads 0
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self._proc is not None and not self._samples:
            # A row shorter than one sampling interval would otherwise report no
            # CPU at all, which reads as "no data" when it is the CPU column that
            # distinguishes I/O-blocked from decode-bound. Take a final reading,
            # which psutil averages over the whole block since the priming call.
            try:
                self._samples.append(self._proc.cpu_percent(None) / 100.0)
            except Exception:  # noqa: BLE001 - psutil is optional
                pass

    @property
    def cores(self) -> float | None:
        """Peak CPU use during the block, in cores, or None without psutil."""
        return max(self._samples) if self._samples else None


def _cpu_note(cores: float | None) -> str:
    if cores is None:
        return ""
    return f"  cpu~{cores:.1f} cores"


def timepoint_warning(available: int, needed: int) -> str | None:
    """Warn when the file has too few timepoints to keep every read distinct.

    Distinct timepoints are what stop the subblock cache from serving a repeat
    and inventing a 5x speedup. Once the sweep wraps around, later rows are
    partly cache hits and are no longer comparable to earlier ones — so say so
    rather than printing numbers that quietly mean something different.
    """
    if available >= needed:
        return None
    return (
        f"  WARNING: {available} timepoint(s) available but {needed} reads planned; "
        "rows after the wrap are partly served from the subblock cache and read faster "
        "than a true first read. Compare only rows before the wrap."
    )


@dataclass
class ReaderAdapter:
    """What the phases need from a reader, so ND2 and CZI share one harness.

    ``make`` builds a fresh reader (the phases rely on construction being the
    thing that exercises any pooling), ``shape`` returns ``(height, width)`` of
    one frame, and ``reset`` drops whatever caches the format keeps so the
    "cold" measurement is genuinely cold.
    """

    label: str
    path: str
    make: Callable[[], Any]
    shape: Callable[[Any], tuple[int, int]]
    reset: Callable[[], None]
    # Optional: named transports that fetch ``size`` bytes at ``offset``.
    # Supplying these enables the 'fetch' phase, which re-runs the raw
    # baseline's byte pattern through each one instead of a bare urlopen. If a
    # transport scales like the baseline the ceiling is above the HTTP layer
    # (decode, assembly, the GIL); if it flattens where the reader flattens,
    # that transport IS the ceiling. Pass more than one to A/B them — that is
    # how you tell a pooled-session cap from an fsspec/aiohttp one without
    # theorising. CZI leaves this None: its fetches happen inside libCZI, where
    # Python cannot reach them.
    raw_fetches: dict[str, Callable[[int, int], bytes]] | None = None
    # Optional: (outer, inner) the production pipeline would use for this reader
    # at a given io_workers. Supplying it enables the 'config' phase.
    configured_shape: Callable[[int], tuple[int, int]] | None = None
    # Optional: a context manager yielding a dict that accumulates {"calls": n,
    # "bytes": n} for every byte-range request the reader makes inside the
    # block. Turns the amplification question from arithmetic into a
    # measurement: a decoded-MB/s figure cannot distinguish "the reader is slow"
    # from "the reader is fetching four times what it returns".
    fetch_counter: Callable[[], Any] | None = None


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------


def phase_baseline(url: str, streams: Sequence[int], repeats: int) -> float:
    """Raw parallel HTTP range throughput — the ceiling the reader is judged against.

    Returns the best MB/s seen, for the closing verdict.
    """
    print("\n== raw HTTP baseline (no libCZI) ==")
    plan = chunk_plan(streams, object_size(url))
    warning = saturation_warning(plan)
    if warning:
        print(warning)

    def fetch(i: int) -> int:
        req = urllib.request.Request(
            url,
            headers={"Range": f"bytes={i * RAW_CHUNK_BYTES}-{(i + 1) * RAW_CHUNK_BYTES - 1}"},
        )
        # Timeouts so a stalled connection fails the run instead of hanging it.
        with urllib.request.urlopen(req, timeout=120) as resp:
            return len(resp.read())

    best_rate = 0.0
    for n in streams:
        got = 0

        def once(n: int = n) -> float:
            nonlocal got
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n) as pool:
                got = sum(pool.map(fetch, range(plan[n])))
            return time.perf_counter() - start

        best, median = best_of(once, repeats)
        mbps, gbit = rates(got / 1e6, best)
        best_rate = max(best_rate, mbps)
        print(
            f"  streams={n:<4} {best:6.2f}s (median {median:5.2f})  {mbps:6.0f} MB/s  "
            f"{gbit:5.2f} Gbit/s  [{got / 1e6:,.0f} MB]"
        )
    return best_rate


def phase_open(adapter: ReaderAdapter, repeats: int) -> None:
    """Reader construction cost, cold pool versus parked pool.

    The gap between these two is exactly what the module-level pool removes.
    """
    print("\n== reader open cost ==")

    adapter.reset()
    start = time.perf_counter()
    adapter.make().close()
    print(f"  cold (metadata + directory parse) {time.perf_counter() - start:6.2f}s")

    def once() -> float:
        start = time.perf_counter()
        adapter.make().close()
        return time.perf_counter() - start

    best, median = best_of(once, repeats)
    print(f"  pooled reopen                     {best:6.2f}s (median {median:5.2f})")


def zcrop(reader: Any, adapter: ReaderAdapter, z_slices: int) -> tuple[Any, float]:
    """Return ``(crop, megabytes)`` for a Z-bounded read of one stack.

    A full stack on a real file is ~1.2 GB, and the sweeps read dozens of them —
    at remote throughput that is half an hour of wall clock for a diagnostic.
    Bounding Z keeps every request full-frame (chunk size is part of what is
    being measured) while cutting the bytes moved. ``z_slices=0`` means the
    whole stack.
    """
    height, width = adapter.shape(reader)
    num_z = reader.num_z
    if z_slices and z_slices < num_z:
        num_z = z_slices
        crop = (0, num_z, 0, height, 0, width)
    else:
        crop = None
    return crop, stack_megabytes(num_z, height, width, reader.dtype.itemsize)


def phase_threads(adapter: ReaderAdapter, widths: Sequence[int], repeats: int, z_slices: int = 0) -> float:
    """One Z-stack at increasing inner thread counts, with the pool already primed.

    Each measurement reads a *different* timepoint so the subblock cache cannot
    serve it. Returns the best MB/s seen.
    """
    print("\n== single z-stack, varying threads (pool primed, distinct timepoints) ==")
    reader = adapter.make()
    crop, mb = zcrop(reader, adapter, z_slices)
    bounded = " (Z-bounded)" if crop else ""
    print(f"  {mb:,.0f} MB per z-stack{bounded}, {reader.num_timepoints} timepoints available")

    warning = timepoint_warning(reader.num_timepoints, len(widths) * repeats + 1)
    if warning:
        print(warning)

    reader.read_zstack(t=0, c=0, s=0, max_workers=max(widths), crop=crop)  # prime every reader once
    reader.close()

    timepoint = 1
    best_rate = 0.0
    for width in widths:

        def once(width: int = width) -> float:
            nonlocal timepoint
            reader = adapter.make()
            start = time.perf_counter()
            reader.read_zstack(t=timepoint % max(1, reader.num_timepoints), c=0, s=0, max_workers=width, crop=crop)
            elapsed = time.perf_counter() - start
            reader.close()
            timepoint += 1
            return elapsed

        with CpuSampler() as cpu:
            best, median = best_of(once, repeats)
        mbps, gbit = rates(mb, best)
        best_rate = max(best_rate, mbps)
        print(
            f"  threads={width:<4} {best:6.2f}s (median {median:5.2f})  "
            f"{mbps:6.0f} MB/s  {gbit:5.2f} Gbit/s{_cpu_note(cpu.cores)}"
        )
    return best_rate


def phase_steady(adapter: ReaderAdapter, shapes: Sequence[tuple[int, int]], repeats: int, z_slices: int = 0) -> float:
    """Extraction shape: N timepoints concurrently, each with M Z-threads.

    Mirrors ``raw_extraction``, which runs ``extraction_read_workers``
    timepoints at once, each opening its own CZIReader with
    ``nd2_reader_threads`` Z-threads. The pool is primed once and then left
    alone, so this reports steady state rather than open cost. Returns the best
    aggregate MB/s.
    """
    print("\n== extraction shape: outer timepoints x inner threads (steady state) ==")
    probe = adapter.make()
    crop, mb = zcrop(probe, adapter, z_slices)
    n_timepoints = max(1, probe.num_timepoints)
    probe.close()

    planned = sum(outer for outer, _inner in shapes) * repeats + len(shapes)
    warning = timepoint_warning(n_timepoints, planned)
    if warning:
        print(warning)

    counter = {"t": 0}
    counter_lock = threading.Lock()

    def one_stack(inner: int) -> None:
        with counter_lock:
            timepoint = counter["t"] % n_timepoints
            counter["t"] += 1
        reader = adapter.make()
        try:
            reader.read_zstack(t=timepoint, c=0, s=0, max_workers=inner, crop=crop)
        finally:
            reader.close()

    best_rate = 0.0
    for outer, inner in shapes:
        one_stack(inner)  # prime the pool for this width before timing

        def once(outer: int = outer, inner: int = inner) -> float:
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=outer) as pool:
                list(pool.map(lambda _i: one_stack(inner), range(outer)))
            return time.perf_counter() - start

        with CpuSampler() as cpu:
            best, median = best_of(once, repeats)
        mbps, gbit = rates(mb * outer, best)
        best_rate = max(best_rate, mbps)
        print(
            f"  outer={outer:<3} inner={inner:<3} {best:7.2f}s (median {median:6.2f})  "
            f"{mbps:6.0f} MB/s  {gbit:5.2f} Gbit/s{_cpu_note(cpu.cores)}"
        )
    return best_rate


def verdict(reader_mbps: float, raw_mbps: float, label: str = "reader") -> str:
    """One line saying which of the three ceilings the reader is sitting on.

    Stays reader-agnostic: this harness serves both CZI (libCZI subblocks) and
    ND2 (byte-range chunk reads), so it must not name a mechanism it did not
    measure. It names the *symptom* — a gap that is neither link nor CPU — and
    leaves the cause to whoever reads the per-thread table above.
    """
    if raw_mbps <= 0 or reader_mbps <= 0:
        return "No baseline to compare against; run the 'baseline' phase on an http(s) URL."
    ratio = raw_mbps / reader_mbps
    if ratio < 1.5:
        return f"{label} is within {ratio:.1f}x of raw HTTP ({raw_mbps:.0f} MB/s) — the link is the limit."
    return (
        f"{label} reaches {reader_mbps:.0f} MB/s against {raw_mbps:.0f} MB/s raw ({ratio:.1f}x gap). "
        "Neither the link nor CPU is the limit, so the ceiling is in the reader's own request "
        "pattern — compare the threads table: if it flattens at some width, that width is the "
        "real concurrency the reader achieves, whatever thread count it is handed."
    )


def phase_fetch(adapter: ReaderAdapter, streams: Sequence[int], repeats: int) -> None:
    """Same byte pattern as the raw baseline, through the reader's own transport.

    This is the phase that localises a reader ceiling. ``phase_baseline`` uses a
    bare ``urlopen`` per range; this reuses the reader's HTTP path (pooled
    session, retry policy, per-host connection limits) for the identical ranges
    at the identical widths. Reading the two tables side by side:

      scales like baseline -> the transport is fine; the ceiling is above it,
        in decode/assembly/the GIL, and more connections will not help.
      flattens where the reader flattens -> the transport IS the ceiling, and
        the fix is in the session/adapter configuration, not the thread count.
    """
    if not adapter.raw_fetches:
        print(f"\n== reader-transport fetch skipped ({adapter.label} fetches inside its native library) ==")
        return
    # Identical chunk plan to the baseline, so the two tables are comparable
    # row for row — that comparison is the entire point of this phase.
    plan = chunk_plan(streams, object_size(adapter.path))
    warning = saturation_warning(plan)

    for name, fetch in adapter.raw_fetches.items():
        print(f"\n== same ranges through the reader's HTTP path: {name} ==")
        if warning:
            print(warning)
        _fetch_table(fetch, streams, repeats, plan)


def _fetch_table(
    fetch: Callable[[int, int], bytes],
    streams: Sequence[int],
    repeats: int,
    plan: dict[int, int],
) -> None:
    """One transport's throughput-vs-width table, tolerant of a failing transport."""
    for width in streams:
        n_chunks = plan[width]
        total_mb = n_chunks * RAW_CHUNK_BYTES / 1e6

        def once(width: int = width, n_chunks: int = n_chunks) -> float:
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=width) as pool:
                list(pool.map(lambda i: fetch(i * RAW_CHUNK_BYTES, RAW_CHUNK_BYTES), range(n_chunks)))
            return time.perf_counter() - start

        try:
            with CpuSampler() as cpu:
                best, median = best_of(once, repeats)
        except Exception as exc:  # noqa: BLE001 - a failing transport must not kill the A/B
            print(f"  streams={width:<4} failed: {type(exc).__name__}: {exc}")
            continue
        mbps, gbit = rates(total_mb, best)
        print(
            f"  streams={width:<4} {best:7.2f}s (median {median:6.2f})  "
            f"{mbps:6.0f} MB/s  {gbit:5.2f} Gbit/s{_cpu_note(cpu.cores)}  [{total_mb:,.0f} MB]"
        )


def phase_config(
    adapter: ReaderAdapter, io_workers: Sequence[int], repeats: int, raw_mbps: float, z_slices: int = 0
) -> None:
    """Measure the shape the production pipeline will actually run.

    Every other phase sweeps shapes to find an optimum. This one asks the
    opposite question: given ``io_workers``, what does ``raw_extraction``
    choose, and is that the optimum the sweep found? With the remote caps in
    place the answer should be the same shape for every io_workers — that is
    the thing to confirm, since io_workers was only ever tuned against local
    storage.
    """
    if adapter.configured_shape is None:
        print("\n== configured pipeline shape skipped (adapter supplied no mapping) ==")
        return
    print("\n== pipeline shape as configured (what raw_extraction will run) ==")
    probe = adapter.make()
    crop, mb = zcrop(probe, adapter, z_slices)
    n_timepoints = max(1, probe.num_timepoints)
    probe.close()

    counter = {"t": 0}
    counter_lock = threading.Lock()

    def one_stack(inner: int) -> None:
        with counter_lock:
            timepoint = counter["t"] % n_timepoints
            counter["t"] += 1
        reader = adapter.make()
        try:
            reader.read_zstack(t=timepoint, c=0, s=0, max_workers=inner, crop=crop)
        finally:
            reader.close()

    for workers in io_workers:
        outer, inner = adapter.configured_shape(workers)
        one_stack(inner)  # prime

        def once(outer: int = outer, inner: int = inner) -> float:
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=outer) as pool:
                list(pool.map(lambda _i: one_stack(inner), range(outer)))
            return time.perf_counter() - start

        with CpuSampler() as cpu:
            best, median = best_of(once, repeats)
        mbps, gbit = rates(mb * outer, best)
        share = f"  {100 * mbps / raw_mbps:4.1f}% of raw" if raw_mbps > 0 else ""
        print(
            f"  io_workers={workers:<4} -> outer={outer:<3} inner={inner:<3} "
            f"{best:7.2f}s (median {median:6.2f})  {mbps:6.0f} MB/s  {gbit:5.2f} Gbit/s"
            f"{share}{_cpu_note(cpu.cores)}"
        )


def phase_scaling(
    adapter: ReaderAdapter,
    outers: Sequence[int],
    inner: int,
    repeats: int,
    z_slices: int = 0,
) -> None:
    """Does aggregate throughput grow with concurrent readers — and if not, where?

    The steady phase showed ND2 flat at ~260 MB/s local and ~55 MB/s remote
    across an 8x increase in outer workers, while CZI scaled almost linearly on
    the same sweep. Each outer worker builds its own reader, so that flatness is
    not per-reader state; something shared is serializing. This phase runs two
    columns at the SAME (outer x inner) concurrency so the two can be compared
    directly:

    ``transport`` — outer x inner threads doing nothing but byte-range fetches
    through the reader's own HTTP path, moving the same number of bytes a real
    read would.

    ``reader`` — outer concurrent readers each doing a real ``read_zstack`` with
    ``inner`` threads.

    Reading the result:

      transport scales, reader flat -> the serialization is ABOVE the transport,
        in decode/assembly/whatever the read path shares. More connections will
        not help; the shared thing has to be found and removed.
      both flat -> the transport itself does not scale with concurrent readers,
        so look at what the fetch path shares — the pooled session and its
        connection pool are the obvious candidates. Run the ``fetch`` phase's
        per-call-session variant to confirm or clear that.
      both scale -> whatever was flat is not reproducible here; re-check the
        shape and the object before drawing any conclusion.
    """
    print(f"\n== scaling with concurrent readers (inner={inner}) ==")
    probe = adapter.make()
    crop, mb = zcrop(probe, adapter, z_slices)
    n_timepoints = max(1, probe.num_timepoints)
    probe.close()

    fetch = next(iter(adapter.raw_fetches.values())) if adapter.raw_fetches else None
    if fetch is None:
        print("  note: no transport hook for this reader; showing the reader column only")
    chunks_per_stack = max(1, int(mb * 1e6) // RAW_CHUNK_BYTES)

    counter = {"t": 0}
    counter_lock = threading.Lock()

    def one_stack() -> None:
        with counter_lock:
            timepoint = counter["t"] % n_timepoints
            counter["t"] += 1
        reader = adapter.make()
        try:
            reader.read_zstack(t=timepoint, c=0, s=0, max_workers=inner, crop=crop)
        finally:
            reader.close()

    def transport_batch(outer: int) -> float:
        """outer x inner threads fetching outer stacks' worth of bytes."""
        total = outer * chunks_per_stack
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=outer * inner) as pool:
            list(pool.map(lambda i: fetch((i % chunks_per_stack) * RAW_CHUNK_BYTES, RAW_CHUNK_BYTES), range(total)))
        return time.perf_counter() - start

    one_stack()  # prime the pool before timing anything
    for outer in outers:
        row = f"  outer={outer:<3}"

        if fetch is not None:
            try:
                best, _median = best_of(lambda outer=outer: transport_batch(outer), repeats)
                mbps, _gbit = rates(chunks_per_stack * RAW_CHUNK_BYTES / 1e6 * outer, best)
                row += f"  transport {mbps:6.0f} MB/s"
            except Exception as exc:  # noqa: BLE001 - a failing transport must not kill the row
                row += f"  transport failed ({type(exc).__name__})"

        def read_batch(outer: int = outer) -> float:
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=outer) as pool:
                list(pool.map(lambda _i: one_stack(), range(outer)))
            return time.perf_counter() - start

        # NOT `counter` — that name is the timepoint rotation dict above, and
        # shadowing it makes one_stack() subscript a context manager.
        fetch_stats = adapter.fetch_counter() if adapter.fetch_counter is not None else None
        wire = ""
        if fetch_stats is None:
            with CpuSampler() as cpu:
                best, median = best_of(read_batch, repeats)
        else:
            with fetch_stats as stats, CpuSampler() as cpu:
                best, median = best_of(read_batch, repeats)
            # The counter spans every repeat; the time is best-of-N. Divide so
            # the wire volume describes one run and is comparable to `returned`.
            runs = max(1, repeats)
            wire_mb = stats.get("bytes", 0) / 1e6 / runs
            requests = stats.get("calls", 0) / runs
            returned = mb * outer
            amp = wire_mb / returned if returned else 0.0
            wire = f"  wire {wire_mb:6.0f} MB ({amp:.1f}x returned, {requests:.0f} reqs)"
        mbps, gbit = rates(mb * outer, best)
        print(
            f"{row}  reader {mbps:6.0f} MB/s  {gbit:5.2f} Gbit/s{wire}"
            f"  ({best:6.2f}s, median {median:6.2f}){_cpu_note(cpu.cores)}"
        )


PHASES = ("baseline", "fetch", "open", "threads", "steady", "config", "scaling")


def validate_args(args: argparse.Namespace) -> None:
    """Reject malformed --phases/--shapes with SystemExit(2), matching argparse.

    Both mains call this before importing a reader backend: a typo'd flag should
    not need a working CZI or ND2 stack to be reported, and a malformed --shapes
    pair would otherwise surface as an unpack error inside the steady phase,
    after the earlier phases had already printed their tables.
    """
    unknown = sorted({p.strip() for p in args.phases.split(",") if p.strip()} - set(PHASES))
    if unknown:
        print(f"error: unknown phase(s) {unknown}; choose from {list(PHASES)}", file=sys.stderr)
        raise SystemExit(2)
    for pair in args.shapes.split(","):
        parts = pair.split("x")
        if len(parts) != 2:
            print(f"error: --shapes expects 'outer x inner' pairs, got {pair!r}", file=sys.stderr)
            raise SystemExit(2)
        try:
            outer, inner = int(parts[0]), int(parts[1])
        except ValueError:
            # '4x' splits into two parts, so the arity check above passes it.
            print(f"error: --shapes expects integer dimensions, got {pair!r}", file=sys.stderr)
            raise SystemExit(2) from None
        if outer <= 0 or inner <= 0:
            # Zero would build an empty executor and silently measure nothing.
            print(f"error: --shapes dimensions must be positive, got {pair!r}", file=sys.stderr)
            raise SystemExit(2)
    for token in args.outers.split(","):
        try:
            outer = int(token)
        except ValueError:
            # Same exposure as --shapes: unvalidated, this raises deep inside the scaling
            # phase after the earlier tables have printed, as a bare traceback.
            print(f"error: --outers expects integers, got {token!r}", file=sys.stderr)
            raise SystemExit(2) from None
        if outer <= 0:
            # ThreadPoolExecutor(max_workers=0) raises mid-phase rather than up front.
            print(f"error: --outers values must be positive, got {token!r}", file=sys.stderr)
            raise SystemExit(2)


def build_parser(description: str) -> argparse.ArgumentParser:
    """Shared CLI, so the ND2 harness offers exactly the same knobs."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="CZI URL (http/https) or local path")
    parser.add_argument("--phases", default=",".join(PHASES), help=f"comma-separated subset of {PHASES}")
    parser.add_argument("--cache-mb", type=int, default=8, help="subblock cache per reader (default: 8, extraction's)")
    parser.add_argument("--repeats", type=int, default=3, help="runs per row; best is reported (default: 3)")
    parser.add_argument(
        "--z-slices",
        type=int,
        default=48,
        help="Z-slices per stack read, keeping frames full-size (default: 48; 0 = whole stack). "
        "A full stack is ~1.2 GB and the sweeps read dozens, so an unbounded run is mostly "
        "waiting. Keep this at or above the largest --threads value so wide rows stay saturated",
    )
    parser.add_argument("--threads", default="1,4,8,16,32", help="inner thread counts for the 'threads' phase")
    parser.add_argument(
        "--shapes",
        default="1x8,4x8",
        help="outer x inner pairs for the 'steady' phase. The remote optima are now pinned in "
        "raw_extraction, so the default only brackets them; pass 1x8,4x8,8x8,12x8 to re-sweep "
        "(that is ~4x the bytes and can run half an hour on a slow link)",
    )
    parser.add_argument(
        "--streams",
        default="1,8,16,32,64,96,128",
        help="stream counts for the 'baseline' and 'fetch' phases. Work scales with the width "
        "(RAW_CHUNKS_PER_STREAM chunks each), so wide rows are genuinely saturated rather than "
        "silently reusing a fixed 32-task span",
    )
    parser.add_argument(
        "--outers",
        default="1,2,4,8",
        help="concurrent-reader counts for the 'scaling' phase, which asks whether "
        "aggregate throughput grows with readers and, if not, whether the reader's own "
        "transport grows at the same concurrency",
    )
    parser.add_argument(
        "--io-workers",
        default="4,8,12,32",
        help="io_workers values for the 'config' phase; with the remote caps in place every one "
        "of these should resolve to the same shape (default: 4,8,12,32)",
    )
    return parser


def pipeline_shape(io_workers: int, path: str, *, is_nd2: bool) -> tuple[int, int]:
    """The ``(outer, inner)`` ``raw_extraction`` would run for this io_workers.

    Calls the production helpers rather than restating their arithmetic, so the
    'config' phase cannot drift away from what the pipeline actually does —
    which is the whole point of measuring the configured shape.
    """
    from bfs2.preprocessing.raw_extraction import cap_remote_read_workers, derive_reader_threads

    remote = is_remote(path)
    outer = io_workers
    if remote:
        outer = cap_remote_read_workers(io_workers, use_czi_reader=not is_nd2, use_nd2_reader=is_nd2)
    return outer, derive_reader_threads(outer, is_remote=remote)


def run(adapter: ReaderAdapter, args: argparse.Namespace) -> int:
    """Drive the selected phases against *adapter* and print the verdict."""
    validate_args(args)
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]

    widths = [int(x) for x in args.threads.split(",")]
    shapes = [tuple(int(n) for n in pair.split("x")) for pair in args.shapes.split(",")]
    streams = [int(x) for x in args.streams.split(",")]
    io_workers = [int(x) for x in args.io_workers.split(",")]
    outers = [int(x) for x in args.outers.split(",")]

    print(f"target: {adapter.label} {adapter.path}")
    print(f"repeats={args.repeats}  remote={is_remote(adapter.path)}")

    raw_mbps = 0.0
    reader_mbps = 0.0
    if "baseline" in phases:
        if is_remote(adapter.path):
            raw_mbps = phase_baseline(adapter.path, streams, args.repeats)
        else:
            print("\n== raw HTTP baseline skipped (local path) ==")
    if "fetch" in phases:
        if is_remote(adapter.path):
            phase_fetch(adapter, streams, args.repeats)
        else:
            print("\n== reader-transport fetch skipped (local path) ==")
    if "open" in phases:
        phase_open(adapter, args.repeats)
    if "threads" in phases:
        reader_mbps = max(reader_mbps, phase_threads(adapter, widths, args.repeats, args.z_slices))
    if "steady" in phases:
        reader_mbps = max(reader_mbps, phase_steady(adapter, shapes, args.repeats, args.z_slices))
    if "config" in phases:
        phase_config(adapter, io_workers, args.repeats, raw_mbps, args.z_slices)
    if "scaling" in phases:
        phase_scaling(adapter, outers, 8, args.repeats, args.z_slices)

    print(f"\n{verdict(reader_mbps, raw_mbps, f'{adapter.label} reader')}")
    return 0
