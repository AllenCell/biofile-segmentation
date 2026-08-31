#!/usr/bin/env python3
"""Benchmark :class:`bfs2.io.czi_reader.CZIReader`, especially over ``http(s)``.

A thin wrapper around ``bench_reader_harness.py``, which holds the phases. Its
sibling ``bench_nd2_reader.py`` is the same wrapper over the same harness, so
the two formats are measured identically and their numbers can be compared
directly. Read the harness docstring for the measurement traps it encodes.

Usage::

    python scripts/bench_czi_reader.py <url-or-path>
    python scripts/bench_czi_reader.py <url> --phases baseline,steady
    python scripts/bench_czi_reader.py <url> --repeats 5 --cache-mb 8

Extraction defaults to ``cache_size_mb=8``
(``bfs2.preprocessing.raw_extraction._CZI_EXTRACTION_CACHE_MB``) because it is
single-pass and its cache never hits; the pool is bounded by cache memory, so a
smaller cache parks more readers. Interactive re-reads keep the 64 MB default.

Why there is no ``fetch`` phase here. That phase re-runs the raw-HTTP baseline
through the reader's own transport, which requires the transport to be reachable
from Python. Every ND2 byte arrives through ``_fetch_byte_range``, so ND2 can be
measured — and swapped between ``requests`` and fsspec — directly. CZI cannot:
``CZIReader`` hands the URL to libCZI, which opens its own **curl** stream in
C++ and issues every range request internally. Nothing in Python sees those
requests, so there is no fsspec path to compare against and no session to
reconfigure. Changing CZI's transport would mean implementing a custom libCZI
input stream backed by Python, which is a far larger change than reconfiguring
an HTTP session. The phase prints a skip line here rather than pretending.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_harness():
    """Import the shared harness by path — ``scripts/`` is not a package."""
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("bench_reader_harness", here / "bench_reader_harness.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench_reader_harness"] = module
    spec.loader.exec_module(module)
    return module


bench = _load_harness()


def main(argv: list[str] | None = None) -> int:
    parser = bench.build_parser(__doc__)
    args = parser.parse_args(argv)
    bench.validate_args(args)

    if bench.ensure_bfs2_importable():
        print("note: importing bfs2 from the source checkout (not an installed copy)")

    from bfs2.io.czi_reader import CZIReader, clear_czi_metadata_cache

    adapter = bench.ReaderAdapter(
        label="CZI",
        path=args.path,
        make=lambda: CZIReader(args.path, cache_size_mb=args.cache_mb),
        shape=lambda reader: reader.scene_shape(0),
        reset=clear_czi_metadata_cache,  # also drops the parked reader pool
        # raw_fetches stays unset: libCZI owns the transport (see the module
        # docstring), so there is nothing for the 'fetch' phase to drive.
        configured_shape=lambda workers: bench.pipeline_shape(workers, args.path, is_nd2=False),
    )
    return bench.run(adapter, args)


if __name__ == "__main__":  # pragma: no cover - CLI entry
    sys.exit(main())
