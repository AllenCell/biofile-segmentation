#!/usr/bin/env python3
"""Benchmark :class:`bfs2.io.remote_file_utils.RemoteND2Reader` over ``http(s)``.

The ND2 counterpart to ``bench_czi_reader.py``. Both are thin wrappers over
``bench_reader_harness.py``, which holds the phases, so the two formats are
measured by identical code and their numbers are directly comparable. All
the traps documented there apply here too — no clearing caches between rows,
distinct timepoints per measurement, best-of-N with the median alongside, and a
raw parallel-HTTP baseline so "the reader is slow" can be told apart from "the
link is slow".

Why it exists: ``_REMOTE_TOTAL_READ_THREADS`` in ``bfs2.preprocessing`` lowered
the remote concurrency target from 96 to 32 total read threads, and that number
came from CZI measurements alone. ND2 goes through a different reader with its
own chunk-map and per-thread file handles, so it needed its own confirmation
rather than inheriting a CZI conclusion.

What it found, and what is still open. An earlier run of this script concluded
that ND2 inner threads stop scaling at 8 and that outer workers add nothing.
Both were artefacts of a harness bug — a fixed 512 MB span meant every stream
width past 32 silently measured 32-way concurrency. With that fixed, ND2 wants
MORE concurrency: outer=4 beats outer=1 (54 vs 45 MB/s) and inner=32 beats
inner=8 (53 vs 39). The ND2 carve-out built on the old numbers was reverted, and
the pipeline caps remote ND2 at the same 4 x 8 shape as remote CZI.

Three multipliers were found and removed, each by measurement rather than
inspection. ``scaling`` runs the transport and a real ``read_zstack`` at
identical concurrency and, for ND2, reports the true wire volume beside the
decoded throughput:

                        transport   reader   wire
    at the start          316         41     8.0x
    after transport fix   619         55     8.0x
    after tail fix        622         73     4.0x
    (outer=4)             911        175     4.0x

1. *Transport, 2.3x.* ``_fetch_byte_range`` returned ``resp.content``, which
   materialises the body in 10 KB chunks and joins them — thousands of chunked
   reads per range, on every thread. ``stream=True`` + one ``raw.read()`` took
   it from ~390 to 788-916 MB/s, matching the raw-``urlopen`` baseline it had
   been sitting at half of. A fresh session per call was *slower*, which cleared
   connection pooling; fsspec matched requests, which cleared the suspected
   fsspec regression.

2. *Double fetch, 2x.* This file's chunkmap under-reports every chunk, and the
   top-up re-fetched the WHOLE range instead of the shortfall — 2 full requests
   per Z-slice, 8.0x the returned bytes. Fetching only the missing tail keeps
   the request count but makes the second one a few KB.

3. *Preview, 2x.* ``_get_nd2_preview_batch`` probed ``get_cached_zstack_for_crop``
   per channel, which is ``@st.cache_data`` and so LOADS on a miss rather than
   checking. Two channels meant two full reads. All channels now go through one
   batched read.

What is left is not inefficiency. At 4 x 8 the reader returns 191 MB/s decoded
and moves ~764 MB/s on the wire against a ~900 MB/s parallel-HTTP ceiling —
about 84% of achievable. The residual 4x is the interleaved format: one
compressed chunk carries all four components, and a single-channel read cannot
ask for less. Extraction of all channels uses the multichannel path, which
fetches each chunk once, so it does not pay that 4x.

Neither the reader nor raw HTTP saturates a 10 Gbit NIC here: the raw baseline
itself peaks near 900 MB/s (~7.2 Gbit/s), so the remaining headroom is in the
endpoint or the path, not in this code. Nothing adapts the shape to a faster
NIC — the remote shape is a fixed 4 x 8.

For contrast CZI has no Python-level transport to measure, and its scaling is
not yet reproducible — one run scaled 90 -> 466 MB/s to outer=8, a later one
collapsed past outer=2 with a 3-10x best/median spread, which says the link was
unstable rather than that either curve is real.

Usage::

    python scripts/bench_nd2_reader.py <url-or-path>
    python scripts/bench_nd2_reader.py <url> --phases baseline,fetch
    python scripts/bench_nd2_reader.py <url> --phases config
    python scripts/bench_nd2_reader.py <url> --shapes 2x8,4x8,8x8,12x8

Two phases answer the two live questions:

``fetch`` re-runs the raw baseline's byte pattern through the reader's *own*
HTTP path (``_fetch_byte_range``: pooled session, retry policy, per-host
connection limits) at the same widths. Compare it against ``baseline``
directly above it — if ``fetch`` scales and the reader does not, the ceiling
is above the transport (decode, assembly, the GIL) and more connections will
not help; if ``fetch`` flattens too, the transport *is* the ceiling and the fix
is in the session/adapter configuration.

``config`` measures the shape ``raw_extraction`` will actually run for a range
of ``io_workers``, by calling the production helpers rather than restating
them. With the remote caps in place every row should resolve to the same
``outer x inner`` — that is the thing to confirm, since ``io_workers`` was only
ever tuned against local storage.
"""

from __future__ import annotations

import contextlib
import importlib.util
import sys
import threading
from pathlib import Path


def _load_harness():
    """Import the shared harness by path — ``scripts/`` is not a package.

    The harness holds the phases; this file only supplies the ND2 adapter. One
    implementation, so the CZI and ND2 numbers stay comparable instead of
    drifting apart in two copies.
    """
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("bench_reader_harness", here / "bench_reader_harness.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench_reader_harness"] = module
    spec.loader.exec_module(module)
    return module


bench = _load_harness()


def main(argv: list[str] | None = None) -> int:
    parser = bench.build_parser(__doc__)
    parser.set_defaults(cache_mb=0)  # RemoteND2Reader has no subblock cache to size
    args = parser.parse_args(argv)
    bench.validate_args(args)

    if bench.ensure_bfs2_importable():
        print("note: importing bfs2 from the source checkout (not an installed copy)")

    from bfs2.io.remote_file_utils import (
        RemoteND2Reader,
        _fetch_byte_range,
        _get_http_session,
        clear_nd2_metadata_cache,
    )

    def fsspec_fetch(offset: int, size: int) -> bytes:
        """The pre-``requests`` transport, kept for A/B against the pooled session.

        Added to test a suspected fsspec-to-``requests`` regression. Measured:
        there is none. Both peak around 400-550 MB/s and both fall off past 32
        streams, so the ND2 ceiling is not in the transport. Kept because that
        is worth being able to re-confirm on another link rather than re-arguing.
        """
        import fsspec

        fs, path = fsspec.core.url_to_fs(args.path)
        return fs.cat_file(path, start=offset, end=offset + size)

    def unpooled_fetch(offset: int, size: int) -> bytes:
        """A byte range through a brand-new Session, bypassing the shared pool.

        ``_fetch_byte_range`` reuses one module-level ``requests.Session`` per
        host for every reader in the process. If aggregate throughput is flat as
        concurrent readers grow, that shared session and its connection pool are
        the first thing to rule in or out — this column does the same work with
        nothing shared between calls. Deliberately wasteful (a TCP+TLS handshake
        per fetch), so it is a diagnostic, never a candidate implementation.
        """
        import requests

        with requests.Session() as session:
            resp = session.get(args.path, headers={"Range": f"bytes={offset}-{offset + size - 1}"}, timeout=60)
            resp.raise_for_status()
            return resp.content

    def streamed_fetch(offset: int, size: int) -> bytes:
        """The pooled session, but reading the body in one pass.

        ``_fetch_byte_range`` returns ``resp.content``, which iterates the body
        in 10 KB chunks and joins them — ~1600 chunked reads plus a concatenation
        for a 16 MB range, all holding the GIL, on every thread. ``urlopen`` does
        a single read and measures ~2x faster on identical ranges (795-862 MB/s
        raw vs ~390 through the session). This column tests whether that
        difference is the body-materialisation path: same session, same pool,
        same ranges, one read instead of many.
        """
        session = _get_http_session(args.path)
        with session.get(
            args.path, headers={"Range": f"bytes={offset}-{offset + size - 1}"}, timeout=60, stream=True
        ) as resp:
            resp.raise_for_status()
            return resp.raw.read(decode_content=True)

    @contextlib.contextmanager
    def fetch_counter():
        """Count every byte-range request the reader makes inside the block.

        A decoded-MB/s figure cannot separate "the reader is slow" from "the
        reader fetches four times what it returns". This wraps the module-level
        ``_fetch_byte_range`` that every remote ND2 read goes through, so the
        scaling phase can print the real wire volume, the amplification factor,
        and the request count next to the throughput.
        """
        from bfs2.io import remote_file_utils as rfu

        stats = {"calls": 0, "bytes": 0}
        lock = threading.Lock()
        original = rfu._fetch_byte_range

        def counted(url: str, offset: int, size: int) -> bytes:
            data = original(url, offset, size)
            with lock:
                stats["calls"] += 1
                stats["bytes"] += len(data)
            return data

        rfu._fetch_byte_range = counted
        try:
            yield stats
        finally:
            rfu._fetch_byte_range = original

    adapter = bench.ReaderAdapter(
        label="ND2",
        path=args.path,
        make=lambda: RemoteND2Reader(args.path),
        # RemoteND2Reader exposes the frame size directly; there is no per-scene
        # bounding box the way a tiled CZI mosaic has.
        shape=lambda reader: (reader.height, reader.width),
        reset=lambda: clear_nd2_metadata_cache(args.path),
        # Unlike CZI, every ND2 byte arrives through a Python-level function, so
        # the reader's own transport can be measured directly against the raw
        # baseline. Two transports are measured: the one in use today, and the
        # fsspec path it replaced for http(s). Whichever tracks the baseline is
        # the one the reader should be using.
        raw_fetches={
            "requests.Session (current)": lambda offset, size: _fetch_byte_range(args.path, offset, size),
            "fsspec": fsspec_fetch,
            "requests, fresh session per call": unpooled_fetch,
            "requests, stream=True single read": streamed_fetch,
        },
        configured_shape=lambda workers: bench.pipeline_shape(workers, args.path, is_nd2=True),
        fetch_counter=fetch_counter,
    )
    return bench.run(adapter, args)


if __name__ == "__main__":  # pragma: no cover - CLI entry
    sys.exit(main())
