"""scripts/fetch_sbiad2254.py: listing classification, plate selection and resumable downloads (local server)."""

from __future__ import annotations

import functools
import http.server
import importlib.util
import sys
import threading
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_sbiad2254.py"
_spec = importlib.util.spec_from_file_location("fetch_sbiad2254", _SCRIPT)
assert _spec is not None and _spec.loader is not None
fetch = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fetch  # dataclasses resolve their string annotations through sys.modules
_spec.loader.exec_module(fetch)

_IMG = "spher-colo52/PB000137_spher-colo52_HCT116_L1/Well-B02-z0-CONC.ome.tiff"


def _entry(path: str, size: int = 10) -> dict:
    return {"path": path, "size": size, "attributes": [], "type": "file"}


def test_classify_maps_every_archive_area_to_a_kind():
    assert fetch.classify(_IMG) == "images"
    assert fetch.classify("results/PB000137/featICF_cells.parquet") == "features"
    assert fetch.classify("results/PB000137/segmentation/cell_segmented_B02_0.npy") == "masks"
    assert fetch.classify("processed_profiles/exp1_main/grit_data_2D_HCT116.parquet") == "profiles"
    assert fetch.classify("image_acquisition/filter_settings.tsv") == "code"
    assert fetch.classify("detection_example_dataset/Well-B02-z0-SYTO.ome.tiff") == "detection_example"


def test_classify_unknown_path_raises_instead_of_being_silently_skipped():
    with pytest.raises(ValueError, match="outside the known"):
        fetch.classify("surprise/new_folder/file.bin")
    with pytest.raises(ValueError, match="Unrecognized"):
        fetch.classify("results/PB000137/notes.txt")


def test_parse_listing_skips_non_files_and_reads_plate_barcodes():
    files = fetch.parse_listing([_entry(_IMG), {"path": "x", "size": 1, "type": "directory"}])

    assert [(f.kind, f.plate, f.size) for f in files] == [("images", "PB000137", 10)]
    assert files[0].url.endswith("/Files/" + _IMG)


def test_select_filters_kinds_and_plates_but_keeps_shared_files():
    files = fetch.parse_listing(
        [
            _entry(_IMG),
            _entry("spher-colo52/PB000138_spher-colo52_HCT116_L1/Well-B02-z0-CONC.ome.tiff"),
            _entry("processed_profiles/exp1_main/grit_data_2D_HCT116.parquet"),
            _entry("detection_example_dataset/Well-B02-z0-SYTO.ome.tiff"),
        ]
    )

    chosen = fetch.select(files, set(fetch.DEFAULT_KINDS), {"PB000137"})

    assert sorted(f.path for f in chosen) == sorted([_IMG, "processed_profiles/exp1_main/grit_data_2D_HCT116.parquet"])
    with pytest.raises(SystemExit, match="PB999999"):
        fetch.select(files, set(fetch.KINDS), {"PB999999"})


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Honours ``Range: bytes=N-`` with a 206 and records every Range header it saw."""

    seen_ranges: list[str] = []

    def do_GET(self):
        header = self.headers.get("Range")
        if not header:
            return super().do_GET()
        self.seen_ranges.append(header)
        body = Path(self.translate_path(self.path)).read_bytes()
        start = int(header.removeprefix("bytes=").rstrip("-"))
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        self.wfile.write(body[start:])


def _serve(tmp_path, monkeypatch, handler_class):
    root = tmp_path / "www" / "Files"
    root.mkdir(parents=True)
    handler = functools.partial(handler_class, directory=str(tmp_path / "www"))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(fetch, "FILES_URL", f"http://127.0.0.1:{httpd.server_address[1]}/Files/")
    return root, httpd


@pytest.fixture
def server(tmp_path, monkeypatch):
    root, httpd = _serve(tmp_path, monkeypatch, http.server.SimpleHTTPRequestHandler)
    yield root
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def range_server(tmp_path, monkeypatch):
    _RangeHandler.seen_ranges = []
    root, httpd = _serve(tmp_path, monkeypatch, _RangeHandler)
    yield root
    httpd.shutdown()
    httpd.server_close()


def test_fetch_downloads_missing_files_skips_complete_ones_and_reports_size_mismatch(server, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "backoff", lambda _s, _stop: None)  # no backoff between the retries of the bad file
    (server / "profiles").mkdir()
    (server / "profiles" / "ok.csv").write_bytes(b"abcdef")
    (server / "profiles" / "short.csv").write_bytes(b"abc")
    dest = tmp_path / "mirror"
    good = fetch.ArchiveFile("profiles/ok.csv", 6, "profiles", None)
    wrong_size = fetch.ArchiveFile("profiles/short.csv", 99, "profiles", None)
    done = fetch.ArchiveFile("profiles/done.csv", 2, "profiles", None)
    (dest / "profiles").mkdir(parents=True)
    (dest / "profiles" / "done.csv").write_bytes(b"zz")  # already complete: never requested (absent on the server)

    failures = fetch.fetch([good, wrong_size, done], dest, workers=2)

    assert (dest / "profiles" / "ok.csv").read_bytes() == b"abcdef"
    assert not list(dest.rglob("*.part"))
    assert not (dest / "profiles" / "short.csv").exists()
    assert len(failures) == 1 and "profiles/short.csv" in failures[0]


def test_main_dedupe_report_with_download_runs_after_the_fetch_and_alone_does_not_fetch(tmp_path, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(fetch, "load_listings", lambda dest, refresh: [])
    monkeypatch.setattr(fetch, "fetch", lambda files, dest, workers: calls.append("fetch") or [])
    monkeypatch.setattr(fetch, "dedupe_report", lambda dest: calls.append("dedupe"))
    monkeypatch.setattr(fetch, "FREE_SPACE_MARGIN", 0)  # the host's free space is not what this test is about

    assert fetch.main(["--dest", str(tmp_path), "--download", "--dedupe-report"]) == 0
    assert calls == ["fetch", "dedupe"]

    calls.clear()
    assert fetch.main(["--dest", str(tmp_path), "--dedupe-report"]) == 0
    assert calls == ["dedupe"]


def test_download_one_appends_the_tail_when_the_server_answers_206(range_server, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "RESUME_MIN_BYTES", 4)
    payload = b"0123456789"
    (range_server / "results").mkdir()
    (range_server / "results" / "big.bin").write_bytes(payload)
    dest = tmp_path / "mirror"
    target = dest / "results" / "big.bin"
    target.parent.mkdir(parents=True)
    target.with_name("big.bin.part").write_bytes(payload[:6])

    n = fetch.download_one(
        fetch.make_session(1), fetch.ArchiveFile("results/big.bin", len(payload), "features", None), dest, attempts=1
    )

    assert n == len(payload)
    assert target.read_bytes() == payload
    assert _RangeHandler.seen_ranges == ["bytes=6-"]


def test_fetch_interrupt_cancels_queued_downloads_and_signals_running_ones(tmp_path, monkeypatch):
    started: list[str] = []
    saw_stop: list[bool] = []
    running = threading.Event()

    def fake_download(session, f, dest, stop=None):
        started.append(f.path)
        if len(started) == 1:
            assert running.wait(10)  # raise only once another download is in flight
            raise KeyboardInterrupt
        running.set()
        saw_stop.append(stop.wait(10))  # in flight when the main thread is interrupted
        return 1

    monkeypatch.setattr(fetch, "download_one", fake_download)
    files = [fetch.ArchiveFile(f"profiles/f{i}.csv", 1, "profiles", None) for i in range(8)]

    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        fetch.fetch(files, tmp_path, workers=2)

    assert time.monotonic() - t0 < 5  # the running downloads were woken, not waited out
    assert saw_stop and all(saw_stop)
    assert len(started) < len(files)  # whatever was still queued was cancelled


def test_download_one_stops_before_requesting_when_the_stop_event_is_set(server, tmp_path):
    (server / "profiles").mkdir()
    (server / "profiles" / "a.csv").write_bytes(b"abc")
    stop = threading.Event()
    stop.set()

    with pytest.raises(InterruptedError, match="cancelled"):
        fetch.download_one(
            fetch.make_session(1), fetch.ArchiveFile("profiles/a.csv", 3, "profiles", None), tmp_path / "m", stop=stop
        )

    assert not (tmp_path / "m" / "profiles" / "a.csv").exists()


def test_download_one_restarts_when_the_server_ignores_range(server, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "RESUME_MIN_BYTES", 4)
    payload = b"0123456789"
    (server / "results").mkdir()
    (server / "results" / "big.bin").write_bytes(payload)
    dest = tmp_path / "mirror"
    target = dest / "results" / "big.bin"
    target.parent.mkdir(parents=True)
    target.with_name("big.bin.part").write_bytes(payload[:6])
    session = fetch.make_session(1)

    # SimpleHTTPRequestHandler ignores Range and answers 200 with the whole body; the downloader must restart cleanly.
    n = fetch.download_one(
        session, fetch.ArchiveFile("results/big.bin", len(payload), "features", None), dest, attempts=1
    )

    assert n == len(payload)
    assert target.read_bytes() == payload
