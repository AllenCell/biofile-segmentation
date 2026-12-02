"""Mirror BioImage Archive study S-BIAD2254 (3-D Cell Painting in colorectal spheroids) to local disk.

Ringers et al., Nat Commun 2026, CC0. HCT-116 / HT-29 spheroids in 384-well plates, six plates, one
site per well, 16 z-planes x 5 channels of 1024x1024 uint16 OME-TIFF per well. The study keeps its
file lists as BioStudies JSON files next to the archive's HTTP root::

    https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/254/S-BIAD2254/Files/spher_colo52-FileList.json
    https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/254/S-BIAD2254/Files/spher_colo52-Annotations.json

Every listed file is written under ``<dest>/<archive path>``, so the local tree mirrors the archive::

    <dest>/spher-colo52/<barcode>_spher-colo52_<cell line>_<layout>/Well-<well>-z<z>-<CHANNEL>.ome.tiff
    <dest>/results/<barcode>/featICF_{cells,cytoplasm,nuclei}.parquet      CellProfiler feature tables
    <dest>/results/<barcode>/segmentation/{cell,nuclei}_segmented_<well>_<z>.npy   Cellpose masks
    <dest>/processed_profiles/ <dest>/feature_extraction/ <dest>/image_acquisition/

Selection is by ``--what`` (kinds below) and ``--plates``. ``detection_example`` (10 GB of
spheroid-detection test images from one well, z0-z26) is off by default. The archive holds no zipped
duplicates of the plate folders; ``feature_extraction/CP_20230822_100241`` and ``..._20230823_152219``
have identical size, so ``--dedupe-report`` hashes them after download and says whether they match.

Dry-run is the default: it prints per-kind and per-plate totals and the free space on the
destination drive, and writes nothing. ``--download`` fetches. Resumable: a file whose local size
equals the listed size is skipped; downloads go to ``.part`` (resumed with a Range request when the
server allows it) and are renamed only after the size check. The archive publishes no checksums, so
the size is the only per-file check here; ``--verify`` re-checks the tree against the listing and
``--verify-tiffs`` also opens every TIFF's header. A manifest per kind is written to
``<dest>/manifests/``, the log to ``<dest>/logs/``.

Examples::

    python scripts/fetch_sbiad2254.py                                 # dry run, all plates
    python scripts/fetch_sbiad2254.py --download --plates PB000137    # one plate
    python scripts/fetch_sbiad2254.py --download --workers 64         # everything, resumes
    python scripts/fetch_sbiad2254.py --verify
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import requests

ACCESSION = "S-BIAD2254"
HTTP_ROOT = "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/254/S-BIAD2254"
FILES_URL = f"{HTTP_ROOT}/Files/"
LISTING_NAMES = ("spher_colo52-FileList.json", "spher_colo52-Annotations.json")
KINDS = ("images", "features", "masks", "profiles", "code", "detection_example")
DEFAULT_KINDS = ("images", "features", "masks", "profiles", "code")
FREE_SPACE_MARGIN = 50 << 30
RESUME_MIN_BYTES = 64 << 20

_PLATE_RE = re.compile(r"(?:^|/)(PB\d+)(?:[_/])")

log = logging.getLogger("fetch_sbiad2254")


@dataclass(frozen=True)
class ArchiveFile:
    path: str
    size: int
    kind: str
    plate: str | None

    @property
    def url(self) -> str:
        return FILES_URL + urllib.parse.quote(self.path)


def classify(path: str) -> str:
    """Which :data:`KINDS` entry an archive path belongs to."""
    top = path.split("/", 1)[0]
    if top == "spher-colo52":
        return "images"
    if top == "detection_example_dataset":
        return "detection_example"
    if top == "processed_profiles":
        return "profiles"
    if top == "results":
        if path.endswith(".parquet"):
            return "features"
        if "/segmentation/" in path:
            return "masks"
        raise ValueError(f"Unrecognized file under results/: {path!r}")
    if top in ("feature_extraction", "image_acquisition"):
        return "code"
    raise ValueError(f"Archive path {path!r} is outside the known S-BIAD2254 layout; extend classify().")


def plate_of(path: str) -> str | None:
    m = _PLATE_RE.search(path)
    return m.group(1) if m else None


def parse_listing(entries: list[dict]) -> list[ArchiveFile]:
    out = []
    for e in entries:
        if e.get("type") != "file":
            continue
        out.append(ArchiveFile(e["path"], int(e["size"]), classify(e["path"]), plate_of(e["path"])))
    return out


def load_listings(dest: Path, refresh: bool) -> list[ArchiveFile]:
    """The study's file lists (cached under ``<dest>/listings``), de-duplicated by path."""
    ldir = dest / "listings"
    entries: list[dict] = []
    for name in LISTING_NAMES:
        path = ldir / name
        if refresh or not path.exists():
            ldir.mkdir(parents=True, exist_ok=True)
            log.info("Fetching %s", FILES_URL + name)
            with requests.get(FILES_URL + name, stream=True, timeout=(30, 300)) as r:
                r.raise_for_status()
                tmp = path.with_name(path.name + ".part")
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                os.replace(tmp, path)
        with path.open(encoding="utf-8") as f:
            entries += json.load(f)
    files = {f.path: f for f in parse_listing(entries)}
    return sorted(files.values(), key=lambda f: f.path)


def select(files: list[ArchiveFile], kinds: set[str], plates: set[str] | None) -> list[ArchiveFile]:
    sel = [f for f in files if f.kind in kinds]
    if plates:
        have = {f.plate for f in files if f.plate}
        if missing := plates - have:
            raise SystemExit(f"Plates {sorted(missing)} are not in the archive; it has {sorted(have)}.")
        # Plate-less kinds (profiles, code) are small and shared by every plate, so they stay.
        sel = [f for f in sel if f.plate is None or f.plate in plates]
    return sel


def local_path(dest: Path, path: str) -> Path:
    return dest.joinpath(*path.split("/"))


def is_complete(path: Path, size: int) -> bool:
    try:
        return path.stat().st_size == size
    except FileNotFoundError:
        return False


def summarize(files: list[ArchiveFile], dest: Path) -> tuple[int, int]:
    """Log per-kind and per-plate totals; returns (total bytes, bytes still to fetch)."""
    by_kind: dict[str, list[int]] = {}
    by_plate: dict[str, list[int]] = {}
    total = need = 0
    for f in files:
        remaining = 0 if is_complete(local_path(dest, f.path), f.size) else f.size
        total += f.size
        need += remaining
        for table, key in ((by_kind, f.kind), (by_plate, f.plate or "(shared)")):
            row = table.setdefault(key, [0, 0, 0])
            row[0] += 1
            row[1] += f.size
            row[2] += remaining
    for k in sorted(by_kind):
        n, b, r = by_kind[k]
        log.info("kind %-18s %7d files %9.2f GB (%.2f GB still to fetch)", k, n, b / 1e9, r / 1e9)
    for k in sorted(by_plate):
        n, b, r = by_plate[k]
        log.info("plate %-10s %7d files %9.2f GB (%.2f GB still to fetch)", k, n, b / 1e9, r / 1e9)
    log.info("TOTAL %d files, %.2f GB; %.2f GB still to fetch", len(files), total / 1e9, need / 1e9)
    return total, need


def make_session(workers: int) -> requests.Session:
    s = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=workers + 4, pool_maxsize=workers + 4)
    s.mount("https://", adapter)
    s.headers["User-Agent"] = "bfs2-fetch_sbiad2254"
    return s


def backoff(seconds: float, stop: threading.Event | None) -> None:
    """Wait between retries; an interrupt (``stop``) ends the wait at once."""
    if stop is None:
        time.sleep(seconds)
    else:
        stop.wait(seconds)


def download_one(
    session: requests.Session, f: ArchiveFile, dest: Path, attempts: int = 8, stop: threading.Event | None = None
) -> int:
    path = local_path(dest, f.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        if stop is not None and stop.is_set():
            raise InterruptedError(f"cancelled before {f.path}")
        try:
            have = part.stat().st_size if part.exists() and f.size >= RESUME_MIN_BYTES else 0
            if have >= f.size:
                have = 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            with session.get(f.url, headers=headers, stream=True, timeout=(30, 120)) as r:
                if r.status_code == 200:
                    have = 0  # the server ignored Range; start over
                elif r.status_code != 206:
                    r.raise_for_status()
                    raise OSError(f"HTTP {r.status_code}")
                with part.open("ab" if have else "wb") as out:
                    for chunk in r.iter_content(1 << 20):
                        if stop is not None and stop.is_set():
                            raise InterruptedError(f"cancelled while streaming {f.path}")
                        out.write(chunk)
            n = part.stat().st_size
            if n != f.size:
                if f.size < RESUME_MIN_BYTES:
                    part.unlink(missing_ok=True)
                raise OSError(f"size {n} != listed {f.size}")
            os.replace(part, path)
            return n
        except Exception as e:  # noqa: BLE001 - retried, then re-raised with the path
            last = e
            if f.size < RESUME_MIN_BYTES:
                part.unlink(missing_ok=True)
            if stop is not None and stop.is_set():
                raise InterruptedError(f"cancelled during {f.path}") from e
            backoff(min(60, 2**attempt), stop)
    raise RuntimeError(f"Failed to download {f.path} after {attempts} attempts: {last}")


class Progress:
    def __init__(self, total_files: int, total_bytes: int, interval: float = 60.0):
        self.total_files, self.total_bytes = total_files, total_bytes
        self.files = self.bytes = 0
        self.t0 = self.last = time.monotonic()
        self.interval = interval
        self.lock = threading.Lock()

    def add(self, n: int) -> None:
        with self.lock:
            self.files += 1
            self.bytes += n
            now = time.monotonic()
            if now - self.last >= self.interval or self.files == self.total_files:
                self.last = now
                dt = max(now - self.t0, 1e-6)
                rate = self.bytes / dt
                eta = (self.total_bytes - self.bytes) / rate if rate > 0 else float("inf")
                log.info(
                    "progress %d/%d files, %.2f/%.2f GB, %.2f MB/s, ETA %.1f h",
                    self.files,
                    self.total_files,
                    self.bytes / 1e9,
                    self.total_bytes / 1e9,
                    rate / 1e6,
                    eta / 3600,
                )


def write_manifests(dest: Path, files: list[ArchiveFile]) -> None:
    mdir = dest / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[ArchiveFile]] = {}
    for f in files:
        rows.setdefault(f.kind, []).append(f)
    for kind, group in rows.items():
        path = mdir / f"{kind}.csv"
        merged = {}
        if path.exists():
            with path.open(newline="", encoding="utf-8") as fh:
                merged = {r["path"]: r for r in csv.DictReader(fh)}
        for f in group:
            merged[f.path] = {"path": f.path, "size": f.size, "plate": f.plate or ""}
        tmp = path.with_suffix(".csv.part")
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["path", "size", "plate"], lineterminator="\n")
            w.writeheader()
            w.writerows(merged[k] for k in sorted(merged))
        os.replace(tmp, path)


def fetch(files: list[ArchiveFile], dest: Path, workers: int) -> list[str]:
    # Shared files first, then plate by plate, so a plate is complete (and verifiable) long before the last.
    todo = sorted(
        (f for f in files if not is_complete(local_path(dest, f.path), f.size)),
        key=lambda f: (f.plate or "", f.path),
    )
    prog = Progress(len(todo), sum(f.size for f in todo))
    failures: list[str] = []
    session = make_session(workers)
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(download_one, session, f, dest, stop=stop): f for f in todo}
        try:
            for fut in as_completed(futs):
                try:
                    prog.add(fut.result())
                except Exception as e:  # noqa: BLE001 - collected and reported per path
                    failures.append(f"{futs[fut].path}: {e}")
                    log.error("%s", failures[-1])
                    prog.add(0)
        except BaseException:
            # Ctrl-C: without this the pool drains the whole queue (hundreds of GB) before the exception shows.
            log.warning("interrupted; stopping running and queued downloads (re-run the same command to resume)")
            stop.set()
            for fut in futs:
                fut.cancel()
            raise
    return failures


def verify(files: list[ArchiveFile], dest: Path, tiffs: bool, workers: int) -> int:
    def check(f: ArchiveFile) -> str | None:
        p = local_path(dest, f.path)
        if not is_complete(p, f.size):
            return f"missing or wrong size: {p}"
        if tiffs and f.path.endswith((".tif", ".tiff")):
            import tifffile

            try:
                with tifffile.TiffFile(p) as t:
                    page = t.pages[0]
                    if page.dtype.name != "uint16" or page.shape != (1024, 1024) or len(t.pages) != 1:
                        return f"unexpected TIFF layout {page.dtype}{page.shape} x{len(t.pages)}: {p}"
            except Exception as e:  # noqa: BLE001
                return f"unreadable TIFF {p}: {e}"
        return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        errs = [e for e in pool.map(check, files) if e]
    log.info("verify: %d files checked, %d problems", len(files), len(errs))
    for e in errs[:20]:
        log.error("  %s", e)
    return len(errs)


def dedupe_report(dest: Path) -> None:
    paths = [
        local_path(dest, "feature_extraction/CP_20230822_100241"),
        local_path(dest, "feature_extraction/CP_20230823_152219"),
    ]
    digests = []
    for p in paths:
        if not p.is_file():
            log.warning("dedupe: %s is not downloaded", p)
            return
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        digests.append(h.hexdigest())
    log.info(
        "dedupe: CP_20230822_100241 and CP_20230823_152219 %s",
        "are identical" if digests[0] == digests[1] else "differ",
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=Path(r"E:\cellpainting\sbiad2254"))
    ap.add_argument("--plates", nargs="*", help="plate barcodes, e.g. PB000137 (default: all six)")
    ap.add_argument("--what", default=",".join(DEFAULT_KINDS), help=f"comma list of {KINDS}")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--download", action="store_true", help="fetch the files (the default is a dry run)")
    ap.add_argument("--dry-run", action="store_true", help="explicit dry run; this is already the default")
    ap.add_argument("--refresh-listings", action="store_true", help="re-fetch the BioStudies file lists")
    ap.add_argument("--verify", action="store_true", help="check local files against the listing, no download")
    ap.add_argument(
        "--verify-tiffs", action="store_true", help="with --verify: open every TIFF, expect 1024x1024 uint16"
    )
    ap.add_argument("--dedupe-report", action="store_true", help="compare the two feature_extraction/CP_* files")
    args = ap.parse_args(argv)

    kinds = {w.strip() for w in args.what.split(",") if w.strip()}
    if unknown := kinds - set(KINDS):
        ap.error(f"--what: unknown {sorted(unknown)}; choose from {KINDS}")
    if args.download and args.dry_run:
        ap.error("--download and --dry-run are contradictory")

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    mode = "verify" if args.verify else "fetch" if args.download else "dryrun"
    (args.dest / "logs").mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    handlers.append(logging.FileHandler(args.dest / "logs" / f"{mode}_{stamp}.log", encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)

    files = select(load_listings(args.dest, args.refresh_listings), kinds, set(args.plates) if args.plates else None)
    log.info("%s: %d files selected (%s)", ACCESSION, len(files), ", ".join(sorted(kinds)))

    if args.verify:
        bad = verify(files, args.dest, args.verify_tiffs, args.workers)
        return 1 if bad else 0
    if args.dedupe_report and not args.download:
        dedupe_report(args.dest)
        return 0

    _, need = summarize(files, args.dest)
    free = shutil.disk_usage(args.dest).free
    log.info(
        "Free space on %s: %.2f GB (need %.2f GB + %.0f GB margin)",
        args.dest.drive or args.dest,
        free / 1e9,
        need / 1e9,
        FREE_SPACE_MARGIN / 1e9,
    )
    if not args.download:
        log.info("Dry run: nothing downloaded. Re-run with --download to fetch.")
        return 0
    if need > free - FREE_SPACE_MARGIN:
        raise SystemExit(f"Need {need / 1e9:.1f} GB but {args.dest} has {free / 1e9:.1f} GB free; refusing to start.")

    write_manifests(args.dest, files)
    t0 = time.monotonic()
    failures = fetch(files, args.dest, args.workers)
    dt = time.monotonic() - t0
    log.info("fetch finished in %.1f min", dt / 60)
    if failures:
        log.error("%d downloads failed; re-run the same command to retry them", len(failures))
        return 1
    if args.dedupe_report:
        dedupe_report(args.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
