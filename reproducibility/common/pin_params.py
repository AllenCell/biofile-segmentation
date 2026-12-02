"""Pin parameter CSVs and file lists into a guide folder, or check pinned copies against their sources.

    python3 pin_params.py <guide>/paper_params/SOURCES.tsv            # copy, then print the record
    python3 pin_params.py <guide>/paper_params/SOURCES.tsv --check    # re-hash only; exit 1 on a mismatch

SOURCES.tsv has one row per pinned file: ``<pinned path, relative to the TSV>\t<source path>``. Lines
starting with ``#`` are comments. A source on F: or D: is given in its WSL form (/mnt/f/..., /mnt/d/...).

The pinned copy is the source with every carriage return removed. The BFS repo's .gitattributes stores
``*.csv`` with LF endings, so a CRLF copy would be rewritten on commit anyway; BFS reads both. The record
gives, per file, the sha256 of the source bytes, its CRLF line count, and the sha256 of the pinned copy.
Standard library only; reads the sources, writes only beside the TSV (not with --check).
"""

import hashlib
import sys
from pathlib import Path


def rows(tsv: Path):
    for line in tsv.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            pinned, source = line.split("\t")
            yield tsv.parent / pinned, Path(source), pinned


def main() -> int:
    tsv = Path(sys.argv[1]).resolve()
    check = "--check" in sys.argv[2:]
    bad = 0
    print("pinned\tsource\tsource_sha256\tsource_crlf_lines\tpinned_sha256\tstatus")
    for dest, source, name in rows(tsv):
        raw = source.read_bytes()
        lf = raw.replace(b"\r", b"")
        if not check:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(lf)
        have = dest.read_bytes() if dest.exists() else b""
        ok = have == lf
        bad += not ok
        crlf = raw.count(b"\r\n")
        status = "OK" if ok else "DIFFERS from the CR-stripped source"
        print(f"{name}\t{source}\t{hashlib.sha256(raw).hexdigest()}\t{crlf}\t{hashlib.sha256(have).hexdigest()}\t{status}")
    print(f"{'checked' if check else 'pinned'}: {bad} mismatch(es)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
