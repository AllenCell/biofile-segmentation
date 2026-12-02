"""Check that every pinned file in a guide's paper_params/ equals its source on F:/D: (read-only, stdlib).

SOURCES.tsv has one row per pinned file: <copy, relative to the TSV's folder> TAB <source path> TAB <bytes|lf>.
"bytes" means the copy is a byte copy of the source. "lf" means the copy is the source with CRLF
converted to LF (the convention of every *_cellpose.csv pin and of INDEX.json `source_sha256`).

usage: python3 -I pin_sources.py <paper_params/SOURCES.tsv>
"""

import hashlib
import sys
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


tsv = Path(sys.argv[1])
bad = 0
rows = [r.split("\t") for r in tsv.read_text(encoding="utf-8").splitlines() if r and not r.startswith("#")]
for copy, source, mode in rows:
    c = (tsv.parent / copy).read_bytes()
    if not Path(source).exists():  # D:\BFS_tracking_figure was gone from D: on 2026-11-12
        bad += 1
        print(f"GONE {mode:5s} {sha(c)[:16]} {copy}  <-  {source} (source no longer exists)")
        continue
    s = Path(source).read_bytes()
    want = s if mode == "bytes" else s.replace(b"\r\n", b"\n")
    ok = c == want
    bad += not ok
    crlf = "CRLF" if b"\r\n" in c else "LF"
    print(f"{'OK  ' if ok else 'DIFF'} {mode:5s} {crlf:4s} {sha(c)[:16]} {copy}  <-  {source} (raw {sha(s)[:16]})")
print(f"{len(rows) - bad}/{len(rows)} pinned files equal their sources")
sys.exit(1 if bad else 0)
