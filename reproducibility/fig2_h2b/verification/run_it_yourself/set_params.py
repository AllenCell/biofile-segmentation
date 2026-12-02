"""Write a copy of a pinned parameter CSV with some values changed, every other line kept byte for byte.

Use it to make the project CSV for one arm of a published run: the published workers chose the input
image (raw, black reference, ...) by an explicit override, while `bfs batch` and the GUI choose it with
`seg_nuclei_input_source` / `seg_cell_input_source`. Every key must already be in the CSV.
Line endings of the copy follow the input file.

usage: python3 -I set_params.py <pinned csv> <output csv> key=value [key=value ...]
"""

import csv
import io
import sys
from pathlib import Path

src, dst, *pairs = sys.argv[1:]
changes = dict(p.split("=", 1) for p in pairs)
data = Path(src).read_bytes()
newline = "\r\n" if b"\r\n" in data else "\n"
out, seen = [], set()
for line in data.decode("utf-8").splitlines(keepends=True):
    row = next(csv.reader([line.rstrip("\r\n")]), [])
    if row and row[0] in changes:
        old, row[1] = row[1], changes[row[0]]
        buf = io.StringIO()
        csv.writer(buf, lineterminator=newline).writerow(row)
        line = buf.getvalue()
        seen.add(row[0])
        print(f"{row[0]}: {old!r} -> {row[1]!r}")
    out.append(line)
missing = sorted(set(changes) - seen)
if missing:
    sys.exit(f"keys not in {src}: {missing}")
if Path(dst).resolve() == Path(src).resolve():
    sys.exit("refusing to overwrite the pinned CSV; write the copy elsewhere")
Path(dst).parent.mkdir(parents=True, exist_ok=True)
Path(dst).write_bytes("".join(out).encode("utf-8"))
print(f"wrote {dst} ({len(seen)} value(s) changed)")
