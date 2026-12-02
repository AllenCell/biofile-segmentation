"""Write a copy of a file list with only some scenes selected (stdlib).

`bfs batch` and the GUI process only rows whose `selected` column is true. Use this for the
validated-replacement scenes, which ran with their own parameter changes.

usage: python3 -I select_scenes.py <file list csv> <output csv> <scene index>[,<scene index>...]
"""

import csv
import sys
from pathlib import Path

src, dst, wanted = sys.argv[1:4]
keep = {int(s) for s in wanted.split(",")}
with open(src, encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    fields, rows = reader.fieldnames, list(reader)
found = set()
for r in rows:
    i = int(float(r["scene_index"]))
    r["selected"] = "True" if i in keep else "False"
    found.add(i)
if keep - found:
    sys.exit(f"scene index not in {src}: {sorted(keep - found)}")
Path(dst).parent.mkdir(parents=True, exist_ok=True)
with open(dst, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print(f"wrote {dst}: {len(keep)} of {len(rows)} rows selected ({sorted(keep)})")
