"""Write a four-column copy of a two-column parameter CSV, changing or adding the rows named.

The Figure 2-4 segmentation pins are the job runner's params dict written as two columns, `Parameter,Value`.
`bfs batch` migrates the CSV it is given (`migrate_params_csv`), and the migration refuses a CSV without the
`Stage` and `Description` columns. This writes `Parameter,Value,Stage,Description`, taking `Stage` and
`Description` from the registry of the BFS checkout it runs in (blank for a key the registry does not have), sets
each key=value given, and appends a row for a key the input lacks. Every value is otherwise copied unchanged.

usage (from the root of a BFS checkout, with its Python):
    python -I four_columns.py <two-column csv> <output csv> [key=value ...]
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from bfs2.config._default_params import DEFAULT_PARAMS  # noqa: E402 - the registry (a leaf module)

REGISTRY = {p["Parameter"]: p for p in DEFAULT_PARAMS}
src, dst, *pairs = sys.argv[1:]
changes = dict(p.split("=", 1) for p in pairs)
rows = [r for r in csv.reader(open(src, newline="", encoding="utf-8")) if r]
if rows[0] != ["Parameter", "Value"]:
    sys.exit(f"{src}: header is {rows[0]}, not ['Parameter', 'Value']")
if Path(dst).resolve() == Path(src).resolve():
    sys.exit("refusing to overwrite the input; write the copy elsewhere")


def row(key, value):
    reg = REGISTRY.get(key, {})
    return [key, value, reg.get("Stage", ""), reg.get("Description", "")]


out = [["Parameter", "Value", "Stage", "Description"]]
for key, value in rows[1:]:
    if key in changes:
        print(f"{key}: {value!r} -> {changes[key]!r}")
        value = changes.pop(key)
    out.append(row(key, value))
for key, value in changes.items():
    print(f"{key}: added {value!r}")
    out.append(row(key, value))
Path(dst).parent.mkdir(parents=True, exist_ok=True)
with open(dst, "w", newline="", encoding="utf-8") as f:
    csv.writer(f, lineterminator="\n").writerows(out)
print(f"wrote {dst} ({len(out) - 1} rows)")
