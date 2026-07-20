"""Copy the batch-norm-computed const_ch (raw_max/out_min/out_max) from batch_norm_report.csv
into each barcode's RUN-DIR params CSV (the file bfs batch actually reads), so the re-denoise
pass applies the optimized recast. Bridges the configs-vs-run-dir divergence."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

report = Path(sys.argv[1])  # batch_norm_report.csv
nbn = Path(sys.argv[2])  # no_batch_norm root

edits: dict[str, dict[str, str]] = {}
with open(report, newline="") as fh:
    for r in csv.DictReader(fh):
        if r.get("batch_normed") != "True":
            continue
        bc, ch = r["barcode"], r["channel"]
        e = edits.setdefault(bc, {})
        e[f"const_ch{ch}_raw_max"] = str(int(float(r["raw_max"])))
        e[f"const_ch{ch}_out_min"] = f"{float(r['out_min']):.6g}"
        e[f"const_ch{ch}_out_max"] = f"{float(r['out_max']):.6g}"

for bc, e in edits.items():
    p = nbn / bc / f"{bc}.processing_parameters.csv"
    if not p.exists():
        print(f"  {bc}: run-dir params missing, skip")
        continue
    rows = list(csv.reader(open(p, newline="")))
    seen = set()
    for row in rows:
        if row and row[0] in e:
            row[1] = e[row[0]]
            seen.add(row[0])
    with open(p, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    print(f"  {bc}: patched {len(seen)} const_ch value(s) into run-dir CSV")
