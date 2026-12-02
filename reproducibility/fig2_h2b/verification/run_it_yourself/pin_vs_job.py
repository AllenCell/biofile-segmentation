"""Compare each Figure 2 segmentation pin with the job runner's own CSV it was made from (read-only, stdlib).

The pins were copied from D:\\BFS_tracking_figure\\paper_params\\fig2\\, which was made from
F:\\BFS_final_figures_20260921\\jobs\\F2_<group>_00\\runs\\F2-H-S00\\processing_parameters.csv. With the D: copies gone,
this checks the pins against that F: source: the LF-normalised sha256 must equal INDEX_fig2.json's source_sha256, and
the only rows that differ must be the two the pin adds (seg_tile_grid=cellpose, seg_tile_grid_halo=False).

usage: python3 -I pin_vs_job.py <fig2_h2b/paper_params> [<study root, default /mnt/f/BFS_final_figures_20260921>]
"""

import csv
import hashlib
import io
import json
import sys
from pathlib import Path

pp = Path(sys.argv[1])
root = Path(sys.argv[2] if len(sys.argv) > 2 else "/mnt/f/BFS_final_figures_20260921")
index = json.loads((pp / "segmentation/INDEX_fig2.json").read_text(encoding="utf-8"))
by_name = {Path(key).name: entry for key, entry in index.items()}  # keyed by the D: copy's path
bad = 0
pins = sorted((pp / "segmentation").glob("F2_*_cellpose.csv"))
for pin in pins:
    group = pin.name[len("F2_") : -len("_cellpose.csv")]
    src = root / f"jobs/F2_{group}_00/runs/F2-H-S00/processing_parameters.csv"
    lf = src.read_bytes().replace(b"\r\n", b"\n")
    want = (by_name.get(pin.name) or {}).get("source_sha256", "")
    got = hashlib.sha256(lf).hexdigest()
    a = dict(r for r in csv.reader(io.StringIO(lf.decode("utf-8"))) if r)
    b = dict(r for r in csv.reader(open(pin, newline="", encoding="utf-8")) if r)
    only_pin = {k: b[k] for k in b.keys() - a.keys()}
    only_src = sorted(a.keys() - b.keys())
    differ = sorted(k for k in a.keys() & b.keys() if a[k] != b[k])
    ok = (
        got == want
        and only_pin == {"seg_tile_grid": "cellpose", "seg_tile_grid_halo": "False"}
        and not only_src
        and not differ
    )
    bad += not ok
    print(
        f"{'OK  ' if ok else 'DIFF'} {pin.name}: source LF sha256 {got[:16]} (INDEX {want[:16] or 'none'}); "
        f"rows only in the pin {only_pin}; only in the source {only_src}; values that differ {differ}"
    )
print(f"{len(pins) - bad}/{len(pins)} pins are their job-00 source plus the two tile-grid rows")
sys.exit(1 if bad else 0)
