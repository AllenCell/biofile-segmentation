"""Check the 10 committed Figure 4 segmentation pins against the job CSVs they were copied from (stdlib, reads F:).

D:\\BFS_tracking_figure, where the pins were first written, is no longer on the workstation (2026-11-12), so
pin_sources.py cannot compare them there. INDEX_fig4.json names, for each pin, the published job CSV it was
copied from and the sha256 of that CSV with CRLF converted to LF. This checks, for each `*_cellpose.csv` pin:
  1. the source job CSV's CRLF->LF sha256 equals INDEX_fig4.json's source_sha256;
  2. the pin equals that LF text plus exactly the two rows the index records as appended
     (seg_tile_grid, seg_tile_grid_halo), in that order.

usage: python3 -I pins_vs_job_csvs.py <fig4_ablation/paper_params>
"""

import hashlib
import json
import sys
from pathlib import Path

pp = Path(sys.argv[1])
index = json.loads((pp / "INDEX_fig4.json").read_text(encoding="utf-8"))
bad = n = 0
for d_path, e in sorted(index.items()):
    if not d_path.endswith("_cellpose.csv"):
        continue
    n += 1
    pin = pp / Path(d_path).name
    src = Path(e["source"])
    lf = src.read_bytes().replace(b"\r\n", b"\n")
    ok_src = hashlib.sha256(lf).hexdigest() == e["source_sha256"]
    tail = f"seg_tile_grid,{e['seg_tile_grid']}\nseg_tile_grid_halo,{e['seg_tile_grid_halo']}\n".encode()
    body = pin.read_bytes()
    ok_pin = body == (lf if lf.endswith(b"\n") else lf + b"\n") + tail
    good = ok_src and ok_pin
    bad += not good
    print(
        f"{'OK  ' if good else 'DIFF'} {pin.name} ({hashlib.sha256(body).hexdigest()[:16]}): source LF sha256 "
        f"{'=' if ok_src else '!='} index; pin {'=' if ok_pin else '!='} source + 2 appended rows <- {src}"
    )
print(f"{n - bad}/{n} pins equal their published job CSVs")
sys.exit(1 if bad or n != 10 else 0)
