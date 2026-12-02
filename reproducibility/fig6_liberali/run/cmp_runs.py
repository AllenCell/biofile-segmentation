"""Compare two BFS project folders produced from the same CSV (e.g. GUI vs headless): every preprocessed image,
segmentation mask, corrected mask and tracked mask pixel for pixel, the tracks in tracking_data.json, and the
project CSVs row by row.  python cmp_runs.py <project A> <project B>"""

import csv, json, sys
from pathlib import Path
import numpy as np, tifffile

a, b = Path(sys.argv[1]), Path(sys.argv[2])
bad = 0
for sub in ("preprocessed", "segmented", "tracked"):
    fa = {p.relative_to(a): p for p in (a / sub).rglob("*.tif")}
    fb = {p.relative_to(b): p for p in (b / sub).rglob("*.tif")}
    only = sorted(set(fa) ^ set(fb))
    diff = [k for k in sorted(set(fa) & set(fb)) if not np.array_equal(tifffile.imread(fa[k]), tifffile.imread(fb[k]))]
    print(
        f"{sub}: {len(set(fa) & set(fb))} common files, {len(diff)} differ, {len(only)} in one only",
        diff[:5],
        [str(x) for x in only[:5]],
    )
    bad += len(diff) + len(only)
# Pair the tracking outputs by path, so one missing on either side counts as a difference.
ja, jb = ({p.relative_to(root): p for p in root.rglob("tracked/*/*/tracking_data.json")} for root in (a, b))
for rel in sorted(set(ja) | set(jb)):
    if rel not in ja or rel not in jb:
        print(f"tracks {rel.parent.parent.name}: only in {'A' if rel in ja else 'B'} ({rel})")
        bad += 1
        continue
    ta, tb = (json.loads(p.read_text())["tracks"] for p in (ja[rel], jb[rel]))
    same = ta == tb
    print(f"tracks {rel.parent.parent.name}: {len(ta)} vs {len(tb)}", "IDENTICAL" if same else "DIFFER")
    bad += not same
for rel in ("configs/processing_parameters.csv", "paths_csv/file_list.csv"):
    ra, rb = (list(csv.reader(open(p / rel, encoding="utf-8"))) for p in (a, b))
    if rel.startswith("configs"):
        da, db = ({r[0]: r[1] for r in rows if r} for rows in (ra, rb))
        d = sorted(k for k in set(da) | set(db) if da.get(k) != db.get(k))
        print(f"{rel}: {len(d)} rows differ", {k: (da.get(k), db.get(k)) for k in d})
    else:
        print(f"{rel}: {'identical' if ra == rb else 'DIFFERENT'}")
print("RESULT:", "IDENTICAL OUTPUTS" if bad == 0 else f"{bad} differences")
