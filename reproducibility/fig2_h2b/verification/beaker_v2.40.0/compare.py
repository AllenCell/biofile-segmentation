"""Compare the Beaker regeneration of Figure 2 (routes fig2_rep_*, image of BFS v2.40.0) with the published run (stdlib).

The published Figure 2 masks are the workstation republish run on BFS main defadd9e6
(D:\\BFS_repro_main_20261027\\republish_v5\\fig2). The Beaker queue ran the same harness on all 400 cases, and its
CPU step (post.py fig2) assembled, scored and staged them under D:\\BFS_regen_beaker_20261108\\post_work. This reads
both runs' collected.csv (one row per case) and staged model_summary.csv and prints how far they are apart.
Read-only.

usage: python3 -I compare.py [<beaker fig2 folder> <published fig2 folder>]
"""

import csv
import sys
from collections import Counter
from pathlib import Path

new = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/d/BFS_regen_beaker_20261108/post_work/fig2_4/republish_v5/fig2")
old = Path(sys.argv[2] if len(sys.argv) > 2 else "/mnt/d/BFS_repro_main_20261027/republish_v5/fig2")
SUMMARY = "stage/figure2_reference_options_2026-09-23/matched_cpdino/model_summary.csv"


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


a = {r["case_id"]: r for r in rows(new / "assembly/collected.csv")}
b = {r["case_id"]: r for r in rows(old / "assembly/collected.csv")}
assert a.keys() == b.keys(), "the two runs list different cases"
print(f"beaker {new}\n  trees {sorted({r['tree'] for r in a.values()})}")
print(f"published {old}\n  trees {sorted({r['tree'] for r in b.values()})}")
same_file = [k for k in a if a[k]["sha256"] == b[k]["sha256"]]
same_count = sum(a[k]["n_objects"] == b[k]["n_objects"] for k in a)
same_plan = Counter((a[k]["model"], a[k]["plan_sha256"] == b[k]["plan_sha256"]) for k in a)
print(f"cases {len(a)}: mask file identical {len(same_file)} {same_file}; same object count {same_count}")
print(f"TensorRT plan identical, by model: {dict(same_plan)}")
objects = (sum(int(r["n_objects"]) for r in a.values()), sum(int(r["n_objects"]) for r in b.values()))
print(f"objects over all 400 masks: beaker {objects[0]}, published {objects[1]}")
sa, sb = rows(new / SUMMARY), rows(old / SUMMARY)
cols = ("ap50", "recall05", "mean_best_iou", "n_reference", "n_prediction_scored")
print("power  model        input     " + "  ".join(f"{c} (beaker / published)" for c in cols[:3]))
for x, y in zip(sa, sb):
    assert (x["power"], x["model"], x["input"]) == (y["power"], y["model"], y["input"])
    print(
        f"{x['power']:6s} {x['model']:12s} {x['input']:9s} "
        + "  ".join(f"{float(x[c]):.4f} / {float(y[c]):.4f}" for c in cols[:3])
    )
for c in cols:
    d = max(abs(float(x[c]) - float(y[c])) for x, y in zip(sa, sb))
    print(f"max |beaker - published| {c}: {d:.5f}")
