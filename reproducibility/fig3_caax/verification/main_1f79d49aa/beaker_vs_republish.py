"""Compare the Beaker regen chain fig3_rep (image v2.40.0, L40S) with the republish run of record (main defadd9e6,
RTX PRO 5000) case by case, from the result.json receipts only (stdlib, read only; no mask is opened).

Per case: the commit or image each ran, the rows set on top of the pin, and the object counts of cell.tif and
nuclei.tif against the run of record, plus whether the recorded cell.tif sha256 is the same. The two runs build their
own TensorRT engines on different GPUs, so byte identity is not expected; the counts say how far they are apart. A
voxel comparison needs the masks and is not done here.

usage: python3 -I beaker_vs_republish.py <run of record republish_v5/fig3> <Beaker delivery republish_v5/fig3>
"""

import collections
import json
import sys
from pathlib import Path

ref, new = Path(sys.argv[1]), Path(sys.argv[2])


def cases(root):
    return {
        p.name: p for p in root.iterdir() if p.is_dir() and p.name.count("__") == 2 and (p / "result.json").is_file()
    }


a, b = cases(ref), cases(new)
print(f"run of record: {len(a)} cases; Beaker delivery: {len(b)} cases; in both: {len(a.keys() & b.keys())}")
heads, gpus, sets = collections.Counter(), collections.Counter(), collections.Counter()
same_bytes = 0
by_arm = collections.defaultdict(lambda: [0, 0, 0, 0, 0])  # cases, equal cell counts, |d| sum, ref cells, max |d|
nuc_equal = 0
for name in sorted(a.keys() & b.keys()):
    ra, rb = (json.loads((d[name] / "result.json").read_text()) for d in (a, b))
    heads[rb.get("tree_head", "?")] += 1
    gpus[rb.get("gpu_name", "?")] += 1
    sets[json.dumps(rb.get("set", {}), sort_keys=True) == json.dumps(ra.get("set", {}), sort_keys=True)] += 1
    ca, cb = ra["files"]["cell"], rb["files"]["cell"]
    same_bytes += ca["sha256"] == cb["sha256"]
    nuc_equal += ra["files"]["nuclei"]["n_objects"] == rb["files"]["nuclei"]["n_objects"]
    record, model, condition = name.split("__")
    arm = by_arm[(record[:4], model, condition)]
    d = abs(ca["n_objects"] - cb["n_objects"])
    arm[0] += 1
    arm[1] += d == 0
    arm[2] += d
    arm[3] += ca["n_objects"]
    arm[4] = max(arm[4], d)
print("Beaker tree_head: " + ", ".join(f"{k} x{v}" for k, v in heads.items()))
print("Beaker GPU: " + ", ".join(f"{k} x{v}" for k, v in gpus.items()))
print(f"rows set on top of the pin equal to the run of record's: {sets[True]}/{sum(sets.values())}")
print(
    f"cell.tif byte-identical: {same_bytes}/{len(a.keys() & b.keys())}; nuclei counts equal: {nuc_equal}/{len(a.keys() & b.keys())}"
)
print(
    "cell counts per cohort/model/input: cases, counts equal, sum |difference| over run-of-record cells, max |difference|"
)
for (cohort, model, condition), (n, eq, dsum, cells, dmax) in sorted(by_arm.items()):
    print(
        f"  {cohort} {model:12s} {condition:8s} {n:2d} cases, {eq:2d} equal, {dsum:4d} / {cells:6d} cells, max {dmax}"
    )
