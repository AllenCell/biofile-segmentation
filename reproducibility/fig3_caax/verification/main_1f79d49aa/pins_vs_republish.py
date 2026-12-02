"""Tie the 400 regenerated Figure 3 cases (republish_v5, BFS main defadd9e6) to the pins in this guide (stdlib, read only).

For every case folder <record>__<model>__<input>/ of the republish run it reads result.json and checks:
- params_csv_sha256 equals the sha256 of paper_params/segmentation/F3_<model>_<input>_cellpose.csv here. The run
  read the pins from D:\\BFS_tracking_figure\\paper_params\\fig3\\, which no longer exists, so this is what shows
  that the copies here are the CSVs the published masks were made from;
- the rows the runner set on top of the pin (`set`), counted per distinct set;
- the tree commit, and that cell.tif's sha256 is the one recorded in files.cell.

usage: python3 -I pins_vs_republish.py <republish_v5/fig3> <reproducibility/fig3_caax>
"""

import collections
import hashlib
import json
import sys
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


run, guide = Path(sys.argv[1]), Path(sys.argv[2])
pins = {p.name: sha(p) for p in sorted((guide / "paper_params/segmentation").glob("F3_*_cellpose.csv"))}
cases = sorted(p for p in run.iterdir() if p.is_dir() and p.name.count("__") == 2 and (p / "result.json").is_file())
bad = 0
sets, trees, models = collections.Counter(), collections.Counter(), collections.Counter()
for case in cases:
    r = json.loads((case / "result.json").read_text())
    record, model, condition = case.name.split("__")
    pin = f"F3_{model}_{condition}_cellpose.csv"
    trees[r.get("tree_head", "?")[:9]] += 1
    sets[json.dumps(r.get("set", {}), sort_keys=True)] += 1
    models[(model, condition)] += 1
    if r.get("params_csv_sha256") != pins.get(pin):
        bad += 1
        print(
            f"DIFF {case.name}: params_csv_sha256 {r.get('params_csv_sha256', '')[:16]} vs {pin} {pins.get(pin, 'missing')[:16]}"
        )
    cell = r.get("files", {}).get("cell", {})
    if cell.get("sha256") and sha(case / "cell.tif") != cell["sha256"]:
        bad += 1
        print(f"DIFF {case.name}: cell.tif does not match its result.json")
print(f"{len(cases)} cases; {len(pins)} pins here: " + ", ".join(f"{k} {v[:16]}" for k, v in pins.items()))
print("cases per model and input: " + ", ".join(f"{m}/{c} {n}" for (m, c), n in sorted(models.items())))
print("tree commits: " + ", ".join(f"{k} x{v}" for k, v in trees.items()))
print("rows set on top of the pin: " + "; ".join(f"{k} x{v}" for k, v in sets.items()))
print(f"{len(cases) - bad}/{len(cases)} cases read the pin here byte for byte and carry their recorded cell.tif")
sys.exit(1 if bad else 0)
