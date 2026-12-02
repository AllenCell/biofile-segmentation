"""Check one finished (or partly finished) Figure 4 republish line against the published run.

Per record: network input sha256 of every eval call vs the published result.json (equal = same ROI box, same
preprocessing), the logged ROI box vs the box the previous agents' no-dim-edge probe and the #825-main census logged,
mask shape / dtype / label count, voxel identity with the published mask, and the engine plans the line loaded.
usage: python validate_case.py <case_id> [--out <csv>]
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import tifffile

R = Path("/mnt/d/BFS_repro_main_20261027/republish_v5/fig4")
CMP = Path("/home/derekt/bfs_wt/reprodoc/reproducibility/regen_main/fig4/cmp")


def local(v):
    v = str(v).replace("\\", "/")
    return Path("/mnt") / v[0].lower() / v[3:] if len(v) > 2 and v[1] == ":" else Path(v)


def census(name):
    rows = {}
    p = CMP / name
    if p.exists():
        for r in csv.DictReader(p.open()):
            m = re.search(r"ROI detected: \(([^)]*)\)", r["roi_logged"] or "")
            rows[(r["job"], r["rid"])] = m.group(1) if m else ""
    return rows


def main():
    case_id = sys.argv[1]
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else R / case_id / "validation.csv"
    d = R / case_id
    case = json.loads((d / "case.json").read_text())
    job, src = case["published_job"], Path(case["sources"][0])
    main_roi, nodim_roi = census("input_census_main_404.csv"), census("input_census_main_nodim_48changed.csv")
    # ROI lines in log order, attributed to the record started before them
    log_roi, current = {}, None
    for log in sorted((d / "logs").glob("*.log")):
        for line in log.read_text(errors="replace").splitlines():
            m = re.search(r"RUN START (\S+)", line)
            if m:
                current = m.group(1)
            m = re.search(r"ROI detected: \(([^)]*)\)", line)
            if m and current:
                log_roi.setdefault(current, m.group(1))
    rows = []
    for _, rid in case["records"]:
        rel = Path("runs") / (rid if case["kind"] == "nuclei" else f"{case['model']}/{rid}/a3.09_p-6_normal")
        res_new, res_pub = d / rel / "result.json", src / rel / "result.json"
        if not res_new.exists():
            rows.append(dict(record=rid, state="not run yet"))
            continue
        new, pub = json.loads(res_new.read_text()), json.loads(res_pub.read_text())
        calls_new = {c.get("role", "nuclei"): c for c in new["eval_calls"]}
        calls_pub = {c.get("role", "nuclei"): c for c in pub["eval_calls"]}
        row = dict(
            record=rid, state=new["state"], seconds=round(new["seconds"], 1), published_seconds=round(pub["seconds"], 1)
        )
        for role in sorted(calls_pub):
            key = "unmodified_input_sha256" if "unmodified_input_sha256" in calls_pub[role] else "input_sha256"
            row[f"input_equal_{role}"] = calls_new[role][key] == calls_pub[role][key]
            row[f"input_shape_{role}"] = calls_new[role]["input_shape"]
            row[f"engine_{role}"] = calls_new[role].get("engine")
            kw_n, kw_p = calls_new[role]["kwargs"], calls_pub[role]["kwargs"]
            row[f"kwargs_diff_{role}"] = {
                k: [kw_p.get(k), kw_n.get(k)] for k in set(kw_n) | set(kw_p) if kw_n.get(k) != kw_p.get(k)
            }
        row["roi_logged"] = log_roi.get(rid, "")
        row["roi_main_825_census"] = main_roi.get((job, rid), "")
        row["roi_nodim_probe"] = nodim_roi.get((job, rid), "")
        for name in ["cell", "nuclei"] if case["kind"] == "caax" else ["nuclei"]:
            a = tifffile.imread(new["files"][name]["path"])
            b = tifffile.imread(local(pub["files"][name]["path"]))
            row[f"{name}_shape"] = list(a.shape)
            row[f"{name}_dtype"] = str(a.dtype)
            row[f"{name}_labels_new"] = int(len(np.unique(a)) - 1)
            row[f"{name}_labels_published"] = int(len(np.unique(b)) - 1)
            row[f"{name}_voxel_identical"] = bool(a.shape == b.shape and np.array_equal(a, b))
            row[f"{name}_foreground_dice"] = round(
                float(2 * np.count_nonzero((a > 0) & (b > 0)) / max(np.count_nonzero(a) + np.count_nonzero(b), 1)), 5
            )
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "record", k))
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    rec = json.loads((d / "republish_receipt.json").read_text())
    print(
        json.dumps(
            {
                "engines": [(e["sub"], e["plan_sha256"][:16]) for e in rec["engines"]],
                "built": rec.get("engines_built_by_this_case"),
                "gpu_memory_gb": rec.get("gpu_memory_gb"),
                "csv": str(out),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
