"""Write the Figure 2 republish case table and job list (CPU only, reads F: read-only).

  python3 -I make_jobs.py [--factor 2.0] [--overhead-s 45]

Inputs:
  regen_main/fig2/cases.csv (400 published cases; build_cases.py asserted every published receipt's input path and
  mask sha256 when it was written).
Checks, per case, before a line is written:
  * the params the runner will pass = the published run's own processing_parameters.csv + the two pinned rows
    (seg_tile_grid=cellpose, seg_tile_grid_halo=False) + seg_roi_extend_dim_edges=False. Against the pinned
    paper_params CSV of its group (reproducibility/fig2_h2b/paper_params/segmentation/F2_<model>_<input>_cellpose.csv)
    they may differ ONLY in project_root, seg_gpu_device(s), seg_roi_extend_dim_edges, and, for the 40 validated
    replacements, the replacement rows (seg_roi_enable, seg_flow_enable_percentile_stretch);
  * the published mask and its params CSV exist.
Outputs:
  republish/fig2/cases.csv           one row per case with case_id, priority and every field the runner reads
  republish/fig2/params_check.csv    the per-case differences against the pinned CSV
  republish/jobs/fig2.jobs           TSV: priority case_id model input est_minutes est_gpu_gb done_file command
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

REPRO = Path("/home/derekt/bfs_wt/reprodoc/reproducibility")
CASES_IN = REPRO / "regen_main/fig2/cases.csv"
PINNED = REPRO / "fig2_h2b/paper_params/segmentation"
R = Path("/mnt/d/BFS_repro_main_20261027/republish")
OUT = R / "fig2"
ENGINES = R / "engines"
TREE = "/home/derekt/bfs_wt/roi-optout"
PY = "/home/derekt/miniforge3/envs/bfs2-trt11/bin/python"
RUNNER = OUT / "scripts/regen_case.py"
EXTRA = {"seg_tile_grid": "cellpose", "seg_tile_grid_halo": "False", "seg_roi_extend_dim_edges": "False"}
ALLOWED_ALWAYS = {"project_root", "seg_gpu_device", "seg_gpu_devices", "seg_roi_extend_dim_edges"}
REPLACEMENT_KEYS = {"seg_roi_enable", "seg_flow_enable_percentile_stretch"}
FIG2_EF = {"F2-H-S24", "F2-L-S21"}  # Figure 2 E/F and S2 scenes
S3 = {"F2-H-S00", "F2-H-S05", "F2-H-S17", "F2-H-S24", "F2-L-S05", "F2-L-S11", "F2-L-S14", "F2-L-S21"}
# est. peak device memory per case (GB), incl. engine, Cellpose 3D flows and CuPy ROI. Measured ~6 GB on the low-power
# cpsam validation case (device free-memory drop); the volume-dependent part is scaled ~4x for high power, and the
# four no-ROI replacement scenes (whole volume, up to 268x1451x1665) get NO_ROI_GB. Deliberately conservative.
GPU_GB = {"cpsam": (16, 8), "cpsam_v2": (16, 8), "cpdino": (16, 8), "cpdino-vitb": (12, 6)}
NO_ROI_GB = 20
NO_ROI = {"F2-H-S11", "F2-H-S12", "F2-H-S15", "F2-H-S21"}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(8 << 20), b""):
            h.update(part)
    return h.hexdigest()


def csv_params(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["Parameter"]: r["Value"] for r in csv.DictReader(f)}


def priority(c):
    m, i, rec = c["model"], c["input"], c["record"]
    if m == "cpsam":  # Figures 2 and 4 cpsam arms: 200-299; Figure 2 E/F and S2 scenes first
        return 200 if rec in FIG2_EF else 201
    # everything else: references (restored cpdino) first, since every score is against them
    if (m, i) == ("cpdino", "restored"):
        return 300
    return {"cpsam_v2": 310, "cpdino-vitb": 320, "cpdino": 330}[m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--factor", type=float, default=2.5, help="regenerated seconds / published seconds")
    ap.add_argument("--overhead-s", type=float, default=60.0, help="per-process start, model + engine load")
    a = ap.parse_args()
    cases = list(csv.DictReader(open(CASES_IN, newline="")))
    assert len(cases) == 400, len(cases)
    assert len({(c["record"], c["model"], c["input"]) for c in cases}) == 400
    pinned = {}
    rows, checks = [], []
    ckpt_stat = {}
    for ck, sha in sorted({(c["checkpoint"], c["checkpoint_sha256"]) for c in cases}):
        assert digest(ck) == sha, f"checkpoint {ck} no longer has the published sha256"
        st = Path(ck).stat()
        ckpt_stat[ck] = (st.st_size, st.st_mtime_ns)
    for c in cases:
        key = (c["model"], c["input"])
        if key not in pinned:
            pinned[key] = csv_params(PINNED / f"F2_{c['model']}_{c['input']}_cellpose.csv")
        assert Path(c["published_mask"]).exists() and Path(c["published_params_csv"]).exists(), c["record"]
        p = csv_params(c["published_params_csv"])
        p.update(EXTRA)
        pin = pinned[key]
        diff = sorted(k for k in set(p) | set(pin) if p.get(k) != pin.get(k))
        allowed = ALLOWED_ALWAYS | (REPLACEMENT_KEYS if c["replacement"] == "True" else set())
        bad = [k for k in diff if k not in allowed]
        assert not bad, (c["record"], c["model"], c["input"], {k: (p.get(k), pin.get(k)) for k in bad})
        if c["replacement"] == "True":
            assert any(k in diff for k in REPLACEMENT_KEYS), (c["record"], "replacement without its settings")
        checks.append(
            dict(
                record=c["record"],
                model=c["model"],
                input=c["input"],
                replacement=c["replacement"],
                differs_from_pinned=";".join(f"{k}={p.get(k)!s}(pinned {pin.get(k)!s})" for k in diff),
            )
        )
        case_id = f"{c['record']}_{c['model']}_{c['input']}"
        ist = Path(c["input_path"]).stat()
        rows.append(
            dict(
                case_id=case_id,
                priority=priority(c),
                **c,
                checkpoint_size=ckpt_stat[c["checkpoint"]][0],
                checkpoint_mtime_ns=ckpt_stat[c["checkpoint"]][1],
                input_size=ist.st_size,
                input_mtime_ns=ist.st_mtime_ns,
            )
        )
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "cases.csv.tmp", "w", newline="") as f:  # atomic: running jobs read this file
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "cases.csv.tmp").replace(OUT / "cases.csv")
    with open(OUT / "params_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(checks[0]))
        w.writeheader()
        w.writerows(checks)
    jobs = []
    for r in rows:
        d = OUT / r["case_id"]
        done = d / "DONE"
        hi = r["power"] == "high"
        est_min = round((a.factor * float(r["published_seconds"]) + a.overhead_s) / 60, 1)
        cmd = (
            f"D={d}; if [ -f {done} ]; then exit 0; fi; mkdir -p $D && cd {TREE} && "
            f"PYTHONPATH={TREE} PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 {PY} {RUNNER} "
            f"--tree {TREE} --cases {OUT / 'cases.csv'} --case-id {r['case_id']} --out $D --engines {ENGINES} "
            f"--set seg_roi_extend_dim_edges=False >> $D/run.log 2>&1"
        )
        jobs.append(
            dict(
                priority=r["priority"],
                case_id=r["case_id"],
                model=r["model"],
                input=r["input"],
                est_minutes=est_min,
                est_gpu_gb=NO_ROI_GB if r["record"] in NO_ROI else GPU_GB[r["model"]][0 if hi else 1],
                done_file=str(done),
                command=cmd,
            )
        )
    jobs.sort(key=lambda j: (j["priority"], -j["est_minutes"], j["case_id"]))
    (R / "jobs").mkdir(exist_ok=True)
    tmp = R / "jobs" / "fig2.jobs.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(jobs[0]), delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE)
        w.writeheader()
        w.writerows(jobs)
    tmp.replace(R / "jobs" / "fig2.jobs")
    print(len(jobs), "jobs;", "est GPU-minutes", round(sum(j["est_minutes"] for j in jobs), 1))
    print("by priority:", sorted(Counter(j["priority"] for j in jobs).items()))
    print("replacement cases:", sum(r["replacement"] == "True" for r in rows))
    print("params differences:", Counter(c["differs_from_pinned"].split("(")[0] for c in checks).most_common(4))


if __name__ == "__main__":
    main()
