import glob
import hashlib
import json
import subprocess
import collections

R = "/mnt/f/BFS_figure4_ablation_20260923/"
study = json.load(open(R + "study.json"))
secs = collections.defaultdict(list)
starts, ends = [], []
for job in study["jobs"]:
    root = job["project"]
    for rid in job["records"]:
        if job["kind"] == "nuclei":
            p = f"{root}/runs/{rid}/result.json"
        else:
            p = f"{root}/runs/{job['model']}/{rid}/a3.09_p-6_normal/result.json"
        r = json.load(open(p))
        assert r["state"] == "complete"
        secs[(job["kind"], job["model"], job["condition"], bool(job.get("diagnostic")))].append(r["seconds"])
        starts.append(r["started"])
        ends.append(r["started"] + r["seconds"])
tot = 0
for k, v in sorted(secs.items()):
    print("RUNTIME", k, "n", len(v), "sum_h", round(sum(v) / 3600, 2), "median_s", round(sorted(v)[len(v) // 2], 1))
    tot += sum(v)
print("total GPU-slot hours", round(tot / 3600, 2), "wall span h", round((max(ends) - min(starts)) / 3600, 2))
import datetime

print(
    "first start", datetime.datetime.fromtimestamp(min(starts)), "last end", datetime.datetime.fromtimestamp(max(ends))
)
# eval call kwargs sample (nuclei and cell)
r = json.load(open(R + "jobs/F2_cpsam_br_00/runs/F2-H-S00/result.json"))
print("H2B eval kwargs", json.dumps(r["eval_calls"][0]["kwargs"]))
r = json.load(open(R + "jobs/F3_cpsam_br_00/runs/cpsam/F3-H-S00/a3.09_p-6_normal/result.json"))
for c in r["eval_calls"]:
    print("CAAX eval", c["role"], json.dumps(c["kwargs"]), c["engine"])
print("boundary_expansion keys", list((r.get("boundary_expansion") or {}).keys())[:10])
# repairs
ap = json.load(open(R + "repairs/applied.json"))
print("repairs applied", ap["state"], len(ap["cases"]), [(c["model"], c["input"]) for c in ap["cases"]])
reg = json.load(open(R + "repairs/F3-H-S10_full_field/registered.json"))
print("registered keys", list(reg.keys()))
print(json.dumps(reg, indent=0)[:1500])
# committed ref objects table equal to F:
import os

c = subprocess.run(
    [
        "git",
        "-C",
        os.environ["FIGREPO"],
        "show",
        os.environ["FIGREF"] + ":data/figure4_ablation_2026-09-23/reference_object_scores.csv.gz",
    ],
    capture_output=True,
    check=True,
).stdout
f = open(R + "tables/reference_object_scores.csv.gz", "rb").read()
print(
    "ref_object_scores committed", hashlib.sha256(c).hexdigest()[:16], "F:", hashlib.sha256(f).hexdigest()[:16], c == f
)
for fig in (2, 3):
    m = json.load(
        open(f"/mnt/f/BFS_figure{fig}_reference_options_20260923/analysis/reference/F{fig}-H-S00/metadata.json")
    )
    print("refcache", fig, json.dumps(m)[:600])
