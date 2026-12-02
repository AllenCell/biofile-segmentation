"""Tie each Figure 4 stage image to the BFS preprocessing run that wrote it (read-only, CPU).

For one source project: read every preprocessing record in
performance_reports/provenance_run/<file stem>/provenance_run_*.json, and for each of the 25 scenes
and four stage folders (raw, br, br_atten, restored; the channel Figure 4 reads) find the run whose
[started_at, completed_at] window contains the image's mtime and whose scenes include it. Then
compare every run log's 'Extra Parameters from CSV' block with each other and with a candidate
project CSV.

usage: python -I prep_runs.py <project root> <file stem> <channel> [candidate csv] [record folder]
(record folder: the provenance_run / ProcessingLogs subfolder; default <file stem>)
"""

import collections
import csv
import datetime as dt
import glob
import json
import os
import sys

root, stem, channel = sys.argv[1:4]
candidate = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] else None
records = sys.argv[5] if len(sys.argv) > 5 else stem
STAGES = {
    "raw": "Raw_Crop",
    "br": "BROffsetCorrected_Crop",
    "br_atten": "BROffsetCorrected_AttenuationCorrected_Crop",
    "restored": "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
}
runs = []
for path in sorted(glob.glob(f"{root}/performance_reports/provenance_run/{records}/provenance_run_*.json")):
    r = json.load(open(path))
    if r.get("stage") != "preprocess":
        continue
    p = r["request_params"]
    runs.append(
        dict(
            id=r["run_id"],
            scenes=set(range(25)) if p["scenes"] is None else set(p["scenes"]),  # None = every scene of a file-list run
            t0=dt.datetime.fromisoformat(r["started_at"]).timestamp(),
            t1=dt.datetime.fromisoformat(r["completed_at"]).timestamp(),
            stages=tuple(r["summary_metrics"].get("stages_run", [])),
            success=r["success"],
            settings=dict(
                bfs2_version=r["bfs2_version"],
                git_commit=r["git_commit"],
                platform=r["platform"],
                hostname=r["hostname"],
                gpu=r["gpu_name"],
                python=r["python_version"].split()[0],
                input=p.get("input_path"),
                channels=p.get("channels"),
                black_reference_mode=p.get("black_reference_mode"),
                black_reference_path=p.get("black_reference_path"),
                black_reference_offset=p.get("black_reference_offset"),
                z_attenuation_method=p.get("z_attenuation_method"),
                denoise_model=p.get("denoise_model"),
                crop_percentage=p.get("crop_percentage"),
            ),
        )
    )
print("preprocessing runs", len(runs))
for r in runs:
    print(
        "RUN",
        r["id"],
        "success",
        r["success"],
        "scenes",
        len(r["scenes"]),
        "stages",
        r["stages"],
        dt.datetime.fromtimestamp(r["t0"]).strftime("%F %T"),
        "->",
        dt.datetime.fromtimestamp(r["t1"]).strftime("%T"),
    )
groups = collections.Counter(json.dumps(r["settings"], sort_keys=True) for r in runs)
for g, n in groups.items():
    print("SETTINGS shared by", n, "runs:", g)
matched = collections.Counter()
unmatched = []
for s in range(25):
    scene = f"{stem}_S{s}"
    for st, folder in STAGES.items():
        img = f"{root}/preprocessed/{folder}/{scene}/{scene}_C{channel}_T0001.tif"
        m = os.stat(img).st_mtime
        hits = [r for r in runs if s in r["scenes"] and r["t0"] - 1 <= m <= r["t1"] + 1]
        if len(hits) == 1:
            matched[(st, hits[0]["id"])] += 1
        else:
            unmatched.append((s, st, dt.datetime.fromtimestamp(m).strftime("%F %T"), len(hits)))
for (st, rid), n in sorted(matched.items()):
    print("MATCH", st, rid, n)
print(f"stage images matched to exactly one run window: {sum(matched.values())}/100")
for u in unmatched:
    print("UNMATCHED scene, stage, mtime, n_runs:", u)


def extra_params(log):
    out, on = {}, False
    for line in open(log, encoding="utf-8", errors="replace"):
        if line.startswith("--- Extra Parameters"):
            on = True
            continue
        if on and line.startswith("---"):
            break
        if on and " = " in line:
            k, v = line.rstrip("\n").split(" = ", 1)
            out[k] = v
    return out


logs = sorted(glob.glob(f"{root}/performance_reports/ProcessingLogs/{records}/preprocessing_*.log"))
blocks = [extra_params(x) for x in logs]
print("preprocessing logs", len(logs), "extra-parameter counts", sorted({len(b) for b in blocks}))
keys = set().union(*blocks) if blocks else set()
varying = {k: sorted({b.get(k, "<absent>") for b in blocks}) for k in sorted(keys)}
varying = {k: v for k, v in varying.items() if len(v) > 1}
print("keys that vary between logs:", {k: (v if len(v) <= 4 else f"{len(v)} values") for k, v in varying.items()})
if candidate and blocks:
    with open(candidate, encoding="utf-8-sig", newline="") as f:
        cand = {r["Parameter"]: r["Value"] for r in csv.DictReader(f)}
    extra = blocks[0]
    shared = [k for k in extra if k in cand]
    diff = {k: (extra[k], cand[k]) for k in shared if extra[k].strip().lower() != cand[k].strip().lower()}
    print(
        "candidate",
        os.path.basename(candidate),
        "rows",
        len(cand),
        "shared with log",
        len(shared),
        "only in log",
        sorted(set(extra) - set(cand)),
        "only in csv",
        sorted(set(cand) - set(extra))[:10],
    )
    print("differing shared keys", len(diff))
    for k, v in diff.items():
        print("   DIFF", k, v)
