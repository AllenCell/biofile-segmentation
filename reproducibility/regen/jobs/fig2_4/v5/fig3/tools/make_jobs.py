"""Write the Figure 3 republish case list (tools/cases.jsonl) and the scheduler's job list (jobs/fig3.jobs).

One case per published Figure 3 mask set: 4 cell models x raw/restored x 50 scenes = 400 (the 50 restored-cpdino
masks are also the scoring references, so the references are among them; the historical cpdinoGT masks that only
choose the image-panel crop are fixed inputs, not regenerated). Source of the 400: the previous agents' manifest
D:/BFS_repro_main_20261027/fig3/manifest.csv (built from bfs-paper-figures PR #8 head 958e372ae source_masks.json).

Every case sets seg_roi_extend_dim_edges=False (#857: the pre-#825 ROI box); F3-L-S14/F3-L-S24 also set
seg_roi_enable=false (study.json validated_replacements, as published). Everything else is the pinned CSV.

Priority (lower runs first): Figure 3 is 100-199. CPSAM (the model drawn in Figure 3E/F, the companion and S4 page 1)
raw+restored first, then the restored-cpdino reference (needed to score anything), then cpsam_v2, cpdino raw,
cpdino-vitb. Within a priority the S00 scenes (the image panels) are listed first.

est_minutes: published seconds x RATE + OVERHEAD_S (process start, two TensorRT plan loads), rounded up. For the
16 z-smoothing-study cases the published seconds are not comparable (median ~55 s), so the median of the same
model/input/power among the 368 jobs is used. est_gpu_gb: measured on the validation case (see README).
usage: python3 make_jobs.py [--rate R] [--overhead-s S] [--gpu-gb G]
"""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

FIG = Path("/mnt/d/BFS_repro_main_20261027/republish_v5/fig3")
MANIFEST = Path("/mnt/d/BFS_repro_main_20261027/fig3/manifest.csv")
PREDICT = Path("/mnt/d/BFS_repro_main_20261027/fig3/predict_roi.csv")
PINNED = "/mnt/d/BFS_tracking_figure/paper_params/fig3/F3_{model}_{input}_cellpose.csv"
NO_ROI = {"F3-L-S14", "F3-L-S24"}
PRIORITY = {
    ("cpsam", "restored"): 100,
    ("cpsam", "raw"): 101,
    ("cpdino", "restored"): 102,  # the scoring reference
    ("cpsam_v2", "restored"): 103,
    ("cpsam_v2", "raw"): 104,
    ("cpdino", "raw"): 105,
    ("cpdino-vitb", "restored"): 106,
    ("cpdino-vitb", "raw"): 107,
}
COMMAND = "[ -e {done} ] || bash /mnt/d/BFS_repro_main_20261027/republish_v5/fig3/tools/run_case.sh {case}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rate", type=float, default=1.5)
    p.add_argument("--overhead-s", type=float, default=90)
    p.add_argument("--gpu-gb", type=float, default=12)
    a = p.parse_args()
    rows = list(csv.DictReader(MANIFEST.open()))
    assert len(rows) == 400 and len({r["case"] for r in rows}) == 400
    boxes = {(r["record"], r["input"]): r for r in csv.DictReader(PREDICT.open())}
    seconds = {}
    for r in rows:
        seconds[r["case"]] = json.loads((Path(r["published_dir"]) / "result.json").read_text())["seconds"]
    group = defaultdict(list)
    for r in rows:
        if r["source"] != "zsmoothing":
            group[(r["model"], r["input"], r["record"][3])].append(seconds[r["case"]])
    cases, jobs = [], []
    for r in rows:
        key = (r["record"], r["input"])
        auto_roi = r["record"] not in NO_ROI
        assert auto_roi == (key in boxes), key
        s = (
            seconds[r["case"]]
            if r["source"] != "zsmoothing"
            else statistics.median(group[(r["model"], r["input"], r["record"][3])])
        )
        est = math.ceil((s * a.rate + a.overhead_s) / 60)
        out = FIG / r["case"]
        c = {
            "case": r["case"],
            "record": r["record"],
            "model": r["model"],
            "input": r["input"],
            "params": PINNED.format(model=r["model"], input=r["input"]),
            "set": {"seg_roi_extend_dim_edges": "False", **({} if auto_roi else {"seg_roi_enable": "false"})},
            "out": str(out),
            "published_dir": r["published_dir"],
            "published_cell_sha256": r["published_cell_sha256"],
            "published_source": r["source"],
            "is_reference": r["is_reference"] == "True",
            "published_roi": json.loads(boxes[key]["published_roi"]) if auto_roi else None,
            "main_roi": json.loads(boxes[key]["main_roi"]) if auto_roi else None,
            "roi_changed_by_825": (boxes[key]["changed"] == "True") if auto_roi else None,
            "published_seconds": seconds[r["case"]],
            "est_minutes": est,
            "est_gpu_gb": a.gpu_gb,
        }
        cases.append(c)
    order = lambda c: (PRIORITY[(c["model"], c["input"])], not c["record"].endswith("S00"), c["record"])  # noqa: E731
    cases.sort(key=order)
    with (FIG / "tools" / "cases.jsonl").open("w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    jobs_path = Path("/mnt/d/BFS_repro_main_20261027/republish_v5/jobs/fig3.jobs")
    jobs_path.parent.mkdir(parents=True, exist_ok=True)
    with jobs_path.open("w") as f:
        f.write("priority\tcase_id\tmodel\tinput\test_minutes\test_gpu_gb\tdone_file\tcommand\n")
        for c in cases:
            done = f"{c['out']}/DONE"
            f.write(
                "\t".join(
                    [
                        str(PRIORITY[(c["model"], c["input"])]),
                        c["case"],
                        c["model"],
                        c["input"],
                        str(c["est_minutes"]),
                        f"{c['est_gpu_gb']:g}",
                        done,
                        COMMAND.format(done=done, case=c["case"]),
                    ]
                )
                + "\n"
            )
    total = sum(c["est_minutes"] for c in cases)
    print(f"{len(cases)} jobs, {total} est GPU-minutes ({total / 60:.1f} h); wrote {jobs_path}")
    for prio in sorted(set(PRIORITY.values())):
        g = [c for c in cases if PRIORITY[(c["model"], c["input"])] == prio]
        print(prio, g[0]["model"], g[0]["input"], len(g), sum(c["est_minutes"] for c in g))


if __name__ == "__main__":
    main()
