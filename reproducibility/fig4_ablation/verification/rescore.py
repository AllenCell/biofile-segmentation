"""Re-score a sample of Figure 4 cases from the archived masks with the branch's own scorer functions."""

import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

# FIGREPO / FIGREF: the bfs-paper-figures checkout and commit to read (see make_workspace.sh).
BR = os.environ["FIGREF"]
code = subprocess.run(
    ["git", "-C", os.environ["FIGREPO"], "show", f"{BR}:scripts/score_matched_benchmark.py"],
    capture_output=True,
    check=True,
    text=True,
).stdout
open("score_matched_benchmark_branch.py", "w").write(code)
sys.path.insert(0, ".")
import score_matched_benchmark_branch as smb  # noqa: E402

s = pd.read_csv("src/data_figure4_ablation_2026-09-23_stack_scores.csv")
ap = pd.read_csv("src/data_figure4_ablation_2026-09-23_ap_per_stack.csv")
cases = [
    (st, m, i)
    for st in ("F2-L-S21", "F3-L-S00", "F2-H-S24", "F3-H-S00")
    for m in ("cpsam", "cpdino")
    for i in ("raw", "br", "br_atten")
] + [("F3-H-S10", "cpsam", "br_atten"), ("F3-H-S10", "cpdino", "restored"), ("F2-H-S21", "cpsam", "br")]
rows = []
for st, m, i in cases:
    t = time.time()
    r = s[(s["stack"] == st) & (s.model == m) & (s.input == i)].iloc[0]
    ref, pred = smb.read(r.reference_path), smb.read(r.prediction_path)
    rids, pids = smb.keep_ids(ref), smb.keep_ids(pred)
    iou, _, _ = smb.iou_matrix(ref, pred, rids, pids)
    scores = smb.ap_scores(iou)
    best = iou.max(1) if len(pids) else np.zeros(len(rids))
    pub = ap[(ap["stack"] == st) & (ap.model == m) & (ap.input == i)].sort_values("iou_threshold")
    mine = np.array([x["ap"] for x in scores])
    exact = all(
        int(x[k]) == int(y)
        for x, (_, row) in zip(scores, pub.iterrows())
        for k, y in (("tp", row.tp), ("fp", row.fp), ("fn", row.fn))
    )
    rows.append(
        dict(
            stack=st,
            model=m,
            input=i,
            n_ref=len(rids),
            n_ref_pub=int(r.n_reference),
            n_pred=len(pids),
            n_pred_pub=int(r.n_prediction_scored),
            ap50=mine[0],
            ap50_pub=r.ap50,
            mean_best_iou=float(best.mean()),
            mean_best_iou_pub=r.mean_best_iou,
            tp_fp_fn_identical_all_thresholds=exact,
            max_abs_diff=float(np.abs(mine - pub.ap.to_numpy()).max()),
            sec=round(time.time() - t, 1),
        )
    )
    print(st, m, i, rows[-1]["tp_fp_fn_identical_all_thresholds"], rows[-1]["max_abs_diff"], flush=True)
pd.DataFrame(rows).to_csv("rescore_sample.csv", index=False)
print(
    "ALL EXACT",
    all(
        x["tp_fp_fn_identical_all_thresholds"]
        and x["n_ref"] == x["n_ref_pub"]
        and x["n_pred"] == x["n_pred_pub"]
        and abs(x["mean_best_iou"] - x["mean_best_iou_pub"]) < 1e-15
        and x["max_abs_diff"] < 1e-15
        for x in rows
    ),
)
