"""Re-score the restored-CPSAM column drawn in Figure 4G/H, the enlarged companion and Figure S6.

rescore.py already covers raw/br/br_atten of the four shown scenes; this adds the fourth stage
(restored) of the four shown scenes with the same scorer, read from FIGREPO at FIGREF.
Run from a workspace built by make_workspace.sh: verification/run.sh rescore_shown_restored.py
"""

import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

code = subprocess.run(
    ["git", "-C", os.environ["FIGREPO"], "show", f"{os.environ['FIGREF']}:scripts/score_matched_benchmark.py"],
    capture_output=True,
    check=True,
    text=True,
).stdout
open("score_matched_benchmark_branch.py", "w").write(code)
sys.path.insert(0, ".")
import score_matched_benchmark_branch as smb  # noqa: E402

s = pd.read_csv("src/data_figure4_ablation_2026-09-23_stack_scores.csv")
ap = pd.read_csv("src/data_figure4_ablation_2026-09-23_ap_per_stack.csv")
rows = []
for st in ("F2-H-S24", "F2-L-S21", "F3-H-S00", "F3-L-S00"):
    t = time.time()
    r = s[(s["stack"] == st) & (s.model == "cpsam") & (s.input == "restored")].iloc[0]
    ref, pred = smb.read(r.reference_path), smb.read(r.prediction_path)
    rids, pids = smb.keep_ids(ref), smb.keep_ids(pred)
    iou, _, _ = smb.iou_matrix(ref, pred, rids, pids)
    scores = smb.ap_scores(iou)
    pub = ap[(ap["stack"] == st) & (ap.model == "cpsam") & (ap.input == "restored")].sort_values("iou_threshold")
    exact = all(
        int(x[k]) == int(y)
        for x, (_, row) in zip(scores, pub.iterrows())
        for k, y in (("tp", row.tp), ("fp", row.fp), ("fn", row.fn))
    )
    mine = np.array([x["ap"] for x in scores])
    rows.append(
        dict(
            stack=st,
            model="cpsam",
            input="restored",
            n_ref=len(rids),
            n_ref_pub=int(r.n_reference),
            n_pred=len(pids),
            n_pred_pub=int(r.n_prediction_scored),
            ap50=mine[0],
            ap50_pub=r.ap50,
            tp_fp_fn_identical_all_thresholds=exact,
            max_abs_diff=float(np.abs(mine - pub.ap.to_numpy()).max()),
            sec=round(time.time() - t, 1),
        )
    )
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("rescore_shown_restored.csv", index=False)
print(
    "ALL EXACT",
    all(
        x["tp_fp_fn_identical_all_thresholds"]
        and x["n_ref"] == x["n_ref_pub"]
        and x["n_pred"] == x["n_pred_pub"]
        and x["max_abs_diff"] < 1e-15
        for x in rows
    ),
)
