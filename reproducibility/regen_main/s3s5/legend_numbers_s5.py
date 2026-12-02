"""S5 legend numbers (panels A-E) from a boundary_alignment figure3 folder and a boundary_paired folder.

usage: python legend_numbers_s5.py <boundary_alignment .../figure3> <boundary_paired folder>
Validated: the published folders reproduce the published legend (1,739 / 2,921 paired cells; shell CNR 1.24-1.39x the
whole-cell CNR; roughness -0.010..-0.013 low and -0.002..-0.003 high; shared wall about 20 nm). The 190-280 nm human
comparison and the 128 excluded cells are not computed here.
"""

import sys

import pandas as pd

ba, paired = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
o = pd.read_csv(f"{ba}/reference_objects.csv.gz", low_memory=False)
r = o[o.scoring == "restored_image"]
for p in ("high", "low"):
    print(f"paired_{p}", r[(r.power == p) & r.paired][["stack", "gt_label"]].drop_duplicates().shape[0])
# shell CNR over whole-cell CNR: per stack, medians over the paired rows of every model and input
q = r[r.paired]
ratio = q.groupby("stack").local_cnr.median() / q.groupby("stack").local_cnr_whole_cell.median()
print("shell_over_whole_cell_cnr", round(ratio.min(), 4), round(ratio.max(), 4))
s = pd.read_csv(f"{paired}/summary.csv")
for metric in ("roughness", "no_abs_offset_shared_median_um"):
    for p in ("low", "high"):
        v = s[(s.metric == metric) & (s.power == p)].set_index("model").median_stack_delta
        print(metric, p, {k: round(x, 4) for k, x in v.items()}, "range", round(v.max(), 4), round(v.min(), 4))
