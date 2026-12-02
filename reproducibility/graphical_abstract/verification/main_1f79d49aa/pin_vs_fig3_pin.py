"""Diff the abstract's version-18 case CSV with the Figure 3 pin the version-21 labels were made from (stdlib).

usage (from reproducibility/): python3 -I graphical_abstract/verification/main_1f79d49aa/pin_vs_fig3_pin.py
"""

import csv

ga = "graphical_abstract/paper_params/z_smoothing_F3-L-S00_cpsam_restored_processing_parameters.csv"
pin = "fig3_caax/paper_params/segmentation/F3_cpsam_restored_cellpose.csv"
a, b = ({r[0]: r[1] for r in list(csv.reader(open(f, encoding="utf-8")))[1:] if r} for f in (ga, pin))
print(f"{ga}: {len(a)} rows; {pin}: {len(b)} rows")
print("only in the abstract's CSV:", sorted(set(a) - set(b)))
print("only in the Figure 3 pin:", {k: b[k] for k in sorted(set(b) - set(a))})
print("different values:", {k: (a[k], b[k]) for k in sorted(set(a) & set(b)) if a[k] != b[k]})
