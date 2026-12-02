"""S3 legend numbers from a boundary_alignment figure2 folder (curves.csv, summary.csv, reference_objects.csv.gz).
usage: python s3_legend_numbers.py <folder>   (validated: the published folder reproduces the published legend)"""
import sys
import pandas as pd
b = sys.argv[1].rstrip("/") + "/"
s = pd.read_csv(b + "summary.csv"); c = pd.read_csv(b + "curves.csv"); o = pd.read_csv(b + "reference_objects.csv.gz", low_memory=False)
r = o[o.scoring == "restored_image"]
out = {}
for p in ("high", "low"):
    out[f"paired_{p}"] = r[(r.power == p) & r.paired][["stack", "gt_label"]].drop_duplicates().shape[0]
sc = c[(c.scoring == "restored_image") & (c.row == "signed_offset_vs_local_cnr") & c.model.isin(["cpdino", "cpdino-vitb", "cpsam", "cpsam_v2"])]
med = sc.groupby(["power", "condition", "x"]).y.median().reset_index()
for p in ("high", "low"):
    for cond in ("raw", "preprocessed"):
        m = med[(med.power == p) & (med.condition == cond)].set_index("x").y
        out[f"signed_{p}_{cond}"] = {x: round(v, 3) for x, v in m.items()}
low = med[med.power == "low"].y
out["signed_low_range"] = (round(low.min(), 3), round(low.max(), 3))
# SA:V and lateral offset: median over the paired objects of all four models pooled (restored-image scoring)
pr = r[r.paired]
for col in ("sa_v_ratio", "no_abs_offset_lateral_median_um"):
    out[col] = pr.groupby(["power", "condition"])[col].median().round(3).to_dict()
e = r[r.paired & r.edge_fraction_of_ceiling.notna()]
out["edge_fraction_of_ceiling_median"] = e.groupby(["power", "condition"]).edge_fraction_of_ceiling.median().round(3).to_dict()
for k, v in out.items():
    print(k, v)
