r"""Confirm the non-shape 'changes' are artefacts: NeighborLabelIDs as sets (NaN == NaN), Zernike as absolute differences.

The originals (2026-10-28/31) were moved to features\old_20261106\ when the rerun tables replaced them.

python check_neighbors_zernike.py <stage> <out_subdir>
"""

import sys

import numpy as np
import pandas as pd

st, sub = sys.argv[1], sys.argv[2]
K = ["scene_id", "timepoint", "object_id"]
new_path = rf"D:\8816_features_rerun_20261106\{sub}\features\{st}_features.csv"
header = pd.read_csv(new_path, nrows=0).columns
cols = K + [c for c in header if c.startswith(("cp_NeighborLabelIDs_", "cp_Zernike_1_1_", "cp_Zernike_3_3_", "cp_Zernike_5_5_", "cp_Zernike_9_9_"))]
new = pd.read_csv(new_path, usecols=cols)
old = pd.read_csv(rf"D:\classifier annotations_8816_nikon_mitotic\features\old_20261106\{st}_features.csv", usecols=cols)
m = old.merge(new, on=K, suffixes=("_old", "_new"))


def norm(v):
    return tuple(sorted(str(v).replace(";", ",").split(","))) if pd.notna(v) and str(v) != "" else ()


for c in [c for c in cols if c.startswith("cp_NeighborLabelIDs_")]:
    a, b = m[c + "_old"].map(norm), m[c + "_new"].map(norm)
    both_nan = int((m[c + "_old"].isna() & m[c + "_new"].isna()).sum())
    print(f"{c}: set differs in {int((a != b).sum())} rows; both NaN in {both_nan}")
for c in [c for c in cols if c.startswith("cp_Zernike_")]:
    a, b = m[c + "_old"].to_numpy(float), m[c + "_new"].to_numpy(float)
    d = np.abs(a - b)
    print(f"{c}: max abs diff {np.nanmax(d):.2e}, median |value| {np.nanmedian(np.abs(a)):.2e}")
