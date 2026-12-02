"""Does BFS #893 (exact 3-D GPU ConvexArea, Solidity, FilledArea) reach Figure 1C's classification? CPU, read-only.

    CUDA_VISIBLE_DEVICES= python -B features_893_check.py <features CSV> <classifier .pkl>

#893 (398230989, 2026-11-06) says the 3-D GPU size/shape path wrote the bounding-box volume as ConvexArea, so
Solidity was a copy of Extent. This prints:
1. for the published feature table, how many objects have cp_Solidity equal to cp_Extent (the pre-#893 signature),
   per compartment the classifier reads;
2. which of the classifier's input features are the three #893 corrected (ConvexArea, Solidity, FilledArea).
If both are non-zero, a run on a BFS that contains #893 feeds the published classifier different values for those
inputs, so its phenotype predictions can change even on identical masks. Needs pandas, joblib and scikit-learn.
"""

import sys

import joblib
import numpy as np
import pandas as pd

features_csv, model_pkl = sys.argv[1:3]
pairs = [("cp_Solidity_C1_nuclei", "cp_Extent_C1_nuclei"), ("cp_Solidity_C0_cell", "cp_Extent_C0_cell")]
table = pd.read_csv(features_csv, usecols=[c for pair in pairs for c in pair])
print(f"{features_csv}: {len(table)} rows")
for solidity, extent in pairs:
    a, b = table[solidity].to_numpy(float), table[extent].to_numpy(float)
    ok = np.isfinite(a) & np.isfinite(b)
    print(
        f"  {solidity} == {extent} on {int((a[ok] == b[ok]).sum())} of {int(ok.sum())} objects "
        f"(median solidity {np.median(a[ok]):.4f})"
    )
names = joblib.load(model_pkl)["feature_names"]
hit = sorted(n for n in names if any(k in n for k in ("ConvexArea", "Solidity", "FilledArea")))
print(f"{model_pkl}: {len(names)} input features; {len(hit)} are columns #893 changed: {hit}")
