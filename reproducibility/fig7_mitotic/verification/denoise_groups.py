"""Were the E: denoised stacks (masks, denoised features) of the 57 offset scenes made from non-subtracted input?

Per scene: per-nucleus mean of the E: and F: denoised C1 stacks inside the E: masks, then the median ratio E/F and
the correlation. F: was denoised in August from black-reference-subtracted input for every scene.
"""

import numpy as np
import pandas as pd
import tifffile

E = r"E:\bfs_projects\3500008816"
F = r"F:\Labelfree_8816_3D_BoundingBox\preprocessed"
st = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
g = pd.read_csv(r"D:\8816_features_rerun_20261106\logs\scene_diffs_BROffsetCorrected_Crop.csv", index_col=0)
rng = np.random.default_rng(0)
pick = {s: list(rng.choice(g.index[g.state == s], 6, replace=False)) for s in ("all", "same")}
rows = []
for state, scenes in pick.items():
    for s in scenes:
        m = tifffile.imread(rf"{E}\segmented\{st}_3d_flows\{s}\{s}_C1_T0001_cp_masks.tif").ravel()
        cnt = np.bincount(m)
        ids = np.nonzero(cnt)[0][1:]
        means = {}
        for root, key in ((rf"{E}\preprocessed\{st}", "E"), (rf"{F}\{st}", "F")):
            img = tifffile.imread(rf"{root}\{s}\{s}_C1_T0001.tif")
            means[key] = np.bincount(m, weights=img.ravel().astype(np.float64))[ids] / cnt[ids]
            dtype = img.dtype
        r = means["E"] / means["F"]
        rows.append({"group": "57 offset scenes" if state == "all" else "other scenes", "scene": s, "dtype": str(dtype),
                     "nuclei": len(ids), "median_E_over_F": np.median(r), "iqr_E_over_F": np.subtract(*np.percentile(r, [75, 25])),
                     "corr": np.corrcoef(means["E"], means["F"])[0, 1]})
        print(rows[-1], flush=True)
t = pd.DataFrame(rows)
print(t.groupby("group")[["median_E_over_F", "iqr_E_over_F", "corr"]].describe().T.round(4).to_string())
