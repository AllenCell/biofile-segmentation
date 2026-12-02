r"""Per-scene breakdown of intensity differences between a rerun table and the original, with input-file dates.

The originals (2026-10-28/31) were moved to features\old_20261106\ when the rerun tables replaced them.

python scene_diffs.py <stage> <out_subdir>
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

st, sub = sys.argv[1], sys.argv[2]
col = f"gpu_int_mean_C1_nuclei_{st}"
cols = ["scene_id", "timepoint", "object_id", col]
new = pd.read_csv(rf"D:\8816_features_rerun_20261106\{sub}\features\{st}_features.csv", usecols=cols)
old = pd.read_csv(rf"D:\classifier annotations_8816_nikon_mitotic\features\old_20261106\{st}_features.csv", usecols=cols)
m = old.merge(new, on=cols[:3], suffixes=("_old", "_new"))
a, b = m[col + "_old"].to_numpy(float), m[col + "_new"].to_numpy(float)
m["rel"] = np.abs(a - b) / np.maximum(np.abs(a), 1e-12)
g = m.groupby("scene_id").rel.agg(n="size", changed=lambda r: int((r > 1e-4).sum()), max="max", median="median")


def stamp(root, s):
    p = Path(root) / st / s / f"{s}_C1_T0001.tif"
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p))) if p.exists() else "missing"


g["F_mtime"] = [stamp(r"F:\Labelfree_8816_3D_BoundingBox\preprocessed", s) for s in g.index]
g["E_mtime"] = [stamp(r"E:\bfs_projects\3500008816\preprocessed", s) for s in g.index]
g["state"] = np.where(g.changed == 0, "same", np.where(g.changed == g.n, "all", "some"))
print(f"{st}: scenes {len(g)}, by state", g.state.value_counts().to_dict())
print("rows in changed scenes", int(g.n[g.state != "same"].sum()), "changed rows", int(g.changed.sum()))
print("\nF mtime by state:\n", g.groupby(["state", g.F_mtime.str[:10]]).size().to_string())
print("\nE mtime by state:\n", g.groupby(["state", g.E_mtime.str[:10]]).size().to_string())
print("\nchanged scenes (first 40):\n", g[g.state != "same"].sort_values("median", ascending=False).head(40).to_string())


def fit(d):
    x, y = d[col + "_old"].to_numpy(float), d[col + "_new"].to_numpy(float)
    slope, icpt = np.polyfit(x, y, 1) if len(x) > 2 else (np.nan, np.nan)
    return pd.Series({"slope": slope, "intercept": icpt, "old_med": np.median(x), "new_med": np.median(y)})


g = g.join(m.groupby("scene_id")[[col + "_old", col + "_new"]].apply(fit))
g["prefixed"] = g.index.str.match(r"^\d+_3500008816")
g.to_csv(rf"D:\8816_features_rerun_20261106\logs\scene_diffs_{st}.csv")
print("\nprefixed name by state:\n", g.groupby(["state", "prefixed"]).size().to_string())
for s in ("all", "same"):
    t = g[g.state == s].F_mtime
    print(s, "F_mtime range", t.min(), "->", t.max())
print("\nfit in changed scenes:\n", g[g.state != "same"][["slope", "intercept", "old_med", "new_med"]].describe().to_string())
