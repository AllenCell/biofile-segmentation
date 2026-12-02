r"""Per scene: how far the denoised-stage table measured on F:'s denoise moves from the one measured on the July denoise.

For a few representative columns, the ratio new/old per object, then per scene its median and interquartile range;
summarised for the 57 offset scenes and the other 206, followed by every other scene whose IQR passes 1%.
The July-denoise table was moved to features\denoised_july_20261106\ when the F: table replaced it.
"""

from pathlib import Path

import numpy as np
import pandas as pd

P = r"D:\classifier annotations_8816_nikon_mitotic\features"
st = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
key = ["scene_id", "timepoint", "object_id"]
cols = [f"gpu_int_mean_{c}_{st}" for c in ("C0_nuclei", "C1_nuclei", "C0_cell", "C1_cell")]
cols += [
    f"cp_{f}_{c}"
    for f in ("Intensity_MaxIntensity", "AngularSecondMoment_3_00_64")
    for c in ("C0_nuclei", "C1_nuclei", "C0_cell", "C1_cell")
]
new = pd.read_csv(rf"{P}\{st}_features.csv", usecols=key + cols)
old = pd.read_csv(rf"{P}\denoised_july_20261106\{st}_features.csv", usecols=key + cols)
m = old.merge(new, on=key, suffixes=("_old", "_new"))
scenes = pd.read_csv(Path(__file__).parent / "runs" / "scene_diffs_BROffsetCorrected_Crop.csv", index_col=0)
offset = set(scenes.index[scenes.state == "all"])
print(f"objects {len(m)}, scenes {m.scene_id.nunique()}, offset scenes {len(offset)}")

iqr = {}
summary = []
for c in cols:
    r = m[c + "_new"] / m[c + "_old"].replace(0, np.nan)
    g = r.groupby(m.scene_id).agg(median="median", iqr=lambda x: np.subtract(*np.nanpercentile(x, [75, 25])))
    iqr[c.replace(f"_{st}", "")] = g.iqr
    g["group"] = np.where(g.index.isin(offset), "57 offset", "other 206")
    s = g.groupby("group").agg(
        median_of_median=("median", "median"),
        p05=("median", lambda x: x.quantile(0.05)),
        p95=("median", lambda x: x.quantile(0.95)),
        median_iqr=("iqr", "median"),
        max_iqr=("iqr", "max"),
    )
    s.insert(0, "column", c.replace(f"_{st}", ""))
    summary.append(s)
pd.set_option("display.width", 250)
print("\nper-scene ratio new/old (median over objects), and its IQR:\n", pd.concat(summary).round(4).to_string())

t = pd.DataFrame(iqr)
other = t[~t.index.isin(offset)]
big = other[(other > 0.01).any(axis=1)]
print(f"\nother scenes with an IQR above 1% in any column: {len(big)} of {len(other)}")
print(big.round(4).to_string())
