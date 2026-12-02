"""Raw minus black-reference intensity per scene, from the per-scene tables scene_diffs.py writes.

For each scene: median nuclear C1 mean in the raw table minus the same in the old (2026-10-31) and the new
(2026-11-06) black-reference tables, split by whether the scene's black-reference intensities changed.
python raw_minus_br.py <runs_dir>
"""

import sys
from pathlib import Path

import pandas as pd

d = Path(sys.argv[1])
raw = pd.read_csv(d / "scene_diffs_Raw_Crop.csv", index_col=0)
br = pd.read_csv(d / "scene_diffs_BROffsetCorrected_Crop.csv", index_col=0)
j = raw[["new_med"]].rename(columns={"new_med": "raw_med"}).join(br[["state", "old_med", "new_med"]])
j["raw_minus_old_br"] = j.raw_med - j.old_med
j["raw_minus_new_br"] = j.raw_med - j.new_med
print(j.groupby("state")[["raw_minus_old_br", "raw_minus_new_br"]].describe().T.round(2).to_string())
