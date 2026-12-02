"""Write-time range of each stage's T0001 stacks for the 263 segmented scenes (which run made which stage)."""

import os
import time
from pathlib import Path

E = Path(r"E:\bfs_projects\3500008816")
F = Path(r"F:\Labelfree_8816_3D_BoundingBox\preprocessed")
masks = E / "segmented" / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows"
scenes = sorted(p.name for p in masks.iterdir() if p.is_dir() and "3500008816" in p.name)
roots = {
    "Raw_Crop (F:)": F / "Raw_Crop",
    "BROffsetCorrected_Crop (F:)": F / "BROffsetCorrected_Crop",
    "BROffsetCorrected_AttenuationCorrected_Crop (F:)": F / "BROffsetCorrected_AttenuationCorrected_Crop",
    "BROffsetCorrected_AttenuationCorrected_Denoised_Crop (E:)": E / "preprocessed" / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
    "BROffsetCorrected_AttenuationCorrected_Denoised_Crop (F:)": F / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
    "masks 3d_flows (E:)": masks,
}
fmt = lambda t: time.strftime("%Y-%m-%d %H:%M", time.localtime(t))
for name, root in roots.items():
    ts = []
    for s in scenes:
        for c in (0, 1):
            p = root / s / (f"{s}_C{c}_T0001_cp_masks.tif" if "masks" in name else f"{s}_C{c}_T0001.tif")
            if p.exists():
                ts.append(os.path.getmtime(p))
    print(f"{name:60} files {len(ts):4}  written {fmt(min(ts))} .. {fmt(max(ts))}")
