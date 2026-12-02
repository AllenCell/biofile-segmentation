"""Inventory every preprocessing z-stack used by the 8816 feature tables: present, readable shape, same dims as the mask."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import tifffile

E = Path(r"E:\bfs_projects\3500008816")
F = Path(r"F:\Labelfree_8816_3D_BoundingBox\preprocessed")
MASKS = E / "segmented" / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows"
STAGES = {
    "Raw_Crop": F / "Raw_Crop",
    "BROffsetCorrected_Crop": F / "BROffsetCorrected_Crop",
    "BROffsetCorrected_AttenuationCorrected_Crop": F / "BROffsetCorrected_AttenuationCorrected_Crop",
    "Denoised_E": E / "preprocessed" / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
}
scenes = sorted(p.name for p in MASKS.iterdir() if p.is_dir())


def shape(p):
    if not p.exists():
        return "missing"
    try:
        with tifffile.TiffFile(p) as tf:
            return "x".join(map(str, tf.series[0].shape))
    except Exception as e:  # noqa: BLE001
        return f"error:{type(e).__name__}"


def row(s):
    r = {"scene": s, "mask": shape(MASKS / s / f"{s}_C1_T0001_cp_masks.tif"),
         "mask_files": len(os.listdir(MASKS / s))}
    for st, root in STAGES.items():
        d = root / s
        r[f"{st}_files"] = len(os.listdir(d)) if d.exists() else 0
        for c in (0, 1):
            r[f"{st}_C{c}"] = shape(d / f"{s}_C{c}_T0001.tif")
    return r


with ThreadPoolExecutor(16) as ex:
    df = pd.DataFrame(ex.map(row, scenes))
df.to_csv(r"D:\8816_features_rerun_20261106\br_check\stack_inventory.csv", index=False)
print("scenes with masks:", len(df))
for st in STAGES:
    folder = sorted(p.name for p in STAGES[st].iterdir() if p.is_dir())
    print(f"{st}: scene folders {len(folder)}, not in masks {len(set(folder) - set(scenes))}, files per scene {df[f'{st}_files'].value_counts().to_dict()}")
    for c in (0, 1):
        col = df[f"{st}_C{c}"]
        bad = df[col.str.startswith(("missing", "error"))]
        mism = df[~col.str.startswith(("missing", "error")) & (col != df["mask"])]
        print(f"  C{c}: missing/error {len(bad)}, shape != mask {len(mism)}" + (f" e.g. {mism[['scene', 'mask', f'{st}_C{c}']].head(3).values.tolist()}" if len(mism) else ""))
print("mask files per scene", df.mask_files.value_counts().to_dict(), "mask z range", df["mask"].str.split("x").str[0].astype(int).agg(["min", "max"]).tolist())
