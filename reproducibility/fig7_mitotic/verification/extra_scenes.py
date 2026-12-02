import os, re
from pathlib import Path
import pandas as pd
F = Path(r"F:\Labelfree_8816_3D_BoundingBox\preprocessed")
masks = {p.name for p in Path(r"E:\bfs_projects\3500008816\segmented\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows").iterdir() if p.is_dir()}
for st in ("Raw_Crop", "BROffsetCorrected_Crop", "BROffsetCorrected_AttenuationCorrected_Crop"):
    names = sorted(p.name for p in (F / st).iterdir() if p.is_dir())
    extra = [n for n in names if n not in masks]
    well = lambda n: re.sub(r"^\d+_", "", n)
    masked_wells = {well(m) for m in masks}
    dup = [n for n in extra if well(n) in masked_wells]
    print(st, "extra", len(extra), "same well as a masked scene (prefix differs):", len(dup), "| non-scene:", [n for n in extra if "3500008816" not in n])
    print("  e.g.", extra[:3], "| files in one:", sorted(os.listdir(F / st / extra[0]))[:6])
s = sorted(masks)[0]
for st in ("Raw_Crop", "BROffsetCorrected_Crop", "BROffsetCorrected_AttenuationCorrected_Crop"):
    print(st, s, sorted(os.listdir(F / st / s)))
print("Denoised", sorted(os.listdir(Path(r"E:\bfs_projects\3500008816\preprocessed\BROffsetCorrected_AttenuationCorrected_Denoised_Crop") / s)))
rep = pd.read_csv(r"F:\Labelfree_8816_3D_BoundingBox\file_list_repaired_116.processed.csv")
print("repaired list:", rep.shape, list(rep.columns)[:8])
print(rep.head(3).to_string()[:900])
