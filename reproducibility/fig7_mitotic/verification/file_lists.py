import pandas as pd
F = r"F:\Labelfree_8816_3D_BoundingBox"
for name in (r"paths_csv\file_list_20260808_213231.csv", "file_paths_20260805_175419.csv", "file_paths_20260805_175419_repaired.csv", "file_list_repaired_116.processed.csv"):
    t = pd.read_csv(rf"{F}\{name}")
    sel = t[t["selected"].astype(str).str.lower().isin(["true", "1"])] if "selected" in t else t
    print(f"{name}: rows {len(t)}, selected {len(sel)}, unique ND2 {t['path'].nunique()}, br_path {t['br_path'].dropna().unique().tolist()[:2]}, channels {t['channels'].astype(str).unique().tolist()[:3]}")
    print("   first path:", t['path'].iloc[0])
p = pd.read_csv(rf"{F}\configs\processing_parameters_20260808_213726.csv")
keys = ["voxel_xy_um", "voxel_z_um", "zatt_method", "zatt_enabled", "crop_enabled", "denoise_enabled", "denoise_model", "denoise_model_type",
        "seg_nuclei_model", "seg_nuclei_method", "seg_cell_model", "bfs_version", "channel_names", "nuclei_channel", "cell_channel"]
print(p[p.iloc[:, 0].isin(keys)].iloc[:, :2].to_string(index=False))
s = pd.read_csv(r"E:\bfs_projects\3500008816\configs\old\processing_parameters_20260729_085206.csv")
print("--- segmentation params 20260729_085206")
print(s[s.iloc[:, 0].astype(str).str.contains("seg_nuclei_model|seg_cell_model|seg_nuclei_method|seg_cell_method|voxel_|denoise_model|bfs_version|seg_nuclei_channel|seg_cell_channel|seg_diameter|seg_output_folder")].iloc[:, :2].to_string(index=False))
