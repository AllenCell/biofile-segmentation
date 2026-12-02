"""sha256 and listings of every input behind the Figure 7 classifier tables.

Writes <out>/input_hashes.tsv (one row per hashed file) and <out>/mask_manifest.tsv, and prints a summary.
python input_hashes.py <out_dir>
"""

import hashlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
D = Path(r"D:\classifier annotations_8816_nikon_mitotic")
R = Path(r"D:\8816_features_rerun_20261106")
E = Path(r"E:\bfs_projects\3500008816")
F = Path(r"F:\Labelfree_8816_3D_BoundingBox")
STEMS = [
    "Raw_Crop",
    "BROffsetCorrected_Crop",
    "BROffsetCorrected_AttenuationCorrected_Crop",
    "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
]
files = {
    **{f"features/{s}": D / "features" / f"{s}_features.csv" for s in STEMS},
    **{f"features_filtered/{s}": D / "features" / "intensity_texture" / f"{s}_features.csv" for s in STEMS},
    "features_filtered/feature_verdicts": D / "features" / "intensity_texture" / "feature_verdicts.csv",
    **{f"features_superseded_2026-10/{s}": D / "features" / "old_20261106" / f"{s}_features.csv" for s in STEMS},
    "features_superseded_july_denoise/BROffsetCorrected_AttenuationCorrected_Denoised_Crop": D
    / "features"
    / "denoised_july_20261106"
    / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop_features.csv",
    "annotations/mitotic_annotations_20261106_130659": D / "annotations" / "mitotic_annotations_20261106_130659.csv",
    "annotations/mitotic_annotations_review": D / "annotations" / "mitotic_annotations_review.csv",
    "annotations/mitotic_annotations_20261108_230541": D / "annotations" / "mitotic_annotations_20261108_230541.csv",
    "annotations/sister_candidates_20261106_143310": D / "annotations" / "sister_candidates_20261106_143310.csv",
    "annotations/mitotic_annotations_20261110_150913": D / "annotations" / "mitotic_annotations_20261110_150913.csv",
    "annotations/sister_calls_reviewed_20261109_070504": D
    / "annotations"
    / "sister_review_20261109"
    / "sister_calls_reviewed_20261109_070504.csv",
    "params/features_denoised_nuclei_cell": R / "configs" / "params_denoised_nuclei_cell.csv",
    "params/features_denoised_nuclei_cell_Fdenoised": Path(r"D:\8816_features_rerun_20261107_Fdenoised")
    / "configs"
    / "params_denoised_nuclei_cell.csv",
    "params/features_three_stages_nuclei": R / "configs" / "params_three_stages_nuclei.csv",
    "params/segmentation_closest_20260729_085206": E / "configs" / "old" / "processing_parameters_20260729_085206.csv",
    "params/preprocessing_F_20260808_213726": F / "configs" / "processing_parameters_20260808_213726.csv",
    "file_list/F_preprocessing_run": F / "paths_csv" / "file_list_20260808_213231.csv",
    "file_list/F_repaired": F / "file_paths_20260805_175419_repaired.csv",
    "file_list/F_original": F / "file_paths_20260805_175419.csv",
    "driver/run_features_8816.py": R / "run_features_8816.py",
    "driver/run_features_8816.as_run_20261107.py": R / "run_features_8816.as_run_20261107.py",
}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def stat_row(key, p):
    st = p.stat()
    return key, str(p), st.st_size, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)), sha(p)


t0 = time.time()
with ThreadPoolExecutor(6) as ex:
    rows = list(
        ex.map(lambda kv: stat_row(*kv) if kv[1].exists() else (kv[0], str(kv[1]), "", "", "MISSING"), files.items())
    )
with open(out / "input_hashes.tsv", "w", newline="\n") as f:
    f.write("key\tpath\tsize_bytes\tmtime_local\tsha256\n")
    for r in rows:
        f.write("\t".join(map(str, r)) + "\n")
masks = E / "segmented" / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows"
mask_files = sorted(
    p for d in masks.iterdir() if d.is_dir() and "3500008816" in d.name for p in d.iterdir() if p.is_file()
)
with ThreadPoolExecutor(12) as ex:
    mrows = list(ex.map(lambda p: stat_row(p.parent.name, p), mask_files))
with open(out / "mask_manifest.tsv", "w", newline="\n") as f:
    f.write("scene\tpath\tsize_bytes\tmtime_local\tsha256\n")
    for r in mrows:
        f.write("\t".join(map(str, r)) + "\n")
for r in rows:
    print(f"{r[0]:52} {r[4][:16]}  {r[2]:>12}  {r[3]}")
mt = sorted(r[3] for r in mrows)
print(
    f"\nmasks: {len(mrows)} files in {len({r[0] for r in mrows})} scenes, {sum(r[2] for r in mrows):,} bytes, mtimes {mt[0]} .. {mt[-1]}"
)
print(
    "mask file names per scene:",
    sorted(
        {
            Path(r[1]).name.split("_T0001")[0].rsplit("_", 1)[-1] + "_T0001" + Path(r[1]).name.split("_T0001")[1]
            for r in mrows
        }
    ),
)
print("mask_manifest.tsv sha256", sha(out / "mask_manifest.tsv"), f"({time.time() - t0:.0f}s)")
