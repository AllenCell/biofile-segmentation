"""Which scenes supplied training slices to the Figure 2 (H2B nuclei) and Figure 3 (CAAX cell) models.

Table S1's `training` column says "23 high-irradiance nuclear volumes supplied training slices" on
every row. This lists the volumes named in each training_set.csv. Usage:  python3 -I <this file>
"""

import csv
import re

SETS = {
    "Figure 2 H2B nuclei (H2B_3D_compare_models_200_epoch/_full)":
        "/mnt/f/Project_3.13_single tp_25%_488_40.6%_640/Training/"
        "BROffsetCorrected_AttenuationCorrected_Denoised_Crop_nuclei_FineTunedModel/training/"
        "H2B_3D_compare_models_200_epoch/_full/training_set.csv",
    "Figure 3 CAAX cells (CAAX_cell_3D_compare_cpdino)":
        "/mnt/f/CAAX_FineTuning/training/training/CAAX_cell_3D_compare_cpdino/training_set.csv",
    "Figure 3 CAAX cells (CAAX_cell_3D_compare_cpsam)":
        "/mnt/f/CAAX_FineTuning/training/training/CAAX_cell_3D_compare_cpsam/training_set.csv",
}
for name, path in SETS.items():
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    vols = sorted({r["volume"] for r in rows if r.get("split", "train") == "train"})
    scenes = sorted({m.group(1) for v in vols if (m := re.search(r"_S(\d+)(?:_C|$)", v))}, key=int)
    print(f"{name}: {len(rows)} rows, {len(vols)} training volumes")
    print(f"  scenes: {' '.join('S' + s for s in scenes)}")
    print(f"  example volume: {vols[0]}")
