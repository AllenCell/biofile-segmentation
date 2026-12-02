"""Does a file list's crop box reproduce the archived stage-image shapes? (read-only; needs tifffile)

For every row (scene) of the file list: read the shape of each archived stage image (header only) and
compare it with (crop_z_max - crop_z_min, crop_y_max - crop_y_min, crop_x_max - crop_x_min). Rows with
empty crop columns are reported as "no crop in list" (the run cropped automatically).

usage: python -I crop_vs_stages.py <project>/preprocessed <file stem> <channel> <file list csv>
"""

import csv
import sys

import tifffile

STAGES = (
    "Raw_Crop",
    "BROffsetCorrected_Crop",
    "BROffsetCorrected_AttenuationCorrected_Crop",
    "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
)
pre, stem, ch, flist = sys.argv[1:5]
rows = list(csv.DictReader(open(flist, encoding="utf-8-sig", newline="")))
n_equal_stages = n_crop_ok = n_no_crop = 0
for r in rows:
    s = int(float(r["scene_index"]))
    scene = f"{stem}_S{s}"
    shapes = []
    for st in STAGES:
        with tifffile.TiffFile(f"{pre}/{st}/{scene}/{scene}_C{ch}_T0001.tif") as t:
            shapes.append(tuple(t.series[0].shape))
    same = len(set(shapes)) == 1
    n_equal_stages += same
    c = [r.get(f"crop_{a}_{m}", "") for a in "zyx" for m in ("min", "max")]
    if any(v == "" for v in c):
        n_no_crop += 1
        verdict = "no crop in list"
    else:
        z0, z1, y0, y1, x0, x1 = (int(float(v)) for v in c)
        ok = shapes[0] == (z1 - z0, y1 - y0, x1 - x0)
        n_crop_ok += ok
        verdict = f"crop {z0}-{z1}/{y0}-{y1}/{x0}-{x1} {'MATCHES' if ok else 'DIFFERS'}"
    print(f"S{s:<2d} shapes {'equal across 4 stages' if same else shapes} {shapes[0]}  {verdict}")
print(
    f"{len(rows)} rows: stage shapes equal in {n_equal_stages}; file-list crop reproduces the shape in "
    f"{n_crop_ok}; no crop in list {n_no_crop}"
)
