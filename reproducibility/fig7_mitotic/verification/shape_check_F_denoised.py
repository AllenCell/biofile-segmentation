from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tifffile
M = Path(r"E:\bfs_projects\3500008816\segmented\BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows")
F = Path(r"F:\Labelfree_8816_3D_BoundingBox\preprocessed\BROffsetCorrected_AttenuationCorrected_Denoised_Crop")
scenes = sorted(p.name for p in M.iterdir() if p.is_dir() and "3500008816" in p.name)
def shp(p):
    with tifffile.TiffFile(p) as t:
        return t.series[0].shape, t.pages[0].dtype
def row(s):
    m = shp(M / s / f"{s}_C1_T0001_cp_masks.tif")[0]
    return s, m, [shp(F / s / f"{s}_C{c}_T0001.tif") for c in (0, 1)]
with ThreadPoolExecutor(16) as ex:
    rows = list(ex.map(row, scenes))
bad = [r for r in rows if any(x[0] != r[1] for x in r[2])]
print("F: denoised scenes", len(rows), "shape != mask", len(bad), "dtypes", {str(x[1]) for r in rows for x in r[2]})
