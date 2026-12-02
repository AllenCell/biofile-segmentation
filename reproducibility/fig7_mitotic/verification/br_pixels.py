"""Is BROffsetCorrected = Raw - black-reference IMAGE, or Raw - constant? Pixel-level check on a few scenes."""

import numpy as np
import tifffile

F = r"F:\Labelfree_8816_3D_BoundingBox\preprocessed"
for s in ("284_3500008816_20260624_F3_284_S0", "3500008816_20260624_B4_20_S0", "3500008816_20260624_C10_98_S0"):
    for c in (0, 1):
        raw = tifffile.imread(rf"{F}\Raw_Crop\{s}\{s}_C{c}_T0001.tif").astype(np.int32)
        br = tifffile.imread(rf"{F}\BROffsetCorrected_Crop\{s}\{s}_C{c}_T0001.tif").astype(np.int32)
        d = raw - br
        ok = br > 0  # pixels not clipped at zero
        dz = d[:, ok.all(0)] if raw.ndim == 3 else d[ok]
        per_pixel_std_over_z = dz.std(0).max() if raw.ndim == 3 else np.nan
        u, n = np.unique(d[ok], return_counts=True)
        top = ", ".join(f"{a}:{b / ok.sum():.3f}" for a, b in sorted(zip(u, n), key=lambda t: -t[1])[:5])
        print(f"{s[:32]:32} C{c} shape {raw.shape} dtype raw/br {raw.dtype}/{br.dtype} diff unclipped min {d[ok].min()} max {d[ok].max()} "
              f"mean {d[ok].mean():.2f} std {d[ok].std():.2f}; max std over z of a pixel {per_pixel_std_over_z:.2f}; top {top}", flush=True)
