"""Compare preprocessed stage images of two runs, voxel by voxel, on sampled timepoints.

usage: python -I compare_stages.py <new preprocessed dir> <published preprocessed dir> <T,T,...> > out.csv
"""

import sys
from pathlib import Path

import numpy as np
import tifffile

STAGES = [
    "Raw_Crop",
    "FixedOffsetCorrected_Crop",
    "FixedOffsetCorrected_AttenuationCorrected_Crop",
    "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop",
]
new_root, pub_root = Path(sys.argv[1]), Path(sys.argv[2])
tps = [int(t) for t in sys.argv[3].split(",")]
print(
    "stage,timepoint,shape_new,shape_pub,identical,n_diff,frac_diff,max_abs_diff,mean_abs_diff,mean_new,mean_pub,pearson_r"
)
for stage in STAGES:
    for t in tps:
        name = f"stitched_with_metadata_S0/stitched_with_metadata_S0_C1_T{t:04d}.tif"
        a = tifffile.imread(new_root / stage / name, maxworkers=8)
        b = tifffile.imread(pub_root / stage / name, maxworkers=8)
        if a.shape != b.shape:
            print(f"{stage},{t},{'x'.join(map(str, a.shape))},{'x'.join(map(str, b.shape))},False,,,,,,,", flush=True)
            continue
        n_diff = 0
        max_d = 0
        sum_d = 0.0
        sa = sb = saa = sbb = sab = 0.0
        for z0 in range(0, a.shape[0], 64):
            x = a[z0 : z0 + 64].astype(np.float64)
            y = b[z0 : z0 + 64].astype(np.float64)
            d = np.abs(x - y)
            n_diff += int(np.count_nonzero(d))
            max_d = max(max_d, float(d.max()))
            sum_d += float(d.sum())
            sa += float(x.sum())
            sb += float(y.sum())
            saa += float((x * x).sum())
            sbb += float((y * y).sum())
            sab += float((x * y).sum())
        n = a.size
        cov = sab / n - (sa / n) * (sb / n)
        r = cov / np.sqrt((saa / n - (sa / n) ** 2) * (sbb / n - (sb / n) ** 2))
        print(
            f"{stage},{t},{'x'.join(map(str, a.shape))},{'x'.join(map(str, b.shape))},{n_diff == 0},{n_diff},"
            f"{n_diff / n:.6g},{max_d:g},{sum_d / n:.6g},{sa / n:.6g},{sb / n:.6g},{r:.9f}",
            flush=True,
        )
