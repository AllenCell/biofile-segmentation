"""Voxel-level comparison of a mask pair (a Beaker delivery against the run of record). Read only."""
import sys
import numpy as np
import tifffile
a, b = (tifffile.imread(p) for p in sys.argv[1:3])
assert a.shape == b.shape, (a.shape, b.shape)
d = a != b
la, lb = np.unique(a[a > 0]), np.unique(b[b > 0])
fg = (a > 0) | (b > 0)
print(f"shape {a.shape}; labels {la.size} vs {lb.size}; voxels differing {int(d.sum())} "
      f"= {d.sum() / fg.sum():.2e} of foreground; foreground {int((a > 0).sum())} vs {int((b > 0).sum())}")
if d.any():
    print(f"labels touched by a differing voxel: {np.unique(a[d & (a > 0)]).size} (delivery), "
          f"{np.unique(b[d & (b > 0)]).size} (record)")
