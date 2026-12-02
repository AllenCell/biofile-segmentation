# Ported verbatim from /mnt/d/BFS_tracking_figure/work/compact_ctc.py (already parameterized by its CLI).
"""Compact a CTC sequence (GT TRA + one RES) to the voxels either side labels, for fast exact scoring.

The DET/TRA/LNK/BIO measures depend only on (a) which GT marker voxels each RES label covers,
(b) the voxel count of every GT marker and RES object, and (c) the two lineage files. Keeping, per
frame, exactly the voxels where GT or RES is non-zero -- at the same positions in both -- preserves
all three, so the scores are unchanged while a 1.8 Gvoxel TRIF frame becomes a few thousand voxels.
Frames are padded with background to one common length so every frame has the same shape.

Usage: python compact_ctc.py <gt_seq_dir> <res_dir> <out_gt_seq_dir> <out_res_dir>
Validate with --check on a small sequence: the compact scores must equal the originals exactly.
"""

import re
import shutil
import sys
from pathlib import Path

import numpy as np
import tifffile


def frame_map(d: Path, prefix: str) -> dict[int, Path]:
    return {int(re.search(r"(\d+)\.tif$", p.name).group(1)): p for p in d.glob(f"{prefix}*.tif")}


def compact(gt_seq: Path, res: Path, out_gt_seq: Path, out_res: Path) -> None:
    gt_frames = frame_map(gt_seq / "TRA", "man_track")
    res_frames = frame_map(res, "mask")
    packed = {}
    for t in sorted(set(res_frames) | set(gt_frames)):
        r = tifffile.imread(res_frames[t]) if t in res_frames else None
        g = tifffile.imread(gt_frames[t]) if t in gt_frames else None
        ref = r if r is not None else g
        fg = ref != 0
        if r is not None and g is not None:
            if np.squeeze(r).shape != np.squeeze(g).shape:  # HOCT writes 2D frames as (1, Y, X)
                raise ValueError(f"t={t}: RES {r.shape} vs GT {g.shape}")
            fg |= g != 0
        idx = np.flatnonzero(fg)
        packed[t] = (
            None if r is None else r.ravel()[idx],
            None if g is None else g.ravel()[idx],
        )
        del r, g, fg, ref
        print(f"t={t} voxels={idx.size}", flush=True)
    # +1: every frame keeps at least one background voxel. py-ctcmetrics drops the first unique
    # value as background, so a frame made only of labels (TRIF: RES == GT markers) lost a label.
    n = 1 + max(max(len(a) for a in v if a is not None) for v in packed.values())
    (out_gt_seq / "TRA").mkdir(parents=True, exist_ok=True)
    out_res.mkdir(parents=True, exist_ok=True)
    for t, (r, g) in packed.items():
        for arr, path in (
            (r, out_res / res_frames.get(t, Path(f"mask{t:03d}.tif")).name),
            (g, out_gt_seq / "TRA" / gt_frames.get(t, Path(f"man_track{t:03d}.tif")).name),
        ):
            if arr is None:
                continue
            full = np.zeros((1, 1, n), dtype=arr.dtype)
            full[0, 0, : arr.size] = arr
            tifffile.imwrite(path, full, compression="zlib")
    shutil.copy(gt_seq / "TRA" / "man_track.txt", out_gt_seq / "TRA" / "man_track.txt")
    shutil.copy(res / "res_track.txt", out_res / "res_track.txt")
    print(f"done frames={len(packed)} length={n}")


if __name__ == "__main__":
    compact(*(Path(a) for a in sys.argv[1:5]))
