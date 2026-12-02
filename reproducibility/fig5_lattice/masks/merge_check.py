"""Re-run the Figure 5 fragment merge (rule E + bridge fix) and compare with the published masks.

Run from the root of the BFS checkout under test (its bfs2 is imported; the README names the python):

    CUDA_VISIBLE_DEVICES= <python> - cpu all < <checkout of BFS PR #841>/reproducibility/fig5_lattice/masks/merge_check.py
    <python> - gpu 0139 0277 < <checkout of BFS PR #841>/reproducibility/fig5_lattice/masks/merge_check.py

Input is the published segmentation (testing/full_smooth2/_S0); the reference is
testing/ruleE_bridgefix_merged. Prints one line per frame with voxel identity.
"""

import csv
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

import bfs2

assert os.path.abspath(bfs2.__file__).startswith(os.getcwd()), (bfs2.__file__, os.getcwd())
print("bfs2:", bfs2.__file__)

import bfs2.utils.xp as xpmod  # noqa: E402
from bfs2.segmentation import orchestrator as orch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import repro_settings  # noqa: E402

# LATTICE names the workstation lattice project; testing/full_smooth2 (the published segmentation, archived 2026-11-25)
# and testing/ruleE_bridgefix_merged (the published masks) are read from their sha256-identical archive copies.
LATTICE = Path(os.environ.get("LATTICE", "/mnt/f/Lattice_20260626_AICS61_H2B_2.34_3.13"))
CSV = Path(
    os.environ.get("MERGE_CSV")
    or repro_settings.to_vast(
        "D:\\BFS_tracking_figure\\paper_params\\fig5\\lattice_20260626_ruleE_bridgefix_merged.csv"
    )
)
print("csv:", CSV, "sha256:", hashlib.sha256(CSV.read_bytes()).hexdigest())
params = {}
with open(CSV, newline="", encoding="utf-8-sig") as fh:
    for r in csv.DictReader(fh):
        k = (r.get("Parameter") or "").strip()
        if k:
            params[k] = (r.get("Value") or "").strip()

src = repro_settings.resolve(LATTICE / "testing/full_smooth2/_S0")
pub = repro_settings.resolve(LATTICE / "testing/ruleE_bridgefix_merged")
mode, tps = sys.argv[1], sys.argv[2:]
if mode == "cpu":
    xpmod.HAS_CUPY = False  # apply_fragment_merge reads this at call time
print("mode:", mode, "HAS_CUPY:", xpmod.HAS_CUPY)
if tps == ["all"]:
    tps = [f"{t:04d}" for t in range(100, 300)]

n_same = 0
for tp in tps:
    name = f"stitched_with_metadata_S0_C1_T{tp}_cp_masks.tif"
    m = tifffile.imread(src / name)
    ref = tifffile.imread(pub / name)
    t0 = time.perf_counter()
    out = orch.apply_fragment_merge(m, params)
    dt = time.perf_counter() - t0
    same = out.shape == ref.shape and np.array_equal(out, ref)
    n_same += same
    diff = int((out != ref).sum()) if out.shape == ref.shape else "shape"
    print(
        f"T{tp}: in {len(np.unique(m)) - 1} labels -> out {len(np.unique(out)) - 1}, published "
        f"{len(np.unique(ref)) - 1}; dtype {out.dtype}/{ref.dtype}; voxel-identical={same}; "
        f"differing voxels={diff}; {dt:.1f}s",
        flush=True,
    )
print(f"voxel-identical frames: {n_same}/{len(tps)}")
