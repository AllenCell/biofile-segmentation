"""Do the native review crops equal the published images and Figure 3 masks?

For both annotation rounds, every crop asset listed in the review manifest is
checked three ways:
  1. file sha256 == manifest asset_sha256;
  2. sha256 of each array in the crop == manifest roi_array_sha256;
  3. each array == the source TIFF (raw / restored C0 image, restored-cpdino reference,
     CPSAM and cpdino raw/restored cell.tif) cut at origin_voxel with the crop shape.
Read only. usage: FIGREPO=<checkout> $FIGREPO/.venv/bin/python -I crops_vs_sources.py
"""

import ast
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import tifffile

FIG = Path(os.environ["FIGREPO"])
ROUNDS = [
    (
        FIG / "reviews/perimeter-validation-2026-10-23/manifest.json",
        Path("/mnt/f/BFS_membrane_perimeter_review_20261023"),
    ),
    (
        FIG / "reviews/perimeter-round2-validation-2026-10-23/manifest.json.gz",
        Path("/mnt/f/BFS_membrane_perimeter_round2_20261023"),
    ),
]
KEYS = ["raw", "restored", "reference", "cpsam_raw", "cpsam_restored", "cpdino_raw", "cpdino_restored"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


planes = {}
for manifest, source in ROUNDS:
    data = manifest.read_bytes()
    cases = json.loads(gzip.decompress(data) if manifest.suffix == ".gz" else data)["cases"]
    for c in cases:
        planes.setdefault((source, c["asset"]), c)
print(f"{len(planes)} crop assets")
by_stack = {}
for (source, asset), c in planes.items():
    by_stack.setdefault(c["stack"], []).append((source, asset, c))
bad = checked = 0
for stack, items in sorted(by_stack.items()):
    paths = items[0][2]["source_paths"]
    paths = ast.literal_eval(paths) if isinstance(paths, str) else paths
    files = {
        "raw": paths["raw"],
        "restored": paths["restored"],
        "reference": paths["reference"],
        **{k: paths["predictions"][k] for k in KEYS[3:]},
    }
    volumes = {k: tifffile.imread(v) for k, v in files.items()}
    for source, asset, c in items:
        p = paths_c = ast.literal_eval(c["source_paths"]) if isinstance(c["source_paths"], str) else c["source_paths"]
        assert p["raw"] == files["raw"] and p["reference"] == files["reference"], (stack, asset)
        roi = (
            ast.literal_eval(c["roi_array_sha256"]) if isinstance(c["roi_array_sha256"], str) else c["roi_array_sha256"]
        )
        blob = (source / asset).read_bytes()
        ok = sha(blob) == c["asset_sha256"]
        o, s = c["origin_voxel"], c["shape"]
        region = tuple(slice(a, a + n) for a, n in zip(o, s, strict=True))
        with np.load(source / asset) as crop:
            for k in KEYS:
                arr = crop[k]
                ok &= sha(np.ascontiguousarray(arr).tobytes()) == roi[k]
                ok &= np.array_equal(arr, volumes[k][region])
        checked += 1
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {stack} {asset} origin {o} shape {s}")
    del volumes
print(f"crops checked {checked}; all three checks passed {checked - bad}; failed {bad}")
