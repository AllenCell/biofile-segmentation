"""Rebuild the three Figure 1C surface meshes from the archived masks and compare every array.

    cd <FIGREPO> && uv run --frozen --extra images python <this file> <FIGREPO>

Calls the figures repo's own scripts/stage_figure1_examples.stage_instance_surfaces (marching
cubes at 0.5, step 2, native fallback) with its output folder redirected to a temporary
directory, so nothing in FIGREPO is written. Compares every array in the rebuilt npz with the
committed nikon_nuclei_3d.npz, nikon_cells_3d.npz and nikon_classifier_nuclei_3d.npz.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "scripts"))
import stage_figure1_examples as sfe  # noqa: E402

PE = ROOT / "data/platform_examples"
jobs = []
for jname in ("nikon_platform.json", "nikon_classifier.json"):
    info = json.loads((PE / jname).read_text())
    for layer in info["layers"].values():
        if "surface_asset" in layer:
            jobs.append((layer["surface_asset"], layer["sources"][0]["path"], info["spacing_zyx_um"]))
fails = 0
with tempfile.TemporaryDirectory() as tmp:
    sfe.DEST = Path(tmp)
    for asset, src, spacing in jobs:
        mask = tifffile.imread(src)
        sfe.stage_instance_surfaces(mask, spacing, asset, step_size=2)
        with np.load(Path(tmp) / asset) as new, np.load(PE / asset) as old:
            keys_ok = sorted(new.keys()) == sorted(old.keys())
            diffs = [
                k
                for k in old.keys()
                if not (k in new and new[k].dtype == old[k].dtype and np.array_equal(new[k], old[k]))
            ]
            ok = keys_ok and not diffs
            fails += not ok
            print(
                ("OK   " if ok else "FAIL ") + f"{asset}: {len(old['label_ids'])} labels, "
                f"{len(old['faces'])} faces; differing arrays {diffs}",
                flush=True,
            )
        del mask
print(f"{fails} failures")
sys.exit(1 if fails else 0)
