"""Replay the archived Nikon random-forest classifier on the archived feature table (CPU).

    cd <FIGREPO> && uv run --frozen --extra images --with scikit-learn==1.9.0 \
        python <this file> <FIGREPO>

For scenes S8 (Figure 1C classification) and S0, it loads the checkpoint named in
nikon_classifier.json, scales the archived features exactly as refresh_platform_examples.py does,
and asserts that predicted class ids equal classification/predictions.csv and that class
probabilities agree to atol 1e-12. It also checks that the saved per-label GPU volume feature equals
the voxel count of the archived mask times the voxel volume (max error < 0.001 um3).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import tifffile

ROOT = Path(sys.argv[1]).resolve()
PE = ROOT / "data/platform_examples"
cls = json.loads((PE / "nikon_classifier.json").read_text())
paths = {Path(s["path"]).name: s["path"] for s in cls["sources"]}
ppath = paths["predictions.csv"]
fpath = next(p for n, p in paths.items() if n.endswith("_features.csv"))
mpath = next(p for n, p in paths.items() if n.endswith(".pkl"))
print("scikit-learn", sklearn.__version__)
checkpoint = joblib.load(mpath)
print("checkpoint keys", sorted(checkpoint), "classes", checkpoint["class_names"])
all_pred, all_feat = pd.read_csv(ppath), pd.read_csv(fpath)
fails = 0
PRE = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
SPACING = cls["spacing_zyx_um"]
plat = json.loads((PE / "nikon_platform.json").read_text())
MASKS = {i["scene"]: i["layers"]["nuclei"]["sources"][0]["path"] for i in (cls, plat)}
for scene in ("3500008161_20251118_Nikon1_25.23_40.6_S8", "3500008161_20251118_Nikon1_25.23_40.6_S0"):
    pred = all_pred.query("scene_id == @scene and timepoint == 1").set_index("object_id")
    feat = all_feat.query("scene_id == @scene and timepoint == 1").set_index("object_id")
    values = np.nan_to_num(feat[checkpoint["feature_names"]].to_numpy(), nan=0, posinf=0, neginf=0)
    scaled = checkpoint["scaler"].transform(values)
    ids_ok = np.array_equal(checkpoint["model"].predict(scaled), pred.loc[feat.index, "predicted_class_id"].to_numpy())
    proba = checkpoint["model"].predict_proba(scaled)
    ref = pred.loc[feat.index, ["prob_" + c for c in checkpoint["class_names"]]].to_numpy()
    max_diff = float(np.abs(proba - ref).max())
    mask_path = MASKS[scene]
    mask = tifffile.imread(mask_path)
    labels, counts = np.unique(mask, return_counts=True)
    vol = dict(zip(labels, counts * np.prod(SPACING), strict=True))
    col = f"gpu_volume_um3_C1_nuclei_{PRE}"
    err = max(abs(vol[i] - feat.loc[i, col]) for i in labels if i)
    ok = ids_ok and max_diff <= 1e-12 and err < 0.001
    fails += not ok
    print(
        ("OK   " if ok else "FAIL ") + f"{scene[-3:]}: {len(feat)} objects, class ids equal={ids_ok}, "
        f"max |proba diff|={max_diff:.3g}, max volume error={err:.6f} um3, "
        f"mask labels={int((labels > 0).sum())}"
    )
print(f"{fails} failures")
sys.exit(1 if fails else 0)
