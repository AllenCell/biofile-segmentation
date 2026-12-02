"""Re-extract the Figure 1 B/C and graphical-abstract display assets from their archived sources.

    cd <FIGREPO> && uv run --frozen --extra images python <this file> <FIGREPO>

Read-only on its inputs; writes only to a temporary folder. CPU only, no inference.
Each check rebuilds an array from the source TIFFs/tables named in the committed staging metadata,
with the same slicing the staging scripts use, and compares it with the committed asset
(np.array_equal; dtype and shape must match too).

  B   restoration_*_volume.npz (8): scripts/stage_figure1_restoration.stage_restoration, run
      into a temporary destination; it also re-verifies each source sha256 against the approved
      recipe.
  C   nikon_platform_xy.npz (S0 plane 100), nikon_{h2b,caax}_volume.npz (::2 sampling),
      nikon_classifier_xy.npz (S8 plane 76), nikon_classifier_h2b_volume.npz,
      nikon_classifier_phenotypes.csv (rows of classification/predictions.csv), the visible
      class counts in nikon_classifier.json, and the division selection (parent 11 ->
      147/148) replayed from the committed Figure 5 tracking tables, plus its six crops.
  GA  data/figure3_matched_review/low_sections.npz section 3 (z = 190, 95 um): raw, restored and
      restored-input CPSAM labels after the recorded eligible-label filter.
Triangle meshes (*_3d.npz) are not rebuilt here.
"""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "scripts"))
PE = ROOT / "data/platform_examples"
FAILS: list[str] = []


def same(label: str, a: np.ndarray, b: np.ndarray) -> None:
    ok = a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    print(("OK   " if ok else "FAIL ") + f"{label} shape={a.shape} dtype={a.dtype}", flush=True)
    if not ok:
        FAILS.append(label)


def page(path: str | Path, z: int) -> np.ndarray:
    with tifffile.TiffFile(path) as tf:
        return tf.pages[z].asarray()


# ---------------------------------------------------------------- Panel B
from stage_figure1_restoration import stage_restoration  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    examples = stage_restoration(None, destination=Path(tmp))
    for e in examples:
        with np.load(Path(tmp) / e["asset"]) as new, np.load(PE / e["asset"]) as old:
            same(f"B {e['asset']} image", new["image"], old["image"])
            same(f"B {e['asset']} spacing", new["spacing_zyx_um"], old["spacing_zyx_um"])

# ---------------------------------------------------------------- Panel C, fluorescence S0
info = json.loads((PE / "nikon_platform.json").read_text())
z = info["z_index"]
with np.load(PE / "nikon_platform_xy.npz") as xy:
    for key, layer in info["layers"].items():
        src = layer["sources"][0]["path"]
        same(f"C S0 plane {z} {key}", page(src, z), xy[key])
for key in ("h2b", "caax"):
    layer = info["layers"][key]
    vol = tifffile.imread(layer["sources"][0]["path"])
    with np.load(PE / layer["asset"]) as saved:
        same(f"C {layer['asset']} image", vol[::2, ::2, ::2], saved["image"])
        same(
            f"C {layer['asset']} spacing",
            np.asarray(info["spacing_zyx_um"]) * 2,
            saved["spacing_zyx_um"],
        )
        lim = np.percentile(saved["image"], (1, 99.5)).tolist()
        ok = lim == layer["display_limits"]
        print(("OK   " if ok else "FAIL ") + f"C {key} display_limits {lim}")
        if not ok:
            FAILS.append(f"{key} limits")
    del vol

# ---------------------------------------------------------------- Panel C, classifier S8
cls = json.loads((PE / "nikon_classifier.json").read_text())
z, scene = cls["z_index"], cls["scene"]
image_src = cls["layers"]["h2b"]["sources"][0]["path"]
mask_src = cls["layers"]["nuclei"]["sources"][0]["path"]
image, mask = tifffile.imread(image_src), tifffile.imread(mask_src)
with np.load(PE / "nikon_classifier_xy.npz") as xy:
    same(f"C S8 plane {z} h2b", image[z], xy["h2b"])
    same(f"C S8 plane {z} nuclei", mask[z], xy["nuclei"])
with np.load(PE / "nikon_classifier_h2b_volume.npz") as saved:
    same("C nikon_classifier_h2b_volume image", image[::2, ::2, ::2], saved["image"])
pred_src = next(s["path"] for s in cls["sources"] if s["path"].endswith("predictions.csv"))
pred = pd.read_csv(pred_src).query("scene_id == @scene and timepoint == 1").set_index("object_id")
labels = np.unique(mask)
rebuilt = pred.loc[labels[labels > 0]].reset_index()
frozen = pd.read_csv(PE / "nikon_classifier_phenotypes.csv")
ok = rebuilt.shape == frozen.shape and rebuilt.equals(frozen)
print(("OK   " if ok else "FAIL ") + f"C nikon_classifier_phenotypes.csv rows={len(frozen)}")
if not ok:
    FAILS.append("phenotypes csv")
plane_labels, areas = np.unique(mask[z], return_counts=True)
ids = plane_labels[(plane_labels > 0) & (areas >= 150)]
counts = pred.loc[ids].predicted_class.value_counts().to_dict()
ok = counts == cls["visible_class_counts_area_ge_150_pixels"]
print(("OK   " if ok else "FAIL ") + f"C visible class counts z={z} area>=150: {counts}")
if not ok:
    FAILS.append("visible counts")
print(f"     S8 labels in mask: {int((labels > 0).sum())}; predictions for S8 T1: {len(pred)}")
del image, mask

# ---------------------------------------------------------------- Panel C, division
div = json.loads((PE / "platform_division.json").read_text())
base = ROOT / "data/lattice_tracking_2026-10-06/rejoin_fix_full_2026-10-22"
with gzip.open(base / "candidate_tracking_data.json.gz", "rt") as f:
    tracks = json.load(f)["tracks"]
ex = pd.read_csv(base / "exclusion_transfer.csv").query("applied == True")
excluded = set(zip(ex.candidate_track_id, ex.timepoint, strict=True))
tracks = {k: [o for o in obs if (int(k), o["timepoint"]) not in excluded] for k, obs in tracks.items()}
tracks = {k: v for k, v in tracks.items() if v}
choices = []
for k, obs in tracks.items():
    children = {c for o in obs for c in o.get("children_ids", [])}
    if len(obs) >= 5 and len(children) == 2 and all(str(c) in tracks and len(tracks[str(c)]) >= 5 for c in children):
        choices.append((max(o["timepoint"] for o in obs), int(k), sorted(children)))
end, parent, children = min(choices)
ok = parent == div["parent"] and children == div["children"]
print(
    ("OK   " if ok else "FAIL ")
    + f"C division selection replay: parent {parent} -> {children}, parent last frame T{end}; "
    + f"{len(choices)} qualifying binary divisions"
)
if not ok:
    FAILS.append("division selection")
with np.load(PE / "platform_division.npz") as saved:
    for i, row in enumerate(div["rows"]):
        y0, y1, x0, x1 = row["crop_yx"]
        ip, mp = (s["path"] for s in row["sources"])
        same(
            f"C division crop {i} image T{row['timepoint']} z{row['z_index']}",
            page(ip, row["z_index"])[y0:y1, x0:x1],
            saved[f"image_{i}"],
        )
        lab = page(mp, row["z_index"])[y0:y1, x0:x1]
        same(f"C division crop {i} labels", lab, saved[f"labels_{i}"])
        present = bool((lab == row["track_id"]).any())
        print(("OK   " if present else "FAIL ") + f"     track {row['track_id']} present in crop")

# ---------------------------------------------------------------- Graphical abstract
f3 = json.loads((ROOT / "data/figure3_matched_review/metadata.json").read_text())["powers"]["low"]
meta = f3["metadata"]
section = meta["sections"][3]
z = section["z"]
src = meta["sources"]
with np.load(ROOT / "data/figure3_matched_review" / f3["asset"]) as saved:
    for key in ("raw", "restored"):
        same(f"GA low S00 z{z} {key} xy", page(src[key]["path"], z), saved[f"{key}_3_xy"])
    labels = page(src["restored_pred"]["path"], z)
    eligible = np.asarray(src["restored_pred"]["eligible_labels"])
    lut = np.zeros(int(max(labels.max(), eligible.max())) + 1, dtype=labels.dtype)
    lut[eligible] = eligible
    same(f"GA low S00 z{z} restored_pred xy (eligible filter)", lut[labels], saved["restored_pred_3_xy"])
    kept = np.unique(saved["restored_pred_3_xy"])
    print(f"     GA plane labels after filter: {int((kept > 0).sum())}; before: {int((np.unique(labels) > 0).sum())}")
print(f"\n{len(FAILS)} failures")
sys.exit(1 if FAILS else 0)
