"""Tier-2 checks for the graphical abstract (read-only, CPU only).

    cd <FIGREPO> && uv run --frozen --extra images python <this file> <FIGREPO>

1. data/figure3_matched_review/low_sections.npz and metadata.json match the hashes the build
   recorded (figures/provenance/graphical_abstract.json, newest version) and the asset hash in
   metadata.json.
2. The six archived sources of the low-power S00 sections (raw and restored CAAX, the historical
   comparison mask, three prediction masks) and the three scoring receipts still have their
   recorded sha256.
3. Section 3 (z = 190, 95 um) - the plane the abstract draws - is re-extracted from the raw,
   restored and restored-input CPSAM sources (labels filtered to the recorded eligible ids) and
   compared with the committed arrays.
4. The legend's model settings are read from the archived run folder of the restored CPSAM mask
   (result.json and processing_parameters.csv beside cell.tif).
5. The crop the abstract draws (largest connected region of the labels x 1.24, centred) is
   recomputed and printed in pixels and micrometres.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

ROOT = Path(sys.argv[1]).resolve()
F3 = ROOT / "data/figure3_matched_review"
FAILS: list[str] = []


def sha(p: Path) -> str:
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ok(label: str, cond: bool, detail: str = "") -> None:
    print(("OK   " if cond else "FAIL ") + label + " " + detail, flush=True)
    if not cond:
        FAILS.append(label)


latest = json.loads((ROOT / "figures/provenance/graphical_abstract.json").read_text())["versions"][-1]
print(f"provenance v{latest['version']} built {latest['built_at']} at {latest['figure_repo']['commit']}")
for e in latest["inputs"]:
    d = sha(ROOT / e["path"])
    ok("build input", d.startswith(e["sha256"]), f"{d} {e['path']}")
low = json.loads((F3 / "metadata.json").read_text())["powers"]["low"]
ok("asset sha256", sha(F3 / low["asset"]) == low["asset_sha256"], low["asset"])
meta = low["metadata"]
src = meta["sources"]
for key, s in src.items():
    ok(f"source {key}", sha(s["path"]) == s["sha256"], s["path"])
    if "scoring_receipt" in s:
        ok(f"receipt {key}", sha(s["scoring_receipt"]) == s["scoring_receipt_sha256"], s["scoring_receipt"])

section = meta["sections"][3]
z = section["z"]
print(
    f"section 3: z={z} ({z * meta['spacing_zyx_um'][0]} um), scene {meta['scene']}, "
    f"shape {meta['shape_zyx']}, spacing {meta['spacing_zyx_um']}"
)
with np.load(F3 / low["asset"]) as saved:
    for key in ("raw", "restored"):
        with tifffile.TiffFile(src[key]["path"]) as tf:
            ok(f"re-extract {key}_3_xy", np.array_equal(tf.pages[z].asarray(), saved[f"{key}_3_xy"]))
    with tifffile.TiffFile(src["restored_pred"]["path"]) as tf:
        labels = tf.pages[z].asarray()
    eligible = np.asarray(src["restored_pred"]["eligible_labels"])
    lut = np.zeros(int(max(labels.max(), eligible.max())) + 1, dtype=labels.dtype)
    lut[eligible] = eligible
    plane = saved["restored_pred_3_xy"]
    ok("re-extract restored_pred_3_xy (eligible filter)", np.array_equal(lut[labels], plane))

# The crop exactly as graphical_abstract.main() computes it.
regions, count = ndimage.label(plane > 0)
sizes = np.bincount(regions.ravel())
sizes[0] = 0
yy, xx = np.nonzero(regions == sizes.argmax())
side = min(int(np.ceil(max(np.ptp(yy) + 1, np.ptp(xx) + 1) * 1.24)), *plane.shape)
y0 = int(np.clip((yy.min() + yy.max() - side) / 2, 0, plane.shape[0] - side))
x0 = int(np.clip((xx.min() + xx.max() - side) / 2, 0, plane.shape[1] - side))
crop = plane[y0 : y0 + side, x0 : x0 + side]
dy = meta["spacing_zyx_um"][1]
print(
    f"crop: y0={y0} x0={x0} side={side} px = {side * dy:.1f} um; "
    f"{count} connected regions; labels in crop {int((np.unique(crop) > 0).sum())}"
)
print(f"display limits (metadata image_limits): {meta['image_limits']}")

run = Path(src["restored_pred"]["path"]).parent
result = json.loads((run / "result.json").read_text())
params = {}
for line in (run / "processing_parameters.csv").read_text().splitlines():
    parts = line.split(",")
    if len(parts) > 1:
        params[parts[0]] = parts[1]
print(f"run folder {run}")
print(
    "  result.json: model",
    result["model"],
    "input",
    result["input_condition"],
    "threshold",
    result["threshold"],
    "anisotropy",
    result["anisotropy"],
    "cell smooth z/xy",
    result["cell_flow3d_smooth_z"],
    result["cell_flow3d_smooth_xy"],
    "state",
    result["state"],
)
print(
    "  eval calls:",
    [(c["kwargs"].get("cellprob_threshold"), c["kwargs"].get("anisotropy")) for c in result["eval_calls"]],
)
for k in (
    "seg_downsample",
    "seg_relabel_mode",
    "seg_boundary_mode",
    "seg_keep_unmatched",
    "seg_use_tensorrt",
    "seg_model_cyto",
    "seg_model_nuc",
):
    print(f"  {k} = {params.get(k)}")
ok("legend CP -6", result["threshold"] == -6)
ok("legend anisotropy 3.09", result["anisotropy"] == 3.09)
ok("legend 2x downsampling", params.get("seg_downsample") == "2")
ok("legend z/xy smoothing 2/0", (result["cell_flow3d_smooth_z"], result["cell_flow3d_smooth_xy"]) == (2.0, 0.0))
ok(
    "legend cells-by-nuclei + expansion",
    (params.get("seg_relabel_mode"), params.get("seg_boundary_mode")) == ("cell_by_nuclei", "expand_cells"),
)
print(f"\n{len(FAILS)} failures")
sys.exit(1 if FAILS else 0)
