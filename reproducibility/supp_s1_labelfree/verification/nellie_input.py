"""Nellie's saved input equals the BFS denoised TOM20 stack, and what Nellie recorded about itself.

Run from the figures repo root:
    uv run --frozen --extra images python <this file>
"""

import re
from pathlib import Path

import numpy as np
import tifffile

SCENE = "3500008832_20260623_F7_10_S0"
FOLDER = Path("/mnt/f/Tom20_str/preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop") / SCENE
denoised = tifffile.imread(FOLDER / f"{SCENE}_C1_T0001.tif")
necessities = FOLDER / "nellie_output/nellie_necessities"
stem = f"{SCENE}_C1_T0001-ZYX-Z0p3_Y0p16_X0p16-ch0"
nellie_input = tifffile.imread(necessities / f"{stem}.ome.tif")
print("denoised", denoised.shape, denoised.dtype, "| nellie ch0", nellie_input.shape, nellie_input.dtype)
print("Nellie input array-equal to denoised C1 T0001:", np.array_equal(np.squeeze(nellie_input), denoised))
labels = tifffile.imread(necessities / f"{stem}-im_instance_label.ome.tif")
ids = np.unique(labels)
print(
    "instance_label",
    labels.shape,
    labels.dtype,
    "positive ids:",
    int((ids > 0).sum()),
    "foreground voxels:",
    int((labels > 0).sum()),
)
with tifffile.TiffFile(necessities / f"{stem}-im_instance_label.ome.tif") as tf:
    xml = tf.ome_metadata or ""
for key in ("PhysicalSizeX", "PhysicalSizeY", "PhysicalSizeZ", "Creator"):
    m = re.search(rf'{key}="([^"]*)"', xml)
    print(f"{key}:", m.group(1) if m else "<absent>")
print("OME-XML mentions a version or parameter string:", bool(re.search(r"(?i)nellie[^\"<]*\d+\.\d+", xml)))
