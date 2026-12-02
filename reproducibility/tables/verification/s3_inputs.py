"""Table S3: re-hash the masks the two BFS reruns tracked and the parameter CSV they started from.

Both run_receipt.json files list 200 input masks (name, sha256, bytes) and the sha256 of the source
project's parameter CSV. This re-hashes those files in the 2.37.2 re-segmentation on D:.

Usage:  python3 -I <this file> <figures repo root>
"""

import hashlib
import json
import sys
from pathlib import Path

repo = Path(sys.argv[1])
masks = Path(
    "/mnt/d/BFS_tracking_figure/exp/rerun_2.37.2_dualgpu/segmented/"
    "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows/stitched_with_metadata_S0"
)
config = Path("/mnt/d/BFS_tracking_figure/exp/rerun_2.37.2_dualgpu/configs/processing_parameters.csv")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


cache = {}
bad = 0
for name in ("merge_fix_full_2026-10-21", "rejoin_fix_full_2026-10-22"):
    receipt = json.loads((repo / "data/lattice_tracking_2026-10-06" / name / "run_receipt.json").read_text())
    ok = 0
    for entry in receipt["input_masks"]:
        path = masks / entry["name"]
        if entry["name"] not in cache:
            cache[entry["name"]] = (sha(path), path.stat().st_size)
        digest, size = cache[entry["name"]]
        ok += digest == entry["sha256"] and size == entry["bytes"]
    bad += ok != len(receipt["input_masks"])
    print(
        f"{name}: code {receipt['code_sha'][:9]}, status {receipt['status']}, "
        f"{ok}/{len(receipt['input_masks'])} input masks match on D:, "
        f"elapsed {receipt['elapsed_seconds']:.2f} s"
    )
    param = sha(config) if config.exists() else "<absent>"
    print(
        f"  source_parameter_sha256 {receipt['source_parameter_sha256'][:16]}; "
        f"D: configs/processing_parameters.csv {param[:16]}"
    )
sys.exit(1 if bad else 0)
