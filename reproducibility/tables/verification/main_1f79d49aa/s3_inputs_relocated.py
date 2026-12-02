"""Table S3: re-hash the masks the two fix runs tracked, at wherever BFS_tracking_figure now lives.

../s3_inputs.py does this for D:\\BFS_tracking_figure, which was moved to
\\\\allen\\aics\\bfs\\BFS_paper_2026\\CTC_Tracking_Data\\BFS_tracking_figure in November 2026. This takes the
folder as an argument. Each run_receipt.json lists 200 input masks (name, sha256, bytes) and the sha256 of the
source project's parameter CSV; both are re-checked.

Usage:  python3 -I <this file> <folder holding the two run_receipt.json> <BFS_tracking_figure folder>
The first folder holds merge_fix_full_2026-10-21/run_receipt.json and rejoin_fix_full_2026-10-22/run_receipt.json,
as data/lattice_tracking_2026-10-06/ of a bfs-paper-figures checkout does.
"""

import hashlib
import json
import sys
from pathlib import Path

receipts, root = Path(sys.argv[1]), Path(sys.argv[2])
run = root / "exp/rerun_2.37.2_dualgpu"
masks = run / "segmented/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows/stitched_with_metadata_S0"
config = run / "configs/processing_parameters.csv"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


cache = {}
bad = 0
print(f"masks: {masks} ({sum(1 for _ in masks.glob('*_cp_masks.tif'))} *_cp_masks.tif)")
for name in ("merge_fix_full_2026-10-21", "rejoin_fix_full_2026-10-22"):
    receipt = json.loads((receipts / name / "run_receipt.json").read_text(encoding="utf-8"))
    ok = 0
    for entry in receipt["input_masks"]:
        path = masks / entry["name"]
        if entry["name"] not in cache:
            cache[entry["name"]] = (sha(path), path.stat().st_size) if path.is_file() else ("<absent>", -1)
        digest, size = cache[entry["name"]]
        ok += digest == entry["sha256"] and size == entry["bytes"]
    param = sha(config) if config.exists() else "<absent>"
    bad += ok != len(receipt["input_masks"]) or param != receipt["source_parameter_sha256"]
    print(
        f"{name}: code {receipt['code_sha'][:9]}, {ok}/{len(receipt['input_masks'])} input masks match; "
        f"source_parameter_sha256 {receipt['source_parameter_sha256'][:16]}, configs/processing_parameters.csv {param[:16]}"
    )
sys.exit(1 if bad else 0)
