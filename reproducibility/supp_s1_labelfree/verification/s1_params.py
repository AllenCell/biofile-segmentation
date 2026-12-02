"""Which saved project CSV equals the parameters the S1 label-free segmentation actually ran with.

Compares every F:/Tom20_str/configs/processing_parameters*.csv (Parameter,Value rows) with
`request_params.extra_params` of receipt run_20260924_132653_79cd0e1d, and prints the
per-compartment settings the figure legend relies on.

Usage:  python3 -I <this file>
"""

import csv
import hashlib
import json
from pathlib import Path

RECEIPT = Path(
    "/mnt/f/Tom20_str/performance_reports/provenance_run/3500008832_20260623_F7_10_S0/"
    "provenance_segmentation_run_20260924_132653_79cd0e1d.json"
)
receipt = json.loads(RECEIPT.read_text())
extra = receipt["request_params"]["extra_params"]
for path in sorted(Path("/mnt/f/Tom20_str/configs").glob("processing_parameters_20260924_13*.csv")):
    with path.open(encoding="utf-8") as f:
        rows = {r[0]: r[1] for r in csv.reader(f) if len(r) > 1 and r[0] != "Parameter"}
    diff = sorted(k for k in set(rows) | set(extra) if str(rows.get(k)) != str(extra.get(k)))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"{path.name} sha256 {digest[:16]} rows {len(rows)} keys differing from receipt: {diff}")
print("receipt extra_params keys:", len(extra))
rp = receipt["request_params"]
for key in (
    "model_nuc",
    "model_cyto",
    "nuclei_cellprob_threshold",
    "cell_cellprob_threshold",
    "nuclei_flow_threshold",
    "cell_flow_threshold",
    "nuclei_min_size",
    "cell_min_size",
    "nuclei_method",
    "cell_method",
    "relabel_mode",
    "boundary_mode",
    "downsample",
    "anisotropy",
    "use_tensorrt",
    "use_bfloat16",
    "roi_enable",
    "nuclei_input_override",
    "cyto_input_override",
):
    print(f"  {key} = {rp[key]}")
for key in (
    "lf_model_variant",
    "lf_rescale_mode",
    "lf_ch0_out_max",
    "lf_ch1_out_max",
    "voxel_xy_um",
    "voxel_z_um",
    "seg_nuclei_input_source",
    "seg_cell_input_source",
):
    print(f"  extra.{key} = {extra[key]}")
print(
    "bfs2_version",
    receipt["bfs2_version"],
    "| git_commit",
    receipt["git_commit"],
    "| platform",
    receipt["platform"],
    "| started",
    receipt["started_at"],
    "| completed",
    receipt["completed_at"],
    "| success",
    receipt["success"],
)

# The two preprocessing runs whose outputs S1 reads (Raw_Crop + denoised TOM20: run 1;
# LabelFree_Crop: run 3) against the project CSV snapshot written at their start.
PRE = RECEIPT.parents[1] / "3500008832_20260623_F7_10"
for run_id, snapshot in (
    ("run_20260922_151550_979159aa", "processing_parameters_20260922_151550.csv"),
    ("run_20260922_155909_2033dd10", "processing_parameters_20260922_155909.csv"),
):
    pre = json.loads((PRE / f"provenance_preprocess_{run_id}.json").read_text())
    pre_extra = pre["request_params"]["extra_params"]
    path = Path("/mnt/f/Tom20_str/configs") / snapshot
    with path.open(encoding="utf-8") as f:
        rows = {r[0]: r[1] for r in csv.reader(f) if len(r) > 1 and r[0] != "Parameter"}
    diff = sorted(k for k in set(rows) | set(pre_extra) if str(rows.get(k)) != str(pre_extra.get(k)))
    print(f"{run_id}: {snapshot} sha256 {hashlib.sha256(path.read_bytes()).hexdigest()[:16]} "
          f"keys differing from receipt: {diff}; stages {pre['summary_metrics']['stages_run']}; "
          f"{pre['started_at']} -> {pre['completed_at']}; bfs2 {pre['bfs2_version']}")
