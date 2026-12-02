from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
ABL = ROOT / "sweeps/ablation"
B4 = ROOT / "sweeps/seg/B4_bfs_T1_600"
TRUTH = ROOT / "sweeps/seg/B4_op/lineage_edits/final"
OVERRIDE_RUN = ROOT / "sweeps/seg/B7_bfs_T1_600_override_resolved"
DATA = BASE / "data"
SCALE_UM = np.array([2.0, 0.26, 0.26])
MATCH_UM, MIN_VOL_UM3, DIV_FRAME_TOL, DIV_MATCH_UM = 4.0, 100.0, 2, 6.0
T_FIRST_SCORED, T_LAST = 7, 600
WINDOWS = [(7, 100), (101, 200), (201, 300), (301, 400), (401, 500), (501, 600)]
SCOPES = WINDOWS + [(7, 400), (401, 600), (7, 600)]
SEED, BOOTSTRAPS = 20261013, 1000
ARMS = ["bfs_dn", "bfs_raw", "hoct_dn", "hoct_raw"]
COLORS = dict(zip(ARMS, ["#1b9e77", "#66c2a5", "#d95f02", "#fc8d62"]))
LABELS = {"bfs_dn": "BFS denoised", "bfs_raw": "BFS raw", "hoct_dn": "HOCT denoised", "hoct_raw": "HOCT raw"}
SHORT = {"bfs_dn": "BFS\nDN", "bfs_raw": "BFS\nraw", "hoct_dn": "HOCT\nDN", "hoct_raw": "HOCT\nraw"}
ROWLABEL = {"bfs_dn": "BFS DN", "bfs_raw": "BFS raw", "hoct_dn": "HOCT DN", "hoct_raw": "HOCT raw"}
# v8 (final): the 2 x 2 preprocessing-tracking ablation with the fine-tuned segmentation. Raw and denoised z stacks
# (C0 nuclei; C1 membrane for the mitotic correction, raw in the raw arm) segmented by the v5 fine-tuned cpsam with
# seg_mitotic_correction (BFS #848), each from the raw OME-Zarr in one bfs batch run, then tracked by BFS
# (mouse_organoid_mitotic profile with track_merge_split_backward) or by HOCT on the same masks.
# v9_main_lag1 (v23, 2026-11-11): v9_lag1 on the masks of BFS main. The published preprocessing segmented again
# on BFS main df2b8ce56 (TensorRT engines of BFS2 PR #864), BFS-tracked on main f75a19f2c (PR #903,
# track_reclaim_lag_frames=1) and HOCT-tracked on the same masks: all four arms, the masks and (linked) the
# images are in regen_main_lag1; panel g keeps the published idle-GPU timings (regen/timing_idle).
PUB_REGEN = ROOT / "sweeps/finetune/regen_main_lag1"
REGEN = ROOT / "sweeps/finetune/regen_main_lag1"
ARM_RUN = {
    "bfs_dn": REGEN / "fig6_ft_dn",
    "bfs_raw": REGEN / "fig6_ft_raw",
    "hoct_dn": REGEN / "hoct_ft_dn",
    "hoct_raw": REGEN / "hoct_ft_raw",
}
# Panel g: the same tracking steps rerun on idle GPUs (regen/tools/time_tracking_idle.sh); the scored runs shared them.
TIMING_RUN = {arm: ROOT / "sweeps/finetune/regen/timing_idle" / d.name for arm, d in ARM_RUN.items()}
SEG_FOLDER = {"dn": "FixedOffsetCorrected_Denoised_Crop_3d_flows", "raw": "FixedOffsetCorrected_Crop_3d_flows"}


def arm_input(arm):
    return "raw" if arm.endswith("raw") else "dn"


def arm_dir(arm):
    return ARM_RUN[arm]


def trk_dir(arm):
    return ARM_RUN[arm] / f"tracked/{SEG_FOLDER[arm_input(arm)]}_tracked/fused.ome_S0"


def seg_dir(inp):
    return PUB_REGEN / f"fig6_ft_{inp}" / f"segmented/{SEG_FOLDER[inp]}/fused.ome_S0"


# Independent ground truth (option 1): the hand-clicked gold divisions (T13-T400; gold v7 = gold/divisions.json
# plus the reviewed P84 T392 division), the reviewed founder reference (founder_check rounds 1 and 2, nothing
# pending), and the hand-painted gold masks, complete for T12-T262 (mitobleed8 masks + every saved paint,
# written by final_sweep/tools/write_gold_masks.py after the last founder_check2 paint).
GOLD_DIVISIONS = ROOT / "sweeps/finetune/retrack/final_sweep/tools/gold_v7_divisions.json"
FOUNDER_REVIEW = ROOT / "sweeps/finetune/retrack/final_sweep/tools/founder_reference.json"
GOLD_MASKS = (
    ROOT / "sweeps/finetune/retrack/final_sweep/goldmask_fix10/segmented/FixedOffsetCorrected_Crop_3d_flows/fused.ome_S0"
)
GOLD_MASK_FRAMES = (12, 262)
GOLD_WINDOWS = [(13, 272), (273, 400)]
GOLD_EXCL = [316, 323, 350]
# v9 panel d: the gold-division scores split by window (the last one is the held-out interval), and founder
# accuracy against the gold lineage. Panel f: short tracks by the 100-frame window they start in.
GOLD_DIV_WINDOWS = [(13, 100, "gold_masks"), (101, 200, "gold_masks"), (201, 272, "gold_masks"), (273, 400, "held_out")]
GOLD_FOUNDER_FRAMES = [100, 200, 262]  # founder accuracy against the gold lineage (gold masks end at T262)
SHORT_WINDOWS = [(7, 100), (101, 200), (201, 300), (301, 400), (401, 500), (501, 590)]
FOUNDER_COLORS = {0: "#222222", 1: "#1f77b4", 2: "#2ca02c", 3: "#d62728", 4: "#ff7f0e", 5: "#888888"}
FONT, FONT_SIZE, TICK_SIZE = "Arial", 7, 6
SEG_SUFFIX = "segmented/FixedOffsetCorrected_Crop_3d_flows/fused.ome_S0"
TRK_SUFFIX = "tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0"
RAW = PUB_REGEN / "fig6_ft_raw/preprocessed/FixedOffsetCorrected_Crop/fused.ome_S0"
DN = PUB_REGEN / "fig6_ft_dn/preprocessed/FixedOffsetCorrected_Denoised_Crop/fused.ome_S0"
PYTHON = "/home/derekt/miniforge3/envs/bfs2-trt11/bin/python"


def seg_path(inp, t):
    return seg_dir(inp) / f"fused.ome_S0_C0_T{t:04d}_cp_masks.tif"


def image_path(inp, t):
    return (RAW if inp == "raw" else DN) / f"fused.ome_S0_C0_T{t:04d}.tif"
