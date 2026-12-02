"""Print the manuscript's Figure 6 Results paragraph, STAR Methods section and legend from a built folder.

    python manuscript_text.py <PROJ>/figure_preprocessing_ablation/v9_main_lag1 > fig6_manuscript_text.md

Every number is read from the scored CSVs in <build>/data, so the text cannot drift from the figure. The segmentation
and tracking commits are read from <build>/data/source_code_versions.csv; the sentence around them describes v23
(published preprocessing, segmented again on BFS main, then tracked). The legend is the one in bfs-paper-figures
(src/bfs_figures/workflows/figures/figure_6.py), which holds no numbers.
"""

import json
import sys
from pathlib import Path

import pandas as pd

build = Path(sys.argv[1])
d = build / "data"
gd = pd.read_csv(d / "gold_divisions.csv")
gm = pd.read_csv(d / "goldmask_summary.csv").set_index("arm")
gc = pd.read_csv(d / "gold_ctc.csv").set_index("arm")
gf = pd.read_csv(d / "gold_founders.csv")
fr = pd.read_csv(d / "founder_reviewed.csv")
gl = pd.read_csv(d / "gold_lineage_summary.csv").iloc[0]
cost = pd.read_csv(d / "cost.csv")
cost = cost[cost.stage == "tracking"].set_index("arm")
ref = json.loads((d / "inputs/founder_reference.json").read_text())
gold_file = next((d / "inputs").glob("gold_v*_divisions.json"))
gold = json.loads(gold_file.read_text())
n_gold = sum(1 for g in gold if g.get("mother") and len(g.get("daughters", [])) == 2)
code = pd.read_csv(d / "source_code_versions.csv").set_index("component").commit.str[:9]
ARMS = ["bfs_dn", "bfs_raw", "hoct_dn", "hoct_raw"]
lo, hi = int(gm["first"].iloc[0]), int(gm["last"].iloc[0])
n_corr = len(ref["run_right_overrides"])
last = int(gf.t.max())


def div(arm, scope):
    return gd[(gd.arm == arm) & (gd.scope == scope)].iloc[0]


def founders(arm, t=None, reviewed=False):
    if reviewed:
        r = fr[(fr.arm == arm) & (fr.reference == "reviewed")].iloc[0]
        return int(r.n_correct), int(r.n_truth)
    r = gf[(gf.arm == arm) & (gf.t == t)].iloc[0]
    return int(r.n_correct), int(r.n_gold)


f_last = {a: founders(a, last) for a in ARMS}
f300 = {a: founders(a, reviewed=True) for a in ARMS}
others = [a for a in ARMS if a != "bfs_dn"]
idle = (cost.status == "measured_gpu_idle_at_start").all()
rerun = cost.source.str.contains("/timing_idle/").all()
timing = (
    (
        ", each in a rerun of the scored tracking step that started on an idle GPU"
        if rerun
        else ", each started on an idle GPU"
    )
    if idle
    else ", with other jobs sharing the machine, so they are descriptive"
)
tra = [gc.loc[a, "TRA"] for a in others]
bc = [gc.loc[a, "BC2"] for a in others]

results = f"""## Organoid lineage reconstruction separates detection from division calling

Figure 6 follows a single-cell-derived mouse organoid over 600 frames: raw or denoised input, one fine-tuned Cellpose-SAM model, then BFS or HOCT tracking, all scored against hand annotation. Detection F1 against gold masks was {gm.f1.min():.3f}–{gm.f1.max():.3f} in every arm. Against the gold lineage (T{lo}–T{hi}), BFS on denoised input led every CTC metric (TRA {gc.loc["bfs_dn", "TRA"]:.3f}, BC(2) {gc.loc["bfs_dn", "BC2"]:.2f}; other arms {min(tra):.3f}–{max(tra):.3f} and {min(bc):.2f}–{max(bc):.2f}). Division F1 was {div("bfs_dn", "gold_masks").f1:.2f} and {div("bfs_raw", "gold_masks").f1:.2f} for BFS on denoised and raw input and {div("hoct_dn", "gold_masks").f1:.2f} and {div("hoct_raw", "gold_masks").f1:.2f} for HOCT (T273–T400, held out from fine-tuning: {div("bfs_dn", "held_out").f1:.2f}, {div("bfs_raw", "held_out").f1:.2f}, {div("hoct_dn", "held_out").f1:.2f}, {div("hoct_raw", "held_out").f1:.2f}). At T{last}, BFS kept the correct founder for {f_last["bfs_dn"][0]} and {f_last["bfs_raw"][0]} of {f_last["bfs_dn"][1]} nuclei, HOCT for {f_last["hoct_dn"][0]} and {f_last["hoct_raw"][0]}."""

methods = f"""### Figure 6 organoid evaluation

Data and segmentation. Each arm starts from the raw OME-Zarr and uses one parameter CSV (crop z 24–92, y 0–448, x 32–480; T1–T600). Preprocessing is a fixed black-reference offset and the crop; the denoised arm adds Cellpose3 denoise_cyto3 with constant normalisation (C0 raw maximum 3200, C1 raw maximum 16000). Both arms are segmented by Cellpose-SAM fine-tuned with bfs train on 18 hand-corrected whole frames (576 nuclei, 67 dividing; T100 held out as the test volume; epoch-70 checkpoint), 3-D flows and TensorRT FP16. BFS's mitotic mask correction (seg_mitotic_correction) then repairs nuclei that the 8:1 sampling cuts into pieces, bleeds into a neighbour or fuses across z, using the run's own C1 membrane image (raw in the raw arm). BFS tracks with track_profile=mouse_organoid_mitotic, track_merge_split_backward and track_reclaim_lag_frames=1 (BFS2 PR #903; tracking settings were chosen against the gold divisions of T13–T400); HOCT tracks the same images and masks with its default model and the SCIP solver. The three stages ran as separate `bfs batch` invocations with that CSV. Preprocessing ran at BFS2 commit e0babdffa plus the membrane-folder change later committed in 172e3ef74 (BFS2 PR #848), so the preprocessing code that ran is identical to 172e3ef74. Segmentation of the preprocessed images ran at BFS2 {code["BFS_preprocess_segment"]}, whose TensorRT engines follow PyTorch (PR #864), and tracking of those masks at {code["BFS_tracking"]} (PR #903). The fine-tuning frames include T316, T323 and T350, so divisions born within two frames of them are left out of the held-out score.

References. Every main panel is scored against hand annotation. The gold masks cover T{lo}–T{hi}, painted by hand starting from the denoised fine-tuned masks; where a nucleus was not repainted its boundary is that arm's, so segmentation overlap favours the denoised BFS input and only centroid detection is used in the figure. The {n_gold} gold divisions in T13–T400 were each clicked as a mother and two daughters. The gold lineage links the gold masks frame to frame by mask overlap (one-to-one Hungarian assignment on IoU, then centroids within 4 µm, then the painter's own label within 6 µm), with the gold divisions as its only mother-daughter links: {int(gl.tracks)} tracks containing all {int(gl.divisions)} gold divisions of T{lo}–T{hi}, with every track start and end at a division or at the interval's ends. Its four T{lo} nuclei are matched to the four T7 founders by centroid. Founders at T300 are the curated founders after a reviewer resolved, from the images and the gold masks, every T300 nucleus where the fine-tuned BFS denoised tracking and the earlier curated lineage gave different founders ({n_corr} corrections); nuclei on which those two agreed were not reviewed, which favours BFS denoised in this one comparison. The curated lineage (stock-model denoised BFS tracking with reviewer edits) is not used in the main panels; its scores are in the figure's data files (comparison.csv).

Scoring. Detection matches centroids one to one (Hungarian) within 4 µm, excluding objects below 100 µm³, on the masks each tracker wrote; interval precision, recall and F1 are calculated from summed TP, FP and FN, and the plotted curves are trailing means of ten per-frame F1 values. CTC metrics compare each arm, restricted to T{lo}–T{hi}, with the gold lineage: DET, TRA and LNK from traccuracy 0.4.3 on observation graphs matched where a predicted mask covers more than half of a gold mask, and CT, TF, BC(2) and CCA from the pinned CTC routines; these local scores are not a challenge submission. A predicted division matches a gold division when both predicted daughters lie within 6 µm of the gold daughters, its birth is within 3 frames, and the predicted mother is the object nearest the gold mother; assignment is one to one, and false calls are unmatched predicted divisions born in the interval. The per-window scores split one assignment per interval, so they sum to the interval scores. A sensitivity reading reads a daughter missing at the gold frame at her first detection within the next ten frames. Founder accuracy is the fraction of reference nuclei whose matched predicted nucleus descends through the arm's own parent links from the same matched T7 founder, against the gold lineage at T100, T200 and T{last} and the reviewed founders at T300; unmatched nuclei count as failures. The voxel dimensions are $(2,0.26,0.26)$ µm in Z/Y/X. T1 to T6 is a separate acquisition block used only as display context.

Figure 6 display. The lineage trees keep one founder-family order and band size across arms; after T7 each arm's tree follows its own parent links, with predicted divisions marked as matching a gold division or false. After T{hi} the gold tree continues, shaded, with the BFS denoised tracking of the gold nuclei it matches at T{hi}, a visual reference that is neither hand-corrected nor scored. Orphan starts and tracks lasting at most ten frames are descriptive and not automatically errors; short tracks are binned by the 100-frame window in which each starts, leaving out tracks that start after T590. Tracking time, peak RAM and GPU memory above idle (the peak device memory during tracking minus the memory in use just before it started) were recorded by the same resource monitor for every arm{timing}. All reported counts are read from the scored files; reproduction from the raw data is described in the BFS2 repository (reproducibility/fig6_liberali)."""

legend = f"""**Figure 6. Preprocessing, division calling and lineage reconstruction in a single-cell-derived mouse organoid.**
Raw and denoised z stacks of one organoid were segmented by one fine-tuned Cellpose-SAM model with mitotic mask
correction and tracked with BFS or HOCT. Panels c to e are scored against hand annotation: gold masks
(T{lo}–T{hi}), gold divisions (T13–T400), the gold lineage linking them, and founders reviewed at T300. **(a)** The
2 × 2 comparison. **(b)** Paired XY/XZ segmentation examples. **(c)** Detection F1 against the gold masks
(10-frame mean), CTC metrics against the gold lineage, and detection precision, recall and F1, T{lo}–T{hi}.
**(d)** Division F1 per window (T273–T400 held out from segmentation fine-tuning but not from the choice of tracking settings), labelled with false calls; founder accuracy against the gold
lineage and the reviewed T300 founders. **(e)** Lineage trees: the gold lineage, then each arm's tracking; filled
marks match a gold division, open marks are false, crosses are gold divisions the arm missed. After T{hi} (shaded) the gold tree continues with BFS denoised
tracking, not hand-corrected and not scored; T1 to T7 (grey) is shared display context. **(f)** Orphan starts and
the fraction of tracks lasting at most 10 frames, by start window. **(g)** Tracking time, peak RAM and GPU memory
above idle. Definitions: STAR Methods."""

print(results, methods, legend, sep="\n\n----\n\n")
