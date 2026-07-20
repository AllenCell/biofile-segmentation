# Figure descriptions and legends — Cellpose fine-tuning on H2B spheroid nuclei

Paste-ready descriptions and figure legends for the segmentation-accuracy figures generated
by the BFS training/evaluation pipeline. Numbers are filled from the 25-stack volumetric
evaluation; raw-condition values finalize when that run completes (rerun the generators).

---

## Methods — segmentation evaluation (paste into Methods)

Models were fine-tuned from four Cellpose base checkpoints (cpsam, cpsam_v2, cpdino,
cpdino-vitb) for 200 epochs on an identical set of 200 2D training slices (sampled from 23
training volumes; planes XY:YZ:XZ = 0.50:0.25:0.25; 3–60 objects per slice), then evaluated
in 3D (`do_3D`) on **25 held-out stacks** containing **8,266 ground-truth nuclei**. Predicted
and ground-truth instance masks were matched per stack by intersection-over-union (IoU).

We report **average precision** in the Cellpose convention,
AP(τ) = TP / (TP + FP + FN) at IoU matching threshold τ, averaged over stacks — *not*
COCO-style mAP averaged over thresholds. A ground-truth nucleus counts as detected
(**accuracy / matched**) when its best-matching prediction reaches IoU ≥ 0.5; **mean IoU** is
the average IoU of those matched nuclei (segmentation tightness of detected objects). Object
depth (**z-centroid**) is reported in micrometres using the acquisition z-spacing
(voxel_z_um = 0.5 µm, read from `processing_parameters.csv`); evaluation anisotropy was fixed
at 1.0 (metadata anisotropy intentionally ignored). **Contrast-to-noise ratio (CNR)** is
computed per nucleus from the intensity image. Identical ground-truth masks (derived from the
fully preprocessed volumes) were used for every condition, so raw-vs-preprocessed differences
reflect only the image data, not the labels.

---

## Figures

### Figure A — Average precision vs IoU threshold (raw vs fully preprocessed, all models)
**Files:** `raw_vs_preprocessed_4model_eval.png` (final) / `raw_vs_preprocessed_PARTIAL_preview.png`
(live preview); data in the matching `.csv`.

*What it shows.* AP(τ) over IoU thresholds τ = 0.5–0.95 (step 0.05) for each of the four base
models, fine-tuned and evaluated on fully **preprocessed** stacks (solid) versus on **raw**
stacks (dashed). Colour encodes the base model; line style encodes the training/imaging
condition. The curve's leftmost point (τ = 0.5) is the headline AP@0.5; the rightmost
(τ = 0.95) reflects sub-voxel boundary agreement. Both conditions use the same 25 stacks,
ground-truth masks and 3D protocol, so the vertical gap between a model's solid and dashed
curve is the accuracy lost by working from raw, scattering-/attenuation-degraded data.

**Legend.**
> **Figure A. Preprocessing improves 3D nuclei segmentation accuracy across Cellpose base
> models.** Average precision (AP = TP/(TP+FP+FN), averaged over 25 held-out stacks;
> 8,266 ground-truth nuclei) as a function of IoU matching threshold, for four Cellpose base
> models fine-tuned for 200 epochs on an identical training set. Solid lines: models trained
> and evaluated on fully preprocessed stacks (black-reference + z-attenuation correction +
> denoising). Dashed lines: the same base models trained and evaluated on raw stacks. Colour
> denotes base model (cpsam, cpsam_v2, cpdino, cpdino-vitb). All evaluations are 3D (`do_3D`)
> against identical ground-truth masks; AP is the Cellpose single-threshold convention, not
> COCO mAP. Preprocessing raises AP@0.5 by ≈0.10 in 3D (e.g. cpsam 0.712→0.810).

### Figure B — Per-model AP vs IoU threshold
**Files:** `model_<name>/eval_25stacks/eval_metrics.png` (one per model); data in
`eval_metrics.csv`.

*What it shows.* The AP(τ) curve for a single model on the 25-stack 3D evaluation (volume
mode). The in-training version of this plot (`model_<name>/loss_curve.png`'s sibling produced
during training) overlays 2D-slice and 3D-volume curves; the 25-stack evaluation reported here
is 3D volume only.

**Legend.**
> **Figure B. Average precision versus IoU threshold for the <model> model.** AP(τ) on 25
> held-out 3D stacks (8,266 nuclei), IoU thresholds 0.5–0.95. AP decreases monotonically with
> threshold as the matching criterion tightens; the gentle slope to ≈τ=0.85 indicates most
> detected nuclei are segmented with high boundary fidelity, with the drop beyond τ=0.9
> reflecting sub-voxel disagreement.

> **Final 25-stack AP@0.5 (all four models).** Preprocessed: cpdino 0.814, cpsam 0.810,
> cpsam_v2 0.794, cpdino-vitb 0.789. Raw: cpsam 0.712, cpdino 0.711, cpdino-vitb 0.705,
> cpsam_v2 0.696. Per-model preprocessing gain (Δ AP@0.5): cpsam +0.098, cpsam_v2 +0.098,
> cpdino +0.103, cpdino-vitb +0.084 (mean ≈ +0.096).

### Figure C — Accuracy and mean IoU vs object depth (z-centroid)
**Files:** `model_<name>/eval_25stacks/accuracy_vs_zcentroid.png`; data in
`accuracy_vs_zcentroid.csv` (`bin_center` µm, `n`, `accuracy`, `mean_iou`).

*What it shows.* Detection accuracy (fraction of GT nuclei matched at IoU ≥ 0.5) and mean IoU
of matched nuclei, binned by nuclear depth in micrometres (range ≈ 5–111 µm). This isolates
depth-dependent signal loss: in scattering/attenuating spheroids, nuclei deeper in z have
lower signal, so a decline in accuracy/IoU with depth quantifies how far into the spheroid a
model remains reliable — and how much preprocessing extends that depth.

**Legend.**
> **Figure C. Segmentation accuracy as a function of nuclear depth.** Detection accuracy
> (fraction of ground-truth nuclei matched at IoU ≥ 0.5; left/primary curve) and mean IoU of
> matched nuclei (secondary curve) versus nuclear z-centroid (µm; z-spacing 0.5 µm), binned
> across 25 stacks. Bin counts (n) are tabulated in the accompanying CSV; deep bins with few
> nuclei are noisier. Declining accuracy with depth reflects optical attenuation/scattering in
> the spheroid; comparison of preprocessed versus raw curves shows the depth over which
> preprocessing preserves detectability.

### Figure D — Accuracy and mean IoU vs contrast-to-noise ratio (CNR)
**Files:** `model_<name>/eval_25stacks/accuracy_vs_cnr.png`; data in `accuracy_vs_cnr.csv`
(`bin_center` CNR, `n`, `accuracy`, `mean_iou`).

*What it shows.* The same two metrics binned by per-nucleus CNR (range ≈ 0.1–21), starting at
CNR ≈ 0.1. This makes explicit that low-contrast nuclei (dim and/or deep) are the ones most
often missed, and that accuracy rises steeply with CNR — the mechanistic link between
preprocessing (which raises CNR) and segmentation accuracy.

> ⚠️ **Per-condition CNR caveat.** In these single-model plots CNR is measured on *that
> condition's own image* (raw-CNR for raw, preprocessed-CNR for preprocessed). Because
> preprocessing raises CNR, the same nucleus appears at different CNR in the two conditions, so
> these per-condition plots are **not** directly comparable across raw vs preprocessed — use
> the combined Figure C–D below, which references all objects to a common intrinsic (raw) CNR.

**Legend.**
> **Figure D. Segmentation accuracy as a function of per-nucleus contrast-to-noise ratio
> (CNR).** Detection accuracy (IoU ≥ 0.5) and mean IoU of matched nuclei versus CNR, binned
> from CNR ≈ 0.1 upward across 25 stacks (8,266 nuclei). Accuracy increases monotonically with
> CNR and is lowest for the dimmest nuclei; because preprocessing raises per-nucleus CNR, this
> panel links the image-restoration steps to the accuracy gains in Figure A.

### Figure C–D (combined panel) — Accuracy & mean IoU vs depth and intrinsic CNR
**Files:** `accuracy_vs_depth_and_cnr_4model.png` (4×2 figure); data in
`accuracy_vs_depth_and_cnr_4model.csv` (`row`, `condition`, `model`, `x`, `y`); generated by
`plot_accuracy_panels.py`, which reads the pipeline's native per-model `accuracy_vs_zcentroid.csv`
and `accuracy_vs_intrinsic_cnr.csv` (the `accuracy` and `mean_iou` columns; intrinsic CNR is the
`intrinsic_cnr` column referenced to the raw image). Manuscript-ready combination of Figures C+D;
per-model single-condition versions live in each model dir. (Pre-existing results gained the
`intrinsic_cnr` column via `scripts/backfill_intrinsic_cnr.py` and the `gt_class` column +
apoptotic exclusion via the re-analysis; new `eval_models.py --intrinsic-cnr-from raw
--eval-skip-class apoptotic --classification-csv <predictions.csv>` runs emit both natively.)

*What it shows.* A 4×2 grid — rows = [accuracy vs depth, mean IoU vs depth, accuracy vs intrinsic
CNR, mean IoU vs intrinsic CNR]; columns = preprocessed vs raw; one curve per base model. y-axis
0.5–1.0 (so the spread is visible rather than bunched at 1). **Apoptotic objects are excluded**
from these per-object metrics (`--eval-skip-class apoptotic`); the intrinsic-CNR rows are clipped
at 20 (the >20 tail is <0.4% of objects and dominated by *mitotic* condensed nuclei, not
apoptotic — whose CNR is normal, median ~6). Comparability: CNR is referenced to the raw image
for every object, so a nucleus sits at the same CNR in both columns; z-centroid is geometric and
already common. The depth roll-off is ~3× steeper for raw than preprocessed and is clearest in
the **mean-IoU** rows (detection/recall is lenient and stays high; segmentation tightness is what
degrades with depth in raw).

**Legend.**
> **Figure C–D. Detection accuracy and segmentation tightness versus nuclear depth and intrinsic
> contrast-to-noise ratio, by base model and preprocessing condition.** Detection accuracy
> (fraction of ground-truth nuclei matched at IoU ≥ 0.5; rows 1–2) and mean IoU of matched nuclei
> (rows 3–4) versus nuclear z-centroid (µm) and intrinsic CNR (measured on the raw image, clipped
> at 20), for four Cellpose base models fine-tuned and evaluated on fully preprocessed (left)
> versus raw (right) stacks (25 held-out stacks; z-spacing 0.5 µm). Apoptotic objects are excluded
> (classifier predictions); AP@0.5 (Figure A) is computed on full masks and is unaffected. CNR is
> referenced to the raw image for all objects so the columns are directly comparable; colour
> denotes base model. Raw accuracy and IoU decline with depth (~3× faster than preprocessed in
> IoU) and at low intrinsic CNR, whereas preprocessing holds both high — the mechanism behind the
> AP@0.5 gain in Figure A. Per-bin counts (n) and mean IoU are in the sibling CSVs.

### Figure E — Training/validation loss curves
**Files:** `model_<name>/loss_curve.png` (per model); `loss_curve_comparison.png` (all models).

*What it shows.* Training loss (and held-out test loss where evaluated) versus epoch, per model
and overlaid across the four base models, confirming convergence within 200 epochs and
comparable optimization across base checkpoints.

**Legend.**
> **Figure E. Fine-tuning loss curves.** Training loss versus epoch for each base model over
> 200 epochs (overlaid in `loss_curve_comparison.png`); held-out test loss shown where
> evaluated. All models converge within the training budget, with final losses within a narrow
> band, indicating differences in Figure A reflect base-model capacity rather than incomplete
> training.

---

## Table 1 — AP@0.5 vs published Cellpose benchmarks
**Files:** `benchmark_table.{md,tex,csv}` (regenerate with `scripts/benchmark_table.py`).

**Caption.**
> **Table 1. 3D nuclei segmentation accuracy versus published Cellpose benchmarks.**
> Average precision at IoU 0.5 (Cellpose convention, AP = TP/(TP+FP+FN), averaged per
> image/stack). Published Cellpose 1/3 values are 2D on high-contrast benchmark images;
> Cellpose-SAM reports a superhuman *error rate* (0.163), not AP@0.5. Our values are 3D
> volumetric on attenuating spheroid H2B nuclei (25 stacks, 8,266 nuclei). Preprocessed models
> reach AP@0.5 0.789–0.814, matching or exceeding the published 2D benchmarks despite the
> harder 3D, low-CNR regime; raw fine-tuning trails by ≈0.10 (raw AP@0.5 0.696–0.712;
> per-model Δ 0.084–0.103).

---

## Notes for the writeup
- Quote AP as **Cellpose AP@0.5**, never compared against Cellpose-SAM's 0.163 error rate.
- Published 3D AP@0.5 is essentially unavailable; frame parity against the **2D** published
  numbers and emphasize the harder 3D/low-CNR setting.
- Every datapoint behind every figure is in the sibling `.csv`; the exact eval command is in
  `eval_command.txt` and each model's training recipe in `training_command.txt`.
- Per-object masks for qualitative panels / napari side-by-side: `eval_masks/` (instance),
  `iou_masks/` (per-object IoU), `cnr_masks/` (per-object CNR).
