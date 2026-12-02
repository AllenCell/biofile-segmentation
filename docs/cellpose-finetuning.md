# Fine-Tuning Cellpose Models

This guide walks through fine-tuning a custom [Cellpose](https://github.com/MouseLand/cellpose)
model on **your own 3D data** using the `bfs train` command, then using the result for
segmentation. Every step has a runnable example — replace the example paths with your own.

## Overview

BFS segments with Cellpose. When the stock `cpsam` model under-performs on your microscope,
marker, or sample, you can **fine-tune** it on a handful of corrected 3D masks and plug the
result straight back into `bfs segment`.

Cellpose models are fundamentally **2D**. "3D training" means slicing each 3D volume into 2D
planes (XY, plus the orthogonal YZ and XZ views), training on those 2D images, and then
running inference in 3D with `do_3D=True` — exactly how BFS already calls Cellpose. `bfs train`
automates the slicing, training, evaluation, and record-keeping.

**When to fine-tune** (vs. just tuning `flow_threshold` / `diameter` with `cpsam`):

- Nuclei/cells are systematically split, merged, or missed and parameter tuning doesn't fix it.
- A new marker, magnification, or modality the stock model never saw.
- You already have a few **corrected** 3D masks (e.g. from a BFS segmentation run you cleaned up).

## Prerequisites

- BFS installed with **cellpose ≥ 4.2.1.1** (see [Installation](installation.md)).
- A **CUDA GPU**. Cellpose training is impractically slow on CPU; `bfs train` warns if no GPU
  is visible.
- A set of **(image, mask) pairs**: 3D intensity volumes and matching 3D label masks
  (`uint16`/`uint32` TIFFs where each object is a distinct integer). These typically come from
  a BFS segmentation run whose masks you've curated.

## Step 1 — Prepare your dataset

`bfs train` discovers training pairs **directly from the filesystem** (no CSV). In each
dataset directory it finds masks by suffix and pairs each to its image by shared stem:

| Compartment | Image file(s) | Mask file |
|-------------|---------------|-----------|
| `nuclei` (default) | `<stem>.tif` | `<stem>_masks.tif` |
| `cell` | `<stem>_nuclei.tif` **and** `<stem>_cell.tif` | `<stem>_masks.tif` |

So a minimal nuclei dataset directory looks like:

```text
/data/finetune/nuclei_set/
├── T0001.tif          # 3D intensity volume (Z, Y, X)
├── T0001_masks.tif    # 3D label mask     (Z, Y, X)
├── T0002.tif
├── T0002_masks.tif
└── ...
```

To cut, clean and review crops from a segmented timelapse and stage only the verified ones, use
`bfs make_train_crops` / `bfs review_train_crops` / `bfs stage_train_crops` — see
[Curating Fine-Tuning Crops](finetune-crop-review.md). Masks with merges, splits or leaks must not
be trained on.

Or stage them yourself — e.g. copy a BFS project's curated masks from
`segmented/nuclei/` next to the matching `preprocessed/` images and rename them to the
convention above. Suffixes are configurable (`--mask-suffix`, `--image-suffix`,
`--nuclei-suffix`, `--cell-suffix`) if your exports already use a different naming scheme.

**Pool multiple projects** into one training set by passing several directories — the pairs
are combined:

```bash
--dataset-dirs /data/finetune/exp_a,/data/finetune/exp_b,/data/finetune/exp_c
```

## Step 2 — A minimal training run

```bash
bfs train \
  --dataset-dirs /data/finetune/nuclei_set \
  --compartment nuclei \
  --base-model cpsam \
  --model-name H2B_3D_v1 \
  --anisotropy 3 \
  --n-epochs 100 \
  --output-dir /analysis/finetune \
  --gpu
```

- `--base-model` — the model to start from: any cellpose 4.2 built-in (`cpsam`, `cpsam_v2`,
  `cpdino`, `cpdino-vitb`) or a path to an existing custom model.
- `--anisotropy` — ratio of Z spacing to XY spacing (e.g. `3` for 1.0 µm XY / 3.0 µm Z). This
  must match your acquisition; it controls how the orthogonal (YZ/XZ) planes are resampled.
- `--planes` — which planes to slice (default `YX,YZ,XZ`; use `YX` only for near-isotropic or
  single-plane training).

The run writes everything under `<output-dir>/training/<model-name>/`:

```text
/analysis/finetune/training/H2B_3D_v1/
├── training_set.csv          # the exact slices used (single source of truth)
├── train/                    # staged 2D image+mask crops
├── test/                     # held-out 2D crops
├── models/H2B_3D_v1          # the fine-tuned weights  <-- use this for segmentation
├── loss_curve.png            # train/test loss per epoch
├── eval_metrics.csv          # AP@IoU on the held-out split
└── eval_metrics.png
```

`training_set.csv` records one row per staged slice — `volume, plane, slice_index, n_objects,
height, width, z_dim`, plus per-class counts — so the training set is fully reproducible and
auditable.

## Step 3 — Cut training time with smart slice selection

A 3D stack produces far more 2D slices than a fine-tune needs. These filters (all composable)
keep only the informative ones:

**Object-count range** — drop near-empty or pathologically crowded slices:

```bash
bfs train ... --min-objects-per-slice 3 --max-objects-per-slice 60
```

**Global budget + plane composition** — cap the *total* number of slices across all FOVs and
control the XY/YZ/XZ mix (fractions need not sum to 1; they're normalized):

```bash
bfs train ... --total-slices 800 --frac-xy 0.5 --frac-yz 0.25 --frac-xz 0.25
```

**Class-aware selection** (if you have BFS classification results) — `bfs train` auto-discovers
`classification/predictions.csv` in each mask's project and joins it by `object_id` + timepoint:

```bash
# Skip slices crowded with apoptotic cells; over-represent slices containing mitotics;
# require at least 30% of the selected slices to contain a metaphase object.
bfs train ... \
  --skip-class "apoptosis>3" \
  --boost-class "metaphase>=2" \
  --frac-class "metaphase>=1:0.3"
```

`--boost-class` does **prioritized sampling** (rare phenotypes are picked first when capping),
not duplication. Rules are `class OP threshold` strings (`>`, `>=`, `<`, `<=`, `==`).

## Step 4 — Cell (cytoplasm) models

Cytoplasm models segment best with two channels (cytoplasm + nuclei). Use
`--compartment cell`; `bfs train` composites `<stem>_nuclei.tif` and `<stem>_cell.tif` into a
2-channel volume for you:

```bash
bfs train \
  --dataset-dirs /data/finetune/cell_set \
  --compartment cell \
  --base-model cpsam \
  --model-name CAAX_3D_v1 \
  --anisotropy 3 \
  --output-dir /analysis/finetune \
  --gpu
```

## Step 5 — Evaluate the model

By default `bfs train` reports **slice-level** 2D average precision on the held-out split.
Because the model is ultimately used in 3D, you can also (or instead) evaluate **volumetrically**:

```bash
bfs train ... --eval-mode both
```

`--eval-mode`:

- `slice` — 2D AP@IoU on held-out slices (fast; default).
- `volume` — runs the model on held-out **whole volumes** with `do_3D=True` and matches
  predicted objects to ground truth in 3D.
- `both` — reports each.

Volumetric mode additionally writes a per-object breakdown so you can see *where* the model
struggles:

```text
volumetric_object_eval.csv      # gt_label, matched, best_iou, z_centroid, cnr per object
accuracy_vs_zcentroid.png       # detection accuracy & mean IoU vs depth (bottom → top)
accuracy_vs_cnr.png             # accuracy & mean IoU vs contrast-to-noise ratio
```

These reveal, e.g., accuracy falling off for deep (high z-centroid) or low-contrast (low CNR)
nuclei — useful for deciding whether to add more training data of that kind.

## Step 6 — How many masks do I actually need?

`bfs train_sweep` trains the same recipe at increasing dataset sizes against a fixed held-out
set and plots accuracy vs. the amount of training data, so you can spot the plateau:

```bash
bfs train_sweep \
  --dataset-dirs /data/finetune/nuclei_set \
  --sizes 0.1,0.25,0.5,1.0 \
  --base-model cpsam \
  --model-name H2B_3D \
  --eval-mode volume \
  --gpu-devices 0,1,2,3 \
  --output-dir /analysis/finetune
```

- `--sizes` — fractions of the available training slices (or absolute counts, e.g. `100,200,400`).
- `--gpu-devices` — Cellpose training itself runs on a **single** GPU, but the independent
  per-size runs are distributed across the listed devices (one run per GPU).

Outputs land under `<output-dir>/training/<model-name>_sweep/`:

```text
sweep_results.csv                 # n_train_images, n_train_objects, ap_slice/ap_volume per size
learning_curve_vs_images.png      # AP/IoU vs number of training images
learning_curve_vs_objects.png     # AP/IoU vs number of training mask objects
```

When the curve flattens, you've hit the point of diminishing returns — more masks won't help much.

## Step 7 — Use your fine-tuned model

The saved weights (`.../models/<model-name>`) plug straight into segmentation via the same
custom-model path described in [CLI Usage → Custom Cellpose models](cli.md#custom-cellpose-models-from-cli):

```bash
bfs segment \
  --input-path /analysis/experiment_001/preprocessed/Raw_Crop/experiment_001_S0 \
  --output-dir /analysis/experiment_001 \
  --channel 1 \
  --seg-model-nuc /analysis/finetune/training/H2B_3D_v1/models/H2B_3D_v1 \
  --seg-nuclei-method 3d_flows \
  --gpu
```

## Output reference

| Artifact | Description |
|----------|-------------|
| `models/<model-name>` | Fine-tuned Cellpose weights — pass to `bfs segment --seg-model-nuc/--seg-model-cyto`. |
| `training_set.csv` | One row per staged slice (FOV, plane, object & per-class counts, dims). Single source of truth for the training set. |
| `loss_curve.png` | Train/test loss per epoch. |
| `eval_metrics.csv` / `.png` | Average precision at IoU 0.5/0.75/0.9 for the chosen eval mode(s). |
| `volumetric_object_eval.csv` | Per-object 3D match outcome with z-centroid and CNR (volume/both eval). |
| `accuracy_vs_zcentroid.png`, `accuracy_vs_cnr.png` | Accuracy & mean IoU binned by depth and contrast. |
| `sweep_results.csv`, `learning_curve_*.png` | (sweep) accuracy vs. amount of training data. |

## Tips and pitfalls

- **Match `--anisotropy` to your acquisition.** It governs how the YZ/XZ planes are resampled;
  a wrong value distorts the off-axis training slices.
- **A GPU is required in practice.** Training on CPU is unusably slow (and `bfs train` warns).
- **Let Cellpose normalize.** Feed raw or lightly-preprocessed intensities; don't pre-binarize.
- **Hold out whole volumes for honest 3D numbers.** The train/test split keeps test volumes
  intact so `--eval-mode volume` reflects real `do_3D=True` inference.
- **Start from `cpsam`** unless you have a reason to prefer another built-in; it's the BFS default.
- **Curate before you train.** A few dozen *clean* masks beat hundreds of noisy ones
  ([Curating Fine-Tuning Crops](finetune-crop-review.md)).

## See also

- [Curating Fine-Tuning Crops](finetune-crop-review.md) — cut, clean, review and stage training crops.
- [Label-free fine-tuning: nuclei](workflows/training/labelfree-finetune-nuclei.md) and
  [cell/membrane](workflows/training/labelfree-finetune-cell.md) — fine-tune the brightfield-to-fluorescence
  models with `bfs train_labelfree` (this guide covers Cellpose segmentation models only).
- [CLI Usage](cli.md) — full `bfs train` / `bfs train_sweep` flag reference and custom-model usage.
- [Parameter Guide](BFS2_Parameter_Guide.md) — segmentation parameters for the inference side.
