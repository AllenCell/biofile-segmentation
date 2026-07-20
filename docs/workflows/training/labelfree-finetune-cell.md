---
modality: label-free fluorescence prediction (cell / membrane)
magnification: any
dimensions: 3D
channels:
  - Brightfield / DIC (model input)
  - Fluorescent membrane / cytoplasm (regression target)
sample_type: any BFS project with a fluorescent membrane or cytoplasm channel
expected_runtime: L
gpu_required: true
outcome: |
  Fine-tune the Allen Cell Model (ACM) label-free predictor from your own BFS project so it reproduces your microscope's fluorescent cell/membrane channel from brightfield. Exhaustive recipe: data requirements, the raw-vs-preprocessed experiment, how to choose the loss function (with the stability lessons), how to sharpen boundaries for segmentation, and how to adapt it to a brand-new microscope dataset.
---

# Label-free fine-tune — cell / membrane (ACM)

<!-- bfs:md-only-banner-start -->
> 🌐 **Prefer the styled version?** View it rendered: [interactive HTML page](https://allencell.github.io/biofile-segmentation/latest/workflows/training/labelfree-finetune-cell.html) · [training board](https://allencell.github.io/biofile-segmentation/latest/workflows/training/board.html). Live docs site at <https://allencell.github.io/biofile-segmentation/workflows/training/labelfree-finetune-cell/> after the next deploy.
<!-- bfs:md-only-banner-end -->

This recipe fine-tunes the bundled **Allen Cell Model (ACM)** label-free predictor on your own data. The trainer pairs the brightfield channel (model input) with the fluorescent cell/membrane channel (regression target) from an existing BFS project, fine-tunes the DynUNet backbone, and emits a drop-in `model.ckpt` for the label-free preprocessing path.

It is the cell/membrane twin of [`labelfree-finetune-nuclei`](labelfree-finetune-nuclei.md) — **the code path is identical**, just reading `cyto_channel_index` instead of `nuclei_channel_index` and starting from an ACM (not ANM) checkpoint. The cell and nuclei checkpoints are the **same `monai DynUNet` architecture** (3D, 1→1 channels, strides `[1,2,2,2,2]`, res-block); the only difference is the inference `roi_size` the checkpoint carries (cell ≈ `[16,256,256]` — flatter in z, wider in XY, because cells are bigger than nuclei). So everything you learn for nuclei transfers to cell.

## The one mental model: this is virtual staining, not segmentation

The label-free model is a **3D image-to-image regression** (DynUNet, 1 input channel → 1 output channel). It predicts a *fluorescence-like intensity image* of the membrane/cytoplasm from brightfield — it does **not** output a segmentation. Downstream, **Cellpose segments the predicted fluorescence** to get cell instances.

Two consequences:

1. **L1/MSE optimizes toward the per-voxel conditional median**, which renders membrane edges as smooth intensity *ramps* rather than sharp steps. Cellpose follows intensity gradients, so a ramped edge makes its flows overshoot → **masks inflate**. (Measured on nuclei: matched-object IoU plateaued ~0.70 even with a well-fit model; the same edge-blur mechanism applies to cell.)
2. **The float prediction is contrast-stretched to uint16 before Cellpose** — where the white-point lands controls how much of the membrane-intensity gradient survives (see [Sharpen boundaries without retraining](#sharpen-boundaries-without-retraining-the-out_max_percentile-lever)).

So tighter boundaries come mostly from an **edge-aware loss** + **the seg-eval contrast stretch**, not network capacity.

## What this recipe gives you

- A fine-tuned cell/membrane predictor at `<output_dir>/training/<model_name>/model.ckpt`.
- The exact training config (`config.yaml`), regression metrics (`eval_metrics.csv`), a loss curve, the per-epoch loss table + a frozen recipe (`recipe.md`/`recipe.txt`).
- With `--seg-eval`, an **instance-level** accuracy report on the held-out volumes (`accuracy_vs_iou.csv`) using the project's cell Cellpose model.
- A **raw vs preprocessed** comparison telling you whether z-attenuation is a training-data or preprocessing-pipeline property for your scope.

## Data requirements (transfers from the nuclei experiments)

| Question | Practical answer |
|---|---|
| How many volumes? | ~20+ 3D scenes for a usable fine-tune. More independent scenes/timepoints help recall at depth. |
| How many epochs? | **~15** for a fine-tune; watch for overfitting past the test-loss minimum (use `--early-stop-patience` or the epoch snapshots). |
| Crop size? | Defaults to the cell checkpoint's `roi_size` (~`[16,256,256]`). Don't shrink it. |
| Gold masks needed? | Only for `--seg-eval` (instance metrics) and `--oversample-fraction` / `l1_boundary`. The model trains from the fluorescence target alone. |

## Project layout the trainer autodiscovers

```text
/path/to/project/
├── configs/processing_parameters.csv   # cyto_channel_index, nuclei_channel_index, bf_channel_index, voxel_z_um, seg_model_cyto
├── preprocessed/
│   ├── Raw_Crop/                        # --fl-source raw  → cropped-but-otherwise-raw fluorescence
│   │   ├── S0/  S0_C0.tif  S0_C1.tif  …
│   │   └── S1/  …
│   └── BROffsetCorrected_AttenuationCorrected_Denoised_Crop/   # --fl-source preprocessed
│       └── …
└── segmented/                           # gold masks for --seg-eval / oversample / l1_boundary
```

- **Input** channel = `bf_channel_index` (brightfield/DIC). **Target** channel = `cyto_channel_index` (fluorescent membrane/cytoplasm).
- `--fl-source raw` vs `preprocessed` selects the target folder (arbitrary folder names also accepted).
- Multiple `--project-dirs` are pooled, then split by `--test-split` (`--seed` makes the split deterministic).

## Quick start — the recommended recipe

```bash
bfs train_labelfree \
  --project-dirs "/path/to/project" \
  --compartment cell --fl-source preprocessed \
  --init /path/to/acm_v2.ckpt \
  --model-name lf_cell_prep \
  --loss l1 \
  --n-epochs 15 --batch-size 16 \
  --learning-rate 0.0001 --lr-schedule cosine --warmup-frac 0.04 --lr-peak 0.0002 --min-lr-ratio 0.005 \
  --patch-sampling tile --tile-overlap 0 --overlap 0.25 --sw-batch-size 4 \
  --augment True --aug-gamma "'0.9,1.5'" --aug-flip True --aug-rot90 True \
  --seg-eval True --seg-eval-out-max-percentile 99.0 \
  --snapshot-every-n-epochs 5 \
  --test-split 0.1 --seed 0 --gpu True --gpu-device 0
```

> ⚠️ **Pass `--aug-gamma "'0.9,1.5'"` with the literal inner quotes** — Fire parses a bare `0.9,1.5` into a tuple, which the parser rejects.

The trainer reads the backbone arch and `roi_size` **from the checkpoint**, so you don't specify them. For the Nikon 40× WI cell model, `--init` the `cell/epoch_707.ckpt`; it is the same DynUNet as the nuclei `anm`/`epoch_590` model, so the run behaves identically.

## Choosing the loss function (same rules as nuclei)

`--loss` is the most consequential knob, and the lessons carry over from the nuclei experiments because the losses are compartment-agnostic:

| `--loss` | What it does | Stability | When to use |
|---|---|---|---|
| **`l1`** (default) | MAE | **Rock solid** | Always start here. |
| `mse` | Mean squared error | Solid | Rarely better than L1. |
| **`l1_grad`** | `L1 + grad_weight·\|∇pred − ∇target\|` | **Stable** | Recommended **edge-aware** loss — sharpens membrane edges via gradients, none of the SSIM fragility. Start `--grad-weight 0.2`; pair with `--grad-clip-norm 1.0`. |
| **`l1_boundary`** | `Σ(w·\|pred−target\|)/Σ(w)`, `w` heavy on cell rims, from the FL instance masks | **Stable** | Mask-based edge-awareness (needs gold masks). `--boundary-weight-alpha 3.0 --boundary-weight-sigma 2.0`. |
| `l1_msssim` | `L1 + msssim_weight·(1 − SSIM)` | **Unstable — caution** | **Diverges** in our runs at almost every setting. Avoid; if you must, `--msssim-weight 0.05 --msssim-warmup-epochs 1.0` + lower `--lr-peak` + `--grad-clip-norm 1.0`, and watch the per-epoch loss for divergence. |

See the nuclei recipe's [loss section](labelfree-finetune-nuclei.md#choosing-the-loss-function-read-this-before-anything-fancy) for the full why (the SSIM-divergence saga and the boundary-conformance ceiling).

## Train it — raw vs preprocessed

```bash
# (A) raw fluorescence — model learns z-attenuation
bfs train_labelfree --project-dirs "/path/to/project" --compartment cell \
  --fl-source raw --init /path/to/acm_v2.ckpt --model-name lf_cell_raw --gpu-device 0

# (B) preprocessed fluorescence — z-attenuation corrected upstream
bfs train_labelfree --project-dirs "/path/to/project" --compartment cell \
  --fl-source preprocessed --init /path/to/acm_v2.ckpt --model-name lf_cell_prep --gpu-device 1
```

**Why two runs?** Membrane signal dims with depth. Run (A) reproduces that falloff from brightfield end-to-end; run (B) trains a flat-in-z target and leaves attenuation to preprocessing. Comparing the two `eval_metrics.csv` tables tells you **where z-attenuation lives** for your microscope.

**From scratch** (random init; only with a large dataset):

```bash
bfs train_labelfree --project-dirs "/path/to/project" --compartment cell \
  --init scratch --model-name lf_cell_scratch --gpu-device 0
```

## Training stability & avoiding divergence

Watch the live `epoch N/M train_loss=… test_loss=… lr=…` line:

- **Healthy:** `train_loss` descends smoothly.
- **Diverging:** `train_loss` *climbs* as the cosine LR ramps — the edge-aware-loss failure mode. Stop and lower the loss weight and/or `--lr-peak`.
- `--grad-clip-norm 1.0` clips the global grad-norm before each step (cheap insurance for any sharp loss; off by default).

## Sharpen boundaries without retraining: the `out_max_percentile` lever

Before Cellpose, the float prediction is contrast-stretched to uint16: below the modal noise floor → 0, at/above the `out_max_percentile`-th percentile → 65535. With the default `99`, the brightest **top 1%** of voxels saturate (membrane cores flatten, losing their gradient). Raising the white-point keeps more of the edge gradient:

```bash
--seg-eval-out-max-percentile 99.5   # only top 0.5% saturate
--seg-eval-out-max-percentile 99.9   # only top 0.1% saturate
```

A **free, no-retrain knob** — sweep it on your held-out volumes before reaching for a fancier loss.

## Cell-specific dependency note

The ACM family has multiple released backbones: **`acm_v2`** uses a plain `monai DynUNet` (torch + monai only — the no-extra-deps path, like the Nikon `cell/epoch_707.ckpt`). **`acm_v3`/`acm_v4`** use `cyto_dl` backbones (`ZAwareDynUNet`/`HieraMAE`) and require **`cyto_dl` installed** to fine-tune. From-scratch always uses the plain DynUNet, so it needs no extra deps.

## Outputs

Each run writes to `<output_dir>/training/<model_name>/`:

| File | Purpose |
|---|---|
| `model.ckpt` | Fine-tuned checkpoint — drop into the label-free preprocessing path. |
| `config.yaml` | Inference/backbone config saved with the trained checkpoint. |
| `training_set.csv` | Frozen record of the staged train/test split. |
| `eval_metrics.csv` | **Image** regression metrics (psnr, pearson, mse, ssim, mae). |
| `accuracy_vs_iou.csv` | **Instance** AP at IoU 0.5–0.9 (with `--seg-eval`, using the project's cell Cellpose model). |
| `accuracy_vs_depth_and_cnr.csv`, `z_profile.*` | Accuracy vs depth (µm) and CNR. |
| `loss_curve.png` + `training_report.md/json` | Per-epoch loss, convergence/overfit. |
| `snapshots/` | Periodic epoch checkpoints (`--snapshot-every-n-epochs`). |
| `recipe.md` / `recipe.txt` | Generated recipe (resolved request + exact CLI). |
| `predictions/` | Predicted cell stacks (uint16; float32 with `--seg-eval-save-float32`). |

## Eval and model selection

Rank by **instance** quality first, image metrics second:

1. **AP@0.5 and median matched IoU** (`accuracy_vs_iou.csv`) — does the predicted-then-segmented cell overlap the truth? (Losses aren't train-loss-comparable; compare on AP/IoU.)
2. **Pearson** (image) — structural agreement; a collapse means the run degraded — discard it.
3. **PSNR / SSIM** — fidelity tie-breakers.

For raw-vs-preprocessed, pick the source that wins on AP@0.5 **and** Pearson, and deploy that model against the matching input source.

## Adapting this to your own microscope dataset

1. **Set the channel indices** in `processing_parameters.csv`: `bf_channel_index` (input) and `cyto_channel_index` (target). Swapping them trains the model backwards.
2. **Set `voxel_z_um`** and the cell Cellpose model (`seg_model_cyto`) so `--seg-eval` segments correctly.
3. **Provide cell gold masks** under `segmented/…/<stem>_cp_masks.tif` for instance metrics / oversampling / `l1_boundary`. No masks → image metrics only.
4. **Pick the loss:** start `--loss l1`; if boundaries are too loose, try `--loss l1_grad --grad-weight 0.2 --grad-clip-norm 1.0`.
5. **Run the raw-vs-preprocessed pair** to decide where z-attenuation lives for your optics.
6. **Sweep `--seg-eval-out-max-percentile`** (99 / 99.5 / 99.9) — often the cheapest boundary win.
7. **Deploy** the winner, then validate on a fresh scene.

## Deploy

Point the label-free preprocessing step at the winning checkpoint (set the label-free model path to `<output_dir>/training/<model_name>/model.ckpt`). The fine-tuned model predicts the membrane/cytoplasm channel from brightfield exactly like the bundled ACM, feeding straight into cell segmentation.

## Verification checklist

- [ ] The run reports non-zero staged train/test volumes (autodiscovery found cell pairs from `cyto_channel_index`).
- [ ] `train_loss` **descends** over epochs (no climbing/divergence).
- [ ] `eval_metrics.csv` Pearson is healthy (≳0.7).
- [ ] With `--seg-eval`, `accuracy_vs_iou.csv` AP@0.5 is meaningfully above zero.
- [ ] The chosen `model.ckpt` loads in the label-free preprocessing path without an architecture mismatch.

## Common pitfalls

- **Nuclei vs cyto confusion** — `--compartment cell` reads `cyto_channel_index`, not `nuclei_channel_index`.
- **Reaching for `l1_msssim` first** — it diverges; use `l1_grad` for an edge-aware loss.
- **`--aug-gamma 0.9,1.5` unquoted** — Fire turns it into a tuple; use `--aug-gamma "'0.9,1.5'"`.
- **Wrong channel indices** — swapped `bf_channel_index`/`cyto_channel_index` trains the model backwards.
- **`acm_v3`/`acm_v4` without `cyto_dl`** — fine-tuning those backbones needs `cyto_dl`; use `acm_v2` or from-scratch otherwise.
- **Mixing fluorescence sources** — evaluate each model on the same source (raw/preprocessed) it was trained on.
- **Saturated cores ≠ network problem** — flat-topped cells in `predictions/` are the uint16 contrast stretch; tune `--seg-eval-out-max-percentile`.

## Next steps

- Train the nuclei predictor with [`labelfree-finetune-nuclei`](labelfree-finetune-nuclei.md).
- Compare against the cyto-dl baseline in [`labelfree-finetune-vs-cytodl`](labelfree-finetune-vs-cytodl.md).
- Deploy the winning model in a full label-free pipeline via [`zeiss-20x-labelfree-epithelium`](zeiss-20x-labelfree-epithelium.md).
