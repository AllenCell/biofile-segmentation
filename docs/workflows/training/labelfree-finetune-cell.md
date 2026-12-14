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

This recipe fine-tunes the bundled **Allen Cell Model (ACM)** label-free predictor on your own data. The trainer pairs the brightfield channel (model input) with the fluorescent cell/membrane channel (regression target) from an existing BFS project, fine-tunes the DynUNet backbone, and emits a drop-in `<model_name>_epoch<NNN>.ckpt` for the label-free preprocessing path.

It is the cell/membrane twin of [`labelfree-finetune-nuclei`](labelfree-finetune-nuclei.md) — **the code path is identical**, just reading `cyto_channel_index` instead of `nuclei_channel_index` and starting from an ACM (not ANM) checkpoint. The cell and nuclei checkpoints are the **same `monai DynUNet` architecture** (3D, 1→1 channels, strides `[1,2,2,2,2]`, res-block); the only difference is the inference `roi_size` the checkpoint carries (cell ≈ `[16,256,256]` — flatter in z, wider in XY, because cells are bigger than nuclei). So everything you learn for nuclei transfers to cell.

## The one mental model: this is virtual staining, not segmentation

The label-free model is a **3D image-to-image regression** (DynUNet, 1 input channel → 1 output channel). It predicts a *fluorescence-like intensity image* of the membrane/cytoplasm from brightfield — it does **not** output a segmentation. Downstream, **Cellpose segments the predicted fluorescence** to get cell instances.

Two consequences:

1. **L1/MSE optimizes toward the per-voxel conditional median**, which renders membrane edges as smooth intensity *ramps* rather than sharp steps. Cellpose follows intensity gradients, so a ramped edge makes its flows overshoot → **masks inflate**. (Measured on nuclei: matched-object IoU plateaued ~0.70 even with a well-fit model; the same edge-blur mechanism applies to cell.)
2. **The float prediction is contrast-stretched to uint16 before Cellpose** — where the white-point lands controls how much of the membrane-intensity gradient survives (see [the `out_max_percentile` lever](#the-out_max_percentile-lever-lower-it-dont-raise-it) — and note the measured answer is to LOWER it, not raise it).

So tighter boundaries come mostly from an **edge-aware loss** + **the seg-eval contrast stretch**, not network capacity.

## What this recipe gives you

- A fine-tuned cell/membrane predictor at `<output_dir>/training/<model_name>/<model_name>_epoch<NNN>.ckpt` (the epoch is the best-test-loss one, e.g. `c_finetune_epoch092.ckpt`).
- The exact training config (`config.yaml`), regression metrics (`eval_metrics.csv`), a loss curve, the per-epoch loss table + a frozen recipe (`recipe.md`/`recipe.txt`).
- With `--seg-eval`, an **instance-level** accuracy report on the held-out volumes (`accuracy_vs_iou.csv`) using the project's cell Cellpose model.
- A **raw vs preprocessed** comparison telling you whether z-attenuation is a training-data or preprocessing-pipeline property for your scope.

## Run the published example

The example dataset is the 43 volumes that the published cell model `c_l1gbdice_nogate` pooled: 39 trained and 4 held out. That model is `Nikon_40x_WI_l1grad_boundary/cell/c_l1gbdice_nogate_epoch092.ckpt` (sha256 `5ea962862b5ecf87ffca271fe2c6048a5906205253ade847de18a9df4be81156`), the label-free cell model of Figure S1 and of the Figure 1 label-free channels. The two projects it pooled were processed with different settings, so the recipe ships them as two examples:

- **The default example**: 18 wells of plates 3500008807, 3500008811, 3500008816 and 3500008817 (Nikon0, 305 planes at 0.162 × 0.162 × 0.5 µm, 1192 × 1192 px; 1450 × 1450 for plate 3500008807). The published run had no cell target for `002_3500008811_20260623_B2_2` (its C0 denoised target is missing) or `005_3500008817_20260622_B2_5` (its black-reference step failed: a 2048 × 2048 reference against the 1192 × 1192 raw, with no crop region), so neither is listed. The one-scene test is the held-out well `s3://allencell/aics/bfs2_segmentation_tracking_datasets/raw_nd2/3500008816/3500008816_20260624_B2_1.nd2`.
- **The named example `caax`**: the 25 scenes of `3500008161_20251118_Nikon1_25.23_40.6.nd2` (Nikon1, 305 × 2048 × 2048, one timepoint), project `CAAX_FineTuning`.

Both have 4 channels (488 = CAAX membrane, 640 = H2B nuclei, a third channel, TL = brightfield). The images and the three black references are publicly readable: BFS reads them anonymously when no AWS credentials are set.

> **Draft.** These settings were re-authored on 2026-11-17 from the published run records and have not been run with current BFS yet. The shipped settings name the two Cellpose models of the gold masks by their public URLs (table below), so the segment stage uses the models that made the published masks.

The default example's processing is the nuclei recipe's (the same wells, the same runs):

| Step | What ran | Record |
|---|---|---|
| Crop | each well's object-count 3D bounding box (115 %), carried per row in both file lists | the published file list `file_list_20260718_214824.csv` (project `no_batch_norm_trainingset`); every box was checked pixel-exact against the public raw |
| Black reference | image mode, 100 ADU offset, channels 0 and 1; `Br_20260616.nd2` for plate 3500008807 and `br_20260622.nd2` for the other plates, per row | the same file list |
| Z attenuation | `exp` on channels 0 and 1, trusting the crop's Z extent, 60 px debris mask | the four plate runs of 2026-07-16 (`bfs batch`, bfs2 2.26.1 on source commit `04a51265a`): each config snapshot equals its logged CSV block |
| Denoise | Cellpose 3 `denoise_cyto3` of channels 0 and 1 on the black-reference + attenuation output, constant recast per plate (`const_ch0/1_raw_max`, `out_min`, `out_max`, per row) | the same snapshots; they differ only in the recast |
| Gold masks | `3d_flows` on the denoised crops: nuclei (C1) with `H2B_3D_compare_cpdino`, cells (C0) with `cpsam_20250930_083829`, flow threshold 0, cellprob 0, minimum size 1000 and 2000, `nuclei_by_cell` | `processing_parameters_20260718_221900.csv` (BFS2 2.27.0), equal to its logged block |

`bfs2.tools.batch_norm` measured each plate's recast. Plates 3500008807 and 3500008816 were then re-recast to a uniform 5000 black point by a script outside BFS, and their rows carry the resulting `out_min`; plates 3500008811 and 3500008817 never were. `seg_roi_min_size` is 10000, the value the run used (BFS 2.27.0 laid its request default over the CSV's 1000).

The `caax` example reproduces project `CAAX_FineTuning`: preprocessing by 25 one-scene CLI runs of BFS2 2.30.1 on 2026-08-09, whose logged CSV blocks equal `F3-H_nearest_snapshot_20260809_150911.csv` apart from the black reference, the file list and the scene; segmentation in three rounds that day with identical settings apart from worker counts. Its settings override the recipe's with:

| | `caax` | default example |
|---|---|---|
| Black reference | `br_20251118_Nikon1.nd2` | per plate, above |
| Denoise recast | `selfcal` | constant, per plate |
| Cellprob threshold, nuclei / cells | −3 / −4 | 0 / 0 |
| Segmentation downsample | 2 | 1 |
| Percentile stretch (3D flows) | 1–99 | 1–90 |
| Nuclei minimum size | 200 | 1000 |
| Boundary mode | `reassign` | `none` |
| ROI padding, ROI percentile | 1,1,1 and 95 | 5,8,8 and 85 |
| Keep cells without a nucleus | yes | no |

`seg_nuclei_niter` is 0 and `seg_roi_min_size` 10000, the values BFS 2.30.1 ran: its segmentation request overrode the CSV's 1000 and 1000. The scenes' crop boxes are in no file list: each comes from the one `configs/detected_crops.csv` row whose extent equals that scene's `Raw_Crop` stack, and each was checked pixel-exact against the public raw. The runs used `voxel_xy_um` 0.161888 (anisotropy 3.0885) carried over from the 3500008816 project, although the file records 0.1625 µm; the example keeps the run's value, which sets the segmentation anisotropy and the selfcal debris area. In both examples, settings BFS added after these runs are set so that the code runs as it did then: `seg_tile_grid=cellpose`, `seg_roi_extend_dim_edges=False`, `zatt_debris_clamp_fit_end=False`, and a blank `zatt_debris_area_max_um2`. Code changes that have no setting remain, so compare a run with the archived stages before relying on it.

```bash
bfs recipes prepare labelfree-finetune-cell my-labelfree-finetune-cell
# first one scene, to test the settings:
bfs batch my-labelfree-finetune-cell/configs/processing_parameters.csv my-labelfree-finetune-cell/paths_csv/file_list.csv \
  --output-dir my-labelfree-finetune-cell --stages preprocess,segment --gpu=True
# then the 18 wells:
bfs batch my-labelfree-finetune-cell/configs/processing_parameters.csv my-labelfree-finetune-cell/paths_csv/file_list_full.csv \
  --output-dir my-labelfree-finetune-cell --stages preprocess,segment --gpu=True
# and the 25 scenes of plate 3500008161, with their own settings:
bfs batch my-labelfree-finetune-cell/examples/caax/configs/processing_parameters.csv \
  my-labelfree-finetune-cell/examples/caax/paths_csv/file_list.csv \
  --output-dir my-labelfree-finetune-cell/examples/caax --stages preprocess,segment --gpu=True
```

Run the lists with `bfs batch`: it applies each row's black reference, crop box and recast. Denoising needs the Cellpose 3 environment (`cp3_python` or `cp3_env_path` in each project's settings). The recipe sets the gold-mask models below in both projects, by their public URLs in the paper's data release; segmentation downloads each once into the Cellpose model cache and refuses a file whose sha256 differs:

| Setting | Model | Public URL (pinned by sha256) |
|---|---|---|
| `seg_model_nuc` | `H2B_3D_compare_cpdino` | `https://s3.us-east-1.amazonaws.com/allencell/aics/bfs2_segmentation_tracking_datasets/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/models/cellpose_models/H2B_3D_compare_cpdino#sha256=614022963be86e765802c14bf13aedb3dc6130b074edec87c409f80284027acc` |
| `seg_model_cyto` | `cpsam_20250930_083829` | `https://s3.us-east-1.amazonaws.com/allencell/aics/bfs2_segmentation_tracking_datasets/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/models/cellpose_models/cpsam_20250930_083829#sha256=f9807c3daf11569c11baff58d281073fb17328558292048e20e452e3f453af34` |

In the GUI, open `my-labelfree-finetune-cell` as the project; in the Claude window, ask to use recipe `labelfree-finetune-cell`. Expected results, from the published runs: on the test scene, `preprocessed/Raw_Crop/3500008816_20260624_B2_1_S0/` (C0, C1, C3) and `preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop/3500008816_20260624_B2_1_S0/` (C0, C1), each 222 × 823 × 793 voxels, and gold masks with 255 cells (C0) and 188 nuclei (C1); on `caax` scene 0, stacks of 305 × 994 × 916 voxels and masks with 332 cells and 310 nuclei.

<a id="train-the-published-model"></a>

### Train the published model

Training is a command, not a pipeline stage. This is the command the published run executed (the first line of its log, and its `provenance_run` record), with this recipe's two projects. The `Reproduce this run` line of that run's `recipe.txt` is not it: it omits `--holdout-stems` and `--cnr-gate False`.

```bash
bfs train_labelfree \
  --project-dirs my-labelfree-finetune-cell,my-labelfree-finetune-cell/examples/caax \
  --init /path/to/Nikon_40x_WI_case1/cell/epoch_707.ckpt \
  --compartment cell --fl-source BROffsetCorrected_AttenuationCorrected_Denoised_Crop --use-aligned auto \
  --input-suffix _input.tif --target-suffix _target.tif \
  --output-dir my-labelfree-finetune-cell/training_out --model-name c_l1gbdice_nogate \
  --overlap 0.25 --sw-batch-size 4 --patch-sampling tile --tile-overlap 0 \
  --gpu-resident-stacks True --prefetch True \
  --augment True --aug-gamma 0.9,1.5 --aug-flip True --aug-rot90 True --aug-noise-std 0.0 \
  --lr-schedule cosine --warmup-frac 0.04 --lr-peak 0.0002 --min-lr-ratio 0.005 --grad-accum-steps 1 \
  --n-epochs 100 --learning-rate 0.0001 --weight-decay 0.0001 --batch-size 8 \
  --loss l1grad_boundary --grad-weight 0.5 --grad-z-weight 0.5 \
  --boundary-weight-alpha 3.0 --boundary-weight-sigma 2.0 \
  --dice-weight 0.3 --tversky-alpha 0.3 --tversky-beta 0.7 --dice-foreground-pctl 70.0 --tversky-gate mask \
  --holdout-stems 002_3500008817_20260622_B2_2_S0_T0001,004_3500008811_20260623_B2_4_S0_T0001,3500008816_20260624_B2_1_S0_T0001,3500008161_20251118_Nikon1_25.23_40.6_S0_T0001 \
  --eval-every-n-epochs 2 --early-stop-patience 10 --early-stop-min-delta 1e-4 --snapshot-every-n-epochs 10 \
  --cnr-gate False --cnr-gate-min 5 --cnr-gate-min-good-fraction 0.2 --cnr-gate-fl-source raw \
  --oversample-fraction 0.3 --predictions-csv /path/to/classification/predictions.csv \
  --recursive True --gpu True --seed 0 \
  --seg-eval True --seg-eval-out-max-percentile 99.5
```

The published run also passed `--gpu-device 1`, a choice of machine. The 39/4 split is the pinned `--holdout-stems` list: when it is set, `--test-split` and `--seed` do not choose the held-out stacks, and the run's `training_set.csv` lists the 39 that trained (15 wells and 24 scenes). `--seg-eval` segments the predictions with each project's Cellpose models, so set them as above. Two inputs are not public yet:

- `--init`: the released base checkpoint `Nikon_40x_WI_case1/cell/epoch_707.ckpt` (sha256 `ef9d7b00cc7ee656131c3e0f94ae6cd0fe897b9c002f8e9d065506af5ec8af88`).
- `--predictions-csv`: random-forest phase predictions, which `--oversample-fraction 0.3` uses to over-sample non-interphase tiles. The run read the nuclei project's `classification/predictions.csv`, written on 2026-08-23 by `random_forest_classifier_20260814_084058.pkl`, and overwritten on 2026-08-25; plate 3500008161 had no predictions, so the run reached an oversample fraction of 0.163. Without the file, drop both flags: the model still trains, without the boost, and its numbers will differ.

The published run (BFS2 2.31.0, 2026-08-24) trained 39 stacks at 10,731 crops per epoch, kept epoch 92 of 100 (best test loss 0.65439; 1,073,100 crops in all) and scored the 4 held-out stacks at AP@0.5 0.7063, AP@0.75 0.1796 and mAP 0.3450 (`training_report.json`, `accuracy_vs_iou.csv`).

## Follow-along example

Generate this recipe’s small example project, then run its CPU checks from a BFS terminal. These commands work from any parent directory; use a fresh output folder.

```bash
bfs examples prepare bfs-examples --recipe labelfree-finetune-cell
bfs examples dry-run bfs-examples --recipe labelfree-finetune-cell
```

The generated `bfs-examples/labelfree-finetune-cell/` folder contains the actual OME-TIFF images, reference masks, annotations, a ready-to-use `paths_csv/file_list.csv`, and a complete `configs/processing_parameters.csv`. Paths, channels and voxel spacing are filled in for this machine. Read its `README.md` for the matching GUI steps and inspect the JSON/CSV report in `bfs-examples/` after running.

Four paired brightfield/cell fluorescence volumes. The existing training command discovers channel 2 inputs and channel 1 targets, writes three training pairs, holds out example_03 and exports its reproducible recipe. It uses --init scratch with --dry-run=True to avoid requiring weights during staging; this is not a completed fine-tune.

All examples use **generated synthetic data**. The dry run executes preprocessing and reference-mask measurements plus the recipe-specific checks above. Neural segmentation, label-free inference and neural model fitting are listed as not run. Use the [example instructions and expected results](index.md#run-the-follow-along-examples) before adapting the general acquisition recipe below.

## Sample expectations

Use paired transmitted-light and cell/membrane fluorescence volumes from the same scene, timepoint, and grid. Keep independent scenes/specimens for evaluation and retain the raw fluorescence reference. The detailed data requirements and measured experiments below explain how to choose sampling, training support, and holdouts; their measured results are evidence for those datasets, not a guarantee for a new microscope.

## Starter configuration

The [starter CSV](configs/labelfree-finetune-cell.csv) is a **processing-parameter preset for preparing a BFS project**, not a trainer argument file. Import it into a new project before Load Data, assign the actual brightfield, nuclei, and cell channels, verify XY/Z sampling, and save the effective project configuration. It enables raw extraction and preparation of both mask compartments for evaluation. Choose suitable segmentation models and verify the resulting masks.

Training options such as `--init`, `--compartment`, `--loss`, and `--n-epochs` belong on `bfs train_labelfree`, as shown in the complete commands below. The old CSV rows named `base_model` and `use_amp` were not supported processing controls. Do not import training hyperparameters as if they configured the GUI pipeline.

## GUI walkthrough

1. **Load Data:** import the preparation preset, select a representative paired acquisition, assign brightfield and fluorescence channels, and check axes, spacing, and alignment. Save the file list and effective parameters.
2. **Preprocess:** save the raw reference and prepare the target source you intend to train against. If comparing raw and corrected targets, preserve both and document the exact correction chain.
3. **Segment:** generate and review the fluorescent reference masks with the appropriate nuclei/cell models. These are evaluation references, separate from the label-free predictions being assessed.
4. **Visualize:** inspect paired brightfield, fluorescence, and masks at multiple depths. Exclude or separately record misaligned, clipped, saturated, or unusable examples according to a rule fixed before the comparison.
5. **Prepare the split:** record the actual surviving scene stems used for training and holdout. Keep related observations together; do not split nearby frames of the same specimen across train and evaluation.
6. **Train from the CLI:** run the preflight and the full training command below in the model-training environment. The GUI preparation CSV does not launch label-free training.
7. **Deploy for inspection:** select the resulting model directory/configuration in **Preprocess → Label-Free**, run a separate held-out project, and compare predictions and resulting instance masks against its fluorescent reference. Retain the checkpoint, config, metrics, and split record.

## CLI alternative

First run a trainer preflight with an actual compatible initialization checkpoint and prepared project:

```bash
bfs train_labelfree --project-dirs /path/to/project \
  --init /path/to/models/cell/model.ckpt --compartment cell \
  --fl-source preprocessed --output-dir /path/to/training-output \
  --model-name cell_training_trial --dry-run=True --gpu=True
```

Use the detailed **Quick start** and **exact recipe** commands below for a full run, replacing their checkpoint/project paths and holdout stems with your own. Copy the chosen command to the training record, including all loss, gate, evaluation, and stopping options. Preflight success checks data discovery; it does not complete training or validate predictions. If using class-aware oversampling, supply the matching predictions CSV and verify object identities as described below.

The checkpoint determines the model architecture and default ROI when `--roi-size` is omitted. Do not pass the literal string `from-checkpoint` as a size. Confirm GPU memory use on the first training run before increasing batch size or concurrency.

<a id="best-result"></a>

## Best result — and it depends which metric you need

Cell has no single winner: the top runs trade off, and they are not the same run. All are scored on
the same pinned holdout; what differs is the loss/gate recipe, the epoch budget, and the white point
used at scoring time.

| | run | AP@0.5 | AP@0.75 | mAP 0.5:0.9 | detected | mean IoU | Pearson | crops @ plateau | wall-clock |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **best boundaries** | `c_l1gbdice_tilegate_ep200` @ **97** | 0.6786 | **0.2343** | 0.3493 | **82.1%** | **0.6181** | **0.7337** | 1,481,064 | 24.73 h |
| best boundaries, 2.8× cheaper | `c_l1gbdice_tilegate` @ 99.5 | 0.6790 | 0.2081 | 0.3455 | 80.1% | 0.6046 | 0.7312 | 787,800 | 8.96 h |
| **best overall (mAP)** | `c_l1gbdice_nogate` re-scored @ **97** | **0.7155** | 0.1937 | **0.3556** | 81.8% | 0.6046 | 0.7262 | 987,252 | 8.54 h + 2 min re-score |

Take the **per-tile gate** run when boundary fidelity is what you need (AP@0.75 is cell's weak
axis). Take the **97 white point** when you want detection and the best average — but re-score your
own checkpoint at both, because [the optimum does not transfer between arms](#the-out_max_percentile-lever-lower-it-dont-raise-it).
The 200-epoch arm is the same recipe on twice the budget; it holds the best boundary numbers measured,
but at a matched white point it is worth **less than the run-to-run spread** on mAP for 2.8× the GPU,
and [(e)](#e-how-long-the-cell-crop-curve) shows the curve is flat from ~130 epochs.

> ⚠️ **Every number in this table is a single scoring run, and the eval is not reproducible.**
> Re-scoring one unchanged checkpoint five times spans **0.018 mAP**, with AP@0.5 and AP@0.75 swinging
> ~0.05 in opposite directions between runs — see [(f)](#two-ap-states). The rows above span 0.010 mAP,
> which is *inside* that. Treat the ranking as unresolved, prefer mAP over either AP column, and score
> your own candidates several times before choosing between them.

![AP against IoU threshold for the best nuclei and best cell runs; cell falls from 0.679 at IoU 0.5 to 0.208 at 0.75](assets/labelfree-sweep-2026-08/ap-vs-iou-best.png)

Cell finds its objects nearly as well as nuclei (AP@0.5 0.679 vs 0.729) and then loses them fast as
the threshold tightens — the curve *is* the boundary problem, and it is why `l1grad_boundary +
dice` is worth far more here (+61% mAP, AP@0.75 3.7×) than the ~1% it buys for nuclei.

![AP against out_max_percentile; AP@0.75 peaks at 97 and falls off in both directions while AP@0.5 keeps rising toward 95](assets/labelfree-sweep-2026-08/whitepoint-cell.png)

An inverted U peaking at **97**, worth +0.0142 AP@0.75 (+7.9%) over 99.5 **for the price of one
re-score, no retraining**. Note the two curves disagree: AP@0.5 keeps improving down to 95 while
AP@0.75 turns over at 97, because harder clipping makes objects brighter and blobbier — easier to
find, harder to delineate.

### The exact recipe (the boundary-best run)

This is the sweep's boundary-best arm, not the published model. Figure S1 and the Figure 1 label-free channels used `c_l1gbdice_nogate`; its executed command is in [Train the published model](#train-the-published-model).

```bash
bfs train_labelfree \
  --project-dirs /mnt/f/no_batch_norm_trainingset,/mnt/f/CAAX_FineTuning \
  --init .../models/labelfree/Nikon_40x_WI_case1/cell/epoch_707.ckpt \
  --compartment cell \
  --fl-source BROffsetCorrected_AttenuationCorrected_Denoised_Crop --use-aligned auto \
  --input-suffix _input.tif --target-suffix _target.tif \
  --model-name c_l1gbdice_tilegate \
  --loss l1grad_boundary --grad-weight 0.5 --grad-z-weight 0.5 \
  --boundary-weight-alpha 3.0 --boundary-weight-sigma 2.0 \
  --dice-weight 0.3 --tversky-alpha 0.3 --tversky-beta 0.7 \
  --dice-foreground-pctl 70.0 --tversky-gate mask \
  --tile-cnr-gate True --tile-cnr-min 2 \
  --patch-sampling tile --tile-overlap 0 --batch-size 8 \
  --n-epochs 100 --learning-rate 0.0001 --weight-decay 0.0001 \
  --lr-schedule cosine --warmup-frac 0.04 --lr-peak 0.0002 --min-lr-ratio 0.005 \
  --augment True --aug-gamma 0.9,1.5 --aug-flip True --aug-rot90 True \
  --oversample-fraction 0.3 \
  --early-stop-patience 10 --early-stop-min-delta 0.0001 --eval-every-n-epochs 2 \
  --overlap 0.25 --sw-batch-size 4 --gpu-resident-stacks True --prefetch True \
  --gpu True --gpu-device 1 --seed 0 \
  --seg-eval True --seg-eval-out-max-percentile 99.5   # then re-score at 97
```

Note the cell checkpoint's `roi_size` is `[16,256,256]` — **leave it alone**; overriding it to the
nuclei geometry was tested at a matched crop budget and gained nothing.

> **The obvious next run has not been done:** the per-tile gate and the 97 white point are
> independent — one is a training flag, the other a scoring flag — so `c_l1gbdice_tilegate`
> re-scored at 97 should beat both rows above. It costs one re-score and no training.

## Data requirements (transfers from the nuclei experiments)

| Question | Practical answer |
|---|---|
| How many volumes? | ~20+ 3D scenes for a usable fine-tune. The 2026-08 sweep pooled **two projects** to reach 43 volumes (25 surviving the CNR gate, 21 training) — `--project-dirs` accepts a comma-separated list and pools them before the split. More independent scenes/timepoints help recall at depth. |
| How many epochs? | **100 with early stopping** is a sound default, and the curve has now been measured: scoring 20 snapshots of a 200-epoch run puts the knee at **~1.0M crops (~130 epochs)** on 39 stacks, with mAP moving <0.005 over the following 70 epochs — see [(e)](#e-how-long-the-cell-crop-curve). Past that the curve is flat, and the completed 100-epoch arms already sit level with plateau mAP, so the extra budget buys wall-clock rather than accuracy. Read your own curve anyway. At `--tile-overlap 0` on 21 stacks the `16×256×256` cell arms bottomed at epoch **82–98** and then crept up ~0.1–1%, so 100 bracketed the minimum without wasting much. The `64×160×160` arms are the exception and show why the number is not portable: changing the patch changes the crop budget, so `c_l1gbdice_roi64` bottomed at 72 (of 92) and the matched-budget `c_l1gbdice_roi64m` needed 126 (of 168). Earlier 30-epoch runs were still descending when they stopped. The saved checkpoint holds the best-test-loss weights **when a holdout exists**, so overshooting costs time, not quality; with no held-out set there is no test loss to select on and you get the final epoch instead (the run report's `Weights:` line says which case you are in). Set `--eval-every-n-epochs 2 --early-stop-patience 10` together — see the patience trap below. |
| How many **crops**? | The number that actually matters, and it is *not* the stack count — see [Crop budget](#crop-budget-tile-overlap-is-the-highest-leverage-flag). |
| Crop size? | **Leave it at the cell checkpoint's `roi_size` (`[16,256,256]`).** Overriding it to the nuclei geometry (`64,160,160`) was tested at a matched crop budget and gave no benefit — see [(d) Patch geometry](#what-we-measured-for-cell-final_loss_sweep). Note `--roi-size` silently changes crops/epoch, so any patch comparison must match on crops, not epochs. |
| Gold masks needed? | Only for `--seg-eval` (instance metrics), `--oversample-fraction`, `l1_boundary`/`l1grad_boundary`, and `--tversky-gate mask`. The model trains from the fluorescence target alone. |

## Project layout the trainer autodiscovers

```text
/path/to/project/
├── configs/processing_parameters.csv   # cyto_channel_index, nuclei_channel_index, bf_channel_index, voxel_z_um, seg_model_cyto
├── preprocessed/
│   ├── Raw_Crop/                        # --fl-source raw  → cropped-but-otherwise-raw fluorescence (Raw/ when not cropped)
│   │   ├── <stem>_S0/  <stem>_S0_C0_T0001.tif  <stem>_S0_C1_T0001.tif  …
│   │   └── <stem>_S1/  …
│   └── BROffsetCorrected_AttenuationCorrected_Denoised_Crop/   # --fl-source preprocessed
│       └── …
└── segmented/                           # gold masks: --seg-eval / oversample / l1(grad)_boundary / tversky-gate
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
  --loss l1grad_boundary --grad-weight 0.5 --grad-z-weight 0.5 \
  --boundary-weight-alpha 3.0 --boundary-weight-sigma 2.0 \
  --dice-weight 0.3 --tversky-alpha 0.3 --tversky-beta 0.7 \
  --dice-foreground-pctl 70.0 --tversky-gate mask \
  --n-epochs 100 --batch-size 8 \
  --learning-rate 0.0001 --lr-schedule cosine --warmup-frac 0.04 --lr-peak 0.0002 --min-lr-ratio 0.005 \
  --patch-sampling tile --tile-overlap 0 --overlap 0.25 --sw-batch-size 4 \
  --augment True --aug-gamma 0.9,1.5 --aug-flip True --aug-rot90 True \
  --seg-eval True --seg-eval-out-max-percentile 97 \
  --eval-every-n-epochs 2 --early-stop-patience 10 --snapshot-every-n-epochs 10 \
  --cnr-gate True --cnr-gate-min 5 --cnr-gate-min-good-fraction 0.2 --cnr-gate-fl-source raw \
  --holdout-stems "scene_a,scene_b,scene_c" \
  --seed 0 --gpu True --gpu-device 0
```

> **`--loss l1grad_boundary --dice-weight 0.3` is the measured best for cell**, not `l1` — mAP +61% and AP@0.75 3.7× on a converged, pinned comparison. It needs gold masks (for the rim weights and the `mask` Tversky gate); without them use `--loss l1` and expect ~62% of the mAP (0.2076 vs 0.3336) and only ~27% of the AP@0.75 (0.0488 vs 0.1788) — the boundary metric is what collapses, not the average. See [What we measured](#what-we-measured-for-cell-final_loss_sweep). An earlier version of this page recommended `l1` for cell — that verdict came from a data-starved regime where AP@0.75 was floored at ~0.02 and the losses were indistinguishable.
>
> ⚠️ **`--cnr-gate-min-good-fraction 0.2`, not the `0.3` default.** The default is calibrated for nuclei and drops 62% of a membrane dataset — see [the crop gate](#the-low-cnr-crop-gate-cnr-gate-retune-it-for-membrane). This is the flag most likely to silently starve a cell run.
>
> ⚠️ **`--early-stop-patience` counts *evaluated* epochs, not epochs** — the real patience is `patience × eval-every`, so the default `--eval-every-n-epochs 5` turns `--early-stop-patience 12` into 60 epochs and early stopping never fires in a 60-epoch run. See the [nuclei recipe](labelfree-finetune-nuclei.md#quick-start-the-recommended-recipe) for the full explanation.

The trainer reads the backbone arch and `roi_size` **from the checkpoint**, so you don't specify them. For the Nikon 40× WI cell model, `--init` the `cell/epoch_707.ckpt`; it is the same DynUNet as the nuclei `anm`/`epoch_590` model, so the run behaves identically.

`--tile-overlap 0`, `--holdout-stems` (replaces `--test-split`) and the raised `--n-epochs 100` each changed for a measured reason — see [Crop budget](#crop-budget-tile-overlap-is-the-highest-leverage-flag) and [Pin the holdout](#pin-the-holdout-or-your-sweep-is-uninterpretable).

## Choosing the loss function (same rules as nuclei)

`--loss` is the most consequential knob, and the lessons carry over from the nuclei experiments because the losses are compartment-agnostic:

| `--loss` | What it does | Stability | When to use |
|---|---|---|---|
| **`l1`** (default) | MAE | **Rock solid** | Always start here. |
| `mse` | Mean squared error | Solid | Rarely better than L1. |
| **`l1_grad`** | `L1 + grad_weight·\|∇pred − ∇target\|` | **Stable** | Recommended **edge-aware** loss — sharpens membrane edges via gradients, none of the SSIM fragility. Start `--grad-weight 0.2`; pair with `--grad-clip-norm 1.0`. |
| **`l1_boundary`** | `Σ(w·\|pred−target\|)/Σ(w)`, `w` heavy on cell rims, from the FL instance masks | **Stable** | Mask-based edge-awareness (needs gold masks). `--boundary-weight-alpha 3.0 --boundary-weight-sigma 2.0`. |
| **`l1grad_boundary`** | Rim-weighted **`L1 + gradient`** — the boundary weight steers both terms | **Stable** | **The recommended loss for cell** (with `--dice-weight 0.3`): +61% mAP, AP@0.75 3.7× — see [what we measured](#what-we-measured-for-cell-final_loss_sweep). Larger effect here than for nuclei, because cell's failure mode *is* boundary placement. Needs gold masks. |
| `l1_msssim` | `L1 + msssim_weight·(1 − SSIM)` | **Unstable — caution** | **Diverges** in our runs at almost every setting. Avoid; if you must, `--msssim-weight 0.05 --msssim-warmup-epochs 1.0` + lower `--lr-peak` + `--grad-clip-norm 1.0`, and watch the per-epoch loss for divergence. |

`--dice-weight > 0` additionally layers a soft-Tversky footprint term (`dice_weight · (1 − Tversky)`) on top of **any** `--loss` — it is not a `--loss` value. Knobs: `--tversky-alpha` / `--tversky-beta` (FP/FN penalty), `--tversky-gate mask|intensity`, `--dice-foreground-pctl`. See the [nuclei recipe](labelfree-finetune-nuclei.md#the-soft-tversky-footprint-term-dice-weight-orthogonal-to-loss) for the full description.

See the nuclei recipe's [loss section](labelfree-finetune-nuclei.md#choosing-the-loss-function-read-this-before-anything-fancy) for the full why (the SSIM-divergence saga and the boundary-conformance ceiling).

### What we measured for cell (`final_loss_sweep`)

30-epoch fine-tunes from `Nikon_40x_WI_case1/cell/epoch_707.ckpt`, `--fl-source BROffsetCorrected_AttenuationCorrected_Denoised_Crop`, seg-eval at `out_max_percentile 99.5`.

Every arm table below carries a **wall-clock** column: `total_runtime_s` from the run's
`training_report.json` — the training loop plus its in-loop held-out and regression evals, on one GPU.
It excludes the post-run Cellpose seg-eval (another 40–100 min per arm; see
[Wall-clock](#wall-clock-40-of-an-arm-is-not-training)). Arms that shared a GPU with a concurrent
job read longer than the recipe alone would cost, so compare the column within a table, not across sweeps.

Every arm table also carries **crops @ plateau** — `crops_seen_at_plateau` from the same report, i.e. what the **saved** checkpoint actually trained on — for the validation-selected runs on this page. The trainer restores best-test-loss weights when a holdout exists, so this sits below `crops_seen_total`, and two arms with the same total can differ here purely because their best epochs differ. **With no held-out set** there is no plateau to select on: the saved checkpoint is the final epoch and the report computes this field as `crops_per_epoch × (plateau_epoch or 0)` = **0**, so read `crops_seen_total` instead. The run report's `Weights:` line says which case you are in; every arm tabulated here is validation-selected. Compare arms on crops, not epochs: `--roi-size`, `--tile-overlap` and the CNR gates all change crops per epoch silently.

**(a) Fine-tuning works, and it is worth a lot.** `--loss l1`, 14 stacks, `--tile-overlap 0.5` (567k crops), against the un-fine-tuned ACM checkpoint on the identical holdout:

| model | AP@0.5 | AP@0.75 | mAP 0.5:0.9 | match rate | mean IoU | crops @ plateau | wall-clock |
|---|---|---|---|---|---| --- |---|
| base `epoch_707.ckpt` (no fine-tune) | 0.589 | 0.076 | 0.236 | 64.7% | 0.491 | — (eval only) | — (eval only) |
| **fine-tuned, `l1`** | 0.591 | **0.199** | **0.302** | 68.4% | **0.541** | 567,240 | ≈11 h ‡ |

‡ That build did not record `total_runtime_s`; ≈11 h is the span between the run's `run.sh` and its
`training_report.json` timestamps (`/mnt/f/no_batch_norm_trainingset/final_loss_sweep/training/c_l1`) —
three times the later `c_l1` for 18% more crops (567k over 30 epochs vs 483k over 100), because that
build ran the held-out eval far more often and had none of the later data-loader work.

AP@0.75 improved **2.6×**. The class-blind numbers above are unaffected by the phenotype LUT, but the per-class breakdown had to be recomputed — see below.

**Per-class recall@0.75** on the same 2068-object holdout, recomputed from the saved per-object table after the scene-key collision was fixed (an earlier version of this page reported interphase 0.138→0.255, mitotic 0.148→0.352, apoptotic 0.148→0.283; **57% of the object labels behind those figures were wrong** — see the warning below):

| class | n | base ckpt | fine-tuned `l1` | delta |
|---|---|---|---|---|
| interphase | 1130 | 0.212 | **0.446** | +0.234 |
| mitotic *(all phases)* | 71 | 0.014 | **0.239** | +0.225 |
| apoptotic | 694 | 0.045 | 0.035 | **−0.010** |
| uncertain | 173 | 0.301 | 0.116 | **−0.185** |

Fine-tuning is a large win for interphase and mitotic cells and does **nothing** for apoptotic ones (0.035 recall at IoU 0.75 — apoptotic membrane is fragmented and dim, and the model does not reconstruct it). The published claim that recall "rose everywhere" was an artifact of the mislabelling. If apoptotic objects are not your target, `eval_skip_classes=["apoptotic"]` on `LabelFreeTrainingRequest` keeps them out of the aggregates (a Python API field; `bfs train_labelfree` has no flag for it).

> ⚠️ **Phenotype labels before 2.31.x were joined on the scene NUMBER, which collapses on one-scene-per-file datasets.** `load_object_class_lut` keyed `(S<n>, object_id)`; when every scene in a project is named `S0` — each well its own file — all of them collided and the last row won, leaving **85% of an 8368-row predictions table unreachable** and 57–70% of objects carrying another scene's class. Every `*_by_class` output was affected; the class-blind AP/IoU/Pearson numbers were not, and neither was training-side `--oversample-fraction` (which joins on the full `scene_id`). If you have per-class results from an earlier run, re-derive them: `volumetric_object_eval.csv` stores the classifier-independent `best_iou`/`matched`/`cnr`/`pearson`, so re-annotating `gt_class` and rebuilding needs no retraining.

**(b) The edge-aware losses are a large win for cell — this reverses an earlier verdict.** The Gen-2 comparison that produced "edge-aware bought nothing" ran at 10 stacks / `--tile-overlap 0` / 55k crops and reported a ~1% spread on a 363-object holdout, with the caveat that `l1grad_boundary` had *never been run for cell at the full crop budget*. That caveat was the right instinct. Re-run properly — 21 stacks, 483k crops, 100 epochs to a real minimum, one pinned 808-object holdout shared by every row — the ordering is unambiguous:

| loss | AP@0.5 | AP@0.75 | mAP 0.5:0.9 | detected | mean IoU | Pearson | crops @ plateau | wall-clock |
|---|---|---|---|---|---|---| --- |---|
| `l1` | 0.5661 | 0.0488 | 0.2076 | 74.9% | 0.5334 | 0.5966 | 434,340 | 3.36 h |
| `l1grad_boundary` | 0.6698 | 0.1530 | 0.3185 | 79.2% | 0.5863 | 0.7147 | 395,732 | 3.46 h |
| **`l1grad_boundary` + `--dice-weight 0.3`** ⭐ | **0.6894** | **0.1788** | **0.3336** | **80.0%** | **0.5906** | **0.7280** | 443,992 | 3.84 h |

Every step improves every metric, no reversals: **mAP +61%, AP@0.75 3.7× (0.049 → 0.179), Pearson +0.13** over plain `l1`. `l1grad_boundary` also converged soonest (best epoch 82, against 90–92 for the others).

That the win is largest for *cell* is coherent rather than surprising: cell's failure mode **is** boundary placement. Plain `l1` reaches AP@0.5 0.566 but AP@0.75 0.049 — it finds cells and misplaces their edges — so a boundary-weighted loss has something to fix. Nuclei starts at AP@0.75 0.459 and the same recipe moves it ~1% (see the [nuclei recipe](labelfree-finetune-nuclei.md#experiment-3-the-2026-08-sweep-converged-pinned-one-flag-at-a-time)).

> The older verdict was not a measurement error — it was a **regime** error. In the data-starved Gen-2 regime every cell arm had near-zero AP@0.75 (0.016–0.022), so there was no boundary signal for the loss to move and the arms were indistinguishable. Two lessons: don't rank losses in a regime where the metric you care about is floored, and treat "no difference detected" as a statement about the experiment, not about the losses.

**Bottom line for cell: `--loss l1grad_boundary --dice-weight 0.3`** (Tversky α 0.3 / β 0.7, `--tversky-gate mask`). It needs gold masks; without them fall back to `l1` and expect ~62% of the mAP and ~27% of the AP@0.75 — the loss buys boundary precision, so that is the metric that suffers most without it.

**(c) Pretrained weights are worth 27% mAP — and almost all of it is boundaries.** Identical architecture, patch, gate, holdout, loss and crop budget; the only difference is whether the weights start from `epoch_707.ckpt` or random (`--from-scratch True --init <ckpt>` keeps the architecture and randomises the weights):

| init | AP@0.5 | AP@0.75 | mAP | detected | mean IoU | crops @ plateau | best epoch | wall-clock |
|---|---|---|---|---|---| --- |---|---|
| fine-tuned from `epoch_707` | **0.6894** | **0.1788** | **0.3336** | 80.0% | **0.5906** | 443,992 | 92 | 3.84 h |
| from scratch, same arch | 0.6521 | 0.0523 | 0.2621 | 77.2% | 0.5507 | 472,948 | **98** | 3.63 h |

From-scratch reaches **94%** of the fine-tuned AP@0.5 but only **29%** of its AP@0.75. Random weights learn to *find* cells nearly as well and largely fail to *place their boundaries* — so what the ACM checkpoint contributes here is overwhelmingly boundary priors, not detection.

> ⚠️ **Read this as a floor, not a verdict.** The from-scratch arm's best epoch was **98 of 100** and its final test loss equalled its best, i.e. it was still improving when the budget ran out. The true gap at convergence is smaller than the table shows. What the arm establishes is the cost of skipping pretraining *at parity* — same data, same budget — not the asymptote. If you genuinely have no suitable checkpoint, expect to need substantially more than 100 epochs and more than 21 stacks — and note that the nuclei stack-count study took the scratch leg all the way to **200** training stacks and it still reached only ~24% of the fine-tuned mAP, so more data alone does not close this ([How many stacks](labelfree-finetune-nuclei.md#how-many-stacks-do-you-actually-need)). Across both compartments and every arm measured, from-scratch has **never** beaten fine-tuning on a single metric.

**(d) Patch geometry: no benefit, hypothesis refuted.** The cell checkpoint carries `roi_size` `16×256×256`, which under the DynUNet's isotropic 16× downsampling gives a **`1×16×16` bottleneck** — no axial extent at the coarsest encoder level, where nuclei's `64×160×160` gives `4×10×10`. That looked like an obvious candidate for cell's AP@0.75 ceiling, so we tested it.

| patch (Z,Y,X) | crops seen | AP@0.5 | AP@0.75 | mAP | mean IoU | best test loss | wall-clock |
|---|---|---|---|---|---|---|---|
| `16×256×256` (checkpoint) | 482,600 | **0.6894** | **0.1788** | **0.3336** | 0.5906 | 0.65642 | 3.84 h |
| `64×160×160`, matched budget | 483,504 | 0.6823 | 0.1668 | 0.3265 | 0.5927 | **0.64492** | 5.74 h |
| `64×160×160`, 100-epoch cap | 264,776 | 0.6681 | 0.1332 | 0.3045 | 0.5788 | 0.65899 | 3.19 h |

**The bottleneck hypothesis is not supported.** At a 99.8%-matched crop budget the taller-Z patch is slightly *worse* on AP. Keep the checkpoint's `roi_size`.

Two things that matter more than the verdict:

*Matching the budget was essential and nearly produced a false result.* A taller Z patch tiles a stack into **fewer, larger** crops (2,878/epoch vs 4,826), so at the same 100-epoch cap it saw only **54.9%** of the crops (264,776 vs 482,600 total) — and early-stopped at 92 with its best at 72, i.e. **46.7%** at plateau (207,216 vs the sibling's 443,992). Mind the denominators: those two percentages are total-vs-total and plateau-vs-plateau, not interchangeable. That run lost by 0.029 mAP and looked like a clean refutation; at matched budget the gap shrinks to 0.007. **Changing `--roi-size` silently changes your crop budget.** If you compare patch sizes, match on crops (`crops_seen_total` in `training_report.json`) and disable early stopping, or you are measuring budget rather than geometry.

*The taller patch fit the fluorescence best and segmented slightly worse.* `roi64m` has the **lowest held-out regression loss of the patch-geometry arms** (0.64492) yet lower AP. (The α/β arms added later push lower still — `c_ab_control` reaches 0.64384 — and land mid-table on mAP, which only sharpens the point.) This sweep hit that pattern repeatedly — see [regression loss does not predict segmentation](#regression-loss-does-not-predict-segmentation-quality). Rank patch sizes (and losses) on AP, never on the loss curve.

Both gaps here are small — 0.007 mAP, 0.012 AP@0.75 on 808 objects, comparable to the nuclei loss spread we call noise. The honest statement is **"no benefit detected"**, from one seed on one holdout, not "`64×160×160` is worse".

<a id="e-how-long-the-cell-crop-curve"></a>

**(e) How long to train: the curve flattens at ~1.0M crops (~130 epochs).** The boundary-best 100-epoch arm (`c_l1gbdice_tilegate`) never plateaued — its best epoch was its *last* — so "100 epochs" was a budget, not a measurement. `c_l1gbdice_tilegate_ep200` re-runs that recipe verbatim with `--n-epochs 200 --early-stop-patience 0 --snapshot-every-n-epochs 10`, on the fixed 2.32 cosine, and scores all 20 snapshots on the pinned holdout at the cell white point 97:

| epoch | crops seen | AP@0.5 | AP@0.75 | mAP 0.5:0.9 | detected | mean IoU |
|---|---|---|---|---|---|---|
| 10 | 0.08M | 0.7026 | 0.0592 | 0.2717 | 77.2% | 0.5541 |
| 20 | 0.16M | 0.6691 | 0.1082 | 0.3034 | 80.4% | 0.5890 |
| 40 | 0.32M | 0.6799 | 0.1379 | 0.3180 | 80.7% | 0.5969 |
| 60 | 0.47M | 0.6971 | 0.0983 | 0.2936 | 77.6% | 0.5656 |
| 80 | 0.63M | 0.6615 | 0.1751 | 0.3248 | 80.3% | 0.6029 |
| 100 | 0.79M | 0.6647 | 0.1914 | 0.3369 | 80.2% | 0.6081 |
| 120 | 0.95M | 0.7191 | 0.1531 | 0.3372 | 79.1% | 0.5867 |
| **130** | **1.02M** | 0.7212 | 0.1583 | **0.3457** | 79.0% | 0.5898 |
| 150 | 1.18M | 0.6589 | 0.2185 | 0.3450 | 81.3% | 0.6202 |
| 170 | 1.34M | 0.6640 | 0.2366 | 0.3474 | 81.3% | 0.6181 |
| 190 | 1.50M | 0.6758 | 0.2336 | 0.3485 | 82.1% | 0.6179 |
| 200 | 1.58M | 0.7114 | 0.1628 | 0.3455 | 78.3% | 0.5868 |

(Every tenth epoch was scored; the table shows every twentieth plus the knee. `--tile-overlap 0`, 39 stacks, 7,878 crops/epoch.)

**Along this curve mAP climbs to 0.337 by 100 epochs and 0.346 by 130, then moves less than 0.005 over the remaining 70 epochs.** The knee is ~1.0M crops, and the second half of a 200-epoch budget returns almost nothing.

*Within* this curve the plateau is +0.009 mAP over its own epoch-100 snapshot — but that is inflated by the anneal caveat below, and the number to budget against is the **completed** 100-epoch arm. `c_l1gbdice_tilegate` was therefore re-scored at 97 so the two can be compared at the same white point, in both directions:

| recipe | | 100 epochs | 200 epochs | Δ |
|---|---|---|---|---|
| `l1grad_boundary`+dice, α/β 0.3/0.7 | mAP @ **97** | 0.3448 | 0.3493 | **+0.0044** |
| | mAP @ **99.5** | 0.3455 | 0.3430 | **−0.0025** |
| | AP@0.75 @ 99.5 (same cluster) | 0.2081 | 0.2189 | +0.0108 |
| same, α/β **0.5/0.5** (`c_ab_even`) | mAP @ **97** | 0.3532 | 0.3556 | **+0.0024** |
| | mAP @ **99.5** | 0.3472 | 0.3486 | **+0.0014** |

(Δ is computed before rounding, so it can differ by 0.0001 from subtracting the two displayed cells.)

**Doubling the budget moves mAP by less than the single-run [reproducibility floor](#two-ap-states) in all four matched comparisons**, on two independent recipes, and on the 0.3/0.7 pair the sign even flips with the white point. The second hundred epochs buy nothing resolvable for **2.6–2.8×** the wall-clock (24.7 h against 9.0 h for the 0.3/0.7 pair, 31.9 h against 12.3 h for 0.5/0.5). (An earlier version of this section credited a +0.011 AP@0.75 gain at 99.5 as surviving; at a ~0.05 run-to-run swing on that metric it does not, and it is withdrawn.) This is the one conclusion on the page that the reproducibility problem *strengthens*: it was already a null result, and the null is now better supported. Note what this does *not* license: no dedicated 130-epoch run exists, and the epoch-130 point is a snapshot of a schedule annealing over 200, so it is not a prescription to train for 130. The practical reading is the opposite and simpler — the **completed** 100-epoch arms already score level with the plateau (0.3448 and 0.3532 at 97, against a 0.3450–0.3498 plateau — the first is 0.0002 under its floor, far inside the [reproducibility floor](#two-ap-states)), so `--n-epochs 100` with early stopping stays the recommendation and the second hundred epochs are the part that does not pay.

> ⚠️ **The anneal spans the whole budget, so early points understate a dedicated short run.** The cosine reaches its floor at epoch 200, so the epoch-100 snapshot here sat at a much higher LR than the *completed* 100-epoch arm did at its end, and scores lower than it (0.3369 vs 0.3455 mAP). Read the curve for the location of the knee, not as a prediction of what an *N*-epoch run would score. The completed 100-epoch `c_l1gbdice_tilegate` is the calibration point.

The finished 200-epoch arm restored epoch **188** (best test loss 0.65154, against 0.66241 for its 100-epoch twin `c_l1gbdice_tilegate`; `c_ab_control` reaches a lower 0.64384 on the same objective) and, at 97, scored AP@0.5 0.6786 / AP@0.75 **0.2343** / mAP 0.3493 / detected **82.1%** / mean IoU **0.6181**: the best AP@0.75, detection rate and mean IoU of any completed cell arm, and still 0.006 mAP *behind* `c_l1gbdice_nogate` re-scored at 97. (That boundary sweep is measured on one checkpoint which sits in cluster **B** of [(f)](#two-ap-states), so treat the AP@0.75 margin as provisional and the mAP as the solid number.) **Lower held-out loss did not buy mAP** — the same pattern as [(d)](#what-we-measured-for-cell-final_loss_sweep) and [regression loss does not predict segmentation](#regression-loss-does-not-predict-segmentation-quality), now with 24.7 h of training behind it.

<a id="two-ap-states"></a>

**(f) The seg-eval is not reproducible, and that — not the checkpoint — is what the two AP "clusters" were.**

> ⚠️ **This section previously reported the AP@0.5 / AP@0.75 split as a stable property of a given
> checkpoint-and-white-point, and told you to average several checkpoints per arm. That was wrong,
> and the remedy it prescribed does not work.** Re-scoring one checkpoint repeatedly, changing
> nothing at all, reproduces the same split. Corrected below.

Take **one** checkpoint — `c_ab_even` epoch 100 — and score it five times on the pinned 808-object
holdout at white point 97. Identical weights every time (all 148 tensors verified byte-equal against
the arm's own final checkpoint, same architecture, same `inference_args`):

| run | flags | GPU | mAP | AP@0.5 | AP@0.75 | mean IoU |
|---|---|---|---|---|---|---|
| A | `--gpu-resident-stacks False` | 0 | 0.345844 | 0.6786 | 0.2181 | 0.6156 |
| B | identical to A | 0 | **0.335221** | **0.7205** | **0.1515** | **0.5851** |
| C | identical to A | 1 | 0.345844 | 0.6786 | 0.2181 | 0.6156 |
| D | identical to A | 1 | 0.345844 | 0.6786 | 0.2181 | 0.6156 |
| E | `--gpu-resident-stacks True` | 0 | 0.353202 | 0.6985 | 0.2168 | 0.6113 |

Three findings, in order of how much they should change what you do:

1. **The same weights and the same flags give different answers.** Runs A, B and C differ only in
   being separate invocations. A and C agree to the last digit — across *different GPUs* — so the
   eval is capable of bit-reproducibility; B is the same command on the same GPU as A and lands
   0.0106 mAP away. Roughly one run in three diverged in this test.
2. **What B produced is exactly the "cluster" this page used to describe.** B differs from A by
   +0.042 AP@0.5, −0.067 AP@0.75 and −0.031 mean IoU. The two clusters previously reported across
   *different checkpoints* differ by 0.048, 0.064 and 0.030. That is the same phenomenon, and the
   earlier reading attributed it to the checkpoints only because each was scored once.
3. **`--gpu-resident-stacks` changes the number too** (run E, +0.0074 mAP over A), reproducibly.
   Pin it across every arm you intend to compare; this page's older single-checkpoint re-scores used
   `True` and the snapshot sweeps used `False`, which is not a like-for-like comparison.

**The practical noise floor for a single scoring run on this holdout is therefore ~0.018 mAP**
(0.335221 to 0.353202 across the five runs above), not the 0.0048 this page previously quoted from
the spread of one run's late snapshots. And the distribution is not a tidy bell around a mean — it
sits at a small number of discrete outcomes, so averaging three runs is not obviously well behaved
either.

**Why it happens (mechanism not confirmed).** Label-free inference runs under
`torch.amp.autocast(float16)` with no seeding and no deterministic-algorithm flags, so half-precision
kernel selection is free to vary between invocations. The float prediction then goes through a
percentile contrast stretch and Cellpose thresholding, either of which can turn a small float
difference into a different mask boundary. `use_amp` exists on the request object but is **not**
exposed as a `bfs train_labelfree` flag, so this could not be tested by toggling it; confirming the
mechanism needs that flag added first.

**What this means for every table on this page.** Any difference below ~0.02 mAP measured from single
scoring runs is not resolvable, which covers most of the one-flag comparisons here — the α/β sweep in
(g), the epoch-budget deltas in (e), the per-tile gate's boundary trade, and the white-point transfer
note. It does **not** touch the large results — fine-tuning versus none, `l1grad_boundary+dice` versus
`l1`, pretrained versus scratch — which are 0.06 to 0.26 mAP and move both AP axes together. Where a
conclusion was already "no resolvable difference", such as (e)'s verdict that the second hundred
epochs do not pay, this strengthens it rather than undermining it.

**Until the harness is fixed, score every arm you intend to compare at least three times** and report
the range, not one number; pin `--gpu-resident-stacks`; and rank on mAP, which is still the least
volatile of these metrics but is not stable either.

<a id="g-tversky-alpha-beta"></a>

**(g) Tversky α/β is unresolved for cell — keep the default.** The recipe carries `--tversky-alpha 0.3 --tversky-beta 0.7` (β > α penalises false negatives harder), inherited from nuclei and never tested here. Three arms, identical in every other flag — 39 stacks, the pinned holdout, the per-tile gate, the fixed 2.32 cosine, `--n-epochs 100`:

| Tversky α / β | best epoch | best test loss | AP@0.5 | AP@0.75 | mAP | detected | mean IoU | crops @ plateau | wall-clock |
|---|---|---|---|---|---|---|---| --- |---|
| 0.3 / 0.7 (the default) | 92 | **0.64384** | 0.7228 | 0.1571 | 0.3459 | 78.2% | 0.5849 | 724,776 | 11.52 h |
| 0.5 / 0.5 | 100 | 0.65969 | 0.6825 | 0.2117 | **0.3472** | 80.2% | 0.6038 | 787,800 | 12.34 h |
| 0.7 / 0.3 | 92 | 0.65225 | 0.7150 | 0.1598 | 0.3435 | 77.5% | 0.5815 | 724,776 | 11.49 h |
| 0.5 / 0.5, **200 epochs** | 176 | 0.65090 | 0.6629 | **0.2200** | **0.3486** | 79.5% | **0.6118** | 1,386,528 | 31.86 h |

and the same checkpoints re-scored at the cell white point **97**:

| Tversky α / β | AP@0.5 | AP@0.75 | mAP | detected | crops @ plateau | mean IoU |
|---|---|---|---|---| --- |---|
| 0.3 / 0.7 (the default) | 0.7220 | 0.1552 | 0.3410 | 79.0% | 724,776 | 0.5855 |
| 0.5 / 0.5 | 0.6985 | 0.2168 | **0.3532** | 81.8% | 787,800 | 0.6113 |
| 0.7 / 0.3 | 0.6814 | **0.2235** | 0.3511 | 81.6% | 724,776 | 0.6151 |
| 0.5 / 0.5, **200 epochs** (`c_ab_even_ep200`) | **0.7289** | 0.1842 | **0.3556** | 79.5% | 1,386,528 | 0.5913 |

The fourth row is the 0.5/0.5 recipe re-run on the doubled budget of [(e)](#e-how-long-the-cell-crop-curve) — added because it is a second, independent draw of the same α/β setting rather than another epoch of the same run.

**Verdict: keep `0.3 / 0.7`. The evidence that it was the *worst* setting did not survive being measured properly, and nothing has replaced it.**

> ⚠️ **This section previously called the default "the weakest setting measured at 97" and "this
> page's largest open question", from the single-checkpoint table above. Scoring four late
> checkpoints per arm reverses the ranking outright, and [(f)](#two-ap-states) shows why neither
> number is trustworthy on its own.**

Four late snapshots per arm (epochs 70/80/90/100, matched across arms), each scored once at 97:

| Tversky α / β | ep70 | ep80 | ep90 | ep100 | **mean** | single ckpt (the table above) |
|---|---|---|---|---|---|---|
| 0.3 / 0.7 (the default) | 0.3431 | 0.3448 | 0.3461 | 0.3439 | **0.3445** | 0.3410 (ranked *last*) |
| 0.5 / 0.5 | 0.3289 | 0.3289 | 0.3385 | 0.3458 | 0.3355 | 0.3532 (ranked *first*) |
| 0.7 / 0.3 | 0.3256 | 0.3369 | 0.3435 | 0.3435 | 0.3374 | 0.3511 |

On the means the default is now **first** rather than last. On a matched epoch it wins at 70, 80 and
90 and ties at 100, where all three sit within **0.0024** mAP of each other — so the readable pattern
is not that α/β changes where you converge, but that the default converges soonest.

**Do not treat that as the new answer either.** Every cell in the table is a single scoring run, and
(f) puts the floor for that at ~0.018 mAP — larger than the 0.0089 gap between the arm means and far
larger than the 0.0024 at epoch 100. The reversal is strong evidence the *original* claim was an
artefact; it is not evidence for its opposite. Two things do argue the default is at worst harmless:
its four checkpoints are unusually tight (0.0030 spread against 0.0170 and 0.0180 for the others), and
it is never behind at a matched epoch.

So: **keep `0.3 / 0.7`.** It is what every other result on this page was measured with, no setting has
been shown to beat it, and the one table that suggested otherwise reversed under better sampling.
Settling this properly needs the repeat-scoring protocol in (f) — three or more scoring runs per
checkpoint — which is a harness fix away, not a training run away.

The nuclei page probed the same three settings from a different angle — its per-phenotype section swept them against the mitotic under-segmentation and found "no direction, all inside the noise" (see [the nuclei recipe](labelfree-finetune-nuclei.md)). That result is about mitotic recall, not overall mAP, so it neither confirms nor contradicts what the 97 column shows here.

The AP@0.5 and AP@0.75 columns *look* like a large, ordered α/β effect and are a textbook instance of (f): at 97 the two β extremes (0.7 and 0.3) land in **different** clusters while the middle setting shares a cluster with one of them, so nothing is monotone in β. Had only the default and the 100-epoch `0.5/0.5` been run, the same table would have read as "+0.06 AP@0.75 from balancing α/β" — a finding the third arm and the snapshot clusters together refute, and which the 200-epoch `0.5/0.5` row inverts outright: same α/β, and its AP@0.75 (0.1842) is *below* the default's 100-epoch sibling while its mAP is the highest of the four.

## Reproducing this: the exact run parameters

Every table below is generated from the run artifacts (`training_report.json`, `config.yaml`,
`accuracy_vs_iou.csv`, `volumetric_object_eval.csv`, `crop_cnr_gate.csv`), not transcribed.
Rows within a compartment share one pinned holdout and differ in exactly one flag.

**Shared recipe for every arm of the 2026-08 sweep**

| | value |
|---|---|
| base checkpoints | `Nikon_40x_WI_case1/{nuclei/epoch_590, cell/epoch_707}.ckpt` |
| fl source | `BROffsetCorrected_AttenuationCorrected_Denoised_Crop` |
| projects | nuclei: `no_batch_norm_trainingset`; cell: that **+ `CAAX_FineTuning`** (43 volumes pooled) |
| patch sampling | `tile`, `--tile-overlap 0` |
| batch / LR | 8, cosine, `--lr-peak 2e-4 --warmup-frac 0.04 --min-lr-ratio 0.005`, wd 1e-4 |
| epochs | 100, `--eval-every-n-epochs 2 --early-stop-patience 10` (= 20 epochs of no improvement) |
| augmentation | gamma 0.9–1.5, flip, rot90, no added noise |
| oversampling | `--oversample-fraction 0.3` against the project's classifier predictions |
| seg-eval | on, `--seg-eval-out-max-percentile 99.5` |
| holdout | 4 volumes, pinned with `--holdout-stems`, identical across every arm of a compartment |

**`--tile-overlap 0`, deliberately.** Overlapping training tiles re-show voxels already seen
this epoch; at `0.5` each voxel appears ~8× per epoch, which is closer to "8× the epochs" than
"8× the data". Running at `0` and spending the budget on epochs instead gave ~100 passes over
*unique* voxels at a third of the wall-clock. See [Crop budget](#crop-budget-tile-overlap-is-the-highest-leverage-flag).
### Throughput — patch geometry sets the crop rate

| run | roi (Z,Y,X) | Mvox/crop | crops/epoch | Mvox/epoch | sec/epoch (median) | crops/min | crops/sec | Mvox/s |
|---|---|---|---|---|---|---|---|---|
| `n_l1` | 64×160×160 | 1.64 | 2,704 | 4.43 G | 111.3 | 1,457 | 24.3 | 46 |
| `n_l1gb` | 64×160×160 | 1.64 | 2,704 | 4.43 G | 116.4 | 1,394 | 23.2 | 44 |
| `n_l1gb_nogate` | 64×160×160 | 1.64 | 3,014 | 4.94 G | 128.5 | 1,408 | 23.5 | 44 |
| `n_l1gbdice` | 64×160×160 | 1.64 | 2,704 | 4.43 G | 123.9 | 1,309 | 21.8 | 41 |
| `c_l1` | 16×256×256 | 1.05 | 4,826 | 5.06 G | 117.5 | 2,465 | 41.1 | 47 |
| `c_l1gb` | 16×256×256 | 1.05 | 4,826 | 5.06 G | 125.0 | 2,316 | 38.6 | 44 |
| `c_l1gbdice` | 16×256×256 | 1.05 | 4,826 | 5.06 G | 134.8 | 2,148 | 35.8 | 41 |
| `c_l1gbdice_nogate` | 16×256×256 | 1.05 | 10,731 | 11.25 G | 290.3 | 2,218 | 37.0 | 40 |
| `c_l1gbdice_roi64` | 64×160×160 | 1.64 | 2,878 | 4.72 G | 125.9 | 1,372 | 22.9 | 41 |
| `c_l1gbdice_roi64m` | 64×160×160 | 1.64 | 2,878 | 4.72 G | 125.5 | 1,376 | 22.9 | 42 |
| `c_scratch` | 16×256×256 | 1.05 | 4,826 | 5.06 G | 132.0 | 2,193 | 36.6 | 41 |

`crops/min` is the duty-cycle metric; `Mvox/s` is the invariant one — a smaller patch
raises crops/min without doing more work. Both GPUs sustain ~46–47 Mvox/s regardless of patch.

<a id="wall-clock-40-of-an-arm-is-not-training"></a>

### Wall-clock — ~40% of an arm is not training

| run | training | held-out eval | regression eval | Cellpose seg-eval | total | duty cycle |
|---|---|---|---|---|---|---|
| `n_l1` | 160 min | 16 min | 10 min | 75 min | 4.37 h | 61% |
| `n_l1gb` | 168 min | 38 min | 5 min | 39 min | 4.18 h | 67% |
| `n_l1gb_nogate` | 188 min | 18 min | 12 min | 39 min | 4.31 h | 73% |
| `n_l1gbdice` | 181 min | 16 min | 11 min | 39 min | 4.14 h | 73% |
| `c_l1` | 178 min | 17 min | 6 min | 101 min | 5.06 h | 59% |
| `c_l1gb` | 191 min | 14 min | 3 min | 46 min | 4.26 h | 75% |
| `c_l1gbdice` | 207 min | 21 min | 2 min | 46 min | 4.63 h | 75% |
| `c_l1gbdice_nogate` | 463 min | 46 min | 3 min | 69 min | 9.71 h | 80% |
| `c_l1gbdice_roi64` | 175 min | 12 min | 4 min | 46 min | 3.98 h | 73% |
| `c_l1gbdice_roi64m` | 317 min | 26 min | 2 min | 46 min | 6.52 h | 81% |
| `c_scratch` | 203 min | 11 min | 3 min | 46 min | 4.42 h | 77% |

"Duty cycle" = pure gradient-step time / wall-clock. `--seg-eval` dominates the remainder.
The `total` here is the only figure that includes the Cellpose seg-eval. Every other table in this
document reports `total_runtime_s` per arm — training + in-loop evals only — so its wall-clock is the
first three columns of this table, not the total.

### Convergence

| run | epochs run | best epoch | early-stopped | best test loss | final test loss | overfit after best |
|---|---|---|---|---|---|---|
| `n_l1` | 100 | 90 | no | 0.26112 | 0.27017 | +3.5% |
| `n_l1gb` | 100 | 90 | no | 0.33124 | 0.34147 | +3.1% |
| `n_l1gb_nogate` | 100 | 90 | no | 0.32748 | 0.33868 | +3.4% |
| `n_l1gbdice` | 100 | 90 | no | 0.46991 | 0.48087 | +2.3% |
| `c_l1` | 100 | 90 | no | 0.40306 | 0.40766 | +1.1% |
| `c_l1gb` | 100 | 82 | no | 0.51763 | 0.52120 | +0.7% |
| `c_l1gbdice` | 100 | 92 | no | 0.65642 | 0.65739 | +0.1% |
| `c_l1gbdice_nogate` | 100 | 92 | no | 0.65439 | 0.65571 | +0.2% |
| `c_l1gbdice_roi64` | 92 | 72 | yes | 0.65899 | 0.66017 | +0.2% |
| `c_l1gbdice_roi64m` | 168 | 126 | no | 0.64492 | 0.64962 | +0.7% |
| `c_scratch` | 100 | 98 | no | 0.69709 | 0.69713 | +0.0% |
| `c_l1gbdice_tilegate` | 100 | 100 | no | 0.66241 | 0.66241 | +0.0% |
| `c_l1gbdice_tilegate_ep200` | 200 | 188 | no | **0.65154** | 0.65317 | +0.3% |
| `c_ab_control` (α/β 0.3/0.7) | 100 | 92 | no | 0.64384 | 0.64539 | +0.2% |
| `c_ab_even` (α/β 0.5/0.5) | 100 | 100 | no | 0.65969 | 0.65969 | +0.0% |
| `c_ab_tight` (α/β 0.7/0.3) | 100 | 92 | no | 0.65225 | 0.65380 | +0.2% |
| `c_ab_even_ep200` (α/β 0.5/0.5, 200 ep) | 200 | 176 | no | 0.65090 | 0.65383 | +0.4% |

Test loss is comparable only WITHIN a loss function — the objectives differ in scale.
the saved checkpoint is the best-epoch restore, so a late rise costs nothing.

<a id="crop-budget-tile-overlap-is-the-highest-leverage-flag"></a>

### Crop budget: `--tile-overlap` is the highest-leverage flag

`--tile-overlap` sets the **training** tiler's stride — not to be confused with `--overlap`, which is the sliding-window *inference* overlap used by the held-out eval and `--seg-eval` (leave that at `0.25`). In 3D, `0` → `0.5` is roughly **8× the crops per stack**. In the sweep above the two cell configurations differed by **10× in crops seen** (55k vs 567k) at the same 30 epochs, and that gap dwarfed every loss-function difference.

> ⚠️ **That comparison does not isolate `--tile-overlap`.** The two cell configurations also differed in stack count (14 vs 10) and in holdout volumes, and overlapping tiles are *re-shown voxels* rather than new data — at `0.5` each voxel is presented ~8× per epoch, which behaves more like 8× the epochs than 8× the dataset. See the [nuclei recipe's crop-budget caveat](labelfree-finetune-nuclei.md#crop-budget-tile-overlap-is-the-highest-leverage-flag) for the full argument. More scenes beat more overlap when you are data-limited.

### Regression loss does not predict segmentation quality

The held-out test loss is what early stopping and checkpoint selection use, and it is **not**
a proxy for the number you care about. Three independent cases from the 2026-08 sweep:

| observation | held-out loss | segmentation |
|---|---|---|
| `roi64m` vs its `16×256×256` sibling | **best of any cell arm** (0.64492 vs 0.65642) | *worse* — mAP 0.3265 vs 0.3336 |
| `l1` vs `l1grad_boundary`+dice | `l1` looks far better (0.403 vs 0.656) | `l1` is far worse — mAP 0.208 vs 0.334 |
| cell arms overall | span 0.40–0.70 | rank in almost the opposite order |

The second row is the trap that catches people: **loss values are not comparable across loss
functions.** `l1` and `l1grad_boundary + dice` optimise different objectives on different
scales, so "0.403 beats 0.656" is meaningless. Only the *trajectory within one arm* is
interpretable — which is exactly what early stopping uses it for, and all it should be used for.

The first row is subtler and applies *within* one loss: a taller patch fit the fluorescence
better and segmented slightly worse. Predicting intensity well and placing boundaries well are
related but not identical objectives, and Cellpose only sees the boundaries.

**Rank models on `--seg-eval` AP, never on the loss curve.** If you are choosing between
recipes, `accuracy_vs_iou.csv` is the artifact that decides; `eval_metrics.csv` (Pearson, SSIM,
PSNR) is diagnostic colour. Budget for it — seg-eval is ~30% of an arm's wall-clock (see
[Wall-clock](#wall-clock-40-of-an-arm-is-not-training)) and it is the part you cannot skip.

### Pin the holdout, or your sweep is uninterpretable

`--test-split` draws a *random* split, and `--seed` only makes it reproducible **for a fixed input set** — add or remove one stack and it silently re-rolls. In this sweep the cell holdouts ended up fully disjoint between the two generations, with each generation's holdout sitting in the other's *training* set, so no cross-generation cell comparison was possible at all. Name the holdout explicitly for anything you intend to compare:

```bash
--holdout-stems "scene_a_S0_T0001,scene_b_S0_T0001"
```

`training_set.csv` records the split actually used — **diff it across runs before trusting a comparison table.**

### Two CNR gates: whole-stack and per-tile

There are now **two independent gates**. They can be used together, and their thresholds are
**not interchangeable** because they normalise against different backgrounds.

| | `--cnr-gate` (stack) | `--tile-cnr-gate` (per-tile) |
|---|---|---|
| unit | one **volume** — a rejection drops the whole stack | one **training tile** |
| background | one median/SD over the **whole volume** | the **tile's own z-planes** |
| threshold flags | `--cnr-gate-min 5` + `--cnr-gate-min-good-fraction` | `--tile-cnr-min` |
| report | `crop_cnr_gate.csv` | `tile_cnr_gate.csv` |
| dry run | `--cnr-gate-min-good-fraction 0` | `--tile-cnr-min 0` |

> **"crop" in `--cnr-gate` means one cropped VOLUME, not one training tile.** The data lives in
> `*_Crop/` folders, so the flag name reads as tile-level and is not. `apply_cnr_gate` iterates
> the (input, target) pairs, loads each whole 3-D stack, and returns one keep/reject per stack:
> `kept 25, rejected 18, unevaluable 1 of 43 crop(s)` is 43 **volumes**. This surprises people,
> and it is why the per-tile gate exists.

**Why per-tile.** A thick CAAX stack is often excellent for its bottom tens of microns and
unusable above that. A whole-volume verdict discards both together — on this dataset the stack
gate threw away **18 of 43 volumes** to remove their attenuated tops. The per-tile gate keeps
the good bottom and drops only the tiles whose own z-range has failed.

**Why the local background matters.** The stack gate normalises every z-plane against a single
whole-volume median/SD, which is depth-biased: out-of-focus and scattered light is largest where
the most tissue lies beyond the focal plane, so background SD falls with depth — measured on
these data, **17.4 near the coverslip to 4.7 at 95 µm**. Global CNR therefore varies ~**5×**
across depth where the local measure varies by a quarter. The per-tile gate uses the local
background, the same definition `local_object_cnr` / `local_cnr` already use for the CAAX
figures (the three must stay in step, or a threshold found with one misreads numbers from
another).

"Local" means the tile's **z-slab, whole planes** — not its XY box. Two tiles at the same depth
score alike: the question is whether this *depth* still carries signal, whole planes give a far
larger sample than one 256×256 box, and the per-plane aggregates are computed once per stack so
scoring N tiles is one pass over the volume rather than N.

**Finding the threshold.** `--tile-cnr-min 0` rejects nothing and still writes
`tile_cnr_gate.csv` — do that first. Measured on this dataset (`--tile-cnr-fl-source raw`):

| | tiles | measurable | min | p25 | median | p75 | max |
|---|---|---|---|---|---|---|---|
| H2B / nuclei | 3,263 | 3,143 | 1.80 | 2.44 | **3.85** | 5.63 | 8.38 |
| CAAX / cell | 11,450 | 9,952 | 0.75 | 1.86 | **2.51** | 3.16 | 10.32 |

Both compartments live in ~0.75–10, against the stack gate's `--cnr-gate-min 5`. **Reusing 5
here would reject 96% of CAAX tiles.** What each cutoff keeps:

| `--tile-cnr-min` | CAAX tiles kept | CAAX stacks pushed under `batch_size` 8 |
|---|---|---|
| 2 | 70.9% | **0 of 42** |
| 3 | 30.5% | 2 of 42 |
| 4 | 12.1% | 9 of 42 |
| 5 | 4.3% | 24 of 42 |

> ⚠️ **There is an upper bound on aggressiveness, and it is not statistical.**
> `_chunk_coords(drop_last=True)` keeps every batch a fixed shape for `torch.compile`, but it
> never drops the *only* chunk — so a stack filtered below `batch_size` trains one odd-shaped
> batch and costs a dynamo recompile. Above ~3 for CAAX, stacks start falling under 8 surviving
> tiles. The gate logs each stack it reduces that far. Usable windows on this data: **cell 2–3,
> nuclei 3–5.**

A tile straddling the attenuation transition needs no separate rule — its signal falls while its
local background SD is set by the brighter planes, so it lands between the two regimes and a
threshold in the gap excludes it. Tiles with no objects in their z-range are **kept** and marked
`evaluated=0`: the gate never drops what it could not judge, and an object-free tile still
teaches the model what background looks like.

`--tile-cnr-gate` requires `--patch-sampling tile` (the keep flags are indexed by tile position;
the legacy random sampler has no stable index) and is refused at request validation otherwise.

> **The per-tile thresholds above are measured but not yet validated against AP.** They come
> from the distribution, not from a training arm. What *was* measured is the stack gate, and it
> did not help — see below.

<a id="the-low-cnr-crop-gate-cnr-gate-retune-it-for-membrane"></a>

### The low-CNR crop gate (`--cnr-gate`) — retune it for membrane

`--cnr-gate` drops training volumes whose fluorescence contrast-to-noise ratio is too low, so the model does not learn to invent membrane out of noise in the attenuated top of a deep stack. It is **on by default** as of 2.31.0. The flag table and the general mechanics are in the [nuclei recipe](labelfree-finetune-nuclei.md#the-low-cnr-crop-gate-cnr-gate-now-on-by-default) — including why you should leave `--cnr-gate-fl-source` on `raw`, and the trap where the gate silently shrinks a pinned `--holdout-stems` set.

**The part that matters for cell: the shipped `0.3` default was calibrated on nuclei and it drops most of a membrane dataset.** Measured on `raw` at `--cnr-gate-min 5`, `good_z_fraction` is a compartment property and the two distributions barely overlap:

| compartment | n | min | median | max | kept at the 0.3 default |
|---|---|---|---|---|---|
| H2B / nuclei | 18 | 0.280 | 0.496 | 0.761 | 17 / 18 — a near no-op |
| **CAAX / cell** | 42 | 0.003 | 0.261 | 0.492 | **16 / 42 — drops 62%** |

Nuclear signal is compact and bright. Membrane signal is thin, spread over a large surface, and falls off far faster with depth — so the same threshold that waves nuclei through decimates cell. Left at the default, a cell run quietly trains on a third of the data you gave it, which is exactly the data-starved regime that made the earlier sweep uninterpretable.

**What we used: `--cnr-gate-min-good-fraction 0.2`.** The cell distribution has a real gap between 0.179 and 0.210, so a 0.2 cutoff lands *between* clusters instead of slicing through one:

```bash
--cnr-gate True --cnr-gate-min 5 --cnr-gate-min-good-fraction 0.2 --cnr-gate-fl-source raw
```

That keeps 24 of 42 volumes (25 with the one unevaluable stack) and rejects exactly the volumes the gate exists to reject — the rejected ones carry **255–296** mask-bearing z-slices, the kept ones **122–228**. `good_z_fraction` tracks stack depth almost monotonically, so "rejected" and "deep, badly attenuated" are very nearly the same set.

| `--cnr-gate-min-good-fraction` | cell volumes kept (of 42) |
|---|---|
| `0.15` | 26 |
| **`0.20`** ← used here | **24** |
| `0.25` | 22 |
| `0.30` (default) | 16 |

**Dry-run before you pick.** `--cnr-gate-min-good-fraction 0` rejects nothing and still writes `crop_cnr_gate.csv`, so one throwaway run hands you the whole `good_z_fraction` distribution for *your* microscope. Do that before trusting either the default or the 0.2 we landed on — the right cutoff depends on your objective, immersion, and z-range, and the only thing that generalizes is "measure it, and put the cutoff in a gap."

#### What the stack gate actually cost (measured)

The gate's effect was previously marked unmeasured. It is now measured, in both compartments,
one flag against an otherwise identical arm — and **it did not help either**:

| arm (`l1grad_boundary`+dice for cell, `l1grad_boundary` for nuclei) | train stacks | AP@0.5 | AP@0.75 | mAP | mean IoU | crops @ plateau | wall-clock |
|---|---|---|---|---|---| --- |---|
| **cell**, gate on (0.20) | 21 | 0.6894 | 0.1788 | 0.3336 | 0.5906 | 443,992 | 3.84 h |
| **cell**, gate off | **39** | **0.7063** | **0.1796** | **0.3450** | **0.5953** | 987,252 | 8.54 h |
| **nuclei**, gate on (0.30) | 14 | 0.7308 | 0.4543 | 0.4633 | 0.6587 | 243,360 | 3.52 h |
| **nuclei**, gate off | **15** | 0.7286 | **0.4879** | **0.4693** | 0.6578 | 271,260 | 3.65 h |

> ⚠️ **Do not read this as "attenuation is harmless".** For cell, gate-off means **39 training
> volumes against 21** — the comparison confounds "gate on/off" with **1.9× the data**, and the
> data almost certainly explains the win. The nuclei arm is a cleaner test (15 vs 14 volumes,
> a single stack) and gate-off still took AP@0.75 by +0.034.
>
> The defensible conclusion is narrower and more useful: **discarding an entire volume to
> remove its attenuated top is a bad trade.** That is an argument for the per-tile gate, not
> against gating. Whether per-tile gating beats no gating at all is still unmeasured.

If you want the stack gate's protection without its cost, prefer `--tile-cnr-gate`, or set
`--cnr-gate-min-good-fraction` low enough that it only removes genuinely hopeless volumes
(≤0.05 on this data drops 5 of 42) and let the per-tile gate handle the rest.

### Appendix — dataset manifest (every stack, with its gate decision)

The 43 cell volumes pooled from both projects, with the CNR-gate measurement that decided
each one's fate and its train/test assignment. `n/a` = unevaluable (no resolvable gold mask):
kept by policy, since the gate never drops what it could not judge. This is the table to diff
against your own `crop_cnr_gate.csv` and `training_set.csv` when reproducing.


The gate is a **stack-level** filter: one row per (brightfield, fluorescence) volume pair.
`good_z_fraction` is the fraction of that stack's mask-bearing z-slices whose CNR clears
`--cnr-gate-min`; the stack is dropped when it falls under `--cnr-gate-min-good-fraction`.

**cell** — `--cnr-gate-min 5 --cnr-gate-min-good-fraction 0.2`, measured on `raw`: 25 of 43 stacks kept.

| stack | good_z_fraction | mask z-slices | deepest good z | min CNR | kept | split |
|---|---|---|---|---|---|---|
| `001_3500008817_20260622_B2_1_S0_T0001` | n/a | 0 | -1 | n/a | ✅ | train |
| `005_3500008811_20260623_B2_5_S0_T0001` | 0.0034 | 294 | 8 | 0.369 | ❌ | — |
| `003_3500008811_20260623_B2_3_S0_T0001` | 0.0196 | 255 | 10 | 0.486 | ❌ | — |
| `001_3500008807_20260616_B2-1_S0_T0001` | 0.0270 | 296 | 10 | 0.421 | ❌ | — |
| `002_3500008807_20260616_B2-2_S0_T0001` | 0.0376 | 266 | 15 | 0.245 | ❌ | — |
| `003_3500008807_20260616_B2--3_S0_T0001` | 0.0466 | 279 | 16 | 0.523 | ❌ | — |
| `001_3500008811_20260623_B2_1_S0_T0001` | 0.0585 | 205 | 16 | 0.592 | ❌ | — |
| `004_3500008807_20260616_B2-4_S0_T0001` | 0.0714 | 140 | 13 | 1.334 | ❌ | — |
| `3500008816_20260624_B2_3_S0_T0001` | 0.0940 | 266 | 29 | 0.462 | ❌ | — |
| `3500008161_20251118_Nikon1_25.23_40.6_S4_T0001` | 0.1027 | 185 | 22 | 0.884 | ❌ | — |
| `3500008161_20251118_Nikon1_25.23_40.6_S23_T0001` | 0.1062 | 226 | 27 | 0.995 | ❌ | — |
| `3500008161_20251118_Nikon1_25.23_40.6_S3_T0001` | 0.1154 | 208 | 26 | 0.945 | ❌ | — |
| `3500008161_20251118_Nikon1_25.23_40.6_S8_T0001` | 0.1244 | 209 | 41 | 1.010 | ❌ | — |
| `005_3500008807_20260616_B2-5_S0_T0001` | 0.1275 | 251 | 35 | 0.547 | ❌ | — |
| `3500008161_20251118_Nikon1_25.23_40.6_S17_T0001` | 0.1310 | 252 | 46 | 0.798 | ❌ | — |
| `3500008161_20251118_Nikon1_25.23_40.6_S14_T0001` | 0.1442 | 208 | 34 | 1.129 | ❌ | — |
| `3500008816_20260624_B2_5_S0_T0001` | 0.1446 | 166 | 29 | 0.376 | ❌ | — |
| `3500008161_20251118_Nikon1_25.23_40.6_S19_T0001` | 0.1709 | 199 | 45 | 1.168 | ❌ | — |
| `3500008161_20251118_Nikon1_25.23_40.6_S13_T0001` | 0.1793 | 251 | 47 | 1.079 | ❌ | — |
| `3500008816_20260624_B2_4_S0_T0001` | 0.2103 | 195 | 45 | 0.759 | ✅ | train |
| `3500008161_20251118_Nikon1_25.23_40.6_S5_T0001` | 0.2427 | 206 | 53 | 0.625 | ✅ | train |
| `3500008161_20251118_Nikon1_25.23_40.6_S16_T0001` | 0.2591 | 220 | 59 | 0.301 | ✅ | train |
| `3500008161_20251118_Nikon1_25.23_40.6_S18_T0001` | 0.2632 | 228 | 62 | 0.428 | ✅ | train |
| `3500008161_20251118_Nikon1_25.23_40.6_S1_T0001` | 0.2670 | 206 | 57 | 0.803 | ✅ | train |
| `3500008161_20251118_Nikon1_25.23_40.6_S9_T0001` | 0.2703 | 222 | 62 | 0.184 | ✅ | train |
| `3500008161_20251118_Nikon1_25.23_40.6_S6_T0001` | 0.2807 | 228 | 66 | 0.904 | ✅ | train |
| `3500008161_20251118_Nikon1_25.23_40.6_S7_T0001` | 0.2844 | 218 | 64 | 0.965 | ✅ | train |
| `3500008161_20251118_Nikon1_25.23_40.6_S15_T0001` | 0.3077 | 156 | 51 | 0.713 | ✅ | train |
| `3500008161_20251118_Nikon1_25.23_40.6_S2_T0001` | 0.3283 | 198 | 67 | 0.361 | ✅ | train |
| `3500008161_20251118_Nikon1_25.23_40.6_S0_T0001` | 0.3409 | 220 | 83 | 1.400 | ✅ | — |
| `3500008816_20260624_B2_1_S0_T0001` | 0.3440 | 218 | 78 | 0.394 | ✅ | — |
| `3500008161_20251118_Nikon1_25.23_40.6_S22_T0001` | 0.3465 | 202 | 71 | 0.894 | ✅ | train |
| `3500008161_20251118_Nikon1_25.23_40.6_S20_T0001` | 0.3605 | 172 | 64 | 0.628 | ✅ | train |
| `3500008161_20251118_Nikon1_25.23_40.6_S12_T0001` | 0.3765 | 170 | 66 | 0.656 | ✅ | train |
| `002_3500008817_20260622_B2_2_S0_T0001` | 0.3767 | 146 | 58 | 1.885 | ✅ | — |
| `004_3500008817_20260622_B2_4_S0_T0001` | 0.3791 | 153 | 62 | 1.904 | ✅ | train |
| `3500008816_20260624_B2_2_S0_T0001` | 0.3825 | 183 | 77 | 0.731 | ✅ | train |
| `3500008161_20251118_Nikon1_25.23_40.6_S21_T0001` | 0.3841 | 138 | 55 | 0.594 | ✅ | train |
| `3500008161_20251118_Nikon1_25.23_40.6_S24_T0001` | 0.3879 | 214 | 85 | 1.227 | ✅ | train |
| `004_3500008811_20260623_B2_4_S0_T0001` | 0.4331 | 157 | 72 | 0.716 | ✅ | — |
| `3500008161_20251118_Nikon1_25.23_40.6_S10_T0001` | 0.4551 | 156 | 72 | 1.485 | ✅ | train |
| `003_3500008817_20260622_B2_3_S0_T0001` | 0.4595 | 148 | 71 | 0.452 | ✅ | train |
| `3500008161_20251118_Nikon1_25.23_40.6_S11_T0001` | 0.4918 | 122 | 62 | 1.821 | ✅ | train |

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

## Fine-tune vs train from scratch

**Fine-tune unless you have no usable checkpoint.** Measured on this dataset — same
architecture, patch, gate, holdout, loss and 482,600-crop budget, differing only in the initial
weights — pretraining bought **+27% mAP** and **3.4× AP@0.75** (see
[(c) Pretrained weights](#what-we-measured-for-cell-final_loss_sweep)).

`--from-scratch` has two forms, and the difference matters:

```bash
# (A) RECOMMENDED for a controlled comparison: keep the checkpoint's architecture and
#     roi_size, randomise only the weights. This is what makes it an apples-to-apples control.
bfs train_labelfree … --init /path/to/acm_v2.ckpt --from-scratch True --model-name lf_cell_scratch

# (B) No checkpoint at all: random-init the DEFAULT label-free DynUNet, which brings its own
#     architecture AND patch size. Use only when you have no checkpoint to borrow a shape from.
bfs train_labelfree … --from-scratch True --model-name lf_cell_scratch
```

Form (A) logs `scratch (arch from epoch_707.ckpt)` and inherits the checkpoint's `roi_size`, so
its crops/epoch match the fine-tune exactly. Form (B) changes the patch size too, which — as
[(d) Patch geometry](#what-we-measured-for-cell-final_loss_sweep) shows — silently changes your
crop budget as well. If you are comparing "pretrained vs not", use (A) or you are comparing
three things at once.

Without `--from-scratch`, `--init` is **required**: the trainer raises
`base_ckpt is required unless from_scratch=True` rather than silently random-initialising.

**What to expect from scratch.** At parity it under-performs, and it is *not converged* at the
fine-tune's budget — our arm's best epoch was 98 of 100 with final ≈ best test loss, i.e. still
improving when the run ended. Budget substantially more epochs and more volumes than the
fine-tune needs, and expect the gap to be concentrated in **boundary accuracy** (from-scratch
reached 94% of the fine-tuned AP@0.5 but only 29% of its AP@0.75): random weights learn to find
cells nearly as well and largely fail to place their edges.

One architecture caveat that is easy to trip over: `acm_v3`/`acm_v4` backbones need `cyto_dl`
installed to fine-tune. With `acm_v2` or from-scratch there is no such dependency.

## Training stability & avoiding divergence

Watch the live `epoch N/M train_loss=… test_loss=… lr=…` line:

- **Healthy:** `train_loss` descends smoothly.
- **Diverging:** `train_loss` *climbs* as the cosine LR ramps — the edge-aware-loss failure mode. Stop and lower the loss weight and/or `--lr-peak`.
- `--grad-clip-norm 1.0` clips the global grad-norm before each step (cheap insurance for any sharp loss; off by default).

<a id="the-out_max_percentile-lever-lower-it-dont-raise-it"></a>

## The `out_max_percentile` lever — LOWER it, don't raise it

Before Cellpose, the float prediction is contrast-stretched to uint16: at/below the modal noise
floor → 0, at/above the `out_max_percentile`-th percentile → 65535. An earlier version of this
page recommended **raising** this to stop cell interiors saturating, and called it "the cheapest
boundary win". **That was wrong, and it is measured wrong in both directions.**

**Seven white points on the winning cell model, same weights re-scored, nothing retrained:**

| `out_max_percentile` | AP@0.5 | AP@0.75 | mAP |
| --- | --- | --- | --- |
| 95.0 | **0.7216** | 0.1734 | 0.3509 |
| **97.0** ⭐ | 0.7155 | **0.1937** | **0.3556** |
| 98.0 | 0.7146 | 0.1914 | 0.3539 |
| 99.0 (shipped default) | 0.7132 | 0.1875 | 0.3497 |
| 99.5 (what this page used to say) | 0.7063 | 0.1796 | 0.3450 |
| 99.9 | 0.7088 | 0.1730 | 0.3416 |
| 99.99 | 0.7016 | 0.1698 | 0.3379 |

An inverted U peaking at **97**, worth **+0.0142 AP@0.75 (+7.9%) over 99.5** for the price of one
re-score. Note the metric split: **AP@0.5 keeps improving all the way down to 95** while AP@0.75
turns over at 97 — harder clipping makes objects brighter and blobbier, so easier to *find* and
harder to *delineate*. Take 97 when boundary fidelity matters (it is cell's weak axis); consider
95 if you only care about detection.

> ⚠️ **This sweep is one arm, and the optimum does not transfer.** All seven rows are
> `c_l1gbdice_nogate` re-scored. Running the same 99.5 → 97 move on `c_l1gbdice_tilegate` gives the
> **opposite** sign on the boundary metric: AP@0.75 **0.2081 → 0.1582** (−0.050) where nogate gained
> +0.014, with mAP flat both times (0.3455 → 0.3448 here, +0.011 there). In the language of
> **this comparison is not safe**: a 0.050 AP@0.75 swing is the size [(f)](#two-ap-states) sees between
> two runs of one unchanged checkpoint, and each of these is a single run. The honest statement is that
> **97 has only been established for the arm it was swept on**, not that it fails elsewhere.
> Re-score your own checkpoint at 97 and 99.5 before picking; it is two evals and it is free. Rank
> the result on mAP, which is the axis the clusters leave alone.

**Why raising it backfires.** Saturation is real but is not damage. On a held-out stack scored at
99.5, clipping lands almost entirely inside the cells — **3.18% of in-mask voxels vs 0.072%
outside, a 44x concentration** — which looks alarming and is why the old advice existed. But the
float prediction has a long thin high tail (in-mask median 0.583, max 7.99, a **13.7x** spread), so
a white point high enough to stop that clipping compresses the bulk of the structure into the
bottom of the range: the in-mask median falls from 30% of the uint16 range at 99.5 to **12% at no
clipping at all**. Cellpose's flow field is driven by gradient ACROSS the object, not by unclipped
peaks, so trading bulk contrast for recovered peaks loses every time.

**Non-linear stretches lose too — don't bother.** `rescale_float_to_uint16` accepts
`transfer="gamma"|"log"` precisely so this stays reproducible, and the answer is no:

| transfer | AP@0.5 | AP@0.75 | mAP |
| --- | --- | --- | --- |
| linear @ 99.5 (control) | 0.7063 | **0.1796** | **0.3450** |
| gamma 0.7 @ 99.99 | 0.6921 | 0.1532 | 0.3293 |
| gamma 0.5 @ 99.99 | 0.6933 | 0.1300 | 0.3241 |
| gamma 0.5 @ 100 | 0.6923 | 0.1299 | 0.3233 |
| log k=10 @ 100 | 0.6968 | 0.1325 | 0.3246 |

The damage scales with how hard the curve compresses the BRIGHT end (`gamma < 1` expands the dark
end and compresses the light one), and gamma 0.5 gives the same result at two very different white
points (0.1299 vs 0.1300) — so it is the curve, not the clipping. AP@0.5 barely moves while AP@0.75
collapses, i.e. it is specifically boundary precision that breaks. Cellpose runs with
`normalize=True`, which absorbs a *linear* rescale but cannot undo a change in distribution shape,
which is why the curves do far more damage than any white point.

**Re-scoring costs no training.** Point `--init` at a finished checkpoint and ask for zero epochs —
the epoch loop is skipped, the weights load as-is, and the eval runs:

```bash
bfs train_labelfree --init <run>/<run>_epoch<NNN>.ckpt --n-epochs 0 \\
  --model-name <run>_rescore --seg-eval True \\
  --seg-eval-out-max-percentile 97.0 --seg-eval-save-float32 True   # ...same flags as the arm
```

Pass `--seg-eval-save-float32 True`: without the float32 stacks the distribution *above* the clip
point is unrecoverable, so you cannot tell how far the saturated voxels extend. Re-score at your
current percentile first as a control — if it does not reproduce the arm's published mAP, the
harness is wrong and the comparison means nothing.

> ⚠️ **Every arm on this page was scored at 99.5**, so all the absolute AP numbers here are
> pessimistic by roughly the 99.5→97 gap. Rankings are unaffected (identical setting for every
> arm), but do not compare them against a run scored at a different white point.

<a id="the-per-tile-cnr-gate-wins-for-cell-and-it-is-the-new-recommended-default"></a>

## The per-tile CNR gate WINS for cell — and it is the new recommended default

`--tile-cnr-gate` drops individual crops whose local CNR is too low to define an edge, instead of
discarding a whole volume the way `--cnr-gate` does. On cell it is the single best flag in the sweep:

| arm | AP@0.5 | AP@0.75 | mAP | mean IoU | crops/epoch | crops @ plateau | wall-clock |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `c_l1gbdice_tilegate` (`--tile-cnr-min 2`) ⭐ | 0.6790 | **0.2081** | **0.3455** | **0.6046** | 7,878 | 787,800 | 8.96 h |
| `c_l1gbdice_nogate` (no gating) | **0.7063** | 0.1796 | 0.3450 | 0.5953 | 10,731 | 987,252 | 8.54 h |

**+15.9% AP@0.75 on 26.6% FEWER crops per epoch** (7,878 vs 10,731; 20.2% fewer at plateau, 787,800 vs 987,252 — the two denominators are not interchangeable). The crop-budget confound that ruins most such comparisons
works *against* this one and it won anyway, which makes it the strongest result in the sweep. The
trade is legible: gross detection at IoU 0.5 drops ~0.027 while boundary precision rises sharply and
mAP holds — dropping edge-less crops costs you some detections and sharpens the ones you keep. For
cell, whose weak axis IS boundary localisation, that is the right trade.

⚠️ **The boundary half of that trade is under-powered; the crop-efficiency half is not.** The two
arms differ by 0.0005 mAP, and their whole story is a ~0.05 swap between AP@0.5 and AP@0.75 —
exactly the size and shape of the [two-cluster spread](#two-ap-states) seen across late snapshots of
a *single* run. What survives that caveat is the part the clusters cannot explain: the gate reaches
the **same mAP on 26.6% fewer crops per epoch**, which is a real efficiency win and is why it stays
the default. "Sharper boundaries for fewer detections" needs several checkpoints per arm before it
can be quoted as a recipe property.

> ⚠️ **Set the threshold by RETENTION, not by copying the number — and the payoff is
> compartment-specific.** Cell at `--tile-cnr-min 2` keeps ~80% of measurable tiles and gains
> **+15.9%** AP@0.75. The same threshold on nuclei keeps **92.4%** and is neutral (−2.6%), while
> `--tile-cnr-min 4` there keeps only ~52% and loses **16.8%** — of which roughly nine tenths is
> crop starvation, not gating (see [the nuclei recipe](labelfree-finetune-nuclei.md#the-per-tile-cnr-gate-is-neutral-for-nuclei-and-the-threshold-is-what-matters)).
> So the gate pays where there is genuinely edge-less data to discard: cell membrane is thin and
> spread over a large surface, nuclei are compact and bright. Run `--tile-cnr-min 0` first
> (report-only, writes `tile_cnr_gate.csv`), read your own retention, and keep most tiles.

> ℹ️ **Mask size also biases volume, independently of the contrast stretch.** On nuclei, the
> predicted masks come out ~3% UNDER gold volume at the default `cellprob_threshold`, and volume
> agreement is best at `-2` while AP@0.75 is best at `0` — a bias invisible in AP tables that
> propagates into every volume-derived feature. That sweep has not been repeated for cell; if you
> report cell volumes, measure it on your own holdout before trusting them. See
> [the nuclei recipe](labelfree-finetune-nuclei.md#mask-size-vs-volumetric-accuracy-cellprob_threshold).

## How many stacks? See the nuclei page

The stack-count study (`N` ∈ {4, 16, 64, 200}, crop-matched, fine-tune vs scratch) was run on
nuclei — see [How many stacks do you actually need?](labelfree-finetune-nuclei.md#how-many-stacks-do-you-actually-need).
Its headline (a knee near 16 stacks, and stacks not being substitutable by crops) is about dataset
diversity rather than compartment, so it is the best starting estimate for cell too. It has **not**
been repeated on membrane, and cell's failure mode is boundary placement rather than detection, so
verify on your own data before treating 16 as sufficient here.

## Cell-specific dependency note

The ACM family has multiple released backbones: **`acm_v2`** uses a plain `monai DynUNet` (torch + monai only — the no-extra-deps path, like the Nikon `cell/epoch_707.ckpt`). **`acm_v3`/`acm_v4`** use `cyto_dl` backbones (`ZAwareDynUNet`/`HieraMAE`) and require **`cyto_dl` installed** to fine-tune. From-scratch always uses the plain DynUNet, so it needs no extra deps.

## Outputs

Each run writes to `<output_dir>/training/<model_name>/`:

| File | Purpose |
|---|---|
| `<model_name>_epoch<NNN>.ckpt` | Fine-tuned checkpoint (e.g. `c_finetune_epoch092.ckpt`) — drop into the label-free preprocessing path. The epoch in the name is the **best-test-loss** epoch, not the last one, so the filename alone tells you which weights you have. |
| `config.yaml` | Inference/backbone config saved with the trained checkpoint. |
| `training_set.csv` | Frozen record of the staged train/test split. |
| `eval_metrics.csv` | **Image** regression metrics (psnr, pearson, mse, ssim, mae). |
| `accuracy_vs_iou.csv` | **Instance** AP at IoU 0.5–0.9 (with `--seg-eval`, using the project's cell Cellpose model). |
| `accuracy_vs_depth_and_cnr.csv`, `z_profile.*` | Accuracy vs depth (µm) and CNR. |
| `loss_curve.png` + `training_report.md/json` | Per-epoch loss, convergence/overfit. |
| `snapshots/` | Periodic epoch checkpoints (`--snapshot-every-n-epochs`). A snapshot holds the weights only: to predict with one, put it in a model folder of its own, with no other `.ckpt` file, together with this run's `config.yaml`. |
| `recipe.md` / `recipe.txt` | Generated recipe (resolved request + exact CLI). |
| `predictions/` | Predicted cell stacks (uint16; float32 with `--seg-eval-save-float32`) and their Cellpose masks, all zlib-compressed. Masks are mostly-zero label runs and shrink ~250x; the uint16 prediction only ~1.6x, so budget roughly 160 MB per held-out stack. |

## Eval and model selection

Rank by **instance** quality first, image metrics second:

0. **Confirm the runs share a holdout** — `diff` the `training_set.csv` files. Different held-out stems make the AP columns incomparable.
1. **AP@0.5 and median matched IoU** (`accuracy_vs_iou.csv`) — does the predicted-then-segmented cell overlap the truth? (Losses aren't train-loss-comparable; compare on AP/IoU.)
2. **Pearson** (image) — structural agreement; a collapse means the run degraded — discard it.
3. **PSNR / SSIM** — fidelity tie-breakers.

**Score the un-fine-tuned `--init` checkpoint on the same holdout as a control.** One extra eval pass, and it is the only thing that proves fine-tuning helped — it is how we established the 2.6× AP@0.75 gain above.

For raw-vs-preprocessed, pick the source that wins on AP@0.5 **and** Pearson, and deploy that model against the matching input source.

## Adapting this to your own microscope dataset

1. **Set the channel indices** in `processing_parameters.csv`: `bf_channel_index` (input) and `cyto_channel_index` (target). Swapping them trains the model backwards.
2. **Set `voxel_z_um`** and the cell Cellpose model (`seg_model_cyto`) so `--seg-eval` segments correctly.
3. **Provide cell gold masks** under `segmented/…/<stem>_cp_masks.tif` for instance metrics, oversampling, `l1_boundary`/`l1grad_boundary` (both derive their rim weights from the masks) and `--tversky-gate mask`. No masks → image metrics only, and the recommended cell loss is unavailable.
4. **Pin the holdout** with `--holdout-stems` before running anything you intend to compare.
5. **Get the right base checkpoint** — worth +27% mAP and 3.4× AP@0.75 over from-scratch. Then budget epochs at `--tile-overlap 0` rather than chasing overlap.
6. **Pick the loss:** use `--loss l1grad_boundary --dice-weight 0.3` (Tversky α 0.3 / β 0.7, `--tversky-gate mask`) — measured +61% mAP and 3.7× AP@0.75 over `l1` on a converged, pinned comparison. Falls back to `--loss l1` if you have no gold masks.
7. **Run the raw-vs-preprocessed pair** to decide where z-attenuation lives for your optics.
8. **Set `--seg-eval-out-max-percentile 97`** — measured optimum, +7.9% AP@0.75 over 99.5 for one re-score. Do NOT sweep upward; the curve falls monotonically above 97 (see the lever section).
9. **Turn on `--tile-cnr-gate --tile-cnr-min 2`** — the largest single gain measured for cell: **+15.9% AP@0.75** on 26.6% fewer crops per epoch. Dry-run `--tile-cnr-min 0` first (report-only) and pick a threshold that keeps ~80% of measurable tiles; retention, not the threshold number, is what transfers (see the per-tile gate section).
10. **Deploy** the winner, then validate on a fresh scene.

## Deploy

Point the label-free preprocessing step at the winning checkpoint (set the label-free model path to `<output_dir>/training/<model_name>/<model_name>_epoch<NNN>.ckpt`). The checkpoint embeds its own architecture (`hyper_parameters.backbone`), so it loads **without** the sibling `config.yaml` — you can copy the single `.ckpt` elsewhere and it still works.

For an older checkpoint that lacks it, the two paths behave differently:

| path | without `hyper_parameters.backbone` |
| --- | --- |
| **inference** (label-free preprocessing) | Falls back to deriving the architecture from weight shapes. That cannot recover `strides` — they are invisible in a `state_dict` — so it assumes `[1, 2, 2, …]`, correct for the released models and wrong for anything else. Keep the `config.yaml` alongside if the model is not one of those. |
| **fine-tuning** (`--init <ckpt>`) | **Refuses.** `read_checkpoint_arch` raises `ValueError`; there is no derivation on this path, so a legacy checkpoint cannot be fine-tuned from directly. |

The fine-tuned model predicts the membrane/cytoplasm channel from brightfield exactly like the bundled ACM, feeding straight into cell segmentation.

## Verification checklist

- [ ] The run reports non-zero staged train/test volumes (autodiscovery found cell pairs from `cyto_channel_index`).
- [ ] `train_loss` **descends** over epochs (no climbing/divergence).
- [ ] `eval_metrics.csv` Pearson is healthy (≳0.7).
- [ ] With `--seg-eval`, `accuracy_vs_iou.csv` AP@0.5 is meaningfully above zero.
- [ ] The chosen `<model_name>_epoch<NNN>.ckpt` loads in the label-free preprocessing path without an architecture mismatch (it should load standalone; a missing-weights error means the architecture does not match those weights).

## Common pitfalls

- **Nuclei vs cyto confusion** — `--compartment cell` reads `cyto_channel_index`, not `nuclei_channel_index`.
- **Assuming the loss matters as much for nuclei as it does for cell** — it does not, and the asymmetry is large. Across the same sweep the three losses were essentially tied for nuclei (mAP 0.4582 / 0.4633 / 0.4629, a ~1% spread) but spanned +61% for cell (0.2076 → 0.3336). The losses are compartment-agnostic in *code*; their payoff is not. Spend your tuning budget on cell's loss and on nuclei's crop budget, not the reverse.
- **Comparing runs that don't share a holdout** — a random `--test-split` re-rolls whenever the dataset changes. `diff` the `training_set.csv` files; use `--holdout-stems`.
- **Tuning the loss before the crop budget** — `--tile-overlap 0` vs `0.5` was a 10× difference in crops seen and swamped every loss effect measured.
- **Comparing `train_loss` across losses** — different objectives, so absolute values mean nothing against each other. Rank on AP/IoU.
- **Reaching for `l1_msssim` first** — it diverges; use `l1_grad` for an edge-aware loss.
- **Wrong channel indices** — swapped `bf_channel_index`/`cyto_channel_index` trains the model backwards.
- **`acm_v3`/`acm_v4` without `cyto_dl`** — fine-tuning those backbones needs `cyto_dl`; use `acm_v2` or from-scratch otherwise.
- **Mixing fluorescence sources** — evaluate each model on the same source (raw/preprocessed) it was trained on.
- **Saturated cores ≠ network problem** — flat-topped cells in `predictions/` are the uint16 contrast stretch; tune `--seg-eval-out-max-percentile`.

## Next steps

- Train the nuclei predictor with [`labelfree-finetune-nuclei`](labelfree-finetune-nuclei.md).
- Compare against the cyto-dl baseline in [`labelfree-finetune-vs-cytodl`](labelfree-finetune-vs-cytodl.md).
- Deploy the winning model in a full label-free pipeline via [`zeiss-20x-labelfree-epithelium`](zeiss-20x-labelfree-epithelium.md).
